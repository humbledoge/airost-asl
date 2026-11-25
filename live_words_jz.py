from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from model_utils import build_model, prepare_coordinates
from train_asl_motion import MotionModel


ROOT = Path(__file__).resolve().parent
MIN_SCORE = 0.80
HOLD_SECONDS = 1.0
RESET_SECONDS = 0.5
MOTION_COUNTDOWN_SECONDS = 1.0
MOTION_MAX_SECONDS = 4.0
MOTION_MIN_SCORE = 0.60
MOTION_MIN_DETECTED = 0.50
MOTION_MESSAGE_SECONDS = 2.0
WORDS = sorted(set("""
APPLE APPLICATION APPLY
JOB JOY JUMP
ZERO ZOO
BOOK BOY
CAT CAR CAN
DOG
GOOD GREAT
HELLO HELP
HOUSE
LEARN LOVE
NAME NICE
PLEASE
SCHOOL SIGN
THANK THANKS
WATER WORLD
YES YOU YOUR
""".split()))


def suggest_words(text):
    if not text or text.endswith(" "):
        return []

    prefix = text.rsplit(" ", 1)[-1]
    if len(prefix) < 2:
        return []

    return [
        word for word in WORDS
        if word.startswith(prefix) and word != prefix
    ][:3]


torch.set_num_threads(2)

checkpoint = torch.load(
    ROOT / "asl_static_u_updated_600_model.pt",
    map_location="cpu",
    weights_only=True,
)

letters = checkpoint["letters"]

if checkpoint["preprocessing"] != "wrist_relative_max_distance_v1":
    raise ValueError("Model preprocessing does not match this program.")

model = build_model(len(letters))
model.load_state_dict(checkpoint["state_dict"])
model.eval()

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(ROOT / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)


motion_checkpoint = torch.load(
    ROOT / "asl_motion_model.pt",
    map_location="cpu",
    weights_only=True,
)
if motion_checkpoint["preprocessing"] != "shape_wrist_size_presence_v1":
    raise ValueError("Motion model preprocessing does not match.")
motion_letters = motion_checkpoint["letters"]
motion_sample_hz = motion_checkpoint["sample_hz"]
motion_model = MotionModel(len(motion_letters))
motion_model.load_state_dict(motion_checkpoint["state_dict"])
motion_model.eval()


def motion_frame_features(result, aspect):
    """67 values per frame, same as the extractors."""
    row = np.zeros(67, dtype=np.float32)

    if not (result.hand_landmarks and result.handedness):
        return row

    hand = result.hand_landmarks[0]
    side = result.handedness[0][0].category_name
    points = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
    if side == "Left":
        points[:, 0] = 1.0 - points[:, 0]

    try:
        shape = prepare_coordinates(points.reshape(-1), image_aspect_ratio=aspect)
    except ValueError:
        return row

    corrected = points.copy()
    corrected[:, 1] *= aspect
    row[:63] = shape
    row[63:65] = corrected[0, :2]
    row[65] = np.linalg.norm(corrected - corrected[0], axis=1).max()
    row[66] = 1.0
    return row


def classify_motion(rows, times):
    """Returns (letter or None, message)."""
    if len(rows) < 5:
        return None, "Motion too short - try again"

    features = np.stack(rows)
    times = np.asarray(times, dtype=np.float64)

    detected = features[:, 66].mean()
    if detected < MOTION_MIN_DETECTED:
        return None, f"Hand tracked in only {detected:.0%} - try again"

    grid = np.arange(times[0], times[-1] + 1e-8, 1 / motion_sample_hz)
    right = np.clip(np.searchsorted(times, grid), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(
        np.abs(times[left] - grid) <= np.abs(times[right] - grid),
        left,
        right,
    )

    x = torch.from_numpy(features[indices]).unsqueeze(0)
    lengths = torch.tensor([x.shape[1]], dtype=torch.long)

    with torch.inference_mode():
        probabilities = torch.softmax(motion_model(x, lengths), dim=1)[0]

    best = int(probabilities.argmax())
    score = float(probabilities[best])
    letter = motion_letters[best]
    print(
        "Motion: "
        + "  ".join(f"{l}:{float(p):.0%}" for l, p in zip(motion_letters, probabilities)),
        flush=True,
    )

    if score < MOTION_MIN_SCORE:
        return None, f"Motion unsure: {letter} ({score:.0%}) - try again"
    if letter not in ("J", "Z"):
        return None, f"Not a J/Z motion (looked like {letter}) - try again"
    return letter, f"Added {letter} from motion ({score:.0%})"


camera = cv2.VideoCapture(0)
last_timestamp = -1

message = ""
candidate = None
candidate_since = 0.0
last_added = None
no_hand_since = None
previous_frame_time = None
paused = False
motion_state = "off"  # off, countdown, capturing
motion_countdown_until = 0.0
motion_start = 0.0
motion_rows = []
motion_times = []
motion_message = ""
motion_message_until = 0.0

def finish_motion():
    global motion_state, message, last_added, candidate, no_hand_since
    global motion_message, motion_message_until
    letter, text = classify_motion(motion_rows, motion_times)
    if letter:
        message += letter
        print(f"Text: {message}", flush=True)
    motion_message = text
    motion_message_until = time.monotonic() + MOTION_MESSAGE_SECONDS
    motion_state = "off"
    last_added = None
    candidate = None
    no_hand_since = None

try:            
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    with vision.HandLandmarker.create_from_options(options) as tracker:
        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a camera frame.")
                break

            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )

            timestamp = max(
                time.monotonic_ns() // 1_000_000,
                last_timestamp + 1,
            )
            last_timestamp = timestamp
            result = tracker.detect_for_video(image, timestamp)
            now = time.monotonic()

            if motion_state == "countdown" and now >= motion_countdown_until:
                motion_state = "capturing"
                motion_start = now
                motion_rows = []
                motion_times = []

            if motion_state == "capturing":
                motion_rows.append(motion_frame_features(result, height / width))
                motion_times.append(now - motion_start)
                if now - motion_start >= MOTION_MAX_SECONDS:
                    finish_motion()

            # A long processing gap must not count as a steady hold.
            if (
                previous_frame_time is not None
                and now - previous_frame_time > 0.5
            ):
                candidate = None
                no_hand_since = None
            previous_frame_time = now

            status = "Show one hand"
            hint = "Hold a letter steady for 1 second"
            colour = (0, 255, 255)
            progress = 0.0
            eligible = None

            if result.hand_landmarks and result.handedness:
                no_hand_since = None
                hand = result.hand_landmarks[0]
                hand_side = result.handedness[0][0].category_name

                coordinates = []
                for point in hand:
                    x = 1.0 - point.x if hand_side == "Left" else point.x
                    coordinates.extend([x, point.y, point.z])

                try:
                    features = prepare_coordinates(
                        coordinates,
                        image_aspect_ratio=height / width,
                    )
                    inputs = torch.from_numpy(features).unsqueeze(0)

                    with torch.inference_mode():
                        scores = torch.softmax(model(inputs), dim=1)
                        best_score, best_index = scores[0].max(dim=0)

                    score = best_score.item()
                    letter = letters[best_index.item()]

                    if score < MIN_SCORE:
                        status = f"Uncertain: {letter} ({score:.0%})"
                    elif letter == "space":
                        status = "Space pose detected"
                        hint = "Press SPACE on the keyboard to add a space"
                    elif letter in ("J", "Z"):
                        status = f"{letter} needs motion"
                        hint = "Press R, make the motion, press R again"
                    elif letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                        eligible = letter
                        status = f"Letter: {letter} | Score: {score:.0%}"
                        colour = (0, 255, 0)

                except ValueError:
                    status = "Tracking unclear - reposition hand"

                for point in hand:
                    pixel = (int(point.x * width), int(point.y * height))
                    cv2.circle(frame, pixel, 4, (0, 0, 255), -1)

            else:
                if no_hand_since is None:
                    no_hand_since = now

                if now - no_hand_since >= RESET_SECONDS:
                    last_added = None
                    hint = "Ready - you can repeat the previous letter"
                else:
                    hint = "Keep hand out briefly to reset"

            # Only a continuous, confident prediction counts toward a hold.
            if paused:
                eligible = None
                candidate = None
                status = "PAUSED"
                hint = "Press P on keyboard to resume"
                colour = (0, 200, 255)

            if motion_state == "countdown":
                eligible = None
                candidate = None
                status = f"Get ready for J/Z: {motion_countdown_until - now:.1f}s"
                hint = "Then make the motion"
                colour = (0, 255, 255)
            elif motion_state == "capturing":
                eligible = None
                candidate = None
                status = f"RECORDING motion {now - motion_start:.1f}s"
                hint = "Press R again when you finish the J or Z"
                colour = (0, 0, 255)
            elif motion_message and now < motion_message_until:
                status = motion_message
                colour = (0, 255, 0) if motion_message.startswith("Added") else (0, 255, 255)

            if eligible is None:
                candidate = None

            elif eligible == last_added:
                candidate = None
                hint = "Added. Sign next letter; lower hand to repeat it"

            else:
                if eligible != candidate:
                    candidate = eligible
                    candidate_since = now

                progress = min(
                    (now - candidate_since) / HOLD_SECONDS, 1.0
                )
                hint = f"Hold {candidate}: {progress:.0%}"

                if progress >= 1.0:
                    message += candidate
                    last_added = candidate
                    candidate = None
                    hint = f"Added {last_added}"
                    print(f"Text: {message}", flush=True)

            # Mirror only the display, as in the original live script.
            display = cv2.flip(frame, 1)
            display = cv2.copyMakeBorder(
                display, 185, 0, 0, 0,
                cv2.BORDER_CONSTANT,
                value=(25, 25, 25),
            )

            # Show the end of long text while retaining the full message.
            max_chars = max(10, (width - 30) // 14)
            visible_text = message[-max_chars:] or "_"
            suggestions = suggest_words(message)
            suggestion_text = "Suggestions: " + (
                "   ".join(
                    f"{i + 1}: {word}"
                    for i, word in enumerate(suggestions)
                )
                if suggestions else "Sign at least 2 letters"
            )
            lines = [
                (status, 25, colour, 0.6),
                (hint, 51, (255, 255, 255), 0.48),
                ("Text: " + visible_text, 81, (255, 255, 255), 0.65),
                (
                    "R: J/Z motion | P: pause | SPACE: space | BACKSPACE: delete | C: clear | Q: quit",
                    108, (200, 200, 200), 0.43,
                ),
                (
                    "J/Z: press R, make the motion, press R again",
                    132, (180, 180, 255), 0.43,
                ),
            ]
            lines.append(
                (suggestion_text, 158, (100, 255, 255), 0.48)
            )
            for text, y, text_colour, scale in lines:
                cv2.putText(
                    display, text, (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale, text_colour, 1, cv2.LINE_AA,
                )

            cv2.rectangle(
                display, (12, 140),
                (12 + int((width - 24) * progress), 146),
                (0, 200, 0), -1,
            )

            cv2.imshow("AIROST Word Builder", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("r"):
                if motion_state == "off" and not paused:
                    motion_state = "countdown"
                    motion_countdown_until = time.monotonic() + MOTION_COUNTDOWN_SECONDS
                    motion_message = ""
                    candidate = None
                elif motion_state == "capturing":
                    finish_motion()

            elif key == ord("p"):
                    paused = not paused
                    candidate = None
                    print("Paused" if paused else "Resumed", flush=True)

            elif key in (ord("1"), ord("2"), ord("3")):
                choice = key - ord("1")

                if choice < len(suggestions):
                    word_start = message.rfind(" ") + 1
                    message = (
                        message[:word_start] + suggestions[choice] + " "
                    )
                    candidate = None
                    last_added = eligible
                    print(f"Text: {message}", flush=True)

            elif key == 32:
                if message and not message.endswith(" "):
                    message += " "
                candidate = None
            elif key in (8, 127):
                message = message[:-1]
                candidate = None
            elif key == ord("c"):
                message = ""
                candidate = None

finally:
    camera.release()
    cv2.destroyAllWindows()
    print(f"\nFinal text: {message}")