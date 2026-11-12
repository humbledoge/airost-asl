from pathlib import Path
import time

import cv2
import mediapipe as mp
import torch
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from model_utils import build_model, prepare_coordinates


ROOT = Path(__file__).resolve().parent
MIN_SCORE = 0.80
HOLD_SECONDS = 1.0
RESET_SECONDS = 0.5
WORDS = sorted(set("""
APPLE APPLICATION APPLY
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

camera = cv2.VideoCapture(0)
last_timestamp = -1

message = ""
candidate = None
candidate_since = 0.0
last_added = None
no_hand_since = None
previous_frame_time = None
paused = False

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
                    "P: pause | SPACE: space | BACKSPACE: delete | C: clear | Q: quit",
                    108, (200, 200, 200), 0.43,
                ),
                (
                    "J/Z are static approximations, not motion recognition",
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