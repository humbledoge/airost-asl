"""Combined live letter recognition: static letters + J/Z motion.

Normal mode (always on): the static model reads your hand every frame,
exactly like live_u_updated_600.py.

Motion mode (for J and Z): press R, make the J or Z motion, press SPACE.
The motion model reads the whole clip and shows J or Z. It was trained on
whole clips, so it is used the same way here.

Run:
    python .\\live_combined.py

Controls (click the camera window first):
    R      start a motion capture (1.5-second countdown)
    SPACE  stop the capture and read the motion letter
    Q      quit
"""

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
STATIC_FILE = ROOT / "asl_static_u_updated_600_model.pt"
MOTION_FILE = ROOT / "asl_motion_model.pt"

STATIC_MIN_SCORE = 0.80
MOTION_MIN_SCORE = 0.60
MOTION_MIN_DETECTED = 0.50
COUNTDOWN_SECONDS = 1.5
MAX_CAPTURE_SECONDS = 4.0
RESULT_SECONDS = 3.0

torch.set_num_threads(2)

# ---- static model ---------------------------------------------------------
static_checkpoint = torch.load(STATIC_FILE, map_location="cpu", weights_only=True)
if static_checkpoint["preprocessing"] != "wrist_relative_max_distance_v1":
    raise ValueError("Static model preprocessing does not match.")
static_letters = static_checkpoint["letters"]
static_model = build_model(len(static_letters))
static_model.load_state_dict(static_checkpoint["state_dict"])
static_model.eval()

# ---- motion model ---------------------------------------------------------
motion_checkpoint = torch.load(MOTION_FILE, map_location="cpu", weights_only=True)
if motion_checkpoint["preprocessing"] != "shape_wrist_size_presence_v1":
    raise ValueError("Motion model preprocessing does not match.")
motion_letters = motion_checkpoint["letters"]
sample_hz = motion_checkpoint["sample_hz"]
motion_model = MotionModel(len(motion_letters))
motion_model.load_state_dict(motion_checkpoint["state_dict"])
motion_model.eval()

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(ROOT / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)


def frame_features(result, aspect):
    """67 values per frame, same as the extractors. Returns (row, tracked)."""
    row = np.zeros(67, dtype=np.float32)

    if not (result.hand_landmarks and result.handedness):
        return row, False

    hand = result.hand_landmarks[0]
    side = result.handedness[0][0].category_name

    points = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
    if side == "Left":
        points[:, 0] = 1.0 - points[:, 0]

    try:
        shape = prepare_coordinates(points.reshape(-1), image_aspect_ratio=aspect)
    except ValueError:
        return row, False

    corrected = points.copy()
    corrected[:, 1] *= aspect
    row[:63] = shape
    row[63:65] = corrected[0, :2]
    row[65] = np.linalg.norm(corrected - corrected[0], axis=1).max()
    row[66] = 1.0
    return row, True


def static_prediction(row):
    with torch.inference_mode():
        scores = torch.softmax(static_model(torch.from_numpy(row[:63]).unsqueeze(0)), dim=1)
        best_score, best_index = scores[0].max(dim=0)
    return static_letters[best_index.item()], best_score.item()


def classify_motion(rows, times):
    """Returns (message, colour)."""
    if len(rows) < 5:
        return "Motion clip too short - try again", (0, 255, 255)

    features = np.stack(rows)
    times = np.asarray(times, dtype=np.float64)

    detected = features[:, 66].mean()
    if detected < MOTION_MIN_DETECTED:
        return (
            f"Hand tracked in only {detected:.0%} of frames - try again",
            (0, 255, 255),
        )

    grid = np.arange(times[0], times[-1] + 1e-8, 1 / sample_hz)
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
        + "  ".join(f"{l}:{float(p):.0%}" for l, p in zip(motion_letters, probabilities))
    )

    if score < MOTION_MIN_SCORE:
        return f"Motion uncertain: top guess {letter} ({score:.0%})", (0, 255, 255)
    if letter in ("J", "Z"):
        return f"Motion letter: {letter} ({score:.0%})", (0, 255, 0)
    return f"Motion model says still letter {letter} - no J/Z motion", (0, 200, 255)


camera = cv2.VideoCapture(0)
last_timestamp = -1

state = "idle"  # idle, countdown, capturing
countdown_until = 0.0
capture_start = 0.0
rows, times = [], []
motion_message = ""
motion_colour = (255, 255, 255)
motion_message_until = 0.0

try:
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Click the camera window to use the controls.")
    print("R: motion capture for J/Z | SPACE: stop | Q: quit")

    with vision.HandLandmarker.create_from_options(options) as tracker:
        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a camera frame.")
                break

            now = time.monotonic()
            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp = max(int(now * 1000), last_timestamp + 1)
            last_timestamp = timestamp
            result = tracker.detect_for_video(image, timestamp)

            row, tracked = frame_features(result, height / width)

            if state == "countdown" and now >= countdown_until:
                state = "capturing"
                capture_start = now
                rows, times = [], []

            if state == "capturing":
                rows.append(row)
                times.append(now - capture_start)
                if now - capture_start >= MAX_CAPTURE_SECONDS:
                    motion_message, motion_colour = classify_motion(rows, times)
                    motion_message_until = time.monotonic() + RESULT_SECONDS
                    state = "idle"

            # ---- what to show --------------------------------------------
            if state == "countdown":
                text = f"Get ready for J/Z: {countdown_until - now:.1f}s"
                colour = (0, 255, 255)
            elif state == "capturing":
                text = f"RECORDING motion {now - capture_start:.1f}s - SPACE to stop"
                colour = (0, 0, 255)
            elif motion_message and now < motion_message_until:
                text = motion_message
                colour = motion_colour
            elif tracked:
                letter, score = static_prediction(row)
                if score >= STATIC_MIN_SCORE:
                    text = f"Letter: {letter} | Score: {score:.0%}"
                    colour = (0, 255, 0)
                else:
                    text = f"Uncertain | Top guess: {letter} ({score:.0%})"
                    colour = (0, 255, 255)
            else:
                text = "Show one hand"
                colour = (0, 255, 255)

            if result.hand_landmarks:
                for point in result.hand_landmarks[0]:
                    pixel = (int(point.x * width), int(point.y * height))
                    cv2.circle(frame, pixel, 4, (0, 0, 255), -1)

            display = cv2.flip(frame, 1)

            cv2.putText(display, text, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, 2)
            cv2.putText(display, "Press R for J / Z (motion) | Q: quit", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("AIROST Combined Letters", display)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("r"), ord("R")) and state == "idle":
                state = "countdown"
                countdown_until = time.monotonic() + COUNTDOWN_SECONDS
                motion_message = ""
            elif key == 32 and state == "capturing":
                motion_message, motion_colour = classify_motion(rows, times)
                motion_message_until = time.monotonic() + RESULT_SECONDS
                state = "idle"
finally:
    camera.release()
    cv2.destroyAllWindows()
