"""Live test of the motion classifier (J / Z / still I / still D).

Works like the recorder: you start a short capture, make ONE sign, stop,
and the model classifies the whole clip. This matches how it was trained
(one complete letter per clip), so it is more reliable than guessing
frame by frame.

Run:
    python .\\live_asl_motion.py

Controls (click the camera window first):
    R      start (2-second countdown, then capture)
    SPACE  stop and classify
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

from model_utils import prepare_coordinates
from train_asl_motion import MotionModel


ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "asl_motion_model.pt"

COUNTDOWN_SECONDS = 2.0
MAX_CAPTURE_SECONDS = 4.0
MIN_DETECTED_FRACTION = 0.50
MIN_CONFIDENCE = 0.60

torch.set_num_threads(2)

checkpoint = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)

if checkpoint["preprocessing"] != "shape_wrist_size_presence_v1":
    raise ValueError("Model preprocessing does not match this program.")

letters = checkpoint["letters"]
sample_hz = checkpoint["sample_hz"]

model = MotionModel(len(letters))
model.load_state_dict(checkpoint["state_dict"])
model.eval()

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(ROOT / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)


def frame_features(result, aspect):
    """Same 67 values per frame as extract_asl_motion.py."""
    row = np.zeros(67, dtype=np.float32)

    if not (result.hand_landmarks and result.handedness):
        return row, False

    hand = result.hand_landmarks[0]
    side = result.handedness[0][0].category_name

    points = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
    if side == "Left":
        points[:, 0] = 1.0 - points[:, 0]

    try:
        shape = prepare_coordinates(
            points.reshape(-1), image_aspect_ratio=aspect
        )
    except ValueError:
        return row, False

    corrected = points.copy()
    corrected[:, 1] *= aspect
    row[:63] = shape
    row[63:65] = corrected[0, :2]
    row[65] = np.linalg.norm(corrected - corrected[0], axis=1).max()
    row[66] = 1.0
    return row, True


def classify(rows, times):
    """Classify one captured clip. Returns (message, colour)."""
    if len(rows) < 5:
        return "Clip too short - try again", (0, 255, 255)

    features = np.stack(rows)
    times = np.asarray(times, dtype=np.float64)

    detected = features[:, 66].mean()
    if detected < MIN_DETECTED_FRACTION:
        return (
            f"Hand tracked in only {detected:.0%} of frames - try again",
            (0, 255, 255),
        )

    # Same 15 Hz nearest-frame sampling as training.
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
        probabilities = torch.softmax(model(x, lengths), dim=1)[0]

    best = int(probabilities.argmax())
    score = float(probabilities[best])
    summary = "  ".join(
        f"{letter}:{float(p):.0%}" for letter, p in zip(letters, probabilities)
    )
    print(f"Result: {letters[best]} ({score:.0%}) | {summary}")

    if score >= MIN_CONFIDENCE:
        return f"Result: {letters[best]} ({score:.0%})", (0, 255, 0)
    return f"Uncertain: top guess {letters[best]} ({score:.0%})", (0, 255, 255)


camera = cv2.VideoCapture(0)
last_timestamp = -1

state = "idle"  # idle, countdown, capturing
countdown_until = 0.0
capture_start = 0.0
rows, times = [], []
result_text = "Press R to record one sign"
result_colour = (255, 255, 255)

try:
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Click the camera window to use the controls.")
    print("R: start | SPACE: stop and classify | Q: quit")
    print(f"Model knows: {', '.join(letters)}")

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
                    result_text, result_colour = classify(rows, times)
                    state = "idle"

            if result.hand_landmarks:
                for point in result.hand_landmarks[0]:
                    pixel = (int(point.x * width), int(point.y * height))
                    cv2.circle(frame, pixel, 4, (0, 0, 255), -1)

            display = cv2.flip(frame, 1)

            if state == "countdown":
                status = f"Get ready: {countdown_until - now:.1f}s"
                colour = (0, 255, 255)
            elif state == "capturing":
                status = f"RECORDING {now - capture_start:.1f}s - SPACE to stop"
                colour = (0, 0, 255)
            else:
                status = result_text
                colour = result_colour

            cv2.putText(
                display, status, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2,
            )
            cv2.putText(
                display,
                f"Letters: {' '.join(letters)} | R: start | Q: quit",
                (15, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
            )
            cv2.imshow("AIROST Live Motion Test", display)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("r"), ord("R")) and state == "idle":
                state = "countdown"
                countdown_until = time.monotonic() + COUNTDOWN_SECONDS
                result_text = "Get ready..."
                result_colour = (0, 255, 255)
            elif key == 32 and state == "capturing":
                result_text, result_colour = classify(rows, times)
                state = "idle"
finally:
    camera.release()
    cv2.destroyAllWindows()
