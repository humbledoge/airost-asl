"""Live test of the word model (asl_word_model.pt).

Press R, fingerspell ONE word (for example C-A-T), press SPACE, and the
model prints what it read. It uses the same features and the same CTC
beam search as training.

Run:
    python .\\live_word_test.py

Controls (click the camera window first):
    R      start (2-second countdown, then capture)
    SPACE  stop and read the word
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

from ctc_beam_decoder import beam_decode
from model_utils import prepare_coordinates
from train_asl_sequence import SequenceModel


ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "asl_word_model.pt"

COUNTDOWN_SECONDS = 2.0
MAX_CAPTURE_SECONDS = 10.0
MIN_DETECTED_FRACTION = 0.40
BEAM_SIZE = 25

torch.set_num_threads(2)

checkpoint = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
if checkpoint["preprocessing"] != "shape_wrist_size_presence_v1":
    raise ValueError("Model preprocessing does not match this program.")

letters = checkpoint["letters"]
sample_hz = checkpoint["sample_hz"]
trained_words = checkpoint.get("words", [])

model = SequenceModel()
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
    """Same 67 values per frame as extract_asl_sequences.py."""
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


def read_word(rows, times):
    if len(rows) < 10:
        return "Clip too short - try again", (0, 255, 255)

    features = np.stack(rows)
    times = np.asarray(times, dtype=np.float64)

    detected = features[:, 66].mean()
    if detected < MIN_DETECTED_FRACTION:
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
        scores = model(x, lengths).log_softmax(dim=-1)[0].numpy()

    word = beam_decode(scores, letters, beam_size=BEAM_SIZE)
    print(f"Read: {word or '(nothing)'} | hand tracked in {detected:.0%} of frames")
    return f"Read: {word or '(nothing)'}  (tracked {detected:.0%})", (0, 255, 0)


camera = cv2.VideoCapture(0)
last_timestamp = -1

state = "idle"  # idle, countdown, capturing
countdown_until = 0.0
capture_start = 0.0
rows, times = [], []
status_text = "Press R, spell a word, press SPACE"
status_colour = (255, 255, 255)

try:
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Click the camera window to use the controls.")
    print("R: start | SPACE: stop and read | Q: quit")
    print(f"Model trained on: {', '.join(trained_words) or 'unknown'}")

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

            row = frame_features(result, height / width)

            if state == "countdown" and now >= countdown_until:
                state = "capturing"
                capture_start = now
                rows, times = [], []

            if state == "capturing":
                rows.append(row)
                times.append(now - capture_start)
                if now - capture_start >= MAX_CAPTURE_SECONDS:
                    status_text, status_colour = read_word(rows, times)
                    state = "idle"

            if result.hand_landmarks:
                for point in result.hand_landmarks[0]:
                    pixel = (int(point.x * width), int(point.y * height))
                    cv2.circle(frame, pixel, 4, (0, 0, 255), -1)

            display = cv2.flip(frame, 1)

            if state == "countdown":
                text = f"Get ready: {countdown_until - now:.1f}s"
                colour = (0, 255, 255)
            elif state == "capturing":
                text = f"RECORDING {now - capture_start:.1f}s - SPACE to stop"
                colour = (0, 0, 255)
            else:
                text = status_text
                colour = status_colour

            cv2.putText(display, text, (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
            cv2.putText(display, "R: start | SPACE: stop | Q: quit", (15, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.imshow("AIROST Live Word Test", display)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("r"), ord("R")) and state == "idle":
                state = "countdown"
                countdown_until = time.monotonic() + COUNTDOWN_SECONDS
                status_text = "Get ready..."
                status_colour = (0, 255, 255)
            elif key == 32 and state == "capturing":
                status_text, status_colour = read_word(rows, times)
                state = "idle"
finally:
    camera.release()
    cv2.destroyAllWindows()
