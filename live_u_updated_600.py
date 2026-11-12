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

torch.set_num_threads(2)

# Load the letter model YOU trained.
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

# Load MediaPipe's supporting hand tracker.
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(ROOT / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)

camera = cv2.VideoCapture(0)
last_timestamp = -1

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

            text = "Show one hand"
            colour = (0, 255, 255)

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                hand_side = result.handedness[0][0].category_name

                coordinates = []

                for point in hand:
                    # Mirror left-hand coordinates to resemble a right hand.
                    x = 1.0 - point.x if hand_side == "Left" else point.x
                    coordinates.extend([x, point.y, point.z])

                try:
                    # Same preparation as training, adjusted for frame shape.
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

                    if score >= MIN_SCORE:
                        text = f"Letter: {letter} | Score: {score:.0%}"
                        colour = (0, 255, 0)
                    else:
                        text = f"Uncertain | Top guess: {letter} ({score:.0%})"

                except ValueError:
                    text = "Tracking unclear - reposition hand"

                # Draw the tracked hand points.
                for point in hand:
                    pixel = (int(point.x * width), int(point.y * height))
                    cv2.circle(frame, pixel, 4, (0, 0, 255), -1)

            # Mirror the display after processing.
            display = cv2.flip(frame, 1)

            cv2.putText(
                display, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, 2,
            )
            cv2.putText(
                display, "24 static letters | Q: quit", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )

            cv2.imshow("AIROST Live Letter Recognition", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
finally:
    camera.release()
    cv2.destroyAllWindows()