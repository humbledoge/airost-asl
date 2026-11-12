from pathlib import Path
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Find the tracking model beside this script.
model_path = Path(__file__).parent / "hand_landmarker.task"

if not model_path.is_file():
    raise FileNotFoundError(
        "Place hand_landmarker.task in the same folder as this script."
    )

# Lines connecting the wrist, finger joints and palm.
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(model_path)),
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

            # OpenCV uses BGR colours; MediaPipe expects RGB.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            # Video processing needs increasing timestamps in milliseconds.
            timestamp = max(
                time.monotonic_ns() // 1_000_000,
                last_timestamp + 1,
            )
            last_timestamp = timestamp

            result = tracker.detect_for_video(image, timestamp)

            height, width = frame.shape[:2]

            for hand in result.hand_landmarks:
                # Convert relative coordinates into screen pixels.
                points = [
                    (int(point.x * width), int(point.y * height))
                    for point in hand
                ]

                for start, end in connections:
                    cv2.line(
                        frame, points[start], points[end], (0, 255, 0), 2
                    )

                for point in points:
                    cv2.circle(frame, point, 5, (0, 0, 255), -1)

            # Mirror only the display.
            display = cv2.flip(frame, 1)
            status = (
                "Hand detected" if result.hand_landmarks else "Show one hand"
            )
            cv2.putText(
                display, status, (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
            )

            cv2.imshow("AIROST Hand Tracking - Q to quit", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
finally:
    camera.release()
    cv2.destroyAllWindows()