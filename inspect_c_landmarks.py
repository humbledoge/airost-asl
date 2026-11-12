from pathlib import Path

import cv2
import mediapipe as mp
import torch
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from model_utils import build_model, prepare_coordinates


ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "asl_static_mns_2x_model.pt"

PHOTO_NAMES = [
    "C_1794064521394290300.jpg",
    "C_1794064518736140300.jpg",
    "C_1794064530999458600.jpg",
]

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17),
    (17, 18), (18, 19), (19, 20),
]

checkpoint = torch.load(
    MODEL_FILE, map_location="cpu", weights_only=True
)
letters = checkpoint["letters"]

model = build_model(len(letters))
model.load_state_dict(checkpoint["state_dict"])
model.eval()

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(ROOT / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)

try:
    with vision.HandLandmarker.create_from_options(options) as tracker:
        for photo_number, name in enumerate(PHOTO_NAMES, start=1):
            path = ROOT / "webcam_test" / "C" / name
            frame = cv2.imread(str(path))

            if frame is None:
                print(f"Could not read: {path}")
                continue

            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )
            result = tracker.detect(image)

            # Enlarge the display only, not the detection input.
            display = cv2.resize(frame, (width * 2, height * 2))
            title = f"Photo {photo_number}: No hand detected"

            if result.hand_landmarks and result.handedness:
                hand = result.hand_landmarks[0]
                hand_side = result.handedness[0][0].category_name

                # Identical preprocessing to the baseline photo tester.
                coordinates = []
                for point in hand:
                    x = 1.0 - point.x if hand_side == "Left" else point.x
                    coordinates.extend([x, point.y, point.z])

                features = prepare_coordinates(
                    coordinates,
                    image_aspect_ratio=height / width,
                )
                inputs = torch.from_numpy(features).unsqueeze(0)

                with torch.inference_mode():
                    scores = torch.softmax(model(inputs), dim=1)
                    score, index = scores[0].max(dim=0)

                predicted = letters[index.item()]
                title = (
                    f"Photo {photo_number}: C -> {predicted} "
                    f"({score.item():.1%}) | Hand: {hand_side}"
                )

                # Draw original image coordinates, without mirroring.
                pixels = [
                    (int(p.x * width * 2), int(p.y * height * 2))
                    for p in hand
                ]

                for start, end in CONNECTIONS:
                    cv2.line(
                        display, pixels[start], pixels[end],
                        (0, 255, 0), 2,
                    )

                for number, pixel in enumerate(pixels):
                    cv2.circle(display, pixel, 4, (0, 0, 255), -1)
                    position = (pixel[0] + 6, pixel[1] - 6)

                    # Black outline keeps white numbers readable.
                    cv2.putText(
                        display, str(number), position,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 0), 3,
                    )
                    cv2.putText(
                        display, str(number), position,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1,
                    )

            print(f"{name}: {title}")

            cv2.rectangle(
                display, (0, 0), (width * 2, 70),
                (0, 0, 0), -1,
            )
            cv2.putText(
                display, title, (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2,
            )
            cv2.putText(
                display, "Space: next photo | Q: quit", (15, 57),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1,
            )

            cv2.imshow("C landmark inspection", display)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
finally:
    cv2.destroyAllWindows()