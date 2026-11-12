from pathlib import Path

import cv2
import mediapipe as mp
import torch
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from model_utils import build_model, prepare_coordinates, THUMB_DISTANCE_INPUT_SIZE

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "asl_static_thumb_model.pt"

checkpoint = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
letters = checkpoint["letters"]
model = build_model(len(letters), input_size=THUMB_DISTANCE_INPUT_SIZE)
model.load_state_dict(checkpoint["state_dict"])
model.eval()

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(ROOT / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)

with vision.HandLandmarker.create_from_options(options) as tracker:
    for expected in ("A", "I", "T","M","N","O","R","S","T","U","W","J","Z","space"):
        photos = sorted((ROOT / "webcam_test" / expected).glob("*.jpg"))
        correct = 0
        skipped = 0

        for path in photos:
            frame = cv2.imread(str(path))
            if frame is None:
                skipped += 1
                continue

            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = tracker.detect(image)

            if not result.hand_landmarks or not result.handedness:
                skipped += 1
                continue

            hand = result.hand_landmarks[0]
            hand_side = result.handedness[0][0].category_name
            coordinates = []
            for point in hand:
                x = 1.0 - point.x if hand_side == "Left" else point.x
                coordinates.extend([x, point.y, point.z])

            features = prepare_coordinates(
                coordinates,
                image_aspect_ratio=height / width,
                include_thumb_distances=True,
            )
            inputs = torch.from_numpy(features).unsqueeze(0)

            with torch.inference_mode():
                scores = torch.softmax(model(inputs), dim=1)
                score, index = scores[0].max(dim=0)

            predicted = letters[index.item()]
            correct += int(predicted == expected)
            print(f"{path.name}: {expected} -> {predicted} ({score.item():.0%})")

        print(f"{expected}: {correct}/{len(photos)} correct, {skipped} skipped\n")