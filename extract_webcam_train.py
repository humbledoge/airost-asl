from pathlib import Path
import csv
import random

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Locations relative to this script.
ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "webcam_train"
MODEL = ROOT / "hand_landmarker.task"
OUTPUT = ROOT / "landmarks_webcam_train.csv"

LETTERS = [
    "A", "I", "T", "M", "N", "O", "R", "S",
    "U", "V", "W", "J", "Z", "space",
]
IMAGES_PER_LETTER = 250

# Fixed seed makes the image selection reproducible.
rng = random.Random(42)

if not MODEL.is_file():
    raise FileNotFoundError(f"Tracking model missing: {MODEL}")

# Check every folder before starting.
for letter in LETTERS:
    if not (DATASET / letter).is_dir():
        raise FileNotFoundError(f"Letter folder missing: {DATASET / letter}")

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(MODEL)),
    # These are separate photos, not consecutive video frames.
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)

rows = []

with vision.HandLandmarker.create_from_options(options) as tracker:
    for letter in LETTERS:
        files = sorted(
            path for path in (DATASET / letter).iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

        if not files:
            raise RuntimeError(f"No images found for {letter}")

        selected = rng.sample(files, min(IMAGES_PER_LETTER, len(files)))
        detected = 0
        unreadable = 0

        print(f"\nProcessing {letter}: {len(selected)} images...", flush=True)

        for index, path in enumerate(selected, start=1):
            frame = cv2.imread(str(path))

            if frame is None:
                unreadable += 1
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )

            result = tracker.detect(image)

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                hand_side = result.handedness[0][0].category_name

                aspect_ratio = frame.shape[0] / frame.shape[1]
                coordinates = []
                for point in hand:
                    x = 1.0 - point.x if hand_side == "Left" else point.x
                    coordinates.extend([x, point.y * aspect_ratio, point.z])
                    
                source = path.relative_to(DATASET).as_posix()
                rows.append([letter, source] + coordinates)
                detected += 1

            if index % 25 == 0:
                print(f"  Checked {index}/{len(selected)}", flush=True)

        print(
            f"{letter}: hand detected in {detected}/{len(selected)} images; "
            f"{unreadable} unreadable",
            flush=True,
        )

# Each row contains a label, original image path and 63 coordinates.
header = ["label", "source_image"] + [
    f"{axis}{point}"
    for point in range(21)
    for axis in ("x", "y", "z")
]

with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(header)
    writer.writerows(rows)

print(f"\nFinished! Saved {len(rows)} examples to:")
print(OUTPUT)