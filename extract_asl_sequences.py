from pathlib import Path
import json

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from model_utils import prepare_coordinates


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "sequence_videos"
OUTPUT = ROOT / "sequence_landmarks"
OUTPUT.mkdir(parents=True, exist_ok=True)

videos = sorted(INPUT.rglob("*.avi"))

if not videos:
    raise RuntimeError("No AVI files found in sequence_videos.")

saved = 0
review = []

for path in videos:
    relative = path.relative_to(INPUT)
    metadata_path = path.with_suffix(".json")

    if not metadata_path.exists():
        print(f"SKIPPED: {relative} — missing JSON metadata")
        continue

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    label = metadata["label"]
    times = np.asarray(
        metadata["frame_timestamps_seconds"], dtype=np.float64
    )

    if (
        times.ndim != 1
        or len(times) == 0
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        print(f"SKIPPED: {relative} — invalid timestamps")
        continue

    # A new tracker for every clip prevents tracking across unrelated videos.
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(ROOT / "hand_landmarker.task")
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    capture = cv2.VideoCapture(str(path))
    features = []
    detected = 0
    last_timestamp = -1

    try:
        with vision.HandLandmarker.create_from_options(options) as tracker:
            while True:
                success, frame = capture.read()
                if not success:
                    break

                index = len(features)
                if index >= len(times):
                    raise ValueError("More video frames than timestamps.")

                height, width = frame.shape[:2]
                aspect = height / width

                timestamp = max(
                    round(float(times[index]) * 1000),
                    last_timestamp + 1,
                )
                last_timestamp = timestamp

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )
                result = tracker.detect_for_video(image, timestamp)

                # 63 hand-shape values + wrist x/y + size + presence flag.
                # Keep missing frames instead of shortening the sequence.
                row = np.zeros(67, dtype=np.float32)

                if result.hand_landmarks and result.handedness:
                    hand = result.hand_landmarks[0]
                    side = result.handedness[0][0].category_name

                    points = np.array(
                        [[p.x, p.y, p.z] for p in hand],
                        dtype=np.float32,
                    )
                    if side == "Left":
                        points[:, 0] = 1.0 - points[:, 0]

                    try:
                        shape = prepare_coordinates(
                            points.reshape(-1),
                            image_aspect_ratio=aspect,
                        )

                        corrected = points.copy()
                        corrected[:, 1] *= aspect
                        wrist = corrected[0, :2]
                        size = np.linalg.norm(
                            corrected - corrected[0], axis=1
                        ).max()

                        row[:63] = shape
                        row[63:65] = wrist
                        row[65] = size
                        row[66] = 1.0
                        detected += 1

                    except ValueError:
                        pass

                features.append(row)

        if len(features) != len(times):
            raise ValueError(
                f"{len(features)} readable frames but {len(times)} timestamps."
            )

        if detected == 0:
            raise ValueError("No usable hand landmarks detected.")

        destination = OUTPUT / relative.with_suffix(".npz")
        destination.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            destination,
            features=np.stack(features),
            timestamps=times,
            label=np.asarray(label),
            signer=np.asarray(metadata["signer"]),
            session=np.asarray(metadata["session"]),
            source_video=np.asarray(str(relative)),
            preprocessing=np.asarray("shape_wrist_size_presence_v1"),
        )

        coverage = detected / len(features)
        saved += 1

        print(
            f"{relative}: {len(features)} frames, "
            f"hand detected {coverage:.0%}"
        )

        # A review flag, not an automatic rejection.
        if coverage < 0.80:
            review.append(str(relative))

    except (ValueError, RuntimeError) as error:
        print(f"SKIPPED: {relative} — {error}")

    finally:
        capture.release()

print(f"\nFinished: saved {saved}/{len(videos)} sequences.")
print(f"Output folder: {OUTPUT}")

if review:
    print("\nReview these clips: hand detected in under 80% of frames.")
    for name in review:
        print(f"  {name}")
        