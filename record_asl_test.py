from pathlib import Path
from datetime import datetime
import json
import re
import time

import cv2


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "sequence_test_videos"


def safe_name(text):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip())


signer = safe_name(input("Signer name, e.g. Jan: "))
word = input("Word to fingerspell, e.g. CAT: ").strip().upper()

if not signer:
    raise ValueError("Enter a signer name.")

if not word or any(letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" for letter in word):
    raise ValueError("Enter a word using only A-Z.")

session = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
folder = OUTPUT / signer / session / word
folder.mkdir(parents=True, exist_ok=True)

camera = cv2.VideoCapture(0)
writer = None
timestamps = []
video_path = None
started = None
countdown_until = None
take = 0


def finish_recording():
    global writer

    if writer is None:
        return

    writer.release()
    writer = None

    metadata = {
        "task": "fingerspelling",
        "label": word,
        "signer": signer,
        "session": session,
        "video": video_path.name,
        "frame_count": len(timestamps),
        "frame_timestamps_seconds": timestamps,
        "video_playback_fps": 30.0,
        "mirrored_video": False,
    }

    video_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {video_path.name}: {len(timestamps)} frames")


try:
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Click the camera window to use the controls.")
    print("R: start a 3-second countdown")
    print("SPACE: finish recording | Q: quit")

    while True:
        success, frame = camera.read()
        if not success:
            print("Could not read a camera frame.")
            break

        now = time.monotonic()

        if countdown_until is not None and now >= countdown_until:
            take += 1
            video_path = folder / f"{word}_{take:03d}.avi"
            height, width = frame.shape[:2]

            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                30.0,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError("Could not create the video file.")

            timestamps = []
            started = now
            countdown_until = None

        if writer is not None:
            # Save the original frame without text or mirroring.
            writer.write(frame)
            timestamps.append(now - started)
            status = f"RECORDING {word}: {now - started:.1f}s"
            colour = (0, 0, 255)
        elif countdown_until is not None:
            status = f"Get ready: {countdown_until - now:.1f}s"
            colour = (0, 255, 255)
        else:
            status = f"{signer} | Spell {word} | R: record"
            colour = (0, 255, 0)

        display = cv2.flip(frame, 1)
        cv2.putText(
            display, status, (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2,
        )
        cv2.putText(
            display, "SPACE: finish | Q: quit", (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
        )
        cv2.imshow("ASL Sequence Recorder", display)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q")):
            break
        elif key in (ord("r"), ord("R")):
            if writer is None and countdown_until is None:
                countdown_until = time.monotonic() + 3.0
        elif key == 32:
            finish_recording()
            countdown_until = None

finally:
    finish_recording()
    camera.release()
    cv2.destroyAllWindows()
    print(f"Recordings folder: {folder}")