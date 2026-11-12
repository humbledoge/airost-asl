from pathlib import Path
from time import time_ns

import cv2

ROOT = Path(__file__).resolve().parent
LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"

letter = input("Letter to capture: ").strip()
letter = "space" if letter.lower() == "space" else letter.upper()

if letter not in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["space"]:
    raise SystemExit("Enter a letter A–Z or type space.")

split = input("Use these photos for train or test? ").strip().lower()
if split not in {"train", "test"}:
    raise SystemExit("Enter train or test.")

hand = input("Actual signing hand: left or right? ").strip().lower()
if hand not in {"left", "right"}:
    raise SystemExit("Enter left or right.")

session_id = time_ns()

folder = ROOT / f"webcam_{split}" / letter
folder.mkdir(parents=True, exist_ok=True)

camera = cv2.VideoCapture(0)
try:
    if not camera.isOpened():
        raise RuntimeError("Could not open the webcam.")

    while True:
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("Could not read a webcam frame.")

        preview = cv2.flip(frame, 1)
        cv2.imshow(f"Capture {letter} - S to save, Q to quit", preview)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("s"):
            path = folder / f"{letter}_{hand}_{session_id}_{time_ns()}.jpg"
            if cv2.imwrite(str(path), frame):
                print(f"Saved {path.name}")
            else:
                print(f"Could not save {path.name}")
finally:
    camera.release()
    cv2.destroyAllWindows()