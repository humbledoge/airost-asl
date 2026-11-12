import cv2

# 0 selects the default webcam.
camera = cv2.VideoCapture(0)

try:
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read a camera frame.")
            break

        # Mirror the image so it feels like looking in a mirror.
        frame = cv2.flip(frame, 1)

        cv2.imshow("AIROST Webcam - Press Q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.release()
    cv2.destroyAllWindows()