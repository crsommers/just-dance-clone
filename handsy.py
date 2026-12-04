import cv2
import mediapipe as mp
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
HAND_MODEL_PATH = BASE_DIR / "hand_landmarker.task"
mp_vision = mp.tasks.vision
HAND_CONNECTIONS = tuple(
    (int(connection.start), int(connection.end))
    for connection in mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
)

#main function to capture video and process hand landmarks
def main():
    if not HAND_MODEL_PATH.is_file():
        print(f"Could not find hand model: {HAND_MODEL_PATH}")
        return

    cap = None
    for camera_index in (0, 1, 2):
        candidate = cv2.VideoCapture(camera_index)
        if candidate.isOpened():
            cap = candidate
            break
        candidate.release()

#check if a camera was successfully opened
    if cap is None:
        print("Could not open a camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

#process video frames and detect hand landmarks
    hand_tracker = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
        )
    )
    timestamp_ms = 0
    try:
        while True:
            attempt = 0
            success, img = cap.read()
            while not success and attempt < 5:
                time.sleep(0.1)
                success, img = cap.read()
                attempt += 1
                #checks if the image was successfully captured after 5 attempts
            if not success:
                print("Failed to capture image after 5 attempts.")
                break

            #flip the image for a mirror view and process it
            img = cv2.flip(img, 1)
            h, w, c = img.shape
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms += 33
            results = hand_tracker.detect_for_video(mp_image, timestamp_ms)

            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    points = [
                        (int(landmark.x * w), int(landmark.y * h))
                        for landmark in hand_landmarks
                    ]
                    for start, end in HAND_CONNECTIONS:
                        cv2.line(img, points[start], points[end], (0, 255, 0), 2)
                    for point in points:
                        cv2.circle(img, point, 3, (0, 0, 255), -1)
                    #get the coordinates of the fingertips and label them on the image
                    finger_tips = {
                        "Thumb": hand_landmarks[4],
                        "Index": hand_landmarks[8],
                        "Middle": hand_landmarks[12],
                        "Ring": hand_landmarks[16],
                        "Pinky": hand_landmarks[20],
                    }
                    #label the fingertips on the image
                    for name, landmark in finger_tips.items():
                        x = int(landmark.x * w)
                        y = int(landmark.y * h)
                        cv2.putText(img, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow("Image", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        hand_tracker.close()
        cap.release()
        cv2.destroyAllWindows()

#run main
if __name__ == "__main__":
    main()
