import cv2
import mediapipe as mp
import time
#mp hands and drawing utils
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

#main function to capture video and process hand landmarks
def main():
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
    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    ) as hands:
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
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    #get the coordinates of the fingertips and label them on the image
                    finger_tips = {
                        "Thumb": hand_landmarks.landmark[4],
                        "Index": hand_landmarks.landmark[8],
                        "Middle": hand_landmarks.landmark[12],
                        "Ring": hand_landmarks.landmark[16],
                        "Pinky": hand_landmarks.landmark[20]
                    }
                    #label the fingertips on the image
                    for name, landmark in finger_tips.items():
                        x = int(landmark.x * w)
                        y = int(landmark.y * h)
                        cv2.putText(img, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow("Image", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

#run main
if __name__ == "__main__":
    main()
