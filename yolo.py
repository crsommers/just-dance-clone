from ultralytics import YOLO
from PIL import Image, ImageTk
import cv2

# Load YOLO26n pose estimation model
model = YOLO("yolo26n-pose.pt")

# Keypoints in COCO format for reference
kpts = {
    'nose': 0,
    'left_eye': 1,
    'right_eye': 2,
    'left_ear': 3,
    'right_ear': 4,
    'left_shoulder': 5,
    'right_shoulder': 6,
    'left_elbow': 7,
    'right_elbow': 8,
    'left_wrist': 9,
    'right_wrist': 10,
    'left_hip': 11,
    'right_hip': 12,
    'left_knee': 13,
    'right_knee': 14,
    'left_ankle': 15,
    'right_ankle': 16
}
connections = {
    (kpts['nose'], kpts['left_eye']),
    (kpts['nose'], kpts['right_eye']),
    (kpts['left_eye'], kpts['left_ear']),
    (kpts['right_eye'], kpts['right_ear']),
    (kpts['left_shoulder'], kpts['right_shoulder']),
    (kpts['left_shoulder'], kpts['left_elbow']),
    (kpts['left_elbow'], kpts['left_wrist']),
    (kpts['right_shoulder'], kpts['right_elbow']),
    (kpts['right_elbow'], kpts['right_wrist']),
    (kpts['left_shoulder'], kpts['left_hip']),
    (kpts['right_shoulder'], kpts['right_hip']),
    (kpts['left_hip'], kpts['right_hip']),
    (kpts['left_hip'], kpts['left_knee']),
    (kpts['left_knee'], kpts['left_ankle']),
    (kpts['right_hip'], kpts['right_knee']),
    (kpts['right_knee'], kpts['right_ankle'])
}

class PoseVideo:
    def __init__(self, display):
        self.display = display
        self.cap = None
        self.after_id = None
        self.photo = None

    def start(self):
        if self.cap is not None:
            return
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("Unable to open camera.")

        self.cap = cap
        self.after_id = self.display.after(0, self._update)
    
    def stop(self):
        if self.after_id is not None:
            self.display.after_cancel(self.after_id)
            self.after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.photo = None
        self.display.configure(image="")
    
    def find_available_cameras(self):
        available_indices = []
        max_to_test = 3
        for index in range(max_to_test):
            cap = cv2.VideoCapture(index)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available_indices.append(index)
                cap.release()        
        return available_indices
    
    def select_camera(self, camera_index):
        self.stop()
        self.cap = cv2.VideoCapture(camera_index)
    
    def _update(self):
        self.after_id
        if self.cap is None:
            return
        
        ret, frame = self.cap.read()
        if not ret:
            self.stop()
            self.display.configure(text="Unable to read from camera.")
            return
        
        #switch verbose to true to see terminal output of model
        results = model(frame.copy(), verbose=False)
        frame.fill(0)
        for result in results:
            if result.keypoints is not None:
                poses = result.keypoints.xy.cpu().numpy()
                for keypoints in poses:
                    points = [(int(x), int(y)) for x, y in keypoints]
                    for start, end in connections:
                        cv2.line(frame, points[start], points[end], (255, 0, 0), 2)
                    for point in points:
                        cv2.circle(frame, point, 5, (0, 255, 0), -1)
        
        height, width = frame.shape[:2]
        scale = min(1080 / width, 720 / height)
        frame = cv2.resize(frame, (int(width * scale), int(height * scale)))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.flip(frame, 1)
        self.photo = ImageTk.PhotoImage(Image.fromarray(frame))
        self.display.configure(image=self.photo, text="")
        self.after_id = self.display.after(10, self._update)