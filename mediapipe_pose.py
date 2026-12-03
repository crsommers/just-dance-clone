"""MediaPipe full-body pose capture and body-relative dance recording.

Each saved joint is represented relative to the hip midpoint and normalized
by torso length rather than by an unsigned joint angle or a camera-space pixel
location. This keeps limb direction and torso lean while normalizing away
camera translation and uniform scale.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "pose_landmarker_full.task"
HAND_MODEL_PATH = BASE_DIR / "hand_landmarker.task"
SAVED_DANCES_PATH = BASE_DIR / "saved_dances"

POSE_FORMAT = "mediapipe_body_and_hands_relative_keypoints_v2"
BODY_KEYPOINT_COUNT = 33
HAND_KEYPOINT_COUNT = 21
LEFT_HAND_START = BODY_KEYPOINT_COUNT
RIGHT_HAND_START = LEFT_HAND_START + HAND_KEYPOINT_COUNT
KEYPOINT_COUNT = BODY_KEYPOINT_COUNT + 2 * HAND_KEYPOINT_COUNT
INFERENCE_MAX_WIDTH = 640
INFERENCE_MAX_HEIGHT = 480
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CONFIDENCE_THRESHOLD = 0.30
PREPARATION_COUNTDOWN_SECONDS = 5
SMOOTHING_ALPHA = 0.70
MAX_MISSING_POINT_FRAMES = 2
MAX_MISSING_POSE_FRAMES = 15
MAX_HAND_MISSING_FRAMES = 15
HAND_WRIST_ASSOCIATION_RADIUS = 1.25
MAX_NORMALIZED_COORDINATE = 4.5

mp_vision = mp.tasks.vision
mp_pose_landmarks = mp_vision.PoseLandmark
KPTS = {
    landmark.name.lower(): landmark.value
    for landmark in mp_pose_landmarks
}
CONNECTIONS = tuple(
    (int(connection.start), int(connection.end))
    for connection in mp_vision.PoseLandmarksConnections.POSE_LANDMARKS
)
HAND_CONNECTIONS = tuple(
    (int(connection.start), int(connection.end))
    for connection in mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
)
CONNECTIONS += (
    (KPTS["left_wrist"], LEFT_HAND_START),
    *((start + LEFT_HAND_START, end + LEFT_HAND_START) for start, end in HAND_CONNECTIONS),
    (KPTS["right_wrist"], RIGHT_HAND_START),
    *((start + RIGHT_HAND_START, end + RIGHT_HAND_START) for start, end in HAND_CONNECTIONS),
)


def _pose_reference(keypoints: np.ndarray) -> tuple[np.ndarray, float] | None:
    if keypoints.ndim != 2 or keypoints.shape[0] < BODY_KEYPOINT_COUNT or keypoints.shape[1] < 2:
        return None

    left_shoulder = KPTS["left_shoulder"]
    right_shoulder = KPTS["right_shoulder"]
    left_hip = KPTS["left_hip"]
    right_hip = KPTS["right_hip"]
    anchor_indices = (left_shoulder, right_shoulder, left_hip, right_hip)
    if not all(np.all(np.isfinite(keypoints[index, :2])) for index in anchor_indices):
        return None

    shoulder_midpoint = (keypoints[left_shoulder, :2] + keypoints[right_shoulder, :2]) * 0.5
    hip_midpoint = (keypoints[left_hip, :2] + keypoints[right_hip, :2]) * 0.5
    torso_length = float(np.linalg.norm(shoulder_midpoint - hip_midpoint))
    if not np.isfinite(torso_length) or torso_length < 1e-5:
        return None
    return hip_midpoint, torso_length


def normalize_keypoints(
    keypoints: Any,
    confidence: Any | None = None,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> list[list[float] | None] | None:
    """Convert one MediaPipe pose to hip-relative, torso-normalized coordinates.

    The origin is the midpoint of the hips. Positive x points right across the
    image and positive y points upward. Every coordinate is divided by the
    hip-midpoint-to-shoulder-midpoint distance (one torso length).

    Unlike an angle-only representation, signed x/y coordinates preserve
    which direction a limb points. Keeping the camera's 2D axes also preserves
    visible torso lean. Translation and uniform image scaling are removed.

    Returns 75 entries: 33 body landmarks followed by two 21-landmark hand
    slots, initially None. Body points with low confidence are also None.
    Returns None if torso anchors cannot establish a stable origin and scale.
    """
    points = np.asarray(keypoints, dtype=float)
    if points.ndim != 2 or points.shape[0] < BODY_KEYPOINT_COUNT or points.shape[1] < 2:
        return None

    conf: np.ndarray | None
    if confidence is None:
        conf = None
    else:
        conf = np.asarray(confidence, dtype=float).reshape(-1)

    def valid(index: int) -> bool:
        if index >= len(points) or not np.all(np.isfinite(points[index, :2])):
            return False
        if conf is not None:
            if index >= len(conf) or not np.isfinite(conf[index]) or conf[index] < threshold:
                return False
        return True

    # Both shoulders and both hips are required to establish torso origin/scale.
    anchors = (
        KPTS["left_shoulder"],
        KPTS["right_shoulder"],
        KPTS["left_hip"],
        KPTS["right_hip"],
    )
    if not all(valid(index) for index in anchors):
        return None

    reference = _pose_reference(points)
    if reference is None:
        return None
    hip_midpoint, torso_length = reference

    normalized: list[list[float] | None] = []
    for index in range(BODY_KEYPOINT_COUNT):
        if not valid(index):
            normalized.append(None)
            continue

        offset = points[index, :2] - hip_midpoint
        x = float(offset[0] / torso_length)
        y = float(-offset[1] / torso_length)
        if not np.isfinite(x) or not np.isfinite(y):
            normalized.append(None)
        elif abs(x) > MAX_NORMALIZED_COORDINATE or abs(y) > MAX_NORMALIZED_COORDINATE:
            # Reject impossible/outlier detections instead of letting a single
            # bad landmark distort the playback figure.
            normalized.append(None)
        else:
            normalized.append([round(x, 5), round(y, 5)])

    normalized.extend([None] * (KEYPOINT_COUNT - BODY_KEYPOINT_COUNT))
    return normalized


def _attach_hand_landmarks(
    pose_points: list[list[float] | None],
    body_keypoints: np.ndarray,
    body_confidence: np.ndarray,
    detected_hands: list[list[Any]],
    frame_width: int,
    frame_height: int,
) -> None:
    """Attach detected hands to the nearest body wrist."""
    reference = _pose_reference(body_keypoints)
    if reference is None:
        return []
    hip_midpoint, torso_length = reference

    wrist_indices = (KPTS["left_wrist"], KPTS["right_wrist"])
    candidates: list[tuple[float, np.ndarray]] = []
    for landmarks in detected_hands:
        hand_points = np.asarray([
            (landmark.x * frame_width, landmark.y * frame_height)
            for landmark in landmarks
        ])
        if hand_points.shape != (HAND_KEYPOINT_COUNT, 2):
            continue
        if not np.all(np.isfinite(hand_points[0])):
            continue
        distances = [
            float(np.linalg.norm(hand_points[0] - body_keypoints[wrist_index, :2]))
            for wrist_index in wrist_indices
            if np.all(np.isfinite(body_keypoints[wrist_index, :2]))
        ]
        if not distances:
            continue
        candidates.append((min(distances), hand_points))

    available_sides = {0, 1}
    for _, hand_points in sorted(candidates, key=lambda candidate: candidate[0]):
        available_wrist_distances = [
            (
                float(np.linalg.norm(hand_points[0] - body_keypoints[wrist_indices[side], :2])),
                side,
            )
            for side in available_sides
            if np.all(np.isfinite(body_keypoints[wrist_indices[side], :2]))
        ]
        if not available_wrist_distances:
            break
        wrist_distance, side = min(available_wrist_distances)
        if wrist_distance > torso_length * HAND_WRIST_ASSOCIATION_RADIUS:
            continue

        hand_start = LEFT_HAND_START if side == 0 else RIGHT_HAND_START
        wrist_index = wrist_indices[side]
        for landmark_index, point in enumerate(hand_points):
            offset = point - hip_midpoint
            x = float(offset[0] / torso_length)
            y = float(-offset[1] / torso_length)
            if (
                np.all(np.isfinite(point))
                and np.isfinite(x)
                and np.isfinite(y)
                and abs(x) <= MAX_NORMALIZED_COORDINATE
                and abs(y) <= MAX_NORMALIZED_COORDINATE
            ):
                pose_points[hand_start + landmark_index] = [round(x, 5), round(y, 5)]

        if pose_points[hand_start] is not None and pose_points[wrist_index] is None:
            pose_points[wrist_index] = pose_points[hand_start][:]
            body_keypoints[wrist_index] = hand_points[0]
            body_confidence[wrist_index] = 1.0
        available_sides.remove(side)

def compare_poses(
    target: list[list[float] | None],
    current: list[list[float] | None],
) -> float:
    """Return a simple 0-100 similarity score for two normalized poses.

    Only joints present in both poses are considered. The score is based on
    mean Euclidean landmark error in torso-length units; it is not a trained
    dance-quality metric. Returns zero when no landmark pairs are available.
    """
    errors: list[float] = []
    for target_point, current_point in zip(target, current):
        if target_point is None or current_point is None:
            continue
        if len(target_point) < 2 or len(current_point) < 2:
            continue
        a = np.asarray(target_point[:2], dtype=float)
        b = np.asarray(current_point[:2], dtype=float)
        if np.all(np.isfinite(a)) and np.all(np.isfinite(b)):
            errors.append(float(np.linalg.norm(a - b)))

    if not errors:
        return 0.0

    mean_error = sum(errors) / len(errors)
    # One torso length of average error maps to zero; exact matches map to 100.
    return round(max(0.0, 100.0 * (1.0 - mean_error)), 2)


class PoseVideo:
    """Capture MediaPipe full-body poses, draw the live skeleton, and record."""

    def __init__(self, display: Any):
        self.display = display
        self.cap: cv2.VideoCapture | None = None
        self.after_id: str | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.pose: Any | None = None
        self.hand_tracker: Any | None = None
        self.last_timestamp_ms = 0
        self.last_pose_reference: tuple[np.ndarray, float] | None = None

        self.recording = False
        self.recording_countdown_end: float | None = None
        self.awaiting_name = False
        self.new_dance: dict[str, Any] = {"format": POSE_FORMAT, "frames": []}
        self.last_record_time: float | None = None
        self.save_lock = threading.Lock()

        # Temporal smoothing suppresses landmark jitter and short occlusions.
        self._smooth_state: list[tuple[list[list[float] | None], list[int]]] = []
        self._last_smoothed_people: list[list[list[float] | None]] = []
        self._missing_people_frames = 0

    def start(self) -> None:
        """Open the camera and initialize MediaPipe's video pose tracker."""
        if self.cap is not None:
            return

        if not MODEL_PATH.is_file():
            raise RuntimeError(
                f"MediaPipe pose model file not found: {MODEL_PATH.name}. "
                "Place the model beside main.py and mediapipe_pose.py."
            )
        if not HAND_MODEL_PATH.is_file():
            raise RuntimeError(
                f"MediaPipe hand model file not found: {HAND_MODEL_PATH.name}. "
                "Place the model beside main.py and mediapipe_pose.py."
            )

        pose = mp_vision.PoseLandmarker.create_from_options(
            mp_vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        try:
            hand_tracker = mp_vision.HandLandmarker.create_from_options(
                mp_vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_hands=2,
                        min_hand_detection_confidence=0.35,
                        min_hand_presence_confidence=0.35,
                        min_tracking_confidence=0.35,
                )
            )
        except Exception:
            pose.close()
            raise

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            hand_tracker.close()
            pose.close()
            raise RuntimeError("Unable to open camera.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.cap = cap
        self.pose = pose
        self.hand_tracker = hand_tracker
        self.last_timestamp_ms = 0
        self.last_pose_reference = None
        self.after_id = self.display.after(0, self._update)

    def stop(self) -> None:
        """Stop updates and release the camera safely."""
        self.recording = False
        self.recording_countdown_end = None
        if self.after_id is not None:
            try:
                self.display.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        if self.pose is not None:
            self.pose.close()
            self.pose = None

        if self.hand_tracker is not None:
            self.hand_tracker.close()
            self.hand_tracker = None
        self.last_pose_reference = None

        self.photo = None
        try:
            self.display.configure(image="")
        except Exception:
            pass

    @property
    def current_poses(self) -> list[list[list[float] | None]]:
        return [
            [point[:] if point is not None else None for point in pose]
            for pose in self._last_smoothed_people
        ]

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
    
    def ask_recording(self) -> bool:
        return self.recording

    def toggle_recording(self, dance_name: Optional[str] = None) -> None:
        """Start/stop recording; called by Tkinter's right-click binding."""
        if self.cap is None:
            print("Start the camera before recording.")
            return
        self._toggle_recording(dance_name)

    def _toggle_recording(self, dance_name: Optional[str] = None) -> None:
        if self.awaiting_name:
            print("Finish naming the previous recording before starting another.")
            return

        if self.recording_countdown_end is not None:
            self.recording_countdown_end = None
            print("\nRecording countdown cancelled.")
            return

        if not self.recording:
            self.recording_countdown_end = (
                time.perf_counter() + PREPARATION_COUNTDOWN_SECONDS
            )
            self.new_dance = {"format": POSE_FORMAT, "frames": []}
            self.last_record_time = None
            self._smooth_state = []
            self._last_smoothed_people = []
            self._missing_people_frames = 0
            print(
                f"\nGet ready. Recording starts in "
                f"{PREPARATION_COUNTDOWN_SECONDS} seconds. "
                "Right-click again to cancel."
            )
            return

        self.recording = False
        self.awaiting_name = True
        print("\nRecording stopped.")
        dance_snapshot = {
            "format": POSE_FORMAT,
            "frames": list(self.new_dance["frames"]),
        }
        threading.Thread(
            target=self._prompt_and_save,
            args=(dance_snapshot, dance_name),
            daemon=True,
        ).start()

    def _prompt_and_save(
        self,
        dance: dict[str, Any],
        dance_name: Optional[str],
    ) -> None:
        if not dance_name:
            print("No name entered. The recording was not saved.")
            self.awaiting_name = False
            return
        if Path(dance_name).name != dance_name or dance_name in {".", ".."}:
            print("Invalid dance name. The recording was not saved.")
            self.awaiting_name = False
            return

        try:
            os.makedirs(SAVED_DANCES_PATH, exist_ok=True)
            with self.save_lock:
                dance_path = SAVED_DANCES_PATH / f"{dance_name}.json"
                with dance_path.open("w", encoding="utf-8") as file:
                    json.dump(dance, file, indent=2)
            print(f"Dance '{dance_name}' saved successfully ({len(dance['frames'])} frames).")
        except (OSError, json.JSONDecodeError, ValueError) as error:
            print(f"Could not save dance: {error}")
        finally:
            self.awaiting_name = False

    def _smooth_people(
        self,
        poses: list[list[list[float] | None]],
    ) -> list[list[list[float] | None]]:
        """Apply a light EMA and briefly hold joints through short occlusions."""
        if not poses:
            self._missing_people_frames += 1
            if self._missing_people_frames <= MAX_MISSING_POSE_FRAMES:
                return [
                    [point[:] if point is not None else None for point in pose]
                    for pose in self._last_smoothed_people
                ]
            self._smooth_state = []
            self._last_smoothed_people = []
            return []

        self._missing_people_frames = 0
        smoothed_people: list[list[list[float] | None]] = []
        next_state: list[tuple[list[list[float] | None], list[int]]] = []

        for person_index, pose in enumerate(poses):
            if person_index < len(self._smooth_state):
                previous_points, previous_missing = self._smooth_state[person_index]
            else:
                previous_points = [None] * KEYPOINT_COUNT
                previous_missing = [0] * KEYPOINT_COUNT

            current_points: list[list[float] | None] = []
            missing_counts: list[int] = []
            for joint_index, point in enumerate(pose):
                previous = previous_points[joint_index]
                if point is not None:
                    if previous is None:
                        filtered = point[:]
                    else:
                        alpha = SMOOTHING_ALPHA
                        filtered = [
                            round(alpha * point[axis] + (1.0 - alpha) * previous[axis], 5)
                            for axis in range(2)
                        ]
                    current_points.append(filtered)
                    missing_counts.append(0)
                else:
                    missed = previous_missing[joint_index] + 1
                    max_missing = (
                        MAX_HAND_MISSING_FRAMES
                        if joint_index >= BODY_KEYPOINT_COUNT
                        else MAX_MISSING_POINT_FRAMES
                    )
                    if previous is not None and missed <= max_missing:
                        held_point = previous[:]
                        if joint_index >= LEFT_HAND_START:
                            wrist_index = (
                                KPTS["left_wrist"]
                                if joint_index < RIGHT_HAND_START
                                else KPTS["right_wrist"]
                            )
                            previous_wrist = previous_points[wrist_index]
                            current_wrist = current_points[wrist_index]
                            if previous_wrist is not None and current_wrist is not None:
                                held_point = [
                                    held_point[axis]
                                    + current_wrist[axis]
                                    - previous_wrist[axis]
                                    for axis in range(2)
                                ]
                        current_points.append(held_point)
                    else:
                        current_points.append(None)
                    missing_counts.append(missed)

            smoothed_people.append(current_points)
            next_state.append((current_points, missing_counts))

        self._smooth_state = next_state
        self._last_smoothed_people = [
            [point[:] if point is not None else None for point in pose]
            for pose in smoothed_people
        ]
        return smoothed_people

    def _update(self) -> None:
        if self.cap is None or self.pose is None or self.hand_tracker is None:
            return

        ret, camera_frame = self.cap.read()
        if not ret:
            self.stop()
            try:
                self.display.configure(text="Unable to read from camera.")
            except Exception:
                pass
            return

        height, width = camera_frame.shape[:2]
        scale = min(
            1.0,
            INFERENCE_MAX_WIDTH / width,
            INFERENCE_MAX_HEIGHT / height,
        )
        if scale < 1.0:
            camera_frame = cv2.resize(
                camera_frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        height, width = camera_frame.shape[:2]
        rgb_frame = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
        self.last_timestamp_ms = max(
            self.last_timestamp_ms + 1,
            int(time.perf_counter() * 1000),
        )
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame),
        )
        results = self.pose.detect_for_video(image, self.last_timestamp_ms)
        output = np.zeros_like(camera_frame)
        raw_poses: list[list[list[float] | None]] = []
        pose_reference = None

        if results.pose_landmarks:
            landmarks = results.pose_landmarks[0]
            keypoints = np.asarray([
                (landmark.x * width, landmark.y * height) for landmark in landmarks
            ])
            confidence = np.asarray([landmark.visibility for landmark in landmarks])
            pose_reference = _pose_reference(keypoints)
            normalized_pose = normalize_keypoints(keypoints, confidence)
            if normalized_pose is not None:
                hand_results = self.hand_tracker.detect_for_video(
                    image,
                    self.last_timestamp_ms,
                )
                _attach_hand_landmarks(
                    normalized_pose,
                    keypoints,
                    confidence,
                    hand_results.hand_landmarks,
                    width,
                    height,
                )
                raw_poses.append(normalized_pose)

        if pose_reference is not None:
            self.last_pose_reference = pose_reference

        frame_people = self._smooth_people(raw_poses)
        if frame_people and self.last_pose_reference is not None:
            hip_midpoint, torso_length = self.last_pose_reference
            smoothed_points = frame_people[0]
            frame_keypoints = [
                None
                if point is None
                else np.asarray([
                    hip_midpoint[0] + point[0] * torso_length,
                    hip_midpoint[1] - point[1] * torso_length,
                ])
                for point in smoothed_points
            ]
            for start, end in CONNECTIONS:
                point_a = frame_keypoints[start]
                point_b = frame_keypoints[end]
                if point_a is None or point_b is None:
                    continue
                if not (np.all(np.isfinite(point_a)) and np.all(np.isfinite(point_b))):
                    continue
                cv2.line(
                    output,
                    tuple(np.rint(point_a).astype(int)),
                    tuple(np.rint(point_b).astype(int)),
                    (255, 255, 255),
                    2,
                )

        if self.recording_countdown_end is not None:
            remaining = self.recording_countdown_end - time.perf_counter()
            if remaining <= 0:
                self.recording_countdown_end = None
                self.recording = True
                self.last_record_time = None
                print("\nRecording started. Right-click again to stop.")
            else:
                output = cv2.putText(
                    output,
                    f"{math.ceil(remaining)}",
                    # Keep centered despite font size changes.
                    (width // 2 - 20, height // 2 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    3,
                    (0, 255, 50),
                    2,
                    cv2.LINE_AA,
                )
                output = cv2.circle(
                    output,
                    (width // 2 + 8, height // 2 - 20),
                    60,
                    (0, 255, 50),
                    2,
                )
                output = cv2.flip(output, 1)

        if self.recording:
            now = time.perf_counter()
            if self.last_record_time is None:
                duration_ms = 33
            else:
                duration_ms = round((now - self.last_record_time) * 1000)
                duration_ms = max(1, min(duration_ms, 1000))
            self.last_record_time = now

            self.new_dance["frames"].append({
                "people": [{"keypoints": pose} for pose in frame_people],
                "duration_ms": duration_ms,
            })

        display_width = self.display.winfo_width()
        display_height = self.display.winfo_height()
        if display_width <= 1 or display_height <= 1:
            display_width, display_height = 1080, 720
        scale = min(display_width / width, display_height / height)
        output = cv2.resize(
            output,
            (max(1, int(width * scale)), max(1, int(height * scale))),
        )
        output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        output = cv2.flip(output, 1)
        self.photo = ImageTk.PhotoImage(Image.fromarray(output))
        self.display.configure(image=self.photo, text="")
        self.after_id = self.display.after(10, self._update)
