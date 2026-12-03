"""MediaPipe full-body pose capture and body-relative dance recording.

Each saved joint is represented relative to the hip midpoint and normalized
by torso length rather than by an unsigned joint angle or a camera-space pixel
location. This keeps limb direction and torso lean while normalizing away
camera translation and uniform scale.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "pose_landmarker_full.task"
SAVED_DANCES_PATH = BASE_DIR / "saved_dances"

POSE_FORMAT = "mediapipe_body_relative_keypoints_v1"
KEYPOINT_COUNT = 33
INFERENCE_MAX_WIDTH = 640
INFERENCE_MAX_HEIGHT = 480
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CONFIDENCE_THRESHOLD = 0.30
SMOOTHING_ALPHA = 0.70
MAX_MISSING_POINT_FRAMES = 2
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

    Returns a list of 33 ``[x, y]`` pairs (or ``None`` for low-confidence
    joints). Returns None for the entire pose if the four torso anchors are
    not reliable enough to establish a stable origin and scale.
    """
    points = np.asarray(keypoints, dtype=float)
    if points.ndim != 2 or points.shape[0] < KEYPOINT_COUNT or points.shape[1] < 2:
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

    left_shoulder = KPTS["left_shoulder"]
    right_shoulder = KPTS["right_shoulder"]
    left_hip = KPTS["left_hip"]
    right_hip = KPTS["right_hip"]
    shoulder_midpoint = (points[left_shoulder, :2] + points[right_shoulder, :2]) * 0.5
    hip_midpoint = (points[left_hip, :2] + points[right_hip, :2]) * 0.5
    torso_length = float(np.linalg.norm(shoulder_midpoint - hip_midpoint))
    if not np.isfinite(torso_length) or torso_length < 1e-5:
        return None

    normalized: list[list[float] | None] = []
    for index in range(KEYPOINT_COUNT):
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

    return normalized


def compare_poses(
    target: list[list[float] | None],
    current: list[list[float] | None],
) -> float | None:
    """Return a simple 0-100 similarity score for two normalized poses.

    Only joints present in both poses are considered. The score is based on
    mean Euclidean landmark error in torso-length units; it is not a trained
    dance-quality metric.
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
        return None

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
        self.last_timestamp_ms = 0

        self.recording = False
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

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("Unable to open camera.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

        try:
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
        except Exception:
            cap.release()
            raise

        self.cap = cap
        self.pose = pose
        self.last_timestamp_ms = 0
        self.after_id = self.display.after(0, self._update)

    def stop(self) -> None:
        """Stop updates and release the camera safely."""
        self.recording = False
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

        self.photo = None
        try:
            self.display.configure(image="")
        except Exception:
            pass

    def toggle_recording(self) -> None:
        """Start/stop recording; called by Tkinter's right-click binding."""
        if self.cap is None:
            print("Start the camera before recording.")
            return
        self._toggle_recording()

    def _toggle_recording(self) -> None:
        if self.awaiting_name:
            print("Finish naming the previous recording before starting another.")
            return

        if not self.recording:
            self.recording = True
            self.new_dance = {"format": POSE_FORMAT, "frames": []}
            self.last_record_time = None
            self._smooth_state = []
            self._last_smoothed_people = []
            self._missing_people_frames = 0
            print("\nRecording started. Right-click again to stop.")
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
            args=(dance_snapshot,),
            daemon=True,
        ).start()

    def _prompt_and_save(self, dance: dict[str, Any]) -> None:
        try:
            name = input("Enter a name for this dance: ").strip()
        except (EOFError, OSError):
            print("Could not read a dance name. The recording was not saved.")
            self.awaiting_name = False
            return

        if not name:
            print("No name entered. The recording was not saved.")
            self.awaiting_name = False
            return

        try:
            os.makedirs(SAVED_DANCES_PATH, exist_ok=True)
            with self.save_lock:
                dance_path = SAVED_DANCES_PATH / f"{name}.json"
                with dance_path.open("w", encoding="utf-8") as file:
                    json.dump(dance, file, indent=2)
            print(f"Dance '{name}' saved successfully ({len(dance['frames'])} frames).")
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
            if self._missing_people_frames <= MAX_MISSING_POINT_FRAMES:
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
                    if previous is not None and missed <= MAX_MISSING_POINT_FRAMES:
                        current_points.append(previous[:])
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
        if self.cap is None or self.pose is None:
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
        results = self.pose.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame)),
            self.last_timestamp_ms,
        )
        output = np.zeros_like(camera_frame)
        raw_poses: list[list[list[float] | None]] = []

        if results.pose_landmarks:
            landmarks = results.pose_landmarks[0]
            keypoints = np.asarray([
                (landmark.x * width, landmark.y * height) for landmark in landmarks
            ])
            confidence = np.asarray([landmark.visibility for landmark in landmarks])
            normalized_pose = normalize_keypoints(keypoints, confidence)
            if normalized_pose is not None:
                raw_poses.append(normalized_pose)

                for start, end in CONNECTIONS:
                    if (
                        confidence[start] < CONFIDENCE_THRESHOLD
                        or confidence[end] < CONFIDENCE_THRESHOLD
                    ):
                        continue
                    point_a = keypoints[start]
                    point_b = keypoints[end]
                    if not (np.all(np.isfinite(point_a)) and np.all(np.isfinite(point_b))):
                        continue
                    cv2.line(
                        output,
                        tuple(np.rint(point_a).astype(int)),
                        tuple(np.rint(point_b).astype(int)),
                        (255, 255, 255),
                        2,
                    )

        frame_people = self._smooth_people(raw_poses)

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

        scale = min(1080 / width, 720 / height)
        output = cv2.resize(
            output,
            (max(1, int(width * scale)), max(1, int(height * scale))),
        )
        output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        output = cv2.flip(output, 1)
        self.photo = ImageTk.PhotoImage(Image.fromarray(output))
        self.display.configure(image=self.photo, text="")
        self.after_id = self.display.after(10, self._update)
