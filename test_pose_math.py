"""Synthetic tests for the dance pose normalization and smoothing logic.

Run with: python test_pose_math.py
These tests do not require a camera or the MediaPipe model file.
"""

import math
import unittest
from types import SimpleNamespace

import numpy as np

import mediapipe_pose as pose_tracker


def synthetic_pose(arms_up: bool = True) -> np.ndarray:
    """Return one synthetic 33-landmark MediaPipe pose in pixel coordinates."""
    points = np.full((pose_tracker.KEYPOINT_COUNT, 2), np.nan)
    kpts = pose_tracker.KPTS
    points[kpts["nose"]] = [250, 130]
    points[kpts["left_eye_inner"]] = [240, 125]
    points[kpts["right_eye_inner"]] = [260, 125]
    points[kpts["left_ear"]] = [225, 135]
    points[kpts["right_ear"]] = [275, 135]
    points[kpts["left_shoulder"]] = [200, 200]
    points[kpts["right_shoulder"]] = [300, 200]
    points[kpts["left_hip"]] = [220, 400]
    points[kpts["right_hip"]] = [280, 400]

    if arms_up:
        points[kpts["left_elbow"]] = [175, 135]
        points[kpts["left_wrist"]] = [155, 65]
        points[kpts["right_elbow"]] = [325, 135]
        points[kpts["right_wrist"]] = [345, 65]
    else:
        points[kpts["left_elbow"]] = [175, 290]
        points[kpts["left_wrist"]] = [155, 365]
        points[kpts["right_elbow"]] = [325, 290]
        points[kpts["right_wrist"]] = [345, 365]

    points[kpts["left_knee"]] = [210, 520]
    points[kpts["left_ankle"]] = [205, 650]
    points[kpts["left_heel"]] = [205, 660]
    points[kpts["left_foot_index"]] = [215, 675]
    points[kpts["right_knee"]] = [290, 520]
    points[kpts["right_ankle"]] = [295, 650]
    points[kpts["right_heel"]] = [295, 660]
    points[kpts["right_foot_index"]] = [305, 675]
    return points


class PoseMathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.confidence = np.ones(pose_tracker.KEYPOINT_COUNT, dtype=float)
        self.raised = pose_tracker.normalize_keypoints(synthetic_pose(True), self.confidence)
        self.lowered = pose_tracker.normalize_keypoints(synthetic_pose(False), self.confidence)
        self.assertIsNotNone(self.raised)
        self.assertIsNotNone(self.lowered)

    def test_raised_and_lowered_arms_remain_distinct(self) -> None:
        assert self.raised is not None and self.lowered is not None
        kpts = pose_tracker.KPTS
        self.assertGreater(
            self.raised[kpts["left_wrist"]][1],
            self.raised[kpts["left_shoulder"]][1],
        )
        self.assertGreater(
            self.raised[kpts["right_wrist"]][1],
            self.raised[kpts["right_shoulder"]][1],
        )
        self.assertLess(
            self.lowered[kpts["left_wrist"]][1],
            self.lowered[kpts["left_shoulder"]][1],
        )
        self.assertLess(
            self.lowered[kpts["right_wrist"]][1],
            self.lowered[kpts["right_shoulder"]][1],
        )
        self.assertGreater(
            abs(
                self.raised[kpts["left_wrist"]][1]
                - self.lowered[kpts["left_wrist"]][1]
            ),
            1.0,
        )

    def test_translation_and_uniform_scale_invariance(self) -> None:
        original = synthetic_pose(True)
        transformed = original * 3.7 + np.array([1234.0, -876.0])
        normalized = pose_tracker.normalize_keypoints(original, self.confidence)
        changed = pose_tracker.normalize_keypoints(transformed, self.confidence)
        self.assertIsNotNone(normalized)
        self.assertIsNotNone(changed)
        for a, b in zip(normalized, changed):
            if a is not None:
                np.testing.assert_allclose(a, b, atol=2e-5)

    def test_torso_lean_is_preserved(self) -> None:
        original = synthetic_pose(True)
        theta = math.radians(25)
        rotation = np.array([
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)],
        ])
        tilted = (original - np.array([250.0, 400.0])) @ rotation.T + np.array([700.0, 250.0])
        normalized_original = pose_tracker.normalize_keypoints(original, self.confidence)
        normalized_tilted = pose_tracker.normalize_keypoints(tilted, self.confidence)
        self.assertIsNotNone(normalized_original)
        self.assertIsNotNone(normalized_tilted)
        self.assertGreater(
            abs(
                normalized_tilted[pose_tracker.KPTS["left_shoulder"]][0]
                - normalized_original[pose_tracker.KPTS["left_shoulder"]][0]
            ),
            0.02,
        )

    def test_low_confidence_joint_is_missing(self) -> None:
        confidence = self.confidence.copy()
        left_wrist = pose_tracker.KPTS["left_wrist"]
        right_wrist = pose_tracker.KPTS["right_wrist"]
        confidence[left_wrist] = 0.1
        pose = pose_tracker.normalize_keypoints(synthetic_pose(True), confidence)
        self.assertIsNotNone(pose)
        self.assertIsNone(pose[left_wrist])
        self.assertIsNotNone(pose[right_wrist])

    def test_missing_torso_anchor_invalidates_pose(self) -> None:
        confidence = self.confidence.copy()
        confidence[pose_tracker.KPTS["left_hip"]] = 0.0
        self.assertIsNone(
            pose_tracker.normalize_keypoints(synthetic_pose(True), confidence)
        )

    def test_smoothing_reduces_one_frame_jitter_and_holds_short_occlusion(self) -> None:
        class DummyDisplay:
            pass

        recorder = pose_tracker.PoseVideo(DummyDisplay())
        assert self.raised is not None
        left_wrist = pose_tracker.KPTS["left_wrist"]
        first = [point[:] if point is not None else None for point in self.raised]
        second = [point[:] if point is not None else None for point in self.raised]
        second[left_wrist] = [
            second[left_wrist][0] + 0.2,
            second[left_wrist][1] + 0.2,
        ]

        smoothed_first = recorder._smooth_people([first])[0][left_wrist]
        smoothed_second = recorder._smooth_people([second])[0][left_wrist]
        self.assertLess(
            np.linalg.norm(np.asarray(smoothed_second) - np.asarray(smoothed_first)),
            np.linalg.norm(
                np.asarray(second[left_wrist]) - np.asarray(first[left_wrist])
            ),
        )

        missing = [point[:] if point is not None else None for point in second]
        missing[left_wrist] = None
        self.assertIsNotNone(
            recorder._smooth_people([missing])[0][left_wrist]
        )
        self.assertIsNotNone(
            recorder._smooth_people([missing])[0][left_wrist]
        )

    def test_pose_score(self) -> None:
        assert self.raised is not None and self.lowered is not None
        self.assertEqual(
            pose_tracker.compare_poses(self.raised, self.raised),
            100.0,
        )
        self.assertLess(
            pose_tracker.compare_poses(self.raised, self.lowered),
            100.0,
        )

    def test_pose_contains_full_body_landmarks(self) -> None:
        assert self.raised is not None
        self.assertEqual(len(self.raised), pose_tracker.KEYPOINT_COUNT)
        self.assertIsNotNone(
            self.raised[pose_tracker.KPTS["left_heel"]]
        )
        self.assertIsNotNone(
            self.raised[pose_tracker.KPTS["right_foot_index"]]
        )
        self.assertIsNone(self.raised[pose_tracker.LEFT_HAND_START])
        self.assertIsNone(self.raised[pose_tracker.RIGHT_HAND_START])

    def test_detected_hands_attach_to_nearest_body_wrists(self) -> None:
        width, height = 500, 700
        body_points = synthetic_pose(arms_up=True)
        body_confidence = np.ones(pose_tracker.BODY_KEYPOINT_COUNT)
        pose_points = pose_tracker.normalize_keypoints(body_points, body_confidence)
        assert pose_points is not None

        def make_hand(wrist_x: float, wrist_y: float) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    x=(wrist_x + index % 5) / width,
                    y=(wrist_y + index // 5) / height,
                )
                for index in range(pose_tracker.HAND_KEYPOINT_COUNT)
            ]

        attached = pose_tracker._attach_hand_landmarks(
            pose_points,
            body_points.copy(),
            body_confidence.copy(),
            [
                make_hand(345, 65),
                make_hand(155, 65),
            ],
            width,
            height,
        )

        self.assertEqual(
            {hand_start for hand_start, _ in attached},
            {pose_tracker.LEFT_HAND_START, pose_tracker.RIGHT_HAND_START},
        )
        self.assertIsNotNone(pose_points[pose_tracker.LEFT_HAND_START + 8])
        self.assertIsNotNone(pose_points[pose_tracker.RIGHT_HAND_START + 8])


if __name__ == "__main__":
    unittest.main(verbosity=2)
