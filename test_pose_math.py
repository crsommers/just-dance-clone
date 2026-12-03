"""Synthetic tests for the dance pose normalization and smoothing logic.

Run with: python test_pose_math.py
These tests do not require a camera or the Ultralytics model weights.
"""

import math
import unittest

import numpy as np

import yolo


def synthetic_pose(arms_up: bool = True) -> np.ndarray:
    """Return one synthetic COCO 17-keypoint pose in image pixel coordinates."""
    points = np.zeros((17, 2), dtype=float)
    points[0] = [250, 130]   # nose
    points[1] = [240, 125]   # left eye
    points[2] = [260, 125]   # right eye
    points[3] = [225, 135]   # left ear
    points[4] = [275, 135]   # right ear
    points[5] = [200, 200]   # left shoulder
    points[6] = [300, 200]   # right shoulder
    points[11] = [220, 400]  # left hip
    points[12] = [280, 400]  # right hip

    if arms_up:
        points[7] = [175, 135]
        points[9] = [155, 65]
        points[8] = [325, 135]
        points[10] = [345, 65]
    else:
        points[7] = [175, 290]
        points[9] = [155, 365]
        points[8] = [325, 290]
        points[10] = [345, 365]

    points[13] = [210, 520]  # left knee
    points[15] = [205, 650]  # left ankle
    points[14] = [290, 520]  # right knee
    points[16] = [295, 650]  # right ankle
    return points


class PoseMathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.confidence = np.ones(yolo.KEYPOINT_COUNT, dtype=float)
        self.raised = yolo.normalize_keypoints(synthetic_pose(True), self.confidence)
        self.lowered = yolo.normalize_keypoints(synthetic_pose(False), self.confidence)
        self.assertIsNotNone(self.raised)
        self.assertIsNotNone(self.lowered)

    def test_raised_and_lowered_arms_remain_distinct(self) -> None:
        assert self.raised is not None and self.lowered is not None
        self.assertGreater(self.raised[9][1], self.raised[5][1])
        self.assertGreater(self.raised[10][1], self.raised[6][1])
        self.assertLess(self.lowered[9][1], self.lowered[5][1])
        self.assertLess(self.lowered[10][1], self.lowered[6][1])
        self.assertGreater(abs(self.raised[9][1] - self.lowered[9][1]), 1.0)

    def test_translation_and_uniform_scale_invariance(self) -> None:
        original = synthetic_pose(True)
        transformed = original * 3.7 + np.array([1234.0, -876.0])
        normalized = yolo.normalize_keypoints(original, self.confidence)
        changed = yolo.normalize_keypoints(transformed, self.confidence)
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
        normalized_original = yolo.normalize_keypoints(original, self.confidence)
        normalized_tilted = yolo.normalize_keypoints(tilted, self.confidence)
        self.assertIsNotNone(normalized_original)
        self.assertIsNotNone(normalized_tilted)
        self.assertGreater(
            abs(normalized_tilted[5][0] - normalized_original[5][0]),
            0.02,
        )

    def test_low_confidence_joint_is_missing(self) -> None:
        confidence = self.confidence.copy()
        confidence[9] = 0.1
        pose = yolo.normalize_keypoints(synthetic_pose(True), confidence)
        self.assertIsNotNone(pose)
        self.assertIsNone(pose[9])
        self.assertIsNotNone(pose[10])

    def test_missing_torso_anchor_invalidates_pose(self) -> None:
        confidence = self.confidence.copy()
        confidence[11] = 0.0
        self.assertIsNone(yolo.normalize_keypoints(synthetic_pose(True), confidence))

    def test_smoothing_reduces_one_frame_jitter_and_holds_short_occlusion(self) -> None:
        class DummyDisplay:
            pass

        recorder = yolo.PoseVideo(DummyDisplay())
        assert self.raised is not None
        first = [point[:] if point is not None else None for point in self.raised]
        second = [point[:] if point is not None else None for point in self.raised]
        second[9] = [second[9][0] + 0.2, second[9][1] + 0.2]

        smoothed_first = recorder._smooth_people([first])[0][9]
        smoothed_second = recorder._smooth_people([second])[0][9]
        self.assertLess(
            np.linalg.norm(np.asarray(smoothed_second) - np.asarray(smoothed_first)),
            np.linalg.norm(np.asarray(second[9]) - np.asarray(first[9])),
        )

        missing = [point[:] if point is not None else None for point in second]
        missing[9] = None
        self.assertIsNotNone(recorder._smooth_people([missing])[0][9])
        self.assertIsNotNone(recorder._smooth_people([missing])[0][9])

    def test_pose_score(self) -> None:
        assert self.raised is not None and self.lowered is not None
        self.assertEqual(yolo.compare_poses(self.raised, self.raised), 100.0)
        self.assertLess(yolo.compare_poses(self.raised, self.lowered), 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
