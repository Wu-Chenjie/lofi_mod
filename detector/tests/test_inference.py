import unittest
from unittest.mock import Mock

import numpy as np

from congyin_detector.config import BehaviorConfig, ModelConfig
from congyin_detector.inference import Box, VisionInference


def person_box() -> Box:
    return Box(100, 100, 500, 700, 0.9)


def keypoints(
    *,
    nose: tuple[float, float] = (300, 220),
    left_wrist: tuple[float, float] = (260, 360),
    wrists_visible: bool = True,
) -> np.ndarray:
    points = np.zeros((17, 3), dtype=float)

    def set_point(index: int, point: tuple[float, float]) -> None:
        points[index] = (*point, 0.9)

    set_point(0, nose)
    set_point(5, (250, 300))
    set_point(6, (350, 300))
    set_point(11, (250, 500))
    set_point(12, (350, 500))
    if wrists_visible:
        set_point(9, left_wrist)
        set_point(10, (360, 360))
    return points


class VisionInferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vision = VisionInference.__new__(VisionInference)
        self.vision.behavior = BehaviorConfig()

    def test_phone_at_wrist_with_head_down_is_strong(self) -> None:
        points = keypoints(nose=(300, 260), left_wrist=(270, 360))
        evidence = self.vision._classify_phone(
            [Box(250, 330, 310, 410, 0.82)], person_box(), points
        )
        self.assertEqual((True, True, True, 0.82), evidence)

    def test_upper_body_phone_with_unreliable_wrists_is_weak(self) -> None:
        points = keypoints(nose=(300, 230), wrists_visible=False)
        evidence = self.vision._classify_phone(
            [Box(270, 250, 330, 350, 0.71)], person_box(), points
        )
        self.assertEqual((False, True, False, 0.71), evidence)

    def test_phone_outside_subject_is_not_evidence(self) -> None:
        points = keypoints(nose=(300, 220), left_wrist=(260, 360))
        evidence = self.vision._classify_phone(
            [Box(700, 500, 760, 580, 0.95)], person_box(), points
        )
        self.assertEqual((False, False, False, 0.0), evidence)

    def test_two_frames_use_one_detect_and_one_pose_predict_call(self) -> None:
        self.vision.config = ModelConfig(device="cpu")
        self.vision.device = "cpu"
        self.vision.half = False
        self.vision.detect_model = Mock()
        self.vision.pose_model = Mock()
        self.vision.detect_model.predict.return_value = [Mock(), Mock()]
        self.vision.pose_model.predict.return_value = [Mock(), Mock()]
        self.vision._build_result = Mock(side_effect=[Mock(), Mock()])
        frames = {0: np.zeros((32, 32, 3)), 1: np.zeros((32, 32, 3))}
        results = self.vision.infer_batch(frames, 10.0)
        self.assertEqual([0, 1], list(results))
        self.vision.detect_model.predict.assert_called_once()
        self.vision.pose_model.predict.assert_called_once()


if __name__ == "__main__":
    unittest.main()
