import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from congyin_detector.config import BehaviorConfig, ModelConfig
from congyin_detector.behavior import Observation
from congyin_detector.inference import (
    Box,
    InferenceResult,
    VisionInference,
    draw_debug,
    phone_body_overlap,
)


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


def raw_box(class_id: int, coords: list[float], confidence: float) -> SimpleNamespace:
    return SimpleNamespace(
        cls=torch.tensor(class_id),
        xyxy=torch.tensor([coords], dtype=torch.float32),
        conf=torch.tensor(confidence),
    )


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

    def test_phone_body_overlap_detects_upper_body_phone(self) -> None:
        evidence = phone_body_overlap(
            [Box(65, 200, 165, 300, 0.82)], person_box(), 0.35, 0.80
        )
        self.assertTrue(evidence.hit)
        self.assertAlmostEqual(0.65, evidence.ratio)
        self.assertAlmostEqual(0.82, evidence.confidence)

    def test_phone_body_overlap_rejects_large_partial_overlap(self) -> None:
        evidence = phone_body_overlap(
            [Box(-300, -100, 600, 600, 0.91)], person_box(), 0.35, 0.80
        )
        self.assertFalse(evidence.hit)
        self.assertAlmostEqual(200000 / 630000, evidence.ratio)
        self.assertEqual(0.0, evidence.confidence)

    def test_phone_body_overlap_records_bottom_phone_diagnostic_ratio(self) -> None:
        evidence = phone_body_overlap(
            [Box(220, 600, 320, 680, 0.88)], person_box(), 0.35, 0.80
        )
        self.assertFalse(evidence.hit)
        self.assertEqual(1.0, evidence.ratio)
        self.assertEqual(0.0, evidence.confidence)

    def test_phone_body_overlap_uses_highest_valid_phone(self) -> None:
        evidence = phone_body_overlap(
            [Box(65, 200, 165, 300, 0.93), Box(120, 250, 220, 350, 0.61)],
            person_box(),
            0.35,
            0.80,
        )
        self.assertTrue(evidence.hit)
        self.assertEqual(1.0, evidence.ratio)
        self.assertAlmostEqual(0.61, evidence.confidence)

    def test_phone_body_overlap_keeps_a_valid_zero_confidence_hit(self) -> None:
        evidence = phone_body_overlap(
            [Box(120, 250, 220, 350, 0.0)], person_box(), 0.35, 0.80
        )
        self.assertTrue(evidence.hit)
        self.assertEqual(1.0, evidence.ratio)
        self.assertEqual(0.0, evidence.confidence)

    def test_phone_body_overlap_ignores_zero_area_phone(self) -> None:
        evidence = phone_body_overlap(
            [Box(220, 250, 220, 350, 0.82)], person_box(), 0.35, 0.80
        )
        self.assertFalse(evidence.hit)
        self.assertEqual(0.0, evidence.ratio)
        self.assertEqual(0.0, evidence.confidence)

    def test_observation_preserves_phone_near_hand_positional_argument(self) -> None:
        observation = Observation(1.0, True, True)
        self.assertTrue(observation.phone_near_hand)
        self.assertFalse(observation.phone_body_overlap)

    def test_detect_only_result_uses_phone_body_overlap(self) -> None:
        detect_result = SimpleNamespace(
            boxes=[
                raw_box(0, [100, 100, 500, 700], 0.90),
                raw_box(67, [220, 250, 320, 350], 0.82),
            ]
        )
        pose_result = SimpleNamespace(boxes=None, keypoints=None)

        result = self.vision._build_result(
            np.zeros((32, 32, 3), dtype=np.uint8), 10.0, detect_result, pose_result
        )

        self.assertTrue(result.observation.phone_body_overlap)
        self.assertEqual(1.0, result.phone_overlap_ratio)
        self.assertFalse(result.observation.phone_strong)
        self.assertFalse(result.observation.phone_weak)
        self.assertAlmostEqual(0.82, result.observation.confidence)
        self.assertIsNotNone(result.observation.phone_overlap_confidence)
        self.assertAlmostEqual(0.82, result.observation.phone_overlap_confidence)
        self.assertEqual(0.0, result.observation.phone_strong_confidence)
        self.assertEqual(0.0, result.observation.phone_weak_confidence)
        self.assertEqual(0.0, result.observation.lying_confidence)

    def test_build_result_keeps_simultaneous_evidence_confidences_separate(
        self,
    ) -> None:
        detect_result = SimpleNamespace(
            boxes=[
                raw_box(67, [80, 330, 140, 410], 0.71),
                raw_box(67, [220, 220, 280, 280], 0.82),
            ]
        )
        points = keypoints(nose=(300, 300), left_wrist=(110, 370))
        points[11] = (400, 330, 0.9)
        points[12] = (500, 330, 0.9)
        pose_person = Box(100, 100, 500, 700, 0.93)

        with patch.object(
            self.vision, "_largest_pose", return_value=(pose_person, points)
        ):
            result = self.vision._build_result(
                np.zeros((32, 32, 3), dtype=np.uint8),
                10.0,
                detect_result,
                SimpleNamespace(),
            )

        observation = result.observation
        self.assertTrue(observation.phone_body_overlap)
        self.assertTrue(observation.phone_strong)
        self.assertTrue(observation.phone_weak)
        self.assertTrue(observation.lying_pose)
        self.assertAlmostEqual(0.71, observation.confidence)
        self.assertIsNotNone(observation.phone_overlap_confidence)
        self.assertIsNotNone(observation.phone_strong_confidence)
        self.assertIsNotNone(observation.phone_weak_confidence)
        self.assertIsNotNone(observation.lying_confidence)
        self.assertAlmostEqual(0.82, observation.phone_overlap_confidence)
        self.assertAlmostEqual(0.71, observation.phone_strong_confidence)
        self.assertAlmostEqual(0.71, observation.phone_weak_confidence)
        self.assertAlmostEqual(0.93, observation.lying_confidence)

    def test_draw_debug_reports_phone_overlap_ratio_and_existing_flags(self) -> None:
        result = InferenceResult(
            observation=Observation(
                timestamp=1.0,
                person_present=True,
                phone_body_overlap=True,
                phone_strong=True,
                phone_weak=False,
                lying_pose=True,
            ),
            frame=np.zeros((120, 320, 3), dtype=np.uint8),
            person_box=None,
            phone_boxes=[],
            keypoints=None,
            phone_overlap_ratio=0.346,
        )

        with patch("congyin_detector.inference.cv2.putText") as put_text:
            draw_debug(result, "focus")

        rendered = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("phone_overlap=1", rendered[1])
        self.assertIn("34.6%", rendered[1])
        self.assertIn("strong=1", rendered[1])
        self.assertIn("weak=0", rendered[1])
        self.assertIn("lying=1", rendered[1])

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
