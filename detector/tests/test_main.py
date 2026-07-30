import unittest
from unittest.mock import patch

import numpy as np

import main
from congyin_detector.behavior import (
    Observation,
    PhoneRuleProgress,
    PhoneWindowProgress,
)
from congyin_detector.config import AppConfig, BehaviorConfig
from congyin_detector.inference import InferenceResult


class MainTests(unittest.TestCase):
    def test_build_engine_forwards_custom_phone_overlap_configuration(self) -> None:
        config = AppConfig(
            behavior=BehaviorConfig(
                phone_overlap_sec=1.25,
                phone_overlap_vote_ratio=0.65,
            )
        )

        engine = main.build_engine(config)

        progress = engine.phone_progress.overlap
        self.assertEqual(1.25, progress.duration_sec)
        self.assertEqual(0.65, progress.required_vote_ratio)

    def test_preview_metrics_show_overlap_before_strong_and_weak(self) -> None:
        result = InferenceResult(
            observation=Observation(timestamp=1.0, person_present=True),
            frame=np.zeros((120, 160, 3), dtype=np.uint8),
            person_box=None,
            phone_boxes=[],
            keypoints=None,
            phone_overlap_ratio=0.0,
        )
        progress = PhoneRuleProgress(
            overlap=PhoneWindowProgress(0.5, 1.25, 0.7, 0.65),
            strong=PhoneWindowProgress(2.0, 10.0, 0.8, 0.7),
            weak=PhoneWindowProgress(3.0, 18.0, 0.9, 0.8),
            latched=True,
        )

        with patch.object(main, "draw_preview_diagnostics") as draw:
            mosaic = main.draw_preview_mosaic(
                {0: result}, "slacking", model_fps=5.0, phone_progress=progress
            )

        self.assertIsNotNone(mosaic)
        metrics = draw.call_args.args[3]
        self.assertIn("age=", metrics)
        self.assertIn("model=", metrics)
        self.assertIn("LATCH", metrics)
        self.assertIn("O=", metrics)
        self.assertLess(metrics.index("O="), metrics.index("S="))
        self.assertLess(metrics.index("S="), metrics.index("W="))

    def test_preview_metrics_keep_fractional_vote_percentages(self) -> None:
        result = InferenceResult(
            observation=Observation(timestamp=1.0, person_present=True),
            frame=np.zeros((120, 160, 3), dtype=np.uint8),
            person_box=None,
            phone_boxes=[],
            keypoints=None,
            phone_overlap_ratio=0.0,
        )
        progress = PhoneRuleProgress(
            overlap=PhoneWindowProgress(0.5, 2.0, 0.796, 0.8),
            strong=PhoneWindowProgress(2.0, 10.0, 0.704, 0.7),
            weak=PhoneWindowProgress(3.0, 18.0, 0.805, 0.8),
            latched=False,
        )

        with patch.object(main, "draw_preview_diagnostics") as draw:
            main.draw_preview_mosaic(
                {0: result}, "focus", model_fps=5.0, phone_progress=progress
            )

        metrics = draw.call_args.args[3]
        self.assertIn("79.6%/80.0%", metrics)
        self.assertIn("70.4%/70.0%", metrics)
        self.assertIn("80.5%/80.0%", metrics)

    def test_preview_draws_diagnostics_on_scaled_default_frame(self) -> None:
        result = InferenceResult(
            observation=Observation(timestamp=1.0, person_present=True),
            frame=np.zeros((720, 1280, 3), dtype=np.uint8),
            person_box=None,
            phone_boxes=[],
            keypoints=None,
            phone_overlap_ratio=0.346,
        )
        progress = PhoneRuleProgress(
            overlap=PhoneWindowProgress(0.5, 2.0, 0.796, 0.8),
            strong=PhoneWindowProgress(2.0, 10.0, 0.704, 0.7),
            weak=PhoneWindowProgress(3.0, 18.0, 0.805, 0.8),
            latched=True,
        )

        with patch.object(main, "draw_debug", wraps=main.draw_debug) as draw:
            mosaic = main.draw_preview_mosaic(
                {0: result}, "focus", model_fps=5.0, phone_progress=progress
            )

        self.assertEqual("", draw.call_args.args[2])
        self.assertGreater(np.count_nonzero(mosaic[70:155]), 0)

    def test_preview_diagnostics_do_not_touch_minimum_panel_edge(self) -> None:
        result = InferenceResult(
            observation=Observation(timestamp=1.0, person_present=True),
            frame=np.zeros((300, 320, 3), dtype=np.uint8),
            person_box=None,
            phone_boxes=[],
            keypoints=None,
            phone_overlap_ratio=0.346,
        )
        progress = PhoneRuleProgress(
            overlap=PhoneWindowProgress(0.5, 2.0, 0.796, 0.8),
            strong=PhoneWindowProgress(2.0, 10.0, 0.704, 0.7),
            weak=PhoneWindowProgress(3.0, 18.0, 0.805, 0.8),
            latched=True,
        )

        mosaic = main.draw_preview_mosaic(
            {0: result}, "focus", model_fps=5.0, phone_progress=progress
        )

        self.assertFalse(np.any(mosaic[:, -8:] != 0))


if __name__ == "__main__":
    unittest.main()
