import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import main
from congyin_detector.behavior import (
    Observation,
    PhoneRuleProgress,
    PhoneWindowProgress,
)
from congyin_detector.config import AppConfig, BehaviorConfig
from congyin_detector.inference import InferenceResult


class StreamCameraBatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_encodes_cameras_concurrently_and_broadcasts_mapped_payloads(
        self,
    ) -> None:
        frames = {
            2: np.full((1, 1, 3), 2, dtype=np.uint8),
            0: np.zeros((1, 1, 3), dtype=np.uint8),
        }
        all_encoders_started = threading.Barrier(len(frames), timeout=1)
        broadcasts: list[bytes] = []

        def encode(camera_index: int, _frame: np.ndarray, _config: object) -> bytes:
            all_encoders_started.wait()
            return f"camera-{camera_index}".encode()

        async def broadcast(payload: bytes) -> None:
            broadcasts.append(payload)

        with patch.object(main, "encode_camera_frame", side_effect=encode):
            failures = await main.stream_camera_batch(
                frames,
                AppConfig().video_stream,
                broadcast,
            )

        self.assertEqual({}, failures)
        self.assertEqual([b"camera-2", b"camera-0"], broadcasts)

    async def test_encode_exception_and_none_do_not_block_other_camera(
        self,
    ) -> None:
        frames = {
            camera_index: np.full((1, 1, 3), camera_index, dtype=np.uint8)
            for camera_index in range(3)
        }
        broadcasts: list[bytes] = []

        def encode(
            camera_index: int, _frame: np.ndarray, _config: object
        ) -> bytes | None:
            if camera_index == 0:
                raise RuntimeError("camera zero failed")
            if camera_index == 1:
                return None
            return b"camera-two"

        async def broadcast(payload: bytes) -> None:
            broadcasts.append(payload)

        with patch.object(main, "encode_camera_frame", side_effect=encode):
            failures = await main.stream_camera_batch(
                frames,
                AppConfig().video_stream,
                broadcast,
            )

        self.assertEqual(
            {
                0: "camera zero failed",
                1: "JPEG encoder returned no payload",
            },
            failures,
        )
        self.assertEqual([b"camera-two"], broadcasts)

    async def test_broadcast_failure_propagates_as_a_batch_failure(self) -> None:
        async def broadcast(_payload: bytes) -> None:
            raise ConnectionError("client send failed")

        with (
            patch.object(main, "encode_camera_frame", return_value=b"encoded"),
            self.assertRaisesRegex(ConnectionError, "client send failed"),
        ):
            await main.stream_camera_batch(
                {0: np.zeros((1, 1, 3), dtype=np.uint8)},
                AppConfig().video_stream,
                broadcast,
            )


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

    def test_preview_keeps_default_camera_content_above_diagnostic_bar(self) -> None:
        color = np.array([12, 34, 56], dtype=np.uint8)
        result = InferenceResult(
            observation=Observation(
                timestamp=1.0,
                person_present=True,
                phone_body_overlap=True,
                phone_strong=True,
                phone_weak=True,
                lying_pose=True,
            ),
            frame=np.full((720, 1280, 3), color, dtype=np.uint8),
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

        with patch(
            "congyin_detector.inference.cv2.putText", wraps=cv2.putText
        ) as put_text:
            mosaic = main.draw_preview_mosaic(
                {0: result}, "focus", model_fps=5.0, phone_progress=progress
            )

        self.assertEqual(480, mosaic.shape[0])
        self.assertTrue(np.all(mosaic[:300] == color))
        bar = mosaic[300:]
        expected_lines = {
            "age=0.0s model=5.0fps LATCH",
            "phone_overlap=1 ratio=34.6%",
            "strong=1 weak=1 lying=1",
            "O=0.5/2.0s 79.6%/80.0%",
            "S=2.0/10.0s 70.4%/70.0%",
            "W=3.0/18.0s 80.5%/80.0%",
        }
        rendered = {call.args[1]: call for call in put_text.call_args_list}
        self.assertTrue(expected_lines.issubset(rendered))
        self.assertLess(
            rendered["O=0.5/2.0s 79.6%/80.0%"].args[2][1],
            rendered["S=2.0/10.0s 70.4%/70.0%"].args[2][1],
        )
        self.assertLess(
            rendered["S=2.0/10.0s 70.4%/70.0%"].args[2][1],
            rendered["W=3.0/18.0s 80.5%/80.0%"].args[2][1],
        )
        for line in expected_lines:
            baseline = rendered[line].args[2][1]
            self.assertGreater(np.count_nonzero(bar[baseline - 14 : baseline + 2]), 0)

    def test_portrait_preview_uses_a_wide_unclipped_diagnostic_bar(self) -> None:
        color = np.array([12, 34, 56], dtype=np.uint8)
        result = InferenceResult(
            observation=Observation(
                timestamp=1.0,
                person_present=True,
                phone_body_overlap=True,
                phone_strong=True,
                phone_weak=True,
                lying_pose=True,
            ),
            frame=np.full((720, 320, 3), color, dtype=np.uint8),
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

        with patch(
            "congyin_detector.inference.cv2.putText", wraps=cv2.putText
        ) as put_text:
            mosaic = main.draw_preview_mosaic(
                {0: result}, "focus", model_fps=5.0, phone_progress=progress
            )

        self.assertEqual((480, 320), mosaic.shape[:2])
        camera_width = round(320 * 300 / 720)
        left = (320 - camera_width) // 2
        self.assertTrue(np.all(mosaic[:300, left : left + camera_width] == color))
        bar = mosaic[300:]
        diagnostic_calls = [
            call
            for call in put_text.call_args_list
            if call.args[1].startswith(
                ("age=", "phone_overlap=", "strong=", "O=", "S=", "W=")
            )
        ]
        self.assertEqual(6, len(diagnostic_calls))
        for call in diagnostic_calls:
            text, origin, font_scale, thickness = (
                call.args[1],
                call.args[2],
                call.args[4],
                call.args[6],
            )
            (text_width, text_height), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            self.assertGreaterEqual(origin[0], 8)
            self.assertLessEqual(origin[0] + text_width, bar.shape[1] - 8)
            self.assertGreaterEqual(origin[1] - text_height, 8)
            self.assertLessEqual(origin[1] + baseline, bar.shape[0] - 8)
            self.assertGreater(
                np.count_nonzero(
                    bar[origin[1] - text_height : origin[1] + baseline]
                ),
                0,
            )


if __name__ == "__main__":
    unittest.main()
