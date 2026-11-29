import os
import threading
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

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
from congyin_detector.video_stream import LatestFrameBuffer, LatestFrameRateLimiter


class MainLoopSleepTests(unittest.TestCase):
    def test_active_stream_sustains_twenty_four_fps_for_ten_seconds(self) -> None:
        limiter = LatestFrameRateLimiter(24)
        buffer = LatestFrameBuffer()
        frame = np.zeros((1, 1, 3), dtype=np.uint8)
        now = 0.0
        next_frame_at = 0.0
        selected_frames = 0

        while now <= 10.0 + 1e-9:
            has_new_frames = False
            while next_frame_at <= now + 1e-9:
                buffer.put(0, frame)
                next_frame_at += 1 / 30
                has_new_frames = True
            selected_frames += len(buffer.take_ready(limiter, now))
            now += main.main_loop_sleep_seconds(
                has_new_frames=has_new_frames,
                video_stream_enabled=True,
                has_stream_clients=True,
                has_active_cameras=True,
                has_pending_stream_work=False,
            )

        self.assertLessEqual(abs(selected_frames - 241), 1)

    def test_no_stream_clients_keep_an_idle_loop_at_fifty_milliseconds(
        self,
    ) -> None:
        sleep_seconds = main.main_loop_sleep_seconds(
            has_new_frames=False,
            video_stream_enabled=True,
            has_stream_clients=False,
            has_active_cameras=True,
            has_pending_stream_work=False,
        )

        self.assertEqual(0.05, sleep_seconds)

    def test_pending_stream_work_keeps_fast_polling_without_active_camera(
        self,
    ) -> None:
        sleep_seconds = main.main_loop_sleep_seconds(
            has_new_frames=False,
            video_stream_enabled=True,
            has_stream_clients=True,
            has_active_cameras=False,
            has_pending_stream_work=True,
        )

        self.assertEqual(0.01, sleep_seconds)


class StreamTaskFailureLogLimiterTests(unittest.TestCase):
    def test_failures_are_limited_to_once_per_thirty_seconds(self) -> None:
        limiter = main.StreamTaskFailureLogLimiter()

        self.assertTrue(limiter.failed(100.0))
        self.assertFalse(limiter.failed(129.999))
        self.assertTrue(limiter.failed(130.0))

    def test_success_resets_the_failure_log_window(self) -> None:
        limiter = main.StreamTaskFailureLogLimiter()
        limiter.failed(100.0)

        limiter.succeeded()

        self.assertTrue(limiter.failed(100.1))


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

    async def test_broadcast_failure_does_not_block_later_camera_payload(
        self,
    ) -> None:
        broadcasts: list[bytes] = []
        first_failure = ConnectionError("client send failed")

        async def broadcast(payload: bytes) -> None:
            broadcasts.append(payload)
            if payload == b"camera-zero":
                raise first_failure

        def encode(
            camera_index: int, _frame: np.ndarray, _config: object
        ) -> bytes:
            return f"camera-{['zero', 'one'][camera_index]}".encode()

        with (
            patch.object(main, "encode_camera_frame", side_effect=encode),
            self.assertRaises(ConnectionError) as raised,
        ):
            await main.stream_camera_batch(
                {
                    camera_index: np.full(
                        (1, 1, 3), camera_index, dtype=np.uint8
                    )
                    for camera_index in range(2)
                },
                AppConfig().video_stream,
                broadcast,
            )

        self.assertIs(first_failure, raised.exception)
        self.assertEqual([b"camera-zero", b"camera-one"], broadcasts)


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


class MainCameraTopologyTests(unittest.IsolatedAsyncioTestCase):
    async def test_occupied_port_does_not_load_models_or_start_cameras(self) -> None:
        server = MagicMock()
        server.__aenter__.side_effect = OSError("port already in use")
        with (
            patch.object(main, "NotificationServer", return_value=server),
            patch.object(main, "VisionInference") as inference,
            patch.object(main, "CameraManager") as manager,
        ):
            with self.assertRaisesRegex(OSError, "port already in use"):
                await main.run(AppConfig())
        inference.assert_not_called()
        manager.return_value.start_all.assert_not_called()

    async def test_game_exit_before_startup_skips_models_and_cameras(self) -> None:
        read_fd, write_fd = os.pipe()
        try:
            game_closed = main.watch_game_pipe(read_fd)
            with os.fdopen(write_fd, "wb"):
                self.assertFalse(game_closed.is_set())
            self.assertTrue(game_closed.wait(timeout=3))
            with (
                patch.object(main, "NotificationServer"),
                patch.object(main, "VisionInference") as inference,
                patch.object(main, "CameraManager") as manager,
            ):
                await main.run(AppConfig(), game_closed=game_closed)
            inference.assert_not_called()
            manager.return_value.start_all.assert_not_called()
        finally:
            os.close(read_fd)

    async def test_adding_an_active_camera_resets_phone_evidence(self) -> None:
        engine = MagicMock()
        engine.state = "focus"
        manager = MagicMock()
        manager.start_all = AsyncMock()
        manager.snapshots.return_value = {}
        manager.statuses.return_value = {}
        active_indexes = iter(([0], [0, 1]))

        def next_active_indexes() -> list[int]:
            indexes = list(next(active_indexes))
            if indexes == [0, 1]:
                engine.reset_phone_evidence.reset_mock()
            return indexes

        manager.active_indexes.side_effect = next_active_indexes
        tray = MagicMock()
        tray.commands.drain.side_effect = [
            [],
            [MagicMock(action=main.TrayAction.EXIT, camera_index=None)],
        ]
        preview = MagicMock(exit_requested=False, visible=False)
        server = MagicMock(has_clients=False)
        server.broadcast = AsyncMock()

        with (
            patch.object(main, "build_engine", return_value=engine),
            patch.object(main, "VisionInference"),
            patch.object(main, "CameraManager", return_value=manager),
            patch.object(main, "TrayController", return_value=tray),
            patch.object(main, "PreviewController", return_value=preview),
            patch.object(main, "NotificationServer", return_value=server),
            patch.object(main.asyncio, "sleep", new=AsyncMock()),
        ):
            await main.run(AppConfig(), force_no_preview=True)

        engine.reset_phone_evidence.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
