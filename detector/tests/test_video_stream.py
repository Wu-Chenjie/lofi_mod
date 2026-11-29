import unittest

import cv2
import numpy as np

from congyin_detector.config import VideoStreamConfig
from congyin_detector.video_stream import (
    LatestFrameBuffer,
    LatestFrameRateLimiter,
    decode_camera_frame,
    encode_camera_frame,
)


class LatestFrameRateLimiterTests(unittest.TestCase):
    def test_fixed_polling_preserves_twenty_four_fps_without_drift(self) -> None:
        duration_sec = 10
        expected_claims = duration_sec * 24 + 1

        for polling_fps in (30, 60, 100):
            with self.subTest(polling_fps=polling_fps):
                limiter = LatestFrameRateLimiter(24)
                claims = sum(
                    limiter.claim(0, tick / polling_fps)
                    for tick in range(duration_sec * polling_fps + 1)
                )

                self.assertLessEqual(abs(claims - expected_claims), 1)

    def test_rejects_non_positive_or_non_finite_target_fps(self) -> None:
        for target_fps in (0, -1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(target_fps=target_fps):
                with self.assertRaises(ValueError):
                    LatestFrameRateLimiter(target_fps)

    def test_rejects_non_finite_time_without_poisoning_camera_state(self) -> None:
        for invalid_now in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(now=invalid_now):
                limiter = LatestFrameRateLimiter(24)
                self.assertTrue(limiter.claim(0, 10.0))

                with self.assertRaises(ValueError):
                    limiter.claim(0, invalid_now)

                self.assertTrue(limiter.claim(0, 10.0 + 1 / 24))

    def test_documents_single_event_loop_confinement(self) -> None:
        documentation = LatestFrameRateLimiter.__doc__ or ""

        self.assertIn("single event loop", documentation)
        self.assertIn("not thread-safe", documentation)

    def test_first_frame_is_ready_immediately(self) -> None:
        limiter = LatestFrameRateLimiter(24)

        self.assertTrue(limiter.claim(0, 10.0))

    def test_each_camera_is_limited_independently_at_twenty_four_fps(self) -> None:
        limiter = LatestFrameRateLimiter(24)

        self.assertTrue(limiter.claim(0, 10.0))
        self.assertTrue(limiter.claim(1, 10.0))
        self.assertFalse(limiter.claim(0, 10.03))
        self.assertTrue(limiter.claim(0, 10.0 + 1 / 24))
        self.assertFalse(limiter.claim(1, 10.03))

    def test_same_timestamp_is_not_claimed_twice(self) -> None:
        limiter = LatestFrameRateLimiter(24)

        self.assertTrue(limiter.claim(0, 10.0))
        self.assertFalse(limiter.claim(0, 10.0))

    def test_backward_clock_does_not_reset_the_last_claim(self) -> None:
        limiter = LatestFrameRateLimiter(24)

        self.assertTrue(limiter.claim(0, 10.0))
        self.assertFalse(limiter.claim(0, 9.0))
        self.assertTrue(limiter.claim(0, 10.0 + 1 / 24))

    def test_slow_cycle_does_not_create_catch_up_slots(self) -> None:
        limiter = LatestFrameRateLimiter(24)

        self.assertTrue(limiter.claim(0, 1.0))
        self.assertTrue(limiter.claim(0, 2.0))
        self.assertFalse(limiter.claim(0, 2.0))
        self.assertFalse(limiter.claim(0, 2.01))
        self.assertTrue(limiter.claim(0, 2.0 + 1 / 24))

    def test_forget_resets_only_the_restarted_camera(self) -> None:
        limiter = LatestFrameRateLimiter(24)
        limiter.claim(3, 5.0)
        limiter.claim(4, 5.0)

        limiter.forget(3)

        self.assertTrue(limiter.claim(3, 5.01))
        self.assertFalse(limiter.claim(4, 5.01))


class LatestFrameBufferTests(unittest.TestCase):
    def test_documents_zero_copy_frame_ownership(self) -> None:
        documentation = LatestFrameBuffer.__doc__ or ""

        self.assertIn("single event loop", documentation)
        self.assertIn("not thread-safe", documentation)
        self.assertIn("np.ndarray", documentation)
        self.assertIn("zero-copy", documentation)
        self.assertIn("must not mutate or reuse", documentation)

    def test_latest_frame_buffer_overwrites_instead_of_queueing_history(self) -> None:
        limiter = LatestFrameRateLimiter(24)
        buffer = LatestFrameBuffer()
        old_frame = np.zeros((2, 2, 3), dtype=np.uint8)
        newest_frame = np.ones((2, 2, 3), dtype=np.uint8)
        buffer.put(0, old_frame)
        buffer.put(0, newest_frame)

        selected = buffer.take_ready(limiter, 10.0)

        self.assertIs(newest_frame, selected[0])
        self.assertEqual({}, buffer.take_ready(limiter, 11.0))

    def test_busy_sender_keeps_only_one_pending_frame_per_camera(self) -> None:
        limiter = LatestFrameRateLimiter(24)
        buffer = LatestFrameBuffer()
        camera0_latest = np.full((1, 1, 3), 3, dtype=np.uint8)
        camera1_latest = np.full((1, 1, 3), 7, dtype=np.uint8)
        for value in range(4):
            buffer.put(0, np.full((1, 1, 3), value, dtype=np.uint8))
        buffer.put(1, camera1_latest)

        selected = buffer.take_ready(limiter, 20.0)

        self.assertTrue(np.array_equal(camera0_latest, selected[0]))
        self.assertIs(camera1_latest, selected[1])

    def test_frame_is_retained_until_its_camera_is_ready(self) -> None:
        limiter = LatestFrameRateLimiter(24)
        buffer = LatestFrameBuffer()
        pending = np.ones((1, 1, 3), dtype=np.uint8)
        limiter.claim(0, 10.0)
        buffer.put(0, pending)

        self.assertEqual({}, buffer.take_ready(limiter, 10.01))
        selected = buffer.take_ready(limiter, 10.0 + 1 / 24)

        self.assertIs(pending, selected[0])

    def test_take_ready_selects_ready_cameras_independently(self) -> None:
        limiter = LatestFrameRateLimiter(24)
        buffer = LatestFrameBuffer()
        camera0 = np.zeros((1, 1, 3), dtype=np.uint8)
        camera1 = np.ones((1, 1, 3), dtype=np.uint8)
        limiter.claim(0, 10.0)
        buffer.put(0, camera0)
        buffer.put(1, camera1)

        first = buffer.take_ready(limiter, 10.01)
        second = buffer.take_ready(limiter, 10.0 + 1 / 24)

        self.assertEqual([1], list(first))
        self.assertIs(camera1, first[1])
        self.assertEqual([0], list(second))
        self.assertIs(camera0, second[0])

    def test_discard_removes_only_the_selected_camera(self) -> None:
        limiter = LatestFrameRateLimiter(24)
        buffer = LatestFrameBuffer()
        camera1 = np.ones((1, 1, 3), dtype=np.uint8)
        buffer.put(0, np.zeros((1, 1, 3), dtype=np.uint8))
        buffer.put(1, camera1)

        buffer.discard(0)
        selected = buffer.take_ready(limiter, 10.0)

        self.assertEqual([1], list(selected))
        self.assertIs(camera1, selected[1])

    def test_clear_removes_all_pending_frames(self) -> None:
        limiter = LatestFrameRateLimiter(24)
        buffer = LatestFrameBuffer()
        buffer.put(0, np.zeros((1, 1, 3), dtype=np.uint8))
        buffer.put(1, np.ones((1, 1, 3), dtype=np.uint8))

        buffer.clear()

        self.assertEqual({}, buffer.take_ready(limiter, 10.0))


class VideoStreamProtocolTests(unittest.TestCase):
    def test_jpeg_frame_round_trip(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:, :, 1] = 180
        payload = encode_camera_frame(7, frame, VideoStreamConfig(max_width=160))
        self.assertIsNotNone(payload)
        camera_index, timestamp_ms, jpeg = decode_camera_frame(payload or b"")
        self.assertEqual(7, camera_index)
        self.assertGreater(timestamp_ms, 0)
        decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual((120, 160), decoded.shape[:2])

    def test_invalid_frame_header_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_camera_frame(b"not-a-camera-frame")


if __name__ == "__main__":
    unittest.main()
