import unittest

from congyin_detector.scheduler import InferenceScheduler


class InferenceSchedulerTests(unittest.TestCase):
    def test_five_hz_is_independent_of_camera_frame_count(self) -> None:
        scheduler = InferenceScheduler(target_fps=5)
        self.assertTrue(scheduler.ready(10.0))
        scheduler.mark_started(10.0)
        self.assertFalse(scheduler.ready(10.19))
        self.assertTrue(scheduler.ready(10.20))

    def test_failed_or_slow_cycle_does_not_create_a_backlog(self) -> None:
        scheduler = InferenceScheduler(target_fps=5)
        scheduler.mark_started(2.0)
        scheduler.mark_started(3.0)
        self.assertFalse(scheduler.ready(3.1))
        self.assertTrue(scheduler.ready(3.2))


if __name__ == "__main__":
    unittest.main()
