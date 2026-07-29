import unittest

import numpy as np

from congyin_detector.camera_manager import CameraManager
from congyin_detector.config import CameraConfig


def frame() -> np.ndarray:
    return np.zeros((4, 4, 3), dtype=np.uint8)


class FakeWorker:
    created: list["FakeWorker"] = []

    def __init__(self, config: CameraConfig) -> None:
        self.index = config.index
        self.started = False
        self.stopped = False
        self.stop_count = 0
        self.result = (0, None, float("-inf"), "")
        type(self).created.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True
        self.stop_count += 1

    def snapshot(self):
        return self.result


async def record_sleep(values: list[float], seconds: float) -> None:
    values.append(seconds)


class CameraManagerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        FakeWorker.created.clear()

    async def make_started_manager(self, now: float = 20.0) -> CameraManager:
        manager = CameraManager(
            CameraConfig(indexes=[0, 1], startup_stagger_sec=0),
            worker_factory=FakeWorker,
            clock=lambda: now,
        )
        await manager.start_all()
        return manager

    async def test_start_all_uses_fixed_indexes_and_staggers(self) -> None:
        sleeps: list[float] = []
        manager = CameraManager(
            CameraConfig(indexes=[0, 1], startup_stagger_sec=1.5),
            worker_factory=FakeWorker,
            sleep=lambda seconds: record_sleep(sleeps, seconds),
        )
        await manager.start_all()
        self.assertEqual([0, 1], list(manager.workers))
        self.assertEqual([1.5], sleeps)

    async def test_restart_one_camera_does_not_stop_the_other(self) -> None:
        manager = await self.make_started_manager()
        original_zero = manager.workers[0]
        original_one = manager.workers[1]
        manager.restart(0)
        self.assertTrue(original_zero.stopped)
        self.assertFalse(original_one.stopped)
        self.assertIs(original_one, manager.workers[1])

    async def test_background_restart_detaches_only_target_before_waiting(self) -> None:
        manager = await self.make_started_manager()
        original_one = manager.workers[1]
        restart = manager.restart_in_background(0)
        self.assertNotIn(0, manager.workers)
        self.assertIs(original_one, manager.workers[1])
        await restart
        self.assertIn(0, manager.workers)
        self.assertIs(original_one, manager.workers[1])

    async def test_health_contains_frame_age_and_last_error(self) -> None:
        manager = await self.make_started_manager(now=20.0)
        manager.workers[0].result = (4, frame(), 18.5, "")
        status = manager.statuses()[0]
        self.assertAlmostEqual(1.5, status.frame_age_sec)
        self.assertTrue(status.ready)

    async def test_close_stops_each_worker_once(self) -> None:
        manager = await self.make_started_manager()
        created = list(FakeWorker.created)
        manager.close()
        manager.close()
        self.assertEqual([1, 1], [worker.stop_count for worker in created])


if __name__ == "__main__":
    unittest.main()
