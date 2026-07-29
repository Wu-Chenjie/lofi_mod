from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import numpy as np

from .capture import CameraWorker
from .config import CameraConfig


@dataclass(frozen=True, slots=True)
class CameraStatus:
    index: int
    ready: bool
    sequence: int
    captured_at: float
    frame_age_sec: float
    last_error: str


class CameraManager:
    def __init__(
        self,
        config: CameraConfig,
        worker_factory: Callable[[CameraConfig], CameraWorker] = CameraWorker,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.workers: dict[int, CameraWorker] = {}
        self._worker_factory = worker_factory
        self._sleep = sleep
        self._clock = clock
        self._ttl_sec = max(5.0, config.reconnect_sec * 2)

    async def start_all(self) -> None:
        indexes = list(self.config.indexes)
        for position, camera_index in enumerate(indexes):
            self._start(camera_index)
            if position + 1 < len(indexes) and self.config.startup_stagger_sec > 0:
                await self._sleep(self.config.startup_stagger_sec)

    def _start(self, camera_index: int) -> None:
        camera_config = self.config.model_copy(update={"index": camera_index})
        worker = self._worker_factory(camera_config)
        self.workers[camera_index] = worker
        worker.start()

    def restart(self, camera_index: int) -> None:
        previous = self._take_for_restart(camera_index)
        if previous is not None:
            previous.stop()
        self._start(camera_index)

    def restart_in_background(self, camera_index: int) -> asyncio.Task[None]:
        """立即移除目标 worker，在后台停止后创建替代 worker。"""
        previous = self._take_for_restart(camera_index)

        async def replace() -> None:
            if previous is not None:
                await asyncio.to_thread(previous.stop)
            self._start(camera_index)

        return asyncio.create_task(replace())

    def _take_for_restart(self, camera_index: int) -> CameraWorker | None:
        if camera_index not in self.config.indexes:
            raise ValueError(f"未管理摄像头 #{camera_index}")
        return self.workers.pop(camera_index, None)

    def snapshots(
        self,
    ) -> dict[int, tuple[int, np.ndarray | None, float, str]]:
        return {index: worker.snapshot() for index, worker in self.workers.items()}

    def active_indexes(self, ttl_sec: float | None = None) -> list[int]:
        now = self._clock()
        ttl = self._ttl_sec if ttl_sec is None else ttl_sec
        return sorted(
            index
            for index, (sequence, frame, captured_at, _error) in self.snapshots().items()
            if sequence > 0 and frame is not None and now - captured_at <= ttl
        )

    def statuses(self) -> dict[int, CameraStatus]:
        now = self._clock()
        result: dict[int, CameraStatus] = {}
        for index, (sequence, frame, captured_at, error) in self.snapshots().items():
            age = max(0.0, now - captured_at)
            result[index] = CameraStatus(
                index=index,
                ready=sequence > 0 and frame is not None and age <= self._ttl_sec,
                sequence=sequence,
                captured_at=captured_at,
                frame_age_sec=age,
                last_error=error,
            )
        return result

    def close(self) -> None:
        workers = list(self.workers.values())
        self.workers.clear()
        for worker in workers:
            worker.stop()
