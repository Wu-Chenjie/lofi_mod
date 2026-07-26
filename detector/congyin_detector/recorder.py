from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import RecordingConfig


log = logging.getLogger(__name__)


@dataclass(slots=True)
class ActiveClip:
    name: str
    until: float
    frames: list[bytes]


class EventRecorder:
    """保存事件前后短片；环形缓冲存 JPEG，避免长期占用大量内存。"""

    def __init__(self, config: RecordingConfig) -> None:
        self.config = config
        self.output_dir = Path(config.save_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._buffer: deque[tuple[float, bytes]] = deque()
        self._active: list[ActiveClip] = []
        self._last_sample = float("-inf")
        self._frame_size: tuple[int, int] | None = None

    def push(self, frame: np.ndarray, now: float) -> None:
        if now - self._last_sample < 1 / self.config.fps:
            return
        self._last_sample = now
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return
        payload = encoded.tobytes()
        self._frame_size = (frame.shape[1], frame.shape[0])
        self._buffer.append((now, payload))
        while self._buffer and self._buffer[0][0] < now - self.config.pre_seconds:
            self._buffer.popleft()
        for clip in self._active:
            clip.frames.append(payload)
        finished = [clip for clip in self._active if now >= clip.until]
        self._active = [clip for clip in self._active if now < clip.until]
        for clip in finished:
            self._write(clip)

    def trigger(self, behavior: str, now: float) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self._active.append(
            ActiveClip(
                name=f"{stamp}-{behavior}",
                until=now + self.config.post_seconds,
                frames=[payload for _, payload in self._buffer],
            )
        )

    def _write(self, clip: ActiveClip) -> None:
        if not clip.frames or self._frame_size is None:
            return
        path = self.output_dir / f"{clip.name}.mp4"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.config.fps, self._frame_size
        )
        for payload in clip.frames:
            frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                writer.write(frame)
        writer.release()
        log.info("已保存触发片段: %s", path)
