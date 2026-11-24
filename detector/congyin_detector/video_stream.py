from __future__ import annotations

import math
import struct
import time

import cv2
import numpy as np

from .config import VideoStreamConfig


MAGIC = b"CGRF"
VERSION = 1
HEADER = struct.Struct("<4sBHQ")
_TIME_EPSILON_SEC = 1e-9


class LatestFrameRateLimiter:
    """Per-camera phase-preserving limiter for use in a single event loop.

    This mutable helper is not thread-safe.
    """

    def __init__(self, target_fps: float) -> None:
        if not math.isfinite(target_fps) or target_fps <= 0:
            raise ValueError("target_fps must be finite and greater than zero")
        self.interval_sec = 1.0 / target_fps
        self._last_claimed_at: dict[int, float] = {}
        self._next_due_at: dict[int, float] = {}

    def claim(self, camera_index: int, now: float) -> bool:
        if not math.isfinite(now):
            raise ValueError("now must be finite")

        last = self._last_claimed_at.get(camera_index)
        if last is None:
            self._last_claimed_at[camera_index] = now
            self._next_due_at[camera_index] = now + self.interval_sec
            return True
        if now <= last:
            return False

        next_due = self._next_due_at[camera_index]
        if now + _TIME_EPSILON_SEC < next_due:
            return False

        elapsed_intervals = math.floor((now - next_due) / self.interval_sec)
        next_due += max(1, elapsed_intervals + 1) * self.interval_sec
        if next_due <= now + _TIME_EPSILON_SEC:
            skipped = math.floor(
                (now + _TIME_EPSILON_SEC - next_due) / self.interval_sec
            )
            next_due += (skipped + 1) * self.interval_sec

        self._last_claimed_at[camera_index] = now
        self._next_due_at[camera_index] = next_due
        return True

    def forget(self, camera_index: int) -> None:
        self._last_claimed_at.pop(camera_index, None)
        self._next_due_at.pop(camera_index, None)


class LatestFrameBuffer:
    """One-slot-per-camera frame storage for use in a single event loop.

    This mutable buffer is not thread-safe and retains each ``np.ndarray`` by
    reference (zero-copy). After ``put``, callers must not mutate or reuse a
    frame until ``take_ready``, ``discard``, or ``clear`` releases its slot.
    """

    def __init__(self) -> None:
        self._frames: dict[int, np.ndarray] = {}

    def put(self, camera_index: int, frame: np.ndarray) -> None:
        self._frames[camera_index] = frame

    def take_ready(
        self, limiter: LatestFrameRateLimiter, now: float
    ) -> dict[int, np.ndarray]:
        selected: dict[int, np.ndarray] = {}
        for camera_index in sorted(self._frames):
            if not limiter.claim(camera_index, now):
                continue
            selected[camera_index] = self._frames.pop(camera_index)
        return selected

    def discard(self, camera_index: int) -> None:
        self._frames.pop(camera_index, None)

    def clear(self) -> None:
        self._frames.clear()


def encode_camera_frame(
    camera_index: int, frame: np.ndarray, config: VideoStreamConfig
) -> bytes | None:
    """编码供 Mod 显示的低码率 JPEG 帧。头部为 magic/version/index/timestamp_ms。"""
    height, width = frame.shape[:2]
    if width > config.max_width:
        scale = config.max_width / width
        frame = cv2.resize(
            frame,
            (config.max_width, max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(
        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality]
    )
    if not ok:
        return None
    timestamp_ms = time.time_ns() // 1_000_000
    return b"".join((HEADER.pack(MAGIC, VERSION, camera_index, timestamp_ms), encoded))


def decode_camera_frame(payload: bytes) -> tuple[int, int, bytes]:
    """仅用于协议测试和调试。"""
    if len(payload) <= HEADER.size:
        raise ValueError("摄像头帧过短")
    magic, version, camera_index, timestamp_ms = HEADER.unpack_from(payload)
    if magic != MAGIC or version != VERSION:
        raise ValueError("不支持的摄像头帧协议")
    return camera_index, timestamp_ms, payload[HEADER.size :]
