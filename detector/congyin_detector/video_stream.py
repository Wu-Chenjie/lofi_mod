from __future__ import annotations

import struct
import time

import cv2
import numpy as np

from .config import VideoStreamConfig


MAGIC = b"CGRF"
VERSION = 1
HEADER = struct.Struct("<4sBHQ")


class LatestFrameRateLimiter:
    def __init__(self, target_fps: float) -> None:
        self.interval_sec = 1.0 / target_fps
        self._last_claimed_at: dict[int, float] = {}

    def claim(self, camera_index: int, now: float) -> bool:
        last = self._last_claimed_at.get(camera_index, float("-inf"))
        if now - last + 1e-9 < self.interval_sec:
            return False
        self._last_claimed_at[camera_index] = now
        return True

    def forget(self, camera_index: int) -> None:
        self._last_claimed_at.pop(camera_index, None)


class LatestFrameBuffer:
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
    return HEADER.pack(MAGIC, VERSION, camera_index, timestamp_ms) + encoded.tobytes()


def decode_camera_frame(payload: bytes) -> tuple[int, int, bytes]:
    """仅用于协议测试和调试。"""
    if len(payload) <= HEADER.size:
        raise ValueError("摄像头帧过短")
    magic, version, camera_index, timestamp_ms = HEADER.unpack_from(payload)
    if magic != MAGIC or version != VERSION:
        raise ValueError("不支持的摄像头帧协议")
    return camera_index, timestamp_ms, payload[HEADER.size :]
