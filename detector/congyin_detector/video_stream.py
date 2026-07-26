from __future__ import annotations

import struct
import time

import cv2
import numpy as np

from .config import VideoStreamConfig


MAGIC = b"CGRF"
VERSION = 1
HEADER = struct.Struct("<4sBHQ")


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
