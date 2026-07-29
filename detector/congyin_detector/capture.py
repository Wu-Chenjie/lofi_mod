from __future__ import annotations

import logging
import platform
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .config import CameraConfig


log = logging.getLogger(__name__)


class Camera:
    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._capture: cv2.VideoCapture | None = None
        self._camera_matrix: np.ndarray | None = None
        self._dist_coeffs: np.ndarray | None = None
        if config.undistort:
            self._load_calibration(config.calibration_file)

    def _load_calibration(self, filename: str) -> None:
        if not filename:
            raise ValueError("camera.undistort=true 时必须配置 calibration_file")
        path = Path(filename).expanduser()
        with np.load(path, allow_pickle=False) as calibration:
            self._camera_matrix = calibration["camera_matrix"]
            self._dist_coeffs = calibration["dist_coeffs"]

    def _open(self) -> None:
        self.close()
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        capture = cv2.VideoCapture(self.config.index, backend)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        capture.set(cv2.CAP_PROP_FPS, self.config.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"无法打开摄像头 #{self.config.index}")
        self._capture = capture
        log.info(
            "摄像头已连接: #%s %.0fx%.0f @ %.1ffps",
            self.config.index,
            capture.get(cv2.CAP_PROP_FRAME_WIDTH),
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
            capture.get(cv2.CAP_PROP_FPS),
        )

    def read(self) -> np.ndarray:
        if self._capture is None or not self._capture.isOpened():
            self._open()
        assert self._capture is not None
        ok, frame = self._capture.read()
        if not ok or frame is None:
            self.close()
            raise RuntimeError("摄像头读取失败")
        if self._camera_matrix is not None and self._dist_coeffs is not None:
            frame = cv2.undistort(frame, self._camera_matrix, self._dist_coeffs)
        return frame

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class CameraWorker:
    """每个摄像头独占一个采集线程，主循环只读取最新帧，慢设备不会拖住其他设备。"""

    def __init__(self, config: CameraConfig) -> None:
        self.index = config.index
        self._camera = Camera(config)
        self._reconnect_sec = config.reconnect_sec
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run, name=f"camera-{self.index}", daemon=True
        )
        self._sequence = 0
        self._frame: np.ndarray | None = None
        self._captured_at = float("-inf")
        self._last_error = ""
        self._started = False
        self._lifecycle_lock = threading.Lock()

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._started:
                return
            self._started = True
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._camera.read()
                with self._lock:
                    self._sequence += 1
                    self._frame = frame
                    self._captured_at = time.monotonic()
                    self._last_error = ""
            except (RuntimeError, cv2.error) as exc:
                message = str(exc)
                with self._lock:
                    changed = message != self._last_error
                    self._last_error = message
                if changed:
                    log.warning("摄像头 #%s: %s", self.index, message)
                self._stop.wait(self._reconnect_sec)

    def snapshot(self) -> tuple[int, np.ndarray | None, float, str]:
        with self._lock:
            return self._sequence, self._frame, self._captured_at, self._last_error

    def stop(self) -> None:
        with self._lifecycle_lock:
            if not self._started:
                self._camera.close()
                return
            self._started = False
            self._stop.set()
            thread = self._thread
        thread.join(timeout=max(2.0, self._reconnect_sec + 0.5))
        self._camera.close()


def probe_cameras(limit: int = 10, exclude: set[int] | None = None) -> list[int]:
    available: list[int] = []
    excluded = exclude or set()
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    for index in range(limit):
        if index in excluded:
            continue
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            ok, _ = capture.read()
            if ok:
                available.append(index)
        capture.release()
    return available
