from __future__ import annotations


class InferenceScheduler:
    def __init__(self, target_fps: float) -> None:
        self.interval_sec = 1.0 / target_fps
        self.last_started_at = float("-inf")

    def ready(self, now: float) -> bool:
        # 避免 10.20 - 10.00 被二进制浮点表示成略小于 0.20。
        return now - self.last_started_at + 1e-9 >= self.interval_sec

    def mark_started(self, now: float) -> None:
        self.last_started_at = now
