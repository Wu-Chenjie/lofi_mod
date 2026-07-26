from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class CameraConfig(StrictModel):
    index: int = Field(0, ge=0)
    indexes: list[int] = []
    probe_limit: int = Field(10, ge=1, le=32)
    probe_interval_sec: float = Field(10, ge=2)
    width: int = Field(1280, ge=320)
    height: int = Field(720, ge=240)
    fps: int = Field(30, ge=1, le=120)
    reconnect_sec: float = Field(2, ge=0.1)
    undistort: bool = False
    calibration_file: str = ""

    @field_validator("indexes")
    @classmethod
    def valid_indexes(cls, indexes: list[int]) -> list[int]:
        if any(index < 0 for index in indexes):
            raise ValueError("camera.indexes 不能包含负数")
        return list(dict.fromkeys(indexes))


class ModelConfig(StrictModel):
    detect: str = "yolov8n.pt"
    pose: str = "yolov8n-pose.pt"
    device: str = "auto"
    image_size: int = Field(640, ge=320, le=1920)
    confidence: float = Field(0.35, ge=0, le=1)
    infer_every_n_frames: int = Field(3, ge=1)


BehaviorName = Literal["phone", "lying", "away", "sit_too_long"]


class BehaviorConfig(StrictModel):
    enabled: list[BehaviorName] = ["phone", "lying", "away", "sit_too_long"]
    phone_sec: float = Field(10, gt=0)
    lying_sec: float = Field(20, gt=0)
    away_sec: float = Field(300, gt=0)
    sit_too_long_sec: float = Field(3000, gt=0)
    vote_ratio: float = Field(0.7, gt=0, le=1)
    cooldown_sec: float = Field(60, ge=0)
    phone_wrist_distance_ratio: float = Field(0.20, gt=0, le=1)
    head_down_ratio: float = Field(0.25, ge=-1, le=2)
    lying_torso_ratio: float = Field(0.85, gt=0, le=2)


class PomodoroConfig(StrictModel):
    enabled: bool = True
    focus_minutes: float = Field(50, gt=0)
    rest_minutes: float = Field(10, gt=0)
    pause_slacking_during_rest: bool = True


class ServerConfig(StrictModel):
    host: str = "127.0.0.1"
    port: int = Field(8765, ge=1, le=65535)
    heartbeat_sec: float = Field(5, ge=1)

    @model_validator(mode="after")
    def loopback_only(self) -> "ServerConfig":
        if self.host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("server.host 必须是回环地址，避免摄像头状态暴露到局域网")
        return self


class VideoStreamConfig(StrictModel):
    enabled: bool = True
    fps: float = Field(5, ge=1, le=15)
    jpeg_quality: int = Field(72, ge=30, le=95)
    max_width: int = Field(640, ge=160, le=1280)


class RecordingConfig(StrictModel):
    enabled: bool = False
    save_dir: str = "./clips"
    pre_seconds: float = Field(5, ge=0)
    post_seconds: float = Field(5, ge=0)
    fps: int = Field(10, ge=1, le=60)


class UiConfig(StrictModel):
    preview: bool = True
    draw_keypoints: bool = True


class AppConfig(StrictModel):
    camera: CameraConfig = CameraConfig()
    model: ModelConfig = ModelConfig()
    behavior: BehaviorConfig = BehaviorConfig()
    pomodoro: PomodoroConfig = PomodoroConfig()
    server: ServerConfig = ServerConfig()
    video_stream: VideoStreamConfig = VideoStreamConfig()
    recording: RecordingConfig = RecordingConfig()
    ui: UiConfig = UiConfig()


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    config = AppConfig.model_validate(raw)
    recording_dir = Path(config.recording.save_dir).expanduser()
    if not recording_dir.is_absolute():
        recording_dir = config_path.parent / recording_dir
    config.recording.save_dir = str(recording_dir.resolve())
    return config
