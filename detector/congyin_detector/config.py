from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class CameraConfig(StrictModel):
    index: int = Field(0, ge=0)
    indexes: list[int] = Field(default_factory=lambda: [0, 1])
    startup_stagger_sec: float = Field(1.5, ge=0, le=10)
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
    detect: str = "yolo11s.pt"
    pose: str = "yolov8n-pose.pt"
    device: str = "auto"
    detect_image_size: int = Field(832, ge=320, le=1920)
    pose_image_size: int = Field(640, ge=320, le=1920)
    detect_confidence: float = Field(0.20, ge=0, le=1)
    pose_confidence: float = Field(0.35, ge=0, le=1)
    target_fps: float = Field(5.0, ge=1, le=30)
    image_size: int | None = Field(None, ge=320, le=1920)
    confidence: float | None = Field(None, ge=0, le=1)
    infer_every_n_frames: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def migrate_legacy_fields(self) -> "ModelConfig":
        supplied = self.model_fields_set
        if self.image_size is not None:
            if "detect_image_size" not in supplied:
                self.detect_image_size = self.image_size
            if "pose_image_size" not in supplied:
                self.pose_image_size = self.image_size
        if self.confidence is not None:
            if "detect_confidence" not in supplied:
                self.detect_confidence = self.confidence
            if "pose_confidence" not in supplied:
                self.pose_confidence = self.confidence
        return self


BehaviorName = Literal["phone", "lying", "away", "sit_too_long"]


class BehaviorConfig(StrictModel):
    enabled: list[BehaviorName] = Field(
        default_factory=lambda: ["phone", "lying", "away", "sit_too_long"]
    )
    phone_sec: float = Field(10, gt=0)
    phone_weak_sec: float = Field(18, gt=0)
    phone_strong_vote_ratio: float = Field(0.70, gt=0, le=1)
    phone_weak_vote_ratio: float = Field(0.80, gt=0, le=1)
    phone_overlap_sec: float = Field(2, gt=0)
    phone_overlap_vote_ratio: float = Field(0.80, gt=0, le=1)
    phone_overlap_area_ratio: float = Field(0.35, gt=0, le=1)
    phone_overlap_upper_body_ratio: float = Field(0.80, gt=0, le=1)
    lying_sec: float = Field(20, gt=0)
    away_sec: float = Field(300, gt=0)
    sit_too_long_sec: float = Field(3000, gt=0)
    vote_ratio: float = Field(0.7, gt=0, le=1)
    cooldown_sec: float = Field(60, ge=0)
    phone_wrist_distance_ratio: float = Field(0.20, gt=0, le=1)
    head_down_ratio: float = Field(0.25, ge=-1, le=2)
    lying_torso_ratio: float = Field(0.85, gt=0, le=2)

    @model_validator(mode="after")
    def migrate_legacy_vote_ratio(self) -> "BehaviorConfig":
        if (
            "vote_ratio" in self.model_fields_set
            and "phone_strong_vote_ratio" not in self.model_fields_set
        ):
            self.phone_strong_vote_ratio = self.vote_ratio
        return self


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
    fps: float = Field(24, ge=1, le=30)
    jpeg_quality: int = Field(72, ge=30, le=95)
    max_width: int = Field(640, ge=160, le=1280)


class RecordingConfig(StrictModel):
    enabled: bool = False
    save_dir: str = "./clips"
    pre_seconds: float = Field(5, ge=0)
    post_seconds: float = Field(5, ge=0)
    fps: int = Field(10, ge=1, le=60)


class UiConfig(StrictModel):
    preview: bool = False
    draw_keypoints: bool = True


class AppConfig(StrictModel):
    camera: CameraConfig = Field(default_factory=CameraConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    behavior: BehaviorConfig = Field(default_factory=BehaviorConfig)
    pomodoro: PomodoroConfig = Field(default_factory=PomodoroConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    video_stream: VideoStreamConfig = Field(default_factory=VideoStreamConfig)
    recording: RecordingConfig = Field(default_factory=RecordingConfig)
    ui: UiConfig = Field(default_factory=UiConfig)

    @model_validator(mode="after")
    def resolve_legacy_camera_indexes(self) -> "AppConfig":
        if not self.camera.indexes:
            self.camera.indexes = [self.camera.index]
        return self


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
