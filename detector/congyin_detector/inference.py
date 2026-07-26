from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from .behavior import Observation
from .config import BehaviorConfig, ModelConfig


@dataclass(frozen=True, slots=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def diagonal(self) -> float:
        return hypot(self.x2 - self.x1, self.y2 - self.y1)


@dataclass(slots=True)
class InferenceResult:
    observation: Observation
    frame: np.ndarray
    person_box: Box | None
    phone_boxes: list[Box]
    keypoints: np.ndarray | None


class VisionInference:
    """使用 Ultralytics 的 COCO detect + pose 模型，不维护自定义推理轮子。"""

    def __init__(self, model: ModelConfig, behavior: BehaviorConfig) -> None:
        self.config = model
        self.behavior = behavior
        self.detect_model = YOLO(model.detect)
        self.pose_model = YOLO(model.pose)
        self.device: Any = None if model.device == "auto" else model.device

    def infer(self, frame: np.ndarray, timestamp: float) -> InferenceResult:
        common = dict(
            source=frame,
            imgsz=self.config.image_size,
            conf=self.config.confidence,
            device=self.device,
            verbose=False,
        )
        detect_result = self.detect_model.predict(**common)[0]
        pose_result = self.pose_model.predict(**common)[0]

        person_boxes: list[Box] = []
        phone_boxes: list[Box] = []
        if detect_result.boxes is not None:
            for raw in detect_result.boxes:
                class_id = int(raw.cls.item())
                coords = raw.xyxy[0].cpu().tolist()
                box = Box(*coords, float(raw.conf.item()))
                if class_id == 0:
                    person_boxes.append(box)
                elif class_id == 67:
                    phone_boxes.append(box)

        person_box, keypoints = self._largest_pose(pose_result)
        if person_box is None and person_boxes:
            person_box = max(
                person_boxes, key=lambda box: (box.x2 - box.x1) * (box.y2 - box.y1)
            )

        phone_near_hand = False
        head_down = False
        lying_pose = False
        confidence = person_box.confidence if person_box else 0.0
        if person_box is not None and keypoints is not None:
            phone_near_hand, phone_conf = self._phone_near_wrist(
                phone_boxes, person_box, keypoints
            )
            head_down = self._head_down(keypoints)
            lying_pose = self._lying(keypoints)
            confidence = min(confidence, phone_conf) if phone_near_hand else confidence

        observation = Observation(
            timestamp=timestamp,
            person_present=person_box is not None,
            phone_near_hand=phone_near_hand,
            head_down=head_down,
            lying_pose=lying_pose,
            confidence=max(0.0, min(1.0, confidence)),
        )
        return InferenceResult(
            observation=observation,
            frame=frame,
            person_box=person_box,
            phone_boxes=phone_boxes,
            keypoints=keypoints,
        )
    @staticmethod
    def _largest_pose(result: Any) -> tuple[Box | None, np.ndarray | None]:
        if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
            return None, None
        areas = result.boxes.xywh[:, 2] * result.boxes.xywh[:, 3]
        index = int(areas.argmax().item())
        raw_box = result.boxes[index]
        box = Box(*raw_box.xyxy[0].cpu().tolist(), float(raw_box.conf.item()))
        xy = result.keypoints.xy[index].cpu().numpy()
        if result.keypoints.conf is None:
            confidence = np.ones((xy.shape[0], 1), dtype=xy.dtype)
        else:
            confidence = result.keypoints.conf[index].cpu().numpy()[:, None]
        return box, np.concatenate([xy, confidence], axis=1)

    @staticmethod
    def _valid_point(keypoints: np.ndarray, index: int) -> tuple[float, float] | None:
        x, y, confidence = keypoints[index]
        return (float(x), float(y)) if confidence >= 0.25 else None

    def _phone_near_wrist(
        self, phones: list[Box], person: Box, keypoints: np.ndarray
    ) -> tuple[bool, float]:
        wrists = [
            point
            for point in (
                self._valid_point(keypoints, 9),
                self._valid_point(keypoints, 10),
            )
            if point is not None
        ]
        if not wrists:
            return False, 0.0
        max_distance = person.diagonal * self.behavior.phone_wrist_distance_ratio
        for phone in phones:
            cx, cy = phone.center
            # 排除画面中与主体完全无关的手机。
            margin_x = (person.x2 - person.x1) * 0.15
            margin_y = (person.y2 - person.y1) * 0.15
            belongs_to_person = (
                person.x1 - margin_x <= cx <= person.x2 + margin_x
                and person.y1 - margin_y <= cy <= person.y2 + margin_y
            )
            if belongs_to_person and any(
                hypot(cx - wx, cy - wy) <= max_distance for wx, wy in wrists
            ):
                return True, phone.confidence
        return False, 0.0

    def _head_down(self, keypoints: np.ndarray) -> bool:
        nose = self._valid_point(keypoints, 0)
        shoulders = [
            self._valid_point(keypoints, 5), self._valid_point(keypoints, 6)
        ]
        hips = [self._valid_point(keypoints, 11), self._valid_point(keypoints, 12)]
        if nose is None or any(point is None for point in shoulders + hips):
            return False
        shoulder_y = sum(point[1] for point in shoulders if point) / 2
        hip_y = sum(point[1] for point in hips if point) / 2
        torso = max(abs(hip_y - shoulder_y), 1.0)
        head_clearance = (shoulder_y - nose[1]) / torso
        return head_clearance < self.behavior.head_down_ratio

    def _lying(self, keypoints: np.ndarray) -> bool:
        shoulders = [
            self._valid_point(keypoints, 5), self._valid_point(keypoints, 6)
        ]
        hips = [self._valid_point(keypoints, 11), self._valid_point(keypoints, 12)]
        if any(point is None for point in shoulders + hips):
            return False
        sx = sum(point[0] for point in shoulders if point) / 2
        sy = sum(point[1] for point in shoulders if point) / 2
        hx = sum(point[0] for point in hips if point) / 2
        hy = sum(point[1] for point in hips if point) / 2
        horizontal = abs(hx - sx)
        vertical = abs(hy - sy)
        return horizontal > 1 and vertical / horizontal < self.behavior.lying_torso_ratio


def draw_debug(result: InferenceResult, state: str) -> np.ndarray:
    frame = result.frame.copy()
    if result.person_box:
        box = result.person_box
        cv2.rectangle(
            frame, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), (0, 220, 0), 2
        )
    for phone in result.phone_boxes:
        cv2.rectangle(
            frame,
            (int(phone.x1), int(phone.y1)),
            (int(phone.x2), int(phone.y2)),
            (0, 150, 255),
            2,
        )
    if result.keypoints is not None:
        for x, y, confidence in result.keypoints:
            if confidence >= 0.25:
                cv2.circle(frame, (int(x), int(y)), 3, (255, 180, 0), -1)
    flags = result.observation
    label = (
        f"{state.upper()} person={int(flags.person_present)} "
        f"phone={int(flags.phone_near_hand)} head_down={int(flags.head_down)} "
        f"lying={int(flags.lying_pose)}"
    )
    cv2.rectangle(frame, (8, 8), (min(frame.shape[1] - 8, 760), 42), (0, 0, 0), -1)
    cv2.putText(frame, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return frame
