from __future__ import annotations

from dataclasses import dataclass
import logging
from math import hypot
from typing import Any

import cv2
import numpy as np

from .behavior import Observation
from .config import BehaviorConfig, ModelConfig


log = logging.getLogger(__name__)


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


@dataclass(frozen=True, slots=True)
class PhoneOverlapEvidence:
    hit: bool
    ratio: float
    confidence: float


def phone_body_overlap(
    phones: list[Box],
    person: Box,
    area_ratio_threshold: float,
    upper_body_ratio: float,
) -> PhoneOverlapEvidence:
    max_ratio = 0.0
    selected_ratio = 0.0
    selected_confidence = 0.0
    hit = False
    upper_body_bottom = person.y1 + (person.y2 - person.y1) * upper_body_ratio

    for phone in phones:
        phone_width = phone.x2 - phone.x1
        phone_height = phone.y2 - phone.y1
        if phone_width <= 0 or phone_height <= 0:
            continue
        phone_area = phone_width * phone_height
        overlap_width = max(0.0, min(person.x2, phone.x2) - max(person.x1, phone.x1))
        overlap_height = max(0.0, min(person.y2, phone.y2) - max(person.y1, phone.y1))
        ratio = overlap_width * overlap_height / phone_area
        max_ratio = max(max_ratio, ratio)

        center_x, center_y = phone.center
        valid = (
            person.x1 <= center_x <= person.x2
            and center_y <= upper_body_bottom
            and ratio >= area_ratio_threshold
        )
        if valid and ratio > selected_ratio:
            hit = True
            selected_ratio = ratio
            selected_confidence = phone.confidence

    if not hit:
        return PhoneOverlapEvidence(False, max_ratio, 0.0)
    return PhoneOverlapEvidence(True, max_ratio, selected_confidence)


@dataclass(slots=True)
class InferenceResult:
    observation: Observation
    frame: np.ndarray
    person_box: Box | None
    phone_boxes: list[Box]
    keypoints: np.ndarray | None
    phone_overlap_ratio: float


class VisionInference:
    """使用 Ultralytics 的 COCO detect + pose 模型，不维护自定义推理轮子。"""

    def __init__(self, model: ModelConfig, behavior: BehaviorConfig) -> None:
        import torch
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT

        self.config = model
        self.behavior = behavior
        self.detect_model = YOLO(model.detect)
        self.pose_model = YOLO(model.pose)
        self.device: Any = (
            (0 if torch.cuda.is_available() else "cpu")
            if model.device == "auto"
            else model.device
        )
        use_fp16 = self.device != "cpu"
        self._precision = (
            {"quantize": 16 if use_fp16 else None}
            if "quantize" in DEFAULT_CFG_DICT
            else {"half": use_fp16}
        )
        log.info(
            "推理设备: %s (%s)，Detect=%s，Pose=%s",
            self.device,
            "FP16" if use_fp16 else "FP32",
            model.detect,
            model.pose,
        )

    def infer(self, frame: np.ndarray, timestamp: float) -> InferenceResult:
        return self.infer_batch({0: frame}, timestamp)[0]

    def infer_batch(
        self, frames: dict[int, np.ndarray], timestamp: float
    ) -> dict[int, InferenceResult]:
        if not frames:
            return {}
        ordered = sorted(frames.items())
        sources = [frame for _, frame in ordered]
        detect_results = self.detect_model.predict(
            source=sources,
            imgsz=self.config.detect_image_size,
            conf=self.config.detect_confidence,
            classes=[0, 67],
            device=self.device,
            verbose=False,
            **self._precision,
        )
        pose_results = self.pose_model.predict(
            source=sources,
            imgsz=self.config.pose_image_size,
            conf=self.config.pose_confidence,
            device=self.device,
            verbose=False,
            **self._precision,
        )
        return {
            camera_index: self._build_result(frame, timestamp, detect, pose)
            for (camera_index, frame), detect, pose in zip(
                ordered, detect_results, pose_results, strict=True
            )
        }

    def _build_result(
        self, frame: np.ndarray, timestamp: float, detect_result: Any, pose_result: Any
    ) -> InferenceResult:
        person_boxes: list[Box] = []
        phone_boxes: list[Box] = []
        if detect_result.boxes is not None:
            boxes = detect_result.boxes.cpu()
            for coords, confidence, class_id in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True
            ):
                box = Box(*coords, confidence)
                if class_id == 0:
                    person_boxes.append(box)
                elif class_id == 67:
                    phone_boxes.append(box)

        person_box, keypoints = self._largest_pose(pose_result)
        if person_box is None and person_boxes:
            person_box = max(
                person_boxes, key=lambda box: (box.x2 - box.x1) * (box.y2 - box.y1)
            )

        phone_strong = False
        phone_weak = False
        phone_near_hand = False
        phone_conf = 0.0
        head_down = False
        lying_pose = False
        confidence = person_box.confidence if person_box else 0.0
        overlap = PhoneOverlapEvidence(False, 0.0, 0.0)
        if person_box is not None:
            overlap = phone_body_overlap(
                phone_boxes,
                person_box,
                self.behavior.phone_overlap_area_ratio,
                self.behavior.phone_overlap_upper_body_ratio,
            )
            if overlap.hit:
                confidence = min(confidence, overlap.confidence)
        if person_box is not None and keypoints is not None:
            phone_strong, phone_weak, phone_near_hand, phone_conf = self._classify_phone(
                phone_boxes, person_box, keypoints
            )
            head_down = self._head_down(keypoints)
            lying_pose = self._lying(keypoints)
            if phone_strong or phone_weak:
                confidence = min(confidence, phone_conf)

        observation = Observation(
            timestamp=timestamp,
            person_present=person_box is not None,
            phone_body_overlap=overlap.hit,
            phone_overlap_confidence=(
                max(0.0, min(1.0, person_box.confidence, overlap.confidence))
                if person_box is not None and overlap.hit
                else 0.0
            ),
            phone_near_hand=phone_near_hand,
            head_down=head_down,
            phone_strong=phone_strong,
            phone_strong_confidence=(
                max(0.0, min(1.0, person_box.confidence, phone_conf))
                if person_box is not None and phone_strong
                else 0.0
            ),
            phone_weak=phone_weak,
            phone_weak_confidence=(
                max(0.0, min(1.0, person_box.confidence, phone_conf))
                if person_box is not None and phone_weak
                else 0.0
            ),
            lying_pose=lying_pose,
            lying_confidence=(
                max(0.0, min(1.0, person_box.confidence))
                if person_box is not None and lying_pose
                else 0.0
            ),
            confidence=max(0.0, min(1.0, confidence)),
        )
        return InferenceResult(
            observation=observation,
            frame=frame,
            person_box=person_box,
            phone_boxes=phone_boxes,
            keypoints=keypoints,
            phone_overlap_ratio=overlap.ratio,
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

    def _classify_phone(
        self, phones: list[Box], person: Box, keypoints: np.ndarray
    ) -> tuple[bool, bool, bool, float]:
        wrists = [
            point
            for point in (
                self._valid_point(keypoints, 9),
                self._valid_point(keypoints, 10),
            )
            if point is not None
        ]
        max_distance = person.diagonal * self.behavior.phone_wrist_distance_ratio
        head_reliable, head_down = self._head_down_state(keypoints)
        nose = self._valid_point(keypoints, 0)
        shoulders = [
            point
            for point in (
                self._valid_point(keypoints, 5),
                self._valid_point(keypoints, 6),
            )
            if point is not None
        ]
        anchors = [point for point in [nose] if point is not None]
        if shoulders:
            anchors.append(
                (
                    sum(point[0] for point in shoulders) / len(shoulders),
                    sum(point[1] for point in shoulders) / len(shoulders),
                )
            )
        for phone in phones:
            cx, cy = phone.center
            # 排除画面中与主体完全无关的手机。
            margin_x = (person.x2 - person.x1) * 0.15
            margin_y = (person.y2 - person.y1) * 0.15
            belongs_to_person = (
                person.x1 - margin_x <= cx <= person.x2 + margin_x
                and person.y1 - margin_y <= cy <= person.y2 + margin_y
            )
            if not belongs_to_person:
                continue
            near_wrist = any(
                hypot(cx - wx, cy - wy) <= max_distance for wx, wy in wrists
            )
            if near_wrist:
                strong = head_reliable and head_down
                weak = strong or not head_reliable
                if strong or weak:
                    return strong, weak, True, phone.confidence
                continue
            upper_body_bottom = person.y1 + (person.y2 - person.y1) * 0.60
            near_upper_anchor = any(
                hypot(cx - ax, cy - ay) <= person.diagonal * 0.35
                for ax, ay in anchors
            )
            if not wrists and cy <= upper_body_bottom and near_upper_anchor:
                return False, True, False, phone.confidence
        return False, False, False, 0.0

    def _head_down_state(self, keypoints: np.ndarray) -> tuple[bool, bool]:
        nose = self._valid_point(keypoints, 0)
        shoulders = [
            self._valid_point(keypoints, 5), self._valid_point(keypoints, 6)
        ]
        hips = [self._valid_point(keypoints, 11), self._valid_point(keypoints, 12)]
        if nose is None or any(point is None for point in shoulders + hips):
            return False, False
        shoulder_y = sum(point[1] for point in shoulders if point) / 2
        hip_y = sum(point[1] for point in hips if point) / 2
        torso = max(abs(hip_y - shoulder_y), 1.0)
        head_clearance = (shoulder_y - nose[1]) / torso
        return True, head_clearance < self.behavior.head_down_ratio

    def _head_down(self, keypoints: np.ndarray) -> bool:
        return self._head_down_state(keypoints)[1]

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


def _debug_lines(result: InferenceResult, state: str) -> tuple[str, str]:
    flags = result.observation
    wrists_visible = result.keypoints is not None and any(
        VisionInference._valid_point(result.keypoints, index) is not None
        for index in (9, 10)
    )
    first_line = (
        f"{state.upper()} person={int(flags.person_present)} "
        f"phone={int(bool(result.phone_boxes))} wrist={int(wrists_visible)} "
        f"head_down={int(flags.head_down)}"
    )
    second_line = (
        f"phone_overlap={int(flags.phone_body_overlap)} "
        f"ratio={result.phone_overlap_ratio:.1%} "
        f"strong={int(flags.phone_strong)} weak={int(flags.phone_weak)} "
        f"lying={int(flags.lying_pose)}"
    )
    return first_line, second_line


def draw_preview_diagnostics(
    frame: np.ndarray, result: InferenceResult, state: str, metrics: str
) -> None:
    first_line, second_line = _debug_lines(result, state)
    state_line, wrist_line = first_line.split(" wrist=", maxsplit=1)
    overlap_line, behavior_line = second_line.split(" strong=", maxsplit=1)
    metric_lines = [metrics.split(" O=", maxsplit=1)[0]]
    window_metrics = metrics[len(metric_lines[0]) :]
    if window_metrics.endswith(" LATCH"):
        metric_lines[0] += " LATCH"
        window_metrics = window_metrics.removesuffix(" LATCH")
    for prefix in ("O=", "S=", "W="):
        marker = f" {prefix}"
        if marker not in window_metrics:
            continue
        after_marker = window_metrics.split(marker, maxsplit=1)[1]
        next_markers = [
            after_marker.find(f" {next_prefix}")
            for next_prefix in ("O=", "S=", "W=")
            if f" {next_prefix}" in after_marker
        ]
        end = min(next_markers) if next_markers else len(after_marker)
        metric_lines.append(f"{prefix}{after_marker[:end]}")

    lines = [
        state_line,
        f"wrist={wrist_line}",
        overlap_line,
        f"strong={behavior_line}",
        *metric_lines,
    ]
    font_scale = 0.45
    text_margin = 16
    line_height = max(
        cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][1]
        for line in lines
    ) + 8
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (text_margin, 8 + line_height * (index + 1) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
        )


def draw_debug(
    result: InferenceResult,
    state: str,
    metrics: str = "",
    diagnostics: bool = True,
) -> np.ndarray:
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
    if not diagnostics:
        return frame
    first_line, second_line = _debug_lines(result, state)
    overlay_bottom = 86 if metrics else 64
    cv2.rectangle(
        frame,
        (8, 8),
        (min(frame.shape[1] - 8, 1120), overlay_bottom),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        frame,
        first_line,
        (16, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        second_line,
        (16, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
    )
    if metrics:
        cv2.putText(
            frame,
            metrics,
            (16, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (210, 230, 255),
            1,
        )
    return frame
