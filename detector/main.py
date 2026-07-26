from __future__ import annotations

import argparse
import asyncio
import logging
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from congyin_detector.behavior import BehaviorEngine, merge_observations
from congyin_detector.capture import CameraWorker, probe_cameras
from congyin_detector.config import AppConfig, load_config
from congyin_detector.inference import (
    InferenceResult,
    VisionInference,
    draw_debug,
)
from congyin_detector.notifier import NotificationServer
from congyin_detector.protocol import state_message
from congyin_detector.recorder import EventRecorder
from congyin_detector.video_stream import encode_camera_frame


log = logging.getLogger("congyin")


def build_engine(config: AppConfig) -> BehaviorEngine:
    behavior = config.behavior
    pomodoro = config.pomodoro
    return BehaviorEngine(
        enabled=behavior.enabled,
        phone_sec=behavior.phone_sec,
        lying_sec=behavior.lying_sec,
        away_sec=behavior.away_sec,
        sit_too_long_sec=behavior.sit_too_long_sec,
        vote_ratio=behavior.vote_ratio,
        cooldown_sec=behavior.cooldown_sec,
        pomodoro_enabled=pomodoro.enabled,
        focus_sec=pomodoro.focus_minutes * 60,
        rest_sec=pomodoro.rest_minutes * 60,
        pause_during_rest=pomodoro.pause_slacking_during_rest,
    )


def draw_preview_mosaic(
    results: dict[int, InferenceResult], state: str
) -> np.ndarray | None:
    panels = []
    for camera_index, result in sorted(results.items()):
        panel = draw_debug(result, state)
        cv2.putText(
            panel,
            f"CAMERA {camera_index}",
            (16, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (80, 255, 255),
            2,
        )
        target_height = 300
        scale = target_height / panel.shape[0]
        panels.append(
            cv2.resize(
                panel,
                (max(1, round(panel.shape[1] * scale)), target_height),
                interpolation=cv2.INTER_AREA,
            )
        )
    if not panels:
        return None
    mosaic = cv2.hconcat(panels)
    if mosaic.shape[1] > 1920:
        scale = 1920 / mosaic.shape[1]
        mosaic = cv2.resize(
            mosaic,
            (1920, max(1, round(mosaic.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return mosaic


async def run(config: AppConfig, force_no_preview: bool = False) -> None:
    engine = build_engine(config)
    inference = VisionInference(config.model, config.behavior)
    started = time.monotonic()
    workers: dict[int, CameraWorker] = {}
    recorders: dict[int, EventRecorder] = {}
    last_sequences: dict[int, int] = {}
    latest_frames: dict[int, np.ndarray] = {}
    last_results: dict[int, InferenceResult] = {}
    last_streamed: dict[int, float] = {}
    last_probe_at = float("-inf")
    inference_cycle = 0
    detector_available = False
    inference_task: asyncio.Task[tuple[float, dict[int, InferenceResult]]] | None = None
    camera_ttl = max(5.0, config.camera.reconnect_sec * 2)

    def active_camera_indexes() -> list[int]:
        now = time.monotonic()
        active = []
        for camera_index, worker in workers.items():
            _sequence, frame, captured_at, _error = worker.snapshot()
            if frame is not None and now - captured_at <= camera_ttl:
                active.append(camera_index)
        return sorted(active)

    def add_camera(camera_index: int) -> None:
        if camera_index in workers:
            return
        camera_config = config.camera.model_copy(update={"index": camera_index})
        worker = CameraWorker(camera_config)
        workers[camera_index] = worker
        last_sequences[camera_index] = 0
        if config.recording.enabled:
            save_dir = Path(config.recording.save_dir) / f"camera-{camera_index}"
            recorder_config = config.recording.model_copy(
                update={"save_dir": str(save_dir)}
            )
            recorders[camera_index] = EventRecorder(recorder_config)
        worker.start()
        log.info("已接入摄像头 #%s", camera_index)

    async def infer_all(
        frames: dict[int, np.ndarray], timestamp: float
    ) -> tuple[float, dict[int, InferenceResult]]:
        results: dict[int, InferenceResult] = {}
        for camera_index, frame in sorted(frames.items()):
            results[camera_index] = await asyncio.to_thread(
                inference.infer, frame, timestamp
            )
        return timestamp, results

    for configured_index in config.camera.indexes:
        add_camera(configured_index)

    def handle_control(message: dict[str, Any]) -> dict[str, Any] | None:
        message_type = message.get("type")
        if message_type == "mute":
            minutes = float(message.get("minutes", 0))
            engine.mute(time.monotonic(), minutes)
            return {"type": "mute_ack", "minutes": max(0, minutes)}
        if message_type == "config":
            applied: dict[str, Any] = {}
            thresholds = message.get("thresholds", {})
            if isinstance(thresholds, dict):
                numeric = {
                    str(key): float(value)
                    for key, value in thresholds.items()
                    if isinstance(value, (int, float))
                }
                applied["thresholds"] = engine.apply_thresholds(numeric)
            enabled = message.get("enabled")
            if isinstance(enabled, list):
                applied["enabled"] = engine.set_enabled(map(str, enabled))
            return {"type": "config_ack", "applied": applied}
        if message_type == "ping":
            return {"type": "pong", "timestamp": int(time.time())}
        return {"type": "error", "message": f"未知控制消息: {message_type!r}"}

    def server_status() -> dict[str, Any]:
        camera_indexes = active_camera_indexes()
        return {
            "camera_ready": bool(camera_indexes),
            "camera_indexes": camera_indexes,
            "state": engine.state,
        }

    server = NotificationServer(
        config.server.host,
        config.server.port,
        config.server.heartbeat_sec,
        handle_control,
        server_status,
    )
    preview = config.ui.preview and not force_no_preview
    try:
        async with server:
            await server.broadcast(state_message("focus", 0))
            while True:
                now = time.monotonic()
                if (
                    not config.camera.indexes
                    and now - last_probe_at >= config.camera.probe_interval_sec
                ):
                    discovered = await asyncio.to_thread(
                        probe_cameras, config.camera.probe_limit, set(workers)
                    )
                    for camera_index in discovered:
                        add_camera(camera_index)
                    last_probe_at = time.monotonic()

                new_frames: dict[int, np.ndarray] = {}
                for camera_index, worker in workers.items():
                    sequence, frame, captured_at, _error = worker.snapshot()
                    if frame is None or sequence <= last_sequences[camera_index]:
                        continue
                    last_sequences[camera_index] = sequence
                    latest_frames[camera_index] = frame
                    new_frames[camera_index] = frame
                    recorder = recorders.get(camera_index)
                    if recorder:
                        recorder.push(frame, captured_at)

                active_indexes = active_camera_indexes()
                if active_indexes and not detector_available:
                    detector_available = True
                    log.info("摄像头画面已就绪: %s", active_indexes)
                elif not active_indexes and detector_available:
                    detector_available = False
                    engine.mark_unavailable()
                    log.warning("当前没有可用摄像头画面")

                if config.video_stream.enabled and server.has_clients and new_frames:
                    stream_jobs = []
                    for camera_index, frame in new_frames.items():
                        if now - last_streamed.get(camera_index, float("-inf")) < (
                            1 / config.video_stream.fps
                        ):
                            continue
                        last_streamed[camera_index] = now
                        stream_jobs.append(
                            asyncio.to_thread(
                                encode_camera_frame,
                                camera_index,
                                frame,
                                config.video_stream,
                            )
                        )
                    if stream_jobs:
                        payloads = await asyncio.gather(*stream_jobs)
                        for payload in payloads:
                            if payload is not None:
                                await server.broadcast_binary(payload)

                if inference_task is not None and inference_task.done():
                    try:
                        inference_now, completed_results = await inference_task
                    except Exception:
                        log.exception("多摄像头推理失败")
                    else:
                        last_results.update(completed_results)
                        observations = [
                            result.observation for result in completed_results.values()
                        ]
                        output = engine.update(
                            merge_observations(observations, inference_now)
                        )
                        for event in output.events:
                            await server.broadcast(event.to_dict())
                            log.warning(
                                "触发提醒: %s (%.1fs, conf=%.2f)",
                                event.behavior,
                                event.duration_sec,
                                event.confidence,
                            )
                            event_now = time.monotonic()
                            for camera_index in completed_results:
                                recorder = recorders.get(camera_index)
                                if recorder:
                                    recorder.trigger(event.behavior, event_now)
                        if output.state_changed:
                            await server.broadcast(
                                state_message(output.state, output.state_since_sec)
                            )
                    inference_task = None

                if new_frames and active_indexes:
                    inference_cycle += 1
                if (
                    new_frames
                    and active_indexes
                    and inference_task is None
                    and inference_cycle > 0
                    and inference_cycle % config.model.infer_every_n_frames == 0
                ):
                    inference_now = time.monotonic()
                    inference_frames = {
                        camera_index: latest_frames[camera_index]
                        for camera_index in active_indexes
                        if camera_index in latest_frames
                    }
                    if inference_frames:
                        inference_task = asyncio.create_task(
                            infer_all(inference_frames, inference_now)
                        )

                if preview and last_results:
                    shown = draw_preview_mosaic(
                        {
                            index: result
                            for index, result in last_results.items()
                            if index in active_indexes
                        },
                        engine.state,
                    )
                    if shown is not None:
                        cv2.imshow("Congyin Reminder V2 - Q to quit", shown)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                await asyncio.sleep(0.01 if new_frames else 0.05)
    finally:
        if inference_task is not None:
            inference_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await inference_task
        for worker in workers.values():
            worker.stop()
        cv2.destroyAllWindows()
        log.info("检测端已停止（运行 %.1f 秒）", time.monotonic() - started)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="聪音摸鱼提醒系统 V2 检测端")
    parser.add_argument(
        "--config", default=str(Path(__file__).with_name("config.yaml")), help="配置文件"
    )
    parser.add_argument("--no-preview", action="store_true", help="不显示摄像头调试窗口")
    parser.add_argument("--list-cameras", action="store_true", help="列出可读取的摄像头序号")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    if args.list_cameras:
        print("可用摄像头:", probe_cameras())
        return
    asyncio.run(run(load_config(args.config), args.no_preview))


if __name__ == "__main__":
    main()
