from __future__ import annotations

import argparse
import asyncio
import logging
import os
import platform
import subprocess
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, suppress
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from congyin_detector.behavior import (
    BehaviorEngine,
    PhoneRuleProgress,
    merge_observations,
)
from congyin_detector.camera_manager import CameraManager, CameraStatus
from congyin_detector.capture import probe_cameras
from congyin_detector.config import AppConfig, VideoStreamConfig, load_config
from congyin_detector.inference import (
    InferenceResult,
    VisionInference,
    draw_debug,
    draw_preview_diagnostics,
)
from congyin_detector.notifier import NotificationServer
from congyin_detector.preview import PreviewController
from congyin_detector.protocol import state_message
from congyin_detector.recorder import EventRecorder
from congyin_detector.scheduler import InferenceScheduler
from congyin_detector.tray import TrayAction, TrayController
from congyin_detector.video_stream import (
    LatestFrameBuffer,
    LatestFrameRateLimiter,
    encode_camera_frame,
)


log = logging.getLogger("congyin")
PREVIEW_CAMERA_HEIGHT = 300
PREVIEW_DIAGNOSTIC_HEIGHT = 180
PREVIEW_MIN_PANEL_WIDTH = 320


class StreamTaskFailureLogLimiter:
    def __init__(self, interval_sec: float = 30.0) -> None:
        self.interval_sec = interval_sec
        self._last_logged_at = float("-inf")

    def failed(self, now: float) -> bool:
        if now - self._last_logged_at < self.interval_sec:
            return False
        self._last_logged_at = now
        return True

    def succeeded(self) -> None:
        self._last_logged_at = float("-inf")


def main_loop_sleep_seconds(
    *,
    has_new_frames: bool,
    video_stream_enabled: bool,
    has_stream_clients: bool,
    has_active_cameras: bool,
    has_pending_stream_work: bool,
) -> float:
    if has_new_frames or (
        video_stream_enabled
        and has_stream_clients
        and (has_active_cameras or has_pending_stream_work)
    ):
        return 0.01
    return 0.05


async def stream_camera_batch(
    frames: dict[int, np.ndarray],
    config: VideoStreamConfig,
    broadcast_binary: Callable[[bytes], Awaitable[None]],
) -> dict[int, str]:
    """Encode a read-only frame snapshot concurrently, then broadcast successes."""
    camera_indexes = list(frames)
    encoded = await asyncio.gather(
        *(
            asyncio.to_thread(
                encode_camera_frame,
                camera_index,
                frames[camera_index],
                config,
            )
            for camera_index in camera_indexes
        ),
        return_exceptions=True,
    )
    failures: dict[int, str] = {}
    first_broadcast_failure: Exception | None = None
    for camera_index, payload in zip(camera_indexes, encoded, strict=True):
        if isinstance(payload, BaseException):
            failures[camera_index] = str(payload)
            continue
        if payload is None:
            failures[camera_index] = "JPEG encoder returned no payload"
            continue
        try:
            await broadcast_binary(payload)
        except Exception as exc:
            if first_broadcast_failure is None:
                first_broadcast_failure = exc
    if first_broadcast_failure is not None:
        raise first_broadcast_failure
    return failures


def build_engine(config: AppConfig) -> BehaviorEngine:
    behavior = config.behavior
    pomodoro = config.pomodoro
    return BehaviorEngine(
        enabled=behavior.enabled,
        phone_sec=behavior.phone_sec,
        phone_strong_vote_ratio=behavior.phone_strong_vote_ratio,
        phone_weak_sec=behavior.phone_weak_sec,
        phone_weak_vote_ratio=behavior.phone_weak_vote_ratio,
        phone_overlap_sec=behavior.phone_overlap_sec,
        phone_overlap_vote_ratio=behavior.phone_overlap_vote_ratio,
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
    results: dict[int, InferenceResult],
    state: str,
    statuses: dict[int, CameraStatus] | None = None,
    model_fps: float = 0.0,
    phone_progress: PhoneRuleProgress | None = None,
) -> np.ndarray | None:
    panels = []
    for camera_index, result in sorted(results.items()):
        status = (statuses or {}).get(camera_index)
        age = status.frame_age_sec if status is not None else 0.0
        metrics = f"age={age:.1f}s model={model_fps:.1f}fps"
        if phone_progress is not None:
            overlap = phone_progress.overlap
            strong = phone_progress.strong
            weak = phone_progress.weak
            metrics += (
                f" O={overlap.elapsed_sec:.1f}/{overlap.duration_sec:.1f}s"
                f" {overlap.vote_ratio:.1%}/{overlap.required_vote_ratio:.1%}"
                f" S={strong.elapsed_sec:.1f}/{strong.duration_sec:.1f}s"
                f" {strong.vote_ratio:.1%}/{strong.required_vote_ratio:.1%}"
                f" W={weak.elapsed_sec:.1f}/{weak.duration_sec:.1f}s"
                f" {weak.vote_ratio:.1%}/{weak.required_vote_ratio:.1%}"
            )
            if phone_progress.latched:
                metrics += " LATCH"
        panel = draw_debug(result, state, "", diagnostics=False)
        scale = PREVIEW_CAMERA_HEIGHT / panel.shape[0]
        camera_panel = cv2.resize(
            panel,
            (max(1, round(panel.shape[1] * scale)), PREVIEW_CAMERA_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )
        panel_width = max(camera_panel.shape[1], PREVIEW_MIN_PANEL_WIDTH)
        if camera_panel.shape[1] < panel_width:
            centered_camera = np.zeros(
                (PREVIEW_CAMERA_HEIGHT, panel_width, 3), dtype=camera_panel.dtype
            )
            left = (panel_width - camera_panel.shape[1]) // 2
            centered_camera[:, left : left + camera_panel.shape[1]] = camera_panel
            camera_panel = centered_camera
        diagnostics = np.zeros(
            (PREVIEW_DIAGNOSTIC_HEIGHT, panel_width, 3), dtype=camera_panel.dtype
        )
        draw_preview_diagnostics(diagnostics, result, state, metrics)
        cv2.putText(
            diagnostics,
            f"CAMERA {camera_index}",
            (16, diagnostics.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (80, 255, 255),
            2,
        )
        panels.append(cv2.vconcat([camera_panel, diagnostics]))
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


async def run(
    config: AppConfig,
    force_no_preview: bool = False,
    log_dir: Path | None = None,
    game_closed: threading.Event | None = None,
) -> None:
    engine = build_engine(config)
    started = time.monotonic()
    manager = CameraManager(config.camera)
    scheduler = InferenceScheduler(config.model.target_fps)
    recorders: dict[int, EventRecorder] = {}
    last_sequences: dict[int, int] = {}
    latest_frames: dict[int, np.ndarray] = {}
    last_results: dict[int, InferenceResult] = {}
    stream_limiter = LatestFrameRateLimiter(config.video_stream.fps)
    stream_buffer = LatestFrameBuffer()
    stream_task: asyncio.Task[dict[int, str]] | None = None
    stream_task_failure_logs = StreamTaskFailureLogLimiter()
    last_encode_failure_logged: dict[int, float] = {}
    detector_available = False
    inference_task: asyncio.Task[
        tuple[float, dict[int, InferenceResult], dict[int, int]]
    ] | None = None
    restart_tasks: dict[int, asyncio.Task[None]] = {}
    camera_generations = {index: 0 for index in config.camera.indexes}
    previous_active_indexes: set[int] = set()
    last_tray_status_at = float("-inf")
    last_valid_result_at = float("-inf")
    next_preview_at = 0.0
    last_completed_at = float("-inf")
    model_fps = 0.0
    stop_requested = False
    resolved_log_dir = (log_dir or Path(__file__).with_name("logs")).resolve()
    tray = TrayController(config.camera.indexes)
    preview = PreviewController(config.ui.preview and not force_no_preview)

    for camera_index in config.camera.indexes:
        last_sequences[camera_index] = 0
        if config.recording.enabled:
            save_dir = Path(config.recording.save_dir) / f"camera-{camera_index}"
            recorder_config = config.recording.model_copy(
                update={"save_dir": str(save_dir)}
            )
            recorders[camera_index] = EventRecorder(recorder_config)

    async def infer_all(
        frames: dict[int, np.ndarray],
        timestamp: float,
        generations: dict[int, int],
    ) -> tuple[float, dict[int, InferenceResult], dict[int, int]]:
        results = await asyncio.to_thread(inference.infer_batch, frames, timestamp)
        return timestamp, results, generations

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
        camera_indexes = manager.active_indexes()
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

    async def cancel_streaming() -> None:
        nonlocal stream_task
        if stream_task is None:
            return
        stream_task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await stream_task
        stream_task = None

    try:
        async with AsyncExitStack() as resources:
            # Claim the listening port before two concurrent launches can open the cameras.
            await resources.enter_async_context(server)
            resources.push_async_callback(cancel_streaming)
            if game_closed is not None and game_closed.is_set():
                return
            inference = VisionInference(config.model, config.behavior)
            if game_closed is not None and game_closed.is_set():
                return
            await manager.start_all()
            log.info("固定摄像头已启动: %s", config.camera.indexes)
            tray.start()
            await server.broadcast(state_message("focus", 0))
            while not stop_requested and not preview.exit_requested:
                if game_closed is not None and game_closed.is_set():
                    break
                now = time.monotonic()

                for camera_index, restart_task in list(restart_tasks.items()):
                    if not restart_task.done():
                        continue
                    try:
                        await restart_task
                    except Exception:
                        log.exception("重启摄像头 #%s 失败", camera_index)
                    else:
                        log.info("已重启摄像头 #%s", camera_index)
                    restart_tasks.pop(camera_index, None)

                if stream_task is not None and stream_task.done():
                    try:
                        failures = await stream_task
                    except Exception:
                        if stream_task_failure_logs.failed(time.monotonic()):
                            log.exception("Camera video stream task failed")
                    else:
                        stream_task_failure_logs.succeeded()
                        failure_now = time.monotonic()
                        for camera_index, reason in failures.items():
                            last_logged = last_encode_failure_logged.get(
                                camera_index, float("-inf")
                            )
                            if failure_now - last_logged < 30:
                                continue
                            log.warning(
                                "Camera #%s video frame dropped: %s",
                                camera_index,
                                reason,
                            )
                            last_encode_failure_logged[camera_index] = failure_now
                    stream_task = None

                for command in tray.commands.drain():
                    if command.action is TrayAction.SHOW_PREVIEW:
                        preview.show()
                        next_preview_at = 0.0
                    elif command.action is TrayAction.HIDE_PREVIEW:
                        preview.hide()
                    elif (
                        command.action is TrayAction.RESTART_CAMERA
                        and command.camera_index is not None
                    ):
                        camera_index = command.camera_index
                        if camera_index in restart_tasks:
                            log.info("摄像头 #%s 已在重启中", camera_index)
                            continue
                        camera_generations[camera_index] = (
                            camera_generations.get(camera_index, 0) + 1
                        )
                        last_sequences.pop(camera_index, None)
                        latest_frames.pop(camera_index, None)
                        last_results.pop(camera_index, None)
                        stream_limiter.forget(camera_index)
                        stream_buffer.discard(camera_index)
                        last_encode_failure_logged.pop(camera_index, None)
                        restart_tasks[camera_index] = manager.restart_in_background(
                            camera_index
                        )
                    elif command.action is TrayAction.OPEN_LOGS:
                        try:
                            if hasattr(os, "startfile"):
                                os.startfile(resolved_log_dir)  # type: ignore[attr-defined]
                            else:
                                opener = "open" if platform.system() == "Darwin" else "xdg-open"
                                subprocess.Popen([opener, str(resolved_log_dir)])
                        except Exception:
                            log.exception("无法打开日志目录: %s", resolved_log_dir)
                    elif command.action is TrayAction.EXIT:
                        stop_requested = True

                new_frames: dict[int, np.ndarray] = {}
                snapshots = manager.snapshots()
                statuses = manager.statuses()
                if now - last_tray_status_at >= 1.0:
                    tray.update_statuses(statuses)
                    last_tray_status_at = now
                for camera_index, (sequence, frame, captured_at, _error) in snapshots.items():
                    if frame is None or sequence <= last_sequences.get(camera_index, 0):
                        continue
                    last_sequences[camera_index] = sequence
                    latest_frames[camera_index] = frame
                    new_frames[camera_index] = frame
                    recorder = recorders.get(camera_index)
                    if recorder:
                        recorder.push(frame, captured_at)

                active_indexes = manager.active_indexes()
                active_set = set(active_indexes)
                lost_indexes = previous_active_indexes - active_set
                if lost_indexes:
                    for camera_index in lost_indexes:
                        stream_limiter.forget(camera_index)
                        stream_buffer.discard(camera_index)
                        last_encode_failure_logged.pop(camera_index, None)
                if previous_active_indexes != active_set:
                    engine.reset_phone_evidence()
                if lost_indexes:
                    log.warning(
                        "摄像头画面中断，已清空手机证据窗口: %s",
                        sorted(lost_indexes),
                    )
                previous_active_indexes = active_set
                if active_indexes and not detector_available:
                    detector_available = True
                    log.info("摄像头画面已就绪: %s", active_indexes)
                elif not active_indexes and detector_available:
                    detector_available = False
                    engine.mark_unavailable()
                    log.warning("当前没有可用摄像头画面")

                if config.video_stream.enabled and server.has_clients:
                    for camera_index, frame in new_frames.items():
                        if camera_index in active_set:
                            stream_buffer.put(camera_index, frame)
                    if stream_task is None:
                        selected = stream_buffer.take_ready(stream_limiter, now)
                        if selected:
                            stream_task = asyncio.create_task(
                                stream_camera_batch(
                                    selected,
                                    config.video_stream,
                                    server.broadcast_binary,
                                )
                            )
                else:
                    stream_buffer.clear()

                if inference_task is not None and inference_task.done():
                    try:
                        (
                            inference_now,
                            completed_results,
                            batch_generations,
                        ) = await inference_task
                    except Exception:
                        log.exception("多摄像头推理失败")
                        if now - last_valid_result_at > max(
                            5.0, 2 / config.model.target_fps
                        ):
                            engine.mark_unavailable()
                    else:
                        completed_results = {
                            camera_index: result
                            for camera_index, result in completed_results.items()
                            if batch_generations.get(camera_index)
                            == camera_generations.get(camera_index)
                        }
                        if completed_results:
                            completion_now = time.monotonic()
                            if last_completed_at != float("-inf"):
                                elapsed = completion_now - last_completed_at
                                model_fps = 1 / elapsed if elapsed > 0 else 0.0
                            last_completed_at = completion_now
                            last_valid_result_at = completion_now
                            last_results.update(completed_results)
                            observations = [
                                result.observation
                                for result in completed_results.values()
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

                if (
                    active_indexes
                    and inference_task is None
                    and scheduler.ready(now)
                ):
                    inference_now = time.monotonic()
                    inference_frames = {
                        camera_index: latest_frames[camera_index]
                        for camera_index in active_indexes
                        if camera_index in latest_frames
                    }
                    if inference_frames:
                        scheduler.mark_started(now)
                        batch_generations = {
                            camera_index: camera_generations[camera_index]
                            for camera_index in inference_frames
                        }
                        inference_task = asyncio.create_task(
                            infer_all(
                                inference_frames,
                                inference_now,
                                batch_generations,
                            )
                        )

                if preview.visible and last_results and now >= next_preview_at:
                    next_preview_at = now + 1 / config.model.target_fps
                    shown = draw_preview_mosaic(
                        {
                            index: result
                            for index, result in last_results.items()
                            if index in active_indexes
                        },
                        engine.state,
                        statuses,
                        model_fps,
                        engine.phone_progress,
                    )
                    if shown is not None:
                        preview.render(shown)
                await asyncio.sleep(
                    main_loop_sleep_seconds(
                        has_new_frames=bool(new_frames),
                        video_stream_enabled=config.video_stream.enabled,
                        has_stream_clients=server.has_clients,
                        has_active_cameras=bool(active_indexes),
                        has_pending_stream_work=stream_task is not None,
                    )
                )
    finally:
        if inference_task is not None:
            inference_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await inference_task
        pending_restarts = list(restart_tasks.values())
        for restart_task in pending_restarts:
            restart_task.cancel()
        if pending_restarts:
            await asyncio.gather(*pending_restarts, return_exceptions=True)
        manager.close()
        preview.close()
        tray.stop()
        log.info("检测端已停止（运行 %.1f 秒）", time.monotonic() - started)


def configure_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    handler = RotatingFileHandler(
        log_dir / "detector.log",
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logging.getLogger().addHandler(handler)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="聪音摸鱼提醒系统 V2 检测端")
    parser.add_argument(
        "--config", default=str(Path(__file__).with_name("config.yaml")), help="配置文件"
    )
    parser.add_argument("--no-preview", action="store_true", help="不显示摄像头调试窗口")
    parser.add_argument("--list-cameras", action="store_true", help="列出可读取的摄像头序号")
    parser.add_argument("--game-port", type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def watch_game_pipe(fd: int) -> threading.Event:
    closed = threading.Event()

    def wait_for_close() -> None:
        try:
            os.read(fd, 1)
        except OSError:
            log.debug("游戏进程管道已断开", exc_info=True)
        finally:
            closed.set()

    threading.Thread(target=wait_for_close, name="game-lifetime", daemon=True).start()
    return closed


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    log_dir = config_path.parent / "logs"
    configure_logging(log_dir)
    if args.list_cameras:
        print("可用摄像头:", probe_cameras())
        return
    config = load_config(config_path)
    game_closed = None
    if args.game_port is not None:
        if args.game_port != config.server.port:
            log.error("Mod 连接端口 %s 与检测端配置 %s 不一致", args.game_port, config.server.port)
            return
        game_closed = watch_game_pipe(sys.stdin.fileno())
    asyncio.run(run(config, args.no_preview, log_dir, game_closed))


if __name__ == "__main__":
    main()
