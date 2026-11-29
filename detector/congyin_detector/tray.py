from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

from .camera_manager import CameraStatus


log = logging.getLogger(__name__)


class TrayAction(Enum):
    SHOW_PREVIEW = auto()
    HIDE_PREVIEW = auto()
    RESTART_CAMERA = auto()
    OPEN_LOGS = auto()
    EXIT = auto()


@dataclass(frozen=True, slots=True)
class TrayCommand:
    action: TrayAction
    camera_index: int | None = None


class TrayCommandQueue:
    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[TrayCommand] = queue.SimpleQueue()

    def request(self, command: TrayCommand) -> None:
        self._queue.put(command)

    def drain(self) -> list[TrayCommand]:
        commands: list[TrayCommand] = []
        while True:
            try:
                commands.append(self._queue.get_nowait())
            except queue.Empty:
                return commands


class TrayController:
    """Windows 托盘薄适配层；回调只写命令队列。"""

    def __init__(
        self,
        camera_indexes: list[int],
        commands: TrayCommandQueue | None = None,
    ) -> None:
        self.camera_indexes = list(camera_indexes)
        self.commands = commands or TrayCommandQueue()
        self._statuses: dict[int, CameraStatus] = {}
        self._status_lock = threading.Lock()
        self._icon = None

    def update_statuses(self, statuses: dict[int, CameraStatus]) -> None:
        with self._status_lock:
            self._statuses = dict(statuses)
        if self._icon is not None:
            try:
                self._icon.update_menu()
            except Exception:
                log.debug("更新托盘菜单失败", exc_info=True)

    def _camera_text(self, index: int) -> str:
        with self._status_lock:
            status = self._statuses.get(index)
        if status is None:
            return f"CAMERA {index}: 等待启动"
        if status.ready:
            return f"CAMERA {index}: 正常 ({status.frame_age_sec:.1f}s)"
        suffix = status.last_error or "无新画面"
        return f"CAMERA {index}: {suffix[:28]}"

    def _restart_camera_action(self, index: int) -> Callable[[object, object], None]:
        def restart_camera(_icon: object, _item: object) -> None:
            self.commands.request(TrayCommand(TrayAction.RESTART_CAMERA, index))

        return restart_camera

    def start(self) -> bool:
        try:
            import pystray
            from PIL import Image, ImageDraw

            image = Image.new("RGBA", (64, 64), (22, 62, 102, 255))
            drawing = ImageDraw.Draw(image)
            drawing.ellipse((12, 12, 52, 52), fill=(76, 210, 126, 255))
            camera_items = [
                pystray.MenuItem(
                    lambda _item, index=index: self._camera_text(index),
                    self._restart_camera_action(index),
                )
                for index in self.camera_indexes
            ]
            menu = pystray.Menu(
                pystray.MenuItem(
                    "显示预览",
                    lambda _icon, _item: self.commands.request(
                        TrayCommand(TrayAction.SHOW_PREVIEW)
                    ),
                ),
                pystray.MenuItem(
                    "隐藏预览",
                    lambda _icon, _item: self.commands.request(
                        TrayCommand(TrayAction.HIDE_PREVIEW)
                    ),
                ),
                *camera_items,
                pystray.Menu.SEPARATOR,
                pystray.MenuItem(
                    "打开日志目录",
                    lambda _icon, _item: self.commands.request(
                        TrayCommand(TrayAction.OPEN_LOGS)
                    ),
                ),
                pystray.MenuItem(
                    "退出检测端",
                    lambda _icon, _item: self.commands.request(
                        TrayCommand(TrayAction.EXIT)
                    ),
                ),
            )
            self._icon = pystray.Icon(
                "congyin-reminder", image, "聪音提醒检测端", menu
            )
            self._icon.run_detached()
            return True
        except Exception:
            self._icon = None
            log.exception("托盘初始化失败；检测端将继续以无托盘模式运行")
            return False

    def stop(self) -> None:
        icon, self._icon = self._icon, None
        if icon is not None:
            try:
                icon.stop()
            except Exception:
                log.debug("停止托盘失败", exc_info=True)
