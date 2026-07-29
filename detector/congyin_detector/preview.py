from __future__ import annotations

import logging

import cv2
import numpy as np


log = logging.getLogger(__name__)


class PreviewController:
    WINDOW_NAME = "Congyin Reminder"

    def __init__(self, initially_visible: bool = False) -> None:
        self.visible = initially_visible
        self.window_created = False
        self.exit_requested = False
        self.window_name = self.WINDOW_NAME

    def show(self) -> None:
        self.visible = True

    def hide(self) -> None:
        self.visible = False
        if self.window_created:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                log.debug("预览窗口已被关闭", exc_info=True)
            self.window_created = False

    def render(self, frame: np.ndarray) -> None:
        if not self.visible:
            return
        try:
            # 标题栏 X 可能在两次 render 之间销毁窗口。必须在 imshow 前检查，
            # 否则 OpenCV 会用同名窗口把它立即重新创建。
            if self.window_created and cv2.getWindowProperty(
                self.window_name, cv2.WND_PROP_VISIBLE
            ) < 1:
                self.hide()
                return
            if not self.window_created:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                self.window_created = True
            cv2.imshow(self.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                self.exit_requested = True
                return
            if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                self.hide()
        except cv2.error:
            log.exception("预览渲染失败；已隐藏预览")
            self.hide()

    def close(self) -> None:
        self.hide()
