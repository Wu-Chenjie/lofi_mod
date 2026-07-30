import inspect
import unittest

from congyin_detector.tray import (
    TrayAction,
    TrayCommand,
    TrayCommandQueue,
    TrayController,
)


class TrayCommandQueueTests(unittest.TestCase):
    def test_callbacks_only_enqueue_commands(self) -> None:
        queue = TrayCommandQueue()
        queue.request(TrayCommand(TrayAction.RESTART_CAMERA, camera_index=1))
        self.assertEqual(
            [TrayCommand(TrayAction.RESTART_CAMERA, camera_index=1)], queue.drain()
        )

    def test_drain_is_destructive_and_preserves_order(self) -> None:
        queue = TrayCommandQueue()
        queue.request(TrayCommand(TrayAction.SHOW_PREVIEW))
        queue.request(TrayCommand(TrayAction.EXIT))
        self.assertEqual(2, len(queue.drain()))
        self.assertEqual([], queue.drain())


class TrayControllerTests(unittest.TestCase):
    def test_restart_callback_has_pystray_compatible_signature(self) -> None:
        controller = TrayController([0, 1])

        callback = controller._restart_camera_action(1)

        self.assertEqual(2, len(inspect.signature(callback).parameters))
        callback(object(), object())
        self.assertEqual(
            [TrayCommand(TrayAction.RESTART_CAMERA, camera_index=1)],
            controller.commands.drain(),
        )


if __name__ == "__main__":
    unittest.main()
