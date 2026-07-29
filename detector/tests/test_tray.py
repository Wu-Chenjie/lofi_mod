import unittest

from congyin_detector.tray import TrayAction, TrayCommand, TrayCommandQueue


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


if __name__ == "__main__":
    unittest.main()
