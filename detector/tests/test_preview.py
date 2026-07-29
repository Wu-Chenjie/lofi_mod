import unittest
from unittest.mock import patch

import numpy as np

from congyin_detector.preview import PreviewController


class PreviewControllerTests(unittest.TestCase):
    def test_default_state_is_hidden(self) -> None:
        self.assertFalse(PreviewController().visible)

    def test_show_waits_for_a_frame_before_creating_window(self) -> None:
        preview = PreviewController()
        with patch("congyin_detector.preview.cv2") as cv2:
            preview.show()
            cv2.namedWindow.assert_not_called()

    def test_title_bar_close_hides_without_recreating(self) -> None:
        preview = PreviewController(initially_visible=True)
        with patch("congyin_detector.preview.cv2") as cv2:
            cv2.getWindowProperty.return_value = 0.0
            preview.render(np.zeros((16, 16, 3), dtype=np.uint8))
            preview.render(np.zeros((16, 16, 3), dtype=np.uint8))
            self.assertFalse(preview.visible)
            cv2.imshow.assert_called_once()

    def test_close_between_frames_is_checked_before_next_imshow(self) -> None:
        preview = PreviewController(initially_visible=True)
        with patch("congyin_detector.preview.cv2") as cv2:
            cv2.getWindowProperty.side_effect = [1.0, 0.0]
            frame = np.zeros((16, 16, 3), dtype=np.uint8)
            preview.render(frame)
            preview.render(frame)
            self.assertFalse(preview.visible)
            cv2.imshow.assert_called_once()

    def test_hiding_preview_does_not_request_application_exit(self) -> None:
        preview = PreviewController(initially_visible=True)
        preview.hide()
        self.assertFalse(preview.visible)
        self.assertFalse(preview.exit_requested)


if __name__ == "__main__":
    unittest.main()
