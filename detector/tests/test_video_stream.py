import unittest

import cv2
import numpy as np

from congyin_detector.config import VideoStreamConfig
from congyin_detector.video_stream import decode_camera_frame, encode_camera_frame


class VideoStreamProtocolTests(unittest.TestCase):
    def test_jpeg_frame_round_trip(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:, :, 1] = 180
        payload = encode_camera_frame(7, frame, VideoStreamConfig(max_width=160))
        self.assertIsNotNone(payload)
        camera_index, timestamp_ms, jpeg = decode_camera_frame(payload or b"")
        self.assertEqual(7, camera_index)
        self.assertGreater(timestamp_ms, 0)
        decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual((120, 160), decoded.shape[:2])

    def test_invalid_frame_header_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_camera_frame(b"not-a-camera-frame")


if __name__ == "__main__":
    unittest.main()
