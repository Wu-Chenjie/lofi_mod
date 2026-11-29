import tempfile
import unittest
from pathlib import Path

from congyin_detector.config import AppConfig, load_config


class ConfigTests(unittest.TestCase):
    def test_video_stream_defaults_to_twenty_four_fps(self) -> None:
        stream = AppConfig().video_stream

        self.assertEqual(24, stream.fps)
        self.assertEqual(72, stream.jpeg_quality)
        self.assertEqual(640, stream.max_width)

    def test_video_stream_accepts_fps_bounds_but_rejects_more(self) -> None:
        self.assertEqual(
            1,
            AppConfig.model_validate({"video_stream": {"fps": 1}}).video_stream.fps,
        )
        self.assertEqual(
            30,
            AppConfig.model_validate({"video_stream": {"fps": 30}}).video_stream.fps,
        )
        with self.assertRaises(ValueError):
            AppConfig.model_validate({"video_stream": {"fps": 30.1}})

    def test_formal_config_keeps_capture_and_inference_rates_separate(self) -> None:
        config = load_config(Path(__file__).parents[1] / "config.yaml")

        self.assertEqual(30, config.camera.fps)
        self.assertEqual(5, config.model.target_fps)
        self.assertEqual(24, config.video_stream.fps)
        self.assertEqual(72, config.video_stream.jpeg_quality)
        self.assertEqual(640, config.video_stream.max_width)

    def test_balanced_defaults_use_fixed_dual_cameras_and_split_models(self) -> None:
        config = AppConfig()
        self.assertEqual([0, 1], config.camera.indexes)
        self.assertEqual("yolo11s.pt", config.model.detect)
        self.assertEqual(832, config.model.detect_image_size)
        self.assertEqual(640, config.model.pose_image_size)
        self.assertEqual(0.20, config.model.detect_confidence)
        self.assertEqual(0.35, config.model.pose_confidence)
        self.assertEqual(5.0, config.model.target_fps)
        self.assertFalse(config.ui.preview)

    def test_phone_overlap_defaults_are_configured(self) -> None:
        config = AppConfig()
        self.assertEqual(2.0, config.behavior.phone_overlap_sec)
        self.assertEqual(0.80, config.behavior.phone_overlap_vote_ratio)
        self.assertEqual(0.35, config.behavior.phone_overlap_area_ratio)
        self.assertEqual(0.80, config.behavior.phone_overlap_upper_body_ratio)

    def test_legacy_phone_windows_keep_values_and_get_overlap_defaults(self) -> None:
        config = AppConfig.model_validate(
            {"behavior": {"phone_sec": 12, "phone_weak_sec": 20}}
        )
        self.assertEqual(12, config.behavior.phone_sec)
        self.assertEqual(20, config.behavior.phone_weak_sec)
        self.assertEqual(2.0, config.behavior.phone_overlap_sec)
        self.assertEqual(0.80, config.behavior.phone_overlap_vote_ratio)
        self.assertEqual(0.35, config.behavior.phone_overlap_area_ratio)
        self.assertEqual(0.80, config.behavior.phone_overlap_upper_body_ratio)

    def test_phone_overlap_ratios_reject_out_of_range_values(self) -> None:
        with self.assertRaises(ValueError):
            AppConfig.model_validate(
                {"behavior": {"phone_overlap_area_ratio": 1.01}}
            )
        with self.assertRaises(ValueError):
            AppConfig.model_validate(
                {"behavior": {"phone_overlap_upper_body_ratio": 0}}
            )

    def test_legacy_model_fields_fill_unspecified_split_fields(self) -> None:
        config = AppConfig.model_validate(
            {"model": {"image_size": 704, "confidence": 0.31, "infer_every_n_frames": 6}}
        )
        self.assertEqual(704, config.model.detect_image_size)
        self.assertEqual(704, config.model.pose_image_size)
        self.assertEqual(0.31, config.model.detect_confidence)
        self.assertEqual(0.31, config.model.pose_confidence)
        self.assertEqual(5.0, config.model.target_fps)

    def test_empty_legacy_camera_indexes_resolve_once_to_primary_index(self) -> None:
        config = AppConfig.model_validate({"camera": {"index": 3, "indexes": []}})
        self.assertEqual([3], config.camera.indexes)

    def test_relative_recording_dir_is_resolved_from_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "nested" / "config.yaml"
            config_path.parent.mkdir()
            config_path.write_text(
                "recording:\n  save_dir: ./recordings\n", encoding="utf-8"
            )

            config = load_config(config_path)

            self.assertEqual(
                (config_path.parent / "recordings").resolve(),
                Path(config.recording.save_dir),
            )


if __name__ == "__main__":
    unittest.main()
