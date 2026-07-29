import tempfile
import unittest
from pathlib import Path

from congyin_detector.config import AppConfig, load_config


class ConfigTests(unittest.TestCase):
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
