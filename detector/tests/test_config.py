import tempfile
import unittest
from pathlib import Path

from congyin_detector.config import load_config


class ConfigTests(unittest.TestCase):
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
