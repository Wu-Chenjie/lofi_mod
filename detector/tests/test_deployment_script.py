import unittest
from pathlib import Path


class DeploymentScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parents[2]
        cls.powershell_script = (root / "scripts" / "build_and_deploy_mod.ps1").read_text(
            encoding="utf-8"
        )
        bash_path = root / "deploy.sh"
        cls.bash_bytes = bash_path.read_bytes()
        cls.bash_script = cls.bash_bytes.decode("utf-8")

    def test_powershell_backups_are_outside_bepinex_plugin_tree(self) -> None:
        self.assertIn(
            '$backupRoot = Join-Path $bepInEx "backups/CongyinReminder"',
            self.powershell_script,
        )
        self.assertNotIn(
            '$backup = Join-Path $destination "backups/', self.powershell_script
        )

    def test_bash_backups_are_outside_bepinex_plugin_tree(self) -> None:
        self.assertIn(
            'BACKUP_ROOT="$BEPINEX_DIR/backups/CongyinReminder"', self.bash_script
        )
        self.assertIn('BACKUP_DIR="$BACKUP_ROOT/$timestamp"', self.bash_script)
        self.assertNotIn(
            'BACKUP_DIR="$DESTINATION/backups/', self.bash_script
        )

    def test_bash_script_uses_lf_line_endings(self) -> None:
        self.assertNotIn(b"\r\n", self.bash_bytes)

    def test_both_scripts_migrate_legacy_plugin_backups(self) -> None:
        self.assertIn(
            '$legacyBackup = Join-Path $destination "backups"',
            self.powershell_script,
        )
        self.assertIn(
            'Move-Item -LiteralPath $legacyBackup -Destination $legacyMigration',
            self.powershell_script,
        )
        self.assertIn(
            'LEGACY_BACKUP_DIR="$DESTINATION/backups"', self.bash_script
        )
        self.assertIn(
            'mv -- "$LEGACY_BACKUP_DIR" "$LEGACY_MIGRATION_DIR"',
            self.bash_script,
        )


if __name__ == "__main__":
    unittest.main()
