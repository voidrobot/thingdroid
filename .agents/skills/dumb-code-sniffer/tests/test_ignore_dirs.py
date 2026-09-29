# SPDX-License-Identifier: Apache-2.0
"""Unit tests for --ignore-dirs exclusion filtering."""

import tempfile
import unittest
from pathlib import Path

from scripts.run import scan_source_files


class TestIgnoreDirs(unittest.TestCase):
    """Test file scanning exclusion logic with explicit ignore directories."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        # Create sample project structure
        (self.root / "src").mkdir()
        (self.root / "src" / "main.py").write_text("def run(): pass\n", encoding="utf-8")

        (self.root / "vendor").mkdir()
        (self.root / "vendor" / "lib.py").write_text("def third_party(): pass\n", encoding="utf-8")

        (self.root / "third_party").mkdir()
        (self.root / "third_party" / "other.py").write_text("def other(): pass\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_default_scan_includes_unignored_directories(self) -> None:
        """Verify that vendor and third_party are included by default when not explicitly ignored."""
        files = scan_source_files(self.root)
        file_names = {f.name for f in files}
        self.assertIn("main.py", file_names)
        self.assertIn("lib.py", file_names)
        self.assertIn("other.py", file_names)

    def test_explicit_ignore_dirs_excludes_specified_directories(self) -> None:
        """Verify that directories passed to ignore_dirs are strictly excluded."""
        files = scan_source_files(self.root, ignore_dirs=["vendor", "third_party"])
        file_names = {f.name for f in files}
        self.assertIn("main.py", file_names)
        self.assertNotIn("lib.py", file_names)
        self.assertNotIn("other.py", file_names)


if __name__ == "__main__":
    unittest.main()
