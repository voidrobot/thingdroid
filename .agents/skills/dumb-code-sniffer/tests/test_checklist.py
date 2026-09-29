# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Antigravity task.md checklist generation in dumb-code-sniffer."""

import tempfile
import unittest
from pathlib import Path

from scripts.models.contracts import AuditSummaryManifest, FileSummaryEntry
from scripts.run import derive_default_output_dir, run_checklist


class TestChecklistGeneration(unittest.TestCase):
    """Test checklist generation from summary.json manifests."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.proj_path = Path(self.temp_dir.name) / "dummy_polyglot_project"
        self.proj_path.mkdir(parents=True, exist_ok=True)

        # Create simulated .cache output directory
        self.cache_dir = derive_default_output_dir(self.proj_path)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Populate a sample AuditSummaryManifest with polyglot files
        manifest = AuditSummaryManifest(
            target=str(self.proj_path),
            total_files=4,
            total_chunks=6,
            total_findings=12,
            dry_run=False,
            files={
                "core/engine.rs": FileSummaryEntry(findings_count=5, has_dumb_code=True, report_path="reports/core/engine.rs.json"),
                "core/state.rs": FileSummaryEntry(findings_count=3, has_dumb_code=True, report_path="reports/core/state.rs.json"),
                "api/handler.py": FileSummaryEntry(findings_count=4, has_dumb_code=True, report_path="reports/api/handler.py.json"),
                "utils/helpers.ts": FileSummaryEntry(findings_count=0, has_dumb_code=False, report_path="reports/utils/helpers.ts.json"),
            },
        )
        (self.cache_dir / "summary.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_checklist_file_creation(self) -> None:
        """Verify that checklist writes an Antigravity task.md correctly."""
        out_file = Path(self.temp_dir.name) / "task.md"
        ret = run_checklist(self.proj_path, output_path=out_file)
        self.assertEqual(ret, 0)
        self.assertTrue(out_file.is_file())

        content = out_file.read_text(encoding="utf-8")
        self.assertIn("# Task Checklist:", content)
        self.assertIn("### [core] (2 files, 8 findings)", content)
        self.assertIn("### [api] (1 files, 4 findings)", content)
        self.assertIn("### [utils] (1 files, 0 findings)", content)
        self.assertIn("- [ ] `core/engine.rs` (Findings: 5)", content)
        self.assertIn("- [ ] `api/handler.py` (Findings: 4)", content)
        self.assertIn("- [x] `utils/helpers.ts` (Clean: 0 findings)", content)

    def test_checklist_missing_summary(self) -> None:
        """Verify that run_checklist gracefully returns error code 1 if summary.json is missing."""
        non_existent_proj = Path(self.temp_dir.name) / "ghost_project"
        ret = run_checklist(non_existent_proj)
        self.assertEqual(ret, 1)


if __name__ == "__main__":
    unittest.main()
