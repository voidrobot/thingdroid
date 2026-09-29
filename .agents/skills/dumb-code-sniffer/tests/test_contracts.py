# SPDX-License-Identifier: Apache-2.0
"""Unit tests for dumb-code-sniffer contracts."""

import unittest
from scripts.models.contracts import (
    AuditDecisionRecord,
    DumbFinding,
    MatchAnchor,
    PatchDecision,
    PatchDecisionItem,
    Severity,
)


class TestContracts(unittest.TestCase):

    def test_match_anchor_zero_drift(self):
        anchor = MatchAnchor(
            file_path="src/lib.rs",
            language="rust",
            start_line=1,
            end_line=10,
            start_byte=0,
            end_byte=150,
        )
        self.assertEqual(anchor.byte_span, 150)
        self.assertEqual(anchor.language, "rust")

    def test_adr_complete_coverage_enforcement(self):
        # 1. Total findings must match decisions length
        finding_id = "test-123"
        item = PatchDecisionItem(
            finding_id=finding_id,
            decision=PatchDecision.APPLIED,
            justification="Refactored with Enum",
        )

        # Valid match
        adr = AuditDecisionRecord(
            target_project="playground/test_architect_target_proj",
            total_findings=1,
            decisions=[item],
        )
        self.assertEqual(adr.total_findings, 1)
        self.assertEqual(adr.debt_ratio_percent, 0.0)

        # Mismatch must raise ValueError
        with self.assertRaises(ValueError):
            AuditDecisionRecord(
                target_project="playground/test_architect_target_proj",
                total_findings=2,  # Claims 2, but only 1 provided!
                decisions=[item],
            )

    def test_adr_debt_ratio_calculation(self):
        item1 = PatchDecisionItem(
            finding_id="1",
            decision=PatchDecision.ACCEPTED_DEBT,
            justification="Intentional FFI performance trade-off",
        )
        item2 = PatchDecisionItem(
            finding_id="2",
            decision=PatchDecision.APPLIED,
            justification="Applied struct modeling",
        )
        adr = AuditDecisionRecord(
            target_project="test",
            total_findings=2,
            decisions=[item1, item2],
        )
        self.assertEqual(adr.debt_ratio_percent, 50.0)


if __name__ == "__main__":
    unittest.main()
