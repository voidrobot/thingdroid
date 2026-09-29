# SPDX-License-Identifier: Apache-2.0
"""End-to-end integration and sanity test suite for dumb-code-sniffer pipeline."""

import asyncio
import json
from pathlib import Path
import unittest

from scripts.agent.sniffer import DumbCodeSnifferAgent, get_sniffer_llm, load_sniffer_config
from scripts.engine.parser import TreeSitterParserPool
from scripts.engine.registry import SupportedLanguage, detect_language_by_path
from scripts.engine.slicer import TreeSitterSlicer
from scripts.models.contracts import (
    DumbReport,
    LLMProvider,
    MatchAnchor,
    PatchDecision,
    Severity,
    SymbolKind,
    VerificationStatus,
)
from scripts.run import AuditCommand


class TestStrEnumInteroperability(unittest.TestCase):
    """Verify that all domain enums evaluate natively to their raw string values in Python 3.11+."""

    def test_strenum_string_formatting(self):
        cases = [
            (SymbolKind.FUNCTION, "function"),
            (LLMProvider.OPENAI, "openai"),
            (Severity.CRITICAL, "CRITICAL"),
            (SupportedLanguage.RUST, "rust"),
            (SupportedLanguage.PYTHON, "python"),
            (AuditCommand.AUDIT, "audit"),
            (PatchDecision.APPLIED, "APPLIED"),
            (VerificationStatus.PASSED, "PASSED"),
        ]
        for enum_val, expected_str in cases:
            with self.subTest(enum_val=enum_val):
                self.assertEqual(str(enum_val), expected_str)
                self.assertEqual(f"{enum_val}", expected_str)
                self.assertEqual(json.dumps(enum_val), f'"{expected_str}"')
                self.assertEqual(enum_val.value, expected_str)

    def test_llm_client_model_string(self):
        llm = get_sniffer_llm()
        self.assertTrue(llm.model.startswith("openai/"), f"Unexpected model string: {llm.model}")
        self.assertNotIn("LLMProvider", llm.model)


class TestDynamicLanguageDetection(unittest.TestCase):
    """Verify that the engine does not restrict languages upfront and resolves them dynamically per file."""

    def setUp(self):
        self.parser_pool = TreeSitterParserPool()

    def test_dynamic_language_resolution(self):
        rust_path = Path("playground/test_architect_target_proj/pad-imu/src/lib.rs")
        py_path = Path(".agents/skills/dumb-code-sniffer/scripts/run.py")
        unknown_path = Path("README.md")

        rust_cfg = detect_language_by_path(rust_path)
        self.assertIsNotNone(rust_cfg)
        self.assertEqual(rust_cfg.name, SupportedLanguage.RUST)

        py_cfg = detect_language_by_path(py_path)
        self.assertIsNotNone(py_cfg)
        self.assertEqual(py_cfg.name, SupportedLanguage.PYTHON)

        self.assertIsNone(detect_language_by_path(unknown_path))

    def test_ast_slicing_language_agnostic(self):
        rust_path = Path("playground/test_architect_target_proj/pad-imu/src/lib.rs")
        slicer = TreeSitterSlicer(parser_pool=self.parser_pool)
        chunks = slicer.slice_file(rust_path, target_chunk_lines=500)
        self.assertGreater(len(chunks), 0)
        anchor, code_slice = chunks[0]
        self.assertEqual(anchor.language, "rust")
        self.assertEqual(anchor.start_line, 1)


class TestLiveLLMSmoke(unittest.IsolatedAsyncioTestCase):
    """Smoke test invoking local LLM endpoint on a small source file slice."""

    async def test_live_audit_single_slice(self):
        rust_path = Path("playground/test_architect_target_proj/pad-imu/src/lib.rs")
        slicer = TreeSitterSlicer()
        chunks = slicer.slice_file(rust_path, target_chunk_lines=500)
        self.assertGreater(len(chunks), 0)

        anchor, code_slice = chunks[0]
        agent = DumbCodeSnifferAgent(llm=get_sniffer_llm())
        report = await agent.audit_code_slice(
            code_slice=code_slice,
            anchor=anchor,
            resolved_dependencies="",
        )

        self.assertIsInstance(report, DumbReport)
        self.assertIsInstance(report.findings, list)
        for finding in report.findings:
            self.assertIsInstance(finding.dumb_title, str)
            self.assertIsInstance(finding.violation_explanation, str)
            self.assertIsInstance(finding.severity, Severity)


if __name__ == "__main__":
    unittest.main()
