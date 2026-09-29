"""Unit test suite for Sextant core components."""

import tempfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.contracts import (
    CoordinateVerificationResult,
    SextantQueryResult,
    SpecClassification,
    SyncReport,
)
from core.discovery import identify_content_grammar, is_binary_file, scan_project_files
from core.skeleton import extract_file_signatures, format_file_skeleton_block, patch_project_skeleton
from core.verifier import find_symbol_ast_span, format_markdown_link, verify_symbol_coordinates


def test_contracts_validation():
    """Verify strict Pydantic model contract validation."""
    spec = SpecClassification(
        is_declarative_spec=True,
        target_procedure="raw_full",
        primary_role="Schema",
        detected_language="yaml",
    )
    assert spec.is_declarative_spec is True
    assert spec.detected_language == "yaml"

    # Missing required field should raise ValidationError
    with pytest.raises(ValidationError):
        SpecClassification(is_declarative_spec=True)


def test_zero_assumption_binary_and_file_scanning():
    """Verify file scanner identifies text and rejects binaries/ignored dirs using binaryornot."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        (tmp_path / "src").mkdir()
        (tmp_path / "build").mkdir()
        (tmp_path / ".git").mkdir()

        # Text files
        (tmp_path / "src" / "main.rs").write_text("fn main() {}", encoding="utf-8")
        (tmp_path / "src" / "robot.urdf").write_text("<robot name=\"duck\"/>", encoding="utf-8")
        (tmp_path / "config.yaml").write_text("joint: 1.0\n", encoding="utf-8")

        # Binary file (contains null bytes and binary header)
        (tmp_path / "src" / "model.bin").write_bytes(b"\x00\x01\x02\x03\x04\x00\x00")

        # Files in ignored directories
        (tmp_path / "build" / "output.txt").write_text("log", encoding="utf-8")
        (tmp_path / ".git" / "HEAD").write_text("ref", encoding="utf-8")

        assert is_binary_file(tmp_path / "src" / "model.bin") is True
        assert is_binary_file(tmp_path / "src" / "main.rs") is False

        files = scan_project_files(tmp_path, ignore_dirs=["build"])
        rel_files = {f.name for f in files}

        assert "main.rs" in rel_files
        assert "robot.urdf" in rel_files
        assert "config.yaml" in rel_files
        assert "model.bin" not in rel_files
        assert "output.txt" not in rel_files
        assert "HEAD" not in rel_files


def test_tree_sitter_grammar_discovery():
    """Verify official Tree-sitter registry query without hardcoded extension dictionaries."""
    assert identify_content_grammar(Path("controller.rs")) == ("rust", "codesplit")
    assert identify_content_grammar(Path("env.py")) == ("python", "codesplit")
    assert identify_content_grammar(Path("driver.cpp")) == ("cpp", "codesplit")
    assert identify_content_grammar(Path("config.yaml")) == ("yaml", "codesplit")
    assert identify_content_grammar(Path("doc.md")) == ("markdown", "textsplit")
    # Ambiguous extensions that are not directly in tree-sitter extension table
    assert identify_content_grammar(Path("unknown.custom_spec")) == (None, "ambiguous")


def test_ast_file_signatures():
    """Verify AST parsing for Python and Tree-sitter supported languages."""
    with tempfile.TemporaryDirectory() as tmpdir:
        py_file = Path(tmpdir) / "test_robot.py"
        py_file.write_text(
            "MAX_TORQUE = 5.0\n\n"
            "class Motor:\n"
            "    def enable(self):\n"
            "        pass\n\n"
            "def set_speed(val: float):\n"
            "    pass\n",
            encoding="utf-8",
        )

        sigs = extract_file_signatures(py_file)
        assert any("MAX_TORQUE = ..." in s for s in sigs)
        assert any("class Motor" in s for s in sigs)
        assert any("def enable(self)" in s for s in sigs)
        assert any("def set_speed(val)" in s for s in sigs)


def test_jit_coordinate_verification_and_ast_span():
    """Verify real-time JIT coordinate verification and AST exact span detection."""
    with tempfile.TemporaryDirectory() as tmpdir:
        f_path = Path(tmpdir) / "test_math.py"
        code = (
            "# Top comment line 1\n"
            "# Top comment line 2\n"
            "\n"
            "def calculate_torque(joint_id: int) -> float:\n"
            "    torque = joint_id * 1.5\n"
            "    return torque\n"
            "\n"
            "def apply_damping():\n"
            "    pass\n"
        )
        f_path.write_text(code, encoding="utf-8")

        # AST exact span
        span = find_symbol_ast_span(f_path, "calculate_torque")
        assert span == (4, 6)

        # Verify symbol location
        result = verify_symbol_coordinates(
            physical_file_path=f_path,
            symbol_name="calculate_torque",
            candidate_snippet="def calculate_torque(joint_id: int) -> float:\n    torque = joint_id * 1.5\n    return torque",
        )

        assert result.is_verified is True
        assert result.start_line == 4
        assert result.end_line == 6
        assert "calculate_torque" in result.matched_snippet

        # Shift lines with comments and verify JIT detects the shift dynamically
        shifted_code = (
            "# Added new line A\n"
            "# Added new line B\n"
            "# Added new line C\n"
            + code
        )
        f_path.write_text(shifted_code, encoding="utf-8")

        shifted_result = verify_symbol_coordinates(
            physical_file_path=f_path,
            symbol_name="calculate_torque",
            candidate_snippet="def calculate_torque(joint_id: int) -> float:\n    torque = joint_id * 1.5\n    return torque",
        )

        assert shifted_result.is_verified is True
        # 4 + 3 = 7, 6 + 3 = 9
        assert shifted_result.start_line == 7
        assert shifted_result.end_line == 9


def test_skeleton_partial_patch():
    """Verify memory-level partial patching of skeleton.md without regenerating whole document."""
    with tempfile.TemporaryDirectory() as tmpdir:
        p_dir = Path(tmpdir) / "project"
        p_dir.mkdir()
        cache_dir = Path(tmpdir) / "cache"
        cache_dir.mkdir()

        file_a = p_dir / "a.py"
        file_a.write_text("def func_a():\n    pass\n", encoding="utf-8")

        skeleton_file = cache_dir / "skeleton.md"
        initial_skeleton = (
            "# Architectural Interface Skeleton: project\n\n"
            "### `a.py`\n"
            "  - `L1`: `def func_a()`\n\n"
        )
        skeleton_file.write_text(initial_skeleton, encoding="utf-8")

        # Modify file_a to have new function
        file_a.write_text("def func_a_v2():\n    pass\n", encoding="utf-8")

        patch_project_skeleton(p_dir, ["a.py"], cache_dir)

        updated = skeleton_file.read_text(encoding="utf-8")
        assert "func_a_v2()" in updated
        assert "func_a()" not in updated


def test_cmd_doctor_execution():
    """Verify run.py doctor diagnostic command returns 0."""
    import argparse
    import run
    res = run.cmd_doctor(argparse.Namespace())
    assert res == 0

