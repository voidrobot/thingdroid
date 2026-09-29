# SPDX-License-Identifier: Apache-2.0
"""Unit tests for CompilerGate and SemanticAssertionGate."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from compiler_gate import CompilerGate, SemanticAssertionGate
from injector import TestInjector
from models import GeneratedTestFunction, RustTestSuiteBlock


def test_semantic_assertion_gate_rejects_empty_stub():
    gate = SemanticAssertionGate()

    # Stubbed test with comments only, 0 assertions
    stub_suite = RustTestSuiteBlock(
        tests=[
            GeneratedTestFunction(
                target_fn="calculate",
                test_fn_name="test_calculate",
                test_code="#[test]\nfn test_calculate() {\n    // Removed: Cannot construct dependencies.\n}",
            )
        ]
    )

    ok, reason, count = gate.verify_suite(stub_suite)
    assert not ok
    assert "0 assertions" in reason
    assert count == 0


def test_semantic_assertion_gate_accepts_assertions():
    gate = SemanticAssertionGate()

    valid_suite = RustTestSuiteBlock(
        tests=[
            GeneratedTestFunction(
                target_fn="add",
                test_fn_name="test_add",
                test_code="#[test]\nfn test_add() {\n    assert_eq!(1 + 1, 2);\n    assert!(true);\n}",
            ),
            GeneratedTestFunction(
                target_fn="panic_case",
                test_fn_name="test_panic",
                test_code="#[test]\n#[should_panic]\nfn test_panic() {\n    panic!(\"boom\");\n}",
            ),
        ]
    )

    ok, reason, count = gate.verify_suite(valid_suite)
    assert ok
    assert count >= 2


def test_compiler_gate_find_manifest():
    gate = CompilerGate()
    target = Path("playground/test_architect_target_proj/uyvy/src/lib.rs").resolve()
    manifest = gate.find_manifest(target)
    assert manifest is not None
    assert manifest.name == "Cargo.toml"


def test_compiler_gate_inline_rollback():
    gate = CompilerGate(
        manifest_path="playground/test_architect_target_proj/Cargo.toml"
    )
    injector = TestInjector()

    # Use uyvy/src/lib.rs as source
    source_file = Path("playground/test_architect_target_proj/uyvy/src/lib.rs").resolve()
    original_bytes = source_file.read_bytes()

    # Synthetic broken test that cannot compile
    broken_suite = RustTestSuiteBlock(
        tests=[
            GeneratedTestFunction(
                target_fn="non_existent",
                test_fn_name="test_broken_compilation",
                test_code="#[test]\nfn test_broken_compilation() {\n    this_symbol_does_not_exist_and_will_fail_compile();\n    assert!(true);\n}",
            )
        ],
        required_imports=[],
    )

    staged = injector.stage_tests(source_file, broken_suite)

    # Gate should detect compilation failure and immediately roll back
    res = gate.verify_and_resolve(staged, target_dir=source_file.parent)
    assert not res.success
    assert res.rolled_back
    assert source_file.read_bytes() == original_bytes
