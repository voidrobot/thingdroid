"""Unit tests verifying Individual Test Isolation and Triage Backlog in pipeline."""
from pathlib import Path
from unittest.mock import MagicMock

from compiler_gate import CompilerGate
from injector import TestInjector
from models import (
    CompilerGateResult,
    FailureCategory,
    GeneratedTestFunction,
    RustTestSuiteBlock,
    StagedContext,
)
from pipeline import isolate_and_triage_tests


def test_individual_isolation_rescues_passing_tests(tmp_path: Path):
    target_file = tmp_path / "math.rs"
    target_file.write_text("pub fn add(a: i32, b: i32) -> i32 { a + b }\n", encoding="utf-8")

    # Construct a suite of 3 tests: 2 passing, 1 assertion failure
    test_ok_1 = GeneratedTestFunction(
        test_fn_name="test_add_positive",
        test_code="#[test]\nfn test_add_positive() {\n    assert_eq!(add(1, 2), 3);\n}\n",
        target_fn="add",
    )
    test_ok_2 = GeneratedTestFunction(
        test_fn_name="test_add_zero",
        test_code="#[test]\nfn test_add_zero() {\n    assert_eq!(add(0, 0), 0);\n}\n",
        target_fn="add",
    )
    test_bad_assert = GeneratedTestFunction(
        test_fn_name="test_add_wrong_expected",
        test_code="#[test]\nfn test_add_wrong_expected() {\n    assert_eq!(add(1, 1), 999);\n}\n",
        target_fn="add",
    )

    suite = RustTestSuiteBlock(
        tests=[test_ok_1, test_bad_assert, test_ok_2],
        required_imports=[],
    )

    injector = TestInjector()
    mock_gate = MagicMock(spec=CompilerGate)

    # Semantic gate passes all 3 tests
    mock_gate.verify_semantic.return_value = (True, "")

    def mock_verify_and_resolve(staged: StagedContext, target_dir: Path):
        # Inspect what test is being staged
        injected = staged.injected_test_names
        if "test_add_wrong_expected" in injected:
            # Simulate assertion failure
            return CompilerGateResult(
                success=False,
                exit_code=101,
                stdout="thread 'tests::test_add_wrong_expected' panicked at math.rs: assertion failed: `(left == right)` left: 2, right: 999",
                stderr="",
                rolled_back=True,
                injected_count=0,
            )
        else:
            return CompilerGateResult(
                success=True,
                exit_code=0,
                stdout="test result: ok. 1 passed",
                stderr="",
                rolled_back=False,
                injected_count=1,
            )

    mock_gate.verify_and_resolve.side_effect = mock_verify_and_resolve

    committed, triage_items = isolate_and_triage_tests(
        test_file=target_file,
        suite=suite,
        injector=injector,
        gate=mock_gate,
        target_path=tmp_path,
    )

    # Invariants verification:
    # 1. Zero collateral damage: the 2 passing tests were COMMITTED!
    assert committed == 2

    # 2. Exactly 1 triage item for the failing test
    assert len(triage_items) == 1
    triage = triage_items[0]
    assert triage.test_fn_name == "test_add_wrong_expected"
    assert triage.target_fn == "add"
    assert triage.failure_category == FailureCategory.ASSERTION_FAILURE
    assert "assertion failed" in triage.diagnostic
    assert "mismatch" in triage.salvageable_hint


def test_individual_isolation_traps_stubbed_tests(tmp_path: Path):
    target_file = tmp_path / "sensor.rs"
    target_file.write_text("pub fn read() -> u32 { 42 }\n", encoding="utf-8")

    test_stub = GeneratedTestFunction(
        test_fn_name="test_empty_stub",
        test_code="#[test]\nfn test_empty_stub() {\n    let _ = read();\n}\n",
        target_fn="read",
    )

    suite = RustTestSuiteBlock(tests=[test_stub], required_imports=[])
    injector = TestInjector()
    gate = CompilerGate()

    committed, triage_items = isolate_and_triage_tests(
        test_file=target_file,
        suite=suite,
        injector=injector,
        gate=gate,
        target_path=tmp_path,
    )

    # Empty stub should be rejected by semantic gate before even compiling
    assert committed == 0
    assert len(triage_items) == 1
    assert triage_items[0].failure_category == FailureCategory.SEMANTIC_GATE_REJECTED
    assert "0 assertions" in triage_items[0].diagnostic
