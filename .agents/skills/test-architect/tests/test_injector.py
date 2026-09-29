# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Inline TestInjector."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from injector import TestInjector
from models import GeneratedTestFunction, RustTestSuiteBlock


def test_injector_inline_into_existing_mod_tests():
    injector = TestInjector()

    initial_content = """pub fn compute(x: u32) -> u32 {
    x * 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_existing_func() {
        assert_eq!(compute(2), 4);
    }
}
"""
    with TemporaryDirectory() as tmpdir:
        source_file = Path(tmpdir) / "math.rs"
        source_file.write_text(initial_content)

        suite = RustTestSuiteBlock(
            tests=[
                GeneratedTestFunction(
                    target_fn="compute",
                    test_fn_name="test_existing_func",
                    test_code="#[test]\nfn test_existing_func() {\n    assert_eq!(compute(3), 6);\n}",
                    description="Duplicate test name that should be suffixed",
                ),
                GeneratedTestFunction(
                    target_fn="compute",
                    test_fn_name="test_new_func",
                    test_code="#[test]\nfn test_new_func() {\n    assert_eq!(compute(0), 0);\n}",
                    description="Brand new test",
                ),
            ],
            required_imports=["use std::collections::HashMap;"],
        )

        staged = injector.stage_tests(source_file, suite)

        assert staged.test_file == str(source_file.resolve())
        # First test should have been renamed to avoid collision
        assert "test_existing_func_1" in staged.injected_test_names
        assert "test_new_func" in staged.injected_test_names

        content = source_file.read_text()
        assert "pub fn compute(x: u32) -> u32" in content
        assert "use std::collections::HashMap;" in content
        assert "fn test_existing_func_1()" in content
        assert "fn test_new_func()" in content

        # Verify rollback restores exact original bytes
        injector.rollback(staged)
        assert source_file.read_text() == initial_content


def test_injector_inline_creates_new_mod_tests():
    injector = TestInjector()

    initial_content = """pub fn add(a: i32, b: i32) -> i32 {
    a + b
}
"""
    with TemporaryDirectory() as tmpdir:
        source_file = Path(tmpdir) / "calc.rs"
        source_file.write_text(initial_content)

        suite = RustTestSuiteBlock(
            tests=[
                GeneratedTestFunction(
                    target_fn="add",
                    test_fn_name="test_add",
                    test_code="#[test]\nfn test_add() {\n    assert_eq!(add(2, 2), 4);\n}",
                )
            ],
            required_imports=[],
        )

        staged = injector.stage_tests(source_file, suite)
        content = source_file.read_text()
        assert "pub fn add(a: i32, b: i32) -> i32" in content
        assert "#[cfg(test)]\nmod tests {" in content
        assert "use super::*;" in content
        assert "fn test_add()" in content

        # Rollback restores exact original content
        injector.rollback(staged)
        assert source_file.read_text() == initial_content
