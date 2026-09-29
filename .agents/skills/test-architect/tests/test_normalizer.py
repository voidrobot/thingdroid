# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase 1 RustASTNormalizer."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import pytest
import tree_sitter_language_pack as tslp
from normalizer import RustASTNormalizer


@pytest.fixture
def normalizer() -> RustASTNormalizer:
    return RustASTNormalizer()


def test_decouple_standard_inline_test_module(tmp_path: Path, normalizer: RustASTNormalizer) -> None:
    """Verifies that standard #[cfg(test)] mod tests { ... } is decoupled into tests.rs."""
    source_code = b"""pub fn add(a: i32, b: i32) -> i32 {
    a + b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add() {
        assert_eq!(add(2, 3), 5);
    }
}
"""
    src_file = tmp_path / "calc.rs"
    src_file.write_bytes(source_code)

    res = normalizer.normalize_file(src_file)
    assert res is not None
    assert len(res.test_files) == 1
    assert res.extracted_test_modules == ["tests"]

    # Verify production file has no inline test body, only mod tests;
    prod_content = src_file.read_text(encoding="utf-8")
    assert "assert_eq!(add(2, 3), 5);" not in prod_content
    assert "#[cfg(test)] mod tests;" in prod_content
    assert "pub fn add(a: i32, b: i32) -> i32" in prod_content

    # Verify decoupled test file
    test_file = res.test_files[0]
    assert test_file.name == "tests.rs"
    assert test_file.exists()
    test_content = test_file.read_text(encoding="utf-8")
    assert "assert_eq!(add(2, 3), 5);" in test_content
    assert "use super::*;" in test_content


def test_decouple_complex_cfg_predicate(tmp_path: Path, normalizer: RustASTNormalizer) -> None:
    """Verifies that #[cfg(all(test, feature = "mock"))] is identified via AST traversal."""
    source_code = b"""pub fn compute() -> i32 { 100 }

#[cfg(all(test, feature = "mock"))]
mod complex_tests {
    use super::*;

    #[test]
    fn test_compute() {
        assert_eq!(compute(), 100);
    }
}
"""
    src_file = tmp_path / "engine.rs"
    src_file.write_bytes(source_code)

    res = normalizer.normalize_file(src_file)
    assert res is not None
    assert res.extracted_test_modules == ["complex_tests"]

    prod_content = src_file.read_text(encoding="utf-8")
    assert "#[cfg(all(test, feature = \"mock\"))] mod complex_tests;" in prod_content
    assert "assert_eq!(compute(), 100);" not in prod_content

    test_file = res.test_files[0]
    assert test_file.name == "complex_tests.rs"
    assert "assert_eq!(compute(), 100);" in test_file.read_text(encoding="utf-8")


def test_decouple_standalone_and_runner_tests(tmp_path: Path, normalizer: RustASTNormalizer) -> None:
    """Verifies that standalone tests with #[test], #[ignore], or runner #[tokio::test] are excised."""
    source_code = b"""pub fn greet() -> &'static str { "hello" }

#[test]
fn standalone_greet_test() {
    assert_eq!(greet(), "hello");
}

#[tokio::test]
async fn async_greet_test() {
    assert_eq!(greet(), "hello");
}
"""
    src_file = tmp_path / "greeting.rs"
    src_file.write_bytes(source_code)

    res = normalizer.normalize_file(src_file)
    assert res is not None
    assert "standalone_greet_test" in res.extracted_standalone_tests
    assert "async_greet_test" in res.extracted_standalone_tests

    prod_content = src_file.read_text(encoding="utf-8")
    assert "standalone_greet_test" not in prod_content
    assert "async_greet_test" not in prod_content
    assert "#[cfg(test)]\nmod tests;" in prod_content

    test_file = res.test_files[0]
    test_content = test_file.read_text(encoding="utf-8")
    assert "standalone_greet_test" in test_content
    assert "async_greet_test" in test_content


def test_normalization_rollback(tmp_path: Path, normalizer: RustASTNormalizer) -> None:
    """Verifies that normalizer rollback restores exact original bytes and cleans created test files."""
    source_code = b"""pub fn value() -> i32 { 42 }

#[cfg(test)]
mod tests {
    #[test]
    fn test_val() { assert_eq!(value(), 42); }
}
"""
    src_file = tmp_path / "val.rs"
    src_file.write_bytes(source_code)

    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()

    res = normalizer.normalize_file(src_file, backup_dir=backup_dir)
    assert res is not None
    assert res.test_files[0].exists()

    # Roll back
    RustASTNormalizer.rollback([res])

    # Verification: original content restored, test file unlinked
    assert src_file.read_bytes() == source_code
    assert not res.test_files[0].exists()


def test_eager_skeleton_normalization(tmp_path: Path, normalizer: RustASTNormalizer) -> None:
    """Verifies that an un-tested production file gets an eager tests.rs skeleton and mod tests; declaration."""
    source_code = b"""pub struct AnchorSet {
    pub name: &'static str,
}

impl AnchorSet {
    pub fn foot(&self, idx: usize) -> bool {
        idx == 0
    }
}
"""
    src_file = tmp_path / "anchors.rs"
    src_file.write_bytes(source_code)

    res = normalizer.normalize_file(src_file)
    assert res is not None
    assert len(res.test_files) == 1
    assert "tests (skeleton)" in res.extracted_test_modules

    # Check production file
    prod_content = src_file.read_text(encoding="utf-8")
    assert "#[cfg(test)]\nmod tests;" in prod_content
    assert "pub fn foot" in prod_content

    # Check generated tests.rs skeleton
    test_file = res.test_files[0]
    assert test_file.name == "tests.rs"
    assert test_file.exists()
    test_content = test_file.read_text(encoding="utf-8")
    assert "use super::*;" in test_content


def test_rust_module_path_resolver_spec(tmp_path: Path) -> None:
    """Verifies that RustModulePathResolver adheres to official Rust Reference resolution rules."""
    from normalizer import RustModulePathResolver

    # 1. Crate root (lib.rs)
    lib_rs = tmp_path / "src" / "lib.rs"
    res_lib = RustModulePathResolver.resolve_test_file_path(lib_rs, "tests")
    assert res_lib.file_path == tmp_path / "src" / "tests.rs"
    assert res_lib.requires_path_attribute is False

    # 2. File submodule (src/math.rs)
    math_rs = tmp_path / "src" / "math.rs"
    res_math = RustModulePathResolver.resolve_test_file_path(math_rs, "tests")
    assert res_math.file_path == tmp_path / "src" / "math" / "tests.rs"
    assert res_math.requires_path_attribute is False

    # 3. Directory module (src/algo/mod.rs)
    algo_mod = tmp_path / "src" / "algo" / "mod.rs"
    res_algo = RustModulePathResolver.resolve_test_file_path(algo_mod, "tests")
    assert res_algo.file_path == tmp_path / "src" / "algo" / "tests.rs"
    assert res_algo.requires_path_attribute is False

    # 4. Nested inline module (mod outer { mod inner { mod tests {} } }) inside src/math.rs
    res_nested = RustModulePathResolver.resolve_test_file_path(
        math_rs, "tests", ancestor_chain=("outer", "inner")
    )
    assert res_nested.file_path == tmp_path / "src" / "math" / "outer" / "inner" / "tests.rs"
    assert res_nested.requires_path_attribute is True
    assert res_nested.path_attribute_value == "math/outer/inner/tests.rs"


def test_nested_inline_module_path_injection(tmp_path: Path, normalizer: RustASTNormalizer) -> None:
    """Verifies that decoupling an inline module nested inside parent modules injects #[path = '...']."""
    source_code = b"""pub fn top_level() {}

mod outer {
    pub fn inner_fn() {}

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn test_inner() {
            assert!(true);
        }
    }
}
"""
    src_file = tmp_path / "service.rs"
    src_file.write_bytes(source_code)

    res = normalizer.normalize_file(src_file)
    assert res is not None
    assert len(res.test_files) == 1

    # Check that #[path = "service/outer/tests.rs"] was injected
    prod_content = src_file.read_text(encoding="utf-8")
    assert '#[path = "service/outer/tests.rs"]' in prod_content
    assert "#[cfg(test)] mod tests;" in prod_content

    # Check generated test file location
    test_file = res.test_files[0]
    expected_path = tmp_path / "service" / "outer" / "tests.rs"
    assert test_file == expected_path
    assert test_file.exists()


