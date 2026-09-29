"""Unit tests for test-architect Tree-sitter AST preprocessor (Non-destructive Discovery & Feasibility Filtering)."""

from __future__ import annotations

import sys
from pathlib import Path

# Add scripts directory to path
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import pytest
from preprocessor import RustASTPreprocessor

SAMPLE_RUST_SOURCE = b"""//! Module-level doc comment preserving formatting.
use std::collections::HashMap;
use std::sync::Arc;

/// Calculates sum of two integers.
pub fn calculate_sum(a: i32, b: i32) -> i32 {
    a + b
}

/// Helper that is un-tested.
fn un_tested_helper(x: i32) -> i32 {
    x * 2
}

/// Asynchronous network function with I/O coupling.
pub async fn register_robot_handler(session: Arc<Session>) -> Result<(), ()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calculate_sum() {
        assert_eq!(calculate_sum(10, 20), 30);
    }
}
"""


@pytest.fixture
def preprocessor() -> RustASTPreprocessor:
    return RustASTPreprocessor()


def test_ast_discover_inline_tests_non_destructive(tmp_path: Path, preprocessor: RustASTPreprocessor) -> None:
    """Verifies that discovery extracts covered functions without mutating the source file."""
    source_file = tmp_path / "math.rs"
    source_file.write_bytes(SAMPLE_RUST_SOURCE)

    decoupled, covered = preprocessor.decouple_file(source_file)
    assert decoupled is None
    assert "calculate_sum" in covered

    # Source file must be 100% untouched
    assert source_file.read_bytes() == SAMPLE_RUST_SOURCE


def test_ast_feasibility_filtering(tmp_path: Path, preprocessor: RustASTPreprocessor) -> None:
    """Verifies feasibility filter separates pure logic from heavy I/O and covered functions."""
    source_file = tmp_path / "math.rs"
    source_file.write_bytes(SAMPLE_RUST_SOURCE)

    tree = preprocessor.parse_code(SAMPLE_RUST_SOURCE)
    covered = {"calculate_sum"}

    candidates, _ = preprocessor.slice_production_functions(
        source_file, SAMPLE_RUST_SOURCE, tree, covered
    )

    candidate_names = [c.name for c in candidates]
    # Pure un-tested helper must be selected
    assert "un_tested_helper" in candidate_names
    # Covered function must be skipped
    assert "calculate_sum" not in candidate_names
    # Heavy I/O function (register_robot_handler with Arc<Session>) must be filtered out
    assert "register_robot_handler" not in candidate_names


def test_tree_sitter_no_syntax_errors(tmp_path: Path, preprocessor: RustASTPreprocessor) -> None:
    """Ensures parsed AST has no parse errors for standard Rust code."""
    tree = preprocessor.parse_code(SAMPLE_RUST_SOURCE)
    assert not tree.root_node.has_error
