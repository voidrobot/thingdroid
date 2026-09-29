# SPDX-License-Identifier: Apache-2.0
"""Compiler Gate: Strict Zero-Regression Verifier with Semantic Assertion Defense.

Enforces:
1. Semantic Invariant: Discards any test functions with 0 assertions (No Stubbing).
2. Compiler Invariant: Tests must compile and pass without errors.
3. Atomic Rollback: Rolls back immediately if semantic or compiler checks fail.
"""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
from pathlib import Path
from typing import List, Optional, Set, Tuple

import tree_sitter as ts
import tree_sitter_language_pack as tslp

from injector import TestInjector
from models import CompilerGateResult, GeneratedTestFunction, RustTestSuiteBlock, StagedContext

logger = logging.getLogger(__name__)

ASSERTION_MACROS: Set[str] = {
    "assert",
    "assert_eq",
    "assert_ne",
    "assert_matches",
    "debug_assert",
    "debug_assert_eq",
    "debug_assert_ne",
}


def find_cargo_manifest(start_path: Path) -> Optional[Path]:
    """Traverse upwards to locate the nearest Cargo.toml manifest."""
    curr = start_path.resolve()
    if curr.is_file() and curr.name == "Cargo.toml":
        return curr
    if curr.is_file():
        curr = curr.parent

    while curr != curr.parent:
        candidate = curr / "Cargo.toml"
        if candidate.is_file():
            return candidate
        curr = curr.parent
    return None


class SemanticAssertionGate:
    """Verifies that synthesized tests contain actual executable assertions via Tree-sitter AST."""

    def __init__(self) -> None:
        self.language = tslp.get_language("rust")
        self.parser = ts.Parser(self.language)

        self.macro_query = ts.Query(
            self.language,
            """
            (macro_invocation
                macro: [
                    (identifier) @macro_name
                    (scoped_identifier name: (identifier) @macro_name)
                ])
            """,
        )
        self.attr_query = ts.Query(
            self.language,
            """
            (attribute_item
                (attribute
                    [
                        (identifier) @attr_name
                        (scoped_identifier name: (identifier) @attr_name)
                        (call_expression
                            function: [
                                (identifier) @attr_name
                                (scoped_identifier name: (identifier) @attr_name)
                            ])
                    ]))
            """,
        )

    def count_assertions_in_test(self, test_code: str) -> Tuple[int, bool]:
        """Count assertion macro calls and check for #[should_panic] attribute."""
        code_bytes = test_code.encode("utf-8")
        tree = self.parser.parse(code_bytes)
        root = tree.root_node

        cursor_macro = ts.QueryCursor(self.macro_query)
        captures_macro = cursor_macro.captures(root)

        assertion_count = 0
        for node in captures_macro.get("macro_name", []):
            macro_name = code_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()
            if macro_name in ASSERTION_MACROS:
                assertion_count += 1

        cursor_attr = ts.QueryCursor(self.attr_query)
        captures_attr = cursor_attr.captures(root)
        has_should_panic = False
        for node in captures_attr.get("attr_name", []):
            attr_name = code_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()
            if attr_name == "should_panic":
                has_should_panic = True
                break

        return assertion_count, has_should_panic

    def verify_suite(self, suite: RustTestSuiteBlock) -> Tuple[bool, str, int]:
        """Verify that every test function in the suite has at least 1 valid assertion.

        Returns: (success, reason_if_failed, total_assertions)
        """
        if not suite or not suite.tests:
            return False, "Test suite is empty", 0

        total_assertions = 0
        for test_fn in suite.tests:
            count, has_should_panic = self.count_assertions_in_test(test_fn.test_code)
            if count == 0 and not has_should_panic:
                msg = (
                    f"Test function `{test_fn.test_fn_name}` contains 0 assertions "
                    f"and no #[should_panic]. Stubbed/empty tests are strictly forbidden."
                )
                logger.warning("Semantic gate rejected: %s", msg)
                return False, msg, total_assertions
            total_assertions += count

        return True, "", total_assertions


class CompilerGate:
    """Automates semantic assertion verification and cargo test compilation verification."""

    def __init__(
        self,
        manifest_path: Optional[Path | str] = None,
        timeout: float = 45.0,
        run_tests: bool = True,
        test_cmd: Optional[str] = None,
        build_cmd: Optional[str] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve() if manifest_path else None
        self.timeout = timeout
        self.run_tests = run_tests
        self.test_cmd = test_cmd
        self.build_cmd = build_cmd
        self.semantic_gate = SemanticAssertionGate()

    @staticmethod
    def find_manifest(start_dir: Path | str) -> Optional[Path]:
        """Traverse upwards to locate Cargo.toml."""
        return find_cargo_manifest(Path(start_dir))

    def verify_semantic(self, suite: RustTestSuiteBlock) -> Tuple[bool, str]:
        """Check if synthesized suite passes assertion density invariant before touching compiler."""
        ok, reason, _ = self.semantic_gate.verify_suite(suite)
        return ok, reason

    def run_check(
        self,
        target_dir: Optional[Path | str] = None,
        package: Optional[str] = None,
    ) -> CompilerGateResult:
        """Run `cargo test` to strictly verify all tests compile and pass runtime assertions."""
        manifest = self.manifest_path
        if not manifest and target_dir:
            manifest = self.find_manifest(target_dir)

        cwd = manifest.parent if manifest else (Path(target_dir) if target_dir else Path.cwd())

        active_cmd_str = self.test_cmd if self.run_tests else (self.build_cmd or self.test_cmd)
        if active_cmd_str:
            cmd = shlex.split(active_cmd_str)
        else:
            cmd = ["cargo", "test"] if self.run_tests else ["cargo", "test", "--no-run"]
            if manifest:
                cmd.extend(["--manifest-path", str(manifest)])
            if package:
                cmd.extend(["--package", package])

        try:
            res = subprocess.run(
                cmd,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=os.environ.copy(),
            )
            success = res.returncode == 0
            return CompilerGateResult(
                success=success,
                exit_code=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
                rolled_back=False,
            )
        except subprocess.TimeoutExpired as e:
            logger.error("Compiler gate timed out after %.1f seconds", self.timeout)
            return CompilerGateResult(
                success=False,
                exit_code=-1,
                stdout=e.stdout or "" if isinstance(e.stdout, str) else "",
                stderr=f"Compiler gate timed out after {self.timeout}s",
                rolled_back=False,
            )
        except OSError as e:
            logger.error("Failed to execute cargo: %s", e)
            return CompilerGateResult(
                success=False,
                exit_code=-2,
                stdout="",
                stderr=str(e),
                rolled_back=False,
            )

    def verify_and_resolve(
        self,
        staged: StagedContext,
        target_dir: Optional[Path | str] = None,
        package: Optional[str] = None,
    ) -> CompilerGateResult:
        """Verifies staged tests. If compilation fails, immediately rolls back."""
        res = self.run_check(target_dir=target_dir or Path(staged.test_file).parent, package=package)
        if res.success:
            TestInjector.commit(staged)
            return CompilerGateResult(
                success=True,
                exit_code=0,
                stdout=res.stdout,
                stderr=res.stderr,
                rolled_back=False,
                injected_count=len(staged.injected_test_names),
            )
        else:
            logger.warning(
                "Compiler gate failed (exit %d). Initiating atomic rollback on %s",
                res.exit_code,
                staged.test_file,
            )
            rollback_ok = True
            try:
                TestInjector.rollback(staged)
            except Exception as e:
                logger.error("Critical: Rollback failed for %s: %s", staged.test_file, e)
                rollback_ok = False

            return CompilerGateResult(
                success=False,
                exit_code=res.exit_code,
                stdout=res.stdout,
                stderr=res.stderr,
                rolled_back=rollback_ok,
                injected_count=0,
            )
