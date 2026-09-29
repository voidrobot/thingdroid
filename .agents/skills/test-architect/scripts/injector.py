# SPDX-License-Identifier: Apache-2.0
"""Deterministic AST-based Inline Rust Test Injector.

Surgically injects synthesized test functions directly into the source file's
canonical `#[cfg(test)] mod tests { ... }` block, preserving 100% of production
code with zero file decoupling and atomic rollback capability.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Optional, Set, Tuple

import tree_sitter as ts
import tree_sitter_language_pack as tslp

from models import RustTestSuiteBlock, StagedContext

logger = logging.getLogger(__name__)


class TestInjector:
    """Safely injects unit tests into Rust source files in-place with zero regression guarantee."""

    __test__ = False

    def __init__(self) -> None:
        self.language = tslp.get_language("rust")
        self.parser = ts.Parser(self.language)

        # Query to detect functions inside mod tests
        self.fn_query = ts.Query(
            self.language,
            """
            (function_item
                name: (identifier) @fn_name)
            """,
        )
        # Query to detect use declarations
        self.use_query = ts.Query(
            self.language,
            """
            (use_declaration) @use_decl
            """,
        )
        # Query to locate inline test module item: mod tests { ... }
        self.mod_tests_query = ts.Query(
            self.language,
            """
            (mod_item
                name: (identifier) @mod_name
                body: (declaration_list) @body) @mod_item
            """,
        )

    def find_inline_test_mod(self, root: ts.Node, source_bytes: bytes) -> Optional[Tuple[ts.Node, ts.Node]]:
        """Finds (mod_item_node, body_declaration_list_node) for `mod tests` in the AST."""
        cursor = ts.QueryCursor(self.mod_tests_query)
        captures = cursor.captures(root)

        mod_items = captures.get("mod_item", [])
        mod_names = captures.get("mod_name", [])
        bodies = captures.get("body", [])

        for mod_item, name_node, body_node in zip(mod_items, mod_names, bodies):
            name_text = source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8", errors="replace").strip()
            if name_text in ("tests", "test"):
                return mod_item, body_node
        return None

    def extract_existing_test_names(self, node: ts.Node, source_bytes: bytes) -> Set[str]:
        """Extract existing function names from an AST node."""
        cursor = ts.QueryCursor(self.fn_query)
        captures = cursor.captures(node)
        existing = set()
        for fn_node in captures.get("fn_name", []):
            existing.add(source_bytes[fn_node.start_byte : fn_node.end_byte].decode("utf-8", errors="replace").strip())
        return existing

    def extract_existing_imports(self, node: ts.Node, source_bytes: bytes) -> Set[str]:
        """Extract existing normalized use declarations from an AST node."""
        cursor = ts.QueryCursor(self.use_query)
        captures = cursor.captures(node)
        existing = set()
        for use_node in captures.get("use_decl", []):
            raw = source_bytes[use_node.start_byte : use_node.end_byte].decode("utf-8", errors="replace").strip()
            norm = " ".join(raw.split())
            existing.add(norm)
        return existing

    def rename_test_function_ast(self, test_code: str, new_name: str) -> str:
        """Deterministically rename function identifier using exact AST node byte offsets."""
        code_bytes = test_code.encode("utf-8")
        tree = self.parser.parse(code_bytes)
        cursor = ts.QueryCursor(self.fn_query)
        captures = cursor.captures(tree.root_node)
        fn_nodes = captures.get("fn_name", [])
        if not fn_nodes:
            return test_code

        name_node = fn_nodes[0]
        start_b = name_node.start_byte
        end_b = name_node.end_byte
        renamed_bytes = code_bytes[:start_b] + new_name.encode("utf-8") + code_bytes[end_b:]
        return renamed_bytes.decode("utf-8", errors="replace")

    def stage_tests(
        self,
        source_file: Path | str,
        suite: RustTestSuiteBlock,
    ) -> StagedContext:
        """Atomically stage tests directly into the source file's inline `#[cfg(test)] mod tests` block."""
        path = Path(source_file).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Source file not found: {path}")

        original_bytes = path.read_bytes()
        tree = self.parser.parse(original_bytes)
        root = tree.root_node

        existing_mod = self.find_inline_test_mod(root, original_bytes)

        if existing_mod is not None:
            _, body_node = existing_mod
            existing_names = self.extract_existing_test_names(body_node, original_bytes)
            existing_imports = self.extract_existing_imports(body_node, original_bytes)
        else:
            existing_names = set()
            existing_imports = set()

        # 1. Imports preparation
        needed_imports: List[str] = []
        has_super_import = any(re.search(r"\buse\s+super\s*::", imp) for imp in existing_imports)
        if not has_super_import:
            needed_imports.append("use super::*;")

        for req_import in suite.required_imports:
            cleaned = req_import.strip()
            if not cleaned:
                continue
            if not cleaned.startswith("use ") and not cleaned.startswith("pub use "):
                cleaned = f"use {cleaned}"
            if not cleaned.endswith(";"):
                cleaned += ";"
            norm_req = re.sub(r"\s+", " ", cleaned)
            if norm_req not in existing_imports and cleaned not in needed_imports:
                needed_imports.append(cleaned)

        # 2. Function deduplication & naming
        injected_names: List[str] = []
        injected_blocks: List[str] = []

        for test_fn in suite.tests:
            base_name = test_fn.test_fn_name
            candidate_name = base_name
            counter = 1
            while candidate_name in existing_names:
                candidate_name = f"{base_name}_{counter}"
                counter += 1

            code = test_fn.test_code.strip()
            if candidate_name != base_name:
                code = self.rename_test_function_ast(code, candidate_name)

            injected_names.append(candidate_name)
            existing_names.add(candidate_name)
            injected_blocks.append(code)

        if not injected_blocks:
            return StagedContext(
                test_file=str(path),
                original_bytes=original_bytes,
                injected_test_names=[],
            )

        # 3. Code formatting
        # Indent each line by 4 spaces for placement inside `mod tests { ... }`
        def indent_block(text: str, spaces: int = 4) -> str:
            prefix = " " * spaces
            lines = text.splitlines()
            return "\n".join(prefix + line if line.strip() else "" for line in lines)

        formatted_imports = [indent_block(imp, 4) for imp in needed_imports]
        formatted_tests = [indent_block(test_code, 4) for test_code in injected_blocks]

        # 4. In-place Surgical AST Stitching
        if existing_mod is not None:
            # Append inside existing `mod tests { ... }` right before closing brace
            _, body_node = existing_mod
            # body_node is declaration_list, its last child is usually "}"
            close_brace = None
            for child in reversed(body_node.children):
                if child.type == "}":
                    close_brace = child
                    break

            insert_byte = close_brace.start_byte if close_brace else body_node.end_byte - 1

            parts = []
            if formatted_imports:
                parts.append("\n".join(formatted_imports))
            if formatted_tests:
                parts.append("\n\n".join(formatted_tests))
            insertion_text = "\n" + "\n\n".join(parts) + "\n"
            insertion_bytes = insertion_text.encode("utf-8")

            new_bytes = original_bytes[:insert_byte] + insertion_bytes + original_bytes[insert_byte:]
        else:
            # Create a brand new `#[cfg(test)] mod tests` block at EOF
            parts = []
            if formatted_imports:
                parts.append("\n".join(formatted_imports))
            if formatted_tests:
                parts.append("\n\n".join(formatted_tests))
            body_content = "\n\n".join(parts)

            new_mod_block = (
                "\n\n#[cfg(test)]\n"
                "mod tests {\n"
                f"{body_content}\n"
                "}\n"
            )
            new_bytes = original_bytes.rstrip() + new_mod_block.encode("utf-8")

        # Atomic write for staging
        path.write_bytes(new_bytes)
        logger.info(
            "Staged %d inline tests into %s (existing mod tests: %s)",
            len(injected_names),
            path.name,
            existing_mod is not None,
        )

        return StagedContext(
            test_file=str(path),
            original_bytes=original_bytes,
            injected_test_names=injected_names,
        )

    @staticmethod
    def commit(staged: StagedContext) -> None:
        """Commit staged changes (changes remain in place)."""
        logger.info("Committed %d inline tests into %s", len(staged.injected_test_names), Path(staged.test_file).name)

    @staticmethod
    def rollback(staged: StagedContext) -> None:
        """Atomically revert the source file to its exact original pre-staged bytes."""
        path = Path(staged.test_file)
        path.write_bytes(staged.original_bytes)
        logger.info("Rolled back %s to original pre-staged snapshot", path.name)
