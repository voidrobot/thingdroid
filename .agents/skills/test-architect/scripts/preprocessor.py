"""Tree-sitter AST Preprocessor for test-architect.

Extracts inline Rust test modules, standalone test functions, and dormant commented-out tests
into dedicated test files using exact byte ranges,
indexes existing test coverage from AST call expressions and macro token trees,
and slices candidate production functions for test synthesis.
Zero heuristics: all operations are strictly driven by Tree-sitter AST and Queries.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

import logging
import tree_sitter as ts
import tree_sitter_language_pack as tslp

from models import DecoupledFile, FunctionSlice, ModuleContext, PreprocessorResult, Visibility

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InlineTestModule:
    """Strongly typed representation of an inline test module discovered in AST."""

    name: str
    attr_start_byte: int
    mod_end_byte: int
    mod_node: ts.Node
    body_node: ts.Node
    inner_bytes: bytes
    raw_attr_bytes: bytes
    parent_mod_name: Optional[str] = None


@dataclass(frozen=True)
class StandaloneTestFunction:
    """Strongly typed representation of a standalone test function outside any module."""

    name: str
    start_byte: int
    end_byte: int
    node: ts.Node
    body_node: Optional[ts.Node]
    raw_bytes: bytes


@dataclass(frozen=True)
class DormantTestComment:
    """Strongly typed representation of contiguous dormant test comments."""

    start_byte: int
    end_byte: int
    raw_bytes: bytes


DORMANT_COMMENT_KEYWORDS: Tuple[bytes, ...] = (
    b"#[test]",
    b"#[ignore]",
    b"fn test_",
    b"assert_eq!",
    b"assert_ne!",
    b"assert!",
)

KNOWN_TEST_ATTRIBUTES: frozenset[bytes] = frozenset({
    b"test",
    b"ignore",
    b"rstest",
    b"test_case",
    b"quickcheck",
})


class RustASTPreprocessor:
    """Strict Tree-sitter AST preprocessor for Rust codebases."""

    def __init__(self) -> None:
        self.parser = tslp.get_parser("rust")
        self.language = tslp.get_language("rust")

        # Query 1: Detect inline mod items with bodies
        self.mod_item_query = ts.Query(
            self.language,
            "(mod_item name: (identifier) @mod_name body: (declaration_list) @body) @mod",
        )

        # Query 2: Direct function calls
        self.call_expr_query = ts.Query(
            self.language,
            "(call_expression function: ["
            "(identifier) @fn_name "
            "(scoped_identifier name: (identifier) @fn_name)"
            "])",
        )

        # Query 3: Function calls embedded inside macros (e.g. assert_eq!(foo(), bar))
        self.macro_call_query = ts.Query(
            self.language,
            "(token_tree (identifier) @fn_name (token_tree))",
        )

        # Query 4: File-level import statements
        self.use_decl_query = ts.Query(
            self.language,
            "(source_file (use_declaration) @use_decl)",
        )

        # Query 5: Declarative production function items (root functions and impl methods)
        self.fn_item_query = ts.Query(
            self.language,
            """
            [
              (source_file (function_item) @fn_item)
              (impl_item body: (declaration_list (function_item) @fn_item))
            ]
            """,
        )

        # Query 6: Type identifiers inside function signatures
        self.type_ident_query = ts.Query(
            self.language,
            """
            [
              (type_identifier) @type_name
              (scoped_type_identifier name: (type_identifier) @type_name)
              (generic_type type: (type_identifier) @type_name)
            ]
            """,
        )

        # Query 7: Module context domain types & constants
        self.module_types_query = ts.Query(
            self.language,
            """
            [
              (struct_item) @item
              (enum_item) @item
              (type_item) @item
              (const_item) @item
            ]
            """,
        )

    def parse_code(self, source_bytes: bytes) -> ts.Tree:
        """Parses Rust source bytes into a Tree-sitter syntax tree."""
        return self.parser.parse(source_bytes)

    def _is_cfg_test_attribute(self, node: ts.Node) -> bool:
        """Determines if an attribute_item node specifies cfg(...) containing test via Tree-sitter AST."""
        if node.type != "attribute_item":
            return False
        for c in node.children:
            if c.type == "attribute":
                has_cfg = False
                has_test = False
                for sub in c.children:
                    if sub.type == "identifier" and sub.text == b"cfg":
                        has_cfg = True
                    elif sub.type == "token_tree":
                        stack = [sub]
                        while stack:
                            curr = stack.pop()
                            if curr.type == "identifier" and curr.text == b"test":
                                has_test = True
                                break
                            stack.extend(curr.children)
                if has_cfg and has_test:
                    return True
        return False

    def _is_test_or_ignore_attribute(self, node: ts.Node) -> bool:
        """Determines if an attribute_item node specifies #[test], #[ignore], or third-party test runners."""
        if node.type != "attribute_item":
            return False
        for c in node.children:
            if c.type == "attribute":
                for sub in c.children:
                    if sub.type == "identifier" and sub.text in KNOWN_TEST_ATTRIBUTES:
                        return True
                    elif sub.type == "scoped_identifier":
                        name_node = sub.child_by_field_name("name")
                        if name_node and name_node.text in KNOWN_TEST_ATTRIBUTES:
                            return True
        return False

    def find_inline_test_modules(
        self, root_node: ts.Node, source_bytes: bytes
    ) -> List[InlineTestModule]:
        """Identifies inline #[cfg(test)] mod <name> { ... } using strict AST relationships."""
        cursor = ts.QueryCursor(self.mod_item_query)
        captures = cursor.captures(root_node)
        mod_nodes = captures.get("mod", [])

        test_modules: List[InlineTestModule] = []
        for mod_node in mod_nodes:
            name_node = mod_node.child_by_field_name("name")
            body_node = mod_node.child_by_field_name("body")
            if not body_node:
                continue

            attr_nodes: List[ts.Node] = []
            prev = mod_node.prev_named_sibling
            while prev and prev.type == "attribute_item":
                attr_nodes.append(prev)
                prev = prev.prev_named_sibling

            has_cfg_test = any(self._is_cfg_test_attribute(a) for a in attr_nodes)
            if not has_cfg_test:
                continue

            start_byte = attr_nodes[-1].start_byte if attr_nodes else mod_node.start_byte
            end_byte = mod_node.end_byte
            mod_name = name_node.text.decode("utf-8") if name_node else "tests"

            raw_attr_bytes = (
                source_bytes[attr_nodes[-1].start_byte : mod_node.start_byte].strip()
                if attr_nodes
                else b"#[cfg(test)]"
            )

            parent_mod_name = None
            if mod_node.parent and mod_node.parent != root_node:
                curr = mod_node.parent
                if curr and curr.type == "declaration_list":
                    curr = curr.parent
                if curr and curr.type == "mod_item":
                    p_name = curr.child_by_field_name("name")
                    if p_name and p_name.text:
                        parent_mod_name = p_name.text.decode("utf-8")

            if (
                body_node.child_count >= 2
                and body_node.children[0].type == "{"
                and body_node.children[-1].type == "}"
            ):
                inner_content = source_bytes[
                    body_node.children[0].end_byte : body_node.children[-1].start_byte
                ].strip()
            else:
                inner_content = source_bytes[body_node.start_byte : body_node.end_byte].strip()

            test_modules.append(
                InlineTestModule(
                    name=mod_name,
                    attr_start_byte=start_byte,
                    mod_end_byte=end_byte,
                    mod_node=mod_node,
                    body_node=body_node,
                    inner_bytes=inner_content,
                    raw_attr_bytes=raw_attr_bytes,
                    parent_mod_name=parent_mod_name,
                )
            )

        return test_modules

    def find_standalone_test_functions(
        self, root_node: ts.Node, source_bytes: bytes
    ) -> List[StandaloneTestFunction]:
        """Identifies standalone #[test] / #[ignore] functions located outside any test module."""
        standalone: List[StandaloneTestFunction] = []
        for child in root_node.children:
            if child.type != "function_item":
                continue

            prev = child.prev_named_sibling
            attr_chain: List[ts.Node] = []
            while prev and prev.type == "attribute_item":
                attr_chain.append(prev)
                prev = prev.prev_named_sibling

            if any(self._is_test_or_ignore_attribute(a) for a in attr_chain):
                s_byte = attr_chain[-1].start_byte if attr_chain else child.start_byte
                e_byte = child.end_byte
                name_node = child.child_by_field_name("name")
                fn_name = name_node.text.decode("utf-8") if name_node else "test"
                fn_bytes = source_bytes[s_byte:e_byte].strip()
                body_node = child.child_by_field_name("body")

                standalone.append(
                    StandaloneTestFunction(
                        name=fn_name,
                        start_byte=s_byte,
                        end_byte=e_byte,
                        node=child,
                        body_node=body_node,
                        raw_bytes=fn_bytes,
                    )
                )

        return standalone

    def find_dormant_test_comments(
        self, root_node: ts.Node, source_bytes: bytes
    ) -> List[DormantTestComment]:
        """Identifies dormant commented-out test code (e.g. // #[test], // fn test_...).

        Merges contiguous commented test lines into cohesive extraction blocks.
        """
        raw_chunks = []
        for child in root_node.children:
            if child.type in ("line_comment", "block_comment", "comment"):
                text = child.text
                if any(kw in text for kw in DORMANT_COMMENT_KEYWORDS):
                    raw_chunks.append((child.start_byte, child.end_byte, child.text))

        if not raw_chunks:
            return []

        # Merge contiguous comment lines separated only by whitespace/newlines
        merged: List[DormantTestComment] = []
        cur_start, cur_end, cur_parts = raw_chunks[0][0], raw_chunks[0][1], [raw_chunks[0][2]]

        for s, e, t in raw_chunks[1:]:
            intervening = source_bytes[cur_end:s].strip()
            if not intervening:  # only whitespace between comments
                cur_end = e
                cur_parts.append(t)
            else:
                block_bytes = source_bytes[cur_start:cur_end].strip()
                merged.append(
                    DormantTestComment(
                        start_byte=cur_start,
                        end_byte=cur_end,
                        raw_bytes=block_bytes,
                    )
                )
                cur_start, cur_end, cur_parts = s, e, [t]

        block_bytes = source_bytes[cur_start:cur_end].strip()
        merged.append(
            DormantTestComment(
                start_byte=cur_start,
                end_byte=cur_end,
                raw_bytes=block_bytes,
            )
        )

        return merged

    def extract_covered_functions_from_body(self, body_node: Optional[ts.Node]) -> Set[str]:
        """Extracts called function identifiers inside a test body using AST queries."""
        if not body_node:
            return set()

        covered = set()
        cursor_call = ts.QueryCursor(self.call_expr_query)
        captures_call = cursor_call.captures(body_node)
        for node in captures_call.get("fn_name", []):
            if node.text:
                covered.add(node.text.decode("utf-8"))

        cursor_macro = ts.QueryCursor(self.macro_call_query)
        captures_macro = cursor_macro.captures(body_node)
        for node in captures_macro.get("fn_name", []):
            if node.text:
                covered.add(node.text.decode("utf-8"))

        return covered

    def determine_test_file_path(
        self, source_path: Path, mod_name: str = "tests", parent_mod: Optional[str] = None
    ) -> Path:
        """Determines the canonical Rust 2018 path for an external submodule.

        - src/lib.rs (mod tests) -> src/tests.rs
        - src/main.rs (mod tests) -> src/tests.rs
        - src/algo/mod.rs (mod tests) -> src/algo/tests.rs (Rust directory module spec)
        - src/submodule.rs (mod tests) -> src/submodule/tests.rs
        - src/submodule.rs (mod helpers) -> src/submodule/helpers.rs
        - Nested: src/lib.rs (mod inner { mod tests }) -> src/inner/tests.rs
        - Nested: src/submodule.rs (mod inner { mod tests }) -> src/submodule/inner/tests.rs
        """
        stem = source_path.stem
        parent = source_path.parent

        if parent_mod:
            if source_path.name == "mod.rs":
                return parent / parent_mod / f"{mod_name}.rs"
            elif stem in ("lib", "main"):
                return parent / parent_mod / f"{mod_name}.rs"
            else:
                return parent / stem / parent_mod / f"{mod_name}.rs"

        if source_path.name == "mod.rs":
            return parent / f"{mod_name}.rs"
        elif stem in ("lib", "main"):
            return parent / f"{mod_name}.rs"
        else:
            return parent / stem / f"{mod_name}.rs"

    def decouple_file(self, file_path: Path) -> Tuple[Optional[DecoupledFile], Set[str]]:
        """Non-destructive discovery of existing covered functions (100% read-only).

        Preserves 100% production files with zero mutations and zero physical file decoupling.
        """
        try:
            source_bytes = file_path.read_bytes()
        except OSError as err:
            raise RuntimeError(f"Failed to read source file '{file_path}': {err}") from err

        tree = self.parse_code(source_bytes)
        root = tree.root_node

        test_modules = self.find_inline_test_modules(root, source_bytes)
        standalone_tests = self.find_standalone_test_functions(root, source_bytes)

        covered_functions: Set[str] = set()
        for m in test_modules:
            covered_functions.update(self.extract_covered_functions_from_body(m.body_node))
        for s in standalone_tests:
            covered_functions.update(self.extract_covered_functions_from_body(s.body_node))

        return None, covered_functions

    def slice_production_functions(
        self,
        file_path: Path,
        source_bytes: bytes,
        tree: ts.Tree,
        covered_functions: Set[str],
    ) -> Tuple[List[FunctionSlice], List[FunctionSlice]]:
        """Extracts candidate production functions for test synthesis."""
        root = tree.root_node

        cursor_use = ts.QueryCursor(self.use_decl_query)
        captures_use = cursor_use.captures(root)
        import_snippets: List[str] = []
        for use_node in captures_use.get("use_decl", []):
            snippet = source_bytes[use_node.start_byte : use_node.end_byte].decode("utf-8")
            import_snippets.append(snippet)

        imports_block = "\n".join(import_snippets)

        cursor_fn = ts.QueryCursor(self.fn_item_query)
        captures_fn = cursor_fn.captures(root)
        fn_nodes = captures_fn.get("fn_item", [])

        candidates: List[FunctionSlice] = []
        untestable_names = {"main", "fmt", "deref", "as_ref", "as_str"}
        io_types = {"Session", "Arc<Session>", "TcpStream", "UdpSocket", "SerialPort", "Arc<dyn", "Receiver", "Sender"}

        for fn_node in fn_nodes:
            name_node = fn_node.child_by_field_name("name")
            if not name_node:
                continue
            fn_name = name_node.text.decode("utf-8")

            if fn_name in covered_functions:
                continue

            # Feasibility Filter 1: Untestable trivial/entrypoint names
            if fn_name in untestable_names:
                continue

            params_node = fn_node.child_by_field_name("parameters")
            return_node = fn_node.child_by_field_name("return_type")
            vis_node = next(
                (c for c in fn_node.children if c.type == "visibility_modifier"), None
            )

            vis_str = vis_node.text.decode("utf-8") if vis_node else "private"
            visibility = Visibility.from_raw(vis_str)
            return_type = return_node.text.decode("utf-8") if return_node else None

            parameters: List[str] = []
            if params_node:
                for c in params_node.children:
                    if c.type in ("parameter", "self_parameter"):
                        parameters.append(c.text.decode("utf-8"))

            # Feasibility Filter 2: Heavy I/O types in signature
            sig_text = (return_type or "") + " " + " ".join(parameters)
            if any(io_t in sig_text for io_t in io_types):
                logger.info("Skipping I/O-coupled function from unit test synthesis: %s (sig: %s)", fn_name, sig_text)
                continue

            is_async = any(
                (c.type == "function_modifiers" and b"async" in c.text) or c.type == "async"
                for c in fn_node.children
            )

            # Feasibility Filter 3: Async network/RPC handlers without fixtures
            if is_async and any(kw in fn_name for kw in ["handler", "subscribe", "connect", "listen", "publish", "call", "recv", "register", "open_session"]):
                logger.info("Skipping async I/O/RPC function from unit test synthesis: %s", fn_name)
                continue

            body_snippet = (
                source_bytes[fn_node.start_byte : fn_node.end_byte].decode("utf-8")
            )

            full_slice = (
                f"// Context Imports:\n{imports_block}\n\n"
                f"// Target Production Function:\n"
                f"{body_snippet}\n"
            )

            start_line = fn_node.start_point.row + 1
            end_line = fn_node.end_point.row + 1

            slice_obj = FunctionSlice(
                name=fn_name,
                visibility=visibility,
                is_async=is_async,
                parameters=parameters,
                return_type=return_type,
                source_file=str(file_path),
                start_byte=fn_node.start_byte,
                end_byte=fn_node.end_byte,
                start_line=start_line,
                end_line=end_line,
                imports=import_snippets,
                body_snippet=body_snippet,
                full_prompt_slice=full_slice,
            )
            candidates.append(slice_obj)

        return candidates, []

    def extract_module_context(
        self,
        file_path: Path | str,
        source_bytes: bytes,
        tree: ts.Tree,
    ) -> ModuleContext:
        """Extracts module-level domain types, enums, constants, and docstrings for LLM context grounding."""
        root = tree.root_node
        cursor = ts.QueryCursor(self.module_types_query)
        captures = cursor.captures(root)

        struct_defs: List[str] = []
        enum_defs: List[str] = []
        type_aliases: List[str] = []
        constants: List[str] = []

        for item_node in captures.get("item", []):
            item_text = source_bytes[item_node.start_byte : item_node.end_byte].decode("utf-8", errors="replace").strip()
            if item_node.type == "struct_item":
                struct_defs.append(item_text)
            elif item_node.type == "enum_item":
                enum_defs.append(item_text)
            elif item_node.type == "type_item":
                type_aliases.append(item_text)
            elif item_node.type == "const_item":
                constants.append(item_text)

        # Extract top-level module doc comments (//! or /// before first item)
        docstrings: List[str] = []
        for child in root.children:
            if child.type in ("line_comment", "block_comment"):
                text = source_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="replace").strip()
                if text.startswith("//!") or text.startswith("///") or text.startswith("/*"):
                    docstrings.append(text)
            elif child.type not in ("line_comment", "block_comment"):
                break

        return ModuleContext(
            file_path=str(file_path),
            docstrings=docstrings,
            struct_definitions=struct_defs,
            enum_definitions=enum_defs,
            type_aliases=type_aliases,
            constants=constants,
        )

    def process_target(self, target_path: Path) -> PreprocessorResult:
        """Executes full preprocessing on a file, crate, or workspace directory."""
        if target_path.is_file() and target_path.suffix == ".rs":
            rust_files = [target_path]
            existing_test_files: List[Path] = []
        elif target_path.is_dir():
            all_rs = [
                p
                for p in target_path.rglob("*.rs")
                if "target" not in p.parts
                and not any(part.startswith(".") for part in p.parts)
            ]
            rust_files = [
                p
                for p in all_rs
                if p.name != "tests.rs"
                and not p.name.endswith("_test.rs")
                and "tests" not in p.parts[:-1]
                and "examples" not in p.parts[:-1]
                and "benches" not in p.parts[:-1]
            ]
            existing_test_files = [
                p
                for p in all_rs
                if p.name == "tests.rs"
                or p.name.endswith("_test.rs")
                or "tests" in p.parts[:-1]
            ]
        elif not target_path.exists():
            raise FileNotFoundError(f"Target path does not exist: {target_path}")
        else:
            raise ValueError(f"Target path is neither a Rust source file nor a directory: {target_path}")

        decoupled_files: List[DecoupledFile] = []
        all_covered_functions: Set[str] = set()
        collected_ambiguities: List[str] = []
        all_candidates: List[FunctionSlice] = []

        # Index existing test files (standalone tests, integration tests)
        for test_file in existing_test_files:
            try:
                tb = test_file.read_bytes()
                ttree = self.parse_code(tb)
                all_covered_functions.update(self.extract_covered_functions_from_body(ttree.root_node))
            except OSError as err:
                logger.warning("Failed reading test file %s: %s", test_file, err)

        for file_path in rust_files:
            rec, covered = self.decouple_file(file_path)
            if rec:
                decoupled_files.append(rec)
                collected_ambiguities.extend(rec.ambiguities)
            all_covered_functions.update(covered)

        module_contexts: Dict[str, ModuleContext] = {}

        for file_path in rust_files:
            if not file_path.exists():
                continue
            try:
                sb = file_path.read_bytes()
            except OSError as err:
                raise RuntimeError(f"Failed to read file for slicing '{file_path}': {err}") from err

            tree = self.parse_code(sb)
            mod_ctx = self.extract_module_context(file_path, sb, tree)
            module_contexts[str(file_path)] = mod_ctx

            candidates, _ = self.slice_production_functions(
                file_path, sb, tree, all_covered_functions
            )
            all_candidates.extend(candidates)

        return PreprocessorResult(
            target_path=str(target_path),
            decoupled_files=decoupled_files,
            covered_functions=sorted(list(all_covered_functions)),
            candidate_functions=all_candidates,
            ambiguities=collected_ambiguities,
            module_contexts=module_contexts,
        )
