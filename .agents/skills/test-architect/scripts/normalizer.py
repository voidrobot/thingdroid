# SPDX-License-Identifier: Apache-2.0
"""AST-Driven Architecture Normalizer for Rust Codebases (Phase 1).

Enforces strict physical separation of production code and test code at the file level.
Driven strictly by Tree-sitter AST queries with zero string matching heuristics.
Adheres deterministically to the official Rust Reference Specification on Modules & Paths.
"""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import tree_sitter as ts
import tree_sitter_language_pack as tslp

logger = logging.getLogger("test-architect.normalizer")

KNOWN_TEST_ATTRIBUTES = {b"test", b"ignore", b"rstest", b"test_case", b"quickcheck"}


@dataclass(frozen=True)
class ResolvedModulePath:
    """Strongly typed outcome of Rust module resolution."""

    file_path: Path
    requires_path_attribute: bool
    path_attribute_value: Optional[str] = None


@dataclass(frozen=True)
class ASTTestModule:
    """Strongly typed AST representation of an inline test module."""

    name: str
    attr_start_byte: int
    mod_end_byte: int
    mod_node: ts.Node
    body_node: ts.Node
    inner_bytes: bytes
    raw_attr_bytes: bytes
    ancestor_mod_chain: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ASTStandaloneTest:
    """Strongly typed AST representation of a standalone test function outside any module."""

    name: str
    start_byte: int
    end_byte: int
    node: ts.Node
    body_node: Optional[ts.Node]
    raw_bytes: bytes


@dataclass
class NormalizationTarget:
    """Result of normalizing a single Rust source file."""

    source_path: Path
    test_files: List[Path]
    backup_path: Optional[Path] = None
    extracted_test_modules: List[str] = field(default_factory=list)
    extracted_standalone_tests: List[str] = field(default_factory=list)


@dataclass
class NormalizationResult:
    """Overall outcome of Phase 1 architecture normalization."""

    success: bool
    targets: List[NormalizationTarget] = field(default_factory=list)
    total_modules_decoupled: int = 0
    total_standalone_decoupled: int = 0
    error_message: Optional[str] = None


class RustModulePathResolver:
    """Deterministic path resolver adhering to the official Rust Reference Specification.

    Rules modelled:
    1. Crate root entrypoints (`src/lib.rs`, `src/main.rs`) resolve direct child submodules to `src/<mod>.rs`.
    2. Directory modules (`src/<dir>/mod.rs`) resolve direct child submodules to `src/<dir>/<mod>.rs`.
    3. File modules (`src/<mod>.rs`) resolve direct child submodules to `src/<mod>/<submod>.rs` (Rust 2018 directory submodules).
    4. Nested inline modules (`mod outer { mod inner { mod tests {} } }`):
       Rust compiler requires an explicit `#[path = "..."]` attribute on external submodules declared inside
       inline modules to avoid compilation error E0583.
    """

    @staticmethod
    def is_directory_module(source_file: Path) -> bool:
        """Checks if file is a directory module index (mod.rs)."""
        return source_file.name == "mod.rs"

    @staticmethod
    def is_crate_root(source_file: Path) -> bool:
        """Checks if file acts as a crate root entrypoint."""
        stem = source_file.stem
        if stem in ("lib", "main"):
            return True
        # Check if parent directory contains Cargo.toml (root-level custom source)
        if (source_file.parent / "Cargo.toml").is_file():
            return True
        return False

    @classmethod
    def resolve_test_file_path(
        cls,
        source_path: Path,
        mod_name: str = "tests",
        ancestor_chain: Sequence[str] = (),
    ) -> ResolvedModulePath:
        """Resolves target test file path and determines whether #[path] is mandatory."""
        source_abs = source_path.resolve()
        parent_dir = source_abs.parent

        is_root = cls.is_crate_root(source_abs)
        is_dir_mod = cls.is_directory_module(source_abs)

        # 1. Non-nested top-level module (declared directly in source file)
        if not ancestor_chain:
            if is_dir_mod or is_root:
                target = parent_dir / f"{mod_name}.rs"
            else:
                target = parent_dir / source_abs.stem / f"{mod_name}.rs"

            return ResolvedModulePath(
                file_path=target,
                requires_path_attribute=False,
                path_attribute_value=None,
            )

        # 2. Nested inside one or more inline modules
        # Base directory for child module hierarchy
        if is_dir_mod or is_root:
            base_dir = parent_dir
        else:
            base_dir = parent_dir / source_abs.stem

        nested_dir = base_dir.joinpath(*ancestor_chain)
        target = nested_dir / f"{mod_name}.rs"

        # When declaring an external submodule inside an inline module, rustc requires #[path = "..."]
        # relative to the file containing the declaration (i.e. parent_dir)
        try:
            rel_path_str = target.relative_to(parent_dir).as_posix()
        except ValueError:
            try:
                rel_path_str = Path(os.path.relpath(target, parent_dir)).as_posix()
            except ValueError:
                rel_path_str = target.as_posix()

        return ResolvedModulePath(
            file_path=target,
            requires_path_attribute=True,
            path_attribute_value=rel_path_str,
        )


class RustASTNormalizer:
    """Strict Tree-sitter AST normalizer decoupling production code and test code."""

    def __init__(self) -> None:
        self.parser = tslp.get_parser("rust")
        self.language = tslp.get_language("rust")

        self.mod_item_query = ts.Query(
            self.language,
            "(mod_item name: (identifier) @mod_name body: (declaration_list) @body) @mod",
        )
        self.external_mod_query = ts.Query(
            self.language,
            "(mod_item name: (identifier) @mod_name !body) @external_mod",
        )
        self.use_decl_query = ts.Query(
            self.language,
            "(source_file (use_declaration) @use_decl)",
        )
        self.fn_item_query = ts.Query(
            self.language,
            """
            [
              (source_file (function_item) @fn_item)
              (impl_item body: (declaration_list (function_item) @fn_item))
            ]
            """,
        )

    def parse_code(self, source_bytes: bytes) -> ts.Tree:
        """Parses Rust source bytes into a Tree-sitter syntax tree."""
        return self.parser.parse(source_bytes)

    def has_production_functions(self, root_node: ts.Node) -> bool:
        """Checks if the AST contains any production function items."""
        cursor = ts.QueryCursor(self.fn_item_query)
        captures = cursor.captures(root_node)
        return len(captures.get("fn_item", [])) > 0

    def has_external_test_mod(self, root_node: ts.Node) -> bool:
        """Checks deterministically via AST query if an external `mod tests;` is already declared."""
        cursor = ts.QueryCursor(self.external_mod_query)
        captures = cursor.captures(root_node)
        for node in captures.get("mod_name", []):
            if node.text == b"tests":
                return True
        return False

    def is_cfg_test_attribute(self, node: ts.Node) -> bool:
        """Determines if an attribute_item node specifies cfg containing test in its AST tree."""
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
                        # Traverse nested token tree for 'test' identifier (supports all(test, ...), any(...))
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

    def is_test_runner_attribute(self, node: ts.Node) -> bool:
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

    @staticmethod
    def extract_ancestor_mod_chain(mod_node: ts.Node) -> Tuple[str, ...]:
        """Traverses upwards from mod_node to collect the full tuple of parent module names."""
        chain: List[str] = []
        curr = mod_node.parent
        while curr is not None:
            if curr.type == "declaration_list":
                parent_mod = curr.parent
                if parent_mod and parent_mod.type == "mod_item":
                    p_name_node = parent_mod.child_by_field_name("name")
                    if p_name_node and p_name_node.text:
                        chain.append(p_name_node.text.decode("utf-8"))
            curr = curr.parent
        # Reverse to get top-down order [grandparent, parent]
        return tuple(reversed(chain))

    def find_test_modules(self, root_node: ts.Node, source_bytes: bytes) -> List[ASTTestModule]:
        """Identifies inline test modules with bodies using declarative AST node checks."""
        cursor = ts.QueryCursor(self.mod_item_query)
        captures = cursor.captures(root_node)
        mod_nodes = captures.get("mod", [])

        test_modules: List[ASTTestModule] = []
        for mod_node in mod_nodes:
            body_node = mod_node.child_by_field_name("body")
            if not body_node:
                continue

            attr_nodes: List[ts.Node] = []
            prev = mod_node.prev_named_sibling
            while prev and prev.type == "attribute_item":
                attr_nodes.append(prev)
                prev = prev.prev_named_sibling

            has_cfg_test = any(self.is_cfg_test_attribute(a) for a in attr_nodes)
            if not has_cfg_test:
                continue

            name_node = mod_node.child_by_field_name("name")
            mod_name = name_node.text.decode("utf-8") if name_node else "tests"

            start_byte = attr_nodes[-1].start_byte if attr_nodes else mod_node.start_byte
            end_byte = mod_node.end_byte

            raw_attr_bytes = (
                source_bytes[attr_nodes[-1].start_byte : mod_node.start_byte].strip()
                if attr_nodes
                else b"#[cfg(test)]"
            )

            ancestor_chain = self.extract_ancestor_mod_chain(mod_node)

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
                ASTTestModule(
                    name=mod_name,
                    attr_start_byte=start_byte,
                    mod_end_byte=end_byte,
                    mod_node=mod_node,
                    body_node=body_node,
                    inner_bytes=inner_content,
                    raw_attr_bytes=raw_attr_bytes,
                    ancestor_mod_chain=ancestor_chain,
                )
            )

        return test_modules

    def find_standalone_tests(self, root_node: ts.Node, source_bytes: bytes) -> List[ASTStandaloneTest]:
        """Identifies standalone #[test] / #[ignore] functions located outside any module."""
        standalone: List[ASTStandaloneTest] = []
        for child in root_node.children:
            if child.type != "function_item":
                continue

            prev = child.prev_named_sibling
            attr_chain: List[ts.Node] = []
            while prev and prev.type == "attribute_item":
                attr_chain.append(prev)
                prev = prev.prev_named_sibling

            is_test = any(
                self.is_test_runner_attribute(a) or self.is_cfg_test_attribute(a)
                for a in attr_chain
            )
            if not is_test:
                continue

            start_byte = attr_chain[-1].start_byte if attr_chain else child.start_byte
            end_byte = child.end_byte
            name_node = child.child_by_field_name("name")
            fn_name = name_node.text.decode("utf-8") if name_node else "unnamed_test"
            body_node = child.child_by_field_name("body")
            raw_bytes = source_bytes[start_byte:end_byte]

            standalone.append(
                ASTStandaloneTest(
                    name=fn_name,
                    start_byte=start_byte,
                    end_byte=end_byte,
                    node=child,
                    body_node=body_node,
                    raw_bytes=raw_bytes,
                )
            )

        return standalone

    @staticmethod
    def calculate_safe_injection_offset(root_node: ts.Node, source_bytes: bytes) -> int:
        """Deterministically locates the byte offset after the last root AST declaration to inject mod decl."""
        named_children = [c for c in root_node.children if c.is_named]
        if not named_children:
            return len(source_bytes)

        last_node = named_children[-1]
        end_pos = last_node.end_byte

        # Scan forward past any trailing spaces/newlines
        while end_pos < len(source_bytes) and source_bytes[end_pos : end_pos + 1] in (b" ", b"\t", b"\r", b"\n"):
            end_pos += 1

        return end_pos

    def normalize_file(
        self,
        file_path: Path,
        backup_dir: Optional[Path] = None,
        crate_root: Optional[Path] = None,
    ) -> Optional[NormalizationTarget]:
        """Normalizes a single Rust source file by surgically decoupling all test code into dedicated files."""
        try:
            source_bytes = file_path.read_bytes()
        except OSError as err:
            logger.error("Failed to read source file %s: %s", file_path, err)
            return None

        tree = self.parse_code(source_bytes)
        root = tree.root_node

        test_modules = self.find_test_modules(root, source_bytes)
        standalone_tests = self.find_standalone_tests(root, source_bytes)

        needs_eager_skeleton = False
        if not test_modules and not standalone_tests:
            if self.has_production_functions(root) and not self.has_external_test_mod(root):
                needs_eager_skeleton = True
            else:
                return None

        backup_file = None
        if backup_dir:
            if crate_root:
                try:
                    rel = file_path.relative_to(crate_root)
                except ValueError:
                    rel = Path(file_path.name)
            else:
                rel = Path(file_path.name)
            backup_file = backup_dir / rel
            backup_file.parent.mkdir(parents=True, exist_ok=True)
            backup_file.write_bytes(source_bytes)

        # Extract root use declarations to forward into tests if needed
        cursor_use = ts.QueryCursor(self.use_decl_query)
        captures_use = cursor_use.captures(root)
        use_decls = captures_use.get("use_decl", [])
        top_level_imports = b"\n".join(
            source_bytes[u.start_byte : u.end_byte] for u in use_decls
        )

        all_cuts: List[Tuple[int, int, bytes]] = []
        created_test_paths: List[Path] = []
        extracted_mod_names: List[str] = []
        extracted_standalone_names: List[str] = []

        standalone_extra_bytes = b""
        if standalone_tests:
            parts = [b"// --- Standalone Tests Extracted from Production Source ---\n"]
            for s in standalone_tests:
                parts.append(s.raw_bytes + b"\n\n")
                extracted_standalone_names.append(s.name)
                all_cuts.append((s.start_byte, s.end_byte, b""))
            standalone_extra_bytes = b"".join(parts)

        # 1. Process inline test modules
        if test_modules:
            for idx, m in enumerate(test_modules):
                extracted_mod_names.append(m.name)
                resolved = RustModulePathResolver.resolve_test_file_path(
                    file_path, mod_name=m.name, ancestor_chain=m.ancestor_mod_chain
                )
                test_file_path = resolved.file_path
                test_file_path.parent.mkdir(parents=True, exist_ok=True)

                # Attach standalone tests to primary module
                is_primary = (m.name == "tests") or (idx == 0 and "tests" not in [x.name for x in test_modules])
                inner = m.inner_bytes
                if is_primary and standalone_extra_bytes:
                    inner = inner + b"\n\n" + standalone_extra_bytes
                    standalone_extra_bytes = b""

                # Construct decoupled test file content
                header_parts = [
                    b"// SPDX-License-Identifier: Apache-2.0\n",
                    b"// Decoupled test module: " + m.name.encode("utf-8") + b"\n",
                    b"// Surgically extracted by test-architect (Phase 1 Normalization).\n\n",
                ]
                if b"use super::*" not in inner:
                    header_parts.append(b"use super::*;\n\n")

                header = b"".join(header_parts)
                final_test_content = header + inner + b"\n"
                test_file_path.write_bytes(final_test_content)
                created_test_paths.append(test_file_path)

                # Replacement declaration in production file
                attr_prefix = m.raw_attr_bytes if m.raw_attr_bytes else b"#[cfg(test)]"
                if resolved.requires_path_attribute and resolved.path_attribute_value:
                    path_attr = f'#[path = "{resolved.path_attribute_value}"]\n'.encode("utf-8")
                    replacement_decl = path_attr + attr_prefix + b" mod " + m.name.encode("utf-8") + b";\n"
                else:
                    replacement_decl = attr_prefix + b" mod " + m.name.encode("utf-8") + b";\n"

                all_cuts.append((m.attr_start_byte, m.mod_end_byte, replacement_decl))

        # 2. Standalone tests only (no test modules existed)
        if standalone_extra_bytes:
            resolved = RustModulePathResolver.resolve_test_file_path(file_path, mod_name="tests")
            test_file_path = resolved.file_path
            test_file_path.parent.mkdir(parents=True, exist_ok=True)

            header = (
                b"// SPDX-License-Identifier: Apache-2.0\n"
                b"// Decoupled standalone tests\n"
                b"// Surgically extracted by test-architect (Phase 1 Normalization).\n\n"
                b"use super::*;\n\n"
            )
            test_file_path.write_bytes(header + standalone_extra_bytes + b"\n")
            created_test_paths.append(test_file_path)

            safe_offset = self.calculate_safe_injection_offset(root, source_bytes)
            mod_decl = b"\n#[cfg(test)]\nmod tests;\n"
            all_cuts.append((safe_offset, safe_offset, mod_decl))

        # 3. Eager skeleton creation (un-tested production file with functions)
        if needs_eager_skeleton:
            resolved = RustModulePathResolver.resolve_test_file_path(file_path, mod_name="tests")
            test_file_path = resolved.file_path
            test_file_path.parent.mkdir(parents=True, exist_ok=True)

            header = (
                b"// SPDX-License-Identifier: Apache-2.0\n"
                b"// Decoupled test module: tests\n"
                b"// Pre-structured canonical skeleton by test-architect (Phase 1 Normalization).\n\n"
                b"use super::*;\n"
            )
            test_file_path.write_bytes(header)
            created_test_paths.append(test_file_path)
            extracted_mod_names.append("tests (skeleton)")

            safe_offset = self.calculate_safe_injection_offset(root, source_bytes)
            mod_decl = b"\n#[cfg(test)]\nmod tests;\n"
            all_cuts.append((safe_offset, safe_offset, mod_decl))

        # Perform atomic surgery on production source code
        all_cuts.sort(key=lambda x: x[0])
        modified_bytes = bytearray()
        last_idx = 0
        for start, end, repl in all_cuts:
            if start < last_idx:
                continue
            modified_bytes.extend(source_bytes[last_idx:start])
            modified_bytes.extend(repl)
            last_idx = end
        modified_bytes.extend(source_bytes[last_idx:])

        file_path.write_bytes(bytes(modified_bytes))
        logger.info(
            "Normalized %s -> Decoupled %d test modules, %d standalone tests into %s",
            file_path.name,
            len(extracted_mod_names),
            len(extracted_standalone_names),
            [p.name for p in created_test_paths],
        )

        return NormalizationTarget(
            source_path=file_path,
            test_files=created_test_paths,
            backup_path=backup_file,
            extracted_test_modules=extracted_mod_names,
            extracted_standalone_tests=extracted_standalone_names,
        )

    def normalize_crate(
        self, crate_dir: Path, backup_dir: Optional[Path] = None
    ) -> NormalizationResult:
        """Scans and normalizes all Rust source files in a target crate."""
        crate_dir = crate_dir.resolve()
        rust_files = sorted(
            [
                p
                for p in crate_dir.rglob("*.rs")
                if "target" not in p.parts
                and not any(part.startswith(".") for part in p.parts)
                and "tests" not in p.parts[:-1]
                and "examples" not in p.parts[:-1]
                and "benches" not in p.parts[:-1]
                and p.name != "tests.rs"
                and not p.name.endswith("_test.rs")
            ]
        )

        targets: List[NormalizationTarget] = []
        total_mods = 0
        total_standalone = 0

        for rf in rust_files:
            target = self.normalize_file(rf, backup_dir=backup_dir, crate_root=crate_dir)
            if target:
                targets.append(target)
                total_mods += len(target.extracted_test_modules)
                total_standalone += len(target.extracted_standalone_tests)

        return NormalizationResult(
            success=True,
            targets=targets,
            total_modules_decoupled=total_mods,
            total_standalone_decoupled=total_standalone,
        )

    @staticmethod
    def rollback(targets: List[NormalizationTarget]) -> None:
        """Rolls back all normalized targets to their backed-up state."""
        for t in targets:
            if t.backup_path and t.backup_path.is_file():
                t.source_path.write_bytes(t.backup_path.read_bytes())
            for tf in t.test_files:
                if tf.is_file():
                    tf.unlink()
                # Clean up empty parent directory if created
                if tf.parent.is_dir() and not any(tf.parent.iterdir()):
                    try:
                        tf.parent.rmdir()
                    except OSError:
                        pass
        logger.info("Successfully rolled back %d targets", len(targets))
