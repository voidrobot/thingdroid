# SPDX-License-Identifier: Apache-2.0
"""Deterministic AST-based interface stub extractor preserving type contracts without implementation bodies."""

import logging
from typing import Optional, Set
import tree_sitter

from .parser import TreeSitterParserPool
from .registry import SupportedLanguage

logger = logging.getLogger(__name__)


class ASTStubExtractor:
    """Extracts compact type-safe interface stubs from source code definition byte spans."""

    def __init__(self, parser_pool: Optional[TreeSitterParserPool] = None) -> None:
        self.pool = parser_pool or TreeSitterParserPool()

    def extract_stub(
        self,
        code_bytes: bytes,
        lang: SupportedLanguage | str,
    ) -> str:
        """Transform raw symbol definition bytes into a minimal signature stub.

        Invariants:
        - Never drops symbol declarations, parameter types, or return types.
        - Replaces internal statement blocks with language-idiomatic elision ('...' or ';').
        - Returns original decoded string if language is unsupported or parse fails.
        """
        if not code_bytes or not code_bytes.strip():
            return ""

        canon_lang = SupportedLanguage.from_str(lang) if not isinstance(lang, SupportedLanguage) else lang
        if canon_lang == SupportedLanguage.PYTHON:
            return self._extract_python_stub(code_bytes)
        elif canon_lang == SupportedLanguage.RUST:
            return self._extract_rust_stub(code_bytes)
        elif canon_lang in (SupportedLanguage.C, SupportedLanguage.CPP, SupportedLanguage.TYPESCRIPT):
            return self._extract_c_style_stub(code_bytes, canon_lang)

        return code_bytes.decode("utf-8", errors="replace").strip()

    def extract_contained_symbol_names(
        self,
        code_bytes: bytes,
        lang: SupportedLanguage | str,
    ) -> Set[str]:
        """Extract names of inner members (methods, attributes) declared inside a container symbol."""
        if not code_bytes or not code_bytes.strip():
            return set()

        canon_lang = SupportedLanguage.from_str(lang) if not isinstance(lang, SupportedLanguage) else lang
        members: Set[str] = set()

        try:
            tree = self.pool.parse_source(code_bytes, canon_lang.value if canon_lang else "python")
        except Exception as e:
            logger.debug("Failed to parse code bytes for contained members: %s", e)
            return set()

        if canon_lang == SupportedLanguage.PYTHON:
            for node in tree.root_node.children:
                target = node
                if target.type == "decorated_definition":
                    for c in target.children:
                        if c.type in ("class_definition", "function_definition"):
                            target = c
                            break
                if target.type == "class_definition":
                    body = target.child_by_field_name("body")
                    if body:
                        for c in body.children:
                            inner = c
                            if inner.type == "decorated_definition":
                                for dc in inner.children:
                                    if dc.type in ("function_definition", "class_definition"):
                                        inner = dc
                                        break
                            if inner.type == "function_definition":
                                name_node = inner.child_by_field_name("name")
                                if name_node and name_node.text:
                                    members.add(name_node.text.decode("utf-8", errors="replace").strip())
        elif canon_lang == SupportedLanguage.RUST:
            for node in tree.root_node.children:
                if node.type == "impl_item":
                    body = node.child_by_field_name("body")
                    if body:
                        for c in body.children:
                            if c.type == "function_item":
                                name_node = c.child_by_field_name("name")
                                if name_node and name_node.text:
                                    members.add(name_node.text.decode("utf-8", errors="replace").strip())

        del tree
        return members

    def _extract_python_stub(self, code_bytes: bytes) -> str:
        """Generate Python .pyi-style stubs for classes and functions."""
        try:
            tree = self.pool.parse_source(code_bytes, "python")
        except Exception as e:
            logger.debug("Python AST parse failed, falling back to raw code: %s", e)
            return code_bytes.decode("utf-8", errors="replace").strip()

        lines: list[str] = []

        def process_node(node: tree_sitter.Node, indent: str = "") -> None:
            if node.type == "decorated_definition":
                for c in node.children:
                    if c.type == "decorator":
                        lines.append(f"{indent}{c.text.decode('utf-8', errors='replace').strip()}")
                    elif c.type in ("class_definition", "function_definition"):
                        process_node(c, indent)
            elif node.type == "class_definition":
                name = node.child_by_field_name("name")
                superclasses = node.child_by_field_name("superclasses")
                name_str = name.text.decode("utf-8", errors="replace").strip() if name else "Unknown"
                if superclasses:
                    sup_text = superclasses.text.decode("utf-8", errors="replace").strip()
                    sup_str = sup_text if sup_text.startswith("(") else f"({sup_text})"
                else:
                    sup_str = ""
                lines.append(f"{indent}class {name_str}{sup_str}:")
                body = node.child_by_field_name("body")
                inner_indent = indent + "    "
                has_items = False
                if body:
                    for c in body.children:
                        if c.type in ("string", "expression_statement"):
                            s = c.text.decode("utf-8", errors="replace").strip()
                            if s.startswith(('"""', "'''")):
                                quote_char = "'''" if s.startswith("'''") else '"""'
                                first_line = s.splitlines()[0]
                                if not first_line.endswith(quote_char):
                                    first_line += quote_char
                                lines.append(f"{inner_indent}{first_line}")
                                has_items = True
                        elif c.type == "assignment":
                            lines.append(f"{inner_indent}{c.text.decode('utf-8', errors='replace').strip()}")
                            has_items = True
                        elif c.type in ("function_definition", "decorated_definition"):
                            process_node(c, inner_indent)
                            has_items = True
                if not has_items:
                    lines.append(f"{inner_indent}...")
            elif node.type == "function_definition":
                is_async = any(c.type == "async" for c in node.children)
                prefix = "async def " if is_async else "def "
                name = node.child_by_field_name("name")
                name_str = name.text.decode("utf-8", errors="replace").strip() if name else "unknown"
                params = node.child_by_field_name("parameters")
                params_str = params.text.decode("utf-8", errors="replace").strip() if params else "()"
                ret = node.child_by_field_name("return_type")
                ret_str = f" -> {ret.text.decode('utf-8', errors='replace').strip()}" if ret else ""
                lines.append(f"{indent}{prefix}{name_str}{params_str}{ret_str}: ...")
            else:
                for c in node.children:
                    if c.type in ("class_definition", "function_definition", "decorated_definition"):
                        process_node(c, indent)

        for child in tree.root_node.children:
            process_node(child)

        del tree
        return "\n".join(lines).strip() if lines else code_bytes.decode("utf-8", errors="replace").strip()

    def _extract_rust_stub(self, code_bytes: bytes) -> str:
        """Generate Rust trait/signature stubs replacing block bodies with semicolons."""
        try:
            tree = self.pool.parse_source(code_bytes, "rust")
        except Exception as e:
            logger.debug("Rust AST parse failed, falling back to raw code: %s", e)
            return code_bytes.decode("utf-8", errors="replace").strip()

        lines: list[str] = []

        def process_node(node: tree_sitter.Node, indent: str = "") -> None:
            if node.type == "function_item":
                body = node.child_by_field_name("body")
                if body:
                    sig_bytes = code_bytes[node.start_byte : body.start_byte].strip()
                    lines.append(f"{indent}{sig_bytes.decode('utf-8', errors='replace')};")
                else:
                    lines.append(f"{indent}{node.text.decode('utf-8', errors='replace').strip()}")
            elif node.type == "impl_item":
                body = node.child_by_field_name("body")
                if body:
                    header_bytes = code_bytes[node.start_byte : body.start_byte].strip()
                    lines.append(f"{indent}{header_bytes.decode('utf-8', errors='replace')} {{")
                    inner_indent = indent + "    "
                    for c in body.children:
                        if c.type == "function_item":
                            process_node(c, inner_indent)
                        elif c.type in ("type_item", "const_item"):
                            lines.append(f"{inner_indent}{c.text.decode('utf-8', errors='replace').strip()}")
                    lines.append(f"{indent}}}")
                else:
                    lines.append(f"{indent}{node.text.decode('utf-8', errors='replace').strip()}")
            else:
                # struct_item, enum_item, trait_item, type_item, const_item are already pure declarations
                lines.append(f"{indent}{node.text.decode('utf-8', errors='replace').strip()}")

        for child in tree.root_node.children:
            process_node(child)

        del tree
        return "\n".join(lines).strip() if lines else code_bytes.decode("utf-8", errors="replace").strip()

    def _extract_c_style_stub(self, code_bytes: bytes, lang: SupportedLanguage) -> str:
        """Generate C/C++/TS stubs replacing function bodies with semicolons."""
        try:
            raw_lang = lang.value
            tree = self.pool.parse_source(code_bytes, raw_lang)
        except Exception:
            return code_bytes.decode("utf-8", errors="replace").strip()

        lines: list[str] = []
        for child in tree.root_node.children:
            body = child.child_by_field_name("body")
            if body and body.type in ("compound_statement", "statement_block", "block"):
                sig_bytes = code_bytes[child.start_byte : body.start_byte].strip()
                lines.append(f"{sig_bytes.decode('utf-8', errors='replace')};")
            else:
                lines.append(child.text.decode("utf-8", errors="replace").strip())

        del tree
        return "\n".join(lines).strip() if lines else code_bytes.decode("utf-8", errors="replace").strip()
