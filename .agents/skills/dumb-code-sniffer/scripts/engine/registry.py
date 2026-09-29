# SPDX-License-Identifier: Apache-2.0
"""Declarative S-expression query registry across multiple programming languages."""

from dataclasses import dataclass, field
from enum import Enum, StrEnum
from pathlib import Path
from typing import Dict, List, Optional


class SupportedLanguage(StrEnum):
    """Officially supported language grammar identifiers."""

    RUST = "rust"
    PYTHON = "python"
    TYPESCRIPT = "typescript"
    C = "c"
    CPP = "cpp"

    @classmethod
    def from_str(cls, val: object) -> Optional["SupportedLanguage"]:
        if isinstance(val, cls):
            return val
        if isinstance(val, str):
            try:
                return cls(val.lower())
            except ValueError:
                return None
        return None


@dataclass(frozen=True)
class LanguageConfig:
    name: str
    tree_sitter_lang: str
    extensions: tuple[str, ...]
    definitions_query: str
    calls_query: str
    imports_query: str
    types_query: str


PRIMITIVE_DENYLIST: Dict[SupportedLanguage, frozenset[str]] = {
    SupportedLanguage.RUST: frozenset({
        "i8", "i16", "i32", "i64", "i128", "isize",
        "u8", "u16", "u32", "u64", "u128", "usize",
        "f32", "f64", "bool", "char", "str", "String",
        "Option", "Result", "Vec", "Box", "Rc", "Arc",
        "Ok", "Err", "Some", "None", "Self", "self",
    }),
    SupportedLanguage.PYTHON: frozenset({
        "int", "float", "str", "bool", "bytes", "list", "dict", "set",
        "tuple", "Optional", "Union", "Any", "List", "Dict", "Set",
        "Tuple", "None", "self", "cls", "True", "False",
    }),
    SupportedLanguage.TYPESCRIPT: frozenset({
        "string", "number", "boolean", "any", "void", "null", "undefined",
        "never", "unknown", "object", "Array", "Promise", "Record",
    }),
    SupportedLanguage.C: frozenset({
        "int", "char", "float", "double", "void", "short", "long",
        "unsigned", "signed", "size_t", "bool", "uint8_t", "uint16_t",
        "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t",
    }),
    SupportedLanguage.CPP: frozenset({
        "int", "char", "float", "double", "void", "bool", "size_t",
        "string", "vector", "map", "set", "shared_ptr", "unique_ptr",
        "auto", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    }),
}


# Declarative S-expression queries for Tree-sitter
# Rules: No regex, no string splitting; purely AST node captures.
LANGUAGE_REGISTRY: Dict[SupportedLanguage, LanguageConfig] = {
    SupportedLanguage.RUST: LanguageConfig(
        name="rust",
        tree_sitter_lang="rust",
        extensions=(".rs",),
        definitions_query="""
            (function_item
              name: (identifier) @name
              body: (block) @body) @def

            (impl_item
              body: (declaration_list) @body) @def

            (struct_item
              name: (type_identifier) @name) @def

            (enum_item
              name: (type_identifier) @name) @def

            (trait_item
              name: (type_identifier) @name) @def

            (const_item
              name: (identifier) @name) @def

            (type_item
              name: (type_identifier) @name) @def
        """,
        calls_query="""
            (call_expression
              function: [
                (identifier) @call_name
                (field_expression field: (field_identifier) @call_name)
                (scoped_identifier name: (identifier) @call_name)
              ]) @call_site
        """,
        imports_query="""
            (use_declaration
              argument: [
                (scoped_identifier name: (identifier) @import_name)
                (identifier) @import_name
                (use_list (identifier) @import_name)
              ]) @import_stmt
        """,
        types_query="""
            (type_identifier) @type_name
        """,
    ),
    SupportedLanguage.PYTHON: LanguageConfig(
        name="python",
        tree_sitter_lang="python",
        extensions=(".py",),
        definitions_query="""
            (function_definition
              name: (identifier) @name
              parameters: (parameters) @params
              body: (block) @body) @def

            (class_definition
              name: (identifier) @name
              body: (block) @body) @def
        """,
        calls_query="""
            (call
              function: [
                (identifier) @call_name
                (attribute attribute: (identifier) @call_name)
              ]) @call_site
        """,
        imports_query="""
            (import_from_statement
              module_name: (dotted_name)?
              name: (dotted_name (identifier) @import_name)) @import_stmt

            (import_from_statement
              name: (aliased_import (identifier) @import_name)) @import_stmt

            (import_statement
              name: (dotted_name (identifier) @import_name)) @import_stmt
        """,
        types_query="""
            (type (identifier) @type_name)
            (class_definition superclasses: (argument_list (identifier) @type_name))
        """,
    ),
    SupportedLanguage.TYPESCRIPT: LanguageConfig(
        name="typescript",
        tree_sitter_lang="typescript",
        extensions=(".ts", ".tsx"),
        definitions_query="""
            (function_declaration
              name: (identifier) @name
              body: (statement_block) @body) @def

            (method_definition
              name: (property_identifier) @name
              body: (statement_block) @body) @def

            (class_declaration
              name: (type_identifier) @name
              body: (class_body) @body) @def

            (interface_declaration
              name: (type_identifier) @name) @def
        """,
        calls_query="""
            (call_expression
              function: [
                (identifier) @call_name
                (member_expression property: (property_identifier) @call_name)
              ]) @call_site
        """,
        imports_query="""
            (import_specifier name: (identifier) @import_name) @import_stmt
        """,
        types_query="""
            (type_identifier) @type_name
        """,
    ),
    SupportedLanguage.C: LanguageConfig(
        name="c",
        tree_sitter_lang="c",
        extensions=(".c", ".h"),
        definitions_query="""
            (function_definition
              declarator: (function_declarator declarator: (identifier) @name)
              body: (compound_statement) @body) @def

            (struct_specifier
              name: (type_identifier) @name) @def
        """,
        calls_query="""
            (call_expression
              function: (identifier) @call_name) @call_site
        """,
        imports_query="""
            (preproc_include path: (_) @import_name) @import_stmt
        """,
        types_query="""
            (type_identifier) @type_name
        """,
    ),
    SupportedLanguage.CPP: LanguageConfig(
        name="cpp",
        tree_sitter_lang="cpp",
        extensions=(".cpp", ".hpp", ".cc", ".hh"),
        definitions_query="""
            (function_definition
              declarator: (function_declarator declarator: (identifier) @name)
              body: (compound_statement) @body) @def

            (class_specifier
              name: (type_identifier) @name) @def
        """,
        calls_query="""
            (call_expression
              function: [
                (identifier) @call_name
                (field_expression field: (field_identifier) @call_name)
              ]) @call_site
        """,
        imports_query="""
            (preproc_include path: (_) @import_name) @import_stmt
        """,
        types_query="""
            (type_identifier) @type_name
        """,
    ),
}

_EXT_TO_LANG: Dict[str, LanguageConfig] = {
    ext.lower(): cfg
    for cfg in LANGUAGE_REGISTRY.values()
    for ext in cfg.extensions
}


def get_language_config(lang: SupportedLanguage | str) -> Optional[LanguageConfig]:
    """Retrieve LanguageConfig by SupportedLanguage enum or string name."""
    lang_enum = SupportedLanguage.from_str(lang)
    return LANGUAGE_REGISTRY.get(lang_enum) if lang_enum else None


def detect_language_by_path(path: Path | str) -> Optional[LanguageConfig]:
    """Detect LanguageConfig using file extension."""
    suffix = Path(path).suffix.lower()
    return _EXT_TO_LANG.get(suffix)
