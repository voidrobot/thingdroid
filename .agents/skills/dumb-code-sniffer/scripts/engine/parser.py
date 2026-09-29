# SPDX-License-Identifier: Apache-2.0
"""Tree-sitter parser and query compilation manager supporting tree-sitter 0.26+."""

from typing import Dict, List, Optional, Tuple, Union
import tree_sitter
from tree_sitter import Language, Parser, Query, QueryCursor
import tree_sitter_language_pack as tslp

from .registry import SupportedLanguage


def _canonicalize_lang(lang: Union[SupportedLanguage, str]) -> SupportedLanguage | str:
    """Canonicalize language into SupportedLanguage enum if possible, or lowercase string."""
    if isinstance(lang, SupportedLanguage):
        return lang
    try:
        return SupportedLanguage(str(lang).lower())
    except ValueError:
        return str(lang).lower()


class TreeSitterParserPool:
    """Manages cached Tree-sitter Language, Parser, and compiled Query instances."""

    def __init__(self) -> None:
        self._languages: Dict[SupportedLanguage | str, Language] = {}
        self._parsers: Dict[SupportedLanguage | str, Parser] = {}
        self._compiled_queries: Dict[Tuple[SupportedLanguage | str, str], Query] = {}

    def get_language(self, lang_name: Union[SupportedLanguage, str]) -> Language:
        canon_lang = _canonicalize_lang(lang_name)
        if canon_lang not in self._languages:
            raw_name = canon_lang.value if isinstance(canon_lang, SupportedLanguage) else canon_lang
            try:
                self._languages[canon_lang] = tslp.get_language(raw_name)
            except Exception as e:
                raise ValueError(f"Tree-sitter language pack does not support language: '{raw_name}'") from e
        return self._languages[canon_lang]

    def get_parser(self, lang_name: Union[SupportedLanguage, str]) -> Parser:
        canon_lang = _canonicalize_lang(lang_name)
        if canon_lang not in self._parsers:
            raw_name = canon_lang.value if isinstance(canon_lang, SupportedLanguage) else canon_lang
            try:
                self._parsers[canon_lang] = tslp.get_parser(raw_name)
            except Exception as e:
                raise ValueError(f"Tree-sitter language pack cannot instantiate parser for: '{raw_name}'") from e
        return self._parsers[canon_lang]

    def get_query(self, lang_name: Union[SupportedLanguage, str], query_text: str) -> Query:
        canon_lang = _canonicalize_lang(lang_name)
        norm_key = (canon_lang, query_text)
        if norm_key not in self._compiled_queries:
            lang = self.get_language(canon_lang)
            self._compiled_queries[norm_key] = Query(lang, query_text)
        return self._compiled_queries[norm_key]

    def parse_source(self, source_bytes: bytes, lang_name: Union[SupportedLanguage, str]) -> tree_sitter.Tree:
        if not source_bytes:
            source_bytes = b""
        parser = self.get_parser(lang_name)
        return parser.parse(source_bytes)

    def execute_query(
        self,
        lang_name: Union[SupportedLanguage, str],
        query_text: str,
        root_node: tree_sitter.Node,
    ) -> Dict[str, List[tree_sitter.Node]]:
        """Run S-expression query via tree-sitter 0.26+ QueryCursor and return dict of captured nodes."""
        query = self.get_query(lang_name, query_text)
        cursor = QueryCursor(query)
        return cursor.captures(root_node)


# Global singleton instance
PARSER_POOL = TreeSitterParserPool()
