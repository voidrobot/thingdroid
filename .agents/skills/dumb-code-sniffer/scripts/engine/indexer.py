# SPDX-License-Identifier: Apache-2.0
"""In-memory symbol registry, byte caching, and cross-file dependency resolver."""

from collections import defaultdict
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set

from ..models.contracts import CodeSpan, FileOutlineElement, ResolvedDependency, SymbolKind, SymbolResult
from .parser import PARSER_POOL, TreeSitterParserPool
from .registry import SupportedLanguage, detect_language_by_path, get_language_config, PRIMITIVE_DENYLIST
from .stubber import ASTStubExtractor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SymbolLocation:
    name: str
    kind: SymbolKind
    file_path: str
    start_line: int
    end_line: int
    start_byte: int = 0
    end_byte: int = 0
    def_start_byte: int = 0
    def_end_byte: int = 0

    def __post_init__(self) -> None:
        if self.start_line > self.end_line:
            raise ValueError(f"Invalid SymbolLocation lines: {self.start_line} > {self.end_line}")
        if self.start_byte > self.end_byte:
            raise ValueError(f"Invalid SymbolLocation name bytes: {self.start_byte} > {self.end_byte}")
        if self.def_start_byte > self.def_end_byte:
            raise ValueError(f"Invalid SymbolLocation def bytes: {self.def_start_byte} > {self.def_end_byte}")

    @property
    def span(self) -> CodeSpan:
        return CodeSpan(file_path=self.file_path, start_line=self.start_line, end_line=self.end_line)


def _decode_span(raw_bytes: bytes, start_byte: int, end_byte: int) -> str:
    """Safely slice and decode a byte range with bounds checking."""
    if not raw_bytes or start_byte < 0 or end_byte > len(raw_bytes) or start_byte >= end_byte:
        logger.debug("Invalid byte span requested: [%d..%d] (total %d bytes)", start_byte, end_byte, len(raw_bytes))
        return ""
    return raw_bytes[start_byte:end_byte].decode("utf-8", errors="replace")


def _extract_leaf_identifier(call_text: str) -> str:
    """Safely extract the terminal identifier from a scoped path without brittle cascade splitting."""
    trimmed = call_text.strip()
    if "::" in trimmed:
        trimmed = trimmed.rsplit("::", 1)[-1]
    if "." in trimmed:
        trimmed = trimmed.rsplit(".", 1)[-1]
    return trimmed.strip()


class TreeSitterEngine:
    """In-memory symbol registry, file byte cache, and cross-file dependency resolver."""

    def __init__(self, parser_pool: Optional[TreeSitterParserPool] = None) -> None:
        self.pool: TreeSitterParserPool = parser_pool or PARSER_POOL
        self.stubber: ASTStubExtractor = ASTStubExtractor(self.pool)
        self._symbols: Dict[str, List[SymbolLocation]] = defaultdict(list)
        self._file_outlines: Dict[str, List[SymbolLocation]] = {}
        self._file_imports_cache: Dict[str, Set[str]] = {}
        self._file_bytes_cache: Dict[str, bytes] = {}
        self._file_paths: List[Path] = []
        # Lazy call caches: {callee_name: set(caller_file_or_func)}
        self._lazy_callers_cache: Dict[str, Set[str]] = {}

    def _read_file_bytes(self, file_path: Path | str) -> bytes:
        """Read file bytes using session memory cache to eliminate repeated disk I/O."""
        resolved = Path(file_path).resolve().as_posix()
        if resolved not in self._file_bytes_cache:
            p = Path(resolved)
            if p.is_file():
                try:
                    self._file_bytes_cache[resolved] = p.read_bytes()
                except OSError as e:
                    logger.warning("Failed to read file bytes from %s: %s", resolved, e)
                    self._file_bytes_cache[resolved] = b""
            else:
                self._file_bytes_cache[resolved] = b""
        return self._file_bytes_cache[resolved]

    def build_index(self, files: List[Path | str]) -> None:
        """Parse all project files once, extract symbols with byte spans, and immediately free CSTs."""
        self._symbols.clear()
        self._file_outlines.clear()
        self._file_imports_cache.clear()
        self._file_bytes_cache.clear()
        self._file_paths.clear()
        self._lazy_callers_cache.clear()

        for f in files:
            p = Path(f).resolve()
            if not p.is_file():
                continue

            cfg: Optional[LanguageConfig] = detect_language_by_path(p)
            if not cfg:
                continue

            self._file_paths.append(p)
            raw_bytes = self._read_file_bytes(p)
            if not raw_bytes.strip():
                continue

            # Parse and immediately drop tree reference after extraction
            tree = self.pool.parse_source(raw_bytes, cfg.tree_sitter_lang)
            captures = self.pool.execute_query(cfg.tree_sitter_lang, cfg.definitions_query, tree.root_node)
            name_nodes = captures.get("name", [])
            def_nodes = captures.get("def", [])

            # Pre-compute byte spans for definition nodes
            def_spans = [(d.start_byte, d.end_byte) for d in def_nodes]

            file_symbols: List[SymbolLocation] = []

            for node in name_nodes:
                sym_name = _decode_span(raw_bytes, node.start_byte, node.end_byte).strip()
                if not sym_name:
                    continue

                parent = node.parent
                raw_kind = parent.type if parent else "definition"
                kind = SymbolKind.from_str(raw_kind)
                start_row, _ = node.start_point
                end_row, _ = node.end_point

                # Find the smallest enclosing definition node span
                best_def_span = (node.start_byte, node.end_byte)
                for d_start, d_end in def_spans:
                    if d_start <= node.start_byte and d_end >= node.end_byte:
                        if (
                            best_def_span == (node.start_byte, node.end_byte)
                            or (d_end - d_start) < (best_def_span[1] - best_def_span[0])
                        ):
                            best_def_span = (d_start, d_end)

                loc = SymbolLocation(
                    name=sym_name,
                    kind=kind,
                    file_path=p.as_posix(),
                    start_line=start_row + 1,
                    end_line=end_row + 1,
                    start_byte=node.start_byte,
                    end_byte=node.end_byte,
                    def_start_byte=best_def_span[0],
                    def_end_byte=best_def_span[1],
                )
                file_symbols.append(loc)
                self._symbols[sym_name].append(loc)

            self._file_outlines[p.as_posix()] = file_symbols

            # Capture imported symbol identifiers if available
            import_captures = self.pool.execute_query(cfg.tree_sitter_lang, cfg.imports_query, tree.root_node)
            import_nodes = import_captures.get("import_name", [])
            file_imports: Set[str] = set()
            for imp_node in import_nodes:
                imp_text = _decode_span(raw_bytes, imp_node.start_byte, imp_node.end_byte).strip()
                if imp_text:
                    file_imports.add(imp_text)
            self._file_imports_cache[p.as_posix()] = file_imports

            # Explicitly drop tree and root node to avoid memory leaks
            del tree

    def get_symbol_definition_code(self, loc: SymbolLocation) -> str:
        """Slice the complete source code definition of a symbol from memory cache."""
        raw_bytes = self._read_file_bytes(loc.file_path)
        return _decode_span(raw_bytes, loc.def_start_byte, loc.def_end_byte)

    def get_symbol_stub_code(self, loc: SymbolLocation, lang: Optional[SupportedLanguage | str] = None) -> str:
        """Extract compact AST interface stub preserving contracts while eliding body implementations."""
        raw_bytes = self._read_file_bytes(loc.file_path)
        def_bytes = raw_bytes[loc.def_start_byte : loc.def_end_byte]
        if not lang:
            cfg = detect_language_by_path(Path(loc.file_path))
            target_lang = cfg.name if cfg else "python"
        else:
            target_lang = lang
        return self.stubber.extract_stub(def_bytes, target_lang)

    def search_symbol(self, name: str) -> List[SymbolResult]:
        """Query standard domain model/enum/function declarations returning typed SymbolResult models."""
        results = self._symbols.get(name, [])
        return [
            SymbolResult(
                name=r.name,
                kind=r.kind,
                file_path=r.file_path,
                start_line=r.start_line,
                end_line=r.end_line,
                span=r.span,
                definition_snippet=self.get_symbol_definition_code(r),
            )
            for r in results
        ]

    def get_file_outline(self, file_path: str) -> List[FileOutlineElement]:
        """Return declared functions, classes, and types in a file as typed FileOutlineElement models."""
        resolved = Path(file_path).resolve().as_posix()
        outlines = self._file_outlines.get(resolved, [])
        return [
            FileOutlineElement(
                name=r.name,
                kind=r.kind,
                start_line=r.start_line,
                end_line=r.end_line,
                span=r.span,
            )
            for r in outlines
        ]

    def get_file_symbol_locations(self, file_path: str | Path) -> List[SymbolLocation]:
        """Return internal SymbolLocation models with exact definition byte spans for a file."""
        resolved = Path(file_path).resolve().as_posix()
        return self._file_outlines.get(resolved, [])

    def resolve_chunk_dependencies(
        self,
        file_path: Path | str,
        code_slice: str,
        chunk_lang: str,
    ) -> List[ResolvedDependency]:
        """Deterministically resolve cross-file referenced structs, enums, and constants for a code slice."""
        cfg = get_language_config(chunk_lang)
        if not cfg or not code_slice.strip():
            return []

        resolved_file = Path(file_path).resolve().as_posix()
        raw_slice_bytes = code_slice.encode("utf-8")
        tree = self.pool.parse_source(raw_slice_bytes, cfg.tree_sitter_lang)

        candidate_names: Set[str] = set()

        # 1. Capture type identifiers (e.g. Struct, Enum, Class names used in chunk)
        if cfg.types_query:
            type_captures = self.pool.execute_query(cfg.tree_sitter_lang, cfg.types_query, tree.root_node)
            for node in type_captures.get("type_name", []):
                t_name = _decode_span(raw_slice_bytes, node.start_byte, node.end_byte).strip()
                if t_name:
                    candidate_names.add(t_name)

        # 2. Capture function calls and constructor invocations
        call_captures = self.pool.execute_query(cfg.tree_sitter_lang, cfg.calls_query, tree.root_node)
        for node in call_captures.get("call_name", []):
            c_name = _decode_span(raw_slice_bytes, node.start_byte, node.end_byte).strip()
            tail_name = _extract_leaf_identifier(c_name)
            if tail_name:
                candidate_names.add(tail_name)

        del tree

        # 3. Filter out primitives and local definitions
        canon_lang = SupportedLanguage.from_str(chunk_lang)
        denylist = PRIMITIVE_DENYLIST.get(canon_lang, frozenset()) if canon_lang else frozenset()
        local_symbols = {item.name for item in self._file_outlines.get(resolved_file, [])}
        file_imports = self._file_imports_cache.get(resolved_file, set())

        def _kind_priority(cand_name: str) -> int:
            locs = self._symbols.get(cand_name, [])
            if any(l.kind in (SymbolKind.CLASS, SymbolKind.STRUCT, SymbolKind.INTERFACE, SymbolKind.TRAIT, SymbolKind.ENUM) for l in locs):
                return 0
            return 1

        resolved_deps: List[ResolvedDependency] = []
        seen_symbols: Set[str] = set()

        sorted_candidates = sorted(candidate_names, key=lambda n: (_kind_priority(n), n))

        for name in sorted_candidates:
            if name in denylist or name in local_symbols or name in seen_symbols:
                continue

            # Check if symbol exists in global symbol registry
            locations = self._symbols.get(name, [])
            if not locations:
                continue

            # Prioritize matching location from imported files if imported
            selected_loc: Optional[SymbolLocation] = None
            for loc in locations:
                if loc.file_path != resolved_file:
                    if not file_imports or name in file_imports or Path(loc.file_path).stem in file_imports:
                        selected_loc = loc
                        break

            if not selected_loc:
                # Fallback to first non-local location
                for loc in locations:
                    if loc.file_path != resolved_file:
                        selected_loc = loc
                        break

            if selected_loc:
                cfg_loc = detect_language_by_path(Path(selected_loc.file_path))
                target_lang = cfg_loc.name if cfg_loc else chunk_lang
                code_stub = self.get_symbol_stub_code(selected_loc, target_lang)
                if code_stub.strip():
                    seen_symbols.add(name)
                    # Hierarchical deduplication: register member names so they aren't added redundantly
                    raw_bytes = self._read_file_bytes(selected_loc.file_path)
                    def_bytes = raw_bytes[selected_loc.def_start_byte : selected_loc.def_end_byte]
                    contained = self.stubber.extract_contained_symbol_names(def_bytes, target_lang)
                    seen_symbols.update(contained)

                    resolved_deps.append(
                        ResolvedDependency(
                            symbol_name=name,
                            kind=selected_loc.kind,
                            file_path=selected_loc.file_path,
                            definition_code=code_stub,
                        )
                    )

        return resolved_deps

    def find_callers(self, target_name: str) -> List[str]:
        """Lazy-resolve callers of target_name by running calls_query across indexed files."""
        if target_name in self._lazy_callers_cache:
            return sorted(list(self._lazy_callers_cache[target_name]))

        callers: Set[str] = set()
        for p in self._file_paths:
            cfg = detect_language_by_path(p)
            if not cfg:
                continue

            raw_bytes = self._read_file_bytes(p)
            if not raw_bytes.strip():
                continue

            tree = self.pool.parse_source(raw_bytes, cfg.tree_sitter_lang)
            captures = self.pool.execute_query(cfg.tree_sitter_lang, cfg.calls_query, tree.root_node)
            call_nodes = captures.get("call_name", [])

            for node in call_nodes:
                call_text = _decode_span(raw_bytes, node.start_byte, node.end_byte).strip()
                leaf_id = _extract_leaf_identifier(call_text)
                is_match = call_text == target_name or leaf_id == target_name
                if is_match:
                    start_row, _ = node.start_point
                    callers.add(f"{p.name}:{start_row + 1}")

            del tree

        self._lazy_callers_cache[target_name] = callers
        return sorted(list(callers))

    def find_callees(self, file_path: str, start_line: int, end_line: int) -> List[str]:
        """Extract outbound calls inside a specific line range."""
        p = Path(file_path).resolve()
        cfg = detect_language_by_path(p)
        if not cfg or not p.is_file():
            return []

        raw_bytes = self._read_file_bytes(p)
        tree = self.pool.parse_source(raw_bytes, cfg.tree_sitter_lang)
        captures = self.pool.execute_query(cfg.tree_sitter_lang, cfg.calls_query, tree.root_node)
        call_nodes = captures.get("call_name", [])

        callees: Set[str] = set()
        for node in call_nodes:
            start_row, _ = node.start_point
            line_no = start_row + 1
            if start_line <= line_no <= end_line:
                call_text = _decode_span(raw_bytes, node.start_byte, node.end_byte).strip()
                callees.add(call_text)

        del tree
        return sorted(list(callees))
