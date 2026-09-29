# SPDX-License-Identifier: Apache-2.0
"""Language-agnostic AST record de-atomizer for consolidating field-level findings."""

from collections import defaultdict
import logging
from pathlib import Path
from typing import List, Optional, Sequence

from ..models.contracts import DumbFinding, MatchAnchor, Severity, SymbolKind
from .indexer import SymbolLocation, TreeSitterEngine
from .parser import PARSER_POOL, TreeSitterParserPool
from .registry import detect_language_by_path

logger = logging.getLogger(__name__)


def _is_primitive_obsession_finding(f: DumbFinding) -> bool:
    """Return True if the finding represents a primitive obsession or unvalidated data field smell."""
    title = f.dumb_title.lower()
    return any(term in title for term in ("primitive obsession", "raw string", "raw array", "primitive type", "unvalidated"))


class AstDeatomizer:
    """Consolidates micro field-level primitive obsession findings into composite record-level findings."""

    def __init__(self, engine: Optional[TreeSitterEngine] = None, parser_pool: Optional[TreeSitterParserPool] = None) -> None:
        self.engine = engine
        self.pool = parser_pool or PARSER_POOL

    def _resolve_record_symbols(self, file_path: Path | str, raw_bytes: Optional[bytes] = None) -> List[SymbolLocation]:
        """Retrieve or extract composite record symbols for the given file."""
        resolved = Path(file_path).resolve()
        if self.engine:
            cached = self.engine.get_file_symbol_locations(resolved)
            if cached:
                return [s for s in cached if s.kind.is_record_or_type]

        # On-the-fly extraction fallback if engine has no cached index
        cfg = detect_language_by_path(resolved)
        if not cfg:
            return []

        bytes_content = raw_bytes if raw_bytes is not None else (resolved.read_bytes() if resolved.is_file() else b"")
        if not bytes_content.strip():
            return []

        tree = self.pool.parse_source(bytes_content, cfg.tree_sitter_lang)
        captures = self.pool.execute_query(cfg.tree_sitter_lang, cfg.definitions_query, tree.root_node)
        name_nodes = captures.get("name", [])
        def_nodes = captures.get("def", [])
        def_spans = [(d.start_byte, d.end_byte) for d in def_nodes]

        records: List[SymbolLocation] = []
        for node in name_nodes:
            parent = node.parent
            raw_kind = parent.type if parent else "definition"
            kind = SymbolKind.from_str(raw_kind)
            if not kind.is_record_or_type:
                continue

            name = bytes_content[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()
            if not name:
                continue

            best_def_span = (node.start_byte, node.end_byte)
            for d_start, d_end in def_spans:
                if d_start <= node.start_byte and d_end >= node.end_byte:
                    if best_def_span == (node.start_byte, node.end_byte) or (d_end - d_start) < (best_def_span[1] - best_def_span[0]):
                        best_def_span = (d_start, d_end)

            start_row, _ = node.start_point
            end_row, _ = node.end_point
            records.append(
                SymbolLocation(
                    name=name,
                    kind=kind,
                    file_path=resolved.as_posix(),
                    start_line=start_row + 1,
                    end_line=end_row + 1,
                    start_byte=node.start_byte,
                    end_byte=node.end_byte,
                    def_start_byte=best_def_span[0],
                    def_end_byte=best_def_span[1],
                )
            )
        return records

    def deatomize(self, findings: Sequence[DumbFinding], file_path: Path | str, raw_bytes: Optional[bytes] = None) -> List[DumbFinding]:
        """Aggregate field-level findings belonging to the same composite record into a unified finding."""
        if not findings:
            return []

        record_symbols = self._resolve_record_symbols(file_path, raw_bytes=raw_bytes)
        if not record_symbols:
            return list(findings)

        # Map each primitive obsession finding to its smallest enclosing record definition
        record_to_findings: dict[SymbolLocation, List[DumbFinding]] = defaultdict(list)
        unmatched_findings: List[DumbFinding] = []

        for f in findings:
            if not _is_primitive_obsession_finding(f):
                unmatched_findings.append(f)
                continue

            f_start = f.anchor.start_byte
            f_end = f.anchor.end_byte

            best_record: Optional[SymbolLocation] = None
            best_span_len = float("inf")

            for rec in record_symbols:
                if rec.def_start_byte <= f_start <= rec.def_end_byte:
                    span_len = rec.def_end_byte - rec.def_start_byte
                    if span_len < best_span_len:
                        best_record = rec
                        best_span_len = span_len

            if best_record is not None:
                record_to_findings[best_record].append(f)
            else:
                unmatched_findings.append(f)

        deatomized: List[DumbFinding] = list(unmatched_findings)

        for rec, group in record_to_findings.items():
            if len(group) == 1:
                # Keep standalone finding intact
                deatomized.append(group[0])
                continue

            # Multi-field atomization detected: aggregate into a single record-level finding
            field_names = [f.dumb_title.replace("Primitive Obsession:", "").strip() for f in group]
            aggregated_explanation = (
                f"The composite record '{rec.name}' contains {len(group)} unencapsulated primitive fields "
                f"({', '.join(field_names)}). "
                f"Multiple illegal states are representable across this data boundary without domain encapsulation."
            )
            aggregated_direction = (
                f"Consolidate domain fields of '{rec.name}' into strongly-typed newtypes or domain enums, "
                f"or enforce structured boundary validation traits."
            )

            # Resolve record line bounds from bytes if available
            start_line = rec.start_line
            end_line = rec.end_line
            culprit_snippet = ""
            if raw_bytes is not None:
                snippet_bytes = raw_bytes[rec.def_start_byte : rec.def_end_byte]
                culprit_snippet = snippet_bytes.decode("utf-8", errors="replace")[:300].strip()
                # Compute line numbers from byte offset
                prefix = raw_bytes[: rec.def_start_byte]
                start_line = prefix.count(b"\n") + 1
                end_line = start_line + snippet_bytes.count(b"\n")
            elif group:
                culprit_snippet = group[0].culprit_code

            unified_anchor = MatchAnchor(
                file_path=group[0].anchor.file_path,
                start_line=start_line,
                end_line=end_line,
                start_byte=rec.def_start_byte,
                end_byte=rec.def_end_byte,
                language=group[0].anchor.language,
            )

            aggregated_finding = DumbFinding(
                finding_id=f"{rec.name}_AGGREGATED_PRIMITIVE_OBSESSION",
                dumb_title=f"Primitive Obsession: Unencapsulated Domain Fields in '{rec.name}'",
                severity=Severity.INFO,
                anchor=unified_anchor,
                culprit_code=culprit_snippet,
                violation_explanation=aggregated_explanation,
                recommended_direction=aggregated_direction,
            )
            deatomized.append(aggregated_finding)

        # Sort findings by line number for deterministic output
        deatomized.sort(key=lambda x: (x.anchor.start_line, x.anchor.start_byte))
        return deatomized
