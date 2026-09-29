# SPDX-License-Identifier: Apache-2.0
"""Zero-drift AST code slicer delegating to LlamaIndex CodeSplitter."""

from pathlib import Path
from typing import List, Optional, Tuple

from llama_index.core.node_parser import CodeSplitter

from ..models.contracts import MatchAnchor
from .parser import PARSER_POOL
from .registry import LanguageConfig, detect_language_by_path


def _decode_source_bytes(data: bytes) -> str:
    """Decode bytes with surrogateescape to guarantee 100% roundtrip byte preservation."""
    return data.decode("utf-8", errors="surrogateescape")


class TreeSitterSlicer:
    """Extracts structurally sound AST code slices using LlamaIndex CodeSplitter with zero byte drift."""

    def __init__(self, parser_pool=PARSER_POOL) -> None:
        self.pool = parser_pool

    def slice_file(
        self,
        file_path: Path | str,
        target_chunk_lines: int = 500,
        max_chunk_chars: int = 20000,
        min_chunk_bytes: int = 30,
    ) -> List[Tuple[MatchAnchor, str]]:
        """Slice a source file using LlamaIndex CodeSplitter with zero byte drift and physical coordinate tracking.

        Invariants:
        1. Small/Medium files under target_chunk_lines and max_chunk_chars are kept 100% intact as a single chunk.
        2. Large files are partitioned by LlamaIndex CodeSplitter respecting language syntax and AST hierarchy.
        3. Every returned slice has an exact MatchAnchor with physical line and byte offsets.
        """
        p = Path(file_path).resolve()
        if not p.is_file():
            return []

        cfg: Optional[LanguageConfig] = detect_language_by_path(p)
        if not cfg:
            return []

        try:
            raw_bytes = p.read_bytes()
        except OSError:
            return []

        if not raw_bytes.strip() or len(raw_bytes) < min_chunk_bytes:
            return []

        raw_text = _decode_source_bytes(raw_bytes)
        total_lines = raw_text.count("\n") + (0 if raw_text.endswith("\n") else 1)
        if total_lines == 0:
            total_lines = 1

        # 1. Base case: Small file under target line budget and char budget is kept intact
        if total_lines <= target_chunk_lines and len(raw_text) <= max_chunk_chars:
            anchor = MatchAnchor(
                file_path=p.as_posix(),
                language=cfg.name,
                start_line=1,
                end_line=total_lines,
                start_byte=0,
                end_byte=len(raw_bytes),
            )
            return [(anchor, raw_text)]

        # 2. Delegate chunking to LlamaIndex CodeSplitter
        lang = cfg.name
        splitter = CodeSplitter(
            language=lang,
            chunk_lines=target_chunk_lines,
            chunk_lines_overlap=15,
            max_chars=max_chunk_chars,
        )

        try:
            chunks = splitter.split_text(raw_text)
        except Exception:
            # Fallback if language parser encounters an unexpected error: return whole file
            anchor = MatchAnchor(
                file_path=p.as_posix(),
                language=cfg.name,
                start_line=1,
                end_line=total_lines,
                start_byte=0,
                end_byte=len(raw_bytes),
            )
            return [(anchor, raw_text)]

        if not chunks:
            anchor = MatchAnchor(
                file_path=p.as_posix(),
                language=cfg.name,
                start_line=1,
                end_line=total_lines,
                start_byte=0,
                end_byte=len(raw_bytes),
            )
            return [(anchor, raw_text)]

        # 3. Deterministically reconstruct physical MatchAnchor coordinates for each chunk
        slices: List[Tuple[MatchAnchor, str]] = []
        cursor = 0
        total_bytes = len(raw_bytes)

        for chunk in chunks:
            if not chunk or not chunk.strip():
                continue

            pos = raw_text.find(chunk, cursor)
            if pos == -1:
                # Monotonic cursor fallback: search from beginning if overlap or rearranged
                pos = raw_text.find(chunk)

            if pos == -1:
                continue

            prefix_bytes = len(raw_text[:pos].encode("utf-8", errors="surrogateescape"))
            chunk_bytes = len(chunk.encode("utf-8", errors="surrogateescape"))

            start_byte = prefix_bytes
            end_byte = prefix_bytes + chunk_bytes

            start_line = raw_text[:pos].count("\n") + 1
            chunk_end_pos = pos + len(chunk)
            end_line = raw_text[:chunk_end_pos].count("\n") + (0 if chunk.endswith("\n") else 1)

            anchor = MatchAnchor(
                file_path=p.as_posix(),
                language=cfg.name,
                start_line=start_line,
                end_line=max(start_line, end_line),
                start_byte=start_byte,
                end_byte=min(end_byte, total_bytes),
            )
            slices.append((anchor, chunk))
            cursor = pos + len(chunk)

        if not slices:
            anchor = MatchAnchor(
                file_path=p.as_posix(),
                language=cfg.name,
                start_line=1,
                end_line=total_lines,
                start_byte=0,
                end_byte=total_bytes,
            )
            return [(anchor, raw_text)]

        return slices
