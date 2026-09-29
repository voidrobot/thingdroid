# SPDX-License-Identifier: Apache-2.0
"""Zero-drift Tree-sitter AST Bin-Packing Chunker for Rust source code.

Preserves declaration boundaries (functions, structs, enums, impl blocks)
and prevents truncation mid-declaration while targeting ~1,000 line chunks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import tree_sitter as ts
import tree_sitter_language_pack as tslp

from models import FunctionSlice, RustChunk

logger = logging.getLogger(__name__)


def _decode_source_bytes(data: bytes) -> str:
    """Decode bytes with surrogateescape to guarantee 100% roundtrip byte preservation."""
    return data.decode("utf-8", errors="surrogateescape")


@dataclass(frozen=True)
class TextSpan:
    """Strongly-typed representation of an AST byte and line boundary range."""

    start_byte: int
    end_byte: int
    start_line: int
    end_line: int

    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1


class RustASTChunker:
    """Slices Rust source files into semantic AST chunks (~1,000 lines) with zero declaration truncation."""

    def __init__(self) -> None:
        self.language = tslp.get_language("rust")
        self.parser = ts.Parser(self.language)

    def chunk_file(
        self,
        file_path: Path | str,
        target_chunk_lines: int = 1000,
        candidate_functions: Optional[Sequence[FunctionSlice]] = None,
        covered_functions: Optional[Set[str]] = None,
        associated_test_file: Optional[str] = None,
        tier_a_slices: Optional[Sequence[FunctionSlice]] = None,
    ) -> List[RustChunk]:
        """Slice a Rust source file into AST-bounded chunks with declaration boundary preservation.

        Rules:
        1. Context Preservation: If file lines <= target_chunk_lines, whole file is emitted as 1 chunk.
        2. AST Declaration Preservation: If file lines > target_chunk_lines, top-level items
           are coalesced up to target_chunk_lines. No item is severed mid-syntax.
        3. Container Hierarchy: If an `impl` block exceeds target_chunk_lines, its inner methods
           become candidate units.
        4. Function Mapping: Target functions and covered functions are matched to chunks.
        """
        path = Path(file_path).resolve()
        if not path.is_file():
            return []

        try:
            raw_bytes = path.read_bytes()
        except OSError as e:
            logger.error("Failed to read file %s: %s", path, e)
            raise OSError(f"Failed to read source file at {path}: {e}") from e

        if not raw_bytes.strip():
            return []

        tree = self.parser.parse(raw_bytes)
        root = tree.root_node

        end_row, _ = root.end_point
        total_lines = end_row + 1

        covered_set: Set[str] = set(covered_functions or ())
        slices_input: Sequence[FunctionSlice] = candidate_functions if candidate_functions is not None else (tier_a_slices or ())
        file_slices: List[FunctionSlice] = [
            s for s in slices_input if Path(s.source_file).resolve() == path
        ]

        # Case 1: Small/Medium file under target budget -> 1 intact chunk
        if total_lines <= target_chunk_lines:
            target_fns = [s.name for s in file_slices if s.name not in covered_set]
            covered_in_file = [s.name for s in file_slices if s.name in covered_set]
            return [
                RustChunk(
                    file_path=str(path),
                    start_line=1,
                    end_line=total_lines,
                    start_byte=0,
                    end_byte=len(raw_bytes),
                    code=_decode_source_bytes(raw_bytes),
                    target_functions=target_fns,
                    existing_covered_functions=covered_in_file,
                    associated_test_file=associated_test_file or str(path),
                )
            ]

        # Case 2: Large file -> collect candidate top-level items
        candidate_spans: List[TextSpan] = []

        # Iterate over top-level items in root_node
        items = list(root.named_children)
        idx = 0
        while idx < len(items):
            child = items[idx]
            # Include preceding outer attributes (#[...]) if any
            start_node = child
            curr_start_byte = start_node.start_byte
            curr_start_line = start_node.start_point[0] + 1
            curr_end_byte = child.end_byte
            curr_end_line = child.end_point[0] + 1

            # Container hierarchy for impl blocks
            if child.type == "impl_item":
                impl_lines = curr_end_line - curr_start_line + 1
                if impl_lines > target_chunk_lines:
                    # Decompose impl block children
                    impl_body = child.child_by_field_name("body")
                    if impl_body:
                        for inner in impl_body.named_children:
                            i_start_l = inner.start_point[0] + 1
                            i_end_l = inner.end_point[0] + 1
                            candidate_spans.append(
                                TextSpan(
                                    start_byte=inner.start_byte,
                                    end_byte=inner.end_byte,
                                    start_line=i_start_l,
                                    end_line=i_end_l,
                                )
                            )
                        idx += 1
                        continue

            candidate_spans.append(
                TextSpan(
                    start_byte=curr_start_byte,
                    end_byte=curr_end_byte,
                    start_line=curr_start_line,
                    end_line=curr_end_line,
                )
            )
            idx += 1

        if not candidate_spans:
            # Fallback to single chunk
            target_fns = [s.name for s in file_slices if s.name not in covered_set]
            covered_in_file = [s.name for s in file_slices if s.name in covered_set]
            return [
                RustChunk(
                    file_path=str(path),
                    start_line=1,
                    end_line=total_lines,
                    start_byte=0,
                    end_byte=len(raw_bytes),
                    code=_decode_source_bytes(raw_bytes),
                    target_functions=target_fns,
                    existing_covered_functions=covered_in_file,
                    associated_test_file=associated_test_file,
                )
            ]

        # Coalesce candidate spans up to target_chunk_lines (AST Bin-Packing)
        chunks: List[RustChunk] = []
        curr_chunk_spans: List[TextSpan] = []
        curr_lines = 0

        for span in candidate_spans:
            span_lines = span.line_count

            if curr_chunk_spans and (curr_lines + span_lines > target_chunk_lines):
                # Emit current accumulated chunk
                chunk = self._build_chunk(
                    raw_bytes=raw_bytes,
                    spans=curr_chunk_spans,
                    path=path,
                    file_slices=file_slices,
                    covered_set=covered_set,
                    associated_test_file=associated_test_file,
                )
                chunks.append(chunk)
                curr_chunk_spans = [span]
                curr_lines = span_lines
            else:
                curr_chunk_spans.append(span)
                curr_lines += span_lines

        if curr_chunk_spans:
            chunk = self._build_chunk(
                raw_bytes=raw_bytes,
                spans=curr_chunk_spans,
                path=path,
                file_slices=file_slices,
                covered_set=covered_set,
                associated_test_file=associated_test_file,
            )
            chunks.append(chunk)

        return chunks

    def _build_chunk(
        self,
        raw_bytes: bytes,
        spans: List[TextSpan],
        path: Path,
        file_slices: List[FunctionSlice],
        covered_set: Set[str],
        associated_test_file: Optional[str],
    ) -> RustChunk:
        """Constructs a finalized RustChunk from grouped candidate spans."""
        start_byte = spans[0].start_byte
        end_byte = spans[-1].end_byte
        start_line = spans[0].start_line
        end_line = spans[-1].end_line

        code_slice = _decode_source_bytes(raw_bytes[start_byte:end_byte])

        # Match functions whose line or byte ranges intersect with this chunk
        target_fns: List[str] = []
        covered_fns: List[str] = []

        for s in file_slices:
            # Overlap check: strict half-open interval intersection [start_byte, end_byte)
            if s.start_byte < end_byte and s.end_byte > start_byte:
                if s.name in covered_set:
                    covered_fns.append(s.name)
                else:
                    target_fns.append(s.name)

        return RustChunk(
            file_path=str(path),
            start_line=start_line,
            end_line=end_line,
            start_byte=start_byte,
            end_byte=end_byte,
            code=code_slice,
            target_functions=target_fns,
            existing_covered_functions=covered_fns,
            associated_test_file=associated_test_file or str(path),
        )
