# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AST Bin-Packing Chunker."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from chunker import RustASTChunker
from models import FunctionSlice, Visibility


def test_chunker_small_file_intact():
    chunker = RustASTChunker()
    rust_code = """
pub fn add(a: i32, b: i32) -> i32 {
    a + b
}

pub fn sub(a: i32, b: i32) -> i32 {
    a - b
}
"""
    with TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "math.rs"
        src.write_text(rust_code)

        slices = [
            FunctionSlice(
                name="add",
                visibility=Visibility.PUBLIC,
                is_async=False,
                parameters=["a: i32", "b: i32"],
                return_type="i32",
                source_file=str(src),
                start_byte=1,
                end_byte=40,
                start_line=2,
                end_line=4,
                body_snippet="a + b",
                full_prompt_slice=rust_code,
            )
        ]

        chunks = chunker.chunk_file(
            file_path=src,
            target_chunk_lines=1000,
            candidate_functions=slices,
            covered_functions={"sub"},
            associated_test_file="tests.rs",
        )

        assert len(chunks) == 1
        c = chunks[0]
        assert c.target_functions == ["add"]
        assert c.existing_covered_functions == []
        assert c.start_line == 1
        assert "pub fn add" in c.code
        assert "pub fn sub" in c.code


def test_chunker_large_file_bin_packing():
    chunker = RustASTChunker()
    # Generate 5 functions with ~10 lines each
    fn_template = """
pub fn func_{i}() -> i32 {{
    let mut x = {i};
    x += 1;
    x += 2;
    x
}}
"""
    code_parts = [fn_template.format(i=i) for i in range(10)]
    full_code = "\n".join(code_parts)

    with TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "large.rs"
        src.write_text(full_code)

        # Set target chunk lines to 25 so it splits into multiple chunks
        chunks = chunker.chunk_file(
            file_path=src,
            target_chunk_lines=25,
            candidate_functions=[],
            covered_functions=set(),
        )

        assert len(chunks) > 1
        # Check that no function is severed
        for c in chunks:
            assert c.code.count("{") == c.code.count("}")
            assert "pub fn func_" in c.code
