"""test-architect scripts package.

Exposes core AST preprocessor engine and data contract models.
"""

from __future__ import annotations

from chunker import RustASTChunker
from compiler_gate import CompilerGate
from injector import TestInjector
from models import ArchitectConfig, DecoupledFile, FunctionSlice, PreprocessorResult, RustChunk
from preprocessor import RustASTPreprocessor
from synthesizer import RustTestSynthesizerAgent, get_architect_llm

__all__ = (
    "RustASTPreprocessor",
    "RustASTChunker",
    "TestInjector",
    "CompilerGate",
    "RustTestSynthesizerAgent",
    "get_architect_llm",
    "ArchitectConfig",
    "RustChunk",
    "PreprocessorResult",
    "FunctionSlice",
    "DecoupledFile",
)
