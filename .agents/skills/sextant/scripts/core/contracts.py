"""Pydantic strict contract models for Sextant micro-agents and data pipelines.

Adheres strictly to deterministic-vs-stochastic separation:
- All LLM outputs must map into these strict Pydantic schemas.
- JIT verification results and sync reports are deterministically structured.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class SpecClassification(BaseModel):
    """Classification of a file's architectural role and ingestion strategy."""
    is_declarative_spec: bool = Field(
        description="Whether the file is a declarative specification (URDF, Xacro, YAML, JSON, CMake, etc.)"
    )
    target_procedure: str = Field(
        description="Ingestion procedure: 'codesplit' for Tree-sitter AST, 'textsplit' for line chunks, or 'raw_full' for whole specification"
    )
    primary_role: str = Field(
        description="Architectural subsystem role (e.g. HAL, Controller, Bridge, Test, Schema, Launch, Policy, Config, Math)"
    )
    detected_language: str = Field(
        description="Primary programming or markup language (e.g. rust, cpp, python, urdf, yaml, cmake, markdown, unknown)"
    )





class CoordinateVerificationResult(BaseModel):
    """Result of real-time JIT ripgrep verification on a symbol's line coordinates."""
    symbol_name: str = Field(description="Target identifier, function, struct, or class name")
    file_path: str = Field(description="Workspace-relative file path")
    start_line: int = Field(description="Verified 1-based start line number")
    end_line: int = Field(description="Verified 1-based end line number")
    matched_snippet: str = Field(description="Actual physical source code snippet at the verified coordinate")
    is_verified: bool = Field(description="True if ripgrep confirmed physical line presence; False if fallback")


class SextantQueryResult(BaseModel):
    """Unified query result item with guaranteed physical ground truth coordinate."""
    score: float = Field(description="Hybrid retrieval score")
    file_path: str = Field(description="Workspace-relative file path")
    absolute_url: str = Field(description="file:/// link with line coordinates")
    markdown_link: str = Field(description="Formatted clickable markdown link (e.g. [file.py:L10-L25](file:///...#L10-L25))")
    symbol: Optional[str] = Field(default=None, description="Matched symbol or node identifier")
    line_start: int = Field(description="1-based start line")
    line_end: int = Field(description="1-based end line")
    snippet: str = Field(description="Verified source snippet or text block")
    role: Optional[str] = Field(default=None, description="Subsystem role of the containing file")


class SyncReport(BaseModel):
    """Execution report for Sextant sync operation."""
    project_name: str = Field(description="Name of the synced project")
    mode: str = Field(description="'cold_start' or 'incremental_sync'")
    total_files: int = Field(description="Total candidate files in project")
    indexed_files: int = Field(description="Number of newly indexed or updated files (M)")
    skipped_files: int = Field(description="Number of unchanged skipped files (N - M)")
    deleted_files: int = Field(description="Number of removed files purged from index")
    elapsed_seconds: float = Field(description="Execution time in seconds")
    modified_paths: List[str] = Field(default_factory=list, description="List of updated relative file paths")
