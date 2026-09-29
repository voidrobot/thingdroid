"""Pydantic v2 data models for test-architect preprocessor."""

from __future__ import annotations

import json
import logging
import os
import re
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

logger = logging.getLogger(__name__)


class LLMProvider(StrEnum):
    """Supported LLM provider protocols."""

    OPENAI = "openai"
    AZURE = "azure"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    LOCAL = "local"

    @classmethod
    def from_str(cls, val: Any) -> "LLMProvider":
        if isinstance(val, cls):
            return val
        if isinstance(val, str):
            try:
                return cls(val.lower())
            except ValueError as e:
                supported = [p.value for p in cls]
                raise ValueError(f"Unsupported LLM provider '{val}'. Supported options: {supported}") from e
        raise ValueError(f"Invalid LLM provider value type: {type(val).__name__}")


class ArchitectConfig(BaseModel):
    """Strongly-typed configuration for LLM connection and test generation."""

    provider: LLMProvider = Field(default=LLMProvider.OPENAI, description="LLM provider protocol")
    api_base: str = Field(default="https://voidrobot.asuscomm.com/v1", description="OpenAI-compatible API base URL")
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""), description="Authentication secret")
    chat_model: str = Field(default="qwen3.6-35b-a3b", description="Model identifier for chat / generation")
    thinking_model: str = Field(default="qwen3.6-35b-a3b-think", description="Thinking model identifier")
    max_concurrency: int = Field(default=2, ge=1, le=16, description="Async worker semaphore limit")
    connect_timeout: float = Field(default=10.0, ge=1.0, description="NOOA HttpConfig TCP handshake timeout in seconds")
    read_timeout: float = Field(default=60.0, ge=1.0, description="NOOA HttpConfig per-byte gap read timeout in seconds")
    request_timeout: float = Field(default=180.0, ge=5.0, description="Fallback HTTP request timeout in seconds")
    base_timeout: float = Field(default=30.0, ge=5.0, description="Base network and queue buffer in seconds")
    min_timeout: float = Field(default=60.0, ge=10.0, description="Clamped minimum timeout in seconds")
    max_timeout: float = Field(default=600.0, ge=30.0, description="Clamped maximum timeout in seconds")
    prefill_tokens_per_sec: float = Field(default=150.0, ge=10.0, description="Estimated prompt prefill rate")
    decode_tokens_per_sec: float = Field(default=15.0, ge=1.0, description="Estimated token generation rate")
    max_output_tokens: int = Field(default=4096, ge=128, le=8192, description="Max generated tokens limit")
    target_batch_size: int = Field(default=5, ge=1, le=20, description="Max target functions per LLM synthesis turn to avoid omission")
    target_chunk_lines: int = Field(
        default=1000,
        ge=50,
        le=5000,
        description="Target line count for AST bin-packing chunks without splitting declarations",
    )

    @field_validator("provider", mode="before")
    @classmethod
    def _validate_provider(cls, v: Any) -> LLMProvider:
        return LLMProvider.from_str(v)

    @property
    def raw_api_key(self) -> str:
        """Unmask secret key value for client authentication."""
        return self.api_key.get_secret_value() if isinstance(self.api_key, SecretStr) else str(self.api_key)

    @classmethod
    def load(cls, config_path: Optional[Path] = None) -> "ArchitectConfig":
        """Load configuration from .agents/skills/test-architect/config.json with environment fallback."""
        candidates: List[Path] = []
        if config_path and Path(config_path).is_file():
            candidates.append(Path(config_path))
        else:
            curr = Path(__file__).resolve()
            while curr != curr.parent:
                cand = curr / ".agents" / "skills" / "test-architect" / "config.json"
                if cand.is_file():
                    candidates.append(cand)
                    break
                curr = curr.parent
            if not candidates:
                cand = Path(__file__).resolve().parent.parent / "config.json"
                if cand.is_file():
                    candidates.append(cand)

        merged: dict = {}
        for candidate in candidates:
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for k, v in data.items():
                        if k not in merged or (merged[k] is None and v is not None):
                            merged[k] = v
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Failed reading configuration file from %s: %s", candidate, e)

        if not merged.get("api_key"):
            env_key = os.environ.get("ARCHITECT_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
            if env_key:
                merged["api_key"] = env_key

        return cls.model_validate(merged)

    model_config = ConfigDict(frozen=True)


class RustChunk(BaseModel):
    """Semantic AST chunk of Rust source code preserving declaration boundaries."""

    model_config = ConfigDict(frozen=True)

    file_path: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    code: str
    target_functions: List[str] = Field(default_factory=list)
    existing_covered_functions: List[str] = Field(default_factory=list)
    associated_test_file: Optional[str] = None

    @property
    def target_tier_a_functions(self) -> List[str]:
        """Backward compatibility alias."""
        return self.target_functions


class GeneratedTestFunction(BaseModel):
    """Single synthesized Rust test function contract."""

    model_config = ConfigDict(frozen=True)

    target_fn: str
    test_fn_name: str
    test_code: str
    description: str = ""


class RustTestSuiteBlock(BaseModel):
    """Structured test suite generated by NOOA agent."""

    model_config = ConfigDict(frozen=True)

    tests: List[GeneratedTestFunction] = Field(default_factory=list)
    required_imports: List[str] = Field(default_factory=list)

    @field_validator("tests", mode="before")
    @classmethod
    def coerce_tests_mapping_or_list(cls, v: Any) -> Any:
        """Coerce dictionary mapping {target_fn: GeneratedTestFunction} or list into List[GeneratedTestFunction]."""
        if isinstance(v, dict):
            res = []
            for target_k, test_v in v.items():
                if isinstance(test_v, dict):
                    copied = dict(test_v)
                    if "target_fn" not in copied or not copied["target_fn"]:
                        copied["target_fn"] = str(target_k)
                    res.append(copied)
                else:
                    res.append(test_v)
            return res
        return v

    @property
    def covered_targets(self) -> set[str]:
        """Return the set of target functions covered by synthesized tests."""
        return {t.target_fn for t in self.tests if t.target_fn}

    def is_complete_for(self, targets: List[str]) -> bool:
        """Check if all requested targets are covered by tests."""
        return set(targets).issubset(self.covered_targets)



class StagedContext(BaseModel):
    """Record of staged test modifications before compiler gate validation."""

    model_config = ConfigDict(frozen=True)

    test_file: str
    original_bytes: bytes
    injected_test_names: List[str] = Field(default_factory=list)
    parent_module_file: Optional[str] = None
    parent_original_bytes: Optional[bytes] = None


class CompilerGateResult(BaseModel):
    """Outcome of cargo compiler gate verification."""

    model_config = ConfigDict(frozen=True)

    success: bool
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    rolled_back: bool = False
    injected_count: int = 0


class Visibility(StrEnum):
    """Explicit domain model for Rust visibility access modifiers."""

    PUBLIC = "pub"
    CRATE = "pub(crate)"
    SUPER = "pub(super)"
    PRIVATE = "private"

    @classmethod
    def from_raw(cls, raw: Optional[str]) -> Visibility:
        """Strict factory creating canonical Visibility enum with whitespace normalization."""
        if not raw:
            return cls.PRIVATE
        norm = "".join(raw.strip().split())
        if norm in ("", "private"):
            return cls.PRIVATE
        if norm == "pub":
            return cls.PUBLIC
        if norm in ("pub(crate)", "pub(in crate)"):
            return cls.CRATE
        if norm in ("pub(super)", "pub(in super)"):
            return cls.SUPER
        return cls.PRIVATE


class ModuleContext(BaseModel):
    """Contextual domain types and declarations extracted from a module to ground LLM synthesis."""

    model_config = ConfigDict(frozen=True)

    file_path: str
    docstrings: List[str] = Field(default_factory=list)
    struct_definitions: List[str] = Field(default_factory=list)
    enum_definitions: List[str] = Field(default_factory=list)
    type_aliases: List[str] = Field(default_factory=list)
    constants: List[str] = Field(default_factory=list)

    def to_prompt_section(self) -> str:
        """Render module context as a markdown section for LLM synthesis."""
        sections = []
        if self.docstrings:
            sections.append("### Module Purpose & Documentation\n" + "\n".join(self.docstrings))
        if self.struct_definitions:
            sections.append("### Struct Definitions\n```rust\n" + "\n\n".join(self.struct_definitions) + "\n```")
        if self.enum_definitions:
            sections.append("### Enum Definitions\n```rust\n" + "\n\n".join(self.enum_definitions) + "\n```")
        if self.type_aliases:
            sections.append("### Type Aliases\n```rust\n" + "\n".join(self.type_aliases) + "\n```")
        if self.constants:
            sections.append("### Constants\n```rust\n" + "\n".join(self.constants) + "\n```")
        return "\n\n".join(sections)


class FailureCategory(StrEnum):
    """Classification of test failure for triage and rescue analysis."""

    ASSERTION_FAILURE = "AssertionFailure"
    COMPILATION_ERROR = "CompilationError"
    SEMANTIC_GATE_REJECTED = "SemanticGateRejected"
    TIMEOUT = "Timeout"


class TriageItem(BaseModel):
    """Structured record of a failed candidate test preserved for Main Agent triage and rescue."""

    model_config = ConfigDict(frozen=True)

    file_path: str
    target_fn: str
    test_fn_name: str
    test_code: str
    failure_category: FailureCategory
    diagnostic: str
    salvageable_hint: str = ""


class FunctionSlice(BaseModel):
    """Atomic slice of a production Rust function prepared for test synthesis."""

    model_config = ConfigDict(frozen=True)

    name: str
    visibility: Visibility = Visibility.PRIVATE
    is_async: bool
    parameters: List[str] = Field(default_factory=list)
    return_type: Optional[str] = None
    source_file: str
    start_byte: int
    end_byte: int
    start_line: int
    end_line: int
    imports: List[str] = Field(default_factory=list)
    body_snippet: str
    full_prompt_slice: str

    def format_summary_line(self) -> str:
        """Renders a canonical single-line diagnostic summary for CLI reporting."""
        async_str = "async " if self.is_async else ""
        file_name = Path(self.source_file).name
        return f"  - {self.name} ({async_str}{self.visibility.value}) @ {file_name}:{self.start_line}"


class DecoupledFile(BaseModel):
    """Record of an inline test extraction surgery performed on a source file."""

    model_config = ConfigDict(frozen=True)

    source_path: str
    test_path: str = ""
    test_paths: List[str] = Field(default_factory=list)
    extracted_modules: List[str] = Field(default_factory=list)
    mod_count: int = 0
    ambiguities: List[str] = Field(default_factory=list)


class PreprocessorResult(BaseModel):
    """Aggregate output contract of the deterministic Tree-sitter preprocessor."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    target_path: str
    decoupled_files: List[DecoupledFile] = Field(default_factory=list)
    covered_functions: List[str] = Field(default_factory=list)
    candidate_functions: List[FunctionSlice] = Field(default_factory=list)
    tier_a_slices: List[FunctionSlice] = Field(default_factory=list)
    tier_b_metadata: List[FunctionSlice] = Field(default_factory=list)
    ambiguities: List[str] = Field(default_factory=list)
    module_contexts: dict[str, ModuleContext] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """Synchronize candidate_functions and legacy tier lists for backward compatibility."""
        if self.candidate_functions and not self.tier_a_slices:
            object.__setattr__(self, "tier_a_slices", list(self.candidate_functions))
        elif self.tier_a_slices and not self.candidate_functions:
            object.__setattr__(self, "candidate_functions", list(self.tier_a_slices) + list(self.tier_b_metadata))

    @property
    def total_candidates(self) -> int:
        return len(self.candidate_functions)

    def summary_dict(self) -> dict:
        return {
            "target_path": self.target_path,
            "decoupled_files_count": len(self.decoupled_files),
            "covered_functions_count": len(self.covered_functions),
            "candidate_functions_count": len(self.candidate_functions),
            "total_candidates": self.total_candidates,
        }

    def format_summary(self, cache_dir: Optional[Path] = None, max_slices: int = 10) -> str:
        """Renders canonical human-readable summary for CLI reporting."""
        lines = [
            "=" * 60,
            " Test-Architect: Deterministic AST Preprocessing Summary",
            "=" * 60,
            f"Target Path:         {self.target_path}",
        ]
        if cache_dir is not None:
            lines.append(f"Cache Directory:     {cache_dir}")
        lines.append(f"Decoupled Files:     {len(self.decoupled_files)}")
        for df in self.decoupled_files:
            paths_str = ", ".join(df.test_paths) if df.test_paths else df.test_path
            lines.append(f"  - {df.source_path} -> {paths_str} (modules: {df.extracted_modules})")
        if self.ambiguities:
            lines.append(f"Ambiguities Detected: {len(self.ambiguities)}")
            for amb in self.ambiguities:
                lines.append(f"  [!] {amb}")
        lines.append(f"Covered Functions:   {len(self.covered_functions)}")
        lines.append(f"Candidate Functions: {len(self.candidate_functions)} functions")
        for s in self.candidate_functions[:max_slices]:
            lines.append(s.format_summary_line())
        if len(self.candidate_functions) > max_slices:
            lines.append(f"  ... and {len(self.candidate_functions) - max_slices} more")
        lines.append("=" * 60)
        return "\n".join(lines)
