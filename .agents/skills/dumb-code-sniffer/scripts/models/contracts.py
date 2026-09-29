# SPDX-License-Identifier: Apache-2.0
"""Immutable Pydantic data contracts for dumb-code-sniffer."""

from enum import StrEnum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, SecretStr, computed_field, field_validator, model_validator


class SymbolKind(StrEnum):
    """Normalized AST declaration and symbol kinds."""

    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"
    STRUCT = "struct"
    ENUM = "enum"
    INTERFACE = "interface"
    TRAIT = "trait"
    TYPE_ALIAS = "type_alias"
    CONSTANT = "constant"
    MODULE = "module"
    UNKNOWN = "unknown"

    @classmethod
    def from_str(cls, val: Any) -> "SymbolKind":
        if isinstance(val, cls):
            return val
        if isinstance(val, str):
            raw = val.lower().strip()
            try:
                return cls(raw)
            except ValueError:
                pass
            return _AST_NODE_TO_SYMBOL_KIND.get(raw, cls.UNKNOWN)
        return cls.UNKNOWN

    @property
    def is_record_or_type(self) -> bool:
        """Return True if this symbol represents a composite data type or record."""
        return self in {
            SymbolKind.STRUCT,
            SymbolKind.CLASS,
            SymbolKind.INTERFACE,
            SymbolKind.ENUM,
            SymbolKind.TYPE_ALIAS,
        }


_AST_NODE_TO_SYMBOL_KIND: dict[str, SymbolKind] = {
    "function_definition": SymbolKind.FUNCTION,
    "function_item": SymbolKind.FUNCTION,
    "method_definition": SymbolKind.METHOD,
    "class_definition": SymbolKind.CLASS,
    "class_specifier": SymbolKind.CLASS,
    "class_declaration": SymbolKind.CLASS,
    "struct_item": SymbolKind.STRUCT,
    "struct_specifier": SymbolKind.STRUCT,
    "enum_item": SymbolKind.ENUM,
    "enum_specifier": SymbolKind.ENUM,
    "trait_item": SymbolKind.TRAIT,
    "impl_item": SymbolKind.INTERFACE,
    "interface_declaration": SymbolKind.INTERFACE,
    "type_item": SymbolKind.TYPE_ALIAS,
    "type_alias_declaration": SymbolKind.TYPE_ALIAS,
    "type_alias": SymbolKind.TYPE_ALIAS,
    "const_item": SymbolKind.CONSTANT,
    "constant_declaration": SymbolKind.CONSTANT,
}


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
            except ValueError:
                return cls.OPENAI
        return cls.OPENAI


class Severity(StrEnum):
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    INFO = "INFO"


class MatchAnchor(BaseModel):
    """Exact physical location of an AST code slice within a source file."""

    file_path: str = Field(description="Relative or absolute path to the source file")
    language: str = Field(description="Programming language identifier (e.g. rust, python)")
    start_line: int = Field(ge=1, description="1-based starting line number")
    end_line: int = Field(ge=1, description="1-based ending line number")
    start_byte: int = Field(ge=0, description="0-based absolute start byte offset")
    end_byte: int = Field(ge=0, description="0-based absolute end byte offset")

    model_config = ConfigDict(frozen=True)

    @property
    def byte_span(self) -> int:
        return self.end_byte - self.start_byte


class DumbFinding(BaseModel):
    """An individual structural code smell or anti-pattern finding."""

    finding_id: str = Field(default_factory=lambda: str(uuid4())[:8], description="Unique identifier for the finding")
    dumb_title: str = Field(description="Standardized classification/title of the smell")
    severity: Severity = Field(default=Severity.WARNING, description="Severity level")
    anchor: MatchAnchor = Field(description="Exact physical code location")
    culprit_code: str = Field(description="Exact problematic code snippet")
    violation_explanation: str = Field(description="Rigorous technical justification of architectural violation")
    recommended_direction: str = Field(description="Recommended domain-standard refactoring direction")

    model_config = ConfigDict(frozen=True)


class DumbReport(BaseModel):
    """Audit outcome for a single AST code chunk, returned by DumbCodeSnifferAgent."""

    chunk_id: str = Field(description="Identifier of the audited slice")
    findings: List[DumbFinding] = Field(
        default_factory=list,
        description="Comprehensive, exhaustive list of ALL architectural violations, code smells, and anti-patterns detected. Must include every single violation in the slice.",
    )

    model_config = ConfigDict(frozen=True, extra="ignore")

    @property
    def has_dumb_code(self) -> bool:
        """Derived dynamically from findings count (SSOT)."""
        return len(self.findings) > 0


class CodeSpan(BaseModel):
    """Strongly-typed source file line span with invariant validation."""

    file_path: str = Field(description="Target file path")
    start_line: int = Field(ge=1, description="1-based starting line")
    end_line: int = Field(ge=1, description="1-based ending line")

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="after")
    def validate_span(self) -> "CodeSpan":
        if self.start_line > self.end_line:
            raise ValueError(f"Invalid CodeSpan: start_line ({self.start_line}) > end_line ({self.end_line})")
        return self


class SymbolResult(BaseModel):
    """Strongly-typed domain symbol search result."""

    name: str = Field(description="Symbol identifier")
    kind: SymbolKind = Field(description="AST node kind (function, class, struct, etc.)")
    file_path: str = Field(description="Source file path")
    start_line: int = Field(default=1, ge=1, description="Starting line number")
    end_line: int = Field(default=1, ge=1, description="Ending line number")
    lines: str = Field(default="", description="Line range (e.g. '10-25')")
    span: Optional[CodeSpan] = Field(default=None, description="Structured source coordinate span")
    definition_snippet: Optional[str] = Field(default=None, description="Full source definition snippet if resolved")

    model_config = ConfigDict(frozen=True)

    @field_validator("kind", mode="before")
    @classmethod
    def _validate_kind(cls, v: Any) -> SymbolKind:
        return SymbolKind.from_str(v)

    @model_validator(mode="after")
    def _populate_coordinates(self) -> "SymbolResult":
        if self.span is None and self.file_path:
            object.__setattr__(self, "span", CodeSpan(file_path=self.file_path, start_line=self.start_line, end_line=self.end_line))
        if not self.lines:
            object.__setattr__(self, "lines", f"{self.start_line}-{self.end_line}")
        return self


class FileOutlineElement(BaseModel):
    """Strongly-typed structural outline element of a source file."""

    name: str = Field(description="Declaration name")
    kind: SymbolKind = Field(description="AST node kind")
    start_line: int = Field(default=1, ge=1, description="Starting line number")
    end_line: int = Field(default=1, ge=1, description="Ending line number")
    lines: str = Field(default="", description="Line range (e.g. '10-25')")
    span: Optional[CodeSpan] = Field(default=None, description="Structured source coordinate span")

    model_config = ConfigDict(frozen=True)

    @field_validator("kind", mode="before")
    @classmethod
    def _validate_kind(cls, v: Any) -> SymbolKind:
        return SymbolKind.from_str(v)

    @model_validator(mode="after")
    def _populate_coordinates(self) -> "FileOutlineElement":
        if not self.lines:
            object.__setattr__(self, "lines", f"{self.start_line}-{self.end_line}")
        return self


class SymbolDefinition(BaseModel):
    """Rich domain symbol definition preserving full architectural metadata."""

    name: str = Field(description="Symbol identifier")
    kind: SymbolKind = Field(description="Declaration kind")
    file_path: str = Field(description="Source file path")
    start_line: int = Field(default=1, ge=1, description="Starting line number")
    end_line: int = Field(default=1, ge=1, description="Ending line number")
    lines: str = Field(default="", description="Line range")
    span: Optional[CodeSpan] = Field(default=None, description="Structured source coordinate span")
    definition_code: str = Field(description="Complete source code snippet of the declaration")

    model_config = ConfigDict(frozen=True)

    @field_validator("kind", mode="before")
    @classmethod
    def _validate_kind(cls, v: Any) -> SymbolKind:
        return SymbolKind.from_str(v)

    @model_validator(mode="after")
    def _populate_coordinates(self) -> "SymbolDefinition":
        if self.span is None and self.file_path:
            object.__setattr__(self, "span", CodeSpan(file_path=self.file_path, start_line=self.start_line, end_line=self.end_line))
        if not self.lines:
            object.__setattr__(self, "lines", f"{self.start_line}-{self.end_line}")
        return self


class ResolvedDependency(BaseModel):
    """External symbol definition cross-referenced across files."""

    symbol_name: str = Field(description="Name of the referenced external symbol")
    kind: SymbolKind = Field(description="Declaration kind (struct, enum, function, class, etc.)")
    file_path: str = Field(description="Source file path where the symbol is declared")
    definition_code: str = Field(description="Complete source code snippet of the declaration")

    model_config = ConfigDict(frozen=True)

    @field_validator("kind", mode="before")
    @classmethod
    def _validate_kind(cls, v: Any) -> SymbolKind:
        return SymbolKind.from_str(v)


class SnifferConfig(BaseModel):
    """Strongly-typed configuration for LLM connection and concurrency."""

    provider: LLMProvider = Field(default=LLMProvider.OPENAI, description="LLM provider protocol")
    api_base: str = Field(default="https://voidrobot.asuscomm.com/v1", description="OpenAI-compatible API base URL")
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""), description="Authentication secret")
    chat_model: str = Field(default="qwen3.6-35b-a3b", description="Model identifier for chat / CodeAct")
    thinking_model: str = Field(default="qwen3.6-35b-a3b-think", description="Thinking model identifier")
    max_concurrency: int = Field(default=1, ge=1, le=16, description="Async worker semaphore limit")
    connect_timeout: float = Field(default=10.0, ge=1.0, description="NOOA HttpConfig TCP handshake timeout in seconds")
    read_timeout: float = Field(default=180.0, ge=1.0, description="NOOA HttpConfig per-byte gap read timeout in seconds")
    request_timeout: float = Field(default=180.0, ge=5.0, description="Fallback HTTP request timeout in seconds")
    base_timeout: float = Field(default=30.0, ge=5.0, description="Base network and queue buffer in seconds")
    min_timeout: float = Field(default=60.0, ge=10.0, description="Clamped minimum timeout in seconds")
    max_timeout: float = Field(default=600.0, ge=30.0, description="Clamped maximum timeout in seconds")
    prefill_tokens_per_sec: float = Field(default=150.0, ge=10.0, description="Estimated prompt prefill rate")
    decode_tokens_per_sec: float = Field(default=15.0, ge=1.0, description="Estimated token generation rate")
    max_output_tokens: int = Field(default=2048, ge=128, le=8192, description="Max generated tokens limit")
    target_chunk_lines: int = Field(
        default=500,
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

    model_config = ConfigDict(frozen=True)


class PatchDecision(StrEnum):
    APPLIED = "APPLIED"
    ACCEPTED_DEBT = "ACCEPTED_DEBT"
    FALSE_POSITIVE = "FALSE_POSITIVE"


class VerificationStatus(StrEnum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class PatchDecisionItem(BaseModel):
    """1:1 Audit Decision Record item corresponding to each reported DumbFinding."""

    finding_id: str = Field(description="Matching finding ID")
    decision: PatchDecision = Field(description="Evaluation verdict")
    justification: str = Field(description="Mandatory technical justification for the verdict")
    patch_diff: Optional[str] = Field(default=None, description="Applied git diff if APPLIED")
    verification_status: VerificationStatus = Field(default=VerificationStatus.SKIPPED)

    model_config = ConfigDict(frozen=True)


class AuditDecisionRecord(BaseModel):
    """Comprehensive, tamper-proof decision manifest for all findings."""

    manifest_id: str = Field(default_factory=lambda: str(uuid4())[:8])
    target_project: str = Field(description="Target repository or module path")
    total_findings: int = Field(ge=0, description="Total count of reported findings")
    decisions: List[PatchDecisionItem] = Field(default_factory=list, description="1:1 decision entries")

    model_config = ConfigDict(frozen=True)

    @computed_field
    @property
    def debt_ratio_percent(self) -> float:
        """Deterministically computed debt ratio without mutating frozen instance."""
        if self.total_findings > 0:
            debt_count = sum(1 for d in self.decisions if d.decision == PatchDecision.ACCEPTED_DEBT)
            return round((debt_count / self.total_findings) * 100.0, 2)
        return 0.0

    @model_validator(mode="after")
    def validate_complete_coverage_and_debt(self) -> "AuditDecisionRecord":
        if len(self.decisions) != self.total_findings:
            raise ValueError(
                f"AuditDecisionRecord violation: total_findings ({self.total_findings}) "
                f"must exactly match decisions count ({len(self.decisions)}). Silent dropping is forbidden."
            )
        return self


class FileAuditReport(BaseModel):
    """Per-file audit report containing all detected findings for that source file."""

    source_file: str = Field(description="Target source file relative or display path")
    language: str = Field(description="Detected language")
    total_chunks: int = Field(ge=0, description="Number of AST chunks inspected for this file")
    total_findings: int = Field(ge=0, description="Total detected code smell findings")
    has_dumb_code: bool = Field(description="True if any findings were reported")
    findings: List[DumbFinding] = Field(default_factory=list, description="List of findings in this file")

    model_config = ConfigDict(frozen=True)


class FileSummaryEntry(BaseModel):
    """Metadata summary for a single audited file in the manifest."""

    findings_count: int = Field(ge=0, description="Number of findings in this file")
    has_dumb_code: bool = Field(description="True if any findings were reported")
    report_path: str = Field(description="Relative path to file's detailed JSON report")

    model_config = ConfigDict(frozen=True)


class AuditSummaryManifest(BaseModel):
    """Top-level lightweight manifest summarizing audit results across all files."""

    target: str = Field(description="Target directory or file path audited")
    total_files: int = Field(ge=0, description="Total number of scanned source files")
    total_chunks: int = Field(ge=0, description="Total number of AST slices evaluated")
    total_findings: int = Field(ge=0, description="Total count of dumb code findings across all files")
    dry_run: bool = Field(description="Whether this was a dry-run execution")
    files: Dict[str, FileSummaryEntry] = Field(
        default_factory=dict,
        description="Mapping of file relative path to summary entry",
    )

    model_config = ConfigDict(frozen=True)

