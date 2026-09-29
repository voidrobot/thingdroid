#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CLI runner and pipeline orchestrator for dumb-code-sniffer."""

import argparse
import asyncio
from collections import defaultdict
from enum import Enum, StrEnum
import hashlib
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Sequence

# Enforce line buffering across all output streams to prevent silent pipe buffering
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

logger = logging.getLogger(__name__)

# Add parent directory to path to enable package execution
_SCRIPT_DIR = Path(__file__).resolve().parent
_PACKAGE_ROOT = _SCRIPT_DIR.parent
if str(_SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR.parent))


class AuditCommand(StrEnum):
    """Supported CLI subcommands."""

    SLICE = "slice"
    INDEX = "index"
    AUDIT = "audit"
    CHECKLIST = "checklist"


def positive_int(value: str) -> int:
    """Validate that CLI input is a strictly positive integer."""
    try:
        ivalue = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid integer value: {value}") from e
    if ivalue <= 0:
        raise argparse.ArgumentTypeError(f"Value must be strictly positive (> 0), got {ivalue}")
    return ivalue

from scripts.agent.skill import DumbCodeSnifferSkill
from scripts.agent.sniffer import DumbCodeSnifferAgent, load_sniffer_config
from scripts.engine.deatomizer import AstDeatomizer
from scripts.engine.indexer import TreeSitterEngine
from scripts.engine.registry import detect_language_by_path
from scripts.engine.slicer import TreeSitterSlicer
from scripts.models.contracts import (
    AuditDecisionRecord,
    AuditSummaryManifest,
    DumbFinding,
    DumbReport,
    FileAuditReport,
    FileSummaryEntry,
    MatchAnchor,
    PatchDecision,
    PatchDecisionItem,
    ResolvedDependency,
    Severity,
    SnifferConfig,
    VerificationStatus,
)

DEFAULT_IGNORE_DIRS = {
    ".git",
    ".cache",
    ".venv",
    "target",
    "build",
    "install",
    "node_modules",
    "__pycache__",
    "tests",
    "test_fixtures",
}

GENERIC_CONTAINER_DIRS = frozenset({"scripts", "src", "lib", "source"})


def scan_source_files(target_path: Path, ignore_dirs: Optional[Sequence[str]] = None) -> List[Path]:
    """Recursively scan source files excluding build and test artifacts."""
    target_resolved = target_path.resolve()
    if target_resolved.is_file():
        return [target_resolved] if detect_language_by_path(target_resolved) is not None else []

    excluded_dirs = set(DEFAULT_IGNORE_DIRS)
    if ignore_dirs:
        excluded_dirs.update(ignore_dirs)

    found: List[Path] = []
    for item in target_resolved.rglob("*"):
        if not item.is_file():
            continue
        # Check if any parent part is in ignore set
        parts = item.relative_to(target_resolved).parts
        if any(part in excluded_dirs for part in parts[:-1]):
            continue
        if detect_language_by_path(item) is not None:
            found.append(item)
    return sorted(found)


def _format_dependency_header(deps: List[ResolvedDependency]) -> str:
    """Format resolved cross-file symbols into architectural context."""
    if not deps:
        return ""
    return (
        "[Cross-File Dependency Definitions]\n"
        + "\n\n".join(
            f"// From {Path(d.file_path).name} ({d.kind} {d.symbol_name}):\n{d.definition_code.strip()}"
            for d in deps
        )
    )


def _compute_relative_path(target_base: Path, file_path: Path) -> Path:
    """Safely compute relative path from base target without throwing ValueError."""
    target_resolved = target_base.resolve()
    file_resolved = file_path.resolve()
    if target_resolved.is_dir():
        try:
            return file_resolved.relative_to(target_resolved)
        except ValueError:
            return Path(file_resolved.name)
    return Path(file_resolved.name)


def _clean_output_directory(base_out: Path) -> None:
    """Purge stale mirrored reports and legacy artifacts before writing fresh reports."""
    reports_dir = base_out / "reports"
    if reports_dir.exists():
        shutil.rmtree(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    legacy_file = base_out / "audit_report.json"
    if legacy_file.is_file():
        legacy_file.unlink()


def run_slice(target_file: Path, chunk_lines: Optional[int] = None) -> int:
    """Slice a file and verify zero-drift byte accuracy."""
    cfg = load_sniffer_config()
    target_lines = chunk_lines if chunk_lines is not None else cfg.target_chunk_lines
    slicer = TreeSitterSlicer()
    slices = slicer.slice_file(target_file, target_chunk_lines=target_lines)
    print(f"[*] Slicing {target_file} (target_lines={target_lines}) -> {len(slices)} AST chunks found:")

    raw_bytes = target_file.read_bytes()
    drift_errors = 0

    for idx, (anchor, text) in enumerate(slices, 1):
        # Zero-drift mathematical proof check
        extracted_bytes = raw_bytes[anchor.start_byte : anchor.end_byte]
        re_decoded = extracted_bytes.decode("utf-8", errors="surrogateescape")
        is_exact = re_decoded == text
        status = "EXACT (Zero Drift)" if is_exact else "DRIFT ERROR"

        if not is_exact:
            drift_errors += 1

        print(
            f"  [{idx:02d}] {anchor.language.upper()} lines {anchor.start_line}-{anchor.end_line} "
            f"bytes ({anchor.start_byte}..{anchor.end_byte}, len={anchor.byte_span}) -> {status}"
        )

    if drift_errors > 0:
        print(f"[!] Error: {drift_errors} slices failed zero-drift verification!")
        return 1

    print(f"[+] All {len(slices)} slices verified with 100% byte accuracy.")
    return 0


def run_index(target_dir: Path, ignore_dirs: Optional[Sequence[str]] = None) -> int:
    """Build in-memory symbol table and print high-level outline."""
    files = scan_source_files(target_dir, ignore_dirs=ignore_dirs)
    print(f"[*] Scanning {target_dir} -> {len(files)} candidate source files.")

    engine = TreeSitterEngine()
    engine.build_index(files)

    total_symbols = sum(len(syms) for syms in engine._symbols.values())
    print(f"[+] Successfully indexed {len(files)} files, {total_symbols} unique symbols.")

    # Show top 10 indexed symbols as sample
    sample_symbols = list(engine._symbols.items())[:10]
    for name, locs in sample_symbols:
        locations_str = ", ".join(f"{Path(loc.file_path).name}:{loc.start_line}" for loc in locs[:2])
        print(f"  • {name} ({locs[0].kind}) -> {locations_str}")

    return 0


async def _audit_worker(
    sem: asyncio.Semaphore,
    anchor: MatchAnchor,
    code_slice: str,
    resolved_dependencies: str,
    dry_run: bool,
    cfg: Optional[SnifferConfig] = None,
    timeout: Optional[float] = None,
    cache_dir: Optional[Path] = None,
) -> DumbReport:
    """Audit single slice under concurrency limit with PredictStrategy and NOOA native HttpConfig."""
    if dry_run:
        return DumbReport(
            chunk_id=f"{Path(anchor.file_path).name}:{anchor.start_line}",
            has_dumb_code=False,
            findings=[],
        )

    # Check incremental chunk cache
    cache_file: Optional[Path] = None
    if cache_dir:
        chunk_hash = hashlib.sha256(
            f"{anchor.file_path}:{anchor.start_byte}:{anchor.end_byte}:{code_slice}".encode("utf-8")
        ).hexdigest()[:16]
        cache_file = cache_dir / f"{Path(anchor.file_path).stem}_{anchor.start_line}_{chunk_hash}.json"
        if cache_file.is_file():
            try:
                return DumbReport.model_validate_json(cache_file.read_text(encoding="utf-8"))
            except Exception:
                pass

    async with sem:
        try:
            agent = DumbCodeSnifferAgent(cfg=cfg, timeout=timeout)
            rep = await agent.audit_code_slice(
                code_slice=code_slice,
                anchor=anchor,
                resolved_dependencies=resolved_dependencies,
            )
            if cache_file:
                try:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_text(rep.model_dump_json(indent=2), encoding="utf-8")
                except Exception as ex:
                    logger.debug("Failed to write chunk cache %s: %s", cache_file, ex)
            return rep
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("Audit worker failed for %s:%d: %s", anchor.file_path, anchor.start_line, e, exc_info=True)
            return DumbReport(
                chunk_id=f"{Path(anchor.file_path).name}:{anchor.start_line}",
                has_dumb_code=True,
                findings=[
                    DumbFinding(
                        finding_id="AUDIT_WORKER_FAILURE",
                        dumb_title="Audit Worker Processing Failure",
                        severity=Severity.WARNING,
                        anchor=anchor,
                        culprit_code=code_slice[:120].strip(),
                        violation_explanation=f"LLM audit execution failed: {type(e).__name__}: {e}",
                        recommended_direction="Verify endpoint connectivity, model availability, or request timeout settings.",
                    )
                ],
            )


class AuditProgressTracker:
    """Thread/task-safe progress tracker for async audit execution."""

    def __init__(self, total_chunks: int, target_path: Path, progress_file: Optional[Path] = None) -> None:
        self.total_chunks = total_chunks
        self.target_path = target_path
        self.progress_file = progress_file
        self._completed = 0
        self._lock = asyncio.Lock()

    async def record_completion(self, anchor: MatchAnchor, findings_count: int) -> None:
        async with self._lock:
            self._completed += 1
            pct = int((self._completed / self.total_chunks) * 100) if self.total_chunks > 0 else 100
            rel_display = _compute_relative_path(self.target_path, Path(anchor.file_path))
            print(
                f"[*] Progress: [{self._completed}/{self.total_chunks} ({pct}%)] "
                f"Audited {rel_display}:{anchor.start_line} (findings: {findings_count})",
                flush=True,
            )
            if self.progress_file:
                try:
                    payload = {
                        "completed_chunks": self._completed,
                        "total_chunks": self.total_chunks,
                        "percent": pct,
                        "last_file": rel_display.as_posix(),
                        "last_line": anchor.start_line,
                    }
                    self.progress_file.parent.mkdir(parents=True, exist_ok=True)
                    self.progress_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                except Exception:
                    pass


async def run_audit_async(
    target_path: Path,
    dry_run: bool,
    output_dir: Optional[Path] = None,
    chunk_lines: Optional[int] = None,
    ignore_dirs: Optional[Sequence[str]] = None,
) -> int:
    """Run high-performance audit pipeline with cross-file dependency pre-fetching."""
    files = scan_source_files(target_path, ignore_dirs=ignore_dirs)
    if not files:
        print(f"[!] No valid source files discovered under {target_path}")
        return 1

    config = load_sniffer_config()
    target_lines = chunk_lines if chunk_lines is not None else config.target_chunk_lines

    print(
        f"[*] Initializing dumb-code-sniffer pipeline on {len(files)} files "
        f"(dry_run={dry_run}, chunk_lines={target_lines})..."
    )

    # 1. Build CST-free Symbol Engine & File Cache
    engine = TreeSitterEngine()
    engine.build_index(files)

    # 2. Slice all files into AST bin-packed bounded chunks
    slicer = TreeSitterSlicer()
    all_slices: List[tuple[MatchAnchor, str]] = []
    for f in files:
        file_slices = slicer.slice_file(f, target_chunk_lines=target_lines)
        all_slices.extend(file_slices)

    print(f"[*] Extracted {len(all_slices)} AST bin-packed code slices across {len(files)} files.")

    # 3. Clean output directory ahead of time to eliminate stale cache exposure
    base_out = output_dir or derive_default_output_dir(target_path)
    _clean_output_directory(base_out)
    chunks_cache_dir = base_out / ".chunks"

    # 4. Setup concurrency pool and resolve cross-file dependencies
    concurrency = config.max_concurrency
    sem = asyncio.Semaphore(concurrency)
    progress_file = base_out / ".progress.json"
    tracker = AuditProgressTracker(total_chunks=len(all_slices), target_path=target_path, progress_file=progress_file)

    async def _audit_with_progress(
        anchor: MatchAnchor,
        code_slice: str,
        resolved_dependencies: str,
        dry_run: bool,
    ) -> DumbReport:
        rep = await _audit_worker(
            sem=sem,
            anchor=anchor,
            code_slice=code_slice,
            resolved_dependencies=resolved_dependencies,
            dry_run=dry_run,
            cfg=config,
            cache_dir=chunks_cache_dir,
        )
        await tracker.record_completion(anchor, len(rep.findings))
        return rep

    tasks = []
    total_resolved_deps_count = 0

    for anchor, slice_text in all_slices:
        deps = engine.resolve_chunk_dependencies(anchor.file_path, slice_text, anchor.language)
        total_resolved_deps_count += len(deps)
        deps_header = _format_dependency_header(deps)

        tasks.append(
            _audit_with_progress(
                anchor=anchor,
                code_slice=slice_text,
                resolved_dependencies=deps_header,
                dry_run=dry_run,
            )
        )

    print(
        f"[*] Pre-resolved {total_resolved_deps_count} cross-file dependencies across {len(all_slices)} chunks."
    )
    print(f"[*] Auditing {len(all_slices)} chunks (concurrency={concurrency}, strategy=PredictStrategy)...")

    reports: List[DumbReport] = await asyncio.gather(*tasks)

    # 5. Group reports by source file
    target_resolved = target_path.resolve()
    file_to_slices: dict[Path, list[tuple[MatchAnchor, str, DumbReport]]] = {}
    for (anchor, slice_text), report in zip(all_slices, reports):
        p = Path(anchor.file_path).resolve()
        file_to_slices.setdefault(p, []).append((anchor, slice_text, report))

    # 6. Build mirrored per-file reports and lightweight summary manifest
    reports_dir = base_out / "reports"
    manifest_files: dict[str, FileSummaryEntry] = {}
    total_findings_count = 0

    for f_path in files:
        resolved_f = f_path.resolve()
        entries = file_to_slices.get(resolved_f, [])
        rel_path = _compute_relative_path(target_path, resolved_f)
        rel_path_str = rel_path.as_posix()
        file_findings: List[DumbFinding] = []
        language = entries[0][0].language if entries else "unknown"

        for _, _, r in entries:
            if r.has_dumb_code:
                file_findings.extend(r.findings)

        # Apply Language-Agnostic AST Record De-atomizer to aggregate multi-field primitive obsession findings
        raw_f_bytes = engine._read_file_bytes(resolved_f)
        deatomizer = AstDeatomizer(engine=engine)
        file_findings = deatomizer.deatomize(file_findings, file_path=resolved_f, raw_bytes=raw_f_bytes)

        findings_count = len(file_findings)
        total_findings_count += findings_count
        has_dumb_code = findings_count > 0

        report_rel_path = f"reports/{rel_path_str}.json"
        file_report = FileAuditReport(
            source_file=rel_path_str,
            language=language,
            total_chunks=len(entries),
            total_findings=findings_count,
            has_dumb_code=has_dumb_code,
            findings=file_findings,
        )

        report_full_path = reports_dir / f"{rel_path_str}.json"
        report_full_path.parent.mkdir(parents=True, exist_ok=True)
        report_full_path.write_text(file_report.model_dump_json(indent=2), encoding="utf-8")

        manifest_files[rel_path_str] = FileSummaryEntry(
            findings_count=findings_count,
            has_dumb_code=has_dumb_code,
            report_path=report_rel_path,
        )

    manifest = AuditSummaryManifest(
        target=target_path.resolve().as_posix(),
        total_files=len(files),
        total_chunks=len(all_slices),
        total_findings=total_findings_count,
        dry_run=dry_run,
        files=manifest_files,
    )

    summary_file = base_out / "summary.json"
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    print(f"\n[+] Audit Complete: {len(all_slices)} chunks across {len(files)} files processed.")
    print(f"    Total Findings: {total_findings_count}")
    print(f"[+] Saved {len(files)} mirrored file reports to: {reports_dir}")
    print(f"[+] Saved summary manifest to: {summary_file}")

    if progress_file.is_file():
        try:
            progress_file.unlink()
        except Exception:
            pass

    return 0


def derive_project_name(target_path: Path) -> str:
    """Derive isolated project directory name similar to sextant."""
    p = target_path.resolve()
    candidate = p.name if p.is_dir() else p.parent.name
    # Fallback upwards if candidate is a generic directory
    if candidate in GENERIC_CONTAINER_DIRS and p.parent != p:
        parent_name = p.parent.name if p.is_dir() else p.parent.parent.name
        if parent_name:
            return parent_name
    return candidate


def derive_default_output_dir(target_path: Path) -> Path:
    """Derive project-scoped output directory: .cache/dumb-code-sniffer/<project_name>."""
    proj_name = derive_project_name(target_path)
    return Path(".cache/dumb-code-sniffer") / proj_name


# Backward compatibility alias
derive_default_output_path = derive_default_output_dir


def run_checklist(target_path: Path, output_path: Optional[Path] = None) -> int:
    """Generate Antigravity-compliant markdown checklist (task.md) from cached summary.json."""
    base_dir = derive_default_output_dir(target_path)
    summary_file = base_dir / "summary.json"
    if not summary_file.is_file():
        logger.error("Summary manifest not found: %s. Run 'run.py audit' first.", summary_file)
        print(f"[!] Error: summary manifest not found at {summary_file}. Please run audit first.", file=sys.stderr)
        return 1

    try:
        manifest = AuditSummaryManifest.model_validate_json(summary_file.read_text(encoding="utf-8"))
    except Exception as e:
        logger.error("Failed to parse summary manifest %s: %s", summary_file, e)
        print(f"[!] Error parsing {summary_file}: {e}", file=sys.stderr)
        return 1

    files_with_findings = {k: v for k, v in manifest.files.items() if v.findings_count > 0}

    # Group files by top-level logical directory or module
    groups = defaultdict(list)
    for rel_path, entry in sorted(manifest.files.items()):
        parts = Path(rel_path).parts
        group_name = parts[0] if len(parts) > 1 else "Root"
        groups[group_name].append((rel_path, entry))

    lines = [
        f"# Task Checklist: {manifest.target} Code Smell Refactoring",
        "",
        "> **Antigravity Task Governance (Single Source of Truth)**",
        "> - Rule 1: Every target file must be adjudicated ([x]). Silent dropping is strictly forbidden.",
        "> - Rule 2: Decisions must be explicitly tagged: `[APPLIED]`, `[ACCEPTED_DEBT]`, or `[FALSE_POSITIVE]` with clear rationale.",
        "> - Rule 3: If ACCEPTED_DEBT ratio exceeds 20%, halt and seek user approval before completion.",
        "",
        "## 📊 Summary & Progress",
        f"- **Audited Path**: `{manifest.target}`",
        f"- **Total Scanned Files**: {manifest.total_files}",
        f"- **Files with Findings**: {len(files_with_findings)}",
        f"- **Total Findings**: {manifest.total_findings}",
        f"- **Progress**: 0 / {len(files_with_findings)} files evaluated (0.0%)",
        "- **Cumulative ADR**: APPLIED: 0 | ACCEPTED_DEBT: 0 (0.0%) | FALSE_POSITIVE: 0",
        "",
        "---",
        "",
        "## 📋 File-by-File Work Orders",
        "",
    ]

    for group_name, file_entries in sorted(groups.items()):
        group_findings = sum(e.findings_count for _, e in file_entries)
        lines.append(f"### [{group_name}] ({len(file_entries)} files, {group_findings} findings)")
        for rel_path, entry in file_entries:
            if entry.findings_count > 0:
                lines.append(f"- [ ] `{rel_path}` (Findings: {entry.findings_count})")
            else:
                lines.append(f"- [x] `{rel_path}` (Clean: 0 findings)")
        lines.append("")

    checklist_content = "\n".join(lines)

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(checklist_content, encoding="utf-8")
        print(f"[+] Successfully generated checklist to: {out}")
    else:
        print(checklist_content)

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="dumb-code-sniffer: Language-Agnostic Static Code Smell Auditor")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # slice command
    slice_parser = subparsers.add_parser("slice", help="Verify AST slicing and byte accuracy on a single file")
    slice_parser.add_argument("--target", type=Path, required=True, help="Target source file")
    slice_parser.add_argument("--chunk-lines", type=positive_int, default=None, help="Target line budget for AST bin-packing")

    # index command
    index_parser = subparsers.add_parser("index", help="Index symbols and test outline on target directory")
    index_parser.add_argument("--target", type=Path, required=True, help="Target project directory")
    index_parser.add_argument(
        "--ignore-dirs",
        nargs="+",
        default=[],
        help="Directory names to exclude from indexing (e.g. --ignore-dirs vendor third_party)",
    )

    # audit command
    audit_parser = subparsers.add_parser("audit", help="Run AST static audit pipeline")
    audit_parser.add_argument("--target", type=Path, required=True, help="Target file or directory")
    audit_parser.add_argument("--dry-run", action="store_true", help="Run AST slicing without invoking remote LLM")
    audit_parser.add_argument("--chunk-lines", type=positive_int, default=None, help="Target line budget for AST bin-packing")
    audit_parser.add_argument(
        "--ignore-dirs",
        nargs="+",
        default=[],
        help="Directory names to exclude from audit (e.g. --ignore-dirs vendor third_party)",
    )
    audit_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save mirrored reports and summary manifest (default: .cache/dumb-code-sniffer/<project_name>)",
    )
    audit_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Alias for --output-dir (supports backward compatibility)",
    )

    # checklist command
    checklist_parser = subparsers.add_parser(
        "checklist",
        help="Generate Antigravity markdown checklist (task.md) from cached summary.json",
    )
    checklist_parser.add_argument("--target", type=Path, required=True, help="Target project directory")
    checklist_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output markdown file path (e.g. task.md). If omitted, prints to stdout.",
    )

    args = parser.parse_args()
    cmd = AuditCommand(args.command)

    match cmd:
        case AuditCommand.SLICE:
            sys.exit(run_slice(args.target, chunk_lines=args.chunk_lines))
        case AuditCommand.INDEX:
            sys.exit(run_index(args.target, ignore_dirs=args.ignore_dirs))
        case AuditCommand.AUDIT:
            raw_out = args.output_dir or args.output
            if raw_out:
                out_dir = raw_out.parent if raw_out.suffix == ".json" else raw_out
            else:
                out_dir = derive_default_output_dir(args.target)

            sys.exit(
                asyncio.run(
                    run_audit_async(
                        args.target,
                        dry_run=args.dry_run,
                        output_dir=out_dir,
                        chunk_lines=args.chunk_lines,
                        ignore_dirs=args.ignore_dirs,
                    )
                )
            )
        case AuditCommand.CHECKLIST:
            sys.exit(run_checklist(args.target, output_path=args.output))


if __name__ == "__main__":
    main()
