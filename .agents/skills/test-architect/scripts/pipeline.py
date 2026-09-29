#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-End Orchestrator Pipeline for test-architect.

Coordinates Preprocessing -> AST Bin-Packing Chunking -> NOOA LLM Test Synthesis
-> Deterministic Injection -> Compiler Gate Verification with Atomic Rollback.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from enum import StrEnum
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from chunker import RustASTChunker
from compiler_gate import CompilerGate
from injector import TestInjector
from models import (
    ArchitectConfig,
    CompilerGateResult,
    FailureCategory,
    PreprocessorResult,
    RustChunk,
    RustTestSuiteBlock,
    TriageItem,
)
from normalizer import NormalizationResult, RustASTNormalizer
from preprocessor import RustASTPreprocessor
from synthesizer import RustTestSynthesizerAgent, get_architect_llm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("test-architect-pipeline")


class PipelinePhase(StrEnum):
    """Supported pipeline execution phases."""

    NORMALIZE = "normalize"
    SYNTHESIZE = "synthesize"
    ALL = "all"


@dataclass(frozen=True)
class PipelineFailure:
    """Strongly-typed synthesis failure record."""

    chunk_id: str
    error: str


def resolve_associated_test_file(source_file: Path, preprocessor_res: PreprocessorResult) -> Path:
    """Canonical association: unit tests are injected directly into the source file inline."""
    return source_file.resolve()


def isolate_and_triage_tests(
    test_file: Path,
    suite: RustTestSuiteBlock,
    injector: TestInjector,
    gate: CompilerGate,
    target_path: Path,
) -> Tuple[int, List[TriageItem]]:
    """Isolates each test function individually to commit passing tests and triage failing ones.

    Ensures zero collateral damage: passing tests in a failing batch are safely rescued and committed,
    while failing tests are classified and preserved in the structured triage backlog.
    """
    committed = 0
    triage_items: List[TriageItem] = []
    try:
        rel_file = str(test_file.relative_to(target_path))
    except Exception:
        rel_file = test_file.name

    for test_fn in suite.tests:
        single_suite = RustTestSuiteBlock(
            tests=[test_fn],
            required_imports=suite.required_imports,
        )

        # 1. Semantic gate check on single test
        sem_ok, sem_reason = gate.verify_semantic(single_suite)
        if not sem_ok:
            triage_items.append(
                TriageItem(
                    file_path=rel_file,
                    target_fn=test_fn.target_fn or "unknown",
                    test_fn_name=test_fn.test_fn_name,
                    test_code=test_fn.test_code,
                    failure_category=FailureCategory.SEMANTIC_GATE_REJECTED,
                    diagnostic=sem_reason,
                    salvageable_hint="Stubbed or empty test with 0 assertions. Needs real assertion.",
                )
            )
            continue

        # 2. Stage single test and verify
        staged = injector.stage_tests(test_file, single_suite)
        single_gate_res: CompilerGateResult = gate.verify_and_resolve(
            staged=staged,
            target_dir=test_file.parent,
        )

        if single_gate_res.success:
            committed += single_gate_res.injected_count
            logger.info("  [+] Isolated test PASSED and committed: %s in %s", test_fn.test_fn_name, test_file.name)
        else:
            combined_output = (single_gate_res.stdout + " " + single_gate_res.stderr).lower()
            is_assert_fail = "assertion failed" in combined_output or "panicked at" in combined_output

            if is_assert_fail:
                cat = FailureCategory.ASSERTION_FAILURE
                hint = "Runtime assertion mismatch (expected != actual). Compare against implementation formula."
            elif single_gate_res.exit_code == -1:
                cat = FailureCategory.TIMEOUT
                hint = "Compiler or execution timed out."
            else:
                cat = FailureCategory.COMPILATION_ERROR
                hint = "Compiler error. Verify types, parameters, or private visibility."

            err_text = single_gate_res.stderr or single_gate_res.stdout
            triage_items.append(
                TriageItem(
                    file_path=rel_file,
                    target_fn=test_fn.target_fn or "unknown",
                    test_fn_name=test_fn.test_fn_name,
                    test_code=test_fn.test_code,
                    failure_category=cat,
                    diagnostic=err_text.strip()[:1000],
                    salvageable_hint=hint,
                )
            )
            logger.info("  [-] Isolated test failed (%s): %s", cat.value, test_fn.test_fn_name)

    return committed, triage_items


async def run_pipeline(
    target_path: Path,
    phase: PipelinePhase | str = PipelinePhase.ALL,
    test_cmd: Optional[str] = None,
    build_cmd: Optional[str] = None,
    chunk_lines: int = 1000,
    dry_run: bool = False,
    max_chunks: Optional[int] = None,
    config_path: Optional[Path] = None,
    start_chunk: int = 1,
) -> int:
    """Execute the test-architect pipeline supporting Inline Synthesis and Verification."""
    target_path = target_path.resolve()
    active_phase = PipelinePhase(str(phase).lower()) if isinstance(phase, str) else phase
    logger.info("Initializing Test-Architect Pipeline on: %s (Phase: %s)", target_path, active_phase.value)

    # -------------------------------------------------------------
    # Phase 1: Pure Non-Destructive Static Preprocessing (Zero LLM)
    # -------------------------------------------------------------
    if active_phase in (PipelinePhase.NORMALIZE, PipelinePhase.ALL):
        logger.info("--- [Phase 1] Starting Non-Destructive AST Preprocessing ---")
        preprocessor = RustASTPreprocessor()
        pre_result = preprocessor.process_target(target_path)
        logger.info(
            "Phase 1 AST Discovery complete: %d covered functions, %d candidate production functions.",
            len(pre_result.covered_functions),
            len(pre_result.candidate_functions),
        )

        if phase == "normalize":
            print(pre_result.format_summary())
            return 0

    # -------------------------------------------------------------
    # Phase 2: Creative LLM Test Synthesis (NOOA PredictStrategy)
    # -------------------------------------------------------------
    logger.info("--- [Phase 2] Starting Creative LLM Test Synthesis ---")
    if "pre_result" not in locals():
        preprocessor = RustASTPreprocessor()
        pre_result = preprocessor.process_target(target_path)

    if not pre_result.candidate_functions:
        logger.info("No candidate production functions found for test synthesis.")
        return 0

    # 2. Chunking Phase: Slicing into ~1,000 line AST-bounded chunks
    chunker = RustASTChunker()
    covered_set: Set[str] = set(pre_result.covered_functions)

    # Find unique source files from candidate functions
    source_files = sorted(list({Path(s.source_file) for s in pre_result.candidate_functions}))
    all_chunks: List[RustChunk] = []

    for src in source_files:
        test_file = resolve_associated_test_file(src, pre_result)
        chunks = chunker.chunk_file(
            file_path=src,
            target_chunk_lines=chunk_lines,
            candidate_functions=pre_result.candidate_functions,
            covered_functions=covered_set,
            associated_test_file=str(test_file),
        )
        for c in chunks:
            # Filter out non-testable entrypoint functions like 'main'
            valid_targets = [f for f in c.target_functions if f != "main"]
            if valid_targets:
                all_chunks.append(c.model_copy(update={"target_functions": valid_targets}))

    logger.info("AST Chunking complete: Generated %d chunks containing candidate functions", len(all_chunks))

    if max_chunks is not None and max_chunks > 0:
        all_chunks = all_chunks[:max_chunks]
        logger.info("Constrained to first %d chunks via --max-chunks", len(all_chunks))

    # Print summary of chunks
    print("\n" + "=" * 65)
    print(" Test-Architect: AST Chunk & Synthesis Plan")
    print("=" * 65)
    total_target_fns = sum(len(c.target_functions) for c in all_chunks)
    print(f"Total Target Functions to Synthesize: {total_target_fns}")
    print(f"Total AST Chunks:                     {len(all_chunks)}")
    for idx, c in enumerate(all_chunks, 1):
        try:
            rel_src = Path(c.file_path).relative_to(target_path)
        except Exception:
            rel_src = Path(c.file_path).name
        try:
            rel_test = Path(c.associated_test_file).relative_to(target_path)
        except Exception:
            rel_test = Path(c.associated_test_file).name if c.associated_test_file else "unknown"
        print(f" Chunk #{idx}: {rel_src} (lines {c.start_line}-{c.end_line}) -> {rel_test}")
        print(f"   Target Functions: {', '.join(c.target_functions)}")
    print("=" * 65 + "\n")

    if dry_run:
        logger.info("[Dry Run] Skipping LLM synthesis, injection, and compilation.")
        return 0

    # 3. LLM Configuration & Synthesis Setup
    cfg = ArchitectConfig.load(config_path)
    logger.info(
        "Loaded ArchitectConfig: model=%s, api_base=%s, concurrency=%d",
        cfg.chat_model,
        cfg.api_base,
        cfg.max_concurrency,
    )

    injector = TestInjector()
    gate = CompilerGate(test_cmd=test_cmd, build_cmd=build_cmd)

    total_synthesized = 0
    total_committed = 0
    total_rolled_back = 0
    all_triage_items: List[TriageItem] = []
    failures: List[PipelineFailure] = []

    # 4. Processing Chunks Sequentially with Compiler Gate
    for idx, chunk in enumerate(all_chunks, 1):
        if idx < start_chunk:
            continue
        target_fns = chunk.target_functions
        batch_size = cfg.target_batch_size
        sub_batches = [
            target_fns[i : i + batch_size]
            for i in range(0, len(target_fns), batch_size)
        ]

        logger.info(
            "[%d/%d] Processing chunk (%s, lines %d-%d, %d targets in %d sub-batches)...",
            idx,
            len(all_chunks),
            Path(chunk.file_path).name,
            chunk.start_line,
            chunk.end_line,
            len(target_fns),
            len(sub_batches),
        )

        # Retrieve enriched module context if available
        mod_ctx = pre_result.module_contexts.get(str(chunk.file_path)) or pre_result.module_contexts.get(
            str(Path(chunk.file_path).resolve())
        )

        for b_idx, batch_targets in enumerate(sub_batches, 1):
            agent = RustTestSynthesizerAgent(cfg=cfg)

            logger.info(
                "[%d/%d][Batch %d/%d] Synthesizing tests (%s, targets: %s)...",
                idx,
                len(all_chunks),
                b_idx,
                len(sub_batches),
                Path(chunk.file_path).name,
                batch_targets,
            )

            try:
                suite: RustTestSuiteBlock = await agent.synthesize_tests(
                    code_context=chunk.code,
                    target_functions=batch_targets,
                    parent_mod_name="super",
                    module_context=mod_ctx,
                )
            except Exception as e:
                logger.error("LLM synthesis failed for chunk #%d batch #%d: %s", idx, b_idx, e)
                failures.append(PipelineFailure(chunk_id=f"{idx}.{b_idx}", error=str(e)))
                continue

            if not suite or not suite.tests:
                logger.warning("No tests produced by LLM for chunk #%d batch #%d", idx, b_idx)
                continue

            total_synthesized += len(suite.tests)
            logger.info("Generated %d candidate tests. Staging into %s...", len(suite.tests), chunk.associated_test_file)

            test_file = Path(chunk.associated_test_file)

            # Compiler Gate Validation & NOOA Self-Repair Loop
            max_repair_attempts = 2
            repair_attempt = 0
            current_suite = suite

            while True:
                # 1. Semantic Assertion Gate (Zero-LLM AST Assertion Density Check)
                sem_ok, sem_reason = gate.verify_semantic(current_suite)
                if not sem_ok:
                    logger.warning("Semantic Gate FAILED on %s: %s", test_file.name, sem_reason)
                    if repair_attempt < max_repair_attempts:
                        repair_attempt += 1
                        repair_agent = RustTestSynthesizerAgent(cfg=cfg)
                        logger.info(
                            "Triggering NOOA Self-Repair (%d/%d) on %s for semantic assertion failure...",
                            repair_attempt,
                            max_repair_attempts,
                            test_file.name,
                        )
                        try:
                            repaired_suite = await repair_agent.repair_tests(
                                code_context=chunk.code,
                                broken_suite=current_suite,
                                compiler_errors=f"Semantic Verification Failure: {sem_reason}. Every test must contain executable assertions!",
                                parent_mod_name="super",
                            )
                            if repaired_suite and repaired_suite.tests:
                                current_suite = repaired_suite
                                continue
                        except Exception as repair_err:
                            logger.warning("NOOA Self-Repair attempt #%d failed: %s", repair_attempt, repair_err)

                    # When semantic repairs exhausted, isolate and triage
                    logger.info("Semantic repairs exhausted. Isolating individual tests for %s...", test_file.name)
                    iso_committed, iso_triage = isolate_and_triage_tests(
                        test_file=test_file,
                        suite=current_suite,
                        injector=injector,
                        gate=gate,
                        target_path=target_path,
                    )
                    total_committed += iso_committed
                    total_rolled_back += (len(current_suite.tests) - iso_committed)
                    all_triage_items.extend(iso_triage)
                    failures.append({
                        "chunk": f"{idx}.{b_idx}",
                        "file": test_file.name,
                        "error": sem_reason,
                    })
                    break

                # 2. Stage inline tests into source file
                staged = injector.stage_tests(test_file, current_suite)
                gate_res: CompilerGateResult = gate.verify_and_resolve(
                    staged=staged,
                    target_dir=test_file.parent,
                )

                if gate_res.success:
                    total_committed += gate_res.injected_count
                    logger.info(
                        "Compiler Gate PASSED: %d tests committed inline to %s (self-repairs: %d)",
                        gate_res.injected_count,
                        test_file.name,
                        repair_attempt,
                    )
                    break

                # If compiler gate failed, attempt NOOA self-repair
                if repair_attempt < max_repair_attempts:
                    repair_attempt += 1
                    repair_agent = RustTestSynthesizerAgent(cfg=cfg)

                    logger.info(
                        "Compiler Gate failed (exit %d). Triggering NOOA Self-Repair (%d/%d) on %s...",
                        gate_res.exit_code,
                        repair_attempt,
                        max_repair_attempts,
                        test_file.name,
                    )
                    try:
                        repaired_suite = await repair_agent.repair_tests(
                            code_context=chunk.code,
                            broken_suite=current_suite,
                            compiler_errors=gate_res.stderr,
                            parent_mod_name="super",
                        )
                        if repaired_suite and repaired_suite.tests:
                            current_suite = repaired_suite
                            continue
                    except Exception as repair_err:
                        logger.warning("NOOA Self-Repair attempt #%d failed: %s", repair_attempt, repair_err)

                # Batch failed after all repair attempts: run Individual Isolation & Triage Pass
                logger.info(
                    "Batch failed after repairs. Isolating %d candidate tests individually to rescue passing ones in %s...",
                    len(current_suite.tests),
                    test_file.name,
                )
                iso_committed, iso_triage = isolate_and_triage_tests(
                    test_file=test_file,
                    suite=current_suite,
                    injector=injector,
                    gate=gate,
                    target_path=target_path,
                )
                total_committed += iso_committed
                total_rolled_back += (len(current_suite.tests) - iso_committed)
                all_triage_items.extend(iso_triage)

                failures.append({
                    "chunk": f"{idx}.{b_idx}",
                    "file": test_file.name,
                    "exit_code": str(gate_res.exit_code),
                    "stderr": gate_res.stderr[:500] if gate_res.stderr else "",
                })
                break

    # 5. Save Structured Triage Backlog
    if all_triage_items:
        triage_dir = target_path / ".test_architect"
        triage_dir.mkdir(parents=True, exist_ok=True)
        triage_file = triage_dir / "triage.json"
        triage_data = [t.model_dump() for t in all_triage_items]
        triage_file.write_text(json.dumps(triage_data, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved %d triaged candidate tests to %s", len(all_triage_items), triage_file)

    # 6. Final Report
    print("\n" + "=" * 65)
    print(" Test-Architect: Pipeline Execution Summary")
    print("=" * 65)
    print(f"Total Synthesized Tests:   {total_synthesized}")
    print(f"Successfully Committed:    {total_committed}")
    print(f"Rolled Back / Triaged:     {total_rolled_back}")
    if all_triage_items:
        assert_fails = sum(1 for t in all_triage_items if t.failure_category == FailureCategory.ASSERTION_FAILURE)
        compile_fails = sum(1 for t in all_triage_items if t.failure_category == FailureCategory.COMPILATION_ERROR)
        stub_fails = sum(1 for t in all_triage_items if t.failure_category == FailureCategory.SEMANTIC_GATE_REJECTED)
        print(f"Triage Backlog Preserved:  {len(all_triage_items)} items -> .test_architect/triage.json")
        print(f"  - Runtime Assertion Mismatches (High Salvageability): {assert_fails}")
        print(f"  - Compiler / Signature Errors (Needs Mock/Review):    {compile_fails}")
        print(f"  - Empty / Stubbed Rejections:                         {stub_fails}")
    if failures:
        print(f"Sub-batch Rollback Events: {len(failures)}")
        for f in failures:
            print(f"  [!] Chunk #{f.get('chunk')} ({f.get('file', '')}): {f.get('error') or f.get('stderr', '')[:100]}")
    print("=" * 65 + "\n")

    return 0 if total_committed > 0 or total_synthesized == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end Test-Architect synthesis and deterministic injection pipeline."
    )
    parser.add_argument(
        "--target",
        "--project-dir",
        dest="target",
        type=Path,
        required=True,
        help="Path to target Rust crate or workspace.",
    )
    parser.add_argument(
        "--phase",
        type=str,
        choices=["normalize", "synthesize", "all"],
        default="all",
        help="Pipeline phase to execute: 'normalize' (Phase 1), 'synthesize' (Phase 2), or 'all' (default: all).",
    )
    parser.add_argument(
        "--test-cmd",
        type=str,
        default=None,
        help="Custom test execution command (e.g. 'docker compose exec app cargo test --offline --all-targets').",
    )
    parser.add_argument(
        "--build-cmd",
        type=str,
        default=None,
        help="Custom build/check execution command.",
    )
    parser.add_argument(
        "--chunk-lines",
        type=int,
        default=1000,
        help="Target line count for AST bin-packing chunks (default: 1000).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate chunking and planning without invoking LLM or writing files.",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Limit number of chunks to process.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to custom config.json.",
    )
    parser.add_argument(
        "--start-chunk",
        type=int,
        default=1,
        help="1-indexed chunk number to start processing from (default: 1).",
    )

    args = parser.parse_args()
    return asyncio.run(
        run_pipeline(
            target_path=args.target,
            phase=args.phase,
            test_cmd=args.test_cmd,
            build_cmd=args.build_cmd,
            chunk_lines=args.chunk_lines,
            dry_run=args.dry_run,
            max_chunks=args.max_chunks,
            config_path=args.config,
            start_chunk=args.start_chunk,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
