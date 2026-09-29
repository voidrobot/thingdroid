#!/usr/bin/env python3
"""Sextant CLI entry point for dynamic codebase reconnaissance and pinpoint grounding."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List

# Ensure scripts root is in sys.path
SCRIPT_ROOT = Path(__file__).resolve().parent
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from core.config import get_project_cache_dir, load_config
from core.contracts import CoordinateVerificationResult, SextantQueryResult, SyncReport
from core.indexing import sync_project_index
from core.storage import (
    build_or_load_index,
    get_hybrid_retriever,
    get_storage_context,
)
from core.verifier import format_markdown_link, get_rg_binary, verify_symbol_coordinates


def cmd_sync(args: argparse.Namespace) -> int:
    """Execute Zero-Assumption Cold Start or Incremental Warm Sync."""
    project_path = Path(args.project_path).resolve()
    if not project_path.exists() or not project_path.is_dir():
        print(json.dumps({"error": f"Invalid project path: {args.project_path}"}))
        return 1

    ignore_dirs = args.ignore_dirs or []
    report, _ = sync_project_index(
        project_path=project_path,
        ignore_dirs=ignore_dirs,
        force_cold_start=args.force,
    )

    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(f"\n⚓ [Sextant Sync Complete]")
        print(f"  - Project: {report.project_name}")
        print(f"  - Mode: {report.mode}")
        print(f"  - Total Candidate Files: {report.total_files}")
        print(f"  - Updated / Refreshed Files: {report.indexed_files}")
        print(f"  - Skipped (Unchanged): {report.skipped_files}")
        print(f"  - Deleted from Index: {report.deleted_files}")
        print(f"  - Elapsed Time: {report.elapsed_seconds}s")
        if report.modified_paths:
            print(f"  - Modified Samples: {', '.join(report.modified_paths[:5])}")

    return 0


def cmd_query(args: argparse.Namespace) -> int:
    """Perform hybrid search with real-time JIT ripgrep coordinate verification."""
    project_path = Path(args.project_path).resolve()
    cfg = load_config()
    cache_dir = get_project_cache_dir(project_path, cfg)
    docstore_path = cache_dir / "docstore.json"
    if not docstore_path.exists():
        msg = f"Index cache not found for '{project_path.name}'. Sync must be executed explicitly during code analysis."
        if args.json:
            print(json.dumps({"error": msg}))
        else:
            sys.stderr.write(f"\n❌ [Sextant Error] {msg}\n")
        return 1

    storage_context, vector_store, docstore = get_storage_context(cache_dir, cfg)
    index = build_or_load_index(storage_context)

    from llama_index.core.schema import TextNode

    # Retrieve candidate nodes using hybrid fusion (DuckDB dense + BM25 sparse)
    all_nodes = []
    duck_db_file = cache_dir / "duckdb.db"
    if duck_db_file.exists():
        try:
            import duckdb
            con = duckdb.connect(str(duck_db_file))
            rows = con.execute("SELECT node_id, text, metadata_ FROM documents").fetchall()
            for node_id, text, meta_str in rows:
                meta = json.loads(meta_str) if meta_str else {}
                all_nodes.append(TextNode(id_=node_id, text=text, metadata=meta))
        except Exception:
            pass

    if not all_nodes and hasattr(docstore, "docs"):
        all_nodes = list(docstore.docs.values())

    retriever = get_hybrid_retriever(index, all_nodes=all_nodes, top_k=args.top_k, config=cfg)

    raw_results = retriever.retrieve(args.query)

    min_chars = cfg.get("min_chunk_chars", 25)
    filtered_results = [
        r for r in raw_results if len(r.node.get_content().strip()) >= min_chars
    ]
    eval_results = filtered_results if filtered_results else raw_results

    query_results: List[SextantQueryResult] = []

    for rank, node_with_score in enumerate(eval_results, start=1):
        node = node_with_score.node
        score = float(node_with_score.score or 0.0)
        rel_path = node.metadata.get("file_path", "")
        role = node.metadata.get("role", "")
        physical_file = project_path / rel_path

        snippet = node.get_content()

        # Extract symbol guess if query looks like a symbol
        symbol_guess = None
        for word in args.query.split():
            clean_word = word.strip("()'\",;")
            if clean_word.isidentifier():
                symbol_guess = clean_word
                break

        # JIT physical verification with ripgrep
        verified: CoordinateVerificationResult = verify_symbol_coordinates(
            physical_file_path=physical_file,
            symbol_name=symbol_guess,
            candidate_snippet=snippet,
            fallback_start=1,
            fallback_end=min(30, len(snippet.splitlines())),
        )

        md_link, abs_url = format_markdown_link(
            abs_path=physical_file,
            start_line=verified.start_line,
            end_line=verified.end_line,
        )

        item = SextantQueryResult(
            score=round(score, 4),
            file_path=rel_path,
            absolute_url=abs_url,
            markdown_link=md_link,
            symbol=verified.symbol_name,
            line_start=verified.start_line,
            line_end=verified.end_line,
            snippet=verified.matched_snippet[:600],
            role=role,
        )
        query_results.append(item)

    if args.json:
        print(json.dumps([r.model_dump() for r in query_results], indent=2))
    else:
        print(f"\n⚓ [Sextant Query Results: \"{args.query}\"]\n")
        for i, res in enumerate(query_results, start=1):
            print(f"### {i}. {res.markdown_link} (Score: {res.score})")
            if res.role:
                print(f"**Role**: `{res.role}`")
            print("```text")
            print(res.snippet.strip())
            print("```\n")

    return 0


def cmd_status(args: argparse.Namespace) -> int:
    """Check index status and cache artifacts for project."""
    project_path = Path(args.project_path).resolve()
    cfg = load_config()
    cache_dir = get_project_cache_dir(project_path, cfg)

    docstore_path = cache_dir / "docstore.json"
    skeleton_path = cache_dir / "skeleton.md"
    duckdb_path = cache_dir / "duckdb.db"

    doc_count = 0
    if docstore_path.exists():
        try:
            ds_data = json.loads(docstore_path.read_text(encoding="utf-8"))
            doc_count = len(ds_data.get("docstore/ref_doc_info", {}))
        except Exception:
            pass

    node_count = 0
    if duckdb_path.exists():
        try:
            import duckdb
            con = duckdb.connect(str(duckdb_path))
            node_count = con.execute("SELECT count(*) FROM documents").fetchone()[0]
        except Exception:
            pass

    status_data = {
        "project_name": project_path.name,
        "cache_dir": str(cache_dir),
        "is_indexed": docstore_path.exists(),
        "indexed_doc_count": doc_count,
        "indexed_node_count": node_count,
        "duckdb_size_bytes": duckdb_path.stat().st_size if duckdb_path.exists() else 0,
        "skeleton_exists": skeleton_path.exists(),
        "skeleton_path": str(skeleton_path) if skeleton_path.exists() else None,
    }

    print(json.dumps(status_data, indent=2))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Perform health and environment checks for Sextant dependencies and connectivity."""
    cfg = load_config()
    all_ok = True
    print("🩺 [Sextant Health Check & Diagnostic Tool]\n")

    # 1. Python Environment Check
    py_ver = sys.version.split()[0]
    print(f"  [1] Python Environment: [OK] Version {py_ver} ({sys.executable})")

    # 2. Ripgrep Binary Check
    rg_bin = get_rg_binary()
    if rg_bin:
        print(f"  [2] ripgrep Binary: [OK] Found at {rg_bin}")
    else:
        print("  [2] ripgrep Binary: [WARN] Not found in PATH or .venv/bin/rg (falling back to pure python)")

    # 3. binaryornot Check
    try:
        from binaryornot.check import is_binary
        print("  [3] binaryornot Library: [OK] Available")
    except ImportError:
        print("  [3] binaryornot Library: [FAIL] ModuleNotFoundError")
        all_ok = False

    # 4. Tree-sitter Language Pack
    try:
        import tree_sitter_language_pack as tslp
        has_py = tslp.has_language("python")
        print(f"  [4] tree_sitter_language_pack: [OK] Available (python grammar verified: {has_py})")
    except Exception as e:
        print(f"  [4] tree_sitter_language_pack: [FAIL] {e}")
        all_ok = False

    # 5. Embedding Endpoint Connectivity
    try:
        from core.config import get_embedding_model
        embed_model = get_embedding_model(cfg)
        test_vec = embed_model.get_text_embedding("sextant health check")
        print(f"  [5] Embedding Endpoint ({cfg.get('embedding_model')}): [OK] Vector dimension {len(test_vec)}")
    except Exception as e:
        print(f"  [5] Embedding Endpoint: [FAIL] {e}")
        all_ok = False

    # 6. Chat LLM Endpoint Connectivity
    try:
        from core.config import get_nooa_llm_client
        llm = get_nooa_llm_client(is_thinking=False)
        print(f"  [6] NOOA LLM Client ({cfg.get('chat_model')}): [OK] Configured ({cfg.get('api_base')})")
    except Exception as e:
        print(f"  [6] NOOA LLM Client: [FAIL] {e}")
        all_ok = False

    print("\n" + ("🎉 All diagnostic checks passed!" if all_ok else "⚠️ Some checks failed. Please inspect logs above."))
    return 0 if all_ok else 1


def main():
    parser = argparse.ArgumentParser(
        description="Sextant: Dynamic Codebase Reconnaissance & Ground Truth Positioning Engine"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # sync
    sync_p = subparsers.add_parser("sync", help="Synchronize project index (Cold Start or Incremental)")
    sync_p.add_argument("--project-path", required=True, help="Root path of standalone project")
    sync_p.add_argument("--ignore-dirs", nargs="*", default=[], help="Directories to exclude from scanning")
    sync_p.add_argument("--force", action="store_true", help="Force full cold start rebuild")
    sync_p.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    # query
    query_p = subparsers.add_parser("query", help="Query codebase with JIT ripgrep line verification")
    query_p.add_argument("--project-path", required=True, help="Root path of standalone project")
    query_p.add_argument("--query", required=True, help="Search query string or symbol name")
    query_p.add_argument("--top-k", type=int, default=5, help="Number of results to return")
    query_p.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    # status
    status_p = subparsers.add_parser("status", help="Inspect Sextant cache status")
    status_p.add_argument("--project-path", required=True, help="Root path of standalone project")

    # doctor
    doctor_p = subparsers.add_parser("doctor", help="Run system diagnostics and dependency checks")

    args = parser.parse_args()

    if args.command == "sync":
        sys.exit(cmd_sync(args))
    elif args.command == "query":
        sys.exit(cmd_query(args))
    elif args.command == "status":
        sys.exit(cmd_status(args))
    elif args.command == "doctor":
        sys.exit(cmd_doctor(args))


if __name__ == "__main__":
    main()
