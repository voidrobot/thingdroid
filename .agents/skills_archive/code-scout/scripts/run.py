#!/usr/bin/env python3
"""CLI entry point for code-scout: Universal Codebase Reconnaissance & Target Reference Guide."""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure unbuffered/line-buffered stdout and stderr for real-time progress visibility in background tasks
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

# Add parent directory to sys.path so core can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.analyzer import (
    build_target_reference_guide,
    generate_project_skeleton,
    generate_project_summary,
    plan_skeleton_strategy,
)
from core.config import load_config
from core.pipeline import build_project_nodes, reconnaissance_project
from core.storage import (
    clean_all_caches,
    clean_project_cache,
    delete_project_nodes,
    find_orphaned_projects,
    get_project_cache_dir,
    insert_nodes_to_global_index,
    is_cache_stale,
    load_or_create_global_index,
    query_index,
    save_project_metadata,
    save_project_skeleton,
    save_project_summary,
)


def handle_ingest(
    project_path_str: str,
    ignore_dirs: Optional[List[str]] = None,
    manifests: Optional[List[str]] = None,
    docs: Optional[List[str]] = None,
    overview_file: Optional[str] = None,
    force: bool = False,
) -> None:
    """Ingest a target project into the global vector store and generate landscape summary."""
    t_start = time.time()
    project_path = Path(project_path_str).resolve()
    if not project_path.exists() or not project_path.is_dir():
        print(f"[ERROR] Invalid project path: {project_path}", file=sys.stderr, flush=True)
        sys.exit(1)

    project_name = project_path.name
    config = load_config()

    # Read verified overview from Main Agent if provided
    overview_text: Optional[str] = None
    if overview_file:
        p_ov = Path(overview_file).resolve()
        if p_ov.exists() and p_ov.is_file():
            try:
                overview_text = p_ov.read_text(encoding="utf-8", errors="replace")
                print(f"[*] Loaded Main Agent verified overview from: {p_ov}", flush=True)
            except Exception as e:
                print(f"[WARN] Could not read overview file {p_ov}: {e}", flush=True)

    # 1. Early Return Cache Check (Fail-fast before heavy disk traversal)
    if not force and not is_cache_stale(project_name, project_path, config):
        t_cache = time.time() - t_start
        print(f"[+] [Cache Hit] Cache is up-to-date for '{project_name}' ({t_cache:.3f}s). Use --force to re-ingest.", flush=True)
        # Clean up temporary overview file if cache was already fresh
        if overview_file and Path(overview_file).exists():
            Path(overview_file).unlink(missing_ok=True)
        return

    # 2. Deterministic Static Reconnaissance based on explicit Main Agent findings
    print(f"[*] [1/4] Starting static reconnaissance for: {project_name} ({project_path})", flush=True)
    recon_info = reconnaissance_project(
        project_path,
        ignore_dirs=ignore_dirs,
        manifest_files=manifests,
        doc_files=docs,
    )
    print(f"    - Dominant language: {recon_info['dominant_lang']}", flush=True)
    print(f"    - Total source files: {recon_info['total_source_files']}", flush=True)
    print(f"    - Extensions: {list(recon_info['extension_distribution'].keys())}", flush=True)
    manifest_count = len(recon_info.get("manifest_files", []))
    if manifest_count > 0:
        print(f"    - Explicit manifests ({manifest_count}): {recon_info['manifest_files']}", flush=True)
    specs_count = len(recon_info.get("declarative_specs", []))
    if specs_count > 0:
        print(f"    - Declarative spec files ({specs_count}): {recon_info['declarative_specs'][:5]}...", flush=True)
    docs_found = list(recon_info.get("documents", {}).keys())
    if docs_found:
        print(f"    - Captured documents: {docs_found}", flush=True)

    if recon_info["total_source_files"] == 0 and not recon_info.get("declarative_specs"):
        print("[WARN] No valid source files or declarative specs found. Skipping ingestion.", flush=True)
        return

    arch_strategy = plan_skeleton_strategy(project_name, recon_info, project_path=project_path, config=config)

    # 3. Source File AST Chunking & Global Vector Store Persisting
    print(f"[*] [2/4] Loading and AST-chunking source files (with scope breadcrumbs & 1-based lines)...", flush=True)
    t_chunk = time.time()
    nodes = build_project_nodes(
        project_path,
        project_name=project_name,
        recon_info=recon_info,
        ignore_dirs=ignore_dirs,
    )
    print(f"    - Generated {len(nodes)} code/text chunks in {time.time() - t_chunk:.1f}s.", flush=True)

    print(f"[*] [3/4] Embedding and persisting into unified global vector store (.cache/vector_store/)...", flush=True)
    if force:
        delete_project_nodes(project_name, config=config)
    if nodes:
        insert_nodes_to_global_index(nodes, config=config)
        print("    [+] Global vector store updated successfully.", flush=True)
    else:
        print("    [*] No executable source nodes to index (pure declarative project). Vector store unchanged.", flush=True)

    # 4. Tree-sitter Skeleton Assembly & NOOA Architecture Summary
    print(f"[*] [4/4] [Tree-sitter & NOOA] Assembling interface skeleton & synthesizing architectural summary...", flush=True)
    skeleton_md = generate_project_skeleton(
        project_name,
        arch_strategy,
        project_path,
        config=config,
        source_files=recon_info.get("source_files", []),
    )
    save_project_skeleton(project_name, skeleton_md, config=config)
    print("    [+] skeleton.md generated and saved.", flush=True)

    summary_md = generate_project_summary(
        project_name,
        recon_info,
        arch_strategy=arch_strategy,
        skeleton_md=skeleton_md,
        config=config,
        overview_text=overview_text,
    )
    save_project_summary(project_name, summary_md, config=config)
    save_project_metadata(project_name, project_path, recon_info, len(nodes), arch_strategy=arch_strategy, config=config)

    print(f"    - Inferred Pattern: {arch_strategy.get('architecture_pattern')}", flush=True)
    print(f"    - Inferred Entrypoints: {arch_strategy.get('entry_points')}", flush=True)

    # 5. Clean up temporary overview file upon successful ingestion
    if overview_file:
        p_ov = Path(overview_file).resolve()
        if p_ov.exists():
            try:
                p_ov.unlink()
                print(f"    [+] Cleaned temporary overview file: {overview_file}", flush=True)
            except Exception as e:
                print(f"    [WARN] Could not clean overview file {overview_file}: {e}", flush=True)

    cache_dir = get_project_cache_dir(project_name, config)
    total_elapsed = time.time() - t_start
    print(f"[SUCCESS] Ingest completed in {total_elapsed:.1f}s! Summary, skeleton, and metadata saved to: {cache_dir}", flush=True)


def handle_local_query(project_target: str, query: str, top_k: int = 5) -> None:
    """Execute local pinpoint query scoped to a single target project."""
    target_path = Path(project_target).resolve()
    config = load_config()

    if target_path.exists() and target_path.is_dir():
        project_name = target_path.name
        # Lazy ingestion if cache is missing or stale
        if is_cache_stale(project_name, target_path, config):
            print(f"[*] Project cache not found or stale for {project_name}. Triggering auto-ingest...")
            handle_ingest(str(target_path))
    else:
        project_name = project_target

    print(f"[*] Searching global vector store for: '{query}' (Scoped to: {project_name})...")
    index = load_or_create_global_index(config)
    results = query_index(index, query=query, project_filter=project_name, top_k=top_k)

    guide = build_target_reference_guide(query, results, project_scope=project_name)
    print("\n" + guide)


def handle_global_query(query: str, top_k: int = 7) -> None:
    """Execute ecosystem-wide federated query across all ingested projects."""
    config = load_config()
    print(f"[*] Executing ecosystem-wide global query for: '{query}'...")
    index = load_or_create_global_index(config)
    results = query_index(index, query=query, project_filter=None, top_k=top_k)

    guide = build_target_reference_guide(query, results, project_scope=None)
    print("\n" + guide)


def handle_clean(project_name: str | None = None, all_caches: bool = False) -> None:
    """Clean orphaned, target, or all project caches and vector indices."""
    config = load_config()

    if all_caches:
        res = clean_all_caches(config)
        print(f"[SUCCESS] Completely cleaned all caches: {res['cache_root']}", flush=True)
        return

    if project_name:
        res = clean_project_cache(project_name, config)
        print(
            f"[SUCCESS] Cleaned project '{project_name}': "
            f"removed local cache={res['cache_removed']}, deleted vector nodes={res['deleted_nodes']}",
            flush=True,
        )
        return

    # Default mode: prune orphaned caches
    print("[*] Scanning for orphaned project caches...", flush=True)
    orphans = find_orphaned_projects(config)
    if not orphans:
        print("[+] No orphaned project caches found. Everything is up-to-date.", flush=True)
        return

    print(f"[*] Found {len(orphans)} orphaned project cache(s):", flush=True)
    for o in orphans:
        print(f"    - {o['project_name']} (Reason: {o['reason']})", flush=True)

    for o in orphans:
        p_name = o["project_name"]
        res = clean_project_cache(p_name, config)
        print(f"    [+] Cleaned '{p_name}': {res['deleted_nodes']} nodes removed.", flush=True)

    print("[SUCCESS] Orphaned cache pruning completed.", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="code-scout: Universal Codebase Reconnaissance & Target Reference Guide CLI"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest a project into the global vector store")
    ingest_parser.add_argument("--project-path", required=True, help="Path to the target project directory")
    ingest_parser.add_argument("--ignore-dirs", nargs="*", default=None, help="Directories to ignore during reconnaissance (e.g. assets media meshes dataset)")
    ingest_parser.add_argument("--manifests", nargs="*", default=None, help="Explicit manifest files (e.g. package.xml, CMakeLists.txt)")
    ingest_parser.add_argument("--docs", nargs="*", default=None, help="Explicit documentation files (e.g. README.md)")
    ingest_parser.add_argument("--overview-file", default=None, help="Path to temporary overview.md created by Main Agent (auto-cleaned after ingest)")
    ingest_parser.add_argument("--force", action="store_true", help="Force re-ingestion even if cache is fresh")

    # 2. Local query command
    local_parser = subparsers.add_parser("local-query", help="Query within a single target project")
    local_parser.add_argument(
        "--project-path", "--project-name", "--project",
        dest="project_target",
        required=True,
        help="Path or name of the target project"
    )
    local_parser.add_argument("--query", required=True, help="Technical question or keyword")
    local_parser.add_argument("--top-k", type=int, default=5, help="Number of top candidates to return")

    # 3. Global query command
    global_parser = subparsers.add_parser("global-query", help="Query across the entire ingested ecosystem")
    global_parser.add_argument("--query", required=True, help="Technical question or cross-project query")
    global_parser.add_argument("--top-k", type=int, default=7, help="Number of top candidates to return")

    # 4. Clean command
    clean_parser = subparsers.add_parser("clean", help="Clean orphaned, target, or all project caches and indices")
    clean_parser.add_argument(
        "--project", "--project-name",
        dest="project_name",
        default=None,
        help="Target specific project cache to delete",
    )
    clean_parser.add_argument(
        "--all",
        action="store_true",
        dest="all_caches",
        help="Reset and wipe entire .cache directory (including vector store)",
    )

    args = parser.parse_args()

    if args.command == "ingest":
        handle_ingest(
            args.project_path,
            ignore_dirs=args.ignore_dirs,
            manifests=args.manifests,
            docs=args.docs,
            overview_file=args.overview_file,
            force=args.force,
        )
    elif args.command == "local-query":
        handle_local_query(args.project_target, args.query, top_k=args.top_k)
    elif args.command == "global-query":
        handle_global_query(args.query, top_k=args.top_k)
    elif args.command == "clean":
        handle_clean(project_name=args.project_name, all_caches=args.all_caches)


if __name__ == "__main__":
    main()
