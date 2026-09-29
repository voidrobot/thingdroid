import datetime
import hashlib
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle, TextNode
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.duckdb import DuckDBVectorStore

from .config import get_embedding_model, load_config
from .pipeline import get_workspace_root


def get_git_commit_hash(project_path: Path | str) -> str:
    """Retrieve current Git commit hash or compute directory modification signature."""
    path = Path(project_path).resolve()
    try:
        res = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass

    # Fallback: compute hash based on latest file mtimes
    mtimes = []
    for p in path.glob("**/*"):
        if p.is_file() and not p.name.startswith("."):
            try:
                mtimes.append(str(p.stat().st_mtime))
            except Exception:
                continue
    mtimes.sort()
    hasher = hashlib.sha256("".join(mtimes[-50:]).encode("utf-8"))
    return f"mtime_{hasher.hexdigest()[:16]}"


def get_projects_cache_root(config: Dict[str, Any] | None = None) -> Path:
    """Get root cache directory path (.cache/)."""
    cfg = config or load_config()
    cache_root = Path(cfg.get("projects_cache_dir", ".cache")).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root


def get_project_cache_dir(project_name: str, config: Dict[str, Any] | None = None) -> Path:
    """Get project-specific cache directory path (.cache/<project_name>/)."""
    cfg = config or load_config()
    projects_cache_dir = get_projects_cache_root(cfg)
    target_dir = projects_cache_dir / project_name
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


def get_global_vector_store_dir(config: Dict[str, Any] | None = None) -> Path:
    """Get global vector store directory path (.cache/vector_store/)."""
    cfg = config or load_config()
    global_dir = Path(cfg.get("global_cache_dir", ".cache/vector_store")).resolve()
    global_dir.mkdir(parents=True, exist_ok=True)
    return global_dir


def get_duckdb_path(config: Dict[str, Any] | None = None) -> Path:
    """Get absolute path to DuckDB database file (.cache/vector_store/vectors.duckdb)."""
    cfg = config or load_config()
    global_dir = get_global_vector_store_dir(cfg)
    db_name = cfg.get("duckdb_database_name", "vectors.duckdb")
    return global_dir / db_name


def get_bm25_dir(config: Dict[str, Any] | None = None) -> Path:
    """Get absolute path to BM25 sparse index directory (.cache/vector_store/bm25/)."""
    cfg = config or load_config()
    global_dir = get_global_vector_store_dir(cfg)
    dirname = cfg.get("bm25_persist_dirname", "bm25")
    bm25_dir = global_dir / dirname
    bm25_dir.mkdir(parents=True, exist_ok=True)
    return bm25_dir


class FilteredBM25Retriever(BM25Retriever):
    """BM25Retriever subclass supporting project_name post-filtering with expanded retrieval window."""
    project_filter: Optional[str] = None

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        orig_k = self.similarity_top_k
        # Fetch an expanded candidate pool (4x) to compensate for project filtering
        self.similarity_top_k = orig_k * 4
        all_nodes = super()._retrieve(query_bundle)
        self.similarity_top_k = orig_k

        if not self.project_filter:
            return all_nodes[:orig_k]

        filtered = [
            n for n in all_nodes
            if n.node.metadata.get("project_name") == self.project_filter
        ]
        return filtered[:orig_k]


def sync_bm25_index_from_duckdb(
    config: Dict[str, Any] | None = None,
    duckdb_conn: Any = None,
) -> Path:
    """Build and persist the unified BM25 index from all documents stored in DuckDB."""
    cfg = config or load_config()
    duckdb_file = get_duckdb_path(cfg)
    bm25_dir = get_bm25_dir(cfg)

    if not duckdb_file.exists():
        return bm25_dir

    close_conn = False
    if duckdb_conn is not None:
        conn = duckdb_conn
    else:
        conn = duckdb.connect(str(duckdb_file))
        close_conn = True

    try:
        rows = conn.execute("SELECT node_id, text, metadata_ FROM documents").fetchall()
    except Exception as e:
        print(f"    - [BM25] Could not read documents table: {e}", flush=True)
        return bm25_dir
    finally:
        if close_conn:
            try:
                conn.close()
            except Exception:
                pass

    if not rows:
        return bm25_dir

    t0 = time.time()
    all_nodes: List[TextNode] = []
    for r in rows:
        try:
            meta = json.loads(r[2]) if isinstance(r[2], str) else (r[2] or {})
        except Exception:
            meta = {}
        all_nodes.append(TextNode(id_=r[0], text=r[1], metadata=meta))

    bm25 = BM25Retriever.from_defaults(nodes=all_nodes)
    bm25.persist(str(bm25_dir))
    print(f"    - [BM25] Synchronized {len(all_nodes)} chunks to sparse index in {time.time() - t0:.2f}s", flush=True)
    return bm25_dir


def delete_project_nodes(project_name: str, config: Dict[str, Any] | None = None) -> int:
    """Delete all nodes belonging to a project from the DuckDB documents table."""
    cfg = config or load_config()
    duckdb_file = get_duckdb_path(cfg)
    if not duckdb_file.exists():
        return 0
    conn = duckdb.connect(str(duckdb_file))
    try:
        cur = conn.execute(
            "DELETE FROM documents WHERE json_extract_string(metadata_, '$.project_name') = ?",
            [project_name],
        )
        # Fetch deleted count if supported
        count = cur.rowcount if hasattr(cur, "rowcount") else 0
        print(f"    - [DuckDB] Removed existing chunks for project '{project_name}'", flush=True)
        return count
    except Exception as e:
        print(f"    - [DuckDB] Error cleaning project nodes: {e}", flush=True)
        return 0
    finally:
        conn.close()


def find_orphaned_projects(config: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
    """Scan .cache directory and identify projects whose source directory no longer exists."""
    cfg = config or load_config()
    cache_root = get_projects_cache_root(cfg)
    ws_root = get_workspace_root()

    if not cache_root.exists():
        return []

    orphans = []
    vector_store_dir = get_global_vector_store_dir(cfg)

    for item in cache_root.iterdir():
        if not item.is_dir():
            continue
        # Skip vector store system directory
        if item.name == "vector_store" or item.resolve() == vector_store_dir.resolve():
            continue

        meta_file = item / "metadata.json"
        if not meta_file.exists():
            orphans.append({
                "project_name": item.name,
                "project_path": "",
                "cache_dir": item,
                "reason": "Missing metadata.json (corrupted cache)",
            })
            continue

        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            recorded_path = meta.get("project_path", "")
            if not recorded_path:
                orphans.append({
                    "project_name": item.name,
                    "project_path": "",
                    "cache_dir": item,
                    "reason": "Empty recorded project_path",
                })
                continue

            target_path = Path(recorded_path)
            if not target_path.is_absolute():
                target_path = (ws_root / target_path).resolve()
            else:
                target_path = target_path.resolve()

            if not target_path.exists() or not target_path.is_dir():
                orphans.append({
                    "project_name": item.name,
                    "project_path": recorded_path,
                    "cache_dir": item,
                    "reason": f"Source directory not found: {target_path}",
                })
        except Exception as e:
            orphans.append({
                "project_name": item.name,
                "project_path": "",
                "cache_dir": item,
                "reason": f"Error reading metadata: {e}",
            })

    return orphans


def clean_project_cache(project_name: str, config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Prune local cache artifacts, remove DuckDB nodes, and re-sync BM25 sparse index."""
    cfg = config or load_config()

    print(f"[*] Cleaning cache and index for project '{project_name}'...", flush=True)

    # 1. Remove nodes from DuckDB
    deleted_nodes = delete_project_nodes(project_name, cfg)

    # 2. Re-synchronize BM25 sparse index
    sync_bm25_index_from_duckdb(cfg)

    # 3. Remove local project cache folder
    proj_cache = get_project_cache_dir(project_name, cfg)
    cache_removed = False
    if proj_cache.exists():
        shutil.rmtree(proj_cache, ignore_errors=True)
        cache_removed = True
        print(f"    - [Cache] Removed directory {proj_cache}", flush=True)

    return {
        "project_name": project_name,
        "deleted_nodes": deleted_nodes,
        "cache_removed": cache_removed,
    }


def clean_all_caches(config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Completely wipe and reinitialize the entire .cache directory."""
    cfg = config or load_config()
    cache_root = get_projects_cache_root(cfg)

    print(f"[*] Performing complete reset of cache directory: {cache_root}", flush=True)
    if cache_root.exists():
        shutil.rmtree(cache_root, ignore_errors=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    print("    - [Cache] Re-created empty cache root directory.", flush=True)

    return {
        "all_cleaned": True,
        "cache_root": str(cache_root),
    }


def is_cache_stale(project_name: str, project_path: Path | str, config: Dict[str, Any] | None = None) -> bool:
    """Check if the project cache is missing or out-of-date compared to Git HEAD."""
    cache_dir = get_project_cache_dir(project_name, config)
    meta_file = cache_dir / "metadata.json"
    if not meta_file.exists():
        return True

    try:
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        saved_hash = meta.get("git_hash")
        current_hash = get_git_commit_hash(project_path)
        return saved_hash != current_hash
    except Exception:
        return True


def save_project_metadata(
    project_name: str,
    project_path: Path | str,
    recon_info: Dict[str, Any],
    node_count: int,
    arch_strategy: Dict[str, Any] | None = None,
    config: Dict[str, Any] | None = None,
) -> None:
    """Save metadata.json for the ingested project with workspace-relative path."""
    cache_dir = get_project_cache_dir(project_name, config)
    meta_file = cache_dir / "metadata.json"

    resolved_path = Path(project_path).resolve()
    ws_root = get_workspace_root()
    try:
        rel_project_path = str(resolved_path.relative_to(ws_root))
    except ValueError:
        rel_project_path = str(resolved_path)

    metadata = {
        "project_name": project_name,
        "project_path": rel_project_path,
        "git_hash": get_git_commit_hash(project_path),
        "ingested_at": datetime.datetime.now().isoformat(),
        "total_nodes": node_count,
        "dependency_stats": (arch_strategy or {}).get("dependency_stats", {}),
        "architecture_strategy": arch_strategy or {},
        "reconnaissance": recon_info,
    }

    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def save_project_summary(
    project_name: str,
    summary_md: str,
    analysis_meta: Dict[str, Any] | None = None,
    config: Dict[str, Any] | None = None,
) -> None:
    """Save summary.md for the project (landscape view) with standardized English header."""
    cache_dir = get_project_cache_dir(project_name, config)
    summary_file = cache_dir / "summary.md"

    if analysis_meta:
        header = (
            f"# [{project_name}] Architecture Landscape Summary\n\n"
            f"- **Dominant Language**: `{analysis_meta.get('dominant_lang', 'unknown')}`\n"
            f"- **Total Source Files**: {analysis_meta.get('file_count', 0)}\n"
            f"- **Extension Distribution**: `{analysis_meta.get('extensions', {})}`\n\n"
            f"---\n\n"
        )
        content = header + summary_md
    else:
        content = summary_md

    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(content)


def save_project_skeleton(
    project_name: str,
    skeleton_md: str,
    config: Dict[str, Any] | None = None,
) -> Path:
    """Save skeleton.md for the project (Tree-sitter AST & kinematics interface skeleton)."""
    cache_dir = get_project_cache_dir(project_name, config)
    skeleton_file = cache_dir / "skeleton.md"
    with open(skeleton_file, "w", encoding="utf-8") as f:
        f.write(skeleton_md)
    return skeleton_file


def load_or_create_global_index(config: Dict[str, Any] | None = None) -> VectorStoreIndex:
    """Load the unified global VectorStoreIndex backed by DuckDB or initialize a new one."""
    cfg = config or load_config()
    global_dir = get_global_vector_store_dir(cfg)
    duckdb_file = get_duckdb_path(cfg)
    embed_model = get_embedding_model(cfg)

    # If duckdb file exists, load directly from local file
    if duckdb_file.exists():
        vector_store = DuckDBVectorStore.from_local(str(duckdb_file))
        return VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

    # Otherwise initialize new persistent DuckDB store
    db_name = cfg.get("duckdb_database_name", "vectors.duckdb")
    vector_store = DuckDBVectorStore(database_name=db_name, persist_dir=str(global_dir))
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex([], storage_context=storage_context, embed_model=embed_model)
    return index


def insert_nodes_to_global_index(
    nodes: List[TextNode],
    config: Dict[str, Any] | None = None,
) -> VectorStoreIndex:
    """Insert or accumulate nodes into the DuckDB-backed global vector store with concurrent batch embedding."""
    if not nodes:
        return load_or_create_global_index(config)

    cfg = config or load_config()
    index = load_or_create_global_index(cfg)

    batch_size = cfg.get("embed_batch_size", 16)
    max_workers = max(1, int(cfg.get("max_concurrency", 1)))
    total_nodes = len(nodes)
    total_batches = (total_nodes + batch_size - 1) // batch_size

    print(
        f"    - [Embedding] Total chunks: {total_nodes} (Batch size: {batch_size}, Batches: {total_batches}, Concurrency: {max_workers})",
        flush=True,
    )

    batches = [
        nodes[i * batch_size : (i + 1) * batch_size]
        for i in range(total_batches)
    ]

    embed_model = get_embedding_model(cfg)

    def _embed_batch(batch_nodes: List[TextNode]) -> Tuple[List[TextNode], float]:
        t0 = time.time()
        texts = [n.get_content(metadata_mode=MetadataMode.EMBED) for n in batch_nodes]
        embeddings = embed_model.get_text_embedding_batch(texts)
        for node, emb in zip(batch_nodes, embeddings):
            node.embedding = emb
        return batch_nodes, time.time() - t0

    t_start = time.time()
    completed_nodes = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(_embed_batch, batch): idx
            for idx, batch in enumerate(batches, 1)
        }

        for future in as_completed(future_to_idx):
            b_idx = future_to_idx[future]
            batch_nodes, b_elapsed = future.result()
            # Insert pre-embedded nodes safely on main thread into DuckDB
            index.insert_nodes(batch_nodes)
            completed_nodes += len(batch_nodes)
            total_elapsed = time.time() - t_start
            pct = (completed_nodes / total_nodes) * 100.0

            batches_done = completed_nodes / batch_size
            avg_per_batch = total_elapsed / max(1, batches_done)
            remaining_batches = max(0, total_batches - batches_done)
            eta_sec = (avg_per_batch * remaining_batches) / max_workers

            print(
                f"    - [Embedding] Batch {b_idx}/{total_batches} "
                f"({completed_nodes}/{total_nodes}, {pct:.1f}%) "
                f"[Batch: {b_elapsed:.1f}s | Elapsed: {total_elapsed:.1f}s | ETA: {eta_sec:.0f}s]",
                flush=True,
            )

    # Synchronize BM25 sparse index from accumulated DuckDB nodes
    if cfg.get("enable_hybrid_search", True):
        duckdb_conn = getattr(getattr(index, "vector_store", None), "client", None)
        sync_bm25_index_from_duckdb(cfg, duckdb_conn=duckdb_conn)

    return index


def query_index(
    index: VectorStoreIndex,
    query: str,
    project_filter: Optional[str] = None,
    top_k: int = 5,
    config: Dict[str, Any] | None = None,
) -> List[NodeWithScore]:
    """Query the global index with LlamaIndex Hybrid Retrieval (BM25 + Dense RRF) or fallback to pure dense."""
    cfg = config or load_config()
    enable_hybrid = cfg.get("enable_hybrid_search", True)

    filters = (
        MetadataFilters(filters=[ExactMatchFilter(key="project_name", value=project_filter)])
        if project_filter
        else None
    )

    if enable_hybrid:
        bm25_dir = get_bm25_dir(cfg)
        if bm25_dir.exists() and (bm25_dir / "params.json").exists():
            try:
                # Prepare dense vector retriever with expanded candidate pool (2x)
                vec_retriever = index.as_retriever(
                    similarity_top_k=top_k * 2,
                    filters=filters,
                )

                # Prepare sparse BM25 retriever with expanded candidate pool (2x)
                bm25_retriever = FilteredBM25Retriever.from_persist_dir(str(bm25_dir))
                bm25_retriever.similarity_top_k = top_k * 2
                bm25_retriever.project_filter = project_filter

                # QueryFusionRetriever with RRF (Reciprocal Rank Fusion) and zero LLM overhead
                fusion_retriever = QueryFusionRetriever(
                    [vec_retriever, bm25_retriever],
                    similarity_top_k=top_k,
                    num_queries=1,
                    mode=cfg.get("fusion_mode", "reciprocal_rerank"),
                    use_async=False,
                    llm=MockLLM(),
                )
                results = fusion_retriever.retrieve(query)
                return results[:top_k]
            except Exception as e:
                print(f"    - [code-scout] Hybrid retrieval fallback due to: {e}", flush=True)

    # Fallback to pure dense vector retrieval
    dense_retriever = index.as_retriever(similarity_top_k=top_k, filters=filters)
    results = dense_retriever.retrieve(query)
    return results[:top_k]
