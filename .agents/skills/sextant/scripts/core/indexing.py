"""Incremental ingestion engine for Sextant using AST-aware node splitting and differential sync.

Guiding Principles:
- Zero Assumptions: File grammars are queried via Tree-sitter registry; ambiguous files delegate to NOOA SemanticClassifier.
- True AST Chunking: CodeSplitter is explicitly bound per document based on detected language.
- Pure Differential Sync: O(M) hash checks against docstore; only new or modified documents are parsed and embedded.
- Clean State Isolation: Cold start purges legacy database files; warm updates cleanly purge outdated vector records.
"""

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
from llama_index.core.node_parser import CodeSplitter, SentenceSplitter
from llama_index.core.schema import Document, NodeRelationship, RelatedNodeInfo, TextNode
import tree_sitter_language_pack as tslp

from .agents import run_classify_file
from .config import get_project_cache_dir, load_config
from .contracts import SyncReport
from .discovery import identify_content_grammar, scan_project_files
from .skeleton import (
    generate_full_skeleton,
    patch_project_skeleton,
)
from .storage import build_or_load_index, get_storage_context, persist_storage


MAX_RAW_FULL_CHARS = 8000  # Guard against embedding model context window overflow (~2k tokens)


def compute_content_hash(text: str) -> str:
    """Fast SHA-256 hash for differential sync."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def purge_duckdb_file_records(duckdb_path: Path, rel_path: str) -> None:
    """Explicitly delete all existing vector nodes belonging to a file path to prevent primary key collisions."""
    if not duckdb_path.exists():
        return
    try:
        con = duckdb.connect(str(duckdb_path))
        con.execute("DELETE FROM documents WHERE json_extract_string(metadata_, '$.file_path') = ?", [rel_path])
        con.close()
    except Exception:
        pass


def get_nodes_for_document(doc: Document, language: Optional[str], procedure: str) -> List[Any]:
    """Parse document into AST-aligned or sentence chunks based on discovered grammar."""
    lang = (language or "").lower()

    # 1. AST Code Splitting for supported languages (100 lines / 3000 chars for semantic coherence)
    if procedure == "codesplit" and lang and tslp.has_language(lang):
        try:
            splitter = CodeSplitter(language=lang, chunk_lines=100, max_chars=3000)
            nodes = splitter.get_nodes_from_documents([doc])
            if nodes:
                return nodes
        except Exception:
            pass

    # 2. Raw full document (only for small/medium files within safe context window)
    if procedure == "raw_full" and len(doc.text) <= MAX_RAW_FULL_CHARS:
        node = TextNode(
            text=doc.text,
            id_=f"{doc.id_}_raw",
            metadata=dict(doc.metadata),
        )
        node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=doc.id_)
        return [node]

    # 3. Sentence / Text Splitting fallback (handles natural text, large files, or fallback)
    try:
        splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=100)
        return splitter.get_nodes_from_documents([doc])
    except Exception:
        node = TextNode(
            text=doc.text[:MAX_RAW_FULL_CHARS],
            id_=f"{doc.id_}_raw",
            metadata=dict(doc.metadata),
        )
        node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=doc.id_)
        return [node]


def sync_project_index(
    project_path: Path | str,
    ignore_dirs: Optional[List[str]] = None,
    config: Optional[Dict[str, Any]] = None,
    force_cold_start: bool = False,
) -> Tuple[SyncReport, Any]:
    """Execute Zero-Assumption Cold Start or Incremental Warm Sync on target project."""
    start_time = time.time()
    cfg = config or load_config()
    p_path = Path(project_path).resolve()
    project_name = p_path.name
    cache_dir = get_project_cache_dir(p_path, cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Determine Cold vs Warm state based on docstore and hash store existence
    docstore_path = cache_dir / "docstore.json"
    duckdb_path = cache_dir / "duckdb.db"
    hash_store_path = cache_dir / "file_hashes.json"
    is_cold_start = force_cold_start or not docstore_path.exists() or not hash_store_path.exists()

    # Clean slate on Cold Start
    if is_cold_start:
        if docstore_path.exists():
            docstore_path.unlink(missing_ok=True)
        if duckdb_path.exists():
            duckdb_path.unlink(missing_ok=True)
        if hash_store_path.exists():
            hash_store_path.unlink(missing_ok=True)
        stored_hashes: Dict[str, str] = {}
    else:
        try:
            with open(hash_store_path, "r", encoding="utf-8") as f:
                stored_hashes = json.load(f)
        except Exception:
            stored_hashes = {}

    # 2. Scan physical candidate text files (Zero-Assumption & binaryornot check)
    candidate_files = scan_project_files(p_path, ignore_dirs=ignore_dirs)

    # 3. Load storage context and index
    storage_context, vector_store, docstore = get_storage_context(cache_dir, cfg)
    index = build_or_load_index(storage_context)

    # 4. Differential Sync: O(M) hash checks and batch collection
    current_doc_ids = set()
    file_lang_map: Dict[str, str] = {}
    modified_paths: List[str] = []
    batch_nodes: List[Any] = []
    batch_docs: List[Document] = []
    updated_hashes: Dict[str, str] = dict(stored_hashes)

    for f_path in candidate_files:
        rel_path = str(f_path.relative_to(p_path))
        current_doc_ids.add(rel_path)

        try:
            content = f_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        if not content.strip() or len(content.strip()) < 10:
            continue

        doc_hash = compute_content_hash(content)
        existing_doc_hash = stored_hashes.get(rel_path)

        # O(1) Skip for unchanged files in warm sync
        if existing_doc_hash is not None and existing_doc_hash == doc_hash:
            continue

        # Document is new or altered: discover grammar & classify
        lang, procedure = identify_content_grammar(f_path)
        role = "source"

        if procedure == "ambiguous":
            classification = run_classify_file(rel_path, content[:1500])
            lang = classification.detected_language
            procedure = classification.target_procedure
            role = classification.primary_role

        if lang:
            file_lang_map[rel_path] = lang

        meta = {
            "file_path": rel_path,
            "project_name": project_name,
            "language": lang or "unknown",
            "role": role,
            "procedure": procedure or "codesplit",
        }

        doc = Document(
            text=content,
            id_=rel_path,
            metadata=meta,
        )

        # Remove previous version records from docstore and duckdb if updating
        if existing_doc_hash is not None:
            try:
                index.delete_ref_doc(rel_path, delete_from_docstore=True)
            except Exception:
                pass
            purge_duckdb_file_records(duckdb_path, rel_path)

        # Split into AST or text nodes
        nodes = get_nodes_for_document(doc, language=lang, procedure=procedure)
        batch_nodes.extend(nodes)
        batch_docs.append(doc)
        updated_hashes[rel_path] = doc_hash
        modified_paths.append(rel_path)

    # Ingest all new/updated nodes in a SINGLE batch operation
    if batch_nodes:
        sys.stderr.write(f"[Sextant] Ingesting {len(batch_nodes)} nodes from {len(modified_paths)} files in batch...\n")
        sys.stderr.flush()
        index.insert_nodes(batch_nodes)
        docstore.add_documents(batch_docs)

    # 5. Purge removed files from docstore, vector store, and hash store
    all_stored_doc_ids = set(stored_hashes.keys())
    deleted_paths = list(all_stored_doc_ids - current_doc_ids)

    for del_id in deleted_paths:
        try:
            index.delete_ref_doc(del_id, delete_from_docstore=True)
        except Exception:
            pass
        try:
            vector_store.delete(del_id)
        except Exception:
            pass
        purge_duckdb_file_records(duckdb_path, del_id)
        updated_hashes.pop(del_id, None)

    # Persist updated file hashes
    with open(hash_store_path, "w", encoding="utf-8") as f:
        json.dump(updated_hashes, f, indent=2)

    # 6. Update skeleton.md
    if is_cold_start:
        generate_full_skeleton(p_path, candidate_files, cache_dir, file_languages=file_lang_map)
    elif modified_paths:
        patch_project_skeleton(p_path, modified_paths, cache_dir, file_languages=file_lang_map)

    # 7. Persist updated storage state
    persist_storage(cache_dir, docstore)

    elapsed = time.time() - start_time
    mode_str = "cold_start" if is_cold_start else "incremental_sync"

    report = SyncReport(
        project_name=project_name,
        mode=mode_str,
        total_files=len(candidate_files),
        indexed_files=len(modified_paths),
        skipped_files=len(candidate_files) - len(modified_paths),
        deleted_files=len(deleted_paths),
        elapsed_seconds=round(elapsed, 3),
        modified_paths=modified_paths,
    )

    return report, index
