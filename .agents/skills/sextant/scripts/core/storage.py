"""Storage management for Sextant: DuckDB vector store, LlamaIndex docstore, and BM25."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.duckdb import DuckDBVectorStore

from .config import configure_llama_settings, get_project_cache_dir, load_config


def get_storage_context(
    project_cache_dir: Path,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[StorageContext, DuckDBVectorStore, SimpleDocumentStore]:
    """Build or load LlamaIndex StorageContext backed by DuckDB and SimpleDocumentStore."""
    configure_llama_settings(config)
    duckdb_path = project_cache_dir / "duckdb.db"
    docstore_path = project_cache_dir / "docstore.json"

    # Initialize or open DuckDB vector store
    vector_store = DuckDBVectorStore(
        database_name="duckdb.db",
        persist_dir=str(project_cache_dir.resolve()),
        table_name="documents",
    )

    # Initialize or load SimpleDocumentStore
    if docstore_path.exists():
        docstore = SimpleDocumentStore.from_persist_path(str(docstore_path))
    else:
        docstore = SimpleDocumentStore()

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        docstore=docstore,
    )
    return storage_context, vector_store, docstore


def persist_storage(project_cache_dir: Path, docstore: SimpleDocumentStore) -> None:
    """Persist docstore and index metadata to project cache dir."""
    docstore_path = project_cache_dir / "docstore.json"
    docstore.persist(str(docstore_path))


def build_or_load_index(
    storage_context: StorageContext,
    transformations: Optional[List[Any]] = None,
) -> VectorStoreIndex:
    """Instantiate VectorStoreIndex directly with storage context to preserve docstore."""
    index = VectorStoreIndex(
        nodes=[],
        storage_context=storage_context,
        transformations=transformations or [],
    )
    return index


def get_hybrid_retriever(
    index: VectorStoreIndex,
    all_nodes: List[Any],
    top_k: int = 8,
    config: Optional[Dict[str, Any]] = None,
) -> Any:
    """Create hybrid retriever combining DuckDB dense vector search and BM25 sparse search."""
    cfg = config or load_config()

    dense_retriever = index.as_retriever(similarity_top_k=top_k)

    if not all_nodes or not cfg.get("enable_hybrid_search", True):
        return dense_retriever

    try:
        bm25_retriever = BM25Retriever.from_defaults(
            nodes=all_nodes,
            similarity_top_k=top_k,
        )

        hybrid_retriever = QueryFusionRetriever(
            retrievers=[dense_retriever, bm25_retriever],
            similarity_top_k=top_k,
            num_queries=1,
            mode=cfg.get("fusion_mode", "reciprocal_rerank"),
            use_async=False,
        )
        return hybrid_retriever
    except Exception:
        # Fallback to pure dense vector retriever if BM25 index fails on empty/special nodes
        return dense_retriever
