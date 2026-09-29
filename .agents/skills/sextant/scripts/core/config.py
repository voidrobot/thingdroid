"""Configuration loader and LLM/Embedding client factories for Sextant."""

import json
import os
from pathlib import Path
from typing import Any, Dict

from llama_index.core import Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai_like import OpenAILike


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config.json"


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load configuration from config.json with environment fallbacks."""
    target_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if target_path.exists():
        with open(target_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    else:
        config = {}

    # Defaults
    config.setdefault("api_base", os.getenv("SEXTANT_API_BASE", "https://voidrobot.asuscomm.com/v1"))
    config.setdefault(
        "api_key",
        os.getenv(
            "VOIDROBOT_API_KEY",
            "sk-700cba9f5c75e862b0c67332cbac06ad3d35404e8234da76",
        ),
    )
    config.setdefault("embedding_model", "qwen3-embedding-8b")
    config.setdefault("chat_model", "qwen3.6-35b-a3b")
    config.setdefault("thinking_model", "qwen3.6-35b-a3b-think")
    config.setdefault("max_concurrency", 2)
    config.setdefault("embed_batch_size", 16)
    config.setdefault("global_cache_dir", ".cache/sextant/vector_store")
    config.setdefault("projects_cache_dir", ".cache/sextant")
    config.setdefault("enable_hybrid_search", True)
    config.setdefault("fusion_mode", "reciprocal_rerank")
    config.setdefault("min_chunk_chars", 25)
    config.setdefault("bm25_persist_dirname", "bm25")
    return config


def get_embedding_model(config: Dict[str, Any] | None = None) -> OpenAIEmbedding:
    """Instantiate LlamaIndex OpenAIEmbedding client."""
    cfg = config or load_config()
    return OpenAIEmbedding(
        model_name=cfg["embedding_model"],
        api_base=cfg["api_base"],
        api_key=cfg["api_key"],
        embed_batch_size=cfg.get("embed_batch_size", 16),
        num_workers=cfg.get("max_concurrency", 1),
        timeout=cfg.get("request_timeout", 30.0),
        max_retries=cfg.get("max_retries", 2),
    )


def get_chat_llm(config: Dict[str, Any] | None = None) -> OpenAILike:
    """Instantiate standard LlamaIndex chat LLM."""
    cfg = config or load_config()
    return OpenAILike(
        model=cfg["chat_model"],
        api_base=cfg["api_base"],
        api_key=cfg["api_key"],
        temperature=0.1,
        max_tokens=4096,
        is_chat_model=True,
        timeout=cfg.get("request_timeout", 30.0),
        max_retries=cfg.get("max_retries", 2),
    )


def get_nooa_llm_client(is_thinking: bool = False, config: Dict[str, Any] | None = None):
    """Instantiate NOOA-compatible LLM client via unifiedllm."""
    from nooa.unifiedllm import get_llm_client

    cfg = config or load_config()
    model_name = cfg["thinking_model"] if is_thinking else cfg["chat_model"]
    return get_llm_client(
        f"openai/{model_name}",
        api_base=cfg["api_base"],
        api_key=cfg["api_key"],
        timeout=cfg.get("request_timeout", 30.0),
    )


def configure_llama_settings(config: Dict[str, Any] | None = None) -> None:
    """Configure global LlamaIndex Settings."""
    cfg = config or load_config()
    Settings.embed_model = get_embedding_model(cfg)
    Settings.llm = get_chat_llm(cfg)


def get_project_cache_dir(project_path: Path | str, config: Dict[str, Any] | None = None) -> Path:
    """Derive isolated cache directory for a given project under .cache/sextant/<project_name>/."""
    cfg = config or load_config()
    p_path = Path(project_path).resolve()
    project_name = p_path.name
    cache_root = Path(cfg.get("projects_cache_dir", ".cache/sextant")).resolve()
    target_dir = cache_root / project_name
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir
