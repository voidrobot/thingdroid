"""Configuration loader and LLM/Embedding client factories for code-scout."""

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
    config.setdefault("api_base", "https://voidrobot.asuscomm.com/v1")
    config.setdefault("api_key", os.getenv("VOIDROBOT_API_KEY", "sk-700cba9f5c75e862b0c67332cbac06ad3d35404e8234da76"))
    config.setdefault("embedding_model", "qwen3-embedding-8b")
    config.setdefault("chat_model", "qwen3.6-35b-a3b")
    config.setdefault("thinking_model", "qwen3.6-35b-a3b-think")
    config.setdefault("max_concurrency", 1)
    config.setdefault("embed_batch_size", 16)
    config.setdefault("global_cache_dir", ".cache/vector_store")
    config.setdefault("projects_cache_dir", ".cache")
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
    )


def get_chat_llm(config: Dict[str, Any] | None = None) -> OpenAILike:
    """Instantiate standard LlamaIndex chat LLM."""
    cfg = config or load_config()
    return OpenAILike(
        model=cfg["chat_model"],
        api_base=cfg["api_base"],
        api_key=cfg["api_key"],
        is_chat_model=True,
        temperature=0.1,
    )


def get_thinking_llm(config: Dict[str, Any] | None = None) -> OpenAILike:
    """Instantiate reasoning/thinking LlamaIndex LLM."""
    cfg = config or load_config()
    return OpenAILike(
        model=cfg["thinking_model"],
        api_base=cfg["api_base"],
        api_key=cfg["api_key"],
        is_chat_model=True,
        temperature=0.1,
    )


def get_nooa_llm_client(is_thinking: bool = False, config: Dict[str, Any] | None = None):
    """Instantiate NOOA UnifiedLLM client for either general chat or deep thinking."""
    from nooa.unifiedllm import get_llm_client

    cfg = config or load_config()
    model_name = cfg["thinking_model"] if is_thinking else cfg["chat_model"]
    # Pass OpenAI-compatible endpoint to litellm
    return get_llm_client(
        f"openai/{model_name}",
        api_base=cfg["api_base"],
        api_key=cfg["api_key"],
    )


def setup_llama_settings(config: Dict[str, Any] | None = None) -> None:
    """Initialize global Settings in LlamaIndex."""
    cfg = config or load_config()
    Settings.embed_model = get_embedding_model(cfg)
    Settings.llm = get_chat_llm(cfg)


def verify_connection() -> bool:
    """Verify endpoint connectivity and model availability."""
    cfg = load_config()
    print(f"[*] Testing connection to: {cfg['api_base']}")

    # 1. Embedding test
    print(f"[*] Testing Embedding model: {cfg['embedding_model']} ...")
    embed_model = get_embedding_model(cfg)
    embedding = embed_model.get_text_embedding("Ping test for code-scout")
    print(f"    [+] Embedding successfully generated! Dimension: {len(embedding)}")

    # 2. General Chat model test
    print(f"[*] Testing Chat model: {cfg['chat_model']} ...")
    chat_llm = get_chat_llm(cfg)
    chat_resp = chat_llm.complete("Reply with 'OK' only.")
    print(f"    [+] Chat response: {chat_resp.text.strip()[:60]}")

    # 3. Thinking model test
    print(f"[*] Testing Thinking model: {cfg['thinking_model']} ...")
    thinking_llm = get_thinking_llm(cfg)
    thinking_resp = thinking_llm.complete("Reply with 'OK' only.")
    print(f"    [+] Thinking response: {thinking_resp.text.strip()[:60]}")

    print("[SUCCESS] All 3 models verified successfully!")
    return True


if __name__ == "__main__":
    verify_connection()
