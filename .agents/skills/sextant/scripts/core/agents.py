"""NOOA-based intelligent micro-agents for Sextant.

Strictly follows NOOA principles:
- PredictStrategy bindings
- Pydantic BaseModel return contracts
- Zero blind truncation
- Pure functional separation of stochastic inference
"""

import asyncio
from typing import Dict, List, Optional

from nooa import Agent, PredictStrategy, strategy
from pydantic import BaseModel, Field

from .config import get_nooa_llm_client
from .contracts import SpecClassification


chat_client = get_nooa_llm_client(is_thinking=False)


def safe_run_async(coro):
    """Safely execute an async coroutine across sync/async boundaries."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import nest_asyncio
        nest_asyncio.apply(loop)
        return loop.run_until_complete(coro)
    else:
        return asyncio.run(coro)


class SemanticClassifier(Agent, llm=chat_client):
    """Micro-agent for semantic classification of ambiguous files and declarative specifications."""

    @strategy(PredictStrategy())
    async def classify_file(
        self,
        file_path: str,
        content_snippet: str,
    ) -> SpecClassification:
        """Classify a file's architectural role and determine the ideal ingestion strategy.
        
        Args:
            file_path: Relative path of the file.
            content_snippet: Beginning lines or representative content of the file.
            
        Returns:
            SpecClassification Pydantic model:
            - is_declarative_spec: True if configuration/schema/robot model/spec, False if executable code.
            - target_procedure: 'codesplit' for code/markup/urdf/xacro with structural tags/functions; 'raw_full' for small concise configs (< 200 lines); 'textsplit' for prose.
            - primary_role: Architectural role (e.g. 'RobotModel', 'Schema', 'Config', 'Source', 'Doc').
            - detected_language: Standard Tree-sitter grammar identifier (e.g. 'xml' for urdf/xacro/launch XML, 'yaml', 'json', 'python', 'cpp', 'rust', 'markdown', 'bash').
        """
        ...


def run_classify_file(file_path: str, snippet: str) -> SpecClassification:
    """Sync wrapper for SemanticClassifier."""
    agent = SemanticClassifier()
    return safe_run_async(agent.classify_file(file_path=file_path, content_snippet=snippet[:1500]))
