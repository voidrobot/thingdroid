# SPDX-License-Identifier: Apache-2.0
"""NOOA Domain Skill exposing topological inspection tools to DumbCodeSnifferAgent."""

from pathlib import Path
from typing import Any, List
from nooa.skill import Skill

from ..engine.indexer import TreeSitterEngine
from ..models.contracts import FileOutlineElement, SymbolDefinition, SymbolResult


class DumbCodeSnifferSkill(Skill):
    """Topological code inspection tools for cross-file architecture context."""

    __agentdoc_skip__ = True

    def __init__(self, engine: TreeSitterEngine) -> None:
        super().__init__()
        self._engine = engine

    def find_callers(self, target_name: str) -> List[str]:
        """Find places in the codebase that call this function or method.

        Use this to assess the structural blast radius or impact of this code.
        """
        return self._engine.find_callers(target_name.strip())

    def find_callees(self, file_path: Path | str, start_line: int, end_line: int) -> List[str]:
        """List function/method calls made inside this code snippet."""
        if start_line < 1 or end_line < start_line:
            return []
        resolved_path = Path(file_path).resolve().as_posix()
        return self._engine.find_callees(resolved_path, start_line, end_line)

    def search_symbol(self, name: str) -> List[SymbolResult]:
        """Search if a standardized domain model, enum, or type definition already exists in the project.

        Use this to check if primitive types (raw dicts, strings, magic numbers)
        violate existing project abstractions.
        """
        return self._engine.search_symbol(name.strip())

    def get_file_outline(self, file_path: Path | str) -> List[FileOutlineElement]:
        """Get the structural outline (classes, functions, types) of a source file."""
        resolved_path = Path(file_path).resolve().as_posix()
        return self._engine.get_file_outline(resolved_path)

    def get_symbol_definition(self, name: str) -> List[SymbolDefinition]:
        """Retrieve structured symbol definition models for a symbol name across the codebase.

        Use this to inspect exact struct fields, enum variants, or type invariants of external dependencies.
        """
        results = self._engine.search_symbol(name.strip())
        return [
            SymbolDefinition(
                name=r.name,
                kind=r.kind,
                file_path=r.file_path,
                definition_code=r.definition_snippet,
                start_line=r.start_line,
                end_line=r.end_line,
            )
            for r in results
            if r.definition_snippet
        ]
