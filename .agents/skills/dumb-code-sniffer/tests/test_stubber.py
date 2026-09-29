# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AST-based interface stub extraction and hierarchical deduplication."""

import unittest
from pathlib import Path

from scripts.engine.parser import TreeSitterParserPool
from scripts.engine.stubber import ASTStubExtractor
from scripts.models.contracts import SymbolKind


class TestASTStubExtractor(unittest.TestCase):
    """Verify zero information loss and body elision across Python and Rust stubs."""

    def setUp(self) -> None:
        self.pool = TreeSitterParserPool()
        self.stubber = ASTStubExtractor(self.pool)

    def test_python_class_stub_extraction(self) -> None:
        code = b"""
@dataclass
class ServiceWorker(BaseWorker):
    \"\"\"Background worker service.\"\"\"
    worker_id: str
    max_retries: int = 3

    def __init__(self, name: str) -> None:
        self.name = name
        self.state = "idle"

    async def execute_task(self, task_id: str, timeout: float = 30.0) -> bool:
        \"\"\"Run the assigned task.\"\"\"
        for i in range(10):
            print(i)
        return True
"""
        stub = self.stubber.extract_stub(code, "python")
        # Invariants:
        # 1. Preserves class declaration and superclasses
        self.assertIn("class ServiceWorker(BaseWorker):", stub)
        # 2. Preserves docstring
        self.assertIn('"""Background worker service."""', stub)
        # 3. Preserves attributes
        self.assertIn("worker_id: str", stub)
        self.assertIn("max_retries: int = 3", stub)
        # 4. Preserves method signatures and return types
        self.assertIn("def __init__(self, name: str) -> None: ...", stub)
        self.assertIn("async def execute_task(self, task_id: str, timeout: float = 30.0) -> bool: ...", stub)
        # 5. Implementation bodies are elided
        self.assertNotIn("for i in range(10):", stub)
        self.assertNotIn('self.state = "idle"', stub)

    def test_python_standalone_function_stub(self) -> None:
        code = b"""
def calculate_metrics(values: list[float], scale: float = 1.0) -> dict[str, float]:
    \"\"\"Calculate basic statistical metrics.\"\"\"
    total = sum(values) * scale
    return {"sum": total, "avg": total / len(values)}
"""
        stub = self.stubber.extract_stub(code, "python")
        self.assertIn("def calculate_metrics(values: list[float], scale: float = 1.0) -> dict[str, float]: ...", stub)
        self.assertNotIn("total = sum(values)", stub)

    def test_rust_function_and_impl_stub(self) -> None:
        code = b"""
impl NetworkClient {
    pub fn connect(&self, endpoint: &str) -> Result<(), NetworkError> {
        let socket = open_socket(endpoint);
        Ok(())
    }
}

pub fn parse_header(raw: &[u8]) -> Option<Header> {
    if raw.is_empty() {
        None
    } else {
        Some(Header::new(raw))
    }
}
"""
        stub = self.stubber.extract_stub(code, "rust")
        self.assertIn("impl NetworkClient {", stub)
        self.assertIn("pub fn connect(&self, endpoint: &str) -> Result<(), NetworkError>;", stub)
        self.assertIn("pub fn parse_header(raw: &[u8]) -> Option<Header>;", stub)
        self.assertNotIn("open_socket(endpoint)", stub)
        self.assertNotIn("raw.is_empty()", stub)

    def test_contained_symbol_names_extraction(self) -> None:
        code = b"""
class DataProcessor:
    def process_item(self, item: str) -> bool:
        return True

    def validate_schema(self, data: bytes) -> None:
        pass
"""
        members = self.stubber.extract_contained_symbol_names(code, "python")
        self.assertEqual(members, {"process_item", "validate_schema"})

    def test_symbol_kind_from_str_ast_mapping(self) -> None:
        self.assertEqual(SymbolKind.from_str("function_definition"), SymbolKind.FUNCTION)
        self.assertEqual(SymbolKind.from_str("class_definition"), SymbolKind.CLASS)
        self.assertEqual(SymbolKind.from_str("struct_item"), SymbolKind.STRUCT)
        self.assertEqual(SymbolKind.from_str("enum_item"), SymbolKind.ENUM)
        self.assertEqual(SymbolKind.from_str("impl_item"), SymbolKind.INTERFACE)
        self.assertEqual(SymbolKind.from_str("trait_item"), SymbolKind.TRAIT)


if __name__ == "__main__":
    unittest.main()
