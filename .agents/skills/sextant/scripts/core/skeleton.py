"""Partial patching engine for skeleton.md architectural interface cache.

Enables sub-second updates on active codebase modifications by replacing only
the altered file AST blocks within the macroscopic skeleton document.
"""

import ast
import re
from pathlib import Path
from typing import List, Optional

import tree_sitter_language_pack as tslp

from .discovery import identify_content_grammar


def extract_python_signatures(content: str) -> List[str]:
    """Extract AST-based definitions for Python files using standard library ast."""
    signatures: List[str] = []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return signatures

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            args_list = [a.arg for a in node.args.args]
            args_str = ", ".join(args_list)
            signatures.append(f"  - `L{node.lineno}`: `{prefix} {node.name}({args_str})`")
        elif isinstance(node, ast.ClassDef):
            bases_str = ", ".join(ast.unparse(b) for b in node.bases)
            class_sig = f"class {node.name}" + (f"({bases_str})" if bases_str else "")
            signatures.append(f"  - `L{node.lineno}`: `{class_sig}`")
            # Include top-level methods inside the class
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                    m_args = ", ".join(a.arg for a in item.args.args)
                    signatures.append(f"    - `L{item.lineno}`: `{m_prefix} {item.name}({m_args})`")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    signatures.append(f"  - `L{node.lineno}`: `{target.id} = ...`")

    return signatures


def extract_tree_sitter_signatures(content_bytes: bytes, language: str) -> List[str]:
    """Extract AST-based structural declarations using tree_sitter_language_pack."""
    signatures: List[str] = []
    try:
        parser = tslp.get_parser(language)
        tree = parser.parse(content_bytes)
    except Exception:
        return signatures

    root = tree.root_node

    # Declarative or statement types worth capturing
    target_types = {
        "function_item", "struct_item", "enum_item", "trait_item", "impl_item", "type_item",  # Rust
        "function_definition", "class_specifier", "struct_specifier", "namespace_definition",  # C/C++
        "element",  # XML / HTML
        "block_mapping_pair",  # YAML
        "section",  # Markdown
    }

    def inspect_node(node, depth=0):
        if depth > 2:
            return
        for child in node.children:
            if child.type in target_types:
                first_line = child.text.split(b"\n")[0].decode("utf-8", errors="replace").strip()
                if first_line and not first_line.startswith(("//", "/*", "#", "<!--")):
                    indent = "  " * (depth + 1)
                    line_no = child.start_point[0] + 1
                    # Truncate overly long lines
                    if len(first_line) > 100:
                        first_line = first_line[:97] + "..."
                    signatures.append(f"{indent}- `L{line_no}`: `{first_line}`")
                
                # Recurse into containers (e.g. XML root element, C++ namespace/class)
                if child.type in {"element", "namespace_definition", "class_specifier", "impl_item"}:
                    inspect_node(child, depth + 1)
            elif child.type in {"document", "translation_unit"}:
                inspect_node(child, depth)

    inspect_node(root)
    return signatures[:50]


def extract_file_signatures(file_path: Path, language: Optional[str] = None) -> List[str]:
    """Extract AST signatures without hardcoded extension rules."""
    signatures: List[str] = []
    try:
        content_bytes = file_path.read_bytes()
        content_str = content_bytes.decode("utf-8", errors="replace")
    except Exception:
        return signatures

    lang = language
    if not lang:
        lang, _ = identify_content_grammar(file_path)

    # 1. Python AST parsing
    if lang == "python" or file_path.suffix.lower() == ".py":
        signatures = extract_python_signatures(content_str)
        if signatures:
            return signatures[:50]

    # 2. Tree-sitter AST parsing for supported languages
    if lang and tslp.has_language(lang):
        signatures = extract_tree_sitter_signatures(content_bytes, lang)
        if signatures:
            return signatures[:50]

    # 3. Fallback for generic markdown headers
    if lang == "markdown" or file_path.suffix.lower() in {".md", ".markdown"}:
        for i, line in enumerate(content_str.splitlines(), start=1):
            if line.startswith(("# ", "## ", "### ")):
                signatures.append(f"  - `L{i}`: `{line.strip()}`")
        return signatures[:30]

    return signatures[:30]


def format_file_skeleton_block(rel_path: str, signatures: List[str]) -> str:
    """Format a single file's interface skeleton block."""
    header = f"### `{rel_path}`\n"
    if not signatures:
        return header + "  *(no top-level signatures detected)*\n\n"
    return header + "\n".join(signatures) + "\n\n"


def generate_full_skeleton(
    project_path: Path,
    candidate_files: List[Path],
    cache_dir: Path,
    file_languages: Optional[dict] = None,
) -> Path:
    """Generate complete skeleton.md during Cold Start."""
    target_file = cache_dir / "skeleton.md"
    blocks: List[str] = [f"# Architectural Interface Skeleton: {project_path.name}\n\n"]
    lang_map = file_languages or {}

    for f in candidate_files:
        rel_path = str(f.relative_to(project_path))
        sigs = extract_file_signatures(f, language=lang_map.get(rel_path))
        blocks.append(format_file_skeleton_block(rel_path, sigs))

    target_file.write_text("".join(blocks), encoding="utf-8")
    return target_file


def patch_project_skeleton(
    project_path: Path,
    modified_paths: List[str],
    cache_dir: Path,
    file_languages: Optional[dict] = None,
) -> None:
    """Partially patch skeleton.md by replacing only modified file blocks in memory."""
    skeleton_file = cache_dir / "skeleton.md"
    lang_map = file_languages or {}

    if not skeleton_file.exists():
        candidates = [project_path / p for p in modified_paths if (project_path / p).exists()]
        generate_full_skeleton(project_path, candidates, cache_dir, file_languages=lang_map)
        return

    content = skeleton_file.read_text(encoding="utf-8", errors="replace")

    for rel_path in modified_paths:
        file_path = project_path / rel_path
        if not file_path.exists():
            # File was deleted: remove block
            pattern = rf"### `{re.escape(rel_path)}`\n(?:(?:  )+- `L\d+`: .*\n)*\n?"
            content = re.sub(pattern, "", content)
            continue

        sigs = extract_file_signatures(file_path, language=lang_map.get(rel_path))
        new_block = format_file_skeleton_block(rel_path, sigs)

        # Regex to locate existing block for this file
        pattern = rf"### `{re.escape(rel_path)}`\n(?:(?:  )+- `L\d+`: .*\n)*\n?"
        if re.search(pattern, content):
            content = re.sub(pattern, new_block, content)
        else:
            content += new_block

    skeleton_file.write_text(content, encoding="utf-8")
