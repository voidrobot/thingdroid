"""Deterministic Tree-sitter AST and Kinematics syntax slicer for code-scout.

Extracts interfaces, classes, traits, functions, and kinematics hierarchies,
truncating execution bodies into `...` or `{ ... }` to generate lightweight skeletons.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import xml.etree.ElementTree as ET

import tree_sitter_language_pack as tslp
from tree_sitter import Node, Parser

from core.dependencies import build_project_dependency_graph


# Cached parsers
_PARSERS: Dict[str, Parser] = {}


def _get_parser(lang_name: str) -> Parser:
    """Retrieve or instantiate a cached Tree-sitter Parser for a given language."""
    if lang_name not in _PARSERS:
        lang = tslp.get_language(lang_name)
        _PARSERS[lang_name] = Parser(lang)
    return _PARSERS[lang_name]


def strip_ast_comments_in_range(node: Node, source_bytes: bytes, start_b: int, end_b: int) -> str:
    """Extract node text within [start_b, end_b] while excising all Tree-sitter comment nodes."""
    comment_spans = []

    def find_comments(n: Node) -> None:
        if "comment" in n.type and n.start_byte >= start_b and n.end_byte <= end_b:
            comment_spans.append((n.start_byte, n.end_byte))
        for child in n.children:
            find_comments(child)

    find_comments(node)
    comment_spans.sort()

    parts = []
    curr = start_b
    for s, e in comment_spans:
        if s > curr:
            parts.append(source_bytes[curr:s].decode("utf-8", errors="replace"))
        curr = max(curr, e)
    if curr < end_b:
        parts.append(source_bytes[curr:end_b].decode("utf-8", errors="replace"))

    raw_text = "".join(parts)
    raw_lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
    return " ".join(raw_lines)


def strip_ast_comments(node: Node, source_bytes: bytes) -> str:
    """Extract complete node text while excising all Tree-sitter comment nodes."""
    comment_spans = []

    def find_comments(n: Node) -> None:
        if "comment" in n.type:
            comment_spans.append((n.start_byte, n.end_byte))
        for child in n.children:
            find_comments(child)

    find_comments(node)
    comment_spans.sort()

    parts = []
    curr = node.start_byte
    for s, e in comment_spans:
        if s > curr:
            parts.append(source_bytes[curr:s].decode("utf-8", errors="replace"))
        curr = max(curr, e)
    if curr < node.end_byte:
        parts.append(source_bytes[curr:node.end_byte].decode("utf-8", errors="replace"))

    raw_text = "".join(parts)
    raw_lines = [l.rstrip() for l in raw_text.splitlines() if l.strip()]
    return "\n".join(raw_lines)


def normalize_body_indentation(text: str, base_indent: int = 0) -> str:
    """Normalize indentation of multiline structs/enums/interfaces."""
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    if not lines:
        return ""
    if len(lines) == 1:
        return "    " * base_indent + lines[0].strip()

    result = ["    " * base_indent + lines[0].strip()]
    for l in lines[1:-1]:
        result.append("    " * (base_indent + 1) + l.strip())
    result.append("    " * base_indent + lines[-1].strip())
    return "\n".join(result)


def slice_python_source(source_bytes: bytes) -> str:
    """Extract Python classes, methods, functions, omitting bodies and comments."""
    parser = _get_parser("python")
    tree = parser.parse(source_bytes)
    lines: List[str] = []

    def walk(node: Node, indent: int = 0) -> None:
        for child in node.children:
            if child.type == "decorated_definition":
                decorators = []
                target_def = None
                for sub in child.children:
                    if sub.type == "decorator":
                        decorators.append(source_bytes[sub.start_byte:sub.end_byte].decode("utf-8", errors="replace").strip())
                    elif sub.type in ("class_definition", "function_definition", "async_function_definition"):
                        target_def = sub
                for dec in decorators:
                    lines.append("    " * indent + dec)
                if target_def:
                    process_def(target_def, indent)
            elif child.type in ("class_definition", "function_definition", "async_function_definition"):
                process_def(child, indent)

    def process_def(def_node: Node, indent: int) -> None:
        block_node = None
        header_end = def_node.end_byte
        for sub in def_node.children:
            if sub.type == "block":
                block_node = sub
                header_end = sub.start_byte
                break
        header_text = strip_ast_comments_in_range(def_node, source_bytes, def_node.start_byte, header_end)
        lines.append("    " * indent + header_text)

        if def_node.type == "class_definition" and block_node:
            walk(block_node, indent + 1)
        else:
            lines.append("    " * (indent + 1) + "...")

    walk(tree.root_node, 0)
    if not lines:
        text_lines = source_bytes.decode("utf-8", errors="replace").splitlines()
        meaningful = [l for l in text_lines if l.strip() and not l.strip().startswith("#")][:15]
        return "\n".join(meaningful) if meaningful else "# (No class/function declarations)"
    return "\n".join(lines)


def slice_rust_source(source_bytes: bytes) -> str:
    """Extract Rust structs, enums, traits, impl blocks, and public function signatures without comments."""
    parser = _get_parser("rust")
    tree = parser.parse(source_bytes)
    lines: List[str] = []

    def walk(node: Node, indent: int = 0) -> None:
        for child in node.children:
            t = child.type
            if t in ("struct_item", "enum_item", "type_item"):
                lines.append(normalize_body_indentation(strip_ast_comments(child, source_bytes), indent))
            elif t in ("trait_item", "impl_item"):
                header_end = child.end_byte
                body_node = None
                for sub in child.children:
                    if sub.type == "declaration_list":
                        body_node = sub
                        header_end = sub.start_byte
                        break
                header_text = strip_ast_comments_in_range(child, source_bytes, child.start_byte, header_end)
                lines.append("    " * indent + header_text + " {")
                if body_node:
                    walk(body_node, indent + 1)
                lines.append("    " * indent + "}")
            elif t == "function_item":
                header_end = child.end_byte
                has_body = False
                for sub in child.children:
                    if sub.type == "block":
                        header_end = sub.start_byte
                        has_body = True
                        break
                header_text = strip_ast_comments_in_range(child, source_bytes, child.start_byte, header_end)
                if has_body:
                    lines.append("    " * indent + header_text + " { ... }")
                else:
                    lines.append("    " * indent + header_text + ";")

    walk(tree.root_node, 0)
    return "\n".join(lines)


def slice_cpp_source(source_bytes: bytes) -> str:
    """Extract C/C++ classes, structs, namespaces, and function signatures without comments."""
    parser = _get_parser("cpp")
    tree = parser.parse(source_bytes)
    lines: List[str] = []

    def walk(node: Node, indent: int = 0) -> None:
        for child in node.children:
            t = child.type
            if t == "namespace_definition":
                header_end = child.end_byte
                body_node = None
                for sub in child.children:
                    if sub.type == "declaration_list":
                        body_node = sub
                        header_end = sub.start_byte
                        break
                header_text = strip_ast_comments_in_range(child, source_bytes, child.start_byte, header_end)
                lines.append("    " * indent + header_text + " {")
                if body_node:
                    walk(body_node, indent + 1)
                lines.append("    " * indent + "}")
            elif t in ("class_specifier", "struct_specifier"):
                header_end = child.end_byte
                body_node = None
                for sub in child.children:
                    if sub.type == "field_declaration_list":
                        body_node = sub
                        header_end = sub.start_byte
                        break
                header_text = strip_ast_comments_in_range(child, source_bytes, child.start_byte, header_end)
                lines.append("    " * indent + header_text + " {")
                if body_node:
                    walk(body_node, indent + 1)
                lines.append("    " * indent + "};")
            elif t == "function_definition":
                header_end = child.end_byte
                for sub in child.children:
                    if sub.type == "compound_statement":
                        header_end = sub.start_byte
                        break
                header_text = strip_ast_comments_in_range(child, source_bytes, child.start_byte, header_end)
                lines.append("    " * indent + header_text + " { ... }")
            elif t in ("declaration", "field_declaration"):
                lines.append(normalize_body_indentation(strip_ast_comments(child, source_bytes), indent))

    walk(tree.root_node, 0)
    return "\n".join(lines)


def slice_urdf_kinematics(content_str: str) -> str:
    """Extract robot name, links list, and joint parent-child tree from URDF/Xacro."""
    try:
        root = ET.fromstring(content_str)
    except Exception as e:
        return f"# [Kinematics Parse Error]: {e}"

    robot_name = root.attrib.get("name", "robot")
    links = [l.attrib.get("name", "unknown") for l in root.findall("link")]
    joints = []
    for j in root.findall("joint"):
        j_name = j.attrib.get("name", "unknown")
        j_type = j.attrib.get("type", "unknown")
        parent = j.find("parent").attrib.get("link", "") if j.find("parent") is not None else ""
        child = j.find("child").attrib.get("link", "") if j.find("child") is not None else ""
        joints.append(f"  - `{j_name}` ({j_type}): `{parent}` -> `{child}`")

    output = [
        f"**Robot Name**: `{robot_name}`",
        f"**Total Links ({len(links)})**: {', '.join(f'`{l}`' for l in links[:12])}" + ("..." if len(links) > 12 else ""),
        f"**Kinematic Joints ({len(joints)})**:",
    ]
    output.extend(joints[:25])
    if len(joints) > 25:
        output.append(f"  - ... and {len(joints) - 25} more joints")
    return "\n".join(output)


def slice_bash_source(source_bytes: bytes) -> str:
    """Extract Bash functions and exported variables without comments, omitting bodies."""
    try:
        parser = _get_parser("bash")
        tree = parser.parse(source_bytes)
    except Exception:
        text_lines = [l for l in source_bytes.decode("utf-8", errors="replace").splitlines() if l.strip() and not l.strip().startswith("#")]
        return "\n".join(text_lines[:25]) if text_lines else "# (Empty script)"

    lines: List[str] = []
    for child in tree.root_node.children:
        if child.type == "function_definition":
            header_end = child.end_byte
            for sub in child.children:
                if sub.type == "compound_statement":
                    header_end = sub.start_byte
                    break
            header = strip_ast_comments_in_range(child, source_bytes, child.start_byte, header_end)
            lines.append(f"{header} {{ ... }}")
        elif child.type == "variable_assignment":
            var_text = source_bytes[child.start_byte:child.end_byte].decode("utf-8", errors="replace").strip()
            var_name = var_text.split("=")[0].strip()
            if var_name.isupper() and len(lines) < 20:
                lines.append(var_text)

    if not lines:
        text_lines = [l for l in source_bytes.decode("utf-8", errors="replace").splitlines() if l.strip() and not l.strip().startswith("#")]
        return "\n".join(text_lines[:25]) if text_lines else "# (Empty script)"
    return "\n".join(lines)


def slice_ts_js_source(source_bytes: bytes, is_ts: bool = True) -> str:
    """Extract TypeScript/JavaScript interfaces, types, classes, and function signatures without comments."""
    try:
        parser = _get_parser("typescript" if is_ts else "javascript")
        tree = parser.parse(source_bytes)
    except Exception:
        text_lines = [l for l in source_bytes.decode("utf-8", errors="replace").splitlines() if l.strip() and not l.strip().startswith("//")]
        return "\n".join(text_lines[:25])

    lines: List[str] = []

    def walk(node: Node, indent: int = 0) -> None:
        for child in node.children:
            t = child.type
            if t == "export_statement":
                for sub in child.children:
                    if sub.type != "export":
                        walk_item(sub, indent, prefix="export ")
            else:
                walk_item(child, indent)

    def walk_item(node: Node, indent: int, prefix: str = "") -> None:
        t = node.type
        if t in ("interface_declaration", "type_alias_declaration"):
            lines.append(normalize_body_indentation(prefix + strip_ast_comments(node, source_bytes), indent))
        elif t == "class_declaration":
            body = None
            header_end = node.end_byte
            for sub in node.children:
                if sub.type == "class_body":
                    body = sub
                    header_end = sub.start_byte
                    break
            hdr = strip_ast_comments_in_range(node, source_bytes, node.start_byte, header_end)
            lines.append("    " * indent + prefix + hdr + " {")
            if body:
                for sub in body.children:
                    if sub.type in ("method_definition", "public_field_definition"):
                        m_body = None
                        m_hdr_end = sub.end_byte
                        for m_sub in sub.children:
                            if m_sub.type == "statement_block":
                                m_body = m_sub
                                m_hdr_end = m_sub.start_byte
                                break
                        m_hdr = strip_ast_comments_in_range(sub, source_bytes, sub.start_byte, m_hdr_end)
                        lines.append("    " * (indent + 1) + m_hdr + (" { ... }" if m_body else ";"))
            lines.append("    " * indent + "}")
        elif t in ("function_declaration", "generator_function_declaration"):
            header_end = node.end_byte
            for sub in node.children:
                if sub.type == "statement_block":
                    header_end = sub.start_byte
                    break
            hdr = strip_ast_comments_in_range(node, source_bytes, node.start_byte, header_end)
            lines.append("    " * indent + prefix + hdr + " { ... }")

    walk(tree.root_node, 0)
    if not lines:
        text_lines = [l for l in source_bytes.decode("utf-8", errors="replace").splitlines() if l.strip() and not l.strip().startswith("//")]
        return "\n".join(text_lines[:25]) if text_lines else "# (Empty file)"
    return "\n".join(lines)


def slice_go_source(source_bytes: bytes) -> str:
    """Extract Go types, structs, interfaces, functions, and method signatures without comments."""
    try:
        parser = _get_parser("go")
        tree = parser.parse(source_bytes)
    except Exception:
        text_lines = [l for l in source_bytes.decode("utf-8", errors="replace").splitlines() if l.strip() and not l.strip().startswith("//")]
        return "\n".join(text_lines[:25])

    lines: List[str] = []
    for child in tree.root_node.children:
        t = child.type
        if t == "type_declaration":
            lines.append(normalize_body_indentation(strip_ast_comments(child, source_bytes), 0))
        elif t in ("function_declaration", "method_declaration"):
            header_end = child.end_byte
            for sub in child.children:
                if sub.type == "block":
                    header_end = sub.start_byte
                    break
            hdr = strip_ast_comments_in_range(child, source_bytes, child.start_byte, header_end)
            lines.append(f"{hdr} {{ ... }}")

    if not lines:
        text_lines = [l for l in source_bytes.decode("utf-8", errors="replace").splitlines() if l.strip() and not l.strip().startswith("//")]
        return "\n".join(text_lines[:25]) if text_lines else "# (Empty file)"
    return "\n".join(lines)


def slice_source_file(file_path: Path) -> str:
    """Dispatch file to corresponding deterministic AST / kinematics slicer."""
    if not file_path.exists():
        return f"# [File not found: {file_path}]"

    ext = file_path.suffix.lower()
    try:
        if ext == ".py":
            return slice_python_source(file_path.read_bytes())
        elif ext == ".rs":
            return slice_rust_source(file_path.read_bytes())
        elif ext in (".cpp", ".c", ".hpp", ".h", ".cc"):
            return slice_cpp_source(file_path.read_bytes())
        elif ext in (".sh", ".bash"):
            return slice_bash_source(file_path.read_bytes())
        elif ext in (".ts", ".tsx"):
            return slice_ts_js_source(file_path.read_bytes(), is_ts=True)
        elif ext in (".js", ".jsx"):
            return slice_ts_js_source(file_path.read_bytes(), is_ts=False)
        elif ext == ".go":
            return slice_go_source(file_path.read_bytes())
        elif ext in (".urdf", ".xacro"):
            return slice_urdf_kinematics(file_path.read_text(encoding="utf-8", errors="replace"))
        else:
            return ""
    except Exception as e:
        return f"# [AST Slicing Failed]: {e}"


CALLABLE_CODE_EXTENSIONS = {
    ".rs", ".py", ".cpp", ".c", ".hpp", ".h", ".cc",
    ".ts", ".tsx", ".js", ".jsx", ".go", ".sh", ".bash", ".java"
}

EXT_TO_MD_LANG: Dict[str, str] = {
    ".py": "python",
    ".rs": "rust",
    ".cpp": "cpp",
    ".c": "c",
    ".hpp": "cpp",
    ".h": "c",
    ".cc": "cpp",
    ".sh": "bash",
    ".bash": "bash",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".java": "java",
    ".cmake": "cmake",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".urdf": "xml",
    ".xacro": "xml",
    ".html": "html",
    ".css": "css",
}


def assemble_project_skeleton(
    project_path: Path | str,
    all_source_files: List[str],
) -> Dict[str, Any]:
    """Deterministically assemble dependency graph, interface declarations, and kinematics sections.

    Args:
        project_path: Absolute or relative Path to target project
        all_source_files: List of relative file paths from reconnaissance

    Returns:
        Dict containing:
          - "dependency_markdown": str
          - "interfaces_markdown": str
          - "kinematics_markdown": str
          - "dependency_stats": Dict[str, Any]
          - "total_evaluated": int
    """
    proj_path = Path(project_path).resolve()

    # Filter out test files and trivial items
    valid_files: List[str] = []
    kinematics_files: List[str] = []

    for rel_f in all_source_files:
        p = Path(rel_f)
        parts = [part.lower() for part in p.parts]
        if any(part in ("tests", "test", "__pycache__", ".pytest_cache") for part in parts):
            continue
        if p.name.lower().startswith("test_") or p.name.lower().endswith("_test.py"):
            continue

        full_p = proj_path / rel_f
        if not full_p.exists() or not full_p.is_file():
            continue

        # Skip empty __init__.py boilerplate
        if p.name == "__init__.py" and full_p.stat().st_size < 30:
            continue

        ext = p.suffix.lower()
        if ext in (".urdf", ".xacro"):
            kinematics_files.append(rel_f)
        elif ext in CALLABLE_CODE_EXTENSIONS:
            valid_files.append(rel_f)

    # Deterministic Symbol Dependency Graph & PageRank Analysis
    dep_result = build_project_dependency_graph(proj_path, valid_files)
    pagerank_map = dep_result.get("pagerank", {})
    top_ranked = dep_result.get("top_ranked", [])
    rank_lookup = {f: i + 1 for i, (f, _) in enumerate(top_ranked)}

    in_degrees = {}
    g = dep_result.get("graph")
    if g is not None:
        in_degrees = {n: g.in_degree(n) for n in g.nodes()}

    # Sort code files: PageRank score descending
    ordered_code_files = sorted(valid_files, key=lambda f: pagerank_map.get(f, 0.0), reverse=True)

    interface_blocks: List[str] = []
    for rel_f in ordered_code_files:
        full_f = proj_path / rel_f
        sliced = slice_source_file(full_f)
        if not sliced.strip():
            continue

        ext = Path(rel_f).suffix.lower()
        lang_tag = EXT_TO_MD_LANG.get(ext, "")
        
        badges = []
        hub_rank = rank_lookup.get(rel_f, 999)
        in_deg = in_degrees.get(rel_f, 0)
        if hub_rank <= 10 or in_deg >= 3:
            badges.append(f"🏆 [Hub Rank #{hub_rank} | In-Degree: {in_deg}]")

        badge_str = (" " + " ".join(badges)) if badges else ""
        block = f"### `{rel_f}`{badge_str}\n```{lang_tag}\n{sliced.strip()}\n```"
        interface_blocks.append(block)

    # Assemble kinematics blocks
    kinematics_blocks: List[str] = []
    for rel_f in sorted(kinematics_files):
        full_f = proj_path / rel_f
        kin_content = slice_urdf_kinematics(full_f.read_text(encoding="utf-8", errors="replace"))
        kinematics_blocks.append(f"### `{rel_f}` (URDF / Robot Kinematics)\n\n{kin_content}")

    # Build Dependency Markdown section
    dep_md_parts = [
        "### Component Call Graph (Top Cross-Module Dependencies)",
        "",
        dep_result.get("mermaid", ""),
        "",
        "### Key Component Dependencies Table",
        "",
        dep_result.get("table", ""),
    ]
    dependency_markdown = "\n".join(dep_md_parts)

    total_count = len(interface_blocks) + len(kinematics_blocks)
    return {
        "dependency_markdown": dependency_markdown,
        "interfaces_markdown": "\n\n".join(interface_blocks) if interface_blocks else "No interface definitions detected.",
        "kinematics_markdown": "\n\n".join(kinematics_blocks) if kinematics_blocks else "No kinematics models detected.",
        "dependency_stats": {
            "total_nodes": dep_result.get("total_nodes", 0),
            "total_edges": dep_result.get("total_edges", 0),
            "top_hubs": [f for f, _ in top_ranked[:5]],
        },
        "total_evaluated": total_count,
    }

