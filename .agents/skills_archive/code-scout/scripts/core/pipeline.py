"""LlamaIndex Ingestion pipeline with Tree-sitter AST Scope Breadcrumbs and Zero Rule-Base."""

import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from llama_index.core import Document
from llama_index.core.node_parser import CodeSplitter, SentenceSplitter
from llama_index.core.schema import TextNode

from .config import load_config


# Supported AST source code language bindings
CODE_EXTENSIONS: Dict[str, str] = {
    ".py": "python",
    ".rs": "rust",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".c": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",
    ".go": "go",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".java": "java",
    ".sh": "bash",
    ".bash": "bash",
}

# Declarative domain specifications and config formats (excluded from vector chunking, registered for direct reading)
DECLARATIVE_SPEC_EXTS = {
    ".urdf", ".xacro", ".yaml", ".yml", ".toml", ".json", ".xml", ".cmake"
}

# Directories to ignore
IGNORE_DIRS = {
    ".git",
    "target",
    "build",
    ".cache",
    ".code-scout-cache",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".idea",
    ".vscode",
}

# Large binary extensions to ignore
IGNORE_EXTS = {
    ".stl",
    ".dae",
    ".obj",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".onnx",
    ".pt",
    ".pth",
    ".bin",
    ".tar",
    ".gz",
    ".zip",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
}


def get_workspace_root() -> Path:
    """Find the workspace root directory containing .agents or .git."""
    curr = Path(__file__).resolve()
    for parent in curr.parents:
        if (parent / ".agents").exists() or (parent / ".git").exists():
            return parent
    return Path.cwd().resolve()


def extract_scope_breadcrumb(tree: Any, line: int, col: int, language: str) -> str:
    """Extract AST scope breadcrumbs (class/struct/function hierarchy) from Tree-sitter AST."""
    if not tree:
        return "module"

    point = (max(0, line - 1), col)
    node = tree.root_node
    scopes: List[str] = []

    type_configs: Dict[str, Dict[str, Tuple[str, str]]] = {
        "python": {
            "class_definition": ("class", "name"),
            "function_definition": ("def", "name"),
        },
        "rust": {
            "impl_item": ("impl", "type"),
            "struct_item": ("struct", "name"),
            "trait_item": ("trait", "name"),
            "function_item": ("fn", "name"),
        },
        "cpp": {
            "class_specifier": ("class", "name"),
            "struct_specifier": ("struct", "name"),
            "function_definition": ("func", "declarator"),
        },
        "go": {
            "type_spec": ("type", "name"),
            "function_declaration": ("func", "name"),
            "method_declaration": ("method", "name"),
        },
        "typescript": {
            "class_declaration": ("class", "name"),
            "function_declaration": ("function", "name"),
            "method_definition": ("method", "name"),
        },
        "javascript": {
            "class_declaration": ("class", "name"),
            "function_declaration": ("function", "name"),
            "method_definition": ("method", "name"),
        },
    }

    cfg = type_configs.get(language, {})
    current = node

    while current:
        matched_child = None
        for child in current.children:
            if child.start_point <= point <= child.end_point:
                if child.type in cfg:
                    prefix, name_field = cfg[child.type]
                    name_node = child.child_by_field_name(name_field)
                    if name_node:
                        name_text = name_node.text.decode("utf-8", errors="replace").split("(")[0].strip()
                    else:
                        name_text = child.type
                    scopes.append(f"{prefix} {name_text}")
                matched_child = child
                break
        current = matched_child

    return " > ".join(scopes) if scopes else "module"


def reconnaissance_project(
    project_path: Path | str,
    ignore_dirs: Optional[List[str]] = None,
    manifest_files: Optional[List[str]] = None,
    doc_files: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Perform deterministic reconnaissance based on explicit Main Agent findings."""
    proj_path = Path(project_path).resolve()
    if not proj_path.exists() or not proj_path.is_dir():
        raise ValueError(f"Target path does not exist or is not a directory: {proj_path}")

    ws_root = get_workspace_root()
    try:
        rel_project_path = str(proj_path.relative_to(ws_root))
    except ValueError:
        rel_project_path = str(proj_path)

    # 1. Read explicitly specified manifests
    manifests: Dict[str, str] = {}
    if manifest_files:
        for m_name in manifest_files:
            m_path = (proj_path / m_name).resolve()
            if m_path.exists() and m_path.is_file() and m_path.stat().st_size < 1_000_000:
                try:
                    with open(m_path, "r", encoding="utf-8", errors="replace") as mf:
                        manifests[m_name] = mf.read()
                except Exception:
                    pass

    # 2. Read explicitly specified documentation
    documents: Dict[str, str] = {}
    if doc_files:
        for d_name in doc_files:
            d_path = (proj_path / d_name).resolve()
            if d_path.exists() and d_path.is_file():
                try:
                    with open(d_path, "r", encoding="utf-8", errors="replace") as df:
                        documents[d_name] = df.read()
                except Exception:
                    pass
    else:
        # Fallback: check README.md if none provided
        readme_path = proj_path / "README.md"
        if readme_path.exists() and readme_path.is_file():
            try:
                with open(readme_path, "r", encoding="utf-8", errors="replace") as rf:
                    documents["README.md"] = rf.read()
            except Exception:
                pass

    # 3. Discover source files and declarative spec files in a single pass
    ext_counter = Counter()
    total_files = 0
    rel_source_files: List[str] = []
    declarative_specs: List[str] = []

    effective_ignore_dirs = set(IGNORE_DIRS)
    if ignore_dirs:
        for idir in ignore_dirs:
            effective_ignore_dirs.add(idir.strip("/\\"))

    for root, dirs, files in os.walk(proj_path):
        # Prune ignored and hidden directories
        dirs[:] = [
            d for d in dirs
            if d not in effective_ignore_dirs
            and not d.startswith(".")
            and str(Path(root, d).relative_to(proj_path)) not in effective_ignore_dirs
        ]
        for file in files:
            file_path = Path(root) / file
            ext = file_path.suffix.lower()
            if ext in IGNORE_EXTS or ext.endswith("~"):
                continue

            try:
                rel_file = str(file_path.relative_to(proj_path))
            except ValueError:
                rel_file = str(file_path)

            if ext in CODE_EXTENSIONS:
                ext_counter[ext] += 1
                rel_source_files.append(rel_file)
                total_files += 1
            elif ext in DECLARATIVE_SPEC_EXTS or file == "CMakeLists.txt":
                declarative_specs.append(rel_file)

    # Detect dominant language among pure code files
    lang_weights = Counter()
    for ext, count in ext_counter.items():
        lang = CODE_EXTENSIONS.get(ext)
        if lang:
            lang_weights[lang] += count

    if lang_weights:
        dominant_lang = lang_weights.most_common(1)[0][0]
    elif len(declarative_specs) > 0:
        dominant_lang = "declarative_spec"
    else:
        dominant_lang = "mixed"

    # Top-level entries
    top_level_entries: List[str] = []
    try:
        for entry in sorted(proj_path.iterdir()):
            if entry.name.startswith("."):
                continue
            suffix = "/" if entry.is_dir() else ""
            top_level_entries.append(f"{entry.name}{suffix}")
    except Exception:
        pass

    return {
        "project_path": rel_project_path,
        "project_name": proj_path.name,
        "dominant_lang": dominant_lang,
        "total_source_files": total_files,
        "extension_distribution": dict(ext_counter),
        "manifests": manifests,
        "manifest_files": sorted(list(manifests.keys())),
        "top_level_entries": top_level_entries,
        "source_files": sorted(rel_source_files),
        "declarative_specs": sorted(declarative_specs),
        "documents": documents,
    }


def _compute_line_numbers(full_text: str, start_char: int, end_char: int) -> Tuple[int, int]:
    """Compute 1-based start_line and end_line from character offsets."""
    if not full_text:
        return 1, 1

    clamped_start = max(0, min(start_char, len(full_text)))
    clamped_end = max(clamped_start, min(end_char, len(full_text)))

    start_line = full_text[:clamped_start].count("\n") + 1
    chunk_newlines = full_text[clamped_start:clamped_end].count("\n")
    end_line = start_line + chunk_newlines

    return start_line, end_line


def build_project_nodes(
    project_path: Path | str,
    project_name: Optional[str] = None,
    recon_info: Optional[Dict[str, Any]] = None,
    ignore_dirs: Optional[List[str]] = None,
) -> List[TextNode]:
    """Load, AST-split, and enrich code nodes with scope breadcrumbs and 1-based lines."""
    proj_path = Path(project_path).resolve()
    p_name = project_name or proj_path.name

    recon = recon_info or reconnaissance_project(proj_path, ignore_dirs=ignore_dirs)
    source_files = recon.get("source_files", [])

    if not source_files:
        return []

    try:
        import tree_sitter_language_pack as tslp
    except ImportError:
        tslp = None

    cached_code_splitters: Dict[str, Any] = {}
    cached_ts_parsers: Dict[str, Any] = {}
    text_splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=128)

    ws_root = get_workspace_root()
    all_nodes: List[TextNode] = []
    total_files = len(source_files)
    log_interval = max(10, total_files // 4) if total_files > 20 else 5

    for idx, rel_file in enumerate(source_files, 1):
        file_path = proj_path / rel_file
        if not file_path.exists() or not file_path.is_file():
            continue

        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                full_text = f.read()
        except Exception:
            continue

        if not full_text.strip():
            continue

        ext = file_path.suffix.lower()
        lang = CODE_EXTENSIONS.get(ext)

        # Select parser: official LlamaIndex CodeSplitter for source code, fallback to text_splitter
        parser = text_splitter
        ts_tree = None
        if lang and tslp is not None:
            if lang not in cached_code_splitters:
                try:
                    if tslp.has_language(lang):
                        cached_code_splitters[lang] = CodeSplitter.from_defaults(
                            language=lang,
                            chunk_lines=40,
                            chunk_lines_overlap=10,
                            max_chars=1500,
                        )
                        cached_ts_parsers[lang] = tslp.get_parser(lang)
                    else:
                        cached_code_splitters[lang] = text_splitter
                except Exception:
                    cached_code_splitters[lang] = text_splitter
            parser = cached_code_splitters.get(lang, text_splitter)
            ts_parser = cached_ts_parsers.get(lang)
            if ts_parser:
                try:
                    ts_tree = ts_parser.parse(full_text.encode("utf-8"))
                except Exception:
                    ts_tree = None

        doc = Document(text=full_text, metadata={"file_path": str(file_path)})
        try:
            doc_nodes = parser.get_nodes_from_documents([doc])
        except Exception:
            doc_nodes = text_splitter.get_nodes_from_documents([doc])

        try:
            ws_rel_path = file_path.relative_to(ws_root)
        except ValueError:
            ws_rel_path = file_path

        for node in doc_nodes:
            text_stripped = (node.text or "").strip()
            if not text_stripped:
                continue

            start_char = getattr(node, "start_char_idx", 0) or 0
            end_char = getattr(node, "end_char_idx", len(node.text)) or len(node.text)
            start_line, end_line = _compute_line_numbers(full_text, start_char, end_char)

            # Extract AST scope breadcrumb (class > def hierarchy)
            scope = "module"
            if ts_tree and lang:
                try:
                    scope = extract_scope_breadcrumb(ts_tree, start_line, 0, lang)
                except Exception:
                    scope = "module"

            # Enrich node metadata
            node.metadata["project_name"] = p_name
            node.metadata["file_path"] = str(ws_rel_path)
            node.metadata["relative_path"] = str(rel_file)
            node.metadata["start_line"] = start_line
            node.metadata["end_line"] = max(start_line, end_line)
            node.metadata["scope"] = scope
            node.metadata["ext"] = ext

            # Ensure file_path and scope are included in EMBED text, while line numbers/ext are excluded
            node.excluded_embed_metadata_keys = ["project_name", "start_line", "end_line", "ext", "relative_path"]
            node.excluded_llm_metadata_keys = ["project_name", "start_line", "end_line", "ext", "relative_path"]

            all_nodes.append(node)

        if idx % log_interval == 0 or idx == total_files:
            pct = (idx / total_files) * 100.0
            print(f"    - [Chunking] {idx}/{total_files} files processed ({len(all_nodes)} chunks, {pct:.1f}%)...", flush=True)

    return all_nodes
