"""Zero-Assumption content observation and dynamic grammar discovery.

Guiding Principles:
- ZERO ASSUMPTIONS: Never assume project type or language with hardcoded dictionaries.
- Avoid reinventing the wheel: Use standard `binaryornot` for binary detection.
- Fast Path: Query official Tree-sitter registry (`tree_sitter_language_pack`) directly.
- Smart Path: Delegate ambiguous or unparsed declarative specs to NOOA `SemanticClassifier`.
"""

from pathlib import Path
from typing import List, Optional, Tuple

from binaryornot.check import is_binary
import tree_sitter_language_pack as tslp


def is_binary_file(file_path: Path) -> bool:
    """Check whether a physical file contains binary data using industry-standard binaryornot."""
    try:
        return is_binary(str(file_path))
    except Exception:
        return True


def identify_content_grammar(file_path: Path) -> Tuple[Optional[str], str]:
    """Query official Tree-sitter registry for language and AST parser support.
    
    Returns:
        (detected_language, target_procedure)
        target_procedure is 'codesplit', 'textsplit', or 'ambiguous' (delegates to NOOA).
    """
    # 1. Query Tree-sitter registry by path
    lang = tslp.detect_language_from_path(str(file_path))

    # 2. Query Tree-sitter registry by clean extension if path returned None
    if not lang and file_path.suffix:
        clean_ext = file_path.suffix.lstrip(".").lower()
        if clean_ext:
            lang = tslp.detect_language_from_extension(clean_ext)

    # 3. Verify parser availability
    if lang and tslp.has_language(lang):
        if lang in {"markdown"}:
            return lang, "textsplit"
        return lang, "codesplit"

    # 4. Probe Tree-sitter structural parsers directly (JSON, XML, YAML) for unknown extensions
    try:
        head_bytes = file_path.read_bytes()[:1024].strip()
        if head_bytes.startswith((b"{", b"[")):
            p = tslp.get_parser("json")
            if not p.parse(head_bytes).root_node.has_error:
                return "json", "codesplit"
        elif head_bytes.startswith(b"<"):
            p = tslp.get_parser("xml")
            if not p.parse(head_bytes).root_node.has_error:
                return "xml", "codesplit"
        elif head_bytes.startswith(b"[[") or (b"=" in head_bytes[:300] and not head_bytes.startswith(b"{")):
            try:
                p = tslp.get_parser("toml")
                if not p.parse(head_bytes).root_node.has_error:
                    return "toml", "codesplit"
            except Exception:
                pass
        
        # Plain text / license / config conventions
        fname = file_path.name.lower()
        if fname in {"license", "notice", ".gitignore", ".gitattributes", ".nvmrc", "sha256sums"} or file_path.suffix.lower() in {".txt", ".rst", ".doc", ".log"}:
            return None, "textsplit"
    except Exception:
        pass

    # Unrecognized or unsupported by Tree-sitter AST registry: delegate to NOOA
    return None, "ambiguous"


def scan_project_files(
    project_path: Path,
    ignore_dirs: Optional[List[str]] = None,
    max_file_size_bytes: int = 2 * 1024 * 1024,
) -> List[Path]:
    """Recursively collect candidate text files with content-level binary check."""
    ignore_set = {".git"}
    if ignore_dirs:
        for d in ignore_dirs:
            cleaned = d.strip("/").strip()
            if cleaned:
                ignore_set.add(cleaned)

    candidates: List[Path] = []
    abs_project = project_path.resolve()

    for item in abs_project.rglob("*"):
        if not item.is_file():
            continue

        # Check if any parent component matches ignore_set
        rel_parts = item.relative_to(abs_project).parts
        if any(part in ignore_set for part in rel_parts[:-1]):
            continue

        # Check file size (skip gigantic dumps or empty files)
        try:
            if item.stat().st_size > max_file_size_bytes or item.stat().st_size == 0:
                continue
        except OSError:
            continue

        # Reject binary files via binaryornot
        if is_binary_file(item):
            continue

        candidates.append(item)

    return sorted(candidates)
