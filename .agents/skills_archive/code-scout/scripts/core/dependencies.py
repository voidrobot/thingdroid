"""Deterministic Symbol Dependency Graph, Pure-Python PageRank & Call Map Generator.

Extracts definitions and references using Tree-sitter across polyglot languages,
constructs a project-level DiGraph, computes PageRank without scipy dependencies,
and generates Mermaid diagrams and ranked interface views.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import networkx as nx
import tree_sitter_language_pack as tslp
from tree_sitter import Node, Parser


# Cached parsers
_PARSERS: Dict[str, Parser] = {}

# Ignored trivial/common identifiers to avoid noise
_IGNORED_SYMBOLS = {
    # Common Python/Language builtins and conventions
    "self", "cls", "this", "args", "kwargs", "main", "run", "init", "close",
    "get", "set", "true", "false", "none", "null", "print", "len", "str",
    "int", "float", "bool", "list", "dict", "tuple", "set", "path", "os", "sys",
    "value", "key", "data", "name", "type", "error", "item", "node", "msg",
}


def _get_parser(lang_name: str) -> Optional[Parser]:
    """Retrieve or instantiate a cached Tree-sitter Parser."""
    if lang_name not in _PARSERS:
        try:
            lang = tslp.get_language(lang_name)
            _PARSERS[lang_name] = Parser(lang)
        except Exception:
            return None
    return _PARSERS[lang_name]


def extract_file_symbols(file_path: Path) -> Tuple[Set[str], Set[str]]:
    """Extract definitions and references from a source file using Tree-sitter.

    Returns:
        (definitions_set, references_set)
    """
    if not file_path.exists():
        return set(), set()

    ext = file_path.suffix.lower()
    source_bytes = file_path.read_bytes()

    lang_map = {
        ".py": "python",
        ".rs": "rust",
        ".cpp": "cpp", ".c": "c", ".hpp": "cpp", ".h": "c", ".cc": "cpp",
        ".sh": "bash", ".bash": "bash",
        ".ts": "typescript", ".tsx": "typescript",
        ".js": "javascript", ".jsx": "javascript",
        ".go": "go",
    }

    lang_name = lang_map.get(ext)
    if not lang_name:
        return set(), set()

    parser = _get_parser(lang_name)
    if not parser:
        return set(), set()

    try:
        tree = parser.parse(source_bytes)
    except Exception:
        return set(), set()

    defs: Set[str] = set()
    refs: Set[str] = set()

    def get_text(node: Node) -> str:
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def walk_py(node: Node) -> None:
        if node.type in ("class_definition", "function_definition", "async_function_definition"):
            for sub in node.children:
                if sub.type == "identifier":
                    defs.add(get_text(sub))
                    break
        elif node.type == "identifier":
            refs.add(get_text(node))
        for child in node.children:
            walk_py(child)

    def walk_rs(node: Node) -> None:
        if node.type in ("struct_item", "enum_item", "trait_item", "type_item", "function_item"):
            for sub in node.children:
                if sub.type in ("type_identifier", "identifier"):
                    defs.add(get_text(sub))
                    break
        elif node.type in ("identifier", "type_identifier"):
            refs.add(get_text(node))
        for child in node.children:
            walk_rs(child)

    def walk_cpp(node: Node) -> None:
        if node.type in ("class_specifier", "struct_specifier"):
            for sub in node.children:
                if sub.type == "type_identifier":
                    defs.add(get_text(sub))
                    break
        elif node.type == "function_declarator":
            for sub in node.children:
                if sub.type == "identifier":
                    defs.add(get_text(sub))
                    break
        elif node.type in ("identifier", "type_identifier"):
            refs.add(get_text(node))
        for child in node.children:
            walk_cpp(child)

    def walk_bash(node: Node) -> None:
        if node.type == "function_definition":
            for sub in node.children:
                if sub.type == "word":
                    defs.add(get_text(sub))
                    break
        elif node.type in ("command_name", "variable_name"):
            for sub in node.children:
                if sub.type == "word":
                    refs.add(get_text(sub))
        for child in node.children:
            walk_bash(child)

    def walk_ts_js(node: Node) -> None:
        if node.type in ("interface_declaration", "type_alias_declaration", "class_declaration", "function_declaration"):
            for sub in node.children:
                if sub.type in ("type_identifier", "identifier"):
                    defs.add(get_text(sub))
                    break
        elif node.type in ("identifier", "type_identifier"):
            refs.add(get_text(node))
        for child in node.children:
            walk_ts_js(child)

    def walk_go(node: Node) -> None:
        if node.type in ("type_declaration", "function_declaration", "method_declaration"):
            for sub in node.children:
                if sub.type in ("type_identifier", "identifier"):
                    defs.add(get_text(sub))
                    break
        elif node.type in ("identifier", "type_identifier"):
            refs.add(get_text(node))
        for child in node.children:
            walk_go(child)

    dispatch = {
        "python": walk_py,
        "rust": walk_rs,
        "cpp": walk_cpp,
        "c": walk_cpp,
        "bash": walk_bash,
        "typescript": walk_ts_js,
        "javascript": walk_ts_js,
        "go": walk_go,
    }

    walker = dispatch.get(lang_name)
    if walker:
        walker(tree.root_node)

    # Clean trivial symbols
    clean_defs = {s for s in defs if len(s) > 2 and s.lower() not in _IGNORED_SYMBOLS and not s.startswith("__")}
    clean_refs = {s for s in refs if len(s) > 2 and s.lower() not in _IGNORED_SYMBOLS} - clean_defs

    return clean_defs, clean_refs


def compute_pagerank(
    G: nx.DiGraph,
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Dict[str, float]:
    """Pure-Python power-iteration PageRank algorithm without scipy dependency.

    Ensures 100% portable execution regardless of host environment packages.
    """
    nodes = list(G.nodes())
    N = len(nodes)
    if N == 0:
        return {}

    ranks = {n: 1.0 / N for n in nodes}
    for _ in range(max_iter):
        new_ranks = {n: (1.0 - alpha) / N for n in nodes}
        dangling_sum = sum(ranks[n] for n in nodes if G.out_degree(n) == 0)
        dangling_contrib = alpha * dangling_sum / N

        for u in nodes:
            out_deg = G.out_degree(u)
            if out_deg > 0:
                share = (alpha * ranks[u]) / out_deg
                for v in G.successors(u):
                    new_ranks[v] += share
            new_ranks[u] += dangling_contrib

        diff = sum(abs(new_ranks[n] - ranks[n]) for n in nodes)
        ranks = new_ranks
        if diff < tol:
            break

    return ranks


def build_project_dependency_graph(
    project_path: Path | str,
    source_files: List[str],
) -> Dict[str, Any]:
    """Analyze definitions and references across source files, build a DiGraph, and run PageRank."""
    proj_dir = Path(project_path).resolve()
    file_defs: Dict[str, Set[str]] = {}
    file_refs: Dict[str, Set[str]] = {}

    for rel_f in source_files:
        p = proj_dir / rel_f
        d_set, r_set = extract_file_symbols(p)
        if d_set or r_set:
            file_defs[rel_f] = d_set
            file_refs[rel_f] = r_set

    # Global project definitions lookup: symbol -> set of relative file paths
    global_defs: Dict[str, Set[str]] = {}
    for rel_f, d_set in file_defs.items():
        for sym in d_set:
            global_defs.setdefault(sym, set()).add(rel_f)

    # Construct NetworkX DiGraph
    G = nx.DiGraph()
    for rel_f in source_files:
        G.add_node(rel_f)

    edges_data: List[Dict[str, Any]] = []

    for caller, r_set in file_refs.items():
        for sym in r_set:
            if sym in global_defs:
                for callee in global_defs[sym]:
                    if caller != callee:
                        if G.has_edge(caller, callee):
                            G[caller][callee]["weight"] += 1
                            G[caller][callee]["symbols"].add(sym)
                        else:
                            G.add_edge(caller, callee, weight=1, symbols={sym})

    # Record edge list for reporting
    for u, v, data in G.edges(data=True):
        edges_data.append({
            "caller": u,
            "callee": v,
            "weight": data.get("weight", 1),
            "symbols": sorted(list(data.get("symbols", []))),
        })

    # Sort edges by weight descending
    edges_data.sort(key=lambda x: x["weight"], reverse=True)

    # Compute PageRank
    pr = compute_pagerank(G)
    top_ranked = sorted(pr.items(), key=lambda x: x[1], reverse=True)

    # Generate Mermaid Diagram and Markdown Table
    mermaid = generate_mermaid_callgraph(G, edges_data, max_edges=12)
    table = generate_dependency_table(edges_data, max_rows=10)

    return {
        "graph": G,
        "pagerank": pr,
        "top_ranked": top_ranked,
        "edges": edges_data,
        "mermaid": mermaid,
        "table": table,
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
    }


def _clean_node_id(path_str: str) -> str:
    """Generate safe Mermaid node ID from path string."""
    name = Path(path_str).stem
    clean = "".join(c if c.isalnum() else "_" for c in name)
    return clean or "node"


def generate_mermaid_callgraph(
    G: nx.DiGraph,
    edges_data: List[Dict[str, Any]],
    max_edges: int = 12,
) -> str:
    """Generate Mermaid graph TD block visualizing top component call dependencies."""
    if not edges_data:
        return "```mermaid\ngraph TD\n    No_Direct_Internal_Calls[No internal cross-file dependencies detected]\n```"

    lines = ["```mermaid", "graph TD"]
    included_edges = edges_data[:max_edges]
    used_nodes: Set[str] = set()

    for edge in included_edges:
        caller = edge["caller"]
        callee = edge["callee"]
        syms = ", ".join(edge["symbols"][:2])
        label = f"|{syms}|" if syms else ""

        c_id = _clean_node_id(caller)
        t_id = _clean_node_id(callee)
        if c_id == t_id:
            t_id = f"{t_id}_hub"

        lines.append(f'    {c_id}["{caller}"] -->{label} {t_id}["{callee}"]')
        used_nodes.add(c_id)
        used_nodes.add(t_id)

    lines.append("```")
    return "\n".join(lines)


def generate_dependency_table(edges_data: List[Dict[str, Any]], max_rows: int = 10) -> str:
    """Generate Markdown summary table of top component dependencies."""
    if not edges_data:
        return "_No significant internal cross-component references detected._"

    rows = [
        "| Caller Component | Target Hub | Referenced Symbols | Weight |",
        "| :--- | :--- | :--- | :---: |",
    ]
    for edge in edges_data[:max_rows]:
        caller = f"`{edge['caller']}`"
        callee = f"`{edge['callee']}`"
        sym_str = ", ".join(f"`{s}`" for s in edge["symbols"][:3])
        if len(edge["symbols"]) > 3:
            sym_str += f" (+{len(edge['symbols']) - 3} more)"
        rows.append(f"| {caller} | {callee} | {sym_str} | {edge['weight']} |")

    return "\n".join(rows)
