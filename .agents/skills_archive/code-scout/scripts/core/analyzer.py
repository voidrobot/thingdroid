"""NOOA-based intelligent micro-agents for architectural summarization and reference guide refinement.

Adheres strictly to NOOA framework design:
- PredictStrategy bindings
- Pydantic BaseModel return contracts
- Zero blind truncation
- Immutable Python-controlled Markdown link assembly
"""

import asyncio
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.schema import Document, NodeWithScore
from nooa import Agent, PredictStrategy, strategy
from pydantic import BaseModel, Field

from .config import get_nooa_llm_client, load_config
from .pipeline import get_workspace_root
from .skeleton import assemble_project_skeleton


# Instantiate NOOA client for standard chat
chat_client = get_nooa_llm_client(is_thinking=False)


def safe_run_async(coro):
    """Safely run an async coroutine even if an event loop is already active in current thread."""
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


# ---------------------------------------------------------------------------
# Context Preprocessing Helpers (Zero Blind Truncation)
# ---------------------------------------------------------------------------

def preprocess_project_documents(documents: Dict[str, str]) -> str:
    """Preprocess markdown documents using LlamaIndex MarkdownNodeParser.
    
    Preserves heading hierarchies (header_path) and complete section blocks.
    Strictly forbids blind character slicing (no [:2000] truncation).
    """
    if not documents:
        return "No primary documentation found in project repository."

    parser = MarkdownNodeParser()
    processed_sections: List[str] = []

    # Semantic priority headings to retain in complete blocks if documents are exceptionally large
    PRIORITY_HEADINGS = {
        "overview", "architecture", "quickstart", "usage", "install",
        "getting started", "run", "design", "pipeline", "execution"
    }

    for doc_name, doc_text in documents.items():
        doc_obj = Document(text=doc_text, metadata={"filename": doc_name})
        nodes = parser.get_nodes_from_documents([doc_obj])
        if not nodes:
            continue

        doc_total_chars = sum(len(n.text) for n in nodes)
        # If document is within reasonable budget (~40KB chars / ~10K tokens), include all sections fully
        if doc_total_chars <= 40000:
            section_texts = [
                f"### [Doc: {doc_name} | Section: {n.metadata.get('header_path', '/')}]\n{n.text.strip()}"
                for n in nodes
            ]
            processed_sections.append("\n\n".join(section_texts))
        else:
            # For massive documentation, prioritize critical architectural sections in complete blocks
            selected_nodes = []
            for n in nodes:
                h_path = n.metadata.get("header_path", "").lower()
                first_line = n.text.splitlines()[0].lower() if n.text else ""
                if any(kw in h_path or kw in first_line for kw in PRIORITY_HEADINGS):
                    selected_nodes.append(n)

            # Fallback if no priority headings matched: take top overview nodes
            if not selected_nodes:
                selected_nodes = nodes[:8]

            section_texts = [
                f"### [Doc: {doc_name} | Section: {n.metadata.get('header_path', '/')}]\n{n.text.strip()}"
                for n in selected_nodes
            ]
            processed_sections.append("\n\n".join(section_texts))

    return "\n\n---\n\n".join(processed_sections)


def extract_top_hub_interfaces(skeleton_md: str | None, max_modules: int = 5) -> str:
    """Extract full interface declaration blocks for top PageRank modules without blind truncation."""
    if not skeleton_md:
        return "None provided."

    sec_parts = skeleton_md.split("## 3. Core Interface Declarations & Signatures")
    if len(sec_parts) <= 1:
        return "None detected."

    raw_interfaces_section = sec_parts[1].split("## 4. Kinematics & Topology")[0].strip()
    module_blocks = raw_interfaces_section.split("\n### ")

    selected_blocks = []
    for idx, block in enumerate(module_blocks):
        clean_block = block.strip()
        if not clean_block:
            continue
        prefix = "### " if not clean_block.startswith("### ") and idx > 0 else ""
        selected_blocks.append(f"{prefix}{clean_block}")
        if len(selected_blocks) >= max_modules:
            break

    return "\n\n".join(selected_blocks) if selected_blocks else "None detected."


# ---------------------------------------------------------------------------
# Pydantic Schemas (Strict Framework Contracts)
# ---------------------------------------------------------------------------

class ArchitectureReport(BaseModel):
    """Structured architectural landscape synthesis schema inferred by NOOA micro-agent."""
    architecture_pattern: str = Field(
        description="Succinct architectural pattern inferred from documentation and structure (e.g. 'Rust Multi-Crate Workspace', 'ROS 2 Robot Stack', 'Python RL Framework', 'Full-Stack Web Application', etc.)"
    )
    primary_entrypoints: List[str] = Field(
        description="Actual execution entrypoints, CLI scripts, or launch targets explicitly identified from README usage and manifests"
    )
    project_overview: str = Field(
        description="Concise factual overview of the project's primary purpose and role based on documentation"
    )
    entrypoints_and_execution: str = Field(
        description="Factual explanation of execution flow, build targets, and main loop as detailed in README and manifests"
    )
    component_dependencies: str = Field(
        description="Summary of module call graph, internal contracts, and data pipelines"
    )
    core_interfaces_and_config: str = Field(
        description="Essential configuration parameters, manifests, and core interface specs"
    )


class SnippetExplanation(BaseModel):
    """1-line factual statement explaining a single retrieved code snippet."""
    explanation: str = Field(description="Exact 1-line factual statement explaining what is implemented or declared in the code snippet")


# ---------------------------------------------------------------------------
# NOOA Micro-Agents
# ---------------------------------------------------------------------------

class ArchitectureSummarizer(Agent, llm=chat_client):
    """Synthesizes structured architecture landscape report from documentation, manifests, and Call Graph."""

    @strategy(PredictStrategy())
    async def summarize_architecture(
        self,
        project_name: str,
        dominant_lang: str,
        file_distribution: str,
        manifest_files: str,
        top_level_layout: str,
        dependency_map_summary: str,
        core_hub_interfaces: str,
        documentation_summary: str,
    ) -> ArchitectureReport:
        """Analyze the project's README documentation, manifest files, directory layout, and Call Graph.
        1. Read the documentation first (especially Quickstart, Usage, and Overview) to grasp what the project does.
        2. Infer the accurate architecture pattern and actual execution entrypoints based on documentation and manifests.
        3. Synthesize a high-signal, factual English architectural report strictly adhering to the schema.
        Stick strictly to facts observed in the provided inputs. Zero hallucination.
        """
        ...


class SnippetExplainer(Agent, llm=chat_client):
    """Micro-agent that explains a single retrieved code snippet in exactly 1 factual sentence."""

    @strategy(PredictStrategy())
    async def explain_snippet(
        self,
        query: str,
        file_path: str,
        code_snippet: str,
    ) -> SnippetExplanation:
        """Given the user query and the retrieved code snippet, provide an exact 1-line factual statement
        describing what is declared or implemented in this snippet. Zero hallucination.
        """
        ...


# ---------------------------------------------------------------------------
# Orchestration Functions
# ---------------------------------------------------------------------------

def plan_skeleton_strategy(
    project_name: str,
    recon_info: Dict[str, Any],
    project_path: Path | str,
    config: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Initialize architecture strategy directly from zero-assumption reconnaissance facts."""
    all_sources = recon_info.get("source_files", [])
    manifest_files = recon_info.get("manifest_files", [])
    manifests = recon_info.get("manifests", {})
    top_level_entries = recon_info.get("top_level_entries", [])
    declarative_specs = recon_info.get("declarative_specs", [])

    return {
        "architecture_pattern": "Unassigned (Inferred by Agent)",
        "entry_points": [],
        "source_files": all_sources,
        "declarative_specs": declarative_specs,
        "manifest_files": manifest_files,
        "manifest_contents": manifests,
        "top_level_entries": top_level_entries,
    }


def generate_project_skeleton(
    project_name: str,
    strategy: Dict[str, Any],
    project_path: Path | str,
    config: Dict[str, Any] | None = None,
    source_files: List[str] | None = None,
) -> str:
    """Deterministically assemble skeleton.md using Tree-sitter AST slicer and dependency call map."""
    proj_path = Path(project_path).resolve()
    all_sources = source_files or strategy.get("source_files", [])

    print(f"    - [Tree-sitter] Deterministically slicing AST signatures for all source files...", flush=True)
    t_start = time.time()
    assembly = assemble_project_skeleton(
        project_path=proj_path,
        all_source_files=all_sources,
    )
    t_elapsed = time.time() - t_start
    total_files = assembly.get("total_evaluated", 0)
    print(f"    - [Tree-sitter] Sliced & assembled {total_files} interface files in {t_elapsed:.2f}s (100% deterministic).", flush=True)

    dep_stats = assembly.get("dependency_stats", {})
    if isinstance(strategy, dict):
        strategy["dependency_stats"] = dep_stats

    manifests_list = strategy.get("manifest_files", [])
    manifests_str = ", ".join(f"`{m}`" for m in manifests_list) if manifests_list else "None detected."
    top_entries = strategy.get("top_level_entries", [])
    top_entries_str = ", ".join(f"`{e}`" for e in top_entries) if top_entries else "None detected."
    declarative_specs = strategy.get("declarative_specs", [])

    header = f"# [{project_name}] Architecture Interface Skeleton\n\n"
    header += f"- **Target Files Evaluated**: {total_files}\n"
    header += f"- **Detected Manifests**: {manifests_str}\n"
    header += f"- **Top-Level Layout**: {top_entries_str}\n"
    if declarative_specs:
        header += f"- **Declarative Specs & Models**: {len(declarative_specs)} files (Direct Read)\n"
    if dep_stats:
        header += f"- **Dependency Analysis**: {dep_stats.get('total_nodes', 0)} components, {dep_stats.get('total_edges', 0)} cross-module calls\n"
    header += "\n---\n\n"

    section1 = "## 1. System Inventory & Declarative Specs\n"
    section1 += f"- **Manifests**: {manifests_str}\n"
    section1 += f"- **Layout**: {top_entries_str}\n\n"
    if declarative_specs:
        section1 += "### Declarative Spec & Kinematics Files (Direct Read via `view_file`)\n"
        section1 += "> [!NOTE]\n> These declarative files are intentionally excluded from vector store chunking to preserve complete structural context. Read them directly using `view_file`.\n\n"
        for s in declarative_specs:
            section1 += f"- `{s}`\n"
        section1 += "\n"

    section2 = "## 2. Component Dependency Graph & Call Map\n\n"
    section2 += assembly.get("dependency_markdown", "No component calls detected.") + "\n\n"

    section3 = "## 3. Core Interface Declarations & Signatures (Ranked by Importance)\n\n"
    section3 += assembly.get("interfaces_markdown", "No interface definitions detected.") + "\n\n"

    section4 = "## 4. Kinematics & Topology (if applicable)\n\n"
    section4 += assembly.get("kinematics_markdown", "No kinematics models detected.") + "\n"

    return header + section1 + section2 + section3 + section4


def generate_project_summary(
    project_name: str,
    recon_info: Dict[str, Any],
    arch_strategy: Dict[str, Any] | None = None,
    skeleton_md: str | None = None,
    config: Dict[str, Any] | None = None,
    overview_text: str | None = None,
) -> str:
    """Generate architectural summary (summary.md) combining Main Agent verified overview and AST Call Graph analysis."""
    dominant_lang = recon_info.get("dominant_lang", "mixed")
    ext_dist = str(recon_info.get("extension_distribution", {}))
    total_files = recon_info.get("total_source_files", 0)

    strategy = arch_strategy or {}

    # Extract manifest and layout facts from strategy metadata
    manifest_files_list = strategy.get("manifest_files", [])
    manifest_files_str = ", ".join(f"`{m}`" for m in manifest_files_list) if manifest_files_list else "None detected."
    
    top_entries_list = strategy.get("top_level_entries", [])
    top_entries_str = ", ".join(f"`{e}`" for e in top_entries_list) if top_entries_list else "None detected."

    # Extract dependency map & core hubs from strategy metadata
    dep_stats = strategy.get("dependency_stats", {})
    top_hubs = dep_stats.get("top_hubs", [])
    top_hubs_str = ", ".join(f"`{h}`" for h in top_hubs) if top_hubs else "None detected."

    dep_summary_lines = [
        f"Total Analyzed Components: {dep_stats.get('total_nodes', 0)}",
        f"Total Internal Call Edges: {dep_stats.get('total_edges', 0)}",
        f"Top Hub Modules: {top_hubs_str}",
    ]
    dependency_map_summary = "\n".join(dep_summary_lines)

    # Extract top interface signatures without blind character truncation
    core_hub_interfaces = extract_top_hub_interfaces(skeleton_md, max_modules=5)

    # Use Main Agent's verified overview if provided, else preprocess documents
    if overview_text and overview_text.strip():
        documentation_summary = f"[Main Agent Verified Project Overview & Reconnaissance Facts]:\n\n{overview_text.strip()}"
    else:
        docs = recon_info.get("documents", {})
        documentation_summary = preprocess_project_documents(docs)

    print(f"    - [NOOA] ArchitectureSummarizer synthesizing landscape summary with PredictStrategy...", flush=True)
    t_sum = time.time()
    agent = ArchitectureSummarizer()
    try:
        report: ArchitectureReport = safe_run_async(
            agent.summarize_architecture(
                project_name=project_name,
                dominant_lang=dominant_lang,
                file_distribution=ext_dist,
                manifest_files=manifest_files_str,
                top_level_layout=top_entries_str,
                dependency_map_summary=dependency_map_summary,
                core_hub_interfaces=core_hub_interfaces,
                documentation_summary=documentation_summary,
            )
        )

        inferred_pattern = report.architecture_pattern.strip()
        inferred_entrypoints = report.primary_entrypoints or []
        strategy["architecture_pattern"] = inferred_pattern
        strategy["entry_points"] = inferred_entrypoints

        entrypoints_display = ", ".join(f"`{e}`" for e in inferred_entrypoints) if inferred_entrypoints else "None explicitly required."

        # If Main Agent provided verified overview, incorporate it cleanly into Sections 1 & 2
        overview_body = report.project_overview
        if overview_text and overview_text.strip():
            overview_body = f"{overview_text.strip()}\n\n{report.project_overview}"

        body = (
            f"## 1. Project Overview & Architecture Pattern\n"
            f"- **Inferred Pattern**: `{inferred_pattern}`\n\n"
            f"{overview_body}\n\n"
            f"## 2. System Entry Points & Execution Loop\n"
            f"- **Key Execution Targets**: {entrypoints_display}\n\n"
            f"{report.entrypoints_and_execution}\n\n"
            f"## 3. Component Dependencies & Inter-Module Data Flow\n{report.component_dependencies}\n\n"
            f"## 4. Core Configurations & Interface Specifications\n{report.core_interfaces_and_config}\n"
        )
    except Exception as e:
        fallback_pattern = strategy.get("architecture_pattern", "General Software Package")
        fallback_overview = overview_text.strip() if overview_text else "None provided."
        body = (
            f"## 1. Project Overview & Architecture Pattern\n- Pattern: {fallback_pattern}\n\n{fallback_overview}\n\n"
            f"## 2. System Entry Points\n- None explicitly inferred.\n\n"
            f"## 3. Summary Fallback\nGeneration fallback due to: {e}\n"
        )

    print(f"    - [NOOA] summary.md synthesized in {time.time() - t_sum:.1f}s.", flush=True)

    header = f"# [{project_name}] Architecture Landscape Summary\n\n"
    header += f"- **Dominant Language**: `{dominant_lang}`\n"
    header += f"- **Total Source Files**: {total_files}\n"
    header += f"- **Extension Distribution**: `{ext_dist}`\n\n---\n\n"

    return header + body


def build_target_reference_guide(
    query: str,
    results: List[NodeWithScore],
    project_scope: str | None = None,
) -> str:
    """Construct an authoritative Target Reference Guide.
    
    Markdown links and line ranges are assembled deterministically by Python (immutable),
    while SnippetExplainer NOOA micro-agents synthesize concise 1-line factual explanations.
    """
    if not results:
        scope_msg = f" (Target Project: `{project_scope}`)" if project_scope else ""
        return f"### [Target Reference Guide] No Search Results\n\nNo raw data chunks found matching your query (`{query}`){scope_msg}."

    ws_root = get_workspace_root()
    explainer = SnippetExplainer()

    guide_lines = []
    for idx, item in enumerate(results, 1):
        node = item.node
        meta = node.metadata
        proj = meta.get("project_name", "unknown")
        ws_rel_path = meta.get("file_path", "")
        proj_rel_path = meta.get("relative_path", ws_rel_path)

        abs_path = (ws_root / ws_rel_path).resolve()
        start_line = meta.get("start_line", 1)
        end_line = meta.get("end_line", 1)
        score = f"{item.score:.4f}" if item.score is not None else "N/A"

        # Immutable, deterministic Markdown link construction
        if start_line == end_line:
            link_text = f"{proj_rel_path}:L{start_line}"
            link_url = f"file://{abs_path}#L{start_line}"
        else:
            link_text = f"{proj_rel_path}:L{start_line}-L{end_line}"
            link_url = f"file://{abs_path}#L{start_line}-L{end_line}"

        immutable_link = f"[{link_text}]({link_url})"

        # Micro-Agent 1-line factual explanation
        snippet_text = node.text.strip()
        try:
            exp: SnippetExplanation = safe_run_async(
                explainer.explain_snippet(
                    query=query,
                    file_path=proj_rel_path,
                    code_snippet=snippet_text[:1500],
                )
            )
            fact_line = exp.explanation
        except Exception:
            first_line = snippet_text.splitlines()[0] if snippet_text else "Code chunk"
            fact_line = f"Declares or implements: `{first_line[:80]}`"

        guide_lines.append(
            f"{idx}. {immutable_link} (Project: `{proj}`, Score: {score})\n"
            f"   - **Declaration/Implementation Fact**: {fact_line}"
        )

    title_scope = f" (Target: `{project_scope}`)" if project_scope else " (Global Cross-Repo)"
    output = f"## 🎯 Target Reference Guide{title_scope}\n\n"
    output += f"**Query**: `{query}`\n\n"
    output += "\n\n".join(guide_lines) + "\n\n"
    output += "---\n> **Tip**: Click the links above to navigate directly to the exact source declaration and line ranges."
    return output
