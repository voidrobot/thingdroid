---
name: code-scout
description: Reconnaissance and pinpoint reference guidance skill. Use to index codebases and locate exact source code line coordinates across repositories.
---

# code-scout

Use `code-scout` to index polyglot repositories and find exact source code coordinates (file paths and 1-based line numbers).

---

## 1. When to Use

Use this skill when you must:
- Analyze an unfamiliar repository or subproject.
- Find the exact file and line numbers of a function, class, or configuration.
- Trace data flow or API contracts across multiple repositories.
- Read an architectural summary and interface skeleton of a project.

---

## 2. Crucial Rules

1. **Do Not Manually Navigate Unfamiliar Codebases**:
   - Do not search source trees with repeated blind `list_dir` or `grep` commands.
   - First read `.cache/<project>/summary.md` and `skeleton.md` to learn the landscape.
   - Then use query commands to find the exact starting coordinates.
2. **Never Ingest Parent Container Directories**:
   - Do not pass container folders (for example: `repos/`, `repos/official/`) to `--project-path`.
   - Ingest each standalone subproject separately (for example: `repos/official/microduck`).
   - A target project must have its own build manifest (`Cargo.toml`, `pyproject.toml`, or `package.xml`).
3. **Directly Read Model and Config Files**:
   - For robot models (URDF, Xacro) or configuration files (YAML, CMake), do not query vector indices.
   - Read the original files directly with `view_file`.
   - Find the file list in Section 1 of `.cache/<project>/skeleton.md`.
4. **Include Container Names for Method Queries**:
   - When you search for a method or function, include the class or struct name (for example: `"FrictionDRBamActuator torque"`).
5. **Execution Command**:
   - Always run the scripts using `.venv/bin/python`.

---

## 3. Workflows

Choose the workflow that matches your current task:
- **Workflow A (Ingest)**: Use once to register or update a repository cache.
- **Workflow B (Answer Technical Inquiries)**: Default path to resolve user requests without manual code browsing.

```
[Start Task]
    │
    ├─► Need to index new or updated repository? ──► Workflow A (Ingestion)
    │
    └─► Need to answer technical inquiry or code request? ──► Workflow B (Query & Analysis)
```

---

### Workflow A: Repository Ingestion

Use this workflow to register or update repository caches.

> [!IMPORTANT]
> **Handling Multi-Project Ingest Requests**:
> When asked to ingest multiple projects (for example: `"ingest all projects in repos/"`):
> 1. Use a shallow `list_dir` to find individual standalone subprojects.
> 2. Do not run ingest on the parent container directory (`repos/`).
> 3. Execute Steps A1 to A3 **sequentially for each individual subproject**.

#### Step A1: Inspect Repository
Use `list_dir` and `view_file` on the target subproject to find:
- Non-code or asset directories to ignore (for example: `assets`, `media`, `meshes`, `data`).
- Build, package, and dependency manifests (for example: `CMakeLists.txt`, `package.xml`, `pyproject.toml`, `Cargo.toml`).
- Key documents (for example: `README.md`, `ARCHITECTURE.md`, `docs/*.md`).

#### Step A2: Write Temporary Overview
Write a brief markdown file at `.cache/<project_name>/overview.md`. Include:
- Project purpose and core role.
- Project structure and main components, if identifiable.
- Primary execution commands or entry points.

#### Step A3: Run Ingest Script
Execute `run.py ingest`. Pass your inspection results:
```bash
.venv/bin/python .agents/skills/code-scout/scripts/run.py ingest \
  --project-path <path/to/project> \
  [--ignore-dirs <dir1> <dir2> ...] \
  --manifests <manifest1> <manifest2> ... \
  --docs <doc1> ... \
  --overview-file .cache/<project_name>/overview.md \
  [--force]
```
> [!NOTE]
> The ingest script automatically deletes the temporary `overview.md` after successful completion.

---

### Workflow B: Answer Technical Inquiries (Default Path)

Use this workflow to answer code and architectural questions. Do not search files manually.

#### Step B1: Learn Landscape from Cache
Read the generated cache files to understand the project landscape:
- `.cache/<project_name>/summary.md`: Read system roles, verified entry points, and component dependencies.
- `.cache/<project_name>/skeleton.md`: Read Call Graph hubs, interface signatures, and declarative spec files.

#### Step B2: Locate Analysis Anchor via Query
Run a query to find the starting point (anchor coordinates) for code inspection.

##### Query Formulation Guidelines:
The query engine uses hybrid retrieval (BM25 sparse tokens + Qwen dense embeddings). Formulate your query according to your goal:
- **Conceptual & Functional Inquiries** (when symbol names are unknown):
  - Describe technical actions, algorithms, or concepts in natural language.
  - The Qwen dense embedding retrieves semantically related code.
  - *Example*: `"how friction scaling modifies actuator torque budget"`
  - *Example*: `"observation history buffer concatenation during step"`
- **Symbol-Targeted Inquiries** (when symbol or class names are known from cache):
  - Combine container names (class/struct) with method names and key parameters.
  - Hybrid BM25 precisely anchors the matching symbols.
  - *Example*: `"FrictionDRBamActuator torque compute"`
  - *Example*: `"BamActuator reset observation"`

##### Command Selection:
- **Target project is specified or known (local query)**:
  Pinpoints starting code coordinates within a single project. Prevents noise from other repositories.
  ```bash
  .venv/bin/python .agents/skills/code-scout/scripts/run.py local-query \
    --project <project_name_or_path> \
    --query "<technical inquiry>" \
    [--top-k 5]
  ```

- **Target project is ambiguous or unknown (global cross-repo query)**:
  Finds which repository contains the relevant contract, IPC topic, or protocol.
  ```bash
  .venv/bin/python .agents/skills/code-scout/scripts/run.py global-query \
    --query "<cross-project inquiry>" \
    [--top-k 7]
  ```

#### Step B3: Direct Source Verification & Answer Synthesis
1. **Inspect all high-scoring results** (typically the top 2–3 candidates):
   - Do not stop at Rank 1.
   - High-scoring candidates often divide base declarations, computation logic, and caller contracts.
2. **Open the retrieved file links directly** with `view_file` at the exact line numbers.
3. **Trace the implementation logic** starting from the anchor coordinates.
4. **Read referenced configuration or spec files directly** if needed.
5. **Synthesize your final response** using verified code facts.

---

## 4. Cache Maintenance

Use `clean` to remove deleted or renamed project data:

```bash
# Remove orphaned caches
.venv/bin/python .agents/skills/code-scout/scripts/run.py clean

# Remove a specific project cache and index nodes
.venv/bin/python .agents/skills/code-scout/scripts/run.py clean --project <project_name>

# Reset the entire cache directory
.venv/bin/python .agents/skills/code-scout/scripts/run.py clean --all
```

---

## 5. Output Format

Query commands return a Target Reference Guide:

```markdown
## 🎯 Target Reference Guide (Target: `project_name`)

**Query**: `<query>`

1. [relative/path/file.py:L10-L25](file:///workspace/absolute/path/file.py#L10-L25) (Project: `project_name`, Score: 0.82)
   - Fact: <One-line statement of what this code declares or implements>
```
Click the link to open the file at the exact line numbers.
