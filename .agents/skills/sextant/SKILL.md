---
name: sextant
description: >-
  Dynamic codebase reconnaissance and ground-truth positioning skill.
  Use for macro project layout inspection, static skeleton analysis, and semantic targeting.
  Delegate exact symbol tracing and exhaustive searches to native tools.
---

# Sextant

Use `sextant` for macro codebase reconnaissance and ground-truth positioning.
It provides incremental indexing, static interface skeleton extraction, and real-time JIT line verification.

---

## 1. When to Use

Use this skill in the following scenarios:
- The user explicitly requests code analysis, architecture investigation, or knowledge documentation.
- The target location or module boundary is ambiguous.
- You need high-level module signatures via `skeleton.md` without token waste.
- You need initial coarse candidate coordinates for unfamiliar concepts.

Do NOT use this skill in the following scenarios:
- The target keyword, error message, or CLI flag is already known. Use native `grep_search` directly (Fast-Path).
- You need exhaustive line-by-line verification. Use native `grep_search` and `view_file` directly.

---

## 2. Crucial Invariants

### Invariant 1: Sync Only on Explicit Analysis Requests
- Execute `sync` only when the user explicitly requests code analysis or documentation.
- Never execute `sync` during ad-hoc queries or ongoing troubleshooting.
- Synchronizing an index consumes compute resources and introduces latency.

### Invariant 2: No-Sync Query Rule
- Execute `run.py query` only when project cache already exists.
- The query command does not automatically trigger synchronization.
- If the project cache does not exist, do not run `sync`.
- Fall back to native tools (`grep_search`, `list_dir`, `view_file`) immediately.

### Invariant 3: Coarse-to-Fine Pipeline
- Use `sextant` for coarse reconnaissance (`skeleton.md` and `query`).
- Use native tools (`grep_search`, `view_file`) to fill details and inspect source files.
- `sextant` identifies candidate files. Native tools verify exact runtime behavior.

### Invariant 4: Subproject Boundary Isolation
- Never ingest container folders like `playground/` or `repos/`.
- Ingest each standalone subproject separately (for example: `playground/microduck`).
- Exclude heavy non-code directories via `--ignore-dirs` (for example: `target`, `build`, `.venv`).

### Invariant 5: Execution Environment
- Always execute scripts with `.venv/bin/python`.
- Always set `Cwd` to the workspace root.

---

## 3. Standard Operating Procedures

### Scenario A: Explicit Code Analysis Request

Follow these steps when the user asks to analyze a project or write architecture documents:

1. **Step 1: Ingest Project Index (`sync`)**
   - Run `run.py sync` with necessary `--ignore-dirs`:
   ```bash
   .venv/bin/python .agents/skills/sextant/scripts/run.py sync \
     --project-path <path/to/subproject> \
     --ignore-dirs target build .venv
   ```
   - Confirm candidate file count and elapsed time.

2. **Step 2: Inspect Static Skeleton**
   - Read `.cache/sextant/<project_name>/skeleton.md` using `view_file`.
   - Identify module hierarchies, structs, traits, and exported functions.
   - Read root manifests (e.g. `Cargo.toml`, `pyproject.toml`).

3. **Step 3: Query Ambiguous Mechanisms**
   - Run `run.py query` for ambiguous concepts:
   ```bash
   .venv/bin/python .agents/skills/sextant/scripts/run.py query \
     --project-path <path/to/subproject> \
     --query "<concept_or_mechanism>" \
     --top-k 5
   ```

4. **Step 4: Deep Dive with Native Tools**
   - Open candidate coordinates with `view_file`.
   - Trace full call paths and parameter bindings with `grep_search`.

---

### Scenario B: Ad-Hoc Investigation and Query

Follow these steps when locating code during regular development or problem solving:

1. **Step 1: Check Cache Existence**
   - Check if `.cache/sextant/<project_name>/docstore.json` exists.
   - If cache does NOT exist: Skip `sextant`. Use `grep_search` and `view_file` directly.

2. **Step 2: Execute Coarse Query**
   - If cache exists, execute `run.py query`:
   ```bash
   .venv/bin/python .agents/skills/sextant/scripts/run.py query \
     --project-path <path/to/subproject> \
     --query "<concept_or_mechanism>" \
     --top-k 5
   ```

3. **Step 3: Refine with Native Tools**
   - Use returned links (`[file:Lxx-Lyy](...)`) as initial anchors.
   - Use `grep_search` and `view_file` to inspect complete logic and edge cases.
