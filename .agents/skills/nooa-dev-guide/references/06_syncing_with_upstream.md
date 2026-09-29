# 06. Upstream Sync Policy & Agent Runbook

This runbook defines the protocol and operational procedure for AI coding agents (Antigravity) when requested to synchronize or refresh bundled skills from the upstream NVIDIA NeMo repository.

---

## 📌 Core Sync Philosophy & Architectural Rules

1. **Version Alignment Mandatory**:
   - `NOOA` is an emerging framework (v0.0.x) undergoing rapid evolution.
   - Any sync operation MUST align the bundled skill documentation with the official released version of `nooa` on PyPI to prevent hallucinating unreleased or deprecated APIs.
2. **Strict Prohibition of Brittle Static Scripts**:
   - **DO NOT create static synchronization scripts** (e.g., `scripts/sync.py`).
   - Emerging open-source repositories frequently reorganize their directory structures, rename folders, or split into sub-packages. Static scripts with hardcoded paths break easily and induce maintenance overhead.
3. **Agentic Dynamic Adaptation**:
   - Synchronization must be handled **actively and intelligently by Antigravity**.
   - The agent inspects the remote repository's live topology, detects structural shifts, and dynamically adapts the mirroring and indexing logic accordingly.

---

## 📌 Upstream Provenance

- **Repository**: [`https://github.com/NVIDIA-NeMo/labs-OO-Agents`](https://github.com/NVIDIA-NeMo/labs-OO-Agents)
- **Package Name on PyPI**: `nooa`
- **Destination Directory**: `.agents/skills/nooa-dev-guide/references/upstream/`

---

## 🛠️ Agent Action Protocol (When Sync is Requested)

When the user asks to "sync with upstream", "update nooa skills", or "fetch latest skills from NVIDIA", the agent MUST execute the following 4-step workflow:

### Step 1: Verify Official Release Version (Version Alignment)
1. Query PyPI for the latest officially released version of `nooa` (e.g. via `uv pip index show nooa` or PyPI API).
2. Check the installed version in the local virtual environment (`.venv`):
   ```bash
   uv pip show nooa
   ```
3. If an update is available or requested, update the local runtime first:
   ```bash
   uv pip install -U nooa
   ```
4. Note the target version tag (e.g., `v0.0.10`) for aligning the documentation.

### Step 2: Dynamic Repository Reconnaissance
1. Inspect the upstream repository layout at the target release tag/commit via GitHub API or git inspection:
   - Identify the current location of authoring skills (e.g., `skills/`, `docs/skills/`, or sub-package directories).
   - Detect structural changes: renamed directories, split packages, deprecated guides, or newly added core modules.
2. Do not assume static paths; dynamically locate all valid `*/SKILL.md` authoring assets in the upstream tree.

### Step 3: Adaptive Mirroring to `references/upstream/`
1. Fetch and cleanly update `.agents/skills/nooa-dev-guide/references/upstream/` with the authoring skills corresponding to the target release.
2. Remove any local skill directories that were removed or restructured upstream to prevent stale or dangling guides.
3. If upstream documentation format has changed, adjust the layout so that Antigravity can continue to progressively discover skills.

### Step 4: Dynamic Indexing & Version Diff Reporting
1. Inspect all newly mirrored `*/SKILL.md` files.
2. Extract the `name` and `description` from the YAML frontmatter of each skill.
3. Update `references/05_upstream_skills_index.md` and the skill table in `SKILL.md` to reflect any new, renamed, or modified authoring skills.
4. Record the synced version, commit hash, and sync timestamp in `references/upstream/README.md`.
5. Provide a clear, structured summary to the user highlighting:
   - **Aligned NOOA Version**: (e.g., `v0.0.10`)
   - **Upstream Commit Hash**:
   - **Repository Structure Changes**: (if any directories moved)
   - **Added / Updated / Deprecated Skills**:
   - **Key API / Syntax Changes**: (e.g., changes to `@strategy`, context blocks, or typing contracts)
