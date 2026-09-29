---
name: dumb-code-sniffer
description: Language-agnostic static code smell and anti-pattern auditor using Tree-sitter declarative AST slicing, O(1) topological indexing, and NOOA CodeAct subagents.
---

# dumb-code-sniffer

Use `dumb-code-sniffer` to audit codebases for architectural laziness, structural code smells, and anti-patterns across polyglot software projects (Rust, Python, TypeScript, C, C++).

---

## 1. When to Use

Use this skill to:
- Execute an objective, non-debugging static code quality audit on a repository.
- Detect structural code smells and architectural debt without changing functional behavior.
- Analyze source files with zero byte drift.
- Maintain an immutable, 1:1 Audit Decision Record (ADR) governing refactoring decisions.
- Autonomously refactor and adjudicate code smell findings using atomic, file-by-file verification.

---

## 2. Crucial Rules (Planning Charter)

1. **Zero Prompt Overhead (Seamless User Interface)**:
   - The user provides simple high-level instructions (e.g., target project path and refactoring intent).
   - Do not require the user to invoke complex multi-stage slash commands or repetitive manual triggers.
   - The skill governs the entire end-to-end audit, checklist generation, atomic refactoring, and progress reporting autonomously.

2. **Language-Agnostic Architecture (Polyglot Invariant)**:
   - Do not anchor to specific language constructs (e.g., Rust crates).
   - Group, track, and monitor all work orders by generic **top-level subdirectories, packages, or modules**.
   - Discover and run the project native test suite (`cargo test`, `pytest`, `npm test`, `ctest`, etc.) automatically.

3. **Two-Tier Architectural Intelligence (Forest vs. Trees)**:
   - **Tier 1 (Local Sniffer / Subagent)**:
     Focus strictly on local AST slices.
     Detect and report all candidate code smells aggressively without altering source code.
   - **Tier 2 (Global Arbiter / Main Agent)**:
     View the entire repository architecture and boundary requirements.
     Critically evaluate each candidate finding and assign an explicit verdict:
     - `APPLIED`: Legitimate defect; execute domain-type refactoring and verify against native tests.
     - `ACCEPTED_DEBT`: Intentional performance or design trade-off; retain existing code and document justification.
     - `FALSE_POSITIVE`: Boundary interface, foreign FFI, or false alarm; dismiss with rationale.

4. **Antigravity Artifact (`task.md`) as Single Source of Truth (SSOT)**:
   - Do not rely on conversational context memory across long sessions.
   - Generate and maintain an Antigravity markdown checklist artifact (`task.md`) for all target files.
   - File status must reflect one of the following states:
     - `- [ ] <file_path> (Findings: N)`: Pending adjudication.
     - `- [x] <file_path> - [APPLIED] <summary of changes, native tests passed>`: Applied refactoring.
     - `- [x] <file_path> - [ACCEPTED_DEBT] <technical justification>`: Intentional technical debt accepted.
     - `- [x] <file_path> - [FALSE_POSITIVE] <dismissal rationale>`: False positive dismissed.

5. **Deterministic Completion Criteria (Anti-Hallucination & Anti-Dropping)**:
   - Never declare completion based on partial test passes.
   - The task is complete **ONLY when all checkboxes in `task.md` are marked `[x]` and exactly 0 `[ ]` items remain**.
   - Silent dropping or skipping of work orders is strictly prohibited.

6. **Periodic Progress Heartbeat Protocol (Anti-Silence)**:
   - For long-running operations (auditing or refactoring), the agent must avoid silent execution.
   - **Mode A (Audit Only)**: During multi-chunk batch execution, monitor `.progress.json` and task status to periodically brief the user on quantitative progress (`[completed / total] (X.X%)`).
   - **Mode B (Refactor)**: After completing each subdirectory module or 3–5 files, send a concise quantitative briefing to the user chat:
     - Completed component and files.
     - Overall progress percentage: `[completed / total] (X.X%)`.
     - Cumulative ADR statistics: `APPLIED: N | ACCEPTED_DEBT: M (debt_ratio%) | FALSE_POSITIVE: K`.
     - Next target module/files.

7. **Idempotent Resume Guarantee**:
   - If execution is paused or interrupted, read the existing `task.md`.
   - Skip already completed (`[x]`) entries and resume immediately from the first pending (`[ ]`) entry.

8. **Strict 1:1 ADR Debt Gate (20% Limit)**:
   - If cumulative `ACCEPTED_DEBT` findings exceed **20%** of total findings, halt execution immediately and request user confirmation before proceeding.

9. **External Behavior & Zero Test Alteration**:
   - Refactor internal implementations into strongly-typed domain structures while strictly preserving public APIs and external behavior.
   - Never modify or weaken existing project test suites to force test passes.

---

## 3. End-to-End Workflow

### Phase 1: Clarification and Target Discovery (Main Agent)
1. Verify user intent and target project directory.
2. Identify requested mode:
   - **Mode A (Audit Only)**: Run static audit, generate `summary.json`, output file reports. Do not modify code.
   - **Mode B (Audit & Refactor)**: Run audit, create `task.md` checklist artifact, execute autonomous file-by-file refactoring and adjudication.
3. If target path is unspecified, prompt user to confirm the target path.

---

### Phase 2: Static Slicing and Audit Execution (Python Engine)
The engine executes AST bin-packing and cross-file dependency resolution:
```bash
# 1. Verify AST slicing and byte accuracy on target file
.venv/bin/python .agents/skills/dumb-code-sniffer/scripts/run.py slice --target <file_path> [--chunk-lines 500]

# 2. Run dry-run audit pipeline without remote LLM calls
.venv/bin/python .agents/skills/dumb-code-sniffer/scripts/run.py audit --dry-run --target <project_path> [--ignore-dirs <dir1> <dir2>]

# 3. Run full audit (generates summary.json and mirrored reports/ under .cache/dumb-code-sniffer/<project>/)
.venv/bin/python .agents/skills/dumb-code-sniffer/scripts/run.py audit --target <project_path> [--chunk-lines 1000] [--ignore-dirs <dir1> <dir2>]
```

---

### Phase 3: Autonomous Refactoring & Adjudication Protocol (Mode B Only)

#### 3.1 Checklist Artifact Generation & Planning Handshake
1. Run the checklist CLI helper to generate an Antigravity-compliant task checklist:
   ```bash
   .venv/bin/python .agents/skills/dumb-code-sniffer/scripts/run.py checklist --target <project_path>
   ```
2. Create the Antigravity task artifact (`task.md`) in the artifacts directory.
3. Discover the project native test suite command (e.g. `cargo test`, `pytest`, `npm test`) and run once to verify the clean baseline.
4. Create `implementation_plan.md` declaring the Planning Charter, baseline test command, and initial scope.
5. Present the plan to the user for formal approval before modifying code.

#### 3.2 Atomic File-by-File Execution Loop
Once approved, the main agent executes the autonomous refactoring loop:

```mermaid
flowchart TD
    A["Scan task.md for first pending [-] file"] --> B{"Any [-] file<br/>remaining?"}
    B -- No --> End["Verify 0 [-] items remain & Deliver walkthrough.md"]
    B -- Yes --> C["Read file report from reports/ and inspect source code"]
    C --> D{"Tier-2 Decision"}
    D -- APPLIED --> E1["Refactor code into robust domain types"]
    E1 --> E2["Run native test suite to verify zero regression"]
    E2 --> E3["Update task.md to [x] - [APPLIED]"]
    D -- ACCEPTED_DEBT --> F1["Update task.md to [x] - [ACCEPTED_DEBT] (with rationale)"]
    D -- FALSE_POSITIVE --> G1["Update task.md to [x] - [FALSE_POSITIVE] (with rationale)"]
    E3 --> H["Check Subdirectory / 3-5 File Threshold"]
    F1 --> H
    G1 --> H
    H -- Milestone reached --> I["Send Progress Briefing Heartbeat to User"]
    I --> J{"Debt ratio > 20%?"}
    H -- Not reached --> J
    J -- Yes --> Alert["Halt and request user review"]
    J -- No --> A
```

1. **Select Pending File**: Find the first `- [ ] <file_path>` entry in `task.md`.
2. **Inspect & Adjudicate**:
   - Read the corresponding report file `.cache/dumb-code-sniffer/<project>/reports/<file_path>.json`.
   - Determine whether findings are `APPLIED`, `ACCEPTED_DEBT`, or `FALSE_POSITIVE`.
3. **Execute & Verify**:
   - If `APPLIED`: Replace deficient code with domain types, state machines, or typed contracts. Execute native test command. Verify all tests pass.
   - If `ACCEPTED_DEBT` or `FALSE_POSITIVE`: Document technical rationale without mutating code.
4. **Update Artifact (SSOT)**:
   - Use `replace_file_content` to mark the file `- [x]` in `task.md` with explicit verdict and notes.
5. **Heartbeat & Debt Gate**:
   - Send concise status updates every module or 3–5 files.
   - Halt immediately if `ACCEPTED_DEBT` exceeds 20%.
6. **Repeat**: Continue until zero `- [ ]` entries remain in `task.md`.

#### 3.3 Final Verification & Delivery
1. Run the full project test suite across all modules.
2. Confirm that `task.md` has 0 pending items.
3. Deliver final walkthrough report (`walkthrough.md`) summarizing total files evaluated, final ADR counts, and test verification evidence.
