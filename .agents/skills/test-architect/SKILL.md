---
name: test-architect
description: Hybrid 2-tier white-box test synthesis and verification skill for Rust codebases. Tier 1 performs module-context enriched candidate harvesting via local LLMs, fast-path individual test isolation, and structured triage logging. Tier 2 enables Main Agent supervised review and surgical rescue of salvageable tests from triage backlogs.
---

# Test Architect: Hybrid 2-Tier Rust Test Synthesis & Verification Engine

Use `test-architect` to synthesize high-value, deterministic white-box unit tests directly inside Rust source files (`#[cfg(test)] mod tests`) without mutating directory layouts. Built on a hybrid 2-tier architecture that combines high-throughput local LLM candidate harvesting with Main Agent compiler triage and rescue.

---

## 1. Core Architecture & Guarantees

1. **Idiomatic White-Box Inlining**:
   - Injects unit tests directly into the source file's canonical `#[cfg(test)] mod tests { ... }` block using Tree-sitter AST offsets.
   - Complete white-box access to private functions, internal struct fields, and helper methods.
   - Zero physical file decoupling: Cargo canonical directory layout is 100% preserved (zero phantom folders, zero dummy files).

2. **Enriched Module Context (Contextual Grounding)**:
   - Tree-sitter extracts module-level declarations (`struct`, `enum`, `type`, `const`, and top-level docstrings) across the file.
   - Injects full domain model context into candidate synthesis prompts to ground LLM reasoning and eliminate hallucinated parameters.

3. **Semantic Assertion Density Gate (Anti-Stub Defense)**:
   - Tree-sitter AST statically inspects all synthesized tests before compilation.
   - Rejects and triages any test functions containing 0 assertion macros (`assert!`, `assert_eq!`, etc.) or lacking `#[should_panic]`.
   - Prevents lazy empty/stubbed test generation.

4. **Zero Collateral Damage via Individual Test Isolation**:
   - When a synthesized batch fails compiler or runtime checks after repair attempts, the pipeline does NOT discard the entire batch.
   - It isolates each test function individually and runs single-test verification:
     - **Passing Tests**: Immediately committed to `mod tests` (Fast-Path).
     - **Failing Tests**: Classified by failure type and preserved in `.test_architect/triage.json`.

5. **Main Agent Supervised Triage & Rescue Protocol (Tier 2)**:
   - Failed candidates are categorized into `AssertionFailure` (expected value mismatch), `CompilationError`, or `SemanticGateRejected`.
   - The Main Agent inspects `.test_architect/triage.json` and rescues salvageable pure logic/math tests by aligning expected values or fixing minor warnings, achieving maximum test yield.

---

## 2. Directory Structure

```text
.agents/skills/test-architect/
├── SKILL.md                  # Skill entrypoint specification
├── README.md                 # Usage documentation and workflow guide
├── config.json               # Local LLM connection and concurrency configuration
├── scripts/
│   ├── __init__.py
│   ├── models.py             # Pydantic v2 data models (ModuleContext, TriageItem, RustChunk, etc.)
│   ├── preprocessor.py       # Core Tree-sitter AST engine with candidate slicing & ModuleContext extraction
│   ├── chunker.py            # AST bin-packing chunker (~1,000 lines, zero declaration truncation)
│   ├── synthesizer.py        # NOOA PredictStrategy agent for Rust test synthesis with context enrichment
│   ├── injector.py           # Deterministic AST inline test injector with symbol deduplication
│   ├── compiler_gate.py      # Cargo test compiler gate with custom test-cmd and atomic rollback
│   └── pipeline.py           # Orchestrator with Individual Isolation and Triage Backlog generation
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_preprocessor.py       # Preprocessor unit tests
    ├── test_enriched_context.py   # ModuleContext AST extraction tests
    ├── test_individual_isolation.py # Individual test isolation & triage tests
    ├── test_chunker.py            # AST chunker unit tests
    ├── test_injector.py           # Test injector unit tests
    └── test_compiler_gate.py      # Compiler gate unit tests
```

---

## 3. Operational Protocol

```mermaid
flowchart TD
    subgraph Tier1["Tier 1: Local LLM Candidate Harvesting & Fast-Path Staging"]
        A["Rust Source Files"] --> B["RustASTPreprocessor<br/>(Extract Slices + ModuleContext)"]
        B --> C["RustASTChunker (~1,000 lines)"]
        C --> D["Local LLM Candidate Synthesis<br/>(Enriched with Structs, Enums, Consts)"]
        D --> E{"Batch Compiler Gate<br/>cargo test"}
        E -- 100% Pass --> F["Auto-Commit Batch to mod tests"]
        E -- Fail --> G["NOOA Self-Repair (Max 2 Attempts)"]
        G -- Repaired --> F
        G -- Fail / Semantic Reject --> H["Individual Test Isolation Pass"]
        H --> I{"Test Each Candidate Individually"}
        I -- Single Test Pass --> J["Commit Passing Test to mod tests"]
        I -- Single Test Fail --> K["Classify Failure & Save to<br/>.test_architect/triage.json"]
    end

    subgraph Tier2["Tier 2: Main Agent Triage & Supervised Rescue"]
        K --> L["Main Agent Reads .test_architect/triage.json"]
        L --> M{"Failure Classification"}
        M -- Assertion Failure (Math/Logic) --> N["Main Agent Aligns Expected Value<br/>& Commits to mod tests"]
        M -- Warning / Minor Type Error --> O["Main Agent Fixes 1-Line Error<br/>& Commits to mod tests"]
        M -- Unmockable Heavy I/O --> P["Permanent Discard"]
    end
```

---

## 4. Execution Workflow

### Step 1: Run Automated Pipeline
Execute the pipeline on target crate or workspace:
```bash
.venv/bin/python .agents/skills/test-architect/scripts/pipeline.py --project-dir <path-to-crate>
```

### Step 2: Review Triage Backlog
Inspect `.test_architect/triage.json`:
- Identify items with `failure_category: "AssertionFailure"`.
- Verify the implementation logic of the target function.
- Update the assertion's expected value or property check.
- Inject the rescued test into the target file's `#[cfg(test)] mod tests`.

### Step 3: Final Verification
Verify whole-workspace integrity:
```bash
cargo test --offline --all-targets
```
