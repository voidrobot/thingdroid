---
name: nooa-dev-guide
description: Comprehensive development guide, concept map, rapid reference, and upstream authoring skills for NVIDIA-labs Object Oriented Agents (NOOA / labs-OO-Agents). Use this skill whenever authoring, testing, debugging, or querying NOOA agents, strategies (CodeAct / Predict), tools, subagents, context blocks, or tracing.
---

# NVIDIA-labs Object Oriented Agents (NOOA) Developer Guide

> [!NOTE]
> This skill provides an all-in-one, fully self-contained reference and authoring guide for building agents with **[NVIDIA-labs Object Oriented Agents (NOOA)](https://github.com/NVIDIA-NeMo/labs-OO-Agents)**. It bundles core architectural concepts, API cheat sheets, tracing guides, and copies of all 13 official upstream authoring skills.
>
> - **Upstream Repository**: [`https://github.com/NVIDIA-NeMo/labs-OO-Agents`](https://github.com/NVIDIA-NeMo/labs-OO-Agents)
> - **Sync Policy & Runbook**: [`references/06_syncing_with_upstream.md`](./references/06_syncing_with_upstream.md)

---

## 1. Core Mental Model (30 Seconds)

1. **Agents are Python Objects**: `class MyAgent(Agent, llm=llm):`
2. **`...` (Ellipsis) = Agentic Method**: An async method whose body ends in `...` is implemented by an LLM at runtime via a chosen strategy (`CodeActStrategy` or `PredictStrategy`). Normal bodies execute as deterministic Python.
3. **Docstring = Prompt**: The method docstring is the instruction prompt sent to the LLM. Parameters are rendered automatically into the prompt signature—do not manually template `{param}` into the docstring text.
4. **Return Type = Contract**: Pydantic models or Python type hints enforce strict output validation with automatic retries on failure.
5. **Deterministic Methods = LLM Tools**: Public methods on `self` are automatically discoverable by the LLM via `doc(self)` and callable inside CodeAct REPL execution.
6. **Visibility Principle**: Public members are visible to the LLM by default; hide internal utilities using `@hidden` or `Annotated[T, hidden]`.

---

## 2. Progressive Reference Index

Navigate directly to specialized references based on your current task:

| Reference Document | Key Topics |
| :--- | :--- |
| **[01. Core Concepts & Architecture](./references/01_core_concepts.md)** | `Agent` class anatomy, `...` methods, strategy selection, docstrings, visibility control |
| **[02. Tutorials & Examples Index](./references/02_tutorials_and_examples.md)** | Catalogue of 4 core Jupyter tutorials and 15 quickstart example scripts |
| **[03. API Cheat Sheet](./references/03_api_cheatsheet.md)** | Ready-to-use snippets: Agent creation, structured output, tools, subagents, context blocks |
| **[04. Tracing & Debugging](./references/04_tracing_and_debugging.md)** | OpenTelemetry tracing, Web Trace Viewer (`nooa start-dev` on port 5001), JSONL dump, `@no_trace` |
| **[05. Upstream Skills Index](./references/05_upstream_skills_index.md)** | Directory and descriptions of the 13 bundled official NVIDIA authoring skills |
| **[06. Syncing with Upstream](./references/06_syncing_with_upstream.md)** | Agent runbook & policy for syncing and refreshing skills from the upstream repository |

---

## 3. Bundled Official NVIDIA Authoring Skills

Access detailed deep-dive authoring guides bundled directly within this skill:

| Category | Skill Name | Focus Area | Link |
| :--- | :--- | :--- | :--- |
| **Core Authoring** | `nooa-agent-authoring` | Class design, `...` methods, docstring prompts, structured outputs | [`SKILL.md`](./references/upstream/nooa-agent-authoring/SKILL.md) |
| **Strategy Tuning** | `nooa-codeact-advanced` | CodeAct prefill, loop guards (`max_iterations`), truncation tuning | [`SKILL.md`](./references/upstream/nooa-codeact-advanced/SKILL.md) |
| **API Documentation** | `nooa-agentdoc` | Formatting docstrings & schemas with `doc()`, `spec()`, and `@hidden` | [`SKILL.md`](./references/upstream/nooa-agentdoc/SKILL.md) |
| **Prompt Tuning** | `refine-agent-prompt` | Optimizing docstring prompt instructions for agent methods | [`SKILL.md`](./references/upstream/refine-agent-prompt/SKILL.md) |
| **State & Context** | `nooa-context-and-state` | Dynamic context blocks, `EventQuery`, history summarization, memory | [`SKILL.md`](./references/upstream/nooa-context-and-state/SKILL.md) |
| **Prompt Blocks** | `context-blocks` | Dynamic system prompt blocks and runtime state management | [`SKILL.md`](./references/upstream/context-blocks/SKILL.md) |
| **Tools & Integrations**| `nooa-tools-and-skills` | `ShellTools`, `TodoManager`, MCP server integration, `TextSkill` | [`SKILL.md`](./references/upstream/nooa-tools-and-skills/SKILL.md) |
| **Reactive Channels** | `nooa-channels` | Reactive queues, `race()` dispatch loops, background job spawning | [`SKILL.md`](./references/upstream/nooa-channels/SKILL.md) |
| **Self-Extension** | `nooa-self-extending` | Dynamic persistent skill libraries (`self.libs`), `@slash_command` | [`SKILL.md`](./references/upstream/nooa-self-extending/SKILL.md) |
| **Middleware & Guards**| `nooa-middleware-hooks` | Interception middleware (`intercept()`), event observers (`on()`) | [`SKILL.md`](./references/upstream/nooa-middleware-hooks/SKILL.md) |
| **Tracing** | `nooa-capturing-traces` | OpenTelemetry/OpenInference, JSONL export, OTLP collectors | [`SKILL.md`](./references/upstream/nooa-capturing-traces/SKILL.md) |
| **Trace Viewer UI** | `nooa-trace-viewer` | Running and using the web trace viewer (`nooa start-dev` :5001) | [`SKILL.md`](./references/upstream/nooa-trace-viewer/SKILL.md) |
| **Trace Explorer CLI** | `nooa-trace-explorer` | Programmatic trace querying with `trace-explorer` CLI | [`SKILL.md`](./references/upstream/nooa-trace-explorer/SKILL.md) |
