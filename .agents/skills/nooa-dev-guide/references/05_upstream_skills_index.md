# 05. Bundled Upstream Skills Index

This document catalogues the 13 official coding-agent skills authored by the NVIDIA NeMo team, bundled locally within `references/upstream/` for offline and portable usage.

- **Upstream Repository**: [`https://github.com/NVIDIA-NeMo/labs-OO-Agents`](https://github.com/NVIDIA-NeMo/labs-OO-Agents)
- **Local Directory**: [`./upstream/`](./upstream/README.md)

---

## 1. Agent Authoring & Strategy Tuning

- [`nooa-agent-authoring`](./upstream/nooa-agent-authoring/SKILL.md)
  - Core authoring guide: `Agent` subclasses, `...` generation methods, docstring prompt engineering, structured output contracts, visibility control, and subagent orchestration.
- [`nooa-codeact-advanced`](./upstream/nooa-codeact-advanced/SKILL.md)
  - Advanced CodeAct strategy tuning: Custom prefill, loop guards (`max_iterations`), truncation configuration, and code execution restrictions.
- [`nooa-agentdoc`](./upstream/nooa-agentdoc/SKILL.md)
  - Formatting LLM-visible docstrings & schemas using `doc()`, `spec()`, `@hidden`, `Annotated` descriptions, and `pprint` tuning.
- [`refine-agent-prompt`](./upstream/refine-agent-prompt/SKILL.md)
  - Method and class docstring prompt refinement and optimization.

---

## 2. State Management, Tools & Channels

- [`nooa-context-and-state`](./upstream/nooa-context-and-state/SKILL.md)
  - Dynamic context blocks (`Context`), conversation history queries (`EventQuery`), automatic summarization, and memory persistence.
- [`nooa-tools-and-skills`](./upstream/nooa-tools-and-skills/SKILL.md)
  - Methods as tools, built-in tool suites (`ShellTools`, `TodoManager`), MCP server integration, and `TextSkill` bundles.
- [`nooa-channels`](./upstream/nooa-channels/SKILL.md)
  - Reactive input handling: `Channel`/`QueueManager`, `race()` dispatch loops, background job spawning (`spawn()`), and stream producers.
- [`context-blocks`](./upstream/context-blocks/SKILL.md)
  - System prompt block management and dynamic runtime state binding.

---

## 3. Extensibility, Middleware & Self-Extension

- [`nooa-self-extending`](./upstream/nooa-self-extending/SKILL.md)
  - Agent-authored persistent code libraries (`self.libs`), in-cell helper generation, and `@slash_command` registration.
- [`nooa-middleware-hooks`](./upstream/nooa-middleware-hooks/SKILL.md)
  - Execution interception: Guardrail middleware (`intercept()`), event observers (`on()`), and custom instrumentation hooks.

---

## 4. Tracing & Debugging

- [`nooa-capturing-traces`](./upstream/nooa-capturing-traces/SKILL.md)
  - Trace capturing: Automatic tracing, `enable_tracing` exporters (JSONL, OTLP, Langfuse), and `@no_trace` masking.
- [`nooa-trace-viewer`](./upstream/nooa-trace-viewer/SKILL.md)
  - Running and using the web trace viewer UI (`nooa start-dev`) at `http://localhost:5001`.
- [`nooa-trace-explorer`](./upstream/nooa-trace-explorer/SKILL.md)
  - Programmatic trace analysis via `trace-explorer` CLI and the `TraceExplorer` Python API.
