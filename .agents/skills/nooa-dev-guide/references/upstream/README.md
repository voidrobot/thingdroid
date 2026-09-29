# Upstream NVIDIA-labs OO Agents Skills

This directory contains self-contained copies of the official coding-agent skills authored by the NVIDIA NeMo team for the **[NVIDIA-labs Object Oriented Agents (NOOA)](https://github.com/NVIDIA-NeMo/labs-OO-Agents)** framework.

---

## 📌 Metadata & Provenance

- **Upstream Repository**: [`https://github.com/NVIDIA-NeMo/labs-OO-Agents`](https://github.com/NVIDIA-NeMo/labs-OO-Agents)
- **Source Directory**: `skills/`
- **Aligned Version**: `v0.0.10`
- **Synced Commit**: `c28e05a4e5eeadb988cd27a31841e32b14d00f65` (`refs/tags/v0.0.10`)
- **License**: Apache-2.0 (Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES)
- **Sync Runbook**: [`references/06_syncing_with_upstream.md`](../06_syncing_with_upstream.md)

---

## 📁 Bundled Skills (13 Authoring Guides)

| Directory | Skill Name | Focus Area |
| :--- | :--- | :--- |
| [`nooa-agent-authoring/`](./nooa-agent-authoring/SKILL.md) | `nooa-agent-authoring` | Core Agent class design, `...` generation methods, docstring prompts, structured outputs, subagents |
| [`nooa-codeact-advanced/`](./nooa-codeact-advanced/SKILL.md) | `nooa-codeact-advanced` | CodeAct prefill, loop guards, truncation tuning, execution restrictions, PredictConfig tuning |
| [`nooa-agentdoc/`](./nooa-agentdoc/SKILL.md) | `nooa-agentdoc` | Formatting LLM-visible docstrings & schemas with `doc()`, `spec()`, `hidden`, and `Annotated` |
| [`nooa-context-and-state/`](./nooa-context-and-state/SKILL.md) | `nooa-context-and-state` | Dynamic context blocks, event queries (`EventQuery`), history summarization, and memory |
| [`nooa-tools-and-skills/`](./nooa-tools-and-skills/SKILL.md) | `nooa-tools-and-skills` | Exposing methods as tools, built-in `ShellTools`/`TodoManager`, MCP server integration, `TextSkill` |
| [`nooa-channels/`](./nooa-channels/SKILL.md) | `nooa-channels` | Reactive queues, `race()` dispatch loops, background job spawning, and producers |
| [`nooa-self-extending/`](./nooa-self-extending/SKILL.md) | `nooa-self-extending` | Dynamic persistent skill libraries (`self.libs`), in-cell helpers, and `@slash_command` |
| [`nooa-middleware-hooks/`](./nooa-middleware-hooks/SKILL.md) | `nooa-middleware-hooks` | Interception middleware (`intercept()`), event observers (`on()`), and instrumentation |
| [`nooa-capturing-traces/`](./nooa-capturing-traces/SKILL.md) | `nooa-capturing-traces` | Tracing with OpenTelemetry/OpenInference, JSONL export, OTLP collectors, and Langfuse |
| [`nooa-trace-viewer/`](./nooa-trace-viewer/SKILL.md) | `nooa-trace-viewer` | Running and using the web trace viewer (`nooa start-dev`) at `localhost:5001` |
| [`nooa-trace-explorer/`](./nooa-trace-explorer/SKILL.md) | `nooa-trace-explorer` | Programmatic trace querying with `trace-explorer` CLI and `TraceExplorer` library |
| [`refine-agent-prompt/`](./refine-agent-prompt/SKILL.md) | `refine-agent-prompt` | Optimizing prompt instructions for NOOA agent classes and generation methods |
| [`context-blocks/`](./context-blocks/SKILL.md) | `context-blocks` | Dynamic system prompt blocks and runtime state management |

---

## 🔄 How to Update from Upstream

To refresh these skills from the latest upstream commit, follow the Agent Runbook in [`references/06_syncing_with_upstream.md`](../06_syncing_with_upstream.md) or simply instruct your AI assistant:
> *"Please sync the bundled NOOA skills with the latest upstream repository."*
