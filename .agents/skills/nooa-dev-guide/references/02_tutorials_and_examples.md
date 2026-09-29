# 02. Tutorials & Examples Index

This document provides a structured index of the reference tutorial notebooks and quickstart example scripts provided in the NOOA repository.

---

## 1. Core Jupyter Notebook Tutorials (`notebook_tutorials/`)

| # | Notebook File | Core Focus | Key Learning Objectives |
| :---: | :--- | :--- | :--- |
| **01** | `01_your_first_agent.ipynb` | First Object-Oriented Agent | • Subclassing `Agent` and defining `...` generation methods<br>• Exposing regular methods as LLM-callable tools<br>• Enforcing typed returns with Pydantic validation<br>• Connecting to the live Trace Viewer |
| **02** | `02_choosing_a_strategy.ipynb` | Strategy Selection | • `CodeActStrategy` (iterative Python REPL reasoning loop)<br>• `PredictStrategy` (direct single-pass structured extraction)<br>• Applying strategy overrides via `@strategy` |
| **03** | `03_codeact_tools_and_live_objects.ipynb` | Live Objects & REPL State | • Passing large live objects in-memory (pass-by-reference) instead of JSON serialization<br>• Manipulating live state inside CodeAct cells<br>• Recursive Language Model (RLM) fundamentals |
| **04** | `04_composing_subagents.ipynb` | Subagent Composition | • Composing multi-agent systems with standard Python patterns<br>• Parallel agent execution via `asyncio.gather`<br>• Dynamically instantiating and calling subagents from LLM-generated code |

---

## 2. Quickstart Examples Catalogue (`examples/quickstart/`)

15 standalone runnable scripts demonstrating distinct framework capabilities:

| # | Example Script | Covered Capability |
| :---: | :--- | :--- |
| **01** | `01_first_generation_method.py` | Basic `...` method declaration and `get_llm_client` initialization |
| **02** | `02_structured_outputs.py` | Enforcing validated JSON outputs using Pydantic `BaseModel` |
| **03** | `03_codeact_tools.py` | Writing deterministic helper methods for CodeAct tool invocation |
| **04** | `04_strategies.py` | Mixing `CodeAct` and `Predict` strategies within the same agent class |
| **05** | `05_progressive_disclosure.py` | Enabling autonomous API discovery with `{doc(self)}` |
| **06** | `06_tracing.py` | Initializing OpenTelemetry tracing and dumping JSONL session logs |
| **07** | `07_dynamic_prompts.py` | Binding dynamic instance variables (`{self.attr}`) into prompt templates |
| **08** | `08_context_blocks.py` | Static cached prompt prefixes and dynamic per-turn context blocks |
| **09** | `09_summarization.py` | Auto-compressing and summarizing long conversation histories |
| **10** | `10_skills.py` | Injecting modular reusable guidance packages using `TextSkill` |
| **11** | `11_mcp.py` | Connecting Model Context Protocol (MCP) server tools to an agent |
| **12** | `12_memory.py` | Long-term memory persistence with `nooa-memory` |
| **13** | `13_multimodal.py` | Multi-modal media inputs (images) and perception processing |
| **14** | `14_atif_trajectory.py` | Standardized agent execution trajectory export |
| **15** | `15_nemo_relay.py` | Enterprise orchestration using NeMo Relay |
