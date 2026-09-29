# 04. Tracing & Debugging Guide

NOOA traces every agent method call, LLM invocation, REPL code execution, and tool step as OpenTelemetry spans using OpenInference semantic conventions.

---

## 1. Web Trace Viewer UI (`nooa start-dev`)

Launch the real-time browser-based trace viewer:

```bash
# Start on default port 5001
uv run nooa start-dev

# Specify a custom port
uv run nooa start-dev --port 5002
```

Navigate to `http://localhost:5001/traces` to inspect:
- **Live REPL Code**: Exact Python code generated and executed by the LLM.
- **Prompt & Thoughts**: Full reconstructed prompt history and Chain-of-Thought output.
- **Tool Invocations**: Input arguments, return values, stdout/stderr, and exceptions.
- **Latency & Tokens**: Step-by-step latency breakdown and token consumption.

---

## 2. File-Based Trace Export (JSONL)

To export traces to local JSONL files without running a live viewer server:

```python
from nooa.tracing import enable_tracing, exporters, flush_traces

# Export session traces to ./traces/{session_id}.jsonl
enable_tracing(exporters=[exporters.jsonl("./traces")])

# ... run agent workflows ...

flush_traces()  # Force-flush pending spans before exiting
```

---

## 3. Excluding Methods from Tracing (`@no_trace`)

To prevent noisy helper functions or sensitive operations from appearing in trace logs, use `@no_trace`:

```python
from nooa import Agent, no_trace

class SecureAgent(Agent, llm=llm):
    @no_trace
    def decrypt_secret(self, encrypted_payload: str) -> str:
        """This method will not emit OpenTelemetry trace spans."""
        return "decrypted_data"
```

---

## 4. Common Debugging Gotchas

- **`ValueError: reasoning is a reserved parameter`**:
  - `reasoning` is a reserved parameter name in NOOA. Use `rationale` or `explanation` for parameter names instead.
- **`NameError` inside CodeAct REPL execution**:
  - Types used in parameters, return annotations, or helper functions must be imported or declared at the **module level (top-level)** so they are injected into `exec_globals`.
- **Parameter Duplication in Docstring Prompts**:
  - Do not write `{param_name}` in the method docstring. The framework automatically parses the method signature and injects parameters into the prompt.
