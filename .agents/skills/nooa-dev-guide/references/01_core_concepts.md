# 01. NOOA Core Concepts & Architecture

NVIDIA-labs Object Oriented Agents (NOOA / `labs-OO-Agents`) is a Pythonic, object-oriented framework for authoring, composing, and executing LLM agents.

---

## 1. Agent Class Anatomy (`Agent`)

An agent is defined as a standard Python class inheriting from `nooa.Agent`:

```python
import asyncio
from typing import Annotated
from nooa import Agent
from nooa.unifiedllm import get_llm_client

llm = get_llm_client("gpt-4o-mini")  # LiteLLM name, registry alias, or CompletionClient

class TechAnalyst(Agent, llm=llm):
    """An expert agent that performs deep technical analysis."""  # Class docstring -> static system prompt prefix

    # 1. State / Attributes (type annotated)
    max_items: int = 10

    # 2. Deterministic Tool (regular Python method)
    def compute_score(self, metrics: list[float]) -> float:
        """Calculate the average metric score."""
        return sum(metrics) / len(metrics) if metrics else 0.0

    # 3. Agentic Method (implemented by LLM at runtime via '...')
    async def analyze(
        self,
        topic: Annotated[str, "The technical domain or topic to analyze"],
    ) -> Annotated[str, "Comprehensive analysis report"]:
        """Analyze the given topic and synthesize findings."""
        ...
```

---

## 2. The Three Fundamental Rules

1. **`...` (Ellipsis) = Agentic Method**
   - An `async` method whose body ends in `...` is dynamically implemented by an LLM at call time.
   - Any method with a concrete body is executed directly as plain deterministic Python.

2. **Docstring = Prompt**
   - The method docstring (along with method name, signature, and class docstring) serves as the instruction prompt sent to the LLM.
   - **Rule**: Parameters are automatically rendered in the prompt signature. Do not manually format `{param}` into the docstring text. Use curly braces only for self-attributes like `{self.max_items}` or expressions.

3. **Return Type = Contract**
   - The framework validates the LLM's output against the annotated return type (Pydantic `BaseModel`, `TypedDict`, primitive types, or containers).
   - If validation fails, error feedback is returned to the LLM for automatic retry.

---

## 3. Strategy Selection: CodeAct vs. Predict

NOOA supports multiple execution strategies configured via the `@strategy` decorator:

| Strategy | Execution Mechanism | Ideal Use Cases |
| :--- | :--- | :--- |
| **`CodeActStrategy`** *(Default)* | The LLM writes and executes Python code iteratively in an in-process REPL, calling tools, inspecting variables, and handling errors before returning a result. | Multi-step reasoning, tool orchestration, code analysis, complex workflows. |
| **`PredictStrategy`** | A single-shot LLM completion that produces structured output conforming directly to the return type annotation without REPL execution. | Fast classification, simple extraction, single-pass summarization. |

### Example: Using `PredictStrategy`

```python
from nooa import Agent, strategy
from nooa.strategies import PredictStrategy
from pydantic import BaseModel

class Classification(BaseModel):
    category: str
    confidence: float

class TriageAgent(Agent, llm=llm):
    @strategy(PredictStrategy())
    async def classify_ticket(self, description: str) -> Classification:
        """Classify the incoming support ticket into a category with a confidence score."""
        ...
```

---

## 4. Visibility Control (Pythonic Public / Private)

NOOA follows standard Python conventions for LLM visibility:

- **Module Level**: Imports, constants, and functions are visible to the LLM in REPL scope unless decorated with `@hidden`, wrapped in `with hidden:`, or typed as `Annotated[T, hidden]`.
- **Class Level**:
  - **Public methods/attributes**: Visible to the LLM and included in `doc(self)` tool documentation.
  - **`_private` methods/attributes**: Hidden from the LLM by default.
  - **Overriding visibility**: Use `@hidden` on a public method to hide it, or `@spec(hidden=False)` on a private method to expose it.

```python
from typing import Annotated
from nooa import Agent, hidden, spec

with hidden:
    import internal_credentials_vault  # Completely hidden from LLM REPL namespace

class SecureAgent(Agent, llm=llm):
    api_token: Annotated[str, hidden] = "secret_value"  # Field hidden from LLM

    @hidden
    def reset_internal_state(self) -> None:  # Public Python method, but hidden from LLM
        pass

    @spec(hidden=False)
    def _curated_tool(self) -> str:  # Private Python method, but exposed as tool to LLM
        """A safe helper exposed to the LLM."""
        return "result"
```

---

## 5. Self-Documentation with `doc(self)`

- Inside prompt docstrings or REPL execution, `{doc(self)}` dynamically renders the agent's public API surface, methods, and attached skills for LLM discovery.
- Use `spec()` and `Annotated[type, "description"]` to enrich docstrings with fine-grained parameter descriptions and constraints.
