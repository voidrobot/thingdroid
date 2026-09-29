# 03. NOOA API Cheat Sheet

A collection of ready-to-use, copy-pasteable boilerplate patterns for authoring NOOA agents.

---

## 1. Basic Agent & LLM Client Setup

```python
import asyncio
from nooa import Agent
from nooa.unifiedllm import get_llm_client

# 1. Initialize LLM client (any LiteLLM model string or registry alias)
llm = get_llm_client("gpt-4o-mini")

# 2. Declare Agent class
class QAAgent(Agent, llm=llm):
    """An agent that provides clear, concise technical answers."""

    async def answer(self, question: str) -> str:
        """Answer the user's technical question accurately and concisely."""
        ...

# 3. Asynchronous execution
async def main():
    agent = QAAgent()
    response = await agent.answer("What is the core benefit of the NOOA framework?")
    print(response)

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 2. CodeAct Agent with Deterministic Tools

```python
import asyncio
from nooa import Agent
from nooa.unifiedllm import get_llm_client

llm = get_llm_client("gpt-4o-mini")

class MathSolver(Agent, llm=llm):
    """A mathematical reasoning agent with helper tools."""

    # Python methods on self serve as LLM-callable tools
    def multiply(self, a: float, b: float) -> float:
        """Multiply two floating-point numbers."""
        return a * b

    def power(self, base: float, exp: float) -> float:
        """Compute base raised to the power of exp."""
        return base ** exp

    # LLM generation method (uses CodeAct to invoke self.multiply / self.power)
    async def solve(self, problem: str) -> str:
        """Analyze the mathematical problem and compute the result using helper tools."""
        ...

async def main():
    agent = MathSolver()
    result = await agent.solve("What is (2 ** 10) * 5?")
    print(result)

asyncio.run(main())
```

---

## 3. Structured Outputs (`PredictStrategy` + Pydantic)

```python
import asyncio
from pydantic import BaseModel, Field
from nooa import Agent, strategy
from nooa.strategies import PredictStrategy
from nooa.unifiedllm import get_llm_client

llm = get_llm_client("gpt-4o-mini")

class UserProfile(BaseModel):
    name: str = Field(description="Full name of the user")
    age: int = Field(description="Age in years")
    skills: list[str] = Field(description="List of primary technical skills")

class ProfileExtractor(Agent, llm=llm):
    """Extracts structured entities from unstructured resume text."""

    @strategy(PredictStrategy())
    async def extract_profile(self, text: str) -> UserProfile:
        """Extract the user's name, age, and technical skills from the text."""
        ...

async def main():
    agent = ProfileExtractor()
    raw_bio = "Hi, I am Alex, 29 years old. I work with Python, PyTorch, and Docker."
    profile = await agent.extract_profile(raw_bio)
    print(f"Name: {profile.name}, Skills: {profile.skills}")

asyncio.run(main())
```

---

## 4. Multi-Agent Parallel Composition (`asyncio.gather`)

```python
import asyncio
from nooa import Agent
from nooa.unifiedllm import get_llm_client

llm = get_llm_client("gpt-4o-mini")

class CodeReviewer(Agent, llm=llm):
    async def review_security(self, code: str) -> str:
        """Audit the code for security vulnerabilities and injection risks."""
        ...

    async def review_performance(self, code: str) -> str:
        """Analyze the code for algorithmic efficiency and bottlenecks."""
        ...

class ReviewOrchestrator:
    def __init__(self):
        self.reviewer = CodeReviewer()

    async def full_audit(self, code: str) -> dict[str, str]:
        # Concurrently execute multiple agentic tasks
        sec_task = self.reviewer.review_security(code)
        perf_task = self.reviewer.review_performance(code)

        sec_report, perf_report = await asyncio.gather(sec_task, perf_task)
        return {
            "security": sec_report,
            "performance": perf_report,
        }
```

---

## 5. Dynamic Context Blocks (`Context`)

```python
import datetime
from nooa import Agent, Context
from nooa.unifiedllm import get_llm_client

llm = get_llm_client("gpt-4o-mini")

class ContextAwareAgent(Agent, llm=llm):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 1. Static prompt prefix (optimized for prompt caching)
        self.context["guidelines"] = Context("Always format code blocks with language tags.", prefix=True)

        # 2. Dynamic context block re-evaluated on each turn
        self.context["timestamp"] = Context(expr="self.get_time()")

    def get_time(self) -> str:
        return datetime.datetime.now(datetime.timezone.utc).isoformat()
```
