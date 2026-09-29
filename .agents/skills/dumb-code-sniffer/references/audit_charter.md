# Code Quality Audit Charter & Anti-Pattern Taxonomy

This charter defines universal criteria for structural code smells and architectural anti-patterns.
These principles apply to all programming languages and architectures.

---

## 0. Meta-Evaluation Filter (Postel's Law)

Pass these two evaluation filters before registering any finding:

1. **Boundary Openness vs. Core Invariants**:
   - System boundaries must accept unknown data gracefully.
   - Do not flag flexible types at external input boundaries as weak typing.
   - Enforce strict typing only within the core domain logic.

2. **Destructive Remedy Falsification**:
   - Verify that your proposed remedy does not break future extensibility.
   - If a remedy makes the architecture brittle, discard the finding.
   - Accept legitimate trade-offs as valid architecture.

---

## 1. Core Anti-Pattern Taxonomy

### 1. Primitive Obsession
- **Description**: Using raw primitives for complex domain concepts.
- **Violation**: Passing loose primitives for identifiers, coordinates, and state codes.
- **Remedy**: Model domain types with strict invariants. Make illegal states unrepresentable.

### 2. Brittle Dispatch and Implicit Contracts
- **Description**: Controlling branching logic with unvalidated string comparisons.
- **Violation**: Branching on raw string flags instead of verified schemas.
- **Remedy**: Use compiler-checked enumerations and exhaustive pattern matching.

### 3. Blind Error Swallowing
- **Description**: Hiding failure contexts and unwrapping fallible operations unsafely.
- **Violation**: Catching broad exceptions without logging, or panicking indiscriminately.
- **Remedy**: Fail fast, preserve error context, and propagate typed errors.

### 4. Ad-hoc Data Munging
- **Description**: Parsing structured protocols with manual string manipulation.
- **Violation**: Splitting text or packing bytes manually when standard codecs exist.
- **Remedy**: Use dedicated parsers, codecs, and serialization libraries.

### 5. Leaky States and Mutable Flags
- **Description**: Managing lifecycle transitions with scattered boolean flags.
- **Violation**: Exposing mutable intermediate states that violate domain invariants.
- **Remedy**: Use explicit finite state machines and encapsulated state models.

---

## 2. Refactoring Governance: Proactive Architecture Synthesis and Semantic Invariance

Apply these three invariant rules to all code refactoring tasks:

1. **Proactive Domain Modeling & Architecture Synthesis**:
   - The refactoring agent takes full initiative to design robust domain models, enums, dataclasses, and state machines.
   - Do not settle for mechanical line-by-line patching; synthesize superior internal architecture based on complete file context.
   - The sniffer tool provides pin-pointed diagnostic evidence, while the agent leads the creative architectural solution.

2. **Strict Observable Behavioral Equivalence**:
   - Keep 100% equivalent external behavior before and after refactoring.
   - Preserve all public API signatures, parameter types, and return values.
   - Maintain complete backward compatibility for external callers.

3. **Zero Test Alteration Rule**:
   - Existing automated test suites must pass without changing test code.
   - Modifying test assertions to make a test pass is strictly forbidden.
   - A failing test indicates a broken refactoring contract.
