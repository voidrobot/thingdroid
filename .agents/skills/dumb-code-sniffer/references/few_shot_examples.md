# Structural Anti-Pattern vs. Standard Pattern Contrasts

This document illustrates the structural contrast between code smells and robust domain design.
These patterns apply to all programming languages and paradigms.

---

### Pattern 1: Primitive Obsession vs. Domain Entity

#### Smelly Pattern (Primitive Obsession)
Using unvalidated generic primitives for domain entities:
```pseudo
function process_record(payload: Map<String, Any>) -> Map<String, Any>:
    if payload.get("status") == "active":
        entity_id = payload.get("id")
        return {"result": "success", "id": entity_id}
    return {"result": "error", "reason": "invalid"}
```

#### Standard Pattern (Strong Domain Types)
Encapsulating invariants inside dedicated domain types:
```pseudo
type EntityId:
    value: String
    invariant: value is not empty

enum EntityStatus:
    ACTIVE
    INACTIVE

type EntityRecord:
    id: EntityId
    status: EntityStatus

function process_record(record: EntityRecord) -> Result<EntityId, DomainError>:
    match record.status:
        EntityStatus.ACTIVE => Success(record.id)
        EntityStatus.INACTIVE => Failure(DomainError.InactiveEntity)
```

---

### Pattern 2: Brittle String Dispatch vs. Exhaustive Matching

#### Smelly Pattern (String Dispatches)
Controlling core state transitions with fragile string matching:
```pseudo
function dispatch_command(command: String, value: Number) -> Number:
    if command == "increase":
        return value * 1.5
    else if command == "decrease":
        return value * 0.8
    else:
        return 0.0
```

#### Standard Pattern (Exhaustive Enums)
Enforcing compiler-checked pattern matching with explicit enumerations:
```pseudo
enum CommandMode:
    INCREASE
    DECREASE

function dispatch_command(mode: CommandMode, value: Number) -> Number:
    match mode:
        CommandMode.INCREASE => value * 1.5
        CommandMode.DECREASE => value * 0.8
```

---

### Pattern 3: Blind Error Swallowing vs. Failure Propagation

#### Smelly Pattern (Blind Swallowing)
Catching broad errors without preserving context:
```pseudo
function fetch_resource() -> Resource:
    try:
        return load_from_source()
    catch Exception:
        return default_empty_resource()
```

#### Standard Pattern (Typed Error Propagation)
Preserving error context and failing fast:
```pseudo
function fetch_resource() -> Result<Resource, ResourceError>:
    return load_from_source()
```
