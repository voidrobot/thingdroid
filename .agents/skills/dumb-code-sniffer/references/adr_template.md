# Audit Decision Record (ADR) Template

## 1. Audit Overview
- **Target Project**: `<project_path>`
- **Total Findings**: `<count>`
- **Decisions Count**: `<count>` (Must equal total findings)
- **Accepted Debt Ratio**: `<percentage>` (Strict limit: 20%)

---

## 2. Decision Matrix

| Finding ID | Title | Severity | Location | Decision (`APPLIED` / `ACCEPTED_DEBT` / `FALSE_POSITIVE`) | Technical Justification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `id-001` | Primitive Obsession | WARNING | `path/to/module:45-60` | APPLIED | Encapsulated raw primitive coordinates into a validated domain type. |
| `id-002` | Blind Error Swallowing | CRITICAL | `path/to/module:102-115` | APPLIED | Propagated explicit typed errors and preserved failure context. |
| `id-003` | Primitive Obsession | WARNING | `path/to/module:12-25` | FALSE_POSITIVE | Preserved open type at boundary interface to accept dynamic extensions. |
| `id-004` | Brittle Dispatch | INFO | `path/to/module:80-95` | ACCEPTED_DEBT | Kept direct index dispatch due to verified benchmark constraints. |

---

## 3. Human Approval Gate
- Stop immediately if the accepted debt ratio exceeds 20%.
- Request explicit operator approval before applying refactoring patches.
