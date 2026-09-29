# dumb-code-sniffer

> **Tree-sitter 선언적 AST 슬라이싱, O(1) 위상 인덱싱, NOOA 서브에이전트 기반의 언어 독립적 정적 코드 스멜 및 아키텍처 결함 감사 스킬**

---

## 1. 개요 (Overview)

`dumb-code-sniffer`는 대규모 다국어(Rust, Python, TypeScript, C, C++) 코드베이스에서 발생하는 구조적 나태함, 코드 악취(Code Smell), 그리고 아키텍처 안티패턴을 선제적으로 식별하고 감사하는 정적 분석 도구이다.

코드가 문법적으로 유효하고 정상 동작하더라도, 언어 표준 관용구, 타입 안전성, 견고한 추상화를 우회하고 지름길을 택한 결함을 객관적으로 적발하여 증적(물리 라인, 바이트 오프셋, 위반 근거)을 수집한다.

---

## 2. 목적 및 설계 철학 (Objectives & Philosophy)

1. **2단계 지능 분업 모델: 숲과 나무의 분리 (Two-Tier Intelligence: Forest vs. Trees)**:
   - **Tier 1 (미시적 정찰견 - NOOA 서브에이전트)**: 1,000줄 단위로 잘린 국소 AST 청크(`code_slice`)만을 현미경으로 보며, 의심스러운 냄새와 위반 후보(Candidates)를 거시적 맥락 걱정 없이 가차 없이 전수 고발한다.
   - **Tier 2 (거시적 총괄 아키텍트 - 메인 에이전트)**: 정찰견이 수집한 리포트(`summary.json`)를 펼쳐놓고, 리포지토리 전체 구조, 경계 인터페이스, 비즈니스 목표라는 **"숲(전체 구조)"**을 조망한다. 각 후보에 대해 의도된 경계 다형성인지(`FALSE_POSITIVE`), 정당한 성능 트레이드오프인지(`ACCEPTED_DEBT`), 진짜 도메인 결함인지(`APPLIED`)를 주체적으로 비판 검토하여 수용과 기각을 결단한다.

2. **감사 전용 및 비디버깅 원칙 (Non-Debugging & Reporting Only)**:
   - 감사 에이전트의 책임을 기능 디버깅이나 런타임 오류 해결과 엄격히 분리한다.
   - 결함을 임의로 패치하거나 가상의 입력을 시험하는 행위를 금지하며, 오직 아키텍처 규약 위반 근거와 물리 위치만을 보고서로 산출한다.

2. **무지연(Zero-Drift) 선언적 구문 분석**:
   - 문자열 분할(`split`), 정규식, 계단식 조건문 같은 단순 규칙 기반 파싱 흉내를 전면 배제한다.
   - Tree-sitter의 선언적 S-expression 쿼리로 AST 경계를 식별하며, 원본 파일의 0바이트부터 끝까지 빈틈없이(Contiguous) 커버하여 바이트 오차 0%를 유지한다.

3. **CST 1회 파싱 및 메모리 누수 방지 (Zero Memory Leak)**:
   - 구체 구문 트리(CST) 전체를 LLM 컨텍스트에 주입하거나 메모리에 장기 유지하지 않는다.
   - 애플리케이션 초기화 시점에 전역 심볼 테이블을 1회 구축한 뒤 구문 트리 객체는 즉시 메모리에서 해제(`del tree`)한다. 호출 관계(Call Graph)는 온디맨드로 지연 평가(Lazy-evaluation) 및 캐싱한다.

4. **로컬 슬라이싱과 전역 위상 인지의 결합 (Topological Awareness)**:
   - AST 선언 단위(함수, 구조체, 클래스)를 보존하는 Bin-Packing 알고리즘으로 코드를 분할하여 국소 분석의 정밀도를 확보한다.
   - 국소 컨텍스트 매몰로 인한 시야 협착을 방지하기 위해 에이전트에게 전역 위상 도구(`find_callers`, `find_callees`, `search_symbol`, `get_file_outline`)를 제공하여 상호 검증한다.

5. **기만 방지 1:1 Audit Decision Record (ADR) 거버넌스**:
   - 검출된 모든 결함(`DumbFinding`)에 대해 1:1로 판정(`APPLIED`, `ACCEPTED_DEBT`, `FALSE_POSITIVE`)을 기록한다.
   - 결함의 자의적 누락(Silent Dropping)을 방지하며, 허용 부채(`ACCEPTED_DEBT`) 비율이 20%를 초과할 경우 인간 승인 게이트를 강제한다.

6. **국소 부품 치환 및 외부 거동 불변성 (In-Place Component Substitution & Semantic Invariance)**:
   - 리팩토링은 아키텍처 대격변이나 모듈 경계 재설계가 아니며, 결함이 있는 내부 부품을 견고한 도메인 타입으로 1:1 국소 치환하는 것이다.
   - 외부 관측 가능한 거동(Observable Behavior)과 공개 API 계약을 100% 보존해야 한다.
   - 대상 프로젝트의 빌드/테스트 도구를 스스로 탐색하여 사전 베이스라인을 확인하고, 기존 테스트 코드를 단 한 줄도 수정하지 않고 그대로 통과(Zero Test Alteration Rule)시켜 무결성을 입증한다.

7. **의도 확인 및 역질문 게이트 (Clarification Gate & Mode Distinction)**:
   - 에이전트는 작업 착수 전 사용자 의도가 **모드 A (감사 및 리포트 산출 전용)**인지, **모드 B (감사 후 계획 승인을 거친 리팩토링까지 수행)**인지 반드시 식별한다.
   - 대상 경로나 작업 모드가 조금이라도 모호할 경우 수동 파일 탐색(`list_dir`, `view_file`)으로 침묵 지연을 발생시키지 않고, 즉시 사용자에게 역질문하여 확인한다.

8. **비파괴 조사 도구 원칙 (Read-Only Research Tooling)**:
   - `run.py audit` 및 `run.py slice`는 소스코드를 절대 변경하지 않는 비파괴적 정적 조사 도구이다.
   - 계획 수립 이전의 조사(Research) 단계에서 사전 승인 대기 없이 즉각 실행하여 객관적 정량 지표(`summary.json`)를 선제 확보한다.

---

## 3. 시스템 아키텍처 (Architecture)

시스템은 제어 평면, 공유 구문 분석 엔진, NOOA 도메인 스킬, 그리고 서브에이전트 계층으로 모듈화되어 동작한다.

```mermaid
flowchart TD
    subgraph ControlPlane["<b>오케스트레이터 제어 평면 (run.py)</b>"]
        A1["소스 파일 전수 스캔 및 필터링"]
        A2["TreeSitterSlicer (AST Bin-Packing 청킹)"]
        A3["asyncio.gather 병렬 팬아웃 풀"]
        A4["결함 정규화 및 JSON 보고서 생성"]
    end

    subgraph EnginePlane["<b>공유 정적 분석 엔진 (engine/)</b>"]
        B1["TreeSitterParserPool (파서 및 쿼리 캐시)"]
        B2["LanguageRegistry (다국어 S-expression 선언)"]
        B3["TreeSitterEngine (전역 심볼 및 지연 호출 그래프)"]
    end

    subgraph AgentPlane["<b>NOOA 에이전트 계층 (agent/)</b>"]
        C1["DumbCodeSnifferSkill (위상 탐색 도구)"]
        C2["DumbCodeSnifferAgent (PredictStrategy 병렬 감사)"]
    end

    A1 --> B3
    B1 --> B3
    B2 --> B1
    A2 --> A3
    B3 -.->|"Pass-by-Reference"| C1
    C1 --> C2
    A3 --> C2
    C2 --> A4
```

### 핵심 컴포넌트 목록
- **`scripts/models/contracts.py`**: `MatchAnchor`, `DumbFinding`, `DumbReport`, `FileAuditReport`, `AuditSummaryManifest`, `AuditDecisionRecord` 등 Pydantic 불변 데이터 모델 정의.
- **`scripts/engine/parser.py`**: Tree-sitter 0.26+ 호환 파서 풀 관리자.
- **`scripts/engine/registry.py`**: Rust, Python, TypeScript, C, C++ 5개 언어별 선언문/호출부 S-expression 정의.
- **`scripts/engine/slicer.py`**: 선언 경계를 보존하는 무지연 AST Bin-Packing 슬라이서.
- **`scripts/engine/indexer.py`**: 심볼 테이블 구축 및 온디맨드 호출자/피호출자 분석 엔진.
- **`scripts/agent/skill.py`**: NOOA 에이전트에 노출되는 위상 조회 도구 래퍼.
- **`scripts/agent/sniffer.py`**: 구조적 결함을 전수 식별하는 NOOA `PredictStrategy` 감사 에이전트.
- **`scripts/run.py`**: CLI 진입점 및 비동기 동시성 오케스트레이터.

---

## 4. NOOA 감사 에이전트 입력 구조 및 구체적 예시 (NOOA Agent Input Specification)

`DumbCodeSnifferAgent`는 NOOA의 `PredictStrategy`를 통해 구동되는 단일 턴(Single-Turn) 정밀 감사 객체이다. 다중 턴 도구 호출의 오버헤드와 비결정성을 방지하기 위해, 오케스트레이터(`run.py`)가 AST 슬라이싱 결과와 교차 파일 의존성(Cross-File Dependencies)을 사전에 해결(Pre-fetch)하여 단일 호출 인자로 주입한다.

### 1) 입력 인터페이스 계약

감사 에이전트는 다음 메서드 계약에 따라 입력을 전달받는다:

```python
@strategy(PredictStrategy())
async def audit_code_slice(
    self,
    code_slice: str,
    anchor: MatchAnchor,
    resolved_dependencies: str = "",
) -> DumbReport:
    """단일 AST 코드 슬라이스를 전수 검사하여 모든 구조적 결함을 식별한다."""
```

| 파라미터 | 타입 | 설명 |
|---|---|---|
| **`code_slice`** | `str` | Tree-sitter가 함수/클래스 경계를 보존하여 추출한 실제 소스코드 원문. |
| **`anchor`** | `MatchAnchor` | 물리적 파일 경로, 언어, 1-based 시작/종료 라인, 0-based 절대 바이트 오프셋 메타데이터. |
| **`resolved_dependencies`** | `str` | 해당 슬라이스 내부에서 참조하는 외부 심볼(모델, 구조체, 열거형)의 원본 정의 코드 스니펫. |

---

### 2) 실제 입력 페이로드 예시 (Concrete Input Example)

다음은 [`scripts/engine/slicer.py`](file:///home/void/workspace/microduck_study/.agents/skills/dumb-code-sniffer/scripts/engine/slicer.py)의 슬라이스를 감사할 때 NOOA 에이전트 객체에 실제로 주입되는 3대 입력 요소의 예시이다.

#### A. `code_slice` (검사 대상 AST 슬라이스 원문)
함수나 클래스의 중간이 잘리지 않고 완결된 구조로 전달된다:
```python
def slice_file(
    self,
    file_path: Path | str,
    target_chunk_lines: int = 1000,
    min_chunk_bytes: int = 30,
) -> List[Tuple[MatchAnchor, str]]:
    p = Path(file_path)
    if not p.is_file():
        return []

    cfg: Optional[LanguageConfig] = detect_language_by_path(p)
    if not cfg:
        return []

    raw_bytes = p.read_bytes()
    if not raw_bytes.strip() or len(raw_bytes) < min_chunk_bytes:
        return []

    tree = self.pool.parse_source(raw_bytes, cfg.tree_sitter_lang)
    root = tree.root_node
    # ... (생략: 함수 전체 원문이 100% 보존되어 전달됨)
```

#### B. `anchor` (물리 위치 메타데이터 Pydantic 객체)
코드의 절대 좌표를 보장하여 결과 리포트와 리팩토링 패치 적용 시의 오차를 원천 방지한다:
```python
MatchAnchor(
    file_path="scripts/engine/slicer.py",
    language="python",
    start_line=19,
    end_line=198,
    start_byte=643,
    end_byte=7976
)
```

#### C. `resolved_dependencies` (사전 해결된 외부 의존성 컨텍스트)
현재 코드 슬라이스가 참조하는 외부 클래스(`MatchAnchor`, `LanguageConfig`)의 원본 정의가 주입된다. 이를 통해 에이전트는 프로젝트 내에 이미 강력한 도메인 타입이 존재함에도 불구하고 이를 우회하여 원시 튜플/문자열을 썼는지를 교차 검증할 수 있다:
```text
[Cross-File Dependency Definitions]
// From contracts.py (class_definition MatchAnchor):
class MatchAnchor(BaseModel):
    """Exact physical location of an AST code slice within a source file."""
    file_path: str = Field(description="Relative or absolute path to the source file")
    language: str = Field(description="Programming language identifier (e.g. rust, python)")
    start_line: int = Field(ge=1, description="1-based starting line number")
    end_line: int = Field(ge=1, description="1-based ending line number")
    start_byte: int = Field(ge=0, description="0-based absolute start byte offset")
    end_byte: int = Field(ge=0, description="0-based absolute end byte offset")

// From registry.py (class_definition LanguageConfig):
class LanguageConfig(BaseModel):
    """Language grammar, file extensions, and Tree-sitter query definitions."""
    name: str = Field(description="Language name identifier")
    extensions: List[str] = Field(description="Recognized source file extensions")
    tree_sitter_lang: str = Field(description="Language name loaded by TreeSitter parser")
    definitions_query: str = Field(description="S-expression query capturing declaration nodes")
```

---

### 3) 에이전트의 감사 수행 및 출력 (`DumbReport`)

에이전트는 프롬프트 시스템 지침에 선언된 5대 감사 축(Primitive Obsession, Brittle Conditionals, Error Swallowing, Ad-hoc Munging, Mutable Flags)을 기준으로 위 입력을 종합 대조하여 Pydantic 모델인 `DumbReport`를 반환한다:

```json
{
  "chunk_id": "slicer.py:19",
  "has_dumb_code": true,
  "findings": [
    {
      "finding_id": "DS_SLICER_TUPLE_INDEX",
      "dumb_title": "Tuple Index Primitive Obsession",
      "severity": "WARNING",
      "anchor": {
        "file_path": "scripts/engine/slicer.py",
        "language": "python",
        "start_line": 52,
        "end_line": 52,
        "start_byte": 1640,
        "end_byte": 1672
      },
      "culprit_code": "total_lines = root.end_point[0] + 1",
      "violation_explanation": "Tree-sitter Point 튜플의 인덱스 0에 직접 접근하여 가독성과 의미를 훼손함. end_row, _ = root.end_point 형태로 명시적 언패킹을 사용해야 함.",
      "recommended_direction": "Point 튜플을 명시적으로 언패킹하여 행(row) 좌표임을 명시할 것."
    }
  ]
}
```

---

## 5. 3단계 엔드투엔드 워크플로우 (Workflow)

```mermaid
sequenceDiagram
    autonumber
    actor User as 사용자
    participant Main as 메인 에이전트 (Architect)
    participant Engine as 파이썬 감사 엔진 (run.py)
    participant Sniffer as NOOA SnifferAgent (Tier 1)
    participant Worker as Worker Subagent (Mechanic)
    participant Codebase as 코드베이스

    Note over Main: Phase 1. Audit Scoping
    User->>Main: 대상 코드 감사 요청
    Main->>Codebase: 디렉터리 정찰 (--ignore-dirs 필터링 반영)
    Main->>Engine: 감사 대상 경로 및 옵션 전달

    Note over Engine,Sniffer: Phase 2. Parallel Audit
    Engine->>Codebase: 1회 정적 심볼 색인 및 AST 슬라이싱
    Engine->>Sniffer: 슬라이스 병렬 팬아웃 (asyncio.Semaphore)
    Sniffer-->>Engine: DumbReport 반환 (전수 결함 집계)
    Engine-->>Main: summary.json 및 미러링된 reports/ 저장

    Note over Main,Worker: Phase 3. Isolated Refactoring & Verification
    Main->>Codebase: 프로젝트 빌드/테스트 명령어 자율 탐색
    Main->>Codebase: 사전 베이스라인(Green 상태) 검증 실행
    loop 파일 큐 순회 (File-by-File)
        Main->>Main: reports/<file>.json 로드 & 1:1 ADR 판정 (APPLIED / DEBT / FALSE_POSITIVE)
        opt APPLIED 항목 존재 시
            Main->>Worker: 격리 서브에이전트 스폰 (작업 지시서 + 테스트 명령 주입)
            Worker->>Codebase: 국소 1:1 부품 치환 (아키텍처/공개API 보존)
            Worker->>Codebase: 검증 테스트 실행 (Zero Test Alteration)
            Worker-->>Main: 패치 diff 및 검증 결과 반환
        end
        Main->>Main: ADR 매니페스트 기록 및 부채율(<= 20%) 확인
    end
    Main->>User: 최종 감사 및 리팩토링 ADR 보고서 보고
```

1. **Phase 1: 감사 범위 및 실행 모드 획정 (Clarification & Scope Gate)**
   - 사용자 의도를 확인하여 실행 모드를 결정한다:
     - **모드 A (Audit Only)**: 정적 슬라이싱 및 LLM 감사를 거쳐 `summary.json` 및 ADR 보고서만 산출 (소스 수정 없음).
     - **모드 B (Audit & Refactor)**: 감사 결과를 바탕으로 계획서(`implementation_plan.md`)를 작성하고, 사용자 승인 후 코드 리팩토링까지 수행.
   - 대상 경로(`--target`)나 모드가 모호할 경우 임의로 소스를 수동 탐색(`list_dir`, `view_file`)하지 않고, 즉시 사용자에게 역질문하여 확정한다.
   - 빌드/VCS 산출물(`.git`, `.venv`, `.cache`, `target`, `build` 등) 및 사용자 지정 서드파티 디렉터리(`--ignore-dirs`)를 배제한다.

2. **Phase 2: 무지연 AST 분할 및 병렬 감사 (Python Engine)**
   - `TreeSitterSlicer`가 함수/클래스 정의 단위로 코드를 분할한다 (기본 1,000라인 예산).
   - `TreeSitterEngine`의 참조를 주입받은 `DumbCodeSnifferAgent` 풀이 비동기 병렬로 정적 감사를 수행한다.
   - 실행 시 기존 `reports/` 디렉터리와 레거시 산출물을 자동으로 초기화(Purge)하여 삭제/이름 변경된 파일의 유령 리포트 잔존을 원천 방지한다.
   - 결과는 `.cache/dumb-code-sniffer/<project>/summary.json` 및 소스 트리를 미러링한 `reports/` 디렉터리에 개별 파일로 분할 저장된다.

3. **Phase 3: 자율 리팩토링 및 원자적 검증 프로토콜 (Mode B 선택 시에만 수행)**
   - **3.1 Antigravity 아티팩트(`task.md`) 자동 생성 및 승인**: `run.py checklist`를 실행하여 파일별 Findings가 망라된 `task.md` 체크리스트를 자동 생성하고, 프로젝트 네이티브 베이스라인 테스트 확인 후 `implementation_plan.md` 승인을 획득한다.
   - **3.2 1파일 1체크 원자적 실행 루프**: 메인 에이전트가 `task.md`를 보며 한 번에 한 파일씩 [보고서 검토 ➔ 자율 판정(APPLIED / ACCEPTED_DEBT / FALSE_POSITIVE) ➔ 코드 수정 ➔ 네이티브 테스트 통과 ➔ task.md 체크] 루프를 자율 완주한다.
   - **3.3 주기적 진행 상황 보고 (Heartbeat)**: 수 시간 소요되는 대규모 작업 시 침묵하지 않고, 상위 디렉터리/모듈 또는 3~5개 파일 단위마다 정량 진행률과 누적 ADR 통계를 사용자에게 브리핑한다.
   - **3.4 ADR 기록 및 부채 상한 게이트**: `task.md`에 모든 파일이 판정되어 미완료(`[ ]`) 항목이 0개여야 완료할 수 있으며, 허용 부채 비율(`ACCEPTED_DEBT` 20% 이하)을 엄격히 감시한다.

---

## 6. CLI 사용법 (Command Line Interface)

워크스페이스 로컬 가상환경(`.venv`)의 파이썬 인터프리터를 통해 실행한다.

### 1) AST 슬라이싱 및 바이트 무결성 검증 (`slice`)
파일 단위로 AST 경계 보존 상태와 바이트 무결성(Zero Drift)을 검증한다.
```bash
.venv/bin/python .agents/skills/dumb-code-sniffer/scripts/run.py slice \
  --target <file_path> \
  [--chunk-lines 500]
```

### 2) 심볼 및 위상 인덱싱 점검 (`index`)
프로젝트 소스코드를 스캔하여 추출된 심볼 및 아웃라인 요약을 확인한다.
```bash
.venv/bin/python .agents/skills/dumb-code-sniffer/scripts/run.py index \
  --target <project_path> \
  [--ignore-dirs vendor third_party external]
```

### 3) 드라이 런 파이프라인 검증 (`audit --dry-run`)
LLM 호출 없이 인덱싱, 슬라이싱, 워커 디스패치 파이프라인 전체를 검증한다.
```bash
.venv/bin/python .agents/skills/dumb-code-sniffer/scripts/run.py audit \
  --dry-run \
  --target <project_path> \
  [--ignore-dirs vendor third_party external]
```

### 4) 전수 정적 감사 실행 (`audit`)
원격/로컬 LLM 엔드포인트와 연동하여 실제 감사를 수행하고 미러링된 개별 보고서와 `summary.json`을 생성한다.
```bash
.venv/bin/python .agents/skills/dumb-code-sniffer/scripts/run.py audit \
  --target <project_path> \
  [--chunk-lines 1000] \
  [--ignore-dirs vendor third_party external] \
  [--output-dir .cache/dumb-code-sniffer/<project_name>]
```

### 5) Antigravity 체크리스트 아티팩트 생성 (`checklist`)
캐시된 `summary.json`으로부터 Antigravity 표준 작업 체크리스트(`task.md`)를 디렉터리/모듈별로 자동 생성한다.
```bash
.venv/bin/python .agents/skills/dumb-code-sniffer/scripts/run.py checklist \
  --target <project_path> \
  [--output <output_task_md_path>]
```

---

## 7. 채팅창에서의 사용법 (Chat Usage)

사용자는 복잡한 CLI 명령어나 옵션을 기억할 필요 없이, **채팅창에서 일상적인 자연어로 코드 감사를 요청**할 수 있다.

### 1) 모드 A: 단순 감사 및 리포트 산출 요청 (Audit Only)
코드 수정 없이 결함 분석 및 ADR 표만 확인하고자 할 때 사용한다:
```text
"src/ 모듈의 dumb code를 전수 감사해서 리포트와 ADR만 뽑아줘."
"playground/test_architect_target_proj 에 구조적 안티패턴이나 코드 스멜이 있는지 분석해줘 (코드 수정 없음)."
```
- 에이전트는 `run.py audit`을 즉시 실행하여 `summary.json`과 리포트를 도출하고, ADR 테이블을 요약 보고한다.

### 2) 모드 B: 장기 자율 감사 및 리팩토링 완결 (`/goal` 권장)
감사 후 발견된 결함을 실제로 안전하게 수정하고자 할 때는 **Antigravity의 `/goal` 슬래시 커맨드**를 사용하는 것을 강력히 권장한다. 수십 개 파일의 리팩토링과 테스트에는 1시간 이상 소요될 수 있으므로, `/goal` 모드를 통해 에이전트가 중간에 멈추거나 조기 종결하지 않고 끝까지 루프를 완주하도록 강제한다:
```text
/goal playground/test_architect_target_proj 프로젝트를 dumb-code-sniffer 로 리팩토링해줘
```
- **에이전트의 내부 자율 실행 절차**:
  1. `run.py audit` 실행으로 전수 감사 및 리포트 캐싱
  2. `run.py checklist` 실행으로 Antigravity 작업 체크리스트(`task.md`) 자동 생성
  3. 네이티브 베이스라인 테스트 확인 및 `implementation_plan.md` 사용자 1회 승인 획득
  4. 승인 즉시 `task.md`의 미완료(`- [ ]`) 파일을 1개씩 순차 방문:
     - 자율 판정 (`[APPLIED]`, `[ACCEPTED_DEBT]`, `[FALSE_POSITIVE]`)
     - 코드 수정 및 프로젝트 네이티브 테스트 통과 검증
     - `task.md` 아티팩트 실시간 `[x]` 갱신
     - 모듈 또는 3~5개 파일 단위 주기적 진행률 하트비트 브리핑
  5. `task.md`의 모든 항목이 `[x]`가 될 때 비로소 최종 검증 보고서(`walkthrough.md`)를 제출하고 종료

### 3) 모호한 요청 시 에이전트의 역질문 (Clarification Gate)
만약 대상 경로나 모드가 불명확한 경우(예: 단순히 *"스킬을 적용해줘"* 또는 *"dumb code 좀 봐줘"*), 에이전트는 혼자 수동 파일 조회를 하며 시간을 끌지 않고 즉시 다음과 같이 역질문한다:
```text
"dumb-code-sniffer 작업을 어떤 모드와 대상으로 진행할까요?
1. 모드 A (감사 전용): 지정 경로를 감사하여 summary.json 및 ADR 리포트만 산출
2. 모드 B (감사 및 리팩토링): /goal <경로> dumb-code-sniffer 로 리팩토링 지시 권장 (체크리스트 기반 1파일 원자적 완결)
대상 경로(예: src/ 또는 특정 프로젝트 경로)를 함께 지정해 주시면 즉시 착수하겠습니다."
```

---

## 8. 대규모 프로젝트 실전 적용 경험 및 향후 개선 사항 (Lessons Learned & Future Improvements)

`playground/microduck` 대규모 프로젝트(207개 파일, 2,058개 잠재 결함 지점, Rust 2024 기반 15개 크레이트 및 C/Python 하이브리드)에 약 3시간 동안 스킬을 실전 적용하며 도출된 객관적 경험과 개선 로드맵이다.

### 1) 실전 벤치마크 성과 요약
- **전수 판정 완결**: 207 / 207 파일 전수 판정 완료 (`APPLIED`: 7, `ACCEPTED_DEBT`: 41, `FALSE_POSITIVE`: 159).
- **부채 상한(Debt Cap) 통제**: 최대 허용 41개 중 정확히 41개(19.8%)를 유지하여 에이전트의 자의적 타협 차단.
- **다층 검증 무결성**: 크레이트 단위 테스트 100% 통과 및 시뮬레이터 기반 E2E 블랙박스 테스트(WebRTC 스트리밍, 460,800바이트 비디오 프레임 규격, 50Hz 보행 제어 루프) 전 시나리오 합격.

### 2) 실전에서 도출된 한계점 및 병목 (Bottlenecks)
1. **도메인 컨텍스트 부재로 인한 높은 오탐률 (76.8% False Positive)**:
   - 일반 소프트웨어 공학 기준의 범용 코드 스멜 규칙이 로봇/임베디드 특유의 필수 기법(Zero-Allocation 정적 버퍼 분할, BLE 31바이트 RF 패킹, C 드라이버 레지스터 매크로 등)을 과도하게 결함으로 지목함.
   - 이로 인해 에이전트가 정상 설계를 `FALSE_POSITIVE`로 심사하고 논리를 입증하는 데 전체 작업 시간의 약 60% 이상을 소모함.
2. **장기 실행 태스크(Long-Running Task) 시 피드백 단절**:
   - Rust 전체 워크스페이스 빌드 및 대규모 단위 테스트(수분 소요), E2E 시뮬레이터 구동 등 백그라운드 태스크 수행 중 알림 갭이 발생하면 사용자가 프로세스 블로킹으로 오인함.
3. **대화 압축(Compaction) 시 복원 비용**:
   - 2,000건 이상의 결함 심사 과정에서 컨텍스트 토큰 임계치에 도달하여 대화 기록 압축이 발생함. 외부 단일 진실 공급원(`task.md`)이 없을 경우 작업 큐가 유실될 위험이 상존함.

### 3) 향후 구체적 개선 로드맵 (Roadmap)
1. **도메인 인식 규칙 프로파일 프리셋 도입 (Domain-Aware Rule Filtering)**:
   - 스킬 실행 시 대상 프로젝트의 도메인(`embedded`, `robotics`, `web`, `kernel`)을 지정하거나 자동 감지하는 프리셋 메커니즘을 구축한다.
   - 예: `embedded`/`robotics` 프로파일 활성화 시, Zero-Allocation 슬라이스 조작, 고정 크기 패킷 패킹, C FFI 바인딩 파일은 1차 필터링 단계에서 오탐 후보에서 자동 제외하여 인지 오버헤드를 대폭 경감한다.
2. **모듈/크레이트 단위 분할 정복(Divide-and-Conquer) 구조화**:
   - 수백 개 파일이 망라된 대규모 프로젝트의 경우, 단일 거대 `task.md` 대신 모듈/크레이트 단위의 서브 체크리스트로 파티셔닝하여 작업하고 최종 결과를 취합하는 파이프라인을 지원한다.
3. **상태 알림 하트비트(Heartbeat) 프로토콜 표준화**:
   - 백그라운드 장기 명령(컴파일, 회귀 테스트, 시뮬레이션 기동) 실행 시, 턴이 종료되거나 지연되지 않도록 사전 안내 및 실시간 PID/작업 상태 환류를 스킬 필수 행동 규칙으로 내재화한다.

