# code-scout

다언어(Rust, C++, Python, URDF 등) 로보틱스 코드베이스를 분석하여 단일 임베디드 DuckDB에 인덱싱하고, 기술 질의에 대해 원본 소스코드의 파일 경로 및 1-based 라인 번호 범위 링크를 제공하는 정찰 엔진이다.

2026.09.24. 이 스킬을 정적 분석 스킬이다. 코드가 수시로 업데이트 되는 경우 사용불가능. 따라서 sextant 로 대체한다. 더 이상 사용하지 않는다.

---

## 1. 개요 및 개발 배경

- **다언어·다중 저장소 분석의 한계**:
  `microduck` 생태계는 공식 코어(`repos/official`)와 커뮤니티 패키지(`repos/non_official`)로 분산되어 있다. Rust, Python, C++, URDF/Xacro 등 서로 다른 언어와 포맷이 혼재한다. 따라서 단일 기성 도구로는 전체 시스템 구조를 파악하기 어렵다.
- **코딩 에이전트의 환각 및 토큰 낭비 방지**:
  방대한 소스코드를 에이전트 컨텍스트에 직접 주입하면 토큰 낭비와 환각(Hallucination)이 발생한다. 따라서 검증된 소스코드의 정확한 파일 및 라인 좌표(Anchor)만 핀포인트로 식별하여 전달해야 한다.
- **생태계 통합 검색의 필요성**:
  단일 패키지 내부 분석뿐만 아니라 패키지 간 인터페이스 관계도 파악해야 한다. 로봇 기구학 모델(URDF)과 제어 노드(ROS 2 Python) 간의 연결 고리를 단일 질의로 추적할 수 있는 통합 검색 체계가 요구된다.

---

## 2. 설계 철학

- **입력에 대한 무가정성 (Zero-Assumption & Universal)**:
  - 분석 시작 시점에 대상 프로젝트의 언어, 프레임워크, 디렉토리 구조를 하드코딩하지 않는다.
  - 발견되는 파일 확장자, 매니페스트 종류, AST 심볼에 따라 다형적(Polymorphic)으로 분석 파이프라인을 동적 바인딩한다.
- **맥락 보존 및 구조적 전처리 (No Blind Truncation)**:
  - 입력 텍스트를 단순 글자 수나 행 수(`[:800]`)로 무작정 잘라내는 행위를 금지한다.
  - 매니페스트는 파서 기반 구조적 필드 추출, 코드는 Tree-sitter AST 시그니처 슬라이싱, 문서는 섹션별 구조화를 통해 핵심 맥락 손실을 차단한다.
- **선언적 스펙 격리 (Declarative Spec Isolation)**:
  - 문법 구조가 깨지기 쉬운 기구학 및 설정 파일(URDF, Xacro, YAML, CMake)은 벡터 청킹 대상에서 제외한다.
  - 해당 파일들은 `skeleton.md`의 선언적 스펙 카탈로그에 등록하고, 에이전트가 `view_file`로 직접 원본을 읽도록 유도한다.
- **결정론적 뼈대와 마이크로 에이전트의 분업 (Two-Tier Division)**:
  - 파일 순회, 캐시 검사, AST 분석, 의존성 그래프(PageRank), 라인 링크 매핑 등 모든 물리적 팩트는 100% 결정론적 코드가 전담한다.
  - NOOA 마이크로 에이전트는 코드 스니펫의 1줄 의미 요약과 최종 아키텍처 개요 문서 합성에만 집중한다.

---

## 3. 주요 기능 및 설계 사양

- **하이브리드 검색 엔진 (Dense Vector + Sparse BM25 RRF)**:
  - `qwen3-embedding-8b` 기반 의미론적 맥락 검색과 BM25 키워드 역색인을 결합한다.
  - LlamaIndex `QueryFusionRetriever`의 Reciprocal Rank Fusion(`mode="reciprocal_rerank"`)을 적용한다.
  - `MockLLM`을 바인딩하여 0의 추가 LLM 비용(0 latency, 0 token)으로 순수 수학적 순위 융합을 수행한다.
- **AST 스코프 브레드크럼 (Scope Breadcrumbs)**:
  - LlamaIndex 공식 `CodeSplitter`로 소스코드를 재귀 분할한다.
  - 각 청크마다 상위 Tree-sitter AST 노드를 추적하여 `scope: "class <ClassName> > def <FuncName>"` 메타데이터를 주입한다.
  - `MetadataMode.EMBED` 모드로 임베딩 텍스트에 스코프를 포함하여, 클래스명 질의 시 하위 메서드 청크가 누락되지 않도록 보장한다.
- **단일 패스 저장소 정찰 및 블랙리스트 가지치기 (`--ignore-dirs`)**:
  - 기본 제외 디렉토리(`.git`, `build`, `target`, `.venv` 등)와 사용자 지정 제외 디렉토리(`meshes`, `assets`, `data`)를 단일 `os.walk` 순회에서 즉시 가지치기한다.
  - 한 번의 디렉토리 순회로 순수 소스코드와 선언적 스펙 파일을 동시에 분류한다.
- **불변 물리 마크다운 링크 제공**:
  - 에디터 및 `view_file` 도구와 1:1 대응되는 1-based 라인 번호 범위(`[파일:L시작-L끝](file:///...)`)를 파이썬 코드가 직접 조립하여 출력한다.
- **인터페이스 스켈레톤 생성 (`.cache/<project_name>/skeleton.md`)**:
  - 함수 본문을 축약(`...`)하고 클래스, 메서드 시그니처, 타입 어노테이션, URDF 기구학 토폴로지만 추출하여 캐시에 영속화한다.
- **임베디드 DuckDB 단일 파일 및 BM25 영속화**:
  - 전 워크스페이스의 벡터와 노드를 단일 파일(`.cache/vector_store/vectors.duckdb`) 및 희소 역색인 디렉토리(`.cache/vector_store/bm25/`)에 누적 저장한다.

---

## 4. 디렉토리 및 캐시 구조

### 1) 디렉토리 구조
```
.agents/skills/code-scout/
├── SKILL.md                          # Antigravity 에이전트용 실행 지침서 (ASD-STE100 영문)
├── README.md                         # 본 개발자 문서
├── config.json                       # 로컬 LLM 엔드포인트 및 하이브리드 검색 파라미터 설정
└── scripts/
    ├── run.py                        # CLI 실행 엔트리포인트
    └── core/
        ├── pipeline.py               # 무가정 정적 정찰 및 AST 구문 청킹 엔진
        ├── skeleton.py               # Tree-sitter AST 인터페이스 슬라이서 및 기구학 추출기
        ├── dependencies.py           # 심볼 정의/참조 추출 및 PageRank 허브 랭킹 엔진
        ├── storage.py                # DuckDB 벡터 스토어, BM25 동기화 및 RRF 하이브리드 검색
        ├── analyzer.py               # NOOA 마이크로 에이전트 (ArchitectureSummarizer, SnippetExplainer)
        └── config.py                 # 환경설정 로더 및 NOOA LLM 클라이언트 팩토리
```

### 2) 캐시 구조 (`.cache/`)
```
.cache/
├── vector_store/
│   ├── vectors.duckdb                # 전 생태계 통합 바이너리 벡터 스토어 (단일 파일)
│   └── bm25/                         # 전 생태계 통합 BM25 키워드 희소 역색인 (bm25s 바이너리)
└── <project_name>/
    ├── metadata.json                 # Git 해시, 상대 경로, 노드 통계, 아키텍처 메타데이터
    ├── summary.md                    # 검증된 시스템 개요, 엔트리포인트, 컴포넌트 의존성 요약
    └── skeleton.md                   # 선언적 스펙 카탈로그, 호출 맵 및 AST 인터페이스 시그니처 골격
```

---

## 5. 워크플로우 체계

`code-scout`의 동작 흐름은 **저장소 인제스트 파이프라인(Workflow A)**과 **사용자 질의 해결 파이프라인(Workflow B)**으로 명확히 구분된다.

```
[작업 모드]
   │
   ├─► Workflow A (저장소 인제스트) : 신규 프로젝트 등록 또는 소스 갱신 시 1회 실행
   │     Step A1. 저장소 정찰 (비-코드 디렉토리, 매니페스트, 문서 식별)
   │     Step A2. 임시 개요 작성 (.cache/<project>/overview.md)
   │     Step A3. 인제스트 실행 (단일 패스 AST 청킹, DuckDB 적재, 캐시 생성, 임시 개요 자동 삭제)
   │
   └─► Workflow B (기술 질의 및 분석) : 일상적인 코드 질문 및 분석 요청 처리 (기본 경로)
         Step B1. 캐시 숙지 (.cache/<project>/summary.md 및 skeleton.md 정독, 수동 방황 금지)
         Step B2. 쿼리를 통한 분석 앵커 특정
                  ├─ 대상 프로젝트 특정됨 ──► local-query 실행 (국소 진입점 확보)
                  └─ 대상 프로젝트 모호함 ──► global-query 실행 (프로젝트 경계 한정)
         Step B3. 원본 직접 검증 및 답변 합성 (상위 복수 후보 대조 후 view_file 실행)
```

---

### Workflow A: 저장소 인제스트 파이프라인 (`run.py ingest`)

새로운 저장소를 등록하거나 소스코드가 변경되었을 때 1회 실행한다.

- **1단계: 캐시 신선도 검사** (`storage.py:is_cache_stale`):
  - 무거운 디스크 순회 이전에 Git HEAD 커밋 해시를 비교한다.
  - 소스 변경이 없고 `--force` 플래그가 없으면 즉시 종료(Early Return)하여 불필요한 연산을 차단한다.
- **2단계: 메인 에이전트 정찰 지식 수신 및 단일 패스 분류** (`pipeline.py:reconnaissance_project`):
  - 메인 에이전트가 지정한 제외 디렉토리(`--ignore-dirs`), 매니페스트(`--manifests`), 문서(`--docs`)를 바인딩한다.
  - 단일 `os.walk` 순회로 소스코드와 선언적 스펙(URDF, YAML, CMake)을 동시에 분류한다.
- **3단계: Tree-sitter AST 소스 청킹 및 스코프 브레드크럼 주입** (`pipeline.py:build_project_nodes`):
  - 공식 LlamaIndex `CodeSplitter`로 실행 소스코드를 분할한다.
  - 각 청크에 `scope: "class > def"` 브레드크럼과 1-based 라인 번호를 메타데이터로 부여한다.
- **4단계: 전역 DuckDB 벡터 적재 및 BM25 역색인 동기화** (`storage.py:insert_nodes_to_global_index`):
  - `qwen3-embedding-8b` 모델로 임베딩 벡터를 생성하여 `vectors.duckdb`에 적재하고 BM25 역색인을 갱신한다.
- **5단계: AST 인터페이스 골격 조립** (`skeleton.py`, `dependencies.py`):
  - 소스코드 본문을 축약하여 클래스/함수 시그니처를 슬라이싱하고 PageRank 허브 점수를 계산하여 `skeleton.md`를 생성한다.
- **6단계: 아키텍처 서머리 합성 및 임시 개요 정리** (`analyzer.py:ArchitectureSummarizer`):
  - 메인 에이전트의 `--overview-file`을 Section 1과 2에 반영하고, NOOA 분석기가 Call Graph 의존성을 합성하여 `summary.md`를 완성한다.
  - 작업이 성공하면 임시 `overview.md` 파일은 자동으로 삭제된다.

---

### Workflow B: 기술 질의 및 분석 파이프라인 (`local-query` / `global-query`)

사용자의 질문을 해결할 때 사용하는 기본 실행 경로이다. 에이전트가 소스코드를 직접 방황하지 않도록 통제한다.

- **Step B1: 캐시를 통한 지형 숙지**:
  - `.cache/<project_name>/summary.md`와 `skeleton.md`를 먼저 읽어 전체 아키텍처와 인터페이스를 파악한다.
  - 맹목적인 `list_dir`나 `grep`으로 코드를 직접 찾아다니는 행위를 엄격히 금지한다.
- **Step B2: 쿼리를 통한 분석 시작 지점(Anchor) 특정**:
  - **`local-query`**: 대상 프로젝트가 명확한 경우 사용한다. 프로젝트 내부의 국소 진입점 좌표를 타깃팅하여 잡음을 배제한다.
  - **`global-query`**: 어느 프로젝트를 봐야 하는지 모호한 경우 사용한다. 전체 생태계를 횡단하여 관련 프로젝트와 계약 범위를 좁힌다.
  - **쿼리 작성 규칙**:
    - **개념/기능 탐색 (Conceptual Inquiry)**: 심볼명을 모를 때는 자연어 기술 개념으로 질의하여 Qwen 임베딩의 의미론적 매칭 역량을 활용한다. (예: `"how friction scaling modifies actuator torque"`)
    - **심볼 타깃 탐색 (Symbol-Targeted Inquiry)**: 캐시에서 심볼명을 확인한 경우 컨테이너명(클래스/구조체)과 동작을 결합하여 BM25 매칭으로 정밀 타격한다. (예: `"FrictionDRBamActuator torque compute"`)
- **Step B3: 원본 소스 직접 검증 및 답변 합성**:
  - **상위 복수 후보 종합 확인**: 1순위(Rank 1) 결과에만 의존하지 않는다. 선언부, 연산부, 호출부가 나뉘어 있을 수 있으므로 점수가 높은 상위 2~3개 후보를 반드시 함께 대조한다.
  - **직접 열람**: 도출된 1-based 라인 번호를 바탕으로 `view_file`을 실행하여 실제 코드를 확인한다.
  - **사실 기반 합성**: 검증된 소스코드 팩트에 기반하여 최종 답변을 생성한다.

---

### 캐시 정합성 관리 (`run.py clean`)

프로젝트 삭제, 이동, 이름 변경 시 색인 무결성을 유지하기 위한 관리 기능이다.
- **고아 프로젝트 자동 감별 (`clean`)**: `metadata.json`의 원본 경로가 삭제된 고아 캐시만 선별하여 안전하게 삭제한다.
- **특정 프로젝트 선별 삭제 (`clean --project <name>`)**: 지정 프로젝트의 캐시와 DuckDB 노드를 삭제하고 BM25 색인을 즉시 재동기화한다.
- **전역 캐시 초기화 (`clean --all`)**: `.cache/` 디렉토리 전체를 완전 삭제하고 초기 상태로 리셋한다.

## 6. Antigravity IDE 채팅창 대화형 사용법

`code-scout`는 Antigravity 에이전트 스킬 규격을 준수한다. 터미널 명령어를 직접 입력하지 않고도 IDE 채팅창에서 에이전트에게 자연어로 요청하여 작업을 수행할 수 있다.

### 1) 호출 방식
1. **자연어 기반 자동 활성화**:
   - 에이전트가 사용자의 질의 의도(코드 정찰, 인제스트, 위치 탐색, 인터페이스 추적 등)를 파악하여 자동으로 `code-scout` 스킬을 실행한다.
2. **명시적 스킬 멘션**:
   - 채팅창에서 `@code-scout` 또는 `"code-scout 스킬을 사용해서..."` 형태로 명시하여 호출한다.

### 2) 주요 시나리오별 대화 예시

- **시나리오 A. 저장소 정찰 및 인제스트 (Ingestion & Skeleton)**:
  - *"repos/official/microduck_rl 프로젝트를 code-scout으로 정찰하고 인제스트해줘."*
  - *"microduck_description 패키지를 인제스트하고 인터페이스 스켈레톤(skeleton.md)을 보여줘."*
  - *"`--force` 플래그를 적용해서 microduck_rl 캐시를 강제로 다시 생성해줘."*
  > **에이전트 동작**: 백그라운드에서 `run.py ingest`를 실행한 후, 생성된 `.cache/<project>/summary.md`와 `skeleton.md`의 핵심 요약을 보고한다.

- **시나리오 B. 단일 프로젝트 국소 코드 위치 탐색 (Local Query)**:
  - *"microduck_rl에서 액추에이터 마찰 토크 계산 로직이 구현된 위치와 라인 번호를 찾아줘."*
  - *"microduck_description에서 목(neck) 및 머리(head) 조인트 리밋이 선언된 URDF 라인을 알려줘."*
  > **에이전트 동작**: 해당 프로젝트로 범위를 한정하여 `local-query`를 실행하고, 클릭 가능한 1-based 라인 링크가 포함된 `Target Reference Guide`를 반환한다.

- **시나리오 C. 크로스 프로젝트 생태계 횡단 탐색 (Global Query)**:
  - *"전체 코드베이스에서 ROS 2 JointState 토픽을 주고받는 퍼블리셔와 서브스크라이버 인터페이스를 찾아줘."*
  - *"URDF 기구학 모델과 시뮬레이션 제어 노드가 서로 어떻게 연동되는지 연결 고리를 찾아줘."*
  > **에이전트 동작**: 전역 DuckDB 벡터 공간을 대상으로 `global-query`를 실행하여 패키지 간 크로스 참조 가이드를 제공한다.

---

## 7. CLI 직접 사용법

모든 명령은 워크스페이스 루트의 로컬 가상환경(`.venv`) 파이썬 인터프리터로 실행한다.

### 1) 프로젝트 인제스트 (`ingest`)
```bash
.venv/bin/python .agents/skills/code-scout/scripts/run.py ingest \
  --project-path <디렉토리_경로> \
  [--ignore-dirs <dir1> <dir2> ...] \
  [--manifests <manifest1> ...] \
  [--docs <doc1> ...] \
  [--overview-file <경로>] \
  [--force]
```

### 2) 단일 프로젝트 국소 질의 (`local-query`)
```bash
.venv/bin/python .agents/skills/code-scout/scripts/run.py local-query \
  --project <프로젝트_경로_또는_이름> \
  --query "<기술_질의>" \
  [--top-k 5]
```
*캐시가 없거나 노후화된 경우 자동으로 사전 인제스트(Lazy Ingest)를 선행한다.*

### 3) 전 생태계 횡단 질의 (`global-query`)
```bash
.venv/bin/python .agents/skills/code-scout/scripts/run.py global-query \
  --query "<크로스_프로젝트_질의>" \
  [--top-k 7]
```

### 4) 캐시 정리 (`clean`)
```bash
# 고아 캐시 자동 정리
.venv/bin/python .agents/skills/code-scout/scripts/run.py clean

# 특정 프로젝트 캐시 및 색인 노드 삭제
.venv/bin/python .agents/skills/code-scout/scripts/run.py clean --project <프로젝트_이름>

# 전역 캐시 완전 초기화
.venv/bin/python .agents/skills/code-scout/scripts/run.py clean --all
```

---

## 8. 단위 테스트 및 검증 절차

로컬 가상환경(`.venv`)의 파이썬 인터프리터를 사용하여 동작 무결성을 검증한다.

### 1) AST 구문 슬라이서 단위 검증
```bash
.venv/bin/python -c "
import sys; sys.path.insert(0, '.agents/skills/code-scout/scripts')
from pathlib import Path
from core.skeleton import slice_source_file

py_path = Path('repos/official/microduck_rl/src/mjlab_microduck/actuator/friction_dr_bam.py')
print('[*] Python AST Slicing Result:')
print(slice_source_file(py_path)[:300])
"
```
- **성공 기준**: 클래스 및 메서드 시그니처와 타입 어노테이션이 보존되고, 내부 구현 로직만 `...`로 축약되어 출력된다.

### 2) 인제스트 파이프라인 검증
```bash
# 메시 폴더를 제외한 기구학 패키지 인제스트
.venv/bin/python .agents/skills/code-scout/scripts/run.py ingest \
  --project-path repos/non_official/microduck_description \
  --ignore-dirs meshes \
  --force

# 강화학습 복합 패키지 인제스트
.venv/bin/python .agents/skills/code-scout/scripts/run.py ingest \
  --project-path repos/official/microduck_rl \
  --force
```
- **성공 기준**: 단일 패스 순회로 소스 파일과 선언적 스펙이 정상 분류되고, DuckDB 노드 적재 및 `summary.md`, `skeleton.md`가 생성된다.

### 3) 핀포인트 쿼리 파이프라인 검증
```bash
# 단일 프로젝트 국소 쿼리 검증
.venv/bin/python .agents/skills/code-scout/scripts/run.py local-query \
  --project microduck_rl \
  --query "FrictionDRBamActuator torque compute" \
  --top-k 3
```
- **성공 기준**:
  - Rank 1~2에 `FrictionDRBamActuator` 관련 파일 및 1-based 라인 번호(`src/mjlab_microduck/actuator/friction_dr_bam.py:L28-L61`)가 정확히 도출된다.
  - 상위 후보군에 선언부와 연산 구현부가 함께 식별되어 검증 가능하다.
