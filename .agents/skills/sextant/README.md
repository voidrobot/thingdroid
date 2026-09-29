# Sextant (육분의)

> **"망망대해에서 표류하지 않기 위해 불변의 별을 관측하듯, 대화 세션의 편향에서 벗어나 코드베이스의 불변 팩트(Ground Truth)에 즉각적으로 앵커링하는 차세대 코드 인텔리전스 엔진"**

---

## 1. 설계 철학 (Philosophy)

1. **불변의 팩트에 앵커링하는 비용의 최소화 (Zero-Cost Grounding)**:
   - LLM은 대화 세션이 길어질수록 사용자의 가설과 직전 턴의 어휘에 종속되어 인지적 표류(Cognitive Drift)를 겪는다.
   - Sextant는 단 한 번의 질의로 실제 물리 코드의 1-based 라인 번호와 원본 스니펫을 $100\%$ 사실 그대로 회수하여 환각과 편향을 즉시 차단한다.

2. **사전 가정 일체 배제 (Zero-Assumption Discovery)**:
   - 프로젝트 경로 외에 어떠한 사전 정보도 단정하지 않는다.
   - 특정 설정 파일(`Cargo.toml`, `Makefile` 등)의 존재 여부로 언어나 빌드 시스템을 예단하는 취약한 룰베이스를 전면 배제한다.
   - 실제 파일 바이트/컨텐츠 관측과 NOOA(`labs-OO-Agents`)의 귀납적 프로파일링을 통해 프로젝트의 성격을 객관적으로 도출한다.

3. **LlamaIndex 네이티브 증분 파이프라인 (Incremental Sync)**:
   - $O(N)$ 전체 재인덱싱을 지양하고, `index.refresh_ref_docs()`와 `SimpleDocumentStore`를 통해 변경된 파일만 $O(M)$으로 선별 갱신한다.
   - `skeleton.md`의 해당 파일 섹션만 메모리에서 부분 치환(Partial Patch)하여 수초 내에 조감도를 최신화한다.

4. **JIT 물리 라인 검증 (Just-In-Time Verification)**:
   - 검색 시점 `ripgrep` 실시간 팩트 체크(0.003초)를 결합하여, 코드 편집이나 주석 추가로 라인이 이동(Shift)하더라도 오차 없는 최신 물리 라인 번호를 반환한다.

---

## 2. CLI 사용법

### 최초 처리 또는 증분 동기화 (Sync)
```bash
.venv/bin/python .agents/skills/sextant/scripts/run.py sync \
  --project-path repos/non_official/microduck_description \
  [--ignore-dirs build install meshes] \
  [--force]
```

### 자연어 및 심볼 질의 (Query)
```bash
.venv/bin/python .agents/skills/sextant/scripts/run.py query \
  --project-path repos/non_official/microduck_description \
  --query "collision mesh joint settings"
```

### 캐시 상태 점검 (Status)
```bash
.venv/bin/python .agents/skills/sextant/scripts/run.py status \
  --project-path repos/non_official/microduck_description
```

### 엔진 환경 및 진단 (Doctor)
```bash
.venv/bin/python .agents/skills/sextant/scripts/run.py doctor
```

---

## 3. 채팅창(Agent) 사용법

Sextant 스킬이 활성화된 환경에서는 터미널 명령어를 직접 입력하지 않고도, **채팅창에서 일상적인 자연어로 코드 탐색 및 인덱싱을 요청**할 수 있습니다. 에이전트가 백그라운드에서 Sextant 스크립트를 자율 실행하여 검증된 결과를 제공합니다.

### 1) 코드 위치 및 불변 팩트 질의 (Query & Grounding)
특정 기능의 물리적 위치나 구현 방식을 질문하면, 에이전트가 Sextant JIT 검증을 거쳐 1-based 라인 번호와 클릭 가능한 링크(`file:///...#Lxx-Lyy`)를 제공합니다.
- **프롬프트 예시**:
  - `"repos/official/microduck 에서 다이나믹셀 패킷 타임아웃 처리하는 위치 찾아줘"`
  - `"repos/non_official/microduck_description 프로젝트의 조인트 및 충돌 메시 설정 위치 확인해줘"`

### 2) 저장소 신규 등록 및 증분 동기화 요청 (Sync)
새로운 서브프로젝트를 분석하거나 코드가 대량 수정되었을 때 에이전트에게 인덱싱 최신화를 요청합니다.
- **프롬프트 예시**:
  - `"repos/official/microduck 프로젝트 Sextant로 동기화해줘"`
  - `"방금 코드 수정한 repos/non_official/microduck_description 캐시 최신화해줘"`

### 3) 엔진 무결성 및 캐시 상태 진단 (Doctor & Status)
LlamaIndex, Tree-sitter, Ripgrep 등 핵심 런타임 환경과 서브프로젝트별 캐시 상태 점검을 요청합니다.
- **프롬프트 예시**:
  - `"Sextant 엔진 환경과 의존성 진단(doctor) 실행해줘"`
  - `"repos/official/microduck 의 Sextant 인덱스 상태 점검해줘"`


---

## 4. To Do 

- inter-project 쿼리 기능 추가해야 함 


