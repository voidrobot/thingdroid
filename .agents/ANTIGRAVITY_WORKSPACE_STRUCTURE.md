# Antigravity 표준 워크스페이스 디렉토리 구조 보고서

본 문서는 Google Antigravity(AGY) 환경에서 프로젝트 커스터마이징 및 에이전트 워크플로우를 최적화하기 위한 **표준 디렉토리 구조(`.agents/`)와 설정 규격**을 정리한 가이드입니다.

---

## 1. 커스터마이징 루트 및 탐색 경로

Antigravity는 프로젝트 작업 시 현재 작업 디렉토리(CWD)에서 상위로 저장소 루트(`.git` 또는 프로젝트 최상위)까지 거슬러 올라가며 다음 위치의 설정을 자동으로 탐색하여 적용합니다.

* **워크스페이스 커스터마이징 루트**: `<project-root>/.agents/` *(대체 허용: `.agent/`, `_agents/`, `_agent/`)*
* **디렉토리/프로젝트 규칙 파일**: 프로젝트 루트나 각 하위 디렉토리의 `GEMINI.md` 또는 `AGENTS.md`
* **사용자 전역(Global) 설정**: `~/.gemini/config/` (현재 머신의 모든 프로젝트에 공통 적용)

---

## 2. `.agents/` 표준 디렉토리 트리

```text
<project-root>/
├── .agents/                      # Antigravity 워크스페이스 설정 루트
│   ├── rules/                    # [규칙] 모듈화된 프로젝트 규칙 모음
│   │   ├── coding-style.md
│   │   └── python-rules.md
│   ├── skills/                   # [스킬] 온디맨드 런북 및 도구 워크플로우
│   │   └── <skill-name>/
│   │       ├── SKILL.md          # (필수) 메인 가이드 (YAML Frontmatter 포함)
│   │       ├── scripts/          # (선택) 자동화/도우미 실행 스크립트
│   │       ├── examples/         # (선택) 참조 예제 코드
│   │       ├── resources/        # (선택) 템플릿, 데이터 에셋
│   │       └── references/       # (선택) 상세 매뉴얼 (토큰 절약용 점진적 로딩)
│   ├── plugins/                  # [플러그인] 스킬/규칙/MCP/훅 통합 번들
│   │   └── <plugin-name>/
│   │       ├── plugin.json       # (필수) 매니페스트 파일
│   │       ├── mcp_config.json   # (선택) 플러그인 전용 MCP 설정
│   │       ├── hooks.json        # (선택) 플러그인 라이프사이클 훅
│   │       ├── rules/            # (선택) 플러그인 규칙
│   │       └── skills/           # (선택) 플러그인 스킬
│   ├── hooks.json                # [훅] 에이전트 실행 주기별 쉘 커맨드/스크립트 트리거
│   ├── mcp_config.json           # [MCP] Model Context Protocol 외부 도구/서버 연동
│   ├── skills.json               # [선택] 외부/공유 스킬 경로 등록 및 상속 설정
│   └── plugins.json              # [선택] 외부/공유 플러그인 경로 등록 및 상속 설정
├── AGENTS.md (또는 GEMINI.md)    # [선택] 프로젝트 최상위 전역 규칙
└── src/
```

---

## 3. 핵심 구성 요소별 세부 사양

### ① Rules (`.agents/rules/*.md` 및 `AGENTS.md` / `GEMINI.md`)
* **역할**: 에이전트가 코드를 작성하거나 명령을 수행할 때 준수해야 하는 코딩 컨벤션, 라이브러리 사용 제한, 아키텍처 원칙 등을 강제합니다.
* **형식**: 일반 마크다운(Markdown) 문서.
* **규칙 배치 방식 비교**:
  * **`<project-root>/AGENTS.md` (루트 독립형)**: 프로젝트 전체에 적용되는 단일 규칙을 직관적으로 작성할 때 사용합니다.
  * **`<project-root>/.agents/rules/*.md` (모듈형)**: 코딩 컨벤션, 가상환경 규칙, 보안 가이드 등 주제별로 규칙을 분리하여 체계적으로 관리할 때 사용합니다.
  * **`<sub-dir>/AGENTS.md` (디렉토리 스코프형)**: 특정 하위 폴더(예: `src/backend/`, `tests/`) 및 그 하위에만 국한하여 적용할 규칙이 있을 때 사용합니다.
* **중복 제거(Deduplication)**: 여러 경로에서 동일한 규칙이 탐색되더라도 에이전트는 자동으로 중복을 제거하여 한 번만 주입합니다.

### ② Skills (`.agents/skills/<skill-name>/`)
* **역할**: 복잡한 빌드/배포 절차, 특정 테스트 프레임워크 사용법, 도메인 특화 워크플로우 등을 가르치는 온디맨드(On-demand) 런북입니다.
* **Progressive Disclosure (점진적 로딩)**: 에이전트는 처음에는 `name`과 `description` 메타데이터만 컨텍스트에 담고 있다가, 해당 작업이 필요할 때만 `SKILL.md` 전문을 불러와 토큰 소비를 최소화합니다.
* **`SKILL.md` 기본 구조**:
  ```markdown
  ---
  name: test-runner
  description: >-
    Use this skill when running unit tests and analyzing test coverage for the project.
  ---

  # Test Runner Guide
  1. 가상환경 활성화: `source .venv/bin/activate`
  2. 테스트 실행: `pytest tests/`
  ```

### ③ Lifecycle Hooks (`.agents/hooks.json`)
* **역할**: 에이전트의 작업 루프 도중 특정 이벤트 발생 시 자동으로 쉘 스크립트나 명령어를 실행(예: 저장 전 포맷팅, 린트 검사, 금지 명령어 차단)합니다.
* **지원 이벤트**:
  * `PreToolUse`: 도구 실행 전 (예: 위험한 명령어 차단)
  * `PostToolUse`: 도구 실행 직후 (예: 파일 수정 후 자동 lint fix 실행)
  * `PreInvocation` / `PostInvocation`: 모델 호출 전/후
  * `Stop`: 에이전트 루프가 종료될 때
* **설정 예시**:
  ```json
  {
    "auto-linter": {
      "PostToolUse": [
        {
          "matcher": "replace_file_content",
          "hooks": [
            {
              "type": "command",
              "command": "./scripts/lint-fix.sh",
              "timeout": 15
            }
          ]
        }
      ]
    }
  }
  ```

### ④ MCP Servers (`.agents/mcp_config.json`)
* **역할**: Model Context Protocol을 통해 외부 데이터베이스, 로컬 유틸리티 프로세스, 웹 API 등을 에이전트의 도구로 연결합니다.
* **통신 프로토콜**: `Stdio`(로컬 CLI 프로세스) 및 `SSE`(원격 HTTP 엔드포인트) 지원.
* **설정 예시**:
  ```json
  {
    "mcpServers": {
      "database-tool": {
        "command": "python",
        "args": ["-m", "mcp_server_db"],
        "env": { "READONLY": "true" }
      }
    }
  }
  ```

### ⑤ JSON Configuration (`skills.json`, `plugins.json`)
* 사내 공용 라이브러리나 외부 경로에 위치한 스킬/플러그인을 등록하거나, 상속(`inherits`), 정규식 기반 포함(`include_only`)/제외(`exclude`)를 설정할 때 사용합니다.

---

## 4. 로딩 우선순위 (Precedence)

충돌이 발생할 경우 다음 우선순위에 따라 설정을 덮어씁니다 (위쪽이 우선순위 높음):

1. **워크스페이스 프로젝트 설정 (`.agents/`)** - 최우선
2. **명시적 선언 설정 (`skills.json`, `plugins.json`)**
3. **글로벌 기본 설정 (`~/.gemini/config/`)**
4. **빌트인 시스템 설정**
