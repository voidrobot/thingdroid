# Test Architect: Rust AST 전처리 엔진

`test-architect`는 Rust 코드베이스에서 **테스트 코드와 프로덕션 코드를 결정론적으로 완전 분리하고, 함수 단위의 원자적 슬라이스를 추출하여 난이도별(Tier A vs Tier B)로 분류**하는 정적 전처리 도구이다.

정규식이나 줄 단위 추측성 룰 베이스를 일절 배제하고, 오직 **Tree-sitter AST 구문 분석 및 선언적 쿼리(`ts.Query`)**를 통해 1바이트의 오차도 없이 안전하게 작동한다.

---

## 1. 핵심 기능 및 특징

1. **다변량 모듈 완벽 대응 외과적 분리 (Polyglot Module Decoupling)**:
   - 프로덕션 소스 내 `#[cfg(test)] mod <name> { ... }` 모듈뿐만 아니라, **모듈 밖 독립 `#[test]` / `#[ignore]` 함수** 및 **주석 처리된 테스트 블록(`// #[test] ...`)**까지 Tree-sitter 바이트 범위(`byte_range`)로 정확히 도려내어 적법한 전용 테스트 파일로 분리한다.
   - **원본 속성 체인 무손실 보존**: `#[cfg(all(test, feature = "mock"))]`, `#[allow(...)]`, 문서화 주석 등을 버리지 않고 외부 모듈 선언문에 온전히 보존하여 기능 플래그 훼손을 방지한다.
   - **서드파티 테스트 러너 완벽 감지**: 표준 `#[test]` 외에도 `#[tokio::test]`, `#[rstest]`, `#[test_case]`, `#[quickcheck]`를 식별하여 누락 없이 분리한다.
   - **인라인 부모 모듈 내 중첩 테스트 안전 분리**: 인라인 모듈(`mod outer { mod tests {} }`) 내부 분리 시 `#[path = "..."]`를 자동 주입하여 Rust 컴파일러 에러 `E0583`을 원천 차단한다.
   - **기존 테스트 파일 충돌 감지**: 분리 대상 경로에 이미 파일이 존재할 경우 `ambiguities` 필드에 충돌 경고를 기록하여 덮어쓰기 위험을 가시화한다.
   - `mod.rs` 디렉토리 모듈(`src/foo/mod.rs` -> `src/foo/tests.rs`), 커스텀 모듈명(`mod test_helpers` -> `test_helpers.rs`), 복수 테스트 모듈(1:1 독립 파일 분리)을 완벽 지원하여 심볼 충돌 및 컴파일러 탐색 에러(`E0583`, `E0428`)를 원천 차단한다.
   - 원본 파일에는 정제된 외부 모듈 선언문만 남아 비즈니스 로직과 일반 주석, 포맷팅을 100% 무손실 보존한다.
2. **자가 치유형 하이브리드 워크플로우 (Hybrid Self-Healing Protocol)**:
   - 1단계 AST 전처리 후 즉시 `cargo check --workspace --tests` 컴파일러 게이트를 통과시킨다.
   - 특이한 매크로나 복합 모듈 트리에 의해 컴파일 에러 발생 시, 에이전트가 컴파일러 진단 에러(`E0583` 등)를 기반으로 해당 파일의 선언과 경로를 국소 외과 수선하여 100% 컴파일 통과 상태로 수렴시킨다.
3. **기존 테스트 커버리지 역인덱싱 (Coverage Deduplication)**:
   - 테스트 모듈 내부의 일반 함수 호출(`call_expression`)과 매크로 내부 호출(`assert_eq!(foo, bar)`)을 AST 수준에서 쿼리하여 이미 테스트가 존재하는 함수를 식별하고 신규 테스트 대상에서 제외한다.
4. **프로덕션 함수 후보 추출 및 컨텍스트 슬라이싱 (Production Candidate Extraction)**:
   - 인위적인 난이도 분할 없이, 테스트 코드가 분리된 프로덕션 코드에서 아직 테스트되지 않은 모든 함수(`FunctionSlice`)를 단일하게 추출한다.
   - 각 함수별로 상단 `use` 선언문(모듈 임포트 컨텍스트)과 함수 본문을 패키징하여 LLM이 완결된 단위 테스트를 합성할 수 있도록 제공한다.
5. **결정론적 초고속 로컬 실행 및 표준 캐시 격리**:
   - 외부 LLM API나 네트워크 I/O 없이, 로컬 Tree-sitter 파서만으로 수십 개의 크레이트 소스를 밀리초(ms) 단위로 완결한다.
   - 분석 결과는 워크스페이스 표준 규격인 `.cache/test-architect/<project_name>/preprocessor_result.json`에 안전하게 격리 저장된다.

---

## 2. CLI 사용법

```bash
# 1. Phase 1: 아키텍처 정규화 단독 실행 (Zero LLM, 파일 분할 및 검증)
.venv/bin/python .agents/skills/test-architect/scripts/pipeline.py \
  --target playground/test_architect_target_proj/kinematics \
  --phase normalize \
  --test-cmd "cargo test --offline --all-targets"

# 2. Phase 2: 창의적 LLM 테스트 케이스 합성 및 주입 실행
.venv/bin/python .agents/skills/test-architect/scripts/pipeline.py \
  --target playground/test_architect_target_proj/kinematics \
  --phase synthesize \
  --test-cmd "cargo test --offline --all-targets"

# 3. 전체 파이프라인 원스톱 실행 (정규화 -> 청킹 -> NOOA LLM 합성 -> 자가 치유 컴파일러 게이트)
.venv/bin/python .agents/skills/test-architect/scripts/pipeline.py \
  --target playground/test_architect_target_proj/kinematics \
  --phase all \
  --test-cmd "cargo test --offline --all-targets"

# (선택) 계획 시뮬레이션: LLM 호출 없는 드라이런 (사용자가 명시적으로 요구할 때만 사용)
.venv/bin/python .agents/skills/test-architect/scripts/pipeline.py \
  --target playground/test_architect_target_proj/kinematics \
  --phase synthesize \
  --dry-run
```

### 컴파일러 피드백 기반 NOOA 자가 치유(Self-Repair)
합성된 테스트가 컴파일 에러나 런타임 assertion 실패를 일으킬 경우, 기계적으로 즉시 버리지 않고:
1. `CompilerGate`가 캡처한 `stderr` 컴파일러 진단 에러를 `RustTestSynthesizerAgent.repair_tests()`에 전달합니다.
2. NOOA 객체가 에러 원인(잘못된 `use` 임포트 경로, 타입 불일치 등)을 로컬에서 최대 2회 자가 수정한 뒤 재검증합니다.
3. 모든 치유 시도 후에도 실패할 때만 안전한 원자적 롤백(Circuit Breaker)이 발동하여 100% 빌드 무결성을 수호합니다.

### NOOA 네이티브 세밀한 타임아웃 및 재시도 메커니즘 (Native HttpConfig & RetryConfig)
임의의 벽시계(Wall-clock) 계산식 대신 NOOA의 바이트 간격 기반 소켓 감지 및 지능형 백오프를 사용합니다:
- **바이트 간격 기반 감지 (`HttpConfig.read_timeout=60.0s`)**: 스트리밍 토큰 수신 시마다 타이머가 리셋되어 대용량 테스트 코드 생성이 도중에 끊기지 않으며, 소켓 프리징(Dead Connection) 발생 시 60초 내 조기 장애 감지(Fail-Fast)를 수행합니다.
- **CLOSE_WAIT 교착 원천 차단 (`HttpConfig.max_keepalive_connections=0`)**: 로컬 LLM 통신 시 빈번한 유령 소켓 및 연결 풀 누수를 차단합니다.
- **지터 기반 점진적 백오프 (`RetryConfig.max_retries=3`)**: 소켓 장애 및 레이트 리밋 발생 시 지터를 적용한 지수 백오프로 자동 재시도합니다.
- **LiteLLM 타임아웃 동기화**: `litellm.request_timeout`을 NOOA의 `read_timeout`과 일치시켜 하위 라이브러리의 600초 기본값 오버라이드를 방어합니다.

---

## 4. 단위 테스트 실행

```bash
.venv/bin/pytest .agents/skills/test-architect/tests/ -v
```
