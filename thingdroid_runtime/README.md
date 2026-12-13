# ThingDroid Runtime (`thingdroid_runtime`)

ThingDroid(Allegro Hand V6 Force 오른손, 20 DOF)를 구동하는 Rust 기반 50 Hz 제어 런타임이다. ROS 없이 **Zenoh** 기반 노드 분리 구조와 **HAL(`RobotHal`)** 추상화로 MuJoCo 시뮬레이터(`SimHal`)와 실물 하드웨어(`RealHandHal`, `ah_v6_core` UDP 300 Hz OpMode 5 PD)를 동일 제어 루프로 운용한다.

---

## 1. 노드 구조

```text
thingdroid-ipcd (독립 Zenoh UDS + Shared Memory 라우터 데몬)
   ▲
   ├── thingdroid-teleop (Xbox gilrs / Keyboard crossterm) ──► td/cmd/vel, td/cmd/mode
   ├── thingdroid-falld  (독립 전복·착지 감지) ◄── td/sensors (50 Hz) / ──► td/safety/fall (0.5s 워치독)
   └── thingdroid-robotd (50 Hz FSM + ONNX ort, OpMode 5 PD kp=250/320 kd=950 0.80A)
          └── RobotHal ──► SimHal (HalHello/HalStep RPC) ──► sim/mujoco_sim_node.py (MuJoCo + xc330_in_situ.json)
                       └── RealHandHal (ah_v6_core UDP 300 Hz, #[cfg(has_ah_v6_core)])
```

- **초기 자세 및 기본 보행 모드**: 부팅 시 `IdleLimp` 상태로 **모든 손가락을 펼치고(`q = 0`) 손바닥을 바닥에 수평 밀착**한 상태에서 시작하며, 기본 보행 모드는 `Thing`다 (보행 4종 + 복구 4종 = 총 8개 ONNX 정책 사전 로드).
- **상태 머신 (`thingdroid-control/src/fsm.rs`)**: `IdleLimp`, `StandingUp`, `Walking`, `Transitioning`, `FallenLimp`, `Recovering`, `Fault` 7개 상태를 결정론적으로 관리한다.
- **Fail-Safe 워치독**: `thingdroid-falld`의 `td/safety/fall`이 `0.5s` 이상 미수신되거나 `EStop`/HAL 오류/`NaN` 발생 시 즉시 `Fault`로 진입해 토크 OFF로 잠금하며, 명시적 `ResetFault`로만 해제한다.

---

## 2. 빌드 및 단위 테스트

```bash
# 워크스페이스 최상위 루트에서 실행
cargo fmt --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --all -- --check
cargo clippy --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --workspace
cargo build --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --workspace --bins
```

---

## 3. 시뮬레이션 모드 실행

```bash
# 터미널 0: 독립 Zenoh UDS + Shared Memory 라우터 데몬
thingdroid/thingdroid_runtime/target/debug/thingdroid-ipcd

# 터미널 1: 제어 노드 (50 Hz FSM + ONNX)
thingdroid/thingdroid_runtime/target/debug/thingdroid-robotd \
  --backend sim --config thingdroid/thingdroid_runtime/config/default.toml

# 터미널 2: MuJoCo 시뮬레이터 노드 (GUI 활성, q=0 손바닥 밀착 스폰)
uv run --project thingdroid/thingdroid_rl --with eclipse-zenoh \
  python thingdroid/thingdroid_runtime/sim/mujoco_sim_node.py

# 터미널 3: 독립 전복 감지 노드
thingdroid/thingdroid_runtime/target/debug/thingdroid-falld

# 터미널 4: 조종 입력 노드 (`Xbox 360 Wireless Receiver` 인식 시 Xbox 자동 활성, 미인식 시 키보드 폴백)
thingdroid/thingdroid_runtime/target/debug/thingdroid-teleop
```

### 조작 키 매핑

| 동작 | Xbox 컨트롤러 | 키보드 |
| :--- | :--- | :--- |
| 평행이동 (`vx, vy`) | 좌측 아날로그 스틱 | `W/S` (`±Y`), `A/D` (`±X`) |
| 회전 (`wz`) | 우측 아날로그 스틱 X | `Q/E` (`±Z`), `Space` (정지) |
| 기립 (`Stand`) | `D-Pad Up` | `Enter` |
| 보행 모드 전환 | `A` (Thing) / `B` (Spider) / `X` (Crab) / `Y` (HermitCrab) | `1` (HermitCrab) / `2` (Spider) / `3` (Crab) / `4` (Thing) |
| 복구 (`Recover`) / 힘빼기 (`Limp`) | `D-Pad Left` / `D-Pad Down` | `R` / `L` |
| 비상 정지 (`E-Stop`) / 오류 해제 (`ResetFault`) | `LB + RB` / `Start` | `Esc` / `Backspace` |

---

## 4. MuJoCo 전 시나리오 E2E 자동 검증

```bash
# GUI 활성 실행
uv run --project thingdroid/thingdroid_rl --with eclipse-zenoh \
  python thingdroid/thingdroid_runtime/sim/e2e_scenario_test.py

# 헤드리스 CI/SSH 검증 실행
uv run --project thingdroid/thingdroid_rl --with eclipse-zenoh \
  python thingdroid/thingdroid_runtime/sim/e2e_scenario_test.py --headless
```
