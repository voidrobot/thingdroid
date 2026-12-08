# ThingDroid RL (`thingdroid_rl`)

Allegro Hand V6 Force 오른손(`allegro_hand_v6_f_right`, 5지 20 DOF)을 자율 보행·전도 복구 로봇 핸드로 학습시키는 강화학습 프레임워크다. `mjlab`(MuJoCo Warp + `rsl_rl` PPO)과 Rhoban `BAM`(Better Actuator Models)을 기반으로 `50 Hz` 보행·복구 정책을 학습하고 관측 정규화기 내장 ONNX로 추출한다.

---

## 1. 대상 하드웨어 및 제어 사양

| 항목 | 사양 |
| :--- | :--- |
| **로봇 모델** | `allegro_hand_v6_f_right` (5지 20 DOF, 18 촉각 패드, BNO055 IMU, 총질량 `1.2072 kg`) |
| **액추에이터** | ROBOTIS `DYNAMIXEL XC330-T288-T` (`11.1 V`, 정지 토크 `0.92 N·m`, 무부하 `65 RPM`, `kt=1.52` 교정, 기어비 `288.35:1`) |
| **정책 제어 주기** | `50 Hz` (`dt = 0.005 s`, `decimation = 4`) |
| **관측 / 행동 차원** | 보행 Actor `71D` (`66D` 고유수용 + `3D` 속도 명령 + `2D` 위상) → `20D` (`action_scale=0.5`)<br/>복구 Actor `66D` (IMU + 20관절 위치/속도 + 직전 행동) → `20D` (`action_scale=1.5`) |
| **실기 배포 인터페이스** | `ah_v6_core` Python SDK (`HandFastMotion` UDP `300 Hz`, Bridge 모드 `OpMode 5`, P-only `Ki=0, Kd=0`, 전류 상한 `0.80 A`) |

---

## 2. 패키지 구조

```text
thingdroid_rl/
├── src/thingdroid_rl/
│   ├── actuator/          # XC330-T288-T BAM 액추에이터 래퍼 및 파라미터 JSON (xc330_provisional)
│   ├── robot/             # MJCF 에셋(thingdroid_right.xml, scene.xml) 및 HOME_FRAME SSOT
│   └── tasks/
│       ├── task_ids.py    # 7개 태스크 ID 리프 모듈 (순환 임포트 방지)
│       ├── common/        # 공통 환경 빌더, DR, 커리큘럼, WarmStartOnPolicyRunner
│       ├── locomotion/    # 보행 3종 (profiles/template/xxx_env_cfg/env_cfg 4단 대칭 구조)
│       └── recovery/      # 복구 3종 (locomotion과 대칭인 4단 구조 + CEM waypoints/*.npz)
├── scripts/               # eval_checkpoint.py, eval_recovery.py, audit_*_margins.py, generate_* 등
├── checkpoints/           # Stage 1 6종 아카이브 (.pt + policy.onnx + params/*.yaml)
└── tests/                 # 계약·임포트·물리·아카이브 ONNX 추론 테스트 (53 tests)
```

---

## 3. 등록된 RL 태스크 및 Stage 1 체크포인트

| 태스크 ID | 역할 / 스탠스 | 아카이브 디렉토리 (`checkpoints/`) | Stage 1 대표 성능 |
| :--- | :--- | :--- | :--- |
| `Mjlab-Locomotion-HermitCrab-ThingDroid` | 협폭 고아치 전방향 보행 (`HERMIT_CRAB_HOME_FRAME`, `84 mm`) | `locomotion_hermit_crab/` (`model_3197.pt`) | 전 방향 `fall=0`, `Forward +Y +0.115 m/s`, `Backward -Y -0.108 m/s` (`yaw +1.7°`), `Crab ±X +0.102/-0.104 m/s`, 정지 `dq_rms=0.0071` |
| `Mjlab-Locomotion-Spider-ThingDroid` | 방사형 전방향 보행 (`SPIDER_HOME_FRAME`) | `locomotion_spider/` (`model_2598.pt`) | 전 방향 `fall=0`, `Forward +Y +0.109 m/s` (`yaw -1.7°`), `Crab ±X ±0.105 m/s` (`|yaw| ≤ 0.4°`), 정지 `dq_rms=0.0041` |
| `Mjlab-Locomotion-Crab-ThingDroid` | 광폭 횡개방 전방향 보행 (`CRAB_HOME_FRAME`) | `locomotion_crab/` (`model_2597.pt`) | 전 방향 `fall=0`, `Forward +Y +0.110 m/s`, `Crab ±X +0.104/-0.090 m/s`, 정지 `dq_rms=0.0046` (5지 100% 접지) |
| `Mjlab-Recovery-HermitCrab-ThingDroid` | 협폭 고아치 전도 복구 (`HERMIT_CRAB_HOME_FRAME`, `Flat` 별칭 호환) | `recovery_hermit_crab/` (`model_1998.pt`) | 5버킷 평균 **`98.8%`** (`palm`/`pinky`/`thumb`/`wrist` `100.0%`, `finger_nose` `93.8%`, `nan% 0.0%`) |
| `Mjlab-Recovery-Spider-ThingDroid` | 방사형 전도 복구 (`SPIDER_HOME_FRAME`) | `recovery_spider/` (`model_999.pt`) | 5버킷 평균 **`100.0%`** (5/5 전 버킷 `100.0%`, `q_rms 0.181`, `dq_max 0.002`, `palm 0.00`) |
| `Mjlab-Recovery-Crab-ThingDroid` | 광폭 횡개방 전도 복구 (`CRAB_HOME_FRAME`) | `recovery_crab/` (`model_999.pt`) | 5버킷 평균 **`98.8%`** (4버킷 `100.0%`, `finger_nose` `93.8%`, `q_rms 0.117`, `dq_max 0.001`) |

---

## 4. Python 가상환경 (`uv`)

본 패키지는 독립된 로컬 가상환경(`thingdroid/thingdroid_rl/.venv`, Python `>=3.12, <3.13`)을 `uv`로 관리한다. CUDA 지원 GPU와 `uv`가 필요하다.

```bash
# 워크스페이스 루트에서 실행
uv sync --project thingdroid/thingdroid_rl
```

---

## 5. 주요 실행 명령

모든 명령은 워크스페이스 최상위 루트(`/home/void/workspace/thingdroid_workspace`) 기준이다.

```bash
# 등록된 태스크 목록 확인
uv run --project thingdroid/thingdroid_rl list-envs

# 보행 본학습 (제로베이스 단일 실행 2600 iter: 1800+ iter에서 정지 비율 25% 자동 진입)
uv run --project thingdroid/thingdroid_rl train Mjlab-Locomotion-Spider-ThingDroid \
  --env.scene.num-envs 2048 --agent.max-iterations 2600 --agent.save-interval 200

# 복구 본학습 (2000 iter, 2048 envs, scratch)
uv run --project thingdroid/thingdroid_rl train Mjlab-Recovery-Crab-ThingDroid \
  --env.scene.num-envs 2048 --agent.max-iterations 2000 --agent.save-interval 200

# Stage 2 Warm-Start 재학습 (가중치·정규화기 계승 + 커리큘럼 step=0 리셋)
THINGDROID_WARM_START=1 uv run --project thingdroid/thingdroid_rl train Mjlab-Locomotion-Spider-ThingDroid \
  --env.scene.num-envs 2048 --agent.resume True \
  --agent.load-run <RUN_DIR> --agent.load-checkpoint model_2997.pt

# 호스트 모니터 MuJoCo 네이티브 뷰어 재생
uv run --project thingdroid/thingdroid_rl play Mjlab-Locomotion-Spider-ThingDroid \
  --checkpoint-file thingdroid/thingdroid_rl/checkpoints/locomotion_spider/model_2598.pt \
  --viewer native --num-envs 1

# 정량 평가 (보행 9방향 / 복구 5버킷)
uv run --project thingdroid/thingdroid_rl python thingdroid/thingdroid_rl/scripts/eval_checkpoint.py \
  --task Mjlab-Locomotion-Spider-ThingDroid --target all \
  --checkpoint thingdroid/thingdroid_rl/checkpoints/locomotion_spider/model_2598.pt

uv run --project thingdroid/thingdroid_rl python thingdroid/thingdroid_rl/scripts/eval_recovery.py \
  --task crab --seed 0 \
  --checkpoint thingdroid/thingdroid_rl/checkpoints/recovery_crab/model_999.pt

# 복구 CEM 레퍼런스 웨이포인트 재생성
uv run --project thingdroid/thingdroid_rl python thingdroid/thingdroid_rl/scripts/generate_recovery_waypoints.py \
  --profile spider --seed 42

# 정적 린트 및 전체 단위·계약·ONNX 테스트
uv run --project thingdroid/thingdroid_rl ruff check thingdroid/thingdroid_rl
uv run --project thingdroid/thingdroid_rl pytest thingdroid/thingdroid_rl/tests -v
```

---

## 6. 2단계 구축 로드맵

1. **Stage 1 — 임시 BAM 기반 RL 워크플로우 완결 (완료)**:
   - ROS 2 URDF → MuJoCo MJCF 변환 및 `xc330_provisional` (`OpMode 5`, `kt=1.52`) 연동
   - 보행 3종 + 패턴별 복구 3종(총 6개 정책) `2000+ iter` 본학습, 정량 평가, `policy.onnx` 추출 및 `checkpoints/` 아카이브 정리 완료
2. **Stage 2 — 실측 BAM 파라미터 적용 및 Sim2Real 배포 (예정)**:
   - Rhoban BAM 공식 진자 벤치 실측으로 피팅한 `xc330_t288_t.json` 파라미터 적용
   - **필수 재학습**: Stage 1 `checkpoints/`의 `.pt`를 Warm-Start 시작점으로 삼아 실측 BAM 기반 6종 정책 재학습 (실측 편차가 크면 `entropy_coef` 상향 또는 scratch 전환 검토)
   - `ah_v6_core` 기반 실기 배포 런타임(`../thingdroid_runtime/`) 연동 및 Sim2Real 검증
