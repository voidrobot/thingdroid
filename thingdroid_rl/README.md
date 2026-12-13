# ThingDroid RL (`thingdroid_rl`)

Allegro Hand V6 Force 오른손(`allegro_hand_v6_f_right`, 5지 20 DOF)을 자율 보행·전도 복구 로봇 핸드로 학습시키는 강화학습 프레임워크다. `mjlab`(MuJoCo Warp + `rsl_rl` PPO)과 Rhoban `BAM`(Better Actuator Models)을 기반으로 `50 Hz` 보행·복구 정책을 학습하고 관측 정규화기 내장 ONNX로 추출한다.

---

## 1. 대상 하드웨어 및 제어 사양

| 항목 | 사양 |
| :--- | :--- |
| **로봇 모델** | `allegro_hand_v6_f_right` (5지 20 DOF, 18 촉각 패드, BNO055 IMU, 모델 공칭 `1.2072 kg` / 실측 `1.153 kg`) |
| **액추에이터** | ROBOTIS `DYNAMIXEL XC330-T288-T` (`11.1 V`, 정지 토크 `0.92 N·m`, 무부하 `65 RPM`, `kt=1.52`, 기어비 `288.35:1`) |
| **정책 제어 주기** | `50 Hz` (`dt = 0.005 s`, `decimation = 4`, 전 4종 보행 주파수 `1.00 Hz`) |
| **관측 / 행동 차원** | 보행 Actor `71D` (`66D` 고유수용 + `3D` 속도 명령 + `2D` 위상) → `20D` (`action_scale=0.5`)<br/>복구 Actor `66D` (IMU + 20관절 위치/속도 + 직전 행동) → `20D` (`action_scale=1.5`) |
| **실기 배포 인터페이스** | `ah_v6_core` SDK (`HandFastMotion` UDP `300 Hz`, Bridge 모드 `OpMode 5` PD: `Ki=0`, 보행 `kp=320` / 복구 `kp=250`, 공통 `kd=950`, 전류 상한 `0.80 A`, 지연 `15 ms`) |

---

## 2. 패키지 구조

```text
thingdroid_rl/
├── src/thingdroid_rl/
│   ├── actuator/          # XC330-T288-T OpMode 5 PD BAM 래퍼 및 파라미터 JSON (xc330_in_situ.json)
│   ├── robot/             # MJCF 에셋(thingdroid_right.xml, scene.xml) 및 HOME_FRAME SSOT
│   └── tasks/
│       ├── task_ids.py    # 8개 본 태스크(+별칭) ID 리프 모듈 (순환 임포트 방지)
│       ├── common/        # 공통 환경 빌더, DR, 커리큘럼, WarmStartOnPolicyRunner
│       ├── locomotion/    # 보행 4종 (thing, spider, hermit_crab, crab + 1.00 Hz CEM references/*.npz)
│       └── recovery/      # 복구 4종 (thing, spider, hermit_crab, crab + CEM waypoints/*.npz)
├── scripts/               # eval_checkpoint.py, eval_recovery.py, audit_*_margins.py, generate_* 등
├── checkpoints/           # Stage 2 8종 아카이브 (.pt + policy.onnx + params/*.yaml)
└── tests/                 # 계약·임포트·물리·아카이브 ONNX 추론 테스트 (58 tests)
```

---

## 3. 등록된 RL 태스크 및 Stage 2 체크포인트 (OpMode 5 PD, `1.00 Hz`)

| 태스크 ID | 역할 / 스탠스 | 아카이브 디렉토리 (`checkpoints/`) | Stage 2 제로베이스 대표 성능 |
| :--- | :--- | :--- | :--- |
| `Mjlab-Locomotion-Thing-ThingDroid` | 직립 아치 동적 보행 (`THING_HOME_FRAME`) | `locomotion_thing/` (`model_3199.pt`) | 9/9 `fall=0, palm=0`, `F +0.100`, `C± +0.111/-0.105`, 정지 `dq_rms=0.0011`, `mu=2.0` PASS |
| `Mjlab-Locomotion-Spider-ThingDroid` | 방사형 전방향 보행 (`SPIDER_HOME_FRAME`) | `locomotion_spider/` (`model_2599.pt`) | 9/9 `fall=0, palm=0`, `F +0.118 (+2.9°)`, `C± +0.108/-0.117`, 정지 `dq_rms=0.0009` |
| `Mjlab-Locomotion-HermitCrab-ThingDroid` | 협폭 고아치 전방향 보행 (`HERMIT_CRAB_HOME_FRAME`, `84 mm`) | `locomotion_hermit_crab/` (`model_3199.pt`) | 9/9 `fall=0, palm=0`, `F +0.104`, `C± +0.108/-0.119`, 정지 `dq_rms=0.0012 / q_rms=0.056` |
| `Mjlab-Locomotion-Crab-ThingDroid` | 광폭 횡개방 전방향 보행 (`CRAB_HOME_FRAME`) | `locomotion_crab/` (`model_3199.pt`) | 9/9 `fall=0, palm=0`, `F +0.082`, `C± +0.115/-0.116`, 정지 `dq_rms=0.0010 / q_rms=0.090` |
| `Mjlab-Recovery-Thing-ThingDroid` | 직립 아치 전도 복구 (`THING_HOME_FRAME`) | `recovery_thing/` (`model_999.pt`) | 5버킷 평균 **`98.8%`** (4/5 `100.0%`, `finger_nose 93.8%`, `nan% 0.0%`) |
| `Mjlab-Recovery-Spider-ThingDroid` | 방사형 전도 복구 (`SPIDER_HOME_FRAME`) | `recovery_spider/` (`model_999.pt`) | 5버킷 평균 **`99.4%`** (4/5 `100.0%`, `pinky_side 96.9%`, `nan% 0.0%`) |
| `Mjlab-Recovery-HermitCrab-ThingDroid` | 협폭 고아치 전도 복구 (`HERMIT_CRAB_HOME_FRAME`, `Flat` 별칭 호환) | `recovery_hermit_crab/` (`model_1998.pt`) | 5버킷 평균 **`98.1%`** (3/5 `100.0%`, `thumb_side 96.9%`, `finger_nose 93.8%`, `nan% 0.0%`) |
| `Mjlab-Recovery-Crab-ThingDroid` | 광폭 횡개방 전도 복구 (`CRAB_HOME_FRAME`) | `recovery_crab/` (`model_1998.pt`) | 5버킷 평균 **`97.5%`** (4/5 `100.0%`, `finger_nose 87.5%`, `nan% 0.0%`) |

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
  --checkpoint-file thingdroid/thingdroid_rl/checkpoints/locomotion_spider/model_2599.pt \
  --viewer native --num-envs 1

# 정량 평가 (보행 9방향 / 복구 5버킷)
uv run --project thingdroid/thingdroid_rl python thingdroid/thingdroid_rl/scripts/eval_checkpoint.py \
  --task Mjlab-Locomotion-Spider-ThingDroid --target all \
  --checkpoint thingdroid/thingdroid_rl/checkpoints/locomotion_spider/model_2599.pt

uv run --project thingdroid/thingdroid_rl python thingdroid/thingdroid_rl/scripts/eval_recovery.py \
  --task crab --seed 0 \
  --checkpoint thingdroid/thingdroid_rl/checkpoints/recovery_crab/model_1998.pt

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
   - ROS 2 URDF → MuJoCo MJCF 변환 및 `xc330_provisional` 연동
   - 초기 보행·복구 정책 학습, `policy.onnx` 추출 및 아카이브 파이프라인 확립
2. **Stage 2 — 200 Hz In-Situ SysID OpMode 5 PD 전 8종 제로베이스 학습 및 Sim2Real 배포 (시뮬레이션 완결, 실기 최종 검증 대기)**:
   - 실기 전 20관절 200 Hz In-Situ SysID + BNO055 IMU 동적 검증으로 `xc330_in_situ.json` (`KP_DIVISOR=128`, `KD_DIVISOR=16`, 역기전력 상쇄, 지연 `15 ms`, `kd=950`, `0.80 A`) 피팅 완료
   - 전 4종 보행 주파수 `1.00 Hz` 통일, 고마찰 바닥 DR `(0.6, 2.2)` 적용, 전 8종(Locomotion 4종 + Recovery 4종) 제로베이스 재학습·ONNX 승격 및 `thingdroid_runtime` `SimHal` E2E 10/10 시나리오 통과 완료
   - 잔여 단계: 실기 PC에서 `ah_v6_core` 기반 `RealHandHal` 빌드 검증 및 4패턴 실기 기립·보행·카페트 시험
