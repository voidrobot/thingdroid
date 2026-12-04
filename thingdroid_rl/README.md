# ThingDroid RL (`thingdroid_rl`)

Allegro Hand V6 Force 오른손(`allegro_hand_v6_f_right`, 5지 20 DOF)을 자율 보행 로봇 핸드로 학습시키기 위한 강화학습 프레임워크다. `mjlab`(MuJoCo Warp + `rsl_rl` PPO)과 Rhoban `BAM`(Better Actuator Models)을 기반으로 50 Hz 보행 정책을 학습하고 ONNX로 추출한다.

---

## 1. 대상 하드웨어 및 제어 사양

| 항목 | 사양 |
| :--- | :--- |
| **로봇 모델** | `allegro_hand_v6_f_right` (5지 20 DOF, 18 촉각 패드, BNO055 IMU, 총질량 `1.2072 kg`) |
| **액추에이터** | ROBOTIS `DYNAMIXEL XC330-T288-T` (`11.1 V`, `0.92 N·m`, `65 RPM`, `1.150 N·m/A`, `288.35:1`) |
| **정책 제어 주기** | `50 Hz` (`dt = 0.005 s`, `decimation = 4`) |
| **관측 / 행동 차원** | Actor 관측 `69차원` (IMU + 20관절 위치/속도 + 직전 행동 + 속도 명령) / 행동 `20차원` |
| **실기 배포 인터페이스** | `ah_v6_core` Python SDK (`HandFastMotion` UDP 300 Hz, Bridge 모드 `OpMode 5`, P-only `Ki=0, Kd=0`) |

---

## 2. Python 가상환경 (`uv`)

본 패키지는 독립된 로컬 가상환경(`thingdroid/thingdroid_rl/.venv`, Python `>=3.12, <3.13`)을 `uv`로 관리한다. CUDA 지원 GPU와 `uv`가 필요하다.

```bash
# 워크스페이스 루트에서 실행
uv sync --project thingdroid/thingdroid_rl

# 또는 본 디렉토리(thingdroid/thingdroid_rl)에서 실행
uv sync
```

---

## 3. 2단계 구축 로드맵

현재 패키지는 초기 구축 단계이며, 아래 2단계로 구현을 진행한다.

1. **Stage 1 — 임시 BAM 기반 RL 워크플로우 완결**:
   - ROS 2 URDF(`allegro_hand_v6_f_right.urdf`) → MuJoCo MJCF(`thingdroid_right.xml`, `scene.xml`) 변환
   - 임시 BAM 프로파일(`xc330_provisional`: `xl330` 마찰·`armature` + `XC330-T288-T`의 `kt`/`R`/`vin` 보정) 연동
   - 평지 보행(`Mjlab-Velocity-Flat-ThingDroid`) 학습, 관측 정규화기 내장 ONNX 추출, CPU MuJoCo 리허설 검증
2. **Stage 2 — 실측 BAM 파라미터 적용 및 Sim2Real 배포**:
   - Rhoban BAM 공식 진자 벤치 실측으로 피팅한 `xc330_t288_t.json` 파라미터 적용 및 실기 UDP 지연 검증
   - 험지(`Mjlab-Velocity-Rough-ThingDroid`) 및 도메인 무작위화 고도화
   - `ah_v6_core` 기반 실기 배포 런타임(`../thingdroid/`) 연동

---

## 4. 주요 실행 명령 (Stage 1 구현 완료 후 기준)

```bash
# 등록된 태스크 목록 확인
uv run --project thingdroid/thingdroid_rl list-envs

# 평지 보행 학습
uv run --project thingdroid/thingdroid_rl train Mjlab-Velocity-Flat-ThingDroid --env.scene.num-envs 2048

# 학습 정책 뷰어 재생
uv run --project thingdroid/thingdroid_rl play Mjlab-Velocity-Flat-ThingDroid

# 관측 정규화기 내장 ONNX 추출
uv run --project thingdroid/thingdroid_rl python scripts/export.py Mjlab-Velocity-Flat-ThingDroid

# CPU MuJoCo 정책 리허설
uv run --project thingdroid/thingdroid_rl python scripts/infer_policy.py --walking output.onnx

# 단위 및 불변조건 테스트
uv run --project thingdroid/thingdroid_rl --with pytest pytest tests/
```
