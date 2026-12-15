# ThingDroid RL (`thingdroid_rl`)

Reinforcement learning framework for locomotion and fall-recovery policies on the Allegro Hand V6 Force right hand (`allegro_hand_v6_f_right`, 5 fingers, 20 DOF). Built on `mjlab` (MuJoCo Warp + `rsl_rl` PPO) and Rhoban `BAM` (Better Actuator Models), it trains 50 Hz policies and exports ONNX models with embedded observation normalizers.

## Hardware & Control Specifications

| Item | Specification |
| :--- | :--- |
| **Robot** | `allegro_hand_v6_f_right` (5 fingers, 20 DOF, 18 tactile pads, BNO055 IMU; MJCF mass `1.2072 kg`, measured `1.153 kg`) |
| **Actuator** | ROBOTIS `DYNAMIXEL XC330-T288-T` (`11.1 V`, stall `0.92 N·m`, no-load `65 RPM`, BAM `kt = 1.52`, gear ratio `288.35:1`) |
| **Control Loop** | `50 Hz` (`dt = 0.005 s`, `decimation = 4`, locomotion gait frequency `1.00 Hz`) |
| **Obs / Action** | Locomotion: `71D` actor (`66D` proprioception + `3D` cmd_vel + `2D` phase) -> `20D` (`action_scale = 0.5`)<br/>Recovery: `66D` actor (IMU + 20-joint pos/vel + prev action) -> `20D` (`action_scale = 1.5`) |
| **Deployment Target** | `ah_v6_core` SDK (`HandFastMotion` UDP `300 Hz`, Bridge `OpMode 5` PD: `Ki = 0`, locomotion `kp = 320` / recovery `kp = 250`, `kd = 950`, current limit `0.80 A`, delay `15 ms`) |

## Layout

```text
thingdroid_rl/
├── src/thingdroid_rl/
│   ├── actuator/          # XC330-T288-T OpMode 5 PD BAM wrapper and params/xc330_in_situ.json
│   ├── robot/             # MJCF assets (thingdroid_right.xml, scene.xml) and HOME_FRAME SSOT
│   └── tasks/
│       ├── task_ids.py    # Leaf module defining 8 task IDs and aliases
│       ├── common/        # Shared env builders, DR, curriculum, WarmStartOnPolicyRunner
│       ├── locomotion/    # 4 locomotion tasks + 1.00 Hz CEM references/*.npz
│       └── recovery/      # 4 recovery tasks + CEM waypoints/*.npz
├── scripts/               # Evaluation, margin audit, and CEM generation scripts
├── checkpoints/           # Stage 2 archives (.pt + policy.onnx + params/*.yaml)
└── tests/                 # Contract, import, physics, and ONNX inference tests (58 tests)
```

## Tasks & Stage 2 Checkpoints (`OpMode 5` PD, `1.00 Hz`)

| Task ID | Stance | Checkpoint Dir | Stage 2 Zero-Base Evaluation |
| :--- | :--- | :--- | :--- |
| `Mjlab-Locomotion-Thing-ThingDroid` | `THING_HOME_FRAME` | `locomotion_thing/` (`model_3199.pt`) | 9/9 `fall=0, palm=0`, `F +0.100`, `C± +0.111/-0.105`, stand `dq_rms=0.0011`, `mu=2.0` pass |
| `Mjlab-Locomotion-Spider-ThingDroid` | `SPIDER_HOME_FRAME` | `locomotion_spider/` (`model_2599.pt`) | 9/9 `fall=0, palm=0`, `F +0.118 (+2.9°)`, `C± +0.108/-0.117`, stand `dq_rms=0.0009` |
| `Mjlab-Locomotion-HermitCrab-ThingDroid` | `HERMIT_CRAB_HOME_FRAME` (`84 mm`) | `locomotion_hermit_crab/` (`model_3199.pt`) | 9/9 `fall=0, palm=0`, `F +0.104`, `C± +0.108/-0.119`, stand `dq_rms=0.0012 / q_rms=0.056` |
| `Mjlab-Locomotion-Crab-ThingDroid` | `CRAB_HOME_FRAME` | `locomotion_crab/` (`model_3199.pt`) | 9/9 `fall=0, palm=0`, `F +0.082`, `C± +0.115/-0.116`, stand `dq_rms=0.0010 / q_rms=0.090` |
| `Mjlab-Recovery-Thing-ThingDroid` | `THING_HOME_FRAME` | `recovery_thing/` (`model_999.pt`) | 5-bucket mean `98.8%` (4/5 `100.0%`, `finger_nose 93.8%`, `nan 0.0%`) |
| `Mjlab-Recovery-Spider-ThingDroid` | `SPIDER_HOME_FRAME` | `recovery_spider/` (`model_999.pt`) | 5-bucket mean `99.4%` (4/5 `100.0%`, `pinky_side 96.9%`, `nan 0.0%`) |
| `Mjlab-Recovery-HermitCrab-ThingDroid` | `HERMIT_CRAB_HOME_FRAME` (`Flat` alias) | `recovery_hermit_crab/` (`model_1998.pt`) | 5-bucket mean `98.1%` (3/5 `100.0%`, `thumb_side 96.9%`, `finger_nose 93.8%`, `nan 0.0%`) |
| `Mjlab-Recovery-Crab-ThingDroid` | `CRAB_HOME_FRAME` | `recovery_crab/` (`model_1998.pt`) | 5-bucket mean `97.5%` (4/5 `100.0%`, `finger_nose 87.5%`, `nan 0.0%`) |

## Setup

Requires a CUDA-capable GPU, `uv`, and Python `>=3.12, <3.13`. Run from the workspace root:

```bash
uv sync --project thingdroid/thingdroid_rl
```

## Usage

Run all commands from the workspace root.

```bash
# List registered tasks
uv run --project thingdroid/thingdroid_rl list-envs

# Train locomotion policy from scratch (2600 iters; stand ratio enters 25% at 1800+ iters)
uv run --project thingdroid/thingdroid_rl train Mjlab-Locomotion-Spider-ThingDroid \
  --env.scene.num-envs 2048 --agent.max-iterations 2600 --agent.save-interval 200

# Train recovery policy from scratch (2000 iters)
uv run --project thingdroid/thingdroid_rl train Mjlab-Recovery-Crab-ThingDroid \
  --env.scene.num-envs 2048 --agent.max-iterations 2000 --agent.save-interval 200

# Warm-start retraining (inherits weights and normalizer; resets curriculum step to 0)
THINGDROID_WARM_START=1 uv run --project thingdroid/thingdroid_rl train Mjlab-Locomotion-Spider-ThingDroid \
  --env.scene.num-envs 2048 --agent.resume True \
  --agent.load-run <RUN_DIR> --agent.load-checkpoint model_2997.pt

# Visualize checkpoint in native MuJoCo viewer
uv run --project thingdroid/thingdroid_rl play Mjlab-Locomotion-Spider-ThingDroid \
  --checkpoint-file thingdroid/thingdroid_rl/checkpoints/locomotion_spider/model_2599.pt \
  --viewer native --num-envs 1

# Evaluate locomotion (9 directions) and recovery (5 buckets)
uv run --project thingdroid/thingdroid_rl python thingdroid/thingdroid_rl/scripts/eval_checkpoint.py \
  --task Mjlab-Locomotion-Spider-ThingDroid --target all \
  --checkpoint thingdroid/thingdroid_rl/checkpoints/locomotion_spider/model_2599.pt

uv run --project thingdroid/thingdroid_rl python thingdroid/thingdroid_rl/scripts/eval_recovery.py \
  --task crab --seed 0 \
  --checkpoint thingdroid/thingdroid_rl/checkpoints/recovery_crab/model_1998.pt

# Regenerate recovery CEM waypoints
uv run --project thingdroid/thingdroid_rl python thingdroid/thingdroid_rl/scripts/generate_recovery_waypoints.py \
  --profile spider --seed 42

# Lint and test
uv run --project thingdroid/thingdroid_rl ruff check thingdroid/thingdroid_rl
uv run --project thingdroid/thingdroid_rl pytest thingdroid/thingdroid_rl/tests -v
```

## Status

- **Stage 1 (Done)**: URDF-to-MJCF conversion, provisional BAM integration (`xc330_provisional.json`), initial training, and ONNX export pipeline.
- **Stage 2 (Simulation Done, Real-Hand Verification Pending)**: Fitted `xc330_in_situ.json` via 200 Hz in-situ SysID (`OpMode 5` PD, `15 ms` delay, `kd = 950`, `0.80 A`), unified gait frequency to `1.00 Hz`, applied high-friction DR `(0.6, 2.2)`, retrained all 8 policies from scratch, and passed `thingdroid_runtime` `SimHal` E2E (10/10). Pending: real-hardware verification with `RealHandHal` (`ah_v6_core`).
