# thingdroid_rl

RL training and ONNX export package for 5-finger locomotion and fall recovery on the Allegro Hand V6 Force right hand (`20 DOF`), built on `mjlab` and `BAM`.

## Quickstart

Requires a CUDA GPU, `uv`, and Python `>=3.12, <3.13`. Run from the workspace root.

```bash
uv sync --project thingdroid/thingdroid_rl

uv run --project thingdroid/thingdroid_rl play Mjlab-Locomotion-Spider-ThingDroid \
  --checkpoint-file thingdroid/thingdroid_rl/checkpoints/locomotion_spider/model_2599.pt \
  --viewer native --num-envs 1
```

## Tasks

| Task ID | Type | Checkpoint |
| :--- | :--- | :--- |
| `Mjlab-Locomotion-Thing-ThingDroid` | Locomotion | `checkpoints/locomotion_thing/` |
| `Mjlab-Locomotion-Spider-ThingDroid` | Locomotion | `checkpoints/locomotion_spider/` |
| `Mjlab-Locomotion-HermitCrab-ThingDroid` | Locomotion | `checkpoints/locomotion_hermit_crab/` |
| `Mjlab-Locomotion-Crab-ThingDroid` | Locomotion | `checkpoints/locomotion_crab/` |
| `Mjlab-Recovery-Thing-ThingDroid` | Recovery | `checkpoints/recovery_thing/` |
| `Mjlab-Recovery-Spider-ThingDroid` | Recovery | `checkpoints/recovery_spider/` |
| `Mjlab-Recovery-HermitCrab-ThingDroid` | Recovery | `checkpoints/recovery_hermit_crab/` |
| `Mjlab-Recovery-Crab-ThingDroid` | Recovery | `checkpoints/recovery_crab/` |

Each checkpoint directory contains the PyTorch checkpoint (`.pt`), exported ONNX policy with embedded observation normalizer (`policy.onnx`), and training configs (`params/`).

## Training

```bash
# Locomotion (2600-3200 iters)
uv run --project thingdroid/thingdroid_rl train Mjlab-Locomotion-Spider-ThingDroid \
  --env.scene.num-envs 2048 --agent.max-iterations 2600 --agent.save-interval 200

# Recovery (1000-2000 iters)
uv run --project thingdroid/thingdroid_rl train Mjlab-Recovery-Crab-ThingDroid \
  --env.scene.num-envs 2048 --agent.max-iterations 2000 --agent.save-interval 200
```

Set `THINGDROID_WARM_START=1` with `--agent.resume True` to inherit weights and normalizer while resetting the curriculum step to `0`.

## Evaluation & Tests

```bash
# Locomotion (9-direction benchmark)
uv run --project thingdroid/thingdroid_rl python thingdroid/thingdroid_rl/scripts/eval_checkpoint.py \
  --task Mjlab-Locomotion-Spider-ThingDroid --target all \
  --checkpoint thingdroid/thingdroid_rl/checkpoints/locomotion_spider/model_2599.pt

# Recovery (5-bucket benchmark)
uv run --project thingdroid/thingdroid_rl python thingdroid/thingdroid_rl/scripts/eval_recovery.py \
  --task crab --seed 0 \
  --checkpoint thingdroid/thingdroid_rl/checkpoints/recovery_crab/model_1998.pt

# Lint and unit tests
uv run --project thingdroid/thingdroid_rl ruff check thingdroid/thingdroid_rl
uv run --project thingdroid/thingdroid_rl pytest thingdroid/thingdroid_rl/tests -v
```

## Specifications

- **Robot**: `allegro_hand_v6_f_right` (`20 DOF`, 18 tactile pads, BNO055 IMU, `1.2072 kg` nominal / `1.153 kg` measured).
- **Actuator**: `DYNAMIXEL XC330-T288-T` (`11.1 V`, `0.92 N·m` stall, `288.35:1`), modeled via `BAM` (`actuator/params/xc330_in_situ.json`).
- **Control**: `50 Hz` (`dt = 0.005 s`, `decimation = 4`), `1.00 Hz` gait frequency, `OpMode 5` PD (`Ki = 0`, locomotion `kp = 320` / recovery `kp = 250`, `kd = 950`, `0.80 A` limit, `15 ms` delay).
- **Policy I/O**: Locomotion `71D -> 20D` (`action_scale = 0.5`); Recovery `66D -> 20D` (`action_scale = 1.5`).
