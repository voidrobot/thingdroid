# thingdroid_rl

RL training and ONNX export package for 5-finger locomotion and fall recovery on the Allegro Hand, built on `mjlab` and `BAM`.

## Method

Policies are trained in two stages for zero-shot sim-to-real transfer:

1. **Reference Trajectory Generation**: Analytical damped least-squares inverse kinematics (DLS-IK) refined via Cross-Entropy Method (CEM) trajectory optimization under GPU MuJoCo + BAM dynamics produces dynamically feasible gait cycles (locomotion) and keyframe waypoints (recovery).
2. **Reference-Guided RL**: PPO with asymmetric actor-critic observations tracks the CEM references while optimizing task objectives under curriculum scheduling, domain randomization (friction, mass/CoM, actuator parameters), and a system-identified BAM actuator model.

## Quickstart

Requires a CUDA GPU, `uv`, and Python `>=3.12, <3.13`. Run all commands below from the `thingdroid/` repository root.

```bash
uv sync --project thingdroid_rl

uv run --project thingdroid_rl play Mjlab-Locomotion-Spider-ThingDroid \
  --checkpoint-file thingdroid_rl/checkpoints/locomotion_spider/model_2599.pt \
  --viewer native --num-envs 1
```

## Tasks

| Task ID | Type | Checkpoint |
| :--- | :--- | :--- |
| `Mjlab-Locomotion-Thing-ThingDroid` | Locomotion | `thingdroid_rl/checkpoints/locomotion_thing/` |
| `Mjlab-Locomotion-Spider-ThingDroid` | Locomotion | `thingdroid_rl/checkpoints/locomotion_spider/` |
| `Mjlab-Locomotion-HermitCrab-ThingDroid` | Locomotion | `thingdroid_rl/checkpoints/locomotion_hermit_crab/` |
| `Mjlab-Locomotion-Crab-ThingDroid` | Locomotion | `thingdroid_rl/checkpoints/locomotion_crab/` |
| `Mjlab-Recovery-Thing-ThingDroid` | Recovery | `thingdroid_rl/checkpoints/recovery_thing/` |
| `Mjlab-Recovery-Spider-ThingDroid` | Recovery | `thingdroid_rl/checkpoints/recovery_spider/` |
| `Mjlab-Recovery-HermitCrab-ThingDroid` | Recovery | `thingdroid_rl/checkpoints/recovery_hermit_crab/` |
| `Mjlab-Recovery-Crab-ThingDroid` | Recovery | `thingdroid_rl/checkpoints/recovery_crab/` |

Each checkpoint directory contains the PyTorch checkpoint (`.pt`), exported ONNX policy with embedded observation normalizer (`policy.onnx`), and training configs (`params/`).

> [!NOTE]
> `Spider` and `HermitCrab` policies are simulation-only (WIP). They currently exhibit instability on physical hardware due to unresolved sim-to-real transfer issues and are not yet validated for real-hand deployment.

## Training

```bash
# Locomotion (2600-3200 iters)
uv run --project thingdroid_rl train Mjlab-Locomotion-Spider-ThingDroid \
  --env.scene.num-envs 2048 --agent.max-iterations 2600 --agent.save-interval 200

# Recovery (1000-2000 iters)
uv run --project thingdroid_rl train Mjlab-Recovery-Crab-ThingDroid \
  --env.scene.num-envs 2048 --agent.max-iterations 2000 --agent.save-interval 200
```

Set `THINGDROID_WARM_START=1` with `--agent.resume True` to inherit weights and normalizer while resetting the curriculum step to `0`.

## Evaluation & Tests

```bash
# Locomotion (9-direction benchmark)
uv run --project thingdroid_rl python thingdroid_rl/scripts/eval_checkpoint.py \
  --task Mjlab-Locomotion-Spider-ThingDroid --target all \
  --checkpoint thingdroid_rl/checkpoints/locomotion_spider/model_2599.pt

# Recovery (5-bucket benchmark)
uv run --project thingdroid_rl python thingdroid_rl/scripts/eval_recovery.py \
  --task crab --seed 0 \
  --checkpoint thingdroid_rl/checkpoints/recovery_crab/model_1998.pt

# Lint and unit tests
uv run --project thingdroid_rl ruff check thingdroid_rl
uv run --project thingdroid_rl pytest thingdroid_rl/tests -v
```

