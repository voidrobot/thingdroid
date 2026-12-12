"""Thing upright high-arch fall-recovery task tuning and config entrypoints."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from thingdroid_rl.tasks.common import NUM_STEPS_PER_ENV, RewardWeightStage
from thingdroid_rl.tasks.recovery.profiles import THING_RECOVERY_PROFILE
from thingdroid_rl.tasks.recovery.template import (
    RecoveryTuningCfg,
    build_recovery_env_cfg,
    build_recovery_rl_cfg,
)

# Thing upright high-arch stance (base_z=0.15872 m, straight 4-finger arch):
# stronger exploration for thumb_side/finger_nose, tighter self-collision guard,
# stronger home-pose anchoring, and Zero-Bench Wide-DR action smoothing to eliminate
# 3 Hz closed-loop oscillation on underdamped physical XC330-T288-T joints.
THING_RECOVERY_TUNING = RecoveryTuningCfg(
    entropy_coef=0.004,
    self_collision_weight=-2.0,
    recovery_home_pose_weight=4.5,
    action_rate_stages=(
        RewardWeightStage(step=0, weight=-0.010),
        RewardWeightStage(step=400 * NUM_STEPS_PER_ENV, weight=-0.025),
        RewardWeightStage(step=800 * NUM_STEPS_PER_ENV, weight=-0.040),
    ),
    settle_dq_stages=(
        RewardWeightStage(step=0, weight=-0.03),
        RewardWeightStage(step=250 * NUM_STEPS_PER_ENV, weight=-0.18),
        RewardWeightStage(step=450 * NUM_STEPS_PER_ENV, weight=-0.40),
    ),
    settle_act_rate_stages=(
        RewardWeightStage(step=0, weight=-0.05),
        RewardWeightStage(step=250 * NUM_STEPS_PER_ENV, weight=-0.25),
        RewardWeightStage(step=450 * NUM_STEPS_PER_ENV, weight=-0.60),
    ),
)


def make_thing_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid Thing fall-recovery env config."""
    return build_recovery_env_cfg(THING_RECOVERY_PROFILE, THING_RECOVERY_TUNING, play=play)


def make_thing_recovery_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner configuration for Thing fall-recovery."""
    return build_recovery_rl_cfg(THING_RECOVERY_PROFILE, THING_RECOVERY_TUNING)


ThingRecoveryRlCfg = make_thing_recovery_rl_cfg()
