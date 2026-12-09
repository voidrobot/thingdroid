"""Hermit-crab omnidirectional 5-finger locomotion task tuning and config entrypoints."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from thingdroid_rl.tasks.common import NUM_STEPS_PER_ENV, RewardWeightStage
from thingdroid_rl.tasks.locomotion.profiles import HERMIT_CRAB_PROFILE
from thingdroid_rl.tasks.locomotion.template import (
    LocomotionTuningCfg,
    build_locomotion_env_cfg,
    build_locomotion_rl_cfg,
)

# Strengthened yaw drift penalty (-16.0) and extended training budget (3200 iters)
# for the narrow 84 mm high-arch HermitCrab stance.
HERMIT_CRAB_TUNING = LocomotionTuningCfg(
    standing_pose_weight=4.0,
    standing_pose_std=0.40,
    ema_yaw_drift_stages=(
        RewardWeightStage(step=0, weight=0.0),
        RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-8.0),
        RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=-16.0),
    ),
    max_iterations=3200,
)


def make_hermit_crab_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid HermitCrab omnidirectional locomotion env config."""
    return build_locomotion_env_cfg(HERMIT_CRAB_PROFILE, HERMIT_CRAB_TUNING, play=play)


def make_hermit_crab_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner configuration for HermitCrab locomotion."""
    return build_locomotion_rl_cfg(HERMIT_CRAB_PROFILE, HERMIT_CRAB_TUNING)


HermitCrabRlCfg = make_hermit_crab_rl_cfg()
