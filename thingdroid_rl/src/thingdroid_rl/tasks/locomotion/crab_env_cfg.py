"""Crab omnidirectional 5-finger locomotion task tuning and config entrypoints."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from thingdroid_rl.tasks.locomotion.profiles import CRAB_PROFILE
from thingdroid_rl.tasks.locomotion.template import (
    LocomotionTuningCfg,
    build_locomotion_env_cfg,
    build_locomotion_rl_cfg,
)

# Strengthened standing_pose (4.0, std=0.40) and extended budget (3200 iters) to prevent
# low-arch Crab stance from sagging into palm contact during Stand(0) / Forward / Curve.
CRAB_TUNING = LocomotionTuningCfg(
    standing_pose_weight=4.0,
    standing_pose_std=0.40,
    max_iterations=3200,
)


def make_crab_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid Crab omnidirectional locomotion env config."""
    return build_locomotion_env_cfg(CRAB_PROFILE, CRAB_TUNING, play=play)


def make_crab_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner configuration for Crab locomotion."""
    return build_locomotion_rl_cfg(CRAB_PROFILE, CRAB_TUNING)


CrabRlCfg = make_crab_rl_cfg()
