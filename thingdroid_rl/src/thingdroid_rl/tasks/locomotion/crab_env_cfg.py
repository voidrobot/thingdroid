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

# Uses the verified Stage 1 4-zone EMA baseline defaults.
# Override any field of `LocomotionTuningCfg` here for Crab-specific fine-tuning.
CRAB_TUNING = LocomotionTuningCfg()


def make_crab_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid Crab omnidirectional locomotion env config."""
    return build_locomotion_env_cfg(CRAB_PROFILE, CRAB_TUNING, play=play)


def make_crab_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner configuration for Crab locomotion."""
    return build_locomotion_rl_cfg(CRAB_PROFILE, CRAB_TUNING)


CrabRlCfg = make_crab_rl_cfg()
