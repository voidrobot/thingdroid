"""Crab fall-recovery task tuning and config entrypoints."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from thingdroid_rl.tasks.recovery.profiles import CRAB_RECOVERY_PROFILE
from thingdroid_rl.tasks.recovery.template import (
    RecoveryTuningCfg,
    build_recovery_env_cfg,
    build_recovery_rl_cfg,
)

# Override any field of `RecoveryTuningCfg` here for Crab-specific recovery tuning.
CRAB_RECOVERY_TUNING = RecoveryTuningCfg()


def make_crab_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid Crab fall-recovery env config."""
    return build_recovery_env_cfg(CRAB_RECOVERY_PROFILE, CRAB_RECOVERY_TUNING, play=play)


def make_crab_recovery_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner configuration for Crab fall-recovery."""
    return build_recovery_rl_cfg(CRAB_RECOVERY_PROFILE, CRAB_RECOVERY_TUNING)


CrabRecoveryRlCfg = make_crab_recovery_rl_cfg()
