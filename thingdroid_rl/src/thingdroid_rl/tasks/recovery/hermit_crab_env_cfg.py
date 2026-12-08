"""Hermit-crab fall-recovery task tuning and config entrypoints."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from thingdroid_rl.tasks.recovery.profiles import HERMIT_CRAB_RECOVERY_PROFILE
from thingdroid_rl.tasks.recovery.template import (
    RecoveryTuningCfg,
    build_recovery_env_cfg,
    build_recovery_rl_cfg,
)

# Override any field of `RecoveryTuningCfg` here for HermitCrab-specific recovery tuning.
HERMIT_CRAB_RECOVERY_TUNING = RecoveryTuningCfg()


def make_hermit_crab_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid HermitCrab fall-recovery env config."""
    return build_recovery_env_cfg(HERMIT_CRAB_RECOVERY_PROFILE, HERMIT_CRAB_RECOVERY_TUNING, play=play)


def make_hermit_crab_recovery_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner configuration for HermitCrab fall-recovery."""
    return build_recovery_rl_cfg(HERMIT_CRAB_RECOVERY_PROFILE, HERMIT_CRAB_RECOVERY_TUNING)


HermitCrabRecoveryRlCfg = make_hermit_crab_recovery_rl_cfg()
