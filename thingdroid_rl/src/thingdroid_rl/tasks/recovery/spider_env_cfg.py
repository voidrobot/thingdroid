"""Spider fall-recovery task tuning and config entrypoints."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from thingdroid_rl.tasks.recovery.profiles import SPIDER_RECOVERY_PROFILE
from thingdroid_rl.tasks.recovery.template import (
    RecoveryTuningCfg,
    build_recovery_env_cfg,
    build_recovery_rl_cfg,
)

# Override any field of `RecoveryTuningCfg` here for Spider-specific recovery tuning.
SPIDER_RECOVERY_TUNING = RecoveryTuningCfg()


def make_spider_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid Spider fall-recovery env config."""
    return build_recovery_env_cfg(SPIDER_RECOVERY_PROFILE, SPIDER_RECOVERY_TUNING, play=play)


def make_spider_recovery_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner configuration for Spider fall-recovery."""
    return build_recovery_rl_cfg(SPIDER_RECOVERY_PROFILE, SPIDER_RECOVERY_TUNING)


SpiderRecoveryRlCfg = make_spider_recovery_rl_cfg()
