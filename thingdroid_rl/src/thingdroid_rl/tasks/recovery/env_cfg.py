"""Thin fall-recovery router dispatching each stance to its declarative task config module."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from thingdroid_rl.tasks.recovery.crab_env_cfg import (
    CRAB_RECOVERY_TUNING,
    CrabRecoveryRlCfg,
    make_crab_recovery_env_cfg,
    make_crab_recovery_rl_cfg,
)
from thingdroid_rl.tasks.recovery.hermit_crab_env_cfg import (
    HERMIT_CRAB_RECOVERY_TUNING,
    HermitCrabRecoveryRlCfg,
    make_hermit_crab_recovery_env_cfg,
    make_hermit_crab_recovery_rl_cfg,
)
from thingdroid_rl.tasks.recovery.profiles import (
    HERMIT_CRAB_RECOVERY_PROFILE,
    RecoveryProfile,
    get_recovery_profile,
)
from thingdroid_rl.tasks.recovery.spider_env_cfg import (
    SPIDER_RECOVERY_TUNING,
    SpiderRecoveryRlCfg,
    make_spider_recovery_env_cfg,
    make_spider_recovery_rl_cfg,
)
from thingdroid_rl.tasks.recovery.template import (
    RecoveryTuningCfg,
    build_recovery_env_cfg,
    build_recovery_rl_cfg,
)
from thingdroid_rl.tasks.recovery.thing_env_cfg import (
    THING_RECOVERY_TUNING,
    ThingRecoveryRlCfg,
    make_thing_recovery_env_cfg,
    make_thing_recovery_rl_cfg,
)

ThingDroidRecoveryRlCfg = HermitCrabRecoveryRlCfg

__all__ = [
    "CRAB_RECOVERY_TUNING",
    "HERMIT_CRAB_RECOVERY_TUNING",
    "SPIDER_RECOVERY_TUNING",
    "THING_RECOVERY_TUNING",
    "CrabRecoveryRlCfg",
    "HermitCrabRecoveryRlCfg",
    "RecoveryTuningCfg",
    "SpiderRecoveryRlCfg",
    "ThingDroidRecoveryRlCfg",
    "ThingRecoveryRlCfg",
    "build_recovery_env_cfg",
    "build_recovery_rl_cfg",
    "make_crab_recovery_env_cfg",
    "make_crab_recovery_rl_cfg",
    "make_hermit_crab_recovery_env_cfg",
    "make_hermit_crab_recovery_rl_cfg",
    "make_recovery_env_cfg",
    "make_recovery_rl_cfg",
    "make_spider_recovery_env_cfg",
    "make_spider_recovery_rl_cfg",
    "make_thing_recovery_env_cfg",
    "make_thing_recovery_rl_cfg",
]

_TUNING_BY_PROFILE: dict[str, RecoveryTuningCfg] = {
    "hermit_crab": HERMIT_CRAB_RECOVERY_TUNING,
    "spider": SPIDER_RECOVERY_TUNING,
    "crab": CRAB_RECOVERY_TUNING,
    "thing": THING_RECOVERY_TUNING,
}


def make_recovery_env_cfg(
    profile: RecoveryProfile | str = HERMIT_CRAB_RECOVERY_PROFILE,
    *,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Dispatch a `RecoveryProfile` (or name/task ID) to its tuning contract, preserving custom fields."""
    prof = get_recovery_profile(profile) if isinstance(profile, str) else profile
    tuning = _TUNING_BY_PROFILE.get(prof.name)
    if tuning is None:
        raise ValueError(f"Unsupported recovery profile: {prof.name!r}")
    return build_recovery_env_cfg(prof, tuning, play=play)


def make_recovery_rl_cfg(
    profile: RecoveryProfile | str = HERMIT_CRAB_RECOVERY_PROFILE,
) -> RslRlOnPolicyRunnerCfg:
    """Dispatch a `RecoveryProfile` (or name/task ID) to its PPO runner config."""
    prof = get_recovery_profile(profile) if isinstance(profile, str) else profile
    tuning = _TUNING_BY_PROFILE.get(prof.name)
    if tuning is None:
        raise ValueError(f"Unsupported recovery profile: {prof.name!r}")
    return build_recovery_rl_cfg(prof, tuning)
