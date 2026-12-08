"""Thin locomotion router dispatching each gait pattern to its declarative task config module."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from thingdroid_rl.tasks.locomotion.crab_env_cfg import (
    CRAB_TUNING,
    CrabRlCfg,
    make_crab_env_cfg,
    make_crab_rl_cfg,
)
from thingdroid_rl.tasks.locomotion.hermit_crab_env_cfg import (
    HERMIT_CRAB_TUNING,
    HermitCrabRlCfg,
    make_hermit_crab_env_cfg,
    make_hermit_crab_rl_cfg,
)
from thingdroid_rl.tasks.locomotion.profiles import (
    HERMIT_CRAB_PROFILE,
    LocomotionProfile,
    get_locomotion_profile,
)
from thingdroid_rl.tasks.locomotion.spider_env_cfg import (
    SPIDER_TUNING,
    SpiderRlCfg,
    make_spider_env_cfg,
    make_spider_rl_cfg,
)
from thingdroid_rl.tasks.locomotion.template import (
    LocomotionTuningCfg,
    build_locomotion_env_cfg,
    build_locomotion_rl_cfg,
)
from thingdroid_rl.tasks.locomotion.thing_env_cfg import (
    THING_TUNING,
    ThingRlCfg,
    make_thing_env_cfg,
    make_thing_rl_cfg,
)

__all__ = [
    "CRAB_TUNING",
    "HERMIT_CRAB_TUNING",
    "SPIDER_TUNING",
    "THING_TUNING",
    "CrabRlCfg",
    "HermitCrabRlCfg",
    "LocomotionTuningCfg",
    "SpiderRlCfg",
    "ThingRlCfg",
    "build_locomotion_env_cfg",
    "build_locomotion_rl_cfg",
    "make_crab_env_cfg",
    "make_crab_rl_cfg",
    "make_hermit_crab_env_cfg",
    "make_hermit_crab_rl_cfg",
    "make_locomotion_env_cfg",
    "make_locomotion_rl_cfg",
    "make_spider_env_cfg",
    "make_spider_rl_cfg",
    "make_thing_env_cfg",
    "make_thing_rl_cfg",
]


_TUNING_BY_PROFILE: dict[str, LocomotionTuningCfg] = {
    "spider": SPIDER_TUNING,
    "crab": CRAB_TUNING,
    "hermit_crab": HERMIT_CRAB_TUNING,
    "thing": THING_TUNING,
}


def make_locomotion_env_cfg(
    profile: LocomotionProfile | str = HERMIT_CRAB_PROFILE,
    *,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Dispatch a `LocomotionProfile` to its tuning contract while preserving custom profile fields."""
    prof = get_locomotion_profile(profile) if isinstance(profile, str) else profile
    tuning = _TUNING_BY_PROFILE.get(prof.name)
    if tuning is None:
        raise ValueError(f"Unsupported locomotion profile: {prof.name!r}")
    return build_locomotion_env_cfg(prof, tuning, play=play)


def make_locomotion_rl_cfg(
    profile: LocomotionProfile | str = HERMIT_CRAB_PROFILE,
) -> RslRlOnPolicyRunnerCfg:
    """Dispatch a `LocomotionProfile` to its PPO runner config while preserving custom profile fields."""
    prof = get_locomotion_profile(profile) if isinstance(profile, str) else profile
    tuning = _TUNING_BY_PROFILE.get(prof.name)
    if tuning is None:
        raise ValueError(f"Unsupported locomotion profile: {prof.name!r}")
    return build_locomotion_rl_cfg(prof, tuning)
