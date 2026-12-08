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

__all__ = [
    "CRAB_TUNING",
    "HERMIT_CRAB_TUNING",
    "SPIDER_TUNING",
    "CrabRlCfg",
    "HermitCrabRlCfg",
    "LocomotionTuningCfg",
    "SpiderRlCfg",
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
]


def make_locomotion_env_cfg(
    profile: LocomotionProfile | str = HERMIT_CRAB_PROFILE,
    *,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Dispatch a `LocomotionProfile` to its isolated pattern env config builder."""
    prof = get_locomotion_profile(profile) if isinstance(profile, str) else profile
    if prof.name == "spider":
        return make_spider_env_cfg(play=play)
    if prof.name == "crab":
        return make_crab_env_cfg(play=play)
    if prof.name == "hermit_crab":
        return make_hermit_crab_env_cfg(play=play)
    raise ValueError(f"Unsupported locomotion profile: {prof.name!r}")


def make_locomotion_rl_cfg(
    profile: LocomotionProfile | str = HERMIT_CRAB_PROFILE,
) -> RslRlOnPolicyRunnerCfg:
    """Dispatch a `LocomotionProfile` to its isolated PPO runner config builder."""
    prof = get_locomotion_profile(profile) if isinstance(profile, str) else profile
    if prof.name == "spider":
        return make_spider_rl_cfg()
    if prof.name == "crab":
        return make_crab_rl_cfg()
    if prof.name == "hermit_crab":
        return make_hermit_crab_rl_cfg()
    raise ValueError(f"Unsupported locomotion profile: {prof.name!r}")
