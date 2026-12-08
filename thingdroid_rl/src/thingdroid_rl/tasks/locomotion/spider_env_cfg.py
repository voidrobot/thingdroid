"""Spider omnidirectional 5-finger locomotion task tuning and config entrypoints."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from thingdroid_rl.tasks.locomotion.profiles import SPIDER_PROFILE
from thingdroid_rl.tasks.locomotion.template import (
    LocomotionTuningCfg,
    build_locomotion_env_cfg,
    build_locomotion_rl_cfg,
)

# Uses the verified Stage 1 4-zone EMA baseline defaults.
# Override any field of `LocomotionTuningCfg` here for Spider-specific fine-tuning.
SPIDER_TUNING = LocomotionTuningCfg()


def make_spider_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid Spider omnidirectional locomotion env config."""
    return build_locomotion_env_cfg(SPIDER_PROFILE, SPIDER_TUNING, play=play)


def make_spider_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner configuration for Spider locomotion."""
    return build_locomotion_rl_cfg(SPIDER_PROFILE, SPIDER_TUNING)


SpiderRlCfg = make_spider_rl_cfg()
