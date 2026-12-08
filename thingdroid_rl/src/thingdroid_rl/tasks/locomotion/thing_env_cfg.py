"""Thing (Addams-Family-style upright high-arch dynamic stride) locomotion task config."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from thingdroid_rl.tasks.locomotion.profiles import THING_PROFILE
from thingdroid_rl.tasks.locomotion.template import (
    LocomotionTuningCfg,
    build_locomotion_env_cfg,
    build_locomotion_rl_cfg,
)

# Start from the verified 4-zone EMA baseline; extend budget to 3200 iters for dynamic thumb swing.
THING_TUNING = LocomotionTuningCfg(
    max_iterations=3200,
)


def make_thing_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid Thing-style upright omnidirectional locomotion env config."""
    return build_locomotion_env_cfg(THING_PROFILE, THING_TUNING, play=play)


def make_thing_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner configuration for Thing locomotion."""
    return build_locomotion_rl_cfg(THING_PROFILE, THING_TUNING)


ThingRlCfg = make_thing_rl_cfg()
