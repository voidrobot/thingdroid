"""Thing (Addams-Family-style upright high-arch dynamic stride) locomotion task config."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from thingdroid_rl.tasks.common import NUM_STEPS_PER_ENV, RewardWeightStage
from thingdroid_rl.tasks.locomotion.profiles import THING_PROFILE
from thingdroid_rl.tasks.locomotion.template import (
    LocomotionTuningCfg,
    build_locomotion_env_cfg,
    build_locomotion_rl_cfg,
)

# Thing-specific tuning: activate binary swing non-contact reward (`gait_contact_match`),
# raise swing height floor to 15 mm, amplify lift reward, and decay thumb CEM imitation early
# so PPO discovers dynamic forward weight-shift + airborne thumb swing.
THING_TUNING = LocomotionTuningCfg(
    gait_swing_height_weight=3.5,
    gait_contact_match_weight=2.5,
    min_swing_height_m=0.015,
    foot_slip_weight=-0.6,
    ref_thumb_decay_stages=(
        RewardWeightStage(step=0, weight=3.0),
        RewardWeightStage(step=400 * NUM_STEPS_PER_ENV, weight=1.0),
        RewardWeightStage(step=800 * NUM_STEPS_PER_ENV, weight=0.3),
    ),
    max_iterations=3200,
)


def make_thing_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid Thing-style upright omnidirectional locomotion env config."""
    return build_locomotion_env_cfg(THING_PROFILE, THING_TUNING, play=play)


def make_thing_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner configuration for Thing locomotion."""
    return build_locomotion_rl_cfg(THING_PROFILE, THING_TUNING)


ThingRlCfg = make_thing_rl_cfg()
