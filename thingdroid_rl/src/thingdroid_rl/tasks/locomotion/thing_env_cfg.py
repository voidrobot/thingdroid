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

# Thing-specific dynamic gait tuning (v2):
# - Preserve THING_HOME_FRAME v3 upright 4-finger silhouette via 4-finger imitation gate (`^joint[1-4].*`).
# - Free the thumb from dragging CEM imitation (`ref_thumb -> 0.0` at iter 300) and propulsion floor.
# - Relax `base_height` (`-4.0`) to allow forward body push / dynamic bounce for thumb air time.
# - Use a crisp thumb snap window (`duty=0.82` -> ~0.116 s) and 3x thumb swing weighting.
# - Keep `gait_contact_match` moving-only to avoid double-rewarding standing plant (`palm=0.00`).
THING_TUNING = LocomotionTuningCfg(
    base_height_weight=-4.0,
    track_linear_velocity_imitation_pattern=r"^joint[1-4].*",
    gait_swing_height_weight=3.5,
    gait_contact_match_weight=3.0,
    gait_contact_match_moving_only=True,
    min_swing_height_m=0.015,
    finger_duty_factors=(0.82, 0.74, 0.74, 0.74, 0.74),
    finger_swing_weights=(3.0, 1.0, 1.0, 1.0, 1.0),
    ema_foot_propulsion_finger_mask=(0.0, 1.0, 1.0, 1.0, 1.0),
    foot_slip_weight=-0.6,
    standing_pose_weight=4.0,
    standing_pose_std=0.40,
    ref_thumb_decay_stages=(
        RewardWeightStage(step=0, weight=1.0),
        RewardWeightStage(step=300 * NUM_STEPS_PER_ENV, weight=0.0),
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
