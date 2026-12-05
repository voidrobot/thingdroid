"""Robot entity constants for ThingDroid (Allegro Hand V6 Force Right, 20 DOF)."""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from thingdroid_rl.actuator import XC330BamActuatorCfg, XC330_PROVISIONAL_JSON

_ROBOT_DIR = Path(__file__).resolve().parent / "allegro_v6"
THINGDROID_RIGHT_XML = _ROBOT_DIR / "thingdroid_right.xml"
assert THINGDROID_RIGHT_XML.exists(), f"Missing robot MJCF: {THINGDROID_RIGHT_XML}"

FINGER_TIP_SITES = (
    "thumb_tip",
    "index_tip",
    "middle_tip",
    "ring_tip",
    "pinky_tip",
)

FINGER_TIP_COLLISION_GEOMS = (
    "thumb_tip_collision",
    "index_tip_collision",
    "middle_tip_collision",
    "ring_tip_collision",
    "pinky_tip_collision",
)


def get_thingdroid_right_spec() -> mujoco.MjSpec:
    """Load ThingDroid right-hand MJCF spec (21 bodies, 20 hinge joints, canonical root)."""
    return mujoco.MjSpec.from_file(str(THINGDROID_RIGHT_XML))


# Verified fore-aft split 5-finger stance (root_body == real BNO055 IMU frame: +X=pinky, +Y=middle/forward, +Z=up).
# Index & Pinky aft, Middle & Ring fore so lifting the Thumb preserves 4-finger static stability.
HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.145),
    rot=(0.975765, -0.207405, 0.068232, 0.014503),
    joint_pos={
        # Thumb (joint00..03)
        "joint00": 0.8154,
        "joint01": -0.6963,
        "joint02": 0.7109,
        "joint03": 0.3741,
        # Index (joint10..13)
        "joint10": -0.0110,
        "joint11": 1.1606,
        "joint12": 0.5263,
        "joint13": 0.1900,
        # Middle (joint20..23)
        "joint20": -0.1005,
        "joint21": 0.2968,
        "joint22": 0.8442,
        "joint23": 0.7149,
        # Ring (joint30..33)
        "joint30": -0.7827,
        "joint31": 0.5155,
        "joint32": 0.8638,
        "joint33": 0.6400,
        # Pinky (joint40..43)
        "joint40": -1.2890,
        "joint41": 0.7239,
        "joint42": 0.8525,
        "joint43": 0.5575,
    },
    joint_vel={".*": 0.0},
)

FIVE_FINGER_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={r"^(thumb|index|middle|ring|pinky)_tip_collision$": 3, ".*_collision": 1},
    priority={r"^(thumb|index|middle|ring|pinky)_tip_collision$": 1},
    friction={r"^(thumb|index|middle|ring|pinky)_tip_collision$": (1.0,)},
)

# Stage 1 provisional BAM actuator: xl330 m6 friction/armature + XC330-T288-T kt/R/vin/current_limit.
# kp_fw=600 balances stiffness (K_eff ≈ 1.59 N*m/rad) and MuJoCo Warp solver speed.
XC330_PROVISIONAL_ACTUATOR_CFG = XC330BamActuatorCfg(
    json_path=str(XC330_PROVISIONAL_JSON),
    target_names_expr=(r"^joint.*",),
    vin=11.1,
    kp_fw=600.0,
    max_current=0.80,
    vin_range=(10.5, 11.8),
    vin_drop_gain_range=(0.0, 0.15),
    vin_min=9.5,
    delay_min_lag=1,
    delay_max_lag=3,
)

THINGDROID_RIGHT_ROBOT_CFG = EntityCfg(
    spec_fn=get_thingdroid_right_spec,
    init_state=HOME_FRAME,
    collisions=(FIVE_FINGER_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(XC330_PROVISIONAL_ACTUATOR_CFG,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Fall-recovery collision config: full tangential friction (condim=3) on palm and phalanges
# so rolling and bracing off side/wrist contacts is physically realistic.
RECOVERY_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={".*_collision": 3},
    priority={r"^(thumb|index|middle|ring|pinky)_tip_collision$": 1},
    friction={
        r"^(thumb|index|middle|ring|pinky)_tip_collision$": (1.0,),
        ".*_collision": (0.5,),
    },
)

THINGDROID_RECOVERY_ROBOT_CFG = EntityCfg(
    spec_fn=get_thingdroid_right_spec,
    init_state=HOME_FRAME,
    collisions=(RECOVERY_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(XC330_PROVISIONAL_ACTUATOR_CFG,),
        soft_joint_pos_limit_factor=0.9,
    ),
)
