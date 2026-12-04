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


# Verified 5-finger arched HOME stance (canonical base_link: +X=middle/forward, +Y=thumb/left, +Z=up).
# CoM convex-hull margin = 27.81 mm, zero self-collisions, 5-tip exact floor contact, 5s static hold OK.
HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.14057),
    rot=(0.99049, 0.012725, 0.136983, -0.00176),
    joint_pos={
        # Thumb (joint00..03)
        "joint00": 0.8500,
        "joint01": 0.2617,
        "joint02": 0.5650,
        "joint03": 0.4637,
        # Index (joint10..13)
        "joint10": 0.1456,
        "joint11": 0.5961,
        "joint12": 0.5391,
        "joint13": 0.3266,
        # Middle (joint20..23)
        "joint20": 0.0042,
        "joint21": 0.4894,
        "joint22": 0.5524,
        "joint23": 0.3697,
        # Ring (joint30..33)
        "joint30": -0.1490,
        "joint31": 0.5302,
        "joint32": 0.5522,
        "joint33": 0.3581,
        # Pinky (joint40..43)
        "joint40": -0.3474,
        "joint41": 0.5696,
        "joint42": 0.5451,
        "joint43": 0.3398,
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
XC330_PROVISIONAL_ACTUATOR_CFG = XC330BamActuatorCfg(
    json_path=str(XC330_PROVISIONAL_JSON),
    target_names_expr=(r"^joint.*",),
    vin=11.1,
    kp_fw=400.0,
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
