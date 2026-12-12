"""Robot entity constants for ThingDroid (Allegro Hand V6 Force Right, 20 DOF)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from thingdroid_rl.actuator import XC330_IN_SITU_JSON, XC330BamActuatorCfg

_ROBOT_DIR = Path(__file__).resolve().parent / "allegro_v6"
THINGDROID_RIGHT_XML = _ROBOT_DIR / "thingdroid_right.xml"
THINGDROID_SCENE_XML = _ROBOT_DIR / "scene.xml"
if not THINGDROID_RIGHT_XML.exists():
    raise FileNotFoundError(f"Missing robot MJCF: {THINGDROID_RIGHT_XML}")

# Canonical names, regexes, and geometric constants (SSOT across all tasks and scripts).
ROOT_BODY_NAME = "root_body"
ALL_JOINTS_PATTERN = r"^joint.*"
FINGER_TIP_COLLISION_PATTERN = r"^(thumb|index|middle|ring|pinky)_tip_collision$"
PALM_PHALANX_COLLISION_PATTERN = r"^(palm|(thumb|index|middle|ring|pinky)_[012])_collision$"
NON_TIP_BODY_PATTERN = r"^(thumb|index|middle|ring|pinky)_[123]$"
FINGER_TIP_RADIUS_M = 0.011
NOMINAL_TOTAL_MASS_KG = 1.2072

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
    condim={FINGER_TIP_COLLISION_PATTERN: 3, ".*_collision": 1},
    priority={FINGER_TIP_COLLISION_PATTERN: 1},
    friction={FINGER_TIP_COLLISION_PATTERN: (1.0,)},
)

# Fall-recovery collision config: full tangential friction (condim=3) on palm and phalanges
# so rolling and bracing off side/wrist contacts is physically realistic.
RECOVERY_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={".*_collision": 3},
    priority={FINGER_TIP_COLLISION_PATTERN: 1},
    friction={
        FINGER_TIP_COLLISION_PATTERN: (1.0,),
        ".*_collision": (0.5,),
    },
)


def make_xc330_actuator_cfg(
    *,
    play: bool = False,
    json_path: Path | str = XC330_IN_SITU_JSON,
    kp_fw: float = 250.0,
    kd_fw: float = 950.0,
    max_current: float = 0.80,
) -> XC330BamActuatorCfg:
    """Create XC330-T288-T BAM actuator config (DR disabled in `play=True`).

    Centered on the 200 Hz In-Situ SysID verified operating point (`kd_fw=950`,
    `max_current=0.80 A`, `delay=15 ms` = 3 substeps) with
    delay DR (`2..4` sim steps = `10..20 ms`).
    """
    return XC330BamActuatorCfg(
        json_path=str(json_path),
        target_names_expr=(ALL_JOINTS_PATTERN,),
        vin=11.1,
        kp_fw=kp_fw,
        kd_fw=kd_fw,
        max_current=max_current,
        vin_range=None if play else (10.5, 11.8),
        vin_drop_gain_range=None if play else (0.0, 0.25),
        vin_min=9.5,
        delay_min_lag=3 if play else 2,
        delay_max_lag=3 if play else 4,
        delay_update_period=4,
    )


def make_thingdroid_robot_cfg(
    *,
    collision: CollisionCfg = FIVE_FINGER_COLLISION,
    play: bool = False,
    json_path: Path | str = XC330_IN_SITU_JSON,
    init_state: EntityCfg.InitialStateCfg = HOME_FRAME,
    kp_fw: float = 250.0,
    kd_fw: float = 950.0,
    max_current: float = 0.80,
) -> EntityCfg:
    """Create a fresh ThingDroid robot EntityCfg (avoids mutating shared module singletons)."""
    return EntityCfg(
        spec_fn=get_thingdroid_right_spec,
        init_state=init_state,
        collisions=(collision,),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                make_xc330_actuator_cfg(
                    play=play,
                    json_path=json_path,
                    kp_fw=kp_fw,
                    kd_fw=kd_fw,
                    max_current=max_current,
                ),
            ),
            soft_joint_pos_limit_factor=0.96,
        ),
    )


# Default train-mode singletons kept for convenience and backwards-compatible inspection.
XC330_PROVISIONAL_ACTUATOR_CFG = make_xc330_actuator_cfg(play=False)

THINGDROID_RIGHT_ROBOT_CFG = EntityCfg(
    spec_fn=get_thingdroid_right_spec,
    init_state=HOME_FRAME,
    collisions=(FIVE_FINGER_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(XC330_PROVISIONAL_ACTUATOR_CFG,),
        soft_joint_pos_limit_factor=0.96,
    ),
)

THINGDROID_RECOVERY_ROBOT_CFG = dataclasses.replace(
    THINGDROID_RIGHT_ROBOT_CFG,
    collisions=(RECOVERY_COLLISION,),
)
