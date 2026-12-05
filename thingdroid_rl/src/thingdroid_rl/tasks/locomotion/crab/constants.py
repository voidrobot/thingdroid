"""Crab (wide 253 mm lateral-spread, thumb-outward omnidirectional 5-finger) stance constants."""

from __future__ import annotations

from mjlab.entity import EntityCfg

# Verified wide crab stance on root_body (BNO055 IMU frame):
# Thumb extended outward (+25.2 deg), Index +72.7 deg, Middle +45.1 deg (left-side 3),
# Ring -66.0 deg, Pinky -72.7 deg (right-side 2).
# Static invariants: span_x=252.8 mm, 5-tip CoM margin 44.3 mm, worst 4-tip margin +11.1 mm,
# knuckle z=29.8 mm, 0 self-collisions, 9/9 omnidirectional 5s open-loop targets fell=False.
CRAB_BASE_PITCH_DEG = -28.65
CRAB_BASE_ROLL_DEG = 5.50
CRAB_BASE_Z = 0.132

CRAB_HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, CRAB_BASE_Z),
    rot=(0.967798, -0.247111, 0.046493, 0.011871),
    joint_pos={
        # Thumb (joint00..03) — extended outward (-X)
        "joint00": 0.4392,
        "joint01": 0.0703,
        "joint02": 0.7755,
        "joint03": 0.2311,
        # Index (joint10..13)
        "joint10": 1.2689,
        "joint11": 0.5054,
        "joint12": 0.4892,
        "joint13": 0.3409,
        # Middle (joint20..23) — abducted +45.1 deg toward Index
        "joint20": 0.7866,
        "joint21": 0.3618,
        "joint22": -0.1264,
        "joint23": 0.3856,
        # Ring (joint30..33)
        "joint30": -1.1511,
        "joint31": 0.3144,
        "joint32": -0.1344,
        "joint33": 0.4335,
        # Pinky (joint40..43)
        "joint40": -1.2688,
        "joint41": 0.3142,
        "joint42": 0.2160,
        "joint43": 0.4692,
    },
    joint_vel={".*": 0.0},
)

CRAB_STANCE_TIP_CENTER_XY: tuple[tuple[float, float], ...] = (
    (-0.1089, -0.0006),  # thumb_tip (far aft-left)
    (-0.1257, +0.0570),  # index_tip (far left)
    (-0.1057, +0.1357),  # middle_tip (fore-left)
    (+0.1046, +0.0962),  # ring_tip (far fore-right)
    (+0.1271, +0.0420),  # pinky_tip (far right)
)

CRAB_GAIT_FREQ = 1.2
CRAB_WAVE_DUTY = 0.78
CRAB_WAVE_OFFSETS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
