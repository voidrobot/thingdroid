"""Spider (wide radial-abduction omnidirectional 5-finger) locomotion constants."""

from __future__ import annotations

from mjlab.entity import EntityCfg

# Verified wide radial-abduction 5-finger stance on root_body (BNO055 IMU frame):
# Abduction angles: Thumb +56.7, Index +57.1, Middle -0.7, Ring -43.9, Pinky -72.1 deg.
# Static invariants: 5/5 tips at z=11.00 +/- 0.03 mm, 5-tip CoM margin 38.44 mm,
# worst 4-tip CoM margin +13.29 mm, min pairwise tip spacing 54.6 mm, 0 self-collisions,
# 5s static hold sag 0.80 mm with 5/5 floor contacts.
SPIDER_BASE_PITCH_DEG = -20.25
SPIDER_BASE_ROLL_DEG = 3.32
SPIDER_BASE_Z = 0.14279

SPIDER_HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, SPIDER_BASE_Z),
    rot=(0.984018, -0.175703, 0.028493, 0.005088),
    joint_pos={
        # Thumb (joint00..03)
        "joint00": 0.9891,
        "joint01": -0.6498,
        "joint02": 0.7315,
        "joint03": 0.4631,
        # Index (joint10..13)
        "joint10": 0.9960,
        "joint11": 0.9368,
        "joint12": 0.4866,
        "joint13": 0.2661,
        # Middle (joint20..23)
        "joint20": -0.0122,
        "joint21": 0.3657,
        "joint22": 0.7651,
        "joint23": 0.6544,
        # Ring (joint30..33)
        "joint30": -0.7664,
        "joint31": 0.5565,
        "joint32": 0.7098,
        "joint33": 0.5957,
        # Pinky (joint40..43)
        "joint40": -1.2590,
        "joint41": 0.9838,
        "joint42": 0.5102,
        "joint43": 0.3445,
    },
    joint_vel={".*": 0.0},
)

# Verified fingertip XY centers (m) on floor z = FINGER_TIP_RADIUS_M at SPIDER_HOME_FRAME.
SPIDER_STANCE_TIP_CENTER_XY: tuple[tuple[float, float], ...] = (
    (-0.0291, 0.0251),  # thumb_tip (aft-center)
    (-0.0830, 0.0703),  # index_tip (wide left)
    (-0.0221, 0.1245),  # middle_tip (fore-center)
    (+0.0387, 0.0881),  # ring_tip (fore-right)
    (+0.0619, 0.0387),  # pinky_tip (wide right)
)

# 5-finger sequential radial wave gait (4 fingers always in stance, 1 in swing).
SPIDER_GAIT_FREQ = 1.2
SPIDER_WAVE_DUTY = 0.78
SPIDER_WAVE_OFFSETS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
