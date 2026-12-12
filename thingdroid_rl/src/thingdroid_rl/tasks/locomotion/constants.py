"""Canonical 5-finger stance and gait constants for all ThingDroid locomotion patterns (SSOT)."""

from __future__ import annotations

from pathlib import Path

from mjlab.entity import EntityCfg

LOCOMOTION_REFERENCES_DIR = Path(__file__).resolve().parent / "references"

# 5-finger sequential wave gait defaults: 4 fingers in stance, 1 in swing.
# Finger order matches FINGER_TIP_SITES: (thumb, index, middle, ring, pinky).
DEFAULT_WAVE_DUTY: float = 0.78
DEFAULT_WAVE_OFFSETS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)

# ---------------------------------------------------------------------------
# 1. Hermit-Crab (narrow high-arch 84 mm 5-finger differential-drive stance)
# ---------------------------------------------------------------------------
# Static invariants: span=84.1x84.0 mm, 5/5 tips at z=11.00..11.07 mm,
# 5-tip CoM margin 31.7 mm, worst 4-tip CoM margin +6.6 mm, min pairwise tip
# spacing 42.5 mm, 0 self-collisions.
HERMIT_CRAB_BASE_PITCH_DEG: float = -24.0
HERMIT_CRAB_BASE_ROLL_DEG: float = 6.0
HERMIT_CRAB_BASE_Z: float = 0.148

HERMIT_CRAB_HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, HERMIT_CRAB_BASE_Z),
    rot=(0.976807, -0.207627, 0.051192, 0.010881),
    joint_pos={
        # Thumb (joint00..03)
        "joint00": 0.9993,
        "joint01": -0.8428,
        "joint02": 0.7071,
        "joint03": 0.2876,
        # Index (joint10..13)
        "joint10": -0.2088,
        "joint11": 0.9679,
        "joint12": 0.5882,
        "joint13": 0.3135,
        # Middle (joint20..23)
        "joint20": -0.2738,
        "joint21": 0.3532,
        "joint22": 0.8248,
        "joint23": 0.6908,
        # Ring (joint30..33)
        "joint30": -0.5584,
        "joint31": 0.4798,
        "joint32": 0.8143,
        "joint33": 0.6385,
        # Pinky (joint40..43)
        "joint40": -0.4752,
        "joint41": 1.1099,
        "joint42": 0.5918,
        "joint43": 0.2738,
    },
    joint_vel={".*": 0.0},
)

# Narrow 84x84 mm 5-finger stance around CoM on floor z = FINGER_TIP_RADIUS_M.
HERMIT_CRAB_STANCE_TIP_CENTER_XY: tuple[tuple[float, float], ...] = (
    (-0.0440, +0.0266),  # thumb_tip (aft-left)
    (-0.0503, +0.0686),  # index_tip (mid-left)
    (-0.0146, +0.1106),  # middle_tip (fore-center)
    (+0.0232, +0.0854),  # ring_tip (fore-right)
    (+0.0339, +0.0391),  # pinky_tip (aft-right)
)

HERMIT_CRAB_GAIT_FREQ: float = 1.00
HERMIT_CRAB_WAVE_DUTY: float = DEFAULT_WAVE_DUTY
HERMIT_CRAB_WAVE_OFFSETS: tuple[float, ...] = DEFAULT_WAVE_OFFSETS

# ---------------------------------------------------------------------------
# 2. Spider (wide radial-abduction omnidirectional 5-finger stance)
# ---------------------------------------------------------------------------
# Abduction angles: Thumb +56.7, Index +57.1, Middle -0.7, Ring -43.9, Pinky -72.1 deg.
# Static invariants: 5/5 tips at z=11.00 +/- 0.03 mm, 5-tip CoM margin 38.44 mm,
# worst 4-tip CoM margin +13.29 mm, min pairwise tip spacing 54.6 mm, 0 self-collisions,
# 5s static hold sag 0.80 mm with 5/5 floor contacts.
SPIDER_BASE_PITCH_DEG: float = -20.25
SPIDER_BASE_ROLL_DEG: float = 3.32
SPIDER_BASE_Z: float = 0.14279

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

SPIDER_STANCE_TIP_CENTER_XY: tuple[tuple[float, float], ...] = (
    (-0.0291, 0.0251),  # thumb_tip (aft-center)
    (-0.0830, 0.0703),  # index_tip (wide left)
    (-0.0221, 0.1245),  # middle_tip (fore-center)
    (+0.0387, 0.0881),  # ring_tip (fore-right)
    (+0.0619, 0.0387),  # pinky_tip (wide right)
)

SPIDER_GAIT_FREQ: float = 1.00
SPIDER_WAVE_DUTY: float = DEFAULT_WAVE_DUTY
SPIDER_WAVE_OFFSETS: tuple[float, ...] = DEFAULT_WAVE_OFFSETS

# ---------------------------------------------------------------------------
# 3. Crab (wide 253 mm lateral-spread, thumb-outward omnidirectional stance)
# ---------------------------------------------------------------------------
# Static invariants: span_x=252.8 mm, 5-tip CoM margin 44.3 mm, worst 4-tip margin +11.1 mm,
# knuckle z=29.8 mm, 0 self-collisions, 9/9 omnidirectional 5s open-loop targets fell=False.
CRAB_BASE_PITCH_DEG: float = -28.65
CRAB_BASE_ROLL_DEG: float = 5.50
CRAB_BASE_Z: float = 0.132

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

CRAB_GAIT_FREQ: float = 1.00
CRAB_WAVE_DUTY: float = DEFAULT_WAVE_DUTY
CRAB_WAVE_OFFSETS: tuple[float, ...] = DEFAULT_WAVE_OFFSETS

# ---------------------------------------------------------------------------
# 4. Thing (upright evenly-spaced extended-finger 159 mm Addams-Family stride)
# ---------------------------------------------------------------------------
# Static invariants: pitch=-30.40 deg, roll=+1.33 deg, base_z=158.72 mm,
# front-4 evenly spaced dx=[56.0, 56.0, 56.0] mm, 5-tip CoM margin 41.4 mm,
# front-4 lifted margins +5.4..+41.4 mm (thumb lifted -36.2 mm, compensated by
# dynamic forward weight-shift during the thumb swing window for clean airborne lift),
# knuckle z=38.3 mm, 0 self-collisions, 5s static hold sag 1.05 mm with 5/5 floor contacts.
THING_BASE_PITCH_DEG: float = -30.40
THING_BASE_ROLL_DEG: float = 1.33
THING_BASE_Z: float = 0.15872

THING_HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, THING_BASE_Z),
    rot=(0.964946, -0.262191, 0.011197, 0.003042),
    joint_pos={
        # Thumb (joint00..03) — aft kickstand with airborne swing clearance
        "joint00": 1.2384,
        "joint01": -1.0480,
        "joint02": 0.4510,
        "joint03": 0.0277,
        # Index (joint10..13) — evenly spaced extended upright leg
        "joint10": 0.3475,
        "joint11": 0.1929,
        "joint12": 0.4869,
        "joint13": 0.4306,
        # Middle (joint20..23) — evenly spaced extended upright leg
        "joint20": 0.0321,
        "joint21": 0.1500,
        "joint22": 0.2202,
        "joint23": 0.1597,
        # Ring (joint30..33) — evenly spaced extended upright leg
        "joint30": -0.2371,
        "joint31": 0.1500,
        "joint32": 0.3287,
        "joint33": 0.4385,
        # Pinky (joint40..43) — evenly spaced extended upright leg
        "joint40": -0.4474,
        "joint41": 0.3579,
        "joint42": 0.4164,
        "joint43": 0.2635,
    },
    joint_vel={".*": 0.0},
)

THING_STANCE_TIP_CENTER_XY: tuple[tuple[float, float], ...] = (
    (-0.0381, -0.0054),  # thumb_tip (aft kickstand)
    (-0.0783, +0.1201),  # index_tip (front-left, dx=56 mm)
    (-0.0223, +0.1641),  # middle_tip (front-center-left, dx=56 mm)
    (+0.0337, +0.1359),  # ring_tip (front-center-right, dx=56 mm)
    (+0.0897, +0.0893),  # pinky_tip (front-right, dx=56 mm)
)

THING_GAIT_FREQ: float = 1.00
THING_WAVE_DUTY: float = 0.74
# Brisk, exaggerated alternating front-4 cadence (index -> ring -> middle -> pinky),
# followed by a clean airborne thumb swing on phi in [0.74, 1.00) while front-4 support.
THING_WAVE_OFFSETS: tuple[float, ...] = (0.00, 0.74, 0.40, 0.58, 0.24)
