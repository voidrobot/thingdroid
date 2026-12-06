//! Canonical 20-DOF stance joint positions and projected gravity vectors matching `thingdroid_rl`.

use thingdroid_ipc::{GaitMode, NUM_JOINTS};

pub const LOCOMOTION_ACTION_SCALE: f64 = 0.5;
pub const RECOVERY_ACTION_SCALE: f64 = 1.5;
pub const GAIT_FREQ_HZ: f64 = 1.2;

/// `HOME_FRAME` (HermitCrab differential-drive stance).
pub const HERMIT_CRAB_Q: [f64; NUM_JOINTS] = [
    0.8154, -0.6963, 0.7109, 0.3741, -0.0110, 1.1606, 0.5263, 0.1900, -0.1005, 0.2968, 0.8442,
    0.7149, -0.7827, 0.5155, 0.8638, 0.6400, -1.2890, 0.7239, 0.8525, 0.5575,
];
pub const HERMIT_CRAB_GRAV: [f64; 3] = [0.139173, 0.402778, -0.904655];

/// `SPIDER_HOME_FRAME` (wide radial-abduction omnidirectional stance — default).
pub const SPIDER_Q: [f64; NUM_JOINTS] = [
    0.9891, -0.6498, 0.7315, 0.4631, 0.9960, 0.9368, 0.4866, 0.2661, -0.0122, 0.3657, 0.7651,
    0.6544, -0.7664, 0.5565, 0.7098, 0.5957, -1.2590, 0.9838, 0.5102, 0.3445,
];
pub const SPIDER_GRAV: [f64; 3] = [0.057863, 0.345500, -0.936633];

/// `CRAB_HOME_FRAME` (253 mm lateral-spread omnidirectional stance).
pub const CRAB_Q: [f64; NUM_JOINTS] = [
    0.4392, 0.0703, 0.7755, 0.2311, 1.2689, 0.5054, 0.4892, 0.3409, 0.7866, 0.3618, -0.1264,
    0.3856, -1.1511, 0.3144, -0.1344, 0.4335, -1.2688, 0.3142, 0.2160, 0.4692,
];
pub const CRAB_GRAV: [f64; 3] = [0.095859, 0.477203, -0.873549];

/// Flat palm-down initial pose (all fingers spread at q = 0).
pub const FLAT_PALM_Q: [f64; NUM_JOINTS] = [0.0; NUM_JOINTS];

pub fn default_joint_pos(gait: GaitMode) -> &'static [f64; NUM_JOINTS] {
    match gait {
        GaitMode::HermitCrab => &HERMIT_CRAB_Q,
        GaitMode::Spider => &SPIDER_Q,
        GaitMode::Crab => &CRAB_Q,
    }
}

pub fn target_projected_gravity(gait: GaitMode) -> [f64; 3] {
    match gait {
        GaitMode::HermitCrab => HERMIT_CRAB_GRAV,
        GaitMode::Spider => SPIDER_GRAV,
        GaitMode::Crab => CRAB_GRAV,
    }
}

/// Cosine similarity between current `projected_gravity` and the gait's upright target.
pub fn gravity_cos_sim(current: [f64; 3], gait: GaitMode) -> f64 {
    let tgt = target_projected_gravity(gait);
    let norm = (current[0] * current[0] + current[1] * current[1] + current[2] * current[2]).sqrt();
    if !norm.is_finite() || norm < 1e-8 {
        return -1.0;
    }
    (current[0] * tgt[0] + current[1] * tgt[1] + current[2] * tgt[2]) / norm
}
