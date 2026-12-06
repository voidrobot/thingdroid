//! Canonical 20-DOF stance joint positions, limits, and gravity vectors matching `thingdroid_rl`.

use thingdroid_ipc::{GaitMode, NUM_JOINTS};

pub const LOCOMOTION_ACTION_SCALE: f64 = 0.5;
pub const RECOVERY_ACTION_SCALE: f64 = 1.5;
pub const GAIT_FREQ_HZ: f64 = 1.2;

/// Physical 20-DOF joint lower/upper limits (rad) from `thingdroid_right.xml`.
pub const Q_MIN: [f64; NUM_JOINTS] = [
    -0.0349, -1.6581, -0.1745, -0.1745, -0.3840, -0.0698, -0.1745, -0.1745, -1.1345, -0.0698,
    -0.1745, -0.1745, -1.3090, -0.0698, -0.1745, -0.1745, -1.3090, -0.0698, -0.1745, -0.1745,
];
use std::f64::consts::FRAC_PI_2;

pub const Q_MAX: [f64; NUM_JOINTS] = [
    1.6581, 1.6581, 1.3090, 1.3963, 1.3090, FRAC_PI_2, 1.3963, 1.3963, 1.1345, FRAC_PI_2, 1.3963,
    1.3963, 0.3840, FRAC_PI_2, 1.3963, 1.3963, 0.4363, FRAC_PI_2, 1.3963, 1.3963,
];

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

/// Virtual-spring overshoot margin (rad) beyond physical joint stops `[Q_MIN, Q_MAX]`.
///
/// OpMode 5 P-only control computes `duty = (q_target - q) * kp * error_gain`;
/// clamping `q_target` strictly to `[Q_MIN, Q_MAX]` zeroes out pushing/bracing torque
/// at joint stops. A 1.0 rad margin preserves full trained policy authority while
/// bounding pathological outputs.
pub const Q_TARGET_MARGIN_RAD: f64 = 1.0;

/// Clamp joint targets to physical joint limits plus virtual-spring margin.
pub fn clamp_joint_targets(targets: &mut [f64; NUM_JOINTS]) {
    for i in 0..NUM_JOINTS {
        targets[i] = targets[i].clamp(
            Q_MIN[i] - Q_TARGET_MARGIN_RAD,
            Q_MAX[i] + Q_TARGET_MARGIN_RAD,
        );
    }
}

/// Cosine similarity between current `projected_gravity` and the gait's upright target.
pub fn gravity_cos_sim(current: [f64; 3], gait: GaitMode) -> f64 {
    if !current.iter().all(|v| v.is_finite()) {
        return -1.0;
    }
    let tgt = target_projected_gravity(gait);
    let norm = (current[0] * current[0] + current[1] * current[1] + current[2] * current[2]).sqrt();
    if !norm.is_finite() || norm < 1e-8 {
        return -1.0;
    }
    (current[0] * tgt[0] + current[1] * tgt[1] + current[2] * tgt[2]) / norm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gravity_cos_sim_handles_valid_and_invalid_inputs() {
        for gait in GaitMode::ALL {
            let g = target_projected_gravity(gait);
            assert!((gravity_cos_sim(g, gait) - 1.0).abs() < 1e-5);
            assert!(
                (gravity_cos_sim([g[0] * 2.0, g[1] * 2.0, g[2] * 2.0], gait) - 1.0).abs() < 1e-5
            );
        }
        assert_eq!(gravity_cos_sim([0.0, 0.0, 0.0], GaitMode::Spider), -1.0);
        assert_eq!(
            gravity_cos_sim([f64::NAN, 0.0, -1.0], GaitMode::Spider),
            -1.0
        );
    }
}
