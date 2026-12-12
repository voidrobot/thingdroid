//! Canonical 20-DOF stance joint positions, limits, and gravity vectors matching `thingdroid_rl`.

use crate::{LocomotionMode, NUM_JOINTS};

pub const LOCOMOTION_ACTION_SCALE: f64 = 0.5;
pub const RECOVERY_ACTION_SCALE: f64 = 1.5;
pub const GAIT_FREQ_HZ: f64 = 1.2;
pub const THING_GAIT_FREQ_HZ: f64 = 1.00;

pub fn gait_freq_hz(mode: LocomotionMode) -> f64 {
    match mode {
        LocomotionMode::Thing => THING_GAIT_FREQ_HZ,
        LocomotionMode::HermitCrab | LocomotionMode::Spider | LocomotionMode::Crab => GAIT_FREQ_HZ,
    }
}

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

/// `HERMIT_CRAB_HOME_FRAME` (narrow 84 mm high-arch differential-drive stance).
#[allow(clippy::approx_constant)]
pub const HERMIT_CRAB_Q: [f64; NUM_JOINTS] = [
    0.9993, -0.8428, 0.7071, 0.2876, -0.2088, 0.9679, 0.5882, 0.3135, -0.2738, 0.3532, 0.8248,
    0.6908, -0.5584, 0.4798, 0.8143, 0.6385, -0.4752, 1.1099, 0.5918, 0.2738,
];
pub const HERMIT_CRAB_GRAV: [f64; 3] = [0.104528, 0.404508, -0.908541];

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

/// `THING_HOME_FRAME` v3 (upright 159 mm evenly-spaced extended-finger stance — default).
pub const THING_Q: [f64; NUM_JOINTS] = [
    1.2384, -1.0480, 0.4510, 0.0277, 0.3475, 0.1929, 0.4869, 0.4306, 0.0321, 0.1500, 0.2202,
    0.1597, -0.2371, 0.1500, 0.3287, 0.4385, -0.4474, 0.3579, 0.4164, 0.2635,
];
pub const THING_GRAV: [f64; 3] = [0.023204, 0.505932, -0.862261];

/// Flat palm-down initial pose (all fingers spread at q = 0).
pub const FLAT_PALM_Q: [f64; NUM_JOINTS] = [0.0; NUM_JOINTS];

pub fn default_joint_pos(mode: LocomotionMode) -> &'static [f64; NUM_JOINTS] {
    match mode {
        LocomotionMode::HermitCrab => &HERMIT_CRAB_Q,
        LocomotionMode::Spider => &SPIDER_Q,
        LocomotionMode::Crab => &CRAB_Q,
        LocomotionMode::Thing => &THING_Q,
    }
}

pub fn target_projected_gravity(mode: LocomotionMode) -> [f64; 3] {
    match mode {
        LocomotionMode::HermitCrab => HERMIT_CRAB_GRAV,
        LocomotionMode::Spider => SPIDER_GRAV,
        LocomotionMode::Crab => CRAB_GRAV,
        LocomotionMode::Thing => THING_GRAV,
    }
}

/// Virtual-spring overshoot margin (rad) beyond physical joint stops `[Q_MIN, Q_MAX]`.
///
/// OpMode 5 P-only control computes `duty = (q_target - q) * kp * error_gain`;
/// clamping `q_target` strictly to `[Q_MIN, Q_MAX]` zeroes out pushing/bracing torque
/// at joint stops. A 0.50 rad margin retains >=70% of 0.40 A bracing torque at kp=110
/// while halving stopper overload risk compared to 1.0 rad.
pub const Q_TARGET_MARGIN_RAD: f64 = 0.50;

/// Clamp joint targets to physical joint limits plus virtual-spring margin.
pub fn clamp_joint_targets(targets: &mut [f64; NUM_JOINTS]) {
    for i in 0..NUM_JOINTS {
        targets[i] = targets[i].clamp(
            Q_MIN[i] - Q_TARGET_MARGIN_RAD,
            Q_MAX[i] + Q_TARGET_MARGIN_RAD,
        );
    }
}

/// Cosine similarity between current `projected_gravity` and the mode's upright target.
pub fn gravity_cos_sim(current: [f64; 3], mode: LocomotionMode) -> f64 {
    if !current.iter().all(|v| v.is_finite()) {
        return -1.0;
    }
    let tgt = target_projected_gravity(mode);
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
        for mode in LocomotionMode::ALL {
            let g = target_projected_gravity(mode);
            assert!((gravity_cos_sim(g, mode) - 1.0).abs() < 1e-5);
            assert!(
                (gravity_cos_sim([g[0] * 2.0, g[1] * 2.0, g[2] * 2.0], mode) - 1.0).abs() < 1e-5
            );
        }
        assert_eq!(
            gravity_cos_sim([0.0, 0.0, 0.0], LocomotionMode::Spider),
            -1.0
        );
        assert_eq!(
            gravity_cos_sim([f64::NAN, 0.0, -1.0], LocomotionMode::Spider),
            -1.0
        );
    }

    #[test]
    fn gravity_cos_sim_norm_boundary() {
        // Line 104 guard is `norm < 1e-8`: exact 1e-8 norm must compute cosine similarity,
        // whereas 0.5e-8 must return the fail-safe -1.0.
        let v_at_boundary: [f64; 3] = [0.0, 0.0, -1e-8];
        let actual_at_boundary = gravity_cos_sim(v_at_boundary, LocomotionMode::HermitCrab);
        assert!(
            (actual_at_boundary - 0.908541).abs() < 1e-5,
            "norm == 1e-8 should not trigger < 1e-8 guard, got {actual_at_boundary}"
        );

        let v_below: [f64; 3] = [0.0, 0.0, -0.5e-8];
        assert_eq!(gravity_cos_sim(v_below, LocomotionMode::HermitCrab), -1.0);
    }

    #[test]
    fn gait_freq_hz_matches_expected_per_mode() {
        assert_eq!(gait_freq_hz(LocomotionMode::HermitCrab), 1.2);
        assert_eq!(gait_freq_hz(LocomotionMode::Spider), 1.2);
        assert_eq!(gait_freq_hz(LocomotionMode::Crab), 1.2);
        assert_eq!(gait_freq_hz(LocomotionMode::Thing), THING_GAIT_FREQ_HZ);
    }

    #[test]
    fn clamp_joint_targets_respects_min_and_max_with_margin() {
        // Independent physical joint lower limits (rad) from thingdroid_right.xml.
        let expected_q_min: [f64; NUM_JOINTS] = [
            -0.0349, -1.6581, -0.1745, -0.1745, -0.3840, -0.0698, -0.1745, -0.1745, -1.1345,
            -0.0698, -0.1745, -0.1745, -1.3090, -0.0698, -0.1745, -0.1745, -1.3090, -0.0698,
            -0.1745, -0.1745,
        ];
        let mut targets = [-10.0; NUM_JOINTS];
        clamp_joint_targets(&mut targets);
        for i in 0..NUM_JOINTS {
            let expected_low = expected_q_min[i] - Q_TARGET_MARGIN_RAD;
            assert!(
                (targets[i] - expected_low).abs() < 1e-9,
                "joint {i}: got {}, expected {expected_low}",
                targets[i]
            );
        }

        let mut targets = [10.0; NUM_JOINTS];
        clamp_joint_targets(&mut targets);
        for i in 0..NUM_JOINTS {
            let expected_high = Q_MAX[i] + Q_TARGET_MARGIN_RAD;
            assert!(
                (targets[i] - expected_high).abs() < 1e-9,
                "joint {i}: got {}, expected {expected_high}",
                targets[i]
            );
        }

        let mut in_range = [0.0; NUM_JOINTS];
        clamp_joint_targets(&mut in_range);
        assert_eq!(in_range, [0.0; NUM_JOINTS]);
    }

    #[test]
    #[allow(clippy::approx_constant)]
    fn default_joint_pos_matches_modes_and_limits() {
        // Independent literal oracles matching thingdroid_rl canonical stances.
        let expected_hermit: [f64; NUM_JOINTS] = [
            0.9993, -0.8428, 0.7071, 0.2876, -0.2088, 0.9679, 0.5882, 0.3135, -0.2738, 0.3532,
            0.8248, 0.6908, -0.5584, 0.4798, 0.8143, 0.6385, -0.4752, 1.1099, 0.5918, 0.2738,
        ];
        let expected_spider: [f64; NUM_JOINTS] = [
            0.9891, -0.6498, 0.7315, 0.4631, 0.9960, 0.9368, 0.4866, 0.2661, -0.0122, 0.3657,
            0.7651, 0.6544, -0.7664, 0.5565, 0.7098, 0.5957, -1.2590, 0.9838, 0.5102, 0.3445,
        ];
        let expected_crab: [f64; NUM_JOINTS] = [
            0.4392, 0.0703, 0.7755, 0.2311, 1.2689, 0.5054, 0.4892, 0.3409, 0.7866, 0.3618,
            -0.1264, 0.3856, -1.1511, 0.3144, -0.1344, 0.4335, -1.2688, 0.3142, 0.2160, 0.4692,
        ];
        let expected_thing: [f64; NUM_JOINTS] = [
            1.2384, -1.0480, 0.4510, 0.0277, 0.3475, 0.1929, 0.4869, 0.4306, 0.0321, 0.1500,
            0.2202, 0.1597, -0.2371, 0.1500, 0.3287, 0.4385, -0.4474, 0.3579, 0.4164, 0.2635,
        ];

        assert_eq!(
            default_joint_pos(LocomotionMode::HermitCrab),
            &expected_hermit
        );
        assert_eq!(default_joint_pos(LocomotionMode::Spider), &expected_spider);
        assert_eq!(default_joint_pos(LocomotionMode::Crab), &expected_crab);
        assert_eq!(default_joint_pos(LocomotionMode::Thing), &expected_thing);

        for mode in LocomotionMode::ALL {
            let q = default_joint_pos(mode);
            for j in 0..NUM_JOINTS {
                assert!(q[j] >= Q_MIN[j] && q[j] <= Q_MAX[j]);
            }
            // All canonical target gravity vectors point downward in body z.
            assert!(target_projected_gravity(mode)[2] < -0.8);
        }
    }
}
