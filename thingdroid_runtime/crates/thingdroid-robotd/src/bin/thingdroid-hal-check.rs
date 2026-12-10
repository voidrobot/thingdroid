//! `thingdroid-hal-check`: Safe hardware alignment verification utility for Allegro Hand V6 Force.
//!
//! Shares [`RealHandHal`] and [`RealHandConfig`] (`[real_hand]` in `default.toml`) so all checks
//! validate the exact [`SensorFrame`] consumed by `thingdroid-robotd`.

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use thingdroid_control::config::RuntimeConfig;
use thingdroid_control::hal::{ActuatorCmd, RealHandHal, RobotHal};
use thingdroid_core::NUM_JOINTS;

const JOG_MAX_KP: u16 = 200;
const JOG_MAX_CURRENT_A: f64 = 0.15;
const JOG_MAX_DELTA_RAD: f64 = 0.10;
const IMU_GRAVITY_PASS_DEG: f64 = 10.0;
const GYRO_MIN_PEAK_RAD_S: f64 = 0.25;

/// Canonical 20-DOF joint names matching `thingdroid_right.xml`.
const JOINT_NAMES: [&str; NUM_JOINTS] = [
    "thumb_0 (joint00)",
    "thumb_1 (joint01)",
    "thumb_2 (joint02)",
    "thumb_3 (joint03)",
    "index_0 (joint10)",
    "index_1 (joint11)",
    "index_2 (joint12)",
    "index_3 (joint13)",
    "middle_0 (joint20)",
    "middle_1 (joint21)",
    "middle_2 (joint22)",
    "middle_3 (joint23)",
    "ring_0 (joint30)",
    "ring_1 (joint31)",
    "ring_2 (joint32)",
    "ring_3 (joint33)",
    "pinky_0 (joint40)",
    "pinky_1 (joint41)",
    "pinky_2 (joint42)",
    "pinky_3 (joint43)",
];

/// Joint angle limits `(min_rad, max_rad)` from `thingdroid_right.xml`.
const JOINT_LIMITS_RAD: [(f64, f64); NUM_JOINTS] = [
    (-0.034_906_6, 1.658_06),
    (-1.658_06, 1.658_06),
    (-0.174_533, 1.309),
    (-0.174_533, 1.396_26),
    (-0.383_972, 1.309),
    (-0.069_813_2, std::f64::consts::FRAC_PI_2),
    (-0.174_533, 1.396_26),
    (-0.174_533, 1.396_26),
    (-1.134_46, 1.134_46),
    (-0.069_813_2, std::f64::consts::FRAC_PI_2),
    (-0.174_533, 1.396_26),
    (-0.174_533, 1.396_26),
    (-1.309, 0.383_972),
    (-0.069_813_2, std::f64::consts::FRAC_PI_2),
    (-0.174_533, 1.396_26),
    (-0.174_533, 1.396_26),
    (-1.309, 0.436_332),
    (-0.069_813_2, std::f64::consts::FRAC_PI_2),
    (-0.174_533, 1.396_26),
    (-0.174_533, 1.396_26),
];

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CheckMode {
    /// Torque-OFF live monitor for 20-DOF joint mapping, range, IMU, and UDP RTT.
    Passive,
    /// Torque-OFF guided IMU axis permutation & sign check (3 static poses + 3 gyro rotations).
    Imu,
    /// Single-joint ultra-low-torque micro-jog (requires `--allow-torque` and `--jog-joint`).
    Jog,
}

#[derive(Debug, Parser)]
#[command(
    name = "thingdroid-hal-check",
    about = "Safe joint & IMU alignment verification utility for Allegro Hand V6 Force"
)]
struct Args {
    #[arg(long, value_enum, default_value = "passive")]
    mode: CheckMode,
    #[arg(
        long,
        default_value = "thingdroid/thingdroid_runtime/config/default.toml"
    )]
    config: PathBuf,
    #[arg(long)]
    real_host: Option<String>,
    #[arg(long)]
    real_motion_port: Option<u16>,
    #[arg(long)]
    real_mgmt_port: Option<u16>,
    #[arg(long)]
    real_skip_mgmt_init: bool,
    /// Number of samples in passive mode (0 = run until Ctrl-C).
    #[arg(long, default_value_t = 0)]
    samples: usize,
    /// Display rate in Hz for passive mode.
    #[arg(long, default_value_t = 5)]
    hz: u32,
    /// Target joint index `0..19` for `--mode jog`.
    #[arg(long)]
    jog_joint: Option<usize>,
    /// Jog offset in radians (clamped to ±0.10 rad).
    #[arg(long, default_value_t = 0.08)]
    jog_delta_rad: f64,
    /// Required explicit safety opt-in to enable low-torque actuation in `--mode jog`.
    #[arg(long)]
    allow_torque: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SignedAxis {
    index: usize,
    positive: bool,
}

impl SignedAxis {
    fn label(self) -> &'static str {
        match (self.index, self.positive) {
            (0, true) => "+X",
            (0, false) => "-X",
            (1, true) => "+Y",
            (1, false) => "-Y",
            (2, true) => "+Z",
            (2, false) => "-Z",
            _ => "?",
        }
    }
}

/// Return the dominant axis and sign if its magnitude exceeds `min_abs`.
fn dominant_axis_and_sign(v: [f64; 3], min_abs: f64) -> Option<SignedAxis> {
    let mut best_idx = 0usize;
    let mut best_abs = v[0].abs();
    for (i, &val) in v.iter().enumerate().skip(1) {
        if val.abs() > best_abs {
            best_abs = val.abs();
            best_idx = i;
        }
    }
    if !best_abs.is_finite() || best_abs < min_abs {
        return None;
    }
    Some(SignedAxis {
        index: best_idx,
        positive: v[best_idx] >= 0.0,
    })
}

fn is_within_joint_limit(joint_idx: usize, rad: f64) -> bool {
    if joint_idx >= NUM_JOINTS || !rad.is_finite() {
        return false;
    }
    let (lo, hi) = JOINT_LIMITS_RAD[joint_idx];
    rad >= lo && rad <= hi
}

fn sanitize_jog_params(kp: u16, max_current_a: f64, delta_rad: f64) -> (u16, f64, f64) {
    let safe_kp = kp.min(JOG_MAX_KP);
    let safe_cur = if max_current_a.is_finite() {
        max_current_a.clamp(0.0, JOG_MAX_CURRENT_A)
    } else {
        0.0
    };
    let safe_delta = if delta_rad.is_finite() {
        delta_rad.clamp(-JOG_MAX_DELTA_RAD, JOG_MAX_DELTA_RAD)
    } else {
        0.0
    };
    (safe_kp, safe_cur, safe_delta)
}

fn angle_deg(a: [f64; 3], b: [f64; 3]) -> f64 {
    let na = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let nb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    if na < 1e-9 || nb < 1e-9 {
        return 180.0;
    }
    let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb);
    dot.clamp(-1.0, 1.0).acos().to_degrees()
}

fn wait_for_enter(prompt: &str) -> io::Result<()> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(())
}

fn run_passive(hal: &mut RealHandHal, samples: usize, hz: u32) -> Result<(), Box<dyn std::error::Error>> {
    hal.set_torque(false)?;
    let period = Duration::from_secs_f64(1.0 / hz.max(1) as f64);
    let mut prev_q: Option<[f64; NUM_JOINTS]> = None;
    let mut count = 0usize;

    println!("=== PASSIVE MODE (Torque FORCED OFF) ===");
    println!("Move one finger joint at a time to verify index, sign, and XML jnt_range.");
    println!("Press Ctrl-C to exit.\n");

    loop {
        let t0 = Instant::now();
        let frame = hal.read_passive_frame()?;
        let rtt_us = hal.last_rtt_us();

        let mut moved_idx = None;
        let mut max_delta = 0.03_f64;
        if let Some(pq) = prev_q {
            for (i, (&cur, &prev)) in frame.joint_positions_rad.iter().zip(pq.iter()).enumerate() {
                let d = (cur - prev).abs();
                if d > max_delta {
                    max_delta = d;
                    moved_idx = Some(i);
                }
            }
        }
        prev_q = Some(frame.joint_positions_rad);

        println!(
            "--- sample={} | RTT={} us | fault=0x{:08X} ---",
            count + 1,
            rtt_us,
            frame.fault_flags
        );
        println!(
            "IMU grav_body=[{:+.3}, {:+.3}, {:+.3}]  gyro_rad_s=[{:+.3}, {:+.3}, {:+.3}]",
            frame.projected_gravity_body[0],
            frame.projected_gravity_body[1],
            frame.projected_gravity_body[2],
            frame.imu_ang_vel_rad_s[0],
            frame.imu_ang_vel_rad_s[1],
            frame.imu_ang_vel_rad_s[2],
        );
        if let Some(idx) = moved_idx {
            println!(
                "ACTIVE JOINT: [{idx:02}] {}  q={:+.3} rad ({:+.1} deg)",
                JOINT_NAMES[idx],
                frame.joint_positions_rad[idx],
                frame.joint_positions_rad[idx].to_degrees()
            );
        }
        for i in 0..NUM_JOINTS {
            let q = frame.joint_positions_rad[i];
            let (lo, hi) = JOINT_LIMITS_RAD[i];
            let flag = if is_within_joint_limit(i, q) { "OK " } else { "OUT" };
            let mark = if moved_idx == Some(i) { " <--" } else { "" };
            println!(
                "  [{i:02}] {:<18} {:+.4} rad ({:+6.1} deg)  range=[{:+.2}, {:+.2}] [{flag}]{mark}",
                JOINT_NAMES[i],
                q,
                q.to_degrees(),
                lo,
                hi
            );
        }
        println!();

        count += 1;
        if samples > 0 && count >= samples {
            break;
        }
        if let Some(rem) = period.checked_sub(t0.elapsed()) {
            std::thread::sleep(rem);
        }
    }
    Ok(())
}

fn run_imu_check(hal: &mut RealHandHal) -> Result<(), Box<dyn std::error::Error>> {
    hal.set_torque(false)?;
    println!("=== IMU AXIS & SIGN CHECK (Torque FORCED OFF) ===");
    println!("Canonical thingdroid_right.xml root_body/imu axes:");
    println!("  +X = pinky side   | -X = thumb side");
    println!("  +Y = fingertips   | -Y = wrist");
    println!("  +Z = back of hand | -Z = palm\n");

    let static_poses: [(&str, [f64; 3], SignedAxis); 3] = [
        (
            "Pose 1/3: Place hand FLAT PALM-DOWN on table",
            [0.0, 0.0, -1.0],
            SignedAxis {
                index: 2,
                positive: false,
            },
        ),
        (
            "Pose 2/3: Point FINGERTIPS straight DOWN",
            [0.0, 1.0, 0.0],
            SignedAxis {
                index: 1,
                positive: true,
            },
        ),
        (
            "Pose 3/3: Point PINKY SIDE straight DOWN",
            [1.0, 0.0, 0.0],
            SignedAxis {
                index: 0,
                positive: true,
            },
        ),
    ];

    let mut all_pass = true;
    for (desc, expected_vec, expected_axis) in static_poses {
        wait_for_enter(&format!("{desc}, then press Enter... "))?;
        let mut sum = [0.0; 3];
        const N: usize = 20;
        for _ in 0..N {
            let f = hal.read_passive_frame()?;
            for (acc, &g) in sum.iter_mut().zip(f.projected_gravity_body.iter()) {
                *acc += g;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let avg = [sum[0] / N as f64, sum[1] / N as f64, sum[2] / N as f64];
        let err_deg = angle_deg(avg, expected_vec);
        let obs = dominant_axis_and_sign(avg, 0.5);
        let pass = obs == Some(expected_axis) && err_deg <= IMU_GRAVITY_PASS_DEG;
        if !pass {
            all_pass = false;
        }
        println!(
            "  => [{}] grav_body=[{:+.3}, {:+.3}, {:+.3}] | expected {} vs observed {} | angle_err={:.1} deg\n",
            if pass { "PASS" } else { "FAIL" },
            avg[0],
            avg[1],
            avg[2],
            expected_axis.label(),
            obs.map(SignedAxis::label).unwrap_or("NONE"),
            err_deg
        );
    }

    let gyro_checks: [(&str, SignedAxis); 3] = [
        (
            "Gyro 1/3: Pitch FINGERTIPS UP toward back of hand (+X right-hand rule)",
            SignedAxis {
                index: 0,
                positive: true,
            },
        ),
        (
            "Gyro 2/3: Roll THUMB UP / PINKY DOWN (+Y right-hand rule)",
            SignedAxis {
                index: 1,
                positive: true,
            },
        ),
        (
            "Gyro 3/3: Yaw COUNTER-CLOCKWISE viewed from above (+Z right-hand rule)",
            SignedAxis {
                index: 2,
                positive: true,
            },
        ),
    ];

    for (desc, expected_axis) in gyro_checks {
        wait_for_enter(&format!(
            "{desc}. Press Enter and rotate smoothly over 2 seconds... "
        ))?;
        let start = Instant::now();
        let mut peak = [0.0; 3];
        let mut peak_norm = 0.0;
        while start.elapsed() < Duration::from_secs(2) {
            let f = hal.read_passive_frame()?;
            let g = f.imu_ang_vel_rad_s;
            let norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            if norm > peak_norm {
                peak_norm = norm;
                peak = g;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let obs = dominant_axis_and_sign(peak, GYRO_MIN_PEAK_RAD_S);
        let pass = obs == Some(expected_axis);
        if !pass {
            all_pass = false;
        }
        println!(
            "  => [{}] peak_gyro=[{:+.3}, {:+.3}, {:+.3}] rad/s | expected {} vs observed {}\n",
            if pass { "PASS" } else { "FAIL" },
            peak[0],
            peak[1],
            peak[2],
            expected_axis.label(),
            obs.map(SignedAxis::label).unwrap_or("NONE"),
        );
    }

    if all_pass {
        println!("IMU AXIS CHECK: ALL PASS");
    } else {
        println!(
            "IMU AXIS CHECK: MISMATCH DETECTED -> update `[real_hand].imu_axis_map` in config/default.toml and re-run."
        );
    }
    Ok(())
}

fn run_jog(
    hal: &mut RealHandHal,
    joint_idx: usize,
    requested_delta: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    if joint_idx >= NUM_JOINTS {
        return Err(format!("invalid --jog-joint {joint_idx}; expected 0..19").into());
    }
    let (kp, max_cur_a, delta) = sanitize_jog_params(JOG_MAX_KP, JOG_MAX_CURRENT_A, requested_delta);
    let init = hal.read_passive_frame()?;
    let q0 = init.joint_positions_rad;
    let (lo, hi) = JOINT_LIMITS_RAD[joint_idx];
    let target_val = (q0[joint_idx] + delta).clamp(lo, hi);
    let effective_delta = target_val - q0[joint_idx];

    println!("=== SINGLE-JOINT JOG (kp={kp}, max_current={max_cur_a:.2} A) ===");
    println!(
        "Joint [{joint_idx:02}] {}: q0={:+.4} rad -> target={:+.4} rad (delta={:+.4} rad)",
        JOINT_NAMES[joint_idx], q0[joint_idx], target_val, effective_delta
    );
    println!("Ensure the hand is suspended clear of all obstacles.");
    wait_for_enter("Press Enter to begin micro-jog... ")?;

    let mut targets = q0;
    targets[joint_idx] = target_val;
    let move_cmd = ActuatorCmd {
        target_positions_rad: targets,
        position_p_gain: kp,
        max_current_a: max_cur_a,
        torque_enabled: true,
    };

    let mut moved_q = q0[joint_idx];
    for tick in 0..25 {
        match hal.step(&move_cmd) {
            Ok(f) => {
                moved_q = f.joint_positions_rad[joint_idx];
                // Abort if joint diverges strongly in the opposite direction
                if effective_delta.abs() > 0.02
                    && (moved_q - q0[joint_idx]) * effective_delta < -0.04 * effective_delta.abs()
                {
                    let _ = hal.set_torque(false);
                    return Err(format!(
                        "ABORTED on tick {tick}: joint moved opposite to command (q0={:.4}, q={:.4}, target={:.4})",
                        q0[joint_idx], moved_q, target_val
                    )
                    .into());
                }
            }
            Err(e) => {
                let _ = hal.set_torque(false);
                return Err(format!("ABORTED on tick {tick}: {e}").into());
            }
        }
    }

    let ret_cmd = ActuatorCmd {
        target_positions_rad: q0,
        position_p_gain: kp,
        max_current_a: max_cur_a,
        torque_enabled: true,
    };
    let mut final_q = moved_q;
    for _ in 0..25 {
        match hal.step(&ret_cmd) {
            Ok(f) => final_q = f.joint_positions_rad[joint_idx],
            Err(e) => {
                let _ = hal.set_torque(false);
                return Err(format!("ABORTED during return: {e}").into());
            }
        }
    }

    hal.set_torque(false)?;
    println!(
        "JOG COMPLETE (torque OFF): q0={:+.4} -> moved={:+.4} -> returned={:+.4} rad",
        q0[joint_idx], moved_q, final_q
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .init();

    let args = Args::parse();

    if !RealHandHal::is_supported() {
        eprintln!(
            "thingdroid-hal-check: simulation-only build (ah-v6-sdk >= 0.3.0 was not installed at build time)."
        );
        return Err("RealHandHal unavailable in simulation-only build".into());
    }

    if matches!(args.mode, CheckMode::Jog) {
        if !args.allow_torque {
            return Err("--mode jog requires explicit --allow-torque opt-in".into());
        }
        if args.jog_joint.is_none() {
            return Err("--mode jog requires --jog-joint <0..19>".into());
        }
    }

    let cfg = RuntimeConfig::load(&args.config)?;
    let mut real_cfg = cfg.real_hand;
    real_cfg.initial_kp = cfg.kp;
    real_cfg.control_hz = cfg.control_hz;
    if let Some(host) = args.real_host {
        real_cfg.host = host;
    }
    if let Some(port) = args.real_motion_port {
        real_cfg.motion_port = port;
    }
    if let Some(port) = args.real_mgmt_port {
        real_cfg.mgmt_port = port;
    }
    if args.real_skip_mgmt_init {
        real_cfg.skip_mgmt_init = true;
    }

    let mut hal = RealHandHal::from_config(real_cfg);
    hal.hello()?;

    let result = match args.mode {
        CheckMode::Passive => run_passive(&mut hal, args.samples, args.hz),
        CheckMode::Imu => run_imu_check(&mut hal),
        CheckMode::Jog => run_jog(&mut hal, args.jog_joint.unwrap(), args.jog_delta_rad),
    };
    let _ = hal.set_torque(false);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dominant_axis_detects_signed_axes_and_rejects_weak_signal() {
        assert_eq!(
            dominant_axis_and_sign([0.02, -0.01, -0.99], 0.5),
            Some(SignedAxis {
                index: 2,
                positive: false
            })
        );
        assert_eq!(
            dominant_axis_and_sign([0.95, 0.1, 0.0], 0.5),
            Some(SignedAxis {
                index: 0,
                positive: true
            })
        );
        assert_eq!(dominant_axis_and_sign([0.1, -0.2, 0.15], 0.5), None);
    }

    #[test]
    fn joint_limit_boundary_checks_match_xml() {
        assert!(is_within_joint_limit(0, 0.0));
        assert!(is_within_joint_limit(0, 1.65));
        assert!(!is_within_joint_limit(0, -0.10));
        assert!(!is_within_joint_limit(20, 0.0));
        assert!(!is_within_joint_limit(5, f64::NAN));
    }

    #[test]
    fn jog_params_enforce_strict_safety_caps() {
        let (kp, cur, delta) = sanitize_jog_params(800, 1.0, 0.5);
        assert_eq!(kp, JOG_MAX_KP);
        assert!((cur - JOG_MAX_CURRENT_A).abs() < 1e-12);
        assert!((delta - JOG_MAX_DELTA_RAD).abs() < 1e-12);

        let (kp2, cur2, delta2) = sanitize_jog_params(120, -0.5, -0.5);
        assert_eq!(kp2, 120);
        assert_eq!(cur2, 0.0);
        assert!((delta2 + JOG_MAX_DELTA_RAD).abs() < 1e-12);
    }
}
