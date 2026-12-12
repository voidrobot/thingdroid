//! `thingdroid-hal-check`: Safe hardware alignment verification utility for Allegro Hand V6 Force.
//!
//! Auto-discovers the hand on local subnets by default (`host = "auto"`) and shares
//! [`RealHandHal`] / `[real_hand]` config so all checks validate the exact [`SensorFrame`]
//! consumed by `thingdroid-robotd`.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand, ValueEnum};
use thingdroid_control::config::RuntimeConfig;
use thingdroid_control::hal::{ActuatorCmd, RealHandHal, RobotHal};
use thingdroid_core::NUM_JOINTS;

const JOG_MAX_KP: u16 = 200;
const JOG_DEFAULT_CURRENT_MA: u16 = 200;
const JOG_MAX_CURRENT_A: f64 = 0.25; // 250 mA hard safety cap (default 200 mA)
const JOG_DEFAULT_DELTA_RAD: f64 = 0.30; // +17.2 deg (safe within all 20 XML limits, min upper=0.384)
const JOG_MAX_DELTA_RAD: f64 = 0.35;
const JOG_HOME_TICKS: usize = 75; // 1.50 s smooth ramp to 0.0 rad
const JOG_MOVE_TICKS: usize = 30; // 0.60 s move / return at 50 Hz
const JOG_HOLD_TICKS: usize = 15; // 0.30 s hold at target for visual check
const JOG_STALL_CHECK_TICK: usize = 15; // 300 ms stall watchdog
const JOG_STALL_MIN_MOVE_RAD: f64 = 0.03;
const IMU_GRAVITY_PASS_DEG: f64 = 10.0;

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
enum ImuPose {
    /// Hand placed flat palm-down on table (`projected_gravity_body ≈ [0, 0, -1]`).
    PalmDown,
    /// Wrist on table with middle finger pointing straight up (`projected_gravity_body ≈ [0, -1, 0]`).
    FingersUp,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// One-shot torque-OFF IMU orientation alignment check (`palm-down` or `fingers-up`).
    Imu {
        #[arg(value_enum)]
        pose: ImuPose,
    },
    /// Home all 20 joints to 0.0 rad, then sweep +0.30 rad (+17.2 deg) at 200 mA low torque.
    Jog {
        /// Optional single joint index `0..19` (omit to sweep all 20 joints sequentially).
        #[arg(long)]
        joint: Option<usize>,
        /// Positive target jog angle from 0.0 rad (clamped to ±0.35 rad, default +0.30 rad).
        #[arg(long, default_value_t = JOG_DEFAULT_DELTA_RAD)]
        delta_rad: f64,
        /// Phase current limit in mA (default 200 mA, hard-capped at 250 mA).
        #[arg(long, default_value_t = JOG_DEFAULT_CURRENT_MA)]
        current_ma: u16,
    },
    /// Torque-OFF live monitor for 20-DOF joints, IMU, and UDP RTT.
    Passive {
        /// Number of samples to print (0 = run until Ctrl-C).
        #[arg(long, default_value_t = 0)]
        samples: usize,
        /// Display rate in Hz.
        #[arg(long, default_value_t = 5)]
        hz: u32,
    },
}

#[derive(Debug, Parser)]
#[command(
    name = "thingdroid-hal-check",
    about = "Safe joint & IMU alignment verification utility for Allegro Hand V6 Force"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
    #[arg(
        long,
        global = true,
        default_value = "thingdroid/thingdroid_runtime/config/default.toml"
    )]
    config: PathBuf,
    /// Optional hand IP override (defaults to `auto` local subnet discovery).
    #[arg(long, global = true)]
    real_host: Option<String>,
    #[arg(long, global = true)]
    real_motion_port: Option<u16>,
    #[arg(long, global = true)]
    real_mgmt_port: Option<u16>,
    #[arg(long, global = true)]
    real_skip_mgmt_init: bool,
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

/// Choose a safe target within `JOINT_LIMITS_RAD[joint_idx]`, flipping sign if near upper bound.
fn choose_jog_target(joint_idx: usize, q0: f64, requested_delta: f64) -> f64 {
    let (lo, hi) = JOINT_LIMITS_RAD[joint_idx];
    let mag = requested_delta.abs().min(JOG_MAX_DELTA_RAD);
    let preferred = if requested_delta >= 0.0 { mag } else { -mag };
    let cand = q0 + preferred;
    if cand >= lo && cand <= hi {
        cand
    } else {
        (q0 - preferred).clamp(lo, hi)
    }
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

/// Spawn background E-Stop monitors (`Ctrl-C` signal + Enter key on stdin).
fn spawn_estop_monitors(estop: Arc<AtomicBool>, done: Arc<AtomicBool>) {
    let estop_sig = Arc::clone(&estop);
    let done_sig = Arc::clone(&done);
    std::thread::spawn(move || {
        if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            rt.block_on(async move {
                let ctrl_c = tokio::signal::ctrl_c();
                tokio::pin!(ctrl_c);
                loop {
                    tokio::select! {
                        _ = &mut ctrl_c => {
                            estop_sig.store(true, Ordering::Release);
                            break;
                        }
                        _ = tokio::time::sleep(Duration::from_millis(25)) => {
                            if done_sig.load(Ordering::Acquire) {
                                break;
                            }
                        }
                    }
                }
            });
        }
    });

    let estop_key = Arc::clone(&estop);
    std::thread::spawn(move || {
        let mut buf = String::new();
        if io::stdin().read_line(&mut buf).is_ok() {
            estop_key.store(true, Ordering::Release);
        }
    });
}

fn emergency_stop(hal: &mut RealHandHal) {
    let _ = hal.set_estop(true);
    let _ = hal.set_torque(false);
}

fn step_jog_50hz(
    hal: &mut RealHandHal,
    cmd: &ActuatorCmd,
) -> Result<thingdroid_core::hal::SensorFrame, thingdroid_core::hal::HalError> {
    let t0 = Instant::now();
    let res = hal.step(cmd);
    if let Some(rem) = Duration::from_millis(20).checked_sub(t0.elapsed()) {
        std::thread::sleep(rem);
    }
    res
}

fn run_imu_pose(hal: &mut RealHandHal, pose: ImuPose) -> Result<(), Box<dyn std::error::Error>> {
    hal.set_torque(false)?;

    let (pose_name, expected_vec, expected_axis) = match pose {
        ImuPose::PalmDown => (
            "palm-down (손바닥 바닥)",
            [0.0, 0.0, -1.0],
            SignedAxis {
                index: 2,
                positive: false,
            },
        ),
        ImuPose::FingersUp => (
            "fingers-up (손목 바닥, 중지 하늘)",
            [0.0, -1.0, 0.0],
            SignedAxis {
                index: 1,
                positive: false,
            },
        ),
    };

    const SAMPLES: usize = 20;
    let mut sum = [0.0; 3];
    for _ in 0..SAMPLES {
        let f = hal.read_passive_frame()?;
        for (acc, &g) in sum.iter_mut().zip(f.projected_gravity_body.iter()) {
            *acc += g;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    let avg = [
        sum[0] / SAMPLES as f64,
        sum[1] / SAMPLES as f64,
        sum[2] / SAMPLES as f64,
    ];
    let err_deg = angle_deg(avg, expected_vec);
    let obs = dominant_axis_and_sign(avg, 0.5);
    let pass = obs == Some(expected_axis) && err_deg <= IMU_GRAVITY_PASS_DEG;

    println!("Hand IP : {}", hal.resolved_host());
    println!("Pose    : {pose_name}");
    println!(
        "Gravity : [{:+.3}, {:+.3}, {:+.3}] (expected {}, observed {}, err={:.1} deg)",
        avg[0],
        avg[1],
        avg[2],
        expected_axis.label(),
        obs.map(SignedAxis::label).unwrap_or("NONE"),
        err_deg
    );
    if pass {
        println!("RESULT  : PASS");
        Ok(())
    } else {
        println!("RESULT  : FAIL (check `[real_hand].imu_axis_map` in config/default.toml)");
        Err(format!(
            "IMU pose check failed: expected {}, observed {}",
            expected_axis.label(),
            obs.map(SignedAxis::label).unwrap_or("NONE")
        )
        .into())
    }
}

fn run_jog(
    hal: &mut RealHandHal,
    single_joint: Option<usize>,
    requested_delta: f64,
    requested_current_ma: u16,
) -> Result<(), Box<dyn std::error::Error>> {
    let joints: Vec<usize> = match single_joint {
        Some(j) if j < NUM_JOINTS => vec![j],
        Some(j) => return Err(format!("invalid --joint {j}; expected 0..19").into()),
        None => (0..NUM_JOINTS).collect(),
    };

    let (kp, max_cur_a, delta) = sanitize_jog_params(
        JOG_MAX_KP,
        f64::from(requested_current_ma) / 1000.0,
        requested_delta,
    );
    let estop = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    spawn_estop_monitors(Arc::clone(&estop), Arc::clone(&done));

    println!(
        "=== AUTO JOG CHECK (ip={}, kp={kp}, current_limit={:.0} mA, delta={:+.2} rad, joints={}) ===",
        hal.resolved_host(),
        max_cur_a * 1000.0,
        delta,
        joints.len()
    );
    println!("E-STOP: Press Enter or Ctrl-C at any time for immediate torque-OFF.");
    println!("Step 1: Homing all 20 joints to 0.0 rad (flat palm zero pose)...");

    let init = hal.read_passive_frame()?;
    let q_init = init.joint_positions_rad;
    let zero_q = [0.0; NUM_JOINTS];

    // Phase 1: Smooth linear ramp from q_init -> 0.0 rad over 1.5 s
    for tick in 1..=JOG_HOME_TICKS {
        if estop.load(Ordering::Acquire) {
            emergency_stop(hal);
            done.store(true, Ordering::Release);
            return Err("E-STOP triggered during homing to 0.0 rad".into());
        }
        let alpha = tick as f64 / JOG_HOME_TICKS as f64;
        let mut ramp_q = [0.0; NUM_JOINTS];
        for (dst, &start) in ramp_q.iter_mut().zip(q_init.iter()) {
            *dst = start * (1.0 - alpha);
        }
        let cmd = ActuatorCmd {
            target_positions_rad: ramp_q,
            position_p_gain: kp,
            max_current_a: max_cur_a,
            torque_enabled: true,
        };
        if let Err(e) = step_jog_50hz(hal, &cmd) {
            emergency_stop(hal);
            done.store(true, Ordering::Release);
            return Err(format!("ABORTED during homing tick {tick}: {e}").into());
        }
    }

    // Hold at 0.0 rad briefly (0.3 s) so user can visually verify the zero pose
    let hold_zero_cmd = ActuatorCmd {
        target_positions_rad: zero_q,
        position_p_gain: kp,
        max_current_a: max_cur_a,
        torque_enabled: true,
    };
    let mut homed_q = zero_q;
    for _ in 0..JOG_HOLD_TICKS {
        if estop.load(Ordering::Acquire) {
            emergency_stop(hal);
            done.store(true, Ordering::Release);
            return Err("E-STOP triggered during zero-pose hold".into());
        }
        match step_jog_50hz(hal, &hold_zero_cmd) {
            Ok(f) => homed_q = f.joint_positions_rad,
            Err(e) => {
                emergency_stop(hal);
                done.store(true, Ordering::Release);
                return Err(format!("ABORTED during zero-pose hold: {e}").into());
            }
        }
    }
    let max_zero_err = homed_q.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    println!(
        "Homing complete (max |q - 0| = {:.3} rad = {:.1} deg). Starting joint sweep...\n",
        max_zero_err,
        max_zero_err.to_degrees()
    );

    // Phase 2: Sweep each joint from 0.0 rad -> +delta -> 0.0 rad
    let mut results: Vec<(usize, &'static str, f64, f64)> = Vec::with_capacity(joints.len());

    for &joint_idx in &joints {
        if estop.load(Ordering::Acquire) {
            emergency_stop(hal);
            done.store(true, Ordering::Release);
            return Err("E-STOP triggered by user".into());
        }

        let start_q = homed_q[joint_idx];
        let target_val = choose_jog_target(joint_idx, 0.0, delta);
        let eff_delta = target_val - start_q;
        println!(
            "[{:02}/{}] {:<18} 0.000 -> {:+.3} rad ({:+.1} deg)...",
            joint_idx + 1,
            NUM_JOINTS,
            JOINT_NAMES[joint_idx],
            target_val,
            target_val.to_degrees()
        );

        let mut moved_q = start_q;
        for tick in 1..=JOG_MOVE_TICKS {
            if estop.load(Ordering::Acquire) {
                emergency_stop(hal);
                done.store(true, Ordering::Release);
                return Err(format!("E-STOP triggered during joint [{joint_idx:02}]").into());
            }

            let alpha = tick as f64 / JOG_MOVE_TICKS as f64;
            let mut targets = zero_q;
            targets[joint_idx] = target_val * alpha;
            let move_cmd = ActuatorCmd {
                target_positions_rad: targets,
                position_p_gain: kp,
                max_current_a: max_cur_a,
                torque_enabled: true,
            };

            let frame = match step_jog_50hz(hal, &move_cmd) {
                Ok(f) => f,
                Err(e) => {
                    emergency_stop(hal);
                    done.store(true, Ordering::Release);
                    return Err(format!("ABORTED (HAL error) on joint [{joint_idx:02}]: {e}").into());
                }
            };
            moved_q = frame.joint_positions_rad[joint_idx];
            let progress = (moved_q - start_q) * eff_delta.signum();

            if eff_delta.abs() > 0.05 && progress < -0.03 {
                emergency_stop(hal);
                done.store(true, Ordering::Release);
                return Err(format!(
                    "FAIL [REVERSED] on joint [{joint_idx:02}] {}: moved opposite ({:+.4} rad)",
                    JOINT_NAMES[joint_idx],
                    moved_q - start_q
                )
                .into());
            }

            if tick == JOG_STALL_CHECK_TICK
                && eff_delta.abs() > 0.05
                && progress < JOG_STALL_MIN_MOVE_RAD
            {
                emergency_stop(hal);
                done.store(true, Ordering::Release);
                return Err(format!(
                    "FAIL [STALL] on joint [{joint_idx:02}] {}: moved only {:+.4} rad in 300 ms -> torque OFF",
                    JOINT_NAMES[joint_idx],
                    moved_q - start_q
                )
                .into());
            }
        }

        // Hold at target for 0.3 s
        let mut hold_targets = zero_q;
        hold_targets[joint_idx] = target_val;
        let hold_cmd = ActuatorCmd {
            target_positions_rad: hold_targets,
            position_p_gain: kp,
            max_current_a: max_cur_a,
            torque_enabled: true,
        };
        for _ in 0..JOG_HOLD_TICKS {
            if estop.load(Ordering::Acquire) {
                emergency_stop(hal);
                done.store(true, Ordering::Release);
                return Err(format!("E-STOP triggered during hold of joint [{joint_idx:02}]").into());
            }
            match step_jog_50hz(hal, &hold_cmd) {
                Ok(f) => moved_q = f.joint_positions_rad[joint_idx],
                Err(e) => {
                    emergency_stop(hal);
                    done.store(true, Ordering::Release);
                    return Err(format!("ABORTED during hold of joint [{joint_idx:02}]: {e}").into());
                }
            }
        }

        // Smooth return to 0.0 rad
        for tick in 1..=JOG_MOVE_TICKS {
            if estop.load(Ordering::Acquire) {
                emergency_stop(hal);
                done.store(true, Ordering::Release);
                return Err(format!("E-STOP triggered during return of joint [{joint_idx:02}]").into());
            }
            let alpha = 1.0 - (tick as f64 / JOG_MOVE_TICKS as f64);
            let mut targets = zero_q;
            targets[joint_idx] = target_val * alpha;
            let ret_cmd = ActuatorCmd {
                target_positions_rad: targets,
                position_p_gain: kp,
                max_current_a: max_cur_a,
                torque_enabled: true,
            };
            match step_jog_50hz(hal, &ret_cmd) {
                Ok(f) => homed_q = f.joint_positions_rad,
                Err(e) => {
                    emergency_stop(hal);
                    done.store(true, Ordering::Release);
                    return Err(format!("ABORTED on return of joint [{joint_idx:02}]: {e}").into());
                }
            }
        }

        println!(
            "  => [PASS] {:<18} reached={:+.3} rad ({:+.1} deg, cmd={:+.3} rad)",
            JOINT_NAMES[joint_idx],
            moved_q,
            moved_q.to_degrees(),
            target_val
        );
        results.push((joint_idx, JOINT_NAMES[joint_idx], target_val, moved_q));
    }

    hal.set_torque(false)?;
    done.store(true, Ordering::Release);
    println!(
        "\nJOG CHECK COMPLETE: {}/{} joints PASS (torque OFF).",
        results.len(),
        joints.len()
    );
    Ok(())
}

fn run_passive(hal: &mut RealHandHal, samples: usize, hz: u32) -> Result<(), Box<dyn std::error::Error>> {
    hal.set_torque(false)?;
    let period = Duration::from_secs_f64(1.0 / hz.max(1) as f64);
    let mut prev_q: Option<[f64; NUM_JOINTS]> = None;
    let mut count = 0usize;

    println!("=== PASSIVE MODE (ip={}, Torque FORCED OFF) ===", hal.resolved_host());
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
            "--- sample={} | RTT={} us | fault=0x{:08X} | grav=[{:+.3},{:+.3},{:+.3}] | gyro=[{:+.3},{:+.3},{:+.3}] rad/s ---",
            count + 1,
            rtt_us,
            frame.fault_flags,
            frame.projected_gravity_body[0],
            frame.projected_gravity_body[1],
            frame.projected_gravity_body[2],
            frame.imu_ang_vel_rad_s[0],
            frame.imu_ang_vel_rad_s[1],
            frame.imu_ang_vel_rad_s[2],
        );
        for i in 0..NUM_JOINTS {
            let q = frame.joint_positions_rad[i];
            let (lo, hi) = JOINT_LIMITS_RAD[i];
            let flag = if is_within_joint_limit(i, q) { "OK " } else { "OUT" };
            let mark = if moved_idx == Some(i) { " <--" } else { "" };
            println!(
                "  [{i:02}] {:<18} {:+.4} rad ({:+6.1} deg)  [{:+.2}, {:+.2}] [{flag}]{mark}",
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

    let result = match args.command {
        Command::Imu { pose } => run_imu_pose(&mut hal, pose),
        Command::Jog {
            joint,
            delta_rad,
            current_ma,
        } => run_jog(&mut hal, joint, delta_rad, current_ma),
        Command::Passive { samples, hz } => run_passive(&mut hal, samples, hz),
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
            dominant_axis_and_sign([0.01, -0.98, 0.02], 0.5),
            Some(SignedAxis {
                index: 1,
                positive: false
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
    fn jog_params_and_target_enforce_safety_caps_and_limits() {
        let (kp, cur, delta) = sanitize_jog_params(800, 1.0, 0.5);
        assert_eq!(kp, JOG_MAX_KP);
        assert!((cur - JOG_MAX_CURRENT_A).abs() < 1e-12);
        assert!((delta - JOG_MAX_DELTA_RAD).abs() < 1e-12);

        // All 20 joints must accept 0.0 -> +0.30 rad within XML limits
        for j in 0..NUM_JOINTS {
            let t = choose_jog_target(j, 0.0, JOG_DEFAULT_DELTA_RAD);
            assert!((t - JOG_DEFAULT_DELTA_RAD).abs() < 1e-12);
            assert!(is_within_joint_limit(j, t));
        }

        // Near upper limit -> flips direction inward
        let t = choose_jog_target(0, 1.65, 0.30);
        assert!(t < 1.65 && is_within_joint_limit(0, t));
    }
}
