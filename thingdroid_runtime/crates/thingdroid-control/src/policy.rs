//! ONNX Runtime (`ort` load-dynamic) policy bank for 4 locomotion (71D) and 4 recovery (66D) policies.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ort::session::Session;
use ort::value::TensorRef;
use thingdroid_core::hal::SensorFrame;
use thingdroid_core::stance::{
    LOCOMOTION_ACTION_SCALE, RECOVERY_ACTION_SCALE, clamp_joint_targets, default_joint_pos,
};
use thingdroid_core::{LocomotionMode, NUM_JOINTS};
use thingdroid_ipc::CmdVel;
use thiserror::Error;

use crate::config::RuntimeConfig;

pub const LOCOMOTION_OBS_DIM: usize = 71;
pub const RECOVERY_OBS_DIM: usize = 66;

/// Standing gate matching `thingdroid_rl/tasks/locomotion/gait_clock.py::gait_phase_obs`.
const STANDING_LIN_THRESH: f64 = 0.02;
const STANDING_ANG_THRESH: f64 = 0.15;

static ORT_INIT: OnceLock<Result<(), String>> = OnceLock::new();

#[derive(Debug, Error)]
pub enum PolicyError {
    #[error("failed to initialize ONNX Runtime: {0}")]
    OrtInit(String),
    #[error("failed to load ONNX model {path}: {msg}")]
    Load { path: PathBuf, msg: String },
    #[error("ONNX inference failed: {0}")]
    Infer(String),
    #[error("non-finite action produced by policy")]
    NonFiniteAction,
}

fn find_ort_dylib(configured: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = configured
        && p.is_file()
    {
        return Some(p.to_path_buf());
    }
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    for sys_path in [
        "/usr/local/lib/libonnxruntime.so",
        "/usr/lib/libonnxruntime.so",
    ] {
        let pb = PathBuf::from(sys_path);
        if pb.is_file() {
            return Some(pb);
        }
    }
    // Scan known `thingdroid_rl/.venv` locations relative to workspace or crate dir.
    for dir in [
        "thingdroid/thingdroid_rl/.venv/lib/python3.12/site-packages/onnxruntime/capi",
        "../thingdroid_rl/.venv/lib/python3.12/site-packages/onnxruntime/capi",
        "../../../thingdroid_rl/.venv/lib/python3.12/site-packages/onnxruntime/capi",
    ] {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                if e.file_name()
                    .to_string_lossy()
                    .starts_with("libonnxruntime.so")
                {
                    return Some(e.path());
                }
            }
        }
    }
    None
}

pub fn ensure_ort_initialized(configured: Option<&Path>) -> Result<(), PolicyError> {
    let res = ORT_INIT.get_or_init(|| {
        let dylib = find_ort_dylib(configured).ok_or_else(|| {
            "libonnxruntime.so not found; set ort_dylib_path, ORT_DYLIB_PATH, or sync thingdroid_rl/.venv"
                .to_string()
        })?;
        ort::init_from(&dylib)
            .map_err(|e| format!("ort::init_from({}): {e}", dylib.display()))?
            .commit();
        Ok(())
    });
    res.clone().map_err(PolicyError::OrtInit)
}

/// Abstract policy evaluator so `StateMachine` can be unit-tested with or without ONNX files.
pub trait PolicyEvaluator: Send {
    fn infer_locomotion(
        &mut self,
        mode: LocomotionMode,
        sensors: &SensorFrame,
        last_action: &[f64; NUM_JOINTS],
        cmd_vel: CmdVel,
        phase_rad: f64,
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError>;

    fn infer_recovery(
        &mut self,
        mode: LocomotionMode,
        sensors: &SensorFrame,
        last_action: &[f64; NUM_JOINTS],
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError>;
}

/// Compute `(sin, cos)` gait phase with exact standing gate matching `thingdroid_rl`.
pub fn gait_phase_obs(cmd_vel: CmdVel, phase_rad: f64) -> (f64, f64) {
    let is_moving = cmd_vel.vx.hypot(cmd_vel.vy) > STANDING_LIN_THRESH
        || cmd_vel.wz.abs() > STANDING_ANG_THRESH;
    if is_moving {
        (phase_rad.sin(), phase_rad.cos())
    } else {
        (0.0, 1.0)
    }
}

fn fill_proprio_prefix(
    buf: &mut [f32],
    mode: LocomotionMode,
    sensors: &SensorFrame,
    last_action: &[f64; NUM_JOINTS],
) {
    let default_q = default_joint_pos(mode);
    // [0..3] base_ang_vel
    buf[0] = sensors.imu_ang_vel_rad_s[0] as f32;
    buf[1] = sensors.imu_ang_vel_rad_s[1] as f32;
    buf[2] = sensors.imu_ang_vel_rad_s[2] as f32;
    // [3..6] projected_gravity
    buf[3] = sensors.projected_gravity_body[0] as f32;
    buf[4] = sensors.projected_gravity_body[1] as f32;
    buf[5] = sensors.projected_gravity_body[2] as f32;
    // [6..26] joint_pos_rel
    for i in 0..NUM_JOINTS {
        buf[6 + i] = (sensors.joint_positions_rad[i] - default_q[i]) as f32;
    }
    // [26..46] joint_vel_rel
    for i in 0..NUM_JOINTS {
        buf[26 + i] = sensors.joint_velocities_rad_s[i] as f32;
    }
    // [46..66] last_action
    for i in 0..NUM_JOINTS {
        buf[46 + i] = last_action[i] as f32;
    }
}

pub fn build_locomotion_obs(
    buf: &mut [f32; LOCOMOTION_OBS_DIM],
    mode: LocomotionMode,
    sensors: &SensorFrame,
    last_action: &[f64; NUM_JOINTS],
    cmd_vel: CmdVel,
    phase_rad: f64,
) {
    fill_proprio_prefix(buf, mode, sensors, last_action);
    // [66..69] command (vx, vy, wz)
    buf[66] = cmd_vel.vx as f32;
    buf[67] = cmd_vel.vy as f32;
    buf[68] = cmd_vel.wz as f32;
    // [69..71] gait phase (sin, cos) with standing gate
    let (s, c) = gait_phase_obs(cmd_vel, phase_rad);
    buf[69] = s as f32;
    buf[70] = c as f32;
}

pub fn build_recovery_obs(
    buf: &mut [f32; RECOVERY_OBS_DIM],
    mode: LocomotionMode,
    sensors: &SensorFrame,
    last_action: &[f64; NUM_JOINTS],
) {
    fill_proprio_prefix(buf, mode, sensors, last_action);
}

pub fn scale_and_clamp_targets(
    default_q: &[f64; NUM_JOINTS],
    action: &[f64; NUM_JOINTS],
    scale: f64,
) -> [f64; NUM_JOINTS] {
    let mut targets = [0.0; NUM_JOINTS];
    for i in 0..NUM_JOINTS {
        targets[i] = default_q[i] + scale * action[i];
    }
    clamp_joint_targets(&mut targets);
    targets
}

/// Preloaded ONNX sessions for all 4 locomotion and 4 recovery policies.
pub struct OnnxPolicyBank {
    locomotion: HashMap<LocomotionMode, Session>,
    recovery: HashMap<LocomotionMode, Session>,
    loco_buf: [f32; LOCOMOTION_OBS_DIM],
    rec_buf: [f32; RECOVERY_OBS_DIM],
}

impl OnnxPolicyBank {
    pub fn load(cfg: &RuntimeConfig) -> Result<Self, PolicyError> {
        ensure_ort_initialized(cfg.ort_dylib_path.as_deref())?;
        let mut locomotion = HashMap::new();
        let mut recovery = HashMap::new();
        for mode in LocomotionMode::ALL {
            locomotion.insert(mode, load_session(&cfg.locomotion_onnx(mode))?);
            recovery.insert(mode, load_session(&cfg.recovery_onnx(mode))?);
        }
        Ok(Self {
            locomotion,
            recovery,
            loco_buf: [0.0; LOCOMOTION_OBS_DIM],
            rec_buf: [0.0; RECOVERY_OBS_DIM],
        })
    }

    fn run_session(session: &mut Session, obs: &[f32]) -> Result<[f64; NUM_JOINTS], PolicyError> {
        let input = TensorRef::from_array_view(([1usize, obs.len()], obs))
            .map_err(|e| PolicyError::Infer(e.to_string()))?;
        let outputs = session
            .run(ort::inputs![input])
            .map_err(|e| PolicyError::Infer(e.to_string()))?;
        let (_, slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| PolicyError::Infer(e.to_string()))?;
        if slice.len() != NUM_JOINTS {
            return Err(PolicyError::Infer(format!(
                "expected exactly {NUM_JOINTS} action outputs, got {}",
                slice.len()
            )));
        }
        let mut act = [0.0f64; NUM_JOINTS];
        for i in 0..NUM_JOINTS {
            let v = slice[i] as f64;
            if !v.is_finite() {
                return Err(PolicyError::NonFiniteAction);
            }
            act[i] = v;
        }
        Ok(act)
    }
}

fn load_session(path: &Path) -> Result<Session, PolicyError> {
    Session::builder()
        .and_then(|b| b.with_intra_threads(1))
        .and_then(|b| b.commit_from_file(path))
        .map_err(|e| PolicyError::Load {
            path: path.to_path_buf(),
            msg: e.to_string(),
        })
}

impl PolicyEvaluator for OnnxPolicyBank {
    fn infer_locomotion(
        &mut self,
        mode: LocomotionMode,
        sensors: &SensorFrame,
        last_action: &[f64; NUM_JOINTS],
        cmd_vel: CmdVel,
        phase_rad: f64,
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError> {
        build_locomotion_obs(
            &mut self.loco_buf,
            mode,
            sensors,
            last_action,
            cmd_vel,
            phase_rad,
        );
        let session = self.locomotion.get_mut(&mode).ok_or_else(|| {
            PolicyError::Infer(format!("missing locomotion session for {mode:?}"))
        })?;
        let action = Self::run_session(session, &self.loco_buf)?;
        let targets =
            scale_and_clamp_targets(default_joint_pos(mode), &action, LOCOMOTION_ACTION_SCALE);
        Ok((action, targets))
    }

    fn infer_recovery(
        &mut self,
        mode: LocomotionMode,
        sensors: &SensorFrame,
        last_action: &[f64; NUM_JOINTS],
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError> {
        build_recovery_obs(&mut self.rec_buf, mode, sensors, last_action);
        let session = self
            .recovery
            .get_mut(&mode)
            .ok_or_else(|| PolicyError::Infer(format!("missing recovery session for {mode:?}")))?;
        let action = Self::run_session(session, &self.rec_buf)?;
        let targets =
            scale_and_clamp_targets(default_joint_pos(mode), &action, RECOVERY_ACTION_SCALE);
        Ok((action, targets))
    }
}

/// Zero-action dummy policy evaluator for pure FSM unit tests.
#[derive(Debug, Default)]
pub struct ZeroPolicyEvaluator;

impl PolicyEvaluator for ZeroPolicyEvaluator {
    fn infer_locomotion(
        &mut self,
        mode: LocomotionMode,
        _sensors: &SensorFrame,
        _last_action: &[f64; NUM_JOINTS],
        _cmd_vel: CmdVel,
        _phase_rad: f64,
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError> {
        Ok(([0.0; NUM_JOINTS], *default_joint_pos(mode)))
    }

    fn infer_recovery(
        &mut self,
        mode: LocomotionMode,
        _sensors: &SensorFrame,
        _last_action: &[f64; NUM_JOINTS],
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError> {
        Ok(([0.0; NUM_JOINTS], *default_joint_pos(mode)))
    }
}

#[cfg(test)]
mod tests {
    use thingdroid_core::stance::{
        FLAT_PALM_Q, Q_MAX, Q_MIN, Q_TARGET_MARGIN_RAD, target_projected_gravity,
    };

    use super::*;

    #[test]
    fn observation_packing_standing_gate_and_joint_clamping() {
        let sensors = SensorFrame {
            joint_positions_rad: FLAT_PALM_Q,
            joint_velocities_rad_s: [0.25; NUM_JOINTS],
            imu_ang_vel_rad_s: [0.1, -0.2, 0.3],
            projected_gravity_body: target_projected_gravity(LocomotionMode::Spider),
            fault_flags: 0,
        };
        let last_act = [0.5; NUM_JOINTS];
        let mut loco = [0.0f32; LOCOMOTION_OBS_DIM];

        // Standing command -> gait phase must be fixed at [0.0, 1.0].
        build_locomotion_obs(
            &mut loco,
            LocomotionMode::Spider,
            &sensors,
            &last_act,
            CmdVel::default(),
            1.23,
        );
        assert_eq!(loco[69], 0.0);
        assert_eq!(loco[70], 1.0);
        assert!((loco[0] - 0.1).abs() < 1e-6);
        assert!((loco[26] - 0.25).abs() < 1e-6);
        assert!((loco[46] - 0.5).abs() < 1e-6);

        // Moving command -> gait phase uses (sin, cos).
        let moving = CmdVel {
            vx: 0.0,
            vy: 0.1,
            wz: 0.0,
            seq: 1,
        };
        build_locomotion_obs(
            &mut loco,
            LocomotionMode::Spider,
            &sensors,
            &last_act,
            moving,
            1.23,
        );
        assert!((loco[69] - 1.23_f32.sin()).abs() < 1e-5);
        assert!((loco[70] - 1.23_f32.cos()).abs() < 1e-5);

        // Extreme actions must clamp to canonical [Q_MIN - margin, Q_MAX + margin].
        let extreme_hi = [100.0; NUM_JOINTS];
        let clamped_hi =
            scale_and_clamp_targets(default_joint_pos(LocomotionMode::Spider), &extreme_hi, 0.5);
        for i in 0..NUM_JOINTS {
            assert!((clamped_hi[i] - (Q_MAX[i] + Q_TARGET_MARGIN_RAD)).abs() < 1e-9);
        }
        let extreme_lo = [-100.0; NUM_JOINTS];
        let clamped_lo =
            scale_and_clamp_targets(default_joint_pos(LocomotionMode::Spider), &extreme_lo, 0.5);
        for i in 0..NUM_JOINTS {
            assert!((clamped_lo[i] - (Q_MIN[i] - Q_TARGET_MARGIN_RAD)).abs() < 1e-9);
        }
    }

    #[test]
    fn onnx_policy_bank_infers_all_8_stage1_checkpoints() {
        let cfg_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/default.toml");
        let cfg = RuntimeConfig::load(&cfg_path).expect("load default.toml");
        let mut bank = OnnxPolicyBank::load(&cfg).expect("load all 8 ONNX models");

        for mode in LocomotionMode::ALL {
            let s = SensorFrame {
                joint_positions_rad: FLAT_PALM_Q,
                joint_velocities_rad_s: [0.0; NUM_JOINTS],
                imu_ang_vel_rad_s: [0.0; 3],
                projected_gravity_body: target_projected_gravity(mode),
                fault_flags: 0,
            };
            let cmd = CmdVel {
                vx: 0.0,
                vy: 0.1,
                wz: 0.0,
                seq: 1,
            };
            let (act_l, tgt_l) = bank
                .infer_locomotion(mode, &s, &[0.0; NUM_JOINTS], cmd, 0.5)
                .expect("locomotion inference");
            assert!(act_l.iter().all(|v| v.is_finite()));
            for i in 0..NUM_JOINTS {
                assert!(
                    tgt_l[i] >= Q_MIN[i] - Q_TARGET_MARGIN_RAD
                        && tgt_l[i] <= Q_MAX[i] + Q_TARGET_MARGIN_RAD
                );
            }

            let (act_r, tgt_r) = bank
                .infer_recovery(mode, &s, &[0.0; NUM_JOINTS])
                .expect("recovery inference");
            assert!(act_r.iter().all(|v| v.is_finite()));
            for i in 0..NUM_JOINTS {
                assert!(
                    tgt_r[i] >= Q_MIN[i] - Q_TARGET_MARGIN_RAD
                        && tgt_r[i] <= Q_MAX[i] + Q_TARGET_MARGIN_RAD
                );
            }
        }
    }
}
