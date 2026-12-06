//! ONNX Runtime (`ort` load-dynamic) policy bank for 3 locomotion (71D) and 3 recovery (66D) policies.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ort::session::Session;
use ort::value::TensorRef;
use thingdroid_ipc::{GaitMode, NUM_JOINTS};
use thiserror::Error;

use crate::config::RuntimeConfig;
use crate::hal::SensorFrame;
use crate::stance::{LOCOMOTION_ACTION_SCALE, RECOVERY_ACTION_SCALE, default_joint_pos};

pub const LOCOMOTION_OBS_DIM: usize = 71;
pub const RECOVERY_OBS_DIM: usize = 66;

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

fn find_ort_dylib() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let candidates = [
        "thingdroid/thingdroid_rl/.venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0",
        "../thingdroid_rl/.venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0",
        "/usr/local/lib/libonnxruntime.so",
        "/usr/lib/libonnxruntime.so",
    ];
    for c in candidates {
        let pb = PathBuf::from(c);
        if pb.is_file() {
            return Some(pb);
        }
    }
    // Also scan the venv capi directory for any `libonnxruntime.so*` version.
    for dir in [
        "thingdroid/thingdroid_rl/.venv/lib/python3.12/site-packages/onnxruntime/capi",
        "../thingdroid_rl/.venv/lib/python3.12/site-packages/onnxruntime/capi",
        "../../../thingdroid_rl/.venv/lib/python3.12/site-packages/onnxruntime/capi",
    ] {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let name = e.file_name();
                if name.to_string_lossy().starts_with("libonnxruntime.so") {
                    return Some(e.path());
                }
            }
        }
    }
    None
}

pub fn ensure_ort_initialized() -> Result<(), PolicyError> {
    let res = ORT_INIT.get_or_init(|| {
        let dylib = find_ort_dylib().ok_or_else(|| {
            "libonnxruntime.so not found; set ORT_DYLIB_PATH or sync thingdroid_rl/.venv"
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
        gait: GaitMode,
        sensors: &SensorFrame,
        last_action: &[f64; NUM_JOINTS],
        cmd_vel: [f64; 3],
        phase_rad: f64,
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError>;

    fn infer_recovery(
        &mut self,
        gait: GaitMode,
        sensors: &SensorFrame,
        last_action: &[f64; NUM_JOINTS],
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError>;
}

/// Preloaded ONNX sessions for all 3 locomotion and 3 recovery policies.
pub struct OnnxPolicyBank {
    locomotion: HashMap<GaitMode, Session>,
    recovery: HashMap<GaitMode, Session>,
    loco_buf: [f32; LOCOMOTION_OBS_DIM],
    rec_buf: [f32; RECOVERY_OBS_DIM],
}

impl OnnxPolicyBank {
    pub fn load(cfg: &RuntimeConfig) -> Result<Self, PolicyError> {
        ensure_ort_initialized()?;
        let mut locomotion = HashMap::new();
        let mut recovery = HashMap::new();
        for gait in [GaitMode::HermitCrab, GaitMode::Spider, GaitMode::Crab] {
            locomotion.insert(gait, load_session(&cfg.locomotion_onnx(gait))?);
            recovery.insert(gait, load_session(&cfg.recovery_onnx(gait))?);
        }
        Ok(Self {
            locomotion,
            recovery,
            loco_buf: [0.0; LOCOMOTION_OBS_DIM],
            rec_buf: [0.0; RECOVERY_OBS_DIM],
        })
    }

    fn fill_proprio_prefix(
        buf: &mut [f32],
        gait: GaitMode,
        sensors: &SensorFrame,
        last_action: &[f64; NUM_JOINTS],
    ) {
        let default_q = default_joint_pos(gait);
        // [0..3] base_ang_vel
        buf[0] = sensors.gyro[0] as f32;
        buf[1] = sensors.gyro[1] as f32;
        buf[2] = sensors.gyro[2] as f32;
        // [3..6] projected_gravity
        buf[3] = sensors.projected_gravity[0] as f32;
        buf[4] = sensors.projected_gravity[1] as f32;
        buf[5] = sensors.projected_gravity[2] as f32;
        // [6..26] joint_pos_rel
        for i in 0..NUM_JOINTS {
            buf[6 + i] = (sensors.positions[i] - default_q[i]) as f32;
        }
        // [26..46] joint_vel_rel
        for i in 0..NUM_JOINTS {
            buf[26 + i] = sensors.velocities[i] as f32;
        }
        // [46..66] last_action
        for i in 0..NUM_JOINTS {
            buf[46 + i] = last_action[i] as f32;
        }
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
        if slice.len() < NUM_JOINTS {
            return Err(PolicyError::Infer(format!(
                "expected {NUM_JOINTS} action outputs, got {}",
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
    if !path.is_file() {
        return Err(PolicyError::Load {
            path: path.to_path_buf(),
            msg: "file does not exist".into(),
        });
    }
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
        gait: GaitMode,
        sensors: &SensorFrame,
        last_action: &[f64; NUM_JOINTS],
        cmd_vel: [f64; 3],
        phase_rad: f64,
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError> {
        Self::fill_proprio_prefix(&mut self.loco_buf, gait, sensors, last_action);
        // [66..69] command (vx, vy, wz)
        self.loco_buf[66] = cmd_vel[0] as f32;
        self.loco_buf[67] = cmd_vel[1] as f32;
        self.loco_buf[68] = cmd_vel[2] as f32;
        // [69..71] gait phase (sin, cos)
        self.loco_buf[69] = phase_rad.sin() as f32;
        self.loco_buf[70] = phase_rad.cos() as f32;

        let session = self.locomotion.get_mut(&gait).ok_or_else(|| {
            PolicyError::Infer(format!("missing locomotion session for {gait:?}"))
        })?;
        let action = Self::run_session(session, &self.loco_buf)?;
        let default_q = default_joint_pos(gait);
        let mut targets = [0.0; NUM_JOINTS];
        for i in 0..NUM_JOINTS {
            targets[i] = default_q[i] + LOCOMOTION_ACTION_SCALE * action[i];
        }
        Ok((action, targets))
    }

    fn infer_recovery(
        &mut self,
        gait: GaitMode,
        sensors: &SensorFrame,
        last_action: &[f64; NUM_JOINTS],
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError> {
        Self::fill_proprio_prefix(&mut self.rec_buf, gait, sensors, last_action);
        let session = self
            .recovery
            .get_mut(&gait)
            .ok_or_else(|| PolicyError::Infer(format!("missing recovery session for {gait:?}")))?;
        let action = Self::run_session(session, &self.rec_buf)?;
        let default_q = default_joint_pos(gait);
        let mut targets = [0.0; NUM_JOINTS];
        for i in 0..NUM_JOINTS {
            targets[i] = default_q[i] + RECOVERY_ACTION_SCALE * action[i];
        }
        Ok((action, targets))
    }
}

/// Zero-action dummy policy evaluator for pure FSM unit tests.
#[derive(Debug, Default)]
pub struct ZeroPolicyEvaluator;

impl PolicyEvaluator for ZeroPolicyEvaluator {
    fn infer_locomotion(
        &mut self,
        gait: GaitMode,
        _sensors: &SensorFrame,
        _last_action: &[f64; NUM_JOINTS],
        _cmd_vel: [f64; 3],
        _phase_rad: f64,
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError> {
        Ok(([0.0; NUM_JOINTS], *default_joint_pos(gait)))
    }

    fn infer_recovery(
        &mut self,
        gait: GaitMode,
        _sensors: &SensorFrame,
        _last_action: &[f64; NUM_JOINTS],
    ) -> Result<([f64; NUM_JOINTS], [f64; NUM_JOINTS]), PolicyError> {
        Ok(([0.0; NUM_JOINTS], *default_joint_pos(gait)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stance::{FLAT_PALM_Q, target_projected_gravity};

    #[test]
    fn onnx_policy_bank_infers_all_6_stage1_checkpoints() {
        let cfg_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/default.toml");
        let cfg = RuntimeConfig::load(&cfg_path).expect("load default.toml");
        let mut bank = OnnxPolicyBank::load(&cfg).expect("load all 6 ONNX models");

        for gait in [GaitMode::HermitCrab, GaitMode::Spider, GaitMode::Crab] {
            let s = SensorFrame {
                positions: FLAT_PALM_Q,
                velocities: [0.0; NUM_JOINTS],
                gyro: [0.0; 3],
                projected_gravity: target_projected_gravity(gait),
                fault_flags: 0,
            };
            let (act_l, tgt_l) = bank
                .infer_locomotion(gait, &s, &[0.0; NUM_JOINTS], [0.0, 0.1, 0.0], 0.5)
                .expect("locomotion inference");
            assert!(act_l.iter().all(|v| v.is_finite()));
            assert!(tgt_l.iter().all(|v| v.is_finite()));

            let (act_r, tgt_r) = bank
                .infer_recovery(gait, &s, &[0.0; NUM_JOINTS])
                .expect("recovery inference");
            assert!(act_r.iter().all(|v| v.is_finite()));
            assert!(tgt_r.iter().all(|v| v.is_finite()));
        }
    }
}
