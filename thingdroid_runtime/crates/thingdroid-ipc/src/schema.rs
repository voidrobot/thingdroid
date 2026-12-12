//! Canonical Zenoh key expressions, `Topic`/`Procedure` traits, and JSON payloads (SSOT).

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use thingdroid_core::{LocomotionMode, NUM_JOINTS, StateName};

pub const HAL_PROTOCOL_VERSION: u32 = 1;

/// Single Pub/Sub topic SSOT contract.
pub trait Topic: Serialize + DeserializeOwned + Send + Sync + 'static {
    const KEY: &'static str;
}

/// Single Queryable RPC procedure SSOT contract.
pub trait Procedure: Send + Sync + 'static {
    const KEY: &'static str;
    type Params: Serialize + DeserializeOwned + Send + Sync + 'static;
    type Response: Serialize + DeserializeOwned + Send + Sync + 'static;
}

// Zenoh key expressions
pub const KEY_CMD_VEL: &str = "td/cmd/vel";
pub const KEY_CMD_MODE: &str = "td/cmd/mode";
pub const KEY_SENSORS: &str = "td/sensors";
pub const KEY_SAFETY_FALL: &str = "td/safety/fall";
pub const KEY_STATE: &str = "td/state";
pub const KEY_HAL_HELLO: &str = "td/hal/hello";
pub const KEY_HAL_STEP: &str = "td/hal/step";
pub const KEY_SIM_DISTURB: &str = "td/sim/disturb";

/// Velocity command (`teleop` -> `robotd`).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct CmdVel {
    pub vx: f64,
    pub vy: f64,
    pub wz: f64,
    pub seq: u64,
}

impl CmdVel {
    pub fn is_finite(&self) -> bool {
        self.vx.is_finite() && self.vy.is_finite() && self.wz.is_finite()
    }

    pub fn as_array(&self) -> [f64; 3] {
        [self.vx, self.vy, self.wz]
    }
}

/// Discrete mode/safety command (`teleop` -> `robotd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModeCommand {
    Stand,
    SetLocomotionMode { mode: LocomotionMode },
    Limp,
    Recover,
    EStop,
    ResetFault,
}

/// 50 Hz sensor frame broadcast (`robotd` -> `falld` and monitors).
/// Includes active `locomotion_mode` so `thingdroid-falld` evaluates stance-relative tilt with zero desync.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorTelemetry {
    pub locomotion_mode: LocomotionMode,
    /// Measured 20-DOF joint angles (`rad`, canonical Thumb/Index/Middle/Ring/Pinky order).
    pub joint_positions_rad: [f64; NUM_JOINTS],
    /// Measured 20-DOF joint angular velocities (`rad/s`; 50 Hz finite-diff on real hand, 1-step lagged in MuJoCo sim).
    pub joint_velocities_rad_s: [f64; NUM_JOINTS],
    /// 3-axis body/IMU angular velocity `[wx, wy, wz]` (`rad/s`, local body frame).
    pub imu_ang_vel_rad_s: [f64; 3],
    /// Unit gravity vector projected into the local body frame (`R^T * [0, 0, -1]`, dimensionless).
    pub projected_gravity_body: [f64; 3],
    pub seq: u64,
}

/// 50 Hz fall/landing status published by independent `thingdroid-falld`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FallStatus {
    pub fallen: bool,
    pub landed: bool,
    pub cos_g: f64,
    pub gyro_norm: f64,
    pub seq: u64,
}

/// Robot state telemetry (`robotd` -> `teleop` and monitors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RobotTelemetry {
    pub state: StateName,
    pub locomotion_mode: LocomotionMode,
    pub fault: Option<String>,
    pub cmd_vel: [f64; 3],
    pub loop_dt_ms: f64,
    pub seq: u64,
}

/// HAL handshake request (`SimHal` -> `mujoco_sim_node.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HalHelloReq {
    pub protocol: u32,
    pub joints: usize,
}

/// HAL handshake response (`mujoco_sim_node.py` -> `SimHal`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HalHelloResp {
    pub protocol: u32,
    pub joints: usize,
}

/// 50 Hz HAL step command (`SimHal` -> `mujoco_sim_node.py`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HalStepReq {
    /// 20-DOF target joint angles (`rad`, OpMode 5 position target).
    pub target_positions_rad: [f64; NUM_JOINTS],
    /// Raw DYNAMIXEL `Position P Gain` register value (`u16`, `0..=16383`, OpMode 5 PD `Ki = 0`).
    pub position_p_gain: u16,
    /// Raw DYNAMIXEL `Position D Gain` register value (`u16`, `0..=16383`, nominal `950`).
    #[serde(default)]
    pub position_d_gain: u16,
    /// Phase current ceiling (`A`, nominal `0.80 A`).
    pub max_current_a: f64,
    /// Motor torque enable flag (`false` = zero-torque limp).
    pub torque_enabled: bool,
}

/// 50 Hz HAL step feedback (`mujoco_sim_node.py` -> `SimHal`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HalStepResp {
    /// Measured 20-DOF joint angles (`rad`).
    pub joint_positions_rad: [f64; NUM_JOINTS],
    /// Measured 20-DOF joint angular velocities (`rad/s`; 50 Hz finite-diff on real hand, 1-step lagged in MuJoCo sim).
    pub joint_velocities_rad_s: [f64; NUM_JOINTS],
    /// 3-axis body/IMU angular velocity `[wx, wy, wz]` (`rad/s`, local body frame).
    pub imu_ang_vel_rad_s: [f64; 3],
    /// Unit gravity vector projected into the local body frame (`R^T * [0, 0, -1]`, dimensionless).
    pub projected_gravity_body: [f64; 3],
    /// Hardware/simulator fault bitmask (`0` = nominal).
    pub fault_flags: u32,
}

/// Simulator disturbance / fall injection command (for E2E testing).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SimDisturbCmd {
    KnockOver { roll_deg: f64, pitch_deg: f64 },
    ResetFlatPalm,
}

impl Topic for CmdVel {
    const KEY: &'static str = KEY_CMD_VEL;
}

impl Topic for ModeCommand {
    const KEY: &'static str = KEY_CMD_MODE;
}

impl Topic for SensorTelemetry {
    const KEY: &'static str = KEY_SENSORS;
}

impl Topic for FallStatus {
    const KEY: &'static str = KEY_SAFETY_FALL;
}

impl Topic for RobotTelemetry {
    const KEY: &'static str = KEY_STATE;
}

impl Topic for SimDisturbCmd {
    const KEY: &'static str = KEY_SIM_DISTURB;
}

/// HAL handshake RPC procedure (`SimHal` -> `mujoco_sim_node.py`).
pub struct HalHello;

impl Procedure for HalHello {
    const KEY: &'static str = KEY_HAL_HELLO;
    type Params = HalHelloReq;
    type Response = HalHelloResp;
}

/// 50 Hz HAL step RPC procedure (`SimHal` -> `mujoco_sim_node.py`).
pub struct HalStep;

impl Procedure for HalStep {
    const KEY: &'static str = KEY_HAL_STEP;
    type Params = HalStepReq;
    type Response = HalStepResp;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locomotion_mode_default_and_serde_tags() {
        assert_eq!(LocomotionMode::default(), LocomotionMode::Thing);
        assert_eq!(LocomotionMode::ALL.len(), 4);

        let cmd = ModeCommand::SetLocomotionMode {
            mode: LocomotionMode::Thing,
        };
        let raw = serde_json::to_string(&cmd).unwrap();
        assert_eq!(raw, r#"{"type":"set_locomotion_mode","mode":"thing"}"#);
        assert_eq!(serde_json::from_str::<ModeCommand>(&raw).unwrap(), cmd);

        let d = SimDisturbCmd::ResetFlatPalm;
        assert_eq!(
            serde_json::to_string(&d).unwrap(),
            r#"{"kind":"reset_flat_palm"}"#
        );
    }

    #[test]
    fn all_ipc_messages_roundtrip_json_and_keys() {
        let cv = CmdVel {
            vx: 0.25,
            vy: -0.15,
            wz: 0.5,
            seq: 9,
        };
        assert_eq!(cv.as_array(), [0.25, -0.15, 0.5]);
        let cv_rt: CmdVel = serde_json::from_str(&serde_json::to_string(&cv).unwrap()).unwrap();
        assert_eq!(cv_rt, cv);

        let fs = FallStatus {
            fallen: true,
            landed: false,
            cos_g: 0.42,
            gyro_norm: 1.5,
            seq: 11,
        };
        let fs_rt: FallStatus = serde_json::from_str(&serde_json::to_string(&fs).unwrap()).unwrap();
        assert_eq!(fs_rt.fallen, fs.fallen);
        assert_eq!(fs_rt.landed, fs.landed);
        assert!((fs_rt.cos_g - 0.42).abs() < 1e-12);
        assert!((fs_rt.gyro_norm - 1.5).abs() < 1e-12);
        assert_eq!(fs_rt.seq, 11);

        let mode_cmds = [
            ModeCommand::Stand,
            ModeCommand::Limp,
            ModeCommand::Recover,
            ModeCommand::EStop,
            ModeCommand::ResetFault,
            ModeCommand::SetLocomotionMode {
                mode: LocomotionMode::Spider,
            },
        ];
        for mc in mode_cmds {
            let rt: ModeCommand =
                serde_json::from_str(&serde_json::to_string(&mc).unwrap()).unwrap();
            assert_eq!(rt, mc);
        }

        let disturbs = [
            SimDisturbCmd::KnockOver {
                roll_deg: 110.0,
                pitch_deg: 15.0,
            },
            SimDisturbCmd::ResetFlatPalm,
        ];
        for dist in disturbs {
            let s = serde_json::to_string(&dist).unwrap();
            let rt: SimDisturbCmd = serde_json::from_str(&s).unwrap();
            assert_eq!(rt, dist);
        }

        let hello_req = HalHelloReq {
            protocol: 1,
            joints: NUM_JOINTS,
        };
        let hello_rt: HalHelloReq =
            serde_json::from_str(&serde_json::to_string(&hello_req).unwrap()).unwrap();
        assert_eq!(hello_rt.protocol, 1);
        assert_eq!(hello_rt.joints, NUM_JOINTS);

        let step_req = HalStepReq {
            target_positions_rad: [0.1; NUM_JOINTS],
            position_p_gain: 320,
            position_d_gain: 950,
            max_current_a: 0.8,
            torque_enabled: true,
        };
        let step_rt: HalStepReq =
            serde_json::from_str(&serde_json::to_string(&step_req).unwrap()).unwrap();
        assert_eq!(step_rt.position_p_gain, 320);
        assert_eq!(step_rt.position_d_gain, 950);
        assert!(step_rt.torque_enabled);
        assert!((step_rt.max_current_a - 0.8).abs() < 1e-12);

        assert_eq!(<CmdVel as Topic>::KEY, KEY_CMD_VEL);
        assert_eq!(<FallStatus as Topic>::KEY, KEY_SAFETY_FALL);
        assert_eq!(<ModeCommand as Topic>::KEY, KEY_CMD_MODE);
        assert_eq!(<SensorTelemetry as Topic>::KEY, KEY_SENSORS);
        assert_eq!(<RobotTelemetry as Topic>::KEY, KEY_STATE);
        assert_eq!(<SimDisturbCmd as Topic>::KEY, KEY_SIM_DISTURB);
        assert_eq!(<HalHello as Procedure>::KEY, KEY_HAL_HELLO);
        assert_eq!(<HalStep as Procedure>::KEY, KEY_HAL_STEP);
    }

    #[test]
    fn cmd_vel_is_finite_checks_all_three_axes() {
        let ok = CmdVel {
            vx: 0.1,
            vy: -0.2,
            wz: 0.3,
            seq: 1,
        };
        assert!(ok.is_finite());
        assert!(!(CmdVel { vx: f64::NAN, ..ok }).is_finite());
        assert!(
            !(CmdVel {
                vy: f64::INFINITY,
                ..ok
            })
            .is_finite()
        );
        assert!(
            !(CmdVel {
                wz: f64::NEG_INFINITY,
                ..ok
            })
            .is_finite()
        );
    }
}
