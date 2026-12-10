//! Canonical Zenoh key expressions and JSON message payloads (SSOT).

use serde::{Deserialize, Serialize};

pub const NUM_JOINTS: usize = 20;
pub const HAL_PROTOCOL_VERSION: u32 = 1;

// Zenoh key expressions
pub const KEY_CMD_VEL: &str = "td/cmd/vel";
pub const KEY_CMD_MODE: &str = "td/cmd/mode";
pub const KEY_SENSORS: &str = "td/sensors";
pub const KEY_SAFETY_FALL: &str = "td/safety/fall";
pub const KEY_STATE: &str = "td/state";
pub const KEY_HAL_HELLO: &str = "td/hal/hello";
pub const KEY_HAL_STEP: &str = "td/hal/step";
pub const KEY_SIM_DISTURB: &str = "td/sim/disturb";

/// Supported locomotion/recovery gait stances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GaitMode {
    HermitCrab,
    Spider,
    Crab,
    #[default]
    Thing,
}

impl GaitMode {
    pub const ALL: [Self; 4] = [Self::HermitCrab, Self::Spider, Self::Crab, Self::Thing];

    pub fn next(self) -> Self {
        match self {
            Self::Thing => Self::Spider,
            Self::Spider => Self::Crab,
            Self::Crab => Self::HermitCrab,
            Self::HermitCrab => Self::Thing,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::HermitCrab => "hermit_crab",
            Self::Spider => "spider",
            Self::Crab => "crab",
            Self::Thing => "thing",
        }
    }
}

/// High-level state name published in telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateName {
    IdleLimp,
    StandingUp,
    Walking,
    Transitioning,
    FallenLimp,
    Recovering,
    Fault,
}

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
    SetGait { gait: GaitMode },
    Limp,
    Recover,
    EStop,
    ResetFault,
}

/// 50 Hz sensor frame broadcast (`robotd` -> `falld` and monitors).
/// Includes active `gait` so `thingdroid-falld` evaluates stance-relative tilt with zero desync.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorTelemetry {
    pub gait: GaitMode,
    /// Measured 20-DOF joint angles (`rad`, canonical Thumb/Index/Middle/Ring/Pinky order).
    pub joint_positions_rad: [f64; NUM_JOINTS],
    /// Measured 20-DOF joint angular velocities (`rad/s`, 1-step lagged `dq[t - 1]`).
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
    pub gait: GaitMode,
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
    /// Raw DYNAMIXEL `Position P Gain` register value (`u16`, `0..=16383`, P-only `Ki = 0, Kd = 0`).
    pub position_p_gain: u16,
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
    /// Measured 20-DOF joint angular velocities (`rad/s`, 1-step lagged `dq[t - 1]`).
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gait_mode_cycle_and_serde_tags() {
        assert_eq!(GaitMode::default(), GaitMode::Thing);
        assert_eq!(GaitMode::Thing.next(), GaitMode::Spider);
        assert_eq!(GaitMode::Spider.next(), GaitMode::Crab);
        assert_eq!(GaitMode::Crab.next(), GaitMode::HermitCrab);
        assert_eq!(GaitMode::HermitCrab.next(), GaitMode::Thing);

        let cmd = ModeCommand::SetGait {
            gait: GaitMode::Thing,
        };
        let raw = serde_json::to_string(&cmd).unwrap();
        assert_eq!(raw, r#"{"type":"set_gait","gait":"thing"}"#);
        assert_eq!(serde_json::from_str::<ModeCommand>(&raw).unwrap(), cmd);

        let d = SimDisturbCmd::ResetFlatPalm;
        assert_eq!(
            serde_json::to_string(&d).unwrap(),
            r#"{"kind":"reset_flat_palm"}"#
        );
    }
}
