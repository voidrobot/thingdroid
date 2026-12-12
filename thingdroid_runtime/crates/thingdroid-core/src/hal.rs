//! Hardware Abstraction Layer (HAL) trait and sensor/actuator data contracts.
//!
//! Concrete backends (`FakeHal`, `SimHal`, `RealHandHal`) live in `thingdroid-control`.

use thiserror::Error;

use crate::NUM_JOINTS;

#[derive(Debug, Error)]
pub enum HalError {
    #[error("HAL not implemented: {0}")]
    NotImplemented(&'static str),
    #[error("HAL communication error: {0}")]
    Comm(String),
    #[error("HAL protocol mismatch: expected {expected}, got {got}")]
    ProtocolMismatch { expected: String, got: String },
    #[error("hardware fault flags active: 0x{0:08x}")]
    HardwareFault(u32),
}

/// Synchronized 50 Hz proprioceptive and IMU sensor snapshot returned by [`RobotHal::step`].
///
/// # Canonical 20-DOF Joint Order (`allegro_hand_v6_f_right` / `thingdroid_right.xml`)
/// - `[0..4]`: Thumb (`joint00..03` — `thumb_0..3`)
/// - `[4..8]`: Index (`joint10..13` — `index_0..3`)
/// - `[8..12]`: Middle (`joint20..23` — `middle_0..3`)
/// - `[12..16]`: Ring (`joint30..33` — `ring_0..3`)
/// - `[16..20]`: Pinky (`joint40..43` — `pinky_0..3`)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorFrame {
    /// Measured 20-DOF joint angles in radians (`rad`), ordered per the canonical joint layout above.
    pub joint_positions_rad: [f64; NUM_JOINTS],
    /// Measured 20-DOF joint angular velocities in radians per second (`rad/s`).
    ///
    /// Matches the `thingdroid_rl` training observation contract (`delay_min_lag = delay_max_lag = 1`):
    /// backends deliver 1-step lagged velocities `dq[t - 1]` at the 50 Hz control rate.
    pub joint_velocities_rad_s: [f64; NUM_JOINTS],
    /// 3-axis body angular velocity `[wx, wy, wz]` in radians per second (`rad/s`),
    /// expressed in the palm/IMU local body frame (MuJoCo `imu_ang_vel` or onboard BNO055 gyroscope).
    pub imu_ang_vel_rad_s: [f64; 3],
    /// Unit gravity vector `[gx, gy, gz]` projected into the palm/IMU local body frame
    /// (`R_world_to_body * [0, 0, -1]`, dimensionless, nominal norm `1.0`).
    /// Encodes body roll/pitch orientation relative to gravity.
    pub projected_gravity_body: [f64; 3],
    /// Hardware or simulator fault bitmask (`0` = nominal; any non-zero value triggers `Fault`).
    pub fault_flags: u32,
}

impl SensorFrame {
    /// Returns `true` if all floating-point sensor channels are finite (no `NaN` or `±Inf`).
    pub fn is_finite(&self) -> bool {
        self.joint_positions_rad.iter().all(|v| v.is_finite())
            && self.joint_velocities_rad_s.iter().all(|v| v.is_finite())
            && self.imu_ang_vel_rad_s.iter().all(|v| v.is_finite())
            && self.projected_gravity_body.iter().all(|v| v.is_finite())
    }
}

/// 50 Hz actuator command sent to [`RobotHal::step`] for DYNAMIXEL `XC330-T288-T` Bridge `OpMode 5`
/// (current-limited position control, PD with `Ki = 0` and explicit `kp`, `kd`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuatorCmd {
    /// 20-DOF target joint angles in radians (`rad`), ordered per [`SensorFrame`]'s canonical layout.
    ///
    /// Converted by the actuator backend to 4096-pulse/rev encoder ticks for OpMode 5 position control.
    pub target_positions_rad: [f64; NUM_JOINTS],
    /// Raw DYNAMIXEL `Position P Gain` register value (`u16`, range `0..=16383`, nominal `250` recovery / `320` walking).
    pub position_p_gain: u16,
    /// Raw DYNAMIXEL `Position D Gain` register value (`u16`, range `0..=16383`, nominal `950`).
    pub position_d_gain: u16,
    /// Phase current ceiling in amperes (`A`, nominal `0.80 A`; DYNAMIXEL `Goal Current` 1 LSB = `1 mA`).
    pub max_current_a: f64,
    /// Motor torque enable flag (`false` commands a zero-torque limp state while holding target registers).
    pub torque_enabled: bool,
}

impl ActuatorCmd {
    /// Construct a zero-torque (`torque_enabled = false`) limp command holding `hold_positions_rad`.
    pub fn limp(
        hold_positions_rad: [f64; NUM_JOINTS],
        position_p_gain: u16,
        position_d_gain: u16,
        max_current_a: f64,
    ) -> Self {
        Self {
            target_positions_rad: hold_positions_rad,
            position_p_gain,
            position_d_gain,
            max_current_a,
            torque_enabled: false,
        }
    }
}

/// Unified hardware/simulator interface owned exclusively by `thingdroid-robotd`.
pub trait RobotHal: Send {
    fn hello(&mut self) -> Result<(), HalError>;
    /// Read the latest synchronized sensor frame at the start of a control tick.
    fn read_sensors(&mut self) -> Result<SensorFrame, HalError>;
    /// Immediately send the newly computed actuator command to hardware/simulator.
    fn write_cmd(&mut self, cmd: &ActuatorCmd) -> Result<(), HalError>;
    /// Combined write-then-read step used by open-loop utilities and unit tests.
    fn step(&mut self, cmd: &ActuatorCmd) -> Result<SensorFrame, HalError>;
    fn set_torque(&mut self, enabled: bool) -> Result<(), HalError>;
    fn clear_fault(&mut self) -> Result<(), HalError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finite_sensor_frame() -> SensorFrame {
        SensorFrame {
            joint_positions_rad: [0.1; NUM_JOINTS],
            joint_velocities_rad_s: [0.2; NUM_JOINTS],
            imu_ang_vel_rad_s: [0.3; 3],
            projected_gravity_body: [0.0, 0.0, -1.0],
            fault_flags: 0,
        }
    }

    #[test]
    fn sensor_frame_is_finite_checks_all_channels() {
        let good = finite_sensor_frame();
        assert!(good.is_finite());

        let mut frame = finite_sensor_frame();
        frame.joint_positions_rad[5] = f64::NAN;
        assert!(!frame.is_finite());

        let mut frame = finite_sensor_frame();
        frame.joint_positions_rad[7] = f64::INFINITY;
        assert!(!frame.is_finite());

        let mut frame = finite_sensor_frame();
        frame.joint_velocities_rad_s[3] = f64::NEG_INFINITY;
        assert!(!frame.is_finite());

        let mut frame = finite_sensor_frame();
        frame.joint_velocities_rad_s[19] = f64::NAN;
        assert!(!frame.is_finite());

        let mut frame = finite_sensor_frame();
        frame.imu_ang_vel_rad_s[1] = f64::NAN;
        assert!(!frame.is_finite());

        let mut frame = finite_sensor_frame();
        frame.imu_ang_vel_rad_s[2] = f64::INFINITY;
        assert!(!frame.is_finite());

        let mut frame = finite_sensor_frame();
        frame.projected_gravity_body[0] = f64::NAN;
        assert!(!frame.is_finite());

        let mut frame = finite_sensor_frame();
        frame.projected_gravity_body[2] = f64::NEG_INFINITY;
        assert!(!frame.is_finite());
    }

    #[test]
    fn sensor_frame_default_and_limp_are_safe() {
        let default_frame = SensorFrame {
            joint_positions_rad: [0.0; NUM_JOINTS],
            joint_velocities_rad_s: [0.0; NUM_JOINTS],
            imu_ang_vel_rad_s: [0.0; 3],
            projected_gravity_body: [0.0; 3],
            fault_flags: 0,
        };
        assert!(default_frame.is_finite());

        let limp = ActuatorCmd::limp([0.0; NUM_JOINTS], 0, 0, 0.0);
        assert_eq!(limp.position_p_gain, 0);
        assert_eq!(limp.position_d_gain, 0);
        assert_eq!(limp.max_current_a, 0.0);
        assert!(!limp.torque_enabled);
        assert!(limp.target_positions_rad.iter().all(|v| v.is_finite()));
    }
}
