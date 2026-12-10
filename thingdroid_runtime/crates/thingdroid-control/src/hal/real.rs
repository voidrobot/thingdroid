//! Placeholder HAL for real Allegro Hand V6 Force hardware (`ah_v6_core` UDP 300 Hz, OpMode 5).
//!
//! Hardware contract to implement in Stage 2:
//! - Transport: `HandFastMotion` UDP at 300 Hz (Bridge mode `OpMode 5`: current-limited position).
//! - Gains: P-only (`Ki = 0`, `Kd = 0`) with fixed `position_p_gain` and phase-current ceiling `max_current_a`.
//! - Sensors: 20 Dynamixel XC330-T288-T `joint_positions_rad`/`joint_velocities_rad_s` + onboard BNO055 IMU (`imu_ang_vel_rad_s`, `projected_gravity_body`).

use thingdroid_core::hal::{ActuatorCmd, HalError, RobotHal, SensorFrame};

#[derive(Debug, Clone)]
pub struct RealHandHal {
    pub host: String,
    pub port: u16,
}

impl RealHandHal {
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        Self {
            host: host.into(),
            port,
        }
    }
}

impl RobotHal for RealHandHal {
    fn hello(&mut self) -> Result<(), HalError> {
        tracing::warn!(
            host = %self.host,
            port = self.port,
            "RealHandHal is a placeholder; ah_v6_core UDP 300 Hz driver is not implemented yet"
        );
        Err(HalError::NotImplemented(
            "RealHandHal (ah_v6_core UDP 300 Hz OpMode 5)",
        ))
    }

    fn step(&mut self, _cmd: &ActuatorCmd) -> Result<SensorFrame, HalError> {
        Err(HalError::NotImplemented(
            "RealHandHal::step (ah_v6_core UDP 300 Hz OpMode 5)",
        ))
    }

    fn set_torque(&mut self, _enabled: bool) -> Result<(), HalError> {
        Err(HalError::NotImplemented(
            "RealHandHal::set_torque (ah_v6_core OpMode 5)",
        ))
    }

    fn clear_fault(&mut self) -> Result<(), HalError> {
        Err(HalError::NotImplemented(
            "RealHandHal::clear_fault (ah_v6_core OpMode 5)",
        ))
    }
}
