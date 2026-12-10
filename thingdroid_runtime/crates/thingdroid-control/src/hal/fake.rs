//! In-memory fake HAL backend for deterministic headless unit tests.

use thingdroid_core::NUM_JOINTS;
use thingdroid_core::hal::{ActuatorCmd, HalError, RobotHal, SensorFrame};
use thingdroid_core::stance::FLAT_PALM_Q;

#[derive(Debug, Clone)]
pub struct FakeHal {
    pub positions: [f64; NUM_JOINTS],
    pub velocities: [f64; NUM_JOINTS],
    pub gyro: [f64; 3],
    pub projected_gravity: [f64; 3],
    pub fault_flags: u32,
    pub torque_enabled: bool,
    pub fail_next_step: bool,
}

impl Default for FakeHal {
    fn default() -> Self {
        Self::flat_palm()
    }
}

impl FakeHal {
    /// Start in the canonical flat palm-down pose (all fingers spread at q = 0).
    pub fn flat_palm() -> Self {
        Self {
            positions: FLAT_PALM_Q,
            velocities: [0.0; NUM_JOINTS],
            gyro: [0.0; 3],
            projected_gravity: [0.0, 0.0, -1.0],
            fault_flags: 0,
            torque_enabled: false,
            fail_next_step: false,
        }
    }

    pub fn at_pose(positions: [f64; NUM_JOINTS], projected_gravity: [f64; 3]) -> Self {
        Self {
            positions,
            velocities: [0.0; NUM_JOINTS],
            gyro: [0.0; 3],
            projected_gravity,
            fault_flags: 0,
            torque_enabled: false,
            fail_next_step: false,
        }
    }
}

impl RobotHal for FakeHal {
    fn hello(&mut self) -> Result<(), HalError> {
        Ok(())
    }

    fn step(&mut self, cmd: &ActuatorCmd) -> Result<SensorFrame, HalError> {
        if self.fail_next_step {
            self.fail_next_step = false;
            return Err(HalError::Comm("injected fake step failure".into()));
        }
        self.torque_enabled = cmd.torque_enabled;
        if cmd.torque_enabled {
            for i in 0..NUM_JOINTS {
                let prev = self.positions[i];
                let next = prev + 0.5 * (cmd.target_positions_rad[i] - prev);
                self.velocities[i] = (next - prev) / 0.02;
                self.positions[i] = next;
            }
        } else {
            self.velocities = [0.0; NUM_JOINTS];
        }
        Ok(SensorFrame {
            joint_positions_rad: self.positions,
            joint_velocities_rad_s: self.velocities,
            imu_ang_vel_rad_s: self.gyro,
            projected_gravity_body: self.projected_gravity,
            fault_flags: self.fault_flags,
        })
    }

    fn set_torque(&mut self, enabled: bool) -> Result<(), HalError> {
        self.torque_enabled = enabled;
        Ok(())
    }

    fn clear_fault(&mut self) -> Result<(), HalError> {
        self.fault_flags = 0;
        Ok(())
    }
}
