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
}

impl RobotHal for FakeHal {
    fn hello(&mut self) -> Result<(), HalError> {
        Ok(())
    }

    fn read_sensors(&mut self) -> Result<SensorFrame, HalError> {
        Ok(SensorFrame {
            joint_positions_rad: self.positions,
            joint_velocities_rad_s: self.velocities,
            imu_ang_vel_rad_s: self.gyro,
            projected_gravity_body: self.projected_gravity,
            fault_flags: self.fault_flags,
        })
    }

    fn write_cmd(&mut self, cmd: &ActuatorCmd) -> Result<(), HalError> {
        let _ = self.step(cmd)?;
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
#[cfg(test)]
mod tests {
    use super::*;
    use thingdroid_core::NUM_JOINTS;
    use thingdroid_core::hal::ActuatorCmd;

    #[test]
    fn test_flat_palm_initial_state() {
        let hal = FakeHal::flat_palm();

        // Verify projected_gravity is [0.0, 0.0, -1.0] (kills line 31 mutant)
        assert_eq!(hal.projected_gravity, [0.0, 0.0, -1.0]);

        // Verify positions are all zeros (FLAT_PALM_Q)
        for i in 0..NUM_JOINTS {
            assert_eq!(hal.positions[i], 0.0);
        }

        // Verify velocities are zero
        for i in 0..NUM_JOINTS {
            assert_eq!(hal.velocities[i], 0.0);
        }

        // Verify initial state
        assert_eq!(hal.fault_flags, 0);
        assert!(!hal.torque_enabled);
        assert!(!hal.fail_next_step);
    }

    #[test]
    fn test_torque_enabled_step_interpolation() {
        let mut hal = FakeHal::flat_palm();
        hal.torque_enabled = true;

        // Set target positions different from current (all zeros)
        let target = [0.1; NUM_JOINTS];
        let cmd = ActuatorCmd {
            target_positions_rad: target,
            position_p_gain: 600,
            position_d_gain: 950,
            max_current_a: 0.8,
            torque_enabled: true,
        };

        let prev_positions = hal.positions;
        let frame = hal.step(&cmd).unwrap();

        // Verify interpolation: next = prev + 0.5 * (target - prev)
        // For prev=0.0, target=0.1: next = 0.0 + 0.5 * (0.1 - 0.0) = 0.05
        for i in 0..NUM_JOINTS {
            let expected_pos = prev_positions[i] + 0.5 * (target[i] - prev_positions[i]);
            assert!((hal.positions[i] - expected_pos).abs() < 1e-9);

            // Verify velocity: (next - prev) / dt where dt = 0.02
            let expected_vel = (expected_pos - prev_positions[i]) / 0.02;
            assert!((frame.joint_velocities_rad_s[i] - expected_vel).abs() < 1e-9);
        }

        // Second step from non-zero initial position (0.2 -> 0.6) distinguishes `-` vs `+`.
        hal.positions = [0.2; NUM_JOINTS];
        let cmd_nz = ActuatorCmd {
            target_positions_rad: [0.6; NUM_JOINTS],
            position_p_gain: 600,
            position_d_gain: 950,
            max_current_a: 0.8,
            torque_enabled: true,
        };
        let frame_nz = hal.step(&cmd_nz).unwrap();
        for i in 0..NUM_JOINTS {
            assert!((frame_nz.joint_positions_rad[i] - 0.4).abs() < 1e-9);
            assert!((frame_nz.joint_velocities_rad_s[i] - 10.0).abs() < 1e-9);
        }
    }

    #[test]
    fn test_torque_disabled_holds_position() {
        let mut hal = FakeHal::flat_palm();
        hal.torque_enabled = false;
        hal.positions = [0.2; NUM_JOINTS]; // Set non-zero position

        let target = [0.5; NUM_JOINTS];
        let cmd = ActuatorCmd {
            target_positions_rad: target,
            position_p_gain: 600,
            position_d_gain: 950,
            max_current_a: 0.8,
            torque_enabled: false,
        };

        let frame = hal.step(&cmd).unwrap();

        // When torque disabled, positions should NOT change (remain at 0.2)
        for i in 0..NUM_JOINTS {
            assert_eq!(hal.positions[i], 0.2);
            // Velocities should be zero
            assert_eq!(frame.joint_velocities_rad_s[i], 0.0);
        }
    }

    #[test]
    fn test_set_torque_updates_state() {
        let mut hal = FakeHal::flat_palm();

        // Initially torque is disabled
        assert!(!hal.torque_enabled);

        // Enable torque via set_torque
        hal.set_torque(true).unwrap();
        assert!(hal.torque_enabled);

        // Verify step() respects the new torque_enabled state
        let target = [0.3; NUM_JOINTS];
        let cmd = ActuatorCmd {
            target_positions_rad: target,
            position_p_gain: 600,
            position_d_gain: 950,
            max_current_a: 0.8,
            torque_enabled: true,
        };

        hal.step(&cmd).unwrap();

        // Positions should have moved (torque was enabled)
        assert!(hal.positions[0] != 0.0);

        // Disable torque
        hal.set_torque(false).unwrap();
        assert!(!hal.torque_enabled);

        // Re-enable torque
        hal.set_torque(true).unwrap();
        assert!(hal.torque_enabled);

        // Step with torque_enabled=false disables torque and holds position
        hal.positions = [0.1; NUM_JOINTS];
        let cmd2 = ActuatorCmd {
            target_positions_rad: [0.5; NUM_JOINTS],
            position_p_gain: 600,
            position_d_gain: 950,
            max_current_a: 0.8,
            torque_enabled: false,
        };
        hal.step(&cmd2).unwrap();
        assert!(!hal.torque_enabled);
        for i in 0..NUM_JOINTS {
            assert_eq!(hal.positions[i], 0.1);
        }
    }

    #[test]
    fn test_clear_fault_resets_flags() {
        let mut hal = FakeHal::flat_palm();

        // Set some fault flags
        hal.fault_flags = 0xFF;
        assert_eq!(hal.fault_flags, 0xFF);

        // Clear faults (kills line 75 mutant)
        hal.clear_fault().unwrap();

        // Verify fault flags are now zero
        assert_eq!(hal.fault_flags, 0);
    }

    #[test]
    fn test_fail_next_step_injects_error() {
        let mut hal = FakeHal::flat_palm();
        hal.fail_next_step = true;

        let target = [0.1; NUM_JOINTS];
        let cmd = ActuatorCmd {
            target_positions_rad: target,
            position_p_gain: 600,
            position_d_gain: 950,
            max_current_a: 0.8,
            torque_enabled: false,
        };

        let result = hal.step(&cmd);
        assert!(result.is_err());

        // After one failure, should succeed
        let result2 = hal.step(&cmd);
        assert!(result2.is_ok());
    }

    #[test]
    fn test_hello_succeeds() {
        let mut hal = FakeHal::flat_palm();
        let result = hal.hello();
        assert!(result.is_ok());
    }

    #[test]
    fn test_default_is_flat_palm() {
        let hal = FakeHal::default();
        assert_eq!(hal.projected_gravity, [0.0, 0.0, -1.0]);
        for i in 0..NUM_JOINTS {
            assert_eq!(hal.positions[i], 0.0);
        }
    }
}
