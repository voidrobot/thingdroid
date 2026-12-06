//! Hardware Abstraction Layer (HAL) decoupling control logic from Sim / Real / Fake backends.

pub mod fake;
pub mod real;
pub mod sim;

use thingdroid_ipc::NUM_JOINTS;
use thiserror::Error;

pub use fake::FakeHal;
pub use real::RealHandHal;
pub use sim::SimHal;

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorFrame {
    pub positions: [f64; NUM_JOINTS],
    pub velocities: [f64; NUM_JOINTS],
    pub gyro: [f64; 3],
    pub projected_gravity: [f64; 3],
    pub fault_flags: u32,
}

impl SensorFrame {
    pub fn is_finite(&self) -> bool {
        self.positions.iter().all(|v| v.is_finite())
            && self.velocities.iter().all(|v| v.is_finite())
            && self.gyro.iter().all(|v| v.is_finite())
            && self.projected_gravity.iter().all(|v| v.is_finite())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuatorCmd {
    pub targets: [f64; NUM_JOINTS],
    pub kp: u16,
    pub max_current_a: f64,
    pub torque_enabled: bool,
}

impl ActuatorCmd {
    pub fn limp(hold_positions: [f64; NUM_JOINTS], kp: u16, max_current_a: f64) -> Self {
        Self {
            targets: hold_positions,
            kp,
            max_current_a,
            torque_enabled: false,
        }
    }
}

/// Unified hardware/simulator interface owned exclusively by `thingdroid-robotd`.
pub trait RobotHal: Send {
    fn hello(&mut self) -> Result<(), HalError>;
    fn step(&mut self, cmd: &ActuatorCmd) -> Result<SensorFrame, HalError>;
    fn set_torque(&mut self, enabled: bool) -> Result<(), HalError>;
    fn clear_fault(&mut self) -> Result<(), HalError>;
}
