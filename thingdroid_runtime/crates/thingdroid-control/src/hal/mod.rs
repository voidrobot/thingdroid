//! Concrete [`RobotHal`] implementations (`SimHal`, `RealHandHal`, `FakeHal`).

pub mod fake;
pub mod real;
pub mod sim;

pub use fake::FakeHal;
pub use real::RealHandHal;
pub use sim::SimHal;
pub use thingdroid_core::hal::{ActuatorCmd, HalError, RobotHal, SensorFrame};
