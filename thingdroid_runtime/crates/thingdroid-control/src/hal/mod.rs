//! Concrete [`RobotHal`] implementations (`SimHal`, `RealHandHal`, `FakeHal`).

#[cfg(has_ah_v6_core)]
pub(crate) mod ah_v6_ffi;
pub mod fake;
pub mod real;
pub mod sim;

pub use fake::FakeHal;
pub use real::{ImuAxisMap, RealHandConfig, RealHandHal};
pub use sim::SimHal;
pub use thingdroid_core::hal::{ActuatorCmd, HalError, RobotHal, SensorFrame};
