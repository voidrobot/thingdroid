//! Pure ThingDroid domain layer (L0): types, canonical stances, and HAL interface contracts.
//!
//! Intentionally free of transport (`zenoh`), async runtime (`tokio`), and ML inference (`ort`)
//! dependencies so every daemon (`robotd`, `falld`, `teleop`) shares one lightweight SSOT.

pub mod hal;
pub mod stance;
pub mod types;

pub use types::{LocomotionMode, NUM_JOINTS, StateName};
