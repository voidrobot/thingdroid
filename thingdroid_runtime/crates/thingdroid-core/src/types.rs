//! Pure ThingDroid domain types: joint count, locomotion modes, and high-level robot state names.

use serde::{Deserialize, Serialize};

/// Number of actuated revolute joints on `allegro_hand_v6_f_right` (5 fingers x 4 DOF).
pub const NUM_JOINTS: usize = 20;

/// Supported locomotion and recovery modes (each selects a stance, gait frequency, and ONNX policy pair).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocomotionMode {
    HermitCrab,
    Spider,
    Crab,
    #[default]
    Thing,
}

impl LocomotionMode {
    pub const ALL: [Self; 4] = [Self::HermitCrab, Self::Spider, Self::Crab, Self::Thing];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::HermitCrab => "hermit_crab",
            Self::Spider => "spider",
            Self::Crab => "crab",
            Self::Thing => "thing",
        }
    }
}

/// High-level FSM state name shared across telemetry and monitors.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locomotion_mode_defaults_to_thing_and_lists_all_4() {
        assert_eq!(LocomotionMode::default(), LocomotionMode::Thing);
        assert_eq!(LocomotionMode::ALL.len(), 4);
        assert_eq!(LocomotionMode::Thing.as_str(), "thing");
        assert_eq!(LocomotionMode::HermitCrab.as_str(), "hermit_crab");
    }
}
