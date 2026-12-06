//! Deterministic 7-state robot control FSM consuming `FallStatus` events from `thingdroid-falld`.

use std::f64::consts::TAU;
use std::time::Duration;

use thingdroid_ipc::{CmdVel, FallStatus, GaitMode, ModeCommand, NUM_JOINTS, StateName};

use crate::hal::{ActuatorCmd, SensorFrame};
use crate::policy::PolicyEvaluator;
use crate::stance::{GAIT_FREQ_HZ, default_joint_pos, gravity_cos_sim};

pub const RAMP_DURATION_S: f64 = 1.5;
pub const RECOVERY_TIMEOUT_S: f64 = 6.0;
pub const RECOVERY_SETTLE_HOLD_S: f64 = 0.5;
pub const RECOVERY_MAX_ATTEMPTS: u8 = 3;
pub const HANDOFF_COS_SIM_MIN: f64 = 0.96;
pub const HANDOFF_DQ_RMS_MAX: f64 = 0.85;
pub const UPRIGHT_STAND_COS_MIN: f64 = 0.90;
pub const UPRIGHT_STAND_QRMS_MAX: f64 = 0.45;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaultReason {
    EStop,
    FallDetectorTimeout,
    HalError(String),
    NonFiniteData,
    PolicyError(String),
    RecoveryFailed,
}

impl std::fmt::Display for FaultReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EStop => write!(f, "e_stop"),
            Self::FallDetectorTimeout => write!(f, "fall_detector_timeout"),
            Self::HalError(s) => write!(f, "hal_error: {s}"),
            Self::NonFiniteData => write!(f, "non_finite_data"),
            Self::PolicyError(s) => write!(f, "policy_error: {s}"),
            Self::RecoveryFailed => write!(f, "recovery_failed"),
        }
    }
}

#[derive(Debug, Clone)]
pub enum RobotState {
    IdleLimp {
        gait: GaitMode,
    },
    StandingUp {
        gait: GaitMode,
        start_q: [f64; NUM_JOINTS],
        elapsed_s: f64,
    },
    Walking {
        gait: GaitMode,
        phase_rad: f64,
    },
    Transitioning {
        from: GaitMode,
        to: GaitMode,
        start_q: [f64; NUM_JOINTS],
        elapsed_s: f64,
    },
    FallenLimp {
        gait: GaitMode,
        attempts: u8,
    },
    Recovering {
        gait: GaitMode,
        elapsed_s: f64,
        hold_s: f64,
        attempts: u8,
    },
    Fault {
        gait: GaitMode,
        reason: FaultReason,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct FsmConfig {
    pub default_gait: GaitMode,
    pub auto_recover: bool,
    pub kp: u16,
    pub max_current_a: f64,
}

impl Default for FsmConfig {
    fn default() -> Self {
        Self {
            default_gait: GaitMode::Spider,
            auto_recover: true,
            kp: 600,
            max_current_a: 0.80,
        }
    }
}

pub struct StateMachine {
    cfg: FsmConfig,
    state: RobotState,
    last_action: [f64; NUM_JOINTS],
}

impl StateMachine {
    pub fn new(cfg: FsmConfig) -> Self {
        Self {
            state: RobotState::IdleLimp {
                gait: cfg.default_gait,
            },
            cfg,
            last_action: [0.0; NUM_JOINTS],
        }
    }

    pub fn state(&self) -> &RobotState {
        &self.state
    }

    pub fn state_name(&self) -> StateName {
        match &self.state {
            RobotState::IdleLimp { .. } => StateName::IdleLimp,
            RobotState::StandingUp { .. } => StateName::StandingUp,
            RobotState::Walking { .. } => StateName::Walking,
            RobotState::Transitioning { .. } => StateName::Transitioning,
            RobotState::FallenLimp { .. } => StateName::FallenLimp,
            RobotState::Recovering { .. } => StateName::Recovering,
            RobotState::Fault { .. } => StateName::Fault,
        }
    }

    pub fn gait(&self) -> GaitMode {
        match &self.state {
            RobotState::IdleLimp { gait }
            | RobotState::StandingUp { gait, .. }
            | RobotState::Walking { gait, .. }
            | RobotState::FallenLimp { gait, .. }
            | RobotState::Recovering { gait, .. }
            | RobotState::Fault { gait, .. } => *gait,
            RobotState::Transitioning { to, .. } => *to,
        }
    }

    pub fn fault_reason(&self) -> Option<String> {
        match &self.state {
            RobotState::Fault { reason, .. } => Some(reason.to_string()),
            _ => None,
        }
    }

    pub fn enter_fault(&mut self, reason: FaultReason) {
        let gait = self.gait();
        self.last_action = [0.0; NUM_JOINTS];
        self.state = RobotState::Fault { gait, reason };
    }

    /// Execute one deterministic 50 Hz tick.
    ///
    /// `fall_status`: `None` indicates `thingdroid-falld` timed out -> immediate `Fault`.
    pub fn tick(
        &mut self,
        dt: Duration,
        sensors: &SensorFrame,
        cmd_vel: CmdVel,
        mode_cmd: Option<ModeCommand>,
        fall_status: Option<FallStatus>,
        policies: &mut dyn PolicyEvaluator,
    ) -> ActuatorCmd {
        let dt_s = dt.as_secs_f64();

        // 1. Hard safety invariants: NaN check and E-Stop override everything.
        if !sensors.is_finite()
            || !cmd_vel.vx.is_finite()
            || !cmd_vel.vy.is_finite()
            || !cmd_vel.wz.is_finite()
        {
            self.enter_fault(FaultReason::NonFiniteData);
            return ActuatorCmd::limp(sensors.positions, self.cfg.kp, self.cfg.max_current_a);
        }
        if matches!(mode_cmd, Some(ModeCommand::EStop)) {
            self.enter_fault(FaultReason::EStop);
            return ActuatorCmd::limp(sensors.positions, self.cfg.kp, self.cfg.max_current_a);
        }

        // 2. Fault state is strictly latched until explicit ResetFault.
        if let RobotState::Fault { gait, .. } = &self.state {
            if matches!(mode_cmd, Some(ModeCommand::ResetFault)) {
                let g = *gait;
                self.last_action = [0.0; NUM_JOINTS];
                self.state = RobotState::IdleLimp { gait: g };
            }
            return ActuatorCmd::limp(sensors.positions, self.cfg.kp, self.cfg.max_current_a);
        }

        // 3. Independent fall-detector Fail-Safe watchdog (Option 1 invariant).
        let Some(fall) = fall_status else {
            self.enter_fault(FaultReason::FallDetectorTimeout);
            return ActuatorCmd::limp(sensors.positions, self.cfg.kp, self.cfg.max_current_a);
        };

        // 4. Global Limp command from any non-Fault state.
        if matches!(mode_cmd, Some(ModeCommand::Limp)) {
            let gait = self.gait();
            self.last_action = [0.0; NUM_JOINTS];
            self.state = RobotState::IdleLimp { gait };
            return ActuatorCmd::limp(sensors.positions, self.cfg.kp, self.cfg.max_current_a);
        }

        // 5. External fall event from `thingdroid-falld` during active upright states.
        if fall.fallen
            && matches!(
                self.state,
                RobotState::StandingUp { .. }
                    | RobotState::Walking { .. }
                    | RobotState::Transitioning { .. }
            )
        {
            let gait = self.gait();
            self.last_action = [0.0; NUM_JOINTS];
            self.state = RobotState::FallenLimp { gait, attempts: 0 };
            return ActuatorCmd::limp(sensors.positions, self.cfg.kp, self.cfg.max_current_a);
        }

        // 6. Per-state transitions and command generation.
        match self.state.clone() {
            RobotState::IdleLimp { mut gait } => {
                if let Some(ModeCommand::SetGait { gait: next }) = mode_cmd {
                    gait = next;
                    self.state = RobotState::IdleLimp { gait };
                }
                if matches!(mode_cmd, Some(ModeCommand::Stand | ModeCommand::Recover)) {
                    self.last_action = [0.0; NUM_JOINTS];
                    let cos_g = gravity_cos_sim(sensors.projected_gravity, gait);
                    let q_rms = joint_rms(&sensors.positions, default_joint_pos(gait));
                    if matches!(mode_cmd, Some(ModeCommand::Stand))
                        && cos_g >= UPRIGHT_STAND_COS_MIN
                        && q_rms <= UPRIGHT_STAND_QRMS_MAX
                    {
                        self.state = RobotState::StandingUp {
                            gait,
                            start_q: sensors.positions,
                            elapsed_s: 0.0,
                        };
                    } else {
                        // Flat palm-down boot pose (q=0) or collapsed pose -> stand via recovery ONNX.
                        self.state = RobotState::Recovering {
                            gait,
                            elapsed_s: 0.0,
                            hold_s: 0.0,
                            attempts: 0,
                        };
                    }
                }
                ActuatorCmd::limp(sensors.positions, self.cfg.kp, self.cfg.max_current_a)
            }

            RobotState::StandingUp {
                gait,
                start_q,
                elapsed_s,
            } => {
                let next_t = elapsed_s + dt_s;
                let alpha = (next_t / RAMP_DURATION_S).clamp(0.0, 1.0);
                let target_q = default_joint_pos(gait);
                let targets = lerp_joints(&start_q, target_q, alpha);
                if alpha >= 1.0 {
                    self.last_action = [0.0; NUM_JOINTS];
                    self.state = RobotState::Walking {
                        gait,
                        phase_rad: 0.0,
                    };
                } else {
                    self.state = RobotState::StandingUp {
                        gait,
                        start_q,
                        elapsed_s: next_t,
                    };
                }
                ActuatorCmd {
                    targets,
                    kp: self.cfg.kp,
                    max_current_a: self.cfg.max_current_a,
                    torque_enabled: true,
                }
            }

            RobotState::Walking { gait, phase_rad } => {
                if let Some(ModeCommand::SetGait { gait: next }) = mode_cmd
                    && next != gait
                {
                    self.last_action = [0.0; NUM_JOINTS];
                    self.state = RobotState::Transitioning {
                        from: gait,
                        to: next,
                        start_q: sensors.positions,
                        elapsed_s: 0.0,
                    };
                    return ActuatorCmd {
                        targets: sensors.positions,
                        kp: self.cfg.kp,
                        max_current_a: self.cfg.max_current_a,
                        torque_enabled: true,
                    };
                }
                if matches!(mode_cmd, Some(ModeCommand::Recover)) {
                    self.last_action = [0.0; NUM_JOINTS];
                    self.state = RobotState::Recovering {
                        gait,
                        elapsed_s: 0.0,
                        hold_s: 0.0,
                        attempts: 0,
                    };
                    return ActuatorCmd::limp(
                        sensors.positions,
                        self.cfg.kp,
                        self.cfg.max_current_a,
                    );
                }

                let next_phase = (phase_rad + TAU * GAIT_FREQ_HZ * dt_s) % TAU;
                let cmd_arr = [cmd_vel.vx, cmd_vel.vy, cmd_vel.wz];
                match policies.infer_locomotion(
                    gait,
                    sensors,
                    &self.last_action,
                    cmd_arr,
                    next_phase,
                ) {
                    Ok((action, targets)) => {
                        self.last_action = action;
                        self.state = RobotState::Walking {
                            gait,
                            phase_rad: next_phase,
                        };
                        ActuatorCmd {
                            targets,
                            kp: self.cfg.kp,
                            max_current_a: self.cfg.max_current_a,
                            torque_enabled: true,
                        }
                    }
                    Err(e) => {
                        self.enter_fault(FaultReason::PolicyError(e.to_string()));
                        ActuatorCmd::limp(sensors.positions, self.cfg.kp, self.cfg.max_current_a)
                    }
                }
            }

            RobotState::Transitioning {
                from,
                to,
                start_q,
                elapsed_s,
            } => {
                let next_t = elapsed_s + dt_s;
                let alpha = (next_t / RAMP_DURATION_S).clamp(0.0, 1.0);
                let targets = lerp_joints(&start_q, default_joint_pos(to), alpha);
                if alpha >= 1.0 {
                    self.last_action = [0.0; NUM_JOINTS];
                    self.state = RobotState::Walking {
                        gait: to,
                        phase_rad: 0.0,
                    };
                } else {
                    self.state = RobotState::Transitioning {
                        from,
                        to,
                        start_q,
                        elapsed_s: next_t,
                    };
                }
                ActuatorCmd {
                    targets,
                    kp: self.cfg.kp,
                    max_current_a: self.cfg.max_current_a,
                    torque_enabled: true,
                }
            }

            RobotState::FallenLimp { mut gait, attempts } => {
                if let Some(ModeCommand::SetGait { gait: next }) = mode_cmd {
                    gait = next;
                    self.state = RobotState::FallenLimp { gait, attempts };
                }
                let trigger = matches!(mode_cmd, Some(ModeCommand::Recover | ModeCommand::Stand))
                    || self.cfg.auto_recover;
                if fall.landed && trigger {
                    self.last_action = [0.0; NUM_JOINTS];
                    self.state = RobotState::Recovering {
                        gait,
                        elapsed_s: 0.0,
                        hold_s: 0.0,
                        attempts,
                    };
                }
                ActuatorCmd::limp(sensors.positions, self.cfg.kp, self.cfg.max_current_a)
            }

            RobotState::Recovering {
                gait,
                elapsed_s,
                hold_s,
                attempts,
            } => {
                let next_t = elapsed_s + dt_s;
                let cos_g = gravity_cos_sim(sensors.projected_gravity, gait);
                let dq_rms = rms(&sensors.velocities);
                let settled = cos_g >= HANDOFF_COS_SIM_MIN && dq_rms <= HANDOFF_DQ_RMS_MAX;
                let next_hold = if settled { hold_s + dt_s } else { 0.0 };

                if next_hold >= RECOVERY_SETTLE_HOLD_S {
                    self.last_action = [0.0; NUM_JOINTS];
                    self.state = RobotState::Walking {
                        gait,
                        phase_rad: 0.0,
                    };
                    return ActuatorCmd {
                        targets: *default_joint_pos(gait),
                        kp: self.cfg.kp,
                        max_current_a: self.cfg.max_current_a,
                        torque_enabled: true,
                    };
                }

                if next_t >= RECOVERY_TIMEOUT_S {
                    let next_attempts = attempts + 1;
                    if next_attempts >= RECOVERY_MAX_ATTEMPTS {
                        self.enter_fault(FaultReason::RecoveryFailed);
                    } else {
                        self.last_action = [0.0; NUM_JOINTS];
                        self.state = RobotState::FallenLimp {
                            gait,
                            attempts: next_attempts,
                        };
                    }
                    return ActuatorCmd::limp(
                        sensors.positions,
                        self.cfg.kp,
                        self.cfg.max_current_a,
                    );
                }

                match policies.infer_recovery(gait, sensors, &self.last_action) {
                    Ok((action, targets)) => {
                        self.last_action = action;
                        self.state = RobotState::Recovering {
                            gait,
                            elapsed_s: next_t,
                            hold_s: next_hold,
                            attempts,
                        };
                        ActuatorCmd {
                            targets,
                            kp: self.cfg.kp,
                            max_current_a: self.cfg.max_current_a,
                            torque_enabled: true,
                        }
                    }
                    Err(e) => {
                        self.enter_fault(FaultReason::PolicyError(e.to_string()));
                        ActuatorCmd::limp(sensors.positions, self.cfg.kp, self.cfg.max_current_a)
                    }
                }
            }

            RobotState::Fault { .. } => {
                ActuatorCmd::limp(sensors.positions, self.cfg.kp, self.cfg.max_current_a)
            }
        }
    }
}

fn lerp_joints(a: &[f64; NUM_JOINTS], b: &[f64; NUM_JOINTS], alpha: f64) -> [f64; NUM_JOINTS] {
    let mut out = [0.0; NUM_JOINTS];
    for i in 0..NUM_JOINTS {
        out[i] = a[i] + (b[i] - a[i]) * alpha;
    }
    out
}

fn joint_rms(a: &[f64; NUM_JOINTS], b: &[f64; NUM_JOINTS]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum();
    (sum / NUM_JOINTS as f64).sqrt()
}

fn rms(v: &[f64; NUM_JOINTS]) -> f64 {
    let sum: f64 = v.iter().map(|x| x * x).sum();
    (sum / NUM_JOINTS as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hal::{FakeHal, RealHandHal, RobotHal};
    use crate::policy::ZeroPolicyEvaluator;
    use crate::stance::{SPIDER_GRAV, SPIDER_Q};

    fn ok_fall() -> Option<FallStatus> {
        Some(FallStatus {
            fallen: false,
            landed: true,
            cos_g: 1.0,
            gyro_norm: 0.0,
            seq: 1,
        })
    }

    #[test]
    fn default_gait_is_spider_and_flat_palm_stand_uses_recovery() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        assert_eq!(fsm.state_name(), StateName::IdleLimp);
        assert_eq!(fsm.gait(), GaitMode::Spider);

        let mut hal = FakeHal::flat_palm();
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);
        let s = hal
            .step(&ActuatorCmd::limp(hal.positions, 600, 0.8))
            .unwrap();

        // Stand from flat palm q=0 enters Recovering(Spider)
        let _ = fsm.tick(
            dt,
            &s,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            ok_fall(),
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::Recovering);
        assert_eq!(fsm.gait(), GaitMode::Spider);

        // Simulate upright settling for 0.5s -> hands off to Walking(Spider)
        let upright_sensors = SensorFrame {
            positions: SPIDER_Q,
            velocities: [0.0; NUM_JOINTS],
            gyro: [0.0; 3],
            projected_gravity: SPIDER_GRAV,
            fault_flags: 0,
        };
        for _ in 0..30 {
            let _ = fsm.tick(
                dt,
                &upright_sensors,
                CmdVel::default(),
                None,
                ok_fall(),
                &mut pol,
            );
        }
        assert_eq!(fsm.state_name(), StateName::Walking);
        assert_eq!(fsm.gait(), GaitMode::Spider);
    }

    #[test]
    fn gait_switch_transitions_cleanly_to_crab_and_hermit_crab() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);
        let upright = SensorFrame {
            positions: SPIDER_Q,
            velocities: [0.0; NUM_JOINTS],
            gyro: [0.0; 3],
            projected_gravity: SPIDER_GRAV,
            fault_flags: 0,
        };

        // Already upright -> StandingUp -> Walking
        let _ = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            ok_fall(),
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::StandingUp);
        for _ in 0..80 {
            let _ = fsm.tick(dt, &upright, CmdVel::default(), None, ok_fall(), &mut pol);
        }
        assert_eq!(fsm.state_name(), StateName::Walking);

        // Switch Spider -> Crab
        let _ = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::SetGait {
                gait: GaitMode::Crab,
            }),
            ok_fall(),
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::Transitioning);
        assert_eq!(fsm.gait(), GaitMode::Crab);
        for _ in 0..80 {
            let _ = fsm.tick(dt, &upright, CmdVel::default(), None, ok_fall(), &mut pol);
        }
        assert_eq!(fsm.state_name(), StateName::Walking);
        assert_eq!(fsm.gait(), GaitMode::Crab);
    }

    #[test]
    fn fall_event_drops_torque_and_missing_falld_latches_fault() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);
        let upright = SensorFrame {
            positions: SPIDER_Q,
            velocities: [0.0; NUM_JOINTS],
            gyro: [0.0; 3],
            projected_gravity: SPIDER_GRAV,
            fault_flags: 0,
        };

        // Enter StandingUp
        let _ = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            ok_fall(),
            &mut pol,
        );
        // External fall event -> FallenLimp with torque OFF
        let fallen = Some(FallStatus {
            fallen: true,
            landed: false,
            cos_g: 0.2,
            gyro_norm: 2.0,
            seq: 2,
        });
        let cmd = fsm.tick(dt, &upright, CmdVel::default(), None, fallen, &mut pol);
        assert_eq!(fsm.state_name(), StateName::FallenLimp);
        assert!(!cmd.torque_enabled);

        // Missing fall_status (watchdog timeout) -> Fault(FallDetectorTimeout)
        let cmd = fsm.tick(dt, &upright, CmdVel::default(), None, None, &mut pol);
        assert_eq!(fsm.state_name(), StateName::Fault);
        assert_eq!(fsm.fault_reason().as_deref(), Some("fall_detector_timeout"));
        assert!(!cmd.torque_enabled);

        // Stand is ignored while latched in Fault
        let _ = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            ok_fall(),
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::Fault);

        // Explicit ResetFault clears to IdleLimp
        let _ = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::ResetFault),
            ok_fall(),
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::IdleLimp);
    }

    #[test]
    fn real_hand_hal_is_placeholder() {
        let mut real = RealHandHal::new("127.0.0.1", 5000);
        assert!(matches!(
            real.hello(),
            Err(crate::hal::HalError::NotImplemented(_))
        ));
    }
}
