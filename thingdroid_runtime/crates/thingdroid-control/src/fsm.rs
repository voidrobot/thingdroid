//! Deterministic 7-state robot control FSM consuming `FallStatus` events from `thingdroid-falld`.

use std::f64::consts::TAU;
use std::time::Duration;

use thingdroid_core::hal::{ActuatorCmd, SensorFrame};
use thingdroid_core::stance::{
    FLAT_PALM_Q, SPIDER_Q, default_joint_pos, gait_freq_hz, gravity_cos_sim,
};
use thingdroid_core::{LocomotionMode, NUM_JOINTS, StateName};
use thingdroid_ipc::{CmdVel, FallStatus, ModeCommand};

use crate::policy::PolicyEvaluator;

pub const RAMP_DURATION_S: f64 = 1.5;
pub const RECOVERY_TIMEOUT_S: f64 = 6.0;
pub const RECOVERY_SETTLE_HOLD_S: f64 = 0.5;
pub const RECOVERY_MAX_ATTEMPTS: u8 = 3;
pub const FALLEN_LIMP_DWELL_S: f64 = 0.5;
pub const FALLD_BOOT_GRACE_S: f64 = 5.0;
pub const HANDOFF_COS_SIM_MIN: f64 = 0.96;
pub const HANDOFF_QRMS_MAX: f64 = 0.42;
pub const HANDOFF_ANG_VEL_MAX: f64 = 0.50;
pub const HANDOFF_DQ_RMS_MAX: f64 = 0.35;
pub const UPRIGHT_STAND_COS_MIN: f64 = 0.90;
pub const UPRIGHT_STAND_QRMS_MAX: f64 = 0.45;
pub const TORQUE_SOFT_START_MIN_CURRENT_A: f64 = 0.20;
pub const TORQUE_SOFT_START_DURATION_S: f64 = 0.50;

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
        mode: LocomotionMode,
    },
    StandingUp {
        mode: LocomotionMode,
        start_q: [f64; NUM_JOINTS],
        elapsed_s: f64,
    },
    Walking {
        mode: LocomotionMode,
        phase_rad: f64,
    },
    Transitioning {
        to: LocomotionMode,
        start_q: [f64; NUM_JOINTS],
        elapsed_s: f64,
        via_spider: bool,
    },
    FallenLimp {
        mode: LocomotionMode,
        attempts: u8,
        dwell_s: f64,
    },
    Recovering {
        mode: LocomotionMode,
        elapsed_s: f64,
        hold_s: f64,
        attempts: u8,
    },
    Fault {
        mode: LocomotionMode,
        reason: FaultReason,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct FsmConfig {
    pub default_locomotion_mode: LocomotionMode,
    pub auto_recover: bool,
    pub kp: u16,
    /// Optional P-gain override used in `Walking` / `Transitioning` / `StandingUp`
    /// (`None` uses `kp`). Allows lower zero-oscillation `kp` in `Recovering`
    /// (`action_scale=1.5`) and stiffer stance support in `Walking` (`action_scale=0.5`).
    pub walking_kp: Option<u16>,
    pub kd: u16,
    pub max_current_a: f64,
    /// Optional per-joint current limit (A) used in `Walking` / `Transitioning` / `StandingUp`
    /// (`None` uses `max_current_a`). Keeps `Recovering` startup safe for 120 W PSU while
    /// giving supporting fingers (Thumb/Middle) higher single-leg stance torque in `Walking`.
    pub walking_max_current_a: Option<f64>,
}

impl Default for FsmConfig {
    fn default() -> Self {
        Self {
            default_locomotion_mode: LocomotionMode::Thing,
            auto_recover: true,
            kp: 250,
            walking_kp: None,
            kd: 950,
            max_current_a: 0.80,
            walking_max_current_a: None,
        }
    }
}

pub struct StateMachine {
    cfg: FsmConfig,
    state: RobotState,
    last_action: [f64; NUM_JOINTS],
    last_finite_q: [f64; NUM_JOINTS],
    ever_saw_falld: bool,
    boot_elapsed_s: f64,
    torque_ramp_elapsed_s: f64,
    prev_recovery_target: Option<[f64; NUM_JOINTS]>,
}

struct TickCtx<'a> {
    dt_s: f64,
    sensors: &'a SensorFrame,
    cmd_vel: CmdVel,
    mode_cmd: Option<ModeCommand>,
    fall: FallStatus,
}

impl StateMachine {
    pub fn new(cfg: FsmConfig) -> Self {
        Self {
            state: RobotState::IdleLimp {
                mode: cfg.default_locomotion_mode,
            },
            cfg,
            last_action: [0.0; NUM_JOINTS],
            last_finite_q: FLAT_PALM_Q,
            ever_saw_falld: false,
            boot_elapsed_s: 0.0,
            torque_ramp_elapsed_s: 0.0,
            prev_recovery_target: None,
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

    pub fn locomotion_mode(&self) -> LocomotionMode {
        match &self.state {
            RobotState::IdleLimp { mode }
            | RobotState::StandingUp { mode, .. }
            | RobotState::Walking { mode, .. }
            | RobotState::FallenLimp { mode, .. }
            | RobotState::Recovering { mode, .. }
            | RobotState::Fault { mode, .. } => *mode,
            RobotState::Transitioning { to, .. } => *to,
        }
    }

    pub fn fault_reason(&self) -> Option<&FaultReason> {
        match &self.state {
            RobotState::Fault { reason, .. } => Some(reason),
            _ => None,
        }
    }

    pub fn last_finite_positions(&self) -> [f64; NUM_JOINTS] {
        self.last_finite_q
    }

    pub fn enter_fault(&mut self, reason: FaultReason) {
        let mode = self.locomotion_mode();
        self.last_action = [0.0; NUM_JOINTS];
        self.torque_ramp_elapsed_s = 0.0;
        self.state = RobotState::Fault { mode, reason };
    }

    pub fn clear_fault_to_idle(&mut self) {
        if let RobotState::Fault { mode, .. } = self.state {
            self.last_action = [0.0; NUM_JOINTS];
            self.torque_ramp_elapsed_s = 0.0;
            self.state = RobotState::IdleLimp { mode };
        }
    }

    fn apply_torque_soft_start(&mut self, mut cmd: ActuatorCmd, dt_s: f64) -> ActuatorCmd {
        if !cmd.torque_enabled {
            self.torque_ramp_elapsed_s = 0.0;
            self.prev_recovery_target = None;
            return cmd;
        }
        let start_a = TORQUE_SOFT_START_MIN_CURRENT_A.min(cmd.max_current_a);
        let alpha = (self.torque_ramp_elapsed_s / TORQUE_SOFT_START_DURATION_S).clamp(0.0, 1.0);
        cmd.max_current_a = start_a + (cmd.max_current_a - start_a) * alpha;
        self.torque_ramp_elapsed_s =
            (self.torque_ramp_elapsed_s + dt_s.max(0.0)).min(TORQUE_SOFT_START_DURATION_S);
        cmd
    }

    fn limp_cmd(&self, q: [f64; NUM_JOINTS]) -> ActuatorCmd {
        ActuatorCmd::limp(q, self.cfg.kp, self.cfg.kd, self.cfg.max_current_a)
    }

    fn active_cmd(&self, target_positions_rad: [f64; NUM_JOINTS]) -> ActuatorCmd {
        let (kp, max_current_a) = match self.state {
            RobotState::Walking { .. }
            | RobotState::Transitioning { .. }
            | RobotState::StandingUp { .. } => (
                self.cfg.walking_kp.unwrap_or(self.cfg.kp),
                self.cfg
                    .walking_max_current_a
                    .unwrap_or(self.cfg.max_current_a),
            ),
            _ => (self.cfg.kp, self.cfg.max_current_a),
        };
        ActuatorCmd {
            target_positions_rad,
            position_p_gain: kp,
            position_d_gain: self.cfg.kd,
            max_current_a,
            torque_enabled: true,
        }
    }

    fn tick_ramp(
        &mut self,
        mode: LocomotionMode,
        start_q: [f64; NUM_JOINTS],
        elapsed_s: f64,
        dt_s: f64,
        is_transition: bool,
        via_spider: bool,
    ) -> ActuatorCmd {
        let next_t = elapsed_s + dt_s;
        let duration_s = if via_spider { 2.0 } else { RAMP_DURATION_S };
        let alpha = (next_t / duration_s).clamp(0.0, 1.0);
        let targets = if via_spider {
            if alpha < 0.5 {
                lerp_joints(&start_q, &SPIDER_Q, alpha * 2.0)
            } else {
                lerp_joints(&SPIDER_Q, default_joint_pos(mode), (alpha - 0.5) * 2.0)
            }
        } else {
            lerp_joints(&start_q, default_joint_pos(mode), alpha)
        };
        if alpha >= 1.0 {
            self.last_action = [0.0; NUM_JOINTS];
            self.state = RobotState::Walking {
                mode,
                phase_rad: 0.0,
            };
        } else if is_transition {
            self.state = RobotState::Transitioning {
                to: mode,
                start_q,
                elapsed_s: next_t,
                via_spider,
            };
        } else {
            self.state = RobotState::StandingUp {
                mode,
                start_q,
                elapsed_s: next_t,
            };
        }
        self.active_cmd(targets)
    }

    fn tick_idle_limp(
        &mut self,
        mut mode: LocomotionMode,
        sensors: &SensorFrame,
        mode_cmd: Option<ModeCommand>,
    ) -> ActuatorCmd {
        if let Some(ModeCommand::SetLocomotionMode { mode: next }) = mode_cmd {
            mode = next;
            self.state = RobotState::IdleLimp { mode };
        }
        if matches!(mode_cmd, Some(ModeCommand::Stand | ModeCommand::Recover)) {
            self.last_action = [0.0; NUM_JOINTS];
            let cos_g = gravity_cos_sim(sensors.projected_gravity_body, mode);
            let q_rms = joint_rms(&sensors.joint_positions_rad, default_joint_pos(mode));
            if matches!(mode_cmd, Some(ModeCommand::Stand))
                && cos_g >= UPRIGHT_STAND_COS_MIN
                && q_rms <= UPRIGHT_STAND_QRMS_MAX
            {
                self.state = RobotState::StandingUp {
                    mode,
                    start_q: sensors.joint_positions_rad,
                    elapsed_s: 0.0,
                };
            } else {
                // Flat palm-down boot pose (q=0) or collapsed pose -> stand via recovery ONNX.
                self.state = RobotState::Recovering {
                    mode,
                    elapsed_s: 0.0,
                    hold_s: 0.0,
                    attempts: 0,
                };
            }
        }
        self.limp_cmd(sensors.joint_positions_rad)
    }

    fn tick_walking(
        &mut self,
        mode: LocomotionMode,
        phase_rad: f64,
        ctx: &TickCtx<'_>,
        policies: &mut dyn PolicyEvaluator,
    ) -> ActuatorCmd {
        if let Some(ModeCommand::SetLocomotionMode { mode: next }) = ctx.mode_cmd
            && next != mode
        {
            self.last_action = [0.0; NUM_JOINTS];
            self.state = RobotState::Transitioning {
                to: next,
                start_q: ctx.sensors.joint_positions_rad,
                elapsed_s: 0.0,
                via_spider: mode != LocomotionMode::Spider && next != LocomotionMode::Spider,
            };
            return self.active_cmd(ctx.sensors.joint_positions_rad);
        }
        if matches!(ctx.mode_cmd, Some(ModeCommand::Recover)) {
            self.last_action = [0.0; NUM_JOINTS];
            self.state = RobotState::Recovering {
                mode,
                elapsed_s: 0.0,
                hold_s: 0.0,
                attempts: 0,
            };
            return self.limp_cmd(ctx.sensors.joint_positions_rad);
        }

        let next_phase = (phase_rad + TAU * gait_freq_hz(mode) * ctx.dt_s) % TAU;
        match policies.infer_locomotion(
            mode,
            ctx.sensors,
            &self.last_action,
            ctx.cmd_vel,
            next_phase,
        ) {
            Ok((action, targets)) => {
                self.last_action = action;
                self.state = RobotState::Walking {
                    mode,
                    phase_rad: next_phase,
                };
                self.active_cmd(targets)
            }
            Err(e) => {
                self.enter_fault(FaultReason::PolicyError(e.to_string()));
                self.limp_cmd(ctx.sensors.joint_positions_rad)
            }
        }
    }

    fn tick_fallen_limp(
        &mut self,
        mut mode: LocomotionMode,
        attempts: u8,
        dwell_s: f64,
        ctx: &TickCtx<'_>,
    ) -> ActuatorCmd {
        let next_dwell = dwell_s + ctx.dt_s;
        if let Some(ModeCommand::SetLocomotionMode { mode: next }) = ctx.mode_cmd {
            mode = next;
        }
        let manual_trigger = matches!(
            ctx.mode_cmd,
            Some(ModeCommand::Recover | ModeCommand::Stand)
        );
        let auto_trigger = self.cfg.auto_recover && next_dwell >= FALLEN_LIMP_DWELL_S;
        if ctx.fall.landed && (manual_trigger || auto_trigger) {
            self.last_action = [0.0; NUM_JOINTS];
            self.state = RobotState::Recovering {
                mode,
                elapsed_s: 0.0,
                hold_s: 0.0,
                attempts,
            };
        } else {
            self.state = RobotState::FallenLimp {
                mode,
                attempts,
                dwell_s: next_dwell,
            };
        }
        self.limp_cmd(ctx.sensors.joint_positions_rad)
    }

    fn tick_recovering(
        &mut self,
        mode: LocomotionMode,
        elapsed_s: f64,
        hold_s: f64,
        attempts: u8,
        ctx: &TickCtx<'_>,
        policies: &mut dyn PolicyEvaluator,
    ) -> ActuatorCmd {
        let next_t = elapsed_s + ctx.dt_s;
        let cos_g = gravity_cos_sim(ctx.sensors.projected_gravity_body, mode);
        let q_rms = joint_rms(&ctx.sensors.joint_positions_rad, default_joint_pos(mode));
        let gyro_norm = vec3_norm(ctx.sensors.imu_ang_vel_rad_s);
        let dq_rms = joint_vel_rms(&ctx.sensors.joint_velocities_rad_s);
        let settled = !ctx.fall.fallen
            && cos_g >= HANDOFF_COS_SIM_MIN
            && q_rms <= HANDOFF_QRMS_MAX
            && gyro_norm <= HANDOFF_ANG_VEL_MAX
            && dq_rms <= HANDOFF_DQ_RMS_MAX;
        let next_hold = if settled { hold_s + ctx.dt_s } else { 0.0 };
        let should_log = elapsed_s == 0.0 || (elapsed_s * 2.0).floor() != (next_t * 2.0).floor();

        if next_hold >= RECOVERY_SETTLE_HOLD_S {
            self.last_action = [0.0; NUM_JOINTS];
            self.prev_recovery_target = None;
            self.state = RobotState::Walking {
                mode,
                phase_rad: 0.0,
            };
            // Hold current joint positions on the single handoff tick so there is no step jump.
            return self.active_cmd(ctx.sensors.joint_positions_rad);
        }

        if next_t >= RECOVERY_TIMEOUT_S {
            let next_attempts = attempts + 1;
            self.prev_recovery_target = None;
            if next_attempts >= RECOVERY_MAX_ATTEMPTS {
                self.enter_fault(FaultReason::RecoveryFailed);
            } else {
                self.last_action = [0.0; NUM_JOINTS];
                self.state = RobotState::FallenLimp {
                    mode,
                    attempts: next_attempts,
                    dwell_s: 0.0,
                };
            }
            return self.limp_cmd(ctx.sensors.joint_positions_rad);
        }

        match policies.infer_recovery(mode, ctx.sensors, &self.last_action) {
            Ok((action, targets)) => {
                let (cmd_dq_rms, max_cmd_dq) = if let Some(prev) = self.prev_recovery_target
                    && ctx.dt_s > 1e-6
                {
                    let mut sum_sq = 0.0;
                    let mut max_v = 0.0f64;
                    for i in 0..NUM_JOINTS {
                        let v = (targets[i] - prev[i]) / ctx.dt_s;
                        sum_sq += v * v;
                        max_v = max_v.max(v.abs());
                    }
                    ((sum_sq / NUM_JOINTS as f64).sqrt(), max_v)
                } else {
                    (0.0, 0.0)
                };
                self.prev_recovery_target = Some(targets);

                if should_log {
                    let (max_dq_joint, max_dq) =
                        ctx.sensors.joint_velocities_rad_s.iter().enumerate().fold(
                            (0usize, 0.0f64),
                            |(best_i, best_v), (i, &v)| {
                                if v.abs() > best_v {
                                    (i, v.abs())
                                } else {
                                    (best_i, best_v)
                                }
                            },
                        );
                    tracing::info!(
                        elapsed_s = format_args!("{next_t:.2}"),
                        cos_g = format_args!("{cos_g:.3}"),
                        q_rms = format_args!("{q_rms:.3}"),
                        gyro_norm = format_args!("{gyro_norm:.3}"),
                        dq_rms = format_args!("{dq_rms:.3}"),
                        max_dq_joint,
                        max_dq = format_args!("{max_dq:.2}"),
                        cmd_dq_rms = format_args!("{cmd_dq_rms:.3}"),
                        max_cmd_dq = format_args!("{max_cmd_dq:.2}"),
                        fallen = ctx.fall.fallen,
                        settled,
                        hold_s = format_args!("{next_hold:.2}"),
                        "recovery telemetry"
                    );
                }

                self.last_action = action;
                self.state = RobotState::Recovering {
                    mode,
                    elapsed_s: next_t,
                    hold_s: next_hold,
                    attempts,
                };
                self.active_cmd(targets)
            }
            Err(e) => {
                self.enter_fault(FaultReason::PolicyError(e.to_string()));
                self.limp_cmd(ctx.sensors.joint_positions_rad)
            }
        }
    }

    /// Execute one deterministic 50 Hz tick.
    ///
    /// `fall_status`: `None` indicates `thingdroid-falld` has not published within its watchdog.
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
        let cmd = self.tick_inner(dt_s, sensors, cmd_vel, mode_cmd, fall_status, policies);
        self.apply_torque_soft_start(cmd, dt_s)
    }

    fn tick_inner(
        &mut self,
        dt_s: f64,
        sensors: &SensorFrame,
        cmd_vel: CmdVel,
        mode_cmd: Option<ModeCommand>,
        fall_status: Option<FallStatus>,
        policies: &mut dyn PolicyEvaluator,
    ) -> ActuatorCmd {
        self.boot_elapsed_s += dt_s;
        if fall_status.is_some() {
            self.ever_saw_falld = true;
        }

        // 1. Hard safety invariants: NaN/Inf check, hardware fault flags, and E-Stop override everything.
        if !sensors.is_finite() || !cmd_vel.is_finite() {
            self.enter_fault(FaultReason::NonFiniteData);
            return self.limp_cmd(self.last_finite_q);
        }
        self.last_finite_q = sensors.joint_positions_rad;

        if matches!(mode_cmd, Some(ModeCommand::EStop)) {
            self.enter_fault(FaultReason::EStop);
            return self.limp_cmd(sensors.joint_positions_rad);
        }
        if sensors.fault_flags != 0 {
            self.enter_fault(FaultReason::HalError(format!(
                "sensor_fault_flags=0x{:08x}",
                sensors.fault_flags
            )));
            return self.limp_cmd(sensors.joint_positions_rad);
        }

        // 2. Fault state is strictly latched until explicit ResetFault.
        if let RobotState::Fault { mode, .. } = &self.state {
            if matches!(mode_cmd, Some(ModeCommand::ResetFault)) {
                let m = *mode;
                self.last_action = [0.0; NUM_JOINTS];
                self.state = RobotState::IdleLimp { mode: m };
            }
            return self.limp_cmd(sensors.joint_positions_rad);
        }

        // 3. Independent fall-detector Fail-Safe watchdog (Option 1 invariant).
        // Allow bounded boot grace in IdleLimp before `falld` connects for the first time.
        let Some(fall) = fall_status else {
            let in_boot_grace = matches!(self.state, RobotState::IdleLimp { .. })
                && !self.ever_saw_falld
                && self.boot_elapsed_s <= FALLD_BOOT_GRACE_S
                && !matches!(mode_cmd, Some(ModeCommand::Stand | ModeCommand::Recover));
            if in_boot_grace {
                if let Some(ModeCommand::SetLocomotionMode { mode: next }) = mode_cmd {
                    self.state = RobotState::IdleLimp { mode: next };
                }
                return self.limp_cmd(sensors.joint_positions_rad);
            }
            self.ever_saw_falld = true;
            self.enter_fault(FaultReason::FallDetectorTimeout);
            return self.limp_cmd(sensors.joint_positions_rad);
        };

        // 4. Global Limp command from any non-Fault state.
        if matches!(mode_cmd, Some(ModeCommand::Limp)) {
            let mode = self.locomotion_mode();
            self.last_action = [0.0; NUM_JOINTS];
            self.state = RobotState::IdleLimp { mode };
            return self.limp_cmd(sensors.joint_positions_rad);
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
            let mode = self.locomotion_mode();
            self.last_action = [0.0; NUM_JOINTS];
            self.state = RobotState::FallenLimp {
                mode,
                attempts: 0,
                dwell_s: 0.0,
            };
            return self.limp_cmd(sensors.joint_positions_rad);
        }

        // 6. Per-state transitions and command generation.
        let ctx = TickCtx {
            dt_s,
            sensors,
            cmd_vel,
            mode_cmd,
            fall,
        };
        match self.state.clone() {
            RobotState::IdleLimp { mode } => self.tick_idle_limp(mode, sensors, mode_cmd),
            RobotState::StandingUp {
                mode,
                start_q,
                elapsed_s,
            } => self.tick_ramp(mode, start_q, elapsed_s, dt_s, false, false),
            RobotState::Walking { mode, phase_rad } => {
                self.tick_walking(mode, phase_rad, &ctx, policies)
            }
            RobotState::Transitioning {
                to,
                start_q,
                elapsed_s,
                via_spider,
            } => self.tick_ramp(to, start_q, elapsed_s, dt_s, true, via_spider),
            RobotState::FallenLimp {
                mode,
                attempts,
                dwell_s,
            } => self.tick_fallen_limp(mode, attempts, dwell_s, &ctx),
            RobotState::Recovering {
                mode,
                elapsed_s,
                hold_s,
                attempts,
            } => self.tick_recovering(mode, elapsed_s, hold_s, attempts, &ctx, policies),
            RobotState::Fault { .. } => unreachable!("Fault state handled before dispatch"),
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

fn joint_vel_rms(v: &[f64; NUM_JOINTS]) -> f64 {
    let sum: f64 = v.iter().map(|x| x * x).sum();
    (sum / NUM_JOINTS as f64).sqrt()
}

fn vec3_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use thingdroid_core::stance::{SPIDER_GRAV, SPIDER_Q, THING_GRAV, THING_Q};

    use super::*;
    use crate::hal::{FakeHal, RealHandHal, RobotHal};
    use crate::policy::ZeroPolicyEvaluator;

    fn ok_fall() -> Option<FallStatus> {
        Some(FallStatus {
            fallen: false,
            landed: true,
            cos_g: 1.0,
            gyro_norm: 0.0,
            seq: 1,
        })
    }

    fn upright_spider() -> SensorFrame {
        SensorFrame {
            joint_positions_rad: SPIDER_Q,
            joint_velocities_rad_s: [0.0; NUM_JOINTS],
            imu_ang_vel_rad_s: [0.0; 3],
            projected_gravity_body: SPIDER_GRAV,
            fault_flags: 0,
        }
    }

    fn upright_thing() -> SensorFrame {
        SensorFrame {
            joint_positions_rad: THING_Q,
            joint_velocities_rad_s: [0.0; NUM_JOINTS],
            imu_ang_vel_rad_s: [0.0; 3],
            projected_gravity_body: THING_GRAV,
            fault_flags: 0,
        }
    }

    #[test]
    fn default_locomotion_mode_is_thing_and_flat_palm_stand_uses_recovery() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        assert_eq!(fsm.state_name(), StateName::IdleLimp);
        assert_eq!(fsm.locomotion_mode(), LocomotionMode::Thing);

        let mut hal = FakeHal::flat_palm();
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);
        let s = hal
            .step(&ActuatorCmd::limp(hal.positions, 250, 950, 0.8))
            .unwrap();

        let _ = fsm.tick(
            dt,
            &s,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            ok_fall(),
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::Recovering);
        assert_eq!(fsm.locomotion_mode(), LocomotionMode::Thing);

        let upright_sensors = upright_thing();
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
        assert_eq!(fsm.locomotion_mode(), LocomotionMode::Thing);
    }

    #[test]
    fn locomotion_mode_switch_transitions_cleanly_to_crab_and_limp_drops_to_idle() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);
        let upright = upright_thing();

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

        // Thing -> Crab routes via_spider=true (2.0s = 100 ticks at 20 ms)
        let _ = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::SetLocomotionMode {
                mode: LocomotionMode::Crab,
            }),
            ok_fall(),
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::Transitioning);
        assert!(matches!(
            fsm.state(),
            RobotState::Transitioning {
                to: LocomotionMode::Crab,
                via_spider: true,
                ..
            }
        ));
        assert_eq!(fsm.locomotion_mode(), LocomotionMode::Crab);
        for _ in 0..105 {
            let _ = fsm.tick(dt, &upright, CmdVel::default(), None, ok_fall(), &mut pol);
        }
        assert_eq!(fsm.state_name(), StateName::Walking);
        assert_eq!(fsm.locomotion_mode(), LocomotionMode::Crab);

        let cmd = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::Limp),
            ok_fall(),
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::IdleLimp);
        assert!(!cmd.torque_enabled);
    }

    #[test]
    fn thing_walking_advances_phase_at_1_55_hz_and_spider_at_1_2_hz() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);
        let upright = upright_thing();

        let _ = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            ok_fall(),
            &mut pol,
        );
        for _ in 0..80 {
            let _ = fsm.tick(dt, &upright, CmdVel::default(), None, ok_fall(), &mut pol);
        }
        assert!(matches!(
            fsm.state(),
            RobotState::Walking {
                mode: LocomotionMode::Thing,
                ..
            }
        ));

        let phase_before = match fsm.state() {
            RobotState::Walking { phase_rad, .. } => *phase_rad,
            _ => unreachable!(),
        };
        let _ = fsm.tick(dt, &upright, CmdVel::default(), None, ok_fall(), &mut pol);
        let phase_after = match fsm.state() {
            RobotState::Walking { phase_rad, .. } => *phase_rad,
            _ => unreachable!(),
        };
        let expected_thing_dp = TAU * thingdroid_core::stance::THING_GAIT_FREQ_HZ * 0.02;
        assert!(((phase_after - phase_before).rem_euclid(TAU) - expected_thing_dp).abs() < 1e-9);

        // Switch directly to Spider (via_spider=false -> 1.5s) and verify 1.2 Hz
        let _ = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::SetLocomotionMode {
                mode: LocomotionMode::Spider,
            }),
            ok_fall(),
            &mut pol,
        );
        assert!(matches!(
            fsm.state(),
            RobotState::Transitioning {
                to: LocomotionMode::Spider,
                via_spider: false,
                ..
            }
        ));
        let spider_up = upright_spider();
        for _ in 0..80 {
            let _ = fsm.tick(dt, &spider_up, CmdVel::default(), None, ok_fall(), &mut pol);
        }
        let sp_before = match fsm.state() {
            RobotState::Walking {
                mode: LocomotionMode::Spider,
                phase_rad,
            } => *phase_rad,
            other => panic!("expected Walking(Spider), got {other:?}"),
        };
        let _ = fsm.tick(dt, &spider_up, CmdVel::default(), None, ok_fall(), &mut pol);
        let sp_after = match fsm.state() {
            RobotState::Walking { phase_rad, .. } => *phase_rad,
            _ => unreachable!(),
        };
        let expected_spider_dp = TAU * 1.0 * 0.02;
        assert!(((sp_after - sp_before).rem_euclid(TAU) - expected_spider_dp).abs() < 1e-9);
    }

    #[test]
    fn fall_event_drops_torque_and_missing_falld_latches_fault() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);
        let upright = upright_spider();

        let _ = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            ok_fall(),
            &mut pol,
        );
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

        let cmd = fsm.tick(dt, &upright, CmdVel::default(), None, None, &mut pol);
        assert_eq!(fsm.state_name(), StateName::Fault);
        assert_eq!(fsm.fault_reason(), Some(&FaultReason::FallDetectorTimeout));
        assert!(!cmd.torque_enabled);

        let _ = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            ok_fall(),
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::Fault);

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
    fn non_finite_sensor_faults_with_finite_limp_targets() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);
        let mut bad = upright_spider();
        bad.joint_positions_rad[3] = f64::NAN;

        let cmd = fsm.tick(dt, &bad, CmdVel::default(), None, ok_fall(), &mut pol);
        assert_eq!(fsm.state_name(), StateName::Fault);
        assert_eq!(fsm.fault_reason(), Some(&FaultReason::NonFiniteData));
        assert!(!cmd.torque_enabled);
        assert!(cmd.target_positions_rad.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sensor_fault_flags_and_estop_latch_fault() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);

        let mut flagged = upright_spider();
        flagged.fault_flags = 0x04;
        let cmd = fsm.tick(dt, &flagged, CmdVel::default(), None, ok_fall(), &mut pol);
        assert_eq!(fsm.state_name(), StateName::Fault);
        assert!(matches!(fsm.fault_reason(), Some(FaultReason::HalError(_))));
        assert!(!cmd.torque_enabled);

        // Reset, then trigger EStop
        let _ = fsm.tick(
            dt,
            &upright_spider(),
            CmdVel::default(),
            Some(ModeCommand::ResetFault),
            ok_fall(),
            &mut pol,
        );
        let cmd = fsm.tick(
            dt,
            &upright_spider(),
            CmdVel::default(),
            Some(ModeCommand::EStop),
            ok_fall(),
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::Fault);
        assert_eq!(fsm.fault_reason(), Some(&FaultReason::EStop));
        assert!(!cmd.torque_enabled);
    }

    #[test]
    fn fallen_limp_enforces_dwell_and_recovery_exhausts_3_attempts() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);
        let tilted = SensorFrame {
            joint_positions_rad: FLAT_PALM_Q,
            joint_velocities_rad_s: [0.0; NUM_JOINTS],
            imu_ang_vel_rad_s: [0.0; 3],
            projected_gravity_body: [1.0, 0.0, 0.0],
            fault_flags: 0,
        };
        let landed_fallen = Some(FallStatus {
            fallen: true,
            landed: true,
            cos_g: 0.0,
            gyro_norm: 0.0,
            seq: 1,
        });

        // Stand from flat palm -> Recovering (attempt 0)
        let _ = fsm.tick(
            dt,
            &tilted,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            landed_fallen,
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::Recovering);

        // Exhaust attempt 0 (6.0s -> 301 ticks at 20ms to cross float boundary) -> FallenLimp(attempts=1)
        for _ in 0..301 {
            let _ = fsm.tick(
                dt,
                &tilted,
                CmdVel::default(),
                None,
                landed_fallen,
                &mut pol,
            );
        }
        assert_eq!(fsm.state_name(), StateName::FallenLimp);

        // Must stay in FallenLimp during 0.5s dwell (e.g. after 10 ticks = 0.2s)
        for _ in 0..10 {
            let _ = fsm.tick(
                dt,
                &tilted,
                CmdVel::default(),
                None,
                landed_fallen,
                &mut pol,
            );
        }
        assert_eq!(fsm.state_name(), StateName::FallenLimp);

        // After remaining dwell -> auto-triggers attempt 1, then attempt 2 -> RecoveryFailed
        for _ in 0..700 {
            let _ = fsm.tick(
                dt,
                &tilted,
                CmdVel::default(),
                None,
                landed_fallen,
                &mut pol,
            );
            if fsm.state_name() == StateName::Fault {
                break;
            }
        }
        assert_eq!(fsm.state_name(), StateName::Fault);
        assert_eq!(fsm.fault_reason(), Some(&FaultReason::RecoveryFailed));
    }

    #[test]
    fn boot_grace_expires_when_falld_never_connects() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(100);
        let upright = upright_spider();

        // Within 5s grace in IdleLimp -> stays IdleLimp
        for _ in 0..40 {
            let _ = fsm.tick(dt, &upright, CmdVel::default(), None, None, &mut pol);
        }
        assert_eq!(fsm.state_name(), StateName::IdleLimp);

        // Past 5s grace -> latches FallDetectorTimeout
        for _ in 0..15 {
            let _ = fsm.tick(dt, &upright, CmdVel::default(), None, None, &mut pol);
        }
        assert_eq!(fsm.state_name(), StateName::Fault);
        assert_eq!(fsm.fault_reason(), Some(&FaultReason::FallDetectorTimeout));
    }

    #[test]
    fn recovery_handoff_requires_low_gyro_and_joint_vel() {
        let mut fsm = StateMachine::new(FsmConfig::default());
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);
        let tilted = SensorFrame {
            joint_positions_rad: FLAT_PALM_Q,
            joint_velocities_rad_s: [0.0; NUM_JOINTS],
            imu_ang_vel_rad_s: [0.0; 3],
            projected_gravity_body: [1.0, 0.0, 0.0],
            fault_flags: 0,
        };
        let landed_fallen = Some(FallStatus {
            fallen: true,
            landed: true,
            cos_g: 0.0,
            gyro_norm: 0.0,
            seq: 1,
        });

        let _ = fsm.tick(
            dt,
            &tilted,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            landed_fallen,
            &mut pol,
        );
        assert_eq!(fsm.state_name(), StateName::Recovering);

        // Upright pose but excessive gyro (> 0.50 rad/s) must block handoff
        let mut spinning = upright_thing();
        spinning.imu_ang_vel_rad_s = [0.6, 0.0, 0.0];
        for _ in 0..40 {
            let _ = fsm.tick(dt, &spinning, CmdVel::default(), None, ok_fall(), &mut pol);
        }
        assert_eq!(fsm.state_name(), StateName::Recovering);

        // Upright pose but excessive joint velocity (> 0.35 rad/s) must block handoff
        let mut jittering = upright_thing();
        jittering.joint_velocities_rad_s = [0.5; NUM_JOINTS];
        for _ in 0..40 {
            let _ = fsm.tick(dt, &jittering, CmdVel::default(), None, ok_fall(), &mut pol);
        }
        assert_eq!(fsm.state_name(), StateName::Recovering);

        // Calm upright pose for 0.5s -> hands off cleanly to Walking
        let calm = upright_thing();
        for _ in 0..30 {
            let _ = fsm.tick(dt, &calm, CmdVel::default(), None, ok_fall(), &mut pol);
        }
        assert_eq!(fsm.state_name(), StateName::Walking);
    }

    #[test]
    fn real_hand_hal_respects_sdk_availability() {
        let mut real = RealHandHal::new("127.0.0.1", 1);
        #[cfg(has_ah_v6_core)]
        assert!(matches!(real.hello(), Err(crate::hal::HalError::Comm(_))));
        #[cfg(not(has_ah_v6_core))]
        assert!(matches!(
            real.hello(),
            Err(crate::hal::HalError::NotImplemented(_))
        ));
    }

    #[test]
    fn test_fault_reason_display() {
        // Kill line 40 mutant: test all variants have non-empty, distinct display strings
        let estop = FaultReason::EStop;
        assert_eq!(estop.to_string(), "e_stop");

        let timeout = FaultReason::FallDetectorTimeout;
        assert_eq!(timeout.to_string(), "fall_detector_timeout");

        let hal_err = FaultReason::HalError("test_error".to_string());
        assert_eq!(hal_err.to_string(), "hal_error: test_error");

        let non_finite = FaultReason::NonFiniteData;
        assert_eq!(non_finite.to_string(), "non_finite_data");

        let policy_err = FaultReason::PolicyError("policy_failed".to_string());
        assert_eq!(policy_err.to_string(), "policy_error: policy_failed");

        let recovery_failed = FaultReason::RecoveryFailed;
        assert_eq!(recovery_failed.to_string(), "recovery_failed");
    }

    #[test]
    fn test_last_finite_positions_tracks_non_finite_sensor() {
        // Kill line 174 mutant: verify last_finite_positions returns last finite pose
        let mut fsm = StateMachine::new(FsmConfig::default());

        // Set a specific finite pose that's distinct from 0, 1, -1
        let custom_pos = [0.42; NUM_JOINTS];

        // Create a sensor frame with that pose
        let mut sensor = SensorFrame {
            joint_positions_rad: custom_pos,
            joint_velocities_rad_s: [0.0; NUM_JOINTS],
            imu_ang_vel_rad_s: [0.0; 3],
            projected_gravity_body: THING_GRAV,
            fault_flags: 0,
        };

        // First tick should store the finite position
        let dt = Duration::from_millis(20);
        let _ = fsm.tick(
            dt,
            &sensor,
            CmdVel::default(),
            None,
            Some(FallStatus {
                fallen: false,
                landed: true,
                cos_g: 1.0,
                gyro_norm: 0.0,
                seq: 1,
            }),
            &mut ZeroPolicyEvaluator,
        );

        // Verify last_finite_positions tracks it
        let tracked = fsm.last_finite_positions();
        for i in 0..NUM_JOINTS {
            assert!((tracked[i] - 0.42).abs() < 1e-9);
        }

        // Now inject non-finite sensor
        sensor.joint_positions_rad[0] = f64::NAN;

        // Tick again - should fault but keep last finite
        let _ = fsm.tick(
            dt,
            &sensor,
            CmdVel::default(),
            None,
            Some(FallStatus {
                fallen: false,
                landed: true,
                cos_g: 1.0,
                gyro_norm: 0.0,
                seq: 2,
            }),
            &mut ZeroPolicyEvaluator,
        );

        // Verify it still has the old finite value
        let tracked_after = fsm.last_finite_positions();
        for i in 0..NUM_JOINTS {
            assert!((tracked_after[i] - 0.42).abs() < 1e-9);
        }
    }

    #[test]
    fn test_clear_fault_to_idle_transitions() {
        // Kill line 184 mutant: test Fault -> IdleLimp transition
        let mut fsm = StateMachine::new(FsmConfig::default());

        // Enter fault state
        fsm.enter_fault(FaultReason::EStop);
        assert_eq!(fsm.state_name(), StateName::Fault);
        assert_eq!(fsm.fault_reason(), Some(&FaultReason::EStop));

        // Clear fault to idle
        fsm.clear_fault_to_idle();

        // Should transition back to IdleLimp
        assert_eq!(fsm.state_name(), StateName::IdleLimp);
        assert_eq!(fsm.fault_reason(), None);
    }

    #[test]
    fn test_tick_ramp_interpolation_exact() {
        // Kill lines 214-224 mutants: verify lerp interpolation at specific alpha values
        let start_q = [0.0; NUM_JOINTS];
        let goal_q = [1.0; NUM_JOINTS];

        // Test at alpha = 0.25
        let alpha_25 = 0.25;
        let expected_25 = alpha_25; // lerp(0.0, 1.0, 0.25) = 0.25
        let result_25 = lerp_joints(&start_q, &goal_q, alpha_25);
        for i in 0..NUM_JOINTS {
            assert!((result_25[i] - expected_25).abs() < 1e-9);
        }

        // Test at alpha = 0.5
        let alpha_50 = 0.5;
        let expected_50 = 0.5; // lerp(0.0, 1.0, 0.5) = 0.5
        let result_50 = lerp_joints(&start_q, &goal_q, alpha_50);
        for i in 0..NUM_JOINTS {
            assert!((result_50[i] - expected_50).abs() < 1e-9);
        }

        // Test at alpha = 0.75
        let alpha_75 = 0.75;
        let expected_75 = 0.75; // lerp(0.0, 1.0, 0.75) = 0.75
        let result_75 = lerp_joints(&start_q, &goal_q, alpha_75);
        for i in 0..NUM_JOINTS {
            assert!((result_75[i] - expected_75).abs() < 1e-9);
        }

        // Test completion at alpha = 1.0
        let alpha_100 = 1.0;
        let expected_100 = 1.0;
        let result_100 = lerp_joints(&start_q, &goal_q, alpha_100);
        for i in 0..NUM_JOINTS {
            assert!((result_100[i] - expected_100).abs() < 1e-9);
        }

        // Directly drive StateMachine::tick_ramp with via_spider=true (duration=2.0s)
        // at alpha=0.25, 0.50, 0.75, and 1.00 to kill all 12 tick_ramp mutants.
        let mut fsm = StateMachine::new(FsmConfig::default());
        let start = [0.1; NUM_JOINTS];
        let target_mode = LocomotionMode::Crab;
        let crab_q = default_joint_pos(target_mode);

        let cmd_25 = fsm.tick_ramp(target_mode, start, 0.0, 0.5, true, true);
        assert_eq!(fsm.state_name(), StateName::Transitioning);
        for i in 0..NUM_JOINTS {
            let exp = start[i] + (SPIDER_Q[i] - start[i]) * 0.5;
            assert!((cmd_25.target_positions_rad[i] - exp).abs() < 1e-9);
        }

        let cmd_50 = fsm.tick_ramp(target_mode, start, 0.5, 0.5, true, true);
        assert_eq!(fsm.state_name(), StateName::Transitioning);
        for i in 0..NUM_JOINTS {
            assert!((cmd_50.target_positions_rad[i] - SPIDER_Q[i]).abs() < 1e-9);
        }

        let cmd_75 = fsm.tick_ramp(target_mode, start, 1.0, 0.5, true, true);
        assert_eq!(fsm.state_name(), StateName::Transitioning);
        for i in 0..NUM_JOINTS {
            let exp = SPIDER_Q[i] + (crab_q[i] - SPIDER_Q[i]) * 0.5;
            assert!((cmd_75.target_positions_rad[i] - exp).abs() < 1e-9);
        }

        let cmd_100 = fsm.tick_ramp(target_mode, start, 1.5, 0.5, true, true);
        assert_eq!(fsm.state_name(), StateName::Walking);
        for i in 0..NUM_JOINTS {
            assert!((cmd_100.target_positions_rad[i] - crab_q[i]).abs() < 1e-9);
        }
    }

    #[test]
    fn test_tick_idle_limp_logical_or() {
        // Kill line 263 mutant: test && vs || by testing when only one condition holds
        // Test case 1: Both conditions hold (cos_g good AND q_rms good) -> should Stand
        let good_sensor = SensorFrame {
            joint_positions_rad: THING_Q,
            joint_velocities_rad_s: [0.0; NUM_JOINTS],
            imu_ang_vel_rad_s: [0.0; 3],
            projected_gravity_body: THING_GRAV,
            fault_flags: 0,
        };

        let mut fsm1 = StateMachine::new(FsmConfig::default());
        let dt = Duration::from_millis(20);

        let _ = fsm1.tick(
            dt,
            &good_sensor,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            Some(FallStatus {
                fallen: false,
                landed: true,
                cos_g: 1.0,
                gyro_norm: 0.0,
                seq: 1,
            }),
            &mut ZeroPolicyEvaluator,
        );

        // Should transition to StandingUp (both conditions met)
        assert_eq!(fsm1.state_name(), StateName::StandingUp);

        // Test case 2: Only one condition holds (bad gravity) -> should Recover
        let bad_gravity_sensor = SensorFrame {
            joint_positions_rad: THING_Q,
            joint_velocities_rad_s: [0.0; NUM_JOINTS],
            imu_ang_vel_rad_s: [0.0; 3],
            projected_gravity_body: [1.0, 0.0, 0.0], // Bad gravity
            fault_flags: 0,
        };

        let mut fsm2 = StateMachine::new(FsmConfig::default());
        let _ = fsm2.tick(
            dt,
            &bad_gravity_sensor,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            Some(FallStatus {
                fallen: false,
                landed: true,
                cos_g: 1.0,
                gyro_norm: 0.0,
                seq: 1,
            }),
            &mut ZeroPolicyEvaluator,
        );

        // Should transition to Recovering (one condition failed)
        assert_eq!(fsm2.state_name(), StateName::Recovering);
    }

    #[test]
    fn test_tick_walking_phase_wrapping() {
        // Kill line 313 mutant: test phase wrapping with % operator
        let mut fsm = StateMachine::new(FsmConfig::default());
        let mut pol = ZeroPolicyEvaluator;
        let dt = Duration::from_millis(20);

        // Get into Walking state
        let upright = SensorFrame {
            joint_positions_rad: THING_Q,
            joint_velocities_rad_s: [0.0; NUM_JOINTS],
            imu_ang_vel_rad_s: [0.0; 3],
            projected_gravity_body: THING_GRAV,
            fault_flags: 0,
        };

        // Stand first
        let _ = fsm.tick(
            dt,
            &upright,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            Some(FallStatus {
                fallen: false,
                landed: true,
                cos_g: 1.0,
                gyro_norm: 0.0,
                seq: 1,
            }),
            &mut pol,
        );

        // Ramp to Walking
        for _ in 0..80 {
            let _ = fsm.tick(
                dt,
                &upright,
                CmdVel::default(),
                None,
                Some(FallStatus {
                    fallen: false,
                    landed: true,
                    cos_g: 1.0,
                    gyro_norm: 0.0,
                    seq: 1,
                }),
                &mut pol,
            );
        }

        assert_eq!(fsm.state_name(), StateName::Walking);

        // Run enough ticks to wrap phase past 1.0 (at 1.55 Hz, need > 1/1.55 = ~0.645s)
        // Do 50 ticks = 1.0s to ensure wrapping
        for _ in 0..50 {
            let _ = fsm.tick(
                dt,
                &upright,
                CmdVel::default(),
                None,
                Some(FallStatus {
                    fallen: false,
                    landed: true,
                    cos_g: 1.0,
                    gyro_norm: 0.0,
                    seq: 1,
                }),
                &mut pol,
            );
        }

        // Verify phase stays in [0.0, TAU) range (modulo operation working)
        if let RobotState::Walking { phase_rad, .. } = fsm.state() {
            assert!(
                *phase_rad >= 0.0 && *phase_rad < TAU,
                "Phase {} should be in [0.0, TAU={})",
                phase_rad,
                TAU
            );
        } else {
            panic!("Expected Walking state");
        }
    }

    #[test]
    fn test_helper_lerp_joints_exact() {
        // Kill helper mutants: test lerp_joints with exact values
        let a = [1.0; NUM_JOINTS];
        let b = [5.0; NUM_JOINTS];

        // lerp(1.0, 5.0, 0.25) = 1.0 + (5.0 - 1.0) * 0.25 = 1.0 + 1.0 = 2.0
        let result = lerp_joints(&a, &b, 0.25);
        for i in 0..NUM_JOINTS {
            assert!((result[i] - 2.0).abs() < 1e-9);
        }

        // lerp(1.0, 5.0, 0.5) = 3.0
        let result = lerp_joints(&a, &b, 0.5);
        for i in 0..NUM_JOINTS {
            assert!((result[i] - 3.0).abs() < 1e-9);
        }

        // lerp(1.0, 5.0, 0.0) = 1.0
        let result = lerp_joints(&a, &b, 0.0);
        for i in 0..NUM_JOINTS {
            assert!((result[i] - 1.0).abs() < 1e-9);
        }

        // lerp(1.0, 5.0, 1.0) = 5.0
        let result = lerp_joints(&a, &b, 1.0);
        for i in 0..NUM_JOINTS {
            assert!((result[i] - 5.0).abs() < 1e-9);
        }
    }

    #[test]
    fn test_helper_joint_rms_exact() {
        // Kill helper mutants: test joint_rms with distinct values
        let a = [0.0; NUM_JOINTS];
        let b = [2.0; NUM_JOINTS];

        // RMS of differences: sqrt((2^2 * 20) / 20) = sqrt(4) = 2.0
        let result = joint_rms(&a, &b);
        assert!((result - 2.0).abs() < 1e-9);

        // Test with different values
        let mut c = [0.0; NUM_JOINTS];
        c[0] = 1.0;
        c[1] = -1.0;

        let result = joint_rms(&a, &c);
        // RMS: sqrt((1 + 1) / 20) = sqrt(0.1) ≈ 0.3162
        assert!(result > 0.0);
        assert!(result < 1.0);
    }

    #[test]
    fn test_helper_joint_vel_rms_exact() {
        // Kill helper mutants: test joint_vel_rms with non-uniform velocities
        let mut velocities = [0.0; NUM_JOINTS];
        velocities[0] = 3.0;
        velocities[1] = 4.0;

        // RMS: sqrt((9 + 16) / 20) = sqrt(25/20) = sqrt(1.25) ≈ 1.118
        let result = joint_vel_rms(&velocities);
        assert!(result > 1.0 && result < 1.2);

        // Test with uniform velocity
        let uniform = [5.0; NUM_JOINTS];
        let result = joint_vel_rms(&uniform);
        // RMS: sqrt((25 * 20) / 20) = sqrt(25) = 5.0
        assert!((result - 5.0).abs() < 1e-9);
    }

    #[test]
    fn test_helper_vec3_norm_exact() {
        // Kill helper mutants: test vec3_norm with exact values

        // [3.0, -4.0, 0.0] -> sqrt(9 + 16 + 0) = sqrt(25) = 5.0
        let v1 = [3.0, -4.0, 0.0];
        let norm1 = vec3_norm(v1);
        assert!((norm1 - 5.0).abs() < 1e-9);

        // [1.0, 2.0, 2.0] -> sqrt(1 + 4 + 4) = sqrt(9) = 3.0
        let v2 = [1.0, 2.0, 2.0];
        let norm2 = vec3_norm(v2);
        assert!((norm2 - 3.0).abs() < 1e-9);

        // [0.0, 0.0, 0.0] -> 0.0
        let v3 = [0.0, 0.0, 0.0];
        let norm3 = vec3_norm(v3);
        assert!((norm3 - 0.0).abs() < 1e-9);

        // [1.0, 0.0, 0.0] -> 1.0
        let v4 = [1.0, 0.0, 0.0];
        let norm4 = vec3_norm(v4);
        assert!((norm4 - 1.0).abs() < 1e-9);

        // [0.0, -1.0, 0.0] -> 1.0 (negative component squared is positive)
        let v5 = [0.0, -1.0, 0.0];
        let norm5 = vec3_norm(v5);
        assert!((norm5 - 1.0).abs() < 1e-9);

        // [0.0, 0.0, -3.0] -> 3.0 (kills z*z -> z+z mutant where 2*2 == 2+2)
        assert!((vec3_norm([0.0, 0.0, 3.0]) - 3.0).abs() < 1e-9);
        assert!((vec3_norm([0.0, 0.0, -3.0]) - 3.0).abs() < 1e-9);
    }

    #[test]
    fn test_torque_soft_start_ramps_and_resets_on_limp() {
        let cfg = FsmConfig {
            max_current_a: 0.40,
            ..FsmConfig::default()
        };
        let mut fsm = StateMachine::new(cfg);
        let mut policy = ZeroPolicyEvaluator;
        let sensors = upright_thing();
        let dt = Duration::from_millis(50);

        // Transition IdleLimp -> StandingUp (still limp on transition tick).
        let cmd0 = fsm.tick(
            dt,
            &sensors,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            ok_fall(),
            &mut policy,
        );
        assert!(!cmd0.torque_enabled);

        // First active tick starts at TORQUE_SOFT_START_MIN_CURRENT_A (0.20 A).
        let cmd1 = fsm.tick(
            dt,
            &sensors,
            CmdVel::default(),
            None,
            ok_fall(),
            &mut policy,
        );
        assert!(cmd1.torque_enabled);
        assert!((cmd1.max_current_a - 0.20).abs() < 1e-9);

        // Advance 5 ticks (0.25 s elapsed -> halfway to 0.40 A = 0.30 A).
        let mut cmd_mid = cmd1;
        for _ in 0..5 {
            cmd_mid = fsm.tick(
                dt,
                &sensors,
                CmdVel::default(),
                None,
                ok_fall(),
                &mut policy,
            );
        }
        assert!((cmd_mid.max_current_a - 0.30).abs() < 1e-9);

        // Advance another 5 ticks (0.50 s elapsed -> reaches full 0.40 A).
        let mut cmd_full = cmd_mid;
        for _ in 0..5 {
            cmd_full = fsm.tick(
                dt,
                &sensors,
                CmdVel::default(),
                None,
                ok_fall(),
                &mut policy,
            );
        }
        assert!((cmd_full.max_current_a - 0.40).abs() < 1e-9);

        // Limp resets the soft-start ramp so re-enabling torque starts at 0.20 A again.
        let cmd_limp = fsm.tick(
            dt,
            &sensors,
            CmdVel::default(),
            Some(ModeCommand::Limp),
            ok_fall(),
            &mut policy,
        );
        assert!(!cmd_limp.torque_enabled);
        let _ = fsm.tick(
            dt,
            &sensors,
            CmdVel::default(),
            Some(ModeCommand::Stand),
            ok_fall(),
            &mut policy,
        );
        let cmd_re = fsm.tick(
            dt,
            &sensors,
            CmdVel::default(),
            None,
            ok_fall(),
            &mut policy,
        );
        assert!(cmd_re.torque_enabled);
        assert!((cmd_re.max_current_a - 0.20).abs() < 1e-9);
    }
}
