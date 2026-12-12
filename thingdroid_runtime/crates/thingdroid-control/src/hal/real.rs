//! Real Allegro Hand V6 Force hardware HAL (`libah_v6_core` FastMotion UDP, OpMode 5).
//!
//! Automatically enabled when `build.rs` detects system-installed `ah_v6_core >= 0.3.0`
//! (`cfg(has_ah_v6_core)`). When the SDK is absent at build time, compiles cleanly into
//! a simulation-only stub so `SimHal` and `FakeHal` remain usable without build errors.

use serde::Deserialize;
use thingdroid_core::NUM_JOINTS;
use thingdroid_core::hal::{ActuatorCmd, HalError, RobotHal, SensorFrame};

#[cfg(has_ah_v6_core)]
use std::time::{Duration, Instant};

#[cfg(has_ah_v6_core)]
use crate::hal::ah_v6_ffi::{
    FastStepCmd, FastStepResult, HandFastMotion, HandOptions, HandType, JointStatusBitmask,
    MgmtClient, MotionProtocol, OpMode, SystemMode, configure_realtime_thread,
};

const MAX_SAFE_CURRENT_MA: f64 = 1000.0;
const QUAT_NORM_EPS: f64 = 1e-6;
#[cfg(has_ah_v6_core)]
const MGMT_REBIND_DELAY: Duration = Duration::from_millis(200);

/// Signed orthogonal axis permutation mapping raw IMU vectors into `root_body` frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuAxisMap {
    axes: [(usize, f64); 3],
}

impl ImuAxisMap {
    pub const fn identity() -> Self {
        Self {
            axes: [(0, 1.0), (1, 1.0), (2, 1.0)],
        }
    }

    /// Parse a 3-axis specification such as `["+x", "+y", "+z"]` or `["-y", "+x", "+z"]`.
    /// Rejects unknown labels or duplicate source axes.
    pub fn parse(spec: &[String; 3]) -> Result<Self, String> {
        let mut axes = [(0usize, 1.0f64); 3];
        let mut used = [false; 3];
        for (dst, token) in spec.iter().enumerate() {
            let trimmed = token.trim().to_ascii_lowercase();
            let (sign, axis_char) = match trimmed.as_str() {
                "+x" | "x" => (1.0, 0),
                "-x" => (-1.0, 0),
                "+y" | "y" => (1.0, 1),
                "-y" => (-1.0, 1),
                "+z" | "z" => (1.0, 2),
                "-z" => (-1.0, 2),
                _ => {
                    return Err(format!(
                        "invalid imu_axis_map entry '{token}' at index {dst}; expected one of +x/-x/+y/-y/+z/-z"
                    ));
                }
            };
            if used[axis_char] {
                return Err(format!("duplicate source axis in imu_axis_map: {:?}", spec));
            }
            used[axis_char] = true;
            axes[dst] = (axis_char, sign);
        }
        Ok(Self { axes })
    }

    #[inline]
    pub fn apply(&self, v: [f64; 3]) -> [f64; 3] {
        [
            v[self.axes[0].0] * self.axes[0].1,
            v[self.axes[1].0] * self.axes[1].1,
            v[self.axes[2].0] * self.axes[2].1,
        ]
    }
}

impl Default for ImuAxisMap {
    fn default() -> Self {
        Self::identity()
    }
}

fn default_host() -> String {
    "auto".to_string()
}
fn default_motion_port() -> u16 {
    502
}
fn default_mgmt_port() -> u16 {
    5000
}
fn default_timeout_ms() -> u32 {
    50
}
fn default_init_timeout_ms() -> u32 {
    1500
}
fn default_control_hz() -> u32 {
    50
}
fn default_false() -> bool {
    false
}
fn default_initial_kp() -> u16 {
    250
}
fn default_position_d_gain() -> u16 {
    950
}
fn default_joint_signs() -> [f64; NUM_JOINTS] {
    [1.0; NUM_JOINTS]
}
fn default_joint_offsets_rad() -> [f64; NUM_JOINTS] {
    [0.0; NUM_JOINTS]
}
fn default_imu_axis_map() -> [String; 3] {
    ["+x".to_string(), "+y".to_string(), "+z".to_string()]
}

/// Configuration for [`RealHandHal`] (loaded from `[real_hand]` in `default.toml` and/or CLI).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct RealHandConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_motion_port")]
    pub motion_port: u16,
    #[serde(default = "default_mgmt_port")]
    pub mgmt_port: u16,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u32,
    #[serde(default = "default_init_timeout_ms")]
    pub init_timeout_ms: u32,
    #[serde(default = "default_control_hz")]
    pub control_hz: u32,
    #[serde(default = "default_false")]
    pub pacing_enabled: bool,
    #[serde(default)]
    pub skip_mgmt_init: bool,
    #[serde(default)]
    pub enable_telemetry_broadcast: bool,
    #[serde(default)]
    pub rt_cpu_core: Option<i32>,
    #[serde(default)]
    pub rt_sched_fifo_priority: Option<i32>,
    #[serde(default)]
    pub rt_lock_memory: bool,
    #[serde(default = "default_initial_kp")]
    pub initial_kp: u16,
    #[serde(default = "default_position_d_gain")]
    pub position_d_gain: u16,
    #[serde(default = "default_joint_signs")]
    pub joint_signs: [f64; NUM_JOINTS],
    #[serde(default = "default_joint_offsets_rad")]
    pub joint_offsets_rad: [f64; NUM_JOINTS],
    #[serde(default = "default_imu_axis_map")]
    pub imu_axis_map: [String; 3],
}

impl Default for RealHandConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            motion_port: default_motion_port(),
            mgmt_port: default_mgmt_port(),
            timeout_ms: default_timeout_ms(),
            init_timeout_ms: default_init_timeout_ms(),
            control_hz: default_control_hz(),
            pacing_enabled: default_false(),
            skip_mgmt_init: false,
            enable_telemetry_broadcast: false,
            rt_cpu_core: None,
            rt_sched_fifo_priority: None,
            rt_lock_memory: false,
            initial_kp: default_initial_kp(),
            position_d_gain: default_position_d_gain(),
            joint_signs: default_joint_signs(),
            joint_offsets_rad: default_joint_offsets_rad(),
            imu_axis_map: default_imu_axis_map(),
        }
    }
}

/// Compute unit gravity vector `[0, 0, -1]` projected into IMU body frame from `quat_wxyz`.
pub fn quat_wxyz_to_projected_gravity(q: [f64; 4]) -> Result<[f64; 3], HalError> {
    let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !norm_sq.is_finite() || norm_sq < QUAT_NORM_EPS * QUAT_NORM_EPS {
        return Err(HalError::Comm(format!(
            "invalid IMU quaternion norm^2={norm_sq}"
        )));
    }
    let inv = norm_sq.sqrt().recip();
    let (w, x, y, z) = (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv);
    Ok([
        2.0 * (w * y - x * z),
        -2.0 * (y * z + w * x),
        -(1.0 - 2.0 * (x * x + y * y)),
    ])
}

/// Convert phase-current ceiling in amperes to safe `i16` milliamperes (`0..=1000 mA`).
#[inline]
pub fn clamp_current_ma(max_current_a: f64, torque_enabled: bool) -> i16 {
    if !torque_enabled || !max_current_a.is_finite() || max_current_a <= 0.0 {
        return 0;
    }
    (max_current_a * 1000.0)
        .round()
        .clamp(0.0, MAX_SAFE_CURRENT_MA) as i16
}

/// Bitmask of critical motor hardware protection errors in `JointStatusBitmask`:
/// bit 0 (overload), bit 1 (electrical_shock), bit 2 (overheat), bit 3 (input_voltage).
pub const JOINT_STATUS_CRITICAL_MASK: u16 = 0x000F;
/// Bitmask of per-finger UART communication error flags in `JointStatusBitmask` (bits 4..8).
pub const JOINT_STATUS_COMM_ERR_MASK: u16 = 0x01F0;
/// Number of consecutive pure UART comm-error samples before latching a hard `HardwareFault`.
pub const UART_COMM_DEBOUNCE_TICKS: u8 = 3;

/// Pack 16-bit firmware `fault_flags` (upper) and 14-bit `joint_status` error mask (lower).
#[inline]
pub const fn pack_hardware_fault(fault_flags: u16, joint_status_raw: u16) -> u32 {
    ((fault_flags as u32) << 16) | ((joint_status_raw & 0x3FFF) as u32)
}

/// Returns `true` when the hardware status contains ONLY per-finger UART communication
/// error flags (bits 4..8, plus finger-presence bits 9..13) with zero critical motor
/// protection errors (bits 0..3) and zero firmware `fault_flags`.
#[inline]
pub const fn is_transient_uart_comm_only(fault_flags: u16, joint_status_raw: u16) -> bool {
    fault_flags == 0
        && (joint_status_raw & JOINT_STATUS_CRITICAL_MASK) == 0
        && (joint_status_raw & JOINT_STATUS_COMM_ERR_MASK) != 0
}

/// Parse `ip -o -4 addr show up scope global` output into unique `/24` IPv4 prefixes,
/// skipping virtual container/bridge interfaces (`docker*`, `br-*`, `veth*`, `virbr*`).
pub fn parse_ip_addr_subnets(output: &str) -> Vec<[u8; 3]> {
    let mut prefixes = Vec::new();
    for line in output.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 4 {
            continue;
        }
        let iface = parts[1];
        if iface.starts_with("docker")
            || iface.starts_with("br-")
            || iface.starts_with("veth")
            || iface.starts_with("virbr")
        {
            continue;
        }
        let Some(ip_str) = parts[3].split('/').next() else {
            continue;
        };
        if let Ok(ipv4) = ip_str.parse::<std::net::Ipv4Addr>() {
            let o = ipv4.octets();
            let prefix = [o[0], o[1], o[2]];
            if !prefixes.contains(&prefix) {
                prefixes.push(prefix);
            }
        }
    }
    prefixes
}

#[cfg(has_ah_v6_core)]
fn probe_hand_mgmt(
    ip: std::net::Ipv4Addr,
    port: u16,
    timeout: Duration,
) -> Option<(String, String)> {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};

    const HAND_MGMT_MAGIC: u16 = 0x4D47;
    const CMD_GET_BUILD_INFO: u8 = 0x04;

    let addr = SocketAddr::from((ip, port));
    let mut stream = TcpStream::connect_timeout(&addr, timeout).ok()?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let _ = stream.set_nodelay(true);

    let req = [
        (HAND_MGMT_MAGIC & 0xFF) as u8,
        (HAND_MGMT_MAGIC >> 8) as u8,
        CMD_GET_BUILD_INFO,
        0,
    ];
    stream.write_all(&req).ok()?;
    let mut resp = [0u8; 32];
    stream.read_exact(&mut resp).ok()?;
    let magic = u16::from_le_bytes([resp[0], resp[1]]);
    if magic != HAND_MGMT_MAGIC || resp[2] != CMD_GET_BUILD_INFO || resp[3] != 0x00 {
        return None;
    }
    let sn_end = resp[24..32].iter().position(|&b| b == 0).unwrap_or(8);
    let serial = String::from_utf8_lossy(&resp[24..24 + sn_end]).into_owned();
    let serial = if serial.is_empty() {
        "unknown".to_string()
    } else {
        serial
    };
    Some((ip.to_string(), serial))
}

/// Auto-discover an Allegro Hand V6 on local `/24` IPv4 subnets (plus `127.0.0.1..=4`)
/// via parallel HandMgmt TCP (`mgmt_port`, default 5000) `GetBuildInfo(0x04)` probes.
#[cfg(has_ah_v6_core)]
pub fn discover_hand_ip(mgmt_port: u16, timeout_ms: u32) -> Result<String, HalError> {
    use std::net::Ipv4Addr;
    use std::sync::Mutex;

    let mut candidates: Vec<Ipv4Addr> = (1..=4).map(|d| Ipv4Addr::new(127, 0, 0, d)).collect();
    if let Ok(out) = std::process::Command::new("ip")
        .args(["-o", "-4", "addr", "show", "up", "scope", "global"])
        .output()
        && out.status.success()
    {
        let stdout = String::from_utf8_lossy(&out.stdout);
        for [a, b, c] in parse_ip_addr_subnets(&stdout) {
            for d in 1u8..=254u8 {
                candidates.push(Ipv4Addr::new(a, b, c, d));
            }
        }
    }

    let timeout = Duration::from_millis(u64::from(timeout_ms.clamp(50, 500)));
    let found: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
    let worker_count = candidates.len().clamp(1, 64);
    let chunk_size = candidates.len().div_ceil(worker_count);

    std::thread::scope(|s| {
        for chunk in candidates.chunks(chunk_size) {
            let found_ref = &found;
            s.spawn(move || {
                for &ip in chunk {
                    if let Some(hit) = probe_hand_mgmt(ip, mgmt_port, timeout) {
                        found_ref.lock().unwrap().push(hit);
                    }
                }
            });
        }
    });

    let mut hits = found.into_inner().unwrap();
    hits.sort_by(|a, b| a.0.cmp(&b.0));

    match hits.len() {
        0 => Err(HalError::Comm(format!(
            "no Allegro Hand V6 discovered on local subnets (TCP port {mgmt_port}); specify --real-host <IP>"
        ))),
        1 => {
            let (ip, serial) = hits.remove(0);
            tracing::info!(ip = %ip, serial = %serial, port = mgmt_port, "auto-discovered Allegro Hand V6");
            Ok(ip)
        }
        _ => {
            let list: Vec<String> = hits
                .into_iter()
                .map(|(ip, sn)| format!("{ip} (serial={sn})"))
                .collect();
            Err(HalError::Comm(format!(
                "multiple Allegro Hand V6 devices discovered [{}]; specify --real-host <IP>",
                list.join(", ")
            )))
        }
    }
}

pub struct RealHandHal {
    config: RealHandConfig,
    resolved_host: String,
    #[cfg(has_ah_v6_core)]
    hand: Option<HandFastMotion>,
    #[cfg(has_ah_v6_core)]
    axis_map: ImuAxisMap,
    #[cfg(has_ah_v6_core)]
    applied_kp: u16,
    #[cfg(has_ah_v6_core)]
    applied_kd: u16,
    #[cfg(has_ah_v6_core)]
    rt_configured: bool,
    #[cfg(has_ah_v6_core)]
    prev_sample_positions_rad: [f64; NUM_JOINTS],
    #[cfg(has_ah_v6_core)]
    prev_sample_at: Option<Instant>,
    #[cfg(has_ah_v6_core)]
    last_rtt_us: u32,
    #[cfg(has_ah_v6_core)]
    consecutive_comm_errors: u8,
}

impl RealHandHal {
    /// Returns `true` if `libah_v6_core >= 0.3.0` was detected at build time.
    pub const fn is_supported() -> bool {
        cfg!(has_ah_v6_core)
    }

    pub fn new(host: impl Into<String>, motion_port: u16) -> Self {
        let config = RealHandConfig {
            host: host.into(),
            motion_port,
            ..RealHandConfig::default()
        };
        Self::from_config(config)
    }

    pub fn from_config(config: RealHandConfig) -> Self {
        let resolved_host = config.host.clone();
        Self {
            config,
            resolved_host,
            #[cfg(has_ah_v6_core)]
            hand: None,
            #[cfg(has_ah_v6_core)]
            axis_map: ImuAxisMap::identity(),
            #[cfg(has_ah_v6_core)]
            applied_kp: 0,
            #[cfg(has_ah_v6_core)]
            applied_kd: 0,
            #[cfg(has_ah_v6_core)]
            rt_configured: false,
            #[cfg(has_ah_v6_core)]
            prev_sample_positions_rad: [0.0; NUM_JOINTS],
            #[cfg(has_ah_v6_core)]
            prev_sample_at: None,
            #[cfg(has_ah_v6_core)]
            last_rtt_us: 0,
            #[cfg(has_ah_v6_core)]
            consecutive_comm_errors: 0,
        }
    }

    pub fn config(&self) -> &RealHandConfig {
        &self.config
    }

    pub fn resolved_host(&self) -> &str {
        &self.resolved_host
    }

    /// Assert or release hardware E-Stop over FastMotion UDP.
    #[cfg(has_ah_v6_core)]
    pub fn set_estop(&mut self, enabled: bool) -> Result<(), HalError> {
        let hand = self
            .hand
            .as_mut()
            .ok_or_else(|| HalError::Comm("RealHandHal not connected".into()))?;
        hand.set_estop(enabled)
            .map_err(|e| HalError::Comm(format!("FastMotion set_estop failed: {e}")))
    }

    #[cfg(not(has_ah_v6_core))]
    pub fn set_estop(&mut self, _enabled: bool) -> Result<(), HalError> {
        Err(HalError::NotImplemented(
            "ah-v6-sdk not installed at build time; simulation-only build",
        ))
    }

    #[cfg(has_ah_v6_core)]
    pub fn last_rtt_us(&self) -> u32 {
        self.last_rtt_us
    }

    #[cfg(not(has_ah_v6_core))]
    pub fn last_rtt_us(&self) -> u32 {
        0
    }

    /// Read a passive torque-OFF sensor snapshot without sending actuator targets.
    /// Used by `thingdroid-hal-check` for safe joint and IMU axis verification.
    #[cfg(has_ah_v6_core)]
    pub fn read_passive_frame(&mut self) -> Result<SensorFrame, HalError> {
        let res = {
            let hand = self.hand.as_mut().ok_or_else(|| {
                HalError::Comm("RealHandHal not connected (call hello first)".into())
            })?;
            hand.read_full_state()
                .map_err(|e| HalError::Comm(format!("FastMotion read_full_state failed: {e}")))?
        };
        self.last_rtt_us = res.rtt_us;
        self.check_feedback_health(&res, true)?;
        self.build_sensor_frame(&res, Instant::now())
    }

    #[cfg(not(has_ah_v6_core))]
    pub fn read_passive_frame(&mut self) -> Result<SensorFrame, HalError> {
        Err(HalError::NotImplemented(
            "ah-v6-sdk not installed at build time; simulation-only build",
        ))
    }

    #[cfg(has_ah_v6_core)]
    fn maybe_configure_realtime_thread(&mut self) {
        if self.rt_configured {
            return;
        }
        self.rt_configured = true;
        if self.config.rt_cpu_core.is_none()
            && self.config.rt_sched_fifo_priority.is_none()
            && !self.config.rt_lock_memory
        {
            return;
        }
        if let Err(e) = configure_realtime_thread(
            self.config.rt_cpu_core,
            self.config.rt_sched_fifo_priority,
            self.config.rt_lock_memory,
        ) {
            tracing::warn!(
                cpu_core = ?self.config.rt_cpu_core,
                fifo_prio = ?self.config.rt_sched_fifo_priority,
                lock_memory = self.config.rt_lock_memory,
                "realtime thread configuration failed (continuing non-RT): {e}"
            );
        }
    }

    #[cfg(has_ah_v6_core)]
    fn check_feedback_health(
        &mut self,
        res: &FastStepResult,
        count_transient: bool,
    ) -> Result<(), HalError> {
        // Note: `res.finger_valid` is the fingertip tactile sensor validity mask
        // (`tactile.finger_valid_mask`), NOT motor bus health. Motor communication
        // and hardware errors are reported via `res.joint_status` (bits 0..13) and
        // `res.fault_flags`.
        let packed = pack_hardware_fault(res.fault_flags, res.joint_status.0);
        if packed == 0 {
            if count_transient {
                self.consecutive_comm_errors = 0;
            }
            return Ok(());
        }
        if is_transient_uart_comm_only(res.fault_flags, res.joint_status.0) {
            if !count_transient {
                return Ok(());
            }
            self.consecutive_comm_errors = self.consecutive_comm_errors.saturating_add(1);
            if self.consecutive_comm_errors < UART_COMM_DEBOUNCE_TICKS {
                tracing::warn!(
                    packed = format_args!("0x{packed:08x}"),
                    count = self.consecutive_comm_errors,
                    threshold = UART_COMM_DEBOUNCE_TICKS,
                    "transient per-finger UART comm error debounced"
                );
                return Ok(());
            }
        }
        Err(HalError::HardwareFault(packed))
    }

    #[cfg(has_ah_v6_core)]
    fn apply_joint_forward(&self, hw_positions: [f64; NUM_JOINTS]) -> [f64; NUM_JOINTS] {
        let mut out = [0.0; NUM_JOINTS];
        for i in 0..NUM_JOINTS {
            out[i] =
                hw_positions[i] * self.config.joint_signs[i] + self.config.joint_offsets_rad[i];
        }
        out
    }

    #[cfg(has_ah_v6_core)]
    fn apply_joint_inverse(&self, body_targets: [f64; NUM_JOINTS]) -> [f64; NUM_JOINTS] {
        let mut out = [0.0; NUM_JOINTS];
        for i in 0..NUM_JOINTS {
            let sign = if self.config.joint_signs[i] < 0.0 {
                -1.0
            } else {
                1.0
            };
            out[i] = (body_targets[i] - self.config.joint_offsets_rad[i]) * sign;
        }
        out
    }

    #[cfg(has_ah_v6_core)]
    fn build_sensor_frame(
        &mut self,
        res: &FastStepResult,
        sample_at: Instant,
    ) -> Result<SensorFrame, HalError> {
        let positions = self.apply_joint_forward(res.positions_rad);

        // Compute fresh 50 Hz finite-difference velocities directly (no extra artificial 1-tick lag,
        // since FastMotion `step_full()` feedback and backward finite difference already carry ~1.5-tick phase lag).
        let mut current_velocities = [0.0; NUM_JOINTS];
        if let Some(prev_at) = self.prev_sample_at {
            let dt = sample_at.saturating_duration_since(prev_at).as_secs_f64();
            if dt > 1e-6 {
                for i in 0..NUM_JOINTS {
                    current_velocities[i] = (positions[i] - self.prev_sample_positions_rad[i]) / dt;
                }
            }
        }
        self.prev_sample_positions_rad = positions;
        self.prev_sample_at = Some(sample_at);

        let raw_gravity = quat_wxyz_to_projected_gravity(res.imu_quat_wxyz)?;
        let projected_gravity_body = self.axis_map.apply(raw_gravity);
        let imu_ang_vel_rad_s = self.axis_map.apply(res.imu_gyro_rad_s);
        let raw_fault_flags = pack_hardware_fault(
            res.fault_flags,
            res.joint_status.0 & JointStatusBitmask::ERROR_MASK,
        );
        // Mirror `check_feedback_health` debounce so a single transient UART comm glitch
        // (bits 4..8 only) does not immediately latch FSM Fault before reaching threshold.
        let fault_flags = if is_transient_uart_comm_only(res.fault_flags, res.joint_status.0)
            && self.consecutive_comm_errors < UART_COMM_DEBOUNCE_TICKS
        {
            0
        } else {
            raw_fault_flags
        };

        let frame = SensorFrame {
            joint_positions_rad: positions,
            joint_velocities_rad_s: current_velocities,
            imu_ang_vel_rad_s,
            projected_gravity_body,
            fault_flags,
        };
        if !frame.is_finite() {
            return Err(HalError::Comm(
                "non-finite sensor values received from Allegro Hand V6".into(),
            ));
        }
        Ok(frame)
    }

    #[cfg(has_ah_v6_core)]
    fn send_fast_cmd(
        &mut self,
        cmd: &ActuatorCmd,
        count_transient: bool,
    ) -> Result<FastStepResult, HalError> {
        self.maybe_configure_realtime_thread();

        // Skip PID gain writes when torque is disabled so fail-safe limp commands
        // are never blocked by an extra UDP round-trip.
        if cmd.torque_enabled
            && (cmd.position_p_gain != self.applied_kp || cmd.position_d_gain != self.applied_kd)
        {
            let kp = cmd.position_p_gain;
            let kd = cmd.position_d_gain;
            let hand = self
                .hand
                .as_mut()
                .ok_or_else(|| HalError::Comm("RealHandHal not connected".into()))?;
            hand.set_pid_gains(&[kp; NUM_JOINTS], &[0; NUM_JOINTS], &[kd; NUM_JOINTS])
                .map_err(|e| HalError::Comm(format!("FastMotion set_pid_gains failed: {e}")))?;
            self.applied_kp = kp;
            self.applied_kd = kd;
        }

        let goal_positions_rad = self.apply_joint_inverse(cmd.target_positions_rad);
        let cur_ma = clamp_current_ma(cmd.max_current_a, cmd.torque_enabled);
        let fast_cmd = FastStepCmd {
            goal_positions_rad,
            goal_currents_ma: [cur_ma; NUM_JOINTS],
            torque_enabled: cmd.torque_enabled,
            estop: false,
            op_mode: OpMode::PositionControl,
        };

        let step_res = {
            let hand = self
                .hand
                .as_mut()
                .ok_or_else(|| HalError::Comm("RealHandHal not connected".into()))?;
            hand.step_full(&fast_cmd)
                .map_err(|e| HalError::Comm(format!("FastMotion step_full failed: {e}")))?
        };
        self.last_rtt_us = step_res.rtt_us;
        self.check_feedback_health(&step_res, count_transient)?;
        Ok(step_res)
    }
}

#[cfg(has_ah_v6_core)]
impl RobotHal for RealHandHal {
    fn hello(&mut self) -> Result<(), HalError> {
        self.axis_map = ImuAxisMap::parse(&self.config.imu_axis_map)
            .map_err(|e| HalError::Comm(format!("invalid RealHandConfig: {e}")))?;

        let target_host =
            if self.config.host.is_empty() || self.config.host.eq_ignore_ascii_case("auto") {
                discover_hand_ip(self.config.mgmt_port, 200)?
            } else {
                self.config.host.clone()
            };
        self.resolved_host = target_host.clone();

        if !self.config.skip_mgmt_init {
            let mut mgmt = MgmtClient::connect(
                &target_host,
                self.config.mgmt_port,
                self.config.init_timeout_ms,
            )
            .map_err(|e| HalError::Comm(format!("HandMgmt TCP connect failed: {e}")))?;

            match mgmt.get_build_info() {
                Ok(info) => {
                    tracing::info!(
                        host = %target_host,
                        fw = %format!("{}.{}.{}", info.semver_major, info.semver_minor, info.semver_patch),
                        sha = %info.git_sha,
                        serial = %info.serial_number,
                        "HandMgmt connected"
                    );
                }
                Err(e) => {
                    tracing::warn!("HandMgmt get_build_info failed (continuing): {e}");
                }
            }

            mgmt.set_system_mode(SystemMode::Bridge).map_err(|e| {
                HalError::Comm(format!("HandMgmt set_system_mode(Bridge) failed: {e}"))
            })?;
            mgmt.set_motion_protocol(MotionProtocol::FastMotionUdp)
                .map_err(|e| {
                    HalError::Comm(format!(
                        "HandMgmt set_motion_protocol(FastMotionUdp) failed: {e}"
                    ))
                })?;
            drop(mgmt);
            std::thread::sleep(MGMT_REBIND_DELAY);
        }

        let opts = HandOptions {
            ip_address: target_host.clone(),
            motion_port: self.config.motion_port,
            mgmt_port: self.config.mgmt_port,
            slave_id: 1,
            timeout_ms: self.config.timeout_ms,
            enable_telemetry_broadcast: self.config.enable_telemetry_broadcast,
            telemetry_namespace: "thingdroid".to_string(),
            telemetry_domain_id: 0,
            enable_mgmt_polling: false,
        };

        let mut hand = HandFastMotion::connect(&opts)
            .map_err(|e| HalError::Comm(format!("FastMotion UDP connect failed: {e}")))?;

        let dev = hand
            .device_info()
            .map_err(|e| HalError::Comm(format!("FastMotion device_info failed: {e}")))?;
        if dev.hand_type != Some(HandType::Right) {
            return Err(HalError::ProtocolMismatch {
                expected: "HandType::Right (1)".to_string(),
                got: format!("{:?} (raw={})", dev.hand_type, dev.hand_type_raw),
            });
        }

        let kp = self.config.initial_kp;
        let kd = self.config.position_d_gain;
        hand.set_pid_gains(&[kp; NUM_JOINTS], &[0; NUM_JOINTS], &[kd; NUM_JOINTS])
            .map_err(|e| HalError::Comm(format!("FastMotion set_pid_gains failed: {e}")))?;

        let init = hand.read_full_state().map_err(|e| {
            HalError::Comm(format!("FastMotion initial read_full_state failed: {e}"))
        })?;

        self.applied_kp = kp;
        self.applied_kd = kd;
        self.last_rtt_us = init.rtt_us;
        self.consecutive_comm_errors = 0;
        self.prev_sample_positions_rad = self.apply_joint_forward(init.positions_rad);
        self.prev_sample_at = Some(Instant::now());
        self.hand = Some(hand);

        tracing::info!(
            host = %self.resolved_host,
            motion_port = self.config.motion_port,
            fw = format_args!("0x{:04X}", dev.firmware_version),
            serial = %dev.serial_number,
            kp,
            kd,
            rtt_us = init.rtt_us,
            "RealHandHal FastMotion UDP handshake succeeded"
        );
        Ok(())
    }

    fn read_sensors(&mut self) -> Result<SensorFrame, HalError> {
        self.maybe_configure_realtime_thread();
        let fresh = {
            let hand = self
                .hand
                .as_mut()
                .ok_or_else(|| HalError::Comm("RealHandHal not connected".into()))?;
            hand.read_full_state()
                .map_err(|e| HalError::Comm(format!("FastMotion read_full_state failed: {e}")))?
        };
        self.last_rtt_us = fresh.rtt_us;
        self.check_feedback_health(&fresh, true)?;
        self.build_sensor_frame(&fresh, Instant::now())
    }

    fn write_cmd(&mut self, cmd: &ActuatorCmd) -> Result<(), HalError> {
        let _ = self.send_fast_cmd(cmd, false)?;
        Ok(())
    }

    fn step(&mut self, cmd: &ActuatorCmd) -> Result<SensorFrame, HalError> {
        let step_res = self.send_fast_cmd(cmd, true)?;
        self.build_sensor_frame(&step_res, Instant::now())
    }

    fn set_torque(&mut self, enabled: bool) -> Result<(), HalError> {
        let hand = self
            .hand
            .as_mut()
            .ok_or_else(|| HalError::Comm("RealHandHal not connected".into()))?;
        hand.set_torque_enabled(enabled)
            .map_err(|e| HalError::Comm(format!("FastMotion set_torque_enabled failed: {e}")))
    }

    fn clear_fault(&mut self) -> Result<(), HalError> {
        let res = {
            let hand = self
                .hand
                .as_mut()
                .ok_or_else(|| HalError::Comm("RealHandHal not connected".into()))?;
            hand.set_estop(false)
                .map_err(|e| HalError::Comm(format!("FastMotion set_estop(false) failed: {e}")))?;
            hand.read_full_state()
                .map_err(|e| HalError::Comm(format!("FastMotion read_full_state failed: {e}")))?
        };
        self.last_rtt_us = res.rtt_us;
        self.consecutive_comm_errors = 0;
        self.prev_sample_positions_rad = self.apply_joint_forward(res.positions_rad);
        self.prev_sample_at = Some(Instant::now());
        self.check_feedback_health(&res, true)
    }
}

#[cfg(not(has_ah_v6_core))]
impl RobotHal for RealHandHal {
    fn hello(&mut self) -> Result<(), HalError> {
        tracing::warn!(
            host = %self.config.host,
            motion_port = self.config.motion_port,
            "RealHandHal unavailable: ah-v6-sdk (>=0.3.0) was not installed at build time"
        );
        Err(HalError::NotImplemented(
            "ah-v6-sdk not installed at build time; simulation-only build",
        ))
    }

    fn read_sensors(&mut self) -> Result<SensorFrame, HalError> {
        Err(HalError::NotImplemented(
            "ah-v6-sdk not installed at build time; simulation-only build",
        ))
    }

    fn write_cmd(&mut self, _cmd: &ActuatorCmd) -> Result<(), HalError> {
        Err(HalError::NotImplemented(
            "ah-v6-sdk not installed at build time; simulation-only build",
        ))
    }

    fn step(&mut self, _cmd: &ActuatorCmd) -> Result<SensorFrame, HalError> {
        Err(HalError::NotImplemented(
            "ah-v6-sdk not installed at build time; simulation-only build",
        ))
    }

    fn set_torque(&mut self, _enabled: bool) -> Result<(), HalError> {
        Err(HalError::NotImplemented(
            "ah-v6-sdk not installed at build time; simulation-only build",
        ))
    }

    fn clear_fault(&mut self) -> Result<(), HalError> {
        Err(HalError::NotImplemented(
            "ah-v6-sdk not installed at build time; simulation-only build",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imu_axis_map_parses_valid_and_rejects_duplicates() {
        let map = ImuAxisMap::parse(&["-y".into(), "+x".into(), "-z".into()]).unwrap();
        assert_eq!(map.apply([1.0, 2.0, 3.0]), [-2.0, 1.0, -3.0]);

        assert!(ImuAxisMap::parse(&["+x".into(), "-x".into(), "+z".into()]).is_err());
        assert!(ImuAxisMap::parse(&["+x".into(), "+w".into(), "+z".into()]).is_err());
    }

    #[test]
    fn quat_to_projected_gravity_matches_canonical_orientations() {
        let g_flat = quat_wxyz_to_projected_gravity([1.0, 0.0, 0.0, 0.0]).unwrap();
        assert!((g_flat[0]).abs() < 1e-12);
        assert!((g_flat[1]).abs() < 1e-12);
        assert!((g_flat[2] + 1.0).abs() < 1e-12);

        // +90 deg around Y -> body +X points down ([+1, 0, 0])
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let g_y90 = quat_wxyz_to_projected_gravity([s, 0.0, s, 0.0]).unwrap();
        assert!((g_y90[0] - 1.0).abs() < 1e-12);
        assert!(g_y90[1].abs() < 1e-12);
        assert!(g_y90[2].abs() < 1e-12);

        // Zero quaternion must fail safely
        assert!(quat_wxyz_to_projected_gravity([0.0, 0.0, 0.0, 0.0]).is_err());
    }

    #[test]
    fn current_clamping_and_fault_packing_invariants() {
        assert_eq!(clamp_current_ma(0.80, false), 0);
        assert_eq!(clamp_current_ma(0.80, true), 800);

        // Pure per-finger UART comm glitches (bits 4..8 + presence bits 9..13) are transient
        assert!(is_transient_uart_comm_only(0, 0x0420)); // index comm
        assert!(is_transient_uart_comm_only(0, 0x1080)); // ring comm
        assert!(is_transient_uart_comm_only(0, 0x2100)); // pinky comm
        // Critical motor errors (bits 0..3) and firmware fault_flags must NEVER be debounced
        assert!(!is_transient_uart_comm_only(0, 0x1001)); // ring overload
        assert!(!is_transient_uart_comm_only(0, 0x2001)); // pinky overload
        assert!(!is_transient_uart_comm_only(0, 0x0421)); // index comm + overload
        assert!(!is_transient_uart_comm_only(0x0100, 0x0000)); // IMU fault_flags
        assert!(!is_transient_uart_comm_only(0, 0x0000)); // clean
        assert_eq!(clamp_current_ma(1.50, true), 1000);
        assert_eq!(clamp_current_ma(-0.5, true), 0);
        assert_eq!(clamp_current_ma(f64::NAN, true), 0);

        assert_eq!(pack_hardware_fault(0x0042, 0xC005), 0x0042_0005);
        assert_eq!(pack_hardware_fault(0, 0xC000), 0);
    }

    #[test]
    fn parse_ip_addr_subnets_filters_virtual_interfaces_and_deduplicates() {
        let sample = "\
2: enp3s0    inet 192.168.40.10/24 brd 192.168.40.255 scope global enp3s0
3: docker0   inet 172.17.0.1/16 brd 172.17.255.255 scope global docker0
4: br-abc    inet 172.18.0.1/16 scope global br-abc
5: wlan0     inet 192.168.1.55/24 scope global wlan0
6: enp3s0    inet 192.168.40.11/24 scope global enp3s0
";
        let prefixes = parse_ip_addr_subnets(sample);
        assert_eq!(prefixes, vec![[192, 168, 40], [192, 168, 1]]);
    }

    #[cfg(not(has_ah_v6_core))]
    #[test]
    fn simulation_only_build_returns_not_implemented() {
        assert!(!RealHandHal::is_supported());
        let mut hal = RealHandHal::new("127.0.0.1", 502);
        assert!(matches!(hal.hello(), Err(HalError::NotImplemented(_))));
        let cmd = ActuatorCmd::limp([0.0; NUM_JOINTS], 250, 950, 0.8);
        assert!(matches!(hal.step(&cmd), Err(HalError::NotImplemented(_))));
        assert!(matches!(
            hal.set_torque(false),
            Err(HalError::NotImplemented(_))
        ));
        assert!(matches!(
            hal.clear_fault(),
            Err(HalError::NotImplemented(_))
        ));
    }

    #[cfg(has_ah_v6_core)]
    mod mock_integration {
        use super::*;
        use std::io::{Read, Write};
        use std::net::{TcpListener, UdpSocket};
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        use std::sync::{Arc, Mutex};
        use std::thread;

        fn crc16_ccitt(data: &[u8]) -> u16 {
            let mut crc: u16 = 0xFFFF;
            for &b in data {
                crc ^= (b as u16) << 8;
                for _ in 0..8 {
                    if (crc & 0x8000) != 0 {
                        crc = (crc << 1) ^ 0x1021;
                    } else {
                        crc <<= 1;
                    }
                }
            }
            crc
        }

        struct MockState {
            hand_type: u16,
            fault_flags: u16,
            joint_status: u16,
            finger_valid: u8,
            pid_writes: u32,
            last_kp: [u16; NUM_JOINTS],
            last_ki: [u16; NUM_JOINTS],
            last_kd: [u16; NUM_JOINTS],
            last_goal_cur: [i16; NUM_JOINTS],
            saw_torque_off_write: bool,
            saw_estop_clear: bool,
            saw_mgmt_bridge: bool,
            saw_mgmt_fast_udp: bool,
        }

        impl Default for MockState {
            fn default() -> Self {
                Self {
                    hand_type: 1, // Right
                    fault_flags: 0,
                    joint_status: 0,
                    finger_valid: 0x1F,
                    pid_writes: 0,
                    last_kp: [0; NUM_JOINTS],
                    last_ki: [0; NUM_JOINTS],
                    last_kd: [0; NUM_JOINTS],
                    last_goal_cur: [0; NUM_JOINTS],
                    saw_torque_off_write: false,
                    saw_estop_clear: false,
                    saw_mgmt_bridge: false,
                    saw_mgmt_fast_udp: false,
                }
            }
        }

        struct MockHandServer {
            mgmt_port: u16,
            motion_port: u16,
            stop: Arc<AtomicBool>,
            state: Arc<Mutex<MockState>>,
            threads: Vec<thread::JoinHandle<()>>,
        }

        impl MockHandServer {
            fn spawn(initial: MockState) -> Self {
                let stop = Arc::new(AtomicBool::new(false));
                let state = Arc::new(Mutex::new(initial));

                let tcp = TcpListener::bind("127.0.0.1:0").expect("bind mock TCP");
                tcp.set_nonblocking(true).expect("nonblocking TCP");
                let mgmt_port = tcp.local_addr().unwrap().port();

                let udp = UdpSocket::bind("127.0.0.1:0").expect("bind mock UDP");
                udp.set_read_timeout(Some(Duration::from_millis(30)))
                    .expect("UDP timeout");
                let motion_port = udp.local_addr().unwrap().port();

                let stop_tcp = Arc::clone(&stop);
                let state_tcp = Arc::clone(&state);
                let tcp_thread = thread::spawn(move || {
                    while !stop_tcp.load(Ordering::Relaxed) {
                        match tcp.accept() {
                            Ok((mut stream, _)) => {
                                let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
                                let mut req = [0u8; 4];
                                while stream.read_exact(&mut req).is_ok() {
                                    if u16::from_le_bytes([req[0], req[1]]) != 0x4D47 {
                                        break;
                                    }
                                    match req[2] {
                                        0x01 => {
                                            if req[3] == 0 {
                                                state_tcp.lock().unwrap().saw_mgmt_bridge = true;
                                            }
                                            let _ = stream.write_all(&[0x47, 0x4D, 0x01, 0x00]);
                                        }
                                        0x02 => {
                                            if req[3] == 1 {
                                                state_tcp.lock().unwrap().saw_mgmt_fast_udp = true;
                                            }
                                            let _ = stream.write_all(&[0x47, 0x4D, 0x02, 0x00]);
                                        }
                                        0x04 => {
                                            let mut resp = [0u8; 32];
                                            resp[0..2].copy_from_slice(&0x4D47u16.to_le_bytes());
                                            resp[2] = 0x04;
                                            resp[12..20].copy_from_slice(b"test1234");
                                            resp[20] = 0;
                                            resp[21] = 3;
                                            resp[22] = 0;
                                            resp[24..32].copy_from_slice(b"AH6RMOCK");
                                            let _ = stream.write_all(&resp);
                                        }
                                        _ => break,
                                    }
                                }
                            }
                            Err(_) => thread::sleep(Duration::from_millis(10)),
                        }
                    }
                });

                let stop_udp = Arc::clone(&stop);
                let state_udp = Arc::clone(&state);
                let udp_thread = thread::spawn(move || {
                    let mut buf = [0u8; 256];
                    let mut seq: u32 = 0;
                    let tick = AtomicU32::new(0);
                    while !stop_udp.load(Ordering::Relaxed) {
                        let Ok((n, peer)) = udp.recv_from(&mut buf) else {
                            continue;
                        };
                        if n < 16 || u16::from_le_bytes([buf[0], buf[1]]) != 0x5AA5 {
                            continue;
                        }
                        let msg_type = buf[2];
                        let status_byte = buf[3];
                        let req_seq = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
                        let echo_ts = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
                        seq = seq.wrapping_add(1);

                        match msg_type {
                            0x08 if n >= 20 => {
                                let hand_type = state_udp.lock().unwrap().hand_type;
                                let mut resp = [0u8; 32];
                                resp[0..2].copy_from_slice(&0x5AA5u16.to_le_bytes());
                                resp[2] = 0x09;
                                resp[4..8].copy_from_slice(&seq.to_le_bytes());
                                resp[8..12].copy_from_slice(&req_seq.to_le_bytes());
                                resp[12..16].copy_from_slice(&echo_ts.to_le_bytes());
                                resp[16..18].copy_from_slice(&0x0001u16.to_le_bytes());
                                resp[18..20].copy_from_slice(&0x0603u16.to_le_bytes());
                                resp[20..22].copy_from_slice(&hand_type.to_le_bytes());
                                resp[22..30].copy_from_slice(b"AH6RMOCK");
                                let crc = crc16_ccitt(&resp[..30]);
                                resp[30..32].copy_from_slice(&crc.to_le_bytes());
                                let _ = udp.send_to(&resp, peer);
                            }
                            0x07 if n >= 140 => {
                                {
                                    let mut st = state_udp.lock().unwrap();
                                    st.pid_writes += 1;
                                    let mut off = 18;
                                    for v in &mut st.last_kp {
                                        *v = u16::from_le_bytes([buf[off], buf[off + 1]]);
                                        off += 2;
                                    }
                                    for v in &mut st.last_ki {
                                        *v = u16::from_le_bytes([buf[off], buf[off + 1]]);
                                        off += 2;
                                    }
                                    for v in &mut st.last_kd {
                                        *v = u16::from_le_bytes([buf[off], buf[off + 1]]);
                                        off += 2;
                                    }
                                }
                                let mut resp = [0u8; 20];
                                resp[0..2].copy_from_slice(&0x5AA5u16.to_le_bytes());
                                resp[2] = 0x05;
                                resp[4..8].copy_from_slice(&seq.to_le_bytes());
                                resp[8..12].copy_from_slice(&req_seq.to_le_bytes());
                                resp[12..16].copy_from_slice(&echo_ts.to_le_bytes());
                                let crc = crc16_ccitt(&resp[..18]);
                                resp[18..20].copy_from_slice(&crc.to_le_bytes());
                                let _ = udp.send_to(&resp, peer);
                            }
                            0x01 | 0x02 => {
                                let (joint_status, fault_flags, finger_valid) = {
                                    let mut st = state_udp.lock().unwrap();
                                    if msg_type == 0x01 && n >= 98 {
                                        for (i, dst) in st.last_goal_cur.iter_mut().enumerate() {
                                            let off = 56 + i * 2;
                                            *dst = i16::from_le_bytes([buf[off], buf[off + 1]]);
                                        }
                                    }
                                    (st.joint_status, st.fault_flags, st.finger_valid)
                                };
                                let t = tick.fetch_add(1, Ordering::Relaxed) as i16 + 1;
                                let mut resp = [0u8; 222];
                                resp[0..2].copy_from_slice(&0x5AA5u16.to_le_bytes());
                                resp[2] = 0x04;
                                resp[3] = 0x01;
                                resp[4..8].copy_from_slice(&seq.to_le_bytes());
                                resp[8..12].copy_from_slice(&req_seq.to_le_bytes());
                                resp[12..16].copy_from_slice(&echo_ts.to_le_bytes());
                                resp[16..18].copy_from_slice(&joint_status.to_le_bytes());
                                resp[18..20].copy_from_slice(&fault_flags.to_le_bytes());
                                resp[20] = 2;
                                resp[21] = finger_valid;
                                for i in 0..NUM_JOINTS {
                                    let pos = (t * 64).to_le_bytes();
                                    resp[28 + i * 2..30 + i * 2].copy_from_slice(&pos);
                                }
                                // Identity quaternion w=16384 -> gravity [0, 0, -1]
                                resp[200..202].copy_from_slice(&16384i16.to_le_bytes());
                                // Gyro (160, -320, 480) = (10, -20, 30) dps
                                resp[214..216].copy_from_slice(&160i16.to_le_bytes());
                                resp[216..218].copy_from_slice(&(-320i16).to_le_bytes());
                                resp[218..220].copy_from_slice(&480i16.to_le_bytes());
                                let crc = crc16_ccitt(&resp[..220]);
                                resp[220..222].copy_from_slice(&crc.to_le_bytes());
                                let _ = udp.send_to(&resp, peer);
                            }
                            0x03 if n >= 98 => {
                                {
                                    let mut st = state_udp.lock().unwrap();
                                    if (status_byte & 0x01) == 0 {
                                        st.saw_torque_off_write = true;
                                    }
                                    if (status_byte & 0x02) == 0 {
                                        st.saw_estop_clear = true;
                                    }
                                }
                                let mut resp = [0u8; 20];
                                resp[0..2].copy_from_slice(&0x5AA5u16.to_le_bytes());
                                resp[2] = 0x05;
                                resp[4..8].copy_from_slice(&seq.to_le_bytes());
                                resp[8..12].copy_from_slice(&req_seq.to_le_bytes());
                                resp[12..16].copy_from_slice(&echo_ts.to_le_bytes());
                                let crc = crc16_ccitt(&resp[..18]);
                                resp[18..20].copy_from_slice(&crc.to_le_bytes());
                                let _ = udp.send_to(&resp, peer);
                            }
                            _ => {}
                        }
                    }
                });

                Self {
                    mgmt_port,
                    motion_port,
                    stop,
                    state,
                    threads: vec![tcp_thread, udp_thread],
                }
            }

            fn config(&self) -> RealHandConfig {
                RealHandConfig {
                    host: "127.0.0.1".to_string(),
                    motion_port: self.motion_port,
                    mgmt_port: self.mgmt_port,
                    timeout_ms: 250,
                    init_timeout_ms: 500,
                    pacing_enabled: false,
                    skip_mgmt_init: false,
                    enable_telemetry_broadcast: false,
                    ..RealHandConfig::default()
                }
            }
        }

        impl Drop for MockHandServer {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Relaxed);
                for h in self.threads.drain(..) {
                    let _ = h.join();
                }
            }
        }

        #[test]
        fn hello_step_pid_change_lag_fault_clear_and_drop_safety() {
            assert!(RealHandHal::is_supported());
            let srv = MockHandServer::spawn(MockState::default());

            {
                let mut hal = RealHandHal::from_config(srv.config());
                hal.hello().expect("hello should succeed");

                {
                    let st = srv.state.lock().unwrap();
                    assert!(st.saw_mgmt_bridge);
                    assert!(st.saw_mgmt_fast_udp);
                    assert_eq!(st.pid_writes, 1);
                    assert_eq!(st.last_kp, [250; NUM_JOINTS]);
                    assert_eq!(st.last_ki, [0; NUM_JOINTS]);
                    assert_eq!(st.last_kd, [950; NUM_JOINTS]);
                }

                // Step 1: torque OFF -> goal_cur must be 0 mA, PID not resent, fresh finite-diff vel > 0
                let limp = ActuatorCmd::limp([0.1; NUM_JOINTS], 250, 950, 0.80);
                let s1 = hal.step(&limp).expect("step 1");
                assert_eq!(srv.state.lock().unwrap().last_goal_cur, [0; NUM_JOINTS]);
                assert_eq!(srv.state.lock().unwrap().pid_writes, 1);
                assert!(s1.joint_velocities_rad_s[0] > 0.0);
                assert!((s1.projected_gravity_body[2] + 1.0).abs() < 1e-6);
                assert!(s1.is_finite());

                // Step 2: torque ON with >1.0 A -> clamped to 1000 mA; kp changed to 320 -> PID resent once
                let active = ActuatorCmd {
                    target_positions_rad: [0.2; NUM_JOINTS],
                    position_p_gain: 320,
                    position_d_gain: 950,
                    max_current_a: 1.50,
                    torque_enabled: true,
                };
                let s2 = hal.step(&active).expect("step 2");
                assert_eq!(srv.state.lock().unwrap().last_goal_cur, [1000; NUM_JOINTS]);
                assert_eq!(srv.state.lock().unwrap().pid_writes, 2);
                assert_eq!(srv.state.lock().unwrap().last_kp, [320; NUM_JOINTS]);
                assert_eq!(srv.state.lock().unwrap().last_kd, [950; NUM_JOINTS]);
                // 1-step lagged velocity from step 1 is non-zero (positions moved between init and step 1)
                assert!(s2.joint_velocities_rad_s[0] > 0.0);

                // Inject hardware fault -> step must return HardwareFault(packed)
                {
                    let mut st = srv.state.lock().unwrap();
                    st.fault_flags = 0x0012;
                    st.joint_status = 0x0005;
                }
                let err = hal.step(&active).unwrap_err();
                assert!(matches!(err, HalError::HardwareFault(0x0012_0005)));

                // clear_fault while hardware fault persists -> must stay Err
                assert!(matches!(
                    hal.clear_fault(),
                    Err(HalError::HardwareFault(0x0012_0005))
                ));
                assert!(srv.state.lock().unwrap().saw_estop_clear);

                // Clear hardware fault -> clear_fault succeeds
                {
                    let mut st = srv.state.lock().unwrap();
                    st.fault_flags = 0;
                    st.joint_status = 0;
                }
                hal.clear_fault()
                    .expect("clear_fault succeeds once cleared");

                // Partial tactile sensor mask (e.g. 0x17) must NOT block motor/IMU control
                srv.state.lock().unwrap().finger_valid = 0x17;
                hal.step(&active)
                    .expect("partial tactile mask should not fail motor step");
                srv.state.lock().unwrap().finger_valid = 0x1F;
            }

            // Drop of RealHandHal must have sent torque-OFF via HandFastMotion destructor
            assert!(srv.state.lock().unwrap().saw_torque_off_write);
        }

        #[test]
        fn hello_rejects_left_hand_with_protocol_mismatch() {
            let srv = MockHandServer::spawn(MockState {
                hand_type: 0, // Left
                ..MockState::default()
            });
            let mut cfg = srv.config();
            cfg.skip_mgmt_init = true;
            let mut hal = RealHandHal::from_config(cfg);
            assert!(matches!(
                hal.hello(),
                Err(HalError::ProtocolMismatch { .. })
            ));
        }
    }
}
