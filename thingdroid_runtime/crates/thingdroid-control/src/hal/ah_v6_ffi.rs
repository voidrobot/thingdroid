//! Safe Rust 2024 FFI bindings over the system-installed `libah_v6_core` C ABI (`c_api.h` v0.3.0).
//!
//! Compiled only when `build.rs` detects `ah_v6_core >= 0.3.0` (`cfg(has_ah_v6_core)`).

use std::ffi::{CStr, CString, c_char};
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ptr::{self, NonNull};

use thiserror::Error;

pub const JOINT_COUNT: usize = 20;
pub const PRESSURE_COUNT: usize = 18;
const SERIAL_MAX_LEN: usize = 32;
const GIT_SHA_MAX_LEN: usize = 16;

type AhV6Status = i32;

const AH_V6_OK: AhV6Status = 0;
const AH_V6_ERR_INVALID_ARG: AhV6Status = -1;
const AH_V6_ERR_IO: AhV6Status = -2;
const AH_V6_ERR_TIMEOUT: AhV6Status = -3;
const AH_V6_ERR_PROTOCOL: AhV6Status = -4;

#[repr(C)]
struct AhV6MgmtClient {
    _private: [u8; 0],
}

#[repr(C)]
struct AhV6HandFastMotion {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct AhV6HandOptions {
    ip_address: *const c_char,
    motion_port: u16,
    mgmt_port: u16,
    slave_id: u8,
    timeout_ms: u32,
    enable_telemetry_broadcast: bool,
    telemetry_namespace: *const c_char,
    telemetry_domain_id: u16,
    enable_mgmt_polling: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct AhV6DeviceInfo {
    firmware_version: u16,
    hand_type: u16,
    serial_number: [c_char; SERIAL_MAX_LEN],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct AhV6BuildInfo {
    build_timestamp_utc: u64,
    git_sha: [c_char; GIT_SHA_MAX_LEN],
    semver_major: u8,
    semver_minor: u8,
    semver_patch: u8,
    flags: u8,
    serial_number: [c_char; SERIAL_MAX_LEN],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct AhV6FastStepCmd {
    goal_positions_rad: [f64; JOINT_COUNT],
    goal_currents_ma: [i16; JOINT_COUNT],
    torque_enabled: bool,
    estop: bool,
    op_mode: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct AhV6FastStepResult {
    positions_rad: [f64; JOINT_COUNT],
    velocities_rad_s: [f64; JOINT_COUNT],
    torques_nm: [f64; JOINT_COUNT],
    imu_quat_wxyz: [f64; 4],
    imu_gyro_rad_s: [f64; 3],
    imu_accel_mg: [f64; 3],
    pressures_hpa: [f64; PRESSURE_COUNT],
    motor_temperatures_c: [u8; JOINT_COUNT],
    joint_status: u16,
    fault_flags: u16,
    control_state: u8,
    finger_valid: u8,
    rtt_us: u32,
}

unsafe extern "C" {
    fn ah_v6_last_error_message() -> *const c_char;
    fn ah_v6_configure_realtime_thread(
        cpu_core: i32,
        sched_fifo_priority: i32,
        lock_memory: bool,
    ) -> AhV6Status;

    fn ah_v6_mgmt_create(
        ip: *const c_char,
        port: u16,
        timeout_ms: u32,
        out_handle: *mut *mut AhV6MgmtClient,
    ) -> AhV6Status;
    fn ah_v6_mgmt_destroy(handle: *mut AhV6MgmtClient);
    fn ah_v6_mgmt_set_system_mode(handle: *mut AhV6MgmtClient, mode_id: u8) -> AhV6Status;
    fn ah_v6_mgmt_set_motion_protocol(handle: *mut AhV6MgmtClient, proto_id: u8) -> AhV6Status;
    fn ah_v6_mgmt_get_build_info(
        handle: *mut AhV6MgmtClient,
        out_info: *mut AhV6BuildInfo,
    ) -> AhV6Status;

    fn ah_v6_fast_create(
        options: *const AhV6HandOptions,
        out_handle: *mut *mut AhV6HandFastMotion,
    ) -> AhV6Status;
    fn ah_v6_fast_destroy(handle: *mut AhV6HandFastMotion);
    fn ah_v6_fast_get_device_info(
        handle: *const AhV6HandFastMotion,
        out_info: *mut AhV6DeviceInfo,
    ) -> AhV6Status;
    fn ah_v6_fast_step_full(
        handle: *mut AhV6HandFastMotion,
        cmd: *const AhV6FastStepCmd,
        out_result: *mut AhV6FastStepResult,
    ) -> AhV6Status;
    fn ah_v6_fast_read_full_state(
        handle: *mut AhV6HandFastMotion,
        out_result: *mut AhV6FastStepResult,
    ) -> AhV6Status;
    fn ah_v6_fast_set_pid_gains(
        handle: *mut AhV6HandFastMotion,
        kp: *const u16,
        ki: *const u16,
        kd: *const u16,
    ) -> AhV6Status;
    fn ah_v6_fast_set_torque_enabled(handle: *mut AhV6HandFastMotion, enabled: bool) -> AhV6Status;
    fn ah_v6_fast_set_estop(handle: *mut AhV6HandFastMotion, enabled: bool) -> AhV6Status;
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AhV6Error {
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("timeout: {0}")]
    Timeout(String),
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("internal error: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, AhV6Error>;

fn last_error_string() -> String {
    // SAFETY: `ah_v6_last_error_message` returns a valid thread-local NUL-terminated C string.
    let ptr = unsafe { ah_v6_last_error_message() };
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: `ptr` is non-null and NUL-terminated for the duration of this thread call.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn check_status(status: AhV6Status) -> Result<()> {
    match status {
        AH_V6_OK => Ok(()),
        AH_V6_ERR_INVALID_ARG => Err(AhV6Error::InvalidArg(last_error_string())),
        AH_V6_ERR_IO => Err(AhV6Error::Io(last_error_string())),
        AH_V6_ERR_TIMEOUT => Err(AhV6Error::Timeout(last_error_string())),
        AH_V6_ERR_PROTOCOL => Err(AhV6Error::Protocol(last_error_string())),
        _ => Err(AhV6Error::Internal(last_error_string())),
    }
}

fn c_buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemMode {
    Bridge = 0,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionProtocol {
    FastMotionUdp = 1,
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpMode {
    PositionControl = 5,
}

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandType {
    Left = 0,
    Right = 1,
}

impl HandType {
    pub fn from_raw(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Left),
            1 => Some(Self::Right),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JointStatusBitmask(pub u16);

impl JointStatusBitmask {
    pub const ERROR_MASK: u16 = 0x3FFF;
}

#[derive(Debug, Clone)]
pub struct HandOptions {
    pub ip_address: String,
    pub motion_port: u16,
    pub mgmt_port: u16,
    pub slave_id: u8,
    pub timeout_ms: u32,
    pub enable_telemetry_broadcast: bool,
    pub telemetry_namespace: String,
    pub telemetry_domain_id: u16,
    pub enable_mgmt_polling: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub firmware_version: u16,
    pub hand_type_raw: u16,
    pub hand_type: Option<HandType>,
    pub serial_number: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildInfo {
    pub git_sha: String,
    pub semver_major: u8,
    pub semver_minor: u8,
    pub semver_patch: u8,
    pub serial_number: String,
}

#[derive(Debug, Clone, Copy)]
pub struct FastStepCmd {
    pub goal_positions_rad: [f64; JOINT_COUNT],
    pub goal_currents_ma: [i16; JOINT_COUNT],
    pub torque_enabled: bool,
    pub estop: bool,
    pub op_mode: OpMode,
}

#[derive(Debug, Clone, Copy)]
pub struct FastStepResult {
    pub positions_rad: [f64; JOINT_COUNT],
    pub imu_quat_wxyz: [f64; 4],
    pub imu_gyro_rad_s: [f64; 3],
    pub joint_status: JointStatusBitmask,
    pub fault_flags: u16,
    pub finger_valid: u8,
    pub rtt_us: u32,
}

impl From<AhV6FastStepResult> for FastStepResult {
    fn from(raw: AhV6FastStepResult) -> Self {
        Self {
            positions_rad: raw.positions_rad,
            imu_quat_wxyz: raw.imu_quat_wxyz,
            imu_gyro_rad_s: raw.imu_gyro_rad_s,
            joint_status: JointStatusBitmask(raw.joint_status),
            fault_flags: raw.fault_flags,
            finger_valid: raw.finger_valid,
            rtt_us: raw.rtt_us,
        }
    }
}

pub fn configure_realtime_thread(
    cpu_core: Option<i32>,
    sched_fifo_priority: Option<i32>,
    lock_memory: bool,
) -> Result<()> {
    // SAFETY: Pure POSIX thread/memory configuration syscall wrapper in libah_v6_core.
    let status = unsafe {
        ah_v6_configure_realtime_thread(
            cpu_core.unwrap_or(-1),
            sched_fifo_priority.unwrap_or(-1),
            lock_memory,
        )
    };
    check_status(status)
}

pub struct MgmtClient {
    ptr: NonNull<AhV6MgmtClient>,
    _not_sync: PhantomData<*const ()>,
}

// SAFETY: The underlying C++ MgmtClient owns a single TCP fd with no thread-affine state.
unsafe impl Send for MgmtClient {}

impl MgmtClient {
    pub fn connect(ip: &str, port: u16, timeout_ms: u32) -> Result<Self> {
        let c_ip = CString::new(ip)
            .map_err(|_| AhV6Error::InvalidArg("ip contains interior NUL".to_string()))?;
        let mut raw: *mut AhV6MgmtClient = ptr::null_mut();
        // SAFETY: `c_ip` is NUL-terminated and `raw` is a valid out-pointer.
        let status = unsafe { ah_v6_mgmt_create(c_ip.as_ptr(), port, timeout_ms, &mut raw) };
        check_status(status)?;
        let ptr = NonNull::new(raw)
            .ok_or_else(|| AhV6Error::Internal("null MgmtClient handle returned".to_string()))?;
        Ok(Self {
            ptr,
            _not_sync: PhantomData,
        })
    }

    pub fn set_system_mode(&mut self, mode: SystemMode) -> Result<()> {
        // SAFETY: `self.ptr` is exclusively borrowed and valid until Drop.
        let status = unsafe { ah_v6_mgmt_set_system_mode(self.ptr.as_ptr(), mode as u8) };
        check_status(status)
    }

    pub fn set_motion_protocol(&mut self, proto: MotionProtocol) -> Result<()> {
        // SAFETY: `self.ptr` is exclusively borrowed and valid until Drop.
        let status = unsafe { ah_v6_mgmt_set_motion_protocol(self.ptr.as_ptr(), proto as u8) };
        check_status(status)
    }

    pub fn get_build_info(&mut self) -> Result<BuildInfo> {
        let mut raw = MaybeUninit::<AhV6BuildInfo>::zeroed();
        // SAFETY: `self.ptr` is valid and `raw` points to writable `AhV6BuildInfo` storage.
        let status = unsafe { ah_v6_mgmt_get_build_info(self.ptr.as_ptr(), raw.as_mut_ptr()) };
        check_status(status)?;
        // SAFETY: `ah_v6_mgmt_get_build_info` initialized `raw` upon `AH_V6_OK`.
        let raw = unsafe { raw.assume_init() };
        Ok(BuildInfo {
            git_sha: c_buf_to_string(&raw.git_sha),
            semver_major: raw.semver_major,
            semver_minor: raw.semver_minor,
            semver_patch: raw.semver_patch,
            serial_number: c_buf_to_string(&raw.serial_number),
        })
    }
}

impl Drop for MgmtClient {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `ah_v6_mgmt_create` and is destroyed once here.
        unsafe { ah_v6_mgmt_destroy(self.ptr.as_ptr()) };
    }
}

pub struct HandFastMotion {
    ptr: NonNull<AhV6HandFastMotion>,
    _not_sync: PhantomData<*const ()>,
}

// SAFETY: The underlying C++ HandFastMotion is heap-allocated, joins its worker in Drop,
// and `&mut self` prevents concurrent UDP socket access.
unsafe impl Send for HandFastMotion {}

impl HandFastMotion {
    pub fn connect(options: &HandOptions) -> Result<Self> {
        let c_ip = CString::new(options.ip_address.as_str())
            .map_err(|_| AhV6Error::InvalidArg("ip_address contains interior NUL".to_string()))?;
        let c_ns = CString::new(options.telemetry_namespace.as_str()).map_err(|_| {
            AhV6Error::InvalidArg("telemetry_namespace contains interior NUL".to_string())
        })?;

        let raw_opts = AhV6HandOptions {
            ip_address: c_ip.as_ptr(),
            motion_port: options.motion_port,
            mgmt_port: options.mgmt_port,
            slave_id: options.slave_id,
            timeout_ms: options.timeout_ms,
            enable_telemetry_broadcast: options.enable_telemetry_broadcast,
            telemetry_namespace: c_ns.as_ptr(),
            telemetry_domain_id: options.telemetry_domain_id,
            enable_mgmt_polling: options.enable_mgmt_polling,
        };

        let mut raw: *mut AhV6HandFastMotion = ptr::null_mut();
        // SAFETY: `raw_opts` string pointers stay valid for the synchronous `ah_v6_fast_create` call.
        let status = unsafe { ah_v6_fast_create(&raw_opts, &mut raw) };
        check_status(status)?;
        let ptr = NonNull::new(raw).ok_or_else(|| {
            AhV6Error::Internal("null HandFastMotion handle returned".to_string())
        })?;
        Ok(Self {
            ptr,
            _not_sync: PhantomData,
        })
    }

    pub fn device_info(&self) -> Result<DeviceInfo> {
        let mut raw = MaybeUninit::<AhV6DeviceInfo>::zeroed();
        // SAFETY: `self.ptr` is valid and `raw` points to writable `AhV6DeviceInfo` storage.
        let status = unsafe { ah_v6_fast_get_device_info(self.ptr.as_ptr(), raw.as_mut_ptr()) };
        check_status(status)?;
        // SAFETY: Initialized by `ah_v6_fast_get_device_info` upon `AH_V6_OK`.
        let raw = unsafe { raw.assume_init() };
        Ok(DeviceInfo {
            firmware_version: raw.firmware_version,
            hand_type_raw: raw.hand_type,
            hand_type: HandType::from_raw(raw.hand_type),
            serial_number: c_buf_to_string(&raw.serial_number),
        })
    }

    pub fn step_full(&mut self, cmd: &FastStepCmd) -> Result<FastStepResult> {
        let raw_cmd = AhV6FastStepCmd {
            goal_positions_rad: cmd.goal_positions_rad,
            goal_currents_ma: cmd.goal_currents_ma,
            torque_enabled: cmd.torque_enabled,
            estop: cmd.estop,
            op_mode: cmd.op_mode as u16,
        };
        let mut raw_res = MaybeUninit::<AhV6FastStepResult>::zeroed();
        // SAFETY: Exclusive `&mut self`, valid input pointer and writable output buffer.
        let status =
            unsafe { ah_v6_fast_step_full(self.ptr.as_ptr(), &raw_cmd, raw_res.as_mut_ptr()) };
        check_status(status)?;
        // SAFETY: Initialized by `ah_v6_fast_step_full` upon `AH_V6_OK`.
        Ok(FastStepResult::from(unsafe { raw_res.assume_init() }))
    }

    pub fn read_full_state(&mut self) -> Result<FastStepResult> {
        let mut raw_res = MaybeUninit::<AhV6FastStepResult>::zeroed();
        // SAFETY: Exclusive `&mut self` and writable output buffer.
        let status = unsafe { ah_v6_fast_read_full_state(self.ptr.as_ptr(), raw_res.as_mut_ptr()) };
        check_status(status)?;
        // SAFETY: Initialized by `ah_v6_fast_read_full_state` upon `AH_V6_OK`.
        Ok(FastStepResult::from(unsafe { raw_res.assume_init() }))
    }

    pub fn set_pid_gains(
        &mut self,
        kp: &[u16; JOINT_COUNT],
        ki: &[u16; JOINT_COUNT],
        kd: &[u16; JOINT_COUNT],
    ) -> Result<()> {
        // SAFETY: Fixed-size 20-element arrays match `AH_V6_JOINT_COUNT`.
        let status = unsafe {
            ah_v6_fast_set_pid_gains(self.ptr.as_ptr(), kp.as_ptr(), ki.as_ptr(), kd.as_ptr())
        };
        check_status(status)
    }

    pub fn set_torque_enabled(&mut self, enabled: bool) -> Result<()> {
        // SAFETY: Exclusive `&mut self`.
        let status = unsafe { ah_v6_fast_set_torque_enabled(self.ptr.as_ptr(), enabled) };
        check_status(status)
    }

    pub fn set_estop(&mut self, enabled: bool) -> Result<()> {
        // SAFETY: Exclusive `&mut self`.
        let status = unsafe { ah_v6_fast_set_estop(self.ptr.as_ptr(), enabled) };
        check_status(status)
    }
}

impl Drop for HandFastMotion {
    fn drop(&mut self) {
        // SAFETY: Destroyed once; C++ destructor stops telemetry thread and sends torque=OFF.
        unsafe { ah_v6_fast_destroy(self.ptr.as_ptr()) };
    }
}
