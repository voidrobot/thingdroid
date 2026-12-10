//! `thingdroid-robotd`: 50 Hz control daemon owning `RobotHal`, `StateMachine`, and ONNX policies.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use clap::{Parser, ValueEnum};
use serde::de::DeserializeOwned;
use thingdroid_control::config::RuntimeConfig;
use thingdroid_control::fsm::{FaultReason, FsmConfig, StateMachine};
use thingdroid_control::hal::{
    ActuatorCmd, FakeHal, HalError, RealHandHal, RobotHal, SensorFrame, SimHal,
};
use thingdroid_control::policy::{OnnxPolicyBank, PolicyEvaluator, ZeroPolicyEvaluator};
use thingdroid_core::StateName;
use thingdroid_core::stance::FLAT_PALM_Q;
use thingdroid_ipc::{
    CmdVel, FallStatus, KEY_CMD_MODE, KEY_CMD_VEL, KEY_SAFETY_FALL, KEY_SENSORS, KEY_STATE,
    ModeCommand, RobotTelemetry, SensorTelemetry, open_hub_session,
};
use tokio::sync::watch;
use tracing::{error, info, warn};

const MODE_QUEUE_CAPACITY: usize = 32;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendArg {
    Sim,
    Real,
    Fake,
}

#[derive(Debug, Parser)]
#[command(name = "thingdroid-robotd", about = "ThingDroid 50 Hz control daemon")]
struct Args {
    #[arg(long, value_enum, default_value = "sim")]
    backend: BackendArg,
    #[arg(
        long,
        default_value = "thingdroid/thingdroid_runtime/config/default.toml"
    )]
    config: PathBuf,
    #[arg(long)]
    zenoh_endpoint: Option<String>,
    #[arg(long)]
    no_auto_recover: bool,
    #[arg(long, default_value = "127.0.0.1")]
    real_host: String,
    #[arg(long, default_value_t = 5000)]
    real_port: u16,
}

#[derive(Debug, Clone, Copy)]
struct Stamped<T> {
    value: T,
    at: Instant,
}

type StampedSlot<T> = Arc<ArcSwap<Option<Stamped<T>>>>;

async fn connect_hal(
    backend: BackendArg,
    session: zenoh::Session,
    rt_handle: tokio::runtime::Handle,
    real_host: String,
    real_port: u16,
) -> Result<Box<dyn RobotHal>, HalError> {
    let mut hal: Box<dyn RobotHal> = match backend {
        BackendArg::Sim => Box::new(SimHal::new(session, rt_handle)),
        BackendArg::Real => Box::new(RealHandHal::new(real_host, real_port)),
        BackendArg::Fake => Box::new(FakeHal::flat_palm()),
    };
    let is_real = matches!(backend, BackendArg::Real);

    tokio::task::spawn_blocking(move || -> Result<Box<dyn RobotHal>, HalError> {
        let hello_deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match hal.hello() {
                Ok(()) => {
                    info!("HAL hello handshake succeeded");
                    return Ok(hal);
                }
                Err(e) if is_real => {
                    error!("RealHandHal handshake failed: {e}");
                    return Err(e);
                }
                Err(e) if Instant::now() < hello_deadline => {
                    warn!("waiting for HAL backend ({e})...");
                    std::thread::sleep(Duration::from_millis(300));
                }
                Err(e) => return Err(e),
            }
        }
    })
    .await
    .map_err(|e| HalError::Comm(format!("HAL handshake task join error: {e}")))?
}

async fn spawn_stamped_subscriber<T>(
    session: &zenoh::Session,
    key: &'static str,
    slot: StampedSlot<T>,
    shutdown: Arc<AtomicBool>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>>
where
    T: DeserializeOwned + Send + Sync + 'static,
{
    let sub = session.declare_subscriber(key).await?;
    tokio::spawn(async move {
        while !shutdown.load(Ordering::Relaxed) {
            match sub.recv_async().await {
                Ok(sample) => match serde_json::from_slice::<T>(&sample.payload().to_bytes()) {
                    Ok(value) => slot.store(Arc::new(Some(Stamped {
                        value,
                        at: Instant::now(),
                    }))),
                    Err(e) => warn!(key, "failed to deserialize payload: {e}"),
                },
                Err(_) => break,
            }
        }
    });
    Ok(())
}

async fn spawn_mode_subscriber(
    session: &zenoh::Session,
    mode_queue: Arc<Mutex<VecDeque<ModeCommand>>>,
    estop_latched: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let sub = session.declare_subscriber(KEY_CMD_MODE).await?;
    tokio::spawn(async move {
        while !shutdown.load(Ordering::Relaxed) {
            match sub.recv_async().await {
                Ok(sample) => {
                    match serde_json::from_slice::<ModeCommand>(&sample.payload().to_bytes()) {
                        Ok(ModeCommand::EStop) => {
                            // Out-of-band latch so E-Stop can never be starved behind queued commands.
                            estop_latched.store(true, Ordering::Release);
                        }
                        Ok(cmd) => {
                            if let Ok(mut guard) = mode_queue.lock() {
                                if guard.len() >= MODE_QUEUE_CAPACITY {
                                    guard.pop_front();
                                    warn!("mode command queue full; dropped oldest command");
                                }
                                guard.push_back(cmd);
                            }
                        }
                        Err(e) => warn!(key = KEY_CMD_MODE, "failed to deserialize mode cmd: {e}"),
                    }
                }
                Err(_) => break,
            }
        }
    });
    Ok(())
}

async fn spawn_publisher_task(
    session: &zenoh::Session,
    key: &'static str,
    shutdown: Arc<AtomicBool>,
) -> Result<watch::Sender<Option<Vec<u8>>>, Box<dyn std::error::Error + Send + Sync>> {
    let pub_handle = session.declare_publisher(key).await?;
    let (tx, mut rx) = watch::channel::<Option<Vec<u8>>>(None);
    tokio::spawn(async move {
        while !shutdown.load(Ordering::Relaxed) {
            if rx.changed().await.is_err() {
                break;
            }
            let payload = rx.borrow_and_update().clone();
            if let Some(bytes) = payload
                && let Err(e) = pub_handle.put(bytes).await
            {
                warn!(key, "zenoh publish failed: {e}");
            }
        }
    });
    Ok(tx)
}

struct ControlLoopContext {
    hal: Box<dyn RobotHal>,
    policies: Box<dyn PolicyEvaluator>,
    fsm_cfg: FsmConfig,
    period: Duration,
    cmd_timeout: Duration,
    fall_timeout: Duration,
    cmd_vel_slot: StampedSlot<CmdVel>,
    fall_slot: StampedSlot<FallStatus>,
    mode_queue: Arc<Mutex<VecDeque<ModeCommand>>>,
    estop_latched: Arc<AtomicBool>,
    sensors_tx: watch::Sender<Option<Vec<u8>>>,
    state_tx: watch::Sender<Option<Vec<u8>>>,
    shutdown: Arc<AtomicBool>,
}

fn pop_mode_command(
    estop_latched: &AtomicBool,
    mode_queue: &Mutex<VecDeque<ModeCommand>>,
) -> Option<ModeCommand> {
    if estop_latched.swap(false, Ordering::AcqRel) {
        if let Ok(mut q) = mode_queue.lock() {
            q.clear();
        }
        return Some(ModeCommand::EStop);
    }
    mode_queue.lock().ok().and_then(|mut q| q.pop_front())
}

fn publish_telemetry(
    state_tx: &watch::Sender<Option<Vec<u8>>>,
    fsm: &StateMachine,
    cmd_vel: CmdVel,
    loop_dt_ms: f64,
    seq: u64,
) {
    let tel = RobotTelemetry {
        state: fsm.state_name(),
        locomotion_mode: fsm.locomotion_mode(),
        fault: fsm.fault_reason().map(ToString::to_string),
        cmd_vel: cmd_vel.as_array(),
        loop_dt_ms,
        seq,
    };
    match serde_json::to_vec(&tel) {
        Ok(bytes) => {
            state_tx.send_replace(Some(bytes));
        }
        Err(e) => warn!("failed to serialize RobotTelemetry: {e}"),
    }
}

fn run_control_loop(mut ctx: ControlLoopContext) {
    let mut fsm = StateMachine::new(ctx.fsm_cfg);
    let mut last_cmd = ActuatorCmd::limp(FLAT_PALM_Q, ctx.fsm_cfg.kp, ctx.fsm_cfg.max_current_a);
    let mut seq: u64 = 0;
    let mut last_state_name = fsm.state_name();

    while !ctx.shutdown.load(Ordering::Relaxed) {
        let tick_start = Instant::now();
        seq = seq.wrapping_add(1);

        // 1. Step HAL to apply previous command and read fresh sensors.
        let sensors: SensorFrame = match ctx.hal.step(&last_cmd) {
            Ok(s) => s,
            Err(e) => {
                error!("HAL step error: {e}");
                fsm.enter_fault(FaultReason::HalError(e.to_string()));
                last_cmd = ActuatorCmd::limp(
                    fsm.last_finite_positions(),
                    ctx.fsm_cfg.kp,
                    ctx.fsm_cfg.max_current_a,
                );
                // Drain mode commands so E-Stop or ResetFault -> clear_fault still works.
                match pop_mode_command(&ctx.estop_latched, &ctx.mode_queue) {
                    Some(ModeCommand::EStop) => fsm.enter_fault(FaultReason::EStop),
                    Some(ModeCommand::ResetFault) => match ctx.hal.clear_fault() {
                        Ok(()) => fsm.clear_fault_to_idle(),
                        Err(ce) => warn!("HAL clear_fault failed during HAL error: {ce}"),
                    },
                    _ => {}
                }
                let transitioned = fsm.state_name() != last_state_name;
                if transitioned {
                    last_state_name = fsm.state_name();
                }
                if transitioned || seq.is_multiple_of(2) {
                    publish_telemetry(
                        &ctx.state_tx,
                        &fsm,
                        CmdVel::default(),
                        tick_start.elapsed().as_secs_f64() * 1000.0,
                        seq,
                    );
                }
                if let Some(rem) = ctx.period.checked_sub(tick_start.elapsed()) {
                    std::thread::sleep(rem);
                }
                continue;
            }
        };

        // 2. Publish 50 Hz sensors (with active locomotion mode) so `thingdroid-falld` stays synchronized.
        let s_msg = SensorTelemetry {
            joint_positions_rad: sensors.joint_positions_rad,
            joint_velocities_rad_s: sensors.joint_velocities_rad_s,
            imu_ang_vel_rad_s: sensors.imu_ang_vel_rad_s,
            projected_gravity_body: sensors.projected_gravity_body,
            locomotion_mode: fsm.locomotion_mode(),
            seq,
        };
        match serde_json::to_vec(&s_msg) {
            Ok(bytes) => {
                ctx.sensors_tx.send_replace(Some(bytes));
            }
            Err(e) => warn!("failed to serialize SensorTelemetry: {e}"),
        }

        // 3. Read lock-free cmd_vel, mode_cmd, and fall_status with watchdogs.
        let now = Instant::now();
        let cmd_vel = match **ctx.cmd_vel_slot.load() {
            Some(st) if now.duration_since(st.at) <= ctx.cmd_timeout => st.value,
            _ => CmdVel::default(),
        };
        let mut mode_cmd = pop_mode_command(&ctx.estop_latched, &ctx.mode_queue);
        let fresh_fall = match **ctx.fall_slot.load() {
            Some(st) if now.duration_since(st.at) <= ctx.fall_timeout => Some(st.value),
            _ => None,
        };

        // Only allow FSM to unlatch Fault if HAL clear_fault() succeeds.
        if matches!(mode_cmd, Some(ModeCommand::ResetFault))
            && fsm.state_name() == StateName::Fault
            && let Err(e) = ctx.hal.clear_fault()
        {
            warn!("HAL clear_fault failed; keeping Fault latched: {e}");
            mode_cmd = None;
        }

        // 4. Advance deterministic FSM.
        last_cmd = fsm.tick(
            ctx.period,
            &sensors,
            cmd_vel,
            mode_cmd,
            fresh_fall,
            ctx.policies.as_mut(),
        );

        let transitioned = fsm.state_name() != last_state_name;
        if transitioned {
            info!(
                from = ?last_state_name,
                to = ?fsm.state_name(),
                locomotion_mode = %fsm.locomotion_mode().as_str(),
                fault = ?fsm.fault_reason(),
                "FSM transition"
            );
            last_state_name = fsm.state_name();
        }

        // 5. Publish telemetry at ~25 Hz (every 2 ticks) or immediately on transition.
        if transitioned || seq.is_multiple_of(2) {
            publish_telemetry(
                &ctx.state_tx,
                &fsm,
                cmd_vel,
                tick_start.elapsed().as_secs_f64() * 1000.0,
                seq,
            );
        }

        if let Some(rem) = ctx.period.checked_sub(tick_start.elapsed()) {
            std::thread::sleep(rem);
        }
    }

    if let Err(e) = ctx.hal.set_torque(false) {
        warn!("HAL set_torque(false) failed during shutdown: {e}");
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let args = Args::parse();
    let cfg = RuntimeConfig::load(&args.config)?;
    let endpoint = args
        .zenoh_endpoint
        .as_deref()
        .unwrap_or(&cfg.zenoh_endpoint);

    info!(
        backend = ?args.backend,
        endpoint = %endpoint,
        default_locomotion_mode = %cfg.default_locomotion_mode.as_str(),
        "starting thingdroid-robotd"
    );

    let session = open_hub_session(endpoint).await?;
    let rt_handle = tokio::runtime::Handle::current();

    // Load policies (fake backend may fall back to ZeroPolicyEvaluator if ONNX absent).
    let policies: Box<dyn PolicyEvaluator> = match OnnxPolicyBank::load(&cfg) {
        Ok(bank) => {
            info!("loaded all 6 ONNX policies (3 locomotion + 3 recovery)");
            Box::new(bank)
        }
        Err(e) if matches!(args.backend, BackendArg::Fake) => {
            warn!("falling back to ZeroPolicyEvaluator on fake backend: {e}");
            Box::new(ZeroPolicyEvaluator)
        }
        Err(e) => return Err(e.into()),
    };

    let hal = connect_hal(
        args.backend,
        session.clone(),
        rt_handle,
        args.real_host,
        args.real_port,
    )
    .await?;

    let cmd_vel_slot: StampedSlot<CmdVel> = Arc::new(ArcSwap::from_pointee(None));
    let fall_slot: StampedSlot<FallStatus> = Arc::new(ArcSwap::from_pointee(None));
    let mode_queue: Arc<Mutex<VecDeque<ModeCommand>>> =
        Arc::new(Mutex::new(VecDeque::with_capacity(MODE_QUEUE_CAPACITY)));
    let estop_latched = Arc::new(AtomicBool::new(false));
    let shutdown = Arc::new(AtomicBool::new(false));

    spawn_stamped_subscriber(
        &session,
        KEY_CMD_VEL,
        cmd_vel_slot.clone(),
        shutdown.clone(),
    )
    .await?;
    spawn_stamped_subscriber(
        &session,
        KEY_SAFETY_FALL,
        fall_slot.clone(),
        shutdown.clone(),
    )
    .await?;
    spawn_mode_subscriber(
        &session,
        mode_queue.clone(),
        estop_latched.clone(),
        shutdown.clone(),
    )
    .await?;

    let sensors_tx = spawn_publisher_task(&session, KEY_SENSORS, shutdown.clone()).await?;
    let state_tx = spawn_publisher_task(&session, KEY_STATE, shutdown.clone()).await?;

    let ctx = ControlLoopContext {
        hal,
        policies,
        fsm_cfg: FsmConfig {
            default_locomotion_mode: cfg.default_locomotion_mode,
            auto_recover: cfg.auto_recover && !args.no_auto_recover,
            kp: cfg.kp,
            max_current_a: cfg.max_current_a,
        },
        period: Duration::from_secs_f64(1.0 / f64::from(cfg.control_hz.max(1))),
        cmd_timeout: Duration::from_secs_f64(cfg.cmd_vel_timeout_s),
        fall_timeout: Duration::from_secs_f64(cfg.fall_status_timeout_s),
        cmd_vel_slot,
        fall_slot,
        mode_queue,
        estop_latched,
        sensors_tx,
        state_tx,
        shutdown: shutdown.clone(),
    };

    let ctrl_thread = std::thread::Builder::new()
        .name("robotd-50hz".into())
        .spawn(move || run_control_loop(ctx))?;

    tokio::signal::ctrl_c().await?;
    info!("Ctrl-C received; shutting down thingdroid-robotd");
    shutdown.store(true, Ordering::Relaxed);
    tokio::task::spawn_blocking(move || ctrl_thread.join())
        .await?
        .map_err(|_| std::io::Error::other("robotd-50hz control thread panicked"))?;
    Ok(())
}
