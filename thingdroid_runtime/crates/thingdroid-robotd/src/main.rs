//! `thingdroid-robotd`: 50 Hz control daemon owning `RobotHal`, `StateMachine`, and ONNX policies.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use clap::{Parser, ValueEnum};
use thingdroid_core::config::RuntimeConfig;
use thingdroid_core::fsm::{FaultReason, FsmConfig, StateMachine};
use thingdroid_core::hal::{ActuatorCmd, FakeHal, RealHandHal, RobotHal, SensorFrame, SimHal};
use thingdroid_core::policy::{OnnxPolicyBank, PolicyEvaluator, ZeroPolicyEvaluator};
use thingdroid_core::stance::FLAT_PALM_Q;
use thingdroid_ipc::{
    CmdVel, FallStatus, KEY_CMD_MODE, KEY_CMD_VEL, KEY_SAFETY_FALL, KEY_SENSORS, KEY_STATE,
    ModeCommand, RobotTelemetry, SensorTelemetry, StateName, open_hub_session,
};
use tracing::{error, info, warn};
use zenoh::Wait;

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
        default_gait = %cfg.default_gait.as_str(),
        "starting thingdroid-robotd"
    );

    let session = open_hub_session(endpoint).await?;
    let rt_handle = tokio::runtime::Handle::current();

    // Load policies (fake backend may fall back to ZeroPolicyEvaluator if ONNX absent).
    let mut policies: Box<dyn PolicyEvaluator> = match OnnxPolicyBank::load(&cfg) {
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

    // Instantiate HAL via factory — control loop below never branches on backend type.
    let mut hal: Box<dyn RobotHal> = match args.backend {
        BackendArg::Sim => Box::new(SimHal::new(session.clone(), rt_handle.clone())),
        BackendArg::Real => Box::new(RealHandHal::new(args.real_host.clone(), args.real_port)),
        BackendArg::Fake => Box::new(FakeHal::flat_palm()),
    };

    // Wait for HAL handshake inside spawn_blocking (SimHal uses Handle::block_on).
    let is_real = matches!(args.backend, BackendArg::Real);
    let mut hal = tokio::task::spawn_blocking(move || -> Result<Box<dyn RobotHal>, String> {
        let hello_deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match hal.hello() {
                Ok(()) => {
                    info!("HAL hello handshake succeeded");
                    return Ok(hal);
                }
                Err(e) if is_real => {
                    error!("RealHandHal handshake failed: {e}");
                    return Err(e.to_string());
                }
                Err(e) if Instant::now() < hello_deadline => {
                    warn!("waiting for HAL backend ({e})...");
                    std::thread::sleep(Duration::from_millis(300));
                }
                Err(e) => return Err(e.to_string()),
            }
        }
    })
    .await?
    .map_err(std::io::Error::other)?;

    // Lock-free slots for IPC -> 50 Hz control thread handoff.
    let cmd_vel_slot: Arc<ArcSwap<Option<Stamped<CmdVel>>>> = Arc::new(ArcSwap::from_pointee(None));
    let fall_slot: Arc<ArcSwap<Option<Stamped<FallStatus>>>> =
        Arc::new(ArcSwap::from_pointee(None));
    let mode_queue: Arc<Mutex<Vec<ModeCommand>>> = Arc::new(Mutex::new(Vec::new()));
    let shutdown = Arc::new(AtomicBool::new(false));

    // Subscribe to `td/cmd/vel`.
    {
        let sub = session.declare_subscriber(KEY_CMD_VEL).await?;
        let slot = cmd_vel_slot.clone();
        let stop = shutdown.clone();
        tokio::spawn(async move {
            while !stop.load(Ordering::Relaxed) {
                match sub.recv_async().await {
                    Ok(sample) => {
                        if let Ok(v) =
                            serde_json::from_slice::<CmdVel>(&sample.payload().to_bytes())
                        {
                            slot.store(Arc::new(Some(Stamped {
                                value: v,
                                at: Instant::now(),
                            })));
                        }
                    }
                    Err(_) => break,
                }
            }
        });
    }

    // Subscribe to `td/cmd/mode`.
    {
        let sub = session.declare_subscriber(KEY_CMD_MODE).await?;
        let q = mode_queue.clone();
        let stop = shutdown.clone();
        tokio::spawn(async move {
            while !stop.load(Ordering::Relaxed) {
                match sub.recv_async().await {
                    Ok(sample) => {
                        if let Ok(cmd) =
                            serde_json::from_slice::<ModeCommand>(&sample.payload().to_bytes())
                            && let Ok(mut guard) = q.lock()
                        {
                            guard.push(cmd);
                        }
                    }
                    Err(_) => break,
                }
            }
        });
    }

    // Subscribe to `td/safety/fall` (independent `thingdroid-falld`).
    {
        let sub = session.declare_subscriber(KEY_SAFETY_FALL).await?;
        let slot = fall_slot.clone();
        let stop = shutdown.clone();
        tokio::spawn(async move {
            while !stop.load(Ordering::Relaxed) {
                match sub.recv_async().await {
                    Ok(sample) => {
                        if let Ok(f) =
                            serde_json::from_slice::<FallStatus>(&sample.payload().to_bytes())
                        {
                            slot.store(Arc::new(Some(Stamped {
                                value: f,
                                at: Instant::now(),
                            })));
                        }
                    }
                    Err(_) => break,
                }
            }
        });
    }

    let sensors_pub = session.declare_publisher(KEY_SENSORS).await?;
    let state_pub = session.declare_publisher(KEY_STATE).await?;

    let fsm_cfg = FsmConfig {
        default_gait: cfg.default_gait,
        auto_recover: cfg.auto_recover && !args.no_auto_recover,
        kp: cfg.kp,
        max_current_a: cfg.max_current_a,
    };
    let period = Duration::from_secs_f64(1.0 / f64::from(cfg.control_hz.max(1)));
    let cmd_timeout = Duration::from_secs_f64(cfg.cmd_vel_timeout_s);
    let fall_timeout = Duration::from_secs_f64(cfg.fall_status_timeout_s);

    let stop_ctrl = shutdown.clone();
    let ctrl_thread = std::thread::Builder::new()
        .name("robotd-50hz".into())
        .spawn(move || {
            let mut fsm = StateMachine::new(fsm_cfg);
            let mut last_cmd = ActuatorCmd::limp(FLAT_PALM_Q, fsm_cfg.kp, fsm_cfg.max_current_a);
            let mut seq: u64 = 0;
            let mut ever_saw_falld = false;
            let mut last_state_name = fsm.state_name();

            while !stop_ctrl.load(Ordering::Relaxed) {
                let tick_start = Instant::now();
                seq = seq.wrapping_add(1);

                // 1. Step HAL to apply previous command and read fresh sensors.
                let sensors: SensorFrame = match hal.step(&last_cmd) {
                    Ok(s) => s,
                    Err(e) => {
                        error!("HAL step error: {e}");
                        fsm.enter_fault(FaultReason::HalError(e.to_string()));
                        last_cmd =
                            ActuatorCmd::limp(last_cmd.targets, fsm_cfg.kp, fsm_cfg.max_current_a);
                        std::thread::sleep(period);
                        continue;
                    }
                };

                // 2. Publish 50 Hz sensors so `thingdroid-falld` stays fed.
                let s_msg = SensorTelemetry {
                    positions: sensors.positions,
                    velocities: sensors.velocities,
                    gyro: sensors.gyro,
                    projected_gravity: sensors.projected_gravity,
                    seq,
                };
                if let Ok(bytes) = serde_json::to_vec(&s_msg) {
                    let _ = sensors_pub.put(bytes).wait();
                }

                // 3. Read lock-free cmd_vel, mode_cmd, and fall_status with watchdogs.
                let now = Instant::now();
                let cmd_vel = match **cmd_vel_slot.load() {
                    Some(st) if now.duration_since(st.at) <= cmd_timeout => st.value,
                    _ => CmdVel::default(),
                };
                let mode_cmd = mode_queue.lock().ok().and_then(|mut q| {
                    if q.is_empty() {
                        None
                    } else {
                        Some(q.remove(0))
                    }
                });

                let fresh_fall = match **fall_slot.load() {
                    Some(st) if now.duration_since(st.at) <= fall_timeout => {
                        ever_saw_falld = true;
                        Some(st.value)
                    }
                    _ => None,
                };

                // Allow clean boot in IdleLimp before `falld` publishes its first frame,
                // unless user requests an active state or `falld` was previously connected.
                let fall_for_fsm = if fresh_fall.is_some() {
                    fresh_fall
                } else if fsm.state_name() == StateName::IdleLimp
                    && !ever_saw_falld
                    && !matches!(mode_cmd, Some(ModeCommand::Stand | ModeCommand::Recover))
                {
                    Some(FallStatus {
                        fallen: false,
                        landed: true,
                        cos_g: 1.0,
                        gyro_norm: 0.0,
                        seq: 0,
                    })
                } else {
                    None
                };

                // Handle HAL fault clear on ResetFault.
                if matches!(mode_cmd, Some(ModeCommand::ResetFault))
                    && fsm.state_name() == StateName::Fault
                    && let Err(e) = hal.clear_fault()
                {
                    warn!("HAL clear_fault failed: {e}");
                }

                // 4. Advance deterministic FSM.
                last_cmd = fsm.tick(
                    period,
                    &sensors,
                    cmd_vel,
                    mode_cmd,
                    fall_for_fsm,
                    policies.as_mut(),
                );

                if fsm.state_name() != last_state_name {
                    info!(
                        from = ?last_state_name,
                        to = ?fsm.state_name(),
                        gait = %fsm.gait().as_str(),
                        fault = ?fsm.fault_reason(),
                        "FSM transition"
                    );
                    last_state_name = fsm.state_name();
                }

                // 5. Publish telemetry at ~25 Hz (every 2 ticks) or immediately on transition.
                if seq.is_multiple_of(2) {
                    let loop_dt_ms = tick_start.elapsed().as_secs_f64() * 1000.0;
                    let tel = RobotTelemetry {
                        state: fsm.state_name(),
                        gait: fsm.gait(),
                        fault: fsm.fault_reason(),
                        cmd_vel: [cmd_vel.vx, cmd_vel.vy, cmd_vel.wz],
                        loop_dt_ms,
                        seq,
                    };
                    if let Ok(bytes) = serde_json::to_vec(&tel) {
                        let _ = state_pub.put(bytes).wait();
                    }
                }

                if let Some(rem) = period.checked_sub(tick_start.elapsed()) {
                    std::thread::sleep(rem);
                }
            }

            let _ = hal.set_torque(false);
        })?;

    tokio::signal::ctrl_c().await?;
    info!("Ctrl-C received; shutting down thingdroid-robotd");
    shutdown.store(true, Ordering::Relaxed);
    let _ = ctrl_thread.join();
    Ok(())
}
