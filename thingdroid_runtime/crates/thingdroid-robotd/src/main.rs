//! `thingdroid-robotd`: 50 Hz control daemon owning `RobotHal`, `StateMachine`, and ONNX policies.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use clap::{Parser, ValueEnum};
use thingdroid_control::config::RuntimeConfig;
use thingdroid_control::fsm::{FaultReason, FsmConfig, StateMachine};
use thingdroid_control::hal::{
    ActuatorCmd, FakeHal, HalError, RealHandConfig, RealHandHal, RobotHal, SensorFrame, SimHal,
};
use thingdroid_control::policy::{OnnxPolicyBank, PolicyEvaluator, ZeroPolicyEvaluator};
use thingdroid_core::StateName;
use thingdroid_ipc::{
    CmdVel, ENV_ZENOH_SOCKET, FallStatus, ModeCommand, ModeCommandSubscriber, RobotTelemetry,
    SensorTelemetry, Topic, TopicPublisher, TopicSubscriber, default_socket_path,
    open_session_with_retry,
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
    #[arg(short, long, env = ENV_ZENOH_SOCKET)]
    socket: Option<String>,
    #[arg(long)]
    no_auto_recover: bool,
    #[arg(long)]
    real_host: Option<String>,
    #[arg(long)]
    real_motion_port: Option<u16>,
    #[arg(long)]
    real_mgmt_port: Option<u16>,
    #[arg(long)]
    real_skip_mgmt_init: bool,
    #[arg(long)]
    dump_csv: Option<PathBuf>,
}

struct CsvDumper {
    writer: BufWriter<File>,
    started_at: Instant,
}

impl CsvDumper {
    fn create(path: &Path) -> std::io::Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut writer = BufWriter::new(File::create(path)?);
        write!(
            writer,
            "seq,t_s,state,torque,kp,kd,max_cur_a,cmd_vx,cmd_vy,cmd_wz,gx,gy,gz,wx,wy,wz"
        )?;
        for i in 0..20 {
            write!(writer, ",q{i}")?;
        }
        for i in 0..20 {
            write!(writer, ",dq{i}")?;
        }
        for i in 0..20 {
            write!(writer, ",tgt{i}")?;
        }
        writeln!(writer)?;
        writer.flush()?;
        Ok(Self {
            writer,
            started_at: Instant::now(),
        })
    }

    fn write_tick(
        &mut self,
        seq: u64,
        state: StateName,
        cmd_vel: CmdVel,
        sensors: &SensorFrame,
        cmd: &ActuatorCmd,
    ) {
        let t_s = self.started_at.elapsed().as_secs_f64();
        let _ = write!(
            self.writer,
            "{seq},{t_s:.4},{state:?},{},{},{},{:.3},{:.4},{:.4},{:.4},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5}",
            u8::from(cmd.torque_enabled),
            cmd.position_p_gain,
            cmd.position_d_gain,
            cmd.max_current_a,
            cmd_vel.vx,
            cmd_vel.vy,
            cmd_vel.wz,
            sensors.projected_gravity_body[0],
            sensors.projected_gravity_body[1],
            sensors.projected_gravity_body[2],
            sensors.imu_ang_vel_rad_s[0],
            sensors.imu_ang_vel_rad_s[1],
            sensors.imu_ang_vel_rad_s[2],
        );
        for v in sensors.joint_positions_rad {
            let _ = write!(self.writer, ",{v:.5}");
        }
        for v in sensors.joint_velocities_rad_s {
            let _ = write!(self.writer, ",{v:.5}");
        }
        for v in cmd.target_positions_rad {
            let _ = write!(self.writer, ",{v:.5}");
        }
        let _ = writeln!(self.writer);
        if seq.is_multiple_of(25) {
            let _ = self.writer.flush();
        }
    }

    fn flush(&mut self) {
        let _ = self.writer.flush();
    }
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
    real_cfg: RealHandConfig,
) -> Result<Box<dyn RobotHal>, HalError> {
    let mut hal: Box<dyn RobotHal> = match backend {
        BackendArg::Sim => Box::new(SimHal::new(session, rt_handle)),
        BackendArg::Real => Box::new(RealHandHal::from_config(real_cfg)),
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
    slot: StampedSlot<T>,
    shutdown: Arc<AtomicBool>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>>
where
    T: Topic,
{
    let sub = TopicSubscriber::<T>::new(session).await?;
    tokio::spawn(async move {
        while !shutdown.load(Ordering::Relaxed) {
            match sub.recv().await {
                Ok(value) => slot.store(Arc::new(Some(Stamped {
                    value,
                    at: Instant::now(),
                }))),
                Err(e) => {
                    warn!(key = T::KEY, "subscriber error: {e}");
                    break;
                }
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
    let sub = ModeCommandSubscriber::new(session).await?;
    tokio::spawn(async move {
        while !shutdown.load(Ordering::Relaxed) {
            match sub.recv().await {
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
                Err(e) => {
                    warn!(key = ModeCommand::KEY, "mode subscriber error: {e}");
                    break;
                }
            }
        }
    });
    Ok(())
}

async fn spawn_publisher_task<T>(
    session: &zenoh::Session,
    shutdown: Arc<AtomicBool>,
) -> Result<watch::Sender<Option<T>>, Box<dyn std::error::Error + Send + Sync>>
where
    T: Topic + Clone,
{
    let pub_handle = TopicPublisher::<T>::new(session).await?;
    let (tx, mut rx) = watch::channel::<Option<T>>(None);
    tokio::spawn(async move {
        while !shutdown.load(Ordering::Relaxed) {
            if rx.changed().await.is_err() {
                break;
            }
            let payload = rx.borrow_and_update().clone();
            if let Some(msg) = payload
                && let Err(e) = pub_handle.publish(&msg).await
            {
                warn!(key = T::KEY, "zenoh publish failed: {e}");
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
    sensors_tx: watch::Sender<Option<SensorTelemetry>>,
    state_tx: watch::Sender<Option<RobotTelemetry>>,
    csv_dumper: Option<CsvDumper>,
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
    state_tx: &watch::Sender<Option<RobotTelemetry>>,
    fsm: &StateMachine,
    cmd_vel: CmdVel,
    loop_dt_ms: f64,
    seq: u64,
) {
    state_tx.send_replace(Some(RobotTelemetry {
        state: fsm.state_name(),
        locomotion_mode: fsm.locomotion_mode(),
        fault: fsm.fault_reason().map(ToString::to_string),
        cmd_vel: cmd_vel.as_array(),
        loop_dt_ms,
        seq,
    }));
}

fn run_control_loop(mut ctx: ControlLoopContext) {
    let mut fsm = StateMachine::new(ctx.fsm_cfg);
    let mut seq: u64 = 0;
    let mut last_state_name = fsm.state_name();

    while !ctx.shutdown.load(Ordering::Relaxed) {
        let tick_start = Instant::now();
        seq = seq.wrapping_add(1);

        // 1. Read fresh sensors at the start of the 50 Hz tick (~1.1 ms on RealHandHal).
        let sensors: SensorFrame = match ctx.hal.read_sensors() {
            Ok(s) => s,
            Err(e) => {
                error!("HAL read_sensors error: {e}");
                fsm.enter_fault(FaultReason::HalError(e.to_string()));
                let limp = ActuatorCmd::limp(
                    fsm.last_finite_positions(),
                    ctx.fsm_cfg.kp,
                    ctx.fsm_cfg.kd,
                    ctx.fsm_cfg.max_current_a,
                );
                let _ = ctx.hal.write_cmd(&limp);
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
        ctx.sensors_tx.send_replace(Some(SensorTelemetry {
            joint_positions_rad: sensors.joint_positions_rad,
            joint_velocities_rad_s: sensors.joint_velocities_rad_s,
            imu_ang_vel_rad_s: sensors.imu_ang_vel_rad_s,
            projected_gravity_body: sensors.projected_gravity_body,
            locomotion_mode: fsm.locomotion_mode(),
            seq,
        }));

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

        // 4. Advance deterministic FSM and immediately write command (zero 1-tick sleep lag).
        let cmd = fsm.tick(
            ctx.period,
            &sensors,
            cmd_vel,
            mode_cmd,
            fresh_fall,
            ctx.policies.as_mut(),
        );
        if let Err(e) = ctx.hal.write_cmd(&cmd) {
            error!("HAL write_cmd error: {e}");
            fsm.enter_fault(FaultReason::HalError(e.to_string()));
            let _ = ctx.hal.set_torque(false);
        }
        if let Some(dumper) = ctx.csv_dumper.as_mut() {
            dumper.write_tick(seq, fsm.state_name(), cmd_vel, &sensors, &cmd);
        }

        let transitioned = fsm.state_name() != last_state_name;
        if transitioned {
            if let Some(dumper) = ctx.csv_dumper.as_mut() {
                dumper.flush();
            }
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

    if let Some(dumper) = ctx.csv_dumper.as_mut() {
        dumper.flush();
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
    let socket = args
        .socket
        .or_else(|| cfg.zenoh_socket.clone())
        .unwrap_or_else(|| default_socket_path().to_string_lossy().into_owned());

    info!(
        backend = ?args.backend,
        socket = %socket,
        default_locomotion_mode = %cfg.default_locomotion_mode.as_str(),
        "starting thingdroid-robotd"
    );

    let session = open_session_with_retry(&socket, Duration::from_millis(300)).await;
    let rt_handle = tokio::runtime::Handle::current();

    // Load policies (fake backend may fall back to ZeroPolicyEvaluator if ONNX absent).
    let policies: Box<dyn PolicyEvaluator> = match OnnxPolicyBank::load(&cfg) {
        Ok(bank) => {
            info!("loaded all 8 ONNX policies (4 locomotion + 4 recovery)");
            Box::new(bank)
        }
        Err(e) if matches!(args.backend, BackendArg::Fake) => {
            warn!("falling back to ZeroPolicyEvaluator on fake backend: {e}");
            Box::new(ZeroPolicyEvaluator)
        }
        Err(e) => return Err(e.into()),
    };

    if matches!(args.backend, BackendArg::Real) && !RealHandHal::is_supported() {
        warn!(
            "thingdroid-robotd was built in simulation-only mode (ah-v6-sdk >= 0.3.0 not installed at build time)"
        );
    }

    let mut real_cfg = cfg.real_hand.clone();
    real_cfg.initial_kp = cfg.kp;
    real_cfg.position_d_gain = cfg.kd;
    real_cfg.control_hz = cfg.control_hz;
    if let Some(host) = args.real_host {
        real_cfg.host = host;
    }
    if let Some(port) = args.real_motion_port {
        real_cfg.motion_port = port;
    }
    if let Some(port) = args.real_mgmt_port {
        real_cfg.mgmt_port = port;
    }
    if args.real_skip_mgmt_init {
        real_cfg.skip_mgmt_init = true;
    }

    let hal = connect_hal(args.backend, session.clone(), rt_handle, real_cfg).await?;

    let cmd_vel_slot: StampedSlot<CmdVel> = Arc::new(ArcSwap::from_pointee(None));
    let fall_slot: StampedSlot<FallStatus> = Arc::new(ArcSwap::from_pointee(None));
    let mode_queue: Arc<Mutex<VecDeque<ModeCommand>>> =
        Arc::new(Mutex::new(VecDeque::with_capacity(MODE_QUEUE_CAPACITY)));
    let estop_latched = Arc::new(AtomicBool::new(false));
    let shutdown = Arc::new(AtomicBool::new(false));

    spawn_stamped_subscriber::<CmdVel>(&session, cmd_vel_slot.clone(), shutdown.clone()).await?;
    spawn_stamped_subscriber::<FallStatus>(&session, fall_slot.clone(), shutdown.clone()).await?;
    spawn_mode_subscriber(
        &session,
        mode_queue.clone(),
        estop_latched.clone(),
        shutdown.clone(),
    )
    .await?;

    let sensors_tx = spawn_publisher_task::<SensorTelemetry>(&session, shutdown.clone()).await?;
    let state_tx = spawn_publisher_task::<RobotTelemetry>(&session, shutdown.clone()).await?;

    let csv_dumper = match args.dump_csv.as_deref() {
        Some(path) => {
            let dumper = CsvDumper::create(path)?;
            info!(path = %path.display(), "50 Hz joint/IMU CSV dump enabled");
            Some(dumper)
        }
        None => None,
    };

    let ctx = ControlLoopContext {
        hal,
        policies,
        fsm_cfg: FsmConfig {
            default_locomotion_mode: cfg.default_locomotion_mode,
            auto_recover: cfg.auto_recover && !args.no_auto_recover,
            kp: cfg.kp,
            walking_kp: cfg.walking_kp,
            kd: cfg.kd,
            max_current_a: cfg.max_current_a,
            walking_max_current_a: cfg.walking_max_current_a,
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
        csv_dumper,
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

#[cfg(test)]
mod tests {
    use super::*;
    use thingdroid_control::fsm::FsmConfig;
    use thingdroid_core::{LocomotionMode, StateName};

    #[test]
    fn pop_mode_command_preserves_fifo_and_prioritizes_estop() {
        let estop = AtomicBool::new(false);
        let queue = Mutex::new(VecDeque::new());

        assert_eq!(pop_mode_command(&estop, &queue), None);

        {
            let mut q = queue.lock().unwrap();
            q.push_back(ModeCommand::Stand);
            q.push_back(ModeCommand::SetLocomotionMode {
                mode: LocomotionMode::Crab,
            });
            q.push_back(ModeCommand::Limp);
        }

        // Normal FIFO ordering when estop is not latched
        assert_eq!(pop_mode_command(&estop, &queue), Some(ModeCommand::Stand));

        // Latching estop preempts remaining commands, clears queue, and resets latch
        estop.store(true, Ordering::Release);
        assert_eq!(pop_mode_command(&estop, &queue), Some(ModeCommand::EStop));
        assert!(!estop.load(Ordering::Acquire));
        assert!(queue.lock().unwrap().is_empty());
        assert_eq!(pop_mode_command(&estop, &queue), None);
    }

    #[test]
    fn publish_telemetry_emits_current_fsm_snapshot() {
        let (tx, rx) = watch::channel(None);
        let fsm = StateMachine::new(FsmConfig::default());
        let cmd = CmdVel {
            vx: 0.12,
            vy: -0.04,
            wz: 0.3,
            seq: 7,
        };
        publish_telemetry(&tx, &fsm, cmd, 19.8, 42);

        let snap = rx.borrow().clone().expect("telemetry published");
        assert_eq!(snap.state, StateName::IdleLimp);
        assert_eq!(snap.locomotion_mode, LocomotionMode::Thing);
        assert_eq!(snap.fault, None);
        assert_eq!(snap.cmd_vel, [0.12, -0.04, 0.3]);
        assert!((snap.loop_dt_ms - 19.8).abs() < 1e-9);
        assert_eq!(snap.seq, 42);
    }
}
