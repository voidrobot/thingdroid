//! `thingdroid-teleop`: Unified Keyboard (`crossterm`) + Xbox (`gilrs`) teleoperation node.

use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use clap::{Parser, ValueEnum};
use crossterm::event::{self, Event as KeyEvt, KeyCode, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use gilrs::{Axis, Button, EventType, Gilrs};
use thingdroid_ipc::{
    CmdVel, DEFAULT_ZENOH_ENDPOINT, GaitMode, KEY_CMD_MODE, KEY_CMD_VEL, KEY_STATE, ModeCommand,
    RobotTelemetry, open_client_session_with_retry,
};
use tokio::sync::watch;
use tracing::{info, warn};

const MAX_VX: f64 = 0.10;
const MAX_VY: f64 = 0.12;
const MAX_WZ: f64 = 0.50;
const STICK_DEADZONE: f64 = 0.10;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum InputMode {
    Keyboard,
    Xbox,
}

#[derive(Debug, Parser)]
#[command(
    name = "thingdroid-teleop",
    about = "Keyboard / Xbox teleop node for ThingDroid"
)]
struct Args {
    #[arg(long, value_enum, default_value = "keyboard")]
    input: InputMode,
    #[arg(long, default_value = DEFAULT_ZENOH_ENDPOINT)]
    zenoh_endpoint: String,
}

/// `io::Write` wrapper converting bare `\n` into `\r\n` so `tracing` logs stay
/// left-aligned while the terminal is in `crossterm` raw mode (`ONLCR` disabled).
struct CrLfWriter<W: Write> {
    inner: W,
    prev_cr: bool,
}

impl<W: Write> CrLfWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            prev_cr: false,
        }
    }
}

impl<W: Write> Write for CrLfWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut start = 0;
        for (i, &b) in buf.iter().enumerate() {
            if b == b'\n' && !self.prev_cr {
                if start < i {
                    self.inner.write_all(&buf[start..i])?;
                }
                self.inner.write_all(b"\r\n")?;
                start = i + 1;
            }
            self.prev_cr = b == b'\r';
        }
        if start < buf.len() {
            self.inner.write_all(&buf[start..])?;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct RawModeGuard;

impl RawModeGuard {
    fn enter() -> std::io::Result<Self> {
        enable_raw_mode()?;
        Ok(Self)
    }
}

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        if let Err(e) = disable_raw_mode() {
            warn!("failed to restore terminal raw mode: {e}");
        }
    }
}

fn apply_deadzone(v: f32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let f = f64::from(v).clamp(-1.0, 1.0);
    if f.abs() < STICK_DEADZONE { 0.0 } else { f }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    tracing_subscriber::fmt()
        .with_writer(|| CrLfWriter::new(io::stdout()))
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let args = Args::parse();
    info!(input = ?args.input, endpoint = %args.zenoh_endpoint, "starting thingdroid-teleop");

    let session =
        open_client_session_with_retry(&args.zenoh_endpoint, Duration::from_millis(300)).await;
    let vel_pub = session.declare_publisher(KEY_CMD_VEL).await?;
    let mode_pub = session.declare_publisher(KEY_CMD_MODE).await?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let (gait_tx, _gait_rx) = watch::channel(GaitMode::Thing);

    // Track robot gait and print telemetry updates periodically.
    {
        let sub = session.declare_subscriber(KEY_STATE).await?;
        let stop = shutdown.clone();
        tokio::spawn(async move {
            let mut count: u64 = 0;
            while !stop.load(Ordering::Relaxed) {
                match sub.recv_async().await {
                    Ok(sample) => {
                        count += 1;
                        match serde_json::from_slice::<RobotTelemetry>(&sample.payload().to_bytes())
                        {
                            Ok(tel) => {
                                let _ = gait_tx.send(tel.gait);
                                if count.is_multiple_of(20) {
                                    info!(
                                        state = ?tel.state,
                                        gait = %tel.gait.as_str(),
                                        fault = ?tel.fault,
                                        loop_ms = format_args!("{:.2}", tel.loop_dt_ms),
                                        "telemetry"
                                    );
                                }
                            }
                            Err(e) => warn!("failed to deserialize RobotTelemetry: {e}"),
                        }
                    }
                    Err(_) => break,
                }
            }
        });
    }

    match args.input {
        InputMode::Keyboard => run_keyboard(&vel_pub, &mode_pub).await?,
        InputMode::Xbox => run_xbox(&vel_pub, &mode_pub).await?,
    }

    shutdown.store(true, Ordering::Relaxed);
    Ok(())
}

async fn publish_mode(
    mode_pub: &zenoh::pubsub::Publisher<'_>,
    cmd: ModeCommand,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    info!(?cmd, "sending mode command");
    mode_pub.put(serde_json::to_vec(&cmd)?).await?;
    Ok(())
}

async fn run_keyboard(
    vel_pub: &zenoh::pubsub::Publisher<'_>,
    mode_pub: &zenoh::pubsub::Publisher<'_>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    println!(
        "\r\nKeyboard Teleop: [W/S]=vy  [A/D]=vx  [Q/E]=wz  [Space]=stop  [Enter]=Stand\r\n\
         [1]=HermitCrab  [2]=Spider  [3]=Crab  [4]=Thing  [R]=Recover  [L]=Limp  [Esc]=E-Stop  [Backspace]=ResetFault  [Ctrl-C]=Quit\r\n"
    );
    let _guard = RawModeGuard::enter()?;
    run_keyboard_loop(vel_pub, mode_pub).await
}

async fn run_keyboard_loop(
    vel_pub: &zenoh::pubsub::Publisher<'_>,
    mode_pub: &zenoh::pubsub::Publisher<'_>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut cmd = CmdVel::default();
    let mut seq: u64 = 0;

    loop {
        if event::poll(Duration::from_millis(50))?
            && let KeyEvt::Key(k) = event::read()?
        {
            if k.modifiers.contains(KeyModifiers::CONTROL) && k.code == KeyCode::Char('c') {
                break;
            }
            match k.code {
                KeyCode::Char('w' | 'W') => cmd.vy = MAX_VY,
                KeyCode::Char('s' | 'S') => cmd.vy = -0.10,
                KeyCode::Char('d' | 'D') => cmd.vx = MAX_VX,
                KeyCode::Char('a' | 'A') => cmd.vx = -MAX_VX,
                KeyCode::Char('q' | 'Q') => cmd.wz = MAX_WZ,
                KeyCode::Char('e' | 'E') => cmd.wz = -0.35,
                KeyCode::Char(' ') => {
                    cmd.vx = 0.0;
                    cmd.vy = 0.0;
                    cmd.wz = 0.0;
                }
                KeyCode::Enter => publish_mode(mode_pub, ModeCommand::Stand).await?,
                KeyCode::Char('1') => {
                    publish_mode(
                        mode_pub,
                        ModeCommand::SetGait {
                            gait: GaitMode::HermitCrab,
                        },
                    )
                    .await?;
                }
                KeyCode::Char('2') => {
                    publish_mode(
                        mode_pub,
                        ModeCommand::SetGait {
                            gait: GaitMode::Spider,
                        },
                    )
                    .await?;
                }
                KeyCode::Char('3') => {
                    publish_mode(
                        mode_pub,
                        ModeCommand::SetGait {
                            gait: GaitMode::Crab,
                        },
                    )
                    .await?;
                }
                KeyCode::Char('4') => {
                    publish_mode(
                        mode_pub,
                        ModeCommand::SetGait {
                            gait: GaitMode::Thing,
                        },
                    )
                    .await?;
                }
                KeyCode::Char('r' | 'R') => publish_mode(mode_pub, ModeCommand::Recover).await?,
                KeyCode::Char('l' | 'L') => publish_mode(mode_pub, ModeCommand::Limp).await?,
                KeyCode::Esc => publish_mode(mode_pub, ModeCommand::EStop).await?,
                KeyCode::Backspace => publish_mode(mode_pub, ModeCommand::ResetFault).await?,
                _ => {}
            }
        }
        seq = seq.wrapping_add(1);
        cmd.seq = seq;
        vel_pub.put(serde_json::to_vec(&cmd)?).await?;
    }
    Ok(())
}

async fn run_xbox(
    vel_pub: &zenoh::pubsub::Publisher<'_>,
    mode_pub: &zenoh::pubsub::Publisher<'_>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut gilrs = Gilrs::new().map_err(|e| format!("gilrs init failed: {e}"))?;
    info!(
        "Xbox Teleop active: L-Stick=vx/vy, R-Stick-X=wz, A=Thing, B=Spider, X=Crab, Y=HermitCrab, DPadUp=Stand, DPadDown=Limp, DPadLeft=Recover, LB+RB=EStop, Start=ResetFault"
    );

    let mut cmd = CmdVel::default();
    let mut lb = false;
    let mut rb = false;
    let mut seq: u64 = 0;

    loop {
        while let Some(ev) = gilrs.next_event() {
            match ev.event {
                EventType::Disconnected => {
                    warn!("Xbox controller disconnected; zeroing cmd_vel");
                    cmd = CmdVel::default();
                    lb = false;
                    rb = false;
                }
                EventType::AxisChanged(Axis::LeftStickX, v, _) => {
                    cmd.vx = apply_deadzone(v) * MAX_VX;
                }
                EventType::AxisChanged(Axis::LeftStickY, v, _) => {
                    cmd.vy = apply_deadzone(v) * MAX_VY;
                }
                EventType::AxisChanged(Axis::RightStickX, v, _) => {
                    cmd.wz = -apply_deadzone(v) * MAX_WZ;
                }
                EventType::ButtonPressed(Button::South, _) => {
                    publish_mode(
                        mode_pub,
                        ModeCommand::SetGait {
                            gait: GaitMode::Thing,
                        },
                    )
                    .await?;
                }
                EventType::ButtonPressed(Button::East, _) => {
                    publish_mode(
                        mode_pub,
                        ModeCommand::SetGait {
                            gait: GaitMode::Spider,
                        },
                    )
                    .await?;
                }
                EventType::ButtonPressed(Button::West, _) => {
                    publish_mode(
                        mode_pub,
                        ModeCommand::SetGait {
                            gait: GaitMode::Crab,
                        },
                    )
                    .await?;
                }
                EventType::ButtonPressed(Button::North, _) => {
                    publish_mode(
                        mode_pub,
                        ModeCommand::SetGait {
                            gait: GaitMode::HermitCrab,
                        },
                    )
                    .await?;
                }
                EventType::ButtonPressed(Button::DPadUp, _) => {
                    publish_mode(mode_pub, ModeCommand::Stand).await?;
                }
                EventType::ButtonPressed(Button::DPadDown, _) => {
                    publish_mode(mode_pub, ModeCommand::Limp).await?;
                }
                EventType::ButtonPressed(Button::DPadLeft, _) => {
                    publish_mode(mode_pub, ModeCommand::Recover).await?;
                }
                EventType::ButtonPressed(Button::Start, _) => {
                    publish_mode(mode_pub, ModeCommand::ResetFault).await?;
                }
                EventType::ButtonPressed(Button::LeftTrigger, _) => {
                    lb = true;
                    if lb && rb {
                        publish_mode(mode_pub, ModeCommand::EStop).await?;
                    }
                }
                EventType::ButtonReleased(Button::LeftTrigger, _) => lb = false,
                EventType::ButtonPressed(Button::RightTrigger, _) => {
                    rb = true;
                    if lb && rb {
                        publish_mode(mode_pub, ModeCommand::EStop).await?;
                    }
                }
                EventType::ButtonReleased(Button::RightTrigger, _) => rb = false,
                _ => {}
            }
        }
        seq = seq.wrapping_add(1);
        cmd.seq = seq;
        vel_pub.put(serde_json::to_vec(&cmd)?).await?;

        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            _ = tokio::time::sleep(Duration::from_millis(50)) => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crlf_writer_normalizes_bare_lf_without_doubling_crlf() {
        let mut out = Vec::new();
        {
            let mut w = CrLfWriter::new(&mut out);
            w.write_all(b"line1\nline2\r\nline3\n").unwrap();
            w.flush().unwrap();
        }
        assert_eq!(out, b"line1\r\nline2\r\nline3\r\n");
    }

    #[test]
    fn deadzone_handles_nan_bounds_and_threshold() {
        assert_eq!(apply_deadzone(f32::NAN), 0.0);
        assert_eq!(apply_deadzone(f32::INFINITY), 0.0);
        assert_eq!(apply_deadzone(0.05), 0.0);
        assert_eq!(apply_deadzone(-0.09), 0.0);
        assert!((apply_deadzone(0.5) - 0.5).abs() < 1e-6);
        assert_eq!(apply_deadzone(2.5), 1.0);
        assert_eq!(apply_deadzone(-2.5), -1.0);
    }
}
