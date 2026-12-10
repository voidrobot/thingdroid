//! `thingdroid-teleop`: Unified Xbox (`gilrs`) + Keyboard (`crossterm`) teleoperation node.
//!
//! Automatically uses an attached Xbox controller when present, and falls back to
//! keyboard control when no controller is connected (with hot-plug switching).

use std::io::{self, IsTerminal, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use clap::Parser;
use crossterm::event::{self, Event as KeyEvt, KeyCode, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use gilrs::{Axis, Button, EventType, Gilrs};
use thingdroid_core::LocomotionMode;
use thingdroid_ipc::{
    CmdVel, CmdVelPublisher, ENV_ZENOH_SOCKET, ModeCommand, ModeCommandPublisher,
    RobotTelemetrySubscriber, default_socket_path, open_session_with_retry,
};
use tracing::{info, warn};

const MAX_VX: f64 = 0.10;
const MAX_VY: f64 = 0.12;
const MAX_WZ: f64 = 0.50;
const STICK_DEADZONE: f64 = 0.10;

/// Canonical Linux `xpad` identity for Xbox 360 Wireless Receiver (`045e:02a1`).
const XBOX_360_WIRELESS_VENDOR_ID: u16 = 0x045e;
const XBOX_360_WIRELESS_PRODUCT_ID: u16 = 0x02a1;
const XBOX_360_WIRELESS_NAME: &str = "Xbox 360 Wireless Receiver";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveInput {
    Xbox,
    Keyboard,
}

#[derive(Debug, Parser)]
#[command(
    name = "thingdroid-teleop",
    about = "Auto-selecting Xbox / Keyboard teleop node for ThingDroid"
)]
struct Args {
    #[arg(short, long, env = ENV_ZENOH_SOCKET)]
    socket: Option<String>,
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
    let socket = args
        .socket
        .unwrap_or_else(|| default_socket_path().to_string_lossy().into_owned());
    info!(socket = %socket, "starting thingdroid-teleop (auto Xbox/Keyboard)");

    let session = open_session_with_retry(&socket, Duration::from_millis(300)).await;
    let vel_pub = CmdVelPublisher::new(&session).await?;
    let mode_pub = ModeCommandPublisher::new(&session).await?;
    let shutdown = Arc::new(AtomicBool::new(false));

    // Print robot telemetry updates periodically.
    {
        let sub = RobotTelemetrySubscriber::new(&session).await?;
        let stop = shutdown.clone();
        tokio::spawn(async move {
            let mut count: u64 = 0;
            while !stop.load(Ordering::Relaxed) {
                match sub.recv().await {
                    Ok(tel) => {
                        count += 1;
                        if count.is_multiple_of(20) {
                            info!(
                                state = ?tel.state,
                                locomotion_mode = %tel.locomotion_mode.as_str(),
                                fault = ?tel.fault,
                                loop_ms = format_args!("{:.2}", tel.loop_dt_ms),
                                "telemetry"
                            );
                        }
                    }
                    Err(e) => {
                        warn!("failed to receive RobotTelemetry: {e}");
                        break;
                    }
                }
            }
        });
    }

    run_auto_teleop(&vel_pub, &mode_pub).await?;

    shutdown.store(true, Ordering::Relaxed);
    Ok(())
}

fn is_xbox_360_wireless_receiver(
    name: &str,
    vendor_id: Option<u16>,
    product_id: Option<u16>,
) -> bool {
    (vendor_id == Some(XBOX_360_WIRELESS_VENDOR_ID)
        && product_id == Some(XBOX_360_WIRELESS_PRODUCT_ID))
        || name.trim().eq_ignore_ascii_case(XBOX_360_WIRELESS_NAME)
}

fn is_target_gamepad(gp: &gilrs::Gamepad<'_>) -> bool {
    is_xbox_360_wireless_receiver(gp.name(), gp.vendor_id(), gp.product_id())
}

fn has_connected_xbox_receiver(gilrs: Option<&Gilrs>) -> bool {
    gilrs.is_some_and(|g| {
        g.gamepads()
            .any(|(_, gp)| gp.is_connected() && is_target_gamepad(&gp))
    })
}

fn resolve_active_input(
    prev: ActiveInput,
    gamepad_connected: bool,
    cmd: &mut CmdVel,
    lb: &mut bool,
    rb: &mut bool,
) -> (ActiveInput, bool) {
    let next = if gamepad_connected {
        ActiveInput::Xbox
    } else {
        ActiveInput::Keyboard
    };
    if next != prev {
        *cmd = CmdVel::default();
        *lb = false;
        *rb = false;
        (next, true)
    } else {
        (next, false)
    }
}

fn log_active_input_help(active: ActiveInput) {
    match active {
        ActiveInput::Xbox => {
            info!(
                "Active input: Xbox controller (L-Stick=vx/vy, R-Stick-X=wz, A=Thing, B=Spider, X=Crab, Y=HermitCrab, DPadUp=Stand, DPadDown=Limp, DPadLeft=Recover, LB+RB=EStop, Start=ResetFault)"
            );
        }
        ActiveInput::Keyboard => {
            info!(
                "Active input: Keyboard ([W/S]=vy [A/D]=vx [Q/E]=wz [Space]=stop [Enter]=Stand [1]=HermitCrab [2]=Spider [3]=Crab [4]=Thing [R]=Recover [L]=Limp [Esc]=E-Stop [Backspace]=ResetFault [Ctrl-C]=Quit)"
            );
        }
    }
}

async fn publish_mode(
    mode_pub: &ModeCommandPublisher,
    cmd: ModeCommand,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    info!(?cmd, "sending mode command");
    mode_pub.publish(&cmd).await?;
    Ok(())
}

async fn handle_keyboard_key(
    code: KeyCode,
    cmd: &mut CmdVel,
    mode_pub: &ModeCommandPublisher,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    match code {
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
                ModeCommand::SetLocomotionMode {
                    mode: LocomotionMode::HermitCrab,
                },
            )
            .await?;
        }
        KeyCode::Char('2') => {
            publish_mode(
                mode_pub,
                ModeCommand::SetLocomotionMode {
                    mode: LocomotionMode::Spider,
                },
            )
            .await?;
        }
        KeyCode::Char('3') => {
            publish_mode(
                mode_pub,
                ModeCommand::SetLocomotionMode {
                    mode: LocomotionMode::Crab,
                },
            )
            .await?;
        }
        KeyCode::Char('4') => {
            publish_mode(
                mode_pub,
                ModeCommand::SetLocomotionMode {
                    mode: LocomotionMode::Thing,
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
    Ok(())
}

async fn handle_xbox_event(
    event: EventType,
    cmd: &mut CmdVel,
    lb: &mut bool,
    rb: &mut bool,
    mode_pub: &ModeCommandPublisher,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    match event {
        EventType::Disconnected => {
            warn!("Xbox controller disconnected; zeroing cmd_vel");
            *cmd = CmdVel::default();
            *lb = false;
            *rb = false;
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
                ModeCommand::SetLocomotionMode {
                    mode: LocomotionMode::Thing,
                },
            )
            .await?;
        }
        EventType::ButtonPressed(Button::East, _) => {
            publish_mode(
                mode_pub,
                ModeCommand::SetLocomotionMode {
                    mode: LocomotionMode::Spider,
                },
            )
            .await?;
        }
        EventType::ButtonPressed(Button::West, _) => {
            publish_mode(
                mode_pub,
                ModeCommand::SetLocomotionMode {
                    mode: LocomotionMode::Crab,
                },
            )
            .await?;
        }
        EventType::ButtonPressed(Button::North, _) => {
            publish_mode(
                mode_pub,
                ModeCommand::SetLocomotionMode {
                    mode: LocomotionMode::HermitCrab,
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
            *lb = true;
            if *lb && *rb {
                publish_mode(mode_pub, ModeCommand::EStop).await?;
            }
        }
        EventType::ButtonReleased(Button::LeftTrigger, _) => *lb = false,
        EventType::ButtonPressed(Button::RightTrigger, _) => {
            *rb = true;
            if *lb && *rb {
                publish_mode(mode_pub, ModeCommand::EStop).await?;
            }
        }
        EventType::ButtonReleased(Button::RightTrigger, _) => *rb = false,
        _ => {}
    }
    Ok(())
}

async fn run_auto_teleop(
    vel_pub: &CmdVelPublisher,
    mode_pub: &ModeCommandPublisher,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut gilrs = match Gilrs::new() {
        Ok(g) => Some(g),
        Err(e) => {
            warn!("gilrs init failed ({e}); running keyboard-only");
            None
        }
    };

    let tty_available = io::stdin().is_terminal();
    let _raw_guard = if tty_available {
        Some(RawModeGuard::enter()?)
    } else {
        warn!("stdin is not a TTY; keyboard fallback is disabled");
        None
    };

    let mut active = if has_connected_xbox_receiver(gilrs.as_ref()) {
        ActiveInput::Xbox
    } else {
        ActiveInput::Keyboard
    };
    log_active_input_help(active);

    let mut cmd = CmdVel::default();
    let mut lb = false;
    let mut rb = false;
    let mut seq: u64 = 0;

    loop {
        // 1. Drain gamepad events first so hot-plug/disconnect updates `is_connected()`.
        if let Some(g) = gilrs.as_mut() {
            while let Some(ev) = g.next_event() {
                if !is_target_gamepad(&g.gamepad(ev.id)) {
                    continue;
                }
                if active == ActiveInput::Xbox
                    || matches!(ev.event, EventType::Connected | EventType::Disconnected)
                {
                    handle_xbox_event(ev.event, &mut cmd, &mut lb, &mut rb, mode_pub).await?;
                }
            }
        }

        // 2. Re-evaluate active input source on hot-plug/unplug transitions.
        let (next_active, switched) = resolve_active_input(
            active,
            has_connected_xbox_receiver(gilrs.as_ref()),
            &mut cmd,
            &mut lb,
            &mut rb,
        );
        if switched {
            active = next_active;
            info!(active = ?active, "input source switched; cmd_vel zeroed");
            log_active_input_help(active);
        }

        // 3. Drain terminal key events (Ctrl-C always exits; controls apply in Keyboard mode).
        if tty_available {
            while event::poll(Duration::ZERO)? {
                if let KeyEvt::Key(k) = event::read()? {
                    if k.modifiers.contains(KeyModifiers::CONTROL) && k.code == KeyCode::Char('c') {
                        return Ok(());
                    }
                    if active == ActiveInput::Keyboard {
                        handle_keyboard_key(k.code, &mut cmd, mode_pub).await?;
                    }
                }
            }
        }

        seq = seq.wrapping_add(1);
        cmd.seq = seq;
        vel_pub.publish(&cmd).await?;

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

    #[test]
    fn active_input_switches_and_zeroes_cmd_vel_on_hotplug() {
        let mut cmd = CmdVel {
            vx: 0.1,
            vy: 0.12,
            wz: 0.5,
            seq: 42,
        };
        let mut lb = true;
        let mut rb = true;

        // No change -> keeps cmd_vel and trigger latches
        let (mode, switched) =
            resolve_active_input(ActiveInput::Keyboard, false, &mut cmd, &mut lb, &mut rb);
        assert_eq!(mode, ActiveInput::Keyboard);
        assert!(!switched);
        assert_eq!(cmd.vy, 0.12);

        // Controller plugged in -> switches to Xbox and zeroes cmd_vel
        let (mode, switched) = resolve_active_input(mode, true, &mut cmd, &mut lb, &mut rb);
        assert_eq!(mode, ActiveInput::Xbox);
        assert!(switched);
        assert_eq!(cmd, CmdVel::default());
        assert!(!lb && !rb);

        // Controller unplugged -> falls back to Keyboard and zeroes cmd_vel
        cmd.vx = 0.08;
        lb = true;
        let (mode, switched) = resolve_active_input(mode, false, &mut cmd, &mut lb, &mut rb);
        assert_eq!(mode, ActiveInput::Keyboard);
        assert!(switched);
        assert_eq!(cmd, CmdVel::default());
        assert!(!lb && !rb);
    }

    #[test]
    fn xbox_360_wireless_receiver_matcher_filters_other_devices() {
        assert!(is_xbox_360_wireless_receiver(
            "Xbox 360 Wireless Receiver",
            Some(0x045e),
            Some(0x02a1),
        ));
        assert!(is_xbox_360_wireless_receiver(
            "xbox 360 wireless receiver",
            None,
            None,
        ));
        assert!(is_xbox_360_wireless_receiver(
            "Custom Label",
            Some(0x045e),
            Some(0x02a1),
        ));
        assert!(!is_xbox_360_wireless_receiver(
            "ASUSTek Computer Inc. N-KEY Device",
            Some(0x0b05),
            Some(0x19b6),
        ));
        assert!(!is_xbox_360_wireless_receiver(
            "Generic USB Gamepad",
            Some(0x0079),
            Some(0x0006),
        ));
        // Partial vendor-only or product-only match must be rejected
        assert!(!is_xbox_360_wireless_receiver(
            "Other Microsoft Device",
            Some(0x045e),
            Some(0x0001),
        ));
        assert!(!is_xbox_360_wireless_receiver(
            "Other Vendor Device",
            Some(0x0001),
            Some(0x02a1),
        ));
    }

    #[test]
    fn deadzone_exact_boundaries_and_crlf_split_chunks() {
        // Exact deadzone threshold (0.10): strict `<` means 0.10 passes through, 0.099 -> 0.0
        assert_eq!(apply_deadzone(0.099), 0.0);
        assert_eq!(apply_deadzone(-0.099), 0.0);
        assert!((apply_deadzone(0.10) - 0.10).abs() < 1e-6);
        assert!((apply_deadzone(-0.10) + 0.10).abs() < 1e-6);
        assert_eq!(apply_deadzone(f32::NEG_INFINITY), 0.0);

        // CrLfWriter with empty slice and split `\r` / `\n` across write calls
        let mut out = Vec::new();
        {
            let mut w = CrLfWriter::new(&mut out);
            w.write_all(b"").unwrap();
            w.write_all(b"a\r").unwrap();
            w.write_all(b"\nb\n").unwrap();
            w.flush().unwrap();
        }
        assert_eq!(out, b"a\r\nb\r\n");

        // resolve_active_input stays in Xbox when controller remains present
        let mut cmd = CmdVel {
            vx: 0.1,
            vy: 0.0,
            wz: 0.2,
            seq: 5,
        };
        let mut lb = true;
        let mut rb = false;
        let (mode, switched) =
            resolve_active_input(ActiveInput::Xbox, true, &mut cmd, &mut lb, &mut rb);
        assert_eq!(mode, ActiveInput::Xbox);
        assert!(!switched);
        assert_eq!(cmd.vx, 0.1);
        assert!(lb && !rb);
    }
}
