//! `thingdroid-ipcd`: Standalone local Zenoh IPC router daemon (UDS + Shared Memory).

use std::path::PathBuf;

use clap::Parser;
use thingdroid_ipc::backbone::{ENV_ZENOH_SOCKET, default_socket_path};
use tracing::{error, info, warn};
use zenoh::config::Config;

#[derive(Parser, Debug)]
#[command(
    name = "thingdroid-ipcd",
    about = "ThingDroid Zenoh IPC Router Daemon (UDS + Shared Memory)"
)]
struct Args {
    /// Unix Domain Socket path to listen on.
    #[arg(short, long, env = ENV_ZENOH_SOCKET)]
    socket: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let args = Args::parse();
    let socket_path = args.socket.unwrap_or_else(default_socket_path);

    if let Some(parent) = socket_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty() && !p.exists())
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        warn!(path = %parent.display(), "failed to create socket parent directory: {e}");
    }

    if socket_path.exists() {
        info!(path = %socket_path.display(), "removing stale socket file");
        let _ = std::fs::remove_file(&socket_path);
    }
    let lock_path = socket_path.parent().map(|p| {
        p.join(format!(
            "{}.lock",
            socket_path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
        ))
    });
    if let Some(ref lp) = lock_path
        && lp.exists()
    {
        info!(path = %lp.display(), "removing stale socket lock file");
        let _ = std::fs::remove_file(lp);
    }

    let mut config = Config::default();
    if let Err(e) = config.insert_json5("scouting/multicast/enabled", "false") {
        error!("failed to disable multicast scouting: {e}");
    }
    if let Err(e) = config.insert_json5("scouting/gossip/enabled", "false") {
        error!("failed to disable gossip scouting: {e}");
    }
    config.insert_json5("mode", r#""router""#)?;

    let listen_endpoint = format!("unixsock-stream/{}", socket_path.display());
    let endpoints_json = serde_json::to_string(&[&listen_endpoint])?;
    config.insert_json5("listen/endpoints", &endpoints_json)?;

    if let Err(e) = config.insert_json5("transport/shared_memory/enabled", "true") {
        warn!("failed to enable shared memory transport: {e}");
    }

    let session = zenoh::open(config).await?;
    info!(
        endpoint = %listen_endpoint,
        "thingdroid-ipcd active (UDS + Shared Memory)"
    );

    wait_for_shutdown().await;

    info!("thingdroid-ipcd shutting down...");
    drop(session);

    if socket_path.exists() {
        let _ = std::fs::remove_file(&socket_path);
    }
    if let Some(ref lp) = lock_path
        && lp.exists()
    {
        let _ = std::fs::remove_file(lp);
    }
    info!("thingdroid-ipcd clean exit");
    Ok(())
}

async fn wait_for_shutdown() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigint = signal(SignalKind::interrupt()).expect("failed to install SIGINT handler");
        let mut sigterm =
            signal(SignalKind::terminate()).expect("failed to install SIGTERM handler");
        tokio::select! {
            _ = sigint.recv() => info!("received SIGINT"),
            _ = sigterm.recv() => info!("received SIGTERM"),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
