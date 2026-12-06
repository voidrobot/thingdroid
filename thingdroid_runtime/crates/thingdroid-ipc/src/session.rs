//! Deterministic local Zenoh session helpers (no external broker daemon required).

use std::time::Duration;

use thiserror::Error;
use zenoh::{Config, Session};

pub const DEFAULT_ZENOH_ENDPOINT: &str = "tcp/127.0.0.1:7447";

#[derive(Debug, Error)]
pub enum IpcError {
    #[error("zenoh configuration error: {0}")]
    Config(String),
    #[error("zenoh open error: {0}")]
    Open(String),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

/// Open the hub session (`robotd` listens as an embedded router so no standalone broker is needed).
pub async fn open_hub_session(endpoint: &str) -> Result<Session, IpcError> {
    let mut cfg = Config::default();
    let endpoints_json = serde_json::to_string(&[endpoint])?;
    cfg.insert_json5("mode", r#""router""#)
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("scouting/multicast/enabled", "false")
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("scouting/gossip/enabled", "false")
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("listen/endpoints", &endpoints_json)
        .map_err(|e| IpcError::Config(e.to_string()))?;
    zenoh::open(cfg)
        .await
        .map_err(|e| IpcError::Open(e.to_string()))
}

/// Open a client session connecting to the hub endpoint (`falld`, `teleop`, `sim`).
pub async fn open_client_session(endpoint: &str) -> Result<Session, IpcError> {
    let mut cfg = Config::default();
    let endpoints_json = serde_json::to_string(&[endpoint])?;
    cfg.insert_json5("mode", r#""client""#)
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("scouting/multicast/enabled", "false")
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("connect/endpoints", &endpoints_json)
        .map_err(|e| IpcError::Config(e.to_string()))?;
    zenoh::open(cfg)
        .await
        .map_err(|e| IpcError::Open(e.to_string()))
}

/// Repeatedly attempt `open_client_session` until the hub becomes reachable.
pub async fn open_client_session_with_retry(endpoint: &str, retry_interval: Duration) -> Session {
    loop {
        match open_client_session(endpoint).await {
            Ok(session) => return session,
            Err(e) => {
                tracing::warn!(endpoint = %endpoint, error = %e, "waiting for zenoh hub...");
                tokio::time::sleep(retry_interval).await;
            }
        }
    }
}
