//! Deterministic local Zenoh session helpers (no external broker daemon required).

use thiserror::Error;
use zenoh::Config;
use zenoh::Session;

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
    cfg.insert_json5("mode", r#""router""#)
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("scouting/multicast/enabled", "false")
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("scouting/gossip/enabled", "false")
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("listen/endpoints", &format!(r#"["{endpoint}"]"#))
        .map_err(|e| IpcError::Config(e.to_string()))?;
    zenoh::open(cfg)
        .await
        .map_err(|e| IpcError::Open(e.to_string()))
}

/// Open a client session connecting to the hub endpoint (`falld`, `teleop`, `sim`).
pub async fn open_client_session(endpoint: &str) -> Result<Session, IpcError> {
    let mut cfg = Config::default();
    cfg.insert_json5("mode", r#""client""#)
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("scouting/multicast/enabled", "false")
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("connect/endpoints", &format!(r#"["{endpoint}"]"#))
        .map_err(|e| IpcError::Config(e.to_string()))?;
    zenoh::open(cfg)
        .await
        .map_err(|e| IpcError::Open(e.to_string()))
}
