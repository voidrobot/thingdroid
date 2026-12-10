//! Runtime configuration loader (`config/default.toml`).

use std::path::{Path, PathBuf};

use serde::Deserialize;
use thingdroid_core::LocomotionMode;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("failed to parse TOML config {path}: {source}")]
    Parse {
        path: PathBuf,
        source: toml::de::Error,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub struct PolicyPaths {
    pub locomotion_hermit_crab: PathBuf,
    pub locomotion_spider: PathBuf,
    pub locomotion_crab: PathBuf,
    pub locomotion_thing: PathBuf,
    pub recovery_hermit_crab: PathBuf,
    pub recovery_spider: PathBuf,
    pub recovery_crab: PathBuf,
    pub recovery_thing: PathBuf,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RuntimeConfig {
    #[serde(default)]
    pub zenoh_socket: Option<String>,
    pub default_locomotion_mode: LocomotionMode,
    pub auto_recover: bool,
    pub control_hz: u32,
    pub kp: u16,
    pub max_current_a: f64,
    pub cmd_vel_timeout_s: f64,
    pub fall_status_timeout_s: f64,
    pub checkpoints_dir: PathBuf,
    #[serde(default)]
    pub ort_dylib_path: Option<PathBuf>,
    pub policies: PolicyPaths,
}

impl RuntimeConfig {
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let raw = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut cfg: Self = toml::from_str(&raw).map_err(|source| ConfigError::Parse {
            path: path.to_path_buf(),
            source,
        })?;
        // Resolve relative `checkpoints_dir` against the runtime root (parent of `config/`).
        if cfg.checkpoints_dir.is_relative() {
            let base = path
                .parent()
                .and_then(|p| p.parent())
                .unwrap_or_else(|| Path::new("."));
            cfg.checkpoints_dir = base.join(&cfg.checkpoints_dir);
        }
        Ok(cfg)
    }

    pub fn locomotion_onnx(&self, mode: LocomotionMode) -> PathBuf {
        let rel = match mode {
            LocomotionMode::HermitCrab => &self.policies.locomotion_hermit_crab,
            LocomotionMode::Spider => &self.policies.locomotion_spider,
            LocomotionMode::Crab => &self.policies.locomotion_crab,
            LocomotionMode::Thing => &self.policies.locomotion_thing,
        };
        self.checkpoints_dir.join(rel)
    }

    pub fn recovery_onnx(&self, mode: LocomotionMode) -> PathBuf {
        let rel = match mode {
            LocomotionMode::HermitCrab => &self.policies.recovery_hermit_crab,
            LocomotionMode::Spider => &self.policies.recovery_spider,
            LocomotionMode::Crab => &self.policies.recovery_crab,
            LocomotionMode::Thing => &self.policies.recovery_thing,
        };
        self.checkpoints_dir.join(rel)
    }
}
