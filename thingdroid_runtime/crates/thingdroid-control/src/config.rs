//! Runtime configuration loader (`config/default.toml`).

use std::path::{Path, PathBuf};

use serde::Deserialize;
use thingdroid_core::LocomotionMode;
use thiserror::Error;

use crate::hal::RealHandConfig;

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

fn default_kd() -> u16 {
    950
}

#[derive(Debug, Clone, Deserialize)]
pub struct RuntimeConfig {
    #[serde(default)]
    pub zenoh_socket: Option<String>,
    pub default_locomotion_mode: LocomotionMode,
    pub auto_recover: bool,
    pub control_hz: u32,
    pub kp: u16,
    #[serde(default)]
    pub walking_kp: Option<u16>,
    #[serde(default = "default_kd")]
    pub kd: u16,
    pub max_current_a: f64,
    #[serde(default)]
    pub walking_max_current_a: Option<f64>,
    pub cmd_vel_timeout_s: f64,
    pub fall_status_timeout_s: f64,
    pub checkpoints_dir: PathBuf,
    #[serde(default)]
    pub ort_dylib_path: Option<PathBuf>,
    pub policies: PolicyPaths,
    #[serde(default)]
    pub real_hand: RealHandConfig,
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_runtime_config_load_and_path_resolution() {
        let test_cfg = r#"
            default_locomotion_mode = "hermit_crab"
            auto_recover = true
            control_hz = 50
            kp = 600
            max_current_a = 0.8
            cmd_vel_timeout_s = 0.5
            fall_status_timeout_s = 0.5
            checkpoints_dir = "checkpoints"

            [policies]
            locomotion_hermit_crab = "hc_loco.onnx"
            locomotion_spider = "spider_loco.onnx"
            locomotion_crab = "crab_loco.onnx"
            locomotion_thing = "thing_loco.onnx"
            recovery_hermit_crab = "hc_rec.onnx"
            recovery_spider = "spider_rec.onnx"
            recovery_crab = "crab_rec.onnx"
            recovery_thing = "thing_rec.onnx"
        "#;

        // Test TOML deserialization
        let cfg: RuntimeConfig = toml::from_str(test_cfg).unwrap();
        assert_eq!(cfg.default_locomotion_mode, LocomotionMode::HermitCrab);
        assert!(cfg.auto_recover);
        assert_eq!(cfg.control_hz, 50);
        assert_eq!(cfg.kp, 600);
        assert!((cfg.max_current_a - 0.8).abs() < 1e-9);

        // Test locomotion_onnx paths for all 4 modes
        assert_eq!(
            cfg.locomotion_onnx(LocomotionMode::HermitCrab),
            PathBuf::from("checkpoints/hc_loco.onnx")
        );
        assert_eq!(
            cfg.locomotion_onnx(LocomotionMode::Spider),
            PathBuf::from("checkpoints/spider_loco.onnx")
        );
        assert_eq!(
            cfg.locomotion_onnx(LocomotionMode::Crab),
            PathBuf::from("checkpoints/crab_loco.onnx")
        );
        assert_eq!(
            cfg.locomotion_onnx(LocomotionMode::Thing),
            PathBuf::from("checkpoints/thing_loco.onnx")
        );

        // Test recovery_onnx paths for all 4 modes
        assert_eq!(
            cfg.recovery_onnx(LocomotionMode::HermitCrab),
            PathBuf::from("checkpoints/hc_rec.onnx")
        );
        assert_eq!(
            cfg.recovery_onnx(LocomotionMode::Spider),
            PathBuf::from("checkpoints/spider_rec.onnx")
        );
        assert_eq!(
            cfg.recovery_onnx(LocomotionMode::Crab),
            PathBuf::from("checkpoints/crab_rec.onnx")
        );
        assert_eq!(
            cfg.recovery_onnx(LocomotionMode::Thing),
            PathBuf::from("checkpoints/thing_rec.onnx")
        );
    }

    #[test]
    fn test_policy_paths_structure() {
        let test_cfg = r#"
            default_locomotion_mode = "spider"
            auto_recover = false
            control_hz = 100
            kp = 500
            max_current_a = 1.2
            cmd_vel_timeout_s = 0.3
            fall_status_timeout_s = 0.4
            checkpoints_dir = "/abs/path"

            [policies]
            locomotion_hermit_crab = "a.onnx"
            locomotion_spider = "b.onnx"
            locomotion_crab = "c.onnx"
            locomotion_thing = "d.onnx"
            recovery_hermit_crab = "e.onnx"
            recovery_spider = "f.onnx"
            recovery_crab = "g.onnx"
            recovery_thing = "h.onnx"
        "#;

        let cfg: RuntimeConfig = toml::from_str(test_cfg).unwrap();
        assert_eq!(cfg.policies.locomotion_hermit_crab, PathBuf::from("a.onnx"));
        assert_eq!(cfg.policies.locomotion_spider, PathBuf::from("b.onnx"));
        assert_eq!(cfg.policies.locomotion_crab, PathBuf::from("c.onnx"));
        assert_eq!(cfg.policies.locomotion_thing, PathBuf::from("d.onnx"));
        assert_eq!(cfg.policies.recovery_hermit_crab, PathBuf::from("e.onnx"));
        assert_eq!(cfg.policies.recovery_spider, PathBuf::from("f.onnx"));
        assert_eq!(cfg.policies.recovery_crab, PathBuf::from("g.onnx"));
        assert_eq!(cfg.policies.recovery_thing, PathBuf::from("h.onnx"));
    }
}
