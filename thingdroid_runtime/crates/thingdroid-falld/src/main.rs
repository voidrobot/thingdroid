//! `thingdroid-falld`: Independent fall and landing detection node.
//!
//! Subscribes to `td/sensors` (50 Hz, carrying active `LocomotionMode`),
//! computes stance-relative tilt and landing debounce, and publishes `td/safety/fall` (50 Hz).

use std::time::{Duration, Instant};

use clap::Parser;
use thingdroid_core::LocomotionMode;
use thingdroid_core::stance::gravity_cos_sim;
use thingdroid_ipc::{
    DEFAULT_ZENOH_ENDPOINT, FallStatus, KEY_SAFETY_FALL, KEY_SENSORS, SensorTelemetry,
    open_client_session_with_retry,
};
use tracing::{info, warn};

const MIN_DT_S: f64 = 0.001;
const MAX_DT_S: f64 = 0.100;
const NOMINAL_DT_S: f64 = 0.020;

#[derive(Debug, Parser)]
#[command(
    name = "thingdroid-falld",
    about = "Independent fall and landing detector node"
)]
struct Args {
    #[arg(long, default_value = DEFAULT_ZENOH_ENDPOINT)]
    zenoh_endpoint: String,
    #[arg(long, default_value_t = 0.55)]
    tilt_cos_threshold: f64,
    #[arg(long, default_value_t = 150)]
    fall_debounce_ms: u64,
    #[arg(long, default_value_t = 0.40)]
    land_gyro_threshold: f64,
    #[arg(long, default_value_t = 400)]
    land_debounce_ms: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct FallDetectorConfig {
    pub tilt_cos_threshold: f64,
    pub fall_debounce_s: f64,
    pub land_gyro_threshold: f64,
    pub land_debounce_s: f64,
}

#[derive(Debug, Clone)]
pub struct FallDetector {
    cfg: FallDetectorConfig,
    tilted_for_s: f64,
    still_for_s: f64,
}

impl FallDetector {
    pub fn new(cfg: FallDetectorConfig) -> Self {
        Self {
            cfg,
            tilted_for_s: 0.0,
            still_for_s: 0.0,
        }
    }

    pub fn update(
        &mut self,
        dt_s: f64,
        mode: LocomotionMode,
        projected_gravity: [f64; 3],
        gyro: [f64; 3],
        seq: u64,
    ) -> FallStatus {
        let dt = if dt_s.is_finite() {
            dt_s.clamp(MIN_DT_S, MAX_DT_S)
        } else {
            NOMINAL_DT_S
        };
        let cos_g = gravity_cos_sim(projected_gravity, mode);
        let gyro_norm = (gyro[0] * gyro[0] + gyro[1] * gyro[1] + gyro[2] * gyro[2]).sqrt();

        if !cos_g.is_finite() || cos_g < self.cfg.tilt_cos_threshold {
            self.tilted_for_s += dt;
        } else {
            self.tilted_for_s = 0.0;
        }

        if gyro_norm.is_finite() && gyro_norm < self.cfg.land_gyro_threshold {
            self.still_for_s += dt;
        } else {
            self.still_for_s = 0.0;
        }

        FallStatus {
            fallen: self.tilted_for_s >= self.cfg.fall_debounce_s,
            landed: self.still_for_s >= self.cfg.land_debounce_s,
            cos_g,
            gyro_norm: if gyro_norm.is_finite() {
                gyro_norm
            } else {
                f64::INFINITY
            },
            seq,
        }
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
    info!(endpoint = %args.zenoh_endpoint, "starting thingdroid-falld");

    let session =
        open_client_session_with_retry(&args.zenoh_endpoint, Duration::from_millis(300)).await;
    let sensor_sub = session.declare_subscriber(KEY_SENSORS).await?;
    let fall_pub = session.declare_publisher(KEY_SAFETY_FALL).await?;
    let mut detector = FallDetector::new(FallDetectorConfig {
        tilt_cos_threshold: args.tilt_cos_threshold,
        fall_debounce_s: args.fall_debounce_ms as f64 / 1000.0,
        land_gyro_threshold: args.land_gyro_threshold,
        land_debounce_s: args.land_debounce_ms as f64 / 1000.0,
    });

    let mut last_tick: Option<Instant> = None;
    let mut last_fallen = false;

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!("Ctrl-C received; shutting down thingdroid-falld");
                break;
            }
            res = sensor_sub.recv_async() => {
                let Ok(sample) = res else { break };
                let sensors = match serde_json::from_slice::<SensorTelemetry>(&sample.payload().to_bytes()) {
                    Ok(s) => s,
                    Err(e) => {
                        warn!("failed to deserialize SensorTelemetry: {e}");
                        continue;
                    }
                };
                let now = Instant::now();
                let dt_s = last_tick
                    .map(|prev| now.duration_since(prev).as_secs_f64())
                    .unwrap_or(NOMINAL_DT_S);
                last_tick = Some(now);

                let status = detector.update(
                    dt_s,
                    sensors.locomotion_mode,
                    sensors.projected_gravity_body,
                    sensors.imu_ang_vel_rad_s,
                    sensors.seq,
                );
                if status.fallen != last_fallen {
                    info!(
                        fallen = status.fallen,
                        landed = status.landed,
                        cos_g = status.cos_g,
                        locomotion_mode = %sensors.locomotion_mode.as_str(),
                        "fall status changed"
                    );
                    last_fallen = status.fallen;
                }
                match serde_json::to_vec(&status) {
                    Ok(bytes) => {
                        if let Err(e) = fall_pub.put(bytes).await {
                            warn!("failed to publish FallStatus: {e}");
                        }
                    }
                    Err(e) => warn!("failed to serialize FallStatus: {e}"),
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use thingdroid_core::stance::SPIDER_GRAV;

    fn default_cfg() -> FallDetectorConfig {
        FallDetectorConfig {
            tilt_cos_threshold: 0.55,
            fall_debounce_s: 0.15,
            land_gyro_threshold: 0.40,
            land_debounce_s: 0.40,
        }
    }

    #[test]
    fn fall_and_landing_debounce_work_deterministically() {
        let mut det = FallDetector::new(default_cfg());

        // Upright & still -> not fallen, becomes landed after 0.40s (20 ticks)
        let mut st = det.update(0.02, LocomotionMode::Spider, SPIDER_GRAV, [0.0; 3], 0);
        for seq in 1..=25 {
            st = det.update(0.02, LocomotionMode::Spider, SPIDER_GRAV, [0.0; 3], seq);
        }
        assert!(!st.fallen);
        assert!(st.landed);

        // Sideways tilt + tumbling gyro -> fallen after 0.15s (8 ticks), not landed
        for seq in 26..=35 {
            st = det.update(
                0.02,
                LocomotionMode::Spider,
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                seq,
            );
        }
        assert!(st.fallen);
        assert!(!st.landed);

        // Remains tilted but stops moving -> landed after 0.40s
        for seq in 36..=60 {
            st = det.update(
                0.02,
                LocomotionMode::Spider,
                [1.0, 0.0, 0.0],
                [0.05, 0.0, 0.0],
                seq,
            );
        }
        assert!(st.fallen);
        assert!(st.landed);
    }

    #[test]
    fn transient_tilt_spike_resets_debounce_and_nan_is_fail_safe() {
        let mut det = FallDetector::new(default_cfg());

        // 4 ticks tilted (0.08s < 0.15s) then upright -> must reset and never trigger fallen
        for seq in 0..4 {
            let st = det.update(0.02, LocomotionMode::Spider, [1.0, 0.0, 0.0], [0.0; 3], seq);
            assert!(!st.fallen);
        }
        let st = det.update(0.02, LocomotionMode::Spider, SPIDER_GRAV, [0.0; 3], 4);
        assert!(!st.fallen);

        // NaN gyro/gravity must never claim landed and must accumulate tilt fail-safely
        let mut st_nan = st;
        for seq in 5..=15 {
            st_nan = det.update(
                0.02,
                LocomotionMode::Spider,
                [f64::NAN, 0.0, 0.0],
                [f64::NAN, 0.0, 0.0],
                seq,
            );
        }
        assert!(st_nan.fallen);
        assert!(!st_nan.landed);
    }

    #[test]
    fn variable_dt_accumulates_real_elapsed_time() {
        let mut det = FallDetector::new(default_cfg());
        // Two 0.08s ticks = 0.16s >= 0.15s -> fallen
        let st1 = det.update(
            0.08,
            LocomotionMode::Spider,
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            1,
        );
        assert!(!st1.fallen);
        let st2 = det.update(
            0.08,
            LocomotionMode::Spider,
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            2,
        );
        assert!(st2.fallen);
    }

    #[test]
    fn thing_stance_upright_and_tilted_detection() {
        use thingdroid_core::stance::THING_GRAV;
        let mut det = FallDetector::new(default_cfg());
        for seq in 0..25 {
            let st = det.update(0.02, LocomotionMode::Thing, THING_GRAV, [0.0; 3], seq);
            assert!(!st.fallen);
            assert!((st.cos_g - 1.0).abs() < 1e-5);
        }
        let mut st = det.update(
            0.02,
            LocomotionMode::Thing,
            [1.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            25,
        );
        for seq in 26..=35 {
            st = det.update(
                0.02,
                LocomotionMode::Thing,
                [1.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                seq,
            );
        }
        assert!(st.fallen);
    }
}
