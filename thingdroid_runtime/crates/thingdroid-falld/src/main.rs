//! `thingdroid-falld`: Independent fall and landing detection node.
//!
//! Subscribes to `td/sensors` (50 Hz, carrying active `LocomotionMode`),
//! computes stance-relative tilt and landing debounce, and publishes `td/safety/fall` (50 Hz).

use std::time::{Duration, Instant};

use clap::Parser;
use thingdroid_core::LocomotionMode;
use thingdroid_core::stance::gravity_cos_sim;
use thingdroid_ipc::{
    ENV_ZENOH_SOCKET, FallStatus, FallStatusPublisher, SensorTelemetrySubscriber,
    default_socket_path, open_session_with_retry,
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
    #[arg(short, long, env = ENV_ZENOH_SOCKET)]
    socket: Option<String>,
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
    let socket = args
        .socket
        .unwrap_or_else(|| default_socket_path().to_string_lossy().into_owned());
    info!(socket = %socket, "starting thingdroid-falld");

    let session = open_session_with_retry(&socket, Duration::from_millis(300)).await;
    let sensor_sub = SensorTelemetrySubscriber::new(&session).await?;
    let fall_pub = FallStatusPublisher::new(&session).await?;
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
            res = sensor_sub.recv() => {
                let sensors = match res {
                    Ok(s) => s,
                    Err(e) => {
                        warn!("failed to receive SensorTelemetry: {e}");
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
                if let Err(e) = fall_pub.publish(&status).await {
                    warn!("failed to publish FallStatus: {e}");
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

    #[test]
    fn gyro_norm_arithmetic_mutations_change_landing() {
        let cfg = default_cfg();
        let threshold = cfg.land_gyro_threshold;
        let eps = 1e-3;
        let below = threshold - eps;
        let above = threshold + eps;

        // Axis-isolated and multi-axis vectors kill all `* -> +`, `+ -> -`, `+ -> *` mutants
        // in `gyro_norm = (g[0]*g[0] + g[1]*g[1] + g[2]*g[2]).sqrt()`.
        let cases = [
            ([below, 0.0, 0.0], true),
            ([-below, 0.0, 0.0], true),
            ([0.0, below, 0.0], true),
            ([0.0, -below, 0.0], true),
            ([0.0, 0.0, below], true),
            ([0.0, 0.0, -below], true),
            ([above, 0.0, 0.0], false),
            ([-above, 0.0, 0.0], false),
            ([0.0, above, 0.0], false),
            ([0.0, -above, 0.0], false),
            ([0.0, 0.0, above], false),
            ([0.0, 0.0, -above], false),
            // sqrt(0.8^2 + 0.8^2) = 1.131 > 1.0 (not landed), while 0.8^2 - 0.8^2 = 0 (landed if + -> -)
            ([0.8 * threshold, 0.8 * threshold, 0.0], false),
            ([0.0, 0.8 * threshold, 0.8 * threshold], false),
            // sqrt(0.6^2 + 0.6^2 + 0.6^2) = 1.039 > 1.0 (not landed), while product < threshold
            ([0.6 * threshold, 0.6 * threshold, 0.6 * threshold], false),
        ];

        for (gyro, expected_landed) in cases {
            let mut det = FallDetector::new(default_cfg());
            let mut st = det.update(0.02, LocomotionMode::Spider, SPIDER_GRAV, gyro, 0);
            for seq in 1..=30 {
                st = det.update(0.02, LocomotionMode::Spider, SPIDER_GRAV, gyro, seq);
            }
            assert_eq!(st.landed, expected_landed, "gyro vector {gyro:?}");
        }
    }

    #[test]
    fn tilt_and_gyro_thresholds_use_strict_less_than() {
        // Construct unit vector `g` with exact cos_sim(g, SPIDER_GRAV) == tilt_cos_threshold.
        let cfg = default_cfg();
        let c = cfg.tilt_cos_threshold;
        let u = SPIDER_GRAV;
        let u_norm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        let u_hat = [u[0] / u_norm, u[1] / u_norm, u[2] / u_norm];
        // Orthogonal unit vector in the xz-plane: [-u_hat[2], 0, u_hat[0]] normalized.
        let o_raw = [-u_hat[2], 0.0, u_hat[0]];
        let o_norm = (o_raw[0] * o_raw[0] + o_raw[2] * o_raw[2]).sqrt();
        let o_hat = [o_raw[0] / o_norm, 0.0, o_raw[2] / o_norm];
        let s = (1.0 - c * c).sqrt();
        let grav_exact = [
            c * u_hat[0] + s * o_hat[0],
            c * u_hat[1] + s * o_hat[1],
            c * u_hat[2] + s * o_hat[2],
        ];

        // Exact cos_g == tilt_cos_threshold (or +1e-12 guard against f64 rounding) must NOT tilt.
        // To test `<` vs `<=` precisely, check that cos_g == tilt_cos_threshold is not tilted.
        let mut det = FallDetector::new(default_cfg());
        det.cfg.tilt_cos_threshold =
            thingdroid_core::stance::gravity_cos_sim(grav_exact, LocomotionMode::Spider);
        let mut st = det.update(0.02, LocomotionMode::Spider, grav_exact, [0.0; 3], 0);
        for seq in 1..=10 {
            st = det.update(0.02, LocomotionMode::Spider, grav_exact, [0.0; 3], seq);
        }
        assert!(
            !st.fallen,
            "exact cos_g == tilt_cos_threshold must not trigger fall"
        );

        // Gyro norm strictly equal to land_gyro_threshold must NOT qualify as still (`<`).
        let mut det = FallDetector::new(default_cfg());
        let gyro_threshold = det.cfg.land_gyro_threshold;
        let mut landed = false;
        for seq in 0..=25 {
            let s = det.update(
                0.02,
                LocomotionMode::Spider,
                SPIDER_GRAV,
                [gyro_threshold, 0.0, 0.0],
                seq,
            );
            landed = s.landed;
        }
        assert!(
            !landed,
            "exact gyro_norm == land_gyro_threshold must not trigger landing"
        );
    }
}
