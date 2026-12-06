//! `thingdroid-falld`: Independent fall and landing detection node.
//!
//! Subscribes to `td/sensors` (50 Hz) and `td/state` (active `GaitMode`),
//! computes stance-relative tilt and landing debounce, and publishes `td/safety/fall` (50 Hz).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use clap::Parser;
use thingdroid_core::stance::gravity_cos_sim;
use thingdroid_ipc::session::DEFAULT_ZENOH_ENDPOINT;
use thingdroid_ipc::{
    FallStatus, GaitMode, KEY_SAFETY_FALL, KEY_SENSORS, KEY_STATE, RobotTelemetry, SensorTelemetry,
    open_client_session,
};
use tokio::sync::watch;
use tracing::{info, warn};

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

#[derive(Debug, Clone)]
pub struct FallDetector {
    tilt_cos_threshold: f64,
    fall_debounce_s: f64,
    land_gyro_threshold: f64,
    land_debounce_s: f64,
    tilted_for_s: f64,
    still_for_s: f64,
}

impl FallDetector {
    pub fn new(
        tilt_cos_threshold: f64,
        fall_debounce_s: f64,
        land_gyro_threshold: f64,
        land_debounce_s: f64,
    ) -> Self {
        Self {
            tilt_cos_threshold,
            fall_debounce_s,
            land_gyro_threshold,
            land_debounce_s,
            tilted_for_s: 0.0,
            still_for_s: 0.0,
        }
    }

    pub fn update(
        &mut self,
        dt_s: f64,
        gait: GaitMode,
        projected_gravity: [f64; 3],
        gyro: [f64; 3],
        seq: u64,
    ) -> FallStatus {
        let cos_g = gravity_cos_sim(projected_gravity, gait);
        let gyro_norm = (gyro[0] * gyro[0] + gyro[1] * gyro[1] + gyro[2] * gyro[2]).sqrt();

        if cos_g < self.tilt_cos_threshold {
            self.tilted_for_s += dt_s;
        } else {
            self.tilted_for_s = 0.0;
        }

        if gyro_norm.is_finite() && gyro_norm < self.land_gyro_threshold {
            self.still_for_s += dt_s;
        } else {
            self.still_for_s = 0.0;
        }

        FallStatus {
            fallen: self.tilted_for_s >= self.fall_debounce_s,
            landed: self.still_for_s >= self.land_debounce_s,
            cos_g,
            gyro_norm,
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

    // Retry connection until `robotd` hub is up.
    let session = loop {
        match open_client_session(&args.zenoh_endpoint).await {
            Ok(s) => break s,
            Err(e) => {
                warn!("waiting for zenoh hub ({e})...");
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
        }
    };

    let (gait_tx, gait_rx) = watch::channel(GaitMode::Spider);
    let shutdown = Arc::new(AtomicBool::new(false));

    // Track active gait mode from `td/state`.
    {
        let sub = session.declare_subscriber(KEY_STATE).await?;
        let stop = shutdown.clone();
        tokio::spawn(async move {
            while !stop.load(Ordering::Relaxed) {
                match sub.recv_async().await {
                    Ok(sample) => {
                        if let Ok(tel) =
                            serde_json::from_slice::<RobotTelemetry>(&sample.payload().to_bytes())
                        {
                            let _ = gait_tx.send(tel.gait);
                        }
                    }
                    Err(_) => break,
                }
            }
        });
    }

    let sensor_sub = session.declare_subscriber(KEY_SENSORS).await?;
    let fall_pub = session.declare_publisher(KEY_SAFETY_FALL).await?;
    let mut detector = FallDetector::new(
        args.tilt_cos_threshold,
        args.fall_debounce_ms as f64 / 1000.0,
        args.land_gyro_threshold,
        args.land_debounce_ms as f64 / 1000.0,
    );

    let dt_s = 0.02;
    let mut last_fallen = false;

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!("Ctrl-C received; shutting down thingdroid-falld");
                shutdown.store(true, Ordering::Relaxed);
                break;
            }
            res = sensor_sub.recv_async() => {
                let Ok(sample) = res else { break };
                let Ok(sensors) = serde_json::from_slice::<SensorTelemetry>(&sample.payload().to_bytes()) else {
                    continue;
                };
                let gait = *gait_rx.borrow();
                let status = detector.update(dt_s, gait, sensors.projected_gravity, sensors.gyro, sensors.seq);
                if status.fallen != last_fallen {
                    info!(fallen = status.fallen, landed = status.landed, cos_g = status.cos_g, "fall status changed");
                    last_fallen = status.fallen;
                }
                if let Ok(bytes) = serde_json::to_vec(&status) {
                    let _ = fall_pub.put(bytes).await;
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

    #[test]
    fn fall_and_landing_debounce_work_deterministically() {
        let mut det = FallDetector::new(0.55, 0.15, 0.40, 0.40);

        // Upright & still -> not fallen, becomes landed after 0.40s (20 ticks)
        let mut st = det.update(0.02, GaitMode::Spider, SPIDER_GRAV, [0.0; 3], 0);
        for seq in 1..=25 {
            st = det.update(0.02, GaitMode::Spider, SPIDER_GRAV, [0.0; 3], seq);
        }
        assert!(!st.fallen);
        assert!(st.landed);

        // Sideways tilt + tumbling gyro -> fallen after 0.15s (8 ticks), not landed
        for seq in 26..=35 {
            st = det.update(
                0.02,
                GaitMode::Spider,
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
                GaitMode::Spider,
                [1.0, 0.0, 0.0],
                [0.05, 0.0, 0.0],
                seq,
            );
        }
        assert!(st.fallen);
        assert!(st.landed);
    }
}
