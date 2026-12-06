//! MuJoCo simulator HAL backend speaking Zenoh RPC (`td/hal/hello`, `td/hal/step`).

use std::time::Duration;

use thingdroid_ipc::{
    HAL_PROTOCOL_VERSION, HalHelloReq, HalHelloResp, HalStepReq, HalStepResp, KEY_HAL_HELLO,
    KEY_HAL_STEP, NUM_JOINTS,
};
use tokio::runtime::Handle;
use zenoh::Session;
use zenoh::query::ConsolidationMode;

use crate::hal::{ActuatorCmd, HalError, RobotHal, SensorFrame};

const RPC_TIMEOUT: Duration = Duration::from_secs(2);

pub struct SimHal {
    session: Session,
    rt: Handle,
    last_positions: [f64; NUM_JOINTS],
    last_kp: u16,
    last_max_current_a: f64,
}

impl SimHal {
    pub fn new(session: Session, rt: Handle) -> Self {
        Self {
            session,
            rt,
            last_positions: [0.0; NUM_JOINTS],
            last_kp: 600,
            last_max_current_a: 0.80,
        }
    }

    fn query_json<Req: serde::Serialize, Resp: serde::de::DeserializeOwned>(
        &self,
        key: &str,
        req: &Req,
    ) -> Result<Resp, HalError> {
        let payload = serde_json::to_vec(req).map_err(|e| HalError::Comm(e.to_string()))?;
        let key_owned = key.to_string();
        let session = self.session.clone();
        self.rt.block_on(async move {
            let replies = session
                .get(&key_owned)
                .payload(payload)
                .consolidation(ConsolidationMode::None)
                .timeout(RPC_TIMEOUT)
                .await
                .map_err(|e| HalError::Comm(format!("zenoh get {key_owned}: {e}")))?;

            let reply = replies
                .recv_async()
                .await
                .map_err(|e| HalError::Comm(format!("no reply on {key_owned}: {e}")))?;

            let sample = reply
                .result()
                .map_err(|e| HalError::Comm(format!("reply error on {key_owned}: {e:?}")))?;

            let bytes = sample.payload().to_bytes();
            serde_json::from_slice::<Resp>(&bytes)
                .map_err(|e| HalError::Comm(format!("decode error on {key_owned}: {e}")))
        })
    }
}

impl RobotHal for SimHal {
    fn hello(&mut self) -> Result<(), HalError> {
        let req = HalHelloReq {
            protocol: HAL_PROTOCOL_VERSION,
            joints: NUM_JOINTS,
        };
        let resp: HalHelloResp = self.query_json(KEY_HAL_HELLO, &req)?;
        if resp.protocol != HAL_PROTOCOL_VERSION || resp.joints != NUM_JOINTS {
            return Err(HalError::ProtocolMismatch {
                expected: format!("proto={HAL_PROTOCOL_VERSION}, joints={NUM_JOINTS}"),
                got: format!("proto={}, joints={}", resp.protocol, resp.joints),
            });
        }
        Ok(())
    }

    fn step(&mut self, cmd: &ActuatorCmd) -> Result<SensorFrame, HalError> {
        self.last_kp = cmd.kp;
        self.last_max_current_a = cmd.max_current_a;
        let req = HalStepReq {
            targets: cmd.targets,
            kp: cmd.kp,
            max_current_a: cmd.max_current_a,
            torque_enabled: cmd.torque_enabled,
        };
        let resp: HalStepResp = self.query_json(KEY_HAL_STEP, &req)?;
        self.last_positions = resp.positions;
        if resp.fault_flags != 0 {
            return Err(HalError::HardwareFault(resp.fault_flags));
        }
        Ok(SensorFrame {
            positions: resp.positions,
            velocities: resp.velocities,
            gyro: resp.gyro,
            projected_gravity: resp.projected_gravity,
            fault_flags: resp.fault_flags,
        })
    }

    fn set_torque(&mut self, enabled: bool) -> Result<(), HalError> {
        let cmd = ActuatorCmd {
            targets: self.last_positions,
            kp: self.last_kp,
            max_current_a: self.last_max_current_a,
            torque_enabled: enabled,
        };
        let _ = self.step(&cmd)?;
        Ok(())
    }

    fn clear_fault(&mut self) -> Result<(), HalError> {
        Ok(())
    }
}
