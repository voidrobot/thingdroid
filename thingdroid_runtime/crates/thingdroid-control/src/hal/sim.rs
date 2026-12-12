//! MuJoCo simulator HAL backend speaking strongly-typed Zenoh RPC (`HalHello`, `HalStep`).

use std::time::Duration;

use thingdroid_core::NUM_JOINTS;
use thingdroid_core::hal::{ActuatorCmd, HalError, RobotHal, SensorFrame};
use thingdroid_ipc::{HAL_PROTOCOL_VERSION, HalHello, HalHelloReq, HalStep, HalStepReq, RpcClient};
use tokio::runtime::Handle;
use zenoh::Session;

const RPC_TIMEOUT: Duration = Duration::from_secs(2);

pub struct SimHal {
    rpc: RpcClient,
    rt: Handle,
    last_positions: [f64; NUM_JOINTS],
    last_kp: u16,
    last_kd: u16,
    last_max_current_a: f64,
    last_sensors: Option<SensorFrame>,
}

impl SimHal {
    pub fn new(session: Session, rt: Handle) -> Self {
        Self {
            rpc: RpcClient::new(session),
            rt,
            last_positions: [0.0; NUM_JOINTS],
            last_kp: 250,
            last_kd: 950,
            last_max_current_a: 0.80,
            last_sensors: None,
        }
    }
}

impl RobotHal for SimHal {
    fn hello(&mut self) -> Result<(), HalError> {
        let req = HalHelloReq {
            protocol: HAL_PROTOCOL_VERSION,
            joints: NUM_JOINTS,
        };
        let rpc = self.rpc.clone();
        let resp = self
            .rt
            .block_on(async move { rpc.call_with_timeout::<HalHello>(&req, RPC_TIMEOUT).await })
            .map_err(|e| HalError::Comm(e.to_string()))?;
        if resp.protocol != HAL_PROTOCOL_VERSION || resp.joints != NUM_JOINTS {
            return Err(HalError::ProtocolMismatch {
                expected: format!("proto={HAL_PROTOCOL_VERSION}, joints={NUM_JOINTS}"),
                got: format!("proto={}, joints={}", resp.protocol, resp.joints),
            });
        }
        self.last_sensors = None;
        Ok(())
    }

    fn read_sensors(&mut self) -> Result<SensorFrame, HalError> {
        if let Some(frame) = self.last_sensors {
            return Ok(frame);
        }
        let limp = ActuatorCmd::limp(
            self.last_positions,
            self.last_kp,
            self.last_kd,
            self.last_max_current_a,
        );
        let frame = self.step(&limp)?;
        self.last_sensors = Some(frame);
        Ok(frame)
    }

    fn write_cmd(&mut self, cmd: &ActuatorCmd) -> Result<(), HalError> {
        let frame = self.step(cmd)?;
        self.last_sensors = Some(frame);
        Ok(())
    }

    fn step(&mut self, cmd: &ActuatorCmd) -> Result<SensorFrame, HalError> {
        self.last_kp = cmd.position_p_gain;
        self.last_kd = cmd.position_d_gain;
        self.last_max_current_a = cmd.max_current_a;
        let req = HalStepReq {
            target_positions_rad: cmd.target_positions_rad,
            position_p_gain: cmd.position_p_gain,
            position_d_gain: cmd.position_d_gain,
            max_current_a: cmd.max_current_a,
            torque_enabled: cmd.torque_enabled,
        };
        let rpc = self.rpc.clone();
        let resp = self
            .rt
            .block_on(async move { rpc.call_with_timeout::<HalStep>(&req, RPC_TIMEOUT).await })
            .map_err(|e| HalError::Comm(e.to_string()))?;
        self.last_positions = resp.joint_positions_rad;
        if resp.fault_flags != 0 {
            return Err(HalError::HardwareFault(resp.fault_flags));
        }
        Ok(SensorFrame {
            joint_positions_rad: resp.joint_positions_rad,
            joint_velocities_rad_s: resp.joint_velocities_rad_s,
            imu_ang_vel_rad_s: resp.imu_ang_vel_rad_s,
            projected_gravity_body: resp.projected_gravity_body,
            fault_flags: resp.fault_flags,
        })
    }

    fn set_torque(&mut self, enabled: bool) -> Result<(), HalError> {
        let cmd = ActuatorCmd {
            target_positions_rad: self.last_positions,
            position_p_gain: self.last_kp,
            position_d_gain: self.last_kd,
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
