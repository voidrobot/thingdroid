//! Zenoh UDS + SHM IPC backbone and strongly-typed Pub/Sub + RPC contracts.

pub mod backbone;
pub mod schema;

pub use backbone::{
    ENV_ZENOH_SOCKET, IpcError, RpcClient, RpcServer, TopicPublisher, TopicSubscriber,
    default_socket_path, format_uds_endpoint, open_session, open_session_on,
    open_session_with_retry,
};
pub use schema::*;

pub type CmdVelPublisher = TopicPublisher<CmdVel>;
pub type CmdVelSubscriber = TopicSubscriber<CmdVel>;
pub type ModeCommandPublisher = TopicPublisher<ModeCommand>;
pub type ModeCommandSubscriber = TopicSubscriber<ModeCommand>;
pub type SensorTelemetryPublisher = TopicPublisher<SensorTelemetry>;
pub type SensorTelemetrySubscriber = TopicSubscriber<SensorTelemetry>;
pub type FallStatusPublisher = TopicPublisher<FallStatus>;
pub type FallStatusSubscriber = TopicSubscriber<FallStatus>;
pub type RobotTelemetryPublisher = TopicPublisher<RobotTelemetry>;
pub type RobotTelemetrySubscriber = TopicSubscriber<RobotTelemetry>;
pub type SimDisturbPublisher = TopicPublisher<SimDisturbCmd>;
pub type SimDisturbSubscriber = TopicSubscriber<SimDisturbCmd>;
