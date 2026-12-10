//! Zenoh UDS + Shared Memory IPC backbone (`TopicPublisher`, `TopicSubscriber`, `RpcClient`, `RpcServer`).

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use thiserror::Error;
use zenoh::Session;
use zenoh::config::Config;
use zenoh::handlers::FifoChannelHandler;
use zenoh::pubsub::Subscriber;
use zenoh::query::{ConsolidationMode, Query, Queryable};
use zenoh::sample::Sample;

use crate::schema::{Procedure, Topic};

/// Environment variable overriding the default Unix Domain Socket path for `thingdroid-ipcd`.
pub const ENV_ZENOH_SOCKET: &str = "THINGDROID_ZENOH_SOCKET";

#[derive(Debug, Error)]
pub enum IpcError {
    #[error("zenoh configuration error: {0}")]
    Config(String),
    #[error("zenoh open error: {0}")]
    Open(String),
    #[error("zenoh transport error: {0}")]
    Transport(String),
    #[error("rpc error on {key}: {msg}")]
    Rpc { key: &'static str, msg: String },
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

/// Resolve the canonical local UDS socket path for `thingdroid-ipcd`.
///
/// Priority:
/// 1. `THINGDROID_ZENOH_SOCKET` env var (if set and non-empty)
/// 2. `$XDG_RUNTIME_DIR/thingdroid/zenoh.sock` (if `XDG_RUNTIME_DIR` is set)
/// 3. `/tmp/thingdroid/zenoh.sock`
pub fn default_socket_path() -> PathBuf {
    if let Ok(path) = std::env::var(ENV_ZENOH_SOCKET)
        && !path.trim().is_empty()
    {
        return PathBuf::from(path);
    }
    if let Ok(runtime_dir) = std::env::var("XDG_RUNTIME_DIR")
        && !runtime_dir.trim().is_empty()
    {
        return Path::new(&runtime_dir)
            .join("thingdroid")
            .join("zenoh.sock");
    }
    PathBuf::from("/tmp/thingdroid/zenoh.sock")
}

/// Format a raw filesystem path into a Zenoh `unixsock-stream/` endpoint string.
/// Already-qualified Zenoh endpoints (e.g., `unixsock-stream/...`, `tcp/...`) are returned unchanged.
pub fn format_uds_endpoint(socket_or_endpoint: &str) -> String {
    if socket_or_endpoint.starts_with("unixsock-stream/")
        || socket_or_endpoint.starts_with("tcp/")
        || socket_or_endpoint.starts_with("udp/")
    {
        socket_or_endpoint.to_string()
    } else {
        format!("unixsock-stream/{socket_or_endpoint}")
    }
}

/// Open an isolated local UDS + Shared Memory Zenoh client session using [`default_socket_path`].
pub async fn open_session() -> Result<Session, IpcError> {
    let path = default_socket_path();
    open_session_on(&path.to_string_lossy()).await
}

/// Open an isolated local UDS + Shared Memory Zenoh client session to `socket_or_endpoint`.
pub async fn open_session_on(socket_or_endpoint: &str) -> Result<Session, IpcError> {
    let mut cfg = Config::default();
    let endpoint = format_uds_endpoint(socket_or_endpoint);
    let endpoints_json = serde_json::to_string(&[endpoint])?;
    cfg.insert_json5("mode", r#""client""#)
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("scouting/multicast/enabled", "false")
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("connect/endpoints", &endpoints_json)
        .map_err(|e| IpcError::Config(e.to_string()))?;
    cfg.insert_json5("transport/shared_memory/enabled", "true")
        .map_err(|e| IpcError::Config(e.to_string()))?;
    zenoh::open(cfg)
        .await
        .map_err(|e| IpcError::Open(e.to_string()))
}

/// Repeatedly attempt [`open_session_on`] until `thingdroid-ipcd` becomes reachable.
pub async fn open_session_with_retry(
    socket_or_endpoint: &str,
    retry_interval: Duration,
) -> Session {
    loop {
        match open_session_on(socket_or_endpoint).await {
            Ok(session) => return session,
            Err(e) => {
                tracing::warn!(
                    endpoint = %format_uds_endpoint(socket_or_endpoint),
                    error = %e,
                    "waiting for thingdroid-ipcd router..."
                );
                tokio::time::sleep(retry_interval).await;
            }
        }
    }
}

/// Strongly-typed ROS-style topic publisher (`T: Topic`).
#[derive(Clone)]
pub struct TopicPublisher<T: Topic> {
    publisher: Arc<zenoh::pubsub::Publisher<'static>>,
    _marker: PhantomData<T>,
}

impl<T: Topic> TopicPublisher<T> {
    pub async fn new(session: &Session) -> Result<Self, IpcError> {
        Self::with_key(session, T::KEY).await
    }

    pub async fn with_key(session: &Session, key: impl Into<String>) -> Result<Self, IpcError> {
        let key_expr: zenoh::key_expr::KeyExpr<'static> =
            zenoh::key_expr::KeyExpr::try_from(key.into())
                .map_err(|e| IpcError::Config(e.to_string()))?;
        let publisher = session
            .declare_publisher(key_expr)
            .await
            .map_err(|e| IpcError::Transport(e.to_string()))?;
        Ok(Self {
            publisher: Arc::new(publisher),
            _marker: PhantomData,
        })
    }

    /// Serialize `message` and publish it to the topic.
    pub async fn publish(&self, message: &T) -> Result<(), IpcError> {
        let payload = serde_json::to_vec(message)?;
        self.publisher
            .put(payload)
            .await
            .map_err(|e| IpcError::Transport(e.to_string()))
    }

    /// Alias for [`Self::publish`].
    pub async fn put(&self, message: &T) -> Result<(), IpcError> {
        self.publish(message).await
    }
}

/// Strongly-typed ROS-style topic subscriber (`T: Topic`).
pub struct TopicSubscriber<T: Topic> {
    subscriber: Subscriber<FifoChannelHandler<Sample>>,
    _marker: PhantomData<T>,
}

impl<T: Topic> TopicSubscriber<T> {
    pub async fn new(session: &Session) -> Result<Self, IpcError> {
        Self::with_key(session, T::KEY).await
    }

    pub async fn with_key(session: &Session, key: impl Into<String>) -> Result<Self, IpcError> {
        let key_expr: zenoh::key_expr::KeyExpr<'static> =
            zenoh::key_expr::KeyExpr::try_from(key.into())
                .map_err(|e| IpcError::Config(e.to_string()))?;
        let subscriber = session
            .declare_subscriber(key_expr)
            .await
            .map_err(|e| IpcError::Transport(e.to_string()))?;
        Ok(Self {
            subscriber,
            _marker: PhantomData,
        })
    }

    /// Await the next topic sample and deserialize it as `T`.
    pub async fn recv(&self) -> Result<T, IpcError> {
        let sample = self
            .subscriber
            .recv_async()
            .await
            .map_err(|e| IpcError::Transport(e.to_string()))?;
        let bytes = sample.payload().to_bytes();
        Ok(serde_json::from_slice::<T>(&bytes)?)
    }

    /// Alias for [`Self::recv`].
    pub async fn recv_async(&self) -> Result<T, IpcError> {
        self.recv().await
    }
}

/// Strongly-typed Queryable RPC server (`P: Procedure`).
pub struct RpcServer {
    session: Session,
}

impl RpcServer {
    pub fn new(session: Session) -> Self {
        Self { session }
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Register a synchronous handler for procedure `P`.
    pub async fn register<P, F>(
        &self,
        mut handler: F,
    ) -> Result<Queryable<FifoChannelHandler<Query>>, IpcError>
    where
        P: Procedure,
        F: FnMut(P::Params) -> Result<P::Response, String> + Send + 'static,
    {
        let queryable = self
            .session
            .declare_queryable(P::KEY)
            .await
            .map_err(|e| IpcError::Transport(e.to_string()))?;
        let handle = queryable.clone();
        tokio::spawn(async move {
            while let Ok(query) = handle.recv_async().await {
                let raw = query.payload().map(|p| p.to_bytes());
                let slice: &[u8] = raw.as_deref().unwrap_or(&[]);
                match serde_json::from_slice::<P::Params>(slice) {
                    Ok(params) => match handler(params) {
                        Ok(resp) => match serde_json::to_vec(&resp) {
                            Ok(bytes) => {
                                let _ = query.reply(P::KEY, bytes).await;
                            }
                            Err(e) => {
                                let _ = query.reply_err(e.to_string().into_bytes()).await;
                            }
                        },
                        Err(msg) => {
                            let _ = query.reply_err(msg.into_bytes()).await;
                        }
                    },
                    Err(e) => {
                        let _ = query
                            .reply_err(format!("param parse error: {e}").into_bytes())
                            .await;
                    }
                }
            }
        });
        Ok(queryable)
    }
}

/// Strongly-typed Queryable RPC client (`P: Procedure`).
#[derive(Clone)]
pub struct RpcClient {
    session: Session,
}

impl RpcClient {
    pub fn new(session: Session) -> Self {
        Self { session }
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Invoke procedure `P` with the default 2-second timeout.
    pub async fn call<P: Procedure>(&self, params: &P::Params) -> Result<P::Response, IpcError> {
        self.call_with_timeout::<P>(params, Duration::from_secs(2))
            .await
    }

    /// Invoke procedure `P` with an explicit timeout.
    pub async fn call_with_timeout<P: Procedure>(
        &self,
        params: &P::Params,
        timeout: Duration,
    ) -> Result<P::Response, IpcError> {
        let payload = serde_json::to_vec(params)?;
        let replies = self
            .session
            .get(P::KEY)
            .payload(payload)
            .consolidation(ConsolidationMode::None)
            .timeout(timeout)
            .await
            .map_err(|e| IpcError::Rpc {
                key: P::KEY,
                msg: e.to_string(),
            })?;
        let reply = replies.recv_async().await.map_err(|e| IpcError::Rpc {
            key: P::KEY,
            msg: format!("no reply: {e}"),
        })?;
        let sample = reply.result().map_err(|e| IpcError::Rpc {
            key: P::KEY,
            msg: format!("reply error: {e:?}"),
        })?;
        let bytes = sample.payload().to_bytes();
        Ok(serde_json::from_slice::<P::Response>(&bytes)?)
    }
}
