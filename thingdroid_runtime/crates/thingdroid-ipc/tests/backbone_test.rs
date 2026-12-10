//! Integration tests for the Zenoh UDS + SHM IPC backbone (local router + clients, no external daemon).

use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use thingdroid_core::NUM_JOINTS;
use thingdroid_ipc::backbone::{
    RpcClient, RpcServer, TopicPublisher, TopicSubscriber, default_socket_path,
    format_uds_endpoint, open_session_on, open_session_with_retry,
};
use thingdroid_ipc::schema::{
    CmdVel, FallStatus, HalHello, HalHelloReq, HalHelloResp, HalStep, Procedure, RobotTelemetry,
    Topic,
};
use thingdroid_ipc::{
    KEY_CMD_MODE, KEY_CMD_VEL, KEY_HAL_HELLO, KEY_HAL_STEP, KEY_SAFETY_FALL, KEY_SENSORS,
    KEY_SIM_DISTURB, KEY_STATE, ModeCommand, SensorTelemetry, SimDisturbCmd,
};
use tokio::sync::Mutex;
use zenoh::Session;
use zenoh::config::Config;

/// Global mutex serializing Zenoh session creation across tests (zenoh runtime is a singleton).
static ZENOH_LOCK: Mutex<()> = Mutex::const_new(());
static SOCKET_SEQ: AtomicU32 = AtomicU32::new(0);

/// RAII guard removing the unique socket file after the test finishes.
struct SocketGuard(std::path::PathBuf);

impl Drop for SocketGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Build a unique socket path `/tmp/td_ipc_test_<pid>_<seq>_<name>.sock`.
///
/// Socket paths are limited to ~106 bytes on Linux, so long test names are
/// truncated to keep the path safely bindable.
fn unique_socket(name: &str) -> SocketGuard {
    let pid = std::process::id();
    let seq = SOCKET_SEQ.fetch_add(1, Ordering::Relaxed);
    let prefix = format!("/tmp/td_ipc_test_{pid}_{seq}_");
    let budget = 106usize.saturating_sub(prefix.len()).max(1);
    let path = format!("{}{}.sock", prefix, &name[..name.len().min(budget)]);
    let _ = std::fs::remove_file(&path);
    SocketGuard(std::path::PathBuf::from(path))
}

/// Open an in-process Zenoh router listening on a unique UDS with SHM enabled
/// (same config as `thingdroid-ipcd`).
async fn spawn_test_router(socket_path: &str) -> Session {
    let mut cfg = Config::default();
    cfg.insert_json5("mode", r#""router""#).unwrap();
    cfg.insert_json5("scouting/multicast/enabled", "false")
        .unwrap();
    cfg.insert_json5("scouting/gossip/enabled", "false")
        .unwrap();
    let endpoint = format!("unixsock-stream/{socket_path}");
    let endpoints_json = serde_json::to_string(&[&endpoint]).unwrap();
    cfg.insert_json5("listen/endpoints", &endpoints_json)
        .unwrap();
    cfg.insert_json5("transport/shared_memory/enabled", "true")
        .unwrap();
    zenoh::open(cfg)
        .await
        .expect("failed to open test router session")
}

/// Open two client sessions on `socket_path`, retrying briefly (as callers of
/// `open_session_with_retry` do) until the router is reachable.
async fn open_two_clients(socket_path: &str) -> (Session, Session) {
    let mut a = None;
    let mut b = None;
    for _ in 0..40 {
        if a.is_none() {
            a = open_session_on(socket_path).await.ok();
        }
        if b.is_none() {
            b = open_session_on(socket_path).await.ok();
        }
        if a.is_some() && b.is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    (
        a.expect("client A failed to connect to test router"),
        b.expect("client B failed to connect to test router"),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn format_uds_endpoint_qualifies_paths_and_passes_through_known_locators() {
    // Plain filesystem paths get the `unixsock-stream/` prefix.
    assert_eq!(
        format_uds_endpoint("/tmp/td_ipc_test_format.sock"),
        "unixsock-stream//tmp/td_ipc_test_format.sock"
    );
    assert_eq!(
        format_uds_endpoint("some/relative.sock"),
        "unixsock-stream/some/relative.sock"
    );
    // Already-qualified Zenoh locators pass through unchanged.
    let uds = "unixsock-stream/qualify-me.sock";
    assert_eq!(format_uds_endpoint(uds), uds);
    let tcp = "tcp/127.0.0.1:7447";
    assert_eq!(format_uds_endpoint(tcp), tcp);
    let udp = "udp/224.0.0.224:7446";
    assert_eq!(format_uds_endpoint(udp), udp);
}

#[test]
fn default_socket_path_is_absolute_and_env_override_wins() {
    // Shape check on the real process env fallback.
    let fallback = default_socket_path();
    assert!(!fallback.as_os_str().is_empty());
    assert!(fallback.is_absolute());
    // Env override takes top priority; exercise via a process-local env so no
    // global `std::env` mutation races with other tests.
    #[cfg(unix)]
    {
        use std::process::{Command, Stdio};
        let exe = std::env::current_exe().expect("current_exe");
        let out = Command::new(&exe)
            .args(["--exact", "default_socket_path_shape", "--nocapture"])
            .env(
                "THINGDROID_ZENOH_SOCKET",
                "/tmp/td_ipc_test_env_override.sock",
            )
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .expect("failed to spawn child");
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            text.contains("RESOLVED:/tmp/td_ipc_test_env_override.sock"),
            "child process should resolve override socket path, got: {text}"
        );

        // Empty THINGDROID_ZENOH_SOCKET must be ignored in favor of XDG_RUNTIME_DIR/fallback
        let out_empty = Command::new(exe)
            .args(["--exact", "default_socket_path_shape", "--nocapture"])
            .env("THINGDROID_ZENOH_SOCKET", "")
            .env("XDG_RUNTIME_DIR", "/tmp/td_ipc_xdg_test")
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
            .expect("failed to spawn child for empty env");
        let text_empty = String::from_utf8_lossy(&out_empty.stdout);
        assert!(
            text_empty.contains("RESOLVED:/tmp/td_ipc_xdg_test/thingdroid/zenoh.sock"),
            "empty THINGDROID_ZENOH_SOCKET should fall back to XDG_RUNTIME_DIR, got: {text_empty}"
        );
    }
    #[cfg(not(unix))]
    {
        let _ = fallback;
    }
}

/// Helper mode: prints the resolved socket path (used by the subprocess test above).
#[test]
fn default_socket_path_shape() {
    let p = default_socket_path();
    println!("RESOLVED:{}", p.display());
}

#[tokio::test(flavor = "multi_thread")]
async fn pubsub_roundtrip_delivers_exact_cmdvel_payload() {
    let _lock = ZENOH_LOCK.lock().await;
    let guard = unique_socket("pubsub");
    let sock = guard.0.to_string_lossy().to_string();
    let router = spawn_test_router(&sock).await;
    let (session_a, session_b) = open_two_clients(&sock).await;

    let sub = TopicSubscriber::<CmdVel>::new(&session_b)
        .await
        .expect("failed to declare subscriber");
    // Best-effort settle so the subscriber propagates before publishing.
    tokio::time::sleep(Duration::from_millis(200)).await;

    let pub_a = TopicPublisher::<CmdVel>::new(&session_a)
        .await
        .expect("failed to declare publisher");
    let msg = CmdVel {
        vx: 0.25,
        vy: -0.1,
        wz: 0.4,
        seq: 7,
    };
    pub_a.publish(&msg).await.expect("publish failed");

    let received = tokio::time::timeout(Duration::from_secs(5), sub.recv())
        .await
        .expect("timed out waiting for CmdVel sample (deadlock?)")
        .expect("subscriber recv failed");
    assert_eq!(received.vx, 0.25);
    assert_eq!(received.vy, -0.1);
    assert_eq!(received.wz, 0.4);
    assert_eq!(received.seq, 7);
    assert_eq!(received, msg);

    drop(session_a);
    drop(session_b);
    drop(router);
}

#[tokio::test(flavor = "multi_thread")]
async fn rpc_roundtrip_hal_hello_returns_exact_response() {
    let _lock = ZENOH_LOCK.lock().await;
    let guard = unique_socket("rpc");
    let sock = guard.0.to_string_lossy().to_string();
    let router = spawn_test_router(&sock).await;
    let (session_a, session_b) = open_two_clients(&sock).await;

    let server = RpcServer::new(session_b.clone());
    let _queryable = server
        .register::<HalHello, _>(|req: HalHelloReq| {
            Ok(HalHelloResp {
                protocol: req.protocol + 1,
                joints: req.joints * 2,
            })
        })
        .await
        .expect("failed to register HalHello queryable");
    tokio::time::sleep(Duration::from_millis(200)).await;

    let client = RpcClient::new(session_a);
    let req = HalHelloReq {
        protocol: 1,
        joints: 20,
    };
    let resp = tokio::time::timeout(
        Duration::from_secs(5),
        client.call_with_timeout::<HalHello>(&req, Duration::from_secs(3)),
    )
    .await
    .expect("timed out waiting for RPC reply (deadlock?)")
    .expect("RPC call failed");
    assert_eq!(resp.protocol, 2);
    assert_eq!(resp.joints, 40);

    drop(client);
    drop(session_b);
    drop(router);
}

#[tokio::test(flavor = "multi_thread")]
async fn rpc_without_server_fails_within_deadline() {
    let _lock = ZENOH_LOCK.lock().await;
    let guard = unique_socket("rpc_noserver");
    let sock = guard.0.to_string_lossy().to_string();
    let router = spawn_test_router(&sock).await;
    let (session_a, session_b) = open_two_clients(&sock).await;

    // No queryable registered: short timeout must yield Err instead of hanging.
    let client = RpcClient::new(session_a);
    let req = HalHelloReq {
        protocol: 1,
        joints: 20,
    };
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        client.call_with_timeout::<HalHello>(&req, Duration::from_millis(100)),
    )
    .await
    .expect("no-server RPC exceeded outer deadlock guard");
    assert!(
        result.is_err(),
        "expected RPC error with no server registered"
    );

    drop(client);
    drop(session_b);
    drop(router);
}

#[tokio::test(flavor = "multi_thread")]
async fn open_session_retry_never_succeeds_on_nonexistent_socket() {
    let _lock = ZENOH_LOCK.lock().await;
    // `open_session_with_retry` loops forever by contract; callers must enforce a
    // bounded deadline. Verify every attempt keeps failing and the deadline fires.
    let guard = unique_socket("retry_dead");
    let nonexistent = guard.0.to_string_lossy().to_string();
    let outcome = tokio::time::timeout(
        Duration::from_millis(500),
        open_session_with_retry(&nonexistent, Duration::from_millis(50)),
    )
    .await;
    assert!(
        outcome.is_err(),
        "session open on nonexistent socket should never succeed"
    );
}

#[test]
fn topic_and_procedure_key_constants_match_ssot() {
    assert_eq!(<CmdVel as Topic>::KEY, KEY_CMD_VEL);
    assert_eq!(<ModeCommand as Topic>::KEY, KEY_CMD_MODE);
    assert_eq!(<SensorTelemetry as Topic>::KEY, KEY_SENSORS);
    assert_eq!(<FallStatus as Topic>::KEY, KEY_SAFETY_FALL);
    assert_eq!(<RobotTelemetry as Topic>::KEY, KEY_STATE);
    assert_eq!(<SimDisturbCmd as Topic>::KEY, KEY_SIM_DISTURB);
    assert_eq!(<HalHello as Procedure>::KEY, KEY_HAL_HELLO);
    assert_eq!(<HalStep as Procedure>::KEY, KEY_HAL_STEP);
    // Literal SSOT values.
    assert_eq!(<CmdVel as Topic>::KEY, "td/cmd/vel");
    assert_eq!(<ModeCommand as Topic>::KEY, "td/cmd/mode");
    assert_eq!(<SensorTelemetry as Topic>::KEY, "td/sensors");
    assert_eq!(<FallStatus as Topic>::KEY, "td/safety/fall");
    assert_eq!(<RobotTelemetry as Topic>::KEY, "td/state");
    assert_eq!(<SimDisturbCmd as Topic>::KEY, "td/sim/disturb");
    assert_eq!(<HalHello as Procedure>::KEY, "td/hal/hello");
    assert_eq!(<HalStep as Procedure>::KEY, "td/hal/step");
    // Keys must be unique (no accidental collisions).
    let keys = [
        <CmdVel as Topic>::KEY,
        <ModeCommand as Topic>::KEY,
        <SensorTelemetry as Topic>::KEY,
        <FallStatus as Topic>::KEY,
        <RobotTelemetry as Topic>::KEY,
        <SimDisturbCmd as Topic>::KEY,
        <HalHello as Procedure>::KEY,
        <HalStep as Procedure>::KEY,
    ];
    let unique: HashSet<_> = keys.iter().collect();
    assert_eq!(unique.len(), keys.len());
    // Sanity check on joint count used across schema tests.
    assert_eq!(NUM_JOINTS, 20);
}
