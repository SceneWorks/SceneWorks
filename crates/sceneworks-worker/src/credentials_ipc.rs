//! Lazy desktop credential resolution for workers
//! (sc-5891).
//!
//! On macOS the desktop app is the only process that can read the OS keychain, and
//! reading it eagerly at worker spawn (to inject `HF_TOKEN`/`SCENEWORKS_CREDENTIALS`)
//! is what triggered a keychain-password prompt at every launch. Instead the desktop
//! runs a tiny Unix-domain-socket credential server and injects only its socket path
//! (`SCENEWORKS_CRED_IPC_SOCKET`), a per-launch token (`SCENEWORKS_CRED_IPC_TOKEN`),
//! and the *non-secret* list of hosts that have a credential recorded
//! (`SCENEWORKS_CREDENTIAL_HOSTS`). This module pulls a host's secret from that
//! socket when a download actually needs it — so the single keychain prompt
//! happens then, not at launch. Concurrent pulls share one exchange; the desktop
//! owns the secret cache and invalidates it on credential save/rotation/removal.
//!
//! Desktop service credentials use the same bridge on Unix and Windows. Windows supplies a
//! loopback TCP endpoint. Standalone workers continue to use the environment and server store.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use tokio::sync::{Mutex, OnceCell};

use crate::{credential_for_host, CredentialScheme, Settings, WorkerCredential};

/// Path of the Unix desktop credential socket.
const ENV_SOCKET: &str = "SCENEWORKS_CRED_IPC_SOCKET";
const ENV_TCP: &str = "SCENEWORKS_CRED_IPC_TCP";
/// Per-launch shared token the worker presents to the socket (defense-in-depth on
/// top of the socket file's `0600` same-user restriction).
const ENV_TOKEN: &str = "SCENEWORKS_CRED_IPC_TOKEN";
/// Comma-separated, non-secret list of hosts that have a credential recorded in the
/// desktop keychain. The worker only asks for download credentials from this list, so
/// an install with nothing recorded never causes a keychain touch — the
/// no-credential invariant holds end to end.
const ENV_HOSTS: &str = "SCENEWORKS_CREDENTIAL_HOSTS";

enum IpcEndpoint {
    #[cfg(unix)]
    Unix(std::path::PathBuf),
    Tcp(std::net::SocketAddr),
    Unavailable,
}

struct IpcConfig {
    endpoint: IpcEndpoint,
    token: String,
    recorded_hosts: Vec<String>,
}

impl IpcConfig {
    fn from_env() -> Option<Self> {
        let socket = std::env::var_os(ENV_SOCKET).filter(|value| !value.is_empty());
        let tcp = std::env::var(ENV_TCP).ok();
        let token = std::env::var(ENV_TOKEN).ok();
        if socket.is_none() && tcp.is_none() && token.is_none() {
            return None;
        }
        let endpoint = tcp
            .as_deref()
            .and_then(|value| value.trim().parse::<std::net::SocketAddr>().ok())
            .filter(|address| address.ip().is_loopback())
            .map_or(IpcEndpoint::Unavailable, IpcEndpoint::Tcp);
        #[cfg(unix)]
        let endpoint = socket.map_or(endpoint, |path| IpcEndpoint::Unix(path.into()));
        let token = token.unwrap_or_default().trim().to_owned();
        let recorded_hosts = std::env::var(ENV_HOSTS)
            .unwrap_or_default()
            .split(',')
            .map(|host| host.trim().to_ascii_lowercase())
            .filter(|host| !host.is_empty())
            .collect();
        Some(Self {
            endpoint,
            token,
            recorded_hosts,
        })
    }

    fn has_host(&self, host: &str) -> bool {
        self.recorded_hosts.iter().any(|recorded| recorded == host)
    }
}

type CredentialCell = Arc<OnceCell<Option<WorkerCredential>>>;

struct Resolver {
    /// None for standalone workers. An installed bridge is authoritative for live services.
    config: Option<IpcConfig>,
    /// One exchange per concurrent host cohort. Successful values are not retained
    /// here: the desktop cache owns invalidation when a credential changes.
    in_flight: Mutex<HashMap<String, CredentialCell>>,
}

impl Resolver {
    fn from_env() -> Self {
        Self {
            config: IpcConfig::from_env(),
            in_flight: Mutex::new(HashMap::new()),
        }
    }
}

static RESOLVER: OnceLock<Resolver> = OnceLock::new();

fn resolver() -> &'static Resolver {
    RESOLVER.get_or_init(Resolver::from_env)
}

/// The download credential for `host`: the statically-injected env/file-store
/// credential first (server/Docker, the Windows candle worker), else — on the macOS
/// desktop — a lazy pull from the desktop credential socket (coalesced per host).
/// `None` when no credential is available for the host.
pub(crate) async fn resolve_credential_for_host(
    settings: &Settings,
    host: &str,
) -> Option<WorkerCredential> {
    let host = host.trim().to_ascii_lowercase();
    if host.is_empty() {
        return None;
    }
    if let Some(credential) = credential_for_host(settings, &host) {
        return Some(credential.clone());
    }
    fetch_via_ipc(&host).await
}

/// Resolve an explicitly requested service credential. Desktop metadata in the running
/// broker is authoritative, so a save, rotation or removal takes effect on the next job.
#[cfg(native_lane)]
pub(crate) async fn resolve_service_credential(
    settings: &Settings,
    host: &str,
) -> Option<WorkerCredential> {
    let resolver = resolver();
    if resolver.config.is_some() {
        return resolver.fetch_from_bridge(host).await;
    }
    crate::credentials::load_worker_credentials(&settings.credentials_dir, &settings.config_dir)
        .into_iter()
        .find(|credential| credential.host == host)
}

/// The Hugging Face token for authenticating gated HF downloads: the operator/env
/// `HF_TOKEN` first (server/Docker, Windows), else the recorded `huggingface.co`
/// credential pulled lazily from the desktop socket.
pub(crate) async fn resolve_hf_token(settings: &Settings) -> Option<String> {
    if let Some(token) = &settings.huggingface_token {
        return Some(token.clone());
    }
    resolve_credential_for_host(settings, "huggingface.co")
        .await
        .map(|credential| credential.token)
}

async fn fetch_via_ipc(host: &str) -> Option<WorkerCredential> {
    resolver().fetch(host).await
}

impl Resolver {
    async fn fetch(&self, host: &str) -> Option<WorkerCredential> {
        if !self.config.as_ref()?.has_host(host) {
            return None;
        }
        self.fetch_from_bridge(host).await
    }

    async fn fetch_from_bridge(&self, host: &str) -> Option<WorkerCredential> {
        let config = self.config.as_ref()?;
        let cell = self
            .in_flight
            .lock()
            .await
            .entry(host.to_owned())
            .or_insert_with(|| Arc::new(OnceCell::new()))
            .clone();
        let credential = cell
            .get_or_init(|| request_credential(config, host))
            .await
            .clone();
        // Only this cohort shares the result. Subsequent operations ask the
        // desktop again so its cached-keychain invalidation remains authoritative.
        // Failures are retryable too. Never remove a newer cohort's cell.
        let mut in_flight = self.in_flight.lock().await;
        if in_flight
            .get(host)
            .is_some_and(|current| Arc::ptr_eq(current, &cell))
        {
            in_flight.remove(host);
        }
        credential
    }
}

/// Parse the socket's response line into a credential. The server replies with a
/// `{ "token": "...", "scheme": "bearer" | "query" }` JSON object, or `ERR`/empty
/// when the host has no secret.
fn parse_response(host: &str, body: &str) -> Option<WorkerCredential> {
    let body = body.trim();
    if body.is_empty() || body == "ERR" {
        return None;
    }
    #[derive(serde::Deserialize)]
    struct Response {
        token: String,
        #[serde(default)]
        scheme: Option<String>,
    }
    let response: Response = match serde_json::from_str(body) {
        Ok(response) => response,
        Err(_) => {
            tracing::warn!("credential IPC returned malformed JSON");
            return None;
        }
    };
    let token = response.token.trim().to_owned();
    if token.is_empty() {
        return None;
    }
    let scheme = match response.scheme.as_deref() {
        Some("query") => CredentialScheme::Query,
        _ => CredentialScheme::Bearer,
    };
    Some(WorkerCredential {
        host: host.to_owned(),
        token,
        scheme,
    })
}

async fn request_credential(config: &IpcConfig, host: &str) -> Option<WorkerCredential> {
    request_credential_with_timeout(config, host, std::time::Duration::from_secs(30)).await
}

async fn request_credential_with_timeout(
    config: &IpcConfig,
    host: &str,
    timeout: std::time::Duration,
) -> Option<WorkerCredential> {
    if config.token.is_empty() {
        return None;
    }
    let request = format!("{} {}\\n", config.token, host);
    tokio::time::timeout(timeout, async {
        match &config.endpoint {
            #[cfg(unix)]
            IpcEndpoint::Unix(socket) => {
                let stream = tokio::net::UnixStream::connect(socket).await.ok()?;
                exchange_credential(stream, host, &request).await
            }
            IpcEndpoint::Tcp(address) => {
                let stream = tokio::net::TcpStream::connect(address).await.ok()?;
                exchange_credential(stream, host, &request).await
            }
            IpcEndpoint::Unavailable => None,
        }
    })
    .await
    .ok()
    .flatten()
}

async fn exchange_credential(
    mut stream: impl tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
    host: &str,
    request: &str,
) -> Option<WorkerCredential> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    const MAX_RESPONSE_BYTES: u64 = 64 * 1024;
    stream.write_all(request.as_bytes()).await.ok()?;
    stream.shutdown().await.ok()?;
    let mut response = String::new();
    stream
        .take(MAX_RESPONSE_BYTES + 1)
        .read_to_string(&mut response)
        .await
        .ok()?;
    if response.len() as u64 > MAX_RESPONSE_BYTES {
        return None;
    }
    parse_response(host, &response)
}

#[cfg(test)]
#[tokio::test]
async fn live_service_credentials_use_loopback_tcp_without_a_startup_host_list() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        for payload in [r#"{"token":"mock-current"}"#, "ERR"] {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = String::new();
            stream.read_to_string(&mut request).await.unwrap();
            assert_eq!(
                request.trim(),
                "mock-capability hive-visual-moderation.invalid"
            );
            stream.write_all(payload.as_bytes()).await.unwrap();
        }
    });
    let resolver = Resolver {
        config: Some(IpcConfig {
            endpoint: IpcEndpoint::Tcp(address),
            token: "mock-capability".to_owned(),
            recorded_hosts: Vec::new(),
        }),
        in_flight: Mutex::new(HashMap::new()),
    };
    let host = "hive-visual-moderation.invalid";
    assert!(resolver.fetch(host).await.is_none());
    assert_eq!(
        resolver.fetch_from_bridge(host).await.unwrap().token,
        "mock-current"
    );
    assert!(resolver.fetch_from_bridge(host).await.is_none());
    server.await.unwrap();
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::UnixListener;

    #[test]
    fn parse_response_reads_token_and_scheme() {
        let bearer = parse_response("huggingface.co", r#"{"token":"  hf_x ","scheme":"bearer"}"#)
            .expect("bearer");
        assert_eq!(bearer.token, "hf_x");
        assert_eq!(bearer.scheme, CredentialScheme::Bearer);

        let query =
            parse_response("civitai.com", r#"{"token":"k","scheme":"query"}"#).expect("query");
        assert_eq!(query.scheme, CredentialScheme::Query);

        // Unknown/missing scheme defaults to bearer.
        assert_eq!(
            parse_response("h", r#"{"token":"k"}"#).unwrap().scheme,
            CredentialScheme::Bearer
        );
        // Sentinels / empties yield nothing.
        assert!(parse_response("h", "ERR").is_none());
        assert!(parse_response("h", "{broken").is_none());
        assert!(parse_response("h", "").is_none());
        assert!(parse_response("h", r#"{"token":"  "}"#).is_none());
    }

    /// End-to-end wire test of the socket pull against a one-shot fake server: the
    /// worker sends "<token> <host>\n" and parses the JSON reply.
    #[tokio::test]
    async fn request_credential_round_trips_over_uds() {
        let dir = tempfile::tempdir().expect("tempdir");
        let socket = dir.path().join("cred.sock");
        let listener = UnixListener::bind(&socket).expect("bind");

        let server = crate::load_progress::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut request = String::new();
            stream
                .read_to_string(&mut request)
                .await
                .expect("read request");
            assert_eq!(request.trim(), "tok huggingface.co");
            stream
                .write_all(br#"{"token":"hf_secret","scheme":"bearer"}"#)
                .await
                .expect("write response");
        });

        let config = IpcConfig {
            endpoint: IpcEndpoint::Unix(socket),
            token: "tok".to_owned(),
            recorded_hosts: vec!["huggingface.co".to_owned()],
        };
        let credential = request_credential(&config, "huggingface.co")
            .await
            .expect("credential");
        assert_eq!(credential.token, "hf_secret");
        assert_eq!(credential.scheme, CredentialScheme::Bearer);
        server.await.expect("server task");
    }
    #[tokio::test]
    async fn bounded_exchange_rejects_slow_and_oversized_peers() {
        for oversized in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let socket = dir.path().join("cred.sock");
            let listener = UnixListener::bind(&socket).unwrap();
            let server = tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = String::new();
                stream.read_to_string(&mut request).await.unwrap();
                if oversized {
                    let _ = stream.write_all(&vec![b'x'; 64 * 1024 + 1]).await;
                } else {
                    std::future::pending::<()>().await;
                }
            });
            let config = IpcConfig {
                endpoint: IpcEndpoint::Unix(socket),
                token: "tok".to_owned(),
                recorded_hosts: vec!["h".to_owned()],
            };
            assert!(request_credential_with_timeout(
                &config,
                "h",
                std::time::Duration::from_millis(50)
            )
            .await
            .is_none());
            server.abort();
        }
    }

    #[tokio::test]
    async fn concurrent_callers_share_one_host_exchange() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("cred.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let server_count = count.clone();
        let server = tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                server_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut request = String::new();
                    stream.read_to_string(&mut request).await.unwrap();
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    stream.write_all(br#"{"token":"secret"}"#).await.unwrap();
                });
            }
        });
        let resolver = Arc::new(Resolver {
            config: Some(IpcConfig {
                endpoint: IpcEndpoint::Unix(socket),
                token: "tok".to_owned(),
                recorded_hosts: vec!["h".to_owned()],
            }),
            in_flight: Mutex::new(HashMap::new()),
        });
        let mut callers = Vec::new();
        for _ in 0..16 {
            let resolver = resolver.clone();
            callers.push(tokio::spawn(async move {
                resolver.fetch("h").await.unwrap().token
            }));
        }
        for caller in callers {
            assert_eq!(caller.await.unwrap(), "secret");
        }
        assert_eq!(count.load(std::sync::atomic::Ordering::SeqCst), 1);
        server.abort();
    }
    #[tokio::test]
    async fn failed_exchange_remains_retryable() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("cred.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        let server = tokio::spawn(async move {
            for body in ["ERR", r#"{"token":"recovered"}"#] {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = String::new();
                stream.read_to_string(&mut request).await.unwrap();
                stream.write_all(body.as_bytes()).await.unwrap();
            }
        });
        let resolver = Resolver {
            config: Some(IpcConfig {
                endpoint: IpcEndpoint::Unix(socket),
                token: "tok".to_owned(),
                recorded_hosts: vec!["h".to_owned()],
            }),
            in_flight: Mutex::new(HashMap::new()),
        };
        assert!(resolver.fetch("h").await.is_none());
        assert_eq!(resolver.fetch("h").await.unwrap().token, "recovered");
        server.await.unwrap();
    }
    #[tokio::test]
    async fn later_operations_observe_desktop_secret_rotation() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("cred.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        let server = tokio::spawn(async move {
            for body in [r#"{"token":"old"}"#, r#"{"token":"rotated"}"#] {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = String::new();
                stream.read_to_string(&mut request).await.unwrap();
                stream.write_all(body.as_bytes()).await.unwrap();
            }
        });
        let resolver = Resolver {
            config: Some(IpcConfig {
                endpoint: IpcEndpoint::Unix(socket),
                token: "tok".to_owned(),
                recorded_hosts: vec!["h".to_owned()],
            }),
            in_flight: Mutex::new(HashMap::new()),
        };
        assert_eq!(resolver.fetch("h").await.unwrap().token, "old");
        assert_eq!(resolver.fetch("h").await.unwrap().token, "rotated");
        server.await.unwrap();
    }
}
