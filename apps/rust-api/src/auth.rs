use super::*;
use axum::extract::ConnectInfo;
use sha2::{Digest, Sha256};
use std::net::{IpAddr, SocketAddr};
use subtle::ConstantTimeEq;

// sc-8870 (F-068): failed-attempt throttle for the token oracle. `POST
// /api/v1/auth/verify` is public and returns `{ok}` for any candidate token, and
// every other gated route reveals validity via 401-vs-200; in LAN mode the token IS
// the user's password, so with no throttle an attacker on the LAN can brute-force it
// at wire speed. This is a small, self-contained per-peer-IP rolling-window counter:
// once an IP exceeds `AUTH_THROTTLE_MAX_FAILURES` failures inside
// `AUTH_THROTTLE_WINDOW`, further token attempts from that IP are refused with 429.
// It rate-limits guessing to a sustained ceiling of ~`AUTH_THROTTLE_MAX_FAILURES`
// failed attempts per `AUTH_THROTTLE_WINDOW` per peer IP — it is NOT a permanent
// lockout. A blocked peer short-circuits at `is_blocked` before `record_failure`, so
// its window is never re-armed once it trips: ~`AUTH_THROTTLE_WINDOW` after the
// capping failure the record rolls off (via `prune_attempts`) and the peer may try
// again. It is advisory/anti-automation, not a crypto control: a success clears the
// peer's record immediately, and loopback-trusted peers never reach it (the bypass
// returns first), so legitimate desktop/worker traffic is untouched.
const AUTH_THROTTLE_MAX_FAILURES: u32 = 10;
const AUTH_THROTTLE_WINDOW: Duration = Duration::from_secs(60);

#[derive(Debug, Default)]
pub(crate) struct AuthThrottle {
    state: Mutex<HashMap<IpAddr, AttemptRecord>>,
}

#[derive(Debug, Clone, Copy)]
struct AttemptRecord {
    failures: u32,
    // Start of the current rolling window; failures older than the window are reset.
    window_start: Instant,
}

impl AuthThrottle {
    /// Whether this peer is currently locked out (over the failure cap inside the
    /// live window). Non-mutating: pure read of the current record. An unknown peer
    /// (`None`) or a peer with a stale window is never blocked.
    pub(crate) fn is_blocked(&self, peer: Option<IpAddr>) -> bool {
        let Some(ip) = peer else {
            return false;
        };
        let now = Instant::now();
        let mut state = self.state.lock();
        prune_attempts(&mut state, now);
        state
            .get(&ip)
            .is_some_and(|record| record.failures >= AUTH_THROTTLE_MAX_FAILURES)
    }

    /// Record one failed token attempt for this peer, re-arming its window, and
    /// return the running failure count so the caller can `warn!` on repeats. A
    /// missing peer IP (unit-test oneshot path) is a no-op.
    pub(crate) fn record_failure(&self, peer: Option<IpAddr>) -> u32 {
        let Some(ip) = peer else {
            return 0;
        };
        let now = Instant::now();
        let mut state = self.state.lock();
        prune_attempts(&mut state, now);
        let record = state.entry(ip).or_insert(AttemptRecord {
            failures: 0,
            window_start: now,
        });
        record.failures = record.failures.saturating_add(1);
        record.window_start = now;
        record.failures
    }

    /// Clear a peer's failure record after a valid token, so a legitimate user who
    /// mistyped a few times is not punished once they authenticate.
    pub(crate) fn record_success(&self, peer: Option<IpAddr>) {
        let Some(ip) = peer else {
            return;
        };
        self.state.lock().remove(&ip);
    }
}

/// Drop records whose window has fully rolled off so the map can't grow unbounded
/// from one-off probes across many source IPs.
fn prune_attempts(state: &mut HashMap<IpAddr, AttemptRecord>, now: Instant) {
    state.retain(|_, record| now.duration_since(record.window_start) < AUTH_THROTTLE_WINDOW);
}

/// 429 response returned when a peer IP has exceeded the failed-token budget.
fn throttled_response() -> Response {
    (
        StatusCode::TOO_MANY_REQUESTS,
        Json(json!({
            "detail": "Too many authentication attempts; try again later",
            "authRequired": true
        })),
    )
        .into_response()
}

/// Outermost browser boundary, including CORS preflight. Keeping token auth
/// inside CORS preserves CORS headers on valid-origin authentication failures.
pub(crate) async fn browser_control(
    State(state): State<AppState>,
    request: Request<axum::body::Body>,
    next: Next,
) -> Response {
    if let Err(error) =
        validate_browser_request(&request, &state.allowed_hosts, &state.settings.cors_origins)
    {
        return error.into_response();
    }
    next.run(request).await
}

pub(crate) async fn access_control(
    State(state): State<AppState>,
    // `Option<…>` so unit tests that drive the router via `oneshot` (no connect info)
    // still resolve the extractor — absent peer ⇒ not loopback-trusted, falls through
    // to the token check.
    connect_info: Option<ConnectInfo<SocketAddr>>,
    request: Request<axum::body::Body>,
    next: Next,
) -> Response {
    let peer = connect_info.map(|ConnectInfo(addr)| addr);
    let peer_ip = peer.map(|addr| addr.ip());

    // sc-8870: a peer that already blew its token-guess budget is refused before any
    // token comparison — this covers both the gated routes below and the public
    // `/api/v1/auth/verify` oracle (the throttle check runs on every request, even the
    // public ones, but only bites once an IP has racked up failures). Loopback-trusted
    // peers can never accrue failures (the bypass returns first), so this only ever
    // fires on a remote/LAN brute-forcer.
    if !loopback_trusted(state.settings.trust_loopback, peer)
        && state.auth_throttle.is_blocked(peer_ip)
    {
        tracing::warn!(
            event = "auth_throttled",
            path = %request.uri().path(),
            status = StatusCode::TOO_MANY_REQUESTS.as_u16(),
            "refused token attempt from throttled peer"
        );
        return throttled_response();
    }

    // Unconditional bypasses — nothing to meter here: a preflight, a public/non-gated
    // path, a loopback-trusted peer, or a valid media ticket. Loopback peers are never
    // throttled, and none of these paths present the header token.
    if request.method() == Method::OPTIONS
        || !requires_token(request.method(), request.uri().path())
        || loopback_trusted(state.settings.trust_loopback, peer)
        || media_ticket_authorized(&state, &request)
    {
        return next.run(request).await;
    }

    // A valid header token on a gated route passes auth — and, like `/auth/verify`,
    // clears this peer's failure budget (sc-8870, F-068). Without this, a non-web
    // LAN/API client (epic 4484) hitting gated routes directly with an occasionally
    // wrong token could creep toward the cap with no path to reset it; only the
    // `/auth/verify` endpoint cleared the budget before. Take + release the throttle
    // lock inside `record_success` (no lock held across the `next.run` await), matching
    // the rest of `AuthThrottle`. Loopback-trusted peers already returned above, so this
    // only runs for the token-authenticated remote path.
    if is_authorized(request.headers(), &state.settings) {
        // Only meter when a token is configured; with auth off there is no budget.
        if !state.settings.access_token.is_empty() {
            state.auth_throttle.record_success(peer_ip);
        }
        return next.run(request).await;
    }

    // A gated route hit with a missing/invalid token is a failed attempt — count it
    // toward the per-IP throttle so an attacker probing e.g. `GET /api/v1/jobs` for a
    // valid token is locked out just like one hammering `/auth/verify`.
    let failures = state.auth_throttle.record_failure(peer_ip);

    // Make auth rejections visible to operators (they previously returned 401 with no
    // server-side trace). Log the path + reason + status only — never the token/secret
    // (and `uri().path()` excludes any query string). Repeated failures escalate to a
    // dedicated warn so a brute-force attempt stands out in the log.
    tracing::warn!(
        event = "auth_rejected",
        path = %request.uri().path(),
        reason = "missing_or_invalid_token",
        status = StatusCode::UNAUTHORIZED.as_u16(),
        failures,
        "rejected unauthenticated API request"
    );

    (
        StatusCode::UNAUTHORIZED,
        Json(json!({
            "detail": "SceneWorks access token required",
            "authRequired": true
        })),
    )
        .into_response()
}

pub(crate) fn cors_layer(settings: &Settings) -> CorsLayer {
    let origins = settings
        .cors_origins
        .iter()
        .filter_map(|origin| HeaderValue::from_str(origin).ok())
        .collect::<Vec<_>>();

    CorsLayer::new()
        .allow_origin(AllowOrigin::list(origins))
        .allow_methods([
            Method::GET,
            Method::HEAD,
            Method::POST,
            Method::PUT,
            Method::PATCH,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers([
            header::AUTHORIZATION,
            header::CONTENT_TYPE,
            header::IF_MATCH,
            HeaderName::from_static("x-sceneworks-token"),
            HeaderName::from_static("x-sceneworks-media-ticket"),
        ])
}

/// Whether a request is gated by the access token. Only `/api/*` routes are
/// protected (minus the explicitly public ones); everything else is the
/// embedded web bundle / SPA fallback, which a browser must be able to load
/// before it can attach the token header.
///
/// The exemption is method-aware, not path-only (sc-8869, F-067): a public path
/// is only exempt for the read-safe method(s) it was whitelisted for. The theme
/// preferences path (`/api/v1/ui-preferences`) shares its route between a
/// pre-auth GET (the theme read that loads before auth, to avoid a flash) and a
/// PUT that writes `ui-preferences.json` to disk. Only the GET stays public; the
/// disk-writing PUT must still present the token when one is configured, so an
/// unauthenticated LAN caller can't overwrite the file (epic 4484: every write is
/// authenticated). All other `PUBLIC_PATHS` entries expose a single route method,
/// so a path-only exemption for them is already method-correct.
pub(crate) fn requires_token(method: &Method, path: &str) -> bool {
    // The MCP mount (sc-10233) is gated for every method, exactly like a gated
    // `/api/v1` route: an unauthenticated LAN caller must not reach the MCP
    // session layer at all. Loopback trust and the token header both work the
    // same as for the API routes (this predicate only decides "gated or not").
    if path == "/mcp" || path.starts_with("/mcp/") {
        return true;
    }
    if !path.starts_with("/api/") {
        return false;
    }
    if path == UI_PREFERENCES_PATH {
        // Only the pre-auth theme READ is public; the disk-writing PUT is gated.
        return method != Method::GET;
    }
    !PUBLIC_PATHS.contains(&path)
}

/// Whether a request should bypass the access token because it originates from this
/// machine. When LAN remote access is on, the desktop launcher binds `0.0.0.0` and sets
/// the password as the API's access token — but the embedded desktop UI and the local
/// GPU worker(s) reach the API over loopback and have no password to send. Trusting
/// loopback peers keeps local use password-free while still gating LAN callers (other
/// source IPs).
///
/// Opt-in via `SCENEWORKS_TRUST_LOOPBACK` (the desktop sets it; Docker/server does NOT),
/// so a server deployment fronted by a reverse proxy — where every request would appear
/// to come from loopback — stays fail-closed. Pure so the decision is unit-tested without
/// a live listener; mirrors `should_warn_open_bind`.
///
/// Multi-user caveat (sc-8948, F-146 — accepted design tradeoff): this trust is
/// per-connection, not per-OS-user. On a shared machine, ANY local user/process that
/// can reach `127.0.0.1`/`::1` inherits the token bypass, not just the account running
/// SceneWorks. Deliberate for the single-user desktop it targets; see the
/// "Loopback trust and the multi-user-machine caveat" note in the root README's Local
/// Access Control section. Do not set `SCENEWORKS_TRUST_LOOPBACK` on a host other local
/// users can log into unless you trust them all.
pub(crate) fn loopback_trusted(trust_loopback: bool, peer: Option<SocketAddr>) -> bool {
    trust_loopback && is_loopback_peer(peer)
}

fn is_loopback_peer(peer: Option<SocketAddr>) -> bool {
    // A dual-stack listener can report IPv4 loopback as ::ffff:127.0.0.1.
    peer.is_some_and(|addr| addr.ip().to_canonical().is_loopback())
}

/// Whether a request may bypass the header-token check because it carries a valid
/// media ticket (sc-8810). Browsers cannot attach headers to element-driven requests
/// (`<img src>`, `<video src>`, `<a download>`), so — mirroring the SSE ticket — an
/// authenticated client mints a short-lived ticket (POST /api/v1/files/ticket) and
/// appends it as a `?ticket=` query param. The bypass is scoped hard: GET/HEAD only, and
/// only the read-only media routes (project files, pose previews, and confined
/// catalog thumbnails and source videos); every other
/// route still requires the real token, and an SSE event ticket is never accepted
/// here (separate store).
fn media_ticket_authorized(state: &AppState, request: &Request<axum::body::Body>) -> bool {
    if !matches!(*request.method(), Method::GET | Method::HEAD) {
        return false;
    }
    if !is_ticketed_media_path(request.uri().path()) {
        return false;
    }
    match ticket_from_query(request.uri().query().unwrap_or_default()) {
        Some(ticket) => state.media_tickets.validate(ticket),
        None => false,
    }
}

/// The exact route families a media ticket unlocks:
/// HEAD supports the same read-only routes for media availability checks.
///   GET /api/v1/projects/:project_id/files/*relative_path
///   GET /api/v1/projects/:project_id/training/datasets/:dataset_id/video-export
///   GET /api/v1/poses/preview/:job_id/:file_name
///   GET /api/v1/catalogs/:catalog_id/records/:record_id/{thumbnail,video}
/// Matched on the raw request path (same shape the router matches); the handlers
/// keep their own traversal/validity checks, the ticket only answers "is this
/// caller allowed", identically to a header-token caller on these routes.
pub(crate) fn is_ticketed_media_path(path: &str) -> bool {
    if let Some(rest) = path.strip_prefix("/api/v1/projects/") {
        let mut segments = rest.split('/');
        let has_project = segments.next().is_some_and(|s| !s.is_empty());
        return has_project
            && match segments.next() {
                Some("files") => segments.next().is_some_and(|s| !s.is_empty()),
                Some("long-video") => {
                    segments.next().is_some_and(|s| !s.is_empty())
                        && segments.next() == Some("preview")
                        && segments.next().is_none()
                }
                Some("training") => {
                    segments.next() == Some("datasets")
                        && segments.next().is_some_and(|s| !s.is_empty())
                        && segments.next() == Some("video-export")
                        && segments.next().is_none()
                }
                _ => false,
            };
    }
    if let Some(rest) = path.strip_prefix("/api/v1/poses/preview/") {
        return !rest.is_empty();
    }
    if let Some(rest) = path.strip_prefix("/api/v1/catalogs/") {
        let segments = rest.split('/').collect::<Vec<_>>();
        return segments.len() == 4
            && !segments[0].is_empty()
            && segments[1] == "records"
            && !segments[2].is_empty()
            && matches!(segments[3], "thumbnail" | "video");
    }
    false
}

/// Extract the raw `ticket` query-param value. Tickets are hex UUIDs, so no
/// percent-decoding is needed; a decoded-away match simply fails validation.
fn ticket_from_query(query: &str) -> Option<&str> {
    query
        .split('&')
        .find_map(|pair| pair.strip_prefix("ticket="))
        .filter(|value| !value.is_empty())
}

pub(crate) fn is_authorized(headers: &HeaderMap, settings: &Settings) -> bool {
    if settings.access_token.is_empty() {
        return true;
    }
    let candidate = token_digest(token_from_headers(headers).as_bytes());
    let expected = token_digest(settings.access_token.as_bytes());
    candidate.ct_eq(&expected).into()
}

fn token_from_headers(headers: &HeaderMap) -> String {
    if let Some(token) = headers
        .get("x-sceneworks-token")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return token.to_owned();
    }
    headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .and_then(|value| value.strip_prefix("Bearer "))
        .map(str::trim)
        .unwrap_or_default()
        .to_owned()
}

pub(crate) fn token_digest(token: &[u8]) -> [u8; 32] {
    Sha256::digest(token).into()
}

/// Single local-peer predicate for host-path operations. Callers supply their
/// existing typed refusal so model/checkpoint UI recovery contracts stay intact.
pub(crate) fn require_local_peer(
    peer: Option<SocketAddr>,
    rejection: impl FnOnce() -> ApiError,
) -> Result<(), ApiError> {
    if is_loopback_peer(peer) {
        Ok(())
    } else {
        Err(rejection())
    }
}

pub(crate) fn local_only(peer: Option<SocketAddr>) -> Result<(), ApiError> {
    require_local_peer(peer, || {
        ApiError::forbidden(
            "Host paths can only be selected from SceneWorks running on this machine",
        )
    })
}

fn validate_browser_request(
    request: &Request<axum::body::Body>,
    hosts: &[String],
    origins: &[String],
) -> Result<(), ApiError> {
    let path = request.uri().path();
    if !(path.starts_with("/api/") || path == "/mcp" || path.starts_with("/mcp/")) {
        return Ok(());
    }
    let headers = request.headers();
    let forbidden = || ApiError::forbidden("Request Host or Origin is not allowed");
    if headers.get_all(header::HOST).iter().count() > 1
        || headers.get_all(header::ORIGIN).iter().count() > 1
    {
        return Err(forbidden());
    }
    let authority = headers
        .get(header::HOST)
        .map(|h| h.to_str().ok())
        .unwrap_or_else(|| request.uri().authority().map(|a| a.as_str()));
    if let Some(host) = authority {
        if !sceneworks_mcp::forwarded_authority_is_allowed(host, hosts) {
            return Err(forbidden());
        }
    } else if headers.contains_key(header::HOST) || headers.contains_key(header::ORIGIN) {
        return Err(forbidden());
    }
    if let Some(origin) = headers.get(header::ORIGIN) {
        let origin = origin.to_str().map_err(|_| forbidden())?;
        if origins.iter().any(|allowed| allowed == origin) {
            return Ok(());
        }
        let uri: axum::http::Uri = origin.parse().map_err(|_| forbidden())?;
        if !matches!(uri.scheme_str(), Some("http" | "https"))
            || uri.path_and_query().is_some_and(|pq| pq.as_str() != "/")
        {
            return Err(forbidden());
        }
        let origin_authority = uri.authority().ok_or_else(forbidden)?;
        if !sceneworks_mcp::forwarded_authority_is_allowed(origin_authority.as_str(), hosts) {
            return Err(forbidden());
        }
        let request_authority: axum::http::uri::Authority = authority
            .ok_or_else(forbidden)?
            .parse()
            .map_err(|_| forbidden())?;
        let default_port = if uri.scheme_str() == Some("https") {
            443
        } else {
            80
        };
        if !origin_authority
            .host()
            .eq_ignore_ascii_case(request_authority.host())
            || origin_authority.port_u16().unwrap_or(default_port)
                != request_authority.port_u16().unwrap_or(default_port)
        {
            return Err(forbidden());
        }
    }
    Ok(())
}

/// Empty legacy bodies remain supported; any supplied media type must be JSON.
/// Non-empty bodies without a JSON media type are refused before decoding.
pub(crate) fn require_json_content_type(
    headers: &HeaderMap,
    has_body: bool,
) -> Result<(), ApiError> {
    let content_type = headers.get(header::CONTENT_TYPE);
    if !has_body && content_type.is_none() {
        return Ok(());
    }
    let valid = content_type
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|value| {
            let value = value.trim().to_ascii_lowercase();
            value == "application/json"
                || (value.starts_with("application/") && value.ends_with("+json"))
        });
    if valid {
        Ok(())
    } else {
        Err(ApiError {
            status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
            detail: "Content-Type must be application/json".into(),
            code: None,
            context: None,
        })
    }
}
