//! Thin HTTP client over the existing `/api/v1/*` surface (epic 10231).
//!
//! Modeled on `crates/sceneworks-worker/src/api_client.rs`: every MCP tool call
//! becomes a plain authenticated HTTP request against the SceneWorks API — there
//! is deliberately NO direct path into the engine/DB from the MCP server, so the
//! tools inherit exactly the behavior (and fixes) of the routes the web UI uses.

use futures_util::StreamExt;
use serde_json::Value;

/// Connect timeout for every MCP tool's API call: bounds the TCP/TLS handshake so an
/// unreachable API can't hang the tool. Shared with worker and desktop transports
/// through the core network policy (sc-11149, F-179).
use sceneworks_core::network_policy::HTTP_CONNECT_TIMEOUT;

/// Total-request timeout for every MCP tool's API call: guarantees a hung upstream can
/// never hang the tool call forever (the "a stuck job can never hang the call"
/// contract). These are non-streaming requests with no large bodies (sc-11149).
use sceneworks_core::network_policy::CONTROL_REQUEST_TIMEOUT as HTTP_REQUEST_TIMEOUT;

/// How the MCP tools reach the SceneWorks API. `base_url` normally comes from
/// `SCENEWORKS_API_URL` (the same variable the Rust worker uses) and the token is
/// the API's own `SCENEWORKS_ACCESS_TOKEN` — sent as `X-SceneWorks-Token`, the
/// header `access_control` accepts.
#[derive(Clone)]
pub struct ApiClientConfig {
    pub base_url: String,
    pub access_token: Option<String>,
}

// Manual `Debug` that never prints the token (sc-10260): the config is a plausible
// argument to a future `tracing::debug!(?config)`, and this type is the one place
// the secret is held in the clear (the crate-internal `ApiClient` deliberately does
// not derive `Debug`). Presence — not value — is all a log needs.
impl std::fmt::Debug for ApiClientConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiClientConfig")
            .field("base_url", &self.base_url)
            .field(
                "access_token",
                match &self.access_token {
                    Some(_) => &"Some(<redacted>)",
                    None => &"None",
                },
            )
            .finish()
    }
}

#[derive(Clone)]
pub struct ApiClient {
    client: reqwest::Client,
    base_url: String,
    access_token: Option<String>,
}

#[derive(Debug)]
pub enum ApiClientError {
    /// Transport-level failure (connection refused, timeout, invalid body …).
    Http(reqwest::Error),
    /// The API answered with a non-2xx status; `detail` carries its body text.
    Api {
        status: reqwest::StatusCode,
        detail: String,
    },
}

impl std::fmt::Display for ApiClientError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Http(error) => write!(f, "SceneWorks API request failed: {error}"),
            Self::Api { status, detail } => {
                write!(f, "SceneWorks API returned {status}: {detail}")
            }
        }
    }
}

impl std::error::Error for ApiClientError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Http(error) => Some(error),
            Self::Api { .. } => None,
        }
    }
}

impl From<reqwest::Error> for ApiClientError {
    fn from(error: reqwest::Error) -> Self {
        Self::Http(error)
    }
}

impl ApiClient {
    pub fn new(config: ApiClientConfig) -> Self {
        Self {
            // Every MCP tool call is a non-streaming API request. A connect + total
            // timeout guarantees a hung upstream can never hang the tool call forever
            // (the tool's core "a stuck job can never hang the call" contract) —
            // reqwest's default is *no* timeout (sc-11149).
            client: reqwest::Client::builder()
                .connect_timeout(HTTP_CONNECT_TIMEOUT)
                .timeout(HTTP_REQUEST_TIMEOUT)
                .build()
                .expect("static API client config is always valid"),
            base_url: config.base_url.trim_end_matches('/').to_owned(),
            // An empty/whitespace token means auth is off — send no header, exactly
            // like the worker's `Settings::from_env` filter.
            access_token: config
                .access_token
                .map(|token| token.trim().to_owned())
                .filter(|token| !token.is_empty()),
        }
    }

    /// The normalized (no trailing slash) API base URL. `get_job_result` uses it
    /// to hand back absolute ticketed media URLs a remote client can fetch.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// GET `path` (an absolute `/api/v1/...` path) with optional query pairs and
    /// decode the JSON body. Empty query values are skipped so optional tool
    /// arguments don't turn into `?modelFamily=` noise.
    pub async fn get_json(
        &self,
        path: &str,
        query: &[(&str, Option<&str>)],
    ) -> Result<Value, ApiClientError> {
        let mut request = self.client.get(format!("{}{}", self.base_url, path));
        for (key, value) in query {
            if let Some(value) = value.map(str::trim).filter(|value| !value.is_empty()) {
                request = request.query(&[(*key, value)]);
            }
        }
        let response = self.send_checked(request).await?;
        Ok(response.json::<Value>().await?)
    }

    /// POST a JSON `body` to `path` and decode the JSON response. Used by the
    /// job-submitting tools (`POST /api/v1/image/jobs` → `JobSnapshot`).
    pub async fn post_json(&self, path: &str, body: &Value) -> Result<Value, ApiClientError> {
        let request = self
            .client
            .post(format!("{}{}", self.base_url, path))
            .json(body);
        let response = self.send_checked(request).await?;
        Ok(response.json::<Value>().await?)
    }

    /// PATCH a JSON `body` to `path` and decode the JSON response.
    pub async fn patch_json(&self, path: &str, body: &Value) -> Result<Value, ApiClientError> {
        let request = self
            .client
            .patch(format!("{}{}", self.base_url, path))
            .json(body);
        let response = self.send_checked(request).await?;
        Ok(response.json::<Value>().await?)
    }

    /// DELETE `path`; a 2xx (typically `204 No Content`) is success.
    pub async fn delete(&self, path: &str) -> Result<(), ApiClientError> {
        let request = self.client.delete(format!("{}{}", self.base_url, path));
        self.send_checked(request).await?;
        Ok(())
    }

    /// GET raw bytes from `path` without ever buffering more than `max_bytes`.
    /// `None` means the body exceeded the cap, whether declared by Content-Length or discovered
    /// while streaming. The response is dropped immediately in either case, aborting the download.
    pub async fn get_bytes_bounded(
        &self,
        path: &str,
        max_bytes: usize,
    ) -> Result<(Option<Vec<u8>>, Option<String>), ApiClientError> {
        let request = self.client.get(format!("{}{}", self.base_url, path));
        let response = self.send_checked(request).await?;
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(|value| value.split(';').next().unwrap_or("").trim().to_owned())
            .filter(|value| !value.is_empty());
        if response
            .content_length()
            .is_some_and(|length| length > max_bytes as u64)
        {
            return Ok((None, content_type));
        }

        let capacity = response.content_length().unwrap_or(0).min(max_bytes as u64) as usize;
        let mut bytes = Vec::with_capacity(capacity);
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if chunk.len() > max_bytes.saturating_sub(bytes.len()) {
                return Ok((None, content_type));
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok((Some(bytes), content_type))
    }

    /// Attach the auth header, send, and turn any non-2xx into
    /// [`ApiClientError::Api`] carrying the body text (never the token).
    async fn send_checked(
        &self,
        mut request: reqwest::RequestBuilder,
    ) -> Result<reqwest::Response, ApiClientError> {
        if let Some(token) = &self.access_token {
            request = request.header("X-SceneWorks-Token", token);
        }
        let response = request.send().await?;
        let status = response.status();
        if !status.is_success() {
            let detail = response
                .text()
                .await
                .unwrap_or_else(|_| "request failed".to_owned());
            return Err(ApiClientError::Api { status, detail });
        }
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_config_redacts_the_access_token() {
        let config = ApiClientConfig {
            base_url: "http://127.0.0.1:8000".to_owned(),
            access_token: Some("super-secret-token".to_owned()),
        };
        let rendered = format!("{config:?}");
        assert!(
            !rendered.contains("super-secret-token"),
            "Debug must never print the token: {rendered}"
        );
        assert!(rendered.contains("<redacted>"), "{rendered}");
        assert!(rendered.contains("http://127.0.0.1:8000"), "{rendered}");

        // Auth-off configs are distinguishable without leaking anything.
        let no_token = ApiClientConfig {
            base_url: "http://127.0.0.1:8000".to_owned(),
            access_token: None,
        };
        assert!(format!("{no_token:?}").contains("None"));
    }
}
