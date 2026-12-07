//! SSRF-safe, bounded public-URL byte fetcher shared by catalog materialization (API) and
//! catalog/dataset acquisition (worker).

use std::fmt;
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use reqwest::header;

use crate::display_util::format_bytes;
use crate::lora_url::{validate_lora_url_host, validate_public_ip};
use crate::network_policy::{DOWNLOAD_READ_TIMEOUT, HTTP_CONNECT_TIMEOUT};

/// Maximum redirect hops to follow on a source-URL fetch.
pub const MAX_SOURCE_URL_REDIRECTS: usize = 5;

#[derive(Debug)]
pub enum PublicSourceFetchError {
    Invalid(String),
    Io(std::io::Error),
    Http(reqwest::Error),
}

impl fmt::Display for PublicSourceFetchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(detail) => formatter.write_str(detail),
            Self::Io(error) => write!(formatter, "{error}"),
            Self::Http(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for PublicSourceFetchError {}

impl From<std::io::Error> for PublicSourceFetchError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<reqwest::Error> for PublicSourceFetchError {
    fn from(error: reqwest::Error) -> Self {
        Self::Http(error)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PublicSourceUrlFetchOptions {
    pub max_bytes: usize,
    pub connect_timeout: Duration,
    pub read_timeout: Duration,
    /// Total timeout for each redirect hop, including its response body.
    pub hop_timeout: Duration,
}

impl Default for PublicSourceUrlFetchOptions {
    fn default() -> Self {
        Self {
            max_bytes: 32 * 1024 * 1024,
            connect_timeout: HTTP_CONNECT_TIMEOUT,
            read_timeout: DOWNLOAD_READ_TIMEOUT,
            hop_timeout: Duration::from_secs(90),
        }
    }
}

fn redact_reqwest_source_url_error(context: &str, error: reqwest::Error) -> PublicSourceFetchError {
    PublicSourceFetchError::Invalid(format!("{context}: {}", error.without_url()))
}

pub async fn fetch_public_source_url_bytes(
    source_url: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, PublicSourceFetchError> {
    fetch_public_source_url_bytes_with_options(
        source_url,
        &PublicSourceUrlFetchOptions {
            max_bytes,
            ..PublicSourceUrlFetchOptions::default()
        },
    )
    .await
}

pub async fn fetch_public_source_url_bytes_with_options(
    source_url: &str,
    options: &PublicSourceUrlFetchOptions,
) -> Result<Vec<u8>, PublicSourceFetchError> {
    if options.max_bytes == 0
        || options.connect_timeout.is_zero()
        || options.read_timeout.is_zero()
        || options.hop_timeout.is_zero()
    {
        return Err(PublicSourceFetchError::Invalid(
            "dataset image fetch limits and timeouts must be positive".to_owned(),
        ));
    }
    let mut current = parse_public_dataset_url(source_url)?;
    let mut client = bounded_public_source_url_client(&current, options).await?;
    for _ in 0..=MAX_SOURCE_URL_REDIRECTS {
        let response = client
            .get(current.clone())
            .timeout(options.hop_timeout)
            .send()
            .await
            .map_err(|error| redact_reqwest_source_url_error("dataset image GET failed", error))?;
        if response.status().is_redirection() {
            let location = response
                .headers()
                .get(header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .ok_or_else(|| {
                    PublicSourceFetchError::Invalid(
                        "dataset image redirect was missing a Location header".to_owned(),
                    )
                })?;
            let next = current.join(location).map_err(|_| {
                PublicSourceFetchError::Invalid(
                    "dataset image redirect target was invalid".to_owned(),
                )
            })?;
            current = parse_public_dataset_url(next.as_str())?;
            client = bounded_public_source_url_client(&current, options).await?;
            continue;
        }
        let mut response = response
            .error_for_status()
            .map_err(|error| redact_reqwest_source_url_error("dataset image GET failed", error))?;
        return read_bounded_public_source_response(&mut response, options.max_bytes).await;
    }
    Err(PublicSourceFetchError::Invalid(
        "dataset image exceeded the redirect limit".to_owned(),
    ))
}

/// Parses an untrusted metadata-dataset image endpoint.
///
/// Unlike LoRA downloads, dataset URLs do not need a filesystem-safe final
/// filename: signed endpoints, percent-encoded object keys, and root/trailing
/// slash paths are valid. The network safety contract remains identical:
/// http(s) only, no credentials, a public host at parse time, followed by
/// public-IP DNS validation and address pinning before every request.
pub fn parse_public_dataset_url(source_url: &str) -> Result<reqwest::Url, PublicSourceFetchError> {
    let url = reqwest::Url::parse(source_url)
        .map_err(|_| PublicSourceFetchError::Invalid("dataset image URL was invalid".to_owned()))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(PublicSourceFetchError::Invalid(
            "dataset image URL must use http or https".to_owned(),
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(PublicSourceFetchError::Invalid(
            "dataset image URL must not contain credentials".to_owned(),
        ));
    }
    validate_lora_url_host(&url).map_err(|_| {
        PublicSourceFetchError::Invalid("dataset image URL host is not allowed".to_owned())
    })?;
    Ok(url)
}

pub async fn read_bounded_public_source_response(
    response: &mut reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, PublicSourceFetchError> {
    if response
        .content_length()
        .is_some_and(|length| length > max_bytes as u64)
    {
        return Err(PublicSourceFetchError::Invalid(format!(
            "dataset image exceeds the {} limit",
            format_bytes(max_bytes as u64)
        )));
    }
    let mut bytes = Vec::with_capacity(
        response
            .content_length()
            .and_then(|length| usize::try_from(length).ok())
            .unwrap_or(0)
            .min(max_bytes),
    );
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| redact_reqwest_source_url_error("dataset image body failed", error))?
    {
        if bytes.len().saturating_add(chunk.len()) > max_bytes {
            return Err(PublicSourceFetchError::Invalid(format!(
                "dataset image exceeds the {} limit",
                format_bytes(max_bytes as u64)
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

async fn bounded_public_source_url_client(
    url: &reqwest::Url,
    options: &PublicSourceUrlFetchOptions,
) -> Result<reqwest::Client, PublicSourceFetchError> {
    bounded_public_source_url_client_with_resolver(url, options, |host, port| async move {
        tokio::net::lookup_host((host.as_str(), port))
            .await
            .map(|addresses| addresses.collect())
    })
    .await
}

pub async fn bounded_public_source_url_client_with_resolver<F, Fut>(
    url: &reqwest::Url,
    options: &PublicSourceUrlFetchOptions,
    resolver: F,
) -> Result<reqwest::Client, PublicSourceFetchError>
where
    F: FnOnce(String, u16) -> Fut,
    Fut: Future<Output = std::io::Result<Vec<SocketAddr>>>,
{
    let addrs = bounded_source_url_addresses(url, options.connect_timeout, resolver).await?;
    build_public_source_url_client(url, &addrs, options)
}

pub async fn bounded_source_url_addresses<F, Fut>(
    url: &reqwest::Url,
    timeout: Duration,
    resolver: F,
) -> Result<Vec<SocketAddr>, PublicSourceFetchError>
where
    F: FnOnce(String, u16) -> Fut,
    Fut: Future<Output = std::io::Result<Vec<SocketAddr>>>,
{
    tokio::time::timeout(timeout, source_url_addresses(url, resolver))
        .await
        .map_err(|_| {
            PublicSourceFetchError::Invalid("source URL DNS resolution timed out".into())
        })?
}

async fn source_url_addresses<F, Fut>(
    url: &reqwest::Url,
    resolver: F,
) -> Result<Vec<SocketAddr>, PublicSourceFetchError>
where
    F: FnOnce(String, u16) -> Fut,
    Fut: Future<Output = std::io::Result<Vec<SocketAddr>>>,
{
    let Some(host) = url.host_str() else {
        return Err(PublicSourceFetchError::Invalid(
            "dataset image URL host is not allowed".to_owned(),
        ));
    };
    let port = url.port_or_known_default().unwrap_or(443);
    let addrs = if let Ok(address) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
        validate_public_ip(address)
            .map_err(|error| PublicSourceFetchError::Invalid(error.message().to_owned()))?;
        vec![SocketAddr::new(address, port)]
    } else {
        let mut resolved = Vec::new();
        for address in resolver(host.to_owned(), port).await? {
            validate_public_ip(address.ip())
                .map_err(|error| PublicSourceFetchError::Invalid(error.message().to_owned()))?;
            resolved.push(address);
        }
        if resolved.is_empty() {
            return Err(PublicSourceFetchError::Invalid(
                "dataset image URL host did not resolve".to_owned(),
            ));
        }
        resolved
    };
    Ok(addrs)
}

pub fn build_public_source_url_client(
    url: &reqwest::Url,
    addrs: &[SocketAddr],
    options: &PublicSourceUrlFetchOptions,
) -> Result<reqwest::Client, PublicSourceFetchError> {
    build_pinned_source_url_client(url, Some(addrs), options)
}

pub fn build_pinned_source_url_client(
    url: &reqwest::Url,
    addrs: Option<&[SocketAddr]>,
    options: &PublicSourceUrlFetchOptions,
) -> Result<reqwest::Client, PublicSourceFetchError> {
    let host = url.host_str().ok_or_else(|| {
        PublicSourceFetchError::Invalid("dataset image URL host is not allowed".to_owned())
    })?;
    let mut builder = reqwest::Client::builder()
        // A system HTTP(S)_PROXY would move DNS and connection control to the
        // proxy, bypassing the validated/pinned address set below.
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(options.connect_timeout)
        .read_timeout(options.read_timeout);
    if let Some(addrs) = addrs {
        builder = builder.resolve_to_addrs(host, addrs);
    }
    Ok(builder.build()?)
}
