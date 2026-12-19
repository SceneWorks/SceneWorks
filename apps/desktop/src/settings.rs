//! Desktop settings surface (sc-1350): data directory, Hugging Face token (OS
//! keychain), detected GPU info, and a worker restart. Commands are invoked from
//! the React settings screen when running inside the Tauri shell.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use tauri::AppHandle;
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

use crate::setup::{
    default_data_dir, huggingface_home_selection, settings_file, shared_huggingface_home,
};

const KEYRING_SERVICE: &str = "SceneWorks";
/// Pre-migration account that held the single Hugging Face token. Retained only so
/// `delete_credential` can also clear it when the user removes Hugging Face — it is
/// never *read* on a startup/spawn path, because probing it unconditionally is an
/// unguarded keychain touch (and macOS prompt) on installs that have no token
/// recorded (sc-5891).
const HF_TOKEN_ACCOUNT: &str = "huggingface_token";
/// Host of the migrated Hugging Face credential.
const HF_HOST: &str = "huggingface.co";
/// Keychain account for the LAN remote-access password (epic 4484, story 1). The
/// password the user sets to gate LAN access is stored as a secret here — never in
/// `settings.json`, which holds only the `remote_password_set` boolean. Resolves to
/// macOS Keychain / Windows Credential Manager via the same `keyring::Entry` path as
/// the download credentials above. Read only when the user opts into LAN mode, so a
/// default (LAN-off) install never touches the keychain for it.
const REMOTE_PASSWORD_ACCOUNT: &str = "remote-access-password";
/// Suggested default LAN port the Settings UI pre-fills the first time remote access
/// is enabled (story 4). Kept here so the launcher and UI agree on the suggestion.
pub const DEFAULT_REMOTE_PORT: u16 = 8787;
/// Minimum LAN password length after surrounding whitespace is trimmed. This is
/// the native source of truth; [`RemoteAccessStatus`] exposes it to the Settings
/// UI so the webview does not carry an independent policy value.
pub const MIN_REMOTE_PASSWORD_LENGTH: usize = 12;
/// Versioned normalization/counting contract applied by both the desktop shell
/// and Settings UI. V1 trims exactly Unicode's `White_Space` property at the
/// boundary, then counts Unicode scalar values.
pub const REMOTE_PASSWORD_POLICY: &str = "unicode-white-space-scalar-count-v1";

/// How a stored credential is attached to a download request for its host.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CredentialScheme {
    /// `Authorization: Bearer <token>` — Hugging Face and most token APIs.
    #[default]
    Bearer,
    /// `?token=<token>` query parameter — e.g. Civit.ai download URLs.
    Query,
}

/// Non-secret metadata for a stored credential, persisted in `settings.json`. The
/// secret token itself lives in the OS keychain under account `cred:<host>`; this
/// list lets the UI enumerate hosts/labels without ever reading secrets back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CredentialMeta {
    /// Host the credential authenticates, lower-cased (e.g. `huggingface.co`).
    pub host: String,
    /// Human label shown in the UI (e.g. "Hugging Face").
    pub label: String,
    #[serde(default)]
    pub scheme: CredentialScheme,
}

/// What `list_credentials` returns: metadata plus whether the secret is actually
/// present in the keychain. Never includes the token itself.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CredentialStatus {
    host: String,
    label: String,
    scheme: CredentialScheme,
    present: bool,
}

fn cred_account(host: &str) -> String {
    format!("cred:{host}")
}

/// Normalize a user-entered host or URL to a bare lower-cased host (strip scheme
/// and any path) so `https://Civitai.com/foo` and `civitai.com` collapse to one
/// keychain account.
fn normalize_host(input: &str) -> String {
    input
        .trim()
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .split('/')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

/// Render credential-store failures for a Tauri command. Linux's Secret Service
/// errors are otherwise low-level D-Bus messages that do not tell a user how to
/// recover from a missing/locked daemon. Other platforms retain keyring's existing
/// error text so Keychain/Credential Manager behavior is unchanged.
fn credential_store_error_for_platform(
    platform: &str,
    action: &str,
    error: keyring::Error,
) -> String {
    let backend_unavailable = matches!(
        &error,
        keyring::Error::PlatformFailure(_) | keyring::Error::NoStorageAccess(_)
    );
    let detail = error.to_string();
    if platform == "linux" && backend_unavailable {
        format!(
            "Couldn't {action} the credential because Linux Secret Service is unavailable or \
             locked. Start and unlock GNOME Keyring or KWallet, make sure a D-Bus user session \
             is running, then try again. Details: {detail}"
        )
    } else {
        detail.to_owned()
    }
}

fn credential_store_error(action: &str, error: keyring::Error) -> String {
    credential_store_error_for_platform(host_platform(), action, error)
}

/// The token stored for `host`, from the OS keychain. `Ok(None)` means it is not
/// set; backend access failures stay distinct so command callers can surface them.
fn read_credential_secret_result(host: &str) -> Result<Option<String>, String> {
    let entry = keyring::Entry::new(KEYRING_SERVICE, &cred_account(host))
        .map_err(|error| credential_store_error("read", error))?;
    match entry.get_password() {
        Ok(token) => Ok({
            let token = token.trim().to_owned();
            (!token.is_empty()).then_some(token)
        }),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(error) => Err(credential_store_error("read", error)),
    }
}

/// Best-effort lookup for the lazy desktop credential bridge, whose protocol
/// represents unavailable secrets as absent. Eager Linux worker reads use the
/// fallible helpers below instead.
fn read_credential_secret(host: &str) -> Option<String> {
    read_credential_secret_result(host).ok().flatten()
}

/// Linux must retain secure-storage read failures so startup can surface them.
/// macOS/Windows keep their historical best-effort `Option` behavior.
fn credential_read_for_platform<T: Default>(
    platform: &str,
    read: Result<T, String>,
) -> Result<T, String> {
    match read {
        Err(error) if platform == "linux" => Err(error),
        Err(_) => Ok(T::default()),
        Ok(value) => Ok(value),
    }
}

/// Linux command callers must distinguish a missing secret from an unavailable
/// Secret Service daemon. macOS and Windows retain the existing listing behavior,
/// where an unreadable native entry is reported as not present.
fn credential_presence_for_platform(
    platform: &str,
    secret: Result<Option<String>, String>,
) -> Result<bool, String> {
    credential_read_for_platform(platform, secret).map(|secret| secret.is_some())
}

/// Insert a credential's metadata, or update label/scheme in place if its host is
/// already recorded.
fn upsert_credential_meta(settings: &mut AppSettings, meta: CredentialMeta) {
    if let Some(existing) = settings
        .credentials
        .iter_mut()
        .find(|entry| entry.host == meta.host)
    {
        existing.label = meta.label;
        existing.scheme = meta.scheme;
    } else {
        settings.credentials.push(meta);
    }
}

/// Drop a host's metadata. Returns whether anything was removed.
fn remove_credential_meta(settings: &mut AppSettings, host: &str) -> bool {
    let before = settings.credentials.len();
    settings.credentials.retain(|entry| entry.host != host);
    settings.credentials.len() != before
}

// Gates the eager-push HF read below; on macOS that path is replaced by the lazy
// credential socket (sc-5891), so this is only reached off macOS (and in tests).
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn hf_credential_recorded(settings: &AppSettings) -> bool {
    settings
        .credentials
        .iter()
        .any(|entry| entry.host == HF_HOST)
}

// NOTE (sc-5891): there used to be a startup `migrate_legacy_hf_token` here that
// moved the pre-host-keyed single token (`huggingface_token` account) into the
// `cred:huggingface.co` store. It had to probe the legacy keychain entry to do so,
// and the only signal that such a token might exist *is* the keychain itself — the
// pre-migration `settings.json` recorded nothing about it. That unconditional probe
// is exactly the unguarded keychain touch (and macOS password prompt) this story
// removes, so the startup auto-migration is gone: a fresh/no-token install must
// never touch the keychain. Any install that launched a build after the host-keyed
// store landed already auto-migrated (the migration was idempotent and ran at
// startup); the rare install that skipped every such build can re-add its Hugging
// Face token once in Settings.

#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppSettings {
    /// Override for the workspace data directory (projects, generated assets,
    /// imported/non-HF models, jobs.db); `None` uses the platform default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_dir: Option<String>,
    /// Hugging Face cache home (`HF_HOME`) for HF-downloaded model weights;
    /// `None` uses the platform shared cache (the XDG cache base on Linux).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_home: Option<String>,
    /// Set once the first-run splash storage step (sc-1473 Step 1) has run, so
    /// later launches skip straight to provisioning instead of re-prompting.
    #[serde(default)]
    pub storage_configured: bool,
    /// Set once the in-app setup wizard (sc-1473 Steps 2-3) has completed, so the
    /// studio shows directly. Cleared by `reset_setup` to re-run the wizard.
    #[serde(default)]
    pub setup_completed: bool,
    /// Non-secret metadata for stored service credentials (HF, Civit.ai, …). The
    /// secret token for each host lives in the OS keychain; this only records
    /// host/label/scheme so the UI can enumerate them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub credentials: Vec<CredentialMeta>,
    /// LAN remote-access master switch (epic 4484). OFF by default: the API sidecar
    /// binds loopback-only on a dynamic port exactly as before. When ON *and* a
    /// password is set, the launcher binds `0.0.0.0:<remote_port>` with the password
    /// as the API access token so other devices on the LAN can reach the host.
    #[serde(default)]
    pub remote_access_enabled: bool,
    /// Fixed port for LAN remote access. `None` until the user picks one; the UI
    /// pre-fills [`DEFAULT_REMOTE_PORT`] (8787) the first time remote access is
    /// enabled. Only consulted when `remote_access_enabled`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_port: Option<u16>,
    /// Whether a LAN password secret is recorded in the OS keychain. Non-secret
    /// metadata (the password itself never lands in `settings.json`); gates the
    /// keychain read so a no-password install never touches it (mirrors the HF
    /// `credentials` gate, sc-5891). LAN cannot be enabled while this is false.
    #[serde(default)]
    pub remote_password_set: bool,
    /// User-set GPU memory cap as a fraction (0.1–1.0) of total unified memory (epic 7819).
    /// `None` means no explicit user target. macOS keeps the existing fraction × total
    /// unified-memory byte request. CUDA MOSS training resolves the same fraction against
    /// its actual selected device's total VRAM, independent of host RAM and other GPUs.
    /// This is not an OS process quota or a promise that every CUDA job honors it.
    /// Always serialized (`null` = no target) so the settings response carries the shell's own
    /// default and the web never needs a fallback for it (SW-7032).
    #[serde(default)]
    pub gpu_memory_limit_fraction: Option<f32>,
    /// The user's `video2dlssnr` folder (SW-F396). Written only by `dlss5::choose_dlss5_folder`,
    /// after a native confirmation, and read only by the desktop shell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dlss5_dir: Option<String>,
    /// App-owned resolved-model hot-cache policy. Nested serde defaults preserve upgrades from
    /// settings files written before the cache existed. Disabled by default.
    #[serde(default)]
    pub resolved_cache: sceneworks_core::model_artifacts::resolved_cache::ResolvedCachePolicy,
}

fn settings_path() -> PathBuf {
    settings_file()
}

/// Normalize an editable storage override. `linux_absolute` is explicit so the
/// Linux rule is testable on Windows CI: Linux accepts only `/`-rooted paths,
/// while macOS/Windows retain their existing relative-path behavior.
pub(crate) fn storage_override_path(value: &str, linux_absolute: bool) -> Option<PathBuf> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = PathBuf::from(trimmed);
    if linux_absolute && !path.as_os_str().to_string_lossy().starts_with('/') {
        return None;
    }
    Some(path)
}

fn storage_override_input_for(
    name: &str,
    value: &str,
    linux_absolute: bool,
) -> Result<Option<String>, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    storage_override_path(trimmed, linux_absolute)
        .map(|_| Some(trimmed.to_owned()))
        .ok_or_else(|| format!("{name} must be an absolute path on Linux"))
}

/// The `HF_HOME` for a folder picked as the model cache. The app reads models from `<HF_HOME>/hub`,
/// so picking the `hub` folder itself means its parent; storing it as given would read `hub/hub`.
/// The decision is core's, shared with Settings → Model library so both pick the same library.
fn hf_home_from_picked_folder(picked: &str) -> String {
    sceneworks_core::model_artifacts::external_library::cache_home_for_picked_folder(Path::new(
        picked,
    ))
    .to_string_lossy()
    .into_owned()
}

fn storage_override_input(name: &str, value: &str) -> Result<Option<String>, String> {
    storage_override_input_for(name, value, cfg!(all(unix, not(target_os = "macos"))))
}

#[cfg(any(all(unix, not(target_os = "macos")), test))]
fn sanitize_storage_overrides(settings: &mut AppSettings, linux_absolute: bool) {
    let sanitize = |value: Option<String>| {
        value.and_then(|value| {
            storage_override_path(&value, linux_absolute)
                .map(|path| path.to_string_lossy().into_owned())
        })
    };
    settings.data_dir = sanitize(settings.data_dir.take());
    settings.hf_home = sanitize(settings.hf_home.take());
}

/// Startup readers can use defaults to keep the recovery UI available. Mutations and
/// IPC readers use the fallible path, so unreadable/corrupt files can never be reset.
pub fn load_settings() -> AppSettings {
    read_settings_at(&settings_path()).unwrap_or_else(|error| {
        tracing::error!(%error, "desktop settings unavailable; preserving recovery data");
        AppSettings::default()
    })
}

fn read_settings_at(path: &std::path::Path) -> Result<AppSettings, String> {
    let body = match std::fs::read(path) {
        Ok(body) => body,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(AppSettings::default()),
        Err(error) => return Err(format!("Cannot read settings at {}: {error}. The file has been preserved; restore it before saving settings.", path.display())),
    };
    let mut settings: AppSettings = serde_json::from_slice(&body).map_err(|error|
        format!("Settings at {} are corrupt: {error}. The original file has been preserved; restore or move it before saving settings.", path.display()))?;
    sanitize_resolved_cache_policy(&mut settings);
    #[cfg(all(unix, not(target_os = "macos")))]
    sanitize_storage_overrides(&mut settings, true);
    Ok(settings)
}

pub(crate) fn validate_settings_file() -> Result<(), String> {
    read_settings_at(&settings_path()).map(|_| ())
}

fn settings_update_lock_at(
    path: &std::path::Path,
) -> Result<sceneworks_core::file_lock::FileLock, String> {
    let parent = path.parent().ok_or("Settings path has no parent")?;
    std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    // Stable sidecar inode: locking settings.json itself would lose the lock on rename.
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path.with_extension("json.lock"))
        .map_err(|error| error.to_string())?;
    let guard =
        sceneworks_core::file_lock::FileLock::exclusive(file).map_err(|error| error.to_string())?;
    read_settings_at(path)?;
    Ok(guard)
}

fn settings_update_lock() -> Result<sceneworks_core::file_lock::FileLock, String> {
    settings_update_lock_at(&settings_path())
}

fn sanitize_resolved_cache_policy(settings: &mut AppSettings) {
    if let Err(error) = settings.resolved_cache.validate() {
        eprintln!("invalid persisted resolved-cache policy; disabling cache: {error}");
        settings.resolved_cache = Default::default();
    }
}

/// Persist settings through the shared durable filesystem writer.
fn atomic_write(path: &std::path::Path, body: &[u8]) -> Result<(), String> {
    sceneworks_core::fsutil::write_atomic(path, body).map_err(|error| error.to_string())
}

fn save_settings(settings: &AppSettings) -> Result<(), String> {
    read_settings_at(&settings_path())?;
    let body = serde_json::to_string_pretty(settings).map_err(|error| error.to_string())?;
    // Atomic (temp+rename) so a torn write never wipes the data-dir/HF-home overrides
    // + credential metadata (F-127, sc-8929).
    atomic_write(&settings_path(), body.as_bytes())
}

fn read_hf_token_with(
    settings: &AppSettings,
    read_secret: impl FnOnce(&str) -> Result<Option<String>, String>,
) -> Result<Option<String>, String> {
    if !hf_credential_recorded(settings) {
        return Ok(None);
    }
    read_secret(HF_HOST)
}

fn read_hf_token_result() -> Result<Option<String>, String> {
    read_hf_token_with(&load_settings(), read_credential_secret_result)
}

/// Read the Hugging Face token for keyring preflight, from the host-keyed
/// `huggingface.co` credential. Gated on the non-secret `settings.json` metadata
/// first: if no `huggingface.co` credential is recorded, returns `None` *without
/// constructing a `keyring::Entry` or calling `get_password()`*, so a no-token
/// install never touches the OS keychain (and never triggers a macOS password
/// prompt). The pre-migration `huggingface_token` fallback was removed for the same
/// reason — it probed the keychain unconditionally (sc-5891).
///
/// Used by the Linux keyring preflight. The desktop bridge serves actual worker
/// download credentials on demand.
pub fn read_hf_token() -> Result<Option<String>, String> {
    let result = credential_read_for_platform(host_platform(), read_hf_token_result());
    if cfg!(target_os = "linux") {
        result
    } else {
        // Preserve macOS/Windows's existing best-effort keychain behavior while
        // keeping one cross-platform return type so Linux's fallible contract is
        // type-checked by every desktop CI lane.
        Ok(result.unwrap_or_default())
    }
}

/// The recorded host identities allow desktop workers to request a credential on
/// demand. Reads settings metadata only, so an empty list causes no keychain access.
pub fn recorded_credential_hosts() -> Vec<String> {
    load_settings()
        .credentials
        .into_iter()
        .map(|meta| meta.host)
        .collect()
}

/// The secret token + scheme for a single recorded host, for the on-demand
/// credential socket to serve when a worker download actually needs it (sc-5891).
/// Gated on the non-secret `settings.json` metadata: if the host isn't recorded this
/// returns `None` without reading the keychain. This is the single lazy OS-secret
/// read used by the desktop API bridge on every platform.
pub fn resolve_credential_secret(host: &str) -> Option<(String, CredentialScheme)> {
    let host = host.trim().to_ascii_lowercase();
    let settings = load_settings();
    let meta = settings
        .credentials
        .iter()
        .find(|entry| entry.host == host)?;
    let token = read_credential_secret(&host)?;
    Some((token, meta.scheme))
}

fn credentials_env_json_with(
    platform: &str,
    settings: &AppSettings,
    read_secret: impl Fn(&str) -> Result<Option<String>, String>,
) -> Result<Option<String>, String> {
    let mut map = serde_json::Map::new();
    for meta in &settings.credentials {
        if let Some(token) = credential_read_for_platform(platform, read_secret(&meta.host))? {
            let scheme = match meta.scheme {
                CredentialScheme::Bearer => "bearer",
                CredentialScheme::Query => "query",
            };
            map.insert(
                meta.host.clone(),
                serde_json::json!({ "token": token, "scheme": scheme }),
            );
        }
    }
    if map.is_empty() {
        Ok(None)
    } else {
        serde_json::to_string(&serde_json::Value::Object(map))
            .map(Some)
            .map_err(|error| error.to_string())
    }
}

fn credentials_env_json_result() -> Result<Option<String>, String> {
    credentials_env_json_with(
        host_platform(),
        &load_settings(),
        read_credential_secret_result,
    )
}

/// Read the recorded credentials to retain Linux's fail-closed keyring preflight.
/// The returned JSON stays inside the desktop and is discarded by the preflight.
pub fn credentials_env_json() -> Result<Option<String>, String> {
    let result = credential_read_for_platform(host_platform(), credentials_env_json_result());
    if cfg!(target_os = "linux") {
        result
    } else {
        // See `read_hf_token`: non-Linux remains best-effort, but callers share
        // Linux's explicit `Result` signature and cannot accidentally discard it.
        Ok(result.unwrap_or_default())
    }
}

fn worker_credential_preflight_with(
    platform: &str,
    read_hf: impl FnOnce() -> Result<Option<String>, String>,
    read_all: impl FnOnce() -> Result<Option<String>, String>,
) -> Result<(), String> {
    if platform != "linux" {
        return Ok(());
    }
    let _ = credential_read_for_platform(platform, read_hf())?;
    let _ = credential_read_for_platform(platform, read_all())?;
    Ok(())
}

/// Fail Linux startup before spawning a worker whose recorded credentials cannot
/// be read. The setup screen renders this error and offers Retry after the user
/// starts/unlocks Secret Service. This is a no-op on macOS/Windows, preserving their
/// existing lazy/best-effort behavior without touching the native keychain.
pub fn validate_worker_credentials() -> Result<(), String> {
    worker_credential_preflight_with(host_platform(), read_hf_token, credentials_env_json)
}

// ---------------------------------------------------------------------------
// LAN remote-access (epic 4484, story 1)
// ---------------------------------------------------------------------------

/// Whether a LAN password is recorded, from the non-secret `settings.json`
/// metadata. The keychain gate for [`read_remote_password`]: a no-password install
/// must short-circuit here so it never constructs a `keyring::Entry` / prompts —
/// the same pattern as `hf_credential_recorded` (sc-5891).
fn remote_password_recorded(settings: &AppSettings) -> bool {
    settings.remote_password_set
}

/// Apply a password set/clear to the non-secret metadata. Pure (no keychain/disk)
/// so the metadata transitions — including the fail-closed disable on clear — are
/// unit-tested; the keychain write/delete is done by the set/clear wrappers around
/// this. Clearing the password also disables LAN remote access: with no password the
/// launcher must never bind non-loopback (epic 4484 security constraint, story 3).
fn mark_remote_password(settings: &mut AppSettings, present: bool) {
    settings.remote_password_set = present;
    if !present {
        settings.remote_access_enabled = false;
    }
}

/// The explicit Unicode `White_Space` set used by
/// [`REMOTE_PASSWORD_POLICY`]. Do not replace this with [`char::is_whitespace`]:
/// the named contract must not drift with the Rust toolchain, and JavaScript's
/// ambient `trim()` uses a different set (`U+0085`/`U+FEFF` discriminate them).
fn is_remote_password_boundary_whitespace(value: char) -> bool {
    matches!(
        value,
        '\u{0009}'..='\u{000D}'
            | '\u{0020}'
            | '\u{0085}'
            | '\u{00A0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{2028}'..='\u{2029}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}'
    )
}

/// Normalize a LAN password under [`REMOTE_PASSWORD_POLICY`]. Returning a slice
/// ensures the exact normalized value validated can also be persisted/submitted.
fn normalize_remote_password(password: &str) -> &str {
    password.trim_matches(is_remote_password_boundary_whitespace)
}

/// Validate and normalize a LAN remote-access password. Length is counted in
/// Unicode scalar values so the native command and the Settings UI can apply the
/// same user-visible rule without treating a multi-byte character as several.
pub(crate) fn validate_remote_password(password: &str) -> Result<&str, String> {
    let password = normalize_remote_password(password);
    if password.chars().count() < MIN_REMOTE_PASSWORD_LENGTH {
        return Err(format!(
            "Use a password with at least {MIN_REMOTE_PASSWORD_LENGTH} characters after normalizing surrounding whitespace."
        ));
    }
    Ok(password)
}

/// The LAN remote-access password from the OS keychain, used as the API access token
/// when the launcher binds non-loopback (story 2). Gated on the non-secret
/// `settings.json` metadata first: if no password is recorded, returns `None`
/// *without constructing a `keyring::Entry` or calling `get_password()`*, so a
/// LAN-off install never touches the OS keychain at launch (mirrors `read_hf_token`,
/// sc-5891). Empty/whitespace secrets are treated as absent.
pub fn read_remote_password() -> Option<String> {
    if !remote_password_recorded(&load_settings()) {
        return None;
    }
    keyring::Entry::new(KEYRING_SERVICE, REMOTE_PASSWORD_ACCOUNT)
        .ok()
        .and_then(|entry| entry.get_password().ok())
        .map(|secret| normalize_remote_password(&secret).to_owned())
        .filter(|secret| !secret.is_empty())
}

/// Store (or overwrite) the LAN password secret in the OS keychain and record the
/// `remote_password_set` metadata. The password is write-only — it is never read back
/// to the UI (only used as the sidecar access token). Rejects an empty password so a
/// LAN bind can never end up with an empty token (story 3 backstop).
pub fn set_remote_password(password: &str) -> Result<(), String> {
    let _settings_guard = settings_update_lock()?;
    let password = validate_remote_password(password)?;
    keyring::Entry::new(KEYRING_SERVICE, REMOTE_PASSWORD_ACCOUNT)
        .map_err(|error| error.to_string())?
        .set_password(password)
        .map_err(|error| error.to_string())?;
    let mut settings = load_settings();
    mark_remote_password(&mut settings, true);
    save_settings(&settings)
}

/// Remove the LAN password from the keychain and clear its metadata, which also
/// disables remote access (fail-closed: no password ⇒ no non-loopback bind). Safe to
/// call when no password is stored.
pub fn clear_remote_password() -> Result<(), String> {
    let _settings_guard = settings_update_lock()?;
    if let Ok(entry) = keyring::Entry::new(KEYRING_SERVICE, REMOTE_PASSWORD_ACCOUNT) {
        match entry.delete_credential() {
            Ok(()) | Err(keyring::Error::NoEntry) => {}
            Err(error) => return Err(error.to_string()),
        }
    }
    let mut settings = load_settings();
    mark_remote_password(&mut settings, false);
    save_settings(&settings)
}

/// Host OS the desktop shell is running on, so the Settings UI can show the
/// platform-correct firewall guidance (story 11): macOS firewall prompt vs Windows
/// Defender alert.
fn host_platform() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "macos"
    }
    #[cfg(target_os = "windows")]
    {
        "windows"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "linux"
    }
}

/// Snapshot of the LAN remote-access state for the Settings UI (story 4). Carries no
/// secret — only whether a password is set, plus the computed URL/candidates.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoteAccessStatus {
    /// Whether LAN remote access is enabled (takes effect on next launch).
    enabled: bool,
    /// Configured port, or the [`DEFAULT_REMOTE_PORT`] suggestion when unset, so the
    /// UI can pre-fill the input.
    port: u16,
    /// Whether a password secret is recorded (gates enabling; never the value).
    password_set: bool,
    /// Best-guess LAN IPv4 for the URL, or `None` if none could be determined.
    lan_address: Option<String>,
    /// All private LAN candidates (so the UI could offer a picker if the guess is off).
    lan_candidates: Vec<String>,
    /// `http://<lan_address>:<port>` when an address is known; `None` otherwise.
    url: Option<String>,
    /// The suggested default port, for the UI's initial value / reset.
    default_port: u16,
    /// Native minimum password length after applying [`REMOTE_PASSWORD_POLICY`].
    minimum_password_length: usize,
    /// Versioned normalization and scalar-counting contract implemented by the UI.
    password_policy: &'static str,
    /// Host OS (`macos`/`windows`/`linux`) for platform-conditional firewall copy.
    platform: &'static str,
}

/// Build the current remote-access snapshot from persisted settings + a fresh LAN
/// address probe. Never reads the password secret (only its `*_set` metadata).
fn remote_access_status() -> RemoteAccessStatus {
    let settings = load_settings();
    let port = settings.remote_port.unwrap_or(DEFAULT_REMOTE_PORT);
    let lan = crate::net::lan_addresses();
    let url = lan.primary.as_ref().map(|ip| format!("http://{ip}:{port}"));
    RemoteAccessStatus {
        enabled: settings.remote_access_enabled,
        port,
        password_set: settings.remote_password_set,
        lan_address: lan.primary,
        lan_candidates: lan.candidates,
        url,
        default_port: DEFAULT_REMOTE_PORT,
        minimum_password_length: MIN_REMOTE_PASSWORD_LENGTH,
        password_policy: REMOTE_PASSWORD_POLICY,
        platform: host_platform(),
    }
}

/// Current LAN remote-access status for the Settings screen (story 4).
#[tauri::command]
pub async fn get_remote_access() -> RemoteAccessStatus {
    tauri::async_runtime::spawn_blocking(get_remote_access_blocking)
        .await
        .expect("desktop command task panicked")
}

fn get_remote_access_blocking() -> RemoteAccessStatus {
    remote_access_status()
}

/// Whether a `set_remote_access(enabled, ..)` call is a deliberate LAN-exposure action that
/// warrants a native confirmation (sc-13610). Only *enabling* binds the API to the LAN and
/// widens the attack surface; *disabling* is fail-safe and never needs confirmation.
fn remote_access_change_needs_confirmation(enabled: bool) -> bool {
    enabled
}

/// Validate an enable/disable request without native UI or persistence. Enabling
/// checks the actual stored secret, not only the non-secret metadata flag, so a
/// legacy short, missing, or unreadable keychain value cannot authorize a LAN
/// bind. Disabling remains unconditional and fail-safe.
fn validate_remote_access_change(
    enabled: bool,
    port: u16,
    password_recorded: bool,
    stored_password: Option<&str>,
) -> Result<(), String> {
    if !enabled {
        return Ok(());
    }
    if !password_recorded {
        return Err("Set a password before enabling remote access.".to_owned());
    }
    let password = stored_password.ok_or_else(|| {
        format!(
            "The saved remote-access password is unavailable. Replace it in Settings with at least {MIN_REMOTE_PASSWORD_LENGTH} characters before enabling remote access."
        )
    })?;
    validate_remote_password(password).map_err(|_| {
        format!(
            "The saved remote-access password does not meet the {MIN_REMOTE_PASSWORD_LENGTH}-character minimum. Replace it in Settings before enabling remote access."
        )
    })?;
    if port < 1024 {
        return Err(
            "Choose a port between 1024 and 65535 — lower ports need administrator privileges."
                .to_owned(),
        );
    }
    Ok(())
}

/// Show a native OS confirmation for a deliberate remote-access admin action (sc-13610).
/// Returns `true` only when the user explicitly confirms. This is defense-in-depth against a
/// compromised/XSS'd webview: enabling LAN remote access and setting the LAN password are rare,
/// intentional actions, and this dialog is drawn by the OS — a script that has hijacked
/// `window.__TAURI__` on the loopback origin cannot forge, pre-answer, or dismiss it, so it
/// cannot silently bind the API to the LAN or plant a password it knows. `body` names the
/// specific action so the user can make an informed choice.
pub(crate) fn confirm_native_action(app: &AppHandle, title: &str, body: &str) -> bool {
    app.dialog()
        .message(body)
        .title(title)
        .kind(MessageDialogKind::Warning)
        .buttons(MessageDialogButtons::OkCancelCustom(
            "Continue".to_string(),
            "Cancel".to_string(),
        ))
        .blocking_show()
}

/// Storage mutations require the same native consent gate as LAN configuration.
fn confirm_storage_action_with(confirm: impl FnOnce() -> bool) -> Result<(), String> {
    if confirm() {
        Ok(())
    } else {
        Err("Storage change was declined.".to_owned())
    }
}

/// Apply the password-command ordering through injectable confirmation and
/// persistence seams. Validation is deliberately first so invalid input cannot
/// summon a native dialog or reach the keychain.
fn set_remote_access_password_with(
    password: &str,
    confirm: impl FnOnce() -> bool,
    persist: impl FnOnce(&str) -> Result<(), String>,
) -> Result<(), String> {
    let password = validate_remote_password(password)?;
    if !confirm() {
        return Err("Password was not changed — confirmation was declined.".to_owned());
    }
    persist(password)
}

/// Enable/disable LAN remote access and set the port (story 4). Fail-closed: enabling
/// is rejected unless a password is already set (mirrors the launcher guard, story 3),
/// and a privileged/low port the app can't bind is rejected up front rather than
/// bricking startup. The change takes effect on the next launch (sidecar relaunch).
///
/// Enabling additionally requires a native OS confirmation (sc-13610): binding the API to
/// the LAN is a deliberate admin action, and the native dialog is a defense-in-depth gate a
/// compromised webview cannot forge (unlike an in-page confirm). `async` so the blocking
/// dialog runs off the main thread (same pattern as `save_asset_as`).
#[tauri::command]
pub async fn set_remote_access(
    app: AppHandle,
    enabled: bool,
    port: u16,
) -> Result<RemoteAccessStatus, String> {
    tauri::async_runtime::spawn_blocking(move || set_remote_access_blocking(app, enabled, port))
        .await
        .expect("desktop command task panicked")
}

fn set_remote_access_blocking(
    app: AppHandle,
    enabled: bool,
    port: u16,
) -> Result<RemoteAccessStatus, String> {
    let _settings_guard = settings_update_lock()?;
    let mut settings = load_settings();
    let stored_password = (enabled && settings.remote_password_set)
        .then(read_remote_password)
        .flatten();
    validate_remote_access_change(
        enabled,
        port,
        settings.remote_password_set,
        stored_password.as_deref(),
    )?;
    if remote_access_change_needs_confirmation(enabled)
        && !confirm_native_action(
            &app,
            "Enable remote access?",
            "This binds SceneWorks to your local network so other devices can reach it \
             after the next restart. Continue only if you started this from Settings.",
        )
    {
        return Err("Remote access was not enabled — confirmation was declined.".to_owned());
    }
    settings.remote_access_enabled = enabled;
    // Persist a valid port choice even while disabled, so it's remembered for next time.
    if port >= 1024 {
        settings.remote_port = Some(port);
    }
    save_settings(&settings)?;
    Ok(remote_access_status())
}

/// Set/change the LAN password (story 4). Stored in the OS keychain; never echoed back.
///
/// Gated behind a native OS confirmation (sc-13610): the LAN password protects remote access,
/// and planting a known password is the first half of an XSS enable-remote-access chain, so
/// the same native, un-forgeable confirmation as `set_remote_access` guards it. `async` so the
/// blocking dialog runs off the main thread.
#[tauri::command]
pub async fn set_remote_access_password(
    app: AppHandle,
    password: String,
) -> Result<RemoteAccessStatus, String> {
    tauri::async_runtime::spawn_blocking(move || set_remote_access_password_blocking(app, password))
        .await
        .expect("desktop command task panicked")
}

fn set_remote_access_password_blocking(
    app: AppHandle,
    password: String,
) -> Result<RemoteAccessStatus, String> {
    set_remote_access_password_with(
        &password,
        || {
            confirm_native_action(
                &app,
                "Set remote-access password?",
                "This sets the password that protects LAN access to SceneWorks. Continue only if \
                 you started this from Settings.",
            )
        },
        set_remote_password,
    )?;
    Ok(remote_access_status())
}

/// Clear the LAN password, which also disables remote access (fail-closed, story 3).
#[tauri::command]
pub async fn clear_remote_access_password() -> Result<RemoteAccessStatus, String> {
    tauri::async_runtime::spawn_blocking(clear_remote_access_password_blocking)
        .await
        .expect("desktop command task panicked")
}

fn clear_remote_access_password_blocking() -> Result<RemoteAccessStatus, String> {
    clear_remote_password()?;
    Ok(remote_access_status())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    platform: String,
    devices: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    memory_kind: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    memory_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    unified_memory_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_memory_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wired_limit_mb: Option<u64>,
}

pub(crate) fn run_capture(program: &str, args: &[&str]) -> Option<String> {
    let mut command = Command::new(program);
    command.args(args);
    // Don't flash a console window when probing a CLI (e.g. nvidia-smi) from the GUI
    // app on Windows (F-127, sc-8929). CREATE_NO_WINDOW; mirrors `cuda_preflight` in
    // setup.rs. No-op / not applicable off Windows.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

#[tauri::command]
pub async fn get_app_settings() -> Result<AppSettings, String> {
    tauri::async_runtime::spawn_blocking(get_app_settings_blocking)
        .await
        .expect("desktop command task panicked")
}

fn get_app_settings_blocking() -> Result<AppSettings, String> {
    read_settings_at(&settings_path())
}

/// Floor for the user's GPU memory fraction — below this even small models can't load and the
/// worker would just OOM on every job, so the slider clamps here (epic 7819).
const MIN_GPU_MEMORY_FRACTION: f32 = 0.1;

static GPU_MEMORY_LIMIT_UPDATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Persist the existing global fraction and atomically update its live handoff.
/// macOS keeps its unified-memory byte form; CUDA MOSS training resolves the
/// fraction against its actual selected device. Changes apply to subsequent jobs.
/// `None` and 100% clear the request; the existing slider floor remains unchanged.
#[tauri::command]
pub async fn set_gpu_memory_limit(fraction: Option<f32>) -> Result<AppSettings, String> {
    tauri::async_runtime::spawn_blocking(move || set_gpu_memory_limit_blocking(fraction))
        .await
        .expect("desktop command task panicked")
}

fn set_gpu_memory_limit_blocking(fraction: Option<f32>) -> Result<AppSettings, String> {
    let _settings_guard = settings_update_lock()?;
    let _guard = GPU_MEMORY_LIMIT_UPDATE_LOCK
        .lock()
        .map_err(|_| "GPU memory settings update is unavailable".to_owned())?;
    set_gpu_memory_limit_using(
        fraction,
        load_settings(),
        save_settings,
        write_gpu_memory_limit_for,
    )
}

fn set_gpu_memory_limit_using(
    fraction: Option<f32>,
    mut settings: AppSettings,
    mut save: impl FnMut(&AppSettings) -> Result<(), String>,
    write_handoff: impl FnOnce(&AppSettings) -> Result<(), String>,
) -> Result<AppSettings, String> {
    let previous = settings.gpu_memory_limit_fraction;
    settings.gpu_memory_limit_fraction = match fraction {
        Some(value) if value.is_finite() && value < 1.0 => {
            Some(value.clamp(MIN_GPU_MEMORY_FRACTION, 0.99))
        }
        _ => None,
    };
    save(&settings)?;
    if let Err(error) = write_handoff(&settings) {
        settings.gpu_memory_limit_fraction = previous;
        if let Err(rollback) = save(&settings) {
            return Err(format!("GPU memory handoff failed: {error}; restoring the persisted setting also failed: {rollback}"));
        }
        return Err(format!("GPU memory target was not applied: {error}"));
    }
    Ok(settings)
}

/// Persist a validated resolved-model cache policy. The three process environments are captured
/// when the API/MLX/Candle sidecars start, so callers should present this as requiring restart.
#[tauri::command]
pub async fn set_resolved_cache_policy(
    policy: sceneworks_core::model_artifacts::resolved_cache::ResolvedCachePolicy,
) -> Result<AppSettings, String> {
    tauri::async_runtime::spawn_blocking(move || set_resolved_cache_policy_blocking(policy))
        .await
        .expect("desktop command task panicked")
}

fn set_resolved_cache_policy_blocking(
    policy: sceneworks_core::model_artifacts::resolved_cache::ResolvedCachePolicy,
) -> Result<AppSettings, String> {
    let _settings_guard = settings_update_lock()?;
    policy.validate().map_err(|error| error.to_string())?;
    let mut settings = load_settings();
    settings.resolved_cache = policy;
    save_settings(&settings)?;
    Ok(settings)
}

/// Initialize the handoff from durable settings when a native worker starts.
/// Serialize with slider updates so startup cannot overwrite a newer user request.
pub(crate) fn write_gpu_memory_limit_file() -> Result<(), String> {
    let _guard = GPU_MEMORY_LIMIT_UPDATE_LOCK
        .lock()
        .map_err(|_| "GPU memory settings update is unavailable".to_owned())?;
    let settings = load_settings();
    let path = sceneworks_core::app_paths::gpu_memory_limit_file(&crate::setup::config_dir());
    initialize_gpu_memory_limit_file_at(&path, &settings, write_gpu_memory_limit_for)
}

fn initialize_gpu_memory_limit_file_at(
    path: &std::path::Path,
    settings: &AppSettings,
    write_handoff: impl FnOnce(&AppSettings) -> Result<(), String>,
) -> Result<(), String> {
    if settings.gpu_memory_limit_fraction.is_some() {
        return write_handoff(settings);
    }
    // No persisted desktop fraction is not itself an explicit Off interaction.
    // Preserve an absent file (startup environment), or an existing explicit
    // request, including zero. Never repair corrupt/unknown input to unlimited.
    match std::fs::read_to_string(path) {
        Ok(raw) => sceneworks_core::app_paths::parse_gpu_memory_limit_request(&raw).map(|_| ()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("GPU memory handoff is unavailable: {error}")),
    }
}

fn write_gpu_memory_limit_for(settings: &AppSettings) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let body = unified_gpu_memory_limit_bytes(settings.gpu_memory_limit_fraction)?
        .unwrap_or(0)
        .to_string()
        .into_bytes();
    #[cfg(not(target_os = "macos"))]
    let body = gpu_memory_limit_handoff(settings.gpu_memory_limit_fraction, None, false)?;
    let path = sceneworks_core::app_paths::gpu_memory_limit_file(&crate::setup::config_dir());
    atomic_write(&path, &body)
}

fn gpu_memory_limit_handoff(
    fraction: Option<f32>,
    unified_total_bytes: Option<u64>,
    unified: bool,
) -> Result<Vec<u8>, String> {
    let Some(fraction) = fraction else {
        return Ok(b"0".to_vec());
    };
    if !fraction.is_finite() || !(MIN_GPU_MEMORY_FRACTION..1.0).contains(&fraction) {
        return Err(
            "Stored GPU memory target is invalid; choose a target from 10% to 100%.".to_owned(),
        );
    }
    if !unified {
        // No desktop maximum-VRAM conversion: each actual CUDA device resolves
        // this same global fraction in its own native admission domain.
        return serde_json::to_vec(&serde_json::json!({"fraction":fraction}))
            .map_err(|error| error.to_string());
    }
    let total = unified_total_bytes
        .filter(|total| *total > 0)
        .ok_or_else(|| {
            "Unified GPU memory is unavailable; the target was not applied.".to_owned()
        })?;
    // Preserve the existing macOS fraction-to-byte rounding policy.
    let bytes = (total as f64 * fraction as f64).round() as u64;
    if bytes == 0 {
        return Err("GPU memory target resolves to zero bytes; choose a larger target.".to_owned());
    }
    Ok(bytes.to_string().into_bytes())
}

/// Read the MLX worker's latest GPU memory telemetry for the Settings readout (epic 7819, sc-7825).
/// `None` when the worker hasn't published any yet, or on platforms/workers without MLX telemetry
/// (candle/CPU never write the file). Best-effort: a missing or unparseable file yields `None`.
#[tauri::command]
pub async fn get_gpu_telemetry() -> Option<sceneworks_core::app_paths::GpuMemoryTelemetry> {
    tauri::async_runtime::spawn_blocking(get_gpu_telemetry_blocking)
        .await
        .expect("desktop command task panicked")
}

fn get_gpu_telemetry_blocking() -> Option<sceneworks_core::app_paths::GpuMemoryTelemetry> {
    let path = sceneworks_core::app_paths::gpu_telemetry_file(&crate::setup::config_dir());
    let raw = std::fs::read_to_string(&path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// The existing macOS explicit byte cap. Missing device metadata is an error,
/// distinct from the user's explicit off request.
#[cfg(target_os = "macos")]
pub fn gpu_memory_limit_bytes() -> Result<Option<u64>, String> {
    unified_gpu_memory_limit_bytes(load_settings().gpu_memory_limit_fraction)
}

#[cfg(target_os = "macos")]
fn unified_gpu_memory_limit_bytes(fraction: Option<f32>) -> Result<Option<u64>, String> {
    if fraction.is_none() {
        return Ok(None);
    }
    let total =
        run_capture("sysctl", &["-n", "hw.memsize"]).and_then(|value| value.parse::<u64>().ok());
    let body = gpu_memory_limit_handoff(fraction, total, true)?;
    let bytes = std::str::from_utf8(&body)
        .map_err(|error| error.to_string())?
        .parse::<u64>()
        .map_err(|error| error.to_string())?;
    Ok(Some(bytes))
}

#[cfg(target_os = "macos")]
const MODEL_LIBRARY_FILESYSTEM_NOTICE: &str = "This volume does not support native macOS extended attributes. macOS may create hidden ._ companion files alongside your model files. SceneWorks ignores them; they are harmless and can reappear after deletion. APFS supports native extended attributes.";

/// Ask the volume, rather than guessing from a network filesystem's name. A FAT volume
/// may not report capability validity, so fall back to its known filesystem type.
#[cfg(target_os = "macos")]
fn model_library_filesystem_notice(path: &Path) -> Option<&'static str> {
    use nix::libc;
    use std::ffi::{CStr, CString};
    use std::os::unix::ffi::OsStrExt;

    let mut candidate = path;
    let path = loop {
        match candidate.canonicalize() {
            Ok(path) => break path,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                candidate = candidate.parent()?;
            }
            Err(_) => return None,
        }
    };
    let path = CString::new(path.as_os_str().as_bytes()).ok()?;
    #[repr(C)]
    struct VolumeCapabilities {
        length: u32,
        attributes: libc::vol_capabilities_attr_t,
    }
    // SAFETY: both structures contain only integers. Darwin fills the output buffer on success.
    let mut attributes: libc::attrlist = unsafe { std::mem::zeroed() };
    attributes.bitmapcount = libc::ATTR_BIT_MAP_COUNT;
    attributes.volattr = libc::ATTR_VOL_INFO | libc::ATTR_VOL_CAPABILITIES;
    let mut capability: VolumeCapabilities = unsafe { std::mem::zeroed() };
    let result = unsafe {
        libc::getattrlist(
            path.as_ptr(),
            (&mut attributes as *mut libc::attrlist).cast(),
            (&mut capability as *mut VolumeCapabilities).cast(),
            std::mem::size_of::<VolumeCapabilities>(),
            0,
        )
    };
    if result == 0 && capability.length as usize >= std::mem::size_of::<VolumeCapabilities>() {
        let index = libc::VOL_CAPABILITIES_INTERFACES;
        let xattr = libc::VOL_CAP_INT_EXTENDED_ATTR;
        if capability.attributes.valid[index] & xattr != 0 {
            return filesystem_notice_from_capability(
                Some(capability.attributes.capabilities[index] & xattr != 0),
                b"",
            );
        }
    }
    // SAFETY: statfs fills this integer/character structure on success, including a
    // null-terminated filesystem type name.
    let mut filesystem: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(path.as_ptr(), &mut filesystem) } != 0 {
        return None;
    }
    let name = unsafe { CStr::from_ptr(filesystem.f_fstypename.as_ptr()) };
    filesystem_notice_from_capability(None, name.to_bytes())
}

#[cfg(target_os = "macos")]
fn filesystem_notice_from_capability(
    native_xattrs: Option<bool>,
    filesystem_type: &[u8],
) -> Option<&'static str> {
    let lacks_native_xattrs = native_xattrs
        .map(|supported| !supported)
        .unwrap_or_else(|| matches!(filesystem_type, b"exfat" | b"msdos"));
    lacks_native_xattrs.then_some(MODEL_LIBRARY_FILESYSTEM_NOTICE)
}

#[cfg(not(target_os = "macos"))]
fn model_library_filesystem_notice(_path: &Path) -> Option<&'static str> {
    None
}

#[tauri::command]
pub async fn get_model_library_filesystem_notice(path: String) -> Option<&'static str> {
    tauri::async_runtime::spawn_blocking(move || {
        let path = storage_override_path(&path, false).unwrap_or_else(shared_huggingface_home);
        model_library_filesystem_notice(&path)
    })
    .await
    .ok()
    .flatten()
}

/// First-run storage state for the splash Step 1 + the in-app wizard gate. The
/// `*Default` fields let the splash pre-fill the pickers with the locations the
/// app would use today so a new user can just continue.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StorageSetup {
    data_dir: Option<String>,
    data_dir_default: String,
    hf_home: Option<String>,
    hf_home_default: String,
    /// The cache home the sidecars will actually receive at their next spawn — ambient `HF_HOME`
    /// first (e.g. `tauri dev`, a shell-profile export), then the persisted override, then the
    /// platform default. This is what Settings displays: the row exists to tell the user where
    /// SceneWorks is really reading from.
    hf_home_active: String,
    /// True when an ambient `HF_HOME` is what decides `hf_home_active`; the persisted override is
    /// then inert and Settings says so instead of offering a change that would not take effect.
    hf_home_from_environment: bool,
    hf_home_filesystem_notice: Option<&'static str>,
    storage_configured: bool,
    setup_completed: bool,
    gpu_setup_error: Option<String>,
}

#[tauri::command]
pub async fn get_storage_setup(app: AppHandle) -> Result<StorageSetup, String> {
    tauri::async_runtime::spawn_blocking(move || get_storage_setup_blocking(&app))
        .await
        .expect("desktop command task panicked")
}

fn get_storage_setup_blocking(app: &AppHandle) -> Result<StorageSetup, String> {
    let settings = read_settings_at(&settings_path())?;
    let (hf_home_active, hf_home_from_environment) = huggingface_home_selection();
    Ok(StorageSetup {
        data_dir: settings.data_dir,
        data_dir_default: default_data_dir().to_string_lossy().into_owned(),
        hf_home: settings.hf_home,
        hf_home_default: shared_huggingface_home().to_string_lossy().into_owned(),
        hf_home_active: hf_home_active.to_string_lossy().into_owned(),
        hf_home_from_environment,
        hf_home_filesystem_notice: model_library_filesystem_notice(&hf_home_active),
        storage_configured: settings.storage_configured,
        setup_completed: settings.setup_completed,
        gpu_setup_error: crate::setup::gpu_setup_error(app)
            .map(|error| format!("GPU features unavailable. {error}")),
    })
}

/// Persist the splash Step 1 storage choice and mark storage configured. Empty
/// strings clear the override (fall back to the platform default). This runs
/// before the API/worker are spawned, so the chosen paths take effect with no
/// restart.
#[tauri::command]
pub async fn save_storage_setup(
    app: AppHandle,
    data_dir: String,
    hf_home: String,
) -> Result<AppSettings, String> {
    tauri::async_runtime::spawn_blocking(move || {
        save_storage_setup_blocking(app, data_dir, hf_home)
    })
    .await
    .expect("desktop command task panicked")
}

fn save_storage_setup_blocking(
    app: AppHandle,
    data_dir: String,
    hf_home: String,
) -> Result<AppSettings, String> {
    let data_dir = storage_override_input("SceneWorks data directory", &data_dir)?;
    let hf_home = storage_override_input("Hugging Face cache directory", &hf_home)?
        .map(|hf_home| hf_home_from_picked_folder(&hf_home));
    let cache_home = hf_home
        .clone()
        .unwrap_or_else(|| shared_huggingface_home().to_string_lossy().into_owned());
    let mut body = format!("Workspace directory: {:?}\nModel cache home: {:?}\n\nThis changes where SceneWorks reads and writes files. Continue only if you started this change in SceneWorks.",
        data_dir.clone().unwrap_or_else(|| default_data_dir().to_string_lossy().into_owned()),
        cache_home);
    if let Some(notice) = model_library_filesystem_notice(Path::new(&cache_home)) {
        body.push_str("\n\n");
        body.push_str(notice);
    }
    confirm_storage_action_with(|| {
        confirm_native_action(&app, "Change SceneWorks storage?", &body)
    })?;
    let _settings_guard = settings_update_lock()?;
    let mut settings = load_settings();
    settings.data_dir = data_dir;
    settings.hf_home = hf_home;
    settings.storage_configured = true;
    save_settings(&settings)?;
    Ok(settings)
}

/// Mark the in-app setup wizard (Steps 2-3) complete so the studio shows on
/// subsequent loads.
#[tauri::command]
pub async fn complete_setup() -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(complete_setup_blocking)
        .await
        .expect("desktop command task panicked")
}

fn complete_setup_blocking() -> Result<(), String> {
    let _settings_guard = settings_update_lock()?;
    let mut settings = load_settings();
    settings.setup_completed = true;
    save_settings(&settings)
}

/// Clear the wizard-completed marker so the wizard re-runs (Settings → Re-run
/// setup wizard). Storage configuration is left in place — relocating the data
/// dir is a separate, restart-bound action handled by the data-directory control.
#[tauri::command]
pub async fn reset_setup() -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(reset_setup_blocking)
        .await
        .expect("desktop command task panicked")
}

fn reset_setup_blocking() -> Result<(), String> {
    let _settings_guard = settings_update_lock()?;
    let mut settings = load_settings();
    settings.setup_completed = false;
    save_settings(&settings)
}

/// Generic folder picker for the splash storage step (workspace + HF cache
/// pickers). Returns the chosen absolute path, or `None` if the dialog was
/// dismissed.
pub(crate) fn pick_folder(app: &AppHandle) -> Option<String> {
    app.dialog()
        .file()
        .blocking_pick_folder()
        .and_then(|file| file.into_path().ok())
        .map(|path| path.to_string_lossy().into_owned())
}

#[tauri::command]
pub async fn choose_folder(app: AppHandle) -> Option<String> {
    tauri::async_runtime::spawn_blocking(move || choose_folder_blocking(app))
        .await
        .expect("desktop command task panicked")
}

fn choose_folder_blocking(app: AppHandle) -> Option<String> {
    pick_folder(&app)
}

#[tauri::command]
pub async fn set_data_dir(app: AppHandle, path: String) -> Result<AppSettings, String> {
    tauri::async_runtime::spawn_blocking(move || set_data_dir_blocking(app, path))
        .await
        .expect("desktop command task panicked")
}

fn set_data_dir_blocking(app: AppHandle, path: String) -> Result<AppSettings, String> {
    let path = storage_override_input("SceneWorks data directory", &path)?;
    let selected = path
        .clone()
        .unwrap_or_else(|| default_data_dir().to_string_lossy().into_owned());
    let body = format!("Workspace directory: {selected:?}\n\nThis changes where SceneWorks reads and writes files. Continue only if you started this change in SceneWorks.");
    confirm_storage_action_with(|| {
        confirm_native_action(&app, "Change SceneWorks storage?", &body)
    })?;
    let _settings_guard = settings_update_lock()?;
    let mut settings = load_settings();
    settings.data_dir = path;
    save_settings(&settings)?;
    Ok(settings)
}

#[tauri::command]
pub async fn choose_data_dir(app: AppHandle) -> Option<String> {
    tauri::async_runtime::spawn_blocking(move || choose_data_dir_blocking(app))
        .await
        .expect("desktop command task panicked")
}

fn choose_data_dir_blocking(app: AppHandle) -> Option<String> {
    pick_folder(&app)
}

/// Save or forget the DLSS 5 tool folder. The caller has already asked the user.
pub(crate) fn set_dlss5_dir(folder: Option<String>) -> Result<(), String> {
    let _settings_guard = settings_update_lock()?;
    let mut settings = load_settings();
    settings.dlss5_dir = folder;
    save_settings(&settings)
}

/// Persist a relocated model library (sc-19709).
///
/// The API has already validated the chosen root and re-bound its durable identity; it returns the
/// exact `HF_HOME` that resolves to that library, and this is the ONE place it becomes durable.
/// Deliberately the same field, normalization and file as the first-run storage step — relocation
/// is a change to the existing library-path configuration, not a parallel setting. Like the data
/// directory, the sidecars receive it as spawn environment, so it applies on the next launch.
#[tauri::command]
pub async fn set_model_library(app: AppHandle, path: String) -> Result<AppSettings, String> {
    tauri::async_runtime::spawn_blocking(move || set_model_library_blocking(app, path))
        .await
        .expect("desktop command task panicked")
}

fn set_model_library_blocking(app: AppHandle, path: String) -> Result<AppSettings, String> {
    let path = model_library_override_for(&path, cfg!(all(unix, not(target_os = "macos"))))?;
    let mut body = format!("Model cache home: {path:?}\n\nThis changes where SceneWorks reads and writes model files. Continue only if you started this change in SceneWorks.");
    if let Some(notice) = model_library_filesystem_notice(Path::new(&path)) {
        body.push_str("\n\n");
        body.push_str(notice);
    }
    confirm_storage_action_with(|| {
        confirm_native_action(&app, "Change SceneWorks storage?", &body)
    })?;
    let _settings_guard = settings_update_lock()?;
    let mut settings = load_settings();
    settings.hf_home = Some(path);
    save_settings(&settings)?;
    Ok(settings)
}

/// The pure decision behind [`set_model_library`], with the Linux absolute-path rule as an explicit
/// argument so it is testable on every platform. Relocation always names a concrete folder, so —
/// unlike the first-run storage step — an empty value is a rejection rather than "use the default":
/// silently reverting to the platform default would leave the user pointed at a library that is not
/// the one they just chose.
fn model_library_override_for(path: &str, linux_absolute: bool) -> Result<String, String> {
    storage_override_input_for("Model library folder", path, linux_absolute)?
        .ok_or_else(|| "A model library folder is required.".to_owned())
}

#[tauri::command]
pub async fn reveal_in_os(path: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || reveal_in_os_blocking(path))
        .await
        .expect("desktop command task panicked")
}

fn reveal_in_os_blocking(path: String) -> Result<(), String> {
    let target = validate_reveal_target(&path)?;
    let result = if cfg!(target_os = "macos") {
        Command::new("open").arg("-R").arg(&target).status()
    } else if cfg!(target_os = "windows") {
        Command::new("explorer")
            .arg(format!("/select,{}", target.display()))
            .status()
    } else {
        let dir = target.parent().unwrap_or(&target);
        Command::new("xdg-open").arg(dir).status()
    };
    result.map(|_| ()).map_err(|error| error.to_string())
}

/// The app-managed roots a revealed/saved file must live inside: the SceneWorks data
/// directory (projects, generated assets) and the Hugging Face cache. Reads the user's
/// persisted overrides, falling back to the platform defaults. Canonicalized so the
/// `starts_with` containment check in [`path_within_roots`] compares real paths (and so
/// a symlinked root is resolved once here rather than per-check).
fn app_managed_roots() -> Vec<PathBuf> {
    let settings = load_settings();
    [
        data_dir_from_settings(&settings),
        settings
            .hf_home
            .as_deref()
            .map(PathBuf::from)
            .unwrap_or_else(shared_huggingface_home),
    ]
    .iter()
    .filter_map(|root| std::fs::canonicalize(root).ok())
    .collect()
}

/// Pure containment check: is `target` inside any of `roots`? Extracted so the guard's
/// core logic is unit-testable without touching real settings/disk (the canonicalized
/// inputs are supplied by the caller). Both sides are expected to be already
/// canonicalized so `starts_with` compares real, prefix-aligned components.
fn path_within_roots(target: &std::path::Path, roots: &[PathBuf]) -> bool {
    roots.iter().any(|root| target.starts_with(root))
}

/// Canonicalize `path` and confirm it lives inside an app-managed root (data dir or HF
/// cache). Shared by [`reveal_in_os`] and [`save_asset_as`] so both reject paths outside
/// the SceneWorks-managed trees identically — a save/reveal must never touch an arbitrary
/// file the frontend hands us. Returns the canonicalized path on success.
fn validate_reveal_target(path: &str) -> Result<PathBuf, String> {
    let target = path.trim();
    if target.is_empty() {
        return Err("A path is required.".to_owned());
    }
    let target = std::fs::canonicalize(target).map_err(|error| error.to_string())?;
    if path_within_roots(&target, &app_managed_roots()) {
        return Ok(target);
    }
    Err(
        "Can only reveal files inside the SceneWorks data directory or Hugging Face cache."
            .to_owned(),
    )
}

/// The resolved workspace data directory: the user's persisted override, or the platform
/// default. This is the root under which projects (and thus assets) live on disk; the
/// project registry (`<data_dir>/recent-projects.json`) maps a `projectId` to its
/// `.sceneworks` project directory, onto which a project-relative `file.path` joins.
pub(crate) fn resolved_data_dir() -> PathBuf {
    data_dir_from_settings(&load_settings())
}

fn data_dir_from_settings(settings: &AppSettings) -> PathBuf {
    settings
        .data_dir
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_else(default_data_dir)
}

/// Turn an asset's project-relative `file.path` (as carried by the frontend alongside its
/// `projectId`) into its absolute on-disk path (sc-8726). Assets are addressed in the API
/// as `/api/v1/projects/<id>/files/<relativePath>`; that route resolves through the shared
/// [`ProjectStore`](sceneworks_core::project_store::ProjectStore), which looks the project
/// up in the data-dir registry and joins the relative path onto its `.sceneworks`
/// directory — with the same traversal guard and canonicalization the API uses. We reuse
/// that exact resolver here (rather than re-deriving the layout) so reveal/save operate on
/// the real file the API would serve. Exposed as a command so the frontend (sc-8727) can
/// turn an asset into an absolute path to feed [`reveal_in_os`] / [`save_asset_as`].
#[tauri::command]
pub async fn resolve_asset_path(
    project_id: String,
    relative_path: String,
) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        resolve_asset_path_blocking(project_id, relative_path)
    })
    .await
    .expect("desktop command task panicked")
}

fn resolve_asset_path_blocking(
    project_id: String,
    relative_path: String,
) -> Result<String, String> {
    let store = sceneworks_core::project_store::ProjectStore::new(
        resolved_data_dir(),
        env!("CARGO_PKG_VERSION"),
    );
    let project_file = store
        .project_file(&project_id, &relative_path)
        .map_err(|error| error.to_string())?;
    Ok(project_file.path.to_string_lossy().into_owned())
}

/// Decide whether a caller-supplied `start_dir` should seed the native save dialog's
/// initial directory (sc-8737). Returns `Some(path)` only when the value is non-empty
/// (after trimming) AND names an existing directory on disk; otherwise `None`, so an
/// empty/missing/non-directory hint is skipped gracefully rather than erroring the save.
/// Extracted as a pure helper so the accept/reject decision is unit-testable without the
/// GUI dialog.
fn sanitized_start_dir(start_dir: Option<&str>) -> Option<PathBuf> {
    let trimmed = start_dir?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = PathBuf::from(trimmed);
    if path.is_dir() {
        Some(path)
    } else {
        None
    }
}

fn sanitized_export_filename(value: &str) -> String {
    let trimmed = value.trim();
    std::path::Path::new(trimmed)
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty() && *name != "." && *name != "..")
        .unwrap_or("SceneWorks-export.png")
        .to_owned()
}

/// Total export ceiling shared with the Image Editor's raster fallback (sc-15954).
/// The browser checks File.size before reading bytes, and the shell checks the
/// declaration before opening a staging file. Payloads then arrive in bounded
/// binary chunks; the ceiling and byte-exact export contract remain unchanged.
const MAX_EXPORT_BYTES: usize = 256 * 1024 * 1024;

// Export payloads are streamed into native staging files in <= 1 MiB raw IPC
// chunks. No command deserializes a JSON Vec<u8>, and the total is checked before
// allocating a file or requesting any bytes from the webview.
const MAX_EXPORT_CHUNK_BYTES: usize = 1024 * 1024;
const MAX_EXPORT_SESSIONS: usize = 4;
struct ExportSession {
    file: tempfile::NamedTempFile,
    destination: PathBuf,
    expected: usize,
    received: usize,
    updated: std::time::Instant,
}
static EXPORTS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<String, ExportSession>>,
> = std::sync::LazyLock::new(Default::default);

fn export_sessions(
) -> Result<std::sync::MutexGuard<'static, std::collections::HashMap<String, ExportSession>>, String>
{
    let mut sessions = EXPORTS
        .lock()
        .map_err(|_| "Export state is unavailable".to_owned())?;
    sessions.retain(|_, session| session.updated.elapsed() < std::time::Duration::from_secs(300));
    Ok(sessions)
}

fn validate_export_size(size: usize) -> Result<(), String> {
    if size == 0 {
        return Err("The exported file was empty.".to_owned());
    }
    if size > MAX_EXPORT_BYTES {
        return Err("The exported file exceeds the 256 MB desktop limit.".to_owned());
    }
    Ok(())
}

#[tauri::command]
pub async fn begin_image_export(
    app: AppHandle,
    suggested_filename: String,
    total_bytes: usize,
) -> Result<Option<String>, String> {
    validate_export_size(total_bytes)?;
    tauri::async_runtime::spawn_blocking(move || {
        let destination = app
            .dialog()
            .file()
            .set_file_name(sanitized_export_filename(&suggested_filename))
            .blocking_save_file()
            .and_then(|file| file.into_path().ok());
        let Some(destination) = destination else {
            return Ok(None);
        };
        let mut sessions = export_sessions()?;
        if sessions.len() >= MAX_EXPORT_SESSIONS {
            return Err("Too many exports are in progress.".to_owned());
        }
        let parent = destination
            .parent()
            .ok_or("Export destination has no parent")?;
        let file = tempfile::NamedTempFile::new_in(parent).map_err(|error| error.to_string())?;
        let id = uuid::Uuid::new_v4().to_string();
        sessions.insert(
            id.clone(),
            ExportSession {
                file,
                destination,
                expected: total_bytes,
                received: 0,
                updated: std::time::Instant::now(),
            },
        );
        Ok(Some(id))
    })
    .await
    .map_err(|error| error.to_string())?
}

fn append_export_chunk(id: &str, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    if bytes.is_empty() || bytes.len() > MAX_EXPORT_CHUNK_BYTES {
        return Err("Invalid export chunk size.".to_owned());
    }
    let mut sessions = export_sessions()?;
    let session = sessions.get_mut(id).ok_or("Export is missing or expired")?;
    if bytes.len() > session.expected.saturating_sub(session.received) {
        return Err("Export exceeds its declared size.".to_owned());
    }
    if let Err(error) = session.file.write_all(bytes) {
        sessions.remove(id);
        return Err(error.to_string());
    }
    session.received += bytes.len();
    session.updated = std::time::Instant::now();
    Ok(())
}

/// The payload must be raw binary. JSON arrays are rejected without Vec decoding.
#[tauri::command]
pub async fn save_image_export(request: tauri::ipc::Request<'_>) -> Result<(), String> {
    let tauri::ipc::InvokeBody::Raw(bytes) = request.body() else {
        return Err("Export chunks must use raw binary IPC.".to_owned());
    };
    if bytes.len() > MAX_EXPORT_CHUNK_BYTES {
        return Err("Invalid export chunk size.".to_owned());
    }
    let id = request
        .headers()
        .get("x-sceneworks-export-id")
        .and_then(|value| value.to_str().ok())
        .ok_or("Missing export ID")?
        .to_owned();
    // Only a bounded chunk is copied into the blocking I/O task.
    let bytes = bytes.clone();
    tauri::async_runtime::spawn_blocking(move || append_export_chunk(&id, &bytes))
        .await
        .map_err(|error| error.to_string())?
}

fn finish_export(id: &str) -> Result<String, String> {
    let session = export_sessions()?
        .remove(id)
        .ok_or("Export is missing or expired")?;
    if session.received != session.expected {
        return Err("Export is incomplete.".to_owned());
    }
    session
        .file
        .as_file()
        .sync_all()
        .map_err(|error| error.to_string())?;
    session
        .file
        .persist(&session.destination)
        .map_err(|error| error.to_string())?;
    sceneworks_core::fsutil::sync_parent_directory(&session.destination)
        .map_err(|error| error.to_string())?;
    Ok(session.destination.to_string_lossy().into_owned())
}

#[tauri::command]
pub async fn finish_image_export(export_id: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || finish_export(&export_id))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
pub async fn cancel_image_export(export_id: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        export_sessions()?.remove(&export_id);
        Ok(())
    })
    .await
    .map_err(|error| error.to_string())?
}

/// Save an asset file to a user-chosen destination (sc-8726). Opens the native "save as"
/// dialog pre-filled with `suggested_filename`, then copies the bytes from `source_path`
/// to the chosen destination. `source_path` must be an already-resolved absolute path
/// (see [`resolve_asset_path`]); it is validated to live inside an app-managed root by the
/// same guard as [`reveal_in_os`] so the frontend can't ask us to copy an arbitrary file
/// off disk. When `start_dir` names an existing directory the dialog opens there so the
/// user returns to their last-used save location (sc-8737); an empty/missing/non-existent
/// hint is ignored. Returns `Ok(None)` when the user cancels the dialog and `Ok(Some(dest))`
/// with the absolute destination path on success.
///
/// `without_workflow` (sc-15953) writes the copy with any embedded `sceneworks:workflow` chunk
/// excised, for a user who wants to share the image but not the recipe that made it. It is a
/// byte-level removal, not a re-encode — `copy_without_workflow_chunk` copies IHDR, every IDAT and
/// IEND through unchanged — so the saved file has the same pixels as the same compressed data, and
/// a source with nothing to strip goes through the same `std::fs::copy` the plain save uses. The
/// SOURCE asset is never touched: this is one copy written differently, not a cleanup pass.
#[tauri::command]
pub async fn save_asset_as(
    app: AppHandle,
    source_path: String,
    suggested_filename: String,
    start_dir: Option<String>,
    without_workflow: Option<bool>,
) -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        save_asset_as_blocking(
            app,
            source_path,
            suggested_filename,
            start_dir,
            without_workflow,
        )
    })
    .await
    .expect("desktop command task panicked")
}

fn save_asset_as_blocking(
    app: AppHandle,
    source_path: String,
    suggested_filename: String,
    start_dir: Option<String>,
    without_workflow: Option<bool>,
) -> Result<Option<String>, String> {
    // Guard the SOURCE before opening any dialog: only files inside the SceneWorks data
    // dir / HF cache may be copied out.
    let source = validate_reveal_target(&source_path)?;

    let suggested = suggested_filename.trim();
    let mut dialog = app.dialog().file();
    if !suggested.is_empty() {
        dialog = dialog.set_file_name(suggested);
    }
    if let Some(dir) = sanitized_start_dir(start_dir.as_deref()) {
        dialog = dialog.set_directory(dir);
    }
    let Some(destination) = dialog
        .blocking_save_file()
        .and_then(|file| file.into_path().ok())
    else {
        // User dismissed the save dialog.
        return Ok(None);
    };

    if without_workflow.unwrap_or(false) {
        sceneworks_core::workflow_png::copy_without_workflow_chunk(&source, &destination)
            .map_err(|error| error.to_string())?;
    } else {
        std::fs::copy(&source, &destination).map_err(|error| error.to_string())?;
    }
    Ok(Some(destination.to_string_lossy().into_owned()))
}

/// Enumerate stored credentials for the Settings screen: host, label, scheme, and
/// whether the secret is present in the keychain. Never returns the token itself.
#[tauri::command]
pub async fn list_credentials() -> Result<Vec<CredentialStatus>, String> {
    tauri::async_runtime::spawn_blocking(list_credentials_blocking)
        .await
        .expect("desktop command task panicked")
}

fn list_credentials_blocking() -> Result<Vec<CredentialStatus>, String> {
    load_settings()
        .credentials
        .into_iter()
        .map(|meta| {
            let present = credential_presence_for_platform(
                host_platform(),
                read_credential_secret_result(&meta.host),
            )?;
            Ok(CredentialStatus {
                host: meta.host,
                label: meta.label,
                scheme: meta.scheme,
                present,
            })
        })
        .collect()
}

/// Save (or overwrite) the token for a host in the OS keychain and record its
/// non-secret metadata. The token is write-only — it is never read back to the UI.
#[tauri::command]
pub async fn set_credential(
    app: AppHandle,
    host: String,
    label: String,
    scheme: CredentialScheme,
    token: String,
) -> Result<Vec<CredentialStatus>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        set_credential_blocking(app, host, label, scheme, token)
    })
    .await
    .expect("desktop command task panicked")
}

fn set_credential_blocking(
    app: AppHandle,
    host: String,
    label: String,
    scheme: CredentialScheme,
    token: String,
) -> Result<Vec<CredentialStatus>, String> {
    let _settings_guard = settings_update_lock()?;
    let host = normalize_host(&host);
    if host.is_empty() {
        return Err("A host is required (e.g. huggingface.co).".to_owned());
    }
    let token = token.trim();
    if token.is_empty() {
        return Err("A token is required; use Remove to clear a credential.".to_owned());
    }
    keyring::Entry::new(KEYRING_SERVICE, &cred_account(&host))
        .map_err(|error| credential_store_error("save", error))?
        .set_password(token)
        .map_err(|error| credential_store_error("save", error))?;
    let label = {
        let trimmed = label.trim();
        if trimmed.is_empty() {
            host.clone()
        } else {
            trimmed.to_owned()
        }
    };
    let mut settings = load_settings();
    upsert_credential_meta(
        &mut settings,
        CredentialMeta {
            host: host.clone(),
            label,
            scheme,
        },
    );
    save_settings(&settings)?;
    // Drop any cached secret for this host so the worker pulls the new token on its
    // next download without an app restart (sc-5891).
    crate::setup::invalidate_credential_cache(&app, &host);
    list_credentials_blocking()
}

/// Remove a host's credential from the keychain and drop its metadata.
#[tauri::command]
pub async fn delete_credential(
    app: AppHandle,
    host: String,
) -> Result<Vec<CredentialStatus>, String> {
    tauri::async_runtime::spawn_blocking(move || delete_credential_blocking(app, host))
        .await
        .expect("desktop command task panicked")
}

fn delete_credential_blocking(
    app: AppHandle,
    host: String,
) -> Result<Vec<CredentialStatus>, String> {
    let _settings_guard = settings_update_lock()?;
    let host = normalize_host(&host);
    if let Ok(entry) = keyring::Entry::new(KEYRING_SERVICE, &cred_account(&host)) {
        match entry.delete_credential() {
            Ok(()) | Err(keyring::Error::NoEntry) => {}
            Err(error) => return Err(credential_store_error("remove", error)),
        }
    }
    // Also clear the pre-migration HF account so removing HF can't be undone by a
    // later migration re-importing the legacy token.
    if host == HF_HOST {
        if let Ok(legacy) = keyring::Entry::new(KEYRING_SERVICE, HF_TOKEN_ACCOUNT) {
            let _ = legacy.delete_credential();
        }
    }
    let mut settings = load_settings();
    remove_credential_meta(&mut settings, &host);
    save_settings(&settings)?;
    // Drop the cached secret so a revoked credential stops being served by the
    // credential socket without an app restart (sc-5891).
    crate::setup::invalidate_credential_cache(&app, &host);
    list_credentials_blocking()
}

#[tauri::command]
pub async fn restart_worker(app: AppHandle) {
    tauri::async_runtime::spawn_blocking(move || restart_worker_blocking(app))
        .await
        .expect("desktop command task panicked")
}

fn restart_worker_blocking(app: AppHandle) {
    // Kill the current GPU worker child; its supervisor respawns it. macOS runs the MLX
    // worker; Windows runs the candle worker (the Python worker was retired off-Mac,
    // sc-5563). Shared with the remote REST restart (epic 4484 story 12).
    crate::setup::restart_gpu_worker(&app);
}

/// Relaunch the whole app so a spawn-environment setting takes effect (sc-19709).
///
/// The relocated model library reaches the API and GPU worker as `HF_HOME` at spawn, so it cannot
/// apply to the running sidecars. This is the "Restart now" the disclosure offers: the SAME
/// graceful teardown as quitting — SIGTERM then grace, never an immediate force-kill of a worker
/// that may be mid-render — followed by a relaunch. Idempotent: a second call while a teardown is
/// already running is a no-op, so a double click cannot start two.
#[tauri::command]
pub async fn restart_app(app: AppHandle) {
    tauri::async_runtime::spawn_blocking(move || restart_app_blocking(app))
        .await
        .expect("desktop command task panicked")
}

fn restart_app_blocking(app: AppHandle) {
    crate::setup::begin_restart(&app);
}

#[tauri::command]
pub async fn get_gpu_info() -> GpuInfo {
    tauri::async_runtime::spawn_blocking(get_gpu_info_blocking)
        .await
        .expect("desktop command task panicked")
}

fn get_gpu_info_blocking() -> GpuInfo {
    #[cfg(target_os = "macos")]
    {
        let mut devices = Vec::new();
        if let Some(profile) = run_capture("system_profiler", &["SPDisplaysDataType"]) {
            for line in profile.lines() {
                if let Some((_, model)) = line.trim().split_once("Chipset Model:") {
                    devices.push(model.trim().to_owned());
                }
            }
        }
        let unified_memory_mb = run_capture("sysctl", &["-n", "hw.memsize"])
            .and_then(|value| value.parse::<u64>().ok())
            .map(|bytes| bytes / (1024 * 1024));
        let wired_limit_mb = run_capture("sysctl", &["-n", "iogpu.wired_limit_mb"])
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|value| *value > 0);
        GpuInfo {
            platform: "macos".to_owned(),
            devices,
            memory_kind: unified_memory_mb.map(|_| "unified"),
            memory_mb: unified_memory_mb,
            unified_memory_mb,
            gpu_memory_mb: None,
            wired_limit_mb,
        }
    }
    #[cfg(target_os = "windows")]
    {
        let mut devices = Vec::new();
        let mut gpu_memory_mb = None;
        if let Some(output) = run_capture(
            "nvidia-smi",
            &[
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
        ) {
            for line in output.lines() {
                let parts: Vec<&str> = line.split(',').map(str::trim).collect();
                match parts.as_slice() {
                    [name, memory, ..] => {
                        devices.push(format!("{name} ({memory} MB)"));
                        if let Ok(value) = memory.parse::<u64>() {
                            gpu_memory_mb = Some(
                                gpu_memory_mb.map_or(value, |current: u64| current.max(value)),
                            );
                        }
                    }
                    [name] => devices.push((*name).to_owned()),
                    _ => {}
                }
            }
        }
        GpuInfo {
            platform: "windows".to_owned(),
            devices,
            memory_kind: gpu_memory_mb.map(|_| "dedicated"),
            memory_mb: gpu_memory_mb,
            unified_memory_mb: None,
            gpu_memory_mb,
            wired_limit_mb: None,
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let mut devices = Vec::new();
        let mut gpu_memory_mb = None;
        if let Some(output) = run_capture(
            "nvidia-smi",
            &[
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
        ) {
            for line in output.lines() {
                let parts: Vec<&str> = line.split(',').map(str::trim).collect();
                if let [name, memory, ..] = parts.as_slice() {
                    devices.push(format!("{name} ({memory} MB)"));
                    if let Ok(value) = memory.parse::<u64>() {
                        gpu_memory_mb =
                            Some(gpu_memory_mb.map_or(value, |current: u64| current.max(value)));
                    }
                }
            }
        }
        GpuInfo {
            platform: "linux".to_owned(),
            devices,
            memory_kind: gpu_memory_mb.map(|_| "dedicated"),
            memory_mb: gpu_memory_mb,
            unified_memory_mb: None,
            gpu_memory_mb,
            wired_limit_mb: None,
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "macos")]
    #[test]
    fn model_library_notice_respects_volume_xattr_capability_and_known_fat_fallback() {
        use super::filesystem_notice_from_capability as notice;
        assert!(notice(Some(true), b"smbfs").is_none());
        assert!(notice(Some(false), b"smbfs").is_some());
        assert!(notice(Some(false), b"nfs").is_some());
        assert!(notice(None, b"smbfs").is_none());
        assert!(notice(None, b"apfs").is_none());
        for filesystem in [b"exfat".as_slice(), b"msdos".as_slice()] {
            let warning = notice(None, filesystem).unwrap();
            assert!(warning.contains("._ companion files"));
            assert!(warning.contains("APFS"));
        }
    }

    /// SW-7032: the settings response always carries the GPU memory target, `null` when the user
    /// set none (including a settings file written before the key existed), so the web can show
    /// the served value instead of holding a default of its own.
    #[test]
    fn the_settings_response_always_carries_the_gpu_memory_target() {
        let served = serde_json::to_value(super::AppSettings::default()).unwrap();
        assert_eq!(
            served.get("gpuMemoryLimitFraction"),
            Some(&serde_json::Value::Null)
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        std::fs::write(&path, b"{}").unwrap();
        let legacy = serde_json::to_value(super::read_settings_at(&path).unwrap()).unwrap();
        assert_eq!(
            legacy.get("gpuMemoryLimitFraction"),
            Some(&serde_json::Value::Null)
        );
        let set = super::AppSettings {
            gpu_memory_limit_fraction: Some(0.5),
            ..Default::default()
        };
        assert_eq!(
            serde_json::to_value(set).unwrap()["gpuMemoryLimitFraction"],
            serde_json::json!(0.5)
        );
    }

    use super::*;

    #[test]
    fn memory_handoff_preserves_mac_total_bytes_and_defers_cuda_device_fraction() {
        use sceneworks_core::app_paths::{parse_gpu_memory_limit_request, GpuMemoryLimitRequest};
        let mac = gpu_memory_limit_handoff(Some(0.5), Some(1000), true).unwrap();
        assert_eq!(
            parse_gpu_memory_limit_request(std::str::from_utf8(&mac).unwrap()).unwrap(),
            GpuMemoryLimitRequest::Bytes(500)
        );
        let cuda = gpu_memory_limit_handoff(Some(0.5), None, false).unwrap();
        assert_eq!(
            parse_gpu_memory_limit_request(std::str::from_utf8(&cuda).unwrap()).unwrap(),
            GpuMemoryLimitRequest::Fraction(0.5)
        );
        assert_eq!(
            cuda,
            gpu_memory_limit_handoff(Some(0.5), Some(u64::MAX), false).unwrap(),
            "desktop max/host totals must not change a selected-device CUDA fraction"
        );
        assert_eq!(gpu_memory_limit_handoff(None, None, true).unwrap(), b"0");
        assert_eq!(gpu_memory_limit_handoff(None, None, false).unwrap(), b"0");
        assert!(gpu_memory_limit_handoff(Some(0.5), None, true).is_err());
        assert!(gpu_memory_limit_handoff(Some(0.5), Some(0), true).is_err());
        for fraction in [f32::NAN, f32::INFINITY, -0.5, 0.0, 0.01, 1.0] {
            assert!(gpu_memory_limit_handoff(Some(fraction), Some(1000), true).is_err());
            assert!(gpu_memory_limit_handoff(Some(fraction), None, false).is_err());
        }
        for fraction in [MIN_GPU_MEMORY_FRACTION, 0.99] {
            assert!(gpu_memory_limit_handoff(Some(fraction), Some(1000), true).is_ok());
            assert!(gpu_memory_limit_handoff(Some(fraction), None, false).is_ok());
        }
    }

    #[test]
    fn memory_startup_preserves_unset_environment_and_explicit_off_without_repairing_corruption() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("gpu_memory_limit");
        let settings = AppSettings::default();
        let writes = std::cell::Cell::new(0);
        initialize_gpu_memory_limit_file_at(&path, &settings, |_| {
            writes.set(writes.get() + 1);
            Ok(())
        })
        .unwrap();
        assert!(
            !path.exists(),
            "unset desktop preference must preserve startup environment semantics"
        );
        for raw in ["0", "64", r#"{"fraction":0.5}"#] {
            std::fs::write(&path, raw).unwrap();
            initialize_gpu_memory_limit_file_at(&path, &settings, |_| {
                writes.set(writes.get() + 1);
                Ok(())
            })
            .unwrap();
            assert_eq!(std::fs::read_to_string(&path).unwrap(), raw);
        }
        std::fs::write(&path, "corrupt").unwrap();
        assert!(initialize_gpu_memory_limit_file_at(&path, &settings, |_| {
            writes.set(writes.get() + 1);
            Ok(())
        })
        .is_err());
        assert_eq!(writes.get(), 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "corrupt");
        let configured = AppSettings {
            gpu_memory_limit_fraction: Some(0.5),
            ..AppSettings::default()
        };
        initialize_gpu_memory_limit_file_at(&path, &configured, |settings| {
            let body = gpu_memory_limit_handoff(settings.gpu_memory_limit_fraction, None, false)?;
            atomic_write(&path, &body)
        })
        .unwrap();
        assert_eq!(
            sceneworks_core::app_paths::parse_gpu_memory_limit_request(
                &std::fs::read_to_string(&path).unwrap()
            )
            .unwrap(),
            sceneworks_core::app_paths::GpuMemoryLimitRequest::Fraction(0.5)
        );
    }

    #[test]
    fn memory_setting_rpc_path_persists_and_rolls_back_if_live_handoff_fails() {
        let initial = AppSettings {
            gpu_memory_limit_fraction: Some(0.25),
            ..AppSettings::default()
        };
        let mut saves = Vec::new();
        let error = set_gpu_memory_limit_using(
            Some(0.5),
            initial,
            |settings| {
                saves.push(settings.gpu_memory_limit_fraction);
                Ok(())
            },
            |_| Err("fixture handoff write failed".to_owned()),
        )
        .err()
        .unwrap();
        assert!(error.contains("not applied"));
        assert_eq!(saves, [Some(0.5), Some(0.25)]);
        let mut saves = Vec::new();
        let updated = set_gpu_memory_limit_using(
            None,
            AppSettings::default(),
            |settings| {
                saves.push(settings.gpu_memory_limit_fraction);
                Ok(())
            },
            |settings| {
                assert_eq!(
                    gpu_memory_limit_handoff(settings.gpu_memory_limit_fraction, None, false)?,
                    b"0"
                );
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(updated.gpu_memory_limit_fraction, None);
        assert_eq!(saves, [None]);
    }

    #[test]
    fn linux_storage_inputs_require_absolute_paths() {
        assert_eq!(
            storage_override_input_for("data directory", " /srv/sceneworks ", true)
                .expect("absolute Linux path"),
            Some("/srv/sceneworks".to_owned())
        );
        assert_eq!(
            storage_override_input_for("data directory", "   ", true)
                .expect("empty clears override"),
            None
        );
        let data_error = storage_override_input_for("data directory", "relative/data", true)
            .expect_err("relative Linux data directory must be rejected");
        assert!(data_error.contains("absolute path on Linux"));
        let hf_error = storage_override_input_for("HF cache", "./huggingface", true)
            .expect_err("relative Linux HF cache must be rejected");
        assert!(hf_error.contains("absolute path on Linux"));
    }

    /// SW-7526: the first-run step stores the folder that CONTAINS `hub` as `HF_HOME`. A pick of
    /// the `hub` folder itself means its parent; anything else is stored as given.
    #[test]
    fn first_run_hf_home_maps_a_hub_pick_to_its_parent() {
        assert_eq!(
            hf_home_from_picked_folder("/Volumes/Models/huggingface/hub"),
            "/Volumes/Models/huggingface"
        );
        assert_eq!(
            hf_home_from_picked_folder("/Volumes/Models/huggingface/hub/"),
            "/Volumes/Models/huggingface"
        );
        assert_eq!(
            hf_home_from_picked_folder("/Volumes/Models/huggingface"),
            "/Volumes/Models/huggingface"
        );
        assert_eq!(
            hf_home_from_picked_folder("/Volumes/hubble"),
            "/Volumes/hubble"
        );
        // A bare `hub` has no parent to name, so it is kept rather than emptied.
        assert_eq!(hf_home_from_picked_folder("hub"), "hub");
        // A cache home that happens to be named `hub` holds its own `hub`, so it is kept.
        let temp = tempfile::tempdir().unwrap();
        let home_named_hub = temp.path().join("hub");
        std::fs::create_dir_all(home_named_hub.join("hub")).unwrap();
        let home_named_hub = home_named_hub.to_string_lossy().into_owned();
        assert_eq!(hf_home_from_picked_folder(&home_named_hub), home_named_hub);
    }

    /// sc-19709: relocating the model library writes the SAME `hf_home` override the first-run
    /// storage step writes, with the same normalization — but an empty choice is a rejection, not a
    /// silent revert to the platform default (the user just picked a specific library).
    #[test]
    fn relocating_the_model_library_normalizes_and_refuses_an_empty_choice() {
        assert_eq!(
            model_library_override_for(" /Volumes/Models/hf ", true).expect("absolute path"),
            "/Volumes/Models/hf".to_owned()
        );
        let empty = model_library_override_for("   ", false)
            .expect_err("an empty folder must not clear the override");
        assert!(empty.contains("required"), "{empty}");
        let relative = model_library_override_for("./models", true)
            .expect_err("relative Linux library root must be rejected");
        assert!(relative.contains("absolute path on Linux"), "{relative}");
    }

    #[test]
    fn non_linux_storage_inputs_preserve_relative_path_behavior() {
        assert_eq!(
            storage_override_input_for("data directory", " relative/data ", false)
                .expect("non-Linux relative path remains supported"),
            Some("relative/data".to_owned())
        );
        assert_eq!(
            storage_override_path("./huggingface", false),
            Some(PathBuf::from("./huggingface"))
        );
    }

    #[test]
    fn legacy_linux_settings_drop_relative_storage_overrides() {
        let mut settings = AppSettings {
            data_dir: Some("relative/data".to_owned()),
            hf_home: Some("./huggingface".to_owned()),
            ..AppSettings::default()
        };
        sanitize_storage_overrides(&mut settings, true);
        assert_eq!(settings.data_dir, None);
        assert_eq!(settings.hf_home, None);

        let mut mixed = AppSettings {
            data_dir: Some(" /srv/sceneworks ".to_owned()),
            hf_home: Some("relative-hf".to_owned()),
            ..AppSettings::default()
        };
        sanitize_storage_overrides(&mut mixed, true);
        assert_eq!(mixed.data_dir.as_deref(), Some("/srv/sceneworks"));
        assert_eq!(mixed.hf_home, None);

        let mut non_linux = AppSettings {
            data_dir: Some(" relative/data ".to_owned()),
            hf_home: Some(" ./huggingface ".to_owned()),
            ..AppSettings::default()
        };
        sanitize_storage_overrides(&mut non_linux, false);
        assert_eq!(non_linux.data_dir.as_deref(), Some("relative/data"));
        assert_eq!(non_linux.hf_home.as_deref(), Some("./huggingface"));
    }

    /// Frame one PNG chunk: `length | type | data | CRC`.
    ///
    /// The CRC is left as zeroes on purpose. This fixture exists to be walked by
    /// `workflow_chunk_spans`, which is a framing walk over lengths and types and never checks a
    /// CRC — computing real ones here would add a CRC-32 table to a test that would not be any
    /// stronger for it.
    fn framed_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut chunk = Vec::with_capacity(data.len() + 12);
        chunk.extend_from_slice(
            &u32::try_from(data.len())
                .expect("chunk fits u32")
                .to_be_bytes(),
        );
        chunk.extend_from_slice(kind);
        chunk.extend_from_slice(data);
        chunk.extend_from_slice(&[0, 0, 0, 0]);
        chunk
    }

    /// A PNG carrying exactly one `sceneworks:workflow` `iTXt` chunk between IHDR and IEND.
    fn png_with_workflow_chunk() -> Vec<u8> {
        let mut itxt = sceneworks_core::workflow_png::WORKFLOW_CHUNK_KEYWORD
            .as_bytes()
            .to_vec();
        // keyword NUL | compression flag | compression method | language NUL | translated NUL
        itxt.extend_from_slice(&[0, 0, 0, 0, 0]);
        itxt.extend_from_slice(br#"{"sceneworksWorkflow":"image"}"#);

        let mut bytes = vec![0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
        bytes.extend_from_slice(&framed_chunk(b"IHDR", &[0u8; 13]));
        bytes.extend_from_slice(&framed_chunk(b"iTXt", &itxt));
        bytes.extend_from_slice(&framed_chunk(b"IEND", &[]));
        bytes
    }

    /// sc-15954: the desktop save path writes the webview's bytes VERBATIM.
    ///
    /// The Image Editor's untouched-document download hands `exportEditorFile` the source PNG
    /// itself rather than a `canvas.toBlob` re-encode, so whatever the browser half writes
    /// through an object URL, this half has to write identically — that is the AC's "desktop path
    /// and browser object-URL path behave identically". Proven on a payload that actually carries
    /// a workflow chunk, and checked twice: byte equality (nothing was re-encoded, re-framed or
    /// truncated) and that the same walker the "Save a copy without the workflow" path uses still
    /// finds exactly one chunk in the file on disk.
    #[test]
    fn the_desktop_export_write_preserves_an_embedded_workflow_chunk() {
        use sceneworks_core::workflow_png::workflow_chunk_spans;

        let root_guard = scratch_dir("export");
        let root = root_guard.path();
        let destination = root.join("shot.png");
        let bytes = png_with_workflow_chunk();

        let id = uuid::Uuid::new_v4().to_string();
        EXPORTS.lock().unwrap().insert(
            id.clone(),
            ExportSession {
                file: tempfile::NamedTempFile::new_in(root).unwrap(),
                destination: destination.clone(),
                expected: bytes.len(),
                received: 0,
                updated: std::time::Instant::now(),
            },
        );
        for chunk in bytes.chunks(11) {
            append_export_chunk(&id, chunk).expect("append raw export bytes");
        }
        finish_export(&id).expect("publish export bytes");

        let written = std::fs::read(&destination).expect("read back the export");
        assert_eq!(
            written, bytes,
            "the desktop shell must not re-encode an export"
        );
        assert_eq!(
            workflow_chunk_spans(&written)
                .expect("the written PNG is still walkable")
                .len(),
            1,
            "the embedded workflow chunk must survive the desktop save path"
        );
    }

    /// sc-15954: the editor's mirror of [`MAX_EXPORT_BYTES`] is the same number.
    ///
    /// The mirror is what makes the ceiling a sentence instead of an error. The editor's untouched
    /// download hands this command the SOURCE FILE rather than a bounded canvas raster, so a large
    /// original can exceed it — and the editor decides that before the invoke, falling back to the
    /// raster and saying so in the pill beside the button. If the two numbers drift, the fallback
    /// fires at the wrong size in one direction or a user gets the raw "exceeds the 256 MB desktop
    /// limit" on a file that used to download fine in the other.
    #[test]
    fn the_desktop_export_ceiling_matches_the_editors_mirror_of_it() {
        let editor = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../apps/web/src/screens/imageEditor/export.js");
        let source = std::fs::read_to_string(&editor)
            .unwrap_or_else(|error| panic!("read {}: {error}", editor.display()));
        let declared = format!(
            "MAX_DESKTOP_EXPORT_BYTES = {} * 1024 * 1024;",
            MAX_EXPORT_BYTES / (1024 * 1024)
        );
        assert!(
            source.contains(&declared),
            "apps/web/src/screens/imageEditor/export.js must declare `export const {declared}` to match \
             this crate's MAX_EXPORT_BYTES; the editor decides BEFORE the invoke whether the \
             passthrough fits, so a drift is either a hard error on a file that used to download \
             or a needless fallback to the raster"
        );
    }

    /// A unique scratch directory that removes itself when the guard drops.
    ///
    /// This used to be hand-rolled off `temp_dir()` to avoid a `tempfile` dependency and
    /// was cleaned up by a trailing line in each test — which a panicking test skips,
    /// leaving exactly the failure's evidence behind forever (sc-17707). Callers hold the
    /// guard and read `.path()`.
    fn scratch_dir(tag: &str) -> tempfile::TempDir {
        tempfile::Builder::new()
            .prefix(&format!("sceneworks-desktop-test-{tag}-"))
            .tempdir()
            .expect("create scratch dir")
    }

    /// sc-8726: the source-path guard's containment core accepts a file inside an
    /// app-managed root and rejects one outside it. This is the pure half of
    /// `validate_reveal_target` (the canonicalization + settings read is the shell
    /// around it), so a save/reveal can never be pointed at an arbitrary file.
    #[test]
    fn path_within_roots_accepts_inside_and_rejects_outside() {
        let root_guard = scratch_dir("guard");
        let root = root_guard.path();
        let data_root = root.join("data");
        std::fs::create_dir_all(data_root.join("projects")).expect("data root");
        // Canonicalize both sides exactly as the guard does.
        let canonical_root = std::fs::canonicalize(&data_root).expect("canonical root");
        let inside = data_root.join("projects").join("asset.png");
        std::fs::write(&inside, b"x").expect("inside file");
        let inside = std::fs::canonicalize(&inside).expect("canonical inside");

        let outside = root.join("outside.png");
        std::fs::write(&outside, b"x").expect("outside file");
        let outside = std::fs::canonicalize(&outside).expect("canonical outside");

        let roots = vec![canonical_root];
        assert!(path_within_roots(&inside, &roots));
        assert!(!path_within_roots(&outside, &roots));
        // A root the target is not under is not sufficient.
        assert!(!path_within_roots(&inside, &[]));
    }

    /// sc-8726: `resolve_asset_path` turns a (projectId, project-relative file.path)
    /// into the correct absolute on-disk path by delegating to the same `ProjectStore`
    /// resolver the API's `/projects/<id>/files/<path>` route uses. Drives that resolver
    /// against a real temp data dir + created project to prove the layout is right (the
    /// command only adds the `resolved_data_dir()` wiring around this call).
    #[test]
    fn project_store_resolves_relative_asset_to_absolute_disk_path() {
        use sceneworks_core::project_store::ProjectStore;

        let root_guard = scratch_dir("resolve");
        let root = root_guard.path();
        let data_dir = root.join("data");
        let store = ProjectStore::new(&data_dir, "test-version");
        let project = store.create_project("Resolver").expect("project creates");

        // Materialize an asset inside the project's `.sceneworks` dir at a known
        // relative path, mirroring how the worker writes generated assets.
        let project_path = store
            .list_projects()
            .expect("list projects")
            .into_iter()
            .find(|p| p.id == project.id)
            .map(|p| PathBuf::from(p.path))
            .expect("project path");
        let relative = "assets/images/shot.png";
        let asset_path = project_path.join(relative);
        std::fs::create_dir_all(asset_path.parent().unwrap()).expect("asset dir");
        std::fs::write(&asset_path, b"png-bytes").expect("write asset");

        let resolved = store
            .project_file(&project.id, relative)
            .expect("resolve asset");
        let expected = std::fs::canonicalize(&asset_path).expect("canonical asset");
        assert_eq!(resolved.path, expected);
    }

    /// sc-8753: the asset Save As / Reveal commands are invoked from the API-served UI
    /// at the remote (`http://127.0.0.1:*`) origin, so each must be granted an
    /// `allow-<kebab-command>` permission in `capabilities/default.json` or the Tauri
    /// ACL silently rejects the invoke in the real app (the unit tests mock `invoke`, so
    /// they can't catch a missing grant). Guards against future command↔ACL drift for
    /// the asset commands specifically: `resolve_asset_path` (Reveal + Save As both call
    /// it first) and `save_asset_as`.
    #[test]
    fn asset_commands_are_granted_in_the_remote_capability() {
        let capability = include_str!("../capabilities/default.json");
        let manifest: serde_json::Value =
            serde_json::from_str(capability).expect("capabilities/default.json parses");
        let permissions = manifest["permissions"]
            .as_array()
            .expect("permissions is an array")
            .iter()
            .filter_map(|value| value.as_str())
            .collect::<Vec<_>>();
        for permission in [
            "allow-resolve-asset-path",
            "allow-save-asset-as",
            "allow-save-image-export",
        ] {
            assert!(
                permissions.contains(&permission),
                "capabilities/default.json is missing `{permission}` — the command would \
                 be rejected by the ACL at the remote UI origin"
            );
        }
    }

    /// sc-8756: the GPU memory cap + telemetry commands (epic 7819) are invoked from the
    /// same API-served UI at the remote (`http://127.0.0.1:*`) origin as the asset commands
    /// above, so each likewise needs an `allow-<kebab-command>` grant in
    /// `capabilities/default.json` or the Tauri ACL silently rejects the invoke in the
    /// packaged app — the GPU memory slider and live telemetry readout in Settings would
    /// fail at runtime (the unit tests mock `invoke`, so they can't catch a missing grant).
    /// Same command↔ACL drift bug family as sc-8753.
    #[test]
    fn gpu_settings_commands_are_granted_in_the_remote_capability() {
        let capability = include_str!("../capabilities/default.json");
        let manifest: serde_json::Value =
            serde_json::from_str(capability).expect("capabilities/default.json parses");
        let permissions = manifest["permissions"]
            .as_array()
            .expect("permissions is an array")
            .iter()
            .filter_map(|value| value.as_str())
            .collect::<Vec<_>>();
        for permission in ["allow-set-gpu-memory-limit", "allow-get-gpu-telemetry"] {
            assert!(
                permissions.contains(&permission),
                "capabilities/default.json is missing `{permission}` — the command would \
                 be rejected by the ACL at the remote UI origin"
            );
        }
    }

    /// sc-8737: the save dialog's initial-directory hint is applied only when it names
    /// an existing directory; empty/whitespace, missing, and non-directory paths are all
    /// skipped (returning `None`) so a stale/bad hint never errors the save — it just
    /// falls back to the OS default location.
    #[test]
    fn start_dir_applied_only_for_existing_directory() {
        // None / empty / whitespace → skipped.
        assert_eq!(sanitized_start_dir(None), None);
        assert_eq!(sanitized_start_dir(Some("")), None);
        assert_eq!(sanitized_start_dir(Some("   ")), None);

        let root_guard = scratch_dir("startdir");
        let root = root_guard.path();
        // A path that doesn't exist → skipped.
        let missing = root.join("does-not-exist");
        assert_eq!(sanitized_start_dir(Some(&missing.to_string_lossy())), None);

        // A file (not a directory) → skipped.
        let file = root.join("a-file.png");
        std::fs::write(&file, b"x").expect("write file");
        assert_eq!(sanitized_start_dir(Some(&file.to_string_lossy())), None);

        // An existing directory → applied (trimmed).
        let dir = root.join("saved-here");
        std::fs::create_dir_all(&dir).expect("create dir");
        let padded = format!("  {}  ", dir.to_string_lossy());
        assert_eq!(sanitized_start_dir(Some(&padded)), Some(dir.clone()));
    }

    #[test]
    fn export_filename_cannot_escape_the_save_dialog_name() {
        assert_eq!(sanitized_export_filename("shot.png"), "shot.png");
        assert_eq!(
            sanitized_export_filename("../../outside.png"),
            "outside.png"
        );
        assert_eq!(sanitized_export_filename("   "), "SceneWorks-export.png");
    }

    /// sc-8929 (F-127): the settings writer is atomic — the final file holds exactly
    /// the new bytes, an existing file is replaced rather than truncated-then-written,
    /// and no `.json.tmp` scratch file is left behind on success.
    #[test]
    fn atomic_write_replaces_file_and_leaves_no_temp() {
        let root_guard = scratch_dir("atomic");
        let root = root_guard.path();
        let path = root.join("settings.json");

        // Seed an existing file so we prove replace-in-place (not append/truncate).
        std::fs::write(&path, b"{\"old\":true}").expect("seed old");
        atomic_write(&path, b"{\"new\":1}").expect("atomic write");
        assert_eq!(std::fs::read(&path).expect("read back"), b"{\"new\":1}");

        assert_eq!(
            std::fs::read_dir(root).expect("entries").count(),
            1,
            "only the published settings file may remain"
        );

        // A round-trip of real settings through save-shaped bytes stays valid JSON.
        let settings = AppSettings {
            data_dir: Some("/tmp/data".to_owned()),
            ..AppSettings::default()
        };
        let body = serde_json::to_string_pretty(&settings).unwrap();
        atomic_write(&path, body.as_bytes()).expect("atomic write settings");
        let back: AppSettings =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).expect("parse back");
        assert_eq!(back.data_dir.as_deref(), Some("/tmp/data"));
    }

    #[test]
    fn normalizes_hosts_and_urls() {
        assert_eq!(normalize_host("  HuggingFace.co "), "huggingface.co");
        assert_eq!(
            normalize_host("https://Civitai.com/api/models"),
            "civitai.com"
        );
        assert_eq!(normalize_host("http://example.com"), "example.com");
        assert_eq!(normalize_host(""), "");
    }

    #[test]
    fn upsert_inserts_then_updates_in_place() {
        let mut settings = AppSettings::default();
        upsert_credential_meta(
            &mut settings,
            CredentialMeta {
                host: "civitai.com".to_owned(),
                label: "Civit".to_owned(),
                scheme: CredentialScheme::Query,
            },
        );
        assert_eq!(settings.credentials.len(), 1);
        // The same host updates label/scheme in place rather than appending.
        upsert_credential_meta(
            &mut settings,
            CredentialMeta {
                host: "civitai.com".to_owned(),
                label: "Civit.ai".to_owned(),
                scheme: CredentialScheme::Bearer,
            },
        );
        assert_eq!(settings.credentials.len(), 1);
        assert_eq!(settings.credentials[0].label, "Civit.ai");
        assert_eq!(settings.credentials[0].scheme, CredentialScheme::Bearer);
    }

    #[test]
    fn remove_reports_whether_anything_changed() {
        let mut settings = AppSettings::default();
        upsert_credential_meta(
            &mut settings,
            CredentialMeta {
                host: HF_HOST.to_owned(),
                label: "Hugging Face".to_owned(),
                scheme: CredentialScheme::Bearer,
            },
        );
        assert!(hf_credential_recorded(&settings));
        assert!(remove_credential_meta(&mut settings, HF_HOST));
        assert!(!hf_credential_recorded(&settings));
        assert!(settings.credentials.is_empty());
        // Removing a host that isn't recorded is a no-op.
        assert!(!remove_credential_meta(&mut settings, HF_HOST));
    }

    /// sc-5891: the spawn-time credential gate must short-circuit on the non-secret
    /// metadata before any `keyring::Entry`/`get_password()` is constructed, so a
    /// no-credential install never touches the OS keychain. `hf_credential_recorded`
    /// is that gate for `read_hf_token`; an empty `credentials` list is likewise the
    /// gate for `credentials_env_json` (its fallible resolver loop never runs). This
    /// headless test asserts the gate predicate without
    /// touching the keychain (which `read_hf_token` itself would, once past the gate).
    #[test]
    fn no_recorded_credential_means_no_keychain_gate() {
        let settings = AppSettings::default();
        assert!(!hf_credential_recorded(&settings));
        assert!(settings.credentials.is_empty());
        assert_eq!(
            read_hf_token_with(&settings, |_| panic!("must not touch keyring")),
            Ok(None)
        );
        for platform in ["linux", "macos", "windows"] {
            assert_eq!(
                credentials_env_json_with(platform, &settings, |_| {
                    panic!("must not touch keyring")
                }),
                Ok(None)
            );
        }
    }

    #[test]
    fn hf_worker_read_preserves_secret_service_failure() {
        let settings = AppSettings {
            credentials: vec![CredentialMeta {
                host: HF_HOST.to_owned(),
                label: "Hugging Face".to_owned(),
                scheme: CredentialScheme::Bearer,
            }],
            ..AppSettings::default()
        };
        let detail = "Secret Service unavailable".to_owned();
        assert_eq!(
            read_hf_token_with(&settings, |_| Err(detail.clone())),
            Err(detail)
        );
    }

    #[test]
    fn generic_worker_read_preserves_secret_service_failure() {
        let settings = AppSettings {
            credentials: vec![
                CredentialMeta {
                    host: "broken.example".to_owned(),
                    label: "Broken".to_owned(),
                    scheme: CredentialScheme::Bearer,
                },
                CredentialMeta {
                    host: "later.example".to_owned(),
                    label: "Later".to_owned(),
                    scheme: CredentialScheme::Query,
                },
            ],
            ..AppSettings::default()
        };
        let detail = "Secret Service locked".to_owned();
        assert_eq!(
            credentials_env_json_with("linux", &settings, |host| {
                if host == "broken.example" {
                    Err(detail.clone())
                } else {
                    panic!("Linux must fail fast before reading later credentials")
                }
            }),
            Err(detail)
        );
    }

    #[test]
    fn non_linux_generic_worker_read_skips_only_unreadable_entry() {
        let settings = AppSettings {
            credentials: vec![
                CredentialMeta {
                    host: "broken.example".to_owned(),
                    label: "Broken".to_owned(),
                    scheme: CredentialScheme::Bearer,
                },
                CredentialMeta {
                    host: "readable.example".to_owned(),
                    label: "Readable".to_owned(),
                    scheme: CredentialScheme::Query,
                },
            ],
            ..AppSettings::default()
        };

        for platform in ["macos", "windows"] {
            let json = credentials_env_json_with(platform, &settings, |host| match host {
                "broken.example" => Err("native credential read failed".to_owned()),
                "readable.example" => Ok(Some("later-token".to_owned())),
                other => panic!("unexpected host: {other}"),
            })
            .expect("non-Linux credential assembly")
            .expect("readable credential remains");
            let value: serde_json::Value = serde_json::from_str(&json).expect("credential JSON");

            assert!(value.get("broken.example").is_none());
            assert_eq!(
                value["readable.example"]["token"].as_str(),
                Some("later-token")
            );
            assert_eq!(value["readable.example"]["scheme"].as_str(), Some("query"));
        }
    }

    #[test]
    fn linux_worker_preflight_surfaces_hf_and_generic_read_failures() {
        let hf_detail = "HF Secret Service unavailable".to_owned();
        assert_eq!(
            worker_credential_preflight_with(
                "linux",
                || Err(hf_detail.clone()),
                || panic!("generic read must stop after HF failure")
            ),
            Err(hf_detail)
        );

        let generic_detail = "generic Secret Service unavailable".to_owned();
        assert_eq!(
            worker_credential_preflight_with(
                "linux",
                || Ok(Some("hf-token".to_owned())),
                || Err(generic_detail.clone())
            ),
            Err(generic_detail)
        );
    }

    #[test]
    fn non_linux_worker_preflight_preserves_no_touch_behavior() {
        for platform in ["macos", "windows"] {
            assert_eq!(
                worker_credential_preflight_with(
                    platform,
                    || panic!("must not eagerly read native keychain"),
                    || panic!("must not eagerly read native keychain")
                ),
                Ok(())
            );
        }
    }

    #[test]
    fn linux_credential_store_errors_are_actionable() {
        let message = credential_store_error_for_platform(
            "linux",
            "save",
            keyring::Error::PlatformFailure(Box::new(std::io::Error::new(
                std::io::ErrorKind::ConnectionRefused,
                "D-Bus is not available",
            ))),
        );
        assert!(message.contains("Linux Secret Service is unavailable or locked"));
        assert!(message.contains("Start and unlock GNOME Keyring or KWallet"));
        assert!(message.contains("make sure a D-Bus user session is running"));
        assert!(message.contains("D-Bus is not available"));
    }

    #[test]
    fn non_linux_credential_store_errors_keep_existing_text() {
        let error =
            keyring::Error::PlatformFailure(Box::new(std::io::Error::other("native error")));
        let detail = error.to_string();
        assert_eq!(
            credential_store_error_for_platform("macos", "save", error),
            detail
        );
        let error =
            keyring::Error::PlatformFailure(Box::new(std::io::Error::other("native error")));
        assert_eq!(
            credential_store_error_for_platform("windows", "save", error),
            detail
        );
    }

    #[test]
    fn linux_validation_errors_keep_keyring_text() {
        let error = keyring::Error::Invalid("username".to_owned(), "cannot be empty".to_owned());
        let detail = error.to_string();
        assert_eq!(
            credential_store_error_for_platform("linux", "save", error),
            detail
        );
    }

    #[test]
    fn linux_credential_listing_propagates_backend_failure() {
        let detail = "Secret Service unavailable".to_owned();
        assert_eq!(
            credential_presence_for_platform("linux", Err(detail.clone())),
            Err(detail)
        );
    }

    #[test]
    fn non_linux_credential_listing_keeps_missing_status_on_backend_failure() {
        assert_eq!(
            credential_presence_for_platform("macos", Err("native error".to_owned())),
            Ok(false)
        );
        assert_eq!(
            credential_presence_for_platform("windows", Err("native error".to_owned())),
            Ok(false)
        );
    }

    /// Opt-in native integration check for sc-10378. Run this on a Linux desktop
    /// with an unlocked GNOME Keyring/KWallet session:
    ///
    /// `cargo test -p sceneworks-desktop linux_secret_service_round_trip -- --ignored`
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a running, unlocked Linux Secret Service daemon"]
    fn linux_secret_service_round_trip() {
        let account = format!(
            "sc-10378-test:{}:{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock")
                .as_nanos()
        );
        // Derived from the per-run account rather than spelled out as a literal:
        // a string literal handed to `set_password` reads as a checked-in
        // credential to secret scanners, and this payload only ever gets written
        // to the local Secret Service and read back.
        let token = format!("round-trip-payload-for-{account}");
        let entry = keyring::Entry::new(KEYRING_SERVICE, &account).expect("create entry");
        entry.set_password(&token).expect("save to Secret Service");

        // A newly constructed Entry mirrors a later app process resolving the same
        // service/account pair instead of reading an in-memory value.
        let reopened = keyring::Entry::new(KEYRING_SERVICE, &account).expect("reopen entry");
        assert_eq!(
            reopened.get_password().expect("read from Secret Service"),
            token
        );
        reopened
            .delete_credential()
            .expect("remove integration-test entry");
    }

    /// epic 4484 story 1: LAN remote access is OFF by default with no port and no
    /// recorded password, and a default `settings.json` carries none of the new keys
    /// it doesn't need (so an untouched install reads exactly as before).
    #[test]
    fn remote_access_defaults_off() {
        let settings = AppSettings::default();
        assert!(!settings.remote_access_enabled);
        assert_eq!(settings.remote_port, None);
        assert!(!settings.remote_password_set);
        // The keychain gate short-circuits with no password recorded.
        assert!(!remote_password_recorded(&settings));
        // remote_port is Option → skipped when None; the bools default to false so
        // they round-trip but add no behavior.
        let json = serde_json::to_string(&settings).unwrap();
        assert!(!json.contains("remotePort"));
    }

    /// The new fields round-trip through serde with the expected camelCase keys.
    #[test]
    fn remote_access_settings_round_trip() {
        let settings = AppSettings {
            remote_access_enabled: true,
            remote_port: Some(DEFAULT_REMOTE_PORT),
            remote_password_set: true,
            ..AppSettings::default()
        };
        let json = serde_json::to_string(&settings).unwrap();
        assert!(json.contains("remoteAccessEnabled"));
        assert!(json.contains("remotePort"));
        assert!(json.contains("remotePasswordSet"));
        let back: AppSettings = serde_json::from_str(&json).unwrap();
        assert!(back.remote_access_enabled);
        assert_eq!(back.remote_port, Some(DEFAULT_REMOTE_PORT));
        assert!(back.remote_password_set);
    }

    /// Setting a password records the metadata; clearing it both drops the metadata
    /// AND disables remote access (fail-closed: no password ⇒ no LAN bind). This is
    /// the pure metadata half of `set_remote_password`/`clear_remote_password` — the
    /// keychain write/delete is exercised on real hardware (story 13).
    #[test]
    fn mark_remote_password_sets_then_clears_and_disables() {
        let mut settings = AppSettings {
            remote_access_enabled: true,
            remote_port: Some(DEFAULT_REMOTE_PORT),
            ..AppSettings::default()
        };
        mark_remote_password(&mut settings, true);
        assert!(settings.remote_password_set);
        assert!(remote_password_recorded(&settings));
        // Still enabled — setting a password doesn't toggle the switch.
        assert!(settings.remote_access_enabled);
        // Clearing the password forces remote access off.
        mark_remote_password(&mut settings, false);
        assert!(!settings.remote_password_set);
        assert!(!remote_password_recorded(&settings));
        assert!(!settings.remote_access_enabled);
        // Port choice is preserved across a clear (the user's preference persists).
        assert_eq!(settings.remote_port, Some(DEFAULT_REMOTE_PORT));
    }

    #[test]
    fn remote_password_policy_normalizes_and_enforces_twelve_unicode_scalars() {
        let compliant = format!("\u{0085}{}\u{3000}", "é".repeat(MIN_REMOTE_PASSWORD_LENGTH));
        assert_eq!(
            validate_remote_password(&compliant).expect("twelve characters are compliant"),
            "é".repeat(MIN_REMOTE_PASSWORD_LENGTH)
        );

        let error = validate_remote_password("\u{0085}12345678901")
            .expect_err("U+0085 is boundary whitespace, leaving eleven characters");
        assert!(error.contains("at least 12 characters"), "{error}");

        let byte_order_mark = "\u{FEFF}12345678901";
        assert_eq!(
            validate_remote_password(byte_order_mark)
                .expect("U+FEFF is not Unicode White_Space and counts as one scalar"),
            byte_order_mark
        );
    }

    #[test]
    fn remote_password_command_rejects_before_confirmation_or_persistence() {
        let error = set_remote_access_password_with(
            "short",
            || panic!("short input must not request native confirmation"),
            |_| panic!("short input must not reach persistence"),
        )
        .expect_err("short input must be rejected");
        assert!(error.contains("at least 12 characters"), "{error}");

        let declined = set_remote_access_password_with(
            "lan-password",
            || false,
            |_| panic!("declined confirmation must not reach persistence"),
        )
        .expect_err("declined confirmation must reject the change");
        assert!(declined.contains("confirmation was declined"), "{declined}");

        let mut persisted = None;
        set_remote_access_password_with(
            "\u{0085}lan-password\u{3000}",
            || true,
            |password| {
                persisted = Some(password.to_owned());
                Ok(())
            },
        )
        .expect("a confirmed compliant password is persisted");
        assert_eq!(persisted.as_deref(), Some("lan-password"));
    }

    #[test]
    fn remote_access_enable_validates_the_stored_secret_before_confirmation() {
        let short = validate_remote_access_change(true, DEFAULT_REMOTE_PORT, true, Some("legacy"))
            .expect_err("a legacy short password must fail closed");
        assert!(short.contains("12-character minimum"), "{short}");
        assert!(short.contains("Replace it in Settings"), "{short}");

        let missing = validate_remote_access_change(true, DEFAULT_REMOTE_PORT, true, None)
            .expect_err("missing keychain secret must fail closed");
        assert!(missing.contains("unavailable"), "{missing}");
        assert!(missing.contains("Replace it in Settings"), "{missing}");

        assert!(validate_remote_access_change(
            true,
            DEFAULT_REMOTE_PORT,
            true,
            Some("  lan-password  ")
        )
        .is_ok());
        assert!(
            validate_remote_access_change(false, 80, false, Some("short")).is_ok(),
            "disabling must remain unconditional and fail-safe"
        );
    }

    #[test]
    fn remote_access_status_exposes_the_native_password_minimum() {
        let status = RemoteAccessStatus {
            enabled: false,
            port: DEFAULT_REMOTE_PORT,
            password_set: false,
            lan_address: None,
            lan_candidates: Vec::new(),
            url: None,
            default_port: DEFAULT_REMOTE_PORT,
            minimum_password_length: MIN_REMOTE_PASSWORD_LENGTH,
            password_policy: REMOTE_PASSWORD_POLICY,
            platform: "macos",
        };
        let json = serde_json::to_value(status).expect("status serializes");
        assert_eq!(json["minimumPasswordLength"], MIN_REMOTE_PASSWORD_LENGTH);
        assert_eq!(json["passwordPolicy"], REMOTE_PASSWORD_POLICY);
    }

    /// sc-13610: the native confirmation gates only *enabling* remote access. Disabling is
    /// fail-safe (it narrows exposure) and must never be blocked behind a dialog — otherwise a
    /// user could get stuck unable to turn the LAN bind back off. Discriminating on both arms so
    /// flipping the predicate can't pass.
    #[test]
    fn remote_access_confirmation_gates_enable_only() {
        assert!(
            remote_access_change_needs_confirmation(true),
            "enabling the LAN bind must require native confirmation"
        );
        assert!(
            !remote_access_change_needs_confirmation(false),
            "disabling is fail-safe and must not be gated"
        );
    }

    #[test]
    fn resolved_cache_settings_upgrade_round_trip_and_invalid_values_fail_closed() {
        let legacy: AppSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(
            legacy.resolved_cache,
            sceneworks_core::model_artifacts::resolved_cache::ResolvedCachePolicy::default()
        );
        assert!(!legacy.resolved_cache.enabled);

        let policy = sceneworks_core::model_artifacts::resolved_cache::ResolvedCachePolicy {
            enabled: true,
            max_bytes: 8_589_934_592,
            inactivity_seconds: 86_400,
        };
        let settings = AppSettings {
            resolved_cache: policy.clone(),
            ..AppSettings::default()
        };
        let json = serde_json::to_string(&settings).unwrap();
        assert!(json.contains("resolvedCache"));
        assert_eq!(
            serde_json::from_str::<AppSettings>(&json)
                .unwrap()
                .resolved_cache,
            policy
        );

        let mut invalid = AppSettings {
            resolved_cache: sceneworks_core::model_artifacts::resolved_cache::ResolvedCachePolicy {
                enabled: true,
                max_bytes: 0,
                inactivity_seconds: 0,
            },
            ..AppSettings::default()
        };
        sanitize_resolved_cache_policy(&mut invalid);
        assert_eq!(invalid.resolved_cache, Default::default());
        assert!(!invalid.resolved_cache.enabled);
    }

    #[test]
    fn resolved_cache_setter_is_registered_and_granted() {
        let capability = include_str!("../capabilities/default.json");
        assert!(capability.contains("allow-set-resolved-cache-policy"));
        let build = include_str!("../build.rs");
        assert!(build.contains("\"set_resolved_cache_policy\""));
        let main = include_str!("main.rs");
        assert!(main.contains("settings::set_resolved_cache_policy"));
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::*;

    #[test]
    fn missing_and_corrupt_settings_are_distinct_and_corruption_is_preserved() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("settings.json");
        assert!(read_settings_at(&path).unwrap().data_dir.is_none());
        for corrupt in [b"{broken".as_slice(), b"{\"dataDir\":42}".as_slice()] {
            std::fs::write(&path, corrupt).unwrap();
            assert!(read_settings_at(&path).is_err());
            assert!(settings_update_lock_at(&path).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), corrupt);
        }
        std::fs::write(&path, br#"{"dataDir":"/old","setupCompleted":true}"#).unwrap();
        let settings = read_settings_at(&path).unwrap();
        assert_eq!(settings.data_dir.as_deref(), Some("/old"));
        assert!(settings.setup_completed);
    }

    #[test]
    fn settings_transaction_child() {
        let Some(path) = std::env::var_os("SW_SETTINGS_TRANSACTION_CHILD") else {
            return;
        };
        let path = PathBuf::from(path);
        let _guard = settings_update_lock_at(&path).unwrap();
        let mut settings = read_settings_at(&path).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        settings.credentials.push(CredentialMeta {
            host: std::process::id().to_string(),
            label: "child".to_owned(),
            scheme: CredentialScheme::Bearer,
        });
        atomic_write(&path, &serde_json::to_vec(&settings).unwrap()).unwrap();
    }

    #[test]
    fn settings_read_modify_write_serializes_across_processes() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("settings.json");
        let mut children = Vec::new();
        for _ in 0..4 {
            children.push(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "settings::boundary_tests::settings_transaction_child",
                    ])
                    .env("SW_SETTINGS_TRANSACTION_CHILD", &path)
                    .spawn()
                    .unwrap(),
            );
        }
        for mut child in children {
            assert!(child.wait().unwrap().success());
        }
        assert_eq!(read_settings_at(&path).unwrap().credentials.len(), 4);
    }

    #[test]
    fn data_directory_policy_is_shared_by_startup_assets_and_managed_roots() {
        let defaults = AppSettings::default();
        assert_eq!(data_dir_from_settings(&defaults), default_data_dir());
        let settings = AppSettings {
            data_dir: Some("/chosen/workspace".to_owned()),
            ..defaults
        };
        assert_eq!(
            data_dir_from_settings(&settings),
            PathBuf::from("/chosen/workspace")
        );
    }

    #[test]
    fn storage_confirmation_accepts_or_declines_before_mutation() {
        assert!(confirm_storage_action_with(|| false).is_err());
        assert!(confirm_storage_action_with(|| true).is_ok());
        let source = include_str!("settings.rs");
        for name in [
            "save_storage_setup_blocking",
            "set_data_dir_blocking",
            "set_model_library_blocking",
        ] {
            let body = source.split(&format!("fn {name}(")).nth(1).unwrap();
            assert!(
                body.find("confirm_storage_action_with").unwrap()
                    < body.find("settings_update_lock").unwrap()
            );
        }
    }

    #[test]
    fn binary_exports_bound_chunks_totals_and_preserve_destination_until_complete() {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("image.png");
        std::fs::write(&destination, b"old").unwrap();
        assert!(validate_export_size(0).is_err());
        assert!(validate_export_size(MAX_EXPORT_BYTES + 1).is_err());
        assert!(validate_export_size(MAX_EXPORT_BYTES).is_ok());
        let id = uuid::Uuid::new_v4().to_string();
        EXPORTS.lock().unwrap().insert(
            id.clone(),
            ExportSession {
                file: tempfile::NamedTempFile::new_in(root.path()).unwrap(),
                destination: destination.clone(),
                expected: 4,
                received: 0,
                updated: std::time::Instant::now(),
            },
        );
        assert!(append_export_chunk(&id, &vec![0; MAX_EXPORT_CHUNK_BYTES + 1]).is_err());
        assert!(append_export_chunk(&id, b"12345").is_err());
        append_export_chunk(&id, b"12").unwrap();
        assert_eq!(std::fs::read(&destination).unwrap(), b"old");
        assert!(finish_export(&id).is_err());
        assert_eq!(std::fs::read(&destination).unwrap(), b"old");
        EXPORTS.lock().unwrap().insert(
            id.clone(),
            ExportSession {
                file: tempfile::NamedTempFile::new_in(root.path()).unwrap(),
                destination: destination.clone(),
                expected: 4,
                received: 0,
                updated: std::time::Instant::now(),
            },
        );
        append_export_chunk(&id, b"12").unwrap();
        append_export_chunk(&id, b"34").unwrap();
        assert_eq!(finish_export(&id).unwrap(), destination.to_string_lossy());
        assert_eq!(std::fs::read(&destination).unwrap(), b"1234");
        assert!(append_export_chunk(&id, b"x").is_err());
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
    }
}
