use super::*;
use std::future::Future;
use std::net::SocketAddr;
use std::time::Duration;

/// Connect timeout applied to every outbound worker HTTP client. A peer that
/// completes the TCP handshake but never sends response headers must not wedge the
/// worker: reqwest's default is *no* timeout, so `send().await` would block forever.
/// This is especially load-bearing for the pre-heartbeat HEAD probes
/// (`remote_content_length` / `lora_source_content_length`), which run before any
/// cancel checkpoint exists — without a bound the process would never heartbeat or
/// claim again (sc-11149).
pub(crate) use sceneworks_core::network_policy::HTTP_CONNECT_TIMEOUT;

/// Chunk-level read timeout: the longest gap tolerated between received bytes on a
/// streaming download. This bounds a stalled mid-stream peer WITHOUT a total timeout,
/// so legitimate multi-GB weight streams still complete as long as bytes keep
/// arriving (sc-11149).
pub(crate) use sceneworks_core::network_policy::DOWNLOAD_READ_TIMEOUT as HTTP_READ_TIMEOUT;

/// Apply the standard connect + chunk-level read timeouts to a download client
/// builder. Streaming downloads deliberately get NO total `timeout` (that would cap a
/// large weight transfer); a stalled peer is caught by `read_timeout` instead
/// (sc-11149).
pub(crate) fn apply_download_timeouts(builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    builder
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .read_timeout(HTTP_READ_TIMEOUT)
}

/// A reqwest client for streaming weight/asset downloads, pre-configured with the
/// worker's standard connect + read timeouts (sc-11149). Replaces bare
/// `reqwest::Client::new()` at download call sites so no outbound download can hang
/// the worker indefinitely.
pub(crate) fn streaming_download_client() -> reqwest::Client {
    apply_download_timeouts(reqwest::Client::builder())
        .build()
        .expect("static download client config is always valid")
}

/// Forward-progress watchdog window: the longest a streaming download may run WITHOUT
/// gaining at least [`DOWNLOAD_STALL_MIN_PROGRESS`] bytes before the worker abandons
/// the current connection and resumes it with a fresh HTTP Range request. This catches
/// the Hugging Face failure mode the chunk-level [`HTTP_READ_TIMEOUT`] cannot: a CDN
/// edge that keeps the connection alive and dribbles bytes just often enough to reset
/// the 60s read timeout, so the transfer never *fails* but effectively never
/// *progresses*. Because the bytes already on disk are kept and continued via Range,
/// the abort is lossless and the reconnect usually lands on a healthy edge. Default 10
/// minutes; `SCENEWORKS_DOWNLOAD_STALL_TIMEOUT_SECONDS` overrides it, and `0` disables
/// the watchdog entirely.
pub(crate) const DOWNLOAD_STALL_TIMEOUT: Duration = Duration::from_secs(10 * 60);

/// Minimum bytes a download must gain within a [`DOWNLOAD_STALL_TIMEOUT`] window to
/// count as "making progress". Any real transfer clears 1 MiB in milliseconds, so a
/// window that fails to move even this much is hung, not slow-but-live. This threshold
/// is what makes the watchdog robust to a byte-at-a-time trickle that a naive
/// "any byte resets the clock" check would never flag.
pub(crate) const DOWNLOAD_STALL_MIN_PROGRESS: u64 = 1024 * 1024;

/// Give up after this many CONSECUTIVE stall-triggered resumes that each fail to
/// advance the on-disk byte count. A resume that makes real progress resets the
/// counter, so a genuinely slow-but-live transfer keeps going indefinitely; only an
/// endpoint wedged at the same offset trips this and surfaces a clear timeout error
/// instead of looping forever.
const MAX_STALL_RESUMES_WITHOUT_PROGRESS: u32 = 3;

/// A file whose declared size is at least this large gets a visible "Verifying…" progress line
/// while its post-download SHA-256 runs, because hashing it can approach or exceed the stale-worker
/// timeout — the phase that would otherwise look like a frozen "Downloading" bar (sc-13856 / GitHub
/// #1690). Smaller files (configs/tokenizers) hash in well under one heartbeat interval, so their
/// verify never risks the sweep and needs no separate line; the heartbeat keepalive still wraps
/// every hash regardless, and simply resolves before its first tick for those. 256 MiB is comfortably
/// below any single weight shard yet above the small-file noise.
const VERIFY_PROGRESS_MIN_BYTES: u64 = 256 * 1024 * 1024;

/// Resolve the stall-watchdog window: [`DOWNLOAD_STALL_TIMEOUT`] by default,
/// overridable via `SCENEWORKS_DOWNLOAD_STALL_TIMEOUT_SECONDS`. An explicit `0`
/// disables the watchdog (returns `None`), matching the "no total timeout" posture of
/// the streaming clients.
fn download_stall_timeout() -> WorkerResult<Option<Duration>> {
    let seconds = crate::settings::env_u64_any(
        &["SCENEWORKS_DOWNLOAD_STALL_TIMEOUT_SECONDS"],
        DOWNLOAD_STALL_TIMEOUT.as_secs(),
    )?;
    Ok((seconds > 0).then(|| Duration::from_secs(seconds)))
}

pub(crate) use download_lock::DownloadLock;

mod download_lock {
    use super::{task_join_error, WorkerError, WorkerResult};
    use sceneworks_core::file_lock::FileLock;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    /// Max time to block waiting for the cross-process download lock before giving up.
    /// A peer legitimately holding it is streaming a (potentially multi-GB) weight
    /// file, so this is far longer than the manifest lock's timeout — long enough to
    /// outlast a real download, short enough that a crashed/stuck peer surfaces a
    /// clear error rather than hanging the job forever (sc-8900).
    const DOWNLOAD_LOCK_TIMEOUT: Duration = Duration::from_secs(3600);
    /// Poll cadence while spin-waiting on `try_lock_exclusive` (fs2 has no timed
    /// blocking-lock API, so we retry rather than block indefinitely). Coarser than
    /// the manifest poll because a download hold is seconds-to-minutes, not sub-ms.
    const DOWNLOAD_LOCK_POLL: Duration = Duration::from_millis(200);

    /// RAII holder for a cross-process advisory *exclusive* lock on a `<target>.lock`
    /// sibling, serializing the download of one cache target across the separate
    /// utility-worker processes (F-098 / sc-8900). The default utility pool is 4
    /// SEPARATE PROCESSES, so an in-process mutex cannot serialize them — two jobs
    /// resolving the same runtime-weight file would each open the target and
    /// interleave/append their writes, producing a corrupt file that can slip past
    /// the size check when no sha256 is available. The lock releases when the
    /// underlying handle drops. Mirrors `manifest::ManifestLock`.
    pub(crate) struct DownloadLock {
        /// A [`FileLock`], not a bare handle: the release is an explicit `LOCK_UN`, because
        /// `close(2)` alone leaves the lock held while any forked child still references the same
        /// open file description (sc-22738).
        _lock: FileLock,
    }

    impl DownloadLock {
        /// Acquire the exclusive lock for `target`, creating the parent dir and the
        /// `.lock` sibling as needed. Blocking (spin-waits on the advisory lock), so
        /// the caller runs it on the blocking pool.
        pub(crate) fn acquire(target: &Path) -> WorkerResult<Self> {
            let lock_path = download_lock_path(target);
            if let Some(parent) = lock_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut file = sceneworks_core::file_lock::open_regular_lock_file(&lock_path)?;
            let deadline = Instant::now() + DOWNLOAD_LOCK_TIMEOUT;
            // fs2 signals contention with a platform-specific error (`EWOULDBLOCK` on
            // Unix, `ERROR_LOCK_VIOLATION` on Windows); compare by RAW OS CODE against
            // fs2's own contention error so retry-vs-fail is correct on every platform
            // (same posture as `manifest::ManifestLock`, sc-8843).
            loop {
                match FileLock::try_exclusive_retryable(file) {
                    Ok(lock) => return Ok(Self { _lock: lock }),
                    Err((handle, error)) if sceneworks_core::file_lock::is_contended(&error) => {
                        file = handle;
                        if Instant::now() >= deadline {
                            return Err(WorkerError::Io(std::io::Error::new(
                                std::io::ErrorKind::TimedOut,
                                format!(
                                    "timed out after {DOWNLOAD_LOCK_TIMEOUT:?} waiting for download lock {}",
                                    lock_path.display()
                                ),
                            )));
                        }
                        std::thread::sleep(DOWNLOAD_LOCK_POLL);
                    }
                    Err((_handle, error)) => return Err(error.into()),
                }
            }
        }

        /// Acquire the lock on the blocking pool (the spin-wait must not stall the
        /// async runtime), then hold the guard across the async download. The
        /// `std::fs::File` handle is `Send`, so the guard lives across `.await` and
        /// the advisory lock is held for the whole transfer.
        pub(crate) async fn acquire_async(target: &Path) -> WorkerResult<Self> {
            let target = target.to_path_buf();
            crate::load_progress::spawn_blocking(move || DownloadLock::acquire(&target))
                .await
                .map_err(|error| task_join_error("download lock", error))?
        }
    }

    /// The `.lock` sibling path for a download target. Kept alongside the target so
    /// the lock scope is the exact file being written (per-file, not global), and two
    /// downloads of *different* files never contend.
    fn download_lock_path(target: &Path) -> PathBuf {
        let mut name = target
            .file_name()
            .map(std::ffi::OsString::from)
            .unwrap_or_default();
        name.push(".download.lock");
        target.with_file_name(name)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use fs2::FileExt as _;

        /// sc-8900 / F-098: two holders of the same target's download lock are
        /// mutually exclusive — the second `try_lock_exclusive` sees contention while
        /// the first guard is alive, then succeeds once it drops. This is the
        /// cross-process serialization primitive the utility-worker pool relies on
        /// (exercised here across handles within one process).
        #[test]
        fn download_lock_is_exclusive_per_target_and_releases_on_drop() {
            let dir = tempfile::tempdir().expect("tempdir");
            let target = dir.path().join("weights").join("model.safetensors");

            let first = DownloadLock::acquire(&target).expect("first lock acquires");

            // A second exclusive lock on the SAME target's lock file must be contended
            // while the first is held. Probe the raw fs2 primitive directly so the test
            // doesn't block on the (1 hour) acquire timeout.
            let lock_path = download_lock_path(&target);
            let probe = std::fs::OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(&lock_path)
                .expect("probe opens lock file");
            let contended = fs2::lock_contended_error().raw_os_error();
            let held = probe.try_lock_exclusive();
            assert_eq!(
                held.as_ref().err().and_then(|e| e.raw_os_error()),
                contended,
                "second exclusive lock must be contended while the first is held"
            );

            // Once the first guard drops, the same target locks cleanly again.
            drop(first);
            DownloadLock::acquire(&target).expect("lock re-acquires after release");

            // A DIFFERENT target never contends with the first.
            let other = dir.path().join("weights").join("other.safetensors");
            let _first_other = DownloadLock::acquire(&other).expect("distinct target locks");
        }

        /// sc-22738: a released download lock must be free IMMEDIATELY, even while a descriptor
        /// this process handed to a child still references the same open file description.
        /// `flock(2)` locks live on the open file description, so a close-only release only takes
        /// effect once every such reference is gone — and this pool forks constantly. The probe is
        /// the non-blocking primitive, not `acquire`, so the failure is an assertion rather than a
        /// one-hour spin-wait.
        #[test]
        fn a_released_download_lock_is_free_even_while_an_inherited_descriptor_survives() {
            let dir = tempfile::tempdir().expect("tempdir");
            let target = dir.path().join("weights").join("model.safetensors");

            let held = DownloadLock::acquire(&target).expect("lock acquires");
            let inherited = held
                ._lock
                .inherited_descriptor()
                .expect("descriptor duplicates");
            drop(held);

            let probe = std::fs::OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(download_lock_path(&target))
                .expect("probe opens lock file");
            assert!(
                probe.try_lock_exclusive().is_ok(),
                "a download lock released by its owner must not stay held by an inherited \
                 descriptor"
            );
            drop(inherited);
        }

        /// The lock file is a `.download.lock` sibling of the target (per-file scope),
        /// so distinct targets get distinct lock paths.
        #[test]
        fn download_lock_path_is_per_file_sibling() {
            let a = download_lock_path(Path::new("/data/models/a.safetensors"));
            let b = download_lock_path(Path::new("/data/models/b.safetensors"));
            assert_eq!(a, Path::new("/data/models/a.safetensors.download.lock"));
            assert_ne!(a, b);
        }
    }
}

/// Download `url` to `target` on first use. Existing complete files are reused;
/// partial files resume with HTTP Range when the caller can provide `expected_size`.
/// The transfer shares model-download progress/cancel plumbing instead of buffering
/// the response body in memory.
// Shared by the macOS MLX runtime-weight downloads AND the candle InstantID lane (sc-5491): the
// off-Mac InstantID provider stages its SCRFD/ArcFace/IP-Adapter/ControlNet files via this same
// download-on-first-use path, so it broadened from macOS-only. (All helpers it calls — download_file,
// DownloadProgress, DownloadContext, HuggingFaceSnapshot — already build on every platform.)
//
// **No production caller since sc-17634**, and that is the epic landing rather than a leftover.
// This is the arbitrary-URL primitive — the one fetcher that does NOT go through Hugging Face — and
// DWPose's openmmlab `.zip` bundles were its last job-lane consumer. It is deliberately NOT deleted:
// `job_time_download_guard`'s `downloads_fetch_surface_is_registered` rediscovers this module's
// fetch surface structurally and requires `ensure_cached_file` to be among the names it finds, so
// removing the function would blind that self-check rather than simplify anything.
//
// The `allow` is UNCONDITIONAL, not `cfg_attr(not(test), …)`: the only remaining caller is
// `ensure_cached_file_tests`, which is `#[cfg(all(test, target_os = "macos"))]`, so on the candle
// (Linux) lane the function is dead in the test build too. Gating the allow on `not(test)` compiles
// on this Mac and fails `rust:check:candle` with `-D dead-code` — which is exactly what it did.
#[allow(dead_code)]
#[cfg(native_lane)]
pub(crate) async fn ensure_cached_file(
    context: &DownloadContext<'_>,
    url: &str,
    target: &Path,
    label: &str,
    expected_size: Option<u64>,
) -> WorkerResult<PathBuf> {
    ensure_cached_file_verified(context, url, target, label, expected_size, None).await
}

/// [`ensure_cached_file`] that additionally verifies the completed file against an
/// `expected_sha256` (a content digest — e.g. an HF `lfs.oid`) before returning
/// (sc-8879). A malformed/absent digest is skipped by `verify_file_sha256`, so callers
/// can pass whatever the source advertises; a mismatch removes the file and errors.
#[cfg(native_lane)]
pub(crate) async fn ensure_cached_file_verified(
    context: &DownloadContext<'_>,
    url: &str,
    target: &Path,
    label: &str,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
) -> WorkerResult<PathBuf> {
    ensure_cached_file_verified_with_verdict(
        context,
        url,
        target,
        label,
        expected_size,
        expected_sha256,
    )
    .await
    .map(|(path, _)| path)
}

#[cfg(native_lane)]
async fn ensure_cached_file_verified_with_verdict(
    context: &DownloadContext<'_>,
    url: &str,
    target: &Path,
    label: &str,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
) -> WorkerResult<(PathBuf, Option<VerifiedPartialVerdict>)> {
    // Serialize the whole cache-check + transfer for this target across the separate
    // utility-worker processes so two jobs can't interleave/append writes to the same
    // partial file and leave a corrupt result (F-098 / sc-8900). The cache-hit
    // short-circuit lives inside the lock too, so a peer mid-transfer can't be read as
    // "already complete". The guard is held for the whole function.
    let _lock = DownloadLock::acquire_async(target).await?;
    let expected_size = match expected_size {
        Some(size) => Some(size),
        None if expected_sha256.and_then(normalize_sha256).is_some() => None,
        None => remote_content_length(context, url).await?,
    };
    if let Ok(metadata) = tokio::fs::metadata(target).await {
        if expected_size
            .map(|expected| metadata.is_file() && metadata.len() == expected)
            .unwrap_or(expected_sha256.and_then(normalize_sha256).is_some())
        {
            if is_partial_path(target) {
                settle_racy_download_mtime(target);
            }
            // A cached file that already matches the expected length still gets its
            // digest checked so a size-colliding tampered artifact can't be reused.
            let partial_verdict = if let Some(expected) = expected_sha256 {
                let (_, _, verdict) = verify_file_sha256_inner(
                    context.api,
                    context.settings,
                    context.job_id,
                    target,
                    expected,
                    label,
                )
                .await?;
                verdict
            } else if is_partial_path(target) {
                observe_and_hash_unpinned_partial(context, target).await?
            } else {
                None
            };
            return Ok((target.to_path_buf(), partial_verdict));
        }
    }
    if let Some(parent) = target.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let started_bytes = existing_download_bytes(target, expected_size).await?;
    let mut progress = DownloadProgress::new(
        label,
        started_bytes,
        expected_size,
        progress_report_interval(context.settings),
    );
    let verified = download_file_with_verdict(
        context,
        url,
        target,
        expected_size,
        expected_sha256,
        label,
        &mut progress,
    )
    .await?;
    Ok((target.to_path_buf(), verified.partial_verdict))
}

#[cfg(native_lane)]
async fn remote_content_length(
    context: &DownloadContext<'_>,
    url: &str,
) -> WorkerResult<Option<u64>> {
    // `url` is built from trusted operator/runtime configuration
    // (`Settings::huggingface_base_url`) plus validated HF path pieces. User-provided source URLs
    // use the separate `download_source_url` path with SSRF checks.
    let response = with_hf_auth(context.settings, context.client.head(url))
        .await
        .send()
        .await?;
    if response.status().is_success() {
        Ok(response.content_length().filter(|value| *value > 0))
    } else if matches!(
        response.status(),
        StatusCode::METHOD_NOT_ALLOWED | StatusCode::NOT_IMPLEMENTED
    ) {
        Ok(None)
    } else {
        response.error_for_status()?;
        Ok(None)
    }
}

/// Resolve one ALREADY-INSTALLED Hugging Face file, **cache-only** — the resolve half of
/// [`ensure_hf_cached_file`] with the download half removed (sc-17626, epic 17625).
///
/// # Why this takes no `DownloadContext`
///
/// Deliberately: no [`DownloadContext`], no `reqwest::Client`, and it is not `async`. That is the
/// enforcement mechanism, not an aesthetic choice. Job-time code that holds only a [`Settings`]
/// **cannot** reach the network, so "no job-time path downloads model weights" becomes a property
/// the compiler checks rather than a convention a reviewer has to notice. The 24 destinations this
/// epic migrates were added incrementally, one plausible call site at a time; a rule that only
/// lives in a comment regrows the same way.
///
/// # Resolution
///
/// A pinned `revision` (F-029) reads that EXACT `snapshots/<sha>/` via
/// [`huggingface_pinned_snapshot_dir`]; an unpinned one takes the `refs/main`-preferring
/// [`huggingface_snapshot_dir`]. There is deliberately **no fallback from a pinned revision to
/// `refs/main`**: the pins exist precisely so a re-push (or a compromised token) cannot swap the
/// weights we load (sc-9879 / sc-9682), and a silent fall-through to the mutable branch would hand
/// back exactly the artifact the pin was added to refuse. `resolve_co_requisites` refuses the same
/// fall-through, though it asks a different question: it branches on whether the manifest row
/// DECLARES a `revision`, whereas this branches on whether the revision it was handed IS a pin.
///
/// Returns `None` when the component is not cached. Callers turn that into an actionable
/// "install X from the Model Manager" error (S10, sc-17635) rather than a fetch.
///
/// # Legacy `<data_dir>/cache/…` reads are the CALLER's job
///
/// AC10 requires an existing install to keep working without re-downloading, and every weight this
/// epic migrates has pre-migration bytes on disk today (6.9 GiB of `cache/upscale/` alone on the
/// audit machine). That fallback deliberately lives in each caller, not here: the sites already
/// walk **two** legacy roots (`<data_dir>/cache/<dest>/` and `<data_dir>/models/<dest>/`), and the
/// multi-file ones require both files to come from the SAME root — semantics a single
/// `legacy: Option<&Path>` parameter on this seam could not express, and which would end up
/// duplicated beside the loops that already do it correctly. This function answers exactly one
/// question: is it in the HF cache?
// Callers are the job-time weight resolvers, which live in lanes gated macOS or off-Mac +
// `backend-candle`. Compiled on every platform anyway so the bare lib build type-checks it too
// (a gated-out helper is how parity goes blind to dead code); dead_code silenced only where
// nothing calls it, the same idiom as `safe_weight_filename`.
#[cfg_attr(not(native_lane), allow(dead_code))]
pub(crate) fn resolve_hf_component_file(
    settings: &Settings,
    repo: &str,
    revision: &str,
    file: &str,
) -> Option<PathBuf> {
    let snapshot = if is_pinned_hf_revision(revision) {
        huggingface_pinned_snapshot_dir(&settings.data_dir, repo, revision)
    } else {
        huggingface_snapshot_dir(&settings.data_dir, repo)
    };
    // `file` is a worker-source constant today, but confine it anyway: this seam is the one the
    // remaining 23 destinations migrate onto, and some of them (InstantID's `ControlNetModel/*`)
    // carry nested, manifest-derived names.
    let path = safe_join(&snapshot?, file).ok()?;
    path.is_file().then_some(path)
}

/// Resolve a single Hugging Face file and stream it into an app cache target with
/// size-aware resume/progress. This is for first-use runtime weights that are not
/// installed through the full model-download flow.
#[cfg(native_lane)]
pub(crate) async fn ensure_hf_cached_file(
    context: &DownloadContext<'_>,
    repo: &str,
    revision: &str,
    file: &str,
    target: &Path,
) -> WorkerResult<PathBuf> {
    let snapshot_file = resolve_single_hf_file(context, repo, revision, file).await?;
    ensure_cached_file_verified(
        context,
        &snapshot_file.download_url,
        target,
        &snapshot_file.path,
        snapshot_file.size,
        // Verify the content against HF's `lfs.oid` (present for the LFS-tracked
        // weights) so a pinned-revision download is integrity-checked, not just
        // length-checked (sc-8879).
        snapshot_file.sha256.as_deref(),
    )
    .await
}

#[cfg(native_lane)]
async fn resolve_single_hf_file(
    context: &DownloadContext<'_>,
    repo: &str,
    revision: &str,
    file: &str,
) -> WorkerResult<SnapshotFile> {
    let snapshot = HuggingFaceSnapshot::resolve(
        context.client,
        context.settings,
        repo,
        revision,
        &[file.to_owned()],
    )
    .await?;
    snapshot
        .files
        .into_iter()
        .find(|candidate| candidate.path == file)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!("Hugging Face file {file} not found in {repo}."))
        })
}

/// Resolve one Hugging Face file into `target` without ever exposing an in-progress
/// transfer at that path. The stable `<target>.partial` sibling is the resumable
/// transfer state; only a file that has passed the source's size/digest checks is
/// atomically renamed into the caller-visible cache entry.
///
/// This is intentionally separate from [`ensure_hf_cached_file`]. Most legacy
/// first-use caches predate this publication contract and still use their target as
/// their resumable state. Imported SDXL components are loader inputs shared by
/// concurrent jobs, so a destination-path cache hit must be verified rather than
/// inferred from `is_file()` (sc-21689).
#[cfg(native_lane)]
pub(crate) async fn ensure_hf_cached_file_atomically(
    context: &DownloadContext<'_>,
    repo: &str,
    revision: &str,
    file: &str,
    target: &Path,
) -> WorkerResult<PathBuf> {
    let snapshot_file = resolve_single_hf_file(context, repo, revision, file).await?;
    ensure_cached_file_verified_atomically(
        context,
        &snapshot_file.download_url,
        target,
        &snapshot_file.path,
        snapshot_file.size,
        snapshot_file.sha256.as_deref(),
    )
    .await
}

/// The atomic-publication variant of [`ensure_cached_file_verified`]. `target`
/// itself is never a resumable download: retries continue from its stable
/// [`partial_download_path`] sibling. A final cache hit is reused only after it is
/// checked against the same size and (when available) SHA-256 identity used for a
/// freshly downloaded file.
#[cfg(native_lane)]
pub(crate) async fn ensure_cached_file_verified_atomically(
    context: &DownloadContext<'_>,
    url: &str,
    target: &Path,
    label: &str,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
) -> WorkerResult<PathBuf> {
    let expected_size = match expected_size {
        Some(size) => Some(size),
        None if expected_sha256.and_then(normalize_sha256).is_some() => None,
        None => remote_content_length(context, url).await?,
    };
    let expected_sha256 = expected_sha256.and_then(normalize_sha256);
    // Do not replace a weak `is_file()` cache hit with another weak publication.
    // HF's tree response normally provides a size for every component and LFS adds
    // a digest; if an upstream response provides neither, fail closed instead of
    // claiming that arbitrary bytes are a complete imported-SDXL component.
    if expected_size.is_none() && expected_sha256.is_none() {
        return Err(WorkerError::InvalidPayload(format!(
            "{label} cannot be verified because the source declared neither a size nor a SHA-256 digest"
        )));
    }

    // The final-target lock makes cache validation, partial promotion, and the
    // replacement of a corrupt destination one transaction across worker processes.
    let _target_lock = DownloadLock::acquire_async(target).await?;
    if cached_file_matches_expected(context, target, expected_size, expected_sha256.as_deref())
        .await?
    {
        return Ok(target.to_path_buf());
    }

    if let Some(parent) = target.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let partial = partial_download_path(target);
    let (_, partial_verdict) = ensure_cached_file_verified_with_verdict(
        context,
        url,
        &partial,
        label,
        expected_size,
        expected_sha256.as_deref(),
    )
    .await?;

    // `ensure_cached_file_verified_with_verdict` validated the partial before returning. Sync
    // the bytes before publication so an acknowledged promotion has durable file
    // contents even if the process exits immediately after the rename.
    sync_completed_partial(&partial).await?;
    promote_partial_download(&partial, target).await?;
    sync_parent_directory(target).await?;
    if let Some(verdict) = partial_verdict {
        record_promoted_download(&context.settings.data_dir, verdict, target);
    }
    Ok(target.to_path_buf())
}

fn partial_download_path(target: &Path) -> PathBuf {
    let mut name = target
        .file_name()
        .map(std::ffi::OsString::from)
        .unwrap_or_default();
    name.push(".partial");
    target.with_file_name(name)
}

#[cfg(all(test, native_lane))]
/// Cache-hit checks that actually read each file (by the path hashed), process-wide; a reused
/// record reads none.
static CACHED_FILE_HASHES: std::sync::Mutex<std::collections::BTreeMap<PathBuf, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(native_lane)]
async fn cached_file_matches_expected(
    context: &DownloadContext<'_>,
    path: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
) -> WorkerResult<bool> {
    let Ok(metadata) = tokio::fs::metadata(path).await else {
        return Ok(false);
    };
    if !metadata.is_file() || expected_size.is_some_and(|expected| metadata.len() != expected) {
        return Ok(false);
    }
    let Some(expected_sha256) = expected_sha256 else {
        return Ok(expected_size.is_some());
    };
    // A cache hit already verified on this host is not read again while its stamp is unchanged;
    // otherwise the file is stamped, hashed, and its verdict recorded if the stamp held.
    let store = context.settings.data_dir.is_absolute().then(|| {
        sceneworks_core::verified_source_cache::VerifiedSourceCache::for_data_dir(
            &context.settings.data_dir,
        )
    });
    let real = std::fs::canonicalize(path).ok();
    let pinned = format!("sha256:{expected_sha256}");
    let observed = match (&store, &real) {
        (Some(store), Some(real)) => {
            if store.recorded(real).as_deref() == Some(pinned.as_str()) {
                return Ok(true);
            }
            store.observe(real).ok()
        }
        _ => None,
    };
    // Hash the very path that was stamped (see `verify_file_sha256`).
    let hashed = real.as_deref().unwrap_or(path);
    #[cfg(test)]
    {
        *CACHED_FILE_HASHES
            .lock()
            .unwrap()
            .entry(hashed.to_path_buf())
            .or_default() += 1;
    }
    let actual = sha256_file(context.api, context.settings, context.job_id, hashed).await?;
    if actual != expected_sha256 {
        return Ok(false);
    }
    if let (Some(store), Some(observed)) = (store, observed) {
        let _ = store.record_hashed(observed, &pinned);
    }
    Ok(true)
}

async fn sync_completed_partial(partial: &Path) -> WorkerResult<()> {
    let mut options = tokio::fs::OpenOptions::new();
    options.read(true);
    // Windows implements sync_all with FlushFileBuffers, which requires GENERIC_WRITE.
    // Unix keeps the existing read-only access contract; never create, truncate or chmod.
    #[cfg(windows)]
    options.write(true);
    options.open(partial).await?.sync_all().await?;
    Ok(())
}

async fn promote_partial_download(partial: &Path, target: &Path) -> WorkerResult<()> {
    // Tokio delegates to std::fs::rename, which uses MOVEFILE_REPLACE_EXISTING
    // on Windows as well as rename on Unix. Never remove the old destination:
    // a failed replacement must leave the previous complete file available.
    tokio::fs::rename(partial, target).await?;
    Ok(())
}

async fn sync_parent_directory(path: &Path) -> WorkerResult<()> {
    let path = path.to_path_buf();
    crate::load_progress::spawn_blocking(move || -> WorkerResult<()> {
        Ok(sceneworks_core::fsutil::sync_parent_directory(&path)?)
    })
    .await
    .map_err(|error| task_join_error("download directory sync", error))?
}

/// The Hub revision API URL for `repo@revision`. The revision is ONE path segment, so its `/` is
/// percent-encoded too: a pull-request ref `refs/pr/3` must reach the API as `refs%2Fpr%2F3`, or
/// the Hub reads `refs` as the revision and `pr/3` as a trailing path (SW-6062).
pub(crate) fn hf_revision_api_url(base_url: &str, repo: &str, revision: &str) -> String {
    format!(
        "{}/api/models/{}/revision/{}",
        base_url.trim_end_matches('/'),
        sceneworks_core::display_util::quote_path(repo),
        sceneworks_core::display_util::quote_path(revision).replace('/', "%2F")
    )
}

/// The immutable commit `revision` names in `repo` (SW-6062): a 40-hex revision is already one;
/// a branch or tag is resolved through the Hub's revision API, so the files are downloaded from —
/// and the provenance records — exactly that commit, never a moving branch name.
pub(crate) async fn resolve_hf_commit(
    client: &reqwest::Client,
    settings: &Settings,
    repo: &str,
    revision: &str,
) -> WorkerResult<String> {
    if revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Ok(revision.to_ascii_lowercase());
    }
    let url = hf_revision_api_url(&settings.huggingface_base_url, repo, revision);
    let payload: Value = with_hf_auth(settings, client.get(&url))
        .await
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    payload
        .get("sha")
        .and_then(Value::as_str)
        .filter(|sha| sha.len() == 40 && sha.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase)
        .ok_or_else(|| {
            WorkerError::Engine(format!(
                "Hugging Face did not resolve {repo}@{revision} to a commit; retry the import"
            ))
        })
}

#[derive(Debug, Clone)]
pub(crate) struct SnapshotFile {
    pub(crate) path: String,
    pub(crate) size: Option<u64>,
    pub(crate) download_url: String,
    /// SHA-256 of the file content from Hugging Face's `lfs.oid` (tree API
    /// `expand=1`). Present for LFS-tracked files (the weights); `None` for small
    /// non-LFS files (configs/tokenizers), whose integrity rides on the size check.
    pub(crate) sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct HuggingFaceSnapshot {
    pub(crate) files: Vec<SnapshotFile>,
}

impl HuggingFaceSnapshot {
    /// Catalog identity wins; an upstream metadata disagreement is an error, never a new pin.
    pub(crate) fn enforce_managed_identity(
        &mut self,
        identity: &sceneworks_core::managed_file::ManagedFileIdentity,
    ) -> WorkerResult<()> {
        if self.files.len() != 1 || self.files[0].path != identity.file {
            return Err(WorkerError::InvalidPayload(
                "Managed component resolved a different file set".into(),
            ));
        }
        let file = &mut self.files[0];
        if file.size.is_some_and(|bytes| bytes != identity.bytes)
            || file
                .sha256
                .as_ref()
                .is_some_and(|sha| sha != &identity.sha256)
        {
            return Err(WorkerError::InvalidPayload(
                "Managed component HF metadata conflicts with the catalog identity".into(),
            ));
        }
        file.size = Some(identity.bytes);
        file.sha256 = Some(identity.sha256.clone());
        Ok(())
    }

    pub(crate) async fn resolve(
        client: &reqwest::Client,
        settings: &Settings,
        repo: &str,
        revision: &str,
        files: &[String],
    ) -> WorkerResult<Self> {
        let base_url = settings.huggingface_base_url.trim_end_matches('/');
        // The HF tree API paginates the `expand=1` listing (default limit 50) and returns the next
        // page as a `Link: <…?cursor=…>; rel="next"` header. A single request therefore sees only the
        // first ~50 files, so for a multi-tier repo (bf16/q4/q8 subdirs) the later tiers' files fall
        // past page 1 and go MISSING — a q8 download then resolves zero files and silently produces an
        // empty cache (sc-9909). Follow `rel="next"` until exhausted so every file is seen. The page
        // cap is a runaway backstop far above any real repo's file count.
        let mut next_url = Some(format!(
            "{base_url}/api/models/{}/tree/{}?recursive=1&expand=1",
            quote_path(repo),
            quote_path(revision)
        ));
        let mut snapshot_files = Vec::new();
        for _ in 0..10_000 {
            let Some(url) = next_url.take() else {
                break;
            };
            let response = with_hf_auth(settings, client.get(&url))
                .await
                .send()
                .await?
                .error_for_status()?;
            next_url = validated_next_page_url(base_url, response.headers())?;
            let payload = response.json::<Value>().await?;
            let entries = if let Some(entries) = payload.as_array() {
                entries.clone()
            } else {
                payload
                    .get("siblings")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default()
            };
            snapshot_files.extend(
                entries
                    .iter()
                    .filter_map(|entry| snapshot_file_from_entry(base_url, repo, revision, entry))
                    .filter(|file| allow_pattern_matches(&file.path, files)),
            );
        }
        Ok(Self {
            files: snapshot_files,
        })
    }

    pub(crate) fn total_bytes(&self) -> Option<u64> {
        self.files
            .iter()
            .try_fold(0_u64, |total, file| Some(total.saturating_add(file.size?)))
    }
}

/// Obtain only the content digest of one pinned HF file for installed-receipt verification.
/// LFS weights use their published SHA-256; small non-LFS metadata is streamed into a digest.
/// No remote bytes or filesystem destination cross this boundary, and no model is installed.
#[cfg(any(test, native_lane))]
pub(crate) async fn huggingface_file_content_sha256(
    client: &reqwest::Client,
    settings: &Settings,
    file: &SnapshotFile,
) -> WorkerResult<String> {
    if let Some(hash) = &file.sha256 {
        return Ok(hash.clone());
    }
    let invalid = |message: &str| WorkerError::InvalidPayload(message.to_owned());
    let size = file
        .size
        .ok_or_else(|| invalid("upstream file size missing"))?;
    if size > 32 * 1024 * 1024 || file.path.ends_with(".safetensors") {
        return Err(invalid(&format!(
            "upstream content checksum missing: {}",
            file.path
        )));
    }
    let mut response = with_hf_auth(
        settings,
        client
            .get(&file.download_url)
            .timeout(Duration::from_secs(60)),
    )
    .await
    .send()
    .await?
    .error_for_status()?;
    let mut digest = Sha256::new();
    let mut received = 0_u64;
    while let Some(chunk) = response.chunk().await? {
        received = received.saturating_add(chunk.len() as u64);
        if received > size {
            return Err(invalid("upstream file exceeds its declared size"));
        }
        digest.update(&chunk);
    }
    if received != size {
        return Err(invalid("upstream file is incomplete"));
    }
    Ok(sceneworks_core::hashing::hex(&digest.finalize()))
}

/// Extract the `rel="next"` target from an RFC 5988 `Link` header, if present. The HF tree API
/// paginates its `expand=1` listing this way — the header looks like
/// `<https://…/tree/main?expand=true&recursive=true&limit=50&cursor=…>; rel="next"`. Returns the
/// absolute next-page URL (the server preserves the `expand`/`recursive` params in it).
fn next_page_url(headers: &reqwest::header::HeaderMap) -> Option<String> {
    let link = headers.get(reqwest::header::LINK)?.to_str().ok()?;
    for part in link.split(',') {
        let mut segments = part.split(';');
        let Some(url) = segments.next() else {
            continue;
        };
        let is_next = segments.any(|attribute| {
            let attribute = attribute.trim();
            attribute == "rel=\"next\"" || attribute == "rel=next"
        });
        if is_next {
            let url = url
                .trim()
                .trim_start_matches('<')
                .trim_end_matches('>')
                .trim();
            if !url.is_empty() {
                return Some(url.to_owned());
            }
        }
    }
    None
}

fn same_origin(a: &reqwest::Url, b: &reqwest::Url) -> bool {
    a.scheme() == b.scheme()
        && a.host_str() == b.host_str()
        && a.port_or_known_default() == b.port_or_known_default()
}

fn validated_next_page_url(
    base: &str,
    headers: &header::HeaderMap,
) -> WorkerResult<Option<String>> {
    let Some(next) = next_page_url(headers) else {
        return Ok(None);
    };
    let base = reqwest::Url::parse(base)
        .map_err(|_| WorkerError::InvalidPayload("invalid HF base URL".into()))?;
    let next = base
        .join(&next)
        .map_err(|_| WorkerError::InvalidPayload("invalid HF pagination URL".into()))?;
    if !same_origin(&base, &next) || !next.username().is_empty() || next.password().is_some() {
        return Err(WorkerError::InvalidPayload(
            "HF pagination URL must retain its origin".into(),
        ));
    }
    Ok(Some(next.to_string()))
}

pub(crate) fn snapshot_file_from_entry(
    base_url: &str,
    repo: &str,
    revision: &str,
    entry: &Value,
) -> Option<SnapshotFile> {
    let kind = entry.get("type").and_then(Value::as_str);
    if kind.is_some_and(|kind| kind != "file") {
        return None;
    }
    let path = entry
        .get("path")
        .or_else(|| entry.get("rfilename"))
        .and_then(Value::as_str)?;
    Some(SnapshotFile {
        path: path.to_owned(),
        size: entry.get("size").and_then(json_size_to_u64),
        download_url: format!(
            "{base_url}/{}/resolve/{}/{}",
            quote_path(repo),
            // Revisions are pre-validated by `model_jobs::validate_hf_revision`;
            // quote_path is the direct-download path's final URL-segment guard.
            quote_path(revision),
            quote_path(path)
        ),
        sha256: entry
            .get("lfs")
            .and_then(|lfs| lfs.get("oid"))
            .and_then(Value::as_str)
            .and_then(normalize_sha256),
    })
}

/// Normalize a candidate SHA-256 digest (from `lfs.oid` or an HF ETag): strip an
/// optional `sha256:` prefix and surrounding whitespace, lowercase it, and accept it
/// only if it is exactly 64 hex characters. Returns `None` for anything else (e.g. a
/// git blob SHA-1 ETag, a fallback blob name) so callers verify only real content
/// digests.
pub(crate) fn normalize_sha256(value: &str) -> Option<String> {
    let digest = value
        .trim()
        .trim_start_matches("sha256:")
        .trim()
        .to_ascii_lowercase();
    if digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        Some(digest)
    } else {
        None
    }
}

pub(crate) struct DownloadContext<'a> {
    pub(crate) api: &'a ApiClient,
    pub(crate) client: &'a reqwest::Client,
    pub(crate) settings: &'a Settings,
    pub(crate) job_id: &'a str,
    pub(crate) cancel_message: &'a str,
    pub(crate) fresh_download: bool,
}

/// Give up after this many CONSECUTIVE failed connections (a request or body error, or a body
/// that ended short) beyond the first that each fail to add bytes on disk. A connection that adds
/// bytes resets the count, so a 34-114 GB tier over a connection that drops every few minutes
/// still completes; only a source that keeps failing at the same offset is fatal.
const MAX_NETWORK_RESUMES_WITHOUT_PROGRESS: u32 = MAX_STALL_RESUMES_WITHOUT_PROGRESS;

/// The wait before the first resume after a failure that added no bytes; each further one in a row
/// doubles it (1 s, 2 s, 4 s), so a brief outage is ridden out rather than retried into at once.
const NETWORK_RESUME_BACKOFF: Duration = Duration::from_secs(1);

struct DownloadResumeState {
    network_resumes_without_progress: u32,
    attempt_start_bytes: u64,
    network_backoff: Duration,
    stall_timeout: Option<Duration>,
    stall_resumes_without_progress: u32,
    last_stall_bytes: u64,
}

impl DownloadResumeState {
    fn new() -> WorkerResult<Self> {
        Ok(Self {
            network_resumes_without_progress: 0,
            attempt_start_bytes: 0,
            // Tests keep the schedule's shape and drop its scale, so they stay fast.
            network_backoff: if cfg!(test) {
                NETWORK_RESUME_BACKOFF / 1000
            } else {
                NETWORK_RESUME_BACKOFF
            },
            stall_timeout: download_stall_timeout()?,
            stall_resumes_without_progress: 0,
            last_stall_bytes: 0,
        })
    }

    /// A connection starts with `on_disk` bytes already written.
    fn attempt_started(&mut self, on_disk: u64) {
        self.attempt_start_bytes = on_disk;
    }

    /// The wait before a failed connection that left `on_disk` bytes resumes with a Range request,
    /// or `None` to give up: no wait when the connection added bytes; otherwise the doubling
    /// backoff, for up to [`MAX_NETWORK_RESUMES_WITHOUT_PROGRESS`] failures in a row.
    fn network_resume_delay(&mut self, on_disk: u64) -> Option<Duration> {
        if on_disk > self.attempt_start_bytes {
            self.network_resumes_without_progress = 0;
            return Some(Duration::ZERO);
        }
        self.network_resumes_without_progress += 1;
        (self.network_resumes_without_progress <= MAX_NETWORK_RESUMES_WITHOUT_PROGRESS)
            .then(|| self.network_backoff * 2_u32.pow(self.network_resumes_without_progress - 1))
    }

    /// Wait out [`Self::network_resume_delay`]; whether to resume.
    async fn resume_after_failure(&mut self, on_disk: u64) -> bool {
        match self.network_resume_delay(on_disk) {
            Some(delay) => {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                true
            }
            None => false,
        }
    }

    fn record_stall(&mut self, label: &str, on_disk: u64) -> WorkerResult<()> {
        if on_disk > self.last_stall_bytes {
            self.stall_resumes_without_progress = 0;
        } else {
            self.stall_resumes_without_progress += 1;
        }
        self.last_stall_bytes = on_disk;
        if self.stall_resumes_without_progress >= MAX_STALL_RESUMES_WITHOUT_PROGRESS {
            let timeout_secs = self.stall_timeout.map_or(0, |timeout| timeout.as_secs());
            return Err(WorkerError::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!(
                    "{label} download stalled: no forward progress for \
                     {MAX_STALL_RESUMES_WITHOUT_PROGRESS} consecutive {timeout_secs}s windows \
                     (stuck at {}). The source appears hung; try again.",
                    format_bytes_with_exact(on_disk),
                ),
            )));
        }
        Ok(())
    }
}

/// Download a single file to `dest` (resumable via HTTP Range), rejecting a truncated
/// response (size mismatch) and, when `expected_sha256` is provided, a corrupt one
/// (content-digest mismatch). On a digest mismatch the file is removed so a corrupt
/// artifact is never left behind (sc-6137). `label` names the file in the error.
/// The pre-hash observation and verified digest of a `.partial` download, carried across
/// [`promote_partial_download`] so the [`sceneworks_core::verified_source_cache::VerifiedSourceCache`]
/// record is written under the final path after the rename.
struct VerifiedPartialVerdict {
    observed: sceneworks_core::verified_source_cache::ObservedSource,
    sha256: String,
}

struct VerifiedDownload {
    attestation: Option<gen_core::ArtifactDigestAttestation>,
    partial_verdict: Option<VerifiedPartialVerdict>,
}

fn is_partial_path(path: &Path) -> bool {
    path.extension() == Some(std::ffi::OsStr::new("partial"))
}

/// Backdate a freshly written download file whose mtime is within 1s of now to 10s ago (matching
/// `ProducedFile::close`), so the pre-hash stamp is outside the racy window and immediately
/// recordable while any later write still moves mtime by ~10s. Best-effort.
fn settle_racy_download_mtime(path: &Path) {
    let now = std::time::SystemTime::now();
    let Some(backdated) = now.checked_sub(Duration::from_secs(10)) else {
        return;
    };
    let Ok(metadata) = std::fs::metadata(path) else {
        return;
    };
    let is_fresh = metadata
        .modified()
        .ok()
        .and_then(|mtime| {
            now.duration_since(mtime)
                .or_else(|err| Ok::<_, ()>(err.duration()))
                .ok()
        })
        .is_none_or(|delta| delta < Duration::from_secs(1));
    if is_fresh {
        if let Ok(file) = std::fs::OpenOptions::new().write(true).open(path) {
            let _ = file.set_modified(backdated);
        }
    }
}

fn record_promoted_download(data_dir: &Path, verdict: VerifiedPartialVerdict, target: &Path) {
    if !data_dir.is_absolute() {
        return;
    }
    let cache = sceneworks_core::verified_source_cache::VerifiedSourceCache::for_data_dir(data_dir);
    if let Ok(real_target) = std::fs::canonicalize(target) {
        let _ = cache.record_hashed_at(
            verdict.observed,
            &real_target,
            &format!("sha256:{}", verdict.sha256),
        );
    }
}

#[cfg(native_lane)]
async fn observe_and_hash_unpinned_partial(
    context: &DownloadContext<'_>,
    path: &Path,
) -> WorkerResult<Option<VerifiedPartialVerdict>> {
    let cache = sceneworks_core::verified_source_cache::VerifiedSourceCache::for_data_dir(
        &context.settings.data_dir,
    );
    let observed = context
        .settings
        .data_dir
        .is_absolute()
        .then(|| {
            std::fs::canonicalize(path)
                .and_then(|real| cache.observe(&real))
                .ok()
        })
        .flatten();
    let hashed = observed.as_ref().map_or(
        path,
        sceneworks_core::verified_source_cache::ObservedSource::path,
    );
    let actual = sha256_file(context.api, context.settings, context.job_id, hashed).await?;
    Ok(observed.map(|observed| VerifiedPartialVerdict {
        observed,
        sha256: actual,
    }))
}

async fn download_file(
    context: &DownloadContext<'_>,
    url: &str,
    dest: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
    label: &str,
    progress: &mut DownloadProgress<'_>,
) -> WorkerResult<Option<gen_core::ArtifactDigestAttestation>> {
    download_file_with_verdict(
        context,
        url,
        dest,
        expected_size,
        expected_sha256,
        label,
        progress,
    )
    .await
    .map(|verified| verified.attestation)
}

async fn download_file_with_verdict(
    context: &DownloadContext<'_>,
    url: &str,
    dest: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
    label: &str,
    progress: &mut DownloadProgress<'_>,
) -> WorkerResult<VerifiedDownload> {
    let streamed_digest = download_file_inner(
        context,
        url,
        dest,
        expected_size,
        label,
        progress,
        &DownloadTransport::HuggingFace,
        DownloadResumeState::new()?,
    )
    .await?;
    if streamed_digest.is_some() || is_partial_path(dest) {
        settle_racy_download_mtime(dest);
    }
    verify_completed_download_inner(
        context,
        dest,
        expected_size,
        expected_sha256,
        streamed_digest.as_deref(),
        label,
        progress,
    )
    .await
}

async fn verify_completed_download(
    context: &DownloadContext<'_>,
    dest: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
    streamed_digest: Option<&str>,
    label: &str,
    progress: &DownloadProgress<'_>,
) -> WorkerResult<Option<gen_core::ArtifactDigestAttestation>> {
    verify_completed_download_inner(
        context,
        dest,
        expected_size,
        expected_sha256,
        streamed_digest,
        label,
        progress,
    )
    .await
    .map(|verified| verified.attestation)
}

async fn verify_completed_download_inner(
    context: &DownloadContext<'_>,
    dest: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
    streamed_digest: Option<&str>,
    label: &str,
    progress: &DownloadProgress<'_>,
) -> WorkerResult<VerifiedDownload> {
    // Hashing a large legacy/416-complete entry needs the same visible phase and
    // heartbeat wrapper as verification of a freshly streamed file.
    if expected_size.unwrap_or(tokio::fs::metadata(dest).await?.len()) >= VERIFY_PROGRESS_MIN_BYTES
    {
        let _ = update_job(
            context.api,
            context.job_id,
            progress.verifying_payload(label),
        )
        .await;
    }
    // The staged bytes are read back even when the transfer streamed a digest: a writer outside
    // this process can replace them mid-transfer, and only a read of what is on disk proves what a
    // later load would open. That one read is then the proof the first load seal redeems.
    if let Some(expected) = expected_sha256.or(streamed_digest) {
        let (_, attestation, partial_verdict) = verify_file_sha256_inner(
            context.api,
            context.settings,
            context.job_id,
            dest,
            expected,
            label,
        )
        .await?;
        return Ok(VerifiedDownload {
            attestation,
            partial_verdict,
        });
    }
    // A complete legacy/416 entry has size evidence but no transfer digest; still record the hash
    // computed here so subsequent jobs reuse it.
    let cache = sceneworks_core::verified_source_cache::VerifiedSourceCache::for_data_dir(
        &context.settings.data_dir,
    );
    let observed = context
        .settings
        .data_dir
        .is_absolute()
        .then(|| {
            std::fs::canonicalize(dest)
                .and_then(|real| cache.observe(&real))
                .ok()
        })
        .flatten();
    let hashed = observed.as_ref().map_or(
        dest,
        sceneworks_core::verified_source_cache::ObservedSource::path,
    );
    let actual = sha256_file(context.api, context.settings, context.job_id, hashed).await?;
    let partial_verdict = if is_partial_path(dest) {
        observed.map(|observed| VerifiedPartialVerdict {
            observed,
            sha256: actual,
        })
    } else {
        if let Some(observed) = observed {
            let _ = cache.record_hashed(observed, &format!("sha256:{actual}"));
        }
        None
    };
    Ok(VerifiedDownload {
        attestation: None,
        partial_verdict,
    })
}

/// The digest a download proved for the file at `path`, bound to the file's identity as it is now.
/// `None` for a `.partial` staging file (renamed after verification, so no later reader opens it
/// under this path) and for a malformed digest.
fn proven_download_attestation(
    path: &Path,
    sha256: &str,
) -> Option<gen_core::ArtifactDigestAttestation> {
    if is_partial_path(path) {
        return None;
    }
    let digest = sceneworks_core::hashing::sha256_digest_from_hex(sha256)?;
    let path = std::path::absolute(path).ok()?;
    gen_core::ArtifactDigestAttestation::capture(path, digest).ok()
}

/// Record `attestation` in gen-core's load-seal store for `path` without reading content.
///
/// Redeemed only while a fresh capture of `path`'s target identity equals the attested one; a
/// file that changed since the proof is left for the load to read, exactly as before. Checked here
/// first so seeding can never turn into a full read at download time.
fn seed_load_seal(
    path: &Path,
    attestation: &gen_core::ArtifactDigestAttestation,
) -> Option<gen_core::PinnedWeightsFile> {
    let path = std::path::absolute(path).ok()?;
    let now =
        gen_core::ArtifactDigestAttestation::capture(&path, *attestation.content_sha256()).ok()?;
    if now.target_fingerprint() != attestation.target_fingerprint() {
        return None;
    }
    gen_core::PinnedWeightsFile::pin_attested(&path, attestation).ok()
}

/// Verify `path`'s SHA-256 equals `expected`; on mismatch, remove the file and return
/// an actionable error. A malformed/absent `expected` (not 64 hex) is treated as "no
/// digest available" and skipped — only a real content digest is enforced.
pub(crate) async fn verify_file_sha256(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    path: &Path,
    expected: &str,
    label: &str,
) -> WorkerResult<Option<String>> {
    verify_file_sha256_attested(api, settings, job_id, path, expected, label)
        .await
        .map(|(digest, _)| digest)
}

/// [`verify_file_sha256`], also returning the verified digest bound to `path`'s identity as it was
/// BEFORE the hash read it, and seeding gen-core's load-seal store with it, so the first load does
/// not hash the file again. A file that changed while it was hashed is never seeded.
pub(crate) async fn verify_file_sha256_attested(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    path: &Path,
    expected: &str,
    label: &str,
) -> WorkerResult<(Option<String>, Option<gen_core::ArtifactDigestAttestation>)> {
    verify_file_sha256_inner(api, settings, job_id, path, expected, label)
        .await
        .map(|(digest, attestation, _)| (digest, attestation))
}

async fn verify_file_sha256_inner(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    path: &Path,
    expected: &str,
    label: &str,
) -> WorkerResult<(
    Option<String>,
    Option<gen_core::ArtifactDigestAttestation>,
    Option<VerifiedPartialVerdict>,
)> {
    let Some(expected) = normalize_sha256(expected) else {
        return Ok((None, None, None));
    };
    // Captured before the hash: seeding below then requires the file to be unchanged since.
    let attestation = proven_download_attestation(path, &expected);
    // Stamp the file's real path (a hub snapshot link resolves to its blob, as admission does)
    // before hashing, so the verdict below covers exactly the bytes hashed.
    // Skipped only for a relative data dir (another process can resolve it elsewhere, so it names
    // no shared host store). For a `.partial` staging file, the observation is returned so the
    // caller writes the record after renaming `.partial` into place.
    let cache = sceneworks_core::verified_source_cache::VerifiedSourceCache::for_data_dir(
        &settings.data_dir,
    );
    let observed = settings
        .data_dir
        .is_absolute()
        .then(|| {
            std::fs::canonicalize(path)
                .and_then(|real| cache.observe(&real))
                .ok()
        })
        .flatten();
    // Hash the very path that was stamped, so a link retargeted in between cannot attach one
    // file's digest to another.
    let hashed = observed.as_ref().map_or(
        path,
        sceneworks_core::verified_source_cache::ObservedSource::path,
    );
    let actual = sha256_file(api, settings, job_id, hashed).await?;
    if actual != expected {
        if settings.data_dir.is_absolute() {
            cache.invalidate(hashed);
        }
        let _ = tokio::fs::remove_file(path).await;
        return Err(WorkerError::InvalidPayload(format!(
            "{label} failed its integrity check (sha256 {actual}, but the source declares {expected}); \
             the download was corrupted. Re-download the file."
        )));
    }
    // Hand the verified digest to the host's hash-once record, so the first job admitted after
    // this download does not read the file again. For `.partial` staging files, hand the
    // observation back so the caller writes the record after renaming into place.
    let partial_verdict = if is_partial_path(path) {
        observed.map(|observed| VerifiedPartialVerdict {
            observed,
            sha256: actual.clone(),
        })
    } else {
        if let Some(observed) = observed {
            let _ = cache.record_hashed(observed, &format!("sha256:{actual}"));
        }
        None
    };
    // The same for the first load's seal: redeemed only if the file is unchanged since the
    // pre-hash capture, so a rewrite during the hash is never attested.
    let attestation = attestation.filter(|attestation| seed_load_seal(path, attestation).is_some());
    Ok((Some(actual), attestation, partial_verdict))
}

/// Stream `path` through SHA-256 on the blocking pool (weights are multi-GB; hashing on the async
/// runtime would stall heartbeats/cancel checks) AND keep the worker heartbeating while it runs.
/// Hashing a multi-GB weight routinely takes longer than the 90s stale-worker timeout, so without
/// the [`heartbeat_while_blocking`] keepalive the sweep would mark the still-healthy import
/// `interrupted` the moment the byte-streaming loop's own heartbeats stop — the exact "No heartbeat
/// from the worker for 90s" freeze the transfer-only sc-11939 watchdog left uncovered (sc-13856 /
/// GitHub #1690).
/// Every path a download verification read back to hash, process-wide (tests filter by their own
/// temp directory).
#[cfg(test)]
pub(crate) static VERIFY_FILE_HASHES: std::sync::Mutex<Vec<PathBuf>> =
    std::sync::Mutex::new(Vec::new());

/// Test-only hook run on the blocking pool just before [`sha256_file`] hashes a path whose text
/// contains the registered marker (a test's own temp-dir name, so parallel tests never see it).
/// Consumed by the first matching hash. A test uses it to hold a hash open until the keepalive has
/// ticked, which makes "a heartbeat fires mid-verify" deterministic instead of load-dependent.
#[cfg(test)]
pub(crate) type VerifyHashGate = Box<dyn FnOnce() + Send>;

#[cfg(test)]
pub(crate) static VERIFY_HASH_GATES: std::sync::Mutex<Vec<(String, VerifyHashGate)>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(test)]
fn take_verify_hash_gate(path: &Path) -> Option<VerifyHashGate> {
    let text = path.to_string_lossy();
    let mut gates = VERIFY_HASH_GATES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let index = gates
        .iter()
        .position(|(marker, _)| text.contains(marker.as_str()))?;
    Some(gates.swap_remove(index).1)
}

pub(crate) async fn sha256_file(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    path: &Path,
) -> WorkerResult<String> {
    let path = path.to_path_buf();
    #[cfg(test)]
    VERIFY_FILE_HASHES.lock().unwrap().push(path.clone());
    #[cfg(test)]
    let gate = take_verify_hash_gate(&path);
    let handle = crate::load_progress::spawn_blocking(move || -> WorkerResult<String> {
        #[cfg(test)]
        if let Some(gate) = gate {
            gate();
        }
        sceneworks_core::hashing::sha256_file(&path).map_err(WorkerError::Io)
    });
    heartbeat_while_blocking(api, settings, job_id, "sha256 verify", handle).await
}

async fn download_hash_state(context: &DownloadContext<'_>, path: &Path) -> WorkerResult<Sha256> {
    download_hash_state_raw(context.api, context.settings, context.job_id, path).await
}

/// Every file [`download_hash_state_raw`] re-read, so a test can count the re-reads of its own.
#[cfg(test)]
static HASH_STATE_REBUILDS: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

async fn download_hash_state_raw(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    path: &Path,
) -> WorkerResult<Sha256> {
    #[cfg(test)]
    HASH_STATE_REBUILDS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(path.to_path_buf());
    let path = path.to_path_buf();
    let handle = crate::load_progress::spawn_blocking(move || -> WorkerResult<Sha256> {
        let file = std::fs::File::open(&path).map_err(WorkerError::Io)?;
        let mut hasher = Sha256::new();
        sceneworks_core::hashing::update_sha256(file, &mut hasher).map_err(WorkerError::Io)?;
        Ok(hasher)
    });
    heartbeat_while_blocking(api, settings, job_id, "sha256 verify", handle).await
}

enum DownloadTransport<'a> {
    HuggingFace,
    Source {
        client: &'a reqwest::Client,
        bearer: Option<&'a str>,
        max_bytes: u64,
    },
}

impl DownloadTransport<'_> {
    fn max_bytes(&self) -> u64 {
        match self {
            Self::HuggingFace => u64::MAX,
            Self::Source { max_bytes, .. } => *max_bytes,
        }
    }

    async fn send(
        &self,
        context: &DownloadContext<'_>,
        url: &str,
        offset: u64,
    ) -> WorkerResult<reqwest::Response> {
        let range = (offset > 0).then(|| format!("bytes={offset}-"));
        match self {
            Self::HuggingFace => {
                let mut request = context.client.get(url);
                if let Some(range) = range {
                    request = request.header(header::RANGE, range);
                }
                Ok(with_hf_auth(context.settings, request).await.send().await?)
            }
            Self::Source { client, bearer, .. } => {
                send_source_url_with_redirects(
                    context.settings,
                    url,
                    client,
                    *bearer,
                    range.as_deref(),
                )
                .await
            }
        }
    }
}

/// Download a single file to `dest` (resumable via HTTP Range), reporting transfer
/// progress and rejecting a truncated response. `label` names the file in the
/// size-mismatch error.
#[allow(clippy::too_many_arguments)]
async fn download_file_inner(
    context: &DownloadContext<'_>,
    url: &str,
    dest: &Path,
    expected_size: Option<u64>,
    label: &str,
    progress: &mut DownloadProgress<'_>,
    transport: &DownloadTransport<'_>,
    mut resume: DownloadResumeState,
) -> WorkerResult<Option<String>> {
    let mut expected_size = expected_size;
    let mut restarted_after_416 = false;
    // The digest of the bytes this call has written so far and how many: a resume within this
    // call continues it instead of re-reading the whole partial from disk. Only a partial that
    // existed before this call (or one whose length no longer matches) is hashed from disk.
    let mut carried_hash: Option<(Sha256, u64)> = None;
    // A fresh download discards any earlier partial first, so every byte a resume below continues
    // from was written by this download.
    if context.fresh_download {
        let removed_bytes = remove_incomplete_download(dest, expected_size).await?;
        if removed_bytes > 0 {
            progress.discard_started_bytes(removed_bytes);
        }
    }
    // Forward-progress watchdog (independent of the network-error resume policy above):
    // a hung-but-alive stream is abort-and-resumed as often as it keeps advancing, and
    // only a source wedged at the same offset for MAX_STALL_RESUMES_WITHOUT_PROGRESS
    // consecutive windows gives up. `last_stall_bytes` starts at 0 so the FIRST stall
    // never counts as no-progress (any partial file already beats it).
    loop {
        let existing_bytes = existing_download_bytes(dest, expected_size).await?;
        if expected_size.is_some_and(|size| existing_bytes == size)
            && tokio::fs::try_exists(dest).await?
        {
            return Ok(None);
        }
        resume.attempt_started(existing_bytes);
        let mut response = match transport.send(context, url, existing_bytes).await {
            Ok(response) => response,
            Err(error) => {
                if resume.resume_after_failure(existing_bytes).await {
                    continue;
                }
                return Err(error);
            }
        };
        let status = response.status();
        if status == StatusCode::RANGE_NOT_SATISFIABLE && existing_bytes > 0 {
            let total = response
                .headers()
                .get(header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(|value| value.strip_prefix("bytes */"))
                .and_then(|value| value.parse::<u64>().ok());
            if total.is_some_and(|total| {
                total == existing_bytes
                    && total <= transport.max_bytes()
                    && expected_size
                        .map(|expected| expected == total)
                        .unwrap_or(true)
            }) {
                return Ok(None);
            }
            // Missing/contradictory totals are no proof of completeness. Restart once
            // without Range, never promote the unverified partial on a bare 416.
            if !restarted_after_416 {
                tokio::fs::remove_file(dest).await?;
                progress.reset_to_on_disk(0);
                restarted_after_416 = true;
                continue;
            }
            // The source still ends short of the declared size after a restart: report the sizes,
            // not the bare 416. The partial is kept for a later retry.
            if let (Some(total), Some(expected)) = (total, expected_size) {
                return Err(WorkerError::InvalidPayload(download_size_mismatch_message(
                    label, total, expected,
                )));
            }
        }
        if !status.is_success() {
            response.error_for_status()?;
            return Err(WorkerError::InvalidPayload(format!(
                "download returned unexpected HTTP status {status}"
            )));
        }
        let appending = existing_bytes > 0 && status == StatusCode::PARTIAL_CONTENT;
        if existing_bytes > 0 && !appending {
            progress.reset_to_on_disk(0);
        }
        let range_size = if status == StatusCode::PARTIAL_CONTENT {
            let range = response
                .headers()
                .get(header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok());
            let (start, end, total) = range.and_then(parse_content_range).ok_or_else(|| {
                WorkerError::InvalidPayload("download returned an invalid Content-Range".into())
            })?;
            if start != existing_bytes
                || expected_size
                    .zip(total)
                    .is_some_and(|(size, total)| size != total)
                || response
                    .content_length()
                    .is_some_and(|length| length != end - start + 1)
            {
                return Err(WorkerError::InvalidPayload(
                    "download returned a different resume range".into(),
                ));
            }
            total
        } else {
            None
        };
        let response_size = if let Some(remaining) = response.content_length() {
            Some(
                remaining
                    .checked_add(if appending { existing_bytes } else { 0 })
                    .ok_or_else(|| {
                        WorkerError::InvalidPayload(
                            "download declared an overflowing length".into(),
                        )
                    })?,
            )
        } else {
            None
        };
        expected_size = expected_size.or(range_size).or(response_size);
        if expected_size.is_some_and(|total| total > transport.max_bytes())
            || existing_bytes > transport.max_bytes()
        {
            return Err(WorkerError::InvalidPayload(format!(
                "{label} exceeds the {} limit",
                format_bytes(transport.max_bytes())
            )));
        }
        if progress.total_bytes.is_none() {
            progress.total_bytes = expected_size;
        }
        let mut hasher = match carried_hash.take() {
            Some((hasher, hashed)) if appending && hashed == existing_bytes => hasher,
            _ if appending => download_hash_state(context, dest).await?,
            _ => Sha256::new(),
        };
        let mut written_bytes = if appending { existing_bytes } else { 0 };
        let mut output = if appending {
            tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dest)
                .await?
        } else {
            tokio::fs::File::create(dest).await?
        };
        let mut interval = tokio::time::interval(progress.report_interval());
        interval.set_missed_tick_behavior(MissedTickBehavior::Delay);
        // A tokio interval's first tick is immediate; consume it so the first chunk
        // doesn't spuriously fire a zero-byte progress report before any transfer.
        interval.tick().await;
        // Give this connection a fresh stall window: the time spent (re)issuing the
        // request must not count against forward progress.
        progress.reset_stall_clock();
        let mut transfer_error = None;
        let mut stalled = false;
        loop {
            tokio::select! {
                chunk = response.chunk() => {
                    match chunk {
                        Ok(Some(chunk)) => {
                            let next = written_bytes.saturating_add(chunk.len() as u64);
                            if next > transport.max_bytes() || expected_size.is_some_and(|expected| next > expected) {
                                drop(output);
                                let _ = tokio::fs::remove_file(dest).await;
                                return Err(WorkerError::InvalidPayload(format!("{label} exceeds its declared size or byte limit")));
                            }
                            output.write_all(&chunk).await?;
                            hasher.update(&chunk);
                            written_bytes = next;
                            progress.record_transferred(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
                        }
                        Ok(None) => break,
                        Err(error) => {
                            transfer_error = Some(WorkerError::from(error));
                            break;
                        }
                    }
                }
                _ = interval.tick() => {
                    report_download_progress(context, progress).await?;
                    // A live-but-hung stream (bytes trickling in under HTTP_READ_TIMEOUT
                    // yet never advancing) is caught here and abort-and-resumed below.
                    if resume.stall_timeout
                        .is_some_and(|timeout| progress.is_stalled(timeout, DOWNLOAD_STALL_MIN_PROGRESS))
                    {
                        stalled = true;
                        break;
                    }
                }
            }
        }
        output.flush().await?;
        carried_hash = Some((hasher.clone(), written_bytes));
        if stalled {
            // Resume from the bytes already on disk. As long as each stalled attempt
            // advances the on-disk count, keep going; only a source stuck at the same
            // offset for consecutive windows is fatal.
            let on_disk = existing_download_bytes(dest, expected_size).await?;
            resume.record_stall(label, on_disk)?;
            continue;
        }
        if let Some(error) = transfer_error {
            let written = tokio::fs::metadata(dest).await?.len();
            if let Some(expected) = expected_size {
                if written == expected {
                    return Ok(Some(sceneworks_core::hashing::hex(&hasher.finalize())));
                }
                if written < expected && resume.resume_after_failure(written).await {
                    continue;
                }
            }
            if expected_size.is_none() && resume.resume_after_failure(written).await {
                continue;
            }
            return Err(error);
        }
        // A truncated transfer (e.g. the server closes the stream at what looks like a
        // clean EOF) would otherwise be treated as success and the bad file only surface
        // as an opaque load failure later. When the expected size is known, verify it.
        // Short files are preserved so a later retry can resume them; overlong files are
        // discarded because appending would only move them farther away from the target.
        if let Some(expected) = expected_size {
            let written = tokio::fs::metadata(dest).await?.len();
            if written == expected {
                return Ok(Some(sceneworks_core::hashing::hex(&hasher.finalize())));
            }
            if written < expected && resume.resume_after_failure(written).await {
                continue;
            }
            if written > expected {
                let _ = tokio::fs::remove_file(dest).await;
            }
            return Err(WorkerError::InvalidPayload(download_size_mismatch_message(
                label, written, expected,
            )));
        }
        return Ok(Some(sceneworks_core::hashing::hex(&hasher.finalize())));
    }
}

async fn remove_incomplete_download(path: &Path, expected_size: Option<u64>) -> WorkerResult<u64> {
    let Ok(metadata) = tokio::fs::metadata(path).await else {
        return Ok(0);
    };
    let existing_bytes = metadata.len();
    if expected_size
        .map(|expected| metadata.len() != expected)
        .unwrap_or(true)
    {
        tokio::fs::remove_file(path).await?;
        return Ok(existing_bytes);
    }
    Ok(0)
}

fn format_bytes_with_exact(value: u64) -> String {
    format!("{} ({value} bytes)", format_bytes(value))
}

fn download_size_mismatch_message(label: &str, actual: u64, expected: u64) -> String {
    let delta = actual.abs_diff(expected);
    let direction = if actual < expected {
        "missing"
    } else {
        "extra"
    };
    format!(
        "{label} download ended at {} but expected {}; {} {}.",
        format_bytes_with_exact(actual),
        format_bytes_with_exact(expected),
        format_bytes_with_exact(delta),
        direction
    )
}

/// Download a Hugging Face snapshot as a flat file tree under `target_dir`. Used by
/// the model-import flow, which intentionally populates the app's import store.
pub(crate) async fn download_snapshot(
    context: &DownloadContext<'_>,
    target_dir: &Path,
    snapshot: &HuggingFaceSnapshot,
    progress: &mut DownloadProgress<'_>,
) -> WorkerResult<()> {
    tokio::fs::create_dir_all(target_dir).await?;
    for file in &snapshot.files {
        check_download_cancel(context).await?;
        let target_path = safe_join(target_dir, &file.path)?;
        if let Some(parent) = target_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let _lock = DownloadLock::acquire_async(&target_path).await?;
        progress
            .record_existing_file(&target_path, file.size)
            .await?;
        download_file(
            context,
            &file.download_url,
            &target_path,
            file.size,
            file.sha256.as_deref(),
            &file.path,
            progress,
        )
        .await?;
    }
    Ok(())
}

/// Download a Hugging Face snapshot into the standard hub cache layout under
/// `repo_dir` (`models--<org>--<name>`): content lands in `blobs/<etag>`, the
/// checkpoint is materialized as `snapshots/<commit>/<path>` (a relative symlink to
/// its blob on Unix, a hardlink to the blob on Windows — see [`link_blob`] — or a
/// copy where neither is available), and `refs/<rev>` records the
/// commit. This matches `huggingface_hub`, so HF-sourced downloads dedupe with other
/// tools and the Python loader instead of duplicating into the private app store
/// (sc-1904).
pub(crate) async fn download_snapshot_into_cache(
    context: &DownloadContext<'_>,
    repo_dir: &Path,
    revision: &str,
    snapshot: &HuggingFaceSnapshot,
    progress: &mut DownloadProgress<'_>,
) -> WorkerResult<String> {
    let blobs_dir = repo_dir.join("blobs");
    tokio::fs::create_dir_all(&blobs_dir).await?;
    // A no-redirect client so the metadata HEAD reads huggingface.co's headers
    // (X-Repo-Commit, and X-Linked-Etag for LFS) rather than the CDN's after a
    // redirect — exactly how huggingface_hub resolves an etag/commit.
    let meta_client = apply_download_timeouts(
        reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()),
    )
    .build()?;
    let mut commit: Option<String> = None;
    let mut placements: Vec<(
        String,
        String,
        Option<String>,
        Option<gen_core::ArtifactDigestAttestation>,
    )> = Vec::with_capacity(snapshot.files.len());

    for file in &snapshot.files {
        check_download_cancel(context).await?;
        let head = with_hf_auth(context.settings, meta_client.head(&file.download_url))
            .await
            .send()
            .await?;
        let reported_commit = header_value(&head, "x-repo-commit");
        if revision.len() == 40
            && revision.bytes().all(|b| b.is_ascii_hexdigit())
            && reported_commit
                .as_deref()
                .is_some_and(|sha| sha != revision)
        {
            return Err(WorkerError::InvalidPayload(
                "Hugging Face resolved a different immutable revision".into(),
            ));
        }
        if commit.is_none() {
            commit = reported_commit;
        }
        let etag = header_value(&head, "x-linked-etag")
            .or_else(|| header_value(&head, "etag"))
            .and_then(|value| normalize_etag(&value))
            .unwrap_or_else(|| blob_fallback_name(&file.path));
        let blob_path = safe_join(&blobs_dir, &etag)?;
        let _lock = DownloadLock::acquire_async(&blob_path).await?;
        progress.record_existing_file(&blob_path, file.size).await?;
        let proven = download_file(
            context,
            &file.download_url,
            &blob_path,
            file.size,
            // The blob is named by its etag (= the LFS sha256), and the tree API
            // reports the same digest as `lfs.oid`; verify the content against it.
            file.sha256.as_deref(),
            &file.path,
            progress,
        )
        .await?;
        placements.push((file.path.clone(), etag, file.sha256.clone(), proven));
    }

    // Materialize the snapshot once every blob is present: refs/<rev> -> commit and
    // snapshots/<commit>/<path> -> ../../blobs/<etag>.
    let commit = commit.unwrap_or_else(|| revision.to_owned());
    // Confine both the `refs/<rev>` pointer and the `snapshots/<commit>` root to the repo cache dir
    // before writing anything: `revision` is payload-supplied over the LAN jobs API (epic 4484), and
    // `commit` falls back to it when the upstream omits `X-Repo-Commit`, so a `..`/absolute value
    // would otherwise write the receipt pointer and materialize the snapshot tree OUTSIDE the cache
    // (sc-13583). Real revisions are `main` or a 40-hex commit — a single, traversal-free component —
    // so `safe_join` (which rejects any non-`Normal` component, exactly like the per-file join below)
    // is a no-op for every legitimate download.
    let refs_dir = repo_dir.join("refs");
    tokio::fs::create_dir_all(&refs_dir).await?;
    tokio::fs::write(safe_join(&refs_dir, revision)?, commit.as_bytes()).await?;
    let snapshot_dir = safe_join(&repo_dir.join("snapshots"), &commit)?;
    for (relpath, etag, expected_sha256, proven) in &placements {
        let link = safe_join(&snapshot_dir, relpath)?;
        if let Some(parent) = link.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        if tokio::fs::symlink_metadata(&link).await.is_ok() {
            let _ = tokio::fs::remove_file(&link).await;
        }
        let depth = link
            .parent()
            .and_then(|parent| parent.strip_prefix(repo_dir).ok())
            .map(|relative| relative.components().count())
            .unwrap_or(2);
        let mut rel_target = PathBuf::new();
        for _ in 0..depth {
            rel_target.push("..");
        }
        rel_target.push("blobs");
        rel_target.push(etag);
        // A blob this download proved places its entry without reading it again, and hands the
        // same proof to the entry's load seal. Anything that cannot be proven unchanged falls back
        // to the ordinary placement and its re-verification below.
        if let Some(proven) = proven {
            if place_proven_snapshot_entry(
                context.settings,
                &blobs_dir.join(etag),
                &rel_target,
                &link,
                proven,
            )
            .await
            {
                continue;
            }
        }
        if !link_blob(&blobs_dir.join(etag), &rel_target, &link).await {
            // Copy fallback (a Windows hardlink failure across the blob/snapshot pair): a multi-GB
            // blob copy can outlast the stale-worker timeout just like the hash above, so keep the
            // worker heartbeating through it rather than letting the finalize phase get swept
            // (sc-13856 / GitHub #1690).
            let blob = blobs_dir.join(etag);
            let dest = link.clone();
            let handle = crate::load_progress::spawn_blocking(move || -> WorkerResult<()> {
                std::fs::copy(&blob, &dest)
                    .map(|_| ())
                    .map_err(WorkerError::Io)
            });
            heartbeat_while_blocking(
                context.api,
                context.settings,
                context.job_id,
                "blob copy",
                handle,
            )
            .await?;
        }
        verify_snapshot_entry(
            context,
            &blobs_dir.join(etag),
            &link,
            expected_sha256.as_deref(),
            relpath,
            progress,
        )
        .await?;
    }
    Ok(commit)
}

fn header_value(response: &reqwest::Response, name: &str) -> Option<String> {
    response
        .headers()
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// Strip the surrounding quotes and any weak-validator prefix HTTP/HF put around an
/// ETag, leaving the bare blob name huggingface_hub uses.
fn normalize_etag(raw: &str) -> Option<String> {
    let value = raw.trim();
    let value = if let Some(weak) = value.strip_prefix("W/") {
        weak.strip_prefix('"')?.strip_suffix('"')?
    } else if value.starts_with('"') {
        value.strip_prefix('"')?.strip_suffix('"')?
    } else {
        // HF metadata also exposes bare digest identifiers in X-Linked-Etag.
        value
    };
    // One bounded portable component; exclude Windows device names and alternate streams.
    let reserved = value
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    let device = matches!(reserved.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (reserved.len() == 4
            && (reserved.starts_with("COM") || reserved.starts_with("LPT"))
            && reserved.as_bytes()[3].is_ascii_digit());
    (!value.is_empty()
        && value.len() <= 128
        && value != "."
        && value != ".."
        && !value.ends_with('.')
        && !device
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_')))
    .then(|| value.to_owned())
}

fn blob_fallback_name(path: &str) -> String {
    format!(
        "path-{}",
        sceneworks_core::hashing::sha256_bytes(path.as_bytes())
    )
}

/// When a snapshot entry is not the blob itself — a Windows hard link, or the copy fallback —
/// verify the entry once more at download time and record that verdict under the entry's own
/// path, the one admission and the worker resolve. The blob's own verdict cannot stand in: every
/// blob is verified before any entry is linked, and creating a hard link moves the change time,
/// the only stamp field that sees a same-length rewrite with the modified time restored. So on
/// Windows each downloaded file is read twice here (as a blob, then as its entry), and the first
/// job after the download reads none. A symlinked entry (Unix) resolves to the blob and needs
/// nothing. A mismatch fails the download with the usual integrity error.
pub(crate) async fn verify_snapshot_entry(
    context: &DownloadContext<'_>,
    blob: &Path,
    entry: &Path,
    expected_sha256: Option<&str>,
    label: &str,
    progress: &DownloadProgress<'_>,
) -> WorkerResult<()> {
    let (Ok(blob), Ok(entry_real)) = (std::fs::canonicalize(blob), std::fs::canonicalize(entry))
    else {
        return Ok(());
    };
    let Some(expected_sha256) = expected_sha256 else {
        return Ok(());
    };
    if blob == entry_real {
        return Ok(());
    }
    if tokio::fs::metadata(entry).await?.len() >= VERIFY_PROGRESS_MIN_BYTES {
        let _ = update_job(
            context.api,
            context.job_id,
            progress.verifying_payload(label),
        )
        .await;
    }
    verify_file_sha256(
        context.api,
        context.settings,
        context.job_id,
        entry,
        expected_sha256,
        label,
    )
    .await
    .map(|_| ())
}

/// Materialize a snapshot entry pointing at its blob, returning whether it
/// succeeded (the caller copies when it does not). On Unix this is a relative
/// symlink, mirroring huggingface_hub so HF tools dedupe with this cache. On
/// Windows it is a **hardlink** to the absolute blob instead: the candle worker
/// process cannot traverse the relative `snapshots/<rev>/… -> ../blobs/<etag>`
/// symlinks — the open fails with `ERROR_UNTRUSTED_MOUNT_POINT` (os error 448, see
/// [`crate::model_jobs::downloaded_model_detection_io_error_is_inconclusive`]) — so
/// every model load died at the first file read. A hardlink is a plain directory
/// entry to the same blob data (no reparse point, same volume by construction, still
/// deduped) and reads fine. (`model_jobs::huggingface_snapshot_dir` repairs caches
/// that were already downloaded as symlinks, e.g. by `huggingface_hub`.)
async fn link_blob(blob_abs: &Path, rel_target: &Path, link: &Path) -> bool {
    #[cfg(windows)]
    {
        let _ = rel_target;
        tokio::fs::hard_link(blob_abs, link).await.is_ok()
    }
    #[cfg(unix)]
    {
        let _ = blob_abs;
        tokio::fs::symlink(rel_target, link).await.is_ok()
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (blob_abs, rel_target, link);
        false
    }
}

/// Place the snapshot entry for a blob this download proved, carrying that proof instead of
/// reading the file again, and record it for admission and for the entry's first load seal.
///
/// Windows hard-links through the blob's load seal ([`gen_core::PinnedWeightsFile::hard_link_with_check`]):
/// adding a link moves the shared file's change time, which every stamp reads as drift, so the
/// seal performs the link itself and proves nothing but that moved. Unix symlinks as
/// [`link_blob`] does; the entry resolves to the blob, which must still be the proven one.
///
/// Returns false, leaving no entry behind, whenever the blob cannot be shown unchanged since its
/// proof; the caller's ordinary placement and re-verification then run instead.
async fn place_proven_snapshot_entry(
    settings: &Settings,
    blob: &Path,
    rel_target: &Path,
    link: &Path,
    proven: &gen_core::ArtifactDigestAttestation,
) -> bool {
    let Some(entry_seal) = place_proven_entry(blob, rel_target, link, proven).await else {
        if tokio::fs::symlink_metadata(link).await.is_ok() {
            let _ = tokio::fs::remove_file(link).await;
        }
        return false;
    };
    record_sealed_entry_for_admission(&settings.data_dir, link, &entry_seal);
    true
}

/// Record a sealed entry's digest in admission's hash-once record (keyed on the entry's real path:
/// the blob itself behind a Unix symlink, the entry for a Windows hard link).
///
/// The record must describe the SEALED file, not whatever occupies the path when it is stamped, so
/// the seal is proven unchanged AFTER the observation: a replacement or retarget landing before the
/// observation fails that check and records nothing, and one landing after it is caught by the
/// record's own since-observation check. Nothing recorded means admission simply verifies by
/// reading, as before.
pub(crate) fn record_sealed_entry_for_admission(
    data_dir: &Path,
    entry: &Path,
    seal: &gen_core::PinnedWeightsFile,
) -> bool {
    if !data_dir.is_absolute() {
        return false;
    }
    let cache = sceneworks_core::verified_source_cache::VerifiedSourceCache::for_data_dir(data_dir);
    let Ok(observed) = std::fs::canonicalize(entry).and_then(|real| cache.observe(&real)) else {
        return false;
    };
    if seal.ensure_unchanged().is_err() {
        return false;
    }
    let Ok(sha) = seal.require_content_sha256() else {
        return false;
    };
    let digest = sceneworks_core::hashing::hex(sha);
    matches!(
        cache.record_hashed(observed, &format!("sha256:{digest}")),
        Ok(true)
    )
}

async fn place_proven_entry(
    blob: &Path,
    rel_target: &Path,
    link: &Path,
    proven: &gen_core::ArtifactDigestAttestation,
) -> Option<gen_core::PinnedWeightsFile> {
    // The blob must still be exactly the file its download proved.
    let blob_seal = seed_load_seal(blob, proven)?;
    let link = std::path::absolute(link).ok()?;
    #[cfg(windows)]
    let target = {
        let _ = rel_target;
        blob_seal.hard_link_with_check(&link, || Ok(())).ok()?
    };
    #[cfg(unix)]
    let target = {
        tokio::fs::symlink(rel_target, &link).await.ok()?;
        blob_seal
    };
    #[cfg(not(any(unix, windows)))]
    let target: gen_core::PinnedWeightsFile = {
        let _ = (rel_target, blob_seal);
        return None;
    };
    // The entry must resolve to that same proven file object, unchanged, before its own load seal
    // may carry the digest.
    let entry =
        gen_core::ArtifactDigestAttestation::capture(&link, *proven.content_sha256()).ok()?;
    if entry.target_fingerprint() != target.target_fingerprint() {
        return None;
    }
    // A capture that drifted before redemption makes `pin_attested` read the entry instead; only a
    // seal of the proven bytes may stand in for the snapshot entry's verification.
    gen_core::PinnedWeightsFile::pin_attested(&link, &entry)
        .ok()
        .filter(|seal| seal.content_sha256() == Some(proven.content_sha256()))
}

pub(crate) async fn download_lora_source_url(
    context: &DownloadContext<'_>,
    source_url: &str,
    target_dir: &Path,
) -> WorkerResult<()> {
    download_source_url(
        context,
        source_url,
        target_dir,
        "LoRA",
        context.settings.max_lora_url_bytes,
    )
    .await
}

pub(crate) async fn download_model_source_url(
    context: &DownloadContext<'_>,
    source_url: &str,
    target_dir: &Path,
) -> WorkerResult<()> {
    download_source_url(
        context,
        source_url,
        target_dir,
        "Model",
        context.settings.max_model_url_bytes,
    )
    .await
}

pub(crate) async fn download_source_url(
    context: &DownloadContext<'_>,
    source_url: &str,
    target_dir: &Path,
    source_label: &str,
    max_bytes: u64,
) -> WorkerResult<()> {
    let url =
        parse_lora_source_url_with_private(source_url, context.settings.allow_private_lora_urls)
            .map_err(|error| WorkerError::InvalidPayload(error.message().to_owned()))?;
    let file_name = lora_source_url_file_name(source_url)
        .map_err(|error| WorkerError::InvalidPayload(error.message().to_owned()))?;
    tokio::fs::create_dir_all(target_dir).await?;
    let target_path = target_dir.join(file_name);

    // Attach a stored credential matching the source host. Bearer tokens ride an
    // Authorization header (dropped on cross-origin redirects below); query tokens
    // are baked into the request URL and never carried onto a redirect target. The
    // secret is resolved lazily (env/file-store, or the macOS desktop socket on
    // first use) so a no-credential install never touches the keychain (sc-5891).
    let credential = crate::credentials_ipc::resolve_credential_for_host(
        context.settings,
        url.host_str().unwrap_or_default(),
    )
    .await;
    let request_url = match &credential {
        Some(cred) if cred.scheme == CredentialScheme::Query => {
            let mut authed = url.clone();
            authed.query_pairs_mut().append_pair("token", &cred.token);
            authed.to_string()
        }
        _ => source_url.to_owned(),
    };
    let bearer = match &credential {
        Some(cred) if cred.scheme == CredentialScheme::Bearer => Some(cred.token.as_str()),
        _ => None,
    };

    let client = source_url_client_for_request(context.settings, &request_url).await?;
    let total_bytes = lora_source_content_length(&client, &request_url, bearer)
        .await
        .map_err(|error| redact_source_url_error("sourceUrl HEAD failed", error))?;
    if total_bytes.is_some_and(|total| total > max_bytes) {
        return Err(WorkerError::InvalidPayload(format!(
            "{source_label} sourceUrl exceeds the {} limit",
            format_bytes(max_bytes)
        )));
    }
    let _lock = DownloadLock::acquire_async(&target_path).await?;
    let partial = partial_download_path(&target_path);
    let _partial_lock = DownloadLock::acquire_async(&partial).await?;
    if let Ok(metadata) = tokio::fs::metadata(&target_path).await {
        if !metadata.is_file() {
            return Err(WorkerError::InvalidPayload(
                "sourceUrl destination is not a file".into(),
            ));
        }
        if total_bytes.is_some_and(|total| metadata.len() == total) {
            // A complete existing entry remains available throughout verification.
            let progress = DownloadProgress::new(
                source_label,
                metadata.len(),
                total_bytes,
                progress_report_interval(context.settings),
            );
            verify_completed_download(
                context,
                &target_path,
                total_bytes,
                None,
                None,
                source_label,
                &progress,
            )
            .await?;
            return Ok(());
        }
        if !context.fresh_download
            && metadata.len() <= max_bytes
            && total_bytes
                .map(|total| metadata.len() < total)
                .unwrap_or(true)
            && !tokio::fs::try_exists(&partial).await?
        {
            // Legacy final paths may be either partials or a previous complete
            // version. Copy their resume candidate; never remove the old entry
            // before a verified replacement succeeds.
            let source = target_path.clone();
            let staging = partial.clone();
            let task = crate::load_progress::spawn_blocking(move || -> WorkerResult<()> {
                std::fs::copy(source, staging)?;
                Ok(())
            });
            heartbeat_while_blocking(
                context.api,
                context.settings,
                context.job_id,
                "source staging copy",
                task,
            )
            .await?;
        }
        // Unknown/mismatched legacy targets are never cache hits. The shared
        // stream must establish completion before replacing the visible entry.
    }
    let started_bytes = existing_download_bytes(&partial, total_bytes).await?;
    let mut progress = DownloadProgress::new(
        source_label,
        started_bytes,
        total_bytes,
        progress_report_interval(context.settings),
    );
    let transport = DownloadTransport::Source {
        client: &client,
        bearer,
        max_bytes,
    };
    let streamed_digest = download_file_inner(
        context,
        &request_url,
        &partial,
        total_bytes,
        source_label,
        &mut progress,
        &transport,
        DownloadResumeState::new()?,
    )
    .await
    .map_err(|error| redact_source_url_error("sourceUrl transfer failed", error))?;
    settle_racy_download_mtime(&partial);
    let verified = verify_completed_download_inner(
        context,
        &partial,
        total_bytes,
        None,
        streamed_digest.as_deref(),
        source_label,
        &progress,
    )
    .await?;
    sync_completed_partial(&partial).await?;
    promote_partial_download(&partial, &target_path).await?;
    sync_parent_directory(&target_path).await?;
    if let Some(verdict) = verified.partial_verdict {
        record_promoted_download(&context.settings.data_dir, verdict, &target_path);
    }
    Ok(())
}

fn redact_reqwest_source_url_error(context: &str, error: reqwest::Error) -> WorkerError {
    WorkerError::InvalidPayload(format!("{context}: {}", error.without_url()))
}

fn redact_source_url_error(context: &str, error: WorkerError) -> WorkerError {
    match error {
        WorkerError::Http(error) => redact_reqwest_source_url_error(context, error),
        other => other,
    }
}

/// Maximum redirect hops to follow on an authenticated source-URL download.
const MAX_SOURCE_URL_REDIRECTS: usize = 5;

/// The stored credential whose host matches `host` (case-insensitive exact match),
/// or `None` when nothing matches.
pub(crate) fn credential_for_host<'a>(
    settings: &'a Settings,
    host: &str,
) -> Option<&'a WorkerCredential> {
    let host = host.trim().to_ascii_lowercase();
    if host.is_empty() {
        return None;
    }
    settings
        .credentials
        .iter()
        .find(|credential| credential.host == host)
}

/// GET `initial_url`, manually following up to `MAX_SOURCE_URL_REDIRECTS` hops
/// (the download client uses `Policy::none()` so we control each hop). Every
/// redirect target is re-validated for SSRF (scheme + host/DNS), then fetched
/// with a client pinned to the validated socket addresses. The bearer
/// `Authorization` header is dropped on any cross-origin hop so a token never
/// leaks to a CDN. Returns the final non-redirect response without
/// `error_for_status`, so the caller can still inspect
/// `RANGE_NOT_SATISFIABLE`.
async fn send_source_url_with_redirects(
    settings: &Settings,
    initial_url: &str,
    initial_client: &reqwest::Client,
    bearer: Option<&str>,
    range_header: Option<&str>,
) -> WorkerResult<reqwest::Response> {
    let mut current_url = initial_url.to_owned();
    let mut bearer = bearer.map(str::to_owned);
    let mut client = initial_client.clone();
    for _ in 0..=MAX_SOURCE_URL_REDIRECTS {
        let mut request = client.get(&current_url);
        if let Some(token) = &bearer {
            request = request.bearer_auth(token);
        }
        if let Some(range) = range_header {
            request = request.header(header::RANGE, range);
        }
        let response = request.send().await?;
        if !response.status().is_redirection() {
            return Ok(response);
        }
        let location = response
            .headers()
            .get(header::LOCATION)
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "sourceUrl redirect was missing a Location header".to_owned(),
                )
            })?;
        let base = reqwest::Url::parse(&current_url)
            .map_err(|_| WorkerError::InvalidPayload("sourceUrl was invalid".to_owned()))?;
        let next = base.join(location).map_err(|_| {
            WorkerError::InvalidPayload("sourceUrl redirect target was invalid".to_owned())
        })?;
        if !matches!(next.scheme(), "http" | "https")
            || !next.username().is_empty()
            || next.password().is_some()
        {
            return Err(WorkerError::InvalidPayload(
                "sourceUrl redirect must use http or https".to_owned(),
            ));
        }
        if !same_origin(&base, &next) {
            // Never carry the bearer token across a scheme, host, or port change.
            bearer = None;
        }
        current_url = next.to_string();
        client = source_url_client_for_url(settings, &next).await?;
    }
    Err(WorkerError::InvalidPayload(
        "sourceUrl exceeded the redirect limit".to_owned(),
    ))
}

async fn source_url_client_for_request(
    settings: &Settings,
    request_url: &str,
) -> WorkerResult<reqwest::Client> {
    let url = reqwest::Url::parse(request_url)
        .map_err(|_| WorkerError::InvalidPayload("sourceUrl was invalid".to_owned()))?;
    source_url_client_for_url(settings, &url).await
}

async fn source_url_client_for_url(
    settings: &Settings,
    url: &reqwest::Url,
) -> WorkerResult<reqwest::Client> {
    let validated_addrs = validate_lora_url_dns(settings, url).await?;
    build_source_url_client(url, validated_addrs.as_deref())
}

pub(crate) fn build_source_url_client(
    url: &reqwest::Url,
    validated_addrs: Option<&[SocketAddr]>,
) -> WorkerResult<reqwest::Client> {
    build_pinned_source_url_client(
        url,
        validated_addrs,
        &PublicSourceUrlFetchOptions::default(),
    )
}

pub(crate) use sceneworks_core::public_source_fetch::PublicSourceUrlFetchOptions;

fn map_public_source_fetch_error(
    error: sceneworks_core::public_source_fetch::PublicSourceFetchError,
) -> WorkerError {
    match error {
        sceneworks_core::public_source_fetch::PublicSourceFetchError::Invalid(detail) => {
            WorkerError::InvalidPayload(detail)
        }
        sceneworks_core::public_source_fetch::PublicSourceFetchError::Http(detail) => {
            WorkerError::Http(detail)
        }
        sceneworks_core::public_source_fetch::PublicSourceFetchError::Io(error) => {
            WorkerError::Io(error)
        }
    }
}

/// Fetch one untrusted, public image URL from a metadata dataset into memory.
///
/// LAION rows are third-party input, so this path intentionally ignores the
/// `allow_private_lora_urls` escape hatch: both the initial URL and every
/// redirect are DNS-pinned and rejected when they resolve to a private address.
/// The byte ceiling is enforced from both Content-Length and the streamed body.
pub(crate) async fn fetch_public_source_url_bytes(
    source_url: &str,
    max_bytes: usize,
) -> WorkerResult<Vec<u8>> {
    sceneworks_core::public_source_fetch::fetch_public_source_url_bytes(source_url, max_bytes)
        .await
        .map_err(map_public_source_fetch_error)
}

pub(crate) async fn fetch_public_source_url_bytes_with_options(
    source_url: &str,
    options: &PublicSourceUrlFetchOptions,
) -> WorkerResult<Vec<u8>> {
    sceneworks_core::public_source_fetch::fetch_public_source_url_bytes_with_options(
        source_url, options,
    )
    .await
    .map_err(map_public_source_fetch_error)
}

#[cfg(test)]
fn parse_public_dataset_url(source_url: &str) -> WorkerResult<reqwest::Url> {
    sceneworks_core::public_source_fetch::parse_public_dataset_url(source_url)
        .map_err(map_public_source_fetch_error)
}

#[cfg(test)]
async fn read_bounded_public_source_response(
    response: &mut reqwest::Response,
    max_bytes: usize,
) -> WorkerResult<Vec<u8>> {
    sceneworks_core::public_source_fetch::read_bounded_public_source_response(response, max_bytes)
        .await
        .map_err(map_public_source_fetch_error)
}

#[cfg(test)]
async fn bounded_public_source_url_client_with_resolver<F, Fut>(
    url: &reqwest::Url,
    options: &PublicSourceUrlFetchOptions,
    resolver: F,
) -> WorkerResult<reqwest::Client>
where
    F: FnOnce(String, u16) -> Fut,
    Fut: Future<Output = std::io::Result<Vec<SocketAddr>>>,
{
    sceneworks_core::public_source_fetch::bounded_public_source_url_client_with_resolver(
        url, options, resolver,
    )
    .await
    .map_err(map_public_source_fetch_error)
}

async fn bounded_source_url_addresses<F, Fut>(
    url: &reqwest::Url,
    timeout: Duration,
    resolver: F,
) -> WorkerResult<Vec<SocketAddr>>
where
    F: FnOnce(String, u16) -> Fut,
    Fut: Future<Output = std::io::Result<Vec<SocketAddr>>>,
{
    sceneworks_core::public_source_fetch::bounded_source_url_addresses(url, timeout, resolver)
        .await
        .map_err(map_public_source_fetch_error)
}

#[cfg(test)]
fn build_public_source_url_client(
    url: &reqwest::Url,
    addrs: &[SocketAddr],
    options: &PublicSourceUrlFetchOptions,
) -> WorkerResult<reqwest::Client> {
    build_pinned_source_url_client(url, Some(addrs), options)
}

fn build_pinned_source_url_client(
    url: &reqwest::Url,
    addrs: Option<&[SocketAddr]>,
    options: &PublicSourceUrlFetchOptions,
) -> WorkerResult<reqwest::Client> {
    sceneworks_core::public_source_fetch::build_pinned_source_url_client(url, addrs, options)
        .map_err(map_public_source_fetch_error)
}

#[cfg(test)]
mod public_source_url_tests {
    use super::*;
    use axum::body::{Body, Bytes};
    use axum::http::{header::CONTENT_LENGTH, Response};
    use axum::routing::get;
    use axum::Router;
    use std::convert::Infallible;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    const SYSTEM_PROXY_CHILD_ENV: &str = "SCENEWORKS_DATASET_PROXY_CHILD";

    #[test]
    fn dataset_url_parser_accepts_endpoint_urls_without_safe_filenames() {
        for url in [
            "https://example.com",
            "https://example.com/",
            "https://example.com/images/",
            "https://example.com/object%2Fkey?X-Amz-Signature=a%2Fb%2Bc",
            "https://example.com/%E2%9C%93?token=signed",
        ] {
            assert_eq!(
                parse_public_dataset_url(url)
                    .expect("valid dataset endpoint")
                    .as_str(),
                reqwest::Url::parse(url).expect("fixture URL").as_str()
            );
        }
    }

    #[test]
    fn dataset_url_parser_and_redirects_reject_malicious_targets() {
        for url in [
            "file:///etc/passwd",
            "ftp://example.com/image",
            "http://user:secret@example.com/",
            "http://localhost/",
            "http://catalog.local/",
            "http://127.0.0.1/",
            "http://[::ffff:10.0.0.1]/",
            "https://",
        ] {
            assert!(parse_public_dataset_url(url).is_err(), "{url} must fail");
        }
        let base =
            parse_public_dataset_url("https://example.com/start/").expect("public redirect base");
        for location in [
            "http://127.0.0.1/admin",
            "http://[fec0::1]/admin",
            "http://[2001:0000:0a00:0001:0000:0000:f5ff:fffe]/admin",
            "http://[2001:0000:0808:0808:0000:0000:fefe:fefe]/admin",
            "//user:secret@example.net/image",
            "file:///etc/passwd",
        ] {
            let target = base.join(location).expect("syntactically valid redirect");
            assert!(
                parse_public_dataset_url(target.as_str()).is_err(),
                "{location} redirect must fail"
            );
        }
        let public_v6_redirect = base
            .join("https://[2606:4700:4700::1111]/image")
            .expect("global IPv6 redirect");
        assert!(parse_public_dataset_url(public_v6_redirect.as_str()).is_ok());
    }

    #[tokio::test]
    async fn dataset_fetch_rejects_private_targets_and_credentials() {
        let options = PublicSourceUrlFetchOptions {
            connect_timeout: Duration::from_millis(100),
            read_timeout: Duration::from_millis(100),
            hop_timeout: Duration::from_millis(100),
            ..PublicSourceUrlFetchOptions::default()
        };
        for url in [
            "http://127.0.0.1/image.png",
            "http://[::1]/image.png",
            "http://user:secret@example.com/image.png",
            "file:///etc/passwd",
        ] {
            assert!(
                fetch_public_source_url_bytes_with_options(url, &options)
                    .await
                    .is_err(),
                "{url} must be rejected"
            );
        }
    }

    #[tokio::test]
    async fn response_reader_enforces_declared_and_streamed_byte_caps() {
        let app = Router::new()
            .route(
                "/declared",
                get(|| async {
                    Response::builder()
                        .header(CONTENT_LENGTH, "1024")
                        .body(Body::from(vec![0_u8; 1024]))
                        .expect("response")
                }),
            )
            .route(
                "/chunked",
                get(|| async {
                    let chunks = futures_util::stream::iter([
                        Ok::<_, Infallible>(Bytes::from_static(b"1234")),
                        Ok::<_, Infallible>(Bytes::from_static(b"5678")),
                    ]);
                    Response::new(Body::from_stream(chunks))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let address = listener.local_addr().expect("address");
        let server = crate::load_progress::spawn(async move {
            axum::serve(listener, app).await.expect("serve");
        });
        let client = reqwest::Client::new();

        let mut declared = client
            .get(format!("http://{address}/declared"))
            .send()
            .await
            .expect("declared response");
        let error = read_bounded_public_source_response(&mut declared, 8)
            .await
            .expect_err("declared cap");
        assert!(error.to_string().contains("limit"));

        let mut chunked = client
            .get(format!("http://{address}/chunked"))
            .send()
            .await
            .expect("chunked response");
        let error = read_bounded_public_source_response(&mut chunked, 6)
            .await
            .expect_err("streamed cap");
        assert!(error.to_string().contains("limit"));
        server.abort();
    }

    #[tokio::test]
    async fn dataset_client_pins_the_validated_address_set() {
        let app = Router::new().route("/", get(|| async { "pinned" }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let address = listener.local_addr().expect("address");
        let server = crate::load_progress::spawn(async move {
            axum::serve(listener, app).await.expect("serve");
        });
        let url = reqwest::Url::parse(&format!(
            "http://catalog-source.invalid:{}/",
            address.port()
        ))
        .expect("URL");
        let options = PublicSourceUrlFetchOptions::default();
        let client = build_public_source_url_client(&url, &[address], &options)
            .expect("build pinned client");
        let body = client
            .get(url)
            .send()
            .await
            .expect("pinned request")
            .text()
            .await
            .expect("body");
        assert_eq!(body, "pinned");
        server.abort();
    }

    #[test]
    fn dataset_client_ignores_system_proxy() {
        let output = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "downloads::public_source_url_tests::dataset_client_ignores_system_proxy_child",
                "--nocapture",
            ])
            .env(SYSTEM_PROXY_CHILD_ENV, "1")
            .output()
            .expect("run isolated proxy child");
        assert!(
            output.status.success(),
            "isolated proxy child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn dataset_client_ignores_system_proxy_child() {
        if std::env::var_os(SYSTEM_PROXY_CHILD_ENV).is_none() {
            return;
        }
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
            .block_on(async {
                let target_app = Router::new().route("/", get(|| async { "target" }));
                let target_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("target bind");
                let target_address = target_listener.local_addr().expect("target address");
                let target_server = crate::load_progress::spawn(async move {
                    axum::serve(target_listener, target_app)
                        .await
                        .expect("target serve");
                });

                let proxy_hits = Arc::new(AtomicU64::new(0));
                let proxy_app = Router::new().fallback({
                    let proxy_hits = Arc::clone(&proxy_hits);
                    move || {
                        let proxy_hits = Arc::clone(&proxy_hits);
                        async move {
                            proxy_hits.fetch_add(1, Ordering::SeqCst);
                            "proxy"
                        }
                    }
                });
                let proxy_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("proxy bind");
                let proxy_address = proxy_listener.local_addr().expect("proxy address");
                let proxy_server = crate::load_progress::spawn(async move {
                    axum::serve(proxy_listener, proxy_app)
                        .await
                        .expect("proxy serve");
                });
                let proxy_url = format!("http://{proxy_address}");
                let _env = crate::test_env::EnvVars::set(&[
                    ("ALL_PROXY", proxy_url.as_str()),
                    ("all_proxy", proxy_url.as_str()),
                    ("HTTPS_PROXY", proxy_url.as_str()),
                    ("https_proxy", proxy_url.as_str()),
                    ("HTTP_PROXY", proxy_url.as_str()),
                    ("http_proxy", proxy_url.as_str()),
                    ("NO_PROXY", ""),
                    ("no_proxy", ""),
                ]);

                let url = reqwest::Url::parse(&format!(
                    "http://catalog-source.invalid:{}/",
                    target_address.port()
                ))
                .expect("URL");
                let options = PublicSourceUrlFetchOptions {
                    connect_timeout: Duration::from_millis(500),
                    read_timeout: Duration::from_millis(500),
                    hop_timeout: Duration::from_millis(500),
                    ..PublicSourceUrlFetchOptions::default()
                };

                // Prove the child environment really routes an ordinary
                // reqwest client through the local proxy.
                let control = reqwest::Client::builder()
                    .resolve_to_addrs(url.host_str().expect("host"), &[target_address])
                    .build()
                    .expect("control client");
                assert_eq!(
                    control
                        .get(url.clone())
                        .send()
                        .await
                        .expect("control request")
                        .text()
                        .await
                        .expect("control body"),
                    "proxy"
                );
                assert_eq!(proxy_hits.load(Ordering::SeqCst), 1);

                let pinned = build_public_source_url_client(&url, &[target_address], &options)
                    .expect("pinned client");
                assert_eq!(
                    pinned
                        .get(url)
                        .send()
                        .await
                        .expect("pinned request")
                        .text()
                        .await
                        .expect("pinned body"),
                    "target"
                );
                assert_eq!(
                    proxy_hits.load(Ordering::SeqCst),
                    1,
                    "no-proxy client must not contact the system proxy"
                );
                target_server.abort();
                proxy_server.abort();
            });
    }

    #[tokio::test]
    async fn dataset_dns_resolution_is_bounded_by_connect_timeout() {
        let url = reqwest::Url::parse("https://stalled-resolver.example/image").expect("URL");
        let options = PublicSourceUrlFetchOptions {
            connect_timeout: Duration::from_millis(10),
            ..PublicSourceUrlFetchOptions::default()
        };
        let started = Instant::now();
        let error =
            bounded_public_source_url_client_with_resolver(&url, &options, |_host, _port| async {
                std::future::pending::<std::io::Result<Vec<SocketAddr>>>().await
            })
            .await
            .expect_err("resolver must time out");
        assert!(error.to_string().contains("DNS resolution timed out"));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn dataset_resolver_blocks_non_global_ipv6_and_preserves_global_results() {
        let url = reqwest::Url::parse("https://resolved-source.example/image.png").expect("URL");
        let options = PublicSourceUrlFetchOptions::default();
        for blocked in [
            "::",
            "::1",
            "100::",
            "64:ff9b:1::1",
            "fc00::1",
            "fe80::1",
            "febf:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "fec0::",
            "feff:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "ff00::1",
            "2001:0000:0a00:0001:0000:0000:f5ff:fffe",
            "2001:0000:0808:0808:0000:0000:fefe:fefe",
            "2001:2::",
            "2001:5::",
            "2001:db8::1",
            "3fff::1",
        ] {
            let address = blocked.parse::<IpAddr>().expect("blocked fixture");
            let error = bounded_public_source_url_client_with_resolver(
                &url,
                &options,
                move |_host, port| async move { Ok(vec![SocketAddr::new(address, port)]) },
            )
            .await
            .expect_err("non-global resolver result must fail");
            assert!(
                error.to_string().contains("host is not allowed"),
                "{blocked} must be rejected: {error}"
            );
        }

        for public in [
            "64:ff9b::101:101",
            "2001:20::1",
            "2001:4860:4860::8888",
            "2606:4700:4700::1111",
        ] {
            let address = public.parse::<IpAddr>().expect("public fixture");
            bounded_public_source_url_client_with_resolver(
                &url,
                &options,
                move |_host, port| async move { Ok(vec![SocketAddr::new(address, port)]) },
            )
            .await
            .expect("global resolver result must build a pinned client");
        }
    }
}

pub(crate) async fn lora_source_content_length(
    client: &reqwest::Client,
    request_url: &str,
    bearer: Option<&str>,
) -> WorkerResult<Option<u64>> {
    let mut request = client.head(request_url);
    if let Some(token) = bearer {
        request = request.bearer_auth(token);
    }
    let response = request.send().await?;
    if response.status().is_success() {
        return Ok(response.content_length().filter(|value| *value > 0));
    }
    // A redirecting or auth-gated download endpoint (e.g. Civit.ai) can't report a
    // size via HEAD; fall back to the streamed GET response's content length.
    if response.status().is_redirection() {
        return Ok(None);
    }
    if matches!(
        response.status(),
        StatusCode::METHOD_NOT_ALLOWED
            | StatusCode::NOT_IMPLEMENTED
            | StatusCode::FORBIDDEN
            | StatusCode::UNAUTHORIZED
    ) {
        return Ok(None);
    }
    response.error_for_status()?;
    Ok(None)
}

fn parse_content_range(value: &str) -> Option<(u64, u64, Option<u64>)> {
    let (range, total) = value.strip_prefix("bytes ")?.split_once('/')?;
    let (start, end) = range.split_once('-')?;
    let (start, end): (u64, u64) = (start.parse().ok()?, end.parse().ok()?);
    end.checked_sub(start)?.checked_add(1)?;
    let total = if total == "*" {
        None
    } else {
        Some(total.parse::<u64>().ok()?)
    };
    (start <= end && total.map(|total| end < total).unwrap_or(true)).then_some((start, end, total))
}

pub(crate) async fn validate_lora_url_dns(
    settings: &Settings,
    url: &reqwest::Url,
) -> WorkerResult<Option<Vec<SocketAddr>>> {
    if settings.allow_private_lora_urls {
        return Ok(None);
    }
    Ok(Some(
        bounded_source_url_addresses(url, HTTP_CONNECT_TIMEOUT, |host, port| async move {
            tokio::net::lookup_host((host.as_str(), port))
                .await
                .map(|addresses| addresses.collect())
        })
        .await?,
    ))
}

pub(crate) async fn report_download_progress(
    context: &DownloadContext<'_>,
    progress: &DownloadProgress<'_>,
) -> WorkerResult<()> {
    heartbeat(
        context.api,
        context.settings,
        WorkerStatus::Busy,
        Some(context.job_id),
    )
    .await?;
    // The progress POST already returns the job snapshot; read `cancel_requested`
    // off it instead of issuing a separate GET per tick (sc-8806). Cancel only
    // trips on a successful POST that confirms the request, so a transient API
    // failure can never be misread as a user cancel (same posture as sc-4174).
    let job = update_job(context.api, context.job_id, progress.payload()).await?;
    if job.cancel_requested {
        mark_job_canceled(context.api, context.job_id, context.cancel_message).await?;
        return Err(WorkerError::Canceled(context.cancel_message.to_owned()));
    }
    Ok(())
}

async fn check_download_cancel(context: &DownloadContext<'_>) -> WorkerResult<()> {
    if cancel_requested_peek(context.api, context.job_id).await {
        mark_job_canceled(context.api, context.job_id, context.cancel_message).await?;
        return Err(WorkerError::Canceled(context.cancel_message.to_owned()));
    }
    Ok(())
}

pub(crate) struct DownloadProgress<'a> {
    repo: &'a str,
    started_bytes: u64,
    transferred_bytes: u64,
    total_bytes: Option<u64>,
    started_at: Instant,
    report_interval: Duration,
    /// Downloaded-byte count at the last point the stall watchdog observed at least
    /// [`DOWNLOAD_STALL_MIN_PROGRESS`] of forward progress.
    stall_checkpoint_bytes: u64,
    /// When [`Self::stall_checkpoint_bytes`] was last advanced; its `elapsed()` is the
    /// time this transfer has gone without meaningful progress.
    stall_checkpoint_at: Instant,
}

impl<'a> DownloadProgress<'a> {
    pub(crate) fn new(
        repo: &'a str,
        started_bytes: u64,
        total_bytes: Option<u64>,
        report_interval: Duration,
    ) -> Self {
        let now = Instant::now();
        Self {
            repo,
            started_bytes,
            transferred_bytes: 0,
            total_bytes,
            started_at: now,
            report_interval,
            stall_checkpoint_bytes: started_bytes,
            stall_checkpoint_at: now,
        }
    }

    fn downloaded_bytes(&self) -> u64 {
        self.started_bytes.saturating_add(self.transferred_bytes)
    }

    fn record_transferred(&mut self, bytes: u64) {
        self.transferred_bytes = self.transferred_bytes.saturating_add(bytes);
    }

    /// Add only the bytes already present for the exact snapshot file about to be handled.
    ///
    /// Snapshot callers used to seed `started_bytes` from the whole destination directory. That is
    /// incorrect for filtered Hugging Face repositories: downloading `q4/*` would count cached q8,
    /// bf16, and stale blobs in the numerator while [`HuggingFaceSnapshot::total_bytes`] contained
    /// only q4 in the denominator. Account after taking the per-file download lock so a peer cannot
    /// change the target between the size check and the cache-hit/resume decision.
    async fn record_existing_file(
        &mut self,
        path: &Path,
        expected_size: Option<u64>,
    ) -> WorkerResult<()> {
        let bytes = existing_download_bytes(path, expected_size).await?;
        self.started_bytes = self.started_bytes.saturating_add(bytes);
        Ok(())
    }

    /// Reset the stall watchdog to "made progress just now", granting the next
    /// (re)connect a full stall window before it can be judged hung. Called at the
    /// start of each attempt so the idle gap spent re-issuing the request is not
    /// counted against the transfer.
    fn reset_stall_clock(&mut self) {
        self.stall_checkpoint_bytes = self.downloaded_bytes();
        self.stall_checkpoint_at = Instant::now();
    }

    /// Advance the stall checkpoint when at least `min_progress` bytes have moved since
    /// it was last set, then report whether the transfer has now gone a full `timeout`
    /// without that much progress — i.e. it is hung and should be abort-and-resumed. A
    /// byte-at-a-time trickle never clears `min_progress`, so it is correctly flagged
    /// as stalled, unlike a naive "time since last byte" check.
    fn is_stalled(&mut self, timeout: Duration, min_progress: u64) -> bool {
        let current = self.downloaded_bytes();
        if current.saturating_sub(self.stall_checkpoint_bytes) >= min_progress {
            self.stall_checkpoint_bytes = current;
            self.stall_checkpoint_at = Instant::now();
        }
        self.stall_checkpoint_at.elapsed() >= timeout
    }

    fn discard_started_bytes(&mut self, bytes: u64) {
        self.started_bytes = self.started_bytes.saturating_sub(bytes);
    }

    /// Reconcile progress with the bytes that still exist after an HTTP server ignores
    /// a Range request and the destination is restarted with a full `200` response.
    /// Bytes transferred on an abandoned attempt must not count toward limits,
    /// progress, or the next stall window.
    fn reset_to_on_disk(&mut self, bytes: u64) {
        self.started_bytes = bytes;
        self.transferred_bytes = 0;
        self.stall_checkpoint_bytes = bytes;
        self.stall_checkpoint_at = Instant::now();
    }

    fn report_interval(&self) -> Duration {
        self.report_interval
    }

    fn payload(&self) -> ProgressRequest {
        download_progress_payload(
            self.repo,
            self.downloaded_bytes(),
            self.total_bytes,
            self.started_bytes,
            self.started_at.elapsed(),
        )
    }

    /// Progress payload for the post-download integrity check of one shard: the SAME transfer
    /// fraction [`Self::payload`] would report (so the bar holds where the download left it, never
    /// regressing) but with a "Verifying…" message, so a multi-GB SHA-256 that outlasts the
    /// stale-worker timeout reads as an active phase rather than a frozen "Downloading" bar
    /// (sc-13856 / GitHub #1690). Mirrors the fraction formula in [`download_progress_payload`].
    fn verifying_payload(&self, label: &str) -> ProgressRequest {
        let fraction = match self.total_bytes {
            Some(total) if total > 0 => {
                0.1 + (self.downloaded_bytes() as f64 / total as f64).clamp(0.0, 1.0) * 0.85
            }
            // No known total (or a zero-byte total): the transfer bar sits at its floor/complete
            // marker; keep verify near the top rather than snapping it around.
            Some(_) => 0.95,
            None => 0.1,
        };
        progress_payload(
            JobStatus::Downloading,
            ProgressStage::Downloading,
            fraction,
            &format!("Verifying {label} integrity."),
            None,
            None,
            None,
        )
    }
}

pub fn download_progress_payload(
    repo: &str,
    downloaded_bytes: u64,
    total_bytes: Option<u64>,
    started_bytes: u64,
    elapsed: Duration,
) -> ProgressRequest {
    let transferred_bytes = downloaded_bytes.saturating_sub(started_bytes);
    let elapsed_seconds = elapsed.as_secs_f64().max(0.001);
    let rate = transferred_bytes as f64 / elapsed_seconds;
    let eta_seconds = total_bytes.and_then(|total| {
        if rate > 0.0 {
            let remaining = total.saturating_sub(downloaded_bytes) as f64;
            Some(number_from_f64((remaining / rate).max(0.0)))
        } else {
            None
        }
    });

    let (progress, message) = if let Some(total) = total_bytes {
        let ratio = if total == 0 {
            1.0
        } else {
            (downloaded_bytes as f64 / total as f64).clamp(0.0, 1.0)
        };
        let remaining = total.saturating_sub(downloaded_bytes);
        (
            0.1 + ratio * 0.85,
            format!(
                "Downloading {repo}: {} of {} ({} left).",
                format_bytes(downloaded_bytes),
                format_bytes(total),
                format_bytes(remaining)
            ),
        )
    } else {
        (
            0.1,
            format!(
                "Downloading {repo}: {} written.",
                format_bytes(downloaded_bytes)
            ),
        )
    };

    progress_payload(
        JobStatus::Downloading,
        ProgressStage::Downloading,
        progress,
        &message,
        None,
        None,
        eta_seconds,
    )
}

/// sc-17626 (epic 17625) — the cache-only [`resolve_hf_component_file`] seam.
///
/// Not macOS-gated (unlike `ensure_cached_file_tests` below): the resolver compiles on every
/// platform, so its contract is checked on the Linux parity lane too.
#[cfg(test)]
mod resolve_hf_component_file_tests {
    use super::*;

    const PIN: &str = "3ed10b164a755c00b1a4d671dde95719c127e1a7";
    const OTHER_PIN: &str = "06e0c5e919918aeb7cec966a83ce6fe394feec5e";
    const REPO: &str = "SceneWorks/sam3-mlx";
    const FILE: &str = "model.safetensors";

    fn settings_at(data_dir: PathBuf) -> Settings {
        Settings {
            api_url: "http://127.0.0.1:0".to_owned(),
            config_dir: PathBuf::from("config"),
            worker_id: "sc-17626".to_owned(),
            is_child_worker: true,
            heartbeat_seconds: 5,
            huggingface_base_url: crate::DEFAULT_HUGGINGFACE_BASE_URL.to_owned(),
            max_lora_url_bytes: crate::DEFAULT_MAX_LORA_URL_BYTES,
            max_model_url_bytes: crate::DEFAULT_MAX_MODEL_URL_BYTES,
            backend_mlx_enabled: true,
            ..crate::Settings::for_test(data_dir)
        }
    }

    /// Write `file` into `models--…/snapshots/<revision>/`, the real HF hub layout.
    fn stage_snapshot_file(data_dir: &Path, revision: &str, file: &str) -> PathBuf {
        let snapshot = huggingface_repo_cache_path(data_dir, REPO)
            .expect("repo cache path resolves")
            .join("snapshots")
            .join(revision);
        std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
        let path = snapshot.join(file);
        std::fs::write(&path, b"hf-cache weights").expect("write staged file");
        path
    }

    /// Point `refs/main` at `revision`, the way an unpinned install leaves the cache.
    fn stage_refs_main(data_dir: &Path, revision: &str) {
        let refs = huggingface_repo_cache_path(data_dir, REPO)
            .expect("repo cache path resolves")
            .join("refs");
        std::fs::create_dir_all(&refs).expect("create refs dir");
        std::fs::write(refs.join("main"), revision).expect("write refs/main");
    }

    /// The happy path: a pinned revision reads that exact `snapshots/<sha>/`.
    #[test]
    fn resolves_a_pinned_snapshot_file() {
        let _env = crate::test_env::isolate_hf_cache();
        let data_dir = tempfile::tempdir().expect("temp data dir");
        let staged = stage_snapshot_file(data_dir.path(), PIN, FILE);

        let resolved =
            resolve_hf_component_file(&settings_at(data_dir.path().to_path_buf()), REPO, PIN, FILE);
        assert_eq!(resolved.as_deref(), Some(staged.as_path()));
    }

    /// An UNPINNED revision (`main`) takes the `refs/main`-preferring resolver.
    #[test]
    fn resolves_an_unpinned_revision_through_refs_main() {
        let _env = crate::test_env::isolate_hf_cache();
        let data_dir = tempfile::tempdir().expect("temp data dir");
        let staged = stage_snapshot_file(data_dir.path(), PIN, FILE);
        stage_refs_main(data_dir.path(), PIN);

        let resolved = resolve_hf_component_file(
            &settings_at(data_dir.path().to_path_buf()),
            REPO,
            "main",
            FILE,
        );
        assert_eq!(resolved.as_deref(), Some(staged.as_path()));
    }

    /// **The pin is a refusal, not a preference.** A request for pin A whose snapshot is NOT cached
    /// must resolve to nothing even though a fully materialized `refs/main` snapshot (pin B) sits
    /// right there. Falling through would hand back the mutable branch the pin exists to refuse
    /// (sc-9879 / sc-9682) — a resolver written with `.or_else(huggingface_snapshot_dir)` passes
    /// every other test in this module and fails only this one.
    #[test]
    fn refuses_to_fall_back_from_an_uncached_pin_to_refs_main() {
        let _env = crate::test_env::isolate_hf_cache();
        let data_dir = tempfile::tempdir().expect("temp data dir");
        stage_snapshot_file(data_dir.path(), OTHER_PIN, FILE);
        stage_refs_main(data_dir.path(), OTHER_PIN);

        let resolved =
            resolve_hf_component_file(&settings_at(data_dir.path().to_path_buf()), REPO, PIN, FILE);
        assert_eq!(
            resolved, None,
            "an uncached pin must not silently resolve to the refs/main snapshot"
        );
    }

    /// A component installed nowhere resolves to `None` — the input S10 turns into an actionable
    /// "install X from the Model Manager" error instead of a mid-render fetch.
    #[test]
    fn returns_none_when_the_component_is_not_installed() {
        let _env = crate::test_env::isolate_hf_cache();
        let data_dir = tempfile::tempdir().expect("temp data dir");
        let resolved =
            resolve_hf_component_file(&settings_at(data_dir.path().to_path_buf()), REPO, PIN, FILE);
        assert_eq!(resolved, None);
    }

    /// A traversing `file` cannot escape the snapshot.
    ///
    /// The `..` depth is load-bearing and was wrong on the first draft of this test: the snapshot
    /// root is `<data_dir>/cache/huggingface/hub/models--<slug>/snapshots/<PIN>/`, so escaping to
    /// `<data_dir>` takes SIX levels (PIN -> snapshots -> models-- -> hub -> huggingface -> cache).
    /// With four, the un-confined path lands on a directory that does not exist, `is_file()` is
    /// false either way, and the test passes with `safe_join` swapped for a plain `Path::join` —
    /// green while proving nothing.
    ///
    /// So the escape target is asserted reachable FIRST: `naive` is what an unconfined join would
    /// produce, and it really is a file. Only then does the `None` mean confinement.
    #[test]
    fn confines_a_traversing_component_file() {
        let _env = crate::test_env::isolate_hf_cache();
        let data_dir = tempfile::tempdir().expect("temp data dir");
        let snapshot = stage_snapshot_file(data_dir.path(), PIN, FILE)
            .parent()
            .expect("snapshot dir")
            .to_path_buf();
        let outside = data_dir.path().join("outside.safetensors");
        std::fs::write(&outside, b"host file").expect("write escape target");

        const TRAVERSAL: &str = "../../../../../../outside.safetensors";
        // What a plain `Path::join` would resolve to — proven to be a real file, so a resolver
        // without confinement WOULD hand it back and this test would fail.
        let naive = snapshot.join(TRAVERSAL);
        assert!(
            naive.is_file(),
            "the traversal must actually reach a real file, else this test proves nothing; \
             naive path was {}",
            naive.display()
        );

        let resolved = resolve_hf_component_file(
            &settings_at(data_dir.path().to_path_buf()),
            REPO,
            PIN,
            TRAVERSAL,
        );
        assert_eq!(resolved, None, "a traversing file name must not resolve");
    }
}

#[cfg(all(test, native_lane))]
mod atomic_cache_publication_tests {
    use super::*;
    use axum::{
        body::Body,
        http::{header::CONTENT_LENGTH, HeaderMap, Response, StatusCode},
        routing::get,
        Router,
    };
    use sha2::{Digest, Sha256};
    use std::{sync::Arc, time::Duration};

    fn test_settings(data_dir: PathBuf) -> Settings {
        Settings {
            api_url: "http://127.0.0.1:1".to_owned(),
            config_dir: PathBuf::from("config"),
            worker_id: "sc-21689".to_owned(),
            is_child_worker: true,
            heartbeat_seconds: 5,
            huggingface_base_url: crate::DEFAULT_HUGGINGFACE_BASE_URL.to_owned(),
            max_lora_url_bytes: crate::DEFAULT_MAX_LORA_URL_BYTES,
            max_model_url_bytes: crate::DEFAULT_MAX_MODEL_URL_BYTES,
            backend_mlx_enabled: true,
            ..crate::Settings::for_test(data_dir)
        }
    }

    async fn fixture_server(bytes: Vec<u8>) -> (String, tokio::task::JoinHandle<()>) {
        let bytes = Arc::new(bytes);
        let app = Router::new().route(
            "/component",
            get(move |headers: HeaderMap| {
                let bytes = bytes.clone();
                async move {
                    let start = headers
                        .get(reqwest::header::RANGE)
                        .and_then(|range| range.to_str().ok())
                        .and_then(|range| range.strip_prefix("bytes="))
                        .and_then(|range| range.strip_suffix('-'))
                        .and_then(|start| start.parse::<usize>().ok())
                        .unwrap_or(0)
                        .min(bytes.len());
                    let partial = start > 0;
                    let body = bytes[start..].to_vec();
                    let mut response = Response::builder()
                        .status(if partial {
                            StatusCode::PARTIAL_CONTENT
                        } else {
                            StatusCode::OK
                        })
                        .header(CONTENT_LENGTH, body.len().to_string());
                    if partial {
                        response = response.header(
                            reqwest::header::CONTENT_RANGE,
                            format!("bytes {start}-{} / {}", bytes.len() - 1, bytes.len())
                                .replace(" / ", "/"),
                        );
                    }
                    response.body(Body::from(body)).expect("fixture response")
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind fixture server");
        let address = listener.local_addr().expect("fixture address");
        let task = crate::load_progress::spawn(async move {
            axum::serve(listener, app).await.expect("serve fixture");
        });
        (format!("http://{address}/component"), task)
    }

    #[tokio::test]
    async fn source_url_resumes_a_live_stream_without_meaningful_progress() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = Arc::new((0..512).map(|i| (i % 251) as u8).collect::<Vec<_>>());
        let offsets = Arc::new(std::sync::Mutex::new(Vec::new()));
        let app = Router::new().route(
            "/component",
            get({
                let bytes = bytes.clone();
                let offsets = offsets.clone();
                move |headers: HeaderMap| {
                    let bytes = bytes.clone();
                    let offsets = offsets.clone();
                    async move {
                        let offset = headers.get(reqwest::header::RANGE).map(|range| {
                            range
                                .to_str()
                                .unwrap()
                                .strip_prefix("bytes=")
                                .unwrap()
                                .strip_suffix('-')
                                .unwrap()
                                .parse::<usize>()
                                .unwrap()
                        });
                        offsets.lock().unwrap().push(offset);
                        if let Some(offset) = offset {
                            assert!(offset > 0 && offset < bytes.len());
                            return Response::builder()
                                .status(StatusCode::PARTIAL_CONTENT)
                                .header(CONTENT_LENGTH, (bytes.len() - offset).to_string())
                                .header(
                                    reqwest::header::CONTENT_RANGE,
                                    format!("bytes {offset}-{}/{}", bytes.len() - 1, bytes.len()),
                                )
                                .body(Body::from(bytes[offset..].to_vec()))
                                .unwrap();
                        }
                        let total = bytes.len();
                        let stream = futures_util::stream::unfold(
                            (bytes, 0usize),
                            |(bytes, index)| async move {
                                if index == bytes.len() {
                                    return None;
                                }
                                if index > 0 {
                                    tokio::time::sleep(Duration::from_millis(10)).await;
                                }
                                let byte =
                                    axum::body::Bytes::copy_from_slice(&bytes[index..index + 1]);
                                Some((Ok::<_, std::io::Error>(byte), (bytes, index + 1)))
                            },
                        );
                        Response::builder()
                            .header(CONTENT_LENGTH, total.to_string())
                            .body(Body::from_stream(stream))
                            .unwrap()
                    }
                }
            }),
        );
        let source = crate::test_api_stub::serve(app).await + "/component";
        let stamp = "2026-12-18T00:00:00Z";
        let (api_url, _) = crate::test_api_stub::smoke_api(
            crate::test_api_stub::smoke_job("job-1", "download", None, None, "worker-1", stamp),
            crate::test_api_stub::smoke_worker("worker-1", "job-1", stamp),
            None,
        )
        .await;
        let settings = Settings {
            api_url,
            allow_private_lora_urls: true,
            worker_id: "worker-1".into(),
            ..test_settings(dir.path().to_owned())
        };
        let api = ApiClient::new(&settings);
        let client = source_url_client_for_request(&settings, &source)
            .await
            .unwrap();
        let context = DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        };
        let target = dir.path().join("component.partial");
        let length = bytes.len() as u64;
        let mut progress =
            DownloadProgress::new("source", 0, Some(length), Duration::from_millis(25));
        let transport = DownloadTransport::Source {
            client: &client,
            bearer: None,
            max_bytes: length,
        };
        let resume = DownloadResumeState {
            stall_timeout: Some(Duration::from_millis(250)),
            ..DownloadResumeState::new().unwrap()
        };
        let digest = tokio::time::timeout(
            Duration::from_secs(4),
            download_file_inner(
                &context,
                &source,
                &target,
                Some(length),
                "source",
                &mut progress,
                &transport,
                resume,
            ),
        )
        .await
        .expect("watchdog must resume before the trickle can finish")
        .unwrap();
        {
            let history = offsets.lock().unwrap();
            assert_eq!(history.len(), 2);
            assert_eq!(history[0], None);
            assert!(history[1].is_some_and(|offset| offset > 0 && offset < bytes.len()));
        }
        assert_eq!(
            tokio::fs::read(&target).await.unwrap(),
            bytes.as_ref().as_slice()
        );
        assert_eq!(
            digest,
            Some(format!("{:x}", Sha256::digest(bytes.as_ref())))
        );
    }

    async fn publish_fixture(target: &Path, url: &str, bytes: &[u8]) -> WorkerResult<PathBuf> {
        publish_fixture_with(target, url, bytes, false).await
    }

    /// [`publish_fixture`] as a `downloadAction: "fresh"` job (`fresh_download`) or not.
    async fn publish_fixture_with(
        target: &Path,
        url: &str,
        bytes: &[u8],
        fresh_download: bool,
    ) -> WorkerResult<PathBuf> {
        let settings = test_settings(target.parent().expect("target parent").to_path_buf());
        let api = ApiClient::new(&settings);
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .expect("fixture client");
        let context = DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "sc-21689-fixture",
            cancel_message: "fixture canceled",
            fresh_download,
        };
        ensure_cached_file_verified_atomically(
            &context,
            url,
            target,
            "imported SDXL fixture",
            Some(bytes.len() as u64),
            Some(&format!("{:x}", Sha256::digest(bytes))),
        )
        .await
    }

    #[tokio::test]
    async fn managed_digest_transfer_and_cache_reuse_reject_equal_length_wrong_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("predictor.safetensors");
        let good = b"correct learned predictor";
        let wrong = vec![b'x'; good.len()];
        let (url, server) = fixture_server(wrong.clone()).await;
        assert!(publish_fixture(&target, &url, good).await.is_err());
        assert!(
            !target.exists(),
            "wrong download must never become installed"
        );
        server.abort();
        let (url, server) = fixture_server(good.to_vec()).await;
        publish_fixture(&target, &url, good).await.unwrap();
        server.abort();
        // Correct cache reuse must work without a live transfer server.
        publish_fixture(&target, "http://127.0.0.1:1/no-network", good)
            .await
            .unwrap();
        std::fs::write(&target, wrong).unwrap();
        assert!(
            publish_fixture(&target, "http://127.0.0.1:1/no-network", good)
                .await
                .is_err()
        );
    }

    /// A verified cache hit is read once per host while its stamp holds; a same-size rewrite is
    /// read again and refused.
    #[tokio::test]
    async fn a_verified_cache_hit_is_not_read_again_until_it_changes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("predictor.safetensors");
        let good = b"correct learned predictor";
        let (url, server) = fixture_server(good.to_vec()).await;
        publish_fixture(&target, &url, good).await.expect("publish");
        server.abort();
        let settle = |path: &Path, modified: std::time::SystemTime| {
            std::fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(modified)
                .unwrap();
        };
        let settled = std::time::SystemTime::now() - Duration::from_secs(10);
        settle(&target, settled);
        let settings = test_settings(dir.path().to_path_buf());
        let api = ApiClient::new(&settings);
        let client = reqwest::Client::new();
        let context = DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "cache-hit",
            cancel_message: "canceled",
            fresh_download: false,
        };
        let expected = format!("{:x}", Sha256::digest(good));
        let check = || {
            cached_file_matches_expected(
                &context,
                &target,
                Some(good.len() as u64),
                Some(&expected),
            )
        };
        let real = std::fs::canonicalize(&target).unwrap();
        let hashes = || {
            CACHED_FILE_HASHES
                .lock()
                .unwrap()
                .get(&real)
                .copied()
                .unwrap_or(0)
        };
        let start = hashes();
        assert!(check().await.unwrap());
        assert_eq!(hashes(), start + 1, "the first check reads the file");
        assert!(check().await.unwrap());
        assert_eq!(
            hashes(),
            start + 1,
            "an unchanged cache hit is not read again"
        );
        // Same size with a new modification time and different bytes: re-hashed once and refused.
        std::fs::write(&target, vec![b'x'; good.len()]).unwrap();
        settle(
            &target,
            std::time::SystemTime::now() - Duration::from_secs(5),
        );
        assert!(!check().await.unwrap());
        assert_eq!(hashes(), start + 2);
    }

    /// AC1/AC2: a completed `.partial` download (`ensure_cached_file_verified_atomically` and
    /// `download_source_url`) writes its verified record after the rename into place, so the next
    /// job performs no hash; changing one byte with a new mtime causes exactly one re-hash.
    #[tokio::test]
    async fn completed_partial_download_writes_verified_record_for_next_job() {
        use sceneworks_core::verified_source_cache::{
            read_counts, SourceVerification, VerifiedSourceCache,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("predictor.safetensors");
        let good = b"correct learned predictor bytes";
        let (url, server) = fixture_server(good.to_vec()).await;
        publish_fixture(&target, &url, good).await.expect("publish");
        server.abort();

        let expected = format!("{:x}", Sha256::digest(good));
        let pinned = format!("sha256:{expected}");
        let real = std::fs::canonicalize(&target).unwrap();
        let cache = VerifiedSourceCache::for_data_dir(dir.path());
        let reads_before = read_counts::of(&real);
        assert_eq!(
            cache.verify(&real, &pinned, &|| Ok(())).unwrap(),
            SourceVerification::Reused,
            "next job reuses record written by completed .partial download without hashing"
        );
        assert_eq!(read_counts::of(&real), reads_before);

        // `cached_file_matches_expected` also reuses the record with zero additional hashes.
        let settings = test_settings(dir.path().to_path_buf());
        let api = ApiClient::new(&settings);
        let client = reqwest::Client::new();
        let context = DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "partial-reuse",
            cancel_message: "canceled",
            fresh_download: false,
        };
        let hashes_before = CACHED_FILE_HASHES
            .lock()
            .unwrap()
            .get(&real)
            .copied()
            .unwrap_or(0);
        assert!(cached_file_matches_expected(
            &context,
            &target,
            Some(good.len() as u64),
            Some(&expected),
        )
        .await
        .unwrap());
        assert_eq!(
            CACHED_FILE_HASHES
                .lock()
                .unwrap()
                .get(&real)
                .copied()
                .unwrap_or(0),
            hashes_before,
            "cached_file_matches_expected performed zero hashes after .partial promotion"
        );

        // Changing one byte with a new mtime causes exactly one re-hash.
        let mut altered = good.to_vec();
        altered[0] ^= 0x01;
        std::fs::write(&real, &altered).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&real)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - Duration::from_secs(3))
            .unwrap();
        let altered_pinned = format!("sha256:{:x}", Sha256::digest(&altered));
        assert_eq!(
            cache.verify(&real, &altered_pinned, &|| Ok(())).unwrap(),
            SourceVerification::Hashed
        );
        assert_eq!(read_counts::of(&real), reads_before + 1);
        assert_eq!(
            cache.verify(&real, &altered_pinned, &|| Ok(())).unwrap(),
            SourceVerification::Reused
        );
        assert_eq!(read_counts::of(&real), reads_before + 1);

        // `download_source_url` (.partial -> rename) also writes the verified record.
        let (source_url, source_server) = fixture_server(good.to_vec()).await;
        let mut source_settings = test_settings(dir.path().to_path_buf());
        source_settings.allow_private_lora_urls = true;
        let source_api = ApiClient::new(&source_settings);
        let source_context = DownloadContext {
            api: &source_api,
            client: &client,
            settings: &source_settings,
            job_id: "source-url-partial",
            cancel_message: "canceled",
            fresh_download: false,
        };
        let source_dir = dir.path().join("source-model");
        download_model_source_url(&source_context, &source_url, &source_dir)
            .await
            .expect("download_model_source_url");
        source_server.abort();
        let downloaded = std::fs::read_dir(&source_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.is_file())
            .expect("downloaded source file");
        let real_source = std::fs::canonicalize(&downloaded).unwrap();
        let source_reads = read_counts::of(&real_source);
        assert_eq!(
            cache.verify(&real_source, &pinned, &|| Ok(())).unwrap(),
            SourceVerification::Reused,
            "download_source_url .partial promotion writes verified record"
        );
        assert_eq!(read_counts::of(&real_source), source_reads);
    }

    /// A server that answers each request (honouring `Range: bytes=N-`) with the headers for the
    /// rest of `bytes`, sends at most `per_connection` of those bytes, then closes the connection
    /// mid-body, as a request cut by a timeout or a dropped link does. Counts connections.
    async fn dropping_server(
        bytes: Vec<u8>,
        per_connection: usize,
    ) -> (
        String,
        Arc<std::sync::atomic::AtomicUsize>,
        tokio::task::JoinHandle<()>,
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind dropping server");
        let address = listener.local_addr().expect("dropping server address");
        let connections = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = connections.clone();
        let bytes = Arc::new(bytes);
        let task = crate::load_progress::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let bytes = bytes.clone();
                let mut request = Vec::new();
                let mut buffer = [0_u8; 1024];
                while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                    match socket.read(&mut buffer).await {
                        Ok(0) | Err(_) => break,
                        Ok(read) => request.extend_from_slice(&buffer[..read]),
                    }
                }
                let request = String::from_utf8_lossy(&request).to_ascii_lowercase();
                let start = request
                    .lines()
                    .find_map(|line| line.strip_prefix("range: bytes="))
                    .and_then(|range| range.trim().strip_suffix('-'))
                    .and_then(|start| start.parse::<usize>().ok())
                    .unwrap_or(0)
                    .min(bytes.len());
                let rest = &bytes[start..];
                let head = if start > 0 {
                    format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\n\
                         Content-Range: bytes {start}-{}/{}\r\nConnection: close\r\n\r\n",
                        rest.len(),
                        bytes.len() - 1,
                        bytes.len()
                    )
                } else {
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        rest.len()
                    )
                };
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket
                    .write_all(&rest[..rest.len().min(per_connection)])
                    .await;
                let _ = socket.flush().await;
            }
        });
        (format!("http://{address}/component"), connections, task)
    }

    /// A transfer whose connection drops mid-body again and again still completes, resuming each
    /// time from the bytes on disk, and the finished file passes its digest check. The partial is
    /// hashed from disk once, for the bytes an earlier run left, not again on every resume.
    #[tokio::test]
    async fn a_download_resumes_through_repeated_mid_body_drops() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("model-00001-of-00002.safetensors");
        let bytes: Vec<u8> = (0..64 * 1024).map(|index| (index % 251) as u8).collect();
        // A partial from an earlier run: the only bytes this download hashes from disk.
        tokio::fs::write(partial_download_path(&target), &bytes[..4 * 1024])
            .await
            .expect("seed an earlier partial");
        let (url, connections, server) = dropping_server(bytes.clone(), 8 * 1024).await;
        publish_fixture(&target, &url, &bytes)
            .await
            .expect("every drop resumed and the digest verified");
        assert_eq!(tokio::fs::read(&target).await.expect("published"), bytes);
        let connections = connections.load(std::sync::atomic::Ordering::SeqCst);
        assert!(connections >= 8, "one connection per 8 KiB: {connections}");
        // Each resume continued the running digest: the partial was read once, for the earlier
        // run's bytes, never again after a drop.
        let rebuilds = HASH_STATE_REBUILDS
            .lock()
            .unwrap()
            .iter()
            .filter(|path| path.starts_with(dir.path()))
            .count();
        assert_eq!(rebuilds, 1, "{connections} connections");
        server.abort();
    }

    /// A source that keeps dropping without adding a byte is refused after
    /// [`MAX_NETWORK_RESUMES_WITHOUT_PROGRESS`] failures in a row, with the transport's cause in
    /// the error, and nothing is installed.
    #[tokio::test]
    async fn a_download_that_drops_without_progress_is_refused_after_the_bound() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("model-00001-of-00002.safetensors");
        let bytes = vec![7_u8; 4096];
        let (url, connections, server) = dropping_server(bytes.clone(), 0).await;
        let started = std::time::Instant::now();
        let error = publish_fixture(&target, &url, &bytes)
            .await
            .expect_err("a source that never sends a byte is refused")
            .to_string();
        // Each resume after a failure that added nothing waited out the backoff (1, 2 and 4
        // units; a unit is 1 ms in tests).
        let unit = DownloadResumeState::new().unwrap().network_backoff;
        assert!(started.elapsed() >= unit * 7, "{:?}", started.elapsed());
        assert_eq!(
            connections.load(std::sync::atomic::Ordering::SeqCst),
            1 + MAX_NETWORK_RESUMES_WITHOUT_PROGRESS as usize,
            "{error}"
        );
        assert!(
            error.starts_with("error decoding response body: "),
            "the cause is named: {error}"
        );
        assert!(!target.exists());
        server.abort();
    }

    /// A `downloadAction: "fresh"` download whose connection drops mid-body again and again
    /// resumes its own bytes and completes, and never continues the partial left before it
    /// started: that one holds wrong bytes, so continuing it would fail the digest check.
    #[tokio::test]
    async fn a_fresh_download_resumes_its_own_bytes_but_not_an_earlier_partial() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("model-00001-of-00002.safetensors");
        let bytes: Vec<u8> = (0..64 * 1024).map(|index| (index % 251) as u8).collect();
        tokio::fs::write(partial_download_path(&target), vec![b'x'; 20 * 1024])
            .await
            .expect("seed an earlier partial");
        let (url, connections, server) = dropping_server(bytes.clone(), 8 * 1024).await;
        publish_fixture_with(&target, &url, &bytes, true)
            .await
            .expect("the fresh download resumed its own bytes and verified");
        assert_eq!(tokio::fs::read(&target).await.expect("published"), bytes);
        let connections = connections.load(std::sync::atomic::Ordering::SeqCst);
        assert!(connections >= 8, "one connection per 8 KiB: {connections}");
        server.abort();
    }

    /// The resume schedule at its real scale: no wait after a failure that added bytes; 1 s, 2 s
    /// and 4 s before the first three resumes in a row that added none; then it gives up. Bytes
    /// added reset it.
    #[test]
    fn the_network_resume_backoff_doubles_and_is_bounded() {
        let mut resume = DownloadResumeState::new().unwrap();
        resume.network_backoff = NETWORK_RESUME_BACKOFF;
        resume.attempt_started(0);
        assert_eq!(resume.network_resume_delay(100), Some(Duration::ZERO));
        let seconds = |resume: &mut DownloadResumeState, on_disk| {
            resume.attempt_started(on_disk);
            resume
                .network_resume_delay(on_disk)
                .map(|delay| delay.as_secs())
        };
        assert_eq!(seconds(&mut resume, 100), Some(1));
        assert_eq!(seconds(&mut resume, 100), Some(2));
        assert_eq!(seconds(&mut resume, 100), Some(4));
        assert_eq!(
            seconds(&mut resume, 100),
            None,
            "three in a row is the bound"
        );
        let mut resume = DownloadResumeState::new().unwrap();
        resume.network_backoff = NETWORK_RESUME_BACKOFF;
        assert_eq!(seconds(&mut resume, 100), Some(1));
        resume.attempt_started(100);
        assert_eq!(resume.network_resume_delay(200), Some(Duration::ZERO));
        assert_eq!(
            seconds(&mut resume, 200),
            Some(1),
            "progress reset the backoff"
        );
    }

    /// Required fixture: an interrupted transfer resumes from the durable partial
    /// sibling, and never turns the target path into its transfer scratch space.
    #[tokio::test]
    async fn interrupted_download_resumes_from_partial_then_promotes_atomically() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("tokenizer.json");
        let bytes = b"imported SDXL component bytes".to_vec();
        let partial = partial_download_path(&target);
        tokio::fs::write(&partial, &bytes[..11])
            .await
            .expect("seed interrupted partial");
        let (url, server) = fixture_server(bytes.clone()).await;

        publish_fixture(&target, &url, &bytes)
            .await
            .expect("resume and promote");
        assert_eq!(
            tokio::fs::read(&target).await.expect("published bytes"),
            bytes
        );
        assert!(
            !partial.exists(),
            "the resumable scratch file is consumed only by successful promotion"
        );
        server.abort();
    }

    /// Required fixture: a same-size corrupt destination cannot pass as a cache hit
    /// when the pinned source declares an identity digest.
    #[tokio::test]
    async fn corrupt_existing_destination_is_replaced_after_verification() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("tokenizer.json");
        let bytes = b"verified imported SDXL bytes".to_vec();
        let corrupt = vec![b'x'; bytes.len()];
        tokio::fs::write(&target, corrupt)
            .await
            .expect("seed corrupt same-size destination");
        let (url, server) = fixture_server(bytes.clone()).await;

        publish_fixture(&target, &url, &bytes)
            .await
            .expect("replace corrupt cache entry");
        assert_eq!(
            tokio::fs::read(&target).await.expect("published bytes"),
            bytes
        );
        assert!(!partial_download_path(&target).exists());
        server.abort();
    }

    /// A completed entry still avoids a transfer, but only after its declared
    /// identity has been checked. The unreachable URL proves the verified cache
    /// hit happens before any network request.
    #[tokio::test]
    async fn verified_existing_destination_is_reused_without_downloading() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("tokenizer.json");
        let bytes = b"already verified imported SDXL bytes".to_vec();
        tokio::fs::write(&target, &bytes)
            .await
            .expect("seed verified destination");

        publish_fixture(&target, "http://127.0.0.1:1/unreachable", &bytes)
            .await
            .expect("verified cache hit");
        assert_eq!(tokio::fs::read(&target).await.expect("cached bytes"), bytes);
        assert!(!partial_download_path(&target).exists());
    }

    /// Required fixture: a fresh verified download publishes only its completed
    /// result at the destination and leaves no partial cache entry behind.
    #[tokio::test]
    async fn verified_download_promotes_to_destination_without_leaving_partial() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("nested").join("tokenizer.json");
        let bytes = b"successful imported SDXL promotion".to_vec();
        let (url, server) = fixture_server(bytes.clone()).await;

        publish_fixture(&target, &url, &bytes)
            .await
            .expect("fresh promotion");
        assert_eq!(
            tokio::fs::read(&target).await.expect("published bytes"),
            bytes
        );
        assert!(!partial_download_path(&target).exists());
        server.abort();
    }
    #[tokio::test]
    async fn unknown_size_digest_verified_cache_does_not_require_a_head_probe() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("verified");
        let bytes = b"verified cache bytes";
        tokio::fs::write(&target, bytes).await.unwrap();
        let settings = test_settings(dir.path().to_path_buf());
        let api = ApiClient::new(&settings);
        let client = streaming_download_client();
        let context = DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "fixture",
            cancel_message: "canceled",
            fresh_download: false,
        };
        let sha = format!("{:x}", Sha256::digest(bytes));
        for atomic in [false, true] {
            let result = if atomic {
                ensure_cached_file_verified_atomically(
                    &context,
                    "http://127.0.0.1:1/offline",
                    &target,
                    "fixture",
                    None,
                    Some(&sha),
                )
                .await
            } else {
                ensure_cached_file_verified(
                    &context,
                    "http://127.0.0.1:1/offline",
                    &target,
                    "fixture",
                    None,
                    Some(&sha),
                )
                .await
            };
            assert_eq!(result.unwrap(), target);
            assert_eq!(tokio::fs::read(&target).await.unwrap(), bytes);
        }
    }

    #[tokio::test]
    async fn unknown_size_existing_file_is_downloaded_and_head_errors_are_not_evidence() {
        for head_failure in [false, true] {
            let app = Router::new().route(
                "/component",
                get(|| async { b"verified replacement".to_vec() }).head(move || async move {
                    if head_failure {
                        StatusCode::BAD_GATEWAY
                    } else {
                        StatusCode::METHOD_NOT_ALLOWED
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let dir = tempfile::tempdir().unwrap();
            let target = dir.path().join("component");
            tokio::fs::write(&target, b"untrusted partial")
                .await
                .unwrap();
            let settings = test_settings(dir.path().to_path_buf());
            let api = ApiClient::new(&settings);
            let client = streaming_download_client();
            let context = DownloadContext {
                api: &api,
                client: &client,
                settings: &settings,
                job_id: "fixture",
                cancel_message: "canceled",
                fresh_download: false,
            };
            let result = ensure_cached_file_verified(
                &context,
                &format!("http://{address}/component"),
                &target,
                "fixture",
                None,
                None,
            )
            .await;
            if head_failure {
                assert!(result.is_err());
                assert_eq!(
                    tokio::fs::read(&target).await.unwrap(),
                    b"untrusted partial"
                );
            } else {
                result.unwrap();
                assert_eq!(
                    tokio::fs::read(&target).await.unwrap(),
                    b"verified replacement"
                );
            }
            server.abort();
        }
    }

    #[tokio::test]
    async fn both_single_hf_callers_share_resolution_and_verification() {
        use axum::Json;
        let bytes = b"single file bytes";
        let sha = format!("{:x}", Sha256::digest(bytes));
        let app = Router::new().route("/api/models/owner/repo/tree/main", get(move || {
            let sha = sha.clone(); async move { Json(serde_json::json!([{"type":"file", "path":"component", "size":bytes.len(), "lfs":{"oid":sha}}])) }
        })).route("/owner/repo/resolve/main/component", get(move || async move { bytes.to_vec() }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let mut settings = test_settings(dir.path().to_path_buf());
        settings.huggingface_base_url = format!("http://{address}");
        let api = ApiClient::new(&settings);
        let client = streaming_download_client();
        let context = DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "fixture",
            cancel_message: "canceled",
            fresh_download: false,
        };
        let target = dir.path().join("non-atomic");
        ensure_hf_cached_file(&context, "owner/repo", "main", "component", &target)
            .await
            .unwrap();
        assert_eq!(tokio::fs::read(&target).await.unwrap(), bytes);
        let target = dir.path().join("atomic");
        ensure_hf_cached_file_atomically(&context, "owner/repo", "main", "component", &target)
            .await
            .unwrap();
        assert_eq!(tokio::fs::read(&target).await.unwrap(), bytes);
        assert!(
            resolve_single_hf_file(&context, "owner/repo", "main", "missing")
                .await
                .is_err()
        );
        server.abort();
    }
}

#[cfg(all(test, target_os = "macos"))]
mod ensure_cached_file_tests {
    use super::{ensure_cached_file, DownloadContext};
    use crate::{
        ApiClient, Settings, DEFAULT_HUGGINGFACE_BASE_URL, DEFAULT_MAX_LORA_URL_BYTES,
        DEFAULT_MAX_MODEL_URL_BYTES,
    };

    /// sc-4283 / F-MLXW-22: when the target already exists, `ensure_cached_file`
    /// returns it without any network access (the cache-hit short-circuit shared
    /// by all the download-on-first-use weight fetchers). A bogus URL proves no
    /// request is made.
    #[tokio::test]
    async fn returns_existing_target_without_downloading() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("weights").join("model.safetensors");
        tokio::fs::create_dir_all(target.parent().unwrap())
            .await
            .expect("parent dir");
        tokio::fs::write(&target, b"already here")
            .await
            .expect("seed target");

        let client = reqwest::Client::new();
        let settings = Settings {
            api_url: "http://127.0.0.1:1".to_owned(),
            config_dir: dir.path().join("config"),
            worker_id: "test-worker".to_owned(),
            heartbeat_seconds: 5,
            huggingface_base_url: DEFAULT_HUGGINGFACE_BASE_URL.to_owned(),
            max_lora_url_bytes: DEFAULT_MAX_LORA_URL_BYTES,
            max_model_url_bytes: DEFAULT_MAX_MODEL_URL_BYTES,
            backend_mlx_enabled: true,
            ..crate::Settings::for_test(dir.path().join("data"))
        };
        let api = ApiClient::new(&settings);
        let context = DownloadContext {
            api: &api,
            client: &client,
            settings: &settings,
            job_id: "job-1",
            cancel_message: "canceled",
            fresh_download: false,
        };
        let resolved = ensure_cached_file(
            &context,
            "http://invalid.invalid/should-not-fetch",
            &target,
            "test weights",
            Some(12),
        )
        .await
        .expect("cache hit returns without downloading");
        assert_eq!(resolved, target);
        // Content untouched (no overwrite).
        assert_eq!(
            tokio::fs::read(&target).await.expect("read"),
            b"already here"
        );
    }
}

/// sc-11149 (F-001): every outbound download client MUST carry a connect + read
/// timeout so a server that accepts the TCP connection but never responds cannot
/// wedge the worker at `send().await` forever. reqwest exposes no getter for its
/// configured timeouts, so these tests pin the intent (the constants) and prove the
/// read-timeout mechanism actually fires against a stalled peer.
#[cfg(test)]
mod http_timeout_tests {
    use super::{
        apply_download_timeouts, streaming_download_client, HTTP_CONNECT_TIMEOUT, HTTP_READ_TIMEOUT,
    };
    use std::time::Duration;

    #[test]
    fn download_timeout_constants_are_bounded_and_ordered() {
        // Non-zero: a zero Duration would mean "no timeout" for connect and is a
        // footgun for read — guard against an accidental regression to that.
        assert!(HTTP_CONNECT_TIMEOUT > Duration::ZERO);
        assert!(HTTP_READ_TIMEOUT > Duration::ZERO);
        // The chunk-level read window is generous enough to outlast a slow-but-live
        // multi-GB stream, hence longer than the connect handshake budget.
        assert!(HTTP_READ_TIMEOUT >= HTTP_CONNECT_TIMEOUT);
    }

    #[test]
    fn streaming_client_builds() {
        // The `.expect(...)` in the constructor must never fire for the static config.
        let _client = streaming_download_client();
    }

    /// A server that accepts the connection and then goes silent must not hang the
    /// caller: with a read timeout, `send().await` returns an error rather than
    /// blocking forever (the exact pre-heartbeat wedge from the finding). The
    /// production read timeout is 60s; here we build the same client via the shared
    /// helper and override only the read window to keep the test fast.
    #[tokio::test]
    async fn request_to_a_stalled_server_times_out_instead_of_hanging() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback listener");
        let addr = listener.local_addr().expect("local addr");

        // Accept the connection but never send a byte of response.
        let server = crate::load_progress::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                // Hold the socket open, silent, well past the client's read timeout.
                tokio::time::sleep(Duration::from_secs(30)).await;
                drop(stream);
            }
        });

        let client = apply_download_timeouts(reqwest::Client::builder())
            .read_timeout(Duration::from_millis(400))
            .build()
            .expect("client builds");

        let started = std::time::Instant::now();
        let result = client.get(format!("http://{addr}/")).send().await;
        let elapsed = started.elapsed();

        assert!(
            result.is_err(),
            "a stalled server must surface a timeout error, not a response"
        );
        assert!(
            elapsed < Duration::from_secs(10),
            "the request should time out promptly (took {elapsed:?})"
        );

        server.abort();
    }
}

/// sc-download-hang: the forward-progress watchdog. `HTTP_READ_TIMEOUT` only catches a
/// *fully idle* stream (any received byte resets it), so a Hugging Face CDN edge that
/// dribbles bytes under that window keeps the transfer alive yet never advancing. These
/// tests pin the decision logic — advance-on-progress, flag-on-stall, reset-per-attempt
/// — that drives the abort-and-resume in `download_file_inner`.
#[cfg(test)]
mod stall_watchdog_tests {
    use super::{DownloadProgress, DOWNLOAD_STALL_MIN_PROGRESS};
    use std::time::Duration;

    fn progress() -> DownloadProgress<'static> {
        DownloadProgress::new("repo", 0, Some(1_000_000_000), Duration::from_millis(10))
    }

    /// A transfer that receives nothing is flagged stalled once the window elapses.
    #[test]
    fn flags_a_fully_idle_transfer() {
        let mut progress = progress();
        std::thread::sleep(Duration::from_millis(10));
        assert!(progress.is_stalled(Duration::from_millis(1), DOWNLOAD_STALL_MIN_PROGRESS));
    }

    /// The load-bearing case: a trickle *below* the progress threshold still counts as
    /// stalled, where a naive "time since last byte" check would be reset by every drip.
    #[test]
    fn flags_a_sub_threshold_trickle() {
        let mut progress = progress();
        // Far less than 1 MiB — exactly what a wedged CDN edge dribbles out.
        progress.record_transferred(64);
        std::thread::sleep(Duration::from_millis(10));
        assert!(progress.is_stalled(Duration::from_millis(1), DOWNLOAD_STALL_MIN_PROGRESS));
    }

    /// Real progress (≥ the threshold) advances the checkpoint, so a healthy transfer is
    /// never flagged even after a long elapsed time.
    #[test]
    fn ignores_a_healthy_transfer() {
        let mut progress = progress();
        std::thread::sleep(Duration::from_millis(10));
        progress.record_transferred(DOWNLOAD_STALL_MIN_PROGRESS);
        // The checkpoint advances on this call; with a generous window it is not stalled.
        assert!(!progress.is_stalled(Duration::from_secs(3600), DOWNLOAD_STALL_MIN_PROGRESS));
    }

    /// `reset_stall_clock` grants a resumed attempt a fresh window — the idle gap spent
    /// re-issuing the request must not immediately re-trip the watchdog.
    #[test]
    fn reset_grants_a_fresh_window() {
        let mut progress = progress();
        std::thread::sleep(Duration::from_millis(10));
        assert!(progress.is_stalled(Duration::from_millis(1), DOWNLOAD_STALL_MIN_PROGRESS));
        progress.reset_stall_clock();
        assert!(!progress.is_stalled(Duration::from_secs(3600), DOWNLOAD_STALL_MIN_PROGRESS));
    }
}

/// Snapshot progress must use the same selected-file scope as the snapshot total. In particular,
/// another precision tier in the shared Hugging Face `blobs/` directory is not progress toward the
/// tier currently being downloaded.
#[cfg(test)]
mod snapshot_progress_tests {
    use super::DownloadProgress;
    use std::time::Duration;

    #[tokio::test]
    async fn ignores_unrelated_cached_blobs() {
        let cache = tempfile::tempdir().expect("cache dir");
        let selected = cache.path().join("selected-blob");
        let unrelated = cache.path().join("unrelated-bf16-blob");
        std::fs::write(&selected, b"q4!").expect("selected partial blob");
        std::fs::write(&unrelated, vec![0_u8; 64]).expect("unrelated cached tier");

        let mut progress =
            DownloadProgress::new("owner/model", 0, Some(10), Duration::from_secs(5));
        progress
            .record_existing_file(&selected, Some(10))
            .await
            .expect("selected bytes are counted");

        let payload = progress.payload();
        assert!(
            payload.message.contains("3 B of 10 B (7 B left)"),
            "only the selected blob belongs in snapshot progress: {}",
            payload.message
        );
    }
}

#[cfg(test)]
mod managed_predictor_metadata_tests {
    use super::*;
    #[test]
    fn catalog_digest_is_injected_and_metadata_conflicts_are_refused() {
        let pin = sceneworks_core::managed_file::builtin_identities()
            .unwrap()
            .first()
            .unwrap();
        let file = SnapshotFile {
            path: pin.file.clone(),
            size: None,
            download_url: "http://invalid.invalid".into(),
            sha256: None,
        };
        let mut snapshot = HuggingFaceSnapshot { files: vec![file] };
        snapshot.enforce_managed_identity(pin).unwrap();
        assert_eq!(
            snapshot.files[0].sha256.as_deref(),
            Some(pin.sha256.as_str())
        );
        assert_eq!(snapshot.files[0].size, Some(pin.bytes));
        let mut bad = snapshot.clone();
        bad.files[0].sha256 = Some("0".repeat(64));
        assert!(bad.enforce_managed_identity(pin).is_err());
        let mut bad = snapshot.clone();
        bad.files[0].size = Some(pin.bytes + 1);
        assert!(bad.enforce_managed_identity(pin).is_err());
        snapshot.files[0].path = "other.safetensors".into();
        assert!(snapshot.enforce_managed_identity(pin).is_err());
    }
}

#[cfg(test)]
mod integrity_regression_tests {
    use super::*;

    #[test]
    fn etags_are_bounded_portable_components_and_fallbacks_do_not_collide() {
        for raw in [
            "../escaped",
            "/tmp/escaped",
            "C:\\escaped",
            "..",
            ".",
            "CON",
            "lpt1.txt",
            "name:",
            "name.",
            "\"bad/name\"",
            "W/\"../bad\"",
            "W/not-quoted",
            "\"unterminated",
        ] {
            assert_eq!(normalize_etag(raw), None, "{raw}");
        }
        assert_eq!(normalize_etag(&"a".repeat(129)), None);
        assert_eq!(
            normalize_etag("W/\"abc-def_123\""),
            Some("abc-def_123".into())
        );
        let root = tempfile::tempdir().unwrap();
        for raw in ["../escaped", "/abs", "a/b", "a_b", ".."] {
            let fallback = blob_fallback_name(raw);
            assert_eq!(
                safe_join(root.path(), &fallback).unwrap().parent(),
                Some(root.path())
            );
        }
        assert_ne!(blob_fallback_name("a/b"), blob_fallback_name("a_b"));
    }

    #[test]
    fn pagination_rejects_foreign_origins_and_credentials() {
        for next in [
            "https://attacker.test/page",
            "http://hf.test/page",
            "https://hf.test:444/page",
            "https://user@hf.test/page",
        ] {
            let mut headers = header::HeaderMap::new();
            headers.insert(
                header::LINK,
                format!("<{next}>; rel=\"next\"").parse().unwrap(),
            );
            assert!(
                validated_next_page_url("https://hf.test", &headers).is_err(),
                "{next}"
            );
        }
        let mut headers = header::HeaderMap::new();
        headers.insert(
            header::LINK,
            "</api/page?cursor=two>; rel=next".parse().unwrap(),
        );
        assert_eq!(
            validated_next_page_url("https://hf.test", &headers).unwrap(),
            Some("https://hf.test/api/page?cursor=two".into())
        );
    }

    #[tokio::test]
    async fn promotion_replaces_existing_file_and_failure_retains_old_target() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        let partial = dir.path().join("target.partial");
        tokio::fs::write(&target, b"old-complete").await.unwrap();
        assert!(promote_partial_download(&partial, &target).await.is_err());
        assert_eq!(tokio::fs::read(&target).await.unwrap(), b"old-complete");
        tokio::fs::write(&partial, b"new-complete").await.unwrap();
        promote_partial_download(&partial, &target).await.unwrap();
        assert_eq!(tokio::fs::read(&target).await.unwrap(), b"new-complete");
        assert!(!partial.exists());
        let target_dir = dir.path().join("directory-target");
        tokio::fs::create_dir(&target_dir).await.unwrap();
        tokio::fs::write(&partial, b"valid-staging").await.unwrap();
        assert!(promote_partial_download(&partial, &target_dir)
            .await
            .is_err());
        assert!(target_dir.is_dir());
        assert_eq!(tokio::fs::read(&partial).await.unwrap(), b"valid-staging");
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_failed_replacement_preserves_old_target_and_staging() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        let partial = dir.path().join("target.partial");
        tokio::fs::write(&target, b"old-complete").await.unwrap();
        tokio::fs::write(&partial, b"new-complete").await.unwrap();
        let locked = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&target)
            .unwrap();
        assert!(promote_partial_download(&partial, &target).await.is_err());
        drop(locked);
        assert_eq!(tokio::fs::read(&target).await.unwrap(), b"old-complete");
        assert_eq!(tokio::fs::read(&partial).await.unwrap(), b"new-complete");
    }

    #[test]
    fn resume_ranges_validate_numeric_and_unknown_totals() {
        assert_eq!(parse_content_range("bytes 2-4/5"), Some((2, 4, Some(5))));
        assert_eq!(parse_content_range("bytes 2-4/*"), Some((2, 4, None)));
        for value in [
            "bytes 4-2/5",
            "bytes 2-5/5",
            "bits 2-4/5",
            "bytes */5",
            "bytes 2-4/bad",
            "bytes 0-18446744073709551615/*",
        ] {
            assert_eq!(parse_content_range(value), None);
        }
    }

    #[test]
    fn credential_origin_includes_scheme_and_effective_port() {
        let base = reqwest::Url::parse("https://hf.test/a").unwrap();
        for next in [
            "http://hf.test/a",
            "https://hf.test:444/a",
            "https://other.test/a",
        ] {
            assert!(!same_origin(&base, &reqwest::Url::parse(next).unwrap()));
        }
        assert!(same_origin(
            &base,
            &reqwest::Url::parse("https://hf.test:443/b").unwrap()
        ));
    }

    #[tokio::test]
    async fn literal_ipv6_is_validated_without_dns() {
        async fn reject_dns(_: String, _: u16) -> std::io::Result<Vec<SocketAddr>> {
            panic!("literal addresses must never use DNS");
        }
        for (host, allowed) in [("2606:4700:4700::1111", true), ("::1", false)] {
            let url = reqwest::Url::parse(&format!("https://[{host}]/file.safetensors")).unwrap();
            let result =
                bounded_source_url_addresses(&url, Duration::from_secs(1), reject_dns).await;
            assert_eq!(result.is_ok(), allowed);
        }
    }

    #[tokio::test]
    async fn shared_dns_resolver_times_out_and_rejects_mixed_address_sets() {
        let url = reqwest::Url::parse("https://example.com/file.safetensors").unwrap();
        let error = bounded_source_url_addresses(&url, Duration::from_millis(10), |_, _| async {
            std::future::pending::<std::io::Result<Vec<SocketAddr>>>().await
        })
        .await
        .unwrap_err();
        assert!(error.to_string().contains("timed out"));
        assert!(
            bounded_source_url_addresses(&url, Duration::from_secs(1), |_, _| async {
                Ok(vec![
                    "1.1.1.1:443".parse().unwrap(),
                    "127.0.0.1:443".parse().unwrap(),
                ])
            })
            .await
            .is_err()
        );
        assert_eq!(
            bounded_source_url_addresses(&url, Duration::from_secs(1), |_, _| async {
                Ok(vec!["1.1.1.1:443".parse().unwrap()])
            })
            .await
            .unwrap(),
            vec!["1.1.1.1:443".parse::<SocketAddr>().unwrap()]
        );
    }
}

#[cfg(test)]
mod partial_sync_tests {
    use super::*;

    #[tokio::test]
    async fn completed_partial_sync_preserves_bytes_and_does_not_create_missing_paths() {
        let directory = tempfile::tempdir().unwrap();
        let partial = directory.path().join("verified.partial");
        let bytes = b"verified complete bytes";
        tokio::fs::write(&partial, bytes).await.unwrap();

        sync_completed_partial(&partial).await.unwrap();

        assert_eq!(tokio::fs::read(&partial).await.unwrap(), bytes);
        let missing = directory.path().join("missing.partial");
        assert!(matches!(
            sync_completed_partial(&missing).await,
            Err(WorkerError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound
        ));
        assert!(
            !missing.exists(),
            "sync must never create a replacement partial"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn completed_partial_sync_preserves_unix_read_only_access_and_mode() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let partial = directory.path().join("verified.partial");
        let bytes = b"read-only verified bytes";
        std::fs::write(&partial, bytes).unwrap();
        std::fs::set_permissions(&partial, std::fs::Permissions::from_mode(0o400)).unwrap();

        sync_completed_partial(&partial).await.unwrap();

        assert_eq!(std::fs::read(&partial).unwrap(), bytes);
        assert_eq!(
            std::fs::metadata(&partial).unwrap().permissions().mode() & 0o777,
            0o400
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn completed_partial_sync_refuses_read_only_windows_file_without_changing_it() {
        let directory = tempfile::tempdir().unwrap();
        let partial = directory.path().join("verified.partial");
        let bytes = b"read-only verified bytes";
        std::fs::write(&partial, bytes).unwrap();
        let original = std::fs::metadata(&partial).unwrap().permissions();
        let mut read_only = original.clone();
        read_only.set_readonly(true);
        std::fs::set_permissions(&partial, read_only).unwrap();

        let result = sync_completed_partial(&partial).await;
        let permissions = std::fs::metadata(&partial).unwrap().permissions();
        let contents = std::fs::read(&partial).unwrap();
        // Restore only this fixture's original attributes so cleanup also works on Windows.
        std::fs::set_permissions(&partial, original).unwrap();

        assert!(matches!(result, Err(WorkerError::Io(error))
            if error.kind() == std::io::ErrorKind::PermissionDenied));
        assert!(
            permissions.readonly(),
            "sync must not clear the read-only attribute"
        );
        assert_eq!(contents, bytes);
    }
}
