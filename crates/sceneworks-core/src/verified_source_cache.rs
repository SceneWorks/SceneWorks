//! Hash-once-per-host verification of source files read in place.
//!
//! A job that binds a file verifies its SHA-256 (against a frozen ledger, or records the digest it
//! hashed to when no ledger names it in advance), records the verdict keyed by the file's stable
//! volume identity (`(device, inode)` on Unix; `(volume_serial_number, file_index)` on Windows;
//! falling back to its real path where the filesystem reports no stable identity) and its
//! [`SourceStampV1`], and later checks on the same host — API admission and the worker share the
//! store — reuse that verdict while the file's size, identity and modification time are unchanged.
//!
//! Per SW-F398 D6/D7/E8:
//! - `VerifiedSourceCache` drops change time (`ctime` on Unix, NTFS `ChangeTime` on Windows) from
//!   every stamp comparison it makes, so `chmod` and new hard links do not force a re-hash. The
//!   stamp still records change time so other [`SourceStampV1`] users (`resolved_cache/produced.rs`,
//!   `model_artifacts/provenance.rs`, `checkpoint_plan_store.rs`) keep their stricter match.
//! - Windows volumes with a zero change time (FAT, exFAT, some SMB mounts) are recorded and reused
//!   by size, last-write time, volume serial and file index (D6).
//! - Files with a future modification time (beyond one timestamp tick ahead of the observation) are
//!   recorded and reused; a later write updates the modification time to the current time and
//!   triggers a single re-hash.
//! - Files in a configured external model library can use a user-local host cache shared by
//!   independent application data directories. A matching legacy record is promoted on use.
//! - Records are written to a fallback store under the worker's data directory when the primary
//!   store cannot be written, logged once; only if both stores fail does a check fall back to
//!   re-hashing on the next run (never refusing correct bytes).
//!
//! Concurrent checks of the same file (same record key) in one process share one read (SW-7527):
//! the first check hashes it and every other check waits for that digest, reporting the shared
//! read's progress, instead of reading the file again. A request abandoned mid-hash and its retry,
//! or two submissions that bind the same weights, therefore read each file once.
use crate::checkpoint_plan_store::{
    hash_stationary_source_without_change_time, SourceFileIdentity, SourceStampV1, StoreClockV1,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Windows records are at v2: their stamps carry volume serial number and file index in addition to
/// size and timestamps, so a v1 Windows record (without volume identity) is never trusted and its
/// file is hashed once more. Unix records stay at v1.
const RECORD_SCHEMA_VERSION: u32 = if cfg!(windows) { 2 } else { 1 };

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct VerifiedSourceRecordV1 {
    schema_version: u32,
    real_path: PathBuf,
    sha256: String,
    stamp: SourceStampV1,
}

/// How a file was verified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceVerification {
    /// A recorded verdict for the unchanged file was reused; nothing was read.
    Reused,
    /// The file was read and hashed (and its verdict recorded when the store allowed it).
    Hashed,
}

/// Local verdict stores and, when available, a host-local store for the same model library.
#[derive(Clone, Debug)]
pub struct VerifiedSourceCache {
    root: PathBuf,
    fallback_root: Option<PathBuf>,
    shared_library: Option<SharedLibraryStore>,
}

#[derive(Clone, Debug)]
struct SharedLibraryStore {
    library_root: PathBuf,
    record_root: PathBuf,
}

/// Where a host keeps its verdicts, relative to its data directory. The API (job admission) and
/// the worker (job preparation) both open the store here, so whichever checks a file first on a
/// host records the verdict the other reuses.
pub const VERIFIED_SOURCES_RELATIVE_DIR: &str = "models/portable-attempts/.verified-sources";

/// Fallback verdict store under the worker's data directory when [`VERIFIED_SOURCES_RELATIVE_DIR`]
/// cannot be written (for example, when `models/` is mounted read-only).
pub const VERIFIED_SOURCES_FALLBACK_RELATIVE_DIR: &str = "cache/verified-sources";

/// Per-path read counts, so tests can prove that a check read no bytes no matter which thread or
/// blocking task ran it.
#[cfg(any(test, feature = "test-support"))]
pub mod read_counts {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    static COUNTS: Mutex<BTreeMap<PathBuf, usize>> = Mutex::new(BTreeMap::new());

    /// How many times this process has read `path` (a real file path, or a tree root) to hash it.
    pub fn of(path: &Path) -> usize {
        COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(path)
            .copied()
            .unwrap_or(0)
    }

    pub(super) fn note(path: &Path) {
        *COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(path.to_path_buf())
            .or_default() += 1;
    }
}

/// Per-path counts of checks that waited on another check's in-flight hash of that file instead of
/// reading it, so a test can order a concurrent check after the first one has started.
#[cfg(any(test, feature = "test-support"))]
pub mod shared_hash_waits {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    static COUNTS: Mutex<BTreeMap<PathBuf, usize>> = Mutex::new(BTreeMap::new());

    /// How many checks of `path` (a real file path) have waited on a shared in-flight hash.
    pub fn of(path: &Path) -> usize {
        COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(path)
            .copied()
            .unwrap_or(0)
    }

    pub(super) fn note(path: &Path) {
        *COUNTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(path.to_path_buf())
            .or_default() += 1;
    }
}

/// Hold every hash of a file at the start of its read until the guard drops, so a test can start
/// a second check while the first is still reading, whatever layer starts the checks.
#[cfg(any(test, feature = "test-support"))]
pub mod held_reads {
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};
    use std::sync::{Condvar, Mutex};

    static HELD: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());
    static RELEASED: Condvar = Condvar::new();

    /// Reads of `path` (a real file path) wait at their start until the returned guard drops.
    pub fn hold(path: &Path) -> HeldRead {
        HELD.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(path.to_path_buf());
        HeldRead(path.to_path_buf())
    }

    pub struct HeldRead(PathBuf);

    impl Drop for HeldRead {
        fn drop(&mut self) {
            HELD.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&self.0);
            RELEASED.notify_all();
        }
    }

    pub(super) fn wait_while_held(path: &Path) {
        let mut held = HELD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while held.contains(path) {
            held = RELEASED
                .wait(held)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// The in-flight hashes of this process, keyed by the record key of the file being read.
mod single_flight {
    use crate::checkpoint_plan_store::SourceStampV1;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    /// `None` while the read runs; then the digest and the stamp that held throughout it, or
    /// `None` when the read failed (the waiters then check the file themselves).
    type Outcome = Option<Option<(String, SourceStampV1)>>;

    pub(super) struct Flight {
        hashed_bytes: AtomicU64,
        outcome: Mutex<Outcome>,
        done: Condvar,
    }

    impl Flight {
        pub(super) fn hashed_bytes(&self) -> u64 {
            self.hashed_bytes.load(Ordering::Relaxed)
        }

        /// The shared read's outcome once it has finished, waiting at most `timeout` for it.
        pub(super) fn wait(&self, timeout: std::time::Duration) -> Outcome {
            let outcome = self
                .outcome
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (outcome, _) = self
                .done
                .wait_timeout_while(outcome, timeout, |outcome| outcome.is_none())
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            outcome.clone()
        }
    }

    static FLIGHTS: OnceLock<Mutex<HashMap<String, Arc<Flight>>>> = OnceLock::new();

    fn flights() -> std::sync::MutexGuard<'static, HashMap<String, Arc<Flight>>> {
        FLIGHTS
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) enum Role {
        /// This check reads the file and publishes the outcome.
        Lead(Lead),
        /// Another check is reading the file; wait for its outcome.
        Follow(Arc<Flight>),
    }

    pub(super) fn join_or_lead(key: String) -> Role {
        let mut flights = flights();
        if let Some(flight) = flights.get(&key) {
            return Role::Follow(flight.clone());
        }
        let flight = Arc::new(Flight {
            hashed_bytes: AtomicU64::new(0),
            outcome: Mutex::new(None),
            done: Condvar::new(),
        });
        flights.insert(key.clone(), flight.clone());
        Role::Lead(Lead { key, flight })
    }

    /// The reading check's handle. Dropping it without [`Lead::finish`] (an error or a panic)
    /// publishes a failed read, so no waiter is left waiting.
    pub(super) struct Lead {
        key: String,
        flight: Arc<Flight>,
    }

    impl Lead {
        pub(super) fn observe(&self, hashed_bytes: u64) {
            self.flight
                .hashed_bytes
                .store(hashed_bytes, Ordering::Relaxed);
        }

        pub(super) fn finish(self, outcome: Option<(String, SourceStampV1)>) {
            self.publish(outcome);
        }

        fn publish(&self, outcome: Option<(String, SourceStampV1)>) {
            {
                let mut published = self
                    .flight
                    .outcome
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if published.is_none() {
                    *published = Some(outcome);
                }
            }
            self.flight.done.notify_all();
            let mut flights = flights();
            if flights
                .get(&self.key)
                .is_some_and(|flight| Arc::ptr_eq(flight, &self.flight))
            {
                flights.remove(&self.key);
            }
        }
    }

    impl Drop for Lead {
        fn drop(&mut self) {
            self.publish(None);
        }
    }
}

/// How often a check waiting on another check's in-flight hash polls its own cancellation and
/// reports the shared read's progress.
const SHARED_HASH_POLL: std::time::Duration = std::time::Duration::from_millis(100);

/// The clock every stamp this store takes is dated by. Tests may skew it on their own thread, so a
/// stamp can be made racy (or settled) by construction instead of by racing the wall clock.
fn clock() -> StoreClockV1 {
    #[cfg(test)]
    {
        StoreClockV1::skewed(tests::CLOCK_SKEW_NANOS.with(std::cell::Cell::get))
    }
    #[cfg(not(test))]
    {
        StoreClockV1::SYSTEM
    }
}

fn stamp_of(path: &Path) -> io::Result<SourceStampV1> {
    let stamp = SourceStampV1::of(path, clock())?;
    #[cfg(test)]
    let stamp = tests::transform_stamp(stamp);
    Ok(stamp)
}

fn note_read(path: &Path) {
    #[cfg(any(test, feature = "test-support"))]
    read_counts::note(path);
    #[cfg(not(any(test, feature = "test-support")))]
    let _ = path;
}

/// True the first time `key` is seen in `seen` by this process.
fn first_time(seen: &'static OnceLock<Mutex<BTreeSet<PathBuf>>>, key: &Path) -> bool {
    seen.get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key.to_path_buf())
}

static UNWRITABLE_RECORDS: OnceLock<Mutex<BTreeSet<PathBuf>>> = OnceLock::new();
static FALLBACK_STORES: OnceLock<Mutex<BTreeSet<PathBuf>>> = OnceLock::new();

/// Whether `stamp` (taken before `path` was hashed) may later stand in for that hash inside
/// [`VerifiedSourceCache`]. Accepts Windows zero-change-time volumes (D6) and future-dated
/// modification times beyond one timestamp tick (E8), while still rejecting stamps captured inside
/// the active write-granularity window.
fn trustworthy(stamp: &SourceStampV1) -> bool {
    !stamp.is_racy_for_verified_cache()
}

fn try_write_file(root: &Path, record_path: &Path, body: &[u8]) -> io::Result<()> {
    std::fs::create_dir_all(root)?;
    crate::fsutil::write_atomic(record_path, body)
}

impl VerifiedSourceCache {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            fallback_root: None,
            shared_library: None,
        }
    }

    /// A verdict store that falls back to `fallback_root` whenever `root` cannot be written.
    pub fn with_fallback(root: impl Into<PathBuf>, fallback_root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            fallback_root: Some(fallback_root.into()),
            shared_library: None,
        }
    }

    /// The configured external model library uses a user-local OS cache for this host. A model
    /// library on SMB or another shared volume must not be the trust boundary for cached verdicts.
    /// Files outside that library and hosts without the user cache keep the existing data-dir stores.
    pub fn for_data_dir(data_dir: &Path) -> Self {
        let mut cache = Self::with_fallback(
            data_dir.join(VERIFIED_SOURCES_RELATIVE_DIR),
            data_dir.join(VERIFIED_SOURCES_FALLBACK_RELATIVE_DIR),
        );
        let library = crate::hf_home::model_source_library(data_dir);
        if let (Ok(library_root), Some(paths)) = (
            std::fs::canonicalize(library.root()),
            crate::app_paths::AppPaths::platform_default_checked(),
        ) {
            let data_root = std::fs::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_owned());
            if !library_root.starts_with(data_root) && paths.cache_dir.is_absolute() {
                cache = cache.with_shared_library(library_root, &paths.cache_dir);
            }
        }
        cache
    }

    fn with_shared_library(mut self, library_root: PathBuf, host_cache: &Path) -> Self {
        let key = Sha256::digest(library_root.as_os_str().as_encoded_bytes());
        self.shared_library = Some(SharedLibraryStore {
            library_root,
            record_root: host_cache
                .join("verified-model-libraries")
                .join(format!("{key:x}")),
        });
        self
    }

    fn shared_root(&self, real_path: &Path) -> Option<&Path> {
        self.shared_library
            .as_ref()
            .filter(|shared| real_path.starts_with(&shared.library_root))
            .map(|shared| shared.record_root.as_path())
    }

    fn store_roots(&self, real_path: &Path) -> impl Iterator<Item = &Path> {
        self.shared_root(real_path)
            .into_iter()
            .chain(std::iter::once(self.root.as_path()))
            .chain(self.fallback_root.as_deref())
    }

    /// Migrate a matching local record on read so a second data directory can reuse it immediately.
    /// This never promotes a digest or stamp that has not passed the caller's existing validation.
    fn promote_shared_record(&self, real_path: &Path, from: &Path, file_name: &str, body: &[u8]) {
        if let Some(shared) = self.shared_root(real_path).filter(|shared| *shared != from) {
            let _ = try_write_file(shared, &shared.join(file_name), body);
        }
    }

    fn identity_record_file_name(identity: SourceFileIdentity) -> String {
        format!("id-{:016x}-{:016x}.json", identity.volume, identity.file_id)
    }

    fn path_record_file_name(real_path: &Path) -> String {
        let digest = Sha256::digest(real_path.as_os_str().as_encoded_bytes());
        format!("{digest:x}.json")
    }

    fn tree_identity_record_file_name(identity: SourceFileIdentity) -> String {
        format!(
            "tree-id-{:016x}-{:016x}.json",
            identity.volume, identity.file_id
        )
    }

    fn tree_path_record_file_name(real_root: &Path) -> String {
        let digest = Sha256::digest(real_root.as_os_str().as_encoded_bytes());
        format!("tree-{digest:x}.json")
    }

    /// Write `body` to `file_name` in the primary store, falling back to `fallback_root` when the
    /// primary cannot be written (logged once per primary store). Best-effort.
    fn write_store_file(
        &self,
        real_path: &Path,
        file_name: &str,
        body: io::Result<Vec<u8>>,
    ) -> bool {
        let body = match body {
            Ok(body) => body,
            Err(error) => {
                let primary_path = self.root.join(file_name);
                if first_time(&UNWRITABLE_RECORDS, &primary_path) {
                    tracing::warn!(
                        record = %primary_path.display(),
                        %error,
                        "verified-source record could not be serialized; the file will be hashed again on its next check"
                    );
                }
                return false;
            }
        };
        if let Some(shared) = self.shared_root(real_path) {
            match try_write_file(shared, &shared.join(file_name), &body) {
                Ok(()) => return true,
                Err(error) if first_time(&FALLBACK_STORES, shared) => tracing::warn!(
                    primary = %shared.display(), %error,
                    "host-local model-library verdict store is unavailable; using the existing data directory stores"
                ),
                Err(_) => {}
            }
        }
        let primary_path = self.root.join(file_name);
        match try_write_file(&self.root, &primary_path, &body) {
            Ok(()) => true,
            Err(primary_error) => {
                if let Some(fallback_root) = self.fallback_root.as_deref() {
                    let fallback_path = fallback_root.join(file_name);
                    match try_write_file(fallback_root, &fallback_path, &body) {
                        Ok(()) => {
                            if first_time(&FALLBACK_STORES, &self.root) {
                                tracing::warn!(
                                    primary = %self.root.display(),
                                    fallback = %fallback_root.display(),
                                    error = %primary_error,
                                    "verified-source store could not be written; using fallback store under worker data directory"
                                );
                            }
                            return true;
                        }
                        Err(fallback_error) => {
                            if first_time(&UNWRITABLE_RECORDS, &fallback_path) {
                                tracing::warn!(
                                    primary = %primary_path.display(),
                                    fallback = %fallback_path.display(),
                                    %primary_error,
                                    %fallback_error,
                                    "verified-source record could not be written to primary or fallback store; the file will be hashed again on its next check"
                                );
                            }
                            return false;
                        }
                    }
                }
                if first_time(&UNWRITABLE_RECORDS, &primary_path) {
                    tracing::warn!(
                        record = %primary_path.display(),
                        error = %primary_error,
                        "verified-source record could not be written; the file will be hashed again on its next check"
                    );
                }
                false
            }
        }
    }

    fn remove_store_file(&self, real_path: &Path, file_name: &str) {
        for root in self.store_roots(real_path) {
            let _ = std::fs::remove_file(root.join(file_name));
        }
    }

    fn remove_records_for(&self, real_path: &Path, stamp: Option<&SourceStampV1>) {
        if let Some(identity) = stamp.and_then(SourceStampV1::file_identity) {
            self.remove_store_file(real_path, &Self::identity_record_file_name(identity));
        }
        self.remove_store_file(real_path, &Self::path_record_file_name(real_path));
    }

    /// Remove any recorded verdict for `real_path` (both identity-keyed and path-keyed records,
    /// from both primary and fallback stores), e.g. after a caller detects a digest mismatch.
    pub fn invalidate(&self, real_path: &Path) {
        let stamp = stamp_of(real_path).ok();
        self.remove_records_for(real_path, stamp.as_ref());
    }

    fn read_matching_record(
        &self,
        real_path: &Path,
        file_name: &str,
        expected_path: Option<&Path>,
        expected_identity: Option<SourceFileIdentity>,
        current: &SourceStampV1,
    ) -> Option<VerifiedSourceRecordV1> {
        for root in self.store_roots(real_path) {
            let Ok(body) = std::fs::read(root.join(file_name)) else {
                continue;
            };
            let Ok(record) = serde_json::from_slice::<VerifiedSourceRecordV1>(&body) else {
                continue;
            };
            let path_ok = expected_path.is_none_or(|path| record.real_path == path);
            let identity_ok = record.stamp.file_identity() == expected_identity;
            if record.schema_version == RECORD_SCHEMA_VERSION
                && path_ok
                && identity_ok
                && trustworthy(&record.stamp)
                && record.stamp.matches_without_change_time(current)
            {
                self.promote_shared_record(real_path, root, file_name, &body);
                return Some(record);
            }
        }
        None
    }

    /// The digest recorded for `real_path` while its stamp still matches `current` (ignoring
    /// change time per D7). Checks the file-identity key first so moves within the same volume and
    /// hard links reuse the record, and falls back to realpath when no stable identity exists (or
    /// to read a legacy path-keyed record).
    fn recorded_sha256(&self, real_path: &Path, current: &SourceStampV1) -> Option<String> {
        let record = match current.file_identity() {
            Some(identity) => self
                .read_matching_record(
                    real_path,
                    &Self::identity_record_file_name(identity),
                    None,
                    Some(identity),
                    current,
                )
                .or_else(|| {
                    self.read_matching_record(
                        real_path,
                        &Self::path_record_file_name(real_path),
                        Some(real_path),
                        Some(identity),
                        current,
                    )
                }),
            None => self.read_matching_record(
                real_path,
                &Self::path_record_file_name(real_path),
                Some(real_path),
                None,
                current,
            ),
        };
        record.map(|record| record.sha256)
    }

    /// Hash `real_path` (`sha256:<hex>`), returning the stamp that held throughout that read
    /// (ignoring change time per D7). A file that changed in any other way is an error.
    fn hash(
        real_path: &Path,
        before: SourceStampV1,
        check: &dyn Fn() -> io::Result<()>,
        hashed_bytes: &dyn Fn(u64),
    ) -> io::Result<(String, SourceStampV1)> {
        check()?;
        note_read(real_path);
        #[cfg(any(test, feature = "test-support"))]
        held_reads::wait_while_held(real_path);
        let stamp = || stamp_of(real_path);
        let (digest, held) = hash_stationary_source_without_change_time(
            real_path,
            before,
            &stamp,
            check,
            hashed_bytes,
        )?;
        Ok((format!("sha256:{digest}"), held))
    }

    /// The record key of `real_path` under `stamp`: its stable identity when the filesystem has
    /// one, otherwise its real path.
    fn record_file_name(real_path: &Path, stamp: &SourceStampV1) -> String {
        match stamp.file_identity() {
            Some(identity) => Self::identity_record_file_name(identity),
            None => Self::path_record_file_name(real_path),
        }
    }

    /// Hash `real_path` as it stood at `before`, or wait for another check in this process that is
    /// already hashing the same file and take its digest. `Ok(None)` means the shared read failed
    /// or read a different version of the file: the caller checks the file again from the start.
    /// A waiting check polls its own `check` and reports the shared read's progress.
    fn hash_or_join(
        real_path: &Path,
        before: &SourceStampV1,
        check: &dyn Fn() -> io::Result<()>,
    ) -> io::Result<Option<(String, SourceStampV1, SourceVerification)>> {
        match single_flight::join_or_lead(Self::record_file_name(real_path, before)) {
            single_flight::Role::Lead(lead) => {
                let hashed = Self::hash(real_path, before.clone(), check, &|bytes| {
                    lead.observe(bytes)
                });
                lead.finish(hashed.as_ref().ok().cloned());
                let (digest, held) = hashed?;
                Ok(Some((digest, held, SourceVerification::Hashed)))
            }
            single_flight::Role::Follow(flight) => {
                #[cfg(any(test, feature = "test-support"))]
                shared_hash_waits::note(real_path);
                let progress = gen_core::LoadActivityContext::capture().file(
                    gen_core::LoadActivityPhase::Verifying,
                    real_path,
                    Some(before.size_bytes),
                );
                let outcome = loop {
                    if let Some(outcome) = flight.wait(SHARED_HASH_POLL) {
                        break outcome;
                    }
                    check()?;
                    progress.advance_to(flight.hashed_bytes());
                };
                Ok(match outcome {
                    Some((digest, held)) if held.matches_without_change_time(before) => {
                        progress.advance_to(before.size_bytes);
                        progress.finish();
                        Some((digest, held, SourceVerification::Reused))
                    }
                    _ => None,
                })
            }
        }
    }

    /// Record `sha256` for `real_path` under `stamp`, the stamp taken BEFORE the hash, so the
    /// racy-stamp rule is measured from the moment verification began. Keyed on the file's stable
    /// identity when available, falling back to `real_path`. Best-effort.
    fn record(&self, real_path: &Path, sha256: &str, stamp: &SourceStampV1) -> bool {
        if !trustworthy(stamp) {
            return false;
        }
        let record = VerifiedSourceRecordV1 {
            schema_version: RECORD_SCHEMA_VERSION,
            real_path: real_path.to_path_buf(),
            sha256: sha256.to_owned(),
            stamp: stamp.clone(),
        };
        self.write_store_file(
            real_path,
            &Self::record_file_name(real_path, stamp),
            serde_json::to_vec(&record).map_err(io::Error::other),
        )
    }

    fn mismatch(real_path: &Path) -> io::Error {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} does not match its pinned SHA-256 ledger",
                real_path.display()
            ),
        )
    }

    /// Verify that `real_path` (already canonical) holds exactly `expected_sha256`
    /// (`sha256:<hex>`). A digest mismatch is an `InvalidData` error — answered from the record
    /// without reading the file when a trusted record for the unchanged file names other bytes; a
    /// file that changed while it was hashed is an error too. `check` is polled between reads.
    ///
    /// A concurrent check of the same file shares one read: it returns
    /// [`SourceVerification::Reused`] with the digest the reading check produced.
    pub fn verify(
        &self,
        real_path: &Path,
        expected_sha256: &str,
        check: &dyn Fn() -> io::Result<()>,
    ) -> io::Result<SourceVerification> {
        loop {
            let before = stamp_of(real_path)?;
            match self.recorded_sha256(real_path, &before) {
                Some(recorded) if recorded == expected_sha256 => {
                    return Ok(SourceVerification::Reused)
                }
                Some(_) => return Err(Self::mismatch(real_path)),
                None => {}
            }
            let Some((digest, held, verification)) = Self::hash_or_join(real_path, &before, check)?
            else {
                continue;
            };
            if digest != expected_sha256 {
                self.remove_records_for(real_path, Some(&held));
                return Err(Self::mismatch(real_path));
            }
            self.record(real_path, expected_sha256, &held);
            return Ok(verification);
        }
    }

    /// The SHA-256 (`sha256:<hex>`) of `real_path` (already canonical) when no ledger names it in
    /// advance: the recorded digest while the file's stamp is unchanged, otherwise a fresh hash
    /// that is then recorded. A file that changed while it was hashed is an error.
    ///
    /// A concurrent check of the same file shares one read, as for [`Self::verify`].
    pub fn sha256(
        &self,
        real_path: &Path,
        check: &dyn Fn() -> io::Result<()>,
    ) -> io::Result<(String, SourceVerification)> {
        loop {
            let before = stamp_of(real_path)?;
            if let Some(sha256) = self.recorded_sha256(real_path, &before) {
                return Ok((sha256, SourceVerification::Reused));
            }
            let Some((digest, held, verification)) = Self::hash_or_join(real_path, &before, check)?
            else {
                continue;
            };
            self.record(real_path, &digest, &held);
            return Ok((digest, verification));
        }
    }

    /// The digest recorded for `real_path` (already canonical) while its stamp is unchanged, so a
    /// caller that hashes on its own (an async, heartbeating hash) can skip that hash. `None` when
    /// there is no trustworthy record.
    pub fn recorded(&self, real_path: &Path) -> Option<String> {
        let current = stamp_of(real_path).ok()?;
        self.recorded_sha256(real_path, &current)
    }

    /// Stamp `real_path` (already canonical) before a caller's own hash of it, so the verdict of
    /// that hash can be recorded afterwards with [`Self::record_hashed`] or
    /// [`Self::record_hashed_at`].
    pub fn observe(&self, real_path: &Path) -> io::Result<ObservedSource> {
        Ok(ObservedSource {
            real_path: real_path.to_path_buf(),
            before: stamp_of(real_path)?,
        })
    }

    /// Record that the file `observed` before a caller's hash of that same path holds `sha256`
    /// (`sha256:<hex>`), under the observed stamp, only when the stamp still matches (ignoring
    /// change time per D7). Returns whether it was recorded (best-effort).
    pub fn record_hashed(&self, observed: ObservedSource, sha256: &str) -> io::Result<bool> {
        let final_path = observed.real_path.clone();
        self.record_hashed_at(observed, &final_path, sha256)
    }

    /// Record that the file `observed` before a caller's hash now resides at `final_path` (already
    /// canonical, e.g. after renaming a `.partial` staging file into place) and holds `sha256`
    /// (`sha256:<hex>`), under the observed stamp, only when the stamp still matches (ignoring
    /// change time per D7, which rename moves). Returns whether it was recorded (best-effort).
    pub fn record_hashed_at(
        &self,
        observed: ObservedSource,
        final_path: &Path,
        sha256: &str,
    ) -> io::Result<bool> {
        let after = stamp_of(final_path)?;
        if !observed.before.matches_without_change_time(&after) {
            return Ok(false);
        }
        Ok(self.record(final_path, sha256, &observed.before))
    }

    /// Carry a recorded content proof to a loader seal for the same file. Capture the
    /// target identity before looking up the proof so a replacement cannot inherit it.
    pub fn attest_recorded(
        &self,
        real_path: &Path,
        expected_sha256: &str,
    ) -> Option<gen_core::ArtifactDigestAttestation> {
        let digest =
            crate::hashing::sha256_digest_from_hex(expected_sha256.strip_prefix("sha256:")?)?;
        let before = stamp_of(real_path).ok()?;
        let attestation = gen_core::ArtifactDigestAttestation::capture(real_path, digest).ok()?;
        let after = stamp_of(real_path).ok()?;
        (before.matches_without_change_time(&after)
            && self.recorded_sha256(real_path, &after).as_deref() == Some(expected_sha256))
        .then_some(attestation)
    }

    /// Publish a proof already established by the checkpoint plan store. The stamp belongs
    /// to the content check, and must still match the canonical file (ignoring change time per D7).
    pub(crate) fn record_verified_stamp(
        &self,
        path: &Path,
        sha256: &str,
        stamp: &SourceStampV1,
    ) -> io::Result<bool> {
        if !trustworthy(stamp) {
            return Ok(false);
        }
        let real_path = std::fs::canonicalize(path)?;
        let current = stamp_of(&real_path)?;
        if !stamp.matches_without_change_time(&current) {
            return Ok(false);
        }
        Ok(
            self.recorded_sha256(&real_path, &current).as_deref() == Some(sha256)
                || self.record(&real_path, sha256, stamp),
        )
    }

    fn read_tree_fingerprint(
        &self,
        real_root: &Path,
        root_identity: Option<SourceFileIdentity>,
        stamp_sha256: &str,
    ) -> Option<String> {
        let check_file = |file_name: &str, expected_root: Option<&Path>| -> Option<String> {
            for root in self.store_roots(real_root) {
                let Ok(body) = std::fs::read(root.join(file_name)) else {
                    continue;
                };
                let Ok(record) = serde_json::from_slice::<VerifiedTreeRecordV1>(&body) else {
                    continue;
                };
                let root_ok = expected_root.is_none_or(|expected| record.real_root == expected);
                if record.schema_version == RECORD_SCHEMA_VERSION
                    && root_ok
                    && record.stamp_sha256 == stamp_sha256
                {
                    self.promote_shared_record(real_root, root, file_name, &body);
                    return Some(record.fingerprint);
                }
            }
            None
        };
        match root_identity {
            Some(identity) => check_file(&Self::tree_identity_record_file_name(identity), None)
                .or_else(|| {
                    check_file(
                        &Self::tree_path_record_file_name(real_root),
                        Some(real_root),
                    )
                }),
            None => check_file(
                &Self::tree_path_record_file_name(real_root),
                Some(real_root),
            ),
        }
    }

    /// A whole-tree content fingerprint of `root`, computed by `fingerprint` at most once per host
    /// while the tree keeps its stamps. The record is keyed by the root directory's stable volume
    /// identity (falling back to its real path when absent) and a digest of every listed file's
    /// relative path, link target and stamp plus the stamp of the root and every directory above a
    /// listed file, so a file added, removed, renamed or changed anywhere re-runs `fingerprint`. A
    /// fingerprint is recorded only when the tree's stamps are the same after it as before, no
    /// file stamp is racy, and `accept` approves it (the caller's expected value), so a
    /// fingerprint taken while a transient file came and went is never reused.
    pub fn tree_fingerprint<E: From<io::Error>>(
        &self,
        root: &Path,
        list_files: impl Fn() -> Result<Vec<PathBuf>, E>,
        fingerprint: impl FnOnce() -> Result<String, E>,
        accept: impl FnOnce(&str) -> bool,
    ) -> Result<(String, SourceVerification), E> {
        let real_root = std::fs::canonicalize(root)?;
        let root_identity = stamp_of(&real_root)?.file_identity();
        let (before, racy) = tree_stamp(root, &list_files()?)?;
        if let Some(recorded) = self.read_tree_fingerprint(&real_root, root_identity, &before) {
            return Ok((recorded, SourceVerification::Reused));
        }
        note_read(&real_root);
        let fingerprint = fingerprint()?;
        let (after, _) = tree_stamp(root, &list_files()?)?;
        if after == before && !racy && accept(&fingerprint) {
            let file_name = match root_identity {
                Some(identity) => Self::tree_identity_record_file_name(identity),
                None => Self::tree_path_record_file_name(&real_root),
            };
            let record = VerifiedTreeRecordV1 {
                schema_version: RECORD_SCHEMA_VERSION,
                real_root: real_root.clone(),
                stamp_sha256: before,
                fingerprint: fingerprint.clone(),
            };
            self.write_store_file(
                &real_root,
                &file_name,
                serde_json::to_vec(&record).map_err(io::Error::other),
            );
        }
        Ok((fingerprint, SourceVerification::Hashed))
    }
}

/// A file's stamp taken before a caller hashes it ([`VerifiedSourceCache::observe`]).
#[derive(Debug)]
pub struct ObservedSource {
    real_path: PathBuf,
    before: SourceStampV1,
}

impl ObservedSource {
    /// The real path that was stamped; hash exactly this path.
    pub fn path(&self) -> &Path {
        &self.real_path
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct VerifiedTreeRecordV1 {
    schema_version: u32,
    real_root: PathBuf,
    stamp_sha256: String,
    fingerprint: String,
}

/// The digest of every listed file's relative path, link target and followed stamp, and of the
/// stamp of the root and of every directory between it and a listed file; and whether any FILE
/// stamp cannot stand in for a hash (racy or weak). Directory stamps detect an entry that came
/// and went; they are not held to the racy rule, since entries change them routinely.
fn tree_stamp(root: &Path, files: &[PathBuf]) -> io::Result<(String, bool)> {
    let mut untrusted = false;
    let mut entries = files
        .iter()
        .map(|path| {
            let relative = path.strip_prefix(root).unwrap_or(path).to_path_buf();
            let link = std::fs::symlink_metadata(path)?
                .file_type()
                .is_symlink()
                .then(|| std::fs::read_link(path))
                .transpose()?;
            let stamp = stamp_of(path)?;
            untrusted |= !trustworthy(&stamp);
            let stamp = stamp.without_observation_or_change_time();
            Ok((relative, link, stamp))
        })
        .collect::<io::Result<Vec<_>>>()?;
    entries.sort_by(|left, right| left.0.cmp(&right.0));
    let mut directories = BTreeSet::from([PathBuf::new()]);
    for (relative, _, _) in &entries {
        let mut parent = relative.parent();
        while let Some(directory) = parent.filter(|directory| !directory.as_os_str().is_empty()) {
            directories.insert(directory.to_path_buf());
            parent = directory.parent();
        }
    }
    let mut digest = Sha256::new();
    for (relative, link, stamp) in entries {
        digest.update(relative.as_os_str().as_encoded_bytes());
        digest.update([0]);
        if let Some(link) = link {
            digest.update([1]);
            digest.update(link.as_os_str().as_encoded_bytes());
        }
        digest.update([0]);
        digest.update(serde_json::to_vec(&stamp).map_err(io::Error::other)?);
        digest.update([0xff]);
    }
    for directory in directories {
        let stamp = stamp_of(&root.join(&directory))?.without_observation_or_change_time();
        digest.update([2]);
        digest.update(directory.as_os_str().as_encoded_bytes());
        digest.update([0]);
        digest.update(serde_json::to_vec(&stamp).map_err(io::Error::other)?);
        digest.update([0xff]);
    }
    Ok((format!("{:x}", digest.finalize()), untrusted))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Default)]
    struct StampFixtureMode {
        zero_change_time: bool,
        no_file_identity: bool,
    }

    thread_local! {
        /// How far this test thread's store clock runs from the system clock ([`clock`]).
        pub(super) static CLOCK_SKEW_NANOS: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
        static STAMP_FIXTURE: std::cell::Cell<StampFixtureMode> = const {
            std::cell::Cell::new(StampFixtureMode {
                zero_change_time: false,
                no_file_identity: false,
            })
        };
    }

    pub(super) fn transform_stamp(mut stamp: SourceStampV1) -> SourceStampV1 {
        let mode = STAMP_FIXTURE.with(std::cell::Cell::get);
        if mode.zero_change_time {
            #[cfg(unix)]
            {
                stamp.changed_nanos = 0;
            }
            #[cfg(windows)]
            {
                stamp.change_time = 0;
            }
        }
        if mode.no_file_identity {
            #[cfg(unix)]
            {
                stamp.device = 0;
                stamp.inode = 0;
            }
            #[cfg(windows)]
            {
                stamp.volume_serial_number = 0;
                stamp.file_index = 0;
            }
        }
        stamp
    }

    /// Run this test thread with a portable filesystem stamp fixture until dropped.
    struct StampFixtureGuard(StampFixtureMode);

    impl StampFixtureGuard {
        fn zero_change_time() -> Self {
            let previous = STAMP_FIXTURE.with(|mode| {
                let prev = mode.get();
                mode.set(StampFixtureMode {
                    zero_change_time: true,
                    ..prev
                });
                prev
            });
            Self(previous)
        }

        fn no_file_identity() -> Self {
            let previous = STAMP_FIXTURE.with(|mode| {
                let prev = mode.get();
                mode.set(StampFixtureMode {
                    no_file_identity: true,
                    ..prev
                });
                prev
            });
            Self(previous)
        }
    }

    impl Drop for StampFixtureGuard {
        fn drop(&mut self) {
            STAMP_FIXTURE.with(|mode| mode.set(self.0));
        }
    }

    /// Run the store on a clock `skew` from the system clock until dropped.
    struct SkewedClock;

    impl SkewedClock {
        fn set_nanos(nanos: i64) -> Self {
            CLOCK_SKEW_NANOS.with(|clock| clock.set(nanos));
            Self
        }
    }

    impl Drop for SkewedClock {
        fn drop(&mut self) {
            CLOCK_SKEW_NANOS.with(|clock| clock.set(0));
        }
    }

    /// Skew the test clock so `clock()` lands right on `path`'s modified time (inside
    /// `SOURCE_STAMP_GRANULARITY_NANOS`) without racing wall-clock ticks.
    fn racy_clock_for(path: &Path) -> SkewedClock {
        let stamp = SourceStampV1::of(path, StoreClockV1::SYSTEM).unwrap();
        let delta = stamp.modified_nanos.unwrap() - stamp.observed_nanos.unwrap();
        SkewedClock::set_nanos(delta)
    }

    fn sha(bytes: &[u8]) -> String {
        format!("sha256:{}", crate::hashing::sha256_bytes(bytes))
    }

    /// Older than the stamp's racy window, so the recorded verdict may stand in for a hash.
    fn settle(path: &Path) {
        settle_at(path, std::time::Duration::from_secs(10));
    }

    fn settle_at(path: &Path, ago: std::time::Duration) {
        let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        file.set_modified(std::time::SystemTime::now() - ago)
            .unwrap();
    }

    #[test]
    fn an_unchanged_file_is_hashed_once_and_a_changed_one_again() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::new(temp.path().join("verified"));
        let path = temp.path().join("blob");
        std::fs::write(&path, b"weights").unwrap();
        settle(&path);
        let path = std::fs::canonicalize(&path).unwrap();
        let ok = || Ok(());
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Hashed
        );
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Reused
        );
        // A same-size rewrite changes the stamp: re-hashed, and refused.
        std::fs::write(&path, b"WEIGHTS").unwrap();
        settle(&path);
        let error = cache.verify(&path, &sha(b"weights"), &ok).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        // The mismatch is not recorded: restoring the bytes is verified by a fresh hash.
        std::fs::write(&path, b"weights").unwrap();
        settle(&path);
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Hashed
        );
        // A different expected digest never reuses another ledger's verdict.
        assert!(cache.verify(&path, &sha(b"other"), &ok).is_err());
    }

    /// SW-7527: a check of a file another check is already hashing (a retried request while the
    /// abandoned one still reads, or two requests at once) waits for that read and takes its
    /// digest: the file is read once. The first check holds its read open, through its `check`
    /// poll, until the second has joined it, so the second cannot find a finished record instead.
    #[test]
    fn concurrent_checks_of_one_file_share_one_read() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::new(temp.path().join("verified"));
        let path = temp.path().join("shared-blob");
        std::fs::write(&path, b"shared weights").unwrap();
        settle(&path);
        let path = std::fs::canonicalize(&path).unwrap();
        let reads_before = read_counts::of(&path);
        let (leading, lead_started) = std::sync::mpsc::channel();
        let first = std::thread::spawn({
            let cache = cache.clone();
            let path = path.clone();
            move || {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                let check = || {
                    let _ = leading.send(());
                    while shared_hash_waits::of(&path) == 0 {
                        if std::time::Instant::now() > deadline {
                            return Err(io::Error::other("no second check joined the read"));
                        }
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Ok(())
                };
                cache.verify(&path, &sha(b"shared weights"), &check)
            }
        });
        lead_started
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the first check starts its read");
        let second = cache.sha256(&path, &|| Ok(())).unwrap();
        assert_eq!(
            first.join().unwrap().unwrap(),
            SourceVerification::Hashed,
            "the first check reads the file"
        );
        assert_eq!(
            second,
            (sha(b"shared weights"), SourceVerification::Reused),
            "the second check takes the first one's digest"
        );
        assert_eq!(read_counts::of(&path) - reads_before, 1, "one read in all");
    }

    /// Two workers verifying one blob: the first to finish hard-links it into its snapshot while
    /// the second is still reading. The second verifies it too, and records the linked file's
    /// stamp, so the next check reads nothing.
    #[test]
    fn a_file_hard_linked_while_it_is_verified_is_verified_and_recorded() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::new(temp.path().join("verified"));
        let path = temp.path().join("blob");
        std::fs::write(&path, b"weights").unwrap();
        settle(&path);
        let path = std::fs::canonicalize(&path).unwrap();
        // Past one timestamp tick, so the link is certain to move the change time.
        std::thread::sleep(std::time::Duration::from_millis(30));
        let entry = temp.path().join("entry");
        let link_once = || {
            if !entry.exists() {
                std::fs::hard_link(&path, &entry)?;
            }
            Ok(())
        };
        let before = SourceStampV1::of(&path, clock()).unwrap();
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &link_once).unwrap(),
            SourceVerification::Hashed
        );
        assert!(
            !before.identifies_same_entry(&SourceStampV1::of(&path, clock()).unwrap()),
            "the link moved the stamp"
        );
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &|| Ok(())).unwrap(),
            SourceVerification::Reused
        );
    }

    #[test]
    fn a_racy_stamp_is_not_trusted() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::new(temp.path().join("verified"));
        let path = temp.path().join("blob");
        std::fs::write(&path, b"weights").unwrap();
        settle(&path);
        let path = std::fs::canonicalize(&path).unwrap();
        let ok = || Ok(());
        // Observation inside the active write-granularity window of mtime is racy and never cached.
        let _racy = racy_clock_for(&path);
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Hashed
        );
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Hashed
        );
    }

    #[test]
    fn an_unledgered_digest_is_recorded_once_and_shared_with_verify() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::for_data_dir(temp.path());
        let path = temp.path().join("blob");
        std::fs::write(&path, b"weights").unwrap();
        settle_at(&path, std::time::Duration::from_secs(20));
        let path = std::fs::canonicalize(&path).unwrap();
        let ok = || Ok(());
        assert_eq!(
            cache.sha256(&path, &ok).unwrap(),
            (sha(b"weights"), SourceVerification::Hashed)
        );
        assert_eq!(
            cache.sha256(&path, &ok).unwrap(),
            (sha(b"weights"), SourceVerification::Reused)
        );
        // A digest recorded without a ledger serves a later ledger check of the same bytes.
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Reused
        );
        // A same-size rewrite with a new modification time re-hashes in both `verify` and `sha256`.
        std::fs::write(&path, b"WEIGHTS").unwrap();
        settle_at(&path, std::time::Duration::from_secs(5));
        assert_eq!(
            cache
                .verify(&path, &sha(b"weights"), &ok)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            cache.sha256(&path, &ok).unwrap(),
            (sha(b"WEIGHTS"), SourceVerification::Hashed)
        );
    }

    #[test]
    fn a_hash_taken_elsewhere_is_recorded_only_while_the_stamp_is_unchanged() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::for_data_dir(temp.path());
        let path = temp.path().join("blob");
        std::fs::write(&path, b"weights").unwrap();
        settle(&path);
        let path = std::fs::canonicalize(&path).unwrap();
        let ok = || Ok(());
        let observed = cache.observe(&path).unwrap();
        assert!(cache.record_hashed(observed, &sha(b"weights")).unwrap());
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Reused
        );
        // Changed between the observation and the record: nothing is recorded.
        let observed = cache.observe(&path).unwrap();
        std::fs::write(&path, b"WEIGHTS").unwrap();
        settle(&path);
        assert!(!cache.record_hashed(observed, &sha(b"weights")).unwrap());
        assert_eq!(
            cache
                .verify(&path, &sha(b"weights"), &ok)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    /// Lists every regular file under `root`, like a produced-artifact walk.
    fn list(root: &Path) -> io::Result<Vec<PathBuf>> {
        let mut files = Vec::new();
        for entry in std::fs::read_dir(root)? {
            files.push(entry?.path());
        }
        Ok(files)
    }

    #[test]
    fn a_tree_is_fingerprinted_once_until_any_file_is_added_removed_or_changed() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::new(temp.path().join("verified"));
        let root = temp.path().join("model");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("a.safetensors"), b"weights").unwrap();
        settle(&root.join("a.safetensors"));
        let calls = std::cell::Cell::new(0);
        let run = || {
            cache.tree_fingerprint(
                &root,
                || list(&root),
                || {
                    calls.set(calls.get() + 1);
                    Ok::<_, io::Error>(format!("fp-{}", calls.get()))
                },
                |_| true,
            )
        };
        assert_eq!(run().unwrap(), ("fp-1".into(), SourceVerification::Hashed));
        assert_eq!(run().unwrap(), ("fp-1".into(), SourceVerification::Reused));
        assert_eq!(calls.get(), 1, "an unchanged tree is not read again");

        std::fs::write(root.join("b.json"), b"{}").unwrap();
        settle(&root.join("b.json"));
        assert_eq!(run().unwrap().1, SourceVerification::Hashed, "added");
        assert_eq!(run().unwrap().1, SourceVerification::Reused);

        std::fs::remove_file(root.join("b.json")).unwrap();
        assert_eq!(run().unwrap().1, SourceVerification::Hashed, "removed");
        assert_eq!(run().unwrap().1, SourceVerification::Reused);

        // Same size with a new mtime is re-fingerprinted.
        let path = root.join("a.safetensors");
        std::fs::write(&path, b"WEIGHTS").unwrap();
        settle_at(&path, std::time::Duration::from_secs(5));
        assert_eq!(run().unwrap().1, SourceVerification::Hashed, "substituted");
        assert_eq!(run().unwrap().1, SourceVerification::Reused);

        // A file whose observation falls within the racy window is fingerprinted, never recorded.
        let c_path = root.join("c.json");
        std::fs::write(&c_path, b"{}").unwrap();
        settle_at(&c_path, std::time::Duration::from_secs(15));
        let _racy = racy_clock_for(&c_path);
        assert_eq!(run().unwrap().1, SourceVerification::Hashed);
        assert_eq!(run().unwrap().1, SourceVerification::Hashed);
    }

    /// A store that cannot be written never refuses correct bytes: the check succeeds, reports
    /// `Hashed`, and the next check hashes again.
    #[test]
    fn an_unwritable_store_still_verifies_correct_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let blocker = temp.path().join("not-a-directory");
        std::fs::write(&blocker, b"").unwrap();
        let cache = VerifiedSourceCache::new(blocker.join("verified"));
        let path = temp.path().join("blob");
        std::fs::write(&path, b"weights").unwrap();
        settle(&path);
        let path = std::fs::canonicalize(&path).unwrap();
        let ok = || Ok(());
        for _ in 0..2 {
            assert_eq!(
                cache.verify(&path, &sha(b"weights"), &ok).unwrap(),
                SourceVerification::Hashed
            );
            assert_eq!(
                cache.sha256(&path, &ok).unwrap(),
                (sha(b"weights"), SourceVerification::Hashed)
            );
        }
        let observed = cache.observe(&path).unwrap();
        assert!(!cache.record_hashed(observed, &sha(b"weights")).unwrap());
        let root = temp.path().join("tree");
        std::fs::create_dir_all(&root).unwrap();
        let (_, verification) = cache
            .tree_fingerprint(
                &root,
                || Ok::<_, io::Error>(Vec::new()),
                || Ok("fp".into()),
                |_| true,
            )
            .unwrap();
        assert_eq!(verification, SourceVerification::Hashed);
    }

    /// The racy rule is measured from the stamp taken BEFORE the hash: a file that was racy when
    /// verification began is not recorded even though it has settled by the time the hash ends.
    #[test]
    fn the_racy_rule_uses_the_stamp_taken_before_the_hash() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::new(temp.path().join("verified"));
        let path = temp.path().join("blob");
        std::fs::write(&path, b"weights").unwrap();
        settle(&path);
        let path = std::fs::canonicalize(&path).unwrap();
        // The file settled ten seconds ago by the system clock. A store clock aligned to its
        // modified time dates the before-stamp inside the racy window; the hash's `check` puts the
        // clock right, so every stamp after it is settled.
        let skew = std::cell::RefCell::new(Some(racy_clock_for(&path)));
        let settle_clock = || {
            skew.borrow_mut().take();
            Ok(())
        };
        assert_eq!(
            cache
                .verify(&path, &sha(b"weights"), &settle_clock)
                .unwrap(),
            SourceVerification::Hashed
        );
        assert!(skew.borrow().is_none(), "the hash ran");
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &|| Ok(())).unwrap(),
            SourceVerification::Hashed,
            "a verdict whose before-stamp was racy is never reused"
        );

        // The same rule for a caller's own hash: observed while racy, recorded once settled.
        let path = temp.path().join("other");
        std::fs::write(&path, b"other").unwrap();
        settle(&path);
        let path = std::fs::canonicalize(&path).unwrap();
        let observed = {
            let _racy = racy_clock_for(&path);
            cache.observe(&path).unwrap()
        };
        assert!(!SourceStampV1::of(&path, clock())
            .unwrap()
            .is_racy_for_verified_cache());
        assert!(
            !cache.record_hashed(observed, &sha(b"other")).unwrap(),
            "a verdict whose before-stamp was racy is never recorded"
        );
        assert_eq!(cache.recorded(&path), None);
    }

    /// A trusted record for the unchanged file that names other bytes answers a mismatch without
    /// reading the file, and the valid record survives.
    #[test]
    fn a_known_mismatch_is_answered_without_reading() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::new(temp.path().join("verified"));
        let path = temp.path().join("blob");
        std::fs::write(&path, b"weights").unwrap();
        settle(&path);
        let path = std::fs::canonicalize(&path).unwrap();
        let ok = || Ok(());
        cache.sha256(&path, &ok).unwrap();
        let reads = read_counts::of(&path);
        let error = cache.verify(&path, &sha(b"other"), &ok).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(read_counts::of(&path), reads, "the mismatch read no bytes");
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Reused,
            "the valid record was kept"
        );
    }

    /// A file that appears in the tree and vanishes again while it is fingerprinted, or a
    /// fingerprint the caller rejects, is never reused.
    #[test]
    fn a_transient_file_or_rejected_fingerprint_does_not_poison_the_tree_record() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::new(temp.path().join("verified"));
        let root = temp.path().join("model");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("a.safetensors"), b"weights").unwrap();
        settle(&root.join("a.safetensors"));
        let transient = root.join(".provenance.tmp");
        let (_, first) = cache
            .tree_fingerprint(
                &root,
                || list(&root),
                || {
                    std::fs::write(&transient, b"x").unwrap();
                    std::fs::remove_file(&transient).unwrap();
                    Ok::<_, io::Error>("poisoned".to_owned())
                },
                |_| true,
            )
            .unwrap();
        assert_eq!(first, SourceVerification::Hashed);
        let run = |fingerprint: &'static str, accept: bool| {
            cache
                .tree_fingerprint(
                    &root,
                    || list(&root),
                    || Ok::<_, io::Error>(fingerprint.to_owned()),
                    |_| accept,
                )
                .unwrap()
        };
        assert_eq!(
            run("rejected", false),
            ("rejected".to_owned(), SourceVerification::Hashed),
            "the transient fingerprint was not reused"
        );
        assert_eq!(
            run("good", true),
            ("good".to_owned(), SourceVerification::Hashed),
            "the rejected fingerprint was not recorded"
        );
        assert_eq!(
            run("unused", true),
            ("good".to_owned(), SourceVerification::Reused)
        );
    }

    /// Identity-keyed records survive a folder move within the same volume and are shared across
    /// hard links; when the filesystem reports no stable identity, the realpath key stays.
    #[test]
    fn identity_keyed_records_survive_folder_move_and_hard_link_and_fall_back_without_identity() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::for_data_dir(temp.path());
        let ok = || Ok(());

        // Folder move within the same volume: zero re-hash for both file verify and tree fingerprint.
        let folder_a = temp.path().join("models-a");
        std::fs::create_dir_all(&folder_a).unwrap();
        let file_a = folder_a.join("model.safetensors");
        std::fs::write(&file_a, b"weights-move").unwrap();
        settle(&file_a);
        let real_a = std::fs::canonicalize(&file_a).unwrap();
        let digest = sha(b"weights-move");
        assert_eq!(
            cache.verify(&real_a, &digest, &ok).unwrap(),
            SourceVerification::Hashed
        );
        assert_eq!(read_counts::of(&real_a), 1);

        let tree_calls = std::cell::Cell::new(0);
        assert_eq!(
            cache
                .tree_fingerprint(
                    &folder_a,
                    || list(&folder_a),
                    || {
                        tree_calls.set(tree_calls.get() + 1);
                        Ok::<_, io::Error>("tree-fp".to_owned())
                    },
                    |_| true,
                )
                .unwrap(),
            ("tree-fp".to_owned(), SourceVerification::Hashed)
        );

        let folder_b = temp.path().join("models-b");
        std::fs::rename(&folder_a, &folder_b).unwrap();
        let real_b = std::fs::canonicalize(folder_b.join("model.safetensors")).unwrap();
        assert_ne!(real_a, real_b);
        assert_eq!(
            cache.verify(&real_b, &digest, &ok).unwrap(),
            SourceVerification::Reused,
            "folder move within the same volume reuses identity-keyed record"
        );
        assert_eq!(
            read_counts::of(&real_b),
            0,
            "moved file was never read again"
        );
        assert_eq!(
            cache
                .tree_fingerprint(
                    &folder_b,
                    || list(&folder_b),
                    || {
                        tree_calls.set(tree_calls.get() + 1);
                        Ok::<_, io::Error>("unexpected".to_owned())
                    },
                    |_| true,
                )
                .unwrap(),
            ("tree-fp".to_owned(), SourceVerification::Reused),
            "folder move within the same volume reuses tree fingerprint"
        );
        assert_eq!(tree_calls.get(), 1);

        // Hard link shares its target's identity-keyed record.
        let hard_link = temp.path().join("hard-link.safetensors");
        std::fs::hard_link(&real_b, &hard_link).unwrap();
        let real_link = std::fs::canonicalize(&hard_link).unwrap();
        assert_eq!(
            cache.verify(&real_link, &digest, &ok).unwrap(),
            SourceVerification::Reused,
            "hard link reuses target's identity-keyed record"
        );
        assert_eq!(read_counts::of(&real_link), 0);

        // Filesystem reporting no stable identity falls back to realpath keying.
        let _no_id = StampFixtureGuard::no_file_identity();
        let no_id_dir_a = temp.path().join("no-id-a");
        std::fs::create_dir_all(&no_id_dir_a).unwrap();
        let no_id_file_a = no_id_dir_a.join("blob.safetensors");
        std::fs::write(&no_id_file_a, b"no-id-weights").unwrap();
        settle(&no_id_file_a);
        let real_no_id_a = std::fs::canonicalize(&no_id_file_a).unwrap();
        let no_id_digest = sha(b"no-id-weights");
        assert_eq!(
            cache.verify(&real_no_id_a, &no_id_digest, &ok).unwrap(),
            SourceVerification::Hashed
        );
        assert_eq!(
            cache.verify(&real_no_id_a, &no_id_digest, &ok).unwrap(),
            SourceVerification::Reused,
            "realpath fallback reuses record while path is unchanged"
        );
        let no_id_dir_b = temp.path().join("no-id-b");
        std::fs::rename(&no_id_dir_a, &no_id_dir_b).unwrap();
        let real_no_id_b = std::fs::canonicalize(no_id_dir_b.join("blob.safetensors")).unwrap();
        assert_eq!(
            cache.verify(&real_no_id_b, &no_id_digest, &ok).unwrap(),
            SourceVerification::Hashed,
            "without stable identity, moving the folder re-hashes under the new realpath"
        );
    }

    /// Per D7, ctime / change-time moves (e.g. chmod or a new hard link) do not force a re-hash
    /// in lookup, `record_hashed`, `attest_recorded`, `record_verified_stamp`, or
    /// `tree_fingerprint`.
    #[test]
    fn chmod_causes_no_rehash_across_verified_source_cache_operations() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::for_data_dir(temp.path());
        let dir = temp.path().join("model");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.safetensors");
        std::fs::write(&path, b"weights-chmod").unwrap();
        settle(&path);
        let real = std::fs::canonicalize(&path).unwrap();
        let digest = sha(b"weights-chmod");
        let ok = || Ok(());

        let touch_ctime = |target: &Path| {
            std::thread::sleep(std::time::Duration::from_millis(25));
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let mut perms = std::fs::metadata(target).unwrap().permissions();
                let toggled = if perms.mode() & 0o004 != 0 {
                    perms.mode() & !0o004
                } else {
                    perms.mode() | 0o004
                };
                perms.set_mode(toggled);
                std::fs::set_permissions(target, perms).unwrap();
            }
            // Windows-only: `set_readonly(false)` clears the read-only attribute; the lint's
            // world-writable concern is a Unix mode-bit hazard that cannot occur here.
            #[cfg(windows)]
            #[allow(clippy::permissions_set_readonly_false)]
            {
                let mut perms = std::fs::metadata(target).unwrap().permissions();
                perms.set_readonly(true);
                std::fs::set_permissions(target, perms.clone()).unwrap();
                perms.set_readonly(false);
                std::fs::set_permissions(target, perms).unwrap();
            }
        };

        // 1. Lookup (`verify` / `sha256` / `recorded`) + `attest_recorded` survive chmod.
        assert_eq!(
            cache.verify(&real, &digest, &ok).unwrap(),
            SourceVerification::Hashed
        );
        let reads_after_first = read_counts::of(&real);
        let before_chmod = SourceStampV1::of(&real, StoreClockV1::SYSTEM).unwrap();
        touch_ctime(&real);
        let after_chmod = SourceStampV1::of(&real, StoreClockV1::SYSTEM).unwrap();
        assert!(
            !before_chmod.identifies_same_entry(&after_chmod),
            "chmod moved change time (other SourceStampV1 users still see it)"
        );
        assert_eq!(
            cache.verify(&real, &digest, &ok).unwrap(),
            SourceVerification::Reused
        );
        assert_eq!(
            cache.sha256(&real, &ok).unwrap(),
            (digest.clone(), SourceVerification::Reused)
        );
        assert_eq!(cache.recorded(&real).as_deref(), Some(digest.as_str()));
        assert!(
            cache.attest_recorded(&real, &digest).is_some(),
            "attest_recorded reuses digest after chmod"
        );
        assert_eq!(
            read_counts::of(&real),
            reads_after_first,
            "chmod caused zero re-reads"
        );

        // 2. `record_hashed` succeeds when chmod lands between `observe` and `record_hashed`.
        let path2 = temp.path().join("observed.safetensors");
        std::fs::write(&path2, b"observed-bytes").unwrap();
        settle(&path2);
        let real2 = std::fs::canonicalize(&path2).unwrap();
        let digest2 = sha(b"observed-bytes");
        let observed = cache.observe(&real2).unwrap();
        touch_ctime(&real2);
        assert!(
            cache.record_hashed(observed, &digest2).unwrap(),
            "record_hashed ignores ctime move between observe and record"
        );
        assert_eq!(
            cache.verify(&real2, &digest2, &ok).unwrap(),
            SourceVerification::Reused
        );

        // 3. `record_verified_stamp` succeeds when chmod happened after stamp capture.
        let path3 = temp.path().join("plan.safetensors");
        std::fs::write(&path3, b"plan-bytes").unwrap();
        settle(&path3);
        let real3 = std::fs::canonicalize(&path3).unwrap();
        let digest3 = sha(b"plan-bytes");
        let plan_stamp = SourceStampV1::of(&real3, StoreClockV1::SYSTEM).unwrap();
        touch_ctime(&real3);
        assert!(
            cache
                .record_verified_stamp(&real3, &digest3, &plan_stamp)
                .unwrap(),
            "record_verified_stamp ignores ctime move"
        );
        assert_eq!(
            cache.verify(&real3, &digest3, &ok).unwrap(),
            SourceVerification::Reused
        );

        // 4. `tree_fingerprint` survives chmod on a file in the tree.
        let tree_calls = std::cell::Cell::new(0);
        let run_tree = || {
            cache
                .tree_fingerprint(
                    &dir,
                    || list(&dir),
                    || {
                        tree_calls.set(tree_calls.get() + 1);
                        Ok::<_, io::Error>(format!("fp-{}", tree_calls.get()))
                    },
                    |_| true,
                )
                .unwrap()
        };
        assert_eq!(run_tree(), ("fp-1".to_owned(), SourceVerification::Hashed));
        touch_ctime(&real);
        assert_eq!(run_tree(), ("fp-1".to_owned(), SourceVerification::Reused));
        assert_eq!(tree_calls.get(), 1);
    }

    /// Per D6, a Windows FAT/exFAT/SMB volume reporting a zero change time is recorded and reused
    /// without re-hashing.
    #[test]
    fn windows_fat_exfat_zero_change_time_fixture_is_recorded_and_reused() {
        let _zero_ctime = StampFixtureGuard::zero_change_time();
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::for_data_dir(temp.path());
        let dir = temp.path().join("fat-model");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.safetensors");
        std::fs::write(&path, b"fat-weights").unwrap();
        settle(&path);
        let real = std::fs::canonicalize(&path).unwrap();
        let digest = sha(b"fat-weights");
        let ok = || Ok(());

        let stamp = stamp_of(&real).unwrap();
        #[cfg(unix)]
        assert_eq!(stamp.changed_nanos, 0);
        #[cfg(windows)]
        {
            assert_eq!(stamp.change_time, 0);
            assert!(
                stamp.is_weak(),
                "SourceStampV1::is_weak stays true for other users"
            );
        }

        assert_eq!(
            cache.verify(&real, &digest, &ok).unwrap(),
            SourceVerification::Hashed
        );
        let reads = read_counts::of(&real);
        assert_eq!(
            cache.verify(&real, &digest, &ok).unwrap(),
            SourceVerification::Reused,
            "zero-change-time fixture is recorded and reused"
        );
        assert_eq!(
            cache.sha256(&real, &ok).unwrap(),
            (digest.clone(), SourceVerification::Reused)
        );
        assert_eq!(read_counts::of(&real), reads);

        // `record_verified_stamp` and `tree_fingerprint` also record and reuse under zero ctime.
        let path2 = dir.join("extra.safetensors");
        std::fs::write(&path2, b"fat-extra").unwrap();
        settle(&path2);
        let real2 = std::fs::canonicalize(&path2).unwrap();
        let digest2 = sha(b"fat-extra");
        let zero_stamp = stamp_of(&real2).unwrap();
        assert!(cache
            .record_verified_stamp(&real2, &digest2, &zero_stamp)
            .unwrap());
        assert_eq!(
            cache.verify(&real2, &digest2, &ok).unwrap(),
            SourceVerification::Reused
        );

        let tree_calls = std::cell::Cell::new(0);
        let run_tree = || {
            cache
                .tree_fingerprint(
                    &dir,
                    || list(&dir),
                    || {
                        tree_calls.set(tree_calls.get() + 1);
                        Ok::<_, io::Error>(format!("fat-fp-{}", tree_calls.get()))
                    },
                    |_| true,
                )
                .unwrap()
        };
        assert_eq!(
            run_tree(),
            ("fat-fp-1".to_owned(), SourceVerification::Hashed)
        );
        assert_eq!(
            run_tree(),
            ("fat-fp-1".to_owned(), SourceVerification::Reused)
        );
        assert_eq!(tree_calls.get(), 1);
    }

    /// Future-dated files (mtime ahead of the current clock by more than one timestamp tick) are
    /// recorded and reused, and a subsequent write with the current mtime triggers one re-hash.
    #[test]
    fn future_dated_mtime_is_recorded_and_reused_until_modified() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::for_data_dir(temp.path());
        let path = temp.path().join("future.safetensors");
        std::fs::write(&path, b"future-weights").unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(3600))
            .unwrap();
        let real = std::fs::canonicalize(&path).unwrap();
        let digest = sha(b"future-weights");
        let ok = || Ok(());

        // Other SourceStampV1 users still treat future-dated stamps as racy.
        let live_stamp = SourceStampV1::of(&real, StoreClockV1::SYSTEM).unwrap();
        assert!(live_stamp.is_future_dated());
        assert!(live_stamp.is_racy());
        assert!(!live_stamp.is_racy_for_verified_cache());

        assert_eq!(
            cache.verify(&real, &digest, &ok).unwrap(),
            SourceVerification::Hashed
        );
        let reads = read_counts::of(&real);
        assert_eq!(
            cache.verify(&real, &digest, &ok).unwrap(),
            SourceVerification::Reused,
            "future-dated file is recorded and reused"
        );
        assert_eq!(read_counts::of(&real), reads);

        // An ordinary write sets mtime back to the current time (differs from future mtime):
        // re-hashed once.
        std::fs::write(&real, b"future-weightS").unwrap();
        settle(&real);
        let new_digest = sha(b"future-weightS");
        assert_eq!(
            cache.verify(&real, &new_digest, &ok).unwrap(),
            SourceVerification::Hashed
        );
        assert_eq!(read_counts::of(&real), reads + 1);
        assert_eq!(
            cache.verify(&real, &new_digest, &ok).unwrap(),
            SourceVerification::Reused
        );
        assert_eq!(read_counts::of(&real), reads + 1);
    }

    #[test]
    fn unchanged_external_library_reuses_a_migrated_receipt_across_data_dirs() {
        let temp = tempfile::tempdir().unwrap();
        let library = temp.path().join("library");
        let first = temp.path().join("first-data");
        let second = temp.path().join("second-data");
        let host_cache = temp.path().join("host-cache");
        std::fs::create_dir_all(&library).unwrap();
        let library = std::fs::canonicalize(&library).unwrap();
        let _first_library =
            crate::hf_home::test_support::CacheRootGuard::new(first.clone(), library.clone());
        let _second_library =
            crate::hf_home::test_support::CacheRootGuard::new(second.clone(), library.clone());
        // Exercise the same library selection the API and worker use without writing to
        // the real OS cache. The isolated stores below exercise actual verdict reuse.
        let configured_first = VerifiedSourceCache::for_data_dir(&first);
        let configured_second = VerifiedSourceCache::for_data_dir(&second);
        if let Some(paths) = crate::app_paths::AppPaths::platform_default_checked() {
            let shared = configured_first.shared_root(&library).unwrap();
            assert!(shared.starts_with(paths.cache_dir));
            assert_eq!(configured_second.shared_root(&library), Some(shared));
            assert!(configured_first.shared_root(&first).is_none());
        }
        let path = library.join("weights.safetensors");
        std::fs::write(&path, b"weights").unwrap();
        settle_at(&path, std::time::Duration::from_secs(20));
        let real = std::fs::canonicalize(&path).unwrap();
        let ok = || Ok(());
        let legacy = VerifiedSourceCache::with_fallback(
            first.join(VERIFIED_SOURCES_RELATIVE_DIR),
            first.join(VERIFIED_SOURCES_FALLBACK_RELATIVE_DIR),
        );
        assert_eq!(
            legacy.verify(&real, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Hashed
        );
        let reads = read_counts::of(&real);
        let upgraded = legacy.with_shared_library(library.clone(), &host_cache);
        assert_eq!(
            upgraded.verify(&real, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Reused
        );
        let fresh = VerifiedSourceCache::with_fallback(
            second.join(VERIFIED_SOURCES_RELATIVE_DIR),
            second.join(VERIFIED_SOURCES_FALLBACK_RELATIVE_DIR),
        )
        .with_shared_library(library.clone(), &host_cache);
        assert_eq!(
            fresh.verify(&real, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Reused
        );
        assert_eq!(read_counts::of(&real), reads);
        assert!(!second.join(VERIFIED_SOURCES_RELATIVE_DIR).exists());

        let fingerprints = std::cell::Cell::new(0);
        let tree = |cache: &VerifiedSourceCache| {
            cache.tree_fingerprint(
                &library,
                || list(&library),
                || {
                    fingerprints.set(fingerprints.get() + 1);
                    Ok::<_, io::Error>(format!("tree-{}", fingerprints.get()))
                },
                |_| true,
            )
        };
        assert_eq!(tree(&upgraded).unwrap().1, SourceVerification::Hashed);
        assert_eq!(tree(&fresh).unwrap().1, SourceVerification::Reused);
        assert_eq!(fingerprints.get(), 1);

        // Invalidate the unchanged-verdict optimization on a same-size rewrite.
        std::fs::write(&real, b"WEIGHTS").unwrap();
        settle_at(&real, std::time::Duration::from_secs(5));
        assert_eq!(
            fresh
                .verify(&real, &sha(b"weights"), &ok)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        let before = read_counts::of(&real);
        assert_eq!(
            upgraded.verify(&real, &sha(b"WEIGHTS"), &ok).unwrap(),
            SourceVerification::Hashed
        );
        assert_eq!(
            fresh.verify(&real, &sha(b"WEIGHTS"), &ok).unwrap(),
            SourceVerification::Reused
        );
        assert_eq!(read_counts::of(&real), before + 1);
        assert_eq!(tree(&fresh).unwrap().1, SourceVerification::Hashed);
        assert_eq!(tree(&upgraded).unwrap().1, SourceVerification::Reused);
        assert_eq!(fingerprints.get(), 2);

        // A file outside the configured shared source library retains the private data-dir store.
        let other_file = temp.path().join("private.safetensors");
        std::fs::write(&other_file, b"private").unwrap();
        settle_at(&other_file, std::time::Duration::from_secs(20));
        let other_file = std::fs::canonicalize(other_file).unwrap();
        assert_eq!(
            upgraded.sha256(&other_file, &ok).unwrap().1,
            SourceVerification::Hashed
        );
        assert_eq!(
            fresh.sha256(&other_file, &ok).unwrap().1,
            SourceVerification::Hashed
        );
    }

    #[test]
    fn unavailable_host_library_cache_uses_the_existing_data_dir_verdict_store() {
        let temp = tempfile::tempdir().unwrap();
        let library = temp.path().join("library");
        let local = temp.path().join("data").join(VERIFIED_SOURCES_RELATIVE_DIR);
        let host_cache = temp.path().join("host-cache");
        std::fs::create_dir_all(&library).unwrap();
        std::fs::create_dir_all(&host_cache).unwrap();
        std::fs::write(host_cache.join("verified-model-libraries"), b"blocked").unwrap();
        let library = std::fs::canonicalize(library).unwrap();
        let cache =
            VerifiedSourceCache::new(&local).with_shared_library(library.clone(), &host_cache);
        let path = library.join("weights");
        std::fs::write(&path, b"weights").unwrap();
        settle_at(&path, std::time::Duration::from_secs(20));
        let path = std::fs::canonicalize(path).unwrap();
        let ok = || Ok(());
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Hashed
        );
        assert!(local.is_dir());
        assert_eq!(
            cache.verify(&path, &sha(b"weights"), &ok).unwrap(),
            SourceVerification::Reused
        );
    }

    /// When the main store under `models/portable-attempts/.verified-sources` cannot be written,
    /// `VerifiedSourceCache::for_data_dir` falls back to `cache/verified-sources` under the
    /// worker's data directory so subsequent checks reuse the verdict without re-hashing.
    #[test]
    fn unwritable_main_store_falls_back_to_worker_data_dir() {
        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        std::fs::create_dir_all(data_dir.join("models")).unwrap();
        // Block the main store path with a regular file so creating `.verified-sources` fails.
        std::fs::write(data_dir.join("models/portable-attempts"), b"blocked").unwrap();

        let cache = VerifiedSourceCache::for_data_dir(&data_dir);
        let dir = temp.path().join("model");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.safetensors");
        std::fs::write(&path, b"fallback-weights").unwrap();
        settle(&path);
        let real = std::fs::canonicalize(&path).unwrap();
        let digest = sha(b"fallback-weights");
        let ok = || Ok(());

        assert_eq!(
            cache.verify(&real, &digest, &ok).unwrap(),
            SourceVerification::Hashed
        );
        let reads = read_counts::of(&real);
        assert_eq!(
            cache.verify(&real, &digest, &ok).unwrap(),
            SourceVerification::Reused,
            "second check reuses record from fallback store"
        );
        assert_eq!(read_counts::of(&real), reads);
        assert!(
            data_dir
                .join(VERIFIED_SOURCES_FALLBACK_RELATIVE_DIR)
                .is_dir(),
            "fallback directory was created under data_dir"
        );

        // Tree fingerprints also fall back cleanly.
        let calls = std::cell::Cell::new(0);
        let run_tree = || {
            cache
                .tree_fingerprint(
                    &dir,
                    || list(&dir),
                    || {
                        calls.set(calls.get() + 1);
                        Ok::<_, io::Error>(format!("fallback-fp-{}", calls.get()))
                    },
                    |_| true,
                )
                .unwrap()
        };
        assert_eq!(
            run_tree(),
            ("fallback-fp-1".to_owned(), SourceVerification::Hashed)
        );
        assert_eq!(
            run_tree(),
            ("fallback-fp-1".to_owned(), SourceVerification::Reused)
        );
        assert_eq!(calls.get(), 1);

        // Mismatch invalidates the fallback record as well.
        std::fs::write(&real, b"fallback-weightX").unwrap();
        settle_at(&real, std::time::Duration::from_secs(5));
        assert_eq!(
            cache.verify(&real, &digest, &ok).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(cache.recorded(&real), None);
    }

    /// AC2: changing one byte of a file with a new modification time causes exactly one re-hash.
    #[test]
    fn changing_one_byte_with_new_mtime_causes_exactly_one_rehash() {
        let temp = tempfile::tempdir().unwrap();
        let cache = VerifiedSourceCache::for_data_dir(temp.path());
        let path = temp.path().join("model.safetensors");
        std::fs::write(&path, b"abcdef0123456789").unwrap();
        settle_at(&path, std::time::Duration::from_secs(20));
        let real = std::fs::canonicalize(&path).unwrap();
        let ok = || Ok(());

        let (first_sha, first_ver) = cache.sha256(&real, &ok).unwrap();
        assert_eq!(first_ver, SourceVerification::Hashed);
        assert_eq!(read_counts::of(&real), 1);

        let (second_sha, second_ver) = cache.sha256(&real, &ok).unwrap();
        assert_eq!(second_sha, first_sha);
        assert_eq!(second_ver, SourceVerification::Reused);
        assert_eq!(read_counts::of(&real), 1);

        // Flip exactly one byte and advance mtime.
        std::fs::write(&real, b"abcdef0123456788").unwrap();
        settle_at(&real, std::time::Duration::from_secs(5));

        let (third_sha, third_ver) = cache.sha256(&real, &ok).unwrap();
        assert_ne!(third_sha, first_sha);
        assert_eq!(third_ver, SourceVerification::Hashed);
        assert_eq!(
            read_counts::of(&real),
            2,
            "one-byte change with new mtime caused exactly one re-hash"
        );

        let (fourth_sha, fourth_ver) = cache.sha256(&real, &ok).unwrap();
        assert_eq!(fourth_sha, third_sha);
        assert_eq!(fourth_ver, SourceVerification::Reused);
        assert_eq!(
            read_counts::of(&real),
            2,
            "subsequent check reuses the newly recorded hash"
        );
    }

    /// `resolved_cache/produced.rs`, `model_artifacts/provenance.rs` and `checkpoint_plan_store.rs`
    /// rely on `SourceStampV1::identifies_same_entry` and `SourceStampV1::is_racy` keeping their
    /// strict change-time and future-date checks.
    #[test]
    fn other_source_stamp_users_keep_strict_change_time_and_racy_match() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("produced.safetensors");
        std::fs::write(&path, b"weights").unwrap();
        settle(&path);
        let original = SourceStampV1::of(&path, StoreClockV1::SYSTEM).unwrap();

        // Same-size rewrite restoring mtime still fails `identifies_same_entry` (ctime moved),
        // even though `VerifiedSourceCache`'s `matches_without_change_time` drops ctime.
        let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));
        std::fs::write(&path, b"WEIGHTS").unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
        let rewritten = SourceStampV1::of(&path, StoreClockV1::SYSTEM).unwrap();
        assert!(
            !original.identifies_same_entry(&rewritten),
            "other SourceStampV1 users still catch ctime moves"
        );
        assert!(
            original.matches_without_change_time(&rewritten),
            "VerifiedSourceCache helper drops ctime per D7"
        );

        // Future-dated mtime is still rejected by `is_racy()` for other users.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(60))
            .unwrap();
        let future = SourceStampV1::of(&path, StoreClockV1::SYSTEM).unwrap();
        assert!(
            future.is_racy(),
            "other users still treat future mtime as racy"
        );
        assert!(
            !future.is_racy_for_verified_cache(),
            "VerifiedSourceCache records future-dated files"
        );
    }
}
