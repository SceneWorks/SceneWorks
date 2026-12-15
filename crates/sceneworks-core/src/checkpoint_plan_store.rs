//! Persisted checkpoint import plans and the approved-root primitives they resolve against
//! (epic 20398, sc-20634).
//!
//! The store owns `<data_dir>/checkpoints/`:
//!
//! * `approved-roots.json` — [`ApprovedRootsV1`]: the only place a linked library's absolute path
//!   lives. Plans and catalog records carry `rootId + relativePath`, never the path (E6).
//! * `inventory.json` — the [`CheckpointInventoryV1`] of catalog records (plan reference + summary).
//! * `plans/<planId>.json` — the immutable, complete [`ImportPlanV1`] each record references.
//!
//! and, outside that directory, `<data_dir>/models/imports/<installId>/` — the SceneWorks-owned
//! bytes of a MANAGED install (sc-20636, [`MANAGED_INSTALLS_RELATIVE_DIR`]). The only tree this
//! store ever deletes bytes from, and never a place a linked library lives.
//! * `bindings/<planId>.json` — per-layer filesystem stamps captured when the plan compiled, so a
//!   later resolve can skip re-hashing an unchanged multi-gigabyte source and must re-hash (and
//!   refuse on mismatch) as soon as the entry looks different.
//!
//! Compile = inspect (full-content, [`crate::checkpoint_inspector`]) → persist. Resolve = load the
//! record + plan, re-validate the record against the plan, resolve every layer's root, and verify
//! the bytes on disk are still the bytes the plan was compiled from. Every refusal is a typed
//! [`CheckpointPlanError`] raised before any loader is constructed.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::checkpoint_import::{
    CheckpointCatalogRecordV1, CheckpointImportContractError, CheckpointInventoryV1, ImportLayerV1,
    ImportPlanV1, ManagedProvenanceV1, SourceLocatorV1, CHECKPOINT_IMPORT_CONTRACT_VERSION,
};
use crate::checkpoint_inspector::{
    discover_library_root, inspect_checkpoint, CheckpointCandidateV1, CheckpointDiagnosticCodeV1,
    CheckpointDiagnosticSeverityV1, CheckpointDiagnosticV1, CheckpointInspectionRequestV1,
};
use crate::file_lock::FileLock;

/// Directory under the application data dir that holds every file this store owns.
pub const CHECKPOINTS_DIR: &str = "checkpoints";
pub const APPROVED_ROOTS_FILE: &str = "approved-roots.json";
pub const INVENTORY_FILE: &str = "inventory.json";
pub const PLANS_DIR: &str = "plans";
/// The prefix every inspector-emitted `plan_id` carries; see [`validate_plan_id`].
pub const PLAN_ID_PREFIX: &str = "checkpoint-plan-";
pub const BINDINGS_DIR: &str = "bindings";
/// Schema version of the per-plan `bindings/<planId>.json` document.
///
/// Versioned independently of [`CHECKPOINT_IMPORT_CONTRACT_VERSION`], which is the *wire* version
/// shared by the plan, record and inventory contracts: bindings are a private store cache whose
/// shape may move without moving anything a UI or an export reads. v1 stamps carry no observation
/// time and therefore cannot be dated against [`SOURCE_STAMP_GRANULARITY_NANOS`]; v2 adds
/// `observedNanos`. Bindings at any other version are read but never trusted — every stamp in them
/// is re-hashed once and rewritten at the current version.
///
/// Windows is at v3: its stamps gained the NTFS change time, volume serial number and file index,
/// so a v2 Windows document is re-hashed once. Unix stamps did not change and stay at v2.
pub const SOURCE_BINDINGS_SCHEMA_VERSION: u32 = if cfg!(windows) { 3 } else { 2 };
/// The coarsest timestamp granularity this store may be asked to reason about, in nanoseconds.
///
/// Windows FILETIME as observed through `last_write_time` advances on the ~15.625 ms system clock
/// tick, so two writes inside one tick are indistinguishable in every field a stamp carries. The
/// bound is applied on EVERY platform rather than per-`cfg`: a bindings document is portable (a
/// library on a shared or synced volume is stamped by whichever host resolved it last), so a
/// Unix-only relaxation would trust a Windows-written stamp on exactly the platform that cannot
/// discriminate. 20 ms is that tick rounded up, and it also clears exFAT's 10 ms mtime
/// quantization, so it holds on every filesystem an approved library root is supported on (NTFS,
/// APFS, ext4, exFAT). It does NOT cover FAT/FAT32, whose mtime quantizes to 2 s: a root on one of
/// those cannot date its own stamps finely enough for any fixed bound short of 2 s, and FAT32's
/// 4 GiB file cap keeps checkpoint weights off it in practice.
pub const SOURCE_STAMP_GRANULARITY_NANOS: i64 = 20_000_000;
/// The advisory file every read-modify-write of the store's SHARED documents serialises on.
///
/// `approved-roots.json` and `inventory.json` are each written atomically, but atomic write is not
/// atomic read-modify-write: the API process (root lifecycle) and the worker process (compile,
/// invalidate) both load a whole document, edit it, and write it back, so without a cross-process
/// lock the later writer silently discards whatever the other one committed in between. Same
/// pattern and same primitive as `resolved_cache::lock_metadata`.
pub const STORE_LOCK_FILE: &str = ".lock";
/// Every finalized managed install lives at `<data_dir>/models/imports/<installId>/` — the tree
/// SceneWorks has always installed imported models into, now addressed by install id.
///
/// It is deliberately NOT under `<data_dir>/checkpoints/`: the plan documents are metadata the
/// store rewrites freely, while these are the model bytes every existing consumer (`paths.model`,
/// the catalog's install-state sweep, the external-library runtime's anchor, the delete route)
/// already resolves. Keeping them in place is what lets managed ownership become transactional
/// without relocating anyone's models.
///
/// The whole subtree is SceneWorks-owned: it is the only tree
/// [`CheckpointPlanStore::remove_managed`] deletes bytes from, its location is derived from the
/// data dir rather than supplied by a caller, and a linked library is never under it (E6).
pub const MANAGED_INSTALLS_RELATIVE_DIR: &str = "models/imports";
/// Staging area for in-flight ingests. A sibling of the install root rather than a child, so a
/// half-written tree is never inside the directory consumers enumerate, and the commit is still a
/// rename within one filesystem.
pub const MANAGED_STAGING_RELATIVE_DIR: &str = "models/.import-staging";

#[cfg(test)]
const HASH_BUFFER_BYTES: usize = 1024 * 1024;

/// The longest user-chosen library label the store persists.
pub const MAX_ROOT_LABEL_BYTES: usize = 128;

/// One approved linked-library root: an opaque stable id, the absolute directory it names, and the
/// user's display label for it.
///
/// `label` is presentation only — nothing keys off it — and it is absent from roots written before
/// sc-20635, so it defaults to empty and [`Self::display_label`] falls back to the directory name.
/// The id and the label move independently: `rename_root` changes only the label, `relink_root`
/// changes only the path, and both keep every compiled plan's `rootId` valid.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ApprovedRootV1 {
    pub root_id: String,
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
}

impl ApprovedRootV1 {
    /// The label to show for this root: the user's own, else the directory's own name.
    pub fn display_label(&self) -> String {
        if !self.label.is_empty() {
            return self.label.clone();
        }
        self.path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.path.to_string_lossy().into_owned())
    }
}

/// The persisted approved-root set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ApprovedRootsV1 {
    pub schema_version: u32,
    pub roots: Vec<ApprovedRootV1>,
}

impl Default for ApprovedRootsV1 {
    fn default() -> Self {
        Self {
            schema_version: CHECKPOINT_IMPORT_CONTRACT_VERSION,
            roots: Vec::new(),
        }
    }
}

impl ApprovedRootsV1 {
    pub fn validate(&self) -> Result<(), CheckpointPlanError> {
        if self.schema_version != CHECKPOINT_IMPORT_CONTRACT_VERSION {
            return Err(CheckpointPlanError::Corrupt {
                what: APPROVED_ROOTS_FILE.to_owned(),
                message: format!(
                    "approved-roots schema version {} is unsupported; recompile/rescan required",
                    self.schema_version
                ),
            });
        }
        let mut ids = std::collections::BTreeSet::new();
        let mut paths = std::collections::BTreeSet::new();
        for root in &self.roots {
            if root.root_id.trim().is_empty() || !root.path.is_absolute() {
                return Err(CheckpointPlanError::Corrupt {
                    what: APPROVED_ROOTS_FILE.to_owned(),
                    message: format!(
                        "approved root {:?} must have a non-blank id and an absolute path",
                        root.root_id
                    ),
                });
            }
            if !root.label.is_empty() {
                validate_root_label(&root.label)?;
            }
            if !ids.insert(root.root_id.as_str()) {
                return Err(CheckpointPlanError::Corrupt {
                    what: APPROVED_ROOTS_FILE.to_owned(),
                    message: format!("approved root id {:?} is declared twice", root.root_id),
                });
            }
            // Two ids bound to one directory is the shape `relink_root` would create if a later
            // `approve_root` of the relinked path derived a fresh id: the same files would then
            // compile twice under two identities and only one of them would ever be relinked.
            if !paths.insert(root.path.as_path()) {
                return Err(CheckpointPlanError::Corrupt {
                    what: APPROVED_ROOTS_FILE.to_owned(),
                    message: format!(
                        "approved directory {} is bound to two root ids",
                        root.path.display()
                    ),
                });
            }
        }
        Ok(())
    }

    pub fn get(&self, root_id: &str) -> Option<&ApprovedRootV1> {
        self.roots.iter().find(|root| root.root_id == root_id)
    }

    /// The approved root already bound to `canonical_path`, whatever its id.
    pub fn get_by_path(&self, canonical_path: &Path) -> Option<&ApprovedRootV1> {
        self.roots.iter().find(|root| root.path == canonical_path)
    }
}

/// A user-chosen library label: printable, bounded, and never a path component.
fn validate_root_label(label: &str) -> Result<(), CheckpointPlanError> {
    let invalid = |reason: &str| CheckpointPlanError::InvalidRootLabel {
        label: label.to_owned(),
        reason: reason.to_owned(),
    };
    if label.trim().is_empty() {
        return Err(invalid("must not be blank"));
    }
    if label.len() > MAX_ROOT_LABEL_BYTES {
        return Err(invalid("must be at most 128 bytes"));
    }
    if label.chars().any(char::is_control) {
        return Err(invalid("must not contain control characters"));
    }
    Ok(())
}

/// The store's clock, read once per stamp capture.
///
/// Production always reads the system clock. The skewed constructor exists so a test can place a
/// stamp's observation outside [`SOURCE_STAMP_GRANULARITY_NANOS`] of the file it names — the
/// window is otherwise only reachable by sleeping through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreClockV1 {
    skew_nanos: i64,
}

impl StoreClockV1 {
    /// The real clock: what [`CheckpointPlanStore::open`] installs.
    pub const SYSTEM: Self = Self { skew_nanos: 0 };

    /// Test-only clock offset from the system clock by `skew_nanos`.
    #[doc(hidden)]
    pub const fn skewed(skew_nanos: i64) -> Self {
        Self { skew_nanos }
    }

    /// Nanoseconds since the Unix epoch, in the same unit and on the same timeline as a stamp's
    /// `modified_nanos`. `None` only if the clock is before the epoch or beyond `i64`, in which
    /// case no stamp can be dated and every stamp stays untrusted.
    fn now_nanos(self) -> Option<i64> {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()
            .and_then(|elapsed| i64::try_from(elapsed.as_nanos()).ok())
            .map(|now| now.saturating_add(self.skew_nanos))
    }
}

/// Filesystem stamp of one layer's source entry, captured at compile time. Cheap to re-take; any
/// difference forces a full re-hash before the source may be used.
///
/// Where it holds: a same-size replacement that restores the modified time is detected on
/// filesystems with real inode numbers and a change time the caller cannot set — APFS, ext4 and
/// other native Unix filesystems (`ctime`), and NTFS (`ChangeTime`, non-zero). On filesystems that
/// synthesize inode numbers or `ctime` (exFAT and FAT, some SMB mounts) such a replacement is NOT
/// detected by the stamp. On Windows a zero change time marks such a volume and the stamp reports
/// itself weak ([`Self::is_weak`]), so callers hash instead of trusting it; on Unix there is no
/// equivalent signal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SourceStampV1 {
    /// The store's clock reading at the instant this stamp was sampled, on the same timeline as
    /// `modified_nanos`. Not part of the file's identity — it dates the OBSERVATION, and is what
    /// [`Self::is_racy`] measures the file's mtime against. `None` on a v1 stamp read back from
    /// disk, which is therefore never trustworthy.
    #[serde(default)]
    pub observed_nanos: Option<i64>,
    pub size_bytes: u64,
    pub modified_nanos: Option<i64>,
    #[cfg(unix)]
    pub device: u64,
    #[cfg(unix)]
    pub inode: u64,
    #[cfg(unix)]
    pub changed_nanos: i64,
    #[cfg(windows)]
    pub creation_time: u64,
    #[cfg(windows)]
    pub last_write_time: u64,
    /// NTFS change time (`FILE_BASIC_INFO::ChangeTime`). Unlike the last-write time, no ordinary
    /// timestamp API lets a caller restore it, so a same-length rewrite that puts the old
    /// last-write time back still moves it. Absent (zero) on a stamp written before this field
    /// existed, which therefore never matches a live stamp.
    #[cfg(windows)]
    #[serde(default)]
    pub change_time: i64,
    #[cfg(windows)]
    #[serde(default)]
    pub volume_serial_number: u64,
    #[cfg(windows)]
    #[serde(default)]
    pub file_index: u64,
}

/// An attribute-only handle on `path` (links followed). Backup semantics so a directory (a
/// linked component directory in a produced tree) opens too. Every field of a Windows stamp is
/// read from this one handle, so a swap of the path between reads cannot mix two files.
#[cfg(windows)]
fn open_for_identity(path: &Path) -> std::io::Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt as _;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_BACKUP_SEMANTICS, FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE,
    };
    fs::OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
}

/// The NTFS change time of the open `file`. The one place this crate allows `unsafe`: std does
/// not expose it on the pinned toolchain (`MetadataExt::change_time` is unstable).
#[cfg(windows)]
#[allow(unsafe_code)]
fn windows_change_time(file: &fs::File) -> std::io::Result<i64> {
    use std::os::windows::io::AsRawHandle as _;
    use windows_sys::Win32::Storage::FileSystem::{
        FileBasicInfo, GetFileInformationByHandleEx, FILE_BASIC_INFO,
    };
    let mut basic = FILE_BASIC_INFO {
        CreationTime: 0,
        LastAccessTime: 0,
        LastWriteTime: 0,
        ChangeTime: 0,
        FileAttributes: 0,
    };
    let size =
        u32::try_from(std::mem::size_of::<FILE_BASIC_INFO>()).expect("FILE_BASIC_INFO fits in u32");
    // SAFETY: `file` is borrowed for the whole call, so its handle is open and valid; `basic` is a
    // live, properly aligned `FILE_BASIC_INFO` and `size` is exactly its size, which is what the
    // `FileBasicInfo` class writes; the BOOL result is checked before `basic` is read.
    let succeeded = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileBasicInfo,
            std::ptr::from_mut(&mut basic).cast(),
            size,
        )
    };
    if succeeded == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(basic.ChangeTime)
}

/// Stable per-volume file identity (`(device, inode)` on Unix; `(volume_serial_number, file_index)`
/// on Windows). Absent when the filesystem reports no stable identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SourceFileIdentity {
    pub volume: u64,
    pub file_id: u64,
}

impl SourceStampV1 {
    pub(crate) fn of(path: &Path, clock: StoreClockV1) -> std::io::Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt as _;
        #[cfg(windows)]
        use std::os::windows::fs::MetadataExt as _;
        // Read the clock BEFORE the metadata: an observation must never be later than the state it
        // claims to describe, or a write racing this call could look older than it is.
        let observed_nanos = clock.now_nanos();
        #[cfg(not(windows))]
        let metadata = fs::metadata(path)?;
        #[cfg(windows)]
        let (metadata, change_time, volume_serial_number, file_index) = {
            let file = open_for_identity(path)?;
            let information = winapi_util::file::information(&file)?;
            (
                file.metadata()?,
                windows_change_time(&file)?,
                information.volume_serial_number(),
                information.file_index(),
            )
        };
        Ok(Self {
            observed_nanos,
            size_bytes: metadata.len(),
            modified_nanos: metadata.modified().ok().and_then(|modified| {
                modified
                    .duration_since(std::time::UNIX_EPOCH)
                    .ok()
                    .and_then(|duration| i64::try_from(duration.as_nanos()).ok())
            }),
            #[cfg(unix)]
            device: metadata.dev(),
            #[cfg(unix)]
            inode: metadata.ino(),
            #[cfg(unix)]
            changed_nanos: metadata
                .ctime()
                .saturating_mul(1_000_000_000)
                .saturating_add(metadata.ctime_nsec()),
            #[cfg(windows)]
            creation_time: metadata.creation_time(),
            #[cfg(windows)]
            last_write_time: metadata.last_write_time(),
            #[cfg(windows)]
            change_time,
            #[cfg(windows)]
            volume_serial_number,
            #[cfg(windows)]
            file_index,
        })
    }

    /// Whether `other` describes the same filesystem entry as this stamp — every field except
    /// `observed_nanos`, which dates the observation rather than the file.
    pub(crate) fn identifies_same_entry(&self, other: &Self) -> bool {
        let mut compared = self.clone();
        compared.observed_nanos = other.observed_nanos;
        compared == *other
    }

    /// Whether `other` is the same file with the same size and modified time, whatever its change
    /// time. Adding or removing a hard link moves the change time without touching a byte, but so
    /// does a same-size rewrite that restores the modified time: this only says that reading the
    /// file again is worthwhile, never that its bytes are the ones already read.
    fn may_hold_same_bytes(&self, other: &Self) -> bool {
        let mut compared = self.clone();
        #[cfg(unix)]
        {
            compared.changed_nanos = other.changed_nanos;
        }
        #[cfg(windows)]
        {
            compared.change_time = other.change_time;
        }
        compared.identifies_same_entry(other)
    }

    /// Whether this stamp cannot detect a same-size rewrite that restores the modified time, so it
    /// must never stand in for a hash: on Windows, a zero change time (FAT/exFAT and some network
    /// volumes report none). Unix offers no such signal (see the type's documentation).
    #[allow(dead_code)]
    pub(crate) fn is_weak(&self) -> bool {
        #[cfg(windows)]
        {
            self.change_time == 0
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    /// Whether the file's modified time is later than this observation (a clock-skewed or
    /// future-dated file), which keeps the stamp racy forever.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn is_future_dated(&self) -> bool {
        matches!((self.observed_nanos, self.modified_nanos), (Some(observed), Some(modified)) if modified > observed)
    }

    /// Stable file identity on the host volume, or `None` when the filesystem reports none
    /// (zero device/inode on Unix; zero volume serial or file index on Windows).
    pub(crate) fn file_identity(&self) -> Option<SourceFileIdentity> {
        #[cfg(unix)]
        let (volume, file_id) = (self.device, self.inode);
        #[cfg(windows)]
        let (volume, file_id) = (self.volume_serial_number, self.file_index);
        #[cfg(not(any(unix, windows)))]
        let (volume, file_id) = (0, 0);
        (volume != 0 && file_id != 0).then_some(SourceFileIdentity { volume, file_id })
    }

    /// Whether `other` describes the same file with the same size and modification time, ignoring
    /// `observed_nanos` and change time (`ctime` on Unix, NTFS `ChangeTime` on Windows).
    ///
    /// Used ONLY by [`crate::verified_source_cache::VerifiedSourceCache`] (D6/D7); other
    /// `SourceStampV1` users keep [`Self::identifies_same_entry`].
    pub(crate) fn matches_without_change_time(&self, other: &Self) -> bool {
        self.may_hold_same_bytes(other)
    }

    /// Copy of this stamp with `observed_nanos` and change time cleared, for tree-level stamp
    /// hashing inside [`crate::verified_source_cache::VerifiedSourceCache`] (D7).
    pub(crate) fn without_observation_or_change_time(&self) -> Self {
        let mut normalized = self.clone();
        normalized.observed_nanos = None;
        #[cfg(unix)]
        {
            normalized.changed_nanos = 0;
        }
        #[cfg(windows)]
        {
            normalized.change_time = 0;
        }
        normalized
    }

    /// Whether this stamp falls inside one timestamp tick of the file's modification time (a racy
    /// write window), while permitting future-dated modification times beyond one tick (E8).
    ///
    /// Used ONLY by [`crate::verified_source_cache::VerifiedSourceCache`]; other `SourceStampV1`
    /// users keep [`Self::is_racy`].
    pub(crate) fn is_racy_for_verified_cache(&self) -> bool {
        match (self.observed_nanos, self.modified_nanos) {
            (Some(observed), Some(modified)) => {
                observed.abs_diff(modified)
                    < u64::try_from(SOURCE_STAMP_GRANULARITY_NANOS).expect("positive granularity")
            }
            _ => true,
        }
    }

    /// Git's racy-index rule. A stamp may stand in for a hash only when the file it names was last
    /// modified at least one timestamp tick BEFORE the stamp was taken.
    ///
    /// Without this, a same-size in-place rewrite landing within the tick after a stamp was
    /// captured leaves every field of the stamp unchanged on a platform whose change key is no
    /// finer than the clock (Windows: `size_bytes`, `creation_time`, `last_write_time` and
    /// `modified_nanos` are all identical across such a rewrite). The next resolve would match the
    /// stamp, skip the hash, and hand a loader bytes nothing verified. A younger stamp is simply
    /// not evidence, so it is re-hashed and re-observed instead; the fresh observation is dated
    /// later, so one tick later the same file takes the fast path again.
    ///
    /// An undated stamp (v1 bindings) and an undated mtime are both untrusted for the same reason:
    /// there is nothing to measure.
    pub(crate) fn is_racy(&self) -> bool {
        match (self.observed_nanos, self.modified_nanos) {
            (Some(observed), Some(modified)) => {
                observed.saturating_sub(modified) < SOURCE_STAMP_GRANULARITY_NANOS
            }
            _ => true,
        }
    }
}

/// The persisted per-plan binding: one stamp per layer id.
///
/// `schema_version` is [`SOURCE_BINDINGS_SCHEMA_VERSION`], not the shared wire version: it moves
/// when the stamp shape moves. A document at any other version is read, treated as untrusted for
/// every layer (one re-hash each), and rewritten at the current version — a bindings file is a
/// cache, so the only cost of not understanding one is the hash it would have saved.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SourceBindingsV1 {
    pub schema_version: u32,
    pub plan_id: String,
    pub stamps: BTreeMap<String, SourceStampV1>,
}

/// Deterministic fault-injection boundary for the verification-to-publication seam.
///
/// This is not an execution hook. It exists so the plan-store regression fixture can replace a
/// same-size source inside the verification window: after the stamp that could be persisted has
/// been sampled, and before the bytes that stamp will stand for are hashed.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointPlanVerificationEventV1 {
    LayerStampCaptured,
}

/// A freshly compiled and persisted checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledCheckpointV1 {
    pub checkpoint_id: String,
    pub record: CheckpointCatalogRecordV1,
    pub plan: ImportPlanV1,
    /// Every OTHER persisted checkpoint whose plan carries this plan's semantic digest — the same
    /// bytes already known to the store under a different ownership or location (E1/AC2). Reported,
    /// never acted on: neither copy is deleted, neither compile is refused, because a user may
    /// legitimately keep a linked library copy and a managed one.
    pub duplicate_checkpoint_ids: Vec<String>,
}

/// One plan layer resolved to the verified bytes on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedLayerV1 {
    pub layer: ImportLayerV1,
    /// The absolute path a loader opens: `<approved root>/<relativePath>`.
    pub path: PathBuf,
    /// Whether this resolve re-hashed the file (stamp differed) rather than trusting the stamp.
    pub rehashed: bool,
}

/// A persisted checkpoint resolved and verified for loading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedCheckpointV1 {
    pub checkpoint_id: String,
    pub record: CheckpointCatalogRecordV1,
    pub plan: ImportPlanV1,
    pub layers: Vec<ResolvedLayerV1>,
}

impl ResolvedCheckpointV1 {
    pub fn family(&self) -> &str {
        &self.plan.family
    }

    /// The resolved layers carrying `role`, in layer-id order.
    pub fn layers_with_role<'a>(
        &'a self,
        role: &'a str,
    ) -> impl Iterator<Item = &'a ResolvedLayerV1> {
        self.layers
            .iter()
            .filter(move |layer| layer.layer.role == role)
    }
}

/// Every way a plan compile or resolve refuses. `code()` is the stable machine id; `Display`
/// carries it plus the actionable detail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckpointPlanError {
    /// The root id is not in the approved set.
    UnknownRoot {
        root_id: String,
    },
    /// The root is approved but its directory is not there (unmounted drive, moved library).
    RootUnavailable {
        root_id: String,
        path: PathBuf,
    },
    /// The path cannot be approved as a root.
    RootNotApprovable {
        path: PathBuf,
        reason: String,
    },
    /// The relative path is not a confined, portable relative path.
    InvalidRelativePath {
        relative_path: String,
        reason: String,
    },
    /// The user-chosen library label cannot be persisted.
    InvalidRootLabel {
        label: String,
        reason: String,
    },
    /// A relink would bind this root id to a directory another approved root already owns.
    RootAlreadyApproved {
        root_id: String,
        existing_root_id: String,
        path: PathBuf,
    },
    /// Full-content inspection did not produce a runnable inventory (unknown family, malformed
    /// container, missing sidecar, …); the diagnostics are the inspector's typed findings.
    UnrunnableSource {
        checkpoint_id: String,
        diagnostics: Vec<CheckpointDiagnosticV1>,
    },
    /// No persisted record for this checkpoint id.
    UnknownCheckpoint {
        checkpoint_id: String,
    },
    /// The record exists but its plan document is missing.
    MissingPlan {
        checkpoint_id: String,
        plan_id: String,
    },
    /// The persisted plan no longer matches its catalog record (edited or swapped on disk).
    PlanTampered {
        checkpoint_id: String,
        reason: String,
    },
    /// A layer's source file is not where the plan says.
    SourceMissing {
        checkpoint_id: String,
        relative_path: String,
        path: PathBuf,
    },
    /// A layer's bytes are not the bytes the plan was compiled from (modified, replaced, or the
    /// root was retargeted at a different library).
    SourceDrifted {
        checkpoint_id: String,
        relative_path: String,
        expected_sha256: String,
        actual_sha256: String,
    },
    /// The plan uses a locator kind this store does not resolve.
    UnsupportedLocator {
        checkpoint_id: String,
        layer_id: String,
        kind: &'static str,
    },
    /// A persisted or caller-supplied `install_id` is not the shape [`validate_install_id`]
    /// accepts, so it may not be used as a directory name. Same choke-point reasoning as
    /// [`Self::InvalidPlanId`]: install ids are read back from a user-writable `inventory.json`
    /// and then address a path.
    InvalidInstallId {
        install_id: String,
        reason: &'static str,
    },
    /// The managed install directory this plan was compiled into is gone (deleted out from under
    /// the store, or the data dir was moved).
    InstallUnavailable {
        install_id: String,
        path: PathBuf,
    },
    /// A managed install id is already taken by a different persisted checkpoint. Finalizing over
    /// it would replace one install's bytes with another's while the first's plan still pointed at
    /// them, so the ingest refuses instead.
    InstallIdTaken {
        install_id: String,
        checkpoint_id: String,
        path: PathBuf,
    },
    /// A layer whose locator kind disagrees with the ownership the operation is compiling. A
    /// managed compile that produced a linked layer (or the reverse) would persist a plan the
    /// resolve path reads against the wrong root.
    LocatorOwnershipMismatch {
        checkpoint_id: String,
        layer_id: String,
        expected: &'static str,
    },
    /// A layer's path is confined-relative but its resolved target lands outside the approved root
    /// (a symlink inside the library pointing elsewhere). The inspector refuses the same shape
    /// (`CheckpointDiagnosticCodeV1::PathEscapesRoot`); the store refuses it again at resolve time
    /// because the link can be planted after the plan was compiled.
    PathEscapesRoot {
        checkpoint_id: String,
        relative_path: String,
        root_path: PathBuf,
        resolved_path: PathBuf,
    },
    /// A persisted `plan_id` is not the shape the inspector emits, so it may not be used as a
    /// filename component. Read back from `inventory.json`, it would otherwise let a crafted
    /// record read or delete a document outside the store.
    InvalidPlanId {
        plan_id: String,
        reason: &'static str,
    },
    /// The approved-root catalog binds this root id to a different directory than the one being
    /// approved: two directories collided on the truncated root id.
    RootIdCollision {
        root_id: String,
        existing_path: PathBuf,
        path: PathBuf,
    },
    /// A contract-level validation failure on a persisted document.
    Contract(CheckpointImportContractError),
    /// A persisted document is unreadable or malformed.
    Corrupt {
        what: String,
        message: String,
    },
    Io {
        path: PathBuf,
        message: String,
    },
}

impl CheckpointPlanError {
    /// Stable kebab-case refusal code for telemetry and callers that branch on the class.
    pub fn code(&self) -> &'static str {
        match self {
            Self::UnknownRoot { .. } => "unknown-root",
            Self::RootUnavailable { .. } => "root-unavailable",
            Self::RootNotApprovable { .. } => "root-not-approvable",
            Self::InvalidRelativePath { .. } => "invalid-relative-path",
            Self::InvalidRootLabel { .. } => "invalid-root-label",
            Self::RootAlreadyApproved { .. } => "root-already-approved",
            Self::UnrunnableSource { .. } => "unrunnable-source",
            Self::UnknownCheckpoint { .. } => "unknown-checkpoint",
            Self::MissingPlan { .. } => "missing-plan",
            Self::PlanTampered { .. } => "plan-tampered",
            Self::SourceMissing { .. } => "source-missing",
            Self::SourceDrifted { .. } => "source-drifted",
            Self::UnsupportedLocator { .. } => "unsupported-locator",
            Self::InvalidInstallId { .. } => "invalid-install-id",
            Self::InstallUnavailable { .. } => "install-unavailable",
            Self::InstallIdTaken { .. } => "install-id-taken",
            Self::LocatorOwnershipMismatch { .. } => "locator-ownership-mismatch",
            Self::PathEscapesRoot { .. } => "path-escapes-root",
            Self::InvalidPlanId { .. } => "invalid-plan-id",
            Self::RootIdCollision { .. } => "root-id-collision",
            Self::Contract(_) => "contract",
            Self::Corrupt { .. } => "corrupt",
            Self::Io { .. } => "io",
        }
    }

    /// The one-click lifecycle action that clears this refusal, or `None` when there is none.
    ///
    /// This is a CROSS-LANGUAGE contract: the web client keys the same decision off the same
    /// `code()` strings (`apps/web/src/checkpointLibrary.js`, `REFUSAL_ACTION`), and a code that
    /// one side treats as repairable while the other does not is a refusal the user is either
    /// offered a button for that cannot help, or left with no way out of.
    /// `packages/schemas/checkpoint-refusal-actions.json` is the single fixture both sides are
    /// tested against.
    ///
    /// Deliberately exhaustive — no `_` arm — so a new variant cannot default into "no action".
    pub fn lifecycle_action(&self) -> Option<CheckpointLifecycleActionV1> {
        match self {
            // The library itself is not where the binding says it is.
            Self::UnknownRoot { .. } | Self::RootUnavailable { .. } => {
                Some(CheckpointLifecycleActionV1::Relink)
            }
            // The root is reachable but this checkpoint's plan no longer describes its bytes.
            Self::SourceMissing { .. }
            | Self::SourceDrifted { .. }
            | Self::PathEscapesRoot { .. }
            | Self::PlanTampered { .. }
            | Self::MissingPlan { .. }
            | Self::InvalidRelativePath { .. }
            | Self::UnsupportedLocator { .. } => Some(CheckpointLifecycleActionV1::Rescan),
            // Everything else is the store's own problem, a caller error, or an ingest-time
            // refusal: papering any of them over as "rescan" would hide it behind a button that
            // cannot fix it.
            Self::RootNotApprovable { .. }
            | Self::InvalidRootLabel { .. }
            | Self::RootAlreadyApproved { .. }
            | Self::UnrunnableSource { .. }
            | Self::UnknownCheckpoint { .. }
            | Self::InvalidInstallId { .. }
            | Self::InstallUnavailable { .. }
            | Self::InstallIdTaken { .. }
            | Self::LocatorOwnershipMismatch { .. }
            | Self::InvalidPlanId { .. }
            | Self::RootIdCollision { .. }
            | Self::Contract(_)
            | Self::Corrupt { .. }
            | Self::Io { .. } => None,
        }
    }
}

/// The corrective actions a checkpoint-library refusal can carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CheckpointLifecycleActionV1 {
    Relink,
    Rescan,
}

impl CheckpointLifecycleActionV1 {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Relink => "relink",
            Self::Rescan => "rescan",
        }
    }
}

impl fmt::Display for CheckpointPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[checkpoint-plan:{}] ", self.code())?;
        match self {
            Self::UnknownRoot { root_id } => write!(f, "root {root_id:?} is not an approved root"),
            Self::RootUnavailable { root_id, path } => write!(
                f,
                "approved root {root_id:?} at {} is not available (unmounted or moved)",
                path.display()
            ),
            Self::RootNotApprovable { path, reason } => {
                write!(f, "{} cannot be approved as a root: {reason}", path.display())
            }
            Self::InvalidRelativePath {
                relative_path,
                reason,
            } => write!(f, "relative path {relative_path:?} is invalid: {reason}"),
            Self::InvalidRootLabel { label, reason } => {
                write!(f, "library label {label:?} is invalid: {reason}")
            }
            Self::RootAlreadyApproved {
                root_id,
                existing_root_id,
                path,
            } => write!(
                f,
                "root {root_id:?} cannot be relinked to {}: approved root {existing_root_id:?} already owns that directory",
                path.display()
            ),
            Self::UnrunnableSource {
                checkpoint_id,
                diagnostics,
            } => {
                write!(
                    f,
                    "checkpoint {checkpoint_id:?} is not runnable: {} diagnostic(s)",
                    diagnostics.len()
                )?;
                for diagnostic in diagnostics {
                    write!(
                        f,
                        "; {:?} {}{}",
                        diagnostic.code,
                        diagnostic
                            .relative_path
                            .as_deref()
                            .map(|path| format!("{path}: "))
                            .unwrap_or_default(),
                        diagnostic.message
                    )?;
                }
                Ok(())
            }
            Self::UnknownCheckpoint { checkpoint_id } => {
                write!(f, "no persisted plan for checkpoint {checkpoint_id:?}")
            }
            Self::MissingPlan {
                checkpoint_id,
                plan_id,
            } => write!(
                f,
                "checkpoint {checkpoint_id:?} references plan {plan_id:?} which is not persisted"
            ),
            Self::PlanTampered {
                checkpoint_id,
                reason,
            } => write!(
                f,
                "persisted plan for checkpoint {checkpoint_id:?} does not match its record: {reason}"
            ),
            Self::SourceMissing {
                checkpoint_id,
                relative_path,
                path,
            } => write!(
                f,
                "checkpoint {checkpoint_id:?} layer {relative_path:?} is missing at {}",
                path.display()
            ),
            Self::SourceDrifted {
                checkpoint_id,
                relative_path,
                expected_sha256,
                actual_sha256,
            } => write!(
                f,
                "checkpoint {checkpoint_id:?} layer {relative_path:?} changed since its plan was compiled (expected sha256 {expected_sha256}, found {actual_sha256}); rescan required"
            ),
            Self::UnsupportedLocator {
                checkpoint_id,
                layer_id,
                kind,
            } => write!(
                f,
                "checkpoint {checkpoint_id:?} layer {layer_id:?} uses a {kind} locator this store does not resolve"
            ),
            Self::InvalidInstallId { install_id, reason } => write!(
                f,
                "managed install id {install_id:?} is not a usable directory name: {reason}"
            ),
            Self::InstallUnavailable { install_id, path } => write!(
                f,
                "managed install {install_id:?} is not present at {}; its SceneWorks-owned copy was removed outside the app",
                path.display()
            ),
            Self::InstallIdTaken {
                install_id,
                checkpoint_id,
                path,
            } => write!(
                f,
                "managed install id {install_id:?} is already in use: {} exists (checkpoint {checkpoint_id:?}). Remove that install, or import under a different id.",
                path.display()
            ),
            Self::LocatorOwnershipMismatch {
                checkpoint_id,
                layer_id,
                expected,
            } => write!(
                f,
                "checkpoint {checkpoint_id:?} layer {layer_id:?} compiled to a locator that is not {expected}"
            ),
            Self::PathEscapesRoot {
                checkpoint_id,
                relative_path,
                root_path,
                resolved_path,
            } => write!(
                f,
                "checkpoint {checkpoint_id:?} layer {relative_path:?} resolves to {}, which is outside its approved root {}",
                resolved_path.display(),
                root_path.display()
            ),
            Self::InvalidPlanId { plan_id, reason } => write!(
                f,
                "plan id {plan_id:?} is not a usable document name: {reason}"
            ),
            Self::RootIdCollision {
                root_id,
                existing_path,
                path,
            } => write!(
                f,
                "root id {root_id:?} is already bound to {}, not {}",
                existing_path.display(),
                path.display()
            ),
            Self::Contract(error) => write!(f, "{error}"),
            Self::Corrupt { what, message } => write!(f, "{what} is corrupt: {message}"),
            Self::Io { path, message } => write!(f, "{}: {message}", path.display()),
        }
    }
}

impl std::error::Error for CheckpointPlanError {}

impl From<CheckpointImportContractError> for CheckpointPlanError {
    fn from(error: CheckpointImportContractError) -> Self {
        Self::Contract(error)
    }
}

fn io_error(path: &Path, error: std::io::Error) -> CheckpointPlanError {
    CheckpointPlanError::Io {
        path: path.to_path_buf(),
        message: error.to_string(),
    }
}

/// Checkpoint identity for a linked source: root id + relative path, nothing physical.
pub fn linked_checkpoint_id(root_id: &str, relative_path: &str) -> String {
    format!("linked/{root_id}/{relative_path}")
}

/// Split a linked checkpoint id back into `(root_id, relative_path)`.
///
/// The id is the persisted identity, so every lifecycle action that has only an id — rescan,
/// status, per-root removal — recovers the root binding from it rather than from a stored absolute
/// path (E6). `None` for a managed id or any other shape. A root id never contains `/`
/// ([`derive_root_id`] emits `root-<hex>`), so the first separator is unambiguous.
pub fn parse_linked_checkpoint_id(checkpoint_id: &str) -> Option<(&str, &str)> {
    let rest = checkpoint_id.strip_prefix("linked/")?;
    let (root_id, relative_path) = rest.split_once('/')?;
    if root_id.is_empty() || relative_path.is_empty() {
        return None;
    }
    Some((root_id, relative_path))
}

/// Whether a persisted linked checkpoint can be selected right now, and if not, which lifecycle
/// action the user has to take (AC1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkedCheckpointStateV1 {
    /// Record, plan, approved root and every source byte verified: selectable.
    Ready,
    /// The approved root's directory is not there (unmounted volume, moved library). The plans
    /// stay valid; `relink_root` re-points the id at the library's new location.
    NeedsRelink,
    /// The root is present but this checkpoint's source is gone, changed, or its plan no longer
    /// matches its record. `rescan_checkpoint` recompiles it from the current bytes.
    NeedsRescan,
}

/// One persisted linked checkpoint and what the store currently thinks of it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LinkedCheckpointStatusV1 {
    pub checkpoint_id: String,
    pub root_id: String,
    pub relative_path: String,
    pub state: LinkedCheckpointStateV1,
    /// The typed refusal behind a non-`Ready` state, `[checkpoint-plan:<code>] …`.
    pub detail: Option<String>,
}

impl LinkedCheckpointStatusV1 {
    pub fn is_selectable(&self) -> bool {
        self.state == LinkedCheckpointStateV1::Ready
    }
}

/// One header-only candidate a library scan found, plus its compile state.
///
/// `selectable` is false for every candidate that has no `Ready` persisted plan: header evidence
/// is a hint, and only the full-content compile can promote it (E7).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LinkedCandidateV1 {
    pub checkpoint_id: String,
    pub candidate: CheckpointCandidateV1,
    pub status: Option<LinkedCheckpointStatusV1>,
    pub selectable: bool,
}

/// The result of rescanning one approved root.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LinkedRootScanV1 {
    pub root: ApprovedRootV1,
    /// False when the root directory is not there; every one of its checkpoints is Needs Relink.
    pub available: bool,
    pub candidates: Vec<LinkedCandidateV1>,
    /// Persisted checkpoints under this root the scan did not see as candidates: deleted, renamed,
    /// or now unreadable. They surface here rather than vanishing from the catalog.
    pub unmatched: Vec<LinkedCheckpointStatusV1>,
    pub diagnostics: Vec<CheckpointDiagnosticV1>,
}

/// What removing an approved root dropped. Only store-owned documents — never a library file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootRemovalV1 {
    pub root: ApprovedRootV1,
    pub removed_checkpoints: Vec<String>,
}

/// Checkpoint identity for a managed source: the install id, nothing physical. A managed install
/// holds exactly one checkpoint, so unlike [`linked_checkpoint_id`] the relative path is not part
/// of the identity — the install id already names it.
pub fn managed_checkpoint_id(install_id: &str) -> String {
    format!("managed/{install_id}")
}

/// The install id inside a `managed/<installId>` checkpoint id, if it is one.
pub fn managed_install_id(checkpoint_id: &str) -> Option<&str> {
    checkpoint_id
        .strip_prefix("managed/")
        .filter(|install_id| validate_install_id(install_id).is_ok())
}

/// The shape every managed install id must have before it can address a directory.
///
/// An install id is chosen by whoever opens the ingest — for a model import, the sanitized model id
/// that already names the install directory — and is read back out of a user-writable
/// `inventory.json` before being joined onto the install root. So this is the choke point: every
/// read, write, and delete of an install directory goes through
/// [`CheckpointPlanStore::install_dir`], which validates first.
pub fn validate_install_id(install_id: &str) -> Result<(), CheckpointPlanError> {
    let invalid = |reason: &'static str| CheckpointPlanError::InvalidInstallId {
        install_id: install_id.to_owned(),
        reason,
    };
    if install_id.is_empty() || install_id.len() > 128 {
        return Err(invalid("must be 1..=128 characters"));
    }
    // The accepted set is exactly what `model_artifacts::safe_download_dir` emits, so a model id
    // that already names an install directory today keeps naming it.
    if !install_id
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    {
        return Err(invalid("must be ASCII alphanumeric, '_', '-', or '.'"));
    }
    // `.` is allowed inside a name (`model.v2`) but never as the leading character and never
    // doubled: that is what keeps `.`, `..`, and hidden directories unreachable.
    if install_id.starts_with('.') || install_id.starts_with('-') {
        return Err(invalid("must not start with '.' or '-'"));
    }
    if install_id.contains("..") {
        return Err(invalid("must not contain '..'"));
    }
    // A trailing '.' is silently STRIPPED by Windows when it opens the path, so `model.` and
    // `model` name the same directory there while being two distinct install ids here — two
    // installs that believe they own separate bytes and do not.
    if install_id.ends_with('.') {
        return Err(invalid("must not end with '.'"));
    }
    // Windows resolves a reserved DEVICE name anywhere a filename is accepted, extension and case
    // ignored: `con.safetensors` opens the console, not a file. Creating the install directory then
    // fails, or worse succeeds against a device. The id is refused on every platform so a library
    // compiled on macOS is not one Windows cannot open.
    let stem = install_id
        .split_once('.')
        .map_or(install_id, |(stem, _)| stem);
    if is_windows_reserved_device_name(stem) {
        return Err(invalid("must not be a Windows reserved device name"));
    }
    Ok(())
}

/// The MS-DOS device names Windows still resolves ahead of any file of the same stem.
fn is_windows_reserved_device_name(stem: &str) -> bool {
    const RESERVED: [&str; 4] = ["CON", "PRN", "AUX", "NUL"];
    if RESERVED
        .iter()
        .any(|reserved| stem.eq_ignore_ascii_case(reserved))
    {
        return true;
    }
    // `install_id` is ASCII by the time this runs, so byte slicing is char-boundary safe.
    let numbered = |prefix: &str| {
        stem.len() == prefix.len() + 1
            && stem[..prefix.len()].eq_ignore_ascii_case(prefix)
            && stem.as_bytes()[prefix.len()].is_ascii_digit()
            && stem.as_bytes()[prefix.len()] != b'0'
    };
    numbered("COM") || numbered("LPT")
}

/// Deterministic opaque id for an approved root. Derived from the canonical path's digest so
/// re-approving the same directory is idempotent; the path itself never appears in the id, and a
/// later relink keeps the id while rebinding the path.
pub fn derive_root_id(canonical_path: &Path) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"sceneworks.checkpoint.approved-root.v1\0");
    // The path's OWN bytes, not a lossy string. `to_string_lossy` maps every invalid UTF-8 sequence
    // to U+FFFD, so a library directory whose name is not valid UTF-8 hashed IDENTICALLY to a
    // different directory literally named with the replacement character — two roots, one id, and
    // whichever was approved second collided with the first.
    hasher.update(canonical_path.as_os_str().as_encoded_bytes());
    let digest = hasher.finalize();
    format!("root-{:x}", digest)[..21].to_owned()
}

/// The one place the shape of a linked `relativePath` is defined.
///
/// Exposed so a caller can fail fast on a malformed path (an API request, a UI form) using the
/// SAME rules `compile_linked` will apply, rather than a second, drifting copy of them. It is a
/// lexical check only: whether the path's canonical target actually stays inside the root is
/// decided later by [`confined_root_join`], on the path that is opened.
pub fn validate_linked_relative_path(relative_path: &str) -> Result<(), CheckpointPlanError> {
    validate_portable_relative_path(relative_path).map(|_| ())
}

/// THE lexical definition of a portable, confined relative path in the checkpoint seam.
///
/// There used to be five near-copies of these rules — this one, the ingest's staging validator, the
/// derivative output validator, the inspector's `safe_relative_path`, and the contract validator in
/// [`crate::checkpoint_import`] — which is four opportunities for one of them to drift looser than
/// the document contract and admit a path the contract will later reject (or worse, admit one the
/// contract never saw). Every one of those call sites now delegates here, and the rules below are
/// exactly the contract validator's: no `\`, no `:`, no ASCII control byte, no empty/`.`/`..`
/// component, nothing absolute.
///
/// The reason is a `&'static str` rather than a typed error so each caller can wrap it in its OWN
/// refusal type without this function knowing about any of them.
pub use crate::safe_path::portable_relative_path_parts;

fn validate_portable_relative_path(relative_path: &str) -> Result<PathBuf, CheckpointPlanError> {
    portable_relative_path_parts(relative_path).map_err(|reason| {
        CheckpointPlanError::InvalidRelativePath {
            relative_path: relative_path.to_owned(),
            reason: reason.to_owned(),
        }
    })
}

/// The `plan_id` shape the inspector emits (`checkpoint_inspector.rs`, `checkpoint-plan-{sha256:x}`).
/// Every persisted plan id becomes a filename component, and it is read back from a user-writable
/// `inventory.json`, so it is validated before it can address a path.
fn validate_plan_id(plan_id: &str) -> Result<(), CheckpointPlanError> {
    let invalid = |reason: &'static str| CheckpointPlanError::InvalidPlanId {
        plan_id: plan_id.to_owned(),
        reason,
    };
    let Some(digest) = plan_id.strip_prefix(PLAN_ID_PREFIX) else {
        return Err(invalid("must start with 'checkpoint-plan-'"));
    };
    if digest.is_empty() || digest.len() > 64 {
        return Err(invalid("digest must be 1..=64 characters"));
    }
    if !digest
        .bytes()
        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(invalid("digest must be lowercase hex"));
    }
    Ok(())
}

/// Join a validated relative path under an approved root and confine the result to that root.
///
/// `validate_portable_relative_path` only rejects lexical escapes (`..`, absolute, `\`); a symlink
/// *inside* the library pointing outside it is still a lexically clean relative path. So the joined
/// path is canonicalized and required to stay under the canonical root — the same confinement the
/// inspector applies at discovery time (`checkpoint_inspector.rs`), re-applied at resolve time
/// because a link can be planted after the plan was compiled.
///
/// A path that does not exist is returned as the plain join: existence is the caller's refusal to
/// type (`SourceMissing`), not this function's.
fn confined_root_join(
    checkpoint_id: &str,
    root_path: &Path,
    relative_path: &str,
) -> Result<PathBuf, CheckpointPlanError> {
    let joined = root_path.join(validate_portable_relative_path(relative_path)?);
    let canonical_target = match fs::canonicalize(&joined) {
        Ok(canonical) => canonical,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(joined),
        Err(error) => return Err(io_error(&joined, error)),
    };
    let canonical_root = fs::canonicalize(root_path).map_err(|error| io_error(root_path, error))?;
    if !canonical_target.starts_with(&canonical_root) {
        return Err(CheckpointPlanError::PathEscapesRoot {
            checkpoint_id: checkpoint_id.to_owned(),
            relative_path: relative_path.to_owned(),
            root_path: canonical_root,
            resolved_path: canonical_target,
        });
    }
    Ok(canonical_target)
}

/// The locator kind as the store names it in refusals: the discriminator, never the payload.
fn locator_kind(locator: &SourceLocatorV1) -> &'static str {
    match locator {
        SourceLocatorV1::Linked { .. } => "linked",
        SourceLocatorV1::Managed { .. } => "managed",
    }
}

fn layer_fingerprint(layer: &ImportLayerV1) -> &str {
    match &layer.source {
        SourceLocatorV1::Linked { fingerprint, .. } => fingerprint,
        SourceLocatorV1::Managed { sha256, .. } => sha256,
    }
}

fn layer_relative_path(layer: &ImportLayerV1) -> &str {
    match &layer.source {
        SourceLocatorV1::Linked { relative_path, .. }
        | SourceLocatorV1::Managed { relative_path, .. } => relative_path,
    }
}

/// Hash one source while pinning the stamp that can later skip a hash to those bytes.
///
/// `stamp` must have been sampled from `path` *before* this call, and the bytes are hashed after
/// it. That ordering is what binds the two: any replacement landing before the hash completes is
/// read by the hash itself and refused on the digest, so the surviving stamp always describes a
/// file whose contents were verified no earlier than the stamp.
///
/// The stamp is deliberately not re-sampled and compared afterwards. A second stamp only detects a
/// replacement on filesystems whose change key has finer resolution than the replacement is fast:
/// on Unix `changed_nanos` carries `ctime`'s nanoseconds and discriminates, while every Windows
/// field (`size_bytes`, `creation_time`, `last_write_time`, `modified_nanos`) is unchanged by a
/// same-size in-place rewrite inside one ~15.6 ms system clock tick. Hashing after the stamp needs
/// no such discrimination and therefore holds identically on every platform.
///
/// That ordering closes the BINDING window only. The stamp is also a cache key a later resolve may
/// skip a hash on, and a replacement landing inside the tick AFTER this call still leaves it
/// matching. Nothing here can see that; [`SourceStampV1::is_racy`] is what refuses to trust the
/// stamp until it is old enough to be evidence.
fn verify_source_and_capture_stamp(
    checkpoint_id: &str,
    relative_path: &str,
    path: &Path,
    expected_sha256: &str,
    stamp: SourceStampV1,
    before_hash: impl FnOnce(),
    check: &dyn Fn() -> std::io::Result<()>,
) -> Result<SourceStampV1, CheckpointPlanError> {
    before_hash();
    let hashed =
        source_file_sha256_with_check(path, check).map_err(|error| io_error(path, error))?;
    if hashed == expected_sha256 {
        return Ok(stamp);
    }

    // No observation from a rejected verification is ever persisted or refreshed.
    Err(CheckpointPlanError::SourceDrifted {
        checkpoint_id: checkpoint_id.to_owned(),
        relative_path: relative_path.to_owned(),
        expected_sha256: expected_sha256.to_owned(),
        actual_sha256: hashed,
    })
}

/// How many times [`hash_stationary_source`] reads a file whose change time keeps moving.
const STATIONARY_HASH_ATTEMPTS: usize = 3;

/// The lowercase SHA-256 of `path`, without a prefix, read while the file stood still.
/// Cancellation never returns or persists a partial digest.
pub fn source_file_sha256_with_check(
    path: &Path,
    check: &dyn Fn() -> std::io::Result<()>,
) -> std::io::Result<String> {
    check()?;
    let stamp = || SourceStampV1::of(path, StoreClockV1::SYSTEM);
    hash_stationary_source(path, stamp()?, &stamp, check).map(|(digest, _)| digest)
}

/// Hash `path`, returning the digest and the stamp that held from before the first byte of that
/// read until after its last. `before` is the caller's stamp of `path`, and `stamp` takes another.
///
/// Another worker process may hard-link the file while it is read here: on Windows, the first job
/// to use a snapshot downloaded as symlinks relinks its entries to their blobs. That moves the
/// change time of a file nobody wrote to, so a file that moved in nothing else is read again from
/// the start, a bounded number of times. Only a read during which the whole stamp held yields a
/// digest, so a same-size rewrite that restores the modified time is hashed as its new bytes. Any
/// other change is an error at once.
pub(crate) fn hash_stationary_source(
    path: &Path,
    before: SourceStampV1,
    stamp: &dyn Fn() -> std::io::Result<SourceStampV1>,
    check: &dyn Fn() -> std::io::Result<()>,
) -> std::io::Result<(String, SourceStampV1)> {
    hash_stationary_source_inner(path, before, stamp, check, &|_| {}, true)
}

/// [`hash_stationary_source`] for [`crate::verified_source_cache::VerifiedSourceCache`], dropping
/// change time from the before/after comparison per D7 so a concurrent chmod or hard link does not
/// force a second read. `hashed_bytes` sees the running byte count of the current read pass, so a
/// concurrent check waiting on this hash can report its progress.
pub(crate) fn hash_stationary_source_without_change_time(
    path: &Path,
    before: SourceStampV1,
    stamp: &dyn Fn() -> std::io::Result<SourceStampV1>,
    check: &dyn Fn() -> std::io::Result<()>,
    hashed_bytes: &dyn Fn(u64),
) -> std::io::Result<(String, SourceStampV1)> {
    hash_stationary_source_inner(path, before, stamp, check, hashed_bytes, false)
}

fn hash_stationary_source_inner(
    path: &Path,
    mut before: SourceStampV1,
    stamp: &dyn Fn() -> std::io::Result<SourceStampV1>,
    check: &dyn Fn() -> std::io::Result<()>,
    hashed_bytes: &dyn Fn(u64),
    require_change_time: bool,
) -> std::io::Result<(String, SourceStampV1)> {
    for attempt in 1.. {
        let target = fs::canonicalize(path)?;
        let digest = hash_source_once(path, &before, check, hashed_bytes)?;
        let after = stamp()?;
        let same = if require_change_time {
            before.identifies_same_entry(&after)
        } else {
            before.matches_without_change_time(&after)
        };
        if same && fs::canonicalize(path)? == target {
            check()?;
            tracing::info!(event = "source_file_hash_progress", path = %path.display(),
                acquisition = "ColdContentRead", state = "Acquired", hashed_bytes = before.size_bytes,
                source_bytes = before.size_bytes, "Complete source digest acquired after source identity verification");
            return Ok((digest, before));
        }
        if attempt == STATIONARY_HASH_ATTEMPTS || !before.may_hold_same_bytes(&after) {
            break;
        }
        tracing::info!(event = "source_file_hash_retry", path = %path.display(), attempt,
            "Source metadata moved while it was hashed (for example a new hard link); reading it again");
        before = after;
    }
    Err(std::io::Error::other(format!(
        "source changed while hashing {}",
        path.display()
    )))
}

/// One bounded source-content pass. The caller proves the file stood still around it.
fn hash_source_once(
    path: &Path,
    before: &SourceStampV1,
    check: &dyn Fn() -> std::io::Result<()>,
    observe_bytes: &dyn Fn(u64),
) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let progress = gen_core::LoadActivityContext::capture().file(
        gen_core::LoadActivityPhase::Verifying,
        path,
        Some(file.metadata()?.len()),
    );
    let checkpoint = |hashed_bytes| match check() {
        Ok(()) => Ok(()),
        Err(error) => {
            tracing::info!(event = "source_file_hash_progress", path = %path.display(),
                acquisition = "ColdContentRead", state = if error.kind() == std::io::ErrorKind::Interrupted { "Canceled" } else { "Failed" },
                hashed_bytes, source_bytes = before.size_bytes,
                "Source content acquisition stopped; no digest was published");
            Err(error)
        }
    };
    let (digest, hashed_bytes) = crate::hashing::sha256_reader_with(
        &mut file,
        |hashed_bytes, event| {
            match event {
                crate::hashing::ReadEvent::Before => checkpoint(hashed_bytes)?,
                crate::hashing::ReadEvent::After(bytes) => {
                    check()?;
                    if !bytes.is_empty() {
                        let next = hashed_bytes + bytes.len() as u64;
                        progress.add_bytes(bytes.len() as u64);
                        observe_bytes(next);
                        if hashed_bytes == 0 || next % (256 * 1024 * 1024) < bytes.len() as u64 {
                            tracing::info!(event = "source_file_hash_progress", path = %path.display(),
                            acquisition = "ColdContentRead", state = "Reading", hashed_bytes = next,
                            source_bytes = before.size_bytes, "Actual bounded source-content hash progress");
                        }
                        checkpoint(next)?;
                    }
                }
            }
            Ok(())
        },
    )?;
    checkpoint(hashed_bytes)?;
    progress.finish();
    Ok(digest)
}

/// The store handle. Cheap to construct; every operation reads the current on-disk state.
#[derive(Clone, Debug)]
pub struct CheckpointPlanStore {
    root: PathBuf,
    verified_sources: crate::verified_source_cache::VerifiedSourceCache,
    /// Both derived from the data dir in [`Self::open`], never supplied by a caller: the tree
    /// `remove_managed` may delete from cannot be steered by any argument.
    installs_root: PathBuf,
    staging_root: PathBuf,
    /// Dates every stamp this store captures. Always [`StoreClockV1::SYSTEM`] outside tests.
    clock: StoreClockV1,
}

impl CheckpointPlanStore {
    pub fn open(data_dir: &Path) -> Self {
        Self {
            root: data_dir.join(CHECKPOINTS_DIR),
            verified_sources: crate::verified_source_cache::VerifiedSourceCache::for_data_dir(
                data_dir,
            ),
            installs_root: data_dir.join(MANAGED_INSTALLS_RELATIVE_DIR),
            staging_root: data_dir.join(MANAGED_STAGING_RELATIVE_DIR),
            clock: StoreClockV1::SYSTEM,
        }
    }

    /// The same store, reading a clock offset by `skew_nanos`. Test-only: it is how a fixture
    /// captures a stamp outside the racy window, or observes one from beyond it, without sleeping.
    #[doc(hidden)]
    pub fn with_clock_skew_nanos(&self, skew_nanos: i64) -> Self {
        Self {
            clock: StoreClockV1::skewed(skew_nanos),
            ..self.clone()
        }
    }

    /// Test-only: rebind the persisted stamp for `layer_id` under `plan_id` to `path` as it stands
    /// on disk right now, dating the observation `observed_after_mtime_nanos` after the file's own
    /// mtime.
    ///
    /// It exists to reproduce, on any platform, the state only a coarse-timestamp platform reaches
    /// on its own: a persisted stamp that MATCHES a file whose bytes were replaced after the stamp
    /// was captured. Every field of a Unix stamp discriminates such a replacement through `ctime`,
    /// so without this seam the racy-index rule could never be shown to be the thing standing
    /// between that replacement and a loader.
    #[doc(hidden)]
    pub fn rebind_stamp_for_tests(
        &self,
        plan_id: &str,
        layer_id: &str,
        path: &Path,
        observed_after_mtime_nanos: i64,
    ) -> Result<(), CheckpointPlanError> {
        let mut bindings = self
            .read_json::<SourceBindingsV1>(&self.bindings_path(plan_id)?, "source bindings")?
            .ok_or_else(|| CheckpointPlanError::Corrupt {
                what: "source bindings".to_owned(),
                message: format!("no bindings persisted for plan {plan_id:?}"),
            })?;
        let mut stamp =
            SourceStampV1::of(path, StoreClockV1::SYSTEM).map_err(|error| io_error(path, error))?;
        stamp.observed_nanos = stamp
            .modified_nanos
            .map(|modified| modified.saturating_add(observed_after_mtime_nanos));
        bindings.stamps.insert(layer_id.to_owned(), stamp);
        self.persist_bindings(&bindings)
    }

    /// The document root: `<data_dir>/checkpoints`.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The managed-install byte root: `<data_dir>/models/imports`.
    pub fn installs_root(&self) -> &Path {
        &self.installs_root
    }

    /// The staging root in-flight ingests write into: `<data_dir>/models/.import-staging`.
    pub fn staging_root(&self) -> &Path {
        &self.staging_root
    }

    fn approved_roots_path(&self) -> PathBuf {
        self.root.join(APPROVED_ROOTS_FILE)
    }

    fn inventory_path(&self) -> PathBuf {
        self.root.join(INVENTORY_FILE)
    }

    /// The plan document path for `plan_id`. Validating here rather than at the call sites makes
    /// this the choke point: no read, write, or delete can address a document without the id
    /// having passed [`validate_plan_id`] first.
    fn plan_path(&self, plan_id: &str) -> Result<PathBuf, CheckpointPlanError> {
        validate_plan_id(plan_id)?;
        Ok(self.root.join(PLANS_DIR).join(format!("{plan_id}.json")))
    }

    fn bindings_path(&self, plan_id: &str) -> Result<PathBuf, CheckpointPlanError> {
        validate_plan_id(plan_id)?;
        Ok(self.root.join(BINDINGS_DIR).join(format!("{plan_id}.json")))
    }

    fn store_lock_path(&self) -> PathBuf {
        self.root.join(STORE_LOCK_FILE)
    }

    /// Take the store's exclusive cross-process lock for one read-modify-write.
    ///
    /// The returned handle IS the lock: dropping it releases the lock with `LOCK_UN` (see
    /// [`FileLock`] — a close-only release stays visibly held while any forked child still
    /// references the same open file description).
    ///
    /// The lock is NOT reentrant — `fs2` locks an open file description, so a second acquisition on
    /// a fresh descriptor blocks even inside one process. Every mutator therefore takes it exactly
    /// once and never calls another locking mutator underneath it: `remove_root` does its own
    /// inventory rewrite rather than calling `invalidate` in a loop, which is also what collapses
    /// its N document writes into one.
    fn lock_store(&self) -> Result<FileLock, CheckpointPlanError> {
        fs::create_dir_all(&self.root).map_err(|error| io_error(&self.root, error))?;
        let path = self.store_lock_path();
        // A lock file that is a symlink would let a planted link move the lock (and the writes it
        // guards) somewhere else; the store owns this path, so anything but a regular file refuses.
        if let Ok(metadata) = fs::symlink_metadata(&path) {
            if metadata.file_type().is_symlink() || !metadata.is_file() {
                return Err(CheckpointPlanError::Io {
                    path,
                    message: "checkpoint store lock is not a regular file".to_owned(),
                });
            }
        }
        FileLock::open_exclusive(&path).map_err(|error| io_error(&path, error))
    }

    /// Hold verified source ownership through provider use, including dense sources that need no
    /// derivative. Advisory locks live in the app store, never in a user-owned linked library.
    /// The caller must acquire this BEFORE resolving/pinning the plan.
    pub fn lease_source(&self, checkpoint_id: &str) -> Result<FileLock, CheckpointPlanError> {
        let (path, file) = self.source_lock_file(checkpoint_id)?;
        FileLock::try_shared(file).map_err(|error| io_error(&path, error))
    }

    /// Refuse teardown before any source bytes or registry state are removed. Keep the guard
    /// through filesystem removal; a preflight that drops it would race a new provider load.
    pub fn lock_source_for_removal(
        &self,
        checkpoint_id: &str,
    ) -> Result<FileLock, CheckpointPlanError> {
        let (path, file) = self.source_lock_file(checkpoint_id)?;
        FileLock::try_exclusive(file).map_err(|error| CheckpointPlanError::Io {
            path,
            message: format!("checkpoint {checkpoint_id:?} is in use; release its source lease before removal: {error}"),
        })
    }

    fn source_lock_file(
        &self,
        checkpoint_id: &str,
    ) -> Result<(PathBuf, fs::File), CheckpointPlanError> {
        let directory = self.root.join("source-leases");
        fs::create_dir_all(&directory).map_err(|error| io_error(&directory, error))?;
        let path = directory.join(format!(
            "{:x}.lock",
            Sha256::digest(checkpoint_id.as_bytes())
        ));
        if let Ok(metadata) = fs::symlink_metadata(&path) {
            if !metadata.is_file() || metadata.file_type().is_symlink() {
                return Err(CheckpointPlanError::Io {
                    path,
                    message: "source lease lock is not a regular file".into(),
                });
            }
        }
        let file = crate::file_lock::open_regular_lock_file(&path)
            .map_err(|error| io_error(&path, error))?;
        Ok((path, file))
    }

    fn write_atomic(&self, path: &Path, payload: &[u8]) -> Result<(), CheckpointPlanError> {
        crate::store_util::atomic_write(path, payload).map_err(|error| CheckpointPlanError::Io {
            path: path.to_path_buf(),
            message: error.to_string(),
        })
    }

    fn read_json<T: for<'de> Deserialize<'de>>(
        &self,
        path: &Path,
        what: &str,
    ) -> Result<Option<T>, CheckpointPlanError> {
        let payload = match fs::read(path) {
            Ok(payload) => payload,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(io_error(path, error)),
        };
        serde_json::from_slice(&payload)
            .map(Some)
            .map_err(|error| CheckpointPlanError::Corrupt {
                what: what.to_owned(),
                message: error.to_string(),
            })
    }

    // ---- approved roots -------------------------------------------------------------------

    pub fn approved_roots(&self) -> Result<ApprovedRootsV1, CheckpointPlanError> {
        let roots: ApprovedRootsV1 = self
            .read_json(&self.approved_roots_path(), APPROVED_ROOTS_FILE)?
            .unwrap_or_default();
        roots.validate()?;
        Ok(roots)
    }

    fn save_approved_roots(&self, roots: &ApprovedRootsV1) -> Result<(), CheckpointPlanError> {
        roots.validate()?;
        let mut payload =
            serde_json::to_vec_pretty(roots).map_err(|error| CheckpointPlanError::Corrupt {
                what: APPROVED_ROOTS_FILE.to_owned(),
                message: error.to_string(),
            })?;
        payload.push(b'\n');
        self.write_atomic(&self.approved_roots_path(), &payload)
    }

    /// Approve an existing directory as a linked-library root, labelled by its own directory name.
    pub fn approve_root(&self, path: &Path) -> Result<ApprovedRootV1, CheckpointPlanError> {
        self.approve_root_inner(path, None)
    }

    /// Approve an existing directory under a user-chosen label.
    pub fn approve_root_with_label(
        &self,
        path: &Path,
        label: &str,
    ) -> Result<ApprovedRootV1, CheckpointPlanError> {
        validate_root_label(label)?;
        self.approve_root_inner(path, Some(label))
    }

    /// Canonicalize and confirm a candidate root directory. Every lifecycle action that binds a
    /// path goes through here, so a symlinked or reparse-point root is resolved to its real
    /// directory ONCE and every later `confined_root_join` compares against that real directory.
    fn approvable_canonical_root(path: &Path) -> Result<PathBuf, CheckpointPlanError> {
        if !path.is_absolute() {
            return Err(CheckpointPlanError::RootNotApprovable {
                path: path.to_path_buf(),
                reason: "root path must be absolute".to_owned(),
            });
        }
        let canonical =
            fs::canonicalize(path).map_err(|error| CheckpointPlanError::RootNotApprovable {
                path: path.to_path_buf(),
                reason: format!("cannot canonicalize: {error}"),
            })?;
        if !canonical.is_dir() {
            return Err(CheckpointPlanError::RootNotApprovable {
                path: path.to_path_buf(),
                reason: "root must be an existing directory".to_owned(),
            });
        }
        Ok(canonical)
    }

    fn approve_root_inner(
        &self,
        path: &Path,
        label: Option<&str>,
    ) -> Result<ApprovedRootV1, CheckpointPlanError> {
        let canonical = Self::approvable_canonical_root(path)?;
        let _guard = self.lock_store()?;
        let mut roots = self.approved_roots()?;
        // Path first, id second. After a `relink_root` a directory is bound to an id that
        // `derive_root_id` would NOT produce for it, and re-approving it must return that existing
        // binding rather than mint a second id for the same files.
        if let Some(existing) = roots.get_by_path(&canonical) {
            let existing_id = existing.root_id.clone();
            // Re-approving an already-approved directory under a NEW label is a relabel, not a
            // no-op: the caller asked for that label, and silently discarding it would leave the
            // library showing a name the user did not choose with nothing to say why.
            match label {
                Some(label) if existing.label != label => {
                    let root = roots
                        .roots
                        .iter_mut()
                        .find(|root| root.root_id == existing_id)
                        .expect("the root just found by path is in the list");
                    root.label = label.to_owned();
                    let relabelled = root.clone();
                    self.save_approved_roots(&roots)?;
                    return Ok(relabelled);
                }
                _ => return Ok(roots.get(&existing_id).expect("just found").clone()),
            }
        }
        let root_id = derive_root_id(&canonical);
        if let Some(existing) = roots.get(&root_id) {
            // `derive_root_id` truncates the digest, so a matching id is not by itself proof of a
            // matching path — and the path check above already returned for the same directory, so
            // reaching here means two different directories collided on one id.
            return Err(CheckpointPlanError::RootIdCollision {
                root_id,
                existing_path: existing.path.clone(),
                path: canonical,
            });
        }
        let root = ApprovedRootV1 {
            root_id,
            path: canonical,
            label: label.unwrap_or_default().to_owned(),
        };
        roots.roots.push(root.clone());
        self.save_approved_roots(&roots)?;
        Ok(root)
    }

    /// Relabel an approved root. Presentation only: the id, the path, and every compiled plan are
    /// untouched, and nothing under the library is read or written.
    pub fn rename_root(
        &self,
        root_id: &str,
        label: &str,
    ) -> Result<ApprovedRootV1, CheckpointPlanError> {
        validate_root_label(label)?;
        let _guard = self.lock_store()?;
        let mut roots = self.approved_roots()?;
        let root = roots
            .roots
            .iter_mut()
            .find(|root| root.root_id == root_id)
            .ok_or_else(|| CheckpointPlanError::UnknownRoot {
                root_id: root_id.to_owned(),
            })?;
        root.label = label.to_owned();
        let renamed = root.clone();
        self.save_approved_roots(&roots)?;
        Ok(renamed)
    }

    /// Re-point an approved root at the library's new location, keeping the root id so every
    /// persisted `Linked { rootId, relativePath }` stays valid (E6).
    ///
    /// The new directory is canonicalized and confirmed here; the plans are NOT trusted afterwards.
    /// A relink can legitimately be a move of the same library, but it can also be a retarget at a
    /// different one, so the caller's next `resolve`/`scan_root` re-verifies every layer's bytes
    /// against the fingerprint the plan was compiled from and refuses on drift.
    pub fn relink_root(
        &self,
        root_id: &str,
        path: &Path,
    ) -> Result<ApprovedRootV1, CheckpointPlanError> {
        let canonical = Self::approvable_canonical_root(path)?;
        let _guard = self.lock_store()?;
        let mut roots = self.approved_roots()?;
        if let Some(existing) = roots.get_by_path(&canonical) {
            if existing.root_id != root_id {
                return Err(CheckpointPlanError::RootAlreadyApproved {
                    root_id: root_id.to_owned(),
                    existing_root_id: existing.root_id.clone(),
                    path: canonical,
                });
            }
            return Ok(existing.clone());
        }
        let root = roots
            .roots
            .iter_mut()
            .find(|root| root.root_id == root_id)
            .ok_or_else(|| CheckpointPlanError::UnknownRoot {
                root_id: root_id.to_owned(),
            })?;
        root.path = canonical;
        let relinked = root.clone();
        self.save_approved_roots(&roots)?;
        Ok(relinked)
    }

    /// Forget an approved root and every checkpoint compiled from it.
    ///
    /// Removal is store-scoped by construction: the only paths this touches are
    /// `<data>/checkpoints/{approved-roots.json,inventory.json,plans/…,bindings/…}`. The library
    /// directory is never opened for writing, never enumerated for deletion, and its files are
    /// never referenced here at all (E6).
    ///
    /// The whole removal is ONE read-modify-write under the store lock, and the inventory is
    /// rewritten once rather than once per checkpoint. The previous per-checkpoint loop rewrote
    /// `inventory.json` N times with `?` in between and only then saved the root list, so a
    /// failure part-way left a root that still existed with some of its checkpoints already
    /// forgotten. Now the only interruptible window is between the two document writes, and it
    /// leaves a root with no checkpoints — a state a retry of `remove_root` converges from.
    pub fn remove_root(&self, root_id: &str) -> Result<RootRemovalV1, CheckpointPlanError> {
        let _guard = self.lock_store()?;
        let prefix = format!("linked/{root_id}/");
        let _source_guards = self
            .inventory()?
            .records
            .iter()
            .filter(|record| record.checkpoint_id.starts_with(&prefix))
            .map(|record| self.lock_source_for_removal(&record.checkpoint_id))
            .collect::<Result<Vec<_>, _>>()?;
        let mut roots = self.approved_roots()?;
        let root = roots
            .get(root_id)
            .cloned()
            .ok_or_else(|| CheckpointPlanError::UnknownRoot {
                root_id: root_id.to_owned(),
            })?;
        let mut removed_checkpoints = Vec::new();
        let mut orphaned_plans = Vec::new();
        let mut remaining = Vec::new();
        for record in self.inventory()?.records {
            if parse_linked_checkpoint_id(&record.checkpoint_id)
                .is_some_and(|(id, _)| id == root_id)
            {
                removed_checkpoints.push(record.checkpoint_id.clone());
                orphaned_plans.push(record.plan.plan_id.clone());
            } else {
                remaining.push(record);
            }
        }
        self.save_inventory(&CheckpointInventoryV1::new(remaining)?)?;
        roots.roots.retain(|existing| existing.root_id != root_id);
        self.save_approved_roots(&roots)?;
        // Last, and only after both catalogs agree the checkpoints are gone: a failure here can
        // leave documents nothing references, never a record without its plan.
        for plan_id in orphaned_plans {
            self.remove_plan_documents(&plan_id)?;
        }
        Ok(RootRemovalV1 {
            root,
            removed_checkpoints,
        })
    }

    /// Every persisted checkpoint id whose identity names `root_id`, in inventory order.
    pub fn linked_checkpoint_ids_for_root(
        &self,
        root_id: &str,
    ) -> Result<Vec<String>, CheckpointPlanError> {
        Ok(self
            .inventory()?
            .records
            .into_iter()
            .filter(|record| {
                parse_linked_checkpoint_id(&record.checkpoint_id)
                    .is_some_and(|(id, _)| id == root_id)
            })
            .map(|record| record.checkpoint_id)
            .collect())
    }

    /// What the store currently thinks of one persisted linked checkpoint.
    ///
    /// This is [`Self::resolve`] reduced to its verdict: it runs the same record ↔ plan agreement,
    /// the same approved-root lookup, and the same per-layer confinement and byte verification, and
    /// classifies the typed refusal into the lifecycle action the user has to take. A missing root
    /// is Needs Relink; anything about the bytes is Needs Rescan.
    pub fn checkpoint_status(
        &self,
        checkpoint_id: &str,
    ) -> Result<LinkedCheckpointStatusV1, CheckpointPlanError> {
        let (root_id, relative_path) =
            parse_linked_checkpoint_id(checkpoint_id).ok_or_else(|| {
                CheckpointPlanError::UnknownCheckpoint {
                    checkpoint_id: checkpoint_id.to_owned(),
                }
            })?;
        // Prove the record exists before classifying: an id nobody compiled is not a lifecycle
        // state, it is an unknown checkpoint, and swallowing that into `NeedsRescan` would make
        // every typo look like a repairable library.
        self.record(checkpoint_id)?;
        let status =
            |state: LinkedCheckpointStateV1, detail: Option<String>| LinkedCheckpointStatusV1 {
                checkpoint_id: checkpoint_id.to_owned(),
                root_id: root_id.to_owned(),
                relative_path: relative_path.to_owned(),
                state,
                detail,
            };
        match self.resolve(checkpoint_id) {
            Ok(_) => Ok(status(LinkedCheckpointStateV1::Ready, None)),
            // ONE classification, in `CheckpointPlanError::lifecycle_action`, shared with the code
            // the client branches on. Corruption, I/O and contract failures carry no action and are
            // returned as errors: that is what keeps them from being papered over as "rescan".
            Err(error) => match error.lifecycle_action() {
                Some(CheckpointLifecycleActionV1::Relink) => Ok(status(
                    LinkedCheckpointStateV1::NeedsRelink,
                    Some(error.to_string()),
                )),
                Some(CheckpointLifecycleActionV1::Rescan) => Ok(status(
                    LinkedCheckpointStateV1::NeedsRescan,
                    Some(error.to_string()),
                )),
                None => Err(error),
            },
        }
    }

    /// Recompile one persisted linked checkpoint from the bytes on disk right now.
    ///
    /// Identity is preserved (`rootId + relativePath`); the plan, its layer fingerprints and the
    /// source stamps are replaced. `compile_linked` supersedes the previous plan documents through
    /// `upsert_record`, so a rescan leaves no orphaned plan behind.
    pub fn rescan_checkpoint(
        &self,
        checkpoint_id: &str,
    ) -> Result<CompiledCheckpointV1, CheckpointPlanError> {
        let (root_id, relative_path) =
            parse_linked_checkpoint_id(checkpoint_id).ok_or_else(|| {
                CheckpointPlanError::UnknownCheckpoint {
                    checkpoint_id: checkpoint_id.to_owned(),
                }
            })?;
        self.compile_linked(root_id, relative_path)
    }

    /// Rescan an approved root: bounded header-only discovery of every candidate it holds, joined
    /// with the compile state of everything already persisted under it (AC1).
    ///
    /// Read-only with respect to the library. Discovery reads container headers, and each
    /// candidate's path is re-confined with [`confined_root_join`] — the same primitive a later
    /// compile uses to open it — so a candidate whose canonical target escapes the root is dropped
    /// with a `PathEscapesRoot` diagnostic instead of being offered (AC2).
    pub fn scan_root(&self, root_id: &str) -> Result<LinkedRootScanV1, CheckpointPlanError> {
        let roots = self.approved_roots()?;
        let root = roots
            .get(root_id)
            .cloned()
            .ok_or_else(|| CheckpointPlanError::UnknownRoot {
                root_id: root_id.to_owned(),
            })?;
        let mut persisted: BTreeMap<String, LinkedCheckpointStatusV1> = BTreeMap::new();
        let mut status_diagnostics = Vec::new();
        for checkpoint_id in self.linked_checkpoint_ids_for_root(root_id)? {
            match self.checkpoint_status(&checkpoint_id) {
                Ok(status) => {
                    persisted.insert(status.relative_path.clone(), status);
                }
                // One unreadable plan or bindings document is a fact about THAT checkpoint, not
                // about the library. Propagating it made a single corrupt file unlist every other
                // checkpoint under the root — including the ones a rescan could repair.
                Err(error) => status_diagnostics.push(CheckpointDiagnosticV1 {
                    severity: CheckpointDiagnosticSeverityV1::Error,
                    code: CheckpointDiagnosticCodeV1::Io,
                    relative_path: parse_linked_checkpoint_id(&checkpoint_id)
                        .map(|(_, relative_path)| relative_path.to_owned()),
                    message: error.to_string(),
                }),
            }
        }
        if !root.path.is_dir() {
            // An unavailable root has no candidates to offer and nothing to say about bytes: every
            // compiled checkpoint under it is Needs Relink, whatever its last known state was.
            let unmatched = persisted
                .into_values()
                .map(|status| LinkedCheckpointStatusV1 {
                    state: LinkedCheckpointStateV1::NeedsRelink,
                    ..status
                })
                .collect();
            status_diagnostics.insert(
                0,
                CheckpointDiagnosticV1 {
                    severity: CheckpointDiagnosticSeverityV1::Error,
                    code: CheckpointDiagnosticCodeV1::SourceNotFound,
                    relative_path: None,
                    message: format!(
                        "approved root {root_id:?} at {} is not available (unmounted or moved)",
                        root.path.display()
                    ),
                },
            );
            return Ok(LinkedRootScanV1 {
                diagnostics: status_diagnostics,
                root,
                available: false,
                candidates: Vec::new(),
                unmatched,
            });
        }
        let discovery = discover_library_root(&root.path);
        let mut diagnostics = status_diagnostics;
        diagnostics.extend(discovery.diagnostics);
        let mut candidates = Vec::with_capacity(discovery.candidates.len());
        for candidate in discovery.candidates {
            let checkpoint_id = linked_checkpoint_id(root_id, &candidate.relative_path);
            // Re-confine on the exact path a compile would open, not on the discovery string.
            if let Err(error) =
                confined_root_join(&checkpoint_id, &root.path, &candidate.relative_path)
            {
                diagnostics.push(CheckpointDiagnosticV1 {
                    severity: CheckpointDiagnosticSeverityV1::Error,
                    code: CheckpointDiagnosticCodeV1::PathEscapesRoot,
                    relative_path: Some(candidate.relative_path.clone()),
                    message: error.to_string(),
                });
                continue;
            }
            let status = persisted.remove(&candidate.relative_path);
            candidates.push(LinkedCandidateV1 {
                selectable: status
                    .as_ref()
                    .is_some_and(LinkedCheckpointStatusV1::is_selectable),
                checkpoint_id,
                candidate,
                status,
            });
        }
        let unmatched = persisted
            .into_values()
            .map(|status| match status.state {
                // The scan did not see it, so whatever the per-checkpoint verdict was, the source
                // is not where the plan says: rescan, not relink (the root itself is present).
                LinkedCheckpointStateV1::Ready => LinkedCheckpointStatusV1 {
                    state: LinkedCheckpointStateV1::NeedsRescan,
                    detail: Some(
                        "[checkpoint-plan:source-missing] the library scan no longer finds this \
                         checkpoint under its approved root"
                            .to_owned(),
                    ),
                    ..status
                },
                _ => status,
            })
            .collect();
        Ok(LinkedRootScanV1 {
            root,
            available: true,
            candidates,
            unmatched,
            diagnostics,
        })
    }

    // ---- managed installs -----------------------------------------------------------------

    /// The SceneWorks-owned directory a managed install occupies. Validates the id before it can
    /// address a path, so this is the only way any caller — including the ingest and
    /// [`Self::remove_managed`] — names an install directory.
    pub fn install_dir(&self, install_id: &str) -> Result<PathBuf, CheckpointPlanError> {
        validate_install_id(install_id)?;
        Ok(self.installs_root.join(install_id))
    }

    /// The install directory, required to exist. `InstallUnavailable` rather than a bare io error
    /// so a caller can tell "the user deleted our copy" apart from a broken data dir.
    pub fn resolve_install(&self, install_id: &str) -> Result<PathBuf, CheckpointPlanError> {
        let path = self.install_dir(install_id)?;
        if !path.is_dir() {
            return Err(CheckpointPlanError::InstallUnavailable {
                install_id: install_id.to_owned(),
                path,
            });
        }
        Ok(path)
    }

    /// Remove a managed install completely: its catalog record, plan and bindings documents, and
    /// the SceneWorks-owned bytes under `<data_dir>/models/imports/<installId>`.
    ///
    /// This is the ONLY method in this store that deletes checkpoint bytes, and it can only ever
    /// address a path under [`Self::installs_root`] (E6), which is derived from the data dir rather
    /// than supplied by anyone. A linked library is never under that tree, so no argument —
    /// including a crafted `inventory.json` — can steer it at a user's files;
    /// [`validate_install_id`] additionally refuses anything that is not a single non-traversing
    /// path component. Returns `false` when there was nothing to remove.
    pub fn remove_managed(&self, install_id: &str) -> Result<bool, CheckpointPlanError> {
        let install_path = self.install_dir(install_id)?;
        let checkpoint_id = managed_checkpoint_id(install_id);
        let _source = self.lock_source_for_removal(&checkpoint_id)?;
        let removed_record = self.invalidate_unleased(&checkpoint_id)?;
        let removed_bytes = match fs::remove_dir_all(&install_path) {
            Ok(()) => true,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(io_error(&install_path, error)),
        };
        Ok(removed_record || removed_bytes)
    }

    /// The live directory for an approved root id.
    pub fn resolve_root(&self, root_id: &str) -> Result<PathBuf, CheckpointPlanError> {
        let roots = self.approved_roots()?;
        let root = roots
            .get(root_id)
            .ok_or_else(|| CheckpointPlanError::UnknownRoot {
                root_id: root_id.to_owned(),
            })?;
        if !root.path.is_dir() {
            return Err(CheckpointPlanError::RootUnavailable {
                root_id: root_id.to_owned(),
                path: root.path.clone(),
            });
        }
        Ok(root.path.clone())
    }

    // ---- compile --------------------------------------------------------------------------

    /// Inspect `<root>/<relative_path>` as a linked checkpoint and persist its plan, catalog record,
    /// and source bindings. Identity is `rootId + relativePath`; an unrunnable inspection refuses
    /// with the inspector's typed diagnostics and persists nothing.
    /// A missing saved document can be reconstructed only when source reinspection reproduces its
    /// semantic identity. Lost external authority must be supplied through
    /// [`Self::compile_linked_with_context`], never silently replaced with an empty context.
    pub fn compile_linked(
        &self,
        root_id: &str,
        relative_path: &str,
    ) -> Result<CompiledCheckpointV1, CheckpointPlanError> {
        self.compile_linked_with_hook(root_id, relative_path, |_| {})
    }

    pub fn compile_linked_with_context(
        &self,
        root_id: &str,
        relative_path: &str,
        context: std::collections::BTreeMap<String, serde_json::Value>,
    ) -> Result<CompiledCheckpointV1, CheckpointPlanError> {
        let root_path = self.resolve_root(root_id)?;
        let mut request = CheckpointInspectionRequestV1::linked(
            linked_checkpoint_id(root_id, relative_path),
            &root_path,
            relative_path,
            root_id,
        )
        .map_err(|reason| CheckpointPlanError::InvalidRelativePath {
            relative_path: relative_path.into(),
            reason,
        })?;
        request.context = context;
        self.compile(&request, &root_path, "linked")
    }

    /// Test-only equivalent of [`Self::compile_linked`] with a deterministic boundary after a
    /// layer's persisted source stamp has been sampled and before its bytes are hashed.
    #[doc(hidden)]
    pub fn compile_linked_with_hook(
        &self,
        root_id: &str,
        relative_path: &str,
        mut hook: impl FnMut(CheckpointPlanVerificationEventV1),
    ) -> Result<CompiledCheckpointV1, CheckpointPlanError> {
        let root_path = self.resolve_root(root_id)?;
        validate_portable_relative_path(relative_path)?;
        let checkpoint_id = linked_checkpoint_id(root_id, relative_path);
        let request = CheckpointInspectionRequestV1::linked(
            checkpoint_id.clone(),
            root_path.clone(),
            relative_path,
            root_id,
        )
        .map_err(|reason| CheckpointPlanError::InvalidRelativePath {
            relative_path: relative_path.to_owned(),
            reason,
        })?;
        self.compile_with_hook(&request, &root_path, "linked", &mut hook)
    }

    /// Inspect `<installs>/<install_id>/<relative_path>` as an application-owned checkpoint and
    /// persist its plan, catalog record, and source bindings — the managed counterpart of
    /// [`Self::compile_linked`], into the same store, using the same inspector and the same
    /// documents (sc-20636).
    ///
    /// Identity is the install id alone, and the compiled layers carry
    /// `SourceLocatorV1::Managed { install_id, relative_path, sha256, provenance }`, so the
    /// resulting plan's SEMANTIC digest is byte-for-byte the digest the same checkpoint compiles to
    /// under a linked root (E1) while its source-binding identity is not.
    ///
    /// This does not copy, download, or validate transactionally — it compiles what is already
    /// finalized under the install directory. [`crate::checkpoint_ingest`] is what gets bytes there
    /// atomically; calling this directly on a half-written directory is exactly the partial install
    /// the ingest exists to prevent.
    pub fn compile_managed(
        &self,
        install_id: &str,
        relative_path: &str,
        provenance: ManagedProvenanceV1,
    ) -> Result<CompiledCheckpointV1, CheckpointPlanError> {
        self.compile_managed_with_context(install_id, relative_path, provenance, Default::default())
    }

    pub fn compile_managed_with_context(
        &self,
        install_id: &str,
        relative_path: &str,
        provenance: ManagedProvenanceV1,
        context: std::collections::BTreeMap<String, serde_json::Value>,
    ) -> Result<CompiledCheckpointV1, CheckpointPlanError> {
        let install_path = self.resolve_install(install_id)?;
        validate_portable_relative_path(relative_path)?;
        let checkpoint_id = managed_checkpoint_id(install_id);
        let mut request = CheckpointInspectionRequestV1::managed(
            checkpoint_id.clone(),
            install_path.clone(),
            relative_path,
            install_id,
            provenance,
        )
        .map_err(|reason| CheckpointPlanError::InvalidRelativePath {
            relative_path: relative_path.to_owned(),
            reason,
        })?;
        request.context = context;
        // H3 providers open the whole component directory, not just the digest's primary file.
        // Bind its architecture and shard index/closure too. The primary remains the transfer-
        // digest target; changing the inspection target never changes its integrity check.
        let parent = Path::new(relative_path).parent().unwrap_or(Path::new(""));
        let config = install_path.join(parent).join("config.json");
        let declares_h3 = crate::minimax_h3_codec::read_h3_descriptor(&config)
            .ok()
            .is_some_and(|v| {
                v.get("_class_name").and_then(serde_json::Value::as_str)
                    == Some("MiniMaxH3Transformer3DModel")
            });
        if declares_h3 {
            // Empty here means the already-confined managed install root. It is not serialized as
            // a locator: discovery emits nonempty relative paths for every contained artifact.
            request.relative_path = parent.to_path_buf();
        }
        self.compile(&request, &install_path, "managed")
    }

    /// The ownership-independent half of a compile: inspect, take the runnable record and plan,
    /// stamp every layer, and publish. `root_path` is the directory the plan's relative paths are
    /// joined onto — an approved library root for linked, the install directory for managed — and
    /// `expected_kind` is the locator kind every compiled layer must carry, so a request that
    /// produced the wrong ownership refuses instead of persisting a plan the resolve path would
    /// read against the wrong root.
    fn compile(
        &self,
        request: &CheckpointInspectionRequestV1,
        root_path: &Path,
        expected_kind: &'static str,
    ) -> Result<CompiledCheckpointV1, CheckpointPlanError> {
        self.compile_with_hook(request, root_path, expected_kind, &mut |_| {})
    }

    fn compile_with_hook(
        &self,
        request: &CheckpointInspectionRequestV1,
        root_path: &Path,
        expected_kind: &'static str,
        hook: &mut dyn FnMut(CheckpointPlanVerificationEventV1),
    ) -> Result<CompiledCheckpointV1, CheckpointPlanError> {
        let checkpoint_id = request.checkpoint_id.clone();
        // Retain context only from a validated plan. Missing or tampered documents may be
        // rebuilt from source only when inspection reproduces the catalog's old commitment.
        let mut request = request.clone();
        let mut unavailable_plan = None;
        if request.context.is_empty() {
            if let Ok(record) = self.record(&checkpoint_id) {
                match self.plan(&checkpoint_id, &record.plan.plan_id) {
                    Ok(plan) => match record.validate_loaded_plan(&plan) {
                        Ok(()) => request.context = plan.context,
                        Err(error) => {
                            unavailable_plan = Some((
                                record.plan.semantic_digest,
                                CheckpointPlanError::PlanTampered {
                                    checkpoint_id: checkpoint_id.clone(),
                                    reason: format!(
                                        "{error}; source-only repair must reproduce the committed semantic digest; otherwise explicitly reimport with the original bound context"
                                    ),
                                },
                            ));
                        }
                    },
                    Err(error @ CheckpointPlanError::MissingPlan { .. }) => {
                        unavailable_plan = Some((record.plan.semantic_digest, error));
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        let inspection = inspect_checkpoint(&request);
        let errors: Vec<CheckpointDiagnosticV1> = inspection
            .diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.severity == CheckpointDiagnosticSeverityV1::Error)
            .cloned()
            .collect();
        if !inspection.is_runnable() {
            return Err(CheckpointPlanError::UnrunnableSource {
                checkpoint_id,
                diagnostics: if errors.is_empty() {
                    inspection.diagnostics.clone()
                } else {
                    errors
                },
            });
        }
        let mut record = inspection
            .inventory
            .records
            .iter()
            .find(|record| record.checkpoint_id == checkpoint_id)
            .cloned()
            .ok_or_else(|| CheckpointPlanError::Corrupt {
                what: "inspection inventory".to_owned(),
                message: format!("runnable inspection carries no record for {checkpoint_id:?}"),
            })?;
        let plan = inspection
            .plans
            .iter()
            .find(|plan| plan.plan_id == record.plan.plan_id)
            .cloned()
            .ok_or_else(|| CheckpointPlanError::Corrupt {
                what: "inspection plans".to_owned(),
                message: format!(
                    "runnable inspection carries no plan {:?}",
                    record.plan.plan_id
                ),
            })?;
        record.validate_loaded_plan(&plan)?;
        if let Some((expected_digest, error)) = unavailable_plan {
            if record.plan.semantic_digest != expected_digest {
                // Neither lost external authority nor changed source bytes may be silently
                // adopted while reconstructing an unavailable or untrusted plan document.
                return Err(error);
            }
        }

        // A persisted stamp is a cache key for a later resolve, so it must be bound to the bytes
        // the plan names. Sampling a stamp and trusting the inspector's earlier hash would let a
        // same-size replacement between those operations bypass the next resolve's hash. Sample
        // the stamp first, then re-hash under it, and persist the stamp only if that hash matched.
        let mut stamps = BTreeMap::new();
        for layer in &plan.layers {
            if locator_kind(&layer.source) != expected_kind {
                return Err(CheckpointPlanError::LocatorOwnershipMismatch {
                    checkpoint_id,
                    layer_id: layer.layer_id.clone(),
                    expected: expected_kind,
                });
            }
            let path = self.layer_path(&checkpoint_id, root_path, layer)?;
            let sampled =
                SourceStampV1::of(&path, self.clock).map_err(|error| io_error(&path, error))?;
            let fingerprint = layer_fingerprint(layer);
            let relative_path = layer_relative_path(layer);
            let stamp = verify_source_and_capture_stamp(
                &checkpoint_id,
                relative_path,
                &path,
                fingerprint,
                sampled,
                || hook(CheckpointPlanVerificationEventV1::LayerStampCaptured),
                &|| Ok(()),
            )?;
            stamps.insert(layer.layer_id.clone(), stamp);
        }
        let total_size_bytes: u64 = stamps
            .values()
            .fold(0u64, |acc, stamp| acc.saturating_add(stamp.size_bytes));
        if total_size_bytes > 0 {
            record.summary.size_bytes = Some(total_size_bytes);
        }
        let bindings = SourceBindingsV1 {
            schema_version: SOURCE_BINDINGS_SCHEMA_VERSION,
            plan_id: plan.plan_id.clone(),
            stamps,
        };
        // Reported against the inventory as it stands BEFORE this record is published, so a
        // recompile of the same checkpoint never reports itself as its own duplicate.
        let duplicate_checkpoint_ids = self.duplicates_of_plan(&plan, &checkpoint_id)?;

        self.persist_plan(&plan)?;
        self.persist_bindings(&bindings)?;
        self.upsert_record(record.clone())?;
        Ok(CompiledCheckpointV1 {
            checkpoint_id,
            record,
            plan,
            duplicate_checkpoint_ids,
        })
    }

    /// Same bytes and execution semantics, regardless of provenance-only declarations. Read
    /// immutable plans rather than changing inventory digests or rewriting historical identities.
    pub fn duplicates_of_plan(
        &self,
        plan: &ImportPlanV1,
        exclude_checkpoint_id: &str,
    ) -> Result<Vec<String>, CheckpointPlanError> {
        let digest = plan.duplicate_equivalence_digest()?;
        let mut duplicates = Vec::new();
        for record in self.inventory()?.records {
            if record.checkpoint_id == exclude_checkpoint_id {
                continue;
            }
            // Duplicate reporting is advisory, not load admission. An unavailable or tampered
            // unrelated plan is not evidence of equivalence and must not block a new import.
            let Ok(candidate) = self.plan(&record.checkpoint_id, &record.plan.plan_id) else {
                continue;
            };
            if record.validate_loaded_plan(&candidate).is_err() {
                continue;
            }
            if candidate.duplicate_equivalence_digest()? == digest {
                duplicates.push(record.checkpoint_id);
            }
        }
        Ok(duplicates)
    }

    /// Every persisted checkpoint other than `exclude_checkpoint_id` whose plan carries
    /// `semantic_digest`: the same bytes already known to the store under different ownership or in
    /// a different place. In checkpoint-id order, so the report is stable.
    pub fn duplicates_of(
        &self,
        semantic_digest: &str,
        exclude_checkpoint_id: &str,
    ) -> Result<Vec<String>, CheckpointPlanError> {
        Ok(self
            .inventory()?
            .records
            .into_iter()
            .filter(|record| {
                record.checkpoint_id != exclude_checkpoint_id
                    && record.summary.semantic_digest == semantic_digest
            })
            .map(|record| record.checkpoint_id)
            .collect())
    }

    fn layer_path(
        &self,
        checkpoint_id: &str,
        root_path: &Path,
        layer: &ImportLayerV1,
    ) -> Result<PathBuf, CheckpointPlanError> {
        let relative = match &layer.source {
            SourceLocatorV1::Linked { relative_path, .. }
            | SourceLocatorV1::Managed { relative_path, .. } => relative_path,
        };
        confined_root_join(checkpoint_id, root_path, relative)
    }

    fn persist_plan(&self, plan: &ImportPlanV1) -> Result<(), CheckpointPlanError> {
        let mut payload = plan.canonical_json()?.into_bytes();
        payload.push(b'\n');
        self.write_atomic(&self.plan_path(&plan.plan_id)?, &payload)
    }

    fn persist_bindings(&self, bindings: &SourceBindingsV1) -> Result<(), CheckpointPlanError> {
        let mut payload =
            serde_json::to_vec_pretty(bindings).map_err(|error| CheckpointPlanError::Corrupt {
                what: "source bindings".to_owned(),
                message: error.to_string(),
            })?;
        payload.push(b'\n');
        self.write_atomic(&self.bindings_path(&bindings.plan_id)?, &payload)
    }

    pub fn inventory(&self) -> Result<CheckpointInventoryV1, CheckpointPlanError> {
        match self.read_json::<CheckpointInventoryV1>(&self.inventory_path(), INVENTORY_FILE)? {
            Some(inventory) => Ok(inventory),
            None => Ok(CheckpointInventoryV1::new(Vec::new())?),
        }
    }

    fn save_inventory(&self, inventory: &CheckpointInventoryV1) -> Result<(), CheckpointPlanError> {
        let mut payload = inventory.canonical_json()?.into_bytes();
        payload.push(b'\n');
        self.write_atomic(&self.inventory_path(), &payload)
    }

    fn upsert_record(&self, record: CheckpointCatalogRecordV1) -> Result<(), CheckpointPlanError> {
        let _guard = self.lock_store()?;
        let inventory = self.inventory()?;
        let mut records = Vec::with_capacity(inventory.records.len() + 1);
        let mut superseded_plan = None;
        for existing in inventory.records {
            if existing.checkpoint_id == record.checkpoint_id {
                if existing.plan.plan_id != record.plan.plan_id {
                    superseded_plan = Some(existing.plan.plan_id.clone());
                }
            } else {
                records.push(existing);
            }
        }
        records.push(record);
        self.save_inventory(&CheckpointInventoryV1::new(records)?)?;
        // A re-compile of the same checkpoint replaces its previous plan; drop the orphaned
        // documents so the store never accumulates plans nothing references.
        if let Some(plan_id) = superseded_plan {
            self.remove_plan_documents(&plan_id)?;
        }
        Ok(())
    }

    fn remove_plan_documents(&self, plan_id: &str) -> Result<(), CheckpointPlanError> {
        for path in [self.plan_path(plan_id)?, self.bindings_path(plan_id)?] {
            match fs::remove_file(&path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(io_error(&path, error)),
            }
        }
        Ok(())
    }

    /// Remove a checkpoint's record, plan, and bindings. Never touches the linked source.
    pub fn invalidate(&self, checkpoint_id: &str) -> Result<bool, CheckpointPlanError> {
        let _source = self.lock_source_for_removal(checkpoint_id)?;
        self.invalidate_unleased(checkpoint_id)
    }

    fn invalidate_unleased(&self, checkpoint_id: &str) -> Result<bool, CheckpointPlanError> {
        let _guard = self.lock_store()?;
        let inventory = self.inventory()?;
        let Some(record) = inventory
            .records
            .iter()
            .find(|record| record.checkpoint_id == checkpoint_id)
            .cloned()
        else {
            return Ok(false);
        };
        let remaining: Vec<CheckpointCatalogRecordV1> = inventory
            .records
            .into_iter()
            .filter(|existing| existing.checkpoint_id != checkpoint_id)
            .collect();
        self.save_inventory(&CheckpointInventoryV1::new(remaining)?)?;
        self.remove_plan_documents(&record.plan.plan_id)?;
        Ok(true)
    }

    // ---- resolve --------------------------------------------------------------------------

    pub fn record(
        &self,
        checkpoint_id: &str,
    ) -> Result<CheckpointCatalogRecordV1, CheckpointPlanError> {
        self.inventory()?
            .records
            .into_iter()
            .find(|record| record.checkpoint_id == checkpoint_id)
            .ok_or_else(|| CheckpointPlanError::UnknownCheckpoint {
                checkpoint_id: checkpoint_id.to_owned(),
            })
    }

    pub fn plan(
        &self,
        checkpoint_id: &str,
        plan_id: &str,
    ) -> Result<ImportPlanV1, CheckpointPlanError> {
        self.read_json::<ImportPlanV1>(&self.plan_path(plan_id)?, "import plan")?
            .ok_or_else(|| CheckpointPlanError::MissingPlan {
                checkpoint_id: checkpoint_id.to_owned(),
                plan_id: plan_id.to_owned(),
            })
    }

    /// Load and verify a persisted checkpoint for loading: record ↔ plan agreement, every root
    /// approved and present, every layer present and byte-identical to the compiled plan.
    pub fn resolve(
        &self,
        checkpoint_id: &str,
    ) -> Result<ResolvedCheckpointV1, CheckpointPlanError> {
        self.resolve_with_check_and_verification(checkpoint_id, &|| Ok(()), |_| {})
    }

    /// Resolve the same immutable plan, cooperatively stopping between bounded hash reads.
    /// An interrupted digest never refreshes a persisted source stamp.
    pub fn resolve_with_check(
        &self,
        checkpoint_id: &str,
        check: &dyn Fn() -> std::io::Result<()>,
    ) -> Result<ResolvedCheckpointV1, CheckpointPlanError> {
        self.resolve_with_check_and_verification(checkpoint_id, check, |_| {})
    }

    /// Observe actual content verification. `Some(path)` brackets a hash read and `None`
    /// ends it, including failed reads. Trusted source stamps emit no verification events.
    pub fn resolve_with_verification(
        &self,
        checkpoint_id: &str,
        observe: impl FnMut(Option<&Path>),
    ) -> Result<ResolvedCheckpointV1, CheckpointPlanError> {
        self.resolve_with_check_and_verification(checkpoint_id, &|| Ok(()), observe)
    }

    /// [`Self::resolve`] that reads a layer's bytes only when `may_hash(path)` allows it.
    ///
    /// A layer whose persisted stamp is trusted resolves without being read, exactly as in
    /// [`Self::resolve`]. A layer that would have to be hashed and that `may_hash` refuses ends the
    /// resolve with an `Interrupted` I/O error before a single byte is read, refreshing nothing.
    /// A source inventory uses this to advertise only what is already verified (`|_| false`), or
    /// to verify only the files an on-demand source proof names.
    pub fn resolve_hashing_only(
        &self,
        checkpoint_id: &str,
        may_hash: &dyn Fn(&Path) -> bool,
    ) -> Result<ResolvedCheckpointV1, CheckpointPlanError> {
        let refused = std::cell::Cell::new(false);
        self.resolve_with_check_and_verification(
            checkpoint_id,
            &|| {
                if refused.get() {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::Interrupted,
                        "hashing this checkpoint layer is not permitted",
                    ))
                } else {
                    Ok(())
                }
            },
            // `Some(path)` brackets the start of a hash, `None` its end.
            |path| refused.set(path.is_some_and(|path| !may_hash(path))),
        )
    }

    /// Both: the cooperative `check` between bounded hash reads, and the `observe` brackets
    /// around each actual content verification.
    pub fn resolve_with_check_and_verification(
        &self,
        checkpoint_id: &str,
        check: &dyn Fn() -> std::io::Result<()>,
        mut observe: impl FnMut(Option<&Path>),
    ) -> Result<ResolvedCheckpointV1, CheckpointPlanError> {
        check().map_err(|error| io_error(&self.root, error))?;
        let record = self.record(checkpoint_id)?;
        let plan = self.plan(checkpoint_id, &record.plan.plan_id)?;
        record
            .validate_loaded_plan(&plan)
            .map_err(|error| CheckpointPlanError::PlanTampered {
                checkpoint_id: checkpoint_id.to_owned(),
                reason: error.to_string(),
            })?;
        let mut bindings = self
            .read_json::<SourceBindingsV1>(&self.bindings_path(&plan.plan_id)?, "source bindings")?
            .unwrap_or_else(|| SourceBindingsV1 {
                schema_version: SOURCE_BINDINGS_SCHEMA_VERSION,
                plan_id: plan.plan_id.clone(),
                stamps: BTreeMap::new(),
            });
        if bindings.plan_id != plan.plan_id {
            return Err(CheckpointPlanError::PlanTampered {
                checkpoint_id: checkpoint_id.to_owned(),
                reason: format!(
                    "source bindings belong to plan {:?}, not {:?}",
                    bindings.plan_id, plan.plan_id
                ),
            });
        }

        // A bindings document written by a different stamp shape cannot be reasoned about: v1
        // stamps carry no observation time at all, so nothing in them can be dated against the
        // racy-index rule. Read it, trust none of it, and rewrite it at the current version.
        let bindings_are_current = bindings.schema_version == SOURCE_BINDINGS_SCHEMA_VERSION;
        let mut layers = Vec::with_capacity(plan.layers.len());
        let mut refreshed = !bindings_are_current;
        bindings.schema_version = SOURCE_BINDINGS_SCHEMA_VERSION;
        for (index, layer) in plan.layers.iter().enumerate() {
            check().map_err(|error| io_error(&self.root, error))?;
            // The root a layer's relative path is joined onto is chosen by the LOCATOR, never by
            // the caller: a linked layer resolves under its approved library root, a managed layer
            // under its own SceneWorks-owned install directory. A managed layer naming an install
            // other than the checkpoint's own would resolve one install's plan against another
            // install's bytes, so it refuses rather than reading them.
            let (root_path, relative_path, fingerprint) = match &layer.source {
                SourceLocatorV1::Linked {
                    root_id,
                    relative_path,
                    fingerprint,
                    ..
                } => (self.resolve_root(root_id)?, relative_path, fingerprint),
                SourceLocatorV1::Managed {
                    install_id,
                    relative_path,
                    sha256,
                    ..
                } => {
                    if managed_install_id(checkpoint_id) != Some(install_id.as_str()) {
                        return Err(CheckpointPlanError::UnsupportedLocator {
                            checkpoint_id: checkpoint_id.to_owned(),
                            layer_id: layer.layer_id.clone(),
                            kind: "foreign-install managed",
                        });
                    }
                    (self.resolve_install(install_id)?, relative_path, sha256)
                }
            };
            let path = confined_root_join(checkpoint_id, &root_path, relative_path)?;
            let checking = gen_core::LoadActivityContext::capture().file(
                gen_core::LoadActivityPhase::Checking,
                &path,
                None,
            );
            checking.checked(index, Some(plan.layers.len()));
            let current = match SourceStampV1::of(&path, self.clock) {
                Ok(stamp) => stamp,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    return Err(CheckpointPlanError::SourceMissing {
                        checkpoint_id: checkpoint_id.to_owned(),
                        relative_path: relative_path.clone(),
                        path,
                    })
                }
                Err(error) => return Err(io_error(&path, error)),
            };
            if !path.is_file() {
                return Err(CheckpointPlanError::SourceMissing {
                    checkpoint_id: checkpoint_id.to_owned(),
                    relative_path: relative_path.clone(),
                    path,
                });
            }
            // A persisted stamp skips the hash only when it names this same entry AND is old
            // enough to be evidence about it. A stamp captured within one timestamp tick of the
            // file's mtime is not: on a platform whose change key is no finer than the clock, a
            // same-size rewrite inside that tick leaves the stamp identical, and trusting it here
            // would hand a loader bytes nothing ever hashed.
            let trusted = bindings_are_current
                && bindings
                    .stamps
                    .get(&layer.layer_id)
                    .is_some_and(|stamp| stamp.identifies_same_entry(&current) && !stamp.is_racy());
            let rehashed = !trusted;
            if rehashed {
                // A new entry (touched, re-copied, relinked) or a stamp still inside its racy
                // window: hash the bytes and re-observe. `current` was sampled above, before the
                // hash below reads the bytes, so the refreshed stamp cannot bless a replacement
                // that landed between the two — the hash reads the replacement and refuses on the
                // digest. The refreshed observation is later than the one it replaces, so a file
                // that stops changing leaves the racy window after one tick and stays cheap.
                observe(Some(&path));
                let verified_stamp = verify_source_and_capture_stamp(
                    checkpoint_id,
                    relative_path,
                    &path,
                    fingerprint,
                    current,
                    || {},
                    check,
                );
                observe(None);
                let verified_stamp = verified_stamp?;
                bindings
                    .stamps
                    .insert(layer.layer_id.clone(), verified_stamp);
                refreshed = true;
            }
            // API admission and worker claims use this same digest under a canonical path.
            // Reuse the verification this plan just resolved instead of hashing its layers again.
            if let (Some(stamp), Ok(digest)) = (
                bindings.stamps.get(&layer.layer_id),
                layer.source.content_digest(),
            ) {
                let digest = format!("sha256:{}", digest.trim_start_matches("sha256:"));
                let _ = self
                    .verified_sources
                    .record_verified_stamp(&path, &digest, stamp);
            }
            checking.checked(index + 1, Some(plan.layers.len()));
            layers.push(ResolvedLayerV1 {
                layer: layer.clone(),
                path,
                rehashed,
            });
        }
        check().map_err(|error| io_error(&self.root, error))?;
        if refreshed {
            self.persist_bindings(&bindings)?;
        }
        check().map_err(|error| io_error(&self.root, error))?;
        Ok(ResolvedCheckpointV1 {
            checkpoint_id: checkpoint_id.to_owned(),
            record,
            plan,
            layers,
        })
    }

    /// Publish the source digests and stamps that a compiled checkpoint just verified into the
    /// host's [`crate::verified_source_cache::VerifiedSourceCache`], so the first job using the
    /// imported checkpoint does not hash its files again. Best-effort; never fails an import.
    pub fn record_compiled_verified_sources(&self, compiled: &CompiledCheckpointV1) {
        let Ok(bindings_path) = self.bindings_path(&compiled.plan.plan_id) else {
            return;
        };
        let Ok(Some(bindings)) =
            self.read_json::<SourceBindingsV1>(&bindings_path, "source bindings")
        else {
            return;
        };
        if bindings.plan_id != compiled.plan.plan_id
            || bindings.schema_version != SOURCE_BINDINGS_SCHEMA_VERSION
        {
            return;
        }
        for layer in &compiled.plan.layers {
            let Ok(digest) = layer.source.content_digest() else {
                continue;
            };
            let Some(stamp) = bindings.stamps.get(&layer.layer_id) else {
                continue;
            };
            let path = match &layer.source {
                SourceLocatorV1::Linked {
                    root_id,
                    relative_path,
                    ..
                } => self.resolve_root(root_id).and_then(|root| {
                    confined_root_join(&compiled.checkpoint_id, &root, relative_path)
                }),
                SourceLocatorV1::Managed {
                    install_id,
                    relative_path,
                    ..
                } => self.resolve_install(install_id).and_then(|root| {
                    confined_root_join(&compiled.checkpoint_id, &root, relative_path)
                }),
            };
            if let Ok(path) = path {
                let digest = format!("sha256:{}", digest.trim_start_matches("sha256:"));
                let _ = self
                    .verified_sources
                    .record_verified_stamp(&path, &digest, stamp);
            }
        }
    }

    /// Bind the digest this store already proved for one resolved layer to the layer file's load
    /// identity, so a native load seal can redeem it instead of reading the whole source again.
    ///
    /// The import hashed every layer and persisted a stamp beside the digest; resolve trusts that
    /// stamp only while it names the same entry and is not racy. This applies the SAME predicate,
    /// but AFTER capturing the seal identity: a change landing before the capture fails the stamp
    /// comparison here, and one landing after it fails the seal's own identity comparison when the
    /// attestation is redeemed, so the digest can never be carried onto bytes it does not describe.
    /// `None` whenever anything cannot be shown unchanged; the caller then pins by reading.
    pub fn attest_resolved_layer(
        &self,
        resolved: &ResolvedCheckpointV1,
        layer: &ResolvedLayerV1,
    ) -> Option<gen_core::ArtifactDigestAttestation> {
        let digest =
            crate::hashing::sha256_digest_from_hex(layer.layer.source.content_digest().ok()?)?;
        let attestation = gen_core::ArtifactDigestAttestation::capture(&layer.path, digest).ok()?;
        let bindings = self
            .read_json::<SourceBindingsV1>(
                &self.bindings_path(&resolved.plan.plan_id).ok()?,
                "source bindings",
            )
            .ok()??;
        if bindings.schema_version != SOURCE_BINDINGS_SCHEMA_VERSION
            || bindings.plan_id != resolved.plan.plan_id
        {
            return None;
        }
        let stamp = bindings.stamps.get(&layer.layer.layer_id)?;
        let current = SourceStampV1::of(&layer.path, self.clock).ok()?;
        (stamp.identifies_same_entry(&current) && !stamp.is_racy()).then_some(attestation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_hash_cancellation_interrupts_bounded_reads_and_retry_hashes_complete_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("source.safetensors");
        let bytes = vec![17u8; HASH_BUFFER_BYTES * 3 + 19];
        fs::write(&path, &bytes).unwrap();
        let calls = std::cell::Cell::new(0usize);
        let error = source_file_sha256_with_check(&path, &|| {
            calls.set(calls.get() + 1);
            if calls.get() == 4 {
                Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "cancel hash",
                ))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::Interrupted);
        assert_eq!(
            calls.get(),
            4,
            "stop within the second bounded read, not at EOF"
        );
        assert_eq!(
            source_file_sha256_with_check(&path, &|| Ok(())).unwrap(),
            format!("{:x}", Sha256::digest(&bytes))
        );
        assert_eq!(
            fs::read(&path).unwrap(),
            bytes,
            "hashing never changes a linked original"
        );
    }

    #[test]
    fn source_hash_checks_cancellation_before_any_source_or_memo_lookup() {
        let error = source_file_sha256_with_check(Path::new("absent-source"), &|| {
            Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "cancel before metadata",
            ))
        })
        .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::Interrupted);
    }

    /// Hash `path`, running `change` before the stamp that closes each of the first `times` reads:
    /// the latest a change can land and still fall inside that read. Returns the reads it took.
    fn hash_while(
        path: &Path,
        times: usize,
        change: impl Fn(usize),
    ) -> (std::io::Result<String>, usize) {
        let reads = std::cell::Cell::new(0);
        let before = SourceStampV1::of(path, StoreClockV1::SYSTEM).unwrap();
        let stamp = || {
            reads.set(reads.get() + 1);
            if reads.get() <= times {
                // Past one timestamp tick, so the change is certain to move the change time.
                std::thread::sleep(std::time::Duration::from_millis(30));
                change(reads.get());
            }
            SourceStampV1::of(path, StoreClockV1::SYSTEM)
        };
        let result = hash_stationary_source(path, before, &stamp, &|| Ok(()));
        (result.map(|(digest, _)| digest), reads.get())
    }

    /// Another worker hard-linking the blob (the Windows snapshot repair) moves its change time
    /// and nothing else: the hash is taken again instead of failing the job.
    #[test]
    fn a_hard_link_added_while_hashing_reads_the_source_again() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("blob");
        let bytes = vec![23u8; HASH_BUFFER_BYTES * 3 + 19];
        fs::write(&path, &bytes).unwrap();
        let link = |read: usize| {
            fs::hard_link(&path, temp.path().join(format!("entry-{read}"))).unwrap();
        };
        let (digest, reads) = hash_while(&path, 1, link);
        assert_eq!(digest.unwrap(), format!("{:x}", Sha256::digest(&bytes)));
        assert_eq!(reads, 2);
    }

    /// The reads are bounded: a file whose metadata never settles is still refused.
    #[test]
    fn a_source_whose_metadata_never_settles_is_refused() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("blob");
        fs::write(&path, vec![23u8; HASH_BUFFER_BYTES * 3]).unwrap();
        let (digest, reads) = hash_while(&path, usize::MAX, |read| {
            fs::hard_link(&path, temp.path().join(format!("entry-{read}"))).unwrap();
        });
        assert!(digest
            .unwrap_err()
            .to_string()
            .contains("source changed while hashing"));
        assert_eq!(reads, STATIONARY_HASH_ATTEMPTS);
    }

    /// A same-size rewrite that restores the modified time looks like a new hard link to every
    /// other stamp field. The digest must be the new bytes', never a mix or the old ones'.
    #[test]
    fn a_rewrite_that_restores_the_modified_time_is_hashed_as_its_new_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("blob");
        fs::write(&path, vec![23u8; HASH_BUFFER_BYTES * 3]).unwrap();
        let replacement = vec![42u8; HASH_BUFFER_BYTES * 3];
        let (digest, reads) = hash_while(&path, 1, |_| {
            let modified = fs::metadata(&path).unwrap().modified().unwrap();
            fs::write(&path, &replacement).unwrap();
            let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.set_modified(modified).unwrap();
        });
        assert_eq!(
            digest.unwrap(),
            format!("{:x}", Sha256::digest(&replacement))
        );
        assert_eq!(reads, 2);
    }

    /// Any change beyond the change time is a different source: refused without another read.
    #[test]
    fn a_source_rewritten_while_hashing_is_refused_at_once() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("blob");
        fs::write(&path, vec![23u8; HASH_BUFFER_BYTES * 3]).unwrap();
        let (digest, reads) = hash_while(&path, 1, |_| {
            let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(60))
                .unwrap();
        });
        assert!(digest.is_err());
        assert_eq!(reads, 1);
    }

    #[test]
    fn shared_checkpoint_hash_reports_actual_bytes_and_clears_on_completion() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("checkpoint.bin");
        std::fs::write(&file, [7; 129]).unwrap();
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed = events.clone();
        let _observer = gen_core::LoadActivityObserver::new(move |activity| {
            observed.lock().unwrap().push(activity);
        });
        source_file_sha256_with_check(&file, &|| Ok(())).unwrap();
        let events = events.lock().unwrap();
        let reports: Vec<_> = events.iter().flatten().collect();
        assert!(reports
            .iter()
            .all(|event| event.phase == gen_core::LoadActivityPhase::Verifying));
        assert_eq!(reports.last().unwrap().bytes_read, 129);
        assert_eq!(reports.last().unwrap().total_bytes, Some(129));
        assert!(events.last().unwrap().is_none());
    }

    /// A released store lock must be free IMMEDIATELY, even while a descriptor this process handed
    /// to a child still references the same open file description. `flock(2)` locks live on the
    /// open file description, so a close-only release only takes effect once every such reference
    /// is gone; `inherited_descriptor` reproduces that sharing without a child process, so the
    /// interleaving is injected rather than waited for. Before sc-22738 the next mutator blocked
    /// behind an already-released lock for as long as an unrelated `Command` sat between `fork`
    /// and `exec`.
    #[test]
    fn a_released_store_lock_is_free_even_while_an_inherited_descriptor_survives() {
        let temporary = tempfile::tempdir().expect("temp directory");
        let store = CheckpointPlanStore::open(temporary.path());

        let guard = store.lock_store().expect("store lock acquires");
        let inherited = guard.inherited_descriptor().expect("descriptor duplicates");
        drop(guard);

        let lock_file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(store.store_lock_path())
            .expect("store lock file opens");
        assert!(
            FileLock::try_exclusive(lock_file).is_ok(),
            "a store lock released by its owner must not stay held by an inherited descriptor"
        );
        drop(inherited);
    }
}
