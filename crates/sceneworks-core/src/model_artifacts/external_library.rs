//! Durable identity and live availability for an operator-owned model source library.
//!
//! Download receipts describe immutable model installs. This module deliberately keeps the
//! physical library binding in a separate app-owned ledger so a disconnected scan cannot erase or
//! rewrite installation provenance. Runtime admission carries a serialized [`ModelResolution`],
//! but workers always re-probe its exact path and physical identity before constructing a loader.

use super::{ArtifactLocation, ResolvedModelArtifact};
use crate::file_lock::FileLock;
use crate::hf_home::safe_repo_dir_name;
use crate::store_util::{atomic_write, random_hex};
use serde::{Deserialize, Serialize};
use std::fs::File;
#[cfg(windows)]
use std::fs::OpenOptions;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const EXTERNAL_LIBRARY_CONTRACT_VERSION: u32 = 1;
pub const EXTERNAL_LIBRARY_UNAVAILABLE_CODE: &str = "external_model_library_unavailable";
const LEDGER_FILE: &str = ".sceneworks-external-library-state.json";
const LEDGER_LOCK: &str = ".sceneworks-external-library-state.lock";
/// The durable download receipt written per managed model directory. Read here (never written) so
/// relocation judges the same install evidence `resolve_model_availability` does.
const DOWNLOAD_RECEIPT_FILE: &str = ".sceneworks-download-complete.json";
const VALIDATED_CLOSURES_FILE: &str = ".sceneworks-external-library-closures.json";
const SESSION_DIR: &str = ".sceneworks-external-source-sessions";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalLibraryError(pub String);

impl std::fmt::Display for ExternalLibraryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for ExternalLibraryError {}

impl From<std::io::Error> for ExternalLibraryError {
    fn from(error: std::io::Error) -> Self {
        Self(error.to_string())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelAvailability {
    LocalReady,
    ExternalReady,
    InstalledExternalUnavailable,
    Incomplete,
    Missing,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalLibraryProbeStatus {
    Available,
    Unavailable,
    IdentityMismatch,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExternalLibraryPhysicalIdentity {
    /// Stable native volume identity. On macOS this is the full volume UUID rather than a
    /// mount-session device number, so unplugging and reconnecting the expected disk preserves the
    /// binding while mounting a different disk at the same path fails closed.
    pub volume_id: String,
    pub directory_id: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExternalLibraryBinding {
    pub schema_version: u32,
    pub configured_path: PathBuf,
    pub canonical_path: PathBuf,
    pub physical_identity: ExternalLibraryPhysicalIdentity,
    pub bound_at: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExternalArtifactRequirement {
    pub repository: String,
    /// Immutable snapshot revision when the receipt carries one. Legacy receipts may leave this
    /// unset; adoption then requires exactly one snapshot to satisfy the full recorded file set.
    pub revision: Option<String>,
    pub variant: String,
    pub files: Vec<PathBuf>,
    /// Exactly one requirement in a runtime closure identifies the selected primary artifact.
    /// Co-requisites may share repository/variant/file shapes, so callers must not infer this role.
    pub is_primary: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ValidatedExternalClosures {
    schema_version: u32,
    closures: Vec<Vec<ExternalArtifactRequirement>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExternalLibraryProbe {
    pub status: ExternalLibraryProbeStatus,
    pub observed_path: Option<PathBuf>,
    pub observed_identity: Option<ExternalLibraryPhysicalIdentity>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelResolution {
    pub schema_version: u32,
    pub availability: ModelAvailability,
    pub configured_library_path: PathBuf,
    pub expected_library: Option<ExternalLibraryBinding>,
    pub requirements: Vec<ExternalArtifactRequirement>,
    pub local_artifact: Option<ResolvedModelArtifact>,
    /// The configured library root is a readable directory RIGHT NOW, while the model still reads
    /// unavailable (sc-19709). That is the "present but the recorded identity disagrees" case — a
    /// different volume mounted where the library used to be, or a binding that predates a move —
    /// and it is not fixed by reconnecting anything, so the prompt leads with relocation instead.
    ///
    /// `serde(default)` keeps resolutions stamped into jobs before this field readable.
    #[serde(default)]
    pub library_present: bool,
}

impl ModelResolution {
    pub fn external_ready(
        configured_library_path: PathBuf,
        expected_library: ExternalLibraryBinding,
        requirements: Vec<ExternalArtifactRequirement>,
    ) -> Result<Self, ExternalLibraryError> {
        validate_requirements_shape(&requirements)?;
        Ok(Self {
            schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
            availability: ModelAvailability::ExternalReady,
            configured_library_path,
            expected_library: Some(expected_library),
            requirements,
            local_artifact: None,
            library_present: false,
        })
    }

    pub fn unavailable(
        configured_library_path: PathBuf,
        expected_library: Option<ExternalLibraryBinding>,
        requirements: Vec<ExternalArtifactRequirement>,
    ) -> Self {
        Self {
            schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
            availability: ModelAvailability::InstalledExternalUnavailable,
            configured_library_path,
            expected_library,
            requirements,
            local_artifact: None,
            library_present: false,
        }
    }

    pub fn not_ready(
        availability: ModelAvailability,
        configured_library_path: PathBuf,
        requirements: Vec<ExternalArtifactRequirement>,
    ) -> Result<Self, ExternalLibraryError> {
        if !matches!(
            availability,
            ModelAvailability::Incomplete | ModelAvailability::Missing
        ) {
            return Err(ExternalLibraryError(
                "not-ready resolution must be incomplete or missing".to_owned(),
            ));
        }
        Ok(Self {
            schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
            availability,
            configured_library_path,
            expected_library: None,
            requirements,
            local_artifact: None,
            library_present: false,
        })
    }

    /// Mark an unavailable resolution as one whose configured library root IS readable right now —
    /// the "present but the recorded identity disagrees" case, which reconnecting cannot fix.
    #[must_use]
    pub fn with_library_present(mut self, present: bool) -> Self {
        self.library_present = present;
        self
    }

    /// Paths and sizes, NOT a content re-read (sc-19712 F-3 residue).
    ///
    /// This constructor is rung 1 of [`resolve_model_availability`], so it runs on every job
    /// submission's preflight and every catalog row for a locally-cached model. Re-hashing the
    /// whole closure here left one full content pass on the submission path even after the cache
    /// scan itself was converted: measured at ~175 s for a 5.65 GB bundle, at a software-SHA rate
    /// that scales to roughly half an hour at the 64 GiB default budget.
    ///
    /// This availability check inspects identity, closure shape, confinement, presence and sizes.
    /// Publication verifies content before marking the bundle complete; runtime acquisition
    /// trusts that completed cache under a lease without repeating content verification.
    pub fn local_ready(artifact: ResolvedModelArtifact) -> Result<Self, ExternalLibraryError> {
        artifact
            .validate_paths_and_sizes()
            .map_err(|error| ExternalLibraryError(error.to_string()))?;
        if !matches!(&artifact.location, ArtifactLocation::ResolvedLocal { .. }) {
            return Err(ExternalLibraryError(
                "local-ready resolution must use the app-owned resolved tier".to_owned(),
            ));
        }
        Ok(Self {
            schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
            availability: ModelAvailability::LocalReady,
            configured_library_path: PathBuf::new(),
            expected_library: None,
            requirements: Vec::new(),
            local_artifact: Some(artifact),
            library_present: false,
        })
    }

    pub fn validate(&self) -> Result<(), ExternalLibraryError> {
        if self.schema_version != EXTERNAL_LIBRARY_CONTRACT_VERSION {
            return Err(ExternalLibraryError(
                "unsupported external-library contract version".to_owned(),
            ));
        }
        match self.availability {
            ModelAvailability::LocalReady => {
                if !self.configured_library_path.as_os_str().is_empty()
                    || self.expected_library.is_some()
                    || !self.requirements.is_empty()
                {
                    return Err(ExternalLibraryError(
                        "local-ready resolution contains external source state".to_owned(),
                    ));
                }
                let artifact = self.local_artifact.as_ref().ok_or_else(|| {
                    ExternalLibraryError("local-ready resolution has no artifact".into())
                })?;
                if !matches!(&artifact.location, ArtifactLocation::ResolvedLocal { .. }) {
                    return Err(ExternalLibraryError(
                        "local-ready resolution must use the app-owned resolved tier".to_owned(),
                    ));
                }
                // Paths and sizes, for the same reason [`Self::local_ready`] uses them: this
                // re-validates an availability answer (`probe_resolution` is a read-only probe),
                // and re-reading the closure here would put the whole artifact's bytes behind it.
                artifact
                    .validate_paths_and_sizes()
                    .map_err(|error| ExternalLibraryError(error.to_string()))
            }
            ModelAvailability::ExternalReady => {
                if self.local_artifact.is_some() {
                    return Err(ExternalLibraryError(
                        "external-ready resolution contains a local artifact".to_owned(),
                    ));
                }
                let binding = self.expected_library.as_ref().ok_or_else(|| {
                    ExternalLibraryError(
                        "external-ready resolution has no library binding".to_owned(),
                    )
                })?;
                if binding.schema_version != EXTERNAL_LIBRARY_CONTRACT_VERSION
                    || binding.configured_path != self.configured_library_path
                {
                    return Err(ExternalLibraryError(
                        "external-ready resolution does not match its library binding".to_owned(),
                    ));
                }
                validate_requirements_shape(&self.requirements)
            }
            ModelAvailability::InstalledExternalUnavailable => {
                if self.local_artifact.is_some() {
                    return Err(ExternalLibraryError(
                        "unavailable external resolution contains a local artifact".to_owned(),
                    ));
                }
                if let Some(binding) = &self.expected_library {
                    if binding.schema_version != EXTERNAL_LIBRARY_CONTRACT_VERSION
                        || binding.configured_path != self.configured_library_path
                    {
                        return Err(ExternalLibraryError(
                            "unavailable resolution does not match its library binding".to_owned(),
                        ));
                    }
                }
                if self.requirements.is_empty() {
                    Ok(())
                } else {
                    validate_requirements_shape(&self.requirements)
                }
            }
            ModelAvailability::Incomplete | ModelAvailability::Missing => {
                if self.expected_library.is_some() || self.local_artifact.is_some() {
                    return Err(ExternalLibraryError(
                        "not-ready resolution contains a ready artifact source".to_owned(),
                    ));
                }
                if self.requirements.is_empty() {
                    Ok(())
                } else {
                    validate_requirements_shape(&self.requirements)
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExternalLibraryBindingStore {
    models_dir: PathBuf,
}

impl ExternalLibraryBindingStore {
    pub fn new(data_dir: &Path) -> Result<Self, ExternalLibraryError> {
        let models_dir = data_dir.join("models");
        std::fs::create_dir_all(&models_dir)?;
        let metadata = std::fs::symlink_metadata(&models_dir)?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(ExternalLibraryError(
                "model directory is not a regular directory".to_owned(),
            ));
        }
        Ok(Self { models_dir })
    }

    pub fn load(&self) -> Result<Option<ExternalLibraryBinding>, ExternalLibraryError> {
        let _lock = self.lock_shared()?;
        self.read_unlocked()
    }

    /// Exact immutable closures that were previously validated on the bound physical library.
    /// This is a binding ledger, not an install receipt: it never changes receipt files and is used
    /// only to preserve typed installed identity while the source cannot be mounted.
    pub fn validated_closures(
        &self,
    ) -> Result<Vec<Vec<ExternalArtifactRequirement>>, ExternalLibraryError> {
        let _lock = self.lock_shared()?;
        self.read_validated_closures_unlocked()
    }

    pub fn probe_bound(
        &self,
        configured_path: &Path,
        binding: &ExternalLibraryBinding,
    ) -> ExternalLibraryProbe {
        probe_binding(configured_path, binding)
    }

    /// Bind a previously-unbound legacy library only after every exact receipt requirement is
    /// present. Existing bindings are never replaced: a new device at the same path stays unavailable.
    pub fn bind_or_probe_validated(
        &self,
        configured_path: &Path,
        requirements: &[ExternalArtifactRequirement],
    ) -> Result<(ExternalLibraryBinding, ExternalLibraryProbe), ExternalLibraryError> {
        validate_requirements_shape(requirements)?;
        let _lock = self.lock_exclusive()?;
        if let Some(binding) = self.read_unlocked()? {
            let probe = probe_binding(configured_path, &binding);
            if probe.status == ExternalLibraryProbeStatus::Available {
                // The library is reachable under a name the ledger does not record — the operator
                // configured the drive directly where the binding remembers the symlink, or vice
                // versa. Canonical path and volume identity already proved it is the SAME library,
                // so record the name in use. Nothing else about the binding changes (not the
                // canonical path, not the identity, not `bound_at`): this is the ledger catching up
                // with an alias, not a re-bind, and it keeps the `configured_path` invariant that
                // stamped resolutions and the worker's pre-loader guard check.
                let binding = self.realias_unlocked(binding, configured_path)?;
                validate_requirements_at_root(&binding.canonical_path, requirements)?;
                self.remember_validated_closure_unlocked(requirements)?;
                return Ok((binding, probe));
            }
            return Ok((binding, probe));
        }

        let configured_path = absolute_lexical(configured_path)?;
        let canonical_before = std::fs::canonicalize(&configured_path).map_err(|error| {
            ExternalLibraryError(format!(
                "configured external model library {} is unavailable: {error}",
                configured_path.display()
            ))
        })?;
        ensure_regular_directory(&canonical_before)?;
        let identity_before = physical_identity(&canonical_before)?;
        validate_requirements_at_root(&canonical_before, requirements)?;
        let canonical_after = std::fs::canonicalize(&configured_path)?;
        let identity_after = physical_identity(&canonical_after)?;
        if canonical_before != canonical_after || identity_before != identity_after {
            return Err(ExternalLibraryError(
                "external model library changed while it was being validated".to_owned(),
            ));
        }
        let binding = ExternalLibraryBinding {
            schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
            configured_path,
            canonical_path: canonical_before,
            physical_identity: identity_before,
            bound_at: now_seconds()?,
        };
        self.write_unlocked(&binding)?;
        self.remember_validated_closure_unlocked(requirements)?;
        Ok((
            binding.clone(),
            ExternalLibraryProbe {
                status: ExternalLibraryProbeStatus::Available,
                observed_path: Some(binding.canonical_path.clone()),
                observed_identity: Some(binding.physical_identity.clone()),
            },
        ))
    }

    /// Every closure this installation has DURABLE INSTALL EVIDENCE for — the exact union
    /// `resolve_model_availability` consults when it decides whether a disconnected library is
    /// "installed but unavailable": the validated-closure ledger AND the download receipts.
    ///
    /// Reading only the ledger is a fail-open: a receipt-backed install that predates the ledger
    /// (or was never validated on a bound library) contributes nothing, so an unrelated folder with
    /// a single `models--*` directory would validate vacuously and the binding would be overwritten
    /// onto the wrong volume. Both sources, always.
    fn installed_evidence_closures(
        &self,
    ) -> Result<Vec<Vec<ExternalArtifactRequirement>>, ExternalLibraryError> {
        let mut closures = self.read_validated_closures_unlocked()?;
        for requirement in receipt_installed_requirements(&self.models_dir) {
            let closure = vec![requirement];
            if !closures.contains(&closure) {
                closures.push(closure);
            }
        }
        Ok(closures)
    }

    /// Deliberate, user-driven relocation of the model source library (sc-19709).
    ///
    /// [`Self::bind_or_probe_validated`] never replaces a binding — that is what makes a different
    /// physical volume at the same path fail closed. Relocation is the one explicit escape hatch:
    /// the operator names a new library root, and the binding is replaced ONLY after that root
    /// physically carries every closure this install has evidence for. Download receipts and the
    /// validated-closure ledger are never touched, so relocation never redownloads anything and
    /// never loses installed state — it only re-points the durable identity at where the library
    /// now lives.
    ///
    /// It fails CLOSED for every installed model: a library missing any recorded install is refused.
    /// An installation with no install evidence at all has nothing to protect and nothing to check a
    /// candidate against, so it binds the chosen directory as-is (the Settings "change model
    /// library" path for a user who has not downloaded anything yet) — the same choice the first-run
    /// storage step makes, with the volume identity recorded so later installs are judged against it.
    pub fn relocate_binding(
        &self,
        library_root: &Path,
    ) -> Result<ExternalLibraryBinding, LibraryRelocationError> {
        let _lock = self
            .lock_exclusive()
            .map_err(LibraryRelocationError::Failed)?;
        let (canonical, identity) = self.check_relocation_unlocked(library_root)?;
        let binding = ExternalLibraryBinding {
            schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
            configured_path: absolute_lexical(library_root)
                .map_err(LibraryRelocationError::Failed)?,
            canonical_path: canonical,
            physical_identity: identity,
            bound_at: now_seconds().map_err(LibraryRelocationError::Failed)?,
        };
        self.write_unlocked(&binding)
            .map_err(LibraryRelocationError::Failed)?;
        Ok(binding)
    }

    /// Every check [`Self::relocate_binding`] makes, with nothing written.
    ///
    /// The client persists its own copy of the library location (the desktop shell's `HF_HOME`) and
    /// the server re-binds the identity ledger. Whichever of those two durable writes runs second
    /// can fail, and there is no compensating action for the FIRST one when the library it pointed
    /// at is the disconnected drive. Validating first moves every ordinary refusal ahead of both
    /// writes, so the only surviving failure window is an exceptional race — not a wrong folder.
    pub fn validate_relocation(&self, library_root: &Path) -> Result<(), LibraryRelocationError> {
        let _lock = self.lock_shared().map_err(LibraryRelocationError::Failed)?;
        self.check_relocation_unlocked(library_root).map(|_| ())
    }

    /// Whether this installation has any durable install evidence (validated closures or download
    /// receipts). Decides which relocation shape applies: with evidence, the candidate must be a
    /// library carrying every recorded model; without it, any directory is an acceptable fresh
    /// cache home.
    pub fn has_install_evidence(&self) -> Result<bool, ExternalLibraryError> {
        let _lock = self.lock_shared()?;
        Ok(!self.installed_evidence_closures()?.is_empty())
    }

    /// Deliberate, user-CONFIRMED replacement of the model source library: the library was wiped or
    /// replaced (a reformatted drive, a new disk at the same path) and only some of the recorded
    /// models are on it now.
    ///
    /// [`Self::relocate_binding`] refuses that library — it is missing installed models — and the
    /// identity probe refuses the old binding, so without this the operator has no way out. This is
    /// the explicit exit: it adopts the chosen root's physical identity and DEMOTES every recorded
    /// closure that root does not fully carry. Demotion is the honest state, not a loss: those bytes
    /// are not on the library any more, so the model resolves `Incomplete` (present library,
    /// unsatisfied closure) and its download path is reachable again instead of a dead-end prompt.
    ///
    /// What it writes, and what it never touches:
    /// * the binding ledger → the new root's canonical path and physical identity;
    /// * the validated-closure ledger → pruned to the closures the new root fully carries, so a
    ///   demoted receipt-less legacy closure stops claiming "installed" on this or any later library;
    /// * download receipts → NEVER written, for present and absent models alike. A receipt is
    ///   rewritten by the next download of that model; until then an absent model's receipt only
    ///   makes a later STRICT relocation stricter (it is listed again for the same confirmation),
    ///   never more permissive.
    ///
    /// Only two authorities ever reach this, and neither is a passive read:
    /// [`bind_or_probe_validated`](Self::bind_or_probe_validated) and availability resolution still
    /// never replace a binding. The operator either confirmed it after seeing
    /// [`Self::validate_replacement`]'s list of models that will need re-downloading, or SceneWorks
    /// itself just completed a download into the bound location
    /// ([`Self::rebind_after_completed_download`]). No layout is required — an emptied library is
    /// exactly the case being recovered.
    pub fn replace_binding(
        &self,
        library_root: &Path,
    ) -> Result<(ExternalLibraryBinding, LibraryReplacementPlan), LibraryRelocationError> {
        let _lock = self
            .lock_exclusive()
            .map_err(LibraryRelocationError::Failed)?;
        self.replace_binding_unlocked(library_root, None)
    }

    /// [`Self::replace_binding`], only if the plan computed under the exclusive lock is EXACTLY
    /// the one the operator approved — the same models kept, the same models demoted, on the same
    /// physical directory. If the library changed while the confirmation was open (the drive was
    /// swapped again, a download landed), it refuses with
    /// [`LibraryRelocationRejection::ReplacementPlanChanged`] carrying the new plan, so the
    /// operator re-confirms instead of authorising a replacement they were never shown.
    pub fn replace_binding_approved(
        &self,
        library_root: &Path,
        approved: &LibraryReplacementPlan,
    ) -> Result<(ExternalLibraryBinding, LibraryReplacementPlan), LibraryRelocationError> {
        let _lock = self
            .lock_exclusive()
            .map_err(LibraryRelocationError::Failed)?;
        self.replace_binding_unlocked(library_root, Some(approved))
    }

    /// A SceneWorks download of `downloaded` into `library_root` just completed. If the binding
    /// records this SAME location but a different physical directory now occupies it — the drive
    /// was reformatted or replaced, and the user is re-downloading into it — the completed download
    /// is the proof the binding was missing: SceneWorks itself just wrote that model onto the volume
    /// now at the user's configured library. Re-bind to it, demoting every recorded install no
    /// longer on it, exactly as a confirmed [`Self::replace_binding`] would.
    ///
    /// Returns the applied plan, or `None` when there was nothing to do. Deliberately narrow:
    /// * no binding yet → `None` (the first resolution binds, as it always has);
    /// * the bound library is available, disconnected or unreadable → `None`;
    /// * the bound library is a DIFFERENT location → `None`: moving the library is an explicit
    ///   relocation (it also rewrites the shell's `HF_HOME` and needs a restart), never a download
    ///   side effect;
    /// * the downloaded closure does not validate at the root → `None`: only bytes that are really
    ///   there count as proof.
    pub fn rebind_after_completed_download(
        &self,
        library_root: &Path,
        downloaded: &[ExternalArtifactRequirement],
    ) -> Result<Option<LibraryReplacementPlan>, ExternalLibraryError> {
        let _lock = self.lock_exclusive()?;
        let Some(binding) = self.read_unlocked()? else {
            return Ok(None);
        };
        if probe_binding(library_root, &binding).status
            != ExternalLibraryProbeStatus::IdentityMismatch
        {
            return Ok(None);
        }
        let configured = absolute_lexical(library_root)?;
        let canonical = std::fs::canonicalize(library_root)?;
        if configured != binding.configured_path && canonical != binding.canonical_path {
            return Ok(None);
        }
        if validate_requirements_at_root(&canonical, downloaded).is_err() {
            return Ok(None);
        }
        let (_, plan) = self
            .replace_binding_unlocked(library_root, None)
            .map_err(|error| match error {
                LibraryRelocationError::Failed(error) => error,
                LibraryRelocationError::Rejected(rejection) => {
                    ExternalLibraryError(format!("library re-bind refused: {rejection:?}"))
                }
            })?;
        self.remember_validated_closure_unlocked(downloaded)?;
        Ok(Some(plan))
    }

    fn replace_binding_unlocked(
        &self,
        library_root: &Path,
        approved: Option<&LibraryReplacementPlan>,
    ) -> Result<(ExternalLibraryBinding, LibraryReplacementPlan), LibraryRelocationError> {
        let checked = self.check_replacement_unlocked(library_root, approved)?;
        let binding = ExternalLibraryBinding {
            schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
            configured_path: absolute_lexical(library_root)
                .map_err(LibraryRelocationError::Failed)?,
            canonical_path: checked.canonical,
            physical_identity: checked.identity,
            bound_at: now_seconds().map_err(LibraryRelocationError::Failed)?,
        };
        // Binding FIRST. If the ledger prune below then fails, the stale ledger only keeps demoted
        // closures demanding presence — stricter, never more permissive. The reverse order could
        // strip legacy install evidence while the old binding still stood.
        self.write_unlocked(&binding)
            .map_err(LibraryRelocationError::Failed)?;
        if checked.retained_ledger_closures.len() != checked.ledger_closure_count {
            self.write_validated_closures_unlocked(checked.retained_ledger_closures)
                .map_err(LibraryRelocationError::Failed)?;
        }
        Ok((binding, checked.plan))
    }

    /// Every check [`Self::replace_binding`] makes, with nothing written: the plan the operator must
    /// confirm (which recorded models stay installed, which will need re-downloading).
    pub fn validate_replacement(
        &self,
        library_root: &Path,
    ) -> Result<LibraryReplacementPlan, LibraryRelocationError> {
        let _lock = self.lock_shared().map_err(LibraryRelocationError::Failed)?;
        self.check_replacement_unlocked(library_root, None)
            .map(|checked| checked.plan)
    }

    /// [`Self::validate_replacement`] that also refuses, with the new plan, when it no longer
    /// matches `approved` — so a client learns of the change before either durable write.
    pub fn validate_replacement_approved(
        &self,
        library_root: &Path,
        approved: &LibraryReplacementPlan,
    ) -> Result<LibraryReplacementPlan, LibraryRelocationError> {
        let _lock = self.lock_shared().map_err(LibraryRelocationError::Failed)?;
        self.check_replacement_unlocked(library_root, Some(approved))
            .map(|checked| checked.plan)
    }

    fn check_replacement_unlocked(
        &self,
        library_root: &Path,
        approved: Option<&LibraryReplacementPlan>,
    ) -> Result<CheckedReplacement, LibraryRelocationError> {
        let canonical_before = canonical_library_directory(library_root)?;
        let identity_before = physical_identity(&canonical_before).map_err(|error| {
            LibraryRelocationError::Rejected(LibraryRelocationRejection::IdentityUnavailable {
                detail: error.0,
            })
        })?;
        let ledger = self
            .read_validated_closures_unlocked()
            .map_err(LibraryRelocationError::Failed)?;
        let evidence = self
            .installed_evidence_closures()
            .map_err(LibraryRelocationError::Failed)?;
        let present = |closure: &Vec<ExternalArtifactRequirement>| {
            validate_requirements_shape(closure).is_ok()
                && closure.iter().all(|requirement| {
                    matches!(
                        requirement_presence_at_root(&canonical_before, requirement),
                        RequirementPresence::Present
                    )
                })
        };
        let mut retained = std::collections::BTreeSet::new();
        let mut absent = std::collections::BTreeSet::new();
        for closure in &evidence {
            let repository = closure
                .iter()
                .find(|requirement| requirement.is_primary)
                .or_else(|| closure.first())
                .map(|requirement| requirement.repository.clone());
            let Some(repository) = repository else {
                continue;
            };
            if present(closure) {
                retained.insert(repository);
            } else {
                absent.insert(repository);
            }
        }
        // A repository that still proves itself through ANOTHER closure (its other quant tier,
        // typically) stays installed; only that closure's variant is demoted, which is the same
        // judgement strict relocation makes for deleted-tier drift. Listing it as "will need
        // re-downloading" would tell the operator a model is gone that still loads.
        let demoted: Vec<String> = absent.difference(&retained).cloned().collect();
        let ledger_closure_count = ledger.len();
        let retained_ledger_closures: Vec<_> = ledger
            .into_iter()
            .filter(|closure| present(closure))
            .collect();

        // Same TOCTOU discipline as relocation: the closure walk can race an unmount or a remount
        // of a different volume at the same path, and the plan must describe the volume bound.
        let canonical_after = canonical_library_directory(library_root)?;
        let identity_after = physical_identity(&canonical_after).map_err(|error| {
            LibraryRelocationError::Rejected(LibraryRelocationRejection::IdentityUnavailable {
                detail: error.0,
            })
        })?;
        if !relocation_identity_held(
            &canonical_before,
            &canonical_after,
            &identity_before,
            &identity_after,
        ) {
            return Err(LibraryRelocationError::Failed(ExternalLibraryError(
                "external model library changed while it was being validated".to_owned(),
            )));
        }
        let plan = LibraryReplacementPlan {
            library_identity: identity_before.clone(),
            retained_repositories: retained.into_iter().collect(),
            demoted_repositories: demoted,
        };
        if approved.is_some_and(|approved| approved != &plan) {
            return Err(LibraryRelocationError::Rejected(
                LibraryRelocationRejection::ReplacementPlanChanged { plan },
            ));
        }
        Ok(CheckedReplacement {
            canonical: canonical_before,
            identity: identity_before,
            plan,
            ledger_closure_count,
            retained_ledger_closures,
        })
    }

    fn check_relocation_unlocked(
        &self,
        library_root: &Path,
    ) -> Result<(PathBuf, ExternalLibraryPhysicalIdentity), LibraryRelocationError> {
        let canonical_before = canonical_library_directory(library_root)?;
        let closures = self
            .installed_evidence_closures()
            .map_err(LibraryRelocationError::Failed)?;
        // No evidence: nothing can be orphaned and there is nothing to check, so only the identity
        // read below stands between the operator and the folder they chose.
        if !closures.is_empty() {
            if !has_repository_layout(&canonical_before) {
                return Err(LibraryRelocationError::Rejected(
                    LibraryRelocationRejection::NotAModelLibrary,
                ));
            }
            let missing = requirements_missing_for_relocation(&canonical_before, &closures);
            if !missing.is_empty() {
                return Err(LibraryRelocationError::Rejected(
                    LibraryRelocationRejection::MissingInstalledModels {
                        repositories: missing,
                    },
                ));
            }
        }
        let identity_before = physical_identity(&canonical_before).map_err(|error| {
            LibraryRelocationError::Rejected(LibraryRelocationRejection::IdentityUnavailable {
                detail: error.0,
            })
        })?;
        // Same TOCTOU discipline as the initial bind: the closure walk touches many files and can
        // race an unmount, so the exact identity must still hold after validation.
        let canonical_after = canonical_library_directory(library_root)?;
        let identity_after = physical_identity(&canonical_after).map_err(|error| {
            LibraryRelocationError::Rejected(LibraryRelocationRejection::IdentityUnavailable {
                detail: error.0,
            })
        })?;
        if !relocation_identity_held(
            &canonical_before,
            &canonical_after,
            &identity_before,
            &identity_after,
        ) {
            return Err(LibraryRelocationError::Failed(ExternalLibraryError(
                "external model library changed while it was being validated".to_owned(),
            )));
        }
        Ok((canonical_before, identity_before))
    }

    pub fn probe_resolution(
        &self,
        resolution: &ModelResolution,
    ) -> Result<ExternalLibraryProbe, ExternalLibraryError> {
        resolution.validate()?;
        if resolution.availability == ModelAvailability::LocalReady {
            return Ok(ExternalLibraryProbe {
                status: ExternalLibraryProbeStatus::Available,
                observed_path: resolution
                    .local_artifact
                    .as_ref()
                    .map(|artifact| artifact.location.root().to_path_buf()),
                observed_identity: None,
            });
        }
        let binding = resolution.expected_library.as_ref().ok_or_else(|| {
            ExternalLibraryError("external resolution has no expected library binding".to_owned())
        })?;
        let durable_binding = self.load()?.ok_or_else(|| {
            ExternalLibraryError("external resolution has no durable library binding".to_owned())
        })?;
        if binding != &durable_binding {
            return Ok(ExternalLibraryProbe {
                status: ExternalLibraryProbeStatus::IdentityMismatch,
                observed_path: Some(durable_binding.canonical_path),
                observed_identity: Some(durable_binding.physical_identity),
            });
        }
        let probe_before = probe_binding(&resolution.configured_library_path, binding);
        if probe_before.status == ExternalLibraryProbeStatus::Available {
            validate_requirements_at_root(&binding.canonical_path, &resolution.requirements)?;
            // Validation walks multiple files and may race an unmount/remount. Identity is the
            // authority, so prove the exact binding a second time before admitting the loader.
            let probe_after = probe_binding(&resolution.configured_library_path, binding);
            if probe_after.status != ExternalLibraryProbeStatus::Available
                || probe_after.observed_path != probe_before.observed_path
                || probe_after.observed_identity != probe_before.observed_identity
            {
                return Ok(probe_after);
            }
        }
        Ok(probe_before)
    }

    /// Record the name the library is currently configured as, when it differs from the one the
    /// ledger holds and the probe has ALREADY proven both name the same directory on the same
    /// volume. A no-op when the names match, which is the overwhelmingly common case.
    fn realias_unlocked(
        &self,
        binding: ExternalLibraryBinding,
        configured_path: &Path,
    ) -> Result<ExternalLibraryBinding, ExternalLibraryError> {
        let configured_path = absolute_lexical(configured_path)?;
        if configured_path == binding.configured_path {
            return Ok(binding);
        }
        let realiased = ExternalLibraryBinding {
            configured_path,
            ..binding
        };
        self.write_unlocked(&realiased)?;
        Ok(realiased)
    }

    fn ledger_path(&self) -> PathBuf {
        self.models_dir.join(LEDGER_FILE)
    }

    fn validated_closures_path(&self) -> PathBuf {
        self.models_dir.join(VALIDATED_CLOSURES_FILE)
    }

    fn read_validated_closures_unlocked(
        &self,
    ) -> Result<Vec<Vec<ExternalArtifactRequirement>>, ExternalLibraryError> {
        let path = self.validated_closures_path();
        let metadata = match std::fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(ExternalLibraryError(
                "validated external-library closure ledger is not a regular file".to_owned(),
            ));
        }
        let ledger: ValidatedExternalClosures = serde_json::from_slice(&std::fs::read(path)?)
            .map_err(|error| {
                ExternalLibraryError(format!("invalid validated closure ledger: {error}"))
            })?;
        if ledger.schema_version != EXTERNAL_LIBRARY_CONTRACT_VERSION {
            return Err(ExternalLibraryError(
                "unsupported validated closure ledger version".to_owned(),
            ));
        }
        for closure in &ledger.closures {
            validate_requirements_shape(closure)?;
        }
        Ok(ledger.closures)
    }

    fn remember_validated_closure_unlocked(
        &self,
        requirements: &[ExternalArtifactRequirement],
    ) -> Result<(), ExternalLibraryError> {
        let mut closures = self.read_validated_closures_unlocked()?;
        let closure = canonical_requirement_closure(requirements);
        if !closures.contains(&closure) {
            closures.push(closure);
            self.write_validated_closures_unlocked(closures)?;
        }
        Ok(())
    }

    fn write_validated_closures_unlocked(
        &self,
        mut closures: Vec<Vec<ExternalArtifactRequirement>>,
    ) -> Result<(), ExternalLibraryError> {
        closures.sort_by(|left, right| format!("{left:?}").cmp(&format!("{right:?}")));
        let ledger = ValidatedExternalClosures {
            schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
            closures,
        };
        let mut bytes = serde_json::to_vec_pretty(&ledger)
            .map_err(|error| ExternalLibraryError(error.to_string()))?;
        bytes.push(b'\n');
        atomic_write(&self.validated_closures_path(), &bytes)
            .map_err(|error| ExternalLibraryError(error.to_string()))
    }

    fn read_unlocked(&self) -> Result<Option<ExternalLibraryBinding>, ExternalLibraryError> {
        let path = self.ledger_path();
        let metadata = match std::fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(ExternalLibraryError(
                "external-library binding ledger is not a regular file".to_owned(),
            ));
        }
        let binding: ExternalLibraryBinding = serde_json::from_slice(&std::fs::read(path)?)
            .map_err(|error| ExternalLibraryError(format!("invalid binding ledger: {error}")))?;
        if binding.schema_version != EXTERNAL_LIBRARY_CONTRACT_VERSION {
            return Err(ExternalLibraryError(
                "unsupported external-library binding version".to_owned(),
            ));
        }
        Ok(Some(binding))
    }

    fn write_unlocked(&self, binding: &ExternalLibraryBinding) -> Result<(), ExternalLibraryError> {
        let mut bytes = serde_json::to_vec_pretty(binding)
            .map_err(|error| ExternalLibraryError(error.to_string()))?;
        bytes.push(b'\n');
        atomic_write(&self.ledger_path(), &bytes)
            .map_err(|error| ExternalLibraryError(error.to_string()))
    }

    /// The returned guard IS the lock: dropping it releases with `LOCK_UN` rather than by
    /// `close(2)` alone, which would keep reading as held while any forked child still references
    /// the same open file description (see [`FileLock`]).
    fn lock_shared(&self) -> Result<FileLock, ExternalLibraryError> {
        Ok(FileLock::shared(self.open_lock()?)?)
    }

    fn lock_exclusive(&self) -> Result<FileLock, ExternalLibraryError> {
        Ok(FileLock::exclusive(self.open_lock()?)?)
    }

    fn open_lock(&self) -> Result<File, ExternalLibraryError> {
        let path = self.models_dir.join(LEDGER_LOCK);
        if std::fs::symlink_metadata(&path).is_ok_and(|metadata| metadata.file_type().is_symlink())
        {
            return Err(ExternalLibraryError(
                "external-library binding lock is a symlink".to_owned(),
            ));
        }
        Ok(crate::file_lock::open_regular_lock_file(&path)?)
    }
}

/// Durable, operation-owned source session. The session's staging directory is the only path its
/// cleanup may remove; source-library bytes and unrelated partial roots are never scanned or deleted.
#[derive(Debug)]
pub struct ExternalSourceSession {
    session_id: String,
    session_root: PathBuf,
    staging_root: PathBuf,
    complete: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SourceSessionRecord<'a> {
    schema_version: u32,
    session_id: &'a str,
    resolution: &'a ModelResolution,
}

impl ExternalSourceSession {
    pub fn begin(
        data_dir: &Path,
        resolution: &ModelResolution,
    ) -> Result<Self, ExternalLibraryError> {
        if resolution.availability != ModelAvailability::ExternalReady {
            return Err(ExternalLibraryError(
                "source session requires an external-ready resolution".to_owned(),
            ));
        }
        let store = ExternalLibraryBindingStore::new(data_dir)?;
        let probe = store.probe_resolution(resolution)?;
        if probe.status != ExternalLibraryProbeStatus::Available {
            return Err(ExternalLibraryError(
                EXTERNAL_LIBRARY_UNAVAILABLE_CODE.to_owned(),
            ));
        }
        let sessions = store.models_dir.join(SESSION_DIR);
        std::fs::create_dir_all(&sessions)?;
        ensure_regular_directory(&sessions)?;
        let session_id = random_hex(16).map_err(|error| ExternalLibraryError(error.to_string()))?;
        let session_root = sessions.join(&session_id);
        std::fs::create_dir(&session_root)?;
        let staging_root = session_root.join("staging");
        std::fs::create_dir(&staging_root)?;
        let record = SourceSessionRecord {
            schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
            session_id: &session_id,
            resolution,
        };
        let mut bytes = serde_json::to_vec_pretty(&record)
            .map_err(|error| ExternalLibraryError(error.to_string()))?;
        bytes.push(b'\n');
        atomic_write(&session_root.join("session.json"), &bytes)
            .map_err(|error| ExternalLibraryError(error.to_string()))?;
        Ok(Self {
            session_id,
            session_root,
            staging_root,
            complete: false,
        })
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn staging_root(&self) -> &Path {
        &self.staging_root
    }

    pub fn mark_success(mut self) -> Result<(), ExternalLibraryError> {
        self.cleanup()?;
        self.complete = true;
        Ok(())
    }

    pub fn cancel(mut self) -> Result<(), ExternalLibraryError> {
        self.cleanup()?;
        self.complete = true;
        Ok(())
    }

    fn cleanup(&self) -> Result<(), ExternalLibraryError> {
        let parent = self.session_root.parent().ok_or_else(|| {
            ExternalLibraryError("source session has no managed parent".to_owned())
        })?;
        if !is_lower_hex_32(&self.session_id)
            || self
                .session_root
                .file_name()
                .and_then(|value| value.to_str())
                != Some(self.session_id.as_str())
        {
            return Err(ExternalLibraryError(
                "invalid source session ownership".to_owned(),
            ));
        }
        ensure_regular_directory(parent)?;
        ensure_regular_directory(&self.session_root)?;
        let canonical_parent = std::fs::canonicalize(parent)?;
        let canonical_session = std::fs::canonicalize(&self.session_root)?;
        if canonical_session.parent() != Some(canonical_parent.as_path()) {
            return Err(ExternalLibraryError(
                "source session escaped its managed parent".to_owned(),
            ));
        }
        // First move the exact owned directory entry within its managed parent. After this atomic
        // rename, reuse of the public session path cannot redirect cleanup. This story's staging
        // contract is flat, so remove only known regular-file entries; unexpected nested directories
        // are retained for explicit recovery instead of recursively traversed.
        let cleanup_root = parent.join(format!(".cleanup-{}", self.session_id));
        if std::fs::symlink_metadata(&cleanup_root).is_ok() {
            return Err(ExternalLibraryError(
                "source session cleanup destination already exists".to_owned(),
            ));
        }
        std::fs::rename(&self.session_root, &cleanup_root)?;
        cleanup_owned_source_session(&cleanup_root)?;
        Ok(())
    }
}

fn cleanup_owned_source_session(session_root: &Path) -> Result<(), ExternalLibraryError> {
    let staging = session_root.join("staging");
    let staging_metadata = std::fs::symlink_metadata(&staging)?;
    if metadata_is_reparse(&staging_metadata) {
        // The owned staging path is always a directory. On Windows both directory symlinks and
        // junctions are reparse points and must be unlinked with remove_dir; this removes the
        // reparse entry itself without walking its external target.
        std::fs::remove_dir(&staging)?;
    } else if staging_metadata.file_type().is_symlink() {
        std::fs::remove_file(&staging)?;
    } else if staging_metadata.is_dir() {
        for entry in std::fs::read_dir(&staging)? {
            let entry = entry?;
            let metadata = entry.file_type()?;
            if metadata.is_file() || metadata.is_symlink() {
                std::fs::remove_file(entry.path())?;
            } else {
                return Err(ExternalLibraryError(
                    "source session staging contains an unmanaged nested directory".to_owned(),
                ));
            }
        }
        std::fs::remove_dir(&staging)?;
    } else {
        return Err(ExternalLibraryError(
            "source session staging is not a managed directory".to_owned(),
        ));
    }

    let record = session_root.join("session.json");
    match std::fs::symlink_metadata(&record) {
        Ok(metadata) if metadata.is_file() || metadata.file_type().is_symlink() => {
            std::fs::remove_file(&record)?;
        }
        Ok(_) => {
            return Err(ExternalLibraryError(
                "source session record is not a regular file".to_owned(),
            ));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    std::fs::remove_dir(session_root)?;
    Ok(())
}

impl Drop for ExternalSourceSession {
    fn drop(&mut self) {
        if !self.complete {
            let _ = self.cleanup();
        }
    }
}

/// Typed, machine-readable reason a candidate model-library root was rejected for relocation
/// (sc-19709). The desktop prompt renders its guidance from this discriminant — a client must never
/// have to parse an error string, and a raw filesystem error must never reach the user.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum LibraryRelocationRejection {
    /// The chosen path does not exist, is not a directory, or could not be opened.
    NotADirectory,
    /// The chosen directory carries no Hugging Face `models--<repo>` layout at all — the classic
    /// "picked an unrelated folder" case.
    NotAModelLibrary,
    /// The layout is right, but models this install recorded as present are not in that library.
    /// Accepting it would silently orphan installed weights, so it fails closed.
    MissingInstalledModels { repositories: Vec<String> },
    /// The library validates, but the app cannot express it as a Hugging Face cache home: the
    /// configured root is always `<HF_HOME>/hub`, so the operator must choose the folder that
    /// CONTAINS `hub` (or the `hub` folder itself).
    HubDirectoryExpected,
    /// The volume's durable physical identity could not be read, so no binding can be written.
    IdentityUnavailable { detail: String },
    /// A confirmed replacement no longer matches the plan the operator approved: the library
    /// changed while the confirmation was open. Carries the current plan to confirm instead.
    ReplacementPlanChanged { plan: LibraryReplacementPlan },
}

/// Relocation failures split into "the operator can fix this by choosing differently"
/// ([`LibraryRelocationError::Rejected`]) and "the app failed" ([`LibraryRelocationError::Failed`]).
/// Only the former is ever rendered to a user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LibraryRelocationError {
    Rejected(LibraryRelocationRejection),
    Failed(ExternalLibraryError),
}

impl std::fmt::Display for LibraryRelocationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rejected(rejection) => write!(formatter, "{rejection:?}"),
            Self::Failed(error) => formatter.write_str(&error.0),
        }
    }
}

/// What a confirmed library replacement ([`ExternalLibraryBindingStore::replace_binding`]) keeps
/// and what it demotes, by primary repository. The desktop prompt renders `demoted_repositories` as
/// "these models will need re-downloading" BEFORE the operator confirms, so the swap is never
/// silent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LibraryReplacementPlan {
    /// The physical directory the plan was computed on. Part of what the operator approves: the
    /// same lists on a different volume are a different replacement. The client echoes it back, so
    /// it travels in the form a JavaScript client can round-trip (see [`plan_identity_wire`]).
    #[serde(with = "plan_identity_wire")]
    pub library_identity: ExternalLibraryPhysicalIdentity,
    /// Recorded models the chosen library fully carries; they stay installed.
    pub retained_repositories: Vec<String>,
    /// Recorded models the chosen library does not carry; they become not-installed.
    pub demoted_repositories: Vec<String>,
}

/// The replacement plan's identity as the web client sees it. A directory id is a full `u64` (an
/// NTFS file index, an SMB server file id, a network-share path hash) and routinely exceeds 2^53, so
/// a JSON number would come back from `JSON.parse`/`JSON.stringify` rounded, and the server would
/// read the approval as a different plan every time. It is written as a decimal string and read as
/// either a string or a number. The stored binding keeps its numeric form.
mod plan_identity_wire {
    use super::ExternalLibraryPhysicalIdentity;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct WireOut<'a> {
        volume_id: &'a str,
        directory_id: String,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct WireIn {
        volume_id: String,
        directory_id: WireDirectoryId,
    }

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum WireDirectoryId {
        Number(u64),
        Text(String),
    }

    pub(super) fn serialize<S: Serializer>(
        identity: &ExternalLibraryPhysicalIdentity,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        WireOut {
            volume_id: &identity.volume_id,
            directory_id: identity.directory_id.to_string(),
        }
        .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<ExternalLibraryPhysicalIdentity, D::Error> {
        let wire = WireIn::deserialize(deserializer)?;
        let directory_id = match wire.directory_id {
            WireDirectoryId::Number(value) => value,
            WireDirectoryId::Text(text) => text.parse().map_err(serde::de::Error::custom)?,
        };
        Ok(ExternalLibraryPhysicalIdentity {
            volume_id: wire.volume_id,
            directory_id,
        })
    }
}

struct CheckedReplacement {
    canonical: PathBuf,
    identity: ExternalLibraryPhysicalIdentity,
    plan: LibraryReplacementPlan,
    ledger_closure_count: usize,
    retained_ledger_closures: Vec<Vec<ExternalArtifactRequirement>>,
}

/// A validated relocation choice: the Hugging Face hub root SceneWorks binds, plus the `HF_HOME`
/// value that resolves to it. The two are always related as `library_root == hf_home/hub`
/// because that is exactly what [`crate::hf_home::huggingface_hub_cache_dir`] computes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RelocationTarget {
    pub library_root: PathBuf,
    pub hf_home: PathBuf,
}

/// The cache home whose `hub` is `picked`, when `picked` is a hub folder: the app reads models from
/// the literal `<HF_HOME>/hub`, so `picked` is that folder only when `<parent>/hub` names it — the
/// exact name `hub`, or another casing that resolves to the same directory on a case-insensitive
/// filesystem. On a case-sensitive one, `HUB` is a different folder from `hub` and is not a hub.
pub fn hub_folder_parent(picked: &Path) -> Option<PathBuf> {
    let parent = picked
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())?;
    let name = picked.file_name()?;
    if !name.eq_ignore_ascii_case("hub") {
        return None;
    }
    let addressed =
        name == "hub" || same_file::is_same_file(parent.join("hub"), picked).unwrap_or(false);
    addressed.then(|| parent.to_path_buf())
}

/// The `HF_HOME` for a folder the operator picked as a new model cache: the folder itself, unless it
/// is the `hub` of its parent (see [`hub_folder_parent`]). A folder that holds its own `hub` is a
/// cache home whatever it is named. Shared by the desktop first-run storage step and Settings, so
/// the two can never choose different libraries for the same pick.
pub fn cache_home_for_picked_folder(picked: &Path) -> PathBuf {
    if picked.join("hub").is_dir() {
        return picked.to_path_buf();
    }
    hub_folder_parent(picked).unwrap_or_else(|| picked.to_path_buf())
}

/// Map a folder the operator picked to the pair of paths a FRESH cache home needs — the shape used
/// when this installation has no install evidence (see
/// [`ExternalLibraryBindingStore::has_install_evidence`]). No repository layout is required: the
/// picked folder is the cache home (its `hub` child is the library root, created by the caller
/// when it adopts), unless it is its parent's `hub` (see [`cache_home_for_picked_folder`]).
/// Everything else about the home/hub pairing matches [`resolve_relocation_target`].
pub fn resolve_fresh_cache_home(
    picked: &Path,
) -> Result<RelocationTarget, LibraryRelocationRejection> {
    let picked = absolute_lexical(picked).map_err(|_| LibraryRelocationRejection::NotADirectory)?;
    let canonical =
        std::fs::canonicalize(&picked).map_err(|_| LibraryRelocationRejection::NotADirectory)?;
    if !canonical.is_dir() {
        return Err(LibraryRelocationRejection::NotADirectory);
    }
    let hf_home = cache_home_for_picked_folder(&picked);
    Ok(RelocationTarget {
        library_root: hf_home.join("hub"),
        hf_home,
    })
}

/// Map a folder the operator picked to the pair of paths relocation needs.
///
/// Two shapes are accepted, in this order: the picked folder is a Hugging Face cache home (it has a
/// `hub` child carrying the repository layout), or the picked folder IS the hub root (named `hub`).
/// A directory that carries the layout but cannot be addressed as `<HF_HOME>/hub` is rejected with
/// [`LibraryRelocationRejection::HubDirectoryExpected`] rather than silently binding a root the app
/// could never resolve again after a restart.
pub fn resolve_relocation_target(
    picked: &Path,
) -> Result<RelocationTarget, LibraryRelocationRejection> {
    let picked = absolute_lexical(picked).map_err(|_| LibraryRelocationRejection::NotADirectory)?;
    let canonical =
        std::fs::canonicalize(&picked).map_err(|_| LibraryRelocationRejection::NotADirectory)?;
    if !canonical.is_dir() {
        return Err(LibraryRelocationRejection::NotADirectory);
    }
    let hub = picked.join("hub");
    if std::fs::canonicalize(&hub)
        .map(|path| has_repository_layout(&path))
        .unwrap_or(false)
    {
        return Ok(RelocationTarget {
            library_root: hub,
            hf_home: picked,
        });
    }
    if !has_repository_layout(&canonical) {
        return Err(LibraryRelocationRejection::NotAModelLibrary);
    }
    match hub_folder_parent(&picked) {
        Some(home) => Ok(RelocationTarget {
            library_root: home.join("hub"),
            hf_home: home,
        }),
        None => Err(LibraryRelocationRejection::HubDirectoryExpected),
    }
}

/// How one evidence requirement reads at a candidate library root, for relocation only.
///
/// Availability and binding keep using [`validate_requirements_at_root`]'s exact rule; relocation
/// needs the middle case: the per-tier delete (`remove_tier_artifacts`) reclaims a quant tier's
/// bytes but never rewrites the download receipt or prunes the validated-closure ledger, so a real,
/// healthy library legitimately lacks WHOLE variants its evidence still records. Demanding them
/// byte-exactly makes every install that ever deleted a tier un-relocatable (the sc-21389 field
/// failure: 18 repos refused, all deleted-`q4` tiers).
enum RequirementPresence {
    /// Some snapshot carries every file — the requirement is installed here.
    Present,
    /// Not a single one of the requirement's files exists in any candidate snapshot: the shape a
    /// whole-tier delete leaves behind. Tolerated when the same repository proves itself through
    /// another fully present requirement; refused otherwise (an entirely absent model is the
    /// wrong-folder signal, not tier reclaim).
    WhollyAbsent,
    /// Partially present (or unreadable): torn content is never what tier reclaim produces, so it
    /// stays a refusal regardless of siblings.
    Missing,
}

fn requirement_presence_at_root(
    canonical_root: &Path,
    requirement: &ExternalArtifactRequirement,
) -> RequirementPresence {
    let Some(repo_name) = safe_repo_dir_name(&requirement.repository) else {
        return RequirementPresence::Missing;
    };
    let repo_root = canonical_root.join(format!("models--{repo_name}"));
    let Ok(canonical_repo) = std::fs::canonicalize(&repo_root) else {
        return RequirementPresence::Missing;
    };
    if !canonical_repo.starts_with(canonical_root) {
        return RequirementPresence::Missing;
    }
    // Same snapshot universe as `validate_requirements_at_root`: the receipted revision when
    // pinned, every snapshot otherwise. A pinned revision whose snapshot directory is gone
    // contributes zero files, i.e. reads WhollyAbsent — the same judgement as a deleted tier.
    let snapshots: Vec<PathBuf> = if let Some(revision) = requirement.revision.as_deref() {
        vec![canonical_repo.join("snapshots").join(revision)]
    } else {
        match std::fs::read_dir(canonical_repo.join("snapshots")) {
            Ok(entries) => entries
                .filter_map(Result::ok)
                .filter_map(|entry| {
                    entry
                        .file_type()
                        .ok()
                        .filter(|kind| kind.is_dir())
                        .map(|_| entry.path())
                })
                .collect(),
            Err(_) => return RequirementPresence::Missing,
        }
    };
    let file_exists = |snapshot: &Path, relative: &Path| {
        std::fs::canonicalize(snapshot.join(relative))
            .map(|canonical| canonical.is_file() && canonical.starts_with(&canonical_repo))
            .unwrap_or(false)
    };
    let mut any_file_present = false;
    for snapshot in &snapshots {
        let mut all = true;
        for relative in &requirement.files {
            if file_exists(snapshot, relative) {
                any_file_present = true;
            } else {
                all = false;
            }
        }
        if all {
            return RequirementPresence::Present;
        }
    }
    if any_file_present {
        RequirementPresence::Missing
    } else {
        RequirementPresence::WhollyAbsent
    }
}

/// The repositories a relocation candidate is judged to be missing, deleted-tier drift excluded.
///
/// A requirement that is [`RequirementPresence::WhollyAbsent`] is dropped when the SAME repository
/// has a [`RequirementPresence::Present`] requirement anywhere in the evidence (its other quant
/// tier, typically): after adoption that variant truthfully reads uninstalled, exactly as it does
/// today. Everything else — a partially present requirement, a malformed closure, a repository
/// whose every requirement is absent — still refuses, so a decoy or wrong folder fails closed.
fn requirements_missing_for_relocation(
    canonical_root: &Path,
    closures: &[Vec<ExternalArtifactRequirement>],
) -> Vec<String> {
    let mut present_repositories = std::collections::HashSet::new();
    let mut wholly_absent = Vec::new();
    let mut missing = Vec::new();
    for closure in closures {
        if validate_requirements_shape(closure).is_err() {
            missing.extend(
                closure
                    .iter()
                    .map(|requirement| requirement.repository.clone()),
            );
            continue;
        }
        for requirement in closure {
            match requirement_presence_at_root(canonical_root, requirement) {
                RequirementPresence::Present => {
                    present_repositories.insert(requirement.repository.clone());
                }
                RequirementPresence::WhollyAbsent => {
                    wholly_absent.push(requirement.repository.clone());
                }
                RequirementPresence::Missing => missing.push(requirement.repository.clone()),
            }
        }
    }
    missing.extend(
        wholly_absent
            .into_iter()
            .filter(|repository| !present_repositories.contains(repository)),
    );
    // Note the asymmetry: a torn (partially present) requirement refuses even when the same
    // repository is fully present through another one — tier reclaim never leaves partial files,
    // so torn content is never explainable as drift.
    missing.sort();
    missing.dedup();
    missing
}

/// The relocation TOCTOU rule, pure so it can be asserted directly: the exact canonical path AND
/// the exact physical identity must both survive the closure walk. A remount that swaps the volume
/// under the same path is precisely what the identity half catches.
fn relocation_identity_held(
    canonical_before: &Path,
    canonical_after: &Path,
    identity_before: &ExternalLibraryPhysicalIdentity,
    identity_after: &ExternalLibraryPhysicalIdentity,
) -> bool {
    canonical_before == canonical_after && identity_before == identity_after
}

/// Every install recorded by a durable download receipt, one self-contained requirement per receipt
/// entry.
///
/// Deliberately manifest-free: relocation must judge what this machine actually INSTALLED, not what
/// the current catalog happens to declare, and a receipt is self-describing (repo, immutable
/// revision, variant, exact resolved files). Receipts are read, never written. A receipt whose
/// shape cannot be understood is skipped rather than trusted — it contributes no evidence, and the
/// caller still refuses when nothing at all is understood.
fn receipt_installed_requirements(models_dir: &Path) -> Vec<ExternalArtifactRequirement> {
    let Ok(entries) = std::fs::read_dir(models_dir) else {
        return Vec::new();
    };
    let mut requirements: Vec<ExternalArtifactRequirement> = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let Ok(bytes) = std::fs::read(entry.path().join(DOWNLOAD_RECEIPT_FILE)) else {
            continue;
        };
        let Ok(document) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            continue;
        };
        let receipts = document
            .get("receipts")
            .and_then(serde_json::Value::as_array)
            .cloned()
            .unwrap_or_else(|| vec![document]);
        for receipt in receipts {
            let Some(repository) = receipt.get("repo").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let files = receipt
                .get("resolvedFiles")
                .and_then(serde_json::Value::as_array)
                .map(|files| {
                    files
                        .iter()
                        .filter_map(serde_json::Value::as_str)
                        .filter(|file| {
                            !crate::download_receipt::is_candle_device_format_cache_path(file)
                        })
                        .map(PathBuf::from)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            if files.is_empty() {
                continue;
            }
            let requirement = ExternalArtifactRequirement {
                repository: repository.to_owned(),
                revision: receipt
                    .get("snapshotRevision")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned),
                // Matches `receipt_requirements_for_model`: a variant-less legacy receipt is the
                // `default` variant.
                variant: receipt
                    .get("variant")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .unwrap_or("default")
                    .to_owned(),
                files,
                is_primary: true,
            };
            if !requirements.contains(&requirement) {
                requirements.push(requirement);
            }
        }
    }
    requirements.sort_by(|left, right| {
        (&left.repository, &left.revision, &left.variant, &left.files).cmp(&(
            &right.repository,
            &right.revision,
            &right.variant,
            &right.files,
        ))
    });
    requirements
}

/// Does `root` look like a Hugging Face hub cache at all? One `models--<repo>` directory is enough:
/// this only separates "an unrelated folder" from "a model library", never "the RIGHT library" —
/// that judgement belongs to the recorded closures.
fn has_repository_layout(root: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(root) else {
        return false;
    };
    entries.filter_map(Result::ok).any(|entry| {
        entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with("models--"))
            && entry.file_type().is_ok_and(|kind| kind.is_dir())
    })
}

fn canonical_library_directory(root: &Path) -> Result<PathBuf, LibraryRelocationError> {
    let canonical = std::fs::canonicalize(root)
        .map_err(|_| LibraryRelocationError::Rejected(LibraryRelocationRejection::NotADirectory))?;
    ensure_regular_directory(&canonical)
        .map_err(|_| LibraryRelocationError::Rejected(LibraryRelocationRejection::NotADirectory))?;
    Ok(canonical)
}

/// Live status of the configured model source library (sc-19709). The desktop prompt's
/// "Connect drive and retry" re-probe reads exactly this — one cheap, write-free identity probe
/// rather than a catalog rebuild.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelSourceLibraryStatus {
    pub schema_version: u32,
    pub configured_library_path: PathBuf,
    pub expected_library: Option<ExternalLibraryBinding>,
    pub probe_status: ExternalLibraryProbeStatus,
    /// The single boolean a retry gates on: the expected library is verified present.
    pub available: bool,
}

/// Probe the configured library once, write-free. With a durable binding this is an identity
/// probe; without one, availability is simply whether the configured root is a readable directory
/// (nothing is installed there yet, so there is no identity to prove).
pub fn probe_model_source_library(
    data_dir: &Path,
    configured_library: &Path,
) -> ModelSourceLibraryStatus {
    let binding = ExternalLibraryBindingStore::new(data_dir)
        .ok()
        .and_then(|store| store.load().ok())
        .flatten();
    let (probe_status, available) = match &binding {
        Some(binding) => {
            let status = probe_binding(configured_library, binding).status;
            let available = status == ExternalLibraryProbeStatus::Available;
            (status, available)
        }
        None => {
            let present = configured_library.is_dir();
            (
                if present {
                    ExternalLibraryProbeStatus::Available
                } else {
                    ExternalLibraryProbeStatus::Unavailable
                },
                present,
            )
        }
    };
    ModelSourceLibraryStatus {
        schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
        configured_library_path: configured_library.to_path_buf(),
        expected_library: binding,
        probe_status,
        available,
    }
}

/// The typed payload the API attaches to an `external_model_library_unavailable` rejection
/// (sc-19709). The desktop prompt names the model and the expected library location from THESE
/// fields — never by parsing `detail`, and never by re-deriving availability client-side.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExternalLibraryUnavailableContext {
    pub schema_version: u32,
    pub availability: ModelAvailability,
    pub model_id: String,
    pub model_name: Option<String>,
    pub configured_library_path: PathBuf,
    pub expected_library_path: Option<PathBuf>,
    pub expected_volume_id: Option<String>,
    /// The configured library is present and browsable, but its identity disagrees with the
    /// recording. The prompt leads with "choose the library" rather than "reconnect the drive",
    /// because there is nothing to reconnect.
    pub library_present: bool,
}

impl ExternalLibraryUnavailableContext {
    pub fn from_resolution(
        model_id: impl Into<String>,
        model_name: Option<String>,
        resolution: &ModelResolution,
    ) -> Self {
        Self {
            schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
            availability: resolution.availability.clone(),
            model_id: model_id.into(),
            model_name,
            configured_library_path: resolution.configured_library_path.clone(),
            expected_library_path: resolution
                .expected_library
                .as_ref()
                .map(|binding| binding.canonical_path.clone()),
            expected_volume_id: resolution
                .expected_library
                .as_ref()
                .map(|binding| binding.physical_identity.volume_id.clone()),
            library_present: resolution.library_present,
        }
    }
}

/// Live identity probe of the configured library against its durable binding.
///
/// The authority is the CANONICAL path plus the volume's physical identity — never the lexical
/// string the library happens to be configured as. Those two prove "the same directory on the same
/// volume", and nothing else does: `~/.cache/huggingface/hub` symlinked to
/// `/Volumes/Models/huggingface/hub` is one library reached by two names, and rejecting the second
/// name on the lexical difference alone was a pure false negative that pinned every receipt-backed
/// model to `installed_external_unavailable` — and every other one back onto the download path —
/// the moment an operator configured the drive directly instead of through the symlink (sc-19709).
///
/// It still fails closed where it must: a different canonical path is a different library, and the
/// SAME canonical path on a different volume (a decoy remounted where the real drive was) is an
/// identity mismatch, because the physical identity half of the comparison catches it.
pub fn probe_binding(
    configured_path: &Path,
    binding: &ExternalLibraryBinding,
) -> ExternalLibraryProbe {
    let configured_path = match absolute_lexical(configured_path) {
        Ok(path) => path,
        Err(_) => return unknown_probe(),
    };
    let canonical = match std::fs::canonicalize(&configured_path) {
        Ok(path) => path,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return ExternalLibraryProbe {
                status: ExternalLibraryProbeStatus::Unavailable,
                observed_path: None,
                observed_identity: None,
            }
        }
        Err(_) => return unknown_probe(),
    };
    let identity = match observed_physical_identity(&canonical) {
        Ok(identity) => identity,
        Err(_) => return unknown_probe(),
    };
    let status = if canonical == binding.canonical_path
        && (identity == binding.physical_identity
            || binds_by_native_identity(&canonical, &identity, binding))
    {
        ExternalLibraryProbeStatus::Available
    } else {
        ExternalLibraryProbeStatus::IdentityMismatch
    };
    ExternalLibraryProbe {
        status,
        observed_path: Some(canonical),
        observed_identity: Some(identity),
    }
}

pub fn validate_requirements_at_root(
    root: &Path,
    requirements: &[ExternalArtifactRequirement],
) -> Result<(), ExternalLibraryError> {
    validate_requirements_shape(requirements)?;
    let canonical_root = std::fs::canonicalize(root)?;
    for requirement in requirements {
        let repo_name = safe_repo_dir_name(&requirement.repository)
            .ok_or_else(|| ExternalLibraryError("invalid external repository".to_owned()))?;
        let repo_root = canonical_root.join(format!("models--{repo_name}"));
        let canonical_repo = std::fs::canonicalize(&repo_root).map_err(|error| {
            ExternalLibraryError(format!(
                "external repository {} is unavailable: {error}",
                requirement.repository
            ))
        })?;
        if !canonical_repo.starts_with(&canonical_root) {
            return Err(ExternalLibraryError(
                "external repository escaped its configured library".to_owned(),
            ));
        }
        let snapshots = if let Some(revision) = requirement.revision.as_deref() {
            vec![canonical_repo.join("snapshots").join(revision)]
        } else {
            std::fs::read_dir(canonical_repo.join("snapshots"))?
                .filter_map(Result::ok)
                .filter_map(|entry| {
                    entry
                        .file_type()
                        .ok()
                        .filter(|kind| kind.is_dir())
                        .map(|_| entry.path())
                })
                .collect()
        };
        let matching = snapshots
            .into_iter()
            .filter(|snapshot| {
                requirement.files.iter().all(|relative| {
                    let candidate = snapshot.join(relative);
                    let Ok(canonical) = std::fs::canonicalize(candidate) else {
                        return false;
                    };
                    canonical.is_file() && canonical.starts_with(&canonical_repo)
                })
            })
            .count();
        if matching != 1 {
            return Err(ExternalLibraryError(format!(
                "external artifact {} has {matching} matching snapshots; expected exactly one",
                requirement.repository
            )));
        }
    }
    Ok(())
}

fn validate_requirements_shape(
    requirements: &[ExternalArtifactRequirement],
) -> Result<(), ExternalLibraryError> {
    if requirements.is_empty() {
        return Err(ExternalLibraryError(
            "external artifact requirements are empty".to_owned(),
        ));
    }
    if requirements
        .iter()
        .filter(|requirement| requirement.is_primary)
        .count()
        != 1
    {
        return Err(ExternalLibraryError(
            "external artifact closure must contain exactly one primary requirement".to_owned(),
        ));
    }
    for requirement in requirements {
        if safe_repo_dir_name(&requirement.repository).is_none()
            || requirement.variant.trim().is_empty()
            || requirement.files.is_empty()
        {
            return Err(ExternalLibraryError(
                "external artifact requirement is incomplete".to_owned(),
            ));
        }
        if let Some(revision) = requirement.revision.as_deref() {
            if revision.len() != 40
                || !revision
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            {
                return Err(ExternalLibraryError(
                    "external artifact revision is not immutable lowercase hex".to_owned(),
                ));
            }
        }
        if requirement.files.iter().any(|path| {
            path.as_os_str().is_empty()
                || path
                    .components()
                    .any(|component| !matches!(component, Component::Normal(_)))
        }) {
            return Err(ExternalLibraryError(
                "external artifact contains an unsafe relative file".to_owned(),
            ));
        }
    }
    Ok(())
}

fn ensure_regular_directory(path: &Path) -> Result<(), ExternalLibraryError> {
    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() || metadata_is_reparse(&metadata) {
        return Err(ExternalLibraryError(format!(
            "{} is not a regular directory",
            path.display()
        )));
    }
    Ok(())
}

fn absolute_lexical(path: &Path) -> Result<PathBuf, ExternalLibraryError> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(_) | Component::RootDir | Component::Normal(_) => {
                normalized.push(component)
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(ExternalLibraryError(
                        "configured library path escapes root".to_owned(),
                    ));
                }
            }
        }
    }
    Ok(normalized)
}

/// Prefix of the volume identity of a library on a network share (SMB, AFP or NFS).
const NETWORK_SHARE_VOLUME_PREFIX: &str = "network-share:";

/// The durable identity of a network share, `network-share:<smb|nfs>:<host>/<share>`, from the source
/// its mount names: `//[user@]host/share`
/// (SMB and AFP on macOS, CIFS on Linux, UNC on Windows) or `host:/export` (NFS). `None` for
/// anything else, including a local `/dev/...` device.
///
/// A network share has no disk UUID, and its device number is assigned per mount, so neither
/// survives a remount or a reboot. The server and share do. The host is lower-cased, and the
/// Bonjour service form (`Tower._smb._tcp.local`) and the `.local` mDNS name both reduce to the
/// bare host name, so Finder's mount and a `tower.local` mount of the same share agree. The user
/// part is dropped: signing in as someone else does not change which files are there. An SMB share
/// name is case-insensitive and is lower-cased; an NFS export path is kept as given.
fn network_share_volume_id(source: &str) -> Option<String> {
    let source = source.trim();
    let (protocol, host, share) = if let Some(rest) = source.strip_prefix("//") {
        let (authority, share) = rest.split_once('/')?;
        let host = authority
            .rsplit_once('@')
            .map_or(authority, |(_, host)| host);
        // The default SMB port (`host:445`, or NetBIOS `host:139`) names the same share as no port;
        // any other port is another endpoint and stays in the identity. A bracketed IPv6 host
        // keeps its colons.
        let host = match host.rsplit_once(':') {
            Some((name, "445" | "139"))
                if !name.contains(':') || (name.starts_with('[') && name.ends_with(']')) =>
            {
                name
            }
            _ => host,
        };
        // An SMB/AFP source must name a share; the server alone is not one. The share name is
        // case-insensitive; a folder path below it (a Linux bind-mount root) is kept as given.
        let share = share.trim_matches('/');
        let (name, folder) = share.split_once('/').unwrap_or((share, ""));
        if name.is_empty() {
            return None;
        }
        let name = name.to_ascii_lowercase();
        let share = if folder.is_empty() {
            name
        } else {
            format!("{name}/{folder}")
        };
        ("smb", host, share)
    } else {
        if source.starts_with('/') {
            return None;
        }
        // An NFS export may be the server's root (`tower:/`), an NFSv4 pseudo-root included.
        let (host, export) = source.split_once(":/")?;
        ("nfs", host, format!("/{}", export.trim_end_matches('/')))
    };
    let host = normalize_share_host(host)?;
    // The protocol is part of the identity: an SMB share and an NFS export with the same name on
    // one server can be unrelated folders.
    Some(format!(
        "{NETWORK_SHARE_VOLUME_PREFIX}{protocol}:{host}/{}",
        share.trim_start_matches('/')
    ))
}

fn normalize_share_host(host: &str) -> Option<String> {
    let host = host.trim().trim_end_matches('.').to_ascii_lowercase();
    let host = match host.strip_suffix("._tcp.local") {
        // `<instance>._<service>._tcp.local`: keep the instance name.
        Some(service) => service
            .rsplit_once("._")
            .map_or(service, |(instance, _)| instance),
        None => host.strip_suffix(".local").unwrap_or(&host),
    };
    (!host.is_empty() && !host.contains(['/', ' '])).then(|| host.to_owned())
}

/// The directory half of a network-share identity: a hash of the library's canonical path.
///
/// A network share reports the server's file IDs as inode numbers, and some servers (Unraid user
/// shares among them) renumber them when they restart, so the inode is not durable. The share in
/// the volume identity plus the canonical path is what names the library; this value keeps that
/// half of the identity deterministic.
fn network_share_directory_id(path: &Path) -> u64 {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(path.as_os_str().as_encoded_bytes());
    u64::from_le_bytes(
        digest[..8]
            .try_into()
            .expect("a SHA-256 digest has 8 bytes"),
    )
}

/// The directory identity for `path` on a volume identified as `volume_id`: the native inode on a
/// local disk, the path hash on a network share (see [`network_share_directory_id`]).
#[cfg(target_os = "macos")]
fn directory_id_for(volume_id: &str, path: &Path, native_id: u64) -> u64 {
    if volume_id.starts_with(NETWORK_SHARE_VOLUME_PREFIX) {
        network_share_directory_id(path)
    } else {
        native_id
    }
}

/// The source of the network mount that holds `path`, from Linux's `/proc/self/mountinfo`, when
/// that mount's filesystem is CIFS/SMB or NFS.
///
/// mountinfo lists mounts in the order they were made, and a mount hides everything mounted earlier
/// under its mount point, so the mount that holds `path` is the LAST line whose mount point contains
/// it, not the deepest one.
///
/// A bind mount of a folder inside the share keeps the share as its source and names the folder in
/// the root field, so the root is appended: two folders of one share bind-mounted in turn at the
/// same place are two libraries.
#[cfg(any(all(unix, not(target_os = "macos")), test))]
fn linux_network_mount_source(mountinfo: &str, path: &Path) -> Option<String> {
    const NETWORK_FILESYSTEMS: [&str; 4] = ["cifs", "smb3", "nfs", "nfs4"];
    let mut holder: Option<(String, String, String)> = None;
    for line in mountinfo.lines() {
        let Some((mount_fields, filesystem_fields)) = line.split_once(" - ") else {
            continue;
        };
        let mut mount_fields = mount_fields.split(' ').skip(3);
        let (Some(root), Some(mount_point)) = (
            mount_fields.next().map(unescape_mountinfo),
            mount_fields.next().map(unescape_mountinfo),
        ) else {
            continue;
        };
        let mut filesystem_fields = filesystem_fields.split(' ');
        let (Some(filesystem), Some(source)) = (filesystem_fields.next(), filesystem_fields.next())
        else {
            continue;
        };
        if path.starts_with(Path::new(&mount_point)) {
            holder = Some((filesystem.to_owned(), unescape_mountinfo(source), root));
        }
    }
    holder
        .filter(|(filesystem, _, _)| NETWORK_FILESYSTEMS.contains(&filesystem.as_str()))
        .map(|(_, source, root)| match root.trim_matches('/') {
            "" => source,
            root => format!("{}/{root}", source.trim_end_matches('/')),
        })
}

/// mountinfo writes space, tab, newline and backslash as three-digit octal escapes.
#[cfg(any(all(unix, not(target_os = "macos")), test))]
fn unescape_mountinfo(field: &str) -> String {
    let bytes = field.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let escape = bytes
            .get(index + 1..index + 4)
            .filter(|_| bytes[index] == b'\\');
        match escape
            .and_then(|digits| u8::from_str_radix(std::str::from_utf8(digits).ok()?, 8).ok())
        {
            Some(byte) => {
                out.push(byte);
                index += 4;
            }
            None => {
                out.push(bytes[index]);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The `//server/share` source of a Windows UNC path (`\\server\share\...` or the verbatim
/// `\\?\UNC\server\share\...` that `canonicalize` returns for UNC paths and mapped network drives).
#[cfg(any(windows, test))]
fn windows_unc_share_source(path: &str) -> Option<String> {
    let rest = path.strip_prefix(r"\\?\UNC\").or_else(|| {
        path.strip_prefix(r"\\")
            .filter(|rest| !rest.starts_with(['?', '.']))
    })?;
    let mut parts = rest.split('\\');
    let server = parts.next().filter(|server| !server.is_empty())?;
    let share = parts.next().filter(|share| !share.is_empty())?;
    Some(format!("//{server}/{share}"))
}

/// A binding written before network shares had their own identity recorded the native one: the
/// mount's `st_dev` on Linux, the server-reported volume serial on Windows. Such a binding keeps
/// matching while that native identity still holds, so this change never unbinds a library that
/// probed as available before it. A rebind records the network-share identity.
fn binds_by_native_identity(
    canonical: &Path,
    observed: &ExternalLibraryPhysicalIdentity,
    binding: &ExternalLibraryBinding,
) -> bool {
    observed.volume_id.starts_with(NETWORK_SHARE_VOLUME_PREFIX)
        && !binding
            .physical_identity
            .volume_id
            .starts_with(NETWORK_SHARE_VOLUME_PREFIX)
        && native_physical_identity(canonical).as_ref() == Some(&binding.physical_identity)
}

/// The identity this platform recorded for a network share before network shares had their own.
/// macOS never recorded one: `diskutil` cannot identify a share, so no such binding exists.
#[cfg(target_os = "macos")]
fn native_physical_identity(_path: &Path) -> Option<ExternalLibraryPhysicalIdentity> {
    None
}

#[cfg(all(unix, not(target_os = "macos")))]
fn native_physical_identity(path: &Path) -> Option<ExternalLibraryPhysicalIdentity> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(path).ok()?;
    Some(ExternalLibraryPhysicalIdentity {
        volume_id: format!("unix-dev:{:016x}", metadata.dev()),
        directory_id: metadata.ino(),
    })
}

#[cfg(windows)]
fn native_physical_identity(path: &Path) -> Option<ExternalLibraryPhysicalIdentity> {
    let information = windows_file_information(path).ok()?;
    Some(ExternalLibraryPhysicalIdentity {
        volume_id: format!("windows-volume:{:016x}", information.volume_serial_number()),
        directory_id: information.file_index(),
    })
}

#[cfg(not(any(unix, windows)))]
fn native_physical_identity(_path: &Path) -> Option<ExternalLibraryPhysicalIdentity> {
    None
}

#[cfg(target_os = "macos")]
fn physical_identity(path: &Path) -> Result<ExternalLibraryPhysicalIdentity, ExternalLibraryError> {
    use std::os::unix::fs::MetadataExt;

    let directory = File::open(path)?;
    let metadata = directory.metadata()?;
    let volume_id = macos_volume_id(path)?;
    Ok(ExternalLibraryPhysicalIdentity {
        directory_id: directory_id_for(&volume_id, path, metadata.ino()),
        volume_id,
    })
}

/// The read-side identity probe. Bind and relocation writes keep calling [`physical_identity`],
/// which always spawns `df` + `diskutil`; this one reuses a volume UUID probed moments ago for the
/// same canonical path, `st_dev` and directory inode (see [`VolumeIdentityMemo`]).
#[cfg(target_os = "macos")]
fn observed_physical_identity(
    path: &Path,
) -> Result<ExternalLibraryPhysicalIdentity, ExternalLibraryError> {
    use std::os::unix::fs::MetadataExt;

    let directory = File::open(path)?;
    let metadata = directory.metadata()?;
    let key = VolumeIdentityKey {
        canonical_path: path.to_path_buf(),
        device: metadata.dev(),
        directory_id: metadata.ino(),
    };
    let probe = || macos_volume_id(path);
    #[cfg(not(test))]
    let volume_id = VOLUME_IDENTITY_MEMO.volume_id(key, std::time::Instant::now, probe)?;
    #[cfg(test)]
    let volume_id =
        VOLUME_IDENTITY_MEMO.with(|memo| memo.volume_id(key, test_volume_identity_now, probe))?;
    Ok(ExternalLibraryPhysicalIdentity {
        directory_id: directory_id_for(&volume_id, path, metadata.ino()),
        volume_id,
    })
}

/// `stat` is the cheap identity everywhere but macOS, so there is nothing to memoize.
#[cfg(not(target_os = "macos"))]
fn observed_physical_identity(
    path: &Path,
) -> Result<ExternalLibraryPhysicalIdentity, ExternalLibraryError> {
    physical_identity(path)
}

#[cfg(target_os = "macos")]
fn macos_volume_id(path: &Path) -> Result<String, ExternalLibraryError> {
    #[cfg(test)]
    TEST_MACOS_VOLUME_PROBES.with(|probes| probes.set(probes.get() + 1));
    // SceneWorks denies unsafe code in core (one reviewed Windows exception, the stamp change time). `diskutil -plist` is Apple's supported native volume
    // identity surface and returns the persistent VolumeUUID for the exact existing path (unlike
    // st_dev, which is only a mount-session number). No nearest-parent fallback is permitted.
    let df = macos_command_output(
        "df",
        std::process::Command::new("/bin/df")
            .arg("-P")
            .arg(path)
            .output(),
    )?;
    if !df.status.success() {
        return Err(ExternalLibraryError(format!(
            "df could not identify external-library mount: {}",
            String::from_utf8_lossy(&df.stderr).trim()
        )));
    }
    let df_stdout = String::from_utf8(df.stdout)
        .map_err(|error| ExternalLibraryError(format!("df output was not UTF-8: {error}")))?;
    let fields = df_stdout
        .lines()
        .last()
        .map(str::split_whitespace)
        .map(Iterator::collect::<Vec<_>>)
        .unwrap_or_default();
    if fields.len() < 6 {
        return Err(ExternalLibraryError(
            "df returned no exact external-library mount point".to_owned(),
        ));
    }
    // `diskutil` knows only disks. A network share (smbfs, afpfs, nfs) names its server in the
    // mount source instead of a `/dev` node, and that source is its durable identity.
    if let Some(volume_id) = network_share_volume_id(fields[0]) {
        return Ok(volume_id);
    }
    let mount_point = fields[5..].join(" ");
    let output = macos_command_output(
        "diskutil",
        std::process::Command::new("/usr/sbin/diskutil")
            .args(["info", "-plist"])
            .arg(&mount_point)
            .output(),
    )?;
    let compact =
        macos_volume_uuid_from_diskutil(output.status.success(), &output.stdout, &output.stderr)?;
    Ok(format!("macos-volume:{compact}"))
}

#[cfg(all(test, target_os = "macos"))]
thread_local! {
    // Volume-UUID probes this thread has spawned `df` + `diskutil` for, so a test can count the
    // probes one catalog sweep costs.
    static TEST_MACOS_VOLUME_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    // This test thread's memo, so other tests' probes neither hold its lock nor evict its entries.
    static VOLUME_IDENTITY_MEMO: VolumeIdentityMemo = VolumeIdentityMemo::default();
    // The instant this test thread's memo reads as "now", when a test pins one.
    static TEST_VOLUME_IDENTITY_NOW: std::cell::Cell<Option<std::time::Instant>> =
        const { std::cell::Cell::new(None) };
}

/// The memo's clock on this test thread: the pinned instant, if the test pinned one.
#[cfg(all(test, target_os = "macos"))]
fn test_volume_identity_now() -> std::time::Instant {
    TEST_VOLUME_IDENTITY_NOW
        .with(std::cell::Cell::get)
        .unwrap_or_else(std::time::Instant::now)
}

/// How long a probed volume UUID may be reused for an unchanged [`VolumeIdentityKey`].
#[cfg(any(target_os = "macos", test))]
const VOLUME_IDENTITY_MEMO_TTL: std::time::Duration = std::time::Duration::from_secs(5);

#[cfg(all(target_os = "macos", not(test)))]
static VOLUME_IDENTITY_MEMO: std::sync::LazyLock<VolumeIdentityMemo> =
    std::sync::LazyLock::new(VolumeIdentityMemo::default);

#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct VolumeIdentityKey {
    canonical_path: PathBuf,
    device: u64,
    directory_id: u64,
}

/// Memo of the macOS persistent volume UUID (sc-28037, GitHub #3235).
///
/// `diskutil info -plist` costs 0.1–0.8 s per call, and every catalog row, submission preflight
/// and worker pre-loader guard probes the bound library through [`probe_binding`]. Spawning it per
/// row made a 140-row `/models` sweep cost rows × diskutil latency, serialized by the ledger lock.
///
/// The memo never changes what a probe decides. The directory inode is always read fresh, and an
/// entry is reused only for the same canonical path, `st_dev` and inode, inside
/// [`VOLUME_IDENTITY_MEMO_TTL`]. A remount gets a new `st_dev`, a different directory at the path
/// gets a new inode, and the TTL bounds the one case those miss (a different disk handed the same
/// device node and inode within seconds), so disconnect and foreign-volume detection hold. Errors
/// are never cached. The lock is held across the probe, so concurrent sweeps that miss together
/// share one `diskutil` call instead of each spawning their own. The clock is read only once the
/// lock is held, so time spent waiting behind another path's probe never ages an entry.
#[cfg(any(target_os = "macos", test))]
#[derive(Default)]
struct VolumeIdentityMemo {
    entries: parking_lot::Mutex<
        std::collections::HashMap<VolumeIdentityKey, (std::time::Instant, String)>,
    >,
}

#[cfg(any(target_os = "macos", test))]
impl VolumeIdentityMemo {
    fn volume_id(
        &self,
        key: VolumeIdentityKey,
        clock: impl FnOnce() -> std::time::Instant,
        probe: impl FnOnce() -> Result<String, ExternalLibraryError>,
    ) -> Result<String, ExternalLibraryError> {
        let mut entries = self.entries.lock();
        let now = clock();
        if let Some((probed_at, volume_id)) = entries.get(&key) {
            if now.saturating_duration_since(*probed_at) < VOLUME_IDENTITY_MEMO_TTL {
                return Ok(volume_id.clone());
            }
        }
        let volume_id = probe()?;
        entries.retain(|_, (probed_at, _)| {
            now.saturating_duration_since(*probed_at) < VOLUME_IDENTITY_MEMO_TTL
        });
        entries.insert(key, (now, volume_id.clone()));
        Ok(volume_id)
    }
}

#[cfg(target_os = "macos")]
fn macos_command_output(
    command: &str,
    output: std::io::Result<std::process::Output>,
) -> Result<std::process::Output, ExternalLibraryError> {
    output.map_err(|error| {
        ExternalLibraryError(format!(
            "{command} is unavailable for external-library volume identity: {error}"
        ))
    })
}

#[cfg(target_os = "macos")]
fn macos_volume_uuid_from_diskutil(
    success: bool,
    stdout: &[u8],
    stderr: &[u8],
) -> Result<String, ExternalLibraryError> {
    if !success {
        return Err(ExternalLibraryError(format!(
            "diskutil could not identify external-library volume: {}",
            String::from_utf8_lossy(stderr).trim()
        )));
    }
    let plist = String::from_utf8(stdout.to_vec())
        .map_err(|error| ExternalLibraryError(format!("diskutil plist was not UTF-8: {error}")))?;
    let key = "<key>VolumeUUID</key>";
    let after_key = plist
        .split_once(key)
        .map(|(_, value)| value)
        .ok_or_else(|| {
            ExternalLibraryError("diskutil returned no persistent VolumeUUID".to_owned())
        })?;
    let after_key = after_key.trim_start();
    let start = after_key.strip_prefix("<string>").ok_or_else(|| {
        ExternalLibraryError("diskutil VolumeUUID had no string value".to_owned())
    })?;
    let end = start.find("</string>").ok_or_else(|| {
        ExternalLibraryError("diskutil VolumeUUID string was unterminated".to_owned())
    })?;
    let uuid = start[..end].trim().to_ascii_lowercase();
    let compact = uuid.replace('-', "");
    if compact.len() != 32
        || !compact
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(ExternalLibraryError(
            "diskutil returned an invalid persistent VolumeUUID".to_owned(),
        ));
    }
    Ok(compact)
}

#[cfg(all(unix, not(target_os = "macos")))]
fn physical_identity(path: &Path) -> Result<ExternalLibraryPhysicalIdentity, ExternalLibraryError> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(path)?;
    // A CIFS or NFS mount gets a new `st_dev` every time it is mounted, so it is identified by
    // its server and share instead. An unreadable mount table leaves the native identity.
    let network_volume_id = std::fs::read_to_string("/proc/self/mountinfo")
        .ok()
        .and_then(|mountinfo| linux_network_mount_source(&mountinfo, path))
        .and_then(|source| network_share_volume_id(&source));
    Ok(match network_volume_id {
        Some(volume_id) => ExternalLibraryPhysicalIdentity {
            directory_id: network_share_directory_id(path),
            volume_id,
        },
        None => ExternalLibraryPhysicalIdentity {
            volume_id: format!("unix-dev:{:016x}", metadata.dev()),
            directory_id: metadata.ino(),
        },
    })
}

#[cfg(windows)]
fn windows_file_information(
    path: &Path,
) -> Result<winapi_util::file::Information, ExternalLibraryError> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    let handle = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    winapi_util::file::information(&handle).map_err(|error| ExternalLibraryError(error.to_string()))
}

#[cfg(windows)]
fn physical_identity(path: &Path) -> Result<ExternalLibraryPhysicalIdentity, ExternalLibraryError> {
    // A share's volume serial and file index come from the server, which may change them, so a
    // UNC path (mapped drives canonicalize to one) is identified by its server and share instead.
    // The handle is still opened so an unreadable directory fails the same way on every volume.
    let information = windows_file_information(path)?;
    let network_volume_id = windows_unc_share_source(&path.to_string_lossy())
        .and_then(|source| network_share_volume_id(&source));
    Ok(match network_volume_id {
        Some(volume_id) => ExternalLibraryPhysicalIdentity {
            directory_id: network_share_directory_id(path),
            volume_id,
        },
        None => ExternalLibraryPhysicalIdentity {
            volume_id: format!("windows-volume:{:016x}", information.volume_serial_number()),
            directory_id: information.file_index(),
        },
    })
}

#[cfg(not(any(unix, windows)))]
fn physical_identity(
    _path: &Path,
) -> Result<ExternalLibraryPhysicalIdentity, ExternalLibraryError> {
    Err(ExternalLibraryError(
        "physical external-library identity is unsupported on this platform".to_owned(),
    ))
}

#[cfg(windows)]
fn metadata_is_reparse(metadata: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    metadata.file_attributes() & 0x0000_0400 != 0
}

#[cfg(not(windows))]
fn metadata_is_reparse(_metadata: &std::fs::Metadata) -> bool {
    false
}

/// The one canonical ordering for a requirement closure: primary first, then by repository,
/// revision, variant and files. Both the validated-closures ledger writer and its readers sort
/// through this function, so ledger equality can never diverge from write-time ordering.
fn canonical_requirement_closure(
    requirements: &[ExternalArtifactRequirement],
) -> Vec<ExternalArtifactRequirement> {
    let mut closure = requirements.to_vec();
    closure.sort_by(|left, right| {
        (
            !left.is_primary,
            &left.repository,
            &left.revision,
            &left.variant,
            &left.files,
        )
            .cmp(&(
                !right.is_primary,
                &right.repository,
                &right.revision,
                &right.variant,
                &right.files,
            ))
    });
    closure
}

/// True when the validated-closures ledger records exactly this closure — the durable proof that
/// it once validated in full on the bound physical library. This is what keeps a receipt-less
/// legacy install typed as installed-but-unavailable across a disconnect instead of degrading to
/// `Missing` (which would silently re-enter the download path).
fn closure_has_validated_ledger_record(
    store: &ExternalLibraryBindingStore,
    requirements: &[ExternalArtifactRequirement],
) -> bool {
    let Ok(closures) = store.validated_closures() else {
        return false;
    };
    let canonical = canonical_requirement_closure(requirements);
    closures.contains(&canonical)
}

fn unknown_probe() -> ExternalLibraryProbe {
    ExternalLibraryProbe {
        status: ExternalLibraryProbeStatus::Unknown,
        observed_path: None,
        observed_identity: None,
    }
}

fn is_lower_hex_32(value: &str) -> bool {
    value.len() == 32
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn now_seconds() -> Result<u64, ExternalLibraryError> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .map_err(|error| ExternalLibraryError(error.to_string()))
}

/// An app-owned resolved-local artifact that fully covers `requirements`: the primary identity
/// matches the primary requirement exactly (repository, immutable revision when recorded, and
/// variant), and every requirement's file set is present in the artifact closure. Completeness is
/// judged against the exact selected closure only — sibling variants of the same model never widen
/// or narrow the answer.
pub fn local_artifact_for_requirements(
    artifacts: &[ResolvedModelArtifact],
    requirements: &[ExternalArtifactRequirement],
) -> Option<ResolvedModelArtifact> {
    if requirements.is_empty() {
        return None;
    }
    artifacts.iter().find_map(|artifact| {
        if !matches!(&artifact.location, ArtifactLocation::ResolvedLocal { .. }) {
            return None;
        }
        let primary_identity_matches = requirements
            .iter()
            .find(|requirement| requirement.is_primary)
            .is_some_and(|primary| {
                artifact.identity.repository == primary.repository
                    && primary
                        .revision
                        .as_deref()
                        .is_none_or(|revision| artifact.identity.revision == revision)
                    && artifact.identity.variant == primary.variant
                    && artifact.closure.members.iter().any(|member| {
                        member.role == super::ArtifactMemberRole::Primary
                            && member.source == artifact.identity
                    })
            });
        let covers = primary_identity_matches
            && requirements.iter().all(|requirement| {
                let available_files = artifact
                    .closure
                    .members
                    .iter()
                    .filter(|member| {
                        member.source.repository == requirement.repository
                            && requirement
                                .revision
                                .as_deref()
                                .is_none_or(|expected| member.source.revision == expected)
                            && member.source.variant == requirement.variant
                    })
                    .flat_map(|member| {
                        member
                            .files
                            .iter()
                            .map(|file| member.source_subpath.join(&file.relative_path))
                    })
                    .collect::<std::collections::HashSet<_>>();
                requirement
                    .files
                    .iter()
                    .all(|file| available_files.contains(file))
            });
        covers.then(|| artifact.clone())
    })
}

/// The single availability resolver. Catalog listing, submission preflight, and the worker's
/// pre-loader guard all judge one exact requirement closure through this function; no route or
/// model carries its own availability logic.
///
/// The decision ladder is uniform for every model:
/// 1. an app-owned resolved-local artifact that covers the exact closure → `LocalReady`;
/// 2. an empty closure (no checkable install identity) → `Missing` — the caller's established
///    download/on-demand behavior is preserved, never a typed disconnect;
/// 3. the bound (or bindable) physical library validates every requirement → `ExternalReady`;
/// 4. the library is physically present but the closure does not validate → `Incomplete`;
/// 5. the durable binding cannot be proven present (disconnected, or a different physical volume
///    now occupies the configured path) → `InstalledExternalUnavailable`. The install receipts and
///    binding ledger are never mutated on this path, so reconnecting restores `ExternalReady`.
///
/// `receipt_backed` is the strength of the closure's install evidence. The typed
/// `InstalledExternalUnavailable` state requires PROOF the model was installed: a durable download
/// receipt, or this exact closure recorded in the validated-closures ledger (written whenever the
/// closure validated on the bound physical library — the receipt-less legacy-install path). A
/// binding alone proves only that SOME library was bound, never that THIS model was installed on
/// it, so a declared-exact closure with neither receipts nor a ledger record resolves `Missing`
/// even while the bound volume is disconnected — a manifest declaration must not manufacture a
/// typed disconnect for a model that was never installed.
pub fn resolve_model_availability(
    data_dir: &Path,
    configured_library: &Path,
    requirements: &[ExternalArtifactRequirement],
    receipt_backed: bool,
    local_artifacts: &[ResolvedModelArtifact],
) -> ModelResolution {
    if let Some(artifact) = local_artifact_for_requirements(local_artifacts, requirements) {
        if let Ok(resolution) = ModelResolution::local_ready(artifact) {
            return resolution;
        }
    }
    if requirements.is_empty() {
        return ModelResolution {
            schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
            availability: ModelAvailability::Missing,
            configured_library_path: configured_library.to_path_buf(),
            expected_library: None,
            requirements: Vec::new(),
            local_artifact: None,
            library_present: false,
        };
    }
    let not_installed = || {
        ModelResolution::not_ready(
            ModelAvailability::Missing,
            configured_library.to_path_buf(),
            requirements.to_vec(),
        )
        .unwrap_or_else(|_| {
            ModelResolution::unavailable(
                configured_library.to_path_buf(),
                None,
                requirements.to_vec(),
            )
        })
    };
    let Ok(store) = ExternalLibraryBindingStore::new(data_dir) else {
        if !receipt_backed {
            return not_installed();
        }
        return ModelResolution::unavailable(
            configured_library.to_path_buf(),
            None,
            requirements.to_vec(),
        );
    };
    let installed_evidence =
        || receipt_backed || closure_has_validated_ledger_record(&store, requirements);
    match store.bind_or_probe_validated(configured_library, requirements) {
        Ok((binding, probe)) if probe.status == ExternalLibraryProbeStatus::Available => {
            ModelResolution::external_ready(
                configured_library.to_path_buf(),
                binding.clone(),
                requirements.to_vec(),
            )
            .unwrap_or_else(|_| {
                ModelResolution::unavailable(
                    configured_library.to_path_buf(),
                    Some(binding),
                    requirements.to_vec(),
                )
            })
        }
        Ok((binding, _)) if installed_evidence() => ModelResolution::unavailable(
            configured_library.to_path_buf(),
            Some(binding),
            requirements.to_vec(),
        )
        // The probe was not Available, yet the root reads as a directory: the library is present
        // and browsable but its recorded identity disagrees. Reconnecting cannot fix that, so the
        // prompt has to offer the re-bind instead of asking for a drive that is already there.
        .with_library_present(configured_library.is_dir()),
        // The bound volume is disconnected, but nothing proves THIS model was ever installed on
        // it (no receipt, no validated-closure record): it is a missing model, and its
        // established install path must stay reachable.
        Ok(_) => not_installed(),
        Err(_) => {
            let existing_binding = store.load().ok().flatten();
            let library_is_physically_present = existing_binding.as_ref().map_or_else(
                || configured_library.is_dir(),
                |binding| {
                    probe_binding(configured_library, binding).status
                        == ExternalLibraryProbeStatus::Available
                },
            );
            if library_is_physically_present {
                ModelResolution::not_ready(
                    ModelAvailability::Incomplete,
                    configured_library.to_path_buf(),
                    requirements.to_vec(),
                )
                .unwrap_or_else(|_| {
                    ModelResolution::unavailable(
                        configured_library.to_path_buf(),
                        existing_binding.clone(),
                        requirements.to_vec(),
                    )
                })
            } else if !installed_evidence() {
                // No install proof (no receipt, no validated-closure record): nothing was ever
                // installed here regardless of whether some binding exists. The declared manifest
                // identity alone must not manufacture a typed disconnect.
                not_installed()
            } else {
                // Receipt/ledger identity is durable even while the configured source cannot be
                // opened. Keep it installed-but-unavailable; never rewrite receipts or download.
                ModelResolution::unavailable(
                    configured_library.to_path_buf(),
                    existing_binding,
                    requirements.to_vec(),
                )
                .with_library_present(configured_library.is_dir())
            }
        }
    }
}

#[cfg(test)]
#[path = "external_library_tests.rs"]
mod tests;
