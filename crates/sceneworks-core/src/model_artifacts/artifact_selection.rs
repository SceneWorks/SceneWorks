//! Data-driven selection of a job's exact artifact requirement closure.
//!
//! Manifests declaratively describe every artifact a model can load (primary weights per tier,
//! hard co-requisites, per-platform rows). This module reduces one manifest entry plus the
//! request's own selection data (worker platform, requested tier) to the exact
//! [`ExternalArtifactRequirement`] closure that one runtime load will open. It is shared by the
//! API's submission preflight/catalog listing and the worker's pre-loader guard, so both judge
//! the same closure through one code path — never a per-route or per-model reimplementation.
//!
//! Completeness rules that reviews pinned down and this module owns:
//! - the closure is computed for the **selected** platform, never the API host's platform;
//! - the closure covers the **selected** variant/tier only — sibling-variant receipts are never
//!   unioned into (or out of) the answer;
//! - receipt-recorded exact files take precedence, with declared exact (non-glob) manifest files
//!   as the fallback so never-downloaded installs still carry a checkable identity.

use super::external_library::ExternalArtifactRequirement;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The `<safe>` in the API/worker's managed `models/<safe>` download directory.
/// Both re-export this implementation so receipt paths share one compatibility spelling.
pub fn safe_download_dir(value: &str) -> String {
    let mut output = String::new();
    let mut in_replacement = false;
    for character in value.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '_' | '.' | '-') {
            output.push(character);
            in_replacement = false;
        } else if !in_replacement {
            output.push_str("__");
            in_replacement = true;
        }
    }
    let output = output.trim_matches('_').to_owned();
    if output.is_empty() {
        "download".to_owned()
    } else {
        output
    }
}

/// True when a download entry names an artifact this contract can resolve (a Hugging Face repo).
pub fn is_supported_model_download(download: &Value) -> bool {
    download.get("provider").and_then(Value::as_str) == Some("huggingface")
        && download
            .get("repo")
            .and_then(Value::as_str)
            .is_some_and(|repo| !repo.is_empty())
}

/// The null SHA a DECLARED-but-unpublished download row carries as its `revision` (sc-24112).
///
/// Schema-valid 40-hex, so the manifest still type-checks, and unmistakably not a commit — the same
/// trick git itself uses for "no object". It is rigidly paired with
/// [`is_pending_artifact_download`]: the manifest audit fails closed on a null SHA without the flag
/// AND on the flag with a real SHA, so pinning the real revision and dropping the flag is one edit
/// that cannot be half-done.
pub const PENDING_ARTIFACT_REVISION: &str = "0000000000000000000000000000000000000000";

/// True when a download row is DECLARED but its artifact is not published yet (sc-24112).
///
/// A pending row is enumerated by the catalog — the tier axis and its picker are real before the
/// bytes exist, which is what lets the memory ladder, the fit gates and the UI be built and tested
/// against the tier that is coming — but it is never queued for download, never counted as
/// installable, and never the `default`. Without this, a user picking the tier would queue a fetch
/// of a revision that does not resolve and see an opaque download failure.
pub fn is_pending_artifact_download(download: &Value) -> bool {
    download.get("pendingArtifact").and_then(Value::as_bool) == Some(true)
}

/// A tier row's `localDerivation` block (sc-22998): the tier is derived on the user's machine from
/// the `from_variant` original rather than downloaded, and the derivation must reproduce exactly
/// `weights_file` of `weights_bytes` / `weights_sha256`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalDerivation {
    pub from_variant: String,
    pub conversion: String,
    pub weights_file: String,
    pub weights_bytes: u64,
    pub weights_sha256: String,
}

/// The row's [`LocalDerivation`], if it declares one. A malformed block (a missing field) is `None`
/// here and a schema/audit failure upstream; a caller that must not treat such a row as an ordinary
/// download checks for the raw `localDerivation` key instead (see [`declares_local_derivation`]).
pub fn local_derivation(download: &Value) -> Option<LocalDerivation> {
    let block = download.get("localDerivation")?;
    let text = |key: &str| {
        block
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    };
    Some(LocalDerivation {
        from_variant: text("fromVariant")?,
        conversion: text("conversion")?,
        weights_file: text("weightsFile")?,
        weights_bytes: block.get("weightsBytes").and_then(Value::as_u64)?,
        weights_sha256: text("weightsSha256")?.to_ascii_lowercase(),
    })
}

/// True when the row carries a `localDerivation` block at all, well-formed or not. Such a row is
/// never an ordinary download: its `files` name the ORIGINAL, not the tier.
pub fn declares_local_derivation(download: &Value) -> bool {
    download.get("localDerivation").is_some()
}

fn safe_path_segment(value: &str) -> Option<&str> {
    let value = value.trim();
    (!value.is_empty()
        && value != "."
        && value != ".."
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')))
    .then_some(value)
}

/// Where a locally derived tier snapshot lives (sc-22998):
/// `<data_dir>/models/derived/<model id>/<variant>/<conversion>/`. The conversion is part of the
/// path because a different conversion writes different bytes — a snapshot from another conversion
/// is a different artifact, never this tier. `None` when any segment is not a plain path segment.
/// The deriver (the worker's audio-lane preparer, sc-22999) writes here; the catalog only reads.
pub fn local_derivation_snapshot_dir(
    data_dir: &Path,
    model_id: &str,
    variant: &str,
    derivation: &LocalDerivation,
) -> Option<PathBuf> {
    Some(
        data_dir
            .join("models")
            .join("derived")
            .join(safe_path_segment(model_id)?)
            .join(safe_path_segment(variant)?)
            .join(safe_path_segment(&derivation.conversion)?),
    )
}

/// What is at a derived tier's snapshot location.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DerivedSnapshotState {
    /// Nothing has been derived there.
    Absent,
    /// The weights file matches the pinned size and SHA-256.
    Verified,
    /// Something is there, but it is not the pinned derivation (why).
    Invalid(String),
}

type DigestKey = (PathBuf, u64, Option<std::time::SystemTime>);

/// SHA-256 of `path`, memoized per (path, size, mtime) for the life of the process, so a catalog
/// read does not re-hash a multi-GB derived weights file that has not changed.
fn memoized_file_sha256(path: &Path, len: u64) -> std::io::Result<String> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<BTreeMap<DigestKey, String>>> =
        std::sync::OnceLock::new();
    let modified = std::fs::metadata(path)?.modified().ok();
    let key = (path.to_path_buf(), len, modified);
    let cache = CACHE.get_or_init(Default::default);
    if let Some(hit) = cache.lock().ok().and_then(|map| map.get(&key).cloned()) {
        return Ok(hit);
    }
    let digest = crate::hashing::sha256_file(path)?;
    if let Ok(mut map) = cache.lock() {
        map.insert(key, digest.clone());
    }
    Ok(digest)
}

/// Resolve the immutable receipt and all the files the selected Ideogram 4.6 catalog row names.
/// A derived row consumes the original snapshot, whose receipt records its source variant.
pub fn ideogram46_snapshot_dir(data_dir: &Path, row: &Value) -> Result<PathBuf, String> {
    let tier = row
        .pointer("/localDerivation/fromVariant")
        .or_else(|| row.get("variant"))
        .and_then(Value::as_str)
        .ok_or("Ideogram 4.6 download is missing its variant")?;
    let repo = row.get("repo").and_then(Value::as_str).unwrap_or("");
    let revision = row.get("revision").and_then(Value::as_str).unwrap_or("");
    let dir = crate::produced_artifacts::huggingface_receipt_weights_dir_at_revision(
        data_dir,
        repo,
        revision,
        Some(crate::image_request::ideogram46::ID),
        Some(tier),
    )
    .ok_or_else(|| {
        format!("Install Ideogram 4.6 Dev {tier} from pinned {repo}@{revision} in Model Manager")
    })?;
    // The catalog uses exact files for these releases. A partial receipt cannot silently re-use
    // another precision or cause the provider to discover a newer Hub revision.
    for file in row
        .get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let name = file
            .as_str()
            .ok_or_else(|| "Invalid model member".to_owned())?;
        let path = dir.join(name);
        if !path.is_file() {
            return Err(format!("Reinstall Ideogram 4.6 Dev {tier}; missing {name}"));
        }
        crate::produced_artifacts::flux3_snapshot_member(&dir, &path, false)?;
    }
    Ok(dir)
}

/// The pinned affine manifest names every runtime, agreement and notice file. Recheck its
/// content when any member changes and reuse a successful verification while their stamps match.
/// The production catalog pin for one locally converted Ideogram 4.6 tier.
pub fn ideogram46_catalog_pack(
    tier: crate::image_request::ideogram46_artifacts::AffineTier,
) -> Option<LocalDerivation> {
    use crate::image_request::{ideogram46, ideogram46_artifacts as artifacts};
    crate::registry::builtin_model_spec(ideogram46::ID)?
        .product
        .fields
        .get("downloads")?
        .as_array()?
        .iter()
        .filter(|row| {
            row["variant"] == tier.label()
                && row["repo"] == artifacts::BF16_SOURCE_REPO
                && row["revision"] == artifacts::BF16_SOURCE_REVISION
                && row["coRequisite"] != true
        })
        .filter_map(local_derivation)
        .find(|derivation| {
            derivation.from_variant == "bf16"
                && derivation.conversion == tier.conversion_id()
                && derivation.weights_file == artifacts::PACK_MANIFEST
        })
}

/// Convert the gated BF16 source on CPU, then publish both verified components together.
/// The caller owns the destination parent and its cleanup.
pub fn prepare_ideogram46_affine_pack(
    source: &Path,
    destination: &Path,
    tier: crate::image_request::ideogram46_artifacts::AffineTier,
) -> Result<(), String> {
    use crate::image_request::ideogram46_artifacts::pack_dev_snapshot;
    let derivation = ideogram46_catalog_pack(tier).ok_or_else(|| {
        format!(
            "Ideogram 4.6 {} requires a qualified conversion manifest",
            tier.label()
        )
    })?;
    let parent = destination
        .parent()
        .ok_or("Ideogram affine package has no destination parent")?;
    let staging = tempfile::Builder::new()
        .prefix(".ideogram-pack-")
        .tempdir_in(parent)
        .map_err(|error| error.to_string())?;
    let pack = staging.path().join("pack");
    pack_dev_snapshot(source, &pack, tier).map_err(|error| error.to_string())?;
    match derived_snapshot_state(&pack, &derivation) {
        DerivedSnapshotState::Verified => (),
        DerivedSnapshotState::Absent => {
            return Err("Ideogram affine converter produced no package".to_owned())
        }
        DerivedSnapshotState::Invalid(reason) => {
            return Err(format!(
                "Ideogram 4.6 {} pack does not match the catalog: {reason}",
                tier.label()
            ));
        }
    }
    if std::fs::symlink_metadata(destination).is_ok() {
        return Err("Ideogram affine package destination already exists".to_owned());
    }
    std::fs::rename(&pack, destination).map_err(|error| error.to_string())
}

fn verified_ideogram46_pack(
    dir: &Path,
    derivation: &LocalDerivation,
    tier: crate::image_request::ideogram46_artifacts::AffineTier,
) -> Result<(), String> {
    use crate::image_request::ideogram46_artifacts::{verify_dev_pack, PACK_MANIFEST};
    if derivation.weights_file != PACK_MANIFEST {
        return Err("Ideogram affine conversion requires its pinned pack manifest".to_owned());
    }
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(dir.join(PACK_MANIFEST)).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let files = manifest
        .get("files")
        .and_then(Value::as_object)
        .ok_or("Ideogram affine pack is missing its file inventory")?;
    // Include each directory so adding a foreign member invalidates the native inventory check.
    let mut names = std::collections::BTreeSet::from([PACK_MANIFEST]);
    for name in files.keys() {
        crate::safe_path::resolve_local_file(dir, name).map_err(|error| error.to_string())?;
        names.insert(name.as_str());
        let mut parent = Path::new(name).parent();
        while let Some(folder) = parent
            .and_then(Path::to_str)
            .filter(|path| !path.is_empty())
        {
            names.insert(folder);
            parent = Path::new(folder).parent();
        }
    }
    let names: Vec<_> = names.into_iter().collect();
    let root_modified = || {
        std::fs::metadata(dir)
            .and_then(|md| md.modified())
            .map_err(|e| e.to_string())
    };
    let root_stamp = root_modified()?;
    let stamp = crate::download_receipt::resolved_files_tree_stamp(dir, &names)
        .map_err(|e| e.to_string())?;
    type PackStamp = (String, String, std::time::SystemTime);
    static VERIFIED: std::sync::OnceLock<std::sync::Mutex<BTreeMap<PathBuf, PackStamp>>> =
        std::sync::OnceLock::new();
    let cache = VERIFIED.get_or_init(Default::default);
    let identity = (derivation.weights_sha256.clone(), stamp, root_stamp);
    if cache
        .lock()
        .ok()
        .is_some_and(|cache| cache.get(dir) == Some(&identity))
    {
        return Ok(());
    }
    verify_dev_pack(dir, tier).map_err(|e| e.to_string())?;
    if crate::download_receipt::resolved_files_tree_stamp(dir, &names).map_err(|e| e.to_string())?
        != identity.1
        || root_modified()? != root_stamp
    {
        return Err("Ideogram affine package changed during verification".to_owned());
    }
    if let Ok(mut cache) = cache.lock() {
        cache.insert(dir.to_owned(), identity);
    }
    Ok(())
}

/// Verify the catalog-pinned artifact. For an Ideogram affine pack the artifact is a manifest
/// covering both native components and their license files.
pub fn derived_snapshot_state(dir: &Path, derivation: &LocalDerivation) -> DerivedSnapshotState {
    let Some(file_name) = safe_path_segment(&derivation.weights_file) else {
        return DerivedSnapshotState::Invalid(format!(
            "weights file name '{}' is not a plain file name",
            derivation.weights_file
        ));
    };
    if !dir.is_dir() {
        return DerivedSnapshotState::Absent;
    }
    let weights = dir.join(file_name);
    let Ok(metadata) = std::fs::metadata(&weights) else {
        return DerivedSnapshotState::Invalid(format!("{file_name} is missing"));
    };
    if !metadata.is_file() || metadata.len() != derivation.weights_bytes {
        return DerivedSnapshotState::Invalid(format!(
            "{file_name} is {} bytes, the pinned derivation is {}",
            metadata.len(),
            derivation.weights_bytes
        ));
    }
    match memoized_file_sha256(&weights, metadata.len()) {
        Ok(digest) if digest == derivation.weights_sha256 => {
            match crate::image_request::ideogram46_affine_conversion(&derivation.conversion) {
                Some(tier) => verified_ideogram46_pack(dir, derivation, tier)
                    .map_or_else(DerivedSnapshotState::Invalid, |()| {
                        DerivedSnapshotState::Verified
                    }),
                None => DerivedSnapshotState::Verified,
            }
        }
        Ok(digest) => DerivedSnapshotState::Invalid(format!(
            "{file_name} hashes to {digest}, the pinned derivation is {}",
            derivation.weights_sha256
        )),
        Err(error) => DerivedSnapshotState::Invalid(format!("{file_name} is unreadable: {error}")),
    }
}

/// True when a download entry is a co-requisite dependency (sc-9696): fetched ALONGSIDE the
/// primary download rather than as a pick-one alternate.
pub fn is_co_requisite_download(download: &Value) -> bool {
    download.get("coRequisite").and_then(Value::as_bool) == Some(true)
}

/// Whether a co-requisite row is scoped to ONE quant tier (sc-14980).
pub fn co_requisite_variant(download: &Value) -> Option<String> {
    download
        .get("variant")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase)
}

/// Drop download rows whose `platforms` list excludes `os`. Rows without a `platforms` key apply
/// everywhere. A manifest with no platform-scoped row at all is left untouched.
pub fn retain_downloads_for_os(model: &mut Value, os: &str) {
    let Some(downloads) = model.get_mut("downloads").and_then(Value::as_array_mut) else {
        return;
    };
    if !downloads
        .iter()
        .any(|entry| entry.get("platforms").is_some())
    {
        return;
    }
    downloads.retain(|entry| download_matches_os(entry, os));
}

pub(crate) fn download_matches_os(download: &Value, os: &str) -> bool {
    download
        .get("platforms")
        .and_then(Value::as_array)
        .is_none_or(|platforms| {
            platforms
                .iter()
                .any(|platform| platform.as_str() == Some(os))
        })
}

/// Whether this entry declares a required download for the worker's OS. Optional components do
/// not replace the resident base of a local checkpoint.
pub fn has_required_model_downloads_for_os(entry: &Value, os: &str) -> bool {
    entry
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|download| {
            is_supported_model_download(download)
                && !is_pending_artifact_download(download)
                && download_matches_os(download, os)
                && download.get("required").and_then(Value::as_str) != Some("soft")
        })
}

/// The declared size of one download row: the row's own `estimatedSizeBytes` /
/// `downloadSizeBytes` / `sizeBytes` (in that order), then the same keys on the model as legacy
/// fallback. The catalog's per-variant `downloadSizeBytes` and memory guidance both read this.
pub fn manifest_download_size_bytes(model: &Value, download: &Value) -> Option<u64> {
    const SIZE_FIELDS: [&str; 3] = ["estimatedSizeBytes", "downloadSizeBytes", "sizeBytes"];
    SIZE_FIELDS
        .iter()
        .find_map(|field| {
            download
                .get(*field)
                .and_then(crate::payload_util::json_size_to_u64)
        })
        .or_else(|| {
            SIZE_FIELDS.iter().find_map(|field| {
                model
                    .get(*field)
                    .and_then(crate::payload_util::json_size_to_u64)
            })
        })
}

/// A producer can mark an artifact replacement as mandatory at the model or download-row level.
/// An ordinary revision bump preserves the existing compatible-install policy.
pub fn breaking_revision_required(model: &Value, download: &Value) -> bool {
    model.get("breaking").and_then(Value::as_bool) == Some(true)
        || download.get("breaking").and_then(Value::as_bool) == Some(true)
}

/// The model's canonical (default-or-first) primary download entry.
pub fn model_download(model: &Value) -> Option<Value> {
    let downloads = model.get("downloads")?.as_array()?;
    let mut fallback = None;
    for download in downloads {
        if !is_supported_model_download(download) || is_co_requisite_download(download) {
            continue;
        }
        fallback.get_or_insert(download);
        if download.get("default").and_then(Value::as_bool) == Some(true) {
            return Some(download.clone());
        }
    }
    fallback.cloned()
}

/// The primary download entry whose `variant` matches `variant` (case-insensitive).
pub fn model_download_for_variant(model: &Value, variant: &str) -> Option<Value> {
    let downloads = model.get("downloads")?.as_array()?;
    let wanted = variant.trim().to_ascii_lowercase();
    downloads
        .iter()
        .find(|download| {
            is_supported_model_download(download)
                && !is_co_requisite_download(download)
                && download
                    .get("variant")
                    .and_then(Value::as_str)
                    .map(|value| value.trim().to_ascii_lowercase())
                    .as_deref()
                    == Some(wanted.as_str())
        })
        .cloned()
}

/// Every provider-supported co-requisite download row of `model`.
pub fn model_co_requisite_downloads(model: &Value) -> Vec<Value> {
    model
        .get("downloads")
        .and_then(Value::as_array)
        .map(|downloads| {
            downloads
                .iter()
                .filter(|download| {
                    is_co_requisite_download(download) && is_supported_model_download(download)
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

/// Every co-requisite row that applies to `variant` (sc-14980) — tier-agnostic rows always apply,
/// a tier-scoped row only to its own tier — INCLUDING every option of every choice group
/// ([`co_requisite_choice`]). Install-state checks read this, because any installed option of a
/// group satisfies it; what an install QUEUES is [`model_co_requisite_downloads_for_selection`].
pub fn model_co_requisite_downloads_for_variant_all_options(
    model: &Value,
    variant: Option<&str>,
) -> Vec<Value> {
    let wanted = variant.map(|value| value.trim().to_ascii_lowercase());
    model_co_requisite_downloads(model)
        .into_iter()
        .filter(
            |download| match (co_requisite_variant(download), wanted.as_deref()) {
                (None, _) => true,
                (Some(_), None) => true,
                (Some(row), Some(wanted)) => row == wanted,
            },
        )
        .collect()
}

/// The co-requisite downloads that apply to `variant` (sc-14980), with every choice group
/// ([`co_requisite_choice`], sc-22998) narrowed to its DEFAULT option. A model without choice rows
/// gets exactly [`model_co_requisite_downloads_for_variant_all_options`].
///
/// A group whose default is malformed (none, or several — the manifest audit forbids both) keeps
/// every option rather than silently dropping a dependency the load may need.
pub fn model_co_requisite_downloads_for_variant(
    model: &Value,
    variant: Option<&str>,
) -> Vec<Value> {
    let rows = model_co_requisite_downloads_for_variant_all_options(model, variant);
    let defaults = default_choice_options(&rows);
    rows.into_iter()
        .filter(|row| match co_requisite_choice(row) {
            None => true,
            Some(choice) => match defaults.get(&choice.group) {
                Some(Some(option)) => *option == choice.option,
                Some(None) | None => true,
            },
        })
        .collect()
}

/// One option of a user choice among co-requisites (sc-22998): YuE2's decoder is the group
/// `decoder` with the options `standard` (default) and `legacy`. Declared by a co-requisite row's
/// `choice` block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoRequisiteChoice {
    pub group: String,
    pub option: String,
    pub default: bool,
}

/// The choice a co-requisite row is an option of, if any.
pub fn co_requisite_choice(download: &Value) -> Option<CoRequisiteChoice> {
    if !is_co_requisite_download(download) {
        return None;
    }
    let choice = download.get("choice")?.as_object()?;
    let group = choice.get("group")?.as_str()?.trim();
    let option = choice.get("option")?.as_str()?.trim();
    if group.is_empty() || option.is_empty() {
        return None;
    }
    Some(CoRequisiteChoice {
        group: group.to_owned(),
        option: option.to_owned(),
        default: choice.get("default").and_then(Value::as_bool) == Some(true),
    })
}

/// Per group: `Some(option)` when exactly one option is the default, `None` when the declaration
/// is malformed (no default, or several).
fn default_choice_options(rows: &[Value]) -> BTreeMap<String, Option<String>> {
    let mut defaults: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for choice in rows.iter().filter_map(co_requisite_choice) {
        let entry = defaults.entry(choice.group).or_default();
        if choice.default {
            entry.push(choice.option);
        }
    }
    defaults
        .into_iter()
        .map(|(group, mut options)| {
            let option = (options.len() == 1).then(|| options.remove(0));
            (group, option)
        })
        .collect()
}

/// Why a requested co-requisite choice cannot be honoured. Never answered by substituting another
/// option: the caller refuses the request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoRequisiteChoiceError {
    /// The model declares no choice group of this name.
    UnknownGroup {
        group: String,
        declared: Vec<String>,
    },
    /// The group declares no such option.
    UnknownOption {
        group: String,
        option: String,
        declared: Vec<String>,
    },
    /// The request left the group unset and the manifest does not declare exactly one default.
    NoSingleDefault { group: String },
}

impl std::fmt::Display for CoRequisiteChoiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownGroup { group, declared } => write!(
                f,
                "this model has no '{group}' choice (it declares: {})",
                if declared.is_empty() {
                    "none".to_owned()
                } else {
                    declared.join(", ")
                }
            ),
            Self::UnknownOption {
                group,
                option,
                declared,
            } => write!(
                f,
                "'{option}' is not a '{group}' option of this model (options: {})",
                declared.join(", ")
            ),
            Self::NoSingleDefault { group } => write!(
                f,
                "the '{group}' choice declares no single default option; name one explicitly"
            ),
        }
    }
}

impl std::error::Error for CoRequisiteChoiceError {}

/// Resolve every choice group the model's co-requisites for `variant` declare to exactly one
/// option: the requested one, else the group's default. `requested` keys and values are matched
/// exactly (trimmed); an unknown group or option is an error, never a fallback to another option.
pub fn resolve_co_requisite_choices(
    model: &Value,
    variant: Option<&str>,
    requested: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>, CoRequisiteChoiceError> {
    let rows = model_co_requisite_downloads_for_variant_all_options(model, variant);
    let mut options: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for choice in rows.iter().filter_map(co_requisite_choice) {
        options.entry(choice.group).or_default().push(choice.option);
    }
    for (group, option) in requested {
        let group = group.trim();
        let Some(declared) = options.get(group) else {
            return Err(CoRequisiteChoiceError::UnknownGroup {
                group: group.to_owned(),
                declared: options.keys().cloned().collect(),
            });
        };
        if !declared.iter().any(|candidate| candidate == option.trim()) {
            return Err(CoRequisiteChoiceError::UnknownOption {
                group: group.to_owned(),
                option: option.trim().to_owned(),
                declared: declared.clone(),
            });
        }
    }
    let defaults = default_choice_options(&rows);
    options
        .keys()
        .map(|group| {
            let requested_option = requested
                .iter()
                .find(|(key, _)| key.trim() == group)
                .map(|(_, option)| option.trim().to_owned());
            match requested_option.or_else(|| defaults.get(group).cloned().flatten()) {
                Some(option) => Ok((group.clone(), option)),
                None => Err(CoRequisiteChoiceError::NoSingleDefault {
                    group: group.clone(),
                }),
            }
        })
        .collect()
}

/// How much of a co-requisite row's snapshot is on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoRequisitePresence {
    /// Every declared file is cached.
    Installed,
    /// Some, but not all, declared files are cached: a started install of this option.
    Incomplete,
    /// Nothing of it is cached.
    Absent,
}

/// The co-requisite rows whose state gates an install (sc-22998): every non-choice row, plus ONE row
/// per choice group. That row is, in order: the first INSTALLED option (the group is satisfied);
/// else the first INCOMPLETE option — the one the user already started, so a repair completes it
/// rather than fetching a different decoder; else the group's default option (what a fresh install
/// fetches). A group with a malformed default and nothing on disk keeps every option, so nothing is
/// reported satisfied that is not. Order is preserved.
pub fn co_requisite_rows_gating_install(
    rows: Vec<Value>,
    presence: impl Fn(&Value) -> CoRequisitePresence,
) -> Vec<Value> {
    let mut installed: BTreeMap<String, String> = BTreeMap::new();
    let mut started: BTreeMap<String, String> = BTreeMap::new();
    for row in &rows {
        if let Some(choice) = co_requisite_choice(row) {
            match presence(row) {
                CoRequisitePresence::Installed => {
                    installed.entry(choice.group).or_insert(choice.option);
                }
                CoRequisitePresence::Incomplete => {
                    started.entry(choice.group).or_insert(choice.option);
                }
                CoRequisitePresence::Absent => {}
            }
        }
    }
    let defaults = default_choice_options(&rows);
    rows.into_iter()
        .filter(|row| match co_requisite_choice(row) {
            None => true,
            Some(choice) => match installed
                .get(&choice.group)
                .or_else(|| started.get(&choice.group))
            {
                Some(option) => *option == choice.option,
                None => match defaults.get(&choice.group) {
                    Some(Some(option)) => *option == choice.option,
                    Some(None) | None => true,
                },
            },
        })
        .collect()
}

/// The option of each choice group an install/REPAIR request that names no choice should fetch
/// (sc-22998): the group's [`co_requisite_rows_gating_install`] row — an installed or partially
/// installed option wins over the default, so repairing a half-downloaded legacy decoder completes
/// it instead of fetching the standard one. Groups the request names keep the request's option.
pub fn co_requisite_choices_for_repair(
    model: &Value,
    variant: Option<&str>,
    requested: &BTreeMap<String, String>,
    presence: impl Fn(&Value) -> CoRequisitePresence,
) -> BTreeMap<String, String> {
    let mut choices = requested.clone();
    for row in co_requisite_rows_gating_install(
        model_co_requisite_downloads_for_variant_all_options(model, variant),
        presence,
    ) {
        if let Some(choice) = co_requisite_choice(&row) {
            if !requested.keys().any(|group| group.trim() == choice.group) {
                choices.entry(choice.group).or_insert(choice.option);
            }
        }
    }
    choices
}

/// The co-requisite downloads an install of `variant` with the resolved `choices` queues: every
/// non-choice row for the tier, plus exactly the chosen option of each group. `choices` must come
/// from [`resolve_co_requisite_choices`]; a group it does not name keeps no option.
pub fn model_co_requisite_downloads_for_selection(
    model: &Value,
    variant: Option<&str>,
    choices: &BTreeMap<String, String>,
) -> Vec<Value> {
    model_co_requisite_downloads_for_variant_all_options(model, variant)
        .into_iter()
        .filter(|row| match co_requisite_choice(row) {
            None => true,
            Some(choice) => choices.get(&choice.group) == Some(&choice.option),
        })
        .collect()
}

fn string_array_field(payload: &Value, field: &str) -> Vec<String> {
    payload
        .get(field)
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Match the manifest/download glob contract: default `glob` options, ASCII case-folded
/// only on Windows. Malformed patterns never match.
pub fn pattern_matches(pattern: &str, value: &str) -> bool {
    let (pattern, value) = if cfg!(windows) {
        (pattern.to_ascii_lowercase(), value.to_ascii_lowercase())
    } else {
        (pattern.to_owned(), value.to_owned())
    };
    glob::Pattern::new(&pattern).is_ok_and(|pattern| pattern.matches(&value))
}

/// An empty allow-list permits every path; otherwise any matching pattern permits it.
pub fn allow_pattern_matches(path: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return true;
    }
    patterns
        .iter()
        .any(|pattern| pattern_matches(pattern, path))
}

/// The tier/variant the request actually selected, from the request's own data: an explicit
/// `variant`, an advanced `quantTier`, or the advanced `mlxQuantize` bit width. This is
/// request-shape vocabulary, never a model-name mapping.
pub fn requested_runtime_variant(payload: &Map<String, Value>) -> Option<String> {
    crate::resolved_options::RouteOptionFacts::from_payload_syntax(payload)
        .requested_runtime_variant(payload.get("variant").and_then(Value::as_str))
}

/// Select from already-bound request fields. Numeric-string compatibility and defaults must be
/// resolved by the portable option owner before this pure artifact choice is called.
pub fn requested_runtime_variant_typed(
    variant: Option<&str>,
    quant_tier: Option<&str>,
    mlx_quantize: Option<i64>,
) -> Option<String> {
    if let Some(variant) = variant.map(str::trim).filter(|value| !value.is_empty()) {
        return Some(variant.to_ascii_lowercase());
    }
    if let Some(tier) = quant_tier.map(str::trim).filter(|value| !value.is_empty()) {
        return Some(tier.to_ascii_lowercase());
    }
    let bits = mlx_quantize?;
    Some(
        match bits {
            1..=4 => "q4",
            5..=8 => "q8",
            _ => "bf16",
        }
        .to_owned(),
    )
}

/// The tier a job's model carrier `slot` (holding catalog model `model_id`) was admitted with, read
/// from the job's own payload. The API's portable admission freezes its source binding from this,
/// and the worker's portable guard re-derives the closure it verifies from the SAME function, so
/// the two can never select different tiers:
///
/// * a training job's base model: the plan's base tier (an explicitly opted-in QLoRA target trains
///   its frozen `advanced.baseTier`, defaulting to `q4` on LTX and `bf16` elsewhere; LTX-2.5 / the
///   MLX LTX kernel train the packed `q4`; MiniMax-H3-Image trains its plan's `advanced.baseTier`,
///   `bf16` when absent; every other base trains `bf16`);
/// * a MiniMax-H3-Image prompt expansion's expander (`modelManifestEntry`): its frozen `peTier`;
/// * anything else: the request's explicit tier ([`requested_runtime_variant`]).
///
/// `Ok(None)` leaves the caller's implicit rule (the catalog default, or the installed standard
/// tier the binding froze). `Err` names a malformed training plan.
pub fn admitted_runtime_variant(
    job_type: &crate::contracts::JobType,
    payload: &Map<String, Value>,
    slot: &str,
    model_id: &str,
) -> Result<Option<String>, String> {
    use crate::contracts::JobType;
    if matches!(job_type, JobType::LoraTrain | JobType::ControlTraining) {
        let target = payload
            .get("plan")
            .and_then(|plan| plan.get("target"))
            .and_then(Value::as_object)
            .ok_or("training plan has no canonical target")?;
        let base = target
            .get("baseModel")
            .and_then(Value::as_str)
            .ok_or("training plan has no base model")?;
        if base == model_id {
            let kernel = target
                .get("kernel")
                .and_then(Value::as_str)
                .ok_or("training plan has no native kernel")?;
            let advanced = payload
                .get("plan")
                .and_then(|plan| plan.pointer("/config/advanced"))
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let tier = if crate::training::supports_qlora_quantized_base(kernel, base)
                && crate::training::qlora_quantized_base_opt_in(&advanced)
                    .map_err(|error| error.detail)?
            {
                let default_tier = if base == "ltx_2_5" || kernel == "ltx_mlx_lora" {
                    "q4"
                } else {
                    "bf16"
                };
                crate::training::qlora_base_tier(&advanced)?.unwrap_or(default_tier)
            } else if base == "ltx_2_5" || kernel == "ltx_mlx_lora" {
                "q4"
            } else if crate::training::is_minimax_h3_image_training_kernel(kernel) {
                crate::training::minimax_h3_image_base_tier(&advanced)?.unwrap_or("bf16")
            } else {
                "bf16"
            };
            return Ok(Some(tier.to_owned()));
        }
        return Ok(requested_runtime_variant(payload));
    }
    if *job_type == JobType::PromptRefine && slot == "modelManifestEntry" {
        if let Some(tier) = payload
            .get(crate::contracts::MINIMAX_H3_IMAGE_PE_TIER_KEY)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|tier| !tier.is_empty())
        {
            return Ok(Some(tier.to_ascii_lowercase()));
        }
    }
    Ok(requested_runtime_variant(payload))
}

/// Reduce a manifest entry to the exact primary tier and hard co-requisites a worker on
/// `platform` will load. The public catalog may retain every installable tier, but source
/// availability is a runtime decision and must never union receipts from sibling variants or
/// filter co-requisites by the API host OS.
pub fn selected_model_artifact_closure(
    model: &Value,
    platform: &str,
    requested_variant: Option<&str>,
) -> Value {
    select_model_artifact_closure(model, platform, requested_variant, None, false)
}

/// [`selected_model_artifact_closure`] with each co-requisite choice group narrowed to the
/// option `choices` names (sc-22998) instead of its default. `choices` must come from
/// [`resolve_co_requisite_choices`]; a group it leaves out contributes no option.
pub fn selected_model_artifact_closure_with_choices(
    model: &Value,
    platform: &str,
    requested_variant: Option<&str>,
    choices: &BTreeMap<String, String>,
) -> Value {
    select_model_artifact_closure(model, platform, requested_variant, Some(choices), false)
}

/// Select the exact sources a queued job will open, including request-selected companion sources.
pub fn selected_portable_model_artifact_closure(
    model: &Value,
    backend: &str,
    platform: &str,
    requested_variant: Option<&str>,
    payload: &Map<String, Value>,
) -> Result<Value, String> {
    let model_id = model.get("id").and_then(Value::as_str);
    let route = crate::resolved_options::RouteOptionFacts::from_payload_syntax(payload);
    let options = PortableArtifactOptions {
        conv_rot: route.conv_rot_selected(),
        yue2_decoder: if model_id == Some("yue2") {
            payload
                .get("yue2")
                .filter(|block| !block.is_null())
                .map(|block| {
                    block
                        .as_object()
                        .ok_or("YuE2 request block is not an object")?
                        .get("decoder")
                        .filter(|decoder| !decoder.is_null())
                        .map(|decoder| {
                            decoder
                                .as_str()
                                .map(str::to_owned)
                                .ok_or("YuE2 decoder choice is not a string")
                        })
                        .transpose()
                })
                .transpose()?
                .flatten()
        } else {
            None
        },
        component: None,
        training: false,
    };
    selected_portable_model_artifact_closure_resolved(
        model,
        backend,
        platform,
        requested_variant,
        payload,
        &options,
    )
}

/// Companion artifact choices derived once from the shared resolved request. The route/device
/// check remains with the source selector; YuE2's decoder choice is a typed option.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PortableArtifactOptions {
    pub conv_rot: bool,
    pub yue2_decoder: Option<String>,
    /// The one catalog component (`componentId`) the job opens from this carrier, set by
    /// [`Self::for_job`]. `None` selects the carrier's runtime tier closure.
    pub component: Option<String>,
    /// Whether this job selects a training base, set by [`Self::for_job`].
    pub training: bool,
}

impl PortableArtifactOptions {
    /// Apply the job's model source policy. Admission and the worker both call this before
    /// selecting a closure, so they freeze and verify the same files.
    pub fn for_job(mut self, job_type: &crate::contracts::JobType, model_id: Option<&str>) -> Self {
        use crate::contracts::JobType;
        self.training = matches!(job_type, JobType::LoraTrain | JobType::ControlTraining);
        self.component = model_id
            .and_then(|model_id| job_component_scope(job_type, model_id))
            .map(str::to_owned);
        self
    }
}

/// The one catalog component a job opens from its model carrier, when that is not the carrier's
/// runtime tier. RefMod creation (single or batch) encodes with the MiniMax-H3 VAE encoder alone: it
/// loads neither the DiT nor the text encoder (SW-6062 E2), so it binds only the component that
/// holds it, from whichever model supplies it (SW-7370).
pub fn job_component_scope(
    job_type: &crate::contracts::JobType,
    model_id: &str,
) -> Option<&'static str> {
    use crate::contracts::JobType;
    matches!(job_type, JobType::RefModCreate | JobType::RefModBatchCreate)
        .then(|| crate::refmod::refmod_encoder_source(model_id))
        .flatten()
        .map(|source| source.component_id)
}

/// The closure of a job that opens one component of a carrier ([`job_component_scope`]): that
/// component's row for `platform`, alone and as the closure's primary. Its pinned repository,
/// revision and file selectors are the catalog's own; only its role changes, because it is the
/// only source the job loads.
fn component_artifact_closure(
    model: &Value,
    platform: &str,
    component: &str,
) -> Result<Value, String> {
    let mut selected = model.clone();
    retain_downloads_for_os(&mut selected, platform);
    let mut rows = selected
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|row| row.get("componentId").and_then(Value::as_str) == Some(component))
        .filter(|row| is_supported_model_download(row))
        .cloned();
    let (Some(mut row), None) = (rows.next(), rows.next()) else {
        return Err(format!(
            "the catalog declares no single {component} component for {platform}"
        ));
    };
    if let Some(fields) = row.as_object_mut() {
        fields.remove("coRequisite");
    }
    if let Some(object) = selected.as_object_mut() {
        object.insert("downloads".to_owned(), Value::Array(vec![row]));
    }
    Ok(selected)
}

/// A Krea 2 Turbo transformer-only tier (INT8-ConvRot, W4A8) together with the pinned dense
/// `SceneWorks/krea-2-turbo-mlx` `bf16/` base it loads its tokenizer, text encoder, VAE and config
/// from, marked as a co-requisite under `component_id`.
fn krea_tier_with_dense_base(
    model: &Value,
    platform: &str,
    variant: &str,
    repo: &str,
    component_id: &str,
    label: &str,
) -> Result<Value, String> {
    let mut available = model.clone();
    retain_downloads_for_os(&mut available, platform);
    let base = available
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|row| {
            row.get("repo").and_then(Value::as_str) == Some("SceneWorks/krea-2-turbo-mlx")
                && row.get("variant").and_then(Value::as_str) == Some("bf16")
                && row.get("revision").and_then(Value::as_str).is_some()
                && row.get("files").and_then(Value::as_array).is_some()
        })
        .ok_or_else(|| format!("{label} has no pinned bf16 base declaration"))?;
    let mut base = base.clone();
    let fields = base
        .as_object_mut()
        .ok_or_else(|| format!("{label} base declaration is invalid"))?;
    fields.insert("coRequisite".to_owned(), Value::Bool(true));
    fields.insert(
        "componentId".to_owned(),
        Value::String(component_id.to_owned()),
    );
    let mut selected = selected_model_artifact_closure(model, platform, Some(variant));
    let downloads = selected
        .get_mut("downloads")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| format!("{label} has no selected downloads"))?;
    if !downloads.iter().any(|row| {
        row.get("repo").and_then(Value::as_str) == Some(repo)
            && row.get("variant").and_then(Value::as_str) == Some(variant)
            && !is_co_requisite_download(row)
    }) {
        return Err(format!("{label} checkpoint is unavailable on this route"));
    }
    downloads.push(base);
    Ok(selected)
}

pub fn selected_portable_model_artifact_closure_resolved(
    model: &Value,
    backend: &str,
    platform: &str,
    requested_variant: Option<&str>,
    payload: &Map<String, Value>,
    options: &PortableArtifactOptions,
) -> Result<Value, String> {
    let selected = select_portable_model_artifact_closure_resolved(
        model,
        backend,
        platform,
        requested_variant,
        payload,
        options,
    )?;
    let current_builtin = model
        .get("id")
        .and_then(Value::as_str)
        .and_then(crate::builtin_manifests::builtin_model_entry)
        .filter(|entry| {
            entry.get("breaking").and_then(Value::as_bool) == Some(true)
                || entry
                    .get("downloads")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .any(|row| row.get("breaking").and_then(Value::as_bool) == Some(true))
        });
    if let Some(entry) = current_builtin {
        let mut current = Value::Object(entry.clone());
        retain_downloads_for_os(&mut current, platform);
        validate_breaking_revision_selection(&current, &selected)?;
    } else {
        validate_breaking_revision_selection(&selected, &selected)?;
    }
    Ok(selected)
}

fn validate_breaking_revision_selection(current: &Value, selected: &Value) -> Result<(), String> {
    let current_rows = current
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten();
    let selected_rows = selected
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten();
    for row in selected_rows.clone() {
        let revision = row.get("revision").and_then(Value::as_str);
        let immutable =
            revision.is_some_and(|value| super::validate_immutable_revision(value).is_ok());
        fn variant(row: &Value) -> &str {
            row.get("variant")
                .and_then(Value::as_str)
                .unwrap_or("default")
        }
        let matches_slot = |candidate: &Value| {
            if !is_supported_model_download(candidate) || variant(candidate) != variant(row) {
                return false;
            }
            let same_source_slot = candidate.get("repo") == row.get("repo")
                && candidate.get("files") == row.get("files");
            if same_source_slot
                || candidate
                    .get("componentId")
                    .is_some_and(|component| row.get("componentId") == Some(component))
            {
                return true;
            }
            // Component-only transfers and synthetic base co-requisites may change the role
            // of a declaration. Exact source/component matches above preserve their policy.
            !is_co_requisite_download(candidate)
                && !is_co_requisite_download(row)
                && candidate.get("componentId").is_none()
                && row.get("componentId").is_none()
        };
        let superseded = current_rows
            .clone()
            .filter(|candidate| {
                matches_slot(candidate) && breaking_revision_required(current, candidate)
            })
            .any(|candidate| {
                candidate.get("revision") != row.get("revision")
                    || candidate.get("repo") != row.get("repo")
                    || !immutable
            });
        // Anonymous co-requisites have no persisted component id. If the frozen source no
        // longer has any current match and an unmatched mandatory replacement exists in the
        // same variant, require a new request. An unchanged sibling is already reconciled.
        let unresolved_replacement = is_co_requisite_download(row)
            && row.get("componentId").is_none()
            && !current_rows.clone().any(matches_slot)
            && current_rows.clone().any(|candidate| {
                is_supported_model_download(candidate)
                    && is_co_requisite_download(candidate)
                    && candidate.get("componentId").is_none()
                    && variant(candidate) == variant(row)
                    && breaking_revision_required(current, candidate)
                    && !selected_rows.clone().any(|other| {
                        is_co_requisite_download(other)
                            && other.get("componentId").is_none()
                            && variant(other) == variant(candidate)
                            && other.get("repo") == candidate.get("repo")
                            && other.get("files") == candidate.get("files")
                    })
            });
        if superseded
            || unresolved_replacement
            || (breaking_revision_required(selected, row) && !immutable)
        {
            return Err(format!("{} ({}) requires its current immutable download because an older revision was marked unusable. Download the current tier and start a new job.",
                row.get("repo").and_then(Value::as_str).unwrap_or("model"), variant(row)));
        }
    }
    Ok(())
}

fn select_portable_model_artifact_closure_resolved(
    model: &Value,
    backend: &str,
    platform: &str,
    requested_variant: Option<&str>,
    payload: &Map<String, Value>,
    options: &PortableArtifactOptions,
) -> Result<Value, String> {
    if let Some(component) = options.component.as_deref() {
        return component_artifact_closure(model, platform, component);
    }
    let model_id = model.get("id").and_then(Value::as_str);
    if model_id == payload.get("model").and_then(Value::as_str)
        && crate::portable_sources::krea_convrot_requested_resolved(
            model_id.unwrap_or_default(),
            backend,
            platform,
            options.conv_rot,
        )
    {
        return krea_tier_with_dense_base(
            model,
            platform,
            crate::portable_sources::KREA_CONVROT_VARIANT,
            "SceneWorks/krea-2-turbo-int8-convrot",
            "krea_convrot_base",
            "Krea ConvRot",
        );
    }
    // SW-6135: the W4A8 tier is the same shape as ConvRot — a transformer-only checkpoint whose
    // tokenizer / Qwen3-VL text encoder / VAE / config come from the pinned dense bf16 base — so it
    // freezes its checkpoint together with that base as a co-requisite.
    if model_id == payload.get("model").and_then(Value::as_str)
        && crate::portable_sources::krea_w4a8_requested_resolved(
            model_id.unwrap_or_default(),
            backend,
            platform,
            requested_variant,
        )
    {
        return krea_tier_with_dense_base(
            model,
            platform,
            crate::portable_sources::KREA_W4A8_VARIANT,
            crate::portable_sources::KREA_W4A8_REPO,
            "krea_w4a8_base",
            "Krea W4A8",
        );
    }
    if model_id != Some("yue2") {
        // Native LTX training opens the selected base tier. Generation companions belong to
        // the generation closure. Catalog clip preparation binds its own encoder separately.
        let primary_only = options.training
            && model_id.is_some_and(|id| {
                id.starts_with("ltx")
                    && payload
                        .get("plan")
                        .and_then(|plan| plan.pointer("/target/baseModel"))
                        .and_then(Value::as_str)
                        == Some(id)
            });
        return Ok(select_model_artifact_closure(
            model,
            platform,
            requested_variant,
            None,
            primary_only,
        ));
    }
    let mut requested = BTreeMap::new();
    if let Some(decoder) = options.yue2_decoder.as_deref() {
        requested.insert("decoder".to_owned(), decoder.to_owned());
    }
    let choices = resolve_co_requisite_choices(model, requested_variant, &requested)
        .map_err(|error| error.to_string())?;
    Ok(selected_model_artifact_closure_with_choices(
        model,
        platform,
        requested_variant,
        &choices,
    ))
}

pub fn selected_portable_requirements_for_model(
    model: &Value,
    backend: &str,
    platform: &str,
    requested_variant: Option<&str>,
    payload: &Map<String, Value>,
    data_dir: &Path,
) -> Result<SelectedRequirements, String> {
    let selected = selected_portable_model_artifact_closure(
        model,
        backend,
        platform,
        requested_variant,
        payload,
    )?;
    Ok(selected_requirements_for_closure(&selected, data_dir))
}

#[allow(clippy::too_many_arguments)]
pub fn selected_portable_requirements_for_model_resolved(
    model: &Value,
    backend: &str,
    platform: &str,
    requested_variant: Option<&str>,
    payload: &Map<String, Value>,
    options: &PortableArtifactOptions,
    data_dir: &Path,
    binding: Option<&super::portable_binding::PortableModelBinding>,
) -> Result<SelectedRequirements, String> {
    let selected = selected_portable_model_artifact_closure_resolved(
        model,
        backend,
        platform,
        requested_variant,
        payload,
        options,
    )?;
    if binding.is_none()
        && selected
            .get("downloads")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .any(|row| breaking_revision_required(&selected, row))
    {
        return Err("A mandatory model revision requires verified model source admission. Download the current tier and start a new job.".to_owned());
    }
    Ok(selected_requirements_for_closure(&selected, data_dir)
        .with_admitted_primary(binding, &selected))
}

/// Installed base components opened alongside an imported checkpoint. The imported checkpoint
/// remains the job's primary source; this closure supplies the separate resident-base plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentBaseShape {
    FullTier,
    KreaImportedCompanions,
    ComponentsOnly,
}

pub struct PlanBackedResidentBase {
    pub family: &'static str,
    pub base_model_id: &'static str,
    pub tier: &'static str,
    pub shape: ResidentBaseShape,
}

pub const PLAN_BACKED_RESIDENT_BASE_MODELS: &[PlanBackedResidentBase] = &[PlanBackedResidentBase {
    family: "krea_2",
    base_model_id: "krea_2_turbo",
    tier: "bf16",
    shape: ResidentBaseShape::KreaImportedCompanions,
}];

pub fn selected_resident_base_closure_for_row(
    base_entry: &Value,
    tier: &str,
    shape: ResidentBaseShape,
    platform: &str,
) -> Option<Value> {
    match shape {
        ResidentBaseShape::FullTier => Some(selected_model_artifact_closure(
            base_entry,
            platform,
            Some(tier),
        )),
        ResidentBaseShape::KreaImportedCompanions => {
            let mut closure = selected_model_artifact_closure(base_entry, platform, Some(tier));
            let transformer = format!("{tier}/transformer/*");
            // The imported checkpoint owns the transformer weights. Only its architecture
            // config belongs to the resident companion snapshot.
            for download in closure.get_mut("downloads")?.as_array_mut()? {
                for selector in download.get_mut("files")?.as_array_mut()? {
                    if selector.as_str() == Some(transformer.as_str()) {
                        *selector = Value::String(format!("{tier}/transformer/config.json"));
                    }
                }
            }
            Some(closure)
        }
        ResidentBaseShape::ComponentsOnly => {
            let mut platform_entry = base_entry.clone();
            retain_downloads_for_os(&mut platform_entry, platform);
            let mut rows: Vec<Value> = Vec::new();
            for download in model_co_requisite_downloads_for_variant(&platform_entry, Some(tier))
                .into_iter()
                .filter(|download| download.get("required").and_then(Value::as_str) != Some("soft"))
            {
                let repository = download.get("repo").and_then(Value::as_str)?;
                let files = download.get("files").and_then(Value::as_array)?;
                match rows
                    .iter_mut()
                    .find(|held| held.get("repo").and_then(Value::as_str) == Some(repository))
                {
                    Some(held) => held
                        .get_mut("files")?
                        .as_array_mut()?
                        .extend(files.iter().cloned()),
                    None => rows.push(download),
                }
            }
            // Requirements need one primary, but this is a component of the imported job. Do
            // not put the base model id on the synthetic entry: component receipts can be written
            // by any sibling Mage card.
            rows.first_mut()?.as_object_mut()?.remove("coRequisite");
            Some(serde_json::json!({ "downloads": rows }))
        }
    }
}

pub fn selected_resident_base_closure(entry: &Value, platform: &str) -> Option<Value> {
    let family = entry.get("family")?.as_str()?.trim();
    let row = PLAN_BACKED_RESIDENT_BASE_MODELS
        .iter()
        .find(|row| row.family == family)?;
    let base =
        Value::Object(crate::builtin_manifests::builtin_model_entry(row.base_model_id)?.clone());
    selected_resident_base_closure_for_row(&base, row.tier, row.shape, platform)
}

/// The installed closure for an imported route. A full-tier Krea install receipt can also list
/// the turnkey transformer, which the imported route never opens.
pub fn selected_resident_base_requirements(
    closure: &Value,
    shape: ResidentBaseShape,
    data_dir: &Path,
) -> SelectedRequirements {
    let mut selected = selected_requirements_for_closure(closure, data_dir);
    if shape == ResidentBaseShape::KreaImportedCompanions {
        if let Some(download) = model_download(closure) {
            let selectors = string_array_field(&download, "files");
            if let Some(primary) = selected.requirements.iter_mut().find(|row| row.is_primary) {
                primary.files.retain(|file| {
                    file.to_str()
                        .is_some_and(|file| allow_pattern_matches(file, &selectors))
                });
                if primary.files.is_empty() {
                    selected.requirements.clear();
                    selected.receipt_backed = false;
                }
            }
        }
    }
    selected
}

/// The same selected rows, represented as supplemental members of the imported model binding.
pub fn resident_base_component_downloads(closure: &Value) -> Vec<Value> {
    closure
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|row| is_supported_model_download(row))
        .filter(|row| row.get("required").and_then(Value::as_str) != Some("soft"))
        .cloned()
        .map(|mut row| {
            row.as_object_mut()
                .expect("selected download is an object")
                .insert("coRequisite".to_owned(), Value::Bool(true));
            row
        })
        .collect()
}

fn select_model_artifact_closure(
    model: &Value,
    platform: &str,
    requested_variant: Option<&str>,
    choices: Option<&BTreeMap<String, String>>,
    primary_only: bool,
) -> Value {
    let mut selected = model.clone();
    retain_downloads_for_os(&mut selected, platform);
    let primary = requested_variant
        .and_then(|variant| model_download_for_variant(&selected, variant))
        .or_else(|| model_download(&selected));
    let selected_variant = primary
        .as_ref()
        .and_then(|download| download.get("variant"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut downloads = primary.into_iter().collect::<Vec<_>>();
    if !primary_only {
        let co_requisites = match choices {
            None => {
                model_co_requisite_downloads_for_variant(&selected, selected_variant.as_deref())
            }
            Some(choices) => model_co_requisite_downloads_for_selection(
                &selected,
                selected_variant.as_deref(),
                choices,
            ),
        };
        downloads.extend(
            co_requisites.into_iter().filter(|download| {
                download.get("required").and_then(Value::as_str) != Some("soft")
            }),
        );
    }
    if let Some(object) = selected.as_object_mut() {
        object.insert("downloads".to_owned(), Value::Array(downloads));
    }
    selected
}

struct ReceiptFileSet {
    files: Vec<String>,
    revision: Option<String>,
    variant: Option<String>,
}

fn receipt_entries(managed_path: &Path) -> Vec<Value> {
    let Ok(bytes) = std::fs::read(managed_path.join(".sceneworks-download-complete.json")) else {
        return Vec::new();
    };
    let Ok(receipt) = serde_json::from_slice::<Value>(&bytes) else {
        return Vec::new();
    };
    receipt
        .get("receipts")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| vec![receipt])
}

fn receipt_file_sets(
    managed_path: &Path,
    repo: &str,
    model_id: Option<&str>,
) -> Vec<ReceiptFileSet> {
    receipt_entries(managed_path)
        .into_iter()
        .filter_map(|entry| {
            if entry.get("repo").and_then(Value::as_str) != Some(repo) {
                return None;
            }
            // Shared repos back multiple catalog cards. A model-specific receipt protects only
            // the card that produced it; receipts predating modelId remain generic.
            if let (Some(expected), Some(actual)) =
                (model_id, entry.get("modelId").and_then(Value::as_str))
            {
                if actual != expected {
                    return None;
                }
            }
            let files = entry
                .get("resolvedFiles")?
                .as_array()?
                .iter()
                .filter_map(Value::as_str)
                .filter(|file| !crate::download_receipt::is_candle_device_format_cache_path(file))
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let revision = entry
                .get("snapshotRevision")
                .and_then(Value::as_str)
                .filter(|revision| !revision.trim().is_empty())
                .map(str::to_owned);
            let variant = entry
                .get("variant")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned);
            (!files.is_empty()).then_some(ReceiptFileSet {
                files,
                revision,
                variant,
            })
        })
        .collect()
}

/// Requirements recovered from durable install receipts for the (already tier/platform-selected)
/// closure `model`. Receipts record the exact resolved file set of each completed install, so
/// this is the strongest install identity available: it survives a disconnected library without
/// re-reading a single artifact byte.
pub fn receipt_requirements_for_model(
    model: &Value,
    data_dir: &Path,
) -> Vec<ExternalArtifactRequirement> {
    let model_id = model.get("id").and_then(Value::as_str);
    let mut requirements = Vec::new();
    let downloads: Vec<_> = model
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|download| is_supported_model_download(download))
        .collect();
    for download in &downloads {
        if is_co_requisite_download(download)
            && download.get("required").and_then(Value::as_str) == Some("soft")
        {
            continue;
        }
        let Some(repo) = download.get("repo").and_then(Value::as_str) else {
            continue;
        };
        let managed = data_dir.join("models").join(safe_download_dir(repo));
        let receipt_model_id = (!is_co_requisite_download(download))
            .then_some(model_id)
            .flatten();
        let variant = download
            .get("variant")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("default")
            .to_owned();
        let declared_files = string_array_field(download, "files");
        for receipt in receipt_file_sets(&managed, repo, receipt_model_id) {
            if breaking_revision_required(model, download)
                && !download
                    .get("revision")
                    .and_then(Value::as_str)
                    .is_some_and(|revision| {
                        super::validate_immutable_revision(revision).is_ok()
                            && receipt.revision.as_deref() == Some(revision)
                    })
            {
                continue;
            }
            // Component installs share the primary's model/repository/variant receipt key.
            // If a receipt fits a sibling component instead of this primary row, let the exact
            // primary declaration supply its files. Shared LICENSE/README files do not prove
            // that the transformer was recorded. Preserve stale primary receipts otherwise.
            let sibling_component_receipt = !is_co_requisite_download(download)
                && !declared_files.is_empty()
                && !receipt
                    .files
                    .iter()
                    .all(|file| allow_pattern_matches(file, &declared_files))
                && downloads.iter().any(|sibling| {
                    if !is_co_requisite_download(sibling)
                        || sibling.get("repo").and_then(Value::as_str) != Some(repo)
                        || sibling
                            .get("variant")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|value| !value.is_empty())
                            .unwrap_or("default")
                            != variant
                    {
                        return false;
                    }
                    let files = string_array_field(sibling, "files");
                    !files.is_empty()
                        && receipt
                            .files
                            .iter()
                            .all(|file| allow_pattern_matches(file, &files))
                });
            // A receipt belongs to this row only when its recorded variant matches, or — for
            // legacy variant-less receipts — when its files fall inside this row's declared
            // patterns. Sibling-tier receipts never leak into the selected closure.
            if sibling_component_receipt || receipt
                .variant
                .as_deref()
                .is_some_and(|receipt_variant| receipt_variant != variant)
                || (receipt.variant.is_none()
                    && !declared_files.is_empty()
                    && !receipt
                        .files
                        .iter()
                        .any(|file| allow_pattern_matches(file, &declared_files)))
                // A co-requisite row reads receipts without a model id, so any receipt in its
                // repository can reach it, including the primary's when both rows share one
                // snapshot (sc-27985: MOSS-Image SFT's `moss-shared-snapshot` row inherited the
                // transformer receipt and lost its own text encoder and VAE files). It belongs to
                // the row only when every recorded file is one the row declares.
                || (is_co_requisite_download(download)
                    && !declared_files.is_empty()
                    && !receipt
                        .files
                        .iter()
                        .all(|file| allow_pattern_matches(file, &declared_files)))
            {
                continue;
            }
            let requirement = ExternalArtifactRequirement {
                repository: repo.to_owned(),
                revision: receipt.revision,
                variant: variant.clone(),
                files: receipt.files.into_iter().map(PathBuf::from).collect(),
                is_primary: !is_co_requisite_download(download),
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

/// Requirements the manifest itself declares exactly: an immutable revision and a concrete
/// (non-glob) file list. This is the fallback identity for installs that predate receipts.
pub fn declared_exact_requirements_for_model(model: &Value) -> Vec<ExternalArtifactRequirement> {
    let mut requirements = Vec::new();
    for download in model
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|download| is_supported_model_download(download))
        .filter(|download| download.get("required").and_then(Value::as_str) != Some("soft"))
    {
        let Some(repository) = download.get("repo").and_then(Value::as_str) else {
            continue;
        };
        let Some(revision) = download
            .get("revision")
            .and_then(Value::as_str)
            .filter(|revision| {
                revision.len() == 40
                    && revision
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            })
        else {
            continue;
        };
        let files = string_array_field(download, "files");
        if files.is_empty()
            || files.iter().any(|file| {
                file.bytes()
                    .any(|byte| matches!(byte, b'*' | b'?' | b'[' | b']'))
            })
        {
            continue;
        }
        requirements.push(ExternalArtifactRequirement {
            repository: repository.to_owned(),
            revision: Some(revision.to_owned()),
            variant: download
                .get("variant")
                .and_then(Value::as_str)
                .unwrap_or("default")
                .to_owned(),
            files: files.into_iter().map(PathBuf::from).collect(),
            is_primary: !is_co_requisite_download(download),
        });
    }
    requirements
}

/// One selected requirement closure plus the strength of its install evidence. Only
/// receipt-backed closures prove a completed installation; a declared-exact closure carries a
/// checkable identity but proves nothing about install state, so it must never produce the
/// typed "installed — external library unavailable" condition on its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedRequirements {
    pub requirements: Vec<ExternalArtifactRequirement>,
    /// True when at least one requirement came from a durable download receipt.
    pub receipt_backed: bool,
}

impl SelectedRequirements {
    /// A portable job has already frozen its primary revision and concrete file ledger. An
    /// older install receipt for the same repository and tier remains install evidence, but
    /// cannot select a different snapshot or file layout for that job. The worker still verifies
    /// this admitted member against the selected manifest and the local bytes before loading it.
    /// Unbound jobs and local (digest-backed) primaries keep the ordinary receipt policy.
    fn with_admitted_primary(
        mut self,
        binding: Option<&super::portable_binding::PortableModelBinding>,
        selected_manifest: &Value,
    ) -> Self {
        use super::portable_binding::PortableSourceIdentity;
        use super::ArtifactMemberRole;

        let Some((member, identity)) = binding.and_then(|binding| {
            binding.members.iter().find_map(|member| {
                if member.role != ArtifactMemberRole::Primary {
                    return None;
                }
                let row = selected_manifest_download_for_member(member, selected_manifest, false)?;
                // The receipt may be old, but it must never be replaced with an incomplete
                // binding. Every selected selector still needs a concrete admitted file.
                if !row.get("files")?.as_array()?.iter().all(|selector| {
                    selector.as_str().is_some_and(|selector| {
                        glob::Pattern::new(selector).is_ok_and(|pattern| {
                            member
                                .files
                                .iter()
                                .any(|file| pattern.matches(&file.relative_path.to_string_lossy()))
                        })
                    })
                }) {
                    return None;
                }
                match &member.source {
                    PortableSourceIdentity::Revision { identity } => Some((member, identity)),
                    _ => None,
                }
            })
        }) else {
            return self;
        };
        for requirement in self.requirements.iter_mut().filter(|requirement| {
            requirement.is_primary
                && requirement.repository == identity.repository
                && requirement.variant == identity.variant
        }) {
            requirement.revision = Some(identity.revision.clone());
            requirement.files = member
                .files
                .iter()
                .map(|file| file.relative_path.clone())
                .collect();
        }
        self
    }
}

/// Whether a frozen revision member belongs to a selected manifest download row. Shared by
/// receipt reconciliation and worker verification so a binding cannot authorize itself merely
/// by replacing an older receipt. Raw conversions may privately pin an unversioned source row.
pub fn selected_manifest_row_covers_member(
    member: &super::portable_binding::PortableArtifactMember,
    selected: &Value,
    raw_conversion_primary: bool,
) -> bool {
    selected_manifest_download_for_member(member, selected, raw_conversion_primary).is_some()
}

fn selected_manifest_download_for_member<'a>(
    member: &super::portable_binding::PortableArtifactMember,
    selected: &'a Value,
    raw_conversion_primary: bool,
) -> Option<&'a Value> {
    use super::portable_binding::PortableSourceIdentity;
    use super::ArtifactMemberRole;

    let PortableSourceIdentity::Revision { identity } = &member.source else {
        return None;
    };
    selected
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|row| row.get("required").and_then(Value::as_str) != Some("soft"))
        .find(|row| {
            let raw_primary = raw_conversion_primary
                && member.role == ArtifactMemberRole::Primary
                && row.get("revision").is_none()
                && row.get("files").is_none();
            if row.get("repo").and_then(Value::as_str) != Some(identity.repository.as_str())
                || !raw_primary
                    && row.get("revision").and_then(Value::as_str)
                        != Some(identity.revision.as_str())
                || !raw_primary
                    && row
                        .get("variant")
                        .and_then(Value::as_str)
                        .unwrap_or("default")
                        != identity.variant
                || (member.role == ArtifactMemberRole::Primary) != !is_co_requisite_download(row)
            {
                return false;
            }
            if raw_primary {
                return true;
            }
            let Some(selectors) = row.get("files").and_then(Value::as_array) else {
                return false;
            };
            selectors.is_empty()
                || member.files.iter().all(|file| {
                    selectors.iter().filter_map(Value::as_str).any(|selector| {
                        glob::Pattern::new(selector).is_ok_and(|pattern| {
                            pattern.matches(&file.relative_path.to_string_lossy())
                        })
                    })
                })
        })
}

/// The exact selected requirement closure for one (already tier/platform-selected) manifest
/// closure: receipt-backed requirements first, declared-exact fallbacks for rows without a
/// receipt, canonically ordered with the primary first. Returns an empty closure when the model
/// carries no checkable install identity (no receipt and no exact declaration) or when the
/// closure would not contain exactly one primary.
pub fn selected_requirements_for_closure(
    selected: &Value,
    data_dir: &Path,
) -> SelectedRequirements {
    let mut requirements = receipt_requirements_for_model(selected, data_dir);
    let receipt_backed = !requirements.is_empty();
    for declared in declared_exact_requirements_for_model(selected) {
        // A co-requisite row is covered only when an existing requirement of the same identity
        // already holds every declared file: several co-requisite rows can share a repository and
        // variant with different files (MOSS's `moss-dmd-lora` / `-time` / `-dataspace`), and
        // matching on identity alone kept only the first (sc-27985). A primary receipt stays
        // authoritative even when the current manifest lists different files, so a still-usable
        // install never gains a second primary.
        if !requirements.iter().any(|requirement| {
            requirement.repository == declared.repository
                && requirement.variant == declared.variant
                && requirement.is_primary == declared.is_primary
                && (declared.is_primary
                    || declared
                        .files
                        .iter()
                        .all(|file| requirement.files.contains(file)))
        }) {
            requirements.push(declared);
        }
    }
    if requirements
        .iter()
        .filter(|requirement| requirement.is_primary)
        .count()
        != 1
    {
        return SelectedRequirements {
            requirements: Vec::new(),
            receipt_backed: false,
        };
    }
    requirements.sort_by(|left, right| {
        (
            !left.is_primary,
            &left.repository,
            &left.variant,
            &left.files,
        )
            .cmp(&(
                !right.is_primary,
                &right.repository,
                &right.variant,
                &right.files,
            ))
    });
    SelectedRequirements {
        requirements,
        receipt_backed,
    }
}

/// The schema version of [`LocalCacheEligibility`], so a client can branch on shape rather than
/// on the presence of individual keys.
pub const LOCAL_CACHE_ELIGIBILITY_SCHEMA_VERSION: u32 = 1;

/// How much of a model the resolved model cache can ever serve from a local copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalCacheCoverage {
    /// Everything the selected closure needs can be held locally.
    Full,
    /// The primary can be held locally, but part of the declared closure never enters it, so a
    /// request that needs the excluded part still reads from the source library.
    Partial,
    /// Nothing can be served locally, however much of it is copied.
    None,
}

/// Why a model's local copy cannot cover it. Typed so the UI branches on the reason instead of
/// parsing prose, which is the same discipline `ModelAvailability` established.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalCacheExclusion {
    /// The model declares `required: "soft"` co-requisites. Closure selection drops them
    /// (`selected_model_artifact_closure`, `receipt_requirements_for_model`,
    /// `declared_exact_requirements_for_model`), so they are never promoted and never served
    /// locally, while the primary is — which is exactly how a "local copy" badge over-promises.
    OptionalComponentsExcluded,
    /// A requirement carries no recorded snapshot revision, which makes its WHOLE repository
    /// unserveable from the local tier: with no revision there is no pair to compare coverage
    /// against. Promotion can still build the bundle, so such a model can occupy cache bytes it
    /// will never be served from.
    UnpinnedRevision,
}

/// What a model's local copy can and cannot cover, and why (sc-19712 F-5).
///
/// The epic's acceptance criteria require unsupported artifact classes to be identified in the
/// product rather than silently bypassed. Before this, a model with soft co-requisites or a
/// revision-less requirement showed the same "local copy" affordance as a fully cacheable one and
/// the exclusion was visible only as a `resolved_cache_local_tier_not_selected` log line.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LocalCacheEligibility {
    pub schema_version: u32,
    pub coverage: LocalCacheCoverage,
    /// `None` exactly when `coverage` is [`LocalCacheCoverage::Full`].
    pub reason: Option<LocalCacheExclusion>,
    /// A short sentence naming what is excluded. Supporting copy, never the thing to branch on.
    pub detail: Option<String>,
}

impl LocalCacheEligibility {
    fn full() -> Self {
        Self {
            schema_version: LOCAL_CACHE_ELIGIBILITY_SCHEMA_VERSION,
            coverage: LocalCacheCoverage::Full,
            reason: None,
            detail: None,
        }
    }

    fn excluded(coverage: LocalCacheCoverage, reason: LocalCacheExclusion, detail: String) -> Self {
        Self {
            schema_version: LOCAL_CACHE_ELIGIBILITY_SCHEMA_VERSION,
            coverage,
            reason: Some(reason),
            detail: Some(detail),
        }
    }
}

/// True when the model declares at least one optional (`required: "soft"`) co-requisite download.
/// These are filtered out of every requirement closure this module builds, so they can never be
/// promoted — the check is deliberately made against the RAW entry rather than a selected closure,
/// because by the time selection has run the evidence is already gone.
pub fn declares_optional_co_requisites(model: &Value) -> bool {
    model
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|download| {
            is_co_requisite_download(download)
                && download.get("required").and_then(Value::as_str) == Some("soft")
        })
}

/// The one judgement of what a model's local copy can cover, shared by every surface that shows it.
///
/// Ordering matters: an unpinned revision beats an excluded optional component, because it is the
/// stronger statement — a model can be excluded on both counts (a real install of `qwen_image` is),
/// and reporting "some components are excluded" for something that can serve nothing at all would
/// still over-promise.
pub fn local_cache_eligibility_for_model(
    model: &Value,
    platform: &str,
    requested_variant: Option<&str>,
    data_dir: &Path,
) -> LocalCacheEligibility {
    let selected = selected_requirements_for_model(model, platform, requested_variant, data_dir);
    if let Some(unpinned) = selected
        .requirements
        .iter()
        .find(|requirement| requirement.revision.is_none())
    {
        return LocalCacheEligibility::excluded(
            LocalCacheCoverage::None,
            LocalCacheExclusion::UnpinnedRevision,
            format!(
                "No snapshot revision was recorded for {}, so no local copy of this model can be \
                 used and it will always load from the model library.",
                unpinned.repository
            ),
        );
    }
    if declares_optional_co_requisites(model) {
        return LocalCacheEligibility::excluded(
            LocalCacheCoverage::Partial,
            LocalCacheExclusion::OptionalComponentsExcluded,
            "Optional components of this model are never copied locally, so a request that needs \
             one still reads from the model library."
                .to_owned(),
        );
    }
    LocalCacheEligibility::full()
}

/// One-call composition: select the exact closure for (`platform`, `requested_variant`), then
/// compute its requirement list. This is the function the API seam and the worker guard share.
pub fn selected_requirements_for_model(
    model: &Value,
    platform: &str,
    requested_variant: Option<&str>,
    data_dir: &Path,
) -> SelectedRequirements {
    let selected = selected_model_artifact_closure(model, platform, requested_variant);
    selected_requirements_for_closure(&selected, data_dir)
}

/// [`selected_requirements_for_model`] for a request that names co-requisite choices
/// (sc-22998: a YuE2 job that decodes with the legacy VAE). `choices` must come from
/// [`resolve_co_requisite_choices`].
pub fn selected_requirements_for_model_with_choices(
    model: &Value,
    platform: &str,
    requested_variant: Option<&str>,
    choices: &BTreeMap<String, String>,
    data_dir: &Path,
) -> SelectedRequirements {
    let selected =
        selected_model_artifact_closure_with_choices(model, platform, requested_variant, choices);
    selected_requirements_for_closure(&selected, data_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn admitted_primary_replaces_only_compatible_complete_receipt_requirements() {
        use crate::model_artifacts::portable_binding::{
            canonical_authored_options_sha256, PortableArtifactFile, PortableArtifactMember,
            PortableModelBinding, PortableSourceIdentity,
        };
        use crate::model_artifacts::{ArtifactIdentity, ArtifactMemberRole};

        let old_revision = "a".repeat(40);
        let new_revision = "b".repeat(40);
        let selected = json!({"downloads": [{
            "provider": "huggingface", "repo": "guardfx/updated", "variant": "q4",
            "revision": new_revision, "files": ["q4-full/config.json", "q4-full/model-*.safetensors"],
        }]});
        let old = SelectedRequirements {
            requirements: vec![
                ExternalArtifactRequirement {
                    repository: "guardfx/updated".to_owned(),
                    revision: Some(old_revision.clone()),
                    variant: "q4".to_owned(),
                    files: vec!["q4/model.safetensors".into()],
                    is_primary: true,
                },
                ExternalArtifactRequirement {
                    repository: "guardfx/decoder".to_owned(),
                    revision: Some(old_revision.clone()),
                    variant: "default".to_owned(),
                    files: vec!["decoder.safetensors".into()],
                    is_primary: false,
                },
            ],
            receipt_backed: true,
        };
        let binding = PortableModelBinding::new(
            "modelManifestEntries/0",
            "m",
            "cpu",
            "q4",
            Some("q4".to_owned()),
            canonical_authored_options_sha256(&json!({})).unwrap(),
            vec![PortableArtifactMember {
                role: ArtifactMemberRole::Primary,
                component_id: None,
                source: PortableSourceIdentity::Revision {
                    identity: ArtifactIdentity::pinned("guardfx/updated", &new_revision, "q4")
                        .unwrap(),
                },
                tier: Some("q4".to_owned()),
                files: ["q4-full/config.json", "q4-full/model-00001.safetensors"]
                    .into_iter()
                    .map(|path| PortableArtifactFile {
                        relative_path: path.into(),
                        size_bytes: 7,
                        sha256: format!("sha256:{}", "c".repeat(64)),
                    })
                    .collect(),
            }],
        )
        .unwrap();
        let updated = old.clone().with_admitted_primary(Some(&binding), &selected);
        assert_eq!(
            updated.requirements[0].revision.as_deref(),
            Some(new_revision.as_str())
        );
        assert_eq!(
            updated.requirements[0].files,
            binding.members[0]
                .files
                .iter()
                .map(|file| file.relative_path.clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            updated.requirements[1], old.requirements[1],
            "co-requisites are not replaced"
        );
        assert!(updated.receipt_backed);
        assert_eq!(old.clone().with_admitted_primary(None, &selected), old);

        let mut incomplete = binding.clone();
        incomplete.members[0].files.pop();
        assert_eq!(
            old.clone()
                .with_admitted_primary(Some(&incomplete), &selected),
            old
        );
        for (field, value) in [
            ("revision", json!(old_revision)),
            ("repo", json!("guardfx/another")),
            ("variant", json!("q8")),
            ("files", json!(["q4-full/config.json"])),
            ("coRequisite", json!(true)),
        ] {
            let mut different = selected.clone();
            different["downloads"][0][field] = value;
            assert_eq!(
                old.clone()
                    .with_admitted_primary(Some(&binding), &different),
                old,
                "{field}"
            );
        }
    }

    /// SW-7202 AC3 ("a user who picks either tier downloads only that tier"): installing q4 or q8
    /// of the MiniMax-H3-Image prompt expander or of the Qwen3.8 27B describer plans, on every OS,
    /// exactly that tier's own row in the OS's layout plus the entry's tier-agnostic co-requisites
    /// (the expander's upstream `prompt/` files and both models' block drafts) — never another
    /// tier's row. These are the calls `POST /api/v1/models/:id/download` makes after narrowing
    /// the catalog to its host: `model_download_for_variant`, then
    /// `resolve_co_requisite_choices` and `model_co_requisite_downloads_for_selection`.
    #[test]
    fn installing_a_qwen38_tier_plans_only_that_tier_and_its_co_requisites_on_every_os() {
        let folder = |row: &Value| -> String {
            let files: Vec<&str> = row["files"]
                .as_array()
                .expect("the row names files")
                .iter()
                .filter_map(Value::as_str)
                .collect();
            let folders: std::collections::BTreeSet<&str> = files
                .iter()
                .map(|file| file.split_once('/').map_or("", |(dir, _)| dir))
                .collect();
            assert_eq!(folders.len(), 1, "one folder per tier row: {row}");
            folders.into_iter().next().unwrap().to_owned()
        };
        for (os, layout) in [("macos", "mlx"), ("windows", "candle"), ("linux", "candle")] {
            for (id, tier_repo) in [
                ("minimax_h3_image_pe", "SceneWorks/minimax-h3-image-pe"),
                (
                    "vision_describe_qwen3_8_27b",
                    if layout == "mlx" {
                        "SceneWorks/qwen3.8-27b-abliterated-mlx"
                    } else {
                        "SceneWorks/qwen3.8-27b-abliterated-candle"
                    },
                ),
            ] {
                let mut model = Value::Object(
                    crate::builtin_manifests::builtin_model_entry(id)
                        .unwrap_or_else(|| panic!("{id} ships"))
                        .clone(),
                );
                retain_downloads_for_os(&mut model, os);
                let all_co_requisites = model_co_requisite_downloads(&model);
                assert!(
                    !all_co_requisites.is_empty(),
                    "{id}: co-requisites declared"
                );
                if id == "minimax_h3_image_pe" {
                    assert!(
                        all_co_requisites
                            .iter()
                            .any(|row| row["componentId"] == "prompt"),
                        "{id}: the prompt files are a co-requisite"
                    );
                }
                for tier in ["q4", "q8"] {
                    let other = if tier == "q4" { "q8" } else { "q4" };
                    let expected_folder = match (id, layout) {
                        ("minimax_h3_image_pe", "candle") => format!("candle-{tier}-full"),
                        _ => format!("{tier}-full"),
                    };
                    let primary = model_download_for_variant(&model, tier)
                        .unwrap_or_else(|| panic!("{os} {id}: a {tier} row"));
                    assert!(!is_pending_artifact_download(&primary), "{os} {id} {tier}");
                    assert_eq!(primary["repo"], tier_repo, "{os} {id} {tier}");
                    assert_eq!(folder(&primary), expected_folder, "{os} {id} {tier}");
                    let choices =
                        resolve_co_requisite_choices(&model, Some(tier), &BTreeMap::new())
                            .expect("no choice groups to resolve");
                    let co_requisites =
                        model_co_requisite_downloads_for_selection(&model, Some(tier), &choices);
                    assert_eq!(
                        co_requisites, all_co_requisites,
                        "{os} {id} {tier}: every tier-agnostic co-requisite, nothing else"
                    );
                    let other_folder = folder(
                        &model_download_for_variant(&model, other)
                            .unwrap_or_else(|| panic!("{os} {id}: a {other} row")),
                    );
                    for row in std::iter::once(&primary).chain(co_requisites.iter()) {
                        assert!(
                            row.get("variant").is_none_or(|variant| variant == tier),
                            "{os} {id} {tier}: plans a {other} row: {row}"
                        );
                        assert!(
                            !row["files"]
                                .to_string()
                                .contains(&format!("\"{other_folder}/")),
                            "{os} {id} {tier}: plans files of {other_folder}/: {row}"
                        );
                    }
                }
            }
        }
    }

    /// Installing one Qwen4 tier plans, on every OS, that tier's own row and the DFlash2 draft, which
    /// is optional: never another tier's row.
    #[test]
    fn installing_a_qwen4_tier_plans_only_that_tier_and_the_optional_draft_on_every_os() {
        let describer = crate::dataset_batch_describe::QWEN4_35B_A3B_DESCRIBER;
        for (os, repo) in [
            ("macos", "SceneWorks/qwen4-35b-a3b-heretic-mlx"),
            ("windows", "SceneWorks/qwen4-35b-a3b-heretic-candle"),
            ("linux", "SceneWorks/qwen4-35b-a3b-heretic-candle"),
        ] {
            let mut model = Value::Object(
                crate::builtin_manifests::builtin_model_entry(describer.model_id)
                    .expect("Qwen4 ships")
                    .clone(),
            );
            retain_downloads_for_os(&mut model, os);
            let default = model_download(&model).expect("a default row");
            assert_eq!(default["variant"], describer.default_tier, "{os}");
            assert_eq!(default["default"], true, "{os}");
            for tier in describer.tiers {
                let primary = model_download_for_variant(&model, tier)
                    .unwrap_or_else(|| panic!("{os}: a {tier} row"));
                assert_eq!(primary["repo"], repo, "{os} {tier}");
                assert_eq!(primary["variant"], *tier, "{os}");
                assert!(!is_pending_artifact_download(&primary), "{os} {tier}");
                let files = primary["files"].as_array().expect("the row names files");
                let folder = format!("{tier}/");
                assert!(
                    files
                        .iter()
                        .all(|file| file.as_str().is_some_and(|file| file.starts_with(&folder))),
                    "{os} {tier}: {files:?}"
                );
                let choices = resolve_co_requisite_choices(&model, Some(tier), &BTreeMap::new())
                    .expect("no choice groups to resolve");
                let co_requisites =
                    model_co_requisite_downloads_for_selection(&model, Some(tier), &choices);
                assert_eq!(co_requisites.len(), 1, "{os} {tier}");
                assert_eq!(co_requisites[0]["repo"], describer.block_draft_repos[0]);
                assert_eq!(
                    co_requisites[0]["required"], "soft",
                    "the draft is optional"
                );
            }
        }
    }

    /// SW-F397 (E13): installing one tier of Gemma 4 31B plans only that tier and the optional
    /// assistant draft on every OS (never sibling tiers or 26B-A4B); installing one tier of Gemma 4
    /// 26B-A4B plans only that tier with no co-requisite draft.
    #[test]
    fn installing_a_gemma4_tier_plans_only_that_tier_and_expected_draft_on_every_os() {
        let cases = [
            (
                crate::dataset_batch_describe::GEMMA4_31B_DESCRIBER,
                "SceneWorks/gemma-4-31b-it-abliterated-v2-mlx",
                "SceneWorks/gemma-4-31b-it-abliterated-v2-candle",
                1usize,
            ),
            (
                crate::dataset_batch_describe::GEMMA4_26B_A4B_DESCRIBER,
                "SceneWorks/gemma-4-26b-a4b-it-abliterated-mlx",
                "SceneWorks/gemma-4-26b-a4b-it-abliterated-candle",
                0usize,
            ),
        ];
        for (describer, mlx_repo, candle_repo, expected_co_reqs) in cases {
            for (os, repo) in [
                ("macos", mlx_repo),
                ("windows", candle_repo),
                ("linux", candle_repo),
            ] {
                let mut model = Value::Object(
                    crate::builtin_manifests::builtin_model_entry(describer.model_id)
                        .unwrap_or_else(|| panic!("{} ships", describer.model_id))
                        .clone(),
                );
                retain_downloads_for_os(&mut model, os);
                let default = model_download(&model).expect("a default row");
                assert_eq!(
                    default["variant"], describer.default_tier,
                    "{} {os}",
                    describer.model_id
                );
                assert_eq!(default["default"], true, "{} {os}", describer.model_id);
                for tier in describer.tiers {
                    let primary = model_download_for_variant(&model, tier)
                        .unwrap_or_else(|| panic!("{} {os}: a {tier} row", describer.model_id));
                    assert_eq!(primary["repo"], repo, "{} {os} {tier}", describer.model_id);
                    assert_eq!(primary["variant"], *tier, "{} {os}", describer.model_id);
                    assert!(
                        !is_pending_artifact_download(&primary),
                        "{} {os} {tier}",
                        describer.model_id
                    );
                    let files = primary["files"].as_array().expect("the row names files");
                    let folder = format!("{tier}/");
                    assert!(
                        files.iter().all(|file| file
                            .as_str()
                            .is_some_and(|file| file.starts_with(&folder))),
                        "{} {os} {tier}: {files:?}",
                        describer.model_id
                    );
                    let choices =
                        resolve_co_requisite_choices(&model, Some(tier), &BTreeMap::new())
                            .expect("no choice groups to resolve");
                    let co_requisites =
                        model_co_requisite_downloads_for_selection(&model, Some(tier), &choices);
                    assert_eq!(
                        co_requisites.len(),
                        expected_co_reqs,
                        "{} {os} {tier}",
                        describer.model_id
                    );
                    if expected_co_reqs == 1 {
                        assert_eq!(co_requisites[0]["repo"], describer.block_draft_repos[0]);
                        assert_eq!(
                            co_requisites[0]["required"], "soft",
                            "the assistant draft is optional"
                        );
                    }
                }
            }
        }
    }

    /// SW-F363 audit: for MiniMax-H3-Image (render and training) and its prompt expander, the tier
    /// a job is admitted with ([`admitted_runtime_variant`], read by BOTH the API's portable
    /// admission and the worker's portable guard) rebuilds an artifact closure whose primary row
    /// is that tier in the executing platform's own layout — every tier, every OS.
    #[test]
    fn minimax_h3_image_admitted_tiers_select_their_own_rows_on_every_os() {
        use crate::contracts::JobType;
        let entry = |id: &str| {
            Value::Object(
                crate::builtin_manifests::builtin_model_entry(id)
                    .unwrap_or_else(|| panic!("{id} ships"))
                    .clone(),
            )
        };
        let image = entry("minimax_h3_image");
        let expander = entry("minimax_h3_image_pe");
        let bits = |tier: &str| match tier {
            "q4" => 4,
            "q8" => 8,
            _ => 0,
        };
        for (os, backend) in [("macos", "mlx"), ("windows", "candle"), ("linux", "candle")] {
            let primary = |entry: &Value, tier: &str, payload: &Map<String, Value>| {
                let closure = selected_portable_model_artifact_closure(
                    entry,
                    backend,
                    os,
                    Some(tier),
                    payload,
                )
                .unwrap_or_else(|error| panic!("{os} {tier}: {error}"));
                closure["downloads"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|row| !is_co_requisite_download(row))
                    .cloned()
                    .unwrap_or_else(|| panic!("{os} {tier}: a primary row"))
            };
            for tier in ["bf16", "q8", "q4"] {
                // A render that names (or had frozen) its tier as `advanced.mlxQuantize`.
                let render =
                    json!({"model": "minimax_h3_image", "advanced": {"mlxQuantize": bits(tier)}});
                let render = render.as_object().unwrap();
                for job_type in [JobType::ImageGenerate, JobType::ImageEdit] {
                    assert_eq!(
                        admitted_runtime_variant(
                            &job_type,
                            render,
                            "modelManifestEntry",
                            "minimax_h3_image"
                        )
                        .unwrap()
                        .as_deref(),
                        Some(tier)
                    );
                }
                let row = primary(&image, tier, render);
                assert_eq!(row["variant"], tier, "{os} render {tier}");
                // A training run over the plan's frozen base tier.
                let training = json!({"plan": {
                    "target": {"baseModel": "minimax_h3_image", "kernel": "minimax_h3_image_lora"},
                    "config": {"advanced": {"baseTier": tier}},
                }});
                let training = training.as_object().unwrap();
                assert_eq!(
                    admitted_runtime_variant(&JobType::LoraTrain, training, "", "minimax_h3_image")
                        .unwrap()
                        .as_deref(),
                    Some(tier)
                );
                assert_eq!(
                    primary(&image, tier, training)["variant"],
                    tier,
                    "{os} training {tier}"
                );
            }
            // A plan without a base tier trains the upstream bf16 checkpoint.
            let auto = json!({"plan": {"target": {"baseModel": "minimax_h3_image", "kernel": "minimax_h3_image_lora"}}});
            assert_eq!(
                admitted_runtime_variant(
                    &JobType::LoraTrain,
                    auto.as_object().unwrap(),
                    "",
                    "minimax_h3_image"
                )
                .unwrap()
                .as_deref(),
                Some("bf16")
            );
            // The expander: its frozen `peTier`, in this OS's layout (`q4-full/` on macOS, `candle-q4-full/`
            // on Windows/Linux); NVFP4 exists only on the CUDA hosts.
            let mut expander_tiers = vec!["q8", "q4"];
            if backend == "candle" {
                expander_tiers.push("nvfp4");
            }
            for tier in expander_tiers {
                let payload = json!({"task": "minimax_h3_image_expand", "peTier": tier});
                let payload = payload.as_object().unwrap();
                assert_eq!(
                    admitted_runtime_variant(
                        &JobType::PromptRefine,
                        payload,
                        "modelManifestEntry",
                        "minimax_h3_image_pe"
                    )
                    .unwrap()
                    .as_deref(),
                    Some(tier)
                );
                let row = primary(&expander, tier, payload);
                assert_eq!(row["variant"], tier, "{os} expander {tier}");
                let first_file = row["files"][0].as_str().unwrap_or_default();
                // SW-7202: the converted tiers are the fully quantized `-full` folders.
                let expected_prefix = match (tier, backend) {
                    ("nvfp4", _) => String::new(),
                    (_, "mlx") => format!("{tier}-full"),
                    _ => format!("candle-{tier}-full"),
                };
                if !expected_prefix.is_empty() {
                    assert!(
                        first_file.starts_with(&format!("{expected_prefix}/")),
                        "{os} expander {tier}: {first_file}"
                    );
                }
            }
            // `peTier` belongs to the expander's own carrier only.
            let payload = json!({"peTier": "q4"});
            assert_eq!(
                admitted_runtime_variant(
                    &JobType::PromptRefine,
                    payload.as_object().unwrap(),
                    "modelManifestEntries/0",
                    "x"
                )
                .unwrap(),
                None
            );
        }
    }

    /// SW-7436 (OPT-9): an explicitly opted-in QLoRA training plan selects its frozen `baseTier`
    /// (`q4`/`q8`/`bf16`) in `admitted_runtime_variant`, matching the exact OS-specific row in the
    /// portable artifact closure. Without `qloraQuantizedBase = true`, every non-LTX target stays
    /// on `bf16` and LTX stays on `q4`.
    #[test]
    fn sw7436_qlora_admitted_runtime_variant_matches_frozen_tier_only_on_explicit_opt_in() {
        use crate::contracts::JobType;
        let entry = |id: &str| {
            Value::Object(
                crate::builtin_manifests::builtin_model_entry(id)
                    .unwrap_or_else(|| panic!("{id} ships"))
                    .clone(),
            )
        };
        for (kernel, base_model, default_tier) in [
            ("qwen_image_2_1_lora", "qwen_image_2_1", "bf16"),
            ("krea_lora", "krea_2_raw", "bf16"),
            ("wan_lora", "wan_2_2", "bf16"),
            ("ltx_mlx_lora", "ltx_2_3", "q4"),
            ("flux3_klein_lora", "flux3_klein_base", "bf16"),
        ] {
            let model_entry = entry(base_model);
            // Default (qloraQuantizedBase absent/false): ignores baseTier and keeps default tier.
            let default_payload = json!({
                "plan": {
                    "target": { "baseModel": base_model, "kernel": kernel },
                    "config": { "advanced": { "baseTier": "q4" } }
                }
            });
            assert_eq!(
                admitted_runtime_variant(
                    &JobType::LoraTrain,
                    default_payload.as_object().unwrap(),
                    "",
                    base_model,
                )
                .unwrap()
                .as_deref(),
                Some(default_tier),
                "{base_model} default"
            );

            // Explicit opt-in: honors frozen q4 / q8 / bf16 and builds matching OS closure rows.
            for tier in ["q4", "q8", "bf16"] {
                let opt_in = json!({
                    "plan": {
                        "target": { "baseModel": base_model, "kernel": kernel },
                        "config": { "advanced": { "qloraQuantizedBase": true, "baseTier": tier } }
                    }
                });
                let opt_in_obj = opt_in.as_object().unwrap();
                assert_eq!(
                    admitted_runtime_variant(&JobType::LoraTrain, opt_in_obj, "", base_model)
                        .unwrap()
                        .as_deref(),
                    Some(tier),
                    "{base_model} opt-in {tier}"
                );
                // LTX-2.3 only ships bf16 on macOS; packed q4/q8 exist on all three OSes.
                for (os, backend) in [("macos", "mlx"), ("windows", "candle"), ("linux", "candle")]
                {
                    if base_model == "ltx_2_3" && tier == "bf16" && os != "macos" {
                        continue;
                    }
                    let closure = selected_portable_model_artifact_closure(
                        &model_entry,
                        backend,
                        os,
                        Some(tier),
                        opt_in_obj,
                    )
                    .unwrap_or_else(|error| panic!("{base_model} {os} {tier}: {error}"));
                    let primary = closure["downloads"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|row| !is_co_requisite_download(row))
                        .unwrap_or_else(|| panic!("{base_model} {os} {tier}: primary row"));
                    assert_eq!(primary["variant"], tier, "{base_model} {os} {tier}");
                }
            }

            // Explicit opt-in with `auto` / absent `baseTier` falls back to the target's default tier.
            let auto_opt_in = json!({
                "plan": {
                    "target": { "baseModel": base_model, "kernel": kernel },
                    "config": { "advanced": { "qloraQuantizedBase": true, "baseTier": "auto" } }
                }
            });
            assert_eq!(
                admitted_runtime_variant(
                    &JobType::LoraTrain,
                    auto_opt_in.as_object().unwrap(),
                    "",
                    base_model,
                )
                .unwrap()
                .as_deref(),
                Some(default_tier),
                "{base_model} opt-in auto"
            );
        }

        // Unsupported target (SDXL): always stays on bf16 even if raw payload sets qloraQuantizedBase.
        let sdxl = json!({
            "plan": {
                "target": { "baseModel": "sdxl", "kernel": "sdxl_lora" },
                "config": { "advanced": { "qloraQuantizedBase": true, "baseTier": "q4" } }
            }
        });
        assert_eq!(
            admitted_runtime_variant(&JobType::LoraTrain, sdxl.as_object().unwrap(), "", "sdxl")
                .unwrap()
                .as_deref(),
            Some("bf16")
        );
    }

    const REV_A: &str = "0123456789abcdef0123456789abcdef01234567";
    const REV_B: &str = "89abcdef0123456789abcdef0123456789abcdef";

    fn write_receipts(data_dir: &Path, repo: &str, receipts: Value) {
        let managed = data_dir.join("models").join(safe_download_dir(repo));
        std::fs::create_dir_all(&managed).unwrap();
        std::fs::write(
            managed.join(".sceneworks-download-complete.json"),
            serde_json::to_vec(&json!({ "receipts": receipts })).unwrap(),
        )
        .unwrap();
    }

    /// sc-27985: a primary receipt stays authoritative when the current manifest's exact primary
    /// file list moved on, so a still-usable install keeps exactly one (receipt-backed) primary.
    #[test]
    fn a_stale_primary_receipt_is_not_joined_by_the_changed_declared_primary() {
        let temp = tempfile::tempdir().unwrap();
        write_receipts(
            temp.path(),
            "owner/model",
            json!([{"repo":"owner/model", "modelId":"model", "variant":"default",
                    "resolvedFiles":["model-v1.safetensors"], "snapshotRevision": REV_A}]),
        );
        let model = json!({
            "id": "model",
            "downloads": [
                {"provider":"huggingface", "repo":"owner/model", "revision": REV_A,
                 "default":true, "files":["model-v2.safetensors"]}
            ]
        });

        let selected =
            selected_requirements_for_model(&model, std::env::consts::OS, None, temp.path());

        assert!(selected.receipt_backed);
        assert_eq!(selected.requirements.len(), 1);
        assert!(selected.requirements[0].is_primary);
        assert_eq!(
            selected.requirements[0].files,
            vec![PathBuf::from("model-v1.safetensors")]
        );
    }

    #[test]
    fn breaking_anonymous_dependency_rejects_unreconciled_frozen_source() {
        let historical = json!({"id":"ltx", "downloads":[
            {"provider":"huggingface","repo":"owner/base","revision":REV_A,"files":["model.safetensors"]},
            {"provider":"huggingface","repo":"owner/te","revision":REV_A,"files":["gemma/*"],"coRequisite":true},
            {"provider":"huggingface","repo":"owner/other","revision":REV_A,"files":["encoder/*"],"coRequisite":true}
        ]});
        let mut current = historical.clone();
        current["downloads"][1]["revision"] = json!(REV_B);
        current["downloads"][1]["files"] = json!(["gemma-4/*"]);
        assert!(validate_breaking_revision_selection(&current, &historical).is_ok());
        current["downloads"][1]["breaking"] = json!(true);
        assert!(validate_breaking_revision_selection(&current, &historical).is_err());
        current["downloads"][1]["repo"] = json!("owner/te-new");
        assert!(validate_breaking_revision_selection(&current, &historical).is_err());
        assert!(validate_breaking_revision_selection(&current, &current).is_ok());
        let mut sibling = historical.clone();
        sibling["downloads"].as_array_mut().unwrap().remove(1);
        assert!(validate_breaking_revision_selection(&current, &sibling).is_ok());
        current["downloads"][1]
            .as_object_mut()
            .unwrap()
            .remove("breaking");
        current["breaking"] = json!(true);
        assert!(validate_breaking_revision_selection(&current, &historical).is_err());
    }

    #[test]
    fn breaking_revision_rejects_old_receipts_and_frozen_sources_but_preserves_siblings() {
        let temp = tempfile::tempdir().unwrap();
        let repo = "owner/matrix";
        let old = json!({"repo":repo,"modelId":"matrix","variant":"q4","resolvedFiles":["q4/model.safetensors"],"snapshotRevision":REV_A});
        let sibling = json!({"repo":repo,"modelId":"matrix","variant":"q8","resolvedFiles":["q8/model.safetensors"],"snapshotRevision":REV_A});
        write_receipts(temp.path(), repo, json!([old, sibling]));
        let historical = json!({"id":"matrix","downloads":[
            {"provider":"huggingface","repo":repo,"variant":"q4","default":true,"revision":REV_A,"files":["q4/model.safetensors"]},
            {"provider":"huggingface","repo":repo,"variant":"q8","revision":REV_A,"files":["q8/model.safetensors"]}
        ]});
        let mut model = historical.clone();
        model["downloads"][0]["revision"] = json!(REV_B);
        assert!(validate_breaking_revision_selection(&model, &historical).is_ok());
        let ordinary =
            selected_requirements_for_model(&model, std::env::consts::OS, Some("q4"), temp.path());
        assert_eq!(ordinary.requirements[0].revision.as_deref(), Some(REV_A));
        model["downloads"][0]["breaking"] = json!(true);
        assert!(validate_breaking_revision_selection(&model, &historical).is_err());
        assert!(validate_breaking_revision_selection(&model, &model).is_ok());
        let required =
            selected_requirements_for_model(&model, std::env::consts::OS, Some("q4"), temp.path());
        assert!(!required.receipt_backed);
        assert_eq!(required.requirements[0].revision.as_deref(), Some(REV_B));
        let untouched =
            selected_requirements_for_model(&model, std::env::consts::OS, Some("q8"), temp.path());
        assert!(untouched.receipt_backed);
        assert_eq!(untouched.requirements[0].revision.as_deref(), Some(REV_A));
        write_receipts(
            temp.path(),
            repo,
            json!([{"repo":repo,"modelId":"matrix","variant":"q4","resolvedFiles":["q4/model.safetensors"],"snapshotRevision":REV_B}]),
        );
        let installed =
            selected_requirements_for_model(&model, std::env::consts::OS, Some("q4"), temp.path());
        assert!(installed.receipt_backed);
        assert_eq!(installed.requirements[0].revision.as_deref(), Some(REV_B));
    }

    #[test]
    fn receipt_requirements_preserve_exact_variant_file_closures() {
        let temp = tempfile::tempdir().unwrap();
        write_receipts(
            temp.path(),
            "owner/matrix",
            json!([
                {"repo":"owner/matrix", "modelId":"matrix", "variant":"q4",
                 "resolvedFiles":["q4/model.safetensors"], "snapshotRevision": REV_A},
                {"repo":"owner/matrix", "modelId":"matrix", "variant":"q8",
                 "resolvedFiles":["q8/model.safetensors"], "snapshotRevision": REV_B}
            ]),
        );
        let model = json!({
            "id": "matrix",
            "downloads": [
                {"provider":"huggingface", "repo":"owner/matrix", "variant":"q4", "default":true, "files":["q4/*"]},
                {"provider":"huggingface", "repo":"owner/matrix", "variant":"q8", "files":["q8/*"]}
            ]
        });

        // The un-selected model still yields one requirement per installed variant.
        let all = receipt_requirements_for_model(&model, temp.path());
        assert_eq!(all.len(), 2);

        // Selecting q4 must judge ONLY the q4 closure: exactly one requirement, primary, and the
        // sibling q8 receipt must not appear (a model-wide union would mark q4 incomplete when
        // q8 was removed, or vice versa).
        let q4 =
            selected_requirements_for_model(&model, std::env::consts::OS, Some("q4"), temp.path());
        assert!(q4.receipt_backed);
        let q4 = q4.requirements;
        assert_eq!(q4.len(), 1);
        assert!(q4[0].is_primary);
        assert_eq!(q4[0].variant, "q4");
        assert_eq!(q4[0].files, [PathBuf::from("q4/model.safetensors")]);
        assert_eq!(q4[0].revision.as_deref(), Some(REV_A));

        // Removing the q8 receipt leaves the q4 selection untouched.
        write_receipts(
            temp.path(),
            "owner/matrix",
            json!([
                {"repo":"owner/matrix", "modelId":"matrix", "variant":"q4",
                 "resolvedFiles":["q4/model.safetensors"], "snapshotRevision": REV_A}
            ]),
        );
        let q4_after =
            selected_requirements_for_model(&model, std::env::consts::OS, Some("q4"), temp.path());
        assert_eq!(q4, q4_after.requirements);
        assert!(q4_after.receipt_backed);
    }

    #[test]
    fn selected_closure_uses_worker_platform_and_matching_tier_corequisites() {
        let model = json!({
            "id": "cross-platform",
            "downloads": [
                {"provider":"huggingface", "repo":"owner/mac", "variant":"q4", "default":true,
                 "files":["q4/*"], "platforms":["macos"]},
                {"provider":"huggingface", "repo":"owner/windows", "variant":"q4", "default":true,
                 "files":["q4/*"], "platforms":["windows", "linux"]},
                {"provider":"huggingface", "repo":"owner/candle-component", "variant":"q4",
                 "coRequisite":true, "files":["encoder.safetensors"], "platforms":["windows", "linux"]},
                {"provider":"huggingface", "repo":"owner/wrong-tier", "variant":"q8",
                 "coRequisite":true, "files":["encoder.safetensors"], "platforms":["windows", "linux"]}
            ]
        });
        let repositories = |entry: &Value| {
            entry["downloads"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|download| download["repo"].as_str().map(str::to_owned))
                .collect::<Vec<_>>()
        };
        let mac = selected_model_artifact_closure(&model, "macos", Some("q4"));
        assert_eq!(repositories(&mac), vec!["owner/mac".to_owned()]);
        // The same manifest evaluated for a Windows worker must include the Candle-only
        // co-requisite the macOS host does not load — API-host platform filtering is the defect
        // this function exists to prevent.
        let windows = selected_model_artifact_closure(&model, "windows", Some("q4"));
        assert_eq!(
            repositories(&windows),
            vec![
                "owner/windows".to_owned(),
                "owner/candle-component".to_owned()
            ]
        );
    }

    #[test]
    fn declared_exact_requirements_skip_globs_soft_rows_and_mutable_revisions() {
        let model = json!({
            "id": "declared",
            "downloads": [
                {"provider":"huggingface", "repo":"owner/exact", "revision": REV_A,
                 "files":["model.safetensors"]},
                {"provider":"huggingface", "repo":"owner/glob", "revision": REV_A, "files":["q4/*"]},
                {"provider":"huggingface", "repo":"owner/mutable", "revision":"main",
                 "files":["model.safetensors"]},
                {"provider":"huggingface", "repo":"owner/soft", "revision": REV_A,
                 "coRequisite": true, "required":"soft", "files":["extra.safetensors"]}
            ]
        });
        let declared = declared_exact_requirements_for_model(&model);
        assert_eq!(declared.len(), 1);
        assert_eq!(declared[0].repository, "owner/exact");
        assert_eq!(declared[0].revision.as_deref(), Some(REV_A));
    }

    #[test]
    fn closure_without_exactly_one_primary_is_empty_not_partial() {
        let temp = tempfile::tempdir().unwrap();
        // Only a co-requisite receipt exists: no primary identity means no closure at all —
        // a partial closure would let an unavailable primary read as ready.
        write_receipts(
            temp.path(),
            "owner/encoder",
            json!([
                {"repo":"owner/encoder", "resolvedFiles":["encoder.safetensors"],
                 "snapshotRevision": REV_A}
            ]),
        );
        let model = json!({
            "id": "primaryless",
            "downloads": [
                {"provider":"huggingface", "repo":"owner/primary", "files":["model.safetensors"]},
                {"provider":"huggingface", "repo":"owner/encoder", "coRequisite": true,
                 "files":["encoder.safetensors"]}
            ]
        });
        let selected =
            selected_requirements_for_model(&model, std::env::consts::OS, None, temp.path());
        assert!(selected.requirements.is_empty());
        assert!(!selected.receipt_backed);
    }

    #[test]
    fn requested_runtime_variant_reads_request_data_only() {
        let payload = |value: Value| value.as_object().unwrap().clone();
        assert_eq!(
            requested_runtime_variant_typed(Some(" Q8 "), Some("bf16"), Some(4)),
            Some("q8".to_owned())
        );
        assert_eq!(
            requested_runtime_variant_typed(None, Some("nvfp4"), Some(8)),
            Some("nvfp4".to_owned())
        );
        assert_eq!(
            requested_runtime_variant_typed(None, None, Some(4)),
            Some("q4".to_owned())
        );
        assert_eq!(
            requested_runtime_variant(&payload(json!({"variant": "Q8"}))),
            Some("q8".to_owned())
        );
        assert_eq!(
            requested_runtime_variant(&payload(json!({"advanced": {"quantTier": "bf16"}}))),
            Some("bf16".to_owned())
        );
        assert_eq!(
            requested_runtime_variant(&payload(json!({"advanced": {"mlxQuantize": 4}}))),
            Some("q4".to_owned())
        );
        assert_eq!(
            requested_runtime_variant(&payload(json!({"advanced": {"mlxQuantize": "8"}}))),
            Some("q8".to_owned())
        );
        assert_eq!(
            requested_runtime_variant(&payload(json!({"advanced": {"mlxQuantize": 16}}))),
            Some("bf16".to_owned())
        );
        assert_eq!(
            requested_runtime_variant(&payload(json!({"model": "x"}))),
            None
        );
    }

    /// The LIVE builtin YuE2 entry (sc-22998). Selection is judged on the real manifest row, not a
    /// copy of its shape.
    fn builtin_yue2() -> Value {
        let (_, contents) = crate::builtin_manifests::BUILTIN_MANIFESTS
            .iter()
            .find(|(name, _)| *name == "builtin.models.jsonc")
            .expect("builtin.models.jsonc is embedded");
        let manifest: Value =
            serde_json::from_str(&crate::jsonc::strip_jsonc_comments(contents)).expect("parses");
        manifest["models"]
            .as_array()
            .expect("models")
            .iter()
            .find(|model| model["id"] == "yue2")
            .expect("yue2 is in the builtin catalog")
            .clone()
    }

    fn repos(rows: &[Value]) -> Vec<&str> {
        rows.iter()
            .filter_map(|row| row.get("repo").and_then(Value::as_str))
            .collect()
    }

    #[test]
    fn yue2_install_queues_only_the_chosen_decoder() {
        // Base generation = YuE2-3B (+ its tokenizer, same repo) + ONE decoder. Mutation that reds
        // this: drop the `choice` filter from `model_co_requisite_downloads_for_variant` (both
        // decoders queue), or move `default: true` to the legacy row.
        let yue2 = builtin_yue2();
        for variant in ["bf16", "q8", "q4"] {
            let default_rows = model_co_requisite_downloads_for_variant(&yue2, Some(variant));
            assert_eq!(repos(&default_rows), ["m-a-p/YuE2-Vae"], "{variant}");
            assert_eq!(default_rows[0]["componentId"], "vae");

            let none = BTreeMap::new();
            let resolved = resolve_co_requisite_choices(&yue2, Some(variant), &none).unwrap();
            assert_eq!(
                resolved,
                BTreeMap::from([("decoder".to_owned(), "standard".to_owned())])
            );

            let legacy = BTreeMap::from([("decoder".to_owned(), "legacy".to_owned())]);
            let resolved = resolve_co_requisite_choices(&yue2, Some(variant), &legacy).unwrap();
            let rows = model_co_requisite_downloads_for_selection(&yue2, Some(variant), &resolved);
            assert_eq!(repos(&rows), ["m-a-p/YuE2-Vae-legacy"], "{variant}");
            assert_eq!(rows[0]["componentId"], "vae_legacy");

            // Install state reads every option: either decoder can satisfy the group.
            let all = model_co_requisite_downloads_for_variant_all_options(&yue2, Some(variant));
            assert_eq!(repos(&all), ["m-a-p/YuE2-Vae", "m-a-p/YuE2-Vae-legacy"]);
        }
    }

    #[test]
    fn either_installed_decoder_satisfies_the_install_and_a_missing_group_reports_its_default() {
        // Mutation that reds this: gate on every option (a legacy-only install reads incomplete) or
        // on none (a decoder-less install reads complete).
        let yue2 = builtin_yue2();
        let rows = || model_co_requisite_downloads_for_variant_all_options(&yue2, Some("q4"));
        let gating = |installed_repo: Option<&str>| {
            co_requisite_rows_gating_install(rows(), |row| {
                if installed_repo.is_some_and(|repo| row["repo"] == repo) {
                    CoRequisitePresence::Installed
                } else {
                    CoRequisitePresence::Absent
                }
            })
        };
        assert_eq!(repos(&gating(None)), ["m-a-p/YuE2-Vae"]);
        assert_eq!(
            repos(&gating(Some("m-a-p/YuE2-Vae-legacy"))),
            ["m-a-p/YuE2-Vae-legacy"]
        );
        assert_eq!(repos(&gating(Some("m-a-p/YuE2-Vae"))), ["m-a-p/YuE2-Vae"]);
    }

    #[test]
    fn a_derived_snapshot_is_verified_only_by_its_pinned_size_and_digest() {
        // Mutations that red this: drop the size check or the SHA-256 comparison in
        // `derived_snapshot_state`, or let `local_derivation_snapshot_dir` accept `..`.
        use sha2::{Digest, Sha256};
        let temp = tempfile::tempdir().unwrap();
        let weights = b"derived weights";
        let yue2 = builtin_yue2();
        let q4 = model_download_for_variant(&yue2, "q4").expect("q4 row");
        let mut derivation = local_derivation(&q4).expect("q4 declares a derivation");
        assert_eq!(derivation.from_variant, "bf16");
        assert_eq!(
            local_derivation(&model_download_for_variant(&yue2, "bf16").unwrap()),
            None
        );
        derivation.weights_bytes = weights.len() as u64;
        derivation.weights_sha256 = format!("{:x}", Sha256::digest(weights));

        let dir = local_derivation_snapshot_dir(temp.path(), "yue2", "q4", &derivation).unwrap();
        assert_eq!(
            dir,
            temp.path()
                .join("models/derived/yue2/q4")
                .join(&derivation.conversion)
        );
        assert_eq!(
            local_derivation_snapshot_dir(temp.path(), "..", "q4", &derivation),
            None
        );
        assert_eq!(
            derived_snapshot_state(&dir, &derivation),
            DerivedSnapshotState::Absent
        );

        std::fs::create_dir_all(&dir).unwrap();
        assert!(matches!(
            derived_snapshot_state(&dir, &derivation),
            DerivedSnapshotState::Invalid(_)
        ));
        // The digest cache keys on mtime. Rapid same-size rewrites can share a timestamp
        // on coarse filesystems, so each fixture state gets an explicit distinct mtime.
        let write_weights = |bytes: &[u8], seconds: u64| {
            let path = dir.join("model.safetensors");
            std::fs::write(&path, bytes).unwrap();
            std::fs::File::options()
                .write(true)
                .open(path)
                .unwrap()
                .set_modified(
                    std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000 + seconds),
                )
                .unwrap();
        };
        write_weights(b"short", 0);
        assert!(matches!(
            derived_snapshot_state(&dir, &derivation),
            DerivedSnapshotState::Invalid(why) if why.contains("bytes")
        ));
        write_weights(&vec![b'x'; weights.len()], 60);
        assert!(matches!(
            derived_snapshot_state(&dir, &derivation),
            DerivedSnapshotState::Invalid(why) if why.contains("hashes to")
        ));
        write_weights(weights, 120);
        assert_eq!(
            derived_snapshot_state(&dir, &derivation),
            DerivedSnapshotState::Verified
        );
    }

    #[test]
    fn a_partially_installed_legacy_decoder_is_what_the_repair_completes() {
        // Legacy half-downloaded, standard absent: the gating row (what the catalog reports missing)
        // and the repair's choice are LEGACY, not the default. Mutation that reds this: drop the
        // `started` fallback in `co_requisite_rows_gating_install` (standard comes back).
        let yue2 = builtin_yue2();
        let presence = |row: &Value| {
            if row["repo"] == "m-a-p/YuE2-Vae-legacy" {
                CoRequisitePresence::Incomplete
            } else {
                CoRequisitePresence::Absent
            }
        };
        let rows = model_co_requisite_downloads_for_variant_all_options(&yue2, Some("bf16"));
        assert_eq!(
            repos(&co_requisite_rows_gating_install(rows, presence)),
            ["m-a-p/YuE2-Vae-legacy"]
        );
        let choices =
            co_requisite_choices_for_repair(&yue2, Some("bf16"), &BTreeMap::new(), presence);
        assert_eq!(
            choices,
            BTreeMap::from([("decoder".to_owned(), "legacy".to_owned())])
        );
        // An explicit request still wins over what is on disk.
        let explicit = BTreeMap::from([("decoder".to_owned(), "standard".to_owned())]);
        assert_eq!(
            co_requisite_choices_for_repair(&yue2, Some("bf16"), &explicit, presence),
            explicit
        );
        // An INSTALLED standard beats a started legacy: the group is already satisfied.
        let both = |row: &Value| {
            if row["repo"] == "m-a-p/YuE2-Vae" {
                CoRequisitePresence::Installed
            } else {
                CoRequisitePresence::Incomplete
            }
        };
        let rows = model_co_requisite_downloads_for_variant_all_options(&yue2, Some("bf16"));
        assert_eq!(
            repos(&co_requisite_rows_gating_install(rows, both)),
            ["m-a-p/YuE2-Vae"]
        );
    }

    #[test]
    fn a_job_choosing_the_legacy_decoder_selects_exactly_that_decoder() {
        // The seam a YuE2 job's guard uses (sc-22999). Mutation that reds this: ignore `choices` in
        // `select_model_artifact_closure` (the default standard decoder comes back).
        let yue2 = builtin_yue2();
        let legacy = BTreeMap::from([("decoder".to_owned(), "legacy".to_owned())]);
        let closure = selected_model_artifact_closure_with_choices(&yue2, "macos", None, &legacy);
        assert_eq!(
            repos(closure["downloads"].as_array().unwrap()),
            ["m-a-p/YuE2-3B", "m-a-p/YuE2-Vae-legacy"]
        );
    }

    #[test]
    fn portable_yue2_choice_matches_the_queued_decoder() {
        let yue2 = builtin_yue2();
        let selected = |decoder: Value| {
            let payload = json!({"model":"yue2","yue2":{"decoder":decoder}});
            selected_portable_model_artifact_closure(
                &yue2,
                "cpu",
                "macos",
                Some("bf16"),
                payload.as_object().unwrap(),
            )
            .unwrap()
        };
        assert_eq!(
            repos(selected(json!("legacy"))["downloads"].as_array().unwrap()),
            ["m-a-p/YuE2-3B", "m-a-p/YuE2-Vae-legacy"]
        );
        assert_eq!(
            repos(selected(json!("standard"))["downloads"].as_array().unwrap()),
            ["m-a-p/YuE2-3B", "m-a-p/YuE2-Vae"]
        );
        let invalid = json!({"model":"yue2","yue2":{"decoder":"unknown"}});
        assert!(selected_portable_model_artifact_closure(
            &yue2,
            "cpu",
            "macos",
            Some("bf16"),
            invalid.as_object().unwrap(),
        )
        .is_err());
    }

    /// SW-6062, SW-7370: RefMod creation (single and batch) opens the H3 VAE encoder alone, so on
    /// every platform its closure is the one catalog row of the model that supplies it — the H3
    /// video VAE or the H3-Image VAE — as the primary; other jobs keep the tier.
    #[test]
    fn ref_mod_creation_selects_the_h3_vae_alone() {
        use crate::contracts::JobType;
        let manifest = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
        for (source, files) in crate::refmod::REFMOD_ENCODER_SOURCES
            .iter()
            .zip(["vae/*", "vae_diffusers/*"])
        {
            let model_id = source.model_id;
            let entry = manifest["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|model| model["id"] == model_id)
                .unwrap();
            let vae = crate::refmod::refmod_component_identity(entry, source.component_id).unwrap();
            let payload = json!({"model": model_id});
            let select = |job_type: &JobType, backend: &str, platform: &str| {
                let options = PortableArtifactOptions::default().for_job(job_type, Some(model_id));
                selected_portable_model_artifact_closure_resolved(
                    entry,
                    backend,
                    platform,
                    Some("q4"),
                    payload.as_object().unwrap(),
                    &options,
                )
                .unwrap()["downloads"]
                    .as_array()
                    .unwrap()
                    .clone()
            };
            for job_type in [JobType::RefModCreate, JobType::RefModBatchCreate] {
                for (backend, platform) in
                    [("mlx", "macos"), ("candle", "linux"), ("candle", "windows")]
                {
                    let at = format!("{model_id} {platform}");
                    let rows = select(&job_type, backend, platform);
                    assert_eq!(rows.len(), 1, "{at}: {rows:?}");
                    assert_eq!(rows[0]["componentId"], source.component_id, "{at}");
                    assert_eq!(rows[0]["repo"], vae.repo.as_str(), "{at}");
                    assert_eq!(rows[0]["revision"], vae.revision.as_str(), "{at}");
                    assert_eq!(rows[0]["files"], json!([files]), "{at}");
                    assert!(!is_co_requisite_download(&rows[0]), "{at}: the primary");
                }
            }
            // Another job on the same entry keeps its runtime tier closure.
            let generate = if source.component_id == "image_vae" {
                JobType::ImageGenerate
            } else {
                JobType::VideoGenerate
            };
            assert_eq!(job_component_scope(&generate, model_id), None);
            assert!(select(&generate, "candle", "linux").len() > 1, "{model_id}");
        }
        // No other model supplies the encoder.
        assert_eq!(
            job_component_scope(&JobType::RefModCreate, "krea_2_turbo"),
            None
        );
    }

    #[test]
    fn ltx25_training_selects_the_packed_base_without_generation_companions() {
        use crate::contracts::JobType;
        let model_id = "ltx_2_5";
        let manifest = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
        let model = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == model_id)
            .unwrap();
        let select = |job_type: &JobType, base_model: &str, backend: &str, platform: &str| {
            let payload =
                json!({"plan":{"target":{"baseModel":base_model,"kernel":"ltx_mlx_lora"}}});
            let options = PortableArtifactOptions::default().for_job(job_type, Some(model_id));
            selected_portable_model_artifact_closure_resolved(
                model,
                backend,
                platform,
                Some("q4"),
                payload.as_object().unwrap(),
                &options,
            )
            .unwrap()["downloads"]
                .as_array()
                .unwrap()
                .clone()
        };
        for (backend, platform, repo) in [
            ("mlx", "macos", "SceneWorks/ltx-2.5-mlx"),
            ("candle", "windows", "SceneWorks/ltx-2.5-candle"),
            ("candle", "linux", "SceneWorks/ltx-2.5-candle"),
        ] {
            let rows = select(&JobType::LoraTrain, model_id, backend, platform);
            assert_eq!(rows.len(), 1, "{platform}: {rows:?}");
            assert_eq!(rows[0]["repo"], repo);
            assert_eq!(rows[0]["files"], json!(["distilled/q4/*", "dev/q4/*"]));
            assert!(!is_co_requisite_download(&rows[0]));
        }
        let generation = select(&JobType::VideoGenerate, model_id, "mlx", "macos");
        assert!(generation
            .iter()
            .any(|row| row["files"] == json!(["enhancer/*"])));
        assert_eq!(
            select(&JobType::LoraTrain, "other_base", "mlx", "macos"),
            generation,
        );
    }

    #[test]
    fn resolved_artifact_choices_do_not_reparse_authored_request_options() {
        let yue2 = builtin_yue2();
        let authored = json!({"model":"yue2","yue2":{"decoder":"standard"}});
        let selected = selected_portable_model_artifact_closure_resolved(
            &yue2,
            "cpu",
            "macos",
            Some("bf16"),
            authored.as_object().unwrap(),
            &PortableArtifactOptions {
                yue2_decoder: Some("legacy".to_owned()),
                ..PortableArtifactOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            repos(selected["downloads"].as_array().unwrap()),
            ["m-a-p/YuE2-3B", "m-a-p/YuE2-Vae-legacy"]
        );

        let manifest = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
        let krea = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == "krea_2_turbo")
            .unwrap();
        let authored = json!({"model":"krea_2_turbo","advanced":{"convRot":false}});
        let selected = selected_portable_model_artifact_closure_resolved(
            krea,
            "candle",
            "linux",
            None,
            authored.as_object().unwrap(),
            &PortableArtifactOptions {
                conv_rot: true,
                ..PortableArtifactOptions::default()
            },
        )
        .unwrap();
        assert_eq!(selected["downloads"][0]["variant"], "int8-convrot");
    }

    #[test]
    fn portable_candle_krea_convrot_freezes_checkpoint_and_dense_base() {
        let manifest = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
        let model = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == "krea_2_turbo")
            .unwrap();
        let request = json!({"model":"krea_2_turbo","advanced":{"convRot":true}});
        assert_eq!(
            requested_runtime_variant(request.as_object().unwrap()),
            None
        );
        let selected = selected_portable_model_artifact_closure(
            model,
            "candle",
            "linux",
            None,
            request.as_object().unwrap(),
        )
        .unwrap();
        let rows = selected["downloads"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["repo"], "SceneWorks/krea-2-turbo-int8-convrot");
        assert_eq!(rows[0]["variant"], "int8-convrot");
        assert!(!is_co_requisite_download(&rows[0]));
        assert_eq!(rows[1]["repo"], "SceneWorks/krea-2-turbo-mlx");
        assert_eq!(rows[1]["variant"], "bf16");
        assert!(is_co_requisite_download(&rows[1]));
        assert!(rows[1]["files"]
            .as_array()
            .unwrap()
            .iter()
            .all(|file| file.as_str().unwrap().starts_with("bf16/")));

        // SW-7184: a named top-level variant ranks first, so `q4` turns a `convRot: true` off.
        let mut explicit_q4 = request.as_object().unwrap().clone();
        explicit_q4.insert("variant".to_owned(), json!("q4"));
        let selected = selected_portable_model_artifact_closure(
            model,
            "candle",
            "windows",
            Some("q4"),
            &explicit_q4,
        )
        .unwrap();
        assert_eq!(selected["downloads"][0]["variant"], "q4");
        assert_eq!(selected["downloads"].as_array().unwrap().len(), 1);

        // SW-7184: the variant `int8-convrot` alone selects ConvRot, priced with its bf16 base.
        for convrot in [
            json!({"model":"krea_2_turbo","variant":"int8-convrot"}),
            json!({"model":"krea_2_turbo","variant":" INT8-ConvRot ","advanced":{"convRot":false}}),
        ] {
            let selected = selected_portable_model_artifact_closure(
                model,
                "candle",
                "linux",
                requested_runtime_variant(convrot.as_object().unwrap()).as_deref(),
                convrot.as_object().unwrap(),
            )
            .unwrap();
            let rows = selected["downloads"].as_array().unwrap();
            assert_eq!(rows.len(), 2, "{convrot}");
            assert_eq!(rows[0]["variant"], "int8-convrot", "{convrot}");
            assert_eq!(rows[1]["repo"], "SceneWorks/krea-2-turbo-mlx", "{convrot}");
            assert_eq!(rows[1]["variant"], "bf16", "{convrot}");
            assert!(is_co_requisite_download(&rows[1]), "{convrot}");
        }

        let ordinary = json!({"model":"krea_2_turbo","advanced":{"convRot":false}});
        let selected = selected_portable_model_artifact_closure(
            model,
            "candle",
            "linux",
            None,
            ordinary.as_object().unwrap(),
        )
        .unwrap();
        assert_eq!(selected["downloads"][0]["variant"], "q8");
        assert!(!selected["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["componentId"] == "krea_convrot_base"));

        let selected = selected_portable_model_artifact_closure(
            model,
            "mlx",
            "macos",
            None,
            request.as_object().unwrap(),
        )
        .unwrap();
        assert_eq!(selected["downloads"][0]["variant"], "q8");
        assert!(!selected["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["componentId"] == "krea_convrot_base"));
    }

    #[test]
    fn portable_candle_krea_w4a8_freezes_checkpoint_and_dense_base() {
        let manifest = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
        let model = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == "krea_2_turbo")
            .unwrap();
        for request in [
            json!({"model":"krea_2_turbo","variant":"w4a8"}),
            json!({"model":"krea_2_turbo","advanced":{"quantTier":" W4A8 "}}),
        ] {
            let requested = requested_runtime_variant(request.as_object().unwrap());
            assert_eq!(requested.as_deref(), Some("w4a8"), "{request}");
            for platform in ["windows", "linux"] {
                let selected = selected_portable_model_artifact_closure(
                    model,
                    "candle",
                    platform,
                    requested.as_deref(),
                    request.as_object().unwrap(),
                )
                .unwrap();
                let rows = selected["downloads"].as_array().unwrap();
                assert_eq!(rows.len(), 2, "{request} {platform}");
                assert_eq!(rows[0]["repo"], "SceneWorks/krea-2-turbo-w4a8");
                assert_eq!(rows[0]["variant"], "w4a8");
                // `files: []` downloads the whole published repo (the transformer + its card).
                assert_eq!(rows[0]["files"], json!([]));
                assert!(!is_co_requisite_download(&rows[0]));
                assert_eq!(rows[1]["repo"], "SceneWorks/krea-2-turbo-mlx");
                assert_eq!(rows[1]["variant"], "bf16");
                assert_eq!(rows[1]["componentId"], "krea_w4a8_base");
                assert!(is_co_requisite_download(&rows[1]));
            }
        }
        // macOS / MLX never selects the CUDA-only tier, so it never freezes its base either.
        let request = json!({"model":"krea_2_turbo","variant":"w4a8"});
        let selected = selected_portable_model_artifact_closure(
            model,
            "mlx",
            "macos",
            Some("w4a8"),
            request.as_object().unwrap(),
        )
        .unwrap();
        assert!(!selected["downloads"]
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["componentId"] == "krea_w4a8_base"
                || row["repo"] == "SceneWorks/krea-2-turbo-w4a8"));
    }

    #[test]
    fn an_unknown_decoder_choice_is_refused_never_replaced() {
        let yue2 = builtin_yue2();
        let request = |group: &str, option: &str| {
            resolve_co_requisite_choices(
                &yue2,
                Some("bf16"),
                &BTreeMap::from([(group.to_owned(), option.to_owned())]),
            )
        };
        assert_eq!(
            request("decoder", "fp16"),
            Err(CoRequisiteChoiceError::UnknownOption {
                group: "decoder".to_owned(),
                option: "fp16".to_owned(),
                declared: vec!["standard".to_owned(), "legacy".to_owned()],
            })
        );
        assert!(matches!(
            request("vocoder", "standard"),
            Err(CoRequisiteChoiceError::UnknownGroup { .. })
        ));
        // A model with no choice groups refuses any requested choice rather than ignoring it.
        let plain = json!({"id": "plain", "downloads": [
            {"provider": "huggingface", "repo": "owner/plain"}
        ]});
        assert!(matches!(
            resolve_co_requisite_choices(
                &plain,
                None,
                &BTreeMap::from([("decoder".to_owned(), "legacy".to_owned())])
            ),
            Err(CoRequisiteChoiceError::UnknownGroup { .. })
        ));
    }

    #[test]
    fn a_malformed_choice_default_keeps_every_option_instead_of_dropping_one() {
        let mut yue2 = builtin_yue2();
        for row in yue2["downloads"].as_array_mut().unwrap() {
            if let Some(choice) = row.get_mut("choice") {
                choice.as_object_mut().unwrap().remove("default");
            }
        }
        let rows = model_co_requisite_downloads_for_variant(&yue2, Some("bf16"));
        assert_eq!(repos(&rows), ["m-a-p/YuE2-Vae", "m-a-p/YuE2-Vae-legacy"]);
        assert_eq!(
            resolve_co_requisite_choices(&yue2, Some("bf16"), &BTreeMap::new()),
            Err(CoRequisiteChoiceError::NoSingleDefault {
                group: "decoder".to_owned()
            })
        );
    }

    #[test]
    fn every_yue2_tier_selects_the_upstream_original_and_never_a_rehost_or_cover_dependency() {
        // The download-selection resolution point the worker guard and the API share. A q8 / q4
        // request must fetch the exact bf16 original (the tier is derived locally): same repo,
        // revision and files. Mutation that reds this: point a tier row at a `SceneWorks/…` re-host,
        // or add a SheetSage2 / MERT row to `downloads`.
        let yue2 = builtin_yue2();
        let bf16 = model_download_for_variant(&yue2, "bf16").expect("bf16 row");
        for platform in ["macos", "windows", "linux"] {
            for variant in ["bf16", "q8", "q4"] {
                let closure = selected_model_artifact_closure(&yue2, platform, Some(variant));
                let downloads = closure["downloads"].as_array().unwrap();
                let primary = &downloads[0];
                assert_eq!(primary["variant"], variant);
                for key in ["repo", "revision", "files"] {
                    assert_eq!(primary[key], bf16[key], "{platform}/{variant}/{key}");
                }
                assert_eq!(repos(downloads), ["m-a-p/YuE2-3B", "m-a-p/YuE2-Vae"]);
                for repo in repos(downloads) {
                    assert!(repo.starts_with("m-a-p/YuE2"), "{repo}");
                    assert!(
                        !repo.contains("SheetSage") && !repo.contains("MERT"),
                        "{repo}"
                    );
                }
            }
        }
    }
}
