//! Detects the architecture family of a LoRA file from its safetensors header.
//!
//! The detector inspects the tensor key names parsed from a safetensors
//! header and matches them against a table of architecture signatures.
//! It is deliberately conservative: it only returns a family when the
//! evidence is strong and unambiguous. Callers should treat `None` as
//! "we cannot prove the user is wrong" and accept a user-supplied family,
//! while a `Some(family)` that disagrees with a user-supplied family is
//! grounds to reject the import.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

/// Errors returned when reading a safetensors header from disk.
#[derive(Debug)]
pub enum SafetensorsHeaderError {
    /// The header bytes could not be read from disk.
    Io(std::io::Error),
    /// The file did not contain a valid safetensors header (too short,
    /// implausible length, or non-JSON contents).
    InvalidHeader,
    /// The header parsed cleanly but the file is too small to hold the tensor
    /// data the header declares — the file is truncated/incomplete (e.g. an
    /// interrupted download). `declared` is the minimum size the header implies
    /// (`8 + header_len + max(tensor data_offsets end)`), `actual` is the size
    /// on disk.
    IncompleteData { declared: u64, actual: u64 },
}

impl std::fmt::Display for SafetensorsHeaderError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "{error}"),
            Self::InvalidHeader => formatter.write_str("invalid safetensors header"),
            Self::IncompleteData { declared, actual } => write!(
                formatter,
                "incomplete or truncated safetensors: file is {actual} bytes but the header \
                 declares tensor data requiring at least {declared} bytes"
            ),
        }
    }
}

impl std::error::Error for SafetensorsHeaderError {}

/// Reads and JSON-decodes the safetensors header from `path`. The file
/// layout is: 8-byte little-endian header length, then the JSON header,
/// then tensor data — only the header is read.
pub fn read_safetensors_header(path: &Path) -> Result<Value, SafetensorsHeaderError> {
    use crate::safetensors::{
        read_file_header, HeaderError, HeaderJsonPolicy, MAX_ADAPTER_HEADER_BYTES,
    };
    let descriptor = read_file_header(path, MAX_ADAPTER_HEADER_BYTES, HeaderJsonPolicy::Standard)
        .map_err(|error| match error {
        HeaderError::Io(error) => SafetensorsHeaderError::Io(error),
        _ => SafetensorsHeaderError::InvalidHeader,
    })?;
    let header = descriptor.value;
    let declared = descriptor
        .data_start
        .checked_add(max_tensor_data_end(&header))
        .ok_or(SafetensorsHeaderError::InvalidHeader)?;
    if descriptor.file_len < declared {
        return Err(SafetensorsHeaderError::IncompleteData {
            declared,
            actual: descriptor.file_len,
        });
    }
    Ok(header)
}

/// The largest `data_offsets` end across all tensor entries in a parsed
/// safetensors header — i.e. the length of the tensor data section the header
/// declares. The `__metadata__` key and any entry without a well-formed
/// two-element `data_offsets` array contribute nothing (they carry no tensor
/// bytes). Returns 0 for a header with no tensors.
fn max_tensor_data_end(header: &Value) -> u64 {
    let Some(entries) = header.as_object() else {
        return 0;
    };
    entries
        .iter()
        .filter(|(key, _)| key.as_str() != "__metadata__")
        .filter_map(|(_, tensor)| {
            tensor
                .get("data_offsets")
                .and_then(Value::as_array)
                .and_then(|offsets| offsets.get(1))
                .and_then(Value::as_u64)
        })
        .max()
        .unwrap_or(0)
}

/// Returns the first `.safetensors` file at or below `path`. When `path`
/// itself is a `.safetensors` file it is returned directly. Returns `None`
/// when no file is found or `path` is neither a file nor a directory.
///
/// Hidden entries are skipped ([`is_hidden_file`]) — the `read_dir` here is
/// *unordered*, so an AppleDouble sidecar (`._adapter.safetensors`) could
/// otherwise be returned in place of the real adapter (SceneWorks#1333).
pub fn first_safetensors_path(path: &Path) -> Option<PathBuf> {
    if path.is_file() && is_safetensors_file(path) {
        return Some(path.to_path_buf());
    }
    if !path.is_dir() {
        return None;
    }
    let mut stack = vec![path.to_path_buf()];
    while let Some(current) = stack.pop() {
        let entries = fs::read_dir(current).ok()?;
        for entry in entries.flatten() {
            let entry_path = entry.path();
            if entry_path.is_dir() {
                stack.push(entry_path);
            } else if is_safetensors_file(&entry_path) {
                return Some(entry_path);
            }
        }
    }
    None
}

/// True when `path`'s file name begins with `.` — a hidden entry that is never
/// a weight or adapter file.
///
/// macOS writes an **AppleDouble sidecar** (`._<name>`) beside a file whenever
/// it must persist extended attributes on a volume with no native xattr support
/// (exFAT/FAT drives, SMB/NFS shares, cloud-sync folders); they also survive a
/// Finder copy or a zip round-trip. `._model.safetensors` has extension
/// `safetensors`, so an extension-only filter admits it — and since `.` sorts
/// first, a sorted loader opens it *before* the real file, hits its AppleDouble
/// magic, and dies on a bogus header length (SceneWorks#1333). No legitimate
/// weight file starts with `.`, so skipping hidden entries is exact.
///
/// Mirrors `gen_core::weightsmeta::is_hidden_file`, restated here because
/// `sceneworks-core` deliberately carries no gen-core dependency.
pub fn is_hidden_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with('.'))
}

/// True when `path` is a loadable `.safetensors` file: the extension matches
/// (case-insensitively — some re-hosted checkpoints ship `.SAFETENSORS`) and the
/// entry is not hidden.
///
/// This is the predicate every directory scan should use. A bare extension test
/// admits macOS AppleDouble sidecars — see [`is_hidden_file`].
pub fn is_safetensors_file(path: &Path) -> bool {
    has_safetensors_extension(path) && !is_hidden_file(path)
}

fn has_safetensors_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("safetensors"))
}

/// The worker and API inspect the same first usable record path and declared filename.
pub fn adapter_record_path(lora: &Value) -> Option<PathBuf> {
    ["installedPath", "sourcePath", "path"]
        .into_iter()
        .filter_map(|key| lora.get(key).and_then(Value::as_str))
        .chain(
            lora.get("source")
                .and_then(|source| source.get("path"))
                .and_then(Value::as_str),
        )
        .map(str::trim)
        .find(|path| !path.is_empty())
        .map(PathBuf::from)
}

pub fn declared_adapter_file(lora: &Value) -> Option<&str> {
    lora.get("files")
        .and_then(Value::as_array)
        .and_then(|files| files.first())
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// Resolves the adapter file to load from a LoRA record `dir`, preferring `declared`
/// (the plain filename the record's manifest `files` list names) when it exists,
/// otherwise falling back to [`first_safetensors_path`] (sc-10221).
///
/// A trainer leaves periodic step checkpoints (`<stem>-stepNNN.safetensors`, `save_every`
/// default 250) in the same folder as the final `<stem>.safetensors`; a bare directory
/// scan (`first_safetensors_path`, unordered `read_dir`) can therefore load an
/// under-trained checkpoint — and since `-stepNNN` sorts before `.safetensors`, a
/// checkpoint is even the likely pick. Honoring the declared final name loads the
/// intended adapter deterministically.
///
/// `declared` is treated as untrusted (it rides the job payload): only a plain in-`dir`
/// filename — no path separators, not `.`/`..` — is accepted, so a crafted `files` value
/// cannot redirect the load outside `dir`. Anything else falls through to the scan.
pub fn resolve_adapter_in_dir(dir: &Path, declared: Option<&str>) -> Option<PathBuf> {
    if let Some(name) = declared.map(str::trim).filter(|name| !name.is_empty()) {
        let is_plain = name != "."
            && name != ".."
            && !name.contains('/')
            && !name.contains('\\')
            && Path::new(name).file_name().and_then(|value| value.to_str()) == Some(name);
        if is_plain {
            let candidate = dir.join(name);
            if candidate.is_file() && is_safetensors_file(&candidate) {
                return Some(candidate);
            }
        }
    }
    first_safetensors_path(dir)
}

/// Exact file selection for families that bind an inspected file between API and worker.
/// Other families retain their existing selector. A selected file may stay in its adapter directory or its own HF
/// repository blob store, never a sibling repository or arbitrary symlink destination.
pub fn resolve_adapter_for_model(
    path: &Path,
    declared: Option<&str>,
    model: &str,
) -> Option<PathBuf> {
    if !matches!(
        model,
        "flux3_klein" | "flux3_klein_base" | crate::training::ideogram::BASE_ID
    ) {
        return if path.is_dir() {
            resolve_adapter_in_dir(path, declared)
        } else {
            path.is_file().then(|| path.to_path_buf())
        };
    }
    resolve_exact_adapter_file(path, declared)
}

/// Resolve an exact adapter without falling back from a declared file to a sibling checkpoint.
pub fn resolve_exact_adapter_file(path: &Path, declared: Option<&str>) -> Option<PathBuf> {
    if let Some(name) = declared {
        if name.is_empty()
            || name == "."
            || name == ".."
            || name.contains('/')
            || name.contains('\\')
            || !is_safetensors_file(Path::new(name))
        {
            return None;
        }
    }
    let candidate = if path.is_dir() {
        if let Some(name) = declared {
            let candidate = path.join(name);
            if !candidate.is_file() {
                return None;
            }
            candidate
        } else {
            first_safetensors_path(path)?
        }
    } else {
        // HF file links normalize to extensionless blob names in the worker. The actual
        // safetensors header/identity is re-read by both consumers, not inferred from suffix.
        if !path.is_file() || is_hidden_file(path) {
            return None;
        }
        path.to_path_buf()
    };
    let root = if path.is_dir() { path } else { path.parent()? };
    let target = candidate.canonicalize().ok()?;
    let within_dir = target.starts_with(root.canonicalize().ok()?);
    let own_hf_blob = root
        .ancestors()
        .filter(|parent| parent.file_name().is_some_and(|name| name == "snapshots"))
        .filter_map(Path::parent)
        .filter(|repo| {
            repo.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("models--"))
        })
        .filter_map(|repo| repo.join("blobs").canonicalize().ok())
        .any(|blobs| target.starts_with(blobs));
    (within_dir || own_hf_blob).then_some(candidate)
}

/// Returns the detected family for a base model directory or file.
///
/// Detection strategy, in priority order:
/// 1. Diffusers `model_index.json` `_class_name` — canonical for diffusers
///    snapshots and the most reliable signal.
/// 2. Safetensors header architecture detection via [`detect_lora_family`] —
///    the architecture-prefix substrings (e.g. `transformer.transformer_blocks.`)
///    appear in base models as well as LoRAs, so the same detector usefully
///    classifies single-file diffusers checkpoints.
///
/// Returns `Ok(None)` when no confident signal is available — callers should
/// treat that as "unassociated" rather than as an error.
pub fn detect_model_family(path: &Path) -> Result<Option<String>, SafetensorsHeaderError> {
    if path.is_dir() {
        if let Some(family) = read_diffusers_model_index_family(path) {
            return Ok(Some(family));
        }
    } else if path.is_file()
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("model_index.json"))
    {
        if let Some(parent) = path.parent() {
            if let Some(family) = read_diffusers_model_index_family(parent) {
                return Ok(Some(family));
            }
        }
    }
    let Some(safetensors_path) = first_safetensors_path(path) else {
        return Ok(None);
    };
    let header = read_safetensors_header(&safetensors_path)?;
    Ok(detect_lora_family(&header))
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct FamilyMismatch {
    pub supplied: String,
    pub detected: String,
}

/// Applies the shared import policy for detected architecture families.
///
/// A confident detector result rejects a conflicting user-supplied family; a
/// missing detector result keeps the supplied family, if any.
pub fn reconcile_detected_family(
    supplied: Option<String>,
    detected: Option<String>,
) -> Result<Option<String>, FamilyMismatch> {
    match (supplied, detected) {
        (Some(supplied), Some(detected)) => {
            // Compare on the canonical family token, not the raw string, so spelling
            // variants of one family agree: a user-supplied `krea-2` (the UI's hyphen
            // form) against a detected `krea_2` (the catalog/trainer token), or
            // ai-toolkit's separator-less `krea2`. Store the canonical token so the
            // recorded family matches `loraCompatibility.families` exactly.
            let canonical_supplied = canonical_lora_family(&supplied);
            let canonical_detected = canonical_lora_family(&detected);
            // A detected *base architecture* family also satisfies a declared, more specific
            // model family built on that architecture. A Chroma checkpoint (`chroma`) with no
            // metadata detects as `flux`; FLUX.2 [klein] / [dev] (`flux2-klein` / `flux2-dev`)
            // carry no variant signature and detect as the base `flux2`. Without this, every
            // legitimate Chroma / klein / dev download or import fails as a false mismatch.
            // Keep the *declared* family — it is the model's true identity (a klein model must
            // stay `flux2-klein`, a Chroma LoRA `chroma`), and the base is only what the
            // detector falls back to when the variant shares the base's tensor layout.
            if canonical_supplied == canonical_detected
                || detected_base_architecture_satisfies_declared(
                    &canonical_supplied,
                    &canonical_detected,
                )
            {
                Ok(Some(canonical_supplied))
            } else {
                Err(FamilyMismatch { supplied, detected })
            }
        }
        (None, Some(detected)) => Ok(Some(canonical_lora_family(&detected))),
        (Some(supplied), None) => Ok(Some(canonical_lora_family(&supplied))),
        (None, None) => Ok(None),
    }
}

/// Adds model-manifest defaults derived from the imported model type/family.
/// Existing author-supplied fields are preserved.
pub fn apply_model_manifest_defaults(
    entry: &mut Map<String, Value>,
    model_type: &str,
    family: Option<&str>,
) {
    entry
        .entry("downloads".to_owned())
        .or_insert_with(|| Value::Array(Vec::new()));
    entry
        .entry("defaults".to_owned())
        .or_insert_with(|| json!({}));
    entry
        .entry("limits".to_owned())
        .or_insert_with(|| json!({}));
    entry.entry("ui".to_owned()).or_insert_with(|| json!({}));

    let Some(family) = family
        .map(normalize_model_family)
        .filter(|value| !value.is_empty())
    else {
        entry
            .entry("loraCompatibility".to_owned())
            .or_insert_with(|| json!({}));
        return;
    };

    if let Some(adapter) = model_adapter_for_family(&family) {
        entry
            .entry("adapter".to_owned())
            .or_insert_with(|| Value::String(adapter.to_owned()));
    }

    let capabilities = model_capabilities_for_type_and_family(model_type, &family);
    if !capabilities.is_empty() {
        entry.entry("capabilities".to_owned()).or_insert_with(|| {
            Value::Array(
                capabilities
                    .into_iter()
                    .map(|capability| Value::String(capability.to_owned()))
                    .collect(),
            )
        });
    }

    let compatibility = entry
        .entry("loraCompatibility".to_owned())
        .or_insert_with(|| json!({}));
    if let Some(object) = compatibility.as_object_mut() {
        object
            .entry("families".to_owned())
            .or_insert_with(|| json!([family]));
    }

    apply_family_studio_surface_defaults(entry, &family);
}

/// Stamp the resolution / img2img Studio surface an imported model needs to match its builtin sibling
/// (sc-14071, epic 14015). An imported entry ships empty `limits` / `defaults` / `ui`, so without this
/// the Studio resolution picker falls back to its bare 4-option list (`selectedModel.limits.resolutions`
/// is empty) and never offers img2img. Every field is `or_insert_with`, so an author-supplied value
/// always wins — this only fills the gaps the import path leaves. Family-scoped: only families with a
/// stamped surface below are touched; every other family is left exactly as before.
///
/// **`krea-2`** mirrors the builtin `krea_2_turbo` entry (config/manifests/builtin.models.jsonc): the
/// 15-bucket ÷16-aligned ≤2048² resolution list, the 1024² default, `mlx.minMemoryGb` 48 (the ≤1536²
/// visibility floor + the >1536² memory-gate anchor, sc-13959 — an empty `mlx` block would offer 2048²
/// unconditionally on any Mac), the `ui.img2img` toggle + `img2imgStrength` slider (reference-guided
/// latent-init, resolved by the worker's `resolve_img2img_init_generic`), and — for the native
/// Kontext-style edit surface on MLX and Candle (sc-14119) — the `ui.editReferences`
/// optional-second-image slot the Edit tab renders
/// (the `edit_image` capability is stamped by `model_capabilities_for_type_and_family`). The
/// `editReferences` copy mirrors the builtin Turbo entry (image 1 required + image 2 optional, fixed
/// order).
///
/// **`mage-flow`** (sc-15036) mirrors the builtin `mage_flow_base` entry: its 13-bucket ÷16-aligned
/// 512–2048 resolution ladder, the 1024² default, the binding `requiresDimensionsMultipleOf: 16`
/// stride (NR-MMDiT patch=1 over a 16×-downsampled latent — without it the free Width/Height
/// override would offer sizes the engine rejects), and the 30-step / CFG-5 undistilled Base
/// sampling defaults a fine-tune inherits. It deliberately declares **no** `mlx.quantize`: a
/// fine-tuned checkpoint is DENSE bf16 and the builtin q4/q8 tiers are pre-quantized artifacts with
/// an 8-bit floor on `norm_out.linear` and the text-encoder decoder layers (sc-15071) that a naive
/// load-time quantize does not reproduce — so packing one at load would render a tiled texture
/// rather than the prompt. It DOES declare `mlx.minMemoryGb`, which the builtin does not, precisely
/// because loading dense is what makes the sc-13959 >1536² gate matter here. No `ui.img2img` and no
/// `ui.editReferences`: the non-edit Mage variants advertise no conditioning at all.
fn apply_family_studio_surface_defaults(entry: &mut Map<String, Value>, family: &str) {
    match family {
        "krea-2" => apply_krea_2_studio_surface_defaults(entry),
        // sc-26680: an imported dense MiniMax-H3 DiT takes the shipped base partition's surface.
        "minimax-h3" => crate::minimax_h3_import::apply_minimax_h3_studio_surface_defaults(entry),
        _ => {}
    }
}

/// The `krea-2` Studio surface — see [`apply_family_studio_surface_defaults`].
fn apply_krea_2_studio_surface_defaults(entry: &mut Map<String, Value>) {
    if let Some(limits) = entry
        .entry("limits".to_owned())
        .or_insert_with(|| json!({}))
        .as_object_mut()
    {
        limits.entry("resolutions".to_owned()).or_insert_with(|| {
            json!([
                "1024x1024",
                "768x1024",
                "1024x768",
                "1280x720",
                "720x1280",
                "1216x832",
                "832x1216",
                "1152x896",
                "896x1152",
                "1536x1536",
                "2048x1152",
                "1152x2048",
                "2048x1408",
                "1408x2048",
                "2048x2048"
            ])
        });
    }
    if let Some(defaults) = entry
        .entry("defaults".to_owned())
        .or_insert_with(|| json!({}))
        .as_object_mut()
    {
        defaults
            .entry("resolution".to_owned())
            .or_insert_with(|| json!("1024x1024"));
    }
    if let Some(mlx) = entry
        .entry("mlx".to_owned())
        .or_insert_with(|| json!({}))
        .as_object_mut()
    {
        mlx.entry("minMemoryGb".to_owned())
            .or_insert_with(|| json!(48));
    }
    if let Some(ui) = entry
        .entry("ui".to_owned())
        .or_insert_with(|| json!({}))
        .as_object_mut()
    {
        ui.entry("img2img".to_owned())
            .or_insert_with(|| json!(true));
        ui.entry("img2imgStrength".to_owned()).or_insert_with(|| {
            json!({
                "label": "Reference strength",
                "default": 0.5,
                "min": 0.0,
                "max": 1.0,
                "step": 0.05
            })
        });
        // Kontext edit second-image slot (sc-14119, mirrors the builtin krea_2_turbo `ui` block): the
        // `krea2_identity_edit` edit optionally takes a SECOND source (image 1 required + image 2
        // optional, FIXED order). Presence of this object makes the Studio render the optional second
        // slot in Edit mode; the worker + engine (`krea_2_turbo_edit` MultiReference) cap at two and
        // preserve order. Ignored outside `edit_image`.
        ui.entry("editReferences".to_owned()).or_insert_with(|| {
            json!({
                "secondaryLabel": "Image 2 (optional)",
                "secondaryHint": "Optional — a second image combined with Image 1 in a fixed order (Image 1, then Image 2). In your instruction, refer to each subject by position (\"the person in image 1 / image 2\") or by description (\"the woman in the green jacket\") — either works."
            })
        });
    }
}

pub fn model_adapter_for_family(family: &str) -> Option<&'static str> {
    crate::model_facts::import_adapter_for_family(family)
}

pub fn model_capabilities_for_type_and_family(model_type: &str, family: &str) -> Vec<&'static str> {
    match (
        model_type.trim().to_ascii_lowercase().as_str(),
        normalize_model_family(family).as_str(),
    ) {
        // No `character_image`: the native Z-Image lane has no IP-Adapter/reference-conditioning
        // code, and no Z-Image IP-Adapter exists upstream
        // (sc-2005). Custom z-image models that override capabilities can still
        // re-declare it, but the family default shouldn't claim what it can't do.
        ("image", "z-image") => vec!["text_to_image"],
        ("image", "qwen-image") => vec!["text_to_image"],
        // Qwen-Image 2.1 (sc-24108): the family DEFAULT stays text-to-image. The builtin entry
        // declares its reference/edit operations itself, but the worker keys that route on the
        // builtin id `qwen_image_2_1` (`is_qwen_image_2_1_edit`), so a custom model on this family
        // has no edit route and its default must not claim one.
        ("image", "qwen-image-2-1") => vec!["text_to_image"],
        // Qwen Image, Lens, Chroma, imported SDXL, and imported Mage-Flow have no distinct
        // style-variation execution mode. Their builtin entries and imported-family defaults must
        // agree where both exist so an imported checkpoint cannot restore the hidden no-op removed
        // by sc-18481. Imported SDXL also has no model-specific edit route: only the exact builtin
        // ids are admitted by the native SDXL edit/IP-Adapter route tables.
        //
        // Lens and Chroma have no distinct style-variation execution mode. Their builtin entries
        // and imported-family defaults must agree so an imported checkpoint cannot restore the
        // hidden no-op removed by sc-18481.
        ("image", "sensenova-u1") => vec!["text_to_image", "edit_image", "vqa", "interleave"],
        ("image", "flux") => vec!["text_to_image"],
        // FLUX.2 (sc-11043, epic 11037): imported single-file Klein checkpoints, which reach a
        // loader only as NVFP4 through the shared codec. Text-to-image ONLY, and deliberately
        // narrower than the builtin `flux2_klein_9b` entry's edit/reference/character surface: the
        // native-NVFP4 admission gate serves the proven generate surface alone, because edit,
        // pose, and multi-phase lanes introduce companion modules that have not been validated
        // against packed E2M1 weights. Advertising more here would offer operations the router
        // refuses. Only imported/user flux2 models are affected; the builtin entries declare their
        // own `capabilities`.
        ("image", "flux2") => vec!["text_to_image"],
        ("image", "flux3") => vec!["text_to_image"],
        ("image", "chroma") => vec!["text_to_image"],
        ("image", "kolors") => vec!["text_to_image", "character_image"],
        ("image", "sdxl") => vec!["text_to_image"],
        // SD3 / SD3.5 (epic 7841, native MLX and Candle). Text-to-image flow-matching MMDiT;
        // img2img/inpaint are exposed by the diffusers pipelines but are not wired in
        // SceneWorks yet, so the family default advertises only what the shared native
        // backend routes serve today (sc-7874 declares the LoRA-compatibility family).
        ("image", "sd3") => vec!["text_to_image"],
        // Anima (epic 10512) is an anime text-to-image DiT served by native MLX and Candle.
        // LoRA-capable (`supports_lora`/`supports_lokr`, sc-10521); no edit/inpaint,
        // reference/IP-Adapter, or distinct style surface, so the family default is t2i-only.
        ("image", "anima") => vec!["text_to_image"],
        // Krea 2 (epic 14015): imported single-file Krea 2 checkpoints. The native MLX and Candle
        // KreaImported lanes serve text-to-image (sc-14018), img2img (sc-14071 — reference-guided latent-init, exposed via the
        // `ui.img2img` toggle stamped by `apply_family_studio_surface_defaults`, NOT a capabilities
        // value: z-image owns "image_to_image" for its edit-mode img2img), AND the Kontext instruction
        // `edit_image` surface on both backends (sc-14119 — the source rides as in-context tokens +
        // grounds the Qwen3-VL vision tower, driven by the `krea2_identity_edit` LoRA). `edit_image`
        // pairs with the `ui.editReferences` slot `apply_family_studio_surface_defaults` also stamps.
        // Still NOT `character_image` (no IP-Adapter/identity surface on the bare transformer). The
        // match keys on the normalized hyphen form `krea-2` (`normalize_model_family("krea_2")`). This
        // default only affects imported/user krea_2 models; the builtin krea_2 entries declare their
        // own `capabilities` explicitly, so `apply_model_manifest_defaults` never changes them.
        ("image", "krea-2") => vec!["text_to_image", "edit_image"],
        // Mage-Flow (epic 14034). The non-edit variants — the only ones that are a training target,
        // and therefore the only ones a full base fine-tune (sc-15036) can be derived from —
        // advertise NO conditioning on their descriptor: no reference, no multi-reference, no edit.
        // So text-to-image only: there is no separate style-variation route, `edit_image` needs a
        // `mage_flow_edit*` checkpoint, and there is no `character_image` identity surface.
        // Bernini still-image companion (epic 4699 / sc-5424): the same `Modality::Both`
        // engine the video `bernini` family uses, but the image-typed catalog id
        // (`bernini_image`) exposes only the still tasks — t2i (text→image) and i2i
        // (`edit_image`, the source-image edit via `Conditioning::Reference`). No
        // `character_image` or distinct style mode (no IP-Adapter/style surface). The MLX descriptor has
        // no adapter slot; Candle supports LoRA/LoKr and is represented as Candle-only matrix cells.
        ("image", "bernini") => vec!["text_to_image", "edit_image"],
        ("video", "ltx-video") => vec![
            "image_to_video",
            "text_to_video",
            "first_last_frame",
            "extend_clip",
            "video_bridge",
        ],
        ("video", "wan-video") => vec![
            "image_to_video",
            "text_to_video",
            "first_last_frame",
            "extend_clip",
            "video_bridge",
            "replace_person",
        ],
        // Stable Video Diffusion is image-conditioned only (no text prompt) and
        // does not support the timeline/replacement modes.
        ("video", "svd") => vec!["image_to_video"],
        // Bernini (epic 4699) is a Wan2.2-T2V-A14B renderer + Qwen2.5-VL semantic
        // planner whose engine descriptor is `Modality::Both` with conditioning
        // `[Reference, MultiReference, VideoClip]`. The video task surface maps onto
        // SceneWorks modes (sc-4703 / sc-5425): `text_to_video` (t2v), `video_to_video`
        // (v2v — a source clip edit), `reference_to_video` (r2v — subject reference
        // images → video), `reference_video_to_video` (rv2v — source clip + reference
        // images), `multi_video_to_video` (mv2v — multiple source clips), and `ads2v`
        // (source video + reference video + reference images). Bernini has no classic
        // still-image-to-video (its renderer is T2V, not I2V). The t2i/i2i image
        // companion is a separate image-typed catalog id (tracked under epic 4699), not
        // declared here.
        ("video", "bernini") => vec![
            "text_to_video",
            "video_to_video",
            "reference_to_video",
            "reference_video_to_video",
            "multi_video_to_video",
            "ads2v",
        ],
        // SCAIL-2 (epic 5439) is a Wan2.1-14B I2V end-to-end character-animation
        // engine: a reference character image + a driving video → an animated clip.
        // Its engine descriptor is `Modality::Video` with conditioning
        // `[Reference, Mask, MultiReference, ControlClip]`. It serves the standalone
        // `animate_character` mode (sc-5448, the worker paints the color-coded masks
        // from native SAM3) and cross-identity `replace_person` (sc-5452, the same
        // engine with replace_flag=true, as the higher-quality backend behind the
        // existing person-track replacement pipeline). LoRA is sc-5451 — not declared
        // until wired. Multi-character (paired ref+mask) awaits the engine
        // request-contract extension (sc-5583).
        ("video", "scail2") => vec!["animate_character", "replace_person"],
        _ => Vec::new(),
    }
}

pub(crate) fn normalize_model_family(family: &str) -> String {
    crate::model_family::normalized(family)
}

/// The shared canonical stored family identity; unknown/custom tokens remain supported.
pub fn canonical_lora_family(family: &str) -> String {
    crate::model_family::canonical(family)
}

/// True when a *detected* base-architecture family legitimately satisfies a declared,
/// more specific model family — i.e. the declared family's weights share that base
/// architecture's tensor layout, so [`detect_model_family`] can only report the base.
/// These are exactly the families that also load the base architecture's LoRAs, so this
/// consults the same [`extra_compatible_lora_families`] registry to stay in lockstep:
///
/// * Chroma (`chroma`) is FLUX.1-schnell-derived; a metadata-less Chroma checkpoint has
///   byte-for-byte the same tensor keys as FLUX.1, so key detection reports `flux`.
/// * FLUX.2 [klein] / [dev] (`flux2-klein` / `flux2-dev`) carry no klein/dev-specific
///   tensor signature, so detection reports the base `flux2`.
///
/// The reason such a model accepts the base family's LoRAs is precisely that it *is*
/// that base architecture, which is why the accept-detection and load-LoRA relations
/// coincide. Both arguments must already be canonical (see [`canonical_lora_family`]).
/// Directional on purpose: only a detected *base* satisfies a declared *variant*, never
/// the reverse, so a genuinely wrong download/import is still a confident mismatch.
fn detected_base_architecture_satisfies_declared(declared: &str, detected: &str) -> bool {
    extra_compatible_lora_families(declared).contains(&detected)
        || training_adapter_base_family(declared) == Some(detected)
}

/// The base architecture a catalog training-adapter family is a LoRA *for*. A de-distill
/// training adapter (the frozen LoRA a trainer applies to a step-distilled base while
/// training) is a genuine LoRA over that base's modules, so [`detect_model_family`] correctly
/// reports the base — e.g. ostris' Z-Image-Turbo adapter's `diffusion_model.layers.{i}.attention.*`
/// keys read as `z-image`. The catalog keeps a family of its own for these utilities so no
/// family-keyed gate (pickers, tier/repo resolution, LoRA compatibility, training bases)
/// mistakes one for a Z-Image model, which is why this is NOT expressed through
/// [`extra_compatible_lora_families`]. Without it, every download of the adapter fails with
/// "appear to be z-image, but the catalog declared family zimage_training_adapter".
/// `declared` must already be canonical. Directional like its caller: base weights satisfy a
/// declared adapter family; an adapter family never satisfies a declared base.
fn training_adapter_base_family(declared: &str) -> Option<&'static str> {
    match declared {
        "zimage-training-adapter" => Some(crate::model_family::Z_IMAGE),
        "minimax-h3-image-training-adapter" => Some(crate::model_family::MINIMAX_H3_IMAGE),
        _ => None,
    }
}

fn read_diffusers_model_index_family(dir: &Path) -> Option<String> {
    let index_path = dir.join("model_index.json");
    let bytes = fs::read(&index_path).ok()?;
    let index: Value = serde_json::from_slice(&bytes).ok()?;
    let class_name = index.get("_class_name").and_then(Value::as_str)?;
    // Mage-Flow's MMDiT tensor names overlap Qwen-Image, so the directory classifier must use
    // the exact pipeline + transformer contract rather than accepting a class-name lookalike.
    if class_name.eq_ignore_ascii_case("MageFlowPipeline") {
        let config: Value =
            serde_json::from_slice(&fs::read(dir.join("transformer").join("config.json")).ok()?)
                .ok()?;
        let is_mage = config
            .get("_class_name")
            .and_then(Value::as_str)
            .is_some_and(|value| value == "MageFlow")
            && config.get("in_channels").and_then(Value::as_u64) == Some(128)
            && config.get("hidden_size").and_then(Value::as_u64) == Some(3072)
            && config.get("depth").and_then(Value::as_u64) == Some(12);
        return is_mage.then(|| "mage-flow".to_owned());
    }
    diffusers_class_name_to_family(class_name)
}

/// Maps a diffusers pipeline `_class_name` to a SceneWorks family. The map is
/// intentionally conservative — only return a family when the mapping is
/// unambiguous, and otherwise let the caller treat the model as unassociated.
pub fn diffusers_class_name_to_family(class_name: &str) -> Option<String> {
    crate::model_family::diffusers_class_name_to_family(class_name)
}

/// Returns the detected LoRA architecture family or `None` if the header
/// is ambiguous, empty, or matches no known signature with confidence.
pub fn detect_lora_family(header: &Value) -> Option<String> {
    if let Some(stamp) = detect_metadata_family(header) {
        return reconcile_qwen_metadata_with_keys(stamp, &collect_tensor_keys(header));
    }
    let keys = collect_tensor_keys(header);
    if keys.is_empty() {
        return None;
    }
    // Some families expose a tensor-name segment that appears in no other family
    // we detect; one such key is enough to identify them, ahead of (and exempt
    // from) the bucket scorer's `MIN_KEY_MATCHES` floor. See [`detect_unique_key_family`].
    if let Some(family) = detect_unique_key_family(&keys) {
        return Some(family);
    }
    // The MiniMax-H3 lineage (H3 video and H3-Image) shares one DiT key space, so it is decided
    // here and never handed to the bucket scorer: see [`detect_minimax_h3_lineage_family`].
    if let Some(family) = detect_minimax_h3_lineage_family(&keys) {
        return family;
    }
    let bucket = detect_bucket(&keys)?;
    match bucket {
        Bucket::WanVideo => Some(crate::model_family::WAN_VIDEO.to_owned()),
        Bucket::Flux => Some(crate::model_family::FLUX.to_owned()),
        Bucket::Flux2 => Some(crate::model_family::FLUX2.to_owned()),
        Bucket::LtxVideo => Some(crate::model_family::LTX_VIDEO.to_owned()),
        Bucket::Sd3 => Some(crate::model_family::SD3.to_owned()),
        Bucket::Ideogram => confirm_ideogram(&keys),
        Bucket::Anima => Some(crate::model_family::ANIMA.to_owned()),
        Bucket::Sdxl => Some(crate::model_family::SDXL.to_owned()),
        Bucket::Sd15 => Some(crate::model_family::SD1_5.to_owned()),
        Bucket::MmDit => disambiguate_mm_dit(&keys),
    }
}

/// Exact kohya network module emitted by the MiniMax-H3 trainer.
pub const MINIMAX_H3_TRAINER_NETWORK_MODULE: &str = "networks.lora_minimax_h3";

/// The maltrainer MOSS-Image LoRA trainer module (epic 27933). Like
/// [`MINIMAX_H3_TRAINER_NETWORK_MODULE`], `ss_network_module` is a code namespace rather than a
/// free-form label, so only this exact module is architecture evidence — a lookalike must stay
/// unclassified rather than resolve confidently.
pub const MOSS_IMAGE_TRAINER_NETWORK_MODULE: &str = "maltrainer.models.moss_image.lora";

/// Metadata flag that makes the trainer's intentional trunk-only export explicit.
pub const MINIMAX_H3_TOKEN_REFINER_METADATA_KEY: &str = "ss_h3_lora_token_refiner";

/// Header-only receipt for one validated flattened (`lora_unet_`) MiniMax-H3 adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MiniMaxH3TrainerHeaderReceipt {
    /// Source modules before the fused QKV target expands to three runtime linears.
    pub source_targets: usize,
    /// Distinct factor ranks in stable order.
    pub ranks: Vec<usize>,
    /// The file carries no token-refiner targets. For the stamped trainer export the metadata
    /// declares this explicitly; for a generic kohya file it is read from the keys.
    pub trunk_only: bool,
    /// `true` for the exact stamped trainer export (complete 50 × 4 census); `false` for a generic
    /// kohya file, which may train any non-empty subset of targets.
    pub trainer_stamped: bool,
}

/// Which tensor of one generic kohya MiniMax-H3 target a key names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum KohyaRole {
    Down,
    Up,
    Alpha,
}

/// Resolve one generic kohya `lora_unet_` key on the MiniMax-H3 DiT surface to its dotted target
/// and role, or `None` when it names no known module or role.
///
/// This mirrors inference `weightsmeta::minimax_h3_kohya_key_to_dotted` (SW-7096): both backends'
/// installs rewrite an unstamped `lora_unet_` file through that table, so a key that resolves here
/// binds at the engine and one that does not is refused there. kohya flattens module paths with
/// `_`, which is lossy (`qkv_proj`, `to_out`, `refiner_blocks`), so the path is matched against the
/// known containers and leaves rather than split on `_`. The block index is not range checked
/// here; the selected model decides whether block `i` exists.
fn minimax_h3_kohya_target(key: &str) -> Option<(String, KohyaRole)> {
    let rest = key.strip_prefix("lora_unet_")?;
    let (stem, role) = [
        (".lora_down.weight", KohyaRole::Down),
        (".lora_up.weight", KohyaRole::Up),
        (".alpha", KohyaRole::Alpha),
    ]
    .into_iter()
    .find_map(|(suffix, role)| rest.strip_suffix(suffix).map(|stem| (stem, role)))?;
    let top = match stem {
        "proj_in" | "context_embedder" | "condition_proj" | "video_patch_proj" => {
            Some(stem.to_owned())
        }
        "time_embedder_linear_1" => Some("time_embedder.linear_1".to_owned()),
        "time_embedder_linear_2" => Some("time_embedder.linear_2".to_owned()),
        "norm_out_linear" => Some("norm_out.linear".to_owned()),
        "time_embedder_proj_in" => Some("time_embedder.proj_in".to_owned()),
        "time_embedder_proj_out" => Some("time_embedder.proj_out".to_owned()),
        "final_layer_adaln_proj_linear" => Some("final_layer.adaln_proj.linear".to_owned()),
        "final_layer_video_out" => Some("final_layer.video_out".to_owned()),
        _ => stem
            .strip_prefix("pdd_proj_out_")
            .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            .map(|n| format!("pdd_proj_out.{n}")),
    };
    if let Some(top) = top {
        return Some((top, role));
    }
    let (container, tail) = [
        (
            "token_refiner_refiner_blocks_",
            "token_refiner.refiner_blocks.",
        ),
        ("token_refiner_blocks_", "token_refiner.blocks."),
        ("transformer_blocks_", "transformer_blocks."),
        ("blocks_", "blocks."),
    ]
    .into_iter()
    .find_map(|(flat, dotted)| {
        let after = stem.strip_prefix(flat)?;
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 || after.as_bytes().get(digits) != Some(&b'_') {
            return None;
        }
        Some((
            format!("{dotted}{}", &after[..digits]),
            &after[digits + 1..],
        ))
    })?;
    let leaf = match tail {
        "attn_to_q" => "attn.to_q",
        "attn_to_k" => "attn.to_k",
        "attn_to_v" => "attn.to_v",
        "attn_to_out_0" => "attn.to_out.0",
        "ff_net_0_proj" => "ff.net.0.proj",
        "ff_net_2" => "ff.net.2",
        "attn_qkv_proj" => "attn.qkv_proj",
        "attn_out_proj" => "attn.out_proj",
        "mlp_fc1" => "mlp.fc1",
        "mlp_fc2" => "mlp.fc2",
        "adaln_proj_linear" => "adaln_proj.linear",
        _ => return None,
    };
    Some((format!("{container}.{leaf}"), role))
}

/// `true` when a `ss_network_module` value claims a MiniMax-H3 trainer namespace without being the
/// exact [`MINIMAX_H3_TRAINER_NETWORK_MODULE`]. Generic trainer modules (`networks.lora`, …) are
/// not a claim and take the generic kohya route; an inexact H3 claim is refused, because the stamp
/// is a code namespace and a lookalike must not silently lose the trainer census.
/// Fizgig's exact family labels also use generic kohya layouts, not the strict trainer contract.
fn is_lookalike_minimax_h3_module(module: &str) -> bool {
    if matches!(
        module,
        "fizgig.families (minimax, lora)" | "fizgig.families (minimax_image, lora)"
    ) {
        return false;
    }
    let lower = module.to_ascii_lowercase();
    module != MINIMAX_H3_TRAINER_NETWORK_MODULE
        && (lower.contains("minimax") || lower.contains("h3"))
}

/// Validate a generic (unstamped) kohya MiniMax-H3 file without reading tensor data, as inference's
/// SW-7096 kohya route will install it: every key must resolve to a known module and role, every
/// present target needs `lora_down` and `lora_up` with composing rank, and an `alpha` (optional;
/// the engine falls back to its default alpha) must be scalar. Missing targets apply nothing.
///
/// `h3_expected` adds the MiniMax-H3 video DiT geometry for the four raw trunk leaves (50 blocks,
/// fused QKV, fused SwiGLU FC1); other leaves and the H3-Image surface are checked for rank only,
/// since the engine binds them against the selected model's real module shapes.
fn validate_minimax_h3_kohya_header(
    object: &Map<String, Value>,
    tensor_keys: &[&String],
    h3_expected: bool,
) -> Result<MiniMaxH3TrainerHeaderReceipt, String> {
    let mut groups: BTreeMap<String, BTreeMap<KohyaRole, Vec<usize>>> = BTreeMap::new();
    let mut unresolved = Vec::new();
    for key in tensor_keys {
        let Some((target, role)) = minimax_h3_kohya_target(key) else {
            unresolved.push(key.as_str());
            continue;
        };
        let shape = safetensors_header_shape(&object[key.as_str()]).ok_or_else(|| {
            format!("MiniMax-H3 kohya tensor {key:?} has no valid safetensors shape")
        })?;
        if groups
            .entry(target)
            .or_default()
            .insert(role, shape)
            .is_some()
        {
            return Err(format!("duplicate MiniMax-H3 kohya tensor role in {key:?}"));
        }
    }
    if !unresolved.is_empty() {
        unresolved.sort_unstable();
        return Err(format!(
            "unsupported MiniMax-H3 adapter namespace: {} lora_unet key(s) name no MiniMax-H3 module or role: {unresolved:?}",
            unresolved.len()
        ));
    }
    if groups.is_empty() {
        return Err("MiniMax-H3 adapter has no LoRA targets".to_owned());
    }
    let mut ranks = BTreeSet::new();
    for (target, roles) in &groups {
        let down = roles.get(&KohyaRole::Down).ok_or_else(|| {
            format!("partial MiniMax-H3 kohya target {target}: missing lora_down.weight")
        })?;
        let up = roles.get(&KohyaRole::Up).ok_or_else(|| {
            format!("partial MiniMax-H3 kohya target {target}: missing lora_up.weight")
        })?;
        if down.len() != 2 || down[0] == 0 || down[1] == 0 {
            return Err(format!(
                "malformed MiniMax-H3 kohya tensor {target}.lora_down.weight: expected [rank, in], got {down:?}"
            ));
        }
        let rank = down[0];
        if up.len() != 2 || up[0] == 0 || up[1] != rank {
            return Err(format!(
                "malformed MiniMax-H3 kohya tensor {target}.lora_up.weight: expected [out, {rank}], got {up:?}"
            ));
        }
        if let Some(alpha) = roles.get(&KohyaRole::Alpha) {
            if !(alpha.is_empty() || alpha.as_slice() == [1]) {
                return Err(format!(
                    "malformed MiniMax-H3 kohya tensor {target}.alpha: expected scalar [] or [1], got {alpha:?}"
                ));
            }
        }
        if h3_expected {
            if let Some((block, leaf)) = minimax_h3_raw_trunk_target(target) {
                if block >= 50 {
                    return Err(format!(
                        "MiniMax-H3 kohya target {target} names block {block}; the H3 DiT has blocks 0..49"
                    ));
                }
                let (in_dim, out_dim) = leaf.geometry();
                if down[1] != in_dim || up[0] != out_dim {
                    return Err(format!(
                        "malformed MiniMax-H3 kohya target {target}: expected lora_down [rank, {in_dim}] and lora_up [{out_dim}, rank], got {down:?} and {up:?}"
                    ));
                }
            }
        }
        ranks.insert(rank);
    }
    Ok(MiniMaxH3TrainerHeaderReceipt {
        source_targets: groups.len(),
        ranks: ranks.into_iter().collect(),
        trunk_only: !groups
            .keys()
            .any(|target| target.starts_with("token_refiner.")),
        trainer_stamped: false,
    })
}

/// The `(block, leaf)` of a dotted `blocks.{i}.{attn.qkv_proj|attn.out_proj|mlp.fc1|mlp.fc2}`
/// target — the four raw trunk leaves whose H3 geometry is fixed.
fn minimax_h3_raw_trunk_target(target: &str) -> Option<(usize, MiniMaxH3TrainerLeaf)> {
    let (block, leaf) = target.strip_prefix("blocks.")?.split_once('.')?;
    let block = block.parse::<usize>().ok()?;
    let leaf = match leaf {
        "attn.qkv_proj" => MiniMaxH3TrainerLeaf::AttnQkvProj,
        "attn.out_proj" => MiniMaxH3TrainerLeaf::AttnOutProj,
        "mlp.fc1" => MiniMaxH3TrainerLeaf::MlpFc1,
        "mlp.fc2" => MiniMaxH3TrainerLeaf::MlpFc2,
        _ => return None,
    };
    Some((block, leaf))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MiniMaxH3TrainerLeaf {
    AttnQkvProj,
    AttnOutProj,
    MlpFc1,
    MlpFc2,
}

impl MiniMaxH3TrainerLeaf {
    const ALL: [Self; 4] = [
        Self::AttnQkvProj,
        Self::AttnOutProj,
        Self::MlpFc1,
        Self::MlpFc2,
    ];

    const fn flattened(self) -> &'static str {
        match self {
            Self::AttnQkvProj => "attn_qkv_proj",
            Self::AttnOutProj => "attn_out_proj",
            Self::MlpFc1 => "mlp_fc1",
            Self::MlpFc2 => "mlp_fc2",
        }
    }

    const fn geometry(self) -> (usize, usize) {
        match self {
            Self::AttnQkvProj => (5_376, 21_504),
            Self::AttnOutProj => (7_168, 5_376),
            Self::MlpFc1 => (5_376, 28_672),
            Self::MlpFc2 => (14_336, 5_376),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MiniMaxH3TrainerRole {
    Down,
    Up,
    Alpha,
}

fn parse_minimax_h3_trainer_key(
    key: &str,
) -> Option<(usize, MiniMaxH3TrainerLeaf, MiniMaxH3TrainerRole)> {
    let rest = key.strip_prefix("lora_unet_blocks_")?;
    let digits_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits_len == 0 || rest.as_bytes().get(digits_len) != Some(&b'_') {
        return None;
    }
    let block = rest[..digits_len].parse::<usize>().ok()?;
    if block >= 50 {
        return None;
    }
    let target_and_role = &rest[digits_len + 1..];
    let (role, target) = [
        (MiniMaxH3TrainerRole::Down, ".lora_down.weight"),
        (MiniMaxH3TrainerRole::Up, ".lora_up.weight"),
        (MiniMaxH3TrainerRole::Alpha, ".alpha"),
    ]
    .into_iter()
    .find_map(|(role, suffix)| {
        target_and_role
            .strip_suffix(suffix)
            .map(|target| (role, target))
    })?;
    let leaf = MiniMaxH3TrainerLeaf::ALL
        .into_iter()
        .find(|leaf| target == leaf.flattened())?;
    Some((block, leaf, role))
}

fn safetensors_header_shape(value: &Value) -> Option<Vec<usize>> {
    value
        .get("shape")?
        .as_array()?
        .iter()
        .map(|dimension| usize::try_from(dimension.as_u64()?).ok())
        .collect()
}

/// Validate the exact 50-block × four-leaf MiniMax-H3 trainer namespace without reading tensor
/// data, routing it the way inference's installs do (SW-7096). `h3_expected` tightens preflight
/// for a selected H3 model: an unknown `lora_unet_*` key is rejected actionably instead of
/// reaching the engine as an unsupported key.
///
/// Existing Diffusers/PEFT and ComfyUI key spaces return `Ok(None)` and keep their established
/// handling. A flattened file stamped with [`MINIMAX_H3_TRAINER_NETWORK_MODULE`] is the exact
/// trainer export and is deliberately strict: every target needs down/up/alpha, factor geometry
/// must compose, unknown or partial keys fail, and trunk-only adapters must say
/// `ss_h3_lora_token_refiner=False` explicitly. Any other flattened H3 file (no stamp, or a generic
/// kohya module such as `networks.lora`) is a generic kohya adapter: community trainers train any
/// non-empty subset of targets, and the engine applies the same fused QKV split and SwiGLU half
/// swap on that route, so it is checked per present target instead (see
/// `validate_minimax_h3_kohya_header`). An inexact H3 stamp and any LoKr mixing are refused.
/// The function name is kept for its callers; it validates every flattened H3 layout.
pub fn validate_minimax_h3_trainer_header(
    header: &Value,
    h3_expected: bool,
) -> Result<Option<MiniMaxH3TrainerHeaderReceipt>, String> {
    let object = header
        .as_object()
        .ok_or_else(|| "safetensors header is not a JSON object".to_owned())?;
    let metadata = object.get("__metadata__").and_then(Value::as_object);
    let network_module = metadata
        .and_then(|metadata| metadata.get("ss_network_module"))
        .and_then(Value::as_str)
        .map(str::trim);
    let tensor_keys = object
        .keys()
        .filter(|key| key.as_str() != "__metadata__")
        .collect::<Vec<_>>();
    let has_trainer_prefix = tensor_keys.iter().any(|key| {
        key.starts_with("lora_unet_blocks_")
            && [
                "_attn_qkv_proj.",
                "_attn_out_proj.",
                "_mlp_fc1.",
                "_mlp_fc2.",
            ]
            .iter()
            .any(|leaf| key.contains(leaf))
    });
    let flattened = tensor_keys.iter().any(|key| key.starts_with("lora_unet_"));
    // Converted ComfyUI/PEFT exports retain the trainer's metadata. Only apply the
    // trainer census to flattened tensors; the stamp still identifies their family.
    let declares_trainer = network_module == Some(MINIMAX_H3_TRAINER_NETWORK_MODULE) && flattened;
    if !flattened || (!declares_trainer && !has_trainer_prefix && !h3_expected) {
        return Ok(None);
    }
    // Inference refuses the H3 flattened namespace mixed with LoKr before any routing.
    let lokr = metadata
        .and_then(|metadata| metadata.get("networkType"))
        .and_then(Value::as_str)
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("lokr"))
        || tensor_keys.iter().any(|key| key.contains(".lokr_w"));
    if lokr {
        return Err(
            "the flattened MiniMax-H3 lora_unet namespace cannot be mixed with LoKr metadata or factors"
                .to_owned(),
        );
    }
    if !declares_trainer {
        if let Some(other) = network_module.filter(|module| is_lookalike_minimax_h3_module(module))
        {
            return Err(format!(
                "unsupported MiniMax-H3 trainer namespace {other:?}; expected __metadata__[\"ss_network_module\"] = {MINIMAX_H3_TRAINER_NETWORK_MODULE:?} or a generic kohya module"
            ));
        }
        return validate_minimax_h3_kohya_header(object, &tensor_keys, h3_expected).map(Some);
    }
    let token_refiner = metadata
        .and_then(|metadata| metadata.get(MINIMAX_H3_TOKEN_REFINER_METADATA_KEY))
        .and_then(Value::as_str);
    if !token_refiner.is_some_and(|value| value.trim().eq_ignore_ascii_case("false")) {
        return Err(format!(
            "the 50-block MiniMax-H3 trainer adapter omits token-refiner targets, so __metadata__[\"{MINIMAX_H3_TOKEN_REFINER_METADATA_KEY}\"] must be False"
        ));
    }

    let mut groups: BTreeMap<
        (usize, MiniMaxH3TrainerLeaf),
        BTreeMap<MiniMaxH3TrainerRole, Vec<usize>>,
    > = BTreeMap::new();
    for key in tensor_keys {
        let (block, leaf, role) = parse_minimax_h3_trainer_key(key).ok_or_else(|| {
            format!(
                "unsupported or malformed MiniMax-H3 trainer tensor {key:?}; expected lora_unet_blocks_{{0..49}}_{{attn_qkv_proj,attn_out_proj,mlp_fc1,mlp_fc2}}.{{lora_down.weight,lora_up.weight,alpha}}"
            )
        })?;
        let shape = safetensors_header_shape(&object[key]).ok_or_else(|| {
            format!("MiniMax-H3 trainer tensor {key:?} has no valid safetensors shape")
        })?;
        if groups
            .entry((block, leaf))
            .or_default()
            .insert(role, shape)
            .is_some()
        {
            return Err(format!(
                "duplicate MiniMax-H3 trainer tensor role in {key:?}"
            ));
        }
    }

    let mut ranks = BTreeSet::new();
    for block in 0..50 {
        for leaf in MiniMaxH3TrainerLeaf::ALL {
            let target = format!("lora_unet_blocks_{block}_{}", leaf.flattened());
            let roles = groups.get(&(block, leaf)).ok_or_else(|| {
                format!("partial MiniMax-H3 trainer adapter: missing target {target}")
            })?;
            let down = roles.get(&MiniMaxH3TrainerRole::Down).ok_or_else(|| {
                format!("partial MiniMax-H3 trainer adapter: {target} is missing lora_down.weight")
            })?;
            let up = roles.get(&MiniMaxH3TrainerRole::Up).ok_or_else(|| {
                format!("partial MiniMax-H3 trainer adapter: {target} is missing lora_up.weight")
            })?;
            let alpha = roles.get(&MiniMaxH3TrainerRole::Alpha).ok_or_else(|| {
                format!("partial MiniMax-H3 trainer adapter: {target} is missing alpha")
            })?;
            let (in_dim, out_dim) = leaf.geometry();
            if down.len() != 2 || down[0] == 0 || down[1] != in_dim {
                return Err(format!(
                    "malformed MiniMax-H3 trainer tensor {target}.lora_down.weight: expected [rank, {in_dim}], got {down:?}"
                ));
            }
            let rank = down[0];
            if up.as_slice() != [out_dim, rank] {
                return Err(format!(
                    "malformed MiniMax-H3 trainer tensor {target}.lora_up.weight: expected [{out_dim}, {rank}], got {up:?}"
                ));
            }
            if !(alpha.is_empty() || alpha.as_slice() == [1]) {
                return Err(format!(
                    "malformed MiniMax-H3 trainer tensor {target}.alpha: expected scalar [] or [1], got {alpha:?}"
                ));
            }
            ranks.insert(rank);
        }
    }
    if groups.len() != 200 {
        return Err(format!(
            "MiniMax-H3 trainer adapter must contain exactly 200 source targets (50 blocks × four leaves), found {}",
            groups.len()
        ));
    }
    Ok(Some(MiniMaxH3TrainerHeaderReceipt {
        source_targets: groups.len(),
        ranks: ranks.into_iter().collect(),
        trunk_only: true,
        trainer_stamped: true,
    }))
}

/// Identifies a family from a single architecture-unique tensor-name segment,
/// bypassing the `MIN_KEY_MATCHES` marker-count floor the bucket scorer enforces.
///
/// The floor exists so an ambiguous handful of generic keys can never win, but it
/// also blocks sparse adapters that touch only a module or two — e.g. a Krea 2
/// `text_fusion.projector` scale LoRA, which ships just two tensors and so can
/// never reach four marker hits. When a key segment is unambiguous across the
/// entire signature table, a single occurrence is sufficient evidence, so those
/// cases are handled here first.
///
/// Kept deliberately narrow: only segments that appear in *no other* family we
/// detect belong here, because a confident-but-wrong family is grounds to reject
/// an import (see the module docs), which is worse than an inconclusive `None`.
fn detect_unique_key_family(keys: &[String]) -> Option<String> {
    // Anima (epic 10512). The Cosmos-Predict2 DiT bundles an `AnimaTextConditioner` under an
    // `llm_adapter` sub-module — a name no other detected family uses. The **turbo** distillation LoRA
    // (`anima-turbo-lora-v0.2`) trains 60 `diffusion_model.llm_adapter.blocks.<n>.…` targets alongside
    // the DiT; a single such key unambiguously identifies Anima, ahead of (and exempt from) the
    // `MIN_KEY_MATCHES` floor — so even a sparse LoKr that touches only the conditioner is detected
    // (the Ideogram-LoKr precedent, where a below-floor adapter went undetected). The DiT-only style
    // LoRA carries no `llm_adapter` key and is instead caught by the `Bucket::Anima` signature below on
    // its Cosmos adaLN-modulation markers — so both official LoRA shapes classify as `anima`, and a
    // signature that *required* `llm_adapter` (which the style LoRA lacks) is correctly avoided.
    //
    // Both the diffusers-dotted (`…llm_adapter.blocks…`) and kohya-flattened (`…_llm_adapter_blocks…`)
    // spellings are matched. `llm_adapter` appears in no other family's LoRA keys.
    if keys
        .iter()
        .any(|key| key.contains("llm_adapter.") || key.contains("_llm_adapter_"))
    {
        return Some(crate::model_family::ANIMA.to_owned());
    }
    // Krea 2 (epic 7565). Its DiT carries a `text_fusion` Qwen3-VL-layer aggregator
    // and a gated single-stream attention whose projection is the leaf Linear
    // `attn.to_gate` — names that appear in no other family's LoRA keys (dual-stream
    // MMDiT/Flux/SD3/Wan have none). Match both the diffusers dotted form
    // (`...text_fusion.projector...`, `...attn.to_gate.lora_A...`) and the
    // kohya/flattened underscore form. ai-toolkit instead keys adapters to Krea's raw
    // checkpoint namespace, where `text_fusion` is spelled `txtfusion`; that exact
    // dotted path segment is equally Krea-exclusive and is already the authoritative
    // discriminator in the base-weight detector. Do not infer Krea from the accompanying
    // generic `blocks.*.attn.w{q,k,v,o}` layout alone.
    //
    // The family label is `krea_2` (underscore) to match the catalog's
    // `loraCompatibility.families` and the `krea_2_raw_lora` trainer output exactly,
    // since import-time reconciliation compares the family string verbatim.
    //
    // The `to_gate` markers require the trailing module-boundary separator (a `.` for
    // the diffusers leaf, so the LoRA sub-weight `lora_A`/`lora_down` follows). Without
    // it, the substring would also match LTX-2's cross-modal gating tensors
    // (`...audio_to_video_attn.to_gate_logits...`, `...attn1.to_gate_logits...`), which
    // contain `attn.to_gate` as a non-boundary substring and would otherwise be
    // mis-detected as krea_2 and rejected from every LTX model.
    if keys.iter().any(|key| {
        key.contains("text_fusion")
            || key.contains(".txtfusion.")
            || key.starts_with("txtfusion.")
            || key.contains("attn.to_gate.")
            || key.contains("_attn_to_gate.")
    }) {
        return Some(crate::model_family::KREA_2.to_owned());
    }
    if keys.iter().any(|key| is_qwen_image_2_1_key(key)) {
        return Some(crate::model_family::QWEN_IMAGE_2_1.to_owned());
    }
    None
}

/// The MiniMax-H3 lineage's family from tensor keys alone (SW-7101, E26), or `None` when the keys
/// are not of that lineage. The inner value is the verdict: a family, or `None` when the lineage is
/// certain but the member is not.
///
/// MiniMax-H3 (epic 17137, sc-18725) prepends a two-layer token refiner keyed
/// `token_refiner.refiner_blocks.<n>.` — a doubled `refiner` no family outside the lineage uses
/// (Hunyuan's analogue is `individual_token_refiner.blocks`). The rest of an H3 LoRA is
/// architecturally anonymous: bare `transformer_blocks.<n>.attn.to_{q,k,v}` / `attn.to_out.0` /
/// `ff.net.0.proj` / `ff.net.2`, which every bucket scores below `MIN_KEY_MATCHES`. All four
/// published `lightx2v/Minimax-h3-Turbo` diffusers files carry 24 refiner tensors of 624. Both the
/// diffusers dotted and the kohya flattened spellings are matched, per the Anima/Krea precedent;
/// the `_comfyui_` twins (`token_refiner.blocks.`) have no equally unique segment and stay
/// inconclusive. Exact trainer exports are identified from `ss_network_module` instead.
///
/// MiniMax-H3-Image (SW-7100) is that SAME DiT without the audio stream: the same 50 blocks, the
/// same refiner, the same leaf names. So the refiner marker proves the lineage, not the member:
///
/// * a key on a module only the IMAGE DiT has or adapts — a per-step `pdd_proj_out.<i>` head (the
///   image DiT's only new modules), or, beside the refiner and with no audio module, a block's
///   `adaln_proj.linear`, the `time_embedder` or `norm_out.linear`, which the image adapter surface
///   addresses (`AdaLnSurface::ImageAllLinears`) and H3's own installer refuses — is
///   `minimax-h3-image`;
/// * a key on H3's joint audio stream (`audio_*`), which the image DiT does not have, is
///   `minimax-h3`;
/// * a refiner-and-block file with no such key is AMBIGUOUS between the two, and the verdict is
///   `None`: filing it as either would let H3's LoRAs load on H3-Image, or refuse an H3-Image LoRA
///   on its own model. Its family comes from its metadata, or from the user (the inconclusive
///   import path, and the assign-family route for an unresolved LoRA).
fn detect_minimax_h3_lineage_family(keys: &[String]) -> Option<Option<String>> {
    let any = |needles: &[&str]| {
        keys.iter()
            .any(|key| needles.iter().any(|needle| key.contains(needle)))
    };
    if any(&["pdd_proj_out.", "pdd_proj_out_"]) {
        return Some(Some(crate::model_family::MINIMAX_H3_IMAGE.to_owned()));
    }
    if !any(&[
        "token_refiner.refiner_blocks.",
        "_token_refiner_refiner_blocks_",
    ]) {
        return None;
    }
    // The joint audio stream (`audio_proj_in` and the other `audio_*` modules) exists only in H3's
    // DiT — the image DiT has no audio tensor at all — so a file naming one is H3. That is what a
    // full H3 checkpoint carries ([`detect_model_family`] reads checkpoints through this detector).
    if any(&["audio_"]) {
        return Some(Some(crate::model_family::MINIMAX_H3.to_owned()));
    }
    if any(&[
        "adaln_proj.linear",
        "adaln_proj_linear",
        "time_embedder.",
        "time_embedder_",
        "norm_out.linear",
        "norm_out_linear",
    ]) {
        return Some(Some(crate::model_family::MINIMAX_H3_IMAGE.to_owned()));
    }
    Some(None)
}

/// Lets tensor keys overrule a Qwen-Image metadata label that names the WRONG Qwen-Image
/// (sc-24158, E10). Every other family's metadata passes through unchanged.
///
/// Metadata normally wins outright, but the Qwen labels are not version-precise: ai-toolkit's
/// `QwenImageModel.get_base_model_version()` returns the generic `"qwen_image"` for every Qwen
/// subclass, so a 2.1 adapter trained there is stamped exactly like a 2512 one. Where the keys
/// carry architecture-exclusive evidence, it decides:
///
/// * metadata `qwen-image` + any 2.1-only key ([`is_qwen_image_2_1_key`]) → `qwen-image-2-1`. Those
///   modules do not exist on the 2512 DiT, so the label cannot be right.
/// * metadata `qwen-image-2-1` + 2512-only evidence ([`keys_evidence_qwen_image_2512`]) →
///   `qwen-image`. A 2.1 model has exactly 32 blocks, so either a 2512-only module or block 32..59
///   makes the 2.1 label impossible. Keeping this a detected family is load-bearing: the API must
///   reject the contradictory file instead of treating it as unresolved and allowing a manual 2.1
///   assignment to bypass inspection.
///
/// * the bare generic `qwen_image` stamp (no version in it) + no 2512-only evidence (no 2512-only
///   module, no block index `>= 32`) → `None`. The stamp cannot tell the two apart and neither can
///   the keys, so the user declares the family. A version-explicit stamp (`Qwen-Image-2512`,
///   `Qwen/Qwen-Image`, a diffusers pipeline class, a SceneWorks `family` stamp) is not generic.
///
/// Otherwise (no contradicting key, a version-explicit stamp), the label stands.
fn reconcile_qwen_metadata_with_keys(stamp: MetadataFamily, keys: &[String]) -> Option<String> {
    let MetadataFamily {
        family,
        generic_qwen_label,
    } = stamp;
    match family.as_str() {
        "qwen-image" if keys.iter().any(|key| is_qwen_image_2_1_key(key)) => {
            Some(crate::model_family::QWEN_IMAGE_2_1.to_owned())
        }
        // sc-24163 (E10): the bare ai-toolkit `qwen_image` stamp names no version, and 2.1 and 2512
        // share every attention key, so an attention-only adapter carrying it is as likely 2.1 as
        // 2512. Only keys that exist on the 2512 DiT alone — a 2512-only module, or a block index
        // past 2.1's 32-block depth — let the generic label resolve to `qwen-image`; otherwise it is
        // unresolved and the user declares the family, instead of a confident 2512 label that
        // hard-rejects a genuine 2.1 adapter from its own model.
        "qwen-image" if generic_qwen_label && !keys_evidence_qwen_image_2512(keys) => None,
        "qwen-image-2-1" if keys_evidence_qwen_image_2512(keys) => {
            Some(crate::model_family::QWEN_IMAGE.to_owned())
        }
        _ => Some(family),
    }
}

/// Whether the tensor keys carry evidence that exists only on the 2512 Qwen-Image DiT: a
/// 2512-only module ([`is_qwen_image_2512_key`]) or a `transformer_blocks.<n>` index at or past
/// [`QWEN_IMAGE_2_1_BLOCK_COUNT`] (2.1 has 32 blocks, 2512 has 60).
fn keys_evidence_qwen_image_2512(keys: &[String]) -> bool {
    keys.iter().any(|key| is_qwen_image_2512_key(key))
        || transformer_block_indices(keys)
            .iter()
            .next_back()
            .is_some_and(|max| *max >= QWEN_IMAGE_2_1_BLOCK_COUNT)
}

/// Whether one tensor key carries a module that exists on the **2512** Qwen-Image DiT (and its
/// Edit siblings) but never on Qwen-Image 2.1: the dual-stream joint-attention projections
/// (`attn.add_{q,k,v}_proj`, `attn.to_add_out`), the `img_mlp.net.*` / `txt_mlp.*` MLPs and the
/// per-block `img_mod` / `txt_mod` modulation. Checked against both published transformer key sets.
/// Only consulted to contradict a `qwen-image-2-1` metadata label (see
/// [`reconcile_qwen_metadata_with_keys`]); it is NOT a positive detector, because Mage-Flow and
/// SD3 share several of these names.
fn is_qwen_image_2512_key(key: &str) -> bool {
    const DOTTED: [&str; 8] = [
        ".attn.add_q_proj.",
        ".attn.add_k_proj.",
        ".attn.add_v_proj.",
        ".attn.to_add_out.",
        ".img_mlp.net.",
        ".txt_mlp.",
        ".img_mod.",
        ".txt_mod.",
    ];
    const FLATTENED: [&str; 8] = [
        "_attn_add_q_proj",
        "_attn_add_k_proj",
        "_attn_add_v_proj",
        "_attn_to_add_out",
        "_img_mlp_net_",
        "_txt_mlp_",
        "_img_mod_",
        "_txt_mod_",
    ];
    DOTTED.iter().any(|needle| key.contains(needle))
        || FLATTENED.iter().any(|needle| key.contains(needle))
}

/// Module-path prefixes that LoRA exporters put in front of a DiT's own module names: the
/// diffusers/PEFT `transformer.` (optionally under PEFT's `base_model.model.`), the ComfyUI /
/// ai-toolkit `diffusion_model.` (optionally under `model.`), and the kohya / LyCORIS flattened
/// `lora_unet_` / `lora_transformer_` / `lycoris_` heads. Longest first, so the nested spellings
/// strip completely. Used to anchor a *top-level* module name (see [`is_qwen_image_2_1_key`]).
const LORA_MODULE_PREFIXES: &[&str] = &[
    "base_model.model.diffusion_model.",
    "base_model.model.transformer.",
    "model.diffusion_model.",
    "base_model.model.",
    "diffusion_model.",
    "transformer.",
    "lora_transformer_",
    "lora_unet_",
    "lycoris_",
];

/// Whether one tensor key carries a module that exists only in the **Qwen-Image 2.1** DiT
/// (sc-24158, epic 24107).
///
/// 2.1 (`QwenImage21Transformer2DModel`, 32 single-stream blocks over a Qwen3 tower) and the 2512
/// Qwen-Image (`QwenImageTransformer2DModel`, 60 dual-stream blocks) share `transformer_blocks.<n>.
/// attn.to_{q,k,v,out.0}`, `img_in`, `proj_out`, `norm_out.linear` and the timestep embedder, so
/// none of those say which one an adapter was trained on. What 2.1 has and 2512 never does
/// (checked against both published `transformer/diffusion_pytorch_model.safetensors.index.json`
/// key sets):
///
/// * the gated per-block MLP — `img_mlp.gate_layer` / `img_mlp.proj` / `img_mlp.out`, where 2512
///   spells its MLP `img_mlp.net.0.proj` / `img_mlp.net.2` (and adds a `txt_mlp` 2.1 lacks);
/// * the two-layer text input projection `txt_in.in_layer` / `txt_in.out_layer` (2512's `txt_in`
///   is a single Linear);
/// * the shared top-level `modulation.1` Linear (2512 modulates per block via `img_mod.1` /
///   `txt_mod.1`).
///
/// No other family we detect uses these names either: Hunyuan's MLP is `img_mlp.fc{1,2}` and its
/// `txt_in` is an `individual_token_refiner`; FLUX's `in_layer`s live under `time_in` / `vector_in`
/// / `guidance_in`. `modulation.1` is a **substring** of the `adaLN_modulation.1` Linear that
/// Z-Image, FLUX.2 and Bernini carry, so the global names are anchored to the start of the module
/// path (after [`LORA_MODULE_PREFIXES`]) rather than matched with `contains`; the block-level MLP
/// names are bounded by `.` on both sides (dotted) or by the flattened `_…` + `.`/`_` (kohya).
///
/// One key is enough — the 2.1 analogue of the Krea/Anima unique-key arms. Without it a
/// metadata-less 2.1 LoRA that trains the MLP lands in the dual-stream MmDit bucket (its `.img_mlp.`
/// satisfies the bucket's dual-stream group) where [`disambiguate_mm_dit`] sees a 32-block span and
/// returns `None`. An **attention-only** 2.1 LoRA carries none of these names and is genuinely
/// indistinguishable by keys from a sparse 2512 adapter, so it is deliberately left unresolved
/// (the user picks) — never auto-labelled `qwen-image`.
fn is_qwen_image_2_1_key(key: &str) -> bool {
    const BLOCK_DOTTED: [&str; 3] = [".img_mlp.gate_layer.", ".img_mlp.proj.", ".img_mlp.out."];
    const BLOCK_FLATTENED: [&str; 3] = ["_img_mlp_gate_layer", "_img_mlp_proj", "_img_mlp_out"];
    const GLOBAL_DOTTED: [&str; 3] = ["txt_in.in_layer.", "txt_in.out_layer.", "modulation.1."];
    const GLOBAL_FLATTENED: [&str; 3] = ["txt_in_in_layer", "txt_in_out_layer", "modulation_1"];

    if BLOCK_DOTTED.iter().any(|needle| key.contains(needle)) {
        return true;
    }
    let flattened_boundary = |rest: &str| rest.starts_with('.') || rest.starts_with('_');
    if BLOCK_FLATTENED.iter().any(|needle| {
        key.match_indices(needle)
            .any(|(position, matched)| flattened_boundary(&key[position + matched.len()..]))
    }) {
        return true;
    }
    let module = LORA_MODULE_PREFIXES
        .iter()
        .find_map(|prefix| key.strip_prefix(prefix))
        .unwrap_or(key);
    GLOBAL_DOTTED
        .iter()
        .any(|needle| module.starts_with(needle))
        || GLOBAL_FLATTENED.iter().any(|needle| {
            module
                .strip_prefix(needle)
                .is_some_and(|rest| rest.starts_with('.'))
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bucket {
    WanVideo,
    Flux,
    Flux2,
    LtxVideo,
    /// Stable Diffusion 3 / 3.5 (Large, Large Turbo, Medium). A dual-stream
    /// MMDiT like Qwen-Image / Z-Image, but distinguished by its
    /// `ff`/`ff_context` feedforward + `*_context` norms + `context_embedder`
    /// naming (it never uses the `img_mlp`/`txt_mlp` dual-MLP names) and its
    /// optional dual-attention `attn2` blocks (sd3.5 only). Bucketed separately
    /// so SD3.5 community LoRAs are positively recognized rather than falling
    /// into the Qwen/Z-Image block-count disambiguation (sc-7874).
    Sd3,
    /// Ideogram 4 (epic 4725): a single-stream 34-layer flow-matching DiT whose blocks
    /// are `diffusion_model.layers.<n>.{attention.{qkv,o}, feed_forward.w{1,2,3},
    /// adaln_modulation}`. Metadata (`ss_base_model_version: ideogram4`) is the primary
    /// signal; this bucket catches metadata-less ComfyUI-style exports.
    ///
    /// The `diffusion_model.layers.<n>.` prefix and the `feed_forward.w{1,2,3}` /
    /// fused-`attention.qkv` modules are **not** unique: Z-Image's 30-layer S3-DiT (and
    /// Lumina-2's NextDiT, which ComfyUI loads Z-Image as) use them too. The signature
    /// disqualifies Z-Image's own module names, and [`confirm_ideogram`] demands
    /// Ideogram-only evidence before the bucket is reported.
    Ideogram,
    /// Anima (epic 10512): the Cosmos-Predict2 DiT anime T2I model. Its LoRAs prefix every DiT block
    /// with `diffusion_model.blocks.<n>.` (shared with native/ComfyUI Wan) but carry the
    /// Cosmos-specific `adaln_modulation_{self_attn,cross_attn,mlp}.{1,2}` down/up modulation pairs
    /// (present in BOTH official shapes — the DiT-only style LoRA and the DiT+conditioner turbo LoRA)
    /// that no other family uses. The turbo shape additionally trains `llm_adapter.*` conditioner
    /// targets (caught earlier by `detect_unique_key_family`); this bucket keys on the adaLN markers so
    /// the DiT-only shape — which has NO `llm_adapter` key — still classifies as `anima`.
    Anima,
    MmDit,
    Sdxl,
    Sd15,
}

struct BucketSignature {
    bucket: Bucket,
    /// Every group in this list must be satisfied: at least one tensor key
    /// must contain at least one substring from the inner slice. A signature
    /// with any unmet group does not apply (score = 0). Use this to encode
    /// AND-of-OR conjunctions like "must have both `lora_te1_` and
    /// `lora_te2_` keys" for SDXL.
    require_all_of: &'static [&'static [&'static str]],
    /// If any substring here is present in any tensor key, the signature is
    /// disqualified regardless of marker score.
    disqualifiers: &'static [&'static str],
    /// Substrings that count toward the score when present in a tensor key.
    markers: &'static [&'static str],
}

/// Every block-index prefix a `blocks.<n>.` family spells its transformer blocks with:
/// diffusers (`transformer.blocks.`), native/ComfyUI (`diffusion_model.blocks.`), and the
/// kohya/musubi flattened forms (`diffusion_model_blocks_`, `lora_unet_blocks_`).
///
/// Wan **and** Anima (Cosmos-Predict2) both use this prefix set, so the prefix alone proves
/// nothing — [`COSMOS_LEAF_MODULE_MARKERS`] and [`COSMOS_ADALN_MARKERS`] are what separate
/// them. Shared by the Anima signatures so an Anima LoRA is recognized in whichever export
/// spelling its trainer produced, matching the prefixes the Wan signatures already accept.
const BLOCK_PREFIX_MARKERS: &[&str] = &[
    "diffusion_model.blocks.",
    "diffusion_model_blocks_",
    "transformer.blocks.",
    "lora_unet_blocks_",
];

/// Anima's Cosmos-Predict2 adaLN-modulation module names (`adaln_modulation_{self_attn,
/// cross_attn,mlp}.{1,2}` down/up pairs), in the spelling shared by the dotted and
/// flattened exports. No other family we detect modulates this way — Wan has none, and
/// Ideogram's is a bare `.adaln_modulation` with no `_self_attn`/`_cross_attn`/`_mlp`
/// suffix — so one of these keys positively identifies Anima.
const COSMOS_ADALN_MARKERS: &[&str] = &[
    "adaln_modulation_self_attn",
    "adaln_modulation_cross_attn",
    "adaln_modulation_mlp",
];

/// Anima's Cosmos-Predict2 *leaf module* names inside a transformer block, in both the
/// diffusers-dotted and the kohya-flattened spelling.
///
/// This is the discriminator that does not depend on which targets a trainer chose. Cosmos
/// names its attention projections `{self_attn,cross_attn}.{q,k,v}_proj` + `output_proj`
/// and its feedforward `mlp.layer1` / `mlp.layer2`; Wan — the only other family sharing
/// [`BLOCK_PREFIX_MARKERS`] — names the very same modules `{self_attn,cross_attn}.{q,k,v,o}`
/// and `ffn.0` / `ffn.2`. A Wan block key therefore can never contain one of these
/// substrings, which is what makes them safe both as an Anima requirement and as a Wan
/// disqualifier.
///
/// The `_attn.`/`_attn_` lead-in matches `self_attn` and `cross_attn` in one substring. CLIP
/// text-encoder keys (`..._self_attn_q_proj`) also contain these, so every signature using
/// this list pairs it with a block prefix requirement and disqualifies the `lora_te*`
/// text-encoder prefixes.
const COSMOS_LEAF_MODULE_MARKERS: &[&str] = &[
    "_attn.q_proj",
    "_attn.k_proj",
    "_attn.v_proj",
    "_attn.output_proj",
    "_attn_q_proj",
    "_attn_k_proj",
    "_attn_v_proj",
    "_attn_output_proj",
    ".mlp.layer",
    "_mlp_layer",
];

const SIGNATURES: &[BucketSignature] = &[
    BucketSignature {
        bucket: Bucket::Flux,
        // Flux is the only architecture that ships both double-stream and
        // single-stream transformer blocks together. The single-block prefix
        // alone is enough to identify it. Kohya-style Flux LoRAs flatten the
        // same names into `lora_unet_single_blocks_...` tensor keys.
        require_all_of: &[&["single_transformer_blocks.", "single_blocks_"]],
        disqualifiers: &[],
        markers: &[
            "single_transformer_blocks.",
            "single_blocks_",
            "double_blocks.",
            "double_blocks_",
            "transformer_blocks.",
        ],
    },
    BucketSignature {
        bucket: Bucket::Flux,
        // XLabs / x-flux Flux LoRAs adapt only the double-stream blocks through an
        // attention-processor layout (`double_blocks.<n>.processor.{qkv,proj}_lora{1,2}`)
        // and ship no single-stream keys, so the primary Flux signature (which
        // requires a single-block marker) misses them. `double_blocks.` is unique to
        // Flux among the architectures we detect; pairing it with the x-flux
        // processor/lora naming keeps this tight. Disqualified whenever single-block
        // keys are present so it never co-scores with the primary Flux signature
        // (two same-bucket scores could otherwise trip the runner-up margin and
        // return ambiguous).
        require_all_of: &[
            &["double_blocks."],
            &["qkv_lora", "proj_lora", "processor."],
        ],
        disqualifiers: &["single_transformer_blocks.", "single_blocks_"],
        markers: &["double_blocks.", "processor.", "qkv_lora", "proj_lora"],
    },
    BucketSignature {
        bucket: Bucket::Flux2,
        // FLUX.2 [klein] native/ComfyUI LoRAs share the FLUX.1 `diffusion_model.`
        // prefix and the same double_blocks/single_blocks split, but FLUX.2 shares
        // modulation ACROSS all blocks via top-level `double_stream_modulation_img`
        // / `double_stream_modulation_txt` / `single_stream_modulation` tensors,
        // whereas FLUX.1 keeps per-block `img_mod`/`txt_mod`/`modulation` inside
        // each block index. Those shared-modulation keys are unique to FLUX.2 and
        // never appear in a FLUX.1 LoRA, so requiring one cleanly separates the two
        // (the primary Flux signature can't fire here anyway — FLUX.2 uses
        // `single_blocks.` with a dot, not the `single_blocks_` underscore form).
        require_all_of: &[&["double_stream_modulation_", "single_stream_modulation."]],
        disqualifiers: &["single_transformer_blocks."],
        markers: &[
            "double_stream_modulation_",
            "single_stream_modulation.",
            "double_blocks.",
            "single_blocks.",
            ".img_attn.",
            ".txt_attn.",
        ],
    },
    BucketSignature {
        bucket: Bucket::WanVideo,
        // Diffusers-format Wan LoRAs expose their blocks under
        // `transformer.blocks.<n>.` (not `transformer.transformer_blocks.`) and
        // use either the native `self_attn`/`cross_attn`/`ffn` module names or
        // the diffusers `attn1`/`attn2` names. The `transformer.blocks.` prefix
        // marker alone scores every key; discriminating against the MMDiT-style
        // key prefix keeps Wan separate from Qwen/Z-Image.
        require_all_of: &[&["transformer.blocks."]],
        disqualifiers: &[
            "transformer.transformer_blocks.",
            "single_transformer_blocks.",
            // Anima (Cosmos-Predict2) reuses this prefix too, so disqualify on its Cosmos
            // module naming — no real Wan LoRA carries it (SceneWorks#1670). See the
            // native/ComfyUI Wan signature below for the full rationale.
            "adaln_modulation_self_attn",
            "adaln_modulation_cross_attn",
            "adaln_modulation_mlp",
            "_attn.q_proj",
            "_attn.k_proj",
            "_attn.v_proj",
            "_attn.output_proj",
            ".mlp.layer",
        ],
        markers: &[
            "transformer.blocks.",
            ".self_attn.",
            ".cross_attn.",
            ".ffn.",
        ],
    },
    BucketSignature {
        bucket: Bucket::WanVideo,
        // ComfyUI / native Wan checkpoints and LoRAs prefix every block key with
        // `diffusion_model.blocks.<n>.` and keep the native `self_attn`/
        // `cross_attn`/`ffn` module names. Requiring both the prefix and a Wan
        // module marker keeps this from colliding with ComfyUI Flux
        // (`diffusion_model.double_blocks.` / `diffusion_model.single_blocks.`)
        // or LTX (`diffusion_model.transformer_blocks.`), none of which contain
        // the bare `.blocks.` segment.
        require_all_of: &[
            &["diffusion_model.blocks."],
            &[".self_attn.", ".cross_attn.", ".ffn."],
        ],
        disqualifiers: &[
            "transformer.transformer_blocks.",
            "single_transformer_blocks.",
            "double_blocks.",
            // Anima (Cosmos-Predict2) shares the `diffusion_model.blocks.` prefix and the
            // `.self_attn.`/`.cross_attn.` module markers, but is a separate `Bucket::Anima`
            // (sc-10521). Disqualify on its Cosmos adaLN-modulation naming — which no real Wan LoRA
            // ever carries — so a native Anima LoRA never co-scores here and trips the runner-up
            // margin against the Anima signature.
            "adaln_modulation_self_attn",
            "adaln_modulation_cross_attn",
            "adaln_modulation_mlp",
            // The adaLN keys above only exist when the trainer *targeted* the modulation layers.
            // An Anima LoRA that trains just attention (and/or the MLP) — the common shape — has
            // none, and used to land here and be reported as a confident `wan-video`, hard-rejecting
            // the import (SceneWorks#1670). The Cosmos leaf module names are present in every shape,
            // and Wan spells the same modules `.q.`/`.k.`/`.v.`/`.o.` + `ffn.0`/`ffn.2`, so they can
            // never appear in a Wan LoRA — see `COSMOS_LEAF_MODULE_MARKERS`.
            "_attn.q_proj",
            "_attn.k_proj",
            "_attn.v_proj",
            "_attn.output_proj",
            ".mlp.layer",
        ],
        markers: &[
            "diffusion_model.blocks.",
            ".self_attn.",
            ".cross_attn.",
            ".ffn.",
        ],
    },
    BucketSignature {
        bucket: Bucket::WanVideo,
        // Kohya / musubi-tuner Wan LoRAs flatten the native module path into
        // underscore-delimited keys: `lora_unet_blocks_<n>_self_attn_q...`.
        // `lora_unet_blocks_` is Wan-specific — SD/SDXL UNet keys are
        // `lora_unet_down_blocks_` / `lora_unet_up_blocks_` / `lora_unet_mid_block_`,
        // never the bare `lora_unet_blocks_`. Disqualifying the SD/SDXL
        // text-encoder prefixes (which Wan lacks) prevents any collision with the
        // Sd15/Sdxl signatures, whose text-encoder keys also contain `_self_attn_`.
        require_all_of: &[
            &["lora_unet_blocks_"],
            &["_self_attn_", "_cross_attn_", "_ffn_"],
        ],
        disqualifiers: &[
            "lora_te_",
            "lora_te1_",
            "lora_te2_",
            // A kohya/musubi-flattened Anima (Cosmos-Predict2) LoRA lands on this same
            // `lora_unet_blocks_<n>_{self,cross}_attn_...` layout, so the Anima discriminators apply
            // here exactly as they do to the native/ComfyUI Wan signature above (SceneWorks#1670):
            // the Cosmos adaLN modulation, and — for the attention/MLP-only shape that trains no
            // modulation at all — the Cosmos leaf module names, which no Wan LoRA can carry.
            "adaln_modulation_self_attn",
            "adaln_modulation_cross_attn",
            "adaln_modulation_mlp",
            "_attn_q_proj",
            "_attn_k_proj",
            "_attn_v_proj",
            "_attn_output_proj",
            "_mlp_layer",
        ],
        markers: &["lora_unet_blocks_", "_self_attn_", "_cross_attn_", "_ffn_"],
    },
    BucketSignature {
        bucket: Bucket::LtxVideo,
        // LTX-Video uses MMDiT-style `transformer_blocks.` keys but its attention
        // submodules are named `attn1` and `attn2` (the latter is the
        // cross-attention path). It does not use the dual-stream `img_mlp` /
        // `txt_mlp` naming that Qwen-Image / Z-Image expose.
        //
        // Two prefix forms are accepted: the diffusers `transformer.transformer_blocks.`
        // and the LTX-2 native / ComfyUI `diffusion_model.transformer_blocks.` export
        // (e.g. `ltx-2.3-22b-distilled-lora-*`). The `diffusion_model.` prefix is
        // shared with FLUX.2, but FLUX.2 nests `diffusion_model.double_blocks.` /
        // `single_blocks.` (never `transformer_blocks`), and pairing the prefix with
        // the required `.attn1.` + `.attn2.` submodules keeps this unambiguous. LTX-2
        // 2.3 additionally trains cross-modal audio attention
        // (`audio_to_video_attn.to_gate_logits`, etc.); those are not `add_q_proj`
        // joint-attention keys, so the disqualifiers below still hold.
        require_all_of: &[
            &[
                "transformer.transformer_blocks.",
                "diffusion_model.transformer_blocks.",
            ],
            &[".attn1."],
            &[".attn2."],
        ],
        disqualifiers: &[
            "single_transformer_blocks.",
            ".img_mlp.",
            ".txt_mlp.",
            "add_q_proj",
            "add_k_proj",
        ],
        markers: &[
            "transformer.transformer_blocks.",
            "diffusion_model.transformer_blocks.",
            ".attn1.",
            ".attn2.",
        ],
    },
    BucketSignature {
        bucket: Bucket::Ideogram,
        // Ideogram 4 (epic 4725) native / ComfyUI export. Its single-stream 34-layer
        // DiT prefixes every block key with `diffusion_model.layers.<n>.` and names its
        // modules `attention.qkv` / `attention.o`, `feed_forward.w{1,2,3}`, and a plain
        // `adaln_modulation` Linear (candle-gen-ideogram `Ideogram4Block`).
        //
        // That prefix is NOT Ideogram's alone. Z-Image's 30-layer S3-DiT uses the same
        // `layers.<n>.` blocks and the same `feed_forward.w{1,2,3}`, and ai-toolkit /
        // ComfyUI Z-Image LoRAs carry the `diffusion_model.` prefix — e.g. the real
        // ostris/zimage_turbo_training_adapter is `diffusion_model.layers.{0..29}.
        // {adaLN_modulation.0, attention.to_{q,k,v}, attention.to_out.0,
        // feed_forward.w{1,2,3}}.lora_{A,B}.weight`. ComfyUI's native form (it loads
        // Z-Image as Lumina-2 NextDiT, `comfy.utils.z_image_to_diffusers`) even fuses
        // the projection into `attention.qkv`, leaving `attention.out` and
        // `adaLN_modulation.0` as the tells. A metadata-less Z-Image LoRA used to score
        // every key here and come back a confident `ideogram`.
        //
        // So the Z-Image / Lumina-2 module names disqualify, and the bucket is only
        // reported once `confirm_ideogram` finds Ideogram-only evidence; a file carrying
        // nothing but the shared `attention.qkv` / `feed_forward.w*` modules on layers
        // both DiTs have stays inconclusive. The block-word disqualifiers are
        // belt-and-braces.
        require_all_of: &[
            &["diffusion_model.layers."],
            &[".attention.qkv", ".adaln_modulation", ".feed_forward.w"],
        ],
        disqualifiers: &[
            "transformer_blocks.",
            "double_blocks.",
            "single_blocks",
            "diffusion_model.blocks.",
            // Z-Image (diffusers / ai-toolkit module names).
            ".attention.to_q",
            ".attention.to_k",
            ".attention.to_v",
            ".attention.to_out",
            ".adaLN_modulation.",
            "context_refiner.",
            "noise_refiner.",
            // Z-Image / Lumina-2 ComfyUI-native output projection (Ideogram's is `.o`).
            ".attention.out.",
        ],
        markers: &[
            "diffusion_model.layers.",
            ".attention.qkv",
            ".attention.o.",
            ".feed_forward.w1",
            ".feed_forward.w2",
            ".feed_forward.w3",
            ".adaln_modulation",
        ],
    },
    BucketSignature {
        bucket: Bucket::Anima,
        // Anima (epic 10512, sc-10521) native / ComfyUI export. Its Cosmos-Predict2 DiT prefixes every
        // block with `diffusion_model.blocks.<n>.` — a prefix it SHARES with native/ComfyUI Wan — but
        // its adaLN modulation is the Cosmos triple `adaln_modulation_{self_attn,cross_attn,mlp}.{1,2}`
        // (down/up pairs), a naming no other detected family uses (Wan has none; Ideogram uses a bare
        // `.adaln_modulation` with no `_self_attn`/`_cross_attn`/`_mlp` suffix). Requiring the prefix
        // AND one Cosmos adaLN marker positively identifies BOTH official shapes: the DiT-only style
        // LoRA (448 targets, no `llm_adapter`) lands here; the DiT+conditioner turbo LoRA is caught
        // earlier by `detect_unique_key_family` on its `llm_adapter` keys (and would land here too).
        //
        // `llm_adapter` is a SCORING marker (only the turbo shape carries it), never REQUIRED — a
        // signature that required it would misclassify the style LoRA (which has zero adapter tensors).
        // The kohya-flattened underscore forms are matched alongside the dotted forms. Wan/Flux/LTX/
        // Ideogram block-word forms are disqualified belt-and-braces; the colliding native-Wan
        // signature additionally disqualifies on the Cosmos adaLN markers so the two never co-score.
        //
        // The accepted prefixes are the full `BLOCK_PREFIX_MARKERS` set (not just the ComfyUI
        // `diffusion_model.` forms), so a kohya/musubi-flattened (`lora_unet_blocks_`) or
        // diffusers (`transformer.blocks.`) Anima export is recognized here rather than falling
        // through to the Wan signature that accepts those same prefixes (SceneWorks#1670).
        require_all_of: &[BLOCK_PREFIX_MARKERS, COSMOS_ADALN_MARKERS],
        disqualifiers: &[
            ".ffn.",
            "_ffn_",
            "transformer_blocks.",
            "double_blocks.",
            "single_blocks",
            "diffusion_model.layers.",
            "lora_te_",
            "lora_te1_",
            "lora_te2_",
        ],
        markers: &[
            "diffusion_model.blocks.",
            "diffusion_model_blocks_",
            "transformer.blocks.",
            "lora_unet_blocks_",
            "adaln_modulation_self_attn",
            "adaln_modulation_cross_attn",
            "adaln_modulation_mlp",
            "llm_adapter.",
            "_llm_adapter_",
            ".self_attn.",
            ".cross_attn.",
            "_self_attn_",
            "_cross_attn_",
            ".mlp.layer",
            "_mlp_layer",
        ],
    },
    BucketSignature {
        bucket: Bucket::Anima,
        // Anima, the shape that trains no adaLN modulation (SceneWorks#1670). The signature above
        // keys on the Cosmos adaLN-modulation modules, which only exist in the file when the trainer
        // *targeted* them — the two official LoRAs do, but the ordinary attention-only (and
        // attention+MLP) LoRAs people train and share do not. Such a file carries nothing but the
        // block prefix and `{self,cross}_attn` markers, which is exactly the native/ComfyUI Wan
        // layout, so it used to be reported as a confident `wan-video` and the import hard-rejected
        // ("LoRA file appears to be a wan-video model, but family was declared as anima").
        //
        // The discriminator that survives any choice of targets is the Cosmos *leaf module* naming —
        // `{self,cross}_attn.{q,k,v}_proj` / `output_proj` and `mlp.layer{1,2}` against Wan's
        // `.{q,k,v,o}.` and `ffn.{0,2}` (see `COSMOS_LEAF_MODULE_MARKERS`). Requiring a block prefix
        // AND one such leaf name identifies Anima positively; the colliding Wan signatures disqualify
        // on the same list, so the buckets never co-score and trip the runner-up margin.
        //
        // Disqualified whenever the adaLN keys are present so this never co-scores with the signature
        // above (two same-bucket scores would fail the 1.5× margin and return ambiguous — the
        // x-flux/Flux precedent). `lora_te*` is disqualified because CLIP text-encoder keys
        // (`..._self_attn_q_proj`) also contain the flattened leaf markers.
        require_all_of: &[BLOCK_PREFIX_MARKERS, COSMOS_LEAF_MODULE_MARKERS],
        disqualifiers: &[
            "adaln_modulation_self_attn",
            "adaln_modulation_cross_attn",
            "adaln_modulation_mlp",
            ".ffn.",
            "_ffn_",
            "transformer_blocks.",
            "double_blocks.",
            "single_blocks",
            "diffusion_model.layers.",
            "lora_te_",
            "lora_te1_",
            "lora_te2_",
        ],
        markers: &[
            "diffusion_model.blocks.",
            "diffusion_model_blocks_",
            "transformer.blocks.",
            "lora_unet_blocks_",
            "llm_adapter.",
            "_llm_adapter_",
            "_attn.q_proj",
            "_attn.k_proj",
            "_attn.v_proj",
            "_attn.output_proj",
            "_attn_q_proj",
            "_attn_k_proj",
            "_attn_v_proj",
            "_attn_output_proj",
            ".mlp.layer",
            "_mlp_layer",
        ],
    },
    BucketSignature {
        bucket: Bucket::Sd3,
        // Stable Diffusion 3 / 3.5 (diffusers format). Like Qwen-Image / Z-Image
        // it is a dual-stream MMDiT with `transformer.transformer_blocks.<n>.`
        // joint attention (`attn.{to_q,to_k,to_v,to_out.0}` for the image stream +
        // `attn.{add_q_proj,add_k_proj,add_v_proj,to_add_out}` for the text stream),
        // but its feedforwards are named `ff` / `ff_context` and its context norms
        // `*_context` (Qwen / Z-Image use `img_mlp` / `txt_mlp` instead, and never
        // carry a `ff_context` / `*_context` / `context_embedder` key). Requiring one
        // of those SD3-only context keys cleanly separates SD3 from the Qwen/Z-Image
        // bucket. SD3.5 (not SD3.0) also trains optional dual-attention `attn2`
        // sub-blocks (joint blocks 0..=12); `attn2` is allowed here. LTX-Video also
        // uses `transformer.transformer_blocks.` + `attn1`/`attn2`, but has no
        // joint-attention `add_q_proj` (it is single-stream cross-attention), so
        // requiring `add_q_proj`/`add_k_proj` keeps SD3 distinct from LTX.
        require_all_of: &[
            &["transformer.transformer_blocks."],
            &["add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"],
            &[".ff_context.", ".norm1_context.", "context_embedder"],
        ],
        disqualifiers: &[
            "single_transformer_blocks.",
            "transformer.blocks.",
            ".img_mlp.",
            ".txt_mlp.",
            ".attn1.",
        ],
        markers: &[
            "transformer.transformer_blocks.",
            ".attn.add_q_proj",
            ".attn.add_k_proj",
            ".attn.add_v_proj",
            ".attn.to_add_out",
            ".attn.to_q.",
            ".attn.to_k.",
            ".attn.to_v.",
            ".attn.to_out.",
            ".attn2.",
            ".ff.",
            ".ff_context.",
            ".norm1_context.",
            ".norm2_context.",
            "context_embedder",
        ],
    },
    BucketSignature {
        bucket: Bucket::Sd3,
        // kohya / sd-scripts / LyCORIS flatten the SD3 dual-stream module path into
        // underscore-delimited keys behind a `lora_unet_` / `lora_transformer_` /
        // `lycoris_` prefix, e.g.
        // `lora_transformer_transformer_blocks_0_attn_add_q_proj.lora_down.weight`
        // or `..._ff_context_net_0_proj.lora_down.weight`. The dotted SD3 signature
        // above can't see these (no `transformer.transformer_blocks.` segment).
        // `_transformer_blocks_` (underscores both sides) + the joint-attention
        // `add_q_proj` + an SD3-only context key (`_ff_context_` / `_norm1_context_` /
        // `context_embedder`) discriminates it from Qwen/Z-Image kohya (which carry
        // `_img_mlp_`/`_txt_mlp_` and never a `_ff_context_`) and from Wan/SD/SDXL
        // kohya (which do not nest `_transformer_blocks_` under joint attention).
        require_all_of: &[
            &["_transformer_blocks_"],
            &["add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"],
            &["_ff_context_", "_norm1_context_", "context_embedder"],
        ],
        disqualifiers: &[
            "single_transformer_blocks",
            "single_blocks_",
            "_img_mlp_",
            "_txt_mlp_",
            ".img_mlp.",
            ".txt_mlp.",
            "_attn1_",
            ".attn1.",
        ],
        markers: &[
            "_transformer_blocks_",
            "_attn_add_q_proj",
            "_attn_add_k_proj",
            "_attn_add_v_proj",
            "_attn_to_add_out",
            "_attn_to_q",
            "_attn_to_k",
            "_attn_to_v",
            "_attn_to_out",
            "_attn2_",
            "_ff_net_",
            "_ff_context_",
            "_norm1_context_",
            "_norm2_context_",
            "context_embedder",
        ],
    },
    BucketSignature {
        bucket: Bucket::MmDit,
        // Dual-stream MMDiT covers Qwen-Image and Z-Image. They share a key
        // layout in current Diffusers releases; per-family disambiguation
        // happens after this bucket is selected.
        //
        // The block prefix is matched as the bare `transformer_blocks.` rather than
        // the diffusers `transformer.transformer_blocks.` so that ComfyUI-distributed
        // Qwen-Image / Qwen-Image-Edit adapters — which drop the `transformer.` module
        // prefix and key their blocks as `transformer_blocks.<n>.attn.…` /
        // `.img_mlp.` / `.txt_mlp.` / `.attn.add_{q,k}_proj.` — are detected instead of
        // falling through as family-less (sc-10506). Diffusers keys still match (the
        // dotted form contains the bare substring); the sibling variants that also
        // contain `transformer_blocks.` as a substring — Flux's `single_transformer_blocks.`
        // and LTX's `.attn2.` — are rejected by the disqualifiers below, and the required
        // dual-stream group keeps single-stream families out. The dual-MLP requirement is
        // what separates this from a bare-`transformer_blocks.` Krea adapter (attention-only,
        // detected by its `family` metadata stamp).
        require_all_of: &[
            &["transformer_blocks."],
            &[
                ".img_mlp.",
                ".txt_mlp.",
                "add_q_proj",
                "add_k_proj",
                ".to_added_q.",
                ".to_added_k.",
            ],
        ],
        disqualifiers: &[
            "single_transformer_blocks.",
            "transformer.blocks.",
            ".attn2.",
            // SD3 / SD3.5 shares the joint-attention `add_q_proj` keys but is a
            // separate bucket (it uses `ff`/`ff_context` + `*_context` norms, never
            // `img_mlp`/`txt_mlp`). Disqualify on its context-only keys so a
            // non-dual-attention SD3 LoRA never co-scores here and trips the
            // runner-up margin against the SD3 signature (sc-7874).
            ".ff_context.",
            ".norm1_context.",
            ".norm2_context.",
            "context_embedder",
        ],
        markers: &[
            "transformer_blocks.",
            ".img_mlp.",
            ".txt_mlp.",
            "add_q_proj",
            "add_k_proj",
            ".to_added_q.",
            ".to_added_k.",
        ],
    },
    BucketSignature {
        bucket: Bucket::MmDit,
        // kohya / musubi-tuner / LyCORIS (lycoris-lora) Qwen-Image & Z-Image LoRAs
        // flatten the dual-stream MMDiT module path into underscore-delimited keys
        // behind a `lora_unet_` / `lora_transformer_` / `lycoris_` prefix, e.g.
        // `lycoris_transformer_blocks_0_attn_add_k_proj.lokr_w1` or
        // `lora_unet_transformer_blocks_0_img_mlp_net_0_proj.lora_down.weight`. The
        // dotted MMDiT signature above can't see these (no `transformer.
        // transformer_blocks.` segment). `_transformer_blocks_` (underscores on both
        // sides) is the discriminator: Wan kohya uses `_blocks_`, SD/SDXL kohya use
        // `_down_blocks_`/`_up_blocks_`/`_mid_block_`, and SDXL's nested
        // `_transformer_blocks_` never carries the joint-attention `add_{q,k}_proj`
        // or dual-stream `_img_mlp_`/`_txt_mlp_` that group two requires. Flux's
        // single-stream keys are disqualified so a (double+single) Flux LoRA never
        // lands here despite sharing `transformer_blocks` + `add_q_proj`.
        require_all_of: &[
            &["_transformer_blocks_"],
            &[
                "_img_mlp_",
                "_txt_mlp_",
                "add_q_proj",
                "add_k_proj",
                "to_added_q",
                "to_added_k",
            ],
        ],
        disqualifiers: &[
            "single_transformer_blocks",
            "single_blocks_",
            ".attn1.",
            ".attn2.",
            "_attn1_",
            "_attn2_",
            // SD3 / SD3.5 kohya/LyCORIS export shares `_transformer_blocks_` +
            // joint-attention `add_q_proj`, but is the separate SD3 bucket
            // (`_ff_context_` / `_norm1_context_` / `context_embedder`, never
            // `_img_mlp_`/`_txt_mlp_`). Disqualify on those SD3-only context keys
            // (sc-7874).
            "_ff_context_",
            "_norm1_context_",
            "_norm2_context_",
            "context_embedder",
        ],
        markers: &[
            "_transformer_blocks_",
            "_img_mlp_",
            "_txt_mlp_",
            "add_q_proj",
            "add_k_proj",
            "to_added_q",
            "to_added_k",
            "_attn_to_q",
            "_attn_to_k",
            "_attn_to_v",
        ],
    },
    BucketSignature {
        bucket: Bucket::Sdxl,
        // SDXL ships two text encoders, so kohya-style LoRAs always carry
        // both `lora_te1_` and `lora_te2_` prefixes alongside `lora_unet_`.
        require_all_of: &[&["lora_unet_"], &["lora_te1_"], &["lora_te2_"]],
        disqualifiers: &["transformer.transformer_blocks.", "transformer.blocks."],
        markers: &["lora_unet_", "lora_te1_", "lora_te2_"],
    },
    BucketSignature {
        bucket: Bucket::Sd15,
        // SD1.5 only ships a single text encoder, so kohya-style LoRAs
        // never carry the SDXL `lora_te1_` / `lora_te2_` split.
        require_all_of: &[&["lora_unet_"], &["lora_te_"]],
        disqualifiers: &[
            "lora_te1_",
            "lora_te2_",
            "transformer.transformer_blocks.",
            "transformer.blocks.",
        ],
        markers: &["lora_unet_", "lora_te_"],
    },
];

/// Minimum marker hits required for any bucket to win. Below this the file
/// is treated as ambiguous.
const MIN_KEY_MATCHES: usize = 4;

/// Best score must beat the runner-up by at least 1.5×. Encoded as a
/// rational comparison so we never need floats: best * DEN >= second * NUM.
const MARGIN_NUM: usize = 3;
const MARGIN_DEN: usize = 2;

/// Block-index threshold for Qwen-Image (larger, ~60 blocks). Values are
/// zero-indexed block numbers. Low block indices are intentionally not
/// enough to identify Z-Image: a sparse Qwen LoRA may only train early
/// blocks, and false hard rejections are worse than an inconclusive result.
const QWEN_MIN_BLOCK_INDEX: usize = 39;

/// Qwen-Image 2.1's DiT depth (`transformer/config.json` `num_layers: 32`) — block indices `0..=31`.
/// A 2.1 adapter that trains only attention carries no 2.1-unique key (see
/// [`is_qwen_image_2_1_key`]); the only thing keeping it off the 2512 `qwen-image` label is that
/// its block span can never reach [`QWEN_MIN_BLOCK_INDEX`]. Pinned at compile time (sc-24158) so
/// lowering the 2512 threshold into 2.1's range cannot silently relabel 2.1 adapters as 2512.
const QWEN_IMAGE_2_1_BLOCK_COUNT: usize = 32;
const _: () = assert!(QWEN_MIN_BLOCK_INDEX >= QWEN_IMAGE_2_1_BLOCK_COUNT);

/// Mage-Flow's published NR-MMDiT depth (`transformer/config.json` `depth: 12`, identical across
/// all six repos) — block indices `0..=11` and nothing above. See [`disambiguate_mm_dit`].
const MAGE_FLOW_BLOCK_COUNT: usize = 12;

fn detect_bucket(keys: &[String]) -> Option<Bucket> {
    let mut scored: Vec<(Bucket, usize)> = SIGNATURES
        .iter()
        .map(|sig| (sig.bucket, score_signature(sig, keys)))
        .collect();
    scored.sort_by_key(|entry| std::cmp::Reverse(entry.1));
    let (best_bucket, best_score) = scored[0];
    if best_score < MIN_KEY_MATCHES {
        return None;
    }
    let second_score = scored.get(1).map(|entry| entry.1).unwrap_or(0);
    if second_score > 0 && best_score * MARGIN_DEN < second_score * MARGIN_NUM {
        // best/second < 1.5 → too close to call.
        return None;
    }
    Some(best_bucket)
}

fn score_signature(sig: &BucketSignature, keys: &[String]) -> usize {
    if keys.iter().any(|key| {
        sig.disqualifiers
            .iter()
            .any(|disqualifier| key.contains(disqualifier))
    }) {
        return 0;
    }
    let all_required_groups_satisfied = sig.require_all_of.iter().all(|group| {
        keys.iter()
            .any(|key| group.iter().any(|needle| key.contains(needle)))
    });
    if !all_required_groups_satisfied {
        return 0;
    }
    let mut score = 0_usize;
    for key in keys {
        if sig.markers.iter().any(|marker| key.contains(marker)) {
            score += 1;
        }
    }
    score
}

/// Splits the dual-stream MMDiT bucket by transformer **depth**, the only tensor-level signal that
/// separates its members.
///
/// Qwen-Image (60 blocks) is claimed from [`QWEN_MIN_BLOCK_INDEX`] up. Mage-Flow (sc-14057) is the
/// other end: its NR-MMDiT is a reparameterized Z-Image S3-DiT whose diffusers module names are
/// spelled *identically* to Qwen-Image's — `transformer_blocks.<n>.attn.to_{q,k,v}` /
/// `.attn.add_{q,k,v}_proj` / `.img_mlp.net.0.proj` / `.txt_mlp.net.2` / `.img_mod.1` /
/// `.txt_mod.1` — at the same 3072 hidden size and 24 heads, so no key or shape tells them apart.
/// What does is the published `depth: 12`: a full-coverage Mage adapter spans block indices
/// `0..=11` exactly, where Qwen-Image spans `0..=59` and Z-Image `0..=29`.
///
/// The **whole contiguous span** is required, not just `max == 11`, and that is what keeps the
/// signal honest: a sparse adapter that trains only a handful of early blocks stays inconclusive
/// (`None`) rather than being confidently mislabelled, preserving the module's "a wrong family is
/// worse than no family" contract. The residual overlap — a Qwen-Image adapter that trains exactly
/// its first twelve blocks and no others — is not a convention any trainer ships, and every
/// mainstream Qwen trainer stamps `ss_base_model_version` / `modelspec.architecture`, which
/// [`detect_metadata_family`] resolves *before* this key path ever runs.
///
/// This mirrors the base-checkpoint classifier's Mage arm
/// (`base_weights::detect_transformer_family`), which pins the same exact `0..12` index set. It
/// does **not** additionally require `.img_mod.1.`/`.txt_mod.1.` the way that arm does: a base
/// checkpoint always carries every module, whereas an adapter trains a chosen subset and most never
/// touch the modulation projections.
fn disambiguate_mm_dit(keys: &[String]) -> Option<String> {
    let blocks = transformer_block_indices(keys);
    let max_block = *blocks.iter().next_back()?;
    if max_block >= QWEN_MIN_BLOCK_INDEX {
        return Some(crate::model_family::QWEN_IMAGE.to_owned());
    }
    if max_block == MAGE_FLOW_BLOCK_COUNT - 1 && blocks.len() == MAGE_FLOW_BLOCK_COUNT {
        return Some(crate::model_family::MAGE_FLOW.to_owned());
    }
    None
}

/// Every `N` seen in keys matching `transformer.transformer_blocks.<N>.` (or just
/// `transformer_blocks.<N>.`, or the kohya-flattened `transformer_blocks_<N>_`), de-duplicated and
/// ordered. Empty when no such key exists.
fn transformer_block_indices(keys: &[String]) -> std::collections::BTreeSet<usize> {
    keys.iter()
        .filter_map(|key| parse_block_index(key))
        .collect()
}

fn parse_block_index(key: &str) -> Option<usize> {
    // Diffusers separates with dots (`transformer_blocks.<N>.`); kohya / LyCORIS
    // flatten to underscores (`transformer_blocks_<N>_`). Accept either separator.
    let needle = "transformer_blocks";
    let mut rest = key;
    while let Some(position) = rest.find(needle) {
        let after = &rest[position + needle.len()..];
        let candidate = match after.as_bytes().first() {
            Some(b'.' | b'_') => &after[1..],
            _ => after,
        };
        let digits: String = candidate.chars().take_while(char::is_ascii_digit).collect();
        if !digits.is_empty() {
            if let Ok(index) = digits.parse::<usize>() {
                return Some(index);
            }
        }
        rest = after;
    }
    None
}

/// Z-Image's DiT depth (`transformer/config.json` `n_layers: 30`) — block indices `layers.0..=29`.
const Z_IMAGE_LAYER_COUNT: usize = 30;

/// Ideogram 4's DiT depth (`Ideogram4DitConfig::v4().num_layers`) — block indices `layers.0..=33`.
/// Layers 30..=33 exist only in Ideogram, so training any of them is Ideogram-only evidence.
const IDEOGRAM_LAYER_COUNT: usize = 34;
const _: () = assert!(IDEOGRAM_LAYER_COUNT > Z_IMAGE_LAYER_COUNT);

/// Decides a file the [`Bucket::Ideogram`] signature scored, which on its own proves only that the
/// file uses the `diffusion_model.layers.<n>.` block grammar Ideogram 4 shares with Z-Image (and
/// Lumina-2's NextDiT, which ComfyUI loads Z-Image as).
///
/// The signature has already disqualified Z-Image's own module names (`attention.to_{q,k,v,out}`,
/// `adaLN_modulation.0`, `attention.out`, the refiners). What can still reach here is a file that
/// carries only the modules both DiTs spell identically — fused `attention.qkv` and
/// `feed_forward.w{1,2,3}`. It is Ideogram only with positive Ideogram-only evidence:
///
/// - an Ideogram-only module name ([`is_ideogram_only_module`]), or
/// - a trained block in `layers.30..=33`, which Ideogram has and Z-Image does not.
///
/// A block index past Ideogram's depth contradicts the family outright. Anything else stays
/// inconclusive (`None`): a wrong family hard-rejects a valid import, where `None` only leaves the
/// file unassociated.
fn confirm_ideogram(keys: &[String]) -> Option<String> {
    let layers: std::collections::BTreeSet<usize> = keys
        .iter()
        .filter_map(|key| parse_dit_layer_index(key))
        .collect();
    if layers
        .last()
        .is_some_and(|&layer| layer >= IDEOGRAM_LAYER_COUNT)
    {
        return None;
    }
    let ideogram_only_depth = layers
        .last()
        .is_some_and(|&layer| layer >= Z_IMAGE_LAYER_COUNT);
    let ideogram_only_module = keys.iter().any(|key| is_ideogram_only_module(key));
    (ideogram_only_depth || ideogram_only_module).then(|| crate::model_family::IDEOGRAM.to_owned())
}

/// The `<n>` of a `diffusion_model.layers.<n>.` block key.
fn parse_dit_layer_index(key: &str) -> Option<usize> {
    let rest = key.split_once("diffusion_model.layers.")?.1;
    let digits = rest.split_once('.').map_or(rest, |(index, _)| index);
    digits.parse().ok()
}

/// Whether `key` names a module only Ideogram 4 has, by its exact spelling in
/// candle-gen-ideogram's `Ideogram4Block`:
///
/// - `attention.o` — the output projection. Z-Image's is `attention.to_out.0` (diffusers) or
///   `attention.out` (ComfyUI / Lumina-2); neither contains `.attention.o.`.
/// - `adaln_modulation` as a plain Linear (its next segment is the LoRA factor, e.g.
///   `.lora_A` / `.lokr_w1`). Z-Image's is the `nn.Sequential` `adaLN_modulation.0`, so a
///   digit-indexed modulation is never accepted even if an exporter lower-cased the key.
fn is_ideogram_only_module(key: &str) -> bool {
    if key.contains(".attention.o.") {
        return true;
    }
    key.match_indices(".adaln_modulation")
        .any(|(position, needle)| {
            let rest = &key[position + needle.len()..];
            match rest.strip_prefix('.') {
                Some(next) => !next.starts_with(|c: char| c.is_ascii_digit()),
                None => rest.is_empty(),
            }
        })
}

/// A family read from adapter metadata, plus whether the stamp that produced it was the bare,
/// version-less Qwen-Image label ai-toolkit writes for every Qwen subclass (see
/// [`reconcile_qwen_metadata_with_keys`]).
struct MetadataFamily {
    family: String,
    generic_qwen_label: bool,
}

impl MetadataFamily {
    fn exact(family: String) -> Self {
        Self {
            family,
            generic_qwen_label: false,
        }
    }
}

/// True when a metadata value is ONLY the generic Qwen-Image name (`qwen_image`, `qwen-image`,
/// `Qwen-Image`, `QwenImage`) with no org, version or variant in it.
fn is_generic_qwen_image_label(value: &str) -> bool {
    let collapsed: String = value
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|ch| ch.to_ascii_lowercase())
        .collect();
    collapsed == "qwenimage"
}

fn detect_metadata_family(header: &Value) -> Option<MetadataFamily> {
    let metadata = header.get("__metadata__")?.as_object()?;
    // SceneWorks-native provenance first: our own trainers stamp the adapter header with a canonical
    // `family` token (`krea_2`, `z-image`, …) and a `baseModel` training-base id (`krea_2_raw`, …),
    // specifically so import reconciliation can validate it (see the candle/MLX Krea trainers' `save`).
    // These keys are NOT part of the kohya (`ss_base_model_version`) or diffusers (`modelspec.*`)
    // conventions checked below, so without reading them a SceneWorks-created LoRA whose tensor keys
    // match no bucket signature is left undetected — e.g. a default Krea LoRA, whose bare
    // `transformer_blocks.<n>.attn.to_{q,k,v}` keys hit no bucket and carry no `text_fusion`/`to_gate`
    // unique key. The `family` stamp is already the canonical token, so trust it directly; `baseModel`
    // is a model id, so map it through the architecture matcher alongside the kohya/diffusers keys.
    if let Some(family) = metadata
        .get("family")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return Some(MetadataFamily::exact(canonical_lora_family(family)));
    }
    // `ss_network_module` is a code namespace, not a free-form base-model label: only the exact
    // trainer module is architecture evidence. A lookalike must remain unsupported rather than
    // classify confidently through the looser name matching used for repo ids below.
    if metadata
        .get("ss_network_module")
        .and_then(Value::as_str)
        .is_some_and(|module| module.trim() == MINIMAX_H3_TRAINER_NETWORK_MODULE)
    {
        return Some(MetadataFamily::exact("minimax-h3".to_owned()));
    }
    if metadata
        .get("ss_network_module")
        .and_then(Value::as_str)
        .is_some_and(|module| module.trim() == MOSS_IMAGE_TRAINER_NETWORK_MODULE)
    {
        return Some(MetadataFamily::exact("moss-image".to_owned()));
    }
    let keys = [
        "baseModel",
        "base_model",
        "ss_base_model_version",
        "modelspec.architecture",
        "modelspec.implementation",
    ];
    // Diffusers may carry the exact base in component metadata. Its default trainer leaves this
    // unset, so structurally identical 4.0/4.6 files still require explicit family selection.
    if ideogram_46_peft_metadata(metadata).is_some_and(|peft| {
        peft_adapter_bases(&peft)
            .filter_map(crate::model_family::exact_identity)
            .any(|base| base == crate::model_family::IDEOGRAM_4_6_DEV)
    }) {
        return Some(MetadataFamily::exact(
            crate::model_family::IDEOGRAM_4_6_DEV.to_owned(),
        ));
    }
    // Keep the established field order; canonical aliases apply within each value.
    for key in keys {
        let Some(value) = metadata.get(key).and_then(Value::as_str) else {
            continue;
        };
        if let Some(family) = metadata_value_to_family(value) {
            return Some(MetadataFamily {
                generic_qwen_label: family == "qwen-image" && is_generic_qwen_image_label(value),
                family,
            });
        }
    }
    None
}

fn ideogram_46_peft_metadata(metadata: &Map<String, Value>) -> Option<Value> {
    serde_json::from_str(metadata.get("lora_adapter_metadata")?.as_str()?).ok()
}

fn peft_adapter_bases(peft: &Value) -> impl Iterator<Item = &str> {
    [
        "transformer.base_model_name_or_path",
        "base_model_name_or_path",
    ]
    .into_iter()
    .filter_map(|key| peft.get(key).and_then(Value::as_str))
}

/// Rejects evidence that contradicts an explicit Ideogram 4.6 Dev import or attachment.
/// Shared split PEFT projections permit an explicit family declaration, while legacy native
/// projections, conflicting provenance, and text-encoder files cannot serve the Dev DiT.
pub fn validate_ideogram_46_adapter_header(header: &Value) -> Result<(), String> {
    let Some(tensors) = header.as_object() else {
        return Err("Ideogram 4.6 Dev requires a transformer LoRA safetensors file.".to_owned());
    };
    if detect_lora_family(header)
        .is_some_and(|family| family != crate::model_family::IDEOGRAM_4_6_DEV)
    {
        return Err("The adapter identifies a different family from Ideogram 4.6 Dev.".to_owned());
    }
    if let Some(metadata) = tensors.get("__metadata__").and_then(Value::as_object) {
        let peft = ideogram_46_peft_metadata(metadata);
        if [
            "family",
            "baseModel",
            "base_model",
            "ss_base_model_version",
            "modelspec.architecture",
            "modelspec.implementation",
        ]
        .into_iter()
        .filter_map(|key| metadata.get(key).and_then(Value::as_str))
        .chain(peft.iter().flat_map(peft_adapter_bases))
        .filter_map(metadata_value_to_family)
        .any(|family| family != crate::model_family::IDEOGRAM_4_6_DEV)
        {
            return Err(
                "The adapter carries base provenance incompatible with Ideogram 4.6 Dev."
                    .to_owned(),
            );
        }
    }
    let keys = tensors.keys().filter(|key| key.as_str() != "__metadata__");
    if keys
        .clone()
        .any(|key| key.contains(".attention.qkv.") || key.contains(".attention.o."))
    {
        return Err(
            "This adapter has legacy fused Ideogram projections. Choose its original base model."
                .to_owned(),
        );
    }
    if !keys
        .clone()
        .any(|key| key.contains("layers.") && key.contains(".lora_A."))
        || keys
            .clone()
            .any(|key| key.contains("language_model.") || key.contains("text_encoder."))
    {
        return Err(
            "Ideogram 4.6 Dev needs a transformer LoRA, not a text encoder adapter.".to_owned(),
        );
    }
    Ok(())
}

/// Whether `haystack` contains `needle` starting at a **token boundary** — at the very start of
/// the string, or immediately after a non-alphanumeric byte.
///
/// Exists for the Mage arm in [`metadata_value_to_family`] (sc-14057): a plain `contains` there
/// matches the tail of `image`, so `z-image-flow` / `qwen_image_flow` / `imageflow` would all read
/// as Mage-Flow and be hard-rejected from their own models. Separators (`-`, `_`, `/`, `.`, space)
/// and string start are boundaries; a letter or digit is not.
///
/// Byte indexing is safe for any input: `match_indices` yields char-boundary offsets, and a
/// preceding UTF-8 continuation byte is not ASCII-alphanumeric, so a multi-byte neighbour is
/// treated as a boundary rather than panicking.
fn contains_token(haystack: &str, needle: &str) -> bool {
    haystack.match_indices(needle).any(|(position, _)| {
        position == 0 || !haystack.as_bytes()[position - 1].is_ascii_alphanumeric()
    })
}

/// Whether `haystack` contains `needle` as a **whole token** — bounded by a non-alphanumeric byte
/// (or the string edge) on *both* sides.
///
/// [`contains_token`] only guards the leading edge, which is all the Mage arm needs: its needles
/// (`mage-flow`, `mageflow`) are not prefixes of some other family's name. The Anima arm is the
/// opposite case (SceneWorks#1670): `anima` *is* a prefix of `animagine-xl-3.1` and `animatediff`,
/// two unrelated SDXL/SD1.5 architectures, so the trailing edge has to be checked too — a
/// leading-edge-only match would claim both and hard-reject legitimate SDXL LoRAs.
///
/// Byte indexing is safe for any input, for the same reason as [`contains_token`]: `match_indices`
/// yields char-boundary offsets, and a UTF-8 continuation byte on either side is not
/// ASCII-alphanumeric, so a multi-byte neighbour reads as a boundary rather than panicking.
fn contains_delimited_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    haystack.match_indices(needle).any(|(position, matched)| {
        let leading = position == 0 || !bytes[position - 1].is_ascii_alphanumeric();
        let end = position + matched.len();
        let trailing = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        leading && trailing
    })
}

/// True when a lower-cased metadata value names Qwen-Image **2.1** rather than the 2512 Qwen-Image.
///
/// The value is split into ASCII-alphanumeric TOKENS (every other character is a separator, so
/// `-`, `_`, `.`, `/`, `:`, `(`, `)`, whitespace all behave alike). The family name is either the
/// token pair `qwen`, `image…` or one `qwenimage…` token (the diffusers class `QwenImage21Pipeline`,
/// `qwenimage2.1`). The version follows, with an optional `v`, as either ONE token beginning `21`
/// (`qwen-image-21`, `Qwen-Image v21`, `…21pipeline`) or the token pair `2`, `1…`
/// (`qwen-image-2.1`, `Qwen-Image v2.1`, `qwen-image:2.1`, `Qwen Image (2.1)`, `qwen-image-2.1.0`,
/// `qwen-image-2-1-mlx`). In both shapes the digit check is WITHIN the token holding the `1`: a digit
/// right after it is a different version, so `qwen-image-2.10` (`2`,`10`) and `qwen-image-2-1024px`
/// (`2`,`1024px`) stay out, while `2.1.0` (`2`,`1`,`0`) is 2.1. `qwen-image-2512` never reads as
/// 2.1. Tokenizing (rather than concatenating every alphanumeric, the first sc-24158 cut) is what
/// keeps a trailing patch level like `.0` from gluing onto the `1` and dropping the value onto the
/// 2512 `qwen-image` arm. The 2.1 PE rewriters (`qwen_image_2_1_pe_*`) are LLM checkpoints that never
/// carry a LoRA, so matching them here is harmless.
fn is_qwen_image_2_1_metadata(normalized: &str) -> bool {
    /// `1` not followed by another digit.
    fn is_minor_one(token: &str) -> bool {
        token
            .strip_prefix('1')
            .is_some_and(|tail| !tail.starts_with(|ch: char| ch.is_ascii_digit()))
    }
    /// The version starting at `head` (the remainder of the token that held the family name) and
    /// continuing into `rest` (the following tokens).
    fn is_version_2_1(head: &str, rest: &[&str]) -> bool {
        let (first, rest) = if head.is_empty() {
            match rest.split_first() {
                Some((first, rest)) => (*first, rest),
                None => return false,
            }
        } else {
            (head, rest)
        };
        let first = first.strip_prefix('v').unwrap_or(first);
        if let Some(tail) = first.strip_prefix('2') {
            if tail.is_empty() {
                return rest.first().is_some_and(|next| is_minor_one(next));
            }
            return is_minor_one(tail);
        }
        false
    }
    let tokens: Vec<&str> = normalized
        .split(|ch: char| !ch.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .collect();
    (0..tokens.len()).any(|index| {
        if let Some(head) = tokens[index].strip_prefix("qwenimage") {
            return is_version_2_1(head, &tokens[index + 1..]);
        }
        tokens[index] == "qwen"
            && tokens.get(index + 1).is_some_and(|next| {
                next.strip_prefix("image")
                    .is_some_and(|head| is_version_2_1(head, &tokens[index + 2..]))
            })
    })
}

fn metadata_value_to_family(value: &str) -> Option<String> {
    if let Some(family) = crate::model_family::exact_identity(value) {
        return Some(family.to_owned());
    }
    let normalized = value.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return None;
    }
    // SW-7100: `minimax-h3-image` contains `minimax-h3`; the image family is its own identity and
    // must be named before the H3 substring match below can claim it.
    if normalized.contains("minimax-h3-image")
        || normalized.contains("minimax_h3_image")
        || normalized.contains("minimaxh3image")
    {
        return Some(crate::model_family::MINIMAX_H3_IMAGE.to_owned());
    }
    if normalized == MINIMAX_H3_TRAINER_NETWORK_MODULE
        || normalized.contains("minimax-h3")
        || normalized.contains("minimax_h3")
        || normalized.contains("minimaxh3")
    {
        return Some(crate::model_family::MINIMAX_H3.to_owned());
    }
    // Check chroma before flux: Chroma is FLUX.1-schnell-derived, so a Chroma
    // LoRA's metadata may name both. Only metadata can distinguish the two — by
    // tensor keys a Chroma LoRA is identical to a Flux LoRA (same double/single
    // transformer blocks), so the key-based detector classifies it as `flux`.
    if normalized.contains("chroma") {
        return Some(crate::model_family::CHROMA.to_owned());
    }
    // Krea 2 (epic 7565): a distinct single-stream DiT family. No SD/Flux/Qwen
    // architecture string contains "krea", so this can sit ahead of them safely.
    // The label is `krea_2` (underscore) to match the catalog/trainer convention.
    if normalized.contains("krea") {
        return Some(crate::model_family::KREA_2.to_owned());
    }
    // Ideogram 4 (epic 4725): its own MMDiT (`diffusion_model.layers.<n>.attention.qkv`
    // + `adaln_modulation`), a distinct family from every SD/Flux/Qwen architecture. The
    // ai-toolkit trainer stamps `ss_base_model_version: "ideogram4"`; no other family's
    // architecture string contains "ideogram", so match it here. The label is `ideogram`
    // to match the `ideogram_4` catalog `family` / `loraCompatibility.families`.
    if normalized.contains("ideogram") {
        return Some(crate::model_family::IDEOGRAM.to_owned());
    }
    // Anima (epic 10512): the Cosmos-Predict2 anime DiT. Its catalog/training-base ids are
    // `anima_base` / `anima_aesthetic` / `anima_turbo` and its weight files
    // `anima-<variant>-v1.0.safetensors`, so a trainer that stamps the base id or file name
    // names the family here (SceneWorks#1670) instead of falling through to key detection,
    // where a metadata-less Anima file can be mistaken for Wan.
    //
    // Matched on a token boundary, NOT `contains("anima")`: several unrelated SDXL/SD1.5
    // architectures embed that substring — Animagine XL (`animagine-xl-3.1`) and AnimateDiff
    // (`animatediff`) most notably — and mapping one of those to `anima` would hard-reject a
    // perfectly good SDXL LoRA, the exact failure mode this whole path exists to avoid.
    //
    // The boundary is checked on BOTH edges ([`contains_delimited_token`]), not anchored to the
    // start of the value. Every other arm here uses `contains`, so every other arm tolerates the
    // org prefix that real stamps carry: `ss_base_model_version` / `modelspec.architecture` are
    // routinely a Hugging Face repo id (`SceneWorks/anima-turbo`, `nvidia/anima_base`) or a path'd
    // weight file (`loras/anima-aesthetic-v1.0.safetensors`). A `starts_with("anima-")` test misses
    // all of those, dropping them to key detection — where a metadata-less Anima file reads as Wan
    // and the import is hard-rejected, which is exactly the report in SceneWorks#1670.
    if contains_delimited_token(&normalized, "anima")
        || normalized.contains("cosmos-predict")
        || normalized.contains("cosmos_predict")
        || normalized.contains("cosmospredict")
    {
        return Some(crate::model_family::ANIMA.to_owned());
    }
    // Mage-Flow (epic 14034). Catalog/training-base ids are `mage_flow_base` / `mage_flow` /
    // `mage_flow_turbo` (+ the `_edit_*` trio), repos `microsoft|SceneWorks/Mage-Flow*`, and the MLX
    // trainer stamps `family: "mage_flow"`.
    //
    // 🔴 TRAP: "mage" is a SUBSTRING OF "image" — `z-image`, `qwen-image`, `qwen_image`,
    // `ZImagePipeline` all contain it. A `contains("mage")` test (the shape used for `flux` /
    // `krea` / `ideogram`) would therefore swallow every Z-Image and Qwen-Image adapter and reject
    // it from its own model. Matched on a token boundary instead — the same defence the `anima`
    // arm above needs against `animagine-xl` / `animatediff` — so only a genuine Mage id, repo
    // name, or file name resolves here.
    //
    // The boundary rule applies to the `*flow` spellings too, not just the bare token: `contains`
    // there re-opens the identical hole one level down, since `z-image-flow`, `qwen_image_flow`
    // and `imageflow` all end in `mage-flow` / `mage_flow` / `mageflow`. This arm runs *ahead* of
    // the z-image and qwen-image arms below, so such a hit would be a confident mislabel — strictly
    // worse than the `None` those names deserve.
    if normalized == "mage"
        || normalized.starts_with("mage-")
        || normalized.starts_with("mage_")
        || contains_token(&normalized, "mage-flow")
        || contains_token(&normalized, "mage_flow")
        || contains_token(&normalized, "mageflow")
    {
        return Some(crate::model_family::MAGE_FLOW.to_owned());
    }
    // Exact FLUX3 training identities, before the broad FLUX.1 substring detector.
    if matches!(
        normalized.as_str(),
        "flux3"
            | "black-forest-labs/flux-3-image-klein"
            | "black-forest-labs/flux-3-image-klein-base"
    ) {
        return Some(crate::model_family::FLUX3.to_owned());
    }
    // Check flux2 before flux: FLUX.2 architecture strings ("flux2", "flux-2",
    // "flux.2", "flux_2") all contain the "flux" substring, so the generic flux
    // match below would otherwise swallow them. FLUX.2 is a distinct family with
    // its own MLX adapter — a FLUX.1 ("flux") LoRA is not interchangeable with it.
    if normalized.contains("flux2")
        || normalized.contains("flux-2")
        || normalized.contains("flux.2")
        || normalized.contains("flux_2")
    {
        return Some(crate::model_family::FLUX2.to_owned());
    }
    if normalized.contains("flux") {
        return Some(crate::model_family::FLUX.to_owned());
    }
    if normalized.contains("zimage") || normalized.contains("z-image") {
        return Some(crate::model_family::Z_IMAGE.to_owned());
    }
    // MOSS-Image (epic 27933): training-base ids `moss_image_base` / `moss_image_sft`, repos
    // `OpenMOSS-Team/MOSS-Image-*`, and the maltrainer module path all carry a `moss[-_]image`
    // token. Never match bare "moss": the MOSS **TTS** checkpoints share the prefix
    // (`moss_ttsd_v05`, `moss_tts_realtime`, `OpenMOSS-Team/MOSS-TTSD`), and claiming one here
    // would hard-route an audio adapter onto an image model. The needles require the `image`
    // half, and the leading token boundary ([`contains_token`], as in the Mage arm) keeps a
    // mid-token tail like `openmossimage` from matching while `openmoss-team/moss-image-base`
    // still resolves across its `/` separator.
    if contains_token(&normalized, "moss-image")
        || contains_token(&normalized, "moss_image")
        || contains_token(&normalized, "mossimage")
    {
        return Some(crate::model_family::MOSS_IMAGE.to_owned());
    }
    // Qwen-Image 2.1 (sc-24156, epic 24107) BEFORE the generic qwen+image arm below, which would
    // otherwise swallow `qwen_image_2_1` / `Qwen-Image-2.1` into the 2512 `qwen-image` family. The
    // two are different DiTs (2.1 is ~7.1B over a Qwen3 tower, 2512 ~20B over Qwen2.5-VL), so an
    // adapter for one never loads on the other (E10): a mislabel here hard-routes a 2.1 LoRA onto
    // the 2512 model and hard-rejects it from its own.
    if is_qwen_image_2_1_metadata(&normalized) {
        return Some(crate::model_family::QWEN_IMAGE_2_1.to_owned());
    }
    if normalized.contains("qwen") && normalized.contains("image") {
        return Some(crate::model_family::QWEN_IMAGE.to_owned());
    }
    if normalized.contains("ltx") {
        return Some(crate::model_family::LTX_VIDEO.to_owned());
    }
    if normalized.contains("wan") {
        return Some(crate::model_family::WAN_VIDEO.to_owned());
    }
    // Check SD3 before sdxl / sd1.5: SD3 / SD3.5 architecture strings
    // ("sd3", "sd-3", "sd3.5", "stable-diffusion-3", "stable-diffusion-3.5")
    // are a distinct dual-stream MMDiT family, not the UNet-based SDXL / SD1.5.
    // None of the SDXL / SD1.5 markers below contain a bare "sd3" or
    // "stable-diffusion-3", so ordering here is safe (sc-7874).
    if normalized.contains("sd3")
        || normalized.contains("sd-3")
        || normalized.contains("sd_3")
        || normalized.contains("stable-diffusion-3")
        || normalized.contains("stable_diffusion_3")
        || normalized.contains("stablediffusion3")
    {
        return Some(crate::model_family::SD3.to_owned());
    }
    if normalized.contains("sdxl") {
        return Some(crate::model_family::SDXL.to_owned());
    }
    if normalized == "sd1" || normalized == "sd1.5" || normalized.contains("stable-diffusion-v1") {
        return Some(crate::model_family::SD1_5.to_owned());
    }
    None
}

/// What an adapter file's `__metadata__` says about itself, beyond its family (sc-14057).
///
/// Every field is optional **on purpose**. A great many third-party adapters ship none of them, and
/// the one thing this type must never do is invent a plausible-looking value: guessing `rank` from
/// `alpha` (or either from a factor shape) would record a number the file never claimed, and a
/// wrong rank is exactly the failure that makes an adapter apply at the wrong strength. Absent
/// stays absent, and callers omit the field rather than defaulting it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AdapterFileMetadata {
    /// Declared network type, lower-cased — `lora` / `lokr` / `loha` / …. The worker's
    /// `classify_adapter` keys the engine's adapter `kind` off the same `networkType` stamp.
    pub network_type: Option<String>,
    /// LoRA/LoKr rank (`r`). `None` when the file does not declare one.
    pub rank: Option<u64>,
    /// LoRA/LoKr alpha. `None` when the file does not declare one — **not** silently equal to
    /// `rank`, which is only the *loader's* last-resort scaling fallback, never a recorded fact.
    pub alpha: Option<f64>,
    /// The Iris TASK the adapter was trained for (`irisTask` stamp: `generation` / `depth` /
    /// `restoration`, sc-25681). The three Iris task backbones share one architecture, so this
    /// stamp is the only witness of which task an adapter belongs to.
    pub iris_task: Option<String>,
    /// The base model id an Iris adapter's `baseModel` stamp names. Read ONLY alongside an
    /// `irisTask` stamp, so no other family's import is described differently than before.
    pub iris_base_model: Option<String>,
    /// Exact Base/SFT parent, from a native MOSS adapter's stamp or an external trainer's
    /// `ss_base_model_version` (epic 27933). Recorded provenance only, never inferred — and no
    /// longer a gate: both MOSS checkpoints accept either parent's adapters.
    pub moss_base_model: Option<String>,
    /// The dataset mode declared by a native Ideogram 4.6 Dev adapter.
    pub ideogram_46_training_mode: Option<String>,
    /// Header-declared training repository (raw `base_model`), never guessed from source.repo.
    pub base_model: Option<String>,
    /// Header-declared training-base commit (raw `base_revision`), not adapter source.revision.
    pub base_revision: Option<String>,
}

impl AdapterFileMetadata {
    pub fn is_empty(&self) -> bool {
        self.network_type.is_none()
            && self.rank.is_none()
            && self.alpha.is_none()
            && self.iris_task.is_none()
            && self.iris_base_model.is_none()
            && self.moss_base_model.is_none()
            && self.ideogram_46_training_mode.is_none()
            && self.base_model.is_none()
            && self.base_revision.is_none()
    }
}

/// Locates the first `.safetensors` under `dir` and answers both questions its header can settle:
/// the detected architecture family, and what the file declares about itself (sc-14057).
///
/// Returns an empty pair — `(None, AdapterFileMetadata::default())` — when the directory holds no
/// safetensors at all, and the structured [`SafetensorsHeaderError`] when a file was found but its
/// header is unreadable, malformed, or fronts a truncated file. Either half of a successful answer
/// may still legitimately be absent: an unrecognized architecture is `None`, and a file with a bare
/// `{"format": "pt"}` block yields an empty [`AdapterFileMetadata`] rather than invented defaults.
///
/// This is the *post-download* counterpart to the API's file-level inspector. The two import routes
/// see the file at different times — a local/uploaded file exists when the job is queued, a
/// repo/URL import only after the transfer lands — so both need the same one-read/two-answers
/// primitive if an adapter is to be described identically whichever way it arrived.
pub fn inspect_adapter_in_dir(
    dir: &Path,
) -> Result<(Option<String>, AdapterFileMetadata), SafetensorsHeaderError> {
    let Some(safetensors_path) = first_safetensors_path(dir) else {
        return Ok((None, AdapterFileMetadata::default()));
    };
    let header = read_safetensors_header(&safetensors_path)?;
    Ok((detect_lora_family(&header), read_adapter_metadata(&header)))
}

/// The single writer for the adapter-declared fields on an imported LoRA's manifest entry
/// (sc-14057): `networkType`, `rank`, `alpha`.
///
/// One function so the local-file route (which records these at queue time, from the source file)
/// and the repo/URL route (which can only record them once the worker has downloaded the file)
/// produce the *same shape* for the same adapter. Two identical adapters differing only in how they
/// were ingested previously ended up with different manifest entries.
///
/// Semantics, deliberately:
/// - **Only declared fields are written.** An adapter that states no `alpha` records none; it does
///   not inherit `rank`. `alpha = rank` is the loader's last-resort scaling fallback, never a fact
///   about the file, and recording it would let a fallback masquerade as a stated value.
/// - **Existing values win** (`or_insert`, matching the family reconcile at the same call site). A
///   value already on the entry came from the API pre-flight or an explicit caller, and a
///   post-download re-read must not silently rewrite it. The localized FLUX3 checkpoint identity
///   exception below instead records the actual header, never a dialog's model-id guess.
pub fn apply_adapter_metadata_to_manifest_entry(
    entry: &mut Map<String, Value>,
    metadata: &AdapterFileMetadata,
) {
    if let Some(network_type) = &metadata.network_type {
        entry
            .entry("networkType")
            .or_insert_with(|| Value::String(network_type.clone()));
    }
    if let Some(rank) = metadata.rank {
        entry.entry("rank").or_insert_with(|| json!(rank));
    }
    if let Some(alpha) = metadata.alpha {
        entry.entry("alpha").or_insert_with(|| json!(alpha));
    }
    if let Some(base_model) = &metadata.base_model {
        entry
            .entry("baseModel")
            .or_insert_with(|| Value::String(base_model.clone()));
    }
    if let Some(base_revision) = &metadata.base_revision {
        entry
            .entry("baseRevision")
            .or_insert_with(|| Value::String(base_revision.clone()));
    }
    // FLUX3 records file identity, not the import dialog's model-id selection. File-declared
    // checkpoint fields/algorithm must replace stale caller guesses; legacy families retain the
    // historical or_insert behavior above. Missing file fields cannot inherit a forged identity.
    if metadata.base_model.as_deref().is_some_and(|repo| {
        matches!(
            repo,
            "black-forest-labs/flux-3-image-klein" | "black-forest-labs/flux-3-image-klein-base"
        )
    }) {
        for (key, value) in [
            ("baseModel", metadata.base_model.as_ref()),
            ("baseRevision", metadata.base_revision.as_ref()),
            ("networkType", metadata.network_type.as_ref()),
        ] {
            entry.remove(key);
            if let Some(value) = value {
                entry.insert(key.into(), Value::String(value.clone()));
            }
        }
        entry.remove("rank");
        if let Some(rank) = metadata.rank {
            entry.insert("rank".into(), json!(rank));
        }
        entry.remove("alpha");
        if let Some(alpha) = metadata.alpha {
            entry.insert("alpha".into(), json!(alpha));
        }
    }
    if let Some(mode) = &metadata.ideogram_46_training_mode {
        entry.insert("trainingMode".to_owned(), json!(mode));
    }
    // The Iris task identity (sc-25681): what Image Studio's picker and the API's compatibility
    // gate match against a model's `loraCompatibility.irisTask`.
    if let Some(task) = &metadata.iris_task {
        entry
            .entry("irisTask")
            .or_insert_with(|| Value::String(task.clone()));
    }
    if let Some(base_model) = metadata
        .iris_base_model
        .as_ref()
        .or(metadata.moss_base_model.as_ref())
    {
        entry
            .entry("baseModel")
            .or_insert_with(|| Value::String(base_model.clone()));
    }
}

/// Reads the rank / alpha / network-type an adapter file declares in its safetensors
/// `__metadata__` (sc-14057).
///
/// Three conventions are accepted, in precedence order:
///
/// 1. **SceneWorks' own trainers** — `networkType` / `rank` / `alpha` (the epic-2193 reload
///    contract; `save_lora_peft` and `save_lokr` in the inference workspace write these as
///    *strings*, since the safetensors metadata map is string-valued).
/// 2. **kohya / sd-scripts** — `ss_network_dim` / `ss_network_alpha` / `ss_network_module`.
/// 3. **diffusers `save_lora_adapter` / raw PEFT** — no top-level keys at all; `r` and
///    `lora_alpha` live inside the JSON blob at `lora_adapter_metadata` (sc-5513). Only the global
///    values are read here: PEFT's per-module `rank_pattern` / `alpha_pattern` overrides are a
///    *loader* concern (the inference `LoraAdapterMeta` resolves them per target) and have no
///    single value to record.
///
/// Numbers are accepted as JSON numbers as well as strings, because a non-conforming writer can
/// emit either. A non-positive or unparseable rank is treated as absent — it can only poison a
/// scaling denominator. A zero *alpha* is kept: that is a legitimately scale-0 adapter.
pub fn read_adapter_metadata(header: &Value) -> AdapterFileMetadata {
    let Some(metadata) = header.get("__metadata__").and_then(Value::as_object) else {
        return AdapterFileMetadata::default();
    };
    // The PEFT blob is a JSON *string* under one key; parse it once and treat it as the last
    // fallback for each field.
    let peft_blob: Option<Map<String, Value>> = metadata
        .get("lora_adapter_metadata")
        .and_then(Value::as_str)
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
        .and_then(|value| value.as_object().cloned());
    let lookup = |keys: &[&str]| -> Option<Value> {
        for key in keys {
            if let Some(value) = metadata.get(*key) {
                return Some(value.clone());
            }
        }
        let blob = peft_blob.as_ref()?;
        for key in keys {
            if let Some(value) = blob
                .get(*key)
                .or_else(|| blob.get(&format!("transformer.{key}")))
            {
                return Some(value.clone());
            }
        }
        None
    };

    let mut network_type = lookup(&["networkType", "network_type"])
        .as_ref()
        .and_then(Value::as_str)
        .map(|value| value.trim().to_ascii_lowercase())
        .filter(|value| !value.is_empty())
        .or_else(|| {
            // LyCORIS under kohya sets `ss_network_module: "lycoris.kohya"` — which names no algo —
            // and puts the real one in the `ss_network_args` JSON blob as `algo`.
            let algo = metadata
                .get("ss_network_args")
                .and_then(Value::as_str)
                .and_then(|raw| serde_json::from_str::<Value>(raw).ok())?
                .get("algo")?
                .as_str()?
                .trim()
                .to_ascii_lowercase();
            (!algo.is_empty()).then_some(algo)
        })
        .or_else(|| {
            // Plain kohya records the *module path* (`networks.lora`). Only claim a type when the
            // path names one outright — `lycoris.kohya` names none, and guessing would be worse
            // than leaving it unstated.
            let module = metadata
                .get("ss_network_module")
                .and_then(Value::as_str)?
                .to_ascii_lowercase();
            ["lokr", "loha", "lora"]
                .into_iter()
                .find(|token| module.contains(token))
                .map(str::to_owned)
        });
    let rank = lookup(&["rank", "ss_network_dim", "r"])
        .as_ref()
        .and_then(number_from_metadata)
        .filter(|value| *value > 0.0)
        .map(|value| value as u64);
    let alpha = lookup(&["alpha", "ss_network_alpha", "lora_alpha"])
        .as_ref()
        .and_then(number_from_metadata);
    let stamp = |key: &str| {
        metadata
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    };
    let iris_task = stamp(IRIS_ADAPTER_TASK_KEY);
    let iris_base_model = iris_task.as_ref().and_then(|_| stamp("baseModel"));
    let moss_base_model = (stamp("sceneworks_adapter_format").as_deref()
        == Some("moss_transformer_adapter_v1"))
    .then(|| stamp("baseModel"))
    .flatten()
    .or_else(|| {
        // External MOSS trainers (maltrainer, kohya convention) carry no SceneWorks stamp but
        // name the trained checkpoint in `ss_base_model_version` (epic 27933). Only the two real
        // checkpoint ids are recorded; any other value stays absent rather than inventing a base.
        stamp("ss_base_model_version")
            .filter(|base| matches!(base.as_str(), "moss_image_base" | "moss_image_sft"))
    });
    // Localize the new identity projection to the two frozen FLUX3 checkpoints. Other families
    // historically use baseModel for application model ids, so do not rewrite their imports.
    let base_model = stamp("base_model").filter(|repo| {
        matches!(
            repo.as_str(),
            "black-forest-labs/flux-3-image-klein" | "black-forest-labs/flux-3-image-klein-base"
        )
    });
    let base_revision = base_model.as_ref().and_then(|_| stamp("base_revision"));
    // FLUX3's exact tensor format proves LoRA even when PEFT omits a networkType stamp.
    // This is not a rank/alpha default, nor a generic guess for other families.
    if network_type.is_none()
        && base_model.as_deref().is_some_and(|repo| {
            matches!(
                repo,
                "black-forest-labs/flux-3-image-klein"
                    | "black-forest-labs/flux-3-image-klein-base"
            )
        })
    {
        let keys = header
            .as_object()
            .map(|object| {
                object
                    .keys()
                    .filter(|key| key.as_str() != "__metadata__")
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if !keys.is_empty()
            && keys
                .iter()
                .all(|key| key.ends_with(".lora_A.weight") || key.ends_with(".lora_B.weight"))
        {
            network_type = Some("lora".into());
        }
    }
    let ideogram_46_training_mode = if detect_metadata_family(header)
        .is_some_and(|stamp| stamp.family == crate::model_family::IDEOGRAM_4_6_DEV)
    {
        stamp("trainingMode").filter(|mode| matches!(mode.as_str(), "captioned" | "edit"))
    } else {
        None
    };
    AdapterFileMetadata {
        moss_base_model,
        ideogram_46_training_mode,
        network_type,
        rank,
        alpha,
        iris_task,
        iris_base_model,
        base_model,
        base_revision,
    }
}

// Mirrors inference gen_core_flux3::adapters semantic admission without linking an engine
// into rust-api. Native/PEFT alpha conventions are accepted only when mutually consistent.
fn flux3_metadata_error(detail: impl std::fmt::Display) -> String {
    detail.to_string()
}

fn flux3_plain_metadata(meta: &serde_json::Value) -> Result<(f64, Vec<usize>), String> {
    let peft = meta
        .get("lora_adapter_metadata")
        .map(|raw| {
            let text = raw
                .as_str()
                .ok_or_else(|| flux3_metadata_error("lora_adapter_metadata must be a JSON string"))?;
            let value: serde_json::Value = serde_json::from_str(text)
                .map_err(|e| flux3_metadata_error(format!("invalid lora_adapter_metadata: {e}")))?;
            let object = value
                .as_object()
                .ok_or_else(|| flux3_metadata_error("lora_adapter_metadata must contain an object"))?;
            // Pinned diffusers 7ecb1e1 `_save_lora_weights` packs the transformer's PEFT config
            // with `_pack_dict_with_prefix(metadata, "transformer")` (lora_base.py:327,1105) and
            // its loader strips exactly that prefix (peft.py:212). Normalize ONLY that prefix;
            // another component's keys (text_encoder.* etc.) cannot describe this DiT adapter.
            let mut normalized = serde_json::Map::new();
            for (key, field) in object {
                let bare = key.strip_prefix("transformer.").unwrap_or(key);
                if bare.contains('.') || bare.is_empty() {
                    return Err(flux3_metadata_error(format!(
                        "lora_adapter_metadata key {key:?} is not a transformer PEFT field; only the diffusers `transformer.` prefix is supported"
                    )));
                }
                if let Some(previous) = normalized.insert(bare.to_owned(), field.clone()) {
                    if &previous != field {
                        return Err(flux3_metadata_error(format!(
                            "lora_adapter_metadata declares {bare:?} twice with different values"
                        )));
                    }
                }
            }
            Ok(serde_json::Value::Object(normalized))
        })
        .transpose()?;
    let mut alpha: Option<f64> = None;
    let mut ranks = Vec::new();
    for section in std::iter::once(meta).chain(peft.iter()) {
        for key in ["networkType", "network_type", "peft_type"] {
            if let Some(kind) = section.get(key) {
                if !kind
                    .as_str()
                    .is_some_and(|kind| kind.eq_ignore_ascii_case("lora"))
                {
                    return Err(flux3_metadata_error(format!(
                        "{key} must name plain LoRA, got {kind}"
                    )));
                }
            }
        }
        let args = section
            .get("ss_network_args")
            .map(|raw| {
                let text = raw
                    .as_str()
                    .ok_or_else(|| flux3_metadata_error("ss_network_args must be a JSON string"))?;
                let value = serde_json::from_str::<serde_json::Value>(text)
                    .map_err(|e| flux3_metadata_error(format!("invalid ss_network_args: {e}")))?;
                if !value.is_object() {
                    return Err(flux3_metadata_error(
                        "ss_network_args must contain an object",
                    ));
                }
                Ok(value)
            })
            .transpose()?;
        let algo = args
            .as_ref()
            .and_then(|args| args.get("algo"))
            .and_then(serde_json::Value::as_str);
        if algo.is_some_and(|algo| !algo.eq_ignore_ascii_case("lora")) {
            return Err(flux3_metadata_error(
                "ss_network_args.algo must name plain LoRA",
            ));
        }
        if let Some(module) = section.get("ss_network_module") {
            let plain = module.as_str().is_some_and(|module| {
                matches!(module, "lora" | "networks.lora")
                    || (module == "lycoris.kohya"
                        && algo.is_some_and(|algo| algo.eq_ignore_ascii_case("lora")))
            });
            if !plain {
                return Err(flux3_metadata_error(
                    "ss_network_module does not identify plain LoRA",
                ));
            }
        }
        for key in ["use_rslora", "use_dora", "fan_in_fan_out"] {
            if let Some(value) = section.get(key) {
                let enabled = value.as_bool().or_else(|| {
                    match value.as_str()?.trim().to_ascii_lowercase().as_str() {
                        "false" => Some(false),
                        "true" => Some(true),
                        _ => None,
                    }
                });
                if enabled != Some(false) {
                    return Err(flux3_metadata_error(format!(
                        "{key} is not supported; export plain additive LoRA"
                    )));
                }
            }
        }
        for key in ["rank_pattern", "alpha_pattern"] {
            if let Some(value) = section.get(key) {
                let value = if let Some(text) = value.as_str() {
                    serde_json::from_str(text)
                        .map_err(|e| flux3_metadata_error(format!("invalid {key}: {e}")))?
                } else {
                    value.clone()
                };
                if !value.is_null() && !value.as_object().is_some_and(|object| object.is_empty()) {
                    return Err(flux3_metadata_error(format!("per-target {key} is not supported; export a resolved global alpha/rank adapter")));
                }
            }
        }
        for key in ["lora_alpha", "alpha", "ss_network_alpha"] {
            if let Some(value) = section.get(key) {
                let value = value
                    .as_f64()
                    .or_else(|| value.as_str()?.trim().parse::<f64>().ok())
                    .ok_or_else(|| flux3_metadata_error(format!("{key} must be numeric")))?;
                if !value.is_finite() || value <= 0.0 || alpha.is_some_and(|alpha| alpha != value) {
                    return Err(flux3_metadata_error(format!(
                        "{key} must be finite, positive and consistent with every declared alpha"
                    )));
                }
                alpha = Some(value);
            }
        }
        for key in ["rank", "r", "ss_network_dim"] {
            if let Some(value) = section.get(key) {
                let rank = value
                    .as_u64()
                    .and_then(|rank| usize::try_from(rank).ok())
                    .or_else(|| value.as_str()?.trim().parse::<usize>().ok())
                    .filter(|rank| *rank > 0)
                    .ok_or_else(|| {
                        flux3_metadata_error(format!("{key} must be a positive integer"))
                    })?;
                ranks.push(rank);
            }
        }
    }
    Ok((
        alpha.ok_or_else(|| {
            flux3_metadata_error(
                "explicit alpha/lora_alpha (native or PEFT metadata) is required; no rank fallback",
            )
        })?,
        ranks,
    ))
}

/// FLUX3 product-side header preflight. The API deliberately has no native engine dependency;
/// this mirrors the pinned 45e57c9 architecture and diffusers7ecb1e1 key mapping. The native loader
/// repeats admission against its actual config. Caller/catalog adapter identity is never authority.
pub fn flux3_adapter_refusal(
    _model: &Value,
    model_id: &str,
    lora_id: &str,
    _lora: &Value,
    header: Option<&Value>,
) -> Option<String> {
    let (repo, revision) = match model_id {
        "flux3_klein" => (
            "black-forest-labs/flux-3-image-klein",
            "8454017f9ebaada30c998fccd9f67a80c7580f68",
        ),
        "flux3_klein_base" => (
            "black-forest-labs/flux-3-image-klein-base",
            "1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4",
        ),
        _ => return None,
    };
    let refuse = |detail: String| {
        Some(format!(
            "LoRA {lora_id} is incompatible with {model_id}: {detail}"
        ))
    };
    let Some(header) = header.and_then(Value::as_object) else {
        return refuse(
            "readable safetensors header required; re-import the exact adapter file".into(),
        );
    };
    let metadata = header.get("__metadata__");
    for (key, expected) in [("base_model", repo), ("base_revision", revision)] {
        if metadata
            .and_then(|meta| meta.get(key))
            .and_then(Value::as_str)
            != Some(expected)
        {
            return refuse(format!("header {key} must be {expected}; re-export identity metadata for the actual training base"));
        }
    }
    let (_, declared_ranks) = match flux3_plain_metadata(metadata.unwrap_or(&Value::Null)) {
        Ok(metadata) => metadata,
        Err(message) => return refuse(message),
    };
    let value = Value::Object(header.clone());
    if read_adapter_metadata(&value)
        .network_type
        .as_deref()
        .is_some_and(|kind| kind != "lora")
    {
        return refuse(
            "only LoRA A/B bottleneck adapters are supported; LoKr/LoHa are not compatible".into(),
        );
    }
    let mut pairs = std::collections::BTreeMap::<String, (Option<&Value>, Option<&Value>)>::new();
    for (key, tensor) in header
        .iter()
        .filter(|(key, _)| key.as_str() != "__metadata__")
    {
        let (stem, down) = if let Some(stem) = key.strip_suffix(".lora_A.weight") {
            (stem, true)
        } else if let Some(stem) = key.strip_suffix(".lora_B.weight") {
            (stem, false)
        } else {
            return refuse(format!(
                "unrecognized tensor {key}; expected complete lora_A.weight/lora_B.weight pairs"
            ));
        };
        let pair = pairs.entry(stem.to_owned()).or_default();
        if down {
            pair.0 = Some(tensor);
        } else {
            pair.1 = Some(tensor);
        }
    }
    if pairs.is_empty() {
        return refuse("adapter contains no LoRA projections".into());
    }
    let mut seen = std::collections::BTreeSet::new();
    for (stem, (down, up)) in pairs {
        let Some((target, output, input)) = flux3_projection_shape(&stem) else {
            return refuse(format!("unsupported target/key mapping {stem}; export pinned FLUX3 native or diffusers attention/MLP projections"));
        };
        if !seen.insert(target) {
            return refuse(format!("duplicate mapped projection {stem}"));
        }
        let shape = |tensor: Option<&Value>| -> Option<Vec<u64>> {
            let tensor = tensor?;
            if !matches!(
                tensor.get("dtype").and_then(Value::as_str),
                Some("F32" | "F16" | "BF16")
            ) {
                return None;
            }
            tensor
                .get("shape")?
                .as_array()?
                .iter()
                .map(Value::as_u64)
                .collect()
        };
        let Some(a) = shape(down) else {
            return refuse(format!(
                "{stem}: missing or invalid floating-point A matrix"
            ));
        };
        let Some(b) = shape(up) else {
            return refuse(format!(
                "{stem}: missing or invalid floating-point B matrix"
            ));
        };
        if a.len() != 2 || b.len() != 2 || a[0] == 0 || a[1] != input || b != [output, a[0]] {
            return refuse(format!("{stem}: incompatible rank/shape A{a:?}, B{b:?}; expected [rank,{input}] and [{output},rank]"));
        }
        if declared_ranks.iter().any(|rank| *rank as u64 != a[0]) {
            return refuse(format!(
                "{stem}: every declared rank must match actual tensor rank {}",
                a[0]
            ));
        }
    }
    None
}

fn flux3_projection_shape(stem: &str) -> Option<(String, u64, u64)> {
    let stem = stem.strip_prefix("transformer.").unwrap_or(stem);
    let stem = stem.strip_prefix("diffusion_model.").unwrap_or(stem);
    let (parent, leaf) = if let Some(rest) = stem
        .strip_prefix("mode_blocks.")
        .or_else(|| stem.strip_prefix("content_mode_blocks."))
    {
        let mut parts = rest.splitn(3, '.');
        let mode = parts.next()?;
        let index = parts.next()?.parse::<usize>().ok()?;
        if !["image", "image_cond"].contains(&mode) || index >= 5 {
            return None;
        }
        (format!("content_mode_blocks.{mode}.{index}"), parts.next()?)
    } else if let Some(rest) = stem.strip_prefix("txt_mode_blocks.") {
        let (index, leaf) = rest.split_once('.')?;
        let index = index.parse::<usize>().ok()?;
        if index >= 5 {
            return None;
        }
        (format!("txt_mode_blocks.{index}"), leaf)
    } else {
        let rest = stem
            .strip_prefix("single_transformer_blocks.")
            .or_else(|| stem.strip_prefix("single_blocks."))?;
        let (index, leaf) = rest.split_once('.')?;
        let index = index.parse::<usize>().ok()?;
        if index >= 28 {
            return None;
        }
        (format!("single_blocks.{index}"), leaf)
    };
    let (leaf, output, input) = match leaf {
        "q_proj" | "attn.to_q" => ("q_proj", 3072, 3072),
        "k_proj" | "attn.to_k" => ("k_proj", 3072, 3072),
        "v_proj" | "attn.to_v" => ("v_proj", 3072, 3072),
        "attn_out" | "attn.to_out.0" => ("attn_out", 3072, 3072),
        "mlp_in" | "ff.linear_in" => ("mlp_in", 18432, 3072),
        "mlp_out" | "ff.linear_out" => ("mlp_out", 3072, 9216),
        _ => return None,
    };
    Some((format!("{parent}.{leaf}"), output, input))
}

/// Adapter `__metadata__` key naming the Iris task an adapter was trained for (gen-core's
/// `iris::ADAPTER_TASK_KEY`; the engine requires it, sc-25681).
pub const IRIS_ADAPTER_TASK_KEY: &str = "irisTask";
/// The Iris family token (gen-core's `iris::FAMILY`).
pub const IRIS_FAMILY: &str = "iris";

/// The Iris task a model's catalog row accepts adapters for (`loraCompatibility.irisTask`), or
/// `None` for every non-Iris model.
pub fn model_iris_task(model: &Value) -> Option<&str> {
    model
        .get("loraCompatibility")
        .and_then(|compat| compat.get(IRIS_ADAPTER_TASK_KEY))
        .and_then(Value::as_str)
}

/// Refuse an adapter that is not an Iris adapter for `model`'s task, or `None` when compatible /
/// when `model` declares no Iris task. Mirrors the engine's `iris::check_adapter_identity`, so a
/// mismatch is a typed 400 at enqueue rather than a load failure:
///
/// * the catalog entry must record the adapter's `irisTask` (written at import from the file's
///   stamp) and it must equal the model's task — an UNSTAMPED adapter is refused, because the task
///   backbones share one architecture and an unstamped file cannot be matched to a task;
/// * a recorded `baseModel` must name `model_id`;
/// * when the file's header is readable, its own `family` / `irisTask` / `baseModel` stamps are
///   checked the same way (the catalog entry is not trusted alone).
pub fn iris_adapter_refusal(
    model: &Value,
    model_id: &str,
    lora_id: &str,
    lora: &Value,
    header: Option<&Value>,
) -> Option<String> {
    let task = model_iris_task(model)?;
    let unstamped = || {
        format!(
            "LoRA {lora_id} carries no Iris task stamp, so it cannot be matched to {model_id}'s {task} backbone (the Iris task backbones share one architecture). Re-stamp the file with `family=iris` and `irisTask={task}` metadata and re-import it."
        )
    };
    match lora.get(IRIS_ADAPTER_TASK_KEY).and_then(Value::as_str) {
        Some(recorded) if recorded == task => {}
        Some(other) => {
            return Some(format!(
                "LoRA {lora_id} was trained for the Iris {other} task, not {model_id}'s {task} task"
            ))
        }
        None => return Some(unstamped()),
    }
    if let Some(base) = lora_base_model(lora) {
        if base != model_id {
            return Some(format!(
                "LoRA {lora_id} was trained on base model {base}, not {model_id}"
            ));
        }
    }
    if let Some(metadata) = header.and_then(|header| header.get("__metadata__")) {
        let read = |key: &str| metadata.get(key).and_then(Value::as_str).map(str::trim);
        match read("family") {
            Some(IRIS_FAMILY) => {}
            Some(other) => {
                return Some(format!(
                    "LoRA {lora_id}'s file is stamped for the {other} family, not {IRIS_FAMILY}"
                ))
            }
            None => return Some(unstamped()),
        }
        match read(IRIS_ADAPTER_TASK_KEY) {
            Some(file_task) if file_task == task => {}
            Some(other) => {
                return Some(format!(
                    "LoRA {lora_id}'s file is stamped for the Iris {other} task, not {model_id}'s {task} task"
                ))
            }
            None => return Some(unstamped()),
        }
        if let Some(base) = read("baseModel") {
            if base != model_id {
                return Some(format!(
                    "LoRA {lora_id}'s file is stamped for base model {base}, not {model_id}"
                ));
            }
        }
    }
    None
}

/// A safetensors `__metadata__` value as a number: the map is string-valued by spec (our trainers
/// write `"16"`), but PEFT's embedded JSON blob carries real numbers.
fn number_from_metadata(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.trim().parse::<f64>().ok(),
        _ => None,
    }
    .filter(|value| value.is_finite())
}

/// The safetensors header is a JSON object whose top-level keys are tensor
/// names plus a special `__metadata__` entry. Returns the tensor names only.
fn collect_tensor_keys(header: &Value) -> Vec<String> {
    let Some(object) = header.as_object() else {
        return Vec::new();
    };
    object
        .keys()
        .filter(|key| key.as_str() != "__metadata__")
        .cloned()
        .collect()
}

// ---------------------------------------------------------------------------
// LoRA family-compatibility validation (epic 3018, sc-3027).
//
// Ported from the Python worker's `lora_adapters.py`
// (validate_lora_compatibility / accepted_lora_families / lora_families /
// lora_base_model) so the Rust GPU worker rejects an incompatible LoRA *before*
// a job runs, with the same message, instead of failing deep in the engine's
// strict adapter loader. Pure (no I/O): it reads the LoRA spec's *declared*
// families, exactly like the Python pre-flight.
// ---------------------------------------------------------------------------

/// Maximum LoRAs per job (matches the worker's `MAX_JOB_LORAS` / Python
/// `normalize_lora_specs`).
pub use sceneworks_options::MAX_JOB_LORAS;

/// Architecture families a model can load LoRAs from *in addition to* its own
/// (Python `EXTRA_COMPATIBLE_LORA_FAMILIES`). Chroma is FLUX.1-derived and shares
/// Flux's block layout, so Flux LoRAs load on Chroma (one-directional). FLUX.2
/// [klein]'s model family is `flux2-klein` but klein LoRAs are detected/declared
/// as `flux2`, so a klein model must accept `flux2` LoRAs. FLUX.2-dev's family is
/// `flux2-dev` (a separate model — Mistral3 TE + 48/48 DiT) but it shares the FLUX.2
/// transformer layout, so dev LoRAs are likewise detected/declared as `flux2` (epic 5914;
/// dev LoRA application is validated in sc-5920). Krea Realtime 14B's model family is
/// `krea-realtime`, but its checkpoint IS Wan 2.1 T2V 14B weight-for-weight — same 40 blocks, same
/// `blocks.{i}.self_attn.{q,k,v,o}` / `ffn` target names — so Wan-family LoRAs install on it
/// (sc-15015 wired the dense forward-time residual path in `mlx-gen-krea-realtime`, and it is
/// tier-agnostic over the packed Q4/Q8 bases). Declaring it HERE rather than putting `wan-video` in
/// the model's own `loraCompatibility.families` is deliberate: family membership is read by every
/// other family-keyed gate too (training bases, repo/tier resolution), and Krea Realtime is not a
/// Wan model for any of those. The relation is one-directional in the usual way — a Wan LoRA loads
/// on Krea Realtime, and a Krea-Realtime checkpoint detected by tensor keys reports the base
/// `wan-video` (there is no krea-specific signature), which is exactly what
/// [`detected_base_architecture_satisfies_declared`] needs; a Krea-Realtime LoRA is not thereby
/// declared loadable on a Wan model.
fn extra_compatible_lora_families(normalized_family: &str) -> &'static [&'static str] {
    match normalized_family {
        "chroma" => &["flux"],
        "flux2-klein" | "flux2-dev" => &["flux2"],
        "krea-realtime" => &["wan-video"],
        // SCAIL-2's DiT is Wan2.1-I2V-14B-derived and ships the raw I2V module names — the same
        // `blocks.{i}.self_attn.{q,k,v,o}` / `ffn` / qk-norm targets — so a Wan2.1-I2V LoRA's tensor
        // keys resolve against it. That is not incidental: the bundled `scail2_lightning` speed
        // toggle IS a lightx2v Wan2.1-I2V step-distill LoRA, applied cross-architecture on purpose
        // (the engine merges every compatible target and deliberately skips the one that differs,
        // the in_dim-36 `patch_embedding` vs SCAIL-2's in_dim 20). Because the file is a genuine Wan
        // LoRA, `detect_lora_family` reports `wan-video` — correctly — so without this entry the
        // job-creation gate rejects the very transplant the engine exists to perform (sc-18200).
        // Declared HERE rather than as `wan-video` in the model's own `loraCompatibility.families`
        // for the same reason as krea-realtime above: family membership is read by every other
        // family-keyed gate too (tier/repo resolution, adapter routing, training bases), and SCAIL-2
        // is not a Wan model for any of those. One-directional as usual — a Wan LoRA loads on
        // SCAIL-2; a SCAIL-2 LoRA is not thereby declared loadable on a Wan model.
        "scail2" => &["wan-video"],
        _ => &[],
    }
}

// Preserve the established compatibility spelling after resolving shared catalog aliases.
fn normalize_lora_compatibility_family(family: &str) -> String {
    normalize_model_family(&canonical_lora_family(family))
}

/// The set of LoRA families a model of `model_family` can load (normalized; the
/// model's own family plus its extra-compatible families). Empty when the family
/// is unknown — callers treat that as "skip validation".
pub fn accepted_lora_families(model_family: &str) -> Vec<String> {
    let normalized = normalize_lora_compatibility_family(model_family);
    if normalized.is_empty() {
        return Vec::new();
    }
    let mut families = vec![normalized.clone()];
    families.extend(
        extra_compatible_lora_families(&normalized)
            .iter()
            .map(|family| (*family).to_owned()),
    );
    families
}

/// Declared model families using the catalog's established precedence (including explicit empty
/// lists), canonical spelling and stable order. Works on builtin, custom and imported rows alike.
pub fn declared_model_lora_families(model: &Map<String, Value>) -> Vec<String> {
    let values = ["families", "compatibleFamilies", "modelFamilies"]
        .iter()
        .find_map(|key| model.get(*key).filter(|value| !value.is_null()))
        .or_else(|| {
            model
                .get("loraCompatibility")?
                .get("families")
                .filter(|value| !value.is_null())
        })
        .or_else(|| model.get("family").filter(|value| !value.is_null()));
    let mut families: Vec<String> = match values {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(canonical_lora_family)
            .collect(),
        Some(Value::String(family)) => vec![canonical_lora_family(family)],
        _ => Vec::new(),
    };
    families.sort();
    families.dedup();
    families
}

/// The same accepted-family gate for enqueue and film planning. Architecture extras are
/// one-directional; an accepted base family never changes the model's own identity.
pub fn accepted_model_lora_families(model: &Map<String, Value>) -> Vec<String> {
    let mut accepted = Vec::new();
    for declared in declared_model_lora_families(model) {
        for family in accepted_lora_families(&declared) {
            let family = canonical_lora_family(&family);
            if !accepted.contains(&family) {
                accepted.push(family);
            }
        }
    }
    accepted
}

/// The LoRA's declared compatible families (normalized, de-duplicated, sorted),
/// from the first present of `families` / `compatibleFamilies` / `modelFamilies`
/// / `compatibility.families` / `[family]`. Empty when the spec declares none
/// (an unstamped LoRA the user vouches for — never rejected on family grounds).
pub fn lora_declared_families(lora: &Value) -> Vec<String> {
    let compatibility = lora.get("compatibility").and_then(Value::as_object);
    let raw = ["families", "compatibleFamilies", "modelFamilies"]
        .into_iter()
        .find_map(|key| lora.get(key).and_then(Value::as_array).cloned())
        .or_else(|| {
            compatibility
                .and_then(|compat| compat.get("families").and_then(Value::as_array).cloned())
        })
        .or_else(|| {
            lora.get("family")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
                .map(|value| vec![Value::String(value.to_owned())])
        })
        .unwrap_or_default();
    let mut families: Vec<String> = raw
        .iter()
        .filter_map(Value::as_str)
        .map(normalize_lora_compatibility_family)
        .filter(|family| !family.is_empty())
        .collect();
    families.sort();
    families.dedup();
    families
}

/// The specific base model a LoRA records (e.g. `wan_2_2`, `wan_2_2_t2v_14b`), or
/// `None`. Used by the base-model gate for families where a matching family alone
/// is not enough (Python `lora_base_model`).
pub fn lora_base_model(lora: &Value) -> Option<String> {
    lora.get("baseModel")
        .or_else(|| lora.get("base_model"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn lora_declared_model_ids(lora: &Value) -> Vec<&str> {
    ["modelIds", "model_ids"]
        .into_iter()
        .find_map(|key| {
            let ids: Vec<&str> = lora
                .get(key)?
                .as_array()?
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .collect();
            (!ids.is_empty()).then_some(ids)
        })
        .unwrap_or_default()
}

/// Families that share an architecture family but NOT a LoRA-compatible
/// architecture, so the trained base model must also match (Python
/// `_BASE_MODEL_GATED_FAMILIES`). Wan: `wan_2_2` (5B) and `wan_2_2_*_14b` (A14B)
/// are both `wan-video` but cross-applying a LoRA garbles output. LTX-2.3 and LTX-2.5 share the
/// `ltx-video` family while their adapter contracts differ (2.5 has no FF bias targets and uses a
/// strict rank/alpha metadata contract), so a trained output must stay on its recorded generation.
///
/// `moss-image` is deliberately NOT here (epic 27933, 2026-10-29): MOSS Base and SFT share one
/// transformer architecture and accept each other's adapters, so a recorded base is provenance,
/// never a gate — family matching alone decides.
fn is_base_model_gated_family(family: &str) -> bool {
    matches!(family, "wan-video" | "ltx-video")
}

fn same_ltx_generation(
    model_id: &str,
    base: &str,
    model: Option<&Map<String, Value>>,
    base_model: Option<&Map<String, Value>>,
) -> bool {
    let generation = crate::model_facts::lora_generation(model_id, model);
    generation.is_some() && generation == crate::model_facts::lora_generation(base, base_model)
}

/// Whether the resolved backbone is 14B-class. Known models declare the class in their manifest;
/// only unregistered legacy/custom IDs retain the prior suffix convention.
fn is_wan_14b_class_id(id: &str, supplied: Option<&Map<String, Value>>) -> bool {
    if let Some(value) = crate::model_facts::lora_fact(id, supplied, "sizeClass") {
        return value.as_str() == Some("14b");
    }
    // A known builtin never infers missing class metadata from its ID. Unknown legacy/custom
    // rows preserve the prior suffix convention when they carry no authoritative class fact.
    crate::builtin_manifests::builtin_model_entry(id).is_none()
        && normalize_model_family(id).ends_with("-14b")
}

/// Whether a recorded base uses the Wan I2V adapter layout. Host backbone conditioning and
/// adapter lineage are separate: SCAIL-2 accepts Wan I2V adapters but is not itself a Wan adapter.
fn is_wan_i2v_id(id: &str, supplied: Option<&Map<String, Value>>) -> bool {
    if let Some(value) = crate::model_facts::lora_fact(id, supplied, "imageConditionedBackbone") {
        // The base stamp's I2V split applies to Wan adapters. SCAIL-2's own adapter lineage
        // remains distinct even though its host backbone accepts Wan-I2V adapters.
        let base = crate::model_facts::entry(id, supplied);
        let wan_adapter = base
            .and_then(crate::model_facts::adapter)
            .is_none_or(|adapter| adapter == "wan_video");
        return value.as_bool() == Some(true) && wan_adapter;
    }
    crate::builtin_manifests::builtin_model_entry(id).is_none()
        && normalize_model_family(id)
            .split('-')
            .any(|segment| segment == "i2v")
}

/// Whether a LoRA recording trained base model `base` may load on `model_id`, for a model whose own
/// declared family is `model_family`. This is the base-model half of the compatibility gate; the
/// family half is [`accepted_lora_families`].
///
/// **Exact id equality is the ordinary answer** and the only one for a genuine Wan model: `wan_2_2`
/// (TI2V-5B) and the `*_14b` entries both declare `wan-video`, and cross-applying a LoRA between
/// them garbles the output, so a LoRA that records its base pins to that base.
///
/// The second arm exists because of the extra-compatible relation (sc-15017). Krea Realtime 14B
/// declares its OWN `krea-realtime` family and accepts `wan-video` LoRAs because its DiT is Wan 2.1
/// T2V 14B weight-for-weight — but a Wan LoRA's recorded base is a Wan id, so it can NEVER equal
/// `krea_realtime_14b`. Under exact equality alone, every base-model-stamped Wan LoRA would be
/// refused on Krea and the relation would be dead on arrival for exactly the LoRAs the app itself
/// stamps at import. So for a model that accepts `wan-video` through the registry, the gate is
/// preserved rather than dropped, on TWO axes:
///
/// * the **size class** (`is_wan_14b_class_id`) — the 5B-vs-14B split the gate was written for;
/// * the **conditioning class** (`is_wan_i2v_id`) — an I2V base is refused, because Krea Realtime is
///   a text-to-video backbone and `wan_2_2_i2v_14b` is already refused on the sibling
///   `wan_2_2_t2v_14b` by exact equality. Without this the arm would be the one place in the product
///   where an I2V stamp is admitted onto a T2V model, and the mismatch would surface as a hard
///   engine error after a multi-GB tier fetch rather than a 400 at submit.
///
/// A LoRA that records NO base model is not this function's concern — the callers fall back to
/// family gating for those, exactly as before.
pub fn base_model_satisfies_gate(model_family: &str, model_id: &str, base: &str) -> bool {
    base_model_satisfies_gate_with_manifest(model_family, model_id, base, None, None)
}

/// Resolve generation, size and conditioning from authoritative catalog rows when available.
/// ID-only callers use builtin facts; unknown custom IDs retain the qualified legacy convention.
pub fn base_model_satisfies_gate_with_manifest(
    model_family: &str,
    model_id: &str,
    base: &str,
    model: Option<&Map<String, Value>>,
    base_model: Option<&Map<String, Value>>,
) -> bool {
    if base == model_id {
        return true;
    }
    let normalized_family = normalize_model_family(model_family);
    if normalized_family == "ltx-video" {
        return same_ltx_generation(model_id, base, model, base_model);
    }
    extra_compatible_lora_families(&normalized_family).contains(&"wan-video")
        && is_wan_14b_class_id(model_id, model)
        && is_wan_14b_class_id(base, base_model)
        && (extra_compatible_backbone_is_image_conditioned(model_id, &normalized_family, model)
            || !is_wan_i2v_id(base, base_model))
}

/// Whether a model riding the `wan-video` extra-compatible arm has an **image-conditioned** (I2V)
/// backbone, i.e. one that actually carries the `cross_attn.k_img`/`v_img` projections an I2V LoRA
/// targets.
///
/// This exists because the I2V exclusion in [`base_model_satisfies_gate`] is not a property of Wan
/// LoRAs — it is a property of the *host*. sc-15017 introduced it for Krea Realtime, whose DiT is Wan
/// 2.1 **T2V** 14B: it has no `k_img`/`v_img` at any width, so an I2V-stamped LoRA cannot apply and
/// the exclusion is right. Applying that same rule to every extra-compatible family inverts it for an
/// image-conditioned host — SCAIL-2's DiT IS Wan2.1-**I2V**-14B-derived and does carry `k_img`/`v_img`
/// (they are adaptable targets, and the bundled `scail2_lightning` adapter patches them), so an I2V
/// base is the *exact* architectural match while a T2V base is the lossy one. Without this split,
/// forward-porting sc-18200 to a tree containing sc-15017 would refuse precisely the right LoRAs on
/// SCAIL-2 and admit the weaker ones (sc-18200 forward-port).
///
/// Both size classes still gate: `is_wan_14b_class_id` keeps the 5B TI2V base out either way, which
/// is the split the base-model gate was written for.
fn extra_compatible_backbone_is_image_conditioned(
    model_id: &str,
    normalized_family: &str,
    supplied: Option<&Map<String, Value>>,
) -> bool {
    if let Some(value) =
        crate::model_facts::lora_fact(model_id, supplied, "imageConditionedBackbone")
    {
        return value.as_bool() == Some(true);
    }
    if crate::builtin_manifests::builtin_model_entry(model_id).is_some() {
        return false;
    }
    // Preserve the historical family policy for unregistered custom IDs.
    match normalized_family {
        // Wan2.1-I2V-14B-derived: 40 blocks × dim 5120 with the I2V cross-attention stack intact.
        "scail2" => true,
        // Wan 2.1 T2V 14B weight-for-weight — no image cross-attention at any width.
        "krea-realtime" => false,
        _ => false,
    }
}

/// A LoRA id for error messages: `id` / `loraId` / `lora_<n>`.
fn lora_display_id(lora: &Value, index: usize) -> String {
    lora.get("id")
        .or_else(|| lora.get("loraId"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("lora_{}", index + 1))
}

/// Validate every LoRA in `loras` against `model_family` before a job runs
/// (Python `validate_lora_compatibility`). Errors on a declared family the model
/// cannot load, or — for a base-model-gated family (Wan or LTX) — a recorded base model
/// that differs from `model_id`. A LoRA that declares no family is skipped (the
/// user vouches for it). Returns the user-facing message as `Err`.
pub(crate) fn retired_lora_identity(lora: &Value) -> Option<String> {
    lora_declared_families(lora)
        .into_iter()
        .chain(lora_base_model(lora))
        .chain(lora_declared_model_ids(lora).into_iter().map(str::to_owned))
        .find(|identity| crate::model_family::retired_image_family(identity).is_some())
}

pub fn validate_lora_compatibility(
    loras: &[Value],
    model_family: Option<&str>,
    adapter_id: &str,
    model_id: Option<&str>,
) -> Result<(), String> {
    validate_lora_compatibility_with_manifest(loras, model_family, adapter_id, model_id, None)
}

/// Manifest-aware variant for resolved API/worker requests. Explicit supplied facts take priority;
/// older rows obtain missing adapter metadata from compatible known identities, never a guessed
/// new capability. Callers without a model carrier can use the ID-only wrapper.
pub fn validate_lora_compatibility_with_manifest(
    loras: &[Value],
    model_family: Option<&str>,
    adapter_id: &str,
    model_id: Option<&str>,
    model: Option<&Map<String, Value>>,
) -> Result<(), String> {
    let normalized_model_family = model_family
        .map(normalize_lora_compatibility_family)
        .unwrap_or_default();
    let accepted = model_family.map(accepted_lora_families).unwrap_or_default();
    if loras.is_empty() {
        return Ok(());
    }
    for (index, lora) in loras.iter().enumerate() {
        let lora_id = lora_display_id(lora, index);
        if let Some(detail) = retired_lora_identity(lora)
            .as_deref()
            .and_then(crate::model_family::retired_image_detail)
        {
            return Err(format!("LoRA {lora_id}: {detail}"));
        }
        let declared_model_ids = lora_declared_model_ids(lora);
        if let Some(model_id) = model_id {
            if !declared_model_ids.is_empty() && !declared_model_ids.contains(&model_id) {
                return Err(format!(
                    "LoRA {lora_id} is declared for model {}, not {model_id}.",
                    declared_model_ids.join(" or ")
                ));
            }
        }
        let families = lora_declared_families(lora);
        if families.is_empty() || accepted.is_empty() {
            continue;
        }
        // Accept when any declared family is one the model can load.
        if !families.iter().any(|family| accepted.contains(family)) {
            return Err(format!(
                "LoRA {lora_id} is not compatible with model family {normalized_model_family} for {adapter_id}."
            ));
        }
        // Base-model gating (Wan 5B vs 14B; LTX-2.3 vs LTX-2.5): a LoRA that records its trained base
        // model only applies to that exact model; one without falls back to family.
        if let Some(model_id) = model_id {
            if families
                .iter()
                .any(|family| is_base_model_gated_family(family))
            {
                let base = lora_base_model(lora);
                if families.iter().any(|family| family == "ltx-video")
                    && crate::model_facts::lora_generation(model_id, model) == Some("2.5")
                    && base.is_none()
                    && declared_model_ids.is_empty()
                {
                    return Err(format!(
                        "LoRA {lora_id} does not record which LTX base model it targets. \
                         LTX-2.5 cannot safely load a family-only adapter; re-import it and choose \
                         LTX-2.5 as the base model."
                    ));
                }
                if let Some(base) = base {
                    let base_manifest = lora
                        .get("baseModelManifestEntry")
                        .and_then(Value::as_object)
                        .filter(|entry| {
                            entry.get("id").and_then(Value::as_str) == Some(base.as_str())
                        });
                    // `base_model_satisfies_gate` keeps the 5B-vs-14B split while letting a
                    // Wan-14B LoRA through on a model that accepts `wan-video` via the registry
                    // (sc-15017) — its base can never equal that model's own id.
                    if !base_model_satisfies_gate_with_manifest(
                        model_family.unwrap_or_default(),
                        model_id,
                        &base,
                        model,
                        base_manifest,
                    ) {
                        let detail = if families.iter().any(|family| family == "ltx-video") {
                            "LTX-2.3 and LTX-2.5 LoRAs are not interchangeable."
                        } else {
                            "Wan 5B and 14B LoRAs are not interchangeable."
                        };
                        return Err(format!(
                            "LoRA {lora_id} was trained for base model {base}, not {model_id}; {detail}"
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn worker_compatibility_canonicalizes_declared_and_model_aliases() {
        for (alias, family, other) in [
            ("qwenimage", "qwen-image", "qwen-image-2-1"),
            ("qwen-image-2.1", "qwen-image-2-1", "qwen-image"),
        ] {
            for key in ["family", "modelFamilies"] {
                let declared = if key == "family" {
                    json!(alias)
                } else {
                    json!([alias])
                };
                let lora = json!({ "id": "installed-alias", key: declared });
                for model in [alias, family] {
                    assert!(
                        validate_lora_compatibility_with_manifest(
                            std::slice::from_ref(&lora),
                            Some(model),
                            "worker",
                            None,
                            None
                        )
                        .is_ok(),
                        "{key}: {alias} must load on {model}"
                    );
                }
                assert!(
                    validate_lora_compatibility_with_manifest(
                        &[lora],
                        Some(other),
                        "worker",
                        None,
                        None
                    )
                    .is_err(),
                    "versioned Qwen families remain distinct"
                );
            }
        }
    }

    #[test]
    fn recorded_base_metadata_precedes_later_family_aliases() {
        for (base, alias, family) in [
            ("black-forest-labs/FLUX.2-klein-9B", "flux", "flux2"),
            ("lodestones/Chroma1-HD", "flux", "chroma"),
            ("Qwen/Qwen-Image-2.1", "qwen_image", "qwen-image-2-1"),
        ] {
            for base_key in ["baseModel", "base_model"] {
                for alias_key in [
                    "ss_base_model_version",
                    "modelspec.architecture",
                    "modelspec.implementation",
                ] {
                    let mut header =
                        header_from_keys(&["transformer_blocks.0.attn.to_q.lora_A.weight"]);
                    header["__metadata__"] = json!({base_key: base, alias_key: alias});
                    assert_eq!(
                        detect_lora_family(&header).as_deref(),
                        Some(family),
                        "{base_key}={base} must precede {alias_key}={alias}"
                    );
                }
            }
        }
        let native = json!({"__metadata__": {
            "family": "flux", "baseModel": "black-forest-labs/FLUX.2-klein-9B"
        }});
        assert_eq!(detect_lora_family(&native).as_deref(), Some("flux"));
        let fallback = json!({"__metadata__": {
            "baseModel": "community/unclassified", "modelspec.architecture": "krea-realtime"
        }});
        assert_eq!(
            detect_lora_family(&fallback).as_deref(),
            Some("krea-realtime")
        );
    }

    #[test]
    fn versioned_qwen_repository_metadata_outweighs_generic_trainer_label() {
        for version in ["Qwen/Qwen-Image-2.1", "qwen_image_2_1"] {
            for key in ["baseModel", "base_model"] {
                let mut header =
                    header_from_keys(&["transformer_blocks.0.attn.to_q.lora_A.weight"]);
                header["__metadata__"] = json!({
                    key: version,
                    "ss_base_model_version": "qwen_image"
                });
                assert_eq!(
                    detect_lora_family(&header).as_deref(),
                    Some("qwen-image-2-1")
                );
            }
        }
    }

    fn header_from_keys(keys: &[&str]) -> Value {
        let mut object = serde_json::Map::new();
        object.insert("__metadata__".to_owned(), json!({"format": "pt"}));
        for key in keys {
            object.insert(
                (*key).to_owned(),
                json!({"dtype": "F16", "shape": [16, 1024], "data_offsets": [0, 32768]}),
            );
        }
        Value::Object(object)
    }

    fn write_safetensors(path: &Path, keys: &[String]) {
        // Emit a minimal valid safetensors layout: 8-byte little-endian header
        // length, then a JSON header whose entries each point at empty tensor
        // slices in the (empty) tensor section. The detector only reads the
        // header, so empty offsets are fine.
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".to_owned(), json!({"format": "pt"}));
        for key in keys {
            header.insert(
                key.clone(),
                json!({"dtype": "F16", "shape": [1], "data_offsets": [0, 0]}),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("serialize header");
        let mut buffer = (header_bytes.len() as u64).to_le_bytes().to_vec();
        buffer.extend_from_slice(&header_bytes);
        std::fs::write(path, buffer).expect("write safetensors");
    }

    fn diffusers_double_stream_keys(prefix: &str, block_count: usize) -> Vec<String> {
        let mut keys = Vec::new();
        for block in 0..block_count {
            for module in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"] {
                keys.push(format!(
                    "{prefix}.transformer_blocks.{block}.{module}.lora_A.weight"
                ));
                keys.push(format!(
                    "{prefix}.transformer_blocks.{block}.{module}.lora_B.weight"
                ));
            }
            for module in ["img_mlp.net.0.proj", "txt_mlp.net.0.proj"] {
                keys.push(format!(
                    "{prefix}.transformer_blocks.{block}.{module}.lora_A.weight"
                ));
                keys.push(format!(
                    "{prefix}.transformer_blocks.{block}.{module}.lora_B.weight"
                ));
            }
            keys.push(format!(
                "{prefix}.transformer_blocks.{block}.attn.add_q_proj.lora_A.weight"
            ));
            keys.push(format!(
                "{prefix}.transformer_blocks.{block}.attn.add_q_proj.lora_B.weight"
            ));
        }
        keys
    }

    /// The exact key space of the four **diffusers** `lightx2v/Minimax-h3-Turbo` files
    /// (sc-18725), transcribed from the published safetensors headers at revision
    /// `5d1d4829fe614c1b93fcfd9cc7718e9ba71f73e1`: 624 tensors = (50 DiT + 2 refiner)
    /// blocks x 6 targets x {lora_A, lora_B}, with PEFT's `.default` adapter-name infix.
    fn minimax_h3_diffusers_keys() -> Vec<String> {
        const TARGETS: [&str; 6] = [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "ff.net.0.proj",
            "ff.net.2",
        ];
        let mut keys = Vec::new();
        for block in 0..50 {
            for target in TARGETS {
                keys.push(format!(
                    "transformer_blocks.{block}.{target}.lora_A.default.weight"
                ));
                keys.push(format!(
                    "transformer_blocks.{block}.{target}.lora_B.default.weight"
                ));
            }
        }
        for block in 0..2 {
            for target in TARGETS {
                keys.push(format!(
                    "token_refiner.refiner_blocks.{block}.{target}.lora_A.default.weight"
                ));
                keys.push(format!(
                    "token_refiner.refiner_blocks.{block}.{target}.lora_B.default.weight"
                ));
            }
        }
        keys
    }

    /// The `_comfyui_` twins' key space from the same repo — a different architecture spelling
    /// (`diffusion_model.blocks.*`, q/k/v fused into `attn.qkv_proj`, SwiGLU halves swapped in
    /// `mlp.fc1`) which the inference adapter converts. Its refiner is
    /// `token_refiner.blocks.`, NOT the architecture-unique `token_refiner.refiner_blocks.` marker,
    /// so header-only family detection remains conservatively inconclusive.
    fn minimax_h3_comfyui_keys() -> Vec<String> {
        const TARGETS: [&str; 4] = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];
        let mut keys = Vec::new();
        for block in 0..50 {
            for target in TARGETS {
                keys.push(format!("diffusion_model.blocks.{block}.{target}.alpha"));
                keys.push(format!(
                    "diffusion_model.blocks.{block}.{target}.lora_A.weight"
                ));
                keys.push(format!(
                    "diffusion_model.blocks.{block}.{target}.lora_B.weight"
                ));
            }
        }
        for block in 0..2 {
            for target in TARGETS {
                keys.push(format!(
                    "diffusion_model.token_refiner.blocks.{block}.{target}.alpha"
                ));
                keys.push(format!(
                    "diffusion_model.token_refiner.blocks.{block}.{target}.lora_A.weight"
                ));
                keys.push(format!(
                    "diffusion_model.token_refiner.blocks.{block}.{target}.lora_B.weight"
                ));
            }
        }
        keys
    }

    fn minimax_h3_trainer_header(rank: usize) -> Value {
        let mut header = Map::new();
        header.insert(
            "__metadata__".to_owned(),
            json!({
                "ss_network_module": MINIMAX_H3_TRAINER_NETWORK_MODULE,
                "ss_h3_lora_token_refiner": "False",
                "ss_network_dim": rank.to_string(),
                "ss_network_alpha": rank.to_string(),
            }),
        );
        for block in 0..50 {
            for (leaf, input, output) in [
                ("attn_qkv_proj", 5_376, 21_504),
                ("attn_out_proj", 7_168, 5_376),
                ("mlp_fc1", 5_376, 28_672),
                ("mlp_fc2", 14_336, 5_376),
            ] {
                let target = format!("lora_unet_blocks_{block}_{leaf}");
                header.insert(
                    format!("{target}.lora_down.weight"),
                    json!({ "dtype": "F16", "shape": [rank, input], "data_offsets": [0, 0] }),
                );
                header.insert(
                    format!("{target}.lora_up.weight"),
                    json!({ "dtype": "F16", "shape": [output, rank], "data_offsets": [0, 0] }),
                );
                header.insert(
                    format!("{target}.alpha"),
                    json!({ "dtype": "F32", "shape": [], "data_offsets": [0, 0] }),
                );
            }
        }
        Value::Object(header)
    }

    #[test]
    fn detects_wan_video() {
        let mut keys = Vec::new();
        for block in 0..30 {
            for module in ["self_attn.q", "self_attn.k", "cross_attn.q", "ffn.0"] {
                keys.push(format!("transformer.blocks.{block}.{module}.lora_A.weight"));
                keys.push(format!("transformer.blocks.{block}.{module}.lora_B.weight"));
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("wan-video"));
    }

    #[test]
    fn detects_diffusers_wan_video() {
        // The `wan_lora` trainer (epic 1949 sc-1952) saves diffusers-format keys
        // via WanPipeline.save_lora_weights: `transformer.blocks.<n>.attn1|attn2.to_*`
        // (not the native `self_attn`/`cross_attn`/`ffn` names). These must still
        // detect as wan-video so the inference loader gates them correctly.
        let mut keys = Vec::new();
        for block in 0..30 {
            for module in [
                "attn1.to_q",
                "attn1.to_k",
                "attn1.to_v",
                "attn1.to_out.0",
                "attn2.to_q",
                "attn2.to_k",
                "attn2.to_v",
                "attn2.to_out.0",
            ] {
                keys.push(format!("transformer.blocks.{block}.{module}.lora_A.weight"));
                keys.push(format!("transformer.blocks.{block}.{module}.lora_B.weight"));
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("wan-video"));
    }

    #[test]
    fn detects_comfyui_native_wan_video() {
        // ComfyUI / native Wan LoRAs prefix every block with
        // `diffusion_model.blocks.<n>.` and keep the native self_attn/cross_attn/ffn
        // module names. These contain `.blocks.` but not `transformer.blocks.`, so
        // the diffusers Wan signature misses them — the ComfyUI sibling must catch them.
        let mut keys = Vec::new();
        for block in 0..30 {
            for module in [
                "self_attn.q",
                "self_attn.k",
                "self_attn.v",
                "self_attn.o",
                "cross_attn.q",
                "cross_attn.k",
                "ffn.0",
                "ffn.2",
            ] {
                keys.push(format!(
                    "diffusion_model.blocks.{block}.{module}.lora_A.weight"
                ));
                keys.push(format!(
                    "diffusion_model.blocks.{block}.{module}.lora_B.weight"
                ));
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("wan-video"));
    }

    #[test]
    fn detects_kohya_wan_video() {
        // Kohya / musubi-tuner Wan LoRAs flatten the path into underscore-delimited
        // keys with a `lora_unet_blocks_<n>_` prefix and no text-encoder keys.
        let mut keys = Vec::new();
        for block in 0..30 {
            for module in [
                "self_attn_q",
                "self_attn_k",
                "self_attn_v",
                "self_attn_o",
                "cross_attn_q",
                "cross_attn_k",
                "ffn_0",
                "ffn_2",
            ] {
                keys.push(format!(
                    "lora_unet_blocks_{block}_{module}.lora_down.weight"
                ));
                keys.push(format!("lora_unet_blocks_{block}_{module}.lora_up.weight"));
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("wan-video"));
    }

    #[test]
    fn detects_flux() {
        let mut keys = Vec::new();
        for block in 0..19 {
            keys.push(format!(
                "transformer.transformer_blocks.{block}.attn.to_q.lora_A.weight"
            ));
            keys.push(format!(
                "transformer.transformer_blocks.{block}.attn.to_q.lora_B.weight"
            ));
        }
        for block in 0..38 {
            keys.push(format!(
                "transformer.single_transformer_blocks.{block}.proj_mlp.lora_A.weight"
            ));
            keys.push(format!(
                "transformer.single_transformer_blocks.{block}.proj_mlp.lora_B.weight"
            ));
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("flux"));
    }

    #[test]
    fn detects_kohya_flux() {
        let mut keys = Vec::new();
        for block in 0..19 {
            for module in ["img_mlp_0", "txt_mlp_0", "img_attn_qkv", "txt_attn_qkv"] {
                keys.push(format!(
                    "lora_unet_double_blocks_{block}_{module}.lora_down.weight"
                ));
                keys.push(format!(
                    "lora_unet_double_blocks_{block}_{module}.lora_up.weight"
                ));
            }
        }
        for block in 0..38 {
            keys.push(format!(
                "lora_unet_single_blocks_{block}_linear1.lora_down.weight"
            ));
            keys.push(format!(
                "lora_unet_single_blocks_{block}_linear1.lora_up.weight"
            ));
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("flux"));
    }

    #[test]
    fn detects_metadata_family_before_keys() {
        let mut header = header_from_keys(&[
            "lora_unet_double_blocks_0_img_mlp_0.lora_down.weight",
            "lora_unet_double_blocks_0_img_mlp_0.lora_up.weight",
        ]);
        header["__metadata__"] = json!({
            "ss_base_model_version": "flux1",
            "modelspec.architecture": "flux-1-dev/lora"
        });

        assert_eq!(detect_lora_family(&header).as_deref(), Some("flux"));
    }

    #[test]
    fn chroma_metadata_distinguishes_chroma_from_flux_keys() {
        // Chroma is FLUX.1-schnell-derived: its LoRA tensor keys are identical to
        // Flux (single/double transformer blocks), so only metadata can mark a
        // LoRA as chroma. Metadata is checked before keys and chroma before flux.
        let mut header = header_from_keys(&[
            "transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight",
            "transformer.single_transformer_blocks.0.attn.to_q.lora_B.weight",
            "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
        ]);
        header["__metadata__"] = json!({
            "modelspec.architecture": "chroma/lora"
        });

        assert_eq!(detect_lora_family(&header).as_deref(), Some("chroma"));
    }

    #[test]
    fn ideogram_metadata_detects_ideogram_family() {
        // An Ideogram 4 LoKr (ai-toolkit) stamps `ss_base_model_version: "ideogram4"`.
        // Its MMDiT keys (`diffusion_model.layers.<n>.attention.qkv`) match no bucket
        // signature, so without the metadata branch it detects as `None` — the failure
        // that let an Ideogram LoRA import into a krea_2 folder. Metadata is read first
        // and yields the canonical `ideogram` family token.
        let mut header = header_from_keys(&[
            "diffusion_model.layers.0.attention.qkv.lokr_w1",
            "diffusion_model.layers.0.attention.qkv.lokr_w2",
            "diffusion_model.layers.0.adaln_modulation.lokr_w2",
        ]);
        header["__metadata__"] = json!({
            "ss_base_model_version": "ideogram4"
        });

        assert_eq!(detect_lora_family(&header).as_deref(), Some("ideogram"));
    }

    #[test]
    fn ideogram_keys_detect_without_metadata() {
        // A metadata-less Ideogram export (no `ss_base_model_version`) must still
        // detect from its `diffusion_model.layers.<n>.` MMDiT keys via the bucket
        // scorer, not fall through to None.
        let mut keys = Vec::new();
        for layer in 0..6 {
            keys.push(format!(
                "diffusion_model.layers.{layer}.attention.qkv.lokr_w2"
            ));
            keys.push(format!(
                "diffusion_model.layers.{layer}.attention.o.lokr_w2"
            ));
            keys.push(format!(
                "diffusion_model.layers.{layer}.feed_forward.w1.lokr_w2"
            ));
            keys.push(format!(
                "diffusion_model.layers.{layer}.adaln_modulation.lokr_w2"
            ));
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("ideogram"));
    }

    /// The tensor keys of the real `ostris/zimage_turbo_training_adapter` v2 (ai-toolkit 0.7.7,
    /// snapshot `654cd1bf`): 480 keys, `diffusion_model.layers.{0..29}` × the eight modules below ×
    /// `lora_{A,B}.weight`. The real file also stamps `ss_base_model_version: "zimage"`, which is all
    /// that kept it from detecting as `ideogram` before; tests strip it to exercise the key path.
    fn zimage_ai_toolkit_adapter_keys() -> Vec<String> {
        let mut keys = Vec::new();
        for layer in 0..30 {
            for module in [
                "adaLN_modulation.0",
                "attention.to_q",
                "attention.to_k",
                "attention.to_v",
                "attention.to_out.0",
                "feed_forward.w1",
                "feed_forward.w2",
                "feed_forward.w3",
            ] {
                for factor in ["lora_A", "lora_B"] {
                    keys.push(format!(
                        "diffusion_model.layers.{layer}.{module}.{factor}.weight"
                    ));
                }
            }
        }
        keys
    }

    /// Ideogram 4's real block modules (candle-gen-ideogram `Ideogram4Block::visit_adaptable_mut`)
    /// over its 34 layers, as a native/ComfyUI-prefixed `lora_{A,B}` adapter.
    fn ideogram4_native_adapter_keys(
        modules: &[&str],
        layers: std::ops::Range<usize>,
    ) -> Vec<String> {
        let mut keys = Vec::new();
        for layer in layers {
            for module in modules {
                for factor in ["lora_A", "lora_B"] {
                    keys.push(format!(
                        "diffusion_model.layers.{layer}.{module}.{factor}.weight"
                    ));
                }
            }
        }
        keys
    }

    const IDEOGRAM4_BLOCK_MODULES: &[&str] = &[
        "attention.qkv",
        "attention.o",
        "feed_forward.w1",
        "feed_forward.w2",
        "feed_forward.w3",
        "adaln_modulation",
    ];

    #[test]
    fn metadata_less_zimage_ai_toolkit_adapter_is_not_ideogram() {
        // Regression: the shared `diffusion_model.layers.<n>.` prefix + `feed_forward.w*` used to
        // score all 480 keys for the Ideogram bucket, so this Z-Image adapter reported a confident
        // `ideogram` and a Z-Image import was misfiled or rejected as a family mismatch.
        let keys = zimage_ai_toolkit_adapter_keys();
        assert_eq!(keys.len(), 480);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header), None);

        // Same through the file path `detect_model_family` takes.
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp
            .path()
            .join("zimage_turbo_training_adapter_v2.safetensors");
        write_safetensors(&path, &keys);
        assert_eq!(detect_model_family(&path).expect("detect"), None);
    }

    #[test]
    fn zimage_ai_toolkit_adapter_with_its_real_metadata_detects_z_image() {
        let keys = zimage_ai_toolkit_adapter_keys();
        let mut header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        header["__metadata__"] = json!({
            "format": "pt",
            "ss_base_model_version": "zimage",
            "software": "{\"name\": \"ai-toolkit\", \"repo\": \"https://github.com/ostris/ai-toolkit\", \"version\": \"0.7.7\"}"
        });
        assert_eq!(detect_lora_family(&header).as_deref(), Some("z-image"));
    }

    #[test]
    fn metadata_less_zimage_comfyui_native_adapter_is_not_ideogram() {
        // ComfyUI loads Z-Image as Lumina-2 NextDiT and maps its diffusers keys onto the native
        // `attention.qkv` (fused) / `attention.out` / `adaLN_modulation.0` modules
        // (`comfy.utils.z_image_to_diffusers`). The fused `attention.qkv` is spelled exactly like
        // Ideogram's, so only `attention.out` / `adaLN_modulation.0` tell them apart.
        for modules in [
            &[
                "attention.qkv",
                "attention.out",
                "adaLN_modulation.0",
                "feed_forward.w1",
            ][..],
            &["attention.qkv", "attention.out"][..],
            &["attention.qkv", "adaLN_modulation.0"][..],
        ] {
            let keys = ideogram4_native_adapter_keys(modules, 0..30);
            let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
            assert_eq!(detect_lora_family(&header), None, "{modules:?}");
        }
    }

    #[test]
    fn shared_modules_on_shared_layers_are_inconclusive() {
        // `attention.qkv` and `feed_forward.w{1,2,3}` are spelled identically by Ideogram 4 and
        // ComfyUI-native Z-Image, and layers 0..=29 exist in both, so a file with nothing else is
        // genuinely ambiguous: inconclusive, never a confident (possibly wrong) family.
        let keys = ideogram4_native_adapter_keys(
            &[
                "attention.qkv",
                "feed_forward.w1",
                "feed_forward.w2",
                "feed_forward.w3",
            ],
            0..30,
        );
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header), None);
    }

    #[test]
    fn metadata_less_ideogram_adapter_with_its_real_modules_detects_ideogram() {
        let keys = ideogram4_native_adapter_keys(IDEOGRAM4_BLOCK_MODULES, 0..34);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header).as_deref(), Some("ideogram"));

        // Each Ideogram-only module is enough on its own, even on layers Z-Image also has.
        for modules in [
            &["attention.qkv", "attention.o"][..],
            &["feed_forward.w1", "adaln_modulation"][..],
        ] {
            let keys = ideogram4_native_adapter_keys(modules, 0..30);
            let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
            assert_eq!(
                detect_lora_family(&header).as_deref(),
                Some("ideogram"),
                "{modules:?}"
            );
        }
    }

    #[test]
    fn ideogram_depth_alone_disambiguates_shared_modules() {
        // An Ideogram adapter that trains only the modules Z-Image also spells this way is still
        // Ideogram when it reaches `layers.30..=33`, which Z-Image's 30-layer DiT does not have.
        let keys = ideogram4_native_adapter_keys(&["attention.qkv", "feed_forward.w1"], 0..34);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header).as_deref(), Some("ideogram"));

        // A block index past Ideogram's 34 layers contradicts the family.
        let keys = ideogram4_native_adapter_keys(IDEOGRAM4_BLOCK_MODULES, 0..40);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header), None);
    }

    #[test]
    fn ideogram_only_module_spellings() {
        assert!(is_ideogram_only_module(
            "diffusion_model.layers.0.attention.o.lora_A.weight"
        ));
        assert!(is_ideogram_only_module(
            "diffusion_model.layers.0.adaln_modulation.lokr_w2"
        ));
        assert!(is_ideogram_only_module(
            "diffusion_model.final_layer.adaln_modulation.lora_B.weight"
        ));
        // Z-Image / Lumina-2 spellings, including a lower-cased Sequential modulation.
        for key in [
            "diffusion_model.layers.0.attention.out.lora_A.weight",
            "diffusion_model.layers.0.attention.to_out.0.lora_A.weight",
            "diffusion_model.layers.0.adaLN_modulation.0.lora_A.weight",
            "diffusion_model.layers.0.adaln_modulation.0.lora_A.weight",
            "diffusion_model.layers.0.attention.qkv.lora_A.weight",
            "diffusion_model.layers.0.feed_forward.w1.lora_A.weight",
        ] {
            assert!(!is_ideogram_only_module(key), "{key}");
        }
    }

    #[test]
    fn detects_xflux_double_blocks_only() {
        // XLabs / x-flux realism-style LoRAs adapt only the double-stream blocks
        // (no single blocks, no metadata) via the attention-processor layout.
        let mut keys = Vec::new();
        for block in 0..19 {
            for module in ["qkv_lora1", "qkv_lora2", "proj_lora1", "proj_lora2"] {
                keys.push(format!(
                    "double_blocks.{block}.processor.{module}.down.weight"
                ));
                keys.push(format!(
                    "double_blocks.{block}.processor.{module}.up.weight"
                ));
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("flux"));
    }

    fn flux2_klein_native_keys() -> Vec<String> {
        // Mirrors the real klein_9B_Turbo_r128.safetensors layout: native/ComfyUI
        // `diffusion_model.` prefix, 8 double blocks + 24 single blocks, and FLUX.2's
        // shared (per-stream, not per-block) modulation tensors.
        let mut keys = Vec::new();
        for block in 0..8 {
            for module in [
                "img_attn.proj",
                "img_attn.qkv",
                "txt_attn.proj",
                "txt_attn.qkv",
            ] {
                keys.push(format!(
                    "diffusion_model.double_blocks.{block}.{module}.lora_down.weight"
                ));
                keys.push(format!(
                    "diffusion_model.double_blocks.{block}.{module}.lora_up.weight"
                ));
            }
            for module in ["img_mlp.0", "img_mlp.2", "txt_mlp.0", "txt_mlp.2"] {
                keys.push(format!(
                    "diffusion_model.double_blocks.{block}.{module}.lora_down.weight"
                ));
                keys.push(format!(
                    "diffusion_model.double_blocks.{block}.{module}.lora_up.weight"
                ));
            }
        }
        for block in 0..24 {
            for module in ["linear1", "linear2"] {
                keys.push(format!(
                    "diffusion_model.single_blocks.{block}.{module}.lora_down.weight"
                ));
                keys.push(format!(
                    "diffusion_model.single_blocks.{block}.{module}.lora_up.weight"
                ));
            }
        }
        for module in [
            "double_stream_modulation_img.lin",
            "double_stream_modulation_txt.lin",
            "single_stream_modulation.lin",
            "img_in",
            "txt_in",
        ] {
            keys.push(format!("diffusion_model.{module}.lora_down.weight"));
            keys.push(format!("diffusion_model.{module}.lora_up.weight"));
        }
        keys
    }

    #[test]
    fn detects_flux2_klein_native() {
        let keys = flux2_klein_native_keys();
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("flux2"));
    }

    #[test]
    fn flux1_native_keys_do_not_detect_as_flux2() {
        // A FLUX.1 native LoRA shares the double_blocks/single_blocks split but keeps
        // PER-BLOCK modulation (`img_mod`/`txt_mod`/`modulation`) and has none of the
        // shared `*_stream_modulation` tensors, so it must not be misread as FLUX.2.
        let mut keys = Vec::new();
        for block in 0..19 {
            for module in ["img_attn.qkv", "txt_attn.qkv", "img_mod.lin", "txt_mod.lin"] {
                keys.push(format!(
                    "diffusion_model.double_blocks.{block}.{module}.lora_down.weight"
                ));
                keys.push(format!(
                    "diffusion_model.double_blocks.{block}.{module}.lora_up.weight"
                ));
            }
        }
        for block in 0..38 {
            for module in ["linear1", "modulation.lin"] {
                keys.push(format!(
                    "diffusion_model.single_blocks.{block}.{module}.lora_down.weight"
                ));
                keys.push(format!(
                    "diffusion_model.single_blocks.{block}.{module}.lora_up.weight"
                ));
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_ne!(detect_lora_family(&header).as_deref(), Some("flux2"));
    }

    #[test]
    fn flux2_metadata_wins_over_generic_flux_substring() {
        // FLUX.2 architecture strings contain "flux"; the flux2 metadata branch must
        // claim them before the generic flux match (mirrors chroma-before-flux).
        for arch in ["flux2", "flux-2", "flux.2-klein", "FLUX_2/lora"] {
            let mut header = header_from_keys(&[
                "lora_unet_double_blocks_0_img_mlp_0.lora_down.weight",
                "lora_unet_double_blocks_0_img_mlp_0.lora_up.weight",
            ]);
            header["__metadata__"] = json!({ "modelspec.architecture": arch });
            assert_eq!(
                detect_lora_family(&header).as_deref(),
                Some("flux2"),
                "architecture {arch} should map to flux2"
            );
        }
    }

    #[test]
    fn ai_toolkit_flux2_klein_base_model_version_detects_flux2() {
        // Real ai-toolkit klein LoRAs (e.g. V3_flux_klein.safetensors) train only
        // attn/mlp/linear — no `*_stream_modulation` tensors — so the key signature
        // can't fire, but they carry `ss_base_model_version: "flux2_klein_9b"`. That
        // value contains "flux", so the generic flux branch used to swallow it; the
        // flux2 branch must claim it first.
        let mut header = header_from_keys(&[
            "diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight",
            "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight",
            "diffusion_model.single_blocks.0.linear1.lora_A.weight",
        ]);
        header["__metadata__"] = json!({ "ss_base_model_version": "flux2_klein_9b" });

        assert_eq!(detect_lora_family(&header).as_deref(), Some("flux2"));
    }

    #[test]
    fn flux_family_maps_to_flux_diffusers_adapter_and_image_capabilities() {
        assert_eq!(model_adapter_for_family("flux"), Some("flux_diffusers"));
        assert_eq!(
            model_capabilities_for_type_and_family("image", "flux"),
            vec!["text_to_image"],
        );
    }

    #[test]
    fn chroma_family_maps_to_chroma_diffusers_adapter_and_image_capabilities() {
        assert_eq!(model_adapter_for_family("chroma"), Some("chroma_diffusers"));
        assert_eq!(
            model_capabilities_for_type_and_family("image", "chroma"),
            vec!["text_to_image"],
        );
    }

    #[test]
    fn kolors_family_maps_to_kolors_diffusers_adapter_and_image_capabilities() {
        assert_eq!(model_adapter_for_family("kolors"), Some("kolors_diffusers"));
        assert_eq!(
            model_capabilities_for_type_and_family("image", "kolors"),
            vec!["text_to_image", "character_image"],
        );
    }

    #[test]
    fn sdxl_family_maps_to_sdxl_diffusers_adapter_and_image_capabilities() {
        assert_eq!(model_adapter_for_family("sdxl"), Some("sdxl_diffusers"));
        assert_eq!(
            model_capabilities_for_type_and_family("image", "sdxl"),
            vec!["text_to_image"],
        );
    }

    #[test]
    fn svd_family_maps_to_svd_video_adapter_and_image_to_video_only() {
        assert_eq!(model_adapter_for_family("svd"), Some("svd_video"));
        // SVD is image-conditioned only — no text-to-video or timeline modes.
        assert_eq!(
            model_capabilities_for_type_and_family("video", "svd"),
            vec!["image_to_video"],
        );
    }

    #[test]
    fn bernini_family_maps_to_bernini_adapter_and_full_video_task_surface() {
        assert_eq!(model_adapter_for_family("bernini"), Some("bernini"));
        // sc-4703 / sc-5425: the full Bernini video task surface — t2v + the editing
        // (`video_to_video`), reference-driven (`reference_to_video` /
        // `reference_video_to_video`), and multi-source (`multi_video_to_video` /
        // `ads2v`) modes. No still-image-to-video (renderer is T2V).
        assert_eq!(
            model_capabilities_for_type_and_family("video", "bernini"),
            vec![
                "text_to_video",
                "video_to_video",
                "reference_to_video",
                "reference_video_to_video",
                "multi_video_to_video",
                "ads2v",
            ],
        );
        // sc-5424: the image-typed companion (`bernini_image`) shares the `bernini`
        // family/adapter but exposes only the still tasks — t2i + i2i (`edit_image`).
        assert_eq!(
            model_capabilities_for_type_and_family("image", "bernini"),
            vec!["text_to_image", "edit_image"],
        );
    }

    #[test]
    fn detects_ltx_video() {
        let mut keys = Vec::new();
        for block in 0..28 {
            for module in ["attn1.to_q", "attn1.to_k", "attn2.to_q", "ff.net.0.proj"] {
                keys.push(format!(
                    "transformer.transformer_blocks.{block}.{module}.lora_A.weight"
                ));
                keys.push(format!(
                    "transformer.transformer_blocks.{block}.{module}.lora_B.weight"
                ));
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("ltx-video"));
    }

    /// The real `ltx-2.3-22b-distilled-lora-*` export: a `diffusion_model.` prefix
    /// (LTX-2 native / ComfyUI form, not the diffusers `transformer.` prefix) plus
    /// LTX-2 2.3's cross-modal audio attention, whose gating tensors are named
    /// `..._attn.to_gate_logits...`. That `attn.to_gate` substring previously tripped
    /// the Krea-2 unique-key detector (which now requires a `to_gate.` module
    /// boundary), and the diffusers-only LTX prefix meant the bucket scorer never
    /// recognized it either — so the LoRA was mis-detected as krea_2 and rejected from
    /// every LTX model. Both halves must hold: not krea_2, and positively ltx-video.
    #[test]
    fn detects_ltx2_native_with_gated_audio_attention() {
        let mut keys = Vec::new();
        for block in 0..28 {
            for module in [
                "attn1.to_q",
                "attn1.to_gate_logits",
                "attn2.to_q",
                "audio_to_video_attn.to_gate_logits",
                "video_to_audio_attn.to_gate_logits",
                "ff.net.0.proj",
            ] {
                keys.push(format!(
                    "diffusion_model.transformer_blocks.{block}.{module}.lora_A.weight"
                ));
                keys.push(format!(
                    "diffusion_model.transformer_blocks.{block}.{module}.lora_B.weight"
                ));
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("ltx-video"));
    }

    #[test]
    fn the_shared_h3_refiner_surface_is_the_lineage_not_the_member() {
        // sc-18725 detected the published turbo files as `minimax-h3` from their refiner marker.
        // SW-7101 (E26): MiniMax-H3-Image is the SAME DiT — same 50 blocks, same refiner, same leaf
        // names — so the marker proves only the lineage. Filing a refiner-and-block file as H3
        // would refuse an H3-Image LoRA on its own model (and the reverse would load H3's LoRAs on
        // H3-Image), so the verdict is `None` and the family comes from metadata or the user.
        let keys = minimax_h3_diffusers_keys();
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header), None);
        // The marker still claims the file for the lineage: a `transformer.`-prefixed PEFT export
        // (which reaches the LTX/SD3 buckets' prefix) is never handed to the bucket scorer.
        let prefixed: Vec<String> = keys
            .iter()
            .map(|key| format!("transformer.{key}"))
            .collect();
        let header = header_from_keys(&prefixed.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header), None);
        // A refiner-only slice (24 of the 624) is the same verdict, exempt from `MIN_KEY_MATCHES`.
        let refiner: Vec<String> = keys
            .into_iter()
            .filter(|key| key.starts_with("token_refiner."))
            .collect();
        assert_eq!(
            refiner.len(),
            24,
            "the refiner slice of the published key set"
        );
        let header = header_from_keys(&refiner.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header), None);
    }

    #[test]
    fn h3_and_h3_image_loras_are_never_filed_as_each_other() {
        let shared = minimax_h3_diffusers_keys();
        let with = |extra: &[String]| {
            let keys: Vec<&str> = shared.iter().chain(extra).map(String::as_str).collect();
            detect_lora_family(&header_from_keys(&keys))
        };
        // Image-only modules beside the shared surface name H3-Image, in both spellings.
        for extra in [
            vec!["pdd_proj_out.3.lora_A.weight".to_owned()],
            vec!["transformer_blocks.7.adaln_proj.linear.lora_A.weight".to_owned()],
            vec!["time_embedder.linear_1.lora_A.weight".to_owned()],
            vec!["norm_out.linear.lora_A.weight".to_owned()],
            vec!["lora_unet_pdd_proj_out_0.lora_down.weight".to_owned()],
            vec!["lora_unet_transformer_blocks_7_adaln_proj_linear.lora_down.weight".to_owned()],
        ] {
            assert_eq!(
                with(&extra).as_deref(),
                Some(crate::model_family::MINIMAX_H3_IMAGE),
                "{extra:?}"
            );
        }
        // A heads-only adapter is H3-Image without the refiner too.
        assert_eq!(
            detect_lora_family(&header_from_keys(&[
                "pdd_proj_out.0.lora_A.weight",
                "pdd_proj_out.0.lora_B.weight"
            ]))
            .as_deref(),
            Some(crate::model_family::MINIMAX_H3_IMAGE)
        );
        // Metadata decides an otherwise-ambiguous file, the image family ahead of H3's substring.
        for (stamp, family) in [
            ("minimax-h3-image", crate::model_family::MINIMAX_H3_IMAGE),
            ("MiniMax_H3_Image", crate::model_family::MINIMAX_H3_IMAGE),
            ("minimax-h3", crate::model_family::MINIMAX_H3),
        ] {
            let mut header =
                header_from_keys(&shared.iter().map(String::as_str).collect::<Vec<_>>());
            header["__metadata__"] = json!({ "ss_base_model_version": stamp });
            assert_eq!(
                detect_lora_family(&header).as_deref(),
                Some(family),
                "{stamp}"
            );
        }
        // H3's audio stream names H3 — a full H3 checkpoint, read through `detect_model_family`,
        // carries `audio_proj_in` beside the same refiner and AdaLN modules.
        assert_eq!(
            with(&[
                "audio_proj_in.weight".to_owned(),
                "transformer_blocks.0.adaln_proj.linear.weight".to_owned(),
            ])
            .as_deref(),
            Some(crate::model_family::MINIMAX_H3)
        );
        // The exact H3 trainer stamp stays H3, never H3-Image.
        assert_eq!(
            detect_lora_family(&minimax_h3_trainer_header(16)).as_deref(),
            Some(crate::model_family::MINIMAX_H3)
        );
    }

    #[test]
    fn validates_and_classifies_the_exact_trunk_only_minimax_h3_trainer_header() {
        let header = minimax_h3_trainer_header(16);

        assert_eq!(detect_lora_family(&header).as_deref(), Some("minimax-h3"));
        assert_eq!(
            validate_minimax_h3_trainer_header(&header, true).expect("valid trainer header"),
            Some(MiniMaxH3TrainerHeaderReceipt {
                source_targets: 200,
                ranks: vec![16],
                trunk_only: true,
                trainer_stamped: true,
            })
        );
        assert!(header
            .as_object()
            .expect("header object")
            .keys()
            .all(|key| !key.contains("token_refiner")));
    }

    #[test]
    fn converted_h3_exports_keep_trainer_metadata_without_the_trainer_census() {
        // A converted trainer export: 50 blocks, four targets,
        // A/B factors, no per-target alpha and no token-refiner metadata.
        for keys in [
            minimax_h3_comfyui_keys()
                .into_iter()
                .filter(|key| !key.contains("token_refiner") && !key.ends_with(".alpha"))
                .collect::<Vec<_>>(),
            minimax_h3_diffusers_keys(),
        ] {
            let mut header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
            header["__metadata__"] = json!({
                "ss_network_module": MINIMAX_H3_TRAINER_NETWORK_MODULE,
                "ss_network_dim": "16",
                "ss_network_alpha": "16.0",
            });
            assert_eq!(detect_lora_family(&header).as_deref(), Some("minimax-h3"));
            for h3_expected in [false, true] {
                assert_eq!(
                    validate_minimax_h3_trainer_header(&header, h3_expected).unwrap(),
                    None
                );
            }
        }
    }

    #[test]
    fn trainer_header_rejects_independent_partial_shape_flag_and_namespace_mutations() {
        let mut missing_leaf = minimax_h3_trainer_header(16);
        missing_leaf
            .as_object_mut()
            .unwrap()
            .remove("lora_unet_blocks_37_mlp_fc2.alpha");
        let error = validate_minimax_h3_trainer_header(&missing_leaf, true)
            .expect_err("a missing leaf role must fail");
        assert!(error.contains("missing alpha"), "{error}");

        let mut qkv_shape = minimax_h3_trainer_header(16);
        qkv_shape["lora_unet_blocks_0_attn_qkv_proj.lora_up.weight"]["shape"] = json!([21_503, 16]);
        let error = validate_minimax_h3_trainer_header(&qkv_shape, true)
            .expect_err("a wrong fused-QKV row count must fail");
        assert!(error.contains("expected [21504, 16]"), "{error}");

        let mut token_refiner = minimax_h3_trainer_header(16);
        token_refiner["__metadata__"]["ss_h3_lora_token_refiner"] = json!("True");
        let error = validate_minimax_h3_trainer_header(&token_refiner, true)
            .expect_err("an absent refiner cannot be implicit");
        assert!(error.contains("must be False"), "{error}");

        let mut missing_flag = minimax_h3_trainer_header(16);
        missing_flag["__metadata__"]
            .as_object_mut()
            .unwrap()
            .remove(MINIMAX_H3_TOKEN_REFINER_METADATA_KEY);
        let error = validate_minimax_h3_trainer_header(&missing_flag, true).unwrap_err();
        assert!(error.contains("must be False"), "{error}");

        let mut mixed = minimax_h3_trainer_header(16);
        mixed["diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"] =
            json!({ "shape": [16, 5376] });
        let error = validate_minimax_h3_trainer_header(&mixed, true).unwrap_err();
        assert!(error.contains("unsupported or malformed"), "{error}");

        let mut wrong_network = minimax_h3_trainer_header(16);
        wrong_network["__metadata__"]["ss_network_module"] = json!("networks.lora_h3_guess");
        let error = validate_minimax_h3_trainer_header(&wrong_network, true)
            .expect_err("a lookalike namespace must fail");
        assert!(error.contains(MINIMAX_H3_TRAINER_NETWORK_MODULE), "{error}");

        let unsupported =
            header_from_keys(&["lora_unet_transformer_blocks_0_attn_bogus.lora_down.weight"]);
        let error = validate_minimax_h3_trainer_header(&unsupported, true)
            .expect_err("an unknown H3 lora_unet namespace must fail before generation");
        assert!(
            error.contains("unsupported MiniMax-H3 adapter namespace"),
            "{error}"
        );

        let unrelated = header_from_keys(&[
            "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight",
            "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight",
        ]);
        assert_eq!(
            validate_minimax_h3_trainer_header(&unrelated, false).unwrap(),
            None,
            "an unstamped non-H3 lora_unet_blocks namespace keeps its existing import path"
        );
    }

    /// A community MiniMax-H3 LoRA in the flattened key space without the trainer stamps: the
    /// MLP-only blocks 30..40 subset of `MMH3-CelShadingStyle-V1` (F32, rank 16, fused FC1).
    fn unstamped_partial_minimax_h3_header() -> Value {
        let mut header = Map::new();
        header.insert(
            "__metadata__".to_owned(),
            json!({ "comment": "filler metadata with no trainer stamps" }),
        );
        for block in 30..=40 {
            for (leaf, input, output) in [("mlp_fc1", 5_376, 28_672), ("mlp_fc2", 14_336, 5_376)] {
                let target = format!("lora_unet_blocks_{block}_{leaf}");
                header.insert(
                    format!("{target}.lora_down.weight"),
                    json!({ "dtype": "F32", "shape": [16, input], "data_offsets": [0, 0] }),
                );
                header.insert(
                    format!("{target}.lora_up.weight"),
                    json!({ "dtype": "F32", "shape": [output, 16], "data_offsets": [0, 0] }),
                );
                header.insert(
                    format!("{target}.alpha"),
                    json!({ "dtype": "F32", "shape": [], "data_offsets": [0, 0] }),
                );
            }
        }
        Value::Object(header)
    }

    #[test]
    fn unstamped_partial_minimax_h3_kohya_subset_is_accepted_per_target() {
        let expected = MiniMaxH3TrainerHeaderReceipt {
            source_targets: 22,
            ranks: vec![16],
            trunk_only: true,
            trainer_stamped: false,
        };
        let header = unstamped_partial_minimax_h3_header();
        assert_eq!(header.as_object().unwrap().len() - 1, 66);
        for h3_expected in [true, false] {
            assert_eq!(
                validate_minimax_h3_trainer_header(&header, h3_expected).unwrap(),
                Some(expected.clone()),
                "h3_expected={h3_expected}"
            );
        }
        // A generic kohya module is not an H3 claim, and an alpha-less target takes the engine's
        // default alpha, exactly as inference's kohya route installs it.
        let mut generic = unstamped_partial_minimax_h3_header();
        generic["__metadata__"]["ss_network_module"] = json!("networks.lora");
        generic
            .as_object_mut()
            .unwrap()
            .remove("lora_unet_blocks_30_mlp_fc1.alpha");
        assert_eq!(
            validate_minimax_h3_trainer_header(&generic, true).unwrap(),
            Some(expected.clone())
        );
        // One attention target alone is a valid subset too.
        let qkv_only = json!({
            "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight": { "shape": [4, 5376] },
            "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight": { "shape": [21504, 4] },
        });
        assert_eq!(
            validate_minimax_h3_trainer_header(&qkv_only, true).unwrap(),
            Some(MiniMaxH3TrainerHeaderReceipt {
                source_targets: 1,
                ranks: vec![4],
                trunk_only: true,
                trainer_stamped: false,
            })
        );
    }

    #[test]
    fn fizgig_minimax_h3_namespaces_use_generic_kohya_validation() {
        for (module, architecture, family, h3_expected) in [
            (
                "fizgig.families (minimax_image, lora)",
                "MiniMax-H3-Image",
                "minimax-h3-image",
                false,
            ),
            (
                "fizgig.families (minimax, lora)",
                "MiniMax-H3",
                "minimax-h3",
                true,
            ),
        ] {
            let mut header = unstamped_partial_minimax_h3_header();
            header["__metadata__"] = json!({
                "ss_network_module": module,
                "modelspec.architecture": architecture,
                "ss_network_dim": "16",
                "ss_network_alpha": "16.0",
            });
            // A real Fizgig export uses these raw kohya leaves, but does not declare the strict
            // trainer's token-refiner flag or require a complete 50-block census.
            assert_eq!(detect_lora_family(&header).as_deref(), Some(family));
            assert_eq!(
                validate_minimax_h3_trainer_header(&header, h3_expected).unwrap(),
                Some(MiniMaxH3TrainerHeaderReceipt {
                    source_targets: 22,
                    ranks: vec![16],
                    trunk_only: true,
                    trainer_stamped: false,
                }),
                "{module}"
            );

            let mut missing_up = header.clone();
            missing_up
                .as_object_mut()
                .unwrap()
                .remove("lora_unet_blocks_35_mlp_fc2.lora_up.weight");
            let error = validate_minimax_h3_trainer_header(&missing_up, h3_expected).unwrap_err();
            assert!(
                error.contains("missing lora_up.weight"),
                "{module}: {error}"
            );

            let mut wrong_rank = header.clone();
            wrong_rank["lora_unet_blocks_31_mlp_fc1.lora_up.weight"]["shape"] = json!([28672, 8]);
            let error = validate_minimax_h3_trainer_header(&wrong_rank, h3_expected).unwrap_err();
            assert!(error.contains("expected [out, 16]"), "{module}: {error}");

            let mut unknown_target = header.clone();
            unknown_target["lora_unet_blocks_30_mlp_fc3.lora_down.weight"] =
                json!({ "shape": [16, 5376] });
            let error =
                validate_minimax_h3_trainer_header(&unknown_target, h3_expected).unwrap_err();
            assert!(
                error.contains("name no MiniMax-H3 module or role"),
                "{module}: {error}"
            );

            let mut lokr = header.clone();
            lokr["__metadata__"]["networkType"] = json!("lokr");
            let error = validate_minimax_h3_trainer_header(&lokr, h3_expected).unwrap_err();
            assert!(error.contains("LoKr"), "{module}: {error}");

            header["__metadata__"]["ss_network_module"] = json!(format!("{module}.guess"));
            let error = validate_minimax_h3_trainer_header(&header, h3_expected).unwrap_err();
            assert!(
                error.contains("unsupported MiniMax-H3 trainer namespace"),
                "{module}: {error}"
            );
        }
    }

    #[test]
    fn unstamped_minimax_h3_kohya_header_refuses_malformed_and_mixed_files() {
        fn refused(mutate: impl FnOnce(&mut Map<String, Value>), h3_expected: bool) -> String {
            let mut header = unstamped_partial_minimax_h3_header();
            mutate(header.as_object_mut().unwrap());
            validate_minimax_h3_trainer_header(&header, h3_expected)
                .expect_err("mutated header must be refused")
        }
        let error = refused(
            |h| {
                h.remove("lora_unet_blocks_35_mlp_fc2.lora_up.weight");
            },
            false,
        );
        assert!(error.contains("missing lora_up.weight"), "{error}");
        let error = refused(
            |h| {
                h.remove("lora_unet_blocks_35_mlp_fc2.lora_down.weight");
            },
            false,
        );
        assert!(error.contains("missing lora_down.weight"), "{error}");
        let error = refused(
            |h| {
                h["lora_unet_blocks_31_mlp_fc1.lora_up.weight"]["shape"] = json!([28672, 8]);
            },
            false,
        );
        assert!(error.contains("expected [out, 16]"), "{error}");
        let error = refused(
            |h| {
                h["lora_unet_blocks_31_mlp_fc1.lora_up.weight"]["shape"] = json!([14336, 16]);
            },
            true,
        );
        assert!(error.contains("lora_up [28672, rank]"), "{error}");
        let error = refused(
            |h| {
                h["lora_unet_blocks_31_mlp_fc1.alpha"]["shape"] = json!([16]);
            },
            false,
        );
        assert!(error.contains("expected scalar"), "{error}");
        let error = refused(
            |h| {
                h.insert(
                    "lora_unet_blocks_50_mlp_fc1.lora_down.weight".to_owned(),
                    json!({ "shape": [16, 5376] }),
                );
                h.insert(
                    "lora_unet_blocks_50_mlp_fc1.lora_up.weight".to_owned(),
                    json!({ "shape": [28672, 16] }),
                );
            },
            true,
        );
        assert!(error.contains("blocks 0..49"), "{error}");
        let error = refused(
            |h| {
                h.insert(
                    "lora_unet_blocks_30_mlp_fc3.lora_down.weight".to_owned(),
                    json!({ "shape": [16, 5376] }),
                );
            },
            false,
        );
        assert!(
            error.contains("unsupported MiniMax-H3 adapter namespace"),
            "{error}"
        );
        // Mixed with a dotted PEFT key: refused rather than half applied.
        let error = refused(
            |h| {
                h.insert(
                    "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight".to_owned(),
                    json!({ "shape": [16, 5376] }),
                );
            },
            false,
        );
        assert!(
            error.contains("unsupported MiniMax-H3 adapter namespace"),
            "{error}"
        );
        // Mixed with LoKr, by metadata or by factor.
        let error = refused(
            |h| {
                h["__metadata__"]["networkType"] = json!("lokr");
            },
            false,
        );
        assert!(error.contains("LoKr"), "{error}");
        let error = refused(
            |h| {
                h.insert(
                    "lora_unet_blocks_30_mlp_fc1.lokr_w1".to_owned(),
                    json!({ "shape": [4, 4] }),
                );
            },
            false,
        );
        assert!(error.contains("LoKr"), "{error}");
        // An inexact H3 trainer stamp is still refused.
        let error = refused(
            |h| {
                h["__metadata__"]["ss_network_module"] = json!("networks.lora_h3_guess");
            },
            false,
        );
        assert!(error.contains(MINIMAX_H3_TRAINER_NETWORK_MODULE), "{error}");
        // The exact stamp keeps the complete census: the same partial subset is refused.
        let error = refused(
            |h| {
                h["__metadata__"] = json!({
                    "ss_network_module": MINIMAX_H3_TRAINER_NETWORK_MODULE,
                    "ss_h3_lora_token_refiner": "False",
                });
            },
            false,
        );
        assert!(
            error.contains("partial MiniMax-H3 trainer adapter"),
            "{error}"
        );
    }

    #[test]
    fn comfyui_twin_remains_inconclusive_without_an_architecture_unique_marker() {
        // The inference adapter converts this fused/raw layout, but header-only classification is a
        // separate question. `diffusion_model.blocks.*` is shared and the ComfyUI refiner is
        // `token_refiner.blocks.` rather than the Diffusers `token_refiner.refiner_blocks.` unique
        // marker, so an unstamped file stays inconclusive. A user-supplied H3 family may still pass
        // the compatibility gate and reach the converter; the detector simply does not invent it.
        let keys = minimax_h3_comfyui_keys();
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_ne!(detect_lora_family(&header).as_deref(), Some("minimax-h3"));
    }

    #[test]
    fn minimax_h3_accepts_only_its_own_lora_family() {
        // No cross-architecture arm: unlike scail2/krea-realtime (Wan-derived), MiniMax-H3's DiT is
        // its own architecture and borrows no other family's adapters. Pins the ABSENCE so a future
        // registry edit that hands H3 someone else's LoRAs has to change this test on purpose.
        assert_eq!(accepted_lora_families("minimax-h3"), vec!["minimax-h3"]);
        assert!(extra_compatible_lora_families("minimax-h3").is_empty());
        // The catalog/model token round-trips unchanged through both normalizers, so the manifest
        // string, the detected string, and the API's canonical form are one spelling.
        assert_eq!(canonical_lora_family("minimax-h3"), "minimax-h3");
        assert_eq!(normalize_model_family("minimax_h3"), "minimax-h3");
    }

    #[test]
    fn minimax_h3_image_metadata_is_never_read_as_minimax_h3() {
        // SW-7100: `minimax-h3-image` contains `minimax-h3`; the substring match must not claim it.
        for label in [
            "MiniMax-H3-Image",
            "minimax_h3_image",
            "MiniMaxAI/MiniMax-H3-Image",
        ] {
            assert_eq!(
                metadata_value_to_family(label).as_deref(),
                Some(crate::model_family::MINIMAX_H3_IMAGE),
                "{label}"
            );
        }
        assert_eq!(
            metadata_value_to_family("MiniMaxAI/MiniMax-H3").as_deref(),
            Some(crate::model_family::MINIMAX_H3)
        );
        assert_eq!(
            canonical_lora_family("minimax_h3_image"),
            "minimax-h3-image"
        );
        assert_ne!(
            accepted_lora_families("minimax-h3-image"),
            vec!["minimax-h3"]
        );
    }

    #[test]
    fn detects_qwen_image_by_block_count() {
        let keys = diffusers_double_stream_keys("transformer", 60);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("qwen-image"));
    }

    #[test]
    fn low_mm_dit_block_count_is_inconclusive() {
        let keys = diffusers_double_stream_keys("transformer", 24);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert!(detect_lora_family(&header).is_none());
    }

    // ---- Mage-Flow (epic 14034 / sc-14057) ---------------------------------------------------

    /// A community "all-linear" Mage-Flow adapter with no metadata. Its module names are spelled
    /// identically to Qwen-Image's, so the ONLY tensor-level evidence is the published `depth: 12`
    /// — block indices `0..=11`, complete and with nothing above.
    #[test]
    fn detects_mage_flow_by_its_exact_twelve_block_span() {
        let keys = diffusers_double_stream_keys("transformer", 12);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("mage-flow"));
    }

    /// The kohya / LyCORIS flattening of the same file (`lora_unet_transformer_blocks_0_…`) must
    /// reach the same answer — the second MMDiT signature and `parse_block_index`'s `_` separator
    /// both have to hold for a third-party export spelling.
    #[test]
    fn detects_mage_flow_in_the_kohya_flattened_spelling() {
        let mut keys = Vec::new();
        for block in 0..12 {
            for module in [
                "attn_to_q",
                "attn_to_k",
                "attn_to_v",
                "attn_add_q_proj",
                "img_mlp_net_0_proj",
                "txt_mlp_net_2",
            ] {
                for role in ["lora_down.weight", "lora_up.weight"] {
                    keys.push(format!(
                        "lora_unet_transformer_blocks_{block}_{module}.{role}"
                    ));
                }
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("mage-flow"));
    }

    /// LoKr, not LoRA: the Mage trainer advertises `supports_lokr`, and a LoKr file carries
    /// `lokr_w1`/`lokr_w2` at the same module paths. Detection keys on the module path, so the
    /// adapter kind must not change the answer.
    #[test]
    fn detects_mage_flow_lokr() {
        let mut keys = Vec::new();
        for block in 0..12 {
            for module in ["attn.to_q", "attn.add_k_proj", "img_mlp.net.0.proj"] {
                for factor in ["lokr_w1", "lokr_w2"] {
                    keys.push(format!(
                        "transformer.transformer_blocks.{block}.{module}.{factor}"
                    ));
                }
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("mage-flow"));
    }

    /// The full-span requirement is what keeps the 12-block signal honest. A sparse adapter that
    /// tops out at block 11 without covering every block below stays inconclusive rather than
    /// claiming a family it cannot prove — drop the `blocks.len()` check and this goes green,
    /// which is exactly the false-confidence this guards.
    #[test]
    fn a_partial_span_below_twelve_blocks_is_not_claimed_as_mage_flow() {
        for present in [vec![0usize, 1, 2, 11], (0..7).collect::<Vec<_>>(), vec![11]] {
            let mut keys = Vec::new();
            for block in &present {
                for module in ["attn.to_q", "attn.add_q_proj", "img_mlp.net.0.proj"] {
                    for role in ["lora_A.weight", "lora_B.weight"] {
                        keys.push(format!(
                            "transformer.transformer_blocks.{block}.{module}.{role}"
                        ));
                    }
                }
            }
            let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

            assert_eq!(
                detect_lora_family(&header),
                None,
                "a partial {present:?} span must stay inconclusive, not resolve to a family"
            );
        }
    }

    /// The other direction of the same boundary: the deeper MMDiT siblings must never land on
    /// Mage. Qwen-Image (60 blocks) stays qwen; a 30-block Z-Image-shaped span stays inconclusive.
    #[test]
    fn deeper_mm_dit_siblings_are_never_mistaken_for_mage_flow() {
        for depth in [30usize, 60] {
            let keys = diffusers_double_stream_keys("transformer", depth);
            let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
            assert_ne!(
                detect_lora_family(&header).as_deref(),
                Some("mage-flow"),
                "a {depth}-block MMDiT adapter must not detect as mage-flow"
            );
        }
        let qwen = diffusers_double_stream_keys("transformer", 60);
        let header = header_from_keys(&qwen.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header).as_deref(), Some("qwen-image"));
    }

    /// Ideogram's LoKr is the family that has been mis-detected before (sc-4725 / the
    /// `text_fusion` boundary regression). It must resolve to `ideogram`, never to Mage — its
    /// `diffusion_model.layers.<n>.` blocks are a different grammar entirely, and its 34 layers
    /// would be a 12-block miss anyway.
    #[test]
    fn an_ideogram_lokr_is_not_mistaken_for_mage_flow() {
        // Module names are Ideogram 4's real ones (candle-gen-ideogram `Ideogram4Block`): the output
        // projection is `attention.o` — `attention.out` is the Z-Image / Lumina-2 ComfyUI spelling.
        let mut keys = Vec::new();
        for layer in 0..34 {
            for module in [
                "attention.qkv",
                "attention.o",
                "adaln_modulation",
                "feed_forward.w1",
            ] {
                for factor in ["lokr_w1", "lokr_w2"] {
                    keys.push(format!("diffusion_model.layers.{layer}.{module}.{factor}"));
                }
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        let detected = detect_lora_family(&header);
        assert_ne!(detected.as_deref(), Some("mage-flow"));
        assert_eq!(detected.as_deref(), Some("ideogram"));
    }

    /// The metadata path: every spelling a Mage adapter's provenance can arrive in — our MLX
    /// trainer's `family: "mage_flow"` stamp, the catalog/training-base ids, the upstream and
    /// re-hosted repos, and a bare file stem.
    #[test]
    fn mage_flow_metadata_stamps_detect_without_tensor_evidence() {
        for (key, value) in [
            ("family", "mage_flow"),
            ("baseModel", "mage_flow_base"),
            ("baseModel", "mage_flow_edit_base"),
            ("ss_base_model_version", "mage-flow"),
            ("ss_base_model_version", "Mage"),
            ("modelspec.architecture", "microsoft/Mage-Flow-Turbo"),
            ("modelspec.implementation", "SceneWorks/Mage-Flow-Base"),
        ] {
            let mut object = serde_json::Map::new();
            object.insert("__metadata__".to_owned(), json!({ key: value }));
            object.insert(
                "some.module.lora_A.weight".to_owned(),
                json!({"dtype": "BF16", "shape": [8, 1024], "data_offsets": [0, 16384]}),
            );
            assert_eq!(
                detect_lora_family(&Value::Object(object)).as_deref(),
                Some("mage-flow"),
                "{key} = {value:?} should resolve to mage-flow"
            );
        }
    }

    /// 🔴 The trap that makes the Mage metadata arm dangerous: **"mage" is a substring of
    /// "image"**. A `contains("mage")` test — the shape `flux` / `krea` / `ideogram` use — would
    /// swallow every Z-Image and Qwen-Image adapter and hard-reject it from its own model. Loosen
    /// the token-boundary match and this test goes red on the first case.
    ///
    /// The `*-flow` rows are the ones that discriminate the *arm's own* spellings: `contains`ing
    /// the three flow forms (`mage-flow` / `mage_flow` / `mageflow`) reintroduces the exact hazard
    /// the bare-token rows already defend, because `z-image-flow`, `qwen_image_flow` and
    /// `imageflow` each end in one of them. They sit ahead of the z-image and qwen-image arms, so a
    /// hit there is a confident *mislabel* — worse than an inconclusive result — and the adapter is
    /// then hard-rejected from its own model.
    #[test]
    fn image_family_metadata_is_not_swallowed_by_the_mage_substring() {
        for (value, expected) in [
            ("z-image", "z-image"),
            ("zimage", "z-image"),
            ("Z-Image-Turbo", "z-image"),
            ("qwen-image", "qwen-image"),
            ("Qwen-Image-Edit-2509", "qwen-image"),
            ("Qwen/Qwen_Image", "qwen-image"),
            // …and the `*-flow` spellings, which a `contains("mage-flow")` test swallows whole.
            ("z-image-flow", "z-image"),
            ("Tongyi/Z-Image_Flow", "z-image"),
            ("qwen_image_flow", "qwen-image"),
        ] {
            assert_eq!(
                metadata_value_to_family(value).as_deref(),
                Some(expected),
                "{value:?} must stay {expected}, not be captured by the mage arm"
            );
        }
        // An unaffiliated `*imageflow*` name belongs to no family we know. It must stay
        // **inconclusive** rather than being claimed by Mage: `None` leaves the adapter usable
        // wherever the user says it belongs, a wrong family hard-rejects it everywhere.
        for value in ["imageflow", "ImageFlow-XL"] {
            assert_eq!(
                metadata_value_to_family(value),
                None,
                "{value:?} must stay inconclusive, not be captured by the mage arm"
            );
        }
        // And the same at the whole-header level, so ordering inside the arm chain is covered too.
        let mut object = serde_json::Map::new();
        object.insert(
            "__metadata__".to_owned(),
            json!({ "ss_base_model_version": "z-image" }),
        );
        object.insert(
            "transformer_blocks.0.attn.to_q.lora_A.weight".to_owned(),
            json!({"dtype": "BF16", "shape": [8, 1024], "data_offsets": [0, 16384]}),
        );
        assert_eq!(
            detect_lora_family(&Value::Object(object)).as_deref(),
            Some("z-image")
        );
    }

    /// sc-24156 (E10): Qwen-Image 2.1 metadata resolves to its OWN family, ahead of the generic
    /// qwen+image arm, while every 2512 / Edit spelling stays `qwen-image`. The two DiTs are
    /// unrelated, so a 2.1 adapter mislabelled `qwen-image` would be offered on — and refused
    /// from — the wrong model.
    #[test]
    fn qwen_image_2_1_metadata_resolves_to_its_own_family_not_2512() {
        for value in [
            "qwen_image_2_1",
            "qwen-image-2-1",
            "qwen-image-2.1",
            "Qwen-Image-2.1",
            "Qwen/Qwen-Image-2.1",
            "qwen_image_2.1",
            "Qwen Image 2.1",
            "qwenimage2.1",
            "QwenImage21Pipeline",
            "qwen-image-2.1-edit",
            "SceneWorks/qwen-image-2-1-mlx",
            // sc-24158: separators outside `- _ . / space` and a `v` version prefix.
            "Qwen-Image v2.1",
            "qwen-image:2.1",
            "Qwen Image (2.1)",
            // A trailing patch level is still 2.1 (tokenized, not concatenated).
            "qwen-image-2.1.0",
            "Qwen-Image v2.1.0",
        ] {
            assert_eq!(
                metadata_value_to_family(value).as_deref(),
                Some("qwen-image-2-1"),
                "{value:?} names Qwen-Image 2.1"
            );
        }
        for value in [
            "qwen-image",
            "qwen_image",
            "Qwen/Qwen-Image-2512",
            "qwen-image-2512",
            "Qwen-Image-Edit-2509",
            "Qwen-Image-Edit-2511",
            "qwen_image_flow",
            "QwenImagePipeline",
            // A digit after the `21` is not 2.1.
            "qwen-image-2-1024px",
            "qwen-image-2.10",
            "Qwen-Image v2.10",
        ] {
            assert_eq!(
                metadata_value_to_family(value).as_deref(),
                Some("qwen-image"),
                "{value:?} is the 2512 Qwen-Image family"
            );
        }
        // Whole-header, through the trainer stamp the importer actually reads.
        for (stamp, expected) in [
            ("qwen_image_2_1", "qwen-image-2-1"),
            ("Qwen-Image-2512", "qwen-image"),
        ] {
            let mut object = serde_json::Map::new();
            object.insert(
                "__metadata__".to_owned(),
                json!({ "ss_base_model_version": stamp }),
            );
            object.insert(
                "transformer_blocks.0.attn.to_q.lora_A.weight".to_owned(),
                json!({"dtype": "BF16", "shape": [8, 1024], "data_offsets": [0, 16384]}),
            );
            assert_eq!(
                detect_lora_family(&Value::Object(object)).as_deref(),
                Some(expected),
                "{stamp:?}"
            );
        }
        // And the families never cross at the compatibility gate, in either direction.
        assert_eq!(canonical_lora_family("qwen_image_2_1"), "qwen-image-2-1");
        assert_eq!(
            accepted_lora_families("qwen-image-2-1"),
            vec!["qwen-image-2-1"]
        );
        assert_eq!(accepted_lora_families("qwen-image"), vec!["qwen-image"]);
        let lora_2512 = json!({ "id": "q2512", "family": "qwen-image" });
        let lora_21 = json!({ "id": "q21", "family": "qwen-image-2-1" });
        assert!(validate_lora_compatibility(
            std::slice::from_ref(&lora_2512),
            Some("qwen-image-2-1"),
            "q2512",
            Some("qwen_image_2_1")
        )
        .is_err());
        assert!(validate_lora_compatibility(
            std::slice::from_ref(&lora_21),
            Some("qwen-image"),
            "q21",
            Some("qwen_image")
        )
        .is_err());
        assert!(validate_lora_compatibility(
            std::slice::from_ref(&lora_21),
            Some("qwen-image-2-1"),
            "q21",
            Some("qwen_image_2_1")
        )
        .is_ok());
    }

    /// sc-24163 (E10 review): the bare ai-toolkit `qwen_image` stamp carries no version, so an
    /// adapter whose keys fit BOTH 2.1 and 2512 (attention only, every block index < 32) is
    /// unresolved — the user declares the family. 2512 evidence (a 2512-only module or a block index
    /// past 2.1's 32-block depth) or a version-explicit stamp still resolves to `qwen-image`.
    #[test]
    fn generic_qwen_image_stamp_without_2512_evidence_is_unresolved() {
        fn header(fields: Value, keys: &[String]) -> Value {
            let mut object = serde_json::Map::new();
            object.insert("__metadata__".to_owned(), fields);
            for key in keys {
                object.insert(
                    key.clone(),
                    json!({"dtype": "BF16", "shape": [8, 1024], "data_offsets": [0, 16384]}),
                );
            }
            Value::Object(object)
        }
        let attention = |blocks: std::ops::Range<usize>| -> Vec<String> {
            blocks
                .flat_map(|block| {
                    ["to_q", "to_k", "to_v", "to_out.0"].map(|proj| {
                        format!("transformer.transformer_blocks.{block}.attn.{proj}.lora_A.weight")
                    })
                })
                .collect()
        };
        // Generic stamp, full 2.1 attention span (0..=31): unresolved, in every generic spelling.
        for stamp in ["qwen_image", "qwen-image", "Qwen-Image", "QwenImage"] {
            for field in ["ss_base_model_version", "modelspec.architecture"] {
                assert_eq!(
                    detect_lora_family(&header(json!({ field: stamp }), &attention(0..32))),
                    None,
                    "{field}={stamp:?} attention-only 0..32 must be unresolved"
                );
            }
        }
        // Generic stamp + a block index >= 32 (2512's 60-block depth) -> qwen-image.
        for blocks in [0..33, 32..33, 0..60] {
            assert_eq!(
                detect_lora_family(&header(
                    json!({ "ss_base_model_version": "qwen_image" }),
                    &attention(blocks.clone())
                ))
                .as_deref(),
                Some("qwen-image"),
                "generic stamp, blocks {blocks:?}"
            );
        }
        // Generic stamp + a 2512-only module (all indices < 32) -> qwen-image.
        for module in [
            "transformer.transformer_blocks.3.attn.add_q_proj.lora_A.weight",
            "transformer.transformer_blocks.3.img_mlp.net.0.proj.lora_A.weight",
            "transformer.transformer_blocks.3.txt_mlp.net.2.lora_A.weight",
            "transformer.transformer_blocks.3.img_mod.1.lora_A.weight",
            "lora_unet_transformer_blocks_3_attn_add_k_proj.lora_down.weight",
        ] {
            let mut keys = attention(0..4);
            keys.push(module.to_owned());
            assert_eq!(
                detect_lora_family(&header(
                    json!({ "ss_base_model_version": "qwen_image" }),
                    &keys
                ))
                .as_deref(),
                Some("qwen-image"),
                "{module:?}"
            );
        }
        // Version-explicit 2512 stamps keep `qwen-image` on attention-only keys.
        for fields in [
            json!({ "ss_base_model_version": "Qwen-Image-2512" }),
            json!({ "ss_base_model_version": "Qwen/Qwen-Image-2512" }),
            json!({ "modelspec.architecture": "Qwen/Qwen-Image" }),
            json!({ "baseModel": "qwen_image_2512" }),
            json!({ "ss_base_model_version": "Qwen-Image-Edit-2509" }),
            json!({ "family": "qwen-image" }),
        ] {
            assert_eq!(
                detect_lora_family(&header(fields.clone(), &attention(0..4))).as_deref(),
                Some("qwen-image"),
                "{fields}"
            );
        }
    }

    /// sc-24158 (E10): tensor keys overrule a Qwen-Image metadata label that names the wrong
    /// Qwen-Image. ai-toolkit stamps the generic `qwen_image` on every Qwen subclass, so a 2.1
    /// adapter carrying 2.1-only modules is 2.1 whatever the stamp says; a `qwen-image-2-1` label on
    /// 2512-only modules is a contradiction and stays unresolved.
    #[test]
    fn qwen_image_keys_overrule_a_contradicting_qwen_metadata_label() {
        fn header(stamp: &str, keys: &[&str]) -> Value {
            let mut object = serde_json::Map::new();
            object.insert(
                "__metadata__".to_owned(),
                json!({ "ss_base_model_version": stamp }),
            );
            for key in keys {
                object.insert(
                    (*key).to_owned(),
                    json!({"dtype": "BF16", "shape": [8, 1024], "data_offsets": [0, 16384]}),
                );
            }
            Value::Object(object)
        }
        // Generic stamp + a 2.1-only key → 2.1, in both the dotted and flattened spelling.
        for key in [
            "transformer_blocks.0.img_mlp.gate_layer.lora_A.weight",
            "lora_unet_transformer_blocks_0_img_mlp_gate_layer.lora_down.weight",
            "transformer.txt_in.in_layer.lora_A.weight",
        ] {
            assert_eq!(
                detect_lora_family(&header(
                    "qwen_image",
                    &["transformer_blocks.0.attn.to_q.lora_A.weight", key]
                ))
                .as_deref(),
                Some("qwen-image-2-1"),
                "{key:?}"
            );
        }
        // A 2.1 label on 2512-only modules is contradicted by the architecture and resolves to
        // 2512. The API needs that positive detection to refuse a manual 2.1 assignment.
        for key in [
            "transformer_blocks.0.attn.add_q_proj.lora_A.weight",
            "transformer_blocks.0.img_mlp.net.0.proj.lora_A.weight",
            "transformer_blocks.0.txt_mlp.net.2.lora_A.weight",
            "transformer_blocks.0.img_mod.1.lora_A.weight",
            "lora_unet_transformer_blocks_0_attn_add_k_proj.lora_down.weight",
        ] {
            assert_eq!(
                detect_lora_family(&header(
                    "qwen_image_2_1",
                    &["transformer_blocks.0.attn.to_q.lora_A.weight", key]
                )),
                Some("qwen-image".to_owned()),
                "{key:?}"
            );
        }
        // Depth is equally decisive: 2.1 has blocks 0..31, while 2512 owns 32..59. Cover both
        // diffusers dotted and kohya/LyCORIS flattened spellings, including sparse exports.
        for key in [
            "transformer.transformer_blocks.32.attn.to_q.lora_A.weight",
            "transformer_blocks.59.attn.to_out.0.lora_A.weight",
            "lora_unet_transformer_blocks_32_attn_to_q.lora_down.weight",
            "lycoris_transformer_blocks_59_attn_to_out_0.lokr_w1",
        ] {
            assert_eq!(
                detect_lora_family(&header(
                    "qwen_image_2_1",
                    &["transformer_blocks.0.attn.to_q.lora_A.weight", key]
                )),
                Some("qwen-image".to_owned()),
                "explicit 2.1 stamp must lose to impossible depth in {key:?}"
            );
        }
        assert_eq!(
            detect_lora_family(&header(
                "qwen_image_2_1",
                &["transformer.transformer_blocks.31.attn.to_q.lora_A.weight"]
            )),
            Some("qwen-image-2-1".to_owned()),
            "the last valid 2.1 block must keep the explicit 2.1 family"
        );
        // No architecture-exclusive key (attention only): a version-explicit label stands; the
        // generic `qwen_image` stamp does not (see the sc-24163 test below).
        let attention = ["transformer_blocks.0.attn.to_q.lora_A.weight"];
        assert_eq!(
            detect_lora_family(&header("Qwen-Image-2512", &attention)).as_deref(),
            Some("qwen-image")
        );
        assert_eq!(
            detect_lora_family(&header("qwen_image_2_1", &attention)).as_deref(),
            Some("qwen-image-2-1")
        );
        // Agreeing evidence is untouched: 2512 label + 2512 keys, 2.1 label + 2.1 keys.
        assert_eq!(
            detect_lora_family(&header(
                "qwen_image",
                &["transformer_blocks.0.attn.add_q_proj.lora_A.weight"]
            ))
            .as_deref(),
            Some("qwen-image")
        );
        assert_eq!(
            detect_lora_family(&header(
                "qwen_image_2_1",
                &["transformer_blocks.0.img_mlp.gate_layer.lora_A.weight"]
            ))
            .as_deref(),
            Some("qwen-image-2-1")
        );
        // Other families' metadata is never rewritten by Qwen keys.
        assert_eq!(
            detect_lora_family(&header(
                "flux",
                &["transformer_blocks.0.img_mlp.gate_layer.lora_A.weight"]
            ))
            .as_deref(),
            Some("flux")
        );
    }

    /// Every `transformer_blocks.<n>.<module>.<suffix>` key for blocks `0..blocks`, under `prefix`.
    fn qwen_block_keys(prefix: &str, blocks: usize, modules: &[&str], suffix: &str) -> Vec<String> {
        (0..blocks)
            .flat_map(|block| {
                modules.iter().map(move |module| {
                    format!("{prefix}transformer_blocks.{block}.{module}{suffix}")
                })
            })
            .collect()
    }

    /// Kohya-flattened twin of [`qwen_block_keys`]: dots in the module path become `_`.
    fn qwen_block_keys_flattened(prefix: &str, blocks: usize, modules: &[&str]) -> Vec<String> {
        (0..blocks)
            .flat_map(|block| {
                modules.iter().map(move |module| {
                    format!(
                        "{prefix}transformer_blocks_{block}_{}.lora_down.weight",
                        module.replace('.', "_")
                    )
                })
            })
            .collect()
    }

    fn detect_keys(keys: &[String]) -> Option<String> {
        let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        detect_lora_family(&header_from_keys(&refs))
    }

    const QWEN_2_1_ATTENTION: [&str; 4] = ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"];
    const QWEN_2_1_MLP: [&str; 3] = ["img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"];

    /// sc-24158 (E10): a metadata-less Qwen-Image 2.1 LoRA is recognised by its 2.1-only module
    /// names in every exporter spelling — diffusers/PEFT dotted (with and without the
    /// `transformer.` / `diffusion_model.` / `base_model.model.` heads) and kohya/LyCORIS flattened.
    /// Before this the dotted MLP keys landed in the dual-stream MmDit bucket and the 32-block span
    /// fell through `disambiguate_mm_dit` as `None`.
    #[test]
    fn metadata_less_qwen_image_2_1_keys_resolve_to_qwen_image_2_1() {
        let mut modules = QWEN_2_1_ATTENTION.to_vec();
        modules.extend(QWEN_2_1_MLP);
        for prefix in [
            "",
            "transformer.",
            "diffusion_model.",
            "base_model.model.",
            "base_model.model.transformer.",
        ] {
            for suffix in [".lora_A.weight", ".lora_down.weight", ".lokr_w1"] {
                let keys = qwen_block_keys(prefix, 32, &modules, suffix);
                assert_eq!(
                    detect_keys(&keys).as_deref(),
                    Some("qwen-image-2-1"),
                    "{prefix:?} … {suffix:?}"
                );
            }
            // A sparse adapter: ONE gate-layer key is enough (the Krea/Anima unique-key precedent).
            let sparse = vec![format!(
                "{prefix}transformer_blocks.7.img_mlp.gate_layer.lora_A.weight"
            )];
            assert_eq!(detect_keys(&sparse).as_deref(), Some("qwen-image-2-1"));
        }
        for prefix in ["lora_unet_", "lora_transformer_", "lycoris_"] {
            let keys = qwen_block_keys_flattened(prefix, 32, &modules);
            assert_eq!(
                detect_keys(&keys).as_deref(),
                Some("qwen-image-2-1"),
                "{prefix:?}"
            );
            let sparse = vec![format!(
                "{prefix}transformer_blocks_0_img_mlp_gate_layer.lora_down.weight"
            )];
            assert_eq!(detect_keys(&sparse).as_deref(), Some("qwen-image-2-1"));
        }
        // The 2.1-only GLOBAL modules (two-layer `txt_in`, shared top-level `modulation.1`) are
        // markers on their own, in every spelling — e.g. an attention LoRA that also trains them.
        for global in ["txt_in.in_layer", "txt_in.out_layer", "modulation.1"] {
            let flat = global.replace('.', "_");
            for key in [
                format!("{global}.lora_A.weight"),
                format!("transformer.{global}.lora_A.weight"),
                format!("diffusion_model.{global}.lora_down.weight"),
                format!("base_model.model.{global}.lora_A.weight"),
                format!("lora_unet_{flat}.lora_down.weight"),
                format!("lycoris_{flat}.lokr_w1"),
            ] {
                let mut keys =
                    qwen_block_keys("transformer.", 32, &QWEN_2_1_ATTENTION, ".lora_A.weight");
                keys.push(key.clone());
                assert_eq!(
                    detect_keys(&keys).as_deref(),
                    Some("qwen-image-2-1"),
                    "{key:?}"
                );
            }
        }
    }

    /// sc-24158: the 2.1 markers never claim a 2512 adapter or a lookalike from another family.
    /// 2512's MLP is `img_mlp.net.0.proj` / `img_mlp.net.2` and it has no `txt_in.in_layer` /
    /// top-level `modulation.1`; `modulation.1` is a substring of `adaLN_modulation.1` (Z-Image,
    /// FLUX.2), so the global markers must be anchored, and FLUX's `time_in.in_layer` is not
    /// `txt_in.in_layer`.
    #[test]
    fn qwen_image_2512_keys_still_resolve_to_qwen_image_not_2_1() {
        let modules_2512 = [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "attn.add_q_proj",
            "attn.add_k_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
            "img_mlp.net.0.proj",
            "img_mlp.net.2",
            "txt_mlp.net.0.proj",
            "txt_mlp.net.2",
            "img_mod.1",
            "txt_mod.1",
        ];
        for prefix in ["", "transformer.", "diffusion_model."] {
            let keys = qwen_block_keys(prefix, 60, &modules_2512, ".lora_A.weight");
            assert!(!keys.iter().any(|key| is_qwen_image_2_1_key(key)));
            assert_eq!(
                detect_keys(&keys).as_deref(),
                Some("qwen-image"),
                "{prefix:?}"
            );
        }
        let flattened = qwen_block_keys_flattened("lora_unet_", 60, &modules_2512);
        assert!(!flattened.iter().any(|key| is_qwen_image_2_1_key(key)));
        assert_eq!(detect_keys(&flattened).as_deref(), Some("qwen-image"));
        // 2512 attention-only, but its joint-attention `add_*` projections (absent from 2.1) put
        // it in the MmDit bucket and the block span reaches past anything 2.1 has: `qwen-image`
        // is a legitimate key-based conclusion.
        let attention_2512 = qwen_block_keys(
            "transformer.",
            60,
            &[
                "attn.to_q",
                "attn.to_k",
                "attn.to_v",
                "attn.add_q_proj",
                "attn.add_k_proj",
            ],
            ".lora_A.weight",
        );
        assert_eq!(detect_keys(&attention_2512).as_deref(), Some("qwen-image"));
        for lookalike in [
            "diffusion_model.final_layer.adaLN_modulation.1.lora_A.weight",
            "lora_unet_final_layer_adaLN_modulation_1.lora_down.weight",
            "layers.0.adaLN_modulation.1.lora_A.weight",
            "time_in.in_layer.lora_A.weight",
            "lora_unet_time_in_in_layer.lora_down.weight",
            "double_blocks.0.img_mlp.0.lora_A.weight",
            "transformer_blocks.0.img_mlp.net.0.proj.lora_A.weight",
            "lora_unet_transformer_blocks_0_img_mlp_net_0_proj.lora_down.weight",
            "txt_in.lora_A.weight",
            "transformer_blocks.0.img_mod.1.lora_A.weight",
        ] {
            assert!(!is_qwen_image_2_1_key(lookalike), "{lookalike:?}");
        }
    }

    /// sc-24158 (E10): an attention-only metadata-less adapter over ≤32 blocks carries nothing
    /// that separates Qwen-Image 2.1 from a sparse 2512 adapter, so it stays family-UNRESOLVED
    /// (the user picks) — never auto-labelled `qwen-image`.
    #[test]
    fn attention_only_qwen_shaped_lora_within_32_blocks_is_unresolved() {
        for prefix in ["", "transformer.", "diffusion_model."] {
            let keys = qwen_block_keys(prefix, 32, &QWEN_2_1_ATTENTION, ".lora_A.weight");
            assert_eq!(detect_keys(&keys), None, "{prefix:?}");
        }
        let flattened = qwen_block_keys_flattened("lora_unet_", 32, &QWEN_2_1_ATTENTION);
        assert_eq!(detect_keys(&flattened), None);
        // Even a 60-block attention-only span with NO 2512-only module is not claimed: the bare
        // `attn.to_*` layout is shared by Krea and other single-stream DiTs.
        let deep = qwen_block_keys("transformer.", 60, &QWEN_2_1_ATTENTION, ".lora_A.weight");
        assert_eq!(detect_keys(&deep), None);
    }

    #[test]
    fn a_retired_lora_is_not_usable_on_retained_or_legacy_models() {
        for lora in [
            json!({"id":"old_lora","family":"mage_flow"}),
            json!({"id":"old_lora","baseModel":"lens_turbo"}),
            json!({"id":"old_lora","family":"boogu"}),
        ] {
            for model_family in [None, Some("mage-flow"), Some("qwen-image")] {
                let error = validate_lora_compatibility(
                    std::slice::from_ref(&lora),
                    model_family,
                    "image",
                    Some("qwen_image"),
                )
                .unwrap_err();
                assert!(error.contains("no longer supported"), "{error}");
            }
        }
    }

    // ---- adapter `__metadata__` rank / alpha (sc-14057) ---------------------------------------

    fn header_with_metadata(metadata: Value) -> Value {
        let mut object = serde_json::Map::new();
        object.insert("__metadata__".to_owned(), metadata);
        object.insert(
            "transformer_blocks.0.attn.to_q.lora_A.weight".to_owned(),
            json!({"dtype": "BF16", "shape": [8, 1024], "data_offsets": [0, 16384]}),
        );
        Value::Object(object)
    }

    #[test]
    fn reads_rank_and_alpha_from_the_sceneworks_trainer_stamp() {
        // The MLX/candle trainers write string values (the safetensors metadata map is
        // string-valued), and alpha may legitimately differ from rank.
        let header = header_with_metadata(json!({
            "networkType": "lokr",
            "rank": "16",
            "alpha": "32",
        }));
        let meta = read_adapter_metadata(&header);
        assert_eq!(meta.network_type.as_deref(), Some("lokr"));
        assert_eq!(meta.rank, Some(16));
        assert_eq!(meta.alpha, Some(32.0));
    }

    #[test]
    fn ideogram_46_refuses_conflicting_packed_peft_base_provenance() {
        let header = |packed: Value| {
            json!({
                "__metadata__": {
                    "family": "ideogram-4-6-dev",
                    "lora_adapter_metadata": packed.to_string()
                },
                "transformer.layers.0.attention.to_q.lora_A.weight": {"shape": [4, 4608]},
                "transformer.layers.0.attention.to_q.lora_B.weight": {"shape": [4608, 4]}
            })
        };
        let exact = "ideogram-ai/Ideogram-4.6-dev";
        assert!(validate_ideogram_46_adapter_header(&header(json!({
            "transformer.base_model_name_or_path": exact
        })))
        .is_ok());
        for provenance in [
            json!({"transformer.base_model_name_or_path": "ideogram"}),
            json!({"base_model_name_or_path": "Qwen/Qwen-Image"}),
            json!({"transformer.base_model_name_or_path": exact, "base_model_name_or_path": "ideogram"}),
        ] {
            assert!(validate_ideogram_46_adapter_header(&header(provenance)).is_err());
        }
    }

    #[test]
    fn reads_rank_and_alpha_from_the_kohya_and_peft_conventions() {
        let kohya = header_with_metadata(json!({
            "ss_network_module": "networks.lora",
            "ss_network_dim": "64",
            "ss_network_alpha": "32",
        }));
        let meta = read_adapter_metadata(&kohya);
        assert_eq!(meta.network_type.as_deref(), Some("lora"));
        assert_eq!(meta.rank, Some(64));
        assert_eq!(meta.alpha, Some(32.0));

        // LyCORIS under kohya: `ss_network_module` names no algo (`lycoris.kohya`), so the type
        // comes from the `ss_network_args` blob — this is how a third-party Mage **LoKr** arrives.
        let lycoris = header_with_metadata(json!({
            "ss_network_module": "lycoris.kohya",
            "ss_network_args": "{\"algo\": \"lokr\", \"factor\": \"-1\"}",
            "ss_network_dim": "16",
        }));
        let meta = read_adapter_metadata(&lycoris);
        assert_eq!(meta.network_type.as_deref(), Some("lokr"));
        assert_eq!(meta.rank, Some(16));
        assert_eq!(meta.alpha, None);

        // …and with no algo to read, nothing is guessed.
        let bare_lycoris = header_with_metadata(json!({ "ss_network_module": "lycoris.kohya" }));
        assert_eq!(read_adapter_metadata(&bare_lycoris).network_type, None);

        // diffusers `save_lora_adapter` / raw PEFT: no top-level keys at all, real JSON numbers
        // inside the `lora_adapter_metadata` blob (sc-5513).
        let peft = header_with_metadata(json!({
            "format": "pt",
            "lora_adapter_metadata": "{\"r\": 8, \"lora_alpha\": 16, \"target_modules\": [\"to_q\"]}",
        }));
        let meta = read_adapter_metadata(&peft);
        assert_eq!(meta.rank, Some(8));
        assert_eq!(meta.alpha, Some(16.0));
        assert_eq!(meta.network_type, None);
    }

    /// 🔴 The omitted case, handled explicitly: a file that declares no rank/alpha records NONE of
    /// them. Nothing may back-fill `alpha` from `rank` (the loader's last-resort scaling fallback
    /// is not a fact about the file) or invent a rank from a factor shape.
    #[test]
    fn an_adapter_that_declares_no_rank_or_alpha_records_neither() {
        for metadata in [
            json!({ "format": "pt" }),
            json!({}),
            // rank present, alpha absent — alpha must NOT inherit rank.
            json!({ "networkType": "lora", "rank": "8" }),
        ] {
            let declares_rank = metadata.get("rank").is_some();
            let meta = read_adapter_metadata(&header_with_metadata(metadata.clone()));
            assert_eq!(meta.alpha, None, "alpha must stay absent for {metadata}");
            if !declares_rank {
                assert_eq!(meta.rank, None, "rank must stay absent for {metadata}");
                assert!(meta.is_empty(), "{metadata} should read as no declaration");
            } else {
                assert_eq!(meta.rank, Some(8));
            }
        }
        // A header with no `__metadata__` block at all.
        let bare = header_from_keys(&["transformer_blocks.0.attn.to_q.lora_A.weight"]);
        let mut object = bare.as_object().cloned().unwrap();
        object.remove("__metadata__");
        assert!(read_adapter_metadata(&Value::Object(object)).is_empty());
    }

    /// A non-positive or unparseable rank can only poison a scaling denominator, so it is treated
    /// as absent. A zero *alpha* is a legitimate scale-0 adapter and is kept.
    #[test]
    fn a_degenerate_rank_is_dropped_but_a_zero_alpha_is_kept() {
        let meta = read_adapter_metadata(&header_with_metadata(json!({
            "rank": "0",
            "alpha": "0",
        })));
        assert_eq!(meta.rank, None);
        assert_eq!(meta.alpha, Some(0.0));

        let meta = read_adapter_metadata(&header_with_metadata(json!({ "rank": "not-a-number" })));
        assert_eq!(meta.rank, None);
    }

    // ---- the post-download inspector + manifest writer (sc-14057) ------------------------------

    /// Write a minimal valid safetensors file carrying `metadata` and `keys`.
    fn write_adapter_file(path: &Path, metadata: &str, keys: &[&str]) {
        let tensors: Vec<String> = keys
            .iter()
            .map(|key| format!(r#""{key}":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#))
            .collect();
        let header = format!(r#"{{"__metadata__":{metadata},{}}}"#, tensors.join(","));
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0u8; 4]);
        fs::write(path, bytes).expect("write adapter");
    }

    /// 🔴 The ingest-route asymmetry this closes: the API records `networkType`/`rank`/`alpha` from
    /// the *source file*, which a URL/repo import does not have when the job is queued. The worker
    /// re-reads the landed download through this dir-level inspector, so the same adapter is
    /// described identically whichever route brought it in.
    #[test]
    fn the_post_download_inspector_reads_family_and_declared_metadata_from_a_dir() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_adapter_file(
            &dir.path().join("adapter.safetensors"),
            r#"{"family":"mage_flow","networkType":"lokr","rank":"16","alpha":"32"}"#,
            &["transformer_blocks.0.attn.to_q.lokr_w1"],
        );

        let (family, meta) = inspect_adapter_in_dir(dir.path()).expect("inspect");
        assert_eq!(family.as_deref(), Some("mage-flow"));
        assert_eq!(meta.network_type.as_deref(), Some("lokr"));
        assert_eq!(meta.rank, Some(16));
        assert_eq!(meta.alpha, Some(32.0));

        // A directory with no safetensors is not an error — it is simply no evidence.
        let empty = tempfile::tempdir().expect("tempdir");
        let (family, meta) = inspect_adapter_in_dir(empty.path()).expect("inspect");
        assert_eq!(family, None);
        assert!(meta.is_empty());
    }

    /// The URL/repo route end to end at the manifest seam: the entry the API queued carries no
    /// declared metadata (no file existed yet), and the writer fills in exactly what the downloaded
    /// adapter states — nothing more.
    #[test]
    fn a_url_route_manifest_entry_gains_the_downloaded_adapters_declared_metadata() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_adapter_file(
            &dir.path().join("adapter.safetensors"),
            r#"{"networkType":"lokr","rank":"16"}"#,
            &["transformer_blocks.0.attn.to_q.lokr_w1"],
        );

        // Exactly the shape `queue_lora_import_job` emits for a `sourceUrl` import: no
        // `networkType` / `rank` / `alpha`, because `read_adapter_metadata` had no file to read.
        let mut entry = json!({
            "id": "mage_flow_realism",
            "name": "Realism",
            "source": { "provider": "url", "url": "https://example.test/realism.safetensors" },
        })
        .as_object()
        .cloned()
        .expect("object");
        assert!(!entry.contains_key("networkType"));

        let (_, meta) = inspect_adapter_in_dir(dir.path()).expect("inspect");
        apply_adapter_metadata_to_manifest_entry(&mut entry, &meta);

        assert_eq!(
            entry.get("networkType").and_then(Value::as_str),
            Some("lokr")
        );
        assert_eq!(entry.get("rank").and_then(Value::as_u64), Some(16));
        // 🔴 The file declares no alpha, so the entry records none — it does NOT inherit `rank`.
        assert!(
            !entry.contains_key("alpha"),
            "alpha must stay absent, not inherit rank: {entry:?}"
        );
    }

    /// The writer never rewrites a value the entry already carries — matching the `family`
    /// reconcile it sits beside. A local-file import that already recorded these facts at queue
    /// time keeps them when the worker re-reads the copied file.
    #[test]
    fn the_manifest_writer_does_not_overwrite_already_recorded_facts() {
        let mut entry = json!({ "networkType": "lora", "rank": 8, "alpha": 4.0 })
            .as_object()
            .cloned()
            .expect("object");
        apply_adapter_metadata_to_manifest_entry(
            &mut entry,
            &AdapterFileMetadata {
                network_type: Some("lokr".to_owned()),
                rank: Some(64),
                alpha: Some(128.0),
                ..Default::default()
            },
        );
        assert_eq!(
            entry.get("networkType").and_then(Value::as_str),
            Some("lora")
        );
        assert_eq!(entry.get("rank").and_then(Value::as_u64), Some(8));
        assert_eq!(entry.get("alpha").and_then(Value::as_f64), Some(4.0));

        // …and an adapter that declares nothing adds no keys at all.
        let mut entry = json!({ "id": "x" }).as_object().cloned().expect("object");
        apply_adapter_metadata_to_manifest_entry(&mut entry, &AdapterFileMetadata::default());
        assert_eq!(
            entry.len(),
            1,
            "no declaration must write no keys: {entry:?}"
        );
    }

    #[test]
    fn detects_krea_projector_scale_lora() {
        // The real failing upload: a Krea 2 `text_fusion.projector` scale LoRA in
        // diffusers format ships only two tensors and empty metadata. It can never
        // reach `MIN_KEY_MATCHES`, but `text_fusion` is krea-unique, so the
        // unique-key pre-check identifies it. The label must be the verbatim
        // `krea_2` the catalog/trainer use (import reconciliation compares it raw).
        let header = header_from_keys(&[
            "transformer.text_fusion.projector.lora_A.weight",
            "transformer.text_fusion.projector.lora_B.weight",
        ]);

        assert_eq!(detect_lora_family(&header).as_deref(), Some("krea_2"));
    }

    #[test]
    fn detects_native_aitoolkit_krea_lora_by_txtfusion_namespace() {
        // Real ai-toolkit Krea shape (e.g. Afterlight_v1.safetensors): 28 denoiser
        // blocks plus two layerwise and two refiner text-fusion blocks, each adapting
        // the five gated-attention and three SwiGLU projections. The raw checkpoint
        // names use `blocks`/`txtfusion` + `wq`/`wk`/`wv`/`wo` instead of diffusers'
        // `transformer_blocks`/`text_fusion` + `to_q`/`to_k`/`to_v`/`to_out`.
        let modules = [
            "attn.gate",
            "attn.wk",
            "attn.wo",
            "attn.wq",
            "attn.wv",
            "mlp.down",
            "mlp.gate",
            "mlp.up",
        ];
        let roles = ["lora_A.weight", "lora_B.weight"];
        let mut keys = Vec::new();
        for block in 0..28 {
            for module in modules {
                for role in roles {
                    keys.push(format!("diffusion_model.blocks.{block}.{module}.{role}"));
                }
            }
        }

        // The BFL-like block stack is not unique enough on its own. Preserve the
        // detector's conservative contract: without Krea's exclusive namespace it
        // stays inconclusive instead of risking a confident wrong-family rejection.
        let block_only = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&block_only), None);

        for stack in ["layerwise_blocks", "refiner_blocks"] {
            for block in 0..2 {
                for module in modules {
                    for role in roles {
                        keys.push(format!(
                            "diffusion_model.txtfusion.{stack}.{block}.{module}.{role}"
                        ));
                    }
                }
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("krea_2"));
    }

    #[test]
    fn detects_krea_by_gated_attention() {
        // A community krea LoRA that adapts the gated single-stream attention carries
        // `attn.to_gate`, a projection no other family exposes.
        let mut keys = Vec::new();
        for block in 0..28 {
            for module in [
                "attn.to_q",
                "attn.to_k",
                "attn.to_v",
                "attn.to_gate",
                "attn.to_out.0",
            ] {
                keys.push(format!(
                    "transformer.transformer_blocks.{block}.{module}.lora_A.weight"
                ));
                keys.push(format!(
                    "transformer.transformer_blocks.{block}.{module}.lora_B.weight"
                ));
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("krea_2"));
    }

    #[test]
    fn detects_krea_by_metadata() {
        let mut object = serde_json::Map::new();
        object.insert(
            "__metadata__".to_owned(),
            json!({"modelspec.architecture": "krea-2-raw"}),
        );
        object.insert(
            "transformer.transformer_blocks.0.attn.to_q.lora_A.weight".to_owned(),
            json!({"dtype": "F16", "shape": [16, 1024], "data_offsets": [0, 32768]}),
        );
        let header = Value::Object(object);

        assert_eq!(detect_lora_family(&header).as_deref(), Some("krea_2"));
    }

    #[test]
    fn detects_sceneworks_trained_krea_lora_by_family_stamp() {
        // A LoRA trained IN SceneWorks by the (candle/MLX) Krea trainer. Verified against real
        // on-disk output: the header stamps `family: krea_2` + `baseModel: krea_2_raw`, and the
        // default target set (`to_q`/`to_k`/`to_v`/`to_out.0`) produces bare `transformer_blocks.
        // <n>.attn.*` keys. Those keys hit NO bucket signature (bare `transformer_blocks.`, not the
        // dotted `transformer.transformer_blocks.` the buckets require) and carry no `text_fusion`/
        // `to_gate` unique key, so before this fix the LoRA was left undetected. The `family` stamp is
        // now the authoritative signal.
        let mut object = serde_json::Map::new();
        object.insert(
            "__metadata__".to_owned(),
            json!({
                "family": "krea_2",
                "baseModel": "krea_2_raw",
                "networkType": "lora",
                "rank": "8",
                "alpha": "8",
            }),
        );
        for block in 0..28 {
            for module in ["to_q", "to_k", "to_v", "to_out.0"] {
                for role in ["lora_A.weight", "lora_B.weight"] {
                    object.insert(
                        format!("transformer_blocks.{block}.attn.{module}.{role}"),
                        json!({"dtype": "BF16", "shape": [8, 1024], "data_offsets": [0, 16384]}),
                    );
                }
            }
        }
        let header = Value::Object(object);

        assert_eq!(detect_lora_family(&header).as_deref(), Some("krea_2"));

        // The `baseModel` id alone (no `family` stamp) also resolves via the architecture matcher —
        // covers older/third-party SceneWorks-lineage files that recorded only the trained base.
        let base_only = json!({
            "__metadata__": { "baseModel": "krea_2_raw" },
            "transformer_blocks.0.attn.to_q.lora_A.weight":
                {"dtype": "BF16", "shape": [8, 1024], "data_offsets": [0, 16384]},
        });
        assert_eq!(detect_lora_family(&base_only).as_deref(), Some("krea_2"));
    }

    // ---- Anima (epic 10512, sc-10521) --------------------------------------------------------------

    /// The 448-target DiT surface (16 per block) as the official Anima LoRAs spell it (ComfyUI
    /// `diffusion_model.` prefix, PEFT `lora_A`/`lora_B`, original Cosmos module names).
    fn anima_dit_keys(blocks: usize) -> Vec<String> {
        let mut keys = Vec::new();
        for b in 0..blocks {
            for attn in ["self_attn", "cross_attn"] {
                for proj in ["q_proj", "k_proj", "v_proj", "output_proj"] {
                    for role in ["lora_A.weight", "lora_B.weight"] {
                        keys.push(format!("diffusion_model.blocks.{b}.{attn}.{proj}.{role}"));
                    }
                }
            }
            for layer in ["mlp.layer1", "mlp.layer2"] {
                for role in ["lora_A.weight", "lora_B.weight"] {
                    keys.push(format!("diffusion_model.blocks.{b}.{layer}.{role}"));
                }
            }
            // The Cosmos adaLN-modulation down/up pairs — the Anima-unique discriminator.
            for adaln in [
                "adaln_modulation_self_attn",
                "adaln_modulation_cross_attn",
                "adaln_modulation_mlp",
            ] {
                for updown in ["1", "2"] {
                    for role in ["lora_A.weight", "lora_B.weight"] {
                        keys.push(format!(
                            "diffusion_model.blocks.{b}.{adaln}.{updown}.{role}"
                        ));
                    }
                }
            }
        }
        keys
    }

    /// The 60-target `AnimaTextConditioner` surface (10 per block) the turbo LoRA adds.
    fn anima_adapter_keys(blocks: usize) -> Vec<String> {
        let mut keys = Vec::new();
        for b in 0..blocks {
            for attn in ["self_attn", "cross_attn"] {
                for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                    for role in ["lora_A.weight", "lora_B.weight"] {
                        keys.push(format!(
                            "diffusion_model.llm_adapter.blocks.{b}.{attn}.{proj}.{role}"
                        ));
                    }
                }
            }
            for m in ["mlp.0", "mlp.2"] {
                for role in ["lora_A.weight", "lora_B.weight"] {
                    keys.push(format!("diffusion_model.llm_adapter.blocks.{b}.{m}.{role}"));
                }
            }
        }
        keys
    }

    #[test]
    fn detects_anima_style_lora_dit_only() {
        // `anima-greg-rutkowski-style` shape: 448 DiT targets, ZERO `llm_adapter` — so it is caught
        // by the `Bucket::Anima` signature on its Cosmos adaLN markers, NOT the unique-key path. A
        // signature that required `llm_adapter` would misclassify this file (the crux of sc-10521).
        let keys = anima_dit_keys(28);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header).as_deref(), Some("anima"));
    }

    #[test]
    fn detects_anima_turbo_lora_with_adapter() {
        // `anima-turbo-lora-v0.2` shape: 448 DiT + 60 `llm_adapter` = 508 targets. The `llm_adapter`
        // key identifies it via the unique-key fast path.
        let mut keys = anima_dit_keys(28);
        keys.extend(anima_adapter_keys(6));
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header).as_deref(), Some("anima"));
    }

    #[test]
    fn detects_sparse_anima_lokr_via_llm_adapter() {
        // A sparse LoKr that touches only a couple conditioner modules (below the MIN_KEY_MATCHES=4
        // marker floor) — the Ideogram-LoKr precedent where a below-floor adapter went undetected.
        // The `llm_adapter` unique key identifies it regardless of the floor. LyCORIS `lokr_*` factors.
        let header = header_from_keys(&[
            "diffusion_model.llm_adapter.blocks.0.self_attn.q_proj.lokr_w1",
            "diffusion_model.llm_adapter.blocks.0.self_attn.q_proj.lokr_w2",
        ]);
        assert_eq!(detect_lora_family(&header).as_deref(), Some("anima"));
    }

    #[test]
    fn anima_not_mistaken_for_wan_and_wan_still_detected() {
        // Anima and native/ComfyUI Wan SHARE the `diffusion_model.blocks.` prefix + `.self_attn.`/
        // `.cross_attn.` markers, so the collision must be resolved in Anima's favor for Anima keys...
        let anima = anima_dit_keys(28);
        let anima_header = header_from_keys(&anima.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&anima_header).as_deref(), Some("anima"));
        assert_ne!(
            detect_lora_family(&anima_header).as_deref(),
            Some("wan-video")
        );

        // ...while a genuine native Wan LoRA (`.ffn.`, no Cosmos adaLN) still detects as wan-video.
        let mut wan = Vec::new();
        for b in 0..30 {
            for m in ["self_attn.q", "self_attn.k", "cross_attn.v", "ffn.0"] {
                for role in ["lora_A.weight", "lora_B.weight"] {
                    wan.push(format!("diffusion_model.blocks.{b}.{m}.{role}"));
                }
            }
        }
        let wan_header = header_from_keys(&wan.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(
            detect_lora_family(&wan_header).as_deref(),
            Some("wan-video")
        );
    }

    /// The Cosmos DiT attention/MLP surface WITHOUT the adaLN-modulation targets — the shape an
    /// ordinary (non-official) Anima LoRA has, and the one SceneWorks#1670 reports. `prefix_key`
    /// builds the export spelling under test so every prefix the Wan signatures accept is covered.
    fn anima_attention_only_keys(
        blocks: usize,
        prefix_key: fn(usize, &str, &str) -> String,
    ) -> Vec<String> {
        let mut keys = Vec::new();
        for b in 0..blocks {
            for attn in ["self_attn", "cross_attn"] {
                for proj in ["q_proj", "k_proj", "v_proj", "output_proj"] {
                    for role in ["lora_A.weight", "lora_B.weight"] {
                        keys.push(prefix_key(b, &format!("{attn}.{proj}"), role));
                    }
                }
            }
        }
        keys
    }

    fn comfy_dotted_key(block: usize, module: &str, role: &str) -> String {
        format!("diffusion_model.blocks.{block}.{module}.{role}")
    }

    fn diffusers_dotted_key(block: usize, module: &str, role: &str) -> String {
        format!("transformer.blocks.{block}.{module}.{role}")
    }

    fn kohya_flattened_key(block: usize, module: &str, role: &str) -> String {
        format!(
            "lora_unet_blocks_{block}_{}.{role}",
            module.replace('.', "_")
        )
    }

    #[test]
    fn detects_anima_lora_without_adaln_targets() {
        // SceneWorks#1670: an Anima LoRA that trains only the attention projections carries no
        // `adaln_modulation_*` and no `llm_adapter` key, so neither the adaLN signature nor the
        // unique-key path fires. It has exactly the native/ComfyUI Wan surface — `diffusion_model.
        // blocks.<n>.{self,cross}_attn.…` — and used to be detected as a confident `wan-video`,
        // which hard-rejects the import ("appears to be a wan-video model, but family was declared
        // as anima"). The Cosmos leaf module names (`q_proj`/`output_proj`, never Wan's `.q.`/`.o.`)
        // are what identify it.
        let keys = anima_attention_only_keys(28, comfy_dotted_key);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header).as_deref(), Some("anima"));
    }

    #[test]
    fn detects_anima_lora_without_adaln_targets_in_every_export_spelling() {
        // The same attention-only file as above in the two other prefix spellings a trainer may
        // emit — diffusers (`transformer.blocks.`) and kohya/musubi (`lora_unet_blocks_`). Both
        // prefixes are accepted by a Wan signature, so both would otherwise mis-detect.
        for build in [
            diffusers_dotted_key as fn(usize, &str, &str) -> String,
            kohya_flattened_key as fn(usize, &str, &str) -> String,
        ] {
            let keys = anima_attention_only_keys(28, build);
            let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
            assert_eq!(detect_lora_family(&header).as_deref(), Some("anima"));
        }
    }

    #[test]
    fn detects_kohya_flattened_anima_lora_with_adaln() {
        // A kohya/musubi-flattened Anima LoRA that *does* train the modulation layers. Its
        // `lora_unet_blocks_<n>_…` prefix is the one the kohya Wan signature requires, and its
        // flattened adaLN keys (`…_adaln_modulation_self_attn_1`) even contain `_self_attn_`, so
        // before this fix it scored as Wan while the Anima signature — which accepted only the
        // `diffusion_model.` prefixes — could not see it at all.
        let mut keys = anima_attention_only_keys(28, kohya_flattened_key);
        for b in 0..28 {
            for adaln in [
                "adaln_modulation_self_attn",
                "adaln_modulation_cross_attn",
                "adaln_modulation_mlp",
            ] {
                for updown in ["1", "2"] {
                    for role in ["lora_down.weight", "lora_up.weight"] {
                        keys.push(format!("lora_unet_blocks_{b}_{adaln}_{updown}.{role}"));
                    }
                }
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header).as_deref(), Some("anima"));
    }

    #[test]
    fn contains_delimited_token_requires_a_boundary_on_both_edges() {
        // Leading edge: string start and any non-alphanumeric byte.
        assert!(super::contains_delimited_token("anima", "anima"));
        assert!(super::contains_delimited_token(
            "nvidia/anima_base",
            "anima"
        ));
        assert!(super::contains_delimited_token("a.anima.b", "anima"));
        // Trailing edge: this is the half `contains_token` does not check.
        assert!(!super::contains_delimited_token("animagine", "anima"));
        assert!(!super::contains_delimited_token("org/animatediff", "anima"));
        assert!(super::contains_token("animagine", "anima"));
        // A later delimited occurrence still counts even when an earlier one is glued.
        assert!(super::contains_delimited_token(
            "animatediff-anima",
            "anima"
        ));
        // Multi-byte neighbours read as boundaries rather than panicking on a byte index.
        assert!(super::contains_delimited_token("日anima日", "anima"));
    }

    #[test]
    fn anima_metadata_base_ids_detect_without_tensor_evidence() {
        // A trainer that stamps the Anima training base / weight file names the family outright,
        // so detection never has to lean on the Wan-shaped tensor keys (SceneWorks#1670).
        for value in [
            "anima",
            "anima_base",
            "anima_turbo",
            "anima-aesthetic-v1.0",
            "cosmos-predict2-2b",
            // Org-qualified and path'd spellings. `ss_base_model_version` / `modelspec.architecture`
            // routinely carry a Hugging Face repo id or a relative weight path rather than the bare
            // catalog id, and the anima arm used to be anchored to the START of the value — so every
            // one of these fell through to key detection, where a metadata-less Anima file reads as
            // Wan and the import is hard-rejected (SceneWorks#1670).
            "SceneWorks/anima-turbo",
            "nvidia/anima_base",
            "loras/anima-aesthetic-v1.0.safetensors",
            "models\\anima-base-v1.0.safetensors",
        ] {
            assert_eq!(
                super::metadata_value_to_family(value).as_deref(),
                Some("anima"),
                "{value} should name the anima family"
            );
        }
    }

    #[test]
    fn anima_metadata_match_does_not_swallow_animagine_or_animatediff() {
        // `contains("anima")` would map Animagine XL and AnimateDiff — both SDXL/SD1.5 — onto the
        // anima family and hard-reject legitimate SDXL LoRAs, so the match is token-bounded.
        // Neither names a family (an inconclusive `None` keeps the user's declared family), and
        // crucially neither is claimed as `anima`.
        assert_eq!(super::metadata_value_to_family("animagine-xl-3.1"), None);
        assert_eq!(super::metadata_value_to_family("animatediff"), None);
        assert_eq!(
            super::metadata_value_to_family("sdxl_animagine_v3").as_deref(),
            Some("sdxl")
        );
        // The trailing edge is what rules these out, so it has to survive the org prefix that the
        // leading edge now tolerates — otherwise widening the arm to accept `nvidia/anima_base`
        // would swallow `cagliostrolab/animagine-xl-3.1` along with it.
        assert_eq!(
            super::metadata_value_to_family("cagliostrolab/animagine-xl-3.1"),
            None
        );
        assert_eq!(
            super::metadata_value_to_family("guoyww/animatediff-motion-adapter-v1-5-2"),
            None
        );
    }

    #[test]
    fn anima_family_metadata_mappings() {
        assert_eq!(super::model_adapter_for_family("anima"), Some("anima"));
        assert_eq!(
            super::model_capabilities_for_type_and_family("image", "anima"),
            vec!["text_to_image"]
        );
        assert_eq!(
            super::diffusers_class_name_to_family("AnimaModularPipeline").as_deref(),
            Some("anima")
        );
        // The stored/canonical family token round-trips unchanged.
        assert_eq!(super::canonical_lora_family("anima"), "anima");
    }

    /// kohya / musubi-tuner / LyCORIS export of a dual-stream MMDiT (Qwen-Image /
    /// Z-Image) adapter: module paths flattened with underscores behind `prefix`,
    /// carrying LoKr (`lokr_w1`/`lokr_w2`/`alpha`) tensors. Mirrors the real
    /// lycoris-lora file shape from sc-2626.
    fn lycoris_underscore_mmdit_keys(prefix: &str, block_count: usize) -> Vec<String> {
        let mut keys = Vec::new();
        for block in 0..block_count {
            for module in [
                "attn_to_q",
                "attn_to_k",
                "attn_to_v",
                "attn_to_out_0",
                "attn_add_q_proj",
                "attn_add_k_proj",
                "attn_add_v_proj",
                "attn_to_add_out",
                "img_mlp_net_0_proj",
                "img_mlp_net_2",
                "txt_mlp_net_0_proj",
                "txt_mlp_net_2",
            ] {
                let base = format!("{prefix}_transformer_blocks_{block}_{module}");
                keys.push(format!("{base}.lokr_w1"));
                keys.push(format!("{base}.lokr_w2"));
                keys.push(format!("{base}.alpha"));
            }
        }
        keys
    }

    #[test]
    fn detects_lycoris_underscore_qwen_image_lokr() {
        // The real failing upload (sc-2626): a lycoris-lora-exported Qwen-Image LoKr
        // whose keys carry the library's default `lycoris` prefix and underscore-
        // flattened module paths — invisible to the dotted MMDiT signature.
        let keys = lycoris_underscore_mmdit_keys("lycoris", 60);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("qwen-image"));
    }

    #[test]
    fn detects_kohya_underscore_qwen_image() {
        // kohya / musubi-tuner flatten with a `lora_unet` prefix instead.
        let keys = lycoris_underscore_mmdit_keys("lora_unet", 60);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("qwen-image"));
    }

    #[test]
    fn low_underscore_mm_dit_block_count_is_inconclusive() {
        // Same conservative block-count gate as the dotted path: too few blocks to
        // tell Qwen from Z-Image → inconclusive rather than a wrong guess.
        let keys = lycoris_underscore_mmdit_keys("lycoris", 24);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert!(detect_lora_family(&header).is_none());
    }

    /// ComfyUI-distributed dual-stream MMDiT (Qwen-Image / Qwen-Image-Edit) adapter:
    /// the block keys carry NO `transformer.` module prefix (bare `transformer_blocks.
    /// <n>.…`) and use kohya `lora_down`/`lora_up`/`alpha` factorization. Mirrors the
    /// real `Qwen-Image-Lightning-4steps` / `Qwen-Image-Edit-2509-Lightning-4steps`
    /// files (sc-10506).
    fn comfyui_bare_prefix_mmdit_keys(block_count: usize) -> Vec<String> {
        let mut keys = Vec::new();
        for block in 0..block_count {
            for module in [
                "attn.to_q",
                "attn.to_k",
                "attn.to_v",
                "attn.to_out.0",
                "attn.add_q_proj",
                "attn.add_k_proj",
                "attn.add_v_proj",
                "attn.to_add_out",
                "img_mlp.net.0.proj",
                "img_mlp.net.2",
                "txt_mlp.net.0.proj",
                "txt_mlp.net.2",
            ] {
                let base = format!("transformer_blocks.{block}.{module}");
                keys.push(format!("{base}.lora_down.weight"));
                keys.push(format!("{base}.lora_up.weight"));
                keys.push(format!("{base}.alpha"));
            }
        }
        keys
    }

    #[test]
    fn detects_comfyui_bare_prefix_qwen_image() {
        // The real failing rows from sc-10452's external-root scan (sc-10506):
        // `Qwen-Image-Lightning-4steps` and `Qwen-Image-Edit-2509-Lightning-4steps`.
        // Their keys drop the `transformer.` prefix the dotted MMDiT signature used
        // to require, so before the fix both surfaced with no detected family and
        // were offered-then-refused at generate. Both share this key shape and detect
        // as `qwen-image` (Qwen-Image-Edit reuses the Qwen-Image transformer, and
        // Edit models declare `qwen-image` LoRA compatibility).
        let keys = comfyui_bare_prefix_mmdit_keys(60);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("qwen-image"));
    }

    /// Mage's own row in the ComfyUI bare-prefix grammar (sc-14057). Same key shape and kohya
    /// `lora_down`/`lora_up`/`alpha` factorization as the Qwen-Image Lightning files above — the
    /// **only** thing separating the two families is the 12-block span, so this needs its own
    /// assertion: `detects_comfyui_bare_prefix_qwen_image` pins the 60-block end and stays green
    /// even if the Mage arm regresses to `None`.
    ///
    /// Two negatives are asserted in the same grammar so the test discriminates both halves of the
    /// depth rule rather than just "some Mage-ish header resolves": a shorter 0..=10 span (relax
    /// `max_block == 11` to "anything below Qwen" and it goes green) and a sparse span that merely
    /// *reaches* 11 (drop the `blocks.len()` full-span check and it goes green).
    #[test]
    fn detects_comfyui_bare_prefix_mage_flow() {
        let keys = comfyui_bare_prefix_mmdit_keys(MAGE_FLOW_BLOCK_COUNT);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(detect_lora_family(&header).as_deref(), Some("mage-flow"));

        let short = comfyui_bare_prefix_mmdit_keys(MAGE_FLOW_BLOCK_COUNT - 1);
        let header = header_from_keys(&short.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(
            detect_lora_family(&header),
            None,
            "an 11-block bare-prefix adapter must stay inconclusive, not be claimed as Mage"
        );

        // Reaches block 11 but skips most of the span — the shape a partially-trained community
        // export has. Inconclusive, never a confident Mage.
        let sparse: Vec<String> = comfyui_bare_prefix_mmdit_keys(MAGE_FLOW_BLOCK_COUNT)
            .into_iter()
            .filter(|key| {
                ["blocks.0.", "blocks.1.", "blocks.11."]
                    .iter()
                    .any(|marker| key.contains(marker))
            })
            .collect();
        let header = header_from_keys(&sparse.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(
            detect_lora_family(&header),
            None,
            "a sparse bare-prefix span that only reaches block 11 must stay inconclusive"
        );
    }

    #[test]
    fn bare_prefix_attention_only_is_not_mistaken_for_qwen() {
        // A bare-`transformer_blocks.` adapter that trains ONLY attention projections
        // (no dual `img_mlp`/`txt_mlp`, no joint `add_{q,k}_proj`) is the Krea 2 target
        // shape, NOT a dual-stream MMDiT. The relaxed prefix must not swallow it: the
        // dual-stream require-group keeps it out, so it stays inconclusive here (a real
        // Krea file is instead identified by its `family` metadata stamp).
        let mut keys = Vec::new();
        for block in 0..60 {
            for module in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"] {
                keys.push(format!(
                    "transformer_blocks.{block}.{module}.lora_down.weight"
                ));
                keys.push(format!(
                    "transformer_blocks.{block}.{module}.lora_up.weight"
                ));
            }
        }
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert!(detect_lora_family(&header).is_none());
    }

    #[test]
    fn ambiguous_mm_dit_block_count_returns_none() {
        let keys = diffusers_double_stream_keys("transformer", 32);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert!(detect_lora_family(&header).is_none());
    }

    /// Diffusers-format SD3 / SD3.5 LoRA keys. Mirrors a community SD3.5 LoRA
    /// trained via `StableDiffusion3Pipeline.save_lora_weights`: dual-stream joint
    /// attention (`attn.{to_q,to_k,to_v,to_out.0}` image stream +
    /// `attn.{add_q_proj,add_k_proj,add_v_proj,to_add_out}` text stream), the SD3
    /// `ff` / `ff_context` feedforwards and `*_context` norms. When `dual_attention`
    /// is set the first 13 joint blocks also train an `attn2` (sd3.5, not sd3.0).
    fn diffusers_sd3_keys(block_count: usize, dual_attention: bool) -> Vec<String> {
        let mut keys = Vec::new();
        for block in 0..block_count {
            for module in [
                "attn.to_q",
                "attn.to_k",
                "attn.to_v",
                "attn.to_out.0",
                "attn.add_q_proj",
                "attn.add_k_proj",
                "attn.add_v_proj",
                "attn.to_add_out",
                "ff.net.0.proj",
                "ff.net.2",
                "ff_context.net.0.proj",
                "ff_context.net.2",
                "norm1_context.linear",
            ] {
                keys.push(format!(
                    "transformer.transformer_blocks.{block}.{module}.lora_A.weight"
                ));
                keys.push(format!(
                    "transformer.transformer_blocks.{block}.{module}.lora_B.weight"
                ));
            }
            // SD3.5 dual-attention joint blocks (0..=12) add an `attn2` (image-stream
            // self-attention only, no joint `add_*` projections).
            if dual_attention && block <= 12 {
                for module in ["attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0"] {
                    keys.push(format!(
                        "transformer.transformer_blocks.{block}.{module}.lora_A.weight"
                    ));
                    keys.push(format!(
                        "transformer.transformer_blocks.{block}.{module}.lora_B.weight"
                    ));
                }
            }
        }
        keys
    }

    #[test]
    fn detects_sd3_5_large_diffusers() {
        // SD3.5 Large: 38 joint blocks, dual attention in blocks 0..=12.
        let keys = diffusers_sd3_keys(38, true);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("sd3"));
    }

    #[test]
    fn detects_sd3_5_medium_diffusers() {
        // SD3.5 Medium: 24 joint blocks, dual attention in blocks 0..=12.
        let keys = diffusers_sd3_keys(24, true);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("sd3"));
    }

    #[test]
    fn detects_sd3_no_dual_attention_diffusers() {
        // An SD3.0-style / attention-only SD3.5 LoRA without `attn2`: it still has the
        // joint `add_q_proj` + SD3 `ff_context` context keys, so it must detect as sd3
        // and never co-score into the Qwen/Z-Image MMDiT bucket.
        let keys = diffusers_sd3_keys(38, false);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("sd3"));
    }

    #[test]
    fn sd3_attention_only_lora_detects_as_sd3() {
        // A sparse SD3 LoRA that trains ONLY the joint attention projections (the
        // recommended "attention-only" SD3.5 recipe) — no `ff`/`ff_context` — still
        // carries `norm1_context` (the AdaLN-Zero context modulation rides alongside
        // attention) which marks it SD3. Use the `context_embedder` top-level key as
        // the SD3-only anchor, mirroring real attention-only exports.
        let mut keys = Vec::new();
        for block in 0..38 {
            for module in [
                "attn.to_q",
                "attn.to_k",
                "attn.to_v",
                "attn.to_out.0",
                "attn.add_q_proj",
                "attn.add_k_proj",
                "attn.add_v_proj",
                "attn.to_add_out",
            ] {
                keys.push(format!(
                    "transformer.transformer_blocks.{block}.{module}.lora_A.weight"
                ));
                keys.push(format!(
                    "transformer.transformer_blocks.{block}.{module}.lora_B.weight"
                ));
            }
        }
        keys.push("transformer.context_embedder.lora_A.weight".to_owned());
        keys.push("transformer.context_embedder.lora_B.weight".to_owned());
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("sd3"));
    }

    /// kohya / sd-scripts / LyCORIS underscore-flattened SD3 keys behind `prefix`.
    fn underscore_sd3_keys(prefix: &str, block_count: usize) -> Vec<String> {
        let mut keys = Vec::new();
        for block in 0..block_count {
            for module in [
                "attn_to_q",
                "attn_to_k",
                "attn_to_v",
                "attn_to_out_0",
                "attn_add_q_proj",
                "attn_add_k_proj",
                "attn_add_v_proj",
                "attn_to_add_out",
                "ff_net_0_proj",
                "ff_net_2",
                "ff_context_net_0_proj",
                "ff_context_net_2",
                "norm1_context_linear",
            ] {
                let base = format!("{prefix}_transformer_blocks_{block}_{module}");
                keys.push(format!("{base}.lora_down.weight"));
                keys.push(format!("{base}.lora_up.weight"));
            }
        }
        keys
    }

    #[test]
    fn detects_kohya_underscore_sd3() {
        let keys = underscore_sd3_keys("lora_unet", 38);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("sd3"));
    }

    #[test]
    fn detects_lycoris_underscore_sd3() {
        let keys = underscore_sd3_keys("lora_transformer", 24);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("sd3"));
    }

    #[test]
    fn sd3_keys_do_not_detect_as_qwen_or_z_image() {
        // The whole point of a dedicated SD3 bucket: SD3.5 Large has 38 blocks, which
        // is below the Qwen block-count gate (>=39) but above Z-Image's range — under
        // the old Qwen/Z-Image-only MMDiT path it would have been inconclusive. It
        // must now positively resolve to sd3, never to qwen-image or z-image.
        let keys = diffusers_sd3_keys(38, true);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        let detected = detect_lora_family(&header);
        assert_eq!(detected.as_deref(), Some("sd3"));
        assert_ne!(detected.as_deref(), Some("qwen-image"));
        assert_ne!(detected.as_deref(), Some("z-image"));
    }

    #[test]
    fn qwen_image_keys_do_not_detect_as_sd3() {
        // Conversely, a real Qwen-Image LoRA (img_mlp/txt_mlp, no ff_context) must
        // never be swallowed by the new SD3 signature.
        let keys = diffusers_double_stream_keys("transformer", 60);
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("qwen-image"));
    }

    #[test]
    fn detects_sd3_metadata_before_keys() {
        // Metadata-stamped SD3 LoRA (sd-scripts records `ss_base_model_version`).
        for arch in [
            "sd3",
            "sd3.5",
            "sd-3.5-large",
            "stable-diffusion-3.5-large/lora",
            "stable_diffusion_3_medium",
        ] {
            let mut header = header_from_keys(&[
                "transformer.transformer_blocks.0.attn.add_q_proj.lora_A.weight",
                "transformer.transformer_blocks.0.attn.add_q_proj.lora_B.weight",
            ]);
            header["__metadata__"] = json!({ "modelspec.architecture": arch });
            assert_eq!(
                detect_lora_family(&header).as_deref(),
                Some("sd3"),
                "architecture {arch} should map to sd3"
            );
        }
    }

    #[test]
    fn sd3_metadata_not_confused_with_sdxl_or_sd15() {
        // The sd3 metadata branch runs before sdxl / sd1.5; an SDXL or SD1.5 arch
        // string must still resolve to its own family (no bare "sd3" substring).
        let mut sdxl = header_from_keys(&["lora_unet_x.lora_down.weight"]);
        sdxl["__metadata__"] = json!({ "ss_base_model_version": "sdxl_base_v1-0" });
        assert_eq!(detect_lora_family(&sdxl).as_deref(), Some("sdxl"));

        let mut sd15 = header_from_keys(&["lora_unet_x.lora_down.weight"]);
        sd15["__metadata__"] = json!({ "ss_base_model_version": "sd1.5" });
        assert_eq!(detect_lora_family(&sd15).as_deref(), Some("sd1.5"));
    }

    #[test]
    fn sd3_diffusers_class_names_map_to_sd3_family() {
        assert_eq!(
            diffusers_class_name_to_family("StableDiffusion3Pipeline").as_deref(),
            Some("sd3")
        );
        assert_eq!(
            diffusers_class_name_to_family("StableDiffusion3Img2ImgPipeline").as_deref(),
            Some("sd3")
        );
        assert_eq!(
            diffusers_class_name_to_family("StableDiffusion3InpaintPipeline").as_deref(),
            Some("sd3")
        );
    }

    #[test]
    fn sd3_family_maps_to_sd3_adapter_and_image_capabilities() {
        assert_eq!(model_adapter_for_family("sd3"), Some("sd3"));
        assert_eq!(
            model_capabilities_for_type_and_family("image", "sd3"),
            vec!["text_to_image"],
        );
    }

    #[test]
    fn validate_lora_compatibility_accepts_sd3_lora_on_sd3_model() {
        // A community SD3.5 LoRA declares `family: sd3` and applies on an sd3 model.
        assert!(validate_lora_compatibility(
            &[json!({ "id": "s", "family": "sd3" })],
            Some("sd3"),
            "mlx_sd3",
            Some("sd3_5_large"),
        )
        .is_ok());
        // sd3 is NOT base-model-gated (only wan-video is): a LoRA recording a
        // different sd3 base model still applies by family match.
        assert!(validate_lora_compatibility(
            &[json!({ "id": "s", "family": "sd3", "baseModel": "sd3_5_medium" })],
            Some("sd3"),
            "mlx_sd3",
            Some("sd3_5_large"),
        )
        .is_ok());
        // A foreign-family LoRA is still rejected on an sd3 model.
        let err = validate_lora_compatibility(
            &[json!({ "id": "sdxllora", "family": "sdxl" })],
            Some("sd3"),
            "mlx_sd3",
            Some("sd3_5_large"),
        )
        .unwrap_err();
        assert!(err.contains("sdxllora"), "got: {err}");
    }

    #[test]
    fn detects_sdxl() {
        let mut keys = Vec::new();
        for block in 0..10 {
            keys.push(format!(
                "lora_unet_down_blocks_{block}_attentions_0_proj_in.lora_down.weight"
            ));
            keys.push(format!(
                "lora_unet_down_blocks_{block}_attentions_0_proj_in.lora_up.weight"
            ));
        }
        keys.push(
            "lora_te1_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight".to_owned(),
        );
        keys.push(
            "lora_te1_text_model_encoder_layers_0_self_attn_q_proj.lora_up.weight".to_owned(),
        );
        keys.push(
            "lora_te2_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight".to_owned(),
        );
        keys.push(
            "lora_te2_text_model_encoder_layers_0_self_attn_q_proj.lora_up.weight".to_owned(),
        );
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("sdxl"));
    }

    #[test]
    fn detects_sd15() {
        let mut keys = Vec::new();
        for block in 0..10 {
            keys.push(format!(
                "lora_unet_down_blocks_{block}_attentions_0_proj_in.lora_down.weight"
            ));
            keys.push(format!(
                "lora_unet_down_blocks_{block}_attentions_0_proj_in.lora_up.weight"
            ));
        }
        keys.push(
            "lora_te_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight".to_owned(),
        );
        keys.push("lora_te_text_model_encoder_layers_0_self_attn_q_proj.lora_up.weight".to_owned());
        let header = header_from_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>());

        assert_eq!(detect_lora_family(&header).as_deref(), Some("sd1.5"));
    }

    #[test]
    fn empty_header_returns_none() {
        let header = json!({"__metadata__": {"format": "pt"}});
        assert!(detect_lora_family(&header).is_none());
    }

    #[test]
    fn unknown_keys_return_none() {
        let header =
            header_from_keys(&["weird.custom.module.weight", "another.random.tensor.bias"]);
        assert!(detect_lora_family(&header).is_none());
    }

    #[test]
    fn non_object_header_returns_none() {
        let header = json!(["not", "an", "object"]);
        assert!(detect_lora_family(&header).is_none());
    }

    #[test]
    fn diffusers_class_names_map_to_known_families() {
        assert_eq!(
            diffusers_class_name_to_family("ZImagePipeline").as_deref(),
            Some("z-image")
        );
        assert_eq!(
            diffusers_class_name_to_family("QwenImagePipeline").as_deref(),
            Some("qwen-image")
        );
        assert_eq!(
            diffusers_class_name_to_family("FluxPipeline").as_deref(),
            Some("flux")
        );
        assert_eq!(
            diffusers_class_name_to_family("ChromaPipeline").as_deref(),
            Some("chroma")
        );
        assert_eq!(
            diffusers_class_name_to_family("KolorsPipeline").as_deref(),
            Some("kolors")
        );
        assert_eq!(
            diffusers_class_name_to_family("StableDiffusionXLPipeline").as_deref(),
            Some("sdxl")
        );
        assert!(diffusers_class_name_to_family("UnknownCustomPipeline").is_none());
    }

    #[test]
    fn reconcile_detected_family_rejects_mismatches_only() {
        assert_eq!(
            reconcile_detected_family(Some("z-image".to_owned()), Some("z-image".to_owned()))
                .unwrap()
                .as_deref(),
            Some("z-image")
        );
        assert_eq!(
            reconcile_detected_family(None, Some("qwen-image".to_owned()))
                .unwrap()
                .as_deref(),
            Some("qwen-image")
        );
        assert_eq!(
            reconcile_detected_family(Some("wan-video".to_owned()), None)
                .unwrap()
                .as_deref(),
            Some("wan-video")
        );
        assert_eq!(
            reconcile_detected_family(Some("z-image".to_owned()), Some("qwen-image".to_owned()))
                .unwrap_err(),
            FamilyMismatch {
                supplied: "z-image".to_owned(),
                detected: "qwen-image".to_owned(),
            }
        );
    }

    #[test]
    fn reconcile_detected_family_accepts_base_architecture_of_derived_families() {
        // A declared model family whose weights legitimately detect only as a compatible
        // *base* architecture must reconcile (it previously failed every such download /
        // import as a false mismatch), keeping the declared family as the model's identity:
        //   - Chroma (`chroma`) is FLUX.1-derived; metadata-less weights detect as `flux`.
        //   - FLUX.2 [klein] / [dev] carry no variant signature; weights detect as `flux2`.
        let cases = [
            ("chroma", "flux"),
            ("flux2-klein", "flux2"),
            ("flux2_klein", "flux2"),
            ("flux2-dev", "flux2"),
        ];
        for (declared, detected) in cases {
            assert_eq!(
                reconcile_detected_family(Some(declared.to_owned()), Some(detected.to_owned()))
                    .unwrap()
                    .as_deref(),
                Some(canonical_lora_family(declared).as_str()),
                "declared {declared:?} vs detected {detected:?} should keep {declared:?}"
            );
        }
        // Directional: the reverse is NOT a variant relationship, so it stays a mismatch —
        // a plain `flux` weight is not a Chroma, and `flux2` is not FLUX.1 (`flux`).
        assert!(
            reconcile_detected_family(Some("flux".to_owned()), Some("chroma".to_owned())).is_err()
        );
        assert!(
            reconcile_detected_family(Some("flux".to_owned()), Some("flux2".to_owned())).is_err()
        );
        // An unrelated cross-architecture pair is still a confident mismatch.
        assert!(
            reconcile_detected_family(Some("flux2-klein".to_owned()), Some("flux".to_owned()))
                .is_err()
        );
    }

    #[test]
    fn reconcile_detected_family_accepts_training_adapter_base_architecture() {
        // A de-distill training adapter is a LoRA over its base, so its weights detect as the
        // base family; the catalog's own adapter family must still reconcile (and stay the
        // adapter family) rather than fail the download as a mismatch.
        for (declared, detected, kept) in [
            (
                "zimage_training_adapter",
                "z-image",
                "zimage-training-adapter",
            ),
            (
                "minimax_h3_image_training_adapter",
                "minimax-h3-image",
                "minimax-h3-image-training-adapter",
            ),
        ] {
            assert_eq!(
                reconcile_detected_family(Some(declared.to_owned()), Some(detected.to_owned()))
                    .unwrap()
                    .as_deref(),
                Some(kept),
                "declared {declared:?} vs detected {detected:?}"
            );
        }
        // Directional, and tied to the adapter's own base: a declared base is not satisfied by
        // an adapter, and an adapter is not satisfied by some other architecture.
        assert!(reconcile_detected_family(
            Some("z-image".to_owned()),
            Some("zimage_training_adapter".to_owned())
        )
        .is_err());
        assert!(reconcile_detected_family(
            Some("zimage_training_adapter".to_owned()),
            Some("qwen-image".to_owned())
        )
        .is_err());
        assert!(reconcile_detected_family(
            Some("minimax_h3_image_training_adapter".to_owned()),
            Some("minimax-h3".to_owned())
        )
        .is_err());
    }

    fn iris_header(metadata: Value) -> Value {
        json!({
            "__metadata__": metadata,
            "blocks.0.attn.qkv.lora_down.weight": { "dtype": "F32", "shape": [1], "data_offsets": [0, 4] }
        })
    }

    /// sc-25681: an Iris adapter's task stamp (and its base-model stamp, read only alongside it)
    /// is recorded on the imported entry; the family stamp is detected as `iris`; nothing changes
    /// for an adapter without an Iris task stamp.
    #[test]
    fn iris_task_and_base_model_stamps_are_recorded_at_import() {
        let header = iris_header(json!({
            "family": "iris", "irisTask": "generation", "baseModel": "iris_3b", "networkType": "lokr"
        }));
        assert_eq!(detect_lora_family(&header).as_deref(), Some("iris"));
        let metadata = read_adapter_metadata(&header);
        assert_eq!(metadata.iris_task.as_deref(), Some("generation"));
        assert_eq!(metadata.iris_base_model.as_deref(), Some("iris_3b"));
        let mut entry = Map::new();
        apply_adapter_metadata_to_manifest_entry(&mut entry, &metadata);
        assert_eq!(entry["irisTask"], "generation");
        assert_eq!(entry["baseModel"], "iris_3b");
        assert_eq!(entry["networkType"], "lokr");

        // A non-Iris adapter's `baseModel` stamp is NOT newly recorded (no other family changes).
        let other = read_adapter_metadata(&iris_header(json!({ "baseModel": "krea_2_raw" })));
        assert_eq!(other.iris_base_model, None);
        let mut entry = Map::new();
        apply_adapter_metadata_to_manifest_entry(&mut entry, &other);
        assert!(entry.is_empty(), "{entry:?}");
    }

    /// sc-25681: the Iris adapter gate, table-driven over the catalog entry and the file header.
    ///
    /// *Mutation that reds this:* accept a missing `irisTask` on the entry.
    #[test]
    fn iris_adapter_refusal_requires_the_models_task_stamp() {
        let model = json!({ "id": "iris_3b", "loraCompatibility": { "families": ["iris"], "irisTask": "generation" } });
        let stamped = json!({ "family": "iris", "irisTask": "generation", "baseModel": "iris_3b" });
        let good_header = iris_header(stamped.clone());
        let cases: Vec<(Value, Option<Value>, Option<&str>)> = vec![
            (
                json!({ "irisTask": "generation", "baseModel": "iris_3b" }),
                Some(good_header.clone()),
                None,
            ),
            (json!({ "irisTask": "generation" }), None, None),
            (
                json!({}),
                Some(good_header.clone()),
                Some("carries no Iris task stamp"),
            ),
            (
                json!({ "irisTask": "depth" }),
                None,
                Some("Iris depth task"),
            ),
            (
                json!({ "irisTask": "generation", "baseModel": "iris_3b_depth" }),
                None,
                Some("base model iris_3b_depth"),
            ),
            (
                json!({ "irisTask": "generation" }),
                Some(iris_header(json!({ "family": "flux" }))),
                Some("flux family"),
            ),
            (
                json!({ "irisTask": "generation" }),
                Some(iris_header(json!({ "family": "iris" }))),
                Some("carries no Iris task stamp"),
            ),
            (
                json!({ "irisTask": "generation" }),
                Some(iris_header(
                    json!({ "family": "iris", "irisTask": "restoration" }),
                )),
                Some("Iris restoration task"),
            ),
            (
                json!({ "irisTask": "generation" }),
                Some(iris_header(
                    json!({ "family": "iris", "irisTask": "generation", "baseModel": "x" }),
                )),
                Some("base model x"),
            ),
            (
                json!({ "irisTask": "generation" }),
                Some(iris_header(json!({}))),
                Some("carries no Iris task stamp"),
            ),
        ];
        for (lora, header, want) in cases {
            let got = iris_adapter_refusal(&model, "iris_3b", "a", &lora, header.as_ref());
            match want {
                None => assert_eq!(got, None, "{lora} {header:?}"),
                Some(fragment) => assert!(
                    got.as_deref()
                        .is_some_and(|message| message.contains(fragment)),
                    "{lora} {header:?}: {got:?}"
                ),
            }
        }
        // A model with no Iris task is never gated here.
        let plain = json!({ "id": "sdxl", "loraCompatibility": { "families": ["sdxl"] } });
        assert_eq!(
            iris_adapter_refusal(&plain, "sdxl", "a", &json!({}), None),
            None
        );
    }

    #[test]
    fn canonical_lora_family_collapses_krea_spelling_variants() {
        for variant in ["krea_2", "krea-2", "krea2", "KREA2", " Krea-2 "] {
            assert_eq!(
                canonical_lora_family(variant),
                "krea_2",
                "{variant:?} should canonicalize to krea_2"
            );
        }
        // Unrelated families keep their normalized (hyphen) stored token.
        assert_eq!(canonical_lora_family("z_image"), "z-image");
        assert_eq!(canonical_lora_family("Wan-Video"), "wan-video");
        assert_eq!(canonical_lora_family("flux2"), "flux2");
    }

    #[test]
    fn reconcile_detected_family_unifies_krea_spelling_variants() {
        // The reported bug: a UI-supplied `krea-2` (or ai-toolkit's `krea2`) against a
        // detected `krea_2` must reconcile to the canonical `krea_2`, not be rejected.
        for supplied in ["krea-2", "krea2", "KREA_2"] {
            assert_eq!(
                reconcile_detected_family(Some(supplied.to_owned()), Some("krea_2".to_owned()))
                    .unwrap()
                    .as_deref(),
                Some("krea_2"),
                "supplied {supplied:?} vs detected krea_2 should resolve to krea_2"
            );
        }
        // A supplied-only krea variant (detection inconclusive) is canonicalized too.
        assert_eq!(
            reconcile_detected_family(Some("krea-2".to_owned()), None)
                .unwrap()
                .as_deref(),
            Some("krea_2")
        );
        // A genuine cross-family conflict still errors, reporting the raw inputs.
        assert!(
            reconcile_detected_family(Some("flux".to_owned()), Some("krea_2".to_owned())).is_err()
        );
    }

    #[test]
    fn model_manifest_defaults_follow_supported_families() {
        let mut entry = serde_json::Map::new();
        apply_model_manifest_defaults(&mut entry, "video", Some("wan_video"));

        assert_eq!(entry["adapter"], "wan_video");
        assert_eq!(
            entry["capabilities"],
            json!([
                "image_to_video",
                "text_to_video",
                "first_last_frame",
                "extend_clip",
                "video_bridge",
                "replace_person"
            ])
        );
        assert_eq!(entry["loraCompatibility"]["families"], json!(["wan-video"]));
        assert_eq!(entry["downloads"], json!([]));
    }

    #[test]
    fn imported_family_defaults_do_not_restore_unrouted_image_modes() {
        for (family, adapter) in [
            ("chroma", "chroma_diffusers"),
            ("qwen-image", "qwen_image"),
            ("sdxl", "sdxl_diffusers"),
        ] {
            let mut entry = serde_json::Map::new();
            apply_model_manifest_defaults(&mut entry, "image", Some(family));

            assert_eq!(entry["adapter"], adapter, "{family} adapter default");
            assert_eq!(
                entry["capabilities"],
                json!(["text_to_image"]),
                "imported {family} must expose only its routed text-to-image default"
            );
        }
    }

    #[test]
    fn imported_krea_2_gets_adapter_and_text_to_image_capability() {
        // sc-14108 (epic 14015): an imported single-file krea_2 base checkpoint whose family the
        // base-weight gate stamps must ALSO pick up the krea_2 family defaults, or it stays
        // adapter-less with an empty `capabilities` array and the Image Studio picker (which filters
        // on `text_to_image`) still hides it. `apply_model_manifest_defaults` is fed the canonical
        // catalog token `krea_2` (from `reconcile_detected_family`); it normalizes to `krea-2`
        // internally, which is the form the family-default arms key on.
        let mut entry = serde_json::Map::new();
        apply_model_manifest_defaults(&mut entry, "image", Some("krea_2"));

        // The imported model is now MLX-Krea-routed and selectable as a text-to-image model.
        assert_eq!(entry["adapter"], "mlx_krea");
        // Text-to-image + edit_image (the MLX Kontext edit surface, sc-14119).
        // img2img is a `ui.img2img` toggle (asserted in the sibling test), NOT a capabilities value.
        // `character_image` stays unclaimed (no IP-Adapter/identity surface on the bare transformer).
        assert_eq!(
            entry["capabilities"],
            json!(["text_to_image", "edit_image"])
        );
        // `loraCompatibility.families` carries the normalized token (as every other family does,
        // e.g. wan-video above) — Krea LoRAs resolve to it through `canonical_lora_family`.
        assert_eq!(entry["loraCompatibility"]["families"], json!(["krea-2"]));
    }

    #[test]
    fn imported_krea_2_gets_builtin_resolution_and_img2img_surface() {
        // sc-14071 (epic 14015): an imported krea_2 entry ships empty limits/defaults/ui, so the Studio
        // resolution picker would fall back to its 4-option list and never offer img2img. The family
        // default must stamp the SAME resolution / img2img / edit surface the builtin `krea_2_turbo`
        // entry carries (config/manifests/builtin.models.jsonc): the 15-bucket resolution list, the
        // 1024² default, `mlx.minMemoryGb` 48 (the >1536² memory-gate anchor, sc-13959), the
        // `ui.img2img` toggle + `img2imgStrength` slider, and — for the Kontext edit surface (sc-14119)
        // — the `ui.editReferences` optional-second-image slot.
        let mut entry = serde_json::Map::new();
        apply_model_manifest_defaults(&mut entry, "image", Some("krea_2"));

        // The exact 15-bucket resolution list the builtin Krea 2 Turbo ships (verbatim, same order).
        let resolutions = entry["limits"]["resolutions"]
            .as_array()
            .expect("resolutions is an array");
        assert_eq!(
            resolutions.len(),
            15,
            "the builtin Krea Turbo resolution list has 15 buckets"
        );
        assert_eq!(
            entry["limits"]["resolutions"],
            json!([
                "1024x1024",
                "768x1024",
                "1024x768",
                "1280x720",
                "720x1280",
                "1216x832",
                "832x1216",
                "1152x896",
                "896x1152",
                "1536x1536",
                "2048x1152",
                "1152x2048",
                "2048x1408",
                "1408x2048",
                "2048x2048"
            ])
        );
        assert_eq!(entry["defaults"]["resolution"], "1024x1024");
        // The ≤1536² visibility floor / >1536² memory-gate anchor — without it 2048² is offered
        // unconditionally on any Mac (sc-13959).
        assert_eq!(entry["mlx"]["minMemoryGb"], json!(48));
        // img2img is exposed as the `ui.img2img` toggle + strength slider (worker resolves it via
        // `resolve_img2img_init_generic`), NOT as a capability.
        assert_eq!(entry["ui"]["img2img"], json!(true));
        assert_eq!(entry["ui"]["img2imgStrength"]["default"], json!(0.5));
        // The Kontext edit second-image slot (sc-14119) mirrors the builtin krea_2_turbo `ui` block.
        assert_eq!(
            entry["ui"]["editReferences"]["secondaryLabel"],
            json!("Image 2 (optional)")
        );
    }

    #[test]
    fn non_krea_families_get_no_studio_resolution_surface() {
        // The krea-2 Studio-surface default (sc-14071) is family-scoped: every other family keeps its
        // empty `limits` / `defaults` / `ui` blocks and gains no `mlx` block, so nothing else is
        // perturbed by the new stamping.
        for (model_type, family) in [("image", "z-image"), ("video", "wan_video")] {
            let mut entry = serde_json::Map::new();
            apply_model_manifest_defaults(&mut entry, model_type, Some(family));
            assert!(
                entry["limits"]
                    .as_object()
                    .expect("limits object")
                    .is_empty(),
                "{family} limits must stay empty"
            );
            assert!(
                entry["defaults"]
                    .as_object()
                    .expect("defaults object")
                    .is_empty(),
                "{family} defaults must stay empty"
            );
            assert!(
                entry["ui"].as_object().expect("ui object").is_empty(),
                "{family} ui must stay empty"
            );
            assert!(
                entry.get("mlx").is_none(),
                "{family} must gain no mlx block"
            );
        }
    }

    #[test]
    fn detect_model_family_reads_diffusers_index() {
        let temp = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            temp.path().join("model_index.json"),
            br#"{"_class_name": "ZImagePipeline", "_diffusers_version": "0.27.0"}"#,
        )
        .expect("write index");
        let family = detect_model_family(temp.path()).expect("detect");
        assert_eq!(family.as_deref(), Some("z-image"));
    }

    #[test]
    fn detect_model_family_requires_exact_mage_diffusers_contract() {
        let temp = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir(temp.path().join("transformer")).expect("transformer dir");
        std::fs::write(
            temp.path().join("model_index.json"),
            br#"{"_class_name":"MageFlowPipeline"}"#,
        )
        .expect("write index");
        let config_path = temp.path().join("transformer").join("config.json");
        let valid = json!({
            "_class_name": "MageFlow",
            "in_channels": 128,
            "hidden_size": 3072,
            "depth": 12
        });
        std::fs::write(&config_path, serde_json::to_vec(&valid).unwrap()).expect("write config");
        assert_eq!(
            detect_model_family(temp.path()).expect("detect").as_deref(),
            Some("mage-flow")
        );

        for (field, wrong) in [
            ("_class_name", json!("NotMage")),
            ("in_channels", json!(64)),
            ("hidden_size", json!(2048)),
            ("depth", json!(24)),
        ] {
            let mut mutated = valid.clone();
            mutated[field] = wrong;
            std::fs::write(&config_path, serde_json::to_vec(&mutated).unwrap())
                .expect("mutate config");
            assert!(
                detect_model_family(temp.path()).expect("detect").is_none(),
                "{field} mismatch must fail closed"
            );
        }
    }

    #[test]
    fn detect_model_family_falls_back_to_header() {
        let temp = tempfile::tempdir().expect("tempdir");
        let keys = diffusers_double_stream_keys("transformer", 40);
        write_safetensors(&temp.path().join("checkpoint.safetensors"), &keys);
        let family = detect_model_family(temp.path()).expect("detect");
        assert_eq!(family.as_deref(), Some("qwen-image"));
    }

    #[test]
    fn detect_model_family_returns_none_for_empty_dir() {
        let temp = tempfile::tempdir().expect("tempdir");
        let family = detect_model_family(temp.path()).expect("detect");
        assert!(family.is_none());
    }

    #[test]
    fn detect_model_family_returns_none_for_unmapped_class_name() {
        let temp = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            temp.path().join("model_index.json"),
            br#"{"_class_name": "ExperimentalPipeline"}"#,
        )
        .expect("write index");
        let family = detect_model_family(temp.path()).expect("detect");
        assert!(family.is_none());
    }

    /// Write a safetensors file whose header declares a single tensor spanning
    /// `[0, declared_data_len)` but whose data section on disk is only
    /// `actual_data_len` bytes — so `declared_data_len > actual_data_len`
    /// reproduces a truncated/interrupted download.
    fn write_safetensors_with_data(path: &Path, declared_data_len: u64, actual_data_len: u64) {
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".to_owned(), json!({"format": "pt"}));
        header.insert(
            "lora.weight".to_owned(),
            json!({"dtype": "F16", "shape": [1], "data_offsets": [0, declared_data_len]}),
        );
        let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("serialize header");
        let mut buffer = (header_bytes.len() as u64).to_le_bytes().to_vec();
        buffer.extend_from_slice(&header_bytes);
        buffer.resize(buffer.len() + actual_data_len as usize, 0_u8);
        std::fs::write(path, buffer).expect("write safetensors");
    }

    #[test]
    fn read_safetensors_header_accepts_complete_data_section() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("complete.safetensors");
        write_safetensors_with_data(&path, 32, 32);
        read_safetensors_header(&path).expect("complete file is accepted");
    }

    #[test]
    fn read_safetensors_header_accepts_trailing_padding() {
        // A file larger than the declared data section (trailing padding) is not
        // "incomplete"; only truncation is rejected.
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("padded.safetensors");
        write_safetensors_with_data(&path, 32, 64);
        read_safetensors_header(&path).expect("over-long file is accepted");
    }

    #[test]
    fn read_safetensors_header_preserves_adapter_cap_and_rejects_non_objects() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("bounded.safetensors");
        let length = crate::safetensors::MAX_ADAPTER_HEADER_BYTES + 1;
        // Valid JSON apart from the intentional size violation: widening the import cap would
        // accept this file, rather than merely failing later on malformed sparse-file padding.
        let mut oversized = length.to_le_bytes().to_vec();
        oversized.extend_from_slice(b"{}");
        oversized.resize((length + 8) as usize, b' ');
        std::fs::write(&path, oversized).unwrap();
        assert!(matches!(
            read_safetensors_header(&path),
            Err(SafetensorsHeaderError::InvalidHeader)
        ));
        let mut raw = 2_u64.to_le_bytes().to_vec();
        raw.extend_from_slice(b"[]");
        std::fs::write(&path, raw).unwrap();
        assert!(matches!(
            read_safetensors_header(&path),
            Err(SafetensorsHeaderError::InvalidHeader)
        ));
    }

    #[test]
    fn read_safetensors_header_rejects_truncated_data_section() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("truncated.safetensors");
        // Header declares 1024 bytes of tensor data, but only 16 are present.
        write_safetensors_with_data(&path, 1024, 16);
        match read_safetensors_header(&path) {
            Err(SafetensorsHeaderError::IncompleteData { declared, actual }) => {
                assert!(
                    actual < declared,
                    "actual {actual} should be below declared minimum {declared}"
                );
            }
            other => panic!("expected IncompleteData, got {other:?}"),
        }
    }

    #[test]
    fn read_safetensors_header_accepts_empty_tensors() {
        // The `write_safetensors` helper emits empty tensors (`data_offsets [0, 0]`);
        // a header-only file with no tensor bytes is complete.
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("empty.safetensors");
        write_safetensors(&path, &["lora.weight".to_owned()]);
        read_safetensors_header(&path).expect("empty-tensor file is accepted");
    }

    #[test]
    fn max_tensor_data_end_skips_metadata_and_takes_max() {
        let header = json!({
            "__metadata__": {"format": "pt"},
            "a": {"dtype": "F16", "shape": [1], "data_offsets": [0, 100]},
            "b": {"dtype": "F16", "shape": [1], "data_offsets": [100, 420]},
        });
        assert_eq!(max_tensor_data_end(&header), 420);
        assert_eq!(max_tensor_data_end(&json!({"__metadata__": {"x": "y"}})), 0);
    }

    #[test]
    fn sensenova_u1_image_family_supports_text_to_image_and_edit() {
        let caps = model_capabilities_for_type_and_family("image", "sensenova-u1");
        assert!(caps.contains(&"text_to_image"));
        assert!(caps.contains(&"edit_image"));
    }

    // --- LoRA family-compat validation (sc-3027) ---

    #[test]
    fn accepted_lora_families_includes_extra_compatible() {
        assert_eq!(accepted_lora_families("flux"), vec!["flux".to_owned()]);
        // chroma additionally accepts flux; flux2-klein accepts flux2.
        assert_eq!(
            accepted_lora_families("chroma"),
            vec!["chroma".to_owned(), "flux".to_owned()]
        );
        assert_eq!(
            accepted_lora_families("flux2_klein"),
            vec!["flux2-klein".to_owned(), "flux2".to_owned()]
        );
        assert!(accepted_lora_families("").is_empty());
    }

    /// sc-8444 (epic 8431): Krea Realtime 14B declares its OWN `krea-realtime` family in the
    /// catalog, and picks up Wan-family LoRAs through the extra-compatible registry rather than by
    /// joining the Wan family. Both halves are asserted, and both DISCRIMINATE:
    /// * the accepted set must be exactly `[krea-realtime, wan-video]` — dropping the registry
    ///   entry leaves `[krea-realtime]` (a real Wan LoRA then gets pre-flight rejected), and
    ///   declaring `wan-video` as the model's own family instead would make the FIRST element
    ///   `wan-video`, which this pins against;
    /// * the relation stays one-directional — a Wan model must NOT thereby accept a
    ///   `krea-realtime` LoRA, which is what a symmetric edit to the registry would produce.
    #[test]
    fn krea_realtime_accepts_wan_loras_one_directionally() {
        assert_eq!(
            accepted_lora_families("krea-realtime"),
            vec!["krea-realtime".to_owned(), "wan-video".to_owned()]
        );
        // The manifest spells the family with a hyphen; the underscore spelling normalizes to the
        // same token, so the registry hit does not depend on which spelling reaches it.
        assert_eq!(
            accepted_lora_families("krea_realtime"),
            accepted_lora_families("krea-realtime")
        );
        // Not symmetric: a Wan model accepts only Wan LoRAs.
        assert_eq!(
            accepted_lora_families("wan-video"),
            vec!["wan-video".to_owned()]
        );
        // Distinct from the Krea 2 IMAGE family — same vendor, unrelated architecture.
        assert_eq!(accepted_lora_families("krea_2"), vec!["krea-2".to_owned()]);
        // And a real Wan LoRA passes the pre-flight on a Krea Realtime job.
        assert!(validate_lora_compatibility(
            &[json!({ "id": "a", "family": "wan-video" })],
            Some("krea-realtime"),
            "krea_realtime",
            Some("krea_realtime_14b"),
        )
        .is_ok());
    }

    /// 🔴 sc-15017: the family half of the gate was never the whole gate. `wan-video` is
    /// base-model GATED, and that gate keys on the LORA's declared family — so it fires on a Krea
    /// Realtime job too, where exact id equality can never hold (the LoRA records a Wan base,
    /// the model is `krea_realtime_14b`). Left alone, every base-model-STAMPED Wan LoRA — which is
    /// what SceneWorks' own importer writes — was refused on Krea while an unstamped one passed.
    ///
    /// The relaxation must not dissolve the gate: 5B and 14B stay non-interchangeable.
    #[test]
    fn base_model_gate_admits_wan_14b_on_krea_but_still_splits_5b_from_14b() {
        // Exact equality is unchanged, and it is the ONLY answer for a genuine Wan model: the
        // second arm cannot fire there, because `wan-video` has no extra-compatible entry.
        assert!(base_model_satisfies_gate(
            "wan-video",
            "wan_2_2_t2v_14b",
            "wan_2_2_t2v_14b"
        ));
        assert!(
            !base_model_satisfies_gate("wan-video", "wan_2_2_t2v_14b", "wan_2_2_i2v_14b"),
            "two 14B WAN models must still pin to their own base — the relaxation is only for the \
             extra-compatible relation, not a blanket 14B pass"
        );
        assert!(!base_model_satisfies_gate(
            "wan-video",
            "wan_2_2_t2v_14b",
            "wan_2_2"
        ));

        // Krea Realtime accepts a Wan 14B base…
        assert!(base_model_satisfies_gate(
            "krea-realtime",
            "krea_realtime_14b",
            "wan_2_2_t2v_14b"
        ));
        assert!(base_model_satisfies_gate(
            "krea-realtime",
            "krea_realtime_14b",
            "wan_2_1_t2v_14b"
        ));
        // …and REFUSES the 5B TI2V base, which is the whole reason the gate exists.
        assert!(
            !base_model_satisfies_gate("krea-realtime", "krea_realtime_14b", "wan_2_2"),
            "the 5B TI2V base has 48 latent channels — admitting it would garble the render"
        );
        // A model with no extra-compatible entry gets no relaxation, even between two 14B ids.
        // (This used to name `scail2`, which gained a `wan-video` entry in sc-18200 — so it now
        // legitimately DOES relax, and is asserted separately below. `ltx-video` has no entry.)
        assert!(!base_model_satisfies_gate(
            "ltx-video",
            "ltx_2_3_14b",
            "wan_2_2_t2v_14b"
        ));
        // 🔴 …and REFUSES an I2V base, even though it is the same 14B size class. Krea Realtime is a
        // TEXT-to-video backbone: an I2V LoRA targets `cross_attn.k_img`/`v_img`, which it does not
        // have. The product already refuses this stamp on the sibling T2V model by exact equality
        // (asserted right below), so admitting it here would be the one place that inconsistency
        // existed — and it would surface as a hard engine error AFTER a multi-GB tier fetch instead
        // of a 400 at submit.
        assert!(!base_model_satisfies_gate(
            "krea-realtime",
            "krea_realtime_14b",
            "wan_2_2_i2v_14b"
        ));
        assert!(
            !base_model_satisfies_gate("wan-video", "wan_2_2_t2v_14b", "wan_2_2_i2v_14b"),
            "the sibling T2V model this mirrors must genuinely refuse the same stamp"
        );
        // The exclusion is a path SEGMENT, not a substring: an id that merely CONTAINS the letters
        // must still pass, or a future entry could be refused for its spelling.
        assert!(base_model_satisfies_gate(
            "krea-realtime",
            "krea_realtime_14b",
            "wan_2_2_si2vx_14b"
        ));
        // And an I2V base still loads on its OWN model — the exclusion is scoped to the
        // extra-compatible arm; it does not tighten exact equality.
        assert!(base_model_satisfies_gate(
            "wan-video",
            "wan_2_2_i2v_14b",
            "wan_2_2_i2v_14b"
        ));

        // End to end through the pre-flight the worker runs.
        let stamped_14b = json!({
            "id": "origami", "family": "wan-video", "baseModel": "wan_2_2_t2v_14b"
        });
        assert!(
            validate_lora_compatibility(
                std::slice::from_ref(&stamped_14b),
                Some("krea-realtime"),
                "krea_realtime",
                Some("krea_realtime_14b"),
            )
            .is_ok(),
            "a base-model-stamped Wan 14B LoRA must run on Krea Realtime"
        );
        let stamped_5b = json!({
            "id": "ti2v_style", "family": "wan-video", "baseModel": "wan_2_2"
        });
        assert!(validate_lora_compatibility(
            std::slice::from_ref(&stamped_5b),
            Some("krea-realtime"),
            "krea_realtime",
            Some("krea_realtime_14b"),
        )
        .is_err());
        // The same 5B LoRA is still fine on its own model — so the rejection above is the SIZE
        // class, not the stamp merely being present.
        assert!(validate_lora_compatibility(
            std::slice::from_ref(&stamped_5b),
            Some("wan-video"),
            "wan_video",
            Some("wan_2_2"),
        )
        .is_ok());
    }

    /// sc-18200: SCAIL-2's DiT is Wan2.1-I2V-derived and ships the raw I2V module names, and the
    /// bundled `scail2_lightning` toggle IS a lightx2v Wan2.1-I2V LoRA — so a Wan LoRA must load on
    /// a SCAIL-2 model. Same shape as the krea-realtime entry above, and asserted the same way so
    /// it DISCRIMINATES: dropping the registry entry leaves `[scail2]` (and the job-creation gate
    /// then rejects the lightning LoRA outright), while declaring `wan-video` as SCAIL-2's own
    /// family would make the FIRST element `wan-video`, which this pins against.
    /// The base-model half, which only exists on this line (sc-15017). The `wan-video` registry entry
    /// is read by `base_model_satisfies_gate` too, so sc-18200 gained a SECOND meaning when forward-
    /// ported here — and the I2V axis sc-15017 wrote for Krea Realtime is INVERTED for SCAIL-2.
    /// Krea Realtime is a T2V backbone with no `cross_attn.k_img`/`v_img`, so an I2V stamp must be
    /// refused there. SCAIL-2 is Wan2.1-**I2V**-derived and carries those projections — the bundled
    /// lightning adapter patches them — so an I2V base is its EXACT match. Ported naively, SCAIL-2
    /// would have refused the right LoRAs and admitted the weaker ones, silently.
    #[test]
    fn scail2_base_model_gate_admits_i2v_unlike_the_t2v_backbone() {
        // The exact architectural match: a Wan I2V 14B base on SCAIL-2.
        assert!(
            base_model_satisfies_gate("scail2", "scail2_14b", "wan_2_2_i2v_14b"),
            "SCAIL-2 is I2V-derived and has k_img/v_img — an I2V base is its exact match"
        );
        // The same stamp stays refused on the T2V backbone, unchanged by this split.
        assert!(
            !base_model_satisfies_gate("krea-realtime", "krea_realtime_14b", "wan_2_2_i2v_14b"),
            "Krea Realtime has no image cross-attention; sc-15017's exclusion still holds there"
        );
        // A T2V base is still admitted on SCAIL-2 (same 40×5120 block layout, minus the img stack).
        assert!(base_model_satisfies_gate(
            "scail2",
            "scail2_14b",
            "wan_2_2_t2v_14b"
        ));
        // The size class still gates on BOTH: the 5B TI2V base is refused either way.
        assert!(
            !base_model_satisfies_gate("scail2", "scail2_14b", "wan_2_2"),
            "the 5B TI2V base is a different latent geometry — the relaxation is size-classed"
        );
    }

    #[test]
    fn scail2_accepts_wan_loras_one_directionally() {
        assert_eq!(
            accepted_lora_families("scail2"),
            vec!["scail2".to_owned(), "wan-video".to_owned()]
        );
        // Not symmetric: a Wan model does not thereby accept a scail2 LoRA.
        assert!(!accepted_lora_families("wan-video").contains(&"scail2".to_owned()));
        // The pre-flight accepts a Wan-declared LoRA on a SCAIL-2 job.
        assert!(validate_lora_compatibility(
            &[json!({ "id": "scail2_lightning", "family": "wan-video" })],
            Some("scail2"),
            "scail2",
            Some("scail2_14b"),
        )
        .is_ok());
        // ...and still refuses an unrelated architecture.
        assert!(validate_lora_compatibility(
            &[json!({ "id": "wrong", "family": "flux" })],
            Some("scail2"),
            "scail2",
            Some("scail2_14b"),
        )
        .is_err());
    }

    #[test]
    fn lora_declared_families_reads_first_present_source() {
        assert_eq!(
            lora_declared_families(&json!({ "family": "FLUX" })),
            vec!["flux".to_owned()]
        );
        assert_eq!(
            lora_declared_families(&json!({ "compatibility": { "families": ["sdxl"] } })),
            vec!["sdxl".to_owned()]
        );
        // `families` wins over `family`; normalized + de-duplicated + sorted.
        assert_eq!(
            lora_declared_families(&json!({ "families": ["flux2", "Flux2"], "family": "sdxl" })),
            vec!["flux2".to_owned()]
        );
        assert!(lora_declared_families(&json!({ "id": "x" })).is_empty());
    }

    #[test]
    fn validate_lora_compatibility_accepts_matching_and_extra_compatible() {
        // exact family
        assert!(validate_lora_compatibility(
            &[json!({ "id": "a", "family": "flux" })],
            Some("flux"),
            "mlx_flux",
            Some("flux_dev"),
        )
        .is_ok());
        // flux2-klein model accepts a flux2 LoRA
        assert!(validate_lora_compatibility(
            &[json!({ "id": "a", "family": "flux2" })],
            Some("flux2-klein"),
            "mlx_flux2",
            Some("flux2_klein_9b"),
        )
        .is_ok());
        // unstamped LoRA (no declared family) is skipped, not rejected
        assert!(validate_lora_compatibility(
            &[json!({ "id": "a" })],
            Some("sdxl"),
            "mlx_sdxl",
            Some("sdxl"),
        )
        .is_ok());
        // unknown model family → skip (no accepted set)
        assert!(validate_lora_compatibility(
            &[json!({ "id": "a", "family": "flux" })],
            None,
            "mlx_x",
            None,
        )
        .is_ok());
    }

    #[test]
    fn validate_lora_compatibility_rejects_incompatible_family() {
        let err = validate_lora_compatibility(
            &[json!({ "id": "fluxlora", "family": "flux" })],
            Some("sdxl"),
            "mlx_sdxl",
            Some("sdxl"),
        )
        .unwrap_err();
        assert!(err.contains("fluxlora"), "got: {err}");
        assert!(err.contains("sdxl"), "got: {err}");
    }

    #[test]
    fn validate_lora_compatibility_gates_wan_base_model() {
        // Same family (wan-video) but a LoRA trained for a different base model is rejected.
        let err = validate_lora_compatibility(
            &[json!({ "id": "w", "family": "wan-video", "baseModel": "wan_2_2_t2v_14b" })],
            Some("wan-video"),
            "mlx_wan",
            Some("wan_2_2"),
        )
        .unwrap_err();
        assert!(err.contains("not interchangeable"), "got: {err}");
        // A matching base model passes; a LoRA without a base model falls back to family.
        assert!(validate_lora_compatibility(
            &[json!({ "id": "w", "family": "wan-video", "baseModel": "wan_2_2" })],
            Some("wan-video"),
            "mlx_wan",
            Some("wan_2_2"),
        )
        .is_ok());
        assert!(validate_lora_compatibility(
            &[json!({ "id": "w", "family": "wan-video" })],
            Some("wan-video"),
            "mlx_wan",
            Some("wan_2_2"),
        )
        .is_ok());
    }

    #[test]
    fn validate_lora_compatibility_partitions_ltx_2_3_and_2_5() {
        let trained_23 = json!({
            "id": "ltx23",
            "family": "ltx-video",
            "baseModel": "ltx_2_3"
        });
        let trained_25 = json!({
            "id": "ltx25",
            "family": "ltx-video",
            "baseModel": "ltx_2_5"
        });

        assert!(validate_lora_compatibility(
            std::slice::from_ref(&trained_23),
            Some("ltx-video"),
            "ltx_video",
            Some("ltx_2_3_eros"),
        )
        .is_ok());
        assert!(validate_lora_compatibility(
            std::slice::from_ref(&trained_25),
            Some("ltx-video"),
            "ltx_video",
            Some("ltx_2_5"),
        )
        .is_ok());

        for (lora, model) in [(trained_23, "ltx_2_5"), (trained_25, "ltx_2_3")] {
            let err =
                validate_lora_compatibility(&[lora], Some("ltx-video"), "ltx_video", Some(model))
                    .unwrap_err();
            assert!(err.contains("LTX-2.3 and LTX-2.5"), "got: {err}");
        }

        let family_only = json!({ "id": "legacy-ltx", "family": "ltx-video" });
        assert!(validate_lora_compatibility(
            std::slice::from_ref(&family_only),
            Some("ltx-video"),
            "ltx_video",
            Some("ltx_2_3"),
        )
        .is_ok());
        let err = validate_lora_compatibility(
            std::slice::from_ref(&family_only),
            Some("ltx-video"),
            "ltx_video",
            Some("ltx_2_5"),
        )
        .unwrap_err();
        assert!(
            err.contains("does not record which LTX base model"),
            "got: {err}"
        );

        assert!(validate_lora_compatibility(
            &[json!({
                "id": "declared-ltx25",
                "family": "ltx-video",
                "modelIds": ["ltx_2_5"]
            })],
            Some("ltx-video"),
            "ltx_video",
            Some("ltx_2_5"),
        )
        .is_ok());

        let err = validate_lora_compatibility(
            &[json!({
                "id": "shipped-ltx23",
                "family": "ltx-video",
                "modelIds": ["ltx_2_3", "ltx_2_3_eros"]
            })],
            Some("ltx-video"),
            "ltx_video",
            Some("ltx_2_5"),
        )
        .unwrap_err();
        assert!(err.contains("declared for model ltx_2_3 or ltx_2_3_eros"));
    }

    #[test]
    fn validate_lora_compatibility_accepts_krea_raw_lora_on_turbo() {
        // epic 7565 P3 (sc-7578): a Krea LoRA trained on Krea 2 Raw records
        // `family: krea_2` / `baseModel: krea_2_raw` and applies at Krea 2 Turbo inference
        // by family match. `krea_2` is NOT base-model-gated (only wan-video is), so the Raw
        // base model differing from the served Turbo model id does NOT reject — the Lens /
        // Z-Image train-on-base → infer-on-Turbo precedent.
        assert!(validate_lora_compatibility(
            &[json!({ "id": "k", "family": "krea_2", "baseModel": "krea_2_raw" })],
            Some("krea_2"),
            "mlx_krea",
            Some("krea_2_turbo"),
        )
        .is_ok());
        // A foreign-family LoRA is still rejected on the Krea Turbo model.
        let err = validate_lora_compatibility(
            &[json!({ "id": "sdxllora", "family": "sdxl" })],
            Some("krea_2"),
            "mlx_krea",
            Some("krea_2_turbo"),
        )
        .unwrap_err();
        assert!(err.contains("sdxllora"), "got: {err}");
    }

    // sc-10221: resolve_adapter_in_dir prefers the manifest-declared adapter over an
    // arbitrary directory scan, so a trained LoRA loads its final adapter rather than a
    // step checkpoint sharing the folder.
    fn touch(path: &Path) {
        std::fs::File::create(path).expect("create fixture file");
    }

    #[test]
    fn resolve_adapter_in_dir_prefers_declared_over_checkpoint() {
        let dir = tempfile::tempdir().expect("tempdir");
        // A trainer folder: the final adapter plus a step checkpoint that sorts BEFORE it
        // (`-` 0x2D < `.` 0x2E), so an ordered scan would grab the checkpoint.
        let final_adapter = dir.path().join("my_style.safetensors");
        touch(&dir.path().join("my_style-step250.safetensors"));
        touch(&final_adapter);
        assert_eq!(
            resolve_adapter_in_dir(dir.path(), Some("my_style.safetensors")),
            Some(final_adapter)
        );
    }

    #[test]
    fn resolve_adapter_in_dir_falls_back_when_no_or_missing_declared() {
        let dir = tempfile::tempdir().expect("tempdir");
        let only = dir.path().join("adapter.safetensors");
        touch(&only);
        // No declared name → first_safetensors_path fallback.
        assert_eq!(resolve_adapter_in_dir(dir.path(), None), Some(only.clone()));
        // Declared name that doesn't exist on disk → fallback (not an error).
        assert_eq!(
            resolve_adapter_in_dir(dir.path(), Some("does_not_exist.safetensors")),
            Some(only)
        );
    }

    #[test]
    fn resolve_adapter_in_dir_rejects_traversal_and_non_safetensors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let final_adapter = dir.path().join("final.safetensors");
        touch(&final_adapter);
        // Outside the dir: a real sibling the crafted name tries to reach via `..`.
        let outside = dir.path().parent().unwrap().join("evil.safetensors");
        touch(&outside);
        // Path-separated / traversing declared names are ignored (fall back to the scan),
        // so a crafted `files` value can't redirect the load outside the record dir.
        for crafted in ["../evil.safetensors", "sub/final.safetensors", "..", "."] {
            assert_eq!(
                resolve_adapter_in_dir(dir.path(), Some(crafted)),
                Some(final_adapter.clone()),
                "crafted name {crafted:?} must not escape the dir"
            );
        }
        // A declared non-.safetensors file is not accepted; fall back to the scan.
        touch(&dir.path().join("notes.txt"));
        assert_eq!(
            resolve_adapter_in_dir(dir.path(), Some("notes.txt")),
            Some(final_adapter)
        );
        let _ = std::fs::remove_file(&outside);
    }

    #[test]
    fn is_hidden_file_flags_dotfiles_and_appledouble_sidecars() {
        assert!(is_hidden_file(Path::new("._adapter.safetensors")));
        assert!(is_hidden_file(Path::new("/a/b/._model.safetensors")));
        assert!(is_hidden_file(Path::new("/a/b/.DS_Store")));
        assert!(!is_hidden_file(Path::new("adapter.safetensors")));
        assert!(!is_hidden_file(Path::new("/a/b/model.safetensors")));
        // A dot on a *directory* component is not a hidden file name.
        assert!(!is_hidden_file(Path::new("/a/.cache/model.safetensors")));
    }

    /// SceneWorks#1333: `._adapter.safetensors` (a macOS AppleDouble sidecar) carries the
    /// `.safetensors` extension, so the extension-only filter used to accept it. `first_safetensors_path`
    /// scans with an *unordered* `read_dir` and returns the first match, so the sidecar could be
    /// returned in place of the real adapter — nondeterministically, run to run.
    #[test]
    fn first_safetensors_path_skips_appledouble_sidecar() {
        let dir = tempfile::tempdir().expect("tempdir");
        let real = dir.path().join("adapter.safetensors");
        touch(&dir.path().join("._adapter.safetensors"));
        touch(&real);
        assert_eq!(first_safetensors_path(dir.path()), Some(real));
    }

    /// A dir holding only a sidecar has no adapter at all.
    #[test]
    fn first_safetensors_path_ignores_a_lone_sidecar() {
        let dir = tempfile::tempdir().expect("tempdir");
        touch(&dir.path().join("._adapter.safetensors"));
        assert_eq!(first_safetensors_path(dir.path()), None);
    }

    /// The sidecar must also be rejected on the *declared* path, and on a direct file argument.
    #[test]
    fn resolve_adapter_in_dir_rejects_a_declared_sidecar() {
        let dir = tempfile::tempdir().expect("tempdir");
        let real = dir.path().join("adapter.safetensors");
        let sidecar = dir.path().join("._adapter.safetensors");
        touch(&sidecar);
        touch(&real);
        // Declared name naming the sidecar → not accepted; falls back to the scan, which skips it.
        assert_eq!(
            resolve_adapter_in_dir(dir.path(), Some("._adapter.safetensors")),
            Some(real)
        );
        // Passed directly as a file path, a sidecar is still not a safetensors file.
        assert_eq!(first_safetensors_path(&sidecar), None);
    }
    /// The header pinned diffusers 7ecb1e1 `save_lora_weights` writes: `transformer.`-packed
    /// tensors AND `transformer.`-packed PEFT `lora_adapter_metadata` (lora_base.py:327,1105).
    #[test]
    fn flux3_diffusers_prefixed_peft_metadata_is_normalized_and_guarded() {
        let model = json!({"id":"flux3_klein_base","family":"flux3"});
        let entry = json!({});
        let header = |patch: &dyn Fn(&mut Map<String, Value>)| {
            let mut peft =
                json!({"peft_type":"LORA","r":2,"lora_alpha":6,"use_rslora":false,"use_dora":false,
                "fan_in_fan_out":false,"alpha_pattern":{},"rank_pattern":{},"bias":"none",
                "target_modules":["to_q","to_k","to_v","to_out.0","linear_in","linear_out"]})
                .as_object()
                .unwrap()
                .clone();
            patch(&mut peft);
            let packed: Map<String, Value> = peft
                .into_iter()
                .map(|(k, v)| (format!("transformer.{k}"), v))
                .collect();
            json!({
                "__metadata__": {"format":"pt","base_model":"black-forest-labs/flux-3-image-klein-base",
                    "base_revision":"1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4",
                    "lora_adapter_metadata": serde_json::to_string_pretty(&packed).unwrap()},
                "transformer.mode_blocks.image.1.attn.to_q.lora_A.weight": {"shape":[2,3072],"dtype":"F32"},
                "transformer.mode_blocks.image.1.attn.to_q.lora_B.weight": {"shape":[3072,2],"dtype":"F32"}
            })
        };
        let refusal =
            |h: &Value| flux3_adapter_refusal(&model, "flux3_klein_base", "x", &entry, Some(h));
        assert_eq!(
            refusal(&header(&|_| {})),
            None,
            "diffusers-saved plain LoRA admits"
        );
        for (field, value) in [
            ("use_rslora", json!(true)),
            ("use_dora", json!(true)),
            ("alpha_pattern", json!({"to_q":12})),
            ("rank_pattern", json!({"to_q":8})),
            ("r", json!(4)),
        ] {
            let h = header(&|p| {
                p.insert(field.into(), value.clone());
            });
            assert!(refusal(&h).is_some(), "prefixed {field} must be refused");
        }
        let mut contradiction = header(&|_| {});
        contradiction["__metadata__"]["lora_alpha"] = "12".into();
        assert!(
            refusal(&contradiction).is_some(),
            "top-level alpha contradicts prefixed alpha"
        );
        let mut foreign = header(&|_| {});
        let mut blob: Map<String, Value> = serde_json::from_str(
            foreign["__metadata__"]["lora_adapter_metadata"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        // Benign, otherwise consistent value: only the component prefix is wrong.
        blob.insert("text_encoder.r".into(), json!(2));
        foreign["__metadata__"]["lora_adapter_metadata"] =
            serde_json::to_string(&blob).unwrap().into();
        assert!(
            refusal(&foreign).unwrap().contains("transformer"),
            "another component's prefix"
        );
    }

    #[test]
    fn flux3_adapter_identity_projection_and_file_header_refusals() {
        let header = json!({
            "__metadata__": {"base_model": "black-forest-labs/flux-3-image-klein-base", "base_revision": "1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4", "lora_alpha": "6"},
            "transformer.mode_blocks.image.1.attn.to_q.lora_A.weight": {"shape": [2,3072], "dtype": "F32"},
            "transformer.mode_blocks.image.1.attn.to_q.lora_B.weight": {"shape": [3072,2], "dtype": "F32"}
        });
        assert_eq!(detect_lora_family(&header).as_deref(), Some("flux3"));
        let metadata = read_adapter_metadata(&header);
        assert_eq!(
            metadata.base_model.as_deref(),
            Some("black-forest-labs/flux-3-image-klein-base")
        );
        assert_eq!(
            metadata.base_revision.as_deref(),
            Some("1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4")
        );
        assert_eq!(metadata.network_type.as_deref(), Some("lora"));
        let mut entry = json!({"baseModel":"flux3_klein_base", "baseRevision":"caller-guessed", "networkType":"lokr", "rank":99, "alpha":1}).as_object().unwrap().clone();
        apply_adapter_metadata_to_manifest_entry(&mut entry, &metadata);
        assert_eq!(
            entry["baseModel"],
            "black-forest-labs/flux-3-image-klein-base"
        );
        assert_eq!(
            entry["baseRevision"],
            "1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4"
        );
        assert_eq!(entry["networkType"], "lora");
        assert!(
            entry.get("rank").is_none(),
            "the file declared no rank; do not preserve a caller guess"
        );
        assert_eq!(entry["alpha"].as_f64(), Some(6.0));
        let legacy =
            read_adapter_metadata(&json!({"__metadata__":{"base_model":"Wan-AI/Wan2.1-T2V-14B"}}));
        assert!(legacy.base_model.is_none() && legacy.base_revision.is_none());
        let model = json!({"id":"flux3_klein_base", "family":"flux3"});
        let forged = json!({"baseModel":"black-forest-labs/flux-3-image-klein-base", "baseRevision":"1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4", "networkType":"lora"});
        assert!(
            flux3_adapter_refusal(&model, "flux3_klein_base", "test", &forged, Some(&header))
                .is_none()
        );
        let mut native = header.clone();
        native["__metadata__"]
            .as_object_mut()
            .unwrap()
            .remove("lora_alpha");
        native["__metadata__"]["alpha"] = "6".into();
        assert!(
            flux3_adapter_refusal(&model, "flux3_klein_base", "test", &forged, Some(&native))
                .is_none()
        );
        let mut peft = header.clone();
        peft["__metadata__"]
            .as_object_mut()
            .unwrap()
            .remove("lora_alpha");
        peft["__metadata__"]["lora_adapter_metadata"] =
            json!({"r":2,"lora_alpha":6,"peft_type":"LORA","use_rslora":false,"alpha_pattern":{}})
                .to_string()
                .into();
        assert!(
            flux3_adapter_refusal(&model, "flux3_klein_base", "test", &forged, Some(&peft))
                .is_none()
        );
        let mut switched = header.clone();
        switched["__metadata__"]["lora_adapter_metadata"] =
            json!({"use_rslora":true}).to_string().into();
        assert!(flux3_adapter_refusal(
            &model,
            "flux3_klein_base",
            "test",
            &forged,
            Some(&switched)
        )
        .unwrap()
        .contains("use_rslora"));
        assert!(
            flux3_adapter_refusal(&model, "flux3_klein", "test", &forged, Some(&header))
                .unwrap()
                .contains("base_model")
        );
        assert!(
            flux3_adapter_refusal(&model, "flux3_klein_base", "test", &forged, None)
                .unwrap()
                .contains("header")
        );
        for (field, value) in [
            ("base_model", "wrong/repository"),
            ("base_revision", "0000000000000000000000000000000000000000"),
            ("lora_alpha", "NaN"),
        ] {
            let mut changed = header.clone();
            changed["__metadata__"][field] = value.into();
            assert!(flux3_adapter_refusal(
                &model,
                "flux3_klein_base",
                "test",
                &forged,
                Some(&changed)
            )
            .is_some());
        }
        let mut changed = header.clone();
        changed["transformer.mode_blocks.image.1.attn.to_q.lora_B.weight"]["shape"] =
            json!([3072, 3]);
        assert!(
            flux3_adapter_refusal(&model, "flux3_klein_base", "test", &forged, Some(&changed))
                .unwrap()
                .contains("rank")
        );
        let mut changed = header.clone();
        changed["ignored.weight"] = json!({"shape":[1],"dtype":"F32"});
        assert!(
            flux3_adapter_refusal(&model, "flux3_klein_base", "test", &forged, Some(&changed))
                .unwrap()
                .contains("ignored.weight")
        );
        assert!(flux3_adapter_refusal(
            &json!({"family":"flux"}),
            "flux_dev",
            "legacy",
            &json!({}),
            None
        )
        .is_none());
    }
}

#[cfg(test)]
mod moss_training_adapter_tests {
    use super::*;

    #[test]
    fn external_moss_metadata_detects_family_and_records_base() {
        // The maltrainer stamp set from the motivating external file (epic 27933): kohya keys
        // only, no SceneWorks adapter-format stamp.
        let header = json!({"__metadata__":{
            "ss_base_model_version":"moss_image_base",
            "ss_network_module":"maltrainer.models.moss_image.lora",
            "ss_network_dim":"8","ss_network_alpha":"8"}});
        assert_eq!(detect_lora_family(&header).as_deref(), Some("moss-image"));
        let metadata = read_adapter_metadata(&header);
        assert_eq!(metadata.moss_base_model.as_deref(), Some("moss_image_base"));
        assert_eq!(metadata.network_type.as_deref(), Some("lora"));
        assert_eq!(metadata.rank, Some(8));
        let mut entry = serde_json::Map::new();
        entry.insert("family".into(), json!("moss-image"));
        apply_adapter_metadata_to_manifest_entry(&mut entry, &metadata);
        assert_eq!(entry["baseModel"], json!("moss_image_base"));

        // The exact trainer module classifies on its own; a lookalike module is a code
        // namespace mismatch and must stay unclassified.
        let module_only =
            json!({"__metadata__":{"ss_network_module":"maltrainer.models.moss_image.lora"}});
        assert_eq!(
            detect_lora_family(&module_only).as_deref(),
            Some("moss-image")
        );
        let lookalike = json!({"__metadata__":{
            "ss_network_module":"othertrainer.models.moss_image_fork.lora"}});
        assert_eq!(detect_lora_family(&lookalike), None);
        // An unrecognized `ss_base_model_version` never invents a recorded base.
        let foreign_base = json!({"__metadata__":{
            "ss_base_model_version":"moss_image_base_v2_custom_merge",
            "ss_network_module":"maltrainer.models.moss_image.lora"}});
        assert_eq!(read_adapter_metadata(&foreign_base).moss_base_model, None);
    }

    #[test]
    fn moss_image_tokens_map_to_family_but_bare_moss_does_not() {
        for value in [
            "moss_image_base",
            "moss_image_sft",
            "moss-image",
            "OpenMOSS-Team/MOSS-Image-Base",
            "loras/moss_image_style_v1.safetensors",
        ] {
            assert_eq!(
                metadata_value_to_family(value).as_deref(),
                Some("moss-image"),
                "{value}"
            );
        }
        // The MOSS **TTS** checkpoints share the "moss" prefix; none of them may classify as
        // the image family, and a mid-token tail must not match either.
        for value in [
            "moss",
            "moss_ttsd_v05",
            "moss_tts_realtime",
            "OpenMOSS-Team/MOSS-TTSD",
            "openmossimage",
        ] {
            assert_eq!(metadata_value_to_family(value), None, "{value}");
        }
    }

    #[test]
    fn moss_adapters_apply_on_both_base_and_sft() {
        // Base↔SFT interchange (epic 27933): any moss-image adapter — stamped with either
        // parent or family-only — passes the compatibility gate on both checkpoints.
        let base_stamped = json!({"id":"base","family":"moss-image","baseModel":"moss_image_base"});
        let sft_stamped = json!({"id":"sft","family":"moss-image","baseModel":"moss_image_sft"});
        let family_only = json!({"id":"family_only","family":"moss-image"});
        for model in ["moss_image_base", "moss_image_sft"] {
            for adapter in [&base_stamped, &sft_stamped, &family_only] {
                assert!(
                    validate_lora_compatibility(
                        std::slice::from_ref(adapter),
                        Some("moss_image"),
                        model,
                        Some(model)
                    )
                    .is_ok(),
                    "{model} must accept {adapter}"
                );
            }
        }
        // A non-moss family is still refused by the family half of the gate.
        assert!(validate_lora_compatibility(
            &[json!({"id":"sdxl","family":"sdxl"})],
            Some("moss_image"),
            "moss_image_base",
            Some("moss_image_base")
        )
        .is_err());
        // Native stamps still record the exact parent at import; interchange is purely a
        // gate decision, so provenance stays intact.
        for method in ["lora", "lokr"] {
            let header = json!({"__metadata__":{"family":"moss-image","baseModel":"moss_image_sft","sceneworks_adapter_format":"moss_transformer_adapter_v1","networkType":method,"rank":"8","alpha":"12"}});
            assert_eq!(detect_lora_family(&header).as_deref(), Some("moss-image"));
            let metadata = read_adapter_metadata(&header);
            assert_eq!(metadata.moss_base_model.as_deref(), Some("moss_image_sft"));
            let mut entry = serde_json::Map::new();
            entry.insert("family".into(), json!("moss-image"));
            apply_adapter_metadata_to_manifest_entry(&mut entry, &metadata);
            assert_eq!(entry["baseModel"], json!("moss_image_sft"));
        }
        // The external (maltrainer) convention records its parent too. Asserted here as well as
        // in the dedicated external test above because this test is the consumer-assertion
        // harness's one exact `library` killer (scripts/moss-consumer-assertions.cases.json):
        // every lora_family mutation in that registry must turn THIS test red.
        let external = json!({"__metadata__":{
            "ss_base_model_version":"moss_image_base",
            "ss_network_module":"maltrainer.models.moss_image.lora"}});
        assert_eq!(detect_lora_family(&external).as_deref(), Some("moss-image"));
        let metadata = read_adapter_metadata(&external);
        assert_eq!(metadata.moss_base_model.as_deref(), Some("moss_image_base"));
        let mut entry = serde_json::Map::new();
        entry.insert("family".into(), json!("moss-image"));
        apply_adapter_metadata_to_manifest_entry(&mut entry, &metadata);
        assert_eq!(entry["baseModel"], json!("moss_image_base"));
    }
}
