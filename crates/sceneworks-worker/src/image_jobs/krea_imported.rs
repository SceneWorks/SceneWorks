use super::adapters::resolve_prepared_adapters;
use super::adapters::PreparedAdapters;
#[cfg(not(target_os = "macos"))]
use super::admit_conditioning_paths;
use super::checkpoint_plan::checkpoint_plan_bespoke_primary_pin;
use super::checkpoint_plan::checkpoint_plan_operation;
use super::checkpoint_plan::request_is_checkpoint_plan_backed;
use super::conditioning::load_reference_image;
use super::conditioning::non_empty;
#[cfg(any(
    all(target_os = "macos", test),
    all(not(target_os = "macos"), feature = "backend-candle")
))]
use super::conditioning::pose_entries;
use super::conditioning::resolve_control_identity_source;
use super::conditioning::resolve_img2img_init_generic;
use super::conditioning::resolve_text_style_gain;
use super::events::consume_gen_events;
use super::geometry::fit_engine_image;
use super::instantid::INSTANTID_ARCFACE_FILE;
use super::instantid::INSTANTID_MLX_REPO;
use super::instantid::INSTANTID_MLX_REVISION;
use super::instantid::INSTANTID_SCRFD_FILE;
#[cfg(target_os = "macos")]
use super::krea_control::krea_control_generate_one;
#[cfg(target_os = "macos")]
use super::krea_control::krea_control_memory_inputs;
#[cfg(target_os = "macos")]
use super::krea_control::krea_control_overlay_repo_file;
#[cfg(target_os = "macos")]
use super::krea_control::krea_control_payload_overlay_raw_path;
#[cfg(target_os = "macos")]
use super::krea_control::krea_control_steps;
#[cfg(target_os = "macos")]
use super::krea_control::KREA_CONTROL_ENGINE_ID;
#[cfg(not(target_os = "macos"))]
use super::krea_control_candle;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use super::krea_multiphase::admit_warm_candle_krea_workspace;
use super::krea_multiphase::build_generation_phases;
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use super::krea_multiphase::candle_phase_adapter_memory;
use super::krea_multiphase::ensure_multiphase_job_shape;
use super::krea_multiphase::loaded_krea_spec;
#[cfg(target_os = "macos")]
use super::krea_multiphase::mlx_phase_adapter_workspace;
use super::krea_multiphase::multiphase_pag_workspace;
use super::krea_multiphase::prepare_multiphase_work;
use super::krea_multiphase::request_has_multiphase;
use super::krea_multiphase::PreparedKreaMultiphase;
use super::load_spec::attach_selected_decoder_unprepared;
use super::load_spec::prepare_manifest_text_encoder_with_file_pins;
use super::load_spec::selected_decoder_component_pin;
use super::mlx_model;
#[cfg(not(target_os = "macos"))]
use super::prepare_cached_candle_base_floor;
#[cfg(target_os = "macos")]
use super::render::derive_base_pass_memory_context;
use super::render::drive_hires_passes;
#[cfg(not(target_os = "macos"))]
use super::render::execute_planned_or_direct_single_image;
#[cfg(not(target_os = "macos"))]
use super::render::send_execution_report;
use super::render::HiresRefinement;
use super::resolve_seed;
#[cfg(all(native_lane, all(not(target_os = "macos"), feature = "backend-candle")))]
use super::routing::imported_base_snapshot_companions;
use super::routing::PreparedFileDispatch;
use super::sampling::resolved_option_or_manifest_u32;
use super::stream::drive_gen_items;
use super::stream::drive_gen_items_scored;
#[cfg(not(target_os = "macos"))]
use super::stream::start_cached_gen_stream;
#[cfg(not(target_os = "macos"))]
use super::stream::start_cached_gen_stream_after_cold_admission_with_placement;
#[cfg(target_os = "macos")]
use super::stream::start_cached_gen_stream_with_request_state;
#[cfg(not(target_os = "macos"))]
use super::stream::ColdLoadAdmission;
use super::stream::GenEvent;
#[cfg(target_os = "macos")]
use super::strict_control::build_control_conditioning;
use super::strict_control::preprocess_control_entry;
use super::strict_control::requested_control_kind;
use super::strict_control::resolve_control_source;
use super::strict_control::resolve_user_control_map;
use super::strict_control::trusted_control_weight_revision;
use super::strict_control::validate_control_kind;
use super::CancelFlag;
use super::Conditioning;
use super::GenerationOutput;
use super::GenerationRequest;
use super::Generator;
use super::Image;
use super::ImageOutputTarget;
#[cfg(not(target_os = "macos"))]
use super::ImagePlan;
use super::ImageRequest;
use super::LoadSpec;
use super::Progress;
use super::Quant;
use super::WeightsSource;
use crate::huggingface_snapshot_dir;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;
// Shared MLX/Candle in-place imported single-file Krea 2 checkpoint txt2img/img2img route
// (epic 14015 S0c, sc-14018/sc-14023/sc-14071).
// Renders a user-imported COMMUNITY checkpoint that is the Krea 2 **transformer only** (a bare DiT
// single file, e.g. a ComfyUI-exported `kreamania_variant5.safetensors`) — read in place, no copy, no
// re-download — by pairing it with a resident `krea_2` base tier that supplies the shared Qwen3-VL text
// encoder, Qwen VAE, tokenizer, and the DiT architecture config the single file omits. The assembly is
// a normal registry `LoadSpec` whose primary source is `WeightsSource::File(dit)` and whose
// `base_snapshot` companion supplies the shared components.
//
// The imported and snapshot shapes now share the same provider ids, cache, fit gate, residency policy,
// and planner seam (sc-18306). The old inference entrypoints remain construction shims only.
//
// Routing (S0d, sc-14019) already marks an imported/user image model whose declared `family` is `krea_2`
// as same-family routable; this lane is what actually loads it. A builtin Krea model (`krea_2_turbo` /
// `krea_2_raw`, both in `MODEL_TABLE`) resolves through `mlx_model` and loads from its snapshot turnkey —
// `resolve_imported_krea_dit` returns `None` for it, so the existing snapshot-dir Krea path is untouched.
//
// Scope (S0c + sc-14023 + sc-14071): dense bf16, descriptor-gated plain-int8-per-row, or native
// NVIDIA Kitchen NVFP4 single-file DiT,
// txt2img plus img2img (reference-guided latent-init off a single `referenceAssetId` + strength, resolved
// through the shared cross-platform `resolve_img2img_init_generic` on the SAME Turbo t2i descriptor — the
// engine keys img2img off a `Conditioning::Reference` on a non-edit descriptor, so BOTH the MLX and candle
// imported lanes get img2img). Both native backends also claim adapters, Kontext edit, and strict pose
// conditioning through the pinned runtime's file-loaded entrypoints. Descriptor contents and per-row
// scale shapes and packed formats are validated by the shared inference checkpoint loader.
// Native NVFP4 is deliberately narrower:
// Candle/NVIDIA t2i + img2img, without adapters, edit, or multi-phase assembly. Pose uses the native
// control provider.

/// The adapter/engine id recorded on imported-Krea assets + telemetry (distinct from the registry
/// `krea_2_turbo` / `krea_2_raw` builtins and their bespoke edit/control/multi-phase lanes).
#[cfg(target_os = "macos")]
pub(super) const KREA_IMPORTED_ENGINE: &str = "mlx_krea_imported";
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) const KREA_IMPORTED_ENGINE: &str = "candle_krea_imported";
/// The registry operation this request asks for — the SAME discrimination the plan-driven route
/// makes ([`checkpoint_plan_operation`]), not a second copy of it.
///
/// The two used to differ on one input: a pose set INSIDE edit mode resolved to `Pose` here and to
/// `Edit` there. Both lanes then refused that request, so nothing was mis-served, but two lanes
/// answering "which operation is this" differently is precisely the drift a per-request single-claim
/// discriminator cannot afford (sc-20644), so there is now one answer.
fn krea_imported_operation(request: &ImageRequest) -> gen_core::ImportedModelOperation {
    checkpoint_plan_operation(request)
}

/// Whether this request's checkpoint is **stored** in the NVFP4 source codec.
///
/// Reads the same `imported_entry_source_codec` the scheduler's admission gate reads (sc-21484,
/// epic 11037), so claim and dispatch cannot disagree about what the checkpoint is. The name says
/// what it means: this is the SOURCE fact. It does not say the run will execute the packed W4A4
/// operand — that depends on the host's probed capability and on the load receipt, neither of which
/// exists at route-selection time, and both of which are reported separately on the asset receipt
/// and the telemetry row.
fn krea_imported_native_nvfp4(request: &ImageRequest) -> bool {
    sceneworks_core::jobs_store::imported_entry_source_codec(&request.model_manifest_entry)
        == Some(sceneworks_core::checkpoint_weight_facts::NVFP4_CODEC_ID)
}

/// Resolve the exact imported source shape and operation through the live provider registry. An
/// absent row is an explicit refusal; sibling routes for the family are never unioned.
pub(super) fn krea_imported_descriptor(
    request: &ImageRequest,
) -> Option<gen_core::ModelDescriptor> {
    crate::inference_runtime::imported_model_descriptor(
        "krea_2",
        gen_core::ImportedModelSource::TransformerFile,
        krea_imported_operation(request),
    )
}
/// Pose-control identity for the imported lane. Value-identical to the builtin lane's
/// `KREA_CONTROL_*` constants, restated here because those live in the macOS-only `krea_control.rs`
/// while this file serves both native backends. Registry capability (`ConditioningKind::Control` on
/// the resolved [`krea_imported_descriptor`]) is what decides whether a backend serves pose at all;
/// the old `KREA_IMPORTED_SUPPORTS_*` booleans were replaced by that descriptor probe.
const KREA_IMPORTED_CONTROL_ENGINE_ID: &str = "krea_2_turbo_control";
const KREA_IMPORTED_CONTROL_DEFAULT_SCALE: f32 = 0.6;
const KREA_IMPORTED_CONTROL_SCALE_CAP: f32 = 0.85;
const KREA_IMPORTED_CONTROL_WEIGHTS_ENV: &str = "SCENEWORKS_CONTROLNET_KREA";
/// The base tier whose shared Qwen3-VL text encoder + Qwen VAE + tokenizer + DiT architecture config the
/// imported single-file transformer is paired with. The Turbo turnkey (`SceneWorks/krea-2-turbo-mlx`,
/// sc-7573) is the default base — its published Krea 2 architecture matches the community merges, and its
/// `bf16/` tier ships DENSE TE/VAE that pair correctly with either supported imported DiT encoding. NOT
/// configurable:
/// the single fixed default keeps the assembly deterministic (a per-request base override is a follow-up
/// if a Raw-base community checkpoint ever needs a different shared surface).
pub(super) const KREA_IMPORTED_BASE_REPO: &str = "SceneWorks/krea-2-turbo-mlx";
/// The dense `bf16/` subdir of [`KREA_IMPORTED_BASE_REPO`] — the DENSE TE/VAE tier (the `q4/`/`q8/` tiers
/// ship a packed transformer, but their TE/VAE would not pair with a dense imported DiT). Same `bf16/`
/// surface the candle INT8-ConvRot base uses (`resolve_krea_convrot`).
pub(super) const KREA_IMPORTED_BASE_TIER: &str = "bf16";
/// Denoise-steps fallback — the Krea 2 Turbo distilled default (the imported community merges are
/// distilled-Turbo dense merges, like variant5). The UI normally supplies `advanced.steps`; this only
/// applies when it does not.
pub(super) const KREA_IMPORTED_DEFAULT_STEPS: u32 = 8;
// The pinned Krea runtime's curated sampler falls back to Euler when `GenerationRequest.sampler` is
// absent. Name it explicitly in both the request and telemetry so execution and exported metadata
// cannot drift if that library default changes.
const KREA_IMPORTED_SAMPLER: &str = "euler";
const KREA_IMPORTED_MAX_EDIT_REFERENCES: usize = 2;

// The generic `imported_*` edit helpers main hoisted here are deliberately absent: epic 18304's
// `krea_imported_edit_reference_ids` / `krea_imported_has_edit_adapter` /
// `krea_imported_edit_conditioning` (and the inline fit-mode branch in
// `resolve_krea_imported_edit_conditioning`) are the same logic on owned values, and keeping both
// copies would leave two definitions of one contract free to drift apart.

/// A single-file checkpoint is one on-disk `.safetensors` FILE (the imported transformer), as opposed to
/// a diffusers snapshot DIRECTORY (a builtin turnkey tier). This is the single-file-vs-snapshot-dir
/// decision at the heart of S0c: a `true` here routes to the native single-file entrypoint; a directory
/// (`false`) keeps the registry snapshot-dir path. Pure (no settings / confinement), unit-testable alone.
pub(super) fn is_single_file_checkpoint(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
}

/// A diffusers snapshot / turnkey tier directory — a `model_index.json` / `config.json` pipeline marker
/// or a `transformer/` component subtree. Such a dir is a SNAPSHOT (the registry path), never a
/// single-file import, so it is excluded from the native entrypoint even when it also holds loose
/// `.safetensors` shards.
fn is_diffusers_snapshot_dir(dir: &Path) -> bool {
    dir.join("model_index.json").is_file()
        || dir.join("config.json").is_file()
        || dir.join("transformer").is_dir()
}

/// The single-file DiT to load from a resolved weights location: the path itself when it is a single
/// `.safetensors` FILE, or the LONE top-level `.safetensors` inside a single-file install DIRECTORY (the
/// model-import job writes the imported checkpoint plus an install marker into
/// `<data>/models/imports/<name>/`, so the checkpoint is the one weight file there). `None` for a
/// diffusers snapshot dir (a builtin turnkey tier — [`is_diffusers_snapshot_dir`]), a dir with zero or
/// more than one top-level `.safetensors`, or a non-safetensors file — those are not a single-file import.
pub(super) fn imported_dit_file(path: &Path) -> Option<PathBuf> {
    if is_single_file_checkpoint(path) {
        return Some(path.to_path_buf());
    }
    if !path.is_dir() || is_diffusers_snapshot_dir(path) {
        return None;
    }
    let mut found: Option<PathBuf> = None;
    for entry in std::fs::read_dir(path).ok()?.flatten() {
        let candidate = entry.path();
        if is_single_file_checkpoint(&candidate) {
            if found.is_some() {
                // More than one loose weight file → not the single-file shape the S0b loader takes.
                return None;
            }
            found = Some(candidate);
        }
    }
    found
}

/// Resolve the imported single-file Krea 2 DiT for `request`, or `None` when this is not an imported
/// single-file Krea job. `Some(file)` only when ALL hold:
///   - the model's declared `family` is `krea_2` (the S0d route-by-family family),
///   - the id is NOT a builtin engine model (`mlx_model` is `None`) — a builtin Krea loads from its
///     snapshot turnkey, never a single file, so this keeps the existing snapshot-dir path untouched,
///   - the model's weights location — an explicit `modelPath` (advanced or manifest) wins, else the
///     manifest entry's `paths.model` install dir the model-import job records — resolves, confined to
///     an app-managed root, to a single `.safetensors` DiT ([`imported_dit_file`]): the file directly,
///     or the lone weight file inside its single-file install dir, but NOT a diffusers snapshot dir.
///
/// Both the supplied location and the checkpoint selected from an install directory are confined by
/// `pin_app_managed_model_file` (a payload or child symlink can never point the checkpoint outside a
/// declared root; LAN jobs API, epic 4484), while retaining the lexical entry for lstat-pinned
/// re-opening (sc-18306).
#[cfg(all(target_os = "macos", test))]
pub(super) fn resolve_imported_krea_dit(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PathBuf>> {
    Ok(
        resolve_imported_krea_dit_pin(request, settings)?
            .map(|pin| pin.loader_path().to_path_buf()),
    )
}

pub(super) fn resolve_imported_krea_dit_pin(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<gen_core::PinnedWeightsFile>> {
    if request
        .model_manifest_entry
        .get("family")
        .and_then(Value::as_str)
        != Some("krea_2")
    {
        return Ok(None);
    }
    // A plan-backed entry (`importPlan.checkpointId`, epic 20398) whose REQUEST the plan-driven
    // route claims belongs to that route; this lane never also claims it, so one REQUEST has exactly
    // one owner (the single-claim discriminator).
    if request_is_checkpoint_plan_backed(request) {
        return Ok(None);
    }
    // A plan-backed entry whose request the plan route does NOT claim still runs here — Krea 2's
    // full surface is LoRA, img2img, Kontext edit, strict pose, multi-phase and Hires.fix, and the
    // plan route's body serves none of them. Its bytes are the plan's verified backbone layer, not a
    // directory scan, so the two routes hand this family's generation bodies identical inputs and a
    // fixed seed renders equal either way (sc-20644 AC1). This is also the ONLY way a LINKED
    // checkpoint reaches those shapes: it has no installed path for the scan below to find.
    if let Some(pin) = checkpoint_plan_bespoke_primary_pin(request, settings, "krea_2")? {
        return Ok(Some(pin));
    }
    // A builtin Krea engine id (in `MODEL_TABLE`) loads from its snapshot turnkey via the normal MLX
    // lane — never through the single-file entrypoint. Leaving those to the existing path is what keeps
    // builtin Krea rendering byte-identical (S0c requirement #3).
    if mlx_model(&request.model).is_some() {
        return Ok(None);
    }
    // An explicit `modelPath` (a future assembler could pin the file directly) wins; otherwise the
    // import job's recorded install dir (`paths.model`), which holds the single-file checkpoint.
    let Some(raw_path) = request
        .advanced_text("modelPath")
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .or_else(|| {
            request
                .model_manifest_entry
                .get("modelPath")
                .and_then(crate::payload::trimmed_value_str)
        })
        .or_else(|| {
            request
                .model_manifest_entry
                .get("paths")
                .and_then(|paths| paths.get("model"))
                .and_then(crate::payload::trimmed_value_str)
        })
    else {
        return Ok(None);
    };
    let confined = crate::paths::normalize_app_managed_model_path(
        settings,
        raw_path,
        "Imported Krea 2 checkpoint",
    )?;
    let candidate = if confined.is_dir() {
        // Select against the confined target, but retain the caller's lexical directory spelling in
        // the loader entry. Besides preserving extension/path dispatch, this lets the token fingerprint
        // every caller-visible parent component instead of silently switching to the canonical alias.
        imported_dit_file(&confined).and_then(|dit| {
            dit.file_name()
                .map(|file_name| Path::new(raw_path).join(file_name))
        })
    } else if imported_dit_file(Path::new(raw_path)).is_some() {
        Some(PathBuf::from(raw_path))
    } else {
        None
    };
    candidate
        .map(|dit| {
            crate::paths::pin_app_managed_model_file(settings, &dit, "Imported Krea 2 checkpoint")
        })
        .transpose()
}

/// Resolve the resident `krea_2` base tier snapshot dir that supplies the shared text encoder, VAE,
/// tokenizer, and DiT architecture config the imported single-file transformer omits — the `base_snapshot_dir`
/// argument of the S0b entrypoint. The default base is the Turbo turnkey's dense `bf16/` tier
/// ([`KREA_IMPORTED_BASE_REPO`] / [`KREA_IMPORTED_BASE_TIER`]), resolved from the HF cache via the shared
/// repo→cache-path helper. REQUIRES it installed and complete — `transformer/config.json` for the arch
/// config, plus POPULATED `text_encoder/ vae/ tokenizer/` component trees (weight files present, not
/// just the directories, so a torn base is caught here); a clear typed error otherwise so the user knows
/// to install the Krea 2 base first, rather than a raw mid-load "No such file or directory".
pub(super) fn resolve_krea_imported_base_tier(settings: &Settings) -> WorkerResult<PathBuf> {
    let base_missing = || {
        WorkerError::InvalidPayload(
            // Tagged, not bare prose (sc-20651 feature-end review): this resolver is registered in
            // the plan route's `CHECKPOINT_PLAN_RESIDENT_BASE_TIERS` table, so a plan-backed Krea 2
            // job surfaces this exact string as a checkpoint-plan refusal. The tag is what tests
            // and callers key on. The prose is what the user reads and may be reworded freely with
            // one exception: the ACTIONABLE INSTRUCTION "install the Krea 2 (Turbo) base model
            // first" is asserted, so that this refusal can never decay into a correctly-tagged
            // message that leaves the user with no next step.
            "[checkpoint-plan:missing-component] Krea 2 base model is not installed — install the \
             Krea 2 (Turbo) base model first. An imported Krea 2 checkpoint is the transformer \
             only; it is paired with the base model's text encoder, VAE, and tokenizer to run."
                .to_owned(),
        )
    };
    let base = huggingface_snapshot_dir(&settings.data_dir, KREA_IMPORTED_BASE_REPO)
        .map(|root| root.join(KREA_IMPORTED_BASE_TIER))
        .filter(|dir| krea_imported_base_tier_complete(dir))
        .ok_or_else(base_missing)?;
    Ok(base)
}

/// The base tier is loadable when it carries the shared components the single-file DiT pairs with: the
/// transformer's `config.json` (the arch config `Krea2Config::from_snapshot` reads — the WEIGHTS are the
/// imported file, not this tier's), plus POPULATED `text_encoder/`, `vae/`, and `tokenizer/` component
/// trees. Each component dir is probed for an actual payload file — a `.safetensors` weight for the
/// dense TE/VAE, the `tokenizer.json` the tokenizer loads — not merely for the directory's existence:
/// a half-downloaded / torn base whose component dirs were created but never filled would otherwise pass
/// this gate and fail deep inside the S0b load with a generic Engine "load failed" instead of the
/// friendly [`resolve_krea_imported_base_tier`] "install the Krea 2 base first" typed error.
pub(super) fn krea_imported_base_tier_complete(dir: &Path) -> bool {
    dir.join("transformer").join("config.json").is_file()
        && dir_has_safetensors(&dir.join("text_encoder"))
        && dir_has_safetensors(&dir.join("vae"))
        && dir.join("tokenizer").join("tokenizer.json").is_file()
}

/// True when `dir` holds at least one top-level `*.safetensors` weight file — the "is this component
/// dir actually populated, not just an empty shell left by a torn download" probe
/// [`krea_imported_base_tier_complete`] uses for the dense text encoder / VAE trees.
fn dir_has_safetensors(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .any(|entry| {
            entry
                .path()
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        })
}

/// True when this is an in-place imported single-file Krea 2 job the selected backend can serve: an
/// imported `krea_2`-family model whose `modelPath` resolves to a single `.safetensors` DiT, in one of
/// these shapes:
///   - **txt2img** (plain), on every backend;
///   - **img2img** (mode NOT `edit_image` + a single `referenceAssetId`, sc-14071 — reference-guided
///     latent-init the shared [`resolve_img2img_init_generic`] resolves to one `Conditioning::Reference`
///     on the Turbo t2i descriptor), on every backend (no adapter needed);
///   - **LoRAs** on t2i / img2img (sc-14111) and the **Kontext edit** surface (mode `edit_image` + a
///     conditioning image, sc-14119) on either native backend. This mirrors the scheduler's
///     `imported_image_request_family_eligible(adapters_supported)`, so claim and dispatch agree.
///     Candle also accepts low-rank LoRA/LoKr adapters over native NVFP4: its loader installs them
///     as additive residuals around packed `Nvfp4Linear` modules instead of folding them into the
///     packed base.
///   - a **strict-pose set** (a non-empty `advanced.poses` outside edit mode) on either native backend
///     whose native loader can assemble the pose control branch around the file-loaded DiT
///     (reachability now comes from the registered provider descriptor, not a static per-backend
///     flag). The base-tier control overlay is staged alongside
///     the TE/VAE/tokenizer the lane already resolves; an optional single
///     `referenceAssetId` on a pose job is the identity-likeness scoring source (the builtin
///     `krea_control_available` semantics), never an img2img init.
///
/// Everything needing base-tier identity components this lane does NOT stage stays rejected on EVERY
/// backend: a mask, a character / look, and a multi-phase `advanced.phases` list. Outside edit mode a
/// bare `sourceAssetId` and the plural `reference_asset_ids` edit set also stay rejected —
/// [`resolve_img2img_init_generic`] reads only `reference_asset_id`, so admitting either would
/// silently drop the source and render plain t2i (and the pose lane reads neither).
///
/// Deliberately does NOT gate on base-tier presence: a missing base surfaces as the loud
/// [`resolve_krea_imported_base_tier`] error in the handler rather than a silent fall-through to the stub.
/// Mirrors the shape of the other `…_available` predicates.
#[cfg(test)]
pub(super) fn krea_imported_request_shape_available(request: &ImageRequest) -> bool {
    krea_imported_request_shape_available_with_pose_count(request, pose_entries(request).len())
}

fn krea_imported_request_shape_available_with_pose_count(
    request: &ImageRequest,
    pose_count: usize,
) -> bool {
    let operation = krea_imported_operation(request);
    if krea_imported_native_nvfp4(request) {
        #[cfg(target_os = "macos")]
        {
            return false;
        }
        #[cfg(not(target_os = "macos"))]
        {
            if !matches!(
                operation,
                gen_core::ImportedModelOperation::Generate | gen_core::ImportedModelOperation::Pose
            ) {
                return false;
            }
        }
    }
    let options = request
        .resolved_advanced
        .as_ref()
        .expect("image options must be resolved");
    if sceneworks_core::jobs_store::imported_control_intent_is_material_resolved(options)
        && operation != gen_core::ImportedModelOperation::Pose
    {
        return false;
    }
    if operation == gen_core::ImportedModelOperation::Pose
        && !sceneworks_core::jobs_store::imported_pose_control_mode_is_supported_resolved(options)
    {
        return false;
    }
    let Some(descriptor) = krea_imported_descriptor(request) else {
        return false;
    };
    let caps = &descriptor.capabilities;
    if imported_model_quant(request, &descriptor, "Imported Krea 2").is_err() {
        return false;
    }
    // A strict-pose character id associates the output with Character Studio, as on the builtin
    // control lane. Other character/look shapes need identity components this loader does not own.
    if request.mask_asset_id.is_some()
        || (request.character_id.is_some() && operation != gen_core::ImportedModelOperation::Pose)
        || request.character_look_id.is_some()
    {
        return false;
    }
    if !request.loras.is_empty() && !(caps.supports_lora || caps.supports_lokr) {
        return false;
    }
    if request_has_multiphase(request) {
        return request.mode != "edit_image"
            && pose_count == 0
            && request.reference_asset_ids.is_empty()
            && request.reference_asset_id.is_none()
            && request.source_asset_id.is_none();
    }
    // Hires.fix on a POSE set has no lane: the strict-pose handler renders one image per pose and
    // never reads `hires_fix`, so admitting it would return a successful image that silently ignored
    // the request. Fail closed instead. Edit / img2img hires DO ride this lane — `krea_imported_
    // generate_one` threads the request conditioning into the first pass before refining it, so the
    // source is honored rather than dropped (this is why the guard is narrower than the shape gate
    // that preceded the two-pass rework).
    if request.hires_fix.enabled && pose_count > 0 {
        return false;
    }
    // A pose set inside edit mode is no lane anywhere (the builtin edit lane rejects it too), and
    // outside edit mode it requires a registered provider accepting Control conditioning.
    if pose_count > 0 {
        if request.mode == "edit_image"
            || !caps
                .conditioning
                .contains(&gen_core::ConditioningKind::Control)
        {
            return false;
        }
        #[cfg(target_os = "macos")]
        if requested_control_kind(request)
            .and_then(|kind| validate_control_kind(KREA_CONTROL_ENGINE_ID, &kind))
            .is_err()
        {
            return false;
        }
        // The plural edit set and a bare `sourceAssetId` would be silently dropped by the pose
        // render loop, so they stay rejected; a single `referenceAssetId` is the likeness source.
        if !request.reference_asset_ids.is_empty() || request.source_asset_id.is_some() {
            return false;
        }
        return true;
    }

    if request.mode == "edit_image" {
        // Kontext edit (sc-14119): an adapter-capable backend + a conditioning image (any of the
        // edit-reference fields, in `edit_reference_ids` priority). The required `krea2_identity_edit`
        // LoRA is enforced in the handler (R5). Inline the field probe (rather than the macOS-only
        // `edit_reference_ids`) so this shared predicate compiles on the candle lane too.
        let has_edit_reference = !request.reference_asset_ids.is_empty()
            || non_empty(&request.reference_asset_id)
            || non_empty(&request.source_asset_id);
        let accepts_reference = caps
            .conditioning
            .contains(&gen_core::ConditioningKind::Reference);
        let accepts_multi = caps
            .conditioning
            .contains(&gen_core::ConditioningKind::MultiReference);
        return has_edit_reference
            && accepts_reference
            && (request.reference_asset_ids.len() <= 1 || accepts_multi);
    }

    // Non-edit t2i / img2img. img2img rides a single `referenceAssetId`; the plural edit set and a bare
    // `sourceAssetId` stay rejected here (the img2img resolve reads only `reference_asset_id`).
    if !request.reference_asset_ids.is_empty() || request.source_asset_id.is_some() {
        return false;
    }
    if request.reference_asset_id.is_some()
        && !caps
            .conditioning
            .contains(&gen_core::ConditioningKind::Reference)
    {
        return false;
    }
    true
}

#[cfg(test)]
pub(super) fn krea_imported_available(request: &ImageRequest, settings: &Settings) -> bool {
    krea_imported_request_shape_available(request)
        && matches!(
            resolve_imported_krea_dit_pin(request, settings),
            Ok(Some(_))
        )
}

/// The imported lane keys img2img on the request shape it advertises, not the optional `ui.img2img`
/// presentation hint in `modelManifestEntry`. LAN/API clients may submit the same family-validated
/// shape without UI metadata; treating that as t2i would silently drop the source.
pub(super) fn krea_imported_img2img_requested(request: &ImageRequest) -> bool {
    request.mode != "edit_image" && non_empty(&request.reference_asset_id)
}

/// True when this is an imported single-file Krea 2 **strict-pose** job a native backend serves: a
/// non-edit pose set on an imported `krea_2`-family checkpoint that the imported request-shape gate
/// admits (which already requires the resolved descriptor to accept `Control` conditioning). Split
/// out so the router can claim the pose set into its own route arm ([`ImageRoute::KreaImportedControl`],
/// one image per pose) ahead of the plain per-image [`ImageRoute::KreaImported`] t2i/img2img arm.
///
/// macOS production routes through [`prepare_krea_imported_control_sources`] instead, so there this
/// is the test-facing probe; the candle route resolver calls it directly.
#[cfg(any(
    all(target_os = "macos", test),
    all(not(target_os = "macos"), feature = "backend-candle")
))]
pub(super) fn krea_imported_control_available(request: &ImageRequest, settings: &Settings) -> bool {
    krea_imported_control_available_with_pose_count(request, settings, pose_entries(request).len())
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn krea_imported_control_available_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> bool {
    krea_imported_control_available_with_pose_count(
        execution,
        settings,
        execution.pose_source_count(),
    )
}

#[cfg(any(
    all(target_os = "macos", test),
    all(not(target_os = "macos"), feature = "backend-candle")
))]
fn krea_imported_control_available_with_pose_count(
    request: &ImageRequest,
    settings: &Settings,
    pose_count: usize,
) -> bool {
    request.mode != "edit_image"
        && pose_count > 0
        && krea_imported_request_shape_available_with_pose_count(request, pose_count)
        && matches!(
            resolve_imported_krea_dit_pin(request, settings),
            Ok(Some(_))
        )
}

#[derive(Debug)]
pub(super) struct PreparedKreaImportedSources {
    pub(super) dit_pin: gen_core::PinnedWeightsFile,
    pub(super) prepared_adapters: PreparedAdapters,
}

#[cfg(target_os = "macos")]
#[derive(Debug)]
pub(super) struct PreparedKreaImportedControlSources {
    pub(super) dit_pin: gen_core::PinnedWeightsFile,
    pub(super) control_pin: gen_core::PinnedWeightsFile,
    pub(super) prepared_adapters: PreparedAdapters,
}

/// Resolve the pose control-branch overlay for the imported lane **cache-only** (epic 17625 AC9: a
/// render must never fetch weights). Resolution order mirrors the builtin
/// [`ensure_krea_control_weights`] minus its download tail: the `SCENEWORKS_CONTROLNET_KREA` env →
/// an `advanced.controlWeights.path` (a studio-trained / registered LOCAL overlay the API resolved,
/// already root-confined by [`krea_control_payload_overlay_path`]) → the installed hosted overlay
/// (an `advanced.controlWeights.{repo,filename}` override with its catalog-authorized revision, else
/// the default published beta pin) read out of the Model-Manager-populated cache via the shared
/// cache-only [`crate::downloads::resolve_hf_component_file`].
///
/// A missing install is an actionable "install it from the Model Manager" error naming the exact
/// component — the overlay is declared in `config/manifests/builtin.control_overlays.jsonc`, so it
/// installs like any other model — rather than a silent multi-hundred-megabyte fetch inside a job.
/// This is why the imported lane does NOT reuse the builtin lane's download-on-first-use helper:
/// that helper is a grandfathered job-time download site, and `job_time_download_guard` forbids new
/// ones.
#[cfg(all(target_os = "macos", test))]
pub(super) fn resolve_krea_imported_control_overlay(
    settings: &Settings,
    request: &ImageRequest,
) -> WorkerResult<PathBuf> {
    Ok(
        resolve_krea_imported_control_overlay_pin(settings, request)?
            .loader_path()
            .to_path_buf(),
    )
}

/// Pin the payload-selected overlay from its lexical entry. A missing confined path preserves the
/// existing hosted-overlay fallback, while an existing path is pinned and two-sided-confined in one
/// operation so resolution cannot erase or race the entry identity.
#[cfg(target_os = "macos")]
pub(super) fn pin_krea_imported_payload_control_overlay(
    settings: &Settings,
    request: &ImageRequest,
) -> WorkerResult<Option<gen_core::PinnedWeightsFile>> {
    let Some(path) = krea_control_payload_overlay_raw_path(request) else {
        return Ok(None);
    };
    if path.is_file() {
        return crate::paths::pin_app_managed_model_file(
            settings,
            &path,
            "Krea 2 pose ControlNet overlay",
        )
        .map(Some);
    }
    // Keep the historical missing-path fallback, but do not let an out-of-root missing payload avoid
    // the same confinement rejection an existing payload receives.
    crate::paths::normalize_app_managed_model_path(
        settings,
        path.to_string_lossy().as_ref(),
        "Krea 2 pose ControlNet overlay",
    )?;
    Ok(None)
}

#[cfg(target_os = "macos")]
fn resolve_krea_imported_control_overlay_pin(
    settings: &Settings,
    request: &ImageRequest,
) -> WorkerResult<gen_core::PinnedWeightsFile> {
    if let Ok(path) = std::env::var(KREA_IMPORTED_CONTROL_WEIGHTS_ENV) {
        let path = PathBuf::from(path.trim());
        if path.is_file() {
            return crate::paths::pin_operator_model_file(
                &path,
                "SCENEWORKS_CONTROLNET_KREA overlay",
            );
        }
    }
    if let Some(pin) = pin_krea_imported_payload_control_overlay(settings, request)? {
        return Ok(pin);
    }
    let (repo, file) = krea_control_overlay_repo_file(request)?;
    let revision =
        trusted_control_weight_revision(request, KREA_IMPORTED_CONTROL_ENGINE_ID, &repo, &file)?;
    let path = crate::downloads::resolve_hf_component_file(settings, &repo, &revision, &file)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "Krea 2 pose ControlNet overlay is not installed — install it from the Model \
                 Manager ({repo} / {file}), then run the pose set again. An imported Krea 2 \
                 checkpoint is the transformer only; the pose control branch is a separate trained \
                 overlay."
            ))
        })?;
    crate::paths::pin_app_managed_model_file(settings, &path, "Krea 2 pose ControlNet overlay")
}

/// Candle counterpart of [`resolve_krea_imported_control_overlay_pin`]. The candle control lane
/// stays on the uncached bespoke loader (it takes plain paths, not a prepared `LoadSpec`), so it
/// resolves the overlay to a path through the candle control helpers rather than a pinned token.
/// Same cache-only resolution order: env → payload path → installed hosted overlay, never a
/// job-time download.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn resolve_krea_imported_control_overlay(
    settings: &Settings,
    request: &ImageRequest,
) -> WorkerResult<PathBuf> {
    if let Ok(path) = std::env::var(KREA_IMPORTED_CONTROL_WEIGHTS_ENV) {
        let path = PathBuf::from(path.trim());
        if path.is_file() {
            return Ok(path);
        }
    }
    if let Some(path) = krea_control_candle::krea_control_payload_overlay_path(settings, request)? {
        if path.is_file() {
            return Ok(path);
        }
    }
    let (repo, file) = krea_control_candle::krea_control_overlay_repo_file(request)?;
    let revision =
        trusted_control_weight_revision(request, KREA_IMPORTED_CONTROL_ENGINE_ID, &repo, &file)?;
    crate::downloads::resolve_hf_component_file(settings, &repo, &revision, &file).ok_or_else(
        || {
            WorkerError::InvalidPayload(format!(
            "Krea 2 pose ControlNet overlay is not installed — install it from the Model Manager \
             ({repo} / {file}), then run the pose set again. An imported Krea 2 checkpoint is the \
             transformer only; the pose control branch is a separate trained overlay."
        ))
        },
    )
}

/// Exercise the legacy imported selector in Mac tests; production uses the resolved route below.
#[cfg(all(test, target_os = "macos"))]
pub(super) fn prepare_krea_imported_sources(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PreparedKreaImportedSources>> {
    prepare_krea_imported_sources_with_pose_count(request, settings, pose_entries(request).len())
}

pub(super) fn prepare_krea_imported_sources_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> WorkerResult<Option<PreparedKreaImportedSources>> {
    prepare_krea_imported_sources_with_pose_count(
        execution,
        settings,
        execution.pose_source_count(),
    )
}

fn prepare_krea_imported_sources_with_pose_count(
    request: &ImageRequest,
    settings: &Settings,
    pose_count: usize,
) -> WorkerResult<Option<PreparedKreaImportedSources>> {
    if !krea_imported_request_shape_available_with_pose_count(request, pose_count) || pose_count > 0
    {
        return Ok(None);
    }
    let Some(dit_pin) = resolve_imported_krea_dit_pin(request, settings)? else {
        return Ok(None);
    };
    let prepared_adapters = resolve_prepared_adapters(request, settings)?;
    Ok(Some(PreparedKreaImportedSources {
        dit_pin,
        prepared_adapters,
    }))
}

/// Prepared strict-pose counterpart: primary DiT, control overlay, and the complete ordered adapter
/// stack are all selected exactly once and carried through dispatch.
#[cfg(target_os = "macos")]
#[cfg(test)]
pub(super) fn prepare_krea_imported_control_sources(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PreparedKreaImportedControlSources>> {
    prepare_krea_imported_control_sources_with_pose_count(
        request,
        settings,
        pose_entries(request).len(),
    )
}

#[cfg(target_os = "macos")]
pub(super) fn prepare_krea_imported_control_sources_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> WorkerResult<Option<PreparedKreaImportedControlSources>> {
    prepare_krea_imported_control_sources_with_pose_count(
        execution,
        settings,
        execution.pose_source_count(),
    )
}

#[cfg(target_os = "macos")]
fn prepare_krea_imported_control_sources_with_pose_count(
    request: &ImageRequest,
    settings: &Settings,
    pose_count: usize,
) -> WorkerResult<Option<PreparedKreaImportedControlSources>> {
    if request.mode == "edit_image"
        || pose_count == 0
        || !krea_imported_request_shape_available_with_pose_count(request, pose_count)
    {
        return Ok(None);
    }
    let Some(dit_pin) = resolve_imported_krea_dit_pin(request, settings)? else {
        return Ok(None);
    };
    let control_pin = resolve_krea_imported_control_overlay_pin(settings, request)?;
    let prepared_adapters = resolve_prepared_adapters(request, settings)?;
    Ok(Some(PreparedKreaImportedControlSources {
        dit_pin,
        control_pin,
        prepared_adapters,
    }))
}

/// The identity-likeness face stack (SCRFD + ArcFace) resolved **cache-only** — the scoring-side
/// twin of [`resolve_krea_imported_control_overlay`], and the reason this lane does not call the
/// shared `stage_likeness` (which downloads the stack on first use, a job-time download site).
///
/// Both weights are resolved out of the app-managed Hugging Face cache through the shared
/// [`crate::downloads::resolve_hf_component_file`] at the pinned `SceneWorks/instantid-mlx`
/// revision — NOT the legacy `<data_dir>/cache/instantid-mlx` dir the download-on-first-use helper
/// writes, which `job_time_download_guard`'s cache-destination rule reserves for the migrated
/// lanes. The scorer takes a directory, so this returns the snapshot dir the two files share,
/// having proved both are present.
///
/// `None` when the stack is not installed, which the caller treats as non-fatal exactly as
/// `stage_likeness` does on a staging failure: likeness scores are omitted and the pose set still
/// renders. So an uninstalled face stack costs the optional scores, never the render — and never a
/// mid-render download.
fn resolve_installed_face_stack_dir(settings: &Settings) -> Option<PathBuf> {
    let resolve = |file: &str| {
        crate::downloads::resolve_hf_component_file(
            settings,
            INSTANTID_MLX_REPO,
            INSTANTID_MLX_REVISION,
            file,
        )
    };
    let scrfd = resolve(INSTANTID_SCRFD_FILE);
    let arcface = resolve(INSTANTID_ARCFACE_FILE);
    match (scrfd, arcface) {
        // Both components resolved from the same snapshot; hand the scorer their shared parent.
        (Some(scrfd), Some(_)) => scrfd.parent().map(std::path::Path::to_path_buf),
        _ => {
            tracing::warn!(
                repo = INSTANTID_MLX_REPO,
                "identity face stack is not installed; imported-Krea pose likeness scores omitted \
                 (generation continues)"
            );
            None
        }
    }
}

/// Flat telemetry recorded on imported-Krea strict-pose assets: the imported-lane identity fields
/// (engine / checkpoint / base, mirroring [`krea_imported_raw_settings`]) plus the control-lane
/// fields the builtin `krea_control_raw_settings` records (control engine / scale / pose count; no
/// guidance — the distilled Turbo merge is CFG-free).
fn krea_imported_control_raw_settings(
    request: &ImageRequest,
    steps: u32,
    control_scale: f32,
    pose_count: usize,
    adapter_count: usize,
    dit: Option<&Path>,
) -> JsonObject {
    let mut raw = krea_imported_raw_settings(request, steps, false, adapter_count, dit);
    raw.entry("guidanceScale".to_owned()).or_insert(Value::Null);
    raw.insert("controlScale".to_owned(), json!(control_scale));
    raw.insert("poseCount".to_owned(), json!(pose_count));
    raw.insert(
        "controlEngine".to_owned(),
        Value::String(KREA_IMPORTED_CONTROL_ENGINE_ID.to_owned()),
    );
    raw
}

/// Real MLX imported-checkpoint Krea 2 strict-pose generation: one image per pose, each conditioned
/// on a full DWPose skeleton via the trained control-branch overlay riding the FILE-LOADED imported
/// DiT (the imported twin of [`generate_krea_control_stream`], assembled through the registered
/// `krea_2_turbo_control` provider with a File primary). The
/// imported DiT is paired with the resident base tier's TE/VAE/tokenizer
/// ([`resolve_krea_imported_base_tier`] — the same staging the t2i lane uses) plus the pose control
/// overlay ([`resolve_krea_imported_control_overlay`] — the same env → payload-path → pinned
/// hosted-repo lookup as the builtin lane, but cache-only so jobs never download weights). Job
/// LoRA/LoKr adapters install on the
/// imported DiT (the branch is never an adapter target); `control_scale = 0` is engine-proven
/// byte-identical to the imported base. Shares one seed across the pose set (noise-derived
/// attributes constant, only the pose changes) and scores identity likeness against an optional
/// `referenceAssetId`, exactly like the builtin lane.
///
/// Memory. The loaded generator's contract carries the BUILTIN `krea_2_turbo_control` provider id
/// and calibration fingerprint (the native control contract deliberately does not mint an imported
/// identity), so provider-keyed machinery — the contract, the safety check, the request scope —
/// resolves identically to the builtin lane.
///
/// The promoted ENVELOPE, however, is deliberately NOT reused, and `None` is passed for the
/// resolved-artifact provenance on purpose rather than by omission. Promoted `krea_2_turbo_control`
/// evidence is artifact-bound, and every measured record in the corpus was captured on the **q4**
/// base tier (fixture `krea-pose-control-q4-seed16099`). The imported native-control assembly does
/// support an explicit Q4/Q8 load-time selection; without one it materializes the imported file as
/// dense bf16. Even a Q4 selection cannot inherit that promoted record, because the user's imported
/// DiT has no pinned artifact identity proving it is the measured checkpoint. The request therefore
/// stays on the conservative estimate path. That estimate sees the real assembly: the primary File
/// DiT, its requested quant tier, the resolved dense `bf16` companion tier, the control overlay, and
/// adapter files.
///
/// Note what it would actually take for this lane to serve promoted numbers, so the estimate path
/// is not mistaken for a one-line gap: promoted evidence is ARTIFACT-bound, and an imported DiT is
/// a user file with no pinned repository/revision/variant to bind to — so a dense-tier capture
/// alone would not reach it. Reuse would need an explicit policy plus provenance proving the imported
/// file is the exact artifact/load shape represented by a promoted record before inheritance applies.
/// That is an evidence-reuse policy change, not a binding.
///
/// Independently of the estimate, the generator's own measured, architecture-keyed feasibility
/// check (`control_geometry_fits`, sized off the arch config + branch block count + tiers) guards
/// the render exactly as it does the builtin lane.
#[cfg(target_os = "macos")]
pub(super) async fn generate_krea_imported_control_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    dispatch: PreparedFileDispatch<'_, PreparedKreaImportedControlSources>,
    execution: &super::conditioning::ResolvedImageExecution,
    target: ImageOutputTarget<'_>,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let ImageOutputTarget {
        project_path,
        backend,
    } = target;
    let PreparedFileDispatch { plan, sources } = dispatch;
    let request = &plan.request;
    request
        .reject_active_nag("Krea pose control")
        .map_err(WorkerError::InvalidPayload)?;
    request
        .reject_active_pag("Krea pose control")
        .map_err(WorkerError::InvalidPayload)?;
    request
        .reject_chained_denoise_passes("Krea imported pose control")
        .map_err(WorkerError::InvalidPayload)?;
    let PreparedKreaImportedControlSources {
        dit_pin,
        control_pin,
        prepared_adapters,
    } = sources;
    let dit = dit_pin.loader_path().to_path_buf();
    // Require the resident base tier before any compute — a clear "install the Krea 2 base first"
    // error (the shared TE/VAE/tokenizer + arch config the control assembly pairs the DiT with).
    let base_dir = resolve_krea_imported_base_tier(settings)?;
    let descriptor = krea_imported_descriptor(request).ok_or_else(|| {
        WorkerError::InvalidPayload(
            "This runtime has no registered imported Krea pose provider.".to_owned(),
        )
    })?;
    let (quant, quant_bits) = imported_model_quant(request, &descriptor, "Imported Krea 2")?;
    let control_weights = control_pin.loader_path().to_path_buf();
    let PreparedAdapters {
        specs: adapters,
        pins: adapter_pins,
    } = prepared_adapters;

    let steps = krea_control_steps(request);
    let control_scale = super::sampling::resolved_f32_clamped(
        request,
        "controlScale",
        KREA_IMPORTED_CONTROL_DEFAULT_SCALE,
        0.0..=KREA_IMPORTED_CONTROL_SCALE_CAP,
    );

    // Shared strict-control driver: validate the requested ControlKind against the engine's
    // supported_kinds (krea_2_turbo_control = {Pose}) and resolve an optional user-supplied
    // control-map passthrough — identical to the builtin lane.
    let control_kind = requested_control_kind(request)?;
    validate_control_kind(KREA_IMPORTED_CONTROL_ENGINE_ID, &control_kind)?;
    let user_control = resolve_user_control_map(request, settings, project_path)?;
    let control_source = resolve_control_source(request, settings, project_path)?;

    let poses = execution.poses().to_vec();
    let count = poses.len();
    let mut raw_settings = krea_imported_control_raw_settings(
        request,
        steps,
        control_scale,
        count,
        adapters.len(),
        Some(dit.as_path()),
    );
    raw_settings.insert(
        "mlxQuantize".to_owned(),
        quant_bits.map(Value::from).unwrap_or(Value::Null),
    );
    // Strict pose shares one seed across the set so noise-derived attributes stay constant.
    let seed = resolve_seed(request, 0);

    // Identity-likeness scoring (epic 4406): same generator-agnostic seam as the builtin lane —
    // all non-fatal, the set still renders when the reference/staging is unavailable.
    let likeness_source = resolve_control_identity_source(request, settings, project_path);
    let face_stack_dir = likeness_source
        .is_some()
        .then(|| resolve_installed_face_stack_dir(settings))
        .flatten();

    let sampling = super::sampling::explicit_sampling_request(request);
    let prompt = request.prompt.clone();
    let text_style_gain = resolve_text_style_gain(request);
    let (width, height) = (request.width, request.height);
    let stickwidth = crate::openpose_skeleton::body_stickwidth(width, height);
    let adapter_count = adapters.len();

    // The actual imported assembly is the fit/cache/provider source of truth: primary File DiT, base
    // snapshot companion, control overlay, and adapters. The provider reports the File's own bytes;
    // it does not relabel a directory-tier rung-4 measurement as imported evidence.
    let checkpoint =
        super::stream::ImportedCheckpointPublisher::new(&request.model_manifest_entry, &dit_pin);
    let mut spec = LoadSpec::new(WeightsSource::File(dit))
        .with_component(
            gen_core::BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(base_dir),
        )
        .with_control(WeightsSource::File(control_weights.clone()));
    if !adapters.is_empty() {
        spec = spec.with_adapters(adapters);
    }
    if let Some(quant) = quant {
        spec = spec.with_quant(quant);
    }
    spec = attach_selected_decoder_unprepared(
        spec,
        KREA_IMPORTED_CONTROL_ENGINE_ID,
        request,
        settings,
    )?;
    let decoder_pin =
        selected_decoder_component_pin(&spec, KREA_IMPORTED_CONTROL_ENGINE_ID, request, settings)?;
    spec = prepare_manifest_text_encoder_with_file_pins(
        spec,
        KREA_IMPORTED_CONTROL_ENGINE_ID,
        request,
        settings,
        std::iter::once(dit_pin)
            .chain(std::iter::once(control_pin))
            .chain(adapter_pins)
            .chain(decoder_pin),
        "Krea 2 imported pose source preparation failed",
    )?;
    let memory_plan = crate::mlx_fit_gate::MlxRequestPlan::try_for_spec_and_manifest(
        KREA_IMPORTED_CONTROL_ENGINE_ID,
        &request.model,
        &spec,
        Some(&request.model_manifest_entry),
        None,
    )?;
    // Imported and builtin Krea pose routes send the same one-Control request. Keep their admitted
    // geometry and measured lane identity on the shared constructor so neither call site can drift
    // back to declaring zero references while gen-core derives one from `Conditioning::Control`.
    let memory_inputs = krea_control_memory_inputs(width, height, &request.mode);

    let exact_replay_pin = request.exact_replay_memory_pin();
    let overlay_bytes =
        crate::admission::image::request_overlay_bytes_for_minimum(&request.loras, Some(&spec));
    let tier_label = memory_plan.tier_label();
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "mlx",
        tier_label,
        width,
        height,
        1,
        1,
        overlay_bytes,
        &request.mode,
        exact_replay_pin.is_some(),
    );
    let run_warning_runtime = tokio::runtime::Handle::current();
    let run_warning_api = api.clone();
    let run_warning_settings = settings.clone();
    let run_warning_job_id = job.id.clone();
    let (cancel, rx, blocking) = start_cached_gen_stream_with_request_state(
        job.id.clone(),
        KREA_IMPORTED_CONTROL_ENGINE_ID,
        adapter_count,
        crate::generator_cache::GeneratorRequestLoad::from(spec).with_minimum(cell_minimum.clone()),
        "Krea 2 imported checkpoint pose-control load failed".to_owned(),
        move |model,
              initial_cache_state,
              loaded_policy,
              warm_policy,
              external_committed_bytes,
              tx,
              cancel| {
            let user_control = user_control.as_ref();
            let control_source = control_source.as_ref();
            // Build the per-job identity-likeness scorer ONCE on the generator-worker thread (the
            // `!Send` face stack lives here); the source identity is embedded once, reused per pose.
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some((source, _))) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            let likeness_source_ref = likeness_source.as_ref().map(|(_, id)| id.clone());
            let mut cache_state = initial_cache_state;
            // sc-18317: ONE warm hit is ONE decision, but this lane evaluates the request once per
            // pose. Hand the reporting copy to the first evaluation and silenced copies to the rest,
            // so every pose is still floored by a granted switch while the event fires once.
            let mut warm_policy = crate::execution_planner::WarmPolicyOnce::new(warm_policy);
            let facts_tx = tx.clone();
            drive_gen_items_scored(tx, poses, move |_index, pose, preview, on_progress| {
                let control = preprocess_control_entry(
                    &control_kind,
                    user_control,
                    Some(&pose),
                    control_source,
                    width,
                    height,
                    stickwidth,
                    None,
                )?;
                // The pose `Control` is the only conditioning (pose renders from noise; no
                // identity img2img-init on the Krea control lane).
                let conditioning =
                    build_control_conditioning(control, control_kind.clone(), control_scale, None);
                let memory_evaluation = crate::mlx_fit_gate::evaluate_request_with_minimum(
                    model,
                    &memory_plan,
                    &memory_inputs,
                    cache_state,
                    loaded_policy.offload_policy,
                    warm_policy.take(),
                    external_committed_bytes,
                    cell_minimum.as_ref(),
                    exact_replay_pin.as_ref(),
                )?;
                if let Some(warning) =
                    crate::admission::image::below_minimum_warning_for_mlx_evaluation(
                        &memory_evaluation,
                        cell_minimum.as_ref(),
                        exact_replay_pin.as_ref(),
                    )
                {
                    crate::progress::spawn_report_memory_warning(
                        &run_warning_runtime,
                        run_warning_api.clone(),
                        run_warning_settings.clone(),
                        run_warning_job_id.clone(),
                        warning,
                    );
                }
                cache_state = gen_core::MemoryCacheState::Warm;
                let (out_w, out_h, pixels) = krea_control_generate_one(
                    model,
                    &prompt,
                    width,
                    height,
                    seed,
                    steps,
                    &sampling,
                    conditioning,
                    text_style_gain,
                    preview,
                    &cancel,
                    on_progress,
                    Some(&memory_evaluation),
                )?;
                let face_likeness = scorer
                    .as_ref()
                    .map(|scorer| {
                        crate::face_likeness::score_generated_image(
                            Some(scorer),
                            &Image {
                                width: out_w,
                                height: out_h,
                                pixels: pixels.clone(),
                            },
                            likeness_source_ref.as_deref(),
                        )
                    })
                    .transpose()?
                    .flatten();
                checkpoint.publish(&facts_tx, model);
                Ok(Some((seed, out_w, out_h, pixels, face_likeness)))
            })
        },
    );

    consume_gen_events(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        KREA_IMPORTED_ENGINE,
        &raw_settings,
        count,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

/// Build the Candle control spec through the provider's quantization contract. Native NVFP4
/// remains a stored format; Q4/Q8 are explicit quantize-on-load instructions for dense imports.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn imported_candle_control_load_spec(
    request: &ImageRequest,
    dit: &Path,
    base: &Path,
    control: &Path,
    adapters: Vec<gen_core::AdapterSpec>,
) -> WorkerResult<LoadSpec> {
    let descriptor = krea_imported_descriptor(request).ok_or_else(|| {
        WorkerError::Engine("Krea pose control provider is not registered".to_owned())
    })?;
    let (quant, _) = imported_model_quant(request, &descriptor, "Krea 2 imported pose")?;
    let mut spec = LoadSpec::new(WeightsSource::File(dit.to_path_buf()))
        .with_component(
            gen_core::BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(base.to_path_buf()),
        )
        .with_control(WeightsSource::File(control.to_path_buf()))
        .with_adapters(adapters);
    if let Some(quant) = quant {
        spec = spec.with_quant(quant);
    }
    Ok(spec)
}

/// Candle twin of the imported strict-pose lane. Its uncached assembly consumes a prepared
/// `LoadSpec`, preserving the selected quant tier and the admitted source identities.
///
/// Because it is diverted around the generator cache it gates itself, exactly like the other bespoke
/// candle routes: [`admit_conditioning_paths`] prices the resolved dense base tier as the footprint
/// proxy for the file-loaded DiT, plus the actual pose overlay and every job adapter, BEFORE
/// `start_gen_stream` can allocate anything (sc-16069).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) async fn generate_krea_imported_control_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    execution: &super::conditioning::ResolvedImageExecution,
    target: ImageOutputTarget<'_>,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let ImageOutputTarget {
        project_path,
        backend,
    } = target;
    let request = &plan.request;
    request
        .reject_active_nag("Krea pose control")
        .map_err(WorkerError::InvalidPayload)?;
    request
        .reject_active_pag("Krea pose control")
        .map_err(WorkerError::InvalidPayload)?;
    request
        .reject_chained_denoise_passes("Krea imported pose control")
        .map_err(WorkerError::InvalidPayload)?;
    let dit_pin = resolve_imported_krea_dit_pin(request, settings)?.ok_or_else(|| {
        WorkerError::InvalidPayload(
            "Imported Krea 2 checkpoint could not be resolved (family/modelPath/single-file)"
                .to_owned(),
        )
    })?;
    let dit = dit_pin.loader_path().to_path_buf();
    // Require the resident base tier before any compute — a clear "install the Krea 2 base first"
    // error (the shared TE/VAE/tokenizer + arch config the control assembly pairs the DiT with).
    let base_dir = resolve_krea_imported_base_tier(settings)?;
    // Cache-only (epic 17625 AC9): a render never fetches weights — a missing overlay is an
    // actionable "install it from the Model Manager" error before any compute.
    let control_weights = resolve_krea_imported_control_overlay(settings, request)?;
    // Job LoRA/LoKr adapters ride additively on the imported DiT (path-confined by the shared
    // helper); the pose control branch is never adapted.
    let PreparedAdapters {
        specs: adapters,
        pins: adapter_pins,
    } = resolve_prepared_adapters(request, settings)?;
    let control_pin = gen_core::PinnedWeightsFile::pin(&control_weights)
        .map_err(|error| crate::generation_error("Krea pose overlay pin failed", error))?;

    // Conditioning-overlay admission (sc-16069) — the dense Krea trunk, the pose-control branch, and
    // every job adapter are held co-resident by this bespoke assembly.
    {
        let cond_exact_replay = request.exact_replay_memory_pin();
        let cond_overlay_bytes =
            crate::admission::image::request_overlay_bytes_for_minimum(&request.loras, None);
        let cond_minimum = crate::admission::image::image_cell_minimum_for_manifest(
            &request.model,
            &request.model_manifest_entry,
            "candle",
            "bf16",
            request.width,
            request.height,
            request.execution_batch(),
            1,
            cond_overlay_bytes,
            &request.mode,
            cond_exact_replay.is_some(),
        );
        let mut overlays = vec![control_weights.as_path()];
        overlays.extend(adapters.iter().map(|adapter| adapter.path.as_path()));
        if let Some(warning) = admit_conditioning_paths(
            settings,
            &request.model,
            "imported Krea 2 pose ControlNet",
            &base_dir,
            &overlays,
            cond_minimum.as_ref(),
            cond_exact_replay.as_ref(),
        )
        .await?
        {
            crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
        }
    }

    let steps =
        resolved_option_or_manifest_u32(request, "steps", KREA_IMPORTED_DEFAULT_STEPS, 1..=100);
    let control_scale = super::sampling::resolved_f32_clamped(
        request,
        "controlScale",
        KREA_IMPORTED_CONTROL_DEFAULT_SCALE,
        0.0..=KREA_IMPORTED_CONTROL_SCALE_CAP,
    );

    // Shared strict-control driver: validate the requested ControlKind against the engine's
    // supported_kinds (krea_2_turbo_control = {Pose}) and resolve an optional user-supplied
    // control-map passthrough — identical to the builtin lane.
    let control_kind = requested_control_kind(request)?;
    validate_control_kind(KREA_IMPORTED_CONTROL_ENGINE_ID, &control_kind)?;
    let user_control = resolve_user_control_map(request, settings, project_path)?;
    let control_source = resolve_control_source(request, settings, project_path)?;

    let poses = execution.poses().to_vec();
    let count = poses.len();
    let raw_settings = krea_imported_control_raw_settings(
        request,
        steps,
        control_scale,
        count,
        adapters.len(),
        Some(dit.as_path()),
    );
    // Strict pose shares one seed across the set so noise-derived attributes stay constant.
    let seed = resolve_seed(request, 0);

    // Identity-likeness scoring (epic 4406): same generator-agnostic seam as the builtin lane —
    // all non-fatal, the set still renders when the reference/staging is unavailable.
    let likeness_source = resolve_control_identity_source(request, settings, project_path);
    let face_stack_dir = likeness_source
        .is_some()
        .then(|| resolve_installed_face_stack_dir(settings))
        .flatten();

    let sampling = super::sampling::explicit_sampling_request(request);
    let prompt = request.prompt.clone();
    let text_style_gain = resolve_text_style_gain(request);
    let (width, height) = (request.width, request.height);
    let stickwidth = crate::openpose_skeleton::body_stickwidth(width, height);
    let adapter_count = adapters.len();

    let checkpoint =
        super::stream::ImportedCheckpointPublisher::new(&request.model_manifest_entry, &dit_pin);
    let spec =
        imported_candle_control_load_spec(request, &dit, &base_dir, &control_weights, adapters)?;
    let spec = prepare_manifest_text_encoder_with_file_pins(
        spec,
        KREA_IMPORTED_CONTROL_ENGINE_ID,
        request,
        settings,
        std::iter::once(dit_pin)
            .chain(std::iter::once(control_pin))
            .chain(adapter_pins),
        "Krea 2 imported pose source preparation failed",
    )?;

    let (cancel, rx, blocking) = start_cached_gen_stream(
        job.id.clone(),
        KREA_IMPORTED_CONTROL_ENGINE_ID,
        adapter_count,
        spec,
        "Krea 2 imported checkpoint pose-control load failed".to_owned(),
        move |generator, tx, cancel| {
            let user_control = user_control.as_ref();
            let control_source = control_source.as_ref();
            // Build the per-job identity-likeness scorer ONCE on the owner thread (the `!Send`
            // face stack lives here); the source identity is embedded once, reused per pose.
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some((source, _))) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            let likeness_source_ref = likeness_source.as_ref().map(|(_, id)| id.clone());
            let facts_tx = tx.clone();
            drive_gen_items_scored(tx, poses, move |index, pose, preview, on_progress| {
                let control = preprocess_control_entry(
                    &control_kind,
                    user_control,
                    Some(&pose),
                    control_source,
                    width,
                    height,
                    stickwidth,
                    None,
                )?;
                let mut req = GenerationRequest {
                    prompt: prompt.clone(),
                    guidance: sampling.guidance,
                    negative_prompt: sampling.negative_prompt.clone(),
                    sampler: sampling.sampler.clone(),
                    scheduler: sampling.scheduler.clone(),
                    scheduler_shift: sampling.scheduler_shift,
                    width,
                    height,
                    count: 1,
                    steps: Some(steps),
                    seed: Some(seed as u64),
                    conditioning: vec![Conditioning::Control {
                        image: control,
                        kind: control_kind.clone(),
                        scale: Some(control_scale),
                    }],
                    preview,
                    cancel: cancel.clone(),
                    ..Default::default()
                };
                if let Some(gain) = text_style_gain {
                    req.extensions.krea_mut().text_style_gain = Some(gain);
                }
                let (image, execution, _pag) = execute_planned_or_direct_single_image(
                    generator,
                    &mut req,
                    None,
                    None,
                    "Krea imported pose",
                    on_progress,
                )?;
                let _ = send_execution_report(&facts_tx, index, execution)?;
                let (out_w, out_h, pixels) = (image.width, image.height, image.pixels);
                let face_likeness = scorer
                    .as_ref()
                    .map(|scorer| {
                        crate::face_likeness::score_generated_image(
                            Some(scorer),
                            &Image {
                                width: out_w,
                                height: out_h,
                                pixels: pixels.clone(),
                            },
                            likeness_source_ref.as_deref(),
                        )
                    })
                    .transpose()?
                    .flatten();
                checkpoint.publish(&facts_tx, generator);
                Ok(Some((seed, out_w, out_h, pixels, face_likeness)))
            })
        },
    );

    consume_gen_events(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        KREA_IMPORTED_ENGINE,
        &raw_settings,
        count,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

/// Build the img2img conditioning for the imported Krea lane (sc-14071): a resolved reference + strength
/// becomes a single `Conditioning::Reference` — byte-identical to the generic lane's `identity_init`
/// path, which the engine routes to `generate_turbo_img2img` off a Reference on the (non-edit) Turbo t2i
/// descriptor. A plain txt2img job (`None`) yields the empty conditioning. Pure (no I/O), so the img2img
/// wiring is unit-testable without loading a real reference asset or a generator. Cross-platform (NOT
/// macOS-gated): the cross-platform [`generate_krea_imported_stream`] calls it, so the MLX and candle
/// imported lanes both thread img2img through this helper.
pub(super) fn krea_imported_conditioning(img2img: Option<(Image, f32)>) -> Vec<Conditioning> {
    match img2img {
        Some((image, strength)) => vec![Conditioning::Reference {
            image,
            strength: Some(strength),
        }],
        None => Vec::new(),
    }
}

/// Explicit imported-checkpoint quant selection. Absence preserves the checkpoint's own effective
/// encoding; a selected load-time tier is accepted only when the exact provider advertises it.
pub(super) fn imported_model_quant(
    request: &ImageRequest,
    descriptor: &gen_core::ModelDescriptor,
    label: &str,
) -> WorkerResult<(Option<Quant>, Option<i64>)> {
    let named = request
        .advanced_text("quantTier")
        .or_else(|| request.advanced_text("quant"))
        .map(str::trim)
        .map(str::to_ascii_lowercase);
    let bits = request.resolved_quant_bits();
    let selected = if krea_imported_native_nvfp4(request) {
        // Whether NVFP4 rides the LoadSpec at all is the PROVIDER's vocabulary, not the entry's:
        // a provider advertising `Quant::Nvfp4` (the Krea single-file lane) takes the explicit
        // instruction, while one that does not (the Krea pose or FLUX.2 Klein single-file lane)
        // derives the packing from the file's compiled plan and takes no quant on its spec — its
        // `supported_quants` lists only the quantize-on-load tiers q4/q8. Either way the request
        // tier is vetted here: anything other than "nvfp4" or nothing must never reach the
        // NVFP4-stored bytes.
        let advertises_nvfp4 = descriptor
            .capabilities
            .supported_quants
            .contains(&Quant::Nvfp4);
        match named.as_deref() {
            None if bits.is_none() => advertises_nvfp4.then_some(Quant::Nvfp4),
            Some("nvfp4") if bits.is_none() => advertises_nvfp4.then_some(Quant::Nvfp4),
            Some(other) => {
                return Err(WorkerError::InvalidPayload(format!(
                    "{label} is stored as native NVFP4 and cannot be loaded as '{other}'."
                )))
            }
            None => {
                return Err(WorkerError::InvalidPayload(format!(
                    "{label} is stored as native NVFP4 and does not accept mlxQuantize."
                )))
            }
        }
    } else if let Some(named) = named.as_deref() {
        match named {
            "nvfp4" => Some(Quant::Nvfp4),
            "q4" => Some(Quant::Q4),
            "q8" => Some(Quant::Q8),
            "bf16" | "dense" => None,
            other => {
                return Err(WorkerError::InvalidPayload(format!(
                    "{label} quant tier '{other}' is unknown; use bf16, nvfp4, q8, or q4."
                )))
            }
        }
    } else {
        let Some(bits) = bits else {
            return Ok((None, None));
        };
        match crate::payload::tier_for_bits(Some(bits), "bf16") {
            "q4" => Some(Quant::Q4),
            "q8" => Some(Quant::Q8),
            _ => None,
        }
    };
    if let Some(quant) = selected {
        if !descriptor.capabilities.supported_quants.contains(&quant) {
            return Err(WorkerError::InvalidPayload(format!(
                "The registered provider '{}' does not support imported {:?} quantization.",
                descriptor.id, quant
            )));
        }
    }
    let bits = match selected {
        Some(Quant::Q4) => Some(4),
        Some(Quant::Q8) => Some(8),
        Some(Quant::Nvfp4 | Quant::Fp8Rowwise) | None => None,
    };
    Ok((selected, bits))
}

/// Flat telemetry recorded on imported-Krea assets. No guidance — the imported distilled-Turbo merges
/// are CFG-free (the Turbo descriptor advertises `supports_guidance=false`). `is_edit` records the
/// Kontext edit lane (sc-14119) vs plain t2i/img2img, and `adapter_count` the number of applied
/// LoRA/LoKr adapters (sc-14111 — the edit identity LoRA included).
///
/// # The three checkpoint facts
///
/// `checkpointWeightFacts` (sc-21484, epic 11037) records what the imported checkpoint's weights
/// are **stored** in, what this **host** can execute in that packing, and — separately — what the
/// load actually **materialized**, rather than letting the single `quantTier`/`mlxQuantize` value
/// stand for all three. `advanced.quantTier: "nvfp4"` says which variant the user asked for; it
/// does not say the run executed NVFP4 natively, and on a pre-Blackwell host, a datacenter
/// `sm_100`, a Mac or a CPU box it did not. The facts object is absent when the entry carries no
/// verified source classification — absent, never defaulted.
pub(super) fn krea_imported_raw_settings(
    request: &ImageRequest,
    steps: u32,
    is_edit: bool,
    adapter_count: usize,
    dit: Option<&Path>,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    crate::checkpoint_weight_facts_host::insert_facts_into_raw_settings(
        &mut raw,
        crate::checkpoint_weight_facts_host::imported_checkpoint_facts(
            &request.model_manifest_entry,
            dit,
            crate::checkpoint_weight_facts_host::materialization_from_runtime(None),
        )
        .as_ref(),
    );
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("numInferenceSteps".to_owned(), json!(steps));
    raw.insert(
        "resolvedSampler".to_owned(),
        Value::String(
            super::sampling::read_resolved_image_sampling_knobs(request)
                .0
                .unwrap_or_else(|| KREA_IMPORTED_SAMPLER.to_owned()),
        ),
    );
    raw.insert(
        "mode".to_owned(),
        Value::String(
            if is_edit {
                "edit_image"
            } else {
                "text_to_image"
            }
            .to_owned(),
        ),
    );
    raw.insert("adapterCount".to_owned(), json!(adapter_count));
    raw.insert(
        "engine".to_owned(),
        Value::String(KREA_IMPORTED_ENGINE.to_owned()),
    );
    raw.insert(
        "importedCheckpoint".to_owned(),
        Value::String(request.model.clone()),
    );
    raw.insert(
        "kreaImportedBase".to_owned(),
        Value::String(format!(
            "{KREA_IMPORTED_BASE_REPO}#{KREA_IMPORTED_BASE_TIER}"
        )),
    );
    if request.hires_fix.enabled {
        raw.insert(
            "hiresFix".to_owned(),
            serde_json::to_value(&request.hires_fix).expect("HiresFixRequest is serializable"),
        );
    }
    raw
}

fn krea_imported_edit_reference_ids(request: &ImageRequest) -> Vec<String> {
    if !request.reference_asset_ids.is_empty() {
        return request.reference_asset_ids.clone();
    }
    request
        .reference_asset_id
        .as_deref()
        .or(request.source_asset_id.as_deref())
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(|id| vec![id.to_owned()])
        .unwrap_or_default()
}

fn krea_imported_has_edit_adapter(request: &ImageRequest) -> bool {
    request.loras.iter().any(|lora| {
        lora.get("conditioningRole")
            .and_then(Value::as_str)
            .map(|role| role.trim().to_ascii_lowercase().replace('-', "_") == "image_edit")
            .unwrap_or(false)
    })
}

fn krea_imported_edit_conditioning(references: Vec<Image>) -> Vec<Conditioning> {
    if references.len() == 1 {
        vec![Conditioning::Reference {
            image: references.into_iter().next().expect("one reference"),
            strength: None,
        }]
    } else {
        vec![Conditioning::MultiReference { images: references }]
    }
}

/// Resolve cross-platform edit conditioning after route selection pinned the adapter stack. The
/// Kontext edit surface (sc-14119) is served on BOTH native backends now, so this is not macOS-gated;
/// the adapter stack itself is prepared during route selection rather than resolved here.
pub(super) fn resolve_krea_imported_edit_conditioning(
    request: &ImageRequest,
    settings: &Settings,
    project_path: &Path,
) -> WorkerResult<Option<Vec<Conditioning>>> {
    if request.mode != "edit_image" {
        return Ok(None);
    }
    // R5 (epic 10871): the bare transformer cannot edit without the `krea2_identity_edit` LoRA — the
    // in-context / grounded source conditioning is inert without the trained weights. Require it before
    // any compute, mirroring the builtin `generate_krea_edit_stream`.
    if !krea_imported_has_edit_adapter(request) {
        return Err(WorkerError::InvalidPayload(
            "Krea 2 edit requires the Krea 2 Identity Edit LoRA (or another image-edit LoRA): without \
             it the source-image conditioning is inert. Select it in the LoRA picker."
                .to_owned(),
        ));
    }
    let reference_ids = krea_imported_edit_reference_ids(request);
    if reference_ids.is_empty() {
        return Err(WorkerError::InvalidPayload(
            "Krea 2 edit requires a source image.".to_owned(),
        ));
    }
    if reference_ids.len() > KREA_IMPORTED_MAX_EDIT_REFERENCES {
        return Err(WorkerError::InvalidPayload(format!(
            "Krea 2 edit takes at most {KREA_IMPORTED_MAX_EDIT_REFERENCES} images (image 1, then \
             image 2)."
        )));
    }
    let mut sources = Vec::with_capacity(reference_ids.len());
    for id in &reference_ids {
        sources.push(load_reference_image(
            &settings.data_dir,
            &request.project_id,
            id,
            project_path,
        )?);
    }
    let sources = if request.fit_mode == "stretch" {
        sources
    } else {
        sources
            .into_iter()
            .map(|source| {
                fit_engine_image(source, request.width, request.height, &request.fit_mode)
            })
            .collect::<WorkerResult<Vec<_>>>()?
    };
    Ok(Some(krea_imported_edit_conditioning(sources)))
}

#[cfg(target_os = "macos")]
fn krea_imported_reference_count(conditioning: &[Conditioning]) -> u32 {
    conditioning.iter().fold(0_u32, |count, item| {
        let increment = match item {
            Conditioning::Reference { .. } => 1,
            Conditioning::MultiReference { images } => {
                u32::try_from(images.len()).unwrap_or(u32::MAX)
            }
            _ => 0,
        };
        count.saturating_add(increment)
    })
}

/// Request identity handed to MLX admission for the imported Krea assembly. Hires admission names
/// the heavier final refinement (one generated-image reference); its first pass receives a derived
/// base-size context immediately before execution.
#[cfg(target_os = "macos")]
pub(super) fn krea_imported_memory_inputs(
    request: &ImageRequest,
    conditioning: &[Conditioning],
    hires: Option<&KreaHiresMemory>,
    adapter_count: usize,
    phase_pag_workspace: Option<u64>,
) -> crate::mlx_fit_gate::MlxRequestInputs {
    let request_reference_count = krea_imported_reference_count(conditioning);
    let reference_count = hires.map_or(request_reference_count, |hires| hires.reference_count);
    let (width, height) = hires.map_or((request.width, request.height), |hires| hires.output_size);
    let mut overlays = Vec::new();
    // Match the generic MLX lane: geometry describes the heaviest provider pass, while overlays
    // describe only caller-supplied request resources. A t2i hires refinement therefore has one
    // geometry reference and no caller-supplied reference overlay.
    if request_reference_count > 0 {
        overlays.push(format!("references:{request_reference_count}"));
    }
    if adapter_count > 0 {
        overlays.push(format!("adapters:{adapter_count}"));
    }
    crate::mlx_fit_gate::MlxRequestInputs {
        native_batch: 1,
        width,
        height,
        count: request.count,
        mode: request.mode.clone(),
        overlay: (!overlays.is_empty()).then(|| overlays.join("+")),
        has_reference: reference_count > 0,
        reference_count,
        use_pid: false,
        has_phases: phase_pag_workspace.is_some(),
        conditioning_windows: None,
        negative_branch: false,
        prefix_kv_cache_eligible: false,
        reference_resources: None,
        pag_workspace_bytes: hires
            .map(|hires| hires.pag_workspace_bytes)
            .or(phase_pag_workspace)
            .unwrap_or_else(|| {
                let base_steps = resolved_option_or_manifest_u32(
                    request,
                    "steps",
                    KREA_IMPORTED_DEFAULT_STEPS,
                    1..=100,
                );
                crate::execution_planner::request_pag_workspace_bytes(
                    request,
                    request.width,
                    request.height,
                    1,
                    base_steps,
                    None,
                )
            }),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn krea_imported_pass_request(
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    sampling: &GenerationRequest,
    conditioning: Vec<Conditioning>,
    text_style_gain: Option<f32>,
) -> GenerationRequest {
    let mut req = GenerationRequest {
        prompt: prompt.to_owned(),
        width,
        height,
        count: 1,
        seed: Some(seed as u64),
        steps: Some(steps),
        sampler: sampling
            .sampler
            .clone()
            .or_else(|| Some(KREA_IMPORTED_SAMPLER.into())),
        scheduler: sampling.scheduler.clone(),
        scheduler_shift: sampling.scheduler_shift,
        guidance: sampling.guidance,
        negative_prompt: sampling.negative_prompt.clone(),
        conditioning,
        ..Default::default()
    };
    req.features.pag = sampling.features.pag.clone();
    req.features.nag = sampling.features.nag.clone();
    req.features.low_res_start = sampling.features.low_res_start;
    if let Some(gain) = text_style_gain {
        req.extensions.krea_mut().text_style_gain = Some(gain);
    }
    req
}

fn render_krea_imported_pass(
    generator: &dyn Generator,
    mut request: GenerationRequest,
    plan: Option<&gen_core::RenderPlan>,
    memory_context: Option<&gen_core::MemoryRunContext>,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<super::render::GuidedPixels> {
    let report = match plan {
        Some(plan) => crate::memory_strategy::generate_with_scope_report_planned(
            generator,
            &mut request,
            plan,
            memory_context,
            on_progress,
        ),
        None => crate::memory_strategy::generate_with_scope_report(
            generator,
            &mut request,
            memory_context,
            on_progress,
        ),
    }
    .map_err(|error| {
        crate::generation_error("Krea 2 imported checkpoint generation failed", error)
    })?;
    let reports = super::render::GuidanceReports {
        pag: report.pag,
        nag: report.nag,
        low_res_start: report.low_res_start,
    };
    match report.output {
        Some(GenerationOutput::Images(mut images)) => {
            if plan.is_some() && images.len() != 1 {
                return Err(WorkerError::Engine(format!(
                    "Krea Hires.fix pass returned {} images, expected one",
                    images.len()
                )));
            }
            let image = images.pop().ok_or_else(|| {
                WorkerError::Engine("Krea 2 imported checkpoint produced no image".to_owned())
            })?;
            Ok((image.width, image.height, image.pixels, reports))
        }
        _ => Err(WorkerError::Engine(
            "Krea 2 imported checkpoint returned non-image output".to_owned(),
        )),
    }
}

pub(super) struct KreaHiresMemory {
    #[cfg(target_os = "macos")]
    output_size: (u32, u32),
    #[cfg(target_os = "macos")]
    reference_count: u32,
    pag_workspace_bytes: u64,
    workspace_bytes: u64,
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    host_bytes: u64,
}

pub(super) struct PreparedKreaHires {
    requests: [GenerationRequest; 2],
    plan: gen_core::MultiPassRenderPlan,
    spec: std::sync::Arc<LoadSpec>,
}

impl PreparedKreaHires {
    pub(super) fn prepare(
        registry: &gen_core::ProviderRegistry,
        spec: std::sync::Arc<LoadSpec>,
        first: GenerationRequest,
        hires: HiresRefinement,
    ) -> WorkerResult<Self> {
        let engine_id = "krea_2_turbo";
        let refine = hires.refinement_request(
            &first,
            gen_core::OutputChannels::Rgb,
            first.memory,
            &super::PromptEnhance::default(),
            gen_core::PromptEnhancementSink::default(),
            None,
        );
        let plan = super::render::compile_hires_multi_pass_plan(
            registry,
            engine_id,
            &spec,
            &first,
            &refine,
            hires.produced_reference,
        )?
        .ok_or_else(|| {
            WorkerError::Engine(format!(
                "{engine_id}: Hires.fix route has no registered pre-load render planner"
            ))
        })?;
        Ok(Self {
            requests: [first, refine],
            plan,
            spec,
        })
    }

    pub(super) fn passes(&self) -> (&gen_core::RenderPlan, &gen_core::RenderPlan) {
        (&self.plan.passes()[0], &self.plan.passes()[1])
    }

    #[cfg(test)]
    pub(super) fn requests(&self) -> &[GenerationRequest; 2] {
        &self.requests
    }

    pub(super) fn memory(
        &self,
        pag_capability: Option<&gen_core::PagCapability>,
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        config: &crate::inference_runtime::cuda::converters::krea::Krea2Config,
    ) -> WorkerResult<KreaHiresMemory> {
        let (first, refine) = self.passes();
        let base = first.output_size();
        let target = refine.output_size();
        let pag_workspace_bytes = [first, refine]
            .into_iter()
            .zip(&self.requests)
            .map(|(pass, request)| {
                let (width, height) = pass.output_size();
                crate::execution_planner::pag_workspace_bytes(
                    width,
                    height,
                    1,
                    pass.executed_steps() as u32,
                    pag_capability,
                    request.features.pag.as_ref(),
                )
            })
            .max()
            .unwrap_or(0);
        let domain = if cfg!(target_os = "macos") {
            gen_core::MemoryBudgetDomain::UnifiedMemory
        } else {
            gen_core::MemoryBudgetDomain::DeviceVram
        };
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        let (reference_encode, forward_base, forward_refine, decode_base, decode_refine) = {
            let workspace = |size, plan: &gen_core::RenderPlan| {
                crate::execution_planner::krea_hires_cuda_workspace(
                    size,
                    plan.executed_steps(),
                    config.hidden_size as u64,
                    config.intermediate_size as u64,
                    config.num_attention_heads as u64,
                    crate::inference_runtime::cuda::converters::krea::KREA_HIRES_ATTENTION_SCORE_BUDGET,
                )
            };
            let base = workspace(base, first);
            let refine = workspace(target, refine);
            (
                refine.encode_bytes,
                base.forward_bytes,
                refine.forward_bytes,
                base.decode_bytes,
                refine.decode_bytes,
            )
        };
        #[cfg(target_os = "macos")]
        let (reference_encode, forward_base, forward_refine, decode_base, decode_refine) =
            (0, 0, 0, 0, 0);
        let pricing = crate::execution_planner::price_eng2_hires_fix_request_live_set_plan(
            "krea_2_turbo",
            domain,
            base.0,
            base.1,
            first.executed_steps() as u32,
            target.0,
            target.1,
            refine.executed_steps() as u32,
            1,
            &[],
            None,
            false,
            false,
            0,
            0,
            0,
            reference_encode,
            0,
            forward_base,
            forward_refine,
            decode_base,
            decode_refine,
        )?;
        Ok(KreaHiresMemory {
            #[cfg(target_os = "macos")]
            output_size: target,
            #[cfg(target_os = "macos")]
            reference_count: refine.reference_count(),
            pag_workspace_bytes,
            // MLX already prices the final single-reference render at target geometry. The
            // discrete imported route starts with a pinned source-only floor.
            workspace_bytes: if domain == gen_core::MemoryBudgetDomain::UnifiedMemory {
                pricing.transition_peak_bytes
            } else {
                pricing.priced_domain_peak.request_peak_bytes
            },
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            host_bytes: crate::execution_planner::krea_hires_host_workspace_bytes(base, target),
        })
    }

    #[cfg(target_os = "macos")]
    fn generate_mlx(
        self,
        generator: &dyn Generator,
        loaded_policy: crate::generator_cache::ExecutionPolicy,
        evaluation: &crate::mlx_fit_gate::MlxRequestEvaluation,
        preview: gen_core::PreviewSink,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> WorkerResult<super::render::GuidedPixels> {
        let (base, _) = self.passes();
        let base_context = derive_base_pass_memory_context(
            &evaluation.context,
            base.output_size(),
            base.reference_count(),
        );
        self.generate(
            generator,
            loaded_policy,
            Some(evaluation.memory),
            [&base_context, &evaluation.context],
            preview,
            cancel,
            on_progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate(
        self,
        generator: &dyn Generator,
        loaded_policy: crate::generator_cache::ExecutionPolicy,
        request_memory: Option<gen_core::GenerationMemory>,
        contexts: [&gen_core::MemoryRunContext; 2],
        preview: gen_core::PreviewSink,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> WorkerResult<super::render::GuidedPixels> {
        let Self {
            requests,
            plan,
            spec,
        } = self;
        let plan = if let Some(loaded_spec) = loaded_krea_spec(&spec, loaded_policy) {
            plan.rebind_load_placement(&loaded_spec).map_err(|error| {
                crate::generation_error("Krea Hires.fix placement changed", error)
            })?
        } else {
            plan
        };
        let first_plan = &plan.passes()[0];
        let refine_plan = &plan.passes()[1];
        let mut requests = requests;
        for request in &mut requests {
            request.memory = request_memory;
            request.preview = preview.clone();
            request.cancel = cancel.clone();
        }
        let [first, mut refine] = requests;
        let [first_context, refine_context] = contexts;
        let steps = first.steps.unwrap_or(0);
        let refine_steps = refine.steps.unwrap_or(0);
        let (base_reports, (width, height, pixels, mut reports)) = drive_hires_passes(
            steps,
            refine_steps,
            refine_plan.output_size(),
            Some(refine_plan),
            cancel,
            on_progress,
            |progress| {
                let (width, height, pixels, base_reports) = render_krea_imported_pass(
                    generator,
                    first,
                    Some(first_plan),
                    Some(first_context),
                    progress,
                )?;
                Ok((
                    Image {
                        width,
                        height,
                        pixels,
                    },
                    base_reports,
                ))
            },
            |reference, progress| {
                let strength = refine_plan
                    .produced_reference()
                    .and_then(|reference| reference.strength);
                refine.conditioning = vec![Conditioning::Reference {
                    image: reference,
                    strength,
                }];
                render_krea_imported_pass(
                    generator,
                    refine,
                    Some(refine_plan),
                    Some(refine_context),
                    progress,
                )
            },
        )?;
        reports.nag = super::render::combine_nag_pass_reports(base_reports.nag, reports.nag);
        reports.low_res_start = base_reports.low_res_start;
        Ok((width, height, pixels, reports))
    }
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn candle_hires_adapter_device_bytes(spec: &LoadSpec) -> gen_core::Result<u64> {
    // Empty phases price the provider's default ordered stack, including one independently
    // installed copy of each projection per slot and its BF16 compute cache.
    let installed =
        crate::inference_runtime::cuda::converters::krea::phase_adapter_memory(spec, &[])?
            .device_bytes;
    Ok(installed.max(candle_hires_fold_upload_bytes(spec)?))
}

#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
fn candle_hires_fold_upload_bytes(spec: &LoadSpec) -> gen_core::Result<u64> {
    if !matches!(spec.weights, WeightsSource::File(_)) {
        return Ok(0);
    }
    // The native-file loader folds .diff/.diff_b into CPU F32 weights and uploads each
    // result before casting to the base dtype. The base contract already prices the
    // final weights. The largest F32 upload is transient, before residual installation.
    spec.adapters.iter().try_fold(0_u64, |peak, adapter| {
        let upload = spec.read_file_unchanged_if_prepared(&adapter.path, |path| {
            gen_core::weightsmeta::safetensors_path_tensor_headers(path)?
                .into_iter()
                .filter(|header| header.name.ends_with(".diff") || header.name.ends_with(".diff_b"))
                .try_fold(0_u64, |peak, header| {
                    let elements = header.element_count()?;
                    Ok::<_, gen_core::Error>(peak.max(elements.saturating_mul(4)))
                })
        })?;
        Ok(peak.max(upload))
    })
}

#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
pub(super) fn candle_hires_missing_weight_bytes(
    facts: &gen_core::MemoryAssetFacts,
    encoder_bytes: u64,
    adapter_bytes: u64,
    base_is_retained: bool,
    encoder_is_retained: bool,
) -> WorkerResult<u64> {
    if facts.conditioning_bytes == 0
        || facts.transformer_bytes == 0
        || encoder_bytes == 0
        || facts.decoder_bytes < encoder_bytes
    {
        return Err(WorkerError::InvalidPayload(
            "Imported Krea Hires.fix could not price the pinned transformer, text encoder and VAE."
                .into(),
        ));
    }
    let base = if base_is_retained {
        0
    } else {
        facts
            .base_bytes
            .saturating_sub(encoder_bytes)
            .saturating_add(adapter_bytes)
    };
    Ok(if encoder_is_retained {
        base
    } else {
        base.saturating_add(encoder_bytes)
    })
}

#[cfg(test)]
#[test]
fn candle_hires_same_key_retry_charges_physically_missing_weights() {
    let facts = gen_core::MemoryAssetFacts {
        base_bytes: 3_100,
        conditioning_bytes: 900,
        transformer_bytes: 1_800,
        decoder_bytes: 400,
        overlay_bytes: 0,
    };
    let encoder_bytes = 300;
    let adapter_bytes = 150;
    let budget = gen_core::MemoryBudget {
        total_bytes: 3_000,
        committed_bytes: 500,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    };
    let cold_or_rejected =
        candle_hires_missing_weight_bytes(&facts, encoder_bytes, adapter_bytes, false, false)
            .unwrap();
    let base_only =
        candle_hires_missing_weight_bytes(&facts, encoder_bytes, adapter_bytes, true, false)
            .unwrap();
    let both = candle_hires_missing_weight_bytes(&facts, encoder_bytes, adapter_bytes, true, true)
        .unwrap();
    assert_eq!(cold_or_rejected, 3_250);
    assert!(!budget.fits(cold_or_rejected));
    assert_eq!(base_only, 300);
    assert!(budget.fits(base_only));
    assert_eq!(both, 0);
}

#[cfg(all(test, not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_hires_prices_bf16_adapters_per_ordered_slot() {
    let fixture = tempfile::tempdir().unwrap();
    let path = fixture.path().join("lora.safetensors");
    let factor_elements = 256 * 4;
    let factor_bytes = factor_elements * 2;
    let header = json!({
        "transformer_blocks.0.attn.to_q.lora_A.weight": {
            "dtype": "BF16", "shape": [4, 256], "data_offsets": [0, factor_bytes],
        },
        "transformer_blocks.0.attn.to_q.lora_B.weight": {
            "dtype": "BF16", "shape": [256, 4], "data_offsets": [factor_bytes, 2 * factor_bytes],
        },
    });
    let header = serde_json::to_vec(&header).unwrap();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.resize(file.len() + 2 * factor_bytes, 0);
    std::fs::write(&path, file).unwrap();

    let prepared = |adapters| {
        let mut spec =
            LoadSpec::new(WeightsSource::Dir(fixture.path().to_owned())).with_adapters(adapters);
        spec.prepare_file_sources().unwrap();
        spec
    };
    let first = gen_core::AdapterSpec::new(path.clone(), 0.25, gen_core::AdapterKind::Lora);
    let second = gen_core::AdapterSpec::new(path, 0.75, gen_core::AdapterKind::Lora);
    let one_slot = candle_hires_adapter_device_bytes(&prepared(vec![first.clone()])).unwrap();
    assert_eq!(one_slot, 2 * factor_elements as u64 * (4 + 2));
    assert_eq!(
        candle_hires_adapter_device_bytes(&prepared(vec![first, second])).unwrap(),
        2 * one_slot,
    );
}

#[cfg(test)]
#[test]
fn candle_hires_prices_folded_bf16_delta_upload_at_f32() {
    let fixture = tempfile::tempdir().unwrap();
    let path = fixture.path().join("diff.safetensors");
    let header =
        br#"{"text_fusion.projector.diff":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend_from_slice(&[0; 12]);
    std::fs::write(&path, file).unwrap();
    let checkpoint = fixture.path().join("imported.safetensors");
    std::fs::write(&checkpoint, []).unwrap();
    let mut spec = LoadSpec::new(WeightsSource::File(checkpoint)).with_adapters(vec![
        gen_core::AdapterSpec::new(path, 1.0, gen_core::AdapterKind::Lora),
    ]);
    spec.prepare_file_sources().unwrap();

    assert_eq!(candle_hires_fold_upload_bytes(&spec).unwrap(), 6 * 4);
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    assert!(candle_hires_adapter_device_bytes(&spec).unwrap() >= 6 * 4);
}

/// Candle's imported checkpoint uses the source floor and explicit workspaces. Scope geometry
/// comes from each compiled pass and runtime identity from the loaded contract.
#[cfg(any(test, all(not(target_os = "macos"), feature = "backend-candle")))]
pub(super) fn candle_hires_context(
    contract: &gen_core::MemoryProviderContract,
    quant: Option<gen_core::Quant>,
    plan: &gen_core::RenderPlan,
    cache_state: gen_core::MemoryCacheState,
    budget: gen_core::MemoryBudget,
    predicted_peak_bytes: u64,
) -> gen_core::MemoryRunContext {
    let (width, height) = plan.output_size();
    let reference_count = plan.reference_count();
    let (calibration_abi, calibration_fingerprint) = contract
        .calibration
        .as_ref()
        .map_or((0, String::new()), |id| (id.abi, id.fingerprint.clone()));
    gen_core::MemoryRunContext {
        selection: gen_core::MemorySelection {
            strategy: gen_core::MemoryStrategy::Resident,
            parameters: Default::default(),
            tier: gen_core::MemoryNumericTier {
                precision: gen_core::Precision::Bf16,
                quant,
                component_precision_floors: &[],
            },
        },
        optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
        calibration_abi,
        calibration_fingerprint,
        load_shape: contract.load_shape,
        mode: if reference_count == 0 {
            gen_core::MemoryMode::TextToImage
        } else {
            gen_core::MemoryMode::ImageToImage
        },
        has_reference: reference_count > 0,
        use_pid: false,
        has_phases: false,
        geometry: gen_core::MemoryGeometry {
            width,
            height,
            batch: 1,
            frames: 1,
            reference_count,
        },
        reference_resources: None,
        overlay: None,
        budget,
        predicted_peak_bytes,
        cache_state,
        evidence_revision: "imported-krea-hires-floor".into(),
        low_res_start: None,
    }
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn candle_hires_admitted_budget(
    gpu_id: &str,
    base_is_retained: bool,
) -> WorkerResult<gen_core::MemoryBudget> {
    let raw = crate::admission::budget::probe_candle_vram_fresh_blocking(gpu_id).map_err(|_| {
        crate::admission::memory_probe_refusal(
            crate::admission::BudgetDomain::DeviceVram,
            "hires_fix",
            format!("Imported Krea Hires.fix could not qualify live VRAM on GPU {gpu_id}."),
        )
    })?;
    let bytes = |gib: f64| (gib * crate::fit_gate::BYTES_PER_GIB) as u64;
    Ok(gen_core::MemoryBudget {
        total_bytes: bytes(raw.total_gb),
        committed_bytes: bytes((raw.total_gb - raw.free_gb).max(0.0)),
        reclaimable_bytes: 0,
        reserved_headroom_bytes: if !base_is_retained {
            bytes(crate::vram_gate::HEADROOM_GB)
        } else {
            0
        },
    })
}

pub(super) enum KreaImportedItem {
    Ordinary(String),
    Hires(Box<PreparedKreaHires>),
    Multiphase(Box<PreparedKreaMultiphase>),
}

#[allow(clippy::too_many_arguments)]
fn krea_imported_generate_one(
    generator: &dyn Generator,
    prompt: &str,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    sampling: &GenerationRequest,
    conditioning: &[Conditioning],
    text_style_gain: Option<f32>,
    memory_evaluation: Option<&crate::mlx_fit_gate::MlxRequestEvaluation>,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<super::render::GuidedPixels> {
    let mut request = krea_imported_pass_request(
        prompt,
        width,
        height,
        seed,
        steps,
        sampling,
        conditioning.to_vec(),
        text_style_gain,
    );
    request.memory = memory_evaluation.map(|evaluation| evaluation.memory);
    request.preview = preview;
    request.cancel = cancel.clone();
    render_krea_imported_pass(
        generator,
        request,
        None,
        memory_evaluation.map(|evaluation| &evaluation.context),
        on_progress,
    )
}

/// Exact request-state driver installed into the normal imported-Krea MLX cache callback.
///
/// Keeping the evaluator injectable makes the cache/admission handoff testable without loading a
/// multi-gigabyte checkpoint, while production passes [`crate::mlx_fit_gate::evaluate_request`]
/// directly. One evaluation is performed for every sequential image item. Hires remains one
/// admitted request with two planned provider passes, each with its own geometry and scope.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(super) fn drive_krea_imported_mlx_items<E>(
    generator: &dyn Generator,
    memory_plan: &crate::mlx_fit_gate::MlxRequestPlan,
    memory_inputs: &crate::mlx_fit_gate::MlxRequestInputs,
    initial_cache_state: gen_core::MemoryCacheState,
    loaded_policy: crate::generator_cache::ExecutionPolicy,
    warm_policy: crate::execution_planner::WarmPolicyProposal,
    external_committed_bytes: u64,
    work: Vec<(i64, KreaImportedItem)>,
    width: u32,
    height: u32,
    steps: u32,
    sampling: GenerationRequest,
    conditioning: Vec<Conditioning>,
    text_style_gain: Option<f32>,
    tx: tokio::sync::mpsc::Sender<GenEvent>,
    cancel: CancelFlag,
    source_context: Option<&super::stream::ImportedCheckpointPublisher>,
    mut evaluate_request: E,
) -> WorkerResult<()>
where
    E: FnMut(
        &dyn Generator,
        &crate::mlx_fit_gate::MlxRequestPlan,
        &crate::mlx_fit_gate::MlxRequestInputs,
        gen_core::MemoryCacheState,
        gen_core::OffloadPolicy,
        crate::execution_planner::WarmPolicyProposal,
        u64,
    ) -> WorkerResult<crate::mlx_fit_gate::MlxRequestEvaluation>,
{
    let mut cache_state = initial_cache_state;
    // sc-18317: ONE warm hit is ONE decision, but this driver evaluates the request once per item.
    // Hand the real proposal to the first evaluation and an inert one to the rest.
    let mut warm_policy = crate::execution_planner::WarmPolicyOnce::new(warm_policy);
    let facts_tx = tx.clone();
    drive_gen_items(
        tx,
        work,
        move |index, (seed, item), preview, on_progress| {
            if cancel.is_cancelled() {
                return Ok(None);
            }
            let memory_evaluation = evaluate_request(
                generator,
                memory_plan,
                memory_inputs,
                cache_state,
                loaded_policy.offload_policy,
                warm_policy.take(),
                external_committed_bytes,
            )?;
            cache_state = gen_core::MemoryCacheState::Warm;
            let _request_memory_limit = memory_evaluation
                .process_limit_bytes
                .and_then(crate::generator_cache::apply_request_gpu_memory_limit);
            let generated = match item {
                KreaImportedItem::Multiphase(render) => {
                    render.with_loaded_placement(loaded_policy)?.generate(
                        generator,
                        Some(memory_evaluation.memory),
                        Some(&memory_evaluation.context),
                        preview,
                        &cancel,
                        on_progress,
                    )
                }
                KreaImportedItem::Hires(render) => render.generate_mlx(
                    generator,
                    loaded_policy,
                    &memory_evaluation,
                    preview,
                    &cancel,
                    on_progress,
                ),
                KreaImportedItem::Ordinary(prompt) => krea_imported_generate_one(
                    generator,
                    &prompt,
                    width,
                    height,
                    seed,
                    steps,
                    &sampling,
                    &conditioning,
                    text_style_gain,
                    Some(&memory_evaluation),
                    preview,
                    &cancel,
                    on_progress,
                ),
            };
            let (out_width, out_height, pixels, reports) = match generated {
                Ok(image) => image,
                // A poisoned process keeps its fatal class even when cancellation raced it.
                Err(error @ WorkerError::ProcessPoisoned(_)) => return Err(error),
                Err(_) if cancel.is_cancelled() => return Ok(None),
                Err(error) => return Err(error),
            };
            let mut facts = crate::JsonObject::new();
            reports.record(&mut facts);
            if !facts.is_empty() {
                let _ = facts_tx.blocking_send(GenEvent::ImageFacts { index, facts });
            }
            if let Some(checkpoint) = source_context {
                checkpoint.publish(&facts_tx, generator);
            }
            Ok(Some((seed, out_width, out_height, pixels)))
        },
    )
}

/// Assemble the pinned load spec shared by execution and metadata-only route preflight.
pub(super) fn prepare_krea_imported_load_spec(
    request: &ImageRequest,
    settings: &Settings,
    engine_id: &str,
    base_dir: &Path,
    quant: Option<Quant>,
    sources: PreparedKreaImportedSources,
) -> WorkerResult<LoadSpec> {
    let PreparedKreaImportedSources {
        dit_pin,
        prepared_adapters,
    } = sources;
    let mut spec = LoadSpec::new(WeightsSource::File(dit_pin.loader_path().to_path_buf()))
        .with_component(
            gen_core::BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(base_dir.to_path_buf()),
        );
    if let Some(quant) = quant {
        spec = spec.with_quant(quant);
    }
    if !prepared_adapters.specs.is_empty() {
        spec = spec.with_adapters(prepared_adapters.specs);
    }
    spec = attach_selected_decoder_unprepared(spec, engine_id, request, settings)?;
    let decoder_pin = selected_decoder_component_pin(&spec, engine_id, request, settings)?;
    prepare_manifest_text_encoder_with_file_pins(
        spec,
        engine_id,
        request,
        settings,
        std::iter::once(dit_pin)
            .chain(prepared_adapters.pins)
            .chain(decoder_pin),
        "Krea 2 imported source preparation failed",
    )
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn prepare_krea_imported_candle_floor(
    request: &ImageRequest,
    settings: &Settings,
    base_dir: &Path,
    spec: &LoadSpec,
) -> WorkerResult<super::base_admission::CachedCandleBaseFloorAdmission> {
    let companions = imported_base_snapshot_companions(base_dir, spec.text_encoder.is_some());
    let companion_refs = companions.iter().map(PathBuf::as_path).collect::<Vec<_>>();
    prepare_cached_candle_base_floor(
        &request.model,
        "Krea imported",
        settings,
        spec,
        &companion_refs,
    )
}

pub(super) fn krea_imported_hires_refinement(
    request: &ImageRequest,
    steps: u32,
    sampling: &GenerationRequest,
) -> Option<HiresRefinement> {
    HiresRefinement::from_request(request, steps, sampling.guidance, None)
}

/// Real in-place imported single-file Krea 2 generation (epic 14015 S0c, sc-14023 + sc-14071 +
/// sc-14111 + sc-14119): resolve the imported DiT, the resident base tier, any img2img reference, and —
/// on either adapter-capable native backend — the job LoRA stack + Kontext edit conditioning, then load
/// the selected runtime's registered provider once and generate each image on the cache worker thread.
///
/// Three shapes ride one lane: plain **t2i**, reference-guided **img2img** (one `Conditioning::Reference`
/// on the Turbo t2i descriptor, both backends), **LoRA-adapted** t2i/img2img (sc-14111),
/// and the **Kontext edit** surface (sc-14119: the `krea_2_turbo_edit` provider + the fitted source
/// reference(s) as `Reference`/`MultiReference` + the `krea2_identity_edit` adapter). The merge is
/// distilled Turbo (no CFG / negative prompt).
pub(super) async fn generate_krea_imported_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    dispatch: PreparedFileDispatch<'_, PreparedKreaImportedSources>,
    execution: &super::conditioning::ResolvedImageExecution,
    target: ImageOutputTarget<'_>,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let ImageOutputTarget {
        project_path,
        backend,
    } = target;
    let PreparedFileDispatch { plan, sources } = dispatch;
    let request = &plan.request;
    request
        .reject_chained_denoise_passes("Krea imported checkpoint")
        .map_err(WorkerError::InvalidPayload)?;
    let dit = sources.dit_pin.loader_path();
    // Require the resident base tier before any compute — a clear "install the Krea 2 base first" error.
    let base_dir = resolve_krea_imported_base_tier(settings)?;
    let is_edit = request.mode == "edit_image";
    let descriptor = krea_imported_descriptor(request).ok_or_else(|| {
        WorkerError::InvalidPayload(
            "This runtime has no registered imported Krea provider for the requested operation."
                .to_owned(),
        )
    })?;
    let resolved_pag = super::sampling::resolve_bespoke_pag_with_capability(
        request,
        descriptor.capabilities.pag.as_ref(),
    )?;
    let mut sampling = super::sampling::explicit_sampling_request(request);
    sampling.features.pag = resolved_pag;
    sampling.features.nag = request
        .resolved_nag_with_capability(descriptor.capabilities.nag.as_ref(), sampling.guidance)
        .map_err(WorkerError::InvalidPayload)?;
    let low_res_start_supported = descriptor.capabilities.supports_low_res_start
        && sceneworks_core::options::image_sampling_controls::supports_low_res_start(
            &request.model_manifest_entry,
        );
    let low_res_start_steps =
        resolved_option_or_manifest_u32(request, "steps", KREA_IMPORTED_DEFAULT_STEPS, 1..=100);
    sampling.features.low_res_start = request
        .resolved_low_res_start_spec(low_res_start_supported, low_res_start_steps)
        .map_err(WorkerError::InvalidPayload)?;
    let (quant, quant_bits) = imported_model_quant(request, &descriptor, "Imported Krea 2")?;

    // img2img reference-guided latent-init (sc-14071): the SAME generic seam the builtin Krea Turbo
    // img2img lane uses (`resolve_generic_lane_conditioning`'s generic arm), and it is CROSS-PLATFORM —
    // `resolve_img2img_init_generic` is the shared candle/MLX helper, so BOTH native imported lanes
    // get img2img. Resolved on the async side (decode → `Send` `Image`
    // moved into the worker thread). Only for a NON-edit job; an edit resolves its own conditioning below.
    let img2img = if krea_imported_img2img_requested(request) {
        resolve_img2img_init_generic(request, settings, project_path)?
    } else {
        None
    };

    // Adapter File identities were prepared during route selection and survive every async preamble
    // await. Build only the edit conditioning here; the handler must never re-pin its selected stack.
    let edit_conditioning =
        resolve_krea_imported_edit_conditioning(request, settings, project_path)?;
    let adapter_count = sources.prepared_adapters.specs.len();
    let conditioning = edit_conditioning.unwrap_or_else(|| krea_imported_conditioning(img2img));

    let phase_specs = request_has_multiphase(request)
        .then(|| {
            ensure_multiphase_job_shape(execution)?;
            execution
                .phases()
                .map(|phases| phases.to_vec())
                .ok_or_else(|| {
                    WorkerError::InvalidPayload(
                        "Krea multi-phase job is missing 'advanced.phases'.".to_owned(),
                    )
                })
        })
        .transpose()?;
    let phases = phase_specs.as_deref().map(build_generation_phases);
    if phases.is_some() && request.hires_fix.enabled {
        return Err(WorkerError::InvalidPayload(
            "Krea multi-phase denoise cannot be combined with Hires.fix.".to_owned(),
        ));
    }

    let (width, height) = (request.width, request.height);
    let steps = phase_specs.as_ref().map_or_else(
        || resolved_option_or_manifest_u32(request, "steps", KREA_IMPORTED_DEFAULT_STEPS, 1..=100),
        |specs| specs.iter().map(|phase| phase.steps).sum(),
    );
    let hires_fix = krea_imported_hires_refinement(request, steps, &sampling);
    let text_style_gain = resolve_text_style_gain(request);
    let mut raw_settings =
        krea_imported_raw_settings(request, steps, is_edit, adapter_count, Some(dit));
    raw_settings.insert(
        "mlxQuantize".to_owned(),
        quant_bits.map(Value::from).unwrap_or(Value::Null),
    );
    if let Some(specs) = phase_specs.as_ref() {
        raw_settings.insert("multiPhase".to_owned(), Value::Bool(true));
        raw_settings.insert(
            "phases".to_owned(),
            serde_json::to_value(
                specs
                    .iter()
                    .map(|phase| {
                        json!({
                            "steps": phase.steps,
                            "guidance": phase.guidance,
                            "loras": phase.loras.iter().map(|lora| json!({
                                "index": lora.index,
                                "weight": lora.weight,
                            })).collect::<Vec<_>>(),
                        })
                    })
                    .collect::<Vec<_>>(),
            )
            .expect("phase telemetry serializes"),
        );
    }

    // Per-image work items: (seed, prompt) — `request.count` renders, each its own seed.
    let work: Vec<(i64, String)> = (0..request.count as usize)
        .map(|index| (resolve_seed(request, index), request.prompt.clone()))
        .collect();
    let total = work.len();
    let negative_prompt =
        (!request.negative_prompt.trim().is_empty()).then(|| request.negative_prompt.clone());

    let engine_id = descriptor.id;
    // Captured for the post-load facts rebuild (sc-11045): the engine's receipt only exists once
    // the load materializes, on the blocking thread, so the drive closure re-assembles the three
    // facts there and streams the finished receipt object back over the event channel. `dit` is
    // about to move into the LoadSpec.
    let checkpoint = super::stream::ImportedCheckpointPublisher::new(
        &request.model_manifest_entry,
        &sources.dit_pin,
    );
    let spec =
        prepare_krea_imported_load_spec(request, settings, engine_id, &base_dir, quant, sources)?;

    let phase_request = phases.as_ref().map(|phases| {
        let mut req = GenerationRequest {
            negative_prompt,
            width,
            height,
            ..sampling.clone()
        };
        if let Some(gain) = text_style_gain {
            req.extensions.krea_mut().text_style_gain = Some(gain);
        }
        req.features.phases = Some(phases.clone());
        req
    });
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let adapter_phase_bound = match phases.as_deref() {
        Some(phases) => candle_phase_adapter_memory(&spec, phases).await?,
        None => crate::inference_runtime::cuda::converters::krea::PhaseAdapterMemory::default(),
    };
    #[cfg(target_os = "macos")]
    let phase_adapter_workspace = phase_request
        .as_ref()
        .map_or(Ok(0), |request| mlx_phase_adapter_workspace(&spec, request))?;
    let (work, phase_pag_workspace): (Vec<(i64, KreaImportedItem)>, Option<u64>) =
        if let Some(phase_request) = phase_request {
            let work = prepare_multiphase_work(engine_id, &spec, phase_request, work)?;
            let workspace = multiphase_pag_workspace(&work, descriptor.capabilities.pag.as_ref());
            let work = work
                .into_iter()
                .map(|(seed, render)| (seed, KreaImportedItem::Multiphase(Box::new(render))))
                .collect();
            (work, Some(workspace))
        } else if let Some(hires) = hires_fix {
            if engine_id != "krea_2_turbo" || !conditioning.is_empty() {
                return Err(WorkerError::InvalidPayload(
                    "Imported Krea Hires.fix requires a prompt-only Turbo base pass.".to_owned(),
                ));
            }
            let shared_spec = std::sync::Arc::new(spec.clone());
            let work = work
                .into_iter()
                .map(|(seed, prompt)| {
                    let first = krea_imported_pass_request(
                        &prompt,
                        width,
                        height,
                        seed,
                        steps,
                        &sampling,
                        Vec::new(),
                        text_style_gain,
                    );
                    let render = PreparedKreaHires::prepare(
                        crate::inference_runtime::media(),
                        shared_spec.clone(),
                        first,
                        hires,
                    )?;
                    Ok((seed, KreaImportedItem::Hires(Box::new(render))))
                })
                .collect::<WorkerResult<_>>()?;
            (work, None)
        } else {
            let work = work
                .into_iter()
                .map(|(seed, prompt)| (seed, KreaImportedItem::Ordinary(prompt)))
                .collect();
            (work, None)
        };
    let request_workspace = crate::execution_planner::request_hires_nag_workspace_bytes(
        request,
        width,
        height,
        hires_fix.map(|h| (h.width(), h.height())),
        1,
    )
    .saturating_add(
        crate::execution_planner::low_res_start_workspace_bytes_with_source(
            engine_id,
            None,
            width,
            height,
            1,
            steps,
            sampling.features.low_res_start.as_ref(),
        )?,
    );
    let phase_pag_workspace =
        phase_pag_workspace.map(|bytes| bytes.saturating_add(request_workspace));
    let first_hires = work.iter().find_map(|(_, item)| match item {
        KreaImportedItem::Hires(render) => Some(render),
        _ => None,
    });
    let hires_memory = first_hires
        .map(|render| {
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            let config =
                crate::inference_runtime::cuda::converters::krea::Krea2Config::from_snapshot(
                    &base_dir,
                )
                .map_err(|error| {
                    crate::generation_error("read Krea Hires.fix architecture", error)
                })?;
            render.memory(
                descriptor.capabilities.pag.as_ref(),
                #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
                &config,
            )
        })
        .transpose()?;
    let hires_memory = hires_memory.map(|mut memory| {
        memory.pag_workspace_bytes = memory.pag_workspace_bytes.saturating_add(request_workspace);
        memory
    });
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let hires_workspace_bytes = if let Some(hires) = &hires_memory {
        if let Some(available) = crate::admission::budget::probe_host_available_bytes()
            .await
            .filter(|&available| available < hires.host_bytes)
        {
            return Err(WorkerError::InvalidPayload(format!(
                "Krea Hires.fix needs {} host bytes to resize its reference, but only {available} are available",
                hires.host_bytes
            )));
        }
        hires.workspace_bytes
    } else {
        0
    };
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let hires_weights = if hires_memory.is_some() {
        let runtime = crate::inference_runtime::media();
        let contract = runtime
            .memory_strategy_contract(engine_id, &spec)
            .map_err(|error| super::render::preload_plan_error(engine_id, error))?
            .ok_or_else(|| {
                WorkerError::Engine("Candle Krea Hires.fix has no pre-load memory contract".into())
            })?;
        let encoder =
            crate::inference_runtime::cuda::converters::krea::hires_encoder_weights(&spec)
                .map_err(|error| super::render::preload_plan_error(engine_id, error))?;
        let quant =
            crate::inference_runtime::cuda::converters::krea::actual_quant_tier(&spec, engine_id)
                .map_err(|error| super::render::preload_plan_error(engine_id, error))?;
        let adapter_bytes = candle_hires_adapter_device_bytes(&spec)
            .map_err(|error| super::render::preload_plan_error(engine_id, error))?;
        let cold_bytes = candle_hires_missing_weight_bytes(
            &contract.asset_facts,
            encoder.device_bytes,
            adapter_bytes,
            false,
            false,
        )?;
        Some((cold_bytes, encoder.device_bytes, adapter_bytes, quant))
    } else {
        None
    };
    let exact_replay_pin = request.exact_replay_memory_pin();
    let overlay_bytes =
        crate::admission::image::request_overlay_bytes_for_minimum(&request.loras, Some(&spec));
    let imported_backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        imported_backend,
        "bf16",
        width,
        height,
        request.execution_batch(),
        u32::from(!conditioning.is_empty()),
        overlay_bytes,
        &request.mode,
        exact_replay_pin.is_some(),
    );
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let cold_admission = {
        let floor = prepare_krea_imported_candle_floor(request, settings, &base_dir, &spec)?;
        let floor = if phase_pag_workspace.is_some() {
            floor.with_phase_adapter_peak(&spec, adapter_phase_bound.device_bytes)?
        } else {
            floor
        };
        let floor = floor.with_pag_workspace(
            phase_pag_workspace
                .or_else(|| hires_memory.as_ref().map(|hires| hires.pag_workspace_bytes))
                .unwrap_or(request_workspace),
        );
        let floor = if let Some((cold_bytes, ..)) = hires_weights {
            floor.with_hires_workspace(cold_bytes, hires_workspace_bytes)
        } else {
            floor
        };
        floor
            .with_minimum(cell_minimum.clone())
            .with_exact_replay(exact_replay_pin.clone())
            .with_warning_reporter(api, settings, &job.id)
    };
    #[cfg(target_os = "macos")]
    let memory_plan = crate::mlx_fit_gate::MlxRequestPlan::try_for_spec_and_manifest(
        engine_id,
        &request.model,
        &spec,
        Some(&request.model_manifest_entry),
        None,
    )?
    .with_request_workspace(
        phase_adapter_workspace.saturating_add(
            hires_memory
                .as_ref()
                .map_or(0, |hires| hires.workspace_bytes),
        ),
    );
    #[cfg(target_os = "macos")]
    let memory_inputs = krea_imported_memory_inputs(
        request,
        &conditioning,
        hires_memory.as_ref(),
        adapter_count,
        phase_pag_workspace,
    );
    #[cfg(target_os = "macos")]
    let run_warning_runtime = tokio::runtime::Handle::current();
    #[cfg(target_os = "macos")]
    let run_warning_api = api.clone();
    #[cfg(target_os = "macos")]
    let run_warning_settings = settings.clone();
    #[cfg(target_os = "macos")]
    let run_warning_job_id = job.id.clone();
    #[cfg(target_os = "macos")]
    let (cancel, rx, blocking) = start_cached_gen_stream_with_request_state(
        job.id.clone(),
        engine_id,
        adapter_count,
        crate::generator_cache::GeneratorRequestLoad::from(spec).with_minimum(cell_minimum.clone()),
        "Krea 2 imported checkpoint load failed".to_owned(),
        move |model,
              initial_cache_state,
              loaded_policy,
              warm_policy,
              external_committed_bytes,
              tx,
              cancel| {
            drive_krea_imported_mlx_items(
                model,
                &memory_plan,
                &memory_inputs,
                initial_cache_state,
                loaded_policy,
                warm_policy,
                external_committed_bytes,
                work,
                width,
                height,
                steps,
                sampling.clone(),
                conditioning,
                text_style_gain,
                tx,
                cancel,
                Some(&checkpoint),
                |generator, plan, inputs, cache_state, load_policy, warm, external| {
                    let evaluation = crate::mlx_fit_gate::evaluate_request_with_minimum(
                        generator,
                        plan,
                        inputs,
                        cache_state,
                        load_policy,
                        warm,
                        external,
                        cell_minimum.as_ref(),
                        exact_replay_pin.as_ref(),
                    )?;
                    if let Some(warning) =
                        crate::admission::image::below_minimum_warning_for_mlx_evaluation(
                            &evaluation,
                            cell_minimum.as_ref(),
                            exact_replay_pin.as_ref(),
                        )
                    {
                        crate::progress::spawn_report_memory_warning(
                            &run_warning_runtime,
                            run_warning_api.clone(),
                            run_warning_settings.clone(),
                            run_warning_job_id.clone(),
                            warning,
                        );
                    }
                    Ok(evaluation)
                },
            )
        },
    );

    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let incoming_reclaimable_weight_bytes = cold_admission.reclaimable_weight_bytes();
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let workspace_runtime = tokio::runtime::Handle::current();
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let gpu_id = settings.gpu_id.clone();
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let warm_warning_api = api.clone();
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let warm_warning_settings = settings.clone();
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let warm_warning_job_id = job.id.clone();
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let (cancel, rx, blocking) = start_cached_gen_stream_after_cold_admission_with_placement(
        job.id.clone(),
        engine_id,
        adapter_count,
        spec,
        "Krea 2 imported checkpoint load failed".to_owned(),
        ColdLoadAdmission::new(
            incoming_reclaimable_weight_bytes,
            move |resident_reclaimable_weight_bytes| {
                cold_admission.admit(resident_reclaimable_weight_bytes)
            },
        ),
        move |model, cache_state, loaded_policy, tx, cancel| {
            if !cancel.is_cancelled()
                && hires_memory.is_none()
                && cache_state == gen_core::MemoryCacheState::Warm
            {
                if let Some(warning) =
                    workspace_runtime.block_on(admit_warm_candle_krea_workspace(
                        "Krea multi-phase",
                        &gpu_id,
                        adapter_phase_bound
                            .request_device_bytes
                            .saturating_add(phase_pag_workspace.unwrap_or(request_workspace)),
                        cell_minimum.as_ref(),
                        exact_replay_pin.as_ref(),
                    ))?
                {
                    crate::progress::spawn_report_memory_warning(
                        &workspace_runtime,
                        warm_warning_api.clone(),
                        warm_warning_settings.clone(),
                        warm_warning_job_id.clone(),
                        warning,
                    );
                }
            }
            let facts_tx = tx.clone();
            drive_gen_items(
                tx,
                work,
                move |index, (seed, item), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    let generated = match item {
                        KreaImportedItem::Multiphase(render) => render
                            .with_loaded_placement(loaded_policy)?
                            .generate(model, None, None, preview, &cancel, on_progress),
                        KreaImportedItem::Hires(render) => (|| {
                            let (memory, (_, encoder_bytes, adapter_bytes, quant)) =
                                hires_memory.as_ref().zip(hires_weights).ok_or_else(|| {
                                    WorkerError::Engine(
                                        "Krea Hires.fix has no admitted workspace".into(),
                                    )
                                })?;
                            let cache_state = if index == 0 {
                                cache_state
                            } else {
                                gen_core::MemoryCacheState::Warm
                            };
                            let contract = model.memory_strategy_contract().ok_or_else(|| {
                                WorkerError::Engine(
                                    "Candle Krea Hires.fix has no loaded memory contract".into(),
                                )
                            })?;
                            let residency = model.retained_component_state().map_err(|error| {
                                crate::generation_error(
                                    "read Candle Krea component residency",
                                    error,
                                )
                            })?;
                            let base_is_retained = residency
                                .as_ref()
                                .is_some_and(|state| state.base_components);
                            let encoder_is_retained = residency
                                .as_ref()
                                .is_some_and(|state| state.reference_encoder);
                            let budget = candle_hires_admitted_budget(&gpu_id, base_is_retained)?;
                            let source_bytes = candle_hires_missing_weight_bytes(
                                &contract.asset_facts,
                                encoder_bytes,
                                adapter_bytes,
                                base_is_retained,
                                encoder_is_retained,
                            )?;
                            let needed_bytes = source_bytes
                                .saturating_add(memory.workspace_bytes)
                                .saturating_add(memory.pag_workspace_bytes);
                            if !budget.fits(needed_bytes) {
                                return Err(WorkerError::InvalidPayload(format!(
                                    "Krea Hires.fix needs {needed_bytes} additional device bytes on GPU {gpu_id}, but only {} are available",
                                    budget.effective_bytes()
                                )));
                            }
                            let (base, refine) = render.passes();
                            let context = |pass| {
                                candle_hires_context(
                                    contract,
                                    quant,
                                    pass,
                                    cache_state,
                                    budget,
                                    needed_bytes,
                                )
                            };
                            let base_context = context(base);
                            let refine_context = context(refine);
                            render.generate(
                                model,
                                loaded_policy,
                                None,
                                [&base_context, &refine_context],
                                preview,
                                &cancel,
                                on_progress,
                            )
                        })(),
                        KreaImportedItem::Ordinary(prompt) => krea_imported_generate_one(
                            model,
                            &prompt,
                            width,
                            height,
                            seed,
                            steps,
                            &sampling,
                            &conditioning,
                            text_style_gain,
                            None,
                            preview,
                            &cancel,
                            on_progress,
                        ),
                    };
                    let (out_width, out_height, pixels, reports) = match generated {
                        Ok(image) => image,
                        // A poisoned process keeps its fatal class even when cancellation raced it.
                        Err(error @ WorkerError::ProcessPoisoned(_)) => return Err(error),
                        Err(_) if cancel.is_cancelled() => return Ok(None),
                        Err(error) => return Err(error),
                    };
                    let mut pag_facts = crate::JsonObject::new();
                    reports.record(&mut pag_facts);
                    if !pag_facts.is_empty() {
                        let _ = facts_tx.blocking_send(GenEvent::ImageFacts {
                            index,
                            facts: pag_facts,
                        });
                    }
                    // The engine's receipt exists only after the load materialized, so the three facts
                    // are re-assembled HERE — on the blocking thread with the handle in hand — and
                    // streamed to the consumer, which stamps them onto every subsequent asset in place
                    // of the pre-load `no-runtime-receipt` version (sc-11045). Sent after every image
                    // on purpose: publication is last-write-wins engine-side, so the latest event
                    // always describes the most recent materialization.
                    checkpoint.publish(&facts_tx, model);
                    Ok(Some((seed, out_width, out_height, pixels)))
                },
            )
        },
    );

    consume_gen_events(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        KREA_IMPORTED_ENGINE,
        &raw_settings,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}
