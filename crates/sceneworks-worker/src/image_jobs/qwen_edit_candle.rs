use super::adapters::resolve_adapters;
use super::artifact_resolution::requested_receipt_variant;
use super::conditioning::build_reference_conditioning;
use super::conditioning::candle_conditioned_edit_work;
use super::conditioning::load_reference_image;
#[cfg(test)]
use super::conditioning::parse_poses;
use super::conditioning::PoseInput;
use super::conditioning::ResolvedImageExecution;
use super::events::consume_gen_events;
use super::load_policy::apply_candle_qwen_load_shape;
use super::load_spec::attach_manifest_text_encoder;
use super::load_spec::candle_certified_hf_artifact_path;
use super::load_spec::candle_certified_load_spec;
use super::load_spec::candle_pinned_hf_artifact_path;
use super::load_spec::load_spec;
use super::memory::apply_request_scoped_candle_residency;
use super::memory::installed_tier_keys;
use super::memory::vram_reject_tail_for_tier;
use super::memory::ResolutionLever;
use super::nvfp4_host_eligible;
use super::nvfp4_selected;
#[cfg(test)]
use super::quantization::gate_tier_key;
use super::quantization::gate_tier_key_resolved;
use super::quantization::tier_key_from_resolved_dir;
use super::render::compile_render_plan;
use super::render::execute_planned_or_direct_single_image_with_nag;
use super::render::send_execution_pag_and_nag_report;
use super::resolve_seed;
use super::sampling::resolved_option_or_manifest_u32_with;
#[cfg(test)]
use super::standard_tier_subdir_gated;
use super::stream::drive_gen_items;
use super::stream::start_cached_gen_stream_prepared;
use super::AdapterKind;
use super::AdapterSpec;
use super::GenerationRequest;
use super::Image;
use super::ImagePlan;
use super::ImageRequest;
use crate::huggingface_snapshot_dir;
use crate::read_safetensors_header;
use crate::resolve_app_managed_model_dir;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;

/// User-adapter residency for the pinned Qwen Edit provider. Packed tiers always use deferred
/// residuals. Dense tiers do so for plain LoRA and PEFT-stamped LoKr, but fold LoHa and untagged
/// LyCORIS LoKr; mirror the provider's header-only router so fit and load cannot disagree.
fn qwen_user_adapter_resident_bytes(adapters: &[AdapterSpec], tier: &str) -> WorkerResult<u64> {
    let mode = if tier != "bf16" {
        gen_core::AdapterResidencyMode::Additive
    } else {
        let mut additive = true;
        for adapter in adapters {
            let header = read_safetensors_header(&adapter.path).map_err(|error| {
                WorkerError::InvalidPayload(format!(
                    "Qwen Edit adapter header {}: {error}",
                    adapter.path.display()
                ))
            })?;
            let object = header.as_object().ok_or_else(|| {
                WorkerError::InvalidPayload(format!(
                    "Qwen Edit adapter header is not an object: {}",
                    adapter.path.display()
                ))
            })?;
            let network_type = object
                .get("__metadata__")
                .and_then(|meta| meta.get("networkType"))
                .and_then(Value::as_str);
            let keys = || {
                object
                    .keys()
                    .map(String::as_str)
                    .filter(|key| *key != "__metadata__")
            };
            let contains_loha = gen_core::weightsmeta::keys_contain_loha(keys());
            let contains_lokr = gen_core::weightsmeta::keys_contain_lokr(keys());
            let declares_lokr = gen_core::weightsmeta::is_lokr_network_type(network_type);
            if contains_loha || (contains_lokr && !declares_lokr) {
                additive = false;
                break;
            }
        }
        if additive {
            gen_core::AdapterResidencyMode::Additive
        } else {
            gen_core::AdapterResidencyMode::Folded
        }
    };
    gen_core::adapter_stack_resident_bytes(adapters, mode).ok_or_else(|| {
        WorkerError::InvalidPayload(
            "Qwen Edit cannot determine the resident size of the requested adapter stack."
                .to_owned(),
        )
    })
}

/// Preserve the provider's load order: the built-in Lightning receipt is first, followed by the
/// caller's ordered LoRA/LoKr stack. The singleton built-in form is the only optimized Lightning
/// recipe; adding user adapters deliberately remains a valid resident/direct composition.
fn qwen_edit_adapter_stack(
    lightning_lora: Option<PathBuf>,
    user_adapters: Vec<AdapterSpec>,
) -> Vec<AdapterSpec> {
    let mut adapters = lightning_lora
        .into_iter()
        .map(|path| AdapterSpec::new(path, 1.0, AdapterKind::Lora))
        .collect::<Vec<_>>();
    adapters.extend(user_adapters);
    adapters
}

// Candle (Windows/CUDA) Qwen-Image-Edit route (sc-5487, epic 5480) — reference-conditioned image
// editing on the Qwen-Image-Edit family off-Mac via `runtime_cuda::providers::qwen_image::QwenEdit`. The reference
// + edit prompt go through the Qwen2.5-VL vision-language encoder, the reference is VAE-encoded into
// the transformer's dual-latent sequence, and the MMDiT denoises a reference-respecting edit. Before
// this an off-Mac `edit_image` job on a Qwen-Image-Edit model fell back to the Python torch worker.
//
// **Candle-only.** macOS keeps the MLX `qwen_image_edit` registry path (qwen.rs). The candle `QwenEdit`
// is a bespoke provider, so this whole file is gated to the Windows/CUDA candle build (the module
// declaration in image_jobs.rs carries the cfg). It is a child module of the `image_jobs` module, so it shares that
// module's imports (ImageRequest/Settings/WorkerResult/`load_reference_image`/`huggingface_snapshot_dir`/
// `resolve_app_managed_model_dir`/`resolve_seed`/`start_gen_stream`/`drive_gen_items`/
// `consume_gen_events`/`non_empty`/`gen_core`/… all in scope).
//
// Qwen-Image-Edit is a dual-latent reference concat (NOT strength-img2img + mask): the images are
// references and the prompt is the instruction. This lane handles instruction/character edits and
// Character Studio pose sets as `[identity, skeleton]`. Inpaint/outpaint remain the SDXL edit lane's
// masked shape. The provider condition-resizes references internally (~384²), so — unlike the FLUX.2
// lane — they are not pre-fit to the render size.

/// Qwen-Image-Edit denoise steps default (the production, non-distilled variants).
const QWEN_EDIT_CANDLE_DEFAULT_STEPS: u32 = 30;
/// Qwen-Image-Edit-2511-Lightning few-step distill: 4-step default, matching the 4-step distill LoRA (sc-6220).
const QWEN_EDIT_CANDLE_LIGHTNING_STEPS: u32 = 4;
/// True-CFG guidance default.
const QWEN_EDIT_CANDLE_DEFAULT_GUIDANCE: f32 = 4.0;
/// The adapter/engine id recorded on candle Qwen-Image-Edit assets + telemetry.
pub(super) const QWEN_EDIT_CANDLE_ENGINE: &str = "candle_qwen_edit";
/// Inference descriptor/provider id. Keep distinct from the SceneWorks telemetry adapter label.
const QWEN_EDIT_PROVIDER_ID: &str = "qwen_image_edit";
/// The SceneWorks pre-packed Qwen-Image-Edit-2511 quant-matrix turnkey (sc-8669, epic 8506): self-
/// contained `q4/` (manifest default) + `q8/` + `bf16/` subdirs, only the transformer packed (the
/// Qwen2.5-VL TE + VAE stay dense bf16 in every tier). Shared by all four edit ids + the Lightning
/// distill — one checkpoint, and the ONLY repo the manifest `downloads` for those ids ever fetch.
///
/// The last-resort fallback for an id that is somehow not in [`MODEL_TABLE`]; the live ids all carry
/// this exact repo as their row `default_repo`, which [`qwen_edit_candle_repo`] reads first.
const QWEN_EDIT_CANDLE_TURNKEY_REPO: &str = "SceneWorks/qwen-image-edit-2511-mlx";
const QWEN_EDIT_CANDLE_TURNKEY_REVISION: &str = "0dfbf3a018bcee42d77de14494c35f97a7531def";
const QWEN_EDIT_CANDLE_CONTEXT_FINGERPRINT: &str =
    "qwen-image-cuda-staged-tiled-decode-bounded-attention-device-format-blocks-v2";
/// The lightx2v Qwen-Image-Edit-2511-Lightning distill LoRA (4-step bf16), fetched lazily into the HF
/// cache on first use — mirrors the MLX `qwen_edit_lightning` (sc-3398) repo/file.
const QWEN_EDIT_CANDLE_LIGHTNING_LORA_REPO: &str = "lightx2v/Qwen-Image-Edit-2511-Lightning";
const QWEN_EDIT_CANDLE_LIGHTNING_LORA_FILE: &str =
    "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors";
/// Pinned revision for the default candle Lightning distill-LoRA repo (sc-9879, F-077 follow-up).
/// Fetching the mutable `main` branch means an upstream re-push could silently swap the distill LoRA we
/// stack at load; pin the exact commit for defense-in-depth (mirrors sc-8879/sc-9682).
/// `HuggingFaceSnapshot::resolve` still verifies each file's `lfs.oid` sha256. Applied ONLY to the
/// default repo — a non-default repo keeps `main`. Matches the MLX `QWEN_LIGHTNING_LORA_REVISION`.
pub(super) const QWEN_EDIT_CANDLE_LIGHTNING_LORA_REVISION: &str =
    "d74eba145674fd7e31b949324e148e21e7118abd";

/// Qwen-Image-Edit model ids the candle edit route accepts. The base variants map to the single edit
/// engine (the architecture is identical; `-2511` only flips `zero_cond_t`, which `QwenEdit` auto-detects
/// from `transformer/config.json`). The `-2511_lightning` distill is the same `-2511` base with the
/// lightx2v 4-step LoRA folded into the MMDiT at load + the CFG-off static-shift lightning schedule (sc-6220).
fn is_qwen_edit_candle_model(model: &str) -> bool {
    sceneworks_core::registry::builtin_model_spec(model).is_some_and(|spec| {
        spec.product.family == "qwen-image"
            && spec.routes.get("candle").is_some_and(|route| {
                matches!(
                    route.id.as_str(),
                    "qwen_image_edit"
                        | "qwen_image_edit_2509"
                        | "qwen_image_edit_2511"
                        | "qwen_image_edit_2511_lightning"
                )
            })
    }) || matches!(model, "qwen_image_edit" | "qwen_image_edit_2509")
}

/// The Qwen-Image-Edit-2511-Lightning few-step distill variant (sc-6220): `QwenEdit` folds the lightx2v
/// LoRA into the MMDiT at load and runs the CFG-off lightning schedule (4 steps).
fn is_qwen_edit_lightning(model: &str) -> bool {
    model == "qwen_image_edit_2511_lightning"
}

fn qwen_manifest_has_exact_base_download(
    manifest: &JsonObject,
    model_id: &str,
    tier: &str,
) -> bool {
    let Some(downloads) = manifest.get("downloads").and_then(Value::as_array) else {
        return false;
    };
    // SW-7285: off-Mac the packed q4/q8 tiers install from the catalog's Candle-native twin, so the
    // exact base is the twin row this OS installs (its repo and its own pin), never the MLX re-host.
    let (repo, revision) = crate::platform_tier_roots::tier_source(
        manifest,
        model_id,
        tier,
        QWEN_EDIT_CANDLE_TURNKEY_REPO,
    )
    .map_or_else(
        || {
            (
                QWEN_EDIT_CANDLE_TURNKEY_REPO.to_owned(),
                QWEN_EDIT_CANDLE_TURNKEY_REVISION.to_owned(),
            )
        },
        |source| (source.repo, source.revision),
    );
    let mut matches = downloads.iter().filter(|download| {
        download.get("provider").and_then(Value::as_str) == Some("huggingface")
            && download.get("repo").and_then(Value::as_str) == Some(repo.as_str())
            && download.get("revision").and_then(Value::as_str) == Some(revision.as_str())
            && download.get("variant").and_then(Value::as_str) == Some(tier)
            && !download
                .get("coRequisite")
                .and_then(Value::as_bool)
                .unwrap_or(false)
    });
    matches.next().is_some() && matches.next().is_none()
}

fn qwen_provider_context_protocol_available(spec: &gen_core::LoadSpec) -> bool {
    crate::inference_runtime::media()
        .memory_strategy_contract(QWEN_EDIT_PROVIDER_ID, spec)
        .ok()
        .flatten()
        .and_then(|contract| contract.calibration)
        .is_some_and(|calibration| calibration.fingerprint == QWEN_EDIT_CANDLE_CONTEXT_FINGERPRINT)
}

/// Certify every immutable artifact ingredient behind an optimized Qwen-Edit selection. The legacy
/// public ids deliberately remain resident-only: they have no manifest entry/revision of their own,
/// and aliasing a runtime repo string is not enough to prove an evidence identity. Lightning
/// additionally binds the exact built-in distill path; user adapters are accounted separately as
/// runtime overlay bytes. Provider-protocol compatibility is reported and gated separately so
/// telemetry never calls an exact artifact uncertified merely because the feature branch retains the
/// epic's pre-final-pin inference revision.
fn qwen_edit_artifact_recipe_is_certified(
    settings: &Settings,
    model_id: &str,
    spec: &gen_core::LoadSpec,
    manifest: &JsonObject,
    tier: &str,
    lightning_lora: Option<&Path>,
) -> bool {
    let expected_quant = match tier {
        "bf16" => None,
        "q4" => Some(gen_core::Quant::Q4),
        "q8" => Some(gen_core::Quant::Q8),
        _ => return false,
    };
    if !matches!(
        model_id,
        "qwen_image_edit_2511" | "qwen_image_edit_2511_lightning"
    ) || manifest.get("id").and_then(Value::as_str) != Some(model_id)
        || spec.resolved_route.as_deref() != Some(model_id)
        || spec.quantize != expected_quant
        || !qwen_manifest_has_exact_base_download(manifest, model_id, tier)
        || !candle_certified_load_spec(QWEN_EDIT_PROVIDER_ID, settings, spec, manifest, tier)
        || !spec.adapters.iter().all(|adapter| {
            matches!(spec.prepared_file_pin_for(&adapter.path), Ok(Some(_)))
                && adapter.scale.is_finite()
                && adapter.pass_scales.is_none()
                && adapter.moe_expert.is_none()
        })
    {
        return false;
    }

    match (is_qwen_edit_lightning(model_id), lightning_lora) {
        (false, None) => !spec.adapters.iter().any(|adapter| {
            candle_certified_hf_artifact_path(
                settings,
                QWEN_EDIT_CANDLE_LIGHTNING_LORA_REPO,
                QWEN_EDIT_CANDLE_LIGHTNING_LORA_REVISION,
                Path::new(QWEN_EDIT_CANDLE_LIGHTNING_LORA_FILE),
                &adapter.path,
            )
        }),
        (true, Some(path)) => {
            let [adapter] = spec.adapters.as_slice() else {
                return false;
            };
            (adapter.path == path
                && adapter.scale.to_bits() == 1.0f32.to_bits()
                && matches!(adapter.kind, AdapterKind::Lora))
                && candle_certified_hf_artifact_path(
                    settings,
                    QWEN_EDIT_CANDLE_LIGHTNING_LORA_REPO,
                    QWEN_EDIT_CANDLE_LIGHTNING_LORA_REVISION,
                    Path::new(QWEN_EDIT_CANDLE_LIGHTNING_LORA_FILE),
                    path,
                )
        }
        _ => false,
    }
}

fn qwen_shared_load_plan(selected: Option<gen_core::MemoryStrategy>) -> crate::vram_gate::LoadPlan {
    match selected {
        Some(gen_core::MemoryStrategy::Resident) => crate::vram_gate::LoadPlan::Resident,
        Some(_) => crate::vram_gate::LoadPlan::Sequential,
        None => crate::vram_gate::LoadPlan::Reject,
    }
}

fn qwen_edit_candle_unsupported_request_axis(request: &ImageRequest) -> Option<&'static str> {
    if request.advanced_bool("usePid").unwrap_or(false) {
        return Some("PiD decode");
    }
    let phases_requested = request
        .resolved_advanced
        .as_ref()
        .expect("image options must be resolved")
        .phases
        .as_ref()
        .is_some_and(|phases| !phases.value.is_empty());
    phases_requested.then_some("multi-phase denoise")
}

/// True when this is a candle-eligible Qwen edit/reference job with at least one ordered reference.
pub(super) fn qwen_edit_candle_mode(request: &ImageRequest) -> bool {
    if !matches!(request.mode.as_str(), "edit_image" | "character_image") {
        return false;
    }
    let references = qwen_edit_candle_reference_ids(request);
    let Some(pose_count) = qwen_edit_candle_pose_count(request) else {
        return false;
    };
    !references.is_empty()
        && (pose_count == 0 || (request.mode == "character_image" && references.len() == 1))
}

pub(super) fn qwen_edit_candle_mode_resolved(execution: &ResolvedImageExecution) -> bool {
    let request: &ImageRequest = execution;
    if !matches!(request.mode.as_str(), "edit_image" | "character_image") {
        return false;
    }
    let references = qwen_edit_candle_reference_ids(request);
    let Some(pose_count) = qwen_edit_candle_pose_count_resolved(execution) else {
        return false;
    };
    !references.is_empty()
        && (pose_count == 0 || (request.mode == "character_image" && references.len() == 1))
}

pub(super) fn qwen_edit_candle_pose_count_resolved(
    execution: &ResolvedImageExecution,
) -> Option<usize> {
    (execution.pose_source_count() <= sceneworks_core::image_request::MAX_JOB_POSES
        && execution.invalid_pose_entries().is_empty())
    .then_some(execution.pose_source_count())
}

/// Strict mirror of the scheduler's optional Qwen Edit pose carrier. Missing/null/empty selects the
/// ordinary edit path; a supplied set is object-only and bounded by the shared request contract.
pub(super) fn qwen_edit_candle_pose_count(request: &ImageRequest) -> Option<usize> {
    match request
        .resolved_advanced
        .as_ref()
        .expect("image options must be resolved")
        .poses
        .as_ref()
        .map(|bound| &bound.value)
    {
        None => Some(0),
        Some(poses)
            if poses.len() <= sceneworks_core::image_request::MAX_JOB_POSES
                && poses.iter().all(Value::is_object) =>
        {
            Some(poses.len())
        }
        Some(_) => None,
    }
}

/// Work contract for Qwen Edit. Pose sets render once per pose at one shared seed, matching the
/// established MLX Character Studio recipe; ordinary edits retain angle-set/count behavior.
#[cfg(test)]
fn qwen_edit_candle_work(request: &ImageRequest) -> Vec<(i64, String)> {
    match qwen_edit_candle_pose_count(request) {
        Some(count) if count > 0 => {
            let seed = resolve_seed(request, 0);
            (0..count).map(|_| (seed, request.prompt.clone())).collect()
        }
        _ => candle_conditioned_edit_work(request),
    }
}

fn qwen_edit_candle_work_resolved(execution: &ResolvedImageExecution) -> Vec<(i64, String)> {
    let request: &ImageRequest = execution;
    match qwen_edit_candle_pose_count_resolved(execution) {
        Some(count) if count > 0 => {
            let seed = resolve_seed(request, 0);
            (0..count).map(|_| (seed, request.prompt.clone())).collect()
        }
        _ => candle_conditioned_edit_work(request),
    }
}

/// Build the exact ordered pose conditioning set consumed by Qwen Edit: identity first (the VL
/// prompt reference), skeleton second (the dual-latent geometry reference).
fn qwen_edit_candle_pose_references(
    identity: &Image,
    pose: &PoseInput,
    width: u32,
    height: u32,
) -> Vec<Image> {
    let skeleton = crate::openpose_skeleton::draw_wholebody(
        width,
        height,
        &pose.keypoints,
        pose.hands.as_deref(),
        pose.face.as_deref(),
        crate::openpose_skeleton::body_stickwidth(width, height),
    );
    vec![
        identity.clone(),
        Image {
            width,
            height,
            pixels: skeleton.into_raw(),
        },
    ]
}

const QWEN_EDIT_CANDLE_MAX_REFERENCES: usize = 5;

fn qwen_edit_candle_reference_ids(request: &ImageRequest) -> Vec<String> {
    let singular = request
        .reference_asset_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    let source = request
        .source_asset_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    let plural_supplied = !request.reference_asset_ids.is_empty();
    let active = usize::from(plural_supplied)
        + usize::from(singular.is_some())
        + usize::from(source.is_some());
    if active != 1 || request.reference_asset_ids.len() > QWEN_EDIT_CANDLE_MAX_REFERENCES {
        return Vec::new();
    }
    if plural_supplied {
        return request.reference_asset_ids.clone();
    }
    if let Some(id) = singular {
        return vec![id.to_owned()];
    }
    if request.mode == "edit_image" {
        return source.map(|id| vec![id.to_owned()]).unwrap_or_default();
    }
    Vec::new()
}

/// The Qwen-Image-Edit base repo for this request: the manifest `repo` override, else this id's
/// [`MODEL_TABLE`] row `default_repo` — the SceneWorks Edit-2511 quant-matrix turnkey every edit id's
/// manifest `downloads` actually provision.
///
/// **sc-13534:** this used to default to the UPSTREAM `Qwen/Qwen-Image-Edit(-2511)` snapshot, which no
/// download flow ever fetches — the `downloads` for `qwen_image_edit_2511` + `_2511_lightning` list only
/// `SceneWorks/qwen-image-edit-2511-mlx`, and the manifest declares the turnkey under `paths.model`, NOT
/// the top-level `modelPath` [`resolve_qwen_edit_candle_base`] reads (`modelManifestEntry` passes through
/// verbatim — nothing flattens `paths.model` into `modelPath`). So the upstream default was reached on
/// every request and produced three distinct defects:
///
/// 1. **The lane was dead after a normal install** — the upstream repo is absent, so the base never
///    resolved and `qwen_edit_candle_available` was false. It only ever worked on a dev box that happened
///    to have the upstream snapshot cached from measurement work.
/// 2. **Wrong weights** — the non-Lightning ids defaulted to `Qwen/Qwen-Image-Edit`, the Aug-2025
///    ORIGINAL, not 2511. The manifest + `MODEL_TABLE` alias every edit id to the 2511 checkpoint, and
///    `zero_cond_t` is absent from the original's `transformer/config.json`, so a `qwen_image_edit_2511`
///    render would have silently taken the 2509-style single-timestep modulation.
/// 3. **The VRAM gate sized a tier that could not load** — see the fit-gate comment in
///    [`generate_candle_qwen_edit_stream`].
///
/// Reading the row keeps this catalog-driven: `MODEL_TABLE` already points all four edit ids at the
/// turnkey (the same repo the MLX lane loads), so the two lanes cannot drift apart again.
fn qwen_edit_candle_repo(request: &ImageRequest) -> String {
    crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .map(str::to_owned)
        .or_else(|| {
            crate::engines::MODEL_TABLE
                .iter()
                .find(|row| row.sceneworks_id == request.model)
                .map(|row| row.default_repo.to_owned())
        })
        .unwrap_or_else(|| QWEN_EDIT_CANDLE_TURNKEY_REPO.to_owned())
}

/// Resolve the Qwen-Image-Edit base snapshot: an explicit `modelPath` dir (advanced or manifest) wins,
/// else the requested TIER SUBDIR of the [`qwen_edit_candle_repo`] turnkey snapshot. `None` means the
/// base is not present locally, so the job is not candle-runnable.
///
/// **sc-13534:** the tier descent is the fix's other half. `QwenEdit::load` takes no quant/tier argument —
/// it packed-detects per `Linear` from `transformer/config.json` (`transformer_group_size` /
/// `transformer_is_packed`), so the DIRECTORY alone decides the precision that loads. Pointing it at a
/// turnkey ROOT would hand the loader a dir holding only `q4/ q8/ bf16/` and no `transformer/`; pointing
/// it at the upstream dense snapshot (the old behavior) loaded DENSE bf16 while the fit-gate sized q4.
/// It resolves the tier through the SAME two-step chain the txt2img sibling uses in
/// [`resolve_weights_dir`] — the download RECEIPT first, then the tier descent — because those two steps
/// pick DIFFERENT tiers and only the pair reproduces the sibling's behavior. See
/// [`qwen_edit_candle_base_dir`] for why the receipt step is load-bearing.
///
/// `pub(crate)` so the real-weights GPU smoke can drive the exact seam it exercises in production
/// (`qwen_edit_worker_lane_gpu_smoke`), like `resolve_weights_dir` for the txt2img lanes.
pub(crate) fn resolve_qwen_edit_candle_base(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PathBuf>> {
    if let Some(path) = request
        .advanced_text("modelPath")
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .or_else(|| {
            request
                .model_manifest_entry
                .get("modelPath")
                .and_then(crate::payload::trimmed_value_str)
        })
        .map(str::to_owned)
    {
        return resolve_app_managed_model_dir(settings, &path, "Qwen edit modelPath").map(Some);
    }
    let repo = qwen_edit_candle_repo(request);
    let variant = requested_receipt_variant(request);
    // SW-7285: a packed tier the catalog platform-splits onto a Candle twin is installed (and
    // receipted) under the twin repo on this OS; its tier descent probes the twin snapshot too.
    let entry = Value::Object(request.model_manifest_entry.clone());
    let os = crate::platform_tier_roots::worker_os();
    let receipt_repo = variant
        .as_deref()
        .and_then(|variant| {
            sceneworks_core::model_artifacts::platform_tiers::platform_tier_source(
                &entry, variant, os, &repo,
            )
        })
        .map_or_else(|| repo.clone(), |source| source.repo);
    let receipt = crate::model_jobs::huggingface_receipt_weights_dir(
        &settings.data_dir,
        &receipt_repo,
        Some(&request.model),
        variant.as_deref(),
    );
    let twin_receipt = receipt_repo != repo;
    let snapshot = huggingface_snapshot_dir(&settings.data_dir, &repo);
    Ok(qwen_edit_candle_base_dir_in_roots(
        receipt,
        twin_receipt,
        |default| {
            crate::platform_tier_roots::TierRoots::for_entry(
                &settings.data_dir,
                &entry,
                os,
                &repo,
                default,
            )
        },
        snapshot,
        request,
    ))
}

/// Pick the base dir from an already-resolved (`receipt`, `snapshot`) pair — the PURE half of
/// [`resolve_qwen_edit_candle_base`], split out so both steps are unit-testable (the resolver itself
/// needs a `Settings` plus the env-dependent HF cache lookup, which a test cannot drive without coupling
/// to the developer's real cache). Mirrors why [`gate_tier_key`] was extracted out of
/// `generate_candle_stream`. Production has exactly one caller, which passes the real lookups.
///
/// Order matches [`resolve_weights_dir`] exactly, and BOTH steps matter:
///
/// 1. **A tier RECEIPT wins outright.** [`requested_receipt_variant`] falls back to the manifest's
///    `default: true` download — **q4** for this family — so a stock install resolves the q4 receipt dir
///    and returns it as-is. This step is what honors the DECLARED default tier (sc-12155), and skipping it
///    was a real defect in the first cut of sc-13534: `standard_tier_subdir` reads ONLY
///    `advanced.mlxQuantize` and otherwise takes the app-wide **q8** default (sc-10726), so a box with
///    q4+q8 both installed loaded **q8 on edit while txt2img loaded q4** — same manifest, same checkpoint,
///    two different tiers, and ~12 GB more VRAM budgeted than the declared default needs.
/// 2. **Else the tier descent**, which clamps to what is INSTALLED (q8 → bf16 → q4) so a partial install
///    resolves a tier that exists instead of erroring on a missing one.
///
/// `QwenEdit::load` takes no quant/tier argument — it packed-detects per `Linear` from
/// `transformer/config.json` (`transformer_group_size` / `transformer_is_packed`), so the DIRECTORY alone
/// decides the precision. Both steps land on a self-contained tier subdir, which is EXACTLY what the
/// sc-11019 / sc-11666 `candle.vramGbByTier` rows were measured against.
///
/// Everything `None` ⇒ `None`: an absent turnkey stays "not candle-runnable" rather than becoming a bogus
/// path that fails deep inside the loader.
///
/// SW-7285: `roots_for` turns the resolved default root into per-tier roots, so a platform-split q4/q8
/// is probed in its Candle-twin snapshot; a `twin_receipt` (a receipt of the TWIN repo) is never
/// used as the family root.
fn qwen_edit_candle_base_dir_in_roots(
    receipt: Option<PathBuf>,
    twin_receipt: bool,
    roots_for: impl FnOnce(Option<PathBuf>) -> crate::platform_tier_roots::TierRoots,
    snapshot: Option<PathBuf>,
    request: &ImageRequest,
) -> Option<PathBuf> {
    // A tier receipt already IS the exact self-contained tier dir — return it before the descent, so the
    // tier the download recorded is the tier that loads (and no second q4/q8/bf16 descent runs).
    if receipt
        .as_deref()
        .and_then(tier_key_from_resolved_dir)
        .is_some()
    {
        return receipt;
    }
    let default = receipt.filter(|_| !twin_receipt).or(snapshot);
    super::tier_resolver::standard_tier_subdir_in_roots(
        &roots_for(default),
        request,
        super::nvfp4_host_eligible(),
    )
}

/// [`qwen_edit_candle_base_dir_in_roots`] for an untwinned family: every tier under one root.
#[cfg(test)]
fn qwen_edit_candle_base_dir(
    receipt: Option<PathBuf>,
    snapshot: Option<PathBuf>,
    request: &ImageRequest,
) -> Option<PathBuf> {
    qwen_edit_candle_base_dir_in_roots(
        receipt,
        false,
        |default| {
            default
                .map(crate::platform_tier_roots::TierRoots::single)
                .unwrap_or_default()
        },
        snapshot,
        request,
    )
}

/// True when this is a candle-eligible Qwen edit job (a Qwen-Image-Edit `edit_image` job with a source)
/// whose base resolves locally. Mirrors `jobs_store::qwen_edit_candle_eligible` (minus the weight-
/// resolve check).
pub(super) fn qwen_edit_candle_available(request: &ImageRequest, settings: &Settings) -> bool {
    is_qwen_edit_candle_model(&request.model)
        && qwen_edit_candle_mode(request)
        && matches!(
            resolve_qwen_edit_candle_base(request, settings),
            Ok(Some(_))
        )
}

pub(super) fn qwen_edit_candle_available_resolved(
    execution: &ResolvedImageExecution,
    settings: &Settings,
) -> bool {
    let request: &ImageRequest = execution;
    is_qwen_edit_candle_model(&request.model)
        && qwen_edit_candle_mode_resolved(execution)
        && matches!(
            resolve_qwen_edit_candle_base(request, settings),
            Ok(Some(_))
        )
}

/// Resolve denoise steps: `advanced.steps` (clamped 1..=50) → manifest `steps` → family default
/// (Lightning → 4, else 30).
fn qwen_edit_candle_steps(request: &ImageRequest) -> u32 {
    resolved_option_or_manifest_u32_with(
        request,
        "steps",
        || {
            if is_qwen_edit_lightning(&request.model) {
                QWEN_EDIT_CANDLE_LIGHTNING_STEPS
            } else {
                QWEN_EDIT_CANDLE_DEFAULT_STEPS
            }
        },
        1..=50,
    )
}

/// The Candle Qwen edit provider id serving a catalog model.
fn qwen_edit_candle_engine_id(model: &str) -> &'static str {
    match model {
        "qwen_image_edit_2509" => "qwen_image_edit_2509",
        "qwen_image_edit_2511" => "qwen_image_edit_2511",
        "qwen_image_edit_2511_lightning" => "qwen_image_edit_2511_lightning",
        _ => "qwen_image_edit",
    }
}

/// The NAG capability the registered (weights-free) descriptor of a Qwen edit provider declares,
/// `None` when it declares none or the provider is not registered (SW-7523).
fn qwen_edit_registered_nag_capability(engine_id: &str) -> Option<gen_core::NagCapability> {
    crate::inference_runtime::media()
        .generators()
        .map(|registration| (registration.descriptor)())
        .find(|descriptor| descriptor.id == engine_id)
        .and_then(|descriptor| descriptor.capabilities.nag)
}

/// The guidance workspace the Qwen edit lane admits above its NAG-off peak (SW-7523).
///
/// The lane runs no PAG; [`crate::execution_planner::request_pag_workspace_bytes`] already adds an
/// active NAG's guided working set (and `0` when NAG is off), so it is charged exactly once here.
/// Adding `request_nag_workspace_bytes` on top would reserve the NAG workspace twice.
fn qwen_edit_guidance_workspace_bytes(
    request: &ImageRequest,
    width: u32,
    height: u32,
    steps: u32,
) -> u64 {
    crate::execution_planner::request_pag_workspace_bytes(request, width, height, 1, steps, None)
}

/// Resolve the true-CFG guidance. Character Studio sends `advanced.trueCfgScale`; legacy edit
/// payloads keep their `guidanceScale`/manifest fallback.
fn qwen_edit_candle_guidance(request: &ImageRequest) -> f32 {
    // The authored scale in the precedence enqueue validation reads for this route
    // (`nag::CFG_SCALE_ALIAS_ROUTE`), so the CFG-off verdict NAG was admitted on is the one run.
    if let Some(value) = sceneworks_core::options::nag::cfg_scale_by_precedence(|key| {
        request.authored_advanced_f64(key)
    }) {
        return value as f32;
    }
    request
        .model_manifest_entry
        .get("guidanceScale")
        .and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_str()?.trim().parse().ok())
        })
        .map(|value| value as f32)
        .unwrap_or_else(|| {
            if is_qwen_edit_lightning(&request.model) {
                1.0
            } else {
                QWEN_EDIT_CANDLE_DEFAULT_GUIDANCE
            }
        })
}

/// Load the ordered Qwen edit reference set.
fn load_qwen_edit_references(
    request: &ImageRequest,
    project_path: &Path,
    settings: &Settings,
) -> WorkerResult<Vec<Image>> {
    let ids = qwen_edit_candle_reference_ids(request);
    if ids.is_empty() {
        return Err(WorkerError::InvalidPayload(
            "Qwen edit requires at least one reference image".to_owned(),
        ));
    }
    ids.iter()
        .map(|id| {
            let image =
                load_reference_image(&settings.data_dir, &request.project_id, id, project_path)?;
            super::geometry::fit_reference_image(
                image,
                request.width,
                request.height,
                &request.fit_mode,
            )
        })
        .collect()
}

/// Ensure the lightx2v distill LoRA (`file` from HuggingFace `repo`) is materialized in the shared HF
/// hub cache, returning its absolute path (sc-6220). Fast-paths when already cached; else fetches just
/// that one file into the standard `models--<org>--<name>` layout (deduping with the Python loader +
/// other tools, sc-1904). The candle off-Mac twin of the MLX `qwen.rs::ensure_distill_lora_cached`
/// (sc-3398) — fully qualified because this file is a child module of the candle `image_jobs` build,
/// which does not import the MLX download helpers.
async fn ensure_qwen_lightning_lora_cached(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    repo: &str,
    file: &str,
) -> WorkerResult<PathBuf> {
    // Fast path: already materialized in the hub cache (the common case after first use).
    let revision = if repo == QWEN_EDIT_CANDLE_LIGHTNING_LORA_REPO {
        QWEN_EDIT_CANDLE_LIGHTNING_LORA_REVISION
    } else {
        "main"
    };
    if let Some(candidate) =
        candle_pinned_hf_artifact_path(settings, repo, revision, Path::new(file))
    {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    let repo_dir = sceneworks_core::hf_home::huggingface_repo_cache_path(&settings.data_dir, repo)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "Unable to resolve Hugging Face cache path for {repo}."
            ))
        })?;
    // Pin the exact commit for the default distill-LoRA repo so `main` moving under us can't swap the
    // LoRA (sc-9879). A non-default repo (none exists today, but the param is repo-agnostic) keeps `main`.
    let client = crate::downloads::streaming_download_client();
    let snapshot = crate::downloads::HuggingFaceSnapshot::resolve(
        &client,
        settings,
        repo,
        revision,
        &[file.to_owned()],
    )
    .await?;
    if snapshot.files.is_empty() {
        return Err(WorkerError::InvalidPayload(format!(
            "Distill LoRA {file} not found in Hugging Face repo {repo}."
        )));
    }
    let mut progress = crate::downloads::DownloadProgress::new(
        repo,
        0,
        snapshot.total_bytes(),
        crate::progress_report_interval(settings),
    );
    crate::downloads::download_snapshot_into_cache(
        &crate::downloads::DownloadContext {
            api,
            client: &client,
            settings,
            job_id: &job.id,
            cancel_message: "Generation canceled while fetching the Lightning distill LoRA.",
            fresh_download: false,
        },
        &repo_dir,
        revision,
        &snapshot,
        &mut progress,
    )
    .await?;
    let path = candle_pinned_hf_artifact_path(settings, repo, revision, Path::new(file))
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "Pinned Hugging Face snapshot {repo}@{revision} missing after download."
            ))
        })?;
    if !path.is_file() {
        return Err(WorkerError::InvalidPayload(format!(
            "Distill LoRA {file} missing from the {repo} snapshot after download."
        )));
    }
    Ok(path)
}

/// Flat telemetry recorded on candle Qwen-Image-Edit assets (`SW-7060`, sc-13534): wraps the
/// shared [`super::sampling::edit_raw_settings`] builder and stamps `quantTier` from the resolved
/// tier directory so production and tests share one definition.
fn qwen_edit_candle_raw_settings(
    request: &ImageRequest,
    repo: &str,
    resolved_dir: &Path,
    steps: u32,
    guidance: f32,
    reference_count: usize,
) -> JsonObject {
    let mut raw_settings = super::sampling::edit_raw_settings(
        request,
        repo,
        steps,
        Some(guidance),
        None,
        QWEN_EDIT_CANDLE_ENGINE,
        Some(reference_count),
    );
    // sc-13534: record the resolved tier that actually loaded.
    if let Some(tier) = tier_key_from_resolved_dir(resolved_dir) {
        raw_settings.insert("quantTier".to_owned(), Value::String(tier.to_owned()));
    }
    raw_settings
}

/// Real candle Qwen-Image-Edit generation: resolve the source + base on the async side, then load
/// `QwenEdit` once + generate each image on the blocking thread. The provider condition-resizes the
/// reference internally, so the source is passed as-is (no render-size pre-fit). `request.count` edits
/// of the same source, each its own seed. `generate` takes `&self`, so the per-item closure needs no
/// `mut`. Reuses [`consume_gen_events`].
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_candle_qwen_edit_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    execution: &ResolvedImageExecution,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    let _ = super::sampling::resolve_bespoke_pag(request)?;
    let qwen_base = resolve_qwen_edit_candle_base(request, settings)?
        .ok_or_else(|| WorkerError::InvalidPayload("Qwen-Image-Edit base not found".to_owned()))?;
    if !qwen_edit_candle_mode_resolved(execution) {
        return Err(WorkerError::InvalidPayload(
            "Qwen edit requires edit_image mode + a source image".to_owned(),
        ));
    }
    if let Some(axis) = qwen_edit_candle_unsupported_request_axis(request) {
        return Err(WorkerError::InvalidPayload(format!(
            "Candle Qwen Edit does not support {axis}; no memory strategy was admitted."
        )));
    }
    let (width, height) = (request.width, request.height);
    let references = load_qwen_edit_references(request, project_path, settings)?;

    let lightning = is_qwen_edit_lightning(&request.model);
    let mut sampling = super::sampling::explicit_sampling_request(request);
    let steps = qwen_edit_candle_steps(request);
    // The Lightning default is CFG-off; explicit Advanced guidance remains editable.
    let guidance = qwen_edit_candle_guidance(request);
    // SW-7523: `advanced.nag` resolved against the selected Qwen edit provider's DECLARED capability
    // (its registered, weights-free descriptor) at the guidance this lane actually runs, before any
    // download or load. A provider without NAG, or CFG left on, is a typed refusal here.
    sampling.features.nag = request
        .resolved_nag_with_capability(
            qwen_edit_registered_nag_capability(qwen_edit_candle_engine_id(&request.model))
                .as_ref(),
            Some(guidance),
        )
        .map_err(WorkerError::InvalidPayload)?;
    let repo = qwen_edit_candle_repo(request);
    // The lightx2v distill LoRA, lazily fetched into the HF cache — `QwenEdit` folds it into the MMDiT at
    // load (sc-6220). Empty for the production (multi-step true-CFG) variants.
    let lightning_lora = if lightning {
        Some(
            ensure_qwen_lightning_lora_cached(
                api,
                settings,
                job,
                QWEN_EDIT_CANDLE_LIGHTNING_LORA_REPO,
                QWEN_EDIT_CANDLE_LIGHTNING_LORA_FILE,
            )
            .await?,
        )
    } else {
        None
    };
    let user_adapters = resolve_adapters(request, settings)?;
    let adapters = qwen_edit_adapter_stack(lightning_lora.clone(), user_adapters.clone());
    // User LoRA/LoKr-family adapters (sc-10271/sc-18477) remain available on both routes. Lightning
    // keeps the exact ordered stack [built-in distill, user...] for resident/direct execution; the
    // shared selector certifies optimized Lightning evidence only for the singleton built-in stack.
    let adapter_count = adapters.len();
    let pose_inputs = qwen_edit_candle_pose_count_resolved(execution)
        .filter(|count| *count > 0)
        .map(|_| execution.poses().to_vec());
    let reference_count = if pose_inputs.is_some() {
        2
    } else {
        references.len()
    };
    let mut raw_settings =
        qwen_edit_candle_raw_settings(request, &repo, &qwen_base, steps, guidance, reference_count);
    // Record the Lightning recipe for telemetry / A-B parity (matches the MLX `distillLora` key format).
    if lightning {
        raw_settings.insert("sampler".to_owned(), Value::String("lightning".to_owned()));
        raw_settings.insert(
            "distillLora".to_owned(),
            Value::String(format!(
                "{QWEN_EDIT_CANDLE_LIGHTNING_LORA_REPO}/{QWEN_EDIT_CANDLE_LIGHTNING_LORA_FILE}"
            )),
        );
    }

    // Per-image work items: ordinary count/angle edits or one shared-seed edit per pose.
    let work = qwen_edit_candle_work_resolved(execution);
    let total = work.len();
    let negative = request.negative_prompt.clone();
    let mut attached_provider_spec = attach_manifest_text_encoder(
        load_spec(qwen_base.clone(), None, adapters.clone(), None)
            .with_resolved_route(request.model.clone()),
        "qwen_image_edit",
        request,
        settings,
    )?;
    attached_provider_spec
        .prepare_file_sources()
        .map_err(|error| {
            crate::provider_error(error, |error| {
                WorkerError::InvalidPayload(format!(
                    "Qwen Edit could not retain the exact adapter file receipts: {error}"
                ))
            })
        })?;
    let prepared_provider_spec = attached_provider_spec.into_load_spec();

    // Request-scoped admission for the Qwen-Image-Edit lane. The shared memory selector exclusively
    // chooses Resident or an optimized rung from the exact artifact/provider/request identity. The
    // older `vramGbByTier` / `sequentialPeakGb` measurements remain useful sizing inputs and reclaimable
    // high-water telemetry, but can no longer independently grant, override, or widen a selection.
    // Optimized rungs stage the VL encoder + VAE encoder, then drop them before the DiT loads.
    //
    // sc-13588 / sc-13960: this gate budgets against RAW live free VRAM FIRST — deliberately not
    // folding `with_reclaimable` up front, unlike the txt2img `generate_candle_stream` gate (base.rs,
    // sc-11023) and the candle video gate. Those load THROUGH the single-slot generator cache
    // (`with_cached_generator` / `with_uncached_generator`), which EVICTS its resident occupant before
    // the incoming load — so the occupant's cudarc pool pages ARE reclaimable by the load being gated.
    // This edit lane instead loads through the UNcached `start_gen_stream` below: it never touches the
    // generator cache, so any resident txt2img generator stays live and CO-RESIDENT with the QwenEdit
    // load, and crediting its pages against a raw gate would over-admit an OOM. sc-13960 adds the missing
    // lever: `gate_with_evict_reclaim` re-gates against `free + reclaimable_pool` only when that would
    // readmit this render at a higher residency, and — before it does — EVICTS the resident generator so
    // its pages are genuinely free, making the credit honest (freeing a warm txt2img cache is the
    // deliberate tradeoff, taken only when it changes the outcome). This fixes the repeated-edit
    // warm-swap false-reject / needless sequential downtier; base.rs already gets it for free via the
    // evicting cache. Same treatment as `krea_control_candle.rs` (the other `start_gen_stream` lane).
    // The reclaimable high-water is still recorded after an admit (`note_loaded_peak` below).
    let (use_sequential, mut generation_memory, memory_context, provider_load_spec) = {
        // sc-13534: key the budget off the tier `resolve_qwen_edit_candle_base` ACTUALLY landed on, not
        // the bits the request asked for — this lane now grows the tier layout the old `nvfp4 = false`
        // note said to wire when it did. `gate_tier_key` is the shared txt2img helper (sc-12090 /
        // sc-12425), and the aliasing it exists to prevent was live here in two ways:
        //
        // * The lane loaded a DENSE upstream snapshot while the gate sized q4 — 56.7 GB budgeted
        //   (`vramGbByTier["q4"]`, measured on the PACKED turnkey q4) against a real bf16 peak of 81.7
        //   (base) / 87.4 (Lightning). A ~25-30 GB UNDER-prediction, i.e. permissive: exactly the
        //   reactive OOM the sc-10856 second-stage sequential gate exists to reject before.
        // * `standard_tier_subdir` clamps to the INSTALLED tier, so a q4 request on a box holding only
        //   `q8/` loads q8 (69.0) while the bits-derived key still said q4 (56.7) — the same
        //   under-prediction, now reachable through a perfectly ordinary partial install.
        //
        // Reading the resolved basename makes both cases self-correcting. `convrot_resolved = false`:
        // ConvRot is a Krea tier, not a Qwen-Image-Edit one. `nvfp4_selected` takes the resolved dir, so
        // an `nvfp4/` pick that fell back to an installed tier is budgeted as what it fell back TO.
        let tier = gate_tier_key_resolved(
            /* convrot_resolved */ false,
            &qwen_base,
            request,
            nvfp4_selected(request, nvfp4_host_eligible(), Some(&qwen_base)),
        );
        // The manifest's Lightning rows already include the built-in distill LoRA. Charge only user
        // adapters, and only when the provider keeps them independently resident for this tier.
        let user_adapter_bytes = qwen_user_adapter_resident_bytes(&user_adapters, tier)?;
        let pag_workspace_bytes = qwen_edit_guidance_workspace_bytes(request, width, height, steps);
        let selector_needed = crate::vram_gate::predicted_peak_gb_with_adapter_bytes(
            &request.model_manifest_entry,
            tier,
            user_adapter_bytes,
        );
        let raw_budget = crate::admission::budget::probe_candle_vram_budget(&settings.gpu_id)
            .await
            .ok();
        let quant = match tier {
            "q4" => Some(gen_core::Quant::Q4),
            "q8" => Some(gen_core::Quant::Q8),
            _ => None,
        };
        let strategy_spec = apply_candle_qwen_load_shape(
            QWEN_EDIT_PROVIDER_ID,
            tier,
            &request.mode,
            &request.model_manifest_entry,
            match quant {
                Some(quant) => prepared_provider_spec.clone().with_quant(quant),
                None => prepared_provider_spec.clone(),
            },
        );
        let artifact_is_certified = qwen_edit_artifact_recipe_is_certified(
            settings,
            &request.model,
            &strategy_spec,
            &request.model_manifest_entry,
            tier,
            lightning_lora.as_deref(),
        );
        let provider_protocol_available = qwen_provider_context_protocol_available(&strategy_spec);
        let optimized_evidence_is_certified = artifact_is_certified && provider_protocol_available;
        let exact_replay_pin = request.exact_replay_memory_pin();
        let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
            &request.model,
            &request.model_manifest_entry,
            "candle",
            tier,
            width,
            height,
            1,
            reference_count as u32,
            user_adapter_bytes.saturating_add(pag_workspace_bytes),
            &request.mode,
            exact_replay_pin.is_some(),
        );
        let reserve_gb = raw_budget.map_or(0.0, crate::vram_gate::ladder_reserve_gb);
        let evaluate_memory = |budget| {
            crate::candle_memory_strategy::evaluate_shared_image_priced_with_resources_and_pag_and_minimum(
                QWEN_EDIT_PROVIDER_ID,
                &request.model,
                &strategy_spec,
                optimized_evidence_is_certified,
                &request.model_manifest_entry,
                tier,
                &request.mode,
                (adapter_count > 0).then_some("lora"),
                gen_core::MemoryGeometry {
                    width,
                    height,
                    batch: 1,
                    frames: 1,
                    reference_count: reference_count as u32,
                },
                true,
                false,
                false,
                false,
                budget,
                reserve_gb,
                selector_needed,
                // The manifest rows include Lightning's built-in distill. User adapters remain a
                // request-local overlay and are charged to every candidate independently.
                user_adapter_bytes,
                gen_core::MemoryCacheState::Cold,
                None,
                None,
                pag_workspace_bytes,
                None,
                cell_minimum.as_ref(),
            )
        };
        // sc-13960 two-pass: ask the shared selector against raw free, then — only if reclaiming the
        // pool changes its result — evict the resident generator and ask it again. The legacy gate's
        // coarse plan type is only an adapter for that reclaim helper; it never selects a rung.
        let (plan, budget) = crate::admission::budget::probe_candle_vram_with_evict_reclaim(
            &settings.gpu_id,
            raw_budget,
            |budget| {
                qwen_shared_load_plan(
                    evaluate_memory(budget)
                        .ok()
                        .flatten()
                        .map(|evaluation| evaluation.context.selection.strategy),
                )
            },
            |raw, reclaimed| raw != reclaimed,
            crate::generator_cache::evict_cached_generator,
        )
        .await?;
        let evaluation = evaluate_memory(budget)?;
        if !matches!(plan, crate::vram_gate::LoadPlan::Reject) {
            let live_budget_bytes = budget.map(|b| {
                let free_b = crate::admission::budget::gib_to_bytes_rounded(b.free_gb);
                let default_res = crate::admission::budget::gib_to_bytes_rounded(reserve_gb);
                let res = cell_minimum.as_ref().map_or(default_res, |m| {
                    m.reserve_rule.resolve_reserve_bytes(default_res)
                });
                free_b.saturating_sub(res)
            });
            if let Some(warning) = crate::admission::image::below_minimum_warning_for_candle_budget(
                live_budget_bytes,
                cell_minimum.as_ref(),
                exact_replay_pin.as_ref(),
                sceneworks_core::admission::MemoryWarningPhase::Claim,
            ) {
                crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
            }
        }
        if matches!(plan, crate::vram_gate::LoadPlan::Reject) {
            let available_gb = budget.map_or(0.0, |item| item.free_gb);
            let reject_tail = vram_reject_tail_for_tier(
                installed_tier_keys(request, settings),
                tier,
                // This lane rejects on the shared memory-strategy selector, which prices by
                // geometry: a smaller output can bring an out-of-envelope request back inside
                // the measured hull it can price at all, so the knob is real (issue #3197).
                ResolutionLever::Priced,
            );
            return Err(crate::admission::memory_refusal(
                crate::admission::BudgetDomain::DeviceVram,
                "memory_strategy",
                0,
                crate::admission::budget::gib_to_bytes_rounded(available_gb),
                format!(
                "{model} at the {tier} tier has no exact memory strategy that fits GPU {gpu}'s \
                 ~{available} GB available budget (artifact certified: {artifact_certified}; \
                 context protocol available: {protocol_available}). {tail}",
                model = request.model,
                gpu = settings.gpu_id,
                available = available_gb.round() as i64,
                artifact_certified = artifact_is_certified,
                protocol_available = provider_protocol_available,
                tail = reject_tail,
            ),
            ));
        }
        let Some(evaluation) = evaluation else {
            return Err(WorkerError::Engine(
                "Qwen shared memory selection changed between fit and execution".to_owned(),
            ));
        };
        let generation_memory = evaluation.memory;
        let memory_context = evaluation.context.clone();
        let provider_load_spec = strategy_spec.clone();
        sceneworks_core::admission::stamp_memory_strategy_rung(
            &mut raw_settings,
            evaluation.context.selection.strategy,
            "candle",
            None,
            Some(evaluation.context.predicted_peak_bytes),
        );
        raw_settings.insert(
            "memoryEvidenceRevision".to_owned(),
            Value::String(evaluation.context.evidence_revision.clone()),
        );
        raw_settings.insert(
            "memoryArtifactCertified".to_owned(),
            Value::Bool(artifact_is_certified),
        );
        raw_settings.insert(
            "memoryProviderProtocolAvailable".to_owned(),
            Value::Bool(provider_protocol_available),
        );
        raw_settings.insert(
            "memoryOptimizedEvidenceCertified".to_owned(),
            Value::Bool(optimized_evidence_is_certified),
        );
        raw_settings.insert(
            "memoryOverlay".to_owned(),
            Value::String(
                evaluation
                    .context
                    .overlay
                    .clone()
                    .unwrap_or_else(|| "none".to_owned()),
            ),
        );
        let available_gb = budget.map_or(0.0, |b| b.free_gb);
        // sc-13619: the quant picker is hidden when no alternative tier is installed. Derive advice
        // from the same forced-tier probes as the main candle lane so both reject arms name only
        // smaller tiers this installation can really load.
        let use_sequential = match plan {
            crate::vram_gate::LoadPlan::Sequential => {
                tracing::info!(
                    model = %request.model,
                    tier,
                    available_gb = available_gb.round() as i64,
                    "candle Qwen-Edit shared selector admitted constrained residency (VL encoder \
                     dropped before the DiT)"
                );
                true
            }
            crate::vram_gate::LoadPlan::Reject => {
                unreachable!("Qwen Reject is handled before an execution context is consumed")
            }
            // Resident admit (SW-7060 / LANE-3: peak residency is recorded by `generator_cache`).
            crate::vram_gate::LoadPlan::Resident => false,
        };
        (
            use_sequential,
            generation_memory,
            memory_context,
            provider_load_spec,
        )
    };
    apply_request_scoped_candle_residency(use_sequential, &mut generation_memory);

    let qwen_edit_engine_id = qwen_edit_candle_engine_id(&request.model);
    let build_qwen_edit_request =
        move |seed: i64,
              prompt: String,
              negative: &str,
              active_references: &[Image],
              sampling: &gen_core::GenerationRequest,
              preview: gen_core::PreviewSink,
              cancel: &gen_core::CancelFlag| {
            let mut req = GenerationRequest {
                prompt,
                negative_prompt: (!negative.is_empty()).then(|| negative.to_owned()),
                width,
                height,
                count: 1,
                seed: Some(seed as u64),
                steps: Some(steps),
                guidance: Some(guidance),
                true_cfg: Some(guidance),
                sampler: sampling.sampler.clone(),
                scheduler: sampling.scheduler.clone(),
                scheduler_shift: sampling.scheduler_shift,
                memory: generation_memory,
                conditioning: build_reference_conditioning(active_references),
                // Live per-image preview sink (epic 16948, sc-16962).
                preview,
                cancel: cancel.clone(),
                ..Default::default()
            };
            req.features.pag = sampling.features.pag.clone();
            // SW-7523: the config resolved above against this provider's declared capability.
            req.features.nag = sampling.features.nag.clone();
            req
        };
    let planning_work = work.clone();
    let planning_negative = negative.clone();
    let planning_sampling = sampling.clone();
    let planning_poses = pose_inputs.clone();
    let plan_spec = provider_load_spec.clone();

    let (cancel, rx, blocking) = start_cached_gen_stream_prepared(
        job.id.clone(),
        qwen_edit_engine_id,
        adapter_count,
        provider_load_spec,
        "Qwen edit load failed".to_owned(),
        move |planning_cancel| {
            let registry = crate::inference_runtime::media();
            let plans = planning_work
                .into_iter()
                .enumerate()
                .map(|(index, (seed, prompt))| {
                    let pose_references = planning_poses.as_ref().map(|poses| {
                        qwen_edit_candle_pose_references(
                            &references[0],
                            &poses[index],
                            width,
                            height,
                        )
                    });
                    let active_references = pose_references.as_deref().unwrap_or(&references);
                    let req = build_qwen_edit_request(
                        seed,
                        prompt,
                        &planning_negative,
                        active_references,
                        &planning_sampling,
                        gen_core::PreviewSink::default(),
                        planning_cancel,
                    );
                    compile_render_plan(registry, qwen_edit_engine_id, &plan_spec, &req)
                })
                .collect::<WorkerResult<Vec<_>>>()?;
            if planning_cancel.is_cancelled() {
                return Err(WorkerError::Canceled(
                    "Qwen edit generation canceled before load".into(),
                ));
            }
            Ok((references, plans))
        },
        move |generator, (references, plans), tx, cancel| {
            let facts_tx = tx.clone();
            drive_gen_items(
                tx,
                work,
                move |index, (seed, prompt), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    let pose_references = pose_inputs.as_ref().map(|poses| {
                        qwen_edit_candle_pose_references(
                            &references[0],
                            &poses[index],
                            width,
                            height,
                        )
                    });
                    let active_references = pose_references.as_deref().unwrap_or(&references);
                    let mut req = build_qwen_edit_request(
                        seed,
                        prompt,
                        &negative,
                        active_references,
                        &sampling,
                        preview,
                        &cancel,
                    );
                    let render_plan = plans.get(index).and_then(Option::as_ref);
                    let (out, execution, pag, nag_report) =
                        match execute_planned_or_direct_single_image_with_nag(
                            generator,
                            &mut req,
                            render_plan,
                            Some(&memory_context),
                            "Qwen edit",
                            on_progress,
                        ) {
                            Ok(result) => result,
                            Err(error @ WorkerError::ProcessPoisoned(_)) => return Err(error),
                            Err(_) if cancel.is_cancelled() => return Ok(None),
                            Err(error) => return Err(error),
                        };
                    let _ = send_execution_pag_and_nag_report(
                        &facts_tx,
                        index,
                        execution,
                        pag.as_ref(),
                        nag_report.as_ref(),
                    )?;
                    Ok(Some((seed, out.width, out.height, out.pixels)))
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
        QWEN_EDIT_CANDLE_ENGINE,
        &raw_settings,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

/// sc-13534: the candle Qwen-Image-Edit lane must LOAD the tier its `candle.vramGbByTier` gate SIZES.
///
/// Every assertion pins a NON-default value, so "the repo is non-empty" / "the gate returns some tier"
/// style false greens are avoided. What is and is not actually mutation-killed, verified by running the
/// mutations rather than assuming:
///
/// * **Killed** — reverting [`qwen_edit_candle_repo`] to the upstream default, reverting the receipt step
///   or the tier descent inside [`qwen_edit_candle_base_dir`], or breaking [`gate_tier_key`]'s
///   resolved-dir mapping. (Confirmed RED: 4 of these tests fail with the pre-sc-13534 bodies restored.)
/// * **NOT killed** — rewiring the CALL SITES: `resolve_qwen_edit_candle_base` swapping back to a bare
///   `huggingface_snapshot_dir`, or the fit-gate swapping `gate_tier_key` back to `requested_tier_key`.
///   Both need an api/settings/job the unit layer cannot build, so they are held by compilation + review,
///   exactly as `gate_tier_key`'s own extraction note in base.rs describes. That is the residual gap here.
#[cfg(test)]
mod qwen_edit_tier_reconcile_tests {
    use super::*;
    use serde_json::json;

    /// SW-7523: the bespoke Qwen edit lane forwards NAG from its registered provider's DECLARED
    /// capability (weights-free descriptor), at the true-CFG guidance it actually runs: CFG off is
    /// admitted, CFG on is a typed refusal, and an inactive config is NAG off.
    #[test]
    fn edit_lane_resolves_nag_against_the_registered_provider_capability() {
        assert!(super::super::routing::CandleImageRoute::QwenEdit.forwards_nag());
        for model in ["qwen_image_edit_2511", "qwen_image_edit_2511_lightning"] {
            let capability = qwen_edit_registered_nag_capability(qwen_edit_candle_engine_id(model))
                .unwrap_or_else(|| panic!("{model}: the provider declares NAG"));
            let request = |advanced: Value| {
                let value = json!({"projectId":"p","model":model,"mode":"edit_image",
                    "advanced":advanced});
                let payload = value.as_object().unwrap();
                ImageRequest::from_resolved(payload, payload).unwrap()
            };
            let nag = json!({"negativePrompt":"watermark","phi":4,"tau":2.5,"alpha":0.25});
            let off = request(json!({"nag": nag, "guidanceScale": capability.cfg_off_guidance}));
            let resolved = off
                .resolved_nag_with_capability(
                    Some(&capability),
                    Some(qwen_edit_candle_guidance(&off)),
                )
                .unwrap()
                .expect("NAG runs at CFG off");
            assert_eq!(resolved.negative_prompt, "watermark");
            let on = request(json!({"nag": nag, "guidanceScale": 4.0}));
            assert!(on
                .resolved_nag_with_capability(
                    Some(&capability),
                    Some(qwen_edit_candle_guidance(&on))
                )
                .unwrap_err()
                .contains("CFG off"));
            let inactive = request(json!({"nag": {"negativePrompt":"watermark","phi":0}}));
            assert_eq!(
                inactive.resolved_nag_with_capability(Some(&capability), Some(4.0)),
                Ok(None)
            );
        }
    }

    /// SW-7523 review: enqueue validation and this lane resolve the executed CFG scale with ONE
    /// precedence (`guidanceScale`, else `trueCfgScale`, else `imageGuidanceScale`), so an
    /// alias-only CFG-off request is admitted at enqueue AND runs NAG here, and an alias-only CFG-on
    /// request is refused by both. Enqueue used to read only `guidanceScale` and refuse the former.
    #[test]
    fn enqueue_and_lane_agree_on_alias_only_cfg_scale() {
        for model in ["qwen_image_edit_2511", "qwen_image_edit_2511_lightning"] {
            let capability = qwen_edit_registered_nag_capability(qwen_edit_candle_engine_id(model))
                .unwrap_or_else(|| panic!("{model}: the provider declares NAG"));
            // The registry entry as enqueue sees it: the declared family and the provider's NAG.
            let entry = json!({"id":model,"family":"qwen-image",
                "capabilities":["edit_image","character_image"],
                "nag":{"defaultGuidance":capability.default_guidance,
                    "cfgOffGuidance":capability.cfg_off_guidance,
                    "workspace":{"hiddenSize":8,"intermediateSize":16,"textEmbeddingWidth":4,
                        "maxTextTokens":8,"maxEditTextTokens":8,"activationElementBytes":4,
                        "imagePatchEdge":16}}});
            let entry = entry.as_object().unwrap();
            let off = capability.cfg_off_guidance;
            for mode in ["edit_image", "character_image"] {
                for (guidance, admitted) in [
                    (json!({"trueCfgScale": off}), true),
                    (json!({"imageGuidanceScale": off}), true),
                    (json!({"guidanceScale": off, "trueCfgScale": 6.0}), true),
                    (json!({"trueCfgScale": 6.0}), false),
                    (json!({"imageGuidanceScale": 6.0}), false),
                    (json!({"guidanceScale": 6.0, "trueCfgScale": off}), false),
                ] {
                    let mut advanced = guidance.as_object().unwrap().clone();
                    advanced.insert("nag".into(), json!({"negativePrompt":"watermark"}));
                    let value = json!({"projectId":"p","model":model,"mode":mode,
                        "referenceAssetId":"face","advanced":advanced});
                    let payload = value.as_object().unwrap();
                    let enqueue = sceneworks_core::options::nag::requested_nag(
                        model, payload, &advanced, entry,
                    );
                    let request = ImageRequest::from_resolved(payload, payload).unwrap();
                    let lane = request.resolved_nag_with_capability(
                        Some(&capability),
                        Some(qwen_edit_candle_guidance(&request)),
                    );
                    assert_eq!(
                        enqueue.as_ref().is_ok_and(Option::is_some),
                        admitted,
                        "{model} {mode} {guidance}: enqueue {enqueue:?}"
                    );
                    assert_eq!(
                        lane.as_ref().is_ok_and(Option::is_some),
                        admitted,
                        "{model} {mode} {guidance}: lane {lane:?}"
                    );
                }
            }
        }
    }

    /// SW-7523 review: the edit lane's admitted guidance workspace carries an active NAG's
    /// working set exactly ONCE (it used to add `request_nag_workspace_bytes` on top of
    /// `request_pag_workspace_bytes`, which already includes it), and nothing when NAG is off.
    #[test]
    fn edit_lane_charges_active_nag_workspace_exactly_once() {
        for model in ["qwen_image_edit_2511", "qwen_image_edit_2511_lightning"] {
            let request = |advanced: Value| {
                let value = json!({"projectId":"p","model":model,"mode":"edit_image",
                    "sourceAssetId":"src","advanced":advanced});
                let payload = value.as_object().unwrap();
                ImageRequest::from_resolved(payload, payload).unwrap()
            };
            let active = request(json!({"nag":
                {"negativePrompt":"watermark","phi":4,"tau":2.5,"alpha":0.25},
                "guidanceScale": 1.0}));
            let nag = crate::execution_planner::request_nag_workspace_bytes(&active, 1024, 1024, 1);
            assert!(
                nag > 0 && nag < u64::MAX,
                "{model}: NAG priced from the declared capability"
            );
            assert_eq!(
                qwen_edit_guidance_workspace_bytes(&active, 1024, 1024, 8),
                nag,
                "{model}: the active NAG workspace is reserved exactly once"
            );
            let off = request(json!({"nag": {"negativePrompt":"watermark","phi":0}}));
            assert_eq!(qwen_edit_guidance_workspace_bytes(&off, 1024, 1024, 8), 0);
        }
    }

    /// SW-7523 review: a no-pose `character_image` forwards its identity references to the engine
    /// exactly as the equivalent `edit_image` forwards its edit references, so the lane reserves the
    /// same NAG workspace for both (reference rows and the reference-bearing negative prefix). The
    /// reservation used to price zero references for every Character Studio request.
    #[test]
    fn character_and_edit_requests_reserve_nag_for_the_references_they_forward() {
        for model in ["qwen_image_edit_2511", "qwen_image_edit_2511_lightning"] {
            let request = |carrier: Value| {
                let mut value = json!({"projectId":"p","model":model,"advanced":{"nag":
                    {"negativePrompt":"watermark","phi":4,"tau":2.5,"alpha":0.25},
                    "guidanceScale": 1.0}});
                value
                    .as_object_mut()
                    .unwrap()
                    .extend(carrier.as_object().unwrap().clone());
                let payload = value.as_object().unwrap();
                ImageRequest::from_resolved(payload, payload).unwrap()
            };
            let reserve = |carrier: Value| {
                let request = request(carrier);
                assert!(
                    qwen_edit_candle_mode(&request),
                    "{model}: an edit-lane request"
                );
                (
                    qwen_edit_candle_reference_ids(&request).len(),
                    qwen_edit_guidance_workspace_bytes(&request, 1024, 1024, 8),
                )
            };
            let (edit_refs, edit) = reserve(json!({"mode":"edit_image","sourceAssetId":"face"}));
            let (character_refs, character) =
                reserve(json!({"mode":"character_image","referenceAssetId":"face"}));
            assert_eq!((edit_refs, character_refs), (1, 1));
            assert!(edit > 0 && edit < u64::MAX, "{model}: NAG priced");
            assert_eq!(
                character, edit,
                "{model}: equivalent edit and character requests"
            );

            let (edit_refs, edit) =
                reserve(json!({"mode":"edit_image","referenceAssetIds":["a","b","c"]}));
            let (character_refs, character) =
                reserve(json!({"mode":"character_image","referenceAssetIds":["a","b","c"]}));
            assert_eq!((edit_refs, character_refs), (3, 3));
            assert_eq!(character, edit, "{model}: equivalent plural reference sets");
            // More forwarded references reserve more: the identity rows are really priced.
            let (_, one) = reserve(json!({"mode":"character_image","referenceAssetId":"a"}));
            assert!(
                character > one,
                "{model}: three identity references exceed one"
            );
            // The reservation counts exactly the references the lane forwards.
            assert_eq!(
                crate::execution_planner::request_reference_image_count(&request(
                    json!({"mode":"character_image","referenceAssetIds":["a","b","c"]})
                )),
                character_refs as u64
            );
        }
    }

    #[test]
    fn edit_guidance_keeps_standard_and_lightning_defaults_and_explicit_values() {
        let authored = json!({"projectId":"p","model":"qwen_image_edit_2511",
            "advanced":{"trueCfgScale":6.0}});
        let effective = json!({"projectId":"p","model":"qwen_image_edit_2511",
            "advanced":{"trueCfgScale":6.0,"guidanceScale":1.0}});
        let request = ImageRequest::from_resolved(
            authored.as_object().unwrap(),
            effective.as_object().unwrap(),
        )
        .unwrap();
        assert_eq!(qwen_edit_candle_guidance(&request), 6.0);
        let omitted = json!({"projectId":"p","model":"qwen_image_edit_2511"});
        let effective = json!({"projectId":"p","model":"qwen_image_edit_2511",
            "advanced":{"guidanceScale":1.0}});
        let request = ImageRequest::from_resolved(
            omitted.as_object().unwrap(),
            effective.as_object().unwrap(),
        )
        .unwrap();
        assert_eq!(qwen_edit_candle_guidance(&request), 4.0);
        for (model, default) in [
            ("qwen_image_edit_2511", 4.0),
            ("qwen_image_edit_2511_lightning", 1.0),
        ] {
            for (advanced, expected) in [(json!({}), default), (json!({"guidanceScale":1.5}), 1.5)]
            {
                let value = json!({"projectId":"p","model":model,"advanced":advanced});
                let payload = value.as_object().unwrap();
                let mut request = ImageRequest::from_resolved(payload, payload).unwrap();
                // This nested scale is embedded guidance, separate from native true CFG.
                request
                    .model_manifest_entry
                    .insert("defaults".into(), json!({"guidanceScale":1.0}));
                assert_eq!(qwen_edit_candle_guidance(&request), expected);
                request
                    .model_manifest_entry
                    .insert("guidanceScale".into(), json!(3.25));
                assert_eq!(
                    qwen_edit_candle_guidance(&request),
                    if request.advanced.is_empty() {
                        3.25
                    } else {
                        expected
                    }
                );
            }
        }
    }

    #[test]
    fn ordered_plural_references_and_true_cfg_are_contractual() {
        let value = json!({
            "projectId": "p", "model": "qwen_image_edit_2511", "mode": "character_image",
            "referenceAssetIds": ["first", "second"],
            "advanced": { "trueCfgScale": 6.0, "imageGuidanceScale": 2.0 }
        });
        let payload = value.as_object().expect("image request object");
        let request = ImageRequest::from_resolved(payload, payload).unwrap();
        assert_eq!(
            qwen_edit_candle_reference_ids(&request),
            vec!["first".to_owned(), "second".to_owned()]
        );
        assert_eq!(qwen_edit_candle_guidance(&request), 6.0);
    }

    #[test]
    fn pose_recipe_is_strict_shared_seed_and_identity_then_skeleton() {
        let value = json!({
            "projectId": "p", "model": "qwen_image_edit_2511_lightning",
            "mode": "character_image", "referenceAssetId": "identity", "seed": 42,
            "width": 64, "height": 64, "prompt": "keep the person",
            "advanced": {
                "poses": [
                    { "keypoints": [[0.5, 0.2, 1.0], [0.5, 0.35, 1.0]] },
                    { "keypoints": [[0.2, 0.5, 1.0], [0.8, 0.5, 1.0]] }
                ]
            }
        });
        let payload = value.as_object().expect("image request object");
        let request = ImageRequest::from_resolved(payload, payload).unwrap();
        let execution = ResolvedImageExecution::new(&request).unwrap();
        assert_eq!(qwen_edit_candle_pose_count(&request), Some(2));
        assert!(qwen_edit_candle_mode(&request));
        assert_eq!(qwen_edit_candle_pose_count_resolved(&execution), Some(2));
        assert!(qwen_edit_candle_mode_resolved(&execution));
        assert_eq!(
            qwen_edit_candle_work(&request),
            vec![
                (42, "keep the person".to_owned()),
                (42, "keep the person".to_owned())
            ],
            "one output per pose must share the identity seed"
        );

        assert_eq!(
            qwen_edit_candle_work_resolved(&execution),
            qwen_edit_candle_work(&request)
        );

        let poses = parse_poses(&request);
        let identity = Image {
            width: 64,
            height: 64,
            pixels: vec![7; 64 * 64 * 3],
        };
        let references = qwen_edit_candle_pose_references(&identity, &poses[0], 64, 64);
        assert_eq!(references.len(), 2);
        assert_eq!(
            references[0].pixels, identity.pixels,
            "identity stays first"
        );
        assert_eq!((references[1].width, references[1].height), (64, 64));
        assert_ne!(
            references[1].pixels, identity.pixels,
            "the rendered skeleton must be the second, distinct reference"
        );
    }

    #[test]
    fn pose_recipe_rejects_malformed_oversize_and_ambiguous_shapes() {
        let make = |mode: &str, references: Value, poses: Value| {
            let value = json!({
                "projectId": "p", "model": "qwen_image_edit_2511_lightning", "mode": mode,
                "advanced": { "poses": poses }
            });
            let mut payload = value.as_object().expect("image request object").clone();
            payload.extend(references.as_object().expect("reference object").clone());
            let mut effective = payload.clone();
            if let Some(advanced) = effective.get_mut("advanced").and_then(Value::as_object_mut) {
                if advanced.get("poses").is_some_and(Value::is_null) {
                    advanced.remove("poses");
                }
            }
            ImageRequest::from_resolved(&payload, &effective)
        };
        for poses in [Value::Null, json!([])] {
            let request = make(
                "character_image",
                json!({ "referenceAssetId": "identity" }),
                poses,
            )
            .unwrap();
            assert_eq!(qwen_edit_candle_pose_count(&request), Some(0));
            assert!(qwen_edit_candle_mode(&request));
        }
        for poses in [json!({}), json!(false)] {
            assert!(make(
                "character_image",
                json!({ "referenceAssetId": "identity" }),
                poses
            )
            .is_err());
        }
        let request = make(
            "character_image",
            json!({ "referenceAssetId": "identity" }),
            json!([{}, null]),
        )
        .unwrap();
        assert_eq!(qwen_edit_candle_pose_count(&request), None);
        assert!(!qwen_edit_candle_mode(&request));
        let oversize = make(
            "character_image",
            json!({ "referenceAssetId": "identity" }),
            Value::Array(
                (0..=sceneworks_core::image_request::MAX_JOB_POSES)
                    .map(|_| json!({}))
                    .collect(),
            ),
        )
        .unwrap();
        assert_eq!(qwen_edit_candle_pose_count(&oversize), None);
        assert!(!qwen_edit_candle_mode(&oversize));

        let plural = make(
            "character_image",
            json!({ "referenceAssetIds": ["identity", "extra"] }),
            json!([{}]),
        )
        .unwrap();
        assert!(!qwen_edit_candle_mode(&plural));
        let conflicting = make(
            "character_image",
            json!({
                "referenceAssetIds": ["identity"],
                "referenceAssetId": "other"
            }),
            json!([{}]),
        )
        .unwrap();
        assert!(qwen_edit_candle_reference_ids(&conflicting).is_empty());
        assert!(!qwen_edit_candle_mode(&conflicting));
        let edit = make(
            "edit_image",
            json!({ "sourceAssetId": "source" }),
            json!([{}]),
        )
        .unwrap();
        assert!(!qwen_edit_candle_mode(&edit));
    }

    fn write_adapter(path: &Path, key: &str, network_type: Option<&str>) {
        let mut header = serde_json::Map::new();
        header.insert(
            key.to_owned(),
            json!({ "dtype": "U8", "shape": [1], "data_offsets": [0, 1] }),
        );
        if let Some(network_type) = network_type {
            header.insert(
                "__metadata__".to_owned(),
                json!({ "networkType": network_type }),
            );
        }
        let encoded = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = Vec::with_capacity(8 + encoded.len() + 1);
        file.extend_from_slice(&(encoded.len() as u64).to_le_bytes());
        file.extend_from_slice(&encoded);
        file.push(0);
        std::fs::write(path, file).unwrap();
    }

    #[test]
    fn user_adapter_residency_matches_qwen_dense_and_packed_routes() {
        let root = tempfile::tempdir().unwrap();
        let lora = root.path().join("lora.safetensors");
        write_adapter(&lora, "transformer.block.lora_A.weight", None);
        let lora_spec = AdapterSpec::new(lora, 1.0, AdapterKind::Lora);
        let packed = qwen_user_adapter_resident_bytes(std::slice::from_ref(&lora_spec), "q4")
            .expect("packed LoRA bytes");
        assert!(packed > 0);
        assert_eq!(
            qwen_user_adapter_resident_bytes(std::slice::from_ref(&lora_spec), "bf16")
                .expect("dense plain LoRA remains additive"),
            packed
        );

        let loha = root.path().join("loha.safetensors");
        write_adapter(&loha, "transformer.block.hada_w1_a", None);
        let loha_spec = AdapterSpec::new(loha, 1.0, AdapterKind::Lora);
        assert_eq!(
            qwen_user_adapter_resident_bytes(&[loha_spec], "bf16").expect("dense LoHa folds"),
            0
        );

        let missing = AdapterSpec::new(
            root.path().join("missing.safetensors"),
            1.0,
            AdapterKind::Lora,
        );
        assert!(qwen_user_adapter_resident_bytes(&[missing], "q4").is_err());
    }

    #[test]
    fn lightning_builtin_plus_user_stack_stays_ordered_and_resident_only() {
        let root = tempfile::tempdir().unwrap();
        let builtin = root.path().join("builtin-lightning.safetensors");
        let user = root.path().join("user-lokr.safetensors");
        std::fs::write(&builtin, b"builtin").unwrap();
        std::fs::write(&user, b"user").unwrap();
        let user_adapter = AdapterSpec::new(user.clone(), 0.75, AdapterKind::Lokr);
        let stack = qwen_edit_adapter_stack(Some(builtin.clone()), vec![user_adapter]);
        assert_eq!(stack.len(), 2);
        assert_eq!(stack[0].path, builtin);
        assert_eq!(stack[1].path, user);
        assert_eq!(stack[1].scale, 0.75);
        assert_eq!(
            qwen_shared_load_plan(Some(gen_core::MemoryStrategy::Resident)),
            crate::vram_gate::LoadPlan::Resident
        );
    }

    #[test]
    fn only_the_shared_selector_can_grant_qwen_optimized_residency() {
        assert_eq!(
            qwen_shared_load_plan(None),
            crate::vram_gate::LoadPlan::Reject
        );
        assert_eq!(
            qwen_shared_load_plan(Some(gen_core::MemoryStrategy::Resident)),
            crate::vram_gate::LoadPlan::Resident
        );
        for optimized in [
            gen_core::MemoryStrategy::StagedResidency,
            gen_core::MemoryStrategy::BoundedDecode,
            gen_core::MemoryStrategy::BoundedAttention,
            gen_core::MemoryStrategy::BoundedTransformerResidency,
        ] {
            assert_eq!(
                qwen_shared_load_plan(Some(optimized)),
                crate::vram_gate::LoadPlan::Sequential,
                "{optimized:?} must preserve the selector's request-scoped memory bits"
            );
        }
    }

    #[test]
    fn qwen_candle_refuses_pid_and_phases_before_memory_admission() {
        for advanced in [json!({"usePid": true}), json!({"phases": [{}]})] {
            let request = request("qwen_image_edit_2511", live_manifest(), advanced);
            assert!(qwen_edit_candle_unsupported_request_axis(&request).is_some());
        }
        for advanced in [
            json!({"usePid": "malformed"}),
            json!({"phases": {"malformed": true}}),
        ] {
            let value = json!({
                "model": "qwen_image_edit_2511", "modelManifestEntry": live_manifest(),
                "advanced": advanced,
            });
            let payload = value.as_object().unwrap();
            assert!(ImageRequest::from_resolved(payload, payload).is_err());
        }
        for advanced in [
            json!({}),
            json!({"usePid": false}),
            json!({"phases": null}),
            json!({"phases": []}),
        ] {
            let request = request("qwen_image_edit_2511", live_manifest(), advanced);
            assert_eq!(qwen_edit_candle_unsupported_request_axis(&request), None);
        }
    }

    #[test]
    fn optimized_recipe_certification_refuses_crossed_alias_tier_revision_and_lightning() {
        let _env = crate::test_env::EnvVars::set(&[
            ("HF_HUB_CACHE", ""),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", ""),
        ]);
        let data = tempfile::tempdir().expect("temp data dir");
        let mut settings = crate::test_env::offline_settings();
        settings.data_dir = data.path().to_path_buf();
        let base = sceneworks_core::hf_home::huggingface_repo_cache_path(
            data.path(),
            QWEN_EDIT_CANDLE_TURNKEY_REPO,
        )
        .expect("safe base repo")
        .join("snapshots")
        .join(QWEN_EDIT_CANDLE_TURNKEY_REVISION)
        .join("q4");
        std::fs::create_dir_all(&base).expect("base tier");
        let lightning = sceneworks_core::hf_home::huggingface_repo_cache_path(
            data.path(),
            QWEN_EDIT_CANDLE_LIGHTNING_LORA_REPO,
        )
        .expect("safe Lightning repo")
        .join("snapshots")
        .join(QWEN_EDIT_CANDLE_LIGHTNING_LORA_REVISION)
        .join(QWEN_EDIT_CANDLE_LIGHTNING_LORA_FILE);
        std::fs::create_dir_all(lightning.parent().expect("Lightning parent"))
            .expect("Lightning snapshot");
        std::fs::write(&lightning, b"distill").expect("Lightning fixture");

        let mut base_manifest = live_manifest();
        base_manifest["id"] = json!("qwen_image_edit_2511");
        let base_request = request("qwen_image_edit_2511", base_manifest, json!({}));
        let base_spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(base.clone()))
            .with_quant(gen_core::Quant::Q4)
            .with_resolved_route("qwen_image_edit_2511");
        assert!(qwen_edit_artifact_recipe_is_certified(
            &settings,
            "qwen_image_edit_2511",
            &base_spec,
            &base_request.model_manifest_entry,
            "q4",
            None,
        ));
        for alias in ["qwen_image_edit", "qwen_image_edit_2509"] {
            assert!(!qwen_edit_artifact_recipe_is_certified(
                &settings,
                alias,
                &base_spec,
                &base_request.model_manifest_entry,
                "q4",
                None,
            ));
        }
        assert!(!qwen_edit_artifact_recipe_is_certified(
            &settings,
            "qwen_image_edit_2511",
            &base_spec,
            &base_request.model_manifest_entry,
            "q8",
            None,
        ));

        let crossed_route =
            gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(match &base_spec.weights {
                gen_core::WeightsSource::Dir(path) => path.clone(),
                gen_core::WeightsSource::File(_) => unreachable!(),
            }))
            .with_quant(gen_core::Quant::Q4)
            .with_resolved_route("qwen_image_edit_2509");
        assert!(!qwen_edit_artifact_recipe_is_certified(
            &settings,
            "qwen_image_edit_2511",
            &crossed_route,
            &base_request.model_manifest_entry,
            "q4",
            None,
        ));

        let mut crossed_revision = base_request.model_manifest_entry.clone();
        crossed_revision["downloads"]
            .as_array_mut()
            .expect("downloads")
            .iter_mut()
            .filter(|row| row["variant"] == "q4")
            .for_each(|row| row["revision"] = json!("crossed"));
        assert!(!qwen_edit_artifact_recipe_is_certified(
            &settings,
            "qwen_image_edit_2511",
            &base_spec,
            &crossed_revision,
            "q4",
            None,
        ));

        let mut lightning_manifest = live_manifest();
        lightning_manifest["id"] = json!("qwen_image_edit_2511_lightning");
        let lightning_request = request(
            "qwen_image_edit_2511_lightning",
            lightning_manifest,
            json!({}),
        );
        let mut lightning_spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(base))
            .with_quant(gen_core::Quant::Q4)
            .with_resolved_route("qwen_image_edit_2511_lightning")
            .with_adapters(vec![AdapterSpec::new(
                lightning.clone(),
                1.0,
                AdapterKind::Lora,
            )]);
        assert!(!qwen_edit_artifact_recipe_is_certified(
            &settings,
            "qwen_image_edit_2511_lightning",
            &lightning_spec,
            &lightning_request.model_manifest_entry,
            "q4",
            Some(&lightning),
        ));
        lightning_spec
            .prepare_file_sources()
            .expect("pin Lightning receipt");
        assert!(qwen_edit_artifact_recipe_is_certified(
            &settings,
            "qwen_image_edit_2511_lightning",
            &lightning_spec,
            &lightning_request.model_manifest_entry,
            "q4",
            Some(&lightning),
        ));
        let mut multiple = lightning_spec.clone();
        let user = data.path().join("user.safetensors");
        std::fs::write(&user, b"user").expect("user adapter");
        multiple
            .adapters
            .push(AdapterSpec::new(user, 1.0, AdapterKind::Lora));
        assert!(!qwen_edit_artifact_recipe_is_certified(
            &settings,
            "qwen_image_edit_2511_lightning",
            &multiple,
            &lightning_request.model_manifest_entry,
            "q4",
            Some(&lightning),
        ));
        assert!(!qwen_edit_artifact_recipe_is_certified(
            &settings,
            "qwen_image_edit_2511_lightning",
            &lightning_spec,
            &lightning_request.model_manifest_entry,
            "q4",
            None,
        ));
        assert!(!qwen_edit_artifact_recipe_is_certified(
            &settings,
            "qwen_image_edit_2511",
            &lightning_spec,
            &lightning_request.model_manifest_entry,
            "q4",
            Some(&lightning),
        ));
    }

    /// SW-7285: off-Mac the packed tiers install from the Candle-native GGML twin, so the exact base
    /// an optimized recipe certifies is the twin row's repo and pin, loaded with `quantize` equal to
    /// the tier (the engine's edit memory path requires it). The MLX re-host root no longer
    /// certifies there, and neither does a twin root loaded without the tier's quant.
    #[test]
    fn optimized_recipe_certification_binds_the_candle_twin_off_mac() {
        const TWIN_REPO: &str = "SceneWorks/qwen-image-edit-2511-candle";
        const TWIN_REVISION: &str = "c8cb2566415852b1f3c9929b3462b3e828e49b5f";
        let _env = crate::test_env::EnvVars::set(&[
            ("HF_HUB_CACHE", ""),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", ""),
        ]);
        let data = tempfile::tempdir().expect("temp data dir");
        let mut settings = crate::test_env::offline_settings();
        settings.data_dir = data.path().to_path_buf();
        let tier_root = |repo: &str, revision: &str, tier: &str| {
            let dir = sceneworks_core::hf_home::huggingface_repo_cache_path(data.path(), repo)
                .expect("safe repo")
                .join("snapshots")
                .join(revision)
                .join(tier);
            std::fs::create_dir_all(&dir).expect("tier root");
            dir
        };
        let twin_q4 = tier_root(TWIN_REPO, TWIN_REVISION, "q4");
        let mlx_q4 = tier_root(
            QWEN_EDIT_CANDLE_TURNKEY_REPO,
            QWEN_EDIT_CANDLE_TURNKEY_REVISION,
            "q4",
        );

        // The shipped entry as the API installs it on this (non-macOS) host.
        let mut entry = serde_json::to_value(
            sceneworks_core::registry::builtin_model_spec("qwen_image_edit_2511")
                .expect("builtin qwen edit")
                .product
                .fields
                .clone(),
        )
        .expect("entry json");
        entry["id"] = json!("qwen_image_edit_2511");
        sceneworks_core::model_artifacts::artifact_selection::retain_downloads_for_os(
            &mut entry,
            crate::platform_tier_roots::worker_os(),
        );
        let manifest = request("qwen_image_edit_2511", entry, json!({})).model_manifest_entry;
        let spec = |dir: &Path, quant: Option<gen_core::Quant>| {
            let spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(dir.to_path_buf()))
                .with_resolved_route("qwen_image_edit_2511");
            match quant {
                Some(quant) => spec.with_quant(quant),
                None => spec,
            }
        };
        let certified = |dir: &Path, quant: Option<gen_core::Quant>| {
            qwen_edit_artifact_recipe_is_certified(
                &settings,
                "qwen_image_edit_2511",
                &spec(dir, quant),
                &manifest,
                "q4",
                None,
            )
        };
        assert!(certified(&twin_q4, Some(gen_core::Quant::Q4)));
        assert!(!certified(&twin_q4, None), "quantize must equal the tier");
        assert!(!certified(&twin_q4, Some(gen_core::Quant::Q8)));
        assert!(!certified(&mlx_q4, Some(gen_core::Quant::Q4)));
    }

    /// The upstream repos this lane used to default to. No download flow ever fetches either — they are
    /// named here ONLY so the tests can assert we never resolve them again.
    const UPSTREAM_ORIGINAL: &str = "Qwen/Qwen-Image-Edit";
    const UPSTREAM_2511: &str = "Qwen/Qwen-Image-Edit-2511";

    fn request(
        model: &str,
        manifest: serde_json::Value,
        advanced: serde_json::Value,
    ) -> ImageRequest {
        let value = json!({
            "model": model,
            "modelManifestEntry": manifest,
            "advanced": advanced,
        });
        let payload = value.as_object().unwrap();
        let mut effective = payload.clone();
        if let Some(advanced) = effective.get_mut("advanced").and_then(Value::as_object_mut) {
            if advanced.get("phases").is_some_and(Value::is_null) {
                advanced.remove("phases");
            }
        }
        ImageRequest::from_resolved(payload, &effective).unwrap()
    }

    /// The real manifest shape for both live edit ids (config/manifests/builtin.models.jsonc): the
    /// turnkey lives under `paths.model`, there is NO top-level `repo` and NO top-level `modelPath`, and
    /// `mlx.quantize: 4` (sc-12155) declares q4 the default tier. This exact shape is what fell through
    /// to the upstream default before sc-13534.
    fn live_manifest() -> serde_json::Value {
        json!({
            // The real `downloads` shape: ONE turnkey repo, three tier variants, q4 flagged `default`.
            // Load-bearing, not decoration — `requested_receipt_variant` derives the default tier from
            // the `default: true` entry, and there is no upstream-repo entry anywhere in this list.
            "downloads": [
                { "provider": "huggingface", "repo": "SceneWorks/qwen-image-edit-2511-mlx",
                  "revision": "0dfbf3a018bcee42d77de14494c35f97a7531def",
                  "variant": "q4", "default": true, "files": ["q4/*"] },
                { "provider": "huggingface", "repo": "SceneWorks/qwen-image-edit-2511-mlx",
                  "revision": "0dfbf3a018bcee42d77de14494c35f97a7531def",
                  "variant": "q8", "files": ["q8/*"] },
                { "provider": "huggingface", "repo": "SceneWorks/qwen-image-edit-2511-mlx",
                  "revision": "0dfbf3a018bcee42d77de14494c35f97a7531def",
                  "variant": "bf16", "files": ["bf16/*"] }
            ],
            "paths": { "model": "${HF_CACHE}/SceneWorks/qwen-image-edit-2511-mlx" },
            "mlx": { "quantize": 4 },
            "candle": {
                "minMemoryGb": 59,
                "vramGbByTier": { "q4": 56.7, "q8": 69.0, "bf16": 81.7 },
                "sequentialPeakGb": { "q4": 36.9, "q8": 39.3, "bf16": 52.2 },
                "measured": true
            }
        })
    }

    /// Defect 1 + 2: every edit id resolves the SceneWorks turnkey — the repo the manifest `downloads`
    /// actually provision — not an upstream snapshot nothing fetches.
    ///
    /// The `qwen_image_edit_2511` case is the wrong-WEIGHTS half: it used to fall to the family default
    /// `Qwen/Qwen-Image-Edit`, the Aug-2025 ORIGINAL rather than 2511.
    #[test]
    fn every_edit_id_resolves_the_packed_turnkey_not_an_upstream_snapshot() {
        for model in [
            "qwen_image_edit",
            "qwen_image_edit_2509",
            "qwen_image_edit_2511",
            "qwen_image_edit_2511_lightning",
        ] {
            let repo = qwen_edit_candle_repo(&request(model, live_manifest(), json!({})));
            assert_eq!(
                repo, QWEN_EDIT_CANDLE_TURNKEY_REPO,
                "{model} must load the turnkey its downloads provision"
            );
            assert_ne!(
                repo, UPSTREAM_ORIGINAL,
                "{model} regressed to the ORIGINAL upstream weights"
            );
            assert_ne!(
                repo, UPSTREAM_2511,
                "{model} regressed to an upstream snapshot nothing downloads"
            );
        }
    }

    /// `paths.model` is NOT a top-level `modelPath`, and nothing flattens it — the precise reason the
    /// old resolver never saw the turnkey. Pinned so a future "just read paths.model" refactor that
    /// removes the `MODEL_TABLE` lookup cannot quietly reintroduce the upstream fallthrough.
    #[test]
    fn the_manifest_declares_paths_model_not_a_top_level_model_path() {
        let request = request("qwen_image_edit_2511", live_manifest(), json!({}));
        assert!(
            request.model_manifest_entry.get("modelPath").is_none(),
            "if this ever becomes Some, the modelPath branch — not the MODEL_TABLE row — resolves the base"
        );
        assert!(request.model_manifest_entry.get("repo").is_none());
    }

    /// An explicit manifest `repo` still wins over the catalog row (the pre-existing override contract).
    #[test]
    fn an_explicit_manifest_repo_overrides_the_catalog_row() {
        let mut manifest = live_manifest();
        manifest["repo"] = json!("SceneWorks/some-other-edit-rehost");
        assert_eq!(
            qwen_edit_candle_repo(&request("qwen_image_edit_2511", manifest, json!({}))),
            "SceneWorks/some-other-edit-rehost"
        );
    }

    /// Build a turnkey root holding only the named tiers, each with a packed `transformer/`.
    fn turnkey_root(tiers: &[&str]) -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        for tier in tiers {
            let dir = root.path().join(tier).join("transformer");
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("model.safetensors"), b"packed").unwrap();
        }
        root
    }

    /// Defect 3, part 1: the lane descends into a TIER SUBDIR. `QwenEdit::load` packed-detects from
    /// `transformer/config.json`, so the directory alone decides the precision — and these subdirs are
    /// exactly what the `vramGbByTier` rows were measured against.
    ///
    /// Drives THIS LANE's own [`qwen_edit_candle_base_dir`] — not the shared helper underneath it — so
    /// deleting the descent from `resolve_qwen_edit_candle_base` (the pre-sc-13534 shape, which handed
    /// the loader a bare repo root) turns this RED. No receipt here: this is the descent step alone.
    #[test]
    fn the_base_resolves_a_tier_subdir_never_the_turnkey_root() {
        let root = turnkey_root(&["q4", "q8", "bf16"]);
        let at = |advanced: serde_json::Value| {
            qwen_edit_candle_base_dir(
                None,
                Some(root.path().to_path_buf()),
                &request("qwen_image_edit_2511", live_manifest(), advanced),
            )
            .expect("a present snapshot resolves a tier dir")
        };

        assert_eq!(at(json!({ "mlxQuantize": 4 })), root.path().join("q4"));
        assert_eq!(at(json!({ "mlxQuantize": 0 })), root.path().join("bf16"));

        // Whatever the default resolves to, it must be a real tier dir — the root has no `transformer/`,
        // so returning it (the old behavior) is not even loadable.
        let resolved = at(json!({}));
        assert_ne!(
            resolved,
            root.path(),
            "the turnkey root is not loadable — it holds no transformer/"
        );
        assert!(resolved.join("transformer").is_dir());

        // An absent turnkey stays absent — the lane reports "not candle-runnable" rather than
        // manufacturing a path that would fail deep inside `QwenEdit::load`.
        assert!(qwen_edit_candle_base_dir(
            None,
            None,
            &request("qwen_image_edit_2511", live_manifest(), json!({}))
        )
        .is_none());
    }

    /// Defect 3, part 2 — the under-prediction this story is named for.
    ///
    /// `gate_tier_key` must budget the tier that RESOLVED, not the bits requested. Both halves matter:
    ///
    /// * A q4 request that CLAMPS to an installed q8 (a perfectly ordinary partial install —
    ///   `standard_tier_subdir` falls back q8 → bf16 → q4) must budget q8's 69.0 GB, not q4's 56.7.
    ///   The bits-derived key said q4 and under-predicted by 12 GB.
    /// * A dir with no recognizable tier basename (the old upstream-snapshot shape) still falls back to
    ///   the request key — pinned so the fallback contract stays visible.
    #[test]
    fn the_gate_budgets_the_resolved_tier_not_the_requested_bits() {
        let manifest = live_manifest();
        let req = request(
            "qwen_image_edit_2511",
            manifest.clone(),
            json!({ "mlxQuantize": 4 }),
        );
        let entry = &req.model_manifest_entry;

        // Only q8 installed: the q4 REQUEST resolves q8 on disk, so the gate must size q8.
        let partial = turnkey_root(&["q8"]);
        let resolved = standard_tier_subdir_gated(partial.path(), &req, false);
        assert_eq!(resolved, partial.path().join("q8"));
        let tier = gate_tier_key(false, &resolved, &req.advanced, entry, false);
        assert_eq!(
            tier, "q8",
            "a q4 request that loaded q8 must be budgeted as q8"
        );
        assert_eq!(
            crate::vram_gate::predicted_peak_gb(entry, tier),
            Some(69.0 + 2.0),
            "budgeting the requested q4 (56.7) for a q8 load under-predicts by ~12 GB"
        );

        // The bits-derived key — what the lane used before sc-13534 — disagrees. That disagreement IS
        // the defect; pin it so nobody "simplifies" the gate back to it.
        assert_eq!(
            crate::vram_gate::requested_tier_key(&req.advanced, entry, false),
            "q4"
        );

        // An unrecognizable basename (the old dense upstream snapshot dir) → fall back to the request key.
        let opaque = tempfile::tempdir().unwrap();
        assert_eq!(
            gate_tier_key(false, opaque.path(), &req.advanced, entry, false),
            "q4"
        );
    }

    #[test]
    fn reject_advice_names_only_smaller_installed_tiers() {
        let none = vram_reject_tail_for_tier(vec!["q8"], "q8", ResolutionLever::Priced);
        assert!(none.contains("No smaller tier is installed"));
        assert!(!none.contains("Pick a lower tier"));
        assert!(!none.contains("Q4/Q8"));

        let q4 = vram_reject_tail_for_tier(vec!["bf16", "q8", "q4"], "q8", ResolutionLever::Priced);
        assert!(q4.contains("(Q4)"));
        assert!(!q4.contains("BF16"));
        assert!(!q4.contains("Q8 /"));
    }

    /// The PRODUCTION default path, end to end: a stock install fetches only the `default: true` q4
    /// download, so a request with no `advanced.mlxQuantize` resolves `q4/` and the gate budgets q4's
    /// 56.7 + 2.0 GB — the manifest's declared default tier (sc-12155), the tier the sc-11019 row was
    /// measured on, and the tier that actually loads. All three finally name the same thing.
    ///
    /// This is the test that would have caught sc-13534: before the fix the load was a dense upstream
    /// bf16 snapshot (81.7 GB) while the gate said 56.7.
    #[test]
    fn a_stock_q4_only_install_loads_and_budgets_q4() {
        let stock = turnkey_root(&["q4"]);
        let req = request("qwen_image_edit_2511", live_manifest(), json!({}));

        let resolved = qwen_edit_candle_base_dir(None, Some(stock.path().to_path_buf()), &req)
            .expect("the stock turnkey resolves");
        assert_eq!(resolved, stock.path().join("q4"));

        let tier = gate_tier_key(
            false,
            &resolved,
            &req.advanced,
            &req.model_manifest_entry,
            false,
        );
        assert_eq!(tier, "q4");
        assert_eq!(
            crate::vram_gate::predicted_peak_gb(&req.model_manifest_entry, tier),
            Some(56.7 + 2.0)
        );
    }

    /// **Sibling parity — the receipt step is what delivers it.** The txt2img `qwen_image` lane reaches
    /// its tier through [`resolve_weights_dir`], which resolves a download RECEIPT keyed by
    /// [`requested_receipt_variant`] and returns that tier dir BEFORE any `standard_tier_subdir` descent.
    /// With no `advanced.mlxQuantize`, that variant is the manifest's `default: true` download — **q4**.
    ///
    /// The first cut of sc-13534 wired only the descent, so on a box with q4 AND q8 installed the edit
    /// lane loaded **q8** while its txt2img sibling loaded **q4** — same checkpoint, same manifest, two
    /// tiers, and ~12 GB more VRAM budgeted than the declared default needs. Mirroring the receipt step
    /// fixes that; this test is the gate on it.
    #[test]
    fn a_tier_receipt_wins_over_the_descent_so_edit_matches_txt2img() {
        let all_tiers = turnkey_root(&["q4", "q8", "bf16"]);
        let req = request("qwen_image_edit_2511", live_manifest(), json!({}));

        // The declared default is q4 — both from the manifest `mlx.quantize` the gate reads …
        assert_eq!(
            crate::vram_gate::requested_tier_key(&req.advanced, &req.model_manifest_entry, false),
            "q4"
        );
        // … and from the `default: true` download the receipt variant resolves.
        assert_eq!(requested_receipt_variant(&req).as_deref(), Some("q4"));

        // A q4 receipt wins outright: the tier the download recorded is the tier that loads, even though
        // q8 is installed and the bare descent would have preferred it.
        let receipt = all_tiers.path().join("q4");
        let resolved = qwen_edit_candle_base_dir(
            Some(receipt.clone()),
            Some(all_tiers.path().to_path_buf()),
            &req,
        )
        .expect("the receipt resolves");
        assert_eq!(resolved, receipt);

        // Gate and load still agree, now on the DECLARED tier rather than the app-wide default.
        let tier = gate_tier_key(
            false,
            &resolved,
            &req.advanced,
            &req.model_manifest_entry,
            false,
        );
        assert_eq!(tier, "q4");
        assert_eq!(
            crate::vram_gate::predicted_peak_gb(&req.model_manifest_entry, tier),
            Some(56.7 + 2.0)
        );

        // Without a receipt the descent takes the app-wide q8 default (sc-10726) — the residual
        // `mlx.quantize` vs `standard_tier_subdir` asymmetry tracked in sc-13542. Not an
        // under-prediction: the gate follows the load either way, asserted here so that stays true.
        let no_receipt =
            qwen_edit_candle_base_dir(None, Some(all_tiers.path().to_path_buf()), &req)
                .expect("the turnkey resolves");
        assert_eq!(no_receipt, all_tiers.path().join("q8"));
        let fallback_tier = gate_tier_key(
            false,
            &no_receipt,
            &req.advanced,
            &req.model_manifest_entry,
            false,
        );
        assert_eq!(fallback_tier, "q8");
        assert_eq!(
            crate::vram_gate::predicted_peak_gb(&req.model_manifest_entry, fallback_tier),
            Some(69.0 + 2.0)
        );
    }

    /// sc-13534: the asset record names the TIER, read off the resolved dir. Every tier of this family
    /// shares one turnkey repo, so `repo` alone cannot answer "which weights made this image".
    #[test]
    fn telemetry_records_the_tier_that_actually_loaded() {
        let root = turnkey_root(&["q4", "q8"]);
        let req = request("qwen_image_edit_2511", live_manifest(), json!({}));

        let q4 = qwen_edit_candle_raw_settings(
            &req,
            QWEN_EDIT_CANDLE_TURNKEY_REPO,
            &root.path().join("q4"),
            40,
            4.0,
            2,
        );
        assert_eq!(q4.get("quantTier").and_then(Value::as_str), Some("q4"));
        assert_eq!(q4.get("referenceCount").and_then(Value::as_u64), Some(2));

        // A different tier from the SAME repo must record differently — the point of the field.
        let q8 = qwen_edit_candle_raw_settings(
            &req,
            QWEN_EDIT_CANDLE_TURNKEY_REPO,
            &root.path().join("q8"),
            40,
            4.0,
            2,
        );
        assert_eq!(q8.get("quantTier").and_then(Value::as_str), Some("q8"));
        assert_eq!(
            q4.get("repo"),
            q8.get("repo"),
            "repo is constant across tiers — which is why quantTier has to carry the signal"
        );

        // An unrecognizable dir (a `modelPath` override) omits the key rather than guessing.
        let opaque = tempfile::tempdir().unwrap();
        let unknown = qwen_edit_candle_raw_settings(
            &req,
            QWEN_EDIT_CANDLE_TURNKEY_REPO,
            opaque.path(),
            40,
            4.0,
            2,
        );
        assert!(unknown.get("quantTier").is_none());
    }
}
