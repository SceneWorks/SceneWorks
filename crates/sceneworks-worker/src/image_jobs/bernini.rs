#[cfg(not(target_os = "macos"))]
use super::adapters::resolve_adapters;
#[cfg(not(target_os = "macos"))]
use super::admit_candle_base_floor_with_resident_overlay;
use super::artifact_resolution::model_repo;
use super::conditioning::load_reference_image;
use super::events::consume_gen_events;
#[cfg(not(target_os = "macos"))]
use super::load_spec::apply_declared_candle_image_load_shape;
#[cfg(not(target_os = "macos"))]
use super::load_spec::candle_certified_load_spec;
use super::load_spec::load_spec;
#[cfg(not(target_os = "macos"))]
use super::memory::candle_base_memory_request_mode;
#[cfg(not(target_os = "macos"))]
use super::memory::optimized_shared_memory_context;
use super::mlx_model;
use super::resolve_seed;
use super::sampling::resolve_guidance;
use super::sampling::resolve_negative_prompt;
use super::sampling::resolve_steps;
use super::stream::drive_gen_items;
use super::stream::start_cached_gen_stream;
#[cfg(not(target_os = "macos"))]
use super::AdapterSpec;
use super::CancelFlag;
use super::Conditioning;
use super::GenerationOutput;
use super::GenerationRequest;
use super::Generator;
use super::ImagePlan;
use super::ImageRequest;
use super::Progress;
use super::Quant;
#[cfg(not(target_os = "macos"))]
use crate::huggingface_snapshot_dir;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
#[cfg(not(target_os = "macos"))]
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;
// ---------------------------------------------------------------------------
// Bernini still-image companion (macOS, epic 4699 / sc-5424): the full Qwen2.5-VL semantic planner +
// Wan2.2-A14B renderer producing a SINGLE image. The Bernini engine descriptor is `Modality::Both`,
// so the image-typed `bernini_image` catalog id maps to the SAME `engine_id:"bernini"` the video
// `bernini` id uses (mirroring `z_image_edit → z_image_turbo` — two ids, one engine), and the still
// surface is served here through Image Studio + `image_jobs` instead of Video Studio.
//
// Two tasks: t2i (text→image, no conditioning) and i2i (`edit_image` — the source image, resolved
// from `sourceAssetId`, is handed to the engine as a `Conditioning::Reference`; the planner ViT/VAE-
// encodes it after the shared caller-selected Crop/Pad framing). The
// worker forces `frames:1` + `video_mode:"t2i"|"i2i"` so the engine returns `GenerationOutput::Images`
// (a single still) rather than a clip. No LoRA (the descriptor reports `supports_lora:false`); steps +
// guidance flow through the standard resolvers (the descriptor advertises `supports_guidance:true` +
// `supports_negative_prompt:true`). Q4 default / Q8 opt-in at load. The turnkey `SceneWorks/bernini-mlx`
// snapshot is shared with the video id (resolved via [`crate::video_jobs::resolve_bernini_model_dir`]).
//
// Scope note: the engine's i2i is a planner-guided structural re-render (the source feeds the ViT/VAE
// conditioning), NOT a denoise-strength img2img — the `Conditioning::Reference` strength is ignored by
// the engine, so the worker passes `None` and does not surface a strength knob that would do nothing.
// ---------------------------------------------------------------------------

/// Adapter id recorded on a real MLX Bernini image asset (matches the `bernini_image` MODEL_TABLE
/// row's `adapter_label`, so the per-asset `adapter` + the generation-set `adapter` agree).
#[cfg(target_os = "macos")]
const BERNINI_IMAGE_ADAPTER: &str = "mlx_bernini";

/// True when this is a Bernini still-image job whose weights resolve: the `bernini_image` id + a
/// resolvable snapshot dir (env override → app-managed → turnkey download). Both t2i and i2i route
/// here (i2i adds the source conditioning); plain t2i is NOT served by the generic `mlx_available`
/// path because that path leaves `frames`/`video_mode` unset, which the engine would treat as a
/// (multi-frame) video request — so Bernini stills must use this dedicated path.
#[cfg(target_os = "macos")]
pub(super) fn bernini_image_available(request: &ImageRequest, settings: &Settings) -> bool {
    request.model == "bernini_image"
        && crate::video_jobs::bernini::resolve_bernini_model_dir(settings).is_ok()
}

/// The Bernini engine task string for a SceneWorks image mode: `edit_image` → `i2i` (source-image
/// edit), everything else → `t2i` (text→image). Selects the engine guidance/conditioning path
/// (`resolve_vit_mode`/`task_to_vit_mode`); both still tasks resolve to `vae_txt_vit_wapg`. Shared by
/// the MLX and candle (sc-10996) still lanes — the engine task string is backend-neutral.
#[cfg(native_lane)]
pub(super) fn bernini_image_engine_task(mode: &str) -> &'static str {
    if mode == "edit_image" {
        "i2i"
    } else {
        "t2i"
    }
}

/// Shared by both native still lanes: frame the owned Edit source before planner encoding.
pub(super) fn resolve_bernini_image_conditioning(
    request: &ImageRequest,
    settings: &Settings,
    project_path: &Path,
) -> WorkerResult<Vec<Conditioning>> {
    if bernini_image_engine_task(&request.mode) != "i2i" {
        return Ok(Vec::new());
    }
    let source_id = request
        .source_asset_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            WorkerError::InvalidPayload(
                "bernini_image edit_image requires a source image (sourceAssetId).".to_owned(),
            )
        })?;
    let image = load_reference_image(
        &settings.data_dir,
        &request.project_id,
        source_id,
        project_path,
    )?;
    let image = super::geometry::fit_reference_image(
        image,
        request.width,
        request.height,
        &request.fit_mode,
    )?;
    Ok(vec![Conditioning::Reference {
        image,
        strength: None,
    }])
}

/// MLX quantization for a Bernini image load: Q4 default (the validated 64 GB-fitting tier, sc-4709
/// ~44 GB peak), Q8 opt-in via the advanced `mlxQuantize:8` control, explicit `<= 0` ⇒ bf16 (power
/// users with ample RAM). Mirrors the video path's [`crate::video_jobs::resolve_bernini_quant`] (Q4
/// default, not the generic image `resolve_quant`'s Q8 default — the snapshot is ~93 GB at bf16).
#[cfg(target_os = "macos")]
pub(super) fn resolve_bernini_image_quant(request: &ImageRequest) -> (Option<Quant>, Option<i64>) {
    match crate::payload::tier_for_bits(request.resolved_quant_bits(), "q4") {
        "bf16" => (None, None),
        "q4" => (Some(Quant::Q4), Some(4)),
        _ => (Some(Quant::Q8), Some(8)),
    }
}

/// Flat telemetry for a real Bernini image generation (parity with the other edit handlers +
/// `bernini_raw_settings`). Records the engine task so the lineage shows whether the planner ran t2i
/// or i2i, plus the standard repo/steps/guidance/quant knobs. Shared by the MLX and candle (sc-10996)
/// still lanes — the recorded knobs are backend-neutral (the candle lane records `candle` in `backend`
/// and `editEngine` stays `bernini`).
#[cfg(native_lane)]
fn bernini_image_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    quant_bits: Option<i64>,
    guidance: Option<f32>,
    task: &str,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("repo".to_owned(), Value::String(repo.to_owned()));
    raw.insert("numInferenceSteps".to_owned(), json!(steps));
    raw.insert(
        "guidanceScale".to_owned(),
        guidance.map(|value| json!(value)).unwrap_or(Value::Null),
    );
    raw.insert(
        "mlxQuantize".to_owned(),
        quant_bits.map(|bits| json!(bits)).unwrap_or(Value::Null),
    );
    raw.insert("berniniTask".to_owned(), Value::String(task.to_owned()));
    raw.insert("editEngine".to_owned(), Value::String("bernini".to_owned()));
    raw
}

/// Generate one Bernini still (RGB8) at `seed`. Builds the engine request with `frames:Some(1)` +
/// `video_mode:Some(task)` so the engine returns a single image, and the (optional) i2i source as the
/// shared `conditioning`. Standard guidance family (`guidance` carries the CFG scale, negative prompt
/// forwarded). Adapters are installed when the generator is loaded rather than carried by this
/// per-image request: the MLX path remains adapter-free, while the candle path installs the resolved
/// request stack.
// The shared `image_jobs/tests.rs` real-weight smokes are this NAG-free delegator's only callers;
// both lanes call `bernini_image_generate_one_with_memory` directly so they can forward NAG
// (SW-7523), so a non-test lib build would otherwise see it as dead code under `-D warnings`.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn bernini_image_generate_one(
    generator: &dyn Generator,
    prompt: &str,
    negative_prompt: Option<String>,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    task: &'static str,
    conditioning: Vec<Conditioning>,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(u32, u32, Vec<u8>)> {
    // The MLX still lane has no shared Candle memory evaluation, so the honest values are
    // `None`/`None` rather than a fabricated selection. With both `None`,
    // [`bernini_image_generate_one_with_memory`] is byte-identical to the historical
    // `generator.generate` call: `generate_with_scope` opens no request scope, and
    // `plan_request_execution_domains` returns early on a `request.memory` of `None`.
    bernini_image_generate_one_with_memory(
        generator,
        prompt,
        negative_prompt,
        width,
        height,
        seed,
        steps,
        guidance,
        task,
        conditioning,
        None,
        None,
        None,
        preview,
        cancel,
        on_progress,
    )
    .map(|(width, height, pixels, _)| (width, height, pixels))
}

/// One Bernini still plus the provider's NAG execution receipt (SW-7523), `None` when NAG did not
/// run.
type BerniniGeneratedOne = (u32, u32, Vec<u8>, Option<gen_core::NagExecutionReport>);

/// [`bernini_image_generate_one`] plus the shared declaration-driven memory evaluation for this
/// render (sc-20799) and the NAG config the lane resolved against the model's declared capability
/// (SW-7523). `memory` is the provider-selected quality-preserving lever set; the
/// `MemoryRunContext` is the exact pre-load selection the provider re-validates and opens a request
/// scope against. Both are `None` on the MLX lane and on any Candle render the shared evaluator
/// declined. `nag` is set on the engine request, which resolves it against its own declared
/// capability again and returns the receipt with the image.
#[allow(clippy::too_many_arguments)]
#[cfg(native_lane)]
fn bernini_image_generate_one_with_memory(
    generator: &dyn Generator,
    prompt: &str,
    negative_prompt: Option<String>,
    width: u32,
    height: u32,
    seed: i64,
    steps: u32,
    guidance: Option<f32>,
    task: &'static str,
    conditioning: Vec<Conditioning>,
    nag: Option<gen_core::NagConfig>,
    memory: Option<gen_core::GenerationMemory>,
    memory_strategy_context: Option<&gen_core::MemoryRunContext>,
    preview: gen_core::PreviewSink,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<BerniniGeneratedOne> {
    let mut request = GenerationRequest {
        prompt: prompt.to_owned(),
        negative_prompt,
        width,
        height,
        count: 1,
        seed: Some(seed as u64),
        steps: Some(steps),
        guidance,
        conditioning,
        memory,
        // A single still: `frames == 1` makes the engine return `GenerationOutput::Images`.
        frames: Some(1),
        video_mode: Some(task.into()),
        preview,
        cancel: cancel.clone(),
        ..Default::default()
    };
    request.features.nag = nag;
    // The adopted safety/lifecycle seam every other image lane renders through: it runs the
    // provider's memory safety check, opens exactly one request scope for an optimized selection,
    // and plans the typed execution domains onto `request.memory`. The report form carries the
    // provider's NAG receipt beside the output.
    let report = crate::memory_strategy::generate_with_scope_report(
        generator,
        &mut request,
        memory_strategy_context,
        on_progress,
    )
    .map_err(|error| crate::generation_error("Bernini image generation failed", error))?;
    match report.output {
        Some(GenerationOutput::Images(mut images)) => {
            let image = images
                .pop()
                .ok_or_else(|| WorkerError::Engine("Bernini image produced no image".to_owned()))?;
            Ok((image.width, image.height, image.pixels, report.nag))
        }
        _ => Err(WorkerError::Engine(
            "Bernini image returned non-image output".to_owned(),
        )),
    }
}

/// Record the provider's NAG receipt for image `index` into its per-image facts (SW-7523), before
/// the image itself is streamed. Nothing is sent when NAG did not run.
#[cfg(native_lane)]
fn send_bernini_nag_facts(
    tx: &tokio::sync::mpsc::Sender<super::stream::GenEvent>,
    index: usize,
    nag: Option<&gen_core::NagExecutionReport>,
) {
    if nag.is_none() {
        return;
    }
    let mut facts = JsonObject::new();
    super::lane_controls::record_nag_execution_report(&mut facts, nag);
    let _ = tx.blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
}

/// Real MLX Bernini still-image generation (epic 4699 / sc-5424): load the full planner+renderer once
/// (Q4 default), then one image per seed — t2i from the prompt alone, or i2i conditioned on the
/// `sourceAssetId` source. Mirrors [`generate_sensenova_edit_stream`]'s blocking-thread + streamed-
/// events shape; differs in forcing `frames:1` + the engine task string, no negative-prompt/CFG
/// special-casing (standard guidance family), and no reference-fit (the engine resizes the source
/// internally).
#[cfg(target_os = "macos")]
pub(super) async fn generate_bernini_image_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    let model = mlx_model(&request.model)
        .ok_or_else(|| WorkerError::InvalidPayload("not an MLX-backed model".to_owned()))?;
    let engine_id = model.engine_id();
    let backend = if model.backend().is_empty() {
        backend
    } else {
        model.backend()
    };
    // Standard guidance family: `guidance` carries the CFG scale (engine `omega_txt`); the negative
    // prompt is forwarded (descriptor advertises both). No true-CFG.
    let guidance = resolve_guidance(request, &model);
    // SW-7523: `advanced.nag` resolved against the model's declared capability at the guidance this
    // lane sends, before any tier download; CFG left on, or a model without NAG, is the shared
    // policy's typed refusal. The engine re-validates against its own route capability.
    let nag = super::lane_controls::resolve_declared_lane_nag(request, guidance)?;
    let (quant, quant_bits) = resolve_bernini_image_quant(request);
    // sc-9945: raw `mlxQuantize` bits for the quant-matrix tier selector (distinct from `quant_bits`,
    // which is `None` for BOTH bf16 and the q4 default — the tier order must tell `<= 0` bf16 apart).
    // Fetch the requested tier subdir (q8/bf16) if not the shipped q4 default, then descend into it: a
    // pre-packed tier loads with `quant = None` (config sidecars authoritative); a legacy flat snapshot
    // keeps load-time quant (`quant` above).
    let tier_bits = request.resolved_quant_bits();
    crate::video_jobs::bernini::ensure_bernini_tier_present(api, settings, job, tier_bits).await?;
    // Image lane keeps the epic-10721 app-wide Q8 default on a no-explicit-pick (sc-10726); only the
    // video lane reverts to q4-first (sc-10859), so pass the image default order explicitly.
    let (weights_dir, quant) = crate::video_jobs::bernini::resolve_bernini_tier_dir_and_quant(
        settings,
        tier_bits,
        quant,
        crate::video_jobs::bernini::BERNINI_IMAGE_DEFAULT_TIER_ORDER,
    )?;
    let steps = resolve_steps(request, &model);
    let negative_prompt = resolve_negative_prompt(request, &model);
    let repo = model_repo(request, &model);
    let task = bernini_image_engine_task(&request.mode);

    // i2i (`edit_image`): resolve the source image into the engine's `Conditioning::Reference`. The
    // shared resolver applies caller framing before ViT/VAE encoding. The engine ignores reference
    // strength (planner-guided structural re-render, not a denoise-strength img2img). t2i has no
    // conditioning. The routing gate (`bernini_image_mlx_eligible`) already requires a `sourceAssetId`
    // for `edit_image`, so this is defense in depth.
    let conditioning = resolve_bernini_image_conditioning(request, settings, project_path)?;

    let raw_settings =
        bernini_image_raw_settings(request, &repo, steps, quant_bits, guidance, task);
    let count = request.count as usize;
    let seeds: Vec<i64> = (0..count)
        .map(|index| resolve_seed(request, index))
        .collect();
    let prompt = request.prompt.clone();
    let (width, height) = (request.width, request.height);

    let spec = load_spec(weights_dir, quant, Vec::new(), None);
    let (cancel, rx, blocking) = start_cached_gen_stream(
        job.id.clone(),
        engine_id,
        0,
        spec,
        format!("{engine_id} load failed"),
        move |generator, tx, cancel| {
            let facts_tx = tx.clone();
            drive_gen_items(tx, seeds, move |index, seed, preview, on_progress| {
                let (out_w, out_h, pixels, nag_report) = bernini_image_generate_one_with_memory(
                    generator,
                    &prompt,
                    negative_prompt.clone(),
                    width,
                    height,
                    seed,
                    steps,
                    guidance,
                    task,
                    conditioning.clone(),
                    nag.clone(),
                    // The MLX still lane has no shared memory evaluation (see
                    // `bernini_image_generate_one`), so both are honestly `None`.
                    None,
                    None,
                    preview,
                    &cancel,
                    on_progress,
                )?;
                send_bernini_nag_facts(&facts_tx, index, nag_report.as_ref());
                Ok(Some((seed, out_w, out_h, pixels)))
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
        BERNINI_IMAGE_ADAPTER,
        &raw_settings,
        count,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

// ---------------------------------------------------------------------------
// Candle (Windows/CUDA) Bernini still-image lane (sc-10996, epic 6562)
//
// The off-Mac sibling of `generate_bernini_image_stream` above: the full candle Bernini planner+renderer
// `Generator` (candle-gen-bernini, engine id `bernini`, `Modality::Video`) is reached via
// `crate::inference_runtime::load("bernini")` with `frames:1` + `video_mode:"t2i"|"i2i"` so it returns a SINGLE still —
// exactly the MLX shape, only the tensor backend + weights snapshot differ. Not `is_candle_engine` (the
// engine is video-modality), so it rides this dedicated stream rather than the generic
// `generate_candle_stream` txt2img lane. Shares the neutral harness (`load_spec` /
// `start_cached_gen_stream` / `drive_gen_items` / `bernini_image_generate_one` / `consume_gen_events`)
// and the backend-neutral resolvers (`resolve_steps` / `resolve_guidance` / `resolve_negative_prompt`)
// with the MLX path. GPU-val is BLOCKED on the converted `SceneWorks/bernini` weights (sc-11003,
// the 168 GB conversion, not yet published), so this delivers routing + lane wiring; a missing snapshot
// fails loud at load (never a silent stub).
// ---------------------------------------------------------------------------

/// Adapter id recorded on a real candle Bernini image asset — the `candle_<family>` sibling of the MLX
/// `mlx_bernini` label (parity with `candle_adapter_label`, though Bernini's bespoke stream passes it
/// directly rather than through that generic map).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) const CANDLE_BERNINI_IMAGE_ADAPTER: &str = "candle_bernini";

/// The turnkey candle Bernini snapshot repo (sc-11003): the converted full-Bernini tree (`transformer/`
/// `transformer_2/` `text_encoder/` `vae/` `tokenizer/` `mllm/` `connector/` `vit_decoder/`) the
/// `candle-gen-bernini` `load` reads. Distinct from the MLX `SceneWorks/bernini-mlx` turnkey (different
/// tensor layout). Published PUBLIC at `SceneWorks/bernini` with bf16/Q8/Q4 tiers (sc-11003).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
const CANDLE_BERNINI_REPO: &str = "SceneWorks/bernini";

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn bernini_adapter_resident_bytes(
    adapters: &[AdapterSpec],
    quant: Option<Quant>,
) -> WorkerResult<u64> {
    if quant.is_none() || adapters.is_empty() {
        // Dense experts fold adapter deltas into their existing weights.
        return Ok(0);
    }
    let expert_bytes = |expert| {
        let stack: Vec<_> = adapters
            .iter()
            .filter(|adapter| adapter.moe_expert.is_none_or(|target| target == expert))
            .cloned()
            .collect();
        gen_core::adapter_stack_resident_bytes(&stack, gen_core::AdapterResidencyMode::Additive)
            .ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "Bernini still image cannot determine the resident size of the requested adapter stack."
                        .to_owned(),
                )
            })
    };
    // Packed Bernini keeps both experts resident. An untargeted adapter is installed on both and is
    // therefore counted twice; expert-targeted stacks contribute once to their respective expert.
    Ok(expert_bytes(gen_core::MoeExpert::High)?
        .saturating_add(expert_bytes(gen_core::MoeExpert::Low)?))
}

/// True when this is a candle Bernini still-image job: the `bernini_image` id. Routed on the model id
/// alone (like the sdxl candle txt2img arm) — NOT weight-gated — so a missing snapshot fails loud at
/// load rather than silently stubbing, and the routing decision needs no staged 168 GB weights. Both
/// t2i and i2i (`edit_image`) route here; the stream enforces the i2i source (`sourceAssetId`).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn bernini_image_candle_available(request: &ImageRequest) -> bool {
    request.model == "bernini_image"
}

/// The candle Bernini quant-tier subfolders published under the turnkey `SceneWorks/bernini` root
/// (sc-11003): each holds a full component tree (`transformer/` `transformer_2/` `mllm/` `connector/`
/// `vit_decoder/` `vae/` …) at that precision. `bf16/` is the dense default; `q8/`/`q4/` are the
/// packed tiers (validated clean on sm_120, sc-11003). Mirrors the MLX `q4`/`q8`/`bf16` convention
/// ([`crate::video_jobs::bernini_tier_subdir`]).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
const CANDLE_BERNINI_TIERS: &[&str] = &["bf16", "q8", "q4"];

/// True when `dir` carries a Bernini component tree — sentinel = the `transformer/` subdir (the
/// converted renderer's first DiT expert; the `candle-gen-bernini` `load` validates the full set and
/// reports the precise gap). Used both for a tier subfolder (`<root>/bf16/transformer`) and a legacy
/// flat snapshot (`<root>/transformer`).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn candle_bernini_tree_present(dir: &Path) -> bool {
    dir.join("transformer").is_dir()
}

/// True when `root` is a usable candle Bernini snapshot: it either nests the published tier
/// subfolders (`bf16/`|`q8/`|`q4/` each with a `transformer/` tree) or is a legacy flat tree
/// (`transformer/` AT root). The env/managed sentinels accept either shape.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn candle_bernini_snapshot_ok(root: &Path) -> bool {
    candle_bernini_tree_present(root)
        || CANDLE_BERNINI_TIERS
            .iter()
            .any(|tier| candle_bernini_tree_present(&root.join(tier)))
}

/// Resolve the candle Bernini snapshot ROOT: `SCENEWORKS_CANDLE_BERNINI_DIR` override → app-managed
/// `<data>/models/candle/bernini` → the turnkey `SceneWorks/bernini` HF snapshot. Sentinel =
/// [`candle_bernini_snapshot_ok`] (a `transformer/` tree at root OR under a `bf16/`|`q8/`|`q4/` tier
/// subfolder — the published layout, sc-11003). Errors loudly when absent — like the candle SCAIL-2 /
/// Wan-VACE resolvers, a missing checkpoint surfaces a clear re-download error instead of degrading to
/// a stub. The candle sibling of the MLX `resolve_bernini_model_dir` (video_jobs.rs). Callers descend
/// into the requested quant tier via [`resolve_candle_bernini_tier_dir_and_quant`].
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn resolve_candle_bernini_model_dir(settings: &Settings) -> WorkerResult<PathBuf> {
    if let Ok(dir) = std::env::var("SCENEWORKS_CANDLE_BERNINI_DIR") {
        let path = PathBuf::from(dir.trim());
        if candle_bernini_snapshot_ok(&path) {
            return Ok(path);
        }
    }
    let managed = settings
        .data_dir
        .join("models")
        .join("candle")
        .join("bernini");
    if candle_bernini_snapshot_ok(&managed) {
        return Ok(managed);
    }
    if let Some(dir) = huggingface_snapshot_dir(&settings.data_dir, CANDLE_BERNINI_REPO) {
        return Ok(dir);
    }
    Err(WorkerError::InvalidPayload(format!(
        "bernini (candle): no weights found. Download the turnkey {CANDLE_BERNINI_REPO} snapshot via \
         the Model Manager, set $SCENEWORKS_CANDLE_BERNINI_DIR, or place a converted full-Bernini \
         snapshot (bf16/|q8/|q4/ tier subfolders — or a flat tree — each with transformer/ + \
         transformer_2/ + text_encoder/ + vae/ + tokenizer/ + mllm/ + connector/ + vit_decoder/) at {}.",
        managed.display(),
    )))
}

/// The candle Bernini tier search order for a request's `mlxQuantize` bits — preferred tier first,
/// then the always-present fallbacks so a partial repo still loads (mirrors
/// [`crate::video_jobs::bernini_tier_order`]). The candle DEFAULT is **bf16 dense** (no explicit pick
/// ⇒ `bf16`), NOT the MLX q4-first default: off-Mac the box has ample VRAM and the dense path is the
/// validated baseline, so a packed tier is strictly opt-in (`mlxQuantize:4`|`:8`). `<= 0` also pins
/// bf16.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) fn candle_bernini_tier_order(bits: Option<i64>) -> &'static [&'static str] {
    match crate::payload::tier_for_bits(bits, "bf16") {
        "bf16" => &["bf16", "q8", "q4"],
        "q4" => &["q4", "q8", "bf16"],
        _ => &["q8", "q4", "bf16"],
    }
}

/// The load-time [`Quant`] a resolved candle Bernini tier subfolder loads at: `q4/` ⇒ [`Quant::Q4`],
/// `q8/` ⇒ [`Quant::Q8`], `bf16/` ⇒ `None` (dense). Passed to [`load_spec`] so the packed tiers
/// (validated clean on sm_120, sc-11003) build packed while the default stays dense.
#[cfg(any(
    all(test, target_os = "macos"),
    all(not(target_os = "macos"), feature = "backend-candle")
))]
pub(super) fn candle_bernini_tier_quant(tier: &str) -> Option<Quant> {
    match tier {
        "q4" => Some(Quant::Q4),
        "q8" => Some(Quant::Q8),
        _ => None,
    }
}

/// The manifest/evidence TIER KEY for a resolved candle Bernini load quant — the inverse of
/// [`candle_bernini_tier_quant`] over the three published tiers. The shared memory evaluator
/// (`candle_memory_strategy::evaluate_shared_image`) is keyed by this string, and
/// `candle_memory_strategy::numeric_tier` recognizes exactly `"bf16" | "q8" | "q4"`; a legacy flat
/// snapshot resolves to quant `None`, which is dense — i.e. `bf16` — so this total mapping covers
/// every value [`resolve_candle_bernini_tier_dir_and_quant`] can return.
#[cfg(any(
    all(test, target_os = "macos"),
    all(not(target_os = "macos"), feature = "backend-candle")
))]
fn candle_bernini_tier_key(quant: Option<Quant>) -> &'static str {
    match quant {
        Some(Quant::Q4) => "q4",
        Some(Quant::Q8) => "q8",
        _ => "bf16",
    }
}

/// The reference count the candle Bernini STILL route carries for an engine task string. The pinned
/// `candle-gen-bernini` `route_ok` still arm requires EXACTLY 0 references for its "text_to_image"
/// mode key and EXACTLY 1 for "edit" — so `i2i` (which seeds the single `Conditioning::Reference`)
/// is 1 and `t2i` is 0. Never a worker guess: it is the same `task` string the request is built
/// with, so the declared coordinate and the engine's own gate cannot drift apart.
#[cfg(any(
    all(test, target_os = "macos"),
    all(not(target_os = "macos"), feature = "backend-candle")
))]
fn candle_bernini_still_reference_count(task: &str) -> u32 {
    u32::from(task == "i2i")
}

/// Resolve the candle Bernini `(weights_dir, load-time quant)` for a generation: descend the resolved
/// snapshot root into the requested quant-tier subfolder (`bf16/`|`q8/`|`q4/`, sc-11003) and pair it
/// with the matching load quant. The published `SceneWorks/bernini` layout nests each tier's component
/// tree under a tier subdir, so the dense/default path loads `bf16/` (quant `None`) and an explicit
/// Q4/Q8 pick loads `q4/`|`q8/` with [`Quant::Q4`]/[`Quant::Q8`]. Falls back through the smaller
/// complete tiers so a partial repo still loads, then to `root` itself when it is a legacy flat tree
/// (`transformer/` AT root, dense). Errors loud when neither a tier subfolder nor the root carries a
/// `transformer/` tree (defense in depth — the root resolver already gates on the same sentinel).
/// Shared by the still ([`generate_candle_bernini_image_stream`]) and video
/// ([`crate::video_jobs::generate_candle_bernini`]) lanes so both load the same tier.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) fn resolve_candle_bernini_tier_dir_and_quant(
    settings: &Settings,
    bits: Option<i64>,
) -> WorkerResult<(PathBuf, Option<Quant>)> {
    let root = resolve_candle_bernini_model_dir(settings)?;
    for tier in candle_bernini_tier_order(bits) {
        let dir = root.join(tier);
        if candle_bernini_tree_present(&dir) {
            return Ok((dir, candle_bernini_tier_quant(tier)));
        }
    }
    // Legacy flat snapshot: the component tree sits directly at the root (dense, no tier subdirs).
    if candle_bernini_tree_present(&root) {
        return Ok((root, None));
    }
    Err(WorkerError::InvalidPayload(format!(
        "bernini (candle): the resolved snapshot at {} has no tier subfolder (bf16/|q8/|q4/) with a \
         transformer/ tree, nor a flat transformer/ at root. Re-download the turnkey \
         {CANDLE_BERNINI_REPO} snapshot via the Model Manager.",
        root.display(),
    )))
}

/// Real candle Bernini still-image generation (sc-10996, epic 6562): the off-Mac sibling of
/// [`generate_bernini_image_stream`]. Loads the full candle planner+renderer once from the selected
/// published `SceneWorks/bernini` tier, then one image per seed: t2i from the prompt alone, or i2i
/// conditioned on the `sourceAssetId` source (the engine ViT/VAE-encodes it at native resolution, no
/// worker-side fit). Forces `frames:1` + the engine task string so the video-modality engine returns a
/// single still. The candle descriptor advertises LoRA/LoKr, and the resolved request adapter stack is
/// installed through the generator load spec.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
pub(super) async fn generate_candle_bernini_image_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    _device_backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    // Join the MODEL_TABLE `bernini_image` row with the linked candle `bernini` descriptor (the same
    // backend-neutral resolver the MLX path + `generate_candle_stream` use). `None` means the candle
    // provider crate wasn't linked/registered — fail loud rather than silently stubbing.
    let model = mlx_model(&request.model).ok_or_else(|| {
        WorkerError::Engine(format!(
            "candle backend not linked for model {} (no registered generator)",
            request.model
        ))
    })?;
    let engine_id = model.engine_id();
    // Report the descriptor's tensor backend ("candle") on the streamed events (parity with
    // `generate_candle_stream`), so the worker log + the UI architecture pill attribute the run to Candle.
    let backend = if model.backend().is_empty() {
        "candle"
    } else {
        model.backend()
    };
    let steps = resolve_steps(request, &model);
    // Standard guidance family: `guidance` carries the CFG scale (engine `omega_txt`); the negative
    // prompt is forwarded (the descriptor advertises both). No true-CFG.
    let guidance = resolve_guidance(request, &model);
    // SW-7523: `advanced.nag` resolved against the model's declared capability at the guidance this
    // lane sends, before any load; CFG left on, or a model without NAG, is the shared policy's typed
    // refusal. The engine re-validates against its own route capability.
    let nag = super::lane_controls::resolve_declared_lane_nag(request, guidance)?;
    // The active NAG's guided working set above the NAG-off peak, priced from the declared
    // capability (an i2i edit packs its source reference) and charged once below; 0 when NAG is off.
    let nag_workspace_bytes = crate::execution_planner::request_nag_workspace_bytes(
        request,
        request.width,
        request.height,
        1,
    );
    let negative_prompt = resolve_negative_prompt(request, &model);
    let repo = model_repo(request, &model);
    let task = bernini_image_engine_task(&request.mode);
    // Requested tier bits (advanced `mlxQuantize`): selects WHICH published tier subfolder
    // (`bf16/`|`q8/`|`q4/`) the candle lane loads and the matching load-time quant (sc-11003). No
    // explicit pick ⇒ bf16 dense (the off-Mac validated baseline); `mlxQuantize:4`|`:8` opt into the
    // packed tiers (validated clean on sm_120, sc-11003).
    let tier_bits = request.resolved_quant_bits();
    let (weights_dir, quant) = resolve_candle_bernini_tier_dir_and_quant(settings, tier_bits)?;
    // sc-20799: the evidence/manifest axes the shared evaluator is keyed by. `tier_key` names the
    // tier the disk-probing resolver ACTUALLY landed on (via its load quant), not a manifest
    // re-derivation of what was requested — the same rule base.rs follows.
    let tier_key = candle_bernini_tier_key(quant);
    // `MemoryRouteMode::from_request` accepts this lane's two spellings ("image_generation" and
    // "text_to_image" both map to TextToImage, "edit_image" to EditImage), and
    // `candle_memory_strategy::request_mode` binds them to `MemoryMode::TextToImage` /
    // `MemoryMode::Edit`, whose keys are the "text_to_image" / "edit" the engine's still `route_ok`
    // matches. `candle_base_memory_request_mode` is base.rs's per-provider canonicalization; it is
    // the identity for `bernini`, and calling it keeps this lane on the shared rule.
    let shared_admission_mode = candle_base_memory_request_mode(engine_id, &request.mode);
    let reference_count = candle_bernini_still_reference_count(task);
    let adapters = resolve_adapters(request, settings)?;
    let adapter_resident_bytes = bernini_adapter_resident_bytes(&adapters, quant)?;
    let exact_replay_pin = request.exact_replay_memory_pin();
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "candle",
        tier_key,
        request.width,
        request.height,
        request.execution_batch(),
        reference_count,
        adapter_resident_bytes.saturating_add(nag_workspace_bytes),
        shared_admission_mode,
        exact_replay_pin.is_some(),
    );
    // Bernini still-image tiers have not been CUDA-calibrated. Keep the exact load-time weight and
    // independently resident packed-adapter floor live until the catalog gains measured tier rows;
    // an active NAG's workspace rides the same floor, since the shared evaluator below declines
    // this lane until measured rows exist.
    if let Some(warning) = admit_candle_base_floor_with_resident_overlay(
        &request.model,
        "Bernini still image",
        settings,
        &[weights_dir.as_path()],
        adapter_resident_bytes.saturating_add(nag_workspace_bytes),
        cell_minimum.as_ref(),
        exact_replay_pin.as_ref(),
    )
    .await?
    {
        crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
    }
    let offload_policy = gen_core::OffloadPolicy::Resident;

    // i2i (`edit_image`): resolve the source image into the engine's `Conditioning::Reference` (the
    // shared resolver applies caller framing before ViT/VAE encoding; reference strength is ignored
    // for this planner-guided structural re-render). t2i has no conditioning. The routing gate
    // (`bernini_image_edit_candle_eligible`) already requires a `sourceAssetId` for `edit_image`, so
    // this is defense in depth. Mirrors the MLX path exactly.
    let conditioning = resolve_bernini_image_conditioning(request, settings, project_path)?;

    let raw_settings = bernini_image_raw_settings(request, &repo, steps, tier_bits, guidance, task);
    let count = request.count as usize;
    let seeds: Vec<i64> = (0..count)
        .map(|index| resolve_seed(request, index))
        .collect();
    let prompt = request.prompt.clone();
    let (width, height) = (request.width, request.height);

    // Load the resolved tier subfolder at its matching quant: `bf16/` dense (quant `None`), or the
    // packed `q4/`|`q8/` tree with `Quant::Q4`|`Quant::Q8` (sc-11003).
    //
    // sc-20799: `with_resolved_route` is REQUIRED, not decorative. Both declaration lookups in
    // `memory_route_registry` compare `spec.resolved_route` against the manifest entry's `id`
    // (`evaluate_declared_candle_load_shape_for_request_with` and
    // `declared_candle_request_strategy_contract_with` both REFUSE on a mismatch), and this lane's
    // manifest id is `bernini_image` while the engine/provider id is `bernini`.
    let adapter_count = adapters.len();
    let mut strategy_spec = load_spec(weights_dir, quant, adapters, None)
        .with_offload_policy(offload_policy)
        .with_resolved_route(request.model.clone());
    // Mirrors base.rs's generic candle stream. For this provider it is a no-op today: the
    // `bernini_image` candle declaration has no `bounded_transformer_residency` rung, so
    // `has_relevant_btr_declaration` is `Ok(false)` and the spec is returned untouched, and the
    // registry rule for `bernini` sets `legacy_shaping: false`, so `apply_registered_load_shape`
    // also returns it untouched. Keeping the call means a future BTR declaration shapes this lane
    // exactly as it shapes every other one instead of silently skipping it.
    strategy_spec = apply_declared_candle_image_load_shape(
        engine_id,
        Some(tier_key),
        shared_admission_mode,
        &request.model_manifest_entry,
        strategy_spec,
        // No sequential selection on this lane: the engine declares StagedResidency Missing and the
        // registry rule sets `requires_sequential_selection: false`.
        false,
    );

    // Live device budget, mirroring base.rs: bypass the 1s `nvidia-smi` heartbeat cache (SW-7060)
    // because `admit_candle_base_floor_with_resident_overlay` above may have evicted the resident
    // generator and cleared `reclaimable_pool_gb` to `0`, then credit any still-resident pool and
    // cap to the configured CUDA ceiling.
    let raw_budget = crate::admission::budget::probe_candle_vram_budget_fresh(&settings.gpu_id)
        .await
        .ok();
    let reclaimable_gb = crate::vram_gate::reclaimable_pool_gb(&settings.gpu_id);
    let budget =
        raw_budget.map(|budget| crate::vram_gate::with_reclaimable(budget, reclaimable_gb));
    // The same manifest-curve pricing base.rs uses for every non-receipt-priced provider. Bernini is
    // NOT receipt-priced (`candle_memory_strategy::is_receipt_priced`), so the resident estimate is
    // the manifest row plus the independently resident packed-adapter bytes, and those same bytes
    // are passed again as the runtime overlay — exactly base.rs's non-receipt-priced recipe.
    //
    // ⚠️ Today this is `None`: the `bernini_image` manifest `candle` block declares a memory-strategy
    // contract but carries NO `vramGbByTier` and NO `minMemoryGb`, and the Windows/CUDA real-weight
    // campaign that would mint them does not exist yet (the declaration's own comment says so). A
    // `None` predicted peak makes `evaluate_shared_image` return `Ok(None)` — an explicit,
    // logged decline, NOT a swallowed error and NOT a fabricated floor. The lane then renders on the
    // established on-disk floor gate below, and lights up on its own the day a measured row lands.
    let predicted_peak_gb = crate::vram_gate::predicted_peak_gb_with_adapter_bytes(
        &request.model_manifest_entry,
        tier_key,
        adapter_resident_bytes,
    );
    let memory_evaluation =
        crate::candle_memory_strategy::evaluate_shared_image_priced_with_resources_and_pag_and_minimum(
            engine_id,
            &request.model,
            &strategy_spec,
            candle_certified_load_spec(
                engine_id,
                settings,
                &strategy_spec,
                &request.model_manifest_entry,
                tier_key,
            ),
            &request.model_manifest_entry,
            tier_key,
            shared_admission_mode,
            // The still route accepts an absent overlay or exactly "lora"; the declaration's two
            // overlay-bearing rows are keyed on the same spelling.
            (adapter_count > 0).then_some("lora"),
            gen_core::MemoryGeometry {
                width,
                height,
                // A Bernini still is one frame of one image; `route_ok` requires exactly this.
                batch: 1,
                frames: 1,
                reference_count,
            },
            reference_count > 0,
            // This lane has no PiD, no hires-fix second pass, and no phase plan — there is nothing to
            // derive these from, so they are honest constants rather than invented values.
            false,
            false,
            false,
            budget,
            raw_budget.map_or(0.0, crate::vram_gate::ladder_reserve_gb),
            predicted_peak_gb,
            adapter_resident_bytes,
            if reclaimable_gb > 0.0 {
                gen_core::MemoryCacheState::Warm
            } else {
                gen_core::MemoryCacheState::Cold
            },
            None,
            None,
            // The request workspace slot: this lane runs no PAG, so it carries only the NAG workspace.
            nag_workspace_bytes,
            None,
            cell_minimum.as_ref(),
        )?;
    if memory_evaluation.is_none() {
        tracing::info!(
            model = %request.model,
            engine = engine_id,
            tier = tier_key,
            mode = shared_admission_mode,
            has_predicted_peak = predicted_peak_gb.is_some(),
            has_budget = budget.is_some(),
            "candle bernini still: the shared memory-strategy evaluator declined this request; \
             rendering on the on-disk weights floor admission only (sc-20799)"
        );
    }
    let generation_memory = memory_evaluation
        .as_ref()
        .and_then(|evaluation| evaluation.memory);
    let memory_strategy_context = memory_evaluation
        .and_then(|evaluation| optimized_shared_memory_context(engine_id, evaluation.context));

    let spec = strategy_spec;
    let (cancel, rx, blocking) = start_cached_gen_stream(
        job.id.clone(),
        engine_id,
        0,
        spec,
        format!("{engine_id} load failed"),
        move |generator, tx, cancel| {
            let facts_tx = tx.clone();
            drive_gen_items(tx, seeds, move |index, seed, preview, on_progress| {
                let (out_w, out_h, pixels, nag_report) = bernini_image_generate_one_with_memory(
                    generator,
                    &prompt,
                    negative_prompt.clone(),
                    width,
                    height,
                    seed,
                    steps,
                    guidance,
                    task,
                    conditioning.clone(),
                    nag.clone(),
                    generation_memory,
                    memory_strategy_context.as_ref(),
                    preview,
                    &cancel,
                    on_progress,
                )?;
                send_bernini_nag_facts(&facts_tx, index, nag_report.as_ref());
                Ok(Some((seed, out_w, out_h, pixels)))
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
        CANDLE_BERNINI_IMAGE_ADAPTER,
        &raw_settings,
        count,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

// ---------------------------------------------------------------------------
// sc-20799: the two pure axes the Candle Bernini still lane hands the shared memory evaluator.
// Host-runnable (macOS) even though the lane itself is `not(macos) + backend-candle`, because the
// axes are pure string/quant mappings. Everything asserted here is copied from the pinned
// `candle-gen-bernini` contract at ebcdc7da79612d19dfe1dbc748c55a9ffe8336e6.
// ---------------------------------------------------------------------------
#[cfg(all(test, target_os = "macos"))]
mod candle_bernini_memory_axis_tests {
    use super::*;

    /// `candle_bernini_tier_key` is the exact inverse of `candle_bernini_tier_quant` over the three
    /// published tier subdirs, so the tier the disk probe LANDED on is the tier key the evaluator
    /// (and any later calibration row) is looked up by.
    #[test]
    fn tier_key_round_trips_every_published_tier() {
        for tier in ["bf16", "q8", "q4"] {
            assert_eq!(
                candle_bernini_tier_key(candle_bernini_tier_quant(tier)),
                tier,
                "candle Bernini tier {tier} must round-trip through its load quant"
            );
        }
    }

    /// A legacy flat snapshot resolves to quant `None`, which is the dense tree — `bf16`, never a
    /// packed key. `resolve_candle_bernini_tier_dir_and_quant` returns exactly that for a flat root.
    #[test]
    fn dense_load_quant_keys_bf16() {
        assert_eq!(candle_bernini_tier_key(None), "bf16");
    }

    /// The pinned `route_ok` still arm requires EXACTLY 1 reference for its "edit" mode key and
    /// EXACTLY 0 for "text_to_image". The lane derives both from the same `task` string it builds
    /// the engine request with, so the declared coordinate cannot drift from the conditioning.
    #[test]
    fn still_reference_count_matches_the_engine_route_gate() {
        assert_eq!(
            candle_bernini_still_reference_count(bernini_image_engine_task("edit_image")),
            1,
            "an i2i still seeds exactly one Conditioning::Reference"
        );
        assert_eq!(
            candle_bernini_still_reference_count(bernini_image_engine_task("image_generation")),
            0,
            "a t2i still carries no reference"
        );
        assert_eq!(
            candle_bernini_still_reference_count(bernini_image_engine_task("text_to_image")),
            0,
            "the text_to_image spelling is the same referenceless still as image_generation"
        );
    }

    /// Every request-mode spelling this lane can hand `evaluate_shared_image` must be one
    /// `MemoryRouteMode::from_request` accepts, and must land on the coordinate the `bernini_image`
    /// manifest declaration and the `bernini` registry rule actually declare. A spelling it rejects
    /// makes the evaluator return `Ok(None)` silently.
    #[test]
    fn lane_request_modes_map_to_the_declared_route_coordinates() {
        use crate::memory_route_registry::MemoryRouteMode;
        assert_eq!(
            MemoryRouteMode::from_request("image_generation"),
            Some(MemoryRouteMode::TextToImage)
        );
        assert_eq!(
            MemoryRouteMode::from_request("text_to_image"),
            Some(MemoryRouteMode::TextToImage)
        );
        assert_eq!(
            MemoryRouteMode::from_request("edit_image"),
            Some(MemoryRouteMode::EditImage)
        );
    }
}
