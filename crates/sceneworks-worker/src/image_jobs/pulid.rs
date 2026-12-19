use super::artifact_resolution::resolved_mlx_artifact_tier;
use super::artifact_resolution::standard_tier_dir_for_repo;
use super::conditioning::load_reference_image;
use super::conditioning::non_empty;
use super::conditioning::stage_likeness;
use super::events::consume_gen_events;
use super::instantid::ensure_instantid_file;
use super::instantid::INSTANTID_ARCFACE_FILE;
use super::instantid::INSTANTID_MLX_REPO;
use super::instantid::INSTANTID_SCRFD_FILE;
use super::load_policy::release_declared_sequential_for_request;
use super::load_spec::load_spec;
use super::quantization::reconcile_resolved_tier_quant;
use super::quantization::resolve_quant;
use super::resolve_seed;
use super::sampling::curated_image_menu;
use super::sampling::normalize_sampling_knob;
use super::sampling::read_resolved_image_sampling_knobs;
use super::sampling::resolved_option_or_manifest_f32;
use super::sampling::resolved_option_or_manifest_u32;
use super::stream::drive_gen_items_scored;
use super::stream::start_cached_gen_stream_with_request_state_using_prepared;
use super::uses_standard_tier_layout;
use super::CancelFlag;
use super::Conditioning;
use super::GenerationRequest;
use super::IdentityWeights;
use super::Image;
use super::ImagePlan;
use super::ImageRequest;
use super::LoadSpec;
use super::WeightsSource;
use crate::huggingface_snapshot_dir;
use crate::resolve_app_managed_model_dir;
use crate::ApiClient;
use crate::DownloadContext;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;
// ---------------------------------------------------------------------------
// PuLID-FLUX native face-identity character image (macOS, sc-3344 / epic 3069):
// the `pulid_flux_dev` SceneWorks target on the native `mlx-gen-pulid` engine,
// retiring the torch `_vendor/pulid_flux` + `PuLIDFluxAdapter`.
//
// Unlike InstantID (a bespoke provider), PuLID-FLUX is an inventory-registered
// `Generator` (engine id `pulid_flux`), so this rides the SAME cached registry
// path as the base MLX families (`start_cached_gen_stream` → `crate::inference_runtime::load`).
// What's bespoke is only the request mapping (a reference face → an
// id-embedding via `Conditioning::Reference`, plus the PuLID-specific
// `idWeight` / `timestepToStartCfg` knobs) and the weight provisioning: the
// worker resolves the PuLID adapter + EVA tower + native face stack from its
// cache and threads them onto the engine's typed `LoadSpec::identity`
// {encoder, eva, face_dir} sub-slots (sc-8827 / F-025 — no process-global
// `PULID_*` env mutation on the multithreaded runtime). As of sc-13664 the
// `pulid_flux` loader REQUIRES those three identity sub-slots (no `PULID_*`
// env / HF-cache fallback), so the worker's cache paths ARE the provisioning
// path; each repo is pinned via `ensure_instantid_file` → `instantid_revision`.
// ---------------------------------------------------------------------------

/// SceneWorks model id for native PuLID-FLUX (FLUX.1-dev backbone + PuLID injection).
const PULID_MODEL: &str = "pulid_flux_dev";

/// Pure production-routing seam for callers that must distinguish PuLID's identity-conditioned
/// request/load path from the generic `MODEL_TABLE` image path.
pub(crate) fn is_pulid_flux_model(model: &str) -> bool {
    model == PULID_MODEL
}
/// The mlx-gen registry id the worker loads through `crate::inference_runtime::load`.
const PULID_ENGINE_ID: &str = "pulid_flux";
/// FLUX.1-dev backbone repo for the MLX path (sc-9947): the SAME ungated `SceneWorks/flux1-dev-mlx`
/// quant-matrix turnkey the base `flux_dev` built-in consumes — self-contained q4/q8/bf16 tier subdirs,
/// packed-detected by `runtime_macos::providers::flux::load_flux1` (which `mlx-gen-pulid` delegates the backbone to). This
/// de-gates PuLID on macOS (no HF token / license-accept, the sc-8669 `flux_dev` precedent) and drops the
/// install-time convert peak (the packed tier loads directly). The candle (Windows/Linux) lane keeps the
/// upstream gated dense BFL layout via its own `PULID_CANDLE_FLUX_REPO` const — its packed consumption is a
/// separate epic-9083 slice — so this const is the MLX-only lever, NOT a shared manifest `repo` (which both
/// resolvers would read).
const PULID_FLUX_REPO: &str = "SceneWorks/flux1-dev-mlx";
/// The PuLID-FLUX adapter checkpoint (IDFormer + PerceiverAttention CA blocks). Public repo,
/// downloaded directly (the torch path used the same `guozinan/PuLID` / `v0.9.1` weight).
pub(super) const PULID_ADAPTER_REPO: &str = "guozinan/PuLID";
pub(super) const PULID_ADAPTER_FILE: &str = "pulid_flux_v0.9.1.safetensors";
/// Converted-weights bundle (download-on-first-use): the EVA02-CLIP-L-336 tower
/// (`tools/convert_eva_clip.py`) + the BiSeNet face-parsing net (`bisenet_parsing.safetensors`)
/// the native face stack needs for `face_features_image`. Public repo, mirroring the
/// `SceneWorks/instantid-mlx` upload InstantID uses (sc-3633 / sc-3707).
///
/// PROVISIONING NOTE (sc-3344 / sc-5045): this repo holds the two converted safetensors named
/// below — `eva02_clip_l_336.safetensors` (f16, from `tools/convert_eva_clip.py`) +
/// `bisenet_parsing.safetensors`. PUBLISHED (sc-5045) + validated end-to-end (fresh HF download →
/// worker-path ArcFace identity 0.6815). The `SCENEWORKS_PULID_WEIGHTS` / explicit-env overrides
/// below still let an operator (or the parity gate) point at a pre-staged dir.
pub(super) const PULID_MLX_REPO: &str = "SceneWorks/pulid-flux-mlx";
pub(super) const PULID_EVA_FILE: &str = "eva02_clip_l_336.safetensors";
pub(super) const PULID_BISENET_FILE: &str = "bisenet_parsing.safetensors";

/// Torch-parity defaults (the `pulid_flux_dev` MODEL_TARGETS + the sc-2012 "photoreal" preset):
/// 30 steps at guidance 4.0, id_weight 1.0, timestep_to_start_cfg 4.
const PULID_DEFAULT_STEPS: u32 = 30;
const PULID_DEFAULT_GUIDANCE: f32 = 4.0;
const PULID_DEFAULT_ID_WEIGHT: f32 = 1.0;
const PULID_DEFAULT_TIMESTEP_TO_START_CFG: u32 = 4;
/// T5 sequence length the torch path used; recorded for telemetry parity (the native FLUX
/// backbone owns its own T5 length — this is not a request knob).
const PULID_MAX_SEQUENCE_LENGTH: u32 = 128;
/// The adapter label recorded on every PuLID-FLUX asset (parity with the torch `pulidFlux`
/// recipe; mirrors `mlx_instantid` for the InstantID path).
pub(super) const PULID_ADAPTER_LABEL: &str = "mlx_pulid_flux";

/// Resolve the FLUX.1-dev backbone snapshot for PuLID-FLUX: an explicit `modelPath` dir wins (a
/// pre-staged complete FLUX dir — used as-is, never tier-resolved), else the HF cache snapshot for the
/// manifest `repo` (default `SceneWorks/flux1-dev-mlx`, sc-9947). For the quant-matrix turnkey that root
/// holds `q4/`/`q8/`/`bf16/` tier subdirs, so pick the SELECTED tier via `standard_tier_subdir` — the SAME
/// resolver the base `flux_dev` MLX lane uses — exactly as `runtime_macos::providers::flux::load_flux1` (which
/// `mlx-gen-pulid` delegates the backbone to) packed-loads it. `None` means the base is not present, so the
/// job is not MLX-runnable. Mirrors `resolve_instantid_sdxl_base` + `base::snapshot_dir_for_request`.
fn resolve_pulid_flux_base(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PathBuf>> {
    if let Some(path) = super::artifact_resolution::model_path_override(request) {
        return resolve_app_managed_model_dir(settings, &path, "PuLID-FLUX modelPath").map(Some);
    }
    let repo = crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .unwrap_or(PULID_FLUX_REPO);
    let root = huggingface_snapshot_dir(&settings.data_dir, repo);
    // Quant-matrix turnkey (sc-9947): descend into the selected q4/q8/bf16 tier subdir. A non-turnkey
    // `repo`/root (no tier subdirs) falls through to the root untouched inside `standard_tier_subdir`.
    Ok(if uses_standard_tier_layout(request) {
        standard_tier_dir_for_repo(settings, request, repo, root)
    } else {
        root
    })
}

/// True when this is a native-MLX-eligible PuLID-FLUX job: the production model in
/// `character_image` mode with a reference face whose FLUX.1-dev base resolves locally. Mirrors
/// `jobs_store::pulid_flux_mlx_eligible` so the router and worker agree (and mirrors the shape of
/// `instantid_available`). PuLID-FLUX is text-to-image-with-a-face only — no `edit_image`.
pub(super) fn pulid_flux_available(
    request: &ImageRequest,
    settings: &Settings,
    execution: Option<&super::conditioning::ResolvedImageExecution>,
) -> bool {
    is_pulid_flux_model(&request.model)
        && request.mode == "character_image"
        && non_empty(&request.reference_asset_id)
        && execution.map_or_else(
            || matches!(resolve_pulid_flux_base(request, settings), Ok(Some(_))),
            |execution| {
                execution.specialized_base_weights_available(settings, resolve_pulid_flux_base)
            },
        )
}

/// Resolve PuLID denoise steps: `advanced.steps` (clamped 1..=80) → manifest `steps` → 30.
fn pulid_steps(request: &ImageRequest) -> u32 {
    resolved_option_or_manifest_u32(request, "steps", PULID_DEFAULT_STEPS, 1..=80)
}

/// Resolve PuLID guidance: `advanced.guidanceScale` → manifest `guidanceScale` → 4.0 (the FLUX.1-dev
/// guidance-distilled CFG; the engine's fake-CFG single forward consumes it).
fn pulid_guidance(request: &ImageRequest) -> f32 {
    resolved_option_or_manifest_f32(request, "guidanceScale", PULID_DEFAULT_GUIDANCE, 0.0..=30.0)
}

/// The PuLID identity-strength knob → the reference conditioning's `strength` (the engine reads
/// it as `id_weight`). Torch clamp band 0.0–3.0 (the upstream gradio slider), default 1.0.
fn pulid_id_weight(request: &ImageRequest) -> f32 {
    super::sampling::resolved_f32_clamped(request, "idWeight", PULID_DEFAULT_ID_WEIGHT, 0.0..=3.0)
}

/// `timestep_to_start_cfg` (higher = identity injected later = more editable / weaker identity).
/// Torch clamp 0..=20, default 4 ("photoreal"). NOTE: this gates the engine's real-CFG branch,
/// which the production path does NOT engage (fake-CFG, `true_cfg=1.0`), so it is currently a
/// no-op on output — but it is forwarded + recorded for parity and forward-compat with the
/// real-CFG path (sc-3075).
fn pulid_timestep_to_start_cfg(request: &ImageRequest) -> u32 {
    super::sampling::resolved_u32_clamped(
        request,
        "timestepToStartCfg",
        PULID_DEFAULT_TIMESTEP_TO_START_CFG,
        0..=20,
    )
}

/// The resolved engine weight inputs: the three files/dirs the engine reads from its env-var seam.
pub(super) struct PulidWeights {
    /// `pulid_flux_v0.9.1.safetensors` (the IDFormer + PerceiverAttention CA blocks).
    pub(super) adapter: PathBuf,
    /// The converted EVA02-CLIP-L-336 safetensors.
    pub(super) eva: PathBuf,
    /// A dir holding `scrfd_10g.safetensors` + `arcface_iresnet100.safetensors` +
    /// `bisenet_parsing.safetensors` (the native face stack `mlx-gen-face` loads).
    pub(super) face_dir: PathBuf,
}

/// An operator-/parity-gate-supplied weight preset: if all three engine env vars are ALREADY set
/// and exist, the worker passes them through unchanged (no cache provisioning). This is the
/// pre-staged-weights escape hatch used by the e2e parity gate and lower-level validation, and it
/// keeps the worker functional before the `SceneWorks/pulid-flux-mlx` HF upload lands.
fn pulid_weights_env_preset() -> Option<PulidWeights> {
    let adapter = PathBuf::from(std::env::var_os("PULID_FLUX_WEIGHTS")?);
    let eva = PathBuf::from(std::env::var_os("PULID_EVA_WEIGHTS")?);
    let face_dir = PathBuf::from(std::env::var_os("PULID_FACE_WEIGHTS_DIR")?);
    (adapter.exists() && eva.exists() && face_dir.is_dir()).then_some(PulidWeights {
        adapter,
        eva,
        face_dir,
    })
}

/// Build the engine's identity-weight seam from the resolved cache paths (sc-8827). The `pulid_flux`
/// loader reads the PuLID adapter + EVA tower + native face stack from `LoadSpec::identity`, so the
/// worker threads the paths through the spec instead of mutating the process-global `PULID_*` env vars
/// at job time on the multithreaded tokio runtime (the old `set_var`/`remove_var` seam was unsound —
/// F-025). The paths travel with the `LoadSpec` into the spawned load task, no env involved.
pub(super) fn pulid_identity_weights(weights: &PulidWeights) -> IdentityWeights {
    IdentityWeights {
        encoder: Some(WeightsSource::File(weights.adapter.clone())),
        eva: Some(WeightsSource::File(weights.eva.clone())),
        face_dir: Some(WeightsSource::Dir(weights.face_dir.clone())),
    }
}

/// Resolve all PuLID-FLUX engine weight inputs, downloading the converted bundle + the PuLID
/// adapter + the shared face stack on first use into ONE bundle dir (so it doubles as the engine's
/// `PULID_FACE_WEIGHTS_DIR`). Resolution order: a fully-set env preset → a `SCENEWORKS_PULID_WEIGHTS`
/// pre-staged dir → the app cache (`cache/pulid-flux-mlx`, downloading missing files). The face
/// detector + ArcFace embedder are the SAME converted files InstantID ships (reused from
/// `SceneWorks/instantid-mlx`); only EVA + BiSeNet + the PuLID adapter are PuLID-specific.
async fn ensure_pulid_weights(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<PulidWeights> {
    if let Some(preset) = pulid_weights_env_preset() {
        return Ok(preset);
    }
    let client = crate::downloads::streaming_download_client();
    let context = DownloadContext {
        api,
        client: &client,
        settings,
        job_id: &job.id,
        cancel_message: "PuLID-FLUX generation canceled while fetching weights.",
        fresh_download: false,
    };
    // One bundle dir holds every loose file (it IS the engine's PULID_FACE_WEIGHTS_DIR). An env
    // override (pre-staged for local validation) wins, else the app cache.
    let bundle = std::env::var("SCENEWORKS_PULID_WEIGHTS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| settings.data_dir.join("cache").join("pulid-flux-mlx"));

    // PuLID adapter (public guozinan/PuLID) + EVA/BiSeNet (SceneWorks bundle).
    let adapter =
        ensure_instantid_file(&context, PULID_ADAPTER_REPO, &bundle, PULID_ADAPTER_FILE).await?;
    let eva = ensure_instantid_file(&context, PULID_MLX_REPO, &bundle, PULID_EVA_FILE).await?;
    ensure_instantid_file(&context, PULID_MLX_REPO, &bundle, PULID_BISENET_FILE).await?;
    // Face detector + ArcFace embedder: reuse the InstantID converted bundle (same files), placed
    // into the SAME dir so PULID_FACE_WEIGHTS_DIR sees all three face inputs together.
    ensure_instantid_file(&context, INSTANTID_MLX_REPO, &bundle, INSTANTID_SCRFD_FILE).await?;
    ensure_instantid_file(
        &context,
        INSTANTID_MLX_REPO,
        &bundle,
        INSTANTID_ARCFACE_FILE,
    )
    .await?;

    Ok(PulidWeights {
        adapter,
        eva,
        face_dir: bundle,
    })
}

/// Flat telemetry recorded on PuLID-FLUX assets (parity with the torch `PuLIDFluxAdapter`
/// `raw_settings` recipe keys).
fn pulid_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    quant_bits: Option<i64>,
    guidance: f32,
    id_weight: f32,
    timestep_to_start_cfg: u32,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("repo".to_owned(), Value::String(repo.to_owned()));
    raw.insert("pulidFlux".to_owned(), Value::Bool(true));
    raw.insert("numInferenceSteps".to_owned(), json!(steps));
    raw.insert("guidanceScale".to_owned(), json!(guidance));
    raw.insert("idWeight".to_owned(), json!(id_weight));
    raw.insert(
        "timestepToStartCfg".to_owned(),
        json!(timestep_to_start_cfg),
    );
    raw.insert("timestepToStartCfgApplied".to_owned(), Value::Bool(false));
    raw.insert(
        "maxSequenceLength".to_owned(),
        json!(PULID_MAX_SEQUENCE_LENGTH),
    );
    raw.insert(
        "mlxQuantize".to_owned(),
        quant_bits.map(|bits| json!(bits)).unwrap_or(Value::Null),
    );
    raw.insert(
        "pulidFluxEngine".to_owned(),
        Value::String("mlx_pulid_flux".to_owned()),
    );
    raw
}

fn pulid_memory_route_context() -> crate::memory_route_registry::MemoryRouteRequestContext {
    crate::memory_route_registry::MemoryRouteRequestContext {
        mode: crate::memory_route_registry::MemoryRouteMode::CharacterImage,
        reference_count: 1,
        use_pid: false,
        has_phases: false,
    }
}

#[cfg(test)]
fn pulid_memory_inputs(width: u32, height: u32) -> crate::mlx_fit_gate::MlxRequestInputs {
    pulid_memory_inputs_with_pag(width, height, 0)
}

fn pulid_memory_inputs_with_pag(
    width: u32,
    height: u32,
    pag_workspace_bytes: u64,
) -> crate::mlx_fit_gate::MlxRequestInputs {
    crate::mlx_fit_gate::MlxRequestInputs {
        native_batch: 1,
        width,
        height,
        // The worker drives outputs one at a time and opens one provider request scope per item.
        // `request.count` is queue cardinality, not a tensor batch or evidence-key geometry axis.
        count: 1,
        mode: "character_image".to_owned(),
        overlay: Some("identity".to_owned()),
        has_reference: true,
        reference_count: 1,
        use_pid: false,
        has_phases: false,
        conditioning_windows: None,
        negative_branch: false,
        prefix_kv_cache_eligible: false,
        reference_resources: None,
        pag_workspace_bytes,
    }
}

fn pulid_declared_load_policy(
    resolved_tier: Option<&str>,
    manifest: &serde_json::Map<String, Value>,
    spec: LoadSpec,
    context: crate::memory_route_registry::MemoryRouteRequestContext,
) -> LoadSpec {
    crate::memory_route_registry::apply_declared_mlx_load_policy_for_request(
        PULID_ENGINE_ID,
        resolved_tier,
        Some(context.mode),
        manifest,
        spec,
        context,
    )
}

/// Real PuLID-FLUX generation: resolve the reference + weights on the async side, feed the engine's
/// env-var weight seam from the worker cache, then load the registry `pulid_flux` generator once
/// (cached) + generate each image on the blocking thread. Each image is a single-identity render at
/// the requested W×H from the reference face; `idWeight` rides the `Reference` conditioning's
/// strength and `timestepToStartCfg` rides `GenerationRequest.timestep_to_start_cfg`. Reuses the
/// shared streaming seam (`consume_gen_events`) so step/cancel/asset behavior matches every other
/// MLX family.
pub(super) async fn generate_pulid_flux_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    request
        .reject_low_res_start("PuLID-FLUX")
        .map_err(WorkerError::InvalidPayload)?;
    request
        .reject_chained_denoise_passes("PuLID-FLUX")
        .map_err(WorkerError::InvalidPayload)?;
    let pag = super::sampling::resolve_bespoke_pag(request)?;
    let flux_base = plan
        .base_weights_dir_with(request, settings, resolve_pulid_flux_base)?
        .ok_or_else(|| {
            WorkerError::InvalidPayload("PuLID-FLUX base (FLUX.1-dev) not found".to_owned())
        })?;
    let reference_id = request
        .reference_asset_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or_else(|| {
            WorkerError::InvalidPayload("PuLID-FLUX requires a reference face image".to_owned())
        })?;
    let reference = load_reference_image(
        &settings.data_dir,
        &request.project_id,
        reference_id,
        project_path,
    )?;

    let mut _portable_face_lease = None;
    let weights = if request.portable_aux.has_paths() {
        let (adapter, eva, face_dir, lease) =
            crate::portable_aux_sources::bound_pulid_weights_typed(&request.portable_aux)?;
        _portable_face_lease = Some(lease);
        PulidWeights {
            adapter,
            eva,
            face_dir,
        }
    } else {
        ensure_pulid_weights(api, settings, job).await?
    };
    // Feed the engine's weight seam from the resolved cache paths on the `LoadSpec` (the `pulid_flux`
    // loader resolves the PuLID adapter + EVA + face stack from `LoadSpec::identity`, sc-8827). The
    // paths ride the spec into the spawned load task — no process-global env mutation (the old
    // `PULID_*` `set_var`/`remove_var` seam was unsound on the multithreaded runtime, F-025).
    let identity = pulid_identity_weights(&weights);

    let steps = pulid_steps(request);
    let guidance = pulid_guidance(request);
    let id_weight = pulid_id_weight(request);
    let start_cfg = pulid_timestep_to_start_cfg(request);
    // Quant-matrix backbone (sc-9947): the FLUX.1-dev backbone always supports quant, so resolve the
    // request quant the SAME way the base `flux_dev` MLX lane does and reconcile it against the tier
    // subdir actually resolved (`flux_base`) — record the precision that ran + emit `quant_tier_downgraded`
    // on a genuine fallback (requested tier absent). On an already-packed q4/q8 tier the load quant is a
    // harmless no-op; the bf16 tier resolves to `None`. The PuLID conditioning (EVA/IDFormer/CA) stays f32
    // in every case — `load_flux1` quantizes only the backbone linears (sc-3076).
    let (quant, recipe_bits) = reconcile_resolved_tier_quant(
        resolve_quant(request, Some(&flux_base)),
        &flux_base,
        &request.model_manifest_entry,
        true,
        &request.model,
        &job.id,
        backend,
    );
    // Curated unified-sampler selection (epic 7114, sc-7432): PuLID-FLUX delegates its denoise to the
    // FLUX backbone, which honors a curated solver/scheduler on the `GenerationRequest` (#537). Read +
    // N3-normalize against the shared curated menu (an unknown name drops to the engine default + emits
    // an event). N1: unset ⇒ `None` ⇒ the native flow-match default loop runs byte-exact.
    let (curated_samplers, curated_schedulers) = curated_image_menu();
    let (sampler, scheduler, scheduler_shift) = read_resolved_image_sampling_knobs(request);
    let sampler = normalize_sampling_knob(
        sampler,
        &curated_samplers,
        "sampler",
        &request.model,
        &job.id,
        backend,
    );
    let scheduler = normalize_sampling_knob(
        scheduler,
        &curated_schedulers,
        "scheduler",
        &request.model,
        &job.id,
        backend,
    );
    let repo = crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .unwrap_or(PULID_FLUX_REPO)
        .to_owned();

    let raw_settings = pulid_raw_settings(
        request,
        &repo,
        steps,
        recipe_bits,
        guidance,
        id_weight,
        start_cfg,
    );

    let count = request.count as usize;
    let seeds: Vec<i64> = (0..count)
        .map(|index| resolve_seed(request, index))
        .collect();
    let (width, height) = (request.width, request.height);
    let prompt = request.prompt.clone();

    // Identity-likeness scoring (epic 4406, sc-4411 plain With-Character): PuLID-FLUX serves only the
    // single-identity `character_image` path (one identity image per seed, no angle/pose grouping), so
    // it is always a With-Character generation — score every output against the reference face through
    // the SHARED generator-agnostic seam (the same `build_face_likeness_scorer` InstantID / FLUX.2 /
    // Qwen / SenseNova use). Stage the antelopev2 face stack (shared bundle, no-op if cached); the
    // `!Send` scorer is built ONCE inside the generator-worker closure and reused across the N outputs
    // (source embedded once — the caching AC). The source is the CURRENT job's `referenceAssetId`, so
    // changing the reference changes the scored source. Staging is non-fatal (failure → no scorer →
    // scores omitted, generation still renders).
    let face_stack_dir = stage_likeness(
        api,
        settings,
        job,
        &request.portable_aux,
        true,
        "PuLID-FLUX face-stack staging failed; likeness scores omitted",
    )
    .await;
    let likeness_source = face_stack_dir.as_ref().map(|_| reference.clone());
    let likeness_source_ref = reference_id.to_owned();

    let resolved_tier = resolved_mlx_artifact_tier(&flux_base, recipe_bits);
    let mut spec = load_spec(flux_base, quant, Vec::new(), None).with_resolved_route(PULID_MODEL);
    // PuLID identity sub-model paths ride the spec (sc-8827) — the `pulid_flux` loader reads them from
    // `LoadSpec::identity` instead of the process-global `PULID_*` env vars.
    spec.identity = Some(identity);
    let route_context = pulid_memory_route_context();
    let route_mode = route_context.mode;
    let pre_policy_spec = spec.clone();
    let spec = crate::memory_route_registry::evaluate_declared_mlx_load_shape_for_request(
        PULID_ENGINE_ID,
        resolved_tier,
        Some(route_mode),
        &request.model_manifest_entry,
        spec,
        route_context,
    );
    // PuLID's exact provider publishes BTR only for Sequential+Deferred. The declaration proves
    // Deferred independently; this dedicated route then binds the matching load policy before the
    // cache loads the generator. A refusal remains Resident+Eager and can only take the safe dense
    // path (or fail fit) through the terminal authority carried by the request plan.
    let spec = pulid_declared_load_policy(
        resolved_tier,
        &request.model_manifest_entry,
        spec,
        route_context,
    );
    let memory_plan = crate::mlx_fit_gate::MlxRequestPlan::for_spec_and_manifest(
        PULID_ENGINE_ID,
        PULID_MODEL,
        &spec,
        Some(&request.model_manifest_entry),
        None,
    );
    let memory_plan = match resolved_tier {
        Some(tier) => memory_plan.with_resolved_artifact_tier(Some(tier))?,
        None => memory_plan,
    };
    let pag_workspace_bytes =
        crate::execution_planner::pag_workspace_bytes(width, height, 1, steps, None, pag.as_ref());
    let memory_inputs = pulid_memory_inputs_with_pag(width, height, pag_workspace_bytes);
    let (spec, memory_plan) = release_declared_sequential_for_request(
        PULID_ENGINE_ID,
        PULID_MODEL,
        &pre_policy_spec,
        spec,
        memory_plan,
        &memory_inputs,
        |spec| {
            let plan = crate::mlx_fit_gate::MlxRequestPlan::for_spec_and_manifest(
                PULID_ENGINE_ID,
                PULID_MODEL,
                spec,
                Some(&request.model_manifest_entry),
                None,
            );
            match resolved_tier {
                Some(tier) => plan.with_resolved_artifact_tier(Some(tier)),
                None => Ok(plan),
            }
        },
    )
    .await?;
    // One reference face per image (the engine consumes it into the id-embedding + CA injector).
    // idWeight → strength; timestepToStartCfg → timestep_to_start_cfg. The pre-load planner and the
    // render build each output's request here, so a plan is compiled from the request it runs.
    let pulid_request = move |seed: i64,
                              memory: Option<gen_core::GenerationMemory>,
                              preview: gen_core::PreviewSink,
                              cancel: &CancelFlag| {
        let mut req = GenerationRequest {
            prompt: prompt.clone(),
            negative_prompt: None,
            width,
            height,
            count: 1,
            seed: Some(seed as u64),
            steps: Some(steps),
            guidance: Some(guidance),
            true_cfg: None,
            sampler: sampler.clone().map(Into::into),
            scheduler: scheduler.clone().map(Into::into),
            scheduler_shift,
            conditioning: vec![Conditioning::Reference {
                image: reference.clone(),
                strength: Some(id_weight),
            }],
            memory,
            preview,
            cancel: cancel.clone(),
            ..Default::default()
        };
        req.extensions.pulid_mut().timestep_to_start_cfg = Some(start_cfg);
        req.features.pag = pag.clone();
        req
    };
    let planning_request = pulid_request.clone();
    let planning_seeds = seeds.clone();
    let planning_spec = spec.clone();
    // Every output's plan binds the reference face, identity stack and request before the cache loads
    // any weights (SW-6936), compiled on the generator's own owner command; a refusal fails pre-load.
    let prepare_plans = move |planning_cancel: &CancelFlag| {
        planning_seeds
            .iter()
            .map(|seed| {
                // Preview never shapes the trajectory; the live sink is bound at generation time.
                let candidate = planning_request(
                    *seed,
                    None,
                    gen_core::PreviewSink::default(),
                    planning_cancel,
                );
                super::render::compile_required_render_plan(
                    crate::inference_runtime::media(),
                    PULID_ENGINE_ID,
                    &planning_spec,
                    &candidate,
                )
            })
            .collect::<WorkerResult<Vec<_>>>()
    };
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
        "character_image",
        exact_replay_pin.is_some(),
    );
    let run_warning_runtime = tokio::runtime::Handle::current();
    let run_warning_api = api.clone();
    let run_warning_settings = settings.clone();
    let run_warning_job_id = job.id.clone();
    let (cancel, rx, blocking) = start_cached_gen_stream_with_request_state_using_prepared(
        job.id.clone(),
        PULID_ENGINE_ID,
        0,
        crate::generator_cache::GeneratorRequestLoad::from(spec).with_minimum(cell_minimum.clone()),
        format!("{PULID_ENGINE_ID} load failed"),
        prepare_plans,
        crate::inference_runtime::load,
        move |generator,
              cache_state,
              loaded_policy,
              warm_policy,
              external_committed_bytes,
              _provider_resident_bytes,
              render_plans,
              tx,
              cancel| {
            // Per-job identity-likeness scorer built ONCE on the generator-worker thread (the `!Send`
            // face stack lives here); source embedded once, reused across every output (sc-4411).
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some(source)) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            let mut request_cache_state = cache_state;
            // sc-18317: ONE warm hit is ONE decision, but this lane evaluates the request once per
            // item. Hand the real proposal to the first evaluation and an inert one to the rest, so a
            // multi-image job settles exactly one decision and emits exactly one event.
            let mut warm_policy = crate::execution_planner::WarmPolicyOnce::new(warm_policy);
            let planned = seeds.into_iter().zip(render_plans);
            let report_tx = tx.clone();
            drive_gen_items_scored(
                tx,
                planned,
                move |index, (seed, render_plan), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    let memory_evaluation = crate::mlx_fit_gate::evaluate_request_with_minimum(
                        generator,
                        &memory_plan,
                        &memory_inputs,
                        request_cache_state,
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
                    request_cache_state = gen_core::MemoryCacheState::Warm;
                    let _request_memory_limit = memory_evaluation
                        .process_limit_bytes
                        .and_then(crate::generator_cache::apply_request_gpu_memory_limit);
                    let mut req =
                        pulid_request(seed, Some(memory_evaluation.memory), preview, &cancel);
                    let (image, execution, pag_report) =
                        match super::render::generate_planned_single_image_with_pag(
                            generator,
                            &mut req,
                            &render_plan,
                            Some(&memory_evaluation.context),
                            "PuLID-FLUX",
                            on_progress,
                        ) {
                            Ok(completed) => completed,
                            // A poisoned process keeps its fatal class even when cancellation raced it.
                            Err(error @ WorkerError::ProcessPoisoned(_)) => return Err(error),
                            Err(_) if cancel.is_cancelled() => return Ok(None),
                            Err(error) => return Err(error),
                        };
                    if !super::render::send_execution_and_pag_report(
                        &report_tx,
                        index,
                        execution,
                        pag_report.as_ref(),
                    )? {
                        return Ok(None);
                    }
                    // Score this finished image against the cached source embedding (sc-4411). The
                    // Image build + pixel clone is paid ONLY when a scorer exists; a non-frontal /
                    // no-face result records an honest detected:false N/A, `None` scorer ⇒ field
                    // omitted.
                    let face_likeness = scorer
                        .as_ref()
                        .map(|scorer| {
                            crate::face_likeness::score_generated_image(
                                Some(scorer),
                                &Image {
                                    width: image.width,
                                    height: image.height,
                                    pixels: image.pixels.clone(),
                                },
                                Some(likeness_source_ref.as_str()),
                            )
                        })
                        .transpose()?
                        .flatten();
                    Ok(Some((
                        seed,
                        image.width,
                        image.height,
                        image.pixels,
                        face_likeness,
                    )))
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
        PULID_ADAPTER_LABEL,
        &raw_settings,
        count,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

#[cfg(test)]
mod pulid_tests {
    use super::*;

    #[test]
    fn legacy_cfg_start_is_recorded_as_inactive_on_mlx() {
        let payload = json!({"projectId":"p", "model":PULID_MODEL,
            "mode":"character_image", "referenceAssetId":"face", "advanced":{"timestepToStartCfg":7}});
        let payload = payload.as_object().unwrap();
        let request = ImageRequest::from_resolved(payload, payload).unwrap();
        let raw = pulid_raw_settings(
            &request,
            PULID_FLUX_REPO,
            30,
            Some(4),
            4.0,
            1.0,
            pulid_timestep_to_start_cfg(&request),
        );
        assert_eq!(raw["timestepToStartCfg"], json!(7));
        assert_eq!(raw["timestepToStartCfgApplied"], json!(false));
        let manifest =
            sceneworks_core::builtin_manifests::builtin_model_entry(PULID_MODEL).unwrap();
        assert!(manifest["ui"].get("identityStructure").is_none());
        assert_eq!(manifest["ui"]["referenceStrengthDefault"], json!(1.0));
    }

    #[test]
    fn conditional_base_prefers_external_model_path_then_the_selected_tier() {
        super::super::render::flux1_conditional_route_tests::assert_conditional_base_resolution(
            "PuLID-FLUX (MLX)",
            serde_json::json!({
                "projectId": "p", "model": "pulid_flux_dev", "prompt": "a portrait", "count": 1,
                "mode": "character_image", "referenceAssetId": "asset_1"
            }),
            PULID_FLUX_REPO,
            resolve_pulid_flux_base,
        );
    }

    #[test]
    fn pulid_memory_identity_is_exact_character_to_provider_image_to_image() {
        let context = pulid_memory_route_context();
        assert_eq!(
            context.mode,
            crate::memory_route_registry::MemoryRouteMode::CharacterImage
        );
        assert_eq!(context.reference_count, 1);
        assert!(!context.use_pid);
        assert!(!context.has_phases);

        let inputs = pulid_memory_inputs(1024, 1024);
        assert_eq!(inputs.mode, "character_image");
        assert_eq!(inputs.overlay.as_deref(), Some("identity"));
        assert!(inputs.has_reference);
        assert_eq!(inputs.reference_count, 1);
        assert_eq!(
            inputs.count, 1,
            "PuLID scopes each queued output independently"
        );
        assert!(!inputs.use_pid);
        assert!(!inputs.has_phases);

        // The production accessor: the shipped row with its typed memory evidence projected in,
        // which is the `modelManifestEntry` the API attaches to a PuLID job (SW-7031).
        let manifest = sceneworks_core::builtin_manifests::builtin_model_entry(PULID_MODEL)
            .expect("shipped PuLID manifest");
        let identity_spec = || {
            let mut spec = LoadSpec::new(WeightsSource::Dir("pulid-q4".into()))
                .with_quant(gen_core::Quant::Q4)
                .with_resolved_route(PULID_MODEL);
            spec.identity = Some(gen_core::IdentityWeights {
                encoder: Some(WeightsSource::File("identity.safetensors".into())),
                eva: Some(WeightsSource::File("vision.safetensors".into())),
                face_dir: Some(WeightsSource::Dir("face-analysis".into())),
            });
            spec
        };
        let applied = pulid_declared_load_policy(
            Some("q4"),
            manifest,
            identity_spec().with_applied_load_shape_declaration(),
            context,
        );
        assert_eq!(
            applied.load_shape_declaration_result,
            gen_core::LoadShapeDeclarationResult::Applied
        );
        assert!(applied.adapters.is_empty());
        assert_eq!(applied.offload_policy, gen_core::OffloadPolicy::Sequential);
        assert_eq!(
            applied.load_shape,
            gen_core::LoadShape::DeferredMaterialization
        );
        let refused = pulid_declared_load_policy(
            Some("q4"),
            manifest,
            identity_spec().with_refused_load_shape_declaration(),
            context,
        );
        assert_eq!(refused.offload_policy, gen_core::OffloadPolicy::Resident);
        assert_eq!(
            refused.load_shape,
            gen_core::LoadShape::EagerMaterialization
        );
    }
}
