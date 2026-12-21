use super::adapters::resolve_adapters;
use super::admit_conditioning_paths;
use super::artifact_resolution::standard_tier_dir_for_repo;
use super::conditioning::load_reference_image;
use super::conditioning::non_empty;
use super::conditioning::resolve_character_image_likeness_source;
use super::conditioning::stage_likeness;
use super::events::consume_gen_events;
use super::load_spec::candle_artifact_path_matches;
use super::load_spec::candle_certified_artifact_path;
use super::load_spec::candle_certified_hf_artifact_path;
use super::pid::pid_effective_dims;
use super::pid::pid_output_tier;
use super::pid::resolve_pid_weights;
use super::resolve_seed;
use super::sampling::curated_image_menu;
use super::sampling::normalize_sampling_knob;
use super::sampling::read_resolved_image_sampling_knobs;
use super::sampling::resolved_option_or_manifest_f32;
use super::sampling::resolved_option_or_manifest_u32;
use super::stream::drive_gen_items_scored;
use super::stream::start_gen_stream_with_cancel;
use super::GenerationOutput;
use super::Image;
use super::ImagePlan;
use super::ImageRequest;
use super::PulidFlux;
use super::PulidFluxPaths;
use super::PulidFluxRequest;
use crate::ensure_hf_cached_file;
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

// Candle (Windows/CUDA) PuLID-FLUX face-identity route (sc-5492, epic 5480) — identity-preserving
// `character_image` generation on FLUX.1-dev off-Mac via `runtime_cuda::providers::pulid::PulidFlux`. The candle
// sibling of the macOS `pulid_flux` registry route (image_jobs/pulid.rs): the reference face →
// SCRFD/ArcFace + BiSeNet `face_features_image` → EVA02-CLIP tower → IDFormer → 20 PerceiverAttentionCA
// modules injected into the FLUX DiT, denoised with the FLUX flow-match schedule (a single distilled
// forward per step).
//
// **Candle-only.** macOS keeps the inventory-registered `pulid_flux` MLX generator (it rides the
// shared `start_cached_gen_stream` registry path with an env-var weight seam); the candle `PulidFlux`
// is a bespoke provider taking explicit weight paths, so this whole file is gated to the Windows/CUDA
// candle build (the module declaration in image_jobs.rs carries the cfg). It is a child module of the
// `image_jobs` module, so it shares that module's imports (ImageRequest/Settings/WorkerResult/`advanced`/
// `load_reference_image`/`huggingface_snapshot_dir`/`ensure_hf_cached_file`/`start_gen_stream`/… all in
// scope unqualified). Distinct model id `pulid_flux_dev` (not `flux_dev`) cleanly disambiguates this
// from the FLUX XLabs IP-Adapter lane (flux_ipadapter.rs).

/// SceneWorks model id for native PuLID-FLUX (FLUX.1-dev backbone + PuLID injection).
const PULID_CANDLE_MODEL: &str = "pulid_flux_dev";
/// FLUX.1-dev backbone repo when the manifest omits `repo`. As of sc-10103 (epic 9083) this is the
/// ungated `SceneWorks/flux1-dev-mlx` quant-matrix turnkey — the SAME repo `flux_dev` uses — so the
/// candle PuLID lane consumes the packed q4/q8 + bf16 tiers instead of the gated dense BFL checkpoint
/// (the candle twin of the MLX repoint, sc-9947). The tier subdir is resolved by
/// [`resolve_pulid_candle_base`] via `standard_tier_subdir`; `candle_gen_pulid`'s `FluxRefBackbone`
/// packed-detects whichever tier landed.
const PULID_CANDLE_FLUX_REPO: &str = "SceneWorks/flux1-dev-mlx";
/// The PuLID-FLUX adapter (IDFormer + the 20 PerceiverAttention CA blocks). Public repo.
const PULID_CANDLE_ADAPTER_REPO: &str = "guozinan/PuLID";
const PULID_CANDLE_ADAPTER_FILE: &str = "pulid_flux_v0.9.1.safetensors";
/// The converted-weights bundle (the EVA02-CLIP-L-336 tower + the BiSeNet face-parsing net) — the SAME
/// `SceneWorks/pulid-flux-mlx` repo the MLX route downloads (the candle EVA/BiSeNet loaders read the
/// identical mlx-converted layout: OHWI conv, bare keys).
const PULID_CANDLE_MLX_REPO: &str = "SceneWorks/pulid-flux-mlx";
const PULID_CANDLE_EVA_FILE: &str = "eva02_clip_l_336.safetensors";
const PULID_CANDLE_BISENET_FILE: &str = "bisenet_parsing.safetensors";
/// The SCRFD detector + ArcFace embedder: the SAME converted files InstantID ships (reused from
/// `SceneWorks/instantid-mlx`); only EVA + BiSeNet + the PuLID adapter are PuLID-specific.
pub(super) const PULID_CANDLE_FACE_REPO: &str = "SceneWorks/instantid-mlx";
const PULID_CANDLE_SCRFD_FILE: &str = "scrfd_10g.safetensors";
const PULID_CANDLE_ARCFACE_FILE: &str = "arcface_iresnet100.safetensors";
/// Pinned commit revisions for the three PuLID download repos (sc-9879, F-077 follow-up). Every repo is
/// a fixed, non-overridable const, so fetching the mutable `main` branch means a re-push (or a compromised
/// token) could silently swap the adapter / EVA-BiSeNet / face-stack weights we load. Pin each to its
/// exact commit for defense-in-depth (mirrors sc-8879/sc-9682); the `lfs.oid` sha256 verify in
/// `ensure_hf_cached_file` is retained. `PULID_CANDLE_FACE_REPO` == `SceneWorks/instantid-mlx`, so its
/// sha MUST equal `instantid.rs` `INSTANTID_MLX_REVISION` (they fetch the same repo).
pub(super) const PULID_CANDLE_ADAPTER_REVISION: &str = "492b1451255dc9d9bc3c857259690b5f8b998d4a";
pub(super) const PULID_CANDLE_MLX_REVISION: &str = "78ef91f977eae16d66fb191caf003154b7a0a0b8";
pub(super) const PULID_CANDLE_FACE_REVISION: &str = "bca0cacf8e5e04529bb2b326a521361b02be84fd";

/// The pinned revision for one PuLID download repo (sc-9879). Any repo not in this table falls back to
/// `main` rather than a wrong sha.
pub(super) fn pulid_candle_revision(repo: &str) -> &'static str {
    match repo {
        PULID_CANDLE_ADAPTER_REPO => PULID_CANDLE_ADAPTER_REVISION,
        PULID_CANDLE_MLX_REPO => PULID_CANDLE_MLX_REVISION,
        PULID_CANDLE_FACE_REPO => PULID_CANDLE_FACE_REVISION,
        _ => "main",
    }
}

/// Torch/MLX-parity defaults (the `pulid_flux_dev` "photoreal" preset): 30 steps at guidance 4.0,
/// id_weight 1.0.
const PULID_CANDLE_DEFAULT_STEPS: u32 = 30;
const PULID_CANDLE_DEFAULT_GUIDANCE: f32 = 4.0;
const PULID_CANDLE_DEFAULT_ID_WEIGHT: f32 = 1.0;
/// The adapter/engine id recorded on candle PuLID-FLUX assets + telemetry (distinct from the macOS
/// `mlx_pulid_flux` label and the txt2img `candle_flux` lane).
pub(super) const PULID_CANDLE_ENGINE: &str = "candle_pulid_flux";

/// The shared ladder is calibrated only for the exact single-identity PuLID route. PiD adds a
/// second decoder and LoRAs add request-specific weights that are not represented by that contract,
/// so those requests deliberately keep the legacy resident load path until they have independent
/// evidence rows and provider-owned safety contracts.
fn pulid_memory_ladder_eligible(request: &ImageRequest, use_pid: bool) -> bool {
    !use_pid && request.loras.is_empty()
}

/// Resolve the worker evidence key from the provider's inspection of the actual selected snapshot.
/// App-managed model paths do not have to be named `q4`/`q8`, so directory basenames are never tier
/// evidence; the packed transformer config is authoritative.
fn pulid_memory_tier_key(paths: &PulidFluxPaths) -> WorkerResult<&'static str> {
    let tier =
        crate::inference_runtime::cuda::memory_helpers::pulid::memory_strategy::resolved_numeric_tier(
            paths,
        )
        .map_err(|error| {
        crate::generation_error("PuLID-FLUX numeric tier resolution failed", error)
    })?;
    match (tier.precision, tier.quant) {
        (gen_core::Precision::Bf16, Some(gen_core::Quant::Q4)) => Ok("q4"),
        (gen_core::Precision::Bf16, Some(gen_core::Quant::Q8)) => Ok("q8"),
        (gen_core::Precision::Bf16, None) => Ok("bf16"),
        (precision, quant) => Err(WorkerError::Engine(format!(
            "PuLID-FLUX resolved unsupported numeric tier precision={precision:?} quant={quant:?}"
        ))),
    }
}

/// Resolve the FLUX.1-dev backbone snapshot for candle PuLID-FLUX: an explicit `modelPath` dir
/// (advanced or manifest) wins (used verbatim — an app-managed override picks its own layout), else the
/// HF cache snapshot for the manifest `repo` (default `SceneWorks/flux1-dev-mlx`) descended into the
/// selected quant-matrix **tier subdir** via `standard_tier_subdir` (sc-10103): `bf16/` when the
/// request opts out of quant, `q8/` for Q8, else `q4/`. `candle_gen_pulid`'s `FluxRefBackbone`
/// packed-detects whichever tier landed (or a dense BFL snapshot for a legacy `modelPath`). `None` means
/// the base is not present locally, so the candle lane refuses the job and no fallback is attempted. Mirrors
/// `resolve_flux_ipadapter_base` / the MLX `resolve_pulid_flux_base`.
fn resolve_pulid_candle_base(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PathBuf>> {
    if let Some(path) = super::artifact_resolution::model_path_override(request) {
        return resolve_app_managed_model_dir(settings, &path, "PuLID-FLUX modelPath").map(Some);
    }
    let repo = crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .unwrap_or(PULID_CANDLE_FLUX_REPO);
    Ok(standard_tier_dir_for_repo(
        settings,
        request,
        repo,
        huggingface_snapshot_dir(&settings.data_dir, repo),
    ))
}

/// True when this is a candle-eligible PuLID-FLUX job: the `pulid_flux_dev` model in `character_image`
/// mode with a reference face whose FLUX.1-dev base resolves locally. Mirrors
/// `jobs_store::pulid_flux_candle_eligible` so the router and worker agree (and the MLX
/// `pulid_flux_available`). PuLID-FLUX is text-to-image-with-a-face only — no `edit_image`.
pub(super) fn pulid_candle_available(request: &ImageRequest, settings: &Settings) -> bool {
    request.model == PULID_CANDLE_MODEL
        && request.mode == "character_image"
        && non_empty(&request.reference_asset_id)
        && matches!(resolve_pulid_candle_base(request, settings), Ok(Some(_)))
}

/// Resolve PuLID denoise steps: `advanced.steps` (clamped 1..=80) → manifest `steps` → 30.
fn pulid_candle_steps(request: &ImageRequest) -> u32 {
    resolved_option_or_manifest_u32(request, "steps", PULID_CANDLE_DEFAULT_STEPS, 1..=80)
}

/// Resolve PuLID guidance: `advanced.guidanceScale` → manifest `guidanceScale` → 4.0 (the FLUX.1-dev
/// guidance-distilled CFG the distilled single forward consumes).
fn pulid_candle_guidance(request: &ImageRequest) -> f32 {
    resolved_option_or_manifest_f32(
        request,
        "guidanceScale",
        PULID_CANDLE_DEFAULT_GUIDANCE,
        0.0..=30.0,
    )
}

/// The PuLID identity-strength knob → the provider's `id_weight` (0.0 = the no-id ablation = plain
/// FLUX). Torch/MLX clamp band 0.0–3.0 (the upstream gradio slider), default 1.0.
fn pulid_candle_id_weight(request: &ImageRequest) -> f32 {
    super::sampling::resolved_f32_clamped(
        request,
        "idWeight",
        PULID_CANDLE_DEFAULT_ID_WEIGHT,
        0.0..=3.0,
    )
}

/// Resolve the PuLID adapter file + the EVA tower file + the native face-stack dir the `PulidFlux`
/// provider loads, downloading on first use into ONE bundle dir (so it doubles as the provider's
/// `face_dir`: `runtime_cuda::providers::face::load_with_parser_on` reads `scrfd_10g` + `arcface_iresnet100` +
/// `bisenet_parsing` from it by name, ignoring the adapter/EVA files alongside). Resolution: a
/// `SCENEWORKS_PULID_WEIGHTS` pre-staged bundle dir (all five files present) → a whole-repo HF cache
/// snapshot per file → download-on-first-use into the app cache. Returns `(adapter, eva, face_dir)`.
async fn ensure_pulid_candle_weights(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<(PathBuf, PathBuf, PathBuf)> {
    // Env override: a pre-staged bundle dir holding all five loose files (the validation layout).
    if let Ok(root) = std::env::var("SCENEWORKS_PULID_WEIGHTS") {
        let root = PathBuf::from(root);
        let adapter = root.join(PULID_CANDLE_ADAPTER_FILE);
        let eva = root.join(PULID_CANDLE_EVA_FILE);
        if adapter.is_file()
            && eva.is_file()
            && root.join(PULID_CANDLE_SCRFD_FILE).is_file()
            && root.join(PULID_CANDLE_ARCFACE_FILE).is_file()
            && root.join(PULID_CANDLE_BISENET_FILE).is_file()
        {
            return Ok((adapter, eva, root));
        }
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
    // One bundle dir holds every loose file (it IS the provider's face_dir).
    let bundle = settings.data_dir.join("cache").join("pulid-flux");

    // Resolve one bundle file: a whole-repo HF cache snapshot already carrying it, else download into
    // `bundle` on first use.
    async fn resolve_one(
        context: &DownloadContext<'_>,
        settings: &Settings,
        repo: &str,
        file: &str,
        bundle: &Path,
    ) -> WorkerResult<PathBuf> {
        if let Some(snapshot) = huggingface_snapshot_dir(&settings.data_dir, repo)
            .map(|snapshot| snapshot.join(file))
            .filter(|path| path.is_file())
        {
            return Ok(snapshot);
        }
        let dst = bundle.join(file);
        ensure_hf_cached_file(context, repo, pulid_candle_revision(repo), file, &dst).await?;
        Ok(dst)
    }

    // PuLID adapter (public guozinan/PuLID) + EVA (SceneWorks bundle). These may resolve to a separate
    // whole-repo snapshot, so keep their resolved paths (NOT assumed to be in `bundle`).
    let adapter = resolve_one(
        &context,
        settings,
        PULID_CANDLE_ADAPTER_REPO,
        PULID_CANDLE_ADAPTER_FILE,
        &bundle,
    )
    .await?;
    let eva = resolve_one(
        &context,
        settings,
        PULID_CANDLE_MLX_REPO,
        PULID_CANDLE_EVA_FILE,
        &bundle,
    )
    .await?;
    // The three face-stack files MUST land together in `bundle` (the provider's face_dir), so download
    // each straight into it rather than accepting a scattered whole-repo snapshot.
    for (repo, file) in [
        (PULID_CANDLE_FACE_REPO, PULID_CANDLE_SCRFD_FILE),
        (PULID_CANDLE_FACE_REPO, PULID_CANDLE_ARCFACE_FILE),
        (PULID_CANDLE_MLX_REPO, PULID_CANDLE_BISENET_FILE),
    ] {
        ensure_hf_cached_file(
            &context,
            repo,
            pulid_candle_revision(repo),
            file,
            &bundle.join(file),
        )
        .await?;
    }

    Ok((adapter, eva, bundle))
}

/// Flat telemetry recorded on candle PuLID-FLUX assets (parity with the MLX `pulidFlux` recipe keys).
fn pulid_candle_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    guidance: f32,
    id_weight: f32,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("repo".to_owned(), Value::String(repo.to_owned()));
    raw.insert("pulidFlux".to_owned(), Value::Bool(true));
    raw.insert("numInferenceSteps".to_owned(), json!(steps));
    raw.insert("guidanceScale".to_owned(), json!(guidance));
    raw.insert("idWeight".to_owned(), json!(id_weight));
    raw.insert("timestepToStartCfgApplied".to_owned(), Value::Bool(false));
    raw.insert(
        "pulidFluxEngine".to_owned(),
        Value::String(PULID_CANDLE_ENGINE.to_owned()),
    );
    raw
}

/// The per-output request numerics of one PuLID-FLUX job. The pre-load planner and the render build
/// each output's request from this one source, so the plan is compiled from the request it runs.
struct PulidRequests {
    width: u32,
    height: u32,
    steps: u32,
    guidance: f32,
    id_weight: f32,
    sampler: Option<String>,
    scheduler: Option<String>,
    scheduler_shift: Option<f32>,
    pag: Option<gen_core::PagConfig>,
    /// NAG resolved against the model's declared capability (SW-7523); `None` when off.
    nag: Option<gen_core::NagConfig>,
    /// PiD opt-in (sc-8044): in lockstep with the `with_pid` load.
    use_pid: bool,
}

impl PulidRequests {
    fn request(
        &self,
        seed: i64,
        prompt: String,
        preview: &gen_core::PreviewSink,
        cancel: &gen_core::CancelFlag,
    ) -> PulidFluxRequest {
        PulidFluxRequest {
            nag: self.nag.clone(),
            prompt,
            width: self.width,
            height: self.height,
            steps: self.steps as usize,
            guidance: self.guidance,
            id_weight: self.id_weight,
            seed: seed as u64,
            sampler: self.sampler.clone(),
            scheduler: self.scheduler.clone(),
            scheduler_shift: self.scheduler_shift,
            pag: self.pag.clone(),
            preview: preview.clone(),
            use_pid: self.use_pid,
            cancel: cancel.clone(),
        }
    }
}

/// Compile every output's render plan before any weights open (SW-6936): each plan binds the
/// reference, the request and the resolved load contract, so a request the provider refuses (a
/// load contract without the overlay it needs, a mixed overlay, an unsupported request) fails the job
/// here with a payload error instead of after the load.
fn plan_pulid_outputs(
    paths: &PulidFluxPaths,
    spec: &gen_core::LoadSpec,
    requests: &PulidRequests,
    work: Vec<(i64, String)>,
    reference: &Image,
    cancel: &gen_core::CancelFlag,
) -> WorkerResult<Vec<gen_core::RenderPlan>> {
    work.into_iter()
        .map(|(seed, prompt)| {
            // Preview never shapes the trajectory; the live sink is bound at generation time.
            let req = requests.request(seed, prompt, &gen_core::PreviewSink::default(), cancel);
            crate::inference_runtime::cuda::calibration::pulid::compile_pulid_plan(
                paths, spec, &req, reference,
            )
            .map_err(|error| super::render::preload_plan_error("PuLID-FLUX", error))
        })
        .collect()
}

/// Real candle PuLID-FLUX generation: resolve the reference + weights on the async side, then load the
/// `PulidFlux` provider once + generate each image on the blocking thread. `request.count` images, each
/// its own seed; `idWeight` rides the provider's `id_weight`. `generate` takes `&self` (the id_embedding
/// and CA injector are built per call), so — like the FLUX IP lane — the per-item closure needs no
/// `mut`. Reuses the shared streaming seam (`consume_gen_events`) so step/cancel/asset behavior matches
/// every other candle family.
pub(super) async fn generate_candle_pulid_stream(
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
    let flux_base = resolve_pulid_candle_base(request, settings)?.ok_or_else(|| {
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
    let (adapter, eva, face_dir) = if request.portable_aux.has_paths() {
        let (adapter, eva, face_dir, lease) =
            crate::portable_aux_sources::bound_pulid_weights_typed(&request.portable_aux)?;
        _portable_face_lease = Some(lease);
        (adapter, eva, face_dir)
    } else {
        ensure_pulid_candle_weights(api, settings, job).await?
    };

    // Identity-likeness scoring (epic 4406, sc-4411 plain With-Character): the candle PuLID-FLUX lane
    // serves the single-identity `character_image` path (one identity image per seed) and has no
    // angle/pose tier — score every output against the reference face through the SHARED generator-
    // agnostic seam. Eligibility goes through `resolve_character_image_likeness_source` (the SAME gate the
    // macOS lanes use), so the angle/pose/edit exclusion is explicit and self-contained here — NOT
    // dependent on dispatch order. The helper's decode is ignored: the already-decoded `reference` (this
    // lane's generation input, the current job's `referenceAssetId`) is the scorer source, so there is no
    // second decode. Stage the antelopev2 SCRFD + ArcFace bundle (the same one the scorer's candle leg
    // loads; distinct from PuLID's own BiSeNet `face_dir`); the `!Send` scorer is built ONCE inside the
    // load closure and reused across the N outputs (source embedded once — the caching AC). Staging is
    // non-fatal (failure → no scorer → scores omitted, generation still renders).
    let score_likeness =
        resolve_character_image_likeness_source(request, settings, project_path).is_some();
    let face_stack_dir = stage_likeness(
        api,
        settings,
        job,
        &request.portable_aux,
        score_likeness,
        "PuLID-FLUX face-stack staging failed; likeness scores omitted",
    )
    .await;
    let likeness_source = face_stack_dir.as_ref().map(|_| reference.clone());
    let likeness_source_ref = reference_id.to_owned();

    let steps = pulid_candle_steps(request);
    let guidance = pulid_candle_guidance(request);
    // SW-7523: `advanced.nag` resolved against the model's declared capability at the guidance
    // this lane sends, before any load; the admission below charges its workspace once.
    let nag = super::lane_controls::resolve_declared_lane_nag(request, Some(guidance))?;
    let id_weight = pulid_candle_id_weight(request);
    // Curated unified-sampler selection (epic 7114, sc-7432): the candle `PulidFlux` provider was made
    // sampler-pluggable in #130 (the `scheduler` axis re-strides FLUX's native schedule over the dev
    // time-shift `mu`). Read + N3-normalize against the shared curated menu. N1: unset ⇒ `None` ⇒ the
    // native euler-over-native-schedule default runs byte-exact.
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
        .unwrap_or(PULID_CANDLE_FLUX_REPO)
        .to_owned();
    // Per-generation PiD decode (epic 7840, sc-8044): resolve the `flux` PiD student + Gemma when
    // `advanced.usePid` is set and the snapshots are cached; else `None` → native FLUX.1 VAE. PiD is a
    // generative decoder, so face likeness may shift — the user's per-gen call. `use_pid` and the engine's
    // `with_pid` load stay in lockstep (the engine rejects a mismatch).
    let pid_weights = resolve_pid_weights(request, &settings.data_dir, &request.model)?;
    let use_pid = pid_weights.is_some();
    let mut raw_settings = pulid_candle_raw_settings(request, &repo, steps, guidance, id_weight);
    // Mark PiD output on the sidecar (NSCLv1 NC flows to PiD output); record whether PiD actually ran.
    raw_settings.insert("usePid".to_owned(), Value::Bool(use_pid));

    // Per-image work items: (seed, prompt) — `request.count` images at the reference identity.
    // PiD output tier (sc-10054): 2K caps the effective base so PiD's fixed 4× lands on ~2048 (default
    // 4K/native leaves the requested dims untouched).
    let (width, height) = pid_effective_dims(
        request.width,
        request.height,
        use_pid,
        pid_output_tier(request),
    );
    let work: Vec<(i64, String)> = (0..request.count as usize)
        .map(|index| (resolve_seed(request, index), request.prompt.clone()))
        .collect();
    let total = work.len();
    let adapters = resolve_adapters(request, settings)?;

    // SC-15839: build the bespoke provider's exact contract from the paths it will actually load.
    // The contract prices the full PuLID identity stack separately from the shared FLUX trunk, so
    // base FLUX evidence cannot authorize this route.
    let contract_paths = PulidFluxPaths {
        flux_base: flux_base.clone(),
        pulid_weights: adapter.clone(),
        eva_weights: eva.clone(),
        face_dir: face_dir.clone(),
        adapters: adapters.clone(),
    };
    let tier = pulid_memory_tier_key(&contract_paths)?;
    let pulid_contract =
        crate::inference_runtime::cuda::memory_helpers::pulid::memory_strategy::provider_contract(
            &contract_paths,
        )
        .map_err(|error| crate::generation_error("PuLID-FLUX memory contract failed", error))?;
    let runtime_overlay_bytes = pulid_contract.asset_facts.overlay_bytes;
    let mut strategy_spec =
        gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(flux_base.clone()))
            .with_adapters(adapters.clone())
            .with_offload_policy(gen_core::OffloadPolicy::Sequential)
            .with_load_shape(gen_core::LoadShape::DeferredMaterialization);
    strategy_spec.identity = Some(gen_core::IdentityWeights {
        encoder: Some(gen_core::WeightsSource::File(adapter.clone())),
        eva: Some(gen_core::WeightsSource::File(eva.clone())),
        face_dir: Some(gen_core::WeightsSource::Dir(face_dir.clone())),
    });
    strategy_spec.pid = pid_weights.clone();
    let raw_budget = crate::admission::budget::probe_candle_vram_budget(&settings.gpu_id)
        .await
        .ok();
    let predicted_peak = crate::vram_gate::predicted_peak_gb_with_adapter_bytes(
        &request.model_manifest_entry,
        tier,
        runtime_overlay_bytes,
    );
    let artifact_is_certified = candle_certified_artifact_path(
        "flux1_dev",
        settings,
        &flux_base,
        tier,
        &request.model_manifest_entry,
    ) && candle_certified_hf_artifact_path(
        settings,
        PULID_CANDLE_ADAPTER_REPO,
        PULID_CANDLE_ADAPTER_REVISION,
        Path::new(PULID_CANDLE_ADAPTER_FILE),
        &adapter,
    ) && candle_certified_hf_artifact_path(
        settings,
        PULID_CANDLE_MLX_REPO,
        PULID_CANDLE_MLX_REVISION,
        Path::new(PULID_CANDLE_EVA_FILE),
        &eva,
    ) && candle_artifact_path_matches(
        &face_dir,
        &settings.data_dir.join("cache").join("pulid-flux"),
    );
    let pag_workspace_bytes =
        crate::execution_planner::pag_workspace_bytes(width, height, 1, steps, None, pag.as_ref())
            .saturating_add(crate::execution_planner::request_nag_workspace_bytes(
                request, width, height, 1,
            ));
    let exact_replay_pin = request.exact_replay_memory_pin();
    // Native identity residency is included in the dedicated PuLID anchor. The runtime
    // contract also includes it in overlay_bytes, so only charge the uncovered part here.
    let measured_identity_bytes = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .and_then(|store| {
            use sceneworks_core::memory_anchor::{AnchorBackend, ModelQuantKey};
            let anchors = store.anchors_for_model_quant(&ModelQuantKey::image(
                &request.model,
                AnchorBackend::Candle,
                tier,
            ));
            anchors
                .optimized
                .or(anchors.interim_source)
                .or(anchors.resident)
                .and_then(|anchor| anchor.identity_resident_bytes)
        })
        .unwrap_or(0);
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "candle",
        tier,
        width,
        height,
        1,
        1,
        runtime_overlay_bytes
            .saturating_sub(measured_identity_bytes)
            .saturating_add(pag_workspace_bytes),
        "character_image",
        exact_replay_pin.is_some(),
    );
    let reserve_gb = raw_budget.map_or(0.0, crate::vram_gate::ladder_reserve_gb);
    let live_budget_bytes = raw_budget.map(|b| {
        let free_b = crate::admission::budget::gib_to_bytes_rounded(b.free_gb);
        let default_res = crate::admission::budget::gib_to_bytes_rounded(reserve_gb);
        let res = cell_minimum.as_ref().map_or(default_res, |m| {
            m.reserve_rule.resolve_reserve_bytes(default_res)
        });
        free_b.saturating_sub(res)
    });
    let memory_evaluation = if pulid_memory_ladder_eligible(request, use_pid) {
        crate::candle_memory_strategy::evaluate_shared_bespoke_image_with_pag_and_minimum(
            "pulid_flux",
            PULID_CANDLE_MODEL,
            &strategy_spec,
            artifact_is_certified,
            &request.model_manifest_entry,
            tier,
            "character_image",
            Some("identity"),
            gen_core::MemoryGeometry {
                width,
                height,
                batch: 1,
                frames: 1,
                reference_count: 1,
            },
            true,
            false,
            false,
            raw_budget,
            reserve_gb,
            predicted_peak,
            runtime_overlay_bytes,
            gen_core::MemoryCacheState::Cold,
            pulid_contract,
            crate::candle_memory_strategy::PULID_FLUX_REQUEST_EVIDENCE_REVISION,
            pag_workspace_bytes,
            cell_minimum.as_ref(),
        )?
    } else {
        None
    };
    if let Some(warning) = crate::admission::image::below_minimum_warning_for_candle_budget(
        live_budget_bytes,
        cell_minimum.as_ref(),
        exact_replay_pin.as_ref(),
        sceneworks_core::admission::MemoryWarningPhase::Claim,
    ) {
        crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
    }
    if let Some(evaluation) = &memory_evaluation {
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
    }
    let memory_context = memory_evaluation.map(|evaluation| evaluation.context);
    let requests = PulidRequests {
        width,
        height,
        steps,
        guidance,
        id_weight,
        sampler,
        scheduler,
        scheduler_shift,
        pag,
        nag,
        use_pid,
    };
    let planning_work = work.clone();

    // Conditioning-overlay VRAM admission (sc-16069, epic 15448) — the FLUX.1-dev base held co-resident
    // with PuLID's whole identity stack: the ID adapter, the EVA-CLIP vision tower, the BiSeNet face
    // parser, and an opted-in PiD decoder pair. This lane loads through the UNcached `start_gen_stream`
    // with a bespoke `PulidFluxPaths`, so it reaches neither the `generate_candle_stream` `vram_gate` nor
    // the `generator_cache` `apply_residency_policy`; before this it allocated unchecked. Gated here,
    // before the paths are moved into the load closure.
    {
        let mut overlays = vec![adapter.as_path(), eva.as_path(), face_dir.as_path()];
        overlays.extend(crate::conditioning_fit::pid_paths(pid_weights.as_ref()));
        overlays.extend(adapters.iter().map(|adapter| adapter.path.as_path()));
        if let Some(warning) = admit_conditioning_paths(
            settings,
            "PuLID-FLUX",
            "face-identity encoder stack",
            &flux_base,
            &overlays,
            cell_minimum.as_ref(),
            exact_replay_pin.as_ref(),
        )
        .await?
        {
            crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
        }
    }

    // Admitted `LaneHooks` compatibility bridge (`SW-7058`): pending `inference` adding
    // `memory_strategy_contract()` / admitted `load_with_memory_context` to `PulidFluxGenerator`,
    // execute through `PulidFlux::load_with_memory_context_spec` + `generate_with_memory_context*`.
    let (cancel, rx, blocking) = start_gen_stream_with_cancel(
        job.id.clone(),
        "pulid_flux",
        0,
        move |planning_cancel| {
            let paths = PulidFluxPaths {
                flux_base,
                pulid_weights: adapter,
                eva_weights: eva,
                face_dir,
                adapters,
            };
            let plans = plan_pulid_outputs(
                &paths,
                &strategy_spec,
                &requests,
                planning_work,
                &reference,
                planning_cancel,
            )?;
            if planning_cancel.is_cancelled() {
                return Err(WorkerError::Canceled(
                    "PuLID-FLUX generation canceled before load".into(),
                ));
            }
            let model = match memory_context.as_ref() {
                Some(context) => PulidFlux::load_with_memory_context_spec(
                    &paths,
                    context.clone(),
                    &strategy_spec,
                ),
                None => PulidFlux::load_with_memory_spec(
                    &paths,
                    gen_core::GenerationMemory::default(),
                    &strategy_spec,
                ),
            }
            .map_err(|error| crate::generation_error("PuLID-FLUX load failed", error))?;
            // Attach the optional PiD decoder (sc-8044): `Some` only when opted in AND snapshots cached.
            let model = match &pid_weights {
                Some(pid) => model.with_pid(pid).map_err(|error| {
                    crate::generation_error("PuLID-FLUX PiD decoder load failed", error)
                })?,
                None => model,
            };
            // Guard the loaded model BEFORE anything below can exit with `?` (a poisoned scorer build
            // included): a classified fault then forgets it instead of running its destructor.
            let model = crate::DeviceOwned::new(model);
            // Build the per-job identity-likeness scorer ONCE here (on the blocking thread where the
            // `!Send` face stack is allowed), embedding the source identity face a single time and
            // reusing it across every output (sc-4411 caching AC). `None` ⇒ non-fatal staging /
            // construction failure ⇒ scores omitted; the generation still renders.
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some(source)) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            Ok((model, reference, plans, scorer, memory_context, requests))
        },
        move |(model, reference, plans, scorer, memory_context, requests), tx, cancel| {
            drive_gen_items_scored(
                tx.clone(),
                work,
                move |index, (seed, prompt), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    let req = requests.request(seed, prompt, &preview, &cancel);
                    let render_plan = plans.get(index).ok_or_else(|| {
                        WorkerError::Engine(format!(
                            "PuLID-FLUX: no pre-load render plan for output {index}"
                        ))
                    })?;
                    let generated = match memory_context.as_ref() {
                        Some(context) => model.generate_with_memory_context_with_execution_report(
                            context,
                            &req,
                            &reference,
                            render_plan,
                            &mut *on_progress,
                        ),
                        None => model.generate_with_execution_report(
                            &req,
                            &reference,
                            render_plan,
                            &mut *on_progress,
                        ),
                    };
                    let completed = match generated {
                        Ok(completed) => completed,
                        // A poisoned process keeps its fatal class even when cancellation raced it.
                        Err(error @ gen_core::Error::ProcessPoisoned(_)) => {
                            return Err(super::render::generation_error(
                                "PuLID-FLUX generation failed",
                                error,
                            ));
                        }
                        Err(_) if cancel.is_cancelled() => return Ok(None),
                        Err(error) => {
                            return Err(super::render::generation_error(
                                "PuLID-FLUX generation failed",
                                error,
                            ));
                        }
                    };
                    let out = match completed.generation.output {
                        Some(GenerationOutput::Images(mut images)) if images.len() == 1 => {
                            images.remove(0)
                        }
                        _ => {
                            return Err(WorkerError::Engine(
                                "PuLID-FLUX returned an incomplete image".into(),
                            ))
                        }
                    };
                    let mut facts = crate::JsonObject::new();
                    facts.insert(
                        "workerExecutionReport".into(),
                        serde_json::to_value(completed.execution).map_err(WorkerError::Json)?,
                    );
                    super::lane_controls::record_pag_execution_report(
                        &mut facts,
                        completed.generation.pag.as_ref(),
                    );
                    super::lane_controls::record_nag_execution_report(
                        &mut facts,
                        completed.generation.nag.as_ref(),
                    );
                    let _ = tx.blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                    // Score this finished image against the cached source embedding (sc-4411). The Image
                    // build + pixel clone is paid ONLY when a scorer exists; a non-frontal / no-face result
                    // records an honest detected:false N/A, `None` scorer ⇒ field omitted.
                    let face_likeness = scorer
                        .as_ref()
                        .map(|scorer| {
                            crate::face_likeness::score_generated_image(
                                Some(scorer),
                                &Image {
                                    width: out.width,
                                    height: out.height,
                                    pixels: out.pixels.clone(),
                                },
                                Some(likeness_source_ref.as_str()),
                            )
                        })
                        .transpose()?
                        .flatten();
                    Ok(Some((
                        seed,
                        out.width,
                        out.height,
                        out.pixels,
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
        PULID_CANDLE_ENGINE,
        &raw_settings,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn legacy_cfg_start_is_recorded_as_inactive_on_candle() {
        let payload = json!({"projectId":"p", "model":PULID_CANDLE_MODEL,
            "mode":"character_image", "referenceAssetId":"face", "advanced":{"timestepToStartCfg":7}});
        let payload = payload.as_object().unwrap();
        let request = ImageRequest::from_resolved(payload, payload).unwrap();
        let raw = pulid_candle_raw_settings(&request, PULID_CANDLE_FLUX_REPO, 30, 4.0, 1.0);
        assert_eq!(raw["timestepToStartCfg"], json!(7));
        assert_eq!(raw["timestepToStartCfgApplied"], json!(false));
    }

    #[test]
    fn conditional_base_prefers_external_model_path_then_the_selected_tier() {
        super::super::render::flux1_conditional_route_tests::assert_conditional_base_resolution(
            "PuLID-FLUX (Candle)",
            json!({
                "projectId": "p", "model": "pulid_flux_dev", "prompt": "a portrait", "count": 1,
                "mode": "character_image", "referenceAssetId": "asset_1"
            }),
            PULID_CANDLE_FLUX_REPO,
            resolve_pulid_candle_base,
        );
    }

    /// SW-6936: a load contract the provider refuses fails while compiling the pre-load plans, as a
    /// payload error the job reports, before any weights open.
    #[test]
    fn preload_plan_refusals_are_payload_errors_before_load() {
        let root = tempfile::tempdir().expect("pulid fixture");
        let base = root.path().join("base");
        let paths = PulidFluxPaths {
            flux_base: base.clone(),
            pulid_weights: root.path().join("pulid.safetensors"),
            eva_weights: root.path().join("eva.safetensors"),
            face_dir: root.path().join("face"),
            adapters: Vec::new(),
        };
        let requests = PulidRequests {
            width: 512,
            height: 512,
            steps: 20,
            guidance: 4.0,
            id_weight: 1.0,
            sampler: None,
            scheduler: None,
            scheduler_shift: None,
            pag: None,
            nag: None,
            use_pid: false,
        };
        let reference = Image {
            width: 64,
            height: 64,
            pixels: vec![0; 64 * 64 * 3],
        };
        let identity = gen_core::IdentityWeights {
            encoder: Some(gen_core::WeightsSource::File(paths.pulid_weights.clone())),
            eva: Some(gen_core::WeightsSource::File(paths.eva_weights.clone())),
            face_dir: Some(gen_core::WeightsSource::Dir(paths.face_dir.clone())),
        };
        let base_spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(base.clone()));
        let mut mixed = base_spec
            .clone()
            .with_control(gen_core::WeightsSource::File(paths.pulid_weights.clone()));
        mixed.identity = Some(identity);
        for (case, spec) in [
            ("missing identity overlay", base_spec),
            ("mixed identity + control", mixed),
        ] {
            match plan_pulid_outputs(
                &paths,
                &spec,
                &requests,
                vec![(7, "a portrait".to_owned())],
                &reference,
                &gen_core::CancelFlag::new(),
            ) {
                Err(WorkerError::InvalidPayload(message)) => assert!(
                    message.contains("cannot compile render plan before load"),
                    "{case}: {message}"
                ),
                other => panic!("{case}: expected a pre-load payload refusal, got {other:?}"),
            }
        }
    }

    fn request(loras: Value) -> ImageRequest {
        ImageRequest::from_payload(
            &json!({
                "projectId": "project",
                "model": PULID_CANDLE_MODEL,
                "mode": "character_image",
                "referenceAssetId": "face",
                "loras": loras,
            })
            .as_object()
            .cloned()
            .expect("object"),
        )
    }

    #[test]
    fn memory_ladder_requires_exact_non_pid_non_lora_identity_route() {
        let exact = request(json!([]));
        assert!(pulid_memory_ladder_eligible(&exact, false));
        assert!(!pulid_memory_ladder_eligible(&exact, true));

        let with_lora = request(json!([{"path": "style.safetensors", "weight": 0.7}]));
        assert!(!pulid_memory_ladder_eligible(&with_lora, false));
    }

    #[test]
    fn memory_tier_comes_from_packed_config_not_directory_name() {
        let temp = tempfile::tempdir().expect("tempdir");
        let app_managed = temp.path().join("my-custom-flux-install");
        std::fs::create_dir_all(app_managed.join("transformer")).expect("transformer dir");
        std::fs::write(
            app_managed.join("transformer/config.json"),
            r#"{"quantization":{"bits":4,"group_size":64}}"#,
        )
        .expect("packed config");
        let paths = PulidFluxPaths {
            flux_base: app_managed,
            pulid_weights: temp.path().join("pulid.safetensors"),
            eva_weights: temp.path().join("eva.safetensors"),
            face_dir: temp.path().join("face"),
            adapters: Vec::new(),
        };

        assert_eq!(pulid_memory_tier_key(&paths).expect("q4 tier"), "q4");
    }
}
