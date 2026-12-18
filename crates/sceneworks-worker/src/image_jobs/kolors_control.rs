use super::adapters::resolve_adapters;
use super::artifact_resolution::standard_tier_dir_for_repo;
use super::candle_strict_control::{
    completed_control_image, start_admitted_strict_control_stream, AdmittedCandleStrictControl,
    StrictControlStreamContext,
};
use super::conditioning::pose_entries;
use super::load_spec::candle_artifact_path_matches;
use super::load_spec::candle_certified_hf_artifact_path;
use super::memory::candle_resolved_tier_key;
use super::pid::pid_effective_dims;
use super::pid::pid_output_tier;
use super::pid::resolve_pid_weights;
use super::run_candle_strict_control;
use super::sampling::curated_image_menu;
use super::sampling::normalize_sampling_knob;
use super::sampling::read_resolved_image_sampling_knobs;
use super::sampling::resolved_option_or_manifest_f32;
use super::sampling::resolved_option_or_manifest_u32;
use super::strict_control::trusted_control_weight_revision;
use super::CancelFlag;
use super::CandleStrictControl;
use super::Image;
use super::ImagePlan;
use super::ImageRequest;
use super::KolorsControl;
use super::KolorsControlPaths;
use super::KolorsControlRequest;
use super::Progress;
use crate::conditioning_fit::{ConditioningAdmission, ConditioningFootprint};
use crate::ensure_hf_cached_file;
use crate::resolve_app_managed_model_dir;
use crate::safe_weight_filename;
use crate::ApiClient;
use crate::DownloadContext;
use crate::JobSnapshot;
use crate::Path;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;

// Candle (Windows/CUDA) Kolors ControlNet (strict pose) route (sc-5489, epic 5480; sc-8823 driver route)
// — `kolors` + `advanced.poses` off-Mac via `runtime_cuda::providers::kolors::KolorsControl`. The Kolors sibling of the
// candle Qwen strict-control path (qwen_control.rs): one image per pose, each conditioned on a full DWPose
// skeleton (rendered cross-platform by `openpose_skeleton::draw_wholebody`) fed to the
// `Kwai-Kolors/Kolors-ControlNet-Pose` branch, whose residuals are added into the vendored SDXL UNet the
// Kolors IP-Adapter lane (kolors_ipadapter.rs) already stands on.
//
// **Pose-only, routed through the shared driver (sc-8823).** Like the qwen/zimage/flux2/flux1 candle
// lanes, this lane implements [`CandleStrictControl`] and hands off to [`run_candle_strict_control`], so
// it inherits the SAME `advanced.controlMode` validation against [`STRICT_CONTROL_ENGINES`]. The Kolors
// `kolors_control` row lists `{Pose}` ONLY (the Kolors-ControlNet-Pose branch is a DWPose-skeleton
// ControlNet, not an input-agnostic Fun-Union VACE engine), so a `controlMode = canny | depth` job is
// REJECTED with a clear error instead of silently rendering a pose skeleton (the old bespoke scaffold
// never validated the mode). The pose path (no `controlMode`) is byte-preserved.
//
// **Candle-only.** macOS keeps the MLX Kolors ControlNet path; the candle `KolorsControl` is a bespoke
// provider, so this whole file is gated to the Windows/CUDA candle build (the module declaration in image_jobs.rs
// carries the cfg). It is a child module of the `image_jobs` module, so it shares that module's imports
// (`parse_poses`/`pose_entries`/`Settings`/`WorkerResult`/`huggingface_snapshot_dir`/
// `ensure_hf_cached_file`/`start_gen_stream`/… all in scope unqualified).

/// Default Kolors ControlNet (pose) weights — same repo/file the MLX path uses. The repo ships the
/// `.safetensors` on `main` (no `refs/pr` dance, unlike the Kolors IP-Adapter).
const KOLORS_CONTROL_REPO: &str = "Kwai-Kolors/Kolors-ControlNet-Pose";
const KOLORS_CONTROL_FILE: &str = "diffusion_pytorch_model.safetensors";
/// Pinned revision for the default `KOLORS_CONTROL_REPO` (sc-9879, F-077 follow-up). Fetching the
/// mutable `main` branch means a re-push (or a compromised token) could silently swap the ControlNet
/// checkpoint we load; pin the exact commit for defense-in-depth (mirrors sc-8879/sc-9682). Registered
/// overlays carry their own catalog-authorized immutable revision. HF's tree API still reports the
/// file's `lfs.oid`, which `ensure_hf_cached_file` verifies.
#[cfg(test)]
pub(super) const KOLORS_CONTROL_REVISION: &str = "83e35a8033a89d2e75044b412d0e2474111578f7";
/// The Kolors base diffusers repo when the manifest omits `repo`.
const KOLORS_CONTROL_DEFAULT_REPO: &str = KOLORS_BASE_REPO;
const KOLORS_BASE_REPO: &str = "SceneWorks/kolors-mlx";
const KOLORS_BASE_REVISION: &str = "aadbd49f53b66a33ef1be09384eac409cbc44061";
/// ControlNet conditioning-scale default (the strict-pose tier).
const KOLORS_CONTROL_DEFAULT_SCALE: f32 = 1.0;
/// Denoise-steps default (Kolors production — diffusers `KolorsPipeline`).
const KOLORS_CONTROL_DEFAULT_STEPS: u32 = 50;
/// CFG default (Kolors production guidance).
const KOLORS_CONTROL_DEFAULT_GUIDANCE: f32 = 5.0;
/// The adapter/engine id recorded on candle Kolors control assets (distinct from the txt2img
/// `candle_kolors` lane and the `candle_kolors_ipadapter` reference lane).
pub(super) const KOLORS_CONTROL_ENGINE: &str = "candle_kolors_control";

/// Model ids the candle Kolors ControlNet route accepts.
fn is_kolors_control_model(model: &str) -> bool {
    model == "kolors"
}

/// Resolve the Kolors base (diffusers) snapshot: an explicit `modelPath` (advanced or manifest) → the HF
/// cache snapshot for the manifest `repo` (default `Kwai-Kolors/Kolors-diffusers`). `None` ⇒ not present
/// locally (the candle lane refuses the job; no fallback is attempted). Mirrors
/// `resolve_kolors_ipadapter_base`.
fn resolve_kolors_control_base(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PathBuf>> {
    if let Some(path) = super::artifact_resolution::model_path_override(request) {
        return resolve_app_managed_model_dir(settings, &path, "Kolors control modelPath")
            .map(Some);
    }
    Ok(standard_tier_dir_for_repo(
        settings,
        request,
        KOLORS_BASE_REPO,
        crate::model_jobs::huggingface_pinned_snapshot_dir(
            &settings.data_dir,
            KOLORS_BASE_REPO,
            KOLORS_BASE_REVISION,
        ),
    ))
}

/// True when this is a candle-eligible Kolors strict-pose job: `kolors` with a non-empty
/// `advanced.poses`, not edit mode, whose base resolves locally. Mirrors
/// `jobs_store::kolors_control_candle_eligible` so the worker and router agree.
pub(super) fn kolors_control_available(request: &ImageRequest, settings: &Settings) -> bool {
    kolors_control_available_with_pose_count(request, settings, pose_entries(request).len())
}

pub(super) fn kolors_control_available_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> bool {
    kolors_control_available_with_pose_count(execution, settings, execution.pose_source_count())
}

fn kolors_control_available_with_pose_count(
    request: &ImageRequest,
    settings: &Settings,
    pose_count: usize,
) -> bool {
    is_kolors_control_model(&request.model)
        && request.mode != "edit_image"
        && pose_count > 0
        && matches!(resolve_kolors_control_base(request, settings), Ok(Some(_)))
}

/// Resolve denoise steps: `advanced.steps` (clamped 1..=80) → manifest `steps` → default (50).
fn kolors_control_steps(request: &ImageRequest) -> u32 {
    resolved_option_or_manifest_u32(request, "steps", KOLORS_CONTROL_DEFAULT_STEPS, 1..=80)
}

/// Resolve guidance: `advanced.guidanceScale` → manifest `guidanceScale` → default (5.0), clamped.
fn kolors_control_guidance(request: &ImageRequest) -> f32 {
    resolved_option_or_manifest_f32(
        request,
        "guidanceScale",
        KOLORS_CONTROL_DEFAULT_GUIDANCE,
        0.0..=30.0,
    )
}

/// The (repo, filename) of the ControlNet weights — `advanced.controlWeights.{repo,filename}` overrides,
/// else the Kolors-ControlNet-Pose default (parity with the MLX `resolve_control_weights_for`).
/// The payload filename must be a plain component (sc-8821 / F-019).
pub(super) fn kolors_control_repo_file(request: &ImageRequest) -> WorkerResult<(String, String)> {
    let cw = super::strict_control::resolved_control_weights(request);
    let pick = |key: &str, default: &str| {
        cw.and_then(|fields| match key {
            "repo" => fields.repo.valid_trimmed(),
            "filename" => fields.filename.valid_trimmed(),
            _ => None,
        })
        .unwrap_or(default)
        .to_owned()
    };
    let repo = pick("repo", KOLORS_CONTROL_REPO);
    let file = safe_weight_filename(
        &pick("filename", KOLORS_CONTROL_FILE),
        "advanced.controlWeights.filename",
    )?;
    trusted_control_weight_revision(request, KOLORS_CONTROL_ENGINE_ID, &repo, &file)?;
    Ok((repo, file))
}

/// Resolve the Kolors ControlNet weight **file** the `KolorsControl` provider loads, downloading on first
/// use. Only the registered immutable revision's HF snapshot or revision-keyed app cache may resolve;
/// arbitrary env/main sources are outside the optimized receipt boundary.
async fn ensure_kolors_control_weights(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &ImageRequest,
) -> WorkerResult<PathBuf> {
    let (repo, file) = kolors_control_repo_file(request)?;
    let revision =
        trusted_control_weight_revision(request, KOLORS_CONTROL_ENGINE_ID, &repo, &file)?;
    if request.portable_aux.has_paths() {
        return request
            .portable_aux
            .path("strict_control")
            .map(std::path::Path::to_path_buf)
            .ok_or_else(|| {
                WorkerError::InvalidPayload("missing bound Kolors ControlNet source".to_owned())
            });
    }
    if let Some(snapshot) =
        crate::model_jobs::huggingface_pinned_snapshot_dir(&settings.data_dir, &repo, &revision)
    {
        let f = snapshot.join(&file);
        if f.is_file() {
            return Ok(f);
        }
    }
    let client = crate::downloads::streaming_download_client();
    let context = DownloadContext {
        api,
        client: &client,
        settings,
        job_id: &job.id,
        cancel_message: "Kolors strict-pose generation canceled while fetching control weights.",
        fresh_download: false,
    };
    let dst = settings
        .data_dir
        .join("cache")
        .join("controlnet-kolors")
        .join(&revision)
        .join(&file);
    // Pin the exact commit for the default control repo so `main` moving under us can't swap the
    // ControlNet checkpoint (sc-9879). Registered overlays carry their own immutable pin.
    ensure_hf_cached_file(&context, &repo, &revision, &file, &dst).await?;
    Ok(dst)
}

/// The [`STRICT_CONTROL_ENGINES`] catalog id this candle lane validates `advanced.controlMode` against —
/// the `kolors_control` row, whose `supported_kinds` is `{Pose}` ONLY (sc-8823). The Kolors lane rides the
/// `Kwai-Kolors/Kolors-ControlNet-Pose` DWPose-skeleton branch (NOT a Fun-Union input-agnostic VACE
/// engine), so a `controlMode = canny | depth` request is REJECTED by the shared driver rather than
/// silently rendered as a pose skeleton.
pub(super) const KOLORS_CONTROL_ENGINE_ID: &str = "kolors_control";

/// The per-lane half of the candle Kolors strict-control [`CandleStrictControl`] driver (sc-8304 /
/// sc-8823): the resolved base + Kolors-ControlNet-Pose weight paths + the request numerics (Kolors runs
/// true CFG, so it carries a negative prompt + guidance, plus the curated unified-sampler selection). It
/// is moved onto the blocking thread, loaded once, and drives every pose. `KolorsControl::generate` takes
/// `&self`, so `generate_one` borrows the model immutably.
pub(super) struct KolorsStrictControl {
    kolors_base: PathBuf,
    controlnet: PathBuf,
    prompt: String,
    negative: String,
    width: u32,
    height: u32,
    steps: u32,
    guidance: f32,
    control_scale: f32,
    /// Curated unified-sampler selection (epic 7114). Already normalized against the curated menu in the
    /// async preamble; `None` keeps the native leading-Euler default byte-exact.
    sampler: Option<String>,
    scheduler: Option<String>,
    /// Per-generation PiD decoder weights (epic 7840, sc-8044): `Some` only when opted in (`advanced.usePid`)
    /// AND the `sdxl` PiD + Gemma snapshots are cached (Kolors composes the SDXL VAE). Threaded into
    /// `with_pid` at load; `use_pid` on the request is `is_some()`. `None` ⇒ native SDXL VAE decode.
    pid: Option<gen_core::PidWeights>,
    adapters: Vec<gen_core::AdapterSpec>,
    memory_context: gen_core::MemoryRunContext,
}

#[cfg(test)]
pub(super) fn kolors_strict_control_test_fixture(path: PathBuf) -> KolorsStrictControl {
    KolorsStrictControl {
        kolors_base: path.clone(),
        controlnet: path,
        prompt: "p".to_owned(),
        negative: "n".to_owned(),
        width: 512,
        height: 512,
        steps: 50,
        guidance: 5.0,
        control_scale: 1.0,
        sampler: None,
        scheduler: None,
        pid: None,
        adapters: Vec::new(),
        memory_context: gen_core::MemoryRunContext {
            selection: gen_core::MemorySelection {
                strategy: gen_core::MemoryStrategy::Resident,
                parameters: Default::default(),
                tier: gen_core::MemoryNumericTier {
                    precision: gen_core::Precision::Bf16,
                    quant: None,
                    component_precision_floors: &[],
                },
            },
            optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: String::new(),
            load_shape: gen_core::LoadShape::EagerMaterialization,
            mode: gen_core::MemoryMode::TextToImage,
            has_reference: false,
            use_pid: false,
            has_phases: false,
            geometry: gen_core::MemoryGeometry {
                width: 512,
                height: 512,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            reference_resources: None,
            overlay: None,
            budget: gen_core::MemoryBudget {
                total_bytes: 1,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1,
            cache_state: gen_core::MemoryCacheState::Cold,
            evidence_revision: "test-fixture".to_owned(),
            low_res_start: None,
        },
    }
}

impl CandleStrictControl for KolorsStrictControl {
    fn engine_id(&self) -> &'static str {
        KOLORS_CONTROL_ENGINE_ID
    }

    fn engine_label(&self) -> &'static str {
        KOLORS_CONTROL_ENGINE
    }

    fn stream_tag(&self) -> &'static str {
        "kolors_control"
    }

    fn out_width(&self) -> u32 {
        self.width
    }

    fn out_height(&self) -> u32 {
        self.height
    }

    /// The Kolors base tier dir + the ControlNet overlay, plus the PiD decoder pair when this
    /// generation opted in — every path [`Self::load`] holds co-resident (sc-16069).
    fn conditioning_admission(&self) -> ConditioningAdmission {
        let mut overlays = vec![self.controlnet.as_path()];
        overlays.extend(crate::conditioning_fit::pid_paths(self.pid.as_ref()));
        overlays.extend(self.adapters.iter().map(|adapter| adapter.path.as_path()));
        ConditioningAdmission::Floor(ConditioningFootprint::from_paths(
            "Kolors",
            "strict-pose ControlNet branch",
            &self.kolors_base,
            &overlays,
        ))
    }

    fn start_stream(
        self,
        ctx: StrictControlStreamContext,
    ) -> (
        CancelFlag,
        tokio::sync::mpsc::Receiver<super::stream::GenEvent>,
        tokio::task::JoinHandle<WorkerResult<()>>,
    ) {
        start_admitted_strict_control_stream(self, ctx)
    }
}

// Admitted `LaneHooks` compatibility bridge pending `inference` adding `memory_strategy_contract()`
// / admitted `load_with_memory_context` to `KolorsControlGenerator` (`SW-7058`).
impl AdmittedCandleStrictControl for KolorsStrictControl {
    type Model = KolorsControl;

    fn load(&self) -> WorkerResult<Self::Model> {
        let paths = KolorsControlPaths {
            kolors_base: self.kolors_base.clone(),
            controlnet: self.controlnet.clone(),
            adapters: self.adapters.clone(),
        };
        KolorsControl::load_with_memory_context_and_pid(
            &paths,
            self.pid.as_ref(),
            self.memory_context.clone(),
        )
        .map_err(|error| crate::generation_error("Kolors strict-pose control load failed", error))
    }

    fn generate_one(
        &self,
        model: &Self::Model,
        control: &Image,
        // This lane renders without a pre-load plan (`requires_preload_plan` is false).
        _plan: Option<&gen_core::RenderPlan>,
        seed: u64,
        cancel: &CancelFlag,
        // `KolorsControlRequest` has no `preview` field yet — candle Kolors is not preview-wired
        // upstream (epic 16948 Tier 1, sc-16954, which covers SDXL + kolors + instantid). `no_candle_image_lane_defaults_its_preview_sink`
        // sweeps this file, so the guard fails the moment the field appears without being fed.
        preview: &gen_core::PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> WorkerResult<super::candle_strict_control::CompletedControlImage> {
        let req = KolorsControlRequest {
            nag: None,
            prompt: self.prompt.clone(),
            negative: self.negative.clone(),
            width: self.width,
            height: self.height,
            steps: self.steps as usize,
            guidance: self.guidance,
            control_scale: self.control_scale,
            seed,
            sampler: self.sampler.clone(),
            scheduler: self.scheduler.clone(),
            // PiD opt-in (sc-8044): in lockstep with the `with_pid` load — `is_some()` ⇒ decoder loaded.
            use_pid: self.pid.is_some(),
            preview: preview.clone(),
            cancel: cancel.clone(),
        };
        let completed = model
            .generate_with_memory_context_with_execution_report(
                &self.memory_context,
                &req,
                control,
                on_progress,
            )
            .map_err(|error| {
                super::render::generation_error("Kolors strict-pose generation failed", error)
            })?;
        completed_control_image(completed)
    }
}

/// Real candle Kolors strict-pose generation: one image per pose, each conditioned on a full DWPose
/// skeleton. Resolves the Kolors base + Kolors-ControlNet-Pose weights, then hands a [`KolorsStrictControl`]
/// to the shared [`run_candle_strict_control`] driver (validation against the `kolors_control` pose-only
/// `supported_kinds`, per-pose preprocessing, identity-likeness scoring, streaming). A `controlMode =
/// canny | depth` request is REJECTED by the driver (Kolors is pose-only) instead of silently rendering a
/// pose skeleton (sc-8823). The pose path is byte-preserved.
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_candle_kolors_control_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    execution: &super::conditioning::ResolvedImageExecution,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    request
        .reject_active_pag("Kolors pose control")
        .map_err(WorkerError::InvalidPayload)?;
    request
        .reject_active_nag("Kolors pose control")
        .map_err(WorkerError::InvalidPayload)?;
    request
        .reject_chained_denoise_passes("Kolors pose control")
        .map_err(WorkerError::InvalidPayload)?;
    let kolors_base = resolve_kolors_control_base(request, settings)?.ok_or_else(|| {
        WorkerError::InvalidPayload("Kolors base (Kolors-diffusers) weights not found".to_owned())
    })?;
    let controlnet = ensure_kolors_control_weights(api, settings, job, request).await?;

    let steps = kolors_control_steps(request);
    let guidance = kolors_control_guidance(request);
    let control_scale = super::sampling::resolved_f32_clamped(
        request,
        "controlScale",
        KOLORS_CONTROL_DEFAULT_SCALE,
        0.0..=2.0,
    );
    // Curated unified-sampler selection (epic 7114, sc-7432): the candle `KolorsControl` provider honors
    // a curated solver/scheduler via the shared `denoise_curated` primitive (#130). Read + N3-normalize
    // against the shared curated menu (an unknown name drops to the engine default + emits an event).
    // N1: unset ⇒ `None` ⇒ the native leading-Euler default loop runs byte-exact.
    let (curated_samplers, curated_schedulers) = curated_image_menu();
    let (sampler, scheduler, _shift) = read_resolved_image_sampling_knobs(request);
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
        .unwrap_or_else(|| {
            crate::engines::default_repo_for(&request.model).unwrap_or(KOLORS_CONTROL_DEFAULT_REPO)
        })
        .to_owned();

    let pose_count = pose_entries(request).len();
    // Per-generation PiD decode (epic 7840, sc-8044): resolve the `sdxl` PiD student + Gemma when
    // `advanced.usePid` is set and the snapshots are cached; else `None` → native SDXL VAE.
    let pid_weights = resolve_pid_weights(request, &settings.data_dir, &request.model)?;
    let use_pid = pid_weights.is_some();
    // PiD output tier (sc-10054): 2K caps the effective base so PiD's fixed 4× lands on ~2048 (default
    // 4K/native leaves the requested dims untouched). The shared driver renders the control map at these
    // same dims (via `out_width`/`out_height`), keeping control + latent aligned.
    let (width, height) = pid_effective_dims(
        request.width,
        request.height,
        use_pid,
        pid_output_tier(request),
    );
    let mut raw_settings = super::tier_resolver::control_raw_settings(
        request,
        &repo,
        steps,
        control_scale,
        pose_count,
        super::tier_resolver::ControlBackend::Candle,
        Some(guidance),
        Some(KOLORS_CONTROL_ENGINE),
    );
    // Mark PiD output on the sidecar (NSCLv1 NC flows to PiD output); record whether PiD actually ran.
    raw_settings.insert("usePid".to_owned(), Value::Bool(use_pid));

    let adapters = resolve_adapters(request, settings)?;
    let contract_paths = KolorsControlPaths {
        kolors_base: kolors_base.clone(),
        controlnet: controlnet.clone(),
        adapters: adapters.clone(),
    };
    let tier = candle_resolved_tier_key(request, &kolors_base, false);
    let contract =
        crate::inference_runtime::cuda::memory_helpers::kolors::memory_strategy::provider_contract_for_control(
            &contract_paths,
            pid_weights.as_ref(),
        )
        .map_err(|error| crate::generation_error("Kolors control memory contract failed", error))?;
    let overlay_receipt = crate::candle_memory_strategy::kolors_overlay_receipt_identity(
        KOLORS_CONTROL_ENGINE,
        &contract,
        use_pid,
    )?
    .ok_or_else(|| {
        WorkerError::InvalidPayload(
            "Kolors control provider omitted its exact overlay receipt".into(),
        )
    })?;
    let mut strategy_spec =
        gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(kolors_base.clone()))
            .with_adapters(adapters.clone())
            .with_control(gen_core::WeightsSource::File(controlnet.clone()));
    if let Some(pid) = pid_weights.as_ref() {
        strategy_spec = strategy_spec.with_pid(pid.checkpoint.clone(), pid.gemma.clone());
    }
    let raw_budget = crate::admission::budget::probe_candle_vram_budget(&settings.gpu_id)
        .await
        .ok();
    let predicted_peak = crate::vram_gate::predicted_peak_gb(&request.model_manifest_entry, tier);
    let (control_repo, control_file) = kolors_control_repo_file(request)?;
    let control_revision = trusted_control_weight_revision(
        request,
        KOLORS_CONTROL_ENGINE_ID,
        &control_repo,
        &control_file,
    )?;
    let pinned_control = candle_certified_hf_artifact_path(
        settings,
        &control_repo,
        &control_revision,
        Path::new(&control_file),
        &controlnet,
    );
    let revision_cache = settings
        .data_dir
        .join("cache")
        .join("controlnet-kolors")
        .join(&control_revision)
        .join(&control_file);
    let artifact_is_certified = candle_certified_hf_artifact_path(
        settings,
        KOLORS_BASE_REPO,
        KOLORS_BASE_REVISION,
        Path::new(tier),
        &kolors_base,
    ) && (pinned_control
        || candle_artifact_path_matches(&controlnet, &revision_cache));
    let exact_replay_pin = request.exact_replay_memory_pin();
    let overlay_bytes = crate::admission::image::request_overlay_bytes_for_minimum(
        &request.loras,
        Some(&strategy_spec),
    );
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "candle",
        tier,
        width,
        height,
        1,
        0,
        overlay_bytes,
        &request.mode,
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
    let memory_evaluation =
        crate::candle_memory_strategy::evaluate_shared_bespoke_image_with_minimum(
            KOLORS_CONTROL_ENGINE,
            "kolors",
            &strategy_spec,
            artifact_is_certified,
            &request.model_manifest_entry,
            tier,
            &request.mode,
            Some("control"),
            gen_core::MemoryGeometry {
                width,
                height,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            false,
            use_pid,
            false,
            raw_budget,
            reserve_gb,
            predicted_peak,
            0,
            gen_core::MemoryCacheState::Cold,
            contract,
            crate::candle_memory_strategy::KOLORS_REQUEST_EVIDENCE_REVISION,
            cell_minimum.as_ref(),
        )?
        .ok_or_else(|| {
            crate::admission::refusal_to_worker_error(
                sceneworks_core::admission::AdmissionRefusal::unpriced_recipe(
                    sceneworks_core::admission::AdmissionPhase::Plan,
                    "kolors_control",
                    sceneworks_core::admission::BudgetDomain::DeviceVram,
                    vec![tier.to_owned()],
                    Vec::new(),
                    "Kolors control request has no exact authoritative memory candidate; refusing before load",
                ),
            )
        })?;
    if let Some(warning) = crate::admission::image::below_minimum_warning_for_candle_budget(
        live_budget_bytes,
        cell_minimum.as_ref(),
        exact_replay_pin.as_ref(),
        sceneworks_core::admission::MemoryWarningPhase::Claim,
    ) {
        crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
    }
    sceneworks_core::admission::stamp_memory_strategy_rung(
        &mut raw_settings,
        memory_evaluation.context.selection.strategy,
        "candle",
        Some(tier),
        Some(memory_evaluation.context.predicted_peak_bytes),
    );
    raw_settings.insert(
        "memoryEvidenceRevision".to_owned(),
        Value::String(memory_evaluation.context.evidence_revision.clone()),
    );
    raw_settings.insert("memoryReceipt".to_owned(), Value::String(overlay_receipt));
    tracing::info!(
        event = "image_memory_strategy_selected",
        route = KOLORS_CONTROL_ENGINE,
        actual_tier = tier,
        mode = request.mode.as_str(),
        reference_count = 0,
        use_pid,
        overlay = memory_evaluation.context.overlay.as_deref().unwrap_or("none"),
        strategy = ?memory_evaluation.context.selection.strategy,
        predicted_peak_bytes = memory_evaluation.context.predicted_peak_bytes,
        evidence_revision = %memory_evaluation.context.evidence_revision,
        "Kolors control exact receipt-backed memory strategy selected"
    );
    crate::emit_event(
        "image_memory_strategy_selected",
        json!({
            "backend": "candle",
            "route": KOLORS_CONTROL_ENGINE,
            "actualTier": tier,
            "mode": request.mode,
            "referenceCount": 0,
            "geometry": { "width": width, "height": height, "batch": 1, "frames": 1 },
            "usePid": use_pid,
            "overlay": memory_evaluation.context.overlay.clone(),
            "strategy": format!("{:?}", memory_evaluation.context.selection.strategy),
            "predictedPeakBytes": memory_evaluation.context.predicted_peak_bytes,
            "evidenceRevision": memory_evaluation.context.evidence_revision.clone(),
        }),
    );
    let provider = KolorsStrictControl {
        kolors_base,
        controlnet,
        prompt: request.prompt.clone(),
        negative: request.negative_prompt.clone(),
        width,
        height,
        steps,
        guidance,
        control_scale,
        sampler,
        scheduler,
        pid: pid_weights,
        adapters,
        memory_context: memory_evaluation.context,
    };

    run_candle_strict_control(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        provider,
        raw_settings,
        execution,
        asset_writes,
    )
    .await
}
