use super::adapters::resolve_adapters;
use super::artifact_resolution::standard_tier_dir_for_repo;
use super::candle_strict_control::{
    completed_control_image, start_admitted_strict_control_stream, AdmittedCandleStrictControl,
    StrictControlStreamContext,
};
use super::conditioning::pose_entries;
use super::load_policy::apply_candle_image_load_shape;
use super::load_spec::candle_artifact_path_matches;
use super::load_spec::candle_certified_artifact_path;
use super::load_spec::candle_pinned_hf_artifact_path;
use super::run_candle_strict_control;
use super::sampling::resolved_option_or_manifest_f32;
use super::sampling::resolved_option_or_manifest_u32;
use super::strict_control::control_kind_label;
use super::strict_control::requested_control_kind;
use super::strict_control::trusted_control_weight_revision;
use super::CancelFlag;
use super::CandleStrictControl;
use super::Flux1ControlPaths;
use super::Flux1ControlRequest;
use super::Flux1DevControl;
use super::Image;
use super::ImagePlan;
use super::ImageRequest;
use super::Progress;
use crate::conditioning_fit::{ConditioningAdmission, ConditioningFootprint};
use crate::ensure_hf_cached_file;
use crate::huggingface_snapshot_dir;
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
#[cfg(test)]
use serde_json::json;

pub(super) fn flux1_control_adapter_source_bytes(
    adapters: &[gen_core::AdapterSpec],
) -> WorkerResult<u64> {
    gen_core::adapter_stack_resident_bytes(adapters, gen_core::AdapterResidencyMode::Additive)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(
                "FLUX.1 control cannot determine the resident size of the requested adapter stack."
                    .to_owned(),
            )
        })
}

// Candle (Windows/CUDA) FLUX.1-dev strict-control Fun-Controlnet-Union route (sc-8412, epic 8236) —
// `flux_dev` + `advanced.poses` off-Mac via `runtime_cuda::providers::flux::Flux1DevControl`. The candle sibling of the
// MLX FLUX.1-dev strict-control path (flux1_control.rs `generate_flux1_dev_control_stream`, sc-8244 /
// engine sc-8239): one image per library pose (or, with `advanced.controlMode = canny|depth` + a source,
// an auto-derived canny / Depth-Anything-V2 map), each fed to the Shakker
// `FLUX.1-dev-ControlNet-Union-Pro-2.0` residual-emitter branch overlaid on the FLUX.1-dev base. True
// structural lock, not the best-effort reference tier.
//
// **Candle-only.** macOS keeps the MLX `flux1_dev_control` registry generator (flux1_control.rs); the
// candle `Flux1DevControl` is a bespoke provider, so this whole file is gated to the Windows/CUDA candle
// build (the module declaration in image_jobs.rs carries the cfg). It is a child module of the `image_jobs`
// module, so it shares that module's imports (`parse_poses`/`pose_entries`/`Settings`/`WorkerResult`/
// `huggingface_snapshot_dir`/`ensure_hf_cached_file`/`start_gen_stream`/… all in scope unqualified).
//
// The FLUX.1-dev base is HF-gated; the Shakker Union-Pro-2.0 control overlay is ungated. The candle
// `Flux1DevControl` provider loads BOTH dense bf16 (no on-the-fly quant seam — the 12B dev fits dense at
// bf16), so the worker passes no `Quant`. dev is guidance-distilled — a single embedded-guidance forward,
// no true-CFG / negative pass. Union-Pro-2.0 dropped the discrete mode index, so the control kind is
// input-agnostic: it only gates the accepted set (pose/canny/depth); it does not branch the forward.

/// Default Shakker Union-Pro-2.0 control-weights repo + filename — the single diffusers `.safetensors`
/// shipped in the repo. Parity with the MLX `flux1_control.rs` defaults (which reads the repo from the
/// shared `STRICT_CONTROL_ENGINES` table); the candle lane keeps its own constant (its own default-repo,
/// like the other candle control lanes).
const FLUX1_CONTROL_CANDLE_REPO: &str = "Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0";
const FLUX1_CONTROL_CANDLE_FILE: &str = "diffusion_pytorch_model.safetensors";
/// Pinned revision for the default `FLUX1_CONTROL_CANDLE_REPO` (sc-9879, F-077 follow-up). Fetching the
/// mutable `main` branch means a re-push (or a compromised token) could silently swap the ControlNet
/// checkpoint we load; pin the exact commit for defense-in-depth (mirrors sc-8879/sc-9682). Registered
/// overlays carry their own catalog-authorized immutable revision. HF's tree API still reports the
/// file's `lfs.oid`, which `ensure_hf_cached_file` verifies against.
pub(super) const FLUX1_CONTROL_CANDLE_REVISION: &str = "5d700aaad96c5ddcdf8a38ef9b22a82aac2c38e5";
/// The FLUX.1-dev base diffusers repo when the manifest omits `repo` (HF-gated). The candle lane loads
/// the dense bf16 snapshot.
pub(super) const FLUX1_CONTROL_CANDLE_BASE_REPO: &str = "black-forest-labs/FLUX.1-dev";
/// Control-conditioning-scale default — the Shakker Union-Pro-2.0 README sweet spot ≈ 0.7 (the engine
/// `DEFAULT_CONTROL_SCALE` too, and the MLX lane's default). Clamp [0, 2].
pub(super) const FLUX1_CONTROL_CANDLE_DEFAULT_SCALE: f32 = 0.7;
/// Denoise-steps default — the guidance-distilled dev (~25 steps; the engine request default).
const FLUX1_CONTROL_CANDLE_DEFAULT_STEPS: u32 = 25;
/// Embedded-guidance default — distilled dev scalar (NOT true-CFG, no negative pass).
const FLUX1_CONTROL_CANDLE_DEFAULT_GUIDANCE: f32 = 3.5;
/// The adapter/engine id recorded on candle FLUX.1-dev control assets (distinct from the txt2img
/// `candle_flux` + FLUX.2 `candle_flux2_control` lanes).
pub(super) const FLUX1_CONTROL_CANDLE_ENGINE: &str = "candle_flux1_control";
/// The [`STRICT_CONTROL_ENGINES`] catalog id this candle lane validates `advanced.controlMode` against
/// (the FLUX.1-dev Union-Pro-2.0 row — `{Pose, Canny, Depth}`). Mirrors the MLX `flux1_dev_control`
/// registry engine's `supported_kinds` (sc-8304).
pub(super) const FLUX1_CONTROL_CANDLE_ENGINE_ID: &str = "flux1_dev_control";

/// Model ids the candle FLUX.1 strict-control route accepts (schnell has no control checkpoint).
pub(super) fn is_flux1_control_model(model: &str) -> bool {
    model == "flux_dev"
}

/// Resolve the FLUX.1-dev base (diffusers) snapshot: an explicit `modelPath` (advanced or manifest) →
/// the HF cache snapshot for the manifest `repo`, otherwise the installed [`MODEL_TABLE`] repo.
/// `None` ⇒ not present locally (the job is not candle-runnable). Mirrors
/// `resolve_flux2_control_base`.
fn resolve_flux1_control_base(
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
        return resolve_app_managed_model_dir(settings, &path, "FLUX.1 control modelPath")
            .map(Some);
    }
    let repo = crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .unwrap_or_else(|| {
            crate::engines::default_repo_for(&request.model)
                .unwrap_or(FLUX1_CONTROL_CANDLE_BASE_REPO)
        });
    Ok(standard_tier_dir_for_repo(
        settings,
        request,
        repo,
        huggingface_snapshot_dir(&settings.data_dir, repo),
    ))
}

/// True when this is a candle-eligible FLUX.1-dev strict-control job: `flux_dev` with a non-empty
/// `advanced.poses`, not edit mode, whose base resolves locally. Mirrors
/// `jobs_store::flux1_control_candle_eligible` so the worker and router agree. Control-weights presence is
/// NOT part of the gate: they are fetched on first use in the stream.
pub(super) fn flux1_control_candle_available(request: &ImageRequest, settings: &Settings) -> bool {
    flux1_control_candle_available_with_pose_count(request, settings, pose_entries(request).len())
}

pub(super) fn flux1_control_candle_available_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> bool {
    flux1_control_candle_available_with_pose_count(
        execution,
        settings,
        execution.pose_source_count(),
    )
}

fn flux1_control_candle_available_with_pose_count(
    request: &ImageRequest,
    settings: &Settings,
    pose_count: usize,
) -> bool {
    is_flux1_control_model(&request.model)
        && request.mode != "edit_image"
        && pose_count > 0
        && matches!(resolve_flux1_control_base(request, settings), Ok(Some(_)))
}

/// Resolve denoise steps: `advanced.steps` (clamped 1..=50) → manifest `steps` → default (25).
fn flux1_control_candle_steps(request: &ImageRequest) -> u32 {
    resolved_option_or_manifest_u32(request, "steps", FLUX1_CONTROL_CANDLE_DEFAULT_STEPS, 1..=50)
}

/// Resolve embedded guidance: `advanced.guidanceScale` → manifest `guidanceScale` → default (3.5),
/// clamped. dev rides this scalar on the transformer's guidance embedder (no true-CFG).
fn flux1_control_candle_guidance(request: &ImageRequest) -> f32 {
    resolved_option_or_manifest_f32(
        request,
        "guidanceScale",
        FLUX1_CONTROL_CANDLE_DEFAULT_GUIDANCE,
        0.0..=30.0,
    )
}

/// The (repo, filename) of the control weights — `advanced.controlWeights.{repo,filename}` overrides,
/// else the Shakker Union-Pro-2.0 default (parity with the MLX `flux1_control_repo_file`).
/// The payload filename must be a plain component (sc-8821 / F-019).
pub(super) fn flux1_control_candle_repo_file(
    request: &ImageRequest,
) -> WorkerResult<(String, String)> {
    let control = super::strict_control::resolved_control_weights(request);
    let repo = control
        .and_then(|fields| fields.repo.valid_trimmed())
        .unwrap_or(FLUX1_CONTROL_CANDLE_REPO)
        .to_owned();
    let file = safe_weight_filename(
        control
            .and_then(|fields| fields.filename.valid_trimmed())
            .unwrap_or(FLUX1_CONTROL_CANDLE_FILE),
        "advanced.controlWeights.filename",
    )?;
    trusted_control_weight_revision(request, FLUX1_CONTROL_CANDLE_ENGINE_ID, &repo, &file)?;
    Ok((repo, file))
}

fn flux1_control_overlay_identity_is_certified(
    repo: &str,
    file: &str,
    revision: &str,
    control: &Path,
    expected: Option<PathBuf>,
) -> bool {
    if repo != FLUX1_CONTROL_CANDLE_REPO || file != FLUX1_CONTROL_CANDLE_FILE {
        return false;
    }
    revision == FLUX1_CONTROL_CANDLE_REVISION
        && expected.is_some_and(|expected| candle_artifact_path_matches(control, &expected))
}

/// Resolve the Shakker Union-Pro-2.0 weight **file** the `Flux1DevControl` provider loads, downloading on
/// first use. Order: an env-pinned file (`SCENEWORKS_CONTROLNET_FLUX1`) → a whole-repo HF cache snapshot →
/// download into the app cache. Mirrors the MLX `ensure_flux1_control_weights` / candle
/// `ensure_flux2_control_candle_weights`. The control checkpoint is lazy-fetched only on the first pose
/// job (vs bloating the base download).
async fn ensure_flux1_control_candle_weights(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    request: &ImageRequest,
) -> WorkerResult<PathBuf> {
    if request.portable_aux.has_paths() {
        return request
            .portable_aux
            .path("strict_control")
            .map(std::path::Path::to_path_buf)
            .ok_or_else(|| {
                WorkerError::InvalidPayload(
                    "portable strict control source is not bound".to_owned(),
                )
            });
    }
    let (repo, file) = flux1_control_candle_repo_file(request)?;
    if let Ok(p) = std::env::var("SCENEWORKS_CONTROLNET_FLUX1") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
    }
    let revision =
        trusted_control_weight_revision(request, FLUX1_CONTROL_CANDLE_ENGINE_ID, &repo, &file)?;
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
        cancel_message:
            "FLUX.1-dev strict-control generation canceled while fetching control weights.",
        fresh_download: false,
    };
    let dst = settings
        .data_dir
        .join("cache")
        .join("controlnet-flux1-candle")
        .join(&file);
    // Pin the exact commit for the default control repo so `main` moving under us can't swap the
    // ControlNet checkpoint (sc-9879). Registered overlays carry their own immutable pin.
    ensure_hf_cached_file(&context, &repo, &revision, &file, &dst).await?;
    Ok(dst)
}

/// The per-lane half of the candle FLUX.1-dev strict-control [`CandleStrictControl`] driver (sc-8412):
/// the resolved base + Shakker control weight paths, the request numerics, and the resolved control-kind
/// label (input-agnostic — used only to satisfy the engine's accepted-set check, shared across the pose
/// set). dev keeps its embedded guidance (no true-CFG / negative pass). Moved onto the blocking thread,
/// loaded once (dense bf16), drives every pose.
pub(super) struct Flux1StrictControl {
    base: PathBuf,
    control: PathBuf,
    prompt: String,
    width: u32,
    height: u32,
    steps: u32,
    sampling: gen_core::GenerationRequest,
    guidance: f32,
    control_scale: f32,
    /// The resolved control kind for this set (`pose` | `canny` | `depth`) — input-agnostic; the engine
    /// validates it against its accepted set but does NOT branch the forward (Union-Pro-2.0 dropped the
    /// discrete mode index). The whole pose set shares one `controlMode`, so a single label is correct.
    control_kind: String,
    memory: gen_core::GenerationMemory,
    memory_context: Option<gen_core::MemoryRunContext>,
    adapters: Vec<gen_core::AdapterSpec>,
    planning_spec: gen_core::LoadSpec,
}

#[cfg(test)]
pub(super) fn flux1_strict_control_test_fixture(path: PathBuf) -> Flux1StrictControl {
    Flux1StrictControl {
        base: path.clone(),
        control: path.clone(),
        prompt: "p".to_owned(),
        width: 512,
        height: 512,
        steps: 25,
        sampling: gen_core::GenerationRequest::default(),
        guidance: 3.5,
        control_scale: 0.7,
        adapters: Vec::new(),
        planning_spec: gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(path.clone()))
            .with_control(gen_core::WeightsSource::File(path)),
        control_kind: "pose".to_owned(),
        memory: gen_core::GenerationMemory::default(),
        memory_context: None,
    }
}

impl Flux1StrictControl {
    fn paths(&self) -> Flux1ControlPaths {
        Flux1ControlPaths {
            flux_base: self.base.clone(),
            control: self.control.clone(),
            adapters: self.adapters.clone(),
        }
    }

    fn request_for(
        &self,
        seed: u64,
        cancel: &CancelFlag,
        preview: &gen_core::PreviewSink,
    ) -> Flux1ControlRequest {
        Flux1ControlRequest {
            nag: None,
            prompt: self.prompt.clone(),
            width: self.width,
            height: self.height,
            steps: self.steps as usize,
            sampler: self.sampling.sampler.as_deref().map(str::to_owned),
            scheduler: self.sampling.scheduler.as_deref().map(str::to_owned),
            scheduler_shift: self.sampling.scheduler_shift,
            guidance: self.guidance,
            control_scale: Some(self.control_scale),
            control_kind: self.control_kind.clone(),
            pag: self.sampling.features.pag.clone(),
            seed,
            memory: self.memory,
            preview: preview.clone(),
            cancel: cancel.clone(),
        }
    }
}

impl CandleStrictControl for Flux1StrictControl {
    fn engine_id(&self) -> &'static str {
        FLUX1_CONTROL_CANDLE_ENGINE_ID
    }

    fn engine_label(&self) -> &'static str {
        FLUX1_CONTROL_CANDLE_ENGINE
    }

    fn stream_tag(&self) -> &'static str {
        "flux1_control"
    }

    fn out_width(&self) -> u32 {
        self.width
    }

    fn out_height(&self) -> u32 {
        self.height
    }

    /// The FLUX.1-dev base tier dir + the Shakker Union-Pro-2.0 control overlay, exactly the two paths
    /// [`Self::load`] hands `Flux1ControlPaths` (sc-16069).
    fn conditioning_admission(&self) -> ConditioningAdmission {
        if self.memory != gen_core::GenerationMemory::default() {
            return ConditioningAdmission::GatedInPreamble {
                gate: "shared FLUX.1 memory ladder",
            };
        }
        let mut overlays = vec![self.control.as_path()];
        overlays.extend(self.adapters.iter().map(|adapter| adapter.path.as_path()));
        ConditioningAdmission::Floor(ConditioningFootprint::from_paths(
            "FLUX.1-dev",
            "strict-control Union-Pro-2.0 branch",
            &self.base,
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
// / admitted `load_with_memory_context` to `Flux1DevControlGenerator` (`SW-7058`).
impl AdmittedCandleStrictControl for Flux1StrictControl {
    type Model = Flux1DevControl;

    fn load(&self) -> WorkerResult<Self::Model> {
        let paths = self.paths();
        let loaded = match self.memory_context.as_ref() {
            Some(context) => Flux1DevControl::load_with_memory_context_spec(
                &paths,
                context.clone(),
                &self.planning_spec,
            ),
            None => {
                Flux1DevControl::load_with_memory_spec(&paths, self.memory, &self.planning_spec)
            }
        };
        loaded.map_err(|error| {
            crate::generation_error("FLUX.1-dev strict-control load failed", error)
        })
    }

    fn requires_preload_plan(&self) -> bool {
        true
    }

    /// Bind this pose's preprocessed control map, the request and the resolved load contract into one
    /// render plan before any weights open (SW-6936). A refusal here is a pre-load job failure.
    fn compile_one_before_load(
        &self,
        control: &Image,
        seed: u64,
        cancel: &CancelFlag,
    ) -> WorkerResult<gen_core::RenderPlan> {
        // Preview never shapes the trajectory; the live sink is bound at generation time.
        let req = self.request_for(seed, cancel, &gen_core::PreviewSink::default());
        crate::inference_runtime::cuda::calibration::flux::control_provider::compile_control_plan(
            &self.paths(),
            &self.planning_spec,
            &req,
            control,
        )
        .map_err(|error| super::render::preload_plan_error("FLUX.1-dev strict-control", error))
    }

    fn generate_one(
        &self,
        model: &Self::Model,
        control: &Image,
        plan: Option<&gen_core::RenderPlan>,
        seed: u64,
        cancel: &CancelFlag,
        preview: &gen_core::PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> WorkerResult<super::candle_strict_control::CompletedControlImage> {
        let plan = plan.ok_or_else(|| {
            WorkerError::Engine("FLUX.1-dev strict-control has no pre-load render plan".into())
        })?;
        let req = self.request_for(seed, cancel, preview);
        // The admitted entry is the one this lane loads for; both report entries bind the pre-load
        // plan and complete with observations from this same attempt.
        let completed = match self.memory_context.as_ref() {
            Some(context) => model.generate_with_memory_context_with_execution_report(
                context,
                &req,
                control,
                plan,
                on_progress,
            ),
            None => model.generate_with_execution_report(&req, control, plan, on_progress),
        }
        .map_err(|error| {
            super::render::generation_error("FLUX.1-dev strict-control generation failed", error)
        })?;
        completed_control_image(completed)
    }
}

/// Real candle FLUX.1-dev strict-control generation: one image per pose, each conditioned on a full DWPose
/// skeleton (`controlMode` unset) or a canny/depth control map via the Shakker Union-Pro-2.0 branch
/// (sc-8412; engine sc-8239). Resolves the base + control weights, then hands a [`Flux1StrictControl`] to
/// the shared [`run_candle_strict_control`] driver (validation against `flux1_dev_control`'s
/// `supported_kinds`, per-pose preprocessing, scoring). dev loads dense bf16 (no quant) and keeps its
/// embedded guidance (no CFG). The pose path is byte-preserved.
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_candle_flux1_control_stream(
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
        .reject_low_res_start("FLUX.1-dev strict-control")
        .map_err(WorkerError::InvalidPayload)?;
    request
        .reject_chained_denoise_passes("FLUX.1-dev strict-control")
        .map_err(WorkerError::InvalidPayload)?;
    let _ = super::sampling::resolve_bespoke_pag(request)?;
    let base = resolve_flux1_control_base(request, settings)?.ok_or_else(|| {
        WorkerError::InvalidPayload("FLUX.1-dev base (FLUX.1-dev) weights not found".to_owned())
    })?;
    let control = ensure_flux1_control_candle_weights(api, settings, job, request).await?;

    let steps = flux1_control_candle_steps(request);
    let guidance = flux1_control_candle_guidance(request);
    let control_scale = super::sampling::resolved_f32_clamped(
        request,
        "controlScale",
        FLUX1_CONTROL_CANDLE_DEFAULT_SCALE,
        0.0..=2.0,
    );
    // Resolve the requested control kind up front (the whole pose set shares one `controlMode`). The
    // shared driver re-validates it against `flux1_dev_control`'s `supported_kinds`; here we just carry the
    // label into the request struct (input-agnostic — the engine validates the accepted set but does not
    // branch the forward). Defaults to `pose` when `controlMode` is unset (byte-preserved skeleton path).
    let control_kind = control_kind_label(&requested_control_kind(request)?);
    let repo = crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .unwrap_or_else(|| {
            crate::engines::default_repo_for(&request.model)
                .unwrap_or(FLUX1_CONTROL_CANDLE_BASE_REPO)
        })
        .to_owned();

    let pose_count = execution.pose_source_count();
    let mut raw_settings = super::tier_resolver::control_raw_settings(
        request,
        &repo,
        steps,
        control_scale,
        pose_count,
        super::tier_resolver::ControlBackend::Candle,
        Some(guidance),
        Some(FLUX1_CONTROL_CANDLE_ENGINE),
    );

    let tier = match base.file_name().and_then(|name| name.to_str()) {
        Some("q4") => "q4",
        Some("q8") => "q8",
        _ => "bf16",
    };
    let adapters = resolve_adapters(request, settings)?;
    let adapter_source_bytes = flux1_control_adapter_source_bytes(&adapters)?;
    let runtime_overlay_bytes = gen_core::weightsmeta::safetensors_path_bytes(&control)
        .saturating_add(adapter_source_bytes);
    let strategy_spec = apply_candle_image_load_shape(
        "flux1_dev",
        gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(base.clone()))
            .with_control(gen_core::WeightsSource::File(control.clone()))
            .with_adapters(adapters.clone())
            .with_offload_policy(gen_core::OffloadPolicy::Sequential),
    );
    let raw_budget = crate::admission::budget::probe_candle_vram_budget(&settings.gpu_id)
        .await
        .ok();
    let predicted_peak = crate::vram_gate::predicted_peak_gb_with_adapter_bytes(
        &request.model_manifest_entry,
        tier,
        runtime_overlay_bytes,
    );
    let (control_repo, control_file) = flux1_control_candle_repo_file(request)?;
    let control_revision = trusted_control_weight_revision(
        request,
        FLUX1_CONTROL_CANDLE_ENGINE_ID,
        &control_repo,
        &control_file,
    )?;
    let expected_control = candle_pinned_hf_artifact_path(
        settings,
        &control_repo,
        &control_revision,
        Path::new(&control_file),
    );
    let artifact_is_certified = candle_certified_artifact_path(
        "flux1_dev",
        settings,
        &base,
        tier,
        &request.model_manifest_entry,
    ) && flux1_control_overlay_identity_is_certified(
        &control_repo,
        &control_file,
        &control_revision,
        &control,
        expected_control,
    );
    let pag_workspace_bytes = crate::execution_planner::request_pag_workspace_bytes(
        request,
        request.width,
        request.height,
        1,
        steps,
        None,
    );
    let exact_replay_pin = request.exact_replay_memory_pin();
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "candle",
        tier,
        request.width,
        request.height,
        1,
        1,
        runtime_overlay_bytes.saturating_add(pag_workspace_bytes),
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
        crate::candle_memory_strategy::evaluate_shared_image_priced_with_resources_and_pag_and_minimum(
            "flux1_dev",
            &request.model,
            &strategy_spec,
            artifact_is_certified,
            &request.model_manifest_entry,
            tier,
            &request.mode,
            Some("control"),
            gen_core::MemoryGeometry {
                width: request.width,
                height: request.height,
                batch: 1,
                frames: 1,
                reference_count: 1,
            },
            true,
            false,
            false,
            false,
            raw_budget,
            reserve_gb,
            predicted_peak,
            runtime_overlay_bytes,
            gen_core::MemoryCacheState::Cold,
            None,
            None,
            pag_workspace_bytes,
            None,
            cell_minimum.as_ref(),
        )?;
    if let Some(warning) = crate::admission::image::below_minimum_warning_for_candle_budget(
        live_budget_bytes,
        cell_minimum.as_ref(),
        exact_replay_pin.as_ref(),
        sceneworks_core::admission::MemoryWarningPhase::Claim,
    ) {
        crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
    }
    let generation_memory = memory_evaluation
        .as_ref()
        .and_then(|evaluation| evaluation.memory)
        .unwrap_or_default();
    if let Some(evaluation) = &memory_evaluation {
        sceneworks_core::admission::stamp_memory_strategy_rung(
            &mut raw_settings,
            evaluation.context.selection.strategy,
            "candle",
            None,
            Some(evaluation.context.predicted_peak_bytes),
        );
    }

    let provider = Flux1StrictControl {
        base,
        control,
        prompt: request.prompt.clone(),
        width: request.width,
        height: request.height,
        steps,
        sampling: super::sampling::explicit_sampling_request(request),
        guidance,
        control_scale,
        control_kind,
        memory: generation_memory,
        memory_context: memory_evaluation.map(|evaluation| evaluation.context),
        adapters,
        planning_spec: strategy_spec,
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

#[cfg(test)]
mod memory_artifact_tests {
    use super::*;

    #[test]
    fn conditional_base_prefers_external_model_path_then_the_selected_tier() {
        super::super::render::flux1_conditional_route_tests::assert_conditional_base_resolution(
            "FLUX.1 ControlNet (Candle)",
            json!({
                "projectId": "p", "model": "flux_dev", "prompt": "a dancer", "count": 1,
                "advanced": { "poses": [{ "id": "a" }] }
            }),
            "SceneWorks/flux1-dev-mlx",
            resolve_flux1_control_base,
        );
    }

    /// SW-6936: a load contract the provider refuses fails while compiling the pre-load plan, as a
    /// payload error the job reports, before any weights open.
    #[test]
    fn preload_plan_refusals_are_payload_errors_before_load() {
        let root = tempfile::tempdir().expect("control fixture");
        let base = root.path().to_path_buf();
        let control = Image {
            width: 512,
            height: 512,
            pixels: vec![0; 512 * 512 * 3],
        };
        let cancel = CancelFlag::new();
        for (case, spec) in [
            (
                "missing control overlay",
                gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(base.clone())),
            ),
            (
                "mixed IP-Adapter + control",
                gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(base.clone()))
                    .with_control(gen_core::WeightsSource::File(base.clone()))
                    .with_ip_adapter(gen_core::WeightsSource::File(base.clone())),
            ),
        ] {
            let mut provider = flux1_strict_control_test_fixture(base.clone());
            provider.planning_spec = spec;
            match provider.compile_one_before_load(&control, 7, &cancel) {
                Err(WorkerError::InvalidPayload(message)) => assert!(
                    message.contains("cannot compile render plan before load"),
                    "{case}: {message}"
                ),
                other => panic!("{case}: expected a pre-load payload refusal, got {other:?}"),
            }
        }
    }

    #[test]
    fn optimized_control_evidence_requires_the_canonical_tuple_and_exact_path() {
        let root = tempfile::tempdir().expect("control fixture");
        let expected = root.path().join(FLUX1_CONTROL_CANDLE_FILE);
        let alternate = root.path().join("alternate.safetensors");
        std::fs::write(&expected, b"control").expect("control fixture");
        std::fs::write(&alternate, b"control").expect("alternate fixture");

        assert!(flux1_control_overlay_identity_is_certified(
            FLUX1_CONTROL_CANDLE_REPO,
            FLUX1_CONTROL_CANDLE_FILE,
            FLUX1_CONTROL_CANDLE_REVISION,
            &expected,
            Some(expected.clone()),
        ));
        for (repo, file, revision, path) in [
            (
                "someone/alternate-control",
                FLUX1_CONTROL_CANDLE_FILE,
                FLUX1_CONTROL_CANDLE_REVISION,
                expected.as_path(),
            ),
            (
                FLUX1_CONTROL_CANDLE_REPO,
                "alternate.safetensors",
                FLUX1_CONTROL_CANDLE_REVISION,
                expected.as_path(),
            ),
            (
                FLUX1_CONTROL_CANDLE_REPO,
                FLUX1_CONTROL_CANDLE_FILE,
                "0123456789abcdef0123456789abcdef01234567",
                expected.as_path(),
            ),
            (
                FLUX1_CONTROL_CANDLE_REPO,
                FLUX1_CONTROL_CANDLE_FILE,
                FLUX1_CONTROL_CANDLE_REVISION,
                alternate.as_path(),
            ),
        ] {
            assert!(!flux1_control_overlay_identity_is_certified(
                repo,
                file,
                revision,
                path,
                Some(expected.clone()),
            ));
        }
        assert!(!flux1_control_overlay_identity_is_certified(
            FLUX1_CONTROL_CANDLE_REPO,
            FLUX1_CONTROL_CANDLE_FILE,
            FLUX1_CONTROL_CANDLE_REVISION,
            &expected,
            None,
        ));
    }
}
