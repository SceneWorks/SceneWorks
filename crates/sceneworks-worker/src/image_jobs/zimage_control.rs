use super::adapters::resolve_adapters;
use super::artifact_resolution::standard_tier_dir_for_repo;
use super::candle_strict_control::{
    completed_control_image, start_admitted_strict_control_stream, AdmittedCandleStrictControl,
    StrictControlStreamContext,
};
use super::conditioning::pose_entries;
use super::load_spec::attach_manifest_text_encoder;
use super::load_spec::candle_certified_hf_artifact_path;
use super::load_spec::candle_certified_load_spec;
use super::memory::candle_resolved_tier_key;
use super::pid::pid_effective_dims;
use super::pid::pid_output_tier;
use super::pid::resolve_pid_weights;
use super::run_candle_strict_control;
use super::sampling::resolved_option_or_manifest_f32;
use super::sampling::resolved_option_or_manifest_u32_with;
use super::strict_control::trusted_control_weight_revision;
use super::CancelFlag;
use super::CandleStrictControl;
use super::Image;
use super::ImagePlan;
use super::ImageRequest;
use super::Progress;
use super::ZImageControl;
use super::ZImageControlPaths;
use super::ZImageControlRequest;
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

// Candle (Windows/CUDA) Z-Image Fun-ControlNet (strict pose) route (sc-5489, epic 5480) —
// `z_image_turbo` + `advanced.poses` off-Mac via `runtime_cuda::providers::z_image::ZImageControl`. The LAST family
// of the sc-5489 3-family ControlNet port (after Qwen + Kolors). The candle sibling of the MLX Z-Image
// strict-pose path (zimage.rs `generate_zimage_control_stream`): one image per pose, each conditioned
// on a full DWPose skeleton (rendered cross-platform by `openpose_skeleton::draw_wholebody`) fed to the
// VACE-style `alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1` branch.
//
// **Candle-only.** macOS keeps the MLX `z_image_turbo_control` registry generator (zimage.rs); the
// candle `ZImageControl` is a bespoke provider, so this whole file is gated to the Windows/CUDA candle
// build (the module declaration in image_jobs.rs carries the cfg). It is a child module of the `image_jobs`
// module, so it shares that module's imports (`parse_poses`/`pose_entries`/`Settings`/`WorkerResult`/
// `huggingface_snapshot_dir`/`ensure_hf_cached_file`/`start_gen_stream`/… all in scope unqualified).

/// Default Turbo Fun-Controlnet-Union weights — the **8-step** variant the MLX path uses (zimage.rs
/// `ZIMAGE_CONTROL_FILE`); the candle `ZImageControl::generate` runs the matching 8-step schedule.
const ZIMAGE_CTRL_REPO: &str = "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1";
const ZIMAGE_CTRL_FILE: &str = "Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors";
/// Pinned revision for the default Turbo `ZIMAGE_CTRL_REPO` (sc-9879, F-077 follow-up). Fetching the
/// mutable `main` branch means a re-push (or a compromised token) could silently swap the ControlNet
/// checkpoint we load; pin the exact commit for defense-in-depth (mirrors sc-8879/sc-9682). Registered
/// overlays carry their own catalog-authorized immutable revision. HF's tree API still reports the
/// file's `lfs.oid`, which `ensure_hf_cached_file` verifies against.
#[cfg(test)]
pub(super) const ZIMAGE_CTRL_REVISION: &str = "5155fc56d17821007d6f62ac192c09e0f0e72016";
/// The Z-Image-Turbo base diffusers repo when the manifest omits `repo`.
const ZIMAGE_CTRL_DEFAULT_REPO: &str = "Tongyi-MAI/Z-Image-Turbo";
/// Base (non-distilled, real-CFG) Z-Image Fun-Controlnet-Union weights (sc-8379) — the same VACE
/// Fun-Union control branch as the Turbo variant, assembled from a base `Tongyi-MAI/Z-Image` snapshot +
/// the base control checkpoint. The base + Turbo Fun-Union safetensors are byte-structurally identical
/// (same key layout), so the candle `ZImageControl` loader handles both; the diffusers checkpoint ships a
/// single `.safetensors`. Mirrors the MLX `z_image_control` engine repo (`STRICT_CONTROL_ENGINES`).
pub(super) const ZIMAGE_CTRL_BASE_REPO: &str = "alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1";
pub(super) const ZIMAGE_CTRL_BASE_FILE: &str = "diffusion_pytorch_model.safetensors";
/// Pinned revision for the default base `ZIMAGE_CTRL_BASE_REPO` (sc-9879, F-077 follow-up). Same
/// defense-in-depth rationale as `ZIMAGE_CTRL_REVISION`; registered overlays carry their own
/// catalog-authorized immutable revision, and the `lfs.oid` sha256 verify is retained.
#[cfg(test)]
pub(super) const ZIMAGE_CTRL_BASE_REVISION: &str = "755999a934909bd5832e20718bb7c639d2a63eb9";
/// The base Z-Image diffusers repo when the manifest omits `repo` (sc-8379).
/// ControlNet conditioning-scale default (the strict-pose tier).
pub(super) const ZIMAGE_CTRL_DEFAULT_SCALE: f32 = 1.0;
/// Base-mode (sc-8680) classifier-free guidance default — the undistilled base `z_image` runs real CFG;
/// the card recommends 3.0–5.0 (default 4.0), matching the `z_image` manifest `defaults.guidanceScale`
/// and `candle_gen_z_image`'s `BASE_DEFAULT_GUIDANCE`. Inert on Turbo (guidance-distilled, CFG-free).
pub(super) const ZIMAGE_CTRL_BASE_DEFAULT_GUIDANCE: f32 = 4.0;
/// Denoise-steps default — the 8-step Turbo Fun-ControlNet variant (vs the 4-step distilled txt2img).
pub(super) const ZIMAGE_CTRL_DEFAULT_STEPS: u32 = 8;
/// Denoise-steps default for the base (non-distilled) model — the undistilled foundation runs the full
/// ~50-step schedule (the base manifest `defaults.steps`). The candle `ZImageControl` engine takes a
/// `steps` count directly (it is guidance-distilled in shape but the schedule length is request-driven),
/// so the worker just feeds the higher default; an `advanced.steps` override still wins.
pub(super) const ZIMAGE_CTRL_BASE_DEFAULT_STEPS: u32 = 50;
/// The adapter/engine id recorded on candle Z-Image control assets (distinct from the txt2img
/// `candle_z_image`/`candle_zimage` lane).
pub(super) const ZIMAGE_CTRL_ENGINE: &str = "candle_zimage_control";
/// The [`STRICT_CONTROL_ENGINES`] catalog id the Turbo candle lane validates `advanced.controlMode`
/// against (the Turbo Fun-Controlnet-Union row — `{Pose, Canny, Depth}`). Mirrors the MLX
/// `z_image_turbo_control` registry engine's `supported_kinds` (sc-8304).
pub(super) const ZIMAGE_CTRL_ENGINE_ID: &str = "z_image_turbo_control";
/// The [`STRICT_CONTROL_ENGINES`] catalog id the BASE candle lane validates against (the base Z-Image
/// Fun-Controlnet-Union row — `{Pose, Canny, Depth}`, sc-8379). Mirrors the MLX `z_image_control` engine.
pub(super) const ZIMAGE_CTRL_BASE_ENGINE_ID: &str = "z_image_control";

/// Model ids the candle Z-Image ControlNet route accepts: the distilled `z_image_turbo` (8-step) and the
/// base `z_image` (full-CFG, ~50-step; sc-8379). Both ride the same candle `ZImageControl` engine — the
/// base + Turbo Fun-Union safetensors are byte-structurally identical — differing only in the
/// base/control repos + step count.
pub(super) fn is_zimage_control_model(model: &str) -> bool {
    matches!(model, "z_image_turbo" | "z_image")
}

/// True when this is the base (non-distilled) Z-Image control model (sc-8379) — selects the base repos,
/// the base step default, and the `z_image_control` engine-id validation row.
pub(super) fn is_zimage_base_model(model: &str) -> bool {
    model == "z_image"
}

/// Default base repository for this control job. The undistilled route uses the immutable
/// `SceneWorks/z-image-mlx` tier matrix certified by SC-16170; Turbo keeps its own turnkey.
pub(super) fn zimage_control_base_default_repo(model: &str) -> &'static str {
    if is_zimage_base_model(model) {
        return super::ZIMAGE_MLX_TURNKEY_REPO;
    }
    crate::engines::default_repo_for(model).unwrap_or(ZIMAGE_CTRL_DEFAULT_REPO)
}

/// Resolve the Z-Image base snapshot: an explicit `modelPath` (advanced or manifest) → the HF cache
/// snapshot for the manifest `repo`; the base model resolves only its immutable certified snapshot.
/// `None` ⇒ not present locally (the candle lane refuses the job; no
/// fallback is attempted). Mirrors `resolve_kolors_control_base`.
pub(super) fn resolve_zimage_control_base(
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
        return resolve_app_managed_model_dir(settings, &path, "Z-Image control modelPath")
            .map(Some);
    }
    let repo = crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .unwrap_or_else(|| zimage_control_base_default_repo(&request.model));
    let snapshot = if is_zimage_base_model(&request.model) && repo == super::ZIMAGE_MLX_TURNKEY_REPO
    {
        crate::model_jobs::huggingface_pinned_snapshot_dir(
            &settings.data_dir,
            repo,
            super::ZIMAGE_MLX_TURNKEY_REVISION,
        )
    } else {
        huggingface_snapshot_dir(&settings.data_dir, repo)
    };
    Ok(standard_tier_dir_for_repo(
        settings, request, repo, snapshot,
    ))
}

/// True when this is a candle-eligible Z-Image strict-control job: `z_image_turbo` or the base `z_image`
/// (sc-8379) with a non-empty `advanced.poses`, not edit mode, whose base resolves locally. Mirrors
/// `jobs_store::zimage_control_candle_eligible` so the worker and router agree.
pub(super) fn zimage_control_available(request: &ImageRequest, settings: &Settings) -> bool {
    zimage_control_available_with_pose_count(request, settings, pose_entries(request).len())
}

pub(super) fn zimage_control_available_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> bool {
    zimage_control_available_with_pose_count(execution, settings, execution.pose_source_count())
}

fn zimage_control_available_with_pose_count(
    request: &ImageRequest,
    settings: &Settings,
    pose_count: usize,
) -> bool {
    is_zimage_control_model(&request.model)
        && request.mode != "edit_image"
        && pose_count > 0
        && matches!(resolve_zimage_control_base(request, settings), Ok(Some(_)))
}

/// Resolve denoise steps: `advanced.steps` (clamped 1..=50) → manifest `steps` → model default (Turbo 8,
/// base 50; sc-8379). The base undistilled model runs the longer schedule for its real-CFG quality.
pub(super) fn zimage_control_steps(request: &ImageRequest) -> u32 {
    resolved_option_or_manifest_u32_with(
        request,
        "steps",
        || {
            if is_zimage_base_model(&request.model) {
                ZIMAGE_CTRL_BASE_DEFAULT_STEPS
            } else {
                ZIMAGE_CTRL_DEFAULT_STEPS
            }
        },
        1..=50,
    )
}

/// Resolve the base-mode (sc-8680) classifier-free guidance scale: `advanced.guidanceScale` → manifest
/// `guidanceScale` → the base default (4.0), clamped to a sane CFG range. Consumed only by the base
/// `z_image` control path (real CFG); Turbo ignores it (guidance-distilled). Mirrors
/// `kolors_control_guidance`.
pub(super) fn zimage_control_guidance(request: &ImageRequest) -> f32 {
    resolved_option_or_manifest_f32(
        request,
        "guidanceScale",
        if is_zimage_base_model(&request.model) {
            ZIMAGE_CTRL_BASE_DEFAULT_GUIDANCE
        } else {
            0.0
        },
        0.0..=30.0,
    )
}

/// The (repo, filename) of the ControlNet weights — `advanced.controlWeights.{repo,filename}` overrides,
/// else the model's Fun-Controlnet-Union default: the Turbo 8-step variant, or the base
/// (full-CFG) variant for the base `z_image` model (sc-8379). Parity with the MLX `resolve_control_weights`.
/// The payload filename must be a plain component (sc-8821 / F-019).
pub(super) fn zimage_control_repo_file(request: &ImageRequest) -> WorkerResult<(String, String)> {
    let (default_repo, default_file) = if is_zimage_base_model(&request.model) {
        (ZIMAGE_CTRL_BASE_REPO, ZIMAGE_CTRL_BASE_FILE)
    } else {
        (ZIMAGE_CTRL_REPO, ZIMAGE_CTRL_FILE)
    };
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
    let repo = pick("repo", default_repo);
    let file = safe_weight_filename(
        &pick("filename", default_file),
        "advanced.controlWeights.filename",
    )?;
    let engine_id = if is_zimage_base_model(&request.model) {
        ZIMAGE_CTRL_BASE_ENGINE_ID
    } else {
        ZIMAGE_CTRL_ENGINE_ID
    };
    trusted_control_weight_revision(request, engine_id, &repo, &file)?;
    Ok((repo, file))
}

/// Resolve the Fun-Controlnet-Union weight **file** the `ZImageControl` provider loads, downloading on
/// first use. Order: an env-pinned file (`SCENEWORKS_CONTROLNET_ZIMAGE`) → a whole-repo HF cache
/// snapshot → download into the app cache. Mirrors `ensure_kolors_control_weights`.
async fn ensure_zimage_control_weights(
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
    let (repo, file) = zimage_control_repo_file(request)?;
    if let Ok(p) = std::env::var("SCENEWORKS_CONTROLNET_ZIMAGE") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
    }
    let engine_id = if is_zimage_base_model(&request.model) {
        ZIMAGE_CTRL_BASE_ENGINE_ID
    } else {
        ZIMAGE_CTRL_ENGINE_ID
    };
    let revision = trusted_control_weight_revision(request, engine_id, &repo, &file)?;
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
        cancel_message: "Z-Image strict-pose generation canceled while fetching control weights.",
        fresh_download: false,
    };
    let dst = settings
        .data_dir
        .join("cache")
        .join("controlnet-zimage")
        .join(&file);
    // Pin the exact commit for whichever default control repo (Turbo or base) we resolved so `main`
    // moving under us can't swap the ControlNet checkpoint (sc-9879). Registered overlays carry their
    // own immutable pin.
    ensure_hf_cached_file(&context, &repo, &revision, &file, &dst).await?;
    Ok(dst)
}

/// The per-lane half of the candle Z-Image strict-control [`CandleStrictControl`] driver (sc-8304): the
/// resolved weight paths + the request numerics. Moved onto the blocking thread, loaded once, drives every
/// pose. Turbo is distilled (CFG-free, no negative prompt); the base model (sc-8680) runs the FAITHFUL
/// undistilled treatment — shift-6.0, ~50-step, and real classifier-free guidance — so `is_base` selects
/// the base control path in `ZImageControl` and threads `guidance` + `negative_prompt` (both inert on Turbo).
pub(super) struct ZImageStrictControl {
    snapshot: PathBuf,
    load_spec: gen_core::LoadSpec,
    memory: gen_core::GenerationMemory,
    controlnet: PathBuf,
    prompt: String,
    width: u32,
    height: u32,
    steps: u32,
    control_scale: f32,
    /// `true` for the base `z_image` model (sc-8680) — routes `ZImageControl::generate` to the faithful
    /// base path (shift-6.0 / ~50-step / real CFG); `false` for `z_image_turbo` (the distilled 8-step
    /// CFG-free path, byte-unchanged). Sets `ZImageControlPaths.base`.
    is_base: bool,
    /// Base-mode classifier-free guidance scale (sc-8680); ignored on Turbo. Threaded to
    /// `ZImageControlRequest.guidance`.
    guidance: f32,
    sampler: Option<String>,
    scheduler: Option<String>,
    scheduler_shift: Option<f32>,
    /// Base-mode negative prompt for the uncond CFG branch (sc-8680); ignored on Turbo. Threaded to
    /// `ZImageControlRequest.negative_prompt`.
    negative_prompt: String,
    /// The [`STRICT_CONTROL_ENGINES`] catalog id for this job's model — `z_image_turbo_control` (Turbo) or
    /// `z_image_control` (base, sc-8379) — the `advanced.controlMode` validation key.
    engine_id: &'static str,
    /// The job's LoRA/LoKr stack, applied over the control-branch base at load and priced into the
    /// conditioning floor. (PiD now rides `load_spec.pid` rather than a separate field.)
    adapters: Vec<gen_core::AdapterSpec>,
}

#[cfg(test)]
pub(super) fn zimage_strict_control_test_fixture(
    path: PathBuf,
    is_base: bool,
) -> ZImageStrictControl {
    ZImageStrictControl {
        snapshot: path.clone(),
        load_spec: gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(path.clone())),
        memory: gen_core::GenerationMemory::default(),
        controlnet: path,
        prompt: "p".to_owned(),
        width: 512,
        height: 512,
        steps: if is_base { 50 } else { 8 },
        control_scale: 1.0,
        is_base,
        guidance: if is_base { 4.0 } else { 0.0 },
        sampler: None,
        scheduler: None,
        scheduler_shift: None,
        negative_prompt: if is_base {
            "blurry".to_owned()
        } else {
            String::new()
        },
        engine_id: if is_base {
            ZIMAGE_CTRL_BASE_ENGINE_ID
        } else {
            ZIMAGE_CTRL_ENGINE_ID
        },
        adapters: Vec::new(),
    }
}

#[cfg(test)]
pub(super) fn zimage_strict_control_test_cfg(control: &ZImageStrictControl) -> (bool, f32, &str) {
    (control.is_base, control.guidance, &control.negative_prompt)
}

impl CandleStrictControl for ZImageStrictControl {
    fn engine_id(&self) -> &'static str {
        self.engine_id
    }

    fn engine_label(&self) -> &'static str {
        ZIMAGE_CTRL_ENGINE
    }

    fn stream_tag(&self) -> &'static str {
        "zimage_control"
    }

    fn out_width(&self) -> u32 {
        self.width
    }

    fn out_height(&self) -> u32 {
        self.height
    }

    /// The Z-Image base snapshot + the Fun-ControlNet overlay, plus the PiD decoder pair when this
    /// generation opted in — every path [`Self::load`] holds co-resident (sc-16069).
    fn conditioning_admission(&self) -> ConditioningAdmission {
        let mut overlays = vec![self.controlnet.as_path()];
        overlays.extend(crate::conditioning_fit::pid_paths(
            self.load_spec.pid.as_ref(),
        ));
        // The LoRA/LoKr stack is co-resident with the control branch, so it belongs in both the
        // selected-encoder floor below and the plain snapshot floor.
        overlays.extend(self.adapters.iter().map(|adapter| adapter.path.as_path()));
        if let Some(text_encoder) = self.load_spec.text_encoder.as_ref() {
            let transformer = self.snapshot.join("transformer");
            let vae = self.snapshot.join("vae");
            if transformer.is_dir() && vae.is_dir() {
                overlays.push(crate::weights_source::WeightsSourceExt::path(text_encoder));
                overlays.push(vae.as_path());
                return ConditioningAdmission::Floor(ConditioningFootprint::from_paths(
                    if self.is_base {
                        "Z-Image"
                    } else {
                        "Z-Image Turbo"
                    },
                    "strict-pose Fun-ControlNet branch",
                    &transformer,
                    &overlays,
                ));
            }
        }
        ConditioningAdmission::Floor(ConditioningFootprint::from_paths(
            if self.is_base {
                "Z-Image"
            } else {
                "Z-Image Turbo"
            },
            "strict-pose Fun-ControlNet branch",
            &self.snapshot,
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
// / load-time `GenerationMemory` support to `ZImageControlGenerator` (`SW-7058`).
impl AdmittedCandleStrictControl for ZImageStrictControl {
    type Model = ZImageControl;

    fn load(&self) -> WorkerResult<Self::Model> {
        let paths = ZImageControlPaths {
            snapshot: self.snapshot.clone(),
            text_encoder: None,
            control: self.controlnet.clone(),
            // Base `z_image` (sc-8680) → the faithful undistilled control path (shift-6.0, ~50-step,
            // real CFG); `z_image_turbo` → the distilled Turbo path (byte-unchanged).
            base: self.is_base,
            adapters: self.adapters.clone(),
        };
        self.load_spec
            .read_prepared_files_unchanged(|| {
                let model =
                    ZImageControl::load_with_memory_spec(&paths, &self.load_spec, self.memory)?;
                match self.load_spec.pid.as_ref() {
                    Some(pid) => model.with_pid(pid),
                    None => Ok(model),
                }
            })
            .map_err(|error| {
                crate::generation_error("Z-Image strict-pose control load failed", error)
            })
    }

    fn generate_one(
        &self,
        model: &Self::Model,
        control: &Image,
        // This lane renders without a pre-load plan (`requires_preload_plan` is false).
        _plan: Option<&gen_core::RenderPlan>,
        seed: u64,
        cancel: &CancelFlag,
        // Forward the per-item preview sink into the provider; `None` remains the zero-cost default.
        preview: &gen_core::PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> WorkerResult<super::candle_strict_control::CompletedControlImage> {
        // `guidance` + `negative_prompt` drive the base-mode real-CFG denoise; the distilled Turbo path
        // ignores both (single cond forward), so a `None`/value is inert there. We always forward the
        // resolved base values — they only take effect when `base = true` in the loaded `ZImageControl`.
        let req = ZImageControlRequest {
            prompt: self.prompt.clone(),
            width: self.width,
            height: self.height,
            steps: self.steps as usize,
            control_scale: self.control_scale,
            guidance: Some(self.guidance),
            sampler: self.sampler.clone(),
            scheduler: self.scheduler.clone(),
            scheduler_shift: self.scheduler_shift,
            negative_prompt: (!self.negative_prompt.trim().is_empty())
                .then(|| self.negative_prompt.clone()),
            seed,
            // PiD opt-in (sc-8044): in lockstep with the `with_pid` load — `is_some()` ⇒ decoder loaded.
            use_pid: self.load_spec.pid.is_some(),
            // The exact declaration/provider selector owns this request-scoped lifecycle block.
            // A refusal leaves it at the all-disabled default, preserving the historical dense path;
            // an admitted strict-control contract threads the same value through load and request.
            memory: self.memory,
            preview: preview.clone(),
            cancel: cancel.clone(),
            // This lane does not thread PAG yet; `None` runs no extra pass (the pre-pin behaviour).
            pag: None,
        };
        let completed = model
            .generate_with_execution_report(&req, control, on_progress)
            .map_err(|error| {
                super::render::generation_error("Z-Image strict-pose generation failed", error)
            })?;
        completed_control_image(completed)
    }
}

/// Real candle Z-Image strict-control generation: one image per pose, each conditioned on a full DWPose
/// skeleton (`controlMode` unset) or a canny/depth control map. Serves both `z_image_turbo` (8-step
/// distilled) and the base `z_image` (full-CFG, ~50-step; sc-8379) — same candle `ZImageControl` engine,
/// model-selected base/control repos + step default + engine-id validation row. Resolves the base +
/// control weights, then hands a [`ZImageStrictControl`] to the shared [`run_candle_strict_control`]
/// driver, which validates the requested kind against the model's `supported_kinds`, preprocesses each
/// pose's control map, runs the per-pose loop, and scores against any identity reference. The pose path is
/// byte-preserved.
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_candle_zimage_control_stream(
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
        .reject_active_nag("dedicated pose/control generation")
        .map_err(WorkerError::InvalidPayload)?;
    request
        .reject_active_pag("Candle Z-Image pose control")
        .map_err(WorkerError::InvalidPayload)?;
    request
        .reject_active_nag("Candle Z-Image pose control")
        .map_err(WorkerError::InvalidPayload)?;
    let is_base = is_zimage_base_model(&request.model);
    let engine_id = if is_base {
        ZIMAGE_CTRL_BASE_ENGINE_ID
    } else {
        ZIMAGE_CTRL_ENGINE_ID
    };
    let base = resolve_zimage_control_base(request, settings)?.ok_or_else(|| {
        let label = if is_base { "Z-Image" } else { "Z-Image-Turbo" };
        WorkerError::InvalidPayload(format!("Z-Image base ({label}) weights not found"))
    })?;
    let (control_repo, control_file) = zimage_control_repo_file(request)?;
    let control_revision =
        trusted_control_weight_revision(request, engine_id, &control_repo, &control_file)?;
    let controlnet = ensure_zimage_control_weights(api, settings, job, request).await?;

    let steps = zimage_control_steps(request);
    let control_scale = super::sampling::resolved_f32_clamped(
        request,
        "controlScale",
        ZIMAGE_CTRL_DEFAULT_SCALE,
        0.0..=2.0,
    );
    let repo = crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .unwrap_or_else(|| zimage_control_base_default_repo(&request.model))
        .to_owned();
    // Base-mode real-CFG surface (sc-8680): resolve the guidance scale + negative prompt for the
    // undistilled base `z_image` control path. Inert on Turbo (the distilled path ignores both), so we
    // resolve them unconditionally and gate on `is_base` at request-build time.
    let guidance = zimage_control_guidance(request);
    let negative_prompt = request.negative_prompt.clone();

    let pose_count = execution.pose_source_count();
    // Per-generation PiD decode (epic 7840, sc-8044): resolve the `zimage-turbo`/`flux` PiD student + Gemma
    // when `advanced.usePid` is set and the snapshots are cached; else `None` → native Z-Image VAE.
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
        is_base.then_some(guidance),
        Some(ZIMAGE_CTRL_ENGINE),
    );
    // Mark PiD output on the sidecar (NSCLv1 NC flows to PiD output); record whether PiD actually ran.
    raw_settings.insert("usePid".to_owned(), Value::Bool(use_pid));

    let adapters = resolve_adapters(request, settings)?;
    let mut selected_spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(base.clone()))
        .with_resolved_route(request.model.clone())
        .with_control(gen_core::WeightsSource::File(controlnet.clone()));
    if let Some(pid) = pid_weights.as_ref() {
        selected_spec = selected_spec.with_pid(pid.checkpoint.clone(), pid.gemma.clone());
    }
    let unattached_selected_spec = selected_spec;
    let attached_selected_spec =
        attach_manifest_text_encoder(unattached_selected_spec, engine_id, request, settings)?;
    let mut selected_spec = attached_selected_spec.into_load_spec();
    let tier = candle_resolved_tier_key(request, &base, false);
    selected_spec = crate::memory_route_registry::evaluate_declared_candle_load_shape(
        engine_id,
        Some(tier),
        crate::memory_route_registry::MemoryRouteMode::from_request(&request.mode),
        &request.model_manifest_entry,
        selected_spec,
        false,
    );
    let control_bytes = std::fs::metadata(&controlnet)
        .ok()
        .filter(|metadata| metadata.is_file())
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    let artifact_is_certified = control_bytes > 0
        && candle_certified_load_spec(
            engine_id,
            settings,
            &selected_spec,
            &request.model_manifest_entry,
            tier,
        )
        && candle_certified_hf_artifact_path(
            settings,
            &control_repo,
            &control_revision,
            Path::new(&control_file),
            &controlnet,
        );
    let budget = crate::admission::budget::probe_candle_vram_budget(&settings.gpu_id)
        .await
        .ok();
    let needed = crate::vram_gate::predicted_peak_gb_with_adapter_bytes(
        &request.model_manifest_entry,
        tier,
        control_bytes,
    );
    let exact_replay_pin = request.exact_replay_memory_pin();
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "candle",
        tier,
        width,
        height,
        1,
        1,
        control_bytes,
        &request.mode,
        exact_replay_pin.is_some(),
    );
    let reserve_gb = budget.map_or(0.0, crate::vram_gate::ladder_reserve_gb);
    let live_budget_bytes = budget.map(|b| {
        let free_b = crate::admission::budget::gib_to_bytes_rounded(b.free_gb);
        let default_res = crate::admission::budget::gib_to_bytes_rounded(reserve_gb);
        let res = cell_minimum.as_ref().map_or(default_res, |m| {
            m.reserve_rule.resolve_reserve_bytes(default_res)
        });
        free_b.saturating_sub(res)
    });
    // Declaration refusal is terminal. In particular, Control+PiD is not the declared
    // SingleControl profile; it must keep the historical dense/default request memory and cannot
    // re-enter the generic selector through its provider contract or estimate fallback.
    let evaluation = if selected_spec.load_shape_declaration_result
        == gen_core::LoadShapeDeclarationResult::Applied
    {
        crate::candle_memory_strategy::evaluate_shared_image_priced_with_resources_and_pag_and_minimum(
            engine_id,
            &request.model,
            &selected_spec,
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
                reference_count: 1,
            },
            true,
            use_pid,
            false,
            false,
            budget,
            reserve_gb,
            needed,
            control_bytes,
            gen_core::MemoryCacheState::Cold,
            None,
            None,
            0,
            None,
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
    let memory = evaluation
        .as_ref()
        .and_then(|evaluation| evaluation.memory)
        .unwrap_or_default();
    if let Some(evaluation) = evaluation {
        sceneworks_core::admission::stamp_memory_strategy_rung(
            &mut raw_settings,
            evaluation.context.selection.strategy,
            "candle",
            None,
            Some(evaluation.context.predicted_peak_bytes),
        );
    }

    let (sampler, scheduler, scheduler_shift) =
        super::sampling::read_resolved_image_sampling_knobs(request);
    let provider = ZImageStrictControl {
        snapshot: base,
        load_spec: selected_spec,
        memory,
        controlnet,
        prompt: request.prompt.clone(),
        width,
        height,
        steps,
        control_scale,
        is_base,
        guidance,
        sampler,
        scheduler,
        scheduler_shift,
        negative_prompt,
        engine_id,
        adapters,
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
