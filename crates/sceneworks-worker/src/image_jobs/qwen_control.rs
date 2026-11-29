use super::adapters::resolve_adapters;
use super::artifact_resolution::standard_tier_dir_for_repo;
use super::candle_strict_control::completed_control_image;
use super::conditioning::pose_entries;
use super::load_spec::attach_manifest_text_encoder;
#[cfg(target_os = "macos")]
use super::qwen::qwen_control_raw_settings;
#[cfg(target_os = "macos")]
use super::qwen::QWEN_CONTROL_ENGINE_ID;
#[cfg(target_os = "macos")]
use super::qwen::QWEN_CONTROL_FILE;
use super::run_candle_strict_control;
use super::sampling::resolved_option_or_manifest_f32;
use super::sampling::resolved_option_or_manifest_u32;
use super::strict_control::trusted_control_weight_revision;
use super::tier_resolver::qwen_control_tier_subdir;
use super::CancelFlag;
use super::CandleStrictControl;
use super::Image;
use super::ImagePlan;
use super::ImageRequest;
use super::Progress;
use super::QwenFunControl;
use super::QwenFunControlPaths;
use super::QwenFunControlRequest;
use crate::ensure_hf_cached_file;
use crate::huggingface_snapshot_dir;
use crate::resolve_app_managed_model_dir;
use crate::safe_weight_filename;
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

use crate::conditioning_fit::{ConditioningAdmission, ConditioningFootprint};

// Candle (Windows/CUDA) Qwen-Image 2512-Fun-Controlnet-Union (strict control) route (sc-5489 origin /
// sc-8350 repoint, epic 8236) — `qwen_image` + `advanced.poses` off-Mac via
// `runtime_cuda::providers::qwen_image::QwenFunControl`. The candle sibling of the MLX Qwen 2512-Fun strict-control path
// (qwen.rs `generate_qwen_control_stream`): one image per pose (or, with `advanced.controlMode =
// canny|depth` + a source, an auto-derived canny / Depth-Anything-V2 map), each fed to the VACE-style
// 2512-Fun-Controlnet-Union branch overlaid on the Qwen-Image-2512 base. sc-9870: the control overlay is
// now the SceneWorks PACKED tier (`SceneWorks/qwen-image-2512-fun-controlnet-union`, per-quant q4/q8/bf16
// subdirs), resolved per `advanced.mlxQuantize`, replacing the dense alibaba-pai overlay staging.
//
// **sc-8350 source swap.** This lane previously loaded the InstantX `Qwen-Image-ControlNet-Union`
// checkpoint (`QwenControl`, a residual-ControlNet on the `Qwen/Qwen-Image` base). It now rides the
// 2512-Fun-Union VACE engine (`QwenFunControl`) on the `Qwen/Qwen-Image-2512` base — input-agnostic
// (pose/canny/depth, no mode index), matching the `STRICT_CONTROL_ENGINES` `qwen_image_control` row. The
// candle-gen InstantX `control.rs` engine (`QwenControl`) stays in the crate but is no longer used by the
// worker.
//
// **Candle-only.** macOS keeps the MLX `qwen_image_control` registry generator; the candle `QwenFunControl`
// is a bespoke provider, so this whole file is gated to the Windows/CUDA candle build (the module
// declaration in image_jobs.rs carries the cfg). It is a child module of the `image_jobs` module, so it
// shares that
// module's imports (`parse_poses`/`Settings`/`WorkerResult`/`huggingface_snapshot_dir`/
// `ensure_hf_cached_file`/`start_gen_stream`/… all in scope unqualified).

/// Default 2512-Fun-Controlnet-Union weights (Apache-2.0, input-agnostic VACE control). As of sc-9870
/// (epic 8236) this points at the SceneWorks PACKED control tier — a per-quant matrix whose q4/ q8/ bf16/
/// subdirs each ship a single `model.safetensors` overlay — NOT the old dense alibaba-pai overlay
/// (sc-8350). The exact subdir is selected per `advanced.mlxQuantize` by [`qwen_control_tier_subdir`] so
/// the control overlay tier tracks the base transformer tier for a coherent A/B. The candle
/// `QwenFunControl` engine already packed-detects the overlay (sc-9869), so nothing downstream changes.
/// Same repo the MLX path uses (`qwen.rs` — the shared `STRICT_CONTROL_ENGINES` `qwen_image_control` row).
const QWEN_CONTROL_REPO: &str = "SceneWorks/qwen-image-2512-fun-controlnet-union";
/// Pinned revision for the default `QWEN_CONTROL_REPO` (sc-9879, F-077 follow-up). Fetching the mutable
/// `main` branch means a re-push (or a compromised token) could silently swap the ControlNet overlay we
/// load; pin the exact commit for defense-in-depth (mirrors the other candle control lanes, e.g.
/// `FLUX1_CONTROL_CANDLE_REVISION`). Registered overlays carry their own catalog-authorized immutable
/// revision. The pin is the packed-tier repo's `main` HEAD as of the sc-9870 repoint. HF's tree API still
/// reports each tier file's `lfs.oid`, which `ensure_hf_cached_file` verifies against.
#[cfg(test)]
pub(super) const QWEN_CONTROL_REVISION: &str = "a061fbc42a4744d6a7ec206370fbd3a37d4a7cca";
/// The single packed control file inside each tier subdir (`q4/`, `q8/`, `bf16/`). Deterministic —
/// the packed tier ships exactly one `model.safetensors` per subdir, so the sc-8350 two-overlay
/// ambiguity is naturally resolved.
pub(super) const QWEN_CONTROL_FILE: &str = "model.safetensors";
/// The Qwen-Image-2512 base diffusers repo when the manifest omits `repo` (the 2512-Fun base, sc-8350).
pub(super) const QWEN_CONTROL_DEFAULT_REPO: &str = "Qwen/Qwen-Image-2512";
/// ControlNet conditioning-scale default (the strict-pose tier).
pub(super) const QWEN_CONTROL_DEFAULT_SCALE: f32 = 1.0;
/// Denoise-steps default (Qwen-Image production).
const QWEN_CONTROL_DEFAULT_STEPS: u32 = 30;
/// CFG default.
const QWEN_CONTROL_DEFAULT_GUIDANCE: f32 = 4.0;
/// The adapter/engine id recorded on candle Qwen control assets (distinct from the txt2img
/// `candle_qwen` lane).
pub(super) const QWEN_CONTROL_ENGINE: &str = "candle_qwen_control";
/// The [`STRICT_CONTROL_ENGINES`] catalog id this candle lane validates `advanced.controlMode` against
/// (the `qwen_image_control` row — `{Pose, Canny, Depth}`). As of sc-8350 the candle lane loads the
/// 2512-Fun-Controlnet-Union checkpoint on the Qwen-Image-2512 base (`QwenFunControl`); sc-9870 repoints
/// the control overlay at the packed tier, matching the table's `qwen_image_control` repo
/// (`SceneWorks/qwen-image-2512-fun-controlnet-union`) exactly — consistent with the MLX `qwen.rs` lane.
pub(super) const QWEN_CONTROL_ENGINE_ID: &str = "qwen_image_control";

/// Model ids the candle Qwen ControlNet route accepts.
fn is_qwen_control_model(model: &str) -> bool {
    model == "qwen_image"
}

/// Resolve the Qwen-Image-2512 base (diffusers) snapshot: an explicit `modelPath` (advanced or manifest) →
/// the HF cache snapshot for the manifest `repo` (default `Qwen/Qwen-Image-2512`, sc-8350). `None` ⇒ not
/// present locally (the candle lane refuses the job; no fallback is attempted). Mirrors
/// `resolve_kolors_ipadapter_base`.
fn resolve_qwen_control_base(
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
        return resolve_app_managed_model_dir(settings, &path, "Qwen control modelPath").map(Some);
    }
    let repo = crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .unwrap_or_else(|| {
            crate::engines::default_repo_for(&request.model).unwrap_or(QWEN_CONTROL_DEFAULT_REPO)
        });
    Ok(standard_tier_dir_for_repo(
        settings,
        request,
        repo,
        huggingface_snapshot_dir(&settings.data_dir, repo),
    ))
}

/// True when this is a candle-eligible Qwen strict-pose job: `qwen_image` with a non-empty
/// `advanced.poses`, not edit mode, whose base resolves locally. Mirrors
/// `jobs_store::qwen_control_candle_eligible` so the worker and router agree.
pub(super) fn qwen_control_available(request: &ImageRequest, settings: &Settings) -> bool {
    qwen_control_available_with_pose_count(request, settings, pose_entries(request).len())
}

pub(super) fn qwen_control_available_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> bool {
    qwen_control_available_with_pose_count(execution, settings, execution.pose_source_count())
}

fn qwen_control_available_with_pose_count(
    request: &ImageRequest,
    settings: &Settings,
    pose_count: usize,
) -> bool {
    is_qwen_control_model(&request.model)
        && request.mode != "edit_image"
        && pose_count > 0
        && matches!(resolve_qwen_control_base(request, settings), Ok(Some(_)))
}

/// Resolve denoise steps: `advanced.steps` (clamped 1..=100) → manifest `steps` → default (30).
fn qwen_control_steps(request: &ImageRequest) -> u32 {
    resolved_option_or_manifest_u32(request, "steps", QWEN_CONTROL_DEFAULT_STEPS, 1..=100)
}

/// Resolve guidance: `advanced.guidanceScale` → manifest `guidanceScale` → default (4.0), clamped.
fn qwen_control_guidance(request: &ImageRequest) -> f32 {
    resolved_option_or_manifest_f32(
        request,
        "guidanceScale",
        QWEN_CONTROL_DEFAULT_GUIDANCE,
        0.0..=30.0,
    )
}

/// The (repo, repo-relative file path) of the ControlNet weights.
///
/// Default (sc-9870): the SceneWorks packed control tier — repo [`QWEN_CONTROL_REPO`], file
/// `<tier>/model.safetensors` where `<tier>` is [`qwen_control_tier_subdir`] (per `advanced.mlxQuantize`).
/// Deterministic single-file resolution — each tier subdir ships exactly one `model.safetensors`.
///
/// A registered overlay may provide a catalog-authorized repo/file/revision tuple. When a filename is
/// present the tier subdir is NOT applied (the tuple addresses a specific file directly).
pub(super) fn qwen_control_repo_file(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<(String, String)> {
    let cw = super::strict_control::resolved_control_weights(request);
    let pick = |key: &str| {
        cw.and_then(|fields| match key {
            "repo" => fields.repo.valid_trimmed(),
            "filename" => fields.filename.valid_trimmed(),
            _ => None,
        })
        .map(str::to_owned)
    };
    let repo = pick("repo").unwrap_or_else(|| QWEN_CONTROL_REPO.to_owned());
    let file = match pick("filename") {
        // Explicit override — a plain-component file in the override repo (no tier subdir).
        Some(name)
            if sceneworks_core::control_weights::shipped_control_weight(
                QWEN_CONTROL_ENGINE_ID,
                &repo,
                &name,
            )
            .is_some() =>
        {
            name
        }
        Some(name) => safe_weight_filename(&name, "advanced.controlWeights.filename")?,
        // Default packed tier — `<tier>/model.safetensors` selected by `advanced.mlxQuantize`, whose
        // DEFAULT tier is clamped to the installed overlay so a plain default job never forces a new
        // fetch (sc-10726).
        None => {
            let snapshot = (repo == QWEN_CONTROL_REPO)
                .then(|| {
                    sceneworks_core::control_weights::default_control_revision(
                        QWEN_CONTROL_ENGINE_ID,
                    )
                    .expect("shipped Qwen control revision")
                })
                .and_then(|revision| {
                    crate::model_jobs::huggingface_pinned_snapshot_dir(
                        &settings.data_dir,
                        &repo,
                        revision,
                    )
                });
            format!(
                "{}/{QWEN_CONTROL_FILE}",
                qwen_control_tier_subdir(request, snapshot.as_deref())
            )
        }
    };
    trusted_control_weight_revision(request, QWEN_CONTROL_ENGINE_ID, &repo, &file)?;
    Ok((repo, file))
}

/// Resolve the 2512-Fun-Controlnet-Union weight **file** the `QwenFunControl` provider loads (sc-8350),
/// downloading on first use. Order: an env-pinned file (`SCENEWORKS_CONTROLNET_QWEN`) → a whole-repo HF
/// cache snapshot → download into the app cache.
async fn ensure_qwen_control_weights(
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
    let (repo, file) = qwen_control_repo_file(request, settings)?;
    if let Ok(p) = std::env::var("SCENEWORKS_CONTROLNET_QWEN") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
    }
    let revision = trusted_control_weight_revision(request, QWEN_CONTROL_ENGINE_ID, &repo, &file)?;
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
        cancel_message: "Qwen strict-pose generation canceled while fetching control weights.",
        fresh_download: false,
    };
    let dst = settings
        .data_dir
        .join("cache")
        .join("controlnet-qwen")
        .join(&file);
    // Pin the exact commit for the default control repo so `main` moving under us can't swap the
    // ControlNet overlay (sc-9879). sc-9870 (merged concurrently) repointed `QWEN_CONTROL_REPO` from
    // `alibaba-pai/Qwen-Image-2512-Fun-Controlnet-Union` to the first-party SceneWorks PACKED tier
    // (`SceneWorks/qwen-image-2512-fun-controlnet-union`, per-quant `<tier>/model.safetensors`); the pin
    // below is that repo's verified `main` HEAD. Registered overlays carry their own immutable pin.
    ensure_hf_cached_file(&context, &repo, &revision, &file, &dst).await?;
    Ok(dst)
}

/// Flat telemetry recorded on candle Qwen control assets.
pub(super) fn qwen_control_raw_settings(
    request: &ImageRequest,
    repo: &str,
    steps: u32,
    guidance: f32,
    control_scale: f32,
    pose_count: usize,
) -> JsonObject {
    super::tier_resolver::control_raw_settings(
        request,
        repo,
        steps,
        control_scale,
        pose_count,
        super::tier_resolver::ControlBackend::Candle,
        Some(guidance),
        Some(QWEN_CONTROL_ENGINE),
    )
}

/// The per-lane half of the candle Qwen 2512-Fun strict-control [`CandleStrictControl`] driver (sc-8304 /
/// sc-8350): the resolved base + 2512-Fun-Union control weight paths + the request numerics. Qwen runs
/// true CFG, so it carries a negative prompt + guidance. Moved onto the blocking thread, loaded once,
/// drives every pose.
pub(super) struct QwenStrictControl {
    qwen_base: PathBuf,
    load_spec: gen_core::LoadSpec,
    controlnet: PathBuf,
    prompt: String,
    negative: String,
    width: u32,
    height: u32,
    steps: u32,
    sampling: gen_core::GenerationRequest,
    pag_workspace_bytes: Option<u64>,
    guidance: f32,
    control_scale: f32,
    adapters: Vec<gen_core::AdapterSpec>,
}

#[cfg(test)]
pub(super) fn qwen_strict_control_test_fixture(path: PathBuf) -> QwenStrictControl {
    QwenStrictControl {
        qwen_base: path.clone(),
        load_spec: gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(path.clone()))
            .with_control(gen_core::WeightsSource::File(path.clone())),
        controlnet: path,
        prompt: "p".to_owned(),
        negative: "n".to_owned(),
        width: 512,
        height: 512,
        steps: 30,
        sampling: gen_core::GenerationRequest::default(),
        pag_workspace_bytes: None,
        guidance: 4.0,
        control_scale: 1.0,
        adapters: Vec::new(),
    }
}

impl QwenStrictControl {
    /// Build this lane's bespoke request. Split out of [`CandleStrictControl::generate_one`] so the
    /// preview wiring is reachable without a loaded provider — see
    /// `candle_strict_control_requests_carry_the_live_preview_sink` in `image_jobs::tests`, which
    /// calls this and asserts an emitted frame reaches the sink the driver supplied.
    ///
    /// `preview` is the job's live sink and is **cloned onto the request**, never defaulted (epic 16948,
    /// sc-16962). At inference `5b6d6aa`, Qwen-Image emits per-step latent previews from t2i, edit
    /// and `control_fun` (introduced by sc-16952). Frames are of the developing target only — the
    /// control hint's
    /// VACE latents never reach the sampler's running latent.
    pub(super) fn control_request(
        &self,
        seed: u64,
        cancel: &CancelFlag,
        preview: &gen_core::PreviewSink,
    ) -> QwenFunControlRequest {
        QwenFunControlRequest {
            prompt: self.prompt.clone(),
            negative: self.negative.clone(),
            width: self.width,
            height: self.height,
            steps: self.steps as usize,
            sampler: self.sampling.sampler.as_deref().map(str::to_owned),
            scheduler: self.sampling.scheduler.as_deref().map(str::to_owned),
            scheduler_shift: self.sampling.scheduler_shift,
            guidance: self.guidance,
            control_scale: self.control_scale,
            pag: self.sampling.features.pag.clone(),
            seed,
            cancel: cancel.clone(),
            preview: preview.clone(),
        }
    }
}

impl CandleStrictControl for QwenStrictControl {
    type Model = QwenFunControl;

    fn engine_id(&self) -> &'static str {
        QWEN_CONTROL_ENGINE_ID
    }

    fn engine_label(&self) -> &'static str {
        QWEN_CONTROL_ENGINE
    }

    fn stream_tag(&self) -> &'static str {
        "qwen_control"
    }

    fn out_width(&self) -> u32 {
        self.width
    }

    fn out_height(&self) -> u32 {
        self.height
    }

    /// The Qwen-Image-2512 base tier dir + the packed 2512-Fun-Controlnet-Union overlay file, exactly
    /// the two paths [`Self::load`] hands `QwenFunControlPaths` (sc-16069), plus any active PAG
    /// working-buffer workspace bytes (SW-7180).
    fn conditioning_admission(&self) -> ConditioningAdmission {
        // The control overlay plus the user LoRA stack — both are co-resident with whichever base
        // shape is picked below, so they are priced into either floor.
        let mut overlays = vec![self.controlnet.as_path()];
        overlays.extend(self.adapters.iter().map(|adapter| adapter.path.as_path()));
        let pag_workspace_bytes = self.pag_workspace_bytes.unwrap_or_else(|| {
            crate::execution_planner::pag_workspace_bytes(
                self.width,
                self.height,
                1,
                self.steps,
                None,
                self.sampling.features.pag.as_ref(),
            )
        });
        let footprint = if let Some(text_encoder) = self.load_spec.text_encoder.as_ref() {
            let transformer = self.qwen_base.join("transformer");
            let vae = self.qwen_base.join("vae");
            if transformer.is_dir() && vae.is_dir() {
                let mut staged = vec![
                    crate::weights_source::WeightsSourceExt::path(text_encoder),
                    vae.as_path(),
                ];
                staged.extend(overlays.iter().copied());
                ConditioningFootprint::from_paths(
                    "Qwen-Image",
                    "strict-pose ControlNet branch",
                    &transformer,
                    &staged,
                )
            } else {
                ConditioningFootprint::from_paths(
                    "Qwen-Image",
                    "strict-pose ControlNet branch",
                    &self.qwen_base,
                    &overlays,
                )
            }
        } else {
            ConditioningFootprint::from_paths(
                "Qwen-Image",
                "strict-pose ControlNet branch",
                &self.qwen_base,
                &overlays,
            )
        };
        ConditioningAdmission::Floor(footprint.with_workspace_bytes(pag_workspace_bytes))
    }

    fn load(&self) -> WorkerResult<Self::Model> {
        let paths = QwenFunControlPaths {
            qwen_base: self.qwen_base.clone(),
            text_encoder: None,
            controlnet: self.controlnet.clone(),
            adapters: self.adapters.clone(),
        };
        QwenFunControl::load_with_spec(&paths, &self.load_spec).map_err(|error| {
            crate::generation_error("Qwen 2512-Fun strict-control load failed", error)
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
        preview: &gen_core::PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> WorkerResult<super::candle_strict_control::CompletedControlImage> {
        let req = self.control_request(seed, cancel, preview);
        let completed = model
            .generate_with_execution_report(&req, control, on_progress)
            .map_err(|error| {
                super::render::generation_error(
                    "Qwen 2512-Fun strict-control generation failed",
                    error,
                )
            })?;
        completed_control_image(completed)
    }
}

/// Real candle Qwen strict-pose generation: one image per pose, each conditioned on a full DWPose skeleton
/// (`controlMode` unset) or a canny/depth control map. Resolves the Qwen-Image-2512 base + 2512-Fun control weights, then
/// hands a [`QwenStrictControl`] to the shared [`run_candle_strict_control`] driver (validation against
/// `qwen_image_control`'s `supported_kinds`, per-pose preprocessing, scoring). `generate` takes the
/// per-job `CancelFlag` + a `Progress` callback (per-step streaming + mid-denoise cancel). The pose path
/// is byte-preserved.
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_candle_qwen_control_stream(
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
    let _ = super::sampling::resolve_bespoke_pag(request)?;
    let qwen_base = resolve_qwen_control_base(request, settings)?.ok_or_else(|| {
        WorkerError::InvalidPayload("Qwen-Image base weights not found".to_owned())
    })?;
    let controlnet = ensure_qwen_control_weights(api, settings, job, request).await?;

    let steps = qwen_control_steps(request);
    let guidance = qwen_control_guidance(request);
    let control_scale = super::sampling::resolved_f32_clamped(
        request,
        "controlScale",
        QWEN_CONTROL_DEFAULT_SCALE,
        0.0..=2.0,
    );
    let repo = crate::payload::trimmed_string(request.model_manifest_entry.get("repo"))
        .unwrap_or_else(|| {
            crate::engines::default_repo_for(&request.model).unwrap_or(QWEN_CONTROL_DEFAULT_REPO)
        })
        .to_owned();

    let pose_count = execution.pose_source_count();
    let raw_settings =
        qwen_control_raw_settings(request, &repo, steps, guidance, control_scale, pose_count);
    // The adapter stack rides the LoadSpec, not `QwenFunControlPaths`: `load_with_spec` rebuilds the
    // paths from the admitted spec, so a stack left only on the paths struct is silently dropped.
    let adapters = resolve_adapters(request, settings)?;
    let mut base_spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(qwen_base.clone()))
        .with_control(gen_core::WeightsSource::File(controlnet.clone()));
    if !adapters.is_empty() {
        base_spec = base_spec.with_adapters(adapters.clone());
    }
    let attached_selected_spec =
        attach_manifest_text_encoder(base_spec, QWEN_CONTROL_ENGINE_ID, request, settings)?;
    let selected_spec = attached_selected_spec.into_load_spec();

    let pag_workspace_bytes = crate::execution_planner::request_pag_workspace_bytes(
        request,
        request.width,
        request.height,
        1,
        steps,
        None,
    );
    let provider = QwenStrictControl {
        qwen_base,
        load_spec: selected_spec,
        controlnet,
        prompt: request.prompt.clone(),
        negative: request.negative_prompt.clone(),
        width: request.width,
        height: request.height,
        steps,
        sampling: super::sampling::explicit_sampling_request(request),
        pag_workspace_bytes: Some(pag_workspace_bytes),
        guidance,
        control_scale,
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

#[cfg(test)]
mod qwen_control_tier_tests {
    use super::*;
    use serde_json::json;

    fn request(advanced: serde_json::Value) -> ImageRequest {
        let value = json!({ "model": "qwen_image", "advanced": advanced });
        let authored = value.as_object().unwrap();
        let mut effective = authored.clone();
        if let Some("0") = effective
            .get("advanced")
            .and_then(|value| value.get("mlxQuantize"))
            .and_then(serde_json::Value::as_str)
        {
            effective
                .get_mut("advanced")
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert("mlxQuantize".to_owned(), json!(0));
        }
        ImageRequest::from_resolved(authored, &effective).unwrap()
    }

    /// Write a present `<tier>/model.safetensors` overlay so [`qwen_control_tier_subdir`]'s clamp sees
    /// the tier as installed.
    fn seed_tier(root: &Path, tier: &str) {
        let dir = root.join(tier);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(QWEN_CONTROL_FILE), b"x").unwrap();
    }

    /// sc-10726: the plain default (no `advanced.mlxQuantize`) resolves the app-wide Q8 default when the
    /// q8 overlay is on disk, and every explicit pick is honored as-is (an explicit request may fetch its
    /// tier on demand, so it is NOT clamped to what's installed). Mirrors the MLX lane's test.
    #[test]
    fn default_prefers_installed_q8_and_honors_explicit_picks() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        seed_tier(root, "q4");
        seed_tier(root, "q8");
        seed_tier(root, "bf16");

        assert_eq!(
            qwen_control_tier_subdir(&request(json!({})), Some(root)),
            "q8"
        );
        assert_eq!(
            qwen_control_tier_subdir(&request(json!({ "mlxQuantize": 4 })), Some(root)),
            "q4"
        );
        assert_eq!(
            qwen_control_tier_subdir(&request(json!({ "mlxQuantize": 8 })), Some(root)),
            "q8"
        );
        assert_eq!(
            qwen_control_tier_subdir(&request(json!({ "mlxQuantize": 0 })), Some(root)),
            "bf16"
        );
        assert_eq!(
            qwen_control_tier_subdir(&request(json!({ "mlxQuantize": "0" })), Some(root)),
            "bf16"
        );
    }

    /// sc-10726 acceptance #3: on a legacy/partial install carrying ONLY the q4 overlay, the plain
    /// default must resolve q4 — NOT the app-wide q8 default — so it never forces a NEW q8 on-demand
    /// fetch (via [`ensure_qwen_control_weights`]). An EXPLICIT q8 pick is still returned verbatim.
    #[test]
    fn default_clamps_to_only_installed_q4() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        seed_tier(root, "q4");

        assert_eq!(
            qwen_control_tier_subdir(&request(json!({})), Some(root)),
            "q4"
        );
        seed_tier(root, "bf16");
        assert_eq!(
            qwen_control_tier_subdir(&request(json!({})), Some(root)),
            "bf16"
        );
        assert_eq!(
            qwen_control_tier_subdir(&request(json!({ "mlxQuantize": 8 })), Some(root)),
            "q8"
        );
    }

    /// With NO snapshot cached yet (or an empty snapshot), the default falls back to `q8` — the
    /// fresh-install co-requisite the base download brings alongside the base tier.
    #[test]
    fn default_falls_back_to_q8_when_nothing_installed() {
        assert_eq!(qwen_control_tier_subdir(&request(json!({})), None), "q8");
        let empty = tempfile::tempdir().unwrap();
        assert_eq!(
            qwen_control_tier_subdir(&request(json!({})), Some(empty.path())),
            "q8"
        );
    }

    #[test]
    fn conditioning_admission_charges_active_pag_workspace_bytes_and_zero_when_inactive() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().join("base");
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("model.safetensors"), vec![0u8; 4096]).unwrap();
        let control = tmp.path().join("control.safetensors");
        std::fs::write(&control, vec![0u8; 2048]).unwrap();

        let inactive_req = ImageRequest::from_resolved(
            json!({ "model": "qwen_image", "width": 1024, "height": 1024, "advanced": { "steps": 30 } })
                .as_object()
                .unwrap(),
            json!({ "model": "qwen_image", "width": 1024, "height": 1024, "advanced": { "steps": 30 } })
                .as_object()
                .unwrap(),
        )
        .unwrap();
        let inactive_pag_bytes = crate::execution_planner::request_pag_workspace_bytes(
            &inactive_req,
            1024,
            1024,
            1,
            30,
            None,
        );
        assert_eq!(inactive_pag_bytes, 0);

        let mut provider = qwen_strict_control_test_fixture(base.clone());
        provider.controlnet = control.clone();
        provider.width = 1024;
        provider.height = 1024;
        provider.steps = 30;
        provider.pag_workspace_bytes = Some(inactive_pag_bytes);
        let ConditioningAdmission::Floor(inactive_footprint) = provider.conditioning_admission()
        else {
            panic!("qwen control must emit a floor footprint");
        };
        assert_eq!(inactive_footprint.base_bytes, 4096);
        assert_eq!(inactive_footprint.overlay_bytes, 2048);
        assert_eq!(inactive_footprint.workspace_bytes, 0);

        let active_value = json!({
            "model": "qwen_image",
            "width": 1024,
            "height": 1024,
            "advanced": {
                "steps": 30,
                "pag": { "scale": 1.5, "layers": [2], "start": 0.1, "stop": 0.9 }
            }
        });
        let active_req = ImageRequest::from_resolved(
            active_value.as_object().unwrap(),
            active_value.as_object().unwrap(),
        )
        .unwrap();
        let active_pag_bytes = crate::execution_planner::request_pag_workspace_bytes(
            &active_req,
            1024,
            1024,
            1,
            30,
            None,
        );
        assert!(active_pag_bytes > 0);

        provider.sampling = super::super::sampling::explicit_sampling_request(&active_req);
        provider.pag_workspace_bytes = Some(active_pag_bytes);
        let ConditioningAdmission::Floor(active_footprint) = provider.conditioning_admission()
        else {
            panic!("qwen control must emit a floor footprint");
        };
        assert_eq!(active_footprint.base_bytes, 4096);
        assert_eq!(active_footprint.overlay_bytes, 2048);
        assert_eq!(active_footprint.workspace_bytes, active_pag_bytes);
        let inactive_floor =
            crate::conditioning_fit::conditioning_floor_gb(&inactive_footprint).unwrap();
        let active_floor =
            crate::conditioning_fit::conditioning_floor_gb(&active_footprint).unwrap();
        assert!(active_floor > inactive_floor);
    }
}
