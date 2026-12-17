use super::adapters::resolve_adapters;
use super::admit_conditioning_paths;
use super::artifact_resolution::standard_tier_dir_for_repo;
use super::conditioning::load_reference_image;
use super::conditioning::non_empty;
use super::conditioning::resolve_character_image_likeness_source;
use super::conditioning::stage_likeness;
use super::events::consume_gen_events;
use super::load_spec::candle_artifact_path_matches;
use super::load_spec::candle_certified_hf_artifact_path;
use super::memory::candle_resolved_tier_key;
use super::resolve_seed;
use super::sampling::curated_image_menu;
use super::sampling::normalize_sampling_knob;
use super::sampling::read_resolved_image_sampling_knobs;
use super::sampling::resolved_option_or_manifest_f32;
use super::sampling::resolved_option_or_manifest_u32;
use super::stream::drive_gen_items_scored;
use super::stream::start_gen_stream;
use super::GenerationOutput;
use super::Image;
use super::ImagePlan;
use super::ImageRequest;
use super::IpAdapterKolors;
use super::IpAdapterKolorsPaths;
use super::IpAdapterKolorsRequest;
use crate::ensure_hf_cached_file;
use crate::resolve_app_managed_model_dir;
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

// Candle (Windows/CUDA) Kolors IP-Adapter-Plus reference route (sc-5488, epic 5480) — reference-image
// (identity) conditioning on Kolors off-Mac via `runtime_cuda::providers::kolors::IpAdapterKolors`. The Kolors sibling
// of the candle SDXL IP-Adapter lane (sdxl_ipadapter.rs): CLIP ViT-L/14-336 image tokens injected into
// the vendored SDXL UNet alongside the encoder_hid_proj-projected ChatGLM3 text path, denoised with the
// Kolors leading-Euler sampler.
//
// **Candle-only.** macOS keeps the MLX Kolors IP path (the `Reference` conditioning the registry
// `kolors` generator handles once `with_ip_adapter` installs the K/V — kolors.rs, sc-4767); the candle
// `IpAdapterKolors` is a bespoke provider, so this whole file is gated to the Windows/CUDA candle build
// (the module declaration in image_jobs.rs carries the cfg). It is a child module of the `image_jobs` module, so
// it shares that module's imports (ImageRequest/Settings/WorkerResult/`advanced`/`load_reference_image`/
// `huggingface_snapshot_dir`/`ensure_hf_cached_file`/`start_gen_stream`/… all in scope unqualified).

/// The Kolors IP-Adapter-Plus repo (CLIP ViT-L/14-336 `image_encoder/` + the `image_proj` Resampler +
/// `ip_adapter.*` K/V). Same repo the MLX path uses (`kolors.rs` `KOLORS_IP_ADAPTER_REPO`).
const KOLORS_IPADAPTER_REPO: &str = "Kwai-Kolors/Kolors-IP-Adapter-Plus";
/// The repo revision carrying the **safetensors**: the repo's `main` ships only `.bin` (a torch pickle
/// candle can't read); PR-4 adds `ip_adapter_plus_general.safetensors` + `image_encoder/model.safetensors`.
/// Pinned to the exact commit at the tip of `refs/pr/4` rather than the mutable `refs/pr/4` ref itself
/// (sc-11168 / F-007 — completes the sc-9879 rollout): a force-push to the PR could otherwise swap the
/// adapter/encoder weights we load. The native downloader still verifies each file's own hash on download.
pub(super) const KOLORS_IPADAPTER_REVISION: &str = "5c72aa86cd8d9d23ff406d293c5473820e09e1d9";
/// The IP-Adapter-Plus bundle file (root of the snapshot).
const KOLORS_IPADAPTER_BUNDLE: &str = "ip_adapter_plus_general.safetensors";
/// The CLIP ViT-L/14-336 image-encoder files inside the repo (config + weights).
const KOLORS_IPADAPTER_ENCODER_SRC: [&str; 2] = [
    "image_encoder/config.json",
    "image_encoder/model.safetensors",
];
/// IP-Adapter scale default — the torch `KolorsDiffusersAdapter._ip_adapter_scale` 0.6 (matches the MLX
/// path's `KOLORS_IP_SCALE`, and the candle `IpAdapterKolors::DEFAULT_IP_ADAPTER_SCALE`).
const KOLORS_IPADAPTER_IP_SCALE: f32 = 0.6;
/// Denoise steps default (Kolors production — diffusers `KolorsPipeline`).
const KOLORS_IPADAPTER_DEFAULT_STEPS: u32 = 50;
/// CFG default (Kolors production guidance).
const KOLORS_IPADAPTER_DEFAULT_GUIDANCE: f32 = 5.0;
/// The Kolors base diffusers repo when the manifest omits `repo`.
const KOLORS_IPADAPTER_DEFAULT_REPO: &str = KOLORS_BASE_REPO;
const KOLORS_BASE_REPO: &str = "SceneWorks/kolors-mlx";
const KOLORS_BASE_REVISION: &str = "aadbd49f53b66a33ef1be09384eac409cbc44061";
/// The adapter/engine id recorded on candle Kolors IP-Adapter assets + telemetry (distinct from the
/// txt2img `candle_kolors` lane).
pub(super) const KOLORS_IPADAPTER_ENGINE: &str = "candle_kolors_ipadapter";

/// Model ids the candle Kolors IP-Adapter route accepts.
fn is_kolors_ipadapter_model(model: &str) -> bool {
    model == "kolors"
}

/// Resolve the Kolors base (diffusers) snapshot for the IP-Adapter route: an explicit `modelPath` dir
/// (advanced or manifest) wins, else the HF cache snapshot for the manifest `repo` (default
/// `Kwai-Kolors/Kolors-diffusers`). `None` means the base is not present locally, so the candle lane
/// refuses the job and no fallback is attempted. Mirrors `resolve_sdxl_ipadapter_base`.
fn resolve_kolors_ipadapter_base(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<PathBuf>> {
    if let Some(path) = super::artifact_resolution::model_path_override(request) {
        return resolve_app_managed_model_dir(settings, &path, "Kolors IP-Adapter modelPath")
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

/// True when this is a candle-eligible Kolors IP-Adapter job: the `kolors` model with a reference image
/// (and NOT an img2img/inpaint/edit shape — those are sc-5487) whose base resolves locally. Mirrors
/// `jobs_store::kolors_ipadapter_candle_eligible` so the worker and router agree.
pub(super) fn kolors_ipadapter_available(request: &ImageRequest, settings: &Settings) -> bool {
    is_kolors_ipadapter_model(&request.model)
        && request.mode != "edit_image"
        && non_empty(&request.reference_asset_id)
        && !non_empty(&request.source_asset_id)
        && !non_empty(&request.mask_asset_id)
        && matches!(
            resolve_kolors_ipadapter_base(request, settings),
            Ok(Some(_))
        )
}

/// Resolve denoise steps: `advanced.steps` (clamped 1..=80) → manifest `steps` → default (50).
fn kolors_ipadapter_steps(request: &ImageRequest) -> u32 {
    resolved_option_or_manifest_u32(request, "steps", KOLORS_IPADAPTER_DEFAULT_STEPS, 1..=80)
}

/// Resolve guidance: `advanced.guidanceScale` → manifest `guidanceScale` → default (5.0), clamped.
fn kolors_ipadapter_guidance(request: &ImageRequest) -> f32 {
    resolved_option_or_manifest_f32(
        request,
        "guidanceScale",
        KOLORS_IPADAPTER_DEFAULT_GUIDANCE,
        0.0..=30.0,
    )
}

/// Resolve the Kolors IP-Adapter-Plus snapshot **directory** (`image_encoder/` + the bundle file) the
/// `IpAdapterKolors` provider loads, downloading from the exact immutable IP-Adapter revision on first
/// use. Resolution order: that revision's HF snapshot → that revision's app cache. Mutable env/main/PR
/// sources are intentionally excluded from the production receipt boundary. Returns the directory
/// expected by [`IpAdapterKolorsPaths::ip_adapter`].
async fn ensure_kolors_ipadapter_weights(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    portable_aux: &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
) -> WorkerResult<PathBuf> {
    if portable_aux.has_paths() {
        return portable_aux
            .path("kolors_ip_adapter")
            .map(Path::to_path_buf)
            .ok_or_else(|| {
                WorkerError::InvalidPayload("missing bound Kolors IP-Adapter source".to_owned())
            });
    }
    let has_layout = |dir: &Path| {
        dir.join(KOLORS_IPADAPTER_BUNDLE).is_file()
            && dir
                .join("image_encoder")
                .join("model.safetensors")
                .is_file()
    };
    // Only the immutable revision may authorize an optimized memory request. Mutable env/main
    // overrides formerly bypassed the receipt boundary and are deliberately no longer resolved.
    if let Some(snapshot) = crate::model_jobs::huggingface_pinned_snapshot_dir(
        &settings.data_dir,
        KOLORS_IPADAPTER_REPO,
        KOLORS_IPADAPTER_REVISION,
    ) {
        if has_layout(&snapshot) {
            return Ok(snapshot);
        }
    }
    // Download-on-first-use into the app cache (the snapshot layout: bundle at root + image_encoder/).
    let client = crate::downloads::streaming_download_client();
    let context = DownloadContext {
        api,
        client: &client,
        settings,
        job_id: &job.id,
        cancel_message: "Kolors IP-Adapter generation canceled while fetching weights.",
        fresh_download: false,
    };
    let cache = settings
        .data_dir
        .join("cache")
        .join("ipadapter-kolors")
        .join(KOLORS_IPADAPTER_REVISION);
    ensure_hf_cached_file(
        &context,
        KOLORS_IPADAPTER_REPO,
        KOLORS_IPADAPTER_REVISION,
        KOLORS_IPADAPTER_BUNDLE,
        &cache.join(KOLORS_IPADAPTER_BUNDLE),
    )
    .await?;
    for source in KOLORS_IPADAPTER_ENCODER_SRC {
        let name = source.rsplit('/').next().unwrap_or(source);
        ensure_hf_cached_file(
            &context,
            KOLORS_IPADAPTER_REPO,
            KOLORS_IPADAPTER_REVISION,
            source,
            &cache.join("image_encoder").join(name),
        )
        .await?;
    }
    Ok(cache)
}

/// Real candle Kolors IP-Adapter generation: resolve the reference + weights on the async side, then
/// load the `IpAdapterKolors` provider once + generate each image on the blocking thread. `request.count`
/// images, each its own seed; `generate` takes the per-job `CancelFlag` + a `Progress` callback, so
/// streaming is per-step and cancellation is honoured mid-denoise — same contract as the SDXL IP lane.
pub(super) async fn generate_candle_kolors_ipadapter_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let request = &plan.request;
    let kolors_base = resolve_kolors_ipadapter_base(request, settings)?.ok_or_else(|| {
        WorkerError::InvalidPayload(
            "Kolors IP-Adapter base (Kolors-diffusers) not found".to_owned(),
        )
    })?;
    let reference_id = request
        .reference_asset_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or_else(|| {
            WorkerError::InvalidPayload("Kolors IP-Adapter requires a reference image".to_owned())
        })?;
    let reference = load_reference_image(
        &settings.data_dir,
        &request.project_id,
        reference_id,
        project_path,
    )?;
    let ip_adapter =
        ensure_kolors_ipadapter_weights(api, settings, job, &request.portable_aux).await?;

    // Identity-likeness scoring (epic 4406, sc-4411 plain With-Character): the candle Kolors IP-Adapter
    // lane is the With-Character route for a Kolors model — score every output against the reference face
    // through the SHARED generator-agnostic seam. Eligibility goes through `resolve_character_image_
    // likeness_source` (the SAME gate the macOS lanes use), so the angle/pose/edit exclusion is explicit
    // and self-contained here — NOT dependent on dispatch order (an angle/pose job is excluded by the
    // helper even if it ever reached this lane, so it can never be double-scored). The helper's decode is
    // ignored: the already-decoded `reference` (this lane's generation input, the current job's
    // `referenceAssetId`) is the scorer source, so there is no second decode. Stage the antelopev2 SCRFD +
    // ArcFace bundle; the `!Send` scorer is built ONCE inside the load closure and reused across the N
    // outputs (source embedded once). Staging is non-fatal (failure → scores omitted).
    let score_likeness =
        resolve_character_image_likeness_source(request, settings, project_path).is_some();
    let face_stack_dir = stage_likeness(
        api,
        settings,
        job,
        &request.portable_aux,
        score_likeness,
        "character_image face-stack staging failed; likeness scores omitted",
    )
    .await;
    let likeness_source = face_stack_dir.as_ref().map(|_| reference.clone());
    let likeness_source_ref = reference_id.to_owned();

    let steps = kolors_ipadapter_steps(request);
    let guidance = kolors_ipadapter_guidance(request);
    // SW-7523: `advanced.nag` resolved against the model's declared capability at the guidance
    // this lane sends, before any load; the admission below charges its workspace once.
    let nag = super::lane_controls::resolve_declared_lane_nag(request, Some(guidance))?;
    let ip_scale = super::sampling::resolved_f32_clamped(
        request,
        "ipAdapterScale",
        KOLORS_IPADAPTER_IP_SCALE,
        0.0..=1.0,
    );
    // Curated unified-sampler selection (epic 7114, sc-7432): the candle `IpAdapterKolors` provider
    // honors a curated solver/scheduler via the shared `denoise_curated` primitive (#130). Read +
    // N3-normalize against the shared curated menu. N1: unset ⇒ `None` ⇒ the native default, byte-exact.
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
            crate::engines::default_repo_for(&request.model)
                .unwrap_or(KOLORS_IPADAPTER_DEFAULT_REPO)
        })
        .to_owned();
    let mut raw_settings = super::sampling::ipadapter_raw_settings(
        request,
        &repo,
        steps,
        guidance,
        ip_scale,
        KOLORS_IPADAPTER_ENGINE,
    );

    // Per-image work items: (seed, prompt) — `request.count` images at the reference identity.
    let (width, height) = (request.width, request.height);
    let work: Vec<(i64, String)> = (0..request.count as usize)
        .map(|index| (resolve_seed(request, index), request.prompt.clone()))
        .collect();
    let total = work.len();
    let negative_prompt = request.negative_prompt.clone();
    let adapters = resolve_adapters(request, settings)?;

    // SC-20790: the shared selector is authoritative before any heavyweight IP provider load.
    // Build its contract from the exact base, IP bundle/CLIP tower, and ordered adapter files that
    // the blocking closure receives; the provider recomputes the same contract at load.
    let contract_paths = IpAdapterKolorsPaths {
        kolors_base: kolors_base.clone(),
        ip_adapter: ip_adapter.clone(),
        adapters: adapters.clone(),
    };
    let tier = candle_resolved_tier_key(request, &kolors_base, false);
    let contract = crate::inference_runtime::cuda::memory_helpers::kolors::memory_strategy::provider_contract_for_ip(
        &contract_paths,
    )
    .map_err(|error| crate::generation_error("Kolors IP memory contract failed", error))?;
    let overlay_receipt = crate::candle_memory_strategy::kolors_overlay_receipt_identity(
        KOLORS_IPADAPTER_ENGINE,
        &contract,
        false,
    )?
    .ok_or_else(|| {
        WorkerError::InvalidPayload("Kolors IP provider omitted its exact overlay receipt".into())
    })?;
    let strategy_spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(kolors_base.clone()))
        .with_adapters(adapters.clone())
        .with_ip_adapter(gen_core::WeightsSource::Dir(ip_adapter.clone()));
    let raw_budget = crate::admission::budget::probe_candle_vram_budget(&settings.gpu_id)
        .await
        .ok();
    let predicted_peak = crate::vram_gate::predicted_peak_gb(&request.model_manifest_entry, tier);
    let pinned_ip = candle_certified_hf_artifact_path(
        settings,
        KOLORS_IPADAPTER_REPO,
        KOLORS_IPADAPTER_REVISION,
        Path::new("."),
        &ip_adapter,
    );
    let revision_cache = settings
        .data_dir
        .join("cache")
        .join("ipadapter-kolors")
        .join(KOLORS_IPADAPTER_REVISION);
    let artifact_is_certified = candle_certified_hf_artifact_path(
        settings,
        KOLORS_BASE_REPO,
        KOLORS_BASE_REVISION,
        Path::new(tier),
        &kolors_base,
    ) && (pinned_ip
        || candle_artifact_path_matches(&ip_adapter, &revision_cache));
    let exact_replay_pin = request.exact_replay_memory_pin();
    let overlay_bytes = crate::admission::image::request_overlay_bytes_for_minimum(
        &request.loras,
        Some(&strategy_spec),
    );
    let nag_workspace_bytes =
        crate::execution_planner::request_nag_workspace_bytes(request, width, height, 1);
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        "candle",
        tier,
        width,
        height,
        1,
        1,
        overlay_bytes.saturating_add(nag_workspace_bytes),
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
    let memory_evaluation =
        crate::candle_memory_strategy::evaluate_shared_bespoke_image_with_pag_and_minimum(
            KOLORS_IPADAPTER_ENGINE,
            "kolors",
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
            0,
            gen_core::MemoryCacheState::Cold,
            contract,
            crate::candle_memory_strategy::KOLORS_REQUEST_EVIDENCE_REVISION,
            nag_workspace_bytes,
            cell_minimum.as_ref(),
        )?
        .ok_or_else(|| {
            crate::admission::refusal_to_worker_error(
                sceneworks_core::admission::AdmissionRefusal::unpriced_recipe(
                    sceneworks_core::admission::AdmissionPhase::Plan,
                    "kolors_ipadapter",
                    sceneworks_core::admission::BudgetDomain::DeviceVram,
                    vec![tier.to_owned()],
                    Vec::new(),
                    "Kolors IP request has no exact authoritative memory candidate; refusing before load",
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
        route = KOLORS_IPADAPTER_ENGINE,
        actual_tier = tier,
        mode = "character_image",
        reference_count = 1,
        overlay = memory_evaluation.context.overlay.as_deref().unwrap_or("none"),
        strategy = ?memory_evaluation.context.selection.strategy,
        predicted_peak_bytes = memory_evaluation.context.predicted_peak_bytes,
        evidence_revision = %memory_evaluation.context.evidence_revision,
        "Kolors IP exact receipt-backed memory strategy selected"
    );
    crate::emit_event(
        "image_memory_strategy_selected",
        json!({
            "backend": "candle",
            "route": KOLORS_IPADAPTER_ENGINE,
            "actualTier": tier,
            "mode": "character_image",
            "referenceCount": 1,
            "geometry": { "width": width, "height": height, "batch": 1, "frames": 1 },
            "overlay": memory_evaluation.context.overlay.clone(),
            "strategy": format!("{:?}", memory_evaluation.context.selection.strategy),
            "predictedPeakBytes": memory_evaluation.context.predicted_peak_bytes,
            "evidenceRevision": memory_evaluation.context.evidence_revision.clone(),
        }),
    );
    let memory_context = memory_evaluation.context;
    let load_memory_context = memory_context.clone();

    // Conditioning-overlay VRAM admission (sc-16069, epic 15448) — the Kolors base held co-resident with
    // the IP-Adapter overlay. This lane loads through the UNcached `start_gen_stream` with a bespoke
    // `IpAdapterKolorsPaths`, so it reaches neither the `generate_candle_stream` `vram_gate` nor the
    // `generator_cache` `apply_residency_policy`; before this it allocated unchecked.
    let mut admission_overlays = vec![ip_adapter.as_path()];
    admission_overlays.extend(adapters.iter().map(|adapter| adapter.path.as_path()));
    if let Some(warning) = admit_conditioning_paths(
        settings,
        "Kolors",
        "IP-Adapter",
        &kolors_base,
        &admission_overlays,
        cell_minimum.as_ref(),
        exact_replay_pin.as_ref(),
    )
    .await?
    {
        crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
    }

    // Admitted `LaneHooks` compatibility bridge (`SW-7058`): pending `inference` adding
    // `memory_strategy_contract()` / admitted `load_with_memory_context` to
    // `KolorsIpAdapterGenerator`, execute through `IpAdapterKolors::load_with_memory_context` +
    // `generate_with_memory_context_with_execution_report`.
    let (cancel, rx, blocking) = start_gen_stream(
        job.id.clone(),
        "kolors_ipadapter",
        0,
        move || {
            let paths = IpAdapterKolorsPaths {
                kolors_base,
                ip_adapter,
                adapters,
            };
            let model = IpAdapterKolors::load_with_memory_context(&paths, load_memory_context)
                .map_err(|error| crate::generation_error("Kolors IP-Adapter load failed", error))?;
            // Guard the loaded model BEFORE anything below can exit with `?` (a poisoned scorer build
            // included): a classified fault then forgets it instead of running its destructor.
            let model = crate::DeviceOwned::new(model);
            // Per-job identity-likeness scorer built ONCE here (`!Send` face stack on the blocking
            // thread); source embedded once, reused across every output (sc-4411). `None` ⇒ non-fatal
            // staging / construction failure ⇒ scores omitted.
            let scorer = match (&face_stack_dir, &likeness_source) {
                (Some(dir), Some(source)) => {
                    crate::face_likeness::build_face_likeness_scorer(dir, source)?
                }
                _ => None,
            };
            Ok((model, reference, scorer))
        },
        move |(model, reference, scorer), tx, cancel| {
            // `IpAdapterKolors::generate` takes `&mut self` (it sets the IP image tokens on the UNet
            // before the denoise), so the per-item closure mutates `model`.
            let mut model = model;
            drive_gen_items_scored(
                tx.clone(),
                work,
                move |index, (seed, prompt), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    let req = IpAdapterKolorsRequest {
                        nag: nag.clone(),
                        prompt,
                        negative: negative_prompt.clone(),
                        width,
                        height,
                        steps: steps as usize,
                        guidance,
                        ip_adapter_scale: ip_scale,
                        seed: seed as u64,
                        sampler: sampler.clone(),
                        scheduler: scheduler.clone(),
                        preview,
                        cancel: cancel.clone(),
                    };
                    let completed = match model.generate_with_memory_context_with_execution_report(
                        &memory_context,
                        &req,
                        &reference,
                        &mut *on_progress,
                    ) {
                        Ok(completed) => completed,
                        // A poisoned process keeps its fatal class even when cancellation raced it.
                        Err(error @ gen_core::Error::ProcessPoisoned(_)) => {
                            return Err(super::render::generation_error(
                                "Kolors IP-Adapter generation failed",
                                error,
                            ));
                        }
                        Err(_) if cancel.is_cancelled() => return Ok(None),
                        Err(error) => {
                            return Err(crate::generation_error(
                                "Kolors IP-Adapter generation failed",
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
                                "Kolors IP-Adapter returned an incomplete image".into(),
                            ))
                        }
                    };
                    let mut facts = crate::JsonObject::new();
                    facts.insert(
                        "workerExecutionReport".into(),
                        serde_json::to_value(completed.execution).map_err(WorkerError::Json)?,
                    );
                    super::lane_controls::record_nag_execution_report(
                        &mut facts,
                        completed.generation.nag.as_ref(),
                    );
                    let _ = tx.blocking_send(super::stream::GenEvent::ImageFacts { index, facts });
                    // Score this finished image against the cached source embedding (sc-4411). Clone paid
                    // ONLY when a scorer exists; non-frontal → honest detected:false N/A; `None` ⇒ omitted.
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
        KOLORS_IPADAPTER_ENGINE,
        &raw_settings,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}
