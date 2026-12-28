use super::adapters::resolve_prepared_adapters;
use super::events::consume_gen_events;
use super::lane_controls;
use super::load_spec::attach_required_components;
use super::moss_input_parents;
use super::resolve_seed;
#[cfg(test)]
use super::run_image_generate_job;
#[cfg(test)]
use super::run_image_generate_job_unexplained;
use super::sampling::mlx_raw_settings;
use super::stream::preview_sink_for;
use super::stream::send_gen_progress;
use super::stream::send_generated_image;
use super::stream::start_cached_gen_stream_with_request_state_using_owned;
use super::stream::CachedGeneratorFactory;
use super::stream::GenEvent;
#[cfg(test)]
use super::streaming_result;
#[cfg(test)]
use super::write_image_asset;
use super::Arc;
use super::GenerationOutput;
use super::GenerationRequest;
use super::Generator;
use super::Image;
use super::ImagePlan;
use super::ImageRequest;
use super::LoadSpec;
use super::Progress;
use super::WeightsSource;
use super::WorkflowAssetFacts;
use crate::huggingface_pinned_snapshot_dir;
use crate::safe_join;
use crate::safe_project_path;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
#[cfg(test)]
use crate::PathBuf;
use crate::ProjectStore;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use crate::{fresh_asset_id, now_rfc3339};
use serde_json::json;
// MOSS uses the generic image stream/cache transaction, with its own exact author admission.
// The same function is reached from the MLX and Candle `_using` loader-injection seams.
#[cfg(native_lane)]
use crate::inference_runtime::memory_helpers::moss_image::memory_strategy as moss_memory;

fn moss_live_budget(settings: &Settings) -> WorkerResult<gen_core::MemoryBudget> {
    crate::admission::budget::probe_moss_live_budget(&settings.gpu_id)
}
#[cfg_attr(not(test), allow(dead_code))]
fn moss_admit(peak: u64, owned: u64, budget: gen_core::MemoryBudget) -> WorkerResult<()> {
    moss_admit_with_minimum(peak, owned, budget, None, None).map(|_| ())
}

fn moss_admit_with_minimum(
    peak: u64,
    owned: u64,
    budget: gen_core::MemoryBudget,
    minimum: Option<&crate::admission::ComputedMinimum>,
    exact_replay: Option<&sceneworks_core::admission::ExactReplayPin>,
) -> WorkerResult<Option<sceneworks_core::admission::MemoryWarning>> {
    let backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    let resolved = crate::admission::image::admit_moss_image_with_minimum(
        backend,
        peak,
        owned,
        budget,
        minimum,
        exact_replay,
    );
    match resolved.decision {
        crate::admission::AdmissionDecision::Refuse(refusal) => {
            Err(crate::admission::refusal_to_worker_error(refusal))
        }
        _ => Ok(resolved.warning),
    }
}

/// Slice the prompt-major output sequence, including chunks that cut across images per prompt.
/// Flattening to count=1 keeps the native output order and seed+index contract intact.
/// Preserve the native choice of scalar prompt or prompt batch; they are mutually exclusive.
/// A replay carries one recorded caption per prompt. Checked before the batch is split, because a
/// chunk could otherwise satisfy the engine's own per-call check with the wrong captions.
fn check_moss_recorded_captions(native: &GenerationRequest) -> WorkerResult<()> {
    let captions = native
        .extensions
        .moss_image
        .as_ref()
        .and_then(|moss| moss.options.as_ref()?.prompt_enhancer.as_ref())
        .map_or(0, |enhancer| enhancer.captions.len());
    let prompts = native.prompt_batch.len().max(1);
    if captions != 0 && captions != prompts {
        return Err(WorkerError::InvalidPayload(format!(
            "advanced.mossImage.prompt_enhancer.captions has {captions} captions for {prompts} prompts"
        )));
    }
    Ok(())
}

fn moss_text_chunk(native: &GenerationRequest, start: usize, len: usize) -> GenerationRequest {
    let mut chunk = native.clone();
    chunk.count = 1;
    // Which of the request's prompts each of the chunk's prompts is.
    let mut prompts: Vec<usize> = Vec::new();
    if !native.prompt_batch.is_empty()
        && start.is_multiple_of(native.count as usize)
        && len.is_multiple_of(native.count as usize)
    {
        // Keep images-per-prompt when the chunk lands on prompt boundaries, avoiding duplicate
        // text encoding and preserving the original native request when the entire batch fits.
        let per_prompt = native.count as usize;
        prompts = (start / per_prompt..(start + len) / per_prompt).collect();
        chunk.count = native.count;
    } else if !native.prompt_batch.is_empty() {
        prompts = (start..start + len)
            .map(|index| index / native.count as usize)
            .collect();
    }
    if !native.prompt_batch.is_empty() {
        let pick = |rows: &[String]| -> Vec<String> {
            prompts.iter().map(|&prompt| rows[prompt].clone()).collect()
        };
        chunk.prompt_batch = pick(&native.prompt_batch);
        // Recorded captions are one per prompt, so they follow the prompts into the chunk.
        if let Some(enhancer) = chunk
            .extensions
            .moss_image
            .as_mut()
            .and_then(|moss| moss.options.as_mut()?.prompt_enhancer.as_mut())
            .filter(|enhancer| enhancer.captions.len() == native.prompt_batch.len())
        {
            enhancer.captions = pick(&enhancer.captions);
        }
    }
    chunk.seed = native.seed.map(|seed| seed.wrapping_add(start as u64));
    chunk
}

#[cfg_attr(not(test), allow(dead_code))]
fn moss_fitting_batch(
    peaks: &[u64],
    remaining: usize,
    owned: u64,
    budget: gen_core::MemoryBudget,
) -> WorkerResult<usize> {
    moss_fitting_batch_with_minimum(peaks, remaining, owned, budget, None, None).map(|(n, _)| n)
}

fn moss_fitting_batch_with_minimum(
    peaks: &[u64],
    remaining: usize,
    owned: u64,
    budget: gen_core::MemoryBudget,
    minimum: Option<&crate::admission::ComputedMinimum>,
    exact_replay: Option<&sceneworks_core::admission::ExactReplayPin>,
) -> WorkerResult<(usize, Option<sceneworks_core::admission::MemoryWarning>)> {
    let backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    crate::admission::image::select_moss_fitting_batch_with_minimum(
        backend,
        peaks,
        remaining,
        owned,
        budget,
        minimum,
        exact_replay,
    )
    .map_err(|refusal| crate::admission::refusal_to_worker_error(*refusal))
}
/// The actual worker factory boundary: a cold estimate receives no residency credit and must
/// pass before the provider is allowed to construct or materialize any weights.
#[cfg_attr(not(test), allow(dead_code))]
fn moss_load_admitted<T>(
    peak: u64,
    budget: gen_core::MemoryBudget,
    load: impl FnOnce() -> gen_core::Result<T>,
) -> gen_core::Result<T> {
    moss_admit(peak, 0, budget).map_err(crate::loader_error)?;
    load()
}

fn moss_load_admitted_with_minimum<T>(
    peak: u64,
    budget: gen_core::MemoryBudget,
    minimum: Option<&crate::admission::ComputedMinimum>,
    exact_replay: Option<&sceneworks_core::admission::ExactReplayPin>,
    on_warning: impl FnOnce(sceneworks_core::admission::MemoryWarning),
    load: impl FnOnce() -> gen_core::Result<T>,
) -> gen_core::Result<T> {
    if let Some(warning) = moss_admit_with_minimum(peak, 0, budget, minimum, exact_replay)
        .map_err(|e| gen_core::Error::Unsupported(e.to_string()))?
    {
        on_warning(warning);
    }
    load()
}
fn moss_execution_asset_selected(
    mode: gen_core::moss_image::MossImageAcceleration,
    repo: &str,
    path: &str,
) -> bool {
    !(mode.uses_replacement_transformer()
        && [
            gen_core::moss_image::BASE_REPO,
            gen_core::moss_image::SFT_REPO,
        ]
        .contains(&repo)
        && path.starts_with("transformer/"))
}
fn moss_owned_weight_bytes(generator: &dyn Generator, measured_load_delta: u64) -> u64 {
    // A lazy renderer can materialize after the loader delta was measured. The current provider
    // census describes only this serialized cache entry's actually retained weights.
    measured_load_delta.max(generator.retained_weight_bytes().unwrap_or(0))
}
/// Pins every selected MOSS weight file. `on_file(done, total)` fires before each pin so a cold
/// seal (a full SHA-256 of a multi-GB file, sc-26610) is visible as progress, not a static stage.
/// `adapter_pins` (sc-26587) chains the LoRA/LoKR adapter files the training lane resolved into the
/// same load spec, so a resumed or freshly-trained adapter is identity-checked exactly like a model
/// component instead of loading unverified.
fn moss_pin_spec_with_adapters(
    spec: &mut LoadSpec,
    entry: &JsonObject,
    settings: &Settings,
    mode: gen_core::moss_image::MossImageAcceleration,
    adapter_pins: impl IntoIterator<Item = gen_core::PinnedWeightsFile>,
    on_file: &mut dyn FnMut(usize, usize),
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> WorkerResult<()> {
    let mut targets = Vec::new();
    for download in entry
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let repo = download
            .get("repo")
            .and_then(Value::as_str)
            .ok_or_else(|| WorkerError::InvalidPayload("MOSS component repo missing".into()))?;
        let revision = download
            .get("revision")
            .and_then(Value::as_str)
            .ok_or_else(|| WorkerError::InvalidPayload("MOSS component revision missing".into()))?;
        let root = huggingface_pinned_snapshot_dir(&settings.data_dir, repo, revision).ok_or_else(|| WorkerError::InvalidPayload(format!("MOSS component snapshot {repo}@{revision} missing; install or repair the selected package in Models")))?;
        for relative in download
            .get("files")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            let edit_asset = repo == gen_core::moss_image_edit::EDIT_REPOSITORY
                && revision == gen_core::moss_image_edit::EDIT_REVISION
                && ["adapter_config.json", "adapter_model.safetensors"].contains(&relative);
            if !edit_asset
                && gen_core::moss_image::moss_image_asset(repo, revision, relative).is_none()
            {
                return Err(WorkerError::InvalidPayload(format!(
                    "MOSS component file is not in the frozen asset contract: {repo}/{relative}"
                )));
            }
            if !moss_execution_asset_selected(mode, repo, relative) {
                continue;
            }
            targets.push((repo, revision, relative, safe_join(&root, relative)?));
        }
    }
    let total = targets.len();
    let mut pins = Vec::with_capacity(total);
    for (done, (repo, revision, relative, path)) in targets.into_iter().enumerate() {
        on_file(done, total);
        let pin = gen_core::PinnedWeightsFile::pin_with_check(&path, &mut *check).map_err(|error| crate::classify_engine_error(&format!("MOSS component {relative} missing/incomplete; install or repair the selected package"), error))?;
        if repo == gen_core::moss_image_edit::EDIT_REPOSITORY {
            let expected = if relative == "adapter_config.json" {
                gen_core::moss_image_edit::EDIT_CONFIG_SHA256
            } else {
                gen_core::moss_image_edit::EDIT_WEIGHTS_SHA256
            };
            let actual = pin.require_content_sha256_hex().map_err(|error| {
                crate::classify_engine_error("MOSS edit frozen component identity", error)
            })?;
            if actual != expected {
                return Err(WorkerError::InvalidPayload(format!(
                    "MOSS edit frozen component identity mismatch: {relative}"
                )));
            }
        } else {
            gen_core::moss_image::verify_moss_image_asset(&pin, repo, revision, relative).map_err(
                |error| crate::classify_engine_error("MOSS frozen component identity", error),
            )?;
        }
        pins.push(pin);
    }
    crate::paths::prepare_load_spec_with_file_pins(
        spec,
        pins.into_iter().chain(adapter_pins),
        "MOSS component preparation",
    )
}
#[cfg(test)]
fn moss_pin_spec(
    spec: &mut LoadSpec,
    entry: &JsonObject,
    settings: &Settings,
    mode: gen_core::moss_image::MossImageAcceleration,
    on_file: &mut dyn FnMut(usize, usize),
) -> WorkerResult<()> {
    moss_pin_spec_with_adapters(
        spec,
        entry,
        settings,
        mode,
        Vec::new(),
        on_file,
        &mut || Ok(()),
    )
}
/// Generation and the actual provider receipt are read while the serialized cache transaction
/// still owns the generator. Failures/cancellation cannot publish a prior successful receipt.
fn moss_render(
    generator: &dyn Generator,
    request: &GenerationRequest,
    adapter_identities: &[lane_controls::AdapterIdentity],
    on_progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(Vec<(i64, Image)>, JsonObject)> {
    let completed = generator
        .generate_with_execution_report(request, on_progress)
        .map_err(|error| crate::classify_engine_error("MOSS generation", error))?;
    if request.cancel.is_cancelled() {
        return Err(WorkerError::Canceled("MOSS generation canceled".into()));
    }
    let receipt = completed
        .generation
        .moss_image_report()
        .cloned()
        .ok_or_else(|| {
            WorkerError::Engine(
                "MOSS provider completed without its actual execution receipt".into(),
            )
        })?;
    let Some(GenerationOutput::Images(images)) = completed.generation.output else {
        return Err(WorkerError::Engine(
            "MOSS provider returned non-image output".into(),
        ));
    };
    if receipt.data().samples.len() != images.len() {
        return Err(WorkerError::Engine(
            "MOSS provider receipt/output count mismatch".into(),
        ));
    }
    let images = images
        .into_iter()
        .zip(&receipt.data().samples)
        .map(|(image, sample)| {
            sample.seed.map(|seed| (seed as i64, image)).ok_or_else(|| {
                WorkerError::Engine(
                    "MOSS text request produced a caller-noise receipt without an effective seed"
                        .into(),
                )
            })
        })
        .collect::<WorkerResult<Vec<_>>>()?;
    // The sealed MOSS receipt records the published DMD stack. Custom adapters
    // use the same provider-report/selected-identity join as the generic image lane.
    let mut facts = lane_controls::image_facts(
        &[],
        adapter_identities,
        &completed.generation.adapter_apply_reports,
        None,
    )
    .unwrap_or_default();
    facts.insert(
        sceneworks_core::moss_image::REPORT_KEY.into(),
        serde_json::to_value(&receipt).map_err(|e| WorkerError::Engine(e.to_string()))?,
    );
    lane_controls::record_pag_execution_report(
        &mut facts,
        receipt
            .data()
            .pag
            .as_ref()
            .or(completed.generation.pag.as_ref()),
    );
    lane_controls::record_nag_execution_report(&mut facts, completed.generation.nag.as_ref());
    facts.insert(
        "workerExecutionReport".into(),
        serde_json::to_value(completed.execution).map_err(WorkerError::Json)?,
    );
    Ok((images, facts))
}
/// Collects the engine's per-prompt caption reports for one MOSS render, in prompt order.
#[derive(Clone, Default)]
struct MossEnhancementReports(Arc<std::sync::Mutex<Vec<gen_core::PromptEnhancementReport>>>);
impl MossEnhancementReports {
    fn sink(&self) -> gen_core::PromptEnhancementSink {
        let reports = self.0.clone();
        gen_core::PromptEnhancementSink::new(move |report| {
            reports
                .lock()
                .expect("MOSS enhancement reports")
                .push(report)
        })
    }
    /// Forward one render's reports as its images' enhancement events, before the images: each
    /// prompt's caption conditions its `per_prompt` consecutive images from `start`. The engine
    /// must report exactly the prompts it was given.
    fn forward(
        &self,
        tx: &tokio::sync::mpsc::Sender<GenEvent>,
        start: usize,
        prompts: &[String],
        per_prompt: usize,
    ) -> WorkerResult<()> {
        let reports = std::mem::take(&mut *self.0.lock().expect("MOSS enhancement reports"));
        if reports.len() != prompts.len() {
            return Err(WorkerError::Engine(format!(
                "MOSS reported {} prompt enhancements for {} prompts",
                reports.len(),
                prompts.len()
            )));
        }
        for (k, (report, prompt)) in reports.into_iter().zip(prompts).enumerate() {
            for image in 0..per_prompt.max(1) {
                let _ = tx.blocking_send(GenEvent::PromptEnhancement {
                    index: start + k * per_prompt.max(1) + image,
                    expected_prompt: prompt.clone(),
                    report: report.clone(),
                });
            }
        }
        Ok(())
    }
}
fn moss_load_reference(
    data_dir: &Path,
    project_id: &str,
    id: &str,
    project_path: &Path,
) -> WorkerResult<Image> {
    use image::ImageDecoder;
    let asset = ProjectStore::new(data_dir.to_path_buf(), "worker")
        .get_asset(project_id, id)
        .map_err(|e| WorkerError::InvalidPayload(format!("MOSS reference {id}: {e}")))?;
    let mime = asset
        .pointer("/file/mimeType")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if asset.get("type").and_then(Value::as_str) != Some("image")
        || !mime.starts_with("image/")
        || mime == "image/svg+xml"
    {
        return Err(WorkerError::InvalidPayload(format!(
            "MOSS reference {id} must be a project-owned raster image"
        )));
    }
    let rel = asset
        .pointer("/file/path")
        .and_then(Value::as_str)
        .ok_or_else(|| WorkerError::InvalidPayload(format!("MOSS reference {id} media missing")))?;
    let path = crate::safe_project_path(project_path, rel)?;
    let decoded = (|| -> image::ImageResult<image::DynamicImage> {
        let mut decoder = image::ImageReader::open(&path)?
            .with_guessed_format()?
            .into_decoder()?;
        let orientation = decoder.orientation()?;
        let mut image = image::DynamicImage::from_decoder(decoder)?;
        image.apply_orientation(orientation);
        Ok(image)
    })()
    .or_else(|_| crate::image_decode::decode_image_any(&path))
    .map_err(|e| WorkerError::InvalidPayload(format!("MOSS reference {id}: {e}")))?;
    let rgb = decoded.to_rgb8();
    Ok(Image {
        width: rgb.width(),
        height: rgb.height(),
        pixels: rgb.into_raw(),
    })
}
fn moss_edit_cold_peak(
    variant: gen_core::moss_image::MossImageVariant,
    spec: &LoadSpec,
    request: &GenerationRequest,
    references: &[Image],
    options: sceneworks_core::moss_image::EditOptions,
    advanced: gen_core::moss_image::MossImageAdvancedInputs<'_>,
) -> WorkerResult<u64> {
    moss_memory::edit_request_peak(
        variant,
        spec,
        request,
        gen_core::moss_image_edit::MossImageEditInputs {
            references,
            reference_max_edge: options.reference_max_edge,
            use_kv_cache: options.use_kv_cache,
            advanced,
        },
    )
    .map_err(|e| crate::classify_engine_error("MOSS edit cold admission", e))
}
fn moss_edit_peak(
    generator: &dyn Generator,
    request: &GenerationRequest,
    references: &[Image],
    options: sceneworks_core::moss_image::EditOptions,
    advanced: gen_core::moss_image::MossImageAdvancedInputs<'_>,
) -> WorkerResult<u64> {
    let mut edit_request = request.clone();
    edit_request.extensions.moss_image_mut().edit = Some(
        gen_core::moss_image_edit::MossImageEditRequest::from_inputs(
            gen_core::moss_image_edit::MossImageEditInputs {
                references,
                reference_max_edge: options.reference_max_edge,
                use_kv_cache: options.use_kv_cache,
                advanced,
            },
        ),
    );
    generator
        .request_memory_peak(&edit_request)
        .map_err(|e| crate::classify_engine_error("MOSS edit admission", e))?
        .ok_or_else(|| {
            WorkerError::Engine("MOSS edit provider does not support request memory peak".into())
        })
}
/// The NAG capability every MOSS route declares, on both backends (SW-7523): the provider's own
/// declaration, which the registry entry's `nag` is projected from.
fn moss_nag_capability() -> gen_core::NagCapability {
    gen_core_moss_image::moss_image::moss_image_nag_capability()
}

/// Resolve `advanced.nag` for the MOSS stream against the provider's DECLARED capability at the
/// guidance the stream actually runs (SW-7523). Refuses the combinations the provider refuses
/// (skip-layer guidance, supplied negative embeddings or prompts) before any load, so an admitted
/// NAG job is never failed by the provider after its weights are resident.
fn moss_resolved_nag(
    request: &ImageRequest,
    resolved: &gen_core::moss_image::MossImageResolved,
    advanced: gen_core::moss_image::MossImageAdvancedInputs<'_>,
) -> WorkerResult<Option<gen_core::NagConfig>> {
    let nag = request
        .resolved_nag_with_capability(Some(&moss_nag_capability()), Some(resolved.guidance))
        .map_err(WorkerError::InvalidPayload)?;
    if nag.is_some()
        && (resolved.slg.is_some()
            || advanced.negative.is_some()
            || advanced.negative_prompts.is_some())
    {
        return Err(WorkerError::InvalidPayload(format!(
            "{}: MOSS NAG runs without skip-layer guidance and takes its negative caption from \
             the NAG settings, not supplied negative embeddings or prompts",
            request.model
        )));
    }
    Ok(nag)
}

/// The NAG bytes a MOSS render of `images` outputs adds above its NAG-off peak (SW-7523), priced by
/// the MOSS provider's own pricing (`moss_image_edit::request_nag_workspace_bytes`, the function
/// the loaded generator's `Generator::request_nag_workspace_bytes` forwards to). An edit carries
/// its references in `extensions.moss_image.edit`, so they are attached before pricing. `0`
/// without active NAG; the caller adds it exactly once to the NAG-off peak it admits.
fn moss_nag_workspace_bytes(
    variant: gen_core::moss_image::MossImageVariant,
    native: &GenerationRequest,
    images: u32,
    edit: Option<gen_core::moss_image_edit::MossImageEditInputs<'_>>,
) -> WorkerResult<u64> {
    if native.active_nag().is_none() {
        return Ok(0);
    }
    let mut priced = native.clone();
    priced.count = images.max(1);
    priced.prompt_batch.clear();
    if let Some(edit) = edit {
        priced.extensions.moss_image_mut().edit =
            Some(gen_core::moss_image_edit::MossImageEditRequest::from_inputs(edit));
    }
    // The guidance was validated by `moss_resolved_nag`; price at CFG off so an omitted guidance is
    // read as the CFG-off default the provider's selected-default resolution gives it.
    let mut capability = moss_nag_capability();
    capability.default_guidance = capability.cfg_off_guidance;
    let capabilities = gen_core::Capabilities {
        nag: Some(capability),
        ..Default::default()
    };
    gen_core_moss_image::moss_image_edit::request_nag_workspace_bytes(
        variant,
        &capabilities,
        &priced,
    )
    .map(|bytes| bytes.unwrap_or(0))
    .map_err(|e| crate::classify_engine_error("MOSS NAG admission", e))
}

fn moss_edit_render(
    generator: &dyn Generator,
    request: &GenerationRequest,
    references: &[Image],
    options: sceneworks_core::moss_image::EditOptions,
    advanced: gen_core::moss_image::MossImageAdvancedInputs<'_>,
    adapter_identities: &[lane_controls::AdapterIdentity],
    progress: &mut dyn FnMut(Progress),
) -> WorkerResult<(gen_core::moss_image::MossImageAdvancedOutput, JsonObject)> {
    let mut edit_request = request.clone();
    edit_request.extensions.moss_image_mut().edit = Some(
        gen_core::moss_image_edit::MossImageEditRequest::from_inputs(
            gen_core::moss_image_edit::MossImageEditInputs {
                references,
                reference_max_edge: options.reference_max_edge,
                use_kv_cache: options.use_kv_cache,
                advanced,
            },
        ),
    );
    let completed = generator
        .generate_with_execution_report(&edit_request, progress)
        .map_err(|e| crate::classify_engine_error("MOSS edit", e))?;
    if request.cancel.is_cancelled() {
        return Err(WorkerError::Canceled("MOSS edit canceled".into()));
    }
    let report = completed
        .generation
        .moss_image_edit_report()
        .cloned()
        .ok_or_else(|| {
            WorkerError::Engine("MOSS edit completed without its actual execution receipt".into())
        })?;
    // The provider returns the validated native receipt. Retain the worker boundary's
    // output type/count/shape checks and carry that receipt as provenance.
    if report.base.data().output_kind != advanced.output
        || report.base.data().images_per_prompt != request.count
        || report.reference_max_edge != options.reference_max_edge
        || report.use_kv_cache != options.use_kv_cache
        || report.references.len() != references.len()
        || report
            .references
            .iter()
            .zip(references)
            .any(|(receipt, image)| receipt.original_dimensions != [image.width, image.height])
    {
        return Err(WorkerError::Engine(
            "MOSS edit receipt differs from actual output/reference provenance".into(),
        ));
    }
    let output = match completed.generation.output {
        Some(GenerationOutput::Images(images))
            if advanced.output == gen_core::moss_image::MossImageOutputKind::Images =>
        {
            gen_core::moss_image::MossImageAdvancedOutput::Images(images)
        }
        Some(GenerationOutput::Latents { values, shape })
            if advanced.output == gen_core::moss_image::MossImageOutputKind::Latents =>
        {
            gen_core::moss_image::MossImageAdvancedOutput::Latents { values, shape }
        }
        _ => {
            return Err(WorkerError::Engine(
                "MOSS native output kind differs from authored output".into(),
            ))
        }
    };
    let output_count = match &output {
        gen_core::moss_image::MossImageAdvancedOutput::Images(images) => images.len(),
        gen_core::moss_image::MossImageAdvancedOutput::Latents { shape, .. } => shape[0],
    };
    if report.base.data().latent_shape
        != [
            output_count,
            128,
            request.height as usize / 16,
            request.width as usize / 16,
        ]
        || report.base.data().samples.len() != output_count
        || report
            .base
            .data()
            .samples
            .iter()
            .any(|sample| sample.seed.is_none() != advanced.noise.is_some())
    {
        return Err(WorkerError::Engine(
            "MOSS edit receipt/output count or explicit-noise seed mismatch".into(),
        ));
    }
    let mut facts = lane_controls::image_facts(
        &[],
        adapter_identities,
        &completed.generation.adapter_apply_reports,
        None,
    )
    .unwrap_or_default();
    facts.insert(
        sceneworks_core::moss_image::EDIT_REPORT_KEY.into(),
        serde_json::to_value(&report).map_err(|e| WorkerError::Engine(e.to_string()))?,
    );
    lane_controls::record_pag_execution_report(
        &mut facts,
        report.pag.as_ref().or(report.base.data().pag.as_ref()),
    );
    lane_controls::record_nag_execution_report(&mut facts, completed.generation.nag.as_ref());
    facts.insert(
        "workerExecutionReport".into(),
        serde_json::to_value(completed.execution).map_err(WorkerError::Json)?,
    );
    Ok((output, facts))
}

fn write_moss_tensor_companion(
    plan: &ImagePlan,
    project: &Path,
    index: usize,
    raw: &JsonObject,
    seed: Option<u64>,
    stager: Option<&crate::generation_lane::staging::SharedAttemptStager>,
) -> WorkerResult<(
    Value,
    Option<sceneworks_core::attempt_staging::StagedCompanionFile>,
)> {
    use sha2::{Digest, Sha256};
    let mut payload = plan.workflow_source.as_deref().cloned().unwrap_or_else(|| {
        JsonObject::from_iter([
            ("model".into(), json!(plan.request.model)),
            ("mode".into(), json!("edit_image")),
            ("prompt".into(), json!(plan.request.prompt)),
            ("count".into(), json!(plan.request.count)),
            ("width".into(), json!(plan.request.width)),
            ("height".into(), json!(plan.request.height)),
        ])
    });
    payload.insert("advanced".into(), Value::Object(raw.clone()));
    payload.insert(
        "referenceAssetIds".into(),
        raw.get("referenceAssetIds")
            .cloned()
            .unwrap_or_else(|| json!([])),
    );
    let share = sceneworks_core::workflow_share::embeddable_workflow_share(
        &WorkflowAssetFacts {
            mode: "edit_image".into(),
            model: plan.request.model.clone(),
            prompt: plan.request.prompt.clone(),
            negative_prompt: plan.request.negative_prompt.clone(),
            seed: seed.unwrap_or_default() as i64,
            width: Some(plan.request.width),
            height: Some(plan.request.height),
        },
        &payload,
    )
    .ok_or_else(|| {
        WorkerError::Engine("MOSS workflow companion exceeds bounded envelope size".into())
    })?;
    let bytes = serde_json::to_vec(&share).map_err(|e| WorkerError::Engine(e.to_string()))?;
    let relative = format!(
        "assets/tensors/{}/{index:04}.sceneworks-workflow.json",
        plan.genset_id
    );
    let (write_path, staged_companion) = if let Some(stager) = stager {
        let mut guard = stager
            .lock()
            .map_err(|_| WorkerError::Engine("attempt output stager lock poisoned".into()))?;
        let (staged_rel, staged_abs) = guard.prepare_staged_target(&relative)?;
        (
            staged_abs,
            Some(sceneworks_core::attempt_staging::StagedCompanionFile {
                staged_path: staged_rel,
                target_path: relative.clone(),
            }),
        )
    } else {
        let path = safe_project_path(project, &relative)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        (path, None)
    };
    sceneworks_core::fsutil::write_atomic(&write_path, &bytes)?;
    Ok((
        json!({"path":relative,"mimeType":"application/json","sha256":format!("{:x}",Sha256::digest(&bytes))}),
        staged_companion,
    ))
}
#[cfg(test)]
fn emit_moss_advanced_outputs(
    tx: &tokio::sync::mpsc::Sender<GenEvent>,
    plan: &ImagePlan,
    project: &Path,
    output: gen_core::moss_image::MossImageAdvancedOutput,
    facts: &JsonObject,
    raw: JsonObject,
    request: &GenerationRequest,
) -> WorkerResult<()> {
    let active_stager = crate::progress::current_attempt_stager();
    emit_moss_advanced_outputs_with_stager(
        tx,
        plan,
        project,
        output,
        facts,
        raw,
        request,
        active_stager.as_ref(),
    )
}
#[allow(clippy::too_many_arguments)]
fn emit_moss_advanced_outputs_with_stager(
    tx: &tokio::sync::mpsc::Sender<GenEvent>,
    plan: &ImagePlan,
    project: &Path,
    output: gen_core::moss_image::MossImageAdvancedOutput,
    facts: &JsonObject,
    raw: JsonObject,
    request: &GenerationRequest,
    stager: Option<&crate::generation_lane::staging::SharedAttemptStager>,
) -> WorkerResult<()> {
    let report: gen_core::moss_image_edit::MossImageEditExecutionReport =
        serde_json::from_value(facts[sceneworks_core::moss_image::EDIT_REPORT_KEY].clone())
            .map_err(|e| WorkerError::Engine(e.to_string()))?;
    let samples = &report.base.data().samples;
    let mut raw = raw;
    raw.extend(facts.clone());
    if request.cancel.is_cancelled() {
        return Err(WorkerError::Canceled("MOSS output canceled".into()));
    }
    match output {
        gen_core::moss_image::MossImageAdvancedOutput::Images(images) => {
            if images.len() != plan.image_count as usize {
                return Err(WorkerError::Engine(
                    "MOSS advanced image count differs from planned outputs".into(),
                ));
            }
            for (index, (image, sample)) in images.into_iter().zip(samples).enumerate() {
                let mut settings = raw.clone();
                settings.insert("mossImageSampleIndex".into(), json!(index));
                tx.blocking_send(GenEvent::ImageFacts {
                    index,
                    facts: settings,
                })
                .map_err(|_| WorkerError::Canceled("image output consumer closed".into()))?;
                tx.blocking_send(GenEvent::Image {
                    index,
                    seed: sample.seed.map(|seed| seed as i64),
                    width: image.width,
                    height: image.height,
                    pixels: image.pixels,
                    face_likeness: None,
                })
                .map_err(|_| WorkerError::Canceled("image output consumer closed".into()))?;
            }
        }
        gen_core::moss_image::MossImageAdvancedOutput::Latents { values, shape } => {
            if shape[0] != plan.image_count as usize {
                return Err(WorkerError::Engine(
                    "MOSS latent sample count differs from planned outputs".into(),
                ));
            }
            let stride = shape[1..].iter().product::<usize>();
            for (index, (values, sample)) in values.chunks_exact(stride).zip(samples).enumerate() {
                let bytes = sceneworks_core::tensor_artifact::encode_f32(
                    &[1, shape[1], shape[2], shape[3]],
                    values,
                )
                .map_err(WorkerError::InvalidPayload)?;
                let relative = format!("assets/tensors/{}/{index:04}.npy", plan.genset_id);
                let (write_path, staged_media_rel) = if let Some(stager) = stager {
                    let mut guard = stager.lock().map_err(|_| {
                        WorkerError::Engine("attempt output stager lock poisoned".into())
                    })?;
                    let (staged_rel, staged_abs) = guard.prepare_staged_target(&relative)?;
                    (staged_abs, Some(staged_rel))
                } else {
                    let path = safe_project_path(project, &relative)?;
                    std::fs::create_dir_all(path.parent().expect("tensor directory"))?;
                    (path, None)
                };
                sceneworks_core::fsutil::write_atomic(&write_path, &bytes)?;
                let metadata = sceneworks_core::tensor_artifact::inspect(&write_path)
                    .map_err(WorkerError::InvalidPayload)?;
                let mut settings = raw.clone();
                let reference_ids = sceneworks_core::moss_image::edit_reference_slots(&raw)
                    .map_err(WorkerError::InvalidPayload)?;
                settings.insert("referenceAssetIds".into(), json!(reference_ids));
                settings.insert("mossImageSampleIndex".into(), json!(index));
                let (companion, staged_companion) = write_moss_tensor_companion(
                    plan,
                    project,
                    index,
                    &settings,
                    sample.seed,
                    stager,
                )?;
                let mut fact = json!({"assetId":fresh_asset_id(),"type":"tensor","mediaPath":relative,"mimeType":sceneworks_core::tensor_artifact::MIME,
                    "tensor":metadata,"index":index,"batchIndex":index,"parents":moss_input_parents(&plan.request)?,"displayName":format!("MOSS sampled latents {}",index+1),"createdAt":now_rfc3339(),
                    "mode":"edit_image","model":plan.request.model,"adapter":plan.adapter,"prompt":plan.request.image_prompt(index),"negativePrompt":plan.request.negative_prompt,
                    "seed":sample.seed,"count":plan.request.count,"normalizedWidth":request.width,"normalizedHeight":request.height,
                    "sourceAssetId":reference_ids.first(),
                    "rawAdapterSettings":settings,"workerExecutionReport":facts.get("workerExecutionReport"),
                    "extra":{"workflowCompanion":companion,"mossOutput":{"kind":"sampled_latents","sampleIndex":index,"nativeBatchShape":shape,"artifactSha256":metadata.sha256}}});
                if let Some(object) = fact.as_object_mut() {
                    if let Some(staged_rel) = staged_media_rel {
                        object.insert(
                            sceneworks_core::attempt_staging::STAGED_MEDIA_PATH_KEY.to_owned(),
                            Value::String(staged_rel),
                        );
                    }
                    if let Some(staged_companion) = staged_companion {
                        object.insert(
                            sceneworks_core::attempt_staging::STAGED_COMPANIONS_KEY.to_owned(),
                            serde_json::to_value(vec![staged_companion])
                                .map_err(WorkerError::Json)?,
                        );
                    }
                }
                tx.blocking_send(GenEvent::AssetWritten {
                    index,
                    fact: fact.as_object().expect("fact object").clone(),
                })
                .map_err(|_| WorkerError::Canceled("asset output consumer closed".into()))?;
            }
        }
    }
    if request.cancel.is_cancelled() {
        return Err(WorkerError::Canceled("MOSS output canceled".into()));
    }
    Ok(())
}
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(
    all(test, not(feature = "test-support")),
    expect(
        dead_code,
        reason = "Unit tests inspect pre-load refusals; successful fields are read only by the test-support inspector."
    )
)]
struct MossPreparedPreload {
    native: gen_core::GenerationRequest,
    variant: gen_core::moss_image::MossImageVariant,
    resolved: gen_core::moss_image::MossImageResolved,
    spec: LoadSpec,
    peak: u64,
}

// Metadata-only forecast of the production NativeMossStreamRuntime preparation
// and header demand. No generator/model tensors/device execution is created here.
#[cfg(test)]
fn prepare_moss_preload(
    settings: &Settings,
    payload: &JsonObject,
    request: &ImageRequest,
    on_file: &mut dyn FnMut(usize, usize),
) -> WorkerResult<MossPreparedPreload> {
    prepare_moss_preload_with_check(settings, payload, request, on_file, &mut || Ok(()))
}
#[cfg(any(test, feature = "test-support"))]
fn prepare_moss_preload_with_check(
    settings: &Settings,
    payload: &JsonObject,
    request: &ImageRequest,
    on_file: &mut dyn FnMut(usize, usize),
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> WorkerResult<MossPreparedPreload> {
    check().map_err(|e| crate::classify_engine_error("MOSS preload canceled", e))?;
    use gen_core::moss_image::{MossImageResolved, MossImageVariant};
    let native =
        sceneworks_core::moss_image::native_request(payload, &request.model_manifest_entry)
            .map_err(WorkerError::InvalidPayload)?
            .ok_or_else(|| WorkerError::InvalidPayload("missing MOSS model".into()))?;
    let variant = MossImageVariant::from_provider_id(&request.model).expect("validated MOSS id");
    let resolved = MossImageResolved::resolve(variant, &native)
        .map_err(|e| crate::provider_error(e, |e| WorkerError::InvalidPayload(e.to_string())))?;
    let entry = sceneworks_core::moss_image::selected_components(
        &request.model_manifest_entry,
        native
            .extensions
            .moss_image
            .as_ref()
            .and_then(|ext| ext.options.as_ref())
            .expect("options"),
    )
    .map_err(WorkerError::InvalidPayload)?;
    let runtime = NativeMossStreamRuntime;
    let spec = runtime.prepare(
        MossPreparation {
            variant,
            mode: resolved.acceleration,
            edit: false,
            entry: &entry,
            settings,
            request,
            check: Some(&mut *check),
        },
        on_file,
    )?;
    let peak = runtime.cold_peak(MossColdRequest {
        variant,
        spec: &spec,
        native: &native,
        references: &[],
        edit_options: Default::default(),
        resolved: &resolved,
        total_count: request.image_count(),
        edit: false,
        advanced: Default::default(),
        check: Some(&mut *check),
    })?;
    Ok(MossPreparedPreload {
        native,
        variant,
        resolved,
        spec,
        peak,
    })
}

/// Read-only test-support inspection of the EXACT production-selected source
/// pins, adapter stack and native header-demand routine. Never loads a model.
#[cfg(feature = "test-support")]
pub(crate) fn moss_generation_preload_for_test(
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<Value> {
    moss_generation_preload_for_test_with_check(settings, job, &mut || Ok(()))
}
#[cfg(feature = "test-support")]
pub(crate) fn moss_generation_preload_for_test_with_check(
    settings: &Settings,
    job: &JobSnapshot,
    check: &mut dyn FnMut() -> gen_core::Result<()>,
) -> WorkerResult<Value> {
    let request = ImageRequest::from_payload(&job.payload);
    let prepared =
        prepare_moss_preload_with_check(settings, &job.payload, &request, &mut |_, _| {}, check)?;
    let provenance = if cfg!(target_os = "macos") {
        "production prepare_moss_preload -> mlx moss_memory::selected_asset_facts.base_bytes + overlay_bytes + request_workspace_bytes (exact selected request/adapter pins)"
    } else {
        "production prepare_moss_preload -> candle moss_memory::selected_preload_estimate.peak_bytes (exact selected request/adapter pins, includes owned-shard staging)"
    };
    let adapters = prepared.spec.adapters.iter().map(|adapter| {
        check().map_err(|e| crate::classify_engine_error("MOSS preload canceled", e))?;
        let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(&adapter.path)
            .map_err(|e| crate::provider_error(e, |e| WorkerError::InvalidPayload(e.to_string())))?;
        let tensor_bytes = headers.iter().try_fold(0_u64, |sum, header| sum.checked_add(header.data_bytes)
            .ok_or_else(|| WorkerError::InvalidPayload("MOSS adapter header bytes overflow".into())))?;
        let pin=gen_core::PinnedWeightsFile::pin_with_check(&adapter.path, &mut *check).map_err(|e|crate::classify_engine_error("MOSS adapter preload canceled", e))?;
        let sha256 = pin
            .require_content_sha256_hex()
            .map_err(|e| crate::provider_error(e, |e| WorkerError::InvalidPayload(e.to_string())))?;
        pin.ensure_unchanged().map_err(|e|crate::provider_error(e, |e| WorkerError::InvalidPayload(e.to_string())))?;
        Ok(json!({"path":adapter.path,"scale":adapter.scale,"tensorBytes":tensor_bytes,"sha256":sha256}))
    }).collect::<WorkerResult<Vec<Value>>>()?;
    Ok(json!({
        "kind":"moss-production-generation-preload",
        "requiredBytes":prepared.peak,"provenance":provenance,
        "parent":prepared.variant,"selectedMode":prepared.resolved.acceleration,
        "width":prepared.native.width,"height":prepared.native.height,
        "steps":prepared.resolved.steps,"guidance":prepared.resolved.guidance,
        "adapters":adapters,"weightsLoaded":false,"modelTensorsLoaded":false,
        "deviceExecutionPerformed":false
    }))
}

pub(super) struct MossPreparation<'a> {
    variant: gen_core::moss_image::MossImageVariant,
    mode: gen_core::moss_image::MossImageAcceleration,
    edit: bool,
    entry: &'a JsonObject,
    settings: &'a Settings,
    request: &'a ImageRequest,
    check: Option<&'a mut dyn FnMut() -> gen_core::Result<()>>,
}
pub(super) struct MossColdRequest<'a> {
    variant: gen_core::moss_image::MossImageVariant,
    spec: &'a LoadSpec,
    native: &'a GenerationRequest,
    references: &'a [Image],
    edit_options: sceneworks_core::moss_image::EditOptions,
    resolved: &'a gen_core::moss_image::MossImageResolved,
    total_count: u32,
    edit: bool,
    advanced: gen_core::moss_image::MossImageAdvancedInputs<'a>,
    check: Option<&'a mut dyn FnMut() -> gen_core::Result<()>>,
}
/// Private dependency boundary: production retains exact frozen seals and native admission.
/// Injected CPU providers supply their own explicitly synthetic, pinned source contract.
pub(super) trait MossStreamRuntime: Send + Sync {
    fn prepare(
        &self,
        input: MossPreparation<'_>,
        progress: &mut dyn FnMut(usize, usize),
    ) -> WorkerResult<LoadSpec>;
    fn cold_peak(&self, input: MossColdRequest<'_>) -> WorkerResult<u64>;
    fn text_batch_peaks(
        &self,
        variant: gen_core::moss_image::MossImageVariant,
        spec: &LoadSpec,
        native: &GenerationRequest,
        resolved: &gen_core::moss_image::MossImageResolved,
        total_count: u32,
    ) -> WorkerResult<Vec<u64>> {
        let max_batch = if native.prompt_batch.is_empty() {
            1
        } else {
            total_count
        };
        (1..=max_batch)
            .map(|images| {
                let chunk = moss_text_chunk(native, 0, images as usize);
                self.cold_peak(MossColdRequest {
                    variant,
                    spec,
                    native: &chunk,
                    references: &[],
                    edit_options: Default::default(),
                    resolved,
                    total_count: images,
                    edit: false,
                    advanced: Default::default(),
                    check: None,
                })
            })
            .collect()
    }
    fn budget(&self, settings: &Settings) -> WorkerResult<gen_core::MemoryBudget>;
    fn cache(&self) -> crate::generator_cache::GeneratorCacheHandle {
        crate::generator_cache::GeneratorCacheHandle::global()
    }
}
/// Whether a load on this engine takes the optional component. The API attaches the installed
/// prompt-enhancer head to every job, enhanced or not, but MLX has no enhancer and its loader
/// refuses a component it does not know.
fn moss_load_takes_component(id: &str, mlx: bool) -> bool {
    sceneworks_core::moss_image::is_bound_component_id(id)
        && !(mlx && id == sceneworks_core::moss_image::PROMPT_ENHANCER_COMPONENT)
}
// Component binding is the common preparation stage before frozen-byte sealing.
fn moss_bind_optional_components(
    mut spec: LoadSpec,
    entry: &JsonObject,
    settings: &Settings,
    request: &ImageRequest,
) -> WorkerResult<LoadSpec> {
    for row in entry
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(id) = row
            .get("componentId")
            .and_then(Value::as_str)
            .filter(|id| moss_load_takes_component(id, cfg!(target_os = "macos")))
        {
            let source = if request.portable_aux.has_paths() {
                let path = request
                    .portable_aux
                    .path(id)
                    .map(std::path::Path::to_path_buf)
                    .ok_or_else(|| {
                        WorkerError::InvalidPayload(format!(
                            "portable MOSS component {id} is not bound"
                        ))
                    })?;
                match sceneworks_core::portable_sources::portable_aux_source_shape(
                    id,
                    &Value::Object(entry.clone()),
                ) {
                    Some(sceneworks_core::portable_sources::PortableAuxSourceShape::File) => {
                        WeightsSource::File(path)
                    }
                    Some(sceneworks_core::portable_sources::PortableAuxSourceShape::Directory) => {
                        WeightsSource::Dir(path)
                    }
                    None => {
                        return Err(WorkerError::InvalidPayload(format!(
                            "portable MOSS component {id} has no declared source shape"
                        )))
                    }
                }
            } else {
                crate::model_jobs::resolve_optional_component(
                        &Value::Object(entry.clone()),
                        id,
                        settings,
                    )
                    .ok_or_else(|| WorkerError::InvalidPayload(format!(
                        "MOSS component {id} missing; install the selected optional package in Models"
                    )))?
            };
            spec = spec.with_component(id, source);
        }
    }
    Ok(spec)
}
pub(super) struct NativeMossStreamRuntime;
impl MossStreamRuntime for NativeMossStreamRuntime {
    fn prepare(
        &self,
        input: MossPreparation<'_>,
        progress: &mut dyn FnMut(usize, usize),
    ) -> WorkerResult<LoadSpec> {
        let MossPreparation {
            variant,
            mode,
            edit,
            entry,
            settings,
            request,
            check,
        } = input;
        let mut noop = || Ok(());
        let check = check.unwrap_or(&mut noop);
        check().map_err(|e| crate::classify_engine_error("MOSS preload canceled", e))?;
        let root = huggingface_pinned_snapshot_dir(
            &settings.data_dir,
            variant.repository(),
            variant.revision(),
        )
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "{} frozen snapshot missing; install or repair this model in Models",
                variant.provider_id()
            ))
        })?;
        let mut spec = LoadSpec::new(WeightsSource::Dir(root)).with_resolved_route(format!(
            "{}:{:?}:edit={edit}",
            variant.provider_id(),
            mode
        ));
        spec = attach_required_components(spec, variant.provider_id(), entry, settings)?;
        spec = moss_bind_optional_components(spec, entry, settings, request)?;
        let prepared_adapters = resolve_prepared_adapters(request, settings)?;
        spec = spec.with_adapters(prepared_adapters.specs);
        moss_pin_spec_with_adapters(
            &mut spec,
            entry,
            settings,
            mode,
            prepared_adapters.pins,
            progress,
            check,
        )?;
        Ok(spec)
    }
    fn cold_peak(&self, input: MossColdRequest<'_>) -> WorkerResult<u64> {
        let MossColdRequest {
            variant,
            spec,
            native,
            references,
            edit_options,
            resolved,
            total_count,
            edit,
            advanced,
            mut check,
        } = input;
        let mut checked = || {
            if native.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
            if let Some(check) = check.as_mut() {
                check()?;
            }
            Ok(())
        };
        checked().map_err(|e| crate::classify_engine_error("MOSS preload canceled", e))?;
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        let _ = (resolved, total_count);
        #[cfg(target_os = "macos")]
        let peak = if edit {
            moss_edit_cold_peak(variant, spec, native, references, edit_options, advanced)?
        } else {
            let facts = moss_memory::selected_asset_facts_with_check(
                variant,
                spec,
                resolved.acceleration,
                &mut checked,
            )
            .map_err(|e| crate::classify_engine_error("MOSS preload facts failed", e))?;
            let expanded = if native.prompt_batch.is_empty() {
                1
            } else {
                total_count
            };
            // DMD's fixed step codes run one branch. Every flow mode (the turbo and DMD2 LoRAs
            // too) adds the CFG and SLG branches it is asked for.
            let branches = if !matches!(
                resolved.acceleration,
                gen_core::moss_image::MossImageAcceleration::Dmd(_)
            ) {
                1 + u32::from(resolved.guidance != 1.0)
                    + u32::from(
                        resolved
                            .slg
                            .as_ref()
                            .is_some_and(|s| s.scale > 0.0 && !s.layers.is_empty()),
                    )
            } else {
                1
            };
            let workspace = moss_memory::request_workspace_bytes_for_mode(
                native.width,
                native.height,
                expanded as usize,
                resolved.max_sequence_length,
                branches,
                resolved.acceleration,
            )
            .map_err(|e| {
                crate::provider_error(e, |e| WorkerError::InvalidPayload(e.to_string()))
            })?;
            facts
                .base_bytes
                .checked_add(facts.overlay_bytes)
                .and_then(|v| v.checked_add(workspace))
                .ok_or_else(|| {
                    WorkerError::InvalidPayload("MOSS memory estimate overflow".into())
                })?
        };
        #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
        let peak = if edit {
            moss_edit_cold_peak(variant, spec, native, references, edit_options, advanced)?
        } else {
            moss_memory::selected_preload_estimate_with_check(
                variant,
                spec,
                native,
                gen_core::moss_image::MossImageAdvancedInputs::default(),
                &mut checked,
            )
            .map_err(|e| crate::classify_engine_error("MOSS preload facts failed", e))?
            .peak_bytes
        };
        checked().map_err(|e| crate::classify_engine_error("MOSS preload canceled", e))?;
        Ok(peak)
    }
    fn budget(&self, settings: &Settings) -> WorkerResult<gen_core::MemoryBudget> {
        moss_live_budget(settings)
    }
}
pub(super) fn moss_adapter_label(model: &str, backend: &str) -> &'static str {
    match (model, backend) {
        ("moss_image_base", "candle") => "candle_moss_image_base",
        ("moss_image_sft", "candle") => "candle_moss_image_sft",
        ("moss_image_base", _) => "mlx_moss_image_base",
        ("moss_image_sft", _) => "mlx_moss_image_sft",
        _ => unreachable!("validated MOSS model"),
    }
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_moss_stream_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    asset_writes: &mut Vec<Value>,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
) -> WorkerResult<()> {
    generate_moss_stream_with_runtime(
        api,
        settings,
        job,
        plan,
        project_path,
        asset_writes,
        load_generator,
        Arc::new(NativeMossStreamRuntime),
        "mlx",
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_moss_stream_with_runtime(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    plan: &ImagePlan,
    project_path: &Path,
    asset_writes: &mut Vec<Value>,
    load_generator: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>>
        + Send
        + 'static,
    runtime: Arc<dyn MossStreamRuntime>,
    backend: &'static str,
) -> WorkerResult<()> {
    use gen_core::moss_image::{MossImageResolved, MossImageVariant};
    let request = &plan.request;
    let mut native =
        sceneworks_core::moss_image::native_request(&job.payload, &request.model_manifest_entry)
            .map_err(WorkerError::InvalidPayload)?
            .ok_or_else(|| WorkerError::InvalidPayload("missing MOSS model".into()))?;
    let edit = sceneworks_core::moss_image::is_edit(&job.payload);
    let advanced = if edit {
        sceneworks_core::moss_image_advanced::OwnedInputs::load(
            &ProjectStore::new(settings.data_dir.clone(), "worker"),
            &job.payload,
            &request.model_manifest_entry,
        )
        .map_err(WorkerError::InvalidPayload)?
    } else {
        Default::default()
    };
    let edit_options = request
        .resolved_advanced
        .as_ref()
        .expect("image options must be resolved")
        .moss_image_edit
        .as_ref()
        .map(|bound| bound.value)
        .unwrap_or_default()
        .resolve(native.width, native.height);
    let references = if edit {
        sceneworks_core::moss_image::edit_reference_ids(&job.payload)
            .map_err(WorkerError::InvalidPayload)?
            .iter()
            .map(|id| {
                let image =
                    moss_load_reference(&settings.data_dir, &request.project_id, id, project_path)?;
                super::geometry::fit_reference_image(
                    image,
                    native.width,
                    native.height,
                    &request.fit_mode,
                )
            })
            .collect::<WorkerResult<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let variant = MossImageVariant::from_provider_id(&request.model).expect("validated MOSS id");
    let resolved = MossImageResolved::resolve(variant, &native)
        .map_err(|e| crate::provider_error(e, |e| WorkerError::InvalidPayload(e.to_string())))?;
    if edit {
        advanced
            .validate(&native, &resolved)
            .map_err(WorkerError::InvalidPayload)?;
    }
    // SW-7523: `advanced.nag` resolved against the MOSS provider's declared capability at the
    // guidance this stream runs, forwarded on the native request and priced below on top of the
    // NAG-off peak. Refused here, before any source preparation, when the provider would refuse it.
    native.features.nag = moss_resolved_nag(request, &resolved, advanced.inputs())?;
    // The in-job enhancer runs on the loaded text encoder; the head is bound whenever installed,
    // so the toggle changes only the request, never the load.
    let enhance = super::prompt_upsampling::PromptEnhance::from_resolved(request)?;
    let enhancement = enhance.enabled.then(MossEnhancementReports::default);
    enhance.apply(
        &mut native,
        enhancement
            .as_ref()
            .map(MossEnhancementReports::sink)
            .unwrap_or_default(),
    );
    check_moss_recorded_captions(&native)?;
    let moss_options = native
        .extensions
        .moss_image
        .as_ref()
        .and_then(|ext| ext.options.as_ref())
        .expect("options");
    let entry = sceneworks_core::moss_image::selected_components_for_purposes(
        &request.model_manifest_entry,
        &sceneworks_core::moss_image::request_purposes(&job.payload, moss_options),
    )
    .map_err(WorkerError::InvalidPayload)?;
    let prepared = runtime.prepare(
        MossPreparation {
            variant,
            mode: resolved.acceleration,
            edit,
            entry: &entry,
            settings,
            request,
            check: None,
        },
        &mut |_, _| {},
    );
    let spec = prepared?;
    let guided_images = if edit {
        native.count.max(1)
    } else if native.prompt_batch.is_empty() {
        1
    } else {
        request.image_count()
    };
    let edit_inputs = edit.then(|| gen_core::moss_image_edit::MossImageEditInputs {
        references: &references,
        reference_max_edge: edit_options.reference_max_edge,
        use_kv_cache: edit_options.use_kv_cache,
        advanced: advanced.inputs(),
    });
    // The request-scoped guidance workspace above the NAG-off peak: PAG plus an active NAG
    // (SW-7523), each charged exactly once.
    let moss_pag_workspace_bytes = crate::execution_planner::pag_workspace_bytes(
        native.width,
        native.height,
        guided_images,
        resolved.steps,
        Some(&gen_core::moss_image::moss_image_pag_capability()),
        native.features.pag.as_ref(),
    )
    .saturating_add(moss_nag_workspace_bytes(
        variant,
        &native,
        guided_images,
        edit_inputs,
    )?);
    let peaks = if edit {
        vec![runtime
            .cold_peak(MossColdRequest {
                variant,
                spec: &spec,
                native: &native,
                references: &references,
                edit_options,
                resolved: &resolved,
                total_count: request.image_count(),
                edit,
                advanced: advanced.inputs(),
                check: None,
            })?
            .checked_add(advanced.host_bytes as u64)
            .and_then(|value| value.checked_add(moss_pag_workspace_bytes))
            .ok_or_else(|| {
                WorkerError::InvalidPayload("MOSS host tensor admission overflow".into())
            })?]
    } else {
        runtime
            .text_batch_peaks(variant, &spec, &native, &resolved, request.image_count())?
            .into_iter()
            .enumerate()
            .map(|(index, peak)| {
                let images = (index + 1) as u32;
                let nag = moss_nag_workspace_bytes(variant, &native, images, None)?;
                peak.checked_add(crate::execution_planner::pag_workspace_bytes(
                    native.width,
                    native.height,
                    images,
                    resolved.steps,
                    Some(&gen_core::moss_image::moss_image_pag_capability()),
                    native.features.pag.as_ref(),
                ))
                .and_then(|value| value.checked_add(nag))
                .ok_or_else(|| WorkerError::InvalidPayload("MOSS batch admission overflow".into()))
            })
            .collect::<WorkerResult<Vec<_>>>()?
    };
    // A cold load only needs to fit one image. Size actual native chunks after cache ownership
    // is known, never borrowing another entry's residency during source or precision changes.
    let peak = peaks[0];
    let adapter_identities =
        lane_controls::adapter_identities(api, settings, job, request, &spec.adapters).await;
    let settings_owned = settings.clone();
    let cold_settings = settings_owned.clone();
    let cold_runtime = Arc::clone(&runtime);
    let cache = runtime.cache();
    let job_request = request.clone();
    let engine_id = variant.provider_id();
    let count = request.image_count() as usize;
    let mut raw = mlx_raw_settings(
        request,
        variant.repository(),
        resolved.steps,
        None,
        Some(resolved.guidance),
    );
    raw.insert("steps".to_owned(), json!(resolved.steps));
    raw.insert(
        sceneworks_core::moss_image::OPTIONS_KEY.into(),
        serde_json::to_value(
            native
                .extensions
                .moss_image
                .as_ref()
                .and_then(|ext| ext.options.as_ref())
                .expect("options"),
        )
        .map_err(|e| WorkerError::InvalidPayload(e.to_string()))?,
    );
    if edit {
        let carriers = json!({"referenceAssetIds":request.reference_asset_ids,"sourceAssetId":request.source_asset_id,"referenceAssetId":request.reference_asset_id});
        raw.insert(
            "referenceAssetIds".into(),
            json!(sceneworks_core::moss_image::edit_reference_slots(
                carriers.as_object().expect("reference carriers")
            )
            .map_err(WorkerError::InvalidPayload)?),
        );
        raw.insert(
            sceneworks_core::moss_image::EDIT_OPTIONS_KEY.into(),
            serde_json::to_value(edit_options)
                .map_err(|e| WorkerError::InvalidPayload(e.to_string()))?,
        );
    }
    let output_plan = plan.clone();
    let output_path = project_path.to_owned();
    let output_raw = raw.clone();
    let output_stager = crate::progress::current_attempt_stager();
    let adapter_count = spec.adapters.len();
    let moss_backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    let exact_replay_pin = request.exact_replay_memory_pin();
    let overlay_bytes =
        crate::admission::image::request_overlay_bytes_for_minimum(&request.loras, Some(&spec))
            .saturating_add(moss_pag_workspace_bytes);
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        &request.model,
        &request.model_manifest_entry,
        moss_backend,
        "bf16",
        native.width,
        native.height,
        request.image_count().max(1),
        references.len() as u32,
        overlay_bytes,
        &request.mode,
        exact_replay_pin.is_some(),
    );
    let cold_minimum = cell_minimum.clone();
    let cold_exact_replay = exact_replay_pin.clone();
    let warning_runtime = tokio::runtime::Handle::current();
    let cold_warning_runtime = warning_runtime.clone();
    let cold_warning_api = api.clone();
    let cold_warning_settings = settings.clone();
    let cold_warning_job_id = job.id.clone();
    let run_warning_api = api.clone();
    let run_warning_settings = settings.clone();
    let run_warning_job_id = job.id.clone();
    #[cfg(target_os = "macos")]
    let request_load =
        crate::generator_cache::GeneratorRequestLoad::from(spec).with_minimum(cell_minimum.clone());
    #[cfg(not(target_os = "macos"))]
    let request_load = crate::generator_cache::GeneratorRequestLoad::from(spec);
    let (cancel, rx, blocking) = start_cached_gen_stream_with_request_state_using_owned(
        job.id.clone(),
        engine_id,
        adapter_count,
        request_load,
        "MOSS exact native load".into(),
        CachedGeneratorFactory {
            cache,
            load: move |id: &str, spec: &LoadSpec| {
                moss_load_admitted_with_minimum(
                    peak,
                    cold_runtime
                        .budget(&cold_settings)
                        .map_err(crate::loader_error)?,
                    cold_minimum.as_ref(),
                    cold_exact_replay.as_ref(),
                    |warning| {
                        crate::progress::spawn_report_memory_warning(
                            &cold_warning_runtime,
                            cold_warning_api,
                            cold_warning_settings,
                            cold_warning_job_id,
                            warning,
                        );
                    },
                    || load_generator(id, spec),
                )
            },
        },
        move |generator, _state, _loaded_policy, warm_policy, _external, owned, tx, cancel| {
            warm_policy
                .decline(crate::execution_planner::ServedAsIsReason::RouteHasNoRequestScopedMemory);
            native.cancel = cancel.clone();
            if edit {
                let peak = moss_edit_peak(
                    generator,
                    &native,
                    &references,
                    edit_options,
                    advanced.inputs(),
                )?
                .checked_add(advanced.host_bytes as u64)
                .and_then(|value| value.checked_add(moss_pag_workspace_bytes))
                .ok_or_else(|| {
                    WorkerError::InvalidPayload("MOSS host tensor admission overflow".into())
                })?;
                if let Some(warning) = moss_admit_with_minimum(
                    peak,
                    moss_owned_weight_bytes(generator, owned),
                    runtime.budget(&settings_owned)?,
                    cell_minimum.as_ref(),
                    exact_replay_pin.as_ref(),
                )? {
                    crate::progress::spawn_report_memory_warning(
                        &warning_runtime,
                        run_warning_api.clone(),
                        run_warning_settings.clone(),
                        run_warning_job_id.clone(),
                        warning,
                    );
                }
                native.seed = if advanced.noise.is_some() {
                    None
                } else {
                    Some(resolve_seed(&job_request, 0) as u64)
                };
                let mut progress = |p| send_gen_progress(&tx, 0, p);
                let (output, facts) = moss_edit_render(
                    generator,
                    &native,
                    &references,
                    edit_options,
                    advanced.inputs(),
                    &adapter_identities,
                    &mut progress,
                )?;
                emit_moss_advanced_outputs_with_stager(
                    &tx,
                    &output_plan,
                    &output_path,
                    output,
                    &facts,
                    output_raw.clone(),
                    &native,
                    output_stager.as_ref(),
                )?;
                return Ok(());
            }
            if native.prompt_batch.is_empty() {
                native.count = 1;
                for index in 0..count {
                    if cancel.is_cancelled() {
                        return Err(WorkerError::Canceled("MOSS generation canceled".into()));
                    }
                    if let Some(warning) = moss_admit_with_minimum(
                        peaks[0],
                        moss_owned_weight_bytes(generator, owned),
                        runtime.budget(&settings_owned)?,
                        cell_minimum.as_ref(),
                        exact_replay_pin.as_ref(),
                    )? {
                        crate::progress::spawn_report_memory_warning(
                            &warning_runtime,
                            run_warning_api.clone(),
                            run_warning_settings.clone(),
                            run_warning_job_id.clone(),
                            warning,
                        );
                    }
                    let seed = resolve_seed(&job_request, index);
                    native.seed = Some(seed as u64);
                    let mut progress = |p| send_gen_progress(&tx, index, p);
                    let (images, facts) =
                        moss_render(generator, &native, &adapter_identities, &mut progress)?;
                    if let Some(reports) = &enhancement {
                        reports.forward(&tx, index, std::slice::from_ref(&native.prompt), 1)?;
                    }
                    if images.len() != 1 {
                        return Err(WorkerError::Engine(
                            "MOSS single-image output count mismatch".into(),
                        ));
                    }
                    let (actual_seed, image) = images.into_iter().next().expect("one image");
                    let _ = tx.blocking_send(GenEvent::ImageFacts { index, facts });
                    if !send_generated_image(
                        &tx,
                        index,
                        (actual_seed, image.width, image.height, image.pixels),
                    ) {
                        break;
                    }
                }
                Ok(())
            } else {
                native.seed = Some(resolve_seed(&job_request, 0) as u64);
                let mut start = 0;
                while start < count {
                    if cancel.is_cancelled() {
                        return Err(WorkerError::Canceled("MOSS generation canceled".into()));
                    }
                    let budget = runtime.budget(&settings_owned)?;
                    let resident = moss_owned_weight_bytes(generator, owned);
                    let (len, warning) = moss_fitting_batch_with_minimum(
                        &peaks,
                        count - start,
                        resident,
                        budget,
                        cell_minimum.as_ref(),
                        exact_replay_pin.as_ref(),
                    )?;
                    if let Some(warning) = warning {
                        crate::progress::spawn_report_memory_warning(
                            &warning_runtime,
                            run_warning_api.clone(),
                            run_warning_settings.clone(),
                            run_warning_job_id.clone(),
                            warning,
                        );
                    }
                    tracing::info!(
                        event = "moss_native_batch_chunk",
                        start,
                        images = len,
                        total = count,
                        estimated_peak_bytes = peaks[len - 1],
                        resident_credit_bytes = resident.min(budget.committed_bytes),
                        available_bytes = budget.effective_bytes()
                    );
                    let mut chunk = moss_text_chunk(&native, start, len);
                    let mut progress = |p| send_gen_progress(&tx, start, p);
                    chunk.preview = preview_sink_for(&tx, start);
                    let (images, facts) =
                        moss_render(generator, &chunk, &adapter_identities, &mut progress)?;
                    if let Some(reports) = &enhancement {
                        reports.forward(&tx, start, &chunk.prompt_batch, chunk.count as usize)?;
                    }
                    if images.len() != len {
                        return Err(WorkerError::Engine(
                            "MOSS batch output count mismatch".into(),
                        ));
                    }
                    for (offset, (actual_seed, image)) in images.into_iter().enumerate() {
                        if cancel.is_cancelled() {
                            return Err(WorkerError::Canceled("MOSS generation canceled".into()));
                        }
                        let index = start + offset;
                        let _ = tx.blocking_send(GenEvent::ImageFacts {
                            index,
                            facts: facts.clone(),
                        });
                        if !send_generated_image(
                            &tx,
                            index,
                            (actual_seed, image.width, image.height, image.pixels),
                        ) {
                            return Ok(());
                        }
                    }
                    start += len;
                }
                Ok(())
            }
        },
    );
    let adapter = moss_adapter_label(&request.model, backend);
    consume_gen_events(
        api,
        settings,
        job,
        plan,
        project_path,
        backend,
        adapter,
        &raw,
        count,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}

#[cfg(test)]
#[path = "tests/moss_consumer_tests.rs"]
mod moss_consumer_tests;
