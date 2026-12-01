use super::adapters::PreparedAdapters;
use super::events::consume_gen_events;
use super::load_spec::has_authored_text_encoder;
use super::load_spec::prepare_manifest_text_encoder_with_file_pins;
use super::prepare_cached_candle_base_floor;
use super::resolve_seed;
use super::routing::PreparedFileDispatch;
use super::sampling::resolved_option_or_manifest_u32;
use super::stream::drive_gen_items;
use super::stream::start_cached_gen_stream_after_cold_admission;
use super::stream::ColdLoadAdmission;
use super::Conditioning;
use super::GenerationOutput;
use super::GenerationRequest;
use super::ImageRequest;
use super::LoadSpec;
use super::WeightsSource;
use crate::huggingface_snapshot_dir;
use crate::ApiClient;
use crate::JobSnapshot;
use crate::JsonObject;
use crate::Path;
use crate::PathBuf;
use crate::Settings;
use crate::Value;
use crate::WorkerError;
use crate::WorkerResult;
use serde_json::json;

// Candle (Windows/CUDA) in-place ComfyUI Z-Image txt2img route (epic 10451 Phase 2, sc-10668). Renders
// a user's existing ComfyUI Z-Image base weights — read in place, no copy, no re-download — via
// `runtime_cuda::providers::z_image::load_from_comfyui_components`, which remaps the ComfyUI-native DiT + VAE keys and
// loads the Qwen3 text encoder verbatim (candle-gen #384). The model id is an `external_base_*` catalog
// row (assembled by the API's `external_base_models`); its `modelManifestEntry` carries `family:"z-image"`
// and a `components[]` list of {role, path} for the DiT / text-encoder / VAE.
//
// **Candle-only**, but no longer a bespoke provider: the imported files form the registered
// `z_image_turbo` provider's normal `LoadSpec`, so they share cache, fit-gate, residency, and future
// planner behavior with snapshot-backed jobs.

/// The adapter/engine id recorded on candle ComfyUI Z-Image assets + telemetry (distinct from the
/// registry `candle_z_image` txt2img and the `candle_zimage_edit`/`_control` lanes).
pub(super) const ZIMAGE_COMFYUI_CANDLE_ENGINE: &str = "candle_zimage_comfyui";
/// Denoise-steps fallback — the Z-Image-Turbo manifest default (`z_image_turbo` `defaults.steps`). The UI
/// normally supplies `advanced.steps`; this only applies when it does not.
const ZIMAGE_COMFYUI_DEFAULT_STEPS: u32 = 8;
/// The shipped Z-Image **diffusers** snapshot — the source of the one tiny file a ComfyUI tree does not
/// ship, `tokenizer/tokenizer.json` (scheduler / geometry / tokenizer-policy are compiled into
/// candle-gen). Uses the diffusers repo (same as the candle edit lane's `ZIMAGE_EDIT_CANDLE_DEFAULT_REPO`)
/// because it lays the tokenizer at `tokenizer/tokenizer.json` under the snapshot root, which is what
/// candle-gen's `build_tokenizer` reads — the `SceneWorks/z-image-turbo-mlx` MLX tier nests it under a
/// per-tier subdir (`bf16/tokenizer/…`) instead.
const ZIMAGE_COMFYUI_TOKENIZER_REPO: &str = "Tongyi-MAI/Z-Image-Turbo";

/// The three in-place ComfyUI component files + our tokenizer dir, all confined.
pub(super) struct ComfyuiZImagePaths {
    transformer: gen_core::PinnedWeightsFile,
    text_encoder: gen_core::PinnedWeightsFile,
    vae: gen_core::PinnedWeightsFile,
    tokenizer_dir: PathBuf,
    adapters: PreparedAdapters,
}

#[cfg(test)]
impl ComfyuiZImagePaths {
    /// Exact payload-selected File tokens retained by the production route, in provider-spec order.
    pub(super) fn prepared_file_pins(&self) -> [&gen_core::PinnedWeightsFile; 3] {
        [&self.transformer, &self.text_encoder, &self.vae]
    }
}

/// Resolve the ComfyUI Z-Image component paths from the forwarded `external_base_*` row. Returns
/// `Ok(None)` when this is not a runnable ComfyUI Z-Image job (wrong family, missing a component, or our
/// tokenizer snapshot is not resident), so the router falls through rather than erroring. Each component
/// path is confined by `normalize_app_managed_model_file_path` (widened to admit the operator's
/// external roots, sc-10668) — a payload can never point a component outside a declared root, while
/// the lexical path is retained for lstat-pinned re-opening (sc-18306).
pub(super) fn resolve_zimage_comfyui_paths(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<ComfyuiZImagePaths>> {
    let entry = &request.model_manifest_entry;
    if entry.get("family").and_then(Value::as_str) != Some("z-image") {
        return Ok(None);
    }
    // Only render what the API marked runnable (z-image bf16, complete assembly). A non-usable row must
    // not be silently rendered — it is either an unsupported quant or an incomplete assembly.
    if entry.get("usable").and_then(Value::as_bool) != Some(true) {
        return Ok(None);
    }
    let Some(components) = entry.get("components").and_then(Value::as_array) else {
        return Ok(None);
    };
    let path_for = |role: &str| -> Option<&str> {
        components
            .iter()
            .find(|component| component.get("role").and_then(Value::as_str) == Some(role))
            .and_then(|component| component.get("path").and_then(Value::as_str))
            .map(str::trim)
            .filter(|value| !value.is_empty())
    };
    let (Some(transformer), Some(text_encoder), Some(vae)) = (
        path_for("transformer"),
        path_for("text_encoder"),
        path_for("vae"),
    ) else {
        return Ok(None);
    };
    // Our tokenizer.json must be resident; if the Z-Image snapshot was never installed there is nothing
    // to tokenize with, so this is not (yet) runnable.
    let Some(tokenizer_dir) =
        huggingface_snapshot_dir(&settings.data_dir, ZIMAGE_COMFYUI_TOKENIZER_REPO)
    else {
        return Ok(None);
    };
    Ok(Some(ComfyuiZImagePaths {
        transformer: crate::paths::pin_app_managed_model_file(
            settings,
            Path::new(transformer),
            "ComfyUI Z-Image transformer",
        )?,
        text_encoder: crate::paths::pin_app_managed_model_file(
            settings,
            Path::new(text_encoder),
            "ComfyUI Z-Image text encoder",
        )?,
        vae: crate::paths::pin_app_managed_model_file(
            settings,
            Path::new(vae),
            "ComfyUI Z-Image VAE",
        )?,
        tokenizer_dir,
        adapters: PreparedAdapters {
            specs: Vec::new(),
            pins: Vec::new(),
        },
    }))
}

/// True when this is a candle-runnable in-place ComfyUI Z-Image txt2img job: an `external_base_*` model
/// whose forwarded row is a usable z-image with all three component paths, no source image / pose (the
/// candle Z-Image comfyui lane is txt2img only). Mirrors the edit/control availability predicates.
#[cfg(test)]
pub(super) fn zimage_comfyui_available(request: &ImageRequest, settings: &Settings) -> bool {
    matches!(
        prepare_zimage_comfyui_sources(request, settings),
        Ok(Some(_))
    )
}

/// Exercise the legacy source selector in tests; production dispatch uses the resolved route below.
#[cfg(test)]
pub(super) fn prepare_zimage_comfyui_sources(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<ComfyuiZImagePaths>> {
    prepare_zimage_comfyui_sources_with_preflight(request, settings, None)
}

pub(super) fn prepare_zimage_comfyui_sources_resolved(
    execution: &super::conditioning::ResolvedImageExecution,
    settings: &Settings,
) -> WorkerResult<Option<ComfyuiZImagePaths>> {
    prepare_zimage_comfyui_sources_with_preflight(execution, settings, Some(execution))
}

fn prepare_zimage_comfyui_sources_with_preflight(
    request: &ImageRequest,
    settings: &Settings,
    execution: Option<&super::conditioning::ResolvedImageExecution>,
) -> WorkerResult<Option<ComfyuiZImagePaths>> {
    // A plan-backed entry (`importPlan.checkpointId`, epic 20398) belongs to the plan-driven
    // route; this bespoke lane never also claims it, so one entry has exactly one owner. Explicit
    // rather than left to arm ordering in the resolver (sc-20634 review): ordering is not a claim.
    if super::request_is_checkpoint_plan_backed(request) {
        return Ok(None);
    }
    let descriptor = if let Some(execution) = execution {
        super::routing::imported_generate_request_supported_resolved(
            execution,
            "z-image",
            gen_core::ImportedModelSource::ComfyUiTree,
        )
    } else {
        super::routing::imported_generate_request_supported(
            request,
            "z-image",
            gen_core::ImportedModelSource::ComfyUiTree,
        )
    };
    if descriptor.as_ref().is_none_or(|descriptor| {
        super::krea_imported::imported_model_quant(request, descriptor, "ComfyUI Z-Image").is_err()
    }) {
        return Ok(None);
    }
    // A plan-backed entry whose request the plan route does NOT claim (a LoRA today) is served here,
    // and its THREE artifacts all come from the plan's own verified layers rather than from a live
    // `external_base_*` catalog scan — the only source a LINKED ComfyUI tree has, and the only one
    // the inspector hashed and the store re-checked (sc-20644 Z-Image row).
    let mut paths = match resolve_plan_backed_zimage_comfyui_paths(request, settings)? {
        Some(paths) => paths,
        None => {
            if !request.model.starts_with("external_base_") {
                return Ok(None);
            }
            let Some(paths) = resolve_zimage_comfyui_paths(request, settings)? else {
                return Ok(None);
            };
            paths
        }
    };
    paths.adapters = super::adapters::resolve_prepared_adapters(request, settings)?;
    Ok(Some(paths))
}

/// The PLAN-sourced counterpart of [`resolve_zimage_comfyui_paths`].
///
/// Z-Image's ComfyUI tree is a transformer + text encoder + VAE, and the lane declares all three as
/// consumed, so a plan carrying a fourth artifact refuses rather than having it silently replaced.
/// The tokenizer is NOT one of them: `tokenizer/tokenizer.json` is a model-agnostic asset a ComfyUI
/// tree never ships, so it keeps coming from the resident diffusers snapshot on both routes.
///
/// Pins come from the plan store, never from `paths::pin_app_managed_model_file`: a linked library
/// root is an APPROVED root of the plan store rather than an app-managed root, so app-managed
/// confinement would reject every linked tree by construction.
fn resolve_plan_backed_zimage_comfyui_paths(
    request: &ImageRequest,
    settings: &Settings,
) -> WorkerResult<Option<ComfyuiZImagePaths>> {
    let Some(tree) = super::checkpoint_plan_bespoke_tree(
        request,
        settings,
        "z-image",
        &["text_encoder", "vae"],
        &[],
    )?
    else {
        return Ok(None);
    };
    let Some(tokenizer_dir) =
        huggingface_snapshot_dir(&settings.data_dir, ZIMAGE_COMFYUI_TOKENIZER_REPO)
    else {
        return Err(WorkerError::InvalidPayload(format!(
            "[checkpoint-plan:missing-component] a compiled Z-Image checkpoint needs the \
             {ZIMAGE_COMFYUI_TOKENIZER_REPO} tokenizer, which a ComfyUI tree does not ship — \
             install Z-Image from the Model Manager, then run this checkpoint again"
        )));
    };
    Ok(Some(ComfyuiZImagePaths {
        text_encoder: tree.sidecar("text_encoder").clone(),
        vae: tree.sidecar("vae").clone(),
        transformer: tree.primary,
        tokenizer_dir,
        adapters: PreparedAdapters {
            specs: Vec::new(),
            pins: Vec::new(),
        },
    }))
}

/// Flat telemetry recorded on candle ComfyUI Z-Image assets. No guidance — Z-Image-Turbo is distilled.
fn zimage_comfyui_raw_settings(
    request: &ImageRequest,
    steps: u32,
    adapter_count: usize,
) -> JsonObject {
    let mut raw = request.effective_advanced_wire();
    raw.insert("realModelInference".to_owned(), Value::Bool(true));
    raw.insert("numInferenceSteps".to_owned(), json!(steps));
    raw.insert("mode".to_owned(), Value::String("text_to_image".to_owned()));
    raw.insert(
        "engine".to_owned(),
        Value::String(ZIMAGE_COMFYUI_CANDLE_ENGINE.to_owned()),
    );
    raw.insert(
        "externalComfyuiBase".to_owned(),
        Value::String(request.model.clone()),
    );
    raw.insert("adapterCount".to_owned(), json!(adapter_count));
    raw
}

/// A selected encoder replaces the legacy ComfyUI text-encoder component (the provider rejects dual
/// sources); default/absence keeps the imported encoder byte-for-byte. All still-consumed File tokens
/// and the contract receipt are finalized atomically on the spec used by admission and load.
pub(super) fn prepare_zimage_comfyui_load_spec_for_request(
    paths: ComfyuiZImagePaths,
    request: &ImageRequest,
    settings: &Settings,
    engine_id: &str,
) -> WorkerResult<LoadSpec> {
    let PreparedAdapters {
        specs: adapters,
        pins: adapter_pins,
    } = paths.adapters;
    let selected = has_authored_text_encoder(request)?;
    let mut spec = LoadSpec::new(WeightsSource::File(
        paths.transformer.loader_path().to_path_buf(),
    ))
    .with_component(
        gen_core::BASE_SNAPSHOT_COMPONENT,
        WeightsSource::Dir(paths.tokenizer_dir),
    )
    .with_component(
        gen_core::COMFYUI_VAE_COMPONENT,
        WeightsSource::File(paths.vae.loader_path().to_path_buf()),
    );
    if !selected {
        spec = spec.with_component(
            gen_core::COMFYUI_TEXT_ENCODER_COMPONENT,
            WeightsSource::File(paths.text_encoder.loader_path().to_path_buf()),
        );
    }
    if !adapters.is_empty() {
        spec = spec.with_adapters(adapters);
    }
    let mut pins = vec![paths.transformer];
    if !selected {
        pins.push(paths.text_encoder);
    }
    pins.push(paths.vae);
    pins.extend(adapter_pins);
    prepare_manifest_text_encoder_with_file_pins(
        spec,
        engine_id,
        request,
        settings,
        pins,
        "ComfyUI Z-Image source preparation failed",
    )
}

/// Real candle in-place ComfyUI Z-Image txt2img generation through the registered `z_image_turbo`
/// provider. `request.count` images, each its own seed. Z-Image-Turbo is distilled (no CFG / negative
/// prompt).
pub(super) async fn generate_candle_zimage_comfyui_stream(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    dispatch: PreparedFileDispatch<'_, ComfyuiZImagePaths>,
    project_path: &Path,
    backend: &str,
    asset_writes: &mut Vec<Value>,
) -> WorkerResult<()> {
    let PreparedFileDispatch {
        plan,
        sources: paths,
    } = dispatch;
    let request = &plan.request;
    let checkpoint = super::stream::ImportedCheckpointPublisher::new(
        &request.model_manifest_entry,
        &paths.transformer,
    );
    request
        .reject_active_pag("ComfyUI Z-Image")
        .map_err(WorkerError::InvalidPayload)?;
    request
        .reject_active_nag("ComfyUI Z-Image")
        .map_err(WorkerError::InvalidPayload)?;
    let sampling_controls = super::sampling::explicit_sampling_request(request);
    let descriptor = crate::inference_runtime::imported_model_descriptor(
        "z-image",
        gen_core::ImportedModelSource::ComfyUiTree,
        gen_core::ImportedModelOperation::Generate,
    )
    .ok_or_else(|| {
        WorkerError::Engine(
            "this runtime has no registered ComfyUI Z-Image generate route".to_owned(),
        )
    })?;
    let adapter_count = paths.adapters.specs.len();
    let spec =
        prepare_zimage_comfyui_load_spec_for_request(paths, request, settings, descriptor.id)?;
    // The tokenizer snapshot is structural; all weight files — the adapter pins included — are priced
    // from the finalized tokens on the spec, so the LoRA stack still counts toward the cold floor.
    let cold_admission =
        prepare_cached_candle_base_floor(&request.model, "ComfyUI Z-Image", settings, &spec, &[])?;

    let (width, height) = (request.width, request.height);
    let steps =
        resolved_option_or_manifest_u32(request, "steps", ZIMAGE_COMFYUI_DEFAULT_STEPS, 1..=50);
    let raw_settings = zimage_comfyui_raw_settings(request, steps, adapter_count);
    let conditioning =
        super::conditioning::resolve_img2img_init_generic(request, settings, project_path)?
            .map(|(image, strength)| Conditioning::Reference {
                image,
                strength: Some(strength),
            })
            .into_iter()
            .collect::<Vec<_>>();

    // Per-image work items retain the exact resolved conditioning beside each seed/prompt.
    let work: Vec<(i64, String, Vec<Conditioning>)> = (0..request.count as usize)
        .map(|index| {
            (
                resolve_seed(request, index),
                request.prompt.clone(),
                conditioning.clone(),
            )
        })
        .collect();
    let total = work.len();
    let incoming_reclaimable_weight_bytes = cold_admission.reclaimable_weight_bytes();

    let (cancel, rx, blocking) = start_cached_gen_stream_after_cold_admission(
        job.id.clone(),
        descriptor.id,
        0,
        spec,
        "ComfyUI Z-Image load failed".to_owned(),
        ColdLoadAdmission::new(
            incoming_reclaimable_weight_bytes,
            move |resident_reclaimable_weight_bytes| {
                cold_admission.admit(resident_reclaimable_weight_bytes)
            },
        ),
        move |model, tx, cancel| {
            drive_gen_items(
                tx.clone(),
                work,
                move |index, (seed, prompt, conditioning), preview, on_progress| {
                    if cancel.is_cancelled() {
                        return Ok(None);
                    }
                    let request = GenerationRequest {
                        prompt,
                        width,
                        height,
                        count: 1,
                        seed: Some(seed as u64),
                        steps: Some(steps),
                        conditioning,
                        preview,
                        cancel: cancel.clone(),
                        ..sampling_controls.clone()
                    };
                    let completed =
                        match model.generate_with_execution_report(&request, &mut *on_progress) {
                            Ok(completed) => completed,
                            // A poisoned process keeps its fatal class even when cancellation raced it.
                            Err(error @ gen_core::Error::ProcessPoisoned(_)) => {
                                return Err(super::render::generation_error(
                                    "ComfyUI Z-Image generation failed",
                                    error,
                                ));
                            }
                            Err(_) if cancel.is_cancelled() => return Ok(None),
                            Err(error) => {
                                return Err(crate::generation_error(
                                    "ComfyUI Z-Image generation failed",
                                    error,
                                ));
                            }
                        };
                    match completed.generation.output {
                        Some(GenerationOutput::Images(mut images)) if images.len() == 1 => {
                            let image = images.pop().ok_or_else(|| {
                                WorkerError::Engine("ComfyUI Z-Image produced no image".to_owned())
                            })?;
                            let mut facts = crate::JsonObject::new();
                            facts.insert(
                                "workerExecutionReport".into(),
                                serde_json::to_value(completed.execution)
                                    .map_err(WorkerError::Json)?,
                            );
                            let _ = tx.blocking_send(super::stream::GenEvent::ImageFacts {
                                index,
                                facts,
                            });
                            checkpoint.publish(&tx, model);
                            Ok(Some((seed, image.width, image.height, image.pixels)))
                        }
                        _ => Err(WorkerError::Engine(
                            "ComfyUI Z-Image returned non-image output".to_owned(),
                        )),
                    }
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
        ZIMAGE_COMFYUI_CANDLE_ENGINE,
        &raw_settings,
        total,
        rx,
        cancel,
        blocking,
        asset_writes,
    )
    .await
}
