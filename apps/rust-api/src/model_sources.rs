//! The API's single model-source seam (sc-19708).
//!
//! Every job-creation path calls [`ensure_runtime_model_sources`] with its final payload. The
//! seam — never the route — attaches the generic model carriers a job needs (catalog manifest
//! entries, declarative data) and runs submission preflight through the one shared availability
//! resolver in `sceneworks_core::model_artifacts`. Route handlers contribute only data: the
//! payload fields their request contract already carries (`model`, `baseModel`, `embedder`,
//! `modelNameOrPath`, analyzer flags). Which payload fields reference models, and which job types
//! always load a fixed utility model, are declared in the two tables below — tables at the seam,
//! never logic in a route, and never a per-model branch.
//!
//! Preflight rejects a submission with the typed 503 `external_model_library_unavailable` only
//! when a model's durable install identity proves it lives on a currently unavailable external
//! library. Genuinely missing or incomplete installs keep their established download/on-demand
//! behavior. The worker's own pre-loader guard re-judges the same closure for the claiming
//! worker's platform at job start, so this preflight is user experience, not the enforcement
//! boundary.

use crate::error::ApiError;
use crate::AppState;
use sceneworks_core::contracts::{JobType, JsonObject};
use sceneworks_core::model_artifacts::artifact_selection::{
    selected_requirements_for_model, LocalCacheEligibility,
};
use sceneworks_core::model_artifacts::external_library::{
    resolve_model_availability, ExternalLibraryUnavailableContext, ModelAvailability,
    ModelResolution,
};
use sceneworks_core::model_artifacts::ResolvedModelArtifact;
use serde_json::{json, Value};
use std::path::Path;

/// How a payload field references a model. `CatalogId` values resolve through the catalog
/// manifest by id; `Repository` values (utility routes that historically named a provider repo)
/// resolve to the catalog entry whose supported download declares that repository.
#[derive(Clone, Copy)]
enum PayloadModelRef {
    CatalogId(&'static str),
    Repository(&'static str),
}

/// DATA TABLE: which payload fields of each job type reference a model. The default row covers
/// every generation route (their typed handlers already attach `modelManifestEntry`; the ids here
/// only fill gaps and are deduplicated against present carriers).
fn payload_reference_spec(job_type: &JobType) -> &'static [PayloadModelRef] {
    use PayloadModelRef::{CatalogId, Repository};
    match job_type {
        JobType::ImageAiAnalysis => &[],
        JobType::PromptRefine | JobType::DatasetBatchDescribe => &[Repository("model")],
        JobType::TrainingCaption => &[Repository("modelNameOrPath")],
        JobType::DatasetAnalysis => &[CatalogId("embedder")],
        JobType::LoraTrain | JobType::ControlTraining => &[CatalogId("baseModel")],
        // A trained Iris depth / restoration model (`irisModel`, sc-25687 / sc-25688) is the model
        // the job runs: its own catalog entry is the carrier (it carries its engine's depth
        // admission declaration), in place of the release task entry (S6).
        JobType::ImageDepth | JobType::ImageUpscale => &[CatalogId("irisModel")],
        _ => &[CatalogId("model"), CatalogId("modelId")],
    }
}

/// These utility routes may be enqueued through the raw queue. Their execution model comes from
/// the existing fixed-runtime/reference tables, never a caller's manifest carrier.
pub(crate) fn canonical_utility_model_carrier(job_type: &JobType) -> bool {
    matches!(
        job_type,
        JobType::ImageAiAnalysis
            | JobType::ImageVqa
            | JobType::ImageInterleave
            | JobType::ImageDepth
            | JobType::ImageUpscale
    )
}

/// DATA TABLE: job types that always load a fixed utility model, keyed on the job type and the
/// request's own data (engine/flags) — never on a model name. Referenced ids are ordinary catalog
/// manifest entries; adding a model or utility changes manifest data, not this seam.
pub(crate) fn fixed_runtime_model_ids(
    job_type: &JobType,
    payload: &JsonObject,
) -> Vec<&'static str> {
    let payload_flag = |key: &str| payload.get(key).and_then(Value::as_bool).unwrap_or(false);
    // A trained Iris task model never loads the release task export, so the release entry is never
    // attached for it — a disconnected library holding the release copy must not refuse a run that
    // never reads it (S6). The trained entry itself rides via `payload_reference_spec`.
    let trained_iris_model = |object: &JsonObject, release: &str| {
        object
            .get(sceneworks_core::image_restoration::IRIS_MODEL_KEY)
            .and_then(Value::as_str)
            .map(str::trim)
            .is_some_and(|model| !model.is_empty() && model != release)
    };
    match job_type {
        JobType::ImageDepth
            if trained_iris_model(payload, sceneworks_core::depth_map::DEPTH_MODEL_ID) =>
        {
            Vec::new()
        }
        JobType::ImageUpscale
            if payload
                .get("engine")
                .and_then(Value::as_str)
                .is_some_and(sceneworks_core::image_restoration::is_iris_engine)
                && trained_iris_model(
                    payload,
                    sceneworks_core::image_restoration::IRIS_RESTORE_MODEL_ID,
                ) =>
        {
            Vec::new()
        }
        JobType::ImageGenerate | JobType::ImageEdit
            if payload
                .get("upscale")
                .and_then(Value::as_object)
                .is_some_and(|upscale| {
                    trained_iris_model(
                        upscale,
                        sceneworks_core::image_restoration::IRIS_RESTORE_MODEL_ID,
                    )
                }) =>
        {
            Vec::new()
        }
        // The shared portable SenseNova default (Infographic V3 since SW-F408 retired U1 8B / V2).
        JobType::ImageVqa | JobType::ImageInterleave => {
            vec![sceneworks_core::options::sensenova_validation::DEFAULT_SENSENOVA_MODEL_ID]
        }
        JobType::ImageAiAnalysis => vec![sceneworks_core::image_ai_analysis::MODEL_ID],
        JobType::PersonDetect => vec!["person_detector"],
        JobType::PersonTrack => vec!["person_detector", "sam3_person_segment"],
        JobType::PoseDetect => vec!["dwpose_pose_detector"],
        JobType::ImageSegment | JobType::DatasetSubjectMask => vec!["sam3_person_segment"],
        // sc-25682: the Iris depth task export — its own resource closure, no text encoder.
        JobType::ImageDepth => vec![sceneworks_core::depth_map::DEPTH_MODEL_ID],
        // sc-2124: a training run whose images still lack subject masks generates them with SAM3
        // before it trains (the route's `subjectMaskPrepass`).
        JobType::LoraTrain if payload.contains_key("subjectMaskPrepass") => {
            vec!["sam3_person_segment"]
        }
        JobType::ImageDetail
            if payload
                .get("model")
                .and_then(Value::as_str)
                .is_none_or(|model| model.trim().is_empty()) =>
        {
            vec!["realvisxl"]
        }
        JobType::VideoUpscale => vec!["seedvr2_upscaler"],
        JobType::ImageUpscale => {
            let engine = payload
                .get("engine")
                .and_then(Value::as_str)
                .unwrap_or_default();
            vec![if engine.eq_ignore_ascii_case("seedvr2") {
                "seedvr2_upscaler"
            } else if sceneworks_core::image_restoration::is_iris_engine(engine) {
                // Iris restoration runs from its OWN task entry (sc-25683): the `upscaler/` export
                // alone — never the generation backbone or its text encoder.
                sceneworks_core::image_restoration::IRIS_RESTORE_MODEL_ID
            } else if sceneworks_core::kandinsky_imagesr::is_kandinsky_imagesr_engine(engine) {
                // Kandinsky ImageSR 2.0 (SW-7281): baked zero-text checkpoint + bundled VAE.
                sceneworks_core::kandinsky_imagesr::KANDINSKY_IMAGESR_MODEL_ID
            } else {
                "real_esrgan"
            }]
        }
        // Image Studio inline post-processing pass with Iris restoration or Kandinsky ImageSR 2.0
        // carries the upscaler's catalog entry alongside the generation model so local/external
        // snapshot binding and installation checks run cleanly.
        JobType::ImageGenerate | JobType::ImageEdit
            if payload
                .get("upscale")
                .and_then(Value::as_object)
                .is_some_and(|upscale| {
                    upscale.get("enabled").and_then(Value::as_bool) == Some(true)
                        && upscale.get("engine").and_then(Value::as_str).is_some_and(
                            |engine| {
                                sceneworks_core::image_restoration::is_iris_engine(engine)
                                    || sceneworks_core::kandinsky_imagesr::is_kandinsky_imagesr_engine(
                                        engine,
                                    )
                            },
                        )
                }) =>
        {
            let engine = payload
                .get("upscale")
                .and_then(Value::as_object)
                .and_then(|upscale| upscale.get("engine"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            if sceneworks_core::kandinsky_imagesr::is_kandinsky_imagesr_engine(engine) {
                vec![sceneworks_core::kandinsky_imagesr::KANDINSKY_IMAGESR_MODEL_ID]
            } else {
                vec![sceneworks_core::image_restoration::IRIS_RESTORE_MODEL_ID]
            }
        }
        JobType::DatasetUpscale => vec!["real_esrgan"],
        JobType::PromptRefine
            if payload
                .get("model")
                .and_then(Value::as_str)
                .is_none_or(|model| model.trim().is_empty()) =>
        {
            vec!["prompt_refine_anubis_8b"]
        }
        JobType::DatasetFaceAnalysis | JobType::FaceLikenessCompare | JobType::KpsExtract => {
            vec!["instantid_face_stack"]
        }
        JobType::CatalogAnalysis => {
            let mut ids = Vec::new();
            if payload_flag("structuredAnalysisEnabled") {
                ids.extend([
                    "person_detector",
                    "dwpose_pose_detector",
                    "instantid_face_stack",
                ]);
            }
            if payload_flag("visionAnalysisEnabled") {
                ids.push("vision_caption_qwen3vl_8b");
            }
            if payload_flag("semanticEmbeddingsEnabled") {
                ids.push("clip_vit_l14");
            }
            ids
        }
        _ => Vec::new(),
    }
}

/// Iris task training loads the task export named by the server-resolved training target.
/// Its catalog source rides in an auxiliary carrier because the plan owns the primary model.
pub(crate) fn iris_training_task_source_id<'a>(
    job_type: &JobType,
    payload: &'a JsonObject,
) -> Option<&'a str> {
    if *job_type != JobType::LoraTrain {
        return None;
    }
    let target = payload.get("plan")?.get("target")?;
    if target.get("kernel")?.as_str()? != "iris_train" {
        return None;
    }
    let base_model = target.get("baseModel")?.as_str()?;
    (payload.get("baseModel")?.as_str()? == base_model).then_some(base_model)
}

/// A trained Iris task export is selected by its request field, not by a catalog route for the
/// release task model. The caller validates its registered task identity before admission.
pub(crate) fn trained_iris_task_source<'a>(
    job_type: &JobType,
    payload: &'a JsonObject,
) -> Option<(&'a str, &'static str, &'static str)> {
    let (selected, task, engine_model) = match job_type {
        JobType::ImageDepth => (
            payload.get("irisModel")?.as_str()?,
            "depth",
            sceneworks_core::depth_map::DEPTH_MODEL_ID,
        ),
        JobType::ImageUpscale
            if payload
                .get("engine")
                .and_then(Value::as_str)
                .is_some_and(sceneworks_core::image_restoration::is_iris_engine) =>
        {
            (
                payload.get("irisModel")?.as_str()?,
                "restoration",
                sceneworks_core::image_restoration::IRIS_RESTORE_MODEL_ID,
            )
        }
        JobType::ImageGenerate | JobType::ImageEdit => {
            let upscale = payload.get("upscale")?.as_object()?;
            if upscale.get("enabled").and_then(Value::as_bool) != Some(true)
                || !upscale
                    .get("engine")
                    .and_then(Value::as_str)
                    .is_some_and(sceneworks_core::image_restoration::is_iris_engine)
            {
                return None;
            }
            (
                upscale.get("irisModel")?.as_str()?,
                "restoration",
                sceneworks_core::image_restoration::IRIS_RESTORE_MODEL_ID,
            )
        }
        _ => return None,
    };
    let selected = selected.trim();
    (!selected.is_empty() && selected != engine_model).then_some((selected, task, engine_model))
}

fn payload_has_model_entry(payload: &JsonObject, model_id: &str) -> bool {
    payload_model_entries(payload)
        .into_iter()
        .any(|entry| entry.get("id").and_then(Value::as_str) == Some(model_id))
}

fn discard_client_fixed_source_carriers(payload: &mut JsonObject, fixed_ids: &[&str]) {
    for key in ["modelManifestEntry", "baseModelManifestEntry"] {
        if payload
            .get(key)
            .and_then(|entry| entry.get("id"))
            .and_then(Value::as_str)
            .is_some_and(|id| fixed_ids.contains(&id))
        {
            payload.remove(key);
        }
    }
    if let Some(entries) = payload
        .get_mut("modelManifestEntries")
        .and_then(Value::as_array_mut)
    {
        entries.retain(|entry| {
            !entry
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| fixed_ids.contains(&id))
        });
    }
}

fn payload_model_entries(payload: &JsonObject) -> Vec<&Value> {
    ["modelManifestEntry", "baseModelManifestEntry"]
        .into_iter()
        .filter_map(|key| payload.get(key))
        .chain(
            payload
                .get("modelManifestEntries")
                .and_then(Value::as_array)
                .into_iter()
                .flatten(),
        )
        .filter(|entry| !entry.is_null())
        .collect()
}

/// [`payload_model_entries`] with each carrier's slot name (`modelManifestEntries/<n>` for the array).
fn payload_model_slots(payload: &JsonObject) -> Vec<(String, &Value)> {
    ["modelManifestEntry", "baseModelManifestEntry"]
        .into_iter()
        .filter_map(|key| payload.get(key).map(|entry| (key.to_owned(), entry)))
        .chain(
            payload
                .get("modelManifestEntries")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .enumerate()
                .map(|(index, entry)| (format!("modelManifestEntries/{index}"), entry)),
        )
        .filter(|(_, entry)| !entry.is_null())
        .collect()
}

fn push_model_entry(payload: &mut JsonObject, entry: Value) -> Result<(), ApiError> {
    payload
        .entry("modelManifestEntries".to_owned())
        .or_insert_with(|| Value::Array(Vec::new()))
        .as_array_mut()
        .ok_or_else(|| ApiError::bad_request("modelManifestEntries must be an array"))?
        .push(entry);
    Ok(())
}

/// Complete carrier attachment + submission preflight for the final job payload shape. See the
/// module docs for the contract. Explicit downloads carry a distinct typed operation because
/// their desired destination is intentionally missing and must not masquerade as a ready runtime
/// source.
pub(crate) async fn ensure_runtime_model_sources(
    state: &AppState,
    job_type: &JobType,
    payload: &mut JsonObject,
) -> Result<(), ApiError> {
    if matches!(job_type, JobType::ModelImport) {
        // Imports consume the request-owned staged upload, never a Hugging Face source library.
        return Ok(());
    }
    if matches!(job_type, JobType::ModelDownload | JobType::LoraDownload) {
        payload.insert(
            "modelArtifactOperation".to_owned(),
            json!({ "schemaVersion": 1, "kind": "explicit_download" }),
        );
        return Ok(());
    }
    if matches!(job_type, JobType::LoraTrain | JobType::ControlTraining)
        && payload.get("dryRun").and_then(Value::as_bool) == Some(true)
    {
        // Dry-run planning performs no model I/O and stays available while a library is
        // disconnected. The worker guard applies the identical exemption.
        return Ok(());
    }
    if matches!(job_type, JobType::DatasetBatchDescribe)
        && payload.get("measureOnly").and_then(Value::as_bool) == Some(true)
    {
        // SW-7163: measuring reads only the target image model's installed tokenizer (found in
        // the local cache, never fetched) and runs no describer, so no describer source is
        // attached, preflighted or bound. The worker guard applies the identical exemption.
        return Ok(());
    }
    if matches!(job_type, JobType::ModelConvert) {
        let repository = payload
            .get("sourceRepo")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| ApiError::bad_request("model_convert requires sourceRepo"))?
            .to_owned();
        // Conversion identities are model ids: multiple variants can share a repository while
        // selecting different checkpoint files. Resolve the exact registered row and reject a
        // mismatched request before freezing its source closure. Arbitrary-repository conversions
        // retain their synthetic entry and established download path.
        let entry = conversion_source_entry(state, &repository, payload).await?;
        payload.remove("modelManifestEntry");
        payload.insert("modelManifestEntries".to_owned(), json!([entry]));
        return preflight_payload_model_sources(state, job_type, payload).await;
    }

    let canonical_primary = canonical_utility_model_carrier(job_type);
    if canonical_primary {
        for key in [
            "modelManifestEntry",
            "baseModelManifestEntry",
            "modelManifestEntries",
            "modelProvenance",
        ] {
            payload.remove(key);
        }
    }
    let fixed_ids = fixed_runtime_model_ids(job_type, payload);
    // Fixed runtime sources belong to the server's catalog. A request may carry a same-id
    // manifest from an older client, but its source metadata must never replace that catalog row.
    let task_source = iris_training_task_source_id(job_type, payload).map(str::to_owned);
    let trained_iris_source =
        trained_iris_task_source(job_type, payload).map(|(id, _, _)| id.to_owned());
    let selected_source_ids = fixed_ids
        .iter()
        .copied()
        .chain(task_source.as_deref())
        .chain(trained_iris_source.as_deref())
        .collect::<Vec<_>>();
    discard_client_fixed_source_carriers(payload, &selected_source_ids);
    let primary_id = if canonical_primary {
        fixed_ids.first().map(|id| (*id).to_owned()).or_else(|| {
            payload_reference_spec(job_type)
                .iter()
                .find_map(|reference| match reference {
                    PayloadModelRef::CatalogId(key) => payload
                        .get(*key)
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned),
                    PayloadModelRef::Repository(_) => None,
                })
        })
    } else {
        None
    };
    let mut ids = fixed_ids.into_iter().map(str::to_owned).collect::<Vec<_>>();
    ids.extend(trained_iris_source);
    let mut repositories = Vec::new();
    let has_primary_carrier = payload.contains_key("modelManifestEntry");
    for reference in payload_reference_spec(job_type) {
        let (key, is_repository) = match reference {
            PayloadModelRef::CatalogId(key) => (*key, false),
            PayloadModelRef::Repository(key) => (*key, true),
        };
        let Some(value) = payload
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
        else {
            continue;
        };
        if is_repository {
            if value == sceneworks_core::loop_utility::MODEL_REPO {
                ids.push(sceneworks_core::loop_utility::MODEL_ID.to_owned());
            } else if let Some(describer) =
                sceneworks_core::dataset_batch_describe::tiered_describer(Some(value))
            {
                // The describer's own entry, whether or not a tier downloads from `value`.
                ids.push(describer.model_id.to_owned());
            } else if *job_type == JobType::TrainingCaption
                && key == "modelNameOrPath"
                && (!looks_like_huggingface_repository(value)
                    || app_managed_utility_path_exists(&state.settings.data_dir, value))
            {
                // The captioner may load an app-managed local snapshot. Its executable family
                // remains the server-owned JoyCaption catalog entry; admission binds the selected
                // local bytes in place of that entry's publisher primary.
                ids.push("joycaption_beta_one".to_owned());
            } else {
                repositories.push(value.to_owned());
            }
        } else if !has_primary_carrier {
            ids.push(value.to_owned());
        }
    }
    ids.sort();
    ids.dedup();
    for model_id in ids {
        if payload_has_model_entry(payload, &model_id) {
            continue;
        }
        let entry = if *job_type == JobType::ImageAiAnalysis
            && model_id == sceneworks_core::image_ai_analysis::MODEL_ID
        {
            Value::Object(
                sceneworks_core::builtin_manifests::builtin_model_entry(&model_id)
                    .ok_or_else(|| ApiError::internal("Missing built-in image detector"))?
                    .clone(),
            )
        } else {
            crate::models::resolve_model_manifest_entry(state, &model_id).await?
        };
        if entry.as_object().is_none_or(JsonObject::is_empty) {
            return Err(ApiError::model_artifact_conflict(
                format!("Runtime model '{model_id}' is not registered in the model catalog."),
                "model_artifact_incomplete",
            ));
        }
        push_model_entry(payload, entry)?;
    }
    for repository in repositories {
        let entry = resolve_model_manifest_entry_by_repo(state, &repository).await?;
        let entry_id = entry
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if payload_has_model_entry(payload, &entry_id) {
            continue;
        }
        push_model_entry(payload, entry)?;
    }
    if let Some(primary_id) = primary_id {
        let entry = payload
            .get("modelManifestEntries")
            .and_then(Value::as_array)
            .and_then(|entries| {
                entries
                    .iter()
                    .find(|entry| {
                        entry.get("id").and_then(Value::as_str) == Some(primary_id.as_str())
                    })
                    .cloned()
            })
            .ok_or_else(|| {
                ApiError::internal("Canonical utility model carrier was not resolved")
            })?;
        payload.insert("modelManifestEntry".to_owned(), entry);
        if *job_type == JobType::ImageAiAnalysis {
            // This fixed utility has exactly one model carrier. Both required checkpoints
            // belong to its downloads; a duplicate slot would freeze both weights twice.
            payload.remove("modelManifestEntries");
        }
    }

    preflight_payload_model_sources(state, job_type, payload).await
}

async fn conversion_source_entry(
    state: &AppState,
    repository: &str,
    payload: &JsonObject,
) -> Result<Value, ApiError> {
    let model_id = payload
        .get("modelId")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad_request("model_convert requires modelId"))?;
    let Some(_) = crate::models::find_model_by_id(state, model_id).await? else {
        return uncataloged_conversion_entry(repository, payload);
    };
    let entry = crate::models::resolve_model_manifest_entry(state, model_id).await?;
    let source_file = payload.get("sourceFile").and_then(Value::as_str);
    let declared_source_repo = entry
        .get("mlx")
        .and_then(|mlx| mlx.get("convertSourceRepo"))
        .and_then(Value::as_str);
    let declared_source_file = entry
        .get("mlx")
        .and_then(|mlx| mlx.get("convertSourceFile"))
        .and_then(Value::as_str);
    let matches_repo = entry
        .get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|download| {
            sceneworks_core::model_artifacts::artifact_selection::is_supported_model_download(
                download,
            )
        })
        .any(|download| {
            download.get("repo").and_then(Value::as_str) == Some(repository)
                && source_file.is_none_or(|file| {
                    download
                        .get("files")
                        .and_then(Value::as_array)
                        .is_none_or(|files| {
                            files.iter().any(|pattern| {
                                pattern.as_str().is_some_and(|pattern| {
                                    glob::Pattern::new(pattern)
                                        .is_ok_and(|pattern| pattern.matches(file))
                                })
                            })
                        })
                })
        });
    if !matches_repo
        || declared_source_repo.is_some_and(|declared| declared != repository)
        || source_file != declared_source_file
    {
        return Err(ApiError::model_artifact_conflict(
            format!("Conversion source for model '{model_id}' does not match its catalog entry."),
            "model_artifact_incomplete",
        ));
    }
    Ok(entry)
}

pub(crate) fn looks_like_huggingface_repository(value: &str) -> bool {
    let value = value.trim();
    if value.is_empty() || value.contains('\\') || Path::new(value).is_absolute() {
        return false;
    }
    let mut parts = value.split('/');
    let (Some(owner), Some(repository), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    !owner.is_empty()
        && !repository.is_empty()
        && ![owner, repository]
            .iter()
            .any(|part| *part == "." || *part == "..")
}

pub(crate) fn app_managed_utility_path_exists(data_dir: &Path, selection: &str) -> bool {
    let path = Path::new(selection);
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        data_dir.join(path)
    };
    path.is_dir()
}

/// Arbitrary-repository LTX conversions still load the pinned Gemma bundle after promotion.
/// Borrow its declaration from the shipped Eros catalog so admission and the worker freeze the
/// same immutable co-requisite as a cataloged Eros conversion.
fn uncataloged_conversion_entry(repository: &str, payload: &JsonObject) -> Result<Value, ApiError> {
    let mut downloads = vec![json!({ "provider": "huggingface", "repo": repository })];
    if payload.get("converter").and_then(Value::as_str) == Some("ltx_video") {
        let gemma = sceneworks_core::builtin_manifests::builtin_model_entry("ltx_2_3_eros")
            .and_then(|entry| entry.get("downloads"))
            .and_then(Value::as_array)
            .and_then(|rows| {
                rows.iter().find(|row| {
                    row.get("repo").and_then(Value::as_str) == Some("SceneWorks/ltx-2.3-mlx")
                        && row.get("coRequisite").and_then(Value::as_bool) == Some(true)
                        && row
                            .get("files")
                            .and_then(Value::as_array)
                            .is_some_and(|files| {
                                files.iter().any(|file| file.as_str() == Some("gemma/*"))
                            })
                        && row
                            .get("revision")
                            .and_then(Value::as_str)
                            .is_some_and(|revision| {
                                revision.len() == 40
                                    && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
                            })
                })
            })
            .ok_or_else(|| ApiError::internal("LTX Gemma co-requisite is not pinned"))?;
        downloads.push(gemma.clone());
    }
    Ok(json!({
        "id": format!("model_convert:{repository}"),
        "downloads": downloads,
    }))
}

/// Resolve the exact catalog model whose supported download names `repository`.
///
/// Utility jobs historically carried provider repository strings rather than catalog ids. They
/// now enter the same typed availability seam without trusting the caller to supply a parallel
/// identity. An unregistered repository fails closed instead of bypassing durable source binding.
pub(crate) async fn resolve_model_manifest_entry_by_repo(
    state: &AppState,
    repository: &str,
) -> Result<Value, ApiError> {
    let declares_repository = |entry: &Value| {
        entry
            .get("downloads")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|download| {
                sceneworks_core::model_artifacts::artifact_selection::is_supported_model_download(
                    download,
                )
            })
            .any(|download| download.get("repo").and_then(Value::as_str) == Some(repository))
    };
    let mut resolved = crate::models::find_model_catalog_entry(state, declares_repository)
        .await?
        .and_then(|entry| entry.get("id").and_then(Value::as_str).map(str::to_owned));
    if resolved.is_none() {
        resolved = crate::models::embedded_builtin_catalog_entry(declares_repository)?
            .and_then(|entry| entry.get("id").and_then(Value::as_str).map(str::to_owned));
    }
    let model_id = resolved.ok_or_else(|| {
        ApiError::model_artifact_conflict(
            format!(
                "Model source repository '{repository}' is not registered in the model catalog."
            ),
            "model_artifact_incomplete",
        )
    })?;
    let entry = crate::models::resolve_model_manifest_entry(state, &model_id).await?;
    if entry.as_object().is_none_or(JsonObject::is_empty) {
        return Err(ApiError::model_artifact_conflict(
            format!("Runtime model '{model_id}' is not registered in the model catalog."),
            "model_artifact_incomplete",
        ));
    }
    Ok(entry)
}

/// Tells the catalog cache what the resolved cache's published set looks like right now, so a
/// promotion published by the WORKER is reflected in the next catalog read (sc-19712 F-4).
///
/// Reads a handful of `stat`s and no locks — see
/// [`ResolvedCacheStore::published_generation`](sceneworks_core::model_artifacts::resolved_cache::ResolvedCacheStore::published_generation).
/// The catalog cache decides whether the key moved; this only observes it.
pub(crate) fn note_local_tier_freshness(state: &AppState) {
    if !state.settings.resolved_cache.enabled {
        return;
    }
    let key =
        sceneworks_core::model_artifacts::resolved_cache::ResolvedCacheStore::published_generation(
            &state.settings.data_dir,
        );
    state.model_catalog_cache.note_local_tier_key(key);
}

/// App-owned resolved-local artifacts for LocalReady detection. Empty when the resolved cache is
/// disabled or uninitialized; read-only (never creates a session or refreshes usage).
///
/// This is the SAME provider the worker's pre-loader guard uses (sc-19707), so catalog/preflight
/// and the actual load can never disagree about which entries are valid: an entry that is still
/// materializing, torn, unverifiable, or in a shape the runtime cannot serve is not a local
/// candidate on either side of the boundary.
///
/// The agreement is about the *judgement*, not the cost. The scan validates on paths and sizes;
/// the content re-hash lives at the lease boundary inside the store (sc-19712 F-3). Both sides
/// still read the same provider and reach the same verdict for every case a user can reach — a
/// bundle whose bytes were altered after publication is refused when the lease is taken, and the
/// caller falls back to the source tier, which is the same outcome the old cost bought.
pub(crate) fn local_resolved_artifacts(state: &AppState) -> Vec<ResolvedModelArtifact> {
    if !state.settings.resolved_cache.enabled {
        return Vec::new();
    }
    // Rejections are the worker guard's to report: it is the layer that emits the runtime's
    // model-source observability, and the catalog would otherwise re-announce the same entry on
    // every listing.
    sceneworks_core::model_artifacts::resolved_cache::ResolvedCacheStore::valid_local_artifacts(
        &state.settings.data_dir,
    )
    .artifacts
}

/// The one availability judgement for a manifest entry on this host: exact selected closure
/// (host platform, requested variant) through the shared resolver. Sync + blocking FS.
pub(crate) fn availability_for_entry(
    data_dir: &Path,
    entry: &Value,
    requested_variant: Option<&str>,
    local_artifacts: &[ResolvedModelArtifact],
) -> ModelResolution {
    let configured_library = sceneworks_core::hf_home::model_source_library(data_dir)
        .root()
        .to_path_buf();
    let selected =
        selected_requirements_for_model(entry, std::env::consts::OS, requested_variant, data_dir);
    resolve_model_availability(
        data_dir,
        &configured_library,
        &selected.requirements,
        selected.receipt_backed,
        local_artifacts,
    )
}

/// What a local copy of this entry could ever cover on this host, through the same shared
/// selection the availability judgement uses (sc-19712 F-5). `None` for an entry with no external
/// requirement closure at all — an imported or zero-download model is not served through the
/// resolved cache in the first place, so "how much can it cache" has no answer to give, and a
/// reassuring `full` would be an invention.
pub(crate) fn cache_eligibility_for_entry(
    data_dir: &Path,
    entry: &Value,
    requested_variant: Option<&str>,
) -> Option<LocalCacheEligibility> {
    let selected =
        selected_requirements_for_model(entry, std::env::consts::OS, requested_variant, data_dir);
    if selected.requirements.is_empty() {
        return None;
    }
    Some(
        sceneworks_core::model_artifacts::artifact_selection::local_cache_eligibility_for_model(
            entry,
            std::env::consts::OS,
            requested_variant,
            data_dir,
        ),
    )
}

/// Re-judge the externally sourced rows of a (possibly cached) catalog snapshot against the LIVE
/// library state. The snapshot is rebuilt only when its inputs change, but a drive can disconnect
/// or reconnect between rebuilds — the catalog must show the transition immediately.
///
/// This is a READ path, so it is deliberately cheap and write-free: the durable binding is loaded
/// once (shared lock) and its physical identity probed ONCE — never a per-row closure validation,
/// never an exclusive lock, and never a binding/ledger write, so an unreachable network volume
/// cannot stall catalog reads on per-file canonicalization. Only the binary disconnect/reconnect
/// transition flips here (the two states whose stamping already proved install evidence); full
/// closure validation stays where it has authority — snapshot builds, submission preflight, and
/// the worker's pre-loader guard.
pub(crate) async fn refresh_live_external_availability(
    data_dir: &Path,
    models: &mut Vec<Value>,
) -> Result<(), ApiError> {
    let needs_refresh = models.iter().any(|model| {
        model
            .get("modelResolution")
            .is_some_and(|value| !value.is_null())
    });
    if !needs_refresh {
        return Ok(());
    }
    let data_dir = data_dir.to_path_buf();
    let input = std::mem::take(models);
    *models = tokio::task::spawn_blocking(move || {
        refresh_live_external_availability_blocking(&data_dir, input)
    })
    .await
    .map_err(|error| {
        ApiError::internal(format!("external availability probe failed: {error}"))
    })??;
    Ok(())
}

fn refresh_live_external_availability_blocking(
    data_dir: &Path,
    mut models: Vec<Value>,
) -> Result<Vec<Value>, ApiError> {
    use sceneworks_core::model_artifacts::external_library::{
        probe_binding, ExternalLibraryBindingStore, ExternalLibraryProbeStatus,
    };

    let Ok(store) = ExternalLibraryBindingStore::new(data_dir) else {
        return Ok(models);
    };
    let Ok(Some(binding)) = store.load() else {
        // No durable binding: nothing external was ever bound, so there is no live transition to
        // reflect and nothing to probe.
        return Ok(models);
    };
    // ONE physical-identity probe per refresh (read-only). Every stamped row that references the
    // bound library flips on this single answer.
    let library_available = probe_binding(&binding.configured_path, &binding).status
        == ExternalLibraryProbeStatus::Available;
    for model in &mut models {
        let Some(resolution_value) = model
            .get("modelResolution")
            .filter(|value| !value.is_null())
        else {
            continue;
        };
        let Ok(resolution) = serde_json::from_value::<ModelResolution>(resolution_value.clone())
        else {
            continue;
        };
        // Only the two states whose durable evidence is a live question refresh here: an
        // external-ready row can disconnect and an unavailable row can reconnect between
        // snapshot rebuilds. Both proved install evidence when they were stamped.
        if !matches!(
            resolution.availability,
            ModelAvailability::ExternalReady | ModelAvailability::InstalledExternalUnavailable
        ) || resolution.requirements.is_empty()
            || resolution.configured_library_path != binding.configured_path
        {
            continue;
        }
        let live = if library_available {
            ModelResolution::external_ready(
                resolution.configured_library_path.clone(),
                binding.clone(),
                resolution.requirements.clone(),
            )
            .unwrap_or(resolution)
        } else {
            ModelResolution::unavailable(
                resolution.configured_library_path.clone(),
                Some(binding.clone()),
                resolution.requirements.clone(),
            )
            // Present-but-mismatched vs disconnected drives a different prompt (sc-19709), and the
            // catalog READ path has to make the same distinction the resolver does.
            .with_library_present(resolution.configured_library_path.is_dir())
        };
        if let Some(object) = model.as_object_mut() {
            object.insert(
                "modelAvailability".to_owned(),
                serde_json::to_value(&live.availability).map_err(|error| {
                    ApiError::internal(format!("serialize live model availability: {error}"))
                })?,
            );
            object.insert(
                "modelResolution".to_owned(),
                serde_json::to_value(&live).map_err(|error| {
                    ApiError::internal(format!("serialize live model resolution: {error}"))
                })?,
            );
        }
    }
    Ok(models)
}

/// Submission preflight over every carried model entry: reject with the typed 503 only when a
/// model's durable install identity proves it lives on an unavailable external library.
async fn preflight_payload_model_sources(
    state: &AppState,
    job_type: &JobType,
    payload: &JsonObject,
) -> Result<(), ApiError> {
    let local_utility_selection = matches!(
        job_type,
        JobType::DatasetAnalysis | JobType::TrainingCaption
    )
    .then(|| payload.get("modelNameOrPath").and_then(Value::as_str))
    .flatten()
    .filter(|selection| !selection.trim().is_empty());
    // Each carrier is judged at the tier its job was admitted with (the same selection the
    // portable binding freezes: a training base's plan tier, a prompt expansion's `peTier`, else
    // the request's explicit tier), not one request-wide tier.
    let (_, options) = crate::portable_admission::route_option_facts(job_type, payload)?;
    let typed_variant =
        options.requested_runtime_variant(payload.get("variant").and_then(Value::as_str));
    let entries = payload_model_slots(payload)
        .into_iter()
        .map(|(slot, entry)| {
            let model_id = entry.get("id").and_then(Value::as_str).unwrap_or_default();
            let variant = if matches!(job_type, JobType::LoraTrain | JobType::ControlTraining)
                || (*job_type == JobType::PromptRefine && slot == "modelManifestEntry")
            {
                sceneworks_core::model_artifacts::artifact_selection::admitted_runtime_variant(
                    job_type, payload, &slot, model_id,
                )
                .unwrap_or_else(|_| typed_variant.clone())
            } else {
                typed_variant.clone()
            };
            (entry, variant)
        })
        .filter(|(entry, _)| {
            entry
                .get("downloads")
                .and_then(Value::as_array)
                .is_some_and(|downloads| !downloads.is_empty())
        })
        .map(|(entry, variant)| {
            let mut entry = entry.clone();
            if let Some(selection) = local_utility_selection.filter(|_| {
                payload.get("modelManifestEntries").and_then(Value::as_array)
                    .and_then(|entries| entries.first()) == Some(&entry)
            }) {
                let publisher_selected = !app_managed_utility_path_exists(&state.settings.data_dir, selection)
                    && entry.get("downloads").and_then(Value::as_array)
                    .is_some_and(|downloads| downloads.iter().any(|download| {
                        !sceneworks_core::model_artifacts::artifact_selection::is_co_requisite_download(download)
                            && download.get("repo").and_then(Value::as_str) == Some(selection)
                    }));
                if !publisher_selected {
                    if let Some(downloads) = entry.get_mut("downloads").and_then(Value::as_array_mut) {
                        downloads.retain(sceneworks_core::model_artifacts::artifact_selection::is_co_requisite_download);
                    }
                    if let Some(object) = entry.as_object_mut() {
                        object.remove("modelAvailability");
                        object.remove("modelResolution");
                    }
                }
            }
            (entry, variant)
        })
        .filter(|(entry, _)| entry.get("downloads").and_then(Value::as_array).is_some_and(|downloads| !downloads.is_empty()))
        .collect::<Vec<_>>();
    if entries.is_empty() {
        return Ok(());
    }
    let data_dir = state.settings.data_dir.clone();
    let local_artifacts = local_resolved_artifacts(state);
    tokio::task::spawn_blocking(move || {
        for (entry, variant) in &entries {
            let resolution =
                availability_for_entry(&data_dir, entry, variant.as_deref(), &local_artifacts);
            if resolution.availability == ModelAvailability::InstalledExternalUnavailable {
                let model_id = entry
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("<unknown>");
                let model_name = entry.get("name").and_then(Value::as_str).map(str::to_owned);
                let context = ExternalLibraryUnavailableContext::from_resolution(
                    model_id,
                    model_name,
                    &resolution,
                );
                return Err(ApiError::external_model_library_unavailable(
                    format!(
                        "Model '{model_id}' is installed on an external model library that is \
                         currently unavailable. Reconnect the configured library and retry; the \
                         installation itself is preserved."
                    ),
                    &context,
                ));
            }
        }
        Ok(())
    })
    .await
    .map_err(|error| ApiError::internal(format!("model source preflight failed: {error}")))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use sceneworks_core::model_artifacts::artifact_selection::selected_model_artifact_closure;
    use sceneworks_core::model_artifacts::external_library::{
        ExternalArtifactRequirement, ExternalLibraryBindingStore,
    };
    use serde_json::json;
    use std::path::PathBuf;

    const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

    #[test]
    fn repository_shaped_local_utility_path_is_still_a_local_selection() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(temp.path().join("different/tree")).unwrap();
        assert!(looks_like_huggingface_repository("different/tree"));
        assert!(app_managed_utility_path_exists(
            temp.path(),
            "different/tree"
        ));
        assert!(!app_managed_utility_path_exists(
            temp.path(),
            "different/absent"
        ));
    }

    #[test]
    fn fixed_runtime_sources_discard_same_id_client_carriers_before_catalog_resolution() {
        let mut payload = json!({
            "modelManifestEntry": {"id": "sam3_person_segment", "downloads": [{"repo": "client/primary"}]},
            "modelManifestEntries": [
                {"id": "sam3_person_segment", "downloads": [{"repo": "client/array"}]},
                {"id": "unrelated_model", "downloads": [{"repo": "client/other"}]}
            ]
        })
        .as_object()
        .unwrap()
        .clone();
        discard_client_fixed_source_carriers(&mut payload, &["sam3_person_segment"]);
        assert!(!payload.contains_key("modelManifestEntry"));
        assert_eq!(
            payload["modelManifestEntries"],
            json!([{"id": "unrelated_model", "downloads": [{"repo": "client/other"}]}])
        );
    }

    #[test]
    fn uncataloged_ltx_conversion_carries_pinned_gemma_into_selected_closure() {
        let payload = json!({ "converter": "ltx_video" })
            .as_object()
            .unwrap()
            .clone();
        let entry = uncataloged_conversion_entry("owner/custom-eros", &payload).unwrap();
        let selected = selected_model_artifact_closure(&entry, "macos", None);
        let downloads = selected["downloads"].as_array().unwrap();
        assert_eq!(downloads.len(), 2);
        assert_eq!(downloads[0]["repo"], "owner/custom-eros");
        assert_eq!(downloads[0]["coRequisite"], Value::Null);
        assert_eq!(downloads[1]["repo"], "SceneWorks/ltx-2.3-mlx");
        assert_eq!(downloads[1]["coRequisite"], true);
        assert_eq!(
            downloads[1]["revision"],
            "254989c3ca7ee691187647f350b112c0c448789d"
        );
        assert_eq!(downloads[1]["files"], json!(["gemma/*"]));

        let other = json!({ "converter": "flux2_dev_quant" })
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(
            uncataloged_conversion_entry("owner/custom-eros", &other).unwrap()["downloads"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
    }

    /// The catalog READ path must reflect disconnect/reconnect from ONE binding probe and must be
    /// write-free: no binding or validated-closure ledger byte may change on a catalog GET.
    #[test]
    fn live_refresh_flips_on_one_probe_and_never_writes_on_the_read_path() {
        let temp = tempfile::tempdir().unwrap();
        let data = temp.path().join("data");
        let library = temp.path().join("external-hf");
        let snapshot = library
            .join("models--owner--model")
            .join("snapshots")
            .join(REVISION);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("model.safetensors"), b"weights").unwrap();
        let requirement = ExternalArtifactRequirement {
            repository: "owner/model".to_owned(),
            revision: Some(REVISION.to_owned()),
            variant: "default".to_owned(),
            files: vec![PathBuf::from("model.safetensors")],
            is_primary: true,
        };
        let store = ExternalLibraryBindingStore::new(&data).unwrap();
        let (binding, _) = store
            .bind_or_probe_validated(&library, std::slice::from_ref(&requirement))
            .unwrap();
        let stamped =
            ModelResolution::external_ready(library.clone(), binding, vec![requirement]).unwrap();
        let row = json!({ "id": "m", "modelResolution": stamped });

        let ledger_files = || {
            let models = data.join("models");
            [
                ".sceneworks-external-library-state.json",
                ".sceneworks-external-library-closures.json",
            ]
            .map(|name| std::fs::read(models.join(name)).unwrap())
        };
        let before = ledger_files();

        // Disconnect: the single probe flips the row to the typed unavailable state.
        std::fs::rename(&library, temp.path().join("detached")).unwrap();
        let offline =
            refresh_live_external_availability_blocking(&data, vec![row.clone()]).unwrap();
        assert_eq!(
            offline[0]["modelAvailability"],
            json!("installed_external_unavailable")
        );

        // Reconnect: the same probe flips it back to ready under the original binding.
        std::fs::rename(temp.path().join("detached"), &library).unwrap();
        let online = refresh_live_external_availability_blocking(&data, vec![row]).unwrap();
        assert_eq!(online[0]["modelAvailability"], json!("external_ready"));

        // Write-free: both durable ledgers are byte-identical after the two refreshes.
        assert_eq!(ledger_files(), before);
    }

    /// Rows with no external stamping (missing/incomplete/local/no resolution) pass through the
    /// live refresh untouched — a read must never invent availability.
    #[test]
    fn live_refresh_leaves_unstamped_and_non_external_rows_untouched() {
        let temp = tempfile::tempdir().unwrap();
        let data = temp.path().join("data");
        std::fs::create_dir_all(&data).unwrap();
        let rows = vec![
            json!({ "id": "plain" }),
            json!({ "id": "null-resolution", "modelResolution": Value::Null }),
        ];
        let refreshed = refresh_live_external_availability_blocking(&data, rows.clone()).unwrap();
        assert_eq!(refreshed, rows);
    }

    #[test]
    fn kandinsky_imagesr_binds_standalone_and_inline_model_source() {
        let standalone = json!({
            "engine": "kandinsky-imagesr",
            "factor": 2,
            "creativity": 4,
            "sourceAssetId": "asset-1",
        });
        assert_eq!(
            fixed_runtime_model_ids(&JobType::ImageUpscale, standalone.as_object().unwrap()),
            vec!["kandinsky_imagesr_2"]
        );

        let inline_enabled = json!({
            "model": "z_image_turbo",
            "upscale": {
                "enabled": true,
                "engine": "kandinsky-imagesr",
                "factor": 4,
                "creativity": 5,
            }
        });
        assert_eq!(
            fixed_runtime_model_ids(&JobType::ImageGenerate, inline_enabled.as_object().unwrap()),
            vec!["kandinsky_imagesr_2"]
        );
        assert_eq!(
            fixed_runtime_model_ids(&JobType::ImageEdit, inline_enabled.as_object().unwrap()),
            vec!["kandinsky_imagesr_2"]
        );

        let inline_disabled = json!({
            "model": "z_image_turbo",
            "upscale": {
                "enabled": false,
                "engine": "kandinsky-imagesr",
                "factor": 2,
            }
        });
        assert!(fixed_runtime_model_ids(
            &JobType::ImageGenerate,
            inline_disabled.as_object().unwrap()
        )
        .is_empty());
    }
}
