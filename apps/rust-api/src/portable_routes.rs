//! Portable admission routes follow the same request predicates as worker claim.

use sceneworks_core::contracts::{JobType, JsonObject};
use sceneworks_core::jobs_store::{
    native_route_claims_request_resolved, CANDLE_NATIVE_CONVERTERS, NATIVE_CONVERTERS,
    NON_GPU_JOB_TYPES,
};
use sceneworks_core::model_artifacts::ArtifactMemberRole;
use sceneworks_core::resolved_options::{RouteField, RouteOptionFacts};
use serde_json::Value;

use crate::ApiError;

#[derive(Clone, Debug)]
pub(crate) enum SelectedSourceLocation {
    ManifestDownload(Value),
    LocalPath(String),
    /// Server-resolved Image Studio choice. The opaque UI id is host-path based; the
    /// portable member is keyed by the selected bytes and rebound on the worker.
    SelectedTextEncoder {
        path: String,
        source_kind: String,
    },
    /// Admission resolves the request-selected repository HEAD to an immutable revision.
    DynamicHfRepo(String),
    /// A server-shipped mutable ref is resolved to a commit before the route is frozen.
    DynamicHfRef {
        repo: &'static str,
        reference: &'static str,
        files: &'static [&'static str],
    },
    /// Request-selected repository files are frozen to a commit at admission.
    DynamicHfFiles {
        repo: String,
        reference: String,
        files: Vec<String>,
    },
    /// Admission freezes one worker-advertised FLUX.2 tier's borrowed dense
    /// subtrees. Custom repositories may have different bytes in other tiers.
    ConversionBorrow {
        repo: String,
        preferred_subdir: Option<String>,
    },
    /// An operator Gemma override wins when a registered worker advertises it; otherwise
    /// admission binds the exact selected LTX bundle's pinned sibling Gemma download.
    OperatorOverrideOrManifest {
        source_id: &'static str,
        default: Value,
    },
    PreferredWorkerClaim {
        preferred_id: &'static str,
        fallback_id: &'static str,
    },
    /// A worker-advertised exact digest closure, never an unpinned API download.
    OperatorCachedRepo(&'static str),
}

#[derive(Clone, Debug)]
pub(crate) struct SelectedRouteSource {
    pub model_slot: String,
    pub component_id: String,
    pub role: ArtifactMemberRole,
    pub source: SelectedSourceLocation,
    pub selected_tier: Option<String>,
}

fn push_operator_source(rows: &mut Vec<SelectedRouteSource>, slot: &str, source_id: &'static str) {
    rows.push(SelectedRouteSource {
        model_slot: slot.to_owned(),
        component_id: source_id.to_owned(),
        role: ArtifactMemberRole::OptionalComponent,
        source: SelectedSourceLocation::OperatorCachedRepo(source_id),
        selected_tier: None,
    });
}

fn push_builtin_training_source(
    rows: &mut Vec<SelectedRouteSource>,
    slot: &str,
    catalog: &[Value],
    catalog_id: &str,
    component_id: &str,
) -> Result<(), String> {
    let entry = catalog
        .iter()
        .find(|entry| entry.get("id").and_then(Value::as_str) == Some(catalog_id))
        .ok_or_else(|| format!("training source {catalog_id} lacks catalog entry"))?;
    let download = entry
        .get("downloads")
        .and_then(Value::as_array)
        .and_then(|rows| rows.first())
        .ok_or_else(|| format!("training source {catalog_id} lacks pinned download"))?;
    rows.push(SelectedRouteSource {
        model_slot: slot.to_owned(),
        component_id: component_id.to_owned(),
        role: ArtifactMemberRole::RequiredComponent,
        source: SelectedSourceLocation::ManifestDownload(download.clone()),
        selected_tier: None,
    });
    Ok(())
}

/// Source additions opened by a route but omitted from its always-required model closure.
/// A missing selected declaration is an admission refusal, never an implicit worker download.
#[cfg(test)]
pub(crate) fn selected_route_source_rows(
    job_type: &JobType,
    payload: &JsonObject,
    entries: &[(String, &Value)],
    backend: &str,
    platform: &str,
) -> Result<Vec<SelectedRouteSource>, String> {
    let options = RouteOptionFacts::from_payload_syntax(payload);
    selected_route_source_rows_resolved(job_type, payload, entries, backend, platform, &options)
}

fn valid_text(field: &RouteField<String>) -> Option<&str> {
    match field {
        RouteField::Valid(value) => Some(value.as_str()),
        _ => None,
    }
}

fn is_true(field: &RouteField<bool>) -> bool {
    matches!(field, RouteField::Valid(true))
}

pub(crate) fn selected_route_source_rows_resolved(
    job_type: &JobType,
    payload: &JsonObject,
    entries: &[(String, &Value)],
    backend: &str,
    platform: &str,
    options: &RouteOptionFacts,
) -> Result<Vec<SelectedRouteSource>, String> {
    let mut rows = Vec::new();
    if *job_type == JobType::ModelConvert {
        let slot = entries
            .first()
            .map(|(slot, _)| slot.clone())
            .ok_or("conversion lacks a model source carrier")?;
        match payload.get("converter").and_then(Value::as_str) {
            Some("flux2_klein_diffusers") => {
                let repo = payload
                    .get("baseRepo")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                    .ok_or("FLUX.2 conversion lacks baseRepo")?;
                rows.push(SelectedRouteSource {
                    model_slot: slot,
                    component_id: "flux2_convert_base".to_owned(),
                    role: ArtifactMemberRole::RequiredComponent,
                    source: SelectedSourceLocation::ConversionBorrow {
                        repo: repo.to_owned(),
                        preferred_subdir: payload
                            .get("baseSubdir")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                    },
                    selected_tier: None,
                });
            }
            Some("ltx_video") => {
                let repo = payload
                    .get("baseRepo")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                    .ok_or("LTX conversion lacks baseRepo")?;
                let file = payload
                    .get("upscalerFile")
                    .and_then(Value::as_str)
                    .unwrap_or("ltx-2.3-spatial-upscaler-x2-1.1.safetensors");
                rows.push(SelectedRouteSource {
                    model_slot: slot,
                    component_id: "ltx_convert_upscaler".to_owned(),
                    role: ArtifactMemberRole::RequiredComponent,
                    source: SelectedSourceLocation::DynamicHfFiles {
                        repo: repo.to_owned(),
                        reference: "main".to_owned(),
                        files: vec![file.to_owned()],
                    },
                    selected_tier: None,
                });
            }
            _ => {}
        }
    }
    if matches!(
        job_type,
        JobType::ImageGenerate | JobType::ImageEdit | JobType::ImageDetail
    ) {
        if let Some(selected_id) =
            valid_text(&options.text_encoder_model).filter(|id| *id != "default")
        {
            let (slot, entry) = entries
                .iter()
                .find(|(slot, _)| slot == "modelManifestEntry")
                .ok_or("selected text encoder has no model carrier")?;
            let resolution = entry
                .get("resolvedTextEncoder")
                .ok_or("selected text encoder has no server resolution")?;
            if resolution.get("selectionId").and_then(Value::as_str) != Some(selected_id) {
                return Err("selected text encoder differs from server resolution".to_owned());
            }
            let path = resolution
                .get("path")
                .and_then(Value::as_str)
                .filter(|path| !path.is_empty())
                .ok_or("selected text encoder has no resolved path")?;
            let source_kind = resolution
                .get("sourceKind")
                .and_then(Value::as_str)
                .filter(|kind| matches!(*kind, "file" | "directory"))
                .ok_or("selected text encoder has no resolved source kind")?;
            rows.push(SelectedRouteSource {
                model_slot: slot.clone(),
                component_id: "selected_text_encoder".to_owned(),
                role: ArtifactMemberRole::OptionalComponent,
                source: SelectedSourceLocation::SelectedTextEncoder {
                    path: path.to_owned(),
                    source_kind: source_kind.to_owned(),
                },
                selected_tier: None,
            });
        }
    }
    let has_reference = payload
        .get("referenceAssetId")
        .and_then(Value::as_str)
        .is_some_and(|id| !id.trim().is_empty());
    let character_reference =
        payload.get("mode").and_then(Value::as_str) == Some("character_image") && has_reference;
    if matches!(job_type, JobType::LoraTrain | JobType::ControlTraining) {
        let plan: sceneworks_core::training::TrainingPlan = serde_json::from_value(
            payload
                .get("plan")
                .cloned()
                .ok_or("training job lacks resolved plan")?,
        )
        .map_err(|error| format!("invalid resolved training plan: {error}"))?;
        let training_slot = entries
            .iter()
            .find(|(_, entry)| {
                entry.get("id").and_then(Value::as_str) == Some(plan.target.base_model.as_str())
            })
            .map(|(slot, _)| slot.as_str())
            .unwrap_or("");
        let trainer_id = sceneworks_core::training_engine::engine_trainer_id_for(
            &plan.target.kernel,
            &plan.target.base_model,
        )
        .ok_or_else(|| {
            format!(
                "no native trainer for {} / {}",
                plan.target.kernel, plan.target.base_model
            )
        })?;
        let aux_models =
            sceneworks_core::portable_sources::selected_training_aux_models(&plan, trainer_id)?;
        use sceneworks_core::training::ltx_clip::{
            requests_audio_encoder, AUDIO_ENCODER_COMPONENT,
        };
        if plan.target.base_model == "ltx_2_5" && requests_audio_encoder(payload) {
            let (_, entry) = entries
                .iter()
                .find(|(slot, _)| slot == training_slot)
                .ok_or("LTX-2.5 clip preparation lacks its training model carrier")?;
            let download = entry["downloads"]
                .as_array()
                .and_then(|downloads| {
                    downloads
                        .iter()
                        .find(|row| row["componentId"].as_str() == Some(AUDIO_ENCODER_COMPONENT))
                })
                .ok_or("Install or update LTX-2.5 Q4 in Models to prepare a saved clip dataset")?;
            rows.push(SelectedRouteSource {
                model_slot: training_slot.to_owned(),
                component_id: AUDIO_ENCODER_COMPONENT.to_owned(),
                role: ArtifactMemberRole::RequiredComponent,
                source: SelectedSourceLocation::ManifestDownload(download.clone()),
                selected_tier: Some("q4".to_owned()),
            });
        }
        if sceneworks_core::training::moss_training_preview_dmd(
            &plan.config,
            &plan.target.base_model,
        )? {
            let (_, entry) = entries
                .iter()
                .find(|(slot, _)| slot == training_slot)
                .ok_or("MOSS preview package lacks its training model carrier")?;
            for download in sceneworks_core::model_usage_policy::conditional_component_downloads(
                entry,
                "moss_dmd_unmerged_bf16",
            )
            .map_err(|error| error.to_string())?
            {
                let component_id = download
                    .get("componentId")
                    .and_then(Value::as_str)
                    .ok_or("MOSS DMD download lacks componentId")?;
                rows.push(SelectedRouteSource {
                    model_slot: training_slot.to_owned(),
                    component_id: component_id.to_owned(),
                    role: ArtifactMemberRole::OptionalComponent,
                    source: SelectedSourceLocation::ManifestDownload(download),
                    selected_tier: None,
                });
            }
        }
        if !aux_models.is_empty() {
            if training_slot.is_empty() {
                return Err("training auxiliaries lack a captured base entry".to_owned());
            }
            let manifest =
                sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc")
                    .map_err(str::to_owned)?;
            let catalog = manifest
                .get("models")
                .and_then(Value::as_array)
                .ok_or("builtin model catalog lacks models")?;
            let mut selected_ids = std::collections::BTreeSet::new();
            for model in aux_models {
                if !selected_ids.insert(model.id) {
                    continue;
                }
                let entry = catalog
                    .iter()
                    .find(|entry| entry.get("id").and_then(Value::as_str) == Some(model.id))
                    .ok_or_else(|| {
                        format!("training auxiliary {} lacks a catalog entry", model.id)
                    })?;
                let download = entry
                    .get("downloads")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .find(|download| {
                        download.get("repo").and_then(Value::as_str) == Some(model.repo)
                            && download.get("revision").and_then(Value::as_str)
                                == Some(model.revision)
                    })
                    .ok_or_else(|| {
                        format!("training auxiliary {} lacks pinned download", model.id)
                    })?;
                rows.push(SelectedRouteSource {
                    model_slot: training_slot.to_owned(),
                    component_id: model.id.to_owned(),
                    role: ArtifactMemberRole::RequiredComponent,
                    source: SelectedSourceLocation::ManifestDownload(download.clone()),
                    selected_tier: None,
                });
            }
        }
        if matches!(
            plan.target.base_model.as_str(),
            "iris_3b_depth" | "iris_3b_restore"
        ) {
            if training_slot.is_empty() {
                return Err("Iris task training lacks a captured task entry".to_owned());
            }
            let manifest =
                sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc")
                    .map_err(str::to_owned)?;
            let catalog = manifest
                .get("models")
                .and_then(Value::as_array)
                .ok_or("builtin model catalog lacks models")?;
            if plan.target.base_model == "iris_3b_depth" {
                if sceneworks_core::training::iris::depth::depth_init(&plan.config)
                    .map_err(|error| error.to_string())?
                    == sceneworks_core::training::iris::depth::DEPTH_INIT_PARENT
                {
                    push_builtin_training_source(
                        &mut rows,
                        training_slot,
                        catalog,
                        "iris_3b",
                        "iris_parent_backbone",
                    )?;
                    rows.push(SelectedRouteSource {
                        model_slot: training_slot.to_owned(),
                        component_id: "iris_depth_parent".to_owned(),
                        role: ArtifactMemberRole::RequiredComponent,
                        source: SelectedSourceLocation::PreferredWorkerClaim {
                            preferred_id: "iris_depth_export",
                            fallback_id: "iris_generation_text_encoder",
                        },
                        selected_tier: None,
                    });
                }
            } else {
                for (catalog_id, _) in
                    sceneworks_core::training::iris::restore::RESTORE_TRAINING_RESOURCE_MODELS
                {
                    push_builtin_training_source(
                        &mut rows,
                        training_slot,
                        catalog,
                        catalog_id,
                        catalog_id,
                    )?;
                }
                if sceneworks_core::training::iris::restore::restore_options(&plan.config)
                    .map_err(|error| error.to_string())?
                    .get("init")
                    .and_then(Value::as_str)
                    == Some("parent")
                {
                    push_builtin_training_source(
                        &mut rows,
                        training_slot,
                        catalog,
                        "iris_3b",
                        "iris_parent_backbone",
                    )?;
                }
            }
        }
        let trainer_components = sceneworks_core::portable_sources::trainer_required_component_ids(
            &plan.target.base_model,
            backend,
        );
        if !trainer_components.is_empty() {
            let base_entry = entries
                .iter()
                .find(|(slot, _)| slot == training_slot)
                .map(|(_, entry)| *entry)
                .ok_or("trainer components lack a captured base entry")?;
            let downloads = base_entry
                .get("downloads")
                .and_then(Value::as_array)
                .ok_or("trainer base lacks component downloads")?;
            for component_id in trainer_components {
                let candidates: Vec<&Value> = downloads
                    .iter()
                    .filter(|download| {
                        download.get("coRequisite").and_then(Value::as_bool) == Some(true)
                            && download.get("componentId").and_then(Value::as_str)
                                == Some(component_id)
                            && download.get("required").and_then(Value::as_str) != Some("soft")
                    })
                    .collect();
                let selected = if candidates.len() == 1 {
                    candidates[0]
                } else {
                    candidates
                        .iter()
                        .copied()
                        .find(|download| {
                            download
                                .get("variant")
                                .and_then(Value::as_str)
                                .is_some_and(|variant| variant.eq_ignore_ascii_case("bf16"))
                        })
                        .ok_or_else(|| {
                            format!(
                                "trainer component {component_id} has no unambiguous bf16 source"
                            )
                        })?
                };
                rows.push(SelectedRouteSource {
                    model_slot: training_slot.to_owned(),
                    component_id: (*component_id).to_owned(),
                    role: ArtifactMemberRole::RequiredComponent,
                    source: SelectedSourceLocation::ManifestDownload(selected.clone()),
                    selected_tier: Some("bf16".to_owned()),
                });
            }
        }
        if plan.target.base_model == "ltx_2_3" {
            if training_slot.is_empty() {
                return Err("LTX training base lacks a captured manifest entry".to_owned());
            }
            let base_entry = entries
                .iter()
                .find(|(slot, _)| slot == training_slot)
                .map(|(_, entry)| *entry)
                .expect("slot was selected from entries");
            let gemma = base_entry
                .get("downloads")
                .and_then(Value::as_array)
                .and_then(|downloads| {
                    downloads.iter().find(|download| {
                        download.get("repo").and_then(Value::as_str)
                            == Some("SceneWorks/ltx-2.3-mlx")
                            && download.get("files").and_then(Value::as_array).is_some_and(
                                |files| files.iter().any(|file| file.as_str() == Some("gemma/*")),
                            )
                    })
                })
                .ok_or("LTX training base lacks pinned sibling Gemma declaration")?;
            rows.push(SelectedRouteSource {
                model_slot: training_slot.to_owned(),
                component_id: "ltx_training_text_encoder".to_owned(),
                role: ArtifactMemberRole::RequiredComponent,
                source: SelectedSourceLocation::OperatorOverrideOrManifest {
                    source_id: "ltx_training_gemma_override",
                    default: gemma.clone(),
                },
                selected_tier: None,
            });
        }
        if sceneworks_core::training::iris::is_iris_training_kernel(&plan.target.kernel) {
            let options = sceneworks_core::training::iris::iris_options(&plan.config)
                .map_err(|error| error.to_string())?;
            if sceneworks_core::training::iris::curricula::iris_repa_enabled(&options) {
                if training_slot.is_empty() {
                    return Err(
                        "Iris REPA training base lacks a captured manifest entry".to_owned()
                    );
                }
                let manifest =
                    sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc")
                        .map_err(str::to_owned)?;
                let teacher = manifest.get("models").and_then(Value::as_array)
                    .and_then(|models| models.iter().find(|entry| entry.get("id").and_then(Value::as_str) == Some(sceneworks_core::training::iris::curricula::IRIS_REPA_TEACHER_MODEL_ID)))
                    .and_then(|entry| entry.get("downloads")).and_then(Value::as_array)
                    .and_then(|downloads| downloads.first())
                    .ok_or("missing pinned Iris REPA teacher declaration")?;
                rows.push(SelectedRouteSource {
                    model_slot: training_slot.to_owned(),
                    component_id: "repa_teacher".to_owned(),
                    role: ArtifactMemberRole::OptionalComponent,
                    source: SelectedSourceLocation::ManifestDownload(teacher.clone()),
                    selected_tier: None,
                });
            }
        }
    }
    // `advanced.decoder` selects a component of the OWNING generation-model carrier, never of
    // every auxiliary entry riding the same job. The enqueue gate
    // (`validate_selected_decoder_for_manifest`) already judged the selection against the same
    // server-owned `modelManifestEntry`; an auxiliary carrier attached by
    // `ensure_runtime_model_sources` (e.g. an Iris upscale task) carries no decoder of its own,
    // so the previous per-entry capture made such an auxiliary fail the whole route with
    // "cannot use decoder" and the all-carrier predicate below refused it as unavailable.
    if matches!(job_type, JobType::ImageGenerate | JobType::ImageEdit) {
        if let Some(decoder) =
            valid_text(&options.decoder).filter(|value| !value.is_empty() && *value != "native")
        {
            let (slot, entry) = owning_decoder_carrier(entries)
                .ok_or("selected decoder has no owning generation-model carrier")?;
            let id = entry
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("selected model");
            let option = entry
                .pointer(&format!("/decoders/byBackend/{backend}"))
                .and_then(Value::as_array)
                .and_then(|options| {
                    options
                        .iter()
                        .find(|option| option.get("id").and_then(Value::as_str) == Some(decoder))
                })
                .ok_or_else(|| format!("{id} cannot use decoder {decoder} on {backend}"))?;
            let component = option
                .get("componentId")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("decoder {decoder} has no component"))?;
            let download = ["downloads", "conditionalComponents"]
                .into_iter()
                .filter_map(|field| entry.get(field).and_then(Value::as_array))
                .flatten()
                .find(|row| row.get("componentId").and_then(Value::as_str) == Some(component))
                .ok_or_else(|| format!("{id} lacks selected component {component}"))?;
            rows.push(SelectedRouteSource {
                model_slot: slot.to_owned(),
                component_id: component.to_owned(),
                role: ArtifactMemberRole::OptionalComponent,
                source: SelectedSourceLocation::ManifestDownload(download.clone()),
                selected_tier: None,
            });
        }
    }
    for (slot, entry) in entries {
        let id = entry
            .get("id")
            .and_then(Value::as_str)
            .ok_or("model entry lacks id")?;
        if !sceneworks_core::model_artifacts::artifact_selection::has_required_model_downloads_for_os(entry, platform)
        {
            if let Some(base) =
                sceneworks_core::model_artifacts::artifact_selection::selected_resident_base_closure(
                    entry, platform,
                )
            {
                for (index, download) in sceneworks_core::model_artifacts::artifact_selection::resident_base_component_downloads(&base).into_iter().enumerate() {
                    rows.push(SelectedRouteSource {
                        model_slot: slot.clone(),
                        component_id: format!("resident_base/downloads/{index}"),
                        role: ArtifactMemberRole::RequiredComponent,
                        source: SelectedSourceLocation::ManifestDownload(download),
                        selected_tier: Some("bf16".to_owned()),
                    });
                }
            }
        }
        if id == "instantid_face_stack"
            && matches!(
                job_type,
                JobType::KpsExtract
                    | JobType::DatasetFaceAnalysis
                    | JobType::FaceLikenessCompare
                    | JobType::CatalogAnalysis
            )
        {
            let download = entry
                .get("downloads")
                .and_then(Value::as_array)
                .and_then(|rows| rows.first())
                .ok_or("face stack lacks pinned download")?;
            rows.push(SelectedRouteSource {
                model_slot: slot.clone(),
                component_id: "utility_face_stack".to_owned(),
                role: ArtifactMemberRole::OptionalComponent,
                source: SelectedSourceLocation::ManifestDownload(download.clone()),
                selected_tier: None,
            });
        }
        if id == "instantid_realvisxl" {
            push_operator_source(&mut rows, slot, "instantid_mlx");
            push_operator_source(&mut rows, slot, "instantid_controlnet");
            if is_true(&options.poses_any_object) {
                push_operator_source(&mut rows, slot, "instantid_openpose");
            }
        }
        if id == "pulid_flux_dev" {
            for source_id in [
                "pulid_adapter",
                "pulid_eva",
                "pulid_bisenet",
                "pulid_scrfd",
                "pulid_arcface",
            ] {
                push_operator_source(&mut rows, slot, source_id);
            }
        }
        if id == "kolors"
            && has_reference
            && (backend == "mlx" || !is_true(&options.poses_any_object))
        {
            rows.push(SelectedRouteSource {
                model_slot: slot.clone(),
                component_id: "kolors_ip_adapter".to_owned(),
                role: ArtifactMemberRole::OptionalComponent,
                source: SelectedSourceLocation::DynamicHfRef {
                    repo: "Kwai-Kolors/Kolors-IP-Adapter-Plus",
                    reference: "refs/pr/4",
                    files: &[
                        "ip_adapter_plus_general.safetensors",
                        "image_encoder/config.json",
                        "image_encoder/model.safetensors",
                    ],
                },
                selected_tier: None,
            });
        }
        if sceneworks_core::portable_sources::pid_backbone_for(id).is_some()
            && (id != "kolors" || (backend == "candle" && is_true(&options.poses_any_object)))
            && (id != "pulid_flux_dev" || backend == "candle")
            && is_true(&options.use_pid)
            && payload.get("model").and_then(Value::as_str) == Some(id)
        {
            let backbone =
                sceneworks_core::portable_sources::pid_backbone_for(id).expect("checked");
            let manifest =
                sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc")
                    .map_err(str::to_owned)?;
            let utility = manifest
                .get("models")
                .and_then(Value::as_array)
                .and_then(|models| {
                    models.iter().find(|model| {
                        model.get("id").and_then(Value::as_str) == Some(&format!("pid_{backbone}"))
                    })
                })
                .ok_or_else(|| format!("missing PiD {backbone} utility declaration"))?;
            let downloads = utility
                .get("downloads")
                .and_then(Value::as_array)
                .ok_or("PiD utility has no downloads")?;
            let checkpoint = downloads.first().ok_or("PiD utility has no checkpoint")?;
            let gemma = downloads.get(1).ok_or("PiD utility has no Gemma")?;
            let checkpoint_override = match &options.pid_checkpoint {
                RouteField::Valid(config) => Some(config),
                _ => None,
            };
            let checkpoint_source = if let Some(config) = checkpoint_override {
                let authored_repo =
                    valid_text(&config.repo).filter(|value| !value.trim().is_empty());
                let authored_file = valid_text(&config.filename);
                if let Some(file) = authored_file {
                    if file.is_empty()
                        || file == "."
                        || file == ".."
                        || file.contains(['/', '\\'])
                        || !file.ends_with(".safetensors")
                    {
                        return Err(
                            "PiD checkpoint filename must be a plain safetensors name".to_owned()
                        );
                    }
                }
                if let Some(repo) = authored_repo {
                    SelectedSourceLocation::DynamicHfFiles {
                        repo: repo.to_owned(),
                        reference: "main".to_owned(),
                        files: vec![authored_file.unwrap_or("*").to_owned()],
                    }
                } else if let Some(file) = authored_file {
                    let mut pinned = checkpoint.clone();
                    pinned["files"] = serde_json::json!([file]);
                    SelectedSourceLocation::ManifestDownload(pinned)
                } else {
                    SelectedSourceLocation::ManifestDownload(checkpoint.clone())
                }
            } else {
                SelectedSourceLocation::ManifestDownload(checkpoint.clone())
            };
            let gemma_source = if let Some(repo) =
                valid_text(&options.pid_gemma).filter(|value| !value.trim().is_empty())
            {
                SelectedSourceLocation::DynamicHfFiles {
                    repo: repo.to_owned(),
                    reference: "main".to_owned(),
                    files: vec!["*".to_owned()],
                }
            } else {
                SelectedSourceLocation::ManifestDownload(gemma.clone())
            };
            for (component_id, source) in [
                ("pid_checkpoint", checkpoint_source),
                ("pid_gemma", gemma_source),
            ] {
                rows.push(SelectedRouteSource {
                    model_slot: slot.clone(),
                    component_id: component_id.to_owned(),
                    role: ArtifactMemberRole::OptionalComponent,
                    source,
                    selected_tier: None,
                });
            }
        }
        let add_component = |rows: &mut Vec<SelectedRouteSource>,
                             component_id: &str,
                             role: ArtifactMemberRole|
         -> Result<(), String> {
            let download = ["downloads", "conditionalComponents"]
                .into_iter()
                .filter_map(|field| entry.get(field).and_then(Value::as_array))
                .flatten()
                .find(|row| row.get("componentId").and_then(Value::as_str) == Some(component_id))
                .ok_or_else(|| format!("{id} lacks selected component {component_id}"))?;
            rows.push(SelectedRouteSource {
                model_slot: slot.clone(),
                component_id: component_id.to_owned(),
                role,
                source: SelectedSourceLocation::ManifestDownload(download.clone()),
                selected_tier: None,
            });
            Ok(())
        };
        if matches!(job_type, JobType::ImageGenerate | JobType::ImageEdit) {
            if slot == "modelManifestEntry" && id.starts_with("moss_image") {
                for download in entry
                    .get("downloads")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let Some(component_id) = download
                        .get("componentId")
                        .and_then(Value::as_str)
                        .filter(|id| sceneworks_core::moss_image::is_bound_component_id(id))
                    else {
                        continue;
                    };
                    rows.push(SelectedRouteSource {
                        model_slot: slot.clone(),
                        component_id: component_id.to_owned(),
                        role: ArtifactMemberRole::OptionalComponent,
                        source: SelectedSourceLocation::ManifestDownload(download.clone()),
                        selected_tier: None,
                    });
                }
            }
            if character_reference && matches!(id, "flux_dev" | "flux_schnell") {
                push_operator_source(&mut rows, slot, "flux_ip_adapter");
                push_operator_source(&mut rows, slot, "flux_ip_encoder");
            }
            if character_reference
                && matches!(
                    id,
                    "sdxl" | "realvisxl" | "illustrious_xl_v1" | "illustrious_xl_v2"
                )
            {
                push_operator_source(&mut rows, slot, "sdxl_ip_adapter");
                push_operator_source(&mut rows, slot, "sdxl_ip_encoder");
            }
            if matches!(id, "flux3_klein" | "flux3_klein_base") && is_true(&options.enhance_prompt)
            {
                add_component(
                    &mut rows,
                    "prompt_upsampler",
                    ArtifactMemberRole::OptionalComponent,
                )?;
            }
            if id != "instantid_realvisxl"
                && slot == "modelManifestEntry"
                && matches!(options.poses, RouteField::Valid(count) if count > 0)
            {
                let (source, tier) = if !matches!(options.control_weights, RouteField::Absent) {
                    let control = match &options.control_weights {
                        RouteField::Valid(control) => Some(control),
                        _ => None,
                    };
                    if let Some(path) = control.and_then(|control| control.path.valid()) {
                        (SelectedSourceLocation::LocalPath(path.to_owned()), None)
                    } else {
                        let repo = control
                            .and_then(|control| control.repo.valid())
                            .ok_or("control override lacks repo")?;
                        let file = control
                            .and_then(|control| control.filename.valid())
                            .ok_or("control override lacks filename")?;
                        let revision = control
                            .and_then(|control| control.revision.valid())
                            .ok_or("control override lacks revision")?;
                        (
                            SelectedSourceLocation::ManifestDownload(
                                serde_json::json!({"provider":"huggingface","repo":repo,"revision":revision,"files":[file]}),
                            ),
                            None,
                        )
                    }
                } else if let Some(weight) =
                    sceneworks_core::control_weights::default_control_weight_for_request_resolved(
                        id,
                        entry,
                        backend,
                        matches!(options.poses, RouteField::Valid(count) if count > 0),
                        payload
                            .get("mode")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                        match &options.mlx_quantize {
                            RouteField::Valid(bits) => Some(*bits),
                            _ => None,
                        },
                    )
                {
                    let tier = (id == "qwen_image").then(|| {
                        sceneworks_core::control_weights::selected_qwen_control_tier_resolved(
                            match &options.mlx_quantize {
                                RouteField::Valid(bits) => Some(*bits),
                                _ => None,
                            },
                        )
                        .to_owned()
                    });
                    (
                        SelectedSourceLocation::ManifestDownload(
                            serde_json::json!({"provider":"huggingface","repo":weight.repo,"revision":weight.revision,"files":[weight.file]}),
                        ),
                        tier,
                    )
                } else {
                    return Err(format!("{id} has poses but no bound strict-control source"));
                };
                rows.push(SelectedRouteSource {
                    model_slot: slot.clone(),
                    component_id: "strict_control".to_owned(),
                    role: ArtifactMemberRole::Control,
                    source,
                    selected_tier: tier,
                });
                if sceneworks_core::portable_sources::strict_control_requires_depth_estimator_resolved(
                    &options.auxiliary_selection(),
                ) {
                    push_operator_source(&mut rows, slot, "depth_anything_v2_small");
                }
            }
        }
        if *job_type == JobType::ImageDetail && slot == "modelManifestEntry" {
            let custom_repo = valid_text(&options.tile_control_net_repo).filter(|repo| {
                !repo.trim().is_empty() && *repo != "xinsir/controlnet-tile-sdxl-1.0"
            });
            if let Some(repo) = custom_repo {
                if backend != "mlx" {
                    return Err("custom Detail tile ControlNet is supported only on MLX".to_owned());
                }
                rows.push(SelectedRouteSource {
                    model_slot: slot.clone(),
                    component_id: "sdxl_detail_tile_control".to_owned(),
                    role: ArtifactMemberRole::Control,
                    source: SelectedSourceLocation::DynamicHfRepo(repo.to_owned()),
                    selected_tier: None,
                });
            } else {
                push_operator_source(&mut rows, slot, "sdxl_detail_tile_control");
            }
        }
        if payload.get("editMode").and_then(Value::as_str) == Some("cover")
            && id.starts_with("acestep")
        {
            add_component(
                &mut rows,
                "sft_cover",
                ArtifactMemberRole::OptionalComponent,
            )?;
        }
        if matches!(id, "minimax_h3" | "minimax_h3_ref") && is_true(&options.veda_enabled) {
            add_component(
                &mut rows,
                "veda_predictor",
                ArtifactMemberRole::OptionalComponent,
            )?;
        }
        if id.starts_with("ltx")
            && backend == "mlx"
            && (is_true(&options.use_uncensored_enhancer)
                || valid_text(&options.text_encoder_model) == Some("ltx_amoral_gemma_3_12b"))
        {
            rows.push(SelectedRouteSource {
                model_slot: slot.clone(),
                component_id: "ltx_amoral_gemma_3_12b".to_owned(),
                role: ArtifactMemberRole::OptionalComponent,
                source: SelectedSourceLocation::OperatorCachedRepo("ltx_amoral_gemma_3_12b"),
                selected_tier: None,
            });
        }
    }
    Ok(rows)
}

/// Backend and platform pairs whose full source closure must be frozen at admission. The
/// worker claim still applies the requested GPU id and capability filters; this set never
/// invents a route merely because the catalog advertises some other request shape.
#[cfg(test)]
pub(crate) fn eligible_portable_routes(
    job_type: &JobType,
    payload: &JsonObject,
    entries: &[(String, &Value)],
    requested_gpu: &str,
    data_dir: &std::path::Path,
) -> Result<Vec<(String, String)>, ApiError> {
    let options = RouteOptionFacts::from_payload_syntax(payload);
    eligible_portable_routes_resolved(
        job_type,
        payload,
        entries,
        requested_gpu,
        data_dir,
        &options,
    )
}

pub(crate) fn eligible_portable_routes_resolved(
    job_type: &JobType,
    payload: &JsonObject,
    entries: &[(String, &Value)],
    requested_gpu: &str,
    data_dir: &std::path::Path,
    options: &RouteOptionFacts,
) -> Result<Vec<(String, String)>, ApiError> {
    if entries.is_empty() {
        return Ok(Vec::new());
    }
    if *job_type == JobType::ModelConvert {
        if !matches!(requested_gpu, "auto" | "cpu") {
            return Err(ApiError::bad_request(
                "Model conversion is claimed by a CPU utility worker; requestedGpu must be auto or cpu",
            ));
        }
        let converter = payload
            .get("converter")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !NATIVE_CONVERTERS.contains(&converter) {
            return Err(ApiError::bad_request(
                "Model conversion has no native converter for the selected source",
            ));
        }
        if !native_route_claims_request_resolved("cpu", job_type, payload, options)
            .map_err(ApiError::internal)?
        {
            return Err(ApiError::bad_request(
                "No CPU utility worker route can claim this conversion request",
            ));
        }
        // The utility worker reports backend `cpu` at claim even when its in-process converter
        // uses MLX or Candle. Only the two Candle-native converters run off macOS.
        let platforms: &[&str] = if CANDLE_NATIVE_CONVERTERS.contains(&converter) {
            &["macos", "linux", "windows"]
        } else {
            &["macos"]
        };
        let routes = platforms
            .iter()
            .filter(|platform| {
                entries.iter().all(|(_, entry)| {
                    entry
                        .get("downloads")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .any(|download| {
                            download
                                .get("platforms")
                                .and_then(Value::as_array)
                                .is_none_or(|allowed| {
                                    allowed
                                        .iter()
                                        .any(|value| value.as_str() == Some(*platform))
                                })
                        })
                })
            })
            .map(|platform| ("cpu".to_owned(), (*platform).to_owned()))
            .collect::<Vec<_>>();
        if routes.is_empty() {
            return Err(ApiError::bad_request(
                "No native conversion route can claim the selected source",
            ));
        }
        return Ok(routes);
    }
    if *job_type == JobType::ImageAiAnalysis {
        return Ok(vec![("cpu".to_owned(), std::env::consts::OS.to_owned())]);
    }
    if NON_GPU_JOB_TYPES.contains(&job_type.as_str()) {
        return Ok(["macos", "linux", "windows"]
            .into_iter()
            .map(|platform| ("cpu".to_owned(), platform.to_owned()))
            .collect());
    }
    if requested_gpu.eq_ignore_ascii_case("cpu") {
        return Err(ApiError::bad_request(
            "GPU model work cannot be assigned to the CPU utility worker",
        ));
    }
    let mut routes = Vec::new();
    // The MLX worker registers the literal gpu id `mlx`. Every explicit non-CPU id other
    // than that names a CUDA/Candle worker (including `0`, `cuda:0`, and operator ids).
    // An unknown id may still wait in the queue, but it cannot authorize the other backend.
    let explicit_backend = match requested_gpu {
        "auto" => None,
        "mlx" => Some("mlx"),
        _ => Some("candle"),
    };
    for (backend, platforms) in [
        ("mlx", &["macos"][..]),
        ("candle", &["linux", "windows"][..]),
    ] {
        if explicit_backend.is_some_and(|selected| selected != backend) {
            continue;
        }
        if backend == "candle"
            && *job_type == JobType::ImageDetail
            && valid_text(&options.tile_control_net_repo).is_some_and(|repo| {
                !repo.trim().is_empty() && repo != "xinsir/controlnet-tile-sdxl-1.0"
            })
        {
            continue;
        }
        let claims = native_route_claims_request_resolved(backend, job_type, payload, options)
            .map_err(ApiError::internal)?;
        if !claims {
            continue;
        }
        routes.extend(
            platforms
                .iter()
                .filter(|platform| {
                    entries_support_route(job_type, payload, entries, backend, platform, data_dir)
                        && selected_decoder_available_on_route_resolved(
                            job_type, entries, backend, options,
                        )
                })
                .map(|platform| (backend.to_owned(), (*platform).to_owned())),
        );
    }
    if routes.is_empty() {
        return Err(ApiError::bad_request(
            "No native route can claim this model request and complete source closure",
        ));
    }
    Ok(routes)
}

/// The carrier slot that owns `advanced.decoder` compatibility and source capture: the selected
/// generation model itself (`modelManifestEntry`, injected by the typed image route), never an
/// auxiliary carrier riding the same job — one added by `ensure_runtime_model_sources` (e.g. an
/// Iris upscale task) advertises no generation decoder. A decoder selection with no owning
/// carrier cannot be proven compatible, so both the route predicate and source capture fail
/// closed on the missing slot instead of surveying unrelated entries.
fn owning_decoder_carrier<'a>(entries: &'a [(String, &'a Value)]) -> Option<(&'a str, &'a Value)> {
    entries
        .iter()
        .find(|(slot, _)| slot == "modelManifestEntry")
        .map(|(slot, entry)| (slot.as_str(), *entry))
}

#[cfg(test)]
fn selected_decoder_available_on_route(
    job_type: &JobType,
    payload: &JsonObject,
    entries: &[(String, &Value)],
    backend: &str,
) -> bool {
    let options = RouteOptionFacts::from_payload_syntax(payload);
    selected_decoder_available_on_route_resolved(job_type, entries, backend, &options)
}

fn selected_decoder_available_on_route_resolved(
    job_type: &JobType,
    entries: &[(String, &Value)],
    backend: &str,
    options: &RouteOptionFacts,
) -> bool {
    if !matches!(job_type, JobType::ImageGenerate | JobType::ImageEdit) {
        return true;
    }
    let Some(decoder) =
        valid_text(&options.decoder).filter(|decoder| !decoder.is_empty() && *decoder != "native")
    else {
        return true;
    };
    // Decoder compatibility is a property of the owning generation-model carrier alone. The
    // previous all-carrier predicate made every auxiliary carrier advertise the generation
    // model's decoder, refusing routes whose auxiliaries legitimately carry none of their own.
    owning_decoder_carrier(entries).is_some_and(|(_, entry)| {
        let component = entry
            .pointer(&format!("/decoders/byBackend/{backend}"))
            .and_then(Value::as_array)
            .and_then(|options| {
                options
                    .iter()
                    .find(|option| option.get("id").and_then(Value::as_str) == Some(decoder))
            })
            .and_then(|option| option.get("componentId"))
            .and_then(Value::as_str);
        component.is_some_and(|component| {
            ["downloads", "conditionalComponents"]
                .into_iter()
                .filter_map(|field| entry.get(field).and_then(Value::as_array))
                .flatten()
                .any(|row| row.get("componentId").and_then(Value::as_str) == Some(component))
        })
    })
}

fn is_soft_co_requisite(download: &Value) -> bool {
    download.get("coRequisite").and_then(Value::as_bool) == Some(true)
        && download.get("required").and_then(Value::as_str) == Some("soft")
}

fn entries_support_route(
    job_type: &JobType,
    payload: &JsonObject,
    entries: &[(String, &Value)],
    backend: &str,
    platform: &str,
    data_dir: &std::path::Path,
) -> bool {
    entries.iter().all(|(slot, entry)| {
        let Some(id) = entry.get("id").and_then(Value::as_str) else {
            return false;
        };
        if id == sceneworks_core::loop_utility::MODEL_ID {
            use sceneworks_core::loop_utility;
            let Ok(tier) = loop_utility::tier(payload.get("variant").and_then(Value::as_str))
            else {
                return false;
            };
            let source_key = match job_type {
                JobType::PromptRefine | JobType::DatasetBatchDescribe => "model",
                JobType::TrainingCaption
                    if payload.get("captioner").and_then(Value::as_str)
                        == Some(loop_utility::CAPTIONER) =>
                {
                    "modelNameOrPath"
                }
                _ => return false,
            };
            return slot == "modelManifestEntries/0"
                && payload.get(source_key).and_then(Value::as_str)
                    == Some(loop_utility::MODEL_REPO)
                && loop_utility::download(entry, platform, tier).is_some();
        }
        let downloads: Vec<&Value> = ["downloads", "conditionalComponents"]
            .into_iter()
            .filter_map(|field| entry.get(field).and_then(Value::as_array))
            .flatten()
            .collect();
        // A soft co-requisite is an OPTIONAL component — e.g. the MLX-only standalone VAE that
        // `inherit_provider_decoder_downloads` gives an imported Krea entry so its decoder picker
        // resolves the provider's pinned source. Its `platforms` say where that component applies,
        // never where the model runs. An imported entry's weights are local (`downloads: []`), so
        // counting the inherited row made it the entry's ONLY platform row and vetoed every Candle
        // route on Windows and Linux; the request then reported the MLX route's missing macOS worker.
        let platform_rows: Vec<&Value> = downloads
            .iter()
            .copied()
            .filter(|download| !is_soft_co_requisite(download))
            .collect();
        let downloads_support_platform = platform_rows.is_empty()
            || platform_rows.iter().any(|download| {
                download
                    .get("platforms")
                    .and_then(Value::as_array)
                    .is_none_or(|platforms| {
                        platforms
                            .iter()
                            .any(|value| value.as_str() == Some(platform))
                    })
            });
        if !downloads_support_platform {
            return false;
        }
        if entry.get("type").and_then(Value::as_str) == Some("utility")
            && entry.get("componentOnly").and_then(Value::as_bool) != Some(true)
            && *job_type != JobType::CatalogAnalysis
            && slot != "modelManifestEntry"
            && slot != "baseModelManifestEntry"
            // Prompt refinement resolves its selected TextLlm as the first server-owned
            // auxiliary carrier. This role is executable; other utility array entries remain
            // components and cannot authorize a route for an unrelated job.
            && !(*job_type == JobType::PromptRefine
                && slot == "modelManifestEntries/0"
                && entry.get("adapter").and_then(Value::as_str) == Some("prompt-refine"))
            // A dataset batch describe likewise carries the describer its `model` selects in that
            // first slot: the Vision Captioner or JoyCaption by a download repository, a tiered
            // describer by its own row.
            && !(*job_type == JobType::DatasetBatchDescribe
                && slot == "modelManifestEntries/0"
                && payload.get("model").is_some_and(|model| {
                    match sceneworks_core::dataset_batch_describe::tiered_describer(model.as_str())
                    {
                        Some(describer) => entry.get("id") == Some(&serde_json::json!(describer.model_id)),
                        None => downloads
                            .iter()
                            .any(|download| download.get("repo") == Some(model)),
                    }
                }))
            // Dataset captioning selects JoyCaption by its authored repository. That selected
            // executable utility is also carried in the first auxiliary slot. A LOCAL
            // selection keeps the same local-versus-repository classification source
            // resolution (`ensure_runtime_model_sources`) established: a selection that
            // exists as an app-managed directory is local even when it is repo-shaped
            // (`models/my-joycaption` has two components and differs from the publisher
            // repository), so `app_managed_utility_path_exists` accepts it exactly as
            // `model_sources` did before the entry was attached. Rejecting every repo-shaped
            // string here stranded that valid local selection with no admissible route at
            // all — "No native route can claim this model request" — before worker proof
            // could run.
            && !(*job_type == JobType::TrainingCaption
                && slot == "modelManifestEntries/0"
                && payload.get("captioner").and_then(Value::as_str) == Some("joy_caption")
                && entry.get("adapter").and_then(Value::as_str) == Some("joycaption")
                && (downloads.iter().any(|download| {
                    download.get("repo") == payload.get("modelNameOrPath")
                }) || (id == "joycaption_beta_one"
                    && payload
                        .get("modelNameOrPath")
                        .and_then(Value::as_str)
                        .is_some_and(|selection| {
                            !crate::model_sources::looks_like_huggingface_repository(selection)
                                || crate::model_sources::app_managed_utility_path_exists(
                                    data_dir,
                                    selection,
                                )
                        }))))
            // Dataset Doctor's selected CLIP embedder is likewise an executable utility in
            // the first auxiliary slot, selected by its catalog id rather than a repo string.
            && !(*job_type == JobType::DatasetAnalysis
                && slot == "modelManifestEntries/0"
                && payload.get("embedder").and_then(Value::as_str) == Some(id)
                && entry.get("adapter").and_then(Value::as_str) == Some("clip"))
            && !(*job_type != JobType::PromptRefine
                && crate::model_sources::fixed_runtime_model_ids(job_type, payload).contains(&id))
            && crate::model_sources::iris_training_task_source_id(job_type, payload) != Some(id)
            && !crate::model_sources::trained_iris_task_source(job_type, payload).is_some_and(
                |(selected, task, engine_model)| {
                    selected == id
                        && entry.get("irisTask").and_then(Value::as_str) == Some(task)
                        && entry.pointer("/trainedCheckpoint/task").and_then(Value::as_str)
                            == Some(task)
                        && entry
                            .pointer("/trainedCheckpoint/engineModel")
                            .and_then(Value::as_str)
                            == Some(engine_model)
                },
            )
        {
            return false;
        }
        if entry.get("type").and_then(Value::as_str) == Some("utility")
            && (entry.get("componentOnly").and_then(Value::as_bool) == Some(true)
                || (*job_type == JobType::CatalogAnalysis
                    && slot != "modelManifestEntry"
                    && slot != "baseModelManifestEntry"))
        {
            return !downloads.is_empty();
        }
        // A registered model's native route table is authoritative when the registry declares
        // one. Today the registry derives routes only for the native image lane: every audio,
        // video, vector and utility spec (and two bespoke image lanes) has an EMPTY table, which
        // means "routing not owned by the registry", not "no backend". The native claim predicate
        // above already decided the backend for the job, so an empty table keeps the catalog
        // support flags instead of vetoing every route.
        if let Some(spec) =
            sceneworks_core::registry::builtin_model_spec(id).filter(|spec| !spec.routes.is_empty())
        {
            return spec.routes.contains_key(backend);
        }
        let key = if backend == "mlx" {
            "macSupport"
        } else {
            "candleSupport"
        };
        entry
            .pointer(&format!("/{key}/supported"))
            .and_then(Value::as_bool)
            != Some(false)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaulted_advanced_carrier_does_not_refuse_sana() {
        let payload = serde_json::json!({
            "projectId":"p", "model":"sana_1600m", "mode":"text_to_image",
            "prompt":"a blue kite", "advanced":{}
        });
        let payload = payload.as_object().unwrap();
        let (_, options) =
            crate::portable_admission::route_option_facts(&JobType::ImageGenerate, payload)
                .unwrap();
        assert!(!options.advanced_was_authored("convRot"));
        assert!(native_route_claims_request_resolved(
            "candle",
            &JobType::ImageGenerate,
            payload,
            &options
        )
        .unwrap());

        // The shared resolver can materialize this option from model defaults.
        let mut effective = payload.clone();
        effective.insert("advanced".into(), serde_json::json!({"convRot":false}));
        let options = RouteOptionFacts::from_payload_syntax(&effective)
            .with_authored_presence(&RouteOptionFacts::from_payload_syntax(payload));
        assert!(matches!(options.conv_rot, RouteField::Valid(false)));
        assert!(!options.advanced_was_authored("convRot"));
        assert!(native_route_claims_request_resolved(
            "candle",
            &JobType::ImageGenerate,
            payload,
            &options
        )
        .unwrap());

        let mut authored = payload.clone();
        authored.insert("advanced".into(), serde_json::json!({"convRot":false}));
        let (_, options) =
            crate::portable_admission::route_option_facts(&JobType::ImageGenerate, &authored)
                .unwrap();
        assert!(options.advanced_was_authored("convRot"));
        assert!(!native_route_claims_request_resolved(
            "candle",
            &JobType::ImageGenerate,
            &authored,
            &options
        )
        .unwrap());
    }

    #[test]
    fn selected_joycaption_repository_is_a_native_caption_route_only() {
        let selected = serde_json::json!({
            "id":"joycaption_beta_one", "type":"utility", "adapter":"joycaption",
            "downloads":[{"repo":"fancyfeast/llama-joycaption-beta-one-hf-llava",
                "files":["model.safetensors"]}]
        });
        let entries = vec![("modelManifestEntries/0".to_owned(), &selected)];
        let payload = serde_json::json!({
            "captioner":"joy_caption",
            "modelNameOrPath":"fancyfeast/llama-joycaption-beta-one-hf-llava"
        })
        .as_object()
        .unwrap()
        .clone();
        let routes = eligible_portable_routes(
            &JobType::TrainingCaption,
            &payload,
            &entries,
            "auto",
            std::path::Path::new(""),
        )
        .expect("selected JoyCaption repository is executable");
        assert!(routes.contains(&("mlx".to_owned(), "macos".to_owned())));
        assert!(routes.contains(&("candle".to_owned(), "windows".to_owned())));

        let mut local = payload.clone();
        local.insert(
            "modelNameOrPath".to_owned(),
            serde_json::json!("/managed/captioner"),
        );
        let local_routes = eligible_portable_routes(
            &JobType::TrainingCaption,
            &local,
            &entries,
            "auto",
            std::path::Path::new(""),
        )
        .expect("app-managed JoyCaption selection retains the native route");
        assert!(local_routes.contains(&("mlx".to_owned(), "macos".to_owned())));

        // PR #3347 review 4527337951: a repo-shaped RELATIVE selection that exists as an
        // app-managed directory is LOCAL, exactly as `ensure_runtime_model_sources`
        // classified it before attaching this entry (`!looks_like_repo ||
        // app_managed_utility_path_exists`). The route predicate must preserve that
        // classification: rejecting every two-component string stranded the valid local
        // selection with no admissible route at all.
        let temp = tempfile::tempdir().expect("temp dir");
        std::fs::create_dir_all(temp.path().join("models/my-joycaption"))
            .expect("app-managed local dir");
        let mut repo_shaped_local = payload.clone();
        repo_shaped_local.insert(
            "modelNameOrPath".to_owned(),
            serde_json::json!("models/my-joycaption"),
        );
        let repo_shaped_routes = eligible_portable_routes(
            &JobType::TrainingCaption,
            &repo_shaped_local,
            &entries,
            "auto",
            temp.path(),
        )
        .expect("a repo-shaped app-managed local dir retains the native route");
        assert!(repo_shaped_routes.contains(&("mlx".to_owned(), "macos".to_owned())));
        assert!(repo_shaped_routes.contains(&("candle".to_owned(), "windows".to_owned())));
        // The same repo-shaped selection with NO app-managed directory behind it stays a
        // repository string, and a non-matching one still fails closed.
        let mut wrong_repo = payload.clone();
        wrong_repo.insert(
            "modelNameOrPath".to_owned(),
            serde_json::json!("other/model"),
        );
        assert!(eligible_portable_routes(
            &JobType::TrainingCaption,
            &wrong_repo,
            &entries,
            "auto",
            temp.path(),
        )
        .is_err());
        assert!(eligible_portable_routes(
            &JobType::DatasetAnalysis,
            &payload,
            &entries,
            "auto",
            std::path::Path::new(""),
        )
        .is_err());
    }

    #[test]
    fn selected_clip_embedder_is_a_native_dataset_analysis_route_only() {
        let selected = serde_json::json!({
            "id":"clip_vit_l14", "type":"utility", "adapter":"clip",
            "downloads":[{"repo":"openai/clip-vit-large-patch14",
                "files":["model.safetensors"]}]
        });
        let entries = vec![("modelManifestEntries/0".to_owned(), &selected)];
        let payload = serde_json::json!({"embedder":"clip_vit_l14"})
            .as_object()
            .unwrap()
            .clone();
        let routes = eligible_portable_routes(
            &JobType::DatasetAnalysis,
            &payload,
            &entries,
            "auto",
            std::path::Path::new(""),
        )
        .expect("selected CLIP embedder is executable");
        assert!(routes.contains(&("mlx".to_owned(), "macos".to_owned())));
        assert!(routes.contains(&("candle".to_owned(), "windows".to_owned())));
        let mut wrong = payload.clone();
        wrong.insert("embedder".to_owned(), serde_json::json!("other"));
        assert!(eligible_portable_routes(
            &JobType::DatasetAnalysis,
            &wrong,
            &entries,
            "auto",
            std::path::Path::new(""),
        )
        .is_err());
    }

    #[test]
    fn image_studio_selected_encoder_is_a_required_private_source_row() {
        let entry = serde_json::json!({
            "id":"qwen_image",
            "resolvedTextEncoder":{
                "selectionId":"text_encoder_host_choice",
                "sourceKind":"directory",
                "path":"/api-host/selected-encoder"
            }
        });
        let entries = vec![("modelManifestEntry".to_owned(), &entry)];
        let payload = serde_json::json!({
            "advanced":{"textEncoderModel":"text_encoder_host_choice"}
        })
        .as_object()
        .unwrap()
        .clone();
        let rows =
            selected_route_source_rows(&JobType::ImageGenerate, &payload, &entries, "mlx", "macos")
                .unwrap();
        assert!(rows.iter().any(|row| row.model_slot == "modelManifestEntry"
            && row.component_id == "selected_text_encoder"
            && matches!(&row.source, SelectedSourceLocation::SelectedTextEncoder { path, source_kind }
                if path == "/api-host/selected-encoder" && source_kind == "directory")));
        let mut mismatched = payload;
        mismatched.get_mut("advanced").unwrap()["textEncoderModel"] = serde_json::json!("other");
        assert!(selected_route_source_rows(
            &JobType::ImageGenerate,
            &mismatched,
            &entries,
            "mlx",
            "macos"
        )
        .is_err());
    }

    #[test]
    fn imported_checkpoint_freezes_selected_resident_base_components() {
        let entry = serde_json::json!({
            "id": "imported-checkpoint", "family": "krea_2",
            "installedPath": "/registered/imported-checkpoint.safetensors",
            "downloads": [{
                "provider": "huggingface", "repo": "SceneWorks/krea-realtime-14b-mlx",
                "coRequisite": true, "required": "soft", "platforms": ["macos"],
                "files": ["q4/vae.safetensors"],
            }]
        });
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let payload = serde_json::json!({"model":"imported-checkpoint"});
        let selected = selected_route_source_rows(
            &JobType::ImageGenerate,
            payload.as_object().unwrap(),
            &entries,
            "mlx",
            "macos",
        )
        .unwrap();
        let resident: Vec<_> = selected
            .iter()
            .filter(|row| row.component_id.starts_with("resident_base/downloads/"))
            .collect();
        assert!(!resident.is_empty(), "Krea must freeze its resident base");
        assert!(resident.iter().all(|row| {
            row.role == ArtifactMemberRole::RequiredComponent
                && row.model_slot == "modelManifestEntry"
                && row.selected_tier.as_deref() == Some("bf16")
                && matches!(&row.source, SelectedSourceLocation::ManifestDownload(download)
                    if download["repo"] == "SceneWorks/krea-2-turbo-mlx"
                        && download["revision"].as_str().is_some_and(|revision| revision.len() == 40)
                        && download["coRequisite"] == true)
        }));
        let SelectedSourceLocation::ManifestDownload(download) = &resident[0].source else {
            panic!("resident Krea source must be a manifest download");
        };
        assert_eq!(
            download["files"],
            serde_json::json!([
                "bf16/transformer/config.json",
                "bf16/text_encoder/*",
                "bf16/vae/*",
                "bf16/tokenizer/*",
                "bf16/scheduler/*",
                "bf16/model_index.json",
            ])
        );
    }

    #[test]
    fn conversion_freezes_borrowed_base_or_exact_upscaler_source() {
        let entry = serde_json::json!({"id":"model_convert:community/source","downloads":[{"provider":"huggingface","repo":"community/source"}]});
        let entries = [("modelManifestEntries/0".to_owned(), &entry)];
        let klein = serde_json::json!({
            "converter":"flux2_klein_diffusers", "sourceRepo":"community/source",
            "sourceFile":"checkpoint.safetensors", "baseRepo":"other/klein",
            "baseSubdir":"q4"
        });
        assert_eq!(
            eligible_portable_routes(
                &JobType::ModelConvert,
                klein.as_object().unwrap(),
                &entries,
                "auto",
                std::path::Path::new("")
            )
            .unwrap(),
            [
                ("cpu".to_owned(), "macos".to_owned()),
                ("cpu".to_owned(), "linux".to_owned()),
                ("cpu".to_owned(), "windows".to_owned()),
            ],
        );
        assert!(eligible_portable_routes(
            &JobType::ModelConvert,
            klein.as_object().unwrap(),
            &entries,
            "mlx",
            std::path::Path::new("")
        )
        .is_err());
        let rows = selected_route_source_rows(
            &JobType::ModelConvert,
            klein.as_object().unwrap(),
            &entries,
            "mlx",
            "macos",
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].model_slot, "modelManifestEntries/0");
        assert_eq!(rows[0].component_id, "flux2_convert_base");
        assert!(
            matches!(&rows[0].source, SelectedSourceLocation::ConversionBorrow { repo, preferred_subdir }
            if repo == "other/klein" && preferred_subdir.as_deref() == Some("q4"))
        );
        let ltx = serde_json::json!({
            "converter":"ltx_video", "sourceRepo":"community/eros",
            "sourceFile":"checkpoint.safetensors", "baseRepo":"other/ltx",
            "upscalerFile":"custom-upscaler.safetensors"
        });
        assert_eq!(
            eligible_portable_routes(
                &JobType::ModelConvert,
                ltx.as_object().unwrap(),
                &entries,
                "auto",
                std::path::Path::new("")
            )
            .unwrap(),
            [("cpu".to_owned(), "macos".to_owned())],
        );
        let rows = selected_route_source_rows(
            &JobType::ModelConvert,
            ltx.as_object().unwrap(),
            &entries,
            "mlx",
            "macos",
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].component_id, "ltx_convert_upscaler");
        assert!(
            matches!(&rows[0].source, SelectedSourceLocation::DynamicHfFiles {repo,reference,files}
            if repo == "other/ltx" && reference == "main" && files == &["custom-upscaler.safetensors"])
        );
    }
    use serde_json::json;

    #[test]
    fn face_utilities_bind_the_catalog_face_stack_download() {
        let entry = json!({"id":"instantid_face_stack","type":"utility","componentOnly":true,
            "downloads":[{"provider":"huggingface","repo":"SceneWorks/instantid-mlx",
                "revision":"bca0cacf8e5e04529bb2b326a521361b02be84fd",
                "files":["scrfd_10g.safetensors","arcface_iresnet100.safetensors"]}]});
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let payload = JsonObject::new();
        for job in [
            JobType::KpsExtract,
            JobType::DatasetFaceAnalysis,
            JobType::FaceLikenessCompare,
        ] {
            let rows =
                selected_route_source_rows(&job, &payload, &entries, "candle", "linux").unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].component_id, "utility_face_stack");
            assert!(
                matches!(&rows[0].source, SelectedSourceLocation::ManifestDownload(row) if row["repo"] == "SceneWorks/instantid-mlx")
            );
        }
    }

    #[test]
    fn instantid_pose_uses_its_own_openpose_source() {
        let entry = json!({"id":"instantid_realvisxl"});
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let payload = json!({"model":"instantid_realvisxl","advanced":{"poses":[{"id":"front"}]}});
        let rows = selected_route_source_rows(
            &JobType::ImageGenerate,
            payload.as_object().unwrap(),
            &entries,
            "candle",
            "linux",
        )
        .unwrap();
        assert!(rows
            .iter()
            .any(|row| row.component_id == "instantid_openpose"));
        assert!(!rows.iter().any(|row| row.component_id == "strict_control"));
    }

    #[test]
    fn registered_local_pose_overlay_is_selected_as_strict_control() {
        let entry = json!({"id":"krea_2_turbo"});
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let payload = json!({
            "model":"krea_2_turbo",
            "advanced":{
                "poses":[{"id":"front"}],
                "controlWeights":{
                    "overlayId":"pose-approved",
                    "_catalogAuthorized":true,
                    "path":"/api-host/pose.safetensors"
                }
            }
        });
        let rows = selected_route_source_rows(
            &JobType::ImageGenerate,
            payload.as_object().unwrap(),
            &entries,
            "mlx",
            "macos",
        )
        .unwrap();
        assert!(rows.iter().any(|row| {
            row.model_slot == "modelManifestEntry"
                && row.component_id == "strict_control"
                && row.role == ArtifactMemberRole::Control
                && matches!(&row.source, SelectedSourceLocation::LocalPath(path) if path == "/api-host/pose.safetensors")
        }));
    }

    #[test]
    fn strict_control_depth_requires_estimator_only_without_control_image() {
        let entry = json!({"id":"krea_2_turbo"});
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let auto_depth = json!({
            "model":"krea_2_turbo",
            "advanced":{
                "poses":[{"id":"front"}],
                "controlMode":"depth",
                "controlWeights":{
                    "overlayId":"depth-approved",
                    "_catalogAuthorized":true,
                    "path":"/api-host/depth.safetensors"
                }
            }
        });
        let auto_obj = auto_depth.as_object().unwrap();
        let auto_rows =
            selected_route_source_rows(&JobType::ImageGenerate, auto_obj, &entries, "mlx", "macos")
                .unwrap();
        assert!(auto_rows
            .iter()
            .any(|row| row.component_id == "depth_anything_v2_small"));
        assert!(
            sceneworks_core::portable_sources::required_portable_aux_source_ids(
                &JobType::ImageGenerate,
                auto_obj,
                &entry,
                "mlx",
            )
            .unwrap()
            .contains(&"depth_anything_v2_small".to_owned())
        );

        let user_map = json!({
            "model":"krea_2_turbo",
            "advanced":{
                "poses":[{"id":"front"}],
                "controlMode":"depth",
                "controlImage":"asset-depth-map",
                "controlWeights":{
                    "overlayId":"depth-approved",
                    "_catalogAuthorized":true,
                    "path":"/api-host/depth.safetensors"
                }
            }
        });
        let user_obj = user_map.as_object().unwrap();
        let user_rows =
            selected_route_source_rows(&JobType::ImageGenerate, user_obj, &entries, "mlx", "macos")
                .unwrap();
        assert!(!user_rows
            .iter()
            .any(|row| row.component_id == "depth_anything_v2_small"));
        assert!(
            !sceneworks_core::portable_sources::required_portable_aux_source_ids(
                &JobType::ImageGenerate,
                user_obj,
                &entry,
                "mlx",
            )
            .unwrap()
            .contains(&"depth_anything_v2_small".to_owned())
        );
    }

    #[test]
    fn kolors_selects_ip_only_for_the_reference_loader_and_pid_for_candle_pose() {
        let entry = json!({"id":"kolors"});
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let pure_reference = json!({"model":"kolors","referenceAssetId":"asset"});
        let rows = selected_route_source_rows(
            &JobType::ImageGenerate,
            pure_reference.as_object().unwrap(),
            &entries,
            "candle",
            "linux",
        )
        .unwrap();
        assert!(rows
            .iter()
            .any(|row| row.component_id == "kolors_ip_adapter"));
        let pose = json!({"model":"kolors","referenceAssetId":"asset","advanced":{"poses":[{"id":"front"}],"usePid":true}});
        let rows = selected_route_source_rows(
            &JobType::ImageGenerate,
            pose.as_object().unwrap(),
            &entries,
            "candle",
            "linux",
        )
        .unwrap();
        assert!(!rows
            .iter()
            .any(|row| row.component_id == "kolors_ip_adapter"));
        assert!(rows.iter().any(|row| row.component_id == "pid_checkpoint"));
        assert!(rows.iter().any(|row| row.component_id == "pid_gemma"));
        let legacy_pose = json!({"model":"kolors","referenceAssetId":"asset","advanced":{"poses":[{"id":"front"}],"usePid":" TrUe "}});
        let legacy_rows = selected_route_source_rows(
            &JobType::ImageGenerate,
            legacy_pose.as_object().unwrap(),
            &entries,
            "candle",
            "linux",
        )
        .unwrap();
        assert!(legacy_rows
            .iter()
            .any(|row| row.component_id == "pid_checkpoint"));
        assert!(legacy_rows
            .iter()
            .any(|row| row.component_id == "pid_gemma"));
    }

    fn routes(job_type: JobType, payload: Value, entry: Value) -> Vec<(String, String)> {
        let entry_ref = [("modelManifestEntry".to_owned(), &entry)];
        eligible_portable_routes(
            &job_type,
            payload.as_object().expect("payload object"),
            &entry_ref,
            "auto",
            std::path::Path::new(""),
        )
        .expect("routable job")
    }

    #[test]
    fn auto_image_routes_follow_both_native_claim_predicates() {
        let entry = json!({"id":"flux_schnell"});
        let actual = routes(
            JobType::ImageGenerate,
            json!({"model":"flux_schnell"}),
            entry,
        );
        assert_eq!(
            actual,
            vec![
                ("mlx".to_owned(), "macos".to_owned()),
                ("candle".to_owned(), "linux".to_owned()),
                ("candle".to_owned(), "windows".to_owned()),
            ]
        );
    }

    #[test]
    fn no_route_is_invented_for_unsupported_conditioned_request() {
        let entry = json!({"id":"chroma","type":"image"});
        let payload = json!({"model":"chroma","advanced":{"poses":[{}]}});
        let entry_ref = [("modelManifestEntry".to_owned(), &entry)];
        assert!(eligible_portable_routes(
            &JobType::ImageGenerate,
            payload.as_object().unwrap(),
            &entry_ref,
            "auto",
            std::path::Path::new("")
        )
        .is_err());
    }

    #[test]
    fn explicit_cpu_cannot_claim_generation() {
        let entry = json!({"id":"flux_schnell"});
        let entry_ref = [("modelManifestEntry".to_owned(), &entry)];
        let payload = json!({"model":"flux_schnell"});
        assert!(eligible_portable_routes(
            &JobType::ImageGenerate,
            payload.as_object().unwrap(),
            &entry_ref,
            "cpu",
            std::path::Path::new("")
        )
        .is_err());
    }

    #[test]
    fn explicit_native_gpu_limits_the_frozen_routes() {
        let entry = json!({"id":"flux_schnell"});
        let entry_ref = [("modelManifestEntry".to_owned(), &entry)];
        let payload = json!({"model":"flux_schnell"});
        let payload = payload.as_object().unwrap();
        assert_eq!(
            eligible_portable_routes(
                &JobType::ImageGenerate,
                payload,
                &entry_ref,
                "mlx",
                std::path::Path::new("")
            )
            .unwrap(),
            vec![("mlx".to_owned(), "macos".to_owned())]
        );
        assert_eq!(
            eligible_portable_routes(
                &JobType::ImageGenerate,
                payload,
                &entry_ref,
                "0",
                std::path::Path::new("")
            )
            .unwrap(),
            vec![
                ("candle".to_owned(), "linux".to_owned()),
                ("candle".to_owned(), "windows".to_owned())
            ]
        );
    }

    #[test]
    fn selected_sources_bind_default_control_tier_and_override() {
        let entry = json!({"id":"qwen_image"});
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let payload = json!({"model":"qwen_image","advanced":{"poses":[{}]}});
        let rows = selected_route_source_rows(
            &JobType::ImageGenerate,
            payload.as_object().unwrap(),
            &entries,
            "mlx",
            "macos",
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].selected_tier.as_deref(), Some("q8"));
        assert!(
            matches!(&rows[0].source, SelectedSourceLocation::ManifestDownload(value) if value["files"][0] == "q8/model.safetensors")
        );
        let payload = json!({"model":"qwen_image","advanced":{"poses":[{}],"mlxQuantize":4}});
        let rows = selected_route_source_rows(
            &JobType::ImageGenerate,
            payload.as_object().unwrap(),
            &entries,
            "mlx",
            "macos",
        )
        .unwrap();
        assert_eq!(rows[0].selected_tier.as_deref(), Some("q4"));
    }

    #[test]
    fn selected_sources_use_effective_control_tier_after_legacy_lowering() {
        let entry = json!({"id":"qwen_image"});
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let authored = json!({"model":"qwen_image","advanced":{"poses":[{}],"mlxQuantize":"4"}});
        let effective = json!({"model":"qwen_image","advanced":{"poses":[{}],"mlxQuantize":4}});
        let options = RouteOptionFacts::from_payload_syntax(effective.as_object().unwrap());
        let rows = selected_route_source_rows_resolved(
            &JobType::ImageGenerate,
            authored.as_object().unwrap(),
            &entries,
            "mlx",
            "macos",
            &options,
        )
        .unwrap();
        assert_eq!(rows[0].selected_tier.as_deref(), Some("q4"));
    }

    #[test]
    fn cover_mode_binds_soft_component_only_when_selected() {
        let entry = json!({"id":"acestep_v15_turbo","downloads":[{"componentId":"sft_cover","required":"soft","repo":"ACE-Step/acestep-v15-xl-sft-diffusers","revision":"4bf7b60a63b27144f539f980927eeb89f5f912b0","files":["transformer/*"]}]});
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let cover = json!({"editMode":"cover"});
        let plain = json!({"editMode":"inpaint"});
        assert_eq!(
            selected_route_source_rows(
                &JobType::AudioGenerate,
                cover.as_object().unwrap(),
                &entries,
                "mlx",
                "macos"
            )
            .unwrap()
            .len(),
            1
        );
        assert!(selected_route_source_rows(
            &JobType::AudioGenerate,
            plain.as_object().unwrap(),
            &entries,
            "mlx",
            "macos"
        )
        .unwrap()
        .is_empty());
    }

    #[test]
    fn selected_decoder_requires_declared_soft_donor() {
        let entry = json!({"id":"qwen_image","decoders":{"byBackend":{"mlx":[{"id":"wan_2_1_vae","componentId":"vae"}]}},"downloads":[{"componentId":"vae","required":"soft","repo":"donor/vae","revision":"0123456789012345678901234567890123456789","files":["vae.safetensors"]}]});
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let payload = json!({"advanced":{"decoder":"wan_2_1_vae"}});
        let rows = selected_route_source_rows(
            &JobType::ImageGenerate,
            payload.as_object().unwrap(),
            &entries,
            "mlx",
            "macos",
        )
        .unwrap();
        assert_eq!(rows[0].component_id, "vae");
        assert!(selected_route_source_rows(
            &JobType::ImageGenerate,
            payload.as_object().unwrap(),
            &entries,
            "candle",
            "linux"
        )
        .is_err());
    }

    #[test]
    fn auto_request_keeps_mlx_when_candle_lacks_selected_decoder() {
        let entry = json!({
            "id":"qwen_image",
            "decoders":{"byBackend":{"mlx":[{"id":"wan_2_1_vae","componentId":"vae"}]}},
            "downloads":[{"componentId":"vae","required":"soft","repo":"donor/vae",
                "revision":"0123456789012345678901234567890123456789","files":["vae.safetensors"]}]
        });
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let payload = json!({"model":"qwen_image","advanced":{"decoder":"wan_2_1_vae"}});
        let payload = payload.as_object().unwrap();
        assert_eq!(
            eligible_portable_routes(
                &JobType::ImageGenerate,
                payload,
                &entries,
                "auto",
                std::path::Path::new("")
            )
            .unwrap(),
            vec![("mlx".to_owned(), "macos".to_owned())]
        );
        assert!(eligible_portable_routes(
            &JobType::ImageGenerate,
            payload,
            &entries,
            "0",
            std::path::Path::new("")
        )
        .is_err());
        assert!(selected_route_source_rows(
            &JobType::ImageGenerate,
            payload,
            &entries,
            "mlx",
            "macos"
        )
        .is_ok());
    }

    #[test]
    fn decoder_compatibility_belongs_to_the_owning_generation_slot() {
        let entry = json!({
            "id":"qwen_image",
            "decoders":{"byBackend":{"mlx":[{"id":"wan_2_1_vae","componentId":"vae"}]}},
            "downloads":[{"componentId":"vae","required":"soft","repo":"donor/vae",
                "revision":"0123456789012345678901234567890123456789","files":["vae.safetensors"]}]
        });
        // An auxiliary carrier attached by ensure_runtime_model_sources (an Iris upscale task)
        // carries no decoder of its own and must neither veto the route nor fail source capture.
        let iris = json!({"id":"iris_3b_restore","type":"utility",
            "downloads":[{"provider":"huggingface","repo":"speridlabs/iris-3b",
                "revision":"7445443349bc9abe3c96f01ff793e2098ca012b3",
                "files":["upscaler/model.safetensors"]}]});
        let entries = vec![
            ("modelManifestEntry".to_owned(), &entry),
            ("modelManifestEntries/0".to_owned(), &iris),
        ];
        // The upscale block is what attaches the auxiliary carrier in the real seam
        // (`fixed_runtime_model_ids` names iris_3b_restore for an enabled Iris pass).
        let payload = json!({"model":"qwen_image","advanced":{"decoder":"wan_2_1_vae"},
            "upscale":{"enabled":true,"engine":"iris"}});
        let payload = payload.as_object().unwrap();
        assert_eq!(
            eligible_portable_routes(
                &JobType::ImageGenerate,
                payload,
                &entries,
                "auto",
                std::path::Path::new("")
            )
            .unwrap(),
            vec![("mlx".to_owned(), "macos".to_owned())]
        );
        let rows =
            selected_route_source_rows(&JobType::ImageGenerate, payload, &entries, "mlx", "macos")
                .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].model_slot, "modelManifestEntry");
        assert_eq!(rows[0].component_id, "vae");
        // A decoder selection with no owning generation-model carrier fails closed instead of
        // surveying unrelated auxiliary entries.
        let auxiliary_only = [("modelManifestEntries/0".to_owned(), &iris)];
        assert!(!selected_decoder_available_on_route(
            &JobType::ImageGenerate,
            payload,
            &auxiliary_only,
            "mlx",
        ));
        assert_eq!(
            selected_route_source_rows(
                &JobType::ImageGenerate,
                payload,
                &auxiliary_only,
                "mlx",
                "macos",
            )
            .unwrap_err(),
            "selected decoder has no owning generation-model carrier"
        );
    }

    #[test]
    fn auxiliary_source_rows_follow_route_specific_request_shape() {
        let flux = json!({"id":"flux_dev"});
        let entries = [("modelManifestEntry".to_owned(), &flux)];
        let character =
            json!({"model":"flux_dev","mode":"character_image","referenceAssetId":"asset"});
        let rows = selected_route_source_rows(
            &JobType::ImageGenerate,
            character.as_object().unwrap(),
            &entries,
            "mlx",
            "macos",
        )
        .unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row.component_id.as_str())
                .collect::<Vec<_>>(),
            vec!["flux_ip_adapter", "flux_ip_encoder"]
        );
        let plain = json!({"model":"flux_dev","mode":"text_to_image"});
        assert!(selected_route_source_rows(
            &JobType::ImageGenerate,
            plain.as_object().unwrap(),
            &entries,
            "mlx",
            "macos"
        )
        .unwrap()
        .is_empty());
        let detail = json!({"model":"sdxl"});
        let sdxl = json!({"id":"sdxl"});
        let entries = [("modelManifestEntry".to_owned(), &sdxl)];
        let rows = selected_route_source_rows(
            &JobType::ImageDetail,
            detail.as_object().unwrap(),
            &entries,
            "candle",
            "linux",
        )
        .unwrap();
        assert_eq!(rows[0].component_id, "sdxl_detail_tile_control");
    }

    #[test]
    fn component_only_utility_entries_are_route_neutral_but_platform_bound() {
        let entry = json!({"id":"person_detector","type":"utility","componentOnly":true,"downloads":[{"provider":"huggingface","repo":"example/person","revision":"0123456789012345678901234567890123456789","files":["model.safetensors"],"platforms":["linux"]}]});
        let entries = [("modelManifestEntries/0".to_owned(), &entry)];
        assert!(entries_support_route(
            &JobType::CatalogAnalysis,
            &JsonObject::new(),
            &entries,
            "candle",
            "linux",
            std::path::Path::new("")
        ));
        assert!(!entries_support_route(
            &JobType::CatalogAnalysis,
            &JsonObject::new(),
            &entries,
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
        let non_component = json!({"id":"unroutable_utility_source","type":"utility","downloads":[{"provider":"huggingface","repo":"example/person","revision":"0123456789012345678901234567890123456789","files":["model.safetensors"],"platforms":["linux"]}]});
        let entries = [("modelManifestEntries/0".to_owned(), &non_component)];
        assert!(entries_support_route(
            &JobType::CatalogAnalysis,
            &JsonObject::new(),
            &entries,
            "candle",
            "linux",
            std::path::Path::new("")
        ));
        assert!(!entries_support_route(
            &JobType::ImageGenerate,
            &JsonObject::new(),
            &entries,
            "candle",
            "linux",
            std::path::Path::new("")
        ));
    }

    #[test]
    fn fixed_runtime_array_utility_must_match_the_request_selected_source() {
        let fixed = Value::Object(
            sceneworks_core::builtin_manifests::builtin_model_entry("real_esrgan")
                .expect("the selected fixed source is shipped in the catalog")
                .clone(),
        );
        let foreign = json!({"id":"person_detector","type":"utility",
            "downloads":[{"provider":"huggingface","repo":"example/foreign",
                "revision":"0123456789012345678901234567890123456789",
                "files":["model.onnx"]}]});
        let default_upscale = JsonObject::new();
        assert!(entries_support_route(
            &JobType::ImageUpscale,
            &default_upscale,
            &[("modelManifestEntries/0".to_owned(), &fixed)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
        assert!(!entries_support_route(
            &JobType::ImageUpscale,
            &default_upscale,
            &[("modelManifestEntries/0".to_owned(), &foreign)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
        let seedvr2 = json!({"engine":"seedvr2"}).as_object().unwrap().clone();
        assert!(!entries_support_route(
            &JobType::ImageUpscale,
            &seedvr2,
            &[("modelManifestEntries/0".to_owned(), &fixed)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
    }

    #[test]
    fn iris_training_task_array_source_requires_the_selected_plan_role() {
        let depth = Value::Object(
            sceneworks_core::builtin_manifests::builtin_model_entry("iris_3b_depth")
                .expect("the Iris depth task export is shipped")
                .clone(),
        );
        let entry = [("modelManifestEntries/0".to_owned(), &depth)];
        let selected = json!({
            "baseModel":"iris_3b_depth",
            "plan":{"target":{"kernel":"iris_train","baseModel":"iris_3b_depth"}}
        })
        .as_object()
        .unwrap()
        .clone();
        assert!(entries_support_route(
            &JobType::LoraTrain,
            &selected,
            &entry,
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
        for rejected in [
            json!({"baseModel":"iris_3b_restore","plan":{"target":{"kernel":"iris_train","baseModel":"iris_3b_depth"}}}),
            json!({"baseModel":"iris_3b_depth","plan":{"target":{"kernel":"flux_lora","baseModel":"iris_3b_depth"}}}),
            json!({"baseModel":"iris_3b_depth","plan":{"target":{"kernel":"iris_train","baseModel":"iris_3b_restore"}}}),
        ] {
            assert!(!entries_support_route(
                &JobType::LoraTrain,
                rejected.as_object().unwrap(),
                &entry,
                "mlx",
                "macos",
                std::path::Path::new("")
            ));
        }
        let foreign = json!({"id":"person_detector","type":"utility",
            "downloads":[{"provider":"huggingface","repo":"example/foreign",
                "revision":"0123456789012345678901234567890123456789",
                "files":["model.onnx"]}]});
        assert!(!entries_support_route(
            &JobType::LoraTrain,
            &selected,
            &[("modelManifestEntries/0".to_owned(), &foreign)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
    }

    #[test]
    fn trained_iris_array_source_requires_selected_task_and_engine_identity() {
        let depth = json!({"id":"trained-depth","type":"utility","irisTask":"depth",
            "trainedCheckpoint":{"task":"depth","engineModel":"iris_3b_depth"},
            "downloads":[{"provider":"huggingface","repo":"example/depth",
                "revision":"0123456789012345678901234567890123456789",
                "files":["model.safetensors"]}]});
        let depth_request = json!({"irisModel":"trained-depth"})
            .as_object()
            .unwrap()
            .clone();
        assert!(entries_support_route(
            &JobType::ImageDepth,
            &depth_request,
            &[("modelManifestEntries/0".to_owned(), &depth)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
        let wrong_task = json!({"id":"trained-depth","type":"utility","irisTask":"restoration",
            "trainedCheckpoint":{"task":"restoration","engineModel":"iris_3b_restore"}});
        assert!(!entries_support_route(
            &JobType::ImageDepth,
            &depth_request,
            &[("modelManifestEntries/0".to_owned(), &wrong_task)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
        let foreign_request = json!({"irisModel":"other-depth"})
            .as_object()
            .unwrap()
            .clone();
        assert!(!entries_support_route(
            &JobType::ImageDepth,
            &foreign_request,
            &[("modelManifestEntries/0".to_owned(), &depth)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
        let restoration = json!({"id":"trained-restore","type":"utility",
            "irisTask":"restoration","trainedCheckpoint":{"task":"restoration",
                "engineModel":"iris_3b_restore"}});
        let restore_request = json!({"engine":"iris","irisModel":"trained-restore"})
            .as_object()
            .unwrap()
            .clone();
        assert!(entries_support_route(
            &JobType::ImageUpscale,
            &restore_request,
            &[("modelManifestEntries/0".to_owned(), &restoration)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
        let wrong_engine = json!({"engine":"real-esrgan","irisModel":"trained-restore"})
            .as_object()
            .unwrap()
            .clone();
        assert!(!entries_support_route(
            &JobType::ImageUpscale,
            &wrong_engine,
            &[("modelManifestEntries/0".to_owned(), &restoration)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
    }

    #[test]
    fn loop_quantized_utility_route_uses_logical_identity_and_platform_tier() {
        use sceneworks_core::loop_utility::{CAPTIONER, MODEL_ID, MODEL_REPO};
        let entry = json!({"id": MODEL_ID, "adapter": "prompt-refine", "type": "utility", "downloads": [{
            "provider": "huggingface", "repo": "SceneWorks/loop-test-mlx", "variant": "q4",
            "revision": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "files": ["q4/config.json"], "platforms": ["macos"]
        }]});
        let entries = [("modelManifestEntries/0".to_owned(), &entry)];
        for (job, payload) in [
            (
                JobType::PromptRefine,
                json!({"model": MODEL_REPO, "variant": "q4"}),
            ),
            (
                JobType::DatasetBatchDescribe,
                json!({"model": MODEL_REPO, "variant": "q4"}),
            ),
            (
                JobType::TrainingCaption,
                json!({
                    "modelNameOrPath": MODEL_REPO, "captioner": CAPTIONER, "variant": "q4"
                }),
            ),
        ] {
            let payload = payload.as_object().unwrap();
            assert!(
                sceneworks_core::jobs_store::native_route_claims_request("mlx", &job, payload)
                    .unwrap()
            );
            assert!(entries_support_route(
                &job,
                payload,
                &entries,
                "mlx",
                "macos",
                std::path::Path::new("")
            ));
            assert!(!entries_support_route(
                &job,
                payload,
                &entries,
                "candle",
                "linux",
                std::path::Path::new("")
            ));
            let mut wrong_tier = payload.clone();
            wrong_tier.insert("variant".to_owned(), json!("q8"));
            assert!(!entries_support_route(
                &job,
                &wrong_tier,
                &entries,
                "mlx",
                "macos",
                std::path::Path::new("")
            ));
        }
    }

    #[test]
    fn prompt_refine_array_carrier_accepts_only_the_selected_text_llm_role() {
        let download = json!({"provider":"huggingface","repo":"example/model",
            "revision":"0123456789012345678901234567890123456789","files":["model.safetensors"]});
        let selected = json!({"id":"prompt_refine_anubis_8b","type":"utility",
            "adapter":"prompt-refine","downloads":[download]});
        assert!(entries_support_route(
            &JobType::PromptRefine,
            &JsonObject::new(),
            &[("modelManifestEntries/0".to_owned(), &selected)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
        assert!(!entries_support_route(
            &JobType::PromptRefine,
            &JsonObject::new(),
            &[("modelManifestEntries/1".to_owned(), &selected)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
        assert!(!entries_support_route(
            &JobType::ImageGenerate,
            &JsonObject::new(),
            &[("modelManifestEntries/0".to_owned(), &selected)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
        let foreign = json!({"id":"person_detector","type":"utility",
            "adapter":"person-detect","downloads":[{"provider":"huggingface",
                "repo":"example/person","revision":"0123456789012345678901234567890123456789",
                "files":["model.onnx"]}]});
        assert!(!entries_support_route(
            &JobType::PromptRefine,
            &JsonObject::new(),
            &[("modelManifestEntries/0".to_owned(), &foreign)],
            "mlx",
            "macos",
            std::path::Path::new("")
        ));
    }

    #[test]
    fn catalog_analysis_binds_nonroutable_detector_sources_on_native_capability_routes() {
        let person = json!({"id":"person_detector","type":"utility","downloads":[{"provider":"huggingface","repo":"example/person","revision":"0123456789012345678901234567890123456789","files":["person.onnx"]}]});
        let pose = json!({"id":"dwpose_pose_detector","type":"utility","downloads":[{"provider":"huggingface","repo":"example/pose","revision":"0123456789012345678901234567890123456789","files":["pose.onnx"]}]});
        let face = json!({"id":"instantid_face_stack","type":"utility","componentOnly":true,"downloads":[{"provider":"huggingface","repo":"example/face","revision":"0123456789012345678901234567890123456789","files":["face.safetensors"]}]});
        let entries = [
            ("modelManifestEntries/0".to_owned(), &person),
            ("modelManifestEntries/1".to_owned(), &pose),
            ("modelManifestEntries/2".to_owned(), &face),
        ];
        let payload = json!({"catalogId":"catalog"});
        let routes = eligible_portable_routes(
            &JobType::CatalogAnalysis,
            payload.as_object().unwrap(),
            &entries,
            "auto",
            std::path::Path::new(""),
        )
        .unwrap();
        assert_eq!(routes.len(), 3);
        assert_eq!(routes[0], ("mlx".to_owned(), "macos".to_owned()));
    }

    #[test]
    fn moss_loader_components_get_stable_bound_member_ids() {
        let entry = json!({"id":"moss_image_sft","downloads":[
            {"componentId":"moss-dmd-time","provider":"huggingface","repo":"test/dmd","revision":"0123456789012345678901234567890123456789","files":["time_embedding.safetensors"]},
            {"componentId":"moss-image-edit","provider":"huggingface","repo":"test/edit","revision":"0123456789012345678901234567890123456789","files":["adapter_config.json","adapter_model.safetensors"]},
            {"componentId":"moss-prompt-enhancer-head","provider":"huggingface","repo":"test/head","revision":"0123456789012345678901234567890123456789","files":["model.safetensors-00001-of-00004.safetensors"]}
        ]});
        let entries = [("modelManifestEntry".to_owned(), &entry)];
        let payload = json!({"model":"moss_image_sft"});
        let rows = selected_route_source_rows(
            &JobType::ImageGenerate,
            payload.as_object().unwrap(),
            &entries,
            "mlx",
            "macos",
        )
        .unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row.component_id.as_str())
                .collect::<Vec<_>>(),
            vec![
                "moss-dmd-time",
                "moss-image-edit",
                "moss-prompt-enhancer-head"
            ]
        );
        assert!(rows
            .iter()
            .all(|row| matches!(row.source, SelectedSourceLocation::ManifestDownload(_))));
    }

    #[test]
    fn moss_training_previews_capture_the_complete_optional_dmd_package() {
        let mut config = sceneworks_core::training::builtin_training_targets()
            .targets
            .into_iter()
            .find(|target| target.id == "moss_image_sft_lora")
            .unwrap()
            .defaults;
        config
            .advanced
            .insert("samplePrompts".into(), json!(["subject portrait"]));
        let plan = json!({
            "schemaVersion":1,"planVersion":1,"jobId":"job",
            "target":{"targetId":"moss_image_sft_lora","kernel":"moss_image_lora","family":"moss-image","modality":"image","outputKind":"lora","baseModel":"moss_image_sft","baseModelPath":"/models/moss"},
            "dataset":{"datasetId":"dataset","datasetVersion":1,"rootPath":"/dataset","items":[]},
            "config":config,
            "output":{"loraId":"lora","outputDir":"/output","fileName":"lora.safetensors","format":"safetensors","triggerWords":[]},
            "provenance":{"datasetId":"dataset","datasetVersion":1,"targetId":"moss_image_sft_lora","baseModel":"moss_image_sft","configSnapshot":{},"outputLoraId":"lora","sourceJobId":"job","createdAt":"2026-12-01T00:00:00Z"}
        });
        let manifest =
            sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
        let entry = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == "moss_image_sft")
            .unwrap();
        let entries = [("baseModelManifestEntry".to_owned(), entry)];
        let mut payload = json!({"plan":plan});
        for sampling in [true, false] {
            payload["plan"]["config"]["advanced"]["sampleEvery"] =
                json!(if sampling { 500 } else { 0 });
            let rows = selected_route_source_rows(
                &JobType::LoraTrain,
                payload.as_object().unwrap(),
                &entries,
                "candle",
                "windows",
            )
            .unwrap();
            let dmd: std::collections::BTreeSet<_> = rows
                .iter()
                .filter(|row| row.component_id.starts_with("moss-dmd-"))
                .map(|row| row.component_id.as_str())
                .collect();
            let expected = if sampling {
                ["moss-dmd-lora", "moss-dmd-time", "moss-dmd-dataspace"]
                    .into_iter()
                    .collect()
            } else {
                std::collections::BTreeSet::new()
            };
            assert_eq!(dmd, expected);
        }
    }

    #[test]
    fn iris_depth_parent_freezes_one_preferred_conditioning_source() {
        let plan = json!({
            "schemaVersion":1,"planVersion":1,"jobId":"job",
            "target":{"targetId":"target","kernel":"iris_train","family":"iris","modality":"image","outputKind":"lora","baseModel":"iris_3b_depth","baseModelPath":"/models/iris"},
            "dataset":{"datasetId":"dataset","datasetVersion":1,"rootPath":"/dataset","items":[]},
            "config":{"rank":16,"alpha":32,"learningRate":0.0001,"steps":10,"batchSize":1,"gradientAccumulation":1,"resolution":512,"saveEvery":10,"seed":1,"optimizer":"adamw8bit","advanced":{"depthInit":"parent"}},
            "output":{"loraId":"lora","outputDir":"/output","fileName":"lora.safetensors","format":"safetensors","triggerWords":[]},
            "provenance":{"datasetId":"dataset","datasetVersion":1,"targetId":"target","baseModel":"iris_3b_depth","configSnapshot":{},"outputLoraId":"lora","sourceJobId":"job","createdAt":"2026-11-07T00:00:00Z"}
        });
        let manifest =
            sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
        let entry = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == "iris_3b_depth")
            .unwrap();
        let entries = [("baseModelManifestEntry".to_owned(), entry)];
        let payload = json!({"plan":plan.clone()});
        let rows = selected_route_source_rows(
            &JobType::LoraTrain,
            payload.as_object().unwrap(),
            &entries,
            "mlx",
            "macos",
        )
        .unwrap();
        assert!(rows
            .iter()
            .any(|row| row.component_id == "iris_parent_backbone"));
        assert!(rows
            .iter()
            .any(|row| row.component_id == "iris_depth_parent"
                && matches!(
                    row.source,
                    SelectedSourceLocation::PreferredWorkerClaim {
                        preferred_id: "iris_depth_export",
                        fallback_id: "iris_generation_text_encoder"
                    }
                )));
        let mut restore_plan = plan;
        restore_plan["target"]["baseModel"] = json!("iris_3b_restore");
        restore_plan["config"]["advanced"] = json!({"iris_restore":{"init":"parent"}});
        let restore_entry = manifest["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == "iris_3b_restore")
            .unwrap();
        let restore_entries = [("baseModelManifestEntry".to_owned(), restore_entry)];
        let restore_payload = json!({"plan":restore_plan});
        let restore_rows = selected_route_source_rows(
            &JobType::LoraTrain,
            restore_payload.as_object().unwrap(),
            &restore_entries,
            "mlx",
            "macos",
        )
        .unwrap();
        let ids: std::collections::BTreeSet<_> = restore_rows
            .iter()
            .map(|row| row.component_id.as_str())
            .collect();
        assert!(ids.contains("iris_parent_backbone"));
        for id in [
            "iris_restore_train_vgg16",
            "iris_restore_train_lpips_lin",
            "iris_restore_train_critic_trunk",
        ] {
            assert!(ids.contains(id), "{id} must be bound");
        }
    }
}
