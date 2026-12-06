//! Exact local image promotion. Preview and commit share the same inspection;
//! a changed image, caption or kept decision cannot silently change the dataset.

use super::{
    hex_sha256, materialization_response_from_dataset, ApiError, ApiJson, AppState, Catalog,
    CatalogError, CatalogProcessingLease, CatalogRecord, CatalogRegistry, MaterializationSkip,
    MaterializeCatalogResponse, MAX_MATERIALIZED_IMAGE_BYTES, MAX_MATERIALIZED_ITEMS,
};
use axum::{
    extract::{Path, State},
    http::StatusCode,
    Json,
};
use sceneworks_core::catalog_local_sources::{
    require_disjoint_catalog_paths, CatalogDirectory, CatalogEntryKind, LOCAL_IMAGE_SOURCE_KIND,
};
use sceneworks_core::hashing::sha256_bytes;
use sceneworks_core::project_store::ProjectStoreError;
use sceneworks_core::training::{
    iris::validate_item_captions, CaptionSource, TrainingDatasetStatus,
};
use sceneworks_core::training_store::{
    CaptionInput, ExternalTrainingDatasetItemInput, TrainingDatasetCreateInput,
    TrainingDatasetItemInput,
};
use sceneworks_worker::catalog_image_fetch::verify_catalog_image_bytes;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path as FsPath, PathBuf};

use crate::project_call;

const MAX_SIDECAR_BYTES: u64 = 1024 * 1024;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct MaterializeImageShortlist {
    project_id: String,
    name: String,
    fingerprint: String,
    acknowledge_omissions: bool,
    idempotency_key: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ImageShortlistPreview {
    fingerprint: String,
    rows: Vec<ImageShortlistRow>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ImageShortlistRow {
    record_id: String,
    relative_path: String,
    has_caption: bool,
    named_caption_count: usize,
    invalid_sidecars: Vec<&'static str>,
    omission: Option<&'static str>,
}

#[derive(Default, Serialize)]
struct Sidecars {
    text: String,
    named: BTreeMap<String, String>,
    invalid: Vec<&'static str>,
}

struct InspectedImageShortlist {
    preview: ImageShortlistPreview,
    items: Vec<ExternalTrainingDatasetItemInput>,
    staging: Option<tempfile::TempDir>,
    source_root: PathBuf,
}

pub(crate) async fn preview_image_shortlist(
    State(state): State<AppState>,
    Path(catalog_id): Path<String>,
) -> Result<Json<ImageShortlistPreview>, ApiError> {
    let config_dir = state.settings.config_dir.clone();
    let shortlist = tokio::task::spawn_blocking(move || inspect(config_dir, &catalog_id, None))
        .await
        .map_err(|_| ApiError::internal("Could not inspect the image shortlist"))??;
    Ok(Json(shortlist.preview))
}

pub(crate) async fn materialize_image_shortlist(
    State(state): State<AppState>,
    Path(catalog_id): Path<String>,
    ApiJson(mut request): ApiJson<MaterializeImageShortlist>,
) -> Result<(StatusCode, Json<MaterializeCatalogResponse>), ApiError> {
    request.name = request.name.trim().to_owned();
    if request.project_id.trim().is_empty()
        || request.name.is_empty()
        || request.name.chars().count() > 120
        || sceneworks_core::hashing::sha256_digest_from_hex(&request.fingerprint).is_none()
        || request.idempotency_key.trim().is_empty()
        || request.idempotency_key.chars().count() > 128
    {
        return Err(ApiError::bad_request(
            "A workspace, dataset name, current preview and retry key are required.",
        ));
    }
    let request_fingerprint = json_digest(&json!({
        "mode": "kept-local-images",
        "catalogId": &catalog_id,
        "request": &request,
    }))?;
    let attached_source = probe_attached_source(&state, &catalog_id).await?;
    let (existing, workspace) = project_call(state.clone(), {
        let project_id = request.project_id.clone();
        let key = request.idempotency_key.clone();
        move |store| {
            let workspace = PathBuf::from(store.get_project(&project_id)?.path);
            if let Some(source) = attached_source {
                validate_destination(&workspace, &source).map_err(|_| {
                    ProjectStoreError::BadRequest(destination_overlap_message().to_owned())
                })?;
            }
            let existing = store.get_catalog_materialization(&project_id, &key)?;
            Ok((existing, workspace))
        }
    })
    .await?;
    if let Some(dataset) = existing {
        return Ok((
            StatusCode::OK,
            Json(materialization_response_from_dataset(
                dataset,
                true,
                &request_fingerprint,
            )?),
        ));
    }
    let config_dir = state.settings.config_dir.clone();
    let source_catalog_id = catalog_id.clone();
    let shortlist = tokio::task::spawn_blocking(move || {
        inspect(config_dir, &source_catalog_id, Some(&workspace))
    })
    .await
    .map_err(|_| ApiError::internal("Could not prepare the image shortlist"))??;

    if shortlist.preview.fingerprint != request.fingerprint {
        return Err(shortlist_changed());
    }
    let skipped: Vec<_> = shortlist
        .preview
        .rows
        .iter()
        .filter_map(|row| {
            row.omission.map(|reason| MaterializationSkip {
                record_id: row.record_id.clone(),
                reason: reason.to_owned(),
            })
        })
        .collect();
    if !skipped.is_empty() && !request.acknowledge_omissions {
        return Err(ApiError::bad_request(
            "Confirm the listed omissions before creating the dataset.",
        ));
    }
    if shortlist.items.is_empty() {
        return Err(ApiError::bad_request(
            "There are no verified kept images to copy.",
        ));
    }
    let selected_record_ids: Vec<_> = shortlist
        .preview
        .rows
        .iter()
        .filter(|row| row.omission.is_none())
        .map(|row| &row.record_id)
        .collect();
    let extra = BTreeMap::from([(
        "catalogMaterialization".to_owned(),
        json!({
            "contractVersion": 1,
            "mode": "kept-local-images",
            "catalog": { "id": catalog_id },
            "requestFingerprint": &request_fingerprint,
            "materializationFingerprint": &shortlist.preview.fingerprint,
            "idempotencyKey": &request.idempotency_key,
            "requestedCount": shortlist.preview.rows.len(),
            "materializedCount": shortlist.items.len(),
            "selectedRecordIds": selected_record_ids,
            "skipped": skipped,
        }),
    )]);
    let create = TrainingDatasetCreateInput {
        name: request.name,
        modality: None,
        status: Some(TrainingDatasetStatus::Draft),
        character_id: None,
        items: shortlist
            .items
            .iter()
            .map(|item| item.item.clone())
            .collect(),
    };
    let (dataset, reused) = project_call(state, move |store| {
        let _staging = shortlist.staging;
        let workspace = store.get_project(&request.project_id)?;
        validate_destination(FsPath::new(&workspace.path), &shortlist.source_root)
            .map_err(|_| ProjectStoreError::BadRequest(destination_overlap_message().to_owned()))?;
        store.create_training_dataset_from_external(
            &request.project_id,
            create,
            shortlist.items,
            extra,
            &request.idempotency_key,
        )
    })
    .await?;
    let code = if reused {
        StatusCode::OK
    } else {
        StatusCode::CREATED
    };
    Ok((
        code,
        Json(materialization_response_from_dataset(
            dataset,
            reused,
            &request_fingerprint,
        )?),
    ))
}

/// Check the destination before even opening its project database. A detached
/// catalog still permits lookup of an already-published, idempotent retry.
async fn probe_attached_source(state: &AppState, id: &str) -> Result<Option<PathBuf>, ApiError> {
    let config_dir = state.settings.config_dir.clone();
    let id = id.to_owned();
    super::catalog_call(move || {
        let attached = match CatalogRegistry::new(config_dir).get(&id) {
            Ok(attached) => attached,
            Err(CatalogError::NotFound(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        Ok(Catalog::probe_source_config(FsPath::new(&attached.path))?
            .filter(|config| config.kind == LOCAL_IMAGE_SOURCE_KIND)
            .and_then(|config| config.paths.into_iter().next()))
    })
    .await
}

fn inspect(
    config_dir: PathBuf,
    catalog_id: &str,
    destination: Option<&FsPath>,
) -> Result<InspectedImageShortlist, ApiError> {
    let catalog = CatalogRegistry::new(&config_dir).open_attached(catalog_id)?;
    let _lease = CatalogProcessingLease::try_acquire(&catalog)?;
    let source = catalog
        .contract_state()?
        .source_config
        .filter(|source| source.kind == LOCAL_IMAGE_SOURCE_KIND)
        .ok_or_else(|| ApiError::bad_request("Choose a catalog backed by a local image folder."))?;
    let [root] = source.paths.as_slice() else {
        return Err(ApiError::internal(
            "The local image catalog source was invalid.",
        ));
    };
    require_disjoint_catalog_paths(catalog.root(), root)?;
    let staging = destination
        .map(|workspace| {
            validate_destination(workspace, root)
                .map_err(|_| ApiError::bad_request(destination_overlap_message()))?;
            let temporary = std::env::temp_dir();
            let staging_parent = if require_disjoint_catalog_paths(&temporary, root).is_ok() {
                &temporary
            } else {
                &config_dir
            };
            require_disjoint_catalog_paths(staging_parent, root).map_err(|_| {
                ApiError::bad_request(
                    "No staging directory is outside the read-only catalog source.",
                )
            })?;
            tempfile::tempdir_in(staging_parent)
                .map_err(|_| ApiError::internal("Could not stage the image shortlist"))
        })
        .transpose()?;
    let records = kept_records(&catalog)?;
    let source_root = root.clone();
    let root = CatalogDirectory::open(root);
    let mut sidecar_indexes = BTreeMap::new();
    let mut record_fingerprints = Vec::with_capacity(records.len());
    let mut rows = Vec::with_capacity(records.len());
    let mut items = Vec::new();
    let mut seen_hashes = BTreeSet::new();
    for record in &records {
        let Some(relative) = relative_path(record) else {
            return Err(ApiError::internal(
                "A kept record was missing its local image reference.",
            ));
        };
        let portable = FsPath::new(relative);
        let (Some(parent), Some(stem), Some(name)) = (
            portable.parent(),
            portable.file_stem().and_then(|stem| stem.to_str()),
            portable.file_name().and_then(|name| name.to_str()),
        ) else {
            return Err(ApiError::internal(
                "A kept record had an invalid local image reference.",
            ));
        };
        let mut row = ImageShortlistRow {
            record_id: record.id.clone(),
            relative_path: relative.to_owned(),
            has_caption: false,
            named_caption_count: 0,
            invalid_sidecars: Vec::new(),
            omission: None,
        };
        let mut identity = String::new();
        let mut sidecars = Sidecars::default();
        match root
            .as_ref()
            .map_err(clone_io_error)
            .and_then(|root| root.directory(parent, false))
            .and_then(|directory| {
                directory
                    .read(name, MAX_MATERIALIZED_IMAGE_BYTES as u64)
                    .map(|bytes| (directory, bytes))
            }) {
            Ok((mut directory, bytes)) => {
                identity = sha256_bytes(&bytes);
                let expected = record
                    .metadata
                    .pointer("/acquisition/contentHash")
                    .and_then(Value::as_str);
                if Some(identity.as_str()) != expected {
                    row.omission = Some("changed");
                } else if record
                    .metadata
                    .pointer("/acquisition/availability")
                    .and_then(Value::as_str)
                    != Some("available")
                {
                    row.omission = Some("unreadable");
                } else if !seen_hashes.insert(identity.clone()) {
                    row.omission = Some("duplicate_content");
                } else {
                    let index = sidecar_indexes
                        .entry(parent.to_path_buf())
                        .or_insert_with(|| index_sidecars(&mut directory).ok());
                    sidecars = read_sidecars(&directory, &stem.to_lowercase(), index.as_ref());
                    row.has_caption = !sidecars.text.is_empty();
                    row.named_caption_count = sidecars.named.len();
                    row.invalid_sidecars.clone_from(&sidecars.invalid);
                    if let Some(staging) = &staging {
                        items.push(stage_image(
                            staging.path(),
                            record,
                            relative,
                            bytes,
                            &identity,
                            &sidecars,
                            items.len() + 1,
                        )?);
                    }
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => row.omission = Some("missing"),
            Err(_) => row.omission = Some("unreadable"),
        }
        record_fingerprints.push(json_digest(&json!({
            "summary": &row,
            "sourceHash": identity,
            "captions": &sidecars,
        }))?);
        rows.push(row);
    }
    if records != kept_records(&catalog)? {
        return Err(shortlist_changed());
    }
    let fingerprint = json_digest(&json!({
        "catalogId": catalog_id,
        "records": record_fingerprints,
    }))?;
    Ok(InspectedImageShortlist {
        preview: ImageShortlistPreview { fingerprint, rows },
        items,
        staging,
        source_root,
    })
}

fn kept_records(catalog: &Catalog) -> Result<Vec<CatalogRecord>, ApiError> {
    let mut records = catalog
        .kept_records_for_materialization(MAX_MATERIALIZED_ITEMS as usize)
        .map_err(|error| match error {
            CatalogError::InvalidCatalog(detail) => ApiError::bad_request(detail),
            other => ApiError::from(other),
        })?;
    // Prefer the first relative path for a duplicate even if the original
    // folder enumeration returned records in a different order.
    records.sort_unstable_by(|left, right| {
        relative_path(left)
            .cmp(&relative_path(right))
            .then_with(|| left.id.cmp(&right.id))
    });
    Ok(records)
}

fn validate_destination(workspace: &FsPath, source: &FsPath) -> Result<(), CatalogError> {
    require_disjoint_catalog_paths(&workspace.join("training"), source)?;
    require_disjoint_catalog_paths(&workspace.join("project.db"), source)
}

fn destination_overlap_message() -> &'static str {
    "Choose a workspace whose training files and database are outside the read-only catalog source."
}

fn relative_path(record: &CatalogRecord) -> Option<&str> {
    record
        .metadata
        .pointer("/localSource/relativePath")?
        .as_str()
}

type SidecarIndex = BTreeMap<(String, &'static str), Vec<String>>;

fn index_sidecars(directory: &mut CatalogDirectory) -> io::Result<SidecarIndex> {
    let mut index = SidecarIndex::new();
    for (name, kind) in directory.entries()? {
        if kind == CatalogEntryKind::Directory {
            continue;
        }
        let Some(name) = name.to_str() else { continue };
        let path = FsPath::new(name);
        let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        let extension = match path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("txt") => "txt",
            Some("json") => "json",
            _ => continue,
        };
        index
            .entry((stem.to_lowercase(), extension))
            .or_default()
            .push(name.to_owned());
    }
    Ok(index)
}

fn read_sidecars(
    directory: &CatalogDirectory,
    stem: &str,
    index: Option<&SidecarIndex>,
) -> Sidecars {
    let Some(index) = index else {
        return Sidecars {
            invalid: vec!["txt", "json"],
            ..Default::default()
        };
    };
    let mut result = Sidecars::default();
    for extension in ["txt", "json"] {
        let Some(matches) = index.get(&(stem.to_owned(), extension)) else {
            continue;
        };
        let text = match matches.as_slice() {
            [name] => directory
                .read(name, MAX_SIDECAR_BYTES)
                .ok()
                .and_then(|data| String::from_utf8(data).ok()),
            _ => None,
        };
        match (extension, text) {
            ("txt", Some(text)) => {
                result.text = text.trim_start_matches('\u{feff}').trim().to_owned()
            }
            ("json", Some(text)) => match parse_json_sidecar(text.trim_start_matches('\u{feff}')) {
                Some((caption, named)) => {
                    if result.text.is_empty() {
                        result.text = caption;
                    }
                    result.named = named;
                }
                None => result.invalid.push(extension),
            },
            _ => result.invalid.push(extension),
        }
    }
    result
}

fn parse_json_sidecar(text: &str) -> Option<(String, BTreeMap<String, String>)> {
    let mut fields: BTreeMap<String, String> = serde_json::from_str(text).ok()?;
    if fields.is_empty() {
        return None;
    }
    let literal_caption = fields.remove("caption");
    let named = BTreeMap::from([("captions".to_owned(), json!(&fields))]);
    validate_item_captions(&named).ok()?;
    let caption = literal_caption
        .as_deref()
        .or(fields.get("text").map(String::as_str))
        .unwrap_or_default()
        .trim()
        .to_owned();
    Some((caption, fields))
}

fn stage_image(
    directory: &FsPath,
    record: &CatalogRecord,
    relative: &str,
    bytes: Vec<u8>,
    identity: &str,
    sidecars: &Sidecars,
    index: usize,
) -> Result<ExternalTrainingDatasetItemInput, ApiError> {
    let verified =
        verify_catalog_image_bytes(bytes, MAX_MATERIALIZED_IMAGE_BYTES).map_err(|_| {
            ApiError::conflict(
                "A kept image could not be verified. Rescan the catalog and preview again.",
            )
        })?;
    if verified.content_hash != identity {
        return Err(shortlist_changed());
    }
    let item_id = format!("item_{index:04}");
    let source_path = directory.join(format!("{item_id}.{}", verified.extension));
    std::fs::write(&source_path, verified.bytes)
        .map_err(|_| ApiError::internal("Could not stage a verified image."))?;
    let mut extra = BTreeMap::from([(
        "catalogSource".to_owned(),
        json!({
            "recordId": &record.id,
            "relativePath": relative,
        }),
    )]);
    if !sidecars.named.is_empty() {
        extra.insert("captions".to_owned(), json!(&sidecars.named));
    }
    Ok(ExternalTrainingDatasetItemInput {
        item: TrainingDatasetItemInput {
            id: Some(item_id),
            asset_id: None,
            path: None,
            display_name: Some(relative.to_owned()),
            caption: Some(CaptionInput {
                text: sidecars.text.clone(),
                source: Some(CaptionSource::Imported),
                trigger_words: Vec::new(),
                mode: None,
            }),
            width: Some(verified.width),
            height: Some(verified.height),
            control_image_path: None,
            references: Vec::new(),
            extra: Default::default(),
        },
        source_path,
        expected_content_hash: verified.content_hash,
        expected_width: verified.width,
        expected_height: verified.height,
        extra,
    })
}

fn clone_io_error(error: &io::Error) -> io::Error {
    io::Error::from(error.kind())
}

fn json_digest(value: &Value) -> Result<String, ApiError> {
    serde_json::to_vec(value)
        .map(|bytes| hex_sha256(&bytes))
        .map_err(|_| ApiError::internal("Could not identify the image shortlist."))
}

fn shortlist_changed() -> ApiError {
    ApiError::typed(
        StatusCode::CONFLICT,
        "The kept images or their captions changed. Refresh the preview before copying.",
        "catalog_image_shortlist_changed",
        Value::Null,
    )
}
