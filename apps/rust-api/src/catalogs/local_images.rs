//! Read-only local photo scanner for Dataset Catalogs.

use std::collections::{HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};

use image::codecs::jpeg::JpegEncoder;
use sceneworks_core::catalog_local_sources::{
    require_disjoint_catalog_paths, CatalogDirectory, CatalogEntryKind,
};
use sceneworks_core::catalog_store::{
    catalog_timestamp_now, Catalog, CatalogError, CatalogProcessingDesiredState,
    CatalogProcessingLease, CatalogProcessingProgress, CatalogProcessingState, CatalogRecord,
    CatalogRegistry, NewCatalogRecord,
};
use sceneworks_core::hashing::sha256_bytes;
use sceneworks_core::image_decode::{decode_image_bounded, ImageDecodeLimits};
use sceneworks_core::safe_path::portable_relative_path_parts;
use serde_json::{json, Value};

use super::{
    catalog_scan_blocking, reconcile_cancelled_catalog_scan, CatalogScanPlan, PreparedCatalogScan,
};

const MAX_SOURCE_IMAGE_BYTES: u64 = 32 * 1024 * 1024;
pub(super) const THUMBNAIL_DIRECTORY: &str = "thumbnails/local-images";
const THUMBNAIL_EDGE: u32 = 256;
pub(super) const THUMBNAIL_MAX_BYTES: u64 = 512 * 1024;

pub(super) async fn run_local_image_scan(
    prepared: PreparedCatalogScan,
    cancellation: tokio_util::sync::CancellationToken,
) {
    let CatalogScanPlan::LocalImages(source) = &prepared.plan else {
        return;
    };
    let source = source.clone();
    run_local_scan(prepared, source, cancellation, "images", scan).await;
}

pub(super) async fn run_local_scan<F>(
    prepared: PreparedCatalogScan,
    source: PathBuf,
    cancellation: tokio_util::sync::CancellationToken,
    media_kind: &'static str,
    scan: F,
) where
    F: FnOnce(
            &mut Catalog,
            &Path,
            &mut CatalogProcessingProgress,
            &tokio_util::sync::CancellationToken,
        ) -> Result<(), CatalogError>
        + Send
        + 'static,
{
    let config_dir = prepared.config_dir;
    let catalog_id = prepared.catalog_id;
    let path_for_scan = config_dir.clone();
    let id_for_scan = catalog_id.clone();
    let scan_cancellation = cancellation.clone();
    let result = catalog_scan_blocking(prepared.work_slots, &cancellation, move || {
        let mut catalog = CatalogRegistry::new(path_for_scan).open_attached(&id_for_scan)?;
        let _lease = CatalogProcessingLease::try_acquire(&catalog)?;
        if catalog.processing_control()?.desired_state != CatalogProcessingDesiredState::Running
            || catalog.contract_state()?.processing.state == CatalogProcessingState::Completed
        {
            return Ok::<_, CatalogError>(());
        }
        let mut progress = CatalogProcessingProgress {
            state: CatalogProcessingState::Running,
            message: Some(format!("Reading local {media_kind}")),
            ..CatalogProcessingProgress::default()
        };
        catalog.set_processing_progress(&progress)?;
        let result = scan(&mut catalog, &source, &mut progress, &scan_cancellation);
        if let Err(error) = result {
            let paused = catalog.processing_control()?.desired_state
                == CatalogProcessingDesiredState::Paused;
            progress.state = if paused {
                CatalogProcessingState::Paused
            } else {
                CatalogProcessingState::Failed
            };
            progress.message = Some(if paused {
                format!("Local {media_kind} scan paused. Resume to finish indexing the source.")
            } else if scan_cancellation.is_cancelled() {
                "Catalog processing was interrupted; restart it to continue".to_owned()
            } else {
                format!("Local {media_kind} scan failed: {error}")
            });
            progress.updated_at = catalog_timestamp_now();
            catalog.set_processing_progress(&progress)?;
        }
        Ok(())
    })
    .await;
    match result {
        Ok(Some(Ok(()))) => {}
        Ok(None) => reconcile_cancelled_catalog_scan(config_dir, catalog_id).await,
        Ok(Some(Err(error))) => {
            tracing::warn!(%catalog_id, %error, "Local catalog scanner could not start")
        }
        Err(error) => tracing::error!(%catalog_id, %error, "Local catalog scanner task failed"),
    }
}

fn scan(
    catalog: &mut Catalog,
    source: &Path,
    progress: &mut CatalogProcessingProgress,
    cancellation: &tokio_util::sync::CancellationToken,
) -> Result<(), CatalogError> {
    require_disjoint_catalog_paths(catalog.root(), source)?;
    let prior = indexed_images(catalog)?;
    let prior_by_id = prior
        .iter()
        .map(|record| (record.id.as_str(), record))
        .collect::<HashMap<_, _>>();
    let catalog_directory = CatalogDirectory::open(catalog.root())?;
    let mut thumbnails = catalog_directory.directory(Path::new(THUMBNAIL_DIRECTORY), true)?;
    let mut records = Vec::new();
    let source_root = match CatalogDirectory::open(source) {
        Ok(directory) => Some(directory),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    if let Some(root) = &source_root {
        let mut directories = vec![PathBuf::new()];
        while let Some(relative_dir) = directories.pop() {
            ensure_running(catalog, cancellation)?;
            let mut directory = root.directory(&relative_dir, false)?;
            for (name, kind) in directory.entries()? {
                if cancellation.is_cancelled() {
                    return Err(io::Error::from(io::ErrorKind::Interrupted).into());
                }
                let path = relative_dir.join(&name);
                let Some(relative) = source_relative_path(&path) else {
                    if kind == CatalogEntryKind::File && supported_image_path(&path) {
                        progress.candidate_count += 1;
                        progress.processed_count += 1;
                        progress.error_count += 1;
                    }
                    continue;
                };
                if kind == CatalogEntryKind::Directory {
                    directories.push(path);
                    continue;
                }
                if kind != CatalogEntryKind::File || !supported_image_path(&path) {
                    continue;
                }
                progress.candidate_count += 1;
                progress.processed_count += 1;
                let id = format!("local-{}", sha256_bytes(relative.as_bytes()));
                let record = index_image(
                    &directory,
                    &thumbnails,
                    &relative,
                    name.to_str().expect("validated portable path"),
                    &id,
                    prior_by_id.get(id.as_str()).copied(),
                )?;
                if record.metadata["acquisition"]["availability"] == "available" {
                    progress.accepted_count += 1;
                } else {
                    progress.error_count += 1;
                }
                records.push(record);
                if progress.processed_count.is_multiple_of(32) {
                    ensure_running(catalog, cancellation)?;
                    progress.updated_at = catalog_timestamp_now();
                    catalog.set_processing_progress(progress)?;
                }
            }
        }
    }
    ensure_running(catalog, cancellation)?;
    let present = records
        .iter()
        .map(|record| record.id.as_str())
        .collect::<HashSet<_>>();
    let missing = prior
        .iter()
        .filter(|record| !present.contains(record.id.as_str()))
        .count();
    drop(prior_by_id);
    progress.state = CatalogProcessingState::Completed;
    progress.message = Some(if source_root.is_some() {
        format!(
            "{} available, {} unreadable, {missing} missing",
            progress.accepted_count, progress.error_count
        )
    } else {
        format!("Source folder is unavailable. {missing} missing.")
    });
    progress.updated_at = catalog_timestamp_now();
    catalog.replace_local_inventory(prior, records, progress)?;
    if let Err(error) = prune_thumbnails(catalog, &mut thumbnails) {
        tracing::warn!(%error, "Could not clean old local image thumbnails");
    }
    Ok(())
}

pub(super) fn ensure_running(
    catalog: &Catalog,
    cancellation: &tokio_util::sync::CancellationToken,
) -> Result<(), CatalogError> {
    if cancellation.is_cancelled()
        || catalog.processing_control()?.desired_state == CatalogProcessingDesiredState::Paused
    {
        return Err(io::Error::from(io::ErrorKind::Interrupted).into());
    }
    Ok(())
}

fn indexed_images(catalog: &Catalog) -> Result<Vec<CatalogRecord>, CatalogError> {
    let mut offset = 0;
    let mut result = Vec::new();
    loop {
        let page = catalog.page_records(offset, 500)?;
        if page.is_empty() {
            return Ok(result);
        }
        offset += page.len() as u64;
        result.extend(page.into_iter().filter(|record| {
            record
                .metadata
                .pointer("/localSource/relativePath")
                .is_some()
        }));
    }
}

pub(super) fn source_relative_path(path: &Path) -> Option<String> {
    let relative = path
        .components()
        .map(|part| part.as_os_str().to_str())
        .collect::<Option<Vec<_>>>()?
        .join("/");
    portable_relative_path_parts(&relative).ok()?;
    Some(relative)
}

fn supported_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            ["jpg", "jpeg", "png", "webp"]
                .iter()
                .any(|format| extension.eq_ignore_ascii_case(format))
        })
}

fn index_image(
    source: &CatalogDirectory,
    thumbnails: &CatalogDirectory,
    relative: &str,
    source_name: &str,
    id: &str,
    prior: Option<&CatalogRecord>,
) -> Result<NewCatalogRecord, CatalogError> {
    let mut record = NewCatalogRecord {
        id: id.to_owned(),
        // The source relative path is deliberately not a catalog-owned file.
        image_path: format!("images/read-only/{id}"),
        thumbnail_path: None,
        embedding_path: None,
        artifact_path: None,
        metadata: json!({
            "localSource": { "relativePath": relative },
            "acquisition": { "availability": "unreadable" },
        }),
    };
    let Ok(bytes) = source.read(source_name, MAX_SOURCE_IMAGE_BYTES) else {
        return Ok(record);
    };
    let hash = sha256_bytes(&bytes);
    record.metadata["acquisition"]["contentHash"] = Value::String(hash.clone());
    let filename = format!("{hash}.jpg");
    let thumbnail_path = format!("{THUMBNAIL_DIRECTORY}/{filename}");
    if let Some(previous) = prior.filter(|previous| {
        previous
            .metadata
            .pointer("/acquisition/contentHash")
            .and_then(Value::as_str)
            == Some(hash.as_str())
            && previous.thumbnail_path.as_deref() == Some(thumbnail_path.as_str())
            && thumbnails
                .read(&filename, THUMBNAIL_MAX_BYTES)
                .is_ok_and(|bytes| {
                    bytes.starts_with(&[0xff, 0xd8]) && bytes.ends_with(&[0xff, 0xd9])
                })
    }) {
        record.metadata["acquisition"] = previous.metadata["acquisition"].clone();
        record.metadata["acquisition"]["availability"] = Value::String("available".to_owned());
        record.thumbnail_path = Some(thumbnail_path);
        return Ok(record);
    }
    let limits = ImageDecodeLimits {
        max_bytes: MAX_SOURCE_IMAGE_BYTES as usize,
        max_width: 32_768,
        max_height: 32_768,
        max_pixels: 64 * 1024 * 1024,
        max_alloc: 512 * 1024 * 1024,
        catalog_formats_only: true,
    };
    let Ok((image, _)) = decode_image_bounded(&bytes, limits) else {
        return Ok(record);
    };
    let thumb = image.thumbnail(THUMBNAIL_EDGE, THUMBNAIL_EDGE).to_rgb8();
    let mut encoded = Vec::new();
    JpegEncoder::new_with_quality(&mut encoded, 82)
        .encode_image(&thumb)
        .map_err(io::Error::other)?;
    if !thumbnails
        .read(&filename, THUMBNAIL_MAX_BYTES)
        .is_ok_and(|bytes| bytes == encoded)
    {
        match thumbnails.remove_file(&filename) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        thumbnails.write_new(&filename, &encoded)?;
    }
    record.metadata["acquisition"] = json!({
        "availability": "available",
        "contentHash": hash,
        "width": image.width(),
        "height": image.height(),
    });
    record.thumbnail_path = Some(thumbnail_path);
    Ok(record)
}

fn prune_thumbnails(
    catalog: &Catalog,
    directory: &mut CatalogDirectory,
) -> Result<(), CatalogError> {
    let in_use = indexed_images(catalog)?
        .into_iter()
        .filter_map(|record| record.thumbnail_path)
        .collect::<HashSet<_>>();
    for (name, kind) in directory.entries()? {
        let Some(filename) = name.to_str() else {
            continue;
        };
        let owned = filename.strip_suffix(".jpg").is_some_and(|hash| {
            hash.len() == 64 && hash.bytes().all(|symbol| symbol.is_ascii_hexdigit())
        });
        if owned
            && kind == CatalogEntryKind::File
            && !in_use.contains(&format!("{THUMBNAIL_DIRECTORY}/{filename}"))
        {
            directory.remove_file(filename)?;
        }
    }
    Ok(())
}
