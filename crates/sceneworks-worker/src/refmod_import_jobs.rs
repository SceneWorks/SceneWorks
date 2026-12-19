//! `ref_mod_import` (SW-6058): download portable MiniMax-H3 RefMods — explicit files of a Hugging
//! Face repo, or a URL — and publish each one exactly as a local import does.
//!
//! The job reuses the LoRA/model download path end to end: `HuggingFaceSnapshot::resolve` +
//! `download_snapshot` for a repo (only the listed files and their `<stem>.json` legacy sidecars,
//! never a whole-repo snapshot — a RefMod repo may also hold ~150 MB RefLoRA bundles), and
//! `download_source_url` for a URL (private/loopback hosts refused, per-host credentials, HEAD
//! size check against the RefMod bound, resumable partials and completion verification). Files
//! land in `<data>/cache/refmod-downloads/<job id>/<item>/<source identity>/`, are validated by the inference reader
//! (`prepare_refmod_import`), and published atomically under the API-minted id in the job's
//! library (`publish_refmod_artifact_staged`). The API registrar catalogs each published file on
//! completion (collision naming under the manifest lock), so the worker never writes a catalog.
//!
//! Every item has its own outcome: a refused file (not a RefMod, a RefLoRA bundle, too large, not
//! in the repo) is reported with its typed code while the others import. A transfer failure fails
//! the job with the work directory kept, so a retry resumes the partial downloads; a cancel or a
//! terminal outcome removes it, and a cancel also removes anything this run published.

use super::*;
use sceneworks_core::refmod::{
    file_stem, linked_refmod_engine, prepare_refmod_import, publish_refmod_artifact_staged,
    validate_refmod_id, RefModImportRefusal, RefModImportSource, RefModPublishError, RefModSidecar,
    REFMOD_DOWNLOAD_CACHE_DIR, REFMOD_MAX_IMPORT_BYTES, REFMOD_MAX_SIDECAR_BYTES,
};

const CANCEL_MESSAGE: &str = "RefMod import canceled by user.";

/// One file to import, as the API queued it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RefModImportItem {
    pub ref_mod_id: String,
    pub source: RefModRemoteSource,
}

/// Where an item's file comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RefModRemoteSource {
    Repo {
        repo: String,
        revision: String,
        file: String,
    },
    Url(String),
}

impl RefModRemoteSource {
    fn label(&self) -> String {
        match self {
            Self::Repo { repo, file, .. } => format!("{repo}/{file}"),
            Self::Url(url) => url.rsplit('/').next().unwrap_or(url).to_owned(),
        }
    }
}

/// Parse and validate the payload's `items` (ids, repo/revision/file or sourceUrl). Malformed
/// payloads fail the job before any transfer.
pub(crate) fn parse_ref_mod_import_items(
    payload: &JsonObject,
) -> WorkerResult<Vec<RefModImportItem>> {
    let invalid = |message: String| WorkerError::InvalidPayload(message);
    let items = payload
        .get("items")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or_else(|| invalid("ref_mod_import requires a non-empty items list".to_owned()))?;
    items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let text = |key: &str| item.get(key).and_then(Value::as_str).map(str::trim);
            let ref_mod_id = text("refModId")
                .ok_or_else(|| invalid(format!("items[{index}] has no refModId")))?;
            validate_refmod_id(ref_mod_id)
                .map_err(|error| invalid(format!("items[{index}]: {}", error.message)))?;
            let source = match (text("repo"), text("sourceUrl")) {
                (Some(repo), None) => {
                    let repo = sceneworks_core::hf_repo_id::parse(repo)
                        .map_err(|error| invalid(format!("items[{index}].repo: {error}")))?;
                    let revision = text("revision").filter(|r| !r.is_empty()).unwrap_or("main");
                    let file = text("file")
                        .filter(|file| !file.is_empty())
                        .ok_or_else(|| invalid(format!("items[{index}] names no file")))?;
                    validate_hf_download_inputs(
                        repo,
                        revision,
                        &[file.to_owned(), sidecar_path(file)],
                    )?;
                    RefModRemoteSource::Repo {
                        repo: repo.to_owned(),
                        revision: revision.to_owned(),
                        file: file.to_owned(),
                    }
                }
                (None, Some(url)) => RefModRemoteSource::Url(url.to_owned()),
                _ => {
                    return Err(invalid(format!(
                        "items[{index}] needs exactly one of repo or sourceUrl"
                    )))
                }
            };
            Ok(RefModImportItem {
                ref_mod_id: ref_mod_id.to_owned(),
                source,
            })
        })
        .collect()
}

/// The legacy sidecar path of a `<stem>.safetensors` path (same folder).
fn sidecar_path(file: &str) -> String {
    match file.rsplit_once('.') {
        Some((stem, _)) => format!("{stem}.json"),
        None => format!("{file}.json"),
    }
}

/// The sidecar URL of a `….safetensors` URL (query and fragment kept).
fn sidecar_url(url: &str) -> Option<String> {
    let mut parsed = reqwest::Url::parse(url).ok()?;
    let path = parsed.path().to_owned();
    let stem = path.strip_suffix(".safetensors")?;
    parsed.set_path(&format!("{stem}.json"));
    Some(parsed.to_string())
}

/// What happened to one item.
enum ItemOutcome {
    Imported(JsonObject),
    Refused(RefModImportRefusal),
}

/// A downloaded file, read with the import bound (a larger file keeps only a classification
/// prefix, like an upload).
fn read_downloaded(path: &Path) -> std::io::Result<(Vec<u8>, u64)> {
    use std::io::Read;
    let file = std::fs::File::open(path)?;
    let total = file.metadata()?.len();
    let keep = if total > REFMOD_MAX_IMPORT_BYTES {
        8 + REFMOD_MAX_SIDECAR_BYTES
    } else {
        REFMOD_MAX_IMPORT_BYTES + 1
    };
    let mut bytes = Vec::new();
    file.take(keep).read_to_end(&mut bytes)?;
    Ok((bytes, total))
}

fn refused_transfer(error: &WorkerError) -> Option<RefModImportRefusal> {
    match error {
        WorkerError::InvalidPayload(message) => Some(RefModImportRefusal::new(
            if message.contains("exceeds") {
                "oversized"
            } else {
                "download_refused"
            },
            message.clone(),
        )),
        _ => None,
    }
}

/// Keep cached bytes apart when a retry resolves a branch to a different commit, or names a
/// different source. A raw URL follows the shared URL downloader's existing resume semantics;
/// store only its hash in the directory name, which also keeps URL credentials out of paths.
fn source_work_dir(work_dir: &Path, source_identity: Value) -> PathBuf {
    work_dir.join(sceneworks_core::hashing::sha256_bytes(
        source_identity.to_string().as_bytes(),
    ))
}

/// Adopt only a terminal failed attempt from the same retry lineage and library. The atomic
/// move means competing retries cannot both inherit the same partial file. The per-source
/// directory names prevent a changed resolved revision from ever reusing the old bytes.
async fn adopt_retry_work(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    items: &[RefModImportItem],
    base_dir: &Path,
    work_root: &Path,
) {
    if let Ok(true) = tokio::fs::try_exists(work_root).await {
        return;
    }
    let mut parent = job.source_job_id.clone();
    let mut attempts = job.attempts;
    let cache_root = settings.data_dir.join(REFMOD_DOWNLOAD_CACHE_DIR);
    while let Some(id) = parent {
        if !sceneworks_core::ids::is_safe_id(&id) {
            return;
        }
        let previous: JobSnapshot = match api.get_json(&format!("/api/v1/jobs/{id}")).await {
            Ok(job) => job,
            Err(error) => {
                tracing::warn!(jobId = %job.id, sourceJobId = %id, detail = %error, "RefMod retry cache lineage unavailable; downloading into a fresh directory");
                return;
            }
        };
        if previous.id != id
            || previous.job_type != JobType::RefModImport
            || previous.status != JobStatus::Failed
            || previous.project_id != job.project_id
            || previous.attempts.checked_add(1) != Some(attempts)
            || !parse_ref_mod_import_items(&previous.payload)
                .is_ok_and(|prior| prior.as_slice() == items)
            || !crate::refmod_jobs::refmod_job_base_dir(settings, &previous.payload)
                .is_ok_and(|prior| prior.as_path() == base_dir)
        {
            return;
        }
        let prior_root = cache_root.join(safe_download_dir(&id));
        match tokio::fs::symlink_metadata(&prior_root).await {
            Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {
                match tokio::fs::rename(&prior_root, work_root).await {
                    Ok(()) => return,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => {
                        tracing::warn!(jobId = %job.id, sourceJobId = %id, detail = %error, "RefMod retry cache could not be moved; downloading into a fresh directory");
                        return;
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            _ => return,
        }
        attempts = previous.attempts;
        parent = previous.source_job_id;
    }
}

/// Download one item into `work_dir`; `Ok(Err(refusal))` when the file cannot be a RefMod (absent
/// from the repo, too large), `Err` for a transfer failure (the job fails and can resume).
async fn download_item(
    context: &DownloadContext<'_>,
    item: &RefModImportItem,
    work_dir: &Path,
) -> WorkerResult<Result<(PathBuf, Option<PathBuf>, JsonObject), RefModImportRefusal>> {
    match &item.source {
        RefModRemoteSource::Repo {
            repo,
            revision,
            file,
        } => {
            let sidecar = sidecar_path(file);
            let commit =
                resolve_hf_commit(context.client, context.settings, repo, revision).await?;
            let work_dir = source_work_dir(
                work_dir,
                json!({"repo": repo, "commit": commit, "file": file}),
            );
            let snapshot = HuggingFaceSnapshot::resolve(
                context.client,
                context.settings,
                repo,
                &commit,
                &[file.clone(), sidecar.clone()],
            )
            .await?;
            let Some(main) = snapshot.files.iter().find(|entry| &entry.path == file) else {
                return Ok(Err(RefModImportRefusal::new(
                    "not_found",
                    format!("'{file}' is not a file of {repo}@{revision} ({commit})."),
                )));
            };
            if let Some(size) = main.size.filter(|size| *size > REFMOD_MAX_IMPORT_BYTES) {
                return Ok(Err(RefModImportRefusal::new(
                    "oversized",
                    format!(
                        "'{file}' is {size} bytes, above the {REFMOD_MAX_IMPORT_BYTES}-byte RefMod \
                         bound. A RefMod is a single small latent; a RefLoRA bundle (a ~150 MB \
                         LoRA plus RefMods) is not one — import its standalone _refmod.safetensors \
                         file. Nothing was downloaded."
                    ),
                )));
            }
            let mut selected = vec![main.clone()];
            if let Some(entry) = snapshot.files.iter().find(|entry| {
                entry.path == sidecar
                    && entry
                        .size
                        .is_some_and(|size| size <= REFMOD_MAX_SIDECAR_BYTES)
            }) {
                selected.push(entry.clone());
            }
            let selected = HuggingFaceSnapshot { files: selected };
            let label = item.source.label();
            let mut progress = DownloadProgress::new(
                &label,
                0,
                selected.total_bytes(),
                progress_report_interval(context.settings),
            );
            download_snapshot(context, &work_dir, &selected, &mut progress).await?;
            let main_path = safe_join(&work_dir, file)?;
            let sidecar_path = safe_join(&work_dir, &sidecar)?;
            let mut origin = JsonObject::new();
            origin.insert("repo".to_owned(), json!(repo));
            // The commit the bytes came from; the branch or tag the request named rides beside it.
            origin.insert("revision".to_owned(), json!(commit));
            if !commit.eq_ignore_ascii_case(revision) {
                origin.insert("requestedRevision".to_owned(), json!(revision));
            }
            origin.insert("file".to_owned(), json!(file));
            Ok(Ok((
                main_path,
                sidecar_path.is_file().then_some(sidecar_path),
                origin,
            )))
        }
        RefModRemoteSource::Url(url) => {
            let work_dir = source_work_dir(work_dir, json!({"url": url}));
            let file_name = sceneworks_core::lora_url::lora_source_url_file_name(url)
                .map_err(|error| WorkerError::InvalidPayload(error.message().to_owned()))?;
            if !sceneworks_core::refmod::is_refmod_file_name(&file_name) {
                return Ok(Err(RefModImportRefusal::new(
                    "bad_file_name",
                    format!("'{file_name}' is not a .safetensors file."),
                )));
            }
            match download_source_url(context, url, &work_dir, "RefMod", REFMOD_MAX_IMPORT_BYTES)
                .await
            {
                Ok(()) => {}
                Err(error) => {
                    return match refused_transfer(&error) {
                        Some(refusal) => Ok(Err(refusal)),
                        None => Err(error),
                    }
                }
            }
            // The legacy sidecar is optional: absent (or unreachable) means "header only".
            let mut sidecar = None;
            if let Some(sidecar_url) = sidecar_url(url) {
                let sidecar_dir = work_dir.join("sidecar");
                if download_source_url(
                    context,
                    &sidecar_url,
                    &sidecar_dir,
                    "RefMod sidecar",
                    REFMOD_MAX_SIDECAR_BYTES,
                )
                .await
                .is_ok()
                {
                    sidecar = sceneworks_core::lora_url::lora_source_url_file_name(&sidecar_url)
                        .ok()
                        .map(|name| sidecar_dir.join(name))
                        .filter(|path| path.is_file());
                }
            }
            let mut origin = JsonObject::new();
            origin.insert("sourceUrl".to_owned(), json!(url));
            Ok(Ok((work_dir.join(file_name), sidecar, origin)))
        }
    }
}

/// Validate a downloaded file and publish it under the item's id.
async fn import_item(
    base_dir: &Path,
    item: &RefModImportItem,
    path: PathBuf,
    sidecar: Option<PathBuf>,
    origin: JsonObject,
) -> WorkerResult<ItemOutcome> {
    let base_dir = base_dir.to_path_buf();
    let ref_mod_id = item.ref_mod_id.clone();
    crate::load_progress::spawn_blocking(move || -> WorkerResult<ItemOutcome> {
        let (bytes, total_bytes) = read_downloaded(&path)?;
        let file_name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let sidecar = match sidecar {
            Some(sidecar) => Some(RefModSidecar {
                bytes: std::fs::read(&sidecar)?,
                // The legacy sidecar belongs to the file by stem.
                file_name: format!("{}.json", file_stem(&file_name)),
            }),
            None => None,
        };
        let source = RefModImportSource {
            file_name,
            bytes,
            total_bytes,
            sidecar,
            origin: Some(origin),
        };
        let prepared = match prepare_refmod_import(&source, &now_rfc3339()) {
            Ok(prepared) => prepared,
            Err(refusal) => return Ok(ItemOutcome::Refused(refusal)),
        };
        let engine = linked_refmod_engine();
        // SW-6062: a retry over an already-published RefMod stages its bytes until the registrar
        // accepts them, so a pinned or catalogued file is never overwritten here.
        let published = match publish_refmod_artifact_staged(
            engine.as_ref(),
            &base_dir,
            &ref_mod_id,
            &prepared.bytes,
            &|| false,
        ) {
            Ok(published) => published,
            Err(RefModPublishError::Invalid(error)) => {
                return Ok(ItemOutcome::Refused(RefModImportRefusal::new(
                    "invalid_refmod",
                    error.to_string(),
                )))
            }
            Err(RefModPublishError::Io(error)) => return Err(WorkerError::Io(error)),
            Err(other) => return Err(WorkerError::InvalidPayload(other.to_string())),
        };
        let mut result = JsonObject::new();
        result.insert("artifactSha256".to_owned(), json!(published.sha256));
        result.insert("artifactBytes".to_owned(), json!(published.bytes));
        result.insert("embedded".to_owned(), json!(prepared.embedded));
        result.insert("import".to_owned(), prepared.import);
        if published.staged {
            result.insert("staged".to_owned(), json!(true));
        }
        Ok(ItemOutcome::Imported(result))
    })
    .await
    .map_err(|error| task_join_error("RefMod import", error))?
}

/// Remove what this attempt published: `(RefMod id, whether its bytes were only staged)`.
fn discard_all(base_dir: &Path, published: &[(String, bool)]) {
    for (id, staged) in published {
        crate::refmod_jobs::discard_attempt(base_dir, id, *staged);
    }
}

pub(crate) async fn run_ref_mod_import_job(
    api: &ApiClient,
    settings: &Settings,
    http_client: &reqwest::Client,
    job: &JobSnapshot,
) -> WorkerResult<()> {
    let items = parse_ref_mod_import_items(&job.payload)?;
    let base_dir = crate::refmod_jobs::refmod_job_base_dir(settings, &job.payload)?;
    let work_root = settings
        .data_dir
        .join(REFMOD_DOWNLOAD_CACHE_DIR)
        .join(safe_download_dir(&job.id));
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Downloading,
            ProgressStage::Importing,
            0.02,
            "Importing RefMods.",
            None,
            None,
            None,
        ),
    )
    .await?;
    adopt_retry_work(api, settings, job, &items, &base_dir, &work_root).await;
    let context = DownloadContext {
        api,
        client: http_client,
        settings,
        job_id: &job.id,
        cancel_message: CANCEL_MESSAGE,
        fresh_download: false,
    };
    let mut outcomes = Vec::with_capacity(items.len());
    let mut published = Vec::new();
    let total = items.len() as f64;
    for (index, item) in items.iter().enumerate() {
        if let Err(error) = check_cancel(api, &job.id, CANCEL_MESSAGE).await {
            discard_all(&base_dir, &published);
            let _ = tokio::fs::remove_dir_all(&work_root).await;
            return Err(error);
        }
        let work_dir = work_root.join(index.to_string());
        let transfer = match download_item(&context, item, &work_dir).await {
            Ok(transfer) => transfer,
            Err(WorkerError::Canceled(message)) => {
                discard_all(&base_dir, &published);
                let _ = tokio::fs::remove_dir_all(&work_root).await;
                return Err(WorkerError::Canceled(message));
            }
            // A transfer failure keeps the work directory, so a retry resumes the partials.
            Err(error) => {
                discard_all(&base_dir, &published);
                return Err(error);
            }
        };
        let outcome = match transfer {
            Err(refusal) => ItemOutcome::Refused(refusal),
            Ok((path, sidecar, origin)) => {
                match import_item(&base_dir, item, path, sidecar, origin).await {
                    Ok(outcome) => outcome,
                    // SW-6062: a failed job registers nothing, so nothing it published may stay.
                    Err(error) => {
                        discard_all(&base_dir, &published);
                        return Err(error);
                    }
                }
            }
        };
        let mut record = JsonObject::new();
        record.insert("index".to_owned(), json!(index));
        record.insert("refModId".to_owned(), json!(item.ref_mod_id));
        record.insert("source".to_owned(), json!(item.source.label()));
        match outcome {
            ItemOutcome::Imported(result) => {
                let staged = result.get("staged").and_then(Value::as_bool) == Some(true);
                published.push((item.ref_mod_id.clone(), staged));
                record.insert("status".to_owned(), json!("imported"));
                record.extend(result);
            }
            ItemOutcome::Refused(refusal) => {
                record.insert("status".to_owned(), json!("rejected"));
                record.insert("code".to_owned(), json!(refusal.code));
                record.insert("error".to_owned(), json!(refusal.message));
            }
        }
        outcomes.push(Value::Object(record));
        if let Err(error) = update_job(
            api,
            &job.id,
            progress_payload(
                JobStatus::Downloading,
                ProgressStage::Importing,
                0.05 + 0.9 * ((index + 1) as f64 / total),
                &format!("Imported {} of {} RefMod files.", index + 1, items.len()),
                None,
                None,
                None,
            ),
        )
        .await
        {
            discard_all(&base_dir, &published);
            return Err(error);
        }
    }
    let _ = tokio::fs::remove_dir_all(&work_root).await;
    if published.is_empty() {
        let reasons = outcomes
            .iter()
            .map(|outcome| {
                format!(
                    "{}: {}",
                    outcome["source"].as_str().unwrap_or_default(),
                    outcome["error"].as_str().unwrap_or_default()
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        return fail_job(api, &job.id, "RefMod import failed.", Some(reasons)).await;
    }
    let mut result = JsonObject::new();
    result.insert("items".to_owned(), Value::Array(outcomes));
    result.insert("completedAt".to_owned(), json!(now_rfc3339()));
    if let Err(error) = update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Completed,
            ProgressStage::Completed,
            1.0,
            "RefMod import completed.",
            None,
            Some(result),
            None,
        ),
    )
    .await
    {
        // A completion the API refused registers nothing: leave no unowned artifact behind.
        if matches!(&error, WorkerError::Api { status, .. } if status.is_client_error()) {
            discard_all(&base_dir, &published);
        }
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
#[path = "refmod_import_jobs_tests.rs"]
mod tests;
