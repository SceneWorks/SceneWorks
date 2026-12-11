//! SW-F394 & SW-F397 AT5: tiered image describers (Qwen4-35B-A3B, Gemma 4 31B, Gemma 4 26B-A4B)
//! through the real API and the native worker.
//! Entered only from the ignored `qwen4`, `gemma4_31b` and `gemma4_26b_a4b` parent tests
//! (dispatch-only workflow, never ordinary CI).
//!
//! (a) The tier installs through the app's own install path into an empty, run-owned hub, and the
//!     hub then holds that tier's files and the describer's catalog co-requisite draft only
//!     (RadixArk DFlash2 for Qwen4, Google's assistant for Gemma 4 31B, no draft for Gemma 4
//!     26B-A4B).
//! (b) Create Prompt Batch from Dataset runs Fast and Thorough; Prompt from image (`image_describe`,
//!     one and several references) and Ideogram's structured caption (`image_caption`) run too.
//! (c) A tier that is not installed is refused at enqueue; the installed tier is refused before
//!     its weights load when the worker's memory is capped below its floor.
//! (d) With no describer chosen, a batch describes with the 8B Vision Captioner.
use super::*;
use sceneworks_core::dataset_batch_describe::{
    TieredDescriber, DESCRIBE_FIELDS, GEMMA4_26B_A4B_DESCRIBER, GEMMA4_31B_DESCRIBER,
    QWEN4_35B_A3B_DESCRIBER, VISION_CAPTIONER_REPO,
};
use sceneworks_core::model_artifacts::artifact_selection::pattern_matches;
use sceneworks_core::model_artifacts::portable_binding::{
    resolve_pinned_hf_files, PortableArtifactFile, PortableRouteBinding, PortableSourceIdentity,
};
use std::collections::{BTreeMap, BTreeSet};

/// The default describer's catalog id (the web app's `VISION_CAPTION_MODEL_ID`).
const DEFAULT_DESCRIBER_ID: &str = "vision_caption_qwen3vl_8b";
const HF: &str = "https://huggingface.co";
/// The memory the worker believes it has while the cannot-fit refusal is checked, below every
/// tier's floor on both lanes. The existing small-machine emulation caps carry it.
const UNFIT_CAP_GB: &str = "4";

fn os() -> &'static str {
    std::env::consts::OS
}

fn on_os(row: &Value, os: &str) -> bool {
    row["platforms"]
        .as_array()
        .is_none_or(|platforms| platforms.iter().any(|platform| platform == os))
}

fn on_this_os(row: &Value) -> bool {
    on_os(row, os())
}

fn patterns(row: &Value) -> Result<Vec<String>> {
    serde_json::from_value(row["files"].clone()).map_err(|e| e.to_string())
}

/// The selected tier's own download row on this platform.
fn tier_row(entry: &Value, tier: &str) -> Result<Value> {
    let rows: Vec<_> = entry["downloads"]
        .as_array()
        .ok_or("missing downloads")?
        .iter()
        .filter(|row| row["coRequisite"] != true && row["variant"] == tier && on_this_os(row))
        .cloned()
        .collect();
    require(
        rows.len() == 1,
        format!("one {tier} row on {} required", os()),
    )?;
    Ok(rows.into_iter().next().unwrap())
}

/// The rows this platform may install for the model: every tier's row and the co-requisites.
fn platform_rows(entry: &Value) -> Result<Vec<Value>> {
    rows_on(entry, os())
}

/// The rows `os` may install for the model.
fn rows_on(entry: &Value, os: &str) -> Result<Vec<Value>> {
    Ok(entry["downloads"]
        .as_array()
        .ok_or("missing downloads")?
        .iter()
        .filter(|row| on_os(row, os))
        .cloned()
        .collect())
}

/// The selectors the API sends for a download row: its `files`, or the whole repository when the
/// row lists none (the API's `download_row_selectors`).
fn row_selectors(row: &Value) -> Result<Vec<String>> {
    let selectors = patterns(row)?;
    Ok(if selectors.is_empty() {
        vec!["*".to_owned()]
    } else {
        selectors
    })
}

/// The test-only stop point: run every step that executes no model and downloads no weight, then
/// stop before the first download. Never set by the workflow.
pub(super) fn setup_only() -> bool {
    std::env::var("LOAD_PROGRESS_QWEN4_SETUP_ONLY").as_deref() == Ok("1")
}

/// One publisher ledger per (repository, revision): every file of the pinned tree.
pub(super) type PublisherLedger = BTreeMap<(String, String), Vec<PortableArtifactFile>>;

/// Real publisher metadata for every repository `os` may admit for `describer` (each tier's
/// repository and its co-requisite draft, if any) and for the default describer, fetched before
/// the app exists. Metadata only: tree listings, LFS ids and the hashes of small non-LFS files.
/// Each pinned tree is listed whole, so [`serve`] answers any selector the API sends (a tier's
/// globs, or `*` for a row without `files`, as the Vision Captioner's) exactly as Hugging Face
/// would.
pub(super) async fn publisher_metadata(
    root: &Path,
    os: &str,
    describer: &TieredDescriber,
) -> Result<PublisherLedger> {
    let mut rows = rows_on(&model_entry(describer.model_id)?, os)?;
    rows.extend(rows_on(&model_entry(DEFAULT_DESCRIBER_ID)?, os)?);
    let client = reqwest::Client::new();
    let mut ledger = PublisherLedger::new();
    for row in rows {
        let key = (
            field(&row, "repo")?.to_owned(),
            field(&row, "revision")?.to_owned(),
        );
        if ledger.contains_key(&key) {
            continue;
        }
        let files = resolve_pinned_hf_files(&client, HF, None, &key.0, &key.1, &["*".to_owned()])
            .await
            .map_err(|e| format!("{}@{}: {e}", key.0, key.1))?;
        ledger.insert(key, files);
    }
    let evidence: Vec<_> = ledger
        .iter()
        .map(|((repo, rev), files)| json!({"repo":repo,"revision":rev,"files":files}))
        .collect();
    save(
        root,
        &format!("publisher-metadata-{os}.json"),
        &json!(evidence),
    )?;
    Ok(ledger)
}

/// The files Hugging Face returns for `selectors` at a pinned revision, from the full tree:
/// `resolve_pinned_hf_files`'s rules (glob match on the path, every selector must match a file,
/// a non-empty closure, ordered by path).
fn serve(
    ledger: &PublisherLedger,
    repo: &str,
    revision: &str,
    selectors: &[String],
) -> Result<Vec<PortableArtifactFile>> {
    let tree = ledger
        .get(&(repo.to_owned(), revision.to_owned()))
        .ok_or_else(|| format!("unknown publisher metadata: {repo}@{revision}"))?;
    let globs = selectors
        .iter()
        .map(|selector| glob::Pattern::new(selector).map_err(|e| format!("{selector}: {e}")))
        .collect::<Result<Vec<_>>>()?;
    let mut matched = vec![false; globs.len()];
    let mut selected = BTreeMap::new();
    for file in tree {
        let path = file.relative_path.to_string_lossy().replace('\\', "/");
        let mut any = false;
        for (index, glob) in globs.iter().enumerate() {
            if glob.matches(&path) {
                matched[index] = true;
                any = true;
            }
        }
        if any {
            selected.insert(file.relative_path.clone(), file.clone());
        }
    }
    if let Some(index) = matched.iter().position(|hit| !hit) {
        return Err(format!(
            "{repo}@{revision}: selector {} matched no files",
            selectors[index]
        ));
    }
    require(
        !selected.is_empty(),
        format!("{repo}@{revision}: empty closure"),
    )?;
    Ok(selected.into_values().collect())
}

/// Answer the API's pinned-metadata requests from `ledger`, recording each request.
pub(super) fn configure_metadata(
    state: &crate::AppState,
    ledger: PublisherLedger,
) -> Arc<Mutex<Vec<Value>>> {
    let requests = Arc::new(Mutex::new(Vec::new()));
    let log = requests.clone();
    *state.test_hooks.pinned_metadata_remote.lock() =
        Some(Arc::new(move |repo, revision, selectors| {
            let served = serve(&ledger, repo, revision, selectors);
            log.lock().unwrap().push(json!({
                "repo": repo, "revision": revision, "selectors": selectors,
                "files": served.as_ref().map(Vec::len).ok(), "error": served.as_ref().err(),
            }));
            served
        }));
    requests
}

/// Every row `os` may install for `describer`, and the default describer's, is served from
/// `ledger`: each tier's files stay in its own folder and match the row's estimated size within 1%.
pub(super) fn check_rows_served(
    ledger: &PublisherLedger,
    os: &str,
    describer: &TieredDescriber,
) -> Result<Value> {
    let mut served = Vec::new();
    for id in [describer.model_id, DEFAULT_DESCRIBER_ID] {
        for row in rows_on(&model_entry(id)?, os)? {
            let (repo, revision) = (field(&row, "repo")?, field(&row, "revision")?);
            let files = serve(ledger, repo, revision, &row_selectors(&row)?)?;
            let bytes: u64 = files.iter().map(|file| file.size_bytes).sum();
            if let Some(tier) = row["variant"]
                .as_str()
                .filter(|_| row["coRequisite"] != true)
            {
                let folder = format!("{tier}/");
                require(
                    files.iter().all(|file| {
                        file.relative_path
                            .to_string_lossy()
                            .replace('\\', "/")
                            .starts_with(&folder)
                    }),
                    format!("{repo}: the {tier} row selects files outside {folder}"),
                )?;
            }
            // The tiered describers' estimates are the published tier sizes; the captioner's is a
            // rounded guess.
            if let Some(estimate) = row["estimatedSizeBytes"]
                .as_u64()
                .filter(|_| id == describer.model_id)
            {
                require(
                    bytes.abs_diff(estimate) * 100 <= estimate,
                    format!(
                        "{repo} {}: {bytes} bytes vs estimate {estimate}",
                        row["variant"]
                    ),
                )?;
            }
            served.push(json!({"model": id, "repo": repo, "variant": row["variant"],
                "files": files.len(), "bytes": bytes}));
        }
    }
    Ok(json!(served))
}

/// Every file under each repository's snapshots: repository -> {(revision, relative path)}.
fn hub_inventory(hub: &Path) -> Result<BTreeMap<String, BTreeSet<(String, String)>>> {
    fn walk(dir: &Path, base: &Path, out: &mut BTreeSet<String>) -> Result<()> {
        for entry in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if std::fs::metadata(&path)
                .map_err(|e| e.to_string())?
                .is_dir()
            {
                walk(&path, base, out)?;
            } else {
                let relative = path.strip_prefix(base).map_err(|e| e.to_string())?;
                out.insert(relative.to_string_lossy().replace('\\', "/"));
            }
        }
        Ok(())
    }
    let mut inventory = BTreeMap::new();
    for entry in std::fs::read_dir(hub).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(repo) = name.strip_prefix("models--") else {
            continue;
        };
        let repo = repo.replacen("--", "/", 1);
        let mut files = BTreeSet::new();
        let snapshots = entry.path().join("snapshots");
        if snapshots.is_dir() {
            for snapshot in std::fs::read_dir(&snapshots).map_err(|e| e.to_string())? {
                let snapshot = snapshot.map_err(|e| e.to_string())?;
                let revision = snapshot.file_name().to_string_lossy().into_owned();
                let mut paths = BTreeSet::new();
                walk(&snapshot.path(), &snapshot.path(), &mut paths)?;
                files.extend(paths.into_iter().map(|path| (revision.clone(), path)));
            }
        }
        inventory.insert(repo, files);
    }
    Ok(inventory)
}

/// The hub holds the selected tier and nothing of another tier: every file of the tier's repository
/// is at its pinned revision and matches its row's patterns (each pattern matching at least one),
/// and the only other repository is a co-requisite this tier installs, within its own patterns.
fn check_tier_only(
    inventory: &BTreeMap<String, BTreeSet<(String, String)>>,
    entry: &Value,
    tier: &str,
) -> Result<()> {
    let row = tier_row(entry, tier)?;
    let (repo, revision) = (field(&row, "repo")?, field(&row, "revision")?);
    let selected = patterns(&row)?;
    let files = inventory
        .get(repo)
        .ok_or_else(|| format!("the {tier} install left nothing of {repo}"))?;
    for (rev, path) in files {
        require(
            rev == revision && selected.iter().any(|p| pattern_matches(p, path)),
            format!("the {tier} install wrote {repo}@{rev}/{path}, outside its tier"),
        )?;
    }
    for pattern in &selected {
        require(
            files.iter().any(|(_, path)| pattern_matches(pattern, path)),
            format!("the {tier} install has nothing for {pattern}"),
        )?;
    }
    let companions: Vec<_> = platform_rows(entry)?
        .into_iter()
        .filter(|row| {
            row["coRequisite"] == true && (row["variant"].is_null() || row["variant"] == tier)
        })
        .collect();
    for (other, files) in inventory.iter().filter(|(name, _)| *name != repo) {
        let companion = companions
            .iter()
            .find(|row| row["repo"] == other.as_str())
            .ok_or_else(|| format!("the {tier} install wrote another repository: {other}"))?;
        let allowed = patterns(companion)?;
        for (rev, path) in files {
            require(
                companion["revision"] == rev.as_str()
                    && allowed.iter().any(|p| pattern_matches(p, path)),
                format!("co-requisite {other}@{rev}/{path} is outside its row"),
            )?;
        }
    }
    Ok(())
}

/// Every co-requisite row `entry` declares for `tier` on this platform was actually installed into
/// `inventory` at its pinned revision with every declared pattern matched (e.g., Qwen4's DFlash2
/// draft, Gemma 4 31B's assistant draft). For models with no catalog draft (Gemma 4 26B-A4B),
/// `companions` is empty and [`check_tier_only`] has already verified no extra repository exists.
fn check_installed_companions(
    inventory: &BTreeMap<String, BTreeSet<(String, String)>>,
    entry: &Value,
    tier: &str,
) -> Result<()> {
    let companions: Vec<_> = platform_rows(entry)?
        .into_iter()
        .filter(|row| {
            row["coRequisite"] == true && (row["variant"].is_null() || row["variant"] == tier)
        })
        .collect();
    for companion in companions {
        let (repo, revision) = (field(&companion, "repo")?, field(&companion, "revision")?);
        let required = patterns(&companion)?;
        let files = inventory
            .get(repo)
            .ok_or_else(|| format!("the {tier} install omitted co-requisite {repo}"))?;
        for pattern in &required {
            require(
                files
                    .iter()
                    .any(|(rev, path)| rev == revision && pattern_matches(pattern, path)),
                format!("co-requisite {repo}@{revision} is missing {pattern}"),
            )?;
        }
    }
    Ok(())
}

/// A request whose status is part of the check (a refusal is the expected answer).
async fn send(api: &Api, method: &str, route: &str, body: Value) -> Result<(u16, Value)> {
    let response = api
        .client
        .request(
            method
                .parse::<reqwest::Method>()
                .map_err(|e| e.to_string())?,
            format!("{}{route}", api.url),
        )
        .json(&body)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = response.status().as_u16();
    Ok((status, response.json().await.map_err(|e| e.to_string())?))
}

/// While held, the worker believes it has [`UNFIT_CAP_GB`] for a describer on this lane.
struct MemoryCap(&'static str);
impl MemoryCap {
    fn set() -> Result<Self> {
        let key = if cfg!(target_os = "macos") {
            "SCENEWORKS_MLX_MEMORY_CAP_GB"
        } else {
            "SCENEWORKS_CUDA_VRAM_CAP_GB"
        };
        require(
            std::env::var_os(key).is_none(),
            format!("{key} is already set"),
        )?;
        std::env::set_var(key, UNFIT_CAP_GB);
        Ok(Self(key))
    }
}
impl Drop for MemoryCap {
    fn drop(&mut self) {
        std::env::remove_var(self.0);
    }
}

fn check_binding(
    route: &PortableRouteBinding,
    describer: &TieredDescriber,
    tier: &str,
) -> Result<()> {
    use sceneworks_core::model_artifacts::ArtifactMemberRole;
    let backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    require(
        route.backend == backend && route.platform == os(),
        "unexpected worker route",
    )?;
    let model = route
        .models
        .iter()
        .find(|model| model.model_id == describer.model_id)
        .ok_or_else(|| format!("worker route did not select {}", describer.display_name()))?;
    let row = tier_row(&model_entry(describer.model_id)?, tier)?;
    let primary = model
        .members
        .iter()
        .find(|member| member.role == ArtifactMemberRole::Primary)
        .ok_or("worker route has no tier member")?;
    let PortableSourceIdentity::Revision { identity } = &primary.source else {
        return Err("worker route omitted the pinned revision".into());
    };
    let folder = format!("{tier}/");
    require(
        model.variant == tier
            && row["repo"] == identity.repository
            && row["revision"] == identity.revision
            && identity.variant == tier
            && !primary.files.is_empty()
            && primary.files.iter().all(|file| {
                file.relative_path
                    .to_string_lossy()
                    .replace('\\', "/")
                    .starts_with(&folder)
            }),
        format!("the worker would load another tier or source than {tier}"),
    )
}

/// Claim and run one queued job, then read its terminal state. A completed job must report the
/// lane's backend and a duration.
#[allow(clippy::too_many_arguments)]
async fn execute(
    api: &Api,
    worker: &sceneworks_worker::Settings,
    job: &Value,
    status: &str,
    root: &Path,
    name: &str,
    describer: &TieredDescriber,
    tier: &str,
) -> Result<Value> {
    let id = field(job, "id")?;
    native::run_bound_acceptance_job(worker, id, |route| {
        let route = route.ok_or("model-bearing job has no binding")?;
        check_binding(route, describer, tier)?;
        save(
            root,
            &format!("{name}-binding.json"),
            &serde_json::to_value(route).map_err(|e| e.to_string())?,
        )
    })
    .await
    .map_err(|e| e.to_string())?;
    let done = api
        .json("GET", &format!("/api/v1/jobs/{id}"), Value::Null)
        .await?;
    let metrics = api
        .json("GET", &format!("/api/v1/jobs/{id}/metrics"), Value::Null)
        .await
        .unwrap_or(Value::Null);
    save(
        root,
        &format!("{name}.json"),
        &json!({"job": done, "metrics": metrics}),
    )?;
    require(
        done["status"] == status,
        format!(
            "{name}: expected {status}, got {} ({} {})",
            done["status"], done["message"], done["error"]
        ),
    )?;
    if status == "completed" {
        let backend = if cfg!(target_os = "macos") {
            "mlx"
        } else {
            "cuda"
        };
        require(
            metrics["backend"] == backend && metrics["totalMs"].as_u64().unwrap_or(0) > 0,
            format!("{name}: missing lane metrics: {metrics}"),
        )?;
    }
    Ok(done)
}

/// SW-7456: one controlled sequence, one actual catalog caption job, and one real decode.
pub(super) async fn exercise_video_motion(
    api: &Api,
    state: &crate::AppState,
    worker: &sceneworks_worker::Settings,
    root: &Path,
    hub: &Path,
    receipt: &mut Value,
) -> Result<()> {
    use sceneworks_core::request_validation::utility_validation::{
        MAX_VIDEO_MOTION_FRAMES, VIDEO_MOTION_DESCRIBE_PROMPT, VIDEO_MOTION_DESCRIBE_TASK,
    };

    const TIER: &str = "q4";
    const MANUAL: &str = "This manually entered training caption must survive generation.";
    let describer = &QWEN4_35B_A3B_DESCRIBER;
    receipt["catalogId"] = json!(describer.model_id);
    receipt["variant"] = json!(TIER);
    receipt["compiledManifestSha256"] = json!(sha(&serde_json::to_vec(&model_entry(
        describer.model_id
    )?)
    .map_err(|e| e.to_string())?));

    let source = root.join("source-video");
    std::fs::create_dir(&source).map_err(|e| e.to_string())?;
    let clip = source.join("sequence.mp4");
    encode_motion_catalog_fixture(&clip).await?;
    let original = std::fs::read(&clip).map_err(|e| e.to_string())?;
    let (status, catalog) = send(
        api,
        "POST",
        "/api/v1/catalogs",
        json!({
            "name":"Motion caption acceptance",
            "path": state.settings.data_dir.join("motion-catalog"),
            "sourceConfig":{"kind":"local_videos", "paths":[source], "options":{}},
        }),
    )
    .await?;
    require(status == 201, format!("catalog create: {status} {catalog}"))?;
    let catalog_id = field(&catalog, "id")?;
    let catalog_route = format!("/api/v1/catalogs/{catalog_id}");
    require_fixture_scan(api, state, &catalog_route, root, 1).await?;
    let page = api
        .json(
            "POST",
            &format!("{catalog_route}/curation/query"),
            json!({"limit":10}),
        )
        .await?;
    let records = page["items"]
        .as_array()
        .ok_or("catalog query has no records")?;
    require(
        records.len() == 1,
        format!("fixture must be one shot: {page}"),
    )?;
    let record = &records[0];
    require(
        record["metadata"]["acquisition"]["availability"] == "available"
            && record["metadata"]["localSource"]["relativePath"] == "sequence.mp4"
            && record["metadata"]["videoShot"]["endFrame"] == 24,
        format!("the catalog did not index the authored 24-frame clip: {record}"),
    )?;
    let record_id = field(record, "id")?;
    let content_hash = field(&record["metadata"]["acquisition"], "contentHash")?;
    let route = format!("{catalog_route}/records/{record_id}/video-caption");
    let manual = api
        .json(
            "PUT",
            &route,
            json!({"expectedContentHash":content_hash,"text":MANUAL}),
        )
        .await?;
    require(manual["manual"] == MANUAL, "manual caption was not saved")?;
    receipt["install"] = install(api, worker, root, describer, TIER, hub, HF).await?;
    save(root, "receipt.json", receipt)?;
    let (status, job) = send(
        api,
        "POST",
        &route,
        json!({
            "expectedContentHash":content_hash, "model":describer.repo, "variant":TIER,
        }),
    )
    .await?;
    require(
        status == 201,
        format!("motion caption enqueue: {status} {job}"),
    )?;
    let job_id = field(&job, "id")?;
    let stored = state
        .jobs_store
        .get_job(job_id)
        .map_err(|e| e.to_string())?;
    let payload = &stored.payload;
    require(
        payload.get("task") == Some(&json!(VIDEO_MOTION_DESCRIBE_TASK))
            && payload.get("prompt") == Some(&json!(VIDEO_MOTION_DESCRIBE_PROMPT))
            && payload.get("catalogVideoCaption")
                == Some(&json!({
                    "catalogId":catalog_id, "recordId":record_id, "contentHash":content_hash,
                })),
        "worker job does not contain the fixed caption instruction and shot identity",
    )?;
    let frames = payload
        .get("imagePaths")
        .and_then(Value::as_array)
        .ok_or("missing ordered samples")?;
    require(
        (2..=MAX_VIDEO_MOTION_FRAMES).contains(&frames.len()),
        "wrong motion sample count",
    )?;
    let mut red_centers = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        let path = frame.as_str().ok_or("sample has no path")?;
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let image = image::load_from_memory_with_format(&bytes, image::ImageFormat::Jpeg)
            .map_err(|e| e.to_string())?
            .to_rgb8();
        let (sum, count) = image
            .enumerate_pixels()
            .filter(|(_, _, pixel)| pixel[0] > 140 && pixel[1] < 90 && pixel[2] < 90)
            .fold((0_u64, 0_u64), |(sum, count), (x, _, _)| {
                (sum + u64::from(x), count + 1)
            });
        require(count > 0, format!("red square absent from sample {index}"))?;
        red_centers.push(sum / count);
        std::fs::write(root.join(format!("motion-sample-{index}.jpg")), bytes)
            .map_err(|e| e.to_string())?;
    }
    require(
        red_centers.windows(2).all(|pair| pair[0] < pair[1]),
        format!("frames are not chronological: {red_centers:?}"),
    )?;

    let done = execute(
        api,
        worker,
        &job,
        "completed",
        root,
        "video-motion",
        describer,
        TIER,
    )
    .await?;
    let caption = field(&done["result"], "refinedPrompt")?;
    let checkpoint = api.json("GET", &route, Value::Null).await?;
    let persisted = api.json("GET", &route, Value::Null).await?;
    let manual_preserved = checkpoint["manual"] == MANUAL && persisted["manual"] == MANUAL;
    let source_unchanged = std::fs::read(&clip).map_err(|e| e.to_string())? == original;
    // Check the controlled subject and motion, allowing natural phrasing and without claiming
    // that this one clip establishes caption quality across video types.
    let lower = caption.to_ascii_lowercase();
    let words: Vec<_> = lower
        .split(|character: char| !character.is_ascii_alphabetic())
        .filter(|word| !word.is_empty())
        .collect();
    let visible_motion = words.contains(&"red")
        && ["square", "rectangle", "block", "box"]
            .iter()
            .any(|word| words.contains(word))
        && ["mov", "shift", "slid", "travel", "glid", "travers", "cross"]
            .iter()
            .any(|&verb| words.iter().any(|word| word.starts_with(verb)))
        && !words
            .windows(3)
            .any(|words| words == ["right", "to", "left"]);
    receipt["motionCaption"] = json!({
        "jobId":job_id, "backend":"cuda", "caption":caption,
        "contentHash":content_hash, "sourceSha256":sha(&original), "sourceUnchanged":source_unchanged,
        "redSquareSampleX":red_centers, "manualPreserved":manual_preserved,
        "visibleMotionDescribed":visible_motion,
    });
    require(
        checkpoint["generated"] == caption
            && persisted["generated"] == caption
            && persisted["contentHash"] == content_hash
            && persisted["jobId"].is_null(),
        format!("generated caption did not persist to the shot: {persisted}"),
    )?;
    require(
        manual_preserved && source_unchanged,
        "caption generation altered the manual caption or source video",
    )?;
    require(
        visible_motion,
        format!("caption did not describe the moving red square: {caption}"),
    )
}

/// The inputs both features read: a dataset of the two fixture scenes and both as project assets.
pub(super) struct Inputs {
    project: String,
    dataset: Value,
    batch: String,
    assets: Vec<String>,
}

pub(super) async fn inputs(
    api: &Api,
    root: &Path,
    project: &str,
    describer: &TieredDescriber,
) -> Result<Inputs> {
    let project_route = format!("/api/v1/projects/{project}");
    let mut items = Vec::new();
    let mut assets = Vec::new();
    for (i, name) in ["circle.png", "square.png"].into_iter().enumerate() {
        let bytes = super::sensenova_product::scene_png(i)?;
        std::fs::write(root.join(name), &bytes).map_err(|e| e.to_string())?;
        let uploaded = api
            .upload(
                &format!("{project_route}/training/uploads"),
                name,
                "image/png",
                &bytes,
            )
            .await?;
        items.push(json!({"path":field(&uploaded["file"], "path")?, "displayName":name, "width":384, "height":256}));
        let asset = api
            .upload(
                &format!("{project_route}/assets"),
                name,
                "image/png",
                &bytes,
            )
            .await?;
        assets.push(field(&asset, "id")?.to_owned());
    }
    let datasets = format!("{project_route}/training/datasets");
    let dataset_name = if describer.model_id == QWEN4_35B_A3B_DESCRIBER.model_id {
        "Qwen4 describer acceptance".to_owned()
    } else {
        format!("{} acceptance", describer.display_name())
    };
    let dataset = api
        .json(
            "POST",
            &datasets,
            json!({"name": dataset_name, "modality":"image", "items":items}),
        )
        .await?;
    let batch = format!("{datasets}/{}/batch-describe-jobs", field(&dataset, "id")?);
    Ok(Inputs {
        project: project.to_owned(),
        dataset,
        batch,
        assets,
    })
}

/// (a) Install `tier` through `POST /api/v1/models/{id}/download`, run every download job it
/// queued on the CPU utility worker (where the app runs downloads), then inventory the hub.
async fn install(
    api: &Api,
    worker: &sceneworks_worker::Settings,
    root: &Path,
    describer: &TieredDescriber,
    tier: &str,
    hub: &Path,
    publisher: &str,
) -> Result<Value> {
    let entry = model_entry(describer.model_id)?;
    let job = enqueue_install(api, describer, tier, hub).await?;
    let mut downloader = worker.clone();
    downloader.huggingface_base_url = publisher.into();
    let mut ran = Vec::new();
    for _ in 0..4 {
        let Some((utility, claimed)) = claim_download(api, &downloader, describer).await? else {
            break;
        };
        let claimed_job = &claimed["job"];
        let id = field(claimed_job, "id")?.to_owned();
        let snapshot = serde_json::from_value(claimed_job.clone()).map_err(|e| e.to_string())?;
        native::run_acceptance_utility_job_with_attempt(
            &utility,
            snapshot,
            claimed["executionClaimCapability"]
                .as_str()
                .map(str::to_owned),
            Some(crate::tests::support::extract_attempt_claim(&claimed)),
        )
        .await;
        let done = api
            .json("GET", &format!("/api/v1/jobs/{id}"), Value::Null)
            .await?;
        save(root, &format!("install-job-{}.json", ran.len()), &done)?;
        require(
            done["status"] == "completed",
            format!(
                "download {id} did not complete: {} {}",
                done["message"], done["error"]
            ),
        )?;
        ran.push(json!({"id":id,"repo":done["payload"]["repo"],"variant":done["payload"]["variant"],"files":done["payload"]["files"]}));
    }
    require(
        ran.iter().any(|run| run["id"] == job["id"]),
        "the tier's own download did not run",
    )?;
    let inventory = hub_inventory(hub)?;
    let listed: BTreeMap<_, Vec<_>> = inventory
        .iter()
        .map(|(repo, files)| (repo.clone(), files.iter().map(|(_, p)| p.clone()).collect()))
        .collect();
    save(
        root,
        "install-inventory.json",
        &json!({"jobs": ran, "hub": listed}),
    )?;
    check_tier_only(&inventory, &entry, tier)?;
    check_installed_companions(&inventory, &entry, tier)?;
    let catalog = api.json("GET", "/api/v1/models", Value::Null).await?;
    let projected = catalog
        .as_array()
        .and_then(|rows| rows.iter().find(|model| model["id"] == describer.model_id))
        .ok_or_else(|| format!("{} missing from the API catalog", describer.display_name()))?;
    save(root, "installed-tier.json", projected)?;
    check_installed_variants(projected, tier)?;
    Ok(json!({"jobs": ran, "repositories": listed.keys().collect::<Vec<_>>()}))
}
/// Ask the app to install `tier` into the empty hub; the job requests exactly the tier's row.
async fn enqueue_install(
    api: &Api,
    describer: &TieredDescriber,
    tier: &str,
    hub: &Path,
) -> Result<Value> {
    let row = tier_row(&model_entry(describer.model_id)?, tier)?;
    require(hub_inventory(hub)?.is_empty(), "the hub was not empty")?;
    let job = api
        .json(
            "POST",
            &format!("/api/v1/models/{}/download", describer.model_id),
            json!({ "variant": tier }),
        )
        .await?;
    let payload = &job["payload"];
    require(
        payload["repo"] == row["repo"]
            && payload["revision"] == row["revision"]
            && payload["files"] == row["files"]
            && payload["variant"] == tier,
        format!("the install requested other files than the {tier} row: {payload}"),
    )?;
    Ok(job)
}

/// Claim the next queued job as the CPU utility worker; it must be one of `describer`'s downloads.
/// Only the utility worker reaches Hugging Face. The GPU worker stays offline, so a load can
/// never fetch a missing file behind the install's back.
async fn claim_download(
    api: &Api,
    worker: &sceneworks_worker::Settings,
    describer: &TieredDescriber,
) -> Result<Option<(sceneworks_worker::Settings, Value)>> {
    let (utility, _) = native::register_acceptance_cpu_utility_worker(worker)
        .await
        .map_err(|e| e.to_string())?;
    // The registered utility worker is keyed, so its claim presents the key the worker sends.
    let mut body = json!({"workerId": utility.worker_id});
    if let Some(key) = sceneworks_core::worker_proof::worker_key_from_env_or_file(
        &utility.credentials_dir,
        &utility.worker_id,
    )
    .map_err(|e| e.to_string())?
    {
        body["portableProofKey"] = json!(key);
    }
    let claimed = api.json("POST", "/api/v1/jobs/claim", body).await?;
    if claimed["job"].is_null() {
        return Ok(None);
    }
    let job = &claimed["job"];
    require(
        job["type"] == "model_download" && job["payload"]["modelId"] == describer.model_id,
        format!("the utility worker claimed another job: {job}"),
    )?;
    Ok(Some((utility, claimed)))
}

/// The test-only setup phase ([`setup_only`]): everything the case does before its first
/// download, against real publisher metadata, executing no model and downloading no weight.
/// The install is enqueued, its row's pinned ledger recorded by the API and every download job
/// claimed, then each is canceled unrun; (c)'s enqueue refusal and (d) run as in the full case.
/// The other platform's rows are resolved against its own real metadata too.
#[allow(clippy::too_many_arguments)]
async fn setup(
    api: &Api,
    state: &crate::AppState,
    worker: &sceneworks_worker::Settings,
    root: &Path,
    project: &str,
    describer: &TieredDescriber,
    tier: &str,
    hub: &Path,
    receipt: &mut Value,
) -> Result<()> {
    let row = tier_row(&model_entry(describer.model_id)?, tier)?;
    let job = enqueue_install(api, describer, tier, hub).await?;
    // The API records the row's ledger in the background while the download is queued.
    let mut recorded = false;
    for _ in 0..120 {
        recorded = crate::portable_admission::trusted_pinned_ledger_recorded(state, &row);
        if recorded {
            break;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    require(
        recorded,
        format!("the API recorded no pinned ledger for the {tier} row"),
    )?;
    let mut claimed = Vec::new();
    while let Some((_, next)) = claim_download(api, worker, describer).await? {
        require(
            claimed.len() < 4,
            "more downloads than the tier and its draft",
        )?;
        let next = &next["job"];
        claimed.push(json!({"id": next["id"], "repo": next["payload"]["repo"],
            "variant": next["payload"]["variant"], "files": next["payload"]["files"]}));
    }
    require(
        claimed.iter().any(|run| run["id"] == job["id"]),
        "the tier's own download was not claimable",
    )?;
    for run in &claimed {
        let id = field(run, "id")?;
        api.json("POST", &format!("/api/v1/jobs/{id}/cancel"), json!({}))
            .await?;
    }
    receipt["installEnqueued"] = json!({"job": job["id"], "claimed": claimed});
    let other = if os() == "macos" { "windows" } else { "macos" };
    let other_ledger = publisher_metadata(root, other, describer).await?;
    receipt["rowsServed"][other] = check_rows_served(&other_ledger, other, describer)?;
    let inputs = inputs(api, root, project, describer).await?;
    receipt["notInstalledRefusal"] = refuse_missing_tier(api, &inputs, describer, tier).await?;
    receipt["defaultDescriber"] = default_describer(api, &inputs).await?;
    require(
        hub_inventory(hub)?.is_empty(),
        "the setup phase wrote into the hub",
    )?;
    receipt["setupOnly"] = json!(true);
    Ok(())
}

/// The catalog lists the installed tier as installed and every other tier as not installed.
fn check_installed_variants(projected: &Value, tier: &str) -> Result<()> {
    let variants = projected["variants"].as_array().ok_or("no variants")?;
    require(
        variants
            .iter()
            .any(|variant| variant["variant"] == tier && variant["installState"] == "installed"),
        format!("the catalog does not list {tier} as installed"),
    )?;
    for variant in variants {
        let installed = variant["installState"] == "installed";
        require(
            installed == (variant["variant"] == tier),
            format!("the catalog projects {variant} after installing {tier}"),
        )?;
    }
    Ok(())
}

fn prompt_from_image(
    inputs: &Inputs,
    describer: &TieredDescriber,
    tier: &str,
    task: &str,
    assets: &[&String],
) -> Value {
    let mut body = json!({
        "projectId": inputs.project, "model": describer.repo, "variant": tier, "task": task,
        "workflow": "image",
        "modelId": if task == "image_caption" { "ideogram_4" } else { "z_image" },
    });
    if let [asset] = assets {
        body["sourceAssetId"] = json!(asset);
    } else {
        body["sourceAssetIds"] = json!(assets);
    }
    if task == "image_describe" {
        body["captionStyle"] = json!("prose");
    }
    body
}

/// (c) A tier that is not installed is refused at enqueue, in both features, with a plain message.
pub(super) async fn refuse_missing_tier(
    api: &Api,
    inputs: &Inputs,
    describer: &TieredDescriber,
    tier: &str,
) -> Result<Value> {
    let missing = describer
        .tiers
        .iter()
        .find(|other| **other != tier)
        .ok_or("no other tier")?;
    let mut refusals = Vec::new();
    for (route, body) in [
        (
            inputs.batch.as_str(),
            json!({"model": describer.repo, "variant": missing}),
        ),
        (
            "/api/v1/prompts/refine",
            prompt_from_image(
                inputs,
                describer,
                missing,
                "image_describe",
                &[&inputs.assets[0]],
            ),
        ),
    ] {
        let (status, refused) = send(api, "POST", route, body).await?;
        let detail = refused["detail"].as_str().unwrap_or_default();
        require(
            status == 409
                && detail.starts_with(&format!("The {missing} tier of Vision Describer ("))
                && detail.contains("is not installed. Download that tier"),
            format!("{route}: the uninstalled {missing} tier was not refused: {status} {refused}"),
        )?;
        refusals.push(json!({"route": route, "status": status, "detail": detail}));
    }
    let jobs = api.json("GET", &inputs.batch, Value::Null).await?;
    require(jobs == json!([]), "an uninstalled tier queued a job")?;
    Ok(json!({"tier": missing, "refusals": refusals}))
}

/// The longest a memory refusal may take on the worker: hashing even the 34 GB q4 tier takes
/// minutes.
const UNFIT_REFUSAL_MAX_MS: u64 = 30_000;

/// (c) The installed tier, on a worker that believes it has less memory than the tier's floor, is
/// refused before any weights load: the job fails with the memory message, describes nothing and
/// reports no weight-loading progress.
#[allow(clippy::too_many_arguments)]
async fn refuse_unfit_tier(
    api: &Api,
    worker: &sceneworks_worker::Settings,
    ledger: &HttpLedger,
    root: &Path,
    inputs: &Inputs,
    describer: &TieredDescriber,
    tier: &str,
) -> Result<Value> {
    let _cap = MemoryCap::set()?;
    let mut refusals = Vec::new();
    for (name, route, body) in [
        (
            "unfit-batch",
            inputs.batch.as_str(),
            json!({"model": describer.repo, "variant": tier}),
        ),
        (
            "unfit-prompt-from-image",
            "/api/v1/prompts/refine",
            prompt_from_image(
                inputs,
                describer,
                tier,
                "image_describe",
                &[&inputs.assets[0]],
            ),
        ),
    ] {
        let job = api.json("POST", route, body).await?;
        let id = field(&job, "id")?.to_owned();
        let done = execute(api, worker, &job, "failed", root, name, describer, tier).await?;
        let message = format!("{} {}", done["message"], done["error"]);
        require(
            message.contains(&format!("The {tier} tier of the "))
                && message.contains(" needs ")
                && message.contains("but this worker has"),
            format!("{name}: not refused for memory: {message}"),
        )?;
        // Refused before the source guard: no file was verified and nothing began to load, so
        // the job posted no byte progress and never entered the loading stage.
        let rows = ledger.rows.lock().unwrap().clone();
        let loads: Vec<_> = progress_messages(&rows, &id)
            .into_iter()
            .filter(|m| has_bytes(&m.to_lowercase()))
            .collect();
        let progress_route = format!("/api/v1/jobs/{id}/progress");
        let loading = rows.iter().any(|row| {
            row["route"] == progress_route.as_str() && row["request"]["stage"] == "loading_model"
        });
        require(
            loads.is_empty() && !loading,
            format!("{name}: files were verified or loaded before the refusal: {loads:?}"),
        )?;
        // And fast: the worker's own job time is far below what hashing the tier takes. With a
        // verdict already recorded for the tier the guard is fast too, so the order itself is
        // pinned by the worker's dispatcher test; this bounds the whole refusal.
        let metrics = api
            .json("GET", &format!("/api/v1/jobs/{id}/metrics"), Value::Null)
            .await?;
        let total_ms = metrics["totalMs"].as_u64();
        require(
            total_ms.is_some_and(|ms| ms < UNFIT_REFUSAL_MAX_MS),
            format!("{name}: the refusal was not fast: totalMs {total_ms:?}"),
        )?;
        if route == inputs.batch {
            let items = api
                .json(
                    "GET",
                    &format!("/api/v1/jobs/{id}/result-items"),
                    Value::Null,
                )
                .await?;
            require(
                items["total"] == 0,
                format!("{name}: an image was described"),
            )?;
        }
        let message = &done["message"];
        let error = &done["error"];
        refusals.push(json!({"job": id, "message": message, "error": error, "totalMs": total_ms}));
    }
    Ok(json!({"capGb": UNFIT_CAP_GB, "refusals": refusals}))
}

/// The worker loaded `tier`'s own folder: the result's `executionIdentity.weightsDir` ends in it
/// (either path separator).
fn ran_tier(name: &str, result: &Value, tier: &str) -> Result<()> {
    let dir = result["executionIdentity"]["weightsDir"]
        .as_str()
        .map(|dir| dir.replace('\\', "/"));
    require(
        dir.as_deref()
            .is_some_and(|dir| dir.trim_end_matches('/').ends_with(&format!("/{tier}"))),
        format!("{name}: did not load the {tier} folder: {dir:?}"),
    )
}

/// (b) Create Prompt Batch from Dataset in `mode` (Fast: thinking off, Thorough: thinking on).
/// Every row carries the describer contract's fields, the same for every describer.
#[allow(clippy::too_many_arguments)]
async fn describe_batch(
    api: &Api,
    worker: &sceneworks_worker::Settings,
    root: &Path,
    inputs: &Inputs,
    describer: &TieredDescriber,
    tier: &str,
    mode: &str,
) -> Result<Value> {
    let name = format!("batch-{mode}");
    let job = api
        .json(
            "POST",
            &inputs.batch,
            json!({"model": describer.repo, "variant": tier, "reviewMode": mode}),
        )
        .await?;
    require(
        job["payload"]["reviewMode"] == mode,
        "review mode not frozen",
    )?;
    let run = execute(api, worker, &job, "completed", root, &name, describer, tier).await?;
    let result = &run["result"];
    require(
        result["model"] == describer.repo
            && result["variant"] == tier
            && result["reviewMode"] == mode
            && result["describedCount"] == 2
            && result["failedCount"] == 0,
        format!("{name}: wrong model, tier, mode or counts: {result}"),
    )?;
    ran_tier(&name, result, tier)?;
    let page = api
        .json(
            "GET",
            &format!("/api/v1/jobs/{}/result-items", field(&job, "id")?),
            Value::Null,
        )
        .await?;
    super::sensenova_product::check_rows(&page, &inputs.dataset, 2)?;
    for row in page["items"].as_array().ok_or("no rows")? {
        for key in DESCRIBE_FIELDS {
            require(
                row[key].is_string(),
                format!("{name}: {key} is not a string"),
            )?;
        }
    }
    save(root, &format!("{name}-result-items.json"), &page)?;
    if mode == "fast" {
        save(root, "batch-result-items.json", &page)?;
    }
    Ok(json!({"job": job["id"], "reviewMode": mode, "fields": DESCRIBE_FIELDS}))
}

/// (b, E8) Prompt from image with one and several references, and Ideogram's structured caption.
/// The request itself must carry the task, and the reply must be a non-empty prompt.
#[allow(clippy::too_many_arguments)]
async fn describe_from_images(
    api: &Api,
    worker: &sceneworks_worker::Settings,
    ledger: &HttpLedger,
    root: &Path,
    inputs: &Inputs,
    describer: &TieredDescriber,
    tier: &str,
    receipt: &mut Value,
) -> Result<Value> {
    let mut runs = Vec::new();
    let both: Vec<&String> = inputs.assets.iter().collect();
    for (name, task, assets) in [
        ("prompt-from-image", "image_describe", &both[..1]),
        ("prompt-from-references", "image_describe", &both[..]),
        ("ideogram-caption", "image_caption", &both[..1]),
    ] {
        let start = ledger.sequence.load(Ordering::Relaxed);
        let job = api
            .json(
                "POST",
                "/api/v1/prompts/refine",
                prompt_from_image(inputs, describer, tier, task, assets),
            )
            .await?;
        let sent = ledger.rows.lock().unwrap().iter().any(|row| {
            row["sequence"].as_u64().is_some_and(|seq| seq >= start)
                && row["method"] == "POST"
                && row["route"] == "/api/v1/prompts/refine"
                && row["request"]["task"] == task
        });
        require(
            sent && job["payload"]["task"] == task
                && job["payload"]["model"] == describer.repo
                && job["payload"]["variant"] == tier,
            format!("{name}: the request or job lost its task, model or tier"),
        )?;
        let run = execute(api, worker, &job, "completed", root, name, describer, tier).await?;
        let result = &run["result"];
        let text = field(result, "refinedPrompt")?.trim();
        require(
            !text.contains("<think>")
                && !text.contains("<|think|>")
                && result["executionIdentity"]["model"] == describer.repo,
            format!("{name}: leaked reasoning or another model ran"),
        )?;
        ran_tier(name, result, tier)?;
        if name == "prompt-from-image" {
            require(
                super::sensenova_product::grounded(text, 0),
                format!("{name}: the prompt missed the red circle: {text}"),
            )?;
        }
        if task == "image_caption" {
            receipt["structuredCaption"] = json!(text);
        }
        runs.push(
            json!({"name": name, "task": task, "references": assets.len(), "job": job["id"]}),
        );
    }
    Ok(json!(runs))
}

/// (d) With no describer chosen, a batch names the 8B Vision Captioner. Its job is canceled
/// before any worker claims it.
pub(super) async fn default_describer(api: &Api, inputs: &Inputs) -> Result<Value> {
    let (status, job) = send(api, "POST", &inputs.batch, json!({})).await?;
    require(
        status == 201 && job["payload"]["model"] == VISION_CAPTIONER_REPO,
        format!("the default batch did not choose the Vision Captioner: {status} {job}"),
    )?;
    let id = field(&job, "id")?;
    api.json("POST", &format!("/api/v1/jobs/{id}/cancel"), json!({}))
        .await?;
    let canceled = api
        .json("GET", &format!("/api/v1/jobs/{id}"), Value::Null)
        .await?;
    require(
        canceled["status"] == "canceled",
        "the default job was not canceled",
    )?;
    let catalog = api.json("GET", "/api/v1/models", Value::Null).await?;
    require(
        catalog
            .as_array()
            .is_some_and(|rows| rows.iter().any(|row| row["id"] == DEFAULT_DESCRIBER_ID)),
        "the default describer is not in the catalog",
    )?;
    Ok(json!({"model": VISION_CAPTIONER_REPO, "catalogId": DEFAULT_DESCRIBER_ID, "job": id}))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn exercise(
    api: &Api,
    state: &crate::AppState,
    worker: &sceneworks_worker::Settings,
    ledger: &HttpLedger,
    root: &Path,
    project: &str,
    describer: &TieredDescriber,
    tier: &str,
    hub: &Path,
    receipt: &mut Value,
) -> Result<()> {
    let entry = model_entry(describer.model_id)?;
    receipt["catalogId"] = json!(describer.model_id);
    receipt["variant"] = json!(tier);
    receipt["compiledManifestSha256"] =
        json!(sha(&serde_json::to_vec(&entry).map_err(|e| e.to_string())?));
    if setup_only() {
        return setup(
            api, state, worker, root, project, describer, tier, hub, receipt,
        )
        .await;
    }
    // Install first: nothing else is queued, so the utility worker claims only the downloads.
    receipt["install"] = install(api, worker, root, describer, tier, hub, HF).await?;
    save(root, "receipt.json", receipt)?;
    let inputs = inputs(api, root, project, describer).await?;
    receipt["notInstalledRefusal"] = refuse_missing_tier(api, &inputs, describer, tier).await?;
    // Before any real load: a warm cached tier is admitted without the memory check.
    receipt["cannotFitRefusal"] =
        refuse_unfit_tier(api, worker, ledger, root, &inputs, describer, tier).await?;
    save(root, "receipt.json", receipt)?;
    receipt["batch"] = json!([
        describe_batch(api, worker, root, &inputs, describer, tier, "fast").await?,
        describe_batch(api, worker, root, &inputs, describer, tier, "thorough").await?,
    ]);
    save(root, "receipt.json", receipt)?;
    receipt["promptFromImage"] =
        describe_from_images(api, worker, ledger, root, &inputs, describer, tier, receipt).await?;
    receipt["defaultDescriber"] = default_describer(api, &inputs).await?;
    Ok(())
}

#[test]
fn the_catalog_check_requires_the_selected_tier_installed_and_no_other() {
    let row = |q4: &str, q8: &str| {
        json!({"variants": [
            {"variant": "q4", "installState": q4},
            {"variant": "q8", "installState": q8},
            {"variant": "bf16", "installState": "not_installed"},
        ]})
    };
    assert!(check_installed_variants(&row("installed", "not_installed"), "q4").is_ok());
    assert!(check_installed_variants(&row("not_installed", "not_installed"), "q4").is_err());
    assert!(check_installed_variants(&row("installed", "installed"), "q4").is_err());
    assert!(check_installed_variants(&json!({"variants": []}), "q4").is_err());
    assert!(check_installed_variants(&row("installed", "not_installed"), "bf16").is_err());
    assert!(check_installed_variants(&json!({}), "q4").is_err());
}

#[test]
fn the_hub_check_accepts_only_the_selected_tier_and_its_block_draft() {
    for (describer, expected_draft) in [
        (
            &QWEN4_35B_A3B_DESCRIBER,
            Some("SceneWorks/qwen4-35b-a3b-dflash2-domain"),
        ),
        (
            &GEMMA4_31B_DESCRIBER,
            Some("google/gemma-4-31B-it-assistant"),
        ),
        (&GEMMA4_26B_A4B_DESCRIBER, None),
    ] {
        let entry = model_entry(describer.model_id).unwrap();
        for tier in describer.tiers {
            let row = tier_row(&entry, tier).unwrap();
            let repo = row["repo"].as_str().unwrap().to_owned();
            let revision = row["revision"].as_str().unwrap().to_owned();
            let concrete = |pattern: &String| pattern.replace('*', "00001");
            let tier_files: BTreeSet<_> = patterns(&row)
                .unwrap()
                .iter()
                .map(|p| (revision.clone(), concrete(p)))
                .collect();
            let mut inventory = BTreeMap::from([(repo.clone(), tier_files.clone())]);
            check_tier_only(&inventory, &entry, tier).unwrap();
            let draft = platform_rows(&entry)
                .unwrap()
                .into_iter()
                .find(|row| row["coRequisite"] == true);
            assert_eq!(
                draft.as_ref().and_then(|row| row["repo"].as_str()),
                expected_draft,
                "{} {tier}",
                describer.model_id
            );
            if let Some(draft) = draft {
                // Before the co-requisite is installed, companion check refuses; after, both pass.
                assert!(check_installed_companions(&inventory, &entry, tier).is_err());
                inventory.insert(
                    draft["repo"].as_str().unwrap().to_owned(),
                    patterns(&draft)
                        .unwrap()
                        .iter()
                        .map(|p| (draft["revision"].as_str().unwrap().to_owned(), p.clone()))
                        .collect(),
                );
                check_tier_only(&inventory, &entry, tier).unwrap();
                check_installed_companions(&inventory, &entry, tier).unwrap();
            } else {
                // No catalog draft: companion check passes with tier-only, and any draft repo fails.
                check_installed_companions(&inventory, &entry, tier).unwrap();
                let mut with_stray_draft = inventory.clone();
                with_stray_draft.insert(
                    "google/gemma-4-31B-it-assistant".to_owned(),
                    BTreeSet::from([("0".repeat(40), "config.json".to_owned())]),
                );
                assert!(check_tier_only(&with_stray_draft, &entry, tier).is_err());
            }
            // Any file of another tier, a stray, another revision, a missing pattern or a foreign
            // repository fails.
            for other in describer.tiers.iter().filter(|other| *other != tier) {
                let mut bad = inventory.clone();
                bad.get_mut(&repo)
                    .unwrap()
                    .insert((revision.clone(), format!("{other}/config.json")));
                assert!(check_tier_only(&bad, &entry, tier).is_err(), "{other}");
            }
            for stray in [
                (revision.clone(), "README.md".to_owned()),
                ("0".repeat(40), format!("{tier}/config.json")),
            ] {
                let mut bad = inventory.clone();
                bad.get_mut(&repo).unwrap().insert(stray.clone());
                assert!(check_tier_only(&bad, &entry, tier).is_err(), "{stray:?}");
            }
            let mut bad = inventory.clone();
            let first = tier_files.iter().next().unwrap().clone();
            bad.get_mut(&repo).unwrap().remove(&first);
            assert!(check_tier_only(&bad, &entry, tier).is_err());
            let mut bad = inventory.clone();
            bad.insert("example/other".into(), BTreeSet::new());
            assert!(check_tier_only(&bad, &entry, tier).is_err());
            assert!(check_tier_only(&BTreeMap::new(), &entry, tier).is_err());
        }
    }
}

#[test]
fn the_hub_inventory_reads_snapshot_files_of_each_repository() {
    let temp = tempfile::tempdir().unwrap();
    let snapshot = temp
        .path()
        .join("models--SceneWorks--qwen4-35b-a3b-heretic-mlx/snapshots/abc/q4");
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::write(snapshot.join("config.json"), "{}").unwrap();
    std::fs::create_dir_all(temp.path().join(".locks")).unwrap();
    let inventory = hub_inventory(temp.path()).unwrap();
    assert_eq!(
        inventory,
        BTreeMap::from([(
            "SceneWorks/qwen4-35b-a3b-heretic-mlx".to_owned(),
            BTreeSet::from([("abc".to_owned(), "q4/config.json".to_owned())])
        )])
    );
}

#[tokio::test]
async fn the_q4_install_keeps_each_attempt_through_worker_completion() {
    use axum::{routing::get, Json, Router};

    let temp = tempfile::tempdir().unwrap();
    let mut settings = test_settings(&temp);
    settings.host_os = os().into();
    seed_acceptance_manifests(&settings).unwrap();
    let (_guard, hub) = fresh_qwen4_hub(&settings);

    // Serve only invented bytes for the shipped q4 and draft selectors. Never load a model.
    let mut publisher = Router::new();
    let mut publisher_ledger = PublisherLedger::new();
    let model = model_entry(QWEN4_35B_A3B_DESCRIBER.model_id).unwrap();
    for row in platform_rows(&model)
        .unwrap()
        .into_iter()
        .filter(|row| row["variant"] == "q4" || row["coRequisite"] == true)
    {
        let repo = field(&row, "repo").unwrap();
        let revision = field(&row, "revision").unwrap();
        let mut files = Vec::new();
        let mut tree = Vec::new();
        for selector in patterns(&row).unwrap() {
            let path = selector.replace('*', "fixture");
            let bytes = if path.ends_with(".safetensors.index.json") {
                br#"{"weight_map":{"w":"model-fixture.safetensors"}}"#.to_vec()
            } else if path.ends_with(".safetensors") {
                test_safetensors_bytes_with_keys(std::slice::from_ref(&path))
            } else {
                serde_json::to_vec(&json!({"fixture": path})).unwrap()
            };
            let digest = sha(&bytes);
            tree.push(
                json!({"type":"file", "path":path, "size":bytes.len(), "lfs":{"oid":digest}}),
            );
            files.push(PortableArtifactFile {
                relative_path: path.clone().into(),
                size_bytes: bytes.len() as u64,
                sha256: format!("sha256:{digest}"),
            });
            let commit = revision.to_owned();
            publisher = publisher.route(
                &format!("/{repo}/resolve/{revision}/{path}"),
                get(move || async move { ([("etag", digest), ("x-repo-commit", commit)], bytes) }),
            );
        }
        publisher_ledger.insert((repo.into(), revision.into()), files);
        publisher = publisher.route(
            &format!("/api/models/{repo}/tree/{revision}"),
            get(move || async move { Json(tree) }),
        );
    }
    let publisher_socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let publisher_url = format!("http://{}", publisher_socket.local_addr().unwrap());
    let (publisher_stop, publisher_stopped) = tokio::sync::oneshot::channel();
    let publisher_server = tokio::spawn(serve_acceptance_app(
        publisher_socket,
        publisher,
        publisher_stopped,
    ));

    let (app, state) = create_app_with_state(settings.clone()).unwrap();
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    configure_metadata(&state, publisher_ledger);
    let ledger = HttpLedger::default();
    let tap = ledger.clone();
    let app = app.layer(axum::middleware::from_fn(move |request, next| {
        record_http(tap.clone(), request, next)
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(serve_acceptance_app(listener, app, stopped));
    let worker = super::super::moss_training_acceptance::worker_settings(
        url.clone(),
        &settings,
        "cpu".into(),
    );
    let api = Api {
        client: reqwest::Client::builder().no_proxy().build().unwrap(),
        url,
    };
    let outcome = install(
        &api,
        &worker,
        temp.path(),
        &QWEN4_35B_A3B_DESCRIBER,
        "q4",
        &hub,
        &publisher_url,
    )
    .await;
    stop.send(()).unwrap();
    publisher_stop.send(()).unwrap();
    server.await.unwrap().unwrap();
    publisher_server.await.unwrap().unwrap();

    let install = outcome.unwrap();
    let jobs = install["jobs"].as_array().unwrap();
    assert_eq!(jobs.len(), 2, "{install}");
    let events = ledger.rows.lock().unwrap();
    for job in jobs {
        let id = field(job, "id").unwrap();
        let claim = events
            .iter()
            .find(|event| {
                event["route"] == "/api/v1/jobs/claim" && event["response"]["job"]["id"] == id
            })
            .unwrap();
        let attempt = field(&claim["response"], "attemptId").unwrap();
        let path = format!("/api/v1/jobs/{id}/progress");
        let progress: Vec<_> = events
            .iter()
            .filter(|event| event["route"] == path)
            .collect();
        assert!(progress
            .iter()
            .any(|event| event["request"]["status"] == "downloading"));
        assert!(progress
            .iter()
            .any(|event| event["request"]["status"] == "completed"));
        assert!(
            progress.iter().all(|event| {
                event["httpStatus"] == 200 && event["request"]["attemptId"] == attempt
            }),
            "{progress:?}"
        );
    }
}

/// The enqueue-time checks of (c) and (d) against the real routes on an empty hub with one staged
/// tier. No worker, no model and no network: admission reads the offline test ledger.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn refusals_and_the_default_describer_without_a_model() {
    for describer in [
        &QWEN4_35B_A3B_DESCRIBER,
        &GEMMA4_31B_DESCRIBER,
        &GEMMA4_26B_A4B_DESCRIBER,
    ] {
        let temp = tempfile::tempdir().unwrap();
        let mut settings = test_settings(&temp);
        settings.host_os = os().into();
        seed_acceptance_manifests(&settings).unwrap();
        let (_guard, hub) = fresh_qwen4_hub(&settings);
        // Stage q4 exactly where its download leaves it: one file per selector.
        let row = tier_row(&model_entry(describer.model_id).unwrap(), "q4").unwrap();
        let cache =
            huggingface_repo_cache_path(&settings.data_dir, row["repo"].as_str().unwrap()).unwrap();
        assert!(cache.starts_with(&hub));
        let revision = row["revision"].as_str().unwrap();
        std::fs::create_dir_all(cache.join("refs")).unwrap();
        std::fs::write(cache.join("refs/main"), revision).unwrap();
        for selector in patterns(&row).unwrap() {
            let file = selector.replace('*', "fixture");
            let path = cache.join("snapshots").join(revision).join(&file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let body = if file.ends_with(".safetensors.index.json") {
                json!({ "weight_map": { "w": "model-fixture.safetensors" } }).to_string()
            } else {
                "fixture".to_owned()
            };
            std::fs::write(path, body).unwrap();
        }
        let app = create_app(settings).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = stopped.await;
                })
                .await
        });
        let api = Api {
            client: reqwest::Client::builder().no_proxy().build().unwrap(),
            url,
        };
        let outcome = async {
            let project = api
                .json(
                    "POST",
                    "/api/v1/projects",
                    json!({"name": format!("{} refusals", describer.display_name())}),
                )
                .await?;
            let inputs = inputs(&api, temp.path(), field(&project, "id")?, describer).await?;
            let refused = refuse_missing_tier(&api, &inputs, describer, "q4").await?;
            let default = default_describer(&api, &inputs).await?;
            Ok::<_, String>((refused, default))
        }
        .await;
        let _ = stop.send(());
        server.await.unwrap().unwrap();
        let (refused, default) = outcome.unwrap();
        assert_eq!(refused["tier"], "q8", "{}", describer.model_id);
        assert_eq!(
            default["catalogId"], DEFAULT_DESCRIBER_ID,
            "{}",
            describer.model_id
        );
    }
}

#[test]
fn the_publisher_ledger_serves_globs_and_whole_repositories_like_the_hub() {
    let file = |path: &str| PortableArtifactFile {
        relative_path: path.into(),
        size_bytes: 1,
        sha256: format!("sha256:{}", "0".repeat(64)),
    };
    let key = ("o/r".to_owned(), "a".repeat(40));
    let ledger = PublisherLedger::from([(
        key.clone(),
        vec![
            file("q4/config.json"),
            file("q4/model-00001.safetensors"),
            file("q4/model-00002.safetensors"),
            file("q8/model-00001.safetensors"),
            file("README.md"),
        ],
    )]);
    let names = |selectors: &[&str]| {
        let selectors: Vec<String> = selectors.iter().map(|s| (*s).to_owned()).collect();
        serve(&ledger, &key.0, &key.1, &selectors).map(|files| {
            files
                .iter()
                .map(|f| f.relative_path.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
        })
    };
    assert_eq!(
        names(&["q4/config.json", "q4/model-*.safetensors"]).unwrap(),
        [
            "q4/config.json",
            "q4/model-00001.safetensors",
            "q4/model-00002.safetensors"
        ]
    );
    // A row without `files` asks for the whole repository.
    assert_eq!(names(&["*"]).unwrap().len(), 5);
    assert!(names(&["q4/ngram-table-*.safetensors"]).is_err());
    assert!(names(&[]).is_err());
    assert!(serve(&ledger, "o/other", &key.1, &["*".to_owned()]).is_err());
    assert_eq!(row_selectors(&json!({"files": []})).unwrap(), ["*"]);
    assert_eq!(
        row_selectors(&json!({"files": ["q4/*"]})).unwrap(),
        ["q4/*"]
    );
}
