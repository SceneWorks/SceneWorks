//! SW-F394 AT5: Qwen4-35B-A3B as an image describer, through the real API and the native worker.
//! Entered only from the ignored `qwen4` parent test (dispatch-only workflow, never ordinary CI).
//!
//! (a) The tier installs through the app's own install path into an empty, run-owned hub, and the
//!     hub then holds that tier's files and the tier-agnostic block draft only.
//! (b) Create Prompt Batch from Dataset runs Fast and Thorough; Prompt from image (`image_describe`,
//!     one and several references) and Ideogram's structured caption (`image_caption`) run too.
//! (c) A tier that is not installed is refused at enqueue; the installed tier is refused before
//!     its weights load when the worker's memory is capped below its floor.
//! (d) With no describer chosen, a batch describes with the 8B Vision Captioner.
use super::*;
use sceneworks_core::dataset_batch_describe::{
    DESCRIBE_FIELDS, QWEN4_35B_A3B_DESCRIBER as DESCRIBER, VISION_CAPTIONER_REPO,
};
use sceneworks_core::model_artifacts::artifact_selection::pattern_matches;
use sceneworks_core::model_artifacts::portable_binding::{
    resolve_pinned_hf_files, PortableArtifactFile, PortableRouteBinding, PortableSourceIdentity,
};
use std::collections::{BTreeMap, BTreeSet};

const MODEL_ID: &str = DESCRIBER.model_id;
/// The default describer's catalog id (the web app's `VISION_CAPTION_MODEL_ID`).
const DEFAULT_DESCRIBER_ID: &str = "vision_caption_qwen3vl_8b";
const HF: &str = "https://huggingface.co";
/// The memory the worker believes it has while the cannot-fit refusal is checked, below every
/// tier's floor on both lanes. The existing small-machine emulation caps carry it.
const UNFIT_CAP_GB: &str = "4";

fn os() -> &'static str {
    std::env::consts::OS
}

fn on_this_os(row: &Value) -> bool {
    row["platforms"]
        .as_array()
        .is_none_or(|platforms| platforms.iter().any(|platform| platform == os()))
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
    Ok(entry["downloads"]
        .as_array()
        .ok_or("missing downloads")?
        .iter()
        .filter(|row| on_this_os(row))
        .cloned()
        .collect())
}

/// The run-owned empty hub the install writes into. Hold the guard for the whole run.
pub(super) fn fresh_hub(
    settings: &Settings,
) -> (
    sceneworks_core::hf_home::test_support::CacheRootGuard,
    PathBuf,
) {
    let hub = settings.data_dir.join("qwen4-fresh-hub");
    assert!(!hub.exists(), "fresh hub required");
    std::fs::create_dir_all(&hub).expect("owned hub");
    let guard = sceneworks_core::hf_home::test_support::CacheRootGuard::new(
        settings.data_dir.clone(),
        hub.clone(),
    );
    (guard, hub)
}

/// Real publisher metadata for every row this platform may admit (each Qwen4 tier, its block
/// draft, and the default describer's rows), fetched before the app exists. Metadata only: tree
/// listings, LFS ids and the hashes of small non-LFS files.
pub(super) async fn publisher_metadata(
    root: &Path,
) -> Result<BTreeMap<(String, String), Vec<PortableArtifactFile>>> {
    let mut rows = platform_rows(&model_entry(MODEL_ID)?)?;
    rows.extend(platform_rows(&model_entry(DEFAULT_DESCRIBER_ID)?)?);
    let client = reqwest::Client::new();
    let mut ledger: BTreeMap<(String, String), Vec<PortableArtifactFile>> = BTreeMap::new();
    for row in rows {
        let (repo, revision) = (field(&row, "repo")?, field(&row, "revision")?);
        let selectors = patterns(&row)?;
        let files = resolve_pinned_hf_files(&client, HF, None, repo, revision, &selectors)
            .await
            .map_err(|e| format!("{repo}@{revision}: {e}"))?;
        let entries = ledger
            .entry((repo.to_owned(), revision.to_owned()))
            .or_default();
        for file in files {
            if !entries.contains(&file) {
                entries.push(file);
            }
        }
    }
    let evidence: Vec<_> = ledger
        .iter()
        .map(|((repo, rev), files)| json!({"repo":repo,"revision":rev,"files":files}))
        .collect();
    save(root, "publisher-metadata.json", &json!(evidence))?;
    Ok(ledger)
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

fn check_binding(route: &PortableRouteBinding, tier: &str) -> Result<()> {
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
        .find(|model| model.model_id == MODEL_ID)
        .ok_or("worker route did not select Qwen4")?;
    let row = tier_row(&model_entry(MODEL_ID)?, tier)?;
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
async fn execute(
    api: &Api,
    worker: &sceneworks_worker::Settings,
    job: &Value,
    status: &str,
    root: &Path,
    name: &str,
    tier: &str,
) -> Result<Value> {
    let id = field(job, "id")?;
    native::run_bound_acceptance_job(worker, id, |route| {
        let route = route.ok_or("model-bearing job has no binding")?;
        check_binding(route, tier)?;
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

/// The inputs both features read: a dataset of the two fixture scenes and both as project assets.
pub(super) struct Inputs {
    project: String,
    dataset: Value,
    batch: String,
    assets: Vec<String>,
}

pub(super) async fn inputs(api: &Api, root: &Path, project: &str) -> Result<Inputs> {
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
    let dataset = api
        .json(
            "POST",
            &datasets,
            json!({"name":"Qwen4 describer acceptance","modality":"image","items":items}),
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
    tier: &str,
    hub: &Path,
) -> Result<Value> {
    let entry = model_entry(MODEL_ID)?;
    let row = tier_row(&entry, tier)?;
    require(hub_inventory(hub)?.is_empty(), "the hub was not empty")?;
    let job = api
        .json(
            "POST",
            &format!("/api/v1/models/{MODEL_ID}/download"),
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
    // Only the utility worker reaches Hugging Face. The GPU worker stays offline, so a load can
    // never fetch a missing file behind the install's back.
    let mut downloader = worker.clone();
    downloader.huggingface_base_url = HF.into();
    let mut ran = Vec::new();
    for _ in 0..4 {
        let (utility, _) = native::register_acceptance_cpu_utility_worker(&downloader)
            .await
            .map_err(|e| e.to_string())?;
        let claimed = api
            .json(
                "POST",
                "/api/v1/jobs/claim",
                json!({"workerId": utility.worker_id}),
            )
            .await?;
        if claimed["job"].is_null() {
            break;
        }
        let claimed_job = &claimed["job"];
        require(
            claimed_job["type"] == "model_download"
                && claimed_job["payload"]["modelId"] == MODEL_ID,
            format!("the utility worker claimed another job: {claimed_job}"),
        )?;
        let id = field(claimed_job, "id")?.to_owned();
        let snapshot = serde_json::from_value(claimed_job.clone()).map_err(|e| e.to_string())?;
        native::run_acceptance_utility_job(
            &utility,
            snapshot,
            claimed["executionClaimCapability"]
                .as_str()
                .map(str::to_owned),
        )
        .await;
        let done = api
            .json("GET", &format!("/api/v1/jobs/{id}"), Value::Null)
            .await?;
        save(root, &format!("install-job-{}.json", ran.len()), &done)?;
        require(
            done["status"] == "completed",
            format!("download {id} did not complete: {}", done["message"]),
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
    let catalog = api.json("GET", "/api/v1/models", Value::Null).await?;
    let projected = catalog
        .as_array()
        .and_then(|rows| rows.iter().find(|model| model["id"] == MODEL_ID))
        .ok_or("Qwen4 missing from the API catalog")?;
    save(root, "installed-tier.json", projected)?;
    check_installed_variants(projected, tier)?;
    Ok(json!({"jobs": ran, "repositories": listed.keys().collect::<Vec<_>>()}))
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

fn prompt_from_image(inputs: &Inputs, tier: &str, task: &str, assets: &[&String]) -> Value {
    let mut body = json!({
        "projectId": inputs.project, "model": DESCRIBER.repo, "variant": tier, "task": task,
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
pub(super) async fn refuse_missing_tier(api: &Api, inputs: &Inputs, tier: &str) -> Result<Value> {
    let missing = DESCRIBER
        .tiers
        .iter()
        .find(|other| **other != tier)
        .ok_or("no other tier")?;
    let mut refusals = Vec::new();
    for (route, body) in [
        (
            inputs.batch.as_str(),
            json!({"model": DESCRIBER.repo, "variant": missing}),
        ),
        (
            "/api/v1/prompts/refine",
            prompt_from_image(inputs, missing, "image_describe", &[&inputs.assets[0]]),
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

/// (c) The installed tier, on a worker that believes it has less memory than the tier's floor, is
/// refused before any weights load: the job fails with the memory message, describes nothing and
/// reports no weight-loading progress.
async fn refuse_unfit_tier(
    api: &Api,
    worker: &sceneworks_worker::Settings,
    ledger: &HttpLedger,
    root: &Path,
    inputs: &Inputs,
    tier: &str,
) -> Result<Value> {
    let _cap = MemoryCap::set()?;
    let mut refusals = Vec::new();
    for (name, route, body) in [
        (
            "unfit-batch",
            inputs.batch.as_str(),
            json!({"model": DESCRIBER.repo, "variant": tier}),
        ),
        (
            "unfit-prompt-from-image",
            "/api/v1/prompts/refine",
            prompt_from_image(inputs, tier, "image_describe", &[&inputs.assets[0]]),
        ),
    ] {
        let job = api.json("POST", route, body).await?;
        let id = field(&job, "id")?.to_owned();
        let done = execute(api, worker, &job, "failed", root, name, tier).await?;
        let message = format!("{} {}", done["message"], done["error"]);
        require(
            message.contains(&format!("The {tier} tier of the "))
                && message.contains(" needs ")
                && message.contains("but this worker has"),
            format!("{name}: not refused for memory: {message}"),
        )?;
        let loads: Vec<_> = progress_messages(&ledger.rows.lock().unwrap(), &id)
            .into_iter()
            .filter(|m| has_bytes(&m.to_lowercase()))
            .collect();
        require(
            loads.is_empty(),
            format!("{name}: weights loaded before the refusal: {loads:?}"),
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
        refusals.push(json!({"job": id, "message": done["message"], "error": done["error"]}));
    }
    Ok(json!({"capGb": UNFIT_CAP_GB, "refusals": refusals}))
}

/// (b) Create Prompt Batch from Dataset in `mode` (Fast: thinking off, Thorough: thinking on).
/// Every row carries the describer contract's fields, the same for every describer.
async fn describe_batch(
    api: &Api,
    worker: &sceneworks_worker::Settings,
    root: &Path,
    inputs: &Inputs,
    tier: &str,
    mode: &str,
) -> Result<Value> {
    let name = format!("batch-{mode}");
    let job = api
        .json(
            "POST",
            &inputs.batch,
            json!({"model": DESCRIBER.repo, "variant": tier, "reviewMode": mode}),
        )
        .await?;
    require(
        job["payload"]["reviewMode"] == mode,
        "review mode not frozen",
    )?;
    let run = execute(api, worker, &job, "completed", root, &name, tier).await?;
    let result = &run["result"];
    require(
        result["model"] == DESCRIBER.repo
            && result["variant"] == tier
            && result["reviewMode"] == mode
            && result["describedCount"] == 2
            && result["failedCount"] == 0,
        format!("{name}: wrong model, tier, mode or counts: {result}"),
    )?;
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
                prompt_from_image(inputs, tier, task, assets),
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
                && job["payload"]["model"] == DESCRIBER.repo
                && job["payload"]["variant"] == tier,
            format!("{name}: the request or job lost its task, model or tier"),
        )?;
        let run = execute(api, worker, &job, "completed", root, name, tier).await?;
        let result = &run["result"];
        let text = field(result, "refinedPrompt")?.trim();
        require(
            !text.contains("<think>") && result["executionIdentity"]["variant"] == tier,
            format!("{name}: leaked reasoning or another tier ran"),
        )?;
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
    worker: &sceneworks_worker::Settings,
    ledger: &HttpLedger,
    root: &Path,
    project: &str,
    tier: &str,
    hub: &Path,
    receipt: &mut Value,
) -> Result<()> {
    let entry = model_entry(MODEL_ID)?;
    receipt["catalogId"] = json!(MODEL_ID);
    receipt["variant"] = json!(tier);
    receipt["compiledManifestSha256"] =
        json!(sha(&serde_json::to_vec(&entry).map_err(|e| e.to_string())?));
    // Install first: nothing else is queued, so the utility worker claims only the downloads.
    receipt["install"] = install(api, worker, root, tier, hub).await?;
    save(root, "receipt.json", receipt)?;
    let inputs = inputs(api, root, project).await?;
    receipt["notInstalledRefusal"] = refuse_missing_tier(api, &inputs, tier).await?;
    // Before any real load: a warm cached tier is admitted without the memory check.
    receipt["cannotFitRefusal"] =
        refuse_unfit_tier(api, worker, ledger, root, &inputs, tier).await?;
    save(root, "receipt.json", receipt)?;
    receipt["batch"] = json!([
        describe_batch(api, worker, root, &inputs, tier, "fast").await?,
        describe_batch(api, worker, root, &inputs, tier, "thorough").await?,
    ]);
    save(root, "receipt.json", receipt)?;
    receipt["promptFromImage"] =
        describe_from_images(api, worker, ledger, root, &inputs, tier, receipt).await?;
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
    let entry = model_entry(MODEL_ID).unwrap();
    for tier in DESCRIBER.tiers {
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
        // The block draft downloads with every tier.
        let draft = platform_rows(&entry)
            .unwrap()
            .into_iter()
            .find(|row| row["coRequisite"] == true)
            .unwrap();
        inventory.insert(
            draft["repo"].as_str().unwrap().to_owned(),
            patterns(&draft)
                .unwrap()
                .iter()
                .map(|p| (draft["revision"].as_str().unwrap().to_owned(), p.clone()))
                .collect(),
        );
        check_tier_only(&inventory, &entry, tier).unwrap();
        // Any file of another tier, a stray, another revision, a missing pattern or a foreign
        // repository fails.
        for other in DESCRIBER.tiers.iter().filter(|other| *other != tier) {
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

/// The enqueue-time checks of (c) and (d) against the real routes on an empty hub with one staged
/// tier. No worker, no model and no network: admission reads the offline test ledger.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn refusals_and_the_default_describer_without_a_model() {
    let temp = tempfile::tempdir().unwrap();
    let mut settings = test_settings(&temp);
    settings.host_os = os().into();
    super::super::moss_training_acceptance::seed_acceptance_manifests(&settings).unwrap();
    let (_guard, hub) = fresh_hub(&settings);
    // Stage q4 exactly where its download leaves it: one file per selector.
    let row = tier_row(&model_entry(MODEL_ID).unwrap(), "q4").unwrap();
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
            .json("POST", "/api/v1/projects", json!({"name":"Qwen4 refusals"}))
            .await?;
        let inputs = inputs(&api, temp.path(), field(&project, "id")?).await?;
        let refused = refuse_missing_tier(&api, &inputs, "q4").await?;
        let default = default_describer(&api, &inputs).await?;
        Ok::<_, String>((refused, default))
    }
    .await;
    let _ = stop.send(());
    server.await.unwrap().unwrap();
    let (refused, default) = outcome.unwrap();
    assert_eq!(refused["tier"], "q8");
    assert_eq!(default["catalogId"], DEFAULT_DESCRIBER_ID);
}
