//! SW-6058: `ref_mod_import` against a local fake Hugging Face / URL server (no network, no model):
//! explicit repo files with a legacy sidecar, an oversized file refused from the tree listing
//! without downloading, a file missing from the repo, URL sources (a RefMod and a RefLoRA bundle),
//! project-scoped publication, all-refused failure, cancel, and payload validation.

use super::*;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use sceneworks_core::refmod::fixtures::{
    community_refmod, reflora_bundle, small_meta, small_refmod,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const REPO: &str = "someone/h3-refmods";
/// The commit the fake Hub resolves `main` to.
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const NEW_COMMIT: &str = "123456789abcdef0123456789abcdef012345678";

#[derive(Clone, Default)]
struct Fake {
    /// Repo-relative path → bytes, plus the declared size (a huge file is declared, never served).
    repo: Arc<HashMap<String, (Vec<u8>, u64)>>,
    /// URL path → bytes.
    urls: Arc<HashMap<String, Vec<u8>>>,
    requests: Arc<Mutex<Vec<String>>>,
    posts: Arc<Mutex<Vec<Value>>>,
    cancel: Arc<AtomicBool>,
    fail_partial: Arc<AtomicBool>,
    revision: Arc<Mutex<Option<String>>>,
    jobs: Arc<Mutex<HashMap<String, Value>>>,
}

fn job_json(id: &str, cancel: bool) -> Value {
    json!({"id": id, "type": "ref_mod_import", "status": "running", "projectId": null,
        "projectName": null, "payload": {}, "result": {}, "requestedGpu": "auto",
        "assignedGpu": null, "workerId": "test-worker", "progress": 0.1, "stage": "importing",
        "message": "running", "error": null, "etaSeconds": null, "elapsedSeconds": null,
        "attempts": 1, "sourceJobId": null, "duplicateOfJobId": null, "cancelRequested": cancel,
        "createdAt": "2026-12-01T00:00:00Z", "updatedAt": "2026-12-01T00:00:00Z",
        "startedAt": null, "completedAt": null, "canceledAt": null, "lastHeartbeatAt": null})
}

fn serve_bytes(method: &Method, bytes: &[u8]) -> Response {
    let mut response = if method == Method::HEAD {
        Response::new(Body::empty())
    } else {
        bytes.to_vec().into_response()
    };
    response.headers_mut().insert(
        header::CONTENT_LENGTH,
        header::HeaderValue::from_str(&bytes.len().to_string()).unwrap(),
    );
    response
}

async fn hf_and_urls(State(fake): State<Fake>, request: Request) -> Response {
    let path = request.uri().path().to_owned();
    let range = request
        .headers()
        .get(header::RANGE)
        .and_then(|value| value.to_str().ok());
    let range_description = range.map(|value| format!(" {value}")).unwrap_or_default();
    fake.requests
        .lock()
        .unwrap()
        .push(format!("{} {path}{range_description}", request.method()));
    let revision = fake
        .revision
        .lock()
        .unwrap()
        .clone()
        .unwrap_or_else(|| COMMIT.to_owned());
    if path == format!("/api/models/{REPO}/revision/main") {
        return axum::Json(json!({"sha": revision})).into_response();
    }
    if path == format!("/api/models/{REPO}/tree/main")
        || path == format!("/api/models/{REPO}/tree/{COMMIT}")
        || path == format!("/api/models/{REPO}/tree/{NEW_COMMIT}")
    {
        let entries = fake
            .repo
            .iter()
            .map(|(file, (_, size))| json!({"type": "file", "path": file, "size": size}))
            .collect::<Vec<_>>();
        return axum::Json(Value::Array(entries)).into_response();
    }
    if let Some(file) = path
        .strip_prefix(&format!("/{REPO}/resolve/main/"))
        .or_else(|| path.strip_prefix(&format!("/{REPO}/resolve/{COMMIT}/")))
        .or_else(|| path.strip_prefix(&format!("/{REPO}/resolve/{NEW_COMMIT}/")))
    {
        return match fake.repo.get(file) {
            Some((bytes, _)) if request.method() == Method::GET => {
                if fake.fail_partial.load(Ordering::SeqCst) && file == "h3/legacy.safetensors" {
                    if range.is_some() {
                        StatusCode::SERVICE_UNAVAILABLE.into_response()
                    } else {
                        serve_bytes(request.method(), &bytes[..bytes.len() / 2])
                    }
                } else if let Some(start) = range
                    .and_then(|value| value.strip_prefix("bytes="))
                    .and_then(|value| value.strip_suffix('-'))
                    .and_then(|value| value.parse::<usize>().ok())
                {
                    let mut response = serve_bytes(request.method(), &bytes[start..]);
                    *response.status_mut() = StatusCode::PARTIAL_CONTENT;
                    response.headers_mut().insert(
                        header::CONTENT_RANGE,
                        header::HeaderValue::from_str(&format!(
                            "bytes {start}-{}/{}",
                            bytes.len() - 1,
                            bytes.len()
                        ))
                        .unwrap(),
                    );
                    response
                } else {
                    serve_bytes(request.method(), bytes)
                }
            }
            Some((bytes, _)) => serve_bytes(request.method(), bytes),
            None => StatusCode::NOT_FOUND.into_response(),
        };
    }
    match fake.urls.get(&path) {
        Some(bytes) => serve_bytes(request.method(), bytes),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn spawn(fake: Fake) -> String {
    let app = crate::tests::test_api_stub::routes(
        |fake: &Fake, id, _| {
            fake.jobs
                .lock()
                .unwrap()
                .get(id)
                .cloned()
                .unwrap_or_else(|| job_json(id, fake.cancel.load(Ordering::SeqCst)))
        },
        |fake, _, body| fake.posts.lock().unwrap().push(body),
        |_, id| {
            json!({"id": id, "gpuId": "cpu", "gpuName": null, "status": "busy",
            "currentJobId": null, "capabilities": [], "loadedModels": [],
            "registeredAt": "2026-12-01T00:00:00Z", "lastSeenAt": "2026-12-01T00:00:00Z"})
        },
    )
    .fallback(hf_and_urls)
    .with_state(fake);
    crate::tests::test_api_stub::serve(app).await
}

struct Harness {
    _temp: tempfile::TempDir,
    settings: Settings,
    api: ApiClient,
    fake: Fake,
    base_url: String,
}

async fn harness(fake: Fake) -> Harness {
    let temp = tempfile::tempdir().unwrap();
    let base_url = spawn(fake.clone()).await;
    let mut settings = crate::tests::test_settings(base_url.clone(), None);
    settings.api_url = base_url.clone();
    settings.data_dir = temp.path().join("data");
    settings.config_dir = temp.path().join("config");
    let api = ApiClient::new(&settings);
    Harness {
        _temp: temp,
        settings,
        api,
        fake,
        base_url,
    }
}

fn job(id: &str, payload: Value) -> JobSnapshot {
    let mut snapshot = job_json(id, false);
    snapshot["payload"] = payload;
    serde_json::from_value(snapshot).unwrap()
}

impl Harness {
    async fn run(&self, job: &JobSnapshot) -> WorkerResult<()> {
        run_ref_mod_import_job(&self.api, &self.settings, &reqwest::Client::new(), job).await
    }

    fn last_post(&self) -> Value {
        self.fake.posts.lock().unwrap().last().cloned().unwrap()
    }
}

fn repo_fake() -> Fake {
    let mut legacy_meta = small_meta("legacy", "a red coat");
    legacy_meta["mode"] = json!("pooled");
    let mut repo = HashMap::new();
    let adele = community_refmod("minimaxh3_adele_v1_refmod");
    repo.insert(
        "h3/adele.safetensors".to_owned(),
        (adele.clone(), adele.len() as u64),
    );
    let legacy = small_refmod(None, [1, 2, 4], "F16", 3);
    repo.insert(
        "h3/legacy.safetensors".to_owned(),
        (legacy.clone(), legacy.len() as u64),
    );
    let sidecar = legacy_meta.to_string().into_bytes();
    repo.insert(
        "h3/legacy.json".to_owned(),
        (sidecar.clone(), sidecar.len() as u64),
    );
    // Declared 150 MB in the tree: refused before any byte is requested.
    repo.insert(
        "h3/aaliyah_reflora.safetensors".to_owned(),
        (Vec::new(), 150_176_144),
    );
    repo.insert("notes.md".to_owned(), (b"notes".to_vec(), 5));
    Fake {
        repo: Arc::new(repo),
        ..Fake::default()
    }
}

#[tokio::test]
async fn failed_refmod_import_retry_reuses_same_commit_completed_files_and_partial() {
    for (new_commit, changed_source) in [(false, false), (true, false), (false, true)] {
        let h = harness(repo_fake()).await;
        let payload = json!({"items": [
            {"refModId": "refmod_retry1", "repo": REPO, "file": "h3/adele.safetensors"},
            {"refModId": "refmod_retry2", "repo": REPO, "file": "h3/legacy.safetensors"},
        ]});
        let original = job("job_retry_original", payload);
        h.fake.fail_partial.store(true, Ordering::SeqCst);
        assert!(h.run(&original).await.is_err());
        let partial_len = h.fake.repo["h3/legacy.safetensors"].0.len() / 2;
        let first = h.fake.requests.lock().unwrap().clone();
        assert!(
            first.iter().any(|request| request.contains(&format!(
                "/resolve/{COMMIT}/h3/legacy.safetensors bytes={partial_len}-"
            ))),
            "the first transfer must actually leave a resumable partial: {first:?}"
        );
        let mut failed = serde_json::to_value(&original).unwrap();
        failed["status"] = json!("failed");
        h.fake
            .jobs
            .lock()
            .unwrap()
            .insert(original.id.clone(), failed);
        h.fake.fail_partial.store(false, Ordering::SeqCst);
        if new_commit {
            *h.fake.revision.lock().unwrap() = Some(NEW_COMMIT.to_owned());
        }
        h.fake.requests.lock().unwrap().clear();
        let mut retry = original.clone();
        retry.id = "job_retry_next".into();
        retry.source_job_id = Some(original.id.clone());
        retry.attempts += 1;
        if changed_source {
            retry.payload.get_mut("items").unwrap()[0]["file"] = json!("h3/legacy.safetensors");
        }
        h.run(&retry).await.unwrap();
        assert_eq!(h.last_post()["status"], "completed");
        let requests = h.fake.requests.lock().unwrap().clone();
        if new_commit {
            let adele = format!("GET /{REPO}/resolve/{NEW_COMMIT}/h3/adele.safetensors");
            let legacy = format!("GET /{REPO}/resolve/{NEW_COMMIT}/h3/legacy.safetensors");
            assert!(
                requests.contains(&adele),
                "new commit must download completed file again: {requests:?}"
            );
            assert!(
                requests.contains(&legacy),
                "new commit cannot resume old partial: {requests:?}"
            );
        } else if changed_source {
            let legacy = format!("GET /{REPO}/resolve/{COMMIT}/h3/legacy.safetensors");
            assert_eq!(
                requests
                    .iter()
                    .filter(|request| *request == &legacy)
                    .count(),
                2,
                "changed items cannot inherit the prior attempt's partial: {requests:?}"
            );
            assert!(!requests.iter().any(|request| request.contains("bytes=")));
        } else {
            assert!(
                !requests.iter().any(|request| request.starts_with("GET ")
                    && request.contains("/resolve/")
                    && request.contains("/h3/adele.safetensors")),
                "completed immutable file must be reused: {requests:?}"
            );
            assert!(
                requests.contains(&format!(
                    "GET /{REPO}/resolve/{COMMIT}/h3/legacy.safetensors bytes={partial_len}-"
                )),
                "partial file must resume at its saved offset: {requests:?}"
            );
        }
        let cache = h
            .settings
            .data_dir
            .join(sceneworks_core::refmod::REFMOD_DOWNLOAD_CACHE_DIR);
        assert!(!cache.join(&retry.id).exists());
        // With altered input the previous attempt remains isolated for ordinary cache maintenance.
        assert_eq!(cache.join(&original.id).exists(), changed_source);
    }
}

#[tokio::test]
async fn explicit_repo_files_import_with_sidecars_and_per_file_outcomes() {
    let h = harness(repo_fake()).await;
    let ids = ["refmod_a1", "refmod_a2", "refmod_a3", "refmod_a4"];
    let files = [
        "h3/adele.safetensors",
        "h3/legacy.safetensors",
        "h3/aaliyah_reflora.safetensors",
        "h3/missing.safetensors",
    ];
    let items = ids
        .iter()
        .zip(files)
        .map(|(id, file)| json!({"refModId": id, "repo": REPO, "file": file}))
        .collect::<Vec<_>>();
    h.run(&job("job_r1", json!({"items": items})))
        .await
        .unwrap();
    let post = h.last_post();
    assert_eq!(post["status"], "completed", "{post}");
    let outcomes = post["result"]["items"].as_array().unwrap();
    let statuses: Vec<_> = outcomes
        .iter()
        .map(|item| {
            (
                item["refModId"].as_str().unwrap(),
                item["status"].as_str().unwrap(),
                item["code"].as_str().unwrap_or(""),
            )
        })
        .collect();
    assert_eq!(
        statuses,
        vec![
            ("refmod_a1", "imported", ""),
            ("refmod_a2", "imported", ""),
            ("refmod_a3", "rejected", "oversized"),
            ("refmod_a4", "rejected", "not_found"),
        ]
    );
    // Published in the global library, digests as reported; the legacy sidecar supplied metadata.
    for outcome in &outcomes[..2] {
        let id = outcome["refModId"].as_str().unwrap();
        let path = sceneworks_core::refmod::refmod_artifact_path(&h.settings.data_dir, id).unwrap();
        assert_eq!(
            sceneworks_core::hashing::sha256_file(&path).unwrap(),
            outcome["artifactSha256"].as_str().unwrap()
        );
    }
    assert_eq!(outcomes[0]["import"]["repo"], REPO);
    assert_eq!(outcomes[0]["import"]["file"], "h3/adele.safetensors");
    // SW-6062: the provenance names the commit the bytes came from, not the moving branch.
    assert_eq!(outcomes[0]["import"]["revision"], COMMIT);
    assert_eq!(outcomes[0]["import"]["requestedRevision"], "main");
    assert_eq!(outcomes[1]["import"]["metadataSource"], "sidecar");
    assert_eq!(outcomes[1]["import"]["modeAlias"], "pooled");
    assert!(outcomes[2]["error"]
        .as_str()
        .unwrap()
        .contains("RefLoRA bundle"));
    // Never a whole-repo snapshot: the oversized file and unlisted files were not downloaded.
    let requests = h.fake.requests.lock().unwrap().clone();
    assert!(
        requests
            .iter()
            .any(|r| r.contains(&format!("/resolve/{COMMIT}/h3/adele.safetensors"))),
        "files are downloaded from the resolved commit: {requests:?}"
    );
    assert!(
        !requests.iter().any(|r| r.contains("aaliyah_reflora")),
        "{requests:?}"
    );
    assert!(
        !requests.iter().any(|r| r.contains("notes.md")),
        "{requests:?}"
    );
    // The job's work directory is gone.
    assert!(!h
        .settings
        .data_dir
        .join(sceneworks_core::refmod::REFMOD_DOWNLOAD_CACHE_DIR)
        .join("job_r1")
        .exists());
}

#[tokio::test]
async fn url_sources_import_into_a_project_library_and_refuse_a_reflora_bundle() {
    let mut urls = HashMap::new();
    urls.insert(
        "/files/vanellope_example.safetensors".to_owned(),
        community_refmod("vanellope_example"),
    );
    urls.insert("/files/bundle.safetensors".to_owned(), reflora_bundle());
    let h = harness(Fake {
        urls: Arc::new(urls),
        ..Fake::default()
    })
    .await;
    let store =
        sceneworks_core::project_store::ProjectStore::new(h.settings.data_dir.clone(), "test");
    let project = store.create_project("RefMods").unwrap();
    let payload = json!({
        "scope": "project",
        "projectId": project.id,
        "items": [
            {"refModId": "refmod_u1", "sourceUrl": format!("{}/files/vanellope_example.safetensors", h.base_url)},
            {"refModId": "refmod_u2", "sourceUrl": format!("{}/files/bundle.safetensors", h.base_url)},
        ],
    });
    h.run(&job("job_u1", payload)).await.unwrap();
    let post = h.last_post();
    assert_eq!(post["status"], "completed", "{post}");
    let outcomes = post["result"]["items"].as_array().unwrap();
    assert_eq!(outcomes[0]["status"], "imported");
    assert!(outcomes[0]["import"]["sourceUrl"]
        .as_str()
        .unwrap()
        .ends_with("/files/vanellope_example.safetensors"));
    assert_eq!(outcomes[1]["status"], "rejected");
    assert_eq!(outcomes[1]["code"], "reflora_bundle");
    let project_root = std::path::PathBuf::from(&project.path);
    assert!(
        sceneworks_core::refmod::refmod_artifact_path(&project_root, "refmod_u1")
            .unwrap()
            .is_file()
    );
    assert!(
        !sceneworks_core::refmod::refmod_artifact_path(&h.settings.data_dir, "refmod_u1")
            .unwrap()
            .exists()
    );
}

#[tokio::test]
async fn an_import_that_imports_nothing_fails_with_every_reason() {
    let h = harness(repo_fake()).await;
    let payload = json!({"items": [
        {"refModId": "refmod_x1", "repo": REPO, "file": "h3/missing.safetensors"},
    ]});
    h.run(&job("job_x1", payload)).await.unwrap();
    let post = h.last_post();
    assert_eq!(post["status"], "failed", "{post}");
    assert!(
        post["error"].as_str().unwrap().contains("is not a file of"),
        "{post}"
    );
    assert!(!h
        .settings
        .data_dir
        .join("refmods")
        .join("refmod_x1")
        .exists());
}

#[tokio::test]
async fn a_cancel_publishes_nothing_and_removes_the_work_directory() {
    let fake = repo_fake();
    fake.cancel.store(true, Ordering::SeqCst);
    let h = harness(fake).await;
    let payload = json!({"items": [
        {"refModId": "refmod_c1", "repo": REPO, "file": "h3/adele.safetensors"},
    ]});
    let error = h.run(&job("job_c1", payload)).await.unwrap_err();
    assert!(matches!(error, WorkerError::Canceled(_)), "{error:?}");
    assert!(!h
        .settings
        .data_dir
        .join("refmods")
        .join("refmod_c1")
        .exists());
    assert!(!h
        .settings
        .data_dir
        .join(sceneworks_core::refmod::REFMOD_DOWNLOAD_CACHE_DIR)
        .join("job_c1")
        .exists());
}

/// SW-6062: an I/O failure partway through fails the job and removes what it already published —
/// a failed job registers nothing, so no artifact of it may stay behind.
#[tokio::test]
async fn an_io_failure_mid_import_discards_what_was_published() {
    let h = harness(repo_fake()).await;
    // The second item's RefMod directory cannot be created (a file is in the way).
    let blocked = h.settings.data_dir.join("refmods").join("refmod_b2");
    std::fs::create_dir_all(blocked.parent().unwrap()).unwrap();
    std::fs::write(&blocked, b"not a directory").unwrap();
    let payload = json!({"items": [
        {"refModId": "refmod_b1", "repo": REPO, "file": "h3/adele.safetensors"},
        {"refModId": "refmod_b2", "repo": REPO, "file": "h3/legacy.safetensors"},
    ]});
    let error = h.run(&job("job_b1", payload)).await.unwrap_err();
    assert!(matches!(error, WorkerError::Io(_)), "{error:?}");
    assert!(
        !sceneworks_core::refmod::refmod_artifact_path(&h.settings.data_dir, "refmod_b1")
            .unwrap()
            .exists(),
        "the first item's artifact is discarded"
    );
}

/// SW-6062: an import retry over an already-published RefMod only stages its bytes: a failure
/// removes those and keeps the earlier file, and a success reports them as staged.
#[tokio::test]
async fn an_import_retry_never_overwrites_the_published_artifact() {
    let h = harness(repo_fake()).await;
    let data_dir = h.settings.data_dir.clone();
    let path = sceneworks_core::refmod::refmod_artifact_path(&data_dir, "refmod_s1").unwrap();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"earlier").unwrap();
    let staged =
        sceneworks_core::refmod::refmod_staged_artifact_path(&data_dir, "refmod_s1").unwrap();
    let blocked = data_dir.join("refmods").join("refmod_s2");
    std::fs::write(&blocked, b"not a directory").unwrap();
    let first = json!({"refModId": "refmod_s1", "repo": REPO, "file": "h3/adele.safetensors"});
    let second = json!({"refModId": "refmod_s2", "repo": REPO, "file": "h3/legacy.safetensors"});

    h.run(&job("job_s1", json!({"items": [first.clone(), second]})))
        .await
        .unwrap_err();
    assert_eq!(std::fs::read(&path).unwrap(), b"earlier");
    assert!(!staged.exists(), "the failed attempt's bytes are removed");

    h.run(&job("job_s2", json!({"items": [first]})))
        .await
        .unwrap();
    let post = h.last_post();
    let item = &post["result"]["items"][0];
    assert_eq!(item["staged"], true, "{post}");
    assert_eq!(std::fs::read(&path).unwrap(), b"earlier");
    assert_eq!(
        sceneworks_core::hashing::sha256_file(&staged).unwrap(),
        item["artifactSha256"].as_str().unwrap()
    );
}

#[test]
fn malformed_payloads_are_refused_before_any_transfer() {
    for (payload, needle) in [
        (json!({}), "non-empty items"),
        (json!({"items": []}), "non-empty items"),
        (
            json!({"items": [{"repo": REPO, "file": "a.safetensors"}]}),
            "no refModId",
        ),
        (
            json!({"items": [{"refModId": "lora_x", "repo": REPO, "file": "a.safetensors"}]}),
            "not a RefMod id",
        ),
        (
            json!({"items": [{"refModId": "refmod_a", "repo": REPO}]}),
            "names no file",
        ),
        (
            json!({"items": [{"refModId": "refmod_a", "repo": REPO, "file": "../a.safetensors"}]}),
            "",
        ),
        (
            json!({"items": [{"refModId": "refmod_a"}]}),
            "exactly one of",
        ),
        (
            json!({"items": [{"refModId": "refmod_a", "repo": REPO, "file": "a.safetensors", "sourceUrl": "https://x/a.safetensors"}]}),
            "exactly one of",
        ),
    ] {
        let payload = payload.as_object().unwrap().clone();
        let Err(WorkerError::InvalidPayload(message)) = parse_ref_mod_import_items(&payload) else {
            panic!("{payload:?} must be refused");
        };
        assert!(message.contains(needle), "{payload:?}: {message}");
    }
    let payload = json!({"items": [
        {"refModId": "refmod_a", "repo": REPO, "file": "h3/a.safetensors", "revision": "v1"},
        {"refModId": "refmod_b", "sourceUrl": "https://example.com/b.safetensors"},
    ]});
    let items = parse_ref_mod_import_items(payload.as_object().unwrap()).unwrap();
    assert_eq!(
        items[0].source,
        RefModRemoteSource::Repo {
            repo: REPO.to_owned(),
            revision: "v1".to_owned(),
            file: "h3/a.safetensors".to_owned()
        }
    );
    assert_eq!(
        sidecar_url("https://h/x/a.safetensors?download=1").as_deref(),
        Some("https://h/x/a.json?download=1")
    );
    assert_eq!(sidecar_path("h3/a.safetensors"), "h3/a.json");
}

/// SW-6062: the revision is one path segment of the Hub revision API, so a pull-request ref's `/`
/// is percent-encoded rather than splitting the path.
#[test]
fn a_pull_request_revision_is_one_encoded_path_segment() {
    assert_eq!(
        crate::downloads::hf_revision_api_url("https://hf.test/", REPO, "refs/pr/3"),
        "https://hf.test/api/models/someone/h3-refmods/revision/refs%2Fpr%2F3"
    );
    assert_eq!(
        crate::downloads::hf_revision_api_url("https://hf.test", REPO, "main"),
        "https://hf.test/api/models/someone/h3-refmods/revision/main"
    );
}
