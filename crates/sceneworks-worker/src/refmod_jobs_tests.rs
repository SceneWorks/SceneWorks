//! SW-6056 — the `ref_mod_create` handler end to end with a fake RefMod engine.
//!
//! `run_ref_mod_create_job_with` is the production body (the plain name passes the linked engine):
//! payload contract, project-confined source resolution + fingerprinting, the blocking extraction
//! under the heartbeat/cancel helper, atomic publication and the completion result all run for
//! real. Only the engine is a fake, so these pin what the worker does with its output, a cancel and
//! an engine failure — publication is atomic and a cancel or failure leaves nothing behind.

use super::*;
use crate::api_client::ApiClient;
use axum::extract::{Path as AxumPath, State};
use axum::response::{IntoResponse, Response};
use axum::Json;
use sceneworks_core::refmod::{
    refmod_artifact_path, RefModArtifactFacts, RefModExtraction, RefModKind,
};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

type Posts = Arc<Mutex<Vec<Value>>>;

/// What the fake engine does on `extract`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Behavior {
    /// Return a valid artifact.
    Succeed,
    /// Return an artifact the validator refuses.
    InvalidArtifact,
    /// Fail the extraction.
    Fail,
    /// Spin until the cancel flag trips, then report `Canceled` (bounded by a timeout).
    WaitForCancel,
    /// Delegate to the process-wide validator engine, which refuses to extract (extraction is the
    /// worker engine's).
    Unavailable,
    /// The backend classifies a fatal process fault (SW-6062).
    Poison,
}

/// What the fake engine was handed: the request, the decoded media's shape, and the engine's own
/// plan over that decoded media.
#[derive(Clone)]
struct Seen {
    request: RefModExtractRequest,
    /// Decoded frames per source, in order.
    frames: Vec<usize>,
    /// Decoded frame sizes per source.
    sizes: Vec<(u32, u32)>,
    /// The red value of every decoded frame's first pixel, per source.
    first_pixels: Vec<Vec<u8>>,
    mask: Option<gen_core::refmod::RefModMaskLayout>,
    /// Each decoded mask's size and first weight.
    masks: Vec<(u32, u32, f32)>,
    replanned: Result<gen_core::refmod::RefModPlan, String>,
}

struct FakeEngine {
    behavior: Behavior,
    seen: Mutex<Option<Seen>>,
}

fn facts() -> RefModArtifactFacts {
    RefModArtifactFacts {
        kind: RefModKind::Video,
        latent_t: 2,
        latent_h: 64,
        latent_w: 64,
        token_count: 2048,
        mode: "encode".to_owned(),
        concept_type: "identity".to_owned(),
        name: "Ada".to_owned(),
        extraction: Some(gen_core::refmod::RefModExtractionRecord {
            latent_shape: vec![24, 2, 64, 64],
            tokens: 2048,
            sources: 2,
            stacked_frames: 2,
            kept_frames: vec![0, 1],
        }),
    }
}

impl RefModEngine for FakeEngine {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        Ok(())
    }

    fn validate_artifact(&self, bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        if bytes.starts_with(b"RMOD") {
            Ok(facts())
        } else {
            Err(RefModEngineError::InvalidArtifact(
                "latent has 23 channels, expected 24".to_owned(),
            ))
        }
    }

    fn extract(
        &self,
        request: &RefModExtractRequest,
        media: RefModDecodedMedia,
        hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        let frames = media.sources.iter().map(|s| s.frames().len()).collect();
        let sizes = media
            .sources
            .iter()
            .map(|s| (s.frames()[0].width, s.frames()[0].height))
            .collect();
        let first_pixels = media
            .sources
            .iter()
            .map(|s| s.frames().iter().map(|frame| frame.pixels[0]).collect())
            .collect();
        let masks = match &media.mask {
            Some(gen_core::refmod::RefModMaskInput::Broadcast(mask)) => {
                vec![(mask.width, mask.height, mask.values[0])]
            }
            Some(gen_core::refmod::RefModMaskInput::PerSource(masks)) => masks
                .iter()
                .map(|mask| (mask.width, mask.height, mask.values[0]))
                .collect(),
            None => Vec::new(),
        };
        let mask = media.mask.as_ref().map(|mask| mask.layout());
        let media_for_engine = media.clone();
        let replanned =
            crate::refmod_engine::planned_engine_request(request, media, hooks.cancel.clone())
                .map(|(_, plan)| plan)
                .map_err(|error| error.to_string());
        *self.seen.lock().unwrap() = Some(Seen {
            request: request.clone(),
            frames,
            sizes,
            first_pixels,
            mask,
            masks,
            replanned,
        });
        let media = media_for_engine;
        (hooks.progress)(0.5, "Encoding image 1 of 2");
        match self.behavior {
            Behavior::Succeed => Ok(RefModExtraction {
                artifact: b"RMOD-latent".to_vec(),
                facts: facts(),
            }),
            Behavior::InvalidArtifact => Ok(RefModExtraction {
                artifact: b"not-a-refmod".to_vec(),
                facts: facts(),
            }),
            Behavior::Fail => Err(RefModEngineError::Extraction(
                "video VAE weights are not installed".to_owned(),
            )),
            Behavior::WaitForCancel => {
                let deadline = Instant::now() + Duration::from_secs(20);
                while !hooks.cancel.is_cancelled() {
                    assert!(Instant::now() < deadline, "cancel never reached the engine");
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(RefModEngineError::Canceled)
            }
            Behavior::Unavailable => {
                sceneworks_core::refmod::linked_refmod_engine().extract(request, media, hooks)
            }
            Behavior::Poison => Err(RefModEngineError::ProcessPoisoned(
                "sw6062 single fixture: device lost".to_owned(),
            )),
        }
    }
}

async fn spawn_job_api(cancel_requested: bool) -> (String, Posts) {
    spawn_job_api_with(cancel_requested, false).await
}

/// `reject_completion`: the API answers a `completed` post with 409, as it does for a job that was
/// canceled or reclaimed while the worker finished.
async fn spawn_job_api_with(cancel_requested: bool, reject_completion: bool) -> (String, Posts) {
    type ApiState = (Posts, bool, bool);
    async fn job_route(
        State((_, cancel, _)): State<ApiState>,
        AxumPath(job_id): AxumPath<String>,
    ) -> Response {
        Json(crate::tests::job_snapshot_json(&job_id, cancel)).into_response()
    }
    async fn progress_route(
        State((posts, cancel, reject_completion)): State<ApiState>,
        AxumPath(job_id): AxumPath<String>,
        Json(body): Json<Value>,
    ) -> Response {
        let completing = body["status"] == "completed";
        posts.lock().unwrap().push(body);
        if reject_completion && completing {
            return (
                axum::http::StatusCode::CONFLICT,
                Json(json!({"detail": "Job is already canceled"})),
            )
                .into_response();
        }
        Json(crate::tests::job_snapshot_json(&job_id, cancel)).into_response()
    }
    async fn heartbeat_route(AxumPath(worker_id): AxumPath<String>) -> Response {
        Json(json!({
            "id": worker_id, "gpuId": "cpu", "gpuName": null, "status": "busy",
            "currentJobId": "job-refmod", "capabilities": [], "loadedModels": [],
            "registeredAt": "2026-11-30T00:00:00Z", "lastSeenAt": "2026-11-30T00:00:00Z"
        }))
        .into_response()
    }
    let posts: Posts = Arc::default();
    let app = crate::test_api_stub::job_progress_heartbeat_routes(
        job_route,
        progress_route,
        heartbeat_route,
    )
    .with_state((posts.clone(), cancel_requested, reject_completion));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}"), posts)
}

struct Fixture {
    data: tempfile::TempDir,
    project_id: String,
}

/// A three-frame animated GIF, each frame a different flat color.
fn animated_gif(path: &std::path::Path, width: u32, height: u32) {
    use image::codecs::gif::{GifEncoder, Repeat};
    let file = std::fs::File::create(path).unwrap();
    let mut encoder = GifEncoder::new(file);
    encoder.set_repeat(Repeat::Infinite).unwrap();
    for shade in [10u8, 120, 240] {
        let frame = image::Frame::from_parts(
            image::RgbaImage::from_pixel(width, height, image::Rgba([shade, shade, shade, 255])),
            0,
            0,
            image::Delay::from_numer_denom_ms(100, 1),
        );
        encoder.encode_frame(frame).unwrap();
    }
}

/// A real project with real image assets, an animated GIF, a mask image, an unreadable clip and a
/// project folder (two stills, an unreadable video and an unsupported file).
fn fixture() -> Fixture {
    let data = tempfile::tempdir().unwrap();
    let store = ProjectStore::new(data.path().to_path_buf(), "test");
    let project = store.create_project("RefMod job").unwrap();
    let project_path = PathBuf::from(&project.path);
    let folder = project_path.join("assets/references/ada");
    std::fs::create_dir_all(&folder).unwrap();
    image::RgbImage::new(8, 8)
        .save(folder.join("b.png"))
        .unwrap();
    image::RgbImage::new(4, 6)
        .save(folder.join("a.png"))
        .unwrap();
    std::fs::write(folder.join("c.mp4"), b"not a video").unwrap();
    std::fs::write(folder.join("notes.txt"), b"notes").unwrap();
    for (asset_id, file, width, height, mime) in [
        ("asset_a", "a.png", 6u32, 4u32, "image/png"),
        ("asset_b", "b.png", 3, 5, "image/png"),
        ("asset_clip", "clip.mp4", 0, 0, "video/mp4"),
        ("asset_gif", "anim.gif", 8, 6, "image/gif"),
        ("asset_mask", "mask.png", 4, 4, "image/png"),
    ] {
        let rel = format!("assets/images/refmod/{file}");
        std::fs::create_dir_all(project_path.join("assets/images/refmod")).unwrap();
        if mime == "image/gif" {
            animated_gif(&project_path.join(&rel), width, height);
        } else if mime == "image/png" {
            image::RgbImage::from_pixel(width, height, image::Rgb([255, 255, 255]))
                .save(project_path.join(&rel))
                .unwrap();
        } else {
            std::fs::write(project_path.join(&rel), b"not an image").unwrap();
        }
        store
            .persist_generated_asset(
                &project.id,
                "job-src",
                asset_id,
                &json!({
                    "assetId": asset_id, "mediaPath": rel, "mimeType": mime,
                    "width": width, "height": height, "displayName": file,
                    "mode": "text_to_image", "createdAt": "2026-11-30T00:00:00Z",
                    "model": "fixture", "adapter": "fixture", "prompt": "x", "loras": [],
                }),
            )
            .unwrap();
    }
    Fixture {
        data,
        project_id: project.id,
    }
}

fn job(project_id: &str, sources: &[&str]) -> JobSnapshot {
    let inputs: Vec<Value> = sources
        .iter()
        .map(|id| json!({"kind": "asset", "assetId": id}))
        .collect();
    job_with(project_id, json!(inputs), json!({}))
}

/// A job over raw `inputs`, with `extra` payload fields (mask, load, recipe) merged in.
fn job_with(project_id: &str, inputs: Value, extra: Value) -> JobSnapshot {
    let mut job: JobSnapshot =
        serde_json::from_value(crate::tests::job_snapshot_json("job-refmod", false)).unwrap();
    job.payload = json!({
        "projectId": project_id,
        "refModId": "refmod_fixture",
        "model": "minimax_h3_ref",
        "inputs": inputs,
        "recipe": {"name": "Ada", "tags": ["face"]},
        "vae": {"repo": "MiniMaxAI/MiniMax-H3", "revision": "939557dc319dd91227e30195a763f272ba7f8765"},
    })
    .as_object()
    .unwrap()
    .clone();
    if let Value::Object(extra) = extra {
        job.payload.extend(extra);
    }
    job
}

struct Run {
    outcome: WorkerResult<()>,
    posts: Vec<Value>,
    seen: Option<Seen>,
}

fn run(fixture: &Fixture, job: JobSnapshot, behavior: Behavior, cancel_requested: bool) -> Run {
    let engine = Arc::new(FakeEngine {
        behavior,
        seen: Mutex::new(None),
    });
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (outcome, posts) = runtime.block_on(async {
        let (base_url, posts) = spawn_job_api(cancel_requested).await;
        let mut settings = crate::tests::test_settings("http://127.0.0.1:0".to_owned(), None);
        settings.data_dir = fixture.data.path().to_path_buf();
        settings.api_url = base_url;
        let api = ApiClient::new(&settings);
        let outcome =
            run_ref_mod_create_job_with(&api, &settings, &job, false, engine.clone(), false).await;
        let posts = posts.lock().unwrap().clone();
        (outcome, posts)
    });
    let seen = engine.seen.lock().unwrap().clone();
    Run {
        outcome,
        posts,
        seen,
    }
}

fn artifact(fixture: &Fixture) -> PathBuf {
    refmod_artifact_path(fixture.data.path(), "refmod_fixture").unwrap()
}

#[test]
fn a_completed_job_publishes_the_validated_artifact_and_reports_provenance() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_b", "asset_a"]),
        Behavior::Succeed,
        false,
    );
    run.outcome.unwrap();
    assert_eq!(std::fs::read(artifact(&fixture)).unwrap(), b"RMOD-latent");

    // The engine received the ordered, fingerprinted sources and the normalized recipe.
    let seen = run.seen.expect("engine ran").request;
    let order: Vec<_> = seen.sources.iter().map(|s| s.label.as_str()).collect();
    assert_eq!(order, ["b.png", "a.png"]);
    assert_eq!(
        (
            seen.sources[0].probe.original.width,
            seen.sources[0].probe.original.height
        ),
        (3, 5)
    );
    assert_eq!(seen.sources[0].sha256.len(), 64);
    assert_eq!(seen.recipe.mode, gen_core::refmod::RefModMode::Encode);
    assert_eq!(seen.recipe.max_tokens, 8192);
    assert_eq!(seen.vae.repo, "MiniMaxAI/MiniMax-H3");
    assert_eq!(seen.backend, "mlx");

    let completed = run
        .posts
        .iter()
        .find(|post| post["status"] == "completed")
        .expect("completed post");
    let result = &completed["result"];
    assert_eq!(result["refModId"], "refmod_fixture");
    assert_eq!(
        result["artifactSha256"],
        sceneworks_core::hashing::sha256_bytes(b"RMOD-latent")
    );
    assert_eq!(result["kind"], "video");
    assert_eq!(result["tokenCount"], 2048);
    // The actual geometry and tokens the extractor recorded.
    assert_eq!(result["extraction"]["latentShape"], json!([24, 2, 64, 64]));
    assert_eq!(result["extraction"]["tokens"], 2048);
    assert_eq!(result["extraction"]["keptFrames"], json!([0, 1]));
    assert_eq!(result["recipe"]["name"], "Ada");
    assert_eq!(result["recipe"]["shortEdge"], 1024);
    let provenance = &result["provenance"];
    assert_eq!(provenance["sources"][0]["origin"]["assetId"], "asset_b");
    assert_eq!(provenance["sources"][0]["sha256"], seen.sources[0].sha256);
    assert_eq!(
        provenance["vae"]["revision"],
        "939557dc319dd91227e30195a763f272ba7f8765"
    );
    assert_eq!(
        provenance["engineRevision"],
        sceneworks_core::inference_provenance::INFERENCE_REVISION
    );
    assert_eq!(provenance["backend"], "mlx");
    // Engine progress reached the job.
    // Engine progress reached the job before completion (bursts coalesce to the latest report).
    let saving = run
        .posts
        .iter()
        .position(|post| post["status"] == "running" && post["message"] == "Saving RefMod")
        .expect("the engine's last progress report is posted");
    let completed_at = run
        .posts
        .iter()
        .position(|post| post["status"] == "completed")
        .unwrap();
    assert!(saving < completed_at);
}

#[test]
fn an_engine_failure_fails_the_job_and_publishes_nothing() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_a"]),
        Behavior::Fail,
        false,
    );
    let error = run.outcome.unwrap_err();
    assert!(matches!(error, WorkerError::Engine(_)), "{error}");
    assert!(error.to_string().contains("video VAE weights"));
    assert!(!artifact(&fixture).parent().unwrap().exists());
    assert!(!run.posts.iter().any(|post| post["status"] == "completed"));
}

/// SW-6062: a fatal process fault is never flattened into an engine failure: the job ends with
/// `ProcessPoisoned` (the worker's quarantine/recycle class), latched process-wide.
#[test]
fn a_process_fault_keeps_its_class_and_latches_the_quarantine() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_a"]),
        Behavior::Poison,
        false,
    );
    match run.outcome {
        Err(WorkerError::ProcessPoisoned(detail)) => {
            assert_eq!(detail, "sw6062 single fixture: device lost")
        }
        other => panic!("expected ProcessPoisoned, got {other:?}"),
    }
    assert!(crate::error::test_latched_process_faults()
        .lock()
        .unwrap()
        .iter()
        .any(|detail| detail == "sw6062 single fixture: device lost"));
    assert!(!artifact(&fixture).parent().unwrap().exists());
    assert!(!run.posts.iter().any(|post| post["status"] == "completed"));
}

#[test]
fn an_invalid_artifact_is_never_published() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_a"]),
        Behavior::InvalidArtifact,
        false,
    );
    let error = run.outcome.unwrap_err();
    assert!(error.to_string().contains("23 channels"), "{error}");
    assert!(!artifact(&fixture).parent().unwrap().exists());
}

#[test]
fn a_cancel_during_extraction_ends_canceled_and_publishes_nothing() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_a"]),
        Behavior::WaitForCancel,
        true,
    );
    assert!(
        matches!(run.outcome, Err(WorkerError::Canceled(_))),
        "{:?}",
        run.outcome.err().map(|error| error.to_string())
    );
    assert!(run.posts.iter().any(|post| post["status"] == "canceled"));
    assert!(!run.posts.iter().any(|post| post["status"] == "completed"));
    assert!(!artifact(&fixture).parent().unwrap().exists());
}

#[test]
fn an_engine_that_cannot_extract_fails_the_job_with_its_typed_message() {
    let fixture = fixture();
    let run = run(
        &fixture,
        job(&fixture.project_id, &["asset_a"]),
        Behavior::Unavailable,
        false,
    );
    let error = run.outcome.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("RefMod extraction runs only in a SceneWorks worker"),
        "{error}"
    );
    assert!(!artifact(&fixture).parent().unwrap().exists());
}

/// SW-6062: a still is shrunk to its planned decode size with Pillow's exact Lanczos, so a RefMod
/// encodes the pixels the reference implementation encodes.
#[test]
fn a_still_is_resized_with_pillows_pixels() {
    use sha2::{Digest as _, Sha256};
    let fixture = fixture();
    let job = job_with(
        &fixture.project_id,
        json!([{"kind": "asset", "assetId": "asset_a"}]),
        json!({}),
    );
    let request_job = parse_ref_mod_create_job(&job, false).unwrap();
    let (resolution, masks) = resolve_ref_mod_job(fixture.data.path(), &request_job).unwrap();
    let probes = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(sceneworks_core::refmod::probe_refmod_entries(
            &resolution,
            &request_job.spec.load,
            &sceneworks_core::refmod::RefModProbeOptions::preview("ffmpeg"),
        ))
        .unwrap_or_else(|_| panic!("the still probes from its header"));
    let (mut sources, _) = fingerprint_ref_mod_sources(&resolution, &probes, &masks).unwrap();
    let source = &mut sources[0];
    (source.probe.decode_width, source.probe.decode_height) = (128, 64);
    let detailed = image::RgbImage::from_fn(200, 120, |x, y| {
        let blue = if (x / 3 + y / 5) % 2 == 1 {
            255
        } else {
            x * 11 % 40
        };
        image::Rgb(
            [
                (x * 37 + y * 91 + x * y % 53) % 256,
                (x * x + y * 7) % 256,
                blue,
            ]
            .map(|v| v as u8),
        )
    });
    let out = crate::refmod_media::to_decode_size(source, detailed).unwrap();
    assert_eq!((out.width, out.height), (128, 64));
    // Pillow 13.0.0: `Image.fromarray(src).resize((128, 64), Image.LANCZOS).tobytes()`.
    assert_eq!(
        sceneworks_core::hashing::hex(&Sha256::digest(&out.pixels)),
        "d8d833ca6a609b85201b653e25a5f87b5c836ae4e143305f2dbfa0da5feb6c99"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn refmod_source_decode_heartbeats_and_cancels_before_remaining_sources() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[derive(Clone, Default)]
    struct DecodeState {
        calls: Arc<AtomicUsize>,
        beats: Arc<AtomicUsize>,
        posts: Posts,
    }
    async fn job_route(
        State(state): State<DecodeState>,
        AxumPath(id): AxumPath<String>,
    ) -> Response {
        Json(crate::tests::job_snapshot_json(
            &id,
            state.beats.load(Ordering::SeqCst) >= 2,
        ))
        .into_response()
    }
    async fn progress_route(
        State(state): State<DecodeState>,
        AxumPath(id): AxumPath<String>,
        Json(body): Json<Value>,
    ) -> Response {
        state.posts.lock().unwrap().push(body);
        Json(crate::tests::job_snapshot_json(&id, true)).into_response()
    }
    async fn heartbeat_route(
        State(state): State<DecodeState>,
        AxumPath(id): AxumPath<String>,
    ) -> Response {
        if state.calls.load(Ordering::SeqCst) > 0 {
            state.beats.fetch_add(1, Ordering::SeqCst);
        }
        Json(json!({"id": id, "gpuId": "cpu", "gpuName": null, "status": "busy", "currentJobId": "job-refmod", "capabilities": [], "loadedModels": [], "registeredAt": "2026-11-30T00:00:00Z", "lastSeenAt": "2026-11-30T00:00:00Z"})).into_response()
    }
    // The shared decode entry point serves both the single creation and batch. The batch retains
    // responsibility for recording its remaining items before posting terminal cancellation.
    for settle_cancel in [true, false] {
        let state = DecodeState::default();
        let app = crate::test_api_stub::job_progress_heartbeat_routes(
            job_route,
            progress_route,
            heartbeat_route,
        )
        .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let fixture = fixture();
        let job = job(&fixture.project_id, &["asset_a", "asset_b"]);
        let mut settings = crate::tests::test_settings(base_url.clone(), None);
        settings.api_url = base_url;
        settings.data_dir = fixture.data.path().to_path_buf();
        settings.config_dir = fixture.data.path().join("config");
        settings.gpu_id = "cpu".to_owned();
        settings.worker_id = format!("refmod-decode-heartbeat-{settle_cancel}");
        let api = ApiClient::new(&settings);
        let request_job = parse_ref_mod_create_job(&job, false).unwrap();
        let prepared = prepare_ref_mod_request(&api, &settings, &job.id, &request_job, "mlx")
            .await
            .unwrap();
        let decoder = {
            let calls = state.calls.clone();
            let beats = state.beats.clone();
            move |_: &RefModExtractSource, flag: &gen_core::CancelFlag, message: &str| {
                assert_eq!(
                    calls.fetch_add(1, Ordering::SeqCst),
                    0,
                    "cancel must stop before another source"
                );
                // A long codec operation stands in for GIF/still decoding. No timer triggers
                // cancellation; the API requests it only after seeing two in-decode heartbeats.
                let deadline = Instant::now() + Duration::from_secs(10);
                while !flag.is_cancelled() && Instant::now() < deadline {
                    std::thread::park_timeout(Duration::from_millis(10));
                }
                assert!(flag.is_cancelled(), "decode did not observe cancellation");
                // Simulate winding down a codec that cannot stop in the middle of one frame.
                while beats.load(Ordering::SeqCst) < 3 && Instant::now() < deadline {
                    std::thread::park_timeout(Duration::from_millis(10));
                }
                assert!(
                    beats.load(Ordering::SeqCst) >= 3,
                    "heartbeat stopped during cancel cleanup"
                );
                Err(WorkerError::Canceled(message.to_owned()))
            }
        };
        let result = crate::refmod_media::decode_refmod_media_with(
            &api,
            &settings,
            &job.id,
            "decode canceled",
            settle_cancel,
            &prepared.request,
            decoder,
        )
        .await;
        assert!(matches!(result, Err(WorkerError::Canceled(_))));
        assert!(state.beats.load(Ordering::SeqCst) >= 2);
        assert_eq!(state.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            state
                .posts
                .lock()
                .unwrap()
                .iter()
                .filter(|p| p["status"] == "canceled")
                .count(),
            usize::from(settle_cancel)
        );
        server.abort();
    }
}

/// SW-6062: the decode reads the very bytes the job fingerprinted. A source or mask file that
/// changed between the fingerprint and the decode is refused, so the provenance digest always
/// describes the encoded content; an unchanged file decodes as before.
#[test]
fn a_file_changed_after_its_fingerprint_is_refused_at_decode() {
    let fixture = fixture();
    let job = job_with(
        &fixture.project_id,
        json!([{"kind": "asset", "assetId": "asset_a"}, {"kind": "asset", "assetId": "asset_gif"}]),
        json!({"mask": {"kind": "broadcast", "assetId": "asset_mask"}}),
    );
    let request_job = parse_ref_mod_create_job(&job, false).unwrap();
    let (resolution, masks) = resolve_ref_mod_job(fixture.data.path(), &request_job).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let probes = runtime
        .block_on(sceneworks_core::refmod::probe_refmod_entries(
            &resolution,
            &request_job.spec.load,
            &sceneworks_core::refmod::RefModProbeOptions::preview("ffmpeg"),
        ))
        .unwrap_or_else(|_| panic!("the stills probe from their headers"));
    let (sources, mask_images) = fingerprint_ref_mod_sources(&resolution, &probes, &masks).unwrap();
    // Unchanged: decoded from the fingerprinted bytes.
    for source in &sources {
        crate::refmod_media::decode_image_source(source).unwrap();
    }
    crate::refmod_media::decode_mask(&mask_images[0]).unwrap();
    // Changed after the fingerprint (same size, other pixels): refused, naming the file.
    for path in [&sources[0].path, mask_images[0].path.as_ref().unwrap()] {
        let (width, height) = image::image_dimensions(path).unwrap();
        image::RgbImage::from_pixel(width, height, image::Rgb([1, 2, 3]))
            .save(path)
            .unwrap();
    }
    let Err(WorkerError::InvalidPayload(message)) =
        crate::refmod_media::decode_image_source(&sources[0])
    else {
        panic!("a changed source must be refused");
    };
    assert!(
        message.contains("changed after it was fingerprinted"),
        "{message}"
    );
    assert!(message.contains(&sources[0].sha256), "{message}");
    let Err(WorkerError::InvalidPayload(message)) =
        crate::refmod_media::decode_mask(&mask_images[0])
    else {
        panic!("a changed mask must be refused");
    };
    assert!(
        message.contains("changed after it was fingerprinted"),
        "{message}"
    );
    // A video is copied while hashed; a changed file is refused before ffmpeg runs.
    let copy = fixture.data.path().join("copy.bin");
    let Err(WorkerError::InvalidPayload(message)) = crate::refmod_media::copy_fingerprinted(
        &sources[0].path,
        &copy,
        &"0".repeat(64),
        "clip.mp4",
        &|| false,
        "canceled",
    ) else {
        panic!("a changed video must be refused");
    };
    assert!(message.contains("clip.mp4"), "{message}");
    assert!(!copy.exists(), "the refused copy is removed");
    let actual = sceneworks_core::hashing::sha256_file(&sources[0].path).unwrap();
    crate::refmod_media::copy_fingerprinted(
        &sources[0].path,
        &copy,
        &actual,
        "a.png",
        &|| false,
        "canceled",
    )
    .unwrap();
    assert_eq!(
        std::fs::read(&copy).unwrap(),
        std::fs::read(&sources[0].path).unwrap()
    );
}

#[test]
fn a_retried_job_stages_the_same_refmod_beside_the_published_one() {
    let fixture = fixture();
    // However often it is retried: the artifact and at most one staged file, no other temporaries.
    for expected in [1, 2, 2] {
        run(
            &fixture,
            job(&fixture.project_id, &["asset_a"]),
            Behavior::Succeed,
            false,
        )
        .outcome
        .unwrap();
        let dir = artifact(&fixture).parent().unwrap().to_path_buf();
        let entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(entries.len(), expected, "{entries:?}");
    }
    assert!(artifact(&fixture).exists());
}

/// SW-6057: a mixed dataset — stills, an animated GIF taken frame by frame, a project folder, an
/// unreadable clip — with a broadcast mask maps onto the extraction request in order; the
/// unreadable items and folder skips are recorded with their reasons; and the engine's own plan
/// over the decoded media is the geometry the job was planned and admitted with.
#[test]
fn mixed_inputs_and_a_mask_map_onto_the_planned_extraction_request() {
    let fixture = fixture();
    let job = job_with(
        &fixture.project_id,
        json!([
            {"kind": "asset", "assetId": "asset_b"},
            {"kind": "asset", "assetId": "asset_gif"},
            {"kind": "folder", "path": "assets/references/ada"},
            {"kind": "asset", "assetId": "asset_clip"},
        ]),
        json!({
            "mask": {"kind": "broadcast", "assetId": "asset_mask"},
            "load": {"gifFrames": "all", "maxFrames": 2},
            "recipe": {"name": "Ada", "mode": "training", "refineSteps": 0, "multiplier": 2,
                       "backgroundRetention": 0.5},
        }),
    );
    let run = run(&fixture, job, Behavior::Succeed, false);
    run.outcome.unwrap();
    let seen = run.seen.expect("engine ran");
    let request = &seen.request;
    let labels: Vec<_> = request.sources.iter().map(|s| s.label.as_str()).collect();
    // Folder files in upstream order: images sorted by name, then videos; c.mp4 is unreadable.
    assert_eq!(labels, ["b.png", "anim.gif", "a.png", "b.png"]);
    // The GIF keeps `maxFrames` evenly spaced frames of its three, as a video.
    assert_eq!(request.sources[1].probe.frame_indices, vec![0, 2]);
    assert_eq!(seen.frames, vec![1, 2, 1, 1]);
    assert_eq!(seen.sizes[1], (8, 6));
    // Exclusions name the unreadable folder video and the unreadable clip asset.
    let excluded: Vec<_> = request
        .plan
        .excluded
        .iter()
        .map(|exclusion| exclusion.label.as_str())
        .collect();
    assert_eq!(excluded, ["c.mp4", "clip.mp4"]);
    assert!(request
        .plan
        .excluded
        .iter()
        .all(|e| e.reason.starts_with("unreadable")));
    // The mask was resolved, fingerprinted and decoded as a broadcast mask.
    let mask = request.mask.as_ref().expect("mask resolved");
    assert_eq!(
        mask.images[0].origin,
        sceneworks_core::refmod::RefModMaskOrigin::Asset {
            asset_id: "asset_mask".to_owned()
        }
    );
    assert_eq!(mask.images[0].sha256.as_deref().map(str::len), Some(64));
    assert_eq!(
        seen.mask,
        Some(gen_core::refmod::RefModMaskLayout::Broadcast)
    );
    // The engine re-plans the decoded media to exactly the admitted geometry.
    let replanned = seen.replanned.expect("the decoded media plans");
    assert_eq!(replanned.latent_shape, request.plan.latent_shape);
    assert_eq!(replanned.estimated_tokens, request.plan.estimated_tokens);
    assert_eq!(replanned.pool_grid, request.plan.pool_grid);
    assert_eq!(replanned.repeated_frames, request.plan.repeated_frames);
    assert_eq!(replanned.tags, request.plan.tags);
    for (decoded, planned) in replanned.sources.iter().zip(&request.plan.sources) {
        assert_eq!(decoded.frame_indices, planned.frame_indices);
        assert_eq!(decoded.stored_latent, planned.stored_latent);
        assert_eq!(
            (decoded.pixel_width, decoded.pixel_height),
            (planned.pixel_width, planned.pixel_height)
        );
    }
    // Provenance records the exclusions, the folder skip, the mask, the load caps and origins.
    let result = &run
        .posts
        .iter()
        .find(|post| post["status"] == "completed")
        .expect("completed")["result"];
    let provenance = &result["provenance"];
    assert_eq!(provenance["excluded"].as_array().unwrap().len(), 2);
    assert_eq!(provenance["skipped"][0]["name"], "notes.txt");
    assert_eq!(provenance["mask"]["spec"]["kind"], "broadcast");
    assert_eq!(provenance["load"]["maxFrames"], 2);
    assert_eq!(provenance["sources"][2]["origin"]["kind"], "folderFile");
    assert_eq!(
        provenance["sources"][2]["origin"]["folder"],
        "assets/references/ada"
    );
    assert_eq!(result["recipe"]["mode"], "training");
    assert_eq!(result["recipe"]["multiplier"], 2);
    // E6: per source, the source frames sampled at load and the plan's decisions over the decoded
    // media (frame positions, crop, fit, encoded size, masked).
    let gif = &provenance["sources"][1];
    assert_eq!(gif["loadFrameIndices"], json!([0, 2]));
    assert_eq!(
        gif["plan"]["frameIndices"],
        json!(replanned.sources[1].frame_indices)
    );
    assert_eq!(gif["plan"]["fit"], json!(replanned.sources[1].fit));
    assert_eq!(gif["plan"]["crop"], json!(replanned.sources[1].crop));
    assert_eq!(gif["plan"]["pixelWidth"], replanned.sources[1].pixel_width);
    assert_eq!(
        gif["plan"]["pixelHeight"],
        replanned.sources[1].pixel_height
    );
    assert_eq!(gif["plan"]["masked"], true);
    assert_eq!(provenance["sources"][0]["loadFrameIndices"], json!([0]));
    assert_eq!(
        provenance["mask"]["images"][0]["origin"]["assetId"],
        "asset_mask"
    );
    assert_eq!(
        provenance["mask"]["images"][0]["sha256"],
        json!(request.mask.as_ref().unwrap().images[0].sha256)
    );
}

/// SW-6057 / E2: `datasetSubjectMasks` masks each dataset item with its stored subject mask from
/// the dataset editor; an item without one, an empty mask and a non-dataset source are extracted
/// unmasked (an all-keep mask), and the masks are fingerprinted into the provenance.
#[test]
fn dataset_subject_masks_mask_each_item_and_leave_the_rest_unmasked() {
    let fixture = fixture();
    let store = ProjectStore::new(fixture.data.path().to_path_buf(), "test");
    let dataset = store
        .create_training_dataset(
            &fixture.project_id,
            serde_json::from_value(json!({
                "name": "Ada set",
                "items": [{"assetId": "asset_a"}, {"assetId": "asset_b"}, {"assetId": "asset_mask"}],
            }))
            .unwrap(),
        )
        .unwrap();
    let project = store.get_project(&fixture.project_id).unwrap();
    let root = PathBuf::from(&project.path)
        .join("training/datasets")
        .join(&dataset.id);
    std::fs::create_dir_all(root.join("masks")).unwrap();
    // Item 0: a half-white mask. Item 1: an all-black mask the index marks empty. Item 2: none.
    let hash = |index: usize| dataset.items[index].content_hash.clone().unwrap();
    let mut mask = image::GrayImage::new(6, 4);
    for (x, _, pixel) in mask.enumerate_pixels_mut() {
        pixel.0 = [if x == 0 { 255 } else { 0 }];
    }
    mask.save(root.join(format!("masks/{}.png", hash(0))))
        .unwrap();
    image::GrayImage::new(3, 5)
        .save(root.join(format!("masks/{}.png", hash(1))))
        .unwrap();
    std::fs::write(
        root.join("dataset.sceneworks.subject-masks.json"),
        serde_json::to_vec(&json!({
            "schemaVersion": 1,
            "masks": {
                hash(0): {"source": "upload", "empty": false, "width": 6, "height": 4,
                          "updatedAt": "2026-11-30T00:00:00Z"},
                hash(1): {"source": "auto", "empty": true, "width": 3, "height": 5,
                          "updatedAt": "2026-11-30T00:00:00Z"},
            },
        }))
        .unwrap(),
    )
    .unwrap();
    let job = job_with(
        &fixture.project_id,
        json!([{"kind": "dataset", "datasetId": dataset.id}, {"kind": "asset", "assetId": "asset_b"}]),
        json!({"mask": {"kind": "datasetSubjectMasks"}}),
    );
    let run = run(&fixture, job, Behavior::Succeed, false);
    run.outcome.unwrap();
    let seen = run.seen.expect("engine ran");
    assert_eq!(
        seen.mask,
        Some(gen_core::refmod::RefModMaskLayout::PerSource { count: 4 })
    );
    // The stored mask decodes to its weights; the others are 1x1 all-keep masks.
    assert_eq!(seen.masks[0], (6, 4, 1.0));
    assert_eq!(&seen.masks[1..], &[(1, 1, 1.0), (1, 1, 1.0), (1, 1, 1.0)]);
    let images = &seen.request.mask.as_ref().unwrap().images;
    assert_eq!(images[0].sha256.as_deref().map(str::len), Some(64));
    assert!(images[1..].iter().all(|image| image.sha256.is_none()));
    let reasons: Vec<String> = images[1..]
        .iter()
        .map(|image| match &image.origin {
            sceneworks_core::refmod::RefModMaskOrigin::Unmasked { reason, .. } => reason.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    assert!(reasons[0].contains("empty"), "{reasons:?}");
    assert!(reasons[1].contains("no subject mask"), "{reasons:?}");
    assert!(reasons[2].contains("not a dataset item"), "{reasons:?}");
    let replanned = seen.replanned.expect("the masked media plans");
    assert!(replanned.sources.iter().all(|source| source.masked));
    let result = &run
        .posts
        .iter()
        .find(|post| post["status"] == "completed")
        .expect("completed")["result"];
    let provenance_mask = &result["provenance"]["mask"];
    assert_eq!(provenance_mask["spec"]["kind"], "datasetSubjectMasks");
    assert_eq!(
        provenance_mask["images"][0]["origin"]["kind"],
        "datasetSubjectMask"
    );
    assert_eq!(
        provenance_mask["images"][0]["sha256"],
        json!(images[0].sha256)
    );
    assert_eq!(provenance_mask["images"][3]["origin"]["kind"], "unmasked");

    // A request where no source has a subject mask is refused before anything is decoded.
    let none = job_with(
        &fixture.project_id,
        json!([{"kind": "asset", "assetId": "asset_a"}]),
        json!({"mask": {"kind": "datasetSubjectMasks"}}),
    );
    let refused = run_job(&fixture, none);
    assert!(
        refused
            .to_string()
            .contains("none of the sources has a subject mask"),
        "{refused}"
    );
}

fn run_job(fixture: &Fixture, job: JobSnapshot) -> WorkerError {
    let outcome = run(fixture, job, Behavior::Succeed, false);
    assert!(outcome.seen.is_none(), "the engine must not run");
    outcome.outcome.unwrap_err()
}

/// SW-6057 review: the planned frame indices of a long video round half to even
/// (`folder_video_frame_indices`); the decode must keep exactly those source frames. A 118-frame
/// source kept at 17 frames has a planned index at the exact half 58.5 → 58 (ffmpeg's own `round`
/// would take 59). Each frame of the lossless fixture carries its index in its red value, so the
/// decoded frames name the source frames they came from.
#[test]
fn a_video_decodes_exactly_its_planned_source_frames() {
    if !crate::video_jobs::tests::ffmpeg_reachable() {
        eprintln!("skipping: no ffmpeg on this lane");
        return;
    }
    let fixture = fixture();
    let store = ProjectStore::new(fixture.data.path().to_path_buf(), "test");
    let project = store.get_project(&fixture.project_id).unwrap();
    let frames_dir = tempfile::tempdir().unwrap();
    for index in 0..118u32 {
        image::RgbImage::from_pixel(32, 16, image::Rgb([(index * 2) as u8, 0, 0]))
            .save(frames_dir.path().join(format!("f_{index:03}.png")))
            .unwrap();
    }
    let rel = "assets/videos/refmod/count.mov";
    let path = PathBuf::from(&project.path).join(rel);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let built =
        std::process::Command::new(sceneworks_core::media_process::ffmpeg_program("ffmpeg"))
            .args(["-nostdin", "-y", "-framerate", "24", "-i"])
            .arg(frames_dir.path().join("f_%03d.png"))
            .args(["-c:v", "png"])
            .arg(&path)
            .output()
            .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    store
        .persist_generated_asset(
            &fixture.project_id,
            "job-src",
            "asset_count",
            &json!({
                "assetId": "asset_count", "mediaPath": rel, "mimeType": "video/quicktime",
                "displayName": "count.mov", "mode": "text_to_video",
                "createdAt": "2026-11-30T00:00:00Z", "model": "fixture", "adapter": "fixture",
                "prompt": "x", "loras": [],
            }),
        )
        .unwrap();
    let job = job_with(
        &fixture.project_id,
        json!([{"kind": "asset", "assetId": "asset_count"}]),
        json!({"load": {"maxFrames": 17}}),
    );
    let run = run(&fixture, job, Behavior::Succeed, false);
    run.outcome.unwrap();
    let seen = run.seen.expect("engine ran");
    let probe = &seen.request.sources[0].probe;
    // The worker counted the frames exactly (no estimate) and planned 17 of them.
    assert!(!probe.frames_estimated);
    assert_eq!(probe.original.frames, 118);
    let planned = gen_core::refmod::folder_video_frame_indices(118, 17);
    assert!(
        planned.contains(&58) && !planned.contains(&59),
        "{planned:?}"
    );
    assert_eq!(probe.frame_indices, planned);
    let decoded: Vec<usize> = seen.first_pixels[0]
        .iter()
        .map(|red| usize::from(*red) / 2)
        .collect();
    assert_eq!(
        decoded, planned,
        "the decoded frames are the planned source frames"
    );
    let result = &run
        .posts
        .iter()
        .find(|post| post["status"] == "completed")
        .expect("completed")["result"];
    assert_eq!(
        result["provenance"]["sources"][0]["loadFrameIndices"],
        json!(planned)
    );
    assert_eq!(result["provenance"]["sources"][0]["framesEstimated"], false);
}

/// SW-6057: a real video is probed from its container header and decoded through ffmpeg straight
/// to its planned frames (the `select` filter keeps exactly `maxFrames` evenly spaced frames) at
/// its planned load size, and the engine re-plans the decoded clip to the admitted geometry.
#[test]
fn a_video_source_decodes_to_its_planned_frames_and_size() {
    if !crate::video_jobs::tests::ffmpeg_reachable() {
        eprintln!("skipping: no ffmpeg on this lane");
        return;
    }
    let fixture = fixture();
    let store = ProjectStore::new(fixture.data.path().to_path_buf(), "test");
    let project = store.get_project(&fixture.project_id).unwrap();
    let rel = "assets/videos/refmod/walk.mp4";
    let path = PathBuf::from(&project.path).join(rel);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let built =
        std::process::Command::new(sceneworks_core::media_process::ffmpeg_program("ffmpeg"))
            .args([
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=96x64:rate=24:duration=2",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&path)
            .output()
            .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    store
        .persist_generated_asset(
            &fixture.project_id,
            "job-src",
            "asset_walk",
            &json!({
                "assetId": "asset_walk", "mediaPath": rel, "mimeType": "video/mp4",
                "displayName": "walk.mp4", "mode": "text_to_video",
                "createdAt": "2026-11-30T00:00:00Z", "model": "fixture", "adapter": "fixture",
                "prompt": "x", "loras": [],
            }),
        )
        .unwrap();
    let job = job_with(
        &fixture.project_id,
        json!([{"kind": "asset", "assetId": "asset_walk"}]),
        json!({"load": {"maxFrames": 10, "maxEdge": 256}}),
    );
    let run = run(&fixture, job, Behavior::Succeed, false);
    run.outcome.unwrap();
    let seen = run.seen.expect("engine ran");
    let probe = &seen.request.sources[0].probe;
    assert_eq!(probe.original.frames, 48);
    assert_eq!(probe.frame_indices.len(), 10);
    assert_eq!((probe.decode_width, probe.decode_height), (96, 64));
    assert_eq!(seen.frames, vec![10]);
    assert_eq!(seen.sizes, vec![(96, 64)]);
    let replanned = seen.replanned.expect("the decoded clip plans");
    assert_eq!(replanned.latent_shape, seen.request.plan.latent_shape);
    assert_eq!(
        replanned.sources[0].frame_indices,
        seen.request.plan.sources[0].frame_indices
    );
}

#[test]
fn an_unreadable_only_request_and_a_bad_mask_are_refused_before_the_engine_runs() {
    let fixture = fixture();
    let run_one = run(
        &fixture,
        job(&fixture.project_id, &["asset_clip"]),
        Behavior::Succeed,
        false,
    );
    let error = run_one.outcome.unwrap_err();
    assert!(error.to_string().contains("could be read"), "{error}");
    assert!(run_one.seen.is_none(), "the engine must not run");
    let masked = job_with(
        &fixture.project_id,
        json!([{"kind": "asset", "assetId": "asset_a"}]),
        json!({"mask": {"kind": "perSource", "assetIds": ["asset_mask", "asset_mask"]}}),
    );
    let run_two = run(&fixture, masked, Behavior::Succeed, false);
    let error = run_two.outcome.unwrap_err();
    assert!(
        error.to_string().contains("2 masks for 1 sources"),
        "{error}"
    );
    assert!(run_two.seen.is_none());
}

#[test]
fn the_payload_contract_is_validated() {
    let fixture = fixture();
    let valid = job(&fixture.project_id, &["asset_a"]);
    let parsed = parse_ref_mod_create_job(&valid, false).unwrap();
    assert_eq!(parsed.ref_mod_id, "refmod_fixture");
    assert_eq!(parsed.recipe.short_edge, 1024);
    assert_eq!(parsed.recipe.tags, vec!["face".to_owned()]);
    // SW-7370: without `encoder` the job loads the VAE it records; with one, only what it loads
    // changes — the recorded VAE, and with it the provenance, stays the H3 video VAE.
    assert_eq!(parsed.encoder.model, "minimax_h3_ref");
    assert_eq!(parsed.encoder.repo, parsed.vae.repo);
    let mut from_image = valid.clone();
    from_image.payload.insert(
        "encoder".to_owned(),
        json!({"model": "minimax_h3_image", "repo": "MiniMaxAI/MiniMax-H3-Image", "revision": "492fd8c4"}),
    );
    let from_image = parse_ref_mod_create_job(&from_image, false).unwrap();
    assert_eq!(from_image.encoder.repo, "MiniMaxAI/MiniMax-H3-Image");
    assert_eq!(
        RefModCreateJob {
            encoder: parsed.encoder.clone(),
            ..from_image
        },
        parsed
    );
    for (key, value, expected) in [
        ("refModId", json!("../escape"), "not a RefMod id"),
        ("inputs", json!([]), "inputs"),
        (
            "inputs",
            json!([{"kind": "asset", "assetId": " "}]),
            "inputs",
        ),
        ("inputs", json!(["asset_a"]), "inputs"),
        ("load", json!({"maxEdge": 100}), "maxEdge"),
        ("recipe", json!({"name": "x", "mode": "bogus"}), "recipe"),
        ("recipe", json!({"name": "x", "poolH": 3}), "poolH"),
        ("recipe", json!({"name": ""}), "recipe.name"),
        ("vae", json!(null), "VAE identity"),
        (
            "encoder",
            json!({"model": "minimax_h3_image"}),
            "RefMod's encoder",
        ),
    ] {
        let mut broken = valid.clone();
        broken.payload.insert(key.to_owned(), value);
        let error = parse_ref_mod_create_job(&broken, false).unwrap_err();
        assert!(error.to_string().contains(expected), "{key}: {error}");
    }
}

/// Settle an already-published artifact through `report_published` against a stub API.
fn settle(
    fixture: &Fixture,
    canceled: bool,
    reject_completion: bool,
) -> (WorkerResult<()>, Vec<Value>) {
    let job = job(&fixture.project_id, &["asset_a"]);
    let request_job = parse_ref_mod_create_job(&job, false).unwrap();
    let engine = FakeEngine {
        behavior: Behavior::Succeed,
        seen: Mutex::new(None),
    };
    let published = publish_refmod_artifact_staged(
        &engine,
        fixture.data.path(),
        &request_job.ref_mod_id,
        b"RMOD-latent",
        &|| false,
    )
    .unwrap();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let (base_url, posts) = spawn_job_api_with(false, reject_completion).await;
        let mut settings = crate::tests::test_settings("http://127.0.0.1:0".to_owned(), None);
        settings.data_dir = fixture.data.path().to_path_buf();
        settings.api_url = base_url;
        let api = ApiClient::new(&settings);
        let outcome =
            report_published(&api, &job.id, &request_job, json!({}), &published, canceled).await;
        let posts = posts.lock().unwrap().clone();
        (outcome, posts)
    })
}

#[test]
fn a_cancel_that_raced_the_rename_removes_the_published_artifact() {
    let fixture = fixture();
    let (outcome, posts) = settle(&fixture, true, false);
    assert!(matches!(outcome, Err(WorkerError::Canceled(_))));
    assert!(posts.iter().any(|post| post["status"] == "canceled"));
    assert!(!posts.iter().any(|post| post["status"] == "completed"));
    assert!(!artifact(&fixture).parent().unwrap().exists());
}

#[test]
fn a_refused_completion_removes_the_artifact_nothing_will_register() {
    let fixture = fixture();
    let (outcome, posts) = settle(&fixture, false, true);
    assert!(
        matches!(outcome, Err(WorkerError::Api { status, .. }) if status.as_u16() == 409),
        "{:?}",
        outcome.err().map(|error| error.to_string())
    );
    assert!(posts.iter().any(|post| post["status"] == "completed"));
    assert!(!artifact(&fixture).parent().unwrap().exists());

    // An accepted completion keeps it for the registrar.
    let accepted = self::fixture();
    let (outcome, _) = settle(&accepted, false, false);
    outcome.unwrap();
    assert!(artifact(&accepted).exists());
}

/// SW-6062: a retry over an already-published RefMod only stages its bytes, so a cancel that raced
/// the publish, or a refused completion, removes those and never the catalogued artifact.
#[test]
fn a_retry_that_does_not_complete_keeps_the_published_artifact() {
    for (canceled, rejected) in [(true, false), (false, true), (false, false)] {
        let fixture = fixture();
        let path = artifact(&fixture);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"RMOD-earlier").unwrap();
        let ref_mod_id = path.parent().unwrap().file_name().unwrap();
        let staged = sceneworks_core::refmod::refmod_staged_artifact_path(
            fixture.data.path(),
            ref_mod_id.to_str().unwrap(),
        )
        .unwrap();
        let (outcome, posts) = settle(&fixture, canceled, rejected);
        assert_eq!(outcome.is_ok(), !canceled && !rejected);
        assert_eq!(std::fs::read(&path).unwrap(), b"RMOD-earlier");
        // Only an accepted completion leaves the staged bytes, for the registrar to swap in.
        assert_eq!(staged.exists(), outcome.is_ok());
        if outcome.is_ok() {
            let completed = posts
                .iter()
                .find(|post| post["status"] == "completed")
                .unwrap();
            assert_eq!(completed["result"]["staged"], true, "{completed}");
        }
    }
}

/// SW-6062: a cancel stops the fingerprinted copy mid-stream and removes the partial copy.
#[test]
fn a_cancel_stops_the_fingerprinted_copy_mid_stream() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("clip.mp4");
    // Three 1 MiB chunks, so the copy loop reads more than once.
    std::fs::write(&source, vec![7u8; 3 << 20]).unwrap();
    let sha = sceneworks_core::hashing::sha256_file(&source).unwrap();
    let copy = dir.path().join("copy.mp4");
    let checks = std::sync::atomic::AtomicUsize::new(0);
    let cancel_after_first_chunk = || checks.fetch_add(1, std::sync::atomic::Ordering::SeqCst) >= 1;
    let error = crate::refmod_media::copy_fingerprinted(
        &source,
        &copy,
        &sha,
        "clip.mp4",
        &cancel_after_first_chunk,
        "RefMod creation canceled.",
    )
    .unwrap_err();
    assert!(
        matches!(&error, WorkerError::Canceled(message) if message == "RefMod creation canceled."),
        "{error:?}"
    );
    assert!(!copy.exists(), "the partial copy is removed");
    assert_eq!(checks.load(std::sync::atomic::Ordering::SeqCst), 2);
}

/// A RefMod creation request naming `vae`, bound by a portable binding or not.
fn vae_request(vae: RefModVaeIdentity, frozen_sources: bool) -> RefModCreateJob {
    RefModCreateJob {
        project_id: "project".to_owned(),
        ref_mod_id: "refmod_fixture".to_owned(),
        spec: serde_json::from_value(json!({"inputs": [{"kind": "asset", "assetId": "img"}]}))
            .unwrap(),
        recipe: sceneworks_core::refmod::RefModRecipe::identity("fixture"),
        encoder: sceneworks_core::refmod::refmod_encoder_from_payload(
            &serde_json::Map::new(),
            &vae,
        )
        .unwrap(),
        vae,
        frozen_sources,
    }
}

/// SW-6062: a bound job opens exactly the VAE its source guard verified and is refused when the
/// guard verified none for its identity — another VAE, or a binding that froze the VAE without a
/// verified revision handoff. Only an unbound job reads the pinned library snapshot.
#[test]
fn a_bound_job_opens_exactly_the_vae_its_guard_verified() {
    let _env = crate::test_env::isolate_hf_cache();
    let data = tempfile::tempdir().unwrap();
    let mut settings = crate::tests::test_settings("http://127.0.0.1:0".to_owned(), None);
    settings.data_dir = data.path().to_path_buf();
    let vae = RefModVaeIdentity {
        repo: "MiniMaxAI/MiniMax-H3".to_owned(),
        revision: "939557dc319dd91227e30195a763f272ba7f8765".to_owned(),
    };
    // Unbound: the library has no snapshot, so there is no VAE root (the engine reports it).
    assert_eq!(
        refmod_vae_snapshot_dir(&settings, &vae_request(vae.clone(), false)).unwrap(),
        None
    );
    // Bound, but the guard handed off no verified VAE: refused, never the library copy.
    let error = refmod_vae_snapshot_dir(&settings, &vae_request(vae.clone(), true)).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("not a source this job's model binding verified"),
        "{error}"
    );
    let verified = data.path().join("verified-vae-snapshot");
    settings.verified_revision_sources.push(
        crate::external_library_runtime::VerifiedRevisionSource {
            model_id: sceneworks_core::refmod::REFMOD_MODEL_ID.to_owned(),
            repository: vae.repo.clone(),
            revision: vae.revision.clone(),
            path: verified.clone(),
        },
    );
    assert_eq!(
        refmod_vae_snapshot_dir(&settings, &vae_request(vae.clone(), true)).unwrap(),
        Some(verified)
    );
    let other = RefModVaeIdentity {
        revision: "0".repeat(40),
        ..vae
    };
    let error = refmod_vae_snapshot_dir(&settings, &vae_request(other, true)).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("not a source this job's model binding verified"),
        "{error}"
    );
}

/// SW-7370: a job that names MiniMax-H3-Image's encoder opens exactly the snapshot its guard
/// verified for that model, records the H3 video VAE all the same, and never falls back to the
/// video VAE's files.
#[test]
fn a_job_opens_the_h3_image_encoder_it_names_and_records_the_video_vae() {
    let _env = crate::test_env::isolate_hf_cache();
    let data = tempfile::tempdir().unwrap();
    let mut settings = crate::tests::test_settings("http://127.0.0.1:0".to_owned(), None);
    settings.data_dir = data.path().to_path_buf();
    let vae = RefModVaeIdentity {
        repo: "MiniMaxAI/MiniMax-H3".to_owned(),
        revision: "939557dc319dd91227e30195a763f272ba7f8765".to_owned(),
    };
    let encoder = RefModEncoder {
        model: "minimax_h3_image".to_owned(),
        repo: "MiniMaxAI/MiniMax-H3-Image".to_owned(),
        revision: "492fd8c4eca666f1085f57e30738c1e0d86b3439".to_owned(),
    };
    let request = |frozen| RefModCreateJob {
        encoder: encoder.clone(),
        ..vae_request(vae.clone(), frozen)
    };
    let source = |model: &str, repository: &str, revision: &str, path: &str| {
        crate::external_library_runtime::VerifiedRevisionSource {
            model_id: model.to_owned(),
            repository: repository.to_owned(),
            revision: revision.to_owned(),
            path: data.path().join(path),
        }
    };
    settings.verified_revision_sources.push(source(
        sceneworks_core::refmod::REFMOD_MODEL_ID,
        &vae.repo,
        &vae.revision,
        "video",
    ));
    assert!(refmod_vae_snapshot_dir(&settings, &request(true)).is_err());
    settings.verified_revision_sources.push(source(
        &encoder.model,
        &encoder.repo,
        &encoder.revision,
        "image",
    ));
    assert_eq!(
        refmod_vae_snapshot_dir(&settings, &request(true)).unwrap(),
        Some(data.path().join("image"))
    );
    assert_eq!(
        refmod_vae_snapshot_dir(&settings, &vae_request(vae.clone(), true)).unwrap(),
        Some(data.path().join("video"))
    );
}
