//! SW-6056 / SW-6057 — MiniMax-H3 RefMods through the API: the creation preview over mixed inputs
//! (stills, GIFs, videos, datasets, folders, masks), the `ref_mod_create` route, creation presets
//! and options, the completion registrar (atomic, idempotent, digest-verified), the RefMod catalog
//! (list/get/delete) and the `refModIds` check on video submission.
use super::support::*;
use sceneworks_core::contracts::{JobSnapshot, JobStatus, JobType};
use sceneworks_core::refmod::{
    refmod_artifact_path, RefModArtifactFacts, RefModDecodedMedia, RefModEngine, RefModEngineError,
    RefModExtractHooks, RefModExtractRequest, RefModExtraction, RefModKind,
};
use std::sync::Arc;

fn png(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    image::RgbImage::from_pixel(width, height, image::Rgb([10, 20, 30]))
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("encode image");
    out
}

fn png_16x8() -> Vec<u8> {
    png(16, 8)
}

/// A PNG whose header claims `width x height` (headers are all a probe reads).
fn png_header_only(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = png(1, 1);
    // IHDR data starts at byte 16: width then height, big-endian.
    bytes[16..20].copy_from_slice(&width.to_be_bytes());
    bytes[20..24].copy_from_slice(&height.to_be_bytes());
    bytes
}

/// A five-frame animated GIF at 10 fps.
fn animated_gif(width: u32, height: u32) -> Vec<u8> {
    use image::codecs::gif::GifEncoder;
    let mut out = Vec::new();
    {
        let mut encoder = GifEncoder::new(&mut out);
        for shade in 0..5u8 {
            encoder
                .encode_frame(image::Frame::from_parts(
                    image::RgbaImage::from_pixel(
                        width,
                        height,
                        image::Rgba([shade * 40, 0, 0, 255]),
                    ),
                    0,
                    0,
                    image::Delay::from_numer_denom_ms(100, 1),
                ))
                .unwrap();
        }
    }
    out
}

/// Validates artifacts that start with `RMOD`, 13 latent frames for `RMOD-13f` and one otherwise;
/// never extracts (the API does not extract).
struct FakeValidator;

impl RefModEngine for FakeValidator {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        Ok(())
    }

    fn validate_artifact(&self, bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        if bytes.starts_with(b"RMOD") {
            let frames = if bytes.starts_with(b"RMOD-13f") {
                13
            } else {
                1
            };
            Ok(RefModArtifactFacts {
                kind: RefModKind::Image,
                latent_t: frames,
                latent_h: 20,
                latent_w: 20,
                token_count: u64::from(frames) * 100,
                mode: "encode".to_owned(),
                concept_type: "identity".to_owned(),
                name: "Ada".to_owned(),
                extraction: None,
            })
        } else {
            Err(RefModEngineError::InvalidArtifact(
                "tensor 'latent' is missing".to_owned(),
            ))
        }
    }

    fn extract(
        &self,
        _request: &RefModExtractRequest,
        _media: RefModDecodedMedia,
        _hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        unreachable!("the API never extracts")
    }
}

/// An engine that reports itself unavailable — the shape a build without the inference RefMod
/// engine presents. The linked production engine is available, so the 503 path is driven with this.
struct UnavailableEngine;

impl RefModEngine for UnavailableEngine {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        Err(RefModEngineError::EngineUnavailable(
            "RefMod support is not available in this build".to_owned(),
        ))
    }

    fn validate_artifact(&self, _bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        self.ensure_available().map(|()| unreachable!())
    }

    fn extract(
        &self,
        _request: &RefModExtractRequest,
        _media: RefModDecodedMedia,
        _hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        unreachable!("the API never extracts")
    }
}

fn unavailable_engine() -> Option<Arc<dyn RefModEngine>> {
    Some(Arc::new(UnavailableEngine))
}

struct Fixture {
    _temp: tempfile::TempDir,
    _hf: Option<HfCacheEnvGuard>,
    app: axum::Router,
    state: crate::AppState,
    project_id: String,
}

/// An app on the shipped manifests with one project holding two images, an unreadable clip, a
/// 1280x720 clip whose header a stand-in ffmpeg reports, an animated GIF, a mask image, an image
/// whose header exceeds the source edge bound, and a media folder.
async fn fixture() -> Fixture {
    install(Some(isolate_hf_cache())).await
}

/// [`fixture`]'s app on its own data dir. A test that needs a second install passes `None`: the
/// first one holds the Hugging Face cache guard.
async fn install(hf: Option<HfCacheEnvGuard>) -> Fixture {
    let temp = tempfile::tempdir().expect("temp dir");
    std::env::set_var("SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE", "1");
    let settings = test_settings(&temp);
    sceneworks_core::builtin_manifests::seed_builtin_manifests(
        &settings.config_dir,
        sceneworks_core::builtin_manifests::SeedMode::Overwrite,
    )
    .expect("builtin manifests seed");
    let (app, state) = create_app_with_state(settings).expect("app creates");
    // The fake validator accepts `RMOD…` bytes so catalog tests need no real latent; tests of an
    // unavailable engine swap in `UnavailableEngine`.
    *state.test_hooks.refmod_engine_override.lock() = Some(Arc::new(FakeValidator));
    // Video headers come from a stand-in ffmpeg: `walk.mp4` is a 5 s 1280x720 24 fps clip; any
    // other input has no readable stream.
    let ffmpeg = temp.path().join("fake-ffmpeg.sh");
    std::fs::write(
        &ffmpeg,
        "#!/bin/sh\nfor a in \"$@\"; do case \"$a\" in *walk.mp4) printf 'Input #0, mov, from walk.mp4:\\n  Duration: 00:00:05.00, start: 0.000000\\n  Stream #0:0: Video: h264, yuv420p, 1280x720, 24 fps, 24 tbr\\nAt least one output file must be specified\\n' >&2; exit 1;; esac; done\nprintf 'Invalid data found when processing input\\n' >&2\nexit 1\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&ffmpeg, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    *state.test_hooks.refmod_ffmpeg_override.lock() = Some(ffmpeg.display().to_string());
    *state
        .test_hooks
        .model_size_estimate_disabled_override
        .lock() = Some(true);
    *state.test_hooks.pinned_metadata_override.lock() =
        Some(Arc::new(|_, _, selectors: &[String]| {
            let mut files = selectors
                .iter()
                .map(|selector| {
                    sceneworks_core::model_artifacts::portable_binding::PortableArtifactFile {
                        relative_path: std::path::PathBuf::from(
                            selector.replace('*', "fixture.safetensors"),
                        ),
                        size_bytes: 1,
                        sha256: format!("sha256:{}", "a".repeat(64)),
                    }
                })
                .collect::<Vec<_>>();
            files.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
            files.dedup_by(|left, right| left.relative_path == right.relative_path);
            files
        }));
    let project = state.project_store.create_project("RefMods").unwrap();
    let root = std::path::PathBuf::from(&project.path);
    let bytes_for = |file: &str| match file {
        "anim.gif" => animated_gif(32, 16),
        "huge.png" => png_header_only(20_000, 16),
        "c.mp4" | "walk.mp4" => b"video bytes".to_vec(),
        _ => png_16x8(),
    };
    for (asset_id, file, mime) in [
        ("img_a", "a.png", "image/png"),
        ("img_b", "b.png", "image/png"),
        ("clip_c", "c.mp4", "video/mp4"),
        ("clip_walk", "walk.mp4", "video/mp4"),
        ("gif_anim", "anim.gif", "image/gif"),
        ("mask_m", "mask.png", "image/png"),
        ("img_huge", "huge.png", "image/png"),
    ] {
        let rel = format!("assets/images/{file}");
        std::fs::create_dir_all(root.join("assets/images")).unwrap();
        std::fs::write(root.join(&rel), bytes_for(file)).unwrap();
        state
            .project_store
            .persist_generated_asset(
                &project.id,
                "job",
                "set",
                &json!({
                    "assetId": asset_id, "mediaPath": rel, "mimeType": mime,
                    "displayName": file, "createdAt": "2026-11-30T00:00:00Z",
                    "mode": "text_to_image", "model": "fixture", "adapter": "fixture",
                    "prompt": "fixture"
                }),
            )
            .unwrap();
    }
    // A media folder: upstream order is images by name, then videos; others are skipped.
    let folder = root.join("assets/references/ada");
    std::fs::create_dir_all(folder.join("nested")).unwrap();
    std::fs::write(folder.join("z.png"), png(64, 32)).unwrap();
    std::fs::write(folder.join("m.jpg"), b"not a jpeg").unwrap();
    std::fs::write(folder.join("b.webm"), b"not a video").unwrap();
    std::fs::write(folder.join("readme.txt"), b"notes").unwrap();
    Fixture {
        _temp: temp,
        _hf: hf,
        app,
        state,
        project_id: project.id,
    }
}

fn asset(id: &str) -> Value {
    json!({"kind": "asset", "assetId": id})
}

async fn preview(fixture: &Fixture, body: Value) -> (StatusCode, Value) {
    request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/projects/{}/ref-mods/preview", fixture.project_id),
        body,
    )
    .await
}

async fn create_job(fixture: &Fixture, body: Value) -> (StatusCode, Value) {
    request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/projects/{}/ref-mods/jobs", fixture.project_id),
        body,
    )
    .await
}

/// The JobSnapshot of a created RefMod job, completed with the result a worker would report.
async fn completed_job(fixture: &Fixture, job_id: &str, artifact_sha256: &str) -> JobSnapshot {
    let mut job = fixture.state.jobs_store.get_job(job_id).expect("job");
    job.status = JobStatus::Completed;
    job.result = json!({
        "refModId": job.payload["refModId"],
        "artifactSha256": artifact_sha256,
        "artifactBytes": 11,
        "kind": "image", "latentT": 1, "latentH": 20, "latentW": 20, "tokenCount": 100,
        "extraction": {"latentShape": [24, 1, 20, 20], "tokens": 100, "sources": 1,
                       "stackedFrames": 1, "keptFrames": [0]},
        "provenance": {
            "sources": [{"label": "a.png", "origin": {"kind": "asset", "assetId": "img_a"},
                         "sha256": "f".repeat(64)}],
            "engineRevision": "e".repeat(40),
            "backend": "mlx"
        }
    })
    .as_object()
    .unwrap()
    .clone();
    job
}

/// End a creation job the test completed by hand (its registration ran directly): a queued job
/// still owns its RefMod id, so the catalog entry could not be deleted under it (SW-6062).
async fn end_creation_job(fixture: &Fixture, job_id: &str) {
    let (status, body) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert!(status.is_success(), "{status}: {body}");
}

fn publish(fixture: &Fixture, ref_mod_id: &str, bytes: &[u8]) -> String {
    let path = refmod_artifact_path(&fixture.state.settings.data_dir, ref_mod_id).unwrap();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, bytes).unwrap();
    sceneworks_core::hashing::sha256_bytes(bytes)
}

#[tokio::test]
async fn preview_plans_stills_from_their_headers_without_a_model() {
    let fixture = fixture().await;
    let (status, preview_body) = preview(
        &fixture,
        json!({"inputs": [asset("img_a"), asset("img_b")], "recipe": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview_body}");
    let plan = &preview_body["plan"];
    // 16x8 -> 32x32 (side floor) -> 320x320 (min-size floor) -> 20x20 latent -> 100 tokens/frame.
    assert_eq!(plan["sources"][0]["pixelWidth"], 320);
    assert_eq!(plan["tokensPerFrame"], 100);
    assert_eq!(plan["stackedFrames"], 2);
    assert_eq!(plan["estimatedTokens"], 200);
    assert_eq!(plan["tokenBudget"], 8192);
    assert_eq!(plan["recipe"]["mode"], "encode");
    assert_eq!(preview_body["exact"], true);
    assert_eq!(preview_body["sources"][0]["status"], "planned");
    assert_eq!(preview_body["sources"][0]["original"]["width"], 16);

    // A budget of 100 keeps one frame; the estimate is then an upper bound.
    let (_, fitted) = preview(
        &fixture,
        json!({"inputs": [asset("img_a"), asset("img_b")], "recipe": {"maxTokens": 100}}),
    )
    .await;
    assert_eq!(fitted["plan"]["budgetFit"], true);
    assert_eq!(fitted["plan"]["estimatedTokens"], 100);
}

/// AC2: a mixed dataset — stills, an animated GIF, a video, an unreadable clip, a project folder
/// and a broadcast mask — previews with every exclusion and skip named, every frame/crop decision,
/// and the estimated tokens, from headers alone.
#[tokio::test]
async fn preview_reports_mixed_media_exclusions_and_frame_decisions() {
    let fixture = fixture().await;
    let (status, body) = preview(
        &fixture,
        json!({
            "inputs": [
                asset("img_a"),
                asset("gif_anim"),
                asset("clip_walk"),
                asset("clip_c"),
                {"kind": "folder", "path": "assets/references/ada"},
            ],
            "mask": {"kind": "broadcast", "assetId": "mask_m"},
            "load": {"gifFrames": "all", "maxFrames": 48},
            "recipe": {"mode": "encode", "latentFrames": 9, "multiplier": 2, "backgroundRetention": 0.3},
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let sources = body["sources"].as_array().unwrap();
    let labels: Vec<_> = sources
        .iter()
        .map(|s| s["label"].as_str().unwrap())
        .collect();
    // Folder: m.jpg, z.png (images by name), then b.webm (video); readme.txt and nested/ skipped.
    assert_eq!(
        labels,
        ["a.png", "anim.gif", "walk.mp4", "c.mp4", "m.jpg", "z.png", "b.webm"]
    );
    let status_of = |label: &str| {
        sources
            .iter()
            .find(|s| s["label"] == label)
            .map(|s| s["status"].as_str().unwrap().to_owned())
            .unwrap()
    };
    for unreadable in ["c.mp4", "m.jpg", "b.webm"] {
        assert_eq!(status_of(unreadable), "excluded", "{unreadable}");
        let source = sources.iter().find(|s| s["label"] == unreadable).unwrap();
        assert!(!source["reason"].as_str().unwrap().is_empty());
    }
    // The GIF is a 5-frame video at 10 fps; the clip's 120 frames are capped to maxFrames (48)
    // at the load-time maxEdge (1024): 1280x720 -> 1024x576.
    let gif = sources.iter().find(|s| s["label"] == "anim.gif").unwrap();
    assert_eq!(gif["original"]["frames"], 5);
    assert_eq!(gif["decoded"]["frames"], 5);
    let walk = sources.iter().find(|s| s["label"] == "walk.mp4").unwrap();
    assert_eq!(walk["original"]["frames"], 120);
    assert_eq!(walk["framesEstimated"], true);
    assert_eq!(
        walk["decoded"],
        json!({"width": 1024, "height": 576, "frames": 48})
    );
    assert_eq!(body["framesEstimated"], true);
    assert_eq!(body["exact"], false);
    let skipped: Vec<_> = body["skipped"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["name"].as_str().unwrap())
        .collect();
    assert_eq!(skipped, ["nested", "readme.txt"]);
    assert_eq!(body["masks"][0]["origin"]["assetId"], "mask_m");
    // The plan: exclusions with reasons, a shared encode canvas, sampled video frames, tokens.
    let plan = &body["plan"];
    assert_eq!(plan["excluded"].as_array().unwrap().len(), 3);
    assert_eq!(plan["imageCount"], 2);
    assert_eq!(plan["videoCount"], 2);
    assert_eq!(plan["mask"]["kind"], "broadcast");
    let walk_plan = plan["sources"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["label"] == "walk.mp4")
        .unwrap();
    assert!(walk_plan["frameIndices"].as_array().unwrap().len() <= 9);
    assert!(walk_plan["crop"].is_object(), "{walk_plan}");
    assert!(plan["estimatedTokens"].as_u64().unwrap() > 0);
    let tags: Vec<_> = plan["tags"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect();
    assert!(tags.contains(&"2 img, 2 vid"), "{tags:?}");
    assert!(tags.contains(&"x2 repeat"), "{tags:?}");
    assert!(tags.contains(&"masked (bg_retention=0.3)"), "{tags:?}");
}

#[tokio::test]
async fn preview_and_create_refuse_out_of_contract_requests_with_actionable_errors() {
    let fixture = fixture().await;
    for (body, needle) in [
        (
            json!({"inputs": [], "recipe": {"name": "x"}}),
            "at least one",
        ),
        (
            json!({"inputs": [asset("missing")], "recipe": {"name": "x"}}),
            "asset missing",
        ),
        // An oversize header is refused by the engine's source edge bound, naming the source.
        (
            json!({"inputs": [asset("img_huge")], "recipe": {"name": "x"}}),
            "huge.png",
        ),
        (
            json!({"inputs": [asset("clip_c")], "recipe": {"name": "x"}}),
            "could be read",
        ),
        (
            json!({"inputs": [{"kind": "folder", "path": "../escape"}], "recipe": {"name": "x"}}),
            "project-relative folder",
        ),
        (
            json!({"inputs": [{"kind": "folder", "path": "films"}], "recipe": {"name": "x"}}),
            "media folders",
        ),
        (
            json!({"inputs": [{"kind": "folder", "path": "training/uploads/x"}], "recipe": {"name": "x"}}),
            "assets/ or training/datasets/",
        ),
        (
            json!({"inputs": [{"kind": "dataset", "datasetId": "ds_missing"}], "recipe": {"name": "x"}}),
            "dataset ds_missing",
        ),
        (
            json!({"inputs": [asset("img_a"), asset("img_b")], "mask": {"kind": "perSource", "assetIds": ["mask_m"]}, "recipe": {"name": "x"}}),
            "1 masks for 2 sources",
        ),
        (
            json!({"inputs": [asset("img_a")], "mask": {"kind": "broadcast", "assetId": "clip_c"}, "recipe": {"name": "x"}}),
            "a mask must be an image",
        ),
        (
            json!({"inputs": [asset("img_a")], "load": {"maxEdge": 1000}, "recipe": {"name": "x"}}),
            "maxEdge",
        ),
        (
            json!({"inputs": [asset("img_a")], "recipe": {"name": "x", "shortEdge": 1000}}),
            "shortEdge",
        ),
        (
            json!({"inputs": [asset("img_a")], "recipe": {"name": "x", "poolW": 5}}),
            "poolW",
        ),
        (
            json!({"inputs": [asset("img_a")], "recipe": {"name": "x", "mode": "training", "canvas": {"kind": "fixed", "width": 512, "height": 512}}}),
            "fixed canvas",
        ),
        (
            json!({"inputs": [asset("img_a")], "recipe": {"name": "x", "pool": 16}}),
            "unknown field",
        ),
        (
            json!({"inputs": [asset("img_a")], "recipe": {"name": "x", "conceptType": "mood"}}),
            "unknown variant",
        ),
    ] {
        for route in ["preview", "jobs"] {
            let (status, error) = request(
                fixture.app.clone(),
                "POST",
                &format!("/api/v1/projects/{}/ref-mods/{route}", fixture.project_id),
                body.clone(),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{route} {body}: {error}");
            assert!(
                error["detail"]
                    .as_str()
                    .is_some_and(|detail| detail.contains(needle)),
                "{route} {body}: {error}"
            );
        }
    }
    // Creation additionally needs a name; a preview does not.
    let (status, error) = create_job(
        &fixture,
        json!({"inputs": [asset("img_a")], "recipe": {"name": ""}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(error["detail"]
        .as_str()
        .unwrap()
        .contains("give the RefMod a name"));
    let (status, _) = preview(&fixture, json!({"inputs": [asset("img_a")]})).await;
    assert_eq!(status, StatusCode::OK);
    // Unknown top-level fields and input kinds are refused rather than dropped.
    for body in [
        json!({"sourceAssetIds": ["img_a"], "recipe": {"name": "x"}}),
        json!({"inputs": [{"kind": "url", "url": "http://x"}]}),
    ] {
        let (status, _) = create_job(&fixture, body.clone()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    }
}

#[tokio::test]
async fn create_queues_a_ref_mod_create_job_with_the_full_recipe_inputs_and_vae() {
    let fixture = fixture().await;
    let (status, job) = create_job(
        &fixture,
        json!({
            "inputs": [asset("img_b"), asset("img_a"), {"kind": "folder", "path": "assets/references/ada"}],
            "mask": {"kind": "broadcast", "assetId": "mask_m"},
            "load": {"maxItems": 8},
            "recipe": {"name": " Ada ", "description": "portraits", "tags": ["face", "face"],
                       "conceptType": "clothing", "crop": "stretch", "dedupThreshold": 0.05}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["type"], "ref_mod_create");
    assert_eq!(job["title"], "Create RefMod — Ada");
    let payload = &job["payload"];
    assert!(payload["refModId"]
        .as_str()
        .is_some_and(|id| id.starts_with("refmod_")));
    assert_eq!(payload["inputs"][0], asset("img_b"));
    assert_eq!(payload["inputs"][2]["kind"], "folder");
    assert_eq!(
        payload["mask"],
        json!({"kind": "broadcast", "assetId": "mask_m"})
    );
    assert_eq!(payload["load"]["maxItems"], 8);
    assert_eq!(payload["load"]["maxFrames"], 240);
    // The full engine recipe: the identity preset with the authored fields replaced, normalized.
    let mut expected =
        serde_json::to_value(sceneworks_core::refmod::RefModRecipe::identity("Ada")).unwrap();
    expected["description"] = json!("portraits");
    expected["tags"] = json!(["face"]);
    expected["conceptType"] = json!("clothing");
    expected["crop"] = json!("stretch");
    expected["dedupThreshold"] = json!(0.05);
    assert_eq!(payload["recipe"], expected);
    assert_eq!(payload["vae"]["repo"], "MiniMaxAI/MiniMax-H3");
    assert_eq!(
        payload["vae"]["revision"].as_str().map(str::len),
        Some(40),
        "the VAE identity is the catalog's pinned revision"
    );
    assert!(payload["plan"]["estimatedTokens"].as_u64().unwrap() > 0);
    assert_eq!(payload["plan"]["sources"], 3);
    assert_eq!(payload["plan"]["excluded"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn dataset_moves_wait_for_single_and_batch_refmod_consumers() {
    let fixture = fixture().await;
    let (_, destination) = create_project(fixture.app.clone(), &"Destination").await;
    for batch in [false, true] {
        let (_, dataset) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/projects/{}/training/datasets", fixture.project_id),
            json!({"name":"Source set","items":[{"assetId":"img_a"}]}),
        )
        .await;
        let dataset_id = dataset["id"].as_str().unwrap();
        let (route, body) = if batch {
            (
                format!(
                    "/api/v1/projects/{}/ref-mods/batch/jobs",
                    fixture.project_id
                ),
                json!({"items":[{"datasetId":dataset_id}],"recipe":{"name":"Batch"}}),
            )
        } else {
            (
                format!("/api/v1/projects/{}/ref-mods/jobs", fixture.project_id),
                json!({"inputs":[{"kind":"dataset","datasetId":dataset_id}],"recipe":{"name":"Single"}}),
            )
        };
        let (status, job) = request(fixture.app.clone(), "POST", &route, body).await;
        assert_eq!(status, StatusCode::CREATED, "{job}");
        let move_path = format!(
            "/api/v1/projects/{}/training/datasets/{dataset_id}/move",
            fixture.project_id
        );
        let move_body = json!({"destinationProjectId":destination["id"],"expectedVersion":1});
        let (status, refused) =
            request(fixture.app.clone(), "POST", &move_path, move_body.clone()).await;
        assert_eq!(status, StatusCode::CONFLICT, "{refused}");
        let job_id = job["id"].as_str().unwrap();
        let (status, canceled) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/cancel"),
            json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{canceled}");
        let (status, moved) = request(fixture.app.clone(), "POST", &move_path, move_body).await;
        assert_eq!(status, StatusCode::OK, "{moved}");
    }
}

/// Datasets built in the dataset editor are a source: every item, in dataset order.
#[tokio::test]
async fn a_training_dataset_is_a_source_in_dataset_order() {
    let fixture = fixture().await;
    let (status, dataset) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/projects/{}/training/datasets", fixture.project_id),
        json!({
            "name": "Ada set",
            "items": [{"assetId": "img_b"}, {"assetId": "img_a"}],
        }),
    )
    .await;
    assert!(status.is_success(), "{status}: {dataset}");
    let dataset_id = dataset["id"].as_str().unwrap();
    let (status, body) = preview(
        &fixture,
        json!({"inputs": [{"kind": "dataset", "datasetId": dataset_id}], "recipe": {"name": "Ada"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let sources = body["sources"].as_array().unwrap();
    assert_eq!(sources.len(), 2);
    assert!(sources.iter().all(|s| s["status"] == "planned"), "{body}");
    assert_eq!(sources[0]["origin"]["kind"], "datasetItem");
    assert_eq!(sources[0]["origin"]["datasetId"], dataset_id);
    assert_eq!(sources[0]["origin"]["assetId"], "img_b");
    assert_eq!(body["plan"]["stackedFrames"], 2);

    // Only the chosen items, still in dataset order; the queued job carries the choice.
    let items: Vec<&str> = dataset["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    let chosen = |item_ids: Value| json!({"inputs": [{"kind": "dataset", "datasetId": dataset_id, "itemIds": item_ids}], "recipe": {"name": "Ada"}});
    let (status, body) = preview(&fixture, chosen(json!([items[1], items[0]]))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["sources"][0]["origin"]["itemId"], items[0]);
    assert_eq!(body["sources"][1]["origin"]["itemId"], items[1]);
    let (status, body) = preview(&fixture, chosen(json!([items[1]]))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["sources"].as_array().unwrap().len(), 1);
    assert_eq!(body["sources"][0]["origin"]["assetId"], "img_a");
    assert_eq!(body["plan"]["stackedFrames"], 1);
    let (status, job) = create_job(&fixture, chosen(json!([items[1]]))).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(
        job["payload"]["inputs"],
        chosen(json!([items[1]]))["inputs"]
    );
    // An item removed from the dataset since is named, not skipped.
    let (status, error) = preview(&fixture, chosen(json!([items[0], "item_gone"]))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error["detail"]
        .as_str()
        .unwrap()
        .contains("no longer has item item_gone"));

    // Dataset subject masks: with no mask stored anywhere the request is refused.
    let masked_body = json!({
        "inputs": [{"kind": "dataset", "datasetId": dataset_id}, asset("img_a")],
        "mask": {"kind": "datasetSubjectMasks"},
        "recipe": {"name": "Ada"},
    });
    let (status, error) = preview(&fixture, masked_body.clone()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error["detail"]
        .as_str()
        .unwrap()
        .contains("none of the sources has a subject mask"));
    // A stored subject mask (keyed by the item's content hash) masks the dataset items; the
    // non-dataset source is extracted unmasked and the preview says so.
    let hash = dataset["items"][0]["contentHash"]
        .as_str()
        .unwrap()
        .to_owned();
    let project = fixture
        .state
        .project_store
        .get_project(&fixture.project_id)
        .unwrap();
    let masks = std::path::PathBuf::from(&project.path)
        .join("training/datasets")
        .join(dataset_id)
        .join("masks");
    std::fs::create_dir_all(&masks).unwrap();
    std::fs::write(masks.join(format!("{hash}.png")), png_16x8()).unwrap();
    let (status, body) = preview(&fixture, masked_body).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["plan"]["mask"],
        json!({"kind": "perSource", "count": 3})
    );
    let origins: Vec<&str> = body["masks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|mask| mask["origin"]["kind"].as_str().unwrap())
        .collect();
    // Both dataset items share the fixture's bytes, so both carry the mask.
    assert_eq!(
        origins,
        ["datasetSubjectMask", "datasetSubjectMask", "unmasked"]
    );
    assert_eq!(
        body["maskWarnings"],
        json!(["a.png is extracted unmasked: it is not a dataset item"])
    );
}

/// AC3: creation presets round-trip every effective option; built-ins are the engine's presets and
/// read-only; options carry the concept list with upstream's descriptions.
#[tokio::test]
async fn presets_round_trip_every_option_and_options_come_from_the_engine() {
    let fixture = fixture().await;
    let (status, options) = request(
        fixture.app.clone(),
        "GET",
        "/api/v1/ref-mod-options",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(options["concepts"].as_array().unwrap().len(), 6);
    assert_eq!(options["concepts"][2]["id"], "pose_motion");
    assert_eq!(
        options["concepts"][2]["description"],
        "a pose, dance, gesture, camera move"
    );
    assert_eq!(options["defaults"]["recipe"]["mode"], "encode");
    assert_eq!(options["defaults"]["recipe"]["maxTokens"], 8192);
    assert_eq!(options["bounds"]["shortEdge"]["step"], 64);
    assert_eq!(options["bounds"]["maxTokens"]["max"], 65536);

    let (status, presets) = request(
        fixture.app.clone(),
        "GET",
        "/api/v1/ref-mod-presets",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let ids: Vec<_> = presets
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids,
        ["builtin_identity", "builtin_pooled", "builtin_refined"]
    );
    assert_eq!(presets[1]["recipe"]["mode"], "training");
    assert_eq!(presets[1]["recipe"]["refineSteps"], 0);
    assert_eq!(presets[2]["recipe"]["refineSteps"], 500);

    // Every field off its default, saved and read back unchanged.
    let recipe = json!({
        "name": "", "description": "walk cycle", "conceptType": "pose_motion", "tags": ["gait"],
        "mode": "training", "shortEdge": 768, "canvas": {"kind": "firstSource"}, "crop": "stretch",
        "poolH": 8, "poolW": 12, "latentFrames": 7, "frameSnap": "none", "refineSteps": 250,
        "refineLr": 0.05, "multiplier": 3, "maxTokens": 4096, "dedupThreshold": 0.1,
        "backgroundRetention": 0.4,
    });
    let load = json!({"maxItems": 12, "maxFrames": 96, "maxEdge": 768, "gifFrames": "all"});
    let (status, saved) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/ref-mod-presets",
        json!({"name": "Walk", "recipe": recipe, "load": load}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{saved}");
    let id = saved["id"].as_str().unwrap().to_owned();
    assert_eq!(saved["recipe"], recipe);
    assert_eq!(saved["load"], load);
    // Rename only; the recipe is untouched.
    let (status, renamed) = request(
        fixture.app.clone(),
        "PATCH",
        &format!("/api/v1/ref-mod-presets/{id}"),
        json!({"name": "Walk cycle"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{renamed}");
    let (_, listed) = request(
        fixture.app.clone(),
        "GET",
        "/api/v1/ref-mod-presets",
        Value::Null,
    )
    .await;
    let stored = listed
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == id.as_str())
        .unwrap()
        .clone();
    assert_eq!(stored["name"], "Walk cycle");
    assert_eq!(stored["recipe"], recipe);
    assert_eq!(stored["load"], load);
    assert_eq!(stored["builtin"], false);
    // One preset by id (built-in or saved), as MCP's get_ref_mod_preset reads it.
    let (status, one) = request(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/ref-mod-presets/{id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(one, stored);
    let (status, builtin) = request(
        fixture.app.clone(),
        "GET",
        "/api/v1/ref-mod-presets/builtin_refined",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(builtin["recipe"]["refineSteps"], 500);
    // The saved recipe queues exactly as stored (plus the RefMod name).
    let mut named = recipe.clone();
    named["name"] = json!("Walker");
    let (status, job) = create_job(
        &fixture,
        json!({"inputs": [asset("img_a")], "recipe": named, "load": load}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["recipe"], named);
    assert_eq!(job["payload"]["load"], load);
    // Out-of-contract presets are refused; built-ins are read-only.
    for body in [
        json!({"name": "", "recipe": {}}),
        json!({"name": "x", "recipe": {"poolH": 3}}),
        json!({"name": "x", "load": {"maxFrames": 1}}),
    ] {
        let (status, _) = request(
            fixture.app.clone(),
            "POST",
            "/api/v1/ref-mod-presets",
            body.clone(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }
    let (status, _) = request(
        fixture.app.clone(),
        "DELETE",
        "/api/v1/ref-mod-presets/builtin_identity",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = request(
        fixture.app.clone(),
        "DELETE",
        &format!("/api/v1/ref-mod-presets/{id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = request(
        fixture.app.clone(),
        "DELETE",
        &format!("/api/v1/ref-mod-presets/{id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn cancel_retry_and_duplicate_ride_the_shared_job_infrastructure() {
    let fixture = fixture().await;
    let (_, job) = create_job(
        &fixture,
        json!({"inputs": [{"kind": "asset", "assetId": "img_a"}], "recipe": {"name": "Ada"}}),
    )
    .await;
    let job_id = job["id"].as_str().unwrap().to_owned();
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();

    // A queued job cancels immediately, and a canceled RefMod registers nothing.
    let (status, canceled) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert!(status.is_success(), "{status}: {canceled}");
    assert_eq!(canceled["status"], "canceled");
    let (_, list) = request(fixture.app.clone(), "GET", "/api/v1/ref-mods", Value::Null).await;
    assert_eq!(list, json!([]));

    // Retry re-queues the SAME RefMod (an idempotent re-publication of one id).
    let (status, retried) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/retry"),
        json!({}),
    )
    .await;
    assert!(status.is_success(), "{status}: {retried}");
    assert_eq!(retried["status"], "queued");
    assert_eq!(retried["payload"]["refModId"], ref_mod_id.as_str());

    // Duplicate builds a NEW RefMod (a server-minted id; caller changes are refused elsewhere).
    let (status, duplicate) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({"payloadChanges": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{duplicate}");
    assert_eq!(duplicate["type"], "ref_mod_create");
    let fresh = duplicate["payload"]["refModId"].as_str().unwrap();
    assert!(fresh.starts_with("refmod_"));
    assert_ne!(fresh, ref_mod_id);
    assert_eq!(duplicate["payload"]["recipe"]["name"], "Ada");
}

#[tokio::test]
async fn completion_registers_a_verified_entry_idempotently() {
    let fixture = fixture().await;
    let (_, job) = create_job(
        &fixture,
        json!({"inputs": [{"kind": "asset", "assetId": "img_a"}], "recipe": {"name": "Ada", "tags": ["face"]}}),
    )
    .await;
    let job_id = job["id"].as_str().unwrap();
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();
    let sha = publish(&fixture, &ref_mod_id, b"RMOD-latent");
    let completed = completed_job(&fixture, job_id, &sha).await;

    // Registration, then a replayed registration (restart recovery): one entry, createdAt kept.
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .expect("a ref_mod_create job always reports");
    assert_eq!(status["refModRegistered"], true, "{status:?}");
    let (_, first) = request(fixture.app.clone(), "GET", "/api/v1/ref-mods", Value::Null).await;
    crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .unwrap();
    let (status, list) = request(fixture.app.clone(), "GET", "/api/v1/ref-mods", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let list = list.as_array().unwrap();
    assert_eq!(list.len(), 1, "{list:?}");
    let entry = &list[0];
    assert_eq!(entry["id"], ref_mod_id.as_str());
    assert_eq!(entry["createdAt"], first[0]["createdAt"]);
    assert_eq!(entry["name"], "Ada");
    assert_eq!(entry["conceptType"], "identity");
    assert_eq!(entry["tags"], json!(["face"]));
    assert_eq!(entry["installState"], "installed");
    assert_eq!(entry["tokenCount"], 100);
    assert_eq!(entry["baseModel"], "minimax_h3_ref");
    assert_eq!(entry["artifactSha256"], sha.as_str());
    // AC2/AC3: the full recipe, the concept's upstream description and the extractor's record of
    // the actual geometry and tokens are catalogued.
    assert_eq!(entry["mode"], "encode");
    assert_eq!(
        entry["conceptDescription"],
        "a specific person/character — use mode=\"encode\" for this"
    );
    assert_eq!(entry["recipe"]["shortEdge"], 1024);
    assert_eq!(entry["recipe"]["canvas"], json!({"kind": "firstSource"}));
    assert_eq!(entry["extraction"]["latentShape"], json!([24, 1, 20, 20]));
    assert_eq!(entry["extraction"]["tokens"], 100);
    assert_eq!(entry["load"]["maxFrames"], 240);
    let provenance = &entry["provenance"];
    assert_eq!(provenance["sources"][0]["origin"]["assetId"], "img_a");
    assert_eq!(provenance["vae"]["repo"], "MiniMaxAI/MiniMax-H3");
    assert_eq!(provenance["engineRevision"], "e".repeat(40));
    assert_eq!(provenance["backend"], "mlx");
    assert_eq!(provenance["recipe"]["maxTokens"], 8192);
    assert_eq!(provenance["artifactSha256"], sha.as_str());
    assert_eq!(provenance["jobId"], job_id);
    assert_eq!(provenance["sourceProjectId"], fixture.project_id.as_str());

    // GET by id; RefMods never appear in the LoRA catalog.
    let (status, one) = request(
        fixture.app.clone(),
        "GET",
        &format!("/api/v1/ref-mods/{ref_mod_id}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(one["id"], ref_mod_id.as_str());
    let (_, loras) = request(fixture.app.clone(), "GET", "/api/v1/loras", Value::Null).await;
    assert!(!loras.to_string().contains(&ref_mod_id));
}

/// SW-6062: a retried single creation stages its bytes over the registered RefMod. They replace the
/// file only when no queued or running render pinned it, and a failed swap keeps the earlier entry.
#[tokio::test]
async fn a_retried_creation_swaps_its_file_in_only_when_no_render_uses_it() {
    a_staged_swap_waits_for_renders("minimax_h3_ref").await;
}

#[tokio::test]
async fn a_retried_creation_swaps_its_file_in_only_when_no_image_render_uses_it() {
    a_staged_swap_waits_for_renders("minimax_h3_image").await;
}

async fn a_staged_swap_waits_for_renders(render_model: &str) {
    let fixture = fixture().await;
    let (_, job) = create_job(
        &fixture,
        json!({"inputs": [{"kind": "asset", "assetId": "img_a"}], "recipe": {"name": "Ada"}}),
    )
    .await;
    let job_id = job["id"].as_str().unwrap().to_owned();
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();
    let data_dir = fixture.state.settings.data_dir.clone();
    let artifact = refmod_artifact_path(&data_dir, &ref_mod_id).unwrap();
    let staged =
        sceneworks_core::refmod::refmod_staged_artifact_path(&data_dir, &ref_mod_id).unwrap();
    let first_sha = publish(&fixture, &ref_mod_id, b"RMOD-first");
    let first = completed_job(&fixture, &job_id, &first_sha).await;
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &first)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], true, "{status:?}");

    let engine = crate::refmods::refmod_engine(&fixture.state);
    let retried = |bytes: &'static [u8]| {
        let published = sceneworks_core::refmod::publish_refmod_artifact_staged(
            engine.as_ref(),
            &data_dir,
            &ref_mod_id,
            bytes,
            &|| false,
        )
        .unwrap();
        assert!(published.staged);
        let (fixture, job_id) = (&fixture, &job_id);
        async move {
            let mut job = completed_job(fixture, job_id, &published.sha256).await;
            job.result.insert("staged".to_owned(), json!(true));
            (job, published.sha256)
        }
    };
    let catalog_sha = || async {
        request(
            fixture.app.clone(),
            "GET",
            &format!("/api/v1/ref-mods/{ref_mod_id}"),
            Value::Null,
        )
        .await
        .1["artifactSha256"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let disk_sha = || sceneworks_core::hashing::sha256_file(&artifact).unwrap();

    // A queued render pinned the current file.
    let (status, render) = submit_render(&fixture, render_model, json!([{"id": ref_mod_id}])).await;
    assert_eq!(status, StatusCode::CREATED, "{render}");
    let (retry, _) = retried(b"RMOD-second").await;
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &retry)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], false, "{status:?}");
    assert!(status["refModRegistrationError"]
        .as_str()
        .unwrap()
        .contains(render["id"].as_str().unwrap()));
    assert_eq!(catalog_sha().await, first_sha);
    assert_eq!(disk_sha(), first_sha, "the pinned file stays");
    assert!(!staged.exists(), "the refused bytes are removed");
    end_creation_job(&fixture, render["id"].as_str().unwrap()).await;

    // The swap itself fails (a directory is in the artifact's place): the earlier entry comes back.
    let (retry, _) = retried(b"RMOD-swap-fails").await;
    let aside = data_dir.join("aside.safetensors");
    std::fs::rename(&artifact, &aside).unwrap();
    std::fs::create_dir_all(artifact.join("in-the-way")).unwrap();
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &retry)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], false, "{status:?}");
    std::fs::remove_dir_all(&artifact).unwrap();
    std::fs::rename(&aside, &artifact).unwrap();
    assert_eq!(catalog_sha().await, first_sha);
    assert!(!staged.exists());

    // With no render using it the new file replaces the old one, and a replayed completion (the
    // staged file is gone by then) registers the same entry again.
    let (retry, second_sha) = retried(b"RMOD-second").await;
    for _ in 0..2 {
        let status = crate::refmods::register_completed_ref_mod(&fixture.state, &retry)
            .await
            .unwrap();
        assert_eq!(status["refModRegistered"], true, "{status:?}");
        assert_eq!(catalog_sha().await, second_sha);
        assert_eq!(disk_sha(), second_sha);
        assert!(!staged.exists());
    }
}

/// SW-6062: pinning a render's RefMods and queuing it is one step against a delete or a staged
/// replacement of their files, for a new render, a retry and a duplicate.
#[tokio::test]
async fn a_render_is_never_queued_while_its_ref_mod_is_being_changed() {
    queuing_and_changing_exclude_each_other("minimax_h3_ref").await;
}

#[tokio::test]
async fn an_image_render_is_never_queued_while_its_ref_mod_is_being_changed() {
    queuing_and_changing_exclude_each_other("minimax_h3_image").await;
}

async fn queuing_and_changing_exclude_each_other(render_model: &str) {
    let fixture = fixture().await;
    let ref_mod_id = registered_ref_mod(&fixture, b"RMOD-first").await;
    let (status, earlier) =
        submit_render(&fixture, render_model, json!([{"id": ref_mod_id}])).await;
    assert_eq!(status, StatusCode::CREATED, "{earlier}");
    let earlier_id = earlier["id"].as_str().unwrap().to_owned();
    end_creation_job(&fixture, &earlier_id).await;
    let renders = || {
        let jobs = fixture.state.jobs_store.list_jobs(None, None, 100).unwrap();
        jobs.iter()
            .filter(|job| job.payload.get("refModIds").is_some())
            .count()
    };
    let replay = |action: &'static str| {
        let (app, route) = (
            fixture.app.clone(),
            format!("/api/v1/jobs/{earlier_id}/{action}"),
        );
        async move { request(app, "POST", &route, json!({"payloadChanges": {}})).await }
    };
    let wait = std::time::Duration::from_millis(300);

    // A change is between its "no render uses this file" check and the file itself.
    let changing = crate::refmods::REFMOD_LOCK.lock().await;
    let mut submit = Box::pin(submit_render(
        &fixture,
        render_model,
        json!([{"id": ref_mod_id}]),
    ));
    let mut retry = Box::pin(replay("retry"));
    let mut duplicate = Box::pin(replay("duplicate"));
    assert!(tokio::time::timeout(wait, &mut submit).await.is_err());
    assert!(tokio::time::timeout(wait, &mut retry).await.is_err());
    assert!(tokio::time::timeout(wait, &mut duplicate).await.is_err());
    assert_eq!(renders(), 1, "nothing was queued meanwhile");
    // A render that selects no RefMod does not wait for it.
    let plain = submit_render(&fixture, render_model, json!([]));
    tokio::time::timeout(std::time::Duration::from_secs(30), plain)
        .await
        .expect("a render without RefMods takes no lock");
    drop(changing);
    let (submitted, retried, duplicated) = tokio::join!(submit, retry, duplicate);
    for (status, body) in [submitted, retried, duplicated] {
        assert_eq!(status, StatusCode::CREATED, "{body}");
    }

    // The other way round: a delete waits for a render that is being queued, then sees it.
    let queuing = crate::refmods::REFMOD_LOCK.lock().await;
    let route = format!("/api/v1/ref-mods/{ref_mod_id}");
    let mut delete = Box::pin(request(fixture.app.clone(), "DELETE", &route, Value::Null));
    assert!(tokio::time::timeout(wait, &mut delete).await.is_err());
    drop(queuing);
    assert_eq!(delete.await.0, StatusCode::CONFLICT);
}

#[tokio::test]
async fn a_missing_or_tampered_artifact_registers_nothing() {
    let fixture = fixture().await;
    let (_, job) = create_job(
        &fixture,
        json!({"inputs": [{"kind": "asset", "assetId": "img_a"}], "recipe": {"name": "Ada"}}),
    )
    .await;
    let job_id = job["id"].as_str().unwrap();
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();

    // No published file (a failed or canceled run never renames one into place).
    let missing = completed_job(&fixture, job_id, &"0".repeat(64)).await;
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &missing)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], false);
    assert!(status["refModRegistrationError"]
        .as_str()
        .unwrap()
        .contains("missing"));

    // A file whose digest differs from the worker's report.
    publish(&fixture, &ref_mod_id, b"RMOD-other");
    let tampered = completed_job(&fixture, job_id, &"0".repeat(64)).await;
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &tampered)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], false);
    let (_, list) = request(fixture.app.clone(), "GET", "/api/v1/ref-mods", Value::Null).await;
    assert_eq!(list, json!([]));

    // Other job types never reach the RefMod registrar.
    let mut other = tampered.clone();
    other.job_type = JobType::LoraTrain;
    assert!(
        crate::refmods::register_completed_ref_mod(&fixture.state, &other)
            .await
            .is_none()
    );
}

#[tokio::test]
async fn delete_removes_the_entry_and_its_artifact() {
    let fixture = fixture().await;
    let (_, job) = create_job(
        &fixture,
        json!({"inputs": [{"kind": "asset", "assetId": "img_a"}], "recipe": {"name": "Ada"}}),
    )
    .await;
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();
    let sha = publish(&fixture, &ref_mod_id, b"RMOD-latent");
    let completed = completed_job(&fixture, job["id"].as_str().unwrap(), &sha).await;
    crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .unwrap();
    // SW-6062: a queued creation job owns its RefMod, so delete waits for it to be over.
    let route = format!("/api/v1/ref-mods/{ref_mod_id}");
    let (status, refused) = request(fixture.app.clone(), "DELETE", &route, Value::Null).await;
    assert_eq!(status, StatusCode::CONFLICT, "{refused}");
    end_creation_job(&fixture, job["id"].as_str().unwrap()).await;

    let (status, _) = request(fixture.app.clone(), "DELETE", &route, Value::Null).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(
        !refmod_artifact_path(&fixture.state.settings.data_dir, &ref_mod_id)
            .unwrap()
            .parent()
            .unwrap()
            .exists()
    );
    let (status, _) = request(fixture.app.clone(), "GET", &route, Value::Null).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = request(fixture.app.clone(), "DELETE", &route, Value::Null).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = request(
        fixture.app.clone(),
        "DELETE",
        "/api/v1/ref-mods/lora_x",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

async fn registered_ref_mod(fixture: &Fixture, bytes: &[u8]) -> String {
    let (_, job) = create_job(
        fixture,
        json!({"inputs": [{"kind": "asset", "assetId": "img_a"}], "recipe": {"name": "Ada"}}),
    )
    .await;
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();
    let sha = publish(fixture, &ref_mod_id, bytes);
    let completed = completed_job(fixture, job["id"].as_str().unwrap(), &sha).await;
    let status = crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .unwrap();
    assert_eq!(status["refModRegistered"], true);
    end_creation_job(fixture, job["id"].as_str().unwrap()).await;
    ref_mod_id
}

async fn submit_video(fixture: &Fixture, model: &str, ref_mods: Value) -> (StatusCode, Value) {
    request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": fixture.project_id,
            "model": model,
            "mode": "reference_to_video",
            "prompt": "the subject walks through rain",
            "refModIds": ref_mods,
        }),
    )
    .await
}

/// A still-image render on MiniMax-H3-Image, with `extra` merged into the request (SW-7367). Its
/// licence is accepted on first use.
async fn submit_image(fixture: &Fixture, extra: Value) -> (StatusCode, Value) {
    binding::accept_image_license(fixture);
    let mut body = json!({
        "projectId": fixture.project_id,
        "model": "minimax_h3_image",
        "prompt": "the subject stands in rain",
        "width": 1024, "height": 768, "count": 1,
    });
    let object = body.as_object_mut().unwrap();
    object.extend(extra.as_object().unwrap().clone());
    request(fixture.app.clone(), "POST", "/api/v1/image/jobs", body).await
}

/// A render with `ref_mods` on whichever route serves `model`.
async fn submit_render(fixture: &Fixture, model: &str, ref_mods: Value) -> (StatusCode, Value) {
    if model == "minimax_h3_image" {
        submit_image(fixture, json!({"refModIds": ref_mods})).await
    } else {
        submit_video(fixture, model, ref_mods).await
    }
}

#[tokio::test]
async fn video_submission_carries_ref_mods_and_rejects_unknown_or_invalid_ones() {
    let fixture = fixture().await;
    let good = registered_ref_mod(&fixture, b"RMOD-latent").await;
    let bad = registered_ref_mod(&fixture, b"garbage").await;

    // A RefMod-only Ref2VA request is conditionable and reaches the worker typed and intact.
    let (status, job) = submit_video(
        &fixture,
        "minimax_h3_ref",
        json!([{"id": good, "strength": 0.6}]),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    // The API pins the verified artifact digest onto the selection (SW-6058): the worker reads
    // exactly that file and never the catalog.
    let good_sha = sceneworks_core::hashing::sha256_bytes(b"RMOD-latent");
    assert_eq!(
        job["payload"]["refModIds"],
        json!([{"id": good, "strength": 0.6, "artifactSha256": good_sha, "name": "Ada"}])
    );
    let stored = fixture
        .state
        .jobs_store
        .get_job(job["id"].as_str().unwrap())
        .unwrap();
    let parsed = sceneworks_core::video_request::VideoRequest::from_payload(&stored.payload);
    assert_eq!(parsed.ref_mod_ids.len(), 1);
    assert_eq!(parsed.ref_mod_ids[0].id, good);
    assert!((parsed.ref_mod_ids[0].strength - 0.6).abs() < 1e-9);

    // Strength defaults to 1.0.
    let (status, job) = submit_video(&fixture, "minimax_h3_ref", json!([{"id": good}])).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["refModIds"][0]["strength"], 1.0);

    for (model, ref_mods, needle) in [
        (
            "minimax_h3_ref",
            json!([{"id": "refmod_unknown"}]),
            "was not found",
        ),
        ("minimax_h3_ref", json!([{"id": bad}]), "failed validation"),
        (
            "minimax_h3_ref",
            json!([{"id": good, "strength": 1.5}]),
            "between 0 and 1",
        ),
        (
            "minimax_h3_ref",
            json!([{"id": good}, {"id": good}]),
            "more than once",
        ),
        // SW-6060: the base entry takes RefMods too, but never in reference_to_video — that
        // mode is the reference checkpoint's, and a request never moves between checkpoints.
        ("minimax_h3", json!([{"id": good}]), "does not serve the"),
        ("ltx_2_5", json!([{"id": good}]), "takes no RefMods"),
    ] {
        let (status, error) = submit_video(&fixture, model, ref_mods.clone()).await;
        assert!(
            status == StatusCode::BAD_REQUEST || status == StatusCode::UNPROCESSABLE_ENTITY,
            "{model} {ref_mods}: {status} {error}"
        );
        assert!(
            error.to_string().contains(needle),
            "{model} {ref_mods}: {error}"
        );
    }
}

#[tokio::test]
async fn without_a_linked_engine_ref_mod_submission_is_refused_before_execution() {
    let fixture = fixture().await;
    let ref_mod_id = registered_ref_mod(&fixture, b"RMOD-latent").await;
    *fixture.state.test_hooks.refmod_engine_override.lock() = unavailable_engine();
    let (status, error) =
        submit_video(&fixture, "minimax_h3_ref", json!([{"id": ref_mod_id}])).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
    assert_eq!(error["code"], "refmod_engine_unavailable");
    let (_, jobs) = request(fixture.app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert!(
        !jobs
            .as_array()
            .unwrap()
            .iter()
            .any(|job| job["type"] == "video_generate"),
        "nothing was queued"
    );
}

#[tokio::test]
async fn ref_mod_creation_is_refused_up_front_without_a_linked_engine() {
    let fixture = fixture().await;
    *fixture.state.test_hooks.refmod_engine_override.lock() = unavailable_engine();
    let (status, error) = create_job(
        &fixture,
        json!({"inputs": [{"kind": "asset", "assetId": "img_a"}], "recipe": {"name": "Ada"}}),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
    assert_eq!(error["code"], "refmod_engine_unavailable");
    let (_, jobs) = request(fixture.app.clone(), "GET", "/api/v1/jobs", Value::Null).await;
    assert!(!jobs.to_string().contains("ref_mod_create"));
}

#[tokio::test]
async fn the_raw_queue_route_refuses_ref_mod_create() {
    let fixture = fixture().await;
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/jobs",
        json!({
            "type": "ref_mod_create",
            "projectId": fixture.project_id,
            "requestedGpu": "auto",
            "payload": {"refModId": "refmod_existing", "inputs": [{"kind": "asset", "assetId": "img_a"}]}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error["detail"].as_str().unwrap().contains("/ref-mods/jobs"));
}

#[tokio::test]
async fn ref_mod_create_replays_refuse_payload_changes_and_an_unlinked_engine() {
    let fixture = fixture().await;
    let (_, job) = create_job(
        &fixture,
        json!({"inputs": [{"kind": "asset", "assetId": "img_a"}], "recipe": {"name": "Ada"}}),
    )
    .await;
    let job_id = job["id"].as_str().unwrap().to_owned();
    request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    for action in ["retry", "duplicate"] {
        for changes in [
            json!({"refModId": "refmod_victim"}),
            json!({"inputs": [{"kind": "asset", "assetId": "img_b"}]}),
            json!({"recipe": {"name": "Other"}}),
        ] {
            let (status, error) = request(
                fixture.app.clone(),
                "POST",
                &format!("/api/v1/jobs/{job_id}/{action}"),
                json!({"payloadChanges": changes}),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{action} {changes}: {error}"
            );
            assert!(error["detail"]
                .as_str()
                .unwrap()
                .contains("as it was queued"));
        }
    }
    *fixture.state.test_hooks.refmod_engine_override.lock() = unavailable_engine();
    for action in ["retry", "duplicate"] {
        let (status, error) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{action}"),
            json!({"payloadChanges": {}}),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{action}: {error}");
        assert_eq!(error["code"], "refmod_engine_unavailable");
    }
}

#[tokio::test]
async fn video_retry_and_duplicate_recheck_ref_mods_against_the_catalog_and_engine() {
    let fixture = fixture().await;
    let good = registered_ref_mod(&fixture, b"RMOD-latent").await;
    let (status, job) = submit_video(
        &fixture,
        "minimax_h3_ref",
        json!([{"id": good, "strength": 0.5}]),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let job_id = job["id"].as_str().unwrap().to_owned();
    request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;

    // An unknown RefMod named by a replay is refused like a fresh submission.
    for action in ["retry", "duplicate"] {
        let (status, error) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{action}"),
            json!({"payloadChanges": {"refModIds": [{"id": "refmod_anything"}]}}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{action}: {error}");
        assert!(
            error["detail"].as_str().unwrap().contains("was not found"),
            "{action}: {error}"
        );
    }
    // A RefMod deleted since the job was queued is refused on replay too.
    let (status, _) = request(
        fixture.app.clone(),
        "DELETE",
        &format!("/api/v1/ref-mods/{good}"),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({"payloadChanges": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");

    // While the engine is unlinked, a replay naming a catalogued RefMod is refused with 503.
    let other = registered_ref_mod(&fixture, b"RMOD-other").await;
    *fixture.state.test_hooks.refmod_engine_override.lock() = unavailable_engine();
    for action in ["retry", "duplicate"] {
        let (status, error) = request(
            fixture.app.clone(),
            "POST",
            &format!("/api/v1/jobs/{job_id}/{action}"),
            json!({"payloadChanges": {"refModIds": [{"id": other}]}}),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{action}: {error}");
        assert_eq!(error["code"], "refmod_engine_unavailable");
    }
}

#[tokio::test]
async fn a_delete_that_finds_no_catalog_entry_keeps_the_files() {
    let fixture = fixture().await;
    // A published directory the catalog does not know (e.g. a creation whose registration is
    // still pending): deleting the id is a 404 and the artifact stays where it was.
    let path = refmod_artifact_path(&fixture.state.settings.data_dir, "refmod_unlisted").unwrap();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"RMOD").unwrap();
    let (status, _) = request(
        fixture.app.clone(),
        "DELETE",
        "/api/v1/ref-mods/refmod_unlisted",
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(std::fs::read(&path).unwrap(), b"RMOD");
    let leftovers: Vec<_> = std::fs::read_dir(path.parent().unwrap().parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        leftovers,
        vec!["refmod_unlisted".to_owned()],
        "no tombstone left behind"
    );
}

#[tokio::test]
async fn the_startup_sweep_keeps_catalogued_and_owned_refmods() {
    let fixture = fixture().await;
    let catalogued = registered_ref_mod(&fixture, b"RMOD-latent").await;
    let (_, queued) = create_job(
        &fixture,
        json!({"inputs": [{"kind": "asset", "assetId": "img_a"}], "recipe": {"name": "Queued"}}),
    )
    .await;
    let owned = queued["payload"]["refModId"].as_str().unwrap().to_owned();
    publish(&fixture, &owned, b"RMOD-owned");
    publish(&fixture, "refmod_orphan", b"RMOD-orphan");
    // Fresh directories are protected by the production age guard, so nothing is swept yet.
    let report = crate::refmods::sweep_refmod_artifacts_once(
        &fixture.state,
        crate::refmods::REFMOD_SWEEP_MIN_AGE,
    )
    .await
    .unwrap();
    assert_eq!(
        report,
        sceneworks_core::refmod::RefModSweepReport::default()
    );
    let data_dir = fixture.state.settings.data_dir.clone();
    for id in [catalogued.as_str(), owned.as_str(), "refmod_orphan"] {
        assert!(
            refmod_artifact_path(&data_dir, id).unwrap().exists(),
            "{id}"
        );
    }
    // Once stale, only the directory no catalog entry and no live job owns is reclaimed.
    let report =
        crate::refmods::sweep_refmod_artifacts_once(&fixture.state, std::time::Duration::ZERO)
            .await
            .unwrap();
    assert_eq!(report.orphan_dirs, 1);
    assert!(refmod_artifact_path(&data_dir, &catalogued)
        .unwrap()
        .exists());
    assert!(refmod_artifact_path(&data_dir, &owned).unwrap().exists());
    assert!(!refmod_artifact_path(&data_dir, "refmod_orphan")
        .unwrap()
        .exists());
}

mod batch;
mod binding;
mod image_renders;
mod portable;
/// SW-6060: the API accepts and refuses exactly the MiniMax-H3 compositions the shared table does
/// — the table the scheduler's claim predicates, the MCP tool, the worker and the Video Studio also
/// read — at each row's frame count, with real catalog RefMods. An accepted continuation enqueues
/// as the extend job type, and an accepted request keeps the entry it was submitted against.
#[tokio::test]
async fn h3_compositions_agree_with_the_shared_table() {
    let fixture = fixture().await;
    let rm_a = registered_ref_mod(&fixture, b"RMOD-latent-a").await;
    let rm_b = registered_ref_mod(&fixture, b"RMOD-latent-b").await;
    let table: Value = serde_json::from_str(include_str!(
        "../../../../crates/sceneworks-options/tests/fixtures/h3_composition_cases.json"
    ))
    .unwrap();
    for case in table["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut body = case["payload"].as_object().unwrap().clone();
        if let Some(Value::Array(selections)) = body.get_mut("refModIds") {
            for selection in selections {
                let id = match selection["id"].as_str().unwrap() {
                    "rm_a" => rm_a.clone(),
                    "rm_b" => rm_b.clone(),
                    other => panic!("unknown fixture RefMod {other}"),
                };
                selection["id"] = json!(id);
            }
        }
        let frames = case["frames"].as_u64().unwrap();
        body.insert("projectId".into(), json!(fixture.project_id));
        body.insert("prompt".into(), json!("a lighthouse keeper hums"));
        // The shipped duration menu value whose lattice rung is this row's frame count.
        let duration = match frames {
            124 => 5.1667,
            141 => 5.875,
            158 => 6.5833,
            other => panic!("no menu duration for {other} frames"),
        };
        body.insert("duration".into(), json!(duration));
        let (status, job) = request(
            fixture.app.clone(),
            "POST",
            "/api/v1/video/jobs",
            Value::Object(body.clone()),
        )
        .await;
        if case["accept"].as_bool().unwrap() {
            assert_eq!(status, StatusCode::CREATED, "{name}: {job}");
            assert_eq!(job["payload"]["model"], body["model"], "{name}");
            let expected_type = if body["mode"] == "extend_clip" {
                "video_extend"
            } else {
                "video_generate"
            };
            assert_eq!(job["type"], expected_type, "{name}");
        } else {
            assert!(
                status == StatusCode::BAD_REQUEST || status == StatusCode::UNPROCESSABLE_ENTITY,
                "{name}: {status} {job}"
            );
        }
    }
}

/// SW-6060: more RefMods than an H3 entry declares are refused on the base entry too, and the
/// continuation guide's frame-count half is judged with the resolved duration (a guide that fits
/// a longer clip is refused for the shortest one).
#[tokio::test]
async fn h3_ref_mod_caps_and_guide_lengths_are_judged_at_the_api() {
    let fixture = fixture().await;
    let rm = registered_ref_mod(&fixture, b"RMOD-latent").await;
    let mut many = Vec::new();
    for index in 0..9 {
        many.push(json!({ "id": format!("{rm}_{index}") }));
    }
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": fixture.project_id, "model": "minimax_h3", "mode": "text_to_video",
            "prompt": "x", "refModIds": many
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error.to_string().contains("takes up to 8 RefMods"),
        "{error}"
    );
    let guide = |duration: f64| {
        json!({
            "projectId": fixture.project_id, "model": "minimax_h3", "mode": "extend_clip",
            "prompt": "x", "sourceClipAssetId": "clip_1", "duration": duration,
            "advanced": { "motionAnchorFrames": 124 }
        })
    };
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        guide(5.1667),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.to_string().contains("leaves nothing"), "{error}");
    let (status, job) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        guide(5.875),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(job["payload"]["advanced"]["motionAnchorFrames"], 124);
}

/// SW-6060 review: a MiniMax-H3 continuation is refused when the source clip's recorded size does
/// not match the render canvas's aspect ratio (the engine would cover-crop the guide and reframe
/// the shot), and admitted at the matching geometry.
#[tokio::test]
async fn h3_continuation_refuses_a_clip_whose_aspect_does_not_match_the_canvas() {
    let fixture = fixture().await;
    let project = fixture
        .state
        .project_store
        .get_project(&fixture.project_id)
        .unwrap();
    let root = std::path::PathBuf::from(&project.path);
    let rel = "assets/videos/tall.mp4";
    std::fs::create_dir_all(root.join("assets/videos")).unwrap();
    std::fs::write(root.join(rel), b"not decoded by the API").unwrap();
    fixture
        .state
        .project_store
        .persist_generated_asset(
            &fixture.project_id,
            "job",
            "set",
            &json!({
                "type": "video", "assetId": "clip_tall", "mediaPath": rel,
                "mimeType": "video/mp4", "width": 720, "height": 1280,
                "displayName": "tall.mp4", "createdAt": "2026-12-01T00:00:00Z",
                "mode": "text_to_video", "model": "minimax_h3", "adapter": "fixture",
                "prompt": "fixture"
            }),
        )
        .unwrap();
    let continuation = |width: u32, height: u32| {
        json!({
            "projectId": fixture.project_id, "model": "minimax_h3", "mode": "extend_clip",
            "prompt": "x", "sourceClipAssetId": "clip_tall", "width": width, "height": height
        })
    };
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        continuation(1344, 768),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.to_string().contains("reframe at the seam"), "{error}");
    let (status, job) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        continuation(768, 1344),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
}

// ---------------------------------------------------------------------------------------------
// SW-6059: composition — the draft resolver, artifact pins on submission and replay, curve presets
// ---------------------------------------------------------------------------------------------

/// A catalogued RefMod whose recorded latent geometry is `[t, h, w]`, with a description (the
/// prompt-hint text). Returns its id.
async fn registered_ref_mod_shaped(
    fixture: &Fixture,
    bytes: &[u8],
    [t, h, w]: [u64; 3],
    description: &str,
) -> String {
    let (_, job) = create_job(
        fixture,
        json!({"inputs": [{"kind": "asset", "assetId": "img_a"}],
               "recipe": {"name": "Shaped", "description": description}}),
    )
    .await;
    let ref_mod_id = job["payload"]["refModId"].as_str().unwrap().to_owned();
    let sha = publish(fixture, &ref_mod_id, bytes);
    let mut completed = completed_job(fixture, job["id"].as_str().unwrap(), &sha).await;
    for (key, value) in [("latentT", t), ("latentH", h), ("latentW", w)] {
        completed.result.insert(key.to_owned(), json!(value));
    }
    completed
        .result
        .insert("tokenCount".to_owned(), json!(t * (h / 2) * (w / 2)));
    crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .unwrap();
    end_creation_job(fixture, job["id"].as_str().unwrap()).await;
    ref_mod_id
}

async fn compose(fixture: &Fixture, body: Value) -> (StatusCode, Value) {
    request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/ref-mods/compose",
        body,
    )
    .await
}

/// Rename the table's `refmod_a/b/c` to catalogued ids, everywhere in a value.
fn renamed(value: &Value, ids: &std::collections::BTreeMap<String, String>) -> Value {
    match value {
        Value::String(text) => {
            Value::String(ids.get(text).cloned().unwrap_or_else(|| text.clone()))
        }
        Value::Array(items) => Value::Array(items.iter().map(|item| renamed(item, ids)).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, item)| (key.clone(), renamed(item, ids)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// The shared parity table through the API's draft resolver: every block list, token total and
/// typed refusal matches the hand-derived table, with geometry read from the catalog.
#[tokio::test]
async fn compose_resolves_the_shared_parity_table_from_the_catalog() {
    let fixture = fixture().await;
    let table: Value = serde_json::from_str(include_str!(
        "../../../../crates/sceneworks-options/tests/fixtures/ref_mod_composition_cases.json"
    ))
    .unwrap();
    let mut ids = std::collections::BTreeMap::new();
    for (name, shape) in table["geometries"].as_object().unwrap() {
        let axis = |i: usize| shape[i].as_u64().unwrap();
        let id = registered_ref_mod_shaped(
            &fixture,
            format!("RMOD-{name}").as_bytes(),
            [axis(0), axis(1), axis(2)],
            "",
        )
        .await;
        ids.insert(name.clone(), id);
    }
    for case in table["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let expect = &case["expect"];
        let mut body = json!({ "refModIds": renamed(&case["refModIds"], &ids) });
        if let Some(composition) = case.get("refModComposition") {
            body["refModComposition"] = composition.clone();
        }
        let (status, preview) = compose(&fixture, body).await;
        if expect["ok"] != json!(true) {
            assert_eq!(status, StatusCode::BAD_REQUEST, "{name}: {preview}");
            if expect["shapeOk"] == json!(true) {
                let wanted = expect["error"].as_str().unwrap();
                assert!(preview.to_string().contains(wanted), "{name}: {preview}");
            }
            continue;
        }
        assert_eq!(status, StatusCode::OK, "{name}: {preview}");
        let blocks: Vec<Value> = preview["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|block| json!([block["entry"], block["copy"]]))
            .collect();
        let wanted: Vec<Value> = expect["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|block| json!([block[0], block[1]]))
            .collect();
        assert_eq!(blocks, wanted, "{name}");
        for (block, want) in preview["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .zip(expect["blocks"].as_array().unwrap())
        {
            let got = block["strength"].as_f64().unwrap();
            assert!(
                (got - want[2].as_f64().unwrap()).abs() < 1e-6,
                "{name}: {block}"
            );
        }
        assert_eq!(preview["refModTokens"], expect["refModTokens"], "{name}");
        assert_eq!(preview["activeEntries"], expect["activeEntries"], "{name}");
        assert_eq!(preview["scrambled"], expect["scrambled"], "{name}");
        if let Some(effective) = expect.get("effectiveComposition") {
            assert_eq!(&preview["composition"], effective, "{name}");
        }
        if let Some(ends) = expect.get("stepCurveEnds") {
            let points = preview["stepCurve"].as_array().unwrap();
            assert_eq!(points[0]["y"].as_f64(), ends[0].as_f64(), "{name}");
            assert_eq!(
                points.last().unwrap()["y"].as_f64(),
                ends[1].as_f64(),
                "{name}"
            );
        }
    }
    // An unknown id is refused by name.
    let (status, error) = compose(&fixture, json!({"refModIds": [{"id": "refmod_nope"}]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(error.to_string().contains("was not found"), "{error}");
}

/// The draft resolver's totals include copies and the native references the engine's layout
/// prices; the prompt hint is upstream's over the active rows and is only reported (never applied).
#[tokio::test]
async fn compose_reports_totals_curves_and_the_prompt_hint() {
    let fixture = fixture().await;
    let ada =
        registered_ref_mod_shaped(&fixture, b"RMOD-ada", [1, 4, 4], "a red-haired cellist").await;
    let rain = registered_ref_mod_shaped(&fixture, b"RMOD-rain", [3, 4, 6], "").await;
    // A 1024x1024 still with recorded dimensions: on a 768x1344 canvas the engine's `match` resize
    // keeps 1024² on its 32-pixel lattice → 32 x 32 = 1024 tokens.
    let project = fixture
        .state
        .project_store
        .get_project(&fixture.project_id)
        .unwrap();
    let root = std::path::PathBuf::from(&project.path);
    std::fs::write(root.join("assets/images/still.png"), png(1024, 1024)).unwrap();
    fixture
        .state
        .project_store
        .persist_generated_asset(
            &fixture.project_id,
            "job",
            "set",
            &json!({
                "assetId": "img_still", "mediaPath": "assets/images/still.png",
                "mimeType": "image/png", "displayName": "still.png", "width": 1024, "height": 1024,
                "createdAt": "2026-11-30T00:00:00Z", "mode": "text_to_image", "model": "fixture",
                "adapter": "fixture", "prompt": "fixture"
            }),
        )
        .unwrap();
    let (status, preview) = compose(
        &fixture,
        json!({
            "projectId": fixture.project_id, "model": "minimax_h3_ref",
            "mode": "reference_to_video", "width": 768, "height": 1344, "duration": 5, "fps": 24,
            "referenceAssetIds": ["img_still"],
            "refModIds": [
                {"id": ada, "options": {"copies": 2}},
                {"id": rain, "options": {"frameCurve": {"type": "envelope", "direction": "concept_at_middle", "shape": "linear", "value": 1}}}
            ],
            "refModComposition": {"stepCurve": {"direction": "concept_at_end", "shape": "linear", "value": 1}}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    // 2 x 4 (copies of Ada) + 18 (Rain).
    assert_eq!(preview["refModTokens"], 26);
    assert_eq!(preview["nativeConditionTokens"], 1024);
    assert_eq!(preview["totalTokens"], 1050);
    let hint = preview["promptHint"].as_str().unwrap();
    assert!(hint.ends_with(": a red-haired cellist"), "{hint}");
    assert_eq!(preview["promptHintRows"].as_array().unwrap().len(), 1);
    assert_eq!(preview["promptHintRows"][0]["refModId"], json!(ada));
    assert_eq!(preview["frameCurves"][0]["applies"], true);
    assert_eq!(
        preview["frameCurves"][0]["points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["y"].as_f64().unwrap())
            .collect::<Vec<_>>(),
        vec![0.0, 1.0, 0.0]
    );
    assert_eq!(preview["stepCurve"].as_array().unwrap().len(), 33);
    // Without a project the native part is unknown, never guessed.
    let (status, preview) = compose(
        &fixture,
        json!({"referenceAssetIds": ["img_still"], "refModIds": [{"id": ada}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    assert_eq!(preview["nativeConditionTokens"], Value::Null);
    assert_eq!(preview["totalTokens"], 4);
}

/// Submission pins every selection to the file it resolved to and resolves the composition with
/// the engine; a replay renders that file or is refused, and a composition on a model without
/// RefMods is refused.
#[tokio::test]
async fn video_submission_pins_artifacts_and_resolves_the_composition() {
    let fixture = fixture().await;
    let good = registered_ref_mod(&fixture, b"RMOD-latent").await;
    let sha = sceneworks_core::hashing::sha256_bytes(b"RMOD-latent");
    let composition = json!({"retention": 0.7, "axes": [{"id": "mood", "value": -0.5}], "scrambleSeed": 9,
                             "stepCurve": {"direction": "constant", "shape": "ease", "value": 0.8}});
    let ref_mods = json!([{"id": good, "strength": 0.6,
                           "options": {"copies": 2, "axis": {"axis": "mood", "side": "a"}}}]);
    let (status, job) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": fixture.project_id, "model": "minimax_h3_ref", "mode": "reference_to_video",
            "prompt": "rain", "refModIds": ref_mods, "refModComposition": composition,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    assert_eq!(
        job["payload"]["refModIds"],
        json!([{"id": good, "strength": 0.6, "artifactSha256": sha, "name": "Ada",
                "options": {"copies": 2, "axis": {"axis": "mood", "side": "a"}}}])
    );
    assert_eq!(job["payload"]["refModComposition"], composition);
    let job_id = job["id"].as_str().unwrap().to_owned();

    for (ref_mods, composition, needle) in [
        (
            json!([{"id": good, "options": {"axis": {"axis": "style", "side": "b"}}}]),
            json!({}),
            "does not define",
        ),
        (
            json!([{"id": good, "options": {"copies": 11}}]),
            Value::Null,
            "copies is 1..=10",
        ),
        (
            json!([{"id": good, "artifactSha256": "0".repeat(64)}]),
            Value::Null,
            "changed since",
        ),
        (json!([{"id": good}]), json!({"retention": 2}), "retention"),
    ] {
        let (status, error) = request(
            fixture.app.clone(),
            "POST",
            "/api/v1/video/jobs",
            json!({
                "projectId": fixture.project_id, "model": "minimax_h3_ref",
                "mode": "reference_to_video", "prompt": "rain", "refModIds": ref_mods,
                "refModComposition": composition,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{needle}: {error}");
        assert!(error.to_string().contains(needle), "{needle}: {error}");
    }
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/jobs",
        json!({
            "projectId": fixture.project_id, "model": "ltx_2_5", "mode": "text_to_video",
            "prompt": "rain", "refModComposition": {"retention": 0.5},
        }),
    )
    .await;
    assert!(
        status == StatusCode::BAD_REQUEST || status == StatusCode::UNPROCESSABLE_ENTITY,
        "{status} {error}"
    );
    assert!(
        error.to_string().contains("no RefMod composition"),
        "{error}"
    );

    // A replay keeps the pin: while the file is unchanged it is accepted; once the RefMod's file
    // is replaced under the same id, the replay is refused rather than rendering other latents.
    request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    let (status, replay) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({"payloadChanges": {}}),
    )
    .await;
    assert!(status.is_success(), "{replay}");
    assert_eq!(
        replay["payload"]["refModIds"][0]["artifactSha256"],
        json!(sha)
    );
    assert_eq!(replay["payload"]["refModComposition"], composition);
    // The file replaced under the same id: the catalog gate refuses it as changed (SW-6058), so
    // the replay never renders other latents.
    publish(&fixture, &good, b"RMOD-recreated");
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/duplicate"),
        json!({"payloadChanges": {}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "refmod_stale", "{error}");
}

/// Curve presets: current PNG graphs and JSON files and the legacy single-name curves import to
/// the same effective curve the export writes.
#[tokio::test]
async fn curve_presets_import_and_export_current_and_legacy_forms() {
    use base64::Engine as _;
    let fixture = fixture().await;
    let curve = json!({"direction": "concept_at_end", "shape": "ease", "value": 0.75});
    for format in ["json", "png"] {
        let (status, exported) = request(
            fixture.app.clone(),
            "POST",
            "/api/v1/video/ref-mods/curves/export",
            json!({"curve": curve, "format": format, "name": "Rain fade"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{format}: {exported}");
        assert_eq!(exported["fileName"], format!("Rain-fade.{format}"));
        let (status, imported) = request(
            fixture.app.clone(),
            "POST",
            "/api/v1/video/ref-mods/curves/import",
            json!({"data": exported["data"]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{format}: {imported}");
        assert_eq!(imported["curve"], curve, "{format}");
        assert_eq!(imported["source"], format, "{format}");
        assert_eq!(
            imported["presetJson"],
            r#"{"direction": "concept_at_end", "shape": "ease", "value": 0.75}"#
        );
    }
    let (status, legacy) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/ref-mods/curves/import",
        json!({"legacyName": "fade_out"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{legacy}");
    assert_eq!(
        legacy["curve"],
        json!({"direction": "concept_at_end", "shape": "linear", "value": 1.0})
    );
    assert_eq!(legacy["source"], "legacyName");
    let upstream = base64::engine::general_purpose::STANDARD
        .encode(br#"{"direction": "concept_at_start", "shape": "bump"}"#);
    let (status, imported) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/ref-mods/curves/import",
        json!({"data": upstream}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{imported}");
    assert_eq!(imported["curve"]["value"], 1.0);
    for body in [
        json!({"legacyName": "wobble"}),
        json!({"data": "not base64!"}),
        json!({}),
        json!({"data": upstream, "legacyName": "flat"}),
        json!({"data": base64::engine::general_purpose::STANDARD.encode(png(4, 4))}),
    ] {
        let (status, error) = request(
            fixture.app.clone(),
            "POST",
            "/api/v1/video/ref-mods/curves/import",
            body.clone(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {error}");
    }
    let (status, _) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/video/ref-mods/curves/export",
        json!({"curve": {"direction": "constant", "shape": "ease", "value": 2}, "format": "json"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// The draft total includes MiniMax-H3 keyframes and a continuation's guide clip, priced by the
/// engine layout: on a 768x1344 canvas a keyframe packs 1 x 42 x 24 = 1008 tokens and a 22-frame
/// guide 7 x 42 x 24 = 7056 (hand-derived from the H3 lattice).
#[tokio::test]
async fn compose_prices_keyframes_and_the_continuation_guide() {
    let fixture = fixture().await;
    let ada = registered_ref_mod_shaped(&fixture, b"RMOD-ada", [1, 4, 4], "").await;
    let base = json!({
        "projectId": fixture.project_id, "width": 768, "height": 1344, "duration": 5, "fps": 24,
        "refModIds": [{"id": ada}],
    });
    let with = |extra: Value| {
        let mut body = base.clone();
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    };
    let (status, preview) = compose(
        &fixture,
        with(json!({"model": "minimax_h3", "mode": "first_last_frame",
                    "sourceAssetId": "img_a", "lastFrameAssetId": "img_b"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    assert_eq!(preview["nativeConditionTokens"], 2016);
    assert_eq!(preview["totalTokens"], 2020);
    let (status, preview) = compose(
        &fixture,
        with(
            json!({"model": "minimax_h3", "mode": "extend_clip", "sourceClipAssetId": "clip_walk",
                    "advanced": {"motionAnchorFrames": 22}}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    assert_eq!(preview["nativeConditionTokens"], 7056);
}

/// Pins are stamped by id, and a payload entry that is not one of the checked selections is
/// refused rather than left unpinned.
#[test]
fn artifact_pins_are_stamped_by_id() {
    let selections: Vec<sceneworks_core::refmod::RefModSelection> =
        serde_json::from_value(json!([{"id": "refmod_b"}, {"id": "refmod_a"}])).unwrap();
    let pin = |digit: &str, name: Option<&str>| crate::refmods::RefModPin {
        artifact_sha256: digit.repeat(64),
        name: name.map(str::to_owned),
        latent_sha256: name.map(|_| "c".repeat(64)),
    };
    let pins = vec![pin("b", None), pin("a", Some("Ada"))];
    let mut payload =
        json!({"refModIds": [{"id": "refmod_a", "latentSha256": "d".repeat(64)},
                              {"id": "refmod_b", "strength": 0.5, "name": "stale label", "latentSha256": "d".repeat(64)}]})
            .as_object()
            .cloned()
            .unwrap();
    crate::refmods::stamp_ref_mod_pins(&mut payload, &selections, &pins).unwrap();
    assert_eq!(
        payload["refModIds"][0]["artifactSha256"],
        json!("a".repeat(64))
    );
    assert_eq!(
        payload["refModIds"][1]["artifactSha256"],
        json!("b".repeat(64))
    );
    // The recorded name and latent digest are the catalog's, never the caller's.
    assert_eq!(payload["refModIds"][0]["name"], "Ada");
    assert_eq!(payload["refModIds"][1].get("name"), None);
    assert_eq!(
        payload["refModIds"][0]["latentSha256"],
        json!("c".repeat(64))
    );
    assert_eq!(payload["refModIds"][1].get("latentSha256"), None);
    let mut extra = json!({"refModIds": [{"id": "refmod_a"}, {"id": "refmod_b"}, "junk"]})
        .as_object()
        .cloned()
        .unwrap();
    assert!(
        crate::refmods::stamp_ref_mod_pins(&mut extra, &selections, &pins)
            .unwrap_err()
            .detail
            .contains("well-formed")
    );
    let mut unknown = json!({"refModIds": [{"id": "refmod_a"}, {"id": "refmod_c"}]})
        .as_object()
        .cloned()
        .unwrap();
    assert!(crate::refmods::stamp_ref_mod_pins(&mut unknown, &selections, &pins).is_err());
}

/// SW-6059 E4: a Reference -> Video composition preset saves on the reference entry, keeps the
/// RefMods by id (what an accepted request records about them stripped), the composition and the H3 reference sizing, and refuses bad
/// sizing.
#[tokio::test]
async fn reference_to_video_composition_presets_save_on_the_reference_entry() {
    let fixture = fixture().await;
    let (status, created) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/recipe-presets",
        json!({
            "name": "Cellist mix", "model": "minimax_h3_ref", "workflow": "reference_to_video",
            "defaults": {
                "mode": "reference_to_video",
                "refModIds": [{"id": "refmod_a", "strength": 0.5, "artifactSha256": "ab".repeat(32),
                               "name": "Ada", "latentSha256": "cd".repeat(32),
                               "options": {"copies": 2}}],
                "refModComposition": {"retention": 0.7},
                "referenceImageShortEdge": 1536, "referenceImageResizeMode": "max"
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{created}");
    assert_eq!(created["workflow"], "reference_to_video");
    assert_eq!(created["modes"], json!(["reference_to_video"]));
    assert_eq!(
        created["defaults"]["refModIds"],
        json!([{"id": "refmod_a", "strength": 0.5, "options": {"copies": 2}}])
    );
    assert_eq!(
        created["defaults"]["refModComposition"],
        json!({"retention": 0.7})
    );
    assert_eq!(created["defaults"]["referenceImageShortEdge"], 1536);
    assert_eq!(created["defaults"]["referenceImageResizeMode"], "max");
    for (defaults, needle) in [
        (
            json!({"referenceImageShortEdge": 9000}),
            "referenceImageShortEdge",
        ),
        (
            json!({"referenceImageResizeMode": "stretch"}),
            "referenceImageResizeMode",
        ),
    ] {
        let (status, error) = request(
            fixture.app.clone(),
            "POST",
            "/api/v1/recipe-presets",
            json!({"name": "Bad sizing", "model": "minimax_h3_ref", "workflow": "reference_to_video",
                   "defaults": defaults}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
        assert!(error.to_string().contains(needle), "{error}");
    }
}

/// The studio previews with the exact request a submit would send (minus the prompt): a full
/// Video Studio payload resolves, and its replayed `advanced` reference sizing prices the
/// references (a 1024² still under `max` at short edge 1536 keeps 1024² → 1024 tokens; under the
/// `match` default on a 576x320 canvas it shrinks to 416² → 13 x 13 = 169).
#[tokio::test]
async fn compose_accepts_the_studio_request_and_prices_its_reference_sizing() {
    let fixture = fixture().await;
    let ada = registered_ref_mod_shaped(&fixture, b"RMOD-ada", [1, 4, 4], "").await;
    let project = fixture
        .state
        .project_store
        .get_project(&fixture.project_id)
        .unwrap();
    std::fs::write(
        std::path::PathBuf::from(&project.path).join("assets/images/still.png"),
        png(1024, 1024),
    )
    .unwrap();
    fixture
        .state
        .project_store
        .persist_generated_asset(
            &fixture.project_id,
            "job",
            "set",
            &json!({
                "assetId": "img_still", "mediaPath": "assets/images/still.png",
                "mimeType": "image/png", "displayName": "still.png", "width": 1024, "height": 1024,
                "createdAt": "2026-11-30T00:00:00Z", "mode": "text_to_image", "model": "fixture",
                "adapter": "fixture", "prompt": "fixture"
            }),
        )
        .unwrap();
    let request = |advanced: Value| {
        json!({
            "projectId": fixture.project_id, "mode": "reference_to_video", "model": "minimax_h3_ref",
            "negativePrompt": "", "duration": 5.17, "fps": 24, "width": 576, "height": 320,
            "quality": "balanced", "seed": null, "recipePresetId": null, "loras": [],
            "sourceAssetId": null, "lastFrameAssetId": null, "sourceClipAssetId": null,
            "sourceClipAssetIds": [], "referenceAssetIds": ["img_still"],
            "referenceAudioAssetIds": [], "refModIds": [{"id": ada}],
            "advanced": advanced,
        })
    };
    let (status, preview) = compose(
        &fixture,
        request(
            json!({"motion": "static", "referenceImageResizeMode": "max",
                       "referenceImageShortEdge": 1536}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    assert_eq!(preview["nativeConditionTokens"], 1024);
    let (status, preview) = compose(&fixture, request(json!({"motion": "static"}))).await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    assert_eq!(preview["nativeConditionTokens"], 169);
}

// ---- SW-6062: feature-end review fixes --------------------------------------------------------

/// Validates `RMOD…` bytes as a 16-frame 128x128 latent (65 536 tokens a copy), so the expanded
/// token ceiling can be crossed at submission.
struct LargeValidator;

impl RefModEngine for LargeValidator {
    fn ensure_available(&self) -> Result<(), RefModEngineError> {
        Ok(())
    }

    fn validate_artifact(&self, bytes: &[u8]) -> Result<RefModArtifactFacts, RefModEngineError> {
        let mut facts = FakeValidator.validate_artifact(bytes)?;
        facts.kind = RefModKind::Video;
        (facts.latent_t, facts.latent_h, facts.latent_w) = (16, 128, 128);
        facts.token_count = 16 * 64 * 64;
        Ok(facts)
    }

    fn extract(
        &self,
        _request: &RefModExtractRequest,
        _media: RefModDecodedMedia,
        _hooks: &RefModExtractHooks<'_>,
    ) -> Result<RefModExtraction, RefModEngineError> {
        unreachable!("the API never extracts")
    }
}

/// The compose preview judges a draft as submission does: the named model's `limits.maxRefMods`
/// and composition admission, every RefMod's artifact state, and the expanded token ceiling — and
/// submission enforces the same ceiling (E7).
#[tokio::test]
async fn compose_and_submission_apply_the_submit_checks_and_the_token_ceiling() {
    let fixture = fixture().await;
    let ada = registered_ref_mod_shaped(&fixture, b"RMOD-ada", [16, 128, 128], "").await;
    let one = json!([{"id": ada}]);
    // A model that takes no RefMods (and no composition) is refused by name.
    let (status, error) = compose(
        &fixture,
        json!({"model": "ltx_2_5", "refModIds": one, "refModComposition": {"retention": 0.5}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.to_string().contains("takes no RefMods"), "{error}");
    let (status, error) = compose(
        &fixture,
        json!({"model": "ltx_2_5", "refModIds": [], "refModComposition": {"retention": 0.5}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error.to_string().contains("no RefMod composition"),
        "{error}"
    );
    // The reference entry admits it.
    let (status, preview) = compose(
        &fixture,
        json!({"model": "minimax_h3_ref", "refModIds": one}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    assert_eq!(preview["refModTokens"], 65_536);
    // Seven copies expand past the ceiling: refused with the total and the limit.
    let three = json!([{"id": ada, "options": {"copies": 7}}]);
    let (status, error) = compose(&fixture, json!({"refModIds": three})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    let detail = error["detail"].as_str().unwrap();
    assert!(
        detail.contains("458752 tokens") && detail.contains("the limit is 429408 tokens"),
        "{detail}"
    );
    // Submission refuses the same request.
    *fixture.state.test_hooks.refmod_engine_override.lock() = Some(Arc::new(LargeValidator));
    let (status, error) = submit_video(&fixture, "minimax_h3_ref", three).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["detail"]
            .as_str()
            .unwrap()
            .contains("the limit is 429408 tokens"),
        "{error}"
    );
    let (status, job) = submit_video(&fixture, "minimax_h3_ref", one.clone()).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    *fixture.state.test_hooks.refmod_engine_override.lock() = Some(Arc::new(FakeValidator));
    // A missing artifact is refused by the preview with the catalog's code.
    let path = refmod_artifact_path(&fixture.state.settings.data_dir, &ada).unwrap();
    std::fs::rename(&path, path.with_extension("moved")).unwrap();
    let (status, error) = compose(&fixture, json!({"refModIds": one})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "refmod_missing", "{error}");
    // A stale one too.
    std::fs::write(&path, b"RMOD-changed").unwrap();
    let (status, error) = compose(&fixture, json!({"refModIds": one})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["code"], "refmod_stale", "{error}");
}

/// SW-6062: the compose preview also runs the shared H3 composition rule and the selection pin
/// check, refusing what submission refuses.
#[tokio::test]
async fn compose_refuses_what_submission_refuses_for_composition_and_pins() {
    let fixture = fixture().await;
    let ada = registered_ref_mod_shaped(&fixture, b"RMOD-ada", [1, 20, 20], "").await;
    // The base entry takes no native references beside its RefMods.
    let (status, error) = compose(
        &fixture,
        json!({"model": "minimax_h3", "mode": "text_to_video",
               "referenceAssetIds": ["img_a"], "refModIds": [{"id": ada}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.to_string().contains("base checkpoint"), "{error}");
    // Audio beside only a zero-strength RefMod has no visual partner.
    let (status, error) = compose(
        &fixture,
        json!({"model": "minimax_h3_ref", "mode": "reference_to_video",
               "referenceAudioAssetIds": ["voice"], "refModIds": [{"id": ada, "strength": 0}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error.to_string().contains("audio reference must be paired"),
        "{error}"
    );
    // A contributing RefMod partners the audio reference.
    let (status, preview) = compose(
        &fixture,
        json!({"model": "minimax_h3_ref", "mode": "reference_to_video",
               "referenceAudioAssetIds": ["voice"], "refModIds": [{"id": ada}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    // A pin that no longer matches the file is refused, as at submission.
    let (status, error) = compose(
        &fixture,
        json!({"refModIds": [{"id": ada, "artifactSha256": "0".repeat(64)}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error
            .to_string()
            .contains("changed since this request was saved"),
        "{error}"
    );
    let actual = sceneworks_core::hashing::sha256_bytes(b"RMOD-ada");
    let (status, preview) = compose(
        &fixture,
        json!({"refModIds": [{"id": ada, "artifactSha256": actual}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
}

/// A `refModIds` entry the typed parse cannot read is refused by index at the shared submission
/// and replay check, never dropped.
#[tokio::test]
async fn an_unreadable_ref_mod_entry_is_refused_by_the_submission_check() {
    let fixture = fixture().await;
    let ada = registered_ref_mod(&fixture, b"RMOD-latent").await;
    let mut payload = json!({
        "projectId": fixture.project_id,
        "refModIds": [{"id": ada}, {"id": "refmod_b", "strength": "full"}],
    })
    .as_object()
    .unwrap()
    .clone();
    let error = crate::refmods::validate_video_ref_mods(&fixture.state, &mut payload)
        .await
        .unwrap_err();
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    assert!(error.detail.starts_with("refModIds[1]"), "{}", error.detail);
}

/// RefMod names are unique in a library: a creation whose name is taken registers as "name (2)",
/// and a re-registration keeps the entry's current name.
#[tokio::test]
async fn created_ref_mods_get_unique_names_at_registration() {
    let fixture = fixture().await;
    let first = registered_ref_mod(&fixture, b"RMOD-one").await;
    let second = registered_ref_mod(&fixture, b"RMOD-two").await;
    let name = |id: String| {
        let app = fixture.app.clone();
        async move {
            request(app, "GET", &format!("/api/v1/ref-mods/{id}"), Value::Null)
                .await
                .1["name"]
                .clone()
        }
    };
    assert_eq!(name(first.clone()).await, "Ada");
    assert_eq!(name(second.clone()).await, "Ada (2)");
    // Re-registering the first (a replayed completion) keeps its name.
    let (status, renamed) = request(
        fixture.app.clone(),
        "PATCH",
        &format!("/api/v1/ref-mods/{first}"),
        json!({"name": "Ada Prime"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{renamed}");
    let job = fixture
        .state
        .jobs_store
        .list_jobs(None, None, 100)
        .unwrap()
        .into_iter()
        .find(|job| job.payload.get("refModId").and_then(Value::as_str) == Some(first.as_str()))
        .unwrap();
    let sha = sceneworks_core::hashing::sha256_bytes(b"RMOD-one");
    let completed = completed_job(&fixture, &job.id, &sha).await;
    crate::refmods::register_completed_ref_mod(&fixture.state, &completed)
        .await
        .unwrap();
    assert_eq!(name(first).await, "Ada Prime");
}

/// A RefMod a queued video job renders cannot be deleted (409 naming the job) until that job is
/// over.
#[tokio::test]
async fn a_ref_mod_an_active_job_uses_cannot_be_deleted() {
    let fixture = fixture().await;
    let ada = registered_ref_mod(&fixture, b"RMOD-latent").await;
    let (status, job) = submit_video(&fixture, "minimax_h3_ref", json!([{"id": ada}])).await;
    assert_eq!(status, StatusCode::CREATED, "{job}");
    let job_id = job["id"].as_str().unwrap().to_owned();
    let route = format!("/api/v1/ref-mods/{ada}");
    let (status, error) = request(fixture.app.clone(), "DELETE", &route, Value::Null).await;
    assert_eq!(status, StatusCode::CONFLICT, "{error}");
    assert!(
        error["detail"].as_str().unwrap().contains(&job_id),
        "{error}"
    );
    assert!(refmod_artifact_path(&fixture.state.settings.data_dir, &ada)
        .unwrap()
        .is_file());
    let (status, _) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert!(status.is_success());
    let (status, _) = request(fixture.app.clone(), "DELETE", &route, Value::Null).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
}

/// The library is checked before any source is resolved: a bad scope is refused as a bad scope,
/// not as whatever its datasets would have failed with.
#[tokio::test]
async fn the_library_scope_is_checked_before_any_source_is_probed() {
    let fixture = fixture().await;
    let (status, error) = create_job(
        &fixture,
        json!({"inputs": [{"kind": "dataset", "datasetId": "dataset_missing"}],
               "recipe": {"name": "Ada"}, "scope": "team"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["detail"]
            .as_str()
            .unwrap()
            .contains("scope must be global or project"),
        "{error}"
    );
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        &format!(
            "/api/v1/projects/{}/ref-mods/batch/jobs",
            fixture.project_id
        ),
        json!({"items": [{"datasetId": "dataset_missing"}], "scope": "team"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error["detail"]
            .as_str()
            .unwrap()
            .contains("scope must be global or project"),
        "{error}"
    );
}

/// The startup sweep keeps a download import's work directory only while the import can still
/// run: an interrupted import is treated like a failed or canceled one.
#[tokio::test]
async fn the_sweep_treats_an_interrupted_import_like_any_finished_one() {
    let fixture = fixture().await;
    let (status, body) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/ref-mods/import",
        json!({"sources": [{"repo": "someone/h3-refmods", "files": ["a.safetensors"]}]}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let queued = fixture
        .state
        .jobs_store
        .get_job(body["job"]["id"].as_str().unwrap())
        .unwrap();
    let with_status = |status: JobStatus| {
        let mut job = queued.clone();
        job.status = status;
        job
    };
    assert!(
        crate::refmods::live_import_job_ids(std::slice::from_ref(&queued)).contains(&queued.id),
        "a queued import keeps its directory"
    );
    for over in [
        JobStatus::Completed,
        JobStatus::Failed,
        JobStatus::Canceled,
        JobStatus::Interrupted,
    ] {
        assert!(
            crate::refmods::live_import_job_ids(&[with_status(over.clone())]).is_empty(),
            "{over:?}"
        );
    }
}

/// A retried download import replays the same RefMod ids, so it waits for any active owner
/// (the retry lock and the owner check cover imports too).
#[tokio::test]
async fn an_import_retry_is_refused_while_another_job_owns_its_ref_mods() {
    let fixture = fixture().await;
    let (status, body) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/ref-mods/import",
        json!({"sources": [{"repo": "someone/h3-refmods", "files": ["a.safetensors"]}]}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let job_id = body["job"]["id"].as_str().unwrap().to_owned();
    let retry_route = format!("/api/v1/jobs/{job_id}/retry");
    let retry = || request(fixture.app.clone(), "POST", &retry_route, json!({}));
    let (status, refused) = retry().await;
    assert_eq!(status, StatusCode::CONFLICT, "{refused}");
    assert!(
        refused["detail"].as_str().unwrap().contains(&job_id),
        "{refused}"
    );
    let (status, _) = request(
        fixture.app.clone(),
        "POST",
        &format!("/api/v1/jobs/{job_id}/cancel"),
        Value::Null,
    )
    .await;
    assert!(status.is_success());
    let ((first, a), (second, b)) = tokio::join!(retry(), retry());
    let statuses = [first, second];
    assert!(
        statuses.contains(&StatusCode::CREATED) && statuses.contains(&StatusCode::CONFLICT),
        "{first} {a} / {second} {b}"
    );
}

/// An inline sidecar larger than the sidecar bound is refused before anything is decoded.
#[tokio::test]
async fn an_oversized_inline_sidecar_is_refused_before_it_is_decoded() {
    use base64::Engine as _;
    let fixture = fixture().await;
    let sidecar = "A".repeat(
        usize::try_from(sceneworks_core::refmod::REFMOD_MAX_SIDECAR_BYTES).unwrap() / 3 * 4 + 64,
    );
    let (status, error) = request(
        fixture.app.clone(),
        "POST",
        "/api/v1/ref-mods/import",
        json!({"sources": [{
            "fileName": "a.safetensors",
            "contentBase64": base64::engine::general_purpose::STANDARD.encode(b"RMOD"),
            "sidecarBase64": sidecar,
        }]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.to_string().contains("sidecar"), "{error}");
    assert!(error.to_string().contains("oversized"), "{error}");
}
