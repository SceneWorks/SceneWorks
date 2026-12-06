//! SCRFD 5-point face-landmark extraction on the Rust worker (epic 4422, sc-4433).
//!
//! The reusable "extract kps from this image" capability behind the Key Point Library:
//! given one photo, detect the largest face and return its 5 landmarks
//! (`[left_eye, right_eye, nose, mouth_left, mouth_right]`) normalized to a square
//! `[0,1]` canvas — directly consumable as an InstantID angle/framing preset by the
//! engine pass-in path (`generate_with_kps`, sc-4425). The reference supplies *identity*;
//! these kps supply the *pose/framing*, so a user can capture the framing of any photo and
//! reuse it on any character.
//!
//! Native-MLX SCRFD in-process (the same `scrfd_10g` detector the InstantID face stack
//! already runs) on Mac (epic 3482), with the candle SCRFD/ArcFace stack off-Mac.
//!
//! Normalization mirrors the engine's centered square letterbox (`kps::letterbox`): a
//! detected pixel `(px, py)` in a `w×h` image maps to the square-normalized point
//! `((1 − w/M)/2 + px/M, (1 − h/M)/2 + py/M)` with `M = max(w, h)` — the side cancels, so
//! the result is scale-free and round-trips through `generate_with_kps` (which draws
//! `kps_norm · side` on a square canvas after letterboxing the reference the same way).

#[cfg(native_lane)]
use std::cell::RefCell;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::sync::{Mutex, OnceLock};

// The neutral image type both backends operate on (`mlx_gen` and `candle_gen` both re-export
// `gen_core::Image`; the single-rev skew gate keeps them the same type).
use gen_core::Image;
// Native-MLX SCRFD detector (Mac, sc-4433): the same `scrfd_10g` detector the InstantID face stack runs.
#[cfg(target_os = "macos")]
use crate::inference_runtime::mlx::media::weights::Weights;
#[cfg(target_os = "macos")]
use crate::inference_runtime::mlx::utilities::face::{detector_blob, Scrfd};
// Candle SCRFD/ArcFace face stack (off-Mac, sc-5497): `FaceEmbedder` brings the `detect` trait method
// into scope; `runtime_cuda::providers::face::load` builds it from the staged `face_dir`.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use gen_core::FaceEmbedder;
use serde_json::{json, Value};

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use crate::image_jobs::ensure_face_stack_dir;
#[cfg(target_os = "macos")]
use crate::image_jobs::ensure_scrfd_weights;
use crate::image_jobs::load_reference_image;
use crate::{
    heartbeat, normalize_app_managed_cache_path, progress_payload, run_blocking_with_heartbeat,
    update_job, ApiClient, Settings, WorkerError, WorkerResult,
};
use sceneworks_core::contracts::{JobSnapshot, JobStatus, JsonObject, ProgressStage, WorkerStatus};
use sceneworks_core::project_store::{ProjectStore, KEYPOINT_UPLOADS_CACHE_DIR};

/// SCRFD detection confidence floor (InsightFace / `FaceAnalysis` default). Mac only — the candle
/// `FaceAnalysis::detect` applies the same InsightFace defaults internally, so the off-Mac path never
/// passes them explicitly.
#[cfg(target_os = "macos")]
const DET_THRESH: f32 = 0.5;
/// Non-max-suppression IoU threshold (InsightFace / `FaceAnalysis` default). Mac only (see above).
#[cfg(target_os = "macos")]
const NMS_THRESH: f32 = 0.4;
/// Below this detection score the landmarks are returned but flagged `lowConfidence`, so the
/// caller can warn that the captured angle may be unreliable (extreme profile / poor framing).
const LOW_CONF_THRESH: f32 = 0.65;
/// The landmark order, surfaced on the result so a consumer never has to assume it.
const KPS_ORDER: [&str; 5] = ["left_eye", "right_eye", "nose", "mouth_left", "mouth_right"];
const DETECTOR_ID: &str = "scrfd_10g";
/// The detector backend surfaced on the result: native MLX on Mac (sc-4433), candle SCRFD/ArcFace
/// off-Mac (sc-5497).
#[cfg(target_os = "macos")]
const DETECTOR_BACKEND: &str = "mlx";
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
const DETECTOR_BACKEND: &str = "candle";

struct KpsDetection {
    bbox: [f32; 4],
    kps: [[f32; 2]; 5],
    score: f32,
}

fn extraction_from_detections(
    detections: impl IntoIterator<Item = KpsDetection>,
    width: u32,
    height: u32,
) -> KpsExtraction {
    let largest = detections.into_iter().max_by(|a, b| {
        let area =
            |d: &KpsDetection| (d.bbox[2] - d.bbox[0]).max(0.0) * (d.bbox[3] - d.bbox[1]).max(0.0);
        area(a).total_cmp(&area(b))
    });
    let Some(det) = largest else {
        return KpsExtraction::none(width, height);
    };

    let kps = det
        .kps
        .map(|point| normalize_to_square(point[0], point[1], width, height));
    let tl = normalize_to_square(det.bbox[0], det.bbox[1], width, height);
    let br = normalize_to_square(det.bbox[2], det.bbox[3], width, height);
    KpsExtraction {
        detected: true,
        kps: Some(kps),
        bbox: Some([tl[0], tl[1], br[0], br[1]]),
        det_score: det.score,
        low_confidence: det.score < LOW_CONF_THRESH,
        source_width: width,
        source_height: height,
    }
}

/// Map a detected pixel coordinate into the square-normalized `[0,1]` preset space, applying
/// the engine's centered-letterbox geometry analytically (no image resize needed). Pure +
/// unit-tested. `M = max(w, h)`; for a square image this is just `px/w, py/h`.
fn normalize_to_square(px: f32, py: f32, w: u32, h: u32) -> [f32; 2] {
    let m = w.max(h) as f32;
    [
        (1.0 - w as f32 / m) / 2.0 + px / m,
        (1.0 - h as f32 / m) / 2.0 + py / m,
    ]
}

/// The outcome of a single-image extraction. `detected = false` is an explicit, well-formed
/// result (the acceptance "clear failure, not silent bad data"), not a job error.
struct KpsExtraction {
    detected: bool,
    /// Normalized 5-point landmarks (square `[0,1]`), largest face. `None` when no face.
    kps: Option<[[f32; 2]; 5]>,
    /// Normalized `[x1, y1, x2, y2]` face box (square `[0,1]`). `None` when no face.
    bbox: Option<[f32; 4]>,
    det_score: f32,
    low_confidence: bool,
    source_width: u32,
    source_height: u32,
}

impl KpsExtraction {
    fn none(source_width: u32, source_height: u32) -> Self {
        Self {
            detected: false,
            kps: None,
            bbox: None,
            det_score: 0.0,
            low_confidence: false,
            source_width,
            source_height,
        }
    }

    fn into_result(self) -> JsonObject {
        let mut result = JsonObject::new();
        result.insert("detected".to_owned(), Value::Bool(self.detected));
        result.insert("sourceWidth".to_owned(), json!(self.source_width));
        result.insert("sourceHeight".to_owned(), json!(self.source_height));
        result.insert(
            "detector".to_owned(),
            json!({ "id": DETECTOR_ID, "backend": DETECTOR_BACKEND }),
        );
        match self.kps {
            Some(kps) => {
                result.insert(
                    "kps".to_owned(),
                    json!(kps.iter().map(|p| json!([p[0], p[1]])).collect::<Vec<_>>()),
                );
                result.insert(
                    "kpsOrder".to_owned(),
                    json!(KPS_ORDER.iter().collect::<Vec<_>>()),
                );
                if let Some(bbox) = self.bbox {
                    result.insert("bbox".to_owned(), json!(bbox));
                }
                result.insert("detScore".to_owned(), json!(self.det_score));
                result.insert("lowConfidence".to_owned(), Value::Bool(self.low_confidence));
            }
            None => {
                result.insert("reason".to_owned(), json!("no_face"));
            }
        }
        result
    }
}

/// The SCRFD weight checkpoint parsed once and cached process-wide (sc-8910 / F-108). The safetensors
/// parse (~100+ MB read) is the expensive, `Send` part; caching it here lets every `kps_extract` job —
/// even one that lands on a fresh blocking thread — skip the disk re-read. Mirrors
/// `pose_jobs::DETECTOR` / `person_segment_sam3::WEIGHTS` (poison-recovery: a poisoned lock drops the
/// cached value and rebuilds). macOS only; `Weights` is the MLX weight container.
#[cfg(target_os = "macos")]
static WEIGHTS: OnceLock<Mutex<Option<(PathBuf, Weights)>>> = OnceLock::new();

/// Evict the resident SCRFD weight checkpoint cache (`SW-7063` / `LANE-3`).
#[cfg(target_os = "macos")]
#[allow(dead_code)] // Called by `cache_thread::evict_lane_managed_caches` and tests.
pub(crate) fn evict_cached_weights() -> bool {
    let Some(cell) = WEIGHTS.get() else {
        return false;
    };
    let mut guard = crate::cache_thread::lock_resetting(cell, |slot| *slot = None);
    guard.take().is_some()
}

#[cfg(any(target_os = "macos", test))]
fn cached_path_matches<T>(cached: Option<&(PathBuf, T)>, path: &Path) -> bool {
    cached.map(|(cached_path, _)| cached_path.as_path()) == Some(path)
}

thread_local! {
    /// The built [`Scrfd`] detector cached per blocking thread, keyed by weight path (sc-8910 /
    /// F-108). The MLX model embeds an `Rc<…>` → `!Send`, so it can't live in a process-wide
    /// `static Mutex` like the `Weights` above (this is exactly why `person_segment_sam3` caches
    /// its built segmenter/tracker thread-local while caching `Weights` process-wide). `detect(&self,
    /// …)` is a pure forward pass with no retained per-call state, so reuse across kps jobs is
    /// byte-identical. Interactive kps extraction is serial, so one built detector stays resident per
    /// blocking thread rather than being rebuilt from the cached weights on every job.
    #[cfg(target_os = "macos")]
    static SCRFD: RefCell<Option<(PathBuf, Scrfd)>> = const { RefCell::new(None) };

    /// Off-Mac sibling (sc-8910 / F-108): the built candle SCRFD/ArcFace stack cached per blocking
    /// thread, keyed by the staged `face_dir`. `runtime_cuda::providers::face::load` re-reads both weight files and
    /// rebuilds the models on every call, so caching skips that per-job cost the same way the MLX
    /// `SCRFD`/`WEIGHTS` caches do. Thread-local (not a process-wide `Mutex`) keeps the two backends
    /// symmetric and sidesteps any Send question on the candle analysis/device. `detect(&self, …)` is
    /// a pure forward pass, so reuse across kps jobs is byte-identical.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    static CANDLE_FACE: RefCell<
        Option<(
            PathBuf,
            crate::inference_runtime::cuda::utilities::face::CandleFaceAnalysis,
        )>,
    > = const { RefCell::new(None) };
}

/// Load SCRFD + detect the largest face's landmarks in `image`, normalized to the square
/// preset space. Runs the `!Send` MLX work; call inside `spawn_blocking`.
///
/// The weight checkpoint is parsed once into the process-wide [`WEIGHTS`] cache and the built
/// detector is cached per blocking thread in [`SCRFD`], so a repeated interactive `kps_extract`
/// skips both the ~100+ MB weight re-read and the model rebuild (sc-8910 / F-108).
#[cfg(target_os = "macos")]
fn detect_largest_kps(scrfd_path: &Path, image: &Image) -> WorkerResult<KpsExtraction> {
    // gen-core d8038beb (sc-7176 pin sync): `detector_blob` is now fallible (returns a `Result`).
    let (blob, det_scale) =
        detector_blob(&image.pixels, image.height as usize, image.width as usize)
            .map_err(|error| crate::generation_error("SCRFD blob", error))?;
    let dets = SCRFD.with(|cell| -> WorkerResult<_> {
        let cached = crate::cache_thread::get_or_load_local(
            cell,
            |entry| cached_path_matches(Some(entry), scrfd_path),
            || {
                // Parsed weights remain process-wide; the !Send detector stays on this thread.
                let weights_cell = WEIGHTS.get_or_init(|| Mutex::new(None));
                let mut guard =
                    crate::cache_thread::lock_resetting(weights_cell, |slot| *slot = None);
                let (_, weights) = crate::cache_thread::get_or_load(
                    &mut guard,
                    |entry| cached_path_matches(Some(entry), scrfd_path),
                    || {
                        let weights =
                            crate::image_jobs::read_weights(scrfd_path).map_err(|error| {
                                WorkerError::Engine(format!(
                                    "SCRFD weights {scrfd_path:?}: {error}"
                                ))
                            })?;
                        Ok((scrfd_path.to_path_buf(), weights))
                    },
                )?;
                let scrfd = Scrfd::from_weights(weights)
                    .map_err(|error| crate::generation_error("SCRFD load", error))?;
                Ok((scrfd_path.to_path_buf(), scrfd))
            },
        )?;
        let (_, scrfd) = &*cached;
        scrfd
            .detect(&blob, det_scale, DET_THRESH, NMS_THRESH)
            .map_err(|error| crate::generation_error("SCRFD detect", error))
    })?;

    Ok(extraction_from_detections(
        dets.into_iter().map(|det| KpsDetection {
            bbox: det.bbox,
            kps: det.kps,
            score: det.score,
        }),
        image.width,
        image.height,
    ))
}

/// Off-Mac sibling of [`detect_largest_kps`] (sc-5497, epic 5482): load the candle SCRFD/ArcFace stack
/// from `face_dir` and detect the largest face's landmarks, normalized to the same square preset space.
/// `runtime_cuda::providers::face::detect` returns every face's 5-point `kps` + `bbox` in original-image pixels (its
/// inner `FaceAnalysis::detect` applies the InsightFace `det`/`nms` thresholds internally), so this picks
/// the area-largest detection and normalizes it exactly as the MLX path does — the result is
/// backend-identical. The candle stack runs f32 on CUDA; call inside `spawn_blocking`.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn detect_largest_kps_candle(face_dir: &Path, image: &Image) -> WorkerResult<KpsExtraction> {
    let dets = CANDLE_FACE.with(|cell| -> WorkerResult<_> {
        let cached = crate::cache_thread::get_or_load_local(
            cell,
            |(dir, _)| dir.as_path() == face_dir,
            || {
                let analysis = crate::inference_runtime::cuda::utilities::face::load(face_dir)
                    .map_err(|error| {
                        crate::generation_error(&format!("face stack {face_dir:?}"), error)
                    })?;
                Ok((face_dir.to_path_buf(), analysis))
            },
        )?;
        let (_, analysis) = &*cached;
        analysis
            .detect(image)
            .map_err(|error| crate::generation_error("SCRFD detect", error))
    })?;

    Ok(extraction_from_detections(
        dets.into_iter().map(|det| KpsDetection {
            bbox: det.bbox,
            kps: det.kps,
            score: det.det_score,
        }),
        image.width,
        image.height,
    ))
}

/// Resolve the source image from the payload: a project `sourceAssetId` (+ `projectId`) or a
/// staged `sourcePath`. Mirrors the dual source contract pose detection accepts.
fn load_source_image(settings: &Settings, job: &JobSnapshot) -> WorkerResult<Image> {
    let payload = &job.payload;
    let project_id = payload
        .get("projectId")
        .and_then(Value::as_str)
        .or(job.project_id.as_deref());

    if let Some(asset_id) = crate::payload::trimmed_string(payload.get("sourceAssetId")) {
        let project_id = project_id.ok_or_else(|| {
            WorkerError::InvalidPayload("kps extraction sourceAssetId needs a projectId".to_owned())
        })?;
        let store = ProjectStore::new(settings.data_dir.clone(), "worker");
        let project_path = store
            .get_project(project_id)
            .map(|p| PathBuf::from(p.path))
            .map_err(|error| {
                WorkerError::InvalidPayload(format!("kps extraction project {project_id}: {error}"))
            })?;
        return load_reference_image(&settings.data_dir, project_id, asset_id, &project_path);
    }

    if let Some(path) = crate::payload::trimmed_string(payload.get("sourcePath")) {
        // Decode by CONTENT, not file extension: staged uploads land as `upload-<uuid>.tmp`
        // (the API's generic temp-file writer keeps no extension), so `image::open` — which
        // picks the codec from the extension — would reject a perfectly valid JPEG/PNG. Read
        // the bytes and let the decoder sniff the format from the magic bytes; `decode_image_bytes_any`
        // additionally transcodes a valid-but-unsupported format (AVIF/HEIC/...) to PNG (sc-6143).
        // Confine to `keypoint-uploads` — the cache the API's `create_keypoint_sources`
        // actually stages kps sources into. From 2e5b5562 (2026-06-15) until sc-13713
        // this said `pose-uploads` (the pose_detect lane's staging dir), which rejected
        // every Key Point Library capture on every install (GitHub #1658).
        let source_path = normalize_app_managed_cache_path(
            settings,
            path,
            KEYPOINT_UPLOADS_CACHE_DIR,
            "kps sourcePath",
        )?;
        let bytes = std::fs::read(&source_path).map_err(|error| {
            WorkerError::InvalidPayload(format!("kps extraction source {path}: {error}"))
        })?;
        let decoded = crate::image_decode::decode_image_bytes_any(&bytes)
            .map_err(|error| {
                WorkerError::InvalidPayload(format!("kps extraction source {path}: {error}"))
            })?
            .to_rgb8();
        return Ok(Image {
            width: decoded.width(),
            height: decoded.height(),
            pixels: decoded.into_raw(),
        });
    }

    Err(WorkerError::InvalidPayload(
        "kps extraction needs a sourceAssetId or sourcePath".to_owned(),
    ))
}

/// Run a `kps_extract` job: SCRFD landmark extraction from one image → normalized 5-point
/// preset (or an explicit `detected: false` result on no face). Native-MLX SCRFD on Mac (sc-4433);
/// the candle SCRFD/ArcFace stack off-Mac (sc-5497, epic 5482) — the result is backend-identical.
#[cfg(native_lane)]
pub(crate) async fn run_kps_extract_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    portable_aux: &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
) -> WorkerResult<()> {
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.1,
            "Preparing face detector.",
            None,
            None,
            None,
        ),
    )
    .await?;

    // `weights` is a single SCRFD weight file on Mac and the SCRFD+ArcFace bundle DIR off-Mac (candle
    // `load` resolves both files from one dir by name); both are `PathBuf`, both flow into the matching
    // detector below.
    #[cfg(target_os = "macos")]
    let weights = ensure_scrfd_weights(api, settings, job, portable_aux).await?;
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    let weights = ensure_face_stack_dir(api, settings, job, portable_aux).await?;

    // The source read + full image decode is folded into the blocking task below (sc-8909 / F-107)
    // so it never stalls the async runtime thread (protecting the heartbeat).
    let settings_for_task = settings.clone();
    let job_for_task = job.clone();

    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Running,
            ProgressStage::Running,
            0.5,
            "Detecting face landmarks.",
            None,
            None,
            None,
        ),
    )
    .await?;

    // Keep the worker heartbeat alive across the blocking SCRFD detect (cold weight load can run
    // long) so a slow extraction never trips the API's 90s stale-sweep (sc-8390). Cancel stays
    // `None` by explicit per-engine decision (sc-9123): SCRFD is one bounded forward pass on one
    // image — there is no loop for a flag to interrupt, so the bounded join already gives
    // everything a cancel flag would.
    let extraction = run_blocking_with_heartbeat(
        api,
        settings,
        &job.id,
        None,
        "",
        "kps extraction task",
        crate::no_cancel_ack(),
        crate::load_progress::spawn_blocking(move || {
            let image = load_source_image(&settings_for_task, &job_for_task)?;
            #[cfg(target_os = "macos")]
            {
                detect_largest_kps(&weights, &image)
            }
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            {
                detect_largest_kps_candle(&weights, &image)
            }
        }),
    )
    .await?;

    let message = if extraction.detected {
        "Face landmarks extracted."
    } else {
        "No face detected in the image."
    };
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Completed,
            ProgressStage::Completed,
            1.0,
            message,
            None,
            Some(extraction.into_result()),
            None,
        ),
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_cache_identity_includes_the_resolved_path() {
        let cached = (PathBuf::from("/weights/a.safetensors"), "weights");
        assert!(cached_path_matches(
            Some(&cached),
            Path::new("/weights/a.safetensors")
        ));
        assert!(!cached_path_matches(
            Some(&cached),
            Path::new("/weights/b.safetensors")
        ));
    }

    /// A queued `kps_extract` job carrying `payload` (mirrors `jobs_store`'s test constructor).
    fn kps_job(payload: Value) -> JobSnapshot {
        serde_json::from_value(json!({
            "id": "job_kps",
            "type": "kps_extract",
            "status": "queued",
            "payload": payload,
            "result": {},
            "requestedGpu": "auto",
            "progress": 0,
            "stage": "queued",
            "message": "",
            "attempts": 1,
            "cancelRequested": false,
            "createdAt": "2026-07-20T00:00:00Z",
            "updatedAt": "2026-07-20T00:00:00Z",
        }))
        .expect("valid JobSnapshot")
    }

    /// Write a tiny valid PNG at `path` (staged uploads are extensionless `upload-*.tmp`
    /// files, so encode into a buffer and write the bytes rather than `save`, which
    /// dispatches on the extension).
    fn write_png(path: &Path, width: u32, height: u32) {
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image::RgbImage::new(width, height))
            .write_to(&mut bytes, image::ImageFormat::Png)
            .expect("encode png");
        std::fs::write(path, bytes.into_inner()).expect("write staged png");
    }

    /// sc-13713 (GitHub #1658): kps sources are staged by the API's
    /// `create_keypoint_sources` into `<data>/cache/keypoint-uploads`, but the worker
    /// confined `sourcePath` to the pose-detect lane's `pose-uploads` cache, so every
    /// Key Point Library capture failed the confinement check. Pin the lane to the
    /// directory the API actually stages into.
    #[test]
    fn kps_source_path_accepts_keypoint_uploads_staging() {
        let temp = tempfile::tempdir().expect("temp dir");
        let mut settings = crate::test_env::offline_settings();
        settings.data_dir = temp.path().join("data");
        let uploads = settings.data_dir.join("cache").join("keypoint-uploads");
        std::fs::create_dir_all(&uploads).expect("uploads dir");
        let staged = uploads.join("upload-abc123.tmp");
        write_png(&staged, 3, 2);

        for path in [
            staged.display().to_string(),
            format!("  {}  ", staged.display()),
        ] {
            let image = load_source_image(&settings, &kps_job(json!({ "sourcePath": path })))
                .expect("staged keypoint-uploads source accepted with normalized whitespace");
            assert_eq!((image.width, image.height), (3, 2));
        }
    }

    /// The confinement itself must survive the sc-13713 fix: a readable file outside the
    /// staging cache is still rejected (the sc-5723-style arbitrary-file-read guard).
    #[test]
    fn kps_source_path_rejects_unstaged_file() {
        let temp = tempfile::tempdir().expect("temp dir");
        let mut settings = crate::test_env::offline_settings();
        settings.data_dir = temp.path().join("data");
        std::fs::create_dir_all(&settings.data_dir).expect("data dir");
        let outside = temp.path().join("outside.png");
        write_png(&outside, 3, 2);

        let error = load_source_image(
            &settings,
            &kps_job(json!({ "sourcePath": outside.to_str().unwrap() })),
        )
        .expect_err("unstaged source rejected");
        // Pin the CONFINEMENT rejection specifically (the file is a readable, valid PNG,
        // so a read/decode error here would mean the guard was bypassed).
        assert!(
            matches!(&error, WorkerError::InvalidPayload(message)
                if message.contains("must be inside an app-managed directory")),
            "unexpected error: {error:?}"
        );
    }

    /// sc-13713's reported shape: a data dir on an external volume reached through a
    /// symlinked mount point with spaces in the path (`/Volumes/<Drive>/scene folder`).
    /// The staged source's canonical form diverges from the lexical payload path, and
    /// the confinement must still accept it (both root forms are admitted).
    #[cfg(unix)]
    #[test]
    fn kps_source_path_accepts_symlinked_spaced_mount_data_dir() {
        let temp = tempfile::tempdir().expect("temp dir");
        let real_mount = temp.path().join("real mount");
        std::fs::create_dir_all(&real_mount).expect("real mount");
        let mount_link = temp.path().join("Volumes SSD");
        std::os::unix::fs::symlink(&real_mount, &mount_link).expect("mount symlink");

        let mut settings = crate::test_env::offline_settings();
        settings.data_dir = mount_link.join("scene folder");
        let uploads = settings.data_dir.join("cache").join("keypoint-uploads");
        std::fs::create_dir_all(&uploads).expect("uploads dir");
        let staged = uploads.join("upload-def456.tmp");
        write_png(&staged, 2, 2);

        let image = load_source_image(
            &settings,
            &kps_job(json!({ "sourcePath": staged.to_str().unwrap() })),
        )
        .expect("spaced symlinked-mount source accepted");
        assert_eq!((image.width, image.height), (2, 2));
    }

    #[test]
    fn normalize_square_image_is_plain_fraction() {
        // A square image: side cancels, normalized = px/side, py/side.
        assert_eq!(normalize_to_square(512.0, 256.0, 1024, 1024), [0.5, 0.25]);
        assert_eq!(normalize_to_square(0.0, 0.0, 800, 800), [0.0, 0.0]);
    }

    #[test]
    fn shared_detection_tail_selects_largest_and_normalizes_once() {
        let small = KpsDetection {
            bbox: [0.0, 0.0, 10.0, 10.0],
            kps: [[1.0, 1.0]; 5],
            score: 0.99,
        };
        let large = KpsDetection {
            bbox: [100.0, 20.0, 500.0, 420.0],
            kps: [[300.0, 220.0]; 5],
            score: 0.8,
        };
        let result = extraction_from_detections([small, large], 600, 400);
        assert!(result.detected);
        assert_eq!(result.det_score, 0.8);
        let kps = result.kps.expect("kps");
        assert!((kps[0][0] - 0.5).abs() < 1e-6);
        assert!((kps[0][1] - 0.533_333_36).abs() < 1e-6);
        let bbox = result.bbox.expect("bbox");
        for (actual, expected) in bbox
            .into_iter()
            .zip([1.0 / 6.0, 0.2, 5.0 / 6.0, 0.866_666_7])
        {
            assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
        }
    }

    #[test]
    fn normalize_landscape_centers_vertically() {
        // 1000x500 landscape (M=1000): x is px/1000; y is letterboxed into the centered band
        // [0.25, 0.75], so the vertical midpoint (py=250) maps to 0.5.
        let [x, y] = normalize_to_square(500.0, 250.0, 1000, 500);
        assert!((x - 0.5).abs() < 1e-6, "x={x}");
        assert!((y - 0.5).abs() < 1e-6, "y={y}");
        // Top edge of the source sits at 0.25 in the square (the top pad band).
        assert!((normalize_to_square(0.0, 0.0, 1000, 500)[1] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn normalize_portrait_centers_horizontally() {
        // 500x1000 portrait (M=1000): y is py/1000; x is centered into [0.25, 0.75].
        let [x, y] = normalize_to_square(250.0, 500.0, 500, 1000);
        assert!((x - 0.5).abs() < 1e-6, "x={x}");
        assert!((y - 0.5).abs() < 1e-6, "y={y}");
        assert!((normalize_to_square(0.0, 0.0, 500, 1000)[0] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn no_face_result_is_explicit() {
        let result = KpsExtraction::none(640, 480).into_result();
        assert_eq!(result.get("detected"), Some(&Value::Bool(false)));
        assert_eq!(
            result.get("reason").and_then(Value::as_str),
            Some("no_face")
        );
        assert!(result.get("kps").is_none());
    }

    #[test]
    fn detected_result_carries_normalized_kps_and_order() {
        let extraction = KpsExtraction {
            detected: true,
            kps: Some([
                [0.4, 0.34],
                [0.6, 0.34],
                [0.5, 0.43],
                [0.43, 0.53],
                [0.57, 0.53],
            ]),
            bbox: Some([0.3, 0.2, 0.7, 0.6]),
            det_score: 0.92,
            low_confidence: false,
            source_width: 1024,
            source_height: 1024,
        };
        let result = extraction.into_result();
        assert_eq!(result.get("detected"), Some(&Value::Bool(true)));
        let kps = result.get("kps").and_then(Value::as_array).unwrap();
        assert_eq!(kps.len(), 5);
        let order = result.get("kpsOrder").and_then(Value::as_array).unwrap();
        assert_eq!(order[2].as_str(), Some("nose"));
        assert_eq!(result.get("lowConfidence"), Some(&Value::Bool(false)));
    }

    /// Real-weights smoke (sc-4433): run the actual native-MLX SCRFD path on a real face photo
    /// and assert the extracted landmarks are well-formed and in valid frontal geometry —
    /// eyes above nose above mouth, left-eye left of right-eye, all normalized into `[0,1]`.
    /// This exercises `detect_largest_kps` end to end (Weights load → blob → detect → largest
    /// → normalize). Needs the `scrfd_10g.safetensors` bundle (`SCENEWORKS_INSTANTID_WEIGHTS`
    /// overrides) + a face image (set via `SCENEWORKS_TEST_FACE`) + a Metal device. On demand:
    /// `cargo test -p sceneworks-worker --lib -- --ignored kps_extract_real_weights --nocapture`.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs real SCRFD weights + Metal device"]
    fn kps_extract_real_weights_extracts_frontal_landmarks() {
        let home = std::env::var("HOME").expect("HOME");
        let scrfd_path = std::env::var("SCENEWORKS_INSTANTID_WEIGHTS")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(&home)
                    .join("Library/Application Support/SceneWorks/data/cache/instantid-mlx")
            })
            .join("scrfd_10g.safetensors");
        assert!(scrfd_path.exists(), "missing SCRFD weights: {scrfd_path:?}");
        let face_path = std::env::var("SCENEWORKS_TEST_FACE").expect(
            "set SCENEWORKS_TEST_FACE to a face image path for this ignored real-weights test",
        );
        let decoded = image::open(&face_path)
            .unwrap_or_else(|e| panic!("face {face_path}: {e}"))
            .to_rgb8();
        let image = Image {
            width: decoded.width(),
            height: decoded.height(),
            pixels: decoded.into_raw(),
        };

        let extraction = detect_largest_kps(&scrfd_path, &image).expect("detect");
        assert!(extraction.detected, "expected a face in the test image");
        let kps = extraction.kps.expect("kps on a detected face");
        let order = KPS_ORDER;
        for (i, p) in kps.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]),
                "{} out of [0,1]: {p:?}",
                order[i]
            );
        }
        let [le, re, nose, ml, mr] = kps;
        assert!(le[0] < re[0], "left eye should be left of right eye");
        assert!(ml[0] < mr[0], "left mouth should be left of right mouth");
        let eye_y = (le[1] + re[1]) / 2.0;
        let mouth_y = (ml[1] + mr[1]) / 2.0;
        assert!(eye_y < nose[1], "eyes above nose ({eye_y} !< {})", nose[1]);
        assert!(
            nose[1] < mouth_y,
            "nose above mouth ({}, {mouth_y})",
            nose[1]
        );
        println!(
            "  extracted (score {:.3}, low_conf {}): le={le:?} re={re:?} nose={nose:?} ml={ml:?} mr={mr:?}",
            extraction.det_score, extraction.low_confidence
        );

        // sc-8910 / F-108: a SECOND extraction on the same weights hits the cached `Weights` +
        // per-thread `Scrfd` (no re-read, no rebuild) and must be byte-identical to the first —
        // the cache reuse is transparent, not a source of drift.
        let again = detect_largest_kps(&scrfd_path, &image).expect("cached detect");
        assert_eq!(
            again.kps.expect("kps on cached detect"),
            kps,
            "cached SCRFD detector must produce identical landmarks"
        );
        assert_eq!(again.det_score, extraction.det_score);
    }

    /// Real-weights smoke (sc-5497, candle): run the actual candle SCRFD/ArcFace path on a real face
    /// photo and assert the extracted landmarks are well-formed + in valid frontal geometry, the same
    /// bar the MLX smoke holds — so the off-Mac kps lane is backend-identical. Exercises
    /// `detect_largest_kps_candle` end to end (`runtime_cuda::providers::face::load` → `detect` → largest →
    /// normalize). Needs the staged face bundle dir (`SCENEWORKS_INSTANTID_WEIGHTS`, holding
    /// `scrfd_10g.safetensors` + `arcface_iresnet100.safetensors`) + a face image
    /// (`SCENEWORKS_TEST_FACE`) + a CUDA device. On demand: `cargo test -p sceneworks-worker
    /// --features backend-candle --lib -- --ignored kps_extract_candle --nocapture`.
    #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
    #[test]
    #[ignore = "needs real SCRFD/ArcFace weights + CUDA device"]
    fn kps_extract_candle_real_weights_extracts_frontal_landmarks() {
        let face_dir = std::env::var("SCENEWORKS_INSTANTID_WEIGHTS")
            .map(PathBuf::from)
            .expect("set SCENEWORKS_INSTANTID_WEIGHTS to the face bundle dir");
        assert!(
            face_dir.join("scrfd_10g.safetensors").exists(),
            "missing scrfd_10g.safetensors in {face_dir:?}"
        );
        assert!(
            face_dir.join("arcface_iresnet100.safetensors").exists(),
            "missing arcface_iresnet100.safetensors in {face_dir:?}"
        );
        let face_path = std::env::var("SCENEWORKS_TEST_FACE")
            .expect("set SCENEWORKS_TEST_FACE to a face image");
        let decoded = image::open(&face_path)
            .unwrap_or_else(|e| panic!("face {face_path}: {e}"))
            .to_rgb8();
        let image = Image {
            width: decoded.width(),
            height: decoded.height(),
            pixels: decoded.into_raw(),
        };

        let extraction = detect_largest_kps_candle(&face_dir, &image).expect("detect");
        assert!(extraction.detected, "expected a face in the test image");
        let kps = extraction.kps.expect("kps on a detected face");
        let order = KPS_ORDER;
        for (i, p) in kps.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]),
                "{} out of [0,1]: {p:?}",
                order[i]
            );
        }
        let [le, re, nose, ml, mr] = kps;
        assert!(le[0] < re[0], "left eye should be left of right eye");
        assert!(ml[0] < mr[0], "left mouth should be left of right mouth");
        let eye_y = (le[1] + re[1]) / 2.0;
        let mouth_y = (ml[1] + mr[1]) / 2.0;
        assert!(eye_y < nose[1], "eyes above nose ({eye_y} !< {})", nose[1]);
        assert!(
            nose[1] < mouth_y,
            "nose above mouth ({}, {mouth_y})",
            nose[1]
        );
        println!(
            "  candle extracted (score {:.3}, low_conf {}): le={le:?} re={re:?} nose={nose:?} ml={ml:?} mr={mr:?}",
            extraction.det_score, extraction.low_confidence
        );

        // sc-8910 / F-108: a SECOND extraction hits the cached candle face stack (no reload) and
        // must be byte-identical — the cache reuse is transparent.
        let again = detect_largest_kps_candle(&face_dir, &image).expect("cached detect");
        assert_eq!(
            again.kps.expect("kps on cached detect"),
            kps,
            "cached candle face stack must produce identical landmarks"
        );
        assert_eq!(again.det_score, extraction.det_score);
    }
}
