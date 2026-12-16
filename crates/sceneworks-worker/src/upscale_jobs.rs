//! Image and dataset upscaling orchestration.
//!
//! Real-ESRGAN x2/x4 execution and numeric tiling belong to the pinned runtime's CV
//! engine. The worker retains model resolution, its factor/path cache, job progress,
//! persistence and cancellation. Both CoreML (Mac) and CUDA (off-Mac) use the
//! shared instrumented ORT loader and preserve the existing CPU fallback.
//!
//! SeedVR2 and Iris continue through their existing generator/runtime interfaces.
//! Model resolution remains cache-only: no weights download during rendering.

// `HashMap`/`Mutex`/`OnceLock` back the Real-ESRGAN per-factor session cache (the `ort` path,
// macOS + the off-Mac candle lane).
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::asset_media::resolve_asset_media;
use crate::cv::upscale::Upscaler;
use crate::generator_cache::with_cached_generator;
use crate::single_child_asset::{write_single_child_asset, SingleChildAssetSpec};
use crate::util::resolve_env_file_pin;
use gen_core::{
    CancelFlag, Conditioning, GenerationOutput, GenerationRequest, Image as GenImage, LoadSpec,
    WeightsSource,
};
use image::RgbImage;
use serde_json::{json, Value};

use crate::{
    heartbeat, parse_dataset_items, progress_payload, safe_project_path, task_join_error,
    update_job, ApiClient, DatasetItemPolicy, Settings, WorkerError, WorkerResult,
};
use sceneworks_core::contracts::{JobSnapshot, JobStatus, JsonObject, ProgressStage, WorkerStatus};
use sceneworks_core::project_store::ProjectStore;

/// SeedVR2's engine-enforced per-side output cap (the registry descriptor's `max_size`; the engine
/// errors `"size … outside supported range 16..=4096"` past it). Tighter than the generic
/// 8192-pixel CV output limit, so a >2048px source at ×2 (or >1024 at ×4) must be rejected with a
/// clear, actionable message here rather than failing deep in the engine as a raw "Image upscale failed"
/// (sc-8228 secondary gap).
const SEEDVR2_MAX_OUTPUT_DIMENSION: u32 = 4096;
const CANCEL_MESSAGE: &str = "Image upscale canceled by user.";

/// SceneWorks-owned HuggingFace repo hosting the pre-exported ONNX (reproducible from
/// `scripts/spikes/sc3489_export_reference.py`). Public; declared by the `real_esrgan` catalog
/// entry and installed from the Model Manager (sc-17633) — NOT downloaded on first use any more.
/// The same export feeds the off-Mac CUDA EP (sc-5499). Overridable via the manifest `onnx`
/// resource or the env pin `SCENEWORKS_REALESRGAN_X{2,4}_ONNX`.
const ONNX_REPO: &str = "SceneWorks/real-esrgan-onnx";
/// Pinned Real-ESRGAN ONNX revision (sc-9682, F-077 follow-up). Even though
/// `SceneWorks/real-esrgan-onnx` is a first-party repo, fetching the mutable `main`
/// branch means a re-push (or a compromised token) could silently swap the ONNX graph
/// we load. Pin the exact commit for defense-in-depth, mirroring the SeedVR2 pin
/// (sc-8879). The `real_esrgan` catalog entry declares this SAME revision (sc-17633), so the
/// Model Manager installs exactly the snapshot [`resolve_onnx`] then reads; the integrity check
/// against each file's `lfs.oid` happens there, in the download job, not at load time.
const ONNX_REVISION: &str = "09f741bac80a246b407da3ee902bf5f3291b602f";

fn onnx_file(factor: u8) -> String {
    format!("real_esrgan_x{factor}.onnx")
}

// ---------------------------------------------------------------------------
// pure tiling math (ported from upscalers.py; unit-tested without weights) — Real-ESRGAN
// ---------------------------------------------------------------------------

static UPSCALERS: OnceLock<Mutex<HashMap<(u8, PathBuf), Upscaler>>> = OnceLock::new();

/// Evict all cached Real-ESRGAN ONNX upscaler sessions (`SW-7063` / `LANE-3`).
/// Returns `true` if at least one resident session was dropped.
#[allow(dead_code)] // Called by `cache_thread::evict_lane_managed_caches` and tests.
pub(crate) fn evict_cached_upscalers() -> bool {
    let Some(cell) = UPSCALERS.get() else {
        return false;
    };
    let mut guard = crate::cache_thread::lock_resetting(cell, HashMap::clear);
    let had = !guard.is_empty();
    guard.clear();
    had
}

fn upscaler_cache_key(factor: u8, onnx_path: &Path) -> (u8, PathBuf) {
    (factor, onnx_path.to_path_buf())
}

fn validate_upscale_target_dimensions(width: u32, height: u32) -> WorkerResult<()> {
    crate::cv::upscale::validate_upscale_target_dimensions(width, height).map_err(Into::into)
}

/// Blocking upscale: load+cache the factor's session (amortising the CoreML/CUDA graph
/// compile across a batch), run it. All `ort` objects live inside this closure and
/// never cross an await (mirrors `pose_jobs::detect_batch`). Returns the upscaled image plus the
/// session's actual execution device (`coreml`/`cuda`/`cpu`) so the caller can surface whether the
/// hardware EP was used or it fell back to CPU (sc-8923, mirrors `pose_jobs` reporting
/// `detector.device`).
fn upscale_blocking(
    onnx_path: PathBuf,
    factor: u8,
    img: RgbImage,
    cancel: CancelFlag,
) -> WorkerResult<(RgbImage, &'static str)> {
    let cell = UPSCALERS.get_or_init(|| Mutex::new(HashMap::new()));
    // Recover from a poisoned lock rather than panicking every subsequent job: if a
    // prior upscale panicked mid-run holding this lock, take the inner guard and
    // clear the possibly-corrupt cached sessions so the match below reloads a fresh
    // one for this factor (sc-4277 / F-MLXW-13).
    let mut guard = crate::cache_thread::lock_resetting(cell, HashMap::clear);
    let upscaler = crate::cache_thread::get_or_load_by_key(
        &mut guard,
        upscaler_cache_key(factor, &onnx_path),
        || Upscaler::load(&onnx_path, &mut crate::cv::ModelIoLoader).map_err(Into::into),
    )?;
    let device = upscaler.device;
    let out = upscaler.upscale(&img, factor as usize, &cancel)?;
    Ok((out, device))
}

// ---------------------------------------------------------------------------
// ONNX weight provisioning (cache-only since sc-17633; mirrors Python resolution order)
// ---------------------------------------------------------------------------

/// What a set-but-INCOMPLETE value means, which differs per key because the two keys did not
/// historically mean the same thing. See [`SEEDVR2_DIR_PINS`] for the full story.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SeedVr2Pin {
    /// The key NAMES a checkpoint, so incomplete is an operator error and fails loudly (sc-8911).
    NamedCheckpoint,
    /// The key named a STAGING DESTINATION the worker used to create and download into, so empty
    /// is a legal state for it and incomplete falls through to the next candidate.
    StagingDir,
}

/// Resolve one SeedVR2 checkpoint-dir env pin. Unset → `Ok(None)`. Set and holding both checkpoint
/// files → `Ok(Some(dir))`. Testable without env mutation via the explicit raw value.
///
/// Set but INCOMPLETE splits on `kind`, and the split is the whole point (sc-17632 review):
///
/// * [`SeedVr2Pin::NamedCheckpoint`] → an `InvalidPayload` error naming the key and the files that
///   are actually missing. This is sc-8911's rule, kept verbatim: an operator who points the worker
///   at a specific checkpoint must not silently get a different one, and an error they can read and
///   unset beats loading weights they did not ask for. The message tells them how to fix it.
/// * [`SeedVr2Pin::StagingDir`] → a loud `warn!` and `Ok(None)`, so resolution continues to the HF
///   cache. Erroring here would be a regression invented by this story rather than a rule anyone
///   chose: the key used to be a *download destination*, so an empty one is exactly the state it
///   was in before first use, and hard-failing on it would let a stale developer export make a
///   perfectly good installed model unreachable.
fn resolve_seedvr2_dir_pin(
    key: &str,
    kind: SeedVr2Pin,
    value: Option<std::ffi::OsString>,
) -> WorkerResult<Option<PathBuf>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let dir = PathBuf::from(&value);
    let missing: Vec<&str> = [SEEDVR2_DIT_FILE, SEEDVR2_VAE_FILE]
        .into_iter()
        .filter(|file| !dir.join(file).exists())
        .collect();
    if missing.is_empty() {
        return Ok(Some(dir));
    }
    // Name the files that are ACTUALLY absent rather than "X and/or Y": with two files, "and/or"
    // makes the operator check both when we already know which one is wrong.
    let missing = missing.join(" and ");
    match kind {
        SeedVr2Pin::NamedCheckpoint => Err(WorkerError::InvalidPayload(format!(
            "{key} is set to {} but that directory is missing {missing}. Point it at a complete \
             checkpoint dir, or unset it to use the copy installed from the Model Manager.",
            dir.display()
        ))),
        SeedVr2Pin::StagingDir => {
            tracing::warn!(
                pin = key,
                dir = %dir.display(),
                %missing,
                "ignoring {key}: it names an incomplete SeedVR2 checkpoint dir, falling back to \
                 the installed copy. Unset it, or populate it, to silence this."
            );
            Ok(None)
        }
    }
}

/// Resolve the ONNX for `factor`, **cache-only** (sc-17633, epic 17625). Order:
///
/// 1. the explicit env pins `SCENEWORKS_REALESRGAN_X{factor}_ONNX`, then `SCENEWORKS_REALESRGAN_ONNX`;
/// 2. the **HF cache**, where the `real_esrgan` Model Manager install puts it — the repo/file come
///    from the job's `resources.imageUpscalers.real-esrgan.x{factor}.onnx`, falling back to
///    [`ONNX_REPO`];
/// 3. the legacy `<data_dir>/cache/upscale/` copy, read-only.
///
/// There is no download half. This used to fetch ~67 MB per factor mid-upscale via
/// `ensure_hf_cached_file` into `<data_dir>/cache/upscale/` — a destination the Models screen can
/// neither size nor delete (6.9 GiB observed on the audit machine). The manifest now declares the
/// ONNX artifacts, so the weights arrive from the Model Manager like every other model, and a miss
/// here is an actionable install error rather than a surprise transfer.
///
/// Step 3 is the migration path (AC10 of sc-17598): an existing install has these bytes under
/// `cache/upscale/` already, so it keeps working and does not re-download. Nothing writes there any
/// more, so that copy only drains.
fn resolve_onnx(settings: &Settings, factor: u8, manifest_entry: &Value) -> WorkerResult<PathBuf> {
    for key in [
        format!("SCENEWORKS_REALESRGAN_X{factor}_ONNX"),
        "SCENEWORKS_REALESRGAN_ONNX".to_owned(),
    ] {
        // A set-but-missing env pin is an operator error: fail loudly instead of silently
        // falling through and loading different weights than the operator asked for (sc-8911).
        if let Some(path) = resolve_env_file_pin(
            &key,
            std::env::var_os(&key),
            &format!("the local Real-ESRGAN x{factor} ONNX export"),
        )? {
            return Ok(path);
        }
    }

    // manifest resource: resources.imageUpscalers.real-esrgan.x{factor}.onnx -> {repo,file}
    let (repo, file) = manifest_onnx_resource(manifest_entry, factor)
        .unwrap_or_else(|| (ONNX_REPO.to_owned(), onnx_file(factor)));
    // Pin the exact commit for the default first-party repo so `main` moving under us can't swap
    // the ONNX graph (sc-9682) — the same pin the catalog entry declares, so install and load agree.
    // A manifest-supplied override repo may carry its own revision layout, so only pin the default.
    let revision = if repo == ONNX_REPO {
        ONNX_REVISION
    } else {
        "main"
    };
    if let Some(path) =
        crate::downloads::resolve_hf_component_file(settings, &repo, revision, &file)
    {
        return Ok(path);
    }

    // Legacy pre-migration destination, read-only.
    let legacy = settings
        .data_dir
        .join("cache")
        .join("upscale")
        .join(onnx_file(factor));
    if legacy.exists() {
        return Ok(legacy);
    }

    Err(WorkerError::InvalidPayload(format!(
        "The Real-ESRGAN x{factor} upscaler weights are not installed ({repo}/{file}). Install \
         \"Real-ESRGAN Upscaler\" from the Model Manager, or set \
         SCENEWORKS_REALESRGAN_X{factor}_ONNX to a local export."
    )))
}

/// Pull a `{repo,file}` ONNX resource out of a job's `modelManifestEntry` if present:
/// `resources.imageUpscalers.real-esrgan.x{factor}.onnx`.
fn manifest_onnx_resource(manifest_entry: &Value, factor: u8) -> Option<(String, String)> {
    let onnx = manifest_entry
        .get("resources")?
        .get("imageUpscalers")
        .or_else(|| manifest_entry.get("resources")?.get("upscalers"))?
        .get("real-esrgan")?
        .get(format!("x{factor}"))?
        .get("onnx")?;
    let repo = onnx.get("repo")?.as_str()?.to_owned();
    let file = onnx
        .get("file")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| onnx_file(factor));
    Some((repo, file))
}

// ---------------------------------------------------------------------------
// SeedVR2 native-MLX upscaler (epic 4811 / sc-4815)
// ---------------------------------------------------------------------------

/// Upstream HuggingFace repo holding the raw SeedVR2 ComfyUI checkpoint. The `mlx-gen-seedvr2` /
/// `candle-gen-seedvr2` registries load it directly (converting to the backend layout in-memory, no
/// Python). Public; declared by the `seedvr2_upscaler` catalog entry and installed from the Model
/// Manager (sc-17632) — NOT downloaded on first use any more. Overridable via
/// `SCENEWORKS_SEEDVR2_CHECKPOINT` / `SCENEWORKS_SEEDVR2_DIR`.
///
/// This is the ONE repo both SeedVR2 lanes read: the image upscaler here and the `video_upscale`
/// job in [`crate::video_jobs`]. Until sc-17632 each lane owned a private copy of these constants
/// and downloaded the same ~7.3 GB twice, into two different `<data_dir>/cache` subtrees.
pub(crate) const SEEDVR2_REPO: &str = "numz/SeedVR2_comfyUI";
/// Pinned SeedVR2 checkpoint revision (sc-8879). `numz/SeedVR2_comfyUI` is a third-party
/// mirror; fetching the mutable `main` branch means an upstream re-push would silently
/// change the weights we load. Pin the exact commit that carries the 3B fp16 DiT + VAE
/// (`seedvr2_ema_3b_fp16.safetensors` / `ema_vae_fp16.safetensors`).
///
/// The `seedvr2_upscaler` catalog entry declares this SAME revision (sc-17632), so the Model
/// Manager installs exactly the snapshot [`resolve_seedvr2_checkpoint_dir`] then reads; the
/// integrity check against each file's `lfs.oid` happens there, in the download job, not at load
/// time. `manifest_declares_the_same_seedvr2_pin_the_loader_reads` fails if the two drift.
pub(crate) const SEEDVR2_REVISION: &str = "09ced71023636e9bc8cdf9cdecfb2625d1e691e8";
/// The exact filenames `Seedvr2Pipeline::load` expects in the checkpoint dir (3B fp16 DiT + VAE).
/// They are byte-identical to the upstream filenames, which is why nothing renames them: the
/// checkpoint dir the engine is handed is the HF snapshot dir itself.
const SEEDVR2_DIT_FILE: &str = "seedvr2_ema_3b_fp16.safetensors";
const SEEDVR2_VAE_FILE: &str = "ema_vae_fp16.safetensors";

/// Operator overrides naming a local SeedVR2 checkpoint dir, in precedence order, each with what a
/// set-but-INCOMPLETE value means for that key.
///
/// # One knob per lane, now read by both lanes
///
/// The two keys are historical siblings, not synonyms someone added for convenience.
/// `SCENEWORKS_SEEDVR2_CHECKPOINT` was the **image** upscaler's and has always been a *pin*: it
/// named a checkpoint, and an incomplete one was a loud error (sc-8911). `SCENEWORKS_SEEDVR2_DIR`
/// was the **video** upscaler's and was a **staging destination** — the pre-sc-17632 code created
/// that directory and downloaded the DiT + VAE *into* it, so an empty one was the normal state
/// before first use. Each key was completely INERT on the other lane.
///
/// Collapsing the two lanes onto one resolver (sc-17632) means **both keys are now read on both
/// lanes**, and there is nothing left to stage into — every candidate here is resolve-only. The
/// consequence a reader needs to know: an export that used to affect only video upscaling now
/// influences image upscaling too, and vice versa.
///
/// # Why the strictness differs
///
/// Because the widening is exactly where a hard error would do new damage. Keeping
/// `SCENEWORKS_SEEDVR2_DIR` strict would mean a stale developer export — legally empty under its
/// old meaning — could make a correctly installed model unreachable on a lane that export never
/// touched. So it warns and falls through, while `SCENEWORKS_SEEDVR2_CHECKPOINT` keeps sc-8911's
/// hard failure: it names a checkpoint, so incomplete means the operator got it wrong, and the
/// error says which files are missing and that unsetting it uses the installed copy.
///
/// The residual, stated rather than hidden: an incomplete `SCENEWORKS_SEEDVR2_CHECKPOINT` now fails
/// the **video** lane too, which it did not before. That is sc-8911's deliberate rule reaching a
/// lane that loads the same model from the same repo — not a new rule — and it is loud and
/// self-describing when it fires.
const SEEDVR2_DIR_PINS: &[(&str, SeedVr2Pin)] = &[
    ("SCENEWORKS_SEEDVR2_CHECKPOINT", SeedVr2Pin::NamedCheckpoint),
    ("SCENEWORKS_SEEDVR2_DIR", SeedVr2Pin::StagingDir),
];

/// Pre-migration checkpoint roots under `<data_dir>`, read-only (AC10 of sc-17598).
///
/// Before sc-17632 the two SeedVR2 lanes each fetched the SAME ~7.3 GB repo into its OWN cache
/// subtree — the image upscaler into `cache/upscale/seedvr2/`, the video upscaler into
/// `cache/seedvr2-mlx/` — so an install that used both engines paid for the checkpoint twice, in a
/// tree the Models screen can neither size nor delete. Both are read here so an existing install of
/// EITHER lane satisfies BOTH and the upgrade re-downloads nothing. Nothing WRITES to them any
/// more, so they only drain; reclaiming them is tracked on sc-17636 (S11).
const SEEDVR2_LEGACY_DIRS: &[&str] = &["cache/upscale/seedvr2", "cache/seedvr2-mlx"];

/// Round up to the nearest multiple of 16 (the SeedVR2 VAE /8 · patch /2 constraint the registry
/// validates), floored at 16. `factor × src` is usually already a multiple of 16; odd sizes round.
fn round_to_16(v: u32) -> u32 {
    (v.div_ceil(16)).max(1) * 16
}

/// Resolve the raw SeedVR2 checkpoint dir — the dir holding the canonical DiT + VAE filenames the
/// engine loads — **cache-only** (sc-17632, epic 17625). Order mirrors [`resolve_onnx`]:
///
/// 1. the explicit dir pins [`SEEDVR2_DIR_PINS`];
/// 2. the **HF cache**, where the `seedvr2_upscaler` Model Manager install puts it — the pinned
///    `snapshots/<sha>/` of [`SEEDVR2_REPO`] at [`SEEDVR2_REVISION`];
/// 3. the legacy [`SEEDVR2_LEGACY_DIRS`] copies, read-only.
///
/// Both files must be present **from the same root** — a torn pair is not a resolution, exactly as
/// in [`crate::person_segment_sam3_common::resolve_segmenter_weights`].
///
/// There is no download half. This used to fetch ~7.3 GB mid-render via `ensure_hf_cached_file`,
/// and the `video_upscale` lane fetched the identical repo again into a second destination. Both
/// lanes now call THIS function, so the checkpoint is installed once, into the HF cache, and a miss
/// is an actionable install error rather than a surprise 7.3 GB transfer inside a render.
///
/// # No rename, and nothing may canonicalize this path
///
/// The engine consumes the returned **directory** (`WeightsSource::Dir` → `Seedvr2Pipeline::load`),
/// and an HF snapshot dir holds relative SYMLINKS into extensionless blobs. The symlink names keep
/// their `.safetensors` extension, and the safetensors loader dispatches on the extension, so this
/// works only as long as nothing calls `canonicalize()` on the path (see the mlx-rs
/// extension-dispatch note). Do not add one. The deleted pre-migration code copied each file to a
/// "canonical" name under `cache/`; that rename was already a no-op — upstream's filenames ARE the
/// canonical ones — and its only live branch was a manifest override that no SceneWorks surface
/// could populate.
pub(crate) fn resolve_seedvr2_checkpoint_dir(settings: &Settings) -> WorkerResult<Option<PathBuf>> {
    let pair_in = |dir: PathBuf| -> Option<PathBuf> {
        (dir.join(SEEDVR2_DIT_FILE).exists() && dir.join(SEEDVR2_VAE_FILE).exists()).then_some(dir)
    };
    // An operator dir pin wins over anything installed. A set-but-incomplete one is either a loud
    // error or a warned fall-through depending on which key carried it — see `SEEDVR2_DIR_PINS`.
    for (key, kind) in SEEDVR2_DIR_PINS {
        if let Some(dir) = resolve_seedvr2_dir_pin(key, *kind, std::env::var_os(key))? {
            return Ok(Some(dir));
        }
    }
    // The installed location: whatever the `seedvr2_upscaler` Model Manager entry cached. Ask for
    // ONE file, take its parent — the pinned `snapshots/<sha>/` dir the engine is handed — then
    // require the other beside it, so the pair is whole PER ROOT exactly as in the legacy loop
    // below. Deriving the dir from a resolved file rather than rebuilding the cache path keeps the
    // `is_pinned_hf_revision` branch decision in one place; `.parent()` is lexical, and nothing on
    // this path may `canonicalize` (see above).
    if let Some(dit) = crate::downloads::resolve_hf_component_file(
        settings,
        SEEDVR2_REPO,
        SEEDVR2_REVISION,
        SEEDVR2_DIT_FILE,
    ) {
        if let Some(dir) = dit.parent().map(Path::to_path_buf).and_then(pair_in) {
            return Ok(Some(dir));
        }
    }
    // Legacy pre-migration roots, read-only (AC10). Whole-pair per root, so a half-populated legacy
    // dir falls through to the next candidate instead of handing the engine a torn checkpoint.
    for sub in SEEDVR2_LEGACY_DIRS {
        if let Some(dir) = pair_in(settings.data_dir.join(sub)) {
            return Ok(Some(dir));
        }
    }
    Ok(None)
}

/// The SeedVR2 checkpoint dir, or an actionable install error (sc-17632 / S10, sc-17635).
///
/// Taking `&Settings` and **no `DownloadContext`** is the enforcement, not an aesthetic choice:
/// neither SeedVR2 lane can reach the network any more, by construction rather than by convention
/// (epic 17625).
pub(crate) fn require_seedvr2_checkpoint_dir(settings: &Settings) -> WorkerResult<PathBuf> {
    resolve_seedvr2_checkpoint_dir(settings)?.ok_or_else(|| {
        WorkerError::InvalidPayload(format!(
            "The SeedVR2 upscaler is not installed. Install \"SeedVR2 Upscaler\" from the Model \
             Manager, or point SCENEWORKS_SEEDVR2_CHECKPOINT at a local {SEEDVR2_REPO} checkpoint \
             dir."
        ))
    })
}

/// Run a SeedVR2 image upscale: the LR `source` (native resolution) → a `round_to_16(factor×)`
/// super-resolved RGB image. Goes through the shared single-resident generator cache
/// (`with_cached_generator`) so loading SeedVR2 evicts any cached image-gen engine (the engine's
/// image path has no spatial tiling — keeping one resident model bounds peak memory). `softness`
/// (0..1) is the optional `--softness` pre-blur; `seed` makes the generative result reproducible.
async fn run_seedvr2_upscale(
    dir: PathBuf,
    source: RgbImage,
    factor: u8,
    softness: f32,
    seed: u64,
    cancel: CancelFlag,
) -> WorkerResult<(RgbImage, gen_core::generator::ExecutionIdentity)> {
    let (src_w, src_h) = (source.width(), source.height());
    let target_w = round_to_16(src_w.saturating_mul(u32::from(factor)));
    let target_h = round_to_16(src_h.saturating_mul(u32::from(factor)));
    validate_upscale_target_dimensions(target_w, target_h)?;
    // SeedVR2 hard-caps each output side at 4096 (engine `max_size`); pre-validate so an oversized
    // target surfaces a clear, actionable message instead of a raw engine failure (sc-8228).
    if target_w > SEEDVR2_MAX_OUTPUT_DIMENSION || target_h > SEEDVR2_MAX_OUTPUT_DIMENSION {
        return Err(WorkerError::InvalidPayload(format!(
            "SeedVR2 supports up to {SEEDVR2_MAX_OUTPUT_DIMENSION}px per side; a {factor}× upscale of \
             {src_w}x{src_h} would be {target_w}x{target_h}. Use a smaller factor or source image, or \
             pick the Real-ESRGAN upscaler for larger targets."
        )));
    }
    let image = GenImage {
        width: src_w,
        height: src_h,
        pixels: source.as_raw().clone(),
    };

    with_cached_generator(
        "seedvr2",
        LoadSpec::new(WeightsSource::Dir(dir)),
        "SeedVR2 engine load",
        move |generator| {
            let mut request = GenerationRequest {
                width: target_w,
                height: target_h,
                count: 1,
                seed: Some(seed),
                conditioning: vec![Conditioning::Reference {
                    image,
                    strength: None,
                }],
                cancel: cancel.clone(),
                ..Default::default()
            };
            request.extensions.seedvr2_mut().softness = Some(softness);
            let completed = generator
                .generate_with_execution_report(&request, &mut |_progress| {})
                .map_err(|error| match error {
                    gen_core::Error::Canceled => WorkerError::Canceled(error.to_string()),
                    other => crate::generation_error("SeedVR2 upscale failed", other),
                })?;
            let image = match completed.generation.output {
                Some(GenerationOutput::Images(mut images)) if images.len() == 1 => images.remove(0),
                Some(GenerationOutput::Images(_)) => {
                    return Err(WorkerError::Engine("SeedVR2 produced no image".to_owned()))
                }
                other => {
                    return Err(WorkerError::Engine(format!(
                        "SeedVR2 returned non-image output: {other:?}"
                    )))
                }
            };
            let rgb =
                RgbImage::from_raw(image.width, image.height, image.pixels).ok_or_else(|| {
                    WorkerError::Engine("SeedVR2 image buffer size mismatch".to_owned())
                })?;
            Ok((rgb, completed.execution))
        },
    )
    .await
}

pub(crate) fn real_esrgan_execution_unavailable() -> gen_core::generator::ExecutionIdentity {
    gen_core::generator::ExecutionIdentity::unavailable(
        gen_core::generator::ExecutionUnavailable {
            code: "real_esrgan_onnx_execution_unavailable".into(),
            detail: "Real-ESRGAN runs through the ONNX Runtime session without a completed provider execution identity".into(),
            missing_facts: vec!["onnx_execution_recipe".into(), "deterministic_runtime_scope".into()],
        },
    )
}

/// Upscale one in-memory RGB image with the selected engine, returning the upscaled image.
/// Shared by the standalone `image_upscale` job and the Image Studio inline "Upscale" toggle
/// (sc-8091): Real-ESRGAN runs via the cached `ort` session on a blocking thread; SeedVR2 runs
/// in-process through the registry generator. `manifest_entry` may be `Value::Null` (the inline
/// path carries the *generation* model's manifest, not an upscaler one) — the Real-ESRGAN resolver
/// then falls back to the default HF repo. `engine_id` is the canonical id (`seedvr2`, else
/// Real-ESRGAN); the caller normalises before passing it in.
///
/// Takes no `reqwest::Client`: since sc-17633 (Real-ESRGAN) and sc-17632 (SeedVR2) both weight
/// resolvers are cache-only, so this whole lane is unable to reach the network (epic 17625).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn upscale_image_in_memory(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    manifest_entry: &Value,
    engine_id: &str,
    factor: u8,
    softness: f32,
    seed: u64,
    source: RgbImage,
    cancel: &CancelFlag,
) -> WorkerResult<(RgbImage, gen_core::generator::ExecutionIdentity)> {
    // Both branches run their long compute under `run_upscale_with_heartbeat` so the worker keeps
    // emitting `Busy` heartbeats (every 5-15s) during model load + diffusion. Without it, an inline
    // SeedVR2 upscale (model load + one-step diffusion, easily > the API's 90s worker-timeout) goes
    // silent and the stale-sweep marks the in-flight image-generate job `interrupted` mid-flight —
    // then the worker's terminal post is rejected (409) and the job looks stuck (sc-8186). The
    // standalone `image_upscale` job already wraps the same compute this way.
    match engine_id {
        "seedvr2" => {
            let dir = require_seedvr2_checkpoint_dir(settings)?;
            let task_cancel = cancel.clone();
            run_upscale_with_heartbeat(
                api,
                settings,
                &job.id,
                cancel.clone(),
                crate::load_progress::spawn(async move {
                    run_seedvr2_upscale(dir, source, factor, softness, seed, task_cancel).await
                }),
            )
            .await
        }
        _ => {
            let onnx = resolve_onnx(settings, factor, manifest_entry)?;
            let task_cancel = cancel.clone();
            // This in-memory path feeds inline generation and does not build a device-reporting
            // result, so the session device is discarded here (surfaced on the standalone
            // `image_upscale` job's rawAdapterSettings instead, sc-8923).
            let (out, _device) = run_upscale_with_heartbeat(
                api,
                settings,
                &job.id,
                cancel.clone(),
                crate::load_progress::spawn_blocking(move || {
                    upscale_blocking(onnx, factor, source, task_cancel)
                }),
            )
            .await?;
            Ok((out, real_esrgan_execution_unavailable()))
        }
    }
}

/// Upscale keepalive driven through the shared `StreamSupervisor`-backed single-shot adapter
/// (`SW-7062` / `SW-7063` / `LANE-4`). Preserves the intermediate `"Canceling image upscale."`
/// acknowledgement on first cancel observation and posts terminal `Canceled` via idempotent
/// redelivery after the producer joins.
async fn run_upscale_with_heartbeat<R>(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    cancel: CancelFlag,
    task: tokio::task::JoinHandle<WorkerResult<R>>,
) -> WorkerResult<R>
where
    R: Send + 'static,
{
    let config = crate::generation_lane::consumer::SingleShotSupervisionConfig::new(
        "upscale task",
        CANCEL_MESSAGE,
        "upscale task produced no output",
        crate::generation_lane::WatchdogPolicy::for_settings(settings),
    )
    .with_cancel(cancel)
    .with_cancelling_progress(progress_payload(
        JobStatus::Running,
        ProgressStage::Running,
        0.45,
        "Canceling image upscale.",
        None,
        None,
        None,
    ));
    crate::generation_lane::consumer::supervise_single_shot_task(
        api, settings, job_id, config, task,
    )
    .await
}

// ---------------------------------------------------------------------------
// job handler
// ---------------------------------------------------------------------------

/// Resolve the requested image-upscale factor, rejecting anything other than the two supported
/// scales (2x/4x — the only `real_esrgan_x{factor}.onnx` exports and SeedVR2 targets). Mirrors the
/// video path's [`resolve_video_upscale_factor`](crate::video_jobs) (F-118 / sc-8920): an
/// unsupported factor now fails loudly instead of being silently coerced to 2x, which produced a
/// quietly-different output at a different resolution.
fn resolve_image_upscale_factor(factor: u64) -> WorkerResult<u8> {
    sceneworks_core::contracts::image_upscale_factor(factor).map_err(WorkerError::InvalidPayload)
}

pub(crate) async fn run_image_upscale_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<()> {
    // SW-6132: the job's lossy attention opt-in (SeedVR2 / Iris), refused by name for an engine
    // without candle attention, before either engine path loads.
    crate::inference_runtime::apply_standalone_lossy_attention(job)?;
    // Iris restoration (sc-25683) is its own sized-by-scale engine with its own job body; every
    // other engine keeps the path below unchanged.
    let requested_engine = job
        .payload
        .get("engine")
        .and_then(Value::as_str)
        .unwrap_or("real-esrgan");
    if sceneworks_core::image_restoration::is_iris_engine(requested_engine) {
        return run_iris_restore_job_using(
            api,
            settings,
            job,
            crate::iris_restore::registry_transform_loader,
        )
        .await;
    }
    if sceneworks_core::kandinsky_imagesr::is_kandinsky_imagesr_engine(requested_engine) {
        return run_kandinsky_imagesr_job_using(
            api,
            settings,
            job,
            crate::iris_restore::registry_transform_loader,
        )
        .await;
    }
    // `scale` / `inputSizing` / `colorFix` are Iris controls, and `creativity` / `oneStepT` /
    // `overlap` / `tileBatchSize` are Kandinsky ImageSR controls; other engines refuse them by name
    // rather than ignoring them.
    sceneworks_core::image_restoration::reject_iris_only_keys(&job.payload, requested_engine)
        .map_err(WorkerError::InvalidPayload)?;
    sceneworks_core::kandinsky_imagesr::reject_kandinsky_only_keys(&job.payload, requested_engine)
        .map_err(WorkerError::InvalidPayload)?;
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.12,
            "Loading source image.",
            None,
            None,
            None,
        ),
    )
    .await?;

    let payload = &job.payload;
    let source_asset_id = payload
        .get("sourceAssetId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            WorkerError::InvalidPayload("Upscale jobs require a source image asset.".to_owned())
        })?
        .to_owned();
    // Reject an unsupported factor early rather than silently coercing it to 2x (F-118 / sc-8920,
    // mirroring the video path). A missing factor still defaults to 2x.
    let factor: u8 =
        resolve_image_upscale_factor(payload.get("factor").and_then(Value::as_u64).unwrap_or(2))?;
    let engine = crate::payload::trimmed_string(payload.get("engine"))
        .unwrap_or("real-esrgan")
        .to_lowercase();
    // Canonical engine id. The Rust upscaler serves Real-ESRGAN (`ort`: CoreML on Mac / CUDA off-Mac,
    // sc-3489 / sc-5499) and SeedVR2 (native MLX / candle). `aura-sr` was dropped on Mac (sc-3668) and
    // as an offered engine off-Mac (sc-5499). The routing oracle (`upscale_job_is_mlx_eligible` /
    // `upscale_job_is_candle_eligible`) already refuses anything else, so this match is a defensive guard.
    let engine_id = match engine.as_str() {
        "real-esrgan" | "realesrgan" | "real_esrgan" => "real-esrgan",
        "seedvr2" => "seedvr2",
        other => {
            return Err(WorkerError::InvalidPayload(format!(
                "This upscaler supports engine=real-esrgan or engine=seedvr2 (got {other}); aura-sr is dropped (sc-3668 / sc-5499)."
            )));
        }
    };
    let backend = crate::backend_label(&settings.gpu_id);
    let engine_class = if engine_id == "seedvr2" {
        crate::generation_lane::modality_resolvers::UpscaleEngineClass::SeedVr2Image
    } else {
        crate::generation_lane::modality_resolvers::UpscaleEngineClass::RealEsrgan
    };
    let lane_plan = crate::generation_lane::GenerationLane::plan(
        &job.id,
        job.job_type.clone(),
        engine_id,
        &crate::generation_lane::modality_resolvers::UpscaleRouteResolutionInput {
            model_id: engine_id.to_owned(),
            backend: backend.to_owned(),
            engine_class,
        },
        &crate::generation_lane::modality_resolvers::DataDrivenUpscaleRouteResolver::for_runtime(),
        crate::generation_lane::WatchdogPolicy::for_settings(settings),
    )?;
    // SeedVR2-only knobs (ignored by Real-ESRGAN): the `--softness` pre-blur (0..1) and a seed for
    // reproducible generative output. Both default to 0 and are read leniently from the payload.
    let softness = payload
        .get("softness")
        .and_then(Value::as_f64)
        .map(|v| v.clamp(0.0, 1.0) as f32)
        .unwrap_or(0.0);
    let seed = payload.get("seed").and_then(Value::as_u64).unwrap_or(0);
    let manifest_entry = payload
        .get("modelManifestEntry")
        .cloned()
        .unwrap_or(Value::Null);

    // resolve the source asset against its originating project
    let project_id = payload
        .get("projectId")
        .and_then(Value::as_str)
        .or(job.project_id.as_deref())
        .ok_or_else(|| WorkerError::InvalidPayload("Upscale jobs require a projectId.".to_owned()))?
        .to_owned();
    let store = ProjectStore::new(settings.data_dir.clone(), "worker");
    let project = store
        .get_project(&project_id)
        .map_err(|e| WorkerError::InvalidPayload(format!("project not found: {e}")))?;
    let project_path = PathBuf::from(project.path);
    let source = resolve_asset_media(&store, &project_id, &source_asset_id, &project_path)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "Source image asset not found or missing: {source_asset_id}."
            ))
        })?;
    let source_path = source.path;
    let source_display = source.display_name;

    // Decode the source off the async runtime thread (sc-8909 / F-107): the full read + decode is
    // blocking and would otherwise stall the heartbeat before the upscale even starts.
    // The source may carry native transparency (sc-24111). Neither upscale engine can be handed a
    // fourth channel — Real-ESRGAN's ONNX export is `(1, 3, H, W)` and SeedVR2 returns three — so
    // the alpha plane is split off here and re-attached at the write, resampled to the upscaled
    // geometry. `None` for an opaque source, which leaves that lane exactly as it was.
    let (source_image, source_alpha) = {
        let source_path = source_path.clone();
        crate::load_progress::spawn_blocking(move || {
            crate::image_decode::decode_image_any(&source_path)
                .map_err(|e| {
                    WorkerError::InvalidPayload(format!("Source image could not be loaded: {e}"))
                })
                .map(|decoded| crate::image_jobs::split_alpha(&decoded))
        })
        .await
        .map_err(|e| task_join_error("upscale source decode task", e))??
    };
    let (src_w, src_h) = (source_image.width(), source_image.height());

    // Real-ESRGAN reports its actual `ort` execution device (coreml/cuda/cpu) for observability;
    // SeedVR2 is a generative pass with no such session, so it reports `None` (sc-8923).
    let (upscaled, esrgan_device, execution_report): (
        RgbImage,
        Option<&'static str>,
        gen_core::generator::ExecutionIdentity,
    ) = if engine_id == "seedvr2" {
        update_job(
            api,
            &job.id,
            progress_payload(
                JobStatus::Running,
                ProgressStage::Downloading,
                0.25,
                crate::load_progress::PREPARING_MODEL,
                None,
                None,
                None,
            ),
        )
        .await?;
        let dir = require_seedvr2_checkpoint_dir(settings)?;

        update_job(
            api,
            &job.id,
            progress_payload(
                JobStatus::Running,
                ProgressStage::Running,
                0.45,
                &format!("Upscaling {factor}x with SeedVR2."),
                None,
                None,
                None,
            ),
        )
        .await?;
        let cancel = CancelFlag::new();
        // Move `source_image` into the future — the `else` branch already consumes it and it's
        // unused after this `if`, so the clone (a full RGB buffer copy) was needless (sc-8927).
        let (out, execution) = run_upscale_with_heartbeat(
            api,
            settings,
            &job.id,
            cancel.clone(),
            crate::load_progress::spawn(async move {
                run_seedvr2_upscale(dir, source_image, factor, softness, seed, cancel).await
            }),
        )
        .await?;
        (out, None, execution)
    } else {
        // Real-ESRGAN via `ort` — the CoreML EP on macOS (sc-3489), the CUDA EP off-Mac on the
        // candle GPU-worker lane (sc-5499), both with a CPU fallback. The routing oracle
        // (`upscale_job_is_candle_eligible` / `upscale_job_is_mlx_eligible`) admits Real-ESRGAN on
        // both lanes; `engine=aura-sr` is refused before reaching here (defensive `engine_id` guard
        // above) and remains queued.
        update_job(
            api,
            &job.id,
            progress_payload(
                JobStatus::Running,
                ProgressStage::Downloading,
                0.25,
                crate::load_progress::PREPARING_MODEL,
                None,
                None,
                None,
            ),
        )
        .await?;
        let onnx_path = resolve_onnx(settings, factor, &manifest_entry)?;

        update_job(
            api,
            &job.id,
            progress_payload(
                JobStatus::Running,
                ProgressStage::Running,
                0.45,
                &format!("Upscaling {factor}x with Real-ESRGAN."),
                None,
                None,
                None,
            ),
        )
        .await?;
        let cancel = CancelFlag::new();
        let (out, device) = run_upscale_with_heartbeat(
            api,
            settings,
            &job.id,
            cancel.clone(),
            crate::load_progress::spawn_blocking(move || {
                upscale_blocking(onnx_path, factor, source_image, cancel)
            }),
        )
        .await?;
        (out, Some(device), real_esrgan_execution_unavailable())
    };
    let (out_w, out_h) = (upscaled.width(), upscaled.height());

    let source_name = payload
        .get("displayName")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or(source_display)
        .unwrap_or_else(|| "Image".to_owned());
    let mut upscale_settings = json!({
        "enabled": true,
        "engine": engine_id,
        "factor": factor,
        "sourceWidth": src_w,
        "sourceHeight": src_h,
        "width": out_w,
        "height": out_h,
    });
    if engine_id == "seedvr2" {
        // SeedVR2 is a generative one-step upscaler: record the detail/softness knob and the seed so
        // the result is reproducible + the UI can surface what produced it.
        upscale_settings["softness"] = json!(softness);
        upscale_settings["seed"] = json!(seed);
    }
    if let Some(device) = esrgan_device {
        // Report the Real-ESRGAN `ort` session's actual execution device (coreml/cuda/cpu) so an
        // upscale result reveals whether the hardware EP ran or it fell back to CPU (sc-8923).
        upscale_settings["device"] = json!(device);
    }
    // The sanitized workflow this PNG carries (epic 15945, sc-15948). This is a DISTINCT job with
    // its own payload, so — per the story's rule for a derived pass — the envelope describes THIS
    // pass and inherits nothing from whatever generated the source image. `engine_id` and `factor`
    // are the APPLIED values (canonicalized and validated above), not the requested ones, and
    // `softness` only travels for the engine that has the knob.
    let workflow = crate::image_jobs::workflow_source(settings, &job.payload).and_then(|payload| {
        crate::image_jobs::standalone_upscale_workflow_share(
            &payload,
            engine_id,
            factor,
            (engine_id == "seedvr2").then_some(softness),
            seed as i64,
            src_w,
            src_h,
        )
    });
    // Re-attach the plane the engine could not see. `write_single_child_asset` keys its encode on
    // the variant it is handed, so an RGBA source lands as an RGBA PNG with its workflow chunk.
    let written = match crate::image_jobs::reattach_alpha(upscaled, source_alpha.as_ref()) {
        crate::image_jobs::GeneratedPixels::Rgb(rgb) => image::DynamicImage::ImageRgb8(rgb),
        crate::image_jobs::GeneratedPixels::Rgba(rgba) => image::DynamicImage::ImageRgba8(rgba),
    };
    // SW-7062 (LANE-4 / M11): stage the upscaled PNG privately under
    // `.staging/attempts/<job_id>/<attempt_id>/` and publish via `StagedAssetAttemptPublisher`.
    let attempt_stager = crate::generation_lane::staging::shared_stager(
        crate::generation_lane::staging::AttemptOutputStager::for_active_attempt(
            project_path.clone(),
            &job.id,
            &settings.worker_id,
        ),
    );
    let result = write_single_child_asset(
        &project_path,
        written,
        SingleChildAssetSpec {
            filename_stem: &format!("upscaled_x{factor}"),
            mode: "image_upscale",
            model: engine_id,
            adapter: engine_id,
            encode_label: "upscale encode task",
            workflow,
            stager: Some(&attempt_stager),
        },
        |write| {
            json!({
                "assetId": write.asset_id,
                "mediaPath": write.media_path,
                "mimeType": "image/png",
                "type": "image",
                "width": out_w,
                "height": out_h,
                "normalizedWidth": out_w,
                "normalizedHeight": out_h,
                "count": 1,
                "seed": seed,
                "displayName": format!("{source_name} ({factor}x upscaled)"),
                "createdAt": write.created_at,
                "mode": "image_upscale",
                "model": engine_id,
                "adapter": engine_id,
                "prompt": "",
                "negativePrompt": "",
                "loras": [],
                "stylePreset": "",
                "sourceAssetId": source_asset_id,
                "workerExecutionReport": execution_report,
                "rawAdapterSettings": crate::inference_runtime::with_attention_execution(
                    json!({ "upscale": upscale_settings }),
                ),
                "parents": [source_asset_id],
                "extra": {
                    "isUpscaled": true,
                    "upscaledFromAssetId": source_asset_id,
                    "factor": factor,
                    "engine": engine_id,
                },
            })
        },
    )
    .await?;
    let asset_writes = result
        .get("assetWrites")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut publisher = crate::generation_lane::video_adapter::StagedAssetAttemptPublisher::new(
        api,
        &job.id,
        None,
        CANCEL_MESSAGE,
        Some(result),
        Some(attempt_stager),
    );
    crate::generation_lane::video_adapter::commit_staged_generation_outcome(
        lane_plan,
        "Image upscale complete.".to_owned(),
        asset_writes,
        vec![crate::generation_lane::TypedGenerationOutput::Images {
            count: 1,
            width: out_w,
            height: out_h,
        }],
        &mut publisher,
    )
    .await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Iris-3B restoration (sc-25683): the `iris` engine of the standalone image_upscale job and of the
// Image Studio inline post-processing pass. See `crate::iris_restore` for the plan / install /
// admission halves; this is the job wiring both surfaces share.
// ---------------------------------------------------------------------------

const IRIS_CANCEL_MESSAGE: &str = "Iris restoration canceled by user.";

/// Resolve the install, plan the request against the INSTALLED export's geometry, admit it, then run
/// it through the cached transform while forwarding per-tile progress (built by `progress_for`) and
/// keeping the heartbeat + cancel poll alive. Shared by the standalone job and the inline pass, so
/// both refuse, plan and progress identically. Returns no image on cancel or refusal.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn restore_with_progress(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    loader: crate::iris_restore::TransformLoader,
    source: RgbImage,
    params: sceneworks_core::image_restoration::IrisRestoreParams,
    trained_model: Option<String>,
    progress_for: impl Fn(u32, u32) -> sceneworks_core::contracts::ProgressRequest + Send + 'static,
) -> WorkerResult<crate::iris_restore::RestoreOutcome> {
    use crate::iris_restore::{
        admission_with_minimum, live_total_gb, plan_restore, resolve_restore_export_dir,
        restore_image_using, RestoreLane,
    };
    // A trained restoration model (sc-25688) replaces the release export; its task is checked and
    // it plans with its own export geometry.
    let (export_dir, resources) = match trained_model.as_deref() {
        Some(model) => {
            let dir = crate::iris_task_training::trained_task_export_dir(
                &settings.data_dir,
                model,
                gen_core_iris::IrisTask::Restoration,
            )
            .map_err(|detail| WorkerError::InvalidPayload(format!("Iris restoration: {detail}")))?;
            let resources = gen_core_iris::restoration::RestorationResources::from_dir(
                &dir,
                sceneworks_core::image_restoration::IRIS_RESTORE_MODEL_ID,
            )
            .map_err(|error| {
                crate::provider_error(error, |error| {
                    WorkerError::InvalidPayload(format!("Iris restoration: {error}"))
                })
            })?;
            (dir, resources)
        }
        None => resolve_restore_export_dir(settings)?,
    };
    let geometry = resources.settings.geometry(resources.config());
    let plan = plan_restore(source.width(), source.height(), &params, geometry)
        .map_err(WorkerError::InvalidPayload)?;
    let restore_lane = RestoreLane::this_build();
    let restore_backend = match restore_lane {
        RestoreLane::Mlx => "mlx",
        RestoreLane::Candle => "candle",
    };
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        "iris_3b_restore",
        &JsonObject::new(),
        restore_backend,
        "fp16",
        plan.padded.width,
        plan.padded.height,
        1,
        0,
        0,
        "image_upscale",
        false,
    );
    if let Some(warning) = admission_with_minimum(
        restore_lane,
        &plan,
        live_total_gb(settings).await,
        cell_minimum.as_ref(),
        None,
    )? {
        crate::progress::report_memory_warning(api, settings, job_id, &warning).await;
    }

    // Per-tile progress streams directly through the shared `StreamSupervisor`-backed consumer
    // (`SW-7062` / `LANE-4`). Every tile progress reply inspects `snapshot.cancel_requested` so a
    // user cancel stops the restore before the next tile without a separate detached forwarder task.
    struct IrisTileSink<'a, F> {
        api: &'a ApiClient,
        job_id: &'a str,
        cancel: CancelFlag,
        progress_for: F,
    }

    impl<F> crate::generation_lane::OutputSink for IrisTileSink<'_, F>
    where
        F: Fn(u32, u32) -> sceneworks_core::contracts::ProgressRequest + Send,
    {
        fn on_progress(
            &mut self,
            update: crate::generation_lane::ProgressUpdate,
        ) -> crate::generation_lane::BoxFuture<'_, WorkerResult<()>> {
            Box::pin(async move {
                // `StageProgress` encodes `(current, total)` inside `update.message` as `"current/total"`
                // when forwarded from `restore_image_using` so `progress_for` builds the exact payload.
                let payload = if let Some((c, t)) = update
                    .message
                    .split_once('/')
                    .and_then(|(c, t)| Some((c.parse::<u32>().ok()?, t.parse::<u32>().ok()?)))
                {
                    (self.progress_for)(c, t)
                } else {
                    progress_payload(
                        update.status,
                        update.stage,
                        update.progress,
                        &update.message,
                        None,
                        None,
                        None,
                    )
                };
                // A failed progress post must not abort the restore; heartbeat owns liveness.
                if let Ok(snapshot) = update_job(self.api, self.job_id, payload).await {
                    if snapshot.cancel_requested {
                        self.cancel.cancel();
                    }
                }
                Ok(())
            })
        }

        fn stage_output(
            &mut self,
            _input: crate::generation_lane::StagedOutputInput,
        ) -> crate::generation_lane::BoxFuture<
            '_,
            WorkerResult<crate::generation_lane::StagedOutputArtifact>,
        > {
            Box::pin(async {
                Err(WorkerError::InvalidPayload(
                    "Iris restore tile sink does not stage inline outputs".to_owned(),
                ))
            })
        }

        fn on_cancel_detected(&mut self) -> crate::generation_lane::BoxFuture<'_, ()> {
            Box::pin(async move {
                let _ = crate::progress::update_job_cancelling(
                    self.api,
                    self.job_id,
                    progress_payload(
                        JobStatus::Running,
                        ProgressStage::Running,
                        0.45,
                        "Canceling Iris restoration after the current tile.",
                        None,
                        None,
                        None,
                    ),
                )
                .await;
            })
        }

        fn on_canceled(
            &mut self,
            message: &str,
        ) -> crate::generation_lane::BoxFuture<'_, WorkerResult<()>> {
            let message = message.to_owned();
            Box::pin(async move {
                crate::progress::update_job_terminal_with_redelivery(
                    self.api,
                    self.job_id,
                    progress_payload(
                        JobStatus::Canceled,
                        ProgressStage::Canceled,
                        1.0,
                        &message,
                        None,
                        None,
                        None,
                    ),
                )
                .await?;
                Ok(())
            })
        }

        fn asset_writes(&self) -> &[Value] {
            &[]
        }
    }

    let (tile_tx, tile_rx) =
        tokio::sync::mpsc::channel::<crate::generation_lane::consumer::StreamEvent>(256);
    let cancel = CancelFlag::new();
    let task_cancel = cancel.clone();
    let observed_cancel = cancel.clone();
    let outcome_slot: std::sync::Arc<Mutex<Option<crate::iris_restore::RestoreOutcome>>> =
        std::sync::Arc::new(Mutex::new(None));
    let slot_for_task = outcome_slot.clone();
    let producer = crate::load_progress::spawn(async move {
        let result = restore_image_using(
            loader,
            export_dir,
            plan,
            source,
            params,
            task_cancel,
            move |current, total| {
                let _ = tile_tx.try_send(
                    crate::generation_lane::consumer::StreamEvent::StageProgress {
                        index: 0,
                        status: JobStatus::Running,
                        stage: ProgressStage::Running,
                        progress: 0.3 + 0.6 * f64::from(current) / f64::from(total.max(1)),
                        message: format!("{current}/{total}"),
                    },
                );
            },
        )
        .await?;
        *slot_for_task
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(result);
        Ok(())
    });
    let config = crate::generation_lane::consumer::StreamConsumerConfig::for_lane(
        1,
        crate::generation_lane::WatchdogPolicy::for_settings(settings),
        IRIS_CANCEL_MESSAGE,
    );
    let mut control = crate::stream_supervision::ApiStreamControl::new(api, settings, job_id);
    let mut sink = IrisTileSink {
        api,
        job_id,
        cancel: cancel.clone(),
        progress_for,
    };
    let outcome = match crate::generation_lane::consumer::consume_stream_events(
        config,
        tile_rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        crate::mlx_worker_recovery::global(),
    )
    .await?
    {
        crate::generation_lane::consumer::StreamConsumeOutcome::Canceled { message, .. } => {
            return Err(WorkerError::Canceled(message));
        }
        crate::generation_lane::consumer::StreamConsumeOutcome::Completed(_) => outcome_slot
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take()
            .ok_or_else(|| {
                WorkerError::Engine("Iris restoration task produced no output".to_owned())
            }),
    };
    // A cancel recorded by a tile progress reply after the engine's last checkpoint still means
    // the user canceled: return no image and post terminal Canceled.
    if outcome.is_ok() && observed_cancel.is_cancelled() {
        crate::progress::update_job_terminal_with_redelivery(
            api,
            job_id,
            progress_payload(
                JobStatus::Canceled,
                ProgressStage::Canceled,
                1.0,
                IRIS_CANCEL_MESSAGE,
                None,
                None,
                None,
            ),
        )
        .await?;
        return Err(WorkerError::Canceled(IRIS_CANCEL_MESSAGE.to_owned()));
    }
    outcome
}

/// The payload keys of OTHER engines that the Iris engine does not honour. A standalone Iris job
/// that names one is refused by name (E3) — `factor` in particular, because Iris sizes its output by
/// `scale` and silently ignoring a factor would return a different size than the caller asked for.
const IRIS_REFUSED_KEYS: [&str; 3] = ["factor", "softness", "seed"];

/// The standalone `image_upscale` job with `engine: "iris"` (sc-25683): restore one source asset into
/// a NEW lineage-preserving asset (the source is never touched), from the task's own installed
/// `upscaler/` export. `loader` is the transform loader seam (production:
/// [`crate::iris_restore::registry_transform_loader`]; tests inject a stub).
pub(crate) async fn run_iris_restore_job_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    loader: crate::iris_restore::TransformLoader,
) -> WorkerResult<()> {
    use sceneworks_core::image_restoration::{parse_iris_restore_params, IRIS_RESTORE_ENGINE};
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    let payload = &job.payload;
    if let Some(key) = IRIS_REFUSED_KEYS
        .iter()
        .find(|key| payload.get(**key).is_some_and(|value| !value.is_null()))
    {
        return Err(WorkerError::InvalidPayload(format!(
            "`{key}` is not a control of the Iris restoration engine (it sizes its output with \
             `scale`, and is deterministic with no softness)."
        )));
    }
    sceneworks_core::kandinsky_imagesr::reject_kandinsky_only_keys(payload, IRIS_RESTORE_ENGINE)
        .map_err(WorkerError::InvalidPayload)?;
    let params = parse_iris_restore_params(payload).map_err(WorkerError::InvalidPayload)?;
    let trained_model = sceneworks_core::image_restoration::parse_iris_restore_model(payload)
        .map_err(WorkerError::InvalidPayload)?;
    let planned_model = trained_model
        .as_deref()
        .unwrap_or(crate::iris_restore::IRIS_RESTORE_MODEL_ID);
    let backend = crate::backend_label(&settings.gpu_id);
    let lane_plan = crate::generation_lane::GenerationLane::plan(
        &job.id,
        job.job_type.clone(),
        planned_model,
        &crate::generation_lane::modality_resolvers::UpscaleRouteResolutionInput {
            model_id: planned_model.to_owned(),
            backend: backend.to_owned(),
            engine_class:
                crate::generation_lane::modality_resolvers::UpscaleEngineClass::IrisRestore,
        },
        &crate::generation_lane::modality_resolvers::DataDrivenUpscaleRouteResolver::for_runtime(),
        crate::generation_lane::WatchdogPolicy::for_settings(settings),
    )?;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.12,
            "Loading source image.",
            None,
            None,
            None,
        ),
    )
    .await?;

    let source_asset_id = payload
        .get("sourceAssetId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            WorkerError::InvalidPayload("Restoration jobs require a source image asset.".to_owned())
        })?
        .to_owned();
    let project_id = payload
        .get("projectId")
        .and_then(Value::as_str)
        .or(job.project_id.as_deref())
        .ok_or_else(|| {
            WorkerError::InvalidPayload("Restoration jobs require a projectId.".to_owned())
        })?
        .to_owned();
    let store = ProjectStore::new(settings.data_dir.clone(), "worker");
    let project = store
        .get_project(&project_id)
        .map_err(|e| WorkerError::InvalidPayload(format!("project not found: {e}")))?;
    let project_path = PathBuf::from(project.path);
    let source = resolve_asset_media(&store, &project_id, &source_asset_id, &project_path)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "Source image asset not found or missing: {source_asset_id}."
            ))
        })?;
    let source_path = source.path;
    let source_display = source.display_name;
    // Upright pixels first (upstream `exif_transpose`s before restoring), then split any alpha plane
    // off: the transform takes RGB and the plane is re-attached at the output geometry.
    let (source_image, source_alpha) = crate::load_progress::spawn_blocking(move || {
        crate::iris_restore::decode_oriented(&source_path)
            .map_err(|e| {
                WorkerError::InvalidPayload(format!("Source image could not be loaded: {e}"))
            })
            .map(|decoded| crate::image_jobs::split_alpha(&decoded))
    })
    .await
    .map_err(|e| task_join_error("restoration source decode task", e))??;

    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Running,
            ProgressStage::Running,
            0.3,
            "Restoring with Iris.",
            None,
            None,
            None,
        ),
    )
    .await?;
    let outcome = restore_with_progress(
        api,
        settings,
        &job.id,
        loader,
        source_image,
        params,
        trained_model.clone(),
        |current, total| {
            progress_payload(
                JobStatus::Running,
                ProgressStage::Running,
                0.3 + 0.6 * f64::from(current) / f64::from(total.max(1)),
                &format!("Restoring tile {current}/{total} with Iris."),
                None,
                None,
                None,
            )
        },
    )
    .await?;
    let plan = outcome.plan;
    let execution_report = outcome.execution;
    let (out_w, out_h) = (outcome.image.width(), outcome.image.height());
    let record = crate::iris_restore::applied_settings_record(&plan, trained_model.as_deref());

    let source_name = payload
        .get("displayName")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or(source_display)
        .unwrap_or_else(|| "Image".to_owned());
    let workflow = crate::image_jobs::workflow_source(settings, &job.payload).and_then(|payload| {
        crate::image_jobs::standalone_restore_workflow_share(
            &payload,
            &plan,
            trained_model.as_deref(),
        )
    });
    let written = match crate::image_jobs::reattach_alpha(outcome.image, source_alpha.as_ref()) {
        crate::image_jobs::GeneratedPixels::Rgb(rgb) => image::DynamicImage::ImageRgb8(rgb),
        crate::image_jobs::GeneratedPixels::Rgba(rgba) => image::DynamicImage::ImageRgba8(rgba),
    };
    // A trained restoration model (sc-25688) is the asset's model, like a trained depth model.
    let model = trained_model
        .as_deref()
        .unwrap_or(crate::iris_restore::IRIS_RESTORE_MODEL_ID);
    let display_name = format!(
        "{source_name} ({})",
        crate::iris_restore::display_suffix(&plan)
    );
    let plan_view = crate::iris_restore::RestorePlanView::from_plan(&plan);
    // A cancel requested after the last per-tile reply is seen by no flag; re-check the job before
    // staging so a canceled restore never writes (and then completes with) an asset.
    crate::progress::check_cancel(api, &job.id, IRIS_CANCEL_MESSAGE).await?;
    let attempt_stager = crate::generation_lane::staging::shared_stager(
        crate::generation_lane::staging::AttemptOutputStager::for_active_attempt(
            project_path.clone(),
            &job.id,
            &settings.worker_id,
        ),
    );
    let result = write_single_child_asset(
        &project_path,
        written,
        SingleChildAssetSpec {
            filename_stem: "restored_iris",
            mode: "image_upscale",
            model,
            adapter: IRIS_RESTORE_ENGINE,
            encode_label: "restoration encode task",
            workflow,
            stager: Some(&attempt_stager),
        },
        |write| {
            json!({
                "assetId": write.asset_id,
                "mediaPath": write.media_path,
                "mimeType": "image/png",
                "type": "image",
                "width": out_w,
                "height": out_h,
                "normalizedWidth": out_w,
                "normalizedHeight": out_h,
                "count": 1,
                "seed": 0,
                "displayName": display_name,
                "createdAt": write.created_at,
                "mode": "image_upscale",
                "model": model,
                "adapter": IRIS_RESTORE_ENGINE,
                "prompt": "",
                "negativePrompt": "",
                "loras": [],
                "stylePreset": "",
                "sourceAssetId": source_asset_id,
                "workerExecutionReport": execution_report,
                "rawAdapterSettings": crate::inference_runtime::with_attention_execution(
                    json!({ "upscale": record }),
                ),
                "parents": [source_asset_id],
                "extra": {
                    "isUpscaled": true,
                    "upscaledFromAssetId": source_asset_id,
                    "engine": IRIS_RESTORE_ENGINE,
                    "scale": plan.scale,
                    "restoration": plan_view,
                },
            })
        },
    )
    .await?;
    let asset_writes = result
        .get("assetWrites")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut publisher = crate::generation_lane::video_adapter::StagedAssetAttemptPublisher::new(
        api,
        &job.id,
        None,
        IRIS_CANCEL_MESSAGE,
        Some(result),
        Some(attempt_stager),
    );
    crate::generation_lane::video_adapter::commit_staged_generation_outcome(
        lane_plan,
        "Iris restoration complete.".to_owned(),
        asset_writes,
        vec![crate::generation_lane::TypedGenerationOutput::Images {
            count: 1,
            width: out_w,
            height: out_h,
        }],
        &mut publisher,
    )
    .await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Kandinsky ImageSR 2.0 (epic SW-F380 / SW-7281): the `kandinsky-imagesr` engine of the standalone
// `image_upscale` job and of the Image Studio inline post-processing pass. Uses
// `crate::kandinsky_imagesr` exclusively for install checks, checked output bounds (16384px /
// 67,108,864 px — never Real-ESRGAN's 8192 or SeedVR2's 4096), per-lane memory admission,
// resident transform caching, per-tile progress, and cooperative cancellation.
// ---------------------------------------------------------------------------

const KANDINSKY_CANCEL_MESSAGE: &str = "Kandinsky ImageSR 2.0 upscale canceled by user.";

/// Resolve the pinned local Kandinsky ImageSR 2.0 snapshot, check explicit output bounds and
/// per-lane memory admission, then run through the shared transform cache while forwarding real
/// per-tile `Progress::Step` updates and honoring cooperative `CancelFlag` cancellation.
/// Shared by both the standalone `image_upscale` job and the Image Studio inline upscale pass.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn kandinsky_upscale_with_progress(
    api: &ApiClient,
    settings: &Settings,
    job_id: &str,
    loader: crate::iris_restore::TransformLoader,
    source: RgbImage,
    factor: u8,
    params: sceneworks_core::kandinsky_imagesr::KandinskyImageSrParams,
    progress_for: impl Fn(u32, u32) -> sceneworks_core::contracts::ProgressRequest + Send + 'static,
) -> WorkerResult<crate::kandinsky_imagesr::KandinskyOutcome> {
    use crate::kandinsky_imagesr::{
        admission_with_minimum, check_output_bounds, live_total_gb, resolve_kandinsky_imagesr_dir,
        upscale_image_using, KandinskyLane, KANDINSKY_IMAGESR_DISPLAY_NAME,
        KANDINSKY_IMAGESR_MODEL_ID,
    };

    let resolved = resolve_kandinsky_imagesr_dir(settings)?;
    let out_w = source
        .width()
        .checked_mul(u32::from(factor))
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "{KANDINSKY_IMAGESR_DISPLAY_NAME}: output width overflow for {}x{} at {factor}x.",
                source.width(),
                source.height()
            ))
        })?;
    let out_h = source
        .height()
        .checked_mul(u32::from(factor))
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "{KANDINSKY_IMAGESR_DISPLAY_NAME}: output height overflow for {}x{} at {factor}x.",
                source.width(),
                source.height()
            ))
        })?;
    check_output_bounds(out_w, out_h)?;

    let lane = KandinskyLane::this_build();
    let backend = match lane {
        KandinskyLane::Mlx => "mlx",
        KandinskyLane::Candle => "candle",
    };
    let tile_size = resolved.resources.model_index.tile_size;
    let tile_batch_size = params
        .tile_batch_size
        .unwrap_or(gen_core_kandinsky_imagesr::DEFAULT_TILE_BATCH_SIZE);
    let cell_minimum = crate::admission::image::image_cell_minimum_for_manifest(
        KANDINSKY_IMAGESR_MODEL_ID,
        &JsonObject::new(),
        backend,
        "bf16",
        out_w,
        out_h,
        1,
        0,
        0,
        "image_upscale",
        false,
    );
    if let Some(warning) = admission_with_minimum(
        lane,
        out_w,
        out_h,
        tile_size,
        tile_batch_size,
        live_total_gb(settings).await,
        cell_minimum.as_ref(),
        None,
    )? {
        crate::progress::report_memory_warning(api, settings, job_id, &warning).await;
    }

    struct KandinskyTileSink<'a, F> {
        api: &'a ApiClient,
        job_id: &'a str,
        cancel: CancelFlag,
        progress_for: F,
    }

    impl<F> crate::generation_lane::OutputSink for KandinskyTileSink<'_, F>
    where
        F: Fn(u32, u32) -> sceneworks_core::contracts::ProgressRequest + Send,
    {
        fn on_progress(
            &mut self,
            update: crate::generation_lane::ProgressUpdate,
        ) -> crate::generation_lane::BoxFuture<'_, WorkerResult<()>> {
            Box::pin(async move {
                let payload = if let Some((c, t)) = update
                    .message
                    .split_once('/')
                    .and_then(|(c, t)| Some((c.parse::<u32>().ok()?, t.parse::<u32>().ok()?)))
                {
                    (self.progress_for)(c, t)
                } else {
                    progress_payload(
                        update.status,
                        update.stage,
                        update.progress,
                        &update.message,
                        None,
                        None,
                        None,
                    )
                };
                if let Ok(snapshot) = update_job(self.api, self.job_id, payload).await {
                    if snapshot.cancel_requested {
                        self.cancel.cancel();
                    }
                }
                Ok(())
            })
        }

        fn stage_output(
            &mut self,
            _input: crate::generation_lane::StagedOutputInput,
        ) -> crate::generation_lane::BoxFuture<
            '_,
            WorkerResult<crate::generation_lane::StagedOutputArtifact>,
        > {
            Box::pin(async {
                Err(WorkerError::InvalidPayload(
                    "Kandinsky ImageSR tile sink does not stage inline outputs".to_owned(),
                ))
            })
        }

        fn on_cancel_detected(&mut self) -> crate::generation_lane::BoxFuture<'_, ()> {
            Box::pin(async move {
                let _ = crate::progress::update_job_cancelling(
                    self.api,
                    self.job_id,
                    progress_payload(
                        JobStatus::Running,
                        ProgressStage::Running,
                        0.45,
                        "Canceling Kandinsky ImageSR 2.0 after the current tile.",
                        None,
                        None,
                        None,
                    ),
                )
                .await;
            })
        }

        fn on_canceled(
            &mut self,
            message: &str,
        ) -> crate::generation_lane::BoxFuture<'_, WorkerResult<()>> {
            let message = message.to_owned();
            Box::pin(async move {
                crate::progress::update_job_terminal_with_redelivery(
                    self.api,
                    self.job_id,
                    progress_payload(
                        JobStatus::Canceled,
                        ProgressStage::Canceled,
                        1.0,
                        &message,
                        None,
                        None,
                        None,
                    ),
                )
                .await?;
                Ok(())
            })
        }

        fn asset_writes(&self) -> &[Value] {
            &[]
        }
    }

    let (tile_tx, tile_rx) =
        tokio::sync::mpsc::channel::<crate::generation_lane::consumer::StreamEvent>(256);
    let cancel = CancelFlag::new();
    let task_cancel = cancel.clone();
    let observed_cancel = cancel.clone();
    let outcome_slot: std::sync::Arc<Mutex<Option<crate::kandinsky_imagesr::KandinskyOutcome>>> =
        std::sync::Arc::new(Mutex::new(None));
    let slot_for_task = outcome_slot.clone();
    let load_spec = resolved.load_spec;
    let resources = resolved.resources;
    let producer = crate::load_progress::spawn(async move {
        let result = upscale_image_using(
            loader,
            load_spec,
            &resources,
            factor,
            params,
            source,
            task_cancel,
            move |current, total| {
                let _ = tile_tx.try_send(
                    crate::generation_lane::consumer::StreamEvent::StageProgress {
                        index: 0,
                        status: JobStatus::Running,
                        stage: ProgressStage::Running,
                        progress: 0.3 + 0.6 * f64::from(current) / f64::from(total.max(1)),
                        message: format!("{current}/{total}"),
                    },
                );
            },
        )
        .await?;
        *slot_for_task
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(result);
        Ok(())
    });
    let config = crate::generation_lane::consumer::StreamConsumerConfig::for_lane(
        1,
        crate::generation_lane::WatchdogPolicy::for_settings(settings),
        KANDINSKY_CANCEL_MESSAGE,
    );
    let mut control = crate::stream_supervision::ApiStreamControl::new(api, settings, job_id);
    let mut sink = KandinskyTileSink {
        api,
        job_id,
        cancel: cancel.clone(),
        progress_for,
    };
    let outcome = match crate::generation_lane::consumer::consume_stream_events(
        config,
        tile_rx,
        cancel,
        producer,
        &mut control,
        &mut sink,
        crate::mlx_worker_recovery::global(),
    )
    .await?
    {
        crate::generation_lane::consumer::StreamConsumeOutcome::Canceled { message, .. } => {
            return Err(WorkerError::Canceled(message));
        }
        crate::generation_lane::consumer::StreamConsumeOutcome::Completed(_) => outcome_slot
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take()
            .ok_or_else(|| {
                WorkerError::Engine("Kandinsky ImageSR 2.0 task produced no output".to_owned())
            }),
    };
    if outcome.is_ok() && observed_cancel.is_cancelled() {
        crate::progress::update_job_terminal_with_redelivery(
            api,
            job_id,
            progress_payload(
                JobStatus::Canceled,
                ProgressStage::Canceled,
                1.0,
                KANDINSKY_CANCEL_MESSAGE,
                None,
                None,
                None,
            ),
        )
        .await?;
        return Err(WorkerError::Canceled(KANDINSKY_CANCEL_MESSAGE.to_owned()));
    }
    outcome
}

/// Standalone `image_upscale` job with `engine: "kandinsky-imagesr"` (`SW-7281`).
pub(crate) async fn run_kandinsky_imagesr_job_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    loader: crate::iris_restore::TransformLoader,
) -> WorkerResult<()> {
    use sceneworks_core::kandinsky_imagesr::{
        parse_kandinsky_imagesr_params, KANDINSKY_IMAGESR_ENGINE, KANDINSKY_IMAGESR_MODEL_ID,
    };

    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    let payload = &job.payload;
    if payload
        .get("softness")
        .is_some_and(|value| !value.is_null())
    {
        return Err(WorkerError::InvalidPayload(
            "`softness` is not a control of the Kandinsky ImageSR engine; use `creativity` (0..=8)."
                .to_owned(),
        ));
    }
    sceneworks_core::image_restoration::reject_iris_only_keys(payload, KANDINSKY_IMAGESR_ENGINE)
        .map_err(WorkerError::InvalidPayload)?;
    let factor =
        resolve_image_upscale_factor(payload.get("factor").and_then(Value::as_u64).unwrap_or(2))?;
    let params = parse_kandinsky_imagesr_params(payload).map_err(WorkerError::InvalidPayload)?;
    let backend = crate::backend_label(&settings.gpu_id);
    let lane_plan = crate::generation_lane::GenerationLane::plan(
        &job.id,
        job.job_type.clone(),
        KANDINSKY_IMAGESR_MODEL_ID,
        &crate::generation_lane::modality_resolvers::UpscaleRouteResolutionInput {
            model_id: KANDINSKY_IMAGESR_MODEL_ID.to_owned(),
            backend: backend.to_owned(),
            engine_class:
                crate::generation_lane::modality_resolvers::UpscaleEngineClass::KandinskyImageSr,
        },
        &crate::generation_lane::modality_resolvers::DataDrivenUpscaleRouteResolver::for_runtime(),
        crate::generation_lane::WatchdogPolicy::for_settings(settings),
    )?;

    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.12,
            "Loading source image.",
            None,
            None,
            None,
        ),
    )
    .await?;

    let source_asset_id = payload
        .get("sourceAssetId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            WorkerError::InvalidPayload("Upscale jobs require a source image asset.".to_owned())
        })?
        .to_owned();
    let project_id = payload
        .get("projectId")
        .and_then(Value::as_str)
        .or(job.project_id.as_deref())
        .ok_or_else(|| WorkerError::InvalidPayload("Upscale jobs require a projectId.".to_owned()))?
        .to_owned();
    let store = ProjectStore::new(settings.data_dir.clone(), "worker");
    let project = store
        .get_project(&project_id)
        .map_err(|e| WorkerError::InvalidPayload(format!("project not found: {e}")))?;
    let project_path = PathBuf::from(project.path);
    let source = resolve_asset_media(&store, &project_id, &source_asset_id, &project_path)
        .ok_or_else(|| {
            WorkerError::InvalidPayload(format!(
                "Source image asset not found or missing: {source_asset_id}."
            ))
        })?;
    let source_path = source.path;
    let source_display = source.display_name;

    let (source_image, source_alpha) = crate::load_progress::spawn_blocking(move || {
        crate::image_decode::decode_image_any(&source_path)
            .map_err(|e| {
                WorkerError::InvalidPayload(format!("Source image could not be loaded: {e}"))
            })
            .map(|decoded| crate::image_jobs::split_alpha(&decoded))
    })
    .await
    .map_err(|e| task_join_error("kandinsky upscale source decode task", e))??;

    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Running,
            ProgressStage::Running,
            0.3,
            &format!("Upscaling {factor}x with Kandinsky ImageSR 2.0."),
            None,
            None,
            None,
        ),
    )
    .await?;

    let outcome = kandinsky_upscale_with_progress(
        api,
        settings,
        &job.id,
        loader,
        source_image,
        factor,
        params,
        move |current, total| {
            progress_payload(
                JobStatus::Running,
                ProgressStage::Running,
                0.3 + 0.6 * f64::from(current) / f64::from(total.max(1)),
                &format!(
                    "Upscaling tile {current}/{total} ({factor}x) with Kandinsky ImageSR 2.0."
                ),
                None,
                None,
                None,
            )
        },
    )
    .await?;

    let plan = outcome.plan;
    let execution_report = outcome.execution;
    let (out_w, out_h) = (outcome.image.width(), outcome.image.height());
    let record = crate::kandinsky_imagesr::applied_settings_record(&plan, &params);
    let source_name = payload
        .get("displayName")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or(source_display)
        .unwrap_or_else(|| "Image".to_owned());
    let workflow = crate::image_jobs::workflow_source(settings, &job.payload).and_then(|payload| {
        crate::image_jobs::standalone_kandinsky_workflow_share(&payload, &plan, &params)
    });
    let written = match crate::image_jobs::reattach_alpha(outcome.image, source_alpha.as_ref()) {
        crate::image_jobs::GeneratedPixels::Rgb(rgb) => image::DynamicImage::ImageRgb8(rgb),
        crate::image_jobs::GeneratedPixels::Rgba(rgba) => image::DynamicImage::ImageRgba8(rgba),
    };

    crate::progress::check_cancel(api, &job.id, KANDINSKY_CANCEL_MESSAGE).await?;
    let attempt_stager = crate::generation_lane::staging::shared_stager(
        crate::generation_lane::staging::AttemptOutputStager::for_active_attempt(
            project_path.clone(),
            &job.id,
            &settings.worker_id,
        ),
    );
    let mut extra = json!({
        "isUpscaled": true,
        "upscaledFromAssetId": source_asset_id,
        "factor": factor,
        "engine": KANDINSKY_IMAGESR_ENGINE,
    });
    if let Some(creativity) = plan.creativity {
        extra["creativity"] = json!(creativity);
    }
    let result = write_single_child_asset(
        &project_path,
        written,
        SingleChildAssetSpec {
            filename_stem: &format!("upscaled_x{factor}"),
            mode: "image_upscale",
            model: KANDINSKY_IMAGESR_MODEL_ID,
            adapter: KANDINSKY_IMAGESR_ENGINE,
            encode_label: "kandinsky upscale encode task",
            workflow,
            stager: Some(&attempt_stager),
        },
        |write| {
            json!({
                "assetId": write.asset_id,
                "mediaPath": write.media_path,
                "mimeType": "image/png",
                "type": "image",
                "width": out_w,
                "height": out_h,
                "normalizedWidth": out_w,
                "normalizedHeight": out_h,
                "count": 1,
                "seed": 0,
                "displayName": format!("{source_name} ({factor}x upscaled)"),
                "createdAt": write.created_at,
                "mode": "image_upscale",
                "model": KANDINSKY_IMAGESR_MODEL_ID,
                "adapter": KANDINSKY_IMAGESR_ENGINE,
                "prompt": "",
                "negativePrompt": "",
                "loras": [],
                "stylePreset": "",
                "sourceAssetId": source_asset_id,
                "workerExecutionReport": execution_report,
                "rawAdapterSettings": crate::inference_runtime::with_attention_execution(
                    json!({ "upscale": record }),
                ),
                "parents": [source_asset_id],
                "extra": extra,
            })
        },
    )
    .await?;
    let asset_writes = result
        .get("assetWrites")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut publisher = crate::generation_lane::video_adapter::StagedAssetAttemptPublisher::new(
        api,
        &job.id,
        None,
        KANDINSKY_CANCEL_MESSAGE,
        Some(result),
        Some(attempt_stager),
    );
    crate::generation_lane::video_adapter::commit_staged_generation_outcome(
        lane_plan,
        "Image upscale complete.".to_owned(),
        asset_writes,
        vec![crate::generation_lane::TypedGenerationOutput::Images {
            count: 1,
            width: out_w,
            height: out_h,
        }],
        &mut publisher,
    )
    .await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Dataset Doctor one-tap upscale (sc-6539): Real-ESRGAN over flagged low-resolution items, then
// re-point each item at the upscaled bytes via the API. Reuses the engine above (resolve_onnx +
// upscale_blocking). The payload-parse and repoint-body build are pure (unit-tested); the only
// session-unverifiable leg is the literal upscale_blocking call.
// ---------------------------------------------------------------------------

/// One dataset item to upscale, parsed from the job payload.
#[derive(Debug, Clone, PartialEq)]
struct DatasetUpscaleItem {
    item_id: String,
    image_path: PathBuf,
}

/// Parse the `items` array of a `dataset_upscale` job into typed entries. Each entry needs a
/// non-empty `itemId` + `imagePath`; malformed entries are skipped. Every `imagePath` is confined
/// to the payload's app-managed `datasetRoot` via [`resolve_dataset_item_path`] (sc-8842 / F-040):
/// the `imagePath` is client-supplied and reaches an on-disk read, so an unconfined path would be an
/// arbitrary-file-read/exfiltration primitive — a path escaping the dataset root fails the job.
fn parse_dataset_upscale_items(
    settings: &Settings,
    payload: &JsonObject,
) -> WorkerResult<Vec<DatasetUpscaleItem>> {
    parse_dataset_items(
        settings,
        payload,
        "Dataset upscale",
        DatasetItemPolicy::SkipMalformed,
        |item| {
            Ok(DatasetUpscaleItem {
                item_id: item.item_id.to_owned(),
                image_path: item.image_path()?,
            })
        },
    )
}

/// Build the `/repoint` request body from `(item_id, project-relative source path)` results (pure).
/// `assetId` is null: the dataset fix re-points to the upscaled bytes directly (the original library
/// asset/upload is left untouched), so no child library asset is minted.
fn dataset_repoint_body(records: &[(String, String)]) -> Value {
    json!({
        "items": records
            .iter()
            .map(|(item_id, source_path)| {
                json!({ "itemId": item_id, "assetId": Value::Null, "sourcePath": source_path })
            })
            .collect::<Vec<_>>(),
    })
}

pub(crate) async fn run_dataset_upscale_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<()> {
    // SW-6132: dataset upscaling is Real-ESRGAN (no candle attention): an opt-in is refused.
    crate::inference_runtime::apply_standalone_lossy_attention(job)?;
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    let payload = &job.payload;
    // Reject an unsupported factor early rather than silently coercing it to 2x (F-118 / sc-8920,
    // mirroring the video path). A missing factor still defaults to 2x.
    let factor: u8 =
        resolve_image_upscale_factor(payload.get("factor").and_then(Value::as_u64).unwrap_or(2))?;
    let project_id = payload
        .get("projectId")
        .and_then(Value::as_str)
        .or(job.project_id.as_deref())
        .ok_or_else(|| {
            WorkerError::InvalidPayload("Dataset upscale jobs require a projectId.".to_owned())
        })?
        .to_owned();
    let dataset_id = payload
        .get("datasetId")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            WorkerError::InvalidPayload("Dataset upscale jobs require a datasetId.".to_owned())
        })?
        .to_owned();
    let items = parse_dataset_upscale_items(settings, payload)?;
    if items.is_empty() {
        return Err(WorkerError::InvalidPayload(
            "Dataset upscale job has no items to upscale.".to_owned(),
        ));
    }

    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::LoadingModel,
            ProgressStage::LoadingModel,
            0.1,
            crate::load_progress::PREPARING_MODEL,
            None,
            None,
            None,
        ),
    )
    .await?;
    let onnx_path = resolve_onnx(settings, factor, &Value::Null)?;
    // SW-7423 (MMA-7): route dataset upscaling through AdmissionPipeline on its minimum (zero new
    // refusals: warns below minimum and continues).
    if let Some(crate::admission::utility::UtilityMinimumOutcome::AdmitWithWarning {
        warning,
        ..
    }) = crate::admission::utility::check_dataset_upscale_admission(settings, job, factor).await
    {
        crate::progress::report_memory_warning(api, settings, &job.id, &warning).await;
    }

    let store = ProjectStore::new(settings.data_dir.clone(), "worker");
    let project = store
        .get_project(&project_id)
        .map_err(|e| WorkerError::InvalidPayload(format!("project not found: {e}")))?;
    let project_path = PathBuf::from(project.path);
    let derived_dir_rel = format!("training/datasets/{dataset_id}/upscaled");

    let total = items.len();
    let mut records: Vec<(String, String)> = Vec::with_capacity(total);
    for (index, item) in items.iter().enumerate() {
        let fraction = 0.15 + 0.75 * (index as f64 / total as f64);
        update_job(
            api,
            &job.id,
            progress_payload(
                JobStatus::Running,
                ProgressStage::Running,
                fraction,
                &format!("Upscaling image {} of {total}.", index + 1),
                None,
                None,
                None,
            ),
        )
        .await?;

        let onnx = onnx_path.clone();
        let cancel = CancelFlag::new();
        let cancel_run = cancel.clone();
        // Decode the source inside the blocking task (sc-8909 / F-107) so the per-item read + decode
        // never stalls the async runtime thread across the dataset loop.
        let item_image_path = item.image_path.clone();
        // Per-item device is uniform across the batch (same cached session) and not recorded per
        // item, so it's discarded here (sc-8923).
        let (upscaled, _device) = run_upscale_with_heartbeat(
            api,
            settings,
            &job.id,
            cancel,
            crate::load_progress::spawn_blocking(move || {
                // Deliberately RGB, unlike the library-asset lane above (sc-24111). This writes a
                // TRAINING dataset derivative, and the trainers consume three channels — a
                // four-channel derivative would be a format the consumer cannot read. A dataset
                // item that was transparent is flattened here, by the dataset contract rather than
                // by an oversight; the user-facing asset it was imported from keeps its alpha.
                let source_image = crate::image_decode::decode_image_any(&item_image_path)
                    .map_err(|e| {
                        WorkerError::InvalidPayload(format!("Image could not be loaded: {e}"))
                    })?
                    .to_rgb8();
                upscale_blocking(onnx, factor, source_image, cancel_run)
            }),
        )
        .await?;

        // sc-8842 / F-040: `dataset_id` and `item_id` are client-supplied and here reach a
        // filesystem write (`save_with_format` overwrites), so route the project-relative output
        // through `safe_project_path` — a `/`, `..`, or absolute component is rejected before the
        // write instead of traversing out of the project tree.
        let rel = format!("{derived_dir_rel}/{}.png", item.item_id);
        let abs = safe_project_path(&project_path, &rel)?;
        if let Some(parent) = abs.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        // Encode off the async runtime thread (sc-8909 / F-107).
        crate::load_progress::spawn_blocking(move || {
            upscaled
                .save_with_format(&abs, image::ImageFormat::Png)
                .map_err(|e| WorkerError::Io(std::io::Error::other(e)))
        })
        .await
        .map_err(|e| task_join_error("dataset upscale encode task", e))??;
        records.push((item.item_id.clone(), rel));
    }

    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Running,
            ProgressStage::Running,
            0.94,
            "Updating dataset.",
            None,
            None,
            None,
        ),
    )
    .await?;
    let _: Value = api
        .post_json(
            &format!("/api/v1/projects/{project_id}/training/datasets/{dataset_id}/repoint"),
            &dataset_repoint_body(&records),
        )
        .await?;

    // Dataset derivatives are not gallery assets. Keep their ordered completed
    // paths separate from `assetWrites` while binding every final PNG byte to
    // this claimed attempt's receipt.
    let dataset_writes = records
        .iter()
        .enumerate()
        .map(|(index, (item_id, relative))| {
            json!({
                "assetId": format!("dataset:{dataset_id}:{item_id}"),
                "itemId": item_id,
                "index": index,
                "mediaPath": relative,
            })
        })
        .collect::<Vec<_>>();
    let result = json!({
        "expectedCount": total,
        "datasetWrites": dataset_writes,
        "workerExecutionReport": real_esrgan_execution_unavailable(),
    })
    .as_object()
    .cloned()
    .expect("dataset result is an object");

    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Completed,
            ProgressStage::Completed,
            1.0,
            &format!("Upscaled {total} image(s)."),
            None,
            Some(result),
            None,
        ),
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests;
