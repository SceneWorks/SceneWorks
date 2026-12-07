//! Real-weight CUDA validation of the Qwen3.8 27B dataset describer (SW-7120, feature SW-F365),
//! and its MLX twin `qwen38_describer_describes_a_synthetic_scene_on_mlx` (SW-7202) at the end of
//! this file, which `qwen38-describer-mlx-validation.yml` runs on nax-macos-2.
//!
//! Runs ONLY from the dispatch-only `qwen38-describer-validation.yml` workflow (backend=cuda), under the exact-UUID
//! CUDA guard (`scripts/ci/windows_cuda_execution.py`); it is never part of ordinary PR or push CI.
//! It resolves a Candle tier (pre-quantised q4/q8 from the re-host, or full-precision bf16 from the
//! upstream repository) through the production path (`tiered_describer_weights_dir`), checks it is
//! the catalog's pinned snapshot for that tier, describes one synthetic scene generated here with the production
//! describer (`VisionCaptionerDescriber`, the same one a `dataset_batch_describe` job runs), and
//! requires the described fields to be filled (`pose` and `camera` may be empty: the scene has no
//! people and no camera character) from a complete reply: a reply cut off at the reply budget fails
//! the run instead of being recovered. A sampler thread polls `nvidia-smi memory.used`
//! on the job's card every 100 ms for the peak; the guard holds that card exclusively and verified
//! it idle first, so the card-wide high-water is this run's peak (a transient shorter than the poll
//! interval can be missed).
//!
//! Fail-loud: the tier, the cache and the pinned snapshot must all be present. Nothing is downloaded
//! (`qwen38-describer-provision.yml` fills the cache).
//!
//! The scene is 512x384 by default; `SCENEWORKS_QWEN38_DESCRIBER_IMAGE_SIDE=1536` draws the same
//! scene at 1536x1536, so the peak of a large image can be measured.
//!
//! SW-7204: the describer names the installed block draft (DFlash2 / DSpine) as a job does, then
//! condenses the described fields with the product's condense step on the same loaded model. The
//! evidence records one decode block per phase (proposer, draft, precision, verify, target passes,
//! rows checked and accepted tokens per pass). Both phases send `speculative: auto`, checked
//! linearly. The load names the draft only where `auto` prefers it (MLX q4/q8 and Candle/CUDA
//! bf16, SW-7200 / SW-F391). `SCENEWORKS_QWEN38_BLOCK_DRAFT=on` requires linear checking in both
//! phases; where `auto` prefers the draft it must run (block draft, the tier's draft precision,
//! more than one accepted token per pass, no fallback), and elsewhere (CUDA q4/q8, MLX bf16) it
//! must not run and the record
//! must say why. `no_fit` caps the engine's load budget so the draft cannot fit beside the
//! target and requires both phases to complete without it, the record saying why. The reply must
//! be valid describer JSON either way (the strict parse below).
//!
//! ```text
//! $env:HF_HUB_CACHE = "E:\huggingface\hub"
//! $env:SCENEWORKS_QWEN38_DESCRIBER_TIER = "q4"
//! $env:SCENEWORKS_QWEN38_DESCRIBER_IMAGE_SIDE = "default"
//! cargo test -p sceneworks-worker --features backend-candle --release --lib qwen38_describer_gpu_smoke -- --ignored --nocapture --test-threads=1
//! ```

use std::path::PathBuf;
#[cfg(not(target_os = "macos"))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(target_os = "macos"))]
use std::sync::Arc;

use gen_core::core_llm::CancelFlag;
use sceneworks_core::dataset_batch_describe::DESCRIBE_FIELDS;

use super::*;
use crate::batch_describe_jobs::{
    tiered_describer_weights_dir, BatchDescriber, DescribeModel, DescribePrompt,
    VisionCaptionerDescriber,
};
use crate::block_draft::SmokeDraftCheck;
use sceneworks_core::dataset_batch_describe::{
    QWEN38_27B_DESCRIBER, QWEN38_27B_DESCRIBER_MODEL_ID,
};

/// The block draft the describe names, as a job resolves it, and (`no_fit`) the load-budget cap
/// that keeps it from fitting, held for the describe.
async fn smoke_block_draft(
    check: SmokeDraftCheck,
    settings: &Settings,
    tier: &str,
    weights_dir: &std::path::Path,
) -> (
    Option<crate::block_draft::BlockDraftChoice>,
    Option<crate::block_draft::EnvOverride>,
) {
    let draft = check.installed_draft(
        &settings.data_dir,
        QWEN38_27B_DESCRIBER_MODEL_ID,
        Some(tier),
    );
    let cap = match (check, &draft) {
        (SmokeDraftCheck::NoFit, Some(draft)) => {
            Some(crate::block_draft::force_draft_no_fit(weights_dir, draft).await)
        }
        _ => None,
    };
    (draft, cap)
}

/// Condense the described `fields` with the product's condense step (the `Fit to` rewrite a job
/// runs on the model the describe left resident: same load, same request), then check the
/// describer's decode blocks (the image describe and the text-only condense) against `check`.
/// Panics with the record when a check fails.
///
/// The condense runs on the describer directly rather than through a one-image
/// `run_dataset_batch_describe_job`: that job needs a stub job API, a staged dataset and an
/// installed `Fit to` target tokenizer, none of which this smoke's runners carry. The describe and
/// condense loads and requests are the job's own (`VisionCaptionerDescriber`).
async fn checked_decode_record(
    check: SmokeDraftCheck,
    describer: &VisionCaptionerDescriber,
    fields: &[String; DESCRIBE_FIELDS.len()],
) -> Value {
    use crate::batch_describe_jobs::condense::{condense_system, condense_user};
    use sceneworks_core::dataset_batch_describe::{condense_char_bound, condense_word_target};
    let words = condense_word_target(1024, condense_char_bound(), 0);
    let source = condense_user(fields);
    let condensed = describer
        .condense(
            condense_system(words),
            source.clone(),
            source,
            CancelFlag::new(),
            Vec::new(),
        )
        .await
        .expect("the describer stays loaded for the condense")
        .expect("the describer condenses");
    assert!(
        !condensed.text.trim().is_empty(),
        "the condensed prompt is empty"
    );
    eprintln!(
        "condensed ({} tokens):\n{}",
        condensed.generated_tokens, condensed.text
    );
    let decode = describer
        .decode_record()
        .expect("the Qwen3.8 27B describer records its decode");
    eprintln!("DECODE block_draft_check={} {decode}", check.label());
    for phase in ["describe", "condense"] {
        check
            .check(&decode[phase], describer.block_draft.as_ref())
            .unwrap_or_else(|error| {
                panic!("block-draft check {} ({phase}): {error}", check.label())
            });
    }
    decode
}

const TIER_ENV: &str = "SCENEWORKS_QWEN38_DESCRIBER_TIER";
const IMAGE_SIDE_ENV: &str = "SCENEWORKS_QWEN38_DESCRIBER_IMAGE_SIDE";
const CATALOG_ID: &str = "vision_describe_qwen3_8_27b";

/// The catalog's pinned snapshot of `tier` on this host's lane: the folder the re-host row names for
/// q4 and q8 (MLX re-host on macOS, Candle re-host elsewhere), the upstream repository's root for
/// full precision (`bf16`).
fn pinned_snapshot(tier: &str) -> crate::batch_describe_jobs::Qwen38PinnedSnapshot {
    use sceneworks_core::dataset_batch_describe::{
        QWEN38_27B_DESCRIBER_CANDLE_REPO, QWEN38_27B_DESCRIBER_MLX_REPO,
    };
    let rehost = if cfg!(target_os = "macos") {
        QWEN38_27B_DESCRIBER_MLX_REPO
    } else {
        QWEN38_27B_DESCRIBER_CANDLE_REPO
    };
    let entry = crate::test_env::shipped_catalog_entry(CATALOG_ID);
    crate::batch_describe_jobs::qwen38_pinned_snapshot(&entry, tier, rehost)
        .unwrap_or_else(|| panic!("the catalog has no pinned {rehost} {tier} row for {CATALOG_ID}"))
}

/// `$SCENEWORKS_QWEN38_DESCRIBER_TIER`, checked to be one of the catalog's tiers.
fn requested_tier() -> String {
    let tier =
        std::env::var(TIER_ENV).unwrap_or_else(|_| panic!("set ${TIER_ENV} to q4, q8 or bf16"));
    let tier = tier.trim().to_owned();
    assert!(
        matches!(tier.as_str(), "q4" | "q8" | "bf16"),
        "${TIER_ENV} must be q4, q8 or bf16, got {tier:?}"
    );
    tier
}

/// The scene size `$SCENEWORKS_QWEN38_DESCRIBER_IMAGE_SIDE` selects: unset, blank or `default` is
/// 512x384; `1536` is 1536x1536. Anything else fails the run.
fn scene_size() -> (u32, u32) {
    let side = std::env::var(IMAGE_SIDE_ENV).unwrap_or_default();
    match side.trim() {
        "" | "default" => (512, 384),
        "1536" => (1536, 1536),
        other => panic!("${IMAGE_SIDE_ENV} must be default or 1536, got {other:?}"),
    }
}

/// A simple synthetic scene: a red house with a brown roof and a door on green grass, under a blue
/// sky with a yellow sun. Generated, so the run needs no checked-in or personal image. The scene is
/// laid out on a 512x384 plan and stretched to `width`x`height`; at 512x384 every pixel is the plan's.
fn synthetic_scene(width: u32, height: u32) -> image::DynamicImage {
    let (scale_x, scale_y) = (512.0 / width as f32, 384.0 / height as f32);
    let scene = image::RgbImage::from_fn(width, height, |x, y| {
        // This pixel's position on the 512x384 plan.
        let (xf, yf) = (x as f32 * scale_x, y as f32 * scale_y);
        let sun = (xf - 410.0).powi(2) + (yf - 70.0).powi(2) <= 38.0_f32.powi(2);
        let wall = (120.0..=250.0).contains(&xf) && (190.0..=290.0).contains(&yf);
        let door = (170.0..=200.0).contains(&xf) && (235.0..=290.0).contains(&yf);
        // Roof: a triangle with its apex at (185, 120) over the wall's top edge.
        let roof =
            (120.0..190.0).contains(&yf) && (xf - 185.0).abs() <= (yf - 120.0) * (75.0 / 70.0);
        if door {
            image::Rgb([90, 50, 25])
        } else if wall {
            image::Rgb([190, 35, 30])
        } else if roof {
            image::Rgb([110, 70, 40])
        } else if sun {
            image::Rgb([250, 215, 60])
        } else if yf >= 270.0 {
            image::Rgb([60, 150 - ((yf - 270.0) / 4.0) as u8, 50])
        } else {
            let t = yf / 270.0;
            image::Rgb([(110.0 + 80.0 * t) as u8, (160.0 + 60.0 * t) as u8, 235])
        }
    });
    image::DynamicImage::ImageRgb8(scene)
}

#[cfg(not(target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "real-weight describer GPU validation; needs a pinned Candle tier of the Qwen3.8 27B describer under HF_HUB_CACHE and a CUDA device"]
async fn qwen38_describer_describes_a_synthetic_scene_on_cuda() {
    let tier = requested_tier();
    let hf_hub_cache = PathBuf::from(
        std::env::var("HF_HUB_CACHE").expect("set $HF_HUB_CACHE to the real-weights hub"),
    );
    assert!(
        hf_hub_cache.is_dir(),
        "HF_HUB_CACHE is not a directory: {}",
        hf_hub_cache.display()
    );

    // The production resolution, then proof it landed on the catalog's pinned snapshot rather than
    // another cached revision.
    let temp = tempfile::tempdir().expect("smoke tempdir creates");
    let settings = Settings::for_test(temp.path().join("data"));
    let weights_dir = tiered_describer_weights_dir(&settings, &QWEN38_27B_DESCRIBER, &tier)
        .unwrap_or_else(|error| panic!("the {tier} tier resolves from HF_HUB_CACHE: {error}"));
    let pinned = pinned_snapshot(&tier);
    let pinned_suffix = &pinned.relative_dir;
    assert!(
        weights_dir.ends_with(pinned_suffix),
        "the {tier} tier resolved to {} instead of the pinned snapshot {}",
        weights_dir.display(),
        pinned_suffix.display()
    );
    let draft_check = SmokeDraftCheck::from_env();
    let (draft, _no_fit_cap) = smoke_block_draft(draft_check, &settings, &tier, &weights_dir).await;

    // The worker reads the job's card by its nvidia-smi (PCI-bus-ordered) index; under
    // `CUDA_VISIBLE_DEVICES` that is the visible device's index.
    let gpu_index = std::env::var("CUDA_VISIBLE_DEVICES")
        .ok()
        .and_then(|devices| devices.split(',').next().map(|d| d.trim().to_owned()))
        .filter(|device| !device.is_empty())
        .unwrap_or_else(|| "0".to_owned());
    let baseline_mib = crate::iris_gpu_smoke::nvidia_memory_used_mib(&gpu_index)
        .expect("nvidia-smi memory.used reads");
    let stop = Arc::new(AtomicBool::new(false));
    let sampler = {
        let stop = Arc::clone(&stop);
        let index = gpu_index.clone();
        std::thread::spawn(move || {
            let mut peak = 0_u64;
            while !stop.load(Ordering::Relaxed) {
                if let Some(used) = crate::iris_gpu_smoke::nvidia_memory_used_mib(&index) {
                    peak = peak.max(used);
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            peak
        })
    };

    let (scene_width, scene_height) = scene_size();
    let scene = synthetic_scene(scene_width, scene_height);
    let describer = VisionCaptionerDescriber::new(
        DescribeModel::Tiered(&QWEN38_27B_DESCRIBER),
        weights_dir.clone(),
        "sw-7120-qwen38-describer-smoke".to_owned(),
    )
    .with_block_draft(draft);
    let (prompt, _) =
        DescribePrompt::for_instruction(DescribeModel::Tiered(&QWEN38_27B_DESCRIBER), None);
    let started = std::time::Instant::now();
    let reply = describer.describe(scene, &prompt, CancelFlag::new()).await;
    let wall_seconds = started.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    let peak_mib = sampler.join().expect("sampler thread joins");
    eprintln!(
        "RESULT model=qwen38_27b backend=candle tier={tier} image={scene_width}x{scene_height} \
         gpu={gpu_index} baseline_mib={baseline_mib} \
         peak_mib={peak_mib} peak_delta_mib={} wall_s={wall_seconds:.1}",
        peak_mib.saturating_sub(baseline_mib)
    );
    let raw = reply
        .expect("the describer model loads")
        .expect("the describer generates");
    eprintln!("raw reply:\n{raw}");
    assert!(!raw.contains("<think>"), "thinking must be off: {raw}");
    // The strict parse, never `recover`: a reply cut off at the reply budget fails here rather than
    // passing as a partial description with a notice.
    let parsed = describer
        .parse(&raw)
        .expect("the reply is the complete description JSON");
    assert!(
        parsed.notice.is_none(),
        "a complete reply carries no cut-off notice: {:?}",
        parsed.notice
    );
    let empty: Vec<&str> = DESCRIBE_FIELDS
        .iter()
        .zip(&parsed.fields)
        // The output contract lets `camera` be empty when the image shows no camera character, and
        // `pose` when it shows no people (the synthetic scene has none).
        .filter(|(name, text)| !matches!(**name, "camera" | "pose") && text.is_empty())
        .map(|(name, _)| *name)
        .collect();
    assert!(empty.is_empty(), "described fields are empty: {empty:?}");
    let decode = checked_decode_record(draft_check, &describer, &parsed.fields).await;

    let test_fqn = std::thread::current()
        .name()
        .expect("the libtest case has an actual FQN")
        .to_owned();
    if let Some(output_dir) = std::env::var_os("MODEL_PROOF_OUTPUT_DIR") {
        let output_dir = PathBuf::from(output_dir);
        assert!(output_dir.is_absolute() && output_dir.is_dir());
        let fields: serde_json::Map<String, Value> = DESCRIBE_FIELDS
            .iter()
            .zip(&parsed.fields)
            .map(|(name, text)| ((*name).to_owned(), json!(text)))
            .collect();
        let result = json!({
            "schema_version": 1,
            "test_fqn": test_fqn,
            "repo": pinned.repo,
            "revision": pinned.revision,
            "tier": tier,
            "weights_dir": weights_dir,
            "image": { "kind": "synthetic-scene", "width": scene_width, "height": scene_height },
            "fields": fields,
            "block_draft": {
                "check": draft_check.label(),
                "decode": decode,
                "auto": crate::block_draft::auto_evidence(describer.block_draft.as_ref()),
            },
            "wall_seconds": wall_seconds,
            "wall_time_scope": "one describe call on a cold process: model load plus one image",
            "gpu_memory": {
                "gpu_index": gpu_index,
                "baseline_mib": baseline_mib,
                "peak_mib": peak_mib,
                "peak_delta_mib": peak_mib.saturating_sub(baseline_mib),
                "method": "nvidia-smi memory.used on the job's card, polled every 100 ms; card-wide high-water"
            }
        });
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output_dir.join("describer-result.json"))
            .expect("create the owned describer result, never replace an existing file");
        serde_json::to_writer_pretty(&mut file, &result).expect("persist the describer result");
    }
    // The CUDA guard samples the card as soon as this process exits and refuses a card above 5%
    // utilisation. `nvidia-smi` averages utilisation over the last second, so exiting straight after
    // generation reads as a busy card (q4 and q8 runs, 2026-11-14). Stay idle until the average decays.
    std::thread::sleep(std::time::Duration::from_secs(5));
    // A missing fixture, a failed load or generation, or an empty field cannot emit this.
    eprintln!("MODEL_INFERENCE_BODY_COMPLETED {test_fqn}");
}

/// Directory of real images the throughput benchmark describes (the first
/// `$SCENEWORKS_QWEN38_BENCH_IMAGES_COUNT`, default 4, in name order). Never checked in.
#[cfg(not(target_os = "macos"))]
const BENCH_IMAGES_ENV: &str = "SCENEWORKS_QWEN38_BENCH_IMAGES";
#[cfg(not(target_os = "macos"))]
const BENCH_COUNT_ENV: &str = "SCENEWORKS_QWEN38_BENCH_IMAGES_COUNT";

/// Throughput benchmark of the describe path on one tier: real images described one after another
/// on a resident model, as a batch job does. Each generation's `describe_generation_stats` event
/// (prompt and generated tokens, prefill and decode seconds, sampler, CUDA-graph replays) prints on
/// stdout; this adds the per-image wall time and the raw reply so the output is read, not just timed.
///
/// ```text
/// $env:HF_HUB_CACHE = "E:\huggingface\hub"
/// $env:SCENEWORKS_QWEN38_DESCRIBER_TIER = "q4"
/// $env:SCENEWORKS_QWEN38_BENCH_IMAGES = "<a directory of images>"
/// cargo test -p sceneworks-worker --features backend-candle --release --lib qwen38_describer_throughput -- --ignored --nocapture --test-threads=1
/// ```
#[cfg(not(target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "real-weight describer GPU benchmark; needs a pinned Candle tier under HF_HUB_CACHE, a CUDA device and a directory of images"]
async fn qwen38_describer_throughput_on_cuda() {
    // The worker's stdout event sink, so each `describe_generation_stats` line prints.
    sceneworks_core::observability::init_logging();
    let tier = std::env::var(TIER_ENV).unwrap_or_else(|_| panic!("set ${TIER_ENV}"));
    let tier = tier.trim().to_owned();
    let images_dir = PathBuf::from(
        std::env::var(BENCH_IMAGES_ENV).unwrap_or_else(|_| panic!("set ${BENCH_IMAGES_ENV}")),
    );
    let count: usize = std::env::var(BENCH_COUNT_ENV)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(4);
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&images_dir)
        .expect("the bench image directory reads")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| {
                    matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "png" | "jpg" | "jpeg" | "webp"
                    )
                })
        })
        .collect();
    paths.sort();
    paths.truncate(count);
    assert!(!paths.is_empty(), "no images in {}", images_dir.display());

    let temp = tempfile::tempdir().expect("bench tempdir creates");
    let settings = Settings::for_test(temp.path().join("data"));
    let weights_dir = tiered_describer_weights_dir(&settings, &QWEN38_27B_DESCRIBER, &tier)
        .unwrap_or_else(|error| panic!("the {tier} tier resolves from HF_HUB_CACHE: {error}"));
    let (prompt, _) =
        DescribePrompt::for_instruction(DescribeModel::Tiered(&QWEN38_27B_DESCRIBER), None);
    // As a job does: the installed block draft rides the load (SW-7204).
    let draft = crate::block_draft::installed_block_draft(
        &settings.data_dir,
        QWEN38_27B_DESCRIBER_MODEL_ID,
        Some(&tier),
    );
    let describer = VisionCaptionerDescriber::new(
        DescribeModel::Tiered(&QWEN38_27B_DESCRIBER),
        weights_dir,
        "qwen38-describer-bench".to_owned(),
    )
    .with_block_draft(draft);

    // Warm-up: the load and first-call graph capture are paid here, not by a measured image.
    let started = std::time::Instant::now();
    describer
        .describe(synthetic_scene(512, 384), &prompt, CancelFlag::new())
        .await
        .expect("the describer loads")
        .expect("the warm-up generates");
    eprintln!(
        "BENCH warmup tier={tier} wall_s={:.1}",
        started.elapsed().as_secs_f64()
    );

    let mut total = 0.0;
    for path in &paths {
        let image = crate::image_decode::decode_image_any(path).expect("the image decodes");
        let started = std::time::Instant::now();
        let raw = describer
            .describe(image, &prompt, CancelFlag::new())
            .await
            .expect("the describer is loaded")
            .expect("the describer generates");
        let wall = started.elapsed().as_secs_f64();
        total += wall;
        let parses = describer.parse(&raw).is_ok();
        eprintln!(
            "BENCH tier={tier} image={} wall_s={wall:.1} chars={} parses={parses}",
            path.file_name().unwrap().to_string_lossy(),
            raw.len()
        );
        eprintln!("BENCH_REPLY {raw}");
    }
    eprintln!(
        "BENCH_TOTAL tier={tier} images={} wall_s={total:.1} per_image_s={:.1}",
        paths.len(),
        total / paths.len() as f64
    );
}

/// The describer a prompt benchmark runs: the Qwen3.8 27B, or SenseNova-Loop-9B with
/// `SCENEWORKS_PROMPT_BENCH_MODEL=loop`.
#[cfg(not(target_os = "macos"))]
fn bench_model() -> &'static str {
    match std::env::var("SCENEWORKS_PROMPT_BENCH_MODEL")
        .unwrap_or_default()
        .trim()
    {
        "" | "qwen38" => sceneworks_core::dataset_batch_describe::QWEN38_27B_DESCRIBER_REPO,
        "loop" => sceneworks_core::loop_utility::MODEL_REPO,
        other => panic!("SCENEWORKS_PROMPT_BENCH_MODEL must be qwen38 or loop, got {other:?}"),
    }
}

/// Decode-path breakdown on one tier: the same text-only prompt decoded greedy without a
/// constraint (on-device sampling), with the describer's temperature and no constraint, and with
/// the describer's temperature under the describer's reply schema, the constraint production
/// describe requests send (SW-7403). Comparing the three
/// `describe_generation_stats` lines separates the model step from sampling and constraint cost.
#[cfg(not(target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "real-weight decode-path benchmark; needs a pinned Candle tier under HF_HUB_CACHE and a CUDA device"]
async fn qwen38_decode_paths_on_cuda() {
    use gen_core::core_llm::{Constraint, Message, Sampling, TextLlmRequest, ThinkingMode};
    sceneworks_core::observability::init_logging();
    let reply_schema = crate::batch_describe_jobs::describer_reply_constraint();
    let tier = std::env::var(TIER_ENV).unwrap_or_else(|_| panic!("set ${TIER_ENV}"));
    let tier = tier.trim().to_owned();
    let temp = tempfile::tempdir().expect("bench tempdir creates");
    let settings = Settings::for_test(temp.path().join("data"));
    let (bench_spec, bench_requirements) = if bench_model()
        == sceneworks_core::loop_utility::MODEL_REPO
    {
        let payload = json!({
            "variant": tier,
            "modelManifestEntries": [crate::test_env::shipped_catalog_entry(
                sceneworks_core::loop_utility::MODEL_ID,
            )],
        });
        let payload = payload.as_object().expect("the bench payload is an object");
        let weights_dir = crate::loop_utility::weights_dir(&settings, payload)
            .await
            .unwrap_or_else(|error| panic!("the {tier} tier resolves: {error}"));
        crate::loop_utility::load(&weights_dir, &settings.data_dir, payload)
    } else {
        let weights_dir = tiered_describer_weights_dir(&settings, &QWEN38_27B_DESCRIBER, &tier)
            .unwrap_or_else(|error| panic!("the {tier} tier resolves from HF_HUB_CACHE: {error}"));
        crate::batch_describe_jobs::vision_describer_load(&weights_dir, None)
    };
    // The describer's own output contract, so the schema cases constrain the reply it asks for.
    let (prompt, _) =
        DescribePrompt::for_instruction(DescribeModel::Tiered(&QWEN38_27B_DESCRIBER), None);
    let user = format!(
        "Describe an old lighthouse on a rocky coast at dusk during a storm, with no people or \
         animals. Each text value is a long paragraph of at least eighty words.\n\n{}",
        prompt.output_contract
    );
    use gen_core::core_llm::{Speculative, SpeculativeProposer};
    let mtp = Some(Speculative::proposer(SpeculativeProposer::Mtp, 3));
    let cases: [(&str, f32, Option<Constraint>, Option<Speculative>); 8] = [
        ("warmup", 0.0, None, None),
        ("greedy_free", 0.0, None, None),
        ("t0.4_free", 0.4, None, None),
        ("t0.4_schema", 0.4, Some(reply_schema.clone()), None),
        ("greedy_free_mtp", 0.0, None, mtp),
        ("t0.4_free_mtp", 0.4, None, mtp),
        ("t0.4_free_auto", 0.4, None, Some(Speculative::Auto)),
        ("t0.4_schema_mtp", 0.4, Some(reply_schema), mtp),
    ];
    for (label, temperature, constraint, speculative) in cases {
        let started = std::time::Instant::now();
        let user = user.clone();
        let output = crate::refine_model_cache::with_cached_refiner(
            bench_spec.clone(),
            bench_requirements.clone(),
            "bench load failed",
            move |model| {
                let request = TextLlmRequest {
                    messages: vec![Message::user(user)],
                    sampling: Sampling {
                        temperature,
                        top_p: if temperature > 0.0 { 0.9 } else { 1.0 },
                        ..Sampling::default()
                    },
                    max_new_tokens: 400,
                    constraint,
                    cancel: CancelFlag::new(),
                    thinking: ThinkingMode::Disabled,
                    speculative,
                    ..Default::default()
                };
                Ok(model.generate(&request, &mut |_| {}))
            },
        )
        .await
        .expect("the model loads")
        .expect("the model generates");
        let decode = output
            .timings
            .as_ref()
            .map(|t| t.decode.as_secs_f64())
            .unwrap_or(0.0);
        let report = output.decode.as_ref();
        eprintln!(
            "DECODE case={label} tier={tier} wall_s={:.1} generated={} decode_s={decode:.2} \
             tok_s={:.1} sampler={:?} graphs_replayed={:?} graphs_eager={:?} path={:?} attention={:?} fused={:?} graph_path={:?} proposer={:?} proposed={:?} accepted={:?} target_forwards={:?} demoted_at={:?} monitor={:?} fallbacks={:?}",
            started.elapsed().as_secs_f64(),
            output.usage.generated_tokens,
            f64::from(output.usage.generated_tokens) / decode.max(1e-9),
            report.map(|r| r.sampler.clone()),
            report.map(|r| r.cuda_graphs.replayed),
            report.map(|r| r.cuda_graphs.eager),
            report.map(|r| r.path.clone()),
            report.map(|r| r.attention.clone()),
            report.map(|r| r.fused_primitives.clone()),
            report.map(|r| r.graph_path.clone()),
            report.map(|r| r.proposer),
            report.map(|r| r.proposed_tokens),
            report.map(|r| r.accepted_tokens),
            report.map(|r| r.target_forwards),
            report.and_then(|r| r.speculative_demoted_at),
            report.and_then(|r| r.speculative_monitor),
            report.map(|r| r.fallbacks.clone()),
        );
    }
}

/// The MLX twin of the CUDA smoke (SW-7202): the same production describer, tier resolution, pinned
/// snapshot check, synthetic scene and strict parse, on macOS. It does not sample memory itself:
/// `qwen38-describer-mlx-validation.yml` runs it on nax-macos-2 under the external phys_footprint
/// guard (`scripts/ci/iris-mlx-real-weights/tree_guard.py`), whose `root_lifetime_max` is the
/// kernel's exact high-water mark of this process (`ri_lifetime_max_phys_footprint`, Metal buffers
/// included): the peak the MLX floor is set from.
///
/// ```text
/// HF_HUB_CACHE=<hub> SCENEWORKS_QWEN38_DESCRIBER_TIER=q4 SCENEWORKS_QWEN38_DESCRIBER_IMAGE_SIDE=1536 \
///   cargo test -p sceneworks-worker --release --lib qwen38_describer_gpu_smoke -- --ignored --nocapture --test-threads=1
/// ```
#[cfg(target_os = "macos")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "real-weight describer MLX validation; needs a pinned MLX tier of the Qwen3.8 27B describer under HF_HUB_CACHE"]
async fn qwen38_describer_describes_a_synthetic_scene_on_mlx() {
    let tier = requested_tier();
    let hf_hub_cache = PathBuf::from(
        std::env::var("HF_HUB_CACHE").expect("set $HF_HUB_CACHE to the real-weights hub"),
    );
    assert!(
        hf_hub_cache.is_dir(),
        "HF_HUB_CACHE is not a directory: {}",
        hf_hub_cache.display()
    );
    let temp = tempfile::tempdir().expect("smoke tempdir creates");
    let settings = Settings::for_test(temp.path().join("data"));
    let weights_dir = tiered_describer_weights_dir(&settings, &QWEN38_27B_DESCRIBER, &tier)
        .unwrap_or_else(|error| panic!("the {tier} tier resolves from HF_HUB_CACHE: {error}"));
    let pinned = pinned_snapshot(&tier);
    assert!(
        weights_dir.ends_with(&pinned.relative_dir),
        "the {tier} tier resolved to {} instead of the pinned snapshot {}",
        weights_dir.display(),
        pinned.relative_dir.display()
    );
    let draft_check = SmokeDraftCheck::from_env();
    let (draft, _no_fit_cap) = smoke_block_draft(draft_check, &settings, &tier, &weights_dir).await;

    let (scene_width, scene_height) = scene_size();
    let describer = VisionCaptionerDescriber::new(
        DescribeModel::Tiered(&QWEN38_27B_DESCRIBER),
        weights_dir.clone(),
        "sw-7202-qwen38-describer-mlx-smoke".to_owned(),
    )
    .with_block_draft(draft);
    let (prompt, _) =
        DescribePrompt::for_instruction(DescribeModel::Tiered(&QWEN38_27B_DESCRIBER), None);
    let started = std::time::Instant::now();
    let reply = describer
        .describe(
            synthetic_scene(scene_width, scene_height),
            &prompt,
            CancelFlag::new(),
        )
        .await;
    let wall_seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "RESULT model=qwen38_27b backend=mlx tier={tier} image={scene_width}x{scene_height} \
         wall_s={wall_seconds:.1}"
    );
    let raw = reply
        .expect("the describer model loads")
        .expect("the describer generates");
    eprintln!("raw reply:\n{raw}");
    assert!(!raw.contains("<think>"), "thinking must be off: {raw}");
    let parsed = describer
        .parse(&raw)
        .expect("the reply is the complete description JSON");
    assert!(
        parsed.notice.is_none(),
        "a complete reply carries no cut-off notice: {:?}",
        parsed.notice
    );
    let empty: Vec<&str> = DESCRIBE_FIELDS
        .iter()
        .zip(&parsed.fields)
        .filter(|(name, text)| !matches!(**name, "camera" | "pose") && text.is_empty())
        .map(|(name, _)| *name)
        .collect();
    assert!(empty.is_empty(), "described fields are empty: {empty:?}");
    let decode = checked_decode_record(draft_check, &describer, &parsed.fields).await;
    let test_fqn = std::thread::current()
        .name()
        .expect("the libtest case has an actual FQN")
        .to_owned();
    if let Some(output_dir) = std::env::var_os("MODEL_PROOF_OUTPUT_DIR") {
        let output_dir = PathBuf::from(output_dir);
        assert!(output_dir.is_absolute() && output_dir.is_dir());
        let fields: serde_json::Map<String, Value> = DESCRIBE_FIELDS
            .iter()
            .zip(&parsed.fields)
            .map(|(name, text)| ((*name).to_owned(), json!(text)))
            .collect();
        let result = json!({
            "schema_version": 1,
            "test_fqn": test_fqn,
            "backend": "mlx",
            "repo": pinned.repo,
            "revision": pinned.revision,
            "tier": tier,
            "weights_dir": weights_dir,
            "image": { "kind": "synthetic-scene", "width": scene_width, "height": scene_height },
            "fields": fields,
            "block_draft": {
                "check": draft_check.label(),
                "decode": decode,
                "auto": crate::block_draft::auto_evidence(describer.block_draft.as_ref()),
            },
            "wall_seconds": wall_seconds,
            "wall_time_scope": "one describe call on a cold process: model load plus one image",
            "memory": "measured outside the process by tree_guard.py (root_lifetime_max)"
        });
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output_dir.join("describer-result.json"))
            .expect("create the owned describer result, never replace an existing file");
        serde_json::to_writer_pretty(&mut file, &result).expect("persist the describer result");
    }
    eprintln!("MODEL_INFERENCE_BODY_COMPLETED {test_fqn}");
}

/// "Prompt from image" on one tier: production `prompt_refine` jobs with the `image_describe` task
/// over real images, cold then warm, through the same job entry point a user's click reaches. A
/// single-image description reasons, checks its pose claims against the image again and edits the
/// draft, so its cost is mostly decode: each generation's `prompt_refine_generation` event (tokens,
/// prefill and decode seconds, proposer and acceptance) prints on stdout. The
/// finished description is printed so it is read, not just timed.
///
/// `SCENEWORKS_PROMPT_BENCH_MODEL=loop` runs SenseNova-Loop-9B, the other describer with tiers
/// and an MTP head; the default is the Qwen3.8 27B.
///
/// ```text
/// $env:HF_HUB_CACHE = "E:\huggingface\hub"
/// $env:SCENEWORKS_QWEN38_DESCRIBER_TIER = "bf16"
/// $env:SCENEWORKS_QWEN38_BENCH_IMAGES = "<a directory of images>"
/// cargo test -p sceneworks-worker --features backend-candle --release --lib qwen38_prompt_from_image -- --ignored --nocapture --test-threads=1
/// ```
#[cfg(not(target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "real-weight prompt-from-image GPU benchmark; needs a pinned Candle tier under HF_HUB_CACHE, a CUDA device and a directory of images"]
async fn qwen38_prompt_from_image_on_cuda() {
    const JOB_ID: &str = "job_prompt_from_image";
    const WORKER_ID: &str = "prompt-from-image-bench";
    const STAMP: &str = "2026-12-03T00:00:00Z";
    sceneworks_core::observability::init_logging();
    let tier = requested_tier();
    let model = bench_model();
    let images_dir = PathBuf::from(
        std::env::var(BENCH_IMAGES_ENV).unwrap_or_else(|_| panic!("set ${BENCH_IMAGES_ENV}")),
    );
    let count: usize = std::env::var(BENCH_COUNT_ENV)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(2);
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&images_dir)
        .expect("the bench image directory reads")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_file())
        .collect();
    paths.sort();
    paths.truncate(count);
    assert!(!paths.is_empty(), "no images in {}", images_dir.display());

    let temp = tempfile::tempdir().expect("bench tempdir creates");
    let data = temp.path().join("data");
    std::fs::create_dir_all(&data).expect("bench data dir creates");
    for (index, path) in paths.iter().enumerate() {
        // The job reads only images under an app-managed root.
        let staged = data.join(path.file_name().expect("an image file name"));
        std::fs::copy(path, &staged).expect("the image stages into the data dir");
        let (api_url, posts) = crate::test_api_stub::smoke_api(
            crate::test_api_stub::smoke_job("", "prompt_refine", None, None, WORKER_ID, STAMP),
            crate::test_api_stub::smoke_worker("", JOB_ID, STAMP),
            None,
        )
        .await;
        let mut settings = Settings::for_test(data.clone());
        settings.api_url = api_url;
        settings.worker_id = WORKER_ID.to_owned();
        let mut job =
            crate::test_api_stub::smoke_job(JOB_ID, "prompt_refine", None, None, WORKER_ID, STAMP);
        job["payload"] = json!({
            "task": "image_describe",
            "imagePath": staged.to_string_lossy(),
            "model": model,
            "variant": tier,
            // Loop resolves its tier and MTP head from the entry the API freezes into the job.
            "modelManifestEntries": [crate::test_env::shipped_catalog_entry(
                sceneworks_core::loop_utility::MODEL_ID,
            )],
            "promptExclusions": ["identifyingCharacteristics", "colorMode", "textAndWatermarks"],
        });
        let job: JobSnapshot = serde_json::from_value(job).expect("bench job deserializes");
        let started = std::time::Instant::now();
        crate::prompt_refine_jobs::run_prompt_refine_job(
            &ApiClient::new(&settings),
            &settings,
            &job,
        )
        .await
        .unwrap_or_else(|error| panic!("the {tier} describe job failed: {error}"));
        let wall = started.elapsed().as_secs_f64();
        let result = posts
            .lock()
            .expect("progress posts lock")
            .iter()
            .rev()
            .find(|(id, body)| id == JOB_ID && body["status"] == "completed")
            .map(|(_, body)| body["result"].clone())
            .expect("the job posts a completed result");
        let text = result["refinedPrompt"].as_str().unwrap_or_default();
        eprintln!(
            "PROMPT_FROM_IMAGE model={model} tier={tier} load={} image={} wall_s={wall:.1}",
            if index == 0 { "cold" } else { "warm" },
            staged.file_name().unwrap().to_string_lossy(),
        );
        eprintln!("PROMPT_FROM_IMAGE_REPLY {text}");
        assert!(!text.trim().is_empty(), "the description is empty");
        assert!(!text.contains("<think>"), "reasoning leaked: {text}");
    }
}

// ---- SW-F394 AT2 / AT3: Qwen4-35B-A3B against Qwen3.8-27B on the same 20 images ----------------
//
// `describer_comparison_on_cuda` / `describer_comparison_on_mlx` describe the 20 images
// `tests/fixtures/describer-compare/images.json` names with each describer on the same tier
// (`$SCENEWORKS_QWEN38_DESCRIBER_TIER`), one model after the other (the first is evicted before the
// second loads). Each image gets the production dataset-describe request: the describer's default
// editable instruction, the fixed JSON output contract, Fast mode (thinking off), no exclusions, and
// `speculative: auto` with the block draft a job would name (the installed catalog draft where
// `auto` prefers it: RadixArk's DFlash2 for Qwen4, Qwen3.8's own DFlash2/DSpine decision for
// Qwen3.8). Images are described one request at a time, so the decode speed is the speculative
// decode's, not the dataset job's 8-image batched decode. A warm-up describe of the synthetic scene
// pays each model's load and first-call setup and is not counted.
//
// The evidence (`comparison.json` and `comparison.md` under `$MODEL_PROOF_OUTPUT_DIR`) holds, per
// image, both replies side by side with JSON validity (the job's strict parse), decode speed and the
// proposer that ran, and per model the valid-JSON share and the mean decode speed. AT2 passes when
// Qwen4's valid share is no lower than Qwen3.8's; AT3 when Qwen4's mean decode speed is higher. The
// run fails after writing the evidence when either does not pass. Each model's record also cites the
// engine's measured `auto` decision rows for its backend and tier (why its proposer is its best
// measured one) and, on CUDA, the card's memory before the load and its high-water over the run.
//
// `describer_comparison_plan` is the dispatch's metadata-only dry run: it resolves and decodes the 20
// images and prints both describers' pinned tier snapshots, the files each catalog row names and the
// block drafts, and whether each is installed under `$HF_HUB_CACHE`. It loads no model.

use sceneworks_core::dataset_batch_describe::{
    block_draft_rows, TieredDescriber, GEMMA4_26B_A4B_DESCRIBER, GEMMA4_31B_DESCRIBER,
    QWEN4_35B_A3B_DESCRIBER,
};

/// The image set, compiled in so the run and the dry run read the same list.
const COMPARE_IMAGES: &str = include_str!("../../../tests/fixtures/describer-compare/images.json");

/// The describers compared, in run order.
const COMPARED: [&TieredDescriber; 2] = [&QWEN4_35B_A3B_DESCRIBER, &QWEN38_27B_DESCRIBER];

/// One image of the comparison set.
struct CompareImage {
    id: String,
    /// Repository-relative path.
    path: String,
    source: String,
    absolute: PathBuf,
}

/// The 20 images, each checked against the sha256 the list records.
fn compare_images() -> Vec<CompareImage> {
    use sha2::Digest as _;
    let doc: Value = serde_json::from_str(COMPARE_IMAGES).expect("the image list is JSON");
    assert_eq!(doc["schemaVersion"], 1, "unknown image list schema");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    doc["images"]
        .as_array()
        .expect("the image list has an images array")
        .iter()
        .map(|row| {
            let text = |key: &str| {
                row[key]
                    .as_str()
                    .unwrap_or_else(|| panic!("an image row has no {key}: {row}"))
                    .to_owned()
            };
            let path = text("path");
            let absolute = root.join(&path);
            let bytes = std::fs::read(&absolute)
                .unwrap_or_else(|error| panic!("{} reads: {error}", absolute.display()));
            let digest = format!("{:x}", sha2::Sha256::digest(&bytes));
            assert_eq!(
                digest,
                text("sha256"),
                "{path} changed since the list was written"
            );
            CompareImage {
                id: text("id"),
                path,
                source: text("source"),
                absolute,
            }
        })
        .collect()
}

/// `describer`'s pinned `tier` snapshot on this platform, as the catalog names it: repository,
/// revision, the weights folder relative to the hub cache, the files the row names, and the block
/// drafts the entry installs with every tier.
fn compare_snapshot(describer: &TieredDescriber, tier: &str) -> Value {
    let os = std::env::consts::OS;
    let repo = describer.tier_repo(os, tier).unwrap_or_else(|| {
        panic!(
            "the catalog has no {os} {tier} row for {}",
            describer.model_id
        )
    });
    let revision = describer
        .tier_revision(repo, tier)
        .unwrap_or_else(|| panic!("the {repo} {tier} row pins no revision"));
    let mut relative = PathBuf::from(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots")
        .join(&revision);
    if let Some(dir) = describer.tier_dir(repo, tier) {
        relative.push(dir);
    }
    let drafts: Vec<Value> = block_draft_rows(describer.model_id)
        .into_iter()
        .map(|row| json!({ "repo": row.repo, "revision": row.revision, "files": row.files }))
        .collect();
    json!({
        "model": describer.display_name(),
        "modelId": describer.model_id,
        "repo": repo,
        "revision": revision,
        "relativeDir": relative.to_string_lossy().replace('\\', "/"),
        "files": describer.tier_files(repo, tier),
        "blockDrafts": drafts,
    })
}

/// The installed block draft a job of `describer` at `tier` would name, as the record shows it.
fn draft_evidence(draft: Option<&crate::block_draft::BlockDraftChoice>) -> Value {
    match draft {
        None => Value::Null,
        Some(draft) => json!({
            "repo": draft.repo,
            "revision": draft.revision,
            "precision": draft.precision,
            "decidedFor": draft.decided_for,
            "autoRunsDraft": draft.auto_runs(),
            "autoKeepsMtp": draft.auto_keeps_mtp,
        }),
    }
}

#[test]
fn the_comparison_describes_twenty_distinct_repository_images() {
    let images = compare_images();
    assert_eq!(images.len(), 20, "AT2 describes 20 images");
    let ids: std::collections::BTreeSet<&str> = images.iter().map(|i| i.id.as_str()).collect();
    let paths: std::collections::BTreeSet<&str> = images.iter().map(|i| i.path.as_str()).collect();
    assert_eq!(
        (ids.len(), paths.len()),
        (20, 20),
        "ids and paths are distinct"
    );
    assert!(images.iter().all(|image| !image.source.trim().is_empty()));
    // Both describers name a pinned tier on this platform for every tier the comparison takes.
    for tier in ["q4", "q8", "bf16"] {
        for describer in COMPARED {
            let snapshot = compare_snapshot(describer, tier);
            assert!(snapshot["files"].as_array().is_some_and(|f| !f.is_empty()));
            assert!(snapshot["blockDrafts"]
                .as_array()
                .is_some_and(|d| !d.is_empty()));
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "metadata-only dry run of the describer comparison dispatch; set SCENEWORKS_QWEN38_DESCRIBER_TIER (HF_HUB_CACHE optional)"]
async fn describer_comparison_plan() {
    let tier = requested_tier();
    let images: Vec<Value> = compare_images()
        .iter()
        .map(|image| {
            let decoded = crate::image_decode::decode_image_any(&image.absolute)
                .unwrap_or_else(|error| panic!("{} decodes: {error}", image.path));
            json!({
                "id": image.id,
                "path": image.path,
                "width": decoded.width(),
                "height": decoded.height(),
            })
        })
        .collect();
    let hub = std::env::var_os("HF_HUB_CACHE").map(PathBuf::from);
    let temp = tempfile::tempdir().expect("plan tempdir creates");
    let settings = Settings::for_test(temp.path().join("data"));
    let models: Vec<Value> = COMPARED
        .iter()
        .map(|describer| {
            let mut snapshot = compare_snapshot(describer, &tier);
            if hub.is_some() {
                let installed = tiered_describer_weights_dir(&settings, describer, &tier)
                    .map_err(|e| e.to_string());
                let draft = crate::block_draft::installed_block_draft(
                    &settings.data_dir,
                    describer.model_id,
                    Some(&tier),
                );
                snapshot["installed"] = json!({
                    "weightsDir": installed.as_ref().ok(),
                    "missing": installed.as_ref().err(),
                    "blockDraft": draft_evidence(draft.as_ref()),
                });
            }
            snapshot
        })
        .collect();
    let plan = json!({
        "schemaVersion": 1,
        "tier": tier,
        "platform": std::env::consts::OS,
        "hfHubCache": hub,
        "images": images,
        "models": models,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&plan).expect("the plan serializes")
    );
    if let Some(output_dir) = std::env::var_os("MODEL_PROOF_OUTPUT_DIR") {
        let path = PathBuf::from(output_dir).join("comparison-plan.json");
        std::fs::write(
            &path,
            serde_json::to_vec_pretty(&plan).expect("the plan serializes"),
        )
        .expect("write the comparison plan");
    }
    eprintln!(
        "COMPARISON_PLAN_COMPLETED tier={tier} images={}",
        images.len()
    );
}

/// One reply of one model to one image.
#[derive(Clone)]
struct CompareReply {
    raw: Option<String>,
    error: Option<String>,
    fields: Option<[String; DESCRIBE_FIELDS.len()]>,
    decode: Value,
    wall_seconds: f64,
}

impl CompareReply {
    fn valid(&self) -> bool {
        self.fields.is_some()
    }

    fn tokens_per_second(&self) -> Option<f64> {
        self.decode["decodeTokensPerSecond"].as_f64()
    }

    fn evidence(&self) -> Value {
        let fields = self.fields.as_ref().map(|fields| {
            DESCRIBE_FIELDS
                .iter()
                .zip(fields)
                .map(|(name, text)| ((*name).to_owned(), json!(text)))
                .collect::<serde_json::Map<String, Value>>()
        });
        json!({
            "validJson": self.valid(),
            "error": self.error,
            "fields": fields,
            "raw": self.raw,
            "decodeTokensPerSecond": self.tokens_per_second(),
            "generatedTokens": self.decode["generatedTokens"],
            "timedTokens": self.decode["timedTokens"],
            "untimedGenerations": self.decode["untimedGenerations"],
            "decodeSeconds": self.decode["decodeSeconds"],
            "proposer": self.decode["proposer"],
            "draft": self.decode["draft"],
            "acceptedTokensPerPass": self.decode["acceptedTokensPerPass"],
            "draftFallback": self.decode["draftFallback"],
            "wallSeconds": self.wall_seconds,
        })
    }
}

/// One describer's run over the set.
struct CompareRun {
    snapshot: Value,
    weights_dir: PathBuf,
    draft: Value,
    /// The engine's measured `auto` decisions for this describer, backend and tier
    /// ([`crate::block_draft::auto_decision_rows`]): why its proposer is its best measured one.
    decisions: Vec<Value>,
    /// CUDA: the card's memory before the load and its high-water over the run (`null` on MLX,
    /// where the guard records the process footprint).
    gpu_memory: Value,
    warmup_seconds: f64,
    replies: Vec<CompareReply>,
}

impl CompareRun {
    fn valid_share(&self) -> f64 {
        self.replies.iter().filter(|reply| reply.valid()).count() as f64 / self.replies.len() as f64
    }

    /// Mean of the per-reply decode speeds of the replies the engine timed.
    fn mean_tokens_per_second(&self) -> Option<f64> {
        let speeds: Vec<f64> = self
            .replies
            .iter()
            .filter_map(CompareReply::tokens_per_second)
            .collect();
        (!speeds.is_empty()).then(|| speeds.iter().sum::<f64>() / speeds.len() as f64)
    }

    /// Mean of the per-reply accepted tokens per target pass across replies that recorded one.
    fn mean_accepted_tokens_per_pass(&self) -> Option<f64> {
        let accepted: Vec<f64> = self
            .replies
            .iter()
            .filter_map(|reply| reply.decode["acceptedTokensPerPass"].as_f64())
            .collect();
        (!accepted.is_empty()).then(|| accepted.iter().sum::<f64>() / accepted.len() as f64)
    }

    fn summary(&self) -> Value {
        let mut proposers: Vec<String> = self
            .replies
            .iter()
            .filter_map(|reply| reply.decode["proposer"].as_str().map(str::to_owned))
            .collect();
        proposers.sort();
        proposers.dedup();
        let tokens: f64 = self
            .replies
            .iter()
            .filter_map(|r| r.decode["timedTokens"].as_f64())
            .sum();
        let seconds: f64 = self
            .replies
            .iter()
            .filter_map(|r| r.decode["decodeSeconds"].as_f64())
            .sum();
        json!({
            "model": self.snapshot["model"],
            "repo": self.snapshot["repo"],
            "revision": self.snapshot["revision"],
            "weightsDir": self.weights_dir,
            "blockDraft": self.draft,
            "autoDecisions": self.decisions,
            "gpuMemory": self.gpu_memory,
            "warmupSeconds": self.warmup_seconds,
            "replies": self.replies.len(),
            "validJson": self.replies.iter().filter(|reply| reply.valid()).count(),
            "validJsonShare": self.valid_share(),
            "timedReplies": self.replies.iter().filter(|r| r.tokens_per_second().is_some()).count(),
            "meanDecodeTokensPerSecond": self.mean_tokens_per_second(),
            "meanAcceptedTokensPerPass": self.mean_accepted_tokens_per_pass(),
            "pooledDecodeTokensPerSecond": (seconds > 0.0).then(|| tokens / seconds),
            "proposers": proposers,
        })
    }
}

/// Describe every image with `describer` at `tier`, as a dataset job would (see the section note).
async fn describe_comparison_set(
    describer: &'static TieredDescriber,
    tier: &str,
    settings: &Settings,
    images: &[(CompareImage, image::DynamicImage)],
) -> CompareRun {
    let snapshot = compare_snapshot(describer, tier);
    let weights_dir =
        tiered_describer_weights_dir(settings, describer, tier).unwrap_or_else(|error| {
            panic!(
                "the {tier} tier of the {} resolves: {error}",
                describer.display_name()
            )
        });
    let relative = snapshot["relativeDir"]
        .as_str()
        .expect("a relative dir")
        .to_owned();
    assert!(
        weights_dir.ends_with(&relative),
        "the {tier} tier resolved to {} instead of the pinned snapshot {relative}",
        weights_dir.display()
    );
    let draft = crate::block_draft::installed_block_draft(
        &settings.data_dir,
        describer.model_id,
        Some(tier),
    );
    let draft_record = draft_evidence(draft.as_ref());
    let decisions = crate::block_draft::auto_decision_rows(describer, tier);
    let card = CardPeak::start();
    let model = DescribeModel::Tiered(describer);
    let mut vision = VisionCaptionerDescriber::new(
        model,
        weights_dir.clone(),
        format!("sw-f394-compare-{}", describer.model_id),
    )
    .with_block_draft(draft);
    let (prompt, _) = DescribePrompt::for_instruction(model, None);
    let started = std::time::Instant::now();
    vision
        .describe(synthetic_scene(512, 384), &prompt, CancelFlag::new())
        .await
        .unwrap_or_else(|error| panic!("the {} loads: {error}", describer.display_name()))
        .unwrap_or_else(|error| {
            panic!(
                "the {} warm-up generates: {error}",
                describer.display_name()
            )
        });
    let warmup_seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "COMPARE warmup model={} tier={tier} wall_s={warmup_seconds:.1} draft={draft_record}",
        describer.model_id
    );
    let mut replies = Vec::with_capacity(images.len());
    for (image, decoded) in images {
        // A fresh tally per image, so the record is this reply's alone.
        vision.decode = crate::block_draft::DescribeDecode::shared(describer.no_block_draft);
        let started = std::time::Instant::now();
        let reply = vision
            .describe(decoded.clone(), &prompt, CancelFlag::new())
            .await
            .unwrap_or_else(|error| {
                panic!("the {} stays loaded: {error}", describer.display_name())
            });
        let wall_seconds = started.elapsed().as_secs_f64();
        let decode = vision
            .decode_record()
            .expect("a tiered describer records its decode")["describe"]
            .clone();
        let (raw, error, fields) = match reply {
            Ok(raw) => match vision.parse(&raw) {
                Ok(parsed) => (Some(raw), None, Some(parsed.fields)),
                Err(error) => (Some(raw), Some(format!("invalid JSON: {error}")), None),
            },
            Err(error) => (None, Some(error), None),
        };
        let reply = CompareReply {
            raw,
            error,
            fields,
            decode,
            wall_seconds,
        };
        eprintln!(
            "COMPARE model={} tier={tier} image={} valid_json={} tok_s={:?} proposer={} wall_s={wall_seconds:.1}",
            describer.model_id,
            image.id,
            reply.valid(),
            reply.tokens_per_second(),
            reply.decode["proposer"],
        );
        replies.push(reply);
    }
    CompareRun {
        snapshot,
        weights_dir,
        draft: draft_record,
        decisions,
        gpu_memory: card.finish(),
        warmup_seconds,
        replies,
    }
}

/// CUDA: the job's card (`CUDA_VISIBLE_DEVICES`, a physical nvidia-smi index), its `memory.used`
/// before a describer loads, and a sampler thread polling it every 100 ms for the high-water. The
/// guard holds the card for this job alone, so the high-water is this run's (other non-CI
/// processes may hold memory: the delta above the baseline is what this run added; a transient
/// shorter than the poll can be missed). Does nothing on macOS.
struct CardPeak {
    #[cfg(not(target_os = "macos"))]
    sampler: Option<(String, u64, Arc<AtomicBool>, std::thread::JoinHandle<u64>)>,
}

impl CardPeak {
    fn start() -> Self {
        #[cfg(not(target_os = "macos"))]
        {
            let index = std::env::var("CUDA_VISIBLE_DEVICES")
                .ok()
                .and_then(|devices| devices.split(',').next().map(|d| d.trim().to_owned()))
                .filter(|device| !device.is_empty())
                .unwrap_or_else(|| "0".to_owned());
            let sampler = crate::iris_gpu_smoke::nvidia_memory_used_mib(&index).map(|baseline| {
                let stop = Arc::new(AtomicBool::new(false));
                let handle = {
                    let (stop, index) = (Arc::clone(&stop), index.clone());
                    std::thread::spawn(move || {
                        let mut peak = baseline;
                        while !stop.load(Ordering::Relaxed) {
                            if let Some(used) =
                                crate::iris_gpu_smoke::nvidia_memory_used_mib(&index)
                            {
                                peak = peak.max(used);
                            }
                            std::thread::sleep(std::time::Duration::from_millis(100));
                        }
                        peak
                    })
                };
                (index, baseline, stop, handle)
            });
            Self { sampler }
        }
        #[cfg(target_os = "macos")]
        Self {}
    }

    fn finish(self) -> Value {
        #[cfg(not(target_os = "macos"))]
        {
            let Some((index, baseline, stop, handle)) = self.sampler else {
                return json!({ "error": "nvidia-smi memory.used did not read" });
            };
            stop.store(true, Ordering::Relaxed);
            let peak = handle.join().expect("the card sampler joins");
            json!({
                "gpu": index,
                "baselineMib": baseline,
                "peakMib": peak,
                "peakDeltaMib": peak.saturating_sub(baseline),
                "method": "nvidia-smi memory.used on the job's card, polled every 100 ms from before the load to the last reply; card-wide high-water",
            })
        }
        #[cfg(target_os = "macos")]
        Value::Null
    }
}

/// A markdown table cell: one line, pipes escaped.
fn md_cell(text: &str) -> String {
    text.trim()
        .replace('|', "\\|")
        .replace("\r\n", "<br>")
        .replace('\n', "<br>")
}

/// The side-by-side file Michael reads: the verdicts, the per-model summary, then per image both
/// replies field by field (a reply that did not parse shows its raw text instead).
fn comparison_markdown(
    backend: &str,
    tier: &str,
    images: &[CompareImage],
    runs: &[CompareRun],
    verdict: &Value,
) -> String {
    let [qwen4, qwen38] = runs else {
        unreachable!("two describers")
    };
    let speed = |run: &CompareRun| {
        run.mean_tokens_per_second()
            .map_or_else(|| "n/a".to_owned(), |speed| format!("{speed:.1} tok/s"))
    };
    let mut md = format!(
        "# Qwen4-35B-A3B vs Qwen3.8-27B describer, {backend} {tier} (SW-F394 AT2, AT3)\n\n\
         Production dataset-describe request (default instruction, JSON output contract, Fast mode, \
         `speculative: auto` with the installed block draft), one image at a time.\n\n\
         - **AT2** (Qwen4 valid-JSON share >= Qwen3.8): **{}**\n\
         - **AT3** (Qwen4 mean decode speed > Qwen3.8): **{}**\n\n",
        verdict["at2"]["result"].as_str().unwrap_or_default(),
        verdict["at3"]["result"].as_str().unwrap_or_default(),
    );
    md += &format!(
        "## How each model ran\n\n\
         Each model runs its production `auto` choice; nothing is tuned for this comparison. \
         Qwen3.8-27B's baseline is therefore its production `auto` choice at {tier}, which the \
         engine takes from its measured decision rows (`core_llm::AUTO_BLOCK_DRAFT_DECISIONS`) for \
         this backend and tier, listed below: `auto` runs a block draft only where its row prefers \
         it, and otherwise keeps the model's MTP head because the draft measured slower. A row with \
         no reason, or whose reason says the measurement is pending, is not a measurement: there \
         `auto` keeps MTP until one is made, so that cell is the default, not a measured best.\n\n\
         Requests run one image at a time. A production dataset job sends a tiered describer its \
         images in batches of 8, and a batch decodes without a proposer (both engines' batched \
         generate runs plain continuous decoding and reports no per-request timing), so these \
         speeds are each model's single-request speculative decode, not a dataset job's \
         throughput.\n\n"
    );
    for (name, run) in [("Qwen4-35B-A3B", qwen4), ("Qwen3.8-27B", qwen38)] {
        for row in &run.decisions {
            md += &format!(
                "- {name}, {} {}: {} — {}\n",
                row["backend"].as_str().unwrap_or_default(),
                row["format"].as_str().unwrap_or_default(),
                if row["prefer"] == true {
                    "auto runs the draft"
                } else {
                    "auto keeps MTP"
                },
                row["reason"].as_str().unwrap_or("no measured decision"),
            );
        }
    }
    md += "\n| | Qwen4-35B-A3B | Qwen3.8-27B |\n|---|---|---|\n";
    let row = |label: &str, a: String, b: String| {
        format!("| {label} | {} | {} |\n", md_cell(&a), md_cell(&b))
    };
    md += &row(
        "Snapshot",
        format!(
            "{}@{}",
            qwen4.snapshot["repo"].as_str().unwrap_or_default(),
            qwen4.snapshot["revision"].as_str().unwrap_or_default()
        ),
        format!(
            "{}@{}",
            qwen38.snapshot["repo"].as_str().unwrap_or_default(),
            qwen38.snapshot["revision"].as_str().unwrap_or_default()
        ),
    );
    md += &row(
        "Valid JSON",
        format!(
            "{} of {}",
            qwen4.summary()["validJson"],
            qwen4.replies.len()
        ),
        format!(
            "{} of {}",
            qwen38.summary()["validJson"],
            qwen38.replies.len()
        ),
    );
    md += &row("Mean decode speed", speed(qwen4), speed(qwen38));
    md += &row(
        "Proposers",
        qwen4.summary()["proposers"].to_string(),
        qwen38.summary()["proposers"].to_string(),
    );
    md += &row(
        "Block draft",
        qwen4.draft.to_string(),
        qwen38.draft.to_string(),
    );
    if !qwen4.gpu_memory.is_null() || !qwen38.gpu_memory.is_null() {
        let peak = |run: &CompareRun| {
            format!(
                "{} MiB peak, {} MiB above the {} MiB before the load",
                run.gpu_memory["peakMib"],
                run.gpu_memory["peakDeltaMib"],
                run.gpu_memory["baselineMib"]
            )
        };
        md += &row("GPU memory", peak(qwen4), peak(qwen38));
    }
    for (index, image) in images.iter().enumerate() {
        let (a, b) = (&qwen4.replies[index], &qwen38.replies[index]);
        md += &format!(
            "\n## {}. {}\n\n`{}` — {}\n\n| | Qwen4-35B-A3B | Qwen3.8-27B |\n|---|---|---|\n",
            index + 1,
            image.id,
            image.path,
            image.source
        );
        let decode = |reply: &CompareReply| {
            format!(
                "{} · {} · {} tokens",
                reply
                    .tokens_per_second()
                    .map_or_else(|| "untimed".to_owned(), |s| format!("{s:.1} tok/s")),
                reply.decode["proposer"].as_str().unwrap_or("no proposer"),
                reply.decode["generatedTokens"],
            )
        };
        md += &row("Valid JSON", a.valid().to_string(), b.valid().to_string());
        md += &row("Decode", decode(a), decode(b));
        for (slot, name) in DESCRIBE_FIELDS.iter().enumerate() {
            let text = |reply: &CompareReply| match &reply.fields {
                Some(fields) => fields[slot].clone(),
                None if slot == 0 => format!(
                    "{} — raw reply: {}",
                    reply.error.as_deref().unwrap_or("no reply"),
                    reply.raw.as_deref().unwrap_or("")
                ),
                None => String::new(),
            };
            md += &row(name, text(a), text(b));
        }
    }
    md
}

/// AT2 (Qwen4's valid-JSON share is no lower than Qwen3.8's) and AT3 (Qwen4's mean decode speed is
/// higher; a model with no timed reply fails it), and the record of both.
fn comparison_verdict(qwen4: &CompareRun, qwen38: &CompareRun) -> (bool, bool, Value) {
    let at2 = qwen4.valid_share() >= qwen38.valid_share();
    let at3 = matches!(
        (qwen4.mean_tokens_per_second(), qwen38.mean_tokens_per_second()),
        (Some(a), Some(b)) if a > b
    );
    let label = |pass: bool| if pass { "pass" } else { "fail" };
    let verdict = json!({
        "at2": {
            "result": label(at2),
            "rule": "Qwen4 valid-JSON share >= Qwen3.8-27B valid-JSON share",
            "qwen4": qwen4.valid_share(),
            "qwen38": qwen38.valid_share(),
        },
        "at3": {
            "result": label(at3),
            "rule": "Qwen4 mean decode tok/s > Qwen3.8-27B mean decode tok/s",
            "qwen4": qwen4.mean_tokens_per_second(),
            "qwen38": qwen38.mean_tokens_per_second(),
        },
    });
    (at2, at3, verdict)
}

/// The comparison body both backends run (see the section note).
async fn run_describer_comparison(backend: &str) {
    // The worker's stdout event sink, so each `describe_generation_stats` line lands in the log.
    sceneworks_core::observability::init_logging();
    let tier = requested_tier();
    let images: Vec<(CompareImage, image::DynamicImage)> = compare_images()
        .into_iter()
        .map(|image| {
            let decoded = crate::image_decode::decode_image_any(&image.absolute)
                .unwrap_or_else(|error| panic!("{} decodes: {error}", image.path));
            (image, decoded)
        })
        .collect();
    let hf_hub_cache = PathBuf::from(
        std::env::var("HF_HUB_CACHE").expect("set $HF_HUB_CACHE to the real-weights hub"),
    );
    assert!(
        hf_hub_cache.is_dir(),
        "HF_HUB_CACHE is not a directory: {}",
        hf_hub_cache.display()
    );
    let temp = tempfile::tempdir().expect("comparison tempdir creates");
    let settings = Settings::for_test(temp.path().join("data"));
    let mut runs = Vec::with_capacity(COMPARED.len());
    for describer in COMPARED {
        runs.push(describe_comparison_set(describer, &tier, &settings, &images).await);
        // The next describer loads alone, as the refine cache's evict-before-load would do anyway.
        crate::refine_model_cache::evict_resident_refiner()
            .await
            .expect("the describer evicts");
        // Production follows the eviction with MLX's `clear_cache`
        // (`cache_thread::release_backend_cache_after_evict`), which test builds compile out. Without
        // it the evicted describer's buffers stay in MLX's allocator cache, which the next load's
        // admission does not count as available: a 128 GB Mac refused Qwen3.8 bf16 after Qwen4 bf16.
        #[cfg(target_os = "macos")]
        crate::inference_runtime::mlx::clear_cache();
    }
    let [qwen4, qwen38] = runs.as_slice() else {
        unreachable!("two describers")
    };
    let (at2, at3, verdict) = comparison_verdict(qwen4, qwen38);
    let image_rows: Vec<Value> = images
        .iter()
        .enumerate()
        .map(|(index, (image, decoded))| {
            json!({
                "id": image.id,
                "path": image.path,
                "source": image.source,
                "width": decoded.width(),
                "height": decoded.height(),
                "qwen4": qwen4.replies[index].evidence(),
                "qwen38": qwen38.replies[index].evidence(),
            })
        })
        .collect();
    let test_fqn = std::thread::current()
        .name()
        .unwrap_or("describer_comparison")
        .to_owned();
    let evidence = json!({
        "schemaVersion": 1,
        "test_fqn": test_fqn,
        "backend": backend,
        "tier": tier,
        "request": {
            "instruction": "the describer's default (DescribePrompt::for_instruction(model, None))",
            "reviewMode": "fast",
            "exclusions": [],
            "speculative": "auto, checked linearly, with the installed block draft auto prefers",
            "batching": "one image per request",
        },
        "verdict": verdict,
        "models": { "qwen4": qwen4.summary(), "qwen38": qwen38.summary() },
        "images": image_rows,
    });
    eprintln!("COMPARE_VERDICT {verdict}");
    if let Some(output_dir) = std::env::var_os("MODEL_PROOF_OUTPUT_DIR") {
        let output_dir = PathBuf::from(output_dir);
        assert!(output_dir.is_absolute() && output_dir.is_dir());
        let write = |name: &str, bytes: &[u8]| {
            use std::io::Write as _;
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(output_dir.join(name))
                .and_then(|mut file| file.write_all(bytes))
                .unwrap_or_else(|error| panic!("write {name}: {error}"));
        };
        write(
            "comparison.json",
            &serde_json::to_vec_pretty(&evidence).expect("the evidence serializes"),
        );
        let originals: Vec<CompareImage> = images.into_iter().map(|(image, _)| image).collect();
        write(
            "comparison.md",
            comparison_markdown(backend, &tier, &originals, &runs, &verdict).as_bytes(),
        );
    }
    // The CUDA guard samples the card as soon as this process exits (see the smoke above).
    if cfg!(not(target_os = "macos")) {
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
    assert!(
        at2 && at3,
        "SW-F394 acceptance not met (evidence written): {verdict}"
    );
    eprintln!("MODEL_INFERENCE_BODY_COMPLETED {test_fqn}");
}

#[cfg(not(target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "real-weight describer comparison (SW-F394 AT2/AT3); needs both describers' pinned Candle tier under HF_HUB_CACHE and a CUDA device"]
async fn describer_comparison_on_cuda() {
    run_describer_comparison("candle-cuda").await;
}

#[cfg(target_os = "macos")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "real-weight describer comparison (SW-F394 AT2/AT3); needs both describers' pinned MLX tier under HF_HUB_CACHE"]
async fn describer_comparison_on_mlx() {
    run_describer_comparison("mlx").await;
}

/// The verdicts and the side-by-side file, from replies made up here (no model): a parse failure
/// shows its raw reply, speeds are per-reply means, and a model with no timed reply fails AT3.
#[test]
fn the_comparison_verdict_and_side_by_side_file_read_the_replies() {
    let reply = |valid: bool, tok_s: Option<f64>, text: &str| CompareReply {
        raw: Some(text.to_owned()),
        error: (!valid).then(|| "invalid JSON: expected value".to_owned()),
        fields: valid
            .then(|| std::array::from_fn(|slot| format!("{text} {}", DESCRIBE_FIELDS[slot]))),
        decode: json!({
            "proposer": "block_draft",
            "generatedTokens": 100,
            "decodeSeconds": tok_s.map(|speed| 100.0 / speed),
            "decodeTokensPerSecond": tok_s,
        }),
        wall_seconds: 1.0,
    };
    let run = |replies: Vec<CompareReply>| CompareRun {
        snapshot: json!({ "model": "m", "repo": "a/b", "revision": "r" }),
        weights_dir: PathBuf::from("/hub/a"),
        draft: Value::Null,
        decisions: vec![json!({
            "backend": "Mlx", "format": "dflash2", "prefer": false,
            "reason": "run 1: DFlash2 loses to MTP",
        })],
        gpu_memory: json!({ "baselineMib": 1000, "peakMib": 30000, "peakDeltaMib": 29000 }),
        warmup_seconds: 1.0,
        replies,
    };
    let qwen4 = run(vec![
        reply(true, Some(90.0), "fox|one"),
        reply(true, Some(110.0), "apple"),
    ]);
    let qwen38 = run(vec![
        reply(true, Some(40.0), "fox two"),
        reply(false, None, "{broken"),
    ]);
    let (at2, at3, verdict) = comparison_verdict(&qwen4, &qwen38);
    assert!(at2 && at3, "{verdict}");
    assert_eq!(verdict["at3"]["qwen4"], 100.0);
    assert_eq!(verdict["at3"]["qwen38"], 40.0);
    assert_eq!(qwen38.summary()["validJsonShare"], 0.5);
    // Equal shares pass AT2; no timed reply on either side fails AT3.
    let untimed = run(vec![reply(true, None, "x"), reply(true, None, "y")]);
    let (at2, at3, _) = comparison_verdict(&untimed, &qwen4);
    assert!(at2 && !at3);

    let images: Vec<CompareImage> = ["one", "two"]
        .into_iter()
        .map(|id| CompareImage {
            id: id.to_owned(),
            path: format!("{id}.png"),
            source: "made up".to_owned(),
            absolute: PathBuf::from(format!("/{id}.png")),
        })
        .collect();
    let runs = [qwen4, qwen38];
    let md = comparison_markdown("mlx", "q4", &images, &runs, &verdict);
    assert!(md.contains("**AT2** (Qwen4 valid-JSON share >= Qwen3.8): **pass**"));
    assert!(
        md.contains("| description | fox\\|one description | fox two description |"),
        "{md}"
    );
    assert!(md.contains("invalid JSON: expected value — raw reply: {broken"));
    assert!(md.contains("| Mean decode speed | 100.0 tok/s | 40.0 tok/s |"));
    // The baseline and batching notes, each model's decision rows, and the card's peak.
    assert!(md.contains("Qwen3.8-27B's baseline is therefore its production `auto` choice at q4"));
    assert!(md.contains("batches of 8, and a batch decodes without a proposer"));
    assert!(md.contains("- Qwen3.8-27B, Mlx dflash2: auto keeps MTP — run 1: DFlash2 loses to MTP"));
    assert!(md
        .contains("| GPU memory | 30000 MiB peak, 29000 MiB above the 1000 MiB before the load |"));
}

/// The decision rows the comparison cites come from the engine's table for this backend: each
/// describer has one row per block-draft format at every tier, and Qwen4 prefers its draft at
/// every tier it was measured at.
#[test]
fn the_comparison_cites_the_engines_decision_rows() {
    for tier in ["q4", "q8", "bf16"] {
        for describer in COMPARED {
            let rows = crate::block_draft::auto_decision_rows(describer, tier);
            assert_eq!(rows.len(), 2, "{tier} {}", describer.model_id);
        }
        let qwen4 = crate::block_draft::auto_decision_rows(&QWEN4_35B_A3B_DESCRIBER, tier);
        assert!(
            qwen4.iter().any(|row| row["format"] == "dflash2"
                && row["prefer"] == true
                && row["reason"].is_string()),
            "{tier}: {qwen4:?}"
        );
    }
}

// ---- SW-F397 AT2: Gemma 4 (31B, 26B-A4B, Google 31B at BF16) vs Qwen4 & Qwen3.8 ----------------
//
// `gemma4_describer_comparison_on_cuda` / `gemma4_describer_comparison_on_mlx` describe the same
// 20 repository images (`tests/fixtures/describer-compare/images.json`) with:
//   1. `vision_describe_gemma4_31b` (huihui 31B, 560-token budget, `speculative: auto`)
//   2. `vision_describe_gemma4_26b_a4b` (huihui 26B-A4B, 560-token budget, `speculative: auto`)
//   3. At `bf16` only: `google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475`
//      (Google's original 31B at BF16, 560-token budget, `speculative: auto` with
//      `google/gemma-4-31B-it-assistant`)
//   4. `vision_describe_qwen4_35b_a3b` (Qwen4-35B-A3B, `speculative: auto`)
//   5. `vision_describe_qwen3_8_27b` (Qwen3.8-27B, `speculative: auto`)
//
// While each huihui Gemma 4 model is already resident in memory (zero extra model loads), it also
// describes the first 5 images across every D2 reference soft-token budget `[70, 140, 280, 560,
// 1120]`, reusing the 560-token replies from the 20-image sweep without re-running them.
//
// AT2 passes when every Gemma 4 model's valid-JSON share over the 20 images is >= Qwen4's.

const GOOGLE_GEMMA4_31B_REPO: &str = "google/gemma-4-31B-it";
const GOOGLE_GEMMA4_31B_REVISION: &str = "842da3794eaa0b77d5f08bae87a17459d91ff475";
const GOOGLE_GEMMA4_31B_BF16_FILES: [&str; 8] = [
    "config.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "model-*.safetensors",
];
const GEMMA4_BUDGET_SUBSET_IMAGES: usize = 5;
const GEMMA4_BUDGET_SUBSET_TOKENS: [u32; 5] = [70, 140, 280, 560, 1120];
const GEMMA4_DEFAULT_BUDGET_TOKENS: u32 = 560;

#[derive(Clone, Copy)]
struct Gemma4CompareEntry {
    key: &'static str,
    label: &'static str,
    describer: &'static TieredDescriber,
    upstream_override: Option<(&'static str, &'static str)>,
    is_gemma4: bool,
    run_budget_subset: bool,
}

fn gemma4_compare_entries(tier: &str) -> Vec<Gemma4CompareEntry> {
    let mut entries = vec![
        Gemma4CompareEntry {
            key: "gemma4_31b",
            label: "Gemma 4 31B (huihui)",
            describer: &GEMMA4_31B_DESCRIBER,
            upstream_override: None,
            is_gemma4: true,
            run_budget_subset: true,
        },
        Gemma4CompareEntry {
            key: "gemma4_26b_a4b",
            label: "Gemma 4 26B-A4B (huihui)",
            describer: &GEMMA4_26B_A4B_DESCRIBER,
            upstream_override: None,
            is_gemma4: true,
            run_budget_subset: true,
        },
    ];
    if tier == "bf16" {
        entries.push(Gemma4CompareEntry {
            key: "google_gemma4_31b",
            label: "Gemma 4 31B (Google)",
            describer: &GEMMA4_31B_DESCRIBER,
            upstream_override: Some((GOOGLE_GEMMA4_31B_REPO, GOOGLE_GEMMA4_31B_REVISION)),
            is_gemma4: true,
            run_budget_subset: false,
        });
    }
    entries.push(Gemma4CompareEntry {
        key: "qwen4",
        label: "Qwen4-35B-A3B",
        describer: &QWEN4_35B_A3B_DESCRIBER,
        upstream_override: None,
        is_gemma4: false,
        run_budget_subset: false,
    });
    entries.push(Gemma4CompareEntry {
        key: "qwen38",
        label: "Qwen3.8-27B",
        describer: &QWEN38_27B_DESCRIBER,
        upstream_override: None,
        is_gemma4: false,
        run_budget_subset: false,
    });
    entries
}

fn gemma4_compare_snapshot(entry: &Gemma4CompareEntry, tier: &str) -> Value {
    if let Some((repo, revision)) = entry.upstream_override {
        let relative = PathBuf::from(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots")
            .join(revision);
        let drafts: Vec<Value> = block_draft_rows(entry.describer.model_id)
            .into_iter()
            .map(|row| json!({ "repo": row.repo, "revision": row.revision, "files": row.files }))
            .collect();
        return json!({
            "key": entry.key,
            "label": entry.label,
            "model": entry.label,
            "modelId": entry.key,
            "repo": repo,
            "revision": revision,
            "relativeDir": relative.to_string_lossy().replace('\\', "/"),
            "files": GOOGLE_GEMMA4_31B_BF16_FILES,
            "blockDrafts": drafts,
            "budgetSubset": entry.run_budget_subset,
        });
    }
    let mut snapshot = compare_snapshot(entry.describer, tier);
    snapshot["key"] = json!(entry.key);
    snapshot["label"] = json!(entry.label);
    snapshot["budgetSubset"] = json!(entry.run_budget_subset);
    snapshot
}

fn gemma4_entry_weights_dir(
    settings: &Settings,
    entry: &Gemma4CompareEntry,
    tier: &str,
) -> Result<PathBuf, String> {
    if let Some((repo, revision)) = entry.upstream_override {
        let snapshot =
            crate::model_jobs::huggingface_pinned_snapshot_dir(&settings.data_dir, repo, revision)
                .ok_or_else(|| format!("{repo}@{revision} is not installed under HF_HUB_CACHE"))?;
        let files: Vec<String> = GOOGLE_GEMMA4_31B_BF16_FILES
            .iter()
            .map(|file| (*file).to_owned())
            .collect();
        if !sceneworks_core::dataset_batch_describe::tier_snapshot_holds(&snapshot, &files) {
            return Err(format!(
                "{repo}@{revision} snapshot is incomplete under {}",
                snapshot.display()
            ));
        }
        return Ok(snapshot);
    }
    tiered_describer_weights_dir(settings, entry.describer, tier).map_err(|e| e.to_string())
}

/// macOS process RSS sampler for per-model peak visibility alongside the external `tree_guard.py`
/// `ri_lifetime_max_phys_footprint` guard. Does nothing on non-macOS (where `CardPeak` polls
/// `nvidia-smi`).
struct ProcessPeak {
    #[cfg(target_os = "macos")]
    sampler: Option<(
        u64,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
        std::thread::JoinHandle<u64>,
    )>,
}

impl ProcessPeak {
    fn start() -> Self {
        #[cfg(target_os = "macos")]
        {
            use std::sync::{
                atomic::{AtomicBool, Ordering},
                Arc,
            };
            let sampler = gen_core_telemetry::host_process_rss_bytes().map(|baseline| {
                let stop = Arc::new(AtomicBool::new(false));
                let handle = {
                    let stop = Arc::clone(&stop);
                    std::thread::spawn(move || {
                        let mut peak = baseline;
                        while !stop.load(Ordering::Relaxed) {
                            if let Some(rss) = gen_core_telemetry::host_process_rss_bytes() {
                                peak = peak.max(rss);
                            }
                            std::thread::sleep(std::time::Duration::from_millis(100));
                        }
                        peak
                    })
                };
                (baseline, stop, handle)
            });
            Self { sampler }
        }
        #[cfg(not(target_os = "macos"))]
        Self {}
    }

    fn finish(self) -> Value {
        #[cfg(target_os = "macos")]
        {
            use std::sync::atomic::Ordering;
            let Some((baseline, stop, handle)) = self.sampler else {
                return json!({ "method": "external tree_guard.py root_lifetime_max" });
            };
            stop.store(true, Ordering::Relaxed);
            let peak = handle.join().expect("the process memory sampler joins");
            let mib = |bytes: u64| bytes / (1024 * 1024);
            json!({
                "baselineMib": mib(baseline),
                "peakMib": mib(peak),
                "peakDeltaMib": mib(peak.saturating_sub(baseline)),
                "method": "gen_core_telemetry::host_process_rss_bytes polled every 100 ms; external tree_guard.py records process-tree phys_footprint high-water",
            })
        }
        #[cfg(not(target_os = "macos"))]
        Value::Null
    }
}

/// One model's AT2 comparison result, including optional 5-image soft-token budget sweep.
struct Gemma4ModelRun {
    key: &'static str,
    label: &'static str,
    is_gemma4: bool,
    run: CompareRun,
    process_memory: Value,
    /// `(soft_token_budget, replies_for_first_5_images)` in `GEMMA4_BUDGET_SUBSET_TOKENS` order.
    budget_sweep: Vec<(u32, Vec<CompareReply>)>,
}

impl Gemma4ModelRun {
    fn summary(&self) -> Value {
        let mut summary = self.run.summary();
        summary["key"] = json!(self.key);
        summary["label"] = json!(self.label);
        summary["isGemma4"] = json!(self.is_gemma4);
        summary["processMemory"] = self.process_memory.clone();
        if !self.budget_sweep.is_empty() {
            let budgets: serde_json::Map<String, Value> = self
                .budget_sweep
                .iter()
                .map(|(budget, replies)| {
                    let valid = replies.iter().filter(|r| r.valid()).count();
                    let speeds: Vec<f64> = replies
                        .iter()
                        .filter_map(CompareReply::tokens_per_second)
                        .collect();
                    let mean_tok_s = (!speeds.is_empty())
                        .then(|| speeds.iter().sum::<f64>() / speeds.len() as f64);
                    (
                        budget.to_string(),
                        json!({
                            "replies": replies.len(),
                            "validJson": valid,
                            "validJsonShare": if replies.is_empty() { 0.0 } else { valid as f64 / replies.len() as f64 },
                            "meanDecodeTokensPerSecond": mean_tok_s,
                        }),
                    )
                })
                .collect();
            summary["budgetSubset"] = Value::Object(budgets);
        }
        summary
    }
}

/// Parse one describe reply into a [`CompareReply`], consuming the fresh per-reply decode tally.
fn build_compare_reply(
    vision: &VisionCaptionerDescriber,
    reply: Result<String, String>,
    wall_seconds: f64,
) -> CompareReply {
    let decode = vision
        .decode_record()
        .expect("a tiered describer records its decode")["describe"]
        .clone();
    let (raw, error, fields) = match reply {
        Ok(raw) => match vision.parse(&raw) {
            Ok(parsed) => (Some(raw), None, Some(parsed.fields)),
            Err(error) => (Some(raw), Some(format!("invalid JSON: {error}")), None),
        },
        Err(error) => (None, Some(error), None),
    };
    CompareReply {
        raw,
        error,
        fields,
        decode,
        wall_seconds,
    }
}

/// Describe the 20 images (and for huihui Gemma 4 models, the 5-image soft-token budget subset
/// while still resident in memory) for one entry of `compare_gemma4`.
async fn describe_gemma4_entry(
    entry: &Gemma4CompareEntry,
    tier: &str,
    settings: &Settings,
    images: &[(CompareImage, image::DynamicImage)],
) -> Gemma4ModelRun {
    let snapshot = gemma4_compare_snapshot(entry, tier);
    let weights_dir = gemma4_entry_weights_dir(settings, entry, tier)
        .unwrap_or_else(|error| panic!("{} ({tier}) resolves: {error}", entry.label));
    let relative = snapshot["relativeDir"]
        .as_str()
        .expect("a relative dir")
        .to_owned();
    assert!(
        weights_dir.ends_with(&relative),
        "{} ({tier}) resolved to {} instead of pinned snapshot {relative}",
        entry.label,
        weights_dir.display()
    );
    let draft = crate::block_draft::installed_block_draft(
        &settings.data_dir,
        entry.describer.model_id,
        Some(tier),
    );
    let draft_record = draft_evidence(draft.as_ref());
    let decisions = crate::block_draft::auto_decision_rows(entry.describer, tier);
    let card = CardPeak::start();
    let process = ProcessPeak::start();
    let model = DescribeModel::Tiered(entry.describer);
    let mut vision = VisionCaptionerDescriber::new(
        model,
        weights_dir.clone(),
        format!("sw-f397-compare-{}", entry.key),
    )
    .with_block_draft(draft);
    let (prompt, _) = DescribePrompt::for_instruction(model, None);
    let started = std::time::Instant::now();
    vision
        .describe(synthetic_scene(512, 384), &prompt, CancelFlag::new())
        .await
        .unwrap_or_else(|error| panic!("{} loads: {error}", entry.label))
        .unwrap_or_else(|error| panic!("{} warm-up generates: {error}", entry.label));
    let warmup_seconds = started.elapsed().as_secs_f64();
    eprintln!(
        "COMPARE_GEMMA4 warmup model={} tier={tier} wall_s={warmup_seconds:.1} draft={draft_record}",
        entry.key
    );
    let mut replies = Vec::with_capacity(images.len());
    for (image, decoded) in images {
        vision.decode = crate::block_draft::DescribeDecode::shared(entry.describer.no_block_draft);
        let started = std::time::Instant::now();
        let raw_reply = vision
            .describe(decoded.clone(), &prompt, CancelFlag::new())
            .await
            .unwrap_or_else(|error| panic!("{} stays loaded: {error}", entry.label));
        let reply = build_compare_reply(&vision, raw_reply, started.elapsed().as_secs_f64());
        eprintln!(
            "COMPARE_GEMMA4 model={} tier={tier} budget={} image={} valid_json={} tok_s={:?} proposer={} accepted={:?} wall_s={:.1}",
            entry.key,
            entry.describer.image_soft_token_budget.unwrap_or(0),
            image.id,
            reply.valid(),
            reply.tokens_per_second(),
            reply.decode["proposer"],
            reply.decode["acceptedTokensPerPass"].as_f64(),
            reply.wall_seconds,
        );
        replies.push(reply);
    }
    let mut budget_sweep = Vec::new();
    if entry.run_budget_subset {
        let subset_len = GEMMA4_BUDGET_SUBSET_IMAGES.min(images.len());
        for budget in GEMMA4_BUDGET_SUBSET_TOKENS {
            if budget == GEMMA4_DEFAULT_BUDGET_TOKENS {
                budget_sweep.push((budget, replies[..subset_len].to_vec()));
                continue;
            }
            let typed_budget = gen_core::core_llm::gemma4::ImageSoftTokenBudget::try_from(budget)
                .unwrap_or_else(|error| {
                    panic!("invalid Gemma 4 soft-token budget {budget}: {error}")
                });
            let mut budget_replies = Vec::with_capacity(subset_len);
            for (image, decoded) in &images[..subset_len] {
                vision.decode =
                    crate::block_draft::DescribeDecode::shared(entry.describer.no_block_draft);
                let started = std::time::Instant::now();
                let raw_reply = vision
                    .describe_with_soft_token_budget(
                        decoded.clone(),
                        &prompt,
                        typed_budget,
                        CancelFlag::new(),
                    )
                    .await
                    .unwrap_or_else(|error| {
                        panic!("{} stays loaded for budget {budget}: {error}", entry.label)
                    });
                let reply =
                    build_compare_reply(&vision, raw_reply, started.elapsed().as_secs_f64());
                eprintln!(
                    "COMPARE_GEMMA4_BUDGET model={} tier={tier} budget={budget} image={} valid_json={} tok_s={:?} wall_s={:.1}",
                    entry.key,
                    image.id,
                    reply.valid(),
                    reply.tokens_per_second(),
                    reply.wall_seconds,
                );
                budget_replies.push(reply);
            }
            budget_sweep.push((budget, budget_replies));
        }
    }
    Gemma4ModelRun {
        key: entry.key,
        label: entry.label,
        is_gemma4: entry.is_gemma4,
        run: CompareRun {
            snapshot,
            weights_dir,
            draft: draft_record,
            decisions,
            gpu_memory: card.finish(),
            warmup_seconds,
            replies,
        },
        process_memory: process.finish(),
        budget_sweep,
    }
}

/// SW-F397 AT2 verdict: every Gemma 4 model in `runs` must achieve a valid-JSON share over the 20
/// images at least as high as Qwen4-35B-A3B's.
fn gemma4_comparison_verdict(runs: &[Gemma4ModelRun]) -> (bool, Value) {
    let qwen4 = runs
        .iter()
        .find(|entry| entry.key == "qwen4")
        .expect("AT2 comparison includes Qwen4-35B-A3B");
    let qwen4_share = qwen4.run.valid_share();
    let label = |pass: bool| if pass { "pass" } else { "fail" };
    let mut all_pass = true;
    let mut checked = serde_json::Map::new();
    let mut gemma4_count = 0usize;
    for model in runs.iter().filter(|entry| entry.is_gemma4) {
        gemma4_count += 1;
        let share = model.run.valid_share();
        let pass = share >= qwen4_share;
        all_pass &= pass;
        checked.insert(
            model.key.to_owned(),
            json!({
                "label": model.label,
                "validJsonShare": share,
                "result": label(pass),
            }),
        );
    }
    assert!(gemma4_count > 0, "AT2 comparison includes Gemma 4 models");
    let verdict = json!({
        "at2": {
            "result": label(all_pass),
            "rule": "each Gemma 4 model valid-JSON share >= Qwen4-35B-A3B valid-JSON share",
            "qwen4": qwen4_share,
            "models": checked,
        }
    });
    (all_pass, verdict)
}

fn md_table_row(label: &str, cells: &[String]) -> String {
    let mut line = format!("| {label} |");
    for cell in cells {
        line += &format!(" {} |", md_cell(cell));
    }
    line.push('\n');
    line
}

fn md_table_header(columns: &[&str]) -> String {
    let mut out = String::from("| |");
    let mut sep = String::from("|---|");
    for col in columns {
        out += &format!(" {col} |");
        sep += "---|";
    }
    out.push('\n');
    out.push_str(&sep);
    out.push('\n');
    out
}

/// Side-by-side markdown report for SW-F397 AT2: summary across all 4 (or 5 at bf16) models,
/// per-image field-by-field comparison for all 20 images, and the 5-image soft-token budget
/// comparison (`70 / 140 / 280 / 560 / 1120`) for both huihui Gemma 4 models.
fn gemma4_comparison_markdown(
    backend: &str,
    tier: &str,
    images: &[CompareImage],
    runs: &[Gemma4ModelRun],
    verdict: &Value,
) -> String {
    let columns: Vec<&str> = runs.iter().map(|entry| entry.label).collect();
    let mut md = format!(
        "# Gemma 4 (31B, 26B-A4B) vs Qwen4-35B-A3B & Qwen3.8-27B describer, {backend} {tier} (SW-F397 AT2)\n\n\
         Production dataset-describe request (default instruction, JSON output contract, Fast mode, \
         560-token image budget for Gemma 4, `speculative: auto`), one image at a time.\n\n\
         - **AT2** (each Gemma 4 valid-JSON share >= Qwen4-35B-A3B): **{}**\n",
        verdict["at2"]["result"].as_str().unwrap_or_default(),
    );
    if let Some(models) = verdict["at2"]["models"].as_object() {
        for (key, row) in models {
            md += &format!(
                "  - {} (`{key}`): **{}** (valid-JSON share {:.1}% vs Qwen4 {:.1}%)\n",
                row["label"].as_str().unwrap_or(key),
                row["result"].as_str().unwrap_or_default(),
                row["validJsonShare"].as_f64().unwrap_or(0.0) * 100.0,
                verdict["at2"]["qwen4"].as_f64().unwrap_or(0.0) * 100.0,
            );
        }
    }
    md += "\n## Summary\n\n";
    md += &md_table_header(&columns);
    md += &md_table_row(
        "Snapshot",
        &runs
            .iter()
            .map(|entry| {
                format!(
                    "{}@{}",
                    entry.run.snapshot["repo"].as_str().unwrap_or_default(),
                    entry.run.snapshot["revision"].as_str().unwrap_or_default()
                )
            })
            .collect::<Vec<_>>(),
    );
    md += &md_table_row(
        "Valid JSON",
        &runs
            .iter()
            .map(|entry| {
                format!(
                    "{} of {} ({:.1}%)",
                    entry.run.summary()["validJson"],
                    entry.run.replies.len(),
                    entry.run.valid_share() * 100.0
                )
            })
            .collect::<Vec<_>>(),
    );
    md += &md_table_row(
        "Mean decode speed",
        &runs
            .iter()
            .map(|entry| {
                entry
                    .run
                    .mean_tokens_per_second()
                    .map_or_else(|| "n/a".to_owned(), |speed| format!("{speed:.1} tok/s"))
            })
            .collect::<Vec<_>>(),
    );
    md += &md_table_row(
        "Proposers",
        &runs
            .iter()
            .map(|entry| entry.run.summary()["proposers"].to_string())
            .collect::<Vec<_>>(),
    );
    md += &md_table_row(
        "Mean accepted tokens/pass",
        &runs
            .iter()
            .map(|entry| {
                entry
                    .run
                    .mean_accepted_tokens_per_pass()
                    .map_or_else(|| "n/a".to_owned(), |acc| format!("{acc:.2}"))
            })
            .collect::<Vec<_>>(),
    );
    md += &md_table_row(
        "Draft",
        &runs
            .iter()
            .map(|entry| entry.run.draft.to_string())
            .collect::<Vec<_>>(),
    );
    if runs
        .iter()
        .any(|entry| !entry.run.gpu_memory.is_null() || !entry.process_memory.is_null())
    {
        md += &md_table_row(
            "Peak memory",
            &runs
                .iter()
                .map(|entry| {
                    let mem = if !entry.run.gpu_memory.is_null() {
                        &entry.run.gpu_memory
                    } else {
                        &entry.process_memory
                    };
                    if mem["peakMib"].is_u64() {
                        format!(
                            "{} MiB peak (+{} MiB above {} MiB baseline)",
                            mem["peakMib"], mem["peakDeltaMib"], mem["baselineMib"]
                        )
                    } else {
                        "external guard".to_owned()
                    }
                })
                .collect::<Vec<_>>(),
        );
    }

    let format_decode = |reply: &CompareReply| {
        let speed = reply
            .tokens_per_second()
            .map_or_else(|| "untimed".to_owned(), |s| format!("{s:.1} tok/s"));
        let proposer = reply.decode["proposer"].as_str().unwrap_or("no proposer");
        let accepted = reply.decode["acceptedTokensPerPass"]
            .as_f64()
            .map(|acc| format!(" · {acc:.2} acc/pass"))
            .unwrap_or_default();
        format!(
            "{speed} · {proposer}{accepted} · {} tokens · {:.1}s",
            reply.decode["generatedTokens"], reply.wall_seconds
        )
    };
    let field_cell = |reply: &CompareReply, slot: usize| match &reply.fields {
        Some(fields) => fields[slot].clone(),
        None if slot == 0 => format!(
            "{} — raw reply: {}",
            reply.error.as_deref().unwrap_or("no reply"),
            reply.raw.as_deref().unwrap_or("")
        ),
        None => String::new(),
    };

    for (index, image) in images.iter().enumerate() {
        md += &format!(
            "\n## {}. {}\n\n`{}` — {}\n\n",
            index + 1,
            image.id,
            image.path,
            image.source
        );
        md += &md_table_header(&columns);
        md += &md_table_row(
            "Valid JSON",
            &runs
                .iter()
                .map(|entry| entry.run.replies[index].valid().to_string())
                .collect::<Vec<_>>(),
        );
        md += &md_table_row(
            "Decode",
            &runs
                .iter()
                .map(|entry| format_decode(&entry.run.replies[index]))
                .collect::<Vec<_>>(),
        );
        for (slot, name) in DESCRIBE_FIELDS.iter().enumerate() {
            md += &md_table_row(
                name,
                &runs
                    .iter()
                    .map(|entry| field_cell(&entry.run.replies[index], slot))
                    .collect::<Vec<_>>(),
            );
        }
    }

    let swept: Vec<&Gemma4ModelRun> = runs
        .iter()
        .filter(|entry| !entry.budget_sweep.is_empty())
        .collect();
    if !swept.is_empty() {
        md += "\n## 5-Image Soft-Token Budget Comparison (D2: 70 / 140 / 280 / 560 / 1120)\n\n\
               The first 5 images run across every reference Gemma 4 soft-token budget while each \
               model stays resident in memory (560 reuses the main sweep above).\n";
        for entry in swept {
            let budget_headers: Vec<String> = entry
                .budget_sweep
                .iter()
                .map(|(budget, _)| format!("{budget} tokens"))
                .collect();
            let header_refs: Vec<&str> = budget_headers.iter().map(String::as_str).collect();
            let subset_len = entry
                .budget_sweep
                .first()
                .map_or(0, |(_, replies)| replies.len());
            md += &format!("\n### {} — budget sweep\n", entry.label);
            for (index, image) in images.iter().take(subset_len).enumerate() {
                md += &format!("\n#### {}. {} (`{}`)\n\n", index + 1, image.id, image.path);
                md += &md_table_header(&header_refs);
                md += &md_table_row(
                    "Valid JSON",
                    &entry
                        .budget_sweep
                        .iter()
                        .map(|(_, replies)| replies[index].valid().to_string())
                        .collect::<Vec<_>>(),
                );
                md += &md_table_row(
                    "Decode",
                    &entry
                        .budget_sweep
                        .iter()
                        .map(|(_, replies)| format_decode(&replies[index]))
                        .collect::<Vec<_>>(),
                );
                for (slot, name) in DESCRIBE_FIELDS.iter().enumerate() {
                    md += &md_table_row(
                        name,
                        &entry
                            .budget_sweep
                            .iter()
                            .map(|(_, replies)| field_cell(&replies[index], slot))
                            .collect::<Vec<_>>(),
                    );
                }
            }
        }
    }
    md
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "metadata-only dry run of the SW-F397 AT2 Gemma 4 describer comparison; set SCENEWORKS_QWEN38_DESCRIBER_TIER (HF_HUB_CACHE optional)"]
async fn gemma4_describer_comparison_plan() {
    let tier = requested_tier();
    let images: Vec<Value> = compare_images()
        .iter()
        .map(|image| {
            let decoded = crate::image_decode::decode_image_any(&image.absolute)
                .unwrap_or_else(|error| panic!("{} decodes: {error}", image.path));
            json!({
                "id": image.id,
                "path": image.path,
                "width": decoded.width(),
                "height": decoded.height(),
            })
        })
        .collect();
    let hub = std::env::var_os("HF_HUB_CACHE").map(PathBuf::from);
    let temp = tempfile::tempdir().expect("plan tempdir creates");
    let settings = Settings::for_test(temp.path().join("data"));
    let models: Vec<Value> = gemma4_compare_entries(&tier)
        .iter()
        .map(|entry| {
            let mut snapshot = gemma4_compare_snapshot(entry, &tier);
            if hub.is_some() {
                let installed = gemma4_entry_weights_dir(&settings, entry, &tier);
                let draft = crate::block_draft::installed_block_draft(
                    &settings.data_dir,
                    entry.describer.model_id,
                    Some(&tier),
                );
                snapshot["installed"] = json!({
                    "weightsDir": installed.as_ref().ok(),
                    "missing": installed.as_ref().err(),
                    "blockDraft": draft_evidence(draft.as_ref()),
                });
            }
            snapshot
        })
        .collect();
    let plan = json!({
        "schemaVersion": 1,
        "suite": "gemma4",
        "tier": tier,
        "platform": std::env::consts::OS,
        "hfHubCache": hub,
        "budgetSubset": {
            "imageCount": GEMMA4_BUDGET_SUBSET_IMAGES,
            "budgets": GEMMA4_BUDGET_SUBSET_TOKENS,
        },
        "images": images,
        "models": models,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&plan).expect("the plan serializes")
    );
    if let Some(output_dir) = std::env::var_os("MODEL_PROOF_OUTPUT_DIR") {
        let path = PathBuf::from(output_dir).join("comparison-plan.json");
        std::fs::write(
            &path,
            serde_json::to_vec_pretty(&plan).expect("the plan serializes"),
        )
        .expect("write the comparison plan");
    }
    eprintln!(
        "GEMMA4_COMPARISON_PLAN_COMPLETED tier={tier} images={} models={}",
        images.len(),
        models.len()
    );
}

async fn run_gemma4_describer_comparison(backend: &str) {
    sceneworks_core::observability::init_logging();
    let tier = requested_tier();
    let images: Vec<(CompareImage, image::DynamicImage)> = compare_images()
        .into_iter()
        .map(|image| {
            let decoded = crate::image_decode::decode_image_any(&image.absolute)
                .unwrap_or_else(|error| panic!("{} decodes: {error}", image.path));
            (image, decoded)
        })
        .collect();
    let hf_hub_cache = PathBuf::from(
        std::env::var("HF_HUB_CACHE").expect("set $HF_HUB_CACHE to the real-weights hub"),
    );
    assert!(
        hf_hub_cache.is_dir(),
        "HF_HUB_CACHE is not a directory: {}",
        hf_hub_cache.display()
    );
    let temp = tempfile::tempdir().expect("comparison tempdir creates");
    let settings = Settings::for_test(temp.path().join("data"));
    let entries = gemma4_compare_entries(&tier);
    let mut runs = Vec::with_capacity(entries.len());
    for entry in &entries {
        runs.push(describe_gemma4_entry(entry, &tier, &settings, &images).await);
        crate::refine_model_cache::evict_resident_refiner()
            .await
            .expect("the describer evicts");
        #[cfg(target_os = "macos")]
        crate::inference_runtime::mlx::clear_cache();
    }
    let (at2, verdict) = gemma4_comparison_verdict(&runs);
    let models_map: serde_json::Map<String, Value> = runs
        .iter()
        .map(|entry| (entry.key.to_owned(), entry.summary()))
        .collect();
    let image_rows: Vec<Value> = images
        .iter()
        .enumerate()
        .map(|(index, (image, decoded))| {
            let mut row = serde_json::Map::new();
            row.insert("id".to_owned(), json!(image.id));
            row.insert("path".to_owned(), json!(image.path));
            row.insert("source".to_owned(), json!(image.source));
            row.insert("width".to_owned(), json!(decoded.width()));
            row.insert("height".to_owned(), json!(decoded.height()));
            for entry in &runs {
                row.insert(entry.key.to_owned(), entry.run.replies[index].evidence());
            }
            Value::Object(row)
        })
        .collect();
    let budget_subset_map: serde_json::Map<String, Value> = runs
        .iter()
        .filter(|entry| !entry.budget_sweep.is_empty())
        .map(|entry| {
            let per_budget: serde_json::Map<String, Value> = entry
                .budget_sweep
                .iter()
                .map(|(budget, replies)| {
                    let rows: Vec<Value> = replies
                        .iter()
                        .enumerate()
                        .map(|(index, reply)| {
                            json!({
                                "id": images[index].0.id,
                                "path": images[index].0.path,
                                "reply": reply.evidence(),
                            })
                        })
                        .collect();
                    (budget.to_string(), json!(rows))
                })
                .collect();
            (entry.key.to_owned(), Value::Object(per_budget))
        })
        .collect();
    let test_fqn = std::thread::current()
        .name()
        .unwrap_or("gemma4_describer_comparison")
        .to_owned();
    let evidence = json!({
        "schemaVersion": 1,
        "suite": "gemma4",
        "test_fqn": test_fqn,
        "backend": backend,
        "tier": tier,
        "request": {
            "instruction": "the describer's default (DescribePrompt::for_instruction(model, None))",
            "reviewMode": "fast",
            "exclusions": [],
            "gemma4SoftTokenBudget": GEMMA4_DEFAULT_BUDGET_TOKENS,
            "gemma4BudgetSubsetImages": GEMMA4_BUDGET_SUBSET_IMAGES,
            "gemma4BudgetSubsetTokens": GEMMA4_BUDGET_SUBSET_TOKENS,
            "speculative": "auto, checked linearly, with the installed draft auto prefers",
            "batching": "one image per request",
        },
        "verdict": verdict,
        "models": models_map,
        "images": image_rows,
        "budgetSubset": budget_subset_map,
    });
    eprintln!("COMPARE_GEMMA4_VERDICT {verdict}");
    if let Some(output_dir) = std::env::var_os("MODEL_PROOF_OUTPUT_DIR") {
        let output_dir = PathBuf::from(output_dir);
        assert!(output_dir.is_absolute() && output_dir.is_dir());
        let write = |name: &str, bytes: &[u8]| {
            use std::io::Write as _;
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(output_dir.join(name))
                .and_then(|mut file| file.write_all(bytes))
                .unwrap_or_else(|error| panic!("write {name}: {error}"));
        };
        write(
            "comparison.json",
            &serde_json::to_vec_pretty(&evidence).expect("the evidence serializes"),
        );
        let originals: Vec<CompareImage> = images.into_iter().map(|(image, _)| image).collect();
        write(
            "comparison.md",
            gemma4_comparison_markdown(backend, &tier, &originals, &runs, &verdict).as_bytes(),
        );
    }
    if cfg!(not(target_os = "macos")) {
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
    assert!(
        at2,
        "SW-F397 AT2 acceptance not met (evidence written): {verdict}"
    );
    eprintln!("MODEL_INFERENCE_BODY_COMPLETED {test_fqn}");
}

#[cfg(not(target_os = "macos"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "real-weight Gemma 4 describer comparison (SW-F397 AT2); needs pinned Candle tiers under HF_HUB_CACHE and a CUDA device"]
async fn gemma4_describer_comparison_on_cuda() {
    run_gemma4_describer_comparison("candle-cuda").await;
}

#[cfg(target_os = "macos")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "real-weight Gemma 4 describer comparison (SW-F397 AT2); needs pinned MLX tiers under HF_HUB_CACHE"]
async fn gemma4_describer_comparison_on_mlx() {
    run_gemma4_describer_comparison("mlx").await;
}

#[test]
fn gemma4_comparison_plan_covers_all_models_and_budgets_per_tier() {
    use gen_core::core_llm::gemma4::ImageSoftTokenBudget;
    let subset: Vec<ImageSoftTokenBudget> = GEMMA4_BUDGET_SUBSET_TOKENS
        .into_iter()
        .map(|tokens| ImageSoftTokenBudget::try_from(tokens).expect("valid Gemma 4 budget"))
        .collect();
    assert_eq!(subset.as_slice(), ImageSoftTokenBudget::SUPPORTED);

    for tier in ["q4", "q8", "bf16"] {
        let entries = gemma4_compare_entries(tier);
        let keys: Vec<&str> = entries.iter().map(|entry| entry.key).collect();
        if tier == "bf16" {
            assert_eq!(
                keys,
                [
                    "gemma4_31b",
                    "gemma4_26b_a4b",
                    "google_gemma4_31b",
                    "qwen4",
                    "qwen38",
                ]
            );
        } else {
            assert_eq!(keys, ["gemma4_31b", "gemma4_26b_a4b", "qwen4", "qwen38"]);
        }
        for entry in &entries {
            let snapshot = gemma4_compare_snapshot(entry, tier);
            assert!(
                snapshot["files"].as_array().is_some_and(|f| !f.is_empty()),
                "{tier} {}",
                entry.key
            );
            let drafts = snapshot["blockDrafts"]
                .as_array()
                .expect("blockDrafts array");
            match entry.key {
                "gemma4_31b" | "google_gemma4_31b" => {
                    assert_eq!(drafts.len(), 1);
                    assert_eq!(drafts[0]["repo"], "google/gemma-4-31B-it-assistant");
                }
                "gemma4_26b_a4b" => assert!(drafts.is_empty(), "26B-A4B ships no draft"),
                _ => assert!(!drafts.is_empty()),
            }
            if entry.key == "google_gemma4_31b" {
                assert_eq!(snapshot["repo"], GOOGLE_GEMMA4_31B_REPO);
                assert_eq!(snapshot["revision"], GOOGLE_GEMMA4_31B_REVISION);
            }
            assert_eq!(
                entry.run_budget_subset,
                matches!(entry.key, "gemma4_31b" | "gemma4_26b_a4b")
            );
        }
    }
}

#[test]
fn gemma4_comparison_verdict_and_markdown_render_five_models_and_budget_subset() {
    let reply = |valid: bool, tok_s: Option<f64>, acc: Option<f64>, text: &str| CompareReply {
        raw: Some(text.to_owned()),
        error: (!valid).then(|| "invalid JSON: expected value".to_owned()),
        fields: valid
            .then(|| std::array::from_fn(|slot| format!("{text} {}", DESCRIBE_FIELDS[slot]))),
        decode: json!({
            "proposer": "draft_model",
            "generatedTokens": 120,
            "decodeSeconds": tok_s.map(|speed| 120.0 / speed),
            "decodeTokensPerSecond": tok_s,
            "acceptedTokensPerPass": acc,
        }),
        wall_seconds: 1.5,
    };
    let make_run = |key: &'static str,
                    label: &'static str,
                    is_gemma4: bool,
                    replies: Vec<CompareReply>,
                    budget_sweep: Vec<(u32, Vec<CompareReply>)>| {
        Gemma4ModelRun {
            key,
            label,
            is_gemma4,
            run: CompareRun {
                snapshot: json!({ "model": label, "repo": format!("org/{key}"), "revision": "rev1" }),
                weights_dir: PathBuf::from(format!("/hub/{key}")),
                draft: json!({ "repo": "google/gemma-4-31B-it-assistant" }),
                decisions: Vec::new(),
                gpu_memory: json!({ "baselineMib": 1000, "peakMib": 64000, "peakDeltaMib": 63000 }),
                warmup_seconds: 2.0,
                replies,
            },
            process_memory: Value::Null,
            budget_sweep,
        }
    };
    let sweep_for = |prefix: &str| {
        GEMMA4_BUDGET_SUBSET_TOKENS
            .into_iter()
            .map(|budget| {
                (
                    budget,
                    vec![
                        reply(
                            true,
                            Some(30.0),
                            Some(2.4),
                            &format!("{prefix}-b{budget}-1"),
                        ),
                        reply(
                            true,
                            Some(32.0),
                            Some(2.6),
                            &format!("{prefix}-b{budget}-2"),
                        ),
                    ],
                )
            })
            .collect()
    };
    let runs = vec![
        make_run(
            "gemma4_31b",
            "Gemma 4 31B (huihui)",
            true,
            vec![
                reply(true, Some(28.0), Some(2.5), "g31-one"),
                reply(true, Some(32.0), Some(2.7), "g31-two"),
            ],
            sweep_for("g31"),
        ),
        make_run(
            "gemma4_26b_a4b",
            "Gemma 4 26B-A4B (huihui)",
            true,
            vec![
                reply(true, Some(65.0), None, "g26-one"),
                reply(true, Some(75.0), None, "g26-two"),
            ],
            sweep_for("g26"),
        ),
        make_run(
            "google_gemma4_31b",
            "Gemma 4 31B (Google)",
            true,
            vec![
                reply(true, Some(29.0), Some(2.8), "goog-one"),
                reply(true, Some(31.0), Some(3.0), "goog-two"),
            ],
            Vec::new(),
        ),
        make_run(
            "qwen4",
            "Qwen4-35B-A3B",
            false,
            vec![
                reply(true, Some(90.0), Some(3.2), "q4-one"),
                reply(false, Some(88.0), Some(3.0), "{bad"),
            ],
            Vec::new(),
        ),
        make_run(
            "qwen38",
            "Qwen3.8-27B",
            false,
            vec![
                reply(true, Some(40.0), Some(1.9), "q38-one"),
                reply(true, Some(42.0), Some(2.1), "q38-two"),
            ],
            Vec::new(),
        ),
    ];

    let (pass, verdict) = gemma4_comparison_verdict(&runs);
    assert!(pass, "{verdict}");
    assert_eq!(verdict["at2"]["result"], "pass");
    assert_eq!(verdict["at2"]["qwen4"], 0.5);
    assert_eq!(verdict["at2"]["models"]["gemma4_31b"]["result"], "pass");
    assert_eq!(verdict["at2"]["models"]["gemma4_26b_a4b"]["result"], "pass");
    assert_eq!(
        verdict["at2"]["models"]["google_gemma4_31b"]["result"],
        "pass"
    );
    assert_eq!(runs[0].summary()["meanAcceptedTokensPerPass"], 2.6);

    let images: Vec<CompareImage> = ["img-a", "img-b"]
        .into_iter()
        .map(|id| CompareImage {
            id: id.to_owned(),
            path: format!("{id}.png"),
            source: "fixture".to_owned(),
            absolute: PathBuf::from(format!("/{id}.png")),
        })
        .collect();
    let md = gemma4_comparison_markdown("candle-cuda", "bf16", &images, &runs, &verdict);
    assert!(md.contains("| | Gemma 4 31B (huihui) | Gemma 4 26B-A4B (huihui) | Gemma 4 31B (Google) | Qwen4-35B-A3B | Qwen3.8-27B |"), "{md}");
    assert!(
        md.contains("| Mean accepted tokens/pass | 2.60 | n/a | 2.90 | 3.10 | 2.00 |"),
        "{md}"
    );
    assert!(
        md.contains("## 5-Image Soft-Token Budget Comparison (D2: 70 / 140 / 280 / 560 / 1120)"),
        "{md}"
    );
    assert!(
        md.contains("### Gemma 4 31B (huihui) — budget sweep"),
        "{md}"
    );
    assert!(
        md.contains("### Gemma 4 26B-A4B (huihui) — budget sweep"),
        "{md}"
    );
    assert!(
        md.contains("| | 70 tokens | 140 tokens | 280 tokens | 560 tokens | 1120 tokens |"),
        "{md}"
    );
    assert!(md.contains("g31-b70-1 description"), "{md}");
    assert!(md.contains("g26-b1120-2 description"), "{md}");

    // AT2 fails if ANY Gemma 4 model drops below Qwen4's valid-JSON share.
    let failing = vec![
        make_run(
            "gemma4_31b",
            "Gemma 4 31B (huihui)",
            true,
            vec![
                reply(true, Some(30.0), Some(2.5), "ok"),
                reply(false, None, None, "{broken"),
            ],
            Vec::new(),
        ),
        make_run(
            "gemma4_26b_a4b",
            "Gemma 4 26B-A4B (huihui)",
            true,
            vec![
                reply(true, Some(70.0), None, "ok"),
                reply(true, Some(70.0), None, "ok"),
            ],
            Vec::new(),
        ),
        make_run(
            "qwen4",
            "Qwen4-35B-A3B",
            false,
            vec![
                reply(true, Some(90.0), Some(3.1), "ok"),
                reply(true, Some(90.0), Some(3.1), "ok"),
            ],
            Vec::new(),
        ),
    ];
    let (pass, fail_verdict) = gemma4_comparison_verdict(&failing);
    assert!(!pass, "{fail_verdict}");
    assert_eq!(fail_verdict["at2"]["result"], "fail");
    assert_eq!(
        fail_verdict["at2"]["models"]["gemma4_31b"]["result"],
        "fail"
    );
    assert_eq!(
        fail_verdict["at2"]["models"]["gemma4_26b_a4b"]["result"],
        "pass"
    );
}
