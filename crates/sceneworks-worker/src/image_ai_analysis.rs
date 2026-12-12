//! CPU job execution. The installed detector receives only decoded pixels and its cancel signal.
use crate::{
    check_cancel, heartbeat, progress_payload, run_blocking_with_heartbeat, update_job, ApiClient,
    Settings, WorkerError, WorkerResult,
};
use gen_core::CancelFlag;
use image::{
    imageops::{resize, FilterType},
    ImageFormat, RgbImage, RgbaImage,
};
use sceneworks_core::contracts::{JobSnapshot, JobStatus, ProgressStage, WorkerStatus};
use sceneworks_core::image_ai_analysis::{
    self as analysis, AnalysisResult, Diagnostic, Diagnostics, Interpretation,
};
use sceneworks_image_quality::forensics::{ForensicSource, MAX_SOURCE_BYTES};
use std::path::Path;

const CANCEL: &str = "Image analysis canceled.";

pub struct DetectorOutput {
    pub score: f64,
    pub interpretation: Interpretation,
    pub detector_version: String,
    /// A validated regional detector maps its output back to the full analyzed frame.
    pub region: Option<RgbaImage>,
}

fn check_canceled(cancel: &CancelFlag) -> WorkerResult<()> {
    if cancel.is_cancelled() {
        return Err(WorkerError::Canceled(CANCEL.into()));
    }
    Ok(())
}

fn image_error(error: image::ImageError) -> WorkerError {
    WorkerError::Engine(error.to_string())
}

fn analyze(
    data_dir: &Path,
    job: &JobSnapshot,
    cancel: &CancelFlag,
    score: impl FnOnce(&RgbImage, &CancelFlag) -> WorkerResult<DetectorOutput>,
) -> WorkerResult<AnalysisResult> {
    check_canceled(cancel)?;
    let original = analysis::open_original(data_dir, job, MAX_SOURCE_BYTES)?;
    let source = ForensicSource::decode_file(original)
        .map_err(|e| WorkerError::InvalidPayload(format!("Cannot decode original image: {e}")))?;
    check_canceled(cancel)?;
    let scored = score(source.pixels(), cancel)?;
    check_canceled(cancel)?;
    let diagnostics = source.diagnostics().map_err(image_error)?;
    check_canceled(cancel)?;
    let dims = diagnostics.residual_overlay.dimensions();
    let project_id = job
        .project_id
        .as_deref()
        .ok_or_else(|| WorkerError::InvalidPayload("Missing image analysis project".into()))?;
    let result = AnalysisResult {
        score: scored.score,
        interpretation: scored.interpretation,
        detector_version: scored.detector_version,
        diagnostics: Diagnostics::for_job(
            project_id,
            &job.id,
            diagnostics.jpeg_ela.is_some(),
            scored.region.is_some(),
        )?,
    };
    result.validate(project_id, &job.id)?;
    let dir_name = analysis::output_directory_name(&job.id)?;
    let dir = analysis::private_directory(&analysis::cache_root(data_dir)?, &dir_name)?;
    let path = |kind: Diagnostic| kind.path(data_dir, &job.id);
    if source.pixels().dimensions() == dims {
        source
            .pixels()
            .save_with_format(path(Diagnostic::Base)?, ImageFormat::Png)
    } else {
        resize(source.pixels(), dims.0, dims.1, FilterType::Triangle)
            .save_with_format(path(Diagnostic::Base)?, ImageFormat::Png)
    }
    .map_err(image_error)?;
    diagnostics
        .residual_overlay
        .save_with_format(path(Diagnostic::Residual)?, ImageFormat::Png)
        .map_err(image_error)?;
    diagnostics
        .fft_spectrum
        .save_with_format(path(Diagnostic::Spectrum)?, ImageFormat::Png)
        .map_err(image_error)?;
    if let Some(ela) = diagnostics.jpeg_ela {
        ela.save_with_format(path(Diagnostic::Ela)?, ImageFormat::Png)
            .map_err(image_error)?;
    }
    if let Some(region) = scored.region {
        if region.dimensions() != dims && region.dimensions() != source.pixels().dimensions() {
            return Err(WorkerError::Engine(
                "Regional detector returned an unaligned overlay".into(),
            ));
        }
        let overlay = if region.dimensions() == dims {
            region
        } else {
            resize(&region, dims.0, dims.1, FilterType::Triangle)
        };
        overlay
            .save_with_format(path(Diagnostic::Region)?, ImageFormat::Png)
            .map_err(image_error)?;
    }
    check_canceled(cancel)?;
    // Readers check the durable terminal state. If the final report races with a cancellation or
    // the process exits here, the normal startup sweep reclaims this unpublished directory.
    let _ = dir.keep();
    Ok(result)
}

fn interpret(score: f64) -> Interpretation {
    if score >= 99.09057834676472 {
        Interpretation::Strong
    } else if score < 75.56533274362562 {
        Interpretation::Low
    } else {
        Interpretation::Inconclusive
    }
}

fn installed_score(
    paths: [&Path; 2],
    rgb: &RgbImage,
    cancel: &CancelFlag,
) -> WorkerResult<DetectorOutput> {
    let score = 100.0
        * crate::image_analysis_model::score_pair(paths, 0.625, rgb, || check_canceled(cancel))?;
    Ok(DetectorOutput {
        score,
        interpretation: interpret(score),
        detector_version: analysis::DETECTOR_VERSION.to_owned(),
        region: None,
    })
}

/// The guard leases each exact immutable source through completion. Resolve only the two
/// covered files in those leases, including the co-requisite from its own repository.
fn model_paths() -> WorkerResult<[std::path::PathBuf; 2]> {
    use sceneworks_core::model_artifacts::local_preference::{
        portable_scope_covers, unique_portable_snapshot,
    };
    let unavailable = || WorkerError::InvalidPayload(analysis::INSTALL_MESSAGE.to_owned());
    let [first, second] = analysis::detector_weights().ok_or_else(unavailable)?;
    let resolve = |weight: &sceneworks_core::managed_file::ManagedFileIdentity| {
        let (revision, root) = unique_portable_snapshot(&weight.repo)
            .map_err(|_| unavailable())?
            .ok_or_else(unavailable)?;
        let path = root.join(&weight.file);
        if revision != weight.revision
            || portable_scope_covers(&path) != Some(true)
            || !path.is_file()
        {
            return Err(unavailable());
        }
        Ok(path)
    };
    Ok([resolve(first)?, resolve(second)?])
}

pub(crate) async fn run_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    portable_aux: &sceneworks_core::portable_aux_bindings::PortableAuxBindings,
) -> WorkerResult<()> {
    if settings.api_local_proof.is_none() || !portable_aux.frozen_sources() {
        return Err(WorkerError::InvalidPayload(
            "Image analysis requires a local CPU worker with verified weights".into(),
        ));
    }
    let [first, second] = model_paths()?;
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    check_cancel(api, &job.id, CANCEL).await?;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Running,
            ProgressStage::Running,
            0.1,
            "Analyzing image on CPU.",
            None,
            None,
            None,
        ),
    )
    .await?;
    let cancel = CancelFlag::new();
    let worker_cancel = cancel.clone();
    let data_dir = settings.data_dir.clone();
    let source_job = job.clone();
    let result = run_blocking_with_heartbeat(
        api,
        settings,
        &job.id,
        Some(cancel),
        CANCEL,
        "image analysis",
        crate::no_cancel_ack(),
        crate::load_progress::spawn_blocking(move || {
            analyze(&data_dir, &source_job, &worker_cancel, |rgb, cancel| {
                installed_score([&first, &second], rgb, cancel)
            })
        }),
    )
    .await?;
    check_cancel(api, &job.id, CANCEL).await?;
    update_job(
        api,
        &job.id,
        progress_payload(
            JobStatus::Completed,
            ProgressStage::Completed,
            1.0,
            "Image analysis complete.",
            None,
            Some(serde_json::from_value(serde_json::to_value(result)?)?),
            None,
        ),
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod detector_tests {
    use super::*;
    use sceneworks_core::model_artifacts::local_preference::{
        prefer_portable_snapshots, LocalArtifactOverlayEntry,
    };

    #[test]
    fn frozen_interpretation_uses_the_confirmation_boundaries() {
        let low: f64 = 75.56533274362562;
        let strong: f64 = 99.09057834676472;
        assert_eq!(interpret(low.next_down()), Interpretation::Low);
        assert_eq!(interpret(low), Interpretation::Inconclusive);
        assert_eq!(interpret(strong.next_down()), Interpretation::Inconclusive);
        assert_eq!(interpret(strong), Interpretation::Strong);
    }

    #[test]
    fn both_pinned_leases_are_required_and_return_distinct_files() {
        let root = tempfile::tempdir().unwrap();
        let weights = analysis::detector_weights().unwrap();
        let overlays = weights
            .iter()
            .map(|w| {
                let dir = root.path().join(&w.revision);
                std::fs::create_dir(&dir).unwrap();
                std::fs::write(dir.join(&w.file), b"metadata-only test").unwrap();
                LocalArtifactOverlayEntry {
                    repository: w.repo.clone(),
                    revision: w.revision.clone(),
                    snapshot_root: dir,
                    files: vec![w.file.clone().into()],
                }
            })
            .collect::<Vec<_>>();
        let first = prefer_portable_snapshots(vec![overlays[0].clone()]).unwrap();
        assert!(model_paths().is_err());
        let second = prefer_portable_snapshots(vec![overlays[1].clone()]).unwrap();
        let paths = model_paths().unwrap();
        for (path, w) in paths.iter().zip(weights) {
            assert_eq!(*path, root.path().join(&w.revision).join(&w.file));
        }
        drop((first, second));
        assert!(model_paths().is_err());
    }

    fn reference_rgb(
        png: &[u8],
        png_sha: &str,
        size: (u32, u32),
        rgb_sha: &str,
    ) -> Result<RgbImage, &'static str> {
        use sceneworks_core::hashing::sha256_bytes;
        if sha256_bytes(png) != png_sha {
            return Err("incorrect encoded PNG");
        }
        let image::DynamicImage::ImageRgb8(rgb) =
            image::load_from_memory_with_format(png, ImageFormat::Png)
                .map_err(|_| "invalid PNG")?
        else {
            return Err("expected 8-bit RGB PNG");
        };
        if rgb.dimensions() != size {
            return Err("incorrect reference shape");
        }
        if sha256_bytes(rgb.as_raw()) != rgb_sha {
            return Err("incorrect reference pixels");
        }
        Ok(rgb)
    }

    #[test]
    fn parity_refuses_reshaped_png_with_same_interleaved_pixels() {
        use sceneworks_core::hashing::sha256_bytes;
        let pixels = vec![0, 1, 2, 3, 4, 5];
        let rgb_sha = sha256_bytes(&pixels);
        let encode = |width, height| {
            let image = RgbImage::from_raw(width, height, pixels.clone()).unwrap();
            let mut file = std::io::Cursor::new(Vec::new());
            image.write_to(&mut file, ImageFormat::Png).unwrap();
            file.into_inner()
        };
        let original = encode(2, 1);
        let reshaped = encode(1, 2);
        let png_sha = sha256_bytes(&original);
        assert!(reference_rgb(&original, &png_sha, (2, 1), &rgb_sha).is_ok());
        assert_eq!(
            reference_rgb(&reshaped, &png_sha, (2, 1), &rgb_sha).unwrap_err(),
            "incorrect encoded PNG"
        );
        assert_eq!(
            reference_rgb(&reshaped, &sha256_bytes(&reshaped), (2, 1), &rgb_sha).unwrap_err(),
            "incorrect reference shape"
        );
    }

    /// Invoked explicitly by the dedicated CPU parity workflow with pre-staged, lossless RGB
    /// reference cases. The tolerance was fixed before native comparison at 0.001 score points
    /// (1e-5 probability) for floating-point variation on CPU. Every band must agree exactly.
    #[test]
    #[ignore = "dedicated offline image-analysis parity workflow only"]
    fn frozen_pair_offline_parity() {
        use sceneworks_core::hashing::{sha256_bytes, sha256_file};
        use serde::Deserialize;
        use serde_json::json;
        #[derive(Deserialize)]
        struct Case {
            id: String,
            png: std::path::PathBuf,
            png_sha256: String,
            width: u32,
            height: u32,
            rgb_sha256: String,
            score: f64,
            interpretation: Interpretation,
        }
        #[derive(Deserialize)]
        struct Reference {
            detector_version: String,
            calibration_sha256: String,
            cases: Vec<Case>,
        }
        let reference = std::path::PathBuf::from(
            std::env::var_os("SCENEWORKS_IMAGE_AI_PARITY_REFERENCE")
                .expect("frozen reference manifest"),
        );
        let output = std::env::var_os("SCENEWORKS_IMAGE_AI_PARITY_REPORT").expect("report path");
        let reference_bytes = std::fs::read(&reference).unwrap();
        let reference_digest = sha256_bytes(&reference_bytes);
        assert_eq!(
            reference_digest,
            std::env::var("SCENEWORKS_IMAGE_AI_PARITY_REFERENCE_SHA256")
                .expect("trusted frozen reference digest")
        );
        let data: Reference = serde_json::from_slice(&reference_bytes).unwrap();
        assert_eq!(data.detector_version, analysis::DETECTOR_VERSION);
        let calibration_digest = std::env::var("SCENEWORKS_IMAGE_AI_PARITY_CALIBRATION_SHA256")
            .expect("trusted frozen calibration digest");
        assert_eq!(calibration_digest.len(), 64);
        assert!(calibration_digest
            .bytes()
            .all(|v| v.is_ascii_digit() || (b'a'..=b'f').contains(&v)));
        assert_eq!(calibration_digest, data.calibration_sha256);
        assert!(data.cases.len() >= 3);
        let mut ids = std::collections::HashSet::new();
        let mut pixels = std::collections::HashSet::new();
        for case in &data.cases {
            assert!(
                pixels.insert(&case.rgb_sha256),
                "duplicate reference pixels"
            );
            assert!(
                !case.id.trim().is_empty() && ids.insert(&case.id),
                "missing or duplicate reference id"
            );
            assert_eq!(interpret(case.score), case.interpretation);
        }
        for required in [
            Interpretation::Low,
            Interpretation::Inconclusive,
            Interpretation::Strong,
        ] {
            assert!(
                data.cases
                    .iter()
                    .any(|case| case.interpretation == required),
                "missing parity band"
            );
        }
        let weights = analysis::detector_weights().unwrap();
        let paths = [
            "SCENEWORKS_IMAGE_AI_FRONTIER_ONNX",
            "SCENEWORKS_IMAGE_AI_DETECTRA_ONNX",
        ]
        .map(|key| {
            std::path::PathBuf::from(std::env::var_os(key).expect("local checkpoint required"))
        });
        for (path, weight) in paths.iter().zip(weights) {
            assert_eq!(std::fs::metadata(path).unwrap().len(), weight.bytes);
            assert_eq!(sha256_file(path).unwrap(), weight.sha256);
        }
        let mut rows = Vec::new();
        let mut max_error = 0.0f64;
        let mut passed = true;
        for case in data.cases {
            assert!((0.0..=100.0).contains(&case.score));
            let path = reference.parent().unwrap().join(&case.png);
            let png = std::fs::read(path).unwrap();
            let rgb = reference_rgb(
                &png,
                &case.png_sha256,
                (case.width, case.height),
                &case.rgb_sha256,
            )
            .unwrap();
            let value = installed_score([&paths[0], &paths[1]], &rgb, &CancelFlag::new()).unwrap();
            let error = (value.score - case.score).abs();
            max_error = max_error.max(error);
            let matches = error <= 0.001 && value.interpretation == case.interpretation;
            passed &= matches;
            rows.push(json!({"id": case.id, "pngSha256": case.png_sha256,
                "rgbSha256": case.rgb_sha256,"width": rgb.width(),"height":rgb.height(),
                "expected":case.score,"actual":value.score,"absoluteError":error, "expectedBand": case.interpretation,
                "actualBand": value.interpretation,"passed":matches}));
        }
        let report = json!({"detectorVersion":analysis::DETECTOR_VERSION,"referenceSha256":reference_digest,"calibrationSha256":calibration_digest,
            "provider":"CPUExecutionProvider","os":std::env::consts::OS,"architecture":std::env::consts::ARCH,
            "onnxruntimeBuild":ort::info(),"workerVersion":env!("CARGO_PKG_VERSION"),"weights":weights.iter()
                .map(|w| json!({"repo":w.repo,"revision":w.revision,"file":w.file,"sha256":w.sha256})).collect::<Vec<_>>(),
            "maximumAbsoluteError":max_error,"toleranceScorePoints":0.001,"passed":passed,"cases":rows});
        std::fs::write(output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        assert!(
            passed,
            "Native score or band differs from the frozen reference"
        );
    }
}
