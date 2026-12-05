//! Typed, exhaustive `JobType` classification table (`SW-7057` / `LANE-1`).
//!
//! Every [`JobType`] variant — all 44 concrete variants plus [`JobType::Unknown`] — is classified
//! into:
//! - [`JobExecutionClass`]: whether the job runs through the shared generation lane
//!   (`GenerationLane`), a structured hook-driven lane (`LaneHooks`), or a utility/I/O handler
//!   (`Utility`).
//! - [`AdmissionOwner`]: which memory admission owner governs the job (aligned 1-to-1 with `APP-4`
//!   [`AdmissionRouteFamily`] and `ADM-6`).
//! - [`CacheOwner`]: which model/session residency cache owns resident state for the job.
//!
//! This module is intentionally pure and `cfg`-free so it compiles and tests identically on macOS,
//! Windows, and Linux CI.

use serde::{Deserialize, Serialize};

use crate::admission::AdmissionRouteFamily;
use crate::contracts::JobType;

/// Execution lane class for a dispatched [`JobType`] (`LANE-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobExecutionClass {
    /// Runs through the shared generation lane:
    /// `plan/validate -> ModelSpec snapshot -> route -> compile/direct -> admit(Plan) -> cache -> admit(Run) -> stream -> sink -> receipt`.
    GenerationLane,
    /// Runs through a structured hook-driven lane (training, captioning, dataset describe,
    /// prompt refinement, depth, segmentation, DLSS 5, RefMod extraction).
    LaneHooks,
    /// Pure utility, I/O, transfer, or lightweight detector/analysis handler outside the
    /// generation lane.
    Utility,
}

impl JobExecutionClass {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::GenerationLane => "generation_lane",
            Self::LaneHooks => "lane_hooks",
            Self::Utility => "utility",
        }
    }
}

/// Memory admission owner for a [`JobType`] (`LANE-1`, `ADM-6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AdmissionOwner {
    /// Admitted through [`crate::admission::AdmissionPipeline`] under one canonical route family.
    SharedPipeline(AdmissionRouteFamily),
    /// Admitted through [`crate::admission::AdmissionPipeline`] under the active backend's primary
    /// image route family (`MlxImageRequest` on MLX, `CandleImageMain` on Candle).
    SharedPipelineBackendImage {
        mlx: AdmissionRouteFamily,
        candle: AdmissionRouteFamily,
    },
    /// Explicitly not routed through memory admission (model-free I/O, disk/network transfer,
    /// synthetic placeholder, or lightweight utility), carrying the audited `ADM-6` rationale.
    None { reason: &'static str },
}

impl AdmissionOwner {
    /// Resolve the canonical [`AdmissionRouteFamily`] for the target backend (`is_macos = true`
    /// selects MLX; `false` selects Candle). Pure and `cfg`-free.
    pub const fn route_family_for_backend(self, is_macos: bool) -> Option<AdmissionRouteFamily> {
        match self {
            Self::SharedPipeline(family) => Some(family),
            Self::SharedPipelineBackendImage { mlx, candle } => {
                Some(if is_macos { mlx } else { candle })
            }
            Self::None { .. } => None,
        }
    }

    pub const fn is_admitted(self) -> bool {
        !matches!(self, Self::None { .. })
    }

    pub const fn owner_name(self) -> &'static str {
        match self {
            Self::SharedPipeline(_) | Self::SharedPipelineBackendImage { .. } => {
                "shared_admission_pipeline"
            }
            Self::None { .. } => "none",
        }
    }
}

/// Model/session residency cache owner for a [`JobType`] (`LANE-1`, `LANE-3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheOwner {
    /// Shared single-resident generator cache (`sceneworks_worker::generator_cache`).
    SharedGeneratorCache,
    /// Shared single-resident image-to-image transform cache (`sceneworks_worker::transform_cache`).
    SharedTransformCache,
    /// Shared evict-before-load text/vision LLM refine cache
    /// (`sceneworks_worker::refine_model_cache`).
    SharedRefineModelCache,
    /// Multi-engine job type whose residency cache depends on the selected engine/route at
    /// dispatch time:
    /// - [`JobType::ImageUpscale`]: Real-ESRGAN (`LaneManaged`), SeedVR2 (`SharedGeneratorCache`),
    ///   and Iris restoration (`SharedTransformCache`).
    /// - [`JobType::TrainingCaption`]: JoyCaption (`LaneManaged`) and SenseNova-Loop-9B
    ///   (`SharedRefineModelCache`).
    RouteDependent,
    /// Lane-managed model/session residency (trainer, segmenter, audio, VQA, depth,
    /// RefMod, ONNX detector, or external process).
    LaneManaged,
    /// No resident model cache (pure CPU/I/O/transfer/ffmpeg/placeholder).
    None,
}

impl CacheOwner {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::SharedGeneratorCache => "shared_generator_cache",
            Self::SharedTransformCache => "shared_transform_cache",
            Self::SharedRefineModelCache => "shared_refine_model_cache",
            Self::RouteDependent => "route_dependent",
            Self::LaneManaged => "lane_managed",
            Self::None => "none",
        }
    }
}

/// Complete `LANE-1` classification record for one [`JobType`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobClassification {
    pub execution_class: JobExecutionClass,
    pub admission_owner: AdmissionOwner,
    pub cache_owner: CacheOwner,
}

impl JobClassification {
    pub const fn new(
        execution_class: JobExecutionClass,
        admission_owner: AdmissionOwner,
        cache_owner: CacheOwner,
    ) -> Self {
        Self {
            execution_class,
            admission_owner,
            cache_owner,
        }
    }
}

/// Exhaustively classify every [`JobType`] variant (all 44 concrete variants + `Unknown`) with no
/// wildcard fallback, so adding a new [`JobType`] fails to compile until its execution class,
/// admission owner, and cache owner are explicitly declared (`LANE-1`).
pub const fn classify_job_type(job_type: &JobType) -> JobClassification {
    use AdmissionOwner::{None as NoAdmission, SharedPipeline, SharedPipelineBackendImage};
    use AdmissionRouteFamily as F;
    use CacheOwner as C;
    use JobExecutionClass::{GenerationLane, LaneHooks, Utility};

    match job_type {
        // -----------------------------------------------------------------------------------------
        // GenerationLane (13 variants): image, video, audio, VQA/interleave, vector, upscale, detail
        // -----------------------------------------------------------------------------------------
        JobType::ImageGenerate | JobType::ImageEdit => JobClassification::new(
            GenerationLane,
            SharedPipelineBackendImage {
                mlx: F::MlxImageRequest,
                candle: F::CandleImageMain,
            },
            C::SharedGeneratorCache,
        ),
        JobType::ImageVqa | JobType::ImageInterleave => JobClassification::new(
            GenerationLane,
            SharedPipeline(F::SenseNovaDirect),
            C::LaneManaged,
        ),
        // NativeStarVectorProvider routes through `generator_cache::with_cached_generator`.
        JobType::VectorGenerate => JobClassification::new(
            GenerationLane,
            SharedPipeline(F::VectorStarVector),
            C::SharedGeneratorCache,
        ),
        JobType::VideoGenerate
        | JobType::VideoExtend
        | JobType::VideoBridge
        | JobType::PersonReplace => JobClassification::new(
            GenerationLane,
            SharedPipeline(F::VideoStandard),
            C::SharedGeneratorCache,
        ),
        JobType::AudioGenerate => JobClassification::new(
            GenerationLane,
            SharedPipeline(F::AudioYueAndYue2),
            C::LaneManaged,
        ),
        // Route-dependent cache ownership: Real-ESRGAN (`LaneManaged`), SeedVR2
        // (`SharedGeneratorCache`), and Iris restoration (`SharedTransformCache`).
        JobType::ImageUpscale => JobClassification::new(
            GenerationLane,
            SharedPipeline(F::IrisRestoration),
            C::RouteDependent,
        ),
        JobType::ImageDetail => JobClassification::new(
            GenerationLane,
            SharedPipeline(F::CandleBespokeSharedLadder),
            C::SharedGeneratorCache,
        ),
        JobType::VideoUpscale => JobClassification::new(
            GenerationLane,
            NoAdmission {
                reason: "SeedVR2/Real-ESRGAN video upscaler utility with no memory admission gate",
            },
            C::SharedGeneratorCache,
        ),

        // -----------------------------------------------------------------------------------------
        // LaneHooks (10 variants): training, captioning, prompt-refine, describe, depth, segment,
        // DLSS 5, and RefMod extraction
        // -----------------------------------------------------------------------------------------
        JobType::LoraTrain => JobClassification::new(
            LaneHooks,
            SharedPipeline(F::TrainingIrisWorker),
            C::LaneManaged,
        ),
        JobType::ControlTraining => JobClassification::new(
            LaneHooks,
            NoAdmission {
                reason: "dedicated ControlNet training job (no Iris floor table)",
            },
            C::LaneManaged,
        ),
        // Route-dependent cache ownership: JoyCaption (`LaneManaged`) and SenseNova-Loop-9B
        // (`SharedRefineModelCache`).
        JobType::TrainingCaption => JobClassification::new(
            LaneHooks,
            NoAdmission {
                reason: "captioning utility job outside Qwen3.8 batch describe",
            },
            C::RouteDependent,
        ),
        JobType::PromptRefine => JobClassification::new(
            LaneHooks,
            NoAdmission {
                reason: "interactive prompt refinement utility",
            },
            C::SharedRefineModelCache,
        ),
        JobType::DatasetBatchDescribe => JobClassification::new(
            LaneHooks,
            SharedPipeline(F::DatasetBatchDescribeQwen38),
            C::SharedRefineModelCache,
        ),
        // `depth_jobs` evicts resident generator/transform engines and runs per-job uncached.
        JobType::ImageDepth => {
            JobClassification::new(LaneHooks, SharedPipeline(F::IrisDepth), C::LaneManaged)
        }
        JobType::ImageSegment => JobClassification::new(
            LaneHooks,
            NoAdmission {
                reason: "SAM3 segmentation utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::ImageDlss5 => {
            JobClassification::new(LaneHooks, SharedPipeline(F::Dlss5), C::LaneManaged)
        }
        JobType::RefModCreate | JobType::RefModBatchCreate => JobClassification::new(
            LaneHooks,
            SharedPipeline(F::RefModExtractAndBatch),
            C::LaneManaged,
        ),

        // -----------------------------------------------------------------------------------------
        // Utility (21 concrete variants + Unknown): I/O, transfers, detectors, analysis, placeholder
        // -----------------------------------------------------------------------------------------
        JobType::Placeholder => JobClassification::new(
            Utility,
            NoAdmission {
                reason: "no-op synthetic placeholder job",
            },
            C::None,
        ),
        JobType::PersonDetect | JobType::PersonTrack => JobClassification::new(
            Utility,
            NoAdmission {
                reason: "small ONNX detector/tracker utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::PoseDetect => JobClassification::new(
            Utility,
            NoAdmission {
                reason: "small ONNX DWPose detector utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::KpsExtract | JobType::DatasetFaceAnalysis | JobType::FaceLikenessCompare => {
            JobClassification::new(
                Utility,
                NoAdmission {
                    reason: "small SCRFD/ArcFace face utility with no memory admission gate",
                },
                C::LaneManaged,
            )
        }
        JobType::FrameExtract | JobType::TimelineExport => JobClassification::new(
            Utility,
            NoAdmission {
                reason: "CPU/ffmpeg media I/O job with no model load",
            },
            C::None,
        ),
        JobType::ModelDownload
        | JobType::ModelImport
        | JobType::ModelConvert
        | JobType::LoraImport
        | JobType::LoraDownload
        | JobType::RefModImport
        | JobType::DatasetParquetImport => JobClassification::new(
            Utility,
            NoAdmission {
                reason: "disk/network artifact transfer or import job with no GPU model load",
            },
            C::None,
        ),
        JobType::ImageAiAnalysis | JobType::DatasetAnalysis => JobClassification::new(
            Utility,
            NoAdmission {
                reason: "CLIP/analysis utility job with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::CatalogAnalysis => JobClassification::new(
            Utility,
            NoAdmission {
                reason: "CLIP/analysis utility job with no memory admission gate",
            },
            C::SharedRefineModelCache,
        ),
        JobType::DatasetUpscale => JobClassification::new(
            Utility,
            NoAdmission {
                reason: "Real-ESRGAN dataset upscaler utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::DatasetSubjectMask => JobClassification::new(
            Utility,
            NoAdmission {
                reason: "SAM3 segmentation utility with no memory admission gate",
            },
            C::LaneManaged,
        ),
        JobType::Unknown(_) => JobClassification::new(
            Utility,
            NoAdmission {
                reason: "unknown job type",
            },
            C::None,
        ),
    }
}

/// Checked-in static table of all 44 known [`JobType`] wire names and their [`JobClassification`].
pub const JOB_CLASSIFICATION_TABLE: &[(&str, JobClassification)] = &[
    (
        JobType::Placeholder.as_str(),
        classify_job_type(&JobType::Placeholder),
    ),
    (
        JobType::ImageGenerate.as_str(),
        classify_job_type(&JobType::ImageGenerate),
    ),
    (
        JobType::ImageEdit.as_str(),
        classify_job_type(&JobType::ImageEdit),
    ),
    (
        JobType::ImageVqa.as_str(),
        classify_job_type(&JobType::ImageVqa),
    ),
    (
        JobType::ImageInterleave.as_str(),
        classify_job_type(&JobType::ImageInterleave),
    ),
    (
        JobType::VectorGenerate.as_str(),
        classify_job_type(&JobType::VectorGenerate),
    ),
    (
        JobType::VideoGenerate.as_str(),
        classify_job_type(&JobType::VideoGenerate),
    ),
    (
        JobType::VideoExtend.as_str(),
        classify_job_type(&JobType::VideoExtend),
    ),
    (
        JobType::VideoBridge.as_str(),
        classify_job_type(&JobType::VideoBridge),
    ),
    (
        JobType::PersonDetect.as_str(),
        classify_job_type(&JobType::PersonDetect),
    ),
    (
        JobType::PersonTrack.as_str(),
        classify_job_type(&JobType::PersonTrack),
    ),
    (
        JobType::PersonReplace.as_str(),
        classify_job_type(&JobType::PersonReplace),
    ),
    (
        JobType::AudioGenerate.as_str(),
        classify_job_type(&JobType::AudioGenerate),
    ),
    (
        JobType::PoseDetect.as_str(),
        classify_job_type(&JobType::PoseDetect),
    ),
    (
        JobType::KpsExtract.as_str(),
        classify_job_type(&JobType::KpsExtract),
    ),
    (
        JobType::ImageUpscale.as_str(),
        classify_job_type(&JobType::ImageUpscale),
    ),
    (
        JobType::ImageDetail.as_str(),
        classify_job_type(&JobType::ImageDetail),
    ),
    (
        JobType::ImageSegment.as_str(),
        classify_job_type(&JobType::ImageSegment),
    ),
    (
        JobType::ImageDepth.as_str(),
        classify_job_type(&JobType::ImageDepth),
    ),
    (
        JobType::ImageDlss5.as_str(),
        classify_job_type(&JobType::ImageDlss5),
    ),
    (
        JobType::VideoUpscale.as_str(),
        classify_job_type(&JobType::VideoUpscale),
    ),
    (
        JobType::FrameExtract.as_str(),
        classify_job_type(&JobType::FrameExtract),
    ),
    (
        JobType::TimelineExport.as_str(),
        classify_job_type(&JobType::TimelineExport),
    ),
    (
        JobType::ModelDownload.as_str(),
        classify_job_type(&JobType::ModelDownload),
    ),
    (
        JobType::ModelImport.as_str(),
        classify_job_type(&JobType::ModelImport),
    ),
    (
        JobType::ModelConvert.as_str(),
        classify_job_type(&JobType::ModelConvert),
    ),
    (
        JobType::LoraImport.as_str(),
        classify_job_type(&JobType::LoraImport),
    ),
    (
        JobType::LoraDownload.as_str(),
        classify_job_type(&JobType::LoraDownload),
    ),
    (
        JobType::LoraTrain.as_str(),
        classify_job_type(&JobType::LoraTrain),
    ),
    (
        JobType::ControlTraining.as_str(),
        classify_job_type(&JobType::ControlTraining),
    ),
    (
        JobType::TrainingCaption.as_str(),
        classify_job_type(&JobType::TrainingCaption),
    ),
    (
        JobType::DatasetParquetImport.as_str(),
        classify_job_type(&JobType::DatasetParquetImport),
    ),
    (
        JobType::ImageAiAnalysis.as_str(),
        classify_job_type(&JobType::ImageAiAnalysis),
    ),
    (
        JobType::DatasetAnalysis.as_str(),
        classify_job_type(&JobType::DatasetAnalysis),
    ),
    (
        JobType::CatalogAnalysis.as_str(),
        classify_job_type(&JobType::CatalogAnalysis),
    ),
    (
        JobType::DatasetUpscale.as_str(),
        classify_job_type(&JobType::DatasetUpscale),
    ),
    (
        JobType::DatasetFaceAnalysis.as_str(),
        classify_job_type(&JobType::DatasetFaceAnalysis),
    ),
    (
        JobType::DatasetSubjectMask.as_str(),
        classify_job_type(&JobType::DatasetSubjectMask),
    ),
    (
        JobType::FaceLikenessCompare.as_str(),
        classify_job_type(&JobType::FaceLikenessCompare),
    ),
    (
        JobType::PromptRefine.as_str(),
        classify_job_type(&JobType::PromptRefine),
    ),
    (
        JobType::DatasetBatchDescribe.as_str(),
        classify_job_type(&JobType::DatasetBatchDescribe),
    ),
    (
        JobType::RefModCreate.as_str(),
        classify_job_type(&JobType::RefModCreate),
    ),
    (
        JobType::RefModBatchCreate.as_str(),
        classify_job_type(&JobType::RefModBatchCreate),
    ),
    (
        JobType::RefModImport.as_str(),
        classify_job_type(&JobType::RefModImport),
    ),
];

/// Look up a [`JobClassification`] by wire job-type string, falling back to `JobType::Unknown`.
pub fn classify_job_type_wire(wire: &str) -> JobClassification {
    for &(known, classification) in JOB_CLASSIFICATION_TABLE {
        if known == wire {
            return classification;
        }
    }
    classify_job_type(&JobType::Unknown(wire.to_owned()))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn table_has_exact_parity_with_job_type_known_values() {
        let known = JobType::known_values();
        assert_eq!(
            known.len(),
            44,
            "expected 44 concrete JobType variants; update table and tests when adding a new variant"
        );
        assert_eq!(
            JOB_CLASSIFICATION_TABLE.len(),
            known.len(),
            "JOB_CLASSIFICATION_TABLE must have one entry per JobType::known_values()"
        );

        let mut seen = BTreeSet::new();
        for (&wire, &(table_wire, table_entry)) in known.iter().zip(JOB_CLASSIFICATION_TABLE.iter())
        {
            assert!(
                seen.insert(table_wire),
                "duplicate table entry {table_wire}"
            );
            assert_eq!(
                table_wire, wire,
                "table entry order must match JobType::known_values()"
            );
            let parsed: JobType =
                serde_json::from_value(serde_json::Value::String(wire.to_owned()))
                    .unwrap_or_else(|err| panic!("failed to parse JobType {wire:?}: {err}"));
            assert!(
                !matches!(parsed, JobType::Unknown(_)),
                "known value {wire:?} parsed as Unknown"
            );
            assert_eq!(classify_job_type(&parsed), table_entry);
            assert_eq!(classify_job_type_wire(wire), table_entry);
        }
    }

    #[test]
    fn unknown_job_type_classifies_as_unadmitted_cacheless_utility() {
        let unknown = JobType::Unknown("future_experimental_job".to_owned());
        let entry = classify_job_type(&unknown);
        assert_eq!(entry.execution_class, JobExecutionClass::Utility);
        assert_eq!(
            entry.admission_owner,
            AdmissionOwner::None {
                reason: "unknown job type"
            }
        );
        assert!(!entry.admission_owner.is_admitted());
        assert_eq!(entry.admission_owner.route_family_for_backend(true), None);
        assert_eq!(entry.admission_owner.route_family_for_backend(false), None);
        assert_eq!(entry.cache_owner, CacheOwner::None);
        assert_eq!(classify_job_type_wire("future_experimental_job"), entry);
    }

    #[test]
    fn generation_lane_members_and_image_backend_admission_owners_are_explicit() {
        let generation_lane_wires: BTreeSet<&str> = JOB_CLASSIFICATION_TABLE
            .iter()
            .filter(|(_, entry)| entry.execution_class == JobExecutionClass::GenerationLane)
            .map(|(wire, _)| *wire)
            .collect();
        let expected: BTreeSet<&str> = [
            "image_generate",
            "image_edit",
            "image_vqa",
            "image_interleave",
            "vector_generate",
            "video_generate",
            "video_extend",
            "video_bridge",
            "person_replace",
            "audio_generate",
            "image_upscale",
            "image_detail",
            "video_upscale",
        ]
        .into_iter()
        .collect();
        assert_eq!(generation_lane_wires, expected);

        for job_type in [JobType::ImageGenerate, JobType::ImageEdit] {
            let entry = classify_job_type(&job_type);
            assert_eq!(entry.execution_class, JobExecutionClass::GenerationLane);
            assert_eq!(entry.cache_owner, CacheOwner::SharedGeneratorCache);
            assert_eq!(
                entry.admission_owner.route_family_for_backend(true),
                Some(AdmissionRouteFamily::MlxImageRequest)
            );
            assert_eq!(
                entry.admission_owner.route_family_for_backend(false),
                Some(AdmissionRouteFamily::CandleImageMain)
            );
        }
    }

    #[test]
    fn cache_ownership_reflects_actual_worker_residency_and_route_dependent_engines() {
        assert_eq!(
            classify_job_type(&JobType::VectorGenerate).cache_owner,
            CacheOwner::SharedGeneratorCache
        );
        assert_eq!(
            classify_job_type(&JobType::ImageDepth).cache_owner,
            CacheOwner::LaneManaged
        );
        assert_eq!(
            classify_job_type(&JobType::ImageUpscale).cache_owner,
            CacheOwner::RouteDependent
        );
        assert_eq!(
            classify_job_type(&JobType::TrainingCaption).cache_owner,
            CacheOwner::RouteDependent
        );
        assert_eq!(CacheOwner::RouteDependent.as_key(), "route_dependent");

        let route_dependent_wires: BTreeSet<&str> = JOB_CLASSIFICATION_TABLE
            .iter()
            .filter(|(_, entry)| entry.cache_owner == CacheOwner::RouteDependent)
            .map(|(wire, _)| *wire)
            .collect();
        let expected_route_dependent: BTreeSet<&str> =
            ["image_upscale", "training_caption"].into_iter().collect();
        assert_eq!(route_dependent_wires, expected_route_dependent);
    }

    #[test]
    fn every_entry_names_non_empty_execution_admission_and_cache_owners() {
        for &(wire, entry) in JOB_CLASSIFICATION_TABLE {
            assert!(!entry.execution_class.as_key().is_empty(), "{wire}");
            assert!(!entry.admission_owner.owner_name().is_empty(), "{wire}");
            assert!(!entry.cache_owner.as_key().is_empty(), "{wire}");
            if let AdmissionOwner::None { reason } = entry.admission_owner {
                assert!(
                    !reason.trim().is_empty(),
                    "{wire}: empty non-admitted reason"
                );
            }
        }
    }
}
