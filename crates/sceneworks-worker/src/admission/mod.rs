//! Worker-side integration for the pure, cfg-free memory admission pipeline (`SW-7052` / `SW-7053`
//! / `SW-7054` / `APP-4`).
//!
//! Every admitted route — image, video, audio, training, restore, depth, VQA, interleave, vector,
//! DLSS 5, describer, RefMod, and API-side preflight — evaluates its decision through
//! [`AdmissionPipeline`] using [`route_admission_profile`] and [`budget`] (`BackendBudget`).

pub mod audio;
pub mod budget;
pub mod image;
pub mod training;
pub mod utility;
pub mod video;

pub use sceneworks_core::admission::{
    canonical_anchor_model_for_family, compute_image_cell_minimum,
    compute_training_resident_peak_bytes, discover_equivalent_candidates,
    evaluate_pre_guard_minimum, evaluate_pre_guard_with_minimum, evaluate_submit_capacity_minimum,
    evaluate_submit_capacity_with_minimum, extract_imported_checkpoint_family,
    extract_imported_checkpoint_weight_bytes, extract_llm_vlm_scale_request,
    extract_payload_overlay_bytes, find_llm_vlm_manifest_entry,
    is_imported_checkpoint_transformer_only, llm_vlm_catalog_floor_gb,
    llm_vlm_catalog_floor_gb_from_entry, memory_decision_rung, parse_strategy_rung_key,
    payload_has_exact_replay_memory_pin, resolve_llm_vlm_target, resolve_video_minimum_from_store,
    resolve_video_minimum_from_store_with_manifest, route_admission_profile, stamp_memory_decision,
    stamp_memory_strategy_rung, stamp_memory_strategy_rung_with_minimum, strategy_rung_key,
    yue2_anchor_mode, AdmissionDecision, AdmissionPhase, AdmissionPipeline, AdmissionRefusal,
    AdmissionRequest, AdmissionRouteFamily, AdmittedPlan, AudioMinimumProvider, BackendBudget,
    BudgetDomain, BudgetUnavailable, CandidateFeature, ComputedMinimum,
    DiscoveredEquivalentCandidates, DomainBudget, EvaluationOrder, EvictionCredit, EvidenceBasis,
    EvidenceCoverage, ExactReplayPin, FailurePosture, HostCapacity, ImageCellMinimumRequest,
    ImageMinimumProvider, IrisTrainingMinimumProvider, LegacyRefusalVerdict, LlmVlmMinimumProvider,
    LlmVlmTarget, MarginPolicy, MemoryBudgetSnapshot, MemoryWarning, MemoryWarningPhase,
    MinimumJobKind, MinimumLookupContext, MinimumProvider, MinimumRegistry, MinimumReserveRule,
    MinimumResolution, OtherModelMinimumProvider, PreGuardDecision, PreGuardRefusalEligibility,
    PricedPlan, PricingError, PricingOutcome, PricingPlan, RefusalRuleContext, RefusalRuleProvider,
    ResolvedVideoAnchorMinimum, RouteAdmissionProfile, RouteFailurePolicy, SubmitCapacityDecision,
    TrainingMinimumProvider, VideoMinimumProvider, VideoMinimumQuery, MEMORY_STRATEGY_KEY,
    SVD_VALIDATED_PROFILE_MIN_VRAM_GB,
};

/// Shared worker pre-guard refusal-rule providers (`SW-7417`, `SW-7420`, `SW-7421`, `SW-7422`, `SW-7423`, `E3`, `D8`, `D12`).
///
/// Registers Iris training (`CatalogOnly`), non-Iris training (`DeferredToLane`: LoRA across
/// every trainable family, full fine-tune, and ControlNet), Candle SVD (`CatalogOnly`), image
/// jobs (`DeferredToLane`), non-SVD video jobs (`DeferredToLane`), LLM/VLM lanes (`CatalogOnly`
/// for tiered describers, Loop, and SenseNova; `DeferredToLane` for all other LLM/VLM lanes),
/// audio (`AudioRefusalRuleProvider`), RefMod (`RefModDeferredRefusalRuleProvider`), and SAM3 /
/// dataset upscale / model convert (`UtilityMinimumDeferredRefusalRuleProvider`).
pub fn pre_guard_refusal_rule_providers() -> Vec<Box<dyn RefusalRuleProvider>> {
    vec![
        Box::new(training::IrisTrainingRefusalRuleProvider),
        Box::new(training::TrainingDeferredRefusalRuleProvider),
        Box::new(training::ImageDeferredRefusalRuleProvider),
        Box::new(utility::LlmVlmRefusalRuleProvider),
        Box::new(video::SvdRefusalRuleProvider),
        Box::new(video::VideoDeferredRefusalRuleProvider),
        Box::new(audio::AudioRefusalRuleProvider),
        Box::new(utility::RefModDeferredRefusalRuleProvider),
        Box::new(utility::UtilityMinimumDeferredRefusalRuleProvider),
    ]
}

use gen_core::{
    MemoryPhase, MemoryStrategy, MemoryStrategyParameters, PhaseOperationLiveSet, PricedAllocation,
    RequestLiveSetPlan,
};
use sceneworks_core::contracts::JobType;

use crate::WorkerError;

/// Convert a `(needed_gb, available_gb)` pair to exact byte counts while preserving the exact
/// `fit_gate::exceeds_budget` float boundary (`ADM-7`: zero rounding-induced new refusals).
pub(crate) fn gib_pair_to_exact_bytes(needed_gb: f64, available_gb: f64) -> (u64, u64) {
    let avail = budget::gib_to_bytes_rounded(available_gb);
    let mut need = budget::gib_to_bytes_rounded(needed_gb);
    if crate::fit_gate::exceeds_budget(needed_gb, available_gb) {
        if need <= avail {
            need = avail.saturating_add(1);
        }
    } else if need > avail {
        need = avail;
    }
    (need, avail)
}

/// The refusals that are about memory: only these record `admissionRefusal` and link the
/// memory-admission help (SW-7505). An invalid pricing plan or an out-of-envelope geometry is not.
const MEMORY_REASON_CODES: [&str; 3] = [
    "insufficient_memory",
    "budget_probe_unavailable",
    "unpriced_recipe",
];

/// Convert a typed [`AdmissionRefusal`] into `WorkerError::AdmissionRefused` for a memory refusal,
/// `ReplayUnavailable` when an exact-replay pin caused it, and `InvalidPayload` otherwise.
pub(crate) fn refusal_to_worker_error(refusal: AdmissionRefusal) -> WorkerError {
    match refusal.replay_unavailable {
        Some(replay) => WorkerError::ReplayUnavailable(replay),
        None if MEMORY_REASON_CODES.contains(&refusal.reason_code.as_str()) => {
            WorkerError::AdmissionRefused(Box::new(refusal))
        }
        None => WorkerError::InvalidPayload(refusal.message),
    }
}

/// A route's own memory refusal — `needed_bytes` do not fit the `available_bytes` of `domain` —
/// keeping its message verbatim, as a typed [`AdmissionRefusal`] (`insufficient_memory`).
pub(crate) fn memory_refusal(
    domain: BudgetDomain,
    binding_phase: &str,
    needed_bytes: u64,
    available_bytes: u64,
    message: impl Into<String>,
) -> WorkerError {
    refusal_to_worker_error(
        AdmissionRefusal::insufficient_memory(
            binding_phase,
            "",
            AdmissionPhase::Run,
            binding_phase,
            domain,
            needed_bytes,
            available_bytes,
            0,
            Vec::new(),
            Vec::new(),
        )
        .with_message(message),
    )
}

/// [`memory_refusal`] for a need and an availability stated in GiB.
pub(crate) fn memory_refusal_gb(
    domain: BudgetDomain,
    binding_phase: &str,
    needed_gb: f64,
    available_gb: f64,
    message: impl Into<String>,
) -> WorkerError {
    let (needed, available) = gib_pair_to_exact_bytes(needed_gb, available_gb);
    memory_refusal(domain, binding_phase, needed, available, message)
}

/// A route's own refusal because no measurement prices this request's memory on this host,
/// keeping its message verbatim, as a typed [`AdmissionRefusal`] (`unpriced_recipe`).
/// Only SCAIL-2 plural pricing calls it, and that code builds only on the native lanes.
#[cfg(native_lane)]
pub(crate) fn memory_unpriced_refusal(
    domain: BudgetDomain,
    binding_phase: &str,
    message: impl Into<String>,
) -> WorkerError {
    refusal_to_worker_error(AdmissionRefusal::unpriced_recipe(
        AdmissionPhase::Plan,
        binding_phase,
        domain,
        Vec::new(),
        Vec::new(),
        message,
    ))
}

/// A route's own refusal because the memory of `domain` could not be read, keeping its message
/// verbatim, as a typed [`AdmissionRefusal`] (`budget_probe_unavailable`).
pub(crate) fn memory_probe_refusal(
    domain: BudgetDomain,
    binding_phase: &str,
    message: impl Into<String>,
) -> WorkerError {
    refusal_to_worker_error(
        AdmissionRefusal::probe_unavailable(
            binding_phase,
            AdmissionPhase::Run,
            domain,
            Vec::new(),
            Vec::new(),
            "",
        )
        .with_message(message),
    )
}

/// Attach a caller-formatted message (preserving established user-facing strings while retaining
/// the pipeline's typed [`AdmissionRefusal`] fields: `reason_code`, `domain`, `needed_bytes`,
/// `available_bytes`, `phase`).
pub(crate) fn with_refusal_message(
    decision: AdmissionDecision,
    format_message: impl FnOnce(&AdmissionRefusal) -> String,
) -> AdmissionDecision {
    match decision {
        AdmissionDecision::Refuse(refusal) => {
            let message = format_message(&refusal);
            AdmissionDecision::Refuse(refusal.with_message(message))
        }
        other => other,
    }
}

/// Record an admitted plan's priced peak (minimum) and effective domain budget on the active
/// MLX memory guard (if any) so an OOM failure names the exact admitted bounds.
pub(crate) fn record_admitted_memory_context(admitted: &AdmittedPlan) {
    let budget_bytes = admitted
        .budget_snapshot
        .as_ref()
        .and_then(|snapshot| snapshot.domain(admitted.binding_domain))
        .map(DomainBudget::effective_bytes)
        .filter(|bytes| *bytes > 0);
    crate::memory_guard::record_active_job_memory_context(
        (admitted.priced_peak_bytes > 0).then_some(admitted.priced_peak_bytes),
        budget_bytes,
    );
}

/// Evaluate one single-domain byte demand through [`AdmissionPipeline`] using the canonical
/// [`route_admission_profile`] for `family`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_single_stage_bytes(
    family: AdmissionRouteFamily,
    phase: AdmissionPhase,
    route_id: impl Into<String>,
    backend: impl Into<String>,
    tier: impl Into<String>,
    stage_id: impl Into<String>,
    domain: BudgetDomain,
    needed_bytes: Option<u64>,
    evidence_basis: EvidenceBasis,
    strategy: MemoryStrategy,
    budget: &dyn BackendBudget,
) -> AdmissionDecision {
    let profile = route_admission_profile(family);
    let pricing_plan = match needed_bytes {
        Some(bytes) => PricingPlan::single_stage(
            stage_id,
            MemoryPhase::Denoise,
            domain,
            bytes,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            evidence_basis,
        ),
        None => PricingPlan::unpriced(stage_id, MemoryPhase::Denoise, domain, evidence_basis),
    };
    let candidate = CandidateFeature::equivalent(
        None,
        strategy,
        MemoryStrategyParameters::default(),
        pricing_plan,
        strategy_rung_key(strategy),
    );
    let request = AdmissionRequest::new(route_id, backend, tier, domain, vec![candidate])
        .with_profile(&profile);
    let decision = match phase {
        AdmissionPhase::Plan => AdmissionPipeline::admit_plan(&request, budget),
        AdmissionPhase::Run => {
            // Single-phase Run callers evaluate directly against the live snapshot.
            let plan_decision = AdmissionPipeline::admit_plan(&request, budget);
            match plan_decision {
                AdmissionDecision::Admit(mut admitted) => {
                    admitted.phase = AdmissionPhase::Run;
                    AdmissionDecision::Admit(admitted)
                }
                AdmissionDecision::Refuse(mut refusal) => {
                    refusal.admission_phase = AdmissionPhase::Run;
                    AdmissionDecision::Refuse(refusal)
                }
                other => other,
            }
        }
    };
    if let AdmissionDecision::Admit(ref admitted) = decision {
        record_admitted_memory_context(admitted);
    }
    decision
}

/// Evaluate a dual-domain (`DeviceVram`/`UnifiedMemory` + separate `HostRam`) byte demand through
/// [`AdmissionPipeline`] using `route_admission_profile(family)` so discrete host and device
/// pools never merge (`MEM-3` / `E2`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_dual_domain_bytes(
    family: AdmissionRouteFamily,
    phase: AdmissionPhase,
    route_id: impl Into<String>,
    backend: impl Into<String>,
    tier: impl Into<String>,
    stage_id: impl Into<String>,
    device_domain: BudgetDomain,
    device_needed_bytes: u64,
    host_needed_bytes: u64,
    evidence_basis: EvidenceBasis,
    budget: &dyn BackendBudget,
) -> AdmissionDecision {
    let profile = route_admission_profile(family);
    let mut stage = PhaseOperationLiveSet {
        operation_id: stage_id.into(),
        phase: MemoryPhase::Denoise,
        pass_index: 0,
        phase_index: 0,
        stream_geometries: Vec::new(),
        resident_weights: Vec::new(),
        resident_overlays: Vec::new(),
        concurrent_stream_activations: Vec::new(),
        joint_workspaces: Vec::new(),
        retained_state: Vec::new(),
        evidence_peak: None,
    };
    if device_needed_bytes > 0 {
        stage.resident_weights.push(PricedAllocation::new(
            "device_peak",
            device_domain,
            device_needed_bytes,
        ));
    }
    if host_needed_bytes > 0 {
        stage.resident_weights.push(PricedAllocation::new(
            "host_peak",
            BudgetDomain::HostRam,
            host_needed_bytes,
        ));
    }
    let pricing_plan = PricingPlan::from_live_set(
        RequestLiveSetPlan {
            operations: vec![stage],
            transitions: Vec::new(),
        },
        evidence_basis,
    );
    let candidate = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        pricing_plan,
        strategy_rung_key(MemoryStrategy::Resident),
    );
    let request = AdmissionRequest::new(route_id, backend, tier, device_domain, vec![candidate])
        .with_profile(&profile);
    let decision = AdmissionPipeline::admit_plan(&request, budget);
    let decision = if phase == AdmissionPhase::Run {
        match decision {
            AdmissionDecision::Admit(mut admitted) => {
                admitted.phase = AdmissionPhase::Run;
                AdmissionDecision::Admit(admitted)
            }
            AdmissionDecision::Refuse(mut refusal) => {
                refusal.admission_phase = AdmissionPhase::Run;
                AdmissionDecision::Refuse(refusal)
            }
            other => other,
        }
    } else {
        decision
    };
    if let AdmissionDecision::Admit(ref admitted) = decision {
        record_admitted_memory_context(admitted);
    }
    decision
}

// ---------------------------------------------------------------------------------------------
// ADM-6: Exhaustive route-inventory classification
// ---------------------------------------------------------------------------------------------

/// Classification of every dispatched job type or lane route under `ADM-6`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteAdmissionDisposition {
    /// Routed through [`AdmissionPipeline`] under this canonical route family.
    Routed(AdmissionRouteFamily),
    /// Explicitly not memory-admission routed, with an audited reason (model-free I/O, disk-only
    /// import/download, terminal rejection stub, or small utility model with no memory gate).
    NotRouted { reason: &'static str },
}

impl RouteAdmissionDisposition {
    pub const fn family(self) -> Option<AdmissionRouteFamily> {
        match self {
            Self::Routed(family) => Some(family),
            Self::NotRouted { .. } => None,
        }
    }
}

/// Canonical route-family inventory covering every [`AdmissionRouteFamily`] (`ADM-6`).
pub const CANONICAL_ROUTE_INVENTORY: &[(&str, AdmissionRouteFamily)] = &[
    ("mlx_image_request", AdmissionRouteFamily::MlxImageRequest),
    (
        "mlx_image_residency_policy",
        AdmissionRouteFamily::MlxImageResidencyPolicy,
    ),
    (
        "mlx_bespoke_edit_and_control",
        AdmissionRouteFamily::MlxBespokeEditAndControl,
    ),
    ("candle_image_main", AdmissionRouteFamily::CandleImageMain),
    (
        "candle_bespoke_shared_ladder",
        AdmissionRouteFamily::CandleBespokeSharedLadder,
    ),
    (
        "candle_bespoke_base_floor",
        AdmissionRouteFamily::CandleBespokeBaseFloor,
    ),
    (
        "candle_conditioning_gate",
        AdmissionRouteFamily::CandleConditioningGate,
    ),
    (
        "candle_krea_control",
        AdmissionRouteFamily::CandleKreaControl,
    ),
    (
        "imported_checkpoint_hires",
        AdmissionRouteFamily::ImportedCheckpointHires,
    ),
    (
        "imported_checkpoint_warm_workspace",
        AdmissionRouteFamily::ImportedCheckpointWarmWorkspace,
    ),
    ("moss_image", AdmissionRouteFamily::MossImage),
    ("instantid", AdmissionRouteFamily::InstantId),
    ("sensenova_direct", AdmissionRouteFamily::SenseNovaDirect),
    ("video_standard", AdmissionRouteFamily::VideoStandard),
    ("video_fail_closed", AdmissionRouteFamily::VideoFailClosed),
    (
        "video_scail2_plural",
        AdmissionRouteFamily::VideoScail2Plural,
    ),
    ("audio_yue_and_yue2", AdmissionRouteFamily::AudioYueAndYue2),
    (
        "training_iris_worker",
        AdmissionRouteFamily::TrainingIrisWorker,
    ),
    (
        "training_iris_api_submit",
        AdmissionRouteFamily::TrainingIrisApiSubmit,
    ),
    ("iris_restoration", AdmissionRouteFamily::IrisRestoration),
    ("iris_depth", AdmissionRouteFamily::IrisDepth),
    ("dlss5", AdmissionRouteFamily::Dlss5),
    ("vector_starvector", AdmissionRouteFamily::VectorStarVector),
    (
        "dataset_batch_describe_qwen38",
        AdmissionRouteFamily::DatasetBatchDescribeQwen38,
    ),
    (
        "refmod_extract_and_batch",
        AdmissionRouteFamily::RefModExtractAndBatch,
    ),
    ("sam3_segmentation", AdmissionRouteFamily::Sam3Segmentation),
    ("dataset_upscale", AdmissionRouteFamily::DatasetUpscale),
    ("model_convert", AdmissionRouteFamily::ModelConvert),
];

/// Exhaustively classify every [`JobType`] dispatched by the worker (`ADM-6`).
///
/// Because [`JobType`] is `#[non_exhaustive]` across crates, the match carries a fallback arm for
/// future variants; `admission::tests::sw7054_adm6_every_job_type_is_explicitly_classified`
/// iterates [`JobType::known_values()`] and asserts that every declared variant is explicitly
/// classified without hitting the `"future non-exhaustive job type"` fallback.
pub const fn classify_job_type_admission(job_type: &JobType) -> RouteAdmissionDisposition {
    use AdmissionRouteFamily as F;
    use RouteAdmissionDisposition::{NotRouted, Routed};
    match job_type {
        JobType::ImageGenerate | JobType::ImageEdit => {
            if cfg!(target_os = "macos") {
                Routed(F::MlxImageRequest)
            } else {
                Routed(F::CandleImageMain)
            }
        }
        JobType::ImageVqa | JobType::ImageInterleave => Routed(F::SenseNovaDirect),
        JobType::ImageDetail => Routed(F::CandleBespokeSharedLadder),
        JobType::ImageUpscale => Routed(F::IrisRestoration),
        JobType::ImageDepth => Routed(F::IrisDepth),
        JobType::ImageDlss5 => Routed(F::Dlss5),
        JobType::VectorGenerate => Routed(F::VectorStarVector),
        JobType::VideoGenerate
        | JobType::VideoExtend
        | JobType::VideoBridge
        | JobType::PersonReplace => Routed(F::VideoStandard),
        JobType::AudioGenerate => Routed(F::AudioYueAndYue2),
        JobType::LoraTrain => Routed(F::TrainingIrisWorker),
        JobType::DatasetBatchDescribe => Routed(F::DatasetBatchDescribeQwen38),
        JobType::RefModCreate | JobType::RefModBatchCreate => Routed(F::RefModExtractAndBatch),
        // Explicitly classified non-admission utility/I/O/small-model jobs:
        JobType::Placeholder => NotRouted {
            reason: "no-op synthetic placeholder job",
        },
        JobType::PersonDetect | JobType::PersonTrack => NotRouted {
            reason: "small ONNX detector/tracker utility with no memory admission gate",
        },
        JobType::PoseDetect => NotRouted {
            reason: "small ONNX DWPose detector utility with no memory admission gate",
        },
        JobType::KpsExtract | JobType::DatasetFaceAnalysis | JobType::FaceLikenessCompare => {
            NotRouted {
                reason: "small SCRFD/ArcFace face utility with no memory admission gate",
            }
        }
        JobType::ImageSegment | JobType::DatasetSubjectMask => Routed(F::Sam3Segmentation),
        JobType::VideoUpscale => NotRouted {
            reason: "SeedVR2/Real-ESRGAN video upscaler utility with no memory admission gate",
        },
        JobType::DatasetUpscale => Routed(F::DatasetUpscale),
        JobType::FrameExtract | JobType::TimelineExport => NotRouted {
            reason: "CPU/ffmpeg media I/O job with no model load",
        },
        JobType::ModelDownload
        | JobType::ModelImport
        | JobType::LoraImport
        | JobType::LoraDownload
        | JobType::RefModImport
        | JobType::DatasetParquetImport => NotRouted {
            reason: "disk/network artifact transfer or import job with no GPU model load",
        },
        JobType::ModelConvert => Routed(F::ModelConvert),
        JobType::ControlTraining => NotRouted {
            reason: "dedicated ControlNet training job (no Iris floor table)",
        },
        JobType::TrainingCaption => NotRouted {
            reason: "captioning utility job outside Qwen3.8 batch describe",
        },
        JobType::ImageAiAnalysis | JobType::DatasetAnalysis | JobType::CatalogAnalysis => {
            NotRouted {
                reason: "CLIP/analysis utility job with no memory admission gate",
            }
        }
        JobType::PromptRefine => NotRouted {
            reason: "interactive prompt refinement utility",
        },
        JobType::Unknown(_) => NotRouted {
            reason: "unknown job type",
        },
        _ => NotRouted {
            reason: "future non-exhaustive job type",
        },
    }
}

/// Exhaustively classify every macOS MLX [`crate::image_jobs::ImageRoute`] (`ADM-6`).
#[cfg(all(test, target_os = "macos"))]
pub(crate) const fn classify_mlx_image_route_admission(
    route: &crate::image_jobs::ImageRoute,
) -> RouteAdmissionDisposition {
    use crate::image_jobs::ImageRoute as R;
    use AdmissionRouteFamily as F;
    use RouteAdmissionDisposition::{NotRouted, Routed};
    match route {
        R::Mlx | R::Bernini | R::SdxlAdvanced => Routed(F::MlxImageRequest),
        R::ZImageControl
        | R::ZImageBaseControl
        | R::QwenControl
        | R::KolorsControl
        | R::KreaControl
        | R::Flux1DevControl
        | R::Flux2DevControl
        | R::Flux2Edit
        | R::QwenEdit
        | R::KreaEdit
        | R::KreaTurboOnRaw
        | R::KreaMultiPhase
        | R::SdxlControl
        | R::PulidFlux => Routed(F::MlxBespokeEditAndControl),
        R::CheckpointPlan | R::KreaImported | R::KreaImportedControl | R::SdxlImported => {
            Routed(F::ImportedCheckpointHires)
        }
        R::InstantId => Routed(F::InstantId),
        R::SensenovaEdit => Routed(F::SenseNovaDirect),
        R::FluxIpAdapterPoseReject | R::PoseControlBaseMissing | R::PoseReject => NotRouted {
            reason: "terminal routing refusal arm before any model load",
        },
    }
}

/// Exhaustively classify every Candle [`crate::image_jobs::CandleImageRoute`] (`ADM-6`).
#[cfg(all(test, not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) const fn classify_candle_image_route_admission(
    route: &crate::image_jobs::CandleImageRoute,
) -> RouteAdmissionDisposition {
    use crate::image_jobs::CandleImageRoute as R;
    use AdmissionRouteFamily as F;
    use RouteAdmissionDisposition::{NotRouted, Routed};
    match route {
        R::CandleTxt2Img
        | R::QwenImage21Edit
        | R::Ideogram46Reference
        | R::MinimaxH3ImageEdit
        | R::Flux3Reference
        | R::ZimageEdit
        | R::KolorsEdit => Routed(F::CandleImageMain),
        R::SdxlEdit | R::SdxlIpAdapter | R::SdxlControl => Routed(F::CandleBespokeSharedLadder),
        R::Flux2Edit
        | R::QwenEdit
        | R::KreaEdit
        | R::KreaTurboOnRaw
        | R::KreaMultiPhase
        | R::ZimageComfyui
        | R::QwenImageComfyui
        | R::Flux2Comfyui
        | R::Bernini => Routed(F::CandleBespokeBaseFloor),
        R::KolorsIpAdapter
        | R::FluxIpAdapter
        | R::Pulid
        | R::QwenControl
        | R::KolorsControl
        | R::ZimageControl
        | R::Flux2Control
        | R::Flux1Control => Routed(F::CandleConditioningGate),
        R::KreaControl => Routed(F::CandleKreaControl),
        R::KreaImported | R::KreaImportedControl | R::CheckpointPlan | R::SdxlImported => {
            Routed(F::ImportedCheckpointHires)
        }
        R::MossImageEdit => Routed(F::MossImage),
        R::InstantId => Routed(F::InstantId),
        R::SenseNovaEdit => Routed(F::SenseNovaDirect),
        R::FluxIpAdapterPoseReject
        | R::KolorsCompositeReject
        | R::PoseReject
        | R::PoseControlBaseMissing => NotRouted {
            reason: "terminal routing refusal arm before any model load",
        },
    }
}

/// Exhaustively classify every macOS MLX [`crate::video_jobs::VideoRoute`] (`ADM-6`).
#[cfg(all(test, target_os = "macos"))]
pub(crate) const fn classify_mlx_video_route_admission(
    route: &crate::video_jobs::VideoRoute,
) -> RouteAdmissionDisposition {
    use crate::video_jobs::VideoRoute as R;
    use AdmissionRouteFamily as F;
    use RouteAdmissionDisposition::{NotRouted, Routed};
    match route {
        R::Wan(_)
        | R::Ltx(_)
        | R::Svd(_)
        | R::Bernini(_)
        | R::KreaRealtime(_)
        | R::Mochi(_)
        | R::ReplacePersonWanVace
        | R::WanVaceExtendBridge => Routed(F::VideoStandard),
        R::ReplacePersonScail2(_) | R::Scail2(_) | R::ReplacePersonWanVaceFun | R::MiniMaxH3(_) => {
            Routed(F::VideoFailClosed)
        }
        R::NoPlanLane | R::Stub => NotRouted {
            reason: "terminal refusal or procedural stub with no model load",
        },
    }
}

/// Exhaustively classify every Candle [`crate::video_jobs::CandleVideoRoute`] (`ADM-6`).
#[cfg(all(test, not(target_os = "macos"), feature = "backend-candle"))]
pub(crate) const fn classify_candle_video_route_admission(
    route: &crate::video_jobs::CandleVideoRoute,
) -> RouteAdmissionDisposition {
    use crate::video_jobs::CandleVideoRoute as R;
    use AdmissionRouteFamily as F;
    use RouteAdmissionDisposition::{NotRouted, Routed};
    match route {
        R::CandleVideo
        | R::Bernini(_)
        | R::WanComfyui
        | R::ReplacePersonWanVace
        | R::WanVaceExtendBridge => Routed(F::VideoStandard),
        R::ReplacePersonScail2(_)
        | R::AnimateScail2(_)
        | R::ReplacePersonWanVaceFun
        | R::MiniMaxH3(_) => Routed(F::VideoFailClosed),
        R::UnsupportedEros | R::Stub => NotRouted {
            reason: "terminal refusal or procedural stub with no model load",
        },
    }
}

#[cfg(test)]
mod tests;
