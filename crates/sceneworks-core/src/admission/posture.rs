use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Two-phase admission lifecycle (`E1`, `ADM-1`).
///
/// - [`Self::Plan`]: prices and admits the request plan before loading model weights.
/// - [`Self::Run`]: rechecks the admitted plan against worker-local live cache and budget state
///   immediately before execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionPhase {
    Plan,
    Run,
}

impl AdmissionPhase {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Run => "run",
        }
    }
}

/// Provenance basis of a candidate's peak memory figure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceBasis {
    /// Exact measured calibration record.
    Measured,
    /// Fitted curve extrapolated from measured phase points.
    FittedCurve,
    /// Analytically derived from a measured memory anchor.
    AnchorDerived,
    /// Literal measured endpoint without full calibration certification.
    MeasuredEndpoint,
    /// Weights + headroom floor estimate.
    Floor,
    /// Explicitly unpriced / absent evidence.
    Unpriced,
    /// Unknown or unclassified evidence basis.
    Unknown,
}

impl EvidenceBasis {
    pub const ALL: &'static [Self] = &[
        Self::Measured,
        Self::FittedCurve,
        Self::AnchorDerived,
        Self::MeasuredEndpoint,
        Self::Floor,
        Self::Unpriced,
        Self::Unknown,
    ];

    pub const fn is_estimate(self) -> bool {
        matches!(
            self,
            Self::FittedCurve | Self::AnchorDerived | Self::MeasuredEndpoint | Self::Floor
        )
    }

    pub const fn is_unpriced_or_unknown(self) -> bool {
        matches!(self, Self::Unpriced | Self::Unknown)
    }

    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::FittedCurve => "fitted_curve",
            Self::AnchorDerived => "anchor_derived",
            Self::MeasuredEndpoint => "measured_endpoint",
            Self::Floor => "floor",
            Self::Unpriced => "unpriced",
            Self::Unknown => "unknown",
        }
    }
}

/// Explicit coverage classification for aggregate evidence (`MEM-3`, §6.12).
///
/// Mirrors [`gen_core::EvidencePeakBasis`] so callers never double-count resident weights,
/// overlays, concurrent streams, or joint workspaces onto a whole-request high-water mark, and
/// never silently guess when evidence is unclassified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvidenceCoverage {
    TotalPeak {
        copied_across_phase_fields: bool,
        includes_resident_weights: bool,
        includes_resident_overlays: bool,
        includes_ordinary_latents: bool,
        includes_concurrent_streams: bool,
        includes_joint_workspace: bool,
    },
    ActivationPeak {
        includes_resident_weights: bool,
        includes_resident_overlays: bool,
        includes_ordinary_latents: bool,
        includes_concurrent_streams: bool,
        includes_joint_workspace: bool,
    },
    Unclassified,
}

impl EvidenceCoverage {
    pub const WHOLE_REQUEST_COPIED_TO_PHASES: Self = Self::TotalPeak {
        copied_across_phase_fields: true,
        includes_resident_weights: true,
        includes_resident_overlays: true,
        includes_ordinary_latents: true,
        includes_concurrent_streams: true,
        includes_joint_workspace: true,
    };

    pub const PHASE_LOCAL_ACTIVATION_ONLY: Self = Self::ActivationPeak {
        includes_resident_weights: false,
        includes_resident_overlays: false,
        includes_ordinary_latents: true,
        includes_concurrent_streams: false,
        includes_joint_workspace: false,
    };

    /// Classify a 3-phase evidence tuple using the shared [`gen_core::EvidencePeakBasis`] rule.
    pub const fn classify_phase_peaks(
        conditioning_peak: Option<u64>,
        denoise_peak: Option<u64>,
        decode_peak: Option<u64>,
        total_observed_peak: u64,
    ) -> Self {
        match gen_core::EvidencePeakBasis::classify_phase_peaks(
            conditioning_peak,
            denoise_peak,
            decode_peak,
            total_observed_peak,
        ) {
            gen_core::EvidencePeakBasis::TotalPeak {
                copied_across_phase_fields,
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            } => Self::TotalPeak {
                copied_across_phase_fields,
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            },
            gen_core::EvidencePeakBasis::ActivationPeak {
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            } => Self::ActivationPeak {
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            },
            gen_core::EvidencePeakBasis::Ambiguous => Self::Unclassified,
        }
    }

    pub const fn to_gen_core_basis(self) -> gen_core::EvidencePeakBasis {
        match self {
            Self::TotalPeak {
                copied_across_phase_fields,
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            } => gen_core::EvidencePeakBasis::TotalPeak {
                copied_across_phase_fields,
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            },
            Self::ActivationPeak {
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            } => gen_core::EvidencePeakBasis::ActivationPeak {
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            },
            Self::Unclassified => gen_core::EvidencePeakBasis::Ambiguous,
        }
    }

    pub const fn is_unclassified(self) -> bool {
        matches!(self, Self::Unclassified)
    }

    pub const fn is_whole_request_total(self) -> bool {
        matches!(self, Self::TotalPeak { .. })
    }
}

impl From<gen_core::EvidencePeakBasis> for EvidenceCoverage {
    fn from(basis: gen_core::EvidencePeakBasis) -> Self {
        match basis {
            gen_core::EvidencePeakBasis::TotalPeak {
                copied_across_phase_fields,
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            } => Self::TotalPeak {
                copied_across_phase_fields,
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            },
            gen_core::EvidencePeakBasis::ActivationPeak {
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            } => Self::ActivationPeak {
                includes_resident_weights,
                includes_resident_overlays,
                includes_ordinary_latents,
                includes_concurrent_streams,
                includes_joint_workspace,
            },
            gen_core::EvidencePeakBasis::Ambiguous => Self::Unclassified,
        }
    }
}

/// Explicit per-`(backend × evidence basis)` per-route failure posture (`ADM-7`, `ADM-8`, §6.12).
///
/// Posture is NEVER a global backend constant: each route declares how it handles unpriced /
/// unclassified evidence and live-budget probe unavailability for a given `(backend, basis)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailurePosture {
    /// Retain legacy ordinary-route admission when evidence is unpriced or unclassified.
    AdmitUnpriced,
    /// Fail closed before load when evidence is unpriced or unclassified (e.g. a new recipe).
    RefuseUnpriced,
    /// Retain legacy fail-open admission when the live budget probe returns `BudgetUnavailable`.
    AdmitOnProbeUnavailable,
    /// Fail closed with a typed probe-unavailable refusal when the live budget probe fails.
    RefuseOnProbeUnavailable,
}

/// Route-scoped table mapping `(backend, evidence_basis)` to unpriced and probe-unavailable
/// [`FailurePosture`] decisions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteFailurePolicy {
    default_unpriced: FailurePosture,
    default_probe_unavailable: FailurePosture,
    unpriced_overrides: BTreeMap<(String, EvidenceBasis), FailurePosture>,
    probe_overrides: BTreeMap<(String, EvidenceBasis), FailurePosture>,
}

impl RouteFailurePolicy {
    pub fn new(
        default_unpriced: FailurePosture,
        default_probe_unavailable: FailurePosture,
    ) -> Self {
        Self {
            default_unpriced,
            default_probe_unavailable,
            unpriced_overrides: BTreeMap::new(),
            probe_overrides: BTreeMap::new(),
        }
    }

    /// Standard legacy posture for an ordinary shipping route (`ADM-7` zero new refusals):
    /// unpriced ordinary evidence and unavailable live probes fail open to legacy execution.
    pub fn legacy_ordinary() -> Self {
        Self::new(
            FailurePosture::AdmitUnpriced,
            FailurePosture::AdmitOnProbeUnavailable,
        )
    }

    /// Fail-closed posture for a new recipe or verified-only route (§6.12): unpriced /
    /// unclassified evidence refuses with a typed unpriced-recipe refusal before load.
    pub fn fail_closed_new_recipe() -> Self {
        Self::new(
            FailurePosture::RefuseUnpriced,
            FailurePosture::RefuseOnProbeUnavailable,
        )
    }

    pub fn with_unpriced_posture(
        mut self,
        backend: impl Into<String>,
        basis: EvidenceBasis,
        posture: FailurePosture,
    ) -> Self {
        debug_assert!(matches!(
            posture,
            FailurePosture::AdmitUnpriced | FailurePosture::RefuseUnpriced
        ));
        self.unpriced_overrides
            .insert((backend.into(), basis), posture);
        self
    }

    pub fn with_probe_unavailable_posture(
        mut self,
        backend: impl Into<String>,
        basis: EvidenceBasis,
        posture: FailurePosture,
    ) -> Self {
        debug_assert!(matches!(
            posture,
            FailurePosture::AdmitOnProbeUnavailable | FailurePosture::RefuseOnProbeUnavailable
        ));
        self.probe_overrides
            .insert((backend.into(), basis), posture);
        self
    }

    /// Set the unpriced-evidence posture across every [`EvidenceBasis`] for one `backend` on this
    /// route (still per-route, never a global backend constant — `ADM-2`).
    pub fn with_backend_unpriced_posture(mut self, backend: &str, posture: FailurePosture) -> Self {
        debug_assert!(matches!(
            posture,
            FailurePosture::AdmitUnpriced | FailurePosture::RefuseUnpriced
        ));
        for &basis in EvidenceBasis::ALL {
            self.unpriced_overrides
                .insert((backend.to_owned(), basis), posture);
        }
        self
    }

    /// Set the probe-unavailable posture across every [`EvidenceBasis`] for one `backend` on this
    /// route (still per-route, never a global backend constant — `ADM-2`).
    pub fn with_backend_probe_unavailable_posture(
        mut self,
        backend: &str,
        posture: FailurePosture,
    ) -> Self {
        debug_assert!(matches!(
            posture,
            FailurePosture::AdmitOnProbeUnavailable | FailurePosture::RefuseOnProbeUnavailable
        ));
        for &basis in EvidenceBasis::ALL {
            self.probe_overrides
                .insert((backend.to_owned(), basis), posture);
        }
        self
    }

    pub fn unpriced_posture(&self, backend: &str, basis: EvidenceBasis) -> FailurePosture {
        self.unpriced_overrides
            .get(&(backend.to_owned(), basis))
            .copied()
            .unwrap_or(self.default_unpriced)
    }

    pub fn probe_unavailable_posture(&self, backend: &str, basis: EvidenceBasis) -> FailurePosture {
        self.probe_overrides
            .get(&(backend.to_owned(), basis))
            .copied()
            .unwrap_or(self.default_probe_unavailable)
    }
}

impl Default for RouteFailurePolicy {
    fn default() -> Self {
        Self::legacy_ordinary()
    }
}

/// Evaluation precedence between a route's base/control floor and its shared memory-strategy
/// ladder (`ADM-7`).
///
/// Preserved per route so routes like `krea_control_candle` (`FloorFirst`) keep exact legacy
/// refusal/downtier ordering without introducing unapproved refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationOrder {
    /// Evaluate the shared memory-strategy ladder first, then fall back to the base floor.
    LadderFirst,
    /// Evaluate the explicit base/control floor first, then consult the shared ladder.
    FloorFirst,
}

impl EvaluationOrder {
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::LadderFirst => "ladder_first",
            Self::FloorFirst => "floor_first",
        }
    }
}

/// Canonical route-family registry for declarative admission postures (`ADM-2`, `ADM-7`, `ADM-8`,
/// `SW-7053`).
///
/// Every route family carries an explicit per-`(backend × evidence basis)` [`RouteFailurePolicy`],
/// its [`EvaluationOrder`], and whether it separates discrete device VRAM and host RAM domains.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionRouteFamily {
    /// Main MLX image request evaluation (`preflight_request` / `evaluate_request`).
    MlxImageRequest,
    /// MLX image load-time residency weights-floor policy (`apply_residency_policy`).
    MlxImageResidencyPolicy,
    /// MLX bespoke controls/edit/PuLID & FLUX.2-dev multi-reference edit.
    MlxBespokeEditAndControl,
    /// Main Candle image stream (`generate_candle_stream`).
    CandleImageMain,
    /// Candle bespoke shared-ladder routes (e.g. SDXL bespoke: refuses unpriced/missing strategy).
    CandleBespokeSharedLadder,
    /// Candle bespoke base-floor routes (e.g. Qwen edit, FLUX.2 edit).
    CandleBespokeBaseFloor,
    /// Candle conditioning / control / IP-Adapter / PuLID / Bernini routes.
    CandleConditioningGate,
    /// Candle Krea control (`krea_control_candle`: preserves `FloorFirst` order per `ADM-7`).
    CandleKreaControl,
    /// Imported checkpoints Hires.fix (`krea_imported`, `sdxl_imported`, `checkpoint_plan`).
    ImportedCheckpointHires,
    /// Imported checkpoints warm workspace & phase host RAM (`krea_multiphase`).
    ImportedCheckpointWarmWorkspace,
    /// MOSS-Image (`moss_image_sft`, MLX & Candle).
    MossImage,
    /// InstantID (MLX & Candle: admits probe-unavailable, refuses missing calibration contract).
    InstantId,
    /// SenseNova-U1 direct (MLX admits unpriced & probe-unavailable; Candle refuses unpriced,
    /// admits probe-unavailable).
    SenseNovaDirect,
    /// Standard video Plan/Run routes (Wan, LTX, Mochi, SVD, ComfyUI Wan).
    VideoStandard,
    /// Fail-closed video families (MiniMax-H3, SCAIL-2, Wan2.2 VACE-Fun).
    VideoFailClosed,
    /// SCAIL-2 plural multi-character references (fail-closed accelerator + host witness fit).
    VideoScail2Plural,
    /// Audio YuE, YuE2, and YuE2 transcription (host + device domains separated on Candle).
    AudioYueAndYue2,
    /// Iris-3B training on worker (fail-closed on missing floor/evidence or unreadable GPU).
    TrainingIrisWorker,
    /// Iris-3B training API submit-time (co-located macOS MLX refuses; off-macOS defers to worker).
    TrainingIrisApiSubmit,
    /// Iris-3B Restoration (admits probe-unavailable).
    IrisRestoration,
    /// Iris-3B Depth (fail-closed on missing catalog/admission or unavailable GPU).
    IrisDepth,
    /// DLSS 5 frame-generation/upscale pre-flight (admits probe-unavailable).
    Dlss5,
    /// Vector StarVector (fail-closed on missing contract, unsupported device, or missing metadata).
    VectorStarVector,
    /// Dataset Batch Describe Qwen3.8 (admits unpriced or probe-unavailable).
    DatasetBatchDescribeQwen38,
    /// RefMod Create & Batch extraction (pricing failure refuses; host + device domains separated).
    RefModExtractAndBatch,
    /// SAM3 segmentation (`image_segment`, `dataset_subject_mask`, `SW-7423` / `MMA-7`).
    Sam3Segmentation,
    /// Real-ESRGAN dataset upscaling (`dataset_upscale`, `SW-7423` / `MMA-7`).
    DatasetUpscale,
    /// Model weight conversion routed on host memory (`model_convert`, `SW-7423` / `MMA-7`, `D9 a`).
    ModelConvert,
}

impl AdmissionRouteFamily {
    pub const ALL: &'static [Self] = &[
        Self::MlxImageRequest,
        Self::MlxImageResidencyPolicy,
        Self::MlxBespokeEditAndControl,
        Self::CandleImageMain,
        Self::CandleBespokeSharedLadder,
        Self::CandleBespokeBaseFloor,
        Self::CandleConditioningGate,
        Self::CandleKreaControl,
        Self::ImportedCheckpointHires,
        Self::ImportedCheckpointWarmWorkspace,
        Self::MossImage,
        Self::InstantId,
        Self::SenseNovaDirect,
        Self::VideoStandard,
        Self::VideoFailClosed,
        Self::VideoScail2Plural,
        Self::AudioYueAndYue2,
        Self::TrainingIrisWorker,
        Self::TrainingIrisApiSubmit,
        Self::IrisRestoration,
        Self::IrisDepth,
        Self::Dlss5,
        Self::VectorStarVector,
        Self::DatasetBatchDescribeQwen38,
        Self::RefModExtractAndBatch,
        Self::Sam3Segmentation,
        Self::DatasetUpscale,
        Self::ModelConvert,
    ];

    pub const fn as_key(self) -> &'static str {
        match self {
            Self::MlxImageRequest => "mlx_image_request",
            Self::MlxImageResidencyPolicy => "mlx_image_residency_policy",
            Self::MlxBespokeEditAndControl => "mlx_bespoke_edit_and_control",
            Self::CandleImageMain => "candle_image_main",
            Self::CandleBespokeSharedLadder => "candle_bespoke_shared_ladder",
            Self::CandleBespokeBaseFloor => "candle_bespoke_base_floor",
            Self::CandleConditioningGate => "candle_conditioning_gate",
            Self::CandleKreaControl => "candle_krea_control",
            Self::ImportedCheckpointHires => "imported_checkpoint_hires",
            Self::ImportedCheckpointWarmWorkspace => "imported_checkpoint_warm_workspace",
            Self::MossImage => "moss_image",
            Self::InstantId => "instantid",
            Self::SenseNovaDirect => "sensenova_direct",
            Self::VideoStandard => "video_standard",
            Self::VideoFailClosed => "video_fail_closed",
            Self::VideoScail2Plural => "video_scail2_plural",
            Self::AudioYueAndYue2 => "audio_yue_and_yue2",
            Self::TrainingIrisWorker => "training_iris_worker",
            Self::TrainingIrisApiSubmit => "training_iris_api_submit",
            Self::IrisRestoration => "iris_restoration",
            Self::IrisDepth => "iris_depth",
            Self::Dlss5 => "dlss5",
            Self::VectorStarVector => "vector_starvector",
            Self::DatasetBatchDescribeQwen38 => "dataset_batch_describe_qwen38",
            Self::RefModExtractAndBatch => "refmod_extract_and_batch",
            Self::Sam3Segmentation => "sam3_segmentation",
            Self::DatasetUpscale => "dataset_upscale",
            Self::ModelConvert => "model_convert",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|f| f.as_key() == key)
    }

    /// Resolve the canonical [`RouteAdmissionProfile`] for this route family.
    pub fn profile(self) -> RouteAdmissionProfile {
        route_admission_profile(self)
    }
}

/// Complete declarative admission posture profile for one [`AdmissionRouteFamily`].
///
/// Captures:
/// - `failure_policy`: exact per-`(backend × evidence basis)` unpriced and probe-unavailable
///   postures (`ADM-2`, `ADM-8`);
/// - `host_ram_probe_unavailable`: explicit posture when a secondary host-RAM probe is unavailable
///   on discrete-GPU routes that separate `DeviceVram` and `HostRam` (`E2`);
/// - `evaluation_order`: `LadderFirst` vs `FloorFirst` (`ADM-7`);
/// - `separates_host_and_device`: whether the route enforces discrete device and host domains
///   distinctly without summing them (`E2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteAdmissionProfile {
    pub family: AdmissionRouteFamily,
    pub evaluation_order: EvaluationOrder,
    pub separates_host_and_device: bool,
    pub failure_policy: RouteFailurePolicy,
    pub host_ram_probe_unavailable: FailurePosture,
}

impl RouteAdmissionProfile {
    pub fn unpriced_posture(&self, backend: &str, basis: EvidenceBasis) -> FailurePosture {
        self.failure_policy.unpriced_posture(backend, basis)
    }

    pub fn probe_unavailable_posture(
        &self,
        backend: &str,
        domain: super::BudgetDomain,
        basis: EvidenceBasis,
    ) -> FailurePosture {
        if domain == super::BudgetDomain::HostRam && self.separates_host_and_device {
            return self.host_ram_probe_unavailable;
        }
        self.failure_policy
            .probe_unavailable_posture(backend, basis)
    }
}

/// Declarative per-route admission posture resolver covering every production route family
/// (`ADM-2`, `ADM-7`, `ADM-8`, `SW-7053`).
pub fn route_admission_profile(family: AdmissionRouteFamily) -> RouteAdmissionProfile {
    match family {
        AdmissionRouteFamily::MlxImageRequest => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::LadderFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::new(
                FailurePosture::RefuseUnpriced,
                FailurePosture::RefuseOnProbeUnavailable,
            ),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::MlxImageResidencyPolicy => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::MlxBespokeEditAndControl => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::LadderFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::CandleImageMain => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::LadderFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::CandleBespokeSharedLadder => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::LadderFirst,
            separates_host_and_device: false,
            // SDXL bespoke refuses missing strategy/unpriced evidence, while probe-unavailable
            // preserves legacy Candle fail-open semantics.
            failure_policy: RouteFailurePolicy::new(
                FailurePosture::RefuseUnpriced,
                FailurePosture::AdmitOnProbeUnavailable,
            ),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::CandleBespokeBaseFloor => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::LadderFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::CandleConditioningGate => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::LadderFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::CandleKreaControl => RouteAdmissionProfile {
            family,
            // `ADM-7`: `krea_control_candle` preserves FloorFirst order before consulting ladder.
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::ImportedCheckpointHires => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: true,
            // Hires refuses unavailable device VRAM probe; host RAM probe unavailable admits.
            failure_policy: RouteFailurePolicy::new(
                FailurePosture::RefuseUnpriced,
                FailurePosture::RefuseOnProbeUnavailable,
            ),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::ImportedCheckpointWarmWorkspace => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: true,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::MossImage => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            // MOSS-Image refuses unavailable budget probes on BOTH MLX and Candle.
            failure_policy: RouteFailurePolicy::fail_closed_new_recipe(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::InstantId => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            // InstantID admits probe-unavailable on MLX & Candle, but refuses missing calibration
            // contract (`RefuseUnpriced`).
            failure_policy: RouteFailurePolicy::new(
                FailurePosture::RefuseUnpriced,
                FailurePosture::AdmitOnProbeUnavailable,
            ),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::SenseNovaDirect => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            // Per-`(backend × basis)` divergence (`ADM-2`):
            // - MLX admits unpriced and probe-unavailable;
            // - Candle refuses unpriced (missing declaration for tier) and admits probe-unavailable.
            failure_policy: RouteFailurePolicy::legacy_ordinary()
                .with_backend_unpriced_posture("mlx", FailurePosture::AdmitUnpriced)
                .with_backend_probe_unavailable_posture(
                    "mlx",
                    FailurePosture::AdmitOnProbeUnavailable,
                )
                .with_backend_unpriced_posture("candle", FailurePosture::RefuseUnpriced)
                .with_backend_probe_unavailable_posture(
                    "candle",
                    FailurePosture::AdmitOnProbeUnavailable,
                ),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::VideoStandard => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::LadderFirst,
            separates_host_and_device: true,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::VideoFailClosed => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::LadderFirst,
            separates_host_and_device: true,
            // MiniMax-H3, SCAIL-2, Wan2.2 VACE-Fun fail closed on probe-unavailable (device &
            // required host preparation pools) and unpriced evidence.
            failure_policy: RouteFailurePolicy::fail_closed_new_recipe(),
            host_ram_probe_unavailable: FailurePosture::RefuseOnProbeUnavailable,
        },
        AdmissionRouteFamily::VideoScail2Plural => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::LadderFirst,
            separates_host_and_device: true,
            // SCAIL-2 plural fails closed on missing witness, accelerator budget, or physical host
            // capacity (refuses when either pool cannot be verified).
            failure_policy: RouteFailurePolicy::fail_closed_new_recipe(),
            host_ram_probe_unavailable: FailurePosture::RefuseOnProbeUnavailable,
        },
        AdmissionRouteFamily::AudioYueAndYue2 => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::LadderFirst,
            separates_host_and_device: true,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::TrainingIrisWorker => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::fail_closed_new_recipe(),
            host_ram_probe_unavailable: FailurePosture::RefuseOnProbeUnavailable,
        },
        AdmissionRouteFamily::TrainingIrisApiSubmit => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            // Co-located macOS API refuses undersized Mac / missing floor (`mlx`); off-macOS API
            // defers to worker (`candle`).
            failure_policy: RouteFailurePolicy::legacy_ordinary()
                .with_backend_unpriced_posture("mlx", FailurePosture::RefuseUnpriced)
                .with_backend_probe_unavailable_posture(
                    "mlx",
                    FailurePosture::RefuseOnProbeUnavailable,
                )
                .with_backend_unpriced_posture("candle", FailurePosture::AdmitUnpriced)
                .with_backend_probe_unavailable_posture(
                    "candle",
                    FailurePosture::AdmitOnProbeUnavailable,
                ),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::IrisRestoration => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::IrisDepth => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::fail_closed_new_recipe(),
            host_ram_probe_unavailable: FailurePosture::RefuseOnProbeUnavailable,
        },
        AdmissionRouteFamily::Dlss5 => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::VectorStarVector => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::fail_closed_new_recipe(),
            host_ram_probe_unavailable: FailurePosture::RefuseOnProbeUnavailable,
        },
        AdmissionRouteFamily::DatasetBatchDescribeQwen38 => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
        AdmissionRouteFamily::RefModExtractAndBatch => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: true,
            // RefMod extraction fails closed on pricing errors, unavailable GPU budget, and
            // unavailable host RAM (matching `refmod_engine::{admission_decision,host_admission_decision}`).
            failure_policy: RouteFailurePolicy::fail_closed_new_recipe(),
            host_ram_probe_unavailable: FailurePosture::RefuseOnProbeUnavailable,
        },
        AdmissionRouteFamily::Sam3Segmentation
        | AdmissionRouteFamily::DatasetUpscale
        | AdmissionRouteFamily::ModelConvert => RouteAdmissionProfile {
            family,
            evaluation_order: EvaluationOrder::FloorFirst,
            separates_host_and_device: false,
            failure_policy: RouteFailurePolicy::legacy_ordinary(),
            host_ram_probe_unavailable: FailurePosture::AdmitOnProbeUnavailable,
        },
    }
}
