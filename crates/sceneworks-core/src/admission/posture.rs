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
