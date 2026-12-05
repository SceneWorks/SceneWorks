//! Portable Chained Denoise Passes (`advanced.chainedDenoisePasses`) parsing, capability-driven
//! validation, and checked whole-job expanded work limits (`SW-7048` / `ENG-16`: `FEAT-2`,
//! `§6.15`, `M10`, `HOOK-4`, `OPT-6`, `ADM-3`).
//!
//! Pure Rust with zero OS or GPU dependencies so Browser WASM (`sceneworks-options-wasm`), HTTP
//! (`apps/rust-api`), MCP (`crates/sceneworks-mcp`), and worker preflight (`crates/sceneworks-core`
//! / `crates/sceneworks-worker`) execute the exact same checked validator and emit identical typed
//! [`WholeJobWorkIssueCode`] refusals before allocating schedule/pass/slice vectors or loading
//! weights.
//!
//! Wire types mirror `gen_core::chained_passes` and `gen_core::work_limits` field-for-field with
//! `#[serde(deny_unknown_fields)]` so validated JSON deserializes directly into
//! `gen_core::ChainedDenoisePassesSpec` without a parallel schema.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::contracts::JsonObject;
use crate::request_validation::ValidationRefusal;

pub const CHAINED_DENOISE_PASSES_KEY: &str = "chainedDenoisePasses";
pub const CHAINED_DENOISE_PASSES_FEATURE_ID: &str = "chained_denoise_passes";
pub const CHAINED_DENOISE_PASSES_REPORT_KEY: &str = "chainedDenoisePassesExecutionReport";
pub const CHAINED_DENOISE_PASSES_REPORT_SNAKE_KEY: &str = "chained_denoise_passes_execution_report";
pub const CHAINED_DENOISE_PASSES_VERSION: u32 = 1;
pub const DEFAULT_PASS_DENOISE: f32 = 1.0;

/// Current schema version of [`WholeJobWorkLimits`], [`WholeJobWorkRefusal`], and
/// [`WholeJobWorkAccounting`] (`§6.15`, `OPT-6`).
pub const WHOLE_JOB_LIMITS_VERSION: u32 = 1;

/// Hard upper ceiling on ComfyUI fresh-schedule expansion `floor(steps / denoise)` for one pass.
pub const MAX_FRESH_SCHEDULE_STEPS: u64 = 1_000_000;

/// Serde helper encoding/decoding `u64` as a base-10 decimal string so seeds `> 2^53 - 1` survive
/// JavaScript / JSON / WASM round trips without precision loss (`OPT-6`).
pub mod u64_decimal_string {
    use serde::{de, Deserializer, Serializer};

    pub fn serialize<S>(value: &u64, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&value.to_string())
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<u64, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct Visitor;
        impl de::Visitor<'_> for Visitor {
            type Value = u64;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a decimal string encoding an unsigned 64-bit integer")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(E::custom(format!("invalid u64 decimal string {v:?}")));
                }
                v.parse::<u64>()
                    .map_err(|err| E::custom(format!("invalid u64 decimal string {v:?}: {err}")))
            }
        }
        deserializer.deserialize_str(Visitor)
    }
}

/// Clean-estimate provenance at pass transition boundaries (`PIPE-4`, `FEAT-2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EstimateSourceWire {
    #[default]
    EndpointEvaluation,
    PreviousEvaluation,
}

impl EstimateSourceWire {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EndpointEvaluation => "endpoint_evaluation",
            Self::PreviousEvaluation => "previous_evaluation",
        }
    }

    #[must_use]
    pub const fn boundary_evaluations(self) -> u64 {
        match self {
            Self::EndpointEvaluation => 1,
            Self::PreviousEvaluation => 0,
        }
    }
}

/// Per-pass guidance operator override (`PIPE-8`, `PAT-1` seam).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuidanceOperatorWire {
    PlainCfg,
    CfgRescale,
    QwenChannelL2NormRescale,
    BooguResidualCfgNegated,
    Apg,
    CfgPp,
    Pag,
}

impl GuidanceOperatorWire {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PlainCfg => "plain_cfg",
            Self::CfgRescale => "cfg_rescale",
            Self::QwenChannelL2NormRescale => "qwen_channel_l2_norm_rescale",
            Self::BooguResidualCfgNegated => "boogu_residual_cfg_negated",
            Self::Apg => "apg",
            Self::CfgPp => "cfg_pp",
            Self::Pag => "pag",
        }
    }
}

/// Canonical identifier for an independently shaped/timed latent stream (`PIPE-4`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamIdWire {
    Video,
    Audio,
    Joint,
    Named(String),
}

impl StreamIdWire {
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Joint => "joint",
            Self::Named(name) => name.as_str(),
        }
    }
}

/// Pass-local adapter weight override matching `gen_core::PhaseAdapter`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseAdapterWire {
    pub adapter: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f32>,
}

/// Explicit transition entering a chained denoise pass (`PIPE-4`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ChainedDenoiseTransitionModeWire {
    Start,
    Continue,
    #[default]
    Renoise,
    LatentResample {
        spatial_factor: (u16, u16),
        temporal_factor: u16,
    },
    PixelRoundTrip {
        width: u32,
        height: u32,
    },
    RouteSupplied {
        route_key: String,
    },
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ChainedDenoiseTransitionModeDe {
    Start {},
    Continue {},
    Renoise {},
    LatentResample {
        spatial_factor: (u16, u16),
        temporal_factor: u16,
    },
    PixelRoundTrip {
        width: u32,
        height: u32,
    },
    RouteSupplied {
        route_key: String,
    },
}

impl<'de> Deserialize<'de> for ChainedDenoiseTransitionModeWire {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(
            match ChainedDenoiseTransitionModeDe::deserialize(deserializer)? {
                ChainedDenoiseTransitionModeDe::Start {} => Self::Start,
                ChainedDenoiseTransitionModeDe::Continue {} => Self::Continue,
                ChainedDenoiseTransitionModeDe::Renoise {} => Self::Renoise,
                ChainedDenoiseTransitionModeDe::LatentResample {
                    spatial_factor,
                    temporal_factor,
                } => Self::LatentResample {
                    spatial_factor,
                    temporal_factor,
                },
                ChainedDenoiseTransitionModeDe::PixelRoundTrip { width, height } => {
                    Self::PixelRoundTrip { width, height }
                }
                ChainedDenoiseTransitionModeDe::RouteSupplied { route_key } => {
                    Self::RouteSupplied { route_key }
                }
            },
        )
    }
}

impl ChainedDenoiseTransitionModeWire {
    #[must_use]
    pub const fn requires_clean_estimate(&self) -> bool {
        matches!(
            self,
            Self::Renoise | Self::LatentResample { .. } | Self::PixelRoundTrip { .. }
        )
    }

    #[must_use]
    pub const fn forces_history_reset(&self) -> bool {
        !matches!(self, Self::Continue)
    }

    pub fn validate(&self, pass_index: usize) -> Result<(), ValidationRefusal> {
        let field =
            format!("advanced.{CHAINED_DENOISE_PASSES_KEY}.passes[{pass_index}].transition");
        if pass_index == 0 && matches!(self, Self::Continue) {
            return Err(ValidationRefusal::new(
                field,
                "pass 0 cannot use Continue transition (no preceding pass)",
            ));
        }
        match self {
            Self::Start => {
                if pass_index > 0 {
                    return Err(ValidationRefusal::new(
                        field,
                        format!("pass {pass_index} cannot use Start transition (Start is reserved for pass 0)"),
                    ));
                }
            }
            Self::Continue | Self::Renoise => {}
            Self::LatentResample {
                spatial_factor,
                temporal_factor,
            } => {
                if spatial_factor.0 == 0 || spatial_factor.1 == 0 || *temporal_factor == 0 {
                    return Err(ValidationRefusal::new(
                        field,
                        format!(
                            "pass {pass_index} LatentResample factors spatial={spatial_factor:?} temporal={temporal_factor} must be non-zero"
                        ),
                    ));
                }
            }
            Self::PixelRoundTrip { width, height } => {
                if *width == 0 || *height == 0 {
                    return Err(ValidationRefusal::new(
                        field,
                        format!(
                            "pass {pass_index} PixelRoundTrip dimensions {width}x{height} must be non-zero"
                        ),
                    ));
                }
            }
            Self::RouteSupplied { route_key } => {
                if route_key.trim().is_empty() {
                    return Err(ValidationRefusal::new(
                        field,
                        format!("pass {pass_index} RouteSupplied transition requires non-empty route_key"),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Explicit pass-boundary seed derivation policy (`PIPE-3`, `PIPE-11`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ChainedDenoiseSeedPolicyWire {
    #[default]
    AbsoluteDomainSeparated,
    LegacyPassSeed,
    Explicit {
        #[serde(with = "u64_decimal_string")]
        seed: u64,
    },
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ChainedDenoiseSeedPolicyDe {
    AbsoluteDomainSeparated {},
    LegacyPassSeed {},
    Explicit {
        #[serde(with = "u64_decimal_string")]
        seed: u64,
    },
}

impl<'de> Deserialize<'de> for ChainedDenoiseSeedPolicyWire {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(
            match ChainedDenoiseSeedPolicyDe::deserialize(deserializer)? {
                ChainedDenoiseSeedPolicyDe::AbsoluteDomainSeparated {} => {
                    Self::AbsoluteDomainSeparated
                }
                ChainedDenoiseSeedPolicyDe::LegacyPassSeed {} => Self::LegacyPassSeed,
                ChainedDenoiseSeedPolicyDe::Explicit { seed } => Self::Explicit { seed },
            },
        )
    }
}

/// Explicit solver-history rule entering a chained denoise pass (`PIPE-3`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ChainedDenoiseHistoryPolicyWire {
    #[default]
    Reset,
    Carry,
}

/// One authored pass inside [`ChainedDenoisePassesWireConfig`], matching
/// `gen_core::ChainedDenoisePassEntry` verbatim.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChainedDenoisePassEntryWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass_role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denoise: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance_operator: Option<GuidanceOperatorWire>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adapters: Vec<PhaseAdapterWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition: Option<ChainedDenoiseTransitionModeWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate_source: Option<EstimateSourceWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<ChainedDenoiseHistoryPolicyWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_policy: Option<ChainedDenoiseSeedPolicyWire>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_streams: Vec<StreamIdWire>,
}

impl ChainedDenoisePassEntryWire {
    #[must_use]
    pub fn resolved_transition(&self, pass_index: usize) -> ChainedDenoiseTransitionModeWire {
        self.transition.clone().unwrap_or(if pass_index == 0 {
            ChainedDenoiseTransitionModeWire::Start
        } else {
            ChainedDenoiseTransitionModeWire::Renoise
        })
    }

    #[must_use]
    pub fn resolved_role(&self, pass_index: usize) -> String {
        self.pass_role
            .clone()
            .unwrap_or_else(|| format!("user_pass_{pass_index}"))
    }
}

/// Versioned `advanced.chainedDenoisePasses` wire config matching
/// `gen_core::ChainedDenoisePassesSpec` verbatim (`FEAT-2`, `OPT-6`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChainedDenoisePassesWireConfig {
    pub version: u32,
    pub passes: Vec<ChainedDenoisePassEntryWire>,
}

impl ChainedDenoisePassesWireConfig {
    pub fn new(passes: Vec<ChainedDenoisePassEntryWire>) -> Self {
        Self {
            version: CHAINED_DENOISE_PASSES_VERSION,
            passes,
        }
    }

    pub fn validate_structure(&self) -> Result<(), ValidationRefusal> {
        if self.version != CHAINED_DENOISE_PASSES_VERSION {
            return Err(ValidationRefusal::new(
                format!("advanced.{CHAINED_DENOISE_PASSES_KEY}.version"),
                format!(
                    "advanced.{CHAINED_DENOISE_PASSES_KEY}.version must be {CHAINED_DENOISE_PASSES_VERSION} (got {})",
                    self.version
                ),
            ));
        }
        if self.passes.is_empty() {
            return Err(ValidationRefusal::new(
                format!("advanced.{CHAINED_DENOISE_PASSES_KEY}.passes"),
                format!(
                    "advanced.{CHAINED_DENOISE_PASSES_KEY}.passes must contain at least one pass (omit the feature for a standard single-pass run)"
                ),
            ));
        }

        let mut seen_roles = BTreeSet::new();
        for (index, pass) in self.passes.iter().enumerate() {
            let prefix = format!("advanced.{CHAINED_DENOISE_PASSES_KEY}.passes[{index}]");
            let role = pass.resolved_role(index);
            if role.trim().is_empty() {
                return Err(ValidationRefusal::new(
                    format!("{prefix}.pass_role"),
                    format!("pass {index} pass_role must not be empty"),
                ));
            }
            if !seen_roles.insert(role.clone()) {
                return Err(ValidationRefusal::new(
                    format!("{prefix}.pass_role"),
                    format!("duplicate pass_role '{role}' at pass {index}"),
                ));
            }
            if let Some(steps) = pass.steps {
                if steps == 0 {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.steps"),
                        format!("pass {index} steps must be >= 1"),
                    ));
                }
            }
            if let Some(denoise) = pass.denoise {
                if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.denoise"),
                        format!("pass {index} denoise {denoise} must be finite and in (0.0, 1.0]"),
                    ));
                }
            }
            if let Some(guidance) = pass.guidance {
                if !guidance.is_finite() {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.guidance"),
                        format!("pass {index} guidance {guidance} must be finite"),
                    ));
                }
            }
            if let Some(ref sampler) = pass.sampler {
                if sampler.trim().is_empty() {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.sampler"),
                        format!("pass {index} sampler must not be empty"),
                    ));
                }
            }
            if let Some(ref scheduler) = pass.scheduler {
                if scheduler.trim().is_empty() {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.scheduler"),
                        format!("pass {index} scheduler must not be empty"),
                    ));
                }
            }
            let mut seen_adapters = BTreeSet::new();
            for entry in &pass.adapters {
                if !seen_adapters.insert(entry.adapter) {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.adapters"),
                        format!(
                            "pass {index} overrides adapter index {} more than once",
                            entry.adapter
                        ),
                    ));
                }
                if let Some(w) = entry.weight {
                    if !w.is_finite() {
                        return Err(ValidationRefusal::new(
                            format!("{prefix}.adapters"),
                            format!(
                                "pass {index} adapter {} weight {w} must be finite",
                                entry.adapter
                            ),
                        ));
                    }
                }
            }
            let transition = pass.resolved_transition(index);
            transition.validate(index)?;
            let history = pass
                .history
                .unwrap_or(ChainedDenoiseHistoryPolicyWire::Reset);
            if history == ChainedDenoiseHistoryPolicyWire::Carry {
                if index == 0 {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.history"),
                        "pass 0 cannot use history=carry (no preceding pass)",
                    ));
                }
                if transition.forces_history_reset() {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.history"),
                        format!(
                            "pass {index} cannot carry solver history across {transition:?} transition (history=reset is mandatory across any re-noise or geometry change)"
                        ),
                    ));
                }
            }
            let mut seen_streams = BTreeSet::new();
            for stream in &pass.target_streams {
                if !seen_streams.insert(stream.clone()) {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.target_streams"),
                        format!(
                            "pass {index} lists duplicate target stream '{}'",
                            stream.as_str()
                        ),
                    ));
                }
            }
        }

        Ok(())
    }
}

// =================================================================================================
// Whole-Job Work Limits & Checked Accounting (`§6.15`, `M10`, `SW-7046` / `SW-7048`)
// =================================================================================================

/// Versioned whole-job work and retained-output caps matching `gen_core::WholeJobWorkLimits`
/// verbatim (`§6.15`, `ADM-3`, `OPT-6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WholeJobWorkLimits {
    pub version: u32,
    pub max_authored_passes: u64,
    pub max_total_passes_per_sample: u64,
    pub max_expanded_passes: u64,
    pub max_executed_outer_steps: u64,
    pub max_solver_evaluations: u64,
    pub max_endpoint_evaluations: u64,
    pub max_retained_output_bytes: u64,
}

impl WholeJobWorkLimits {
    #[must_use]
    pub const fn v1() -> Self {
        Self {
            version: WHOLE_JOB_LIMITS_VERSION,
            max_authored_passes: 16,
            max_total_passes_per_sample: 32,
            max_expanded_passes: 256,
            max_executed_outer_steps: 16_384,
            max_solver_evaluations: 65_536,
            max_endpoint_evaluations: 1_024,
            max_retained_output_bytes: 4 * 1024 * 1024 * 1024, // 4 GiB
        }
    }

    pub fn validate_version(&self) -> Result<(), ValidationRefusal> {
        if self.version != WHOLE_JOB_LIMITS_VERSION {
            return Err(ValidationRefusal::new(
                format!("advanced.{CHAINED_DENOISE_PASSES_KEY}"),
                format!(
                    "whole_job_work_limits version {} is unsupported (expected {})",
                    self.version, WHOLE_JOB_LIMITS_VERSION
                ),
            ));
        }
        Ok(())
    }
}

impl Default for WholeJobWorkLimits {
    fn default() -> Self {
        Self::v1()
    }
}

/// Stable, machine-readable refusal codes emitted by whole-job work validation (`§6.15`, `M10`).
/// Identical to `gen_core::WholeJobWorkIssueCode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WholeJobWorkIssueCode {
    WholeJobWorkOverflow,
    WholeJobAuthoredPassesExceeded,
    WholeJobTotalPassesExceeded,
    WholeJobExpandedPassesExceeded,
    WholeJobExecutedStepsExceeded,
    WholeJobSolverEvaluationsExceeded,
    WholeJobEndpointEvaluationsExceeded,
    WholeJobRetainedOutputBytesExceeded,
}

impl WholeJobWorkIssueCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WholeJobWorkOverflow => "whole_job_work_overflow",
            Self::WholeJobAuthoredPassesExceeded => "whole_job_authored_passes_exceeded",
            Self::WholeJobTotalPassesExceeded => "whole_job_total_passes_exceeded",
            Self::WholeJobExpandedPassesExceeded => "whole_job_expanded_passes_exceeded",
            Self::WholeJobExecutedStepsExceeded => "whole_job_executed_steps_exceeded",
            Self::WholeJobSolverEvaluationsExceeded => "whole_job_solver_evaluations_exceeded",
            Self::WholeJobEndpointEvaluationsExceeded => "whole_job_endpoint_evaluations_exceeded",
            Self::WholeJobRetainedOutputBytesExceeded => "whole_job_retained_output_bytes_exceeded",
        }
    }
}

impl fmt::Display for WholeJobWorkIssueCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed pre-allocation refusal produced when whole-job expanded work overflows or exceeds
/// [`WholeJobWorkLimits`] (`§6.15`, `M10`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WholeJobWorkRefusal {
    pub version: u32,
    pub code: WholeJobWorkIssueCode,
    pub dimension: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual: Option<u64>,
    pub limit: u64,
    pub detail: String,
}

impl WholeJobWorkRefusal {
    #[must_use]
    pub fn overflow(
        limits: &WholeJobWorkLimits,
        dimension: impl Into<String>,
        limit: u64,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            version: limits.version,
            code: WholeJobWorkIssueCode::WholeJobWorkOverflow,
            dimension: dimension.into(),
            actual: None,
            limit,
            detail: detail.into(),
        }
    }

    #[must_use]
    pub fn exceeded(
        limits: &WholeJobWorkLimits,
        code: WholeJobWorkIssueCode,
        dimension: impl Into<String>,
        actual: u64,
        limit: u64,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            version: limits.version,
            code,
            dimension: dimension.into(),
            actual: Some(actual),
            limit,
            detail: detail.into(),
        }
    }

    #[must_use]
    pub fn into_validation_refusal(self, field: impl Into<String>) -> ValidationRefusal {
        let context = json!({
            "version": self.version,
            "dimension": self.dimension,
            "actual": self.actual,
            "limit": self.limit,
        });
        ValidationRefusal::with_code(self.code.as_str(), field, self.to_string(), context)
    }
}

impl fmt::Display for WholeJobWorkRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.actual {
            Some(actual) => write!(
                f,
                "{} ({} = {} exceeds limit {}): {}",
                self.code, self.dimension, actual, self.limit, self.detail
            ),
            None => write!(
                f,
                "{} ({} overflow, limit {}): {}",
                self.code, self.dimension, self.limit, self.detail
            ),
        }
    }
}

impl std::error::Error for WholeJobWorkRefusal {}

/// Per-pass work descriptor consumed by [`validate_whole_job_work`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassWorkSpec {
    #[serde(default)]
    pub is_nested_native: bool,
    pub executed_steps: u64,
    pub evals_per_step: u64,
    #[serde(default)]
    pub endpoint_evaluations: u64,
    #[serde(default)]
    pub conditional_region_max_evals: u64,
    #[serde(default)]
    pub retained_intermediate_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explicit_step_evaluations: Option<u64>,
}

impl PassWorkSpec {
    #[must_use]
    pub const fn authored(executed_steps: u64, evals_per_step: u64) -> Self {
        Self {
            is_nested_native: false,
            executed_steps,
            evals_per_step,
            endpoint_evaluations: 0,
            conditional_region_max_evals: 0,
            retained_intermediate_bytes: 0,
            explicit_step_evaluations: None,
        }
    }

    #[must_use]
    pub const fn nested_native(executed_steps: u64, evals_per_step: u64) -> Self {
        Self {
            is_nested_native: true,
            executed_steps,
            evals_per_step,
            endpoint_evaluations: 0,
            conditional_region_max_evals: 0,
            retained_intermediate_bytes: 0,
            explicit_step_evaluations: None,
        }
    }

    #[must_use]
    pub const fn with_endpoint_evaluations(mut self, endpoint_evaluations: u64) -> Self {
        self.endpoint_evaluations = endpoint_evaluations;
        self
    }

    #[must_use]
    pub const fn with_conditional_region_max_evals(
        mut self,
        conditional_region_max_evals: u64,
    ) -> Self {
        self.conditional_region_max_evals = conditional_region_max_evals;
        self
    }

    #[must_use]
    pub const fn with_retained_intermediate_bytes(
        mut self,
        retained_intermediate_bytes: u64,
    ) -> Self {
        self.retained_intermediate_bytes = retained_intermediate_bytes;
        self
    }
}

/// Complete checked input to [`validate_whole_job_work`] (`§6.15`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WholeJobWorkInput {
    pub sample_count: u64,
    pub authored_passes: u64,
    pub nested_native_passes: u64,
    pub passes: Vec<PassWorkSpec>,
    pub job_wide_evaluations: u64,
    pub job_wide_endpoint_evaluations: u64,
    pub per_sample_final_output_bytes: u64,
    pub job_wide_retained_output_bytes: u64,
}

impl Default for WholeJobWorkInput {
    fn default() -> Self {
        Self {
            sample_count: 1,
            authored_passes: 0,
            nested_native_passes: 0,
            passes: Vec::new(),
            job_wide_evaluations: 0,
            job_wide_endpoint_evaluations: 0,
            per_sample_final_output_bytes: 0,
            job_wide_retained_output_bytes: 0,
        }
    }
}

impl WholeJobWorkInput {
    #[must_use]
    pub fn from_passes(
        sample_count: u64,
        passes: Vec<PassWorkSpec>,
        per_sample_final_output_bytes: u64,
    ) -> Self {
        let mut authored_passes = 0u64;
        let mut nested_native_passes = 0u64;
        for pass in &passes {
            if pass.is_nested_native {
                nested_native_passes += 1;
            } else {
                authored_passes += 1;
            }
        }
        Self {
            sample_count,
            authored_passes,
            nested_native_passes,
            passes,
            job_wide_evaluations: 0,
            job_wide_endpoint_evaluations: 0,
            per_sample_final_output_bytes,
            job_wide_retained_output_bytes: 0,
        }
    }
}

/// Exact checked whole-job work totals returned on successful admission (`§6.15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WholeJobWorkAccounting {
    pub version: u32,
    pub sample_count: u64,
    pub authored_passes: u64,
    pub nested_native_passes: u64,
    pub total_passes_per_sample: u64,
    pub expanded_passes: u64,
    pub executed_outer_steps: u64,
    pub solver_evaluations: u64,
    pub endpoint_evaluations: u64,
    pub retained_output_bytes: u64,
}

/// Exact denoiser sub-evaluations per outer step matching `gen_core::solver_stages_per_step`.
#[must_use]
pub fn solver_stages_per_step(sampler: &str) -> u64 {
    match sampler.trim().to_ascii_lowercase().as_str() {
        "rk4" => 4,
        "heun" | "heunpp2" | "dpmpp_sde" | "dpmpp_2s" | "dpmpp_2s_ancestral" | "midpoint" => 2,
        _ => 1,
    }
}

/// Effective guidance evaluation multiplier matching `gen_core::guidance_eval_multiplier`.
#[must_use]
pub fn guidance_eval_multiplier(
    supports_guidance: bool,
    guidance_scale: Option<f32>,
    guidance_operator: Option<GuidanceOperatorWire>,
    pag_active: bool,
) -> u64 {
    if !supports_guidance {
        return 1;
    }
    let cfg_active = guidance_scale.is_none_or(|g| g > 1.0);
    if pag_active || matches!(guidance_operator, Some(GuidanceOperatorWire::Pag)) {
        return if cfg_active { 3 } else { 2 };
    }
    match guidance_operator {
        Some(GuidanceOperatorWire::CfgPp) => 2,
        Some(_) | None => {
            if cfg_active {
                2
            } else {
                1
            }
        }
    }
}

/// Effective guidance evaluation multiplier from request-level string/method knobs, matching
/// `gen_core::guidance_method_eval_multiplier`.
#[must_use]
pub fn guidance_method_eval_multiplier(
    supports_guidance: bool,
    guidance_scale: Option<f32>,
    guidance_method: Option<&str>,
    pag_active: bool,
    image_guidance: Option<f32>,
) -> u64 {
    let op = guidance_method.and_then(|method| match method {
        "cfg" | "plain_cfg" => Some(GuidanceOperatorWire::PlainCfg),
        "cfg_rescale" => Some(GuidanceOperatorWire::CfgRescale),
        "apg" => Some(GuidanceOperatorWire::Apg),
        "cfg_pp" => Some(GuidanceOperatorWire::CfgPp),
        "pag" => Some(GuidanceOperatorWire::Pag),
        _ => None,
    });
    let base = guidance_eval_multiplier(supports_guidance, guidance_scale, op, pag_active);
    if supports_guidance && image_guidance.is_some_and(|ig| ig > 1.0) {
        base.saturating_add(1)
    } else {
        base
    }
}

/// Checked `solver_stages * guidance_mult`.
pub fn checked_evals_per_step(
    sampler: &str,
    guidance_mult: u64,
    limits: &WholeJobWorkLimits,
) -> Result<u64, WholeJobWorkRefusal> {
    let stages = solver_stages_per_step(sampler);
    stages.checked_mul(guidance_mult).ok_or_else(|| {
        WholeJobWorkRefusal::overflow(
            limits,
            "solver_evaluations",
            limits.max_solver_evaluations,
            format!(
                "evals_per_step overflowed ({stages} solver stages * {guidance_mult} guidance)"
            ),
        )
    })
}

/// Checked ComfyUI fresh-schedule step count `floor(steps / denoise)` bounded by
/// [`MAX_FRESH_SCHEDULE_STEPS`].
pub fn checked_denoise_pass_schedule_steps(
    steps: u32,
    denoise: f32,
    limits: &WholeJobWorkLimits,
) -> Result<usize, WholeJobWorkRefusal> {
    let steps_u64 = u64::from(steps.max(1));
    if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "fresh_schedule_steps",
            MAX_FRESH_SCHEDULE_STEPS,
            format!("denoise {denoise} must be finite and in (0.0, 1.0]"),
        ));
    }
    if denoise > 0.9999 {
        if steps_u64 > MAX_FRESH_SCHEDULE_STEPS {
            return Err(WholeJobWorkRefusal::overflow(
                limits,
                "fresh_schedule_steps",
                MAX_FRESH_SCHEDULE_STEPS,
                format!("schedule steps {steps_u64} exceeds ceiling {MAX_FRESH_SCHEDULE_STEPS}"),
            ));
        }
        return usize::try_from(steps_u64).map_err(|_| {
            WholeJobWorkRefusal::overflow(
                limits,
                "fresh_schedule_steps",
                MAX_FRESH_SCHEDULE_STEPS,
                format!("schedule steps {steps_u64} exceeds platform usize"),
            )
        });
    }
    let ratio = f64::from(steps as f32 / denoise);
    if !ratio.is_finite() || ratio < 0.0 || ratio > MAX_FRESH_SCHEDULE_STEPS as f64 {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "fresh_schedule_steps",
            MAX_FRESH_SCHEDULE_STEPS,
            format!(
                "fresh schedule expansion steps={steps} / denoise={denoise} ({ratio}) exceeds ceiling {MAX_FRESH_SCHEDULE_STEPS}"
            ),
        ));
    }
    let expanded = (ratio.floor() as u64).max(steps_u64);
    if expanded > MAX_FRESH_SCHEDULE_STEPS {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "fresh_schedule_steps",
            MAX_FRESH_SCHEDULE_STEPS,
            format!(
                "fresh schedule expansion {expanded} exceeds ceiling {MAX_FRESH_SCHEDULE_STEPS}"
            ),
        ));
    }
    usize::try_from(expanded).map_err(|_| {
        WholeJobWorkRefusal::overflow(
            limits,
            "fresh_schedule_steps",
            MAX_FRESH_SCHEDULE_STEPS,
            format!("schedule steps {expanded} exceeds platform usize"),
        )
    })
}

/// Checked retained byte size of one rendered image (`width * height * channels * bytes_per_channel`).
pub fn checked_image_output_bytes(
    width: u32,
    height: u32,
    rgba: bool,
    hdr: bool,
    limits: &WholeJobWorkLimits,
) -> Result<u64, WholeJobWorkRefusal> {
    let channels: u64 = if rgba { 4 } else { 3 };
    let bytes_per_channel: u64 = if hdr { 4 } else { 1 };
    let bytes_per_pixel = channels * bytes_per_channel;
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(bytes_per_pixel))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "retained_output_bytes",
                limits.max_retained_output_bytes,
                format!(
                    "image output byte calculation overflowed for {width}x{height} ({bytes_per_pixel} B/px)"
                ),
            )
        })
}

/// Checked retained byte size of one rendered video clip.
pub fn checked_video_output_bytes(
    width: u32,
    height: u32,
    frames: u32,
    rgba: bool,
    hdr: bool,
    limits: &WholeJobWorkLimits,
) -> Result<u64, WholeJobWorkRefusal> {
    let per_frame = checked_image_output_bytes(width, height, rgba, hdr, limits)?;
    per_frame
        .checked_mul(u64::from(frames.max(1)))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "retained_output_bytes",
                limits.max_retained_output_bytes,
                format!(
                    "video output byte calculation overflowed for {width}x{height} x {} frame(s)",
                    frames.max(1)
                ),
            )
        })
}

/// Checked retained byte size of one rendered PCM audio clip.
pub fn checked_audio_output_bytes(
    duration_secs: f32,
    sample_rate: u32,
    audio_channels: u32,
    bytes_per_sample: u64,
    limits: &WholeJobWorkLimits,
) -> Result<u64, WholeJobWorkRefusal> {
    if !duration_secs.is_finite() || duration_secs < 0.0 {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "retained_output_bytes",
            limits.max_retained_output_bytes,
            format!("non-finite or negative audio duration {duration_secs}s"),
        ));
    }
    let samples_f64 = (f64::from(duration_secs) * f64::from(sample_rate)).ceil();
    const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_991.0;
    if !samples_f64.is_finite() || !(0.0..=MAX_EXACT_F64_INT).contains(&samples_f64) {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "retained_output_bytes",
            limits.max_retained_output_bytes,
            format!(
                "audio sample count overflowed for duration={duration_secs}s @ {sample_rate}Hz"
            ),
        ));
    }
    let samples = samples_f64 as u64;
    samples
        .checked_mul(u64::from(audio_channels))
        .and_then(|s| s.checked_mul(bytes_per_sample))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "retained_output_bytes",
                limits.max_retained_output_bytes,
                format!(
                    "audio output byte calculation overflowed for {samples} samples x {audio_channels}ch x {bytes_per_sample}B"
                ),
            )
        })
}

/// Core checked whole-job work validator (`§6.15`, `M10`), matching
/// `gen_core::validate_whole_job_work` check-for-check.
pub fn validate_whole_job_work(
    input: &WholeJobWorkInput,
    limits: &WholeJobWorkLimits,
) -> Result<WholeJobWorkAccounting, WholeJobWorkRefusal> {
    if input.sample_count == 0 {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "sample_count",
            limits.max_expanded_passes,
            "sample_count must be >= 1 (0 would zero out per-sample work and retained-output caps)",
        ));
    }

    if input.authored_passes > limits.max_authored_passes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded,
            "authored_passes",
            input.authored_passes,
            limits.max_authored_passes,
            format!(
                "authored passes {} exceeds cap {}",
                input.authored_passes, limits.max_authored_passes
            ),
        ));
    }

    let total_passes_per_sample = input
        .authored_passes
        .checked_add(input.nested_native_passes)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "total_passes_per_sample",
                limits.max_total_passes_per_sample,
                format!(
                    "total passes per sample overflowed ({} + {})",
                    input.authored_passes, input.nested_native_passes
                ),
            )
        })?;
    if total_passes_per_sample > limits.max_total_passes_per_sample {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobTotalPassesExceeded,
            "total_passes_per_sample",
            total_passes_per_sample,
            limits.max_total_passes_per_sample,
            format!(
                "total passes per sample {total_passes_per_sample} (authored {} + nested native {}) exceeds cap {}",
                input.authored_passes,
                input.nested_native_passes,
                limits.max_total_passes_per_sample
            ),
        ));
    }

    let actual_pass_entries = input.passes.len() as u64;
    if actual_pass_entries > limits.max_total_passes_per_sample {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobTotalPassesExceeded,
            "total_passes_per_sample",
            actual_pass_entries,
            limits.max_total_passes_per_sample,
            format!(
                "pass descriptor count {actual_pass_entries} exceeds total_passes_per_sample cap {}",
                limits.max_total_passes_per_sample
            ),
        ));
    }

    let mut actual_authored_entries = 0u64;
    let mut actual_nested_entries = 0u64;
    for pass in &input.passes {
        if pass.is_nested_native {
            actual_nested_entries += 1;
        } else {
            actual_authored_entries += 1;
        }
    }
    let effective_authored_passes = input.authored_passes.max(actual_authored_entries);
    if effective_authored_passes > limits.max_authored_passes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded,
            "authored_passes",
            effective_authored_passes,
            limits.max_authored_passes,
            format!(
                "authored passes {effective_authored_passes} (declared {}, actual pass entries {actual_authored_entries}) exceeds cap {}",
                input.authored_passes, limits.max_authored_passes
            ),
        ));
    }
    let effective_nested_native_passes = input.nested_native_passes.max(actual_nested_entries);
    let effective_total_passes_per_sample = effective_authored_passes
        .checked_add(effective_nested_native_passes)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "total_passes_per_sample",
                limits.max_total_passes_per_sample,
                format!(
                    "total passes per sample overflowed ({effective_authored_passes} + {effective_nested_native_passes})"
                ),
            )
        })?;
    if effective_total_passes_per_sample > limits.max_total_passes_per_sample {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobTotalPassesExceeded,
            "total_passes_per_sample",
            effective_total_passes_per_sample,
            limits.max_total_passes_per_sample,
            format!(
                "total passes per sample {effective_total_passes_per_sample} exceeds cap {}",
                limits.max_total_passes_per_sample
            ),
        ));
    }

    let expanded_passes = input
        .sample_count
        .checked_mul(effective_total_passes_per_sample)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "expanded_passes",
                limits.max_expanded_passes,
                format!(
                    "expanded passes overflowed (sample_count={} * total_passes_per_sample={})",
                    input.sample_count, effective_total_passes_per_sample
                ),
            )
        })?;
    if expanded_passes > limits.max_expanded_passes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobExpandedPassesExceeded,
            "expanded_passes",
            expanded_passes,
            limits.max_expanded_passes,
            format!(
                "expanded passes {expanded_passes} ({} samples * {effective_total_passes_per_sample} passes/sample) exceeds cap {}",
                input.sample_count, limits.max_expanded_passes
            ),
        ));
    }

    let mut per_sample_steps = 0u64;
    let mut per_sample_evals = 0u64;
    let mut per_sample_endpoint_evals = 0u64;
    let mut per_sample_retained_intermediate_bytes = 0u64;

    for (idx, pass) in input.passes.iter().enumerate() {
        per_sample_steps = per_sample_steps
            .checked_add(pass.executed_steps)
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "executed_outer_steps",
                    limits.max_executed_outer_steps,
                    format!(
                        "per-sample executed_outer_steps overflowed at pass {idx} (+{})",
                        pass.executed_steps
                    ),
                )
            })?;

        let pass_step_evals = match pass.explicit_step_evaluations {
            Some(explicit) => explicit,
            None => pass
                .executed_steps
                .checked_mul(pass.evals_per_step)
                .ok_or_else(|| {
                    WholeJobWorkRefusal::overflow(
                        limits,
                        "solver_evaluations",
                        limits.max_solver_evaluations,
                        format!(
                            "pass {idx} step evaluations overflowed ({} steps * {} evals/step)",
                            pass.executed_steps, pass.evals_per_step
                        ),
                    )
                })?,
        };

        let pass_total_evals = pass_step_evals
            .checked_add(pass.endpoint_evaluations)
            .and_then(|v| v.checked_add(pass.conditional_region_max_evals))
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "solver_evaluations",
                    limits.max_solver_evaluations,
                    format!(
                        "pass {idx} total evaluations overflowed (step_evals={pass_step_evals}, endpoint_evals={}, conditional_region_max_evals={})",
                        pass.endpoint_evaluations, pass.conditional_region_max_evals
                    ),
                )
            })?;

        per_sample_evals = per_sample_evals
            .checked_add(pass_total_evals)
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "solver_evaluations",
                    limits.max_solver_evaluations,
                    format!(
                        "per-sample solver_evaluations overflowed at pass {idx} (+{pass_total_evals})"
                    ),
                )
            })?;

        per_sample_endpoint_evals = per_sample_endpoint_evals
            .checked_add(pass.endpoint_evaluations)
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "endpoint_evaluations",
                    limits.max_endpoint_evaluations,
                    format!(
                        "per-sample endpoint_evaluations overflowed at pass {idx} (+{})",
                        pass.endpoint_evaluations
                    ),
                )
            })?;

        per_sample_retained_intermediate_bytes = per_sample_retained_intermediate_bytes
            .checked_add(pass.retained_intermediate_bytes)
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "retained_output_bytes",
                    limits.max_retained_output_bytes,
                    format!(
                        "per-sample retained intermediate bytes overflowed at pass {idx} (+{})",
                        pass.retained_intermediate_bytes
                    ),
                )
            })?;
    }

    let executed_outer_steps = input
        .sample_count
        .checked_mul(per_sample_steps)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "executed_outer_steps",
                limits.max_executed_outer_steps,
                format!(
                    "executed_outer_steps overflowed (sample_count={} * per_sample_steps={per_sample_steps})",
                    input.sample_count
                ),
            )
        })?;
    if executed_outer_steps > limits.max_executed_outer_steps {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobExecutedStepsExceeded,
            "executed_outer_steps",
            executed_outer_steps,
            limits.max_executed_outer_steps,
            format!(
                "executed outer steps {executed_outer_steps} ({} samples * {per_sample_steps} steps/sample) exceeds cap {}",
                input.sample_count, limits.max_executed_outer_steps
            ),
        ));
    }

    let solver_evaluations = input
        .sample_count
        .checked_mul(per_sample_evals)
        .and_then(|v| v.checked_add(input.job_wide_evaluations))
        .and_then(|v| v.checked_add(input.job_wide_endpoint_evaluations))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "solver_evaluations",
                limits.max_solver_evaluations,
                format!(
                    "solver_evaluations overflowed (sample_count={} * per_sample_evals={per_sample_evals} + job_wide={} + job_wide_endpoint={})",
                    input.sample_count,
                    input.job_wide_evaluations,
                    input.job_wide_endpoint_evaluations
                ),
            )
        })?;
    if solver_evaluations > limits.max_solver_evaluations {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobSolverEvaluationsExceeded,
            "solver_evaluations",
            solver_evaluations,
            limits.max_solver_evaluations,
            format!(
                "solver evaluations {solver_evaluations} exceeds cap {}",
                limits.max_solver_evaluations
            ),
        ));
    }

    let endpoint_evaluations = input
        .sample_count
        .checked_mul(per_sample_endpoint_evals)
        .and_then(|v| v.checked_add(input.job_wide_endpoint_evaluations))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "endpoint_evaluations",
                limits.max_endpoint_evaluations,
                format!(
                    "endpoint_evaluations overflowed (sample_count={} * per_sample_endpoint_evals={per_sample_endpoint_evals} + job_wide_endpoint={})",
                    input.sample_count, input.job_wide_endpoint_evaluations
                ),
            )
        })?;
    if endpoint_evaluations > limits.max_endpoint_evaluations {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobEndpointEvaluationsExceeded,
            "endpoint_evaluations",
            endpoint_evaluations,
            limits.max_endpoint_evaluations,
            format!(
                "endpoint evaluations {endpoint_evaluations} exceeds cap {}",
                limits.max_endpoint_evaluations
            ),
        ));
    }

    let per_sample_retained_bytes = input
        .per_sample_final_output_bytes
        .checked_add(per_sample_retained_intermediate_bytes)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "retained_output_bytes",
                limits.max_retained_output_bytes,
                format!(
                    "per-sample retained output bytes overflowed (final={} + intermediate={per_sample_retained_intermediate_bytes})",
                    input.per_sample_final_output_bytes
                ),
            )
        })?;
    let retained_output_bytes = input
        .sample_count
        .checked_mul(per_sample_retained_bytes)
        .and_then(|v| v.checked_add(input.job_wide_retained_output_bytes))
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "retained_output_bytes",
                limits.max_retained_output_bytes,
                format!(
                    "retained_output_bytes overflowed (sample_count={} * per_sample_retained={per_sample_retained_bytes} + job_wide={})",
                    input.sample_count, input.job_wide_retained_output_bytes
                ),
            )
        })?;
    if retained_output_bytes > limits.max_retained_output_bytes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobRetainedOutputBytesExceeded,
            "retained_output_bytes",
            retained_output_bytes,
            limits.max_retained_output_bytes,
            format!(
                "retained output bytes {retained_output_bytes} exceeds cap {}",
                limits.max_retained_output_bytes
            ),
        ));
    }

    Ok(WholeJobWorkAccounting {
        version: limits.version,
        sample_count: input.sample_count,
        authored_passes: effective_authored_passes,
        nested_native_passes: effective_nested_native_passes,
        total_passes_per_sample: effective_total_passes_per_sample,
        expanded_passes,
        executed_outer_steps,
        solver_evaluations,
        endpoint_evaluations,
        retained_output_bytes,
    })
}

fn precheck_pass_counts(
    sample_count: u64,
    authored_passes: u64,
    nested_native_passes: u64,
    limits: &WholeJobWorkLimits,
) -> Result<(u64, u64), WholeJobWorkRefusal> {
    if sample_count == 0 {
        return Err(WholeJobWorkRefusal::overflow(
            limits,
            "sample_count",
            limits.max_expanded_passes,
            "sample_count must be >= 1",
        ));
    }
    if authored_passes > limits.max_authored_passes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded,
            "authored_passes",
            authored_passes,
            limits.max_authored_passes,
            format!(
                "authored passes {authored_passes} exceeds cap {}",
                limits.max_authored_passes
            ),
        ));
    }
    let total = authored_passes
        .checked_add(nested_native_passes)
        .ok_or_else(|| {
            WholeJobWorkRefusal::overflow(
                limits,
                "total_passes_per_sample",
                limits.max_total_passes_per_sample,
                format!("total passes per sample overflowed ({authored_passes} + {nested_native_passes})"),
            )
        })?;
    if total > limits.max_total_passes_per_sample {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobTotalPassesExceeded,
            "total_passes_per_sample",
            total,
            limits.max_total_passes_per_sample,
            format!(
                "total passes per sample {total} exceeds cap {}",
                limits.max_total_passes_per_sample
            ),
        ));
    }
    let expanded = sample_count.checked_mul(total).ok_or_else(|| {
        WholeJobWorkRefusal::overflow(
            limits,
            "expanded_passes",
            limits.max_expanded_passes,
            format!("expanded passes overflowed ({sample_count} * {total})"),
        )
    })?;
    if expanded > limits.max_expanded_passes {
        return Err(WholeJobWorkRefusal::exceeded(
            limits,
            WholeJobWorkIssueCode::WholeJobExpandedPassesExceeded,
            "expanded_passes",
            expanded,
            limits.max_expanded_passes,
            format!(
                "expanded passes {expanded} ({sample_count} samples * {total} passes/sample) exceeds cap {}",
                limits.max_expanded_passes
            ),
        ));
    }
    Ok((total, expanded))
}

/// Pre-allocation validation of a [`ChainedDenoisePassesWireConfig`] matching
/// `gen_core::validate_chained_denoise_spec_work` check-for-check (`§6.15`, `M10`).
#[allow(clippy::too_many_arguments)]
pub fn validate_chained_denoise_spec_work(
    spec: &ChainedDenoisePassesWireConfig,
    sample_count: u64,
    request_steps: Option<u32>,
    request_sampler: Option<&str>,
    request_guidance: Option<f32>,
    request_guidance_method: Option<&str>,
    default_steps: u32,
    default_sampler: &str,
    default_guidance: Option<f32>,
    supports_guidance: bool,
    pag_active: bool,
    initial_geometry: Option<(u32, u32)>,
    rgba: bool,
    hdr: bool,
    frames: u32,
    nested_native_passes: &[PassWorkSpec],
    extra_pass0_endpoint_evals: u64,
    limits: &WholeJobWorkLimits,
) -> Result<WholeJobWorkAccounting, WholeJobWorkRefusal> {
    let authored_passes = spec.passes.len() as u64;
    let nested_passes = nested_native_passes.len() as u64;
    let sample_count_u64 = sample_count.max(1);

    let (total_passes, _) =
        precheck_pass_counts(sample_count_u64, authored_passes, nested_passes, limits)?;

    let pass_capacity = usize::try_from(total_passes).map_err(|_| {
        WholeJobWorkRefusal::overflow(
            limits,
            "total_passes_per_sample",
            limits.max_total_passes_per_sample,
            format!("total passes per sample {total_passes} exceeds platform usize"),
        )
    })?;
    let mut pass_specs = Vec::with_capacity(pass_capacity);
    let mut current_geom = initial_geometry;
    let mut current_frames = u64::from(frames.max(1));

    for (idx, entry) in spec.passes.iter().enumerate() {
        let steps = entry.steps.or(request_steps).unwrap_or(default_steps);
        let sampler = entry
            .sampler
            .as_deref()
            .or(request_sampler)
            .unwrap_or(default_sampler);
        let guidance = entry.guidance.or(request_guidance).or(default_guidance);
        let guidance_mult = if entry.guidance_operator.is_some() {
            guidance_eval_multiplier(
                supports_guidance,
                guidance,
                entry.guidance_operator,
                pag_active,
            )
        } else {
            guidance_method_eval_multiplier(
                supports_guidance,
                guidance,
                request_guidance_method,
                pag_active,
                None,
            )
        };
        let evals_per_step = checked_evals_per_step(sampler, guidance_mult, limits)?;

        let transition_in = entry.resolved_transition(idx);
        current_geom = match transition_in {
            ChainedDenoiseTransitionModeWire::PixelRoundTrip { width, height } => {
                Some((width, height))
            }
            ChainedDenoiseTransitionModeWire::LatentResample {
                spatial_factor,
                temporal_factor,
            } => {
                let temporal_u64 = u64::from(temporal_factor.max(1));
                current_frames = current_frames.checked_mul(temporal_u64).ok_or_else(|| {
                    WholeJobWorkRefusal::overflow(
                        limits,
                        "retained_output_bytes",
                        limits.max_retained_output_bytes,
                        format!(
                            "pass {idx} LatentResample temporal_factor frame overflow ({current_frames} * {temporal_factor})"
                        ),
                    )
                })?;
                match current_geom {
                    Some((w, h)) => {
                        let next_w =
                            w.checked_mul(u32::from(spatial_factor.0)).ok_or_else(|| {
                                WholeJobWorkRefusal::overflow(
                                    limits,
                                    "retained_output_bytes",
                                    limits.max_retained_output_bytes,
                                    format!(
                                        "pass {idx} LatentResample width overflow ({w} * {})",
                                        spatial_factor.0
                                    ),
                                )
                            })?;
                        let next_h =
                            h.checked_mul(u32::from(spatial_factor.1)).ok_or_else(|| {
                                WholeJobWorkRefusal::overflow(
                                    limits,
                                    "retained_output_bytes",
                                    limits.max_retained_output_bytes,
                                    format!(
                                        "pass {idx} LatentResample height overflow ({h} * {})",
                                        spatial_factor.1
                                    ),
                                )
                            })?;
                        Some((next_w, next_h))
                    }
                    None => None,
                }
            }
            _ => current_geom,
        };

        let next_boundary_evals = spec
            .passes
            .get(idx + 1)
            .filter(|next| next.resolved_transition(idx + 1).requires_clean_estimate())
            .map_or(0u64, |next| {
                next.estimate_source
                    .unwrap_or_default()
                    .boundary_evaluations()
            });
        let endpoint_evals = if idx == 0 {
            next_boundary_evals
                .checked_add(extra_pass0_endpoint_evals)
                .ok_or_else(|| {
                    WholeJobWorkRefusal::overflow(
                        limits,
                        "endpoint_evaluations",
                        limits.max_endpoint_evaluations,
                        "pass 0 endpoint_evaluations overflowed",
                    )
                })?
        } else {
            next_boundary_evals
        };

        pass_specs.push(
            PassWorkSpec::authored(u64::from(steps), evals_per_step)
                .with_endpoint_evaluations(endpoint_evals),
        );
    }

    pass_specs.extend_from_slice(nested_native_passes);

    let per_sample_final_output_bytes = match current_geom {
        Some((w, h)) if w > 0 && h > 0 => {
            let per_frame = checked_image_output_bytes(w, h, rgba, hdr, limits)?;
            per_frame.checked_mul(current_frames).ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    limits,
                    "retained_output_bytes",
                    limits.max_retained_output_bytes,
                    format!(
                        "video output byte calculation overflowed for {w}x{h} x {current_frames} frame(s)"
                    ),
                )
            })?
        }
        _ => 0,
    };

    let input = WholeJobWorkInput {
        sample_count: sample_count_u64,
        authored_passes,
        nested_native_passes: nested_passes,
        passes: pass_specs,
        job_wide_evaluations: 0,
        job_wide_endpoint_evaluations: 0,
        per_sample_final_output_bytes,
        job_wide_retained_output_bytes: 0,
    };
    let accounting = validate_whole_job_work(&input, limits)?;

    for entry in &spec.passes {
        let steps = entry.steps.or(request_steps).unwrap_or(default_steps);
        let denoise = entry.denoise.unwrap_or(DEFAULT_PASS_DENOISE);
        if steps > 0 && denoise.is_finite() && denoise > 0.0 && denoise <= 1.0 {
            let _ = checked_denoise_pass_schedule_steps(steps, denoise, limits)?;
        }
    }

    Ok(accounting)
}

// =================================================================================================
// Wire Parsing, Shape Gate, and Model/Route-Aware Request Validation
// =================================================================================================

fn normalize_serde_path(raw_path: &str, detail: &str) -> String {
    if let Some(missing) = detail
        .strip_prefix("missing field `")
        .and_then(|rest| rest.split('`').next())
    {
        return match missing {
            "version" => format!("advanced.{CHAINED_DENOISE_PASSES_KEY}.version"),
            "passes" => format!("advanced.{CHAINED_DENOISE_PASSES_KEY}.passes"),
            _ => format!("advanced.{CHAINED_DENOISE_PASSES_KEY}"),
        };
    }
    let trimmed = raw_path.trim_matches('.');
    if trimmed.is_empty() {
        format!("advanced.{CHAINED_DENOISE_PASSES_KEY}")
    } else {
        format!("advanced.{CHAINED_DENOISE_PASSES_KEY}.{trimmed}")
    }
}

/// Result of inspecting the raw `version` field on a payload's `advanced.chainedDenoisePasses`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainedDenoiseVersionProbe {
    Absent,
    MissingVersion,
    Version(u64),
}

/// Inspect the raw recipe version on a payload's `advanced.chainedDenoisePasses` block
/// without letting callers outside the portable owner read raw `advanced` maps.
#[must_use]
pub fn inspect_payload_chained_denoise_version(
    payload: &serde_json::Map<String, Value>,
) -> ChainedDenoiseVersionProbe {
    let raw = payload
        .get("advanced")
        .and_then(Value::as_object)
        .and_then(|advanced| advanced.get(CHAINED_DENOISE_PASSES_KEY))
        .filter(|value| !value.is_null() && *value != &Value::Bool(false));
    let Some(raw_obj) = raw.and_then(Value::as_object) else {
        return ChainedDenoiseVersionProbe::Absent;
    };
    match raw_obj.get("version").and_then(Value::as_u64) {
        Some(v) => ChainedDenoiseVersionProbe::Version(v),
        None => ChainedDenoiseVersionProbe::MissingVersion,
    }
}

/// Strictly decode and structurally check a raw JSON value as [`ChainedDenoisePassesWireConfig`].
/// Enforces O(1) pass-count cap against [`WholeJobWorkLimits::v1`] BEFORE allocating pass structs
/// so huge pass arrays fail closed with [`WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded`].
pub fn parse_chained_denoise_passes_wire_value(
    value: &Value,
) -> Result<ChainedDenoisePassesWireConfig, ValidationRefusal> {
    parse_chained_denoise_passes_wire_value_with_limits(value, &WholeJobWorkLimits::v1())
}

pub fn parse_chained_denoise_passes_wire_value_with_limits(
    value: &Value,
    limits: &WholeJobWorkLimits,
) -> Result<ChainedDenoisePassesWireConfig, ValidationRefusal> {
    let Some(obj) = value.as_object() else {
        return Err(ValidationRefusal::new(
            format!("advanced.{CHAINED_DENOISE_PASSES_KEY}"),
            format!("advanced.{CHAINED_DENOISE_PASSES_KEY} must be an object, got {value}"),
        ));
    };
    // O(1) pre-allocation pass-count check BEFORE deserializing `Vec<ChainedDenoisePassEntryWire>`.
    if let Some(passes_arr) = obj.get("passes").and_then(Value::as_array) {
        let count = passes_arr.len() as u64;
        if count > limits.max_authored_passes {
            return Err(WholeJobWorkRefusal::exceeded(
                limits,
                WholeJobWorkIssueCode::WholeJobAuthoredPassesExceeded,
                "authored_passes",
                count,
                limits.max_authored_passes,
                format!(
                    "authored passes {count} exceeds cap {}",
                    limits.max_authored_passes
                ),
            )
            .into_validation_refusal(format!("advanced.{CHAINED_DENOISE_PASSES_KEY}.passes")));
        }
    }
    let wire = serde_path_to_error::deserialize::<_, ChainedDenoisePassesWireConfig>(value.clone())
        .map_err(|error| {
            let inner = error.inner().to_string();
            let field = normalize_serde_path(&error.path().to_string(), &inner);
            ValidationRefusal::new(
                field,
                format!("advanced.{CHAINED_DENOISE_PASSES_KEY}: {inner}"),
            )
        })?;
    wire.validate_structure()?;
    Ok(wire)
}

/// Shape-only validation called by `request_validation::validate_shape` (HTTP extractor, MCP
/// tool args, WASM `validate_shape`, and worker preflight). Checks strict schema AND O(1)
/// whole-job caps/overflows against [`WholeJobWorkLimits::v1`] without requiring catalog facts.
pub fn validate_chained_denoise_passes_shape(
    payload: &JsonObject,
) -> Result<(), ValidationRefusal> {
    let Some(raw) = payload
        .get("advanced")
        .and_then(Value::as_object)
        .and_then(|advanced| advanced.get(CHAINED_DENOISE_PASSES_KEY))
        .filter(|value| !value.is_null())
    else {
        return Ok(());
    };
    let limits = WholeJobWorkLimits::v1();
    let spec = parse_chained_denoise_passes_wire_value_with_limits(raw, &limits)?;

    // Check fresh-schedule expansion (`steps / denoise`) even in shape-only mode so tiny `denoise`
    // refuses immediately with `whole_job_work_overflow`.
    let request_steps = payload
        .get("advanced")
        .and_then(Value::as_object)
        .and_then(crate::limits::requested_steps);
    let sample_count = effective_sample_count_from_payload(payload, &limits)?;
    let _ = precheck_pass_counts(sample_count, spec.passes.len() as u64, 0, &limits).map_err(
        |refusal| refusal.into_validation_refusal(format!("advanced.{CHAINED_DENOISE_PASSES_KEY}")),
    )?;
    for entry in &spec.passes {
        let steps = entry.steps.or(request_steps).unwrap_or(1);
        let denoise = entry.denoise.unwrap_or(DEFAULT_PASS_DENOISE);
        let _ =
            checked_denoise_pass_schedule_steps(steps, denoise, &limits).map_err(|refusal| {
                refusal.into_validation_refusal(format!(
                    "advanced.{CHAINED_DENOISE_PASSES_KEY}.passes"
                ))
            })?;
    }
    Ok(())
}

/// Extract [`WholeJobWorkLimits`] from `entry["feature_details"]["chained_denoise_passes"]["parameter_schema"]["passes"]["whole_job_limits"]`
/// or `entry["whole_job_work_limits"]`, defaulting to [`WholeJobWorkLimits::v1`].
pub fn whole_job_work_limits_for_entry(
    entry: &JsonObject,
) -> Result<WholeJobWorkLimits, ValidationRefusal> {
    let raw = entry
        .get("feature_details")
        .and_then(|d| d.pointer("/chained_denoise_passes/parameter_schema/passes/whole_job_limits"))
        .or_else(|| entry.get("whole_job_work_limits"));
    match raw {
        None | Some(Value::Null) => Ok(WholeJobWorkLimits::v1()),
        Some(value) => {
            let limits: WholeJobWorkLimits =
                serde_json::from_value(value.clone()).map_err(|err| {
                    ValidationRefusal::new(
                        format!("advanced.{CHAINED_DENOISE_PASSES_KEY}"),
                        format!("invalid whole_job_work_limits in model catalog: {err}"),
                    )
                })?;
            limits.validate_version()?;
            Ok(limits)
        }
    }
}

fn effective_sample_count_from_payload(
    payload: &JsonObject,
    limits: &WholeJobWorkLimits,
) -> Result<u64, ValidationRefusal> {
    let batch_len = payload
        .get("prompts")
        .and_then(Value::as_array)
        .map_or(1u64, |a| (a.len() as u64).max(1));
    let count = payload
        .get("count")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1);
    batch_len.checked_mul(count).ok_or_else(|| {
        WholeJobWorkRefusal::overflow(
            limits,
            "expanded_passes",
            limits.max_expanded_passes,
            format!("effective sample_count overflowed (prompts={batch_len} * count={count})"),
        )
        .into_validation_refusal("count")
    })
}

/// Whether `entry` exports `features.chained_denoise_passes == true`.
#[must_use]
pub fn supports_chained_denoise_passes(entry: &JsonObject) -> bool {
    entry
        .get("features")
        .and_then(|f| f.get(CHAINED_DENOISE_PASSES_FEATURE_ID))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn allowed_values(entry: &JsonObject, key: &str) -> Option<Vec<String>> {
    entry
        .get("limits")
        .and_then(|limits| limits.get(key))
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
}

/// Validate `advanced.chainedDenoisePasses` against route capability (`features.chained_denoise_passes`),
/// mutual exclusions (`advanced.phases`), per-pass sampler/scheduler/guidance compatibility, and
/// checked [`WholeJobWorkLimits`] (`§6.15`, `M10`, `HOOK-4`, `FEAT-2`).
pub fn requested_chained_denoise_passes(
    kind: &str,
    model: &str,
    payload: &JsonObject,
    advanced: &JsonObject,
    entry: &JsonObject,
) -> Result<Option<(ChainedDenoisePassesWireConfig, WholeJobWorkAccounting)>, ValidationRefusal> {
    let Some(raw) = advanced
        .get(CHAINED_DENOISE_PASSES_KEY)
        .filter(|v| !v.is_null())
    else {
        return Ok(None);
    };

    if !supports_chained_denoise_passes(entry) {
        return Err(ValidationRefusal::new(
            format!("advanced.{CHAINED_DENOISE_PASSES_KEY}"),
            format!("The selected model route '{model}' does not support chained denoise passes."),
        ));
    }

    let limits = whole_job_work_limits_for_entry(entry)?;
    let spec = parse_chained_denoise_passes_wire_value_with_limits(raw, &limits)?;

    if advanced
        .get("phases")
        .is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty()))
    {
        return Err(ValidationRefusal::new(
            format!("advanced.{CHAINED_DENOISE_PASSES_KEY}"),
            "Chained denoise passes cannot be combined with multi-phase sampling (advanced.phases).",
        ));
    }

    let allowed_samplers = allowed_values(entry, "samplers");
    let allowed_schedulers = allowed_values(entry, "schedulers");
    let supports_guidance = entry
        .get("defaults")
        .and_then(|d| d.get("guidanceScale"))
        .is_some_and(|v| !v.is_null())
        || entry
            .get("limits")
            .and_then(|l| l.get("guidanceScale"))
            .is_some_and(|v| !v.is_null())
        || entry
            .get("image")
            .and_then(|img| img.get("supportsGuidance"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
    let route_supports_pag = entry.get("pag").is_some_and(Value::is_object);

    for (index, pass) in spec.passes.iter().enumerate() {
        let prefix = format!("advanced.{CHAINED_DENOISE_PASSES_KEY}.passes[{index}]");
        if let Some(ref sampler) = pass.sampler {
            if let Some(ref allowed) = allowed_samplers {
                if !allowed.is_empty()
                    && sampler != "default"
                    && !allowed.iter().any(|s| s == sampler)
                {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.sampler"),
                        format!(
                            "pass {index} sampler '{sampler}' is not supported by '{model}' (supported: {})",
                            allowed.join(", ")
                        ),
                    ));
                }
            }
        }
        if let Some(ref scheduler) = pass.scheduler {
            if let Some(ref allowed) = allowed_schedulers {
                if !allowed.is_empty()
                    && scheduler != "default"
                    && !allowed.iter().any(|s| s == scheduler)
                {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.scheduler"),
                        format!(
                            "pass {index} scheduler '{scheduler}' is not supported by '{model}' (supported: {})",
                            allowed.join(", ")
                        ),
                    ));
                }
            }
        }
        if let Some(GuidanceOperatorWire::Pag) = pass.guidance_operator {
            if !route_supports_pag {
                return Err(ValidationRefusal::new(
                    format!("{prefix}.guidance_operator"),
                    format!("pass {index} uses guidance_operator \"pag\" on route '{model}' without PAG support"),
                ));
            }
        }
        if kind == "audio" {
            match pass.resolved_transition(index) {
                ChainedDenoiseTransitionModeWire::PixelRoundTrip { .. } => {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.transition"),
                        format!(
                            "pass {index} cannot use pixel_round_trip on audio route '{model}'"
                        ),
                    ));
                }
                ChainedDenoiseTransitionModeWire::LatentResample { spatial_factor, .. }
                    if spatial_factor != (1, 1) =>
                {
                    return Err(ValidationRefusal::new(
                        format!("{prefix}.transition"),
                        format!(
                            "pass {index} cannot use spatial latent_resample {spatial_factor:?} on audio route '{model}'"
                        ),
                    ));
                }
                _ => {}
            }
        }
    }

    let default_steps = entry
        .get("defaults")
        .and_then(|d| d.get("steps"))
        .and_then(Value::as_u64)
        .and_then(|s| u32::try_from(s).ok())
        .unwrap_or(match model {
            "flux_schnell" | "flux1_schnell" => 4,
            _ => 28,
        });
    let default_sampler = entry
        .get("defaults")
        .and_then(|d| d.get("sampler"))
        .and_then(Value::as_str)
        .unwrap_or("euler");
    let default_guidance = entry
        .get("defaults")
        .and_then(|d| d.get("guidanceScale"))
        .and_then(Value::as_f64)
        .map(|g| g as f32);

    let request_steps = crate::limits::requested_steps(advanced);
    let request_sampler = advanced
        .get("sampler")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "default");
    let request_guidance = advanced
        .get("guidanceScale")
        .and_then(crate::legacy_number)
        .map(|g| g as f32);
    let request_guidance_method = advanced
        .get("guidanceMethod")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "default");
    let pag_active = advanced
        .get(crate::pag::PAG_KEY)
        .and_then(|v| v.get("scale"))
        .and_then(Value::as_f64)
        .is_some_and(|s| s > 0.0);
    let low_res_active = advanced
        .get(crate::low_res_start::LOW_RES_START_KEY)
        .is_some_and(|v| !v.is_null() && v != &Value::Bool(false));
    let extra_pass0_endpoint_evals = u64::from(low_res_active);

    let sample_count = effective_sample_count_from_payload(payload, &limits)?;
    let rgba = advanced
        .get("transparentBackground")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let initial_geometry = if kind == "image" {
        let (def_w, def_h) =
            crate::image_request::default_resolution(entry).unwrap_or((1024, 1024));
        let w = crate::image_request::unsigned_or(payload.get("width"), def_w);
        let h = crate::image_request::unsigned_or(payload.get("height"), def_h);
        Some((w, h))
    } else if kind == "video" {
        let (def_w, def_h) = crate::video_request::default_resolution(entry).unwrap_or((768, 512));
        let w = crate::image_request::unsigned_or(payload.get("width"), def_w);
        let h = crate::image_request::unsigned_or(payload.get("height"), def_h);
        Some((w, h))
    } else {
        None
    };

    let mut nested_native_passes = Vec::new();
    let hires_enabled = payload
        .get("hiresFix")
        .and_then(|h| h.get("enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if hires_enabled {
        let hires_steps = payload
            .get("hiresFix")
            .and_then(|h| h.get("steps"))
            .and_then(Value::as_u64)
            .unwrap_or(u64::from(default_steps));
        let hires_guidance = payload
            .get("hiresFix")
            .and_then(|h| h.get("guidanceScale"))
            .and_then(Value::as_f64)
            .map(|g| g as f32)
            .or(request_guidance)
            .or(default_guidance);
        let hires_mult = guidance_method_eval_multiplier(
            supports_guidance,
            hires_guidance,
            request_guidance_method,
            pag_active,
            None,
        );
        let hires_evals = checked_evals_per_step(
            request_sampler.unwrap_or(default_sampler),
            hires_mult,
            &limits,
        )
        .map_err(|refusal| {
            refusal.into_validation_refusal(format!("advanced.{CHAINED_DENOISE_PASSES_KEY}"))
        })?;
        nested_native_passes.push(PassWorkSpec::nested_native(hires_steps, hires_evals));
    }

    let mut accounting = validate_chained_denoise_spec_work(
        &spec,
        sample_count,
        request_steps,
        request_sampler,
        request_guidance,
        request_guidance_method,
        default_steps,
        default_sampler,
        default_guidance,
        supports_guidance,
        pag_active,
        initial_geometry,
        rgba,
        false,
        1,
        &nested_native_passes,
        extra_pass0_endpoint_evals,
        &limits,
    )
    .map_err(|refusal| {
        refusal.into_validation_refusal(format!("advanced.{CHAINED_DENOISE_PASSES_KEY}"))
    })?;

    if kind == "audio" {
        let duration_secs = payload
            .get("duration")
            .and_then(Value::as_f64)
            .unwrap_or(10.0) as f32;
        let sample_rate = entry
            .get("audio")
            .and_then(|a| a.get("sampleRate"))
            .and_then(Value::as_u64)
            .and_then(|sr| u32::try_from(sr).ok())
            .unwrap_or(44_100);
        let per_sample_audio_bytes =
            checked_audio_output_bytes(duration_secs, sample_rate, 2, 4, &limits).map_err(
                |refusal| {
                    refusal
                        .into_validation_refusal(format!("advanced.{CHAINED_DENOISE_PASSES_KEY}"))
                },
            )?;
        let retained_audio_bytes = sample_count
            .checked_mul(per_sample_audio_bytes)
            .ok_or_else(|| {
                WholeJobWorkRefusal::overflow(
                    &limits,
                    "retained_output_bytes",
                    limits.max_retained_output_bytes,
                    "audio retained_output_bytes overflowed",
                )
                .into_validation_refusal(format!("advanced.{CHAINED_DENOISE_PASSES_KEY}"))
            })?;
        if retained_audio_bytes > limits.max_retained_output_bytes {
            return Err(WholeJobWorkRefusal::exceeded(
                &limits,
                WholeJobWorkIssueCode::WholeJobRetainedOutputBytesExceeded,
                "retained_output_bytes",
                retained_audio_bytes,
                limits.max_retained_output_bytes,
                format!(
                    "retained audio output bytes {retained_audio_bytes} exceeds cap {}",
                    limits.max_retained_output_bytes
                ),
            )
            .into_validation_refusal(format!("advanced.{CHAINED_DENOISE_PASSES_KEY}")));
        }
        accounting.retained_output_bytes = retained_audio_bytes;
    }

    Ok(Some((spec, accounting)))
}

/// Sanitize `advanced.chainedDenoisePasses` for workflow sharing v2 (`OPT-6`), preserving exact
/// versioned structure and decimal-string `u64` explicit seeds while dropping malformed values.
pub fn sanitize_share_chained_denoise_passes(value: &Value) -> Option<Value> {
    if value.is_null() {
        return None;
    }
    let wire = parse_chained_denoise_passes_wire_value(value).ok()?;
    serde_json::to_value(wire).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flux_dev_entry() -> JsonObject {
        json!({
            "id": "flux_dev",
            "family": "flux",
            "defaults": {
                "steps": 28,
                "sampler": "euler",
                "guidanceScale": 3.5,
                "resolution": "1024x1024"
            },
            "limits": {
                "samplers": ["default", "euler", "heun", "dpmpp_2m"],
                "schedulers": ["default", "simple", "karras", "beta"]
            },
            "features": {
                "chained_denoise_passes": true,
                "low_res_start": true
            },
            "pag": {
                "numBlocks": 19,
                "blockDomain": "double",
                "defaultLayers": [9],
                "defaultStart": 0.0,
                "defaultStop": 1.0,
                "recommendedScale": 3.0,
                "maxScale": 10.0
            }
        })
        .as_object()
        .unwrap()
        .clone()
    }

    #[test]
    fn wire_roundtrip_preserves_decimal_u64_seed_and_rejects_unknown_fields() {
        let large_seed = u64::MAX - 42;
        let raw = json!({
            "version": 1,
            "passes": [
                {
                    "pass_role": "base",
                    "steps": 12,
                    "sampler": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                    "guidance": 3.5,
                    "transition": { "kind": "start" },
                    "seed_policy": { "kind": "explicit", "seed": large_seed.to_string() }
                },
                {
                    "pass_role": "refine",
                    "steps": 8,
                    "sampler": "heun",
                    "denoise": 0.45,
                    "transition": { "kind": "renoise" },
                    "estimate_source": "endpoint_evaluation",
                    "history": "reset"
                }
            ]
        });
        let parsed = parse_chained_denoise_passes_wire_value(&raw).expect("valid chained spec");
        assert_eq!(parsed.version, 1);
        assert_eq!(parsed.passes.len(), 2);
        assert_eq!(
            parsed.passes[0].seed_policy,
            Some(ChainedDenoiseSeedPolicyWire::Explicit { seed: large_seed })
        );
        let serialized = serde_json::to_value(&parsed).unwrap();
        assert_eq!(
            serialized["passes"][0]["seed_policy"]["seed"],
            json!(large_seed.to_string())
        );

        let unknown_field = json!({ "version": 1, "passes": [{ "steps": 4 }], "extra": true });
        assert!(parse_chained_denoise_passes_wire_value(&unknown_field).is_err());

        let bad_version = json!({ "version": 2, "passes": [{ "steps": 4 }] });
        let err = parse_chained_denoise_passes_wire_value(&bad_version).unwrap_err();
        assert_eq!(err.field, "advanced.chainedDenoisePasses.version");
    }

    #[test]
    fn m10_witness_exact_eval_accounting_and_boundaries() {
        let limits = WholeJobWorkLimits {
            max_solver_evaluations: 36,
            ..WholeJobWorkLimits::v1()
        };

        // 3 sequential samples × 2 passes × (2 steps × 3 evals) = 36 -> Ok
        let base_input = WholeJobWorkInput::from_passes(
            3,
            vec![PassWorkSpec::authored(2, 3), PassWorkSpec::authored(2, 3)],
            1024,
        );
        let ok = validate_whole_job_work(&base_input, &limits).expect("exact cap 36 passes");
        assert_eq!(ok.solver_evaluations, 36);
        assert_eq!(ok.executed_outer_steps, 12);
        assert_eq!(ok.expanded_passes, 6);

        // +1 job-wide evaluation -> 37 -> refused
        let mut plus_job_wide = base_input.clone();
        plus_job_wide.job_wide_evaluations = 1;
        let err_37 = validate_whole_job_work(&plus_job_wide, &limits).unwrap_err();
        assert_eq!(
            err_37.code,
            WholeJobWorkIssueCode::WholeJobSolverEvaluationsExceeded
        );
        assert_eq!(err_37.actual, Some(37));
        assert_eq!(err_37.limit, 36);

        // +1 per-sample endpoint evaluation -> 36 + 3*1 = 39 -> refused
        let mut plus_endpoint = base_input;
        plus_endpoint.passes[0].endpoint_evaluations = 1;
        let err_39 = validate_whole_job_work(&plus_endpoint, &limits).unwrap_err();
        assert_eq!(
            err_39.code,
            WholeJobWorkIssueCode::WholeJobSolverEvaluationsExceeded
        );
        assert_eq!(err_39.actual, Some(39));
        assert_eq!(err_39.limit, 36);

        // Independent max_endpoint_evaluations check
        let endpoint_limits = WholeJobWorkLimits {
            max_solver_evaluations: 100,
            max_endpoint_evaluations: 2,
            ..WholeJobWorkLimits::v1()
        };
        let err_ep = validate_whole_job_work(&plus_endpoint, &endpoint_limits).unwrap_err();
        assert_eq!(
            err_ep.code,
            WholeJobWorkIssueCode::WholeJobEndpointEvaluationsExceeded
        );
        assert_eq!(err_ep.actual, Some(3));
        assert_eq!(err_ep.limit, 2);
    }

    #[test]
    fn requested_chained_denoise_passes_enforces_route_limits_and_typed_issue_codes() {
        let mut entry = flux_dev_entry();
        // Inject M10 cap of 36 solver evaluations into feature_details.
        entry.insert(
            "feature_details".into(),
            json!({
                "chained_denoise_passes": {
                    "parameter_schema": {
                        "passes": {
                            "whole_job_limits": {
                                "version": 1,
                                "max_authored_passes": 16,
                                "max_total_passes_per_sample": 32,
                                "max_expanded_passes": 256,
                                "max_executed_outer_steps": 16384,
                                "max_solver_evaluations": 36,
                                "max_endpoint_evaluations": 1024,
                                "max_retained_output_bytes": 4294967296u64
                            }
                        }
                    }
                }
            }),
        );

        // 3 samples × 2 passes × (2 steps × 3 evals via PAG+CFG) with PreviousEvaluation (0 endpoint evals) = 36 -> Ok
        let ok_payload = json!({
            "model": "flux_dev",
            "count": 3,
            "advanced": {
                "pag": { "scale": 3.0 },
                "chainedDenoisePasses": {
                    "version": 1,
                    "passes": [
                        { "steps": 2, "sampler": "euler", "guidance": 3.5 },
                        { "steps": 2, "sampler": "euler", "guidance": 3.5, "transition": { "kind": "renoise" }, "estimate_source": "previous_evaluation" }
                    ]
                }
            }
        });
        let (_, acct) = requested_chained_denoise_passes(
            "image",
            "flux_dev",
            ok_payload.as_object().unwrap(),
            ok_payload["advanced"].as_object().unwrap(),
            &entry,
        )
        .expect("exact 36 solver evals passes")
        .expect("active");
        assert_eq!(acct.solver_evaluations, 36);
        assert_eq!(acct.endpoint_evaluations, 0);

        // Switch pass 1 to EndpointEvaluation (+1 per-sample endpoint eval -> 36 + 3 = 39 > 36) -> refused!
        let mut over_payload = ok_payload;
        over_payload["advanced"]["chainedDenoisePasses"]["passes"][1]["estimate_source"] =
            json!("endpoint_evaluation");
        let err = requested_chained_denoise_passes(
            "image",
            "flux_dev",
            over_payload.as_object().unwrap(),
            over_payload["advanced"].as_object().unwrap(),
            &entry,
        )
        .unwrap_err();
        assert_eq!(err.code, "whole_job_solver_evaluations_exceeded");
        assert_eq!(err.context["actual"], json!(39));
        assert_eq!(err.context["limit"], json!(36));
    }
}
