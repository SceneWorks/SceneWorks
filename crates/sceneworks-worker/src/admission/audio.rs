//! Unified audio admission decisions through [`AdmissionPipeline`] (`SW-7054` / `APP-4`).
//!
//! Covers:
//! - YuE music generation (`yue_admission.rs`) — stage-peak pricing + CUDA evict-to-reclaim credit.
//! - YuE2 music generation (`yue2_admission.rs`) — discrete `DeviceVram` + `HostRam` separate-domain
//!   checks on CUDA, `UnifiedMemory` on Metal, `HostRam` on CPU, plus lease deduction and
//!   evict-to-reclaim credit.
//! - YuE2 cover transcription & replay (`yue2_admission.rs`) — fail-closed host-pool admission.

use gen_core::{MemoryCacheState, MemoryPhase, MemoryStrategy, MemoryStrategyParameters};
use sceneworks_core::admission::{
    route_admission_profile, strategy_rung_key, AdmissionDecision, AdmissionPhase,
    AdmissionPipeline, AdmissionRefusal, AdmissionRequest, AdmissionRouteFamily, AdmittedPlan,
    BudgetDomain, BudgetUnavailable, CandidateFeature, DomainBudget, EvidenceBasis,
    EvidenceCoverage, LegacyRefusalVerdict, MarginPolicy, MemoryBudgetSnapshot,
    PreGuardRefusalEligibility, PricingPlan, RefusalRuleContext, RefusalRuleProvider,
    RouteFailurePolicy,
};
use sceneworks_core::contracts::{JobType, JsonObject};
use serde_json::Value;

use super::budget::{bytes_to_gib, gib_to_bytes_rounded};
use super::image::SnapshotBackendBudget;
use super::{admit_dual_domain_bytes, admit_single_stage_bytes, gib_pair_to_exact_bytes};

/// Outcome of YuE / YuE2 stage admission, distinguishing direct fit from evict-to-reclaim fit.
#[derive(Clone, Debug)]
pub enum AudioPlanDecision {
    Admit(AdmittedPlan),
    AdmitAfterEvict(AdmittedPlan),
    Refuse(AdmissionRefusal),
}

/// Budget input for YuE music generation admission.
#[derive(Clone, Copy, Debug)]
pub enum YueBudgetInput {
    UnifiedWorkingSet {
        gb: f64,
    },
    DedicatedVram {
        free_gb: f64,
        total_gb: f64,
        reclaimable_gb: f64,
    },
}

/// Admit a YuE music generation request through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::AudioYueAndYue2`), preserving stage-peak pricing and CUDA
/// evict-to-reclaim credit (`ADM-1`, `ADM-7`, `ADM-8`).
pub fn admit_yue_plan(
    route_id: &str,
    tier: &str,
    stage_id: &str,
    floor_gb: f64,
    dedicated_reserve_gb: f64,
    budget: Option<YueBudgetInput>,
) -> AudioPlanDecision {
    let Some(budget) = budget else {
        let probe = SnapshotBackendBudget::single(
            "candle",
            Err(BudgetUnavailable::new(
                BudgetDomain::DeviceVram,
                "yue_budget_unavailable",
                "YuE memory budget is unavailable",
            )),
            0,
            MarginPolicy::ZERO,
        );
        return match admit_single_stage_bytes(
            AdmissionRouteFamily::AudioYueAndYue2,
            AdmissionPhase::Plan,
            route_id,
            "candle",
            tier,
            stage_id,
            BudgetDomain::DeviceVram,
            Some(gib_to_bytes_rounded(floor_gb)),
            EvidenceBasis::Floor,
            MemoryStrategy::StagedResidency,
            &probe,
        ) {
            AdmissionDecision::Admit(plan) => AudioPlanDecision::Admit(plan),
            AdmissionDecision::Refuse(refusal) => AudioPlanDecision::Refuse(refusal),
            AdmissionDecision::NotRouted { .. } => unreachable!("candidate is routed"),
        };
    };

    match budget {
        YueBudgetInput::UnifiedWorkingSet { gb } => {
            let (need_b, avail_b) = gib_pair_to_exact_bytes(floor_gb, gb);
            let snapshot = MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::UnifiedMemory, avail_b, 0, 0, 0),
                MemoryCacheState::Cold,
            );
            let probe = SnapshotBackendBudget::single("mlx", Ok(snapshot), 0, MarginPolicy::ZERO);
            match admit_single_stage_bytes(
                AdmissionRouteFamily::AudioYueAndYue2,
                AdmissionPhase::Plan,
                route_id,
                "mlx",
                tier,
                stage_id,
                BudgetDomain::UnifiedMemory,
                Some(need_b),
                EvidenceBasis::Floor,
                MemoryStrategy::StagedResidency,
                &probe,
            ) {
                AdmissionDecision::Admit(plan) => AudioPlanDecision::Admit(plan),
                AdmissionDecision::Refuse(refusal) => AudioPlanDecision::Refuse(refusal),
                AdmissionDecision::NotRouted { .. } => unreachable!("candidate is routed"),
            }
        }
        YueBudgetInput::DedicatedVram {
            free_gb,
            total_gb,
            reclaimable_gb,
        } => {
            let needed_gb = floor_gb + dedicated_reserve_gb;
            let (need_b, free_b) = gib_pair_to_exact_bytes(needed_gb, free_gb);
            let raw_snapshot = MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::DeviceVram, free_b, 0, 0, 0),
                MemoryCacheState::Cold,
            );
            let raw_probe =
                SnapshotBackendBudget::single("candle", Ok(raw_snapshot), 0, MarginPolicy::ZERO);
            let raw_decision = admit_single_stage_bytes(
                AdmissionRouteFamily::AudioYueAndYue2,
                AdmissionPhase::Plan,
                route_id,
                "candle",
                tier,
                stage_id,
                BudgetDomain::DeviceVram,
                Some(need_b),
                EvidenceBasis::Floor,
                MemoryStrategy::StagedResidency,
                &raw_probe,
            );
            if let AdmissionDecision::Admit(plan) = raw_decision {
                return AudioPlanDecision::Admit(plan);
            }

            if reclaimable_gb > 0.0 {
                let reclaimed_gb = crate::fit_gate::with_reclaimable(
                    crate::fit_gate::VramBudget { free_gb, total_gb },
                    reclaimable_gb,
                )
                .free_gb;
                let (need_r, reclaimed_b) = gib_pair_to_exact_bytes(needed_gb, reclaimed_gb);
                let reclaimed_snapshot = MemoryBudgetSnapshot::single_domain(
                    DomainBudget::new(BudgetDomain::DeviceVram, reclaimed_b, 0, 0, 0),
                    MemoryCacheState::Warm,
                );
                let reclaimed_probe = SnapshotBackendBudget::single(
                    "candle",
                    Ok(reclaimed_snapshot),
                    gib_to_bytes_rounded(reclaimable_gb),
                    MarginPolicy::ZERO,
                );
                if let AdmissionDecision::Admit(plan) = admit_single_stage_bytes(
                    AdmissionRouteFamily::AudioYueAndYue2,
                    AdmissionPhase::Plan,
                    route_id,
                    "candle",
                    tier,
                    stage_id,
                    BudgetDomain::DeviceVram,
                    Some(need_r),
                    EvidenceBasis::Floor,
                    MemoryStrategy::StagedResidency,
                    &reclaimed_probe,
                ) {
                    return AudioPlanDecision::AdmitAfterEvict(plan);
                }
            }

            match raw_decision {
                AdmissionDecision::Refuse(refusal) => AudioPlanDecision::Refuse(refusal),
                AdmissionDecision::Admit(_) | AdmissionDecision::NotRouted { .. } => {
                    unreachable!("raw decision already handled")
                }
            }
        }
    }
}

/// Admit a single YuE2 stage across its physical memory domain(s) through [`AdmissionPipeline`]
/// (`AdmissionRouteFamily::AudioYueAndYue2`), strictly separating `DeviceVram` and `HostRam` on
/// CUDA (`MEM-3` / `E2`).
#[allow(clippy::too_many_arguments)]
pub fn admit_yue2_stage_bytes(
    route_id: &str,
    backend: &'static str,
    tier: &str,
    stage_id: &str,
    device_domain: BudgetDomain,
    device_needed_bytes: u64,
    host_needed_bytes: u64,
    device_available_bytes: Option<u64>,
    host_available_bytes: Option<u64>,
) -> AdmissionDecision {
    if device_domain == BudgetDomain::UnifiedMemory {
        let total_needed = device_needed_bytes.saturating_add(host_needed_bytes);
        let probe = match device_available_bytes {
            Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::UnifiedMemory, avail, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
            None => Err(BudgetUnavailable::new(
                BudgetDomain::UnifiedMemory,
                "yue2_unified_budget_unavailable",
                "YuE2 unified memory budget is unavailable",
            )),
        };
        let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
        return admit_single_stage_bytes(
            AdmissionRouteFamily::AudioYueAndYue2,
            AdmissionPhase::Plan,
            route_id,
            backend,
            tier,
            stage_id,
            BudgetDomain::UnifiedMemory,
            Some(total_needed),
            EvidenceBasis::Floor,
            MemoryStrategy::Resident,
            &budget,
        );
    }

    if device_domain == BudgetDomain::HostRam {
        let total_needed = device_needed_bytes.saturating_add(host_needed_bytes);
        let probe = match host_available_bytes {
            Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(BudgetDomain::HostRam, avail, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
            None => Err(BudgetUnavailable::new(
                BudgetDomain::HostRam,
                "yue2_host_budget_unavailable",
                "YuE2 host memory budget is unavailable",
            )),
        };
        let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
        return admit_single_stage_bytes(
            AdmissionRouteFamily::AudioYueAndYue2,
            AdmissionPhase::Plan,
            route_id,
            backend,
            tier,
            stage_id,
            BudgetDomain::HostRam,
            Some(total_needed),
            EvidenceBasis::Floor,
            MemoryStrategy::Resident,
            &budget,
        );
    }

    // Discrete CUDA: DeviceVram and HostRam are checked as separate domains.
    let probe = match (device_available_bytes, host_available_bytes) {
        (Some(dev), Some(host)) => Ok(MemoryBudgetSnapshot::discrete_and_host(
            DomainBudget::new(BudgetDomain::DeviceVram, dev, 0, 0, 0),
            DomainBudget::new(BudgetDomain::HostRam, host, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        (Some(dev), None) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::DeviceVram, dev, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        (None, Some(host)) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(BudgetDomain::HostRam, host, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        (None, None) => Err(BudgetUnavailable::new(
            BudgetDomain::DeviceVram,
            "yue2_device_budget_unavailable",
            "YuE2 CUDA VRAM budget is unavailable",
        )),
    };
    let budget = SnapshotBackendBudget::single(backend, probe, 0, MarginPolicy::ZERO);
    admit_dual_domain_bytes(
        AdmissionRouteFamily::AudioYueAndYue2,
        AdmissionPhase::Plan,
        route_id,
        backend,
        tier,
        stage_id,
        BudgetDomain::DeviceVram,
        device_needed_bytes,
        host_needed_bytes,
        EvidenceBasis::Floor,
        &budget,
    )
}

/// Admit YuE2 cover transcription or persisted-artifact replay through [`AdmissionPipeline`].
///
/// Transcription always fails closed when host/unified memory cannot be read (`ADM-8`).
pub fn admit_yue2_transcription(
    route_id: &str,
    stage_id: &str,
    domain: BudgetDomain,
    needed_bytes: u64,
    available_bytes: Option<u64>,
) -> AdmissionDecision {
    let profile = route_admission_profile(AdmissionRouteFamily::AudioYueAndYue2);
    let probe = match available_bytes {
        Some(avail) => Ok(MemoryBudgetSnapshot::single_domain(
            DomainBudget::new(domain, avail, 0, 0, 0),
            MemoryCacheState::Cold,
        )),
        None => Err(BudgetUnavailable::new(
            domain,
            "yue2_transcription_budget_unavailable",
            format!("yue2: host memory budget is unavailable for {stage_id}"),
        )),
    };
    let budget = SnapshotBackendBudget::single("candle", probe, 0, MarginPolicy::ZERO);
    let plan = PricingPlan::single_stage(
        stage_id,
        MemoryPhase::Denoise,
        domain,
        needed_bytes,
        EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
        EvidenceBasis::Floor,
    );
    let candidate = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        plan,
        strategy_rung_key(MemoryStrategy::Resident),
    );
    let mut request = AdmissionRequest::new(route_id, "candle", "f32", domain, vec![candidate])
        .with_profile(&profile)
        .with_failure_policy(RouteFailurePolicy::fail_closed_new_recipe());
    request.host_ram_probe_unavailable =
        Some(sceneworks_core::admission::FailurePosture::RefuseOnProbeUnavailable);
    let decision = AdmissionPipeline::admit_plan(&request, &budget);
    if let AdmissionDecision::Admit(ref admitted) = decision {
        super::record_admitted_memory_context(admitted);
    }
    decision
}

// ---------------------------------------------------------------------------------------------
// SW-7423 (MMA-7): Audio pre-guard today's-refusal-rule provider (`E3`, `D8`, `D12`, `E10`)
// ---------------------------------------------------------------------------------------------

/// Shipped builtin manifest entry lookup for catalog-only audio pre-guard evaluation (cached once,
/// zero model-file reads).
fn builtin_audio_manifest_entry(model_id: &str) -> Option<Value> {
    static MODELS: std::sync::OnceLock<Vec<Value>> = std::sync::OnceLock::new();
    let models = MODELS.get_or_init(|| {
        let Some((_, raw)) = sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
            .iter()
            .find(|(name, _)| *name == "builtin.models.jsonc")
        else {
            return Vec::new();
        };
        let stripped = sceneworks_core::jsonc::strip_jsonc_comments(raw);
        serde_json::from_str::<Value>(&stripped)
            .ok()
            .and_then(|v| v.get("models").and_then(Value::as_array).cloned())
            .unwrap_or_default()
    });
    models
        .iter()
        .find(|entry| entry.get("id").and_then(Value::as_str) == Some(model_id))
        .cloned()
}

fn is_yue_payload(payload: &JsonObject) -> bool {
    if payload
        .get("modelManifestEntry")
        .and_then(|e| e.get("family"))
        .and_then(Value::as_str)
        == Some(crate::yue_admission::YUE_FAMILY)
    {
        return true;
    }
    payload
        .get("model")
        .or_else(|| payload.get("modelId"))
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|id| {
            matches!(
                id,
                "yue_en_cot"
                    | "yue_en_icl"
                    | "yue_zh_cot"
                    | "yue_zh_icl"
                    | "yue_jp_kr_cot"
                    | "yue_jp_kr_icl"
            )
        })
}

fn resolve_yue_catalog_entry(payload: &JsonObject) -> Option<(String, Value)> {
    let model_id = payload
        .get("model")
        .or_else(|| payload.get("modelId"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            payload
                .get("modelManifestEntry")
                .and_then(|e| e.get("id"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("yue_en_cot")
        .to_owned();
    if let Some(entry) = payload.get("modelManifestEntry").filter(|e| {
        e.get("downloads")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty())
    }) {
        return Some((model_id, entry.clone()));
    }
    builtin_audio_manifest_entry(&model_id).map(|entry| (model_id, entry))
}

fn parse_explicit_yue_tier(payload: &JsonObject) -> Option<crate::yue_admission::YueTier> {
    let raw = payload
        .get("quantTier")
        .or_else(|| payload.get("variant"))
        .and_then(Value::as_str)?
        .trim()
        .to_ascii_lowercase();
    crate::yue_admission::YueTier::from_key(&raw)
}

fn parse_yue2_spec(payload: &JsonObject) -> Option<sceneworks_core::yue2_score::jobs::Yue2JobSpec> {
    let block = payload
        .get(sceneworks_core::yue2_score::jobs::PAYLOAD_KEY)
        .filter(|v| !v.is_null())?;
    serde_json::from_value(block.clone()).ok()
}

fn yue2_spec_is_catalog_only(spec: &sceneworks_core::yue2_score::jobs::Yue2JobSpec) -> bool {
    use sceneworks_core::yue2_score::jobs::{ArMode, Yue2JobKind};
    matches!(spec.kind, Yue2JobKind::Create | Yue2JobKind::Plan)
        && spec.tier.is_some()
        && spec.ar_mode.unwrap_or_default() == ArMode::Native
        && spec.sources.is_none()
        && spec.score.is_none()
}

/// Today's-refusal-rule provider for audio jobs (`SW-7423` / `MMA-7`, `E3`, `D8`, `D12`).
///
/// Classification:
/// - **YuE** (`family == "yue"`) with an explicit `quantTier` and catalog download sizes:
///   [`PreGuardRefusalEligibility::CatalogOnly`] — evaluates `yue_admission::estimate` + `decide`
///   before the source guard, downloader, or evictor runs. When `quantTier` is omitted, tier
///   selection depends on installed directories on disk (`resolve_audio_tier`), so it classifies
///   [`PreGuardRefusalEligibility::DeferredToLane`].
/// - **YuE2** plain `create`/`plan` with an explicit `tier`, native AR mode, and no external
///   score/plan/source-run inputs: [`PreGuardRefusalEligibility::CatalogOnly`] — evaluates
///   `yue2_admission::decide` before the source guard. File-backed kinds (`fromPlan`, `cover`,
///   `renderVersion`, `decode`), `transcribe` (which reads recording files and checks replay
///   artifacts on disk), omitted tier, or experimental FP8 AR classify
///   [`PreGuardRefusalEligibility::DeferredToLane`].
/// - Other audio models: [`PreGuardRefusalEligibility::DeferredToLane`] (no legacy memory gate).
pub struct AudioRefusalRuleProvider;

impl RefusalRuleProvider for AudioRefusalRuleProvider {
    fn lane_id(&self) -> &'static str {
        "audio_yue_and_yue2"
    }

    fn eligibility(
        &self,
        job_type: &JobType,
        payload: &JsonObject,
    ) -> Option<PreGuardRefusalEligibility> {
        if !matches!(job_type, JobType::AudioGenerate) {
            return None;
        }
        if payload
            .get(sceneworks_core::yue2_score::jobs::PAYLOAD_KEY)
            .is_some_and(|v| !v.is_null())
        {
            return match parse_yue2_spec(payload) {
                Some(ref spec) if yue2_spec_is_catalog_only(spec) => {
                    Some(PreGuardRefusalEligibility::CatalogOnly)
                }
                _ => Some(PreGuardRefusalEligibility::DeferredToLane),
            };
        }
        if is_yue_payload(payload) {
            if parse_explicit_yue_tier(payload).is_some()
                && resolve_yue_catalog_entry(payload).is_some()
            {
                return Some(PreGuardRefusalEligibility::CatalogOnly);
            }
            return Some(PreGuardRefusalEligibility::DeferredToLane);
        }
        Some(PreGuardRefusalEligibility::DeferredToLane)
    }

    fn evaluate_refusal(&self, ctx: &RefusalRuleContext<'_>) -> LegacyRefusalVerdict {
        if let Some(spec) = parse_yue2_spec(ctx.payload) {
            return evaluate_yue2_catalog_refusal(&spec, ctx);
        }
        if is_yue_payload(ctx.payload) {
            return evaluate_yue_catalog_refusal(ctx);
        }
        LegacyRefusalVerdict::Allow
    }
}

fn evaluate_yue_catalog_refusal(ctx: &RefusalRuleContext<'_>) -> LegacyRefusalVerdict {
    use crate::yue_admission::{
        self, YueAdmission, YueBudget, YueLane, YueRenderShape, YueRequestFacts,
    };

    let Some(tier) = parse_explicit_yue_tier(ctx.payload) else {
        return LegacyRefusalVerdict::Allow;
    };
    let Some((model_id, entry)) = resolve_yue_catalog_entry(ctx.payload) else {
        return LegacyRefusalVerdict::Allow;
    };
    let guidance_enabled = ctx.payload.get("guidanceEnabled").and_then(Value::as_bool);
    let guidance = if guidance_enabled == Some(false) {
        Some(0.0f32)
    } else {
        ctx.payload
            .get("guidance")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
    };
    let icl_mode = ctx
        .payload
        .get("iclMode")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let facts = YueRequestFacts {
        tier: Some(tier),
        segments: ctx
            .payload
            .get("segments")
            .and_then(Value::as_u64)
            .map(|v| v.min(u64::from(u32::MAX)) as u32),
        max_new_tokens: ctx
            .payload
            .get("maxNewTokensPerSegment")
            .and_then(Value::as_u64)
            .map(|v| v.min(u64::from(u32::MAX)) as u32),
        guidance,
        icl_mode,
        icl_start_secs: ctx
            .payload
            .get("iclStartSecs")
            .and_then(Value::as_f64)
            .map(|v| v as f32),
        icl_end_secs: ctx
            .payload
            .get("iclEndSecs")
            .and_then(Value::as_f64)
            .map(|v| v as f32),
        icl_clip_secs: None,
        prompt: ctx
            .payload
            .get("prompt")
            .and_then(Value::as_str)
            .unwrap_or(""),
        lyrics: ctx
            .payload
            .get("lyrics")
            .and_then(Value::as_str)
            .unwrap_or(""),
    };
    let Some(shape) = YueRenderShape::new(&facts) else {
        return LegacyRefusalVerdict::Allow;
    };
    let (lane, budget) = if ctx.minimum.backend == "mlx" {
        let working_set_gb = resolve_pre_guard_mlx_working_set_gb(ctx);
        let Some(gb) = working_set_gb else {
            return LegacyRefusalVerdict::Allow;
        };
        (YueLane::Unified, YueBudget::UnifiedWorkingSet { gb })
    } else {
        let (Some(live_bytes), Some(total_bytes)) =
            (ctx.live_budget_bytes, ctx.total_capacity_bytes)
        else {
            return LegacyRefusalVerdict::Allow;
        };
        // `live_budget_bytes` is already net usable VRAM (`free + reclaimable - reserve`),
        // whereas `yue_admission::decide` subtracts `fit_gate::dedicated_vram_reserve()` from
        // `free_gb`. Reconstruct raw free VRAM with `dedicated_vram_reserve()` so `decide`
        // evaluates against the exact net `live_bytes`.
        let dedicated_reserve_bytes =
            gib_to_bytes_rounded(crate::fit_gate::dedicated_vram_reserve().gb);
        let free_bytes = live_bytes.saturating_add(dedicated_reserve_bytes);
        let free_gb = bytes_to_gib(free_bytes);
        let total_gb = bytes_to_gib(total_bytes.max(free_bytes));
        (
            YueLane::Dedicated,
            YueBudget::DedicatedVram {
                free_gb,
                total_gb,
                reclaimable_gb: 0.0,
                gpu_id: "0".to_owned(),
            },
        )
    };
    let Ok(est) = yue_admission::estimate(&entry, &shape, lane) else {
        return LegacyRefusalVerdict::Allow;
    };
    match yue_admission::decide(&model_id, &est, &shape, Some(&budget)) {
        YueAdmission::Refuse(err) => {
            let (_, floor_bytes) = est.floor();
            let refusal = AdmissionRefusal::insufficient_memory(
                &model_id,
                tier.key(),
                AdmissionPhase::Plan,
                "yue_stage_floor",
                ctx.minimum.domain,
                floor_bytes,
                ctx.live_budget_bytes.unwrap_or(0),
                ctx.reserve_bytes,
                vec![tier.key().to_owned()],
                vec!["Select a smaller tier (q4) or render fewer segments / tokens.".to_owned()],
            )
            .with_message(err.to_string());
            LegacyRefusalVerdict::Refuse(refusal)
        }
        YueAdmission::Admit | YueAdmission::AdmitAfterEvict => LegacyRefusalVerdict::Allow,
    }
}

fn evaluate_yue2_catalog_refusal(
    spec: &sceneworks_core::yue2_score::jobs::Yue2JobSpec,
    ctx: &RefusalRuleContext<'_>,
) -> LegacyRefusalVerdict {
    use crate::yue2_admission::{
        self, Yue2Admission, Yue2ArMode, Yue2Backend, Yue2Budget, Yue2Planning, Yue2Precision,
        Yue2Shape, Yue2Tier, Yue2Work,
    };
    use sceneworks_core::yue2_score::jobs::{
        ComputePolicy, ComputePrecision, Decoder, Planning, Yue2JobKind, ABC_TOKEN_DEFAULTS,
        MODEL_ID, SEMANTIC_TOKEN_DEFAULTS,
    };

    if !yue2_spec_is_catalog_only(spec) {
        return LegacyRefusalVerdict::Allow;
    }
    let Some(tier) = spec.tier.and_then(|t| Yue2Tier::from_key(t.as_str())) else {
        return LegacyRefusalVerdict::Allow;
    };
    let precision = match spec.compute_policy {
        Some(ComputePolicy::Bf16) => Yue2Precision::StrictBf16,
        Some(ComputePolicy::Fp32) => Yue2Precision::Fp32,
        Some(ComputePolicy::Auto) | None => match spec.precision {
            Some(ComputePrecision::Fp32) => Yue2Precision::Fp32,
            Some(ComputePrecision::Default) | None => Yue2Precision::Default,
        },
    };
    let Ok(pins) = crate::yue2_jobs::admission_pins(spec) else {
        return LegacyRefusalVerdict::Allow;
    };
    let text_tokens = 256u64
        + spec.style.as_deref().map_or(0, str::len) as u64
        + spec.lyrics.as_deref().map_or(0, str::len) as u64;
    let abc_max = spec
        .score_sampling
        .and_then(|s| s.max_tokens)
        .map(u64::from)
        .unwrap_or_else(|| u64::from(ABC_TOKEN_DEFAULTS.1));
    let sem_max = spec
        .semantic_sampling
        .and_then(|s| s.max_tokens)
        .map(u64::from)
        .unwrap_or_else(|| u64::from(SEMANTIC_TOKEN_DEFAULTS.1));
    let planning_off = spec.planning == Some(Planning::Off) && spec.cover.is_none();
    let guidance = spec.cfg_scale.unwrap_or(
        if planning_off || matches!(spec.kind, Yue2JobKind::FromPlan) {
            1.01
        } else {
            1.0
        },
    );
    let cfg = guidance != 1.0;
    let planning = match spec.planning {
        Some(Planning::Off) => Yue2Planning::Off,
        _ => Yue2Planning::Sample {
            max_tokens: abc_max,
        },
    };
    let work = match spec.kind {
        Yue2JobKind::Plan => Yue2Work::PlanOnly { planning },
        _ => Yue2Work::Generate {
            planning,
            semantic_max_tokens: sem_max,
            cfg,
        },
    };
    let decoder_bytes = match spec.decoder.unwrap_or(Decoder::Standard) {
        Decoder::Standard => 530_546_498u64,
        Decoder::Legacy => 530_546_133u64,
    };
    let shape = Yue2Shape {
        tier,
        precision,
        ar: Yue2ArMode::Native,
        text_tokens,
        work,
        decoder_bytes,
        transcription_secs: None,
        transcriber_bytes: 0,
        pins,
    };
    let budget = if ctx.minimum.backend == "mlx" {
        let Some(gb) = resolve_pre_guard_mlx_working_set_gb(ctx) else {
            return LegacyRefusalVerdict::Allow;
        };
        Yue2Budget::Unified {
            backend: Yue2Backend::Metal,
            capacity_bytes: gib_to_bytes_rounded(gb),
            resident_bytes: 0,
            reclaimable_bytes: 0,
        }
    } else {
        let (Some(live_bytes), Some(total_bytes)) =
            (ctx.live_budget_bytes, ctx.total_capacity_bytes)
        else {
            return LegacyRefusalVerdict::Allow;
        };
        let dedicated_reserve_bytes =
            gib_to_bytes_rounded(crate::fit_gate::dedicated_vram_reserve().gb);
        let free_bytes = live_bytes.saturating_add(dedicated_reserve_bytes);
        Yue2Budget::Dedicated {
            free_bytes,
            total_bytes: total_bytes.max(free_bytes),
            reclaimable_bytes: 0,
            host_available_bytes: None,
            gpu_id: "0".to_owned(),
            compute_cap: None,
        }
    };
    match yue2_admission::decide(MODEL_ID, &shape, Some(&budget), 0) {
        Yue2Admission::Refuse(err) => {
            let refusal = AdmissionRefusal::insufficient_memory(
                MODEL_ID,
                tier.key(),
                AdmissionPhase::Plan,
                "yue2_stage_floor",
                ctx.minimum.domain,
                ctx.minimum.minimum_bytes,
                ctx.live_budget_bytes.unwrap_or(0),
                ctx.reserve_bytes,
                vec![tier.key().to_owned()],
                vec![
                    "Select a smaller YuE2 tier (q4) or reduce semantic/plan token budget."
                        .to_owned(),
                ],
            )
            .with_message(err.to_string());
            LegacyRefusalVerdict::Refuse(refusal)
        }
        Yue2Admission::Admit(_) | Yue2Admission::AdmitAfterEvict(_) => LegacyRefusalVerdict::Allow,
    }
}

fn resolve_pre_guard_mlx_working_set_gb(ctx: &RefusalRuleContext<'_>) -> Option<f64> {
    #[cfg(all(target_os = "macos", not(test)))]
    {
        let _ = ctx;
        super::budget::probe_mlx_working_set_gb(true).ok()
    }
    #[cfg(not(all(target_os = "macos", not(test))))]
    {
        ctx.total_capacity_bytes
            .map(|total| bytes_to_gib(total.saturating_sub(ctx.reserve_bytes)))
    }
}
