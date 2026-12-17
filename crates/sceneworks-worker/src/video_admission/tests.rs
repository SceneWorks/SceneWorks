//! sc-18814: the video gate reaches the shared ladder selector, and the constants
//! `sceneworks-core` transcribed from gen-core still match the pinned bundle.

use gen_core::{
    Generator, LoadShape, LoadSpec, MemoryBackendRealization, MemoryCalibrationIdentity,
    MemoryComponentKind, MemoryComponentResidency, MemoryFormulaKind, MemoryFormulaVariable,
    MemoryLifecycleCapabilities, MemoryParameterRanges, MemoryPhase, MemoryResidentComponent,
    MemoryStrategyCapability, MemoryStrategySupport, MemoryWindowMaterialization, Precision, Quant,
    VaeTiling, WeightsSource,
};
use sceneworks_core::video_memory_curves::VideoCurveHullPoint;
use sceneworks_core::video_request::{
    single_pass_decode_frame_cap, vae_full_res_channels, video_admission, VideoAdmission,
    VideoAdmissionGeometry, VideoDecodePass, VideoGeometryRole,
};

use super::*;

#[path = "tests/h3_cuda_memory.rs"]
mod h3_cuda_memory;

const GIB: u64 = 1024 * 1024 * 1024;

/// Isolate synthetic `fixture_contract` tests from packaged video anchors (such as `ltx_2_3:mlx:q8`
/// captured in `SW-F398`) so contract-ladder, encode-profile, and margin-band invariants are tested
/// against the fixture's own numbers rather than being superseded by a real packaged minimum.
fn with_empty_video_anchor_store<T>(body: impl FnOnce() -> T) -> T {
    let mut store = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .expect("packaged anchor store")
        .clone();
    store.anchors.clear();
    store.regime_anchors.clear();
    with_injected_exceeded_bound_store(store, body)
}

#[test]
fn planned_video_buffers_survive_full_or_partial_warm_weight_credit() {
    let required = |credit| {
        let absolute = planned_phase_before_credit(16 * GIB, GIB, 10 * GIB, credit).unwrap();
        (12 * GIB).max(absolute) - credit
    };
    assert_eq!(required(10 * GIB), 16 * GIB);
    assert_eq!(required(9 * GIB), 17 * GIB);
    assert_eq!(required(0), 17 * GIB);
    let bytes = required(10 * GIB);
    assert!(admit_video_host_bytes(bytes, Some(bytes)).is_ok());
    assert!(admit_video_host_bytes(bytes, Some(bytes - 1)).is_err());
    assert!(admit_video_host_bytes(bytes, None).is_err());
    assert!(admit_video_host_bytes(0, None).is_ok());
}

#[test]
fn cold_scail_candle_keeps_the_complete_model_through_output_conversion() {
    let mut contract = fixture_contract(10, 2, &[]);
    contract.provider_id = "scail2_14b".into();
    contract.asset_facts.transformer_bytes = 7 * GIB;
    contract.asset_facts.decoder_bytes = GIB;
    let weights = |lane| {
        planned_stage_weights(
            &contract,
            lane,
            MemoryStrategy::Resident,
            OffloadPolicy::Resident,
        )
    };
    let (denoise, decode) = weights(VideoLane::Candle);
    assert_eq!((denoise, decode), (10 * GIB, 10 * GIB));
    assert_eq!(weights(VideoLane::Mlx), (7 * GIB, GIB));
    let required = |credit| {
        let peak =
            planned_phase_before_credit(16 * GIB, decode, contract.total_resident_bytes(), credit)
                .unwrap();
        peak.max(12 * GIB) - credit
    };
    assert_eq!(required(0), 26 * GIB);
    assert_eq!(required(4 * GIB), 22 * GIB);
    assert_eq!(required(10 * GIB), 16 * GIB);
}

#[test]
fn candle_post_load_snapshot_preserves_committed_pressure_under_a_cap() {
    let budget = candle_budget_from_total_free(24 * GIB, 10 * GIB, Some(16 * GIB), None, 0)
        .expect("valid CUDA snapshot");
    assert_eq!(budget.total_bytes, 16 * GIB);
    assert_eq!(budget.committed_bytes, 14 * GIB);
    assert_eq!(budget.reclaimable_bytes, 0);
    assert_eq!(budget.reserved_headroom_bytes, 2 * GIB);
    assert!(candle_budget_from_total_free(24 * GIB, 25 * GIB, None, None, 0).is_none());
}

/// A provider's warm set (MiniMax-H3 on CUDA) is credited as reclaimable, never beyond what the
/// snapshot shows committed, and a provider that retains nothing changes nothing.
#[test]
fn a_providers_retained_warm_set_is_credited_as_reclaimable() {
    let budget = |retained| {
        candle_budget_from_total_free(96 * GIB, 30 * GIB, None, retained, 0)
            .expect("valid CUDA snapshot")
    };
    assert_eq!(budget(None).reclaimable_bytes, 0);
    let warm = budget(Some(60 * GIB));
    assert_eq!(warm.reclaimable_bytes, 60 * GIB);
    assert_eq!(warm.committed_bytes, 66 * GIB, "the snapshot is unchanged");
    // 30 GiB free plus the 60 GiB warm set, less the 2 GiB reserve.
    assert_eq!(warm.effective_bytes(), 88 * GIB);
    assert_eq!(
        budget(Some(100 * GIB)).reclaimable_bytes,
        66 * GIB,
        "never more than is committed"
    );
}

/// Under the small-card emulation cap the retained bytes are part of the RAW committed reading, so
/// the bytes the cap already clipped off committed are not credited again (Codex, #3439).
#[test]
fn the_retained_credit_is_reduced_by_what_the_cap_clipped() {
    // 32 GiB cap, 50 GiB committed (46 of 96 free), 20 GiB retained: 50 − 20 = 30 committed on a
    // 32 GiB card is 2 GiB free, which the 2 GiB reserve consumes.
    let capped =
        candle_budget_from_total_free(96 * GIB, 46 * GIB, Some(32 * GIB), Some(20 * GIB), 0)
            .expect("valid CUDA snapshot");
    assert_eq!(capped.committed_bytes, 32 * GIB);
    assert_eq!(capped.reclaimable_bytes, 2 * GIB);
    assert_eq!(capped.effective_bytes(), 0);
    // A warm set smaller than the clipped bytes earns nothing.
    let clipped =
        candle_budget_from_total_free(96 * GIB, 46 * GIB, Some(32 * GIB), Some(10 * GIB), 0)
            .expect("valid CUDA snapshot");
    assert_eq!(clipped.reclaimable_bytes, 0);
    // Bytes the provider's cold load already attributes are not credited a second time.
    let attributed =
        candle_budget_from_total_free(96 * GIB, 30 * GIB, None, Some(60 * GIB), 10 * GIB)
            .expect("valid CUDA snapshot");
    assert_eq!(attributed.reclaimable_bytes, 56 * GIB);
}

const FITTED_CURVE_CLOSURE: &str =
    "87a27d5dcab7bfcbe962fb0cb6cd16a75e8e04f2c194bcaa0b14f633d4ff5db3";

fn tier() -> MemoryNumericTier {
    MemoryNumericTier {
        precision: Precision::Bf16,
        quant: Some(Quant::Q8),
        component_precision_floors: &[],
    }
}

/// A conformant contract whose implemented rungs are exactly `rungs` (plus the resident baseline).
///
/// `conformance_errors()` is asserted empty here rather than left to chance: a contract the shared
/// selector rejects as `Invalid` would make every assertion below pass as `Undecidable` without
/// ever exercising a selection — the hollow proof this epic has shipped four of.
fn fixture_contract(
    base_gib: u64,
    conditioning_gib: u64,
    rungs: &[MemoryStrategy],
) -> MemoryProviderContract {
    fixture_contract_with_realization(
        base_gib,
        conditioning_gib,
        rungs,
        MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: false,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: false,
            cache_eviction: true,
        },
    )
}

/// [`fixture_contract`] on a caller-chosen backend realization, so the candle lane can be graded
/// against a provider whose `backend_id()` actually says `candle` — which is what
/// `memory_strategy::candidate_exclusion` compares `RequestScope.backend` against.
fn fixture_contract_with_realization(
    base_gib: u64,
    conditioning_gib: u64,
    rungs: &[MemoryStrategy],
    realization: MemoryBackendRealization,
) -> MemoryProviderContract {
    let mut contract = MemoryProviderContract::compatibility_default("ltx_2_3", realization);
    contract.asset_facts.base_bytes = base_gib * GIB;
    contract.asset_facts.conditioning_bytes = conditioning_gib * GIB;
    contract.asset_facts.transformer_bytes = (base_gib - conditioning_gib) * GIB;
    contract.asset_facts.decoder_bytes = 0;
    contract.load_shape = LoadShape::EagerMaterialization;
    contract.calibration = Some(MemoryCalibrationIdentity {
        abi: gen_core::MEMORY_CALIBRATION_ABI,
        fingerprint: "sc-18808-ltx-2-3-mlx-t2v-staged-capture-v1".to_owned(),
        load_shape: LoadShape::EagerMaterialization,
    });
    contract.lifecycle = MemoryLifecycleCapabilities {
        phases: vec![
            MemoryPhase::Conditioning,
            MemoryPhase::Denoise,
            MemoryPhase::Decode,
        ],
        synchronized_phase_release: true,
        // Each rung's execution hook, so a contract that declares the rung `Implemented` is
        // conformant and the selection can be judged on its PREREQUISITES rather than bouncing
        // off a conformance error.
        decode_tiling: rungs.contains(&MemoryStrategy::BoundedDecode),
        attention_chunking: rungs.contains(&MemoryStrategy::BoundedAttention),
        transformer_window_materialization: rungs
            .contains(&MemoryStrategy::BoundedTransformerResidency),
    };
    contract.strategies = MemoryStrategy::ALL
        .into_iter()
        .map(|strategy| MemoryStrategyCapability {
            strategy,
            support: if strategy == MemoryStrategy::Resident || rungs.contains(&strategy) {
                MemoryStrategySupport::Implemented
            } else {
                MemoryStrategySupport::Missing
            },
            // Each rung owns ONLY its own knobs; the contract's conformance rules reject a rung
            // that publishes another's.
            parameters: MemoryParameterRanges {
                decode_tile_edges: if strategy == MemoryStrategy::BoundedDecode {
                    vec![256, 512]
                } else {
                    Vec::new()
                },
                decode_overlaps: if strategy == MemoryStrategy::BoundedDecode {
                    vec![32, 64]
                } else {
                    Vec::new()
                },
                // Empty preserves the legacy route-blind parameter contract for this fixture.
                decode_geometry_policies: Vec::new(),
                attention_chunk_sizes: if strategy == MemoryStrategy::BoundedAttention {
                    vec![1024, 4096]
                } else {
                    Vec::new()
                },
                transformer_window_sizes: if strategy == MemoryStrategy::BoundedTransformerResidency
                {
                    vec![1, 2]
                } else {
                    Vec::new()
                },
                transformer_window_components: Vec::new(),
            },
        })
        .collect();
    assert!(
        contract.conformance_errors().is_empty(),
        "the fixture contract must be conformant, else every selection below is vacuously \
         Unverified: {:?}",
        contract.conformance_errors()
    );
    contract
}

/// Move a contract AND its calibration identity onto one materialization shape. Both must agree:
/// the shared selector's estimate path runs `MemoryEvidence::optimized_eligibility`, which compares
/// the identity's shape, so a contract whose identity disagrees is excluded before its rung's
/// prerequisites are ever consulted — and the test would then pass for the wrong reason.
fn with_load_shape(
    mut contract: MemoryProviderContract,
    load_shape: LoadShape,
) -> MemoryProviderContract {
    contract.load_shape = load_shape;
    if let Some(identity) = contract.calibration.as_mut() {
        identity.load_shape = load_shape;
    }
    contract
}

fn budget(total_gb: f64) -> Option<Budget> {
    Some(Budget {
        available_gb: total_gb,
        reclaimable_gb: 0.0,
        total_gb,
        reserved_headroom_gb: 0.0,
    })
}

/// The flat activation-headroom term every fixture below hands the selector (`inputs(.., 18 * GIB)`).
/// sc-22508 charges a floor's allowance against THIS term alone, so the fixtures state it once.
const FIXTURE_HEADROOM_GIB: u64 = 18;

/// A host budget derived FROM the per-term policy: a `peak_gib` GiB estimate-backed FLOOR whose
/// ACTIVATION term is `activation_gib` GiB, at the admitted ceiling `select_strategy` grades it at
/// (in integer bytes, exactly as the selector computes it), plus `slack_gb`. Fixtures use this to
/// sit a budget in a window — admit every candidate whose admitted peak is at or under this
/// floor's, refuse every wider one — without hardcoding the policy's arithmetic into magic floats
/// that rot when the allowance moves (sc-18094, re-termed by sc-22508).
///
/// The activation term is a PARAMETER, not the fixture headroom constant, because production
/// derives it from the peak it built: a generic floor's activation is the headroom, but a provider
/// decode profile raises the peak and its activation slice with it (`profiled - weights`).
fn mlx_widened_floor_gb(peak_gib: u64, activation_gib: u64, slack_gb: f64) -> f64 {
    crate::memory_strategy::peak_bytes_to_gb(crate::memory_strategy::floor_admitted_peak_bytes(
        gen_core::MemoryBackend::Mlx,
        peak_gib * GIB,
        Some(activation_gib * GIB),
    )) + slack_gb
}

/// [`mlx_widened_floor_gb`] for the common case: a GENERIC weights+headroom floor, whose activation
/// term is exactly the fixture headroom every `inputs(.., 18 * GIB)` hands the selector.
fn mlx_widened_gb(peak_gib: u64, slack_gb: f64) -> f64 {
    mlx_widened_floor_gb(peak_gib, FIXTURE_HEADROOM_GIB, slack_gb)
}

/// The ADMITTED ceiling of the fitted staged candidate at one geometry, derived end to end from
/// the same helpers production uses — the pattern
/// `mutating_the_ratified_cross_coefficient_changes_selector_outcome` established, shared so every
/// host window in this file moves with an allowance change instead of freezing a float
/// (epic 22505 feature-end fix round: the floor allowance re-derivation moved every
/// resident-floor-anchored window).
fn fitted_staged_admitted_gb(
    contract: &MemoryProviderContract,
    curves: &VideoMemoryCurveBundle,
    geometry: VideoAdmissionGeometry,
) -> f64 {
    let selector = selector_with_curves(contract, Some(curves), budget(0.0));
    let engaged = contract.engaged_composition(MemoryStrategy::StagedResidency);
    let (peaks, basis, ..) = fitted_or_floor_phase_peaks(
        &selector,
        geometry,
        MemoryStrategy::StagedResidency,
        &engaged,
    );
    assert_eq!(
        basis,
        CandidateBasis::EstimateFittedCurve,
        "the window is only meaningful while the curve is what decides"
    );
    crate::memory_strategy::peak_bytes_to_gb(crate::memory_strategy::admitted_peak_bytes(
        crate::ladder_margin_policy::AdmissionSubject {
            backend: gen_core::MemoryBackend::Mlx,
            basis,
            unmodeled_activation_bytes: None,
        },
        peaks.peak_bytes(),
    ))
}

fn geometry(frames: u32, role: VideoGeometryRole) -> VideoAdmissionGeometry {
    VideoAdmissionGeometry {
        width: 1280,
        height: 704,
        frames,
        decode_pass_frames: frames,
        batch: 1,
        decode_pass: VideoDecodePass::SinglePass,
        role,
    }
}

fn tiered_decode_profile(
    _lane: VideoLane,
    _provider_id: &str,
    _geometry: VideoAdmissionGeometry,
    selection: MemorySelection,
) -> Result<Option<ResolvedVideoDecodeProfile>, String> {
    let (working_set_bytes, evidence_revision) = match selection.strategy {
        MemoryStrategy::BoundedDecode => (4 * GIB, "video-provider-selected-decode-profile-v1"),
        _ => (35 * GIB, "video-provider-conservative-decode-profile-v1"),
    };
    Ok(Some(ResolvedVideoDecodeProfile {
        profile: VideoDecodeMemoryProfile::new(working_set_bytes, 0)
            .expect("fixture decode profile is internally consistent"),
        evidence_revision,
    }))
}

fn decoder_substitution_profile(
    _lane: VideoLane,
    _provider_id: &str,
    _geometry: VideoAdmissionGeometry,
    _selection: MemorySelection,
) -> Result<Option<ResolvedVideoDecodeProfile>, String> {
    Ok(Some(ResolvedVideoDecodeProfile {
        profile: VideoDecodeMemoryProfile::new(10 * GIB, 4 * GIB)
            .expect("fixture decode profile is internally consistent"),
        evidence_revision: "video-provider-conservative-decode-profile-v1",
    }))
}

// --------------------------------------------------------------------------------------------
// The transcription pin: `sceneworks-core` has no gen-core dependency, so its VAE constants are
// copied. A pin bump that moves one must be RED here, not silently wrong in the gate.
// --------------------------------------------------------------------------------------------

/// The number of `type: "video"` entries in the shipped `builtin.models.jsonc`, mirroring
/// `sceneworks-core`'s `EXPECTED_SHIPPED_VIDEO_COUNT` and `pinned_engine_geometry`'s
/// `EXPECTED_VIDEO_IDS`. Adding a video model without updating it trips
/// [`core_transcribes_the_pinned_vae_write_bounds`].
const EXPECTED_SHIPPED_VIDEO_COUNT: usize = 13;

/// Every video model id in the shipped manifest. The ONE list the transcription pin is driven
/// from, so a newly shipped family cannot be transcribed in core and left unpinned here.
///
/// `pinned_engine_geometry` has the identical helper but is `#[cfg]`-gated to the lanes that link
/// an engine bundle (macOS or `backend-candle`); this module compiles on all three, so it reads
/// the same manifest bytes rather than depending on that module.
fn shipped_video_model_ids() -> Vec<String> {
    let raw = sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc present in BUILTIN_MANIFESTS");
    let manifest: serde_json::Value =
        serde_json::from_str(&sceneworks_core::jsonc::strip_jsonc_comments(raw))
            .expect("builtin.models.jsonc parses as JSON");
    let ids: Vec<String> = manifest
        .get("models")
        .and_then(serde_json::Value::as_array)
        .expect("builtin.models.jsonc has a models array")
        .iter()
        .filter(|model| model.get("type").and_then(serde_json::Value::as_str) == Some("video"))
        .map(|model| {
            model
                .get("id")
                .and_then(serde_json::Value::as_str)
                .expect("every shipped video model declares an id")
                .to_owned()
        })
        .collect();
    assert_eq!(
        ids.len(),
        EXPECTED_SHIPPED_VIDEO_COUNT,
        "a video model was added/removed in builtin.models.jsonc — update \
         EXPECTED_SHIPPED_VIDEO_COUNT and map the new id to the VaeTiling its decoder actually \
         runs in `expected_vae_tiling` (sc-18814); do not let it go unpinned: {ids:?}"
    );
    ids
}

/// The `gen_core::VaeTiling` a shipped video family's decoder actually runs, or `None` for a
/// family `sceneworks-core` deliberately does not model.
///
/// **An unmapped id panics**, the same posture — and for the same reason — as
/// `pinned_engine_geometry::expected_max_pixels` (sc-12409): adding a video model is a deliberate
/// act that must derive its write bound from its own engine, never inherit one by default. The
/// panic is safe HERE and would not be inside `vae_full_res_channels` itself, which is reached for
/// arbitrary community model ids in production.
///
/// The assignments cite the decode path each engine takes; see `vae_full_res_channels`' doc for
/// the citations and for what these tests do NOT pin (sc-19117).
fn expected_vae_tiling(id: &str, lane: VideoLane) -> Option<VaeTiling> {
    match id {
        "ltx_2_3" | "ltx_2_3_eros" | "ltx_2_5" => Some(VaeTiling::LTX),
        // The dense TI2V-5B is welded to the z48 vae22 (`mlx-gen-wan/src/pipeline.rs:235`).
        "wan_2_2" => Some(VaeTiling::WAN22),
        // The A14B grid and every Wan-derived renderer decode through the Wan2.1 z16 VAE.
        "wan_2_2_t2v_14b"
        | "wan_2_2_i2v_14b"
        | "wan_2_2_vace_fun_14b"
        | "bernini"
        | "scail2_14b"
        | "krea_realtime_14b" => Some(VaeTiling::WAN),
        // MiniMax-H3 remains deliberately unmodelled on both lanes. Its Candle provider uses the
        // reference-parity fixed 256/64 spatial tiler rather than gen-core's writable-element
        // VaeTiling planner; inventing a VaeTiling transcription would claim a decode cap the
        // provider does not consume.
        "minimax_h3" | "minimax_h3_ref" => None,
        "svd" => match lane {
            VideoLane::Mlx => None,
            VideoLane::Candle => Some(VaeTiling {
                spatial_scale: 8,
                temporal_scale: 1,
                causal_temporal: false,
                full_res_channels: 256,
            }),
        },
        other => panic!(
            "shipped video model {other:?} is not mapped to a pinned VaeTiling — read the \
             VaeTiling its decoder passes to `budgeted_plan` out of that engine's crate and add \
             it to `expected_vae_tiling`; do not blanket-apply a default (sc-18814)"
        ),
    }
}

#[test]
fn core_transcribes_the_pinned_vae_write_bounds() {
    for lane in [VideoLane::Mlx, VideoLane::Candle] {
        let mut modelled = 0_usize;
        let mut unmodelled = 0_usize;
        for model in shipped_video_model_ids() {
            match expected_vae_tiling(&model, lane) {
                Some(vae) => {
                    assert_eq!(
                        vae_full_res_channels(&model, lane),
                        Some(vae.full_res_channels as u32),
                        "{lane:?}/{model}: core's transcribed channel count must equal the \
                         pinned gen_core::VaeTiling constant its decoder runs"
                    );
                    modelled += 1;
                }
                None => {
                    assert_eq!(
                        vae_full_res_channels(&model, lane),
                        None,
                        "{lane:?}/{model} is deliberately unmodelled; core must report None \
                         rather than a number nothing can pin"
                    );
                    unmodelled += 1;
                }
            }
        }
        assert_eq!(modelled + unmodelled, EXPECTED_SHIPPED_VIDEO_COUNT);
        assert!(modelled > 0);
        // MiniMax-H3's pair is unmodelled on both lanes for the provider-specific reason above;
        // SVD is additionally unmodelled on MLX.
        assert_eq!(unmodelled, 2 + usize::from(lane == VideoLane::Mlx));
    }

    // The three constants are genuinely different, so the per-family loop above is not comparing
    // one value against itself.
    assert_ne!(
        VaeTiling::LTX.full_res_channels,
        VaeTiling::WAN22.full_res_channels
    );
    assert_ne!(
        VaeTiling::WAN22.full_res_channels,
        VaeTiling::WAN.full_res_channels
    );
}

#[cfg(target_os = "macos")]
#[test]
fn mlx_svd_remains_unmodelled_in_core() {
    assert_eq!(vae_full_res_channels("svd", VideoLane::Mlx), None);
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_svd_transcription_is_pinned_to_the_provider_owned_runtime_authority() {
    let provider = crate::inference_runtime::cuda::vae_tiling("svd_xt")
        .expect("advance the SceneWorks inference pin to the sc-19104 Candle SVD authority");
    assert_eq!(
        provider,
        VaeTiling {
            spatial_scale: 8,
            temporal_scale: 1,
            causal_temporal: false,
            full_res_channels: 256,
        }
    );
    assert_eq!(
        vae_full_res_channels("svd", VideoLane::Candle),
        Some(provider.full_res_channels as u32)
    );
}

#[test]
fn the_core_frame_cap_equals_gen_cores_writable_frame_cap() {
    for (width, height) in [(1280_u32, 704_u32), (768, 512), (512, 512), (1920, 1080)] {
        for (model, vae) in [
            ("ltx_2_3", VaeTiling::LTX),
            ("wan_2_2", VaeTiling::WAN22),
            ("krea_realtime_14b", VaeTiling::WAN),
        ] {
            let engine = vae.writable_frame_cap(height as i32, width as i32);
            assert_eq!(
                single_pass_decode_frame_cap(model, VideoLane::Mlx, width, height),
                Some(u32::try_from(engine).unwrap()),
                "{model} @ {width}x{height}: core must agree with VaeTiling::writable_frame_cap"
            );
        }
    }
    assert_eq!(
        single_pass_decode_frame_cap("svd", VideoLane::Mlx, 1024, 576),
        None
    );
    assert_eq!(
        single_pass_decode_frame_cap("svd", VideoLane::Candle, 1024, 576),
        Some(14)
    );
}

// --------------------------------------------------------------------------------------------
// The selector actually reaches `memory_strategy::select_strategy`.
// --------------------------------------------------------------------------------------------

fn select_once(
    contract: &MemoryProviderContract,
    budget: Option<Budget>,
    headroom_bytes: u64,
    geometry: VideoAdmissionGeometry,
) -> (
    VideoRungSelection,
    Vec<(VideoAdmissionGeometry, MemorySelection)>,
) {
    let mut selector = LadderVideoSelector::new(
        VideoRequestIdentity {
            model_id: "ltx_2_3",
            model_family: "ltx-video",
            route: "ltx_2_3",
            mode: "text_to_video",
            reference_count: 0,
            reference_shape: "none",
            fps: 30,
            overlay: None,
            lane: VideoLane::Mlx,
            tier: tier(),
            transformer_variant: Some(Ltx25TransformerVariant::Distilled),
            decoder: Some(Ltx25Decoder::Conv),
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        },
        contract,
        budget,
        headroom_bytes,
        0,
    );
    let verdict = selector.select(geometry);
    (
        verdict,
        selector
            .selections
            .into_iter()
            .map(|candidate| (candidate.binding_geometry, candidate.selection))
            .collect(),
    )
}

/// The promoted sc-18810 curve used as a historical, structurally valid fixture. The fixture
/// contract above adopts the artifact's exact provider/fingerprint identity; mutating the bundle's
/// identity would correctly sever its immutable source-record handshake and make `evaluate` fail
/// closed before these selector tests reached the coefficient under test.
fn fixture_curve_bundle() -> VideoMemoryCurveBundle {
    let mut bundle = sceneworks_core::video_memory_curves::packaged_video_memory_curves()
        .expect("packaged video curve")
        .clone();
    // Select the fixture BY its closure digest rather than asserting the packaged bundle happens to
    // hold exactly one curve and taking `[0]` (sc-20799 round 2). The bundle grows a curve every
    // time a new selector key is fitted; a positional read would then silently hand these tests a
    // different model's coefficients, and the `len() == 1` guard would have failed for a reason
    // that says nothing about what this fixture needs.
    let fixture = bundle
        .curves
        .iter()
        .find(|curve| curve.closure_digest == FITTED_CURVE_CLOSURE)
        .unwrap_or_else(|| {
            panic!("packaged video curves omit the sc-18810 fixture closure {FITTED_CURVE_CLOSURE}")
        })
        .clone();
    bundle.curves = vec![fixture];
    bundle
}

fn select_once_with_curves(
    contract: &MemoryProviderContract,
    curves: &VideoMemoryCurveBundle,
    budget: Option<Budget>,
    geometry: VideoAdmissionGeometry,
) -> VideoRungSelection {
    let mut selector = selector_with_curves(contract, Some(curves), budget);
    selector.select(geometry)
}

fn selector_with_curves<'a>(
    contract: &'a MemoryProviderContract,
    curves: Option<&'a VideoMemoryCurveBundle>,
    budget: Option<Budget>,
) -> LadderVideoSelector<'a> {
    LadderVideoSelector::with_curve_bundle(
        VideoRequestIdentity {
            model_id: "ltx_2_3",
            model_family: "ltx-video",
            route: "ltx_2_3",
            mode: "text_to_video",
            reference_count: 0,
            reference_shape: "none",
            fps: 30,
            overlay: None,
            lane: VideoLane::Mlx,
            tier: tier(),
            transformer_variant: Some(Ltx25TransformerVariant::Distilled),
            decoder: Some(Ltx25Decoder::Conv),
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        },
        contract,
        budget,
        18 * GIB,
        0,
        curves,
    )
}

#[test]
fn a_roomy_host_selects_the_resident_rung_through_the_shared_selector() {
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let (verdict, selections) = select_once(
        &contract,
        budget(128.0),
        18 * GIB,
        geometry(241, VideoGeometryRole::Requested),
    );
    let VideoRungSelection::Selected { rung, .. } = verdict else {
        panic!("expected a selection, got {verdict:?}");
    };
    assert_eq!(rung, StrategyRung::Resident);
    assert_eq!(selections.len(), 1);
    // The frames the video request actually renders reached the evidence key — this is the seam
    // sc-18829's temporal term attaches to, and the image lane pins this field at 1.
    assert_eq!(selections[0].0.frames, 241);
}

#[test]
fn a_constrained_host_walks_down_the_ladder_instead_of_refusing() {
    // 20 GiB of weights (4 conditioning + 16 transformer) + 18 GiB headroom = 38 GiB resident.
    // Staged drops the co-residency to max(4, 16) = 16, i.e. a 34 GiB floor. sc-22508 admits each
    // at its peak plus the allowance on its ACTIVATION term alone (both carry the same 18 GiB
    // headroom), so the two admitted ceilings stay 4 GiB apart exactly as the raw floors are. A
    // host 0.5 GiB above the admitted staged floor therefore refuses resident and admits staged:
    // the ladder's whole point. Both ceilings come from `mlx_widened_gb`, so no number here rots.
    let host_gb = mlx_widened_gb(34, 0.5);
    assert!(host_gb < mlx_widened_gb(38, 0.0), "the window must exist");
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let (verdict, _) = select_once(
        &contract,
        budget(host_gb),
        18 * GIB,
        geometry(241, VideoGeometryRole::Requested),
    );
    let VideoRungSelection::Selected { rung, .. } = verdict else {
        panic!("expected a selection, got {verdict:?}");
    };
    assert_eq!(rung, StrategyRung::StagedResidency);

    // The SAME host with a provider that implements no optimized rung has nowhere to go, so it
    // rejects — proving the line above is the ladder working and not simply a roomy budget.
    let flat = fixture_contract(20, 4, &[]);
    let (flat_verdict, _) = select_once(
        &flat,
        budget(host_gb),
        18 * GIB,
        geometry(241, VideoGeometryRole::Requested),
    );
    assert!(
        matches!(flat_verdict, VideoRungSelection::Reject { .. }),
        "got {flat_verdict:?}"
    );
}

#[test]
fn no_budget_is_undecidable_rather_than_a_refusal() {
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let (verdict, _) = select_once(
        &contract,
        None,
        18 * GIB,
        geometry(241, VideoGeometryRole::Requested),
    );
    assert_eq!(verdict, VideoRungSelection::Undecidable);
}

// --------------------------------------------------------------------------------------------
// `admit_video_generation` — the funnel-facing entry point.
// --------------------------------------------------------------------------------------------

struct FixtureGenerator {
    descriptor: gen_core::ModelDescriptor,
    contract: Option<MemoryProviderContract>,
}

fn fixture_generator(contract: Option<MemoryProviderContract>) -> FixtureGenerator {
    FixtureGenerator {
        descriptor: gen_core::ModelDescriptor {
            id: "ltx_2_3",
            family: "ltx",
            backend: "mlx",
            modality: gen_core::Modality::Video,
            capabilities: gen_core::Capabilities::default(),
            required_components: &[],
            control_kinds: None,
            encoder_contract: None,
            denoiser_output_latent_space: None,
        },
        contract,
    }
}

impl gen_core::Generator for FixtureGenerator {
    fn descriptor(&self) -> &gen_core::ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, _request: &gen_core::GenerationRequest) -> gen_core::Result<()> {
        Ok(())
    }

    fn generate(
        &self,
        _request: &gen_core::GenerationRequest,
        _on_progress: &mut dyn FnMut(gen_core::Progress),
    ) -> gen_core::Result<gen_core::GenerationOutput> {
        unreachable!("the admission gate never generates")
    }

    fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
        self.contract.as_ref()
    }
}

/// A generator whose declared strategy admits only the request shapes the pinned MLX Krea Realtime
/// gate admits (`mlx-gen-krea-realtime/src/memory_strategy.rs:686-694` at inference `3b922bac6`):
/// `image_to_video`/`video_to_video` carrying exactly one reference, and every other request mode
/// refused by name. Bernini and SCAIL-2 refuse other shapes the same way; this fixture stands for
/// the class, not for one model id.
struct ShapeGatedGenerator {
    inner: FixtureGenerator,
}

fn shape_gated_generator(contract: Option<MemoryProviderContract>) -> ShapeGatedGenerator {
    ShapeGatedGenerator {
        inner: fixture_generator(contract),
    }
}

impl gen_core::Generator for ShapeGatedGenerator {
    fn descriptor(&self) -> &gen_core::ModelDescriptor {
        self.inner.descriptor()
    }

    fn validate(&self, request: &gen_core::GenerationRequest) -> gen_core::Result<()> {
        self.inner.validate(request)
    }

    fn generate(
        &self,
        request: &gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(gen_core::Progress),
    ) -> gen_core::Result<gen_core::GenerationOutput> {
        self.inner.generate(request, on_progress)
    }

    fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
        self.inner.memory_strategy_contract()
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        match (context.mode.as_key(), context.geometry.reference_count) {
            ("image_to_video" | "video_to_video", 1) => gen_core::MemorySafetyDecision::Accept,
            _ => gen_core::MemorySafetyDecision::Reject {
                reason: "crossed resident request mode".to_owned(),
            },
        }
    }
}

fn shape_gate_contract() -> MemoryProviderContract {
    fixture_contract(60, 20, &[MemoryStrategy::StagedResidency])
}

fn shape_gate_request<'a>(mode: &'a str, reference_count: u32) -> VideoAdmissionInputs<'a> {
    let mut request = inputs(241, budget(128.0), 18 * GIB);
    request.mode = mode;
    request.reference_count = reference_count;
    request.reference_shape = if reference_count == 0 {
        "none"
    } else {
        "image"
    };
    request.runtime = Some(VideoRuntimeMemoryState {
        budget: MemoryBudget {
            total_bytes: 128 * GIB,
            committed_bytes: 20 * GIB,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        cache_state: MemoryCacheState::Warm,
        load_policy: OffloadPolicy::Resident,
        provider_resident_bytes: 20 * GIB,
    });
    request
}

/// sc-22738 — evidence must never turn a shipped render into a hard `Unsupported`.
///
/// `memory_strategy::generate_with_scope` refuses the whole generation when the provider rejects
/// the run context, so a covered `text_to_video` request against a provider that admits only
/// `image_to_video`/`video_to_video` must reach the engine with the input it got before this gate
/// existed. The refusal path is untouched: bounds and curves keep gating.
#[test]
fn a_request_shape_the_provider_refuses_reaches_the_engine_without_a_context() {
    let generator = shape_gated_generator(Some(shape_gate_contract()));
    let outcome = admit_video_generation_with_curves(
        &generator,
        shape_gate_request("text_to_video", 0),
        None,
    );
    assert_eq!(
        outcome,
        VideoAdmissionOutcome::default(),
        "a provider-refused shape must hand the engine its own load-time defaults"
    );

    // The identical request against a provider that declares no shape gate still carries the
    // context, so the assertion above is about the declaration and not about the request fitting.
    let ungated = fixture_generator(Some(shape_gate_contract()));
    assert!(
        admit_video_generation_with_curves(&ungated, shape_gate_request("text_to_video", 0), None,)
            .context
            .is_some(),
        "the same admitted request carries a context when the provider accepts the shape"
    );
}

/// The shape the provider does declare is unchanged: it still carries the selected contract and
/// evidence receipt into `generate_with_scope`.
#[test]
fn a_request_shape_the_provider_declares_still_carries_its_context() {
    let generator = shape_gated_generator(Some(shape_gate_contract()));
    let outcome = admit_video_generation_with_curves(
        &generator,
        shape_gate_request("image_to_video", 1),
        None,
    );
    let context = outcome
        .context
        .expect("a declared image_to_video/one-reference shape keeps its run context");
    assert_eq!(context.mode.as_key(), "image_to_video");
    assert_eq!(context.geometry.reference_count, 1);
    assert!(context.has_reference);
    assert!(outcome.refusal.is_none());
}

fn inputs<'a>(
    frames: u32,
    budget: Option<Budget>,
    headroom_bytes: u64,
) -> VideoAdmissionInputs<'a> {
    VideoAdmissionInputs {
        planned: None,
        native_quant_request: None,
        model_id: "ltx_2_3",
        model_family: "ltx-video",
        route: "ltx_2_3",
        mode: "text_to_video",
        reference_count: 0,
        reference_shape: "none",
        overlay: None,
        lane: VideoLane::Mlx,
        tier: tier(),
        transformer_variant: Some(Ltx25TransformerVariant::Distilled),
        decoder: Some(Ltx25Decoder::Conv),
        width: 1280,
        height: 704,
        frames,
        decode_chunk_size: None,
        fps: 24,
        runtime: budget.map(|budget| VideoRuntimeMemoryState {
            budget: gen_core::MemoryBudget {
                total_bytes: (budget.total_gb * GIB as f64).round() as u64,
                committed_bytes: ((budget.total_gb - budget.available_gb).max(0.0) * GIB as f64)
                    .round() as u64,
                reclaimable_bytes: (budget.reclaimable_gb * GIB as f64).round() as u64,
                reserved_headroom_bytes: (budget.reserved_headroom_gb * GIB as f64).round() as u64,
            },
            cache_state: gen_core::MemoryCacheState::Cold,
            load_policy: gen_core::OffloadPolicy::Resident,
            provider_resident_bytes: 0,
        }),
        headroom_bytes,
        overlay_bytes: 0,
        manifest_entry: None,
        exact_replay_pinned: false,
        nag_workspace_bytes: 0,
    }
}

fn bernini_inputs<'a>(overlay: Option<&'a str>) -> VideoAdmissionInputs<'a> {
    let mut request = inputs(45, budget(128.0), 0);
    request.model_id = "bernini";
    request.model_family = "bernini";
    request.route = "bernini";
    request.mode = "video_to_video";
    request.reference_count = 1;
    request.reference_shape = "video";
    request.width = 848;
    request.height = 480;
    request.fps = 16;
    request.overlay = overlay;
    request
}

#[test]
fn a_generator_with_no_contract_leaves_the_request_untouched() {
    let generator = fixture_generator(None);
    let mut request = inputs(241, budget(8.0), 18 * GIB);
    request.model_id = "ltx_2_5";
    request.route = "ltx_2_5";
    request.tier = MemoryNumericTier {
        precision: Precision::Bf16,
        quant: None,
        component_precision_floors: &[],
    };
    let outcome = admit_video_generation(&generator, request);
    assert_eq!(
        (outcome.memory, outcome.context, outcome.refusal),
        (None, None, None),
        "no contract means no declared rungs; the gate must fail open"
    );
    assert_eq!(
        outcome.memory_warning.as_ref().map(|w| w.phase),
        Some(sceneworks_core::admission::MemoryWarningPhase::Run),
        "below-minimum fail-open without a contract still surfaces a Run-phase warning"
    );
}

/// sc-22512 (epic 22505, E8) split the old
/// `bernini_v2v_is_refused_for_missing_or_crossed_evidence` in two. Bernini was the ONE video lane
/// that turned a MISSING measurement into a refusal, while every other provider abstains on the
/// same branch. This test keeps the half that is decidable without any measurement — a request
/// outside the supported surface — and the companion below asserts the half that changed.
#[test]
fn bernini_v2v_is_refused_for_an_unsupported_request_surface() {
    let generator = fixture_generator(Some(fixture_contract(20, 4, &[MemoryStrategy::Resident])));
    let mut exact = inputs(45, budget(128.0), 0);
    exact.model_id = "bernini";
    exact.model_family = "bernini";
    exact.route = "bernini";
    exact.mode = "video_to_video";
    exact.reference_count = 1;
    exact.reference_shape = "video";
    exact.width = 848;
    exact.height = 480;
    exact.fps = 16;
    exact.overlay = Some("provider_video_mode:no_audio");
    let outcome = admit_video_generation(&generator, exact);
    assert!(outcome
        .refusal
        .as_deref()
        .is_some_and(|message| message.contains("exact surface")));

    let mut crossed = inputs(45, budget(128.0), 0);
    crossed.model_id = "bernini";
    crossed.model_family = "bernini";
    crossed.route = "bernini";
    crossed.mode = "video_to_video";
    crossed.reference_count = 1;
    crossed.reference_shape = "image";
    crossed.width = 640;
    crossed.height = 640;
    crossed.fps = 24;
    let outcome = admit_video_generation(&generator, crossed);
    assert!(outcome
        .refusal
        .as_deref()
        .is_some_and(|message| message.contains("exact surface")));

    // ...but a generator publishing NO contract fails open, even on the surface that refuses above.
    // `bernini_surface_is_exact` answers `false` for a missing contract because there is no declared
    // surface to compare against — that is absence, not an unsupported request, and every branch
    // below the evidence check fails open for exactly this case. Without `contract.is_some()` in the
    // predicate, this same request would be surface-refused and the gate would contradict itself.
    let contractless = fixture_generator(None);
    let mut exact = inputs(45, budget(128.0), 0);
    exact.model_id = "bernini";
    exact.model_family = "bernini";
    exact.route = "bernini";
    exact.mode = "video_to_video";
    exact.reference_count = 1;
    exact.reference_shape = "video";
    exact.width = 848;
    exact.height = 480;
    exact.fps = 16;
    exact.overlay = Some("provider_video_mode:no_audio");
    let outcome = admit_video_generation(&contractless, exact);
    assert_eq!(
        outcome,
        VideoAdmissionOutcome::default(),
        "a Bernini request against a contractless generator must FAIL OPEN, not be surface-refused: \
         {outcome:?}"
    );
}

/// sc-22512 (epic 22505, E8): a WELL-FORMED Bernini request on a coordinate nobody has calibrated
/// is no longer denied — the gate abstains, exactly as it already did for every other provider
/// reaching the same branch.
///
/// This is the leg that changed. The request below is on Bernini's exact supported surface (V2V,
/// FPS16, 45 frames, a public geometry, a supported tier, the `provider_video_mode:v2v` overlay
/// receipt) and the packaged corpus carries no evidence covering it. That used to produce
/// "Bernini video_to_video memory admission refused: no current calibrated evidence matches
/// route=…", so the absence of a measurement blocked the job outright rather than widening its
/// estimate. Absence never blocks; runtime catching (E6) is the failure posture.
///
/// The negative control is the sibling test above: an unsupported SURFACE still refuses, which is
/// decidable without any measurement at all. Without that pairing this test would pass just as well
/// against a gate that had been deleted outright.
#[test]
fn an_uncalibrated_but_well_formed_bernini_request_is_not_refused_for_missing_evidence() {
    let generator = fixture_generator(Some(fixture_contract(20, 4, &[MemoryStrategy::Resident])));
    let mut exact = inputs(45, budget(128.0), 0);
    exact.model_id = "bernini";
    exact.model_family = "bernini";
    exact.route = "bernini";
    exact.mode = "video_to_video";
    exact.reference_count = 1;
    exact.reference_shape = "video";
    exact.width = 848;
    exact.height = 480;
    exact.fps = 16;
    exact.overlay = Some("provider_video_mode:v2v");
    let outcome = admit_video_generation(&generator, exact);
    assert_eq!(
        outcome,
        VideoAdmissionOutcome::default(),
        "an uncalibrated coordinate on the supported surface must ABSTAIN, not refuse: {outcome:?}"
    );
}

#[test]
fn bernini_v2v_consumes_the_loaded_adapter_receipt_without_reconstructing_it() {
    const RECEIPT: &str = "adapters:[artifact=safetensors;path_hex=2f746d702f612e7361666574656e736f7273;digest=sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa;kind=Lora;scale_bits=3f000001;pass_scale_bits=3e800000/3f400000;expert=Some(High);verified_bytes=12345;stable=true]";
    let contract_with_receipt = |resident_bytes| {
        let mut contract = fixture_contract(20, 4, &[MemoryStrategy::Resident]);
        contract.asset_facts.overlay_bytes = resident_bytes;
        contract.formula = MemoryFormulaKind::ComponentPhaseEnvelope {
            phases: contract.lifecycle.phases.clone(),
            variables: vec![MemoryFormulaVariable::OverlayBytes],
            resident_components: vec![MemoryResidentComponent {
                id: RECEIPT.to_owned(),
                kind: MemoryComponentKind::AdapterStack,
                resident_bytes,
                bounded_by: None,
                residency: MemoryComponentResidency::WholeRender,
            }],
        };
        contract
    };
    let exact_axis = bernini_adapter_receipt_axis(RECEIPT);
    let exact_overlay = format!("{exact_axis}+provider_video_mode:v2v");
    let exact = bernini_inputs(Some(&exact_overlay));

    for resident_bytes in [0, 12_345] {
        let contract = contract_with_receipt(resident_bytes);
        assert!(
            bernini_surface_is_exact(&exact, Some(&contract)),
            "dense-folded zero-byte and packed-additive receipts are both identity-bearing"
        );
    }

    // These mutations cover every receipt axis the provider sealed. The worker does not parse or
    // round any of them; it compares the complete typed provider receipt carried by the contract.
    for crossed in [
        RECEIPT.replace("scale_bits=3f000001", "scale_bits=3f000000"),
        RECEIPT.replace("pass_scale_bits=3e800000/3f400000", "pass_scale_bits=none"),
        RECEIPT.replace("kind=Lora", "kind=Lokr"),
        RECEIPT.replace("expert=Some(High)", "expert=Some(Low)"),
        RECEIPT.replace("verified_bytes=12345", "verified_bytes=12346"),
        RECEIPT.replace("digest=sha256:aa", "digest=sha256:ba"),
    ] {
        let contract = contract_with_receipt(12_345);
        let crossed_axis = bernini_adapter_receipt_axis(&crossed);
        let crossed_overlay = format!("{crossed_axis}+provider_video_mode:v2v");
        let crossed_request = bernini_inputs(Some(&crossed_overlay));
        assert!(
            !bernini_surface_is_exact(&crossed_request, Some(&contract)),
            "crossed receipt was accepted: {crossed}"
        );
    }
    assert!(!bernini_surface_is_exact(&exact, None));
}

fn r2v_conditioning() -> Vec<gen_core::Conditioning> {
    vec![gen_core::Conditioning::MultiReference {
        images: vec![
            gen_core::Image {
                width: 640,
                height: 360,
                pixels: vec![11; 640 * 360 * 3],
            },
            gen_core::Image {
                width: 360,
                height: 640,
                pixels: vec![29; 360 * 640 * 3],
            },
        ],
    }]
}

fn rv2v_conditioning() -> Vec<gen_core::Conditioning> {
    let mut conditioning = r2v_conditioning();
    let [gen_core::Conditioning::MultiReference { images }] = conditioning.as_mut_slice() else {
        unreachable!()
    };
    let images = std::mem::take(images);
    let frame = gen_core::Image {
        width: 848,
        height: 480,
        pixels: vec![7; 848 * 480 * 3],
    };
    vec![
        gen_core::Conditioning::VideoClip {
            frames: vec![frame; 45],
            frame_idx: 0,
            strength: 1.0,
        },
        gen_core::Conditioning::MultiReference { images },
    ]
}

fn mv2v_conditioning() -> Vec<gen_core::Conditioning> {
    let first = gen_core::Image {
        width: 848,
        height: 480,
        pixels: vec![7; 848 * 480 * 3],
    };
    let second = gen_core::Image {
        width: 848,
        height: 480,
        pixels: vec![13; 848 * 480 * 3],
    };
    [first, second]
        .into_iter()
        .map(|frame| gen_core::Conditioning::VideoClip {
            frames: vec![frame; 45],
            frame_idx: 0,
            strength: 1.0,
        })
        .collect()
}

#[test]
fn bernini_r2v_worker_receipts_bind_backend_specific_effective_shapes() {
    let conditioning = r2v_conditioning();
    let mlx = bernini_r2v_reference_receipt(VideoLane::Mlx, 848, 480, &conditioning).unwrap();
    assert_eq!(mlx, "bernini-r2v-references-v2:backend-mlx:source-preprocess-full-vae624-v1:count-2:0:native-640x360;vit-280x168;vae-624x352|1:native-360x640;vit-168x280;vae-352x624+bernini-r2v-request-seal-v1-cd11cf62ec83e85860e1790538062a88b39ae384d2956fd1dc54c0e45d6fa8f5");
    let candle = bernini_r2v_reference_receipt(VideoLane::Candle, 848, 480, &conditioning).unwrap();
    assert_eq!(candle, "bernini-r2v-references-v2:backend-candle:source-preprocess-full-vae624-v1:count-2:0:native-640x360;vit-280x168;vae-624x352|1:native-360x640;vit-168x280;vae-352x624+bernini-r2v-request-seal-v1-cd11cf62ec83e85860e1790538062a88b39ae384d2956fd1dc54c0e45d6fa8f5");

    let mut duplicate = r2v_conditioning();
    let [gen_core::Conditioning::MultiReference { images }] = duplicate.as_mut_slice() else {
        unreachable!()
    };
    images[1] = images[0].clone();
    assert!(
        bernini_r2v_reference_receipt(VideoLane::Mlx, 848, 480, &duplicate).is_ok(),
        "distinct public asset ids may legitimately resolve to identical pixels"
    );
}

#[test]
fn bernini_r2v_curve_identity_reuses_shapes_while_request_seal_binds_pixels() {
    let first = r2v_conditioning();
    let mut second = first.clone();
    let [gen_core::Conditioning::MultiReference { images }] = second.as_mut_slice() else {
        unreachable!()
    };
    images[0].pixels[0] ^= 1;

    let first_receipt = bernini_r2v_reference_receipt(VideoLane::Mlx, 848, 480, &first).unwrap();
    let second_receipt = bernini_r2v_reference_receipt(VideoLane::Mlx, 848, 480, &second).unwrap();
    assert_ne!(
        first_receipt, second_receipt,
        "the post-admission byte seal changes"
    );

    let first_overlay = format!("provider_video_mode:r2v+{first_receipt}");
    let second_overlay = format!("provider_video_mode:r2v+{second_receipt}");
    let first_curve = video_curve_overlay(Some(&first_overlay)).unwrap();
    let second_curve = video_curve_overlay(Some(&second_overlay)).unwrap();
    assert_eq!(
        first_curve, second_curve,
        "same ordered native/effective shapes must reuse one fitted curve"
    );
    assert!(!first_curve.contains("request-seal"));
}

#[test]
fn bernini_mv2v_curve_identity_excludes_only_the_request_seal() {
    let first = mv2v_conditioning();
    let mut changed_bytes = first.clone();
    let [gen_core::Conditioning::VideoClip { frames, .. }, ..] = changed_bytes.as_mut_slice()
    else {
        unreachable!()
    };
    frames[0].pixels[0] ^= 1;
    let mut reordered = first.clone();
    reordered.reverse();
    let mut different_surface = first.clone();
    different_surface.push(first[0].clone());

    let receipt = bernini_mv2v_clip_receipt(VideoLane::Mlx, 848, 480, &first).unwrap();
    let changed_bytes_receipt =
        bernini_mv2v_clip_receipt(VideoLane::Mlx, 848, 480, &changed_bytes).unwrap();
    let reordered_receipt =
        bernini_mv2v_clip_receipt(VideoLane::Mlx, 848, 480, &reordered).unwrap();
    let different_surface_receipt =
        bernini_mv2v_clip_receipt(VideoLane::Mlx, 848, 480, &different_surface).unwrap();
    assert_ne!(
        receipt, changed_bytes_receipt,
        "full receipt binds clip bytes"
    );
    assert_ne!(
        receipt, reordered_receipt,
        "full receipt binds ordered clips"
    );

    let curve = video_curve_overlay(Some(&format!("provider_video_mode:mv2v+{receipt}"))).unwrap();
    let changed_bytes_curve = video_curve_overlay(Some(&format!(
        "provider_video_mode:mv2v+{changed_bytes_receipt}"
    )))
    .unwrap();
    let reordered_curve = video_curve_overlay(Some(&format!(
        "provider_video_mode:mv2v+{reordered_receipt}"
    )))
    .unwrap();
    let different_surface_curve = video_curve_overlay(Some(&format!(
        "provider_video_mode:mv2v+{different_surface_receipt}"
    )))
    .unwrap();
    assert_eq!(
        curve, changed_bytes_curve,
        "request bytes are not a curve axis"
    );
    assert_eq!(
        curve, reordered_curve,
        "equal source surfaces reuse one curve"
    );
    assert_ne!(
        curve, different_surface_curve,
        "source count and source-ID schedule remain curve axes"
    );
    assert!(!curve.contains(BERNINI_MV2V_SEAL_DOMAIN));
}

#[test]
fn bernini_ads2v_receipt_binds_distinct_clip_roles_images_and_three_to_four_source_boundary() {
    let clip = |pixel| gen_core::Conditioning::VideoClip {
        frames: vec![
            gen_core::Image {
                width: 848,
                height: 480,
                pixels: vec![pixel; 848 * 480 * 3]
            };
            45
        ],
        frame_idx: 0,
        strength: 1.0,
    };
    let mut first = vec![
        clip(7),
        clip(13),
        gen_core::Conditioning::MultiReference {
            images: vec![gen_core::Image {
                width: 640,
                height: 360,
                pixels: vec![29; 640 * 360 * 3],
            }],
        },
    ];
    let receipt = bernini_ads2v_source_receipt(VideoLane::Mlx, 848, 480, &first).unwrap();
    assert!(receipt.contains("count-3:"));
    assert!(receipt.contains("source-ids-1,2,3"));
    assert!(
        receipt.contains("source-video:")
            && receipt.contains("reference-video:")
            && receipt.contains("image-1:")
    );
    let curve = video_curve_overlay(Some(&format!("provider_video_mode:ads2v+{receipt}"))).unwrap();
    assert!(!curve.contains(BERNINI_ADS2V_SEAL_DOMAIN));
    let mut swapped = first.clone();
    swapped.swap(0, 1);
    assert_ne!(
        receipt,
        bernini_ads2v_source_receipt(VideoLane::Mlx, 848, 480, &swapped).unwrap()
    );
    let gen_core::Conditioning::MultiReference { images } = &mut first[2] else {
        unreachable!()
    };
    images.push(gen_core::Image {
        width: 360,
        height: 640,
        pixels: vec![31; 360 * 640 * 3],
    });
    let four = bernini_ads2v_source_receipt(VideoLane::Candle, 848, 480, &first).unwrap();
    assert!(four.contains("count-4:") && four.contains("source-ids-1,1.666667,2.333333,3"));
}

#[test]
fn bernini_full_vae_shape_matches_providers_two_stage_bankers_rounding() {
    assert_eq!(bernini_full_vae_shape(24, 625), (32, 624));
}

#[test]
fn bernini_r2v_exact_surface_reaches_the_shared_selector_with_flattened_count() {
    let mut contract = fixture_contract(20, 4, &[MemoryStrategy::BoundedDecode]);
    contract.provider_id = "bernini".to_owned();
    let receipt =
        bernini_r2v_reference_receipt(VideoLane::Mlx, 848, 480, &r2v_conditioning()).unwrap();
    let overlay = format!("provider_video_mode:r2v+{receipt}");
    let generator = fixture_generator(Some(contract));
    for cache_state in [MemoryCacheState::Cold, MemoryCacheState::Warm] {
        let mut request = bernini_inputs(Some(&overlay));
        request.mode = "reference_to_video";
        request.reference_count = 2;
        request.reference_shape = "multi_image";
        request.runtime.as_mut().unwrap().cache_state = cache_state;
        assert!(bernini_surface_is_exact(
            &request,
            generator.memory_strategy_contract()
        ));

        let outcome = admit_video_generation_with_curves(&generator, request, None);
        assert!(
            outcome.context.is_some(),
            "shared selector context: {outcome:?}"
        );
        let context = outcome.context.unwrap();
        assert_eq!(context.mode.as_key(), "reference_to_video");
        assert_eq!(context.geometry.reference_count, 2);
        assert_eq!(context.overlay.as_deref(), Some(overlay.as_str()));
        assert_eq!(context.selection.strategy, MemoryStrategy::Resident);
        assert_eq!(context.cache_state, cache_state);
    }

    for (count, shape, mode) in [
        (1, "multi_image", "reference_to_video"),
        (2, "video", "reference_to_video"),
        (2, "multi_image", "video_to_video"),
    ] {
        let mut crossed = bernini_inputs(Some(&overlay));
        crossed.mode = mode;
        crossed.reference_count = count;
        crossed.reference_shape = shape;
        assert!(!bernini_surface_is_exact(
            &crossed,
            generator.memory_strategy_contract()
        ));
    }
}

#[test]
fn bernini_rv2v_seals_the_combined_source_tokens_and_distinguishes_clip_plus_image() {
    let contract = {
        let mut contract = fixture_contract(20, 4, &[MemoryStrategy::BoundedDecode]);
        contract.provider_id = "bernini".to_owned();
        contract
    };
    let conditioning = rv2v_conditioning();
    for (lane, packed_tokens, image_tokens) in [
        (VideoLane::Mlx, 12_012_u64, 858_u64),
        (VideoLane::Candle, 12_012_u64, 858_u64),
    ] {
        let receipt = bernini_r2v_reference_receipt(lane, 848, 480, &conditioning).unwrap();
        assert!(receipt.contains(&format!("count-2:packed-source-tokens-{packed_tokens}:")));
        assert!(receipt.contains("source-preprocess-full-vae624-v1"));
        assert!(receipt.contains("video-1:frames-45;native-848x480;vae-12x78x44;tokens-10296"));
        assert!(receipt.contains(&format!(";tokens-{image_tokens}")));

        let overlay = format!("provider_video_mode:rv2v+{receipt}");
        let exact = || {
            let mut request = bernini_inputs(Some(&overlay));
            request.lane = lane;
            request.mode = "reference_video_to_video";
            request.reference_count = 3;
            request.reference_shape = "video+multi_image";
            request
        };
        assert!(bernini_surface_is_exact(&exact(), Some(&contract)));

        let mut crossed = exact();
        crossed.reference_count = 2;
        assert!(!bernini_surface_is_exact(&crossed, Some(&contract)));
        crossed = exact();
        crossed.width = 1280;
        crossed.height = 720;
        assert!(!bernini_surface_is_exact(&crossed, Some(&contract)));
        crossed = exact();
        crossed.reference_shape = "multi_image";
        assert!(!bernini_surface_is_exact(&crossed, Some(&contract)));
        crossed = exact();
        crossed.mode = "reference_to_video";
        assert!(!bernini_surface_is_exact(&crossed, Some(&contract)));
        crossed = exact();
        let crossed_overlay = crossed.overlay.unwrap().replace(
            "source-preprocess-full-vae624-v1",
            "source-preprocess-renderer-output-v1",
        );
        crossed.overlay = Some(&crossed_overlay);
        assert!(
            !bernini_surface_is_exact(&crossed, Some(&contract)),
            "full Bernini must reject renderer preprocessing evidence"
        );
    }

    let r2v_receipt =
        bernini_r2v_reference_receipt(VideoLane::Mlx, 848, 480, &r2v_conditioning()).unwrap();
    assert!(!r2v_receipt.contains("video-1"));
    assert!(!r2v_receipt.contains("packed-source-tokens"));

    let receipt = bernini_r2v_reference_receipt(VideoLane::Mlx, 848, 480, &conditioning).unwrap();
    let overlay = format!("provider_video_mode:rv2v+{receipt}");
    let mut selector_contract = fixture_contract(20, 4, &[MemoryStrategy::BoundedDecode]);
    selector_contract.provider_id = "bernini".to_owned();
    let generator = fixture_generator(Some(selector_contract));
    for cache_state in [MemoryCacheState::Cold, MemoryCacheState::Warm] {
        let mut request = bernini_inputs(Some(&overlay));
        request.mode = "reference_video_to_video";
        request.reference_count = 3;
        request.reference_shape = "video+multi_image";
        request.runtime.as_mut().unwrap().cache_state = cache_state;
        let outcome = admit_video_generation_with_curves(&generator, request, None);
        assert!(outcome.refusal.is_none(), "{outcome:?}");
        let context = outcome.context.expect("exact RV2V selector context");
        assert_eq!(context.mode.as_key(), "reference_video_to_video");
        assert_eq!(context.geometry.reference_count, 3);
        assert_eq!(context.overlay.as_deref(), Some(overlay.as_str()));
        assert_eq!(context.selection.strategy, MemoryStrategy::Resident);
        assert_eq!(context.cache_state, cache_state);
    }
}

#[test]
fn a_selected_resident_rung_leaves_the_request_byte_identical() {
    let generator = fixture_generator(Some(fixture_contract(
        20,
        4,
        &[MemoryStrategy::StagedResidency],
    )));
    let outcome =
        admit_video_generation_with_curves(&generator, inputs(241, budget(128.0), 18 * GIB), None);
    assert!(
        outcome.memory.is_none(),
        "resident preserves provider defaults"
    );
    assert!(outcome.refusal.is_none());
    let context = outcome
        .context
        .expect("contract-backed Resident still carries the provider handshake");
    assert_eq!(context.selection.strategy, MemoryStrategy::Resident);
    assert_eq!(context.mode.as_key(), "text_to_video");
    assert_eq!(context.geometry.frames, 241);
    assert!(!context.has_phases);
}

#[test]
fn a_selected_optimized_rung_reaches_the_generation_request() {
    let generator = fixture_generator(Some(fixture_contract(
        20,
        4,
        &[MemoryStrategy::StagedResidency],
    )));
    // In the walk-down window: above the ADMITTED 34 GiB staged floor, below the admitted 38 GiB
    // resident floor (see `a_constrained_host_walks_down_the_ladder_instead_of_refusing`).
    let outcome = admit_video_generation_with_curves(
        &generator,
        inputs(241, budget(mlx_widened_gb(34, 0.5)), 18 * GIB),
        None,
    );
    let memory = outcome.memory.expect("staged residency was selected");
    assert!(memory.stage_residency, "{memory:?}");
    assert!(outcome.refusal.is_none());
}

#[test]
fn provider_profiles_make_bounded_decode_a_reachable_production_fallback() {
    let generator = fixture_generator(Some(fixture_contract(
        20,
        4,
        &[MemoryStrategy::BoundedDecode],
    )));
    // The conservative resident profile is 20 GiB of weights + 35 GiB of profiled activation =
    // 55 GiB, which cannot fit. The exact bounded carrier retains the generic 20 + 18 = 38 GiB
    // lower bound and fits a host 0.5 GiB above that floor's admitted ceiling. Without consuming
    // the selected profile, Resident would win first.
    //
    // The profiled peak's activation term is `55 - 20`, NOT the 18 GiB generic headroom: sc-22508
    // derives the term from the peak each candidate actually built.
    let host_gb = mlx_widened_gb(38, 0.5);
    assert!(
        host_gb < mlx_widened_floor_gb(55, 35, 0.0),
        "the window must exist"
    );
    let outcome = admit_video_generation_with_curves_and_profiles(
        &generator,
        inputs(241, budget(host_gb), 18 * GIB),
        None,
        tiered_decode_profile,
        no_video_encode_profile,
        false,
    );
    let memory = outcome
        .memory
        .expect("the provider-selected bounded decode carrier must reach the request");
    assert!(memory.tile_vae_decode, "{memory:?}");
    assert_eq!(memory.decode_tile_edge, Some(256));
    assert_eq!(memory.decode_overlap, Some(32));
    let context = outcome
        .context
        .expect("selected profile carries run context");
    assert_eq!(context.selection.strategy, MemoryStrategy::BoundedDecode);
    assert_eq!(context.predicted_peak_bytes, 38 * GIB);
    assert_eq!(
        context.evidence_revision,
        "video-provider-selected-decode-profile-v1"
    );
    assert!(outcome.refusal.is_none());
}

fn forty_gib_profile() -> VideoDecodeMemoryProfile {
    VideoDecodeMemoryProfile::new(40 * GIB, 0).expect("fixture encode profile")
}

/// A 40 GiB calibrated conditioning-encode working set for image/video-conditioned requests only.
fn conditioning_encode_profile(
    _lane: VideoLane,
    provider_id: &str,
    request: VideoEncodeRequest<'_>,
    geometry: VideoAdmissionGeometry,
    _selection: MemorySelection,
) -> Result<VideoEncodeProfile, String> {
    let answer = if request.mode != "text_to_video" && request.reference_count > 0 {
        ProviderEncodeAnswer::Profile(forty_gib_profile())
    } else {
        ProviderEncodeAnswer::EncodesNothing
    };
    classify_video_encode_profile(
        provider_id,
        request,
        geometry.estimate_frames(),
        answer,
        |_| None,
    )
}

/// A provider that publishes no calibrated encode cost, whose conservative VAE profile is 40 GiB.
fn uncalibrated_encode_profile(
    _lane: VideoLane,
    provider_id: &str,
    request: VideoEncodeRequest<'_>,
    geometry: VideoAdmissionGeometry,
    _selection: MemorySelection,
) -> Result<VideoEncodeProfile, String> {
    classify_video_encode_profile(
        provider_id,
        request,
        geometry.estimate_frames(),
        ProviderEncodeAnswer::Uncalibrated,
        |_| Some(forty_gib_profile()),
    )
}

/// A provider that publishes neither a calibrated encode cost nor a conservative VAE profile.
fn unprofiled_encode_profile(
    _lane: VideoLane,
    provider_id: &str,
    request: VideoEncodeRequest<'_>,
    geometry: VideoAdmissionGeometry,
    _selection: MemorySelection,
) -> Result<VideoEncodeProfile, String> {
    classify_video_encode_profile(
        provider_id,
        request,
        geometry.estimate_frames(),
        ProviderEncodeAnswer::Uncalibrated,
        |_| None,
    )
}

/// [`uncalibrated_encode_profile`] on every rung but bounded decode, where the encode has no
/// conservative profile: the selector must fail closed on that rung's error, not skip it.
fn bounded_unprofiled_encode_profile(
    lane: VideoLane,
    provider_id: &str,
    request: VideoEncodeRequest<'_>,
    geometry: VideoAdmissionGeometry,
    selection: MemorySelection,
) -> Result<VideoEncodeProfile, String> {
    if selection.strategy == MemoryStrategy::BoundedDecode {
        unprofiled_encode_profile(lane, provider_id, request, geometry, selection)
    } else {
        uncalibrated_encode_profile(lane, provider_id, request, geometry, selection)
    }
}

fn image_conditioned<'a>(mut request: VideoAdmissionInputs<'a>) -> VideoAdmissionInputs<'a> {
    request.mode = "image_to_video";
    request.reference_count = 1;
    request.reference_shape = "image";
    request
}

/// sc-20686 (epic E8): an image-conditioned request is admitted only with its VAE-encode working
/// set. The 20 GiB weights + 18 GiB generic floor (38 GiB) fits this host; weights + the 40 GiB
/// encode (60 GiB) does not, so the conditioned request is refused while the same T2V request, which
/// encodes nothing, is admitted.
#[test]
fn an_image_conditioned_request_is_admitted_with_its_encode_working_set() {
    with_empty_video_anchor_store(|| {
        let generator = fixture_generator(Some(fixture_contract(20, 4, &[])));
        let host_gb = mlx_widened_gb(38, 0.5);
        let admit = |request| {
            admit_video_generation_with_curves_and_profiles(
                &generator,
                request,
                None,
                no_video_decode_profile,
                conditioning_encode_profile,
                false,
            )
        };
        let text = admit(inputs(241, budget(host_gb), 18 * GIB));
        assert!(text.refusal.is_none(), "{:?}", text.refusal);
        let image = admit(image_conditioned(inputs(241, budget(host_gb), 18 * GIB)));
        let refusal = image
            .refusal
            .expect("the conditioning encode must be priced into admission");
        let widened = format!("needs about {:.1} GB", mlx_widened_floor_gb(60, 40, 0.0));
        assert!(refusal.contains(&widened), "{refusal}");

        // On a host that fits it, the encode is the binding phase and carries its own revision.
        let roomy = admit(image_conditioned(inputs(
            241,
            budget(mlx_widened_floor_gb(60, 40, 0.5)),
            18 * GIB,
        )));
        assert!(roomy.refusal.is_none(), "{:?}", roomy.refusal);
        let context = roomy.context.expect("contract-backed admission");
        assert_eq!(context.predicted_peak_bytes, 60 * GIB);
        assert_eq!(context.evidence_revision, ENCODE_PROFILE_EVIDENCE_REVISION);
    });
}

fn encode_request(mode: &str, reference_count: u32) -> VideoEncodeRequest<'_> {
    VideoEncodeRequest {
        mode,
        reference_count,
        native_conditioning_bound: false,
    }
}

fn selection_for(strategy: MemoryStrategy) -> MemorySelection {
    MemorySelection {
        strategy,
        parameters: Default::default(),
        tier: tier(),
    }
}

/// Classify one uncalibrated `(provider, request)` at 97 output frames and report the frames the
/// conservative profile was asked to price (`None` when it was never consulted).
fn classify_uncalibrated(
    provider_id: &str,
    request: VideoEncodeRequest<'_>,
    answer: ProviderEncodeAnswer,
    conservative: Option<VideoDecodeMemoryProfile>,
) -> (Result<VideoEncodeProfile, String>, Option<u32>) {
    let mut priced_frames = None;
    let classified = classify_video_encode_profile(provider_id, request, 97, answer, |frames| {
        priced_frames = Some(frames);
        conservative
    });
    (classified, priced_frames)
}

/// sc-20688: "encodes nothing" and "encoder not calibrated" are different answers. A calibrated
/// provider's profile or "nothing" is taken as is (the conservative profile is never consulted);
/// an uncalibrated request that encodes nothing is nothing; an uncalibrated encode stands in the
/// conservative profile, or fails closed without one.
#[test]
fn an_uncalibrated_encode_is_never_classified_as_encoding_nothing() {
    let profile = forty_gib_profile();
    use ProviderEncodeAnswer::{EncodesNothing, Profile, Uncalibrated};
    let still = encode_request("image_to_video", 1);
    assert_eq!(
        classify_uncalibrated("ltx_2_3", still, Profile(profile), None),
        (Ok(VideoEncodeProfile::Calibrated(profile)), None)
    );
    // A calibrated provider's own "nothing" stays nothing, even for a conditioning mode (Wan
    // answers nothing for an unlisted mode with no references) and with a profile on offer.
    for provider in ["wan2_2_ti2v_5b", "wan2_2_i2v_14b", "bernini"] {
        assert_eq!(
            classify_uncalibrated(
                provider,
                encode_request("extend_clip", 0),
                EncodesNothing,
                Some(profile)
            ),
            (Ok(VideoEncodeProfile::Nothing), None),
            "{provider}"
        );
    }
    // An uncalibrated text-to-video request encodes nothing.
    assert_eq!(
        classify_uncalibrated(
            "ltx_2_3",
            encode_request("text_to_video", 0),
            Uncalibrated,
            Some(profile)
        ),
        (Ok(VideoEncodeProfile::Nothing), None)
    );
    for request in [still, encode_request("extend_clip", 0)] {
        assert_eq!(
            classify_uncalibrated("ltx_2_3", request, Uncalibrated, Some(profile)).0,
            Ok(VideoEncodeProfile::UncalibratedConservative(profile)),
            "{request:?}"
        );
        let (refused, _) = classify_uncalibrated("ltx_2_3", request, Uncalibrated, None);
        assert!(
            refused.unwrap_err().contains("encodes conditioning"),
            "{request:?}"
        );
    }
}

/// sc-20688 round 3: an uncalibrated encode is priced at the frames its largest VAE-encode pass
/// covers, keyed on `(provider, mode)` as the pinned engines run it -- never on the carrier-shape
/// label. Each row is one row of [`uncalibrated_encode_pass`]'s table; F = 97 here.
#[test]
fn an_uncalibrated_encode_prices_the_frames_each_engine_encodes() {
    let profile = forty_gib_profile();
    const F: u32 = 97;
    let rows: &[(&str, &str, u32, u32)] = &[
        // LTX: each still is its own one-frame encode (1 per still, however many stills).
        ("ltx_2_3", "image_to_video", 1, 1),
        ("ltx_2_3_distilled", "image_to_video", 1, 1),
        ("ltx_2_5", "first_last_frame", 2, 1),
        ("ltx_2_5_distilled", "first_last_frame", 2, 1),
        // LTX IC-LoRA clips and the replace-person control clip are clip encodes.
        ("ltx_2_3", "extend_clip", 0, F),
        ("ltx_2_3_distilled", "video_bridge", 0, F),
        ("ltx_2_5_distilled", "replace_person", 1, F),
        // TI2V-5B encodes only stills (Reference / pinned Keyframes), one at a time.
        ("wan2_2_ti2v_5b", "image_to_video", 1, 1),
        ("wan2_2_ti2v_5b", "first_last_frame", 2, 1),
        ("wan2_2_ti2v_5b", "extend_clip", 2, 1),
        // I2V-14B encodes the full `[image, zeros…]` F-frame conditioning clip (shape "image").
        ("wan2_2_i2v_14b", "image_to_video", 1, F),
        // Non-LTX extend/bridge route to Wan-VACE, which encodes the F-frame ControlClip (shape
        // "keyframe"); replace-person likewise.
        ("wan_vace", "extend_clip", 0, F),
        ("wan_vace", "video_bridge", 0, F),
        ("wan_vace", "replace_person", 1, F),
        ("wan2_2_vace_fun_14b", "replace_person", 1, F),
        // Bernini: reference stills one at a time; every clip-carrying mode encodes F-frame clips,
        // ads2v's source and reference clips included (shape "ads2v").
        ("bernini", "reference_to_video", 3, 1),
        ("bernini_renderer", "reference_to_video", 3, 1),
        ("bernini", "video_to_video", 1, F),
        ("bernini", "reference_video_to_video", 2, F),
        ("bernini", "multi_video_to_video", 3, F),
        ("bernini", "ads2v", 3, F),
        ("bernini_renderer", "ads2v", 3, F),
        // SCAIL-2 encodes the driving clip.
        ("scail2_14b", "animate_character", 1, F),
        ("scail2_14b", "replace_person", 1, F),
        ("svd_xt", "image_to_video", 1, 1),
    ];
    for &(provider, mode, references, frames) in rows {
        assert_eq!(
            classify_uncalibrated(
                provider,
                encode_request(mode, references),
                ProviderEncodeAnswer::Uncalibrated,
                Some(profile)
            ),
            (
                Ok(VideoEncodeProfile::UncalibratedConservative(profile)),
                Some(frames)
            ),
            "{provider} {mode}"
        );
    }
}

/// sc-20688 round 3: a `(provider, mode)` the table does not name is priced as the full clip,
/// never as one still -- including a known provider on a mode its table rows do not cover.
#[test]
fn an_unknown_provider_or_mode_prices_the_full_clip() {
    let profile = forty_gib_profile();
    for (provider, mode) in [
        ("future_provider", "image_to_video"),
        ("future_provider", "future_mode"),
        ("mochi_1", "image_to_video"),
        ("minimax_h3", "reference_to_video"),
        ("wan2_2_t2v_14b", "image_to_video"),
        ("ltx_2_3", "future_mode"),
        ("bernini", "future_mode"),
        ("svd_xt", "future_mode"),
    ] {
        assert_eq!(
            classify_uncalibrated(
                provider,
                encode_request(mode, 1),
                ProviderEncodeAnswer::Uncalibrated,
                Some(profile)
            )
            .1,
            Some(97),
            "{provider} {mode}"
        );
    }
}

/// sc-20688 round 3, through the selector: bounded decode tiles the decode, never the conditioning
/// encode, so a bounded-decode candidate is priced with the uncalibrated encode exactly like the
/// resident one. The bounded carrier's own 38 GiB floor would fit this host; weights + the 40 GiB
/// encode (60 GiB) does not, so the conditioned request is refused rather than admitted on the
/// bounded rung at weights + headroom. Without any conservative profile the bounded rung fails
/// closed instead of going unpriced.
#[test]
fn a_bounded_decode_rung_prices_an_uncalibrated_encode_or_refuses() {
    with_empty_video_anchor_store(|| {
        let generator = fixture_generator(Some(fixture_contract(
            20,
            4,
            &[MemoryStrategy::BoundedDecode],
        )));
        let host_gb = mlx_widened_gb(38, 0.5);
        let admit = |request, encode: VideoEncodeProfileResolver| {
            admit_video_generation_with_curves_and_profiles(
                &generator,
                request,
                None,
                tiered_decode_profile,
                encode,
                false,
            )
        };
        // The same text-to-video request is admitted on the bounded rung: the window exists.
        let text = admit(
            inputs(241, budget(host_gb), 18 * GIB),
            uncalibrated_encode_profile,
        );
        let context = text.context.expect("text-to-video is admitted");
        assert_eq!(context.selection.strategy, MemoryStrategy::BoundedDecode);

        let image = admit(
            image_conditioned(inputs(241, budget(host_gb), 18 * GIB)),
            uncalibrated_encode_profile,
        );
        let refusal = image
            .refusal
            .expect("a bounded rung must not admit an uncalibrated encode at weights + headroom");
        let widened = format!("needs about {:.1} GB", mlx_widened_floor_gb(60, 40, 0.0));
        assert!(refusal.contains(&widened), "{refusal}");
        assert!(image.memory.is_none());

        let roomy = admit(
            image_conditioned(inputs(
                241,
                budget(mlx_widened_floor_gb(60, 40, 0.5)),
                18 * GIB,
            )),
            uncalibrated_encode_profile,
        );
        let context = roomy.context.expect("the encode fits a roomy host");
        assert_eq!(context.predicted_peak_bytes, 60 * GIB);
        assert_eq!(
            context.evidence_revision,
            UNCALIBRATED_ENCODE_PROFILE_EVIDENCE_REVISION
        );

        let unprofiled = admit(
            image_conditioned(inputs(241, budget(host_gb), 18 * GIB)),
            unprofiled_encode_profile,
        );
        let refusal = unprofiled
            .refusal
            .expect("a bounded rung fails closed on an unpriceable encode");
        assert!(refusal.contains("encodes conditioning"), "{refusal}");
        assert!(unprofiled.memory.is_none());
        assert!(unprofiled.context.is_none());

        // Only the bounded rung is unpriceable here; the resident rung (60 GiB) does not fit, so a
        // selector that skipped the bounded rung's error would admit it at 38 GiB.
        let bounded_unprofiled = admit(
            image_conditioned(inputs(241, budget(host_gb), 18 * GIB)),
            bounded_unprofiled_encode_profile,
        );
        let refusal = bounded_unprofiled
            .refusal
            .expect("an unpriceable encode on the bounded rung fails closed");
        assert!(refusal.contains("encodes conditioning"), "{refusal}");
        assert!(bounded_unprofiled.memory.is_none());
    });
}

/// sc-20688: an image-conditioned request on a provider with no calibrated encode cost (LTX on
/// MLX) is priced at its conservative profile -- refused where that does not fit, admitted on the
/// uncalibrated revision where it binds -- and fails closed when there is no profile at all. The
/// same T2V request, which encodes nothing, is untouched.
#[test]
fn an_uncalibrated_conditioning_encode_is_priced_conservatively_or_refused() {
    with_empty_video_anchor_store(|| {
        let generator = fixture_generator(Some(fixture_contract(20, 4, &[])));
        let host_gb = mlx_widened_gb(38, 0.5);
        let admit = |request, encode: VideoEncodeProfileResolver| {
            admit_video_generation_with_curves_and_profiles(
                &generator,
                request,
                None,
                no_video_decode_profile,
                encode,
                false,
            )
        };
        for encode in [
            uncalibrated_encode_profile as VideoEncodeProfileResolver,
            unprofiled_encode_profile,
        ] {
            let text = admit(inputs(241, budget(host_gb), 18 * GIB), encode);
            assert!(text.refusal.is_none(), "{:?}", text.refusal);
        }
        let image = admit(
            image_conditioned(inputs(241, budget(host_gb), 18 * GIB)),
            uncalibrated_encode_profile,
        );
        let refusal = image
            .refusal
            .expect("an uncalibrated conditioning encode must not be admitted free");
        let widened = format!("needs about {:.1} GB", mlx_widened_floor_gb(60, 40, 0.0));
        assert!(refusal.contains(&widened), "{refusal}");

        let roomy = admit(
            image_conditioned(inputs(
                241,
                budget(mlx_widened_floor_gb(60, 40, 0.5)),
                18 * GIB,
            )),
            uncalibrated_encode_profile,
        );
        assert!(roomy.refusal.is_none(), "{:?}", roomy.refusal);
        let context = roomy.context.expect("contract-backed admission");
        assert_eq!(context.predicted_peak_bytes, 60 * GIB);
        assert_eq!(
            context.evidence_revision,
            UNCALIBRATED_ENCODE_PROFILE_EVIDENCE_REVISION
        );

        let unprofiled = admit(
            image_conditioned(inputs(
                241,
                budget(mlx_widened_floor_gb(60, 40, 0.5)),
                18 * GIB,
            )),
            unprofiled_encode_profile,
        );
        let refusal = unprofiled
            .refusal
            .expect("an unpriceable conditioning encode fails closed");
        assert!(refusal.contains("encodes conditioning"), "{refusal}");
        assert!(unprofiled.memory.is_none());
        assert!(unprofiled.context.is_none());
    });
}

/// sc-20688: the MLX Wan planner honours `WAN_VAE_BUDGET_GIB` before its free-memory probe, so a
/// budgeted decode is priced at the larger of the applied limit and the free bytes whose safe
/// budget is the override; an invalid override leaves the limit in charge, exactly as the planner
/// ignores it.
#[test]
fn the_wan_decode_is_priced_at_the_larger_of_the_limit_and_the_budget_override() {
    let limit = 72 * GIB;
    assert_eq!(wan_decode_pricing_free_bytes(None, Some("100")), None);
    assert_eq!(
        wan_decode_pricing_free_bytes(Some(limit), None),
        Some(limit)
    );
    for ignored in ["", "abc", "0", "-4", "NaN"] {
        assert_eq!(
            wan_decode_pricing_free_bytes(Some(limit), Some(ignored)),
            Some(limit),
            "{ignored:?}"
        );
    }
    // A smaller override never lowers the price below the limit's plan.
    assert_eq!(
        wan_decode_pricing_free_bytes(Some(limit), Some("8")),
        Some(limit)
    );
    // 85 GiB is the safe budget of 100 GiB free.
    assert_eq!(
        wan_decode_pricing_free_bytes(Some(limit), Some(" 85 ")),
        Some(100 * GIB)
    );
    assert_eq!(
        wan_decode_pricing_free_bytes(Some(limit), Some("inf")),
        Some(u64::MAX)
    );
}

/// sc-20688: with a `WAN_VAE_BUDGET_GIB` override above what the applied limit plans, admission
/// prices the decode the planner makes at the override -- the single pass -- not the tile the
/// limit alone would plan.
#[cfg(target_os = "macos")]
#[test]
fn an_operator_wan_budget_override_is_priced_at_its_own_decision() {
    let geometry = VideoAdmissionGeometry {
        width: 768,
        height: 512,
        frames: 33,
        decode_pass_frames: 33,
        batch: 1,
        decode_pass: VideoDecodePass::SinglePass,
        role: VideoGeometryRole::Requested,
    };
    let resident = MemorySelection {
        strategy: MemoryStrategy::Resident,
        parameters: Default::default(),
        tier: tier(),
    };
    let limit = 72 * GIB;
    let price = |budget_override| {
        video_decode_profile_at_mlx_limit(
            VideoLane::Mlx,
            "wan2_2_t2v_14b",
            geometry,
            resident,
            wan_decode_pricing_free_bytes(Some(limit), budget_override),
        )
        .expect("profile lookup succeeds")
        .expect("MLX Wan publishes a decode profile")
        .profile
        .working_set_bytes()
    };
    let single_pass = crate::inference_runtime::mlx::conservative_video_decode_memory_profile(
        "wan2_2_t2v_14b",
        768,
        512,
        33,
    )
    .expect("conservative single pass")
    .working_set_bytes();
    let tiled = price(None);
    assert!(tiled < single_pass, "the limit alone plans a tile");
    assert_eq!(price(Some("8")), tiled);
    // An override the single pass fits runs the single pass, so admission prices it.
    assert_eq!(price(Some("400")), single_pass);
}

#[test]
fn provider_profile_refusal_is_not_suppressed_by_the_smaller_generic_floor() {
    with_empty_video_anchor_store(|| {
        let generator = fixture_generator(Some(fixture_contract(20, 4, &[])));
        // The historical generic floor (38 GiB) fits this host, but the provider-owned resident
        // profile (55 GiB) does not. Refusal suppression must compare the exact profiled candidate,
        // not reconstruct the smaller generic floor after the selector returns.
        let outcome = admit_video_generation_with_curves_and_profiles(
            &generator,
            inputs(241, budget(39.0), 18 * GIB),
            None,
            tiered_decode_profile,
            no_video_encode_profile,
            false,
        );
        let refusal = outcome
            .refusal
            .expect("a provider profile that does not fit is a real refusal");
        // The reported need is the 55 GiB profiled peak plus the allowance on ITS activation term —
        // `55 - 20` GiB of profiled activation over 20 GiB of counted weights, not the 18 GiB generic
        // headroom — exactly as the selector admits it. A production term derived from the generic
        // headroom instead would under-report this by 17% of 17 GiB and reds here.
        let widened_profile = format!("needs about {:.1} GB", mlx_widened_floor_gb(55, 35, 0.0));
        assert!(refusal.contains(&widened_profile), "{refusal}");
        assert!(outcome.memory.is_none());
        assert!(outcome.context.is_none());
    });
}

#[test]
fn provider_profile_composition_and_warm_residency_are_each_accounted_once() {
    let mut contract = fixture_contract(20, 4, &[]);
    contract.asset_facts.transformer_bytes = 12 * GIB;
    contract.asset_facts.decoder_bytes = 4 * GIB;
    let generator = fixture_generator(Some(contract));
    // The host: 20 GiB already committed, plus the ADMITTED 6 GiB incremental floor. After the
    // 20 GiB warm credit the counted-weights term is zero, so the whole 6 GiB residual is the
    // floor's activation slice and carries the full allocator-envelope allowance — computed from
    // the same helper production charges it with, so an allowance re-derivation moves this window
    // instead of silently flipping the verdict (epic 22505 feature-end fix round).
    let total_gb =
        20.0 + crate::memory_strategy::peak_bytes_to_gb(
            crate::memory_strategy::floor_admitted_peak_bytes(
                gen_core::MemoryBackend::Mlx,
                6 * GIB,
                Some(6 * GIB),
            ),
        ) + 0.5;
    let total_bytes = (total_gb * GIB as f64) as u64;
    let mut request = inputs(241, budget(total_gb), 0);
    request.runtime = Some(VideoRuntimeMemoryState {
        budget: MemoryBudget {
            total_bytes,
            committed_bytes: 20 * GIB,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        cache_state: MemoryCacheState::Warm,
        load_policy: OffloadPolicy::Resident,
        provider_resident_bytes: 20 * GIB,
    });

    let outcome = admit_video_generation_with_curves_and_profiles(
        &generator,
        request,
        None,
        decoder_substitution_profile,
        no_video_encode_profile,
        false,
    );
    let context = outcome.context.expect("the 6 GiB incremental peak fits");
    // 20 GiB contract composition + (10 GiB decode profile - 4 GiB decoder already included)
    // = 26 GiB absolute peak. The post-load snapshot then credits the provider's 20 GiB exactly
    // once, leaving 6 GiB of incremental demand.
    assert_eq!(context.predicted_peak_bytes, 6 * GIB);
    assert_eq!(context.budget.committed_bytes, 20 * GIB);
    assert_eq!(
        context.evidence_revision,
        "video-provider-conservative-decode-profile-v1"
    );
    assert!(outcome.memory.is_none());
    assert!(outcome.refusal.is_none());
}

#[cfg(target_os = "macos")]
#[test]
fn packaged_mlx_wan_profiles_expose_conservative_and_selected_sources() {
    let geometry = VideoAdmissionGeometry {
        width: 480,
        height: 480,
        frames: 1,
        decode_pass_frames: 1,
        batch: 1,
        decode_pass: VideoDecodePass::SinglePass,
        role: VideoGeometryRole::Requested,
    };
    let resident = packaged_video_decode_profile(
        VideoLane::Mlx,
        "wan2_2_ti2v_5b",
        geometry,
        MemorySelection {
            strategy: MemoryStrategy::Resident,
            parameters: Default::default(),
            tier: tier(),
        },
    )
    .expect("conservative profile lookup succeeds")
    .expect("MLX Wan publishes a conservative decode profile");
    assert_eq!(
        resident.evidence_revision,
        "video-provider-conservative-decode-profile-v1"
    );

    let selected = packaged_video_decode_profile(
        VideoLane::Mlx,
        "wan2_2_ti2v_5b",
        geometry,
        MemorySelection {
            strategy: MemoryStrategy::BoundedDecode,
            parameters: gen_core::MemoryStrategyParameters {
                decode_tile_edge: Some(448),
                decode_overlap: Some(64),
                ..Default::default()
            },
            tier: tier(),
        },
    )
    .expect("selected profile lookup succeeds")
    .expect("MLX Wan publishes the exact bounded-decode carrier profile");
    assert_eq!(
        selected.evidence_revision,
        "video-provider-selected-decode-profile-v1"
    );
    assert!(
        selected.profile.working_set_bytes() <= resident.profile.working_set_bytes(),
        "the selected bounded carrier must not exceed the conservative single-pass profile"
    );
}

/// sc-20686 (E8): a candidate the provider decodes with its budget-planned automatic tiling is
/// priced at the planner's decision for the worker's applied MLX limit, not the single pass it would
/// tile away from; without an applied limit it keeps the conservative single pass.
#[cfg(target_os = "macos")]
#[test]
fn mlx_wan_decode_is_priced_at_the_planner_decision_for_the_applied_limit() {
    let geometry = VideoAdmissionGeometry {
        width: 768,
        height: 512,
        frames: 33,
        decode_pass_frames: 33,
        batch: 1,
        decode_pass: VideoDecodePass::SinglePass,
        role: VideoGeometryRole::Requested,
    };
    let resident = MemorySelection {
        strategy: MemoryStrategy::Resident,
        parameters: Default::default(),
        tier: tier(),
    };
    let profile = |limit| {
        video_decode_profile_at_mlx_limit(
            VideoLane::Mlx,
            "wan2_2_t2v_14b",
            geometry,
            resident,
            limit,
        )
        .expect("profile lookup succeeds")
        .expect("MLX Wan publishes a decode profile")
    };
    let conservative = profile(None);
    assert_eq!(
        conservative.evidence_revision,
        "video-provider-conservative-decode-profile-v1"
    );
    let single_pass = conservative.profile.working_set_bytes();
    // A 72 GiB applied limit leaves the z16 planner a ~61 GiB safe budget: it tiles, and the
    // admission prices that tile -- exactly the provider's own budgeted profile.
    let limit = 72 * GIB;
    let budgeted = profile(Some(limit));
    assert_eq!(
        budgeted.evidence_revision,
        "video-provider-budgeted-decode-profile-v1"
    );
    let (expected, decision) = crate::inference_runtime::mlx::budgeted_video_decode_memory_profile(
        "wan2_2_t2v_14b",
        768,
        512,
        33,
        limit,
    )
    .expect("Wan plans its decode from a budget");
    assert_eq!(decision, "tiled");
    assert_eq!(
        budgeted.profile.working_set_bytes(),
        expected.working_set_bytes()
    );
    assert!(budgeted.profile.working_set_bytes() < single_pass);
    // A limit the single pass fits prices the single pass; the selected carrier is untouched.
    assert_eq!(
        profile(Some(512 * GIB)).profile.working_set_bytes(),
        single_pass
    );
    // The selected z48 carrier is checked against this machine's live safe budget, so it uses the
    // small geometry every host fits (as the packaged-profiles test does); the 768x512x33 carrier
    // needs ~21 GB even at the smallest tile and fails closed on a small CI runner.
    let small = VideoAdmissionGeometry {
        width: 480,
        height: 480,
        frames: 1,
        decode_pass_frames: 1,
        ..geometry
    };
    let selected = video_decode_profile_at_mlx_limit(
        VideoLane::Mlx,
        "wan2_2_ti2v_5b",
        small,
        MemorySelection {
            strategy: MemoryStrategy::BoundedDecode,
            parameters: gen_core::MemoryStrategyParameters {
                decode_tile_edge: Some(448),
                decode_overlap: Some(64),
                ..Default::default()
            },
            tier: tier(),
        },
        Some(limit),
    )
    .expect("selected profile lookup succeeds")
    .expect("MLX Wan publishes the exact bounded-decode carrier profile");
    assert_eq!(
        selected.evidence_revision,
        "video-provider-selected-decode-profile-v1"
    );
}

#[test]
fn a_curve_cannot_be_relabelled_to_manufacture_bounded_decode_parameters() {
    with_empty_video_anchor_store(|| {
        let contract = fixture_contract(
            60,
            20,
            &[
                MemoryStrategy::StagedResidency,
                MemoryStrategy::BoundedDecode,
            ],
        );
        let generator = fixture_generator(Some(contract));
        let mut curves = fixture_curve_bundle();
        curves.curves[0].rung = StrategyRung::BoundedDecode;
        // A 40 GiB host with this fixture's 18 GiB activation headroom: the honest staged fallback is
        // 40 weights + 18 headroom and the resident one 60 + 18, so no rung fits and the only way to
        // "admit" would be to mint bounded-decode knobs from the relabelled staged curve.
        let request = inputs(121, budget(40.0), FIXTURE_HEADROOM_GIB * GIB);

        let outcome = admit_video_generation_with_curves(&generator, request, Some(&curves));
        assert!(
            outcome.memory.is_none(),
            "relabeling staged source records as bounded-decode evidence must not mint provider knobs"
        );
        assert!(
            outcome.context.is_none(),
            "the source-selector mismatch must fail closed before a lifecycle context is built"
        );
        assert!(
            outcome.refusal.is_some(),
            "the honest 60 GiB fallback cannot fit this 40 GiB fixture"
        );
    });
}

#[test]
fn unsupported_video_surfaces_fail_open_before_contract_selection() {
    let generator = fixture_generator(Some(fixture_contract(
        20,
        4,
        &[MemoryStrategy::StagedResidency],
    )));
    let assert_open = |label: &str, request| {
        assert_eq!(
            admit_video_generation(&generator, request),
            VideoAdmissionOutcome::default(),
            "{label} must preserve legacy direct generation"
        );
    };

    let mut request = inputs(121, budget(128.0), 18 * GIB);
    request.mode = "image_to_video";
    request.reference_count = 1;
    assert_open("I2V", request);

    let mut request = inputs(121, budget(128.0), 18 * GIB);
    request.overlay = Some("enhancer");
    assert_open("enhancer", request);

    let mut request = inputs(121, budget(128.0), 18 * GIB);
    request.fps = 30;
    request.overlay = Some("provider_video_mode:no_audio");
    assert_open("provider no-audio mode", request);

    for fps in [0, 1, 23, 31, 60] {
        let mut request = inputs(121, budget(128.0), 18 * GIB);
        request.fps = fps;
        assert_open("out-of-envelope FPS", request);
    }

    let mut request = inputs(121, budget(128.0), 18 * GIB);
    request.runtime = None;
    assert_open("missing canonical post-load budget", request);
}

/// Crossed identity and an out-of-envelope FPS still refuse. A MOVED CLOSURE DOES NOT (sc-22738):
/// the request cannot state a closure any more, and a curve fitted under one the ledger has moved
/// past is still authoritative — asserted at the end of this test, where the old "stale closure ⇒
/// abstain" row used to sit in the sweep.
#[test]
fn request_scoped_selection_refuses_crossed_identity_and_out_of_envelope_evidence_but_not_a_moved_closure(
) {
    let generator = fixture_generator(Some(fixture_contract(
        20,
        4,
        &[MemoryStrategy::StagedResidency],
    )));
    let curves = fixture_curve_bundle();
    let admitted = |request| {
        admit_video_generation_with_curves_and_profiles(
            &generator,
            request,
            Some(&curves),
            no_video_decode_profile,
            no_video_encode_profile,
            true,
        )
    };
    let mut exact = inputs(121, budget(128.0), 18 * GIB);
    exact.fps = 30;
    assert!(
        admitted(exact).context.is_some(),
        "exact sealed cell is selectable"
    );

    let mut crossed_family = inputs(121, budget(128.0), 18 * GIB);
    crossed_family.fps = 30;
    crossed_family.model_family = "ltx-alias";

    let mut crossed_route = inputs(121, budget(128.0), 18 * GIB);
    crossed_route.fps = 30;
    crossed_route.route = "ltx_2_3_alias";

    let mut crossed_mode = inputs(121, budget(128.0), 18 * GIB);
    crossed_mode.fps = 30;
    crossed_mode.mode = "image_to_video";
    crossed_mode.reference_count = 1;
    crossed_mode.reference_shape = "image";

    let mut outside_fps = inputs(121, budget(128.0), 18 * GIB);
    outside_fps.fps = 24;

    for (label, request) in [
        ("crossed family", crossed_family),
        ("crossed route", crossed_route),
        ("crossed mode/reference", crossed_mode),
        ("out-of-envelope FPS", outside_fps),
    ] {
        assert_eq!(
            admitted(request),
            VideoAdmissionOutcome::default(),
            "{label} must not borrow a different request-scoped curve"
        );
    }

    // sc-22738 (Michael's standing rule): the request can no longer even STATE a closure, and a
    // curve whose own `closure_digest` has moved past the ledger is still authoritative. The
    // "stale closure => abstain" row that used to sit in the sweep above is inverted here.
    //
    // Asserted on the PACKAGED bundle, not a doctored one: `evaluate` re-runs
    // `validate_video_memory_curve_bundle_ref`, which handshakes a curve's `closure_digest`
    // against its own source records, so overwriting the field would abstain for a reason that
    // has nothing to do with currency. The packaged fixture is already fitted under a closure the
    // ledger has moved past — the exact condition under test — and the `exact` request at the top
    // of this test already proved it selects.
    //
    // MUTATION: re-adding a closure conjunct to `VideoMemoryCurveBundle::evaluate` reds this.
    let fixture_closure = curves.curves[0].closure_digest.clone();
    let live_closure =
        sceneworks_core::memory_calibration::packaged_closure_digest("mlx", "ltx_2_3");
    if live_closure.as_deref() == Some(fixture_closure.as_str()) {
        eprintln!(
            "note: the packaged ltx_2_3:mlx curve is currently fitted at the live ledger closure, \
             so this assertion cannot distinguish a currency conjunct from none"
        );
    }
    // The staged-rung window the neighbouring fitted-curve tests use: at 128 GiB the resident
    // floor already fits and the floor label would win regardless of the curve, which would make
    // this assertion vacuous.
    let mut moved_closure_request = inputs(121, budget(mlx_widened_gb(38, -1.0)), 18 * GIB);
    moved_closure_request.fps = 30;
    let outcome = admitted(moved_closure_request);
    let context = outcome
        .context
        .expect("a curve fitted under a moved loader closure must still carry the selection");
    assert!(
        context.evidence_revision.contains("single_pass"),
        "the selection must come from the fitted curve, not the floor: {}",
        context.evidence_revision
    );
}

#[test]
fn evidence_preflight_needs_no_runtime_and_skips_unsupported_requests() {
    let generator = fixture_generator(Some(fixture_contract(
        20,
        4,
        &[MemoryStrategy::StagedResidency],
    )));
    let mut exact = inputs(121, None, 18 * GIB);
    exact.fps = 30;
    assert!(packaged_video_evidence_covers_request(&generator, &exact));

    exact.overlay = Some("provider_video_mode:no_audio");
    assert!(
        !packaged_video_evidence_covers_request(&generator, &exact),
        "no-audio must be rejected before a live runtime probe until separately evidenced"
    );

    exact.overlay = None;
    exact.mode = "image_to_video";
    exact.reference_count = 1;
    exact.reference_shape = "image";
    assert!(
        !packaged_video_evidence_covers_request(&generator, &exact),
        "unsupported requests must be rejected before a live runtime probe"
    );
}

#[test]
fn provider_residency_is_credited_once_and_unrelated_memory_stays_charged() {
    let generator = fixture_generator(Some(fixture_contract(
        20,
        4,
        &[MemoryStrategy::StagedResidency],
    )));
    // Deliberately grow then shrink the unrelated portion across warm requests. A historical
    // pre-load baseline would turn the 27 -> 2 transition into bogus provider credit; the retained
    // cold-load delta must leave the incremental request prediction invariant in both directions.
    for unrelated_gib in [7, 27, 2, 19] {
        let mut request = inputs(241, budget(128.0), 18 * GIB);
        request.runtime = Some(VideoRuntimeMemoryState {
            budget: MemoryBudget {
                total_bytes: 128 * GIB,
                committed_bytes: (20 + unrelated_gib) * GIB,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            cache_state: MemoryCacheState::Warm,
            load_policy: OffloadPolicy::Resident,
            provider_resident_bytes: 20 * GIB,
        });

        let outcome = admit_video_generation_with_curves(&generator, request, None);
        let context = outcome.context.expect("resident selection carries context");
        // The provider's cold-load delta stays fixed while unrelated live pressure shrinks and
        // grows. Incremental demand remains 18 GiB; the live committed budget does not.
        assert_eq!(context.predicted_peak_bytes, 18 * GIB);
        assert_eq!(context.budget.committed_bytes, (20 + unrelated_gib) * GIB);
        assert_eq!(context.cache_state, MemoryCacheState::Warm);
        assert_eq!(context.geometry.frames, 241);
        assert!(
            outcome.memory.is_none(),
            "Resident preserves provider defaults"
        );
    }
}

#[test]
fn resident_attribution_above_a_modeled_rung_fails_closed() {
    let generator = fixture_generator(Some(fixture_contract(
        60,
        20,
        &[MemoryStrategy::StagedResidency],
    )));
    let curves = fixture_curve_bundle();
    let mut request = inputs(121, budget(79.0), 18 * GIB);
    request.runtime = Some(VideoRuntimeMemoryState {
        budget: MemoryBudget {
            total_bytes: 79 * GIB,
            committed_bytes: 60 * GIB,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        cache_state: MemoryCacheState::Warm,
        load_policy: OffloadPolicy::Resident,
        provider_resident_bytes: 60 * GIB,
    });

    let outcome = admit_video_generation_with_curves(&generator, request, Some(&curves));
    let refusal = outcome
        .refusal
        .expect("60 GiB attribution cannot be subtracted from a ~34 GiB fitted peak");
    assert!(refusal.contains("exceeds modeled total peak"), "{refusal}");
    assert!(outcome.memory.is_none());
    assert!(outcome.context.is_none());
}

/// A request above the single-pass cap grades the **cap geometry too**, through the real selector.
///
/// This fixture deliberately presents no current curve (the sentinel closure cannot match the
/// packaged one), so it pins the established fallback behavior: both geometries are graded and use
/// the identical weights-plus-headroom floor. `the_single_pass_cap_geometry_can_bind_the_graded_set`
/// separately proves the fitted path at the cap with an explicitly synthetic test-only envelope.
#[test]
fn a_request_above_the_cap_grades_the_cap_geometry_through_the_real_selector() {
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let mut selector = LadderVideoSelector::new(
        VideoRequestIdentity {
            model_id: "ltx_2_3",
            model_family: "ltx-video",
            route: "ltx_2_3",
            mode: "text_to_video",
            reference_count: 0,
            reference_shape: "none",
            fps: 30,
            overlay: None,
            lane: VideoLane::Mlx,
            tier: tier(),
            transformer_variant: Some(Ltx25TransformerVariant::Distilled),
            decoder: Some(Ltx25Decoder::Conv),
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        },
        &contract,
        // In the staged-not-resident window: above the widened 34 GiB staged floor, below the
        // widened 38 GiB resident floor, so both graded geometries land on the same staged rung.
        budget(mlx_widened_gb(34, 0.5)),
        18 * GIB,
        0,
    );
    // f305 at 1280x704 is past LTX's 297-frame single-pass cap, so both geometries are graded.
    let verdict = video_admission(
        "ltx_2_3",
        VideoLane::Mlx,
        1280,
        704,
        305,
        None,
        &mut selector,
    );
    assert!(
        matches!(verdict, VideoAdmission::Admitted { .. }),
        "{verdict:?}"
    );
    assert_eq!(selector.selections.len(), 2, "{:?}", selector.selections);
    assert_eq!(selector.selections[0].binding_geometry.frames, 305);
    assert_eq!(
        selector.selections[0].binding_geometry.role,
        VideoGeometryRole::Requested
    );
    assert_eq!(selector.selections[1].binding_geometry.frames, 305);
    assert_eq!(
        selector.selections[1].binding_geometry.decode_pass_frames,
        297
    );
    assert_eq!(
        selector.selections[1].binding_geometry.estimate_frames(),
        297
    );
    assert_eq!(
        selector.selections[1].binding_geometry.role,
        VideoGeometryRole::SinglePassDecodeCap
    );

    // No current curve means both retain the exact historical floor decision.
    assert_eq!(
        selector.selections[0].selection.strategy, selector.selections[1].selection.strategy,
        "the no-current-curve path must retain its phase-uniform floor"
    );
}

/// The non-regression guard: inside the estimate-margin band the ladder still selects, but it must
/// NOT manufacture a refusal the pre-existing load gate would not have made.
#[test]
fn a_refusal_inside_the_estimate_margin_band_is_suppressed() {
    // Inject a 45 GiB `ltx_2_3:mlx:q8` minimum above the 39 GiB margin-band test budget so the
    // suppressed margin-band refusal is genuinely below minimum (and emits the Run-phase warning)
    // instead of being admitted by the real 35.6 GiB SW-F398 anchor.
    let mut store = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .expect("packaged anchor store")
        .clone();
    let mut high_anchor = store
        .anchors
        .iter()
        .find(|a| a.geometry.frames > 1)
        .expect("video anchor template")
        .clone();
    high_anchor.id = "ltx_2_3:mlx:q8:base:base:margin-band-test:imc-01".to_owned();
    high_anchor.model_quant_id = Some("ltx_2_3:mlx:q8".to_owned());
    high_anchor.model_id = "ltx_2_3".to_owned();
    high_anchor.model_family = "ltx-video".to_owned();
    high_anchor.route = "ltx_2_3".to_owned();
    high_anchor.provider = "ltx_2_3".to_owned();
    high_anchor.backend = sceneworks_core::memory_anchor::AnchorBackend::Mlx;
    high_anchor.tier = "q8".to_owned();
    high_anchor.transformer_variant = None;
    high_anchor.decoder = None;
    high_anchor.anchor_role = Some(sceneworks_core::memory_anchor::AnchorRole::Optimized);
    high_anchor.mode = "text_to_video".to_owned();
    high_anchor.overlay = None;
    high_anchor.reference_count = 0;
    high_anchor.underived_reason = None;
    high_anchor.geometry = sceneworks_core::memory_anchor::AnchorGeometry {
        width: 1280,
        height: 704,
        frames: 241,
        fps: None,
    };
    high_anchor.phase_active_peak_bytes = sceneworks_core::memory_anchor::AnchorPhaseBytes {
        conditioning: 20 * GIB,
        denoise: 45 * GIB,
        decode: 35 * GIB,
    };
    high_anchor.phase_allocator_envelope_bytes = Some(high_anchor.phase_active_peak_bytes);
    high_anchor.overall_allocator_envelope_bytes = 45 * GIB;
    store.anchors.retain(|a| a.model_id != "ltx_2_3");
    store.regime_anchors.retain(|a| a.model_id != "ltx_2_3");
    store.anchors.push(high_anchor);

    with_injected_exceeded_bound_store(store, || {
        // 20 GiB weights + 18 GiB headroom = 38 GiB raw resident floor. Every implemented rung is
        // `Missing` beyond resident, so the ladder has nowhere to go; at 39 GiB the raw floor FITS
        // while its admitted ceiling — 38 plus 17% of the 18 GiB activation term, `mlx_widened_gb(38,
        // 0.0)` — does not, which is exactly the band.
        let generator = fixture_generator(Some(fixture_contract(20, 4, &[])));
        let banded = admit_video_generation_with_curves(
            &generator,
            inputs(241, budget(39.0), 18 * GIB),
            None,
        );
        assert_eq!(
            (banded.memory, banded.context, banded.refusal),
            (None, None, None),
            "a job whose unwidened floor still fits runs today, and must keep running"
        );
        assert_eq!(
            banded.memory_warning.as_ref().map(|w| w.phase),
            Some(sceneworks_core::admission::MemoryWarningPhase::Run),
            "suppressed refusal below the resolved minimum still surfaces a Run-phase warning"
        );

        // Below the unwidened floor the refusal IS emitted, so the suppression above is a band
        // property and not a blanket "never refuse".
        let refused = admit_video_generation_with_curves(
            &generator,
            inputs(241, budget(30.0), 18 * GIB),
            None,
        );
        let message = refused.refusal.expect("30 GiB cannot hold a 38 GiB floor");
        assert!(message.starts_with("ltx_2_3: "), "{message}");
        assert!(message.contains("1280x704 x 241 frames"), "{message}");
        assert!(refused.memory.is_none());
    });
}

/// **The suppression is SCOPED to the shape it claims, and this is the test that says so.**
///
/// The guard exists to swallow one specific refusal: the estimate margin applied to a peak that IS
/// the weights+headroom floor. Comparing only "does the floor fit the budget" becomes a **planted
/// OOM** on a fitted per-phase peak: the measured LTX decode can sit far above the weights floor,
/// so on a host that fits the floor but not the phase peak, an unscoped guard would suppress a
/// genuine all-rungs-reject and run the job resident into an OOM.
///
/// The pure predicate pins the exact suppression boundary; the fitted selector tests below drive
/// both the floor and above-floor outcomes end to end.
#[test]
fn a_rejection_whose_peak_exceeds_the_floor_beyond_the_margin_is_not_suppressed() {
    // ~38 GB weights+headroom resident floor (20 GiB weights + 18 GiB headroom). sc-22508: the
    // admitted ceiling adds the headroom TERM once, not a percentage of the whole 38 GiB.
    let floor_bytes = 38 * GIB;
    let admitted_floor_bytes = crate::memory_strategy::floor_admitted_peak_bytes(
        gen_core::MemoryBackend::Mlx,
        floor_bytes,
        Some(FIXTURE_HEADROOM_GIB * GIB),
    );
    let floor_gb = crate::memory_strategy::peak_bytes_to_gb(floor_bytes);
    let widened_floor_gb = crate::memory_strategy::peak_bytes_to_gb(admitted_floor_bytes);
    assert_eq!(
        admitted_floor_bytes,
        floor_bytes
            + (floor_bytes as f64 * crate::ladder_margin_policy::MLX_RECAPTURE_SPREAD).ceil()
                as u64,
        "the floor includes active-peak uncertainty once"
    );
    // A host that comfortably holds the floor but not the fitted decode peak.
    let host_gb = 100.0;
    assert!(floor_gb < host_gb, "{floor_gb} vs {host_gb}");

    // The fitted shape: the rejected peak is the DECODE peak, far above the floor. Derived from
    // the admitted floor plus explicit slack, so the "far above" claim stays true — and stays a
    // claim about the ALLOWANCE boundary — if the allowance moves.
    const DECODE_ABOVE_FLOOR_SLACK_GB: f64 = 78.0;
    let fitted_decode_reject_gb = widened_floor_gb + DECODE_ABOVE_FLOOR_SLACK_GB;
    assert!(
        fitted_decode_reject_gb > host_gb,
        "the fixture must be a genuine rejection on this host: {fitted_decode_reject_gb} vs \
         {host_gb}"
    );
    assert!(
        !refusal_is_a_margin_artifact(
            fitted_decode_reject_gb,
            floor_bytes,
            admitted_floor_bytes,
            Some(host_gb),
        ),
        "a rejection whose peak exceeds the weights floor by more than the allowance is REAL and \
         must survive — suppressing it runs the job into an OOM"
    );

    // The fallback shape, on the identical floor/host/allowance: the rejected peak IS the admitted
    // floor, so the suppression still applies. Without this the assertion above could be satisfied
    // by a guard that never suppresses anything.
    assert!(
        refusal_is_a_margin_artifact(
            widened_floor_gb,
            floor_bytes,
            admitted_floor_bytes,
            Some(host_gb)
        ),
        "a rejection at exactly the admitted floor is the margin artifact this guard exists for"
    );
    // And the boundary is where the doc says it is: one ULP past the admitted floor survives.
    assert!(
        !refusal_is_a_margin_artifact(
            widened_floor_gb + f64::EPSILON * widened_floor_gb,
            floor_bytes,
            admitted_floor_bytes,
            Some(host_gb),
        ),
        "the scope check is `<= admitted floor`, so anything above it is out of scope"
    );
}

/// The second conjunct — the non-regression condition proper — is independent of the first.
#[test]
fn a_floor_that_does_not_fit_is_never_suppressed_and_no_budget_never_suppresses() {
    let floor_bytes = 38 * GIB;
    let admitted_floor_bytes = crate::memory_strategy::floor_admitted_peak_bytes(
        gen_core::MemoryBackend::Mlx,
        floor_bytes,
        Some(FIXTURE_HEADROOM_GIB * GIB),
    );
    let floor_gb = crate::memory_strategy::peak_bytes_to_gb(floor_bytes);
    let widened_floor_gb = crate::memory_strategy::peak_bytes_to_gb(admitted_floor_bytes);

    // In scope (the peak IS the floor) but the floor itself does not fit: a real refusal the
    // pre-existing load gate would also have made.
    assert!(!refusal_is_a_margin_artifact(
        widened_floor_gb,
        floor_bytes,
        admitted_floor_bytes,
        Some(floor_gb - 1.0),
    ));
    // Exactly at the floor still fits — the comparison is `<=`, matching `mlx_fit_gate`'s.
    assert!(refusal_is_a_margin_artifact(
        widened_floor_gb,
        floor_bytes,
        admitted_floor_bytes,
        Some(floor_gb),
    ));
    // No budget signal: never suppress. `select_strategy` cannot even produce a `Reject` without
    // one, so this is the never-block-without-evidence posture applied in the safe direction.
    assert!(!refusal_is_a_margin_artifact(
        widened_floor_gb,
        floor_bytes,
        admitted_floor_bytes,
        None,
    ));
}

/// `estimate_evidence` gained a `backend` parameter for this story. The image lane must still
/// write `Mlx`, which was the hardcoded value before.
#[test]
fn the_image_lanes_estimate_evidence_still_keys_to_mlx() {
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let selection = MemorySelection {
        strategy: MemoryStrategy::Resident,
        parameters: gen_core::MemoryStrategyParameters::default(),
        tier: tier(),
    };
    let evidence = crate::mlx_fit_gate::estimate_evidence(
        &contract,
        gen_core::MemoryBackend::Mlx,
        tier(),
        "text_to_image",
        None,
        MemoryGeometry {
            width: 1024,
            height: 1024,
            batch: 1,
            frames: 1,
            reference_count: 0,
        },
        selection,
        1,
        None,
    );
    assert_eq!(evidence.key.backend, gen_core::MemoryBackend::Mlx);
    assert_eq!(evidence.key.geometry.frames, 1);

    // ...and the video lane can key to Candle, so the parameter is genuinely load-bearing rather
    // than a constant with extra steps.
    let candle = crate::mlx_fit_gate::estimate_evidence(
        &contract,
        gen_core::MemoryBackend::Candle,
        tier(),
        "text_to_video",
        None,
        MemoryGeometry {
            width: 1280,
            height: 704,
            batch: 1,
            frames: 241,
            reference_count: 0,
        },
        selection,
        1,
        None,
    );
    assert_eq!(candle.key.backend, gen_core::MemoryBackend::Candle);
    assert_eq!(candle.key.geometry.frames, 241);
}

/// End-to-end through core's gate with the real selector: an unrouted family never reaches it.
#[test]
fn an_unrouted_family_never_reaches_the_shared_selector() {
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let mut selector = LadderVideoSelector::new(
        VideoRequestIdentity {
            model_id: "ltx_2_3",
            model_family: "ltx-video",
            route: "ltx_2_3",
            mode: "text_to_video",
            reference_count: 0,
            reference_shape: "none",
            fps: 30,
            overlay: None,
            lane: VideoLane::Candle,
            tier: tier(),
            transformer_variant: Some(Ltx25TransformerVariant::Distilled),
            decoder: Some(Ltx25Decoder::Conv),
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        },
        &contract,
        budget(8.0),
        18 * GIB,
        0,
    );
    assert_eq!(
        video_admission(
            "krea_realtime_14b",
            VideoLane::Candle,
            1280,
            704,
            241,
            None,
            &mut selector
        ),
        VideoAdmission::NotRouted
    );
    assert!(selector.selections.is_empty());
}

/// Requested evidence identity keeps the exact output clip length, while a synthetic cap row uses
/// the interior estimate geometry. Decode chunking must not collapse distinct planned captures.
#[test]
fn the_gen_core_geometry_carries_the_role_aware_estimate_frame_count() {
    let mapped = video_memory_geometry(geometry(241, VideoGeometryRole::Requested), 0);
    assert_eq!(mapped.frames, 241);
    assert_eq!(mapped.width, 1280);
    assert_eq!(mapped.height, 704);
    assert_eq!(mapped.batch, 1);
    // A different frame count maps to a different cell, so the assertion above is not satisfied by
    // any constant.
    assert_eq!(
        video_memory_geometry(geometry(305, VideoGeometryRole::Requested), 0).frames,
        305
    );
    // Degenerate zero frames floor to one rather than producing an unkeyable cell.
    assert_eq!(
        video_memory_geometry(geometry(0, VideoGeometryRole::Requested), 0).frames,
        1
    );

    let chunked = VideoAdmissionGeometry {
        frames: 25,
        decode_pass_frames: 8,
        ..geometry(25, VideoGeometryRole::Requested)
    };
    assert_eq!(
        video_memory_geometry(chunked, 0).frames,
        25,
        "calibration/evidence identity must describe the exact 25-frame capture"
    );

    let shorter_same_chunk = VideoAdmissionGeometry {
        frames: 9,
        decode_pass_frames: 8,
        ..geometry(9, VideoGeometryRole::Requested)
    };
    assert_ne!(
        video_memory_geometry(shorter_same_chunk, 0),
        video_memory_geometry(chunked, 0),
        "f9/chunk8 and f25/chunk8 must remain distinct evidence/cache coordinates"
    );

    let cap = VideoAdmissionGeometry {
        frames: 25,
        decode_pass_frames: 14,
        role: VideoGeometryRole::SinglePassDecodeCap,
        ..geometry(25, VideoGeometryRole::Requested)
    };
    assert_eq!(
        video_memory_geometry(cap, 0).frames,
        14,
        "the synthetic cap row must evaluate and key the interior peak"
    );
}

/// A CANDLE-lane request drives `LadderVideoSelector::select` end to end through core's gate.
///
/// The gap this closes: every other selection test above runs `VideoLane::Mlx`, so the candle half
/// of `memory_strategy::candidate_exclusion`'s `request.backend == contract.backend.backend_id()`
/// agreement (`memory_strategy.rs:446-457`) was never exercised — `LadderVideoSelector` puts
/// `lane.as_key()` on one side and the loaded provider's realization on the other, and nothing
/// checked they line up on candle. Also the only test that grades against
/// `CANDLE_ESTIMATE_MARGIN` rather than the MLX one.
///
/// Both directions are asserted: a candle lane against a candle contract SELECTS, and the same
/// candle lane against the MLX contract every other test uses is excluded — so the agreement is
/// shown to be load-bearing rather than incidentally satisfied.
#[test]
fn the_candle_lane_selects_end_to_end_against_a_candle_contract() {
    let candle_contract = fixture_contract_with_realization(
        20,
        4,
        &[MemoryStrategy::StagedResidency],
        MemoryBackendRealization::CandleCuda {
            device_residency: true,
            host_backed_weights: false,
            host_to_device_block_materialization: true,
            block_materialization: MemoryWindowMaterialization::DeviceFormatTransfer,
        },
    );
    // 20 GiB weights + 18 GiB headroom = 38 GiB resident, widened by the 4% CANDLE estimate margin
    // to 39.52. Staged drops co-residency to max(4, 16) = 16, i.e. 34 GiB -> 35.36 widened. A 38 GiB
    // host therefore refuses resident and admits staged.
    let mut selector = LadderVideoSelector::new(
        VideoRequestIdentity {
            model_id: "ltx_2_3",
            model_family: "ltx-video",
            route: "ltx_2_3",
            mode: "text_to_video",
            reference_count: 0,
            reference_shape: "none",
            fps: 30,
            overlay: None,
            lane: VideoLane::Candle,
            tier: tier(),
            transformer_variant: Some(Ltx25TransformerVariant::Distilled),
            decoder: Some(Ltx25Decoder::Conv),
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        },
        &candle_contract,
        budget(38.0),
        18 * GIB,
        0,
    );
    // `ltx_2_3` is candle-routed, so core's gate reaches the selector rather than short-circuiting.
    let verdict = video_admission(
        "ltx_2_3",
        VideoLane::Candle,
        1280,
        704,
        241,
        None,
        &mut selector,
    );
    let VideoAdmission::Admitted { rung, .. } = verdict else {
        panic!("expected a candle-lane admission, got {verdict:?}");
    };
    assert_eq!(rung, StrategyRung::StagedResidency);
    assert_eq!(selector.selections.len(), 1);
    // The evidence really did key to candle, not to the MLX default.
    assert_eq!(
        LadderVideoSelector::new(
            VideoRequestIdentity {
                model_id: "ltx_2_3",
                model_family: "ltx-video",
                route: "ltx_2_3",
                mode: "text_to_video",
                reference_count: 0,
                reference_shape: "none",
                fps: 30,
                overlay: None,
                lane: VideoLane::Candle,
                tier: tier(),
                transformer_variant: Some(Ltx25TransformerVariant::Distilled),
                decoder: Some(Ltx25Decoder::Conv),
                calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
            },
            &candle_contract,
            budget(38.0),
            18 * GIB,
            0,
        )
        .backend(),
        gen_core::MemoryBackend::Candle
    );

    // The SAME candle-lane request against an MLX-realization contract is excluded by the shared
    // `candidate_exclusion` backend agreement, so nothing is selected. That is what makes the
    // assertion above about the agreement holding rather than about 38 GiB being roomy.
    let mlx_contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let mut mismatched = LadderVideoSelector::new(
        VideoRequestIdentity {
            model_id: "ltx_2_3",
            model_family: "ltx-video",
            route: "ltx_2_3",
            mode: "text_to_video",
            reference_count: 0,
            reference_shape: "none",
            fps: 30,
            overlay: None,
            lane: VideoLane::Candle,
            tier: tier(),
            transformer_variant: Some(Ltx25TransformerVariant::Distilled),
            decoder: Some(Ltx25Decoder::Conv),
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        },
        &mlx_contract,
        budget(38.0),
        18 * GIB,
        0,
    );
    assert_eq!(
        video_admission(
            "ltx_2_3",
            VideoLane::Candle,
            1280,
            704,
            241,
            None,
            &mut mismatched
        ),
        VideoAdmission::Undecidable,
        "a candle-lane request must not grade against an MLX provider's contract"
    );
    assert!(mismatched.selections.is_empty());
}

/// M16's target. The lane the gate runs on decides which backend its evidence keys to; collapsing
/// both lanes onto one backend would make a candle cell indistinguishable from an MLX one.
#[test]
fn each_lane_keys_its_evidence_to_its_own_backend() {
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let selector = |lane| {
        LadderVideoSelector::new(
            VideoRequestIdentity {
                model_id: "ltx_2_3",
                model_family: "ltx-video",
                route: "ltx_2_3",
                mode: "text_to_video",
                reference_count: 0,
                reference_shape: "none",
                fps: 30,
                overlay: None,
                lane,
                tier: tier(),
                transformer_variant: Some(Ltx25TransformerVariant::Distilled),
                decoder: Some(Ltx25Decoder::Conv),
                calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
            },
            &contract,
            budget(128.0),
            18 * GIB,
            0,
        )
        .backend()
    };
    assert_eq!(selector(VideoLane::Mlx), gen_core::MemoryBackend::Mlx);
    assert_eq!(selector(VideoLane::Candle), gen_core::MemoryBackend::Candle);
}

/// A rung the provider cannot execute must never be selected for a video request.
///
/// This module deliberately restates none of that policy — `memory_strategy::candidate_exclusion`
/// runs `contract.validate_selection` on every candidate — so what is pinned here is that the
/// SHARED exclusion is genuinely in force on the video lane, not that a local copy of it exists.
/// `BoundedTransformerResidency` requires `LoadShape::DeferredMaterialization` (gen-core
/// `MemoryStrategy::requires`), so a provider declaring it `Implemented` under an eager load shape
/// must not reach it even on a host where it is the only rung that fits.
#[test]
fn a_rung_whose_prerequisite_is_unmet_is_not_offered() {
    let mut streamed = fixture_contract(20, 4, &[MemoryStrategy::BoundedTransformerResidency]);
    streamed.phase_facts = Some(gen_core::MemoryPhaseFacts {
        transformer_stream: Some(gen_core::StreamedWeightFacts {
            resident_bytes: 0,
            stacks: vec![vec![GIB; 16]],
        }),
        ..gen_core::MemoryPhaseFacts::staged(gen_core::StagedWeightSchedule::TwoStage)
    });
    let eager = with_load_shape(streamed.clone(), LoadShape::EagerMaterialization);
    // 20 GiB weights + 18 GiB headroom = a 38 GiB resident floor; rung 4 sheds the whole 16 GiB
    // transformer, so its floor is 22 GiB. Both carry the same 18 GiB activation term, so the
    // admitted ceilings (`mlx_widened_gb`) stay 16 GiB apart. A host 0.5 GiB above rung 4's
    // admitted floor can hold ONLY rung 4 — which is exactly why offering it here would be the
    // harm.
    let host_gb = mlx_widened_gb(23, 0.5);
    assert!(host_gb < mlx_widened_gb(38, 0.0), "the window must exist");
    let (verdict, selections) = select_once(
        &eager,
        budget(host_gb),
        18 * GIB,
        geometry(241, VideoGeometryRole::Requested),
    );
    assert!(
        !matches!(verdict, VideoRungSelection::Selected { .. }),
        "rung 4 is unreachable under an eager load shape, so 30 GiB has nothing to select: \
         {verdict:?}"
    );
    assert!(selections.is_empty());

    // The SAME contract under the deferred shape the rung requires DOES reach it, so the
    // assertion above is about the prerequisite and not about the host being too small.
    let deferred = with_load_shape(streamed.clone(), LoadShape::DeferredMaterialization);
    let (reachable, _) = select_once(
        &deferred,
        budget(host_gb),
        18 * GIB,
        geometry(241, VideoGeometryRole::Requested),
    );
    assert!(
        matches!(
            reachable,
            VideoRungSelection::Selected {
                rung: StrategyRung::BoundedTransformerResidency,
                ..
            }
        ),
        "{reachable:?}"
    );
}

// --------------------------------------------------------------------------------------------
// Per-phase peaks, reduced to a scalar as late as possible.
// --------------------------------------------------------------------------------------------

/// The admission number is a MAX over phases, not an aggregate. sc-18810 measured every candidate
/// temporal form missing the aggregate by >= 10.26 GiB while landing at 0.019-0.44 GiB per phase,
/// so a phase-resolved prediction is the only accurate one.
#[test]
fn the_admission_peak_is_the_max_over_phases() {
    let peaks = PhasePeaks {
        conditioning_bytes: 32 * GIB,
        denoise_bytes: 20 * GIB,
        decode_bytes: 2 * GIB,
    };
    assert_eq!(peaks.peak_bytes(), 32 * GIB);
    // Each phase can be the max, so the reduction is not reading one fixed field.
    assert_eq!(
        PhasePeaks {
            conditioning_bytes: GIB,
            denoise_bytes: 40 * GIB,
            decode_bytes: 2 * GIB,
        }
        .peak_bytes(),
        40 * GIB
    );
    assert_eq!(
        PhasePeaks {
            conditioning_bytes: GIB,
            denoise_bytes: 2 * GIB,
            decode_bytes: 94 * GIB,
        }
        .peak_bytes(),
        94 * GIB
    );
}

/// Which phase binds is a property of the GEOMETRY. It genuinely varies — measured, text binds at
/// 11,904 latent tokens and decode at 14,080 inside one model's envelope — so nothing may cache
/// "the" binding phase for a model.
#[test]
fn the_binding_phase_varies_and_ties_resolve_to_the_later_phase() {
    let text_binds = PhasePeaks {
        conditioning_bytes: 33 * GIB,
        denoise_bytes: 21 * GIB,
        decode_bytes: 3 * GIB,
    };
    let decode_binds = PhasePeaks {
        conditioning_bytes: 33 * GIB,
        denoise_bytes: 21 * GIB,
        decode_bytes: 94 * GIB,
    };
    let denoise_binds = PhasePeaks {
        conditioning_bytes: 10 * GIB,
        denoise_bytes: 21 * GIB,
        decode_bytes: 3 * GIB,
    };
    assert_eq!(text_binds.binding_phase(), VideoBindingPhase::Conditioning);
    assert_eq!(denoise_binds.binding_phase(), VideoBindingPhase::Denoise);
    assert_eq!(decode_binds.binding_phase(), VideoBindingPhase::Decode);

    // Ties resolve to the LATER phase, matching `mlx_fit_gate::binding_phase` on the same triple.
    assert_eq!(
        PhasePeaks {
            conditioning_bytes: 21 * GIB,
            denoise_bytes: 21 * GIB,
            decode_bytes: 21 * GIB,
        }
        .binding_phase(),
        VideoBindingPhase::Decode
    );
}

/// The fallback floor remains phase-blind, and its scalar is byte-identical to the pre-curve
/// number. Fitted curves change the three values, not where the scalar is taken.
#[test]
fn the_floor_is_phase_uniform_and_its_peak_is_the_unchanged_scalar() {
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let engaged = contract.engaged_composition(MemoryStrategy::StagedResidency);
    let peaks = floor_phase_peaks(&contract, &engaged, 18 * GIB);
    let scalar = crate::mlx_fit_gate::estimate_floor_weights_bytes(&contract, &engaged)
        .saturating_add(18 * GIB);
    assert_eq!(peaks.peak_bytes(), scalar);
    assert_eq!(peaks.conditioning_bytes, scalar);
    assert_eq!(peaks.denoise_bytes, scalar);
    assert_eq!(peaks.decode_bytes, scalar);
    // Staged residency really does reduce the floor, so `scalar` is not a constant the assertions
    // above could match trivially.
    let resident = floor_phase_peaks(
        &contract,
        &contract.engaged_composition(MemoryStrategy::Resident),
        18 * GIB,
    );
    assert!(
        resident.peak_bytes() > peaks.peak_bytes(),
        "resident {} vs staged {}",
        resident.peak_bytes(),
        peaks.peak_bytes()
    );
    // And the headroom really is added, so the phase values are not the bare weights.
    assert_eq!(
        floor_phase_peaks(&contract, &engaged, 0).peak_bytes() + 18 * GIB,
        scalar
    );
}

// --------------------------------------------------------------------------------------------
// sc-18829 / sc-19020 — fitted cross curves at the real video-selector seam.
// --------------------------------------------------------------------------------------------

#[test]
fn fitted_frames_change_the_selected_outcome_inside_the_measured_hull() {
    let contract = fixture_contract(40, 4, &[MemoryStrategy::StagedResidency]);
    let curves = fixture_curve_bundle();
    // The window, derived end to end from the same helpers production uses: the host sits between
    // the f121 and f145 FITTED admitted ceilings (so the frame count is the only thing that
    // changes between the two verdicts) and below the admitted resident floor (so resident never
    // fits and cannot mask either verdict).
    let f121_ceiling_gb = fitted_staged_admitted_gb(
        &contract,
        &curves,
        geometry(121, VideoGeometryRole::Requested),
    );
    let f145_ceiling_gb = fitted_staged_admitted_gb(
        &contract,
        &curves,
        geometry(145, VideoGeometryRole::Requested),
    );
    let host_gb = (f121_ceiling_gb + f145_ceiling_gb) / 2.0;
    assert!(
        f121_ceiling_gb < host_gb && host_gb < f145_ceiling_gb,
        "the frame count must move the admitted ceiling across the host: f121 {f121_ceiling_gb}, \
         host {host_gb}, f145 {f145_ceiling_gb}"
    );
    assert!(
        host_gb < mlx_widened_gb(58, 0.0),
        "the resident floor must not fit, or the frame count is not what decides"
    );

    let at_121 = select_once_with_curves(
        &contract,
        &curves,
        budget(host_gb),
        geometry(121, VideoGeometryRole::Requested),
    );
    assert!(
        matches!(
            at_121,
            VideoRungSelection::Selected {
                rung: StrategyRung::StagedResidency,
                ..
            }
        ),
        "the f121 fitted staged peak still fits {host_gb} GiB: {at_121:?}"
    );

    let at_145 = select_once_with_curves(
        &contract,
        &curves,
        budget(host_gb),
        geometry(145, VideoGeometryRole::Requested),
    );
    assert!(
        matches!(at_145, VideoRungSelection::Reject { .. }),
        "the cross term raises the f145 fitted peak past the same budget: {at_145:?}"
    );
}

#[test]
fn fitted_phase_laws_bind_by_exact_geometry_and_reduce_by_max() {
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let curves = fixture_curve_bundle();
    let selector = selector_with_curves(&contract, Some(&curves), budget(128.0));
    let engaged = contract.engaged_composition(MemoryStrategy::StagedResidency);

    let small = VideoAdmissionGeometry {
        width: 768,
        height: 512,
        frames: 121,
        decode_pass_frames: 121,
        batch: 1,
        decode_pass: VideoDecodePass::SinglePass,
        role: VideoGeometryRole::Requested,
    };
    let (small_peaks, small_basis, curve_id, _) =
        fitted_or_floor_phase_peaks(&selector, small, MemoryStrategy::StagedResidency, &engaged);
    assert_eq!(small_basis, CandidateBasis::EstimateFittedCurve);
    assert_eq!(
        curve_id,
        Some("ltx_2_3:ltx-video:ltx_2_3:ltx_2_3:mlx:q8:distilled:conv:text_to_video:refnone-0:fps30:none:staged_residency:eager_materialization:b1:abi3:single_pass:87a27d5dcab7:sc-18808-ltx-2-3-mlx-t2v-staged-capture-v1")
    );
    assert_eq!(small_peaks.binding_phase(), VideoBindingPhase::Conditioning);
    assert_eq!(small_peaks.peak_bytes(), small_peaks.conditioning_bytes);

    let large = geometry(145, VideoGeometryRole::Requested);
    let (large_peaks, large_basis, ..) =
        fitted_or_floor_phase_peaks(&selector, large, MemoryStrategy::StagedResidency, &engaged);
    assert_eq!(large_basis, CandidateBasis::EstimateFittedCurve);
    assert_eq!(large_peaks.binding_phase(), VideoBindingPhase::Decode);
    assert_eq!(large_peaks.peak_bytes(), large_peaks.decode_bytes);
    assert!(large_peaks.decode_bytes > small_peaks.decode_bytes);
    assert!(large_peaks.denoise_bytes > small_peaks.denoise_bytes);
    assert!(large_peaks.conditioning_bytes > small_peaks.conditioning_bytes);
}

#[test]
fn mutating_the_ratified_cross_coefficient_changes_selector_outcome() {
    // A 40 GiB-weights contract, NOT the 20 GiB one the neighbouring tests use, and the choice is
    // load-bearing: at 20 GiB the staged scalar floor is 16 + 18 = 34 GiB, whose admitted ceiling
    // sits below the host this test needs, so the floor alone would admit and the curve
    // coefficient could not be what flips the verdict. At 40 GiB the two scalar floors (resident
    // 40 + 18, staged 36 + 18) are out of reach, leaving the fitted curve as the only decider.
    // `staged_floor_ceiling_gb` below asserts that rather than assuming it.
    let contract = fixture_contract(40, 4, &[MemoryStrategy::StagedResidency]);
    let original = fixture_curve_bundle();
    let geometry = geometry(145, VideoGeometryRole::Requested);
    let mut mutated = original.clone();
    mutated.curves[0].phases.decode.per_mpx_frame_gb = 0.0;

    // The window, derived end to end from the policy rather than written down as a float: the host
    // sits between the two FITTED admitted ceilings (the mutated one admits, the shipped one
    // rejects) and below the lower of the two SCALAR floor ceilings (so neither floor can decide).
    // Every bound comes from the same helpers production uses, so an allowance change moves the
    // window with it instead of silently making one arm vacuous.
    let fitted_ceiling_gb = |bundle: &VideoMemoryCurveBundle| -> f64 {
        let selector = selector_with_curves(&contract, Some(bundle), budget(0.0));
        let engaged = contract.engaged_composition(MemoryStrategy::StagedResidency);
        let (peaks, basis, ..) = fitted_or_floor_phase_peaks(
            &selector,
            geometry,
            MemoryStrategy::StagedResidency,
            &engaged,
        );
        assert_eq!(
            basis,
            CandidateBasis::EstimateFittedCurve,
            "the window is only meaningful while the curve is what decides"
        );
        crate::memory_strategy::peak_bytes_to_gb(crate::memory_strategy::admitted_peak_bytes(
            crate::ladder_margin_policy::AdmissionSubject {
                backend: gen_core::MemoryBackend::Mlx,
                basis,
                unmodeled_activation_bytes: None,
            },
            peaks.peak_bytes(),
        ))
    };
    let shipped_ceiling_gb = fitted_ceiling_gb(&original);
    let mutated_ceiling_gb = fitted_ceiling_gb(&mutated);
    let staged_floor_ceiling_gb = mlx_widened_gb(36 + FIXTURE_HEADROOM_GIB, 0.0);
    let host_gb = (shipped_ceiling_gb + mutated_ceiling_gb) / 2.0;
    assert!(
        mutated_ceiling_gb < host_gb && host_gb < shipped_ceiling_gb,
        "the coefficient must move the admitted ceiling across the host: \
         mutated {mutated_ceiling_gb}, host {host_gb}, shipped {shipped_ceiling_gb}"
    );
    assert!(
        host_gb < staged_floor_ceiling_gb,
        "neither scalar floor may fit, or the curve is not what decides: host {host_gb}, \
         staged floor ceiling {staged_floor_ceiling_gb}"
    );

    let original_verdict = select_once_with_curves(&contract, &original, budget(host_gb), geometry);
    assert!(
        matches!(original_verdict, VideoRungSelection::Reject { .. }),
        "the generated decode cross coefficient must bind: {original_verdict:?}"
    );

    let mutated_verdict = select_once_with_curves(&contract, &mutated, budget(host_gb), geometry);
    assert!(
        matches!(
            mutated_verdict,
            VideoRungSelection::Selected {
                rung: StrategyRung::StagedResidency,
                ..
            }
        ),
        "removing the decode cross term must change the admission result: {mutated_verdict:?}"
    );
}

#[test]
fn mutating_a_phase_residual_changes_the_admission_decision() {
    let contract = fixture_contract(40, 4, &[MemoryStrategy::StagedResidency]);
    let original = fixture_curve_bundle();
    let request = geometry(121, VideoGeometryRole::Requested);
    let mut grown = original.clone();
    grown.curves[0].phases.decode.max_residual_gb += 12.0;
    // The window, derived end to end from the helpers: the host sits between the shipped and the
    // residual-grown FITTED admitted ceilings — so the residual alone flips the verdict — and
    // below the admitted resident floor, so resident never fits.
    let shipped_ceiling_gb = fitted_staged_admitted_gb(&contract, &original, request);
    let grown_ceiling_gb = fitted_staged_admitted_gb(&contract, &grown, request);
    let host_gb = (shipped_ceiling_gb + grown_ceiling_gb) / 2.0;
    assert!(
        shipped_ceiling_gb < host_gb && host_gb < grown_ceiling_gb,
        "the residual must move the admitted ceiling across the host: shipped \
         {shipped_ceiling_gb}, host {host_gb}, grown {grown_ceiling_gb}"
    );
    assert!(
        host_gb < mlx_widened_gb(58, 0.0),
        "the resident floor must not fit, or the residual is not what decides"
    );
    let original_verdict = select_once_with_curves(&contract, &original, budget(host_gb), request);
    assert!(
        matches!(original_verdict, VideoRungSelection::Selected { .. }),
        "the shipped residual-bounded curve must fit the bracket: {original_verdict:?}"
    );

    let mutated_verdict = select_once_with_curves(&contract, &grown, budget(host_gb), request);
    assert!(
        matches!(mutated_verdict, VideoRungSelection::Reject { .. }),
        "the residual is admission evidence, not report-only metadata: {mutated_verdict:?}"
    );
}

#[test]
fn historical_q8_curve_fixture_is_tier_exact_while_q4_and_bf16_keep_an_honest_floor() {
    // Structural old-closure fixture only. The final SC-19109 provider fingerprint/closure must
    // fail this SC-18808 artifact closed until SC-18946 physically reseeds and refits it.
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let curves = fixture_curve_bundle();
    let request = geometry(145, VideoGeometryRole::Requested);
    for (quant, expected_basis) in [
        (Some(Quant::Q8), CandidateBasis::EstimateFittedCurve),
        (Some(Quant::Q4), CandidateBasis::EstimateFloor),
        (None, CandidateBasis::EstimateFloor),
    ] {
        let mut selector = selector_with_curves(&contract, Some(&curves), budget(128.0));
        selector.identity.tier.quant = quant;
        let engaged = contract.engaged_composition(MemoryStrategy::StagedResidency);
        let (_, basis, ..) = fitted_or_floor_phase_peaks(
            &selector,
            request,
            MemoryStrategy::StagedResidency,
            &engaged,
        );
        assert_eq!(basis, expected_basis, "checkpoint tier {quant:?}");
    }

    let generator = fixture_generator(Some(contract));
    // 0.7 GiB under the admitted 38 GiB resident floor (41.06): admits the q8 fitted f121 peak
    // (~39.8 at the recapture ceiling) and the q4/bf16 staged floor (34 + 17% of its 18 GiB
    // activation term = 37.06) while resident stays refused, so every tier lands on the staged
    // rung its basis assertion above describes.
    let host_gb = mlx_widened_gb(38, -0.7);
    for quant in [Some(Quant::Q8), Some(Quant::Q4), None] {
        for cache_state in [MemoryCacheState::Cold, MemoryCacheState::Warm] {
            let mut request = inputs(121, budget(host_gb), 18 * GIB);
            request.fps = 30;
            request.tier.quant = quant;
            request.runtime.as_mut().unwrap().cache_state = cache_state;
            let outcome = admit_video_generation_with_curves(&generator, request, Some(&curves));
            assert!(
                outcome.refusal.is_none(),
                "tier {quant:?} {cache_state:?} must pass safety admission"
            );
            let context = outcome
                .context
                .expect("a selected tier carries safety context");
            assert_eq!(context.cache_state, cache_state);
            if quant == Some(Quant::Q8) {
                assert!(context.evidence_revision.contains("single_pass"));
            } else {
                assert_eq!(context.evidence_revision, "video-estimate-floor-v1");
            }
        }
    }
}

#[test]
fn checkpoint_bound_ltx_tiers_drive_curve_or_floor_safety_on_cold_and_warm_requests() {
    // This deliberately joins the two production seams the focused resolver test keeps separate:
    // the same tiny on-disk split manifest that determines the provider load determines the tier
    // submitted to admission, while `LoadSpec.quantize` remains absent as it does for LTX jobs.
    let checkpoint = tempfile::tempdir().expect("ltx split fixture");
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let generator = fixture_generator(Some(contract));
    let curves = fixture_curve_bundle();
    for (label, manifest, expected_quant, expected_revision) in [
        (
            "q8",
            Some(r#"{"quantized":true,"quantization_bits":8}"#),
            Some(Quant::Q8),
            "single_pass",
        ),
        (
            "q4",
            Some(r#"{"quantized":true,"quantization_bits":4}"#),
            Some(Quant::Q4),
            "video-estimate-floor-v1",
        ),
        ("bf16", None, None, "video-estimate-floor-v1"),
    ] {
        let split = checkpoint.path().join("split_model.json");
        match manifest {
            Some(raw) => std::fs::write(&split, raw).expect("write split manifest"),
            None if split.exists() => std::fs::remove_file(&split).expect("remove split manifest"),
            None => {}
        }
        let spec = LoadSpec::new(WeightsSource::Dir(checkpoint.path().to_owned()));
        assert_eq!(spec.quantize, None, "{label} has no request-side tier hint");
        let resolved = crate::mlx_fit_gate::resolved_video_numeric_tier("ltx_2_3", &spec)
            .unwrap_or_else(|error| panic!("{label} checkpoint tier resolves: {error}"));
        assert_eq!(resolved.quant, expected_quant, "{label}");

        for cache_state in [MemoryCacheState::Cold, MemoryCacheState::Warm] {
            // Same staged-rung window as the historical-q8 test: admits the q8 fitted f121 peak
            // and the q4/bf16 staged floor at its admitted ceiling, refuses resident.
            let mut request = inputs(121, budget(mlx_widened_gb(38, -1.0)), 18 * GIB);
            request.fps = 30;
            request.tier = resolved;
            request.runtime.as_mut().unwrap().cache_state = cache_state;
            let outcome = admit_video_generation_with_curves(&generator, request, Some(&curves));
            assert!(
                outcome.refusal.is_none(),
                "{label}/{cache_state:?} must survive selector and provider safety"
            );
            let context = outcome
                .context
                .unwrap_or_else(|| panic!("{label}/{cache_state:?} carries safety context"));
            assert_eq!(context.cache_state, cache_state);
            if expected_quant == Some(Quant::Q8) {
                assert!(context.evidence_revision.contains(expected_revision));
            } else {
                assert_eq!(context.evidence_revision, expected_revision);
            }
        }
    }

    std::fs::write(
        checkpoint.path().join("split_model.json"),
        r#"{"quantized":true,"quantization_bits":8}"#,
    )
    .expect("write mismatch split manifest");
    let mismatched =
        LoadSpec::new(WeightsSource::Dir(checkpoint.path().to_owned())).with_quant(Quant::Q4);
    for cache_state in [MemoryCacheState::Cold, MemoryCacheState::Warm] {
        let error = crate::mlx_fit_gate::resolved_video_numeric_tier("ltx_2_3", &mismatched)
            .expect_err("an explicit q4 assertion cannot price a loaded q8 checkpoint")
            .to_string();
        assert!(
            error.contains("disagrees"),
            "mismatch must fail closed on {cache_state:?}: {error}"
        );
    }
}

fn assert_curve_mismatch_falls_back(
    label: &str,
    contract: &MemoryProviderContract,
    curves: &VideoMemoryCurveBundle,
    geometry: VideoAdmissionGeometry,
) {
    // In the staged-floor window — above the ADMITTED 34 GiB staged floor, below the admitted
    // 38 GiB resident floor (both from `mlx_widened_gb`, which adds 17% of the shared 18 GiB
    // activation term) — so the floor decision being preserved is a real staged selection.
    let host_gb = mlx_widened_gb(34, 0.5);
    let expected = {
        let mut selector = selector_with_curves(contract, None, budget(host_gb));
        selector.select(geometry)
    };
    let actual = select_once_with_curves(contract, curves, budget(host_gb), geometry);
    assert_eq!(
        actual, expected,
        "{label}: an inapplicable fitted curve must preserve the prior floor decision"
    );
    assert!(
        matches!(
            actual,
            VideoRungSelection::Selected {
                rung: StrategyRung::StagedResidency,
                ..
            }
        ),
        "{label}: the fallback must be a real floor selection, not merely undecidable: {actual:?}"
    );
}

#[test]
fn every_identity_or_envelope_mismatch_falls_back_to_the_unchanged_floor() {
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let inside = geometry(145, VideoGeometryRole::Requested);

    let mut curves = fixture_curve_bundle();
    curves.curves[0].backend = VideoCurveBackend::Candle;
    assert_curve_mismatch_falls_back("foreign lane", &contract, &curves, inside);

    // sc-22738: A MOVED CLOSURE IS NOT A MISMATCH, and this is where the old "stale closure => the
    // floor" row of this sweep used to sit. The assertion is made on the PACKAGED bundle rather
    // than on a doctored one: a curve's `closure_digest` is handshaked against its own source
    // records by `validate_video_memory_curve_bundle_ref`, which `evaluate` calls, so overwriting
    // the field severs the handshake and would abstain for a reason that says nothing about
    // currency. The packaged fixture is ALREADY fitted under a closure the ledger has moved past,
    // which is exactly the condition under test.
    //
    // MUTATION: re-adding a `closure_digest` conjunct to `VideoMemoryCurveBundle::evaluate` — or a
    // query field graded against `packaged_closure_digest` — reds this by sending the packaged
    // curve to the floor.
    let fixture_closure = fixture_curve_bundle().curves[0].closure_digest.clone();
    let live_closure =
        sceneworks_core::memory_calibration::packaged_closure_digest("mlx", "ltx_2_3");
    if live_closure.as_deref() == Some(fixture_closure.as_str()) {
        eprintln!(
            "note: the packaged ltx_2_3:mlx curve is currently fitted at the live ledger closure, \
             so this assertion cannot distinguish a currency conjunct from none"
        );
    } else {
        assert_ne!(
            live_closure.as_deref(),
            Some(fixture_closure.as_str()),
            "the fixture curve must be fitted under a closure the ledger has moved past"
        );
    }
    // A FRESH bundle: `curves` above has been doctored on other axes by this sweep.
    let pristine = fixture_curve_bundle();
    let selector =
        selector_with_curves(&contract, Some(&pristine), budget(mlx_widened_gb(34, 0.5)));
    let engaged = contract.engaged_composition(MemoryStrategy::StagedResidency);
    let (_, moved_closure_basis, ..) =
        fitted_or_floor_phase_peaks(&selector, inside, MemoryStrategy::StagedResidency, &engaged);
    assert_eq!(
        moved_closure_basis,
        CandidateBasis::EstimateFittedCurve,
        "a curve fitted under a moved loader closure must still price the request"
    );

    let mut curves = fixture_curve_bundle();
    curves.curves[0].calibration_abi += 1;
    assert_curve_mismatch_falls_back("foreign calibration ABI", &contract, &curves, inside);

    let curves = fixture_curve_bundle();
    let mut selector =
        selector_with_curves(&contract, Some(&curves), budget(mlx_widened_gb(34, 0.5)));
    selector.identity.calibration_abi += 1;
    let live_abi_mismatch = selector.select(inside);
    let mut no_curves = selector_with_curves(&contract, None, budget(mlx_widened_gb(34, 0.5)));
    assert_eq!(
        live_abi_mismatch,
        no_curves.select(inside),
        "a pinned gen-core ABI bump must stale the old curve even if the fixture contract's own \
         calibration identity still says 3"
    );

    let mut stale_contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    stale_contract.calibration.as_mut().unwrap().abi += 1;
    let selector = selector_with_curves(
        &stale_contract,
        Some(&curves),
        budget(mlx_widened_gb(34, 0.5)),
    );
    let engaged = stale_contract.engaged_composition(MemoryStrategy::StagedResidency);
    let (_, basis, ..) =
        fitted_or_floor_phase_peaks(&selector, inside, MemoryStrategy::StagedResidency, &engaged);
    assert_eq!(
        basis,
        CandidateBasis::EstimateFloor,
        "a contract identity minted under another ABI must not match the pinned ABI merely because \
         its fingerprint string remained the same"
    );

    let mut curves = fixture_curve_bundle();
    curves.curves[0].calibration_fingerprint = "stale-fixture".to_owned();
    assert_curve_mismatch_falls_back("stale fingerprint", &contract, &curves, inside);

    let mut curves = fixture_curve_bundle();
    curves.curves[0].tier = "bf16".to_owned();
    assert_curve_mismatch_falls_back("unsupported tier", &contract, &curves, inside);

    let mut curves = fixture_curve_bundle();
    curves.curves[0].transformer_variant = Ltx25TransformerVariant::Dev;
    assert_curve_mismatch_falls_back("crossed transformer pipeline", &contract, &curves, inside);

    let mut curves = fixture_curve_bundle();
    curves.curves[0].decoder = Ltx25Decoder::DiffVae;
    assert_curve_mismatch_falls_back("crossed decoder pipeline", &contract, &curves, inside);

    let curves = fixture_curve_bundle();
    let mut selector =
        selector_with_curves(&contract, Some(&curves), budget(mlx_widened_gb(34, 0.5)));
    selector.identity.transformer_variant = Some(Ltx25TransformerVariant::Dev);
    let crossed_request = selector.select(inside);
    let mut no_curves = selector_with_curves(&contract, None, budget(mlx_widened_gb(34, 0.5)));
    assert_eq!(
        crossed_request,
        no_curves.select(inside),
        "runtime request identity must not borrow a fitted curve from another transformer pipeline",
    );

    let mut curves = fixture_curve_bundle();
    curves.curves[0].model_id = "ltx_2_3_eros".to_owned();
    assert_curve_mismatch_falls_back("unsupported model", &contract, &curves, inside);

    let mut curves = fixture_curve_bundle();
    curves.curves[0].model_family = "ltx-custom".to_owned();
    assert_curve_mismatch_falls_back("unsupported family", &contract, &curves, inside);

    let mut curves = fixture_curve_bundle();
    curves.curves[0].mode = "image_to_video".to_owned();
    assert_curve_mismatch_falls_back("unsupported mode", &contract, &curves, inside);

    let curves = fixture_curve_bundle();
    let mut tiled = inside;
    tiled.decode_pass = VideoDecodePass::Tiled;
    assert_curve_mismatch_falls_back("tiling discontinuity", &contract, &curves, tiled);

    assert_curve_mismatch_falls_back(
        "outside measured voxel hull",
        &contract,
        &curves,
        geometry(241, VideoGeometryRole::Requested),
    );

    let outside_area = VideoAdmissionGeometry {
        width: 1920,
        height: 1080,
        frames: 121,
        decode_pass_frames: 121,
        batch: 1,
        decode_pass: VideoDecodePass::SinglePass,
        role: VideoGeometryRole::Requested,
    };
    assert_curve_mismatch_falls_back(
        "outside measured area hull",
        &contract,
        &curves,
        outside_area,
    );
}

#[test]
fn the_single_pass_cap_geometry_can_bind_the_graded_set() {
    let contract = fixture_contract(20, 4, &[MemoryStrategy::StagedResidency]);
    let mut curves = fixture_curve_bundle();
    // Structural wiring fixture only: the committed campaign did NOT measure 1280x704 f297. Extend
    // the test copy's convex hull to that cap so this test can prove core passes the cap's exact
    // geometry/regime into the fitted selector without claiming production evidence for it.
    curves.curves[0].measured_geometry_hull = vec![
        VideoCurveHullPoint {
            pixels: 393_216,
            voxels: 393_216 * 121,
        },
        VideoCurveHullPoint {
            pixels: 901_120,
            voxels: 901_120 * 121,
        },
        VideoCurveHullPoint {
            pixels: 901_120,
            voxels: 901_120 * 297,
        },
        VideoCurveHullPoint {
            pixels: 393_216,
            voxels: 393_216 * 361,
        },
    ];

    // In the staged-floor window: above the ADMITTED 34 GiB staged floor, below the admitted
    // 38 GiB resident floor (both from `mlx_widened_gb`) — and far below the fitted f297 cap
    // peak's admitted ceiling, which is what makes the cap row the binding refusal.
    let host_gb = mlx_widened_gb(34, 0.5);
    let requested = VideoAdmissionGeometry {
        decode_pass: VideoDecodePass::Tiled,
        ..geometry(305, VideoGeometryRole::Requested)
    };
    assert!(
        matches!(
            select_once_with_curves(&contract, &curves, budget(host_gb), requested),
            VideoRungSelection::Selected {
                rung: StrategyRung::StagedResidency,
                ..
            }
        ),
        "the tiled request itself falls back to the widened 34 GiB staged floor"
    );

    let mut selector = selector_with_curves(&contract, Some(&curves), budget(host_gb));
    let verdict = video_admission(
        "ltx_2_3",
        VideoLane::Mlx,
        1280,
        704,
        305,
        None,
        &mut selector,
    );
    let VideoAdmission::Refused { geometry, .. } = verdict else {
        panic!("the fitted f297 cap must reject the graded set: {verdict:?}");
    };
    assert_eq!(geometry.frames, 305);
    assert_eq!(geometry.decode_pass_frames, 297);
    assert_eq!(geometry.estimate_frames(), 297);
    assert_eq!(geometry.decode_pass, VideoDecodePass::SinglePass);
    assert_eq!(geometry.role, VideoGeometryRole::SinglePassDecodeCap);
    assert_eq!(
        selector.selections.len(),
        1,
        "only the tiled request selected"
    );
}

#[test]
fn same_rung_cap_binding_carries_cap_peak_but_actual_request_geometry() {
    // 40/20 rather than the historical 90/45 (epic 22505 feature-end fix round): the floor
    // allowance re-derivation raised every floor's admitted ceiling by ~3.1x its activation term,
    // and at 90/45 the REQUESTED row's staged floor (63 GiB raw) would out-demand the fitted cap
    // row and flip which row binds. At 32/16 the staged floor is 34 GiB raw, its admitted ceiling
    // sits back under the cap's, and the cap row is again the binding one — the premise this test
    // exists to exercise. The window assertions below check that ordering rather than assume it.
    let contract = fixture_contract(90, 45, &[MemoryStrategy::StagedResidency]);
    let generator = fixture_generator(Some(contract.clone()));
    let mut curves = fixture_curve_bundle();
    // Structural fixture only: extend the copy to the 297-frame cap. Production remains bounded by
    // the generated campaign hull and makes no claim at this geometry.
    curves.curves[0].measured_geometry_hull = vec![
        VideoCurveHullPoint {
            pixels: 393_216,
            voxels: 393_216 * 121,
        },
        VideoCurveHullPoint {
            pixels: 901_120,
            voxels: 901_120 * 121,
        },
        VideoCurveHullPoint {
            pixels: 901_120,
            voxels: 901_120 * 297,
        },
        VideoCurveHullPoint {
            pixels: 393_216,
            voxels: 393_216 * 361,
        },
    ];
    let cap = VideoAdmissionGeometry {
        width: 1280,
        height: 704,
        frames: 305,
        decode_pass_frames: 297,
        batch: 1,
        decode_pass: VideoDecodePass::SinglePass,
        role: VideoGeometryRole::SinglePassDecodeCap,
    };
    let (expected_peak, expected_basis) = {
        let selector = selector_with_curves(&contract, Some(&curves), budget(95.0));
        let engaged = contract.engaged_composition(MemoryStrategy::StagedResidency);
        let (peaks, basis, ..) =
            fitted_or_floor_phase_peaks(&selector, cap, MemoryStrategy::StagedResidency, &engaged);
        (peaks.peak_bytes(), basis)
    };

    // The basis this window is built on. Asserted, not assumed: the whole window below is computed
    // from the fitted-curve allowance, so a change that demoted this candidate to a floor would
    // otherwise leave the test passing against arithmetic that no longer describes production.
    assert_eq!(
        expected_basis,
        CandidateBasis::EstimateFittedCurve,
        "the cap candidate must be the fitted curve for this window to mean anything"
    );

    // 0.5 GiB above the larger of the two staged candidates' admitted ceilings — the fitted cap
    // row and the REQUESTED row (whose out-of-hull geometry falls to the staged floor, admitted
    // behind the floor's activation-term allowance) — and below the admitted resident floor, so
    // both geometries select STAGED and the same-rung tie is what is under test. sc-22508: each
    // allowance is named by its candidate's own basis. This mirror declares the term production
    // declares for that basis — `None` for a fitted curve, and for a floor the activation slice
    // of the peak itself, exactly as `LadderVideoSelector::select` derives it.
    let admitted_gb = |geometry: VideoAdmissionGeometry| -> f64 {
        let selector = selector_with_curves(&contract, Some(&curves), budget(95.0));
        let engaged = contract.engaged_composition(MemoryStrategy::StagedResidency);
        let (peaks, basis, ..) = fitted_or_floor_phase_peaks(
            &selector,
            geometry,
            MemoryStrategy::StagedResidency,
            &engaged,
        );
        crate::memory_strategy::peak_bytes_to_gb(crate::memory_strategy::admitted_peak_bytes(
            crate::ladder_margin_policy::AdmissionSubject {
                backend: gen_core::MemoryBackend::Mlx,
                basis,
                unmodeled_activation_bytes: matches!(basis, CandidateBasis::EstimateFloor).then(
                    || {
                        peaks.peak_bytes().saturating_sub(
                            crate::mlx_fit_gate::estimate_floor_weights_bytes(&contract, &engaged),
                        )
                    },
                ),
            },
            peaks.peak_bytes(),
        ))
    };
    let requested_ceiling_gb = admitted_gb(geometry(305, VideoGeometryRole::Requested));
    let cap_ceiling_gb = admitted_gb(cap);
    assert!(
        requested_ceiling_gb < cap_ceiling_gb,
        "the cap row must be the binding (most demanding) staged candidate, or the same-rung tie \
         below has nothing to retain: requested {requested_ceiling_gb}, cap {cap_ceiling_gb}"
    );
    let host_gb = cap_ceiling_gb.max(requested_ceiling_gb) + 0.5;
    // The resident floor is 32 GiB of weights plus this request's 18 GiB headroom = 50 GiB raw,
    // admitted behind the allowance on its 18 GiB activation term (`mlx_widened_gb`) — the
    // allowance is a fraction of the activation term, not a second copy of it.
    assert!(
        host_gb < mlx_widened_gb(90 + FIXTURE_HEADROOM_GIB, 0.0),
        "the staged-not-resident window must exist: {host_gb}"
    );

    let mut request = inputs(305, budget(host_gb), FIXTURE_HEADROOM_GIB * GIB);
    request.fps = 30;
    let outcome = admit_video_generation_with_curves(&generator, request, Some(&curves));
    let context = outcome
        .context
        .expect("requested and cap geometries both select staged");
    assert_eq!(context.selection.strategy, MemoryStrategy::StagedResidency);
    assert_eq!(
        context.predicted_peak_bytes, expected_peak,
        "same-rung tie must retain the cap's higher raw fitted peak"
    );
    assert_eq!(
        context.geometry.frames, 305,
        "provider scope validates the actual request, never the binding cap geometry"
    );
    assert_eq!(context.geometry.width, 1280);
    assert_eq!(context.geometry.height, 704);
    assert_eq!(
        context.evidence_revision,
        "ltx_2_3:ltx-video:ltx_2_3:ltx_2_3:mlx:q8:distilled:conv:text_to_video:refnone-0:fps30:none:staged_residency:eager_materialization:b1:abi3:single_pass:87a27d5dcab7:sc-18808-ltx-2-3-mlx-t2v-staged-capture-v1"
    );
    assert!(outcome.refusal.is_none());
}

// --------------------------------------------------------------------------------------------
// sc-22507 (epic 22505): anchor + analytic derivation. One measured anchor per
// (model, tier, lane) prices a never-measured (geometry, frames) cell; the selector admits from
// the derived estimate when it fits.
// --------------------------------------------------------------------------------------------

/// The calibration campaign the packaged LTX-2.5 anchors were extracted from. The anchor path
/// requires the contract to still name it, exactly as the fitted path requires its own fingerprint.
const LTX25_ANCHOR_FINGERPRINT: &str = "sc-18797-ltx-2-5-mlx-ladder-v1";

/// A conformant LTX-2.5 contract on the MLX lane whose identity matches the packaged anchors.
fn ltx25_fixture_contract(rungs: &[MemoryStrategy]) -> MemoryProviderContract {
    let mut contract = fixture_contract(20, 4, rungs);
    contract.provider_id = "ltx_2_5".to_owned();
    contract.calibration = Some(MemoryCalibrationIdentity {
        abi: gen_core::MEMORY_CALIBRATION_ABI,
        fingerprint: LTX25_ANCHOR_FINGERPRINT.to_owned(),
        load_shape: LoadShape::EagerMaterialization,
    });
    assert!(contract.conformance_errors().is_empty());
    contract
}

/// The pipeline cell the packaged `q8` anchor was measured on. The corpus measures no
/// `q8 distilled/*` cell at all, so `distilled` here is not an alternative — it is the
/// unmeasured-cell control below.
fn ltx25_identity() -> VideoRequestIdentity<'static> {
    VideoRequestIdentity {
        model_id: "ltx_2_5",
        model_family: "ltx-video",
        route: "ltx_2_5",
        mode: "text_to_video",
        reference_count: 0,
        reference_shape: "none",
        fps: 25,
        overlay: None,
        lane: VideoLane::Mlx,
        tier: tier(),
        transformer_variant: Some(Ltx25TransformerVariant::Dev),
        decoder: Some(Ltx25Decoder::DiffVae),
        calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
    }
}

/// The geometry deliberately absent from the retained corpus: 640x640 was measured only at
/// f145, and no record at any geometry was measured at 89 frames.
fn ltx25_unmeasured_geometry() -> VideoAdmissionGeometry {
    VideoAdmissionGeometry {
        width: 640,
        height: 640,
        frames: 89,
        decode_pass_frames: 89,
        batch: 1,
        decode_pass: VideoDecodePass::SinglePass,
        role: VideoGeometryRole::Requested,
    }
}

/// `None` when the packaged store carries no q8 dev/diffvae MLX anchor for LTX-2.5 (sc-22512,
/// E8/E9). Currency is deliberately not part of this helper: selector tests restamp the packaged
/// store to the live content-derived closure and must retain their anchor-path coverage when a pin
/// changes. Only the production-funnel test asks whether the packaged anchor itself is current.
fn ltx25_expected_derived_peaks() -> Option<sceneworks_core::memory_anchor::AnchorDerivedPhases> {
    let anchor = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .expect("packaged anchors load")
        .anchor_for(
            "ltx_2_5",
            sceneworks_core::memory_anchor::AnchorBackend::Mlx,
            "q8",
            Ltx25TransformerVariant::Dev,
            Ltx25Decoder::DiffVae,
        )?;
    Some(
        anchor
            .derive_video_phase_peaks(sceneworks_core::memory_anchor::AnchorDeriveRequest {
                width: 640,
                height: 640,
                frames: 89,
                decode_tiled: false,
                transformer_windowed: false,
                deferred_materialization: false,
            })
            .expect("the unmeasured geometry is derivable"),
    )
}

#[test]
fn an_unmeasured_ltx25_geometry_is_admitted_from_the_anchor_derived_estimate() {
    let contract = ltx25_fixture_contract(&[]);
    let Some(expected) = ltx25_expected_derived_peaks() else {
        return;
    };
    // sc-22738: the PACKAGED store, stale or not. Currency is a re-capture signal for the probe
    // tooling; the runtime derives from the anchor either way.
    let anchors = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .expect("the packaged anchor store loads");

    let mut selector =
        LadderVideoSelector::new(ltx25_identity(), &contract, budget(128.0), 18 * GIB, 0)
            .with_anchor_store(Some(anchors));
    let verdict = selector.select(ltx25_unmeasured_geometry());
    let VideoRungSelection::Selected { rung, .. } = verdict else {
        panic!("expected an anchor-derived selection, got {verdict:?}");
    };
    assert_eq!(rung, StrategyRung::Resident);
    assert_eq!(selector.selections.len(), 1);
    // The selected candidate carries the anchor derivation, not the weights+headroom floor: the
    // raw predicted peak is exactly the core derivation's max phase, and the evidence revision
    // names the anchor it came from.
    assert_eq!(
        selector.selections[0].predicted_peak_bytes,
        expected.peak_bytes()
    );
    assert_eq!(
        selector.selections[0].evidence_revision,
        "ltx_2_5:mlx:q8:dev:diffvae:sc-18797-ltx-2-5-mlx-ladder-v1:imc-7f8186376a9a3143ebee"
    );

    // Differential control: the SAME request without an anchor store falls back to the
    // phase-blind floor — a different peak and the floor's evidence label — proving the anchor
    // path, not the floor, carried the admission above.
    let mut floored =
        LadderVideoSelector::new(ltx25_identity(), &contract, budget(128.0), 18 * GIB, 0)
            .with_anchor_store(None);
    let floor_verdict = floored.select(ltx25_unmeasured_geometry());
    assert!(matches!(floor_verdict, VideoRungSelection::Selected { .. }));
    assert_ne!(
        floored.selections[0].predicted_peak_bytes,
        expected.peak_bytes()
    );
    assert_eq!(
        floored.selections[0].evidence_revision,
        "video-estimate-floor-v1"
    );
}

#[test]
fn the_production_funnel_admits_an_unmeasured_ltx25_geometry_from_the_anchor() {
    // The production entry point requires packaged request evidence before probing. LTX-2.5 has
    // no fitted curve, so this passes only because the packaged anchor store covers the request;
    // the admitted context must then carry the anchor-derived peak end-to-end.
    let generator = fixture_generator(Some(ltx25_fixture_contract(&[])));
    let Some(expected) = ltx25_expected_derived_peaks() else {
        return;
    };
    // sc-22738: the funnel reads the PACKAGED store, which is STALE against the ledger today.
    // A stale anchor still prices the request, so this runs unconditionally.
    let mut request = inputs(89, budget(128.0), 18 * GIB);
    request.model_id = "ltx_2_5";
    request.route = "ltx_2_5";
    request.transformer_variant = Some(Ltx25TransformerVariant::Dev);
    request.decoder = Some(Ltx25Decoder::DiffVae);
    request.width = 640;
    request.height = 640;
    request.fps = 25;
    let outcome = admit_video_generation(&generator, request);
    assert!(outcome.refusal.is_none(), "{:?}", outcome.refusal);
    let context = outcome
        .context
        .expect("the anchor-covered request must reach the ladder and select");
    assert_eq!(context.selection.strategy, MemoryStrategy::Resident);
    assert_eq!(context.predicted_peak_bytes, expected.peak_bytes());
    assert_eq!(
        context.evidence_revision,
        "ltx_2_5:mlx:q8:dev:diffvae:sc-18797-ltx-2-5-mlx-ladder-v1:imc-7f8186376a9a3143ebee"
    );

    // Control: the identical request under a model id with no anchor (and no fitted curve) is
    // not covered by packaged evidence, so the production gate stays failed open.
    let mut uncovered = inputs(89, budget(128.0), 18 * GIB);
    uncovered.model_id = "ltx_2_5_nonexistent";
    uncovered.route = "ltx_2_5";
    uncovered.transformer_variant = Some(Ltx25TransformerVariant::Dev);
    uncovered.decoder = Some(Ltx25Decoder::DiffVae);
    uncovered.width = 640;
    uncovered.height = 640;
    uncovered.fps = 25;
    assert_eq!(
        admit_video_generation(&generator, uncovered),
        VideoAdmissionOutcome::default(),
        "no packaged evidence must keep the historical fail-open behavior"
    );
}

#[test]
fn the_anchor_derived_estimate_admits_when_it_fits_and_refuses_when_it_does_not() {
    let contract = ltx25_fixture_contract(&[]);
    let Some(expected) = ltx25_expected_derived_peaks() else {
        return;
    };
    // sc-22508: an anchor-derived peak is FULLY PRICED by the derivation (coefficient uncertainty
    // inside the coefficients, the allocator envelope in `ANCHOR_ALLOCATOR_ENVELOPE_MARGIN`), so
    // the selector adds nothing and the admitted ceiling IS the derived peak.
    let widened_gb = crate::memory_strategy::peak_bytes_to_gb(expected.peak_bytes());
    // sc-22738: the PACKAGED store, stale or not. Currency is a re-capture signal for the probe
    // tooling; the runtime derives from the anchor either way.
    let anchors = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .expect("the packaged anchor store loads");

    let mut fits = LadderVideoSelector::new(
        ltx25_identity(),
        &contract,
        budget(widened_gb + 0.5),
        18 * GIB,
        0,
    )
    .with_anchor_store(Some(anchors));
    assert!(matches!(
        fits.select(ltx25_unmeasured_geometry()),
        VideoRungSelection::Selected { .. }
    ));

    let mut refused = LadderVideoSelector::new(
        ltx25_identity(),
        &contract,
        budget(widened_gb - 0.5),
        18 * GIB,
        0,
    )
    .with_anchor_store(Some(anchors));
    assert!(matches!(
        refused.select(ltx25_unmeasured_geometry()),
        VideoRungSelection::Reject { .. }
    ));
}

/// The retained corpus measures no `q8 distilled/conv` cell. Since the epic 22505 feature-end fix
/// round (E2) that request no longer falls to the phase-blind floor: it derives from the
/// `q8 dev/diffvae` SIBLING anchor plus the BOUND component deltas — the distillation LoRA's and
/// the conv decoder's shipped file sizes — and the evidence revision names the sibling honestly.
/// A store with the deltas stripped still falls to the floor: no bound size, no derivation.
#[test]
fn an_unmeasured_pipeline_cell_derives_from_the_sibling_anchor_plus_the_bound_deltas() {
    let contract = ltx25_fixture_contract(&[]);
    let cell_identity = || {
        let mut identity = ltx25_identity();
        identity.transformer_variant = Some(Ltx25TransformerVariant::Distilled);
        identity.decoder = Some(Ltx25Decoder::Conv);
        identity
    };
    let mut store = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .expect("the packaged anchor store loads")
        .clone();
    // Keep only the `q8 dev/diffvae` sibling measured in this fixture even after SW-F398 measured
    // all 4 LTX-2.5 axes, so `q8 distilled/conv` continues to exercise sibling + bound-delta derivation.
    let is_non_dev_diffvae_ltx25_q8 = |a: &sceneworks_core::memory_anchor::MemoryAnchor| {
        a.model_id == "ltx_2_5"
            && a.backend == sceneworks_core::memory_anchor::AnchorBackend::Mlx
            && a.tier == "q8"
            && !(a.transformer_variant == Some(Ltx25TransformerVariant::Dev)
                && a.decoder == Some(Ltx25Decoder::DiffVae))
    };
    store.anchors.retain(|a| !is_non_dev_diffvae_ltx25_q8(a));
    store
        .regime_anchors
        .retain(|a| !is_non_dev_diffvae_ltx25_q8(a));
    let geometry = ltx25_unmeasured_geometry();
    let expected = store.derive_video_phase_peaks_for_cell(
        "ltx_2_5",
        sceneworks_core::memory_anchor::AnchorBackend::Mlx,
        "q8",
        Some(Ltx25TransformerVariant::Distilled),
        Some(Ltx25Decoder::Conv),
        sceneworks_core::memory_anchor::AnchorDeriveRequest {
            width: geometry.width,
            height: geometry.height,
            frames: geometry.estimate_frames(),
            decode_tiled: false,
            transformer_windowed: false,
            deferred_materialization: false,
        },
    );
    let expected = expected.expect("the sibling+delta fall-through prices the unmeasured cell");
    assert!(
        expected.delta_bytes > 0,
        "the derivation must cross an axis with a bound delta, or this test asks nothing"
    );

    let mut selector =
        LadderVideoSelector::new(cell_identity(), &contract, budget(128.0), 18 * GIB, 0);
    selector.anchors = Some(&store);
    assert!(matches!(
        selector.select(geometry),
        VideoRungSelection::Selected { .. }
    ));
    // sc-22738: unconditional. The packaged sibling is STALE against the ledger today, and a
    // stale sibling prices the cell exactly as a current one does.
    assert_eq!(
        selector.selections[0].evidence_revision, expected.anchor.id,
        "the unmeasured cell must be priced from the sibling anchor, named honestly"
    );
    assert_eq!(
        selector.selections[0].predicted_peak_bytes,
        expected.phases.peak_bytes(),
        "the selected peak is the sibling+delta derivation, byte for byte"
    );

    // The floor control: strip the component deltas and the fall-through refuses, so the request
    // keeps the phase-blind floor rather than a guessed size.
    let mut deltaless = store.clone();
    deltaless.component_deltas.clear();
    let mut selector =
        LadderVideoSelector::new(cell_identity(), &contract, budget(128.0), 18 * GIB, 0);
    selector.anchors = Some(&deltaless);
    assert!(matches!(
        selector.select(geometry),
        VideoRungSelection::Selected { .. }
    ));
    assert_eq!(
        selector.selections[0].evidence_revision, "video-estimate-floor-v1",
        "an axis with no bound delta must fall to the floor"
    );
    if let Some(anchor_derived) = ltx25_expected_derived_peaks() {
        assert_ne!(
            selector.selections[0].predicted_peak_bytes,
            anchor_derived.peak_bytes()
        );
    }
}

/// sc-22512 (epic 22505, AC1): a model the packaged anchor store has NO row for at all is not a
/// failure anywhere in the pipeline.
///
/// Both halves are proved here. (a) The coverage machinery classifies the zero-anchor model
/// GRACEFULLY: the packaged store loads and every lookup axis misses by returning `None`, never a
/// panic or an `Err`. (b) The selector still ADMITS the request — `Selected`, carrying the
/// conservative analytic estimate (`video-estimate-floor-v1`) at a peak that is provably NOT an
/// anchor-derived one. Absence never blocks; a measurement only ever sharpens the estimate.
///
/// The zero-anchor MODEL is the subject, not a suppressed store: `with_anchor_store(None)` only
/// proves the store-absent path, so it is asserted alongside as a control rather than instead of.
/// The final leg proves the admission is a real budget-sensitive estimate and not a rubber stamp.
#[test]
fn a_model_with_zero_anchors_is_classified_gracefully_and_admitted_from_the_analytic_estimate() {
    use sceneworks_core::memory_anchor::AnchorBackend;

    /// A provider/model id the packaged store carries no row for, by construction.
    const ZERO_ANCHOR_MODEL: &str = "sc22512_model_with_no_anchors";

    // (a) Coverage: the store answers about an entirely unknown model without failing.
    let store = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .expect("the packaged anchor store loads");
    assert!(
        !store
            .anchors
            .iter()
            .any(|anchor| anchor.model_id == ZERO_ANCHOR_MODEL),
        "the fixture must genuinely have zero anchors, else this test proves nothing"
    );
    for backend in [AnchorBackend::Mlx, AnchorBackend::Candle] {
        for tier_key in ["bf16", "q8", "q4"] {
            for variant in [
                Ltx25TransformerVariant::Dev,
                Ltx25TransformerVariant::Distilled,
            ] {
                for decoder in [Ltx25Decoder::Conv, Ltx25Decoder::DiffVae] {
                    assert!(
                        store
                            .anchor_for(ZERO_ANCHOR_MODEL, backend, tier_key, variant, decoder)
                            .is_none(),
                        "a zero-anchor model must MISS gracefully on \
                         ({backend:?}, {tier_key}, {variant:?}, {decoder:?})"
                    );
                }
            }
        }
    }

    // (b) Admission: the same model is selected from the conservative analytic estimate.
    let mut contract = ltx25_fixture_contract(&[]);
    contract.provider_id = ZERO_ANCHOR_MODEL.to_owned();
    let zero_anchor_identity = || {
        let mut identity = ltx25_identity();
        // Model, route and provider move together: the request is coherently ABOUT a model the
        // store has never heard of, not an LTX-2.5 request wearing a foreign model id (which the
        // shared selector would exclude on the route/provider handshake, masking the question).
        identity.model_id = ZERO_ANCHOR_MODEL;
        identity.route = ZERO_ANCHOR_MODEL;
        identity
    };

    let mut selector = LadderVideoSelector::new(
        zero_anchor_identity(),
        &contract,
        budget(128.0),
        18 * GIB,
        0,
    );
    let verdict = selector.select(ltx25_unmeasured_geometry());
    assert!(
        matches!(verdict, VideoRungSelection::Selected { .. }),
        "a model with zero anchors must be ADMITTED under the analytic estimate, got {verdict:?}"
    );
    assert_eq!(
        selector.selections[0].evidence_revision, "video-estimate-floor-v1",
        "the admission must come from the conservative analytic estimate"
    );
    if let Some(anchor_derived) = ltx25_expected_derived_peaks() {
        assert_ne!(
            selector.selections[0].predicted_peak_bytes,
            anchor_derived.peak_bytes(),
            "an anchor-derived peak here would mean the zero-anchor model borrowed another \
             model's measurements"
        );
    }

    // Control: suppressing the store entirely reaches the SAME estimate, so the admission above is
    // the zero-anchor-model path and not an artefact of which store was consulted.
    let mut store_absent = LadderVideoSelector::new(
        zero_anchor_identity(),
        &contract,
        budget(128.0),
        18 * GIB,
        0,
    )
    .with_anchor_store(None);
    assert!(matches!(
        store_absent.select(ltx25_unmeasured_geometry()),
        VideoRungSelection::Selected { .. }
    ));
    assert_eq!(
        store_absent.selections[0].predicted_peak_bytes,
        selector.selections[0].predicted_peak_bytes
    );

    // The estimate is real: at its own predicted peak the request admits, and half a GiB under it
    // the very same request refuses. Read off the selection the selector actually made rather than
    // re-widened here — sc-22508 moved the margin into the derivation, so charging it again would
    // double-count. Same derivation as the sibling anchor test above, never a magic float.
    let widened_gb = crate::memory_strategy::peak_bytes_to_gb(
        crate::memory_strategy::floor_admitted_peak_bytes(
            gen_core::MemoryBackend::Mlx,
            selector.selections[0].predicted_peak_bytes,
            Some(FIXTURE_HEADROOM_GIB * GIB),
        ),
    );
    let mut fits = LadderVideoSelector::new(
        zero_anchor_identity(),
        &contract,
        budget(widened_gb + 0.5),
        18 * GIB,
        0,
    );
    assert!(matches!(
        fits.select(ltx25_unmeasured_geometry()),
        VideoRungSelection::Selected { .. }
    ));
    let mut refused = LadderVideoSelector::new(
        zero_anchor_identity(),
        &contract,
        budget(widened_gb - 0.5),
        18 * GIB,
        0,
    );
    assert!(
        matches!(
            refused.select(ltx25_unmeasured_geometry()),
            VideoRungSelection::Reject { .. }
        ),
        "the analytic estimate must stay budget-sensitive, or the admission above is a rubber stamp"
    );

    // (c) The PRODUCTION entry path, not just the selector. Everything above drives
    // `LadderVideoSelector` directly, which is one layer below what a real job calls, so on its own
    // it could stay green while `admit_video_generation` refused the same zero-anchor request at an
    // earlier branch. One leg through the production entry closes that gap: the same coherent
    // zero-anchor request must produce NO refusal.
    let mut zero_anchor_contract = ltx25_fixture_contract(&[]);
    zero_anchor_contract.provider_id = ZERO_ANCHOR_MODEL.to_owned();
    let generator = fixture_generator(Some(zero_anchor_contract));
    let mut request = inputs(89, budget(128.0), 0);
    request.model_id = ZERO_ANCHOR_MODEL;
    request.model_family = ZERO_ANCHOR_MODEL;
    request.route = ZERO_ANCHOR_MODEL;
    request.width = 640;
    request.height = 640;
    let outcome = admit_video_generation(&generator, request);
    assert_eq!(
        outcome.refusal, None,
        "a model with zero anchors must not be refused at the production admission entry: \
         {outcome:?}"
    );
}

/// An anchor store whose anchors cite a loader closure that no longer matches the declaration —
/// i.e. the model's own loader source moved since the measurement (sc-22511). Under sc-22738 this
/// is a RE-CAPTURE SIGNAL for the probe tooling, not a demotion: the flipped assertions below prove
/// such a store derives, selects and gates exactly as the packaged one does.
fn staled_loader_anchor_store() -> sceneworks_core::memory_anchor::MemoryAnchorStore {
    let mut doctored: serde_json::Value =
        serde_json::from_str(sceneworks_core::memory_anchor::PACKAGED_MEMORY_ANCHORS)
            .expect("packaged anchors parse");
    for anchor in doctored["anchors"]
        .as_array_mut()
        .expect("the store carries anchors")
    {
        anchor["source"]["loaderClosureDigest"] = serde_json::json!("f".repeat(64));
    }
    sceneworks_core::memory_anchor::load_memory_anchors(&doctored.to_string())
        .expect("a doctored currency digest is still a well-formed store")
}

/// Every identity axis the anchor derivation binds, exercised one mutation at a time — and, in the
/// opposite direction, every currency axis that binds NOTHING.
///
/// `anchor_derived_phase_peaks` is called directly here because a foreign provider id also makes the
/// CONTRACT undecidable to the shared selector, which would mask the anchor guard behind an
/// unrelated (and equally safe) demotion. The end-to-end control below then proves one of these axes
/// really does land on the phase-blind floor through `select`.
///
/// CURRENCY DEMOTES NOTHING (sc-22738, Michael's standing rule: the runtime always behaves as if
/// the measurement were valid). The calibration axes — an absent calibration identity, a moved ABI,
/// a later campaign's fingerprint — and the loader closure itself are all asserted in the SAME
/// direction below: none of them may demote an anchor. Currency is a re-capture signal for the
/// probe tooling only.
///
/// MUTATION (b): re-adding a `loader_closure_digest` comparison to `anchor_derived_phase_peaks` or
/// `anchor_evidence_covers_request` — against the declaration in `PACKAGED_ANCHOR_LOADER_CLOSURES`
/// — reds the `staled_loader_anchor_store` half of this test, because a doctored store then stops
/// deriving.
#[test]
fn a_foreign_identity_does_not_reach_the_anchor_derivation_but_a_moved_loader_closure_does() {
    let mut fixture_store = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .expect("the packaged anchor store loads")
        .clone();
    // Pin the fixture's pre-SW-F398 LTX-2.5 axis state so this test keeps exercising:
    // (1) an exact tiled anchor (`dev/conv`) refusing an unbounded request without sibling fallback,
    // (2) an unmeasured variant (`distilled/diffvae`) deriving via sibling + bound delta.
    for anchor in &mut fixture_store.anchors {
        if anchor.model_id == "ltx_2_5"
            && anchor.backend == sceneworks_core::memory_anchor::AnchorBackend::Mlx
            && anchor.tier == "q8"
            && anchor.transformer_variant == Some(Ltx25TransformerVariant::Dev)
            && anchor.decoder == Some(Ltx25Decoder::Conv)
        {
            anchor.measured_regime.decode_tiled = true;
        }
    }
    let is_q8_distilled_diffvae = |a: &sceneworks_core::memory_anchor::MemoryAnchor| {
        a.model_id == "ltx_2_5"
            && a.backend == sceneworks_core::memory_anchor::AnchorBackend::Mlx
            && a.tier == "q8"
            && a.transformer_variant == Some(Ltx25TransformerVariant::Distilled)
            && a.decoder == Some(Ltx25Decoder::DiffVae)
    };
    fixture_store
        .anchors
        .retain(|a| !is_q8_distilled_diffvae(a));
    fixture_store
        .regime_anchors
        .retain(|a| !is_q8_distilled_diffvae(a));

    let baseline_contract = ltx25_fixture_contract(&[]);
    let derived = |identity: VideoRequestIdentity<'_>, contract: &MemoryProviderContract| {
        let mut selector = LadderVideoSelector::new(identity, contract, budget(128.0), 18 * GIB, 0);
        selector.anchors = Some(&fixture_store);
        anchor_derived_phase_peaks(&selector, ltx25_unmeasured_geometry(), &[])
            .map(|(_, anchor_id)| anchor_id.to_owned())
    };

    // sc-22738: the baseline is UNCONDITIONAL. The packaged LTX-2.5 anchor is stale against the
    // ledger today, and it must still reach the derivation — that is the rule this test now guards.
    let baseline = derived(ltx25_identity(), &baseline_contract);
    assert_eq!(
        baseline.as_deref(),
        Some("ltx_2_5:mlx:q8:dev:diffvae:sc-18797-ltx-2-5-mlx-ladder-v1:imc-7f8186376a9a3143ebee"),
        "the conformant baseline must reach the anchor, or every mutation below proves nothing"
    );

    // Identity axes: family, mode, route, and pipeline cell.
    for (label, mutate) in [
        (
            "foreign family",
            (|identity: &mut VideoRequestIdentity<'static>| identity.model_family = "ltx-video-x")
                as fn(&mut VideoRequestIdentity<'static>),
        ),
        ("foreign mode", |identity| identity.mode = "image_to_video"),
        ("foreign route", |identity| identity.route = "ltx_2_5_eros"),
        // "unmeasured decoder" (dev/conv) is NOT an unmeasured cell: it carries its own exact
        // anchor, whose TILED measured regime refuses this unbounded request — and an exact
        // anchor's regime refusal deliberately does not fall through to a sibling (the measured
        // cell's own evidence may not be bypassed by a delta).
        ("unmeasured decoder", |identity| {
            identity.decoder = Some(Ltx25Decoder::Conv)
        }),
        ("absent pipeline identity", |identity| {
            identity.transformer_variant = None
        }),
    ] {
        let mut identity = ltx25_identity();
        mutate(&mut identity);
        assert_eq!(
            derived(identity, &baseline_contract),
            None,
            "{label} must not reach the anchor derivation"
        );
    }

    // An UNMEASURED variant is no longer a refusal (epic 22505 feature-end fix round, E2): the
    // cell derives from the dev/diffvae SIBLING anchor plus the bound distillation-LoRA delta,
    // and the evidence names the sibling — never pretends to be a distilled measurement.
    let mut unmeasured_variant = ltx25_identity();
    unmeasured_variant.transformer_variant = Some(Ltx25TransformerVariant::Distilled);
    assert_eq!(
        derived(unmeasured_variant, &baseline_contract).as_deref(),
        Some("ltx_2_5:mlx:q8:dev:diffvae:sc-18797-ltx-2-5-mlx-ladder-v1:imc-7f8186376a9a3143ebee"),
        "the unmeasured variant must derive from its sibling anchor plus the bound delta"
    );

    // Contract axes: the provider that produced the measurement, and calibration currency.
    let mut foreign_provider = ltx25_fixture_contract(&[]);
    foreign_provider.provider_id = "ltx_2_5_community_rehost".to_owned();

    let mut absent_calibration = ltx25_fixture_contract(&[]);
    absent_calibration.calibration = None;

    let mut foreign_fingerprint = ltx25_fixture_contract(&[]);
    foreign_fingerprint.calibration = Some(MemoryCalibrationIdentity {
        abi: gen_core::MEMORY_CALIBRATION_ABI,
        fingerprint: "sc-99999-some-later-campaign-v1".to_owned(),
        load_shape: LoadShape::EagerMaterialization,
    });

    assert_eq!(
        derived(ltx25_identity(), &foreign_provider),
        None,
        "a foreign provider must not reach the anchor derivation"
    );

    // E9: the calibration axes are PROVENANCE. An absent calibration identity, a moved ABI and a
    // later campaign's fingerprint all leave an anchor whose loader never moved authoritative.
    for (label, contract, abi) in [
        (
            "no calibration identity",
            &absent_calibration,
            gen_core::MEMORY_CALIBRATION_ABI,
        ),
        (
            "later campaign fingerprint",
            &foreign_fingerprint,
            gen_core::MEMORY_CALIBRATION_ABI,
        ),
        (
            "moved calibration ABI",
            &baseline_contract,
            gen_core::MEMORY_CALIBRATION_ABI + 1,
        ),
    ] {
        let mut identity = ltx25_identity();
        identity.calibration_abi = abi;
        assert!(
            derived(identity, contract).is_some(),
            "{label} must NOT demote an anchor whose loader closure is unchanged"
        );
    }

    // THE FLIPPED AXIS (sc-22738). The model's own loader closure moved since the measurement, and
    // the derivation is UNCHANGED: same anchor, same phase peaks, same selection, same admitted
    // evidence — the runtime always behaves as if the measurement were valid. Currency is a
    // re-capture signal for the probe tooling, never a demotion at request time.
    let staled = staled_loader_anchor_store();
    let derive_with = |store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>| {
        let selector = LadderVideoSelector::new(
            ltx25_identity(),
            &baseline_contract,
            budget(128.0),
            18 * GIB,
            0,
        )
        .with_anchor_store(store);
        anchor_derived_phase_peaks(&selector, ltx25_unmeasured_geometry(), &[])
            .map(|(peaks, anchor_id)| (peaks, anchor_id.to_owned()))
    };
    let packaged_derivation =
        derive_with(sceneworks_core::memory_anchor::packaged_memory_anchors());
    assert!(
        packaged_derivation.is_some(),
        "the packaged store must derive, or the stale comparison below proves nothing"
    );
    assert_eq!(
        derive_with(Some(&staled)),
        packaged_derivation,
        "a moved loader closure must derive exactly as the current store does"
    );

    // End-to-end control: the selection through `select` is the same one too — never the
    // phase-blind floor.
    let select_with = |store: Option<&sceneworks_core::memory_anchor::MemoryAnchorStore>| {
        let mut selector = LadderVideoSelector::new(
            ltx25_identity(),
            &baseline_contract,
            budget(128.0),
            18 * GIB,
            0,
        )
        .with_anchor_store(store);
        let verdict = selector.select(ltx25_unmeasured_geometry());
        let candidate = &selector.selections[0];
        (
            verdict,
            candidate.evidence_revision.clone(),
            candidate.predicted_peak_bytes,
        )
    };
    let packaged_selection = select_with(sceneworks_core::memory_anchor::packaged_memory_anchors());
    assert_ne!(
        packaged_selection.1, "video-estimate-floor-v1",
        "the packaged store must carry an anchor-derived selection here"
    );
    assert_eq!(
        select_with(Some(&staled)),
        packaged_selection,
        "a moved loader closure must not demote the anchor derivation to the floor"
    );

    // …and the evidence gate stays OPEN on exactly the same event, through the same seam.
    let mut request = inputs(89, budget(128.0), 18 * GIB);
    request.model_id = "ltx_2_5";
    request.route = "ltx_2_5";
    request.transformer_variant = Some(Ltx25TransformerVariant::Dev);
    request.decoder = Some(Ltx25Decoder::DiffVae);
    request.width = 640;
    request.height = 640;
    request.fps = 25;
    assert!(
        anchor_evidence_covers_request(
            sceneworks_core::memory_anchor::packaged_memory_anchors(),
            &baseline_contract,
            &request
        ),
        "the packaged anchors cover this request, so the gate must be open"
    );
    assert!(
        anchor_evidence_covers_request(Some(&staled), &baseline_contract, &request),
        "a moved loader closure must not close the anchor evidence gate"
    );
    // The campaign fingerprint moving does not close it either — provenance, not currency.
    assert!(
        anchor_evidence_covers_request(
            sceneworks_core::memory_anchor::packaged_memory_anchors(),
            &foreign_fingerprint,
            &request
        ),
        "a later campaign fingerprint must not close the anchor evidence gate"
    );
}

// ---------------------------------------------------------------------------------------------
// sc-22736: a Wan 2.2 / SCAIL-2 anchor — axis-free, measured WITH its reference — is consumed.
// ---------------------------------------------------------------------------------------------

/// A synthetic `wan_2_2_i2v_14b:bf16:candle` anchor, current against the packaged loader closure
/// for its `(model, lane)`, so the fixture is stamped the way the probe tooling stamps a fresh
/// capture rather than with an arbitrary digest.
fn wan_i2v_candle_anchor_store() -> sceneworks_core::memory_anchor::MemoryAnchorStore {
    use sceneworks_core::memory_anchor::*;
    let closures = load_anchor_loader_closures(PACKAGED_ANCHOR_LOADER_CLOSURES)
        .expect("the packaged loader closures load");
    let digest = closures
        .digest_for("wan_2_2_i2v_14b", AnchorBackend::Candle)
        .expect("sc-22736 declares the wan_2_2_i2v_14b candle loader closure")
        .to_owned();
    MemoryAnchorStore {
        schema_version: 1,
        anchors: vec![MemoryAnchor {
            id: "wan_2_2_i2v_14b:candle:bf16:-:-:sc-22736-wan2-2-i2v-a14b-candle-dense-v1:imc-test"
                .to_owned(),
            model_quant_id: None,
            model_id: "wan_2_2_i2v_14b".to_owned(),
            model_family: "wan-video".to_owned(),
            route: "wan2_2_i2v_14b".to_owned(),
            provider: "wan2_2_i2v_14b".to_owned(),
            backend: AnchorBackend::Candle,
            tier: "bf16".to_owned(),
            transformer_variant: None,
            decoder: None,
            regime: None,
            anchor_role: None,
            implemented_measures: None,
            mode: "image_to_video".to_owned(),
            overlay: None,
            reference_count: 1,
            load_shape: AnchorLoadShape::EagerMaterialization,
            measured_regime: AnchorMeasuredRegime {
                decode_tiled: false,
                transformer_windowed: false,
                staged: true,
                attention_chunked: false,
            },
            source: AnchorSource {
                path: String::new(),
                sha256: String::new(),
                record_id: "imc-test".to_owned(),
                calibration_fingerprint: "sc-22736-wan2-2-i2v-a14b-candle-dense-v1".to_owned(),
                loader_closure_digest: digest,
                currency_attestation: None,
            },
            geometry: AnchorGeometry {
                width: 1280,
                height: 720,
                frames: 77,
                fps: Some(16),
            },
            phase_active_peak_bytes: AnchorPhaseBytes {
                conditioning: 30 * GIB,
                denoise: 62 * GIB,
                decode: 48 * GIB,
            },
            phase_allocator_envelope_bytes: None,
            overall_allocator_envelope_bytes: 62 * GIB,
            underived_reason: Some("axis-free (sc-22736)".to_owned()),
            component_bytes: None,
            mode_component_bytes: None,
            architecture_facts: None,
            staged_residency_structurally_not_applicable: false,
            staged_residency_unconditional: false,
        }],
        analytic_only: Vec::new(),
        component_deltas: Vec::new(),
        regime_anchors: Vec::new(),
        observed_operating_envelopes: Vec::new(),
        training_anchors: Vec::new(),
        llm_vlm_anchors: Vec::new(),
        audio_anchors: Vec::new(),
        exceeded_bounds: Vec::new(),
    }
}

fn wan_i2v_candle_contract() -> MemoryProviderContract {
    let mut contract = fixture_contract_with_realization(
        60,
        12,
        &[MemoryStrategy::StagedResidency],
        MemoryBackendRealization::CandleCuda {
            device_residency: true,
            host_backed_weights: false,
            host_to_device_block_materialization: true,
            block_materialization: MemoryWindowMaterialization::DeviceFormatTransfer,
        },
    );
    contract.provider_id = "wan2_2_i2v_14b".to_owned();
    contract.calibration = Some(MemoryCalibrationIdentity {
        abi: gen_core::MEMORY_CALIBRATION_ABI,
        fingerprint: "sc-22736-wan2-2-i2v-a14b-candle-dense-v1".to_owned(),
        load_shape: LoadShape::EagerMaterialization,
    });
    assert!(contract.conformance_errors().is_empty());
    contract
}

fn wan_i2v_identity(reference_count: u32) -> VideoRequestIdentity<'static> {
    VideoRequestIdentity {
        model_id: "wan_2_2_i2v_14b",
        model_family: "wan-video",
        route: "wan2_2_i2v_14b",
        mode: "image_to_video",
        reference_count,
        reference_shape: if reference_count == 0 {
            "none"
        } else {
            "image"
        },
        fps: 16,
        overlay: None,
        lane: VideoLane::Candle,
        tier: MemoryNumericTier {
            precision: Precision::Bf16,
            quant: None,
            component_precision_floors: &[],
        },
        transformer_variant: None,
        decoder: None,
        calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
    }
}

/// A geometry the anchor DOMINATES — fewer pixels and fewer frames than the measured 1280x720 f77.
fn wan_dominated_geometry() -> VideoAdmissionGeometry {
    VideoAdmissionGeometry {
        width: 832,
        height: 480,
        frames: 45,
        decode_pass_frames: 45,
        batch: 1,
        decode_pass: VideoDecodePass::SinglePass,
        role: VideoGeometryRole::Requested,
    }
}

/// A `wan_2_2_i2v_14b` request with ONE reference and no pipeline axes reaches its anchor
/// (sc-22736): the derivation prices from it, the evidence gate opens on it, and `select` carries
/// it. Mutations this kills, one at a time: restoring `identity.reference_count != 0 → None` in
/// `anchor_derived_phase_peaks`; restoring `identity.transformer_variant?` / `decoder?` there;
/// restoring either bail in `anchor_evidence_covers_request`; refusing the axis-free anchor in the
/// core video law.
#[test]
fn a_wan_i2v_request_with_one_reference_consumes_its_axis_free_candle_anchor() {
    let anchors = wan_i2v_candle_anchor_store();
    let contract = wan_i2v_candle_contract();
    let anchor = &anchors.anchors[0];
    let expected = anchor
        .derive_video_phase_peaks(sceneworks_core::memory_anchor::AnchorDeriveRequest {
            width: 832,
            height: 480,
            frames: 45,
            decode_tiled: false,
            transformer_windowed: false,
            deferred_materialization: false,
        })
        .expect("the dominated geometry is bounded by the measured point");

    // Derivation: consulted, and priced at the anchor's measured point.
    let selector =
        LadderVideoSelector::new(wan_i2v_identity(1), &contract, budget(80.0), 18 * GIB, 0)
            .with_anchor_store(Some(&anchors));
    let (peaks, anchor_id) = anchor_derived_phase_peaks(&selector, wan_dominated_geometry(), &[])
        .expect("the reference-conditioned request must reach its anchor");
    assert_eq!(anchor_id, anchor.id);
    assert_eq!(peaks.conditioning_bytes, expected.conditioning);
    assert_eq!(peaks.denoise_bytes, expected.denoise);
    assert_eq!(peaks.decode_bytes, expected.decode);

    // The conditioning surface is graded against the ANCHOR'S record: the same model with zero
    // references is a different surface and does not borrow the one-reference anchor.
    let unconditioned =
        LadderVideoSelector::new(wan_i2v_identity(0), &contract, budget(80.0), 18 * GIB, 0)
            .with_anchor_store(Some(&anchors));
    assert!(anchor_derived_phase_peaks(&unconditioned, wan_dominated_geometry(), &[]).is_none());
    // …nor does an overlaid one.
    let mut overlaid_identity = wan_i2v_identity(1);
    overlaid_identity.overlay = Some("provider_video_mode:image_to_video");
    let overlaid =
        LadderVideoSelector::new(overlaid_identity, &contract, budget(80.0), 18 * GIB, 0)
            .with_anchor_store(Some(&anchors));
    assert!(anchor_derived_phase_peaks(&overlaid, wan_dominated_geometry(), &[]).is_none());
    // …nor a variant-keyed request: an axis-free anchor answers no variant-keyed lookup.
    let mut keyed_identity = wan_i2v_identity(1);
    keyed_identity.transformer_variant = Some(Ltx25TransformerVariant::Distilled);
    keyed_identity.decoder = Some(Ltx25Decoder::Conv);
    let keyed = LadderVideoSelector::new(keyed_identity, &contract, budget(80.0), 18 * GIB, 0)
        .with_anchor_store(Some(&anchors));
    assert!(anchor_derived_phase_peaks(&keyed, wan_dominated_geometry(), &[]).is_none());
    // Beyond the measured point the anchor prices nothing and the request keeps its floor (E5).
    let mut beyond = wan_dominated_geometry();
    beyond.frames = 81;
    beyond.decode_pass_frames = 81;
    assert!(anchor_derived_phase_peaks(&selector, beyond, &[]).is_none());

    // The evidence gate opens on exactly the same identity.
    let mut request = inputs(45, budget(80.0), 18 * GIB);
    request.model_id = "wan_2_2_i2v_14b";
    request.model_family = "wan-video";
    request.route = "wan2_2_i2v_14b";
    request.mode = "image_to_video";
    request.reference_count = 1;
    request.reference_shape = "image";
    request.lane = VideoLane::Candle;
    request.tier = wan_i2v_identity(1).tier;
    request.transformer_variant = None;
    request.decoder = None;
    request.width = 832;
    request.height = 480;
    request.fps = 16;
    assert!(anchor_evidence_covers_request(
        Some(&anchors),
        &contract,
        &request
    ));
    let mut unconditioned_request = inputs(45, budget(80.0), 18 * GIB);
    unconditioned_request.model_id = request.model_id;
    unconditioned_request.model_family = request.model_family;
    unconditioned_request.route = request.route;
    unconditioned_request.mode = request.mode;
    unconditioned_request.lane = VideoLane::Candle;
    unconditioned_request.tier = request.tier;
    unconditioned_request.transformer_variant = None;
    unconditioned_request.decoder = None;
    unconditioned_request.width = 832;
    unconditioned_request.height = 480;
    unconditioned_request.fps = 16;
    assert!(!anchor_evidence_covers_request(
        Some(&anchors),
        &contract,
        &unconditioned_request
    ));

    // End to end: the selection carries the anchor, not the floor — and the floor control proves
    // the anchor path is what carried it.
    let mut selector =
        LadderVideoSelector::new(wan_i2v_identity(1), &contract, budget(80.0), 18 * GIB, 0)
            .with_anchor_store(Some(&anchors));
    assert!(matches!(
        selector.select(wan_dominated_geometry()),
        VideoRungSelection::Selected { .. }
    ));
    assert_eq!(selector.selections[0].evidence_revision, anchor.id);
    assert_eq!(
        selector.selections[0].predicted_peak_bytes,
        expected.peak_bytes()
    );
    let mut floored =
        LadderVideoSelector::new(wan_i2v_identity(1), &contract, budget(80.0), 18 * GIB, 0)
            .with_anchor_store(None);
    assert!(matches!(
        floored.select(wan_dominated_geometry()),
        VideoRungSelection::Selected { .. }
    ));
    assert_eq!(
        floored.selections[0].evidence_revision,
        "video-estimate-floor-v1"
    );
    assert_ne!(
        floored.selections[0].predicted_peak_bytes,
        expected.peak_bytes()
    );
}

// ---------------------------------------------------------------------------------------------
// sc-22667 (epic 22657 E3/E4): the contract's architecture facts reach the core law through
// `architecture_facts_from_contract`, axis by axis, `None` preserved.
// ---------------------------------------------------------------------------------------------

/// A conformant contract carrying exactly `facts` as its architecture block.
fn contract_stating(facts: gen_core::MemoryArchitectureFacts) -> MemoryProviderContract {
    let mut contract = fixture_contract(40, 5, &[MemoryStrategy::StagedResidency]);
    contract.architecture_facts = facts;
    contract
}

/// Every axis, with a setter on the gen-core block and a reader on the core facts, and a value
/// distinct per axis so a swapped translation cannot pass as a faithful one.
type ContractAxisSet = fn(&mut gen_core::MemoryArchitectureFacts, u32);
type CoreAxisGet = fn(&sceneworks_core::memory_anchor::ArchitectureFacts) -> Option<u32>;
const ARCHITECTURE_AXES: [(&str, u32, ContractAxisSet, CoreAxisGet); 8] = [
    (
        "attention_heads",
        30,
        |facts, value| facts.attention_heads = Some(value),
        |facts| facts.attention_heads,
    ),
    (
        "head_dim",
        128,
        |facts, value| facts.head_dim = Some(value),
        |facts| facts.head_dim,
    ),
    (
        "transformer_blocks",
        60,
        |facts, value| facts.transformer_blocks = Some(value),
        |facts| facts.transformer_blocks,
    ),
    (
        "patch_size",
        2,
        |facts, value| facts.patch_size = Some(value),
        |facts| facts.patch_size,
    ),
    (
        "latent_channels",
        16,
        |facts, value| facts.latent_channels = Some(value),
        |facts| facts.latent_channels,
    ),
    (
        "vae_spatial_scale",
        8,
        |facts, value| facts.vae_spatial_scale = Some(value),
        |facts| facts.vae_spatial_scale,
    ),
    (
        "vae_temporal_scale",
        4,
        |facts, value| facts.vae_temporal_scale = Some(value),
        |facts| facts.vae_temporal_scale,
    ),
    (
        "activation_dtype_width",
        3,
        |facts, value| facts.activation_dtype_width = Some(value),
        |facts| facts.activation_dtype_width,
    ),
];

/// One axis stated on the contract arrives on exactly that core axis, and on no other — the
/// seven others stay `None`. MUTATION: hard-wiring any translated axis to `None`, or crossing two
/// axes (`head_dim: attention_heads`), reds the arm named after it.
fn assert_axis_translates_alone(axis: &str) {
    let (label, value, set, get) = ARCHITECTURE_AXES
        .into_iter()
        .find(|(label, ..)| *label == axis)
        .unwrap_or_else(|| panic!("{axis} is not an architecture axis"));
    let mut stated = gen_core::MemoryArchitectureFacts::default();
    set(&mut stated, value);
    let translated = architecture_facts_from_contract(&contract_stating(stated));
    assert_eq!(
        get(&translated),
        Some(value),
        "{label}: the stated axis must arrive"
    );
    for (other, _, _, other_get) in ARCHITECTURE_AXES {
        if other != label {
            assert_eq!(
                other_get(&translated),
                None,
                "{label}: must not arrive on {other} — an unstated axis stays None"
            );
        }
    }
}

#[test]
fn architecture_facts_translate_attention_heads() {
    assert_axis_translates_alone("attention_heads");
}

#[test]
fn architecture_facts_translate_head_dim() {
    assert_axis_translates_alone("head_dim");
}

#[test]
fn architecture_facts_translate_transformer_blocks() {
    assert_axis_translates_alone("transformer_blocks");
}

#[test]
fn architecture_facts_translate_patch_size() {
    assert_axis_translates_alone("patch_size");
}

#[test]
fn architecture_facts_translate_latent_channels() {
    assert_axis_translates_alone("latent_channels");
}

#[test]
fn architecture_facts_translate_vae_spatial_scale() {
    assert_axis_translates_alone("vae_spatial_scale");
}

#[test]
fn architecture_facts_translate_vae_temporal_scale() {
    assert_axis_translates_alone("vae_temporal_scale");
}

#[test]
fn architecture_facts_translate_activation_dtype_width() {
    assert_axis_translates_alone("activation_dtype_width");
}

/// A contract stating every axis translates to every axis, each with its own value — the
/// exhaustive complement of the one-at-a-time arms, which is what catches a translation that
/// reads the right axis only because the others were absent.
#[test]
fn architecture_facts_translate_every_axis_together() {
    let mut stated = gen_core::MemoryArchitectureFacts::default();
    for (_, value, set, _) in ARCHITECTURE_AXES {
        set(&mut stated, value);
    }
    assert!(!stated.is_empty());
    let translated = architecture_facts_from_contract(&contract_stating(stated));
    for (label, value, _, get) in ARCHITECTURE_AXES {
        assert_eq!(get(&translated), Some(value), "{label}");
    }
    assert_eq!(
        translated,
        sceneworks_core::memory_anchor::ArchitectureFacts {
            attention_heads: Some(30),
            head_dim: Some(128),
            transformer_blocks: Some(60),
            patch_size: Some(2),
            latent_channels: Some(16),
            vae_spatial_scale: Some(8),
            vae_temporal_scale: Some(4),
            activation_dtype_width: Some(3),
        }
    );
}

/// A contract with every axis absent — the registry's weights-free surfaces, a single-file
/// import, a provider that has not adopted the block, and `compatibility_default` itself —
/// yields the default core facts: every axis `None`, none of them zero. The law then leaves every
/// residue unscaled (its `missing_facts_leave_residues_unscaled_and_never_shrink_the_estimate`),
/// which is the conservative reading and the reason zero-by-default would be a defect here.
/// MUTATION: `.unwrap_or(0)` (or `Some(0)`) on any translated axis reds both arms.
#[test]
fn a_contract_stating_no_architecture_facts_yields_the_default_core_facts() {
    let empty = gen_core::MemoryArchitectureFacts::default();
    assert!(empty.is_empty());
    let translated = architecture_facts_from_contract(&contract_stating(empty));
    assert_eq!(
        translated,
        sceneworks_core::memory_anchor::ArchitectureFacts::default()
    );
    for (label, _, _, get) in ARCHITECTURE_AXES {
        assert_eq!(
            get(&translated),
            None,
            "{label}: absent stays absent, never zero"
        );
    }
    // The compatibility default a not-yet-adopting provider publishes states none either.
    let compatibility = MemoryProviderContract::compatibility_default(
        "ltx_2_3",
        MemoryBackendRealization::CandleCuda {
            device_residency: true,
            host_backed_weights: false,
            host_to_device_block_materialization: false,
            block_materialization: MemoryWindowMaterialization::DeviceFormatTransfer,
        },
    );
    assert_eq!(
        architecture_facts_from_contract(&compatibility),
        sceneworks_core::memory_anchor::ArchitectureFacts::default()
    );
}

// --------------------------------------------------------------------------------------------
// Measured lower bounds (sc-22738, epic 22723 E4)
// --------------------------------------------------------------------------------------------

/// The fixture store carrying tonight's Bernini stop, and a contract whose provider it names.
fn bernini_bound_store(
    observed_footprint_bytes: u64,
) -> sceneworks_core::memory_anchor::MemoryAnchorStore {
    use sceneworks_core::memory_anchor as anchor;
    anchor::MemoryAnchorStore {
        schema_version: anchor::MEMORY_ANCHOR_SCHEMA_VERSION,
        anchors: Vec::new(),
        analytic_only: Vec::new(),
        component_deltas: Vec::new(),
        regime_anchors: Vec::new(),
        observed_operating_envelopes: Vec::new(),
        training_anchors: Vec::new(),
        llm_vlm_anchors: Vec::new(),
        audio_anchors: Vec::new(),
        exceeded_bounds: vec![anchor::ExceededBound {
            id: "exceeded:bernini:mlx:q8:base:base:fp:exc-0".to_owned(),
            model_id: "bernini".to_owned(),
            model_family: "bernini".to_owned(),
            route: "bernini".to_owned(),
            provider: "bernini".to_owned(),
            backend: anchor::AnchorBackend::Mlx,
            tier: "q8".to_owned(),
            transformer_variant: None,
            decoder: None,
            regime: None,
            mode: "text_to_video".to_owned(),
            overlay: None,
            reference_count: 0,
            load_shape: anchor::AnchorLoadShape::EagerMaterialization,
            geometry: anchor::AnchorGeometry {
                width: 848,
                height: 480,
                frames: 49,
                fps: None,
            },
            observed_footprint_bytes,
            ceiling_bytes: 94_822_600_832,
            host_memory_bytes: 137_438_953_472,
            reason: "physical_footprint_at_or_above_94822600832:observed_97147294328".to_owned(),
            source: anchor::AnchorSource {
                path: "docs/calibration/sc-22738/bernini-bf16-mlx-exceeded-evidence.json"
                    .to_owned(),
                sha256: "0".repeat(64),
                record_id: "exc-0".to_owned(),
                calibration_fingerprint: "fp".to_owned(),
                // The currency key the PACKAGED closures declare for `bernini:mlx` — the stamp a
                // fresh capture would carry. Under sc-22738 the runtime never grades it; the
                // flipped test below proves a digest the ledger does NOT declare refuses the same.
                loader_closure_digest: anchor::load_anchor_loader_closures(
                    anchor::PACKAGED_ANCHOR_LOADER_CLOSURES,
                )
                .ok()
                .and_then(|closures| {
                    closures
                        .digest_for("bernini", anchor::AnchorBackend::Mlx)
                        .map(str::to_owned)
                })
                .expect("the packaged closures declare bernini:mlx"),
                currency_attestation: None,
            },
        }],
    }
}

fn bernini_t2v_inputs<'a>(frames: u32, total_gb: f64) -> VideoAdmissionInputs<'a> {
    let mut request = inputs(frames, budget(total_gb), 16 * GIB);
    request.model_id = "bernini";
    request.model_family = "bernini";
    request.route = "bernini";
    request.mode = "text_to_video";
    request.reference_count = 0;
    request.reference_shape = "none";
    request.width = 848;
    request.height = 480;
    request.fps = 16;
    // The Bernini plan states no LTX pipeline axes; a fixture that left the LTX-2.5 defaults in
    // place would be grading a coordinate the bound was never measured on.
    request.transformer_variant = None;
    request.decoder = None;
    request
}

fn bernini_contract() -> MemoryProviderContract {
    let mut contract = fixture_contract(20, 4, &[MemoryStrategy::Resident]);
    contract.provider_id = "bernini".to_owned();
    contract
}

/// THE story (sc-22738). `bernini:bf16:mlx` at 848x480x49 was ADMITTED by production — the cell
/// carries no anchor and no curve, so `packaged_video_evidence_covers_request` answered false and
/// admission abstained before it ever looked at a budget — and the render then ran 72 minutes and
/// reached 97,147,294,328 bytes of physical footprint before the capture guard had to kill it.
///
/// With the stop packaged as a measured lower bound, the same request is refused BEFORE the load on
/// a host that cannot carry it, and admitted unchanged on one that can.
#[test]
fn a_measured_lower_bound_refuses_the_request_that_took_the_host_down() {
    let generator = fixture_generator(Some(bernini_contract()));
    let refusal = with_injected_exceeded_bound_store(bernini_bound_store(97_147_294_328), || {
        admit_video_generation(&generator, bernini_t2v_inputs(49, 128.0)).refusal
    });
    let refusal = refusal.expect("the 128 GiB host that could not finish this render is refused");
    assert!(refusal.contains("measurement"), "refusal reads: {refusal}");
    assert!(
        refusal.contains("bernini"),
        "refusal names the route: {refusal}"
    );
    assert!(
        refusal.contains("90.5 GiB"),
        "refusal states what was measured: {refusal}"
    );

    // A host FOUR TIMES the size is admitted: the bound refuses a render this class of machine
    // cannot finish, never the request itself.
    let admitted = with_injected_exceeded_bound_store(bernini_bound_store(97_147_294_328), || {
        admit_video_generation(&generator, bernini_t2v_inputs(49, 512.0)).refusal
    });
    assert_eq!(
        admitted, None,
        "a big enough host still runs the render (a ladder refusal here would mean the fixture \
         contract, not the bound, is deciding)",
    );
}

/// MUTATION: with the bound removed from the store — the state of the world before this story —
/// the identical request on the identical host is admitted, which is exactly the defect. If this
/// assertion ever fails, the refusal above is coming from something other than the bound.
#[test]
fn without_the_bound_the_same_request_is_admitted_again() {
    let generator = fixture_generator(Some(bernini_contract()));
    let empty = sceneworks_core::memory_anchor::MemoryAnchorStore {
        exceeded_bounds: Vec::new(),
        ..bernini_bound_store(97_147_294_328)
    };
    let outcome = with_injected_exceeded_bound_store(empty, || {
        admit_video_generation(&generator, bernini_t2v_inputs(49, 128.0))
    });
    assert_eq!(
        outcome,
        VideoAdmissionOutcome::default(),
        "no bound, no anchor, no curve: admission abstains and the render proceeds — the defect",
    );
}

/// The bound refuses only at and above the geometry it was measured at, and only on the identity it
/// was measured on. A shorter clip and a foreign lane both take nothing from it.
#[test]
fn a_bound_refuses_only_at_and_above_its_own_measured_coordinate() {
    let generator = fixture_generator(Some(bernini_contract()));
    assert_eq!(
        with_injected_exceeded_bound_store(bernini_bound_store(97_147_294_328), || {
            admit_video_generation(&generator, bernini_t2v_inputs(25, 128.0))
        })
        .refusal,
        None,
        "a 25-frame clip is below the measured point; the inequality says nothing about it",
    );
    let mut candle = bernini_t2v_inputs(49, 128.0);
    candle.lane = VideoLane::Candle;
    assert_eq!(
        with_injected_exceeded_bound_store(bernini_bound_store(97_147_294_328), || {
            admit_video_generation(&generator, candle)
        })
        .refusal,
        None,
        "an MLX measurement does not bound the candle lane",
    );
}

/// A STALE bound still refuses (sc-22738, Michael's standing rule: the runtime always behaves as if
/// the measurement were valid). The loader closure having moved is a re-capture signal for the probe
/// tooling; it is not evidence that the render got cheaper, so the host that could not carry this
/// clip is refused with the same message and the same figures as under the declared digest.
///
/// MUTATION (a): re-adding an `is_current`/closure comparison to `MemoryAnchorStore::
/// binding_exceeded_bound` — filtering bounds whose `source.loader_closure_digest` is not the one
/// `PACKAGED_ANCHOR_LOADER_CLOSURES` declares — turns this red: the doctored digest below is one the
/// ledger does not declare, so the bound would abstain and the request would be admitted again.
#[test]
fn a_stale_bound_still_refuses_a_host_no_larger_than_the_one_that_failed() {
    let generator = fixture_generator(Some(bernini_contract()));
    let declared = with_injected_exceeded_bound_store(bernini_bound_store(97_147_294_328), || {
        admit_video_generation(&generator, bernini_t2v_inputs(49, 128.0)).refusal
    })
    .expect("the declared-digest bound refuses this host");

    let mut store = bernini_bound_store(97_147_294_328);
    store.exceeded_bounds[0].source.loader_closure_digest = "d".repeat(64);
    let stale = with_injected_exceeded_bound_store(store, || {
        admit_video_generation(&generator, bernini_t2v_inputs(49, 128.0)).refusal
    })
    .expect("a stale bound refuses the same host: currency never widens what the runtime admits");
    assert_eq!(
        stale, declared,
        "the stale bound must refuse with the same message and the same measured figures"
    );
    assert!(stale.contains("90.5 GiB"), "refusal reads: {stale}");

    // The same differential the declared-digest test makes: a host four times the size is still
    // admitted, so this is the bound deciding, not the fixture contract.
    let mut roomy = bernini_bound_store(97_147_294_328);
    roomy.exceeded_bounds[0].source.loader_closure_digest = "d".repeat(64);
    assert_eq!(
        with_injected_exceeded_bound_store(roomy, || {
            admit_video_generation(&generator, bernini_t2v_inputs(49, 512.0))
        })
        .refusal,
        None,
        "a big enough host still runs the render under a stale bound"
    );
}

/// sc-20688 / SW-7069: every worker video evidence identity remains declared in `video_admission`
/// and every Wan/SCAIL-2 route driven by the generic registered-route memory adapter is present
/// in `config/engine-capabilities/sga/macos-mlx.json` and `sceneworks_core::registry`.
#[test]
fn the_memory_adapter_lists_every_worker_evidence_identity() {
    let admission = crate::source_tests::facade_source("video_admission.rs");
    let identities = admission
        .split('"')
        .filter(|token| token.starts_with("video-") && token.ends_with("-v1"))
        .filter(|token| {
            token
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        })
        .collect::<std::collections::BTreeSet<_>>();
    for expected in [
        ENCODE_PROFILE_EVIDENCE_REVISION,
        UNCALIBRATED_ENCODE_PROFILE_EVIDENCE_REVISION,
        "video-estimate-floor-v1",
        "video-native-allocation-estimate-v1",
        "video-provider-conservative-decode-profile-v1",
    ] {
        assert!(
            identities.contains(expected),
            "{expected} not read: {identities:?}"
        );
    }

    let mlx_caps: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../config/engine-capabilities/sga/macos-mlx.json"
    ))
    .expect("macos-mlx.json parses");
    for (route_id, model_id) in [
        ("wan2_2_t2v_14b", "wan_2_2_t2v_14b"),
        ("wan2_2_i2v_14b", "wan_2_2_i2v_14b"),
        ("wan2_2_ti2v_5b", "wan_2_2"),
        ("wan2_2_vace_fun_14b", "wan_2_2_vace_fun_14b"),
        ("scail2_14b", "scail2_14b"),
    ] {
        assert!(
            mlx_caps["routes"].get(route_id).is_some(),
            "macos-mlx.json must register route {route_id} for the generic memory adapter"
        );
        assert!(
            sceneworks_core::registry::builtin_model_spec(model_id).is_some(),
            "sceneworks_core::registry must declare model {model_id}"
        );
    }
}

fn wan_geometry(width: u32, height: u32, frames: u32) -> VideoAdmissionGeometry {
    VideoAdmissionGeometry {
        width,
        height,
        frames,
        decode_pass_frames: frames,
        batch: 1,
        decode_pass: VideoDecodePass::SinglePass,
        role: VideoGeometryRole::Requested,
    }
}

/// sc-20688, through the production resolver: with the worker's applied MLX limit and a larger
/// `WAN_VAE_BUDGET_GIB` override set, `packaged_video_decode_profile` prices the decode the
/// planner makes at the override (the single pass), not the tile the limit alone plans.
#[cfg(target_os = "macos")]
#[test]
fn the_packaged_wan_decode_profile_reads_the_budget_override() {
    let geometry = wan_geometry(768, 512, 33);
    let resident = selection_for(MemoryStrategy::Resident);
    crate::generator_cache::set_test_applied_mlx_memory_limit(Some(72 * GIB));
    let price = || {
        packaged_video_decode_profile(VideoLane::Mlx, "wan2_2_t2v_14b", geometry, resident)
            .expect("profile lookup succeeds")
            .expect("MLX Wan publishes a decode profile")
    };
    let tiled = price();
    std::env::set_var(WAN_VAE_BUDGET_ENV, "400");
    let overridden = price();
    std::env::remove_var(WAN_VAE_BUDGET_ENV);
    crate::generator_cache::set_test_applied_mlx_memory_limit(None);
    let single_pass = crate::inference_runtime::mlx::conservative_video_decode_memory_profile(
        "wan2_2_t2v_14b",
        768,
        512,
        33,
    )
    .expect("conservative single pass")
    .working_set_bytes();
    assert_eq!(
        tiled.evidence_revision,
        BUDGETED_DECODE_PROFILE_EVIDENCE_REVISION
    );
    assert!(tiled.profile.working_set_bytes() < single_pass);
    assert_eq!(overridden.profile.working_set_bytes(), single_pass);
}

/// sc-20688, through the production resolver on MLX: LTX publishes no encode calibration, so an
/// image-conditioned request's one still is priced as a one-frame conservative VAE pass and an
/// IC-LoRA clip as the full clip -- on a bounded-decode candidate exactly as on a resident one,
/// since bounded decode never tiles the encode. Wan calibrates its encoder, so its own "nothing"
/// for an unlisted mode stays nothing on every rung.
#[cfg(target_os = "macos")]
#[test]
fn the_packaged_mlx_encode_profile_prices_what_each_provider_encodes() {
    let geometry = wan_geometry(768, 512, 97);
    let still = encode_request("image_to_video", 1);
    let one_frame = crate::inference_runtime::mlx::conservative_video_decode_memory_profile(
        "ltx_2_3", 768, 512, 1,
    )
    .expect("LTX one-frame conservative profile");
    let clip = crate::inference_runtime::mlx::conservative_video_decode_memory_profile(
        "ltx_2_3", 768, 512, 97,
    )
    .expect("LTX clip conservative profile");
    assert!(one_frame.working_set_bytes() < clip.working_set_bytes());
    for strategy in [MemoryStrategy::Resident, MemoryStrategy::BoundedDecode] {
        let selection = selection_for(strategy);
        assert_eq!(
            packaged_video_encode_profile(VideoLane::Mlx, "ltx_2_3", still, geometry, selection),
            Ok(VideoEncodeProfile::UncalibratedConservative(one_frame)),
            "{strategy:?}"
        );
        assert_eq!(
            packaged_video_encode_profile(
                VideoLane::Mlx,
                "ltx_2_3",
                encode_request("extend_clip", 0),
                geometry,
                selection
            ),
            Ok(VideoEncodeProfile::UncalibratedConservative(clip)),
            "{strategy:?}"
        );
        assert_eq!(
            packaged_video_encode_profile(
                VideoLane::Mlx,
                "wan2_2_ti2v_5b",
                encode_request("extend_clip", 0),
                geometry,
                selection
            ),
            Ok(VideoEncodeProfile::Nothing),
            "{strategy:?}"
        );
        assert!(
            matches!(
                packaged_video_encode_profile(
                    VideoLane::Mlx,
                    "wan2_2_ti2v_5b",
                    still,
                    geometry,
                    selection
                ),
                Ok(VideoEncodeProfile::Calibrated(_))
            ),
            "{strategy:?}"
        );
        // SVD publishes neither an encode calibration nor a conservative VAE profile on MLX: its
        // still is refused on every rung, never admitted unpriced.
        let refused =
            packaged_video_encode_profile(VideoLane::Mlx, "svd_xt", still, geometry, selection)
                .expect_err("an unpriceable encode fails closed on every rung");
        assert!(
            refused.contains("encodes conditioning"),
            "{strategy:?} {refused}"
        );
    }
}

/// sc-20688, through the production resolver on CUDA, where no provider calibrates its encoder:
/// every `(provider, mode)` is priced at the conservative single-pass profile for its largest
/// encode pass -- one frame for an LTX still, the full clip for Wan I2V-14B's `[image, zeros…]`
/// clip, Wan-VACE's control clip, Bernini ads2v's source/reference clips -- on a bounded-decode
/// candidate exactly as on a resident one. SVD publishes no conservative profile, so its encode
/// is refused rather than admitted unpriced.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn the_packaged_cuda_encode_profile_prices_each_engines_encode_on_every_rung() {
    let geometry = wan_geometry(768, 512, 97);
    let profile = |provider: &str, frames: u32| {
        crate::inference_runtime::cuda::conservative_video_decode_memory_profile(
            provider, 768, 512, frames,
        )
        .unwrap_or_else(|| panic!("{provider} conservative profile at {frames} frames"))
    };
    assert!(
        profile("ltx_2_3_distilled", 1).working_set_bytes()
            < profile("ltx_2_3_distilled", 97).working_set_bytes()
    );
    for strategy in [MemoryStrategy::Resident, MemoryStrategy::BoundedDecode] {
        let selection = selection_for(strategy);
        for (provider, mode, references, frames) in [
            ("ltx_2_3_distilled", "image_to_video", 1, 1),
            ("ltx_2_3_distilled", "extend_clip", 0, 97),
            ("wan2_2_i2v_14b", "image_to_video", 1, 97),
            ("wan_vace", "extend_clip", 0, 97),
            ("wan_vace", "video_bridge", 0, 97),
            ("bernini", "ads2v", 3, 97),
        ] {
            assert_eq!(
                packaged_video_encode_profile(
                    VideoLane::Candle,
                    provider,
                    encode_request(mode, references),
                    geometry,
                    selection
                ),
                Ok(VideoEncodeProfile::UncalibratedConservative(profile(
                    provider, frames
                ))),
                "{provider} {mode} {strategy:?}"
            );
        }
        let refused = packaged_video_encode_profile(
            VideoLane::Candle,
            "svd_xt",
            encode_request("image_to_video", 1),
            geometry,
            selection,
        )
        .expect_err("an unpriceable encode fails closed on every rung");
        assert!(refused.contains("encodes conditioning"), "{refused}");
    }
}

#[test]
fn veda_queued_admission_uses_complete_bound_and_current_budget() {
    let contract = fixture_contract(4, 1, &[MemoryStrategy::StagedResidency]);
    let mut req = gen_core::GenerationRequest {
        width: 576,
        height: 320,
        frames: Some(124),
        ..Default::default()
    };
    req.extensions.h3_mut().veda = Some(gen_core::VedaRequest {
        enabled: true,
        ..Default::default()
    });
    for backend in [
        gen_core_h3::veda::workspace::Backend::Mlx,
        gen_core_h3::veda::workspace::Backend::Cuda,
    ] {
        let bound = gen_core_h3::veda::workspace::for_request(&req, backend)
            .unwrap()
            .unwrap();
        let floor = crate::mlx_fit_gate::estimate_floor_weights_bytes(
            &contract,
            &[MemoryStrategy::StagedResidency],
        );
        let make = |available| VideoRuntimeMemoryState {
            budget: MemoryBudget {
                total_bytes: available + GIB,
                committed_bytes: GIB,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            cache_state: MemoryCacheState::Warm,
            load_policy: OffloadPolicy::Resident,
            provider_resident_bytes: GIB,
        };
        let need = floor - GIB + veda_device_workspace_bytes(&bound) + GIB;
        assert!(admit_veda_workspace(Some(&contract), &bound, None, Some(make(need)), GIB).is_ok());
        assert!(
            admit_veda_workspace(Some(&contract), &bound, None, Some(make(need - 1)), GIB).is_err()
        );
        // The next queued request must be regraded against its own snapshot, not cached admission.
        assert!(admit_veda_workspace(Some(&contract), &bound, None, Some(make(0)), GIB).is_err());
        assert!(admit_veda_workspace(Some(&contract), &bound, None, None, GIB).is_err());
        assert!(admit_veda_workspace(None, &bound, None, Some(make(need)), GIB).is_err());
    }
}

/// sc-25777: a sparse request is admitted through the dense ladder with its workspace bound on
/// top, so it carries the selected strategy and run context. 20 GiB weights + 18 GiB headroom
/// fits resident on this host; the extra 4 GiB sparse workspace forces the staged rung.
#[test]
fn veda_sparse_admission_selects_the_dense_strategy_with_the_bound_on_top() {
    let generator = fixture_generator(Some(fixture_contract(
        20,
        4,
        &[MemoryStrategy::StagedResidency],
    )));
    let mut req = gen_core::GenerationRequest {
        width: 576,
        height: 320,
        frames: Some(124),
        ..Default::default()
    };
    req.extensions.h3_mut().veda = Some(gen_core::VedaRequest {
        enabled: true,
        ..Default::default()
    });
    let mut bound =
        gen_core_h3::veda::workspace::for_request(&req, gen_core::veda::workspace::Backend::Mlx)
            .unwrap()
            .unwrap();
    bound.total_bytes = 4 * GIB;
    let sparse_activation_gib = FIXTURE_HEADROOM_GIB + 4;
    let host_gb = mlx_widened_floor_gb(34 + 4, sparse_activation_gib, 0.5);
    assert!(
        host_gb >= mlx_widened_gb(38, 0.0),
        "dense alone must fit resident"
    );
    assert!(
        host_gb < mlx_widened_floor_gb(38 + 4, sparse_activation_gib, 0.0),
        "resident plus the sparse bound must not fit"
    );
    let dense = |generator: &dyn gen_core::Generator, request: VideoAdmissionInputs<'_>| {
        admit_video_generation_with_curves(generator, request, None)
    };

    let make_veda_inputs = || {
        // Keep the fixture geometry's catalog minimum below `host_gb` so dense-only admission
        // grades strictly on the synthetic 20 GiB + 18 GiB floor rather than triggering the
        // below-minimum optimized composition switch (`SW-7420`).
        let mut req = inputs(121, budget(host_gb), 18 * GIB);
        req.tier = MemoryNumericTier {
            precision: gen_core::Precision::Bf16,
            quant: Some(gen_core::Quant::Q4),
            component_precision_floors: &[],
        };
        req.width = 768;
        req.height = 512;
        req
    };

    let dense_only =
        admit_with_veda_bound(&generator, make_veda_inputs(), None, 18 * GIB, dense).unwrap();
    assert_eq!(
        dense_only.context.unwrap().selection.strategy,
        MemoryStrategy::Resident
    );

    let sparse = admit_with_veda_bound(
        &generator,
        make_veda_inputs(),
        Some(&bound),
        18 * GIB,
        dense,
    )
    .unwrap();
    assert!(sparse.refusal.is_none(), "{sparse:?}");
    let memory = sparse
        .memory
        .expect("sparse runs receive the dense strategy");
    assert!(memory.stage_residency, "{memory:?}");
    assert_eq!(
        sparse
            .context
            .expect("sparse runs carry the run context")
            .selection
            .strategy,
        MemoryStrategy::StagedResidency
    );

    // Without packaged evidence the ladder abstains, and the sparse floor still refuses a host
    // that cannot hold the staged floor plus the bound.
    let no_evidence = fixture_generator(None);
    assert!(admit_with_veda_bound(
        &no_evidence,
        inputs(241, budget(host_gb), 18 * GIB),
        Some(&bound),
        18 * GIB,
        dense,
    )
    .is_err());
}

#[test]
fn historical_veda_cold_fixture_prices_device_pool_and_preserves_off_baseline() {
    let dense = 43.25f64;
    assert_eq!(veda_cold_peak_gb(dense, None).to_bits(), dense.to_bits());
    let mut req = gen_core::GenerationRequest {
        width: 576,
        height: 320,
        frames: Some(124),
        ..Default::default()
    };
    req.extensions.h3_mut().veda = Some(gen_core::VedaRequest {
        enabled: true,
        ..Default::default()
    });
    let bound =
        gen_core_h3::veda::workspace::for_request(&req, gen_core::veda::workspace::Backend::Cuda)
            .unwrap()
            .unwrap();
    let sparse = veda_cold_peak_gb(dense, Some(&bound));
    assert_eq!(
        sparse,
        dense + bound.device_peak_bytes() as f64 / GIB as f64
    );
    assert!(
        dense < sparse,
        "a free budget at the dense baseline must refuse sparse"
    );
    assert!(bound.dense_fallback_bytes > 0);
}

#[test]
fn veda_cuda_host_pool_is_checked_independently_and_fail_closed() {
    let mut req = gen_core::GenerationRequest {
        width: 576,
        height: 320,
        frames: Some(124),
        ..Default::default()
    };
    req.extensions.h3_mut().veda = Some(gen_core::VedaRequest {
        enabled: true,
        ..Default::default()
    });
    let b =
        gen_core_h3::veda::workspace::for_request(&req, gen_core::veda::workspace::Backend::Cuda)
            .unwrap()
            .unwrap();
    let host = veda_host_workspace_bytes(&b);
    assert!(host >= b.predictor_host_bytes + b.predictor_load_bytes);
    assert!(host <= b.total_bytes);
    assert!(admit_veda_host_workspace(&b, Some(host)).is_ok());
    assert!(admit_veda_host_workspace(&b, Some(host - 1)).is_err());
    assert!(admit_veda_host_workspace(&b, None).is_err());
}

// S10: synthetic facts exercise the real request -> stage prediction -> shared selector.
// No model execution, real caches, device allocation or measured evidence.
fn native_quant_contract(lane: VideoLane, activation_width: u64) -> MemoryProviderContract {
    use gen_core::h3_memory::{
        NativeAllocationFacts, NativeBackend, NativeProjection, NativeTaskAllocation, RowDomain,
    };
    let realization = match lane {
        VideoLane::Mlx => MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: false,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: false,
            cache_eviction: true,
        },
        VideoLane::Candle => MemoryBackendRealization::CandleCuda {
            device_residency: true,
            host_backed_weights: false,
            host_to_device_block_materialization: true,
            block_materialization: MemoryWindowMaterialization::DeviceFormatTransfer,
        },
    };
    let mut contract =
        fixture_contract_with_realization(6, 1, &[MemoryStrategy::StagedResidency], realization);
    contract.provider_id = "minimax_h3".into();
    contract.asset_facts.transformer_bytes = 4 * GIB;
    contract.asset_facts.decoder_bytes = GIB;
    contract.asset_facts.overlay_bytes = GIB / 4;
    let projection = |base: &str, w4a8: bool, rows| NativeProjection {
        base: base.into(),
        descriptor_bytes: 0,
        // Arithmetic-only projection facts: working storage must exceed the ordinary allowance
        // so geometry/precision mutations are observable at the actual selector boundary.
        input: 8192,
        output: 65536,
        rotation_group: 256,
        activation_width: if w4a8 { 2 } else { activation_width },
        w4a8,
        bias_width: Some(4),
        bias_dtype: Some(gen_core::weightsmeta::Dtype::F32),
        rows,
    };
    contract.phase_facts = Some(gen_core::MemoryPhaseFacts {
        native_quant: Some(NativeAllocationFacts {
            conditioning: None,
            conditioning_stream: None,
            conditioning_resident_bytes: GIB,
            conditioning_load_bytes: GIB / 2,
            video_decode_resident_bytes: GIB,
            video_decode_load_bytes: 0,
            audio_decode_resident_bytes: GIB / 2,
            audio_decode_load_bytes: GIB / 4,
            default_evaluations: 50,
            backend: match lane {
                VideoLane::Mlx => NativeBackend::Mlx { tile_columns: 512 },
                VideoLane::Candle => NativeBackend::Candle {
                    tile_rows: 512,
                    workspace_bytes: 8 << 20,
                },
            },
            tasks: vec![
                NativeTaskAllocation {
                    reference_task: false,
                    patch_size: [1, 2, 2],
                    window: None,
                    constructor_bytes: 0,
                    resident_bytes: 8 * GIB,
                    evicted_bytes: 6 * GIB,
                    table_bytes_per_timestep: GIB / 64,
                    adapter: None,
                    projections: vec![
                        projection("blocks.0.adaln_proj.linear", false, RowDomain::Schedule),
                        projection("blocks.0.attn.to_q", true, RowDomain::Packed),
                    ],
                },
                // Source-pruned route: tables/operands already resident; no fictitious eviction.
                NativeTaskAllocation {
                    reference_task: true,
                    patch_size: [1, 2, 2],
                    window: None,
                    constructor_bytes: 0,
                    resident_bytes: 10 * GIB,
                    evicted_bytes: 0,
                    table_bytes_per_timestep: 0,
                    adapter: None,
                    projections: vec![
                        projection(
                            "token_refiner.blocks.0.attn.to_q",
                            false,
                            RowDomain::Conditioning,
                        ),
                        projection("blocks.0.attn.to_v", false, RowDomain::Packed),
                    ],
                },
            ],
        }),
        ..gen_core::MemoryPhaseFacts::staged(gen_core::StagedWeightSchedule::ThreeStage)
    });
    assert!(
        contract.conformance_errors().is_empty(),
        "{:?}",
        contract.conformance_errors()
    );
    contract
}

fn native_quant_request<'a>(conditioning: &'a [gen_core::Conditioning]) -> NativeQuantRequest<'a> {
    NativeQuantRequest {
        shape: gen_core_h3::veda::workspace::Request {
            refmods: None,
            checkpoint: None,
            nag_negative_prompt: None,
            veda: None,
            // The real selector must replace this placeholder with each admitted geometry.
            width: 32,
            height: 32,
            frames: 5,
            count: 1,
            prompt: "synthetic H3 prompt",
            conditioning,
            reference_image_short_edge: Some(256),
            // The short edge only scales a plate under `diffusers` (sc-26691); these fixtures price
            // the scaled plate, so they name that mode rather than the engine's `match` default.
            reference_image_resize_mode: Some(gen_core::ReferenceImageResizeMode::Diffusers),
        },
        evaluations: Some(4),
    }
}

fn native_rows_at(
    request: NativeQuantRequest<'_>,
    geometry: VideoAdmissionGeometry,
    native: &gen_core::h3_memory::NativeAllocationFacts,
) -> gen_core::h3_memory::NativeRows {
    native
        .request_rows(
            gen_core_h3::veda::workspace::Request {
                width: geometry.width,
                height: geometry.height,
                frames: geometry.estimate_frames(),
                count: geometry.batch,
                ..request.shape
            },
            request
                .evaluations
                .map(|n| n as usize)
                .unwrap_or(native.default_evaluations),
        )
        .unwrap()
}

#[test]
fn native_quant_stage_bound_uses_selected_task_and_companions_once_on_both_backends() {
    for lane in [VideoLane::Mlx, VideoLane::Candle] {
        let contract = native_quant_contract(lane, 2);
        let native = contract
            .phase_facts
            .as_ref()
            .unwrap()
            .native_quant
            .as_ref()
            .unwrap();
        let request = native_quant_request(&[]);
        let geometry = geometry(124, VideoGeometryRole::Requested);
        let rows = native_rows_at(request, geometry, native);
        let dit = native
            .precompute_peak_bytes(rows)
            .max(native.denoise_peak_bytes(rows));
        let ordinary = PhasePeaks {
            conditioning_bytes: 7,
            denoise_bytes: 11,
            decode_bytes: 13,
        };
        for (strategy, companions) in [
            (MemoryStrategy::Resident, GIB / 4),
            (MemoryStrategy::StagedResidency, GIB / 4),
        ] {
            let actual = native_quant_phase_floor(
                &contract,
                &selection_for(strategy),
                Some(request),
                geometry,
                ordinary,
            )
            .unwrap();
            assert_eq!(actual.denoise_bytes, dit + companions);
            assert_eq!(actual.conditioning_bytes, ordinary.conditioning_bytes);
            assert_eq!(actual.decode_bytes, ordinary.decode_bytes);
            assert_eq!(actual.peak_bytes(), dit + companions);
        }
        let ordinary = PhasePeaks {
            conditioning_bytes: 100 * GIB,
            denoise_bytes: 101 * GIB,
            decode_bytes: 102 * GIB,
        };
        assert_eq!(
            native_quant_phase_floor(
                &contract,
                &selection_for(MemoryStrategy::Resident),
                Some(request),
                geometry,
                ordinary
            )
            .unwrap(),
            ordinary
        );
    }
}

fn native_quant_selector<'a>(
    contract: &'a MemoryProviderContract,
    request: NativeQuantRequest<'a>,
    lane: VideoLane,
) -> LadderVideoSelector<'a> {
    let mut selector = LadderVideoSelector::new(
        VideoRequestIdentity {
            model_id: "minimax_h3",
            model_family: "minimax_h3",
            route: "minimax_h3",
            mode: "text_to_video",
            reference_count: 0,
            reference_shape: "none",
            overlay: None,
            fps: 24,
            lane,
            tier: tier(),
            transformer_variant: None,
            decoder: None,
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        },
        contract,
        budget(512.0),
        GIB,
        0,
    );
    selector.native_quant_request = Some(request);
    selector.anchors = None;
    selector.curves = None;
    selector
}

/// Native-main late consumer delta (c): a declared per-task adapter profile makes the SELECTED
/// task's steady residency the overlay — added exactly once, with the install high-water priced
/// INSIDE the native windowed peaks — while the route-independent global overlay remains only the
/// legacy None-profile fallback. A profile on an UNSELECTED task never prices this request.
/// NOT-LOCALLY-EXECUTED at the current pin (needs native-main's H3AdapterMemoryProfile);
/// hosted CI compiles and runs it with the final pin.
#[test]
fn native_quant_selected_adapter_profile_prices_the_steady_overlay_once_on_both_backends() {
    use gen_core::h3_adapter_memory::H3AdapterMemoryProfile;
    for lane in [VideoLane::Mlx, VideoLane::Candle] {
        let request = native_quant_request(&[]);
        let geometry = geometry(124, VideoGeometryRole::Requested);
        let ordinary = PhasePeaks {
            conditioning_bytes: 7,
            denoise_bytes: 11,
            decode_bytes: 13,
        };

        // Control: no profile anywhere, and a deliberately LARGE global overlay so the fallback
        // is distinguishable from any profile residency below.
        let mut plain = native_quant_contract(lane, 2);
        plain.asset_facts.overlay_bytes = 5 * GIB;
        let native = plain
            .phase_facts
            .as_ref()
            .unwrap()
            .native_quant
            .as_ref()
            .unwrap();
        let rows = native_rows_at(request, geometry, native);
        let dit = native
            .precompute_peak_bytes(rows)
            .max(native.denoise_peak_bytes(rows));
        let fallback = native_quant_phase_floor(
            &plain,
            &selection_for(MemoryStrategy::Resident),
            Some(request),
            geometry,
            ordinary,
        )
        .unwrap();
        assert_eq!(
            fallback.denoise_bytes,
            dit + 5 * GIB,
            "no profile: the legacy global overlay prices the floor"
        );

        // Selected (base) task carries a profile whose resident equals its install peak, so the
        // native peaks are unchanged and only the STEADY overlay differs.
        let mut profiled = native_quant_contract(lane, 2);
        profiled.asset_facts.overlay_bytes = 5 * GIB;
        profiled
            .phase_facts
            .as_mut()
            .unwrap()
            .native_quant
            .as_mut()
            .unwrap()
            .tasks[0]
            .adapter = Some(H3AdapterMemoryProfile {
            resident_bytes: GIB / 2,
            install_peak_bytes: GIB / 2,
            projections: vec![],
        });
        let selected = native_quant_phase_floor(
            &profiled,
            &selection_for(MemoryStrategy::Resident),
            Some(request),
            geometry,
            ordinary,
        )
        .unwrap();
        assert_eq!(
            selected.denoise_bytes,
            dit + GIB / 2,
            "a declared profile's SELECTED steady residency replaces the global overlay, added once"
        );
        assert!(
            selected.denoise_bytes < fallback.denoise_bytes,
            "the profile must actually be consulted, not shadowed by the larger global overlay"
        );

        // The same profile on the UNSELECTED reference task prices nothing for this base request.
        let mut unselected = native_quant_contract(lane, 2);
        unselected.asset_facts.overlay_bytes = 5 * GIB;
        unselected
            .phase_facts
            .as_mut()
            .unwrap()
            .native_quant
            .as_mut()
            .unwrap()
            .tasks[1]
            .adapter = Some(H3AdapterMemoryProfile {
            resident_bytes: GIB / 2,
            install_peak_bytes: GIB / 2,
            projections: vec![],
        });
        let ignored = native_quant_phase_floor(
            &unselected,
            &selection_for(MemoryStrategy::Resident),
            Some(request),
            geometry,
            ordinary,
        )
        .unwrap();
        assert_eq!(
            ignored.denoise_bytes,
            dit,
            "typed profiles keep the selected task's zero; the unselected task never leaks through a global overlay"
        );
    }
}

/// Typed profile presence and a positive selected byte count are different: an unselected task's
/// adapter must never leak into a zero-adapter selected task through the legacy global overlay.
#[test]
fn native_quant_typed_profiles_keep_selected_zero_without_global_overlay() {
    use gen_core::h3_adapter_memory::H3AdapterMemoryProfile;
    for lane in [VideoLane::Mlx, VideoLane::Candle] {
        for empty_selected_profile in [false, true] {
            let mut baseline = native_quant_contract(lane, 2);
            baseline.asset_facts.overlay_bytes = 0;
            let mut unselected = baseline.clone();
            unselected.asset_facts.overlay_bytes = 5 * GIB;
            let native = unselected
                .phase_facts
                .as_mut()
                .unwrap()
                .native_quant
                .as_mut()
                .unwrap();
            native.tasks[0].adapter = empty_selected_profile.then(H3AdapterMemoryProfile::default);
            native.tasks[1].adapter = Some(H3AdapterMemoryProfile {
                resident_bytes: 5 * GIB,
                install_peak_bytes: 7 * GIB,
                projections: vec![],
            });
            let request = native_quant_request(&[]);
            let geometry = geometry(124, VideoGeometryRole::Requested);
            let rows = native_rows_at(request, geometry, native);
            assert_eq!(native.adapter_resident_bytes(rows), 0);
            let selection = selection_for(MemoryStrategy::Resident);
            let ordinary = PhasePeaks {
                conditioning_bytes: 7,
                denoise_bytes: 11,
                decode_bytes: 13,
            };
            assert_eq!(
                native_quant_phase_floor(&unselected, &selection, Some(request), geometry, ordinary).unwrap(),
                native_quant_phase_floor(&baseline, &selection, Some(request), geometry, ordinary).unwrap(),
                "selected None/zero profile must remain zero, not inherit an unselected adapter via the global overlay"
            );
            assert_eq!(
                video_floor_weights_bytes(
                    &native_quant_selector(&unselected, request, lane),
                    geometry,
                    selection,
                    &[]
                )
                .unwrap(),
                video_floor_weights_bytes(
                    &native_quant_selector(&baseline, request, lane),
                    geometry,
                    selection,
                    &[]
                )
                .unwrap(),
                "the ordinary residency floor must use the same typed selected-task zero"
            );
        }
    }
}

/// Native-main late consumer delta (b): the selected partition's OWN patch geometry reaches the
/// consumer — `selected_patch` returns it exactly, and a request whose latent is not divisible
/// by it refuses with the native error instead of being priced at stock rows.
/// NOT-LOCALLY-EXECUTED at the current pin (needs native-main's selected_patch); hosted CI
/// compiles and runs it with the final pin.
#[test]
fn native_quant_selected_patch_geometry_is_propagated_not_stocked_on_both_backends() {
    for lane in [VideoLane::Mlx, VideoLane::Candle] {
        let mut contract = native_quant_contract(lane, 2);
        let native = contract
            .phase_facts
            .as_mut()
            .unwrap()
            .native_quant
            .as_mut()
            .unwrap();
        // The frame axis of this lattice (17n+5 → 124 frames, or its latent quarter 31) is
        // indivisible by 3 in every interpretation, so a [3, 2, 2] source patch must refuse.
        native.tasks[0].patch_size = [3, 2, 2];
        let request = native_quant_request(&[]);
        let geometry = geometry(124, VideoGeometryRole::Requested);
        let shape = request.shape_at(geometry);
        assert_eq!(
            native.selected_patch(shape).unwrap(),
            [3, 2, 2],
            "the selected task's actual patch is reported, never the stock [1, 2, 2]"
        );
        let ordinary = PhasePeaks {
            conditioning_bytes: 7,
            denoise_bytes: 11,
            decode_bytes: 13,
        };
        let refusal = native_quant_phase_floor(
            &contract,
            &selection_for(MemoryStrategy::Resident),
            Some(request),
            geometry,
            ordinary,
        )
        .unwrap_err()
        .to_string();
        assert!(
            refusal.contains("not divisible by source patch"),
            "an incompatible selected patch must surface the native refusal, not a default: {refusal}"
        );
    }
}

#[test]
fn native_quant_geometry_precision_and_schedule_reach_the_production_selector() {
    for lane in [VideoLane::Mlx, VideoLane::Candle] {
        let narrow = native_quant_contract(lane, 2);
        let wide = native_quant_contract(lane, 4);
        let request = native_quant_request(&[]);
        let geometry = geometry(124, VideoGeometryRole::Requested);
        let mut selector = native_quant_selector(&narrow, request, lane);
        let verdict = selector.select(geometry);
        let VideoRungSelection::Selected { needed_gb, .. } = verdict else {
            panic!("native estimator did not select: {verdict:?}")
        };
        let raw = selector.selections[0].predicted_peak_bytes;
        let native = narrow
            .phase_facts
            .as_ref()
            .unwrap()
            .native_quant
            .as_ref()
            .unwrap();
        let rows = native_rows_at(request, geometry, native);
        let selection = selector.selections[0].selection;
        let weights = video_floor_weights_bytes(
            &selector,
            geometry,
            selection,
            &narrow.engaged_composition(selection.strategy),
        )
        .unwrap();
        let expected = weights
            .saturating_add(GIB)
            .max(
                native
                    .precompute_peak_bytes_windowed(rows, None)
                    .unwrap()
                    .saturating_add(GIB / 4),
            )
            .max(
                native
                    .denoise_peak_bytes_windowed(rows, None)
                    .unwrap()
                    .saturating_add(GIB / 4),
            );
        assert_eq!(
            raw, expected,
            "admitted geometry must replace the borrowed placeholder shape"
        );
        assert_eq!(
            needed_gb,
            crate::memory_strategy::peak_bytes_to_gb(
                crate::memory_strategy::floor_admitted_peak_bytes(
                    match lane {
                        VideoLane::Mlx => MemoryBackend::Mlx,
                        VideoLane::Candle => MemoryBackend::Candle,
                    },
                    raw,
                    Some(raw.saturating_sub(weights)),
                )
            ),
            "the existing policy margin is applied exactly once"
        );
        let mut larger = native_quant_selector(&narrow, request, lane);
        assert!(matches!(
            larger.select(VideoAdmissionGeometry {
                width: 1344,
                height: 768,
                ..geometry
            }),
            VideoRungSelection::Selected { .. }
        ));
        assert!(
            larger.selections[0].predicted_peak_bytes > raw,
            "working buffers follow admitted geometry"
        );
        // Precision belongs to the selected source task, not an unselected partition. Candle
        // can need less cast scratch at F32, so preserve its value rather than assuming monotonicity.
        let references = vec![gen_core::Conditioning::Reference {
            image: native_image(64, 32),
            strength: None,
        }];
        let reference_request = native_quant_request(&references);
        let price_precision = |contract: &MemoryProviderContract| {
            let mut precise = native_quant_selector(contract, reference_request, lane);
            precise.identity.mode = "reference_to_video";
            precise.identity.reference_count = 1;
            precise.identity.reference_shape = "image";
            assert!(matches!(
                precise.select(geometry),
                VideoRungSelection::Selected { .. }
            ));
            precise.selections[0].predicted_peak_bytes
        };
        assert_ne!(
            price_precision(&narrow),
            price_precision(&wide),
            "selected native source precision is not coerced to request tier"
        );
        let mut source_patch = narrow.clone();
        for task in &mut source_patch
            .phase_facts
            .as_mut()
            .unwrap()
            .native_quant
            .as_mut()
            .unwrap()
            .tasks
        {
            task.patch_size = [1, 1, 1];
        }
        let mut patched = native_quant_selector(&source_patch, request, lane);
        assert!(matches!(
            patched.select(geometry),
            VideoRungSelection::Selected { .. }
        ));
        assert!(
            patched.selections[0].predicted_peak_bytes > raw,
            "source patch geometry controls visual rows, not a stock variant label"
        );
        let mut more_steps = native_quant_selector(
            &narrow,
            NativeQuantRequest {
                evaluations: Some(500),
                ..request
            },
            lane,
        );
        assert!(matches!(
            more_steps.select(geometry),
            VideoRungSelection::Selected { .. }
        ));
        assert!(
            more_steps.selections[0].predicted_peak_bytes > raw,
            "distinct-timestep tables remain resident"
        );
    }
}

#[test]
fn native_quant_separate_stages_fit_resident_and_staged_on_both_backends() {
    for lane in [VideoLane::Mlx, VideoLane::Candle] {
        for strategy in [MemoryStrategy::Resident, MemoryStrategy::StagedResidency] {
            let mut contract = native_quant_contract(lane, 2);
            let native = contract
                .phase_facts
                .as_mut()
                .unwrap()
                .native_quant
                .as_mut()
                .unwrap();
            native.tasks.retain(|task| !task.reference_task);
            let task = &mut native.tasks[0];
            task.resident_bytes = 6 * GIB;
            task.constructor_bytes = 9 * GIB;
            task.evicted_bytes = 4 * GIB;
            task.table_bytes_per_timestep = 0;
            task.projections.clear();
            native.video_decode_resident_bytes = 5 * GIB;
            native.audio_decode_resident_bytes = 3 * GIB;
            contract.asset_facts.conditioning_bytes = 7 * GIB;
            contract.asset_facts.transformer_bytes = 6 * GIB;
            contract.asset_facts.decoder_bytes = 8 * GIB;
            contract.asset_facts.base_bytes = 21 * GIB;
            contract.asset_facts.overlay_bytes = 0;
            // Restrict the offered capability, not the prediction arithmetic: exercise each
            // actual candidate through the production selector instead of a copied formula.
            for cap in &mut contract.strategies {
                cap.support = if cap.strategy == strategy {
                    MemoryStrategySupport::Implemented
                } else {
                    MemoryStrategySupport::Missing
                };
            }
            assert!(
                contract.conformance_errors().is_empty(),
                "{:?}",
                contract.conformance_errors()
            );
            let raw_peak = 9 * GIB;
            let stage_weights = 7 * GIB;
            let admitted = crate::memory_strategy::floor_admitted_peak_bytes(
                match lane {
                    VideoLane::Mlx => MemoryBackend::Mlx,
                    VideoLane::Candle => MemoryBackend::Candle,
                },
                raw_peak,
                Some(raw_peak - stage_weights),
            );
            let host_bytes = admitted + GIB / 4;
            let host_gb = crate::memory_strategy::peak_bytes_to_gb(host_bytes);
            let mut selector = native_quant_selector(&contract, native_quant_request(&[]), lane);
            selector.budget = budget(host_gb);
            let verdict = selector.select(geometry(124, VideoGeometryRole::Requested));
            assert!(matches!(verdict, VideoRungSelection::Selected { .. }), "separate native stages fit; their legacy sum does not: {lane:?} {strategy:?} {verdict:?}");
            let selected = &selector.selections[0];
            assert_eq!(selected.selection.strategy, strategy);
            assert_eq!(selected.predicted_peak_bytes, 9 * GIB, "actual cold constructor exceeds the ordinary stage+activation maximum and must remain priced");
            assert!(contract.asset_facts.base_bytes > host_bytes);
            let mut legacy = contract.clone();
            legacy.phase_facts.as_mut().unwrap().native_quant = None;
            let mut legacy_selector =
                native_quant_selector(&legacy, native_quant_request(&[]), lane);
            legacy_selector.budget = budget(host_gb);
            assert!(
                matches!(
                    legacy_selector.select(geometry(124, VideoGeometryRole::Requested)),
                    VideoRungSelection::Reject { .. }
                ),
                "the same policy-derived budget cannot fit the legacy cross-stage sum"
            );
        }
    }
}

#[test]
fn native_quant_unselected_task_changes_do_not_move_the_selected_request_budget() {
    let references = vec![gen_core::Conditioning::Reference {
        image: native_image(64, 32),
        strength: None,
    }];
    let geometry = geometry(124, VideoGeometryRole::Requested);
    for lane in [VideoLane::Mlx, VideoLane::Candle] {
        for reference in [false, true] {
            let contract = native_quant_contract(lane, 2);
            let conditioning = if reference {
                references.as_slice()
            } else {
                &[]
            };
            let request = native_quant_request(conditioning);
            let estimate = |contract: &MemoryProviderContract| {
                let mut selector = native_quant_selector(contract, request, lane);
                if reference {
                    selector.identity.mode = "reference_to_video";
                    selector.identity.reference_count = 1;
                    selector.identity.reference_shape = "image";
                }
                let verdict = selector.select(geometry);
                let VideoRungSelection::Selected { needed_gb, .. } = verdict else {
                    panic!("{verdict:?}")
                };
                (selector.selections[0].predicted_peak_bytes, needed_gb)
            };
            let baseline = estimate(&contract);
            let mut changed = contract.clone();
            let unselected = changed
                .phase_facts
                .as_mut()
                .unwrap()
                .native_quant
                .as_mut()
                .unwrap()
                .tasks
                .iter_mut()
                .find(|task| task.reference_task != reference)
                .unwrap();
            unselected.resident_bytes = 64 * GIB;
            unselected.constructor_bytes = 128 * GIB;
            unselected.table_bytes_per_timestep = GIB;
            unselected.patch_size = [2, 2, 2];
            // Real provider asset facts summarize all loadable tasks; those summary maxima
            // must not sneak an unselected partition back under the request-scoped native floor.
            changed.asset_facts.transformer_bytes = 64 * GIB;
            changed.asset_facts.base_bytes = 66 * GIB;
            assert_eq!(estimate(&changed), baseline, "unselected task storage/constructor/cache/patch and aggregate maxima cannot price this request");
        }
    }
}

fn native_quant_window_contract() -> MemoryProviderContract {
    use gen_core::h3_memory::{window::WindowAllocation, NativeProjection, RowDomain};
    let mut contract = native_quant_contract(VideoLane::Mlx, 2);
    let window_projection = |base: &str, rows| NativeProjection {
        base: base.into(),
        descriptor_bytes: 0,
        input: 1024,
        output: 2048,
        rotation_group: 256,
        activation_width: 2,
        w4a8: false,
        bias_width: Some(4),
        bias_dtype: Some(gen_core::weightsmeta::Dtype::F32),
        rows,
    };
    let mut projections = vec![window_projection(
        "token_refiner.attn.to_q",
        RowDomain::Conditioning,
    )];
    let mut inventory = vec![(String::from("token_refiner.attn.to_q.weight"), GIB)];
    for block in 0..4 {
        projections.push(window_projection(
            &format!("transformer_blocks.{block}.attn.to_q"),
            RowDomain::Packed,
        ));
        inventory.push((
            format!("transformer_blocks.{block}.attn.to_q.weight"),
            4 * GIB,
        ));
    }
    let plan = WindowAllocation::from_resident_tensors(&inventory, &projections, 0, true).unwrap();
    let native = contract
        .phase_facts
        .as_mut()
        .unwrap()
        .native_quant
        .as_mut()
        .unwrap();
    let mut task = native.tasks[0].clone();
    task.resident_bytes = 17 * GIB + 4 * 256 * 256;
    task.evicted_bytes = 0;
    task.table_bytes_per_timestep = 0;
    task.projections = projections;
    task.window = Some(plan);
    native.tasks = vec![task];
    native.conditioning_stream = Some(gen_core::StreamedWeightFacts {
        resident_bytes: 2 * GIB,
        stacks: vec![vec![2 * GIB; 7]],
    });
    contract.asset_facts.transformer_bytes = native.tasks[0].resident_bytes;
    contract.asset_facts.conditioning_bytes = 16 * GIB;
    contract.asset_facts.decoder_bytes = GIB;
    contract.asset_facts.base_bytes = contract.asset_facts.transformer_bytes + 17 * GIB;
    contract.asset_facts.overlay_bytes = 0;
    contract.lifecycle.transformer_window_materialization = true;
    let cap = contract
        .strategies
        .iter_mut()
        .find(|cap| cap.strategy == MemoryStrategy::BoundedTransformerResidency)
        .unwrap();
    cap.support = MemoryStrategySupport::Implemented;
    cap.parameters.transformer_window_sizes = vec![1];
    cap.parameters.transformer_window_components = vec![gen_core::TransformerComponent::Both];
    contract = with_load_shape(contract, LoadShape::DeferredMaterialization);
    assert!(
        contract.conformance_errors().is_empty(),
        "{:?}",
        contract.conformance_errors()
    );
    contract
}

#[test]
fn native_quant_declared_window_scopes_reach_selector_and_reject_unsupported_choices() {
    use gen_core::TransformerComponent::{Both, Dit, TextEncoder};
    for (allowed, expected) in [
        (vec![], None),
        (vec![Dit], None),
        (vec![TextEncoder], Some(TextEncoder)),
        (vec![Both], Some(Both)),
        (vec![Both, Dit], None),
        (vec![Both, TextEncoder], Some(TextEncoder)),
        (vec![Dit, TextEncoder, Both], Some(Both)),
    ] {
        let mut contract = native_quant_window_contract();
        for capability in &mut contract.strategies {
            capability.support =
                if capability.strategy == MemoryStrategy::BoundedTransformerResidency {
                    capability.parameters.transformer_window_components = allowed.clone();
                    MemoryStrategySupport::Implemented
                } else {
                    MemoryStrategySupport::Missing
                };
        }
        assert!(
            contract.conformance_errors().is_empty(),
            "{:?}",
            contract.conformance_errors()
        );
        let canonical = MemorySelection {
            strategy: MemoryStrategy::BoundedTransformerResidency,
            parameters: gen_core::MemoryStrategyParameters {
                transformer_window_size: Some(1),
                transformer_window_component: expected,
                ..Default::default()
            },
            tier: tier(),
        };
        assert!(contract.validate_selection(&canonical).is_ok());
        for requested in [Dit, TextEncoder, Both] {
            let explicit = MemorySelection {
                parameters: gen_core::MemoryStrategyParameters {
                    transformer_window_component: Some(requested),
                    ..canonical.parameters
                },
                ..canonical
            };
            let supported = if allowed.is_empty() {
                requested == Dit
            } else {
                allowed.contains(&requested)
            };
            assert_eq!(
                contract.validate_selection(&explicit).is_ok(),
                supported,
                "explicit scope must not be silently coerced: {allowed:?} {requested:?}"
            );
            assert_eq!(
                explicit.parameters.transformer_window_component,
                Some(requested)
            );
        }
        let request = native_quant_request(&[]);
        let geometry = geometry(124, VideoGeometryRole::Requested);
        let mut selector = native_quant_selector(&contract, request, VideoLane::Mlx);
        let engaged = contract.engaged_composition(canonical.strategy);
        let weights = video_floor_weights_bytes(&selector, geometry, canonical, &engaged).unwrap();
        let ordinary = weights.saturating_add(GIB);
        let raw = native_quant_phase_floor(
            &contract,
            &canonical,
            Some(request),
            geometry,
            PhasePeaks {
                conditioning_bytes: ordinary,
                denoise_bytes: ordinary,
                decode_bytes: ordinary,
            },
        )
        .unwrap()
        .peak_bytes();
        let admitted = crate::memory_strategy::floor_admitted_peak_bytes(
            MemoryBackend::Mlx,
            raw,
            Some(raw.saturating_sub(weights)),
        );
        selector.budget = if allowed.len() == 3 {
            budget(12.0)
        } else {
            budget(crate::memory_strategy::peak_bytes_to_gb(
                admitted.saturating_add(GIB / 4),
            ))
        };
        let verdict = selector.select(geometry);
        assert!(
            matches!(
                verdict,
                VideoRungSelection::Selected {
                    rung: StrategyRung::BoundedTransformerResidency,
                    ..
                }
            ),
            "declared scope must reach the actual selector: {allowed:?} {verdict:?}"
        );
        assert_eq!(
            selector.selections[0]
                .selection
                .parameters
                .transformer_window_component,
            expected
        );
        assert_eq!(selector.selections[0].predicted_peak_bytes, raw);
        let nonwindowed = crate::mlx_fit_gate::estimate_floor_smallest_parameters(
            &contract,
            &[MemoryStrategy::Resident],
        )
        .unwrap();
        assert_eq!(nonwindowed.transformer_window_component, None);
        let mut fallback = contract.clone();
        fallback.phase_facts.as_mut().unwrap().native_quant = None;
        let unchanged =
            crate::mlx_fit_gate::estimate_floor_smallest_parameters(&fallback, &engaged).unwrap();
        assert_eq!(
            unchanged.transformer_window_component, None,
            "non-adopting providers keep legacy implicit scope behavior"
        );
        if allowed.len() == 3 {
            let mut widest = 0;
            for scope in [Dit, TextEncoder, Both] {
                let scoped = MemorySelection {
                    parameters: gen_core::MemoryStrategyParameters {
                        transformer_window_component: Some(scope),
                        ..canonical.parameters
                    },
                    ..canonical
                };
                let weights =
                    video_floor_weights_bytes(&selector, geometry, scoped, &engaged).unwrap();
                let ordinary = weights.saturating_add(GIB);
                let raw = native_quant_phase_floor(
                    &contract,
                    &scoped,
                    Some(request),
                    geometry,
                    PhasePeaks {
                        conditioning_bytes: ordinary,
                        denoise_bytes: ordinary,
                        decode_bytes: ordinary,
                    },
                )
                .unwrap()
                .peak_bytes();
                let needed = crate::memory_strategy::floor_admitted_peak_bytes(
                    MemoryBackend::Mlx,
                    raw,
                    Some(raw.saturating_sub(weights)),
                );
                assert_eq!(
                    needed <= 12 * GIB,
                    scope == Both,
                    "the tight mixed-scope budget genuinely requires Both"
                );
                widest = widest.max(needed);
            }
            let mut wide = native_quant_selector(&contract, request, VideoLane::Mlx);
            wide.budget = budget(crate::memory_strategy::peak_bytes_to_gb(
                widest.saturating_add(GIB / 4),
            ));
            assert!(matches!(
                wide.select(geometry),
                VideoRungSelection::Selected {
                    rung: StrategyRung::BoundedTransformerResidency,
                    ..
                }
            ));
            // All scopes fit: retain the shared selector's highest-footprint-fit preference.
            // Here that is TE-only (full 17 GiB DiT), not forced Both or enum-first Dit.
            assert_eq!(
                wide.selections[0].selection.parameters.window_component(),
                TextEncoder
            );
            assert_eq!(
                wide.selections[0]
                    .selection
                    .parameters
                    .transformer_window_size,
                Some(1)
            );
        }
    }
}

#[test]
fn native_quant_windowed_dit_and_conditioner_reach_rung_four_without_full_component_floor() {
    let contract = native_quant_window_contract();
    let request = native_quant_request(&[]);
    let geometry = geometry(124, VideoGeometryRole::Requested);
    let mut selector = native_quant_selector(&contract, request, VideoLane::Mlx);
    selector.budget = budget(12.0);
    let verdict = selector.select(geometry);
    assert!(matches!(verdict, VideoRungSelection::Selected { rung: StrategyRung::BoundedTransformerResidency, .. }), "actual root/current-window and TE inventory must fit without charging full components: {verdict:?}");
    let selected = &selector.selections[0];
    assert_eq!(
        selected.selection.parameters.transformer_window_size,
        Some(1)
    );
    assert_eq!(
        selected.selection.parameters.window_component(),
        gen_core::TransformerComponent::Both
    );
    let native = contract
        .phase_facts
        .as_ref()
        .unwrap()
        .native_quant
        .as_ref()
        .unwrap();
    let rows = request.rows_at(native, geometry).unwrap();
    let weights = video_floor_weights_bytes(
        &selector,
        geometry,
        selected.selection,
        &contract.engaged_composition(selected.selection.strategy),
    )
    .unwrap();
    let expected_weights = native
        .resident_peak_bytes_windowed(rows, Some(1))
        .unwrap()
        .max(4 * GIB)
        .max(GIB);
    assert_eq!(
        weights, expected_weights,
        "ordinary raw floor consumes correlated native and TE residency without scratch"
    );
    let expected = weights
        .saturating_add(GIB)
        .max(
            native
                .precompute_peak_bytes_windowed(rows, Some(1))
                .unwrap(),
        )
        .max(native.denoise_peak_bytes_windowed(rows, Some(1)).unwrap());
    assert_eq!(selected.predicted_peak_bytes, expected);
}

fn native_quant_with_conditioning_contract(lane: VideoLane) -> MemoryProviderContract {
    let mut contract = native_quant_contract(lane, 2);
    let native = contract
        .phase_facts
        .as_mut()
        .unwrap()
        .native_quant
        .as_mut()
        .unwrap();
    native.conditioning = Some(
        gen_core::h3_conditioning_memory::H3ConditioningMemoryFacts {
            unified_memory: lane == VideoLane::Mlx,
            lazy_encode: lane == VideoLane::Mlx,
            video_element_bytes: if lane == VideoLane::Mlx { 4 } else { 2 },
            audio_decode_element_bytes: if lane == VideoLane::Mlx { 4 } else { 2 },
            ..Default::default()
        },
    );
    contract
}

fn native_image(width: u32, height: u32) -> gen_core::Image {
    gen_core::Image {
        width,
        height,
        pixels: vec![0; (width * height * 3) as usize],
    }
}

fn native_audio(samples: usize) -> gen_core::AudioTrack {
    gen_core::AudioTrack {
        samples: vec![0.0; samples],
        sample_rate: 32_000,
        channels: 2,
        stems: vec![],
    }
}

#[test]
fn native_quant_resolved_references_and_keyframes_price_real_encode_and_serial_decode() {
    let keyframes = vec![gen_core::Conditioning::Keyframe {
        image: native_image(320, 192),
        frame_idx: 0,
        strength: 1.0,
    }];
    let references = vec![
        gen_core::Conditioning::MultiReference {
            images: vec![native_image(64, 32)],
        },
        gen_core::Conditioning::ReferenceVideo {
            frames: vec![native_image(64, 32); 13],
            fps: 24.0,
            audio: Some(native_audio(6_400)),
        },
        gen_core::Conditioning::ReferenceAudio {
            audio: native_audio(12_800),
            strength: None,
        },
    ];
    let geometry = VideoAdmissionGeometry {
        width: 320,
        height: 192,
        ..geometry(124, VideoGeometryRole::Requested)
    };
    for lane in [VideoLane::Mlx, VideoLane::Candle] {
        let contract = native_quant_with_conditioning_contract(lane);
        let native = contract
            .phase_facts
            .as_ref()
            .unwrap()
            .native_quant
            .as_ref()
            .unwrap();
        let facts = native.conditioning.as_ref().unwrap();
        let empty = native_quant_request(&[]);
        let empty_rows = native_rows_at(empty, geometry, native);
        for (is_keyframe, conditioning) in
            [(true, keyframes.as_slice()), (false, references.as_slice())]
        {
            let request = native_quant_request(conditioning);
            let shape = gen_core_h3::veda::workspace::Request {
                width: geometry.width,
                height: geometry.height,
                frames: geometry.frames,
                ..request.shape
            };
            let workspace = gen_core_h3::h3_conditioning_memory::workspace(&shape, facts).unwrap();
            assert!(
                workspace.conditioning_bytes > 0,
                "real references never classify as encodes-nothing"
            );
            let rows = native_rows_at(request, geometry, native);
            assert!(rows.packed > empty_rows.packed);
            assert!(rows.conditioning > empty_rows.conditioning);
            let phases = native_quant_phase_floor(
                &contract,
                &selection_for(MemoryStrategy::Resident),
                Some(request),
                geometry,
                PhasePeaks {
                    conditioning_bytes: 0,
                    denoise_bytes: 0,
                    decode_bytes: 0,
                },
            )
            .unwrap();
            assert_eq!(
                phases.conditioning_bytes,
                native.conditioning_resident_bytes + workspace.conditioning_bytes
            );
            assert_eq!(
                phases.decode_bytes,
                (native.video_decode_resident_bytes + workspace.video_decode_bytes)
                    .max(native.audio_decode_resident_bytes + workspace.audio_decode_bytes),
                "serial decoder components are maxed with their own workspaces, not summed"
            );
            let larger = VideoAdmissionGeometry {
                width: 640,
                height: 384,
                ..geometry
            };
            let large_phases = native_quant_phase_floor(
                &contract,
                &selection_for(MemoryStrategy::Resident),
                Some(request),
                larger,
                PhasePeaks {
                    conditioning_bytes: 0,
                    denoise_bytes: 0,
                    decode_bytes: 0,
                },
            )
            .unwrap();
            assert!(large_phases.decode_bytes > phases.decode_bytes);
            if is_keyframe {
                assert!(
                    large_phases.conditioning_bytes > phases.conditioning_bytes,
                    "fitted keyframe encoding follows the admitted canvas"
                );
            }
        }
    }
}

#[test]
fn native_quant_constructor_peaks_are_not_summed_with_forward_workspace() {
    let conditioning = vec![gen_core::Conditioning::Keyframe {
        image: native_image(320, 192),
        frame_idx: 0,
        strength: 1.0,
    }];
    let request = native_quant_request(&conditioning);
    let geometry = VideoAdmissionGeometry {
        width: 320,
        height: 192,
        ..geometry(124, VideoGeometryRole::Requested)
    };
    for lane in [VideoLane::Mlx, VideoLane::Candle] {
        let mut contract = native_quant_with_conditioning_contract(lane);
        let zero = PhasePeaks {
            conditioning_bytes: 0,
            denoise_bytes: 0,
            decode_bytes: 0,
        };
        let baseline = native_quant_phase_floor(
            &contract,
            &selection_for(MemoryStrategy::Resident),
            Some(request),
            geometry,
            zero,
        )
        .unwrap();
        let native = contract
            .phase_facts
            .as_mut()
            .unwrap()
            .native_quant
            .as_mut()
            .unwrap();
        native.conditioning_load_bytes = baseline.conditioning_bytes + GIB;
        native.audio_decode_load_bytes = baseline.decode_bytes + GIB;
        let constructor_conditioning = native.conditioning_load_bytes;
        let constructor_decode = native.audio_decode_load_bytes;
        let actual = native_quant_phase_floor(
            &contract,
            &selection_for(MemoryStrategy::Resident),
            Some(request),
            geometry,
            zero,
        )
        .unwrap();
        assert_eq!(actual.conditioning_bytes, constructor_conditioning);
        assert_eq!(actual.decode_bytes, constructor_decode);
        let video_constructor = constructor_decode + GIB;
        contract
            .phase_facts
            .as_mut()
            .unwrap()
            .native_quant
            .as_mut()
            .unwrap()
            .video_decode_load_bytes = video_constructor;
        let video = native_quant_phase_floor(
            &contract,
            &selection_for(MemoryStrategy::Resident),
            Some(request),
            geometry,
            zero,
        )
        .unwrap();
        assert_eq!(
            video.decode_bytes, video_constructor,
            "video cast constructors are a separate maximum, not forward co-residency"
        );
    }
}

#[test]
fn native_quant_imported_identity_admits_without_measurements_and_rejects_invalid_geometry() {
    for lane in [VideoLane::Mlx, VideoLane::Candle] {
        let contract = native_quant_with_conditioning_contract(lane);
        let generator = fixture_generator(Some(contract));
        let keyframes = vec![gen_core::Conditioning::Keyframe {
            image: native_image(320, 192),
            frame_idx: 0,
            strength: 1.0,
        }];
        let make_request = || {
            let mut request = inputs(124, budget(512.0), GIB);
            request.model_id = "community-checkpoint-9f51";
            request.model_family = "minimax_h3";
            request.route = "minimax_h3";
            request.lane = lane;
            request.transformer_variant = None;
            request.decoder = None;
            request.width = 320;
            request.height = 192;
            request.mode = "image_to_video";
            request.reference_count = 1;
            request.reference_shape = "keyframe";
            request.native_quant_request = Some(native_quant_request(&keyframes));
            request
        };
        let request = make_request();
        assert!(
            !sceneworks_core::video_request::video_admission_surface(request.model_id, lane).routed
        );
        assert!(
            packaged_video_evidence_covers_request(&generator, &request),
            "typed allocation estimates are usable without a capture gate"
        );
        let outcome = admit_video_generation(&generator, request);
        assert!(outcome.refusal.is_none(), "{:?}", outcome.refusal);
        let context = outcome
            .context
            .expect("a real imported provider contract reaches admission");
        assert!(context.evidence_revision.contains("estimate"));
        assert_eq!(context.geometry.width, 320);
        assert_eq!(context.geometry.frames, 124);
        assert!(context.has_reference);
        let mut invalid = make_request();
        invalid.width = 321;
        let refused = admit_video_generation(&generator, invalid);
        assert!(
            refused.refusal.is_some(),
            "native source geometry validation cannot silently floor an off-grid canvas"
        );
        let untrusted = fixture_generator(None);
        assert!(!packaged_video_evidence_covers_request(
            &untrusted,
            &make_request()
        ));
        assert_eq!(
            admit_video_generation(&untrusted, make_request()),
            VideoAdmissionOutcome::default()
        );
        let unprofiled = fixture_generator(Some(fixture_contract(6, 1, &[])));
        assert!(!packaged_video_evidence_covers_request(
            &unprofiled,
            &make_request()
        ));
        assert_eq!(
            admit_video_generation(&unprofiled, make_request()),
            VideoAdmissionOutcome::default()
        );
        let mut off_lattice = make_request();
        off_lattice.frames = 125;
        assert!(admit_video_generation(&generator, off_lattice)
            .refusal
            .is_some());
    }
}

#[test]
fn native_quant_none_preserves_static_prediction_and_requires_no_request_geometry() {
    let contract = fixture_contract(6, 1, &[]);
    let ordinary = PhasePeaks {
        conditioning_bytes: 7,
        denoise_bytes: 11,
        decode_bytes: 13,
    };
    assert_eq!(
        native_quant_phase_floor(
            &contract,
            &selection_for(MemoryStrategy::Resident),
            None,
            geometry(124, VideoGeometryRole::Requested),
            ordinary
        )
        .unwrap(),
        ordinary
    );
    let generator = fixture_generator(Some(contract));
    let mut request = inputs(124, budget(128.0), GIB);
    request.model_id = "minimax_h3";
    request.model_family = "minimax_h3";
    request.route = "minimax_h3";
    request.transformer_variant = None;
    request.decoder = None;
    assert!(!packaged_video_evidence_covers_request(
        &generator, &request
    ));
    assert_eq!(
        admit_video_generation(&generator, request),
        VideoAdmissionOutcome::default()
    );
}

#[tokio::test]
async fn video_admission_propagates_memory_context_from_spawn_blocking_thread() {
    use sceneworks_core::memory_guard::{MemoryPressureLevel, MemoryProbe, MemorySample};

    struct CriticalProbe(u64);
    impl MemoryProbe for CriticalProbe {
        fn sample(&self) -> MemorySample {
            MemorySample {
                pressure: MemoryPressureLevel::Critical,
                footprint_bytes: self.0,
            }
        }
    }

    let session = crate::memory_guard::MlxMemoryGuardSession::start(
        "job-video-ctx",
        "mlx-worker-1",
        crate::memory_guard::JobMemoryContext::default(),
        std::sync::Arc::new(CriticalProbe(60 * GIB)),
        std::time::Duration::from_millis(5),
        None,
    );
    let handle = session.handle();
    for _ in 0..40 {
        if handle.is_oom_triggered() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    assert!(handle.is_oom_triggered());

    let expected_context =
        crate::memory_guard::with_active_memory_guard(Some(handle.clone()), async move {
            let ctx = crate::load_progress::Context::capture();
            tokio::task::spawn_blocking(move || {
                let _installed = ctx.install();
                let generator = fixture_generator(Some(fixture_contract(
                    20,
                    4,
                    &[MemoryStrategy::StagedResidency],
                )));
                let outcome = with_empty_video_anchor_store(|| {
                    admit_video_generation_with_curves(
                        &generator,
                        inputs(241, budget(128.0), 18 * GIB),
                        None,
                    )
                });
                assert!(outcome.refusal.is_none(), "{outcome:?}");
                outcome.context.expect("video admission context")
            })
            .await
            .expect("spawn_blocking joins")
        })
        .await;

    let (final_oom, _) = session.finish();
    let final_oom = final_oom.expect("typed OOM failure recorded");
    assert!(
        expected_context.predicted_peak_bytes > 0,
        "video admission must price a non-zero predicted peak"
    );
    assert!(
        final_oom
            .minimum_bytes
            .is_some_and(|min| min >= expected_context.predicted_peak_bytes),
        "video admission must propagate total minimum bytes to the active guard: {final_oom:?}"
    );
    assert_eq!(
        final_oom.budget_bytes,
        Some(
            expected_context
                .budget
                .effective_bytes()
                .min(expected_context.budget.total_bytes)
        ),
        "video admission must propagate effective budget bytes to the active guard"
    );
}

#[test]
fn mma4_d4_post_load_admits_optimized_composition_at_minimum_plus_one_and_keeps_legacy_refusal_at_minus_one(
) {
    // Use ltx_2_5 MLX bf16 distilled/conv, whose packaged measured optimized anchor is ~11.73 GB.
    let anchors =
        sceneworks_core::memory_anchor::packaged_memory_anchors().expect("packaged anchors");
    let opt = anchors
        .optimized_anchor_for(&sceneworks_core::memory_anchor::ModelQuantKey::video(
            "ltx_2_5",
            sceneworks_core::memory_anchor::AnchorBackend::Mlx,
            "bf16",
            Some(Ltx25TransformerVariant::Distilled),
            Some(Ltx25Decoder::Conv),
        ))
        .expect("ltx_2_5 MLX bf16 distilled/conv optimized anchor");
    let min_bytes = opt.measured_peak_bytes();

    // Build a provider contract implementing every rung through BoundedTransformerResidency,
    // whose resident weights (60 GiB) exceed a budget of `min_bytes + 1` so the ladder's own
    // floor candidates all refuse — D4 must select the optimized composition instead of refusing!
    let mut contract = with_load_shape(
        ltx25_fixture_contract(&[
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ]),
        LoadShape::DeferredMaterialization,
    );
    contract.asset_facts.base_bytes = 60 * GIB;
    contract.asset_facts.conditioning_bytes = 4 * GIB;
    contract.asset_facts.transformer_bytes = 56 * GIB;
    let generator = fixture_generator(Some(contract));

    let make_req = |budget_bytes: u64| {
        let mut req = inputs(145, None, 18 * GIB);
        req.model_id = "ltx_2_5";
        req.model_family = "ltx-video";
        req.route = "ltx_2_5";
        req.tier = MemoryNumericTier {
            precision: gen_core::Precision::Bf16,
            quant: None,
            component_precision_floors: &[],
        };
        req.transformer_variant = Some(Ltx25TransformerVariant::Distilled);
        req.decoder = Some(Ltx25Decoder::Conv);
        req.width = 1280;
        req.height = 704;
        req.frames = 145;
        req.fps = 24;
        req.runtime = Some(VideoRuntimeMemoryState {
            budget: gen_core::MemoryBudget {
                total_bytes: budget_bytes,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            cache_state: gen_core::MemoryCacheState::Cold,
            load_policy: gen_core::OffloadPolicy::Resident,
            provider_resident_bytes: 0,
        });
        req
    };

    assert!(
        packaged_video_evidence_covers_request(&generator, &make_req(min_bytes + 1)),
        "fixture must exercise the real ladder -> D4 override path, not fail-open"
    );

    // At minimum + 1: D4 admits with the optimized composition (zero refusal!).
    let admitted = admit_video_generation(&generator, make_req(min_bytes + 1));
    assert!(
        admitted.refusal.is_none(),
        "D4: budget at minimum + 1 must never refuse: {:?}",
        admitted.refusal
    );
    let ctx = admitted
        .context
        .expect("admitted at minimum + 1 must carry a MemoryRunContext");
    assert_eq!(
        ctx.selection.strategy,
        MemoryStrategy::BoundedTransformerResidency,
        "when budget covers only the minimum, admission must select the optimized composition"
    );
    assert!(
        admitted.memory.is_some(),
        "optimized composition must attach GenerationMemory knobs"
    );

    // At minimum - 1: below minimum, so today's refusal rule refuses unchanged!
    let refused = admit_video_generation(&generator, make_req(min_bytes - 1));
    assert!(
        refused.refusal.is_some(),
        "below minimum where today's ladder refuses must keep refusing"
    );
}

/// SW-7523: packaged video anchors are NAG-off measurements, so the resolved minimum the ladder
/// grades charges the provider-priced NAG workspace exactly once when NAG is active, and nothing
/// when it is not.
#[test]
fn video_minimum_charges_the_active_nag_workspace_once() {
    let mut req = inputs(177, None, 18 * GIB);
    req.model_id = "ltx_2_5";
    req.route = "ltx_2_5";
    req.tier = MemoryNumericTier {
        precision: Precision::Bf16,
        quant: None,
        component_precision_floors: &[],
    };
    req.mode = "image_to_video";
    req.reference_count = 1;
    req.reference_shape = "image";
    let nag_off = resolve_video_request_minimum(&req)
        .expect("LTX I2V resolves a minimum")
        .minimum_bytes;
    let nag_bytes = 3 * GIB + 12_345;
    req.nag_workspace_bytes = nag_bytes;
    let nag_on = resolve_video_request_minimum(&req)
        .expect("LTX I2V resolves a minimum with NAG")
        .minimum_bytes;
    assert_eq!(nag_on, nag_off + nag_bytes);
    req.nag_workspace_bytes = 0;
    assert_eq!(
        resolve_video_request_minimum(&req).unwrap().minimum_bytes,
        nag_off
    );
}

#[tokio::test]
async fn mma4_ac2_wan_and_ltx_fail_open_below_minimum_record_memory_context_and_stamp_strategy() {
    use sceneworks_core::memory_guard::{MemoryPressureLevel, MemoryProbe, MemorySample};

    struct CriticalProbe(u64);
    impl MemoryProbe for CriticalProbe {
        fn sample(&self) -> MemorySample {
            MemorySample {
                pressure: MemoryPressureLevel::Critical,
                footprint_bytes: self.0,
            }
        }
    }

    // 1. LTX-2.5 MLX bf16 (distilled/conv) in `image_to_video` mode hits the fail-open branch
    //    (`video_admission.rs:2382-2423`) because packaged evidence only covers T2V.
    let anchors =
        sceneworks_core::memory_anchor::packaged_memory_anchors().expect("packaged anchors");
    let ltx_opt = anchors
        .optimized_anchor_for(&sceneworks_core::memory_anchor::ModelQuantKey::video(
            "ltx_2_5",
            sceneworks_core::memory_anchor::AnchorBackend::Mlx,
            "bf16",
            Some(Ltx25TransformerVariant::Distilled),
            Some(Ltx25Decoder::Conv),
        ))
        .expect("ltx_2_5 MLX bf16 distilled/conv optimized anchor");

    let mut ltx_i2v = inputs(177, None, 18 * GIB);
    ltx_i2v.model_id = "ltx_2_5";
    ltx_i2v.route = "ltx_2_5";
    ltx_i2v.tier = MemoryNumericTier {
        precision: Precision::Bf16,
        quant: None,
        component_precision_floors: &[],
    };
    ltx_i2v.mode = "image_to_video";
    ltx_i2v.reference_count = 1;
    ltx_i2v.reference_shape = "image";
    ltx_i2v.width = 1280;
    ltx_i2v.height = 704;
    ltx_i2v.frames = 177;
    let ltx_min = resolve_video_request_minimum(&ltx_i2v)
        .expect("cross-mode LTX I2V resolves minimum from model quant");
    assert!(ltx_min.minimum_bytes >= ltx_opt.measured_peak_bytes());

    ltx_i2v.runtime = Some(VideoRuntimeMemoryState {
        budget: gen_core::MemoryBudget {
            total_bytes: ltx_min.minimum_bytes - 1,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        cache_state: gen_core::MemoryCacheState::Cold,
        load_policy: gen_core::OffloadPolicy::Resident,
        provider_resident_bytes: 0,
    });

    let generator = fixture_generator(Some(fixture_contract(
        20,
        4,
        &[MemoryStrategy::StagedResidency],
    )));
    assert!(
        !packaged_video_evidence_covers_request(&generator, &ltx_i2v),
        "LTX I2V must hit the fail-open branch at video_admission.rs:2382"
    );

    let session = crate::memory_guard::MlxMemoryGuardSession::start(
        "job-ac2-ltx",
        "mlx-worker-1",
        crate::memory_guard::JobMemoryContext::default(),
        std::sync::Arc::new(CriticalProbe(80 * GIB)),
        std::time::Duration::from_millis(5),
        None,
    );
    let handle = session.handle();
    for _ in 0..40 {
        if handle.is_oom_triggered() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }

    let outcome = crate::memory_guard::with_active_memory_guard(Some(handle), async move {
        admit_video_generation(&generator, ltx_i2v)
    })
    .await;
    let (oom, _) = session.finish();
    let oom = oom.expect("guard captured memory context");
    assert_eq!(oom.minimum_bytes, Some(ltx_min.minimum_bytes));
    assert_eq!(oom.budget_bytes, Some(ltx_min.minimum_bytes - 1));
    assert!(
        outcome.refusal.is_none(),
        "AC2: fail-open LTX below minimum must never be newly refused"
    );
    let ctx = outcome
        .context
        .expect("AC2: fail-open LTX below minimum must build an optimized MemoryRunContext");
    assert_eq!(ctx.selection.strategy, MemoryStrategy::StagedResidency);

    // Verify canonical stamp writer records rung, minimumBytes, and minimumBasis.
    let mut raw_settings = sceneworks_core::contracts::JsonObject::new();
    sceneworks_core::admission::stamp_memory_strategy_rung_with_minimum(
        &mut raw_settings,
        ctx.selection.strategy,
        "mlx",
        None,
        Some(ctx.predicted_peak_bytes),
        Some(ltx_min.minimum_bytes),
        Some(ltx_min.basis),
    );
    assert_eq!(
        sceneworks_core::admission::memory_decision_rung(&raw_settings).as_deref(),
        Some("staged_residency")
    );
    assert_eq!(
        raw_settings["memoryStrategy"]["minimumBytes"].as_u64(),
        Some(ltx_min.minimum_bytes)
    );
    assert_eq!(
        raw_settings["memoryStrategy"]["minimumBasis"].as_str(),
        Some(ltx_min.basis.as_key())
    );

    // 2. Wan 2.2 fail-open below minimum with an injected optimized anchor: runs without refusal,
    //    records active job memory context even with no contract, and resolves minimum for stamping.
    let mut wan_store = anchors.clone();
    let mut wan_anchor = wan_store
        .anchors
        .iter()
        .find(|a| a.geometry.frames > 1)
        .expect("video anchor template")
        .clone();
    wan_anchor.id = "wan_2_2:mlx:q4:base:base:ac2-wan:imc-01".to_owned();
    wan_anchor.model_quant_id = Some("wan_2_2:mlx:q4".to_owned());
    wan_anchor.model_id = "wan_2_2".to_owned();
    wan_anchor.model_family = "wan-video".to_owned();
    wan_anchor.route = "wan2_2_ti2v_5b".to_owned();
    wan_anchor.provider = "wan2_2_ti2v_5b".to_owned();
    wan_anchor.backend = sceneworks_core::memory_anchor::AnchorBackend::Mlx;
    wan_anchor.tier = "q4".to_owned();
    wan_anchor.transformer_variant = None;
    wan_anchor.decoder = None;
    wan_anchor.anchor_role = Some(sceneworks_core::memory_anchor::AnchorRole::Optimized);
    wan_anchor.mode = "text_to_video".to_owned();
    wan_anchor.overlay = None;
    wan_anchor.reference_count = 0;
    wan_anchor.underived_reason = None;
    wan_anchor.geometry = sceneworks_core::memory_anchor::AnchorGeometry {
        width: 832,
        height: 480,
        frames: 121,
        fps: None,
    };
    wan_anchor.phase_active_peak_bytes = sceneworks_core::memory_anchor::AnchorPhaseBytes {
        conditioning: 10 * GIB,
        denoise: 16 * GIB,
        decode: 12 * GIB,
    };
    wan_anchor.phase_allocator_envelope_bytes = Some(wan_anchor.phase_active_peak_bytes);
    wan_anchor.overall_allocator_envelope_bytes = 16 * GIB;
    wan_store.anchors.retain(|a| a.model_id != "wan_2_2");
    wan_store.regime_anchors.retain(|a| a.model_id != "wan_2_2");
    wan_store.anchors.push(wan_anchor);

    let wan_session = crate::memory_guard::MlxMemoryGuardSession::start(
        "job-ac2-wan",
        "mlx-worker-1",
        crate::memory_guard::JobMemoryContext::default(),
        std::sync::Arc::new(CriticalProbe(30 * GIB)),
        std::time::Duration::from_millis(5),
        None,
    );
    let wan_handle = wan_session.handle();
    for _ in 0..40 {
        if wan_handle.is_oom_triggered() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }

    let (wan_outcome, wan_min) =
        crate::memory_guard::with_active_memory_guard(Some(wan_handle), async move {
            with_injected_exceeded_bound_store(wan_store, || {
                let mut wan_req = inputs(121, None, 18 * GIB);
                wan_req.model_id = "wan_2_2";
                wan_req.model_family = "wan-video";
                wan_req.route = "wan2_2_ti2v_5b";
                wan_req.tier = MemoryNumericTier {
                    precision: gen_core::Precision::Bf16,
                    quant: Some(gen_core::Quant::Q4),
                    component_precision_floors: &[],
                };
                wan_req.transformer_variant = None;
                wan_req.decoder = None;
                wan_req.width = 832;
                wan_req.height = 480;
                wan_req.frames = 121;
                wan_req.runtime = Some(VideoRuntimeMemoryState {
                    budget: gen_core::MemoryBudget {
                        total_bytes: 16 * GIB - 1,
                        committed_bytes: 0,
                        reclaimable_bytes: 0,
                        reserved_headroom_bytes: 0,
                    },
                    cache_state: gen_core::MemoryCacheState::Cold,
                    load_policy: gen_core::OffloadPolicy::Resident,
                    provider_resident_bytes: 0,
                });
                let min = resolve_video_request_minimum(&wan_req).expect("Wan minimum resolves");
                let contractless = fixture_generator(None);
                let outcome = admit_video_generation(&contractless, wan_req);
                (outcome, min)
            })
        })
        .await;
    let (wan_oom, _) = wan_session.finish();
    let wan_oom = wan_oom.expect("Wan fail-open path must record active memory context");
    assert!(wan_outcome.refusal.is_none());
    assert_eq!(wan_oom.minimum_bytes, Some(16 * GIB));
    assert_eq!(wan_oom.budget_bytes, Some(16 * GIB - 1));
    assert_eq!(wan_min.minimum_bytes, 16 * GIB);
    assert_eq!(
        wan_min.basis,
        sceneworks_core::admission::EvidenceBasis::Measured
    );
}

#[test]
fn mma4_e10_mochi_and_svd_d4_admit_at_minimum_plus_one_and_preserve_legacy_rule_at_minus_one() {
    use sceneworks_core::admission::{
        BudgetDomain, ComputedMinimum, EvidenceBasis, MinimumJobKind, MinimumReserveRule,
    };

    // Anchor-backed Mochi minimum on MLX: even when Mochi's legacy on-disk formula
    // (20 GiB weights + ~60 GiB untiled decode + reserve) exceeds a 32 GiB Mac, D4 admits
    // whenever usable unified memory covers the minimum (minimum + 1 MiB) and delegates to
    // today's on-disk refusal rule at minimum - 1 MiB (E10).
    let reserve_bytes = crate::admission::budget::mlx_unified_reserve_bytes(32.0);
    let mochi_min = ComputedMinimum {
        job_kind: MinimumJobKind::Video,
        model_id: "mochi_1".to_owned(),
        tier: "q4".to_owned(),
        backend: "mlx".to_owned(),
        domain: BudgetDomain::UnifiedMemory,
        minimum_bytes: 32 * GIB - reserve_bytes,
        basis: EvidenceBasis::Measured,
        source_anchor_id: Some("mochi_1:mlx:q4:fixture".to_owned()),
        reserve_rule: MinimumReserveRule::BackendDefault,
        exact_replay_pinned: false,
        unpriced_overlay: false,

        optimized_strategy: MemoryStrategy::Resident,
        optimized_parameters: gen_core::MemoryStrategyParameters::default(),
    };
    let at_plus_one = crate::mlx_fit_gate::MlxMemoryBudget {
        total_gb: (32 * GIB + 1024 * 1024) as f64 / (GIB as f64),
    };
    let at_minus_one = crate::mlx_fit_gate::MlxMemoryBudget {
        total_gb: (32 * GIB - 1024 * 1024) as f64 / (GIB as f64),
    };
    assert!(
        crate::mlx_fit_gate::mochi_fit_error_with_minimum(
            "mochi_1",
            20 * GIB,
            151,
            848,
            480,
            Some(at_plus_one),
            Some(&mochi_min),
        )
        .is_none(),
        "D4: Mochi above anchor minimum must admit without refusal"
    );
    assert!(
        crate::mlx_fit_gate::mochi_fit_error_with_minimum(
            "mochi_1",
            20 * GIB,
            151,
            848,
            480,
            Some(at_minus_one),
            Some(&mochi_min),
        )
        .is_some(),
        "E10: Mochi below minimum must delegate to today's on-disk refusal rule"
    );

    // Candle D4 boundary helper: anchor-backed minimum supersedes at minimum + 1 and delegates at
    // minimum - 1; a pre-campaign `Floor` (SVD 18 GiB) never suppresses over-envelope checks.
    let candle_min = ComputedMinimum {
        job_kind: MinimumJobKind::Video,
        model_id: "svd".to_owned(),
        tier: "fp16".to_owned(),
        backend: "candle".to_owned(),
        domain: BudgetDomain::DeviceVram,
        minimum_bytes: 16 * GIB,
        basis: EvidenceBasis::Measured,
        source_anchor_id: Some("svd:candle:fp16:fixture".to_owned()),
        reserve_rule: MinimumReserveRule::BackendDefault,
        exact_replay_pinned: false,
        unpriced_overlay: false,

        optimized_strategy: MemoryStrategy::Resident,
        optimized_parameters: gen_core::MemoryStrategyParameters::default(),
    };
    // Dedicated VRAM reserve is 2 GiB, so 18 GiB free -> 16 GiB usable.
    assert!(crate::admission::video::video_minimum_covers_candle_budget(
        Some(&candle_min),
        Some(crate::fit_gate::VramBudget {
            free_gb: 18.0 + 1e-4,
            total_gb: 24.0,
        }),
    ));
    assert!(
        !crate::admission::video::video_minimum_covers_candle_budget(
            Some(&candle_min),
            Some(crate::fit_gate::VramBudget {
                free_gb: 18.0 - 1e-4,
                total_gb: 24.0,
            }),
        )
    );
    let mut svd_floor = candle_min.clone();
    svd_floor.basis = EvidenceBasis::Floor;
    assert!(
        !crate::admission::video::video_minimum_covers_candle_budget(
            Some(&svd_floor),
            Some(crate::fit_gate::VramBudget {
                free_gb: 30.0,
                total_gb: 32.0,
            }),
        ),
        "SVD pre-campaign Floor must never suppress over-envelope 32 GiB card validation"
    );

    // Exact-replay-pinned requests must never trigger D4 refusal suppression in either pre-load
    // helper (`E5`), even when live budget comfortably exceeds `minimum_bytes`.
    let mut candle_pinned = candle_min;
    candle_pinned.exact_replay_pinned = true;
    assert!(
        !crate::admission::video::video_minimum_covers_candle_budget(
            Some(&candle_pinned),
            Some(crate::fit_gate::VramBudget {
                free_gb: 30.0,
                total_gb: 32.0,
            }),
        ),
        "replay-pinned Candle request must not engage D4 refusal suppression"
    );
    let mut mlx_pinned = mochi_min;
    mlx_pinned.exact_replay_pinned = true;
    assert!(
        !crate::admission::video::video_minimum_covers_mlx_budget(
            Some(&mlx_pinned),
            Some(crate::mlx_fit_gate::MlxMemoryBudget { total_gb: 128.0 }),
        ),
        "replay-pinned MLX request must not engage D4 refusal suppression"
    );
}

#[test]
fn mma4_run_phase_warning_and_below_minimum_admitted_composition_switch() {
    use sceneworks_core::admission::{EvidenceBasis, MemoryWarningPhase};

    // Build an injected optimized anchor for ltx_2_3 MLX q8 whose minimum (48 GiB) exceeds a
    // 32 GiB host budget, while the ladder's own resident floor (14 GiB weights + 2 GiB headroom)
    // admits `Resident`. Below the minimum, post-load admission MUST switch to the optimized
    // composition and emit a Run-phase `MemoryWarning`.
    let anchors =
        sceneworks_core::memory_anchor::packaged_memory_anchors().expect("packaged anchors");
    let mut store = anchors.clone();
    let template = store
        .anchors
        .iter()
        .find(|a| a.geometry.frames > 1)
        .expect("video anchor template")
        .clone();
    let mut high_min_anchor = template;
    high_min_anchor.id = "ltx_2_3:mlx:q8:base:base:run-warning-fixture:imc-01".to_owned();
    high_min_anchor.model_quant_id = Some("ltx_2_3:mlx:q8".to_owned());
    high_min_anchor.model_id = "ltx_2_3".to_owned();
    high_min_anchor.model_family = "ltx-video".to_owned();
    high_min_anchor.route = "ltx_2_3".to_owned();
    high_min_anchor.provider = "ltx_2_3".to_owned();
    high_min_anchor.backend = sceneworks_core::memory_anchor::AnchorBackend::Mlx;
    high_min_anchor.tier = "q8".to_owned();
    high_min_anchor.transformer_variant = None;
    high_min_anchor.decoder = None;
    high_min_anchor.anchor_role = Some(sceneworks_core::memory_anchor::AnchorRole::Optimized);
    high_min_anchor.mode = "text_to_video".to_owned();
    high_min_anchor.overlay = None;
    high_min_anchor.reference_count = 0;
    high_min_anchor.underived_reason = None;
    high_min_anchor.geometry = sceneworks_core::memory_anchor::AnchorGeometry {
        width: 1280,
        height: 704,
        frames: 241,
        fps: None,
    };
    high_min_anchor.phase_active_peak_bytes = sceneworks_core::memory_anchor::AnchorPhaseBytes {
        conditioning: 80 * GIB,
        denoise: 160 * GIB,
        decode: 100 * GIB,
    };
    high_min_anchor.phase_allocator_envelope_bytes = Some(high_min_anchor.phase_active_peak_bytes);
    high_min_anchor.overall_allocator_envelope_bytes = 160 * GIB;
    store.anchors.retain(|a| a.model_id != "ltx_2_3");
    store.regime_anchors.retain(|a| a.model_id != "ltx_2_3");
    store.anchors.push(high_min_anchor);

    // Same contract + request shape as `a_selected_resident_rung_leaves_the_request_byte_identical`,
    // which admits `Resident` at 128 GiB on the real ladder, while our injected store declares a
    // 160 GiB measured minimum -> exercises the `VideoAdmission::Admitted` below-minimum switch!
    let contract = fixture_contract(
        20,
        4,
        &[
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
        ],
    );
    let generator = fixture_generator(Some(contract));

    with_injected_exceeded_bound_store(store, || {
        let req = inputs(241, budget(128.0), 18 * GIB);
        let expected_min = resolve_video_request_minimum(&req)
            .expect("minimum resolves from injected optimized anchor");
        assert_eq!(expected_min.minimum_bytes, 160 * GIB);
        assert_eq!(expected_min.basis, EvidenceBasis::Measured);

        // Ladder admits Resident at 128 GiB, which is less optimized than BoundedDecode while
        // 128 GiB < 160 GiB minimum -> switches to BoundedDecode and emits a Run-phase warning.
        let outcome = admit_video_generation_with_curves(&generator, req, None);
        assert!(outcome.refusal.is_none(), "{:?}", outcome.refusal);
        let ctx = outcome.context.expect("admitted context");
        assert_eq!(
            ctx.selection.strategy,
            MemoryStrategy::BoundedDecode,
            "below-minimum VideoAdmission::Admitted must switch to the optimized composition"
        );
        let warning = outcome
            .memory_warning
            .expect("post-load budget < minimum must populate Run-phase MemoryWarning");
        assert_eq!(warning.phase, MemoryWarningPhase::Run);
        assert_eq!(warning.minimum_bytes, 160 * GIB);
        assert_eq!(warning.budget_bytes, 128 * GIB);
        assert_eq!(warning.basis, EvidenceBasis::Measured);

        // When post-load budget covers the minimum (160 GiB), no warning is emitted and Resident
        // is preserved.
        let ok_req = inputs(241, budget(160.0), 18 * GIB);
        let ok_outcome = admit_video_generation_with_curves(&generator, ok_req, None);
        assert!(ok_outcome.refusal.is_none());
        assert!(ok_outcome.memory_warning.is_none());
        assert_eq!(
            ok_outcome
                .context
                .expect("resident context")
                .selection
                .strategy,
            MemoryStrategy::Resident
        );
    });
}

#[test]
fn mma4_fail_open_above_minimum_native_cuda_fail_closed_and_window_scope_tie_breaker() {
    use gen_core::TransformerComponent::{Both, Dit, TextEncoder};

    // 1. `optimized_video_selection` tie-breaker prefers widest streaming scope (`Both`) over
    //    narrower scopes (`TextEncoder`, `Dit`) when window sizes tie.
    let mut multi_scope = native_quant_window_contract();
    for cap in &mut multi_scope.strategies {
        if cap.strategy == MemoryStrategy::BoundedTransformerResidency {
            cap.support = MemoryStrategySupport::Implemented;
            cap.parameters.transformer_window_components = vec![Dit, TextEncoder, Both];
        }
    }
    let best = optimized_video_selection(&multi_scope, tier()).expect("optimized selection");
    assert_eq!(best.strategy, MemoryStrategy::BoundedTransformerResidency);
    assert_eq!(
        best.parameters.window_component(),
        Both,
        "optimized_video_selection must break ties toward the widest streaming scope (Both)"
    );

    // 2. Non-`native_cuda` fail-open path above minimum but below resident weights + headroom
    //    (e.g. cross-mode `ltx_2_5` `image_to_video` whose minimum is 18 GiB while resident
    //    weights + headroom is 30 GiB on a 24 GiB host) engages the optimized composition with NO
    //    Run-phase warning.
    let mut ltx25_i2v = inputs(145, None, 10 * GIB);
    ltx25_i2v.model_id = "ltx_2_5";
    ltx25_i2v.route = "ltx_2_5_distilled";
    ltx25_i2v.mode = "image_to_video";
    ltx25_i2v.reference_count = 1;
    ltx25_i2v.reference_shape = "image";
    ltx25_i2v.tier = MemoryNumericTier {
        precision: gen_core::Precision::Bf16,
        quant: None,
        component_precision_floors: &[],
    };
    ltx25_i2v.transformer_variant = Some(Ltx25TransformerVariant::Distilled);
    ltx25_i2v.decoder = Some(Ltx25Decoder::Conv);
    ltx25_i2v.width = 768;
    ltx25_i2v.height = 512;
    ltx25_i2v.frames = 145;
    let ltx25_min = resolve_video_request_minimum(&ltx25_i2v)
        .expect("ltx_2_5 cross-mode I2V derives minimum from packaged bf16 optimized anchor");
    // Resident weights = 60 GiB + 10 GiB headroom = 70 GiB, budget = min + 1 GiB (< 70 GiB).
    let resident_gb = (ltx25_min.minimum_bytes / GIB).max(20) + 30;
    let ltx25_gen = fixture_generator(Some(fixture_contract(
        resident_gb,
        4,
        &[
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
        ],
    )));
    ltx25_i2v.runtime = Some(VideoRuntimeMemoryState {
        budget: gen_core::MemoryBudget {
            total_bytes: ltx25_min.minimum_bytes + GIB,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        cache_state: gen_core::MemoryCacheState::Cold,
        load_policy: gen_core::OffloadPolicy::Resident,
        provider_resident_bytes: 0,
    });
    assert!(
        !packaged_video_evidence_covers_request(&ltx25_gen, &ltx25_i2v),
        "cross-mode ltx_2_5 I2V must enter the fail-open branch"
    );
    let i2v_outcome = admit_video_generation(&ltx25_gen, ltx25_i2v);
    assert!(i2v_outcome.refusal.is_none());
    assert!(
        i2v_outcome.memory_warning.is_none(),
        "budget >= minimum must not emit a Run-phase warning"
    );
    assert_eq!(
        i2v_outcome
            .context
            .expect("fail-open above minimum but below resident must select optimized composition")
            .selection
            .strategy,
        MemoryStrategy::BoundedDecode
    );

    // 3. Below-minimum fail-closed H3 `native_cuda` must NEVER bypass `VideoFailClosed` refusal
    //    on fail-open or NotRouted/Undecidable paths.
    let mut h3_store = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .expect("packaged anchors")
        .clone();
    let mut h3_anchor = h3_store
        .anchors
        .iter()
        .find(|a| a.geometry.frames > 1)
        .expect("video anchor template")
        .clone();
    h3_anchor.id = "minimax_h3:candle:q4:base:base:h3-cuda-fail-closed:imc-01".to_owned();
    h3_anchor.model_quant_id = Some("minimax_h3:candle:q4".to_owned());
    h3_anchor.model_id = "minimax_h3".to_owned();
    h3_anchor.model_family = "minimax_h3".to_owned();
    h3_anchor.route = "minimax_h3".to_owned();
    h3_anchor.provider = "minimax_h3".to_owned();
    h3_anchor.backend = sceneworks_core::memory_anchor::AnchorBackend::Candle;
    h3_anchor.tier = "q4".to_owned();
    h3_anchor.transformer_variant = None;
    h3_anchor.decoder = None;
    h3_anchor.anchor_role = Some(sceneworks_core::memory_anchor::AnchorRole::Optimized);
    h3_anchor.mode = "text_to_video".to_owned();
    h3_anchor.overlay = None;
    h3_anchor.reference_count = 0;
    h3_anchor.underived_reason = None;
    h3_anchor.geometry = sceneworks_core::memory_anchor::AnchorGeometry {
        width: 1344,
        height: 768,
        frames: 124,
        fps: None,
    };
    h3_anchor.phase_active_peak_bytes = sceneworks_core::memory_anchor::AnchorPhaseBytes {
        conditioning: 14 * GIB,
        denoise: 22 * GIB,
        decode: 16 * GIB,
    };
    h3_anchor.phase_allocator_envelope_bytes = Some(h3_anchor.phase_active_peak_bytes);
    h3_anchor.overall_allocator_envelope_bytes = 22 * GIB;
    h3_store.anchors.retain(|a| a.model_id != "minimax_h3");
    h3_store
        .regime_anchors
        .retain(|a| a.model_id != "minimax_h3");
    h3_store.anchors.push(h3_anchor);

    let mut cuda_contract = native_quant_window_contract();
    cuda_contract.backend = gen_core::MemoryBackendRealization::CandleCuda {
        device_residency: true,
        host_backed_weights: false,
        host_to_device_block_materialization: true,
        block_materialization: gen_core::MemoryWindowMaterialization::DeviceFormatTransfer,
    };
    let cuda_gen = fixture_generator(Some(cuda_contract));

    with_injected_exceeded_bound_store(h3_store, || {
        let mut h3_req = inputs(124, None, 2 * GIB);
        h3_req.model_id = "minimax_h3";
        h3_req.model_family = "minimax_h3";
        h3_req.route = "minimax_h3";
        h3_req.mode = "text_to_video";
        h3_req.lane = VideoLane::Candle;
        h3_req.tier = MemoryNumericTier {
            precision: gen_core::Precision::Bf16,
            quant: Some(gen_core::Quant::Q4),
            component_precision_floors: &[],
        };
        h3_req.transformer_variant = None;
        h3_req.decoder = None;
        h3_req.width = 1344;
        h3_req.height = 768;
        h3_req.frames = 124;
        h3_req.runtime = Some(VideoRuntimeMemoryState {
            budget: gen_core::MemoryBudget {
                total_bytes: 16 * GIB,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            cache_state: gen_core::MemoryCacheState::Cold,
            load_policy: gen_core::OffloadPolicy::Sequential,
            provider_resident_bytes: 0,
        });
        assert!(resolve_video_request_minimum(&h3_req).is_some());
        let err = admit_video_generation_with_veda(&cuda_gen, h3_req, None, 2 * GIB)
            .expect_err("below-minimum native_cuda H3 must fail closed via VideoFailClosed");
        assert!(
            err.to_string().contains("H3 CUDA admission"),
            "expected H3 CUDA fail-closed refusal, got: {err}"
        );
    });
}

#[test]
fn mma4_exact_replay_pinned_video_request_keeps_todays_refusal_and_composition() {
    let anchors =
        sceneworks_core::memory_anchor::packaged_memory_anchors().expect("packaged anchors");
    let opt = anchors
        .optimized_anchor_for(&sceneworks_core::memory_anchor::ModelQuantKey::video(
            "ltx_2_5",
            sceneworks_core::memory_anchor::AnchorBackend::Mlx,
            "bf16",
            Some(Ltx25TransformerVariant::Distilled),
            Some(Ltx25Decoder::Conv),
        ))
        .expect("packaged ltx_2_5 MLX bf16 optimized anchor");
    let min_bytes = opt.measured_peak_bytes();

    // 1. Replay-pinned request at minimum + 1 must NOT engage D4 refusal suppression when the
    //    ladder refuses.
    let mut contract = with_load_shape(
        ltx25_fixture_contract(&[
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ]),
        LoadShape::DeferredMaterialization,
    );
    contract.asset_facts.base_bytes = 60 * GIB;
    contract.asset_facts.conditioning_bytes = 4 * GIB;
    contract.asset_facts.transformer_bytes = 56 * GIB;
    let generator = fixture_generator(Some(contract));
    let mut req = inputs(opt.geometry.frames, None, 18 * GIB);
    req.model_id = "ltx_2_5";
    req.model_family = "ltx-video";
    req.route = "ltx_2_5";
    req.mode = "text_to_video";
    req.tier = MemoryNumericTier {
        precision: gen_core::Precision::Bf16,
        quant: None,
        component_precision_floors: &[],
    };
    req.transformer_variant = Some(Ltx25TransformerVariant::Distilled);
    req.decoder = Some(Ltx25Decoder::Conv);
    req.width = opt.geometry.width;
    req.height = opt.geometry.height;
    req.frames = opt.geometry.frames;
    req.exact_replay_pinned = true;
    req.runtime = Some(VideoRuntimeMemoryState {
        budget: gen_core::MemoryBudget {
            total_bytes: min_bytes + 1,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        cache_state: gen_core::MemoryCacheState::Cold,
        load_policy: gen_core::OffloadPolicy::Resident,
        provider_resident_bytes: 0,
    });
    assert!(
        packaged_video_evidence_covers_request(&generator, &req),
        "fixture must exercise the real ladder refusal path"
    );
    let refused = admit_video_generation(&generator, req);
    assert!(
        refused.refusal.is_some(),
        "replay-pinned request must keep today's ladder refusal instead of D4 override"
    );

    // 2. Replay-pinned fail-open request below minimum must NOT switch composition (keeps default
    //    memory: None / context: None), while still surfacing the Run-phase warning.
    let mut fail_open_req = inputs(145, None, 10 * GIB);
    fail_open_req.model_id = "ltx_2_5";
    fail_open_req.model_family = "ltx-video";
    fail_open_req.route = "ltx_2_5_distilled";
    fail_open_req.mode = "image_to_video";
    fail_open_req.reference_count = 1;
    fail_open_req.reference_shape = "image";
    fail_open_req.tier = MemoryNumericTier {
        precision: gen_core::Precision::Bf16,
        quant: None,
        component_precision_floors: &[],
    };
    fail_open_req.transformer_variant = Some(Ltx25TransformerVariant::Distilled);
    fail_open_req.decoder = Some(Ltx25Decoder::Conv);
    fail_open_req.width = 768;
    fail_open_req.height = 512;
    fail_open_req.frames = 145;
    fail_open_req.exact_replay_pinned = true;
    let i2v_min = resolve_video_request_minimum(&fail_open_req).expect("i2v minimum");
    fail_open_req.runtime = Some(VideoRuntimeMemoryState {
        budget: gen_core::MemoryBudget {
            total_bytes: i2v_min.minimum_bytes - 1,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        cache_state: gen_core::MemoryCacheState::Cold,
        load_policy: gen_core::OffloadPolicy::Resident,
        provider_resident_bytes: 0,
    });
    let pinned_fail_open = admit_video_generation(&generator, fail_open_req);
    assert!(pinned_fail_open.refusal.is_none());
    assert!(
        pinned_fail_open.memory.is_none() && pinned_fail_open.context.is_none(),
        "replay-pinned fail-open request must not switch composition"
    );
    assert_eq!(
        pinned_fail_open.memory_warning.as_ref().map(|w| w.phase),
        Some(sceneworks_core::admission::MemoryWarningPhase::Run)
    );
}

#[test]
fn mma4_post_load_minimum_aligns_overlay_bytes_and_external_wan_checkpoint_with_pre_guard() {
    use sceneworks_core::admission::{MinimumLookupContext, MinimumProvider, VideoMinimumProvider};
    use sceneworks_core::contracts::JobType;

    let mut store = sceneworks_core::memory_anchor::packaged_memory_anchors()
        .expect("packaged anchors")
        .clone();
    let mut wan_anchor = store
        .anchors
        .iter()
        .find(|a| a.geometry.frames > 1)
        .expect("video anchor template")
        .clone();
    wan_anchor.id = "wan_2_2_t2v_14b:candle:q8:base:base:external-align:imc-01".to_owned();
    wan_anchor.model_quant_id = Some("wan_2_2_t2v_14b:candle:q8".to_owned());
    wan_anchor.model_id = "wan_2_2_t2v_14b".to_owned();
    wan_anchor.model_family = "wan-video".to_owned();
    wan_anchor.route = "wan2_2_t2v_14b".to_owned();
    wan_anchor.provider = "wan2_2_t2v_14b".to_owned();
    wan_anchor.backend = sceneworks_core::memory_anchor::AnchorBackend::Candle;
    wan_anchor.tier = "q8".to_owned();
    wan_anchor.transformer_variant = None;
    wan_anchor.decoder = None;
    wan_anchor.anchor_role = Some(sceneworks_core::memory_anchor::AnchorRole::Optimized);
    wan_anchor.mode = "text_to_video".to_owned();
    wan_anchor.overlay = None;
    wan_anchor.reference_count = 0;
    wan_anchor.underived_reason = None;
    wan_anchor.geometry = sceneworks_core::memory_anchor::AnchorGeometry {
        width: 1280,
        height: 720,
        frames: 81,
        fps: None,
    };
    wan_anchor.component_bytes = Some(sceneworks_core::memory_anchor::ComponentBytes {
        conditioning: 4_000_000_000,
        transformer: 10_000_000_000,
        decoder: 1_000_000_000,
    });
    wan_anchor.phase_active_peak_bytes = sceneworks_core::memory_anchor::AnchorPhaseBytes {
        conditioning: 10 * GIB,
        denoise: 24 * GIB,
        decode: 14 * GIB,
    };
    wan_anchor.phase_allocator_envelope_bytes = Some(wan_anchor.phase_active_peak_bytes);
    wan_anchor.overall_allocator_envelope_bytes = 24 * GIB;
    store.anchors.push(wan_anchor);

    let lora_bytes = 512_000_000u64;
    let payload = serde_json::json!({
        "model": "external_base_wan_custom",
        "mode": "text_to_video",
        "width": 1280,
        "height": 720,
        "frames": 81,
        "variant": "q8",
        "loras": [{ "id": "style_lora", "sizeBytes": lora_bytes }],
        "modelManifestEntry": {
            "id": "external_base_wan_custom",
            "family": "wan-video",
            "sizeBytes": 17_000_000_000u64
        }
    })
    .as_object()
    .cloned()
    .unwrap();
    let manifest_entry = payload["modelManifestEntry"].as_object().cloned().unwrap();

    let pre_guard_min = VideoMinimumProvider
        .compute_minimum(&MinimumLookupContext::new(
            &JobType::VideoGenerate,
            &payload,
            "candle",
            Some(&store),
        ))
        .and_then(|res| res.resolved().cloned())
        .expect("pre-guard external Wan + LoRA minimum");

    with_injected_exceeded_bound_store(store, || {
        let mut post_req = inputs(81, None, 2 * GIB);
        post_req.model_id = "external_base_wan_custom";
        post_req.model_family = "wan-video";
        post_req.route = "wan2_2_t2v_14b";
        post_req.mode = "text_to_video";
        post_req.lane = VideoLane::Candle;
        post_req.tier = MemoryNumericTier {
            precision: gen_core::Precision::Bf16,
            quant: Some(gen_core::Quant::Q8),
            component_precision_floors: &[],
        };
        post_req.transformer_variant = None;
        post_req.decoder = None;
        post_req.width = 1280;
        post_req.height = 720;
        post_req.frames = 81;
        post_req.overlay_bytes =
            sceneworks_core::admission::extract_payload_overlay_bytes(&payload);
        post_req.manifest_entry = Some(&manifest_entry);

        let post_load_min =
            resolve_video_request_minimum(&post_req).expect("post-load external Wan + LoRA min");
        assert_eq!(
            post_load_min.minimum_bytes, pre_guard_min.minimum_bytes,
            "post-load minimum must match pre-guard minimum for external Wan + LoRA overlays"
        );
        assert_eq!(post_load_min.basis, pre_guard_min.basis);
    });
}

mod carrier_contracts;
