use super::*;

// ------------------------------------------------------------------------------------------
// Measured lower bounds, capture side (sc-22738, epic 22723)
// ------------------------------------------------------------------------------------------

/// The digest the test declarations carry for `scail2_14b:mlx` — the bound below is CURRENT when
/// its own key equals this and STALE otherwise.
const DECLARED: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
/// A key no declaration carries: the closure moved under a pin bump.
const MOVED: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";

/// Loader-closure declarations naming exactly the lanes given, each at the stated digest — the
/// currency half of the comparison, stated rather than read from the packaged file so a test
/// can say "current" and "stale" outright.
fn closures_declaring(
    lanes: &[(&str, &str)],
) -> sceneworks_core::memory_anchor::AnchorLoaderClosures {
    use sceneworks_core::memory_anchor as anchor;
    anchor::AnchorLoaderClosures {
        comment: String::new(),
        digest_version: anchor::ANCHOR_LOADER_CLOSURE_VERSION.to_owned(),
        inference_revision: "0".repeat(40),
        models: lanes
            .iter()
            .map(|(lane, digest)| {
                (
                    (*lane).to_owned(),
                    anchor::AnchorLoaderClosure {
                        engine_id: None,
                        entry_points: vec!["crates/x/src/lib.rs".to_owned()],
                        digest: (*digest).to_owned(),
                        closure_file_count: 1,
                        closure_files: vec!["crates/x/src/lib.rs".to_owned()],
                    },
                )
            })
            .collect(),
    }
}

/// Declarations under which the synthetic bound below is CURRENT.
fn current_closures() -> sceneworks_core::memory_anchor::AnchorLoaderClosures {
    closures_declaring(&[("scail2_14b:mlx", DECLARED)])
}

/// One synthetic SCAIL-2 stop at `frames`, keyed at `digest`, observed at `footprint` bytes.
fn synthetic_bound(
    id: &str,
    frames: u32,
    footprint: u64,
    digest: &str,
) -> sceneworks_core::memory_anchor::ExceededBound {
    use sceneworks_core::memory_anchor as anchor;
    anchor::ExceededBound {
        id: id.to_owned(),
        model_id: "scail2_14b".to_owned(),
        model_family: "scail2".to_owned(),
        route: "scail2_14b".to_owned(),
        provider: "scail2_14b".to_owned(),
        backend: anchor::AnchorBackend::Mlx,
        tier: "bf16".to_owned(),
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
            frames,
            fps: None,
        },
        observed_footprint_bytes: footprint,
        ceiling_bytes: 94_822_600_832,
        host_memory_bytes: 137_438_953_472,
        reason: format!("physical_footprint_at_or_above_94822600832:observed_{footprint}"),
        source: anchor::AnchorSource {
            path: "docs/calibration/fixture/scail2-bf16-mlx-exceeded-evidence.json".to_owned(),
            sha256: "0".repeat(64),
            record_id: "exc-0".to_owned(),
            calibration_fingerprint: "fp".to_owned(),
            loader_closure_digest: digest.to_owned(),
            currency_attestation: None,
        },
    }
}

fn store_of(
    bounds: Vec<sceneworks_core::memory_anchor::ExceededBound>,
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
        exceeded_bounds: bounds,
    }
}

/// A store carrying the synthetic stop, keyed CURRENT against [`current_closures`]: the
/// currency comparison the lookup makes is the real one, over stated declarations.
fn synthetic_bound_store() -> sceneworks_core::memory_anchor::MemoryAnchorStore {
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
            id: "exceeded:scail2_14b:mlx:bf16:base:base:fp:exc-0".to_owned(),
            model_id: "scail2_14b".to_owned(),
            model_family: "scail2".to_owned(),
            route: "scail2_14b".to_owned(),
            provider: "scail2_14b".to_owned(),
            backend: anchor::AnchorBackend::Mlx,
            tier: "bf16".to_owned(),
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
            observed_footprint_bytes: 97_147_294_328,
            ceiling_bytes: 94_822_600_832,
            host_memory_bytes: 137_438_953_472,
            reason: "physical_footprint_at_or_above_94822600832:observed_97147294328".to_owned(),
            source: anchor::AnchorSource {
                path: "docs/calibration/fixture/scail2-bf16-mlx-exceeded-evidence.json".to_owned(),
                sha256: "0".repeat(64),
                record_id: "exc-0".to_owned(),
                calibration_fingerprint: "fp".to_owned(),
                // CURRENT under `current_closures()` (sc-22738): the tooling seam refuses only
                // a current bound, so the store is keyed to the declaration on purpose.
                // Production binds regardless of currency; this mirror does not.
                loader_closure_digest: DECLARED.to_owned(),
                currency_attestation: None,
            },
        }],
    }
}

fn synthetic_capture_request(tier: &str, frames: u64, memory_bytes: u64) -> Value {
    json!({
        "action": "run",
        "hardware": { "probe": "test", "memoryBytes": memory_bytes },
        "planned": {
            "backend": "mlx",
            "loadShape": "eager_materialization",
            "target": {
                "provider": "scail2_14b",
                "modelId": "scail2_14b",
                "tier": tier,
                "mode": "text_to_video",
                "overlay": "none",
                "geometry": { "width": 848, "height": 480, "batch": 1, "frames": frames },
            },
        },
    })
}

/// sc-22738: the capture side refuses the render production refuses. The original stop (on the
/// since-retired Bernini route, SW-7541) spent 72 minutes reaching a footprint this host could not
/// carry and was killed; with a stop on file, the next campaign is told so in milliseconds instead
/// of repeating it. The fixture is synthetic and keyed to a retained route.
#[test]
fn a_bounded_capture_is_refused_before_the_load_on_a_host_that_cannot_carry_it() {
    let store = synthetic_bound_store();
    let refusal = exceeded_bound_capture_refusal_in(
        &store,
        &current_closures(),
        &synthetic_capture_request("bf16", 49, 137_438_953_472),
    )
    .expect("the predicate reads the request")
    .expect("the same 128 GiB Mac that could not finish this render must not be given it again");
    assert!(
        refusal.contains("CURRENT measured lower bound"),
        "{refusal}"
    );
    assert!(
        refusal.contains("97147294328"),
        "it states the footprint: {refusal}"
    );
    assert!(refusal.contains("Refusing before the load"), "{refusal}");
    // The message states the SAME contract the runner states: current ⇒ exceeded_current and
    // never scheduled; stale ⇒ runnable and re-measured; production refuses either way.
    assert!(refusal.contains("exceeded_current"), "{refusal}");
    assert!(refusal.contains("the bound stales"), "{refusal}");
    assert!(refusal.contains("runtime never demotes"), "{refusal}");
}

/// sc-22738: a STALE bound refuses nothing at this seam. The bound was measured under a loader
/// closure the pin no longer loads, so the only way to learn whether the cell still cannot
/// complete is to run it — under the watchdog — and let the outcome supersede the bound. Before
/// this conjunct the seam refused on `refuses_host` alone: the runner listed the cell runnable,
/// the adapter exited 1, the runner logged `capture_failed`, and no engine fix could ever lift a
/// bound (originally seen on a since-retired Bernini still lane at e16c6a55e). MUTATION: drop the
/// currency conjunct from the lookup (consult `store` instead of the current-only view) and this
/// test reds.
#[test]
fn a_stale_bound_does_not_refuse_the_capture() {
    let request = synthetic_capture_request("bf16", 49, 137_438_953_472);
    let stale = store_of(vec![synthetic_bound(
        "exc-stale",
        49,
        97_147_294_328,
        MOVED,
    )]);
    assert_eq!(
        exceeded_bound_capture_refusal_in(&stale, &current_closures(), &request)
            .expect("the predicate reads it"),
        None,
        "a bound whose loader closure moved must be re-measured, not refused",
    );
    // The SAME bound, keyed to the declaration, refuses — so the only thing that flipped the
    // answer is currency.
    let current = store_of(vec![synthetic_bound(
        "exc-current",
        49,
        97_147_294_328,
        DECLARED,
    )]);
    assert!(
        exceeded_bound_capture_refusal_in(&current, &current_closures(), &request)
            .expect("the predicate reads it")
            .is_some(),
        "the identical bound under the declared closure refuses",
    );
}

/// A lane the declarations no longer name is NOT current — the runner's `readExceededBounds`
/// reads `declared !== undefined && declared === digest`, and the mirror must not read a missing
/// declaration as a match.
#[test]
fn a_bound_on_an_undeclared_lane_is_stale_not_current() {
    let request = synthetic_capture_request("bf16", 49, 137_438_953_472);
    let store = synthetic_bound_store();
    assert_eq!(
        exceeded_bound_capture_refusal_in(
            &store,
            &closures_declaring(&[("scail2_14b:candle", DECLARED)]),
            &request
        )
        .expect("the predicate reads it"),
        None,
        "the mlx bound is undeclared under a candle-only declaration set",
    );
    assert_eq!(
        exceeded_bound_capture_refusal_in(&store, &closures_declaring(&[]), &request)
            .expect("the predicate reads it"),
        None,
    );
}

/// Currency is applied BEFORE the binding lookup. `binding_exceeded_bound` returns the LARGEST
/// covering footprint; if currency were graded on that one alone, a stale wider stop would
/// shadow a current narrower one and the seam would refuse nothing while the runner classified
/// the cell `exceeded_current`. MUTATION: grade currency after the lookup and this reds.
#[test]
fn a_stale_wider_bound_does_not_shadow_a_current_narrower_one() {
    let request = synthetic_capture_request("bf16", 49, 137_438_953_472);
    let store = store_of(vec![
        // Stale, at the request's own geometry, the larger footprint: the lookup's favourite.
        synthetic_bound("exc-stale-wide", 49, 97_147_294_328, MOVED),
        // Current, measured at 25 frames (covers 49), smaller footprint — still refuses this
        // 128 GiB host outright on `refuses_host`'s first disjunct.
        synthetic_bound("exc-current-narrow", 25, 90_000_000_000, DECLARED),
    ]);
    let refusal = exceeded_bound_capture_refusal_in(&store, &current_closures(), &request)
        .expect("the predicate reads it")
        .expect("the current bound binds and refuses");
    assert!(
        refusal.contains("exc-current-narrow"),
        "the refusal names the CURRENT bound, not the stale one: {refusal}"
    );
    assert!(!refusal.contains("exc-stale-wide"), "{refusal}");
}

#[test]
fn a_resident_bound_never_refuses_the_optimized_calibration_composition() {
    use sceneworks_core::{memory_anchor as anchor, memory_calibration::AnchorRegime};

    let mut optimized_request = synthetic_capture_request("bf16", 49, 137_438_953_472);
    optimized_request["planned"]["target"]["anchorRegime"] = json!("optimized");
    optimized_request["planned"]["loadShape"] = json!("deferred_materialization");
    assert_eq!(
        exceeded_bound_capture_refusal_in(
            &synthetic_bound_store(),
            &current_closures(),
            &optimized_request,
        )
        .unwrap(),
        None,
        "a resident stop does not price the optimized composition",
    );

    let resident = synthetic_bound("resident", 49, 97_147_294_328, DECLARED);
    let mut optimized = synthetic_bound("optimized", 49, 95_000_000_000, DECLARED);
    optimized.regime = Some(AnchorRegime::Optimized);
    optimized.load_shape = anchor::AnchorLoadShape::DeferredMaterialization;
    let store = store_of(vec![resident, optimized]);
    let refusal =
        exceeded_bound_capture_refusal_in(&store, &current_closures(), &optimized_request)
            .unwrap()
            .expect("a current stop on the optimized composition does bind that composition");
    assert!(
        refusal.contains("optimized recorded 95000000000"),
        "{refusal}"
    );
}

#[test]
fn retained_stop_must_match_the_exact_planned_case() {
    let mut bound = synthetic_bound("flux2-resident", 1, 95_362_071_776, DECLARED);
    bound.model_id = "flux2_dev".to_owned();
    bound.provider = "flux2_dev".to_owned();
    bound.route = "flux2_dev".to_owned();
    bound.mode = "text_to_image".to_owned();
    bound.geometry.width = 512;
    bound.geometry.height = 512;
    bound.source.path =
        "docs/calibration/sw-7549-mlx/flux2-dev-bf16-mlx-exceeded-evidence.json".to_owned();
    bound.source.record_id = "exc-74c798d2728a7d84de65".to_owned();
    bound.source.calibration_fingerprint = "sc-18218-flux2-dev-t2i-resident-evidence-v1".to_owned();
    let closures = closures_declaring(&[("flux2_dev:mlx", DECLARED)]);
    let store = store_of(vec![bound]);
    let mut request = json!({
        "action": "run",
        "hardware": { "memoryBytes": 137_438_953_472_u64 },
        "planned": {
            "backend": "mlx",
            "loadShape": "eager_materialization",
            "calibrationFingerprint": "sc-18218-flux2-dev-t2i-resident-evidence-v1",
            "logicalCaseId": "implan-b030398ebde9a6e24dd2",
            "target": {
                "provider": "flux2_dev", "modelId": "flux2_dev", "tier": "bf16",
                "mode": "text_to_image", "overlay": "none",
                "geometry": { "width": 512, "height": 512, "batch": 1, "frames": 1 },
            },
        },
    });
    assert!(
        exceeded_bound_capture_refusal_in(&store, &closures, &request)
            .unwrap()
            .is_some()
    );
    request["planned"]["logicalCaseId"] = json!("implan-4113b2d6dc8db60c736a");
    assert_eq!(
        exceeded_bound_capture_refusal_in(&store, &closures, &request).unwrap(),
        None,
        "a changed plan identity must be allowed to capture",
    );
}

/// Everything the bound does NOT claim still captures: a bigger host, a shorter clip, another
/// tier. A measurement gate would have refused these too, and that is precisely what epic
/// 22723's E5 forbids.
#[test]
fn an_unbounded_capture_is_untouched_by_the_bound() {
    let store = synthetic_bound_store();
    for (label, request) in [
        (
            "a host large enough to carry it",
            synthetic_capture_request("bf16", 49, 549_755_813_888),
        ),
        (
            "a clip below the measured point",
            synthetic_capture_request("bf16", 25, 137_438_953_472),
        ),
        (
            "another tier of the same model",
            synthetic_capture_request("q4", 49, 137_438_953_472),
        ),
    ] {
        assert_eq!(
            exceeded_bound_capture_refusal_in(&store, &current_closures(), &request)
                .expect("the predicate reads it"),
            None,
            "{label} must still be capturable",
        );
    }
    // And an EMPTY store refuses nothing at all — the posture for every cell no hard stop has
    // ever bounded, which is all of them until one is.
    let empty = sceneworks_core::memory_anchor::MemoryAnchorStore {
        exceeded_bounds: Vec::new(),
        ..synthetic_bound_store()
    };
    assert_eq!(
        exceeded_bound_capture_refusal_in(
            &empty,
            &current_closures(),
            &synthetic_capture_request("bf16", 49, 137_438_953_472)
        )
        .expect("the predicate reads it"),
        None,
    );
}

/// The capture-side allowance is PRODUCTION'S, read from the shared declarations rather than
/// restated: `mlx_fit_gate::spec_headroom_bytes` for a generic engine less the fixed unified
/// reserve, which is what `video_jobs/wan.rs` hands the video gate as `headroom_bytes`.
#[test]
fn the_capture_side_allowance_is_the_workers_video_admission_headroom() {
    assert_eq!(exceeded_bound_headroom_bytes(), 17_179_869_184);
    assert_eq!(
        exceeded_bound_headroom_bytes(),
        sceneworks_core::memory_anchor::gib_to_bytes(
            sceneworks_core::memory_anchor::MLX_GENERIC_HEADROOM_GB
        ) - sceneworks_core::memory_anchor::gib_to_bytes(
            sceneworks_core::memory_anchor::LEGACY_UNIFIED_FALLBACK_RESERVE_GB
        ),
    );
}

/// THE WIRING, not the predicate. `exceeded_bound_capture_refusal_in` can be perfectly correct
/// and reach nothing: deleting the lines that call it out of `run_with` leaves every other test
/// in this module green, because they all drive the predicate directly. This test drives the
/// entry point with a CURRENT bound and a request it covers, and asserts the refusal comes out
/// of the ENTRY POINT — before any provider is dispatched, any weight is opened, or any
/// 72-minute render begins. Driven through `run_with` with a stated store, so the test does not
/// couple to whatever the packaged store carries at the current pin.
#[test]
fn the_capture_refusal_is_wired_into_the_run_entry_point() {
    let error = run_with(
        Some(&synthetic_bound_store()),
        &current_closures(),
        &synthetic_capture_request("bf16", 49, 137_438_953_472),
    )
    .expect_err("a bounded request must not reach a provider arm at all");
    assert!(
        error.contains("measured lower bound"),
        "the refusal must be the bound's, not a downstream arm's: {error}",
    );
}

/// The other half of the wiring: a STALE bound lets the request THROUGH the seam into the
/// provider arm. The arm then fails on the test request's missing plan fields — which is the
/// point: the failure is the arm's, not the bound's, so the render would have been attempted.
/// (No weight is opened: the registered-route arm refuses a plan without a selection before any
/// load.)
#[test]
fn a_stale_bound_lets_the_capture_through_the_run_entry_point() {
    let stale = store_of(vec![synthetic_bound(
        "exc-stale",
        49,
        97_147_294_328,
        MOVED,
    )]);
    let error = run_with(
        Some(&stale),
        &current_closures(),
        &synthetic_capture_request("bf16", 49, 137_438_953_472),
    )
    .expect_err("the bare test request cannot complete a SCAIL-2 plan");
    assert!(
        !error.contains("measured lower bound"),
        "a stale bound must not be the reason the capture stops: {error}",
    );
}
