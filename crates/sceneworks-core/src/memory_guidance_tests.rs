use super::*;
use serde_json::json;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

fn hf(variant: &str, footprint: Value) -> Value {
    json!({"provider": "huggingface", "repo": "o/m", "variant": variant, "footprint": footprint})
}

fn guidance(model: &Value) -> Value {
    guidance_with_endpoints(model, None)
}

fn tier<'a>(guidance: &'a Value, lane: &str, tier: &str) -> &'a Value {
    &guidance[lane]["tiers"][tier]
}

/// The served policy values the web no longer holds (SW-7032). A change here changes every
/// served threshold, which the catalog fixture and the web's served-guidance tests then see.
#[test]
fn policy_constants_are_the_calibrated_values() {
    assert_eq!(DISK_TO_RESIDENT_MULTIPLIER, 1.0);
    assert_eq!(TRANSIENT_HEADROOM_BYTES, 15_032_385_536);
    assert_eq!(TRANSIENT_HEADROOM_MEASURED_PIXELS, 1_048_576);
    assert_eq!(MEASURED_SIBLING_DELTA_TOLERANCE, 1.05);
    assert_eq!(MEMORY_HEADROOM_FRACTION, 0.9);
    assert_eq!(RESOLUTION_BASELINE_PIXELS, 2_359_296);
    assert_eq!(HIGHRES_TRANSIENT_GB_PER_MP, 13.0);
    assert_eq!(DEDICATED_VRAM_ALLOCATOR_SLACK_GB, 2.0);
    assert_eq!(CANDLE_ACTIVE_RECAPTURE_SPREAD, 0.02);
}

#[test]
fn mlx_fit_threshold_follows_the_peak_priority() {
    let model = json!({"downloads": [
        hf("bf16", json!({"diskSizeBytes": 30.0 * GIB, "peakMemoryBytes": 40.0 * GIB})),
        hf("q8", json!({"diskSizeBytes": 20.0 * GIB, "residentMemoryBytes": 18.0 * GIB})),
        hf("q4", json!({"diskSizeBytes": 10.0 * GIB})),
        {"provider": "huggingface", "repo": "o/m", "variant": "training", "estimatedSizeBytes": 6_u64 << 30},
    ]});
    let served = guidance(&model);
    let threshold = |name: &str| tier(&served, "mlx", name)["minHostGb"].as_f64().unwrap();
    // Measured peak, then measured resident + the fixed 14 GiB transient, then disk + transient,
    // then the download size + transient; each over the 0.9 unified-memory budget.
    assert_eq!(threshold("bf16"), 40.0 / MEMORY_HEADROOM_FRACTION);
    assert_eq!(threshold("q8"), (18.0 + 14.0) / MEMORY_HEADROOM_FRACTION);
    assert_eq!(threshold("q4"), (10.0 + 14.0) / MEMORY_HEADROOM_FRACTION);
    assert_eq!(
        threshold("training"),
        (6.0 + 14.0) / MEMORY_HEADROOM_FRACTION
    );
    // Suggestion order is fidelity order over the declared quant tiers only.
    let order: Vec<_> = served["mlx"]["suggestion"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["tier"].as_str().unwrap())
        .collect();
    assert_eq!(order, ["bf16", "q8", "q4"]);
}

fn shipped(model_id: &str, os: &str) -> Value {
    let mut entry = Value::Object(
        crate::builtin_manifests::builtin_model_entry(model_id)
            .expect("the describer ships")
            .clone(),
    );
    crate::model_artifacts::artifact_selection::retain_downloads_for_os(&mut entry, os);
    entry
}

/// The tier the Model Manager pre-selects, as the web's `suggestTier` walks the served order: the
/// first tier whose threshold the host meets, else the last (smallest).
fn suggested(served: &Value, lane: &str, host_gb: f64) -> String {
    let order = served[lane]["suggestion"].as_array().unwrap();
    order
        .iter()
        .find(|entry| entry["minHostGb"].as_f64().is_none_or(|min| host_gb >= min))
        .unwrap_or_else(|| order.last().unwrap())["tier"]
        .as_str()
        .unwrap()
        .to_owned()
}

/// A tiered describer is quoted the floor its worker admits against: on a Mac the tier's
/// `mlx.minMemoryGbByTier` row (compared with total memory), on a card its `candle` row (compared
/// with free memory). Neither describer has a measured `candle.vramGbByTier` row, so the CUDA fit
/// gate reads the floor row too.
#[test]
fn tiered_describers_are_quoted_the_floor_their_worker_admits() {
    for describer in crate::dataset_batch_describe::TIERED_DESCRIBERS {
        for (os, lane) in [("macos", "mlx"), ("windows", "candle"), ("linux", "candle")] {
            let entry = shipped(describer.model_id, os);
            assert!(entry["candle"].get("vramGbByTier").is_none());
            let served = guidance(&entry);
            for name in describer.tiers {
                let floor = entry[lane]["minMemoryGbByTier"][name].as_f64().unwrap();
                let row = tier(&served, lane, name);
                assert_eq!(
                    row["minHostGb"],
                    json!(floor),
                    "{os}/{}/{name}",
                    describer.model_id
                );
                assert_eq!(
                    row["installedHostGb"],
                    json!(floor),
                    "{os}/{}/{name}",
                    describer.model_id
                );
                assert_eq!(row["installedEstimated"], json!(false));
            }
        }
    }
}

/// The measured Qwen4 floors put each tier on the smallest host its worker accepts it on.
#[test]
fn qwen4_is_suggested_the_tier_its_worker_accepts() {
    let id = crate::dataset_batch_describe::QWEN4_35B_A3B_DESCRIBER_MODEL_ID;
    let mac = guidance(&shipped(id, "macos"));
    assert_eq!(suggested(&mac, "mlx", 32.0), "q4");
    assert!(tier(&mac, "mlx", "q8")["minHostGb"].as_f64().unwrap() > 32.0);
    assert_eq!(suggested(&mac, "mlx", 36.0), "q4");
    assert_eq!(suggested(&mac, "mlx", 48.0), "q4");
    assert_eq!(suggested(&mac, "mlx", 64.0), "q8");
    assert_eq!(suggested(&mac, "mlx", 96.0), "bf16");
    let card = guidance(&shipped(id, "windows"));
    // A 24 GB card reports 23.99 GiB.
    assert_eq!(suggested(&card, "candle", 23.99), "q4");
    assert!(tier(&card, "candle", "q8")["minHostGb"].as_f64().unwrap() > 23.99);
    assert_eq!(suggested(&card, "candle", 48.0), "q8");
}

/// The describer rule is keyed on the catalog id: the same numbers on any other model keep the
/// image rule, resident weights plus the fixed transient over the unified-memory budget.
#[test]
fn only_a_tiered_describer_takes_the_worker_floor() {
    let rows = |id: &str| {
        json!({
            "id": id,
            "mlx": {"minMemoryGb": 32, "minMemoryGbByTier": {"q4": 32}},
            "downloads": [hf("q4", json!({"residentMemoryBytes": 20.0 * GIB}))],
        })
    };
    let image = guidance(&rows("some_image_model"));
    let image_rule = (20.0 + 14.0) / MEMORY_HEADROOM_FRACTION;
    assert_eq!(tier(&image, "mlx", "q4")["minHostGb"], json!(image_rule));
    assert_eq!(tier(&image, "mlx", "q4")["installedHostGb"], json!(38.0));
    let describer = guidance(&rows(
        crate::dataset_batch_describe::QWEN4_35B_A3B_DESCRIBER_MODEL_ID,
    ));
    assert_eq!(tier(&describer, "mlx", "q4")["minHostGb"], json!(32.0));
    assert_eq!(
        tier(&describer, "mlx", "q4")["installedHostGb"],
        json!(32.0)
    );
}

#[test]
fn a_measured_sibling_extrapolates_only_when_declared_and_calibrated() {
    let q4 = hf(
        "q4",
        json!({"diskSizeBytes": 20.0 * GIB, "peakMemoryBytes": 30.0 * GIB, "measuredPixels": 1_048_576}),
    );
    let bf16 = hf("bf16", json!({"diskSizeBytes": 60.0 * GIB}));
    let declared =
        json!({"mlx": {"measuredSiblingActiveDiskFraction": 0.5}, "downloads": [q4, bf16]});
    let expected =
        (30.0 * GIB + (40.0 * GIB * 0.5 * MEASURED_SIBLING_DELTA_TOLERANCE).round()) / GIB;
    assert_eq!(
        tier(&guidance(&declared), "mlx", "bf16")["minHostGb"],
        json!(expected / MEMORY_HEADROOM_FRACTION)
    );
    // No product declaration ⇒ the dense estimate; a sibling peak at another geometry is not usable.
    let dense = (60.0 + 14.0) / MEMORY_HEADROOM_FRACTION;
    let undeclared = json!({"downloads": declared["downloads"].clone()});
    assert_eq!(
        tier(&guidance(&undeclared), "mlx", "bf16")["minHostGb"],
        json!(dense)
    );
    let mut other_geometry = declared.clone();
    other_geometry["downloads"][0]["footprint"]["measuredPixels"] = json!(2_097_152);
    assert_eq!(
        tier(&guidance(&other_geometry), "mlx", "bf16")["minHostGb"],
        json!(dense)
    );
}

#[test]
fn candle_reads_only_its_own_lane_and_adds_the_allocator_slack() {
    let model = json!({
        "candle": {"vramGbByTier": {"q4": 37.3, "int8-convrot": 34.7}, "minMemoryGbByTier": {"q8": 40}},
        "downloads": [
            hf("q4", json!({"diskSizeBytes": 10.0 * GIB, "peakMemoryBytes": 30.5 * GIB})),
            hf("q8", json!({"diskSizeBytes": 20.0 * GIB})),
            hf("bf16", json!({"diskSizeBytes": 40.0 * GIB})),
        ],
    });
    let served = guidance(&model);
    // The MLX footprint never prices the candle lane.
    assert_eq!(
        tier(&served, "candle", "q4")["minHostGb"],
        json!(37.3 + 2.0)
    );
    // A declared per-tier floor row is a veto on its own; no candle row and no floor ⇒ unknown.
    assert_eq!(tier(&served, "candle", "q8")["minHostGb"], json!(40.0));
    assert_eq!(tier(&served, "candle", "bf16")["minHostGb"], Value::Null);
    assert_eq!(
        tier(&served, "candle", "q4")["installedHostGb"],
        json!(40.0)
    );
    assert_eq!(
        tier(&served, "candle", "int8-convrot")["measuredHostGb"],
        json!(37.0)
    );
    // The MLX host conversion is multiplicative: 30.50 GiB needs a 34 GB host.
    assert_eq!(tier(&served, "mlx", "q4")["installedHostGb"], json!(34.0));
    assert_eq!(
        tier(&served, "mlx", "q4")["installedEstimated"],
        json!(false)
    );
    // An unmeasured MLX tier is filled from its estimate and flagged; candle never fills.
    assert_eq!(
        tier(&served, "mlx", "q8")["installedEstimated"],
        json!(true)
    );
    assert_eq!(
        tier(&served, "candle", "q8")["installedHostGb"],
        Value::Null
    );
}

#[test]
fn a_candle_only_tier_without_its_row_takes_the_q8_proxy_as_an_estimate() {
    let model = json!({
        "candle": {"vramGbByTier": {"q8": 30.0}, "minMemoryGb": 32, "measured": false},
        "downloads": [hf("q8", json!({})), hf("nvfp4", json!({}))],
    });
    let served = guidance(&model);
    let nvfp4 = tier(&served, "candle", "nvfp4");
    assert_eq!(nvfp4["installedHostGb"], json!(32.0));
    assert_eq!(nvfp4["installedEstimated"], json!(true));
    assert_eq!(nvfp4["measuredHostGb"], Value::Null);
    assert_eq!(served["candle"]["uncalibrated"], json!(true));
    assert_eq!(served["mlx"]["uncalibrated"], json!(false));
    assert_eq!(nvfp4["floorGb"], json!(32.0));
}

#[test]
fn entry_floor_skips_a_pending_tier() {
    let mut pending = hf("q4", json!({}));
    pending["pendingArtifact"] = json!(true);
    let model = json!({
        "mlx": {"minMemoryGb": 45, "minMemoryGbByTier": {"q4": 21, "q8": 30}},
        "downloads": [pending, hf("q8", json!({})), hf("bf16", json!({}))],
    });
    let served = guidance(&model);
    assert_eq!(served["mlx"]["entryFloorGb"], json!(30.0));
    assert_eq!(served["mlx"]["blanketGb"], json!(45.0));
    assert_eq!(tier(&served, "mlx", "bf16")["floorGb"], json!(45.0));
}

#[test]
fn convert_at_install_tiers_are_estimated_from_their_disk_size() {
    let model = json!({
        "downloads": [{"provider": "huggingface", "repo": "o/convert"}],
        "mlxTierStates": [{"tier": "q4", "diskSizeBytes": 6.0 * GIB}, {"tier": "q8", "diskSizeBytes": null}],
    });
    let served = guidance(&model);
    assert_eq!(
        tier(&served, "mlx", "q4")["installedHostGb"],
        json!(((6.0 + 14.0) / MEMORY_HEADROOM_FRACTION).ceil())
    );
    assert_eq!(tier(&served, "mlx", "q8")["installedHostGb"], Value::Null);
    assert_eq!(served["mlx"]["suggestion"], json!([]));
}

#[test]
fn resolution_thresholds_cover_only_declared_buckets_above_the_baseline() {
    let model = json!({
        "mlx": {"minMemoryGb": 48},
        "candle": {"minMemoryGb": 32, "vramGbByTier": {"q4": 20.0}, "vramMeasuredPixels": 1_048_576},
        "downloads": [hf("q4", json!({"peakMemoryBytes": 22.0 * GIB, "measuredPixels": 1_048_576}))],
        "limits": {"resolutions": ["1024x1024", "1536x1536", "2048x2048", "bogus"]},
    });
    let served = guidance(&model);
    let extra = (2048.0 * 2048.0 - 1536.0 * 1536.0) / 1_000_000.0;
    let lift = (1536.0 * 1536.0 - 1024.0 * 1024.0) / 1_000_000.0;
    assert_eq!(
        served["mlx"]["resolutionMinHostGb"],
        json!({"2048x2048": (48.0 + 13.0 * extra) / MEMORY_HEADROOM_FRACTION})
    );
    // Candle's floor is already a dedicated-VRAM host requirement.
    assert_eq!(
        served["candle"]["resolutionMinHostGb"],
        json!({"2048x2048": 32.0 + 13.0 * extra})
    );
    // A selected tier's own lane peak is lifted from its 1024² geometry to the 1536² baseline.
    assert_eq!(
        tier(&served, "candle", "q4")["resolutionMinHostGb"],
        json!({"2048x2048": 20.0 + 13.0 * lift + 13.0 * extra})
    );
    assert_eq!(
        tier(&served, "mlx", "q4")["resolutionMinHostGb"],
        json!({"2048x2048": (22.0 + 13.0 * lift + 13.0 * extra) / MEMORY_HEADROOM_FRACTION})
    );
    // A peak with no measurement geometry is not a resolution basis.
    let mut no_geometry = model.clone();
    no_geometry["downloads"][0]["footprint"]
        .as_object_mut()
        .unwrap()
        .remove("measuredPixels");
    assert!(tier(&guidance(&no_geometry), "mlx", "q4")
        .get("resolutionMinHostGb")
        .is_none());
}

/// Krea 2 on Candle carries a two-size resident pair (resident @768²/1024², `resident_large` @2048²),
/// so its served high-resolution thresholds ARE the anchor estimator: each tier's resident anchor
/// grown by the measured slope ([`ResidentGrowth::price`]), quoted at the host size that satisfies
/// the Candle fit criterion — the law the worker prices the same resident request with. A bucket
/// past the larger measured size has no anchor basis and no threshold (offered; the worker's fit
/// gate decides), and the lane without a pair (MLX) keeps the shared single-pass law.
///
/// [`ResidentGrowth::price`]: crate::memory_anchor::ResidentGrowth::price
#[test]
fn shipped_krea_resolution_thresholds_are_the_anchor_estimator() {
    use crate::memory_anchor::{packaged_memory_anchors, AnchorBackend, ModelQuantKey};
    let store = packaged_memory_anchors().expect("packaged anchors");
    for model_id in ["krea_2_turbo", "krea_2_raw"] {
        let served = guidance(&shipped(model_id, "windows"));
        let growth = store
            .resident_growth(model_id, AnchorBackend::Candle)
            .expect("Krea carries a resident_large pair");
        let anchor_host = |tier: &str, side: u32| {
            let base = store
                .anchors_for_model_quant(&ModelQuantKey::image(
                    model_id,
                    AnchorBackend::Candle,
                    tier,
                ))
                .resident
                .unwrap();
            let peak = growth.price(base, side, side, 1, None, false)?.peak_bytes() as f64;
            host_gb_for_peak_gb(peak / BYTES_PER_GIB, Lane::Candle)
        };
        let mut lightest = f64::INFINITY;
        for quant in ["q4", "q8", "bf16"] {
            let row = &tier(&served, "candle", quant)["resolutionMinHostGb"];
            let at_2048 = anchor_host(quant, 2048).expect("inside the measured pair");
            assert_eq!(
                row["2048x2048"],
                json!(at_2048),
                "{model_id}/{quant} @2048²"
            );
            lightest = lightest.min(at_2048);
            // 4096² lies past the 2048² resident_large render: the store cannot price it.
            assert_eq!(anchor_host(quant, 4096), None, "{model_id}/{quant} @4096²");
            assert!(row.get("4096x4096").is_none(), "{model_id}/{quant} @4096²");
            assert!(row.get("3072x3072").is_none(), "{model_id}/{quant} @3072²");
        }
        let lane = &served["candle"]["resolutionMinHostGb"];
        assert_eq!(lane["2048x2048"], json!(lightest), "{model_id} lane @2048²");
        assert!(lane.get("4096x4096").is_none(), "{model_id} lane @4096²");
        // The MLX lane has no pair: the shared law still prices (and so still hides) 4096².
        let mac = guidance(&shipped(model_id, "macos"));
        assert!(
            mac["mlx"]["resolutionMinHostGb"]["4096x4096"]
                .as_f64()
                .is_some_and(|gb| gb > 200.0),
            "{model_id} MLX @4096²"
        );
    }
}

#[test]
fn the_packaged_sdxl_endpoint_prices_its_own_coordinate_only() {
    let pair =
        crate::memory_anchor::sdxl_cuda_memory_endpoints::packaged_sdxl_cuda_memory_endpoints()
            .expect("packaged SDXL endpoint pair");
    let sdxl = json!({"id": pair.sequential.model_id, "downloads": [hf("q4", json!({})), hf("q8", json!({}))]});
    let served = guidance_with_endpoints(&sdxl, Some(pair));
    let estimate = &served["candle"]["endpointEstimate"];
    let optimized =
        (pair.sequential.overall_allocator_envelope_bytes as f64 * 1.02).ceil() / GIB + 2.0;
    assert_eq!(estimate["optimizedHostGb"], json!(optimized));
    assert_eq!(estimate["tier"], json!("q4"));
    assert_eq!(
        estimate["label"],
        json!(format!("Q4 optimized ~{optimized:.1} GiB"))
    );
    let description = estimate["description"].as_str().unwrap();
    assert!(
        description.starts_with(
            "Stock SDXL Q4, 1024 × 1024, one image, default sampling (30 steps, guidance 7, DDIM), no adapters."
        ),
        "{description}"
    );
    assert!(
        description.contains("including 2% allowance and 2 GiB reserve"),
        "{description}"
    );
    assert_eq!(tier(&served, "candle", "q4")["minHostGb"], json!(optimized));
    assert!(served["mlx"].get("endpointEstimate").is_none());
    // Another model, or a pending measured tier, gets no endpoint guidance.
    let other = json!({"id": "realvisxl", "downloads": sdxl["downloads"].clone()});
    assert!(guidance_with_endpoints(&other, Some(pair))["candle"]
        .get("endpointEstimate")
        .is_none());
    let mut pending = sdxl.clone();
    pending["downloads"][0]["pendingArtifact"] = json!(true);
    assert!(guidance_with_endpoints(&pending, Some(pair))["candle"]
        .get("endpointEstimate")
        .is_none());
}

/// The served object is a published API→web wire contract: every shipped row's guidance, on every
/// OS projection, validates against `packages/schemas/model-memory-guidance.schema.json`.
#[test]
fn served_guidance_matches_its_published_schema() {
    let schema: Value = serde_json::from_str(include_str!(
        "../../../packages/schemas/model-memory-guidance.schema.json"
    ))
    .unwrap();
    let validator = jsonschema::validator_for(&schema).expect("valid guidance schema");
    let manifest = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    let mut validated = 0;
    for os in ["macos", "windows", "linux"] {
        for model in manifest["models"].as_array().unwrap() {
            let mut entry = model.clone();
            crate::model_artifacts::artifact_selection::retain_downloads_for_os(&mut entry, os);
            let served = model_memory_guidance(&entry);
            if let Some(error) = validator.iter_errors(&served).next() {
                panic!("{os}/{}: {error}", entry["id"]);
            }
            validated += 1;
        }
    }
    assert!(validated > 0);
    let mut drifted = model_memory_guidance(&json!({"downloads": [hf("q4", json!({}))]}));
    drifted["mlx"]["unexpected"] = json!(1);
    assert!(
        !validator.is_valid(&drifted),
        "an unpublished field is refused"
    );
}

/// Catalog-driven invariants over every shipped builtin on every OS projection: each installed
/// host size satisfies its OWN lane's fit criterion at that size and fails it one GB lower (never an
/// under-statement), and a threshold is never quoted for a lane with no number.
#[test]
fn every_shipped_model_quotes_host_sizes_that_satisfy_its_own_lane() {
    let manifest = crate::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    let models = manifest["models"].as_array().unwrap();
    let mut quoted = 0;
    for os in ["macos", "windows", "linux"] {
        for model in models {
            let mut entry = model.clone();
            crate::model_artifacts::artifact_selection::retain_downloads_for_os(&mut entry, os);
            let served = model_memory_guidance(&entry);
            let peaks = Entry::new(&entry);
            for lane in [Lane::Mlx, Lane::Candle] {
                for (name, gb) in peaks.measured_peaks_gb(lane) {
                    let Some(peak) = gb else { continue };
                    let host = served[lane.key()]["tiers"][&name]["measuredHostGb"]
                        .as_f64()
                        .unwrap();
                    let fits = |host: f64| match lane {
                        Lane::Mlx => peak <= host * MEMORY_HEADROOM_FRACTION,
                        Lane::Candle => peak + DEDICATED_VRAM_ALLOCATOR_SLACK_GB <= host,
                    };
                    assert!(
                        fits(host) && !fits(host - 1.0),
                        "{os}/{}/{name}",
                        entry["id"]
                    );
                    quoted += 1;
                }
            }
        }
    }
    assert!(quoted > 0, "the sweep must cover measured tiers");
}
