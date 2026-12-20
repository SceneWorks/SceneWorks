//! `SW-7066` / `PAT-3` / `E5` Tier 0 verification trace for adding a new model in an existing
//! class (`pat3_demo_z_image` in the `z-image` `FamilyModel` image class) across:
//!
//! 1. Static `sga.capabilities/2` route JSON + product manifest (`builtin.models.jsonc` v2 schema) +
//!    2-anchor-per-tier `evidence.json` + `route-policy.json` + `builtin.preview-support.jsonc` ->
//!    `sceneworks_core::registry::assemble::assemble(...)`, proving ZERO edits to `assemble.rs` or
//!    any production file in `sceneworks-core/src/`.
//! 2. `ModelSpec::project(...)` -> Web UI JSON projection and shared `request_validation::validate`
//!    acceptance/refusal.
//! 3. `AdmissionPipeline::admit_plan_with_registry` (Plan) and `AdmissionPipeline::admit_run` (Run)
//!    over the assembled `ModelSpec`, 2-anchor-per-tier evidence interpolation, `FeatureRegistry`
//!    (`FeatureClass::Equivalent` vs excluded `FeatureClass::Recipe`), and `MemoryProviderContract`
//!    with ZERO edits to `admission/`.

use std::collections::BTreeMap;

use gen_core::feature::{
    ComposedRenderPlan, FeatureClass, FeatureHookBinding, FeatureInapplicabilityReason,
    FeatureMemoryEffect, FeatureParameterSchema, FeatureParameters, FeatureRegistry,
    FeatureRelations, FeatureRouteStructure, FeatureSpec, HookPoint, HookTiming,
    Pass0ConditioningRequirement, TransitionResidency,
};
use gen_core::{
    BoundedAttentionFeature, BoundedDecodeFeature, MemoryBackendRealization, MemoryCacheState,
    MemoryParameterRanges, MemoryPhase, MemoryProviderContract, MemoryStrategy,
    MemoryStrategyParameters, MemoryStrategySupport, Modality, RenderStage, KL2D_16CH_TILING_LAW,
};
use serde_json::{json, Value};

use crate::admission::{
    memory_decision_rung, route_admission_profile, stamp_memory_decision, strategy_rung_key,
    AdmissionDecision, AdmissionPhase, AdmissionPipeline, AdmissionRequest, AdmissionRouteFamily,
    BackendBudget, BudgetDomain, BudgetUnavailable, CandidateFeature, DomainBudget, EvidenceBasis,
    EvidenceCoverage, MarginPolicy, MemoryBudgetSnapshot, PricingPlan, MEMORY_STRATEGY_KEY,
};
use crate::contracts::JsonObject;

use super::super::assemble::assemble;
use super::super::evidence::validate_evidence_document;
use super::super::spec::RoutePolicy;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

const PAT3_MODEL_ID: &str = "pat3_demo_z_image";
const PAT3_REPO: &str = "SceneWorks/pat3-demo-z-image-mlx";
const PAT3_REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

/// Synthetic `FeatureClass::Recipe` spec to prove `PAT-3` admission excludes non-equivalent
/// features even on a newly added existing-class model (`MEM-4` / `DEC-8`).
struct Pat3ExcludedRecipeFeature;

impl FeatureSpec for Pat3ExcludedRecipeFeature {
    fn id(&self) -> &'static str {
        "pat3_excluded_recipe_shortcut"
    }

    fn version(&self) -> u32 {
        1
    }

    fn class(&self) -> FeatureClass {
        FeatureClass::Recipe
    }

    fn parameter_schema(&self, _route: Option<&FeatureRouteStructure>) -> FeatureParameterSchema {
        FeatureParameterSchema {
            version: 1,
            parameters: Vec::new(),
        }
    }

    fn relations(&self) -> FeatureRelations {
        FeatureRelations::default()
    }

    fn hook_bindings(&self) -> Vec<FeatureHookBinding> {
        vec![FeatureHookBinding {
            hook_point: HookPoint::AttentionBlock,
            stage: RenderStage::Denoise,
            timing: HookTiming::Replace,
            pass_scope: None,
            result_changing: true,
        }]
    }

    fn memory_effect(&self) -> FeatureMemoryEffect {
        FeatureMemoryEffect {
            extra_resident_weight_bytes: 0,
            transition_residency: TransitionResidency::None,
            introduces_denoise_phase_boundary: false,
            introduces_pass_boundary: false,
            retains_single_pass_schedule: true,
        }
    }

    fn inapplicability_reasons(
        &self,
        _route: &FeatureRouteStructure,
    ) -> Vec<FeatureInapplicabilityReason> {
        Vec::new()
    }

    fn rewrite_plan(
        &self,
        _route: &FeatureRouteStructure,
        _plan: &mut ComposedRenderPlan,
        _parameters: &FeatureParameters,
    ) -> gen_core::Result<()> {
        Ok(())
    }
}

#[derive(Clone)]
struct Pat3MockBudget {
    backend: &'static str,
    plan_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
    run_probe: Result<MemoryBudgetSnapshot, BudgetUnavailable>,
    reclaimable_bytes: u64,
}

impl Pat3MockBudget {
    fn plan_and_run(
        backend: &'static str,
        plan_bytes: u64,
        run_bytes: u64,
        run_cache_state: MemoryCacheState,
        domain: BudgetDomain,
    ) -> Self {
        Self {
            backend,
            plan_probe: Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, plan_bytes, 0, 0, 0),
                MemoryCacheState::Cold,
            )),
            run_probe: Ok(MemoryBudgetSnapshot::single_domain(
                DomainBudget::new(domain, run_bytes, 0, 0, 0),
                run_cache_state,
            )),
            reclaimable_bytes: 0,
        }
    }
}

impl BackendBudget for Pat3MockBudget {
    fn backend_id(&self) -> &'static str {
        self.backend
    }

    fn probe(
        &self,
        phase: AdmissionPhase,
        _route_id: &str,
    ) -> Result<MemoryBudgetSnapshot, BudgetUnavailable> {
        match phase {
            AdmissionPhase::Plan => self.plan_probe.clone(),
            AdmissionPhase::Run => self.run_probe.clone(),
        }
    }

    fn reclaimable(&self, _route_id: &str) -> u64 {
        self.reclaimable_bytes
    }

    fn margins(&self, _domain: BudgetDomain) -> MarginPolicy {
        MarginPolicy::ZERO
    }
}

fn pat3_sga_export_json(backend: &str) -> String {
    serde_json::to_string(&json!({
        "schema_version": "sga.capabilities/2",
        "backend": backend,
        "routes": {
            PAT3_MODEL_ID: {
                "route_id": PAT3_MODEL_ID,
                "family": "z-image",
                "backend": backend,
                "modality": "image",
                "solvers": [
                    "euler",
                    "euler_ancestral",
                    "heun",
                    "dpmpp_2m",
                    "dpmpp_sde",
                    "uni_pc",
                    "lcm",
                    "ddim",
                    "er_sde"
                ],
                "schedules": [
                    "normal",
                    "simple",
                    "karras",
                    "exponential",
                    "sgm_uniform",
                    "beta",
                    "ddim_uniform"
                ],
                "guidance": {
                    "methods": ["cfg", "cfg_rescale"],
                    "pag": {
                        "num_blocks": 30,
                        "block_domain": "layers",
                        "default_layers": [15],
                        "default_start": 0.0,
                        "default_stop": 1.0,
                        "recommended_scale": 1.5,
                        "max_scale": 15.0
                    },
                    "nag": null
                },
                "conditioning": {
                    "aligned": "geometry_free",
                    "control_kinds": null,
                    "kinds": ["reference"],
                    "low_res_start_forbids_reference_conditioning": false,
                    "modules": [],
                    "pass0_requirement": "noise_start_supported",
                    "supports_negative_prompt": true
                },
                "adapters": {
                    "install_policy": "forward_residual",
                    "supports_lora": true,
                    "supports_lokr": true,
                    "supports_per_phase": false
                },
                "quant": {
                    "supported_tiers": ["q4", "q8"]
                },
                "defaults": {
                    "dimensions": [1024, 1024],
                    "steps": 50,
                    "guidance": 4.0,
                    "sampler": "euler",
                    "scheduler": "normal"
                },
                "limits": {
                    "min_size": 256,
                    "max_size": 2048,
                    "max_count": 8,
                    "seed_scheme": "backend_global_seeded",
                    "supports_prompt_batch": false
                },
                "weight_plan": {
                    "has_encoder_contract": true,
                    "required_components": [],
                    "requires_control_overlay": false,
                    "requires_identity_overlay": false,
                    "requires_ip_adapter_overlay": false,
                    "source_kind": "snapshot_directory",
                    "supports_ar_load_controls": false,
                    "text_encoders": [
                        { "name": "qwen3", "max_sequence_length": 512 }
                    ],
                    "upsamplers": ["pid_decoder"]
                },
                "features": [
                    {
                        "feature_id": "low_res_start",
                        "version": 1,
                        "class": "recipe",
                        "applicable": true,
                        "parameter_schema": { "version": 1, "parameters": [] },
                        "relations": { "conflicts": [], "requires": [] },
                        "hook_points": ["denoise_phase_boundary"],
                        "memory_effect": {
                            "extra_resident_weight_bytes": 0,
                            "introduces_denoise_phase_boundary": true,
                            "introduces_pass_boundary": false,
                            "retains_single_pass_schedule": true
                        },
                        "reasons": []
                    },
                    {
                        "feature_id": "bounded_decode",
                        "version": 1,
                        "class": "equivalent",
                        "applicable": true,
                        "parameter_schema": { "version": 1, "parameters": [] },
                        "relations": { "conflicts": [], "requires": [] },
                        "hook_points": ["codec_decode"],
                        "memory_effect": {
                            "extra_resident_weight_bytes": 0,
                            "introduces_denoise_phase_boundary": false,
                            "introduces_pass_boundary": false,
                            "retains_single_pass_schedule": true
                        },
                        "reasons": []
                    },
                    {
                        "feature_id": "bounded_attention",
                        "version": 1,
                        "class": "equivalent",
                        "applicable": true,
                        "parameter_schema": { "version": 1, "parameters": [] },
                        "relations": { "conflicts": [], "requires": [] },
                        "hook_points": ["attention_block"],
                        "memory_effect": {
                            "extra_resident_weight_bytes": 0,
                            "introduces_denoise_phase_boundary": false,
                            "introduces_pass_boundary": false,
                            "retains_single_pass_schedule": true
                        },
                        "reasons": []
                    }
                ],
                "capabilities": {
                    "min_size": 256,
                    "max_size": 2048,
                    "size_floor": { "kind": "range_checked_on_grid", "multiple": 16 },
                    "supports_guidance": true,
                    "supports_negative_prompt": true,
                    "supports_true_cfg": true,
                    "supports_lora": true,
                    "supports_lokr": true,
                    "supports_low_res_start": true,
                    "supports_preview": true,
                    "supports_prompt_enhancement": false,
                    "supports_sequential_offload": true
                }
            }
        }
    }))
    .expect("serialize sga.capabilities/2 fixture")
}

fn pat3_product_manifest_json() -> String {
    serde_json::to_string(&json!({
        "schemaVersion": 2,
        "models": [
            {
                "id": PAT3_MODEL_ID,
                "name": "PAT-3 Demo Z-Image",
                "family": "z-image",
                "type": "image",
                "adapter": "z_image_diffusers",
                "capabilities": ["text_to_image"],
                "image": {
                    "negativePromptRequiresGuidance": true,
                    "supportsHiresFix": true
                },
                "downloads": [
                    {
                        "provider": "huggingface",
                        "repo": PAT3_REPO,
                        "revision": PAT3_REVISION,
                        "variant": "q4",
                        "default": true,
                        "files": ["q4/*"],
                        "estimatedSizeBytes": 5_907_321_677u64,
                        "footprint": { "diskSizeBytes": 5_907_321_677u64 }
                    },
                    {
                        "provider": "huggingface",
                        "repo": PAT3_REPO,
                        "revision": PAT3_REVISION,
                        "variant": "q8",
                        "files": ["q8/*"],
                        "estimatedSizeBytes": 10_996_438_540u64,
                        "footprint": { "diskSizeBytes": 10_996_438_540u64 }
                    },
                    {
                        "provider": "huggingface",
                        "repo": PAT3_REPO,
                        "revision": PAT3_REVISION,
                        "variant": "bf16",
                        "files": ["bf16/*"],
                        "estimatedSizeBytes": 20_538_412_852u64,
                        "footprint": { "diskSizeBytes": 20_538_412_852u64 }
                    }
                ],
                "paths": {
                    "model": format!("${{HF_CACHE}}/{PAT3_REPO}")
                },
                "gated": false,
                "defaults": {
                    "resolution": "1024x1024",
                    "steps": 50,
                    "guidanceScale": 4.0,
                    "count": 1,
                    "sampler": "default",
                    "scheduler": "default"
                },
                "limits": {
                    "resolutions": ["512x512", "768x768", "1024x1024", "1280x720", "720x1280"],
                    "minDimension": 512,
                    "maxDimension": 2048,
                    "requiresDimensionsMultipleOf": 16,
                    "count": [1, 2, 4],
                    "samplers": [
                        "default",
                        "euler",
                        "euler_ancestral",
                        "heun",
                        "dpmpp_2m",
                        "uni_pc",
                        "unsupported_phantom_solver"
                    ],
                    "schedulers": [
                        "default",
                        "normal",
                        "simple",
                        "karras",
                        "beta",
                        "unsupported_phantom_sched"
                    ]
                },
                "loraCompatibility": {
                    "families": ["z-image"],
                    "types": ["style", "enhance", "character"]
                },
                "mlx": {
                    "standardTierLayout": true,
                    "quantize": 4
                },
                "candle": {
                    "standardTierLayout": true
                },
                "ui": {
                    "label": "PAT-3 Demo Z-Image",
                    "description": "Existing-class z-image fixture for PAT-3 zero-code-edit verification.",
                    "promptGuide": "prompt-guides/z-image.md"
                }
            }
        ]
    }))
    .expect("serialize product manifest fixture")
}

/// 2-anchor-per-tier `evidence.json` fixture (standing rule
/// `ios_evidence_is_two_anchors_plus_derivation_not_a_grid`): lowest (`512x512`) and highest
/// (`1024x1024`) supported resolution anchors per tier (`q4`, `q8`, `bf16`), without executing a
/// Cartesian resolution grid.
fn pat3_two_anchor_evidence_json() -> String {
    let make_anchor = |tier: &str, edge: u32, peak_bytes: u64, resident_bytes: u64| {
        json!({
            "abi": 3,
            "loadShape": "eager_materialization",
            "fingerprint": "pat3-demo-z-image-mlx-v1",
            "provider": PAT3_MODEL_ID,
            "tier": tier,
            "mode": "text_to_image",
            "overlay": "none",
            "geometry": {
                "width": edge,
                "height": edge,
                "batch": 1,
                "frames": 1
            },
            "rung": "resident",
            "parameters": {},
            "measuredPeakBytes": peak_bytes,
            "measuredResidentBytes": resident_bytes,
            "provenance": "two-anchor-tier-measurement"
        })
    };

    serde_json::to_string(&json!({
        PAT3_MODEL_ID: {
            "mlx": {
                "minMemoryGb": 24,
                "measured": true,
                "calibrations": [
                    // q4: two anchors (512^2 low, 1024^2 high)
                    make_anchor("q4", 512, 10 * GIB, 6 * GIB),
                    make_anchor("q4", 1024, 18 * GIB, 6 * GIB),
                    // q8: two anchors (512^2 low, 1024^2 high)
                    make_anchor("q8", 512, 15 * GIB, 11 * GIB),
                    make_anchor("q8", 1024, 23 * GIB, 11 * GIB),
                    // bf16: two anchors (512^2 low, 1024^2 high)
                    make_anchor("bf16", 512, 24 * GIB, 20 * GIB),
                    make_anchor("bf16", 1024, 32 * GIB, 20 * GIB)
                ],
                "memoryStrategyContract": {
                    "abi": 1,
                    "provider": PAT3_MODEL_ID,
                    "implementations": [
                        {
                            "rung": "bounded_decode",
                            "fingerprint": "pat3-demo-z-image-mlx-v1",
                            "tiers": ["bf16", "q4", "q8"],
                            "modes": ["text_to_image"],
                            "overlays": ["none", "lora"],
                            "engagedRungs": ["resident", "bounded_decode"],
                            "parameters": {
                                "decodeTileEdge": 512,
                                "decodeOverlap": 64
                            },
                            "parameterRanges": {
                                "decodeTileEdges": [2048, 768, 512, 256],
                                "decodeOverlaps": [256, 64]
                            }
                        },
                        {
                            "rung": "bounded_attention",
                            "fingerprint": "pat3-demo-z-image-mlx-v1",
                            "tiers": ["bf16", "q4", "q8"],
                            "modes": ["text_to_image"],
                            "overlays": ["none", "lora"],
                            "engagedRungs": ["resident", "bounded_decode", "bounded_attention"],
                            "parameters": {
                                "decodeTileEdge": 512,
                                "decodeOverlap": 64,
                                "attentionChunkSize": 67_108_864u64
                            },
                            "parameterRanges": {
                                "decodeTileEdges": [2048, 768, 512, 256],
                                "decodeOverlaps": [256, 64],
                                "attentionChunkSizes": [67_108_864u64]
                            }
                        }
                    ]
                }
            },
            "candle": {
                "supportsSequentialOffload": true,
                "minMemoryGb": 24,
                "vramGbByTier": { "q4": 20.0, "q8": 25.0, "bf16": 34.0 },
                "vramMeasuredPixels": 1_048_576u64,
                "sequentialPeakGb": { "q4": 12.0, "q8": 16.0, "bf16": 22.0 },
                "measured": true
            },
            "downloads": [
                {
                    "provider": "huggingface",
                    "repo": PAT3_REPO,
                    "revision": PAT3_REVISION,
                    "variant": "q4",
                    "files": ["q4/*"],
                    "footprint": {
                        "residentMemoryBytes": 6 * GIB,
                        "peakMemoryBytes": 18 * GIB,
                        "measuredPixels": 1_048_576u64
                    }
                }
            ]
        }
    }))
    .expect("serialize 2-anchor evidence fixture")
}

fn pat3_route_policy_json() -> String {
    serde_json::to_string(&json!({
        "schemaVersion": 1,
        "image": [
            {
                "id": PAT3_MODEL_ID,
                "mlxRouted": true,
                "candleRouted": true,
                "candleQuant": true,
                "candleLora": true,
                "candleQuantLora": true
            }
        ],
        "video": []
    }))
    .expect("serialize route policy fixture")
}

fn pat3_preview_support_json() -> String {
    serde_json::to_string(&json!({
        "version": 1,
        "models": {
            PAT3_MODEL_ID: {
                "mlx": true,
                "candle": true
            }
        }
    }))
    .expect("serialize preview support fixture")
}

/// Linearly interpolate an intermediate resolution peak between the two measured anchors for a
/// tier (`512x512` low anchor and `1024x1024` high anchor).
fn interpolate_two_anchor_peak(
    calibrations: &[serde_json::Map<String, Value>],
    tier: &str,
    target_pixels: u64,
) -> u64 {
    let mut anchors: Vec<(u64, u64)> = calibrations
        .iter()
        .filter(|entry| entry.get("tier").and_then(Value::as_str) == Some(tier))
        .map(|entry| {
            let geom = entry["geometry"].as_object().expect("anchor geometry");
            let w = geom["width"].as_u64().expect("anchor width");
            let h = geom["height"].as_u64().expect("anchor height");
            let peak = entry["measuredPeakBytes"]
                .as_u64()
                .expect("anchor measuredPeakBytes");
            (w * h, peak)
        })
        .collect();
    anchors.sort_by_key(|&(px, _)| px);
    assert_eq!(
        anchors.len(),
        2,
        "PAT-3 standing rule requires exactly two measured anchors per tier ({tier})"
    );
    let (low_px, low_peak) = anchors[0];
    let (high_px, high_peak) = anchors[1];
    assert!(
        (low_px..=high_px).contains(&target_pixels),
        "target pixels {target_pixels} outside measured anchor span [{low_px}, {high_px}]"
    );
    let span_px = (high_px - low_px) as f64;
    let t = (target_pixels - low_px) as f64 / span_px;
    let delta = (high_peak - low_peak) as f64;
    low_peak + (t * delta).round() as u64
}

fn pat3_memory_contract_for(route_id: &str) -> MemoryProviderContract {
    let mut contract = MemoryProviderContract::compatibility_default(
        route_id,
        MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
    );
    contract.lifecycle.decode_tiling = true;
    contract.lifecycle.attention_chunking = true;
    for (strategy, ranges) in [
        (
            MemoryStrategy::BoundedDecode,
            MemoryParameterRanges {
                decode_tile_edges: vec![2048, 768, 512, 256],
                decode_overlaps: vec![256, 64],
                ..Default::default()
            },
        ),
        (
            MemoryStrategy::BoundedAttention,
            MemoryParameterRanges {
                decode_tile_edges: vec![2048, 768, 512, 256],
                decode_overlaps: vec![256, 64],
                attention_chunk_sizes: vec![64 * 1024 * 1024],
                ..Default::default()
            },
        ),
    ] {
        let cap = contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == strategy)
            .expect("strategy declared in compatibility_default");
        cap.support = MemoryStrategySupport::Implemented;
        cap.parameters = ranges;
    }
    contract
}

#[test]
fn sw7066_pat3_assemble_project_validate_and_admit_new_model_in_existing_class() {
    // 1. Validate the 2-anchor-per-tier evidence fixture against the product manifest with the
    //    real build-time validator (zero changes to evidence.rs).
    let products_str = pat3_product_manifest_json();
    let products_doc: Value = serde_json::from_str(&products_str).expect("parse products json");
    let evidence_str = pat3_two_anchor_evidence_json();
    validate_evidence_document(&evidence_str, &products_doc)
        .expect("2-anchor-per-tier PAT-3 evidence fixture must pass build-time validator");

    // 2. Assemble the complete ModelSpec from data-only inputs (sga.capabilities/2 + product
    //    manifest + 2-anchor evidence + route policy + preview support) with ZERO edits to
    //    assemble.rs or sceneworks-core/src/.
    let policy_str = pat3_route_policy_json();
    let preview_str = pat3_preview_support_json();
    let mlx_sga = pat3_sga_export_json("mlx");
    let candle_sga = pat3_sga_export_json("candle");

    let specs = assemble(
        &products_str,
        &evidence_str,
        &policy_str,
        &preview_str,
        &[("mlx", &mlx_sga), ("candle", &candle_sga)],
    )
    .expect("assemble must build a complete ModelSpec for unseen existing-class model");

    let spec = specs
        .get(PAT3_MODEL_ID)
        .expect("assembled registry must contain pat3_demo_z_image");

    assert_eq!(spec.product.id, PAT3_MODEL_ID);
    assert_eq!(spec.product.family, "z-image");
    assert_eq!(spec.product.model_type, "image");
    assert!(matches!(
        spec.routing,
        Some(RoutePolicy::Image {
            mlx_routed: true,
            candle_routed: true,
            candle_quant: true,
            candle_lora: true,
            candle_quant_lora: true,
        })
    ));
    assert_eq!(spec.preview_by_backend.get("mlx"), Some(&true));
    assert_eq!(spec.preview_by_backend.get("candle"), Some(&true));
    assert_eq!(spec.routes["mlx"].id, PAT3_MODEL_ID);
    assert_eq!(spec.routes["candle"].id, PAT3_MODEL_ID);
    assert_eq!(spec.routes["mlx"].family, "z-image");
    assert_eq!(spec.features.get("low_res_start"), Some(&true));
    assert_eq!(spec.features.get("bounded_decode"), Some(&true));
    assert_eq!(spec.features.get("bounded_attention"), Some(&true));
    assert!(spec.feature_details.contains_key("low_res_start"));
    assert_eq!(
        spec.pag
            .as_ref()
            .map(|pag| (pag.num_blocks, pag.block_domain.as_str())),
        Some((30, "layers"))
    );

    // Unsupported phantom solver/scheduler from product limits must be stripped against
    // sga.capabilities/2 automatically by assemble().
    let samplers: Vec<&str> = spec.product.fields["limits"]["samplers"]
        .as_array()
        .expect("limits.samplers")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(samplers.contains(&"euler"));
    assert!(samplers.contains(&"dpmpp_2m"));
    assert!(
        !samplers.contains(&"unsupported_phantom_solver"),
        "assemble must filter out samplers not advertised by sga.capabilities/2"
    );
    let schedulers: Vec<&str> = spec.product.fields["limits"]["schedulers"]
        .as_array()
        .expect("limits.schedulers")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(schedulers.contains(&"normal"));
    assert!(schedulers.contains(&"karras"));
    assert!(
        !schedulers.contains(&"unsupported_phantom_sched"),
        "assemble must filter out schedulers not advertised by sga.capabilities/2"
    );

    // 3. Verify ModelSpec::project(...) emits the exact JSON payload consumed by Web UI and
    //    shared request validation.
    let projected = spec.project(None);
    assert_eq!(projected["id"], PAT3_MODEL_ID);
    assert_eq!(projected["family"], "z-image");
    assert_eq!(projected["defaults"]["steps"], 50);
    assert_eq!(projected["defaults"]["guidanceScale"], 4.0);
    assert_eq!(projected["defaults"]["resolution"], "1024x1024");
    assert_eq!(projected["limits"]["minDimension"], 512);
    assert_eq!(projected["limits"]["maxDimension"], 2048);
    assert_eq!(projected["limits"]["requiresDimensionsMultipleOf"], 16);
    assert_eq!(projected["features"]["low_res_start"], true);
    assert_eq!(projected["pag"]["numBlocks"], 30);
    assert_eq!(projected["mlx"]["minMemoryGb"], 24);
    assert_eq!(projected["candle"]["vramGbByTier"]["q4"], 20.0);
    assert_eq!(
        projected["downloads"][0]["footprint"]["peakMemoryBytes"],
        18 * GIB
    );

    // User override changes display name only while preserving immutable evidence/features.
    let projected_user = spec.project(Some(&json!({
        "name": "Custom PAT-3 Label",
        "features": { "low_res_start": false }
    })));
    assert_eq!(projected_user["name"], "Custom PAT-3 Label");
    assert_eq!(
        projected_user["features"]["low_res_start"], true,
        "author choice must never forge or overwrite compiled feature facts"
    );

    // Shared request validation accepts valid requests (including lowResStart) and refuses
    // unsupported sampler values against the projected spec with zero edits to validation code.
    let valid_payload = json!({
        "projectId": "proj-pat3",
        "model": PAT3_MODEL_ID,
        "prompt": "sunlit mountain observatory",
        "width": 768,
        "height": 768,
        "advanced": {
            "steps": 30,
            "guidanceScale": 4.0,
            "sampler": "euler",
            "scheduler": "karras",
            "lowResStart": { "version": 1, "k": 4, "scale": 0.5 }
        }
    });
    crate::request_validation::validate(
        "image",
        valid_payload.as_object().unwrap(),
        projected.as_object().unwrap(),
    )
    .expect("shared request validation must accept valid PAT-3 model payload");

    let bad_sampler_payload = json!({
        "projectId": "proj-pat3",
        "model": PAT3_MODEL_ID,
        "prompt": "sunlit mountain observatory",
        "advanced": {
            "sampler": "unsupported_phantom_solver"
        }
    });
    let err = crate::request_validation::validate(
        "image",
        bad_sampler_payload.as_object().unwrap(),
        projected.as_object().unwrap(),
    )
    .expect_err("shared request validation must reject filtered sampler");
    assert_eq!(err.field, "advanced.sampler");

    // 4. Derive intermediate 768x768 peak from the two measured q4 anchors (512^2 -> 10 GiB,
    //    1024^2 -> 18 GiB). 768^2 = 589_824 px sits at t = (589824 - 262144) / (1048576 - 262144)
    //    = 327680 / 786432 = 5/12 of the span -> ~13.33 GiB.
    let mlx_calibrations = spec.evidence["mlx"]
        .calibrations
        .as_ref()
        .expect("assembled mlx 2-anchor calibrations");
    let estimated_768_peak = interpolate_two_anchor_peak(mlx_calibrations, "q4", 768 * 768);
    assert!(
        estimated_768_peak > 13 * GIB && estimated_768_peak < 14 * GIB,
        "expected interpolated 768x768 peak between 13 and 14 GiB, got {estimated_768_peak}"
    );
    // All three tiers have exactly two measured anchors (low + high).
    for tier in ["q4", "q8", "bf16"] {
        let low = interpolate_two_anchor_peak(mlx_calibrations, tier, 512 * 512);
        let high = interpolate_two_anchor_peak(mlx_calibrations, tier, 1024 * 1024);
        assert!(high > low, "tier {tier} high anchor must exceed low anchor");
    }

    // 5. Run AdmissionPipeline::admit_plan_with_registry (Plan) AND AdmissionPipeline::admit_run
    //    (Run) over the assembled ModelSpec + 2-anchor interpolated demand + FeatureRegistry +
    //    MemoryProviderContract with ZERO changes to admission/.
    let feature_registry = FeatureRegistry::with_specs(vec![
        Box::new(BoundedDecodeFeature),
        Box::new(BoundedAttentionFeature),
        Box::new(Pat3ExcludedRecipeFeature),
    ])
    .expect("build FeatureRegistry");

    let route_structure = FeatureRouteStructure {
        route_id: PAT3_MODEL_ID.to_owned(),
        family: spec.routes["mlx"].family.clone(),
        backend: "mlx".to_owned(),
        modality: Modality::Image,
        is_diffusion_route: true,
        has_render_plan: true,
        has_packed_image_trajectory: true,
        supports_spatial_unpack_repack: true,
        supports_clean_estimate_renoise_transition: true,
        pass0_conditioning: Pass0ConditioningRequirement::NoiseStartSupported,
        supports_multiphase_denoise: false,
        supports_produced_reference_multipass: false,
        supports_expert_switching: false,
        supports_pag: spec.pag.is_some(),
        supports_nag: spec.nag.is_some(),
        supports_guidance: true,
        default_executed_steps: Some(50),
        pixel_stride: Some(16),
        token_width: Some(16),
        min_size: Some(256),
        tiling_law: Some(KL2D_16CH_TILING_LAW),
        supports_bounded_attention: true,
        streamable_block_count: Some(30),
        block_residency_windows: None,
        block_residency_unavailable_reason: None,
        block_residency_conditions: Vec::new(),
        conditioning_modules: Vec::new(),
    };
    let contract = pat3_memory_contract_for(PAT3_MODEL_ID);
    let profile = route_admission_profile(AdmissionRouteFamily::MlxImageRequest);
    let base_request = AdmissionRequest::new(
        PAT3_MODEL_ID,
        "mlx",
        "q4",
        BudgetDomain::UnifiedMemory,
        Vec::new(),
    )
    .with_profile(&profile);

    let baseline = CandidateFeature::equivalent(
        None,
        MemoryStrategy::Resident,
        MemoryStrategyParameters::default(),
        PricingPlan::single_stage(
            "denoise_baseline_768",
            MemoryPhase::Denoise,
            BudgetDomain::UnifiedMemory,
            estimated_768_peak,
            EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
            EvidenceBasis::AnchorDerived,
        ),
        "resident",
    );

    let decode_peak = estimated_768_peak - 2 * GIB;
    let attention_peak = estimated_768_peak - 4 * GIB;

    let measure_builder = |entry: &gen_core::DiscoveredEquivalentMeasure| {
        assert_eq!(entry.feature_class, FeatureClass::Equivalent);
        assert_ne!(entry.feature_id, "pat3_excluded_recipe_shortcut");
        let (reduced_peak, params) = match entry.feature_id {
            "bounded_decode" => (
                decode_peak,
                MemoryStrategyParameters {
                    decode_tile_edge: Some(512),
                    decode_overlap: Some(64),
                    ..Default::default()
                },
            ),
            "bounded_attention" => (
                attention_peak,
                MemoryStrategyParameters {
                    decode_tile_edge: Some(512),
                    decode_overlap: Some(64),
                    attention_chunk_size: Some(64 * 1024 * 1024),
                    ..Default::default()
                },
            ),
            _ => return None,
        };
        Some((
            PricingPlan::single_stage(
                format!("denoise_{}", entry.feature_id),
                MemoryPhase::Denoise,
                BudgetDomain::UnifiedMemory,
                reduced_peak,
                EvidenceCoverage::WHOLE_REQUEST_COPIED_TO_PHASES,
                EvidenceBasis::AnchorDerived,
            ),
            params,
            format!("{} via {}", entry.feature_id, entry.measure.shared_layer),
        ))
    };

    // Case A: Ample budget -> Plan admits baseline Resident (AP3 inertness) and Run confirms
    //         exact plan with unchanged digest.
    let ample_budget = Pat3MockBudget::plan_and_run(
        "mlx",
        24 * GIB,
        24 * GIB,
        MemoryCacheState::Warm,
        BudgetDomain::UnifiedMemory,
    );
    let plan_admitted = AdmissionPipeline::admit_plan_with_registry(
        &base_request,
        &feature_registry,
        &route_structure,
        baseline.clone(),
        Some(&contract),
        &ample_budget,
        measure_builder,
    )
    .admitted()
    .cloned()
    .expect("ample budget must admit baseline Resident");
    assert_eq!(plan_admitted.phase, AdmissionPhase::Plan);
    assert_eq!(plan_admitted.strategy, MemoryStrategy::Resident);
    assert_eq!(plan_admitted.selected_feature_id, None);
    assert_eq!(
        plan_admitted.skipped_non_equivalent,
        vec!["pat3_excluded_recipe_shortcut".to_owned()]
    );

    let mut run_request = base_request.clone();
    run_request.candidates = crate::admission::discover_equivalent_candidates(
        &feature_registry,
        &route_structure,
        baseline.clone(),
        Some(&contract),
        measure_builder,
    )
    .candidates;
    let run_admitted = AdmissionPipeline::admit_run(&plan_admitted, &run_request, &ample_budget)
        .admitted()
        .cloned()
        .expect("Run phase must confirm Resident when budget stays ample");
    assert_eq!(run_admitted.phase, AdmissionPhase::Run);
    assert!(!run_admitted.reselected_at_run);
    assert_eq!(run_admitted.plan_digest, plan_admitted.plan_digest);

    // Case B: Tight Plan budget (12 GiB) -> discovers and selects minimal sufficient Equivalent
    //         measure (`bounded_decode`), then tighter Run budget (10 GiB) reselects
    //         `bounded_attention` cleanly.
    let tighter_budget = Pat3MockBudget::plan_and_run(
        "mlx",
        12 * GIB,
        10 * GIB,
        MemoryCacheState::Cold,
        BudgetDomain::UnifiedMemory,
    );
    let plan_decode = AdmissionPipeline::admit_plan_with_registry(
        &base_request,
        &feature_registry,
        &route_structure,
        baseline.clone(),
        Some(&contract),
        &tighter_budget,
        measure_builder,
    )
    .admitted()
    .cloned()
    .expect("12 GiB Plan budget must admit minimal sufficient bounded_decode");
    assert_eq!(plan_decode.strategy, MemoryStrategy::BoundedDecode);
    assert_eq!(
        plan_decode.selected_feature_id.as_deref(),
        Some("bounded_decode")
    );

    let run_reselected = AdmissionPipeline::admit_run(&plan_decode, &run_request, &tighter_budget)
        .admitted()
        .cloned()
        .expect("10 GiB Run budget must reselect stronger Equivalent bounded_attention");
    assert_eq!(run_reselected.phase, AdmissionPhase::Run);
    assert!(run_reselected.reselected_at_run);
    assert_eq!(run_reselected.strategy, MemoryStrategy::BoundedAttention);
    assert_eq!(
        run_reselected.selected_feature_id.as_deref(),
        Some("bounded_attention")
    );

    let mut stamped = JsonObject::new();
    stamp_memory_decision(&mut stamped, &run_reselected);
    assert_eq!(
        memory_decision_rung(&stamped).as_deref(),
        Some(strategy_rung_key(MemoryStrategy::BoundedAttention))
    );
    assert_eq!(
        stamped[MEMORY_STRATEGY_KEY]["selectedFeatureId"],
        json!("bounded_attention")
    );

    // Case C: Below-minimum budget (8 GiB) -> refuses cleanly above budget with typed refusal.
    let impossible_budget = Pat3MockBudget::plan_and_run(
        "mlx",
        8 * GIB,
        8 * GIB,
        MemoryCacheState::Cold,
        BudgetDomain::UnifiedMemory,
    );
    let refusal = match AdmissionPipeline::admit_plan_with_registry(
        &base_request,
        &feature_registry,
        &route_structure,
        baseline,
        Some(&contract),
        &impossible_budget,
        measure_builder,
    ) {
        AdmissionDecision::Refuse(refusal) => refusal,
        other => panic!("expected typed AdmissionDecision::Refuse above budget, got {other:?}"),
    };
    assert_eq!(refusal.reason_code, "insufficient_memory");
    assert_eq!(refusal.admission_phase, AdmissionPhase::Plan);
    assert_eq!(refusal.available_bytes, 8 * GIB);
    assert!(refusal.needed_bytes > 8 * GIB);
    assert!(
        refusal.tried_tiers.iter().any(|t| t == "bounded_attention"),
        "refusal must record tried equivalent rungs: {:?}",
        refusal.tried_tiers
    );
    assert!(!refusal.suggestions.is_empty());

    // Sanity: verify `BTreeMap` projection keeps deterministic key ordering for Web UI fixtures.
    let projected_map: BTreeMap<String, Value> =
        serde_json::from_value(projected).expect("projected model is JSON object");
    assert!(projected_map.contains_key("limits"));
    assert!(projected_map.contains_key("defaults"));
    assert!(projected_map.contains_key("features"));
    let _ = MIB;
}
