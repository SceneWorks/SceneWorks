use super::{
    flux2_mlx_eligible, flux_mlx_eligible, image_job_is_mlx_eligible, image_request_mlx_eligible,
    instantid_mlx_eligible, model_mac_support, qwen_edit_mlx_eligible, qwen_image_2_1_mlx_eligible,
    qwen_mlx_eligible, realvisxl_lightning_mlx_lane, sdxl_control_mlx_candidate, sdxl_mlx_eligible,
    sdxl_mlx_lane, video_job_is_mlx_eligible, video_mode_is_mlx_eligible, worker_supports_job,
    z_image_mlx_eligible, JobSnapshot, MlxSdxlLane, WorkerSnapshot, CANDLE_ROUTED_MODELS,
    CANDLE_VIDEO_ROUTED_MODELS, MLX_ROUTED_MODELS, VIDEO_MLX_ROUTED_MODELS,
};
use serde_json::{json, Map, Value};

fn object(value: Value) -> Map<String, Value> {
    value.as_object().expect("test value is an object").clone()
}

fn image_generate_job(payload: Value) -> JobSnapshot {
    serde_json::from_value(json!({
        "id": "job_imported_krea",
        "type": "image_generate",
        "status": "queued",
        "payload": payload,
        "result": {},
        "requestedGpu": "auto",
        "progress": 0,
        "stage": "queued",
        "message": "",
        "attempts": 1,
        "cancelRequested": false,
        "createdAt": "2026-07-23T00:00:00Z",
        "updatedAt": "2026-07-23T00:00:00Z"
    }))
    .expect("valid image job")
}

fn video_job(job_type: &str, payload: Value) -> JobSnapshot {
    serde_json::from_value(json!({
        "id": "job_video_ltx_ic",
        "type": job_type,
        "status": "queued",
        "payload": payload,
        "result": {},
        "requestedGpu": "auto",
        "progress": 0,
        "stage": "queued",
        "message": "",
        "attempts": 1,
        "cancelRequested": false,
        "createdAt": "2026-07-23T00:00:00Z",
        "updatedAt": "2026-07-23T00:00:00Z"
    }))
    .expect("valid video job")
}

fn person_replace_job(payload: Value) -> JobSnapshot {
    video_job("person_replace", payload)
}

fn mlx_worker() -> WorkerSnapshot {
    serde_json::from_value(json!({
        "id": "worker_mlx",
        "gpuId": "mlx",
        "status": "idle",
        "capabilities": ["gpu", "image_generate"],
        "loadedModels": [],
        "registeredAt": "2026-07-23T00:00:00Z",
        "lastSeenAt": "2026-07-23T00:00:00Z"
    }))
    .expect("valid MLX worker")
}

#[test]
fn imported_krea_family_plain_single_file_job_is_mlx_eligible() {
    let plain = json!({
        "projectId": "project_1",
        "model": "kreamania_variant4",
        "prompt": "a red fox",
        "modelManifestEntry": {
            "family": "krea_2",
            "importSourceShape": "transformer_file",
            "paths": { "model": "/app/models/imports/kreamania_variant4" }
        }
    });

    assert!(
        !MLX_ROUTED_MODELS.contains(&"kreamania_variant4"),
        "the builtin id table must not accidentally contain the imported id"
    );
    assert!(
        image_request_mlx_eligible(
            "kreamania_variant4",
            plain.as_object().expect("payload object")
        ),
        "the public MLX predicate must apply the imported-family fallback"
    );
    let job = image_generate_job(plain.clone());
    assert!(
        image_job_is_mlx_eligible(&job),
        "the full scheduler must claim a novel imported id through family routing"
    );
    assert!(
        worker_supports_job(&mlx_worker(), &job),
        "an MLX worker must claim the imported family-routed job"
    );

    // On MLX the imported native loader takes adapters (inference #211), so a LoRA t2i job
    // (sc-14111), an img2img job (sc-14071), and the Kontext edit surface (sc-14119) are all
    // claim-eligible via the family fallback.
    let entry = json!({
        "family": "krea_2",
        "importSourceShape": "transformer_file",
        "paths": { "model": "/app/models/imports/kreamania_variant4" }
    });
    for (label, extra) in [
        ("lora t2i", json!({ "loras": [{ "id": "adapter_1" }] })),
        ("img2img", json!({ "referenceAssetId": "reference_1" })),
        (
            "edit",
            json!({ "mode": "edit_image", "sourceAssetId": "source_1" }),
        ),
        (
            "multi-reference edit",
            json!({ "mode": "edit_image", "referenceAssetIds": ["scene_1", "person_1"] }),
        ),
        (
            "multi-phase",
            json!({
                "loras": [{ "id": "adapter_1" }],
                "advanced": { "phases": [{ "steps": 4, "loras": [{ "index": 0, "weight": 0.8 }] }] }
            }),
        ),
    ] {
        let mut payload = json!({ "model": "kreamania_variant4", "prompt": "a red fox" });
        payload
            .as_object_mut()
            .unwrap()
            .insert("modelManifestEntry".to_owned(), entry.clone());
        payload
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        assert!(
            image_job_is_mlx_eligible(&image_generate_job(payload)),
            "{label} imported job must be MLX-eligible via the adapter-capable family fallback"
        );
    }

    // A strict-pose set is now served too: the trained pose control branch folds onto the
    // file-loaded imported DiT (`load_control_from_native_dit_file`), so a same-shape Krea
    // fine-tune renders pose-locked sets exactly as the builtin Turbo base does.
    assert!(image_job_is_mlx_eligible(&image_generate_job(json!({
        "model": "kreamania_variant4",
        "advanced": { "poses": [{ "id": "pose_1" }] },
        "modelManifestEntry": {
            "family": "krea_2",
            "importSourceShape": "transformer_file",
            "paths": { "model": "/app/models/imports/kreamania_variant4" }
        }
    }))));
    assert!(!image_job_is_mlx_eligible(&image_generate_job(json!({
        "model": "kreamania_variant4",
        "advanced": {
            "poses": [{ "id": "pose_1" }],
            "controlMode": "canny"
        },
        "modelManifestEntry": {
            "family": "krea_2",
            "importSourceShape": "transformer_file",
            "paths": { "model": "/app/models/imports/kreamania_variant4" }
        }
    }))));
    // A control map/mode is material intent, never a hint from which to invent Pose. Without a
    // non-empty pose set it must not flatten into the Generate operation; with the exact registered
    // Krea Pose shape it remains admitted so the worker can consume `controlImage` verbatim.
    for advanced in [
        json!({ "controlImage": "control_1" }),
        json!({ "controlMode": "pose" }),
        json!({ "controlMode": " canny " }),
    ] {
        assert!(!image_job_is_mlx_eligible(&image_generate_job(json!({
            "model": "kreamania_variant4",
            "advanced": advanced,
            "modelManifestEntry": {
                "family": "krea_2",
                "importSourceShape": "transformer_file",
                "paths": { "model": "/app/models/imports/kreamania_variant4" }
            }
        }))));
    }
    assert!(image_job_is_mlx_eligible(&image_generate_job(json!({
        "model": "kreamania_variant4",
        "advanced": {
            "poses": [{ "id": "pose_1" }],
            "controlImage": "control_1",
            "controlMode": "pose"
        },
        "modelManifestEntry": {
            "family": "krea_2",
            "importSourceShape": "transformer_file",
            "paths": { "model": "/app/models/imports/kreamania_variant4" }
        }
    }))));
    for advanced in [
        json!({ "controlImage": null }),
        json!({ "controlMode": "  " }),
    ] {
        assert!(image_job_is_mlx_eligible(&image_generate_job(json!({
            "model": "kreamania_variant4",
            "advanced": advanced,
            "modelManifestEntry": {
                "family": "krea_2",
                "importSourceShape": "transformer_file",
                "paths": { "model": "/app/models/imports/kreamania_variant4" }
            }
        }))));
    }
    // A shape the pose render loop would silently drop (the plural edit reference set) and a
    // manifest entry with no installed path stay ineligible.
    assert!(!image_job_is_mlx_eligible(&image_generate_job(json!({
        "model": "kreamania_variant4",
        "referenceAssetIds": ["reference_1"],
        "advanced": { "poses": [{ "id": "pose_1" }] },
        "modelManifestEntry": {
            "family": "krea_2",
            "importSourceShape": "transformer_file",
            "paths": { "model": "/app/models/imports/kreamania_variant4" }
        }
    }))));
    assert!(!image_job_is_mlx_eligible(&image_generate_job(json!({
        "model": "kreamania_variant4",
        "modelManifestEntry": {
            "family": "krea_2",
            "importSourceShape": "transformer_file"
        }
    }))));
    assert!(!image_job_is_mlx_eligible(&image_generate_job(json!({
        "model": "kreamania_variant4",
        "modelManifestEntry": {
            "family": "krea_2",
            "importSourceShape": "fused_checkpoint",
            "paths": { "model": "/app/models/imports/kreamania_variant4" }
        }
    }))));
}

#[test]
fn z_image_plain_txt2img_is_eligible() {
    assert!(z_image_mlx_eligible(&object(
        json!({ "prompt": "a misty fjord" })
    )));
    assert!(z_image_mlx_eligible(&Map::new()));
}

#[test]
fn sana_variants_accept_single_reference_img2img_and_reject_malformed_shapes() {
    for model in ["sana_1600m", "sana_sprint_1600m"] {
        assert!(image_request_mlx_eligible(
            model,
            &object(json!({ "prompt": "p" }))
        ));
        assert!(image_request_mlx_eligible(
            model,
            &object(json!({ "referenceAssetId": "reference-1", "advanced": { "strength": 0.5 } }))
        ));
        for bits in [4, 8] {
            assert!(
                image_request_mlx_eligible(
                    model,
                    &object(
                        json!({ "referenceAssetId": "reference-1", "advanced": { "mlxQuantize": bits } })
                    )
                ),
                "{model} must preserve supported MLX Q{bits} selection"
            );
        }
        assert!(image_request_mlx_eligible(
            model,
            &object(json!({ "advanced": { "mlxQuantize": " 4 " } }))
        ));
        for empty_carriers in [
            json!({ "controls": [], "controlnets": [], "referenceAssetIds": [] }),
            // sc-19712 F-1: the API normalizes every unset optional asset carrier to an explicit
            // `null` before storing the job, so this is the shape EVERY real SANA text-to-image
            // submission arrives in. Reading it as "not a valid reference" made the job
            // unclaimable by any MLX worker.
            json!({ "referenceAssetId": null, "prompt": "p" }),
            // sc-20525: a BLANK id is the same "not supplied" encoding — the worker already treats
            // it as absent, and the Candle twin routes it to plain txt2img. Failing it closed here
            // only made the same payload unclaimable on Mac.
            json!({ "referenceAssetId": " ", "prompt": "p" }),
            json!({
                "referenceAssetId": "reference-1",
                "controls": null,
                "controlnets": [],
                "referenceAssetIds": [],
                "loras": [],
                "sourceAssetId": " ",
                "maskAssetId": null,
                "advanced": {
                    "strength": 0.5,
                    "poses": [],
                    "phases": null,
                    "controlMode": null,
                    "controlImage": null,
                    "controlScale": null,
                    "controlWeights": null,
                    "convRot": null,
                    "quantTier": null,
                    "mlxQuantize": null
                }
            }),
        ] {
            assert!(
                image_request_mlx_eligible(model, &object(empty_carriers.clone())),
                "{model} empty/null optional carriers preserve txt2img/img2img: {empty_carriers}"
            );
        }
        for malformed in [
            json!({ "mode": "edit_image", "sourceAssetId": "source-1" }),
            json!({ "referenceAssetIds": ["reference-1"] }),
            json!({ "referenceAssetId": 7 }),
            json!({ "referenceAssetId": { "id": "reference-1" } }),
            json!({ "referenceAssetId": ["reference-1"] }),
            json!({ "referenceAssetId": "reference-1", "sourceAssetId": "source-1" }),
            json!({ "referenceAssetId": "reference-1", "maskAssetId": "mask-1" }),
            json!({ "referenceAssetId": "reference-1", "loras": [{ "id": "lora-1" }] }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "poses": [{}] } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "phases": [{}] } }),
            json!({ "referenceAssetId": "reference-1", "referenceAssetIds": [7] }),
            json!({ "referenceAssetId": "reference-1", "referenceAssetIds": 7 }),
            json!({ "referenceAssetId": "reference-1", "controls": [{}] }),
            json!({ "referenceAssetId": "reference-1", "controls": 7 }),
            json!({ "referenceAssetId": "reference-1", "controlnets": [{}] }),
            json!({ "referenceAssetId": "reference-1", "controlnets": "invalid" }),
            json!({ "referenceAssetId": "reference-1", "loras": 7 }),
            json!({ "referenceAssetId": "reference-1", "sourceAssetId": 7 }),
            json!({ "referenceAssetId": "reference-1", "maskAssetId": {} }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "poses": 7 } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "phases": {} } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "controlMode": "canny" } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "controlImage": "control-1" } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "controlScale": 0.9 } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "controlWeights": { "overlayId": "overlay-1" } } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "convRot": true } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "quantTier": "nvfp4" } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "mlxQuantize": {} } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "mlxQuantize": true } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "mlxQuantize": 4.5 } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "mlxQuantize": "q4" } }),
            json!({ "referenceAssetId": "reference-1", "advanced": { "mlxQuantize": [] } }),
            json!({ "referenceAssetId": "reference-1", "advanced": 7 }),
        ] {
            assert!(
                !image_request_mlx_eligible(model, &object(malformed.clone())),
                "{model} malformed img2img shape must reject: {malformed}"
            );
        }
    }
}

#[test]
fn z_image_edit_mode_with_source_is_eligible() {
    // epic 3529: img2img-edit (sourceAssetId) now routes to MLX via the engine's
    // `Conditioning::Reference` img2img path.
    assert!(z_image_mlx_eligible(&object(json!({
        "mode": "edit_image",
        "sourceAssetId": "asset_1"
    }))));
}

#[test]
fn z_image_edit_mode_without_source_is_not_eligible() {
    // An edit with nothing to edit (no/blank sourceAssetId) stays off MLX.
    assert!(!z_image_mlx_eligible(&object(
        json!({ "mode": "edit_image" })
    )));
    assert!(!z_image_mlx_eligible(&object(json!({
        "mode": "edit_image",
        "sourceAssetId": "   "
    }))));
}

#[test]
fn z_image_reference_without_poses_is_eligible() {
    // sc-3619: reference-identity img2img-init (no pose) now routes to MLX — the
    // base engine already supports the plain img2img path, and torch dropped the
    // reference entirely (it was a no-op on the fallback).
    assert!(z_image_mlx_eligible(&object(
        json!({ "referenceAssetId": "asset_1" })
    )));
    // Empty/whitespace reference id is treated as absent → plain txt2img, eligible.
    assert!(z_image_mlx_eligible(&object(
        json!({ "referenceAssetId": "   " })
    )));
    // A reference with empty poses is still reference-only → eligible (not the
    // pose tier, which needs a non-empty pose set).
    assert!(z_image_mlx_eligible(&object(json!({
        "referenceAssetId": "asset_1",
        "advanced": { "poses": [] }
    }))));
}

#[test]
fn z_image_reference_with_poses_stays_on_mlx() {
    // The strict pose ControlNet tier lives only on MLX, so a reference+pose
    // job must route to the mlx worker; a generic claimant could otherwise drop the poses.
    assert!(z_image_mlx_eligible(&object(json!({
        "referenceAssetId": "asset_1",
        "advanced": { "poses": [{ "id": "pose_1" }] }
    }))));
}

#[test]
fn z_image_peft_lokr_and_thirdparty_lycoris_both_route_mlx() {
    // SceneWorks peft LoKr applies natively on the MLX Z-Image path → eligible.
    assert!(z_image_mlx_eligible(&object(json!({
        "loras": [{ "path": "a.safetensors", "networkType": "lokr" }]
    }))));
    // Third-party LyCORIS now applies via the core MLX loader (epic 3641) → MLX too.
    assert!(z_image_mlx_eligible(&object(json!({
        "loras": [{ "path": "b.safetensors", "networkType": "lycoris" }]
    }))));
}

#[test]
fn flux_plain_txt2img_is_eligible() {
    assert!(flux_mlx_eligible(&object(json!({ "prompt": "a red fox" }))));
    assert!(flux_mlx_eligible(&Map::new()));
    // A LoRA is fine on the MLX flux path (engine applies LoRA + peft LoKr).
    assert!(flux_mlx_eligible(&object(json!({
        "loras": [{ "path": "a.safetensors", "networkType": "lora" }]
    }))));
}

#[test]
fn flux_reference_is_eligible() {
    // Reference (XLabs IP-Adapter, epic 3621) now routes to MLX on both variants —
    // the Rust engine has no diffusers schnell limitation.
    assert!(flux_mlx_eligible(&object(
        json!({ "referenceAssetId": "asset_1" })
    )));
    // A reference + LoRA is still fine.
    assert!(flux_mlx_eligible(&object(json!({
        "referenceAssetId": "asset_1",
        "loras": [{ "networkType": "lora" }]
    }))));
}

#[test]
fn flux_only_edit_falls_back_lycoris_routes_mlx() {
    // edit_image (no FLUX.1 edit on any platform — future Kontext) is the only fall-back.
    assert!(!flux_mlx_eligible(&object(json!({ "mode": "edit_image" }))));
    // Third-party LyCORIS now applies via the core MLX loader (epic 3641) → MLX.
    assert!(flux_mlx_eligible(&object(json!({
        "loras": [{ "networkType": "lycoris" }]
    }))));
    // Reference + a LyCORIS LoRA also routes MLX now.
    assert!(flux_mlx_eligible(&object(json!({
        "referenceAssetId": "asset_1",
        "loras": [{ "networkType": "lycoris" }]
    }))));
}

#[test]
fn qwen_plain_txt2img_is_eligible() {
    assert!(qwen_mlx_eligible(&object(json!({ "prompt": "a red fox" }))));
    // A negative prompt + LoRA are fine on the MLX qwen path (true CFG + LoRA wired).
    assert!(qwen_mlx_eligible(&object(json!({
        "negativePrompt": "blurry",
        "loras": [{ "networkType": "lokr" }]
    }))));
}

#[test]
fn qwen_edit_reference_falls_back_but_pose_and_lycoris_route_mlx() {
    assert!(!qwen_mlx_eligible(&object(json!({ "mode": "edit_image" }))));
    assert!(!qwen_mlx_eligible(&object(
        json!({ "referenceAssetId": "asset_1" })
    )));
    // Strict pose ControlNet (sc-2291 / sc-3575) routes to MLX, even if a reference is
    // present; the strict-pose tier is pose-from-prompt and ignores the reference.
    assert!(qwen_mlx_eligible(&object(json!({
        "advanced": { "poses": [{ "id": "p1" }] }
    }))));
    assert!(qwen_mlx_eligible(&object(json!({
        "referenceAssetId": "asset_1",
        "advanced": { "poses": [{ "id": "p1" }] }
    }))));
    // Third-party LyCORIS on a plain txt2img qwen job now routes MLX (epic 3641).
    assert!(qwen_mlx_eligible(&object(json!({
        "loras": [{ "networkType": "lycoris" }]
    }))));
}

/// sc-24113 (was sc-24108): the MLX worker must CLAIM a Qwen-Image 2.1 job in every shape the
/// engine can actually serve — plain text-to-image AND the ordered-reference edit — and must refuse
/// only the carriers it has no shape for.
///
/// The original assertion was "2.1 declares no conditioning, refuse everything", which was true for
/// exactly as long as that was. sc-24110 gave the engine `ConditioningKind::Reference` AND
/// `MultiReference`, and upstream ships ONE pipeline where editing is the same call with 1–10
/// ordered condition images. So references now route, and what stays refused is narrower and has
/// its own reason per carrier (mask: no mask tensor exists; pose/control: no strict-control tier).
///
/// Both halves still matter for the reason the sc-24108 version gave: an over-narrow predicate
/// leaves a job nothing can claim and it sits "Waiting for an available worker" forever (the Anima
/// defect, sc-10523) — which is why `image_request_mlx_eligible` is exercised through the public
/// entry point here, not just the predicate.
#[test]
fn qwen_image_2_1_routes_text_to_image_and_ordered_references_to_mlx() {
    assert!(MLX_ROUTED_MODELS.contains(&"qwen_image_2_1"));

    // A bare txt2img job, an explicit mode, and the legacy mode spelling all claim.
    for payload in [
        json!({}),
        json!({ "mode": "text_to_image" }),
        json!({ "mode": "image_generation" }),
        json!({ "prompt": "a lighthouse", "width": 2048, "height": 2048, "steps": 40, "seed": 7 }),
        json!({ "negativePrompt": "watermark", "advanced": { "guidanceScale": 4.0 } }),
    ] {
        assert!(
            image_request_mlx_eligible("qwen_image_2_1", &object(payload.clone())),
            "the MLX worker must claim a plain 2.1 txt2img job: {payload}"
        );
    }

    // The CONDITIONED shapes claim through the same public entry point: the Image Editor's working
    // image (`sourceAssetId`), the single-reference flows (`referenceAssetId`), the ordered 1-10
    // list (`referenceAssetIds`) that is the real multi-reference surface, and a mask — which on
    // this model is an ORDINARY ordered reference the prompt names, not a mask tensor (sc-24110).
    for payload in [
        json!({ "sourceAssetId": "src_1" }),
        json!({ "referenceAssetId": "ref_1" }),
        json!({ "referenceAssetIds": ["ref_1", "ref_2"] }),
        json!({ "maskAssetId": "mask_1" }),
        json!({ "mode": "edit_image", "sourceAssetId": "src_1", "maskAssetId": "mask_1" }),
        json!({ "mode": "edit_image", "referenceAssetIds": ["r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"] }),
        json!({ "mode": "character_image", "referenceAssetId": "ref_1" }),
    ] {
        assert!(
            image_request_mlx_eligible("qwen_image_2_1", &object(payload.clone())),
            "2.1 takes ordered references since sc-24110 and must claim: {payload}"
        );
    }

    // What is still refused, and it is a short list with a reason each.
    //
    // NOT the mask carrier — sc-24113 refused it here and sc-24110 removed that refusal. The
    // reasoning behind it was right and the conclusion was one step too far: 2.1 has no mask
    // TENSOR, which is why `Conditioning::Mask` must never be SENT, but a mask IMAGE is an
    // ordinary ordered reference the prompt names ("use the second image as a mask") — the
    // engine's own refusal text says exactly that. The carrier is admitted for DIRECT API CALLERS
    // AND WORKFLOW REPLAY; the Image Editor gates its own mask tool on `image_inpaint`, which this
    // model does not declare, so no UI path produces one here. Dropping it at the door would make
    // a legal API request unroutable. The never-send-a-Mask half is enforced where the
    // conditioning list is BUILT, in the worker.
    //
    // What remains: there is no strict-control tier for pose/ControlNet to reach, and a malformed
    // carrier fails closed rather than being read as "not supplied".
    for payload in [
        json!({ "advanced": { "poses": [{ "id": "p1" }] } }),
        json!({ "controls": [{ "kind": "canny" }] }),
        json!({ "controlnets": [{ "kind": "depth" }] }),
        json!({
            "mode": "edit_image",
            "sourceAssetId": "src_1",
            "advanced": { "poses": [{ "id": "p1" }] }
        }),
        json!({ "mode": "edit_image", "sourceAssetId": 7 }),
        json!({ "mode": "edit_image", "referenceAssetIds": "ref_1" }),
        json!({ "mode": "edit_image", "referenceAssetIds": ["ref_1", ""] }),
    ] {
        assert!(
            !qwen_image_2_1_mlx_eligible(&object(payload.clone())),
            "2.1 has no shape for this carrier and must refuse: {payload}"
        );
    }

    // An adapter is NOT a routing refusal (see the predicate's doc comment): the worker claims the
    // job and the engine returns a typed Unsupported, which is an actionable failure rather than a
    // job nothing can pick up.
    assert!(qwen_image_2_1_mlx_eligible(&object(json!({
        "loras": [{ "networkType": "lora" }]
    }))));

    // The 2512 entry is untouched by all of this — it still takes its strict-pose tier.
    assert!(qwen_mlx_eligible(&object(json!({
        "advanced": { "poses": [{ "id": "p1" }] }
    }))));
}

/// sc-24110: the reference / local-editing half of the 2.1 contract.
///
/// Upstream ships ONE pipeline — text-to-image is the call with no condition images, and edit /
/// multi-reference / local editing are the SAME call with an ordered list of 1..=10. So this pins
/// the two things the routing layer actually decides: **which shapes claim**, and **what the
/// ordered list is**. The order is semantic (the prompt template numbers the images, the size
/// fallback reads the last one, attention is block-causal), so a reordering here is a different
/// render, not a cosmetic difference — which is why it is asserted as a sequence rather than a set.
#[test]
fn qwen_image_2_1_routes_an_ordered_reference_edit_to_mlx() {
    // Every conditioned shape the Image Editor and Character Studio produce claims.
    for payload in [
        json!({ "mode": "edit_image", "sourceAssetId": "src_1" }),
        json!({ "mode": "edit_image", "referenceAssetIds": ["ref_1"] }),
        json!({ "mode": "edit_image", "sourceAssetId": "src_1", "referenceAssetIds": ["ref_1", "ref_2"] }),
        json!({ "mode": "character_image", "referenceAssetId": "ref_1" }),
        // A MASK is an ordinary ordered reference on this model, never `Conditioning::Mask` —
        // 2.1 has no mask tensor and performs no inpainting. Claiming it is the whole point.
        json!({ "mode": "edit_image", "sourceAssetId": "src_1", "maskAssetId": "mask_1" }),
        // sc-24114: the declared `image_to_image` operation under its OWN mode — a 1-reference
        // edit in upstream terms. The mode allowlist refused it on both lanes.
        json!({ "mode": "image_to_image", "referenceAssetId": "ref_1" }),
        json!({ "mode": "image_to_image", "sourceAssetId": "src_1" }),
    ] {
        assert!(
            qwen_image_2_1_mlx_eligible(&object(payload.clone())),
            "the MLX worker must claim an ordered-reference 2.1 edit: {payload}"
        );
    }

    // The CEILING is deliberately NOT a routing verdict, and neither is "a conditioned mode with
    // nothing to condition on". Both are enqueue-time 400s read from `limits.maxReferenceAssets`,
    // so exactly one place knows the number. What routing must guarantee is that a job which
    // already EXISTS stays claimable: an over-cap job refused here would sit "Waiting for an
    // available worker" forever (the Anima defect, sc-10523) instead of failing out loud in the
    // worker with the engine's own wording.
    let ids = |n: usize| -> Vec<String> { (0..n).map(|i| format!("ref_{i}")).collect() };
    for count in [1usize, 10, 11, 25] {
        assert!(
            qwen_image_2_1_mlx_eligible(&object(
                json!({ "mode": "edit_image", "referenceAssetIds": ids(count) })
            )),
            "{count} well-formed references must stay CLAIMABLE — the cap is the enqueue gate's"
        );
    }
    for payload in [
        json!({ "mode": "edit_image" }),
        json!({ "mode": "edit_image", "referenceAssetIds": [] }),
    ] {
        assert!(
            qwen_image_2_1_mlx_eligible(&object(payload.clone())),
            "an empty ordered list is the text-to-image call, which this worker serves: {payload}"
        );
    }

    // A malformed carrier fails CLOSED — never silently read as "not supplied".
    for payload in [
        json!({ "mode": "edit_image", "sourceAssetId": 7 }),
        json!({ "mode": "edit_image", "referenceAssetIds": "ref_1" }),
        json!({ "mode": "edit_image", "referenceAssetIds": ["ref_1", ""] }),
        json!({ "mode": "edit_image", "referenceAssetIds": ["ref_1", 7] }),
    ] {
        assert!(
            !qwen_image_2_1_mlx_eligible(&object(payload.clone())),
            "a malformed carrier must fail closed: {payload}"
        );
    }
}

/// The ORDER of the flattened conditioning list, pinned on its own because it is a semantic claim
/// about the render rather than a routing verdict: upstream numbers the images in the prompt
/// template (`<image1>…`), reads the LAST one for its size fallback, and attends block-causally, so
/// swapping two entries is a DIFFERENT request. Both backends and the worker's payload builder read
/// this one function, so this is the single place the order is stated.
#[test]
fn qwen_image_2_1_reference_ids_are_source_then_mask_then_submitted_order() {
    use crate::jobs_store::routing::qwen_image_2_1_reference_ids;

    assert_eq!(
        qwen_image_2_1_reference_ids(&object(json!({
            "sourceAssetId": "src",
            "maskAssetId": "mask",
            "referenceAssetIds": ["a", "b", "c"],
            "referenceAssetId": "single"
        }))),
        Some(vec![
            "src".to_owned(),
            "mask".to_owned(),
            "a".to_owned(),
            "b".to_owned(),
            "c".to_owned(),
            "single".to_owned(),
        ]),
    );

    // DEDUPED by asset id, first occurrence winning — and this is correctness, not tidiness. The
    // web's `editReferenceIds` leads `referenceAssetIds` with the working image while
    // `buildEditJobBody` ALSO sets `sourceAssetId`, so the ordinary Image-Editor payload names the
    // same asset twice. On this engine every entry costs one of the model's slots and gets its own
    // number in the prompt template, so a duplicate silently burns a slot AND renumbers every
    // reference after it — and it inflates the count the cap is measured against.
    assert_eq!(
        qwen_image_2_1_reference_ids(&object(json!({
            "sourceAssetId": "A",
            "referenceAssetIds": ["A", "B"]
        }))),
        Some(vec!["A".to_owned(), "B".to_owned()]),
        "the duplicated working image must occupy ONE slot, at its first position"
    );
    // Across every carrier, not just source-vs-plural.
    assert_eq!(
        qwen_image_2_1_reference_ids(&object(json!({
            "sourceAssetId": "A",
            "maskAssetId": "A",
            "referenceAssetIds": ["B", "A", "B"],
            "referenceAssetId": "B"
        }))),
        Some(vec!["A".to_owned(), "B".to_owned()]),
    );
    // Distinct ids are never collapsed — the dedupe must not be a `sort`/`unique` in disguise.
    assert_eq!(
        qwen_image_2_1_reference_ids(&object(json!({
            "referenceAssetIds": ["b", "a", "c", "a"]
        }))),
        Some(vec!["b".to_owned(), "a".to_owned(), "c".to_owned()]),
    );

    // Swapping two submitted references changes the list — the property the worker payload test
    // and the API order test both rest on.
    assert_eq!(
        qwen_image_2_1_reference_ids(&object(json!({ "referenceAssetIds": ["b", "a"] }))),
        Some(vec!["b".to_owned(), "a".to_owned()]),
    );

    // Absent / null / blank carriers are "not supplied"; wrong-typed ones are malformed.
    assert_eq!(
        qwen_image_2_1_reference_ids(&object(json!({
            "sourceAssetId": Value::Null,
            "maskAssetId": "   ",
            "referenceAssetIds": ["only"]
        }))),
        Some(vec!["only".to_owned()]),
    );
    assert_eq!(
        qwen_image_2_1_reference_ids(&object(json!({ "sourceAssetId": ["src"] }))),
        None
    );
    assert_eq!(
        qwen_image_2_1_reference_ids(&object(json!({ "referenceAssetIds": [""] }))),
        None
    );
    assert_eq!(
        qwen_image_2_1_reference_ids(&object(json!({}))),
        Some(Vec::<String>::new())
    );
}

#[test]
fn qwen_edit_routes_edit_and_reference_flows_to_mlx() {
    // sc-3397: the qwen_image_edit ids run the engine's `qwen_image_edit` model.
    // edit_image with a source → eligible.
    assert!(qwen_edit_mlx_eligible(&object(json!({
        "mode": "edit_image", "sourceAssetId": "src_1"
    }))));
    // character_image with a reference (subject variation) → eligible.
    assert!(qwen_edit_mlx_eligible(&object(json!({
        "mode": "character_image", "referenceAssetId": "ref_1"
    }))));
    // character_image + reference + best-effort poses → still eligible. Unlike the base
    // Qwen strict-pose ControlNet (torch until epic 3401), the edit best-effort pose tier
    // is native multi-image ([reference, skeleton]) → MLX.
    assert!(qwen_edit_mlx_eligible(&object(json!({
        "mode": "character_image", "referenceAssetId": "ref_1",
        "advanced": { "poses": [{ "id": "p1" }] }
    }))));
    // character_image + reference + angle set → eligible.
    assert!(qwen_edit_mlx_eligible(&object(json!({
        "mode": "character_image", "referenceAssetId": "ref_1",
        "advanced": { "angleSet": true }
    }))));
    // A peft LoKr is fine on the MLX edit path.
    assert!(qwen_edit_mlx_eligible(&object(json!({
        "mode": "edit_image", "sourceAssetId": "src_1",
        "loras": [{ "networkType": "lokr" }]
    }))));
}

#[test]
fn qwen_edit_without_reference_falls_back_to_torch() {
    // edit_image with nothing to edit (no source, no reference) is refused and remains queued.
    assert!(!qwen_edit_mlx_eligible(&object(
        json!({ "mode": "edit_image" })
    )));
    // character_image without a reference is refused and remains queued (the edit model needs a reference).
    assert!(!qwen_edit_mlx_eligible(&object(
        json!({ "mode": "character_image" })
    )));
    // A plain txt2img mode is not an edit job (that's the base qwen_image MLX path).
    assert!(!qwen_edit_mlx_eligible(&object(json!({
        "mode": "text_to_image", "sourceAssetId": "src_1"
    }))));
    // Whitespace-only ids are treated as absent.
    assert!(!qwen_edit_mlx_eligible(&object(json!({
        "mode": "edit_image", "sourceAssetId": "   "
    }))));
    // A third-party LyCORIS LoRA on an otherwise-eligible edit job now routes MLX (epic 3641).
    assert!(qwen_edit_mlx_eligible(&object(json!({
        "mode": "edit_image", "sourceAssetId": "src_1",
        "loras": [{ "networkType": "lycoris" }]
    }))));
}

#[test]
fn flux2_txt2img_edit_and_lycoris_all_route_mlx() {
    // FLUX.2 txt2img (sc-3025), edit/reference (sc-3029), and — since epic 3641 — third-party
    // LyCORIS all route MLX on Mac; native Candle owns the corresponding off-Mac lanes.
    assert!(flux2_mlx_eligible(&object(
        json!({ "prompt": "a red fox" })
    )));
    assert!(flux2_mlx_eligible(&object(json!({
        "mode": "image_generation", "prompt": "a red fox"
    }))));
    assert!(flux2_mlx_eligible(&object(json!({
        "mode": "edit_image", "sourceAssetId": "asset_1"
    }))));
    assert!(flux2_mlx_eligible(&object(
        json!({ "mode": "reference", "referenceAssetId": "asset_1" })
    )));
    assert!(flux2_mlx_eligible(&object(json!({
        "mode": "character_image", "referenceAssetIds": ["asset_1", "asset_2"]
    }))));
    assert!(flux2_mlx_eligible(&object(json!({
        "mode": "character_image", "referenceAssetId": "asset_1",
        "advanced": { "poses": [{ "id": "pose_1" }] }
    }))));
    assert!(flux2_mlx_eligible(&object(json!({
        "mode": "style_variations", "referenceAssetId": "asset_1"
    }))));
    assert!(!flux2_mlx_eligible(&object(
        json!({ "mode": "edit_image" })
    )));
    assert!(!flux2_mlx_eligible(&object(json!({
        "mode": "reference", "referenceAssetId": "asset_1", "sourceAssetId": "asset_2"
    }))));
    assert!(!flux2_mlx_eligible(&object(json!({
        "mode": "image_generation", "referenceAssetId": "asset_1"
    }))));
    assert!(flux2_mlx_eligible(&object(json!({
        "loras": [{ "networkType": "lycoris" }]
    }))));
}

#[test]
fn conditioned_mlx_routes_reject_conflicting_malformed_and_silent_t2i_shapes() {
    for model in ["qwen_image_edit_2511", "sensenova_u1_8b"] {
        assert!(image_request_mlx_eligible(
            model,
            &object(json!({
                "mode": "character_image", "referenceAssetIds": ["a", "b"],
                "advanced": { "trueCfgScale": "2.5" }
            }))
        ));
        for absent_plural in [Value::Null, json!([])] {
            assert!(image_request_mlx_eligible(
                model,
                &object(json!({
                    "mode": "character_image", "referenceAssetIds": absent_plural,
                    "referenceAssetId": "a"
                }))
            ));
        }
        for malformed in [
            json!({ "mode": "character_image", "referenceAssetIds": ["a", ""] }),
            json!({ "mode": "character_image", "referenceAssetIds": ["a", "b", "c", "d", "e", "f"] }),
            json!({ "mode": "character_image", "referenceAssetIds": {} }),
            json!({ "mode": "character_image", "referenceAssetId": "" }),
            json!({ "mode": "character_image", "referenceAssetId": "a", "sourceAssetId": "b" }),
            json!({ "mode": "character_image", "referenceAssetId": "a", "advanced": { "trueCfgScale": false } }),
        ] {
            assert!(!image_request_mlx_eligible(model, &object(malformed)));
        }
    }
    assert!(!image_request_mlx_eligible(
        "sensenova_u1_8b",
        &object(json!({ "mode": "text_to_image", "referenceAssetId": "ignored" }))
    ));
    assert!(image_request_mlx_eligible(
        "sensenova_u1_8b",
        &object(json!({ "mode": "image_generation", "prompt": "a red fox" }))
    ));
    assert!(!image_request_mlx_eligible(
        "sensenova_u1_8b",
        &object(json!({ "mode": "image_generation", "referenceAssetId": "ignored" }))
    ));
    for model in ["krea_2_raw", "krea_2_turbo"] {
        assert!(image_request_mlx_eligible(
            model,
            &object(json!({ "model": model, "mode": "edit_image", "referenceAssetId": "a" }))
        ));
        assert!(!image_request_mlx_eligible(
            model,
            &object(
                json!({ "model": model, "mode": "edit_image", "referenceAssetId": "a", "sourceAssetId": "b" })
            )
        ));
        for absent_plural in [Value::Null, json!([])] {
            assert!(image_request_mlx_eligible(
                model,
                &object(json!({
                    "model": model, "mode": "edit_image",
                    "referenceAssetIds": absent_plural, "referenceAssetId": "a"
                }))
            ));
        }
        for unsupported in [
            json!({ "model": model, "mode": "edit_image", "referenceAssetId": "a", "maskAssetId": "mask" }),
            json!({ "model": model, "mode": "edit_image", "referenceAssetId": "a", "controls": [{}] }),
            json!({ "model": model, "mode": "edit_image", "referenceAssetId": "a", "advanced": { "poses": [{}] } }),
            json!({ "model": model, "mode": "edit_image", "referenceAssetId": "a", "advanced": { "phases": [{}] } }),
        ] {
            assert!(!image_request_mlx_eligible(model, &object(unsupported)));
        }
    }
    for model in [
        "flux2_dev",
        "flux2_klein_9b",
        "flux2_klein_9b_kv",
        "flux2_klein_9b_true_v2",
    ] {
        for absent_plural in [Value::Null, json!([])] {
            assert!(image_request_mlx_eligible(
                model,
                &object(json!({
                    "mode": "style_variations", "referenceAssetIds": absent_plural,
                    "referenceAssetId": "a"
                }))
            ));
        }
        for malformed in [
            json!({ "mode": "reference", "referenceAssetIds": ["a", "b", "c", "d", "e"] }),
            json!({ "mode": "reference", "referenceAssetIds": ["a", null] }),
            json!({ "mode": "reference", "referenceAssetId": "a", "sourceAssetId": "b" }),
            json!({ "mode": "reference", "referenceAssetId": "a", "advanced": { "trueCfgScale": [] } }),
        ] {
            assert!(!image_request_mlx_eligible(model, &object(malformed)));
        }
    }
}

#[test]
fn sdxl_eligible_for_txt2img_edit_reference_lokr_and_lycoris() {
    assert!(sdxl_mlx_eligible(&object(json!({ "prompt": "a red fox" }))));
    // peft LoKr stays on MLX (the Rust SDXL path supports LoKr, unlike the old vendored path).
    assert!(sdxl_mlx_eligible(&object(json!({
        "loras": [{ "networkType": "lokr" }]
    }))));
    // sc-3060: the Rust engine now handles the advanced shapes, so edit_image
    // (img2img / inpaint / outpaint) and reference/IP-Adapter route to MLX too.
    assert!(sdxl_mlx_eligible(&object(json!({ "mode": "edit_image" }))));
    assert!(sdxl_mlx_eligible(&object(
        json!({ "referenceAssetId": "asset_1" })
    )));
    assert!(sdxl_mlx_eligible(&object(json!({
        "mode": "edit_image",
        "maskAssetId": "mask_1"
    }))));
    // Third-party LyCORIS now applies on the SDXL merge path (epic 3641, sc-3671) → MLX,
    // including on an edit job.
    assert!(sdxl_mlx_eligible(&object(json!({
        "loras": [{ "networkType": "lycoris" }]
    }))));
    assert!(sdxl_mlx_eligible(&object(json!({
        "mode": "edit_image",
        "loras": [{ "networkType": "lycoris" }]
    }))));

    let pose = object(json!({ "advanced": { "poses": [{}] } }));
    assert!(sdxl_control_mlx_candidate(&pose));
    assert_eq!(sdxl_mlx_lane(&pose), Some(MlxSdxlLane::Control));
    assert_eq!(
        sdxl_mlx_lane(&object(json!({ "prompt": "plain" }))),
        Some(MlxSdxlLane::Generic)
    );
    // Material malformed carriers still select the control lane so the worker can reject them
    // instead of typed parsing erasing them into generic text-to-image.
    assert_eq!(
        sdxl_mlx_lane(&object(json!({ "advanced": { "poses": "bad" } }))),
        Some(MlxSdxlLane::Control)
    );
    for advanced in [
        json!({ "controlMode": "pose" }),
        json!({ "controlMode": "canny" }),
        json!({ "controlMode": false }),
        json!({ "controlImage": "asset" }),
        json!({ "controlWeights": {} }),
    ] {
        assert_eq!(
            sdxl_mlx_lane(&object(json!({ "advanced": advanced }))),
            Some(MlxSdxlLane::Control),
            "explicit control intent must reach the rejecting control handler"
        );
    }
    assert_eq!(
        sdxl_mlx_lane(&object(json!({ "advanced": { "controlMode": "  " } }))),
        Some(MlxSdxlLane::Generic)
    );
}

#[test]
fn realvisxl_lightning_pose_is_owned_by_the_named_fail_closed_control_lane() {
    let pose = object(json!({ "advanced": { "poses": [{}] } }));
    assert_eq!(
        realvisxl_lightning_mlx_lane(&pose),
        Some(MlxSdxlLane::Control)
    );
    assert!(image_request_mlx_eligible("realvisxl_lightning", &pose));

    let conflict = object(json!({
        "mode": "edit_image",
        "sourceAssetId": "source",
        "advanced": { "poses": [{}] }
    }));
    assert_eq!(
        realvisxl_lightning_mlx_lane(&conflict),
        Some(MlxSdxlLane::Control),
        "the control handler must own and reject a pose/edit conflict"
    );

    assert_eq!(
        realvisxl_lightning_mlx_lane(&object(json!({ "prompt": "plain" }))),
        Some(MlxSdxlLane::Generic)
    );
    assert!(realvisxl_lightning_mlx_lane(&object(json!({
        "mode": "edit_image",
        "sourceAssetId": "source"
    })))
    .is_none());
}

#[test]
fn instantid_routes_all_character_modes_to_mlx() {
    // The full InstantID surface is native (sc-3345 identity + angle; sc-3381 pose + restore):
    // every character_image + referenceAssetId shape routes to MLX.
    for advanced in [
        json!({}),
        json!({ "angleSet": true }),
        json!({ "poses": [{ "id": "a" }] }),
        json!({ "faceRestore": true }),
        json!({ "poses": [{ "id": "a" }], "faceRestore": true }),
    ] {
        let payload = object(json!({
            "model": "instantid_realvisxl",
            "mode": "character_image",
            "referenceAssetId": "asset_1",
            "advanced": advanced,
        }));
        assert!(instantid_mlx_eligible(&payload));
        assert!(image_request_mlx_eligible("instantid_realvisxl", &payload));
    }

    // No reference face → not eligible.
    assert!(!instantid_mlx_eligible(&object(json!({
        "model": "instantid_realvisxl",
        "mode": "character_image"
    }))));

    // Non-character mode → not eligible (InstantID is a character flow).
    assert!(!instantid_mlx_eligible(&object(json!({
        "model": "instantid_realvisxl",
        "mode": "text_to_image"
    }))));
}

#[test]
fn ideogram_4_text_to_image_and_edit_route_to_mlx() {
    // sc-6302 + sc-6303: `ideogram_4` is in MLX_ROUTED_MODELS, and the native engine now serves
    // both text-to-image and img2img/mask-inpaint edit — both route to the in-process MLX worker.
    assert!(image_request_mlx_eligible(
        "ideogram_4",
        &object(json!({ "prompt": "a neon city skyline" }))
    ));
    assert!(image_request_mlx_eligible("ideogram_4", &Map::new()));
    // Edit (img2img / inpaint) now routes to MLX (sc-6303 — `resolve_ideogram_edit`).
    assert!(image_request_mlx_eligible(
        "ideogram_4",
        &object(json!({ "mode": "edit_image", "sourceAssetId": "asset_1" }))
    ));

    // The UI gating oracle: Ideogram 4 is macSupport.supported (reaches the Text → Image picker)
    // and `features.edit` is now true (drives the Image Studio Edit tab alongside the catalog
    // `edit_image` capability). `reference`/`pose` remain true — inert, since the catalog
    // capabilities (not these flags) drive the UI affordances.
    let support = model_mac_support("ideogram_4", "image", None);
    assert!(support.supported, "ideogram_4 must be Mac-supported");
    assert!(
        support.features.edit,
        "ideogram_4 now supports edit (sc-6303)"
    );

    // Turbo is the same base model + the bundled TurboTime LoRA, so it routes + edits identically
    // (sc-6303). It was never registered in core before this (sc-6302 added only the base id), so
    // this also restores its Text → Image picker visibility.
    assert!(image_request_mlx_eligible("ideogram_4_turbo", &Map::new()));
    assert!(image_request_mlx_eligible(
        "ideogram_4_turbo",
        &object(json!({ "mode": "edit_image", "sourceAssetId": "asset_1" }))
    ));
    let turbo = model_mac_support("ideogram_4_turbo", "image", None);
    assert!(turbo.supported, "ideogram_4_turbo must be Mac-supported");
    assert!(turbo.features.edit, "ideogram_4_turbo supports edit");
}

#[test]
fn boogu_text_to_image_and_edit_route_to_mlx() {
    // sc-6399 (epic 6387): the three Boogu ids are in MLX_ROUTED_MODELS and route to the native
    // `mlx-gen-boogu` engine. Base + Turbo are text-to-image; Edit is the instruction image-edit.
    for model in ["boogu_image", "boogu_image_turbo", "boogu_image_edit"] {
        assert!(
            image_request_mlx_eligible(model, &object(json!({ "model": model, "prompt": "p" }))),
            "{model} text-to-image must route to MLX"
        );
        assert!(
            image_request_mlx_eligible(model, &Map::new()),
            "{model} bare payload"
        );
    }

    // Edit routes to MLX for the Edit checkpoint only — Base/Turbo are text-to-image (their
    // semantic-edit path is incoherent without the Edit fine-tune, E7b-3).
    let edit_payload = |model: &str| {
        object(json!({ "model": model, "mode": "edit_image", "sourceAssetId": "asset_1" }))
    };
    assert!(image_request_mlx_eligible(
        "boogu_image_edit",
        &edit_payload("boogu_image_edit")
    ));
    assert!(!image_request_mlx_eligible(
        "boogu_image",
        &edit_payload("boogu_image")
    ));
    assert!(!image_request_mlx_eligible(
        "boogu_image_turbo",
        &edit_payload("boogu_image_turbo")
    ));

    // UI gating oracle: all three are Mac-supported (reach the Text → Image picker); only Edit
    // advertises `features.edit` (Base/Turbo are T2I — the catalog `edit_image` capability +
    // this flag both gate the Edit tab to `boogu_image_edit`).
    for model in ["boogu_image", "boogu_image_turbo", "boogu_image_edit"] {
        assert!(
            model_mac_support(model, "image", None).supported,
            "{model} must be Mac-supported"
        );
    }
    assert!(
        model_mac_support("boogu_image_edit", "image", None)
            .features
            .edit,
        "boogu_image_edit supports edit"
    );
    assert!(
        !model_mac_support("boogu_image", "image", None)
            .features
            .edit,
        "boogu_image (Base) is text-to-image only"
    );
    assert!(
        !model_mac_support("boogu_image_turbo", "image", None)
            .features
            .edit,
        "boogu_image_turbo is text-to-image only"
    );
}

#[test]
fn krea_2_turbo_text_to_image_and_edit_route_to_mlx() {
    // sc-7572: Krea 2 Turbo has a native `mlx-gen-krea` text-to-image engine. sc-11640: it ALSO serves
    // the Kontext-style edit surface on the CFG-free distilled few-step recipe (`krea_2_turbo_edit`) —
    // the fast-path counterpart to the ~52-step Raw edit — so an `edit_image` job WITH a source routes
    // to the edit lane and `features.edit` flips true, exactly like Raw. Without a source it is rejected.
    assert!(image_request_mlx_eligible(
        "krea_2_turbo",
        &object(json!({ "model": "krea_2_turbo", "prompt": "cinematic editorial portrait" }))
    ));
    assert!(image_request_mlx_eligible("krea_2_turbo", &Map::new()));
    assert!(
        image_request_mlx_eligible(
            "krea_2_turbo",
            &object(
                json!({ "model": "krea_2_turbo", "mode": "edit_image", "sourceAssetId": "asset_1" })
            )
        ),
        "krea_2_turbo edit_image with a source must route to the edit lane (sc-11640)"
    );
    assert!(
        !image_request_mlx_eligible(
            "krea_2_turbo",
            &object(json!({ "model": "krea_2_turbo", "mode": "edit_image" }))
        ),
        "krea_2_turbo edit_image without a source is rejected"
    );

    let support = model_mac_support("krea_2_turbo", "image", None);
    assert!(support.supported, "krea_2_turbo must be Mac-supported");
    assert!(
        support.features.edit,
        "krea_2_turbo advertises the edit tab (sc-11640)"
    );
}

#[test]
fn krea_2_raw_edit_image_routes_to_mlx() {
    // epic 10871 (sc-10882): Krea 2 Raw serves BOTH text-to-image and the Kontext-style edit
    // surface. A t2i job routes to MLX; an `edit_image` job WITH a source routes to the edit lane;
    // an `edit_image` job WITHOUT a source is rejected (the defensive shape). Both Krea variants edit
    // (Raw full-CFG, Turbo CFG-free sc-11640), so the `features.edit` oracle flips true for each.
    assert!(image_request_mlx_eligible(
        "krea_2_raw",
        &object(json!({ "model": "krea_2_raw", "prompt": "full-CFG editorial portrait" }))
    ));
    assert!(image_request_mlx_eligible("krea_2_raw", &Map::new()));
    assert!(
        image_request_mlx_eligible(
            "krea_2_raw",
            &object(
                json!({ "model": "krea_2_raw", "mode": "edit_image", "sourceAssetId": "asset_1" })
            )
        ),
        "krea_2_raw edit_image with a source must route to the edit lane"
    );
    assert!(
        !image_request_mlx_eligible(
            "krea_2_raw",
            &object(json!({ "model": "krea_2_raw", "mode": "edit_image" }))
        ),
        "krea_2_raw edit_image without a source is rejected"
    );

    let support = model_mac_support("krea_2_raw", "image", None);
    assert!(support.supported, "krea_2_raw must be Mac-supported");
    assert!(
        support.features.edit,
        "krea_2_raw advertises the edit tab (epic 10871)"
    );
}

#[test]
fn sd3_5_text_to_image_routes_to_mlx() {
    // sc-7873 (epic 7841): the three SD3.5 variants have native `mlx-gen-sd3` text-to-image engines
    // (S2 MODEL_TABLE), so they must reach the Text → Image picker (macSupport.supported) rather than
    // being hidden as torch-only. All three are text-to-image only — `edit_image` is rejected.
    for model in ["sd3_5_large", "sd3_5_large_turbo", "sd3_5_medium"] {
        assert!(
            image_request_mlx_eligible(
                model,
                &object(json!({ "model": model, "prompt": "a misty alpine lake at dawn" }))
            ),
            "{model} text-to-image must route to MLX"
        );
        assert!(
            image_request_mlx_eligible(model, &Map::new()),
            "{model} bare payload"
        );
        assert!(
            !image_request_mlx_eligible(
                model,
                &object(
                    json!({ "model": model, "mode": "edit_image", "sourceAssetId": "asset_1" })
                )
            ),
            "{model} edit is not supported (text-to-image only)"
        );

        // UI gating oracle: Mac-supported (reaches the picker), text-to-image only (no edit tab).
        let support = model_mac_support(model, "image", None);
        assert!(support.supported, "{model} must be Mac-supported");
        assert!(!support.features.edit, "{model} is text-to-image only");
    }
}

#[test]
fn wan5_mlx_routing_requires_an_exact_source_shape_for_each_base_mode() {
    for payload in [
        json!({ "model": "wan_2_2", "mode": "text_to_video", "sourceAssetId": "stale" }),
        json!({ "model": "wan_2_2", "mode": "text_to_video", "lastFrameAssetId": "stale" }),
        json!({ "model": "wan_2_2", "mode": "image_to_video" }),
        json!({ "model": "wan_2_2", "mode": "image_to_video", "sourceAssetId": "first", "lastFrameAssetId": "stale" }),
        json!({ "model": "wan_2_2", "mode": "first_last_frame", "sourceAssetId": "first" }),
    ] {
        assert!(
            !video_job_is_mlx_eligible(&video_job("video_generate", payload.clone())),
            "malformed Wan5 media shape must not be reinterpreted by the MLX worker: {payload}"
        );
    }
    for payload in [
        json!({ "model": "wan_2_2", "mode": "text_to_video" }),
        json!({ "model": "wan_2_2", "mode": "image_to_video", "sourceAssetId": "first" }),
        json!({ "model": "wan_2_2", "mode": "first_last_frame", "sourceAssetId": "first", "lastFrameAssetId": "last" }),
    ] {
        assert!(
            video_job_is_mlx_eligible(&video_job("video_generate", payload.clone())),
            "valid Wan5 media shape must remain MLX-eligible: {payload}"
        );
    }
}

/// SCAIL-2's `replace_person` lane must not depend on a `multiReference` declaration.
///
/// At the inference revision this branch pins, BOTH engines stop advertising
/// `ConditioningKind::MultiReference` for SCAIL-2 — the candle descriptor goes further and pins the
/// absence with `assert!(!d.capabilities.accepts(ConditioningKind::MultiReference))`
/// (`candle-gen-scail2/src/pipeline.rs`). That is epic 20762's exact-identity work: sc-20778
/// re-derived `replace_person` as the ordered `Reference + Mask + ControlClip` carriers, and the
/// generic declaration that predated it went away on both sides.
///
/// Ingesting those facts is a separate step (it needs a paired Candle dump), but the user-visible
/// invariant can and should be pinned now, because it is the thing such an ingest could quietly
/// break: routing keys on model + mode, never on the retired declaration, so losing that
/// declaration must not cost the mode its lane. `animate_character` rides the same engine and the
/// same arm, so a change that dropped one would very likely drop both.
///
/// Mutation-checked: deleting the `scail2_14b` arm in `video_mode_is_mlx_eligible` reds this.
#[test]
fn scail2_replace_person_still_routes_to_mlx_without_a_multireference_declaration() {
    for mode in ["replace_person", "animate_character"] {
        assert!(
            video_mode_is_mlx_eligible("scail2_14b", mode),
            "scail2_14b/{mode} must stay MLX-eligible after the MultiReference declaration retired"
        );
    }
    // ...and the modes it genuinely does not serve stay refused, so the assertion above is not
    // passing because the arm went permissive.
    for mode in ["text_to_video", "image_to_video", "first_last_frame"] {
        assert!(
            !video_mode_is_mlx_eligible("scail2_14b", mode),
            "scail2_14b has no {mode} surface"
        );
    }
    // The whole job shape, not just the mode predicate: a real replace-person request carries the
    // reference character image, the driving clip and the person-track masks — the exact carriers
    // sc-20778 pinned — and must still be admitted to the MLX lane.
    assert!(
        video_job_is_mlx_eligible(&video_job(
            "video_generate",
            json!({
                "model": "scail2_14b",
                "mode": "replace_person",
                "prompt": "replace the tracked person",
                "referenceImage": "asset_reference_character",
                "sourceVideo": "asset_driving_clip",
                "personTrackId": "track_1",
            }),
        )),
        "a scail2_14b replace_person job must remain MLX-eligible end to end"
    );
}

#[test]
fn video_mode_eligibility_admits_flf_only_on_flf_capable_engines() {
    // image_to_video is MLX on every routed model EXCEPT Bernini (text_to_video only — its
    // renderer is Wan2.2-T2V, no still-image-to-video), SCAIL-2 (animation/person replacement —
    // sc-5448/sc-5452) and Mochi (text_to_video only — `conditioning: []` on both descriptors,
    // sc-11991); text_to_video on every routed model EXCEPT SVD (image-conditioned only, sc-3523)
    // and SCAIL-2.
    // The models with their OWN arm, which the two generic-arm assertions below must exclude:
    // bernini / scail2_14b / mochi_1 (as above), `wan_2_2_vace_fun_14b` (replace_person ONLY — the
    // dual-expert control checkpoint, sc-3458) and `minimax_h3_ref` (reference_to_video ONLY — the
    // `transformer_ref` partition, sc-17159). `minimax_h3` itself DOES serve both generic modes, so
    // it is deliberately absent from these lists and is asserted by the generic arm.
    //
    // The Wan A14B t2v/i2v split is the other exclusion, and it came from main rather than from this
    // epic: `wan_2_2_t2v_14b` is text-to-video only and `wan_2_2_i2v_14b` is image-to-video only, so
    // each is excluded from exactly the mode the other serves. All of these exclusions are true at
    // once, so the lists below are the UNION of the two sides of the sc-17137 sync merges — taking
    // either side alone would have dropped the other's arm and reported a false capability.
    for model in VIDEO_MLX_ROUTED_MODELS {
        assert_eq!(
            video_mode_is_mlx_eligible(model, "image_to_video"),
            !matches!(
                *model,
                "wan_2_2_t2v_14b"
                    | "bernini"
                    | "scail2_14b"
                    | "mochi_1"
                    | "wan_2_2_vace_fun_14b"
                    | "minimax_h3_ref"
            ),
            "image_to_video eligibility for {model}"
        );
        assert_eq!(
            video_mode_is_mlx_eligible(model, "text_to_video"),
            !matches!(
                *model,
                "wan_2_2_i2v_14b"
                    | "svd"
                    | "scail2_14b"
                    | "wan_2_2_vace_fun_14b"
                    | "minimax_h3_ref"
            ),
            "text_to_video eligibility for {model}"
        );
    }
    // SVD serves image_to_video ONLY — no text_to_video, FLF, or anything else.
    assert!(video_mode_is_mlx_eligible("svd", "image_to_video"));
    for mode in [
        "text_to_video",
        "first_last_frame",
        "replace_person",
        "nonsense",
    ] {
        assert!(!video_mode_is_mlx_eligible("svd", mode));
    }
    // Bernini serves text_to_video + the planner editing/reference video modes (sc-4703:
    // video_to_video / reference_to_video / reference_video_to_video) + the multi-source
    // modes (sc-5425: multi_video_to_video / ads2v). It has no classic still-image-to-video
    // / FLF / replace_person (its renderer is Wan2.2-T2V).
    for mode in [
        "text_to_video",
        "video_to_video",
        "reference_to_video",
        "reference_video_to_video",
        "multi_video_to_video",
        "ads2v",
    ] {
        assert!(
            video_mode_is_mlx_eligible("bernini", mode),
            "bernini should serve {mode}"
        );
    }
    for mode in [
        "image_to_video",
        "first_last_frame",
        "extend_clip",
        "video_bridge",
        "replace_person",
        "nonsense",
    ] {
        assert!(
            !video_mode_is_mlx_eligible("bernini", mode),
            "bernini should not serve {mode}"
        );
    }
    // The reference + multi-source modes are Bernini-only — every other routed model rejects
    // them. `video_to_video` is deliberately NOT in this list: it is Bernini-plus-one since
    // sc-8444, because Krea Realtime's descriptor takes a `VideoClip` source to drive its
    // strength-controlled AR init, so it genuinely serves v2v too (see
    // `krea_realtime_is_mlx_routed_and_serves_exactly_its_advertised_modes`, which pins the
    // whole per-model v2v column so this relaxation cannot widen into the generic arm).
    for model in VIDEO_MLX_ROUTED_MODELS {
        if *model == "bernini" {
            continue;
        }
        if *model != "krea_realtime_14b" {
            assert!(
                !video_mode_is_mlx_eligible(model, "video_to_video"),
                "video_to_video should be Bernini/Krea-Realtime-only, not eligible on {model}"
            );
        }
        for mode in [
            "reference_to_video",
            "reference_video_to_video",
            "multi_video_to_video",
            "ads2v",
        ] {
            // `reference_to_video` is Bernini-plus-one since sc-17159, for the same reason
            // `video_to_video` is: MiniMax-H3's `transformer_ref` partition is a real Ref2VA
            // checkpoint, so `minimax_h3_ref` genuinely serves it. The OTHER three stay
            // Bernini-only, and `minimax_h3_ref` is asserted to refuse them by
            // `minimax_h3_partitions_are_mlx_routed_and_serve_exactly_their_declared_capabilities`
            // — so this relaxation cannot widen into "the reference family serves everything".
            if *model == "minimax_h3_ref" && mode == "reference_to_video" {
                continue;
            }
            assert!(
                !video_mode_is_mlx_eligible(model, mode),
                "{mode} should be Bernini-only, not eligible on {model}"
            );
        }
    }
    // SCAIL-2 serves the standalone character-animation mode (sc-5448, the worker paints its
    // masks from native SAM3) AND cross-identity replace_person (sc-5452, the integrated backend
    // behind the person-track pipeline). No text/image-to-video.
    for mode in ["animate_character", "replace_person"] {
        assert!(
            video_mode_is_mlx_eligible("scail2_14b", mode),
            "scail2 should serve {mode}"
        );
    }
    for mode in [
        "text_to_video",
        "image_to_video",
        "first_last_frame",
        "extend_clip",
        "video_bridge",
        "video_to_video",
        "nonsense",
    ] {
        assert!(
            !video_mode_is_mlx_eligible("scail2_14b", mode),
            "scail2 should not serve {mode}"
        );
    }
    // animate_character is SCAIL-2-only — every other routed model rejects it.
    for model in VIDEO_MLX_ROUTED_MODELS {
        if *model == "scail2_14b" {
            continue;
        }
        assert!(
            !video_mode_is_mlx_eligible(model, "animate_character"),
            "animate_character should be SCAIL-2-only, not eligible on {model}"
        );
    }
    // Mochi 1 (sc-11991) serves text_to_video and NOTHING else: both descriptors declare
    // `conditioning: []`, so the engine has no image/keyframe/clip path — it must not fall
    // through to the generic `text_to_video | image_to_video => true` arm.
    assert!(
        video_mode_is_mlx_eligible("mochi_1", "text_to_video"),
        "mochi should serve text_to_video"
    );
    for mode in [
        "image_to_video",
        "first_last_frame",
        "extend_clip",
        "video_bridge",
        "replace_person",
        "animate_character",
        "video_to_video",
        "nonsense",
    ] {
        assert!(
            !video_mode_is_mlx_eligible("mochi_1", mode),
            "mochi is text_to_video only and should not serve {mode}"
        );
    }
    // first_last_frame: MLX on LTX (base + eros) + Wan TI2V-5B (sc-3055 cutover).
    assert!(video_mode_is_mlx_eligible("ltx_2_3", "first_last_frame"));
    assert!(video_mode_is_mlx_eligible(
        "ltx_2_3_eros",
        "first_last_frame"
    ));
    assert!(video_mode_is_mlx_eligible("wan_2_2", "first_last_frame"));
    // …and on MiniMax-H3's t2va/fl2va partition (sc-17159): fl2va is `first_last_frame` with 0, 1
    // or 2 keyframes, and the generic arm's LTX/Wan-only list would have refused a mode this
    // family's `capabilities` and `ui.recommendedFor` both advertise.
    assert!(video_mode_is_mlx_eligible("minimax_h3", "first_last_frame"));
    // The REFERENCE partition is a different checkpoint and must NOT inherit it.
    assert!(!video_mode_is_mlx_eligible(
        "minimax_h3_ref",
        "first_last_frame"
    ));
    // FLF remains queued on the 14B Wan MoE engines (no native engine Keyframe path).
    assert!(!video_mode_is_mlx_eligible(
        "wan_2_2_t2v_14b",
        "first_last_frame"
    ));
    assert!(!video_mode_is_mlx_eligible(
        "wan_2_2_i2v_14b",
        "first_last_frame"
    ));
    // extend_clip / video_bridge: MLX on the LTX IC-LoRA path (sc-3522) and Wan TI2V-5B
    // (`wan_2_2`, single-frame boundary keyframe conditioning — sc-3357).
    for mode in ["extend_clip", "video_bridge"] {
        assert!(video_mode_is_mlx_eligible("ltx_2_3", mode));
        assert!(video_mode_is_mlx_eligible("ltx_2_3_eros", mode));
        assert!(video_mode_is_mlx_eligible("wan_2_2", mode));
        // The 14B Wan MoE engines have no `Keyframe` path, so the request is refused.
        assert!(!video_mode_is_mlx_eligible("wan_2_2_t2v_14b", mode));
        assert!(!video_mode_is_mlx_eligible("wan_2_2_i2v_14b", mode));
    }
    // replace_person → native Wan-VACE is MLX on the replace-capable models (sc-3521).
    assert!(video_mode_is_mlx_eligible("ltx_2_3", "replace_person"));
    assert!(video_mode_is_mlx_eligible("ltx_2_3_eros", "replace_person"));
    assert!(video_mode_is_mlx_eligible("wan_2_2", "replace_person"));
    // …and on `wan_2_2_vace_fun_14b`, which routes to its OWN dual-expert engine
    // (`VideoRoute::ReplacePersonWanVaceFun`, sc-3459) rather than to single-expert `wan_vace`.
    // It advertises `replace_person` and nothing else, so this arm being false made its ONLY
    // capability unreachable on its ONLY lane (sc-17159).
    assert!(video_mode_is_mlx_eligible(
        "wan_2_2_vace_fun_14b",
        "replace_person"
    ));
    // …and NOTHING else (main, sc-17159's sibling assertion). Kept alongside the dedicated
    // `wan_vace_fun_is_mlx_routed_and_serves_its_only_advertised_mode` test below rather than
    // folded into it: both sides of this sync merge asserted it, and neither is dropped.
    for mode in [
        "text_to_video",
        "image_to_video",
        "first_last_frame",
        "extend_clip",
        "video_bridge",
        "video_to_video",
        "animate_character",
        "nonsense",
    ] {
        assert!(
            !video_mode_is_mlx_eligible("wan_2_2_vace_fun_14b", mode),
            "VACE-Fun is replace_person-only and should not serve {mode}"
        );
    }
    // Neither MiniMax-H3 partition serves replace_person — it declares no such capability, and
    // routing it would hand a Wan-VACE request to a MiniMax checkpoint.
    for id in ["minimax_h3", "minimax_h3_ref"] {
        assert!(!video_mode_is_mlx_eligible(id, "replace_person"));
    }
    // Unknown modes are never eligible.
    assert!(!video_mode_is_mlx_eligible("ltx_2_3", "nonsense"));
}

/// SC-18826 closes both halves of the VACE-Fun routing gap: catalog membership and the exact
/// mode-level claim. The dedicated engine implements only person replacement, so accepting a base
/// video mode is just as wrong as rejecting `PersonReplace`.
#[test]
fn wan_vace_fun_is_mlx_routed_and_serves_only_replace_person() {
    const MODEL: &str = "wan_2_2_vace_fun_14b";
    assert!(
        VIDEO_MLX_ROUTED_MODELS.contains(&MODEL),
        "the real VACE-Fun MLX engine must be reachable from the scheduler"
    );
    assert!(video_mode_is_mlx_eligible(MODEL, "replace_person"));
    for mode in [
        "text_to_video",
        "image_to_video",
        "first_last_frame",
        "extend_clip",
        "video_bridge",
        "animate_character",
        "video_to_video",
        "reference_to_video",
        "reference_video_to_video",
        "multi_video_to_video",
        "ads2v",
        "nonsense",
    ] {
        assert!(
            !video_mode_is_mlx_eligible(MODEL, mode),
            "VACE-Fun has no {mode} engine path"
        );
    }

    // Advanced job types derive their mode from the type, not from a possibly absent/stale payload
    // field. This is the scheduler boundary that was still rejecting the real engine after the
    // VIDEO_MODEL_CAPS row was added.
    assert!(video_job_is_mlx_eligible(&person_replace_job(json!({
        "model": MODEL,
        "mode": "text_to_video",
    }))));

    let support = model_mac_support(MODEL, "video", None);
    assert!(support.supported, "VACE-Fun must be visible on Mac");
    assert!(support.reason.is_none());
    for (mode, expected) in [
        ("replace_person", true),
        ("text_to_video", false),
        ("image_to_video", false),
        ("first_last_frame", false),
        ("extend_clip", false),
        ("video_bridge", false),
        ("animate_character", false),
        ("video_to_video", false),
        ("reference_to_video", false),
        ("reference_video_to_video", false),
        ("multi_video_to_video", false),
        ("ads2v", false),
    ] {
        assert_eq!(
            support.features.video_modes.get(mode),
            Some(&expected),
            "Mac support mode {mode} must match the dedicated VACE-Fun surface"
        );
    }
}

/// sc-8444 (epic 8431) — Krea Realtime 14B is MLX-ROUTED and serves exactly the three modes its
/// catalog entry advertises.
///
/// Both halves are regressions this test exists to prevent, and both are silent:
///
/// 1. **Absent from `VIDEO_MODEL_CAPS`** ⇒ `video_job_is_mlx_eligible` refuses the job (it never
///    reaches a worker) AND `video_model_mac_support` answers `supported: false` carrying
///    `classify_video_gap`'s "this video model has no MLX engine" — which is FALSE: sc-8443 wired
///    `mlx-gen-krea-realtime` in `video_jobs/krea_realtime.rs`. The Video Studio picker then hides
///    the model (`macAvailableModels`) and the Model Manager shows the untrue reason, so a shipped
///    20–40 GB catalog entry becomes unselectable and misdescribed at once.
/// 2. **No arm in `video_mode_is_mlx_eligible`** ⇒ the generic arm grants only
///    `text_to_video | image_to_video` and `video_to_video` falls to `_ => false` — an advertised
///    capability (manifest `capabilities` AND `ui.recommendedFor`) that the engine implements
///    (`conditioning: [Reference, VideoClip]`) and the worker maps (`krea_realtime_video_task`
///    → `"v2v"`) would be refused by the router alone.
///
/// Discriminating in both directions: it pins the modes krea does NOT serve too, so a future edit
/// that "fixes" v2v by widening the generic arm — which would hand `video_to_video` to every routed
/// model — fails on the models that must keep rejecting it.
#[test]
fn krea_realtime_is_mlx_routed_and_serves_exactly_its_advertised_modes() {
    assert!(
        VIDEO_MLX_ROUTED_MODELS.contains(&"krea_realtime_14b"),
        "krea_realtime_14b must be MLX-routed — sc-8443 wired the real engine, so a missing row \
         makes the app claim it has none"
    );

    // The three the catalog + descriptor + worker all agree on.
    for mode in ["text_to_video", "image_to_video", "video_to_video"] {
        assert!(
            video_mode_is_mlx_eligible("krea_realtime_14b", mode),
            "krea_realtime_14b advertises {mode} and must serve it"
        );
    }
    // ...and nothing else. The descriptor exposes no keyframe / clip-extend / bridge /
    // person-replace / character-animation surface.
    for mode in [
        "first_last_frame",
        "extend_clip",
        "video_bridge",
        "replace_person",
        "animate_character",
        "reference_to_video",
        "reference_video_to_video",
        "multi_video_to_video",
        "ads2v",
        "nonsense",
    ] {
        assert!(
            !video_mode_is_mlx_eligible("krea_realtime_14b", mode),
            "krea_realtime_14b does not implement {mode} and must not claim it"
        );
    }

    // `video_to_video` stays a per-model capability, NOT something the generic arm hands out: only
    // bernini (the planner editing modes) and krea serve it. Without this, "make krea's v2v work"
    // by relaxing the shared arm would pass every assertion above while silently enabling v2v on
    // LTX / Wan / SVD / Mochi, none of which implement it.
    for model in VIDEO_MLX_ROUTED_MODELS {
        let expected = matches!(*model, "bernini" | "krea_realtime_14b");
        assert_eq!(
            video_mode_is_mlx_eligible(model, "video_to_video"),
            expected,
            "video_to_video eligibility for {model}"
        );
    }

    // The UI gating oracle — the surface the user actually meets. `supported: false` here is what
    // hides the entry from the picker and prints the false "no MLX engine" reason.
    let support = model_mac_support("krea_realtime_14b", "video", None);
    assert!(
        support.supported,
        "krea_realtime_14b must be Mac-supported: {:?}",
        support.reason
    );
    assert!(support.reason.is_none());
    let modes = &support.features.video_modes;
    for mode in ["text_to_video", "image_to_video", "video_to_video"] {
        assert_eq!(
            modes.get(mode),
            Some(&true),
            "Video Studio must enable {mode} for krea_realtime_14b"
        );
    }
    for mode in ["replace_person", "animate_character", "extend_clip"] {
        assert_eq!(
            modes.get(mode),
            Some(&false),
            "Video Studio must disable {mode} for krea_realtime_14b"
        );
    }
}

/// A queued `video_generate` job for the MLX claim gate ([`video_job_is_mlx_eligible`], via
/// [`worker_supports_job`]) — the predicate that decides whether the in-process mlx worker picks
/// the job up at all. Asserting `video_mode_is_mlx_eligible` alone would skip the
/// `VIDEO_MLX_ROUTED_MODELS` membership half, which is exactly the half MiniMax-H3 was missing.
/// The in-process mlx worker on the VIDEO lane. `gpu_id: "mlx"` is what selects the mlx arm of
/// `worker_supports_job`, and `video_generate` is the advertised capability the final check
/// requires — the shared [`mlx_worker`] fixture advertises `image_generate` only.
fn mlx_video_worker() -> WorkerSnapshot {
    serde_json::from_value(json!({
        "id": "worker_mlx_video",
        "gpuId": "mlx",
        "status": "idle",
        "capabilities": ["gpu", "video_generate"],
        "loadedModels": [],
        "registeredAt": "2026-08-14T00:00:00Z",
        "lastSeenAt": "2026-08-14T00:00:00Z"
    }))
    .expect("valid MLX video worker")
}

fn video_generate_job(payload: Value) -> JobSnapshot {
    serde_json::from_value(json!({
        "id": "job_video",
        "type": "video_generate",
        "status": "queued",
        "payload": payload,
        "result": {},
        "requestedGpu": "auto",
        "progress": 0,
        "stage": "queued",
        "message": "",
        "attempts": 1,
        "cancelRequested": false,
        "createdAt": "2026-08-14T00:00:00Z",
        "updatedAt": "2026-08-14T00:00:00Z"
    }))
    .expect("valid video job")
}

/// sc-17159 (epic 17137) — MiniMax-H3 is MLX-ROUTED on both partitions, and each serves EXACTLY
/// the modes its own manifest entry advertises.
///
/// Three separate regressions, all of them silent, and the family had all three before this story:
///
/// 1. **Neither id was in [`VIDEO_MODEL_CAPS`]** ⇒ `video_job_is_mlx_eligible` refused every job
///    (queued forever, never claimed) AND `video_model_mac_support` answered `supported: false`
///    carrying `classify_video_gap`'s "this video model has no MLX engine". Every MiniMax-H3
///    download row is `platforms: ["macos"]`, so the Video Studio hid the family on the ONLY
///    platform it installs on.
/// 2. **No arm in `video_mode_is_mlx_eligible`** ⇒ `minimax_h3`'s `first_last_frame` (fl2va) fell
///    to the generic arm's LTX/Wan-only list and was refused — a mode both `capabilities` and
///    `ui.recommendedFor` advertise.
/// 3. **The generic arm was WRONG for the reference partition in the other direction** ⇒ it would
///    have granted `minimax_h3_ref` the `text_to_video | image_to_video` its `transformer_ref`
///    checkpoint cannot do while refusing `reference_to_video`, the only thing it can. The two
///    partitions are separate 18.78 GB DiTs, so that is a wrong-checkpoint load, not a spare mode.
///
/// Discriminating in both directions on purpose: it pins what each partition must NOT serve, so a
/// future "fix" that widens the generic arm fails on the partition that has to keep refusing.
#[test]
fn minimax_h3_partitions_are_mlx_routed_and_serve_exactly_their_declared_capabilities() {
    for id in ["minimax_h3", "minimax_h3_ref"] {
        assert!(
            VIDEO_MLX_ROUTED_MODELS.contains(&id),
            "{id} must be MLX-routed — macOS is its only platform, so an absent row makes the app \
             claim it has no engine and hides it from the picker"
        );
    }

    // t2va + fl2va on the `transformer` partition. `image_to_video` is fl2va with a FIRST frame
    // only; `first_last_frame` is fl2va with both.
    for mode in ["text_to_video", "image_to_video", "first_last_frame"] {
        assert!(
            video_mode_is_mlx_eligible("minimax_h3", mode),
            "minimax_h3 advertises {mode} and must serve it"
        );
    }
    // Ref2VA on the `transformer_ref` partition — ACTIVE since sc-18650 aligned the
    // `reference_to_video` conditioning requirement (`multiReference | reference`) to the ordered
    // omni-reference surface the pinned engines declare, so `dump-engine-capabilities` no longer
    // refuses the runtime artifact. See the `minimax_h3_ref` arm in `routing/mlx.rs`.
    assert!(
        video_mode_is_mlx_eligible("minimax_h3_ref", "reference_to_video"),
        "minimax_h3_ref advertises reference_to_video — its only mode — and must serve it \
         (sc-18650)"
    );
    for mode in ["text_to_video", "image_to_video", "first_last_frame"] {
        assert!(
            !video_mode_is_mlx_eligible("minimax_h3_ref", mode),
            "minimax_h3_ref is the reference checkpoint and must not claim {mode}"
        );
    }
    // …and `reference_to_video` must NOT leak onto the base partition, whose `limits` declare
    // `maxReferenceAssets: 0` precisely because its checkpoint has no reference path.
    assert!(!video_mode_is_mlx_eligible(
        "minimax_h3",
        "reference_to_video"
    ));
    // Neither partition serves anything else. `nonsense` is in the list so the arms are proven to
    // be allow-lists rather than "true for everything I did not think of".
    for id in ["minimax_h3", "minimax_h3_ref"] {
        for mode in [
            "extend_clip",
            "video_bridge",
            "replace_person",
            "animate_character",
            "video_to_video",
            "reference_video_to_video",
            "multi_video_to_video",
            "ads2v",
            "nonsense",
        ] {
            assert!(
                !video_mode_is_mlx_eligible(id, mode),
                "{id} does not implement {mode} and must not claim it"
            );
        }
    }

    // The CLAIM gate, not just the mode predicate: a queued job in each declared mode must be
    // eligible for the in-process mlx worker. This is the half `VIDEO_MODEL_CAPS` membership
    // decides, and the half that was missing.
    for (model, mode, extra) in [
        ("minimax_h3", "text_to_video", json!({})),
        (
            "minimax_h3",
            "image_to_video",
            json!({ "sourceAssetId": "img-1" }),
        ),
        (
            "minimax_h3",
            "first_last_frame",
            json!({ "sourceAssetId": "img-1", "lastFrameAssetId": "img-2" }),
        ),
        // Ref2VA on the reference partition, with the full three-list conditioning shape the
        // checkpoint serves (sc-18650 restored the route).
        (
            "minimax_h3_ref",
            "reference_to_video",
            json!({ "referenceAssetIds": ["img-1"], "referenceAudioAssetIds": ["aud-1"] }),
        ),
    ] {
        let mut payload = object(json!({ "model": model, "mode": mode }));
        payload.extend(object(extra));
        assert!(
            worker_supports_job(
                &mlx_video_worker(),
                &video_generate_job(Value::Object(payload))
            ),
            "the mlx worker must claim a {model} / {mode} job"
        );
    }
    // A Ref2VA job on the BASE partition is refused by the claim gate — the wrong-checkpoint case,
    // caught before any weights load.
    assert!(!worker_supports_job(
        &mlx_video_worker(),
        &video_generate_job(json!({
            "model": "minimax_h3", "mode": "reference_to_video", "referenceAssetIds": ["img-1"]
        }))
    ));

    // The UI gating oracle — the surface the user actually meets. `supported: false` is what hid
    // the family from the picker and printed the false "no MLX engine" reason.
    for (id, served) in [
        (
            "minimax_h3",
            ["text_to_video", "image_to_video", "first_last_frame"].as_slice(),
        ),
        // Exactly its one advertised mode (sc-18650 restored the route): the Ref2VA tab is on,
        // and only that tab.
        ("minimax_h3_ref", ["reference_to_video"].as_slice()),
    ] {
        let support = model_mac_support(id, "video", None);
        assert!(
            support.supported,
            "{id} must be Mac-supported: {:?}",
            support.reason
        );
        assert!(support.reason.is_none());
        let modes = &support.features.video_modes;
        assert!(
            !modes.is_empty(),
            "{id}: an empty videoModes map would gate nothing"
        );
        for (mode, enabled) in modes {
            assert_eq!(
                *enabled,
                served.contains(&mode.as_str()),
                "{id}: Video Studio gating for {mode}"
            );
        }
    }
}

/// sc-17159 — `wan_2_2_vace_fun_14b` is MLX-routed and serves the ONE mode it advertises.
///
/// A live instance of the GH #2074 class, found by
/// `every_declared_video_capability_is_claimable_by_some_lane`: the dual-expert VACE-Fun control
/// checkpoint shipped with a manifest row (`capabilities: ["replace_person"]`, a macOS MLX
/// download) and a dedicated worker arm (`VideoRoute::ReplacePersonWanVaceFun` →
/// `generate_wan_vace_fun`, sc-3459) — but NO [`VIDEO_MODEL_CAPS`] row and no mention in
/// `video_mode_is_mlx_eligible`'s `replace_person` arm. It is in none of the `CANDLE_VIDEO_*` sets
/// either, so the MLX lane is its only lane, and its only capability was unreachable on it.
#[test]
fn wan_vace_fun_is_mlx_routed_and_serves_its_only_advertised_mode() {
    assert!(
        VIDEO_MLX_ROUTED_MODELS.contains(&"wan_2_2_vace_fun_14b"),
        "wan_2_2_vace_fun_14b must be MLX-routed — its dispatch arm has existed since sc-3459"
    );
    assert!(video_mode_is_mlx_eligible(
        "wan_2_2_vace_fun_14b",
        "replace_person"
    ));
    // Only that one: the control checkpoint has no generic T2V/I2V (the manifest says so too, and
    // `builtin_manifest_registers_the_wan_vace_fun_model` pins it).
    for mode in [
        "text_to_video",
        "image_to_video",
        "first_last_frame",
        "extend_clip",
        "video_bridge",
        "animate_character",
        "nonsense",
    ] {
        assert!(
            !video_mode_is_mlx_eligible("wan_2_2_vace_fun_14b", mode),
            "wan_2_2_vace_fun_14b is a replace_person control checkpoint and must not claim {mode}"
        );
    }
    let support = model_mac_support("wan_2_2_vace_fun_14b", "video", None);
    assert!(
        support.supported,
        "wan_2_2_vace_fun_14b must be Mac-supported: {:?}",
        support.reason
    );
    assert_eq!(
        support.features.video_modes.get("replace_person"),
        Some(&true),
        "Video Studio must enable replace_person for wan_2_2_vace_fun_14b"
    );
}
#[test]
fn mlx_ltx_clip_and_replace_jobs_require_the_same_ic_lora_as_execution() {
    for (job_type, mode) in [
        ("video_extend", "extend_clip"),
        ("video_bridge", "video_bridge"),
        ("person_replace", "replace_person"),
    ] {
        let mut payload = json!({
            "model": "ltx_2_3",
            "mode": mode,
            "loras": [{ "id": "ordinary_ltx_style" }]
        });
        let job = video_job(job_type, payload.clone());
        assert!(
            !video_job_is_mlx_eligible(&job),
            "routing must not claim {mode} with an ordinary LoRA that execution rejects"
        );
        payload["loras"] = json!([{ "source": { "file": "ltx-2-3-ic-union.safetensors" } }]);
        assert!(video_job_is_mlx_eligible(&video_job(job_type, payload)));
    }
}

/// sc-19558 (epic 17137) — a CANDLE-ROUTED video model must have weights a Windows or Linux user
/// can actually install.
///
/// This is the artifact half of `declaration ≠ enforcement ≠ reachability` (GH #2074), and it is the
/// half nothing checked. The routing table decides which lane serves a request; the manifest decides
/// what a user can obtain. Flip `candle_video_routed` for a model whose every download row is
/// `platforms: ["macos"]` and the app routes the job to a lane that cannot fetch a single byte — the
/// user sees a queued job and a download button that installs nothing.
///
/// REACH, stated so it is not taken on trust: this test CONSTRUCTS both sides it claims to compare.
/// `CANDLE_VIDEO_ROUTED_MODELS` is the real derived constant from `VIDEO_MODEL_CAPS`, not a retyped
/// list, and the manifest is the shipped `config/manifests/builtin.models.jsonc` parsed here — so a
/// column flip on one side or a `platforms` edit on the other both reach this assertion.
///
/// A CO-REQUISITE ROW IS NOT ENOUGH. Co-requisites install ALONGSIDE a primary and never AS one
/// (`is_co_requisite_download`), so a model whose only off-Mac rows are co-requisites still has no
/// base checkpoint. The count below is of PRIMARY rows for exactly that reason.
#[test]
fn candle_video_routed_models_have_an_installable_off_mac_download() {
    // Candle-routed ids with NO catalog entry at all. Mochi-1 is frozen and deliberately ships no
    // weights lane, so there is nothing to install on any platform and no row to check. Enumerated
    // rather than skipped silently, and the enumeration is asserted to be EXACT below, so a second
    // entry-less candle model cannot join it by accident.
    const NO_CATALOG_ENTRY: &[&str] = &["mochi_1"];

    // `primary_rows_on` + `builtin_models` moved to the parent test module (sc-24109) so the image
    // twin `candle_routed_image_models_have_an_installable_off_mac_download` asks this exact
    // question of the exact same bytes, rather than growing a second private copy of the parse.
    use super::{builtin_models, primary_rows_on};

    let models = builtin_models();
    let entry = |id: &str| models.iter().find(|model| model["id"].as_str() == Some(id));

    let mut without_entry: Vec<&str> = Vec::new();
    for id in CANDLE_VIDEO_ROUTED_MODELS {
        let Some(model) = entry(id) else {
            without_entry.push(id);
            continue;
        };
        for os in ["windows", "linux"] {
            assert!(
                primary_rows_on(model, os) > 0,
                "{id} is candle-routed for video but has no primary download row installable on \
                 {os} — flipping a candle column without an off-Mac artifact routes the job to a \
                 lane that cannot obtain weights (sc-19558)"
            );
        }
    }
    assert_eq!(
        without_entry, NO_CATALOG_ENTRY,
        "the set of candle-routed video models with no catalog entry changed; a new one is not an \
         exemption from this guard, it is a model nothing can install"
    );

    // ── The MiniMax-H3 pair: the precondition sc-19558 satisfied, DEMONSTRATED rather than asserted
    // in prose. Both partitions are now routed, so both must keep a complete off-Mac install shape.
    let h3 = entry("minimax_h3").expect("minimax_h3 is in the builtin catalog");
    for os in ["windows", "linux"] {
        assert!(
            primary_rows_on(h3, os) > 0,
            "minimax_h3 must carry a primary download row installable on {os} — the raw upstream \
             MiniMaxAI/MiniMax-H3 snapshot set (sc-19558). Without it the candle columns cannot be \
             flipped, because `candle-gen-minimax-h3` reads that snapshot layout and nothing else \
             serves it off-Mac"
        );
    }

    // SC-20756 closes the reference twin in the same transaction: all three hosted
    // `transformer_ref` tiers are installable off-Mac and the Candle catalog column is live.
    let h3_ref = entry("minimax_h3_ref").expect("minimax_h3_ref is in the builtin catalog");
    for os in ["windows", "linux"] {
        assert_eq!(
            primary_rows_on(h3_ref, os),
            3,
            "minimax_h3_ref must carry exactly q4/q8/bf16 hosted transformer_ref primaries on {os}"
        );
        let downloads = h3_ref["downloads"].as_array().expect("downloads");
        let hosted: std::collections::BTreeSet<_> = downloads
            .iter()
            .filter(|download| download["coRequisite"].as_bool() != Some(true))
            .filter(|download| {
                download["platforms"]
                    .as_array()
                    .is_some_and(|platforms| platforms.iter().any(|value| value == os))
            })
            .map(|download| {
                (
                    download["variant"].as_str().expect("tier"),
                    download["repo"].as_str().expect("repo"),
                    download["files"][0].as_str().expect("file pattern"),
                )
            })
            .collect();
        assert_eq!(
            hosted,
            std::collections::BTreeSet::from([
                (
                    "bf16",
                    "SceneWorks/minimax-h3-mlx",
                    "bf16/transformer_ref/*"
                ),
                // Off-Mac q4/q8 are the Candle-native GGML tiers; the MLX-affine ones are macOS-only.
                ("q4", "SceneWorks/minimax-h3-candle", "q4/transformer_ref/*"),
                ("q8", "SceneWorks/minimax-h3-candle", "q8/transformer_ref/*"),
            ])
        );
        for component in [
            "text_encoder",
            "video_vae",
            "audio_vae",
            "fl2va_audio_vae_config",
        ] {
            assert!(
                downloads.iter().any(|download| {
                    download["coRequisite"].as_bool() == Some(true)
                        && download["componentId"].as_str() == Some(component)
                        && download["platforms"]
                            .as_array()
                            .is_some_and(|platforms| platforms.iter().any(|value| value == os))
                }),
                "minimax_h3_ref is missing its {component} Candle co-requisite on {os}"
            );
        }
    }
}

/// Off-Mac q4/q8 tiers of every platform-split family are the Candle-native GGML twin, never the
/// MLX-affine re-host (SW-7285; MiniMax-H3 was the first, PR #3523).
///
/// An MLX q4/q8 row visible on Windows/Linux makes Candle repack every packed projection into the
/// saved-quantization cache on first load (~60 GB for MiniMax-H3 at q4); a GGML row visible on macOS
/// would hand the MLX engine blocks it cannot read. The contract is manifest-driven
/// ([`crate::model_artifacts::platform_tiers::candle_twin_violations`]): every entry that declares a
/// `<stem>-candle` twin of a `<stem>-mlx` packed tier is checked, so adding a twin to a family needs
/// no edit here. The floor below keeps the guard from passing vacuously if the pairing ever stops
/// recognising the families that ship a twin today.
#[test]
fn every_candle_twin_family_platform_splits_its_packed_tiers() {
    use super::builtin_models;
    use crate::model_artifacts::platform_tiers::{candle_twin_repo_pairs, candle_twin_violations};

    let models = builtin_models();
    let twinned: Vec<&str> = models
        .iter()
        .filter(|model| !candle_twin_repo_pairs(model).is_empty())
        .filter_map(|model| model["id"].as_str())
        .collect();
    for id in [
        "minimax_h3",
        "minimax_h3_ref",
        "minimax_h3_image",
        "wan_2_2",
        "wan_2_2_t2v_14b",
        "wan_2_2_i2v_14b",
        // SW-7285: the fourteen Candle-native GGML image/video re-hosts.
        "flux2_dev",
        "qwen_image",
        "qwen_image_edit_2511",
        "qwen_image_edit_2511_lightning",
        "flux_dev",
        "pulid_flux_dev",
        "flux_schnell",
        "flux2_klein_9b_kv",
        "krea_2_turbo",
        "krea_2_raw",
        "scail2_14b",
        "lens",
        "lens_turbo",
        "sd3_5_large",
        "sd3_5_large_turbo",
        "sd3_5_medium",
        // SW-7285 wave 2.
        "qwen_image_2_1",
        "qwen_image_2_1_turbo",
        "ltx_2_5",
        "ltx_2_3",
        "ideogram_4",
        "ideogram_4_turbo",
        // SW-7285 wave 3.
        "flux2_klein_9b",
        "chroma1_hd",
        "chroma1_base",
        "chroma1_flash",
        "sensenova_u1_8b",
        "sensenova_u1_8b_fast",
        "sensenova_u1_8b_infographic_v2",
        "sensenova_u1_8b_infographic_v2_fast",
        "sensenova_u1_8b_infographic_v3",
        "sensenova_u1_8b_infographic_v3_fast",
    ] {
        assert!(
            twinned.contains(&id),
            "{id} ships a Candle twin, so the guard must cover it (covered: {twinned:?})"
        );
    }
    let violations: Vec<String> = models.iter().flat_map(candle_twin_violations).collect();
    assert!(violations.is_empty(), "{violations:#?}");
}

/// The guard is not vacuous: a twin family whose MLX q4 row is left visible off-Mac fails it.
#[test]
fn the_candle_twin_guard_rejects_an_mlx_tier_left_visible_off_mac() {
    use super::builtin_models;
    use crate::model_artifacts::platform_tiers::candle_twin_violations;

    let mut broken = builtin_models()
        .into_iter()
        .find(|model| model["id"] == "minimax_h3")
        .expect("minimax_h3 is builtin");
    let row = broken["downloads"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|row| row["repo"] == "SceneWorks/minimax-h3-mlx" && row["variant"] == "q4")
        .unwrap();
    row["platforms"] = serde_json::json!(["macos", "windows", "linux"]);
    let violations = candle_twin_violations(&broken);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("q4 on windows must come from SceneWorks/minimax-h3-candle")),
        "{violations:#?}"
    );
}

/// sc-25679: Iris-3B generation routes to MLX only as plain text-to-image. Every carrier the
/// `iris_3b` engine has no input for (source/reference/mask/control/pose, a non-tier quant value)
/// keeps the job off the lane instead of reaching an engine that refuses it by name. sc-26266: the
/// engine's three load-time tiers (`mlxQuantize` 0 / 8 / 4) route.
#[test]
fn iris_routes_plain_text_to_image_only() {
    assert!(MLX_ROUTED_MODELS.contains(&"iris_3b"));
    let eligible = |payload: Value| image_request_mlx_eligible("iris_3b", &object(payload));
    assert!(eligible(
        json!({ "model": "iris_3b", "mode": "text_to_image" })
    ));
    assert!(eligible(json!({
        "model": "iris_3b",
        "advanced": { "steps": 100, "guidanceScale": 3.0, "resolution": "512x512" }
    })));
    for refused in [
        json!({ "mode": "edit_image", "sourceAssetId": "a" }),
        json!({ "referenceAssetId": "a" }),
        json!({ "referenceAssetIds": ["a"] }),
        json!({ "maskAssetId": "a" }),
        json!({ "controls": [{}] }),
        json!({ "advanced": { "poses": [{}] } }),
        json!({ "advanced": { "quantTier": "nvfp4" } }),
        json!({ "advanced": { "quantTier": "int8-convrot" } }),
        json!({ "advanced": { "mlxQuantize": 2 } }),
        json!({ "advanced": { "mlxQuantize": 6 } }),
        json!({ "advanced": { "mlxQuantize": "q4" } }),
        json!({ "advanced": { "mlxQuantize": true } }),
        json!({ "hiresFix": { "enabled": true } }),
    ] {
        assert!(!eligible(refused.clone()), "{refused}");
    }
    // sc-26266: every tier the engine loads routes, as an integer or its decimal string.
    for tier in [
        json!(0),
        json!(8),
        json!(4),
        json!("4"),
        json!(" 8 "),
        Value::Null,
    ] {
        assert!(
            eligible(json!({ "model": "iris_3b", "advanced": { "mlxQuantize": tier } })),
            "{tier}"
        );
    }
    // A disabled (or malformed, which the worker parses as disabled) hires fix stays eligible.
    assert!(eligible(json!({ "hiresFix": { "enabled": false } })));
    // sc-25681: generation-task adapters apply, so a LoRA / LoKr stack routes (the API's Iris task
    // gate and the engine's stamp check refuse an incompatible file, not the router).
    assert!(eligible(json!({ "loras": [{ "id": "l", "weight": 0.8 }] })));
    let support = model_mac_support("iris_3b", "image", Some("iris"));
    assert!(support.supported);
    assert!(!support.features.edit && !support.features.reference && !support.features.pose);
}

/// sc-26236 adds ordered references to the existing text route. Masks, controls, pose, hires and
/// the separately owned adapter/precision policy remain unchanged by reference eligibility.
#[test]
fn flux3_routes_base_and_distilled_text_to_image_with_explicit_lora() {
    for model in ["flux3_klein", "flux3_klein_base"] {
        assert!(MLX_ROUTED_MODELS.contains(&model));
        let eligible = |payload: Value| image_request_mlx_eligible(model, &object(payload));
        assert!(eligible(json!({"model":model,"mode":"text_to_image"})));
        // Native capabilities are shared, but absent production base q4/q8 artifact pins are
        // independently refused at catalog/readiness boundaries (never a dense fallback).
        for bits in [0, 4, 8] {
            assert!(eligible(
                json!({"model":model,"advanced":{"mlxQuantize":bits}})
            ));
        }
        for weight in [0.0, 0.375, -0.25] {
            assert!(eligible(
                json!({"model":model,"loras":[{"id":"compatible-file","weight":weight}]})
            ));
        }
        for refused in [
            json!({"mode":"edit_image"}),
            json!({"referenceAssetIds":vec!["a";11]}),
            json!({"maskAssetId":"a"}),
            json!({"controls":[{}]}),
            json!({"advanced":{"poses":[{}]}}),
            json!({"advanced":{"mlxQuantize":6}}),
            json!({"advanced":{"quantTier":"nvfp4"}}),
            json!({"hiresFix":{"enabled":true}}),
            json!({"loras":{"id":"not-an-array"}}),
            json!({"loras":[{}]}),
            json!({"loras":[42]}),
        ] {
            assert!(!eligible(refused.clone()), "{model}: {refused}");
        }
        // SW-7183: the lane follows the tier admission selects, so a top-level variant outranks
        // the advanced carriers: a CUDA package stays off MLX, an MLX package over a bit count
        // MLX does not serve routes here.
        for variant in ["fp8r", "nvfp4"] {
            assert!(
                !eligible(json!({"model":model,"variant":variant})),
                "{model}: {variant}"
            );
        }
        assert!(eligible(
            json!({"model":model,"variant":"q4","advanced":{"mlxQuantize":6}})
        ));
        let support = model_mac_support(model, "image", Some("flux3"));
        assert!(support.supported);
        assert!(support.features.edit && support.features.reference && !support.features.pose);
    }
}

/// sc-24213: Supra2-IMG routes to MLX only as plain text-to-image. Every carrier the `supra2_img`
/// engine has no input for (source/reference/mask/control/pose, adapters, a quant tier, a hires-fix
/// img2img pass) keeps the job off the lane. Off-Mac the same engine id routes to Candle (sc-24214,
/// `supra2_routes_to_candle_for_plain_text_to_image_only`).
#[test]
fn supra2_routes_plain_text_to_image_only() {
    assert!(MLX_ROUTED_MODELS.contains(&"supra2_img"));
    assert!(CANDLE_ROUTED_MODELS.contains(&"supra2_img"));
    let eligible = |payload: Value| image_request_mlx_eligible("supra2_img", &object(payload));
    assert!(eligible(
        json!({ "model": "supra2_img", "mode": "text_to_image" })
    ));
    assert!(eligible(json!({
        "model": "supra2_img",
        "advanced": { "steps": 50, "guidanceScale": 3.0, "resolution": "256x256" }
    })));
    assert!(eligible(json!({ "hiresFix": { "enabled": false } })));
    for refused in [
        json!({ "mode": "edit_image", "sourceAssetId": "a" }),
        json!({ "mode": "image_to_image", "sourceAssetId": "a" }),
        json!({ "referenceAssetId": "a" }),
        json!({ "referenceAssetIds": ["a"] }),
        json!({ "maskAssetId": "a" }),
        json!({ "controls": [{}] }),
        json!({ "advanced": { "poses": [{}] } }),
        json!({ "loras": [{ "id": "l", "weight": 0.8 }] }),
        json!({ "advanced": { "mlxQuantize": 8 } }),
        json!({ "advanced": { "quantTier": "q4" } }),
        json!({ "hiresFix": { "enabled": true } }),
    ] {
        assert!(!eligible(refused.clone()), "{refused}");
    }
    let support = model_mac_support("supra2_img", "image", Some("supra2"));
    assert!(support.supported);
    assert!(!support.features.edit && !support.features.reference && !support.features.pose);
}

/// sc-2126: `dataset_subject_mask` has no capability of its own — it requires the SAM3
/// `image_segment` capability smart-select already advertises, so it routes exactly where SAM3
/// lives, and (GPU-required) never to a CPU worker even if one claimed that capability.
#[test]
fn dataset_subject_mask_routes_by_the_sam3_image_segment_capability() {
    let job = video_job("dataset_subject_mask", json!({ "datasetId": "ds_1" }));
    let worker = |gpu_id: &str, capabilities: &[&str]| -> WorkerSnapshot {
        serde_json::from_value(json!({
            "id": "worker_sam3",
            "gpuId": gpu_id,
            "status": "idle",
            "capabilities": capabilities,
            "loadedModels": [],
            "registeredAt": "2026-07-23T00:00:00Z",
            "lastSeenAt": "2026-07-23T00:00:00Z"
        }))
        .expect("valid worker")
    };
    assert!(worker_supports_job(
        &worker("mlx", &["gpu", "image_segment"]),
        &job
    ));
    assert!(
        !worker_supports_job(&worker("mlx", &["gpu", "dataset_subject_mask"]), &job),
        "the job type is not itself a capability"
    );
    assert!(!worker_supports_job(
        &worker("mlx", &["gpu", "image_generate"]),
        &job
    ));
    assert!(!worker_supports_job(
        &worker("cpu", &["image_segment"]),
        &job
    ));
}

/// SW-7100 / SW-7101: a MiniMax-H3-Image job routes to the MLX worker for text-to-image AND the
/// ordered-reference edit (1..=16 references, LoRAs and a tier carrier included); every carrier
/// outside that surface keeps it off the lane. Off-Mac the same model routes to Candle
/// (`minimax_h3_image_routes_to_candle_for_text_to_image`).
#[test]
fn minimax_h3_image_routes_text_to_image_to_mlx() {
    assert!(MLX_ROUTED_MODELS.contains(&"minimax_h3_image"));
    assert!(CANDLE_ROUTED_MODELS.contains(&"minimax_h3_image"));
    let eligible =
        |payload: Value| image_request_mlx_eligible("minimax_h3_image", &object(payload));
    let sixteen: Vec<String> = (1..=16).map(|i| format!("ref{i}")).collect();
    for admitted in [
        json!({ "model": "minimax_h3_image", "mode": "text_to_image" }),
        json!({ "model": "minimax_h3_image", "advanced": { "mlxQuantize": 4 } }),
        json!({ "model": "minimax_h3_image", "advanced": { "quantTier": "q8" } }),
        json!({ "model": "minimax_h3_image", "hiresFix": { "enabled": false }, "loras": [] }),
        json!({ "model": "minimax_h3_image", "loras": [{ "id": "l", "weight": 0.8 }] }),
        json!({ "model": "minimax_h3_image", "mode": "edit_image", "referenceAssetIds": ["a"] }),
        json!({ "model": "minimax_h3_image", "mode": "edit_image", "referenceAssetIds": sixteen,
                "loras": [{ "id": "l", "weight": 0.8 }], "advanced": { "mlxQuantize": 8 } }),
    ] {
        assert!(eligible(admitted.clone()), "{admitted}");
        assert!(
            worker_supports_job(&mlx_worker(), &image_generate_job(admitted.clone())),
            "the MLX worker must claim {admitted}"
        );
    }
    let job = image_generate_job(json!({ "model": "minimax_h3_image", "prompt": "a lighthouse" }));
    assert!(image_job_is_mlx_eligible(&job));
    assert!(worker_supports_job(&mlx_worker(), &job));
    for refused in [
        json!({ "mode": "image_to_image", "sourceAssetId": "a" }),
        json!({ "mode": "character_image", "referenceAssetId": "a" }),
        json!({ "mode": "edit_image", "referenceAssetIds": [""] }),
        json!({ "mode": "edit_image", "referenceAssetIds": "a" }),
        json!({ "controls": [{}] }),
        json!({ "advanced": { "poses": [{}] } }),
        json!({ "advanced": { "phases": [{}] } }),
        json!({ "hiresFix": { "enabled": true } }),
    ] {
        let mut payload = refused.clone();
        payload["model"] = json!("minimax_h3_image");
        assert!(!eligible(payload.clone()), "{refused}");
        assert!(
            !worker_supports_job(&mlx_worker(), &image_generate_job(payload)),
            "the MLX worker must not claim {refused}"
        );
    }
}
