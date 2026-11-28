#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use super::candle::*;
use super::seedvr2::*;
use super::*;
#[cfg(target_os = "macos")]
use super::{bernini::*, krea_realtime::*, ltx::*, mochi::*, scail2::*, svd::*, vace::*, wan::*};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use super::{bernini::*, ltx::*, mochi::*, scail2::*, svd::*, wan::*};
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
use gen_core::AdapterKind;

#[cfg(native_lane)]
fn video_admission_overlay(
    input: &VideoGenInput,
    mode: &str,
    contract: Option<&gen_core::MemoryProviderContract>,
) -> WorkerResult<Option<String>> {
    video_admission_overlay_for_carrier(input, &input.conditioning, mode, contract)
}

#[cfg(native_lane)]
fn admit_video_fixture(
    generator: &VideoLifecycleGenerator,
    reservation: &crate::video_admission::PlannedVideoReservation,
    request: &GenerationRequest,
    input: &VideoGenInput,
    model: &str,
    mode: &str,
    warm: bool,
) -> crate::video_admission::VideoAdmissionOutcome {
    use crate::video_admission::*;
    let geometry = reservation.plan.geometry();
    let tier = video_lifecycle_context(gen_core::MemoryStrategy::Resident)
        .selection
        .tier;
    let resident = generator
        .contract
        .as_ref()
        .filter(|_| warm)
        .map_or(0, |contract| contract.total_resident_bytes());
    admit_video_generation(
        generator,
        VideoAdmissionInputs {
            planned: Some(PlannedVideoRequest {
                reservation,
                request,
                provider_tier: generator
                    .video_memory_evidence_tier(&reservation.plan, request)
                    .unwrap(),
            }),
            native_quant_request: None,
            model_id: model,
            model_family: model,
            route: input.engine_id,
            mode,
            reference_count: geometry.reference_count,
            reference_shape: video_admission_reference_shape(model, mode, &request.conditioning),
            overlay: reservation.overlay.as_deref(),
            lane: LANE,
            tier,
            transformer_variant: None,
            decoder: None,
            width: geometry.width,
            height: geometry.height,
            frames: geometry.frames,
            decode_chunk_size: request.decode_chunk_size,
            fps: input.fps,
            runtime: Some(VideoRuntimeMemoryState {
                budget: gen_core::MemoryBudget {
                    total_bytes: 128 << 30,
                    committed_bytes: resident,
                    reclaimable_bytes: 0,
                    reserved_headroom_bytes: 0,
                },
                cache_state: if warm {
                    gen_core::MemoryCacheState::Warm
                } else {
                    gen_core::MemoryCacheState::Cold
                },
                load_policy: gen_core::OffloadPolicy::Resident,
                provider_resident_bytes: resident,
            }),
            headroom_bytes: 0,
        },
    )
}

#[cfg(native_lane)]
fn resident_video_fixture(engine_id: &str) -> VideoLifecycleGenerator {
    let mut generator = VideoLifecycleGenerator::new(VideoLifecycleBehavior::Success);
    let realization = match crate::video_admission::LANE {
        sceneworks_core::video_request::VideoLane::Mlx => {
            gen_core::MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: false,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: false,
                cache_eviction: true,
            }
        }
        sceneworks_core::video_request::VideoLane::Candle => {
            gen_core::MemoryBackendRealization::CandleCuda {
                device_residency: true,
                host_backed_weights: false,
                host_to_device_block_materialization: false,
                block_materialization: gen_core::MemoryWindowMaterialization::DeviceFormatTransfer,
            }
        }
    };
    let mut contract =
        gen_core::MemoryProviderContract::compatibility_default(engine_id, realization);
    contract.calibration = Some(gen_core::MemoryCalibrationIdentity::new(
        "worker-video-fixture-v1",
        contract.load_shape,
    ));
    contract.asset_facts.base_bytes = 1 << 30;
    contract.asset_facts.transformer_bytes = 1 << 30;
    assert!(
        contract.conformance_errors().is_empty(),
        "{:?}",
        contract.conformance_errors()
    );
    generator.contract = Some(contract);
    generator
}

/// An unsealed SVD request still carries the actual reference canvas, denoise clip and
/// temporal decode chunk through the pre-load reservation. No weights or cache are involved.
#[cfg(native_lane)]
#[test]
fn svd_reservation_preserves_geometry_and_the_unpriced_encoder_refusal() {
    let mut input = VideoGenInput {
        engine_id: "svd_xt",
        model_dir: PathBuf::from("svd-metadata-fixture"),
        width: 1024,
        height: 576,
        frames: 25,
        decode_chunk_size: Some(8),
        fps: 7,
        steps: Some(2),
        conditioning: vec![Conditioning::Reference {
            image: gen_core::Image {
                width: 3,
                height: 2,
                pixels: vec![17; 18],
            },
            strength: None,
        }],
        ..Default::default()
    };
    let spec = video_load_spec(&input);
    let request = take_video_request(&mut input, &CancelFlag::new());
    let reservation = prepare_video_reservation(&spec, &input, &request, "svd", "image_to_video")
        .expect("SVD geometry is metadata only")
        .expect("registered SVD plan");
    let plan = &reservation.plan;
    let geometry = plan.geometry();
    assert_eq!(
        (
            geometry.width,
            geometry.height,
            geometry.frames,
            geometry.reference_count
        ),
        (1024, 576, 25, 1)
    );
    let reference = &plan.layout().references[0];
    assert_eq!((reference.width, reference.height), (3, 2));
    let candidate = reservation.geometries()[0];
    assert_eq!((candidate.frames, candidate.decode_pass_frames), (25, 8));

    let generator = resident_video_fixture(input.engine_id);
    let outcome = admit_video_fixture(
        &generator,
        &reservation,
        &request,
        &input,
        "svd",
        "image_to_video",
        true,
    );
    assert!(outcome.refusal.unwrap().contains("encodes conditioning"));
    assert!(outcome.context.is_none());
    assert_eq!(generator.record.lock().unwrap().begin_calls, 0);
}

#[cfg(native_lane)]
fn scail_plural_reservation_input() -> VideoGenInput {
    let image = |pixel| gen_core::Image {
        width: 32,
        height: 32,
        pixels: vec![pixel; 32 * 32 * 3],
    };
    let mut input = VideoGenInput {
        engine_id: "scail2_14b",
        width: 32,
        height: 32,
        frames: 61,
        fps: 16,
        steps: Some(2),
        video_mode: Some("animation".into()),
        model_dir: PathBuf::from("scail-metadata-fixture"),
        ..Default::default()
    };
    for ordinal in 1..=6 {
        input.conditioning.push(Conditioning::Reference {
            image: image(ordinal),
            strength: None,
        });
        input.conditioning.push(Conditioning::Mask {
            image: image(ordinal + 10),
        });
    }
    // The assembled driving clip, rather than the sparse payload's duration, controls execution.
    input.conditioning.push(Conditioning::ControlClip {
        frames: vec![image(3); 45],
        mask: vec![image(4); 45],
        masking_strength: 1.,
        start_frame: 0,
        mode: gen_core::ReplacementMode::default(),
    });
    input
}

#[cfg(native_lane)]
fn scail_fit_root() -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    for name in ["config.json", "tokenizer.json"] {
        std::fs::write(root.path().join(name), b"{}").unwrap();
    }
    for name in [
        "dit.safetensors",
        "t5_encoder.safetensors",
        "clip.safetensors",
        "vae.safetensors",
    ] {
        write_tiny_safetensors(&root.path().join(name));
    }
    root
}

#[cfg(native_lane)]
fn scail_fit_input(root: &Path, count: usize) -> VideoGenInput {
    let mut input = scail_plural_reservation_input();
    input.model_dir = root.to_owned();
    input.conditioning.drain(2 * count..12);
    input
}

#[cfg(native_lane)]
async fn drive_scail_fit(input: VideoGenInput, probe: &ArmProbe) -> WorkerResult<DecodedVideo> {
    let settings = offline_settings();
    let mut job = mochi_job_snapshot();
    job.payload.insert("model".into(), json!("scail2_14b"));
    job.payload
        .insert("mode".into(), json!("animate_character"));
    generate_video_using(
        &ApiClient::new(&settings),
        &settings,
        &job,
        crate::video_admission::LANE.as_key(),
        (&Default::default(), &Default::default()),
        input,
        probe.loader(),
    )
    .await
}

#[cfg(native_lane)]
fn scail_fit_witness(
    root: &Path,
    count: usize,
) -> gen_core::generator::scail2_fit::Scail2FitWitness {
    use gen_core::generator::scail2_fit::{Scail2FitProfile, Scail2FitWitness};
    let mut input = scail_fit_input(root, count);
    let mut spec = video_load_spec(&input);
    let request = take_video_request(&mut input, &CancelFlag::new());
    Scail2FitProfile::prepare_load(&mut spec, &request).unwrap();
    let plan =
        prepare_video_reservation(&spec, &input, &request, "scail2_14b", "animate_character")
            .unwrap()
            .unwrap()
            .plan;
    let profile = Scail2FitProfile::from_plan(&spec, &plan, &request)
        .unwrap()
        .unwrap();
    let axes = profile.axes().clone();
    let unified = plan.layout().domain == gen_core::MemoryBudgetDomain::UnifiedMemory;
    let gross = 64 << 20;
    Scail2FitWitness {
        axes,
        text_tokens: 512,
        gross_unified_bytes: if unified { gross } else { 0 },
        gross_device_bytes: if unified { 0 } else { gross },
        gross_host_bytes: if unified { 0 } else { gross },
        mlx_decode_budget_bytes: unified.then_some(gross),
    }
}

#[cfg(native_lane)]
fn scail_fit_budgets(
    rows: Vec<gen_core::generator::scail2_fit::Scail2FitWitness>,
    free: u64,
    host: Option<u64>,
) -> crate::video_admission::Scail2FitFixture {
    crate::video_admission::Scail2FitFixture {
        rows,
        budget: gen_core::MemoryBudget {
            total_bytes: free,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        physical_host: host,
    }
}

#[cfg(native_lane)]
#[tokio::test]
async fn scail_plural_reservation_refuses_unverified_fit_before_cache_or_factory() {
    let root = scail_fit_root();
    let mut input = scail_fit_input(root.path(), 6);
    input.scail2_fit_fixture = Some(scail_fit_budgets(vec![], u64::MAX, Some(u64::MAX)));
    let probe = ArmProbe::default();
    let result = drive_scail_fit(input, &probe).await;
    let Err(WorkerError::InvalidPayload(reason)) = result else {
        panic!("unproven plural fit must return a typed refusal before load");
    };
    assert!(
        reason.contains(
            "no verified accelerator and host memory fit for 6 ordered character references"
        ),
        "{reason}"
    );
    assert!(!probe.loaded());
}

#[cfg(native_lane)]
#[tokio::test]
async fn scail_plural_fit_admits_each_ordered_count_within_its_physical_budgets() {
    let gross = 64 << 20;
    for count in 2..=6 {
        let root = scail_fit_root();
        let witness = scail_fit_witness(root.path(), count);
        let host = gross - witness.axes.source_bytes;
        let mut input = scail_fit_input(root.path(), count);
        // Source values and prompt do not change native memory topology.
        input.prompt = format!("A new prompt with {count} characters.");
        input.conditioning.swap(0, 2);
        input.conditioning.swap(1, 3);
        input.scail2_fit_fixture = Some(scail_fit_budgets(vec![witness], gross, Some(host)));
        let probe = ArmProbe::default();
        drive_scail_fit(input, &probe).await.unwrap();
        let record = probe.request.lock().unwrap();
        let actual = record.as_ref().unwrap();
        let refs: Vec<_> = actual
            .conditioning
            .iter()
            .filter_map(|c| match c {
                Conditioning::Reference { image, .. } => Some(image.pixels[0]),
                _ => None,
            })
            .collect();
        let mut expected: Vec<_> = (1..=count as u8).collect();
        expected.swap(0, 1);
        assert_eq!(refs, expected);
    }
}

#[cfg(native_lane)]
#[tokio::test]
async fn scail_plural_fit_refuses_short_unknown_or_stale_evidence_before_factory() {
    let gross = 64 << 20;
    let root = scail_fit_root();
    let witness = scail_fit_witness(root.path(), 2);
    let host = gross - witness.axes.source_bytes;
    for (free, physical, expected) in [
        (gross - 1, Some(host), "accelerator bytes"),
        (gross, Some(host - 1), "physical host bytes"),
        (gross, None, "could not be verified"),
    ] {
        let mut input = scail_fit_input(root.path(), 2);
        input.scail2_fit_fixture = Some(scail_fit_budgets(vec![witness.clone()], free, physical));
        let probe = ArmProbe::default();
        let Err(WorkerError::InvalidPayload(reason)) = drive_scail_fit(input, &probe).await else {
            panic!("short or missing budget must refuse")
        };
        assert!(reason.contains(expected), "{reason}");
        assert!(!probe.loaded());
    }
    std::fs::write(root.path().join("config.json"), br#"{"num_heads":16}"#).unwrap();
    let mut input = scail_fit_input(root.path(), 2);
    input.scail2_fit_fixture = Some(scail_fit_budgets(vec![witness], gross, Some(host)));
    let probe = ArmProbe::default();
    let Err(WorkerError::InvalidPayload(reason)) = drive_scail_fit(input, &probe).await else {
        panic!("crossed source must refuse")
    };
    assert!(reason.contains("no completed measurement"), "{reason}");
    assert!(!probe.loaded());
}

#[cfg(native_lane)]
#[tokio::test]
async fn scail_plural_fit_prices_at_the_nearest_covering_count_not_a_cheaper_higher_one() {
    let gross = 64 << 20;
    let root = scail_fit_root();
    let own = scail_fit_witness(root.path(), 2);
    // A higher-count measurement that came out cheaper also covers two references (its
    // windows dominate this plan's).
    let mut cheaper = own.clone();
    cheaper.axes.references = 4;
    for bytes in [
        &mut cheaper.gross_unified_bytes,
        &mut cheaper.gross_device_bytes,
        &mut cheaper.gross_host_bytes,
    ] {
        *bytes = bytes.saturating_sub(1 << 20);
    }
    cheaper.mlx_decode_budget_bytes = cheaper.mlx_decode_budget_bytes.map(|b| b - (1 << 20));
    let host = gross - own.axes.source_bytes;
    for rows in [
        vec![cheaper.clone(), own.clone()],
        vec![own.clone(), cheaper.clone()],
    ] {
        let mut input = scail_fit_input(root.path(), 2);
        input.scail2_fit_fixture = Some(scail_fit_budgets(rows.clone(), gross - 1, Some(host)));
        let probe = ArmProbe::default();
        let Err(WorkerError::InvalidPayload(reason)) = drive_scail_fit(input, &probe).await else {
            panic!("the cheaper four-reference row must not price a two-reference job")
        };
        assert!(reason.contains("accelerator bytes"), "{reason}");
        assert!(!probe.loaded());
        let mut input = scail_fit_input(root.path(), 2);
        input.scail2_fit_fixture = Some(scail_fit_budgets(rows, gross, Some(host)));
        drive_scail_fit(input, &ArmProbe::default()).await.unwrap();
    }
    // Without a two-reference row the four-reference measurement still covers the job.
    let mut input = scail_fit_input(root.path(), 2);
    input.scail2_fit_fixture = Some(scail_fit_budgets(vec![cheaper], gross - 1, Some(host)));
    drive_scail_fit(input, &ArmProbe::default()).await.unwrap();
}

#[cfg(target_os = "macos")]
#[test]
fn scail_plural_cold_fit_keeps_measured_residency_under_generic_sequential_pressure() {
    use gen_core::generator::scail2_fit::Scail2FitProfile;
    let root = scail_fit_root();
    let gross = 64 << 20;
    let witness = scail_fit_witness(root.path(), 6);
    let host = gross - witness.axes.source_bytes;
    let mut control = scail_fit_input(root.path(), 6);
    let mut spec = video_load_spec(&control);
    let request = take_video_request(&mut control, &CancelFlag::new());
    Scail2FitProfile::prepare_load(&mut spec, &request).unwrap();
    temp_env_var(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "8", || {
        let generic = crate::mlx_fit_gate::apply_residency_policy(spec, "scail2_14b").unwrap();
        assert_eq!(generic.offload_policy, gen_core::OffloadPolicy::Sequential);

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut input = scail_fit_input(root.path(), 6);
        input.scail2_fit_fixture = Some(scail_fit_budgets(
            vec![witness.clone()],
            gross - 1,
            Some(host),
        ));
        let refused = ArmProbe::default();
        let Err(WorkerError::InvalidPayload(reason)) =
            runtime.block_on(drive_scail_fit(input, &refused))
        else {
            panic!("insufficient measured capacity must refuse before factory");
        };
        assert_eq!(
            reason,
            format!(
                "SCAIL-2 plural fit requires {gross} accelerator bytes, only {} are available",
                gross - 1
            )
        );
        assert!(!refused.loaded());

        let mut input = scail_fit_input(root.path(), 6);
        input.scail2_fit_fixture = Some(scail_fit_budgets(vec![witness], gross, Some(host)));
        let admitted = ArmProbe::default();
        runtime.block_on(drive_scail_fit(input, &admitted)).unwrap();
        assert_eq!(
            admitted
                .spec
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .offload_policy,
            gen_core::OffloadPolicy::Resident,
        );
    });
}

#[cfg(native_lane)]
#[tokio::test]
async fn scail_plural_warm_fit_credits_only_committed_provider_weights_and_rejects_replaced_members(
) {
    use crate::generator_cache::LoadIdentity;
    use crate::video_admission::{Scail2FitProbe, Scail2PluralFit};
    use gen_core::{generator::scail2_fit::Scail2FitProfile, MemoryCacheState};
    let root = scail_fit_root();
    let mut input = scail_fit_input(root.path(), 2);
    let request = take_video_request(&mut input, &CancelFlag::new());
    let mut spec = video_load_spec(&input);
    Scail2FitProfile::prepare_load(&mut spec, &request).unwrap();
    let key = LoadIdentity::try_from_load_spec("scail2_14b", &spec).unwrap();
    let plan =
        prepare_video_reservation(&spec, &input, &request, "scail2_14b", "animate_character")
            .unwrap()
            .unwrap();
    let row = scail_fit_witness(root.path(), 2);
    let gross = 64 << 20;
    let resident = 16 << 20;
    let mut fixture = scail_fit_budgets(vec![row], gross, Some(gross));
    fixture.budget.committed_bytes = resident;
    let probe = Scail2FitProbe {
        runtime: tokio::runtime::Handle::current(),
        gpu: "fixture".into(),
        fixture: Some(fixture),
    };
    let rows = probe.witnesses(2).unwrap();
    let fit = Scail2PluralFit::prepare(&plan, &spec, &request, "warm", probe, &rows).unwrap();
    assert!(matches!(
        fit.with_execution(|| Ok(1)),
        Err(WorkerError::InvalidPayload(_))
    ));
    for credit in [0, resident - 1] {
        assert!(matches!(
            fit.check_live(&spec, MemoryCacheState::Warm, "execution", credit),
            Err(WorkerError::InvalidPayload(_))
        ));
    }
    fit.check_live(&spec, MemoryCacheState::Warm, "execution", resident)
        .unwrap();
    assert_eq!(fit.with_execution(|| Ok(7)).unwrap(), 7);

    std::fs::write(root.path().join("tokenizer.json"), b"{ }").unwrap();
    assert!(matches!(
        fit.check_live(&spec, MemoryCacheState::Warm, "execution", resident),
        Err(WorkerError::InvalidPayload(_))
    ));
    let mut changed = video_load_spec(&input);
    Scail2FitProfile::prepare_load(&mut changed, &request).unwrap();
    assert_ne!(
        key,
        LoadIdentity::try_from_load_spec("scail2_14b", &changed).unwrap()
    );
}

#[cfg(native_lane)]
#[test]
fn scail_plural_package_authenticates_projected_axes_and_derives_physical_prices() {
    use crate::video_admission::scail2_verified_test_quotes;
    use sceneworks_core::hashing::sha256_bytes;
    let root = scail_fit_root();
    let row = scail_fit_witness(root.path(), 2);
    let revision = "1".repeat(40);
    let cap = 64_u64 << 20;
    let env = json!({"basis":"guarded_ceiling","observed_peak_bytes": cap-256, "guard_ceiling_bytes": cap, "unsampled_overshoot_upper_bytes": 128});
    let (os, bounds) = if cfg!(target_os = "macos") {
        (
            "macos",
            json!({"measurement":"darwin_lifetime_footprint","unified":env,"mlx_decode_budget_bytes":cap}),
        )
    } else {
        (
            "windows",
            json!({"measurement":"windows_job_and_wddm","capture_adapter":{"cuda_uuid":"GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0","luid":"luid_0x00000000_0x00000001","node_mask":1},"device_total_mib":97887,"host":env,"device":env}),
        )
    };
    let tokens = vec![
        512;
        if row.axes.classifier_free_guidance {
            2
        } else {
            1
        }
    ];
    let projection = json!([{"platform":os, "device":"fixture", "runtime":"native-v1", "inference_revision":revision,
        "artifact_id":123, "receipt_sha256":"a".repeat(64), "guard_policy_sha256":"b".repeat(64), "accepted":true,
        "post_execution_verified":true, "guard_exit_code":0, "axes":row.axes, "prompt_tokens":tokens, "bounds":bounds}]);
    let bytes = serde_json::to_vec(&projection).unwrap();
    let approved = sha256_bytes(&bytes);
    let verify = |bytes: &[u8], digest: &str| scail2_verified_test_quotes(bytes, digest, os, 2);
    let qualified = verify(&bytes, &approved).unwrap().pop().unwrap();
    assert_eq!(
        qualified
            .gross_unified_bytes
            .max(qualified.gross_device_bytes),
        cap + 128
    );
    assert!(scail2_verified_test_quotes(&bytes, &approved, os, 6)
        .unwrap()
        .is_empty());
    let mut empirical = projection.clone();
    let pool = if os == "macos" { "unified" } else { "device" };
    empirical[0]["bounds"][pool] = json!({"basis":"measured_aggregate","observed_peak_bytes":cap-256,"classified_peak_bytes":cap,
        "co_live_extra_bytes":512,"uncertainty_allowance_bytes":256,"review_sha256":"c".repeat(64)});
    let bytes_empirical = serde_json::to_vec(&empirical).unwrap();
    let price = verify(&bytes_empirical, &sha256_bytes(&bytes_empirical))
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(
        price.gross_unified_bytes.max(price.gross_device_bytes),
        cap + 768
    );
    let mut altered = projection.clone();
    altered[0]["axes"]["width"] = json!(64);
    assert!(verify(&serde_json::to_vec(&altered).unwrap(), &approved).is_err());
    for mutation in [
        "guard_exit_code",
        "missing_overrun",
        "linux",
        "fake_price",
        "archived_artifact_as_accepted",
        "archived_receipt_as_accepted",
        "unchecked_claim",
    ] {
        let mut fake = projection.clone();
        match mutation {
            "guard_exit_code" => fake[0]["guard_exit_code"] = json!(125),
            "missing_overrun" => {
                let pool = if os == "macos" { "unified" } else { "device" };
                fake[0]["bounds"][pool]
                    .as_object_mut()
                    .unwrap()
                    .remove("unsampled_overshoot_upper_bytes");
            }
            "linux" => fake[0]["platform"] = json!("linux"),
            "fake_price" => fake[0]["gross_device_bytes"] = json!(1),
            "archived_artifact_as_accepted" => fake[0]["artifact_id"] = json!(14_719_969_057_u64),
            "archived_receipt_as_accepted" => {
                fake[0]["receipt_sha256"] =
                    json!("750313a3cdb89dd4a0e4e49b31935949301b309fe9410f2bf0ce47cb4628575f")
            }
            _ => fake[0]["post_execution_verified"] = json!(false),
        }
        let fake = serde_json::to_vec(&fake).unwrap();
        assert!(verify(&fake, &approved).is_err());
        assert!(verify(&fake, &sha256_bytes(&fake)).is_err());
    }
}

#[cfg(native_lane)]
#[tokio::test]
async fn scail_plural_product_arm_refuses_missing_capture_before_media_or_tier_access() {
    let settings = offline_settings();
    let mut job = mochi_job_snapshot();
    job.payload = json!({"projectId":"absent-project", "model":"scail2_14b", "mode":"animate_character",
        "prompt":"animate", "referenceAssetIds":["absent-a","absent-b"], "sourceClipAssetId":"absent-driving"})
        .as_object().unwrap().clone();
    job.payload.insert(
        "modelManifestEntry".into(),
        Value::Object(
            sceneworks_core::builtin_manifests::builtin_model_entry("scail2_14b")
                .unwrap()
                .clone(),
        ),
    );
    let api = ApiClient::new(&settings);
    let result = crate::video_admission::SCAIL2_TEST_MACHINE
        .scope(
            ("unqualified fixture".into(), "27.0.1".into(), None),
            super::run_video_generate_job(&api, &settings, &job, &Default::default()),
        )
        .await;
    assert!(
        matches!(result, Err(WorkerError::InvalidPayload(ref reason)) if reason.contains("no verified accelerator and host memory fit for 2 ordered character references")),
        "{result:?}"
    );
}

/// SW-7271: macOS gates SCAIL-2 plural evidence on the chip and the 26.2 minimum only. A Mac on
/// a different build or release than the capture qualifies; one below the minimum is told why.
#[cfg(all(native_lane, target_os = "macos"))]
#[tokio::test]
async fn scail_plural_mac_admission_requires_only_the_minimum_macos_version() {
    let check = |runtime: &str| {
        crate::video_admission::SCAIL2_TEST_MACHINE.scope(
            ("Apple M5 Max".into(), runtime.into(), None),
            crate::video_admission::check_scail2_plural_package("0", 2),
        )
    };
    for supported in ["26.2", "26.10", "27.0.1"] {
        check(supported).await.unwrap();
    }
    for old in ["26.1", "25.6.1"] {
        let result = check(old).await;
        assert!(
            matches!(result, Err(WorkerError::InvalidPayload(ref reason)) if reason.contains("requires macOS 26.2 or later") && reason.contains(old)),
            "{result:?}"
        );
    }
}

#[cfg(native_lane)]
#[test]
fn scail_animation_reservation_preserves_ordered_characters_and_decoder_padding() {
    let mut input = scail_plural_reservation_input();
    let spec = video_load_spec(&input);
    let mut request = take_video_request(&mut input, &CancelFlag::new());
    let reserve = |request: &GenerationRequest| {
        prepare_video_reservation(&spec, &input, request, "scail2_14b", "animate_character")
    };
    let reservation = reserve(&request).unwrap().unwrap();
    assert_eq!(reservation.plan.geometry().reference_count, 6);
    assert_eq!(
        (request.frames, reservation.plan.geometry().frames),
        (Some(61), 45)
    );
    // The live process owns 6 original pairs and 45 driving/mask pairs at 32x32. The
    // provider builds both resized f32 stacks at the render size after this snapshot.
    let mut resized = request.clone();
    resized.width = 512;
    resized.height = 512;
    let resized = reserve(&resized).unwrap().unwrap().plan;
    let physical_host = if cfg!(target_os = "macos") {
        gen_core::MemoryBudgetDomain::UnifiedMemory
    } else {
        gen_core::MemoryBudgetDomain::HostRam
    };
    let held = (2 * 6 + 2 * 45) * 32 * 32 * 3;
    let future_stacks = 2 * 45 * 512 * 512 * 3 * 4;
    assert_eq!(resized.source_bytes(physical_host), held);
    let additional =
        crate::video_admission::additional_physical_host_bytes(&resized, physical_host).unwrap();
    assert_eq!(
        additional + held,
        resized.minimum_live_bytes(physical_host).unwrap()
    );
    assert!(additional >= future_stacks);
    let candidate = reservation.geometries()[0];
    let phase = &reservation.plan.layout().phases[0];
    assert_eq!(
        (candidate.frames, candidate.decode_pass_frames),
        (45, phase.decode_chunk_frames)
    );
    assert_eq!(
        phase.decoded_frames,
        if cfg!(target_os = "macos") { 48 } else { 45 }
    );
    let generator = VideoLifecycleGenerator::new(VideoLifecycleBehavior::Success);
    let outcome = admit_video_fixture(
        &generator,
        &reservation,
        &request,
        &input,
        "scail2_14b",
        "animate_character",
        false,
    );
    assert_eq!(
        outcome,
        crate::video_admission::VideoAdmissionOutcome::default()
    );
    assert_eq!(generator.record.lock().unwrap().begin_calls, 0);
    let mut long_request = request.clone();
    let Some(Conditioning::ControlClip { frames, mask, .. }) = long_request.conditioning.last_mut()
    else {
        panic!("missing driving clip")
    };
    frames.resize(161, frames[0].clone());
    mask.resize(161, mask[0].clone());
    let long = reserve(&long_request).unwrap().unwrap();
    assert!(long.plan.layout().phases.len() > 1);
    assert!(long.plan.layout().phases[1].history_frames > 0);
    assert_eq!(
        admit_video_fixture(
            &generator,
            &long,
            &long_request,
            &input,
            "scail2_14b",
            "animate_character",
            false
        ),
        crate::video_admission::VideoAdmissionOutcome::default(),
    );
    let original = reservation.overlay.unwrap();
    // Keep each pair valid but reorder two equal-sized character images and masks.
    request.conditioning.swap(0, 2);
    request.conditioning.swap(1, 3);
    let reordered = reserve(&request).unwrap().unwrap().overlay.unwrap();
    assert_ne!(original, reordered);
    assert_eq!(
        crate::video_admission::video_curve_overlay_for_test(Some(&original)),
        crate::video_admission::video_curve_overlay_for_test(Some(&reordered))
    );
    let missing = request.conditioning.remove(1);
    assert!(matches!(
        reserve(&request),
        Err(WorkerError::InvalidPayload(_))
    ));
    request.conditioning.insert(1, missing);

    // A calibrated one-character contract reaches the ordinary ladder. The fixture substitutes
    // only the loaded provider's source evidence and completion, so no weights are opened.
    request.conditioning.drain(2..12);
    let reservation = reserve(&request).unwrap().unwrap();
    let plan = &reservation.plan;
    let geometry = plan.geometry();
    let generator = resident_video_fixture(input.engine_id);
    let admit = |warm| {
        admit_video_fixture(
            &generator,
            &reservation,
            &request,
            &input,
            "scail2_14b",
            "animate_character",
            warm,
        )
    };
    let cold = admit(false);
    assert!(cold.refusal.is_none(), "{:?}", cold.refusal);
    let warm = admit(true);
    assert!(warm.refusal.is_none(), "{:?}", warm.refusal);
    let mut context = warm
        .context
        .expect("the existing ladder selected a resident scope");
    assert_eq!(
        context.selection.strategy,
        gen_core::MemoryStrategy::Resident
    );
    assert_eq!(context.geometry, geometry);
    assert_eq!(
        cold.context.unwrap().predicted_peak_bytes - context.predicted_peak_bytes,
        1 << 30,
        "warm admission credits exactly its attributable resident bytes"
    );
    run_prepared_video_generation(
        &generator,
        &mut request,
        Some(&context),
        Some((plan, &spec)),
        &mut |_| {},
    )
    .unwrap();
    {
        let calls = generator.record.lock().unwrap();
        assert_eq!(
            (
                calls.begin_calls,
                calls.configure_calls,
                calls.generate_calls
            ),
            (1, 1, 1)
        );
        assert_eq!(
            calls.phase_geometries.as_slice(),
            &[(geometry, plan.layout().phases[0].latent_frames)]
        );
        assert_eq!(calls.finishes, [gen_core::MemoryRunOutcome::Complete]);
    }

    // Crossing a priced geometry, or replacing a same-size reference in the carrier, refuses
    // before the provider's generation method. The same mutable scope owns failure cleanup.
    context.geometry.frames -= 1;
    assert!(run_prepared_video_generation(
        &generator,
        &mut request,
        Some(&context),
        Some((plan, &spec)),
        &mut |_| {}
    )
    .is_err());
    context.geometry = geometry;
    let Conditioning::Reference { image, .. } = &mut request.conditioning[0] else {
        panic!("lost character reference")
    };
    image.pixels[0] ^= 1;
    assert!(run_prepared_video_generation(
        &generator,
        &mut request,
        Some(&context),
        Some((plan, &spec)),
        &mut |_| {}
    )
    .is_err());
    let calls = generator.record.lock().unwrap();
    assert_eq!(
        (
            calls.begin_calls,
            calls.configure_calls,
            calls.generate_calls,
            calls.finishes.len()
        ),
        (3, 3, 1, 3)
    );
}

#[test]
fn video_admission_preflights_packaged_evidence_before_live_memory_probe() {
    const WAN: &str = include_str!("wan.rs");
    let preflight = WAN
        .find("packaged_video_evidence_covers_request")
        .expect("production funnel has packaged-evidence preflight");
    let probe = WAN
        .find("live_video_runtime_state(")
        .expect("production funnel has live-memory probe");
    assert!(
        preflight < probe,
        "unsupported modes must retain direct generation before any fallible memory probe"
    );
}

#[cfg(native_lane)]
#[test]
fn video_admission_overlay_keys_the_resolved_provider_video_mode() {
    let mut input = VideoGenInput::default();
    assert_eq!(video_admission_overlay(&input, "", None).unwrap(), None);

    input.video_mode = Some("no_audio".to_owned());
    assert_eq!(
        video_admission_overlay(&input, "", None)
            .unwrap()
            .as_deref(),
        Some("provider_video_mode:no_audio"),
        "the provider-only no-audio carrier must not inherit the null-overlay T2V curve"
    );

    input.enhance_prompt = true;
    assert_eq!(
        video_admission_overlay(&input, "", None)
            .unwrap()
            .as_deref(),
        Some("enhancer:standard+provider_video_mode:no_audio"),
        "standard prompt enhancement and provider mode remain exact identity axes"
    );

    input.use_uncensored_enhancer = true;
    assert_eq!(
        video_admission_overlay(&input, "", None)
            .unwrap()
            .as_deref(),
        Some("enhancer:uncensored+provider_video_mode:no_audio"),
        "uncensored enhancement must not borrow standard prompt-enhancement evidence"
    );

    input.video_mode = None;
    assert_eq!(
        video_admission_overlay(&input, "", None)
            .unwrap()
            .as_deref(),
        Some("enhancer:uncensored"),
        "removing the request-only mode must not erase the loaded enhancer axis"
    );

    input.engine_id = "ltx_2_3";
    input.conditioning = vec![Conditioning::Reference {
        image: gen_core::Image {
            width: 768,
            height: 512,
            pixels: Vec::new(),
        },
        strength: Some(1.0),
    }];
    assert_eq!(
        video_admission_overlay(&input, "", None)
            .unwrap()
            .as_deref(),
        Some("enhancer:uncensored+reference:image:768x512:strength:3f800000"),
        "the fitted LTX image and exact strength bits must reach the evidence identity"
    );

    input.conditioning.push(Conditioning::Reference {
        image: gen_core::Image {
            width: 768,
            height: 512,
            pixels: Vec::new(),
        },
        strength: Some(1.0),
    });
    assert_eq!(
        video_admission_overlay(&input, "", None)
            .unwrap()
            .as_deref(),
        Some("enhancer:uncensored"),
        "a multi-reference request must not mint the single-reference receipt"
    );

    input.conditioning = vec![
        Conditioning::Keyframe {
            image: gen_core::Image {
                width: 768,
                height: 512,
                pixels: Vec::new(),
            },
            frame_idx: 0,
            strength: 1.0,
        },
        Conditioning::Keyframe {
            image: gen_core::Image {
                width: 768,
                height: 512,
                pixels: Vec::new(),
            },
            frame_idx: -1,
            strength: 1.0,
        },
    ];
    assert_eq!(
        video_admission_overlay(&input, "", None).unwrap().as_deref(),
        Some(
            "enhancer:uncensored+keyframe:first:image:768x512:frame:0:strength:3f800000+keyframe:last:image:768x512:frame:-1:strength:3f800000"
        ),
        "the ordered first/last carrier, shape, latent anchors, and independent strengths must reach the evidence identity"
    );

    input.conditioning.swap(0, 1);
    assert_eq!(
        video_admission_overlay(&input, "", None)
            .unwrap()
            .as_deref(),
        Some("enhancer:uncensored"),
        "reordered keyframes must not mint the ordered first/last receipt"
    );

    input.conditioning = vec![Conditioning::VideoClip {
        frames: vec![
            gen_core::Image {
                width: 768,
                height: 512,
                pixels: Vec::new()
            };
            153
        ],
        frame_idx: 0,
        strength: 1.0,
    }];
    assert_eq!(
        video_admission_overlay(&input, "", None).unwrap().as_deref(),
        Some("enhancer:uncensored+clip:append:frames:153:image:768x512:frame:0:strength:3f800000"),
        "the one IC-LoRA clip's source-frame count, image shape, appended-token anchor, and strength must be sealed"
    );

    input.conditioning = vec![
        Conditioning::VideoClip {
            frames: vec![
                gen_core::Image {
                    width: 768,
                    height: 512,
                    pixels: Vec::new(),
                };
                153
            ],
            frame_idx: 0,
            strength: 1.0,
        },
        Conditioning::VideoClip {
            frames: vec![
                gen_core::Image {
                    width: 768,
                    height: 512,
                    pixels: Vec::new(),
                };
                153
            ],
            frame_idx: -1,
            strength: 1.0,
        },
    ];
    assert_eq!(
        video_admission_overlay(&input, "", None).unwrap().as_deref(),
        Some("enhancer:uncensored+clip:append:frames:153:image:768x512:frame:0:strength:3f800000+clip:append:frames:153:image:768x512:frame:-1:strength:3f800000"),
        "the bridge must preserve both ordered endpoint clips, source-frame domains, latent anchors, and strengths"
    );

    input.conditioning.swap(0, 1);
    assert_eq!(
        video_admission_overlay(&input, "", None)
            .unwrap()
            .as_deref(),
        Some("enhancer:uncensored"),
        "reordered bridge clips must not mint the ordered endpoint receipt"
    );
    assert_eq!(
        video_admission_reference_count("ltx_2_3", "video_bridge", &input.conditioning),
        0,
        "IC-LoRA clip endpoints are temporal carriers, never image-reference count evidence"
    );
    assert_eq!(
        video_admission_reference_shape("ltx_2_3", "video_bridge", &input.conditioning),
        "none",
        "bridge must retain its temporal receipt identity after cumulative Bernini integration"
    );

    input.conditioning = vec![
        Conditioning::ControlClip {
            frames: vec![gen_core::Image {
                width: 768,
                height: 512,
                pixels: Vec::new(),
            }],
            mask: vec![gen_core::Image {
                width: 768,
                height: 512,
                pixels: Vec::new(),
            }],
            masking_strength: 0.75,
            start_frame: 0,
            mode: ReplacementMode::FaceOnly,
        },
        Conditioning::MultiReference {
            images: vec![
                gen_core::Image {
                    width: 256,
                    height: 512,
                    pixels: Vec::new(),
                },
                gen_core::Image {
                    width: 512,
                    height: 256,
                    pixels: Vec::new(),
                },
            ],
        },
    ];
    input.width = 704;
    input.height = 512;
    assert_eq!(
        video_admission_overlay(&input, "", None).unwrap().as_deref(),
        Some("enhancer:uncensored+replace_person:control:frames:1:shapes:0:768x512@768x512:frame:0:mode:FaceOnly:strength:3f400000:references:ordered_grid:2x1:count:2:shapes:0:256x512,1:512x256:composite:704x512"),
        "LTX replacement must seal the ordered control/reference carrier rather than borrowing I2V evidence"
    );
}

/// sc-20799. Outside Bernini and LTX every video carrier was keyed shape-`"other"` plus
/// `conditioning.len()`, and adapters were keyed `adapters:{N}`. Two physically different payloads
/// therefore shared one admission identity and could borrow each other's admitted peak. These are
/// the sealed replacements, asserted as SHAPE — distinct payloads differ, equal payloads are
/// stable, unpriceable shapes refuse — never as digest literals.
#[cfg(native_lane)]
#[test]
fn sealed_video_carriers_separate_payloads_that_used_to_share_one_identity() {
    let image = |width: u32, height: u32, fill: u8| gen_core::Image {
        width,
        height,
        pixels: vec![fill; (width as usize) * (height as usize) * 3],
    };
    let control = |frames: usize, fill: u8, strength: f32| Conditioning::ControlClip {
        frames: vec![image(64, 64, fill); frames],
        mask: vec![image(64, 64, 0); frames],
        masking_strength: strength,
        start_frame: 0,
        mode: Default::default(),
    };
    let overlay_for = |engine: &'static str, mode: &str, conditioning: Vec<Conditioning>| {
        let input = VideoGenInput {
            engine_id: engine,
            width: 512,
            height: 512,
            conditioning,
            ..Default::default()
        };
        video_admission_overlay(&input, mode, None)
    };

    // --- Wan-VACE replace_person: reference CARDINALITY was erased by `"other"`. ---
    let one_reference = vec![
        control(4, 1, 1.0),
        Conditioning::Reference {
            image: image(32, 32, 9),
            strength: None,
        },
    ];
    let eight_references = {
        let mut entries = vec![control(4, 1, 1.0)];
        for index in 0..8 {
            entries.push(Conditioning::Reference {
                image: image(32, 32, 9 + index),
                strength: None,
            });
        }
        entries
    };
    let single = overlay_for(
        "wan_2_2_vace_fun_14b",
        "replace_person",
        one_reference.clone(),
    )
    .unwrap()
    .expect("sealed Wan-VACE carrier");
    let many = overlay_for(
        "wan_2_2_vace_fun_14b",
        "replace_person",
        eight_references.clone(),
    )
    .unwrap()
    .expect("sealed Wan-VACE carrier");
    assert!(single.starts_with(crate::video_admission::WAN_VACE_REPLACE_RECEIPT_DOMAIN));
    assert_ne!(single, many, "one reference is not eight references");
    // The load-bearing half: curve lookup STRIPS the request seal, so the cardinality has to live
    // in the evidence axis. If it only reached the seal, one reference and eight would resolve to
    // the same curve key — exactly the borrow this seals shut.
    let strip = |overlay: &str| {
        crate::video_admission::video_curve_overlay_for_test(Some(overlay)).expect("curve overlay")
    };
    assert_ne!(
        strip(&single),
        strip(&many),
        "reference cardinality must survive seal-stripping, or the curve key is borrowable"
    );
    assert_eq!(
        single,
        overlay_for("wan_2_2_vace_fun_14b", "replace_person", one_reference)
            .unwrap()
            .unwrap(),
        "the same assembly must seal to the same identity"
    );
    // The masking strength changes the working set and is an evidence axis, not just a seal input.
    let looser = vec![
        control(4, 1, 0.5),
        Conditioning::Reference {
            image: image(32, 32, 9),
            strength: None,
        },
    ];
    assert_ne!(
        single,
        overlay_for("wan_2_2_vace_fun_14b", "replace_person", looser)
            .unwrap()
            .unwrap()
    );
    // Different driving BYTES at the same shapes change only the seal, not the evidence axis.
    let other_bytes = vec![
        control(4, 2, 1.0),
        Conditioning::Reference {
            image: image(32, 32, 9),
            strength: None,
        },
    ];
    let other_bytes = overlay_for("wan_2_2_vace_fun_14b", "replace_person", other_bytes)
        .unwrap()
        .unwrap();
    assert_ne!(single, other_bytes, "content mutation must change the seal");
    assert_eq!(
        crate::video_admission::video_curve_overlay_for_test(Some(&single)),
        crate::video_admission::video_curve_overlay_for_test(Some(&other_bytes)),
        "curve lookup strips only the request seal, so same-shape carriers share memory evidence"
    );
    // Fails CLOSED on a shape it cannot price, rather than minting a borrowable token.
    assert!(overlay_for(
        "wan_2_2_vace_fun_14b",
        "replace_person",
        vec![Conditioning::Reference {
            image: image(32, 32, 9),
            strength: None,
        }],
    )
    .is_err());

    // --- SCAIL-2: animation and replacement share one physical assembly, two working sets. ---
    let scail2 = |fill: u8| {
        vec![
            Conditioning::Reference {
                image: image(48, 48, fill),
                strength: None,
            },
            Conditioning::Mask {
                image: image(48, 48, 0),
            },
            control(6, 3, 1.0),
        ]
    };
    let animation = overlay_for("scail2_14b", "animate_character", scail2(1))
        .unwrap()
        .expect("sealed SCAIL-2 carrier");
    let replacement = overlay_for("scail2_14b", "replace_person", scail2(1))
        .unwrap()
        .expect("sealed SCAIL-2 carrier");
    assert!(animation.contains("scail2-carrier-v1:"));
    assert_ne!(
        animation, replacement,
        "the two SCAIL-2 tasks must not share one admission identity"
    );
    assert_ne!(
        animation,
        overlay_for("scail2_14b", "animate_character", scail2(2))
            .unwrap()
            .unwrap(),
        "a different identity still must change the receipt"
    );
    // SCAIL-2's advertised overlay spelling at the seam is the literal `adapter`.
    let with_adapter = VideoGenInput {
        engine_id: "scail2_14b",
        width: 512,
        height: 512,
        adapters: PreparedVideoAdapters {
            specs: vec![AdapterSpec::new(
                std::path::PathBuf::from("lightning.safetensors"),
                1.0,
                gen_core::AdapterKind::Lora,
            )],
            pins: BTreeMap::new(),
        },
        conditioning: scail2(1),
        ..Default::default()
    };
    assert!(
        video_admission_overlay(&with_adapter, "animate_character", None)
            .unwrap()
            .unwrap()
            .starts_with("adapter+")
    );

    // --- Krea Realtime v2v: the clip length and strength are the working set. ---
    let clip = |frames: usize, strength: f32| {
        vec![Conditioning::VideoClip {
            frames: vec![image(64, 64, 5); frames],
            frame_idx: 0,
            strength,
        }]
    };
    let short = overlay_for("krea_realtime_14b", "video_to_video", clip(8, 1.0))
        .unwrap()
        .expect("sealed Krea v2v carrier");
    assert!(short.starts_with(crate::video_admission::KREA_V2V_RECEIPT_DOMAIN));
    assert_ne!(
        short,
        overlay_for("krea_realtime_14b", "video_to_video", clip(64, 1.0))
            .unwrap()
            .unwrap(),
        "an 8-frame init is not a 64-frame init"
    );
    assert_ne!(
        short,
        overlay_for("krea_realtime_14b", "video_to_video", clip(8, 0.4))
            .unwrap()
            .unwrap(),
        "the v2v strength is its own axis"
    );
    assert!(overlay_for("krea_realtime_14b", "video_to_video", vec![])
        .unwrap_err()
        .to_string()
        .contains("exactly one VideoClip"));

    // --- Adapters: cardinality -> exact ordered content receipt. ---
    let with_adapters = |paths: &[&str]| VideoGenInput {
        engine_id: "wan_2_2",
        adapters: PreparedVideoAdapters {
            specs: paths
                .iter()
                .map(|path| {
                    AdapterSpec::new(
                        std::path::PathBuf::from(path),
                        1.0,
                        gen_core::AdapterKind::Lora,
                    )
                })
                .collect(),
            pins: BTreeMap::new(),
        },
        ..Default::default()
    };
    let a = video_admission_overlay(&with_adapters(&["a.safetensors"]), "text_to_video", None)
        .unwrap()
        .expect("adapter overlay");
    let b = video_admission_overlay(&with_adapters(&["b.safetensors"]), "text_to_video", None)
        .unwrap()
        .expect("adapter overlay");
    assert!(
        a.starts_with("adapters:"),
        "the seam spells it `adapters:<sha256>`"
    );
    assert_ne!(
        a, b,
        "two different single-adapter stacks are two identities"
    );
    assert_ne!(
        a,
        video_admission_overlay(
            &with_adapters(&["a.safetensors", "b.safetensors"]),
            "text_to_video",
            None
        )
        .unwrap()
        .unwrap()
    );

    // --- MultiReference count: 1 image and 8 images were both `conditioning.len() == 1`. ---
    let multi = |count: usize| {
        vec![Conditioning::MultiReference {
            images: vec![image(32, 32, 4); count],
        }]
    };
    assert_eq!(
        video_admission_reference_count("wan_2_2", "reference_to_video", &multi(1)),
        1
    );
    assert_eq!(
        video_admission_reference_count("wan_2_2", "reference_to_video", &multi(8)),
        8,
        "a MultiReference of eight is eight reference images, not one entry"
    );
}

#[cfg(native_lane)]
#[test]
fn bernini_adapter_overlay_records_exact_artifact_identity() {
    let root = tempfile::tempdir().unwrap();
    let adapter_path = root.path().join("style.safetensors");
    std::fs::write(&adapter_path, b"weights-free-adapter").unwrap();
    let input = VideoGenInput {
        engine_id: "bernini",
        adapters: PreparedVideoAdapters {
            specs: vec![AdapterSpec::new(
                adapter_path.clone(),
                0.75,
                gen_core::AdapterKind::Lora,
            )],
            pins: BTreeMap::new(),
        },
        ..Default::default()
    };

    const RECEIPT: &str = "adapters:[artifact=safetensors;path_hex=2f746d702f7374796c652e7361666574656e736f7273;digest=sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa;kind=Lora;scale_bits=3f400000;pass_scale_bits=none;expert=None;verified_bytes=20;stable=true]";
    let mut contract = gen_core::MemoryProviderContract::compatibility_default(
        "bernini",
        gen_core::MemoryBackendRealization::CandleCuda {
            device_residency: true,
            host_backed_weights: false,
            host_to_device_block_materialization: false,
            block_materialization: gen_core::MemoryWindowMaterialization::DeviceFormatTransfer,
        },
    );
    contract.formula = gen_core::MemoryFormulaKind::ComponentPhaseEnvelope {
        phases: vec![gen_core::MemoryPhase::Denoise],
        variables: vec![gen_core::MemoryFormulaVariable::OverlayBytes],
        resident_components: vec![gen_core::MemoryResidentComponent {
            id: RECEIPT.to_owned(),
            kind: gen_core::MemoryComponentKind::AdapterStack,
            resident_bytes: 20,
            bounded_by: None,
            residency: gen_core::MemoryComponentResidency::WholeRender,
        }],
    };

    assert_eq!(
        video_admission_overlay(&input, "", Some(&contract))
            .unwrap()
            .as_deref(),
        Some(crate::video_admission::bernini_adapter_receipt_axis(RECEIPT).as_str()),
        "the worker must bind the opaque request axis to the provider's load-exact receipt"
    );
    assert_eq!(
        video_admission_overlay(&input, "", None).unwrap().as_deref(),
        Some("bernini-adapter-unverified"),
        "missing provider receipt must fail closed, never trigger a second filesystem reconstruction"
    );
}

#[cfg(native_lane)]
#[test]
fn reference_video_admission_classifies_ordered_native_references() {
    let image = || Image {
        width: 32,
        height: 32,
        pixels: vec![0; 32 * 32 * 3],
    };
    let mut conditioning: Vec<_> = (0..3)
        .map(|_| Conditioning::Reference {
            image: image(),
            strength: None,
        })
        .collect();
    // The actual H3 reference carrier, including an imported checkpoint's catalog id.
    for model in ["minimax_h3_ref", "community_h3_reference"] {
        assert_eq!(
            video_admission_reference_shape(model, "reference_to_video", &conditioning),
            "multi_image"
        );
        assert_eq!(
            video_admission_reference_count(model, "reference_to_video", &conditioning),
            3
        );
    }
    conditioning.push(Conditioning::ReferenceVideo {
        frames: vec![image()],
        fps: 24.0,
        audio: None,
    });
    assert_eq!(
        video_admission_reference_shape("minimax_h3_ref", "reference_to_video", &conditioning),
        "image+reference_video"
    );
    assert_eq!(
        video_admission_reference_count("minimax_h3_ref", "reference_to_video", &conditioning),
        4
    );
    assert_eq!(
        video_admission_reference_shape("minimax_h3_ref", "reference_to_video", &[]),
        "none"
    );
    assert_eq!(
        video_admission_reference_shape("minimax_h3_ref", "text_to_video", &conditioning),
        "none"
    );
}

#[cfg(native_lane)]
#[test]
fn bernini_v2v_admission_records_one_video_clip_not_a_generic_reference() {
    let clip = Conditioning::VideoClip {
        frames: vec![Image {
            width: 2,
            height: 2,
            pixels: vec![0; 12],
        }],
        frame_idx: 0,
        strength: 1.0,
    };
    assert_eq!(
        video_admission_reference_shape("bernini", "video_to_video", &[clip]),
        "video"
    );
    assert_eq!(
        video_admission_reference_shape("bernini", "video_to_video", &[]),
        "none"
    );
    // sc-20799: a carrier admission cannot name exactly resolves to "none", the emitters' own
    // spelling for an absent reference surface. The old literal "other" was never produced by any
    // evidence record, so it matched nothing while still pooling every unnamed carrier into one key.
    assert_eq!(
        video_admission_reference_shape(
            "bernini",
            "video_to_video",
            &[Conditioning::Reference {
                image: Image {
                    width: 2,
                    height: 2,
                    pixels: vec![0; 12],
                },
                strength: Some(1.0),
            }],
        ),
        "none"
    );
}

#[cfg(native_lane)]
#[test]
fn bernini_r2v_admission_flattens_the_single_multi_reference_carrier() {
    let images = vec![
        Image {
            width: 640,
            height: 360,
            pixels: vec![11; 640 * 360 * 3],
        },
        Image {
            width: 360,
            height: 640,
            pixels: vec![29; 360 * 640 * 3],
        },
    ];
    let conditioning = vec![Conditioning::MultiReference { images }];
    assert_eq!(
        video_admission_reference_shape("bernini", "reference_to_video", &conditioning),
        "multi_image"
    );
    assert_eq!(
        video_admission_reference_count("bernini", "reference_to_video", &conditioning),
        2
    );
}

#[cfg(native_lane)]
#[test]
fn bernini_rv2v_admission_preserves_the_clip_image_partition() {
    let image = Image {
        width: 2,
        height: 2,
        pixels: vec![1; 12],
    };
    let clip = Conditioning::VideoClip {
        frames: vec![Image {
            width: 2,
            height: 2,
            pixels: vec![2; 12],
        }],
        frame_idx: 0,
        strength: 1.0,
    };
    let one_clip_one_image = vec![
        clip,
        Conditioning::MultiReference {
            images: vec![image.clone()],
        },
    ];
    assert_eq!(
        video_admission_reference_shape("bernini", "reference_video_to_video", &one_clip_one_image),
        "video+multi_image"
    );
    assert_eq!(
        video_admission_reference_count("bernini", "reference_video_to_video", &one_clip_one_image),
        2
    );

    let two_images = vec![Conditioning::MultiReference {
        images: vec![image.clone(), image],
    }];
    assert_eq!(
        video_admission_reference_shape("bernini", "reference_to_video", &two_images),
        "multi_image"
    );
    assert_eq!(
        video_admission_reference_count("bernini", "reference_to_video", &two_images),
        2
    );
    assert_eq!(
        video_admission_reference_shape("bernini", "reference_video_to_video", &two_images),
        "none",
        "zero clips plus two images must not borrow the clip-plus-image surface"
    );
}

#[cfg(native_lane)]
#[test]
fn bernini_mv2v_admission_has_a_typed_ordered_multiclip_carrier() {
    let clip = |pixel| Conditioning::VideoClip {
        frames: vec![Image {
            width: 2,
            height: 2,
            pixels: vec![pixel; 12],
        }],
        frame_idx: 0,
        strength: 1.0,
    };
    let clips = vec![clip(1), clip(2)];
    assert_eq!(
        video_admission_reference_shape("bernini", "multi_video_to_video", &clips),
        "multi_video"
    );
    assert_eq!(
        video_admission_reference_count("bernini", "multi_video_to_video", &clips),
        2
    );
    assert_eq!(
        video_admission_reference_shape("bernini", "multi_video_to_video", &[clip(1)]),
        "none"
    );
}

#[cfg(native_lane)]
#[test]
fn bernini_ads2v_admission_keeps_two_clip_roles_and_flattened_images() {
    let clip = |pixel| Conditioning::VideoClip {
        frames: vec![Image {
            width: 2,
            height: 2,
            pixels: vec![pixel; 12],
        }],
        frame_idx: 0,
        strength: 1.0,
    };
    let conditioning = vec![
        clip(1),
        clip(2),
        Conditioning::MultiReference {
            images: vec![
                Image {
                    width: 2,
                    height: 2,
                    pixels: vec![3; 12],
                },
                Image {
                    width: 2,
                    height: 2,
                    pixels: vec![4; 12],
                },
            ],
        },
    ];
    assert_eq!(
        video_admission_reference_shape("bernini", "ads2v", &conditioning),
        "ads2v"
    );
    assert_eq!(
        video_admission_reference_count("bernini", "ads2v", &conditioning),
        4
    );
    let mut crossed = conditioning.clone();
    crossed.swap(1, 2);
    assert_eq!(
        video_admission_reference_shape("bernini", "ads2v", &crossed),
        "none"
    );
}

#[cfg(native_lane)]
#[test]
fn bernini_r2v_rejects_missing_excess_and_duplicate_asset_ids_before_loading() {
    for reference_asset_ids in [
        Vec::<&str>::new(),
        vec!["a", "b", "c", "d", "e", "f", "g", "h", "i"],
        vec!["same", "same"],
    ] {
        let request = request(serde_json::json!({
            "projectId": "p",
            "model": "bernini",
            "mode": "reference_to_video",
            "prompt": "ordered subjects",
            "referenceAssetIds": reference_asset_ids,
        }));
        assert!(validate_r2v_reference_ids(&request).is_err());
    }

    let exact = request(serde_json::json!({
        "projectId": "p",
        "model": "bernini",
        "mode": "reference_to_video",
        "prompt": "ordered subjects",
        "referenceAssetIds": ["a", "b", "c", "d", "e", "f", "g", "h"],
    }));
    validate_r2v_reference_ids(&exact).expect("one ordered wrapper may contain eight distinct ids");
}

/// The shared video funnel resolves NO closure currency (sc-22738): a packaged curve, anchor or
/// bound matches a request on its identity alone, so the funnel must not read the provider
/// closure ledger at all — the lookup this test used to pin (keyed on the active lane and the
/// resolved provider id) is what made a moved closure floor a live request. The lane key itself
/// is still the resolved provider id, not the catalog alias: on macOS the Wan 5B route resolves
/// `mlx:wan2_2_ti2v_5b`.
#[cfg(target_os = "macos")]
#[test]
fn video_admission_resolves_no_closure_currency_and_keys_the_lane_on_the_resolved_provider() {
    const WAN: &str = include_str!("wan.rs");
    assert!(
        !WAN.contains("admission_closure_digest")
            && !WAN.contains("packaged_closure_digest(")
            && !WAN.contains("expected_closure_digest"),
        "the shared video funnel must not resolve or thread a closure digest (sc-22738)"
    );
    assert_eq!(
        format!(
            "{}:{}",
            crate::video_admission::LANE.as_key(),
            "wan2_2_ti2v_5b"
        ),
        "mlx:wan2_2_ti2v_5b"
    );
}

#[test]
fn video_jobs_remains_split_into_real_engine_modules() {
    const PARENT: &str = include_str!("mod.rs");
    const MODULES: &[(&str, &str, &str)] = &[
        (
            "seedvr2",
            include_str!("seedvr2.rs"),
            "pub(crate) async fn run_video_upscale_job(",
        ),
        (
            "wan",
            include_str!("wan.rs"),
            "pub(super) async fn generate_wan(",
        ),
        (
            "candle",
            include_str!("candle.rs"),
            "pub(super) async fn generate_candle_video(",
        ),
        (
            "bernini",
            include_str!("bernini.rs"),
            "pub(super) async fn generate_bernini(",
        ),
        (
            "scail2",
            include_str!("scail2.rs"),
            "pub(super) async fn generate_scail2(",
        ),
        (
            "krea_realtime",
            include_str!("krea_realtime.rs"),
            "pub(super) async fn generate_krea_realtime(",
        ),
        (
            "ltx",
            include_str!("ltx.rs"),
            "pub(super) async fn generate_ltx(",
        ),
        (
            "mochi",
            include_str!("mochi.rs"),
            "pub(super) async fn generate_mochi(",
        ),
        (
            "minimax_h3",
            include_str!("minimax_h3.rs"),
            "pub(super) async fn generate_minimax_h3(",
        ),
        (
            "svd",
            include_str!("svd.rs"),
            "pub(super) async fn generate_svd(",
        ),
        (
            "vace",
            include_str!("vace.rs"),
            "pub(super) async fn generate_wan_vace(",
        ),
    ];

    assert!(
        !PARENT.contains("include!("),
        "engine families must be real Rust modules, not textual include! composition"
    );
    for family in [
        "seedvr2",
        "wan",
        "candle",
        "bernini",
        "scail2",
        "krea_realtime",
        "ltx",
        "mochi",
        "minimax_h3",
        "svd",
        "vace",
    ] {
        assert!(
            !PARENT.contains(&format!("{family}::*")),
            "video_jobs parent must not flatten the {family} family namespace"
        );
    }
    assert!(
        PARENT.lines().count() < 2_500,
        "shared video_jobs parent re-expanded to {} lines",
        PARENT.lines().count()
    );
    for (name, source, entrypoint) in MODULES {
        assert!(
            PARENT.contains(&format!("mod {name};")),
            "video_jobs parent no longer declares the {name} module"
        );
        assert!(
            source.lines().count() >= 100,
            "{name}.rs is unexpectedly empty or collapsed"
        );
        // Check the family module's root imports, not nested test modules whose parent
        // is the family itself. This stays independent of cfg aliases on those tests.
        assert!(
            !source.lines().any(|line| line.starts_with("use super::*"))
                && source.lines().any(|line| line == "use super::prelude::*;"),
            "{name}.rs must import its parent dependencies through the explicit prelude"
        );
        assert!(
            source.contains(entrypoint),
            "{name}.rs no longer owns its principal semantic entrypoint {entrypoint}"
        );
        for (other_name, other_source, _) in MODULES {
            if other_name != name {
                assert!(
                    !other_source.contains(entrypoint),
                    "{entrypoint} belongs to {name}.rs, not {other_name}.rs"
                );
            }
        }
    }
}

#[cfg(native_lane)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VideoLifecycleBehavior {
    Success,
    SafetyReject,
    ConfigureError,
    Canceled,
    GenerateError,
}

#[cfg(native_lane)]
#[derive(Default, Debug)]
struct VideoLifecycleRecord {
    safety_checks: usize,
    begin_calls: usize,
    configure_calls: usize,
    generate_calls: usize,
    generated_memory: Vec<Option<gen_core::GenerationMemory>>,
    phase_geometries: Vec<(gen_core::MemoryGeometry, u32)>,
    finishes: Vec<gen_core::MemoryRunOutcome>,
}

#[cfg(native_lane)]
struct VideoLifecycleScope {
    record: std::sync::Arc<std::sync::Mutex<VideoLifecycleRecord>>,
    configure_error: bool,
}

#[cfg(native_lane)]
impl gen_core::MemoryRequestScope for VideoLifecycleScope {
    fn configure_request(&mut self, request: &mut GenerationRequest) -> gen_core::Result<()> {
        let mut record = self.record.lock().unwrap();
        record.configure_calls += 1;
        record.generated_memory.push(request.memory);
        if self.configure_error {
            Err(gen_core::Error::Unsupported(
                "fixture configure failure".to_owned(),
            ))
        } else {
            Ok(())
        }
    }

    fn enter_video_phase(
        &mut self,
        identity: &gen_core::render::RenderPhaseIdentity,
        latent_frames: u32,
    ) -> gen_core::Result<()> {
        self.record
            .lock()
            .unwrap()
            .phase_geometries
            .push((identity.geometry, latent_frames));
        Ok(())
    }

    fn enter_phase(&mut self, _phase: gen_core::MemoryPhase) -> gen_core::Result<()> {
        Ok(())
    }

    fn leave_phase(&mut self, _phase: gen_core::MemoryPhase) -> gen_core::Result<()> {
        Ok(())
    }

    fn configure_decode(
        &mut self,
        _tile_edge: u32,
        _overlap: u32,
        _geometry: gen_core::MemoryGeometry,
    ) -> gen_core::Result<()> {
        Ok(())
    }

    fn configure_attention(&mut self, _chunk_size: u32) -> gen_core::Result<()> {
        Ok(())
    }

    fn materialize_transformer_window(
        &mut self,
        _first_block: u32,
        _block_count: u32,
    ) -> gen_core::Result<()> {
        Ok(())
    }

    fn finish(&mut self, outcome: gen_core::MemoryRunOutcome) -> gen_core::Result<()> {
        self.record.lock().unwrap().finishes.push(outcome);
        Ok(())
    }
}

#[cfg(native_lane)]
struct VideoLifecycleGenerator {
    descriptor: gen_core::ModelDescriptor,
    contract: Option<gen_core::MemoryProviderContract>,
    behavior: VideoLifecycleBehavior,
    record: std::sync::Arc<std::sync::Mutex<VideoLifecycleRecord>>,
}

#[cfg(native_lane)]
impl VideoLifecycleGenerator {
    fn new(behavior: VideoLifecycleBehavior) -> Self {
        Self {
            descriptor: gen_core::ModelDescriptor {
                id: "video_lifecycle_fixture",
                family: "ltx",
                backend: "mlx",
                modality: gen_core::Modality::Video,
                capabilities: Default::default(),
                required_components: &[],
                control_kinds: None,
                encoder_contract: None,
                denoiser_output_latent_space: None,
            },
            contract: None,
            behavior,
            record: Default::default(),
        }
    }
}

#[cfg(native_lane)]
impl Generator for VideoLifecycleGenerator {
    fn descriptor(&self) -> &gen_core::ModelDescriptor {
        &self.descriptor
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.contract.as_ref()
    }

    fn video_memory_evidence_tier(
        &self,
        _plan: &gen_core::VideoRenderPlan,
        _request: &GenerationRequest,
    ) -> gen_core::Result<Option<gen_core::MemoryNumericTier>> {
        Ok(self.contract.as_ref().map(|_| {
            video_lifecycle_context(gen_core::MemoryStrategy::Resident)
                .selection
                .tier
        }))
    }

    fn project_video_memory_context(
        &self,
        plan: &gen_core::VideoRenderPlan,
        _request: &GenerationRequest,
        context: &mut gen_core::MemoryRunContext,
    ) -> gen_core::Result<bool> {
        assert_eq!(context.geometry, plan.geometry());
        Ok(self.contract.is_some())
    }

    fn validate(&self, _request: &GenerationRequest) -> gen_core::Result<()> {
        Ok(())
    }

    fn memory_strategy_safety_check(
        &self,
        _context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        self.record.lock().unwrap().safety_checks += 1;
        if self.behavior == VideoLifecycleBehavior::SafetyReject {
            gen_core::MemorySafetyDecision::Reject {
                reason: "fixture safety rejection".to_owned(),
            }
        } else {
            gen_core::MemorySafetyDecision::Accept
        }
    }

    fn begin_memory_strategy_request(
        &self,
        _context: &gen_core::MemoryRunContext,
    ) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope + '_>>> {
        self.record.lock().unwrap().begin_calls += 1;
        Ok(Some(Box::new(VideoLifecycleScope {
            record: self.record.clone(),
            configure_error: self.behavior == VideoLifecycleBehavior::ConfigureError,
        })))
    }

    fn generate_video_planned_with_execution_report(
        &self,
        request: &GenerationRequest,
        plan: &gen_core::VideoRenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        let scope =
            scope.expect("the worker forwards the configured scope to the planned provider");
        for phase in &plan.layout().phases {
            scope.enter_video_phase(&phase.identity, phase.latent_frames)?;
            scope.leave_phase(gen_core::MemoryPhase::Denoise)?;
        }
        self.generate_with_execution_report(request, progress)
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        _on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        {
            let mut record = self.record.lock().unwrap();
            record.generate_calls += 1;
            record.generated_memory.push(request.memory);
        }
        match self.behavior {
            VideoLifecycleBehavior::Canceled => Err(gen_core::Error::Canceled),
            VideoLifecycleBehavior::GenerateError => Err(gen_core::Error::Unsupported(
                "fixture generation failure".to_owned(),
            )),
            VideoLifecycleBehavior::Success
            | VideoLifecycleBehavior::ConfigureError
            | VideoLifecycleBehavior::SafetyReject => Ok(GenerationOutput::Video {
                frames: vec![gen_core::Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                }],
                fps: request.fps.unwrap_or(24),
                audio: None,
            }),
        }
    }
}

#[cfg(native_lane)]
fn video_lifecycle_context(strategy: gen_core::MemoryStrategy) -> gen_core::MemoryRunContext {
    gen_core::MemoryRunContext {
        selection: gen_core::MemorySelection {
            strategy,
            parameters: if strategy == gen_core::MemoryStrategy::BoundedDecode {
                gen_core::MemoryStrategyParameters {
                    decode_tile_edge: Some(256),
                    decode_overlap: Some(32),
                    ..Default::default()
                }
            } else {
                Default::default()
            },
            tier: gen_core::MemoryNumericTier {
                precision: gen_core::Precision::Bf16,
                quant: Some(gen_core::Quant::Q8),
                component_precision_floors: &[],
            },
        },
        // Fixture selections stand in for fitted/floor video syntheses, which never claim
        // Calibrated authority (see video_admission's context construction).
        optimization_authority: if strategy.is_optimized() {
            gen_core::MemoryOptimizationAuthority::Estimated
        } else {
            gen_core::MemoryOptimizationAuthority::Resident
        },
        calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
        calibration_fingerprint: "video-lifecycle-fixture-v1".to_owned(),
        load_shape: gen_core::LoadShape::EagerMaterialization,
        mode: gen_core::MemoryMode::Other("text_to_video".to_owned()),
        has_reference: false,
        use_pid: false,
        has_phases: false,
        geometry: gen_core::MemoryGeometry {
            width: 768,
            height: 512,
            batch: 1,
            frames: 121,
            reference_count: 0,
        },
        reference_resources: None,
        overlay: None,
        budget: gen_core::MemoryBudget {
            total_bytes: 64 * 1024 * 1024 * 1024,
            committed_bytes: 20 * 1024 * 1024 * 1024,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 2 * 1024 * 1024 * 1024,
        },
        predicted_peak_bytes: 18 * 1024 * 1024 * 1024,
        cache_state: gen_core::MemoryCacheState::Warm,
        evidence_revision: "fixture-evidence".to_owned(),
        low_res_start: None,
    }
}

#[cfg(native_lane)]
fn video_lifecycle_input(strategy: gen_core::MemoryStrategy) -> VideoGenInput {
    let memory =
        (strategy != gen_core::MemoryStrategy::Resident).then(|| gen_core::GenerationMemory {
            tile_vae_decode: strategy == gen_core::MemoryStrategy::BoundedDecode,
            decode_tile_edge: (strategy == gen_core::MemoryStrategy::BoundedDecode).then_some(256),
            decode_overlap: (strategy == gen_core::MemoryStrategy::BoundedDecode).then_some(32),
            ..Default::default()
        });
    VideoGenInput {
        engine_id: "video_lifecycle_fixture",
        prompt: "fixture".to_owned(),
        width: 768,
        height: 512,
        frames: 121,
        fps: 24,
        memory,
        memory_context: Some(video_lifecycle_context(strategy)),
        ..VideoGenInput::default()
    }
}

#[cfg(native_lane)]
#[test]
fn video_lifecycle_safety_rejection_prevents_begin_and_generate() {
    let generator = VideoLifecycleGenerator::new(VideoLifecycleBehavior::SafetyReject);
    let result = run_loaded_video_generation(
        &generator,
        video_lifecycle_input(gen_core::MemoryStrategy::StagedResidency),
        &CancelFlag::new(),
        &mut |_| {},
    );
    assert!(result.is_err());
    let record = generator.record.lock().unwrap();
    assert_eq!(record.safety_checks, 1);
    assert_eq!(record.begin_calls, 0);
    assert_eq!(record.configure_calls, 0);
    assert_eq!(record.generate_calls, 0);
    assert!(record.finishes.is_empty());
}

#[cfg(native_lane)]
#[test]
fn legacy_video_without_context_bypasses_memory_safety_and_generates() {
    let generator = VideoLifecycleGenerator::new(VideoLifecycleBehavior::SafetyReject);
    let mut input = video_lifecycle_input(gen_core::MemoryStrategy::Resident);
    input.memory_context = None;
    run_loaded_video_generation(&generator, input, &CancelFlag::new(), &mut |_| {})
        .expect("an unsupported/no-contract route keeps the legacy direct-generate path");
    let record = generator.record.lock().unwrap();
    assert_eq!(record.safety_checks, 0);
    assert_eq!(record.begin_calls, 0);
    assert_eq!(record.configure_calls, 0);
    assert_eq!(record.generate_calls, 1);
    assert!(record.finishes.is_empty());
}

#[cfg(native_lane)]
#[test]
fn video_lifecycle_finishes_once_for_success_cancel_error_and_configuration_failure() {
    for (behavior, expected_finish, expected_generate) in [
        (
            VideoLifecycleBehavior::Success,
            gen_core::MemoryRunOutcome::Complete,
            1,
        ),
        (
            VideoLifecycleBehavior::Canceled,
            gen_core::MemoryRunOutcome::Canceled,
            1,
        ),
        (
            VideoLifecycleBehavior::GenerateError,
            gen_core::MemoryRunOutcome::Error {
                message: "unsupported: fixture generation failure".to_owned(),
            },
            1,
        ),
        (
            VideoLifecycleBehavior::ConfigureError,
            gen_core::MemoryRunOutcome::Error {
                message: "unsupported: fixture configure failure".to_owned(),
            },
            0,
        ),
    ] {
        let generator = VideoLifecycleGenerator::new(behavior);
        let result = run_loaded_video_generation(
            &generator,
            video_lifecycle_input(gen_core::MemoryStrategy::BoundedDecode),
            &CancelFlag::new(),
            &mut |_| {},
        );
        assert_eq!(result.is_ok(), behavior == VideoLifecycleBehavior::Success);
        let record = generator.record.lock().unwrap();
        assert_eq!(record.safety_checks, 1, "{behavior:?}");
        assert_eq!(record.begin_calls, 1, "{behavior:?}");
        assert_eq!(record.configure_calls, 1, "{behavior:?}");
        assert_eq!(record.generate_calls, expected_generate, "{behavior:?}");
        assert_eq!(record.finishes, vec![expected_finish], "{behavior:?}");
        assert_eq!(
            record.generated_memory[0].unwrap().decode_tile_edge,
            Some(256)
        );
        assert_eq!(record.generated_memory[0].unwrap().decode_overlap, Some(32));
    }
}

#[cfg(native_lane)]
#[test]
fn resident_video_context_runs_the_handshake_without_overriding_provider_defaults() {
    let generator = VideoLifecycleGenerator::new(VideoLifecycleBehavior::Success);
    run_loaded_video_generation(
        &generator,
        video_lifecycle_input(gen_core::MemoryStrategy::Resident),
        &CancelFlag::new(),
        &mut |_| {},
    )
    .expect("resident request");
    let record = generator.record.lock().unwrap();
    assert_eq!(record.safety_checks, 1);
    assert_eq!(record.begin_calls, 1);
    assert_eq!(record.configure_calls, 1);
    assert_eq!(record.generate_calls, 1);
    assert_eq!(record.generated_memory, vec![None, None]);
    assert_eq!(record.finishes, vec![gen_core::MemoryRunOutcome::Complete]);
}

#[cfg(native_lane)]
#[test]
fn production_admission_handoff_drives_provider_safety_and_lifecycle() {
    let generator = VideoLifecycleGenerator::new(VideoLifecycleBehavior::Success);
    let mut input = video_lifecycle_input(gen_core::MemoryStrategy::Resident);
    input.memory = None;
    input.memory_context = None;
    let selected_memory = gen_core::GenerationMemory {
        tile_vae_decode: true,
        decode_tile_edge: Some(256),
        decode_overlap: Some(32),
        ..Default::default()
    };
    let mut request = take_video_request(&mut input, &CancelFlag::new());
    let context = apply_video_admission_outcome(
        &mut request,
        crate::video_admission::VideoAdmissionOutcome {
            memory: Some(selected_memory),
            context: Some(video_lifecycle_context(
                gen_core::MemoryStrategy::BoundedDecode,
            )),
            refusal: None,
        },
    )
    .expect("selected admission reaches the loaded input");
    run_prepared_video_generation(
        &generator,
        &mut request,
        context.as_ref(),
        None,
        &mut |_| {},
    )
    .expect("production handoff generates");
    let record = generator.record.lock().unwrap();
    assert_eq!(record.safety_checks, 1);
    assert_eq!(record.begin_calls, 1);
    assert_eq!(record.configure_calls, 1);
    assert_eq!(record.generate_calls, 1);
    assert_eq!(
        record.generated_memory,
        vec![Some(selected_memory), Some(selected_memory)]
    );
    assert_eq!(record.finishes, vec![gen_core::MemoryRunOutcome::Complete]);
}

#[test]
fn production_callback_retains_request_state_and_the_tested_admission_handoff() {
    const SOURCE: &str = include_str!("wan.rs");
    let funnel = SOURCE
        .split_once("pub(super) async fn generate_video_using(")
        .and_then(|(_, rest)| rest.split_once("// Bind the blocking generation task"))
        .map(|(body, _)| body)
        .expect("generate_video_using production callback region remains identifiable");
    assert!(
        funnel.contains("with_cached_generator_for_request_using("),
        "the production funnel must use the request-aware cache callback that supplies cold/warm, \
         load policy, external baseline, and fixed provider-resident delta"
    );
    let spec_preparation = funnel
        .find("let mut spec = video_load_spec(&input);")
        .expect("the native LoadSpec must be derived from VideoGenInput");
    // The current preparation mechanism is the cooperative checked variant: it prepares the
    // SAME native spec from the retained request state (identity + authority), under the
    // worker's cancel-aware checkpoint, and hands (spec, prepared context) to the cache. Each
    // literal below is load-bearing — dropping the retention input or the checkpoint closes this
    // contract red rather than greening a widened grep.
    let sealed_preparation = funnel
        .find("PreparedH3Load::prepare_authorized_with_check(")
        .expect("imported source authority must prepare the same native load spec");
    assert!(
        spec_preparation < sealed_preparation && funnel.contains("&mut spec,"),
        "the prepared source identity and native spec must reach the original request-aware \
         callback together, not an alternate cache route or an identity-free LoadSpec"
    );
    let normalized_funnel = funnel.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        funnel.contains("h3_preparation_checkpoint(")
            && funnel.contains("input.imported_h3_authority.clone()")
            && normalized_funnel.contains("let prepared_h3_context = h3_receipt .as_ref() .map(|receipt| crate::generator_cache::PreparedH3CacheContext {")
            && normalized_funnel.contains("receipt: receipt.clone(), });")
            && normalized_funnel.contains(
                "sceneworks_core::model_artifacts::provenance::verify_prepared_h3_component_closure_with_staging( &preparation_data_dir, &assembly, receipt.files(), &receipt.component_staging(), )",
            ),
        "the checked preparation must carry the retained request state: the cancellation \
         checkpoint, the imported source authority, and the staging-aware frozen component-closure \
         comparison over the acquired receipt files and staging authority"
    );
    let (candle, mlx) = normalized_funnel
        .split_once("#[cfg(target_os = \"macos\")] let result = {")
        .expect("the native cache acquisition must include the MLX branch");
    assert!(
        candle.contains("with_cached_generator_for_request_using( engine_id, (spec, prepared_h3_context), \"video load failed\", load_generator, run,")
            && mlx.contains("GeneratorRequestLoad::from((spec, prepared_h3_context))")
            && mlx.contains("with_cached_generator_for_request_using( engine_id, load, \"video load failed\", load_generator, run,"),
        "both platform routes must hand the prepared H3 source and its checked loader to the cache"
    );
    let (_, loader) = normalized_funnel
        .split_once("let cold_h3_receipt = h3_receipt.clone(); let load_generator = move")
        .expect("the checked loader must capture the original prepared receipt");
    let (before_load, after_load) = loader
        .split_once("let generator = load_generator(id, spec)?;")
        .expect("the checked loader must invoke the native factory with the actual spec");
    let check = "if let Some(receipt) = &cold_h3_receipt { receipt .validate(spec) .map_err(gen_core::Error::Unsupported)?; }";
    assert!(
        before_load.trim_end().ends_with(check) && after_load.trim_start().starts_with(check),
        "the loader must validate the prepared H3 seal before and after the native factory"
    );
    const CACHE: &str = include_str!("../generator_cache.rs");
    let callback = CACHE
        .split_once("pub(crate) async fn with_cached_generator_for_request_using<R>(")
        .and_then(|(_, rest)| rest.split_once("#[cfg(test)]"))
        .map(|(body, _)| body.split_whitespace().collect::<Vec<_>>().join(" "))
        .expect("the original request-aware callback remains identifiable");
    assert!(
        callback.contains("with_cached_generator_for_request_using_cache(")
            && callback.contains("with_cached_generator_for_request_using_cache_prepared(")
            && callback.contains("engine_id, load, load_error_context,")
            && callback.contains(
                "with_cached_generator_for_request_after_cold_admission_using_on_with_h3_prepared("
            )
            && callback.contains("engine_id, load.into(), load_error_context,"),
        "the original callback must forward the sealed context, rather than silently substituting \
         None before the cold/warm, policy, external-baseline and provider-delta handoff"
    );
    let cache = CACHE.split_whitespace().collect::<Vec<_>>().join(" ");
    let (_, owner) = cache
        .split_once("async fn with_cached_generator_for_request_after_cold_admission_using_on_with_h3_prepared<P, R>(")
        .expect("the cache owner must receive the prepared request");
    assert!(
        cache.contains("fn from((spec, prepared_h3): (LoadSpec, Option<PreparedH3CacheContext>)) -> Self { Self { spec, prepared_h3,")
            && owner.contains("let GeneratorRequestLoad { spec, prepared_h3,")
            && owner.contains("} = load;")
            && owner.contains("LoadIdentity::try_from_load_spec_with_h3(engine_id, &spec, prepared_h3.as_ref())?")
            && owner.contains("let generator = load_generator(engine_id, &spec)"),
        "the cache owner must build its key with the prepared context carried by GeneratorRequestLoad"
    );
    assert!(
        cache.contains("context .receipt .validate(spec) .map_err(crate::WorkerError::InvalidPayload)?; key.imported_h3 = Some((context.identity.clone(), context.receipt.files().to_vec()));"),
        "an imported H3 cache key must validate and retain the prepared identity and receipt files"
    );
    assert!(
        funnel.contains("with_uncached_generator("),
        "the in-place Candle load must use the uncached request-aware callback that captures its \
         own cold-load provider-resident delta"
    );
    assert!(
        !funnel.contains("MemoryCacheState::Cold,\n                                OffloadPolicy::Sequential,\n                                0,\n                                0,"),
        "the uncached Candle load may not forge a zero-byte provider attribution"
    );
    assert!(
        funnel.contains("apply_video_admission_outcome(&mut request, outcome)?;"),
        "the production callback must pass both selected memory and lifecycle context through the \
         same handoff exercised by production_admission_handoff_drives_provider_safety_and_lifecycle"
    );
}

#[test]
fn video_funnel_has_no_exact_t2v_admission_predicate() {
    const WAN: &str = include_str!("wan.rs");
    assert!(
        !WAN.contains("calibrated_video_memory_surface"),
        "video admission must be keyed by packaged evidence, not a hard-coded surface helper"
    );
    assert!(
        WAN.contains("reference_shape: admission_reference_shape"),
        "the funnel must carry the reference carrier to evidence admission"
    );
}

#[test]
fn sibling_video_modules_construct_private_types_through_owner_seams() {
    const CANDLE: &str = include_str!("candle.rs");
    const TESTS: &str = include_str!("tests.rs");

    assert!(
        !CANDLE.contains("ComfyuiWanExperts {"),
        "candle must construct wan-owned ComfyuiWanExperts through its owner-module constructor"
    );
    assert!(
        !TESTS.contains(&["ComfyuiWanPaths", " {"].concat()),
        "centralized tests must construct candle-owned ComfyuiWanPaths through its test fixture"
    );
}

#[test]
fn backend_neutral_video_policy_has_no_candle_twins() {
    const CANDLE: &str = include_str!("candle.rs");
    const BERNINI: &str = include_str!("bernini.rs");

    for stale_twin in [
        "fn candle_wan_lightning_on(",
        "fn candle_wan_sampling(",
        "fn candle_resolve_lightning_loras(",
        "fn candle_resolve_wan_adapters(",
        "fn candle_scail2_sampling(",
        "fn candle_scail2_engine_video_mode(",
    ] {
        assert!(
            !CANDLE.contains(stale_twin),
            "backend-neutral policy regressed to candle twin {stale_twin}"
        );
    }
    for stale_twin in [
        "fn candle_bernini_engine_id(",
        "fn candle_bernini_engine_video_mode(",
        "fn candle_bernini_raw_settings(",
    ] {
        assert!(
            !BERNINI.contains(stale_twin),
            "backend-neutral Bernini policy regressed to candle twin {stale_twin}"
        );
    }
}

#[test]
fn candle_video_families_keep_explicit_cross_module_boundaries() {
    const PARENT: &str = include_str!("mod.rs");
    const BERNINI: &str = include_str!("bernini.rs");
    const CANDLE: &str = include_str!("candle.rs");
    const TESTS: &str = include_str!("tests.rs");
    const VACE: &str = include_str!("vace.rs");
    let bernini_imports = BERNINI
        .split_once(
            "// ---------------------------------------------------------------------------",
        )
        .map(|(imports, _)| imports)
        .expect("bernini.rs keeps its imports before the family implementation banner");
    let candle_imports = CANDLE
        .split_once(
            "// ---------------------------------------------------------------------------",
        )
        .map(|(imports, _)| imports)
        .expect("candle.rs keeps its imports before the family implementation banner");
    let test_imports = TESTS
        .split_once("#[test]")
        .map(|(imports, _)| imports)
        .expect("video_jobs tests keep cfg imports before the first test");

    for dependency in ["mochi::{", "svd::{", "vace::{", "wan::{"] {
        assert!(
            candle_imports.contains(dependency),
            "candle.rs import region lost its explicit {dependency} family dependency"
        );
    }
    assert!(
        bernini_imports.contains("use super::ltx::extract_clip_frames;"),
        "Bernini's Candle import region must retain the shared LTX clip extractor"
    );
    for symbol in [
        "load_clip_anchor_frames",
        "ClipFramePosition",
        "VideoGenInput",
        "generate_video_using",
    ] {
        assert!(
            candle_imports.contains(symbol),
            "candle.rs import region lost its explicit shared dependency on {symbol}"
        );
    }
    assert!(
        VACE.contains("feature = \"backend-candle\"")
            && VACE.contains("use super::wan::ClipFramePosition;"),
        "VACE shared helpers must import only their shared Wan contract on the Candle cfg"
    );
    assert!(
        VACE.contains(
            "generate_video, resolve_wan_model_dir, resolve_wan_vace_adapters, wan_load_quant,"
        ) && VACE.contains("VideoGenInput,"),
        "VACE macOS implementation must import generation and MLX-only Wan resolvers separately"
    );
    assert!(
        !VACE.contains("use super::wan::{generate_video, ClipFramePosition")
            && !VACE.contains("ClipFramePosition, VideoGenInput"),
        "Candle-shared VACE imports must not pull in macOS-only generation symbols"
    );
    assert!(
        test_imports
            .contains("use super::{bernini::*, ltx::*, mochi::*, scail2::*, svd::*, wan::*};")
            && !test_imports
                .contains("use super::{bernini::*, ltx::*, mochi::*, svd::*, vace::*, wan::*};"),
        "Candle tests must import the shared LTX/SCAIL helpers without the unused VACE family glob"
    );
    for dispatch in [
        "generate_candle_video",
        "generate_candle_scail2",
        "generate_candle_wan_vace",
        "generate_candle_bernini",
    ] {
        assert!(
            PARENT.contains(dispatch),
            "video_jobs parent lost the Candle dispatch import for {dispatch}"
        );
    }
}

use serde_json::json;

fn request(value: Value) -> VideoRequest {
    let authored = value.as_object().unwrap();
    let mut effective = authored.clone();
    if let Some(advanced) = effective.get_mut("advanced").and_then(Value::as_object_mut) {
        advanced.retain(|key, value| {
            !value.is_null()
                || key == "mlxQuantize"
                || sceneworks_core::options::by_wire("advanced", key).is_none()
        });
        for (key, value) in advanced {
            if let Some(spec) = sceneworks_core::options::by_wire("advanced", key) {
                let lowered = match spec.shape {
                    sceneworks_core::options::Shape::Integer => {
                        sceneworks_core::options::legacy_integer(value)
                    }
                    sceneworks_core::options::Shape::Number => {
                        sceneworks_core::options::legacy_number(value).map(Value::from)
                    }
                    _ => None,
                };
                if let Some(lowered) = lowered {
                    *value = lowered;
                }
            }
        }
    }
    let mut request = VideoRequest::from_resolved(authored, &effective).unwrap();
    if effective
        .get("advanced")
        .and_then(Value::as_object)
        .is_some_and(|advanced| advanced.get("__portableFrozenSources") == Some(&Value::Bool(true)))
    {
        request.portable_aux =
            sceneworks_core::portable_aux_bindings::PortableAuxBindings::from_trusted_dispatch(
                &effective,
            )
            .unwrap();
    }
    request
}

#[test]
fn worker_video_gate_rejects_shipped_ltx23_lora_on_ltx25() {
    let request_25 = request(json!({
        "projectId": "project",
        "model": "ltx_2_5",
        "mode": "text_to_video",
        "prompt": "test",
        "loras": [{
            "id": "ltx-camera-control-static",
            "family": "ltx-video",
            "modelIds": ["ltx_2_3", "ltx_2_3_eros"]
        }]
    }));
    let error = validate_video_lora_compatibility(&request_25)
        .expect_err("2.3 adapter must fail before heartbeat on LTX-2.5");
    assert!(error.to_string().contains("declared for model ltx_2_3"));

    let request_23 = request(json!({
        "projectId": "project",
        "model": "ltx_2_3",
        "mode": "text_to_video",
        "prompt": "test",
        "loras": [{ "id": "legacy", "family": "ltx-video" }]
    }));
    validate_video_lora_compatibility(&request_23)
        .expect("legacy family-only LTX-2.3 behavior stays unchanged");
}

/// Both SCAIL modes carry the model path and one-shot admission together into the shared generator.
/// The generator cache, not these request arms, decides warm versus cold under its single-owner
/// transaction; keeping the plan structural prevents either mode from regressing to a racy external
/// peek/check or an unconditionally gated warm hit.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn both_candle_scail2_arms_attach_the_atomic_cold_load_plan() {
    const SOURCE: &str = include_str!("candle.rs");
    assert_eq!(
        SOURCE.matches("scail2_cold_load_plan(").count(),
        3,
        "one owner function and exactly two production callers must exist"
    );
    let plan = SOURCE
        .split_once("pub(super) fn scail2_cold_load_plan(")
        .expect("SCAIL-2 cold-load plan")
        .1
        .split_once("/// Windows/CUDA candle video path")
        .expect("SCAIL-2 cold-load plan boundary")
        .0;
    assert!(
        plan.contains("let tier_key = resolved.tier.key();")
            && plan.contains("&manifest_entry,\n            tier_key,"),
        "cold-load accounting must use the same resolved package tier as the model path"
    );
    let animate = SOURCE
        .split_once("pub(super) async fn generate_candle_scail2(")
        .expect("animate arm")
        .1
        .split_once("/// Resolve a candle SCAIL-2 `replace_person`")
        .expect("animate arm boundary")
        .0;
    let replace = SOURCE
        .split_once("pub(super) async fn generate_candle_scail2_replace(")
        .expect("replace arm")
        .1
        .split_once("/// Resolve the candle Wan-VACE diffusers snapshot dir")
        .expect("replace arm boundary")
        .0;
    for (name, arm) in [("animate_character", animate), ("replace_person", replace)] {
        assert!(
            arm.contains("let Scail2ColdLoadPlan {")
                && arm.contains("model_dir,")
                && arm.contains("quant,")
                && arm.contains("admission,"),
            "{name} must keep the resolved model path, exact quant tier, and cold admission together"
        );
        let input = arm
            .split_once("let input = VideoGenInput {")
            .expect("engine input")
            .1;
        assert!(
            input.contains("model_dir,"),
            "{name} must use the planned model path"
        );
        assert!(
            input.contains("quant,"),
            "{name} must pass the planned q4/q8 LoadSpec quant through the shared video telemetry path"
        );
        assert!(
            input.contains("cold_load_admission: Some(admission),"),
            "{name} must hand admission to the cache cold-miss seam"
        );
        assert!(
            !input.contains("model_dir: resolve_candle_scail2_model_dir"),
            "{name} must not retain an ungated resolver bypass"
        );
    }

    let wan = include_str!("wan.rs");
    assert!(
        wan.contains("Some(admission) => {")
            && wan.contains("let cold_load_cancel = cancel.clone();")
            && wan.contains(
                "with_cached_generator_for_request_using_cold_admission(\n                            engine_id,\n                            spec,\n                            \"video load failed\",\n                            cold_load_cancel,"
            ),
        "the shared video path must bind SCAIL admission, request accounting, and the same cancel flag at the generator-cache seam"
    );
    assert!(
        wan.contains("spec.quantize = input.quant;")
            && wan.contains("quant: input.quant,")
            && wan.contains("let video_settings = VideoSettingsSnapshot::from_input(&input);"),
        "the exact planned quant must remain in LoadSpec and completion telemetry"
    );
    let cache = include_str!("../generator_cache.rs");
    assert!(
        cache.contains("run_cached_with_access_after_cold_evict("),
        "generator cache must use the serialized evict/admit/load transaction"
    );
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn scail2_cold_admission_uses_a_fresh_bounded_probe_without_blocking_the_request_runtime() {
    const CANDLE: &str = include_str!("candle.rs");
    const GPU: &str = include_str!("../gpu.rs");
    let vram = crate::source_tests::facade_source("vram_gate.rs");
    assert!(CANDLE.contains("live_capped_budget_fresh_blocking(&gpu_id)"));
    assert!(vram.contains("crate::gpu::nvidia_vram_budget_gb_fresh_blocking(gpu_id)"));
    let helper = GPU
        .split_once("pub(crate) fn nvidia_vram_budget_gb_fresh_blocking(")
        .expect("fresh blocking NVIDIA helper")
        .1
        .split_once("/// Apple-Silicon unified-memory")
        .expect("helper boundary")
        .0;
    assert!(helper.contains("tokio::runtime::Builder::new_current_thread()"));
    assert!(helper.contains("query_gpu_utilization(gpu_id)"));
    assert!(
        !helper.contains("tokio::runtime::Handle::current()"),
        "the cache OS thread must not block the request's Tokio runtime"
    );
}

#[test]
fn seedvr2_probe_and_scratch_plan_cover_both_sequences_before_decode() {
    let stderr = r#"
          Stream #0:0: Video: h264 (High), yuv420p, 1920x1080, 30 fps
        frame=  347 fps=0.0 q=-0.0 Lsize=N/A time=00:00:11.56
        "#;
    assert_eq!(
        parse_seedvr2_source_probe(stderr),
        Some(Seedvr2SourceProbe {
            frame_count: 347,
            width: 1920,
            height: 1080,
        })
    );
    let source = seedvr2_estimated_output_bytes(347, 1920, 1080);
    let output = seedvr2_estimated_output_bytes(347, 3840, 2160);
    assert_eq!(
        seedvr2_estimated_scratch_bytes(347, 1920, 1080, 3840, 2160),
        source + output,
        "the pre-decode plan must reserve the coexisting native and upscaled PNG sequences"
    );
}

#[test]
fn seedvr2_probe_uses_effective_output_geometry_after_rotation() {
    let stderr = r#"
          Stream #0:0: Video: h264 (High), yuv420p, 1920x1080, 30 fps
        Output #0, null, to 'pipe:':
          Stream #0:0: Video: wrapped_avframe, yuv420p, 1080x1920, 30 fps
        frame=  347 fps=0.0 q=-0.0 Lsize=N/A time=00:00:11.56
        "#;
    assert_eq!(
        parse_seedvr2_source_probe(stderr),
        Some(Seedvr2SourceProbe {
            frame_count: 347,
            width: 1080,
            height: 1920,
        }),
        "rotation metadata must use the effective mapped geometry produced by the PNG decode"
    );
}

/// One `showinfo` frame line, as FFmpeg 6.1 and 8.1 both print it (the `color_range` continuation
/// line and a progress line ride along, as they do in a real log).
fn showinfo_frame_line(index: usize, pts: &str) -> String {
    format!(
        "[Parsed_showinfo_0 @ 0x61987193adc0] n:{index:4} pts:{pts:>7} pts_time:0 duration:   1001 \
         duration_time:0.0333667 fmt:yuv420p cl:left sar:1/1 s:320x240 i:P iskey:0 type:B\n\
         [Parsed_showinfo_0 @ 0x61987193adc0] color_range:unknown color_space:unknown \
         color_primaries:unknown color_trc:unknown\n\
         frame=  {index} fps=0.0 q=-0.0 size=       0kB time=00:00:00.00 bitrate=N/A speed=   0x\n"
    )
}

/// A synthetic probe log: the `config in` line for `time_base`/`frame_rate`, then one line per pts.
fn showinfo_log(time_base: &str, frame_rate: &str, pts: &[&str]) -> String {
    let mut log = format!(
        "Stream mapping:\n  Stream #0:0 -> #0:0 (h264 (native) -> wrapped_avframe (native))\n\
         [Parsed_showinfo_0 @ 0x61987193adc0] config in time_base: {time_base}, frame_rate: {frame_rate}\n\
         [Parsed_showinfo_0 @ 0x61987193adc0] config out time_base: 0/0, frame_rate: 0/0\n"
    );
    for (index, pts) in pts.iter().enumerate() {
        log.push_str(&showinfo_frame_line(index, pts));
    }
    log
}

/// sc-24391: a 29.97 fps clip is timed at exactly 30000/1001, not the sidecar's rounded (or absent,
/// hence 24) rate. The pts sit exactly on the declared grid in a 1/30000 time base.
#[test]
fn seedvr2_timing_reads_an_exact_ntsc_rate_off_the_probe_log() {
    let pts = ["0", "1001", "2002", "3003", "4004"];
    let log = showinfo_log("1/30000", "30000/1001", &pts);
    assert_eq!(
        parse_seedvr2_source_timing(&log, 5).map(|t| t.frames),
        Some(Seedvr2Timing::Constant {
            num: 30000,
            den: 1001
        })
    );
    // The frame count the log must describe is the probe's own `frame=` count.
    assert_eq!(parse_seedvr2_source_timing(&log, 4), None);
    assert_eq!(parse_seedvr2_source_timing(&log, 6), None);
}

/// A millisecond time base cannot hold 30000/1001, so a Matroska "29.97" clip's pts land up to half
/// a tick off the ideal grid. That is still the declared constant rate, not a variable-rate clip.
#[test]
fn seedvr2_timing_keeps_a_millisecond_timebase_ntsc_clip_on_its_declared_rate() {
    let pts = [
        "0", "33", "67", "100", "133", "167", "200", "234", "267", "300",
    ];
    assert_eq!(
        parse_seedvr2_source_timing(&showinfo_log("1/1000", "30000/1001", &pts), 10)
            .map(|t| t.frames),
        Some(Seedvr2Timing::Constant {
            num: 30000,
            den: 1001
        })
    );
}

/// When the declared rate does not describe the frames (a 25 fps clip declared 30), the uniform grid
/// through the first and last frames is used, reduced: exactly 25/1.
#[test]
fn seedvr2_timing_falls_back_to_the_measured_grid_when_the_declared_rate_is_wrong() {
    let pts: Vec<String> = (0..8).map(|i| (i * 512).to_string()).collect();
    let pts: Vec<&str> = pts.iter().map(String::as_str).collect();
    assert_eq!(
        parse_seedvr2_source_timing(&showinfo_log("1/12800", "30/1", &pts), 8).map(|t| t.frames),
        Some(Seedvr2Timing::Constant { num: 25, den: 1 })
    );
}

/// A genuinely variable clip (30 fps, then 15 fps) keeps every frame's own time. The last frame is
/// shown for as long as the one before it. Its first frame sits 1 s into the source, which the
/// timing carries separately so the mux can skip that much audio.
#[test]
fn seedvr2_timing_keeps_per_frame_offsets_for_a_variable_rate_clip() {
    let pts = ["90000", "93000", "96000", "102000", "108000"];
    assert_eq!(
        parse_seedvr2_source_timing(&showinfo_log("1/90000", "30/1", &pts), 5),
        Some(Seedvr2SourceTiming {
            frames: Seedvr2Timing::Variable {
                timescale: 90000,
                offsets: vec![0, 3000, 6000, 12000, 18000],
                last_duration: 6000,
            },
            start_micros: 1_000_000,
        })
    );
}

/// A source that changes resolution mid-stream makes FFmpeg rebuild the filter graph: a second
/// `config in` on the same time base, and showinfo's frame numbering starting again at 0. The
/// frames continue (sc-24391 review: this used to fail jobs the old pipeline completed).
#[test]
fn seedvr2_timing_reads_on_through_a_same_timebase_filter_reconfiguration() {
    let mut log = showinfo_log("1/90000", "30/1", &["0", "3000", "6000"]);
    log.push_str(
        "[Parsed_showinfo_0 @ 0x61987193adc0] config in time_base: 1/90000, frame_rate: 30/1\n",
    );
    log.push_str(&showinfo_frame_line(0, "9000"));
    log.push_str(&showinfo_frame_line(1, "12000"));
    assert_eq!(
        parse_seedvr2_source_timing(&log, 5),
        Some(Seedvr2SourceTiming {
            frames: Seedvr2Timing::Constant { num: 30, den: 1 },
            start_micros: 0,
        })
    );
    // …but the numbering must still restart cleanly: a skipped frame after the reconfiguration
    // is not a log describing these frames.
    let mut skipped = showinfo_log("1/90000", "30/1", &["0", "3000", "6000"]);
    skipped.push_str(
        "[Parsed_showinfo_0 @ 0x61987193adc0] config in time_base: 1/90000, frame_rate: 30/1\n",
    );
    skipped.push_str(&showinfo_frame_line(1, "12000"));
    assert_eq!(parse_seedvr2_source_timing(&skipped, 4), None);
}

/// A time base finer than a microsecond (100 ns, as Windows Media sources use) is carried in
/// microseconds, rounded per frame from the source tick rather than accumulated.
#[test]
fn seedvr2_timing_rescales_a_sub_microsecond_timebase_to_microseconds() {
    let pts = ["0", "333667", "1000000", "1333333"];
    assert_eq!(
        classify_seedvr2_timing(
            (1, 10_000_000),
            Some((30, 1)),
            &pts.iter().map(|p| p.parse().ok()).collect::<Vec<_>>()
        ),
        Some(Seedvr2Timing::Variable {
            timescale: 1_000_000,
            offsets: vec![0, 33367, 100000, 133333],
            last_duration: 33333,
        })
    );
}

/// Unusable per-frame timing (a frame without a timestamp, or timestamps that do not increase)
/// falls back to the stream's declared rate. With no declared rate either, there is nothing honest to
/// encode at and the probe fails the job rather than guess.
#[test]
fn seedvr2_timing_uses_the_declared_rate_only_when_per_frame_timing_is_unusable() {
    let nopts = showinfo_log("1/90000", "25/1", &["0", "NOPTS", "7200"]);
    assert_eq!(
        parse_seedvr2_source_timing(&nopts, 3).map(|t| t.frames),
        Some(Seedvr2Timing::Constant { num: 25, den: 1 })
    );
    let backwards = showinfo_log("1/90000", "24/1", &["0", "7500", "3750"]);
    assert_eq!(
        parse_seedvr2_source_timing(&backwards, 3).map(|t| t.frames),
        Some(Seedvr2Timing::Constant { num: 24, den: 1 })
    );
    let nothing_declared = showinfo_log("1/90000", "0/0", &["0", "NOPTS", "7200"]);
    assert_eq!(parse_seedvr2_source_timing(&nothing_declared, 3), None);
}

/// The log must describe the frames it claims to: a gap in the frame numbering, a missing `config`
/// line, or a second `config` on a different time base (a mid-stream reconfiguration, after which
/// the pts are not comparable) all refuse.
#[test]
fn seedvr2_timing_refuses_a_log_it_cannot_read_consistently() {
    let mut gap = showinfo_log("1/30000", "30000/1001", &["0", "1001"]);
    gap.push_str(&showinfo_frame_line(3, "3003"));
    assert_eq!(parse_seedvr2_source_timing(&gap, 3), None);

    let no_config: String = ["0", "1001", "2002"]
        .iter()
        .enumerate()
        .map(|(index, pts)| showinfo_frame_line(index, pts))
        .collect();
    assert_eq!(parse_seedvr2_source_timing(&no_config, 3), None);

    let mut reconfigured = showinfo_log("1/30000", "30000/1001", &["0", "1001"]);
    reconfigured.push_str(
        "[Parsed_showinfo_0 @ 0x61987193adc0] config in time_base: 1/90000, frame_rate: 30/1\n",
    );
    reconfigured.push_str(&showinfo_frame_line(2, "6006"));
    assert_eq!(parse_seedvr2_source_timing(&reconfigured, 3), None);
}

/// The concat list places every frame at its own source tick: each duration is the difference of
/// the frames' ROUNDED microsecond starts, so 1001/30000 s frames (33366.67 µs) alternate 33367 /
/// 33366 and the running total never drifts (the end lands exactly on 6006 ticks = 200200 µs).
#[test]
fn seedvr2_concat_list_writes_drift_free_microsecond_durations() {
    let timing = Seedvr2Timing::Variable {
        timescale: 30000,
        offsets: vec![0, 1001, 2002, 4004],
        last_duration: 2002,
    };
    assert_eq!(
        seedvr2_concat_list(&timing, 4).as_deref(),
        Some(
            "ffconcat version 1.0\n\
             file frame_00000.png\noption framerate 30000\nduration 0.033367\n\
             file frame_00001.png\noption framerate 30000\nduration 0.033366\n\
             file frame_00002.png\noption framerate 30000\nduration 0.066734\n\
             file frame_00003.png\noption framerate 30000\nduration 0.066733\n"
        )
    );
    // The list must describe exactly the frames on disk, and a constant-rate clip has no list.
    assert_eq!(seedvr2_concat_list(&timing, 3), None);
    assert_eq!(
        seedvr2_concat_list(&Seedvr2Timing::Constant { num: 24, den: 1 }, 4),
        None
    );
}

/// The mux bound and the asset facts come off the measured timing: 299 frames at 30000/1001 is
/// 9.976633 s (the bug bounded it at 299/24 = 12.458333 s), a variable clip is as long as its last
/// frame's end, and the recorded `fps` stays a JSON integer for a whole rate.
#[test]
fn seedvr2_mux_bound_and_asset_fps_follow_the_measured_timing() {
    let ntsc = Seedvr2Timing::Constant {
        num: 30000,
        den: 1001,
    };
    let source_timing = Seedvr2SourceTiming {
        frames: ntsc.clone(),
        start_micros: 0,
    };
    let args = seedvr2_audio_mux_args(
        Path::new("u"),
        Path::new("s"),
        Path::new("o"),
        299,
        &source_timing,
    );
    assert_eq!(
        args[args.iter().position(|a| a == "-t").unwrap() + 1],
        "9.976633"
    );
    assert!(
        !args.iter().any(|a| a == "-ss"),
        "a source whose first frame is at its start skips no audio: {args:?}"
    );
    assert_eq!(ntsc.nominal_fps(299), 30);
    let fps = ntsc.fps_json(299);
    assert!(
        fps.as_u64().is_none() && (fps.as_f64().unwrap() - 30000.0 / 1001.0).abs() < 1e-12,
        "a fractional rate is recorded exactly, not rounded: {fps}"
    );
    assert_eq!(Seedvr2Timing::from_fps(25).fps_json(10), json!(25));

    let variable = Seedvr2Timing::Variable {
        timescale: 90000,
        offsets: vec![0, 3000, 6000, 12000, 18000],
        last_duration: 6000,
    };
    let late_start = Seedvr2SourceTiming {
        frames: variable.clone(),
        start_micros: 480_000,
    };
    let args = seedvr2_audio_mux_args(
        Path::new("u"),
        Path::new("s"),
        Path::new("o"),
        5,
        &late_start,
    );
    assert_eq!(
        args[args.iter().position(|a| a == "-t").unwrap() + 1],
        "0.266667"
    );
    // The source's audio is entered 0.48 s in, where its first frame is: `-ss` is an INPUT option
    // on the source (between the picture's `-i` and the source's), never on the output.
    let source_input = args.iter().position(|a| a == "s").unwrap();
    assert_eq!(
        args[source_input - 3..source_input],
        ["-ss", "0.480000", "-i"],
        "{args:?}"
    );
    assert_eq!(args[..5], ["ffmpeg", "-nostdin", "-y", "-i", "u"]);
    assert_eq!(variable.nominal_fps(5), 19);
    // A variable clip tells x264 its real mean rate (5 frames over 24000 ticks at 90 kHz).
    assert_eq!(variable.variable_mean_rate().as_deref(), Some("75/4"));
    assert_eq!(ntsc.variable_mean_rate(), None);
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn comfyui_wan_a14b_gate_rejects_32gb_and_admits_large_card() {
    let root_guard = tempfile::Builder::new()
        .prefix("sc13621_comfy_wan_gate_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    let high = root.join("high.safetensors");
    let low = root.join("low.safetensors");
    // 2 x 20 GiB. Sparse, or this one test allocates 40 GiB of NTFS (see
    // `crate::test_fixture_disk`); the gate reads the length, not the bytes.
    for path in [&high, &low] {
        crate::test_fixture_disk::create_sparse_weights(path, 20 * 1024 * 1024 * 1024);
    }
    let make_paths =
        || ComfyuiWanPaths::test_fixture(high.clone(), low.clone(), None, None, root.to_path_buf());
    assert!(
        comfyui_wan_vram_preflight(
            make_paths(),
            "0",
            Some(crate::vram_gate::VramBudget {
                free_gb: 32.0,
                total_gb: 32.0,
            }),
        )
        .is_err(),
        "a 32 GB card must not reach the external A14B load"
    );
    assert!(
        comfyui_wan_vram_preflight(
            make_paths(),
            "0",
            Some(crate::vram_gate::VramBudget {
                free_gb: 96.0,
                total_gb: 96.0,
            }),
        )
        .is_ok(),
        "larger-card behavior remains admitted"
    );
    assert_eq!(
        candle_video_offload_policy(WAN_COMFYUI_T2V_ENGINE),
        OffloadPolicy::Sequential
    );
}

/// sc-13585: on Windows the free-space probe was inert — the old code matched an `fsutil` output
/// line containing both "avail" and "free bytes", which no modern Windows 11 layout prints, so
/// `available_disk_bytes` returned `None` and the sc-9646 disk-exhaustion guard silently
/// fail-opened on the primary candle platform. The fix uses `fs2::available_space` (a safe wrapper
/// over Win32 `GetDiskFreeSpaceExW`, no localized `fsutil` text to mis-parse), so the probe returns
/// a real, positive figure on every Windows locale — exactly where the pre-fix code returned
/// `None`. Reverting to the old scrape makes this `expect` panic (the dev box prints the modern
/// layout the matcher misses). `seedvr2_disk_guard_rejects_an_impossibly_large_clip` then exercises
/// the full guard on Windows — its rejection assertion only runs once this probe returns `Some` —
/// so together they prove the guard is armed, not just present.
///
/// Windows-only, gated to the candle lane that compiles it — runs in the `windows-candle.yml` CI
/// job (`cargo test -p sceneworks-worker --features backend-candle`).
#[cfg(all(not(unix), feature = "backend-candle"))]
#[test]
fn available_disk_bytes_reports_real_free_space_on_windows() {
    let dir = tempfile::tempdir().expect("tempdir");
    // A real, mounted scratch volume must report positive free space — the whole point of the fix
    // (the pre-fix probe returned None here, disarming the guard).
    let free = available_disk_bytes(dir.path())
        .expect("the Windows free-space probe must return a value for a real directory");
    assert!(
        free > 0,
        "a mounted scratch volume has free space, got {free}"
    );
    // Sanity bound: available space can never exceed the volume's total — pins that we read a
    // coherent volume figure rather than an arbitrary non-zero number.
    let total = fs2::total_space(dir.path()).expect("total volume space");
    assert!(
        free <= total,
        "available {free} must not exceed total {total}"
    );
}

/// sc-12297: the worker's backstop refuses a clip past the model's declared
/// `limits.hardMaxDuration` BEFORE any weights load — pinned at the seam
/// `run_video_generate_job` actually calls, not just as a sceneworks-core free function.
///
/// Kills the mutation that matters: deleting the `duration_limit_error` call from
/// `video_preflight`. Every core test stays green through that — the core function is still
/// correct, it is simply no longer CALLED — which is the precise shape of the dropped-gate bug
/// the sc-11992 review caught surviving 835 green tests.
///
/// Ungated on purpose. `mochi_preflight`'s fit gate is macOS-only, so the candle lane's ONLY
/// duration ceiling is this one; a `#[cfg(target_os = "macos")]` here would leave the platform
/// that has no other protection untested.
#[test]
fn video_preflight_refuses_a_clip_past_the_models_declared_hard_max_duration() {
    // The story's mochi_1 shape: cap 5s, asked for 30s. 30 x 30fps = 900 raw frames, which snap
    // to 901 on Mochi's 6k+1 lattice — and `901 % 6 == 1`, so the engine's own validate_request
    // ACCEPTS it. On the candle lane nothing else says no, which is what makes this gate the
    // whole defense rather than a nicety.
    let over = request(json!({
        "projectId": "p", "model": "mochi_1", "mode": "text_to_video", "prompt": "p",
        "duration": 30, "fps": 30,
        "modelManifestEntry": { "limits": { "hardMaxDuration": 5 } }
    }));
    assert_eq!(over.raw_frame_count(), 900);
    assert_eq!(
        over.frame_count(),
        901,
        "on-lattice, and the engine would accept it"
    );
    let Err(WorkerError::InvalidPayload(message)) = video_preflight(&over) else {
        panic!("a 30s clip on a 5s-capped model must be refused before the load");
    };
    assert!(message.contains("mochi_1"), "names the model: {message}");
    assert!(message.contains("5s"), "states the cap: {message}");
    assert!(message.contains("30s"), "states what was asked: {message}");

    // At-cap admits — the shipped 5s default must still run, or the gate has bricked the model.
    let at_cap = request(json!({
        "projectId": "p", "model": "mochi_1", "mode": "text_to_video", "prompt": "p",
        "duration": 5, "fps": 30,
        "modelManifestEntry": { "limits": { "hardMaxDuration": 5 } }
    }));
    assert!(
        video_preflight(&at_cap).is_ok(),
        "5s is exactly the cap and is the model's own shipped default"
    );

    // A job carrying no manifest entry (the stub lane, an uncatalogued id whose entry resolves
    // to {}) is UNCONSTRAINED — the gate never blocks without a declared cap.
    let no_entry = request(json!({
        "projectId": "p", "model": "stub-model", "mode": "text_to_video", "prompt": "p",
        "duration": 30
    }));
    assert!(
        video_preflight(&no_entry).is_ok(),
        "no cap declared => no cap"
    );

    // The pre-existing projectId invariant still holds at this seam.
    let no_project = request(json!({ "model": "mochi_1", "mode": "text_to_video" }));
    assert!(matches!(
        video_preflight(&no_project),
        Err(WorkerError::InvalidPayload(m)) if m.contains("projectId")
    ));
}

/// sc-17160: the worker's backstop refuses reference media past what the model declares, BEFORE
/// any weights load — pinned at the seam `run_video_generate_job` actually calls.
///
/// Kills the same mutation the two gates above do: deleting the `reference_limit_error` call from
/// `video_preflight`. Every `sceneworks_core::video_request` test stays green through that — the
/// function is still correct, it is simply no longer CALLED.
///
/// The audio arm is the one that matters most. An engine handed conditioning it does not consume
/// renders UNCONDITIONED, and an unconditioned render is not an error — it is a plausible-looking
/// clip that ignored the reference (the epic-1788 class). The API gate covers what it enqueues; a
/// job replayed from a pre-sc-17160 row, or produced by any future non-HTTP path, reaches the
/// engine through here.
#[test]
fn video_preflight_refuses_reference_media_past_what_the_model_declares() {
    // An already-shipped model declares none of the four keys, so it keeps 8 / 8 / 0 — and a
    // single audio reference is refused rather than silently dropped.
    let legacy_audio = request(json!({
        "projectId": "p", "model": "bernini", "mode": "reference_to_video", "prompt": "p",
        "referenceAssetIds": ["ref-1"],
        "referenceAudioAssetIds": ["voice-1"],
        "modelManifestEntry": { "limits": {} }
    }));
    let Err(WorkerError::InvalidPayload(message)) = video_preflight(&legacy_audio) else {
        panic!("a model declaring no audio-reference capability must refuse one");
    };
    assert!(message.contains("bernini"), "names the model: {message}");
    assert!(
        message.contains("takes no audio references"),
        "says the model takes none: {message}"
    );

    // The same model still admits its historical 8 images + 8 clips: the cap change moved nothing
    // for it, which is the regression this half exists to hold.
    let legacy_at_cap = request(json!({
        "projectId": "p", "model": "bernini", "mode": "reference_to_video", "prompt": "p",
        "referenceAssetIds": ["a", "b", "c", "d", "e", "f", "g", "h"],
        "sourceClipAssetIds": ["1", "2", "3", "4", "5", "6", "7", "8"],
        "modelManifestEntry": { "limits": {} }
    }));
    assert!(
        video_preflight(&legacy_at_cap).is_ok(),
        "8 images + 8 clips is exactly what bernini accepted before this story"
    );

    // A model that DECLARES the Ref2VA surface: 9 + 2 + 1 = 12 admits, 9 + 3 + 3 = 15 does not.
    let ref2va_limits = json!({
        "limits": {
            "maxReferenceAssets": 9,
            "maxSourceClipAssets": 3,
            "maxReferenceAudioAssets": 3,
            "maxCombinedReferenceAssets": 12
        }
    });
    let admitted = request(json!({
        "projectId": "p", "model": "ref2va_probe", "mode": "reference_to_video", "prompt": "p",
        "referenceAssetIds": ["a", "b", "c", "d", "e", "f", "g", "h", "i"],
        "sourceClipAssetIds": ["1", "2"],
        "referenceAudioAssetIds": ["voice-1"],
        "modelManifestEntry": ref2va_limits
    }));
    assert!(
        video_preflight(&admitted).is_ok(),
        "9 + 2 + 1 is exactly the declared 12-file budget"
    );

    let over_budget = request(json!({
        "projectId": "p", "model": "ref2va_probe", "mode": "reference_to_video", "prompt": "p",
        "referenceAssetIds": ["a", "b", "c", "d", "e", "f", "g", "h", "i"],
        "sourceClipAssetIds": ["1", "2", "3"],
        "referenceAudioAssetIds": ["v1", "v2", "v3"],
        "modelManifestEntry": ref2va_limits
    }));
    let Err(WorkerError::InvalidPayload(message)) = video_preflight(&over_budget) else {
        panic!("15 files against a declared 12 must be refused before the load");
    };
    assert!(message.contains("12"), "states the cap: {message}");
    assert!(message.contains("15"), "states what was asked: {message}");

    // A job carrying no manifest entry at all (the stub lane, an uncatalogued id) keeps the
    // defaults rather than becoming unconstrained — the audio list is new surface, so "no
    // declaration" must mean "not supported", not "anything goes".
    let no_entry = request(json!({
        "projectId": "p", "model": "stub-model", "mode": "text_to_video", "prompt": "p",
        "referenceAudioAssetIds": ["voice-1"]
    }));
    assert!(
        video_preflight(&no_entry).is_err(),
        "an undeclared model must not silently accept audio references"
    );
}

/// sc-17160: the audio references resolve through the PROJECT-RELATIVE asset path, not a bare
/// filename — the trap this story was explicitly warned about.
///
/// An asset id is not a path. It resolves through `ProjectStore::get_asset` to a project-relative
/// `file.path` recorded in the sidecar, which `safe_project_path` then joins under the project
/// root. This drives the whole chain on a real store with a real WAV on disk, and asserts the
/// decoded samples come back — a resolver that returned the right count of empty tracks would
/// pass a shape-only assertion.
///
/// The negative arms are the ones that pin the guard: an id that does not exist, and a project
/// path that is not the asset's own, must both fail loudly rather than resolve to something.
///
/// # The fixture rate is 24 kHz on purpose (sc-18650)
///
/// It used to be 32 000, which made the `sample_rate` assertion below a false green: it wrote a
/// constant to disk and read the same constant back, so it was equally satisfied by a resolver
/// that resampled and by one that did nothing — which is what the resolver actually did, leaving
/// `referenceAudioAssetIds` with ZERO reachable success paths, because
/// `Ref2VaReferences::check_audio` rejects every rate but 32 000 and no shipped SceneWorks producer
/// emits it (every `audio.sampleRates` in `builtin.models.jsonc` is 22050 / 24000 / 48000).
///
/// 24 000 is one of those real producer rates, and the ratio to the engine's 32 000 is exactly 4:3,
/// so the resampled length is a checkable number rather than "some other number": a passthrough
/// reds on the rate, and a relabel-the-header cheat reds on the length.
#[tokio::test]
async fn resolve_reference_audio_conditioning_resolves_project_relative_asset_paths() {
    let data_dir = tempfile::tempdir().expect("temp dir creates");
    let mut settings = Settings::for_test(data_dir.path().to_path_buf());
    settings.api_url = crate::tests::spawn_no_user_cancel_capture_stub().await.0;
    let api = ApiClient::new(&settings);
    let job = reference_audio_job_snapshot("job-sc17160");
    let store = ProjectStore::new(settings.data_dir.clone(), "worker");
    let project = store.create_project("sc17160").expect("project creates");
    let project_path = PathBuf::from(&project.path);

    // Two distinct clips, so an implementation that resolved one id and cloned it — or reordered
    // the list — is caught: the sample counts differ. Long enough (0.25 s / 0.5 s) that a real
    // resampler has a filter window to work in; a handful of samples is not a signal.
    //
    // Registered through `persist_generated_asset`, the same entry point the Audio Studio lane
    // writes its clips with — which today is the ONLY door an audio asset comes through, since
    // `import_asset` accepts image and video uploads only.
    const SOURCE_RATE: u32 = 24_000;
    // The engine-boundary rate, read off the resolver's own constant rather than retyped.
    use super::reference_audio::REFERENCE_AUDIO_SAMPLE_RATE;
    let mut asset_ids = Vec::new();
    for (asset_id, name, samples) in [
        ("asset_voice", "voice.wav", 6_000usize),
        ("asset_music", "music.wav", 12_000usize),
    ] {
        let media_rel = format!("assets/audio/{name}");
        let media_path = project_path.join(&media_rel);
        std::fs::create_dir_all(media_path.parent().expect("audio dir"))
            .expect("audio dir creates");
        write_wav_pcm16(
            &AudioTrack {
                // A DC level rather than silence: ffmpeg's resampler is free to trim leading and
                // trailing silence-shaped padding, and a constant signal makes the output length a
                // property of the rate conversion rather than of the content.
                samples: vec![0.25; samples],
                sample_rate: SOURCE_RATE,
                channels: 1,
            },
            &media_path,
        )
        .expect("wav writes");
        store
            .persist_generated_asset(
                &project.id,
                "job-sc17160",
                "genset-sc17160",
                &json!({
                    "type": "audio",
                    "assetId": asset_id,
                    "mediaPath": media_rel,
                    "mimeType": "audio/wav",
                    "displayName": name,
                    "createdAt": "2026-08-11T00:00:00Z",
                }),
            )
            .expect("audio asset persists");
        asset_ids.push(asset_id.to_owned());
    }

    // The recorded media path is PROJECT-RELATIVE — the fact the resolver has to honor. Asserted
    // here so this test fails on the store's contract changing rather than silently starting to
    // prove something weaker.
    let recorded = store
        .get_asset(&project.id, &asset_ids[0])
        .expect("asset reads");
    let rel = recorded["file"]["path"].as_str().expect("media path");
    assert!(
        !rel.starts_with('/') && !PathBuf::from(rel).is_absolute(),
        "the sidecar records a project-relative path, not an absolute one: {rel}"
    );

    let request = request(json!({
        "projectId": project.id,
        "model": "ref2va_probe",
        "mode": "reference_to_video",
        "prompt": "p",
        "referenceAudioAssetIds": asset_ids
    }));

    // --- Arms that never reach ffmpeg, so they run on every host ------------------------------

    // An empty request resolves to no conditioning and touches no disk — the shape every
    // already-shipped video model takes through this call.
    let bare = noop_request(&project.id);
    assert!(
        resolve_reference_audio_conditioning(&api, &settings, &job, &bare, &project_path)
            .await
            .expect("no references resolves cleanly")
            .is_empty()
    );

    // An unknown id fails loudly rather than resolving to nothing.
    let missing = request_with_audio(&project.id, &["not-an-asset"]);
    assert!(matches!(
        resolve_reference_audio_conditioning(&api, &settings, &job, &missing, &project_path).await,
        Err(WorkerError::InvalidPayload(_))
    ));

    // ...and so does a real id resolved against a DIFFERENT project root: the project-relative
    // path only means anything under the project it came from, and `safe_project_path` is what
    // keeps a sidecar path from reaching outside it (sc-4278 / F-MLXW-14).
    let elsewhere = tempfile::tempdir().expect("temp dir creates");
    assert!(matches!(
        resolve_reference_audio_conditioning(&api, &settings, &job, &request, elsewhere.path())
            .await,
        Err(WorkerError::InvalidPayload(_))
    ));

    // --- The success arm, which is a real ffmpeg transcode -------------------------------------

    if !ffmpeg_reachable() {
        eprintln!(
            "skipping the resample half of \
             resolve_reference_audio_conditioning_resolves_project_relative_asset_paths: \
             ffmpeg not found"
        );
        return;
    }

    let conditioning =
        resolve_reference_audio_conditioning(&api, &settings, &job, &request, &project_path)
            .await
            .expect("both references resolve");
    assert_eq!(conditioning.len(), 2);
    let lengths: Vec<usize> = conditioning
        .iter()
        .map(|item| match item {
            gen_core::Conditioning::ReferenceAudio { audio, strength } => {
                assert_eq!(*strength, None, "no per-reference strength knob exists yet");
                // THE contract. The asset on disk is 24 kHz; the engine hard-errors on anything
                // but this, and ships no resampler to fix it. Passing the header's rate through
                // is what made this capability unreachable (sc-18650).
                assert_eq!(
                    audio.sample_rate, REFERENCE_AUDIO_SAMPLE_RATE,
                    "the reference must reach the engine at its audio VAE's rate, not the \
                     asset's {SOURCE_RATE} Hz"
                );
                // sc-24070: normalized onto the engine's fixed two-channel layout, exactly like
                // the rate above. The source assets here are mono.
                assert_eq!(
                    audio.channels, 2,
                    "the reference reaches the engine as stereo"
                );
                // PER-CHANNEL, so the rate assertion below stays a statement about the RATE after
                // sc-24070 made the track two channels wide rather than one.
                audio.samples.len() / usize::from(audio.channels)
            }
            other => panic!("expected ReferenceAudio, got {other:?}"),
        })
        .collect();

    // A resampler that only rewrote the header would return the SOURCE counts (6 000 / 12 000).
    // The 4:3 rate ratio means a real conversion returns 8 000 / 16 000, give or take the filter's
    // own edge handling.
    for (index, (&measured, source)) in lengths.iter().zip([6_000usize, 12_000]).enumerate() {
        let expected = source * REFERENCE_AUDIO_SAMPLE_RATE as usize / SOURCE_RATE as usize;
        let drift = measured.abs_diff(expected);
        assert!(
            drift <= 128,
            "reference {index}: {source} samples @ {SOURCE_RATE} Hz must resample to about \
             {expected} @ {REFERENCE_AUDIO_SAMPLE_RATE} Hz, got {measured} (drift {drift})"
        );
    }
    assert!(
        lengths[0] < lengths[1],
        "each id decodes to ITS OWN clip, in submission order: {lengths:?}"
    );
}

/// The video reference command stays byte-identical PCM-16 now that YuE's ICL decode shares its builder.
#[test]
fn reference_audio_command_is_byte_identical_pcm16_normalization() {
    use super::reference_audio::reference_audio_ffmpeg_args;
    let args = reference_audio_ffmpeg_args(Path::new("/in/voice.wav"), Path::new("/out/ref.wav"));
    assert_eq!(
        args,
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-i",
            "/in/voice.wav",
            "-map",
            "0:a:0",
            "-vn",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            "/out/ref.wav",
        ]
    );
}

/// sc-24070: the normalization command pins the engine's CHANNEL layout as well as its rate.
///
/// The ffmpeg-free half of the defect, so it runs on every lane including hosted macOS CI, which
/// ships no ffmpeg. The engine's `ref2va` layout reserves soundtrack rows for exactly
/// `AUDIO_OUTPUT_CHANNELS` (2) while its encoder produces rows per channel SUPPLIED, and its own
/// `check_audio` gates only the rate — so a mono reference was refused after the full model load
/// ("556 reference soundtrack rows against a layout reserving 1112", real-weight render
/// 2026-09-20). `-ac` is what makes mono reachable, and it must be the one `-ac` in the command:
/// a second one would silently win and this asserts the single occurrence.
#[test]
fn reference_audio_normalization_pins_the_engines_channel_layout() {
    use super::reference_audio::{
        reference_audio_ffmpeg_args, REFERENCE_AUDIO_CHANNELS, REFERENCE_AUDIO_SAMPLE_RATE,
    };

    // The value ffmpeg would read for `flag` — and an assertion that there is only ONE, since a
    // later duplicate silently wins and would make either assertion below meaningless.
    fn value_after<'a>(args: &'a [String], flag: &str) -> Option<&'a String> {
        let at = args.iter().position(|arg| arg == flag)?;
        assert_eq!(
            args.iter().filter(|arg| *arg == flag).count(),
            1,
            "{flag} must appear exactly once — a later duplicate would silently win: {args:?}"
        );
        args.get(at + 1)
    }

    let args = reference_audio_ffmpeg_args(Path::new("/in/voice.wav"), Path::new("/out/ref.wav"));
    let channels = REFERENCE_AUDIO_CHANNELS.to_string();
    let rate = REFERENCE_AUDIO_SAMPLE_RATE.to_string();
    assert_eq!(
        value_after(&args, "-ac"),
        Some(&channels),
        "a mono voice clip must reach the engine as dual mono, and a wider one downmixed, because \
         the packed layout reserves rows for exactly {REFERENCE_AUDIO_CHANNELS} channels: {args:?}"
    );
    assert_eq!(
        value_after(&args, "-ar"),
        Some(&rate),
        "the rate normalization (sc-18650) stays: {args:?}"
    );
    // The channel flag is a normalization of the INPUT, so it has to sit in the output-option run
    // before the destination rather than after it, where ffmpeg would read it as an input option
    // for a file it is writing.
    let ac = args
        .iter()
        .position(|arg| arg == "-ac")
        .expect("-ac present");
    let dest = args
        .iter()
        .position(|arg| arg.ends_with("ref.wav"))
        .expect("destination present");
    assert!(ac < dest, "-ac must precede the output file: {args:?}");
    assert!(
        args.iter().any(|arg| arg == "pcm_s16le"),
        "`read_wav_pcm16` decodes PCM s16 only: {args:?}"
    );
}

/// sc-24070, the measured half: a MONO asset resolves to a two-channel dual-mono track and a
/// STEREO one passes through with its width intact.
///
/// Every SceneWorks TTS producer (Kokoro included) emits mono, so this is the shape "a voice to
/// match" actually arrives in. Skips when no ffmpeg is reachable, exactly as the sibling resolver
/// test does — hosted macOS CI has none, and `ffmpeg_reachable` still fails loudly on a lane that
/// declared one via `SCENEWORKS_REQUIRE_FFMPEG` (sc-19549).
#[tokio::test]
async fn resolve_reference_audio_conditioning_upmixes_a_mono_reference_to_dual_mono() {
    if !ffmpeg_reachable() {
        eprintln!(
            "skipping resolve_reference_audio_conditioning_upmixes_a_mono_reference_to_dual_mono: \
             ffmpeg not found"
        );
        return;
    }

    let data_dir = tempfile::tempdir().expect("temp dir creates");
    let mut settings = Settings::for_test(data_dir.path().to_path_buf());
    settings.api_url = crate::tests::spawn_no_user_cancel_capture_stub().await.0;
    let api = ApiClient::new(&settings);
    let job = reference_audio_job_snapshot("job-sc24070");
    let store = ProjectStore::new(settings.data_dir.clone(), "worker");
    let project = store.create_project("sc24070").expect("project creates");
    let project_path = PathBuf::from(&project.path);

    // The engine's own rate, so this test is about CHANNELS only and a resample cannot move the
    // per-channel counts it asserts.
    const RATE: u32 = 32_000;
    // 0.2 s — long enough for a real filter window.
    const FRAMES: usize = 6_400;
    // A DC level rather than silence: a dropped-and-zero-filled second channel is then visible,
    // where duplicated silence would not be. Distinct per channel on the stereo asset, so a
    // downmix-to-mono-then-upmix would be caught too.
    let pid = std::process::id();
    for (asset_id, name, channels, samples) in [
        (
            "asset_mono_voice",
            format!("mono-{pid}.wav"),
            1u16,
            vec![0.25f32; FRAMES],
        ),
        (
            "asset_stereo_voice",
            format!("stereo-{pid}.wav"),
            2u16,
            (0..FRAMES)
                .flat_map(|_| [0.25f32, -0.5f32])
                .collect::<Vec<f32>>(),
        ),
    ] {
        let media_rel = format!("assets/audio/{name}");
        let media_path = project_path.join(&media_rel);
        std::fs::create_dir_all(media_path.parent().expect("audio dir"))
            .expect("audio dir creates");
        write_wav_pcm16(
            &AudioTrack {
                samples,
                sample_rate: RATE,
                channels,
            },
            &media_path,
        )
        .expect("wav writes");
        store
            .persist_generated_asset(
                &project.id,
                "job-sc24070",
                "genset-sc24070",
                &json!({
                    "type": "audio",
                    "assetId": asset_id,
                    "mediaPath": media_rel,
                    "mimeType": "audio/wav",
                    "displayName": name,
                    "createdAt": "2026-09-20T00:00:00Z",
                }),
            )
            .expect("audio asset persists");
    }

    let request = request_with_audio(&project.id, &["asset_mono_voice", "asset_stereo_voice"]);
    let conditioning =
        resolve_reference_audio_conditioning(&api, &settings, &job, &request, &project_path)
            .await
            .expect("a mono reference must resolve — it is the only shape SceneWorks TTS emits");
    assert_eq!(conditioning.len(), 2);

    // The ENGINE's track (`gen_core::AudioTrack`), not the worker-local `AudioTrack` the fixtures
    // above are written from — the resolver's whole job is the conversion between them.
    let tracks: Vec<&gen_core::AudioTrack> = conditioning
        .iter()
        .map(|item| match item {
            gen_core::Conditioning::ReferenceAudio { audio, .. } => audio,
            other => panic!("expected ReferenceAudio, got {other:?}"),
        })
        .collect();

    for (index, track) in tracks.iter().enumerate() {
        assert_eq!(
            track.channels, 2,
            "reference {index} must reach the engine at the two channels its packed layout \
             reserves rows for"
        );
        let per_channel = track.samples.len() / 2;
        assert!(
            per_channel.abs_diff(FRAMES) <= 128,
            "reference {index}: {FRAMES} frames in must stay {FRAMES} frames out at an unchanged \
             {RATE} Hz, got {per_channel}"
        );
    }

    // The mono source arrives as DUAL mono — both channels carry the same waveform, not one
    // waveform and one silent channel.
    let mono = tracks[0];
    let mismatched = mono
        .samples
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|frame| (frame[0] - frame[1]).abs() > 1.0 / 32_768.0)
        .count();
    assert_eq!(
        mismatched,
        0,
        "an upmixed mono reference must be DUAL mono: {mismatched} of {} frames differ between \
         the two channels",
        mono.samples.len() / 2
    );

    // ...and the stereo source is NOT flattened on the way through: its two distinct channels
    // survive, so "always normalize to two" never became "always downmix then duplicate".
    let stereo = tracks[1];
    let distinct = stereo
        .samples
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|frame| (frame[0] - frame[1]).abs() > 0.1)
        .count();
    assert!(
        distinct * 10 > stereo.samples.len() / 2 * 9,
        "a stereo reference must pass through with both channels intact: only {distinct} of {} \
         frames still differ",
        stereo.samples.len() / 2
    );
}

/// A [`JobSnapshot`] for the reference-audio resolver tests. The resolver spawns ffmpeg through the
/// shared runner, which uses the id only to name the scratch directory and to address the
/// heartbeat/cancel polls. The test-owned API stub answers both, including Tokio's immediate first
/// interval tick, without contacting an ambient server or requiring a real job row.
///
/// The id is a parameter so each test is legibly its own job. The resolver's scratch directory
/// used to be named by the id alone, so two tests (or two test PROCESSES on one host — sc-25777,
/// two Windows CI runners sharing `%TEMP%`) sharing one id deleted each other's work
/// mid-transcode; it now carries a random suffix (`reference_audio_scratch_dir`), so ids no longer
/// need to be unique for isolation.
fn reference_audio_job_snapshot(id: &str) -> JobSnapshot {
    serde_json::from_value(json!({
        "id": id,
        "type": "video_generate",
        "status": "running",
        "projectId": null,
        "projectName": null,
        "payload": { "model": "ref2va_probe" },
        "result": {},
        "requestedGpu": "auto",
        "assignedGpu": null,
        "workerId": "test-worker",
        "progress": 0.0,
        "stage": "queued",
        "message": "queued",
        "error": null,
        "etaSeconds": null,
        "elapsedSeconds": null,
        "attempts": 1,
        "sourceJobId": null,
        "duplicateOfJobId": null,
        "cancelRequested": false,
        "createdAt": "2026-08-11T00:00:00Z",
        "updatedAt": "2026-08-11T00:00:00Z",
        "startedAt": null,
        "completedAt": null,
        "canceledAt": null,
        "lastHeartbeatAt": null
    }))
    .expect("the reference-audio job snapshot deserializes")
}

/// A [`VideoRequest`] carrying only a project id — the shape every video job that predates
/// sc-17160 has.
fn noop_request(project_id: &str) -> VideoRequest {
    request(json!({
        "projectId": project_id, "model": "bernini", "mode": "text_to_video", "prompt": "p"
    }))
}

/// A [`VideoRequest`] carrying the given audio reference ids.
fn request_with_audio(project_id: &str, ids: &[&str]) -> VideoRequest {
    request(json!({
        "projectId": project_id, "model": "ref2va_probe", "mode": "reference_to_video",
        "prompt": "p", "referenceAudioAssetIds": ids
    }))
}

/// sc-12347: the same backstop on the fps axis — refuses a rate the model does not advertise,
/// and admits a payload that names no rate at all.
///
/// Kills the same class of mutation: deleting the `fps_limit_error` call from `video_preflight`
/// leaves every core test green, because the core function is still correct — just not CALLED.
///
/// Ungated for the same reason as the duration test: `mochi_preflight`'s fit gate is macOS-only
/// AND is a *memory* test, so it cannot refuse an off-spec-but-affordable rate on any lane.
#[test]
fn video_preflight_refuses_an_fps_the_model_does_not_advertise() {
    let mochi_entry = json!({
        "limits": { "hardMaxDuration": 5, "fps": [30] }, "defaults": { "fps": 30 }
    });

    // The story's shape: a request that is LEGALLY 5 seconds — sc-12297's cap admits it — but
    // asks for 60fps. 5 x 60 = 300 raw frames snapping to 301, double the shipped default's
    // 151, and `301 % 6 == 1` so the engine's own validate_request ACCEPTS it. The duration gate
    // cannot see this; only the fps menu refuses it.
    let off_menu = request(json!({
        "projectId": "p", "model": "mochi_1", "mode": "text_to_video", "prompt": "p",
        "duration": 5, "fps": 60, "modelManifestEntry": mochi_entry
    }));
    assert_eq!(off_menu.raw_frame_count(), 300);
    assert_eq!(
        off_menu.frame_count(),
        301,
        "on-lattice, and the engine would accept it"
    );
    assert_eq!(
        duration_limit_error(
            &off_menu.model,
            off_menu.duration,
            &off_menu.model_manifest_entry
        ),
        None,
        "the duration cap ADMITS this request — it is legally 5 seconds"
    );
    let Err(WorkerError::InvalidPayload(message)) = video_preflight(&off_menu) else {
        panic!("60fps on a model that advertises only 30 must be refused before the load");
    };
    assert!(message.contains("mochi_1"), "names the model: {message}");
    assert!(
        message.contains("30 fps"),
        "states what is allowed: {message}"
    );
    assert!(
        message.contains("60 fps"),
        "states what was asked: {message}"
    );

    // The model's own advertised rate admits — the shipped default must still run.
    let on_menu = request(json!({
        "projectId": "p", "model": "mochi_1", "mode": "text_to_video", "prompt": "p",
        "duration": 5, "fps": 30, "modelManifestEntry": mochi_entry
    }));
    assert!(
        video_preflight(&on_menu).is_ok(),
        "30 is what mochi advertises"
    );
    assert_eq!(on_menu.frame_count(), 151);

    // THE REGRESSION THIS STORY NEARLY SHIPPED: a payload naming NO fps must be ADMITTED. It
    // resolves to the model's declared 30, not the blanket 25 — which is off mochi's menu and
    // would make this gate refuse a perfectly ordinary job (7 of the 10 shipped video models
    // are in that position, so this is the common case, not an edge).
    let no_fps = request(json!({
        "projectId": "p", "model": "mochi_1", "mode": "text_to_video", "prompt": "p",
        "duration": 5, "modelManifestEntry": mochi_entry
    }));
    assert_eq!(
        no_fps.fps, 30,
        "resolved from the model's declared defaults.fps"
    );
    assert!(
        video_preflight(&no_fps).is_ok(),
        "an fps-less payload must not be refused by the menu"
    );
    assert_eq!(
        no_fps.frame_count(),
        151,
        "the frame count the manifest documents"
    );

    // A job carrying no manifest entry is UNCONSTRAINED — never block without a declared menu.
    let no_entry = request(json!({
        "projectId": "p", "model": "stub-model", "mode": "text_to_video", "prompt": "p",
        "duration": 5, "fps": 60
    }));
    assert!(
        video_preflight(&no_entry).is_ok(),
        "no menu declared => no menu"
    );
}

/// sc-19426: the same backstop on the SAMPLING axis — refuses a step count under the model's
/// declared `limits.hardMinSteps`, and admits a payload that names no step count at all.
///
/// Kills the same class of mutation: deleting the `steps_limit_error` call from `video_preflight`
/// leaves every core test green, because the core function is still correct — just not CALLED.
///
/// Ungated for the same reason as the two above: no other gate on any lane looks at steps, so this
/// is the whole backstop rather than a nicety.
#[test]
fn video_preflight_refuses_a_step_count_under_the_models_declared_floor() {
    let h3_entry = json!({
        "limits": {
            "durations": [5.1667], "hardMinDuration": 5.1667, "hardMaxDuration": 14.375,
            "hardMinSteps": 2, "fps": [24]
        },
        "defaults": { "duration": 5.1667, "fps": 24, "steps": 50 }
    });

    // The story's shape: a request the other three gates ALL admit — 5.1667s is exactly the
    // duration floor, 24 fps is the model's one advertised cadence, no references — that still
    // hands the scheduler a one-point sigma grid it cannot build a single evaluation from.
    let one_step = request(json!({
        "projectId": "p", "model": "minimax_h3", "mode": "text_to_video", "prompt": "p",
        "duration": 5.1667, "fps": 24, "advanced": { "steps": 1 },
        "modelManifestEntry": h3_entry
    }));
    assert_eq!(
        duration_limit_error(
            &one_step.model,
            one_step.duration,
            &one_step.model_manifest_entry
        ),
        None,
        "the duration bounds ADMIT this request — it is exactly the shortest legal clip"
    );
    assert_eq!(
        fps_limit_error(
            &one_step.model,
            one_step.fps,
            &one_step.model_manifest_entry
        ),
        None,
        "…and 24 is the only rate it advertises"
    );
    let Err(WorkerError::InvalidPayload(message)) = video_preflight(&one_step) else {
        panic!("1 step on a model with a 2-step floor must be refused before the load");
    };
    assert!(message.contains("minimax_h3"), "names the model: {message}");
    assert!(
        message.contains("at least 2 sampling steps"),
        "states the floor: {message}"
    );
    assert!(
        message.contains("asks for 1."),
        "states what was asked: {message}"
    );

    // The model's own shipped default admits — 50 steps must still run, or the gate has bricked
    // the model it was added for.
    let default_steps = request(json!({
        "projectId": "p", "model": "minimax_h3", "mode": "text_to_video", "prompt": "p",
        "duration": 5.1667, "fps": 24, "advanced": { "steps": 50 },
        "modelManifestEntry": h3_entry
    }));
    assert!(video_preflight(&default_steps).is_ok(), "50 is the default");

    // A payload naming NO steps must be ADMITTED. `advanced` is a verbatim passthrough map with no
    // blanket step count, so an omitted `steps` means "the engine picks" — inventing one here would
    // refuse ordinary jobs, which is the regression the fps gate above nearly shipped.
    let no_steps = request(json!({
        "projectId": "p", "model": "minimax_h3", "mode": "text_to_video", "prompt": "p",
        "duration": 5.1667, "fps": 24, "modelManifestEntry": h3_entry
    }));
    assert!(
        video_preflight(&no_steps).is_ok(),
        "a steps-less payload must not be refused by the floor"
    );

    // A job carrying no manifest entry is UNCONSTRAINED — never block without a declared floor.
    let no_entry = request(json!({
        "projectId": "p", "model": "stub-model", "mode": "text_to_video", "prompt": "p",
        "advanced": { "steps": 1 }
    }));
    assert!(
        video_preflight(&no_entry).is_ok(),
        "no floor declared => no floor"
    );
}

/// sc-19502: the same backstop for the EXACT-value menu — refuses a step count off the model's
/// declared `limits.steps` on BOTH sides, and admits a payload that names no step count at all.
///
/// The worker gate is what makes the constraint hold for a job that did NOT come through the HTTP
/// route — a replayed pre-sc-19502 row, or any future non-HTTP producer. It matters more here than
/// for the floor: this is the last gate before the engine, and on the mlx lane the engine used to
/// accept anything and silently render its baked schedule, so a job that slipped past enqueue had
/// nothing downstream to catch it.
///
/// Kills the same mutation class: deleting the `steps_limit_error` call from `video_preflight`
/// leaves every core test green, because the core function is still correct — just not CALLED.
#[test]
fn video_preflight_refuses_a_step_count_off_the_models_declared_menu() {
    // The shipped LTX-2.3 shape: one legal count, and it is the model's own default.
    let ltx_entry = json!({
        "limits": { "steps": [8], "fps": [24, 25, 30], "hardMaxDuration": 15 },
        "defaults": { "duration": 6, "fps": 25, "steps": 8 }
    });

    // OVER the menu — the case a floor-shaped key would have admitted, and the case the story
    // names: it used to reach the engine and then 400 late on candle / render silently on mlx.
    let thirty = request(json!({
        "projectId": "p", "model": "ltx_2_3", "mode": "text_to_video", "prompt": "p",
        "duration": 6.0, "fps": 24, "advanced": { "steps": 30 },
        "modelManifestEntry": ltx_entry
    }));
    assert_eq!(
        fps_limit_error(&thirty.model, thirty.fps, &thirty.model_manifest_entry),
        None,
        "the other gates ADMIT this request — only the step menu refuses it"
    );
    let Err(WorkerError::InvalidPayload(message)) = video_preflight(&thirty) else {
        panic!("30 steps on a model with an exact 8-step menu must be refused before the load");
    };
    assert!(message.contains("ltx_2_3"), "names the model: {message}");
    assert!(
        message.contains("fixed 8-step schedule"),
        "states the legal value: {message}"
    );
    assert!(
        message.contains("asks for 30 steps"),
        "states what was asked: {message}"
    );

    // UNDER the menu is refused too, so the menu is not secretly a ceiling.
    let four = request(json!({
        "projectId": "p", "model": "ltx_2_3", "mode": "text_to_video", "prompt": "p",
        "duration": 6.0, "fps": 24, "advanced": { "steps": 4 },
        "modelManifestEntry": ltx_entry
    }));
    assert!(
        matches!(video_preflight(&four), Err(WorkerError::InvalidPayload(_))),
        "4 is off the menu as well"
    );

    // The model's own shipped default admits, or the gate has bricked the model it was added for.
    let on_menu = request(json!({
        "projectId": "p", "model": "ltx_2_3", "mode": "text_to_video", "prompt": "p",
        "duration": 6.0, "fps": 24, "advanced": { "steps": 8 },
        "modelManifestEntry": ltx_entry
    }));
    assert!(video_preflight(&on_menu).is_ok(), "8 is the menu");

    // A payload naming NO steps must be ADMITTED — an omitted `steps` means "run the baked
    // schedule", which is the ordinary path for every distilled model.
    let no_steps = request(json!({
        "projectId": "p", "model": "ltx_2_3", "mode": "text_to_video", "prompt": "p",
        "duration": 6.0, "fps": 24, "modelManifestEntry": ltx_entry
    }));
    assert!(
        video_preflight(&no_steps).is_ok(),
        "a steps-less payload must not be refused by the menu"
    );

    // A job carrying no manifest entry is UNCONSTRAINED — never block without a declared menu.
    let no_entry = request(json!({
        "projectId": "p", "model": "stub-model", "mode": "text_to_video", "prompt": "p",
        "advanced": { "steps": 30 }
    }));
    assert!(
        video_preflight(&no_entry).is_ok(),
        "no menu declared => no menu"
    );
}

// -----------------------------------------------------------------------------------------
// Mochi 1 (epic 1788 / sc-11992). These sit on the SUPERSET cfg because the tier resolver, the
// stride and the on-demand fetches are SHARED by both lanes (one repo, both backends) — so they
// run on the macOS lane AND on the windows-candle lane, which is what makes the candle half
// genuinely covered rather than asserted.
// -----------------------------------------------------------------------------------------

/// Build a Mochi model root in the A6 installed layout: tier dirs as SIBLINGS of the shared
/// T5/tokenizer/VAE co-requisite. `tiers` lists the tier dirs to materialize.
#[cfg(native_lane)]
fn mochi_root(tag: &str, tiers: &[&str], shared: bool) -> tempfile::TempDir {
    let root_guard = tempfile::Builder::new()
        .prefix(&format!("mochi_root_{tag}_"))
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    for tier in tiers {
        let transformer = root.join(tier).join("transformer");
        std::fs::create_dir_all(&transformer).unwrap();
        std::fs::write(transformer.join("model.safetensors"), b"w").unwrap();
        let (quantized, bits) = match *tier {
            "q4" => (true, 4),
            "q8" => (true, 8),
            _ => (false, 0),
        };
        let manifest = if quantized {
            // A shipped packed tier carries `quantize_config.json`; the pinned candle loader reads
            // the tier's bits from it and refuses a `spec.quantize` it cannot confirm.
            std::fs::write(
                root.join(tier).join("quantize_config.json"),
                json!({ "quantization": { "bits": bits, "group_size": 64 } }).to_string(),
            )
            .unwrap();
            json!({ "quantized": true, "quantization_bits": bits, "quantization_group_size": 64 })
        } else {
            json!({ "quantized": false })
        };
        std::fs::write(
            root.join(tier).join("split_model.json"),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();
    }
    if shared {
        for component in ["text_encoder", "tokenizer", "vae"] {
            std::fs::create_dir_all(root.join(component)).unwrap();
        }
        // The pinned video plan reads the shared codec geometry before any weights; `{}` takes
        // the real checkpoint's defaults (as `mochi_root_real_sized` does).
        std::fs::write(root.join("vae/config.json"), b"{}").unwrap();
    }
    root_guard
}

#[cfg(native_lane)]
fn mochi_request(advanced: Value) -> VideoRequest {
    request(json!({
        "projectId": "p",
        "model": "mochi_1",
        "mode": "text_to_video",
        "prompt": "a calico kitten",
        "advanced": advanced,
    }))
}

#[cfg(native_lane)]
#[test]
fn mochi_receipts_are_atomic_across_tier_and_shared_corequisite() {
    let data = tempfile::tempdir().unwrap();
    let hub = data.path().join("hub");
    let _env = crate::test_env::EnvVars::set(&[("HF_HUB_CACHE", hub.to_str().unwrap())]);
    let repo_cache = hub.join("models--SceneWorks--mochi-1-mlx");
    let installed_revision = "1111111111111111111111111111111111111111";
    let newer_revision = "2222222222222222222222222222222222222222";
    let installed = repo_cache.join("snapshots").join(installed_revision);
    let newer = repo_cache.join("snapshots").join(newer_revision);
    for root in [&installed, &newer] {
        std::fs::create_dir_all(root.join("q4/transformer")).unwrap();
        std::fs::write(root.join("q4/transformer/model.safetensors"), b"x").unwrap();
        std::fs::write(root.join("q4/split_model.json"), b"{}").unwrap();
        for component in ["text_encoder", "tokenizer", "vae"] {
            std::fs::create_dir_all(root.join(component)).unwrap();
            std::fs::write(root.join(component).join("receipt-file"), b"x").unwrap();
        }
    }
    std::fs::create_dir_all(repo_cache.join("refs")).unwrap();
    std::fs::write(repo_cache.join("refs/main"), newer_revision).unwrap();
    let marker = data
        .path()
        .join("models")
        .join(safe_download_dir(MOCHI_REPO));
    std::fs::create_dir_all(&marker).unwrap();
    let receipt = |variant: &str, revision: &str, files: Value| {
        json!({
            "repo": MOCHI_REPO, "modelId": "mochi_1", "variant": variant,
            "snapshotRevision": revision, "resolvedFiles": files
        })
    };
    let write_receipts = |tier_revision: &str, shared_revision: &str| {
        std::fs::write(marker.join(INSTALL_MARKER), serde_json::to_vec(&json!({
                "repo": MOCHI_REPO,
                "receipts": [
                    receipt("q4", tier_revision, json!(["q4/split_model.json", "q4/transformer/model.safetensors"])),
                    receipt("default", shared_revision, json!(["text_encoder/receipt-file", "tokenizer/receipt-file", "vae/receipt-file"]))
                ]
            })).unwrap()).unwrap();
    };
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let request = mochi_request(json!({ "mlxQuantize": 4 }));

    write_receipts(installed_revision, installed_revision);
    assert_eq!(
        resolve_mochi_model_dir(&settings, &request).unwrap(),
        installed.join("q4")
    );
    write_receipts(installed_revision, newer_revision);
    assert_ne!(
        resolve_mochi_model_dir(&settings, &request).unwrap(),
        installed.join("q4")
    );
}

/// `advanced.mlxQuantize` selects WHICH TIER DIR to load — the story's "selecting q4/q8/bf16
/// loads the right tier" AC. A tier is a DIRECTORY, not a requant toggle (`supported_quants: &[]`
/// on both descriptors), so this mapping is the entire quant mechanism.
#[cfg(native_lane)]
#[test]
fn mochi_tier_order_maps_mlx_quantize_to_a_tier_dir() {
    // No explicit pick ⇒ q4-first (the video lane's sc-10859 carve-out; bf16 never a default).
    assert_eq!(mochi_tier_order(&mochi_request(json!({}))), &["q4", "q8"]);
    assert!(!mochi_tier_order(&mochi_request(json!({}))).contains(&"bf16"));
    // Explicit small ⇒ still q4-first.
    assert_eq!(
        mochi_tier_order(&mochi_request(json!({ "mlxQuantize": 4 }))),
        &["q4", "q8"]
    );
    // q8 ⇒ q8-first. Accepted as int OR string (the manifest/UI can send either).
    assert_eq!(
        mochi_tier_order(&mochi_request(json!({ "mlxQuantize": 8 }))),
        &["q8", "q4"]
    );
    assert_eq!(
        mochi_tier_order(&mochi_request(json!({ "mlxQuantize": "8" }))),
        &["q8", "q4"]
    );
    // Dense bf16 ⇒ the `<= 0` opt-in rule, and a literal 16 (bf16 IS 16-bit).
    for dense in [json!({ "mlxQuantize": 0 }), json!({ "mlxQuantize": -1 })] {
        assert_eq!(
            mochi_tier_order(&mochi_request(dense)),
            &["bf16", "q8", "q4"]
        );
    }
    assert_eq!(
        mochi_tier_order(&mochi_request(json!({ "mlxQuantize": 16 }))),
        &["bf16", "q8", "q4"]
    );
}

/// The resolver returns the TIER DIR (not the model root), honors the requested tier, and folds
/// in the shared co-requisite gate. Pins the `WeightsSource::Dir` = tier-dir contract the
/// provider's parent-resolution (`resolve_component_root`) depends on.
#[cfg(native_lane)]
#[test]
fn resolve_mochi_model_dir_picks_the_requested_tier_dir() {
    let root_guard = mochi_root("resolve", &["q4", "q8", "bf16"], true);
    let root = root_guard.path();
    let settings = Settings {
        data_dir: root.join("unused-data-dir"),
        ..crate::test_env::offline_settings()
    };
    // Route the resolver at the fixture via the operator override.
    temp_env_var(MOCHI_DIR_ENV, root.to_str().unwrap(), || {
        for (advanced, want) in [
            (json!({}), "q4"),
            (json!({ "mlxQuantize": 4 }), "q4"),
            (json!({ "mlxQuantize": 8 }), "q8"),
            (json!({ "mlxQuantize": 0 }), "bf16"),
        ] {
            let dir = resolve_mochi_model_dir(&settings, &mochi_request(advanced.clone()))
                .unwrap_or_else(|e| panic!("resolve {advanced} failed: {e:?}"));
            assert_eq!(
                dir,
                root.join(want),
                "advanced {advanced} must resolve the {want} TIER dir"
            );
            // The tier dir's parent is the model root — where the provider finds the shared
            // T5/VAE. If the resolver ever returned the root itself this breaks.
            assert_eq!(dir.parent().unwrap(), root);
        }
    });
}

/// The product's tier resolver must hand the bundled Mochi loaders a snapshot whose shared T5
/// index is confined to that repository. HF blob links remain loadable; an index that selects a
/// sibling outside the shared component and repository blobs fails before any shard is returned.
#[cfg(all(unix, native_lane))]
#[test]
fn cached_mochi_tier_preserves_shared_encoder_blob_boundary() {
    use std::os::unix::fs::symlink;

    let _env = crate::test_env::EnvVars::set(&[
        ("HF_HUB_CACHE", ""),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", ""),
        (MOCHI_DIR_ENV, ""),
    ]);
    let data = tempfile::tempdir().unwrap();
    let repo =
        sceneworks_core::hf_home::huggingface_repo_cache_path(data.path(), MOCHI_REPO).unwrap();
    let root = repo.join("snapshots/0123456789abcdef0123456789abcdef01234567");
    let tier = root.join("q4");
    for dir in [
        tier.join("transformer"),
        root.join("text_encoder/nested"),
        root.join("tokenizer"),
        root.join("vae"),
        repo.join("blobs"),
    ] {
        std::fs::create_dir_all(dir).unwrap();
    }
    std::fs::write(tier.join("split_model.json"), b"{}").unwrap();
    std::fs::write(tier.join("transformer/model.safetensors"), b"tier").unwrap();
    let blob = repo.join("blobs/accepted");
    std::fs::write(&blob, b"encoder").unwrap();
    let encoder = root.join("text_encoder");
    symlink(&blob, encoder.join("nested/accepted.safetensors")).unwrap();
    let index = encoder.join("model.safetensors.index.json");
    std::fs::write(
        &index,
        json!({"weight_map": {"w": "nested/accepted.safetensors"}}).to_string(),
    )
    .unwrap();

    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let selected = resolve_mochi_model_dir(&settings, &mochi_request(json!({}))).unwrap();
    assert_eq!(selected, tier);
    let shared = selected.parent().unwrap().join("text_encoder");
    let roots = gen_core::safetensors_shards::snapshot_shard_roots(&shared).unwrap();
    assert!(roots.contains(&std::fs::canonicalize(repo.join("blobs")).unwrap()));
    let selected_shards = gen_core::safetensors_shards::resolve_indexed_safetensors_shards(
        &shared,
        "model.safetensors.index.json",
        &roots,
    )
    .unwrap()
    .unwrap();
    assert_eq!(selected_shards.len(), 1);
    assert_eq!(
        selected_shards[0].loader_path,
        encoder.join("nested/accepted.safetensors")
    );
    assert_eq!(
        selected_shards[0].canonical_path,
        blob.canonicalize().unwrap()
    );

    std::fs::write(
        &index,
        json!({"weight_map": {"w": "../../outside.safetensors"}}).to_string(),
    )
    .unwrap();
    let error = gen_core::safetensors_shards::resolve_indexed_safetensors_shards(
        &shared,
        "model.safetensors.index.json",
        &roots,
    )
    .expect_err("the selected Mochi snapshot must reject an escaping encoder index");
    assert!(error.to_string().contains("invalid shard path"), "{error}");

    let foreign = data.path().join("outside.safetensors");
    std::fs::write(&foreign, b"foreign").unwrap();
    symlink(&foreign, encoder.join("nested/foreign.safetensors")).unwrap();
    std::fs::write(
        &index,
        json!({"weight_map": {"w": "nested/foreign.safetensors"}}).to_string(),
    )
    .unwrap();
    let error = gen_core::safetensors_shards::resolve_indexed_safetensors_shards(
        &shared,
        "model.safetensors.index.json",
        &roots,
    )
    .expect_err("a cached model must not follow a link outside its own repository");
    assert!(
        error.to_string().contains("outside authorized shard roots"),
        "{error}"
    );
}

/// A complete tier with NO shared co-requisite must NOT resolve. The T5/tokenizer/VAE are a
/// SEPARATE download (`coRequisite`, sc-9696), so "q4 present, text_encoder absent" is a real
/// user state — and resolving it would dead-end inside the provider on a missing-file error
/// instead of telling the user what to re-download.
#[cfg(native_lane)]
#[test]
fn resolve_mochi_model_dir_requires_the_shared_corequisite() {
    let root_guard = mochi_root("noshared", &["q4"], false);
    let root = root_guard.path();
    let settings = Settings {
        data_dir: root.join("unused-data-dir"),
        ..crate::test_env::offline_settings()
    };
    temp_env_var(MOCHI_DIR_ENV, root.to_str().unwrap(), || {
        assert!(
            mochi_tier_subdir(root, &["q4"]).is_none(),
            "a tier without the shared T5/VAE siblings is not loadable"
        );
        assert!(
            resolve_mochi_model_dir(&settings, &mochi_request(json!({}))).is_err(),
            "must error rather than resolve an unloadable tier"
        );
    });
}

/// A half-downloaded tier (manifest without weights, or weights without the manifest) must fall
/// THROUGH to the next tier in the order rather than half-loading.
#[cfg(native_lane)]
#[test]
fn mochi_tier_subdir_skips_an_incomplete_tier() {
    let root_guard = mochi_root("partial", &["q4"], true);
    let root = root_guard.path();
    // A `q8/` that carries only the manifest — the shape a mid-flight download leaves on disk.
    std::fs::create_dir_all(root.join("q8")).unwrap();
    std::fs::write(root.join("q8").join("split_model.json"), b"{}").unwrap();

    assert!(!mochi_tier_dir_is_complete(&root.join("q8")));
    assert_eq!(
        mochi_tier_subdir(root, &["q8", "q4"]),
        Some(root.join("q4")),
        "a torn q8 must fall through to the complete q4, never half-load"
    );
}

/// The quant marker rides the RESOLVED tier's own `split_model.json` — the same manifest the
/// provider asserts against — so the spec can never disagree with the dir we picked (which would
/// be a hard load error), and the asset record names the tier actually loaded.
#[cfg(native_lane)]
#[test]
fn mochi_tier_quant_reads_the_tier_manifest() {
    let root_guard = mochi_root("quant", &["q4", "q8", "bf16"], true);
    let root = root_guard.path();
    assert_eq!(mochi_tier_quant(&root.join("q4")), Some(Quant::Q4));
    assert_eq!(mochi_tier_quant(&root.join("q8")), Some(Quant::Q8));
    // Dense tier ⇒ no quant assertion (the provider loads it dense).
    assert_eq!(mochi_tier_quant(&root.join("bf16")), None);
    // A manifest-less dir is dense-by-absence, never a guess.
    assert_eq!(mochi_tier_quant(&root.join("nope")), None);
}

/// `mochi_1` is the engine id on BOTH backends — no `_distilled`-style split, unlike LTX. (The
/// candle lane's equivalent is pinned by `candle_mochi_resolves_the_engine_and_never_falls_to_the_stub`.)
#[cfg(target_os = "macos")]
#[test]
fn mochi_engine_id_is_the_model_id_and_matches_nothing_else() {
    assert_eq!(mochi_engine_id("mochi_1"), Some("mochi_1"));
    for other in [
        "wan_2_2",
        "ltx_2_3",
        "svd",
        "scail2_14b",
        "bernini",
        "mochi",
    ] {
        assert!(mochi_engine_id(other).is_none(), "{other} is not mochi_1");
    }
}

/// **The frame-stride seam** (sc-11992): Mochi must use its own `6k+1` snap, not the
/// `wan_frame_count` else-arm every non-LTX model used to fall into.
///
/// The failure mode is worth stating precisely, because the story brief mis-stated it. It claimed
/// `wan_frame_count(150) = 145`, that `145 % 6 == 1` makes the runtime ACCEPT it, and that a 5 s
/// request would therefore silently render 4.83 s. The arithmetic does not hold:
/// `wan_frame_count(150)` is **149** (`150 − ((150−1) % 4)` = 150 − 1), and `149 % 6 == 5`, so the
/// engine's `validate_request` **hard-rejects** it. The real bug is a LOUD failure — every
/// default-duration Mochi job dies on "num_frames must be 1 + 6·k (got 149)" — not a silent
/// wrong-length clip.
///
/// Stronger still, a silent wrong length is IMPOSSIBLE on this pairing, and the test pins that:
/// whenever the Wan stride's answer happens to land on Mochi's lattice it is provably EQUAL to
/// Mochi's snap, so the substitution either agrees or errors — it never lies. (Why: if
/// `wan(raw) = W` is `≡ 1 mod 6` then `raw − W ∈ 0..=3`, so `W` is Mochi's `lower` and
/// `raw − W ≤ 3 ≤ 6 − (raw − W)` makes Mochi's nearest-with-ties-low pick `W` too.)
#[cfg(native_lane)]
#[test]
fn frames_are_the_mochi_lattice_not_wans() {
    // THE WIRING (not just the functions): the shared ladder BOTH generation lanes call must map
    // the mochi_1 MODEL ID onto the 6k+1 stride. This is what fails if a lane is (re-)pointed at
    // `wan_frame_count` — asserting `mochi_frame_count` vs `wan_frame_count` in isolation would
    // NOT, since both functions stay correct while the caller picks the wrong one.
    assert_eq!(
        video_frame_count("mochi_1", 150),
        151,
        "mochi_1 must resolve the 6k+1 stride through the shared ladder"
    );
    assert_eq!(
        video_frame_count("mochi_1", 150),
        mochi_frame_count(150),
        "the mochi arm must BE mochi_frame_count"
    );
    assert_ne!(
        video_frame_count("mochi_1", 150),
        wan_frame_count(150),
        "routing mochi through the wan stride is the bug this pins"
    );
    // The other families keep their own strides — adding Mochi must not perturb them.
    assert_eq!(video_frame_count("ltx_2_3", 150), ltx_frame_count(150));
    assert_eq!(video_frame_count("ltx_2_3_eros", 150), ltx_frame_count(150));
    assert_eq!(video_frame_count("wan_2_2", 150), wan_frame_count(150));
    assert_eq!(video_frame_count("scail2_14b", 150), wan_frame_count(150));
    assert_eq!(video_frame_count("bernini", 150), wan_frame_count(150));

    // The shipped default: 5 s x 30 fps = 150 raw frames.
    assert_eq!(
        mochi_frame_count(150),
        151,
        "the manifest's documented 5 s count"
    );
    assert_eq!(
        wan_frame_count(150),
        149,
        "NOT 145 — the brief's arithmetic was wrong"
    );
    assert_ne!(mochi_frame_count(150), wan_frame_count(150));
    // The default job's real failure on the wan arm: OFF-lattice ⇒ the engine rejects.
    assert_eq!(
        wan_frame_count(150) % 6,
        5,
        "149 is off Mochi's 6k+1 lattice, so validate_request hard-rejects the 5 s default"
    );

    // Mochi's own snap is always ON-lattice — the engine accepts every value we can produce.
    for raw in [1_u32, 6, 7, 30, 90, 150, 151, 163, 900] {
        assert_eq!(
            mochi_frame_count(raw) % 6,
            1,
            "mochi_frame_count({raw}) must sit on the 6k+1 lattice"
        );
    }

    // The invariant: the wan stride can never SILENTLY render a wrong length — over the whole
    // supported duration range it either equals mochi's snap or is rejected by the engine.
    let mut accepted = 0;
    for raw in 1_u32..=1_800 {
        let wan = wan_frame_count(raw);
        if wan % 6 == 1 {
            accepted += 1;
            assert_eq!(
                wan,
                mochi_frame_count(raw),
                "raw {raw}: a wan value the mochi runtime ACCEPTS must equal mochi's own snap, \
                     or the substitution would silently change clip length"
            );
        }
    }
    assert!(accepted > 0, "the invariant must be exercised, not vacuous");
}

/// sc-12371: **no `*_raw_settings` builder may have an opinion about clip length.**
///
/// This is the structural half of the fix, and the reason the class is dead rather than merely
/// patched. Every builder used to compute its own `frameCount` from the REQUEST, independently
/// of the arm that had just told the engine how many frames to render — two answers to one
/// question. They diverged: the arms driving a Wan engine under a non-Wan model id (`bernini`,
/// `scail2_14b`, `external_base_*`) rendered `wan_frame_count(raw)` = 149 while their builder
/// recorded the unsnapped 150, and nothing failed loudly.
///
/// Making the two computations agree would only fix today's models. Deleting the second
/// computation means a builder has nothing to drift FROM: `record_frame_count` stamps the count
/// off the encoded clip at the one seam every video job funnels through. This test is what stops
/// a future builder from quietly reintroducing a second opinion.
#[test]
#[cfg(target_os = "macos")]
fn no_raw_settings_builder_records_its_own_frame_count() {
    let req = |model: &str| {
        request(json!({
            "projectId": "p", "model": model, "mode": "text_to_video",
            "duration": 6.0, "fps": 25, "advanced": { "userKnob": "keep-me" }
        }))
    };
    let builders: Vec<(&str, Value)> = vec![
        ("stub", stub_raw_settings(&req("stub"))),
        ("wan", wan_raw_settings(&req("wan_2_2"), "wan2_2_ti2v_5b")),
        ("ltx", ltx_raw_settings(&req("ltx_2_3"))),
        ("mochi", mochi_raw_settings(&req("mochi_1"), None)),
        ("bernini", bernini_raw_settings(&req("bernini"))),
        ("scail2", scail2_raw_settings(&req("scail2_14b"), false)),
        ("svd", svd_raw_settings(&req("svd"))),
        (
            "wan_vace",
            wan_vace_raw_settings(&req("wan_2_2"), "wan_vace"),
        ),
        (
            "wan_vace_extend",
            wan_vace_extend_raw_settings(&req("wan_2_2")),
        ),
    ];
    for (name, raw) in &builders {
        let map = raw.as_object().expect("raw settings is an object");
        assert!(
            !map.contains_key("frameCount"),
            "{name}_raw_settings must not record a frameCount — `record_frame_count` counts it \
                 off the encoded clip; a builder that recomputes it is the sc-12371 bug returning"
        );
        // The builders still carry their own knobs — this is not vacuously passing on an empty
        // object, and SVD keeps `numFrames` (its engine burst KNOB, a different thing).
        assert!(
            !map.is_empty(),
            "{name}_raw_settings records nothing at all"
        );
    }
    // SVD's `numFrames` is a dispatched knob, not a clip length — it must survive.
    let svd = svd_raw_settings(&req("svd"));
    assert_eq!(svd["numFrames"], json!(25));
}

/// sc-12371: the stamped `frameCount` is the ENCODED CLIP's length, not any prediction of it.
///
/// DISCRIMINATING BY CONSTRUCTION: every probe stamps a count that differs from what the request
/// would have predicted, so a `record_frame_count` that reached back to `request.frame_count()`
/// (or to any lattice at all) is RED. `bernini` at 6 s x 25 fps predicts 149 from the ladder and
/// 150 from the old raw arm — the stamp records neither, because it records the clip.
///
/// This is the property the "make both sides agree" fix could NOT buy: the engine is free to
/// return a count that is nobody's prediction (SVD's fixed burst clamps to its own `numFrames`;
/// a `validate()` re-snap or a truncated decode would too). The asset follows the file.
#[test]
#[cfg(target_os = "macos")]
fn record_frame_count_records_the_encoded_clip_not_the_request() {
    let bernini = request(json!({
        "projectId": "p", "model": "bernini", "mode": "text_to_video",
        "duration": 6.0, "fps": 25
    }));
    assert_eq!(bernini.raw_frame_count(), 150);
    assert_eq!(bernini.frame_count(), 149, "the ladder predicts 149 here");

    // A clip whose length matches NEITHER prediction — the shape sc-12318's stub probe produces
    // (asked for 151, returned 1). The record must follow the frames that exist.
    let odd = EncodedClip {
        frames: 7,
        fps: 25,
        has_audio: false,
    };
    let stamped = odd.record_frame_count(bernini_raw_settings(&bernini));
    assert_eq!(
        stamped["frameCount"],
        json!(7),
        "the asset records the clip that was encoded, not what the request predicted"
    );
    assert_ne!(stamped["frameCount"], json!(bernini.frame_count()));
    assert_ne!(stamped["frameCount"], json!(bernini.raw_frame_count()));
    // The builder's own knobs survive the stamp.
    assert_eq!(stamped["model"], json!("bernini"));
    assert_eq!(stamped["realModelInference"], json!(true));

    // The real pairing: `generate_bernini` hands the engine `wan_frame_count(raw)` and the
    // engine returns that many frames, so the asset records 149 — never the raw 150 the old
    // builder wrote.
    let rendered = wan_frame_count(bernini.raw_frame_count()) as usize;
    assert_eq!(rendered, 149);
    let clip = EncodedClip {
        frames: rendered,
        fps: 25,
        has_audio: false,
    };
    let stamped = clip.record_frame_count(bernini_raw_settings(&bernini));
    assert_eq!(stamped["frameCount"], json!(149));

    // An already-stamped record is corrected, not duplicated (the stamp is the ONE writer).
    let restamped = EncodedClip {
        frames: 5,
        fps: 25,
        has_audio: false,
    }
    .record_frame_count(stamped);
    assert_eq!(restamped["frameCount"], json!(5));

    // A non-object carries no keys to correct and passes through rather than being wrapped.
    assert_eq!(clip.record_frame_count(Value::Null), Value::Null);
}

/// sc-12371: `EncodedClip::measure` reads the clip, and `duration_seconds` is the FILE's running
/// time — the second half of the story's harm ("claims a duration/frame count the file does not
/// have"). The asset used to echo `request.duration`, so a 6.0 s ask on a Wan engine produced a
/// 149-frame / 5.96 s file described as 6.0 s.
///
/// DISCRIMINATING: 149 frames at 25 fps is 5.96 s, which is NOT the requested 6.0 — so a
/// `duration` that reached back to `request.duration` is RED here.
#[test]
fn encoded_clip_measures_the_file_not_the_request() {
    let frame = |()| RgbFrame {
        width: 2,
        height: 2,
        pixels: vec![0; 12],
    };
    // What a bernini 6 s x 25 fps job actually produces: the Wan stride's 149 frames.
    let decoded = DecodedVideo {
        frames: (0..149).map(|_| frame(())).collect(),
        fps: 25,
        audio: None,
        adapter_apply_reports: Vec::new(),
        veda_execution: None,
        execution_report: None,
    };
    let clip = EncodedClip::measure(&decoded);
    assert_eq!(clip.frames, 149, "counted off the frames, not predicted");
    assert_eq!(clip.fps, 25);
    assert!(
        (clip.duration_seconds() - 5.96).abs() < 1e-9,
        "149 frames at 25 fps is 5.96 s — the file's real length, not the 6.0 s requested"
    );
    assert_ne!(
        clip.duration_seconds(),
        6.0,
        "the probe must discriminate: a `duration` echoing request.duration passes otherwise"
    );

    // `encode_inner` clamps the framerate with `.max(1)`; the record mirrors that clamp so the
    // asset always describes the container ffmpeg was actually handed.
    let zero_fps = DecodedVideo {
        frames: vec![frame(()), frame(())],
        fps: 0,
        audio: None,
        adapter_apply_reports: Vec::new(),
        veda_execution: None,
        execution_report: None,
    };
    let clip = EncodedClip::measure(&zero_fps);
    assert_eq!(clip.fps, 1, "mirrors encode_inner's `decoded.fps.max(1)`");
    assert_eq!(clip.duration_seconds(), 2.0);
}

/// sc-19577: the asset records whether the mp4 got a SOUNDTRACK, measured off what was muxed.
///
/// The condition asserted here is the same one `encode_inner` branches on — `decoded.audio` — so
/// the record and the mux cannot disagree. Both outcomes are driven from the SAME model id
/// (`minimax_h3`), which is the point: a per-family lookup would badge the silent clip below, and
/// asserting only the `true` case would pass against exactly that hardcode.
#[test]
fn asset_fact_records_the_soundtrack_that_was_actually_muxed() {
    let frame = || RgbFrame {
        width: 2,
        height: 2,
        pixels: vec![0; 12],
    };
    let decoded = |audio: Option<AudioTrack>| DecodedVideo {
        frames: vec![frame(), frame()],
        fps: 24,
        audio,
        adapter_apply_reports: Vec::new(),
        veda_execution: None,
        execution_report: None,
    };
    let track = AudioTrack {
        samples: vec![0.0; 64],
        sample_rate: 32_000,
        channels: 2,
    };

    let with_audio = EncodedClip::measure(&decoded(Some(track)));
    let silent = EncodedClip::measure(&decoded(None));
    assert!(with_audio.has_audio);
    assert!(
        !silent.has_audio,
        "a joint audio+video model that returned no audio must not claim a soundtrack"
    );

    // …and it reaches the asset fact, which is what `build_video_sidecar_parts` reads.
    let request = request(json!({
        "projectId": "p", "model": "minimax_h3", "mode": "text_to_video",
        "prompt": "a lighthouse keeper hums",
    }));
    let plan = VideoPlan::new(&request, Path::new("/tmp/project"));
    let fact = |clip| video_asset_fact(&plan, 7, "mlx_minimax_h3", json!({}), None, clip);
    assert_eq!(fact(with_audio)["hasAudio"], json!(true));
    assert_eq!(
        fact(silent)["hasAudio"],
        json!(false),
        "the key is emitted for a silent render too — absent means `recorded before sc-19577`, \
         which is a different fact from `measured, and silent`"
    );
}

/// The candle-lane half of [`no_raw_settings_builder_records_its_own_frame_count`] (sc-12371).
/// Same invariant, different `#[cfg]`: these builders were the other half of the live bug —
/// `candle_bernini` / `candle_scail2`(`_replace`) and `candle_wan_comfyui` (under an
/// `external_base_*` id) all drive Wan engines whose ids `is_wan_model` does not match.
#[test]
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn no_candle_raw_settings_builder_records_its_own_frame_count() {
    let req = |model: &str| {
        request(json!({
            "projectId": "p", "model": model, "mode": "text_to_video",
            "duration": 6.0, "fps": 25, "advanced": { "userKnob": "keep-me" }
        }))
    };
    let builders: Vec<(&str, Value)> = vec![
        (
            "candle_video",
            candle_video_raw_settings(&req("wan_2_2"), "repo"),
        ),
        (
            "candle_video/comfyui",
            candle_video_raw_settings(&req("external_base_wan22_comfyui"), "repo"),
        ),
        (
            "candle_scail2",
            scail2_raw_settings(&req("scail2_14b"), false),
        ),
        ("candle_bernini", bernini_raw_settings(&req("bernini"))),
        (
            "wan_vace",
            wan_vace_raw_settings(&req("wan_2_2"), "wan_vace"),
        ),
        (
            "wan_vace_extend",
            wan_vace_extend_raw_settings(&req("wan_2_2")),
        ),
    ];
    for (name, raw) in &builders {
        let map = raw.as_object().expect("raw settings is an object");
        assert!(
            !map.contains_key("frameCount"),
            "{name}_raw_settings must not record a frameCount — `record_frame_count` counts it \
                 off the encoded clip; a builder that recomputes it is the sc-12371 bug returning"
        );
        assert!(
            !map.is_empty(),
            "{name}_raw_settings records nothing at all"
        );
    }
    // And the stamp still writes the clip's real length on this lane.
    let stamped = EncodedClip {
        frames: 7,
        fps: 25,
        has_audio: false,
    }
    .record_frame_count(bernini_raw_settings(&req("bernini")));
    assert_eq!(stamped["frameCount"], json!(7));
}

/// Mochi's REAL hosted q4 resident footprint, split by component: AsymmDiT 9.007 GiB + T5-XXL
/// bf16 8.871 + AsymmVAE 0.856 = 18.73 GiB. Mirrors `mlx_fit_gate`'s `MOCHI_Q4_RESIDENT_BYTES`
/// (which asserts the same total against the pure gate) — the preflight tests need them SPLIT
/// across the A6 sibling layout so the on-disk scan has to fold the shared components to get the
/// total right.
///
/// On the SUPERSET cfg (sc-12306): both lanes ingest these same hosted tiers, so both gates budget
/// against these exact bytes.
#[cfg(native_lane)]
const MOCHI_Q4_DIT_BYTES: u64 = 9_670_883_602;
#[cfg(native_lane)]
const MOCHI_Q4_TE_BYTES: u64 = 9_524_669_250;
#[cfg(native_lane)]
const MOCHI_Q4_VAE_BYTES: u64 = 919_551_200;

/// A Mochi A6-layout root (q4 tier + shared `text_encoder`/`vae`/`tokenizer` siblings) whose
/// `.safetensors` report the REAL hosted byte sizes, so the on-disk scan behind either lane's fit
/// gate resolves the true ~18.73 GiB resident footprint instead of the 1-byte stubs `mochi_root`
/// writes.
///
/// The files are SPARSE: `set_len` sets the apparent size with zero allocated blocks on APFS/NTFS,
/// and `sum_safetensors_bytes` reads `metadata().len()`. So this is instant and costs no disk —
/// materializing 18.7 GiB of real zeros per test would not be viable.
#[cfg(native_lane)]
fn mochi_root_real_sized(tag: &str) -> tempfile::TempDir {
    let root_guard = tempfile::Builder::new()
        .prefix(&format!("mochi_preflight_{tag}_"))
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    for (relative, len) in [
        ("q4/transformer/model.safetensors", MOCHI_Q4_DIT_BYTES),
        ("text_encoder/model.safetensors", MOCHI_Q4_TE_BYTES),
        ("vae/model.safetensors", MOCHI_Q4_VAE_BYTES),
    ] {
        // ~20.1 GB per call, and 17 tests call this. Sparse, or a parallel run of them fills the
        // disk outright (see `crate::test_fixture_disk`).
        crate::test_fixture_disk::create_sparse_weights(&root.join(relative), len);
    }
    // The production plan reads the codec geometry before the recording factory is opened.
    std::fs::write(root.join("vae/config.json"), b"{}").unwrap();
    std::fs::create_dir_all(root.join("tokenizer")).unwrap();
    std::fs::write(
        root.join("q4").join("split_model.json"),
        serde_json::to_string(
            &json!({ "quantized": true, "quantization_bits": 4, "quantization_group_size": 64 }),
        )
        .unwrap(),
    )
    .unwrap();
    root_guard
}

/// sc-11992 review: pin the frame lattice AT THE SEAM THE GENERATION ARM CALLS, not just as a free
/// function — `mochi_preflight` is the seam `generate_mochi` delegates the decision to. The arm
/// ITSELF is pinned by `generate_mochi_using_*` (sc-12318); this stays the cheap, direct check of
/// the seam's own contract across budgets and clip lengths.
///
/// Kills the review mutation `video_frame_count(...)` → `wan_frame_count(...)`, which survived
/// 835/0 green when this logic sat inline in `generate_mochi`: the wan stride answers 149 for the
/// shipped 5 s default, and `149 % 6 == 5` is off the lattice the engine accepts.
#[cfg(target_os = "macos")]
#[test]
fn mochi_preflight_coerces_the_frame_count_on_mochis_lattice_by_model_id() {
    let root_guard = mochi_root_real_sized("lattice");
    let root = root_guard.path();
    // A budget no clip can overflow, so ONLY the lattice is under test here.
    let out = temp_env_var(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "512", || {
        mochi_preflight("mochi_1", "mochi_1", &root.join("q4"), 150, 848, 480)
    });

    let preflight = out.expect("a 151-frame clip fits a 512 GB budget");
    assert_eq!(
        preflight.frames, 151,
        "the seam must snap the shipped 5 s default onto the 6k+1 lattice"
    );
    assert_eq!(
        preflight.frames,
        mochi_frame_count(150),
        "the seam's mochi arm must BE mochi_frame_count"
    );
    assert_ne!(
        preflight.frames,
        wan_frame_count(150),
        "routing the seam through the wan stride is the bug this story exists to fix"
    );
    assert_eq!(
        preflight.quant,
        Some(Quant::Q4),
        "the tier dir's split_model.json carries the quant the load asserts"
    );
}

/// sc-11992 review / epic AC "a missing-weights or unsupported environment shows an ACTIONABLE
/// ERROR, not a crash": the fit gate must run on the generation seam, with the REAL coerced frame
/// count. MLX's default error handler is `exit(-1)` — a hard process kill that cannot be mapped to
/// a job error after the fact — so an over-budget job must be refused here or it takes the worker
/// down with it.
///
/// Kills BOTH remaining review mutations, each of which survived 835/0 green:
///   * hardcoding the gate's `frames` argument to `7` ⇒ the gate sees 4.66 GiB of decode instead
///     of 60.56, totals ~25 GiB, and ADMITS this job ⇒ `expect_err` fails.
///   * deleting the `mochi_fit_check(...)?` call ⇒ nothing rejects ⇒ `expect_err` fails.
#[cfg(target_os = "macos")]
#[test]
fn mochi_preflight_rejects_the_5s_default_on_a_64gb_mac() {
    let root_guard = mochi_root_real_sized("reject");
    let root = root_guard.path();
    // A 64 GB Mac — the machine the epic's crash report names.
    let out = temp_env_var(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "64", || {
        mochi_preflight("mochi_1", "mochi_1", &root.join("q4"), 150, 848, 480)
    });

    let message = out
            .expect_err(
                "the shipped 5 s default (151 frames) needs 18.73 GiB weights + 60.56 GiB untiled \
                 decode + 2 GiB OS reserve = 81.3 GiB, which does NOT fit a 64 GB Mac — admitting it \
                 is exactly the SIGKILL this gate exists to prevent",
            )
            .to_string();
    assert!(message.contains("mochi_1"), "names the model: {message}");
    assert!(
        message.contains("Shorten the clip"),
        "leads with the only lever that moves the dominant term: {message}"
    );
}

/// The other half of the gate's contract: on the SAME 64 GB Mac a short clip is ADMITTED. Without
/// this, `mochi_preflight_rejects_the_5s_default_on_a_64gb_mac` would still pass against a gate
/// that blanket-refuses everything — so this is what makes the pair prove the gate is
/// FRAME-SENSITIVE, which is the whole point of a decode peak that scales with clip length.
///
/// Also independently kills the `wan_frame_count` substitution: `wan_frame_count(19) = 17`.
#[cfg(target_os = "macos")]
#[test]
fn mochi_preflight_admits_a_short_clip_on_the_same_64gb_mac() {
    let root_guard = mochi_root_real_sized("admit");
    let root = root_guard.path();
    let out = temp_env_var(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "64", || {
        mochi_preflight("mochi_1", "mochi_1", &root.join("q4"), 19, 848, 480)
    });

    let preflight = out.expect(
        "19 frames (the engine's own DEFAULT_FRAMES) needs 18.73 + 9.32 + 2 = 30.1 GiB, which \
             fits a 64 GB Mac and must NOT be rejected",
    );
    assert_eq!(
        preflight.frames, 19,
        "19 already sits on the 6k+1 lattice, so the snap is a no-op"
    );
}

// -----------------------------------------------------------------------------------------
// Mochi 1 candle/CUDA VRAM fit gate (sc-12306). These run on the windows-candle.yml lane, which
// is the ONLY lane that compiles `generate_candle_video` — the macOS lane and the Linux `parity`
// job never see this code. `mochi_vram_preflight` takes its budget as a parameter precisely so the
// whole decision is exercisable here with no CUDA driver and no GPU.
// -----------------------------------------------------------------------------------------

/// An RTX 5090 — the biggest consumer NVIDIA card, and the machine the story names. 32 GB total,
/// all free (a cold card with nothing loaded).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn rtx_5090() -> Option<crate::vram_gate::VramBudget> {
    crate::vram_gate::apply_vram_cap(None, Some(32.0))
}

/// THE story: the shipped 5 s / 151-frame default is refused BEFORE the load + 64-step denoise, with
/// a message naming the clip-length lever. Needs 18.73 GiB weights + 60.56 GiB untiled decode + 2 GiB
/// headroom ≈ 81.3 GB against 32 GB — so on consumer hardware this is the DEFAULT path, not an edge
/// case.
///
/// Kills the mutations that a compile alone would not:
///   * hardcoding the gate's `frames` to a small number (e.g. B2's 7-frame smoke geometry) ⇒ the gate
///     sees 4.66 GiB of decode instead of 60.56, totals ~25 GB, and ADMITS ⇒ `expect_err` fails.
///   * passing `request.raw_frame_count()` instead of the coerced count ⇒ 150 not 151 — caught by
///     `mochi_vram_preflight_coerces_the_frame_count_on_the_candle_lane` below.
///   * dropping the frames term entirely (reusing the resolution-blind `predicted_peak_gb` shape) ⇒
///     admits ⇒ `expect_err` fails.
///   * reusing the MLX message ⇒ the "unified memory" assert fails.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn mochi_vram_preflight_rejects_the_5s_default_on_an_rtx_5090() {
    let root_guard = mochi_root_real_sized("candle_reject");
    let root = root_guard.path();
    let out = mochi_vram_preflight(
        "mochi_1",
        &root.join("q4"),
        video_frame_count("mochi_1", 150),
        848,
        480,
        "0",
        rtx_5090(),
    );

    let message = out
        .expect_err(
            "the shipped 5 s default (151 frames) needs ~81 GB and NO consumer NVIDIA GPU has \
                 that — admitting it burns a full 64-step denoise before a raw CUDA OOM",
        )
        .to_string();
    assert!(message.contains("mochi_1"), "names the model: {message}");
    assert!(
        message.contains("151-frame"),
        "names the clip length that was refused, so the user can act on it: {message}"
    );
    assert!(
        message.contains("Shorten the clip"),
        "leads with the only lever that moves the dominant term — Mochi has one trained bucket \
             and the tier delta is ~11 GiB against a ~60 GiB decode: {message}"
    );
    assert!(
        message.contains("VRAM") && !message.contains("unified memory"),
        "must be CUDA-worded, not the MLX lane's Mac prose: {message}"
    );
    assert!(
        !message.contains("run on a Mac"),
        "telling a Windows/CUDA user to buy a Mac is the MLX message leaking: {message}"
    );
}

/// The other half of the contract: on the SAME 32 GB card a short clip is ADMITTED. Without this,
/// the reject test above would pass against a gate that blanket-refuses Mochi on every consumer
/// card — so this pair is what proves the gate is FRAME-SENSITIVE, which is the whole point of a
/// decode peak that scales with clip length.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn mochi_vram_preflight_admits_a_short_clip_on_the_same_rtx_5090() {
    let root_guard = mochi_root_real_sized("candle_admit");
    let root = root_guard.path();
    // 7 frames: 18.73 weights + 4.66 decode + 2 headroom ≈ 25.4 GB, which fits 32 GB.
    let out = mochi_vram_preflight("mochi_1", &root.join("q4"), 7, 848, 480, "0", rtx_5090());

    let preflight = out.expect(
        "a 7-frame clip needs ~25 GB and FITS a 32 GB card — a gate that refuses this has \
             wall-rejected hardware that works",
    );
    assert_eq!(
        preflight.quant,
        Some(Quant::Q4),
        "the tier dir's split_model.json carries the quant the candle loader asserts — and it is \
             reachable ONLY through the gate"
    );
}

/// The gate must budget on the COERCED frame count, not the raw request: the decode peak is linear
/// in frames, so gating on a length that never renders sizes the check against fiction. 150 raw
/// snaps to 151 on Mochi's 6k+1 lattice.
///
/// Kills the `wan_frame_count` substitution independently of the MLX lane's copy of this check:
/// `wan_frame_count(150) = 149`, and `149 % 6 == 5` is off the lattice the engine accepts.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn mochi_vram_preflight_coerces_the_frame_count_on_the_candle_lane() {
    let root_guard = mochi_root_real_sized("candle_lattice");
    let root = root_guard.path();
    let tier = root.join("q4");
    // A budget nothing overflows, so ONLY the frame arithmetic is under test.
    let huge = crate::vram_gate::apply_vram_cap(None, Some(512.0));

    // The seam the generation arm passes: `video_frame_count(&request.model, raw)`.
    let frames = video_frame_count("mochi_1", 150);
    assert_eq!(
        frames, 151,
        "the shipped 5 s default snaps onto the 6k+1 lattice"
    );
    assert_ne!(
        frames,
        wan_frame_count(150),
        "routing the candle lane through the wan stride would gate on 149 — off Mochi's lattice"
    );
    assert!(
        mochi_vram_preflight("mochi_1", &tier, frames, 848, 480, "0", huge).is_ok(),
        "151 frames fits a 512 GB budget — the gate rejects by BUDGET, never by duration alone"
    );

    // Frame-sensitivity at the seam: the SAME tier + card, two lengths, two verdicts. A 48 GB card
    // sits between the 7-frame (~25 GB) and 151-frame (~81 GB) totals.
    let card_48 = crate::vram_gate::apply_vram_cap(None, Some(48.0));
    assert!(
        mochi_vram_preflight("mochi_1", &tier, 7, 848, 480, "0", card_48).is_ok(),
        "a short clip fits 48 GB"
    );
    assert!(
        mochi_vram_preflight("mochi_1", &tier, frames, 848, 480, "0", card_48).is_err(),
        "the 5 s default does not fit the SAME 48 GB card — the gate must see the frame count"
    );
}

/// sc-12344: the Wan weights-floor gate is keyed on the ENGINE id, and [`wan_vram_preflight`] is
/// handed `engine_id` — pin that the two agree for every candle video model the router serves.
///
/// This is the mutation nothing else catches. The sceneworks model id and the engine id differ only
/// by underscores (`wan_2_2_t2v_14b` vs `wan2_2_t2v_14b`, `wan_2_2` vs `wan2_2_ti2v_5b`), so passing
/// `&request.model` at the call site instead of `engine_id` still compiles, still renders, and reads
/// **0 bytes** ⇒ no signal ⇒ the gate silently admits every job — dead code that reads as coverage,
/// the exact failure this story was filed to avoid. It also fails loudly if a future engine is added
/// to `candle_video_engine_id` without a decision about its fit gate.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn every_candle_video_model_maps_to_a_gated_or_recorded_exempt_engine() {
    let root_guard = tempfile::Builder::new()
        .prefix("sc12344_engine_ids_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    // A populated Wan component tree, so a 0 read can only mean "not keyed to this engine".
    for component in ["transformer", "transformer_2", "text_encoder", "vae"] {
        let path = root.join(component).join("model.safetensors");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::File::create(&path)
            .unwrap()
            .set_len(1_000)
            .unwrap();
    }

    // The GATED engines: every Wan model must read real bytes through its resolved engine id.
    for model in ["wan_2_2", "wan_2_2_t2v_14b", "wan_2_2_i2v_14b"] {
        let engine_id = candle_video_engine_id(model).expect("a candle video engine");
        assert!(
            crate::vram_gate::wan_weight_bytes(engine_id, root) > 0,
            "{model} → {engine_id} must be gated; a 0 read means the component map and the engine \
                 id disagree, and the gate is INERT for this model"
        );
        // …and the sceneworks id is NOT the key. This is the slip above, made concrete.
        assert_eq!(
            crate::vram_gate::wan_weight_bytes(model, root),
            0,
            "{model} is the sceneworks id, not the engine id — passing it reads no bytes"
        );
    }

    // The EXEMPT engines (sc-12344's recorded reason: their on-disk bytes are not their loaded set,
    // so a byte-derived floor would wall-reject working cards — see `vram_gate::wan_weight_components`).
    for model in ["ltx_2_3", "svd"] {
        let engine_id = candle_video_engine_id(model).expect("a candle video engine");
        assert_eq!(
            crate::vram_gate::wan_weight_bytes(engine_id, root),
            0,
            "{model} → {engine_id} is exempt by decision; gating it on a dir sum would over-count"
        );
    }
    assert_eq!(
        candle_video_engine_id("ltx_2_3_eros"),
        None,
        "SC-18902 removed Eros from the Candle universe; it is not a fit-gate exemption"
    );

    // Mochi rides its own frame-dependent gate (sc-12306), never this one.
    assert_eq!(
        crate::vram_gate::wan_weight_bytes(
            candle_video_engine_id("mochi_1").expect("a candle video engine"),
            root
        ),
        0
    );
}

/// The gate NO-OPS without a budget signal (the story's explicit AC) and without a weight signal.
/// A worker on a card `nvidia-smi` cannot read, or pointed at a weights dir it cannot scan, must
/// keep rendering exactly as it did before this gate existed — a fit gate that blocks on missing
/// evidence is a regression, not a safety net (sc-12179: never wall-reject a machine that worked).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn mochi_vram_preflight_no_ops_without_a_budget_or_weight_signal() {
    let root_guard = mochi_root_real_sized("candle_nosignal");
    let root = root_guard.path();

    // No budget: `nvidia_vram_budget_gb` → None (non-NVIDIA / unreadable) and no cap set.
    assert!(
        mochi_vram_preflight("mochi_1", &root.join("q4"), 151, 848, 480, "0", None).is_ok(),
        "no budget signal ⇒ admit — the 5 s default is refused ONLY against a real reading"
    );
    assert_eq!(
        crate::vram_gate::apply_vram_cap(None, None),
        None,
        "no real reading + no cap ⇒ no budget, so the wiring above really can pass None"
    );

    // No weights: a dir with no safetensors scans to 0 bytes ⇒ unmeasurable ⇒ admit, even on a
    // tiny card. The fixture needs its OWN root, for two reasons: `mochi_resident_bytes` folds the
    // shared `text_encoder/` + `vae/` siblings from the tier dir's PARENT, so (a) an "empty" tier
    // under `root` above would still scan ~9.7 GiB and be REJECTED — testing the exact opposite of
    // the intent — and (b) hanging it directly off `temp_dir()` would make the parent scan read
    // /tmp, so an unrelated `/tmp/text_encoder` would flake it. A private root has neither problem.
    let bare_root_guard = tempfile::Builder::new()
        .prefix("mochi_candle_nosignal_bare_")
        .tempdir()
        .expect("temp dir");
    let bare_root = bare_root_guard.path();
    let bare = bare_root.join("q4");
    std::fs::create_dir_all(&bare).unwrap();
    assert_eq!(
        crate::mlx_fit_gate::mochi_resident_bytes(&bare),
        0,
        "the fixture must really have no weight signal, or the assert below proves nothing"
    );
    let out = mochi_vram_preflight(
        "mochi_1",
        &bare,
        151,
        848,
        480,
        "0",
        crate::vram_gate::apply_vram_cap(None, Some(4.0)),
    );
    assert!(out.is_ok(), "unmeasurable weights ⇒ no signal ⇒ admit");
}

/// The on-disk scan must fold the SHARED `text_encoder/` + `vae/` siblings from the tier dir's
/// PARENT — both providers set `supports_sequential_offload: false`, so all three components are
/// held for the whole run. Summing only the tier dir would miss ~9.7 GiB (T5-XXL + VAE), over half
/// the resident footprint, and silently under-gate every candle Mochi job.
///
/// This pins that the candle lane reuses the SHARED scan rather than growing its own tier-only one.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn mochi_vram_preflight_folds_the_shared_siblings_on_the_candle_lane() {
    let root_guard = mochi_root_real_sized("candle_siblings");
    let root = root_guard.path();
    assert_eq!(
        crate::mlx_fit_gate::mochi_resident_bytes(&root.join("q4")),
        MOCHI_Q4_DIT_BYTES + MOCHI_Q4_TE_BYTES + MOCHI_Q4_VAE_BYTES,
        "the candle gate must budget on DiT + T5 + VAE (~18.73 GiB), not the tier dir alone"
    );

    // Behavioral consequence: a card sized to fit the DiT alone must still refuse. DiT-only is
    // 9.01 + 4.66 decode + 2 = ~15.7 GB; the true total is 18.73 + 4.66 + 2 = ~25.4 GB. A 20 GB
    // card admits the former and must reject the latter.
    let out = mochi_vram_preflight(
        "mochi_1",
        &root.join("q4"),
        7,
        848,
        480,
        "0",
        crate::vram_gate::apply_vram_cap(None, Some(20.0)),
    );
    assert!(
        out.is_err(),
        "a tier-only scan would admit this job on a 20 GB card and then OOM on the T5 + VAE"
    );
}

// -----------------------------------------------------------------------------------------
// Mochi 1 candle/CUDA PRE-DOWNLOAD fit gate (sc-12373) — the CUDA half of sc-12322.
//
// The gate above refuses before the DENOISE; these refuse before the ~13-20 GiB tier DOWNLOAD.
// The fixture is the real pre-download state: an HF cache holding ONLY the shared co-requisites
// (T5 + VAE + tokenizer), with no tier dir at all.
// -----------------------------------------------------------------------------------------

/// The pre-check refuses the shipped 5 s default on an RTX 5090 with **no tier on disk** — the
/// answer is knowable from the shared co-requisites alone, so the user never pays for the download.
///
/// Floor = 9.73 GiB (T5 + VAE, already present) + 60.56 decode + 2 headroom ≈ 72.3 GB vs 32.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_mochi_precheck_refuses_the_5s_default_before_any_tier_is_downloaded() {
    let root_guard = mochi_root_shared_only("candle_reject");
    let root = root_guard.path();
    // The requested tier does NOT exist yet — the pre-check must still decide.
    let tier_dir = root.join("bf16");
    assert!(
        !tier_dir.exists(),
        "the fixture must model the PRE-download state — no tier dir on disk"
    );
    let out = mochi_vram_precheck(
        "mochi_1",
        "mochi_1",
        Some(&tier_dir),
        150,
        848,
        480,
        "0",
        rtx_5090(),
    );

    let message = out
        .expect_err(
            "the shared components alone already put this job ~40 GB over a 32 GB card — \
                 downloading the tier cannot change that",
        )
        .to_string();
    assert!(
        message.contains("Shorten the clip"),
        "the pre-download refusal carries the same actionable lever: {message}"
    );
    assert!(
        message.contains("151-frame"),
        "the pre-check must gate on the COERCED count (150 raw ⇒ 151), like the full gate: \
             {message}"
    );
}

/// **Why the pre-check measures the WEIGHTS FLOOR and not just the decode term** — the candle twin
/// of `mochi_precheck_needs_the_shared_weights_floor_to_catch_the_64gb_default`, and it needs its
/// OWN budget: at 32 GB the decode term alone already busts the card, so the RTX-5090 test above
/// cannot tell a floor-aware pre-check from a weights-free one.
///
/// At a 64 GB budget it can: decode + headroom = 62.56 (FITS, by 1.44), floor + decode + headroom
/// = 72.28 (does not). So a weights-free pre-check ADMITS, downloads ~20 GiB, and only then
/// refuses — the exact bug. This test fails the moment someone "simplifies" the floor away.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_mochi_precheck_needs_the_shared_weights_floor_to_catch_the_64gb_card() {
    let root_guard = mochi_root_shared_only("candle_floor");
    let root = root_guard.path();
    let tier_dir = root.join("bf16");
    let card_64 = crate::vram_gate::apply_vram_cap(None, Some(64.0));

    // Decode + headroom alone does NOT bust 64 …
    let decode_only = crate::fit_gate::mochi_decode_peak_gb(151, 848, 480) + 2.0;
    assert!(
        decode_only < 64.0,
        "a weights-free pre-check would ADMIT here ({decode_only:.2} < 64) — which is precisely \
             why the shared-components floor is load-bearing"
    );

    // … but the floor the already-present shared components put on disk does.
    let out = mochi_vram_precheck(
        "mochi_1",
        "mochi_1",
        Some(&tier_dir),
        150,
        848,
        480,
        "0",
        card_64,
    );
    assert!(
        out.is_err(),
        "the shared T5 + VAE (~9.73 GiB) push the total to ~72 GB, over the 64 GB card — a \
             decode-only pre-check misses this and charges the user ~20 GiB to learn it"
    );
}

/// The other half of the contract: the pre-check must NOT refuse a job that fits, or it becomes a
/// wall-reject on hardware that works (sc-12179). A short clip on the same 32 GB card is admitted
/// and goes on to download. Without this, the reject tests pass against a pre-check that refuses
/// Mochi outright.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_mochi_precheck_admits_a_short_clip_on_the_same_rtx_5090() {
    let root_guard = mochi_root_shared_only("candle_admit");
    let root = root_guard.path();
    let tier_dir = root.join("bf16");
    // 7 frames: 9.73 floor + 4.66 decode + 2 ≈ 16.4 GB, well inside 32.
    let out = mochi_vram_precheck(
        "mochi_1",
        "mochi_1",
        Some(&tier_dir),
        7,
        848,
        480,
        "0",
        rtx_5090(),
    );
    assert!(
        out.is_ok(),
        "a 7-frame clip fits a 32 GB card — refusing it here would block the download for a job \
             that renders fine"
    );
}

/// No signal ⇒ admit, on every axis: no tier dir resolvable (a first-ever install with no model
/// root), no budget reading, and no weights on disk. The pre-check is the EARLIEST gate, so a
/// false refusal here blocks a download the user may well need — it must never fire on a guess.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_mochi_precheck_admits_without_a_signal() {
    // No dir at all (`mochi_precheck_dir` → None) ⇒ nothing to measure ⇒ admit.
    assert!(
        mochi_vram_precheck("mochi_1", "mochi_1", None, 150, 848, 480, "0", rtx_5090()).is_ok(),
        "no locatable model root ⇒ no signal ⇒ the download must proceed"
    );

    let root_guard = mochi_root_shared_only("candle_nosignal");
    let root = root_guard.path();
    let tier_dir = root.join("bf16");
    // A real floor, but no budget ⇒ admit.
    assert!(
        mochi_vram_precheck(
            "mochi_1",
            "mochi_1",
            Some(&tier_dir),
            150,
            848,
            480,
            "0",
            None
        )
        .is_ok(),
        "no budget signal ⇒ admit — the pre-check refuses only against a real reading"
    );
}

// -----------------------------------------------------------------------------------------
// sc-12318 — driving the ASYNC generation arms.
//
// The `mochi_preflight_*` tests above pin the pure seam, but nothing asserted that
// `generate_mochi` CALLS it: the sc-11992 review found a bypass (destructure the preflight, then
// re-bind `frames = wan_frame_count(...)`) that stayed clippy-clean and green, because a unit test
// could reach the free function but never the caller.
//
// The arm was believed undrivable — `async`, with a live `ApiClient`/`JobSnapshot`. That premise
// was wrong on every count. `ApiClient::new` is pure (a reqwest client + a base URL, no I/O);
// `JobSnapshot` builds from `serde_json::from_value` as it already does elsewhere; and both
// `ensure_mochi_*_present` calls return `Ok(())` on their first line for a request that names no
// tier. The ONLY real obstacle was `generate_video`'s hardcoded `inference_runtime::load`, which
// `generate_video_using` now takes as a parameter — the same split `with_cached_generator` /
// `with_cached_generator_using` already had one level down.
//
// No stub HTTP server is needed: `update_job` is the one API call the progress loop `?`-propagates,
// and it fires only per progress event, so a silent probe generator never reaches it (`heartbeat`
// swallows `WorkerError::Http`; `cancel_requested_peek` swallows everything).
// -----------------------------------------------------------------------------------------

/// What `generate_mochi_using` actually handed the engine, captured from inside the load+run.
#[cfg(native_lane)]
#[derive(Clone, Default)]
struct ArmProbe {
    /// The `GenerationRequest` the arm built, or `None` if generation never ran.
    request: std::sync::Arc<std::sync::Mutex<Option<GenerationRequest>>>,
    /// The `LoadSpec` the arm resolved — carries the tier dir + quant marker.
    spec: std::sync::Arc<std::sync::Mutex<Option<LoadSpec>>>,
    /// Provider-owned adapter outcomes returned after generation.
    adapter_reports: std::sync::Arc<std::sync::Mutex<Vec<gen_core::AdapterApplyReport>>>,
    /// The soundtrack the stub engine returns alongside its frames. `None` (the default) is the
    /// silent-video engines — Wan, Mochi, Krea. `Some` is the joint audio+video families, where the
    /// question the probe exists to answer is whether the ARM carries the engine's track through to
    /// `DecodedVideo::audio` or silently drops it (epic 17137 / sc-19508): a video that lost its
    /// soundtrack still plays, so nothing else in the pipeline notices.
    audio: Option<gen_core::AudioTrack>,
}

#[cfg(native_lane)]
impl ArmProbe {
    /// The loader to hand `generate_mochi_using`. Records the spec, then yields a generator that
    /// records the request — so a test can assert on both the load and the generate side of the arm
    /// without a tensor backend, weights, or a GPU.
    fn loader(
        &self,
    ) -> impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>> + Send + 'static {
        let seen_spec = std::sync::Arc::clone(&self.spec);
        let seen_request = std::sync::Arc::clone(&self.request);
        let adapter_reports = std::sync::Arc::clone(&self.adapter_reports);
        let audio = self.audio.clone();
        move |engine_id, spec| {
            *seen_spec.lock().unwrap() = Some(spec.clone());
            let probe = ProbeGenerator {
                descriptor: gen_core::ModelDescriptor {
                    // Leaked so the descriptor's `&'static str` id reflects the engine actually
                    // asked for; the probe outlives nothing, so the leak is bounded by the test.
                    id: Box::leak(engine_id.to_owned().into_boxed_str()),
                    family: "test",
                    backend: "probe",
                    modality: gen_core::Modality::Video,
                    capabilities: gen_core::Capabilities::default(),
                    denoiser_output_latent_space: None,
                    control_kinds: None,
                    encoder_contract: None,
                    required_components: &[],
                },
                request: seen_request,
                adapter_reports,
                audio,
            };
            #[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
            if engine_id == "minimax_h3" {
                let contract = crate::inference_runtime::media()
                    .memory_strategy_contract(engine_id, spec)?
                    .ok_or_else(|| {
                        gen_core::Error::Unsupported(
                            "H3 probe source has no memory contract".into(),
                        )
                    })?;
                return Ok(Box::new(H3ContractProbe {
                    inner: probe,
                    contract,
                }));
            }
            Ok(Box::new(probe))
        }
    }

    /// The frame count that reached the engine. Panics if generation never ran.
    fn engine_frames(&self) -> u32 {
        self.request
            .lock()
            .unwrap()
            .as_ref()
            .expect("the arm reached the engine")
            .frames
            .expect("a video request carries a frame count")
    }

    /// Whether the arm got as far as loading an engine at all — the "nothing loaded on a refused
    /// job" assertion behind both lanes' pre-download gates.
    ///
    /// Was macOS-only on the stated grounds that "the fit gate is an MLX-lane concern — the candle
    /// lane has none". That stopped being true in sc-12306 (the candle lane grew a pre-load gate)
    /// and again in sc-12373 (a pre-download one), so it is now on the superset cfg and is live
    /// code on both.
    #[cfg(native_lane)]
    fn loaded(&self) -> bool {
        self.spec.lock().unwrap().is_some()
    }
}

/// A backend-neutral `Generator` that records the request and returns a minimal clip.
#[cfg(native_lane)]
struct ProbeGenerator {
    descriptor: gen_core::ModelDescriptor,
    request: std::sync::Arc<std::sync::Mutex<Option<GenerationRequest>>>,
    adapter_reports: std::sync::Arc<std::sync::Mutex<Vec<gen_core::AdapterApplyReport>>>,
    /// The soundtrack this stub emits with its frames — see [`ArmProbe::audio`].
    audio: Option<gen_core::AudioTrack>,
}

/// Source metadata and the real admission contract, with generation replaced by a recording mock.
/// This exercises cold/queued H3 planning without allocating a device or executing a model.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
struct H3ContractProbe {
    inner: ProbeGenerator,
    contract: gen_core::MemoryProviderContract,
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
impl Generator for H3ContractProbe {
    fn descriptor(&self) -> &gen_core::ModelDescriptor {
        self.inner.descriptor()
    }
    fn validate(&self, request: &GenerationRequest) -> gen_core::Result<()> {
        self.inner.validate(request)
    }
    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.contract)
    }
    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        gen_core::default_memory_strategy_safety_check(&self.contract, context)
    }
    fn begin_memory_strategy_request(
        &self,
        _: &gen_core::MemoryRunContext,
    ) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope>>> {
        Ok(Some(Box::new(VideoLifecycleScope {
            record: Default::default(),
            configure_error: false,
        })))
    }
    fn adapter_apply_reports(&self) -> Vec<gen_core::AdapterApplyReport> {
        self.inner.adapter_apply_reports()
    }
    fn generate(
        &self,
        request: &GenerationRequest,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.inner.generate(request, progress)
    }
}

#[cfg(native_lane)]
impl Generator for ProbeGenerator {
    fn descriptor(&self) -> &gen_core::ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
        Ok(())
    }

    fn adapter_apply_reports(&self) -> Vec<gen_core::AdapterApplyReport> {
        self.adapter_reports.lock().unwrap().clone()
    }

    fn generate_video_planned_with_execution_report(
        &self,
        request: &GenerationRequest,
        _plan: &gen_core::VideoRenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        assert!(
            scope.is_none(),
            "this recording factory has no memory contract"
        );
        self.generate_with_execution_report(request, progress)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        _on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        *self.request.lock().unwrap() = Some(req.clone());
        // Deliberately silent: a `Progress` event would drive `update_job`, the only API call the
        // progress loop hard-fails on, and this test has no server behind `api`.
        Ok(GenerationOutput::Video {
            frames: vec![gen_core::Image {
                width: 2,
                height: 2,
                pixels: vec![0u8; 12],
            }],
            fps: req.fps.unwrap_or(30),
            audio: self.audio.clone(),
        })
    }
}

#[cfg(native_lane)]
#[test]
fn shared_video_funnel_reaches_auto_duration_and_temporal_provider_fields() {
    let captured = std::sync::Arc::new(std::sync::Mutex::new(None));
    let generator = ProbeGenerator {
        descriptor: gen_core::ModelDescriptor {
            id: "ltx_2_5",
            family: "ltx",
            backend: "test",
            modality: gen_core::Modality::Video,
            capabilities: Default::default(),
            required_components: &[],
            control_kinds: None,
            encoder_contract: None,
            denoiser_output_latent_space: None,
        },
        request: captured.clone(),
        adapter_reports: Default::default(),
        audio: None,
    };
    let range = gen_core::duration_head::AutoDurationRange::new(2.0, 15.0).unwrap();
    let input = VideoGenInput {
        engine_id: "ltx_2_5",
        prompt: "a fox".to_owned(),
        width: 768,
        height: 512,
        frames: 377,
        fps: 25,
        auto_duration: Some(range),
        temporal_upsample_rounds: Some(2),
        ..VideoGenInput::default()
    };
    run_loaded_video_generation(&generator, input, &CancelFlag::new(), &mut |_| {})
        .expect("probe generation");
    let request = captured.lock().unwrap().clone().expect("captured request");
    assert_eq!(
        request.frames, None,
        "a frame count would override the opted-in duration head"
    );
    assert_eq!(request.auto_duration, Some(range));
    assert_eq!(request.temporal_upsample_rounds, Some(2));
}

/// sc-23402. The reference-image short edge the job asked for reaches the engine's
/// `GenerationRequest`, and a request that named none leaves the field absent so gen-core's own
/// default (2048) applies — the funnel neither invents a value nor drops one.
#[cfg(native_lane)]
#[test]
fn shared_video_funnel_carries_the_reference_image_short_edge_to_the_request() {
    let probe = |short_edge: Option<u32>| -> Option<u32> {
        let captured = std::sync::Arc::new(std::sync::Mutex::new(None));
        let generator = ProbeGenerator {
            descriptor: gen_core::ModelDescriptor {
                id: "minimax_h3_ref",
                family: "minimax_h3",
                backend: "test",
                modality: gen_core::Modality::Video,
                capabilities: Default::default(),
                required_components: &[],
                control_kinds: None,
                encoder_contract: None,
                denoiser_output_latent_space: None,
            },
            request: captured.clone(),
            adapter_reports: Default::default(),
            audio: None,
        };
        let input = VideoGenInput {
            engine_id: "minimax_h3_ref",
            prompt: "a courier".to_owned(),
            width: 576,
            height: 320,
            frames: 125,
            fps: 24,
            reference_image_short_edge: short_edge,
            ..VideoGenInput::default()
        };
        run_loaded_video_generation(&generator, input, &CancelFlag::new(), &mut |_| {})
            .expect("probe generation");
        let request = captured.lock().unwrap().clone().expect("captured request");
        request.reference_image_short_edge
    };
    assert_eq!(probe(Some(1536)), Some(1536));
    assert_eq!(probe(Some(1024)), Some(1024));
    assert_eq!(
        probe(None),
        None,
        "an absent knob stays absent so the engine's own default resolves it"
    );
    // The recorded default and the engine's resolver are the same number.
    assert_eq!(
        sceneworks_core::video_request::effective_reference_image_short_edge(None),
        gen_core::effective_reference_image_short_edge(&gen_core::GenerationRequest {
            reference_image_short_edge: None,
            ..Default::default()
        }),
    );
}

/// The `advanced.referenceImageShortEdge` parse the MiniMax-H3 arms run before any weight is read
/// (sc-23402) — admitted inside 1024..=2048, refused outside it rather than clamped.
#[test]
fn minimax_h3_reference_short_edge_is_parsed_from_advanced_and_refused_out_of_range() {
    let advanced = |value: Value| -> serde_json::Map<String, Value> {
        json!({ "referenceImageShortEdge": value })
            .as_object()
            .cloned()
            .expect("object")
    };
    assert_eq!(
        sceneworks_core::video_request::requested_reference_image_short_edge(
            &serde_json::Map::new()
        )
        .expect("an absent knob parses"),
        None
    );
    assert_eq!(
        sceneworks_core::video_request::requested_reference_image_short_edge(&advanced(json!(
            1536
        )))
        .expect("1536 is admitted"),
        Some(1536)
    );
    assert!(
        sceneworks_core::video_request::requested_reference_image_short_edge(&advanced(json!(512)))
            .is_err(),
        "below the floor is refused, never clamped"
    );
}

/// sc-26691. `advanced.referenceImageResizeMode` maps onto the engine's own enum one-for-one, an
/// absent key stays absent (gen-core resolves `match`), and a misspelling is refused by name.
#[cfg(native_lane)]
#[test]
fn minimax_h3_reference_resize_mode_maps_onto_the_engine_enum() {
    use super::minimax_h3::minimax_h3_reference_image_resize_mode as parse;
    let advanced = |value: Value| -> serde_json::Map<String, Value> {
        json!({ "referenceImageResizeMode": value })
            .as_object()
            .cloned()
            .expect("object")
    };
    let parse_advanced = |advanced: serde_json::Map<String, Value>| -> WorkerResult<Option<gen_core::ReferenceImageResizeMode>> {
        let payload = json!({ "advanced": advanced });
        let payload = payload.as_object().expect("request object");
        let request = VideoRequest::from_resolved(payload, payload)
            .map_err(|error| WorkerError::InvalidPayload(format!("{error:?}")))?;
        parse(request.options())
    };
    assert_eq!(parse_advanced(serde_json::Map::new()).unwrap(), None);
    for (wire, engine) in [
        ("match", gen_core::ReferenceImageResizeMode::Match),
        ("max", gen_core::ReferenceImageResizeMode::Max),
        ("diffusers", gen_core::ReferenceImageResizeMode::Diffusers),
    ] {
        assert_eq!(parse_advanced(advanced(json!(wire))).unwrap(), Some(engine));
        // The wire spelling is gen-core's own serde form, so the two enums cannot drift.
        assert_eq!(serde_json::to_value(engine).unwrap(), json!(wire));
    }
    for invalid in [json!("Match"), json!("crop"), json!(1)] {
        let error = parse_advanced(advanced(invalid.clone())).expect_err("refused");
        assert!(
            error.to_string().contains("referenceImageResizeMode"),
            "{invalid}: {error}"
        );
    }
    // The local default is the engine's default.
    assert_eq!(
        gen_core::effective_reference_image_resize_mode(&gen_core::GenerationRequest::default()),
        gen_core::ReferenceImageResizeMode::Match
    );
    assert_eq!(
        sceneworks_core::video_request::effective_reference_image_resize_mode(None).as_str(),
        "match"
    );
}

/// sc-26691. The mode reaches the engine's `GenerationRequest` through the shared funnel, and an
/// absent one stays absent so gen-core's own default resolves it.
#[cfg(native_lane)]
#[test]
fn shared_video_funnel_carries_the_reference_resize_mode_to_the_request() {
    let probe = |mode: Option<gen_core::ReferenceImageResizeMode>| {
        let captured = std::sync::Arc::new(std::sync::Mutex::new(None));
        let generator = ProbeGenerator {
            descriptor: gen_core::ModelDescriptor {
                id: "minimax_h3_ref",
                family: "minimax_h3",
                backend: "test",
                modality: gen_core::Modality::Video,
                capabilities: Default::default(),
                required_components: &[],
                control_kinds: None,
                encoder_contract: None,
                denoiser_output_latent_space: None,
            },
            request: captured.clone(),
            adapter_reports: Default::default(),
            audio: None,
        };
        let input = VideoGenInput {
            engine_id: "minimax_h3_ref",
            prompt: "a courier".to_owned(),
            width: 576,
            height: 320,
            frames: 125,
            fps: 24,
            reference_image_resize_mode: mode,
            ..VideoGenInput::default()
        };
        run_loaded_video_generation(&generator, input, &CancelFlag::new(), &mut |_| {})
            .expect("probe generation");
        let request = captured.lock().unwrap().clone().expect("captured request");
        request.reference_image_resize_mode
    };
    for mode in [
        gen_core::ReferenceImageResizeMode::Match,
        gen_core::ReferenceImageResizeMode::Max,
        gen_core::ReferenceImageResizeMode::Diffusers,
    ] {
        assert_eq!(probe(Some(mode)), Some(mode));
    }
    assert_eq!(probe(None), None);
}

/// sc-26691. The asset recipe records the RESOLVED resize mode: the caller's own value, or the
/// engine's `match` when the request named none — never an absence, because an absent key is how a
/// pre-sc-26691 (`diffusers`-rendered) asset reads.
#[cfg(native_lane)]
#[test]
fn minimax_h3_recipe_records_the_resolved_reference_resize_mode() {
    let record = |advanced: Value| {
        let request = request(json!({
            "model": "minimax_h3_ref",
            "mode": "reference_to_video",
            "prompt": "a courier",
            "advanced": advanced,
        }));
        super::minimax_h3::minimax_h3_raw_settings(
            &request,
            "bf16",
            "ref2va",
            &[],
            None,
            None,
            None,
        )
    };
    assert_eq!(
        record(json!({}))["referenceImageResizeMode"],
        json!("match")
    );
    assert_eq!(
        record(json!({ "referenceImageResizeMode": "diffusers" }))["referenceImageResizeMode"],
        json!("diffusers")
    );
    assert_eq!(
        record(json!({ "referenceImageResizeMode": "max", "referenceImageShortEdge": 1536 }))
            ["referenceImageShortEdge"],
        json!(1536),
        "the short edge still rides beside the mode"
    );
}

/// A `JobSnapshot` for a Mochi video job. `payload.model` is what the completion metrics read.
#[cfg(native_lane)]
fn mochi_job_snapshot() -> JobSnapshot {
    serde_json::from_value(json!({
        "id": "job-mochi-1",
        "type": "video_generate",
        "status": "running",
        "projectId": null,
        "projectName": null,
        "payload": { "model": "mochi_1" },
        "result": {},
        "requestedGpu": "auto",
        "assignedGpu": null,
        "workerId": "test-worker",
        "progress": 0.0,
        "stage": "queued",
        "message": "queued",
        "error": null,
        "etaSeconds": null,
        "elapsedSeconds": null,
        "attempts": 1,
        "sourceJobId": null,
        "duplicateOfJobId": null,
        "cancelRequested": false,
        "createdAt": "2026-07-16T00:00:00Z",
        "updatedAt": "2026-07-16T00:00:00Z",
        "startedAt": null,
        "completedAt": null,
        "canceledAt": null,
        "lastHeartbeatAt": null
    }))
    .expect("the mochi job snapshot deserializes")
}

/// Drive `generate_mochi_using` against `probe` with the Mochi tier at `root` and an MLX budget of
/// `cap_gb`, from a plain `#[test]` — the env overrides are process-global, so the whole async run
/// has to sit inside the crate-wide env lock the sync `temp_env_vars` holds.
///
/// Both URLs point at a closed port on purpose: reaching the network would be a bug in these tests,
/// and an unroutable URL makes that fail loudly rather than depending on a stub's fidelity.
/// `api_url` alone is NOT enough — a tier fetch dials `huggingface_base_url`
/// (`HuggingFaceSnapshot::resolve` → `{base_url}/api/models/…/tree/…`), which `Settings::from_env()`
/// defaults to the real `https://huggingface.co`; `api_url` only carries progress/heartbeat. That is
/// exactly the trap #1577 fixed in `generate_mochi_using_refuses_before_paying_for_the_tier_download`
/// (see its doc comment), and this helper had it one field over: a caller passing `mlxQuantize: 8`
/// reaches `ensure_mochi_q8_present` → `ensure_mochi_tier_present`, and `SceneWorks/mochi-1-mlx` is a
/// public repo, so the tree resolve SUCCEEDS against the live hub and a ~13 GiB pull can start
/// landing before the heartbeat to the closed `api_url` trips it (sc-12380).
///
/// `HF_HUB_CACHE` is pinned for the same reason: `huggingface_hub_cache_dir` reads it (and
/// `HUGGINGFACE_HUB_CACHE` / `HF_HOME`) BEFORE `data_dir`, so pinning `data_dir` does NOT make the
/// cache lookup hermetic — left ambient, a dev box's real cache decides it, and the desktop injects
/// `HF_HOME` as a matter of course. Pointed at a dir with no Mochi repo, so `huggingface_snapshot_dir`
/// is `None` and `ensure_mochi_tier_present` early-returns before any network touch.
#[cfg(target_os = "macos")]
fn drive_mochi_arm(
    root: &Path,
    cap_gb: &str,
    probe: &ArmProbe,
    request: &VideoRequest,
) -> WorkerResult<(DecodedVideo, Value)> {
    let settings = Settings {
        data_dir: root.join("unused-data-dir"),
        ..offline_settings()
    };
    let job = mochi_job_snapshot();
    let loader = probe.loader();
    let hf_cache = root.join("unused-hf-cache");
    temp_env_vars(
        &[
            (
                "HF_HUB_CACHE",
                hf_cache.to_str().expect("utf-8 fixture hub"),
            ),
            (MOCHI_DIR_ENV, root.to_str().expect("utf-8 fixture root")),
            (crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, cap_gb),
        ],
        || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime builds")
                .block_on(generate_mochi_using(
                    &ApiClient::new(&settings),
                    &settings,
                    &job,
                    request,
                    "mochi_1",
                    "mlx",
                    loader,
                ))
        },
    )
}

/// **The caller-side pin the story asked for.** Drives `generate_mochi_using` end to end and asserts
/// on the frame count that REACHED the engine — so it fails for any way the arm can get the lattice
/// wrong, not just the one the pure seam covers.
///
/// Kills the sc-11992 review bypass that survived `mochi_preflight`: destructuring the preflight and
/// then re-binding `frames = wan_frame_count(request.raw_frame_count())` is clippy-clean and leaves
/// the gate running on the correct 151, so every existing test stays green — but the engine is handed
/// 149, and `149 % 6 == 5` is off Mochi's lattice, which `validate_request` hard-rejects.
#[cfg(target_os = "macos")]
#[test]
fn generate_mochi_using_hands_the_engine_the_mochi_lattice_frame_count() {
    let root_guard = mochi_root_real_sized("arm_lattice");
    let root = root_guard.path();
    let probe = ArmProbe::default();
    // A budget no clip can overflow, so the fit gate cannot be what fails this test.
    let out = drive_mochi_arm(root, "512", &probe, &mochi_request(json!({})));

    let (decoded, raw_settings) = out.expect("a 151-frame clip fits a 512 GB budget");
    assert_eq!(
        probe.engine_frames(),
        151,
        "the ARM must hand the engine the shipped 5 s default snapped onto Mochi's 6k+1 lattice"
    );
    assert_ne!(
        probe.engine_frames(),
        wan_frame_count(150),
        "routing the arm through the wan stride is the bug epic 1788 exists to fix — the engine \
             hard-rejects 149 (149 % 6 == 5)"
    );
    assert_eq!(
        probe
            .spec
            .lock()
            .unwrap()
            .as_ref()
            .expect("a load ran")
            .quantize,
        Some(Quant::Q4),
        "the arm must carry the resolved tier's quant onto the LoadSpec"
    );
    // sc-12371 REPLACED this pin's premise. It used to assert that the arm's `raw_settings`
    // carried a `frameCount` equal to `probe.engine_frames()` — i.e. that core's INDEPENDENT
    // mirror of the lattice happened to agree with the arm. That mirror is gone: the builder no
    // longer has an opinion, and the asset's `frameCount` is stamped from the ENCODED clip at
    // the funnel (`record_frame_count`). So the arm must carry no count...
    assert!(
        raw_settings.get("frameCount").is_none(),
        "the arm must not record a clip length — the funnel stamps it off the encoded frames"
    );
    // ...and this probe is the exact case that proves why recording beats predicting: the arm
    // asked the engine for 151 frames and the stub returned ONE. The old builder would have
    // written 151 onto a 1-frame clip — a sidecar lying about a file that is right there. The
    // stamp records what actually came back.
    assert_eq!(
        decoded.frames.len(),
        1,
        "the probe returns a one-frame clip"
    );
    assert_eq!(
        EncodedClip::measure(&decoded).record_frame_count(raw_settings)["frameCount"],
        json!(1),
        "the asset records the clip that exists (1), not the 151 the arm requested"
    );
    assert_ne!(
        u64::from(probe.engine_frames()),
        1,
        "the probe must discriminate: if the stub returned exactly what was requested, \
             recording and predicting would agree and this would pin nothing"
    );
}

/// The gate half of the same pin: on a 64 GB Mac the shipped 5 s default must be REFUSED, and
/// refused **before the engine is loaded** — MLX's default error handler is `exit(-1)`, so an
/// over-budget job that reaches the load takes the worker down with it rather than failing the job.
///
/// `probe.loaded()` is what makes this a pre-load assertion rather than just an error check: it is
/// only ever set from inside the loader, so it proves the arm short-circuited on the gate. Kills the
/// "inline the seam" bypass (`video_frame_count` + `mochi_tier_quant`, no `mochi_fit_check`), which
/// is green today and caught only by clippy's dead-code cascade.
#[cfg(target_os = "macos")]
#[test]
fn generate_mochi_using_refuses_an_over_budget_clip_before_loading_the_engine() {
    let root_guard = mochi_root_real_sized("arm_reject");
    let root = root_guard.path();
    let probe = ArmProbe::default();
    let out = drive_mochi_arm(root, "64", &probe, &mochi_request(json!({})));

    let message = out
        .err()
        .expect(
            "the shipped 5 s default (151 frames) needs 18.73 GiB weights + 60.56 GiB untiled \
                 decode + 2 GiB OS reserve = 81.3 GiB, which does NOT fit a 64 GB Mac",
        )
        .to_string();
    assert!(
        message.contains("Shorten the clip"),
        "the arm must surface the gate's actionable error: {message}"
    );
    assert!(
            !probe.loaded(),
            "the fit gate must refuse BEFORE the engine load — a load that starts over-budget is the \
             exit(-1) SIGKILL the gate exists to prevent, and cannot be mapped to a job error after \
             the fact"
        );
}

/// **The floor-vs-full seam** — the one case where sc-12322's two gates DISAGREE, and the only
/// thing that pins the post-download `mochi_preflight` call now that `mochi_precheck` runs the same
/// `mochi_fit_check` earlier.
///
/// Why the sibling tests can't cover this: they stage a COMPLETE tier, so the pre-check measures the
/// full weights and refuses first — the preflight becomes unobservable, and inlining it away stays
/// green (caught only by clippy's dead-code cascade, not by `cargo test`; sc-12318 AC #1).
///
/// This makes the two verdicts diverge, with **no download and no network**:
///   * `mlxQuantize: 8` ⇒ the pre-check names the **absent** `q8/` dir, so `mochi_resident_bytes`
///     folds only the shared `text_encoder/` + `vae/` siblings — a 9.73 GiB FLOOR (`q4/` is not a
///     folded component). At 115 frames: 9.73 + 46.58 + 2 = **58.31 ⇒ ADMITS** a 64 GB budget.
///   * `ensure_mochi_q8_present` then no-ops rather than fetching: `drive_mochi_arm`'s `data_dir`
///     has no HF cache, so `huggingface_snapshot_dir` is `None` and `ensure_mochi_tier_present`
///     early-returns `Ok(())`. That is what keeps this hermetic — the divergence normally needs a
///     real ~13 GiB download to materialize the tier.
///   * `resolve_mochi_model_dir` falls back to the installed `q4/`, so `mochi_preflight` sees the
///     FULL 18.73 GiB: 18.73 + 46.58 + 2 = **67.32 ⇒ REFUSES**.
///
/// So the job is admitted by the floor and refused by the full check — exactly the case the
/// post-download gate exists for. It is REACHABLE in production (a 64 GB Mac, bf16/q8 not yet
/// installed, ~2.8-4.2 s clip — well under `hardMaxDuration`'s 151 frames), and without the
/// preflight those jobs run into MLX's `exit(-1)`.
///
/// Kills the sc-12318 AC #1 mutation — inline `video_frame_count` + `mochi_tier_quant` in place of
/// `mochi_preflight` — which passes 856/0 on main: the pre-check admits here, so nothing else
/// refuses, the engine loads, and both assertions below fail.
#[cfg(target_os = "macos")]
#[test]
fn generate_mochi_using_refuses_after_the_fetch_when_the_precheck_floor_admitted() {
    // q4 installed at its real hosted size; q8 is NOT — the fixture stages no other tier.
    let root_guard = mochi_root_real_sized("arm_floor_vs_full");
    let root = root_guard.path();
    let probe = ArmProbe::default();
    // 3.8 s x 30 fps = 114 raw ⇒ 115 frames at 848x480, inside the 109..127 divergence window on a
    // 64 GB Mac. Every geometry term is EXPLICIT because `VideoRequest`'s defaults are none of
    // Mochi's, and each default silently moves this OFF the seam — into the region where the floor
    // and the full check agree — leaving a green test that proves nothing. The window is only ~9 GiB
    // wide (the q4 tier), so it is unforgiving of drift:
    //   * `fps` defaults to 25, not Mochi's 30 ⇒ 95 raw ⇒ 97 frames.
    //   * the frame defaults to 768x512, not Mochi's one trained 848x480 bucket.
    //   * `modelManifestEntry` carries `requiresDimensionsMultipleOf: 16` (Mochi's declared value)
    //     because the DEFAULT stride is 64 — under which 848 floors to 832 and the decode term,
    //     which is linear in pixels, lands ~2% low. Production passes the manifest entry; a fixture
    //     that omits it is not running the geometry it claims to.
    let request = request(json!({
        "projectId": "p",
        "model": "mochi_1",
        "mode": "text_to_video",
        "prompt": "a calico kitten",
        "duration": 3.8,
        "fps": 30,
        "width": 848,
        "height": 480,
        "modelManifestEntry": { "limits": { "requiresDimensionsMultipleOf": 16 } },
        "advanced": { "mlxQuantize": 8 },
    }));
    // Pin the fixture's own premises — the window is narrow, so a drifted default would silently
    // move this off the seam and the test would prove nothing.
    assert_eq!(request.raw_frame_count(), 114, "3.8 s x 30 fps");
    assert_eq!(
        mochi_frame_count(114),
        115,
        "115 sits in the divergence window"
    );
    assert_eq!((request.width, request.height), (848, 480));
    assert_eq!(
        mochi_tier_order(&request).first().copied(),
        Some("q8"),
        "the pre-check must name the ABSENT q8 tier, or it would measure q4 and refuse early"
    );
    assert!(!root.join("q8").exists(), "q8 must NOT be installed");
    assert_eq!(
        crate::mlx_fit_gate::mochi_resident_bytes(&root.join("q8")),
        MOCHI_Q4_TE_BYTES + MOCHI_Q4_VAE_BYTES,
        "the pre-check's floor must be the shared siblings ONLY — if it folded q4 it would refuse \
             before the fetch and this test would collapse into its sibling"
    );

    let out = drive_mochi_arm(root, "64", &probe, &request);

    let message = out
        .err()
        .expect(
            "the 9.73 GiB shared FLOOR admits this clip (58.31 < 64), but the resolved q4 tier's \
                 full 18.73 GiB does not (67.32 > 64) — the post-download gate must refuse it",
        )
        .to_string();
    assert!(
        message.contains("Shorten the clip"),
        "the refusal must be the fit gate's, i.e. `mochi_preflight` really ran: {message}"
    );
    assert!(
        !probe.loaded(),
        "an over-budget job that reaches the load is the exit(-1) SIGKILL the gate exists to \
             prevent — the pre-check's floor cannot catch this one, only the preflight can"
    );
}

/// Stage a REAL HuggingFace hub cache holding Mochi's shared `coRequisite` components and **no
/// tier dir** — the disk state of a machine that has the ~9.7 GiB shared download but has not
/// fetched a tier. Returns the hub dir to point `HF_HUB_CACHE` at.
///
/// Goes through `safe_repo_dir_name` rather than hand-writing `models--SceneWorks--mochi-1-mlx`, so
/// the fixture cannot drift from the slug the real resolver computes. Sparse, like
/// [`mochi_root_real_sized`].
#[cfg(native_lane)]
fn mochi_hf_cache_shared_only(tag: &str) -> tempfile::TempDir {
    let hub_guard = tempfile::Builder::new()
        .prefix(&format!("mochi_hf_hub_{tag}_"))
        .tempdir()
        .expect("temp dir");
    let hub = hub_guard.path();
    let repo_dir = hub.join(format!(
        "models--{}",
        sceneworks_core::hf_home::safe_repo_dir_name(MOCHI_REPO).expect("the mochi repo slug")
    ));
    let snapshot = repo_dir.join("snapshots").join(MOCHI_REVISION);
    for (relative, len) in [
        ("text_encoder/model.safetensors", MOCHI_Q4_TE_BYTES),
        ("vae/model.safetensors", MOCHI_Q4_VAE_BYTES),
    ] {
        // ~10.4 GB of encoder + VAE; sparse (see `crate::test_fixture_disk`).
        crate::test_fixture_disk::create_sparse_weights(&snapshot.join(relative), len);
    }
    std::fs::create_dir_all(snapshot.join("tokenizer")).unwrap();
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::write(repo_dir.join("refs").join("main"), MOCHI_REVISION).unwrap();
    hub_guard
}

/// **Closes the residual sc-12322 recorded against this story.** Its own mutation table ends with
/// *"pre-check moved after the fetches ⇒ survives everything. Structural to the untestable async
/// arm; tracked by sc-12318"* — the ORDER of `mochi_precheck` against `ensure_mochi_*_present` is
/// the one decision `generate_mochi` itself owns, and the whole point of sc-12322: refusing after
/// the download is the bug, not the fix.
///
/// How it discriminates. The job asks for **q8**, and the staged cache has the shared components
/// but no q8 tier — so `ensure_mochi_q8_present` is past its `!mochi_wants_q8` early-out and MUST
/// attempt a real `ensure_hf_files_cached` fetch. The two orders then give different errors:
///   * pre-check first (correct) ⇒ the gate's actionable "Shorten the clip", no network touched.
///   * pre-check after the fetches ⇒ a transport error from the download instead ⇒ RED.
///
/// **`huggingface_base_url` is what makes that hermetic, and it is NOT `api_url`.** The fetch dials
/// `settings.huggingface_base_url` (`HuggingFaceSnapshot::resolve` → `{base_url}/api/models/…/tree/…`);
/// `api_url` only carries progress/heartbeat. `Settings::from_env()` defaults the former to the real
/// `https://huggingface.co`, so overriding only `api_url` would send this test's FAILURE path to the
/// live internet: it still goes red (the download's `report_download_progress` hard-`?`s on a
/// heartbeat to the closed `api_url`), but only after really resolving the tree — and the tier is a
/// public ungated repo, so that resolve succeeds and bytes can start landing before the heartbeat
/// trips. Pinning BOTH at a closed port keeps the whole thing offline and instant. Verified by
/// pointing the base at a sentinel host and reading it back out of the mutation's error.
///
/// `HF_HUB_CACHE` is pinned at the fixture because `huggingface_hub_cache_dir` reads it (and
/// `HF_HOME`) BEFORE `data_dir` — left ambient, a dev box's real cache would decide this test.
/// `SCENEWORKS_MLX_MOCHI_DIR` is cleared for the same reason: it would bypass the HF resolution
/// this test is built on.
#[cfg(target_os = "macos")]
#[test]
fn generate_mochi_using_refuses_before_paying_for_the_tier_download() {
    let hub_guard = mochi_hf_cache_shared_only("arm_precheck");
    let hub = hub_guard.path();
    let probe = ArmProbe::default();
    let request = mochi_request(json!({ "mlxQuantize": 8 }));
    // `offline_settings` pins BOTH `api_url` and the `huggingface_base_url` the tier fetch
    // actually dials — see above, and its own doc comment.
    let settings = Settings {
        data_dir: hub.join("unused-data-dir"),
        ..offline_settings()
    };
    let job = mochi_job_snapshot();
    let loader = probe.loader();
    let out = temp_env_vars(
        &[
            ("HF_HUB_CACHE", hub.to_str().expect("utf-8 fixture hub")),
            (MOCHI_DIR_ENV, ""),
            (crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "64"),
        ],
        || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime builds")
                .block_on(generate_mochi_using(
                    &ApiClient::new(&settings),
                    &settings,
                    &job,
                    &request,
                    "mochi_1",
                    "mlx",
                    loader,
                ))
        },
    );

    let message = out
        .err()
        .expect("a 151-frame clip cannot fit a 64 GB Mac even on the shared-components floor")
        .to_string();
    assert!(
        message.contains("Shorten the clip"),
        "the refusal must come from the PRE-DOWNLOAD gate, before `ensure_mochi_q8_present` \
             charges ~13-20 GiB for an answer it never needed. A transport error here means the \
             pre-check now runs after the fetches: {message}"
    );
    assert!(!probe.loaded(), "nothing may load on a refused job");
}

/// The candle half of the sc-12318 pin, and the reason the probe harness sits on the superset cfg:
/// `generate_candle_video`'s `video_frame_count(&request.model, request.raw_frame_count())` is the
/// same unpinned caller `generate_mochi` had — swapping the call for `wan_frame_count` hands the
/// engine 149 for the shipped 5 s Mochi default, which `validate_request` hard-rejects
/// (`149 % 6 == 5`).
///
/// Runs on the windows-candle lane (`cargo test -p sceneworks-worker --features backend-candle`),
/// which is what makes this arm genuinely covered rather than asserted — the macOS lane never
/// compiles it.
///
/// 1-byte stub weights are enough: unlike the MLX arm there is no on-disk byte scan to satisfy, and
/// the residency policy reads them as negligible and stays `Resident`.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn generate_candle_video_using_hands_the_engine_the_mochi_lattice_frame_count() {
    let root_guard = mochi_root("arm_lattice_candle", &["q4"], true);
    let root = root_guard.path();
    let probe = ArmProbe::default();
    let request = mochi_request(json!({}));
    // This pinned `api_url` alone until sc-12380. It never dialed the hub only because an empty
    // `advanced` makes `mochi_wants_q8`/`_bf16` false, so `ensure_mochi_*_present` early-outs
    // before the fetch — i.e. it was one request-shape change away from the #1577 bug.
    // `offline_settings` pins `huggingface_base_url` too, so it cannot come back.
    let settings = Settings {
        data_dir: root.join("unused-data-dir"),
        ..offline_settings()
    };
    let job = mochi_job_snapshot();
    let loader = probe.loader();
    let out = temp_env_var(
        MOCHI_DIR_ENV,
        root.to_str().expect("utf-8 fixture root"),
        || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime builds")
                .block_on(generate_candle_video_using(
                    &ApiClient::new(&settings),
                    &settings,
                    &job,
                    &request,
                    std::path::Path::new(""),
                    "candle",
                    loader,
                ))
        },
    );

    let VideoRouteOutcome {
        decoded: _decoded,
        adapter,
        raw_settings: _raw_settings,
        replacement_status: status,
    } = out.expect("the candle mochi arm runs to completion");
    assert!(status.is_none(), "plain generation has no mode status");
    assert_eq!(
        probe.engine_frames(),
        151,
        "the candle ARM must hand the engine the 5 s default snapped onto Mochi's 6k+1 lattice"
    );
    assert_ne!(
        probe.engine_frames(),
        wan_frame_count(150),
        "routing this call through the wan stride hands the engine 149, which it hard-rejects"
    );
    assert_eq!(
        adapter, CANDLE_MOCHI_ADAPTER,
        "a candle-rendered clip records the candle adapter, not the MLX one"
    );
}

/// **THE sc-12373 behavior, and the only test that can prove it.** The pre-download gate's entire
/// value is its ORDER against `ensure_mochi_*_present`: a `mochi_vram_precheck` that runs AFTER the
/// fetches is a no-op the user paid ~13–20 GiB for. Nothing structural pins that — clippy's
/// dead-code pass proves the call EXISTS, never that it runs FIRST — so this drives the real async
/// arm against a stub engine (sc-12318's `_using` seam), which is what makes the ordering assertable
/// at all.
///
/// Kills the mutation the seam tests above cannot: move `mochi_vram_precheck(...)?` below the two
/// `ensure_mochi_*_present` calls ⇒ the fetch dials the unroutable hub and the failure becomes a
/// TRANSPORT error instead of "Shorten the clip" ⇒ RED. It is also the sc-12306 mutation's twin:
/// deleting the pre-check entirely leaves only the post-download gate, and the same assert fires.
///
/// Hermeticity, per #1577's lesson on the MLX twin: the tier fetch dials
/// `settings.huggingface_base_url` (NOT `api_url` — that only carries progress/heartbeat), and
/// `Settings::from_env()` defaults it to the real `https://huggingface.co`. Both are pinned at a
/// closed port so the FAILURE path can never reach the live hub.
///
/// The budget is synthetic and deterministic: `gpu_id` defaults to `"cpu"` ⇒
/// `nvidia_vram_budget_gb` → `None` ⇒ `apply_vram_cap(None, Some(64))` ⇒ `free = total = 64`. So
/// this asserts nothing about the runner's live VRAM. 64 is also the budget at which the
/// shared-components FLOOR is load-bearing at the arm level: decode + headroom alone is 62.56 and
/// would ADMIT.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn generate_candle_video_using_refuses_before_paying_for_the_tier_download() {
    let hub_guard = mochi_hf_cache_shared_only("candle_arm_precheck");
    let hub = hub_guard.path();
    let probe = ArmProbe::default();
    let request = mochi_request(json!({ "mlxQuantize": 8 }));
    // `offline_settings` pins BOTH `api_url` and the `huggingface_base_url` the tier fetch
    // actually dials, so the failure path can never reach the real hub.
    let settings = Settings {
        data_dir: hub.join("unused-data-dir"),
        ..offline_settings()
    };
    let job = mochi_job_snapshot();
    let loader = probe.loader();
    let out = temp_env_vars(
        &[
            ("HF_HUB_CACHE", hub.to_str().expect("utf-8 fixture hub")),
            (MOCHI_DIR_ENV, ""),
            (crate::vram_gate::CUDA_VRAM_CAP_ENV, "64"),
        ],
        || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime builds")
                .block_on(generate_candle_video_using(
                    &ApiClient::new(&settings),
                    &settings,
                    &job,
                    &request,
                    std::path::Path::new(""),
                    "candle",
                    loader,
                ))
        },
    );

    let message = out
        .err()
        .expect("a 151-frame clip cannot fit a 64 GB card even on the shared-components floor")
        .to_string();
    assert!(
        message.contains("Shorten the clip"),
        "the refusal must come from the PRE-DOWNLOAD gate, before `ensure_mochi_q8_present` \
             charges ~13-20 GiB for an answer it never needed. A transport error here means the \
             pre-check now runs after the fetches: {message}"
    );
    assert!(
        message.contains("VRAM"),
        "and it must be the CANDLE gate's message, not the MLX one leaking: {message}"
    );
    assert!(!probe.loaded(), "nothing may load on a refused job");
}

/// The PRE-DOWNLOAD disk state (sc-12322): the shared `coRequisite` components at their REAL
/// hosted sizes, and NO tier dir — exactly what a machine looks like when a job has toggled q8/bf16
/// but `ensure_mochi_*_present` has not run yet. Sparse, like [`mochi_root_real_sized`].
///
/// Superset cfg (sc-12373): both lanes' pre-download gates measure this same disk state.
#[cfg(native_lane)]
fn mochi_root_shared_only(tag: &str) -> tempfile::TempDir {
    let root_guard = tempfile::Builder::new()
        .prefix(&format!("mochi_precheck_{tag}_"))
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    for (relative, len) in [
        ("text_encoder/model.safetensors", MOCHI_Q4_TE_BYTES),
        ("vae/model.safetensors", MOCHI_Q4_VAE_BYTES),
    ] {
        // ~10.4 GB per call, and 7 tests call this; sparse (see `crate::test_fixture_disk`).
        crate::test_fixture_disk::create_sparse_weights(&root.join(relative), len);
    }
    std::fs::create_dir_all(root.join("tokenizer")).unwrap();
    root_guard
}

/// THE sc-12322 behavior: the 5 s default is refused on a 64 GB Mac with NO tier on disk — i.e.
/// before the ~13-20 GiB download the old ordering charged for the same answer.
///
/// The fixture's premise — the decision is reached with NO tier dir on disk — is what makes this a
/// PRE-download test rather than a second copy of the `mochi_preflight` pair.
///
/// The three mutations, MEASURED not assumed:
///   * pre-check unconditionally admits ⇒ **RED here** (this test + the floor test). This is the
///     story's required mutation-check.
///   * `mochi_precheck(...)?` deleted from `generate_mochi` ⇒ **RED** at
///     `generate_mochi_using_refuses_before_paying_for_the_tier_download` (sc-12318), which drives
///     the arm itself. Previously this was green-but-for-clippy's dead-code cascade.
///   * pre-check MOVED to after `ensure_mochi_*_present` ⇒ **RED**, same test: the refusal comes
///     back as a transport error from the download instead of the gate's message. This was recorded
///     here as "survives everything — structural to the untestable async arm"; that premise was
///     wrong (the arm IS drivable) and the residual is now closed.
#[cfg(target_os = "macos")]
#[test]
fn mochi_precheck_refuses_the_5s_default_before_any_tier_is_downloaded() {
    let root_guard = mochi_root_shared_only("reject");
    let root = root_guard.path();
    // The requested tier does NOT exist yet — the pre-check must still decide.
    let tier_dir = root.join("bf16");
    assert!(
        !tier_dir.exists(),
        "the fixture must model the pre-download state"
    );
    let out = temp_env_var(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "64", || {
        mochi_precheck("mochi_1", "mochi_1", Some(&tier_dir), 150, 848, 480)
    });

    let message = out
            .expect_err(
                "the shipped 5 s default (151 frames) needs 9.73 GiB of already-present shared \
                 components + 60.56 GiB untiled decode + 2 GiB OS reserve = 72.29 GiB, which does NOT \
                 fit a 64 GB Mac — so the answer is knowable BEFORE the ~20 GiB bf16 download",
            )
            .to_string();
    assert!(message.contains("mochi_1"), "names the model: {message}");
    assert!(
        message.contains("Shorten the clip"),
        "the early refusal must carry the same actionable lever as the full gate: {message}"
    );
}

/// Why the pre-check measures the WEIGHTS FLOOR and not just the decode term (sc-12322's own
/// description proposed decode-only). On a 64 GB Mac the decode + OS reserve for the shipped
/// default is 62.56 GiB — it FITS, by 1.44 GiB. So a weights-free pre-check admits exactly the job
/// in this story's title, downloads ~20 GiB, and only then refuses: the bug, unfixed.
///
/// The already-present shared co-requisites are what push the floor over the line. This test fails
/// the moment someone "simplifies" the pre-check to decode-only.
#[cfg(target_os = "macos")]
#[test]
fn mochi_precheck_needs_the_shared_weights_floor_to_catch_the_64gb_default() {
    // Decode + OS alone does NOT bust a 64 GB budget at the shipped default …
    // (`mochi_decode_peak_gb` moved to the backend-neutral `fit_gate` in sc-12306, when the candle
    // video lane grew the same frame-dependent gate; the arithmetic is unchanged.)
    let decode_only = crate::fit_gate::mochi_decode_peak_gb(151, 848, 480) + 2.0;
    assert!(
        decode_only < 64.0,
        "a weights-free pre-check would ADMIT the titled case ({decode_only:.2} < 64) — which is \
             precisely why the floor is load-bearing"
    );

    // … but the floor the shared components already put on disk does.
    let root_guard = mochi_root_shared_only("floor");
    let root = root_guard.path();
    let out = temp_env_var(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "64", || {
        mochi_precheck(
            "mochi_1",
            "mochi_1",
            Some(&root.join("bf16")),
            150,
            848,
            480,
        )
    });
    assert!(
        out.is_err(),
        "the shared co-requisites (~9.73 GiB) are already on disk before any tier fetch, and \
             {decode_only:.2} + 9.73 > 64 — the pre-check must use them"
    );
}

/// The other direction, and the property that makes an early gate SAFE: a clip that fits is NOT
/// refused early. Without this the pre-check could blanket-reject and still pass the test above —
/// and a pre-check that refuses a fitting config is strictly worse than the late refusal it
/// replaces, because no download can ever redeem it.
#[cfg(target_os = "macos")]
#[test]
fn mochi_precheck_admits_a_short_clip_on_the_same_64gb_mac() {
    let root_guard = mochi_root_shared_only("admit");
    let root = root_guard.path();
    let out = temp_env_var(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "64", || {
        mochi_precheck("mochi_1", "mochi_1", Some(&root.join("bf16")), 19, 848, 480)
    });

    out.expect(
        "19 frames needs 9.73 floor + 9.32 decode + 2 OS = 21.1 GiB — it fits, so the pre-check \
             must let the download proceed",
    );
}

/// Fail-open, twice over: no locatable root (`None`) and a root with nothing measurable on disk
/// both ADMIT. The pre-check never blocks without evidence — same rule as the gate it calls
/// (`weight_bytes == 0` ⇒ no signal). A first-ever Mochi job must reach the download, not be
/// refused for not having downloaded yet.
#[cfg(target_os = "macos")]
#[test]
fn mochi_precheck_admits_without_a_signal() {
    // No root at all ⇒ nothing to measure.
    temp_env_var(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "64", || {
        mochi_precheck("mochi_1", "mochi_1", None, 150, 848, 480)
    })
    .expect("no locatable model root ⇒ no signal ⇒ admit, never a phantom refusal");

    // An empty root ⇒ the scan sums 0 bytes ⇒ still no signal, even though the clip is huge.
    let root_guard = tempfile::Builder::new()
        .prefix("mochi_precheck_empty_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    std::fs::create_dir_all(root.join("bf16")).unwrap();
    let out = temp_env_var(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "64", || {
        mochi_precheck(
            "mochi_1",
            "mochi_1",
            Some(&root.join("bf16")),
            150,
            848,
            480,
        )
    });
    out.expect("unmeasurable weights ⇒ no signal ⇒ admit and let the full gate decide later");
}

/// The pre-check must measure the tier the job ASKED for, not the smaller one already installed.
/// `resolve_mochi_model_dir` deliberately falls back to a smaller complete tier — reusing it here
/// would measure q4's bytes for a bf16 job and, worse, hard-error when nothing is installed at all.
#[cfg(target_os = "macos")]
#[test]
fn mochi_precheck_dir_names_the_requested_tier_not_the_installed_fallback() {
    let root_guard = mochi_root("precheck_dir", &["q4"], true);
    let root = root_guard.path();
    let settings = Settings {
        data_dir: root.join("unused-data-dir"),
        ..crate::test_env::offline_settings()
    };
    let dir = temp_env_var(MOCHI_DIR_ENV, root.to_str().unwrap(), || {
        // bf16 requested; only q4 is on disk.
        mochi_precheck_dir(&settings, &mochi_request(json!({ "mlxQuantize": 16 })))
    });

    assert_eq!(
        dir.as_deref(),
        Some(root.join("bf16").as_path()),
        "the requested tier's path, existence NOT required — measuring the q4 fallback would \
             under-count a bf16 job's weights against a budget it must clear"
    );
}

/// Mochi is text-to-video ONLY (`conditioning: []` on both descriptors). `VideoRequest`'s mode
/// DEFAULTS to `image_to_video` when the payload omits one, so the mode gate is what keeps a
/// conditioning-shaped job out of the Mochi route — without it an unmoded payload would route to
/// Mochi and fail deep in the engine.
#[cfg(target_os = "macos")]
#[test]
fn mochi_available_is_text_to_video_only() {
    let root_guard = mochi_root("mode", &["q4"], true);
    let root = root_guard.path();
    let settings = Settings {
        data_dir: root.join("unused-data-dir"),
        ..crate::test_env::offline_settings()
    };
    temp_env_var(MOCHI_DIR_ENV, root.to_str().unwrap(), || {
        let t2v = request(json!({
            "projectId": "p", "model": "mochi_1", "mode": "text_to_video", "prompt": "p"
        }));
        assert!(
            mochi_available(&t2v, &settings),
            "a t2v mochi job with resolvable weights must route to the Mochi engine"
        );
        // Every non-t2v mode — including the DEFAULT the DTO applies when `mode` is absent.
        for mode in [
            "image_to_video",
            "first_last_frame",
            "extend_clip",
            "video_bridge",
            "replace_person",
            "animate_character",
        ] {
            let req = request(json!({
                "projectId": "p", "model": "mochi_1", "mode": mode, "prompt": "p"
            }));
            assert!(
                !mochi_available(&req, &settings),
                "mochi has no {mode} surface (conditioning: [])"
            );
        }
        let unmoded = request(json!({ "projectId": "p", "model": "mochi_1", "prompt": "p" }));
        assert_eq!(unmoded.mode, "image_to_video", "the DTO's default mode");
        assert!(
            !mochi_available(&unmoded, &settings),
            "a payload with no mode defaults to i2v and must NOT reach the t2v-only engine"
        );
    });
}

#[test]
fn mochi_mode_gate_rejects_every_conditioning_shape() {
    let mut request = request(json!({
        "projectId": "p", "model": "mochi_1", "mode": "text_to_video", "prompt": "p"
    }));
    assert!(mochi::validate_mochi_mode(&request).is_ok());

    for mode in [
        "image_to_video",
        "first_last_frame",
        "extend_clip",
        "video_bridge",
        "replace_person",
    ] {
        request.mode = mode.to_owned();
        let error = mochi::validate_mochi_mode(&request).expect_err("conditioning mode must fail");
        assert!(
            matches!(error, WorkerError::InvalidPayload(ref message)
                if message.contains("text_to_video only") && message.contains(mode)),
            "unexpected error for {mode}: {error:?}"
        );
    }
}

/// A Mochi t2v job with resolvable weights routes to `VideoRoute::Mochi` — and, critically, a
/// Mochi job whose weights DON'T resolve must NOT silently become `VideoRoute::Stub` output:
/// `ensure_video_engine_weights` (the sc-4176 fail-loud gate the Stub arm calls) must error.
#[cfg(target_os = "macos")]
#[test]
fn mochi_routes_to_the_mochi_engine_and_never_degrades_to_a_fake_video() {
    let root_guard = mochi_root("route", &["q4"], true);
    let root = root_guard.path();
    let settings = Settings {
        data_dir: root.join("unused-data-dir"),
        ..crate::test_env::offline_settings()
    };
    let req = request(json!({
        "projectId": "p", "model": "mochi_1", "mode": "text_to_video", "prompt": "p"
    }));
    temp_env_var(MOCHI_DIR_ENV, root.to_str().unwrap(), || {
        assert_eq!(
            resolve_video_route(&req, &settings),
            VideoRoute::Mochi("mochi_1")
        );
        // Adding Mochi must not perturb any pre-existing route.
        let wan = request(json!({
            "projectId": "p", "model": "wan_2_2", "mode": "text_to_video", "prompt": "p"
        }));
        assert!(!matches!(
            resolve_video_route(&wan, &settings),
            VideoRoute::Mochi(_)
        ));
    });

    // Weights absent (no override, empty data dir) ⇒ the route falls to Stub, BUT the Stub arm's
    // fail-loud gate must refuse rather than hand back a procedural fake video.
    let empty_guard = tempfile::Builder::new()
        .prefix("mochi_empty_")
        .tempdir()
        .expect("temp dir");
    let empty = empty_guard.path();
    let bare = Settings {
        data_dir: empty.to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    temp_env_var(MOCHI_DIR_ENV, "", || {
        assert_eq!(resolve_video_route(&req, &bare), VideoRoute::Stub);
        let err = ensure_video_engine_weights(&req, &bare)
            .expect_err("an unprovisioned mochi MUST fail loudly, never render a fake video");
        let WorkerError::InvalidPayload(message) = err else {
            panic!("expected an actionable InvalidPayload");
        };
        assert!(
            message.contains("mochi_1") && message.contains("Model Manager"),
            "the error must name the model and tell the user what to do: {message}"
        );
    });
}

// ---------------------------------------------------------------------------
// Krea Realtime 14B (epic 8431 / sc-8443 S10) — routing + VideoRequest→GenerationRequest mapping.
// ---------------------------------------------------------------------------

/// A temp dir holding just a `config.json`, so `local_mlx_dir` accepts it as a resolvable Krea
/// Realtime snapshot (the loader is stubbed in the mapping test, so the contents are never read).
///
/// Returns the guard rather than a bare path: the `temp_dir()/krea_{tag}_{pid}` this replaces was
/// never removed on ANY path — not even a passing one — and keyed uniqueness on the process, so a
/// run landing on a recycled PID resolved against an unrelated earlier run's snapshot (sc-17707).
/// Callers must hold the guard for as long as the resolver reads the directory.
#[cfg(target_os = "macos")]
fn krea_fake_model_dir(tag: &str) -> tempfile::TempDir {
    let dir_guard = tempfile::Builder::new()
        .prefix(&format!("krea_{tag}_"))
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    // A FLAT locally-converted snapshot: `config.json` is what `local_mlx_dir` counts, and
    // `dit.safetensors` (+ the stock Wan companions) is what makes it actually loadable — the
    // `krea_realtime_dir_has_transformer` probe the resolver runs, mirroring the engine's own
    // `t2v::open_transformer_weights`. A `config.json`-only dir would resolve as a model dir and then
    // die inside the loader, so the fixture must carry weights (sc-15258).
    for file in [
        "config.json",
        "dit.safetensors",
        "t5_encoder.safetensors",
        "tokenizer.json",
        "vae.safetensors",
    ] {
        std::fs::write(dir.join(file), "{}").unwrap();
    }
    dir_guard
}

/// A `JobSnapshot` for a Krea Realtime video job.
#[cfg(target_os = "macos")]
fn krea_job_snapshot() -> JobSnapshot {
    serde_json::from_value(json!({
        "id": "job-krea-1",
        "type": "video_generate",
        "status": "running",
        "projectId": null,
        "projectName": null,
        "payload": { "model": "krea_realtime_14b" },
        "result": {},
        "requestedGpu": "auto",
        "assignedGpu": null,
        "workerId": "test-worker",
        "progress": 0.0,
        "stage": "queued",
        "message": "queued",
        "error": null,
        "etaSeconds": null,
        "elapsedSeconds": null,
        "attempts": 1,
        "sourceJobId": null,
        "duplicateOfJobId": null,
        "cancelRequested": false,
        "createdAt": "2026-07-26T00:00:00Z",
        "updatedAt": "2026-07-26T00:00:00Z",
        "startedAt": null,
        "completedAt": null,
        "canceledAt": null,
        "lastHeartbeatAt": null
    }))
    .expect("the krea job snapshot deserializes")
}

/// The SceneWorks id maps to the engine id 1:1 and matches nothing else — so appending the krea arm to
/// the route ladder can't shadow (or be shadowed by) any pre-existing engine.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_engine_id_maps_only_krea() {
    assert_eq!(
        krea_realtime_engine_id("krea_realtime_14b"),
        Some("krea_realtime_14b")
    );
    for other in [
        "wan_2_2",
        "wan_2_2_t2v_14b",
        "scail2_14b",
        "bernini",
        "mochi_1",
        "svd",
        "ltx_2_3",
        "krea_2_turbo", // the unrelated IMAGE crate — must NOT collide with the video engine
    ] {
        assert_eq!(
            krea_realtime_engine_id(other),
            None,
            "{other} must not resolve to the Krea Realtime engine"
        );
    }
}

/// The invariant this story exists to wire, tested on the pure shape helper without a GPU or assets:
/// a reference still → i2v `Reference` with `strength` DROPPED (`None`); a source clip → v2v
/// `VideoClip` with `strength` HONORED; a clip WINS over a still (v2v precedence, matching the engine's
/// `run`); no media → t2v (empty). Discriminating: the `VideoClip` strength must equal the value passed
/// (not a hardcoded default), and the `Reference` strength must be `None` — a future edit that started
/// honoring i2v strength would turn this red.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_conditioning_i2v_drops_strength_v2v_honors_it() {
    let still = || gen_core::Image {
        width: 2,
        height: 2,
        pixels: vec![0u8; 12],
    };
    let clip = || {
        vec![gen_core::Image {
            width: 2,
            height: 2,
            pixels: vec![0u8; 12],
        }]
    };

    // i2v: a still, strength argument is a no-op → Reference { strength: None }.
    let i2v = krea_realtime_conditioning(Some(still()), None, 0.9);
    assert_eq!(i2v.len(), 1);
    match &i2v[0] {
        Conditioning::Reference { strength, .. } => assert_eq!(
            *strength, None,
            "i2v strength is a NO-OP — the reference must carry no strength"
        ),
        other => panic!("i2v must be a Reference, got {other:?}"),
    }

    // v2v: a clip → VideoClip whose strength equals the honored value (0.35, not a default).
    let v2v = krea_realtime_conditioning(None, Some(clip()), 0.35);
    assert_eq!(v2v.len(), 1);
    match &v2v[0] {
        Conditioning::VideoClip {
            frames, strength, ..
        } => {
            assert_eq!(frames.len(), 1);
            assert_eq!(*strength, 0.35, "v2v must HONOR the resolved strength");
        }
        other => panic!("v2v must be a VideoClip, got {other:?}"),
    }

    // A clip and a still together → v2v wins (the engine prefers VideoClip).
    let both = krea_realtime_conditioning(Some(still()), Some(clip()), 0.5);
    assert_eq!(both.len(), 1);
    assert!(
        matches!(both[0], Conditioning::VideoClip { .. }),
        "a clip must take precedence over a still (v2v)"
    );

    // No media → t2v (no conditioning).
    assert!(krea_realtime_conditioning(None, None, 1.0).is_empty());
}

/// A Krea Realtime job with resolvable weights routes to `VideoRoute::KreaRealtime` — and, critically,
/// one whose weights DON'T resolve must NOT silently become `VideoRoute::Stub` output: the Stub arm's
/// fail-loud gate (`ensure_video_engine_weights`) must error. Also pins that adding the krea arm does
/// not pull any other model onto it.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_routes_to_the_krea_engine_and_never_degrades_to_a_fake_video() {
    let model_dir_guard = krea_fake_model_dir("route");
    let model_dir = model_dir_guard.path();
    // Never created and never cleaned before: a bare `temp_dir()/krea_route_data_{pid}` path
    // handed straight to `Settings` (sc-17707).
    let data_dir_guard = tempfile::Builder::new()
        .prefix("krea_route_data_")
        .tempdir()
        .expect("temp dir");
    let settings = Settings {
        data_dir: data_dir_guard.path().to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let req = request(json!({
        "projectId": "p", "model": "krea_realtime_14b", "mode": "text_to_video", "prompt": "p"
    }));
    temp_env_var(
        "SCENEWORKS_MLX_KREA_REALTIME_DIR",
        model_dir.to_str().unwrap(),
        || {
            assert_eq!(
                resolve_video_route(&req, &settings),
                VideoRoute::KreaRealtime("krea_realtime_14b")
            );
            // A non-krea model never lands on the krea route (even though krea weights ARE available):
            // routing is keyed on the model id, not merely availability.
            for other in ["wan_2_2", "scail2_14b", "bernini", "mochi_1"] {
                let r = request(json!({
                    "projectId": "p", "model": other, "mode": "text_to_video", "prompt": "p"
                }));
                assert!(
                    !matches!(
                        resolve_video_route(&r, &settings),
                        VideoRoute::KreaRealtime(_)
                    ),
                    "{other} must not route to KreaRealtime"
                );
            }
        },
    );

    // Weights absent ⇒ the route falls to Stub, BUT the Stub arm's fail-loud gate must refuse
    // rather than hand back a procedural fake video. Isolate every HF cache variable so a developer's
    // real downloaded Krea tier cannot turn this absence fixture into an available route.
    let empty_guard = tempfile::Builder::new()
        .prefix("krea_empty_")
        .tempdir()
        .expect("temp dir");
    let empty = empty_guard.path();
    let bare = Settings {
        data_dir: empty.to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    temp_env_vars(
        &[
            ("SCENEWORKS_MLX_KREA_REALTIME_DIR", ""),
            ("HF_HUB_CACHE", empty.to_str().unwrap()),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", ""),
        ],
        || {
            assert_eq!(resolve_video_route(&req, &bare), VideoRoute::Stub);
            let err = ensure_video_engine_weights(&req, &bare)
                .expect_err("an unprovisioned krea MUST fail loudly, never render a fake video");
            let WorkerError::InvalidPayload(message) = err else {
                panic!("expected an actionable InvalidPayload");
            };
            assert!(
                message.starts_with("krea_realtime: no MLX weights found.")
                    && message.contains("Download the turnkey SceneWorks/krea-realtime-14b-mlx")
                    && message.contains("Model Manager")
                    && message.contains("$SCENEWORKS_MLX_KREA_REALTIME_DIR")
                    && message.contains(
                        &empty.join("models/mlx/krea_realtime").display().to_string()
                    ),
                "the error must name the model family, published snapshot and installation routes: {message}"
            );
        },
    );
}

/// The caller-side mapping pin: drives `generate_krea_realtime_using` end to end (through the
/// `generate_video` heartbeat funnel) against a stub generator and asserts on the `GenerationRequest`
/// that REACHED the engine — prompt, `steps` (from advanced), seed, fps, and the Wan-lattice frame
/// count — for a t2v job (no conditioning). CFG off: no negative prompt reaches the engine. This is
/// what proves the VideoRequest→GenerationRequest scalar mapping AND that the generate path
/// structurally runs through the funnel (a clip comes back).
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_using_hands_the_engine_the_mapped_t2v_request() {
    let model_dir_guard = krea_fake_model_dir("map");
    let model_dir = model_dir_guard.path();
    let settings = Settings {
        data_dir: model_dir.join("unused-data-dir"),
        ..offline_settings()
    };
    let req = request(json!({
        "projectId": "p",
        "model": "krea_realtime_14b",
        "mode": "text_to_video",
        "prompt": "aurora over a fjord",
        "seed": 4242,
        "fps": 16,
        "duration": 2.0,
        "advanced": { "steps": 6 }
    }));
    // raw = round(2.0 * 16) = 32; the Wan 1-mod-4 stride floors 32 → 29 (the DiT + z16 VAE ARE stock Wan).
    assert_eq!(wan_frame_count(req.raw_frame_count()), 29);

    let job = krea_job_snapshot();
    let probe = ArmProbe::default();
    let loader = probe.loader();
    let decoded = temp_env_var(
        "SCENEWORKS_MLX_KREA_REALTIME_DIR",
        model_dir.to_str().unwrap(),
        || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime builds")
                .block_on(generate_krea_realtime_using(
                    &ApiClient::new(&settings),
                    &settings,
                    &job,
                    &req,
                    // project_path — never touched by a t2v request (no media loaded).
                    model_dir,
                    "krea_realtime_14b",
                    "mlx",
                    loader,
                ))
        },
    )
    .expect("krea t2v generation runs through the funnel against the probe");

    // The clip came back through the funnel — the generate path structurally ran the heartbeat loop.
    let (decoded, raw_settings) = decoded;
    assert!(!decoded.frames.is_empty());
    // The fixture is a flat snapshot with no explicit `mlxQuantize`, so the dense-video Q4 default
    // is what loads — and the arm now stamps it on the `rawSettings` it returns rather than handing
    // back a bare tier string. Reading the field through `as_str` targets the stamp itself, which is
    // what the caller actually records on the asset.
    assert_eq!(
        raw_settings.get("kreaRealtimeTier").and_then(Value::as_str),
        Some("q4"),
    );

    let seen = probe.request.lock().unwrap();
    let gen = seen.as_ref().expect("the arm reached the engine");
    assert_eq!(gen.prompt, "aurora over a fjord");
    assert_eq!(gen.steps, Some(6), "advanced steps map to the engine steps");
    assert_eq!(gen.seed, Some(4242), "the explicit seed maps through");
    assert_eq!(gen.fps, Some(16));
    assert_eq!(gen.frames, Some(29), "frame count uses the Wan lattice");
    assert_eq!(
        gen.negative_prompt, None,
        "CFG off — no negative prompt reaches the engine"
    );
    assert!(
        gen.conditioning.is_empty(),
        "a t2v request carries no conditioning"
    );

    drop(seen);
}

// ---------------------------------------------------------------------------
// Krea Realtime Wan-family LoRA passthrough (sc-15017, S15).
// ---------------------------------------------------------------------------

/// 🔴 The story: a user-selected Wan-family LoRA must actually REACH the engine on
/// `LoadSpec::adapters`. Before this the krea arm hard-coded an empty `adapters` (the S15 seam), so
/// a selected LoRA was silently ignored and the base DiT rendered.
///
/// Discriminating on purpose: the asserted scale is the request's **0.35**, not `lora_scale`'s 0.8
/// default, and the second file is tagged `Lokr` from its own metadata — so an arm that dropped the
/// specs, or one that synthesized a default spec, fails.
///
/// Mutation check (verified RED): restore `..VideoGenInput::default()`'s empty `adapters` in
/// `generate_krea_realtime_using`.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_passes_selected_loras_to_the_engine_load_spec() {
    let root_guard = krea_fake_model_dir("lora");
    let root = root_guard.path();
    let style = root.join("origami_style.safetensors");
    let character = root.join("hero.safetensors");
    write_lora_fixture(&style, None);
    write_lora_fixture(&character, Some("lokr"));
    // sc-5723: LoRA paths are confined to the app data dir, so point `data_dir` at the fixture root.
    let settings = Settings {
        data_dir: root.to_path_buf(),
        ..offline_settings()
    };
    let req = request(json!({
        "projectId": "p",
        "model": "krea_realtime_14b",
        "mode": "text_to_video",
        "prompt": "a red fox trotting through snowy pines",
        "duration": 2.0,
        "fps": 24,
        "loras": [
            { "path": style.to_string_lossy(), "weight": 0.35 },
            { "path": character.to_string_lossy(), "weight": 0.9 },
        ],
    }));

    let probe = ArmProbe::default();
    let loader = probe.loader();
    let job = krea_job_snapshot();
    temp_env_var(
        "SCENEWORKS_MLX_KREA_REALTIME_DIR",
        root.to_str().unwrap(),
        || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime builds")
                .block_on(generate_krea_realtime_using(
                    &ApiClient::new(&settings),
                    &settings,
                    &job,
                    &req,
                    root,
                    "krea_realtime_14b",
                    "mlx",
                    loader,
                ))
                .expect("krea generation with LoRAs runs through the funnel");
        },
    );

    let seen = probe.spec.lock().unwrap();
    let spec = seen.as_ref().expect("the arm loaded an engine");
    assert_eq!(
        spec.adapters.len(),
        2,
        "both selected LoRAs must reach the engine's LoadSpec"
    );
    assert_eq!(spec.adapters[0].path, style);
    assert!(
        (spec.adapters[0].scale - 0.35).abs() < 1e-6,
        "the request's own weight must ride through, not the 0.8 default: {}",
        spec.adapters[0].scale
    );
    assert_eq!(spec.adapters[0].kind, AdapterKind::Lora);
    assert_eq!(spec.adapters[1].kind, AdapterKind::Lokr);
    assert!(
        spec.adapters
            .iter()
            .all(|adapter| adapter.moe_expert.is_none()),
        "Krea Realtime is a single dense transformer — no MoE expert tagging"
    );

    drop(seen);
}

/// The per-job LoRA cap is enforced on the krea arm too, and it is enforced BEFORE the tier fetch —
/// so an over-cap job fails immediately instead of after pulling a multi-GB tier. The probe proves
/// the second half: nothing was loaded.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_rejects_more_loras_than_the_cap_before_loading_anything() {
    let root_guard = krea_fake_model_dir("loracap");
    let root = root_guard.path();
    let style = root.join("style.safetensors");
    write_lora_fixture(&style, None);
    let settings = Settings {
        data_dir: root.to_path_buf(),
        ..offline_settings()
    };
    let many: Vec<Value> = (0..MAX_JOB_LORAS + 1)
        .map(|_| json!({ "path": style.to_string_lossy() }))
        .collect();
    let over = request(json!({
        "projectId": "p",
        "model": "krea_realtime_14b",
        "mode": "text_to_video",
        "prompt": "p",
        "duration": 2.0,
        "fps": 24,
        "loras": many,
    }));
    // The same request one LoRA lighter resolves — so the rejection is the CAP, not the fixture.
    let under = request(json!({
        "projectId": "p",
        "model": "krea_realtime_14b",
        "mode": "text_to_video",
        "prompt": "p",
        "loras": (0..MAX_JOB_LORAS)
            .map(|_| json!({ "path": style.to_string_lossy() }))
            .collect::<Vec<Value>>(),
    }));
    assert_eq!(
        resolve_krea_realtime_adapters(&settings, &under)
            .expect("at the cap resolves")
            .len(),
        MAX_JOB_LORAS
    );

    let probe = ArmProbe::default();
    let loader = probe.loader();
    let job = krea_job_snapshot();
    let result = temp_env_var(
        "SCENEWORKS_MLX_KREA_REALTIME_DIR",
        root.to_str().unwrap(),
        || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime builds")
                .block_on(generate_krea_realtime_using(
                    &ApiClient::new(&settings),
                    &settings,
                    &job,
                    &over,
                    root,
                    "krea_realtime_14b",
                    "mlx",
                    loader,
                ))
        },
    );
    assert!(matches!(result, Err(WorkerError::InvalidPayload(_))));
    assert!(
        probe.spec.lock().unwrap().is_none(),
        "an over-cap job must be refused before any engine load"
    );
}

/// Coverage comes only from the engine's actual report. A fully-applied lightx2v-shaped file must not
/// inherit the old header prediction, while a genuinely out-of-surface target produces an accurate
/// 1-of-2 stamp.
///
/// Mutation checks (verified RED): substitute stale header-derived counts; sever the
/// `Generator::adapter_apply_reports` read in the decoded-video funnel.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_coverage_uses_engine_reports_not_header_predictions() {
    #[derive(Clone)]
    struct LogWriter(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for LogWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogWriter {
        type Writer = Self;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    let reports = vec![
        gen_core::AdapterApplyReport {
            adapter_path: PathBuf::from("/models/lightx2v_step_distill.safetensors"),
            applied: 647,
            skipped: Vec::new(),
        },
        gen_core::AdapterApplyReport {
            adapter_path: PathBuf::from("/models/i2v_foreign_target.safetensors"),
            applied: 1,
            skipped: vec!["blocks.0.cross_attn.norm_k_img".to_owned()],
        },
    ];
    let clean_coverage = krea_realtime_lora_coverage(&reports[..1]);
    assert!(
        clean_coverage.partial.is_empty(),
        "all 647 real lightx2v diff-patch targets landed, so no partial stamp is truthful"
    );
    let coverage = krea_realtime_lora_coverage(&reports);
    assert_eq!(
        coverage.partial,
        vec![("i2v_foreign_target.safetensors".to_owned(), 1, 2)],
        "only the engine-reported skip is partial, with applied+skipped as the exact target total"
    );
    let req = request(json!({ "projectId": "p", "model": "krea_realtime_14b" }));
    let raw = krea_realtime_raw_settings(&req, "q4", &coverage);
    let stamped = raw
        .get("kreaRealtimeLoraPartial")
        .and_then(Value::as_array)
        .expect("the partial application is stamped on the asset");
    assert_eq!(stamped.len(), 1);
    assert_eq!(
        stamped[0].get("file").and_then(Value::as_str),
        Some("i2v_foreign_target.safetensors")
    );
    assert_eq!(
        stamped[0].get("unappliedKeys").and_then(Value::as_u64),
        Some(1)
    );
    assert_eq!(stamped[0].get("totalKeys").and_then(Value::as_u64), Some(2));

    // Concurrent subscriber-less tests can first-hit this warn's callsite and cache
    // `Interest::never`, silently emptying this capture (see test_env).
    crate::test_env::install_tracing_interest_floor();
    let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_writer(LogWriter(std::sync::Arc::clone(&captured)))
        .finish();
    tracing::subscriber::with_default(subscriber, || coverage.warn());
    let log = String::from_utf8(captured.lock().unwrap().clone()).unwrap();
    assert!(
        log.contains("\"event\":\"krea_realtime_lora_partially_applied\"")
            && log.contains("\"unapplied_keys\":1")
            && log.contains("\"total_keys\":2")
            && log.contains("i2v_foreign_target.safetensors"),
        "the warn event carries the same accurate engine counts as the stamp: {log}"
    );
}

/// The Krea arm must carry the provider report through the shared generation funnel before building
/// raw settings. This is the non-circular plumbing witness: the injected generator owns the report;
/// neither the request nor any adapter header contains these counts.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_arm_stamps_the_report_returned_by_the_loaded_generator() {
    let root_guard = krea_fake_model_dir("reported_coverage");
    let root = root_guard.path();
    let settings = Settings {
        data_dir: root.to_path_buf(),
        ..offline_settings()
    };
    let req = request(json!({
        "projectId": "p",
        "model": "krea_realtime_14b",
        "mode": "text_to_video",
        "prompt": "p",
    }));
    let probe = ArmProbe::default();
    *probe.adapter_reports.lock().unwrap() = vec![gen_core::AdapterApplyReport {
        adapter_path: PathBuf::from("/engine/resolved/out_of_surface.safetensors"),
        applied: 1,
        skipped: vec!["blocks.0.cross_attn.norm_k_img".to_owned()],
    }];
    let result = temp_env_var(
        "SCENEWORKS_MLX_KREA_REALTIME_DIR",
        root.to_str().unwrap(),
        || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime builds")
                .block_on(generate_krea_realtime_using(
                    &ApiClient::new(&settings),
                    &settings,
                    &krea_job_snapshot(),
                    &req,
                    root,
                    "krea_realtime_14b",
                    "mlx",
                    probe.loader(),
                ))
        },
    )
    .expect("probe generation succeeds");
    let stamp = result
        .1
        .get("kreaRealtimeLoraPartial")
        .and_then(Value::as_array)
        .expect("the provider report reaches rawSettings");
    assert_eq!(
        stamp,
        &[json!({
            "file": "out_of_surface.safetensors",
            "unappliedKeys": 1,
            "totalKeys": 2,
        })]
    );
}

/// 🔴 The hard-error class a real user hits: an I2V-family Wan LoRA targets `cross_attn.k_img` /
/// `v_img`, which a T2V backbone does not have at any surface width. The engine is right to refuse —
/// but the raw text is an engine-internal module list behind a generic "video load failed". The
/// annotation must name the LoRA, say WHY, and say what to do, while keeping the engine detail.
///
/// Discriminating: the generic (non-I2V) arm produces a DIFFERENT hint, a non-adapter `Msg` is
/// returned byte-identical, and the typed `Canceled` — which the funnel matches on to report a clean
/// user cancellation — must never be laundered into a `Msg`.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_lora_load_errors_are_rewritten_into_actionable_guidance() {
    let loras = vec!["Squish_I2V.safetensors".to_owned()];
    let i2v = gen_core::Error::Msg(
        "krea_realtime_14b adapters: 80 adapter target(s) matched no module (surfaced, not \
         silently dropped): [\"blocks.0.cross_attn.k_img\", \"blocks.0.cross_attn.v_img\"]"
            .to_owned(),
    );
    let annotated = annotate_krea_realtime_lora_error(i2v, &loras).to_string();
    assert!(
        annotated.contains("Squish_I2V.safetensors"),
        "the message must name the LoRA the user picked: {annotated}"
    );
    assert!(
        annotated.contains("image-to-video") && annotated.contains("cross_attn.k_img"),
        "the I2V class must be diagnosed, not left as a module dump: {annotated}"
    );
    assert!(
        annotated.contains("blocks.0.cross_attn.v_img"),
        "the engine detail is kept, not swallowed: {annotated}"
    );

    // A non-I2V adapter failure gets the generic Wan-family hint — so the I2V wording above is a
    // real branch, not text that always renders.
    let other = gen_core::Error::Msg(
        "krea_realtime_14b adapters: no target modules matched across 1 adapter file(s)".to_owned(),
    );
    let generic = annotate_krea_realtime_lora_error(other, &loras).to_string();
    assert!(
        !generic.contains("image-to-video"),
        "a non-I2V failure must not claim an I2V cause: {generic}"
    );
    assert!(
        generic.contains("Wan-family") && generic.contains("Squish_I2V.safetensors"),
        "the generic branch still names the LoRA and the family that works: {generic}"
    );

    // Not an adapter failure → untouched.
    let unrelated = gen_core::Error::Msg("missing dit.safetensors".to_owned());
    assert_eq!(
        annotate_krea_realtime_lora_error(unrelated, &loras).to_string(),
        "missing dit.safetensors"
    );
    // No LoRA selected → untouched even if the text mentions adapters.
    let no_loras = gen_core::Error::Msg("krea_realtime_14b adapters: something".to_owned());
    assert_eq!(
        annotate_krea_realtime_lora_error(no_loras, &[]).to_string(),
        "krea_realtime_14b adapters: something"
    );
    // 🔴 The typed cancellation must survive: the funnel matches on it to report a clean cancel.
    assert!(matches!(
        annotate_krea_realtime_lora_error(gen_core::Error::Canceled, &loras),
        gen_core::Error::Canceled
    ));
}

// ---------------------------------------------------------------------------
// Krea Realtime quant matrix (sc-15258, S20): per-tier resolution + the one-decision quant.
// ---------------------------------------------------------------------------

/// A Krea Realtime `VideoRequest` carrying `advanced` — the tier selector's only input.
#[cfg(target_os = "macos")]
fn krea_tier_request(advanced: Value) -> VideoRequest {
    request(json!({
        "projectId": "p",
        "model": "krea_realtime_14b",
        "mode": "text_to_video",
        "prompt": "p",
        "advanced": advanced,
    }))
}

/// The directory a `LoadSpec`'s weights point at. `WeightsSource` has no `PartialEq`, so the model
/// dir that reached the engine is compared through this rather than `assert_eq!` on the enum.
#[cfg(target_os = "macos")]
fn spec_weights_dir(spec: &LoadSpec) -> PathBuf {
    match &spec.weights {
        WeightsSource::Dir(dir) => dir.clone(),
        WeightsSource::File(file) => panic!("a video load is a Dir source, got the file {file:?}"),
    }
}

/// Write a COMPLETE Krea Realtime tier subdir under `root` — every file in that tier's own
/// `KREA_REALTIME_TIER_FILES` row, including the `bf16/` tier's NESTED seven-shard `transformer/`.
#[cfg(target_os = "macos")]
fn write_complete_krea_tier(root: &Path, tier: &str) {
    let files = krea_realtime_tier_files(tier).expect("a published krea tier");
    for file in files {
        let path = root.join(tier).join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        // Placeholder bytes are enough for the files this fixture only needs to EXIST, but the
        // pinned inference revision PARSES the tier's `config.json` to resolve the provider-owned
        // numeric tier instead of merely checking for it, so that row carries the real
        // quantization block. Every other `.json` row still only needs to exist — but `b"x"` is
        // not JSON, so it gets an empty object: still a placeholder, just a readable one.
        let contents: &[u8] = if file == &"config.json" {
            match tier {
                "q4" => br#"{"quantization":{"bits":4,"group_size":64}}"#,
                "q8" => br#"{"quantization":{"bits":8,"group_size":64}}"#,
                "bf16" => b"{}",
                _ => unreachable!("the tier file table only exposes published tiers"),
            }
        } else if path.extension().is_some_and(|ext| ext == "json") {
            b"{}"
        } else {
            b"x"
        };
        std::fs::write(path, contents).unwrap();
    }
}

/// The worker's hard-coded tier table IS the shipped manifest — same repo, same pinned revision, same
/// exact file paths per tier. The worker resolves a tier by checking those files on disk while the
/// Model Manager downloads whatever `builtin.models.jsonc` declares, so any drift between the two
/// silently produces a tier that installs but never resolves (or resolves while torn).
///
/// This is what closes the loop the sc-8444 layout test opened: that one pins the manifest against the
/// PUBLISHED repo; this one pins the WORKER against the manifest.
///
/// Mutation checks (each verified RED): rename any `bf16/transformer/dit-…` shard in
/// `KREA_REALTIME_BF16_TIER_FILES`; drop `config.json` from the packed row; change one hex digit of
/// `KREA_REALTIME_REVISION`.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_worker_tier_table_matches_the_shipped_manifest() {
    use sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS;
    use sceneworks_core::jsonc::strip_jsonc_comments;

    let raw = BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc present");
    let manifest: Value =
        serde_json::from_str(&strip_jsonc_comments(raw)).expect("builtin models parses as JSON");
    let model = manifest["models"]
        .as_array()
        .expect("models array")
        .iter()
        .find(|model| model["id"].as_str() == Some("krea_realtime_14b"))
        .expect("krea_realtime_14b present in the builtin catalog");

    let downloads = model["downloads"]
        .as_array()
        .expect("krea_realtime_14b declares downloads");
    let mut seen: Vec<&str> = Vec::new();
    for entry in downloads {
        let variant = entry["variant"]
            .as_str()
            .expect("every krea download is a tier variant");
        seen.push(variant);
        assert_eq!(
            entry["repo"].as_str(),
            Some(KREA_REALTIME_REPO),
            "{variant}: the worker fetches from KREA_REALTIME_REPO, so the manifest must install from it"
        );
        assert_eq!(
            entry["revision"].as_str(),
            Some(KREA_REALTIME_REVISION),
            "{variant}: a worker pin that differs from the manifest's would materialize a SECOND \
             snapshot dir beside the installed one"
        );
        let declared: Vec<String> = entry["files"]
            .as_array()
            .expect("explicit file paths")
            .iter()
            .map(|file| file.as_str().expect("a file path").to_owned())
            .collect();
        let expected: Vec<String> = krea_realtime_tier_files(variant)
            .unwrap_or_else(|| panic!("{variant} is declared in the manifest but not in the worker's KREA_REALTIME_TIER_FILES"))
            .iter()
            .map(|file| format!("{variant}/{file}"))
            .collect();
        let (mut declared, mut expected) = (declared, expected);
        declared.sort();
        expected.sort();
        assert_eq!(
            declared, expected,
            "{variant}: the worker's completeness predicate must check exactly the files the \
             manifest installs"
        );
    }
    seen.sort();
    let mut tiers: Vec<&str> = KREA_REALTIME_TIER_FILES
        .iter()
        .map(|(tier, _)| *tier)
        .collect();
    tiers.sort();
    assert_eq!(
        seen, tiers,
        "the worker must know every published tier and no others"
    );

    // The bf16 row is the structurally different one — assert its shape directly so a future edit
    // that "simplifies" it to the flat packed row cannot pass by accident.
    let bf16 = krea_realtime_tier_files("bf16").expect("bf16 is published");
    assert_eq!(
        bf16.iter()
            .filter(|file| file.starts_with("transformer/"))
            .count(),
        7,
        "the bf16 DiT is a 7-shard transformer/ directory, not a flat dit.safetensors"
    );
    assert!(
        !bf16.contains(&"dit.safetensors"),
        "the bf16 tier has no flat DiT"
    );
    assert!(
        krea_realtime_tier_files("q4")
            .expect("q4 is published")
            .contains(&"dit.safetensors"),
        "the packed tiers DO ship a flat single-file DiT"
    );
    assert_eq!(
        krea_realtime_tier_files("q6"),
        None,
        "an unpublished tier must have NO file list — an empty one would read COMPLETE from an \
         empty directory"
    );
}

/// The tier search order comes from the SAME `resolve_mlx_dense_quant` decision that would pick a
/// load-time quant, and — the sc-15258 trap — `bf16` is in EVERY order rather than only the explicit
/// one. The Krea rehost has no flat root to fall back on (unlike SCAIL-2), so dropping `bf16` from the
/// default order is exactly how a deliberately-installed bf16 tier becomes unreachable and gets
/// silently re-quantized to the Q4 default.
///
/// Mutation checks (each verified RED): drop `"bf16"` from the default arm; flip the default arm to
/// `bf16`-first; make the `Some(Q8)` arm fall back to `q8` only.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_tier_order_tracks_the_quant_and_never_drops_bf16() {
    let default = krea_tier_request(json!({}));
    let q4 = krea_tier_request(json!({ "mlxQuantize": 4 }));
    let q8 = krea_tier_request(json!({ "mlxQuantize": 8 }));
    let bf16 = krea_tier_request(json!({ "mlxQuantize": 0 }));

    // The dense-video Q4 default (sc-10750) reaching the VIDEO lane: no explicit pick ⇒ q4-first.
    assert_eq!(krea_realtime_tier_order(&default), &["q4", "q8", "bf16"]);
    assert_eq!(krea_realtime_tier_order(&q4), &["q4", "q8", "bf16"]);
    assert_eq!(krea_realtime_tier_order(&q8), &["q8", "q4", "bf16"]);
    assert_eq!(krea_realtime_tier_order(&bf16), &["bf16", "q8", "q4"]);

    // One decision: the order's head is the tier the shared resolver would have quantized to.
    for (req, head) in [(&default, "q4"), (&q4, "q4"), (&q8, "q8"), (&bf16, "bf16")] {
        assert_eq!(krea_realtime_tier_order(req)[0], head);
    }
    assert_eq!(resolve_mlx_dense_quant(&default), Some(Quant::Q4));
    assert_eq!(resolve_mlx_dense_quant(&q8), Some(Quant::Q8));
    assert_eq!(resolve_mlx_dense_quant(&bf16), None);

    // EVERY order can still reach EVERY published tier — the no-silent-switch precondition.
    for req in [&default, &q4, &q8, &bf16] {
        let order = krea_realtime_tier_order(req);
        for (tier, _) in KREA_REALTIME_TIER_FILES {
            assert!(
                order.contains(tier),
                "{tier} must be reachable from every tier order — the Krea rehost has no flat root \
                 fallback, so an omitted tier is an unloadable install"
            );
        }
    }
}

/// Each tier resolves to its OWN subdir — including the bf16 tier, whose DiT lives one level deeper in
/// a seven-shard `transformer/` dir — and a torn tier is skipped rather than half-loaded.
///
/// Mutation checks (each verified RED): resolve `root` instead of `root.join(tier)`; make
/// `krea_realtime_tier_is_complete` return `true` for an unknown tier; drop the per-tier file lookup so
/// bf16 is checked against the packed row (a bf16 dir would then read INCOMPLETE).
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_tier_subdir_resolves_each_tier_including_the_sharded_bf16() {
    let root_guard = tempfile::Builder::new()
        .prefix("sw_krea_tier_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    let default = krea_tier_request(json!({}));
    let q8_req = krea_tier_request(json!({ "mlxQuantize": 8 }));
    let bf16_req = krea_tier_request(json!({ "mlxQuantize": 0 }));

    // A bare root (the published repo before any tier is installed) resolves nothing.
    assert_eq!(krea_realtime_tier_subdir(root, &default), None);

    // q4 only: every request falls back to it (there is nothing else on disk).
    write_complete_krea_tier(root, "q4");
    assert_eq!(
        krea_realtime_tier_subdir(root, &default),
        Some(("q4", root.join("q4")))
    );
    assert_eq!(
        krea_realtime_tier_subdir(root, &q8_req),
        Some(("q4", root.join("q4")))
    );

    // A torn q8 (config.json only) is skipped — not resolved and then failed inside the loader.
    std::fs::create_dir_all(root.join("q8")).unwrap();
    std::fs::write(root.join("q8").join("config.json"), b"x").unwrap();
    assert!(!krea_realtime_tier_is_complete(root, "q8"));
    assert_eq!(
        krea_realtime_missing_tier_files(root, "q8"),
        vec![
            "q8/dit.safetensors",
            "q8/t5_encoder.safetensors",
            "q8/tokenizer.json",
            "q8/vae.safetensors",
        ],
        "the loud-failure path must NAME what a torn tier is missing"
    );
    assert_eq!(
        krea_realtime_tier_subdir(root, &q8_req),
        Some(("q4", root.join("q4")))
    );

    // Completed q8 wins for an explicit q8 pick; a default job still resolves q4-first.
    write_complete_krea_tier(root, "q8");
    assert_eq!(
        krea_realtime_tier_subdir(root, &q8_req),
        Some(("q8", root.join("q8")))
    );
    assert_eq!(
        krea_realtime_tier_subdir(root, &default),
        Some(("q4", root.join("q4")))
    );

    // bf16: the nested transformer/ layout resolves to the TIER dir (what the engine's
    // `open_transformer_weights` probes), and the shards really are one level below it.
    write_complete_krea_tier(root, "bf16");
    let (name, resolved) = krea_realtime_tier_subdir(root, &bf16_req).expect("bf16 resolves");
    assert_eq!(
        name, "bf16",
        "the resolved tier names ITSELF — the asset records this"
    );
    assert_eq!(resolved, root.join("bf16"));
    assert!(
        resolved
            .join("transformer/dit-00004-of-00007.safetensors")
            .is_file(),
        "the resolved dir must be the tier dir the sharded DiT hangs off"
    );
    assert!(
        !resolved.join("dit.safetensors").exists(),
        "the bf16 tier deliberately has no flat DiT — resolving the tier dir is what makes it loadable"
    );
    // Still q4-first for a default job even with all three installed: the tier order prefers the
    // lean tier, it does not merely take whatever exists.
    assert_eq!(
        krea_realtime_tier_subdir(root, &default),
        Some(("q4", root.join("q4")))
    );

    // Losing ONE of the seven bf16 shards makes the tier incomplete — the sc-13513 "installed but
    // unloadable" class — so an explicit bf16 pick falls through to q8 instead.
    std::fs::remove_file(root.join("bf16/transformer/dit-00004-of-00007.safetensors")).unwrap();
    assert!(!krea_realtime_tier_is_complete(root, "bf16"));
    assert_eq!(
        krea_realtime_missing_tier_files(root, "bf16"),
        vec!["bf16/transformer/dit-00004-of-00007.safetensors"],
        "a torn bf16 must name the exact missing shard, not just report incomplete"
    );
    assert_eq!(
        krea_realtime_tier_subdir(root, &bf16_req),
        Some(("q8", root.join("q8")))
    );

    // An unpublished tier is never complete, even as a real (empty) directory.
    std::fs::create_dir_all(root.join("q6")).unwrap();
    assert!(!krea_realtime_tier_is_complete(root, "q6"));
    assert!(
        !krea_realtime_missing_tier_files(root, "q6").is_empty(),
        "an unpublished tier must report ITSELF missing — an empty vec would read COMPLETE"
    );
}

/// 🔴 The story's trap, end to end: a user who deliberately installed ONLY the **bf16** tier must get
/// bf16 **dense**, never the Q4 default applied to it in memory. The tier dir and the load-time quant
/// come out of ONE decision, so a resolved tier always loads exactly as it sits on disk
/// (`quantize: None`) — `mlxQuantize` picks WHICH tier, never a requant.
///
/// Discriminating rather than "asserts None everywhere": the same default request against a q4 install
/// resolves the q4 dir, and a FLAT snapshot in the same test does get `Some(Q4)` — so a resolver that
/// simply always returned `None`, or always returned the root, fails here.
///
/// Mutation checks (each verified RED): return `resolve_mlx_dense_quant(request)` alongside a resolved
/// tier; drop `"bf16"` from the default tier order (⇒ the bf16-only install falls to the root branch).
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_bf16_install_is_served_dense_not_downgraded_to_q4() {
    let root_guard = tempfile::Builder::new()
        .prefix("sw_krea_bf16_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    // `local_mlx_dir` counts an override dir only when it holds a `config.json`; the tier matrix's
    // own config.json files live inside the tier dirs, so the fixture carries a root marker.
    std::fs::write(root.join("config.json"), "{}").unwrap();
    write_complete_krea_tier(root, "bf16");
    let settings = Settings {
        data_dir: root.join("unused-data-dir"),
        ..offline_settings()
    };
    let default = krea_tier_request(json!({}));

    temp_env_var(
        "SCENEWORKS_MLX_KREA_REALTIME_DIR",
        root.to_str().unwrap(),
        || {
            let load = resolve_krea_realtime_tier_dir_and_quant(&settings, &default)
                .expect("a bf16-only install is loadable");
            assert_eq!(
                load.dir,
                root.join("bf16"),
                "the ONLY installed tier must be the one resolved, even under the Q4 default"
            );
            assert_eq!(
                load.quant, None,
                "a deliberately-installed bf16 tier must load DENSE — quantizing it to Q4 in memory \
                 is the silent creative-tier switch this story exists to prevent"
            );
            assert_eq!(
                load.tier, "bf16",
                "the asset must record the tier that LOADED — a default job's `advanced` says \
                 nothing about bf16, so only this stamp tells the user what actually ran"
            );
            // An explicit bf16 pick agrees, and the route is live (not Stub).
            let explicit = krea_tier_request(json!({ "mlxQuantize": 0 }));
            let explicit_load =
                resolve_krea_realtime_tier_dir_and_quant(&settings, &explicit).unwrap();
            assert_eq!(explicit_load.dir, root.join("bf16"));
            assert_eq!(explicit_load.quant, None);
            assert_eq!(explicit_load.tier, "bf16");
            assert!(krea_realtime_available(&default, &settings));

            // Now install q4 too: the SAME default request moves to q4 — proving the bf16 answer
            // above was the tier order resolving, not a constant.
            write_complete_krea_tier(root, "q4");
            let load = resolve_krea_realtime_tier_dir_and_quant(&settings, &default).unwrap();
            assert_eq!(load.dir, root.join("q4"));
            assert_eq!(
                load.quant, None,
                "a packed tier is never asked to re-quantize"
            );
            assert_eq!(load.tier, "q4");

            // 🔴 The provenance case this stamp exists for: an explicit `mlxQuantize: 8` with only
            // q4/bf16 on disk FALLS BACK — so the asset's own `advanced` would claim 8 while the
            // clip rendered at q4. The stamp must contradict the request, not echo it.
            let asked_q8 = krea_tier_request(json!({ "mlxQuantize": 8 }));
            let fell_back = resolve_krea_realtime_tier_dir_and_quant(&settings, &asked_q8).unwrap();
            assert_eq!(fell_back.tier, "q4", "q8 was asked for; q4 is what loaded");
            let raw = krea_realtime_raw_settings(
                &asked_q8,
                fell_back.tier,
                &KreaRealtimeLoraCoverage::default(),
            );
            assert!(
                raw.get("kreaRealtimeLoraPartial").is_none(),
                "no LoRA was dropped, so the partial-application key must be ABSENT — the sidecar \
                 of an ordinary render is unchanged by sc-15017"
            );
            assert_eq!(
                raw.get("kreaRealtimeTier").and_then(Value::as_str),
                Some("q4"),
                "the sidecar must name the tier that ran, not the one requested"
            );
            assert_eq!(
                raw.get("mlxQuantize").and_then(Value::as_i64),
                Some(8),
                "the request's own knob is still recorded verbatim — the tier stamp is what \
                 disambiguates it, so both must be present and DIFFERENT here"
            );
        },
    );
}

/// A FLAT snapshot (a local convert / env override with the DiT at its root — the only layout that has
/// no tier to speak for it) keeps the load-time quant path, and its default is **Q4**: sc-10750's
/// dense-video convention, which reaches the video lane through `resolve_mlx_dense_quant` here.
///
/// This is the assertion that discriminates against the shipped behaviour before this story: the arm
/// hard-coded `quant: None`, so a default job loaded a ~28 GB dense DiT. The end-to-end leg drives the
/// real generate path and reads the `LoadSpec` that reached the engine, not just the resolver.
///
/// Mutation checks (each verified RED): restore `quant: None` in `generate_krea_realtime_using`; make
/// the flat branch return `None` instead of `resolve_mlx_dense_quant(request)`.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_flat_snapshot_takes_the_q4_dense_video_default() {
    let flat_guard = krea_fake_model_dir("flatquant");
    let flat = flat_guard.path();
    let settings = Settings {
        data_dir: flat.join("unused-data-dir"),
        ..offline_settings()
    };

    let probe = ArmProbe::default();
    let loader = probe.loader();
    let job = krea_job_snapshot();
    let req = request(json!({
        "projectId": "p",
        "model": "krea_realtime_14b",
        "mode": "text_to_video",
        "prompt": "p",
        "duration": 2.0,
        "fps": 24
    }));

    let loaded_tier = temp_env_var(
        "SCENEWORKS_MLX_KREA_REALTIME_DIR",
        flat.to_str().unwrap(),
        || {
            // The resolver's own answers, across the whole `mlxQuantize` axis.
            for (advanced, expected) in [
                (json!({}), Some(Quant::Q4)),
                (json!({ "mlxQuantize": 4 }), Some(Quant::Q4)),
                (json!({ "mlxQuantize": 8 }), Some(Quant::Q8)),
                (json!({ "mlxQuantize": 0 }), None),
            ] {
                let load = resolve_krea_realtime_tier_dir_and_quant(
                    &settings,
                    &krea_tier_request(advanced.clone()),
                )
                .expect("a flat snapshot is loadable");
                assert_eq!(load.dir, flat, "a flat snapshot loads from its own root");
                assert_eq!(
                    load.quant, expected,
                    "flat snapshot with advanced {advanced}: the load-time quant must follow \
                     mlxQuantize, defaulting to Q4"
                );
                // A flat snapshot has no tier dir to name itself, so the stamp comes from the
                // quant that will pack it — the `mochiTier` mapping.
                assert_eq!(
                    load.tier,
                    match expected {
                        Some(Quant::Q4) => "q4",
                        Some(Quant::Q8) => "q8",
                        _ => "bf16",
                    },
                    "flat snapshot with advanced {advanced}: the recorded tier must be the \
                     precision the DiT actually runs at"
                );
            }

            // …and what actually reaches the engine for a DEFAULT job.
            let (_, raw_settings) = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime builds")
                .block_on(generate_krea_realtime_using(
                    &ApiClient::new(&settings),
                    &settings,
                    &job,
                    &req,
                    flat,
                    "krea_realtime_14b",
                    "mlx",
                    loader,
                ))
                .expect("krea t2v generation runs through the funnel against the probe");
            raw_settings
                .get("kreaRealtimeTier")
                .and_then(Value::as_str)
                .map(str::to_owned)
        },
    );
    assert_eq!(
        loaded_tier.as_deref(),
        Some("q4"),
        "the arm must stamp the tier it loaded on the asset it returns"
    );

    let seen = probe.spec.lock().unwrap();
    let spec = seen.as_ref().expect("the arm loaded an engine");
    assert_eq!(
        spec.quantize,
        Some(Quant::Q4),
        "a default krea job must reach the engine at Q4 — the shipped arm hard-coded `quant: None`, \
         so a default job loaded the dense ~28 GB DiT"
    );
    assert_eq!(spec_weights_dir(spec), flat);

    drop(seen);
}

/// A resolved TIER reaches the engine as the tier DIR with `quantize: None` — the loadability half of
/// the release gate. Before this story the arm handed the engine the snapshot ROOT, where
/// `t2v::open_transformer_weights` finds neither `dit.safetensors` nor `transformer/`, so nothing Krea
/// shipped could load at all.
///
/// Mutation check (verified RED): hand `resolve_krea_realtime_model_dir(settings)?` to `VideoGenInput`
/// instead of the tier-resolved dir.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_hands_the_engine_the_installed_tier_dir_not_the_snapshot_root() {
    let root_guard = tempfile::Builder::new()
        .prefix("sw_krea_arm_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    std::fs::write(root.join("config.json"), "{}").unwrap();
    write_complete_krea_tier(root, "q4");
    let settings = Settings {
        data_dir: root.join("unused-data-dir"),
        ..offline_settings()
    };
    let probe = ArmProbe::default();
    let loader = probe.loader();
    let job = krea_job_snapshot();
    let req = request(json!({
        "projectId": "p",
        "model": "krea_realtime_14b",
        "mode": "text_to_video",
        "prompt": "p",
        "duration": 2.0,
        "fps": 24
    }));

    temp_env_var(
        "SCENEWORKS_MLX_KREA_REALTIME_DIR",
        root.to_str().unwrap(),
        || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime builds")
                .block_on(generate_krea_realtime_using(
                    &ApiClient::new(&settings),
                    &settings,
                    &job,
                    &req,
                    root,
                    "krea_realtime_14b",
                    "mlx",
                    loader,
                ))
                .expect("krea t2v generation runs through the funnel against the probe");
        },
    );

    let seen = probe.spec.lock().unwrap();
    let spec = seen.as_ref().expect("the arm loaded an engine");
    assert_eq!(
        spec_weights_dir(spec),
        root.join("q4"),
        "the engine must be handed the installed TIER dir — every published Krea file lives under a \
         q4/ / q8/ / bf16/ prefix, so the snapshot root holds no weights at all"
    );
    assert_eq!(
        spec.quantize, None,
        "a pre-packed tier loads exactly as it sits on disk"
    );

    drop(seen);
}

/// A tier-matrix root with NO complete tier fails loudly and actionably — it must never fall back to
/// handing the engine the root, which holds no weights and would surface as an opaque loader error.
/// The route degrades to `Stub`, whose fail-loud gate then reports it.
///
/// Mutation check (verified RED): add a `_ => Ok((root, resolve_mlx_dense_quant(request)))` fallback
/// to `resolve_krea_realtime_tier_dir_and_quant`.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_torn_install_fails_loudly_instead_of_resolving_the_root() {
    let root_guard = tempfile::Builder::new()
        .prefix("sw_krea_torn_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    // The published repo root: a card + tier dirs, no weights of its own. `config.json` is the
    // `local_mlx_dir` marker so the ROOT resolves — the point is that resolving the root is not
    // enough, which is exactly the bug this story fixes.
    std::fs::write(root.join("config.json"), "{}").unwrap();
    std::fs::write(root.join("README.md"), "# card").unwrap();
    // A torn q4: everything but the DiT.
    std::fs::create_dir_all(root.join("q4")).unwrap();
    for file in ["config.json", "t5_encoder.safetensors", "tokenizer.json"] {
        std::fs::write(root.join("q4").join(file), b"x").unwrap();
    }
    let settings = Settings {
        data_dir: root.join("unused-data-dir"),
        ..offline_settings()
    };
    let req = krea_tier_request(json!({}));

    temp_env_var(
        "SCENEWORKS_MLX_KREA_REALTIME_DIR",
        root.to_str().unwrap(),
        || {
            // The root itself DOES resolve — so a test that only checked `resolve_..._model_dir`
            // would be green here. That is the false green this story was filed against.
            assert!(resolve_krea_realtime_model_dir(&settings).is_ok());

            let err = resolve_krea_realtime_tier_dir_and_quant(&settings, &req)
                .expect_err("a torn install must not resolve");
            let WorkerError::InvalidPayload(message) = err else {
                panic!("expected an actionable InvalidPayload");
            };
            assert!(
                message.contains("krea_realtime_14b")
                    && message.contains("q4")
                    && message.contains("bf16")
                    && message.contains("Model Manager"),
                "the error must name the model, the tiers, and what to do: {message}"
            );
            assert!(!krea_realtime_available(&req, &settings));
            assert_eq!(resolve_video_route(&req, &settings), VideoRoute::Stub);
            assert!(ensure_video_engine_weights(&req, &settings).is_err());

            // Completing the tier flips every one of those.
            write_complete_krea_tier(root, "q4");
            let load = resolve_krea_realtime_tier_dir_and_quant(&settings, &req).unwrap();
            assert_eq!(load.dir, root.join("q4"));
            assert_eq!(load.quant, None);
            assert_eq!(load.tier, "q4");
            assert!(krea_realtime_available(&req, &settings));
        },
    );
}

/// The tier matrix installed the way users actually get it — the pinned HF snapshot under the data
/// dir, with no env override in play. Pins that `resolve_krea_realtime_model_dir`'s HF branch feeds the
/// tier descent (the production path), not just the override branch the other tests exercise.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_resolves_the_tier_from_a_downloaded_hf_snapshot() {
    let hub_guard = tempfile::Builder::new()
        .prefix("sw_krea_hub_")
        .tempdir()
        .expect("temp dir");
    let hub = hub_guard.path();
    let repo_dir = hub.join(format!(
        "models--{}",
        sceneworks_core::hf_home::safe_repo_dir_name(KREA_REALTIME_REPO)
            .expect("the krea repo slug")
    ));
    let snapshot = repo_dir.join("snapshots").join(KREA_REALTIME_REVISION);
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::write(snapshot.join("README.md"), "# card").unwrap();
    write_complete_krea_tier(&snapshot, "q8");
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::write(repo_dir.join("refs").join("main"), KREA_REALTIME_REVISION).unwrap();

    let settings = Settings {
        data_dir: hub.join("data"),
        ..offline_settings()
    };
    // The HF cache dir is its own axis: a pinned `data_dir` alone does NOT make it hermetic.
    temp_env_vars(
        &[
            ("SCENEWORKS_MLX_KREA_REALTIME_DIR", ""),
            ("HF_HUB_CACHE", hub.to_str().unwrap()),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", ""),
        ],
        || {
            // Only q8 is installed, so even a DEFAULT (q4-first) job resolves it — and dense-loads
            // nothing: it is served as the packed tier it is.
            let load =
                resolve_krea_realtime_tier_dir_and_quant(&settings, &krea_tier_request(json!({})))
                    .expect("the downloaded q8 tier resolves");
            assert_eq!(load.dir, snapshot.join("q8"));
            assert_eq!(load.quant, None);
            assert_eq!(load.tier, "q8");
            // The ROOT resolves too — which is precisely why resolving it was never enough.
            assert_eq!(
                resolve_krea_realtime_model_dir(&settings).unwrap(),
                snapshot
            );
        },
    );
}

/// The on-demand tier fetch is gated on the request's tier toggle — the krea twin of
/// `mochi_on_demand_tier_fetch_is_gated_on_the_toggle`, and it matters more here: krea's opt-in tiers
/// are 27 GB (q8) and 40 GB (bf16), so a default job that wanted one would drag an enormous
/// unrequested download into every generation.
///
/// This tests the decision DIRECTLY. Both end-to-end tests only ever reach
/// `ensure_krea_realtime_tier_present`'s default arm — and their fixtures point `data_dir` at a
/// non-existent dir, so `huggingface_snapshot_dir` returns `None` and the function exits before the
/// tier mapping is even consulted. A mutation making a DEFAULT job want q8/bf16, or dropping the
/// `{tier}/` prefix from the fetched paths, would stay GREEN through them.
///
/// Mutation checks (each verified RED): make the `_` arm return `Some("q8")`; swap the `None`/`Q8`
/// arms; drop the `{tier}/` prefix in `krea_realtime_tier_fetch_files`.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_on_demand_tier_fetch_is_gated_on_the_toggle() {
    // Default ⇒ nothing to fetch: q4 ships with the base install.
    assert_eq!(
        krea_realtime_on_demand_tier(&krea_tier_request(json!({}))),
        None
    );
    // An explicit q4 pick is still the base install.
    assert_eq!(
        krea_realtime_on_demand_tier(&krea_tier_request(json!({ "mlxQuantize": 4 }))),
        None
    );
    // q8 toggle ⇒ q8 ONLY (never bf16 too — that would drag 40 GB on a 27 GB request).
    assert_eq!(
        krea_realtime_on_demand_tier(&krea_tier_request(json!({ "mlxQuantize": 8 }))),
        Some("q8")
    );
    // bf16 toggle ⇒ bf16 only.
    assert_eq!(
        krea_realtime_on_demand_tier(&krea_tier_request(json!({ "mlxQuantize": 0 }))),
        Some("bf16")
    );
    // A numeric STRING is the same toggle (the shared resolver parses both forms).
    assert_eq!(
        krea_realtime_on_demand_tier(&krea_tier_request(json!({ "mlxQuantize": "8" }))),
        Some("q8")
    );

    // The fetched paths are the tier's EXPLICIT file list, each prefixed with `<tier>/` — the same
    // paths the manifest declares, not a `<tier>/*` glob.
    assert_eq!(
        krea_realtime_tier_fetch_files("q8").expect("q8 is published"),
        vec![
            "q8/config.json",
            "q8/dit.safetensors",
            "q8/t5_encoder.safetensors",
            "q8/tokenizer.json",
            "q8/vae.safetensors",
        ]
    );
    // bf16 fetches its NESTED shards, individually — the packed row would miss the transformer/ dir
    // entirely, leaving an "installed" tier with no DiT.
    let bf16 = krea_realtime_tier_fetch_files("bf16").expect("bf16 is published");
    assert_eq!(bf16.len(), 11);
    assert!(bf16.contains(&"bf16/transformer/dit-00007-of-00007.safetensors".to_owned()));
    assert!(
        bf16.iter().all(|file| file.starts_with("bf16/")),
        "every fetched path must be tier-prefixed, or the fetch pulls the wrong files: {bf16:?}"
    );
    assert_eq!(krea_realtime_tier_fetch_files("q6"), None);
}

/// 🔴 The guarantee the on-demand fetch's own doc makes, exercised against a stub hub whose `q8/` tier
/// is MISSING its DiT — the "published but torn remotely" case.
///
/// This is the hole the fetch would otherwise have. `ensure_hf_files_cached` does NOT run the sc-12283
/// `unmatched_patterns` per-pattern hard-fail (that lives in `model_jobs::run_model_download_job`), so
/// a declared path matching nothing remotely is silently a no-op: the other four q8 files land, the
/// tier reads INCOMPLETE, and `krea_realtime_tier_subdir` quietly serves q4 instead — the exact silent
/// tier downgrade this lane exists to prevent, arriving through the back door. So the fetch verifies on
/// disk afterwards and fails loud, NAMING the missing file.
///
/// The stub serves the HF tree + file bytes AND the worker's own progress endpoint, so the whole fetch
/// path runs for real (resolve → download → verify) rather than being mocked out at the seam.
///
/// Mutation checks (each verified RED): delete the post-fetch verification block; make it `warn!`
/// instead of returning `Err`; have it check the request's tier instead of the fetched one.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_fetch_of_a_remotely_torn_tier_fails_loudly_instead_of_downgrading() {
    use axum::body::Body;
    use axum::http::{Response, StatusCode};
    use axum::Router;

    let hub_guard = tempfile::Builder::new()
        .prefix("sw_krea_fetch_")
        .tempdir()
        .expect("temp dir");
    let hub = hub_guard.path();
    let repo_dir = hub.join(format!(
        "models--{}",
        sceneworks_core::hf_home::safe_repo_dir_name(KREA_REALTIME_REPO)
            .expect("the krea repo slug")
    ));
    let snapshot = repo_dir.join("snapshots").join(KREA_REALTIME_REVISION);
    // The repo IS downloaded (so `huggingface_snapshot_dir` resolves and the fetch is attempted) but
    // holds only the default q4 tier — a q8 job must fetch q8.
    std::fs::create_dir_all(&snapshot).unwrap();
    write_complete_krea_tier(&snapshot, "q4");
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::write(repo_dir.join("refs").join("main"), KREA_REALTIME_REVISION).unwrap();

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");

    // A stub hub whose q8 tier is missing `dit.safetensors` — every other declared file resolves.
    let served: Vec<String> = krea_realtime_tier_fetch_files("q8")
        .expect("q8 is published")
        .into_iter()
        .filter(|file| file != "q8/dit.safetensors")
        .collect();
    let job_json = serde_json::to_string(&krea_job_snapshot()).expect("job snapshot serializes");
    let address = runtime.block_on(async move {
        let app = Router::new().fallback(move |uri: axum::http::Uri| {
            let served = served.clone();
            let job_json = job_json.clone();
            async move {
                let path = uri.path().to_owned();
                if path.contains("/tree/") {
                    let entries: Vec<Value> = served
                        .iter()
                        .map(|file| json!({ "type": "file", "path": file, "size": 4 }))
                        .collect();
                    return Response::builder()
                        .header("content-type", "application/json")
                        .body(Body::from(
                            serde_json::to_string(&entries).expect("tree serializes"),
                        ))
                        .expect("response");
                }
                if path.ends_with("/progress") {
                    return Response::builder()
                        .header("content-type", "application/json")
                        .body(Body::from(job_json))
                        .expect("response");
                }
                if path.contains("/resolve/") {
                    return Response::builder()
                        .header("content-length", "4")
                        .body(Body::from(b"xxxx".to_vec()))
                        .expect("response");
                }
                Response::builder()
                    .status(StatusCode::NOT_FOUND)
                    .body(Body::empty())
                    .expect("response")
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let address = listener.local_addr().expect("address");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        address
    });
    let base = format!("http://{address}");

    let settings = Settings {
        data_dir: hub.join("data"),
        api_url: base.clone(),
        huggingface_base_url: base,
        ..offline_settings()
    };
    let job = krea_job_snapshot();
    let q8_req = krea_tier_request(json!({ "mlxQuantize": 8 }));

    let error = temp_env_vars(
        &[
            ("SCENEWORKS_MLX_KREA_REALTIME_DIR", ""),
            ("HF_HUB_CACHE", hub.to_str().unwrap()),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", ""),
        ],
        || {
            runtime.block_on(ensure_krea_realtime_tier_present(
                &ApiClient::new(&settings),
                &settings,
                &job,
                &q8_req,
            ))
        },
    )
    .expect_err("a remotely-torn tier must not be accepted");

    let WorkerError::InvalidPayload(message) = error else {
        panic!("expected an actionable InvalidPayload, got {error:?}");
    };
    assert!(
        message.contains("q8/dit.safetensors"),
        "the failure must NAME the file that never arrived: {message}"
    );
    assert!(
        message.contains("q8"),
        "the failure must name the tier the user picked: {message}"
    );
    // The other four q8 files DID land — proving the fetch really ran and it is the verification,
    // not a transport error, that refused the job.
    for file in ["config.json", "tokenizer.json", "vae.safetensors"] {
        assert!(
            snapshot.join("q8").join(file).is_file(),
            "the fetch should have downloaded q8/{file}"
        );
    }
}

/// The Krea tier repo must pin an exact commit (not the mutable `main`) so an upstream re-push can't
/// swap a checkpoint the on-demand fetch loads (mirrors the Wan / SCAIL-2 pins), and
/// `krea_realtime_tier_repo` routes only the krea id to it.
#[cfg(target_os = "macos")]
#[test]
fn krea_realtime_tier_revision_is_a_pinned_commit_not_main() {
    assert_ne!(
        KREA_REALTIME_REVISION, "main",
        "the Krea tier repo must pin a fixed revision before release"
    );
    assert_eq!(
        KREA_REALTIME_REVISION.len(),
        40,
        "a pinned HF revision is a 40-char commit sha"
    );
    assert!(
        KREA_REALTIME_REVISION
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "the pinned Krea revision must be lowercase hex"
    );
    assert_eq!(
        krea_realtime_tier_repo("krea_realtime_14b"),
        Some((KREA_REALTIME_REPO, KREA_REALTIME_REVISION))
    );
    for other in ["scail2_14b", "wan_2_2", "bernini", "krea_2_turbo"] {
        assert_eq!(
            krea_realtime_tier_repo(other),
            None,
            "{other} must not route to the Krea Realtime tier repo"
        );
    }
}

/// The on-demand tier fetches are gated on the request's tier toggle — the "fetched on demand if
/// toggled but not downloaded" AC. Pins that a default (q4) job asks for NEITHER extra tier, so
/// no job accidentally pulls the ~13 GB q8 / ~20 GB bf16.
#[cfg(native_lane)]
#[test]
fn mochi_on_demand_tier_fetch_is_gated_on_the_toggle() {
    // Default ⇒ neither on-demand tier is wanted.
    assert!(!mochi_wants_q8(&mochi_request(json!({}))));
    assert!(!mochi_wants_bf16(&mochi_request(json!({}))));
    // q8 toggle ⇒ q8 only.
    assert!(mochi_wants_q8(&mochi_request(json!({ "mlxQuantize": 8 }))));
    assert!(!mochi_wants_bf16(&mochi_request(
        json!({ "mlxQuantize": 8 })
    )));
    // bf16 toggle ⇒ bf16 only (the two must be mutually exclusive, or a bf16 job would also drag
    // the q8 tier down).
    assert!(mochi_wants_bf16(&mochi_request(
        json!({ "mlxQuantize": 0 })
    )));
    assert!(!mochi_wants_q8(&mochi_request(json!({ "mlxQuantize": 0 }))));
    // An explicit q4 pick pulls nothing extra.
    assert!(!mochi_wants_q8(&mochi_request(json!({ "mlxQuantize": 4 }))));
    assert!(!mochi_wants_bf16(&mochi_request(
        json!({ "mlxQuantize": 4 })
    )));
}

/// The pinned revision must be a full 40-char commit, not a mutable branch: the repo is a
/// hard-coded const, so `main` would let an upstream re-push swap a checkpoint we load.
#[cfg(native_lane)]
#[test]
fn mochi_repo_revision_is_pinned_to_a_commit() {
    assert_eq!(MOCHI_REPO, "SceneWorks/mochi-1-mlx");
    assert_eq!(MOCHI_REVISION.len(), 40, "a full commit sha, not a branch");
    assert!(MOCHI_REVISION.chars().all(|c| c.is_ascii_hexdigit()));
    // The revision B1's manifest sizes were read from.
    assert!(MOCHI_REVISION.starts_with("90a87786"));
}

/// The MLX asset record names the tier that was actually LOADED, so provenance can't drift from
/// the tier the resolver picked when a requested tier isn't installed.
#[cfg(target_os = "macos")]
#[test]
fn mochi_raw_settings_record_the_loaded_tier() {
    let req = mochi_request(json!({ "mlxQuantize": 8 }));
    // Requested q8 but q4 was what resolved ⇒ the record says q4, not q8.
    let raw = mochi_raw_settings(&req, Some(Quant::Q4));
    assert_eq!(raw["mochiTier"], json!("q4"));
    assert_eq!(raw["realModelInference"], json!(true));
    assert_eq!(raw["model"], json!("mochi_1"));
    // No frameCount: the builder records the dispatched KNOBS; the clip's length is stamped from
    // the encoded frames at the funnel (sc-12371, `record_frame_count`).
    assert!(raw.get("frameCount").is_none());
    assert_eq!(
        mochi_raw_settings(&req, Some(Quant::Q8))["mochiTier"],
        json!("q8")
    );
    assert_eq!(mochi_raw_settings(&req, None)["mochiTier"], json!("bf16"));
}

// The env seam is crate-wide (`crate::test_env`), not per-module: this binary runs every
// module's tests in ONE process, so a lock private to `video_jobs` serializes nothing against
// the `image_jobs` / `training_jobs` tests that write the same vars (sc-12380).
//
// Gated to match the consumers exactly. The parity lane builds this crate with NEITHER backend
// and runs `clippy -D warnings` over the test target, so an import held under a wider cfg than
// its users is an `unused_imports` error there rather than a warning.
// `offline_settings` is the one way to build a `Settings` for a test whose path could reach a
// download: it pins every network field unroutable, so no call site has to remember that
// `huggingface_base_url` (not `api_url`) is what a tier fetch dials. See its doc comment.
// Its consumers include the candle Mochi twins, so it rides the same `any(macos, candle)` gate
// as the helpers above rather than the macOS-only one below.
#[cfg(native_lane)]
use crate::test_env::{offline_settings, temp_env_var, temp_env_vars};

// The macOS-gated adapter fixtures (wan Lightning + ltx distill) pin a var for a whole test body —
// see the cfg note above.
#[cfg(target_os = "macos")]
use crate::test_env::EnvVars;

/// sc-10418: the resolved video quant maps to the same normalized tier labels the
/// image lane uses, so the Stats charts group video + image runs on one axis.
#[cfg(native_lane)]
#[test]
fn video_quant_label_maps_tiers() {
    assert_eq!(
        video_quant_label(Some(Quant::Q8)),
        (Some("q8".to_owned()), Some(8))
    );
    assert_eq!(
        video_quant_label(Some(Quant::Q4)),
        (Some("q4".to_owned()), Some(4))
    );
    assert_eq!(video_quant_label(None), (Some("bf16".to_owned()), None));
}

/// sc-11042 / epic 11037 SC#5 — **the NVFP4 aliasing guard**.
///
/// `Quant::Nvfp4::bits()` returns **4** (E2M1 elements are 4-bit), so the previous
/// `format!("q{bits}")` implementation stamped an NVFP4 video render as `"q4"` + bits 4 — reporting
/// the int4-affine tier the user did NOT pick. The compiler cannot catch that class of bug (reading
/// `.bits()` raises no E0004 on a new variant), so it is pinned here instead.
///
/// The `bits()`-is-4 assertion is deliberate: it documents WHY the label must be matched from the
/// variant, and fails loudly if a future contract change makes the old bits-derived form look safe
/// again.
#[cfg(native_lane)]
#[test]
fn video_quant_label_never_aliases_nvfp4_to_q4() {
    let (label, bits) = video_quant_label(Some(Quant::Nvfp4));
    // The label names the tier the user actually picked — NOT "q4".
    assert_eq!(label, Some("nvfp4".to_owned()));
    assert_ne!(
        label,
        Some("q4".to_owned()),
        "NVFP4 must never be stamped as the q4 tier (epic 11037 SC#5)"
    );
    // No integer bit-width is honest for NVFP4 (~4.5 EFFECTIVE bits/weight), so `quant_bits` stays
    // empty rather than repeating the q4 aliasing in the numeric column.
    assert_eq!(bits, None);
    // The trap this guards: the element width really is 4, which is exactly why a bits-derived
    // label silently aliased onto q4.
    assert_eq!(Quant::Nvfp4.bits(), 4);
    assert_eq!(Quant::Q4.bits(), 4);
    // And the q4 tier still reports itself truthfully — NVFP4 took nothing away from it.
    assert_eq!(
        video_quant_label(Some(Quant::Q4)),
        (Some("q4".to_owned()), Some(4))
    );
}

/// sc-10418 (mirrors the S4 image `image_settings_metrics` tests): the video
/// settings builder folds the resolved effective settings onto the phase-timing
/// block WITHOUT clobbering the timings, records one output (sc-10426), and carries
/// quant / sampler / scheduler / guidance / dims / seed through.
#[cfg(native_lane)]
#[test]
fn build_video_metrics_folds_settings_onto_timing() {
    let timing = GenerationMetrics {
        load_ms: Some(3000),
        sample_ms: Some(12000),
        decode_ms: Some(2000),
        ..Default::default()
    };
    let settings = VideoSettingsSnapshot {
        quant: Some(Quant::Q4),
        sampler: Some("euler".to_owned()),
        scheduler: Some("karras".to_owned()),
        scheduler_shift: Some(3.0),
        guidance: Some(5.0),
        width: 832,
        height: 480,
        seed: 1234,
    };
    let metrics = build_video_metrics(
        timing,
        &settings,
        Some("wan2_2_t2v_14b".to_owned()),
        Some(4),
    );
    // Phase timings survive the fold.
    assert_eq!(metrics.load_ms, Some(3000));
    assert_eq!(metrics.sample_ms, Some(12000));
    assert_eq!(metrics.decode_ms, Some(2000));
    // Effective settings folded in.
    assert_eq!(metrics.model.as_deref(), Some("wan2_2_t2v_14b"));
    assert_eq!(metrics.quant_label.as_deref(), Some("q4"));
    assert_eq!(metrics.quant_bits, Some(4));
    assert_eq!(metrics.sampler.as_deref(), Some("euler"));
    assert_eq!(metrics.scheduler.as_deref(), Some("karras"));
    assert_eq!(
        metrics.scheduler_shift.as_ref().and_then(|n| n.as_f64()),
        Some(3.0)
    );
    assert_eq!(metrics.steps, Some(4));
    assert_eq!(metrics.image_count, Some(1));
    assert_eq!(
        metrics.guidance_scale.as_ref().and_then(|n| n.as_f64()),
        Some(5.0)
    );
    assert_eq!(metrics.guidance_method.as_deref(), Some("cfg"));
    assert_eq!(metrics.width, Some(832));
    assert_eq!(metrics.height, Some(480));
    assert_eq!(metrics.seed, Some(1234));
}

/// sc-10418: a default-settings video run (no user sampler/scheduler override,
/// engine-default guidance) still reports non-blank sampler/scheduler so the charts
/// have a group, but leaves guidance / scheduler-shift `None` — an honest "engine
/// default, not captured" rather than a fabricated value.
#[cfg(native_lane)]
#[test]
fn build_video_metrics_defaults_when_unset() {
    let settings = VideoSettingsSnapshot {
        quant: None,
        sampler: None,
        scheduler: None,
        scheduler_shift: None,
        guidance: None,
        width: 1280,
        height: 720,
        seed: 7,
    };
    let metrics = build_video_metrics(GenerationMetrics::default(), &settings, None, None);
    assert_eq!(metrics.quant_label.as_deref(), Some("bf16"));
    assert_eq!(metrics.quant_bits, None);
    assert_eq!(metrics.sampler.as_deref(), Some("default"));
    assert_eq!(metrics.scheduler.as_deref(), Some("default"));
    assert!(metrics.scheduler_shift.is_none());
    assert!(metrics.guidance_scale.is_none());
    assert_eq!(metrics.image_count, Some(1));
    assert_eq!(metrics.width, Some(1280));
    assert_eq!(metrics.height, Some(720));
}

/// sc-17632 (epic 17625) — the video lane no longer owns a SeedVR2 pin, a checkpoint destination or
/// a download.
///
/// This REPLACES `seedvr2_video_revision_is_pinned_commit_not_main` +
/// `seedvr2_video_revision_matches_image_lane`, which held two verbatim copies of the same
/// repo/revision together. Deleting one copy makes that drift impossible by construction, which is
/// strictly stronger than asserting the copies agree — the format check still runs once, on the
/// surviving const, in `upscale_jobs::tests::seedvr2_revision_is_pinned_commit_not_main`.
///
/// What CAN still regress is someone re-introducing the duplicate (that is exactly how the two
/// destinations appeared in the first place), so gate on that: this module must name neither the
/// mirror nor the pinned sha, and must reach the checkpoint through the shared image-lane resolver.
#[cfg(native_lane)]
#[test]
fn seedvr2_video_lane_has_no_private_checkpoint_pin() {
    const SOURCE: &str = include_str!("seedvr2.rs");
    assert!(
        !SOURCE.contains(crate::upscale_jobs::SEEDVR2_REPO),
        "the video lane must not name the SeedVR2 mirror itself — `upscale_jobs::SEEDVR2_REPO` is \
         the single source of truth (sc-17632)"
    );
    assert!(
        !SOURCE.contains(crate::upscale_jobs::SEEDVR2_REVISION),
        "the video lane must not carry its own copy of the pinned SeedVR2 revision (sc-17632)"
    );
    assert!(
        SOURCE.contains("upscale_jobs::require_seedvr2_checkpoint_dir"),
        "the video lane must resolve its checkpoint through the shared cache-only resolver, not a \
         private one (sc-17632)"
    );
}

/// sc-11168 / F-007 (completes the sc-9879 rollout on the video lanes): both the MLX
/// MLX and Candle A14B Lightning self-heal fetches share `ensure_wan_lightning_present` and pull the
/// FIXED `lightx2v/Wan2.2-Lightning` distill pair from the SHARED
/// `WAN_LIGHTNING_REVISION` const, so it must pin an exact commit rather than the mutable `main`
/// branch — an upstream re-push would otherwise silently swap the high/low distill weights we load.
/// Lock the pin to a real 40-hex lowercase commit id (mirrors the SeedVR2 format test above).
#[cfg(native_lane)]
#[test]
fn wan_lightning_revision_is_pinned_commit_not_main() {
    assert_ne!(
        WAN_LIGHTNING_REVISION, "main",
        "Wan Lightning distill pair must pin a fixed revision"
    );
    assert_eq!(
        WAN_LIGHTNING_REVISION.len(),
        40,
        "a pinned HF revision is a 40-char commit sha"
    );
    assert!(
        WAN_LIGHTNING_REVISION
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "the pinned revision must be lowercase hex"
    );
}

#[cfg(native_lane)]
#[test]
fn wan_lightning_subdir_is_canonical_for_fetch_and_resolution() {
    assert_eq!(
        wan_lightning_subdir("wan2_2_t2v_14b"),
        Some("Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1")
    );
    assert_eq!(
        wan_lightning_subdir("wan2_2_i2v_14b"),
        Some("Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1")
    );
    assert_eq!(wan_lightning_subdir("wan2_2_ti2v_5b"), None);
    assert_eq!(wan_lightning_subdir("bernini"), None);
}

/// sc-9879 (F-077 follow-up): `ensure_ltx_q8_present` pulls `q8/*` from the FIXED SceneWorks LTX-2.3
/// bundle const (non-overridable here), so it must pin an exact commit rather than the mutable `main`
/// branch — an upstream re-push would otherwise silently swap the Q8 checkpoint we load. Lock the pin
/// to a real 40-hex lowercase commit id (mirrors the SeedVR2 format test above).
#[cfg(target_os = "macos")]
#[test]
fn ltx_bundle_revision_is_pinned_commit_not_main() {
    assert_eq!(
        LTX_BUNDLE_REVISION, "01df27d308466533aa09d251e3aebdcc627d07eb",
        "the LTX pin must name the first revision that contains bf16/ (sc-18853)"
    );
    assert_ne!(
        LTX_BUNDLE_REVISION, "main",
        "LTX q8 bundle must pin a fixed revision"
    );
    assert_eq!(
        LTX_BUNDLE_REVISION.len(),
        40,
        "a pinned HF revision is a 40-char commit sha"
    );
    assert!(
        LTX_BUNDLE_REVISION
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "the pinned revision must be lowercase hex"
    );
}

/// The Models-screen install and generation-time tier fetch are two entry points into the same
/// bundle. Every LTX row must therefore use the worker pin, and the bf16 row must request the
/// directory that exists at that pin (sc-18853).
#[cfg(target_os = "macos")]
#[test]
fn ltx_bundle_manifest_rows_match_the_worker_pin() {
    use sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS;
    use sceneworks_core::jsonc::strip_jsonc_comments;

    let raw = BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc present");
    let manifest: Value =
        serde_json::from_str(&strip_jsonc_comments(raw)).expect("builtin models parses as JSON");
    let model = manifest["models"]
        .as_array()
        .expect("models array")
        .iter()
        .find(|model| model["id"].as_str() == Some("ltx_2_3"))
        .expect("ltx_2_3 present in the builtin catalog");
    let downloads = model["downloads"]
        .as_array()
        .expect("ltx_2_3 declares downloads");

    assert_eq!(downloads.len(), 4, "gemma plus q4/q8/bf16 rows");
    for download in downloads {
        assert_eq!(download["repo"].as_str(), Some(LTX_BUNDLE_REPO));
        assert_eq!(
            download["revision"].as_str(),
            Some(LTX_BUNDLE_REVISION),
            "manifest and on-demand fetches must populate the same snapshot"
        );
    }
    let bf16 = downloads
        .iter()
        .find(|download| download["variant"].as_str() == Some("bf16"))
        .expect("bf16 tier row");
    assert_eq!(bf16["files"], json!(["bf16/*"]));
}

// sc-8828 (F-026): `resolve_video_route` is the extracted native (MLX) dispatch decision — the
// predicate ladder pulled out of `run_video_generate_job`'s 4-tuple match. These lock the branches
// whose routing depends only on the mode + model id (not on staged weights), so a future family edit
// that reorders the ladder or mis-routes `replace_person` fails loudly here.
#[cfg(target_os = "macos")]
#[test]
fn video_route_replace_person_dispatches_by_model() {
    let settings = crate::test_env::offline_settings();

    // `replace_person` on the SCAIL-2 model → the SCAIL-2 replacement backend (sc-5452), carrying
    // the resolved engine id — NOT Wan-VACE.
    let scail2 = request(json!({
        "projectId": "p", "model": "scail2_14b", "mode": "replace_person",
    }));
    assert_eq!(
        resolve_video_route(&scail2, &settings),
        VideoRoute::ReplacePersonScail2("scail2_14b"),
    );

    // `replace_person` on the dual-expert Wan2.2 VACE-Fun model → its own variant (sc-3459), never
    // the single-expert Wan-VACE checkpoint.
    let vace_fun = request(json!({
        "projectId": "p", "model": "wan_2_2_vace_fun_14b", "mode": "replace_person",
    }));
    assert_eq!(
        resolve_video_route(&vace_fun, &settings),
        VideoRoute::ReplacePersonWanVaceFun,
    );

    // `replace_person` on any other replace-capable model → single-expert Wan-VACE (sc-3521).
    let other = request(json!({
        "projectId": "p", "model": "wan_2_2_ti2v_5b", "mode": "replace_person",
    }));
    assert_eq!(
        resolve_video_route(&other, &settings),
        VideoRoute::ReplacePersonWanVace,
    );

    // An unknown model with no engine + no resolvable weights → the stub (the loud-fail path lives in
    // the execution arm via `ensure_video_engine_weights`).
    let unknown = request(json!({
        "projectId": "p", "model": "definitely_not_a_video_engine", "mode": "text_to_video",
    }));
    assert_eq!(resolve_video_route(&unknown, &settings), VideoRoute::Stub);
}

/// VACE-Fun has no procedural fallback: its capability check is run before project/output planning,
/// and rejects modes that the real provider does not implement.
#[test]
fn vace_fun_capability_refuses_before_output_planning() {
    let settings = crate::test_env::offline_settings();
    let unsupported = request(json!({
        "projectId": "p", "model": "wan_2_2_vace_fun_14b", "mode": "text_to_video",
    }));
    let error = validate_vace_fun_capability(&unsupported, &settings)
        .expect_err("unsupported VACE-Fun modes must not reach procedural video output");
    assert!(
        error.to_string().contains("supports only replace_person"),
        "the refusal must state the unavailable capability: {error}"
    );

    let source = include_str!("mod.rs");
    let handler = source
        .split_once("pub(crate) async fn run_video_generate_job(")
        .expect("video handler")
        .1
        .split_once("let backend = backend_label")
        .expect("route setup boundary")
        .0;
    let validation = handler
        .find("validate_vace_fun_capability(&request, settings)?;")
        .expect("VACE-Fun capability gate");
    let output_plan = handler
        .find("let plan = VideoPlan::new(&request, &project_path);")
        .expect("video output plan");
    assert!(
        validation < output_plan,
        "VACE-Fun must be refused before the output plan can create an asset directory"
    );
}

// sc-8828 (F-026): the candle sibling — `resolve_candle_video_route`. Locks the `backend_candle_enabled`
// gate (off → Stub, so routing is unchanged until parity) + the mode/model dispatch.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_video_route_gates_on_backend_flag_then_mode() {
    let mut settings = crate::test_env::offline_settings();

    // Candle disabled (default) → supported models stub, but Eros remains a terminal refusal so a
    // direct/replayed legacy job can never manufacture procedural success.
    settings.backend_candle_enabled = false;
    let scail2_replace = request(json!({
        "projectId": "p", "model": "scail2_14b", "mode": "replace_person",
    }));
    assert_eq!(
        resolve_candle_video_route(&scail2_replace, &settings)
            .expect("route resolution must not fail for this fixture"),
        CandleVideoRoute::Stub,
    );
    let disabled_vace_fun = request(json!({
        "projectId": "p", "model": "wan_2_2_vace_fun_14b", "mode": "replace_person",
    }));
    let error = resolve_candle_video_route(&disabled_vace_fun, &settings)
        .expect_err("VACE-Fun must not reach the procedural stub when Candle is disabled");
    match error {
        WorkerError::InvalidPayload(message) => assert!(
            message.contains("enabled native Candle backend")
                && message.contains("no real VACE-Fun backend is available"),
            "the unavailable-capability error must name the real cause: {message}"
        ),
        other => panic!("expected typed VACE-Fun capability refusal, got {other:?}"),
    }
    let disabled_eros = request(json!({
        "projectId": "p", "model": "ltx_2_3_eros", "mode": "text_to_video",
    }));
    assert_eq!(
        resolve_candle_video_route(&disabled_eros, &settings)
            .expect("route resolution must not fail for this fixture"),
        CandleVideoRoute::UnsupportedEros,
    );

    // Enabled: each native replacement family keeps its exact provider.
    settings.backend_candle_enabled = true;
    // sc-18902: a replayed Eros job gets a terminal worker-side refusal before every mode arm. It
    // must never fall through to procedural Stub output or borrow the Wan-VACE replace/extend lane.
    for mode in [
        "text_to_video",
        "image_to_video",
        "first_last_frame",
        "replace_person",
        "extend_clip",
        "video_bridge",
    ] {
        let eros = request(json!({
            "projectId": "p", "model": "ltx_2_3_eros", "mode": mode,
        }));
        assert_eq!(
            resolve_candle_video_route(&eros, &settings)
                .expect("route resolution must not fail for this fixture"),
            CandleVideoRoute::UnsupportedEros,
            "Eros {mode} must fail loudly rather than reach a real or stub Candle route",
        );
        assert!(
            runtime_descriptor_engine_ids("ltx_2_3_eros", mode).is_empty(),
            "Eros {mode} must not advertise a Candle runtime descriptor",
        );
    }
    let error = reject_unsupported_candle_video_route(CandleVideoRoute::UnsupportedEros)
        .expect_err("the execution seam must reject the unsupported Eros route");
    match error {
        WorkerError::InvalidPayload(message) => {
            assert!(message.contains("not supported on Candle/CUDA"));
            assert!(message.contains("Apple Silicon MLX"));
            assert!(message.contains("base LTX-2.3"));
        }
        other => panic!("Eros rejection must remain a typed invalid-payload error, got {other:?}"),
    }
    assert!(reject_unsupported_candle_video_route(CandleVideoRoute::Stub).is_ok());
    assert_eq!(
        resolve_candle_video_route(&scail2_replace, &settings)
            .expect("route resolution must not fail for this fixture"),
        CandleVideoRoute::ReplacePersonScail2(scail2_engine_id("scail2_14b").unwrap()),
    );
    let vace_fun = request(json!({
        "projectId": "p", "model": "wan_2_2_vace_fun_14b", "mode": "replace_person",
    }));
    assert_eq!(
        resolve_candle_video_route(&vace_fun, &settings)
            .expect("route resolution must not fail for this fixture"),
        CandleVideoRoute::ReplacePersonWanVaceFun,
    );
    for mode in ["replace_person", "extend_clip", "video_bridge"] {
        let native = request(json!({ "projectId": "p", "model": "ltx_2_3", "mode": mode }));
        assert_eq!(
            resolve_candle_video_route(&native, &settings)
                .expect("route resolution must not fail for this fixture"),
            CandleVideoRoute::CandleVideo,
            "base LTX {mode} must stay on the native LTX provider",
        );
        assert_eq!(
            runtime_descriptor_engine_ids("ltx_2_3", mode),
            vec!["ltx_2_3_distilled"],
            "runtime facts must report the same native LTX engine",
        );
    }
    assert_eq!(
        runtime_descriptor_engine_ids("wan_2_2_vace_fun_14b", "replace_person"),
        vec!["wan2_2_vace_fun_14b"],
    );
    assert_eq!(
        runtime_descriptor_engine_ids("wan_2_2", "replace_person"),
        vec!["wan_vace"],
        "generic Wan replacement must describe the single-expert VACE route, not the base TI2V provider",
    );
    let extend = request(json!({
        "projectId": "p", "model": "wan_2_2_ti2v_5b", "mode": "extend_clip",
    }));
    assert_eq!(
        resolve_candle_video_route(&extend, &settings)
            .expect("route resolution must not fail for this fixture"),
        CandleVideoRoute::WanVaceExtendBridge,
    );
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_vace_fun_dispatch_is_dedicated_to_person_replace() {
    let mut settings = crate::test_env::offline_settings();
    settings.backend_candle_enabled = true;

    let replacement = request(json!({
        "projectId": "p", "model": "wan_2_2_vace_fun_14b", "mode": "replace_person",
    }));
    assert_eq!(
        resolve_candle_video_route(&replacement, &settings)
            .expect("route resolution must not fail for this fixture"),
        CandleVideoRoute::ReplacePersonWanVaceFun,
    );
    assert_eq!(
        runtime_descriptor_engine_ids("wan_2_2_vace_fun_14b", "replace_person"),
        vec!["wan2_2_vace_fun_14b"],
    );
    assert_eq!(
        runtime_descriptor_engine_ids("wan_2_2", "replace_person"),
        vec!["wan_vace"],
        "generic Wan replacement must describe the single-expert VACE route, not the base TI2V provider",
    );

    for mode in ["text_to_video", "extend_clip", "video_bridge"] {
        let unsupported = request(json!({
            "projectId": "p", "model": "wan_2_2_vace_fun_14b", "mode": mode,
        }));
        let error = resolve_candle_video_route(&unsupported, &settings)
            .expect_err("VACE-Fun {mode} must fail rather than reach a stub or different engine");
        assert!(
            error.to_string().contains("supports only replace_person"),
            "VACE-Fun {mode} must state its unavailable capability: {error}"
        );
        assert!(
            runtime_descriptor_engine_ids("wan_2_2_vace_fun_14b", mode).is_empty(),
            "VACE-Fun {mode} must expose no dispatch descriptor",
        );
    }
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_vace_fun_attaches_fail_closed_sequential_cold_admission() {
    const SOURCE: &str = include_str!("candle.rs");
    let arm = SOURCE
        .split_once("async fn generate_candle_wan_vace_engine(")
        .expect("shared VACE engine")
        .1
        .split_once("/// Windows/CUDA candle Wan-VACE `extend_clip`")
        .expect("VACE engine boundary")
        .0;
    assert!(arm.contains("vace_fun_cold_load_admission("));
    assert!(arm.contains("cold_load_admission,"));
    assert!(SOURCE.contains("wan_vace_fun_sequential_weight_bytes("));
    assert!(SOURCE.contains("live_capped_budget_fresh_blocking(&gpu_id)"));
}

/// sc-10997 (epic 6562): the candle Bernini VIDEO lane routes t2v + every editing/reference/
/// multi-source mode to `CandleVideoRoute::Bernini` (a DISTINCT engine, NOT the generic wan/ltx
/// txt2video arm), and only when the backend-candle flag is on. This per-mode dispatch is the
/// story's validation (GPU-val is gated on the `SceneWorks/bernini` weights, sc-11003).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_video_route_bernini_every_mode() {
    let mut settings = crate::test_env::offline_settings();
    settings.backend_candle_enabled = true;
    let engine = bernini_engine_id("bernini").expect("bernini engine id");
    for mode in [
        "text_to_video",
        "video_to_video",
        "reference_to_video",
        "reference_video_to_video",
        "multi_video_to_video",
        "ads2v",
    ] {
        let req = request(json!({ "projectId": "p", "model": "bernini", "mode": mode }));
        assert_eq!(
            resolve_candle_video_route(&req, &settings)
                .expect("route resolution must not fail for this fixture"),
            CandleVideoRoute::Bernini(engine),
            "bernini {mode} must route to CandleVideoRoute::Bernini",
        );
    }
    // Backend-candle off → Stub (routing unchanged until the flag is set), even for bernini.
    settings.backend_candle_enabled = false;
    let off = request(json!({
        "projectId": "p", "model": "bernini", "mode": "text_to_video",
    }));
    assert_eq!(
        resolve_candle_video_route(&off, &settings)
            .expect("route resolution must not fail for this fixture"),
        CandleVideoRoute::Stub,
    );
}

/// sc-10997: the candle Bernini engine id + the SceneWorks-mode → engine `video_mode` task mapping,
/// the byte-identical twin of the MLX `bernini_engine_id` / `bernini_engine_video_mode`.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn bernini_backends_share_engine_id_and_video_mode_mapping() {
    assert_eq!(bernini_engine_id("bernini"), Some("bernini"));
    // The still `bernini_image` id + every other video family keep their own routing.
    assert_eq!(bernini_engine_id("bernini_image"), None);
    assert_eq!(bernini_engine_id("wan_2_2"), None);
    assert_eq!(bernini_engine_id("scail2_14b"), None);
    assert_eq!(bernini_engine_id(""), None);

    assert_eq!(bernini_engine_video_mode("text_to_video"), "t2v");
    assert_eq!(bernini_engine_video_mode("video_to_video"), "v2v");
    assert_eq!(bernini_engine_video_mode("reference_to_video"), "r2v");
    assert_eq!(
        bernini_engine_video_mode("reference_video_to_video"),
        "rv2v"
    );
    assert_eq!(bernini_engine_video_mode("multi_video_to_video"), "mv2v");
    assert_eq!(bernini_engine_video_mode("ads2v"), "ads2v");
    // Unknown / image_to_video ⇒ plain t2v (the renderer is text-conditioned Wan2.2-T2V).
    assert_eq!(bernini_engine_video_mode("image_to_video"), "t2v");
    assert_eq!(bernini_engine_video_mode(""), "t2v");
}

#[cfg(native_lane)]
const NO_H3: super::minimax_h3_sequence::MinimaxH3StallRequest<'static> =
    super::minimax_h3_sequence::MinimaxH3StallRequest::EMPTY;

#[cfg(native_lane)]
#[test]
fn video_stall_window_covers_preparation_and_cold_load_until_the_first_step() {
    // sc-26691: a healthy imported H3 render was cancelled 600 s into a ~25 minute cold load on the
    // CUDA host, because the engine reports nothing before its first denoise step — and that first
    // `Step` event arrives only once the step has completed, so the window carries one step too.
    let baseline = video_stall_timeout_policy(None, "minimax_h3", 544, 1088, 124, None, NO_H3);
    assert_eq!(baseline.timeout, VIDEO_STALL_TIMEOUT);
    assert_eq!(
        video_stall_window(baseline, false),
        VIDEO_PRE_STEP_STALL_TIMEOUT + VIDEO_STALL_TIMEOUT
    );
    assert_eq!(video_stall_window(baseline, true), VIDEO_STALL_TIMEOUT);
    // Other engines keep the generic window, which never shortens a larger per-step budget.
    let generic = video_stall_timeout_policy(None, "wan2_2_ti2v_5b", 1280, 720, 77, None, NO_H3);
    assert_eq!(
        video_stall_window(generic, false),
        VIDEO_PRE_STEP_STALL_TIMEOUT
    );
    let long = VideoStallTimeoutPolicy::with_generic_pre_step(
        VIDEO_PRE_STEP_STALL_TIMEOUT + Duration::from_secs(60),
        "wan_a14b",
    );
    assert_eq!(video_stall_window(long, false), long.timeout);
    // An operator override stays absolute, before and after the first step.
    let operator =
        video_stall_timeout_policy(Some("120"), "minimax_h3", 544, 1088, 124, None, NO_H3);
    assert_eq!(
        video_stall_window(operator, false),
        Duration::from_secs(120)
    );
    assert_eq!(video_stall_window(operator, true), Duration::from_secs(120));
}

#[cfg(native_lane)]
#[test]
fn video_stall_timeout_operator_override_is_absolute() {
    // A valid positive override wins even when it is below both the default and the H3 workload
    // budget. This is the explicit operator escape hatch, not a lower bound.
    assert_eq!(
        video_stall_timeout_policy(Some("120"), "minimax_h3", 768, 1344, 345, None, NO_H3),
        VideoStallTimeoutPolicy {
            timeout: Duration::from_secs(120),
            pre_step: Duration::from_secs(120),
            basis: "operator_override",
        }
    );
    assert_eq!(
        video_stall_timeout_policy(
            Some("  90 "),
            "wan2_2_ti2v_5b",
            u32::MAX,
            u32::MAX,
            u32::MAX,
            None,
            NO_H3
        ),
        VideoStallTimeoutPolicy {
            timeout: Duration::from_secs(90),
            pre_step: Duration::from_secs(90),
            basis: "operator_override",
        }
    );
    // Invalid values are not overrides; H3 must still receive its request-derived budget.
    for raw in [Some(""), Some("nope"), Some("0")] {
        assert_eq!(
            video_stall_timeout_policy(raw, "minimax_h3", 768, 1344, 243, None, NO_H3).timeout,
            Duration::from_secs(1796)
        );
    }
}

#[cfg(native_lane)]
#[test]
fn video_stall_timeout_non_h3_remains_the_global_default() {
    for raw in [None, Some(""), Some("nope"), Some("0")] {
        assert_eq!(
            video_stall_timeout_policy(
                raw,
                "wan2_2_ti2v_5b",
                u32::MAX,
                u32::MAX,
                u32::MAX,
                None,
                NO_H3
            ),
            VideoStallTimeoutPolicy {
                timeout: VIDEO_STALL_TIMEOUT,
                pre_step: VIDEO_PRE_STEP_STALL_TIMEOUT,
                basis: "default",
            },
            "invalid or absent override {raw:?} must not make the generic timeout request-aware"
        );
    }
}

#[cfg(native_lane)]
#[test]
fn video_stall_timeout_minimax_h3_shortest_full_canvas_preserves_the_600_second_baseline() {
    for (width, height) in [(768, 1344), (1344, 768)] {
        let policy =
            video_stall_timeout_policy(None, "minimax_h3", width, height, 124, None, NO_H3);
        assert_eq!(policy.timeout, VIDEO_STALL_TIMEOUT);
        assert_eq!(policy.basis, "minimax_h3_baseline");
    }
    // A long small-canvas request packs fewer rows than the measured shortest full-canvas
    // baseline, so it does not weaken genuine stall detection either.
    assert_eq!(
        video_stall_timeout_policy(None, "minimax_h3", 320, 576, 345, None, NO_H3).timeout,
        VIDEO_STALL_TIMEOUT
    );
}

#[cfg(native_lane)]
#[test]
fn video_stall_timeout_minimax_h3_243_frame_full_canvas_exceeds_the_false_stall_threshold() {
    let portrait = video_stall_timeout_policy(None, "minimax_h3", 768, 1344, 243, None, NO_H3);
    let landscape = video_stall_timeout_policy(None, "minimax_h3", 1344, 768, 243, None, NO_H3);
    assert_eq!(portrait, landscape, "orientation cannot change packed work");
    // 73,898 packed rows against the 38,222-row baseline: ceil(600 * cost(S) / cost(S0)) with
    // cost(S) = S * (26,880 + S).
    assert_eq!(portrait.timeout, Duration::from_secs(1796));
    assert_eq!(portrait.basis, "minimax_h3_packed_sequence");
    assert!(portrait.timeout > Duration::from_secs(600));
}

#[cfg(native_lane)]
#[test]
fn video_stall_timeout_minimax_h3_is_monotonic_and_bounded_on_the_full_legal_lattice() {
    use sceneworks_core::video_request::MINIMAX_H3_LEGAL_FRAME_COUNTS;

    let mut previous = VIDEO_STALL_TIMEOUT;
    for frames in MINIMAX_H3_LEGAL_FRAME_COUNTS {
        let policy = video_stall_timeout_policy(None, "minimax_h3", 768, 1344, frames, None, NO_H3);
        assert!(
            policy.timeout >= previous,
            "timeout regressed at legal frame count {frames}"
        );
        previous = policy.timeout;
    }
    // The 481-frame full-canvas clip uses the shared packed-row cost model.
    assert_eq!(previous, Duration::from_secs(6029));

    // Mutation/bound proof: an out-of-contract frame count clamps onto the legal lattice, and a
    // request the layout envelope refuses is budgeted at the finite ceiling, never small.
    assert_eq!(
        video_stall_timeout_policy(None, "minimax_h3", 768, 1344, u32::MAX, None, NO_H3).timeout,
        Duration::from_secs(6029)
    );
    let refused = video_stall_timeout_policy(None, "minimax_h3", 0, 0, 0, None, NO_H3);
    assert_eq!(
        refused.timeout,
        super::minimax_h3_sequence::MINIMAX_H3_STEP_STALL_CEILING
    );
    assert_eq!(refused.basis, "minimax_h3_sequence_unknown");
}

#[cfg(native_lane)]
#[test]
fn video_stall_timeout_minimax_h3_reads_the_reference_geometry_from_the_engine_input() {
    // sc-26691's measured case shape: the references, not the 1088x544 canvas, set the budget.
    let plate = || Conditioning::Reference {
        image: Image {
            width: 576,
            height: 320,
            pixels: Vec::new(),
        },
        strength: None,
    };
    let conditioning = [plate(), plate()];
    let referenced = video_stall_timeout_policy(
        None,
        "minimax_h3",
        1088,
        544,
        124,
        None,
        super::minimax_h3_sequence::MinimaxH3StallRequest {
            conditioning: &conditioning,
            ..NO_H3
        },
    );
    let bare = video_stall_timeout_policy(None, "minimax_h3", 1088, 544, 124, None, NO_H3);
    assert!(referenced.pre_step > bare.pre_step);
    assert_eq!(bare.timeout, VIDEO_STALL_TIMEOUT);
    // Engine ids other than H3 ignore the H3 reference geometry entirely.
    assert_eq!(
        video_stall_timeout_policy(
            None,
            "wan2_2_ti2v_5b",
            1088,
            544,
            124,
            None,
            super::minimax_h3_sequence::MinimaxH3StallRequest {
                conditioning: &conditioning,
                ..NO_H3
            },
        ),
        video_stall_timeout_policy(None, "wan2_2_ti2v_5b", 1088, 544, 124, None, NO_H3)
    );
}

#[cfg(native_lane)]
#[test]
fn video_stall_timeout_wan_a14b_default_request_outlasts_the_measured_silent_window() {
    // sc-10299: the shipped default (1280x720, 5 s @ 16 fps -> 77 frames, Lightning 4-step with
    // guidance 1.0) measured ~527 s of cold load plus ~453 s per denoise step with no event between,
    // so the first silent window (~980 s) overran the flat 600 s default on every A14B engine.
    for engine in ["wan2_2_t2v_14b", "wan2_2_i2v_14b", "wan2_2_vace_fun_14b"] {
        let policy = video_stall_timeout_policy(None, engine, 1280, 720, 77, Some(1.0), NO_H3);
        assert_eq!(
            policy,
            VideoStallTimeoutPolicy::with_generic_pre_step(
                Duration::from_secs(1200 + 3 * 453),
                "wan_a14b_token_work",
            ),
            "{engine}"
        );
        // At least 2x the measured ~980 s first silent window.
        assert!(policy.timeout >= Duration::from_secs(2 * (527 + 453)));
    }
    // Other Wan-derived engines are not A14B-scaled and keep the global default.
    for engine in [
        "wan2_2_ti2v_5b",
        "wan_vace",
        "bernini",
        "scail2_14b",
        "krea_realtime_14b",
    ] {
        assert_eq!(
            video_stall_timeout_policy(None, engine, 1280, 720, 77, None, NO_H3),
            VideoStallTimeoutPolicy::with_generic_pre_step(VIDEO_STALL_TIMEOUT, "default"),
            "{engine}"
        );
    }
}

#[cfg(native_lane)]
#[test]
fn video_stall_timeout_wan_a14b_scales_with_tokens_and_cfg() {
    // The original sc-10299 repro: 832x480, 33 frames -> 52*30*9 = 14,040 tokens.
    // ceil(453 * 14040 / 72000) = 89 s per step under Lightning (CFG off).
    assert_eq!(
        video_stall_timeout_policy(None, "wan2_2_t2v_14b", 832, 480, 33, Some(1.0), NO_H3).timeout,
        Duration::from_secs(1200 + 3 * 89)
    );
    // Lightning off: guidance > 1 runs a second (negative) forward per step -> twice the work.
    // `None` is the engine's CFG-on default and must budget the same as an explicit guidance.
    for guidance in [None, Some(5.0)] {
        assert_eq!(
            video_stall_timeout_policy(None, "wan2_2_t2v_14b", 1280, 720, 77, guidance, NO_H3)
                .timeout,
            Duration::from_secs(1200 + 3 * 2 * 453),
            "{guidance:?}"
        );
    }
    // More frames never shrink the budget.
    let mut previous = Duration::ZERO;
    for frames in (5..=81).step_by(4) {
        let timeout =
            video_stall_timeout_policy(None, "wan2_2_i2v_14b", 832, 480, frames, Some(1.0), NO_H3)
                .timeout;
        assert!(timeout >= previous, "budget regressed at {frames} frames");
        previous = timeout;
    }
}

#[cfg(native_lane)]
#[test]
fn video_stall_timeout_wan_a14b_is_bounded_and_overridable() {
    // Largest legal request: 1280x720 area cap, 81 frames (21 latent), CFG on ->
    // ceil(906 * 75600 / 72000) = 952 s per step.
    let max = Duration::from_secs(1200 + 3 * 952);
    assert_eq!(
        video_stall_timeout_policy(None, "wan2_2_t2v_14b", 1280, 720, 81, None, NO_H3).timeout,
        max
    );
    // Out-of-contract input clamps to that bound instead of producing an unbounded budget.
    assert_eq!(
        video_stall_timeout_policy(
            None,
            "wan2_2_t2v_14b",
            u32::MAX,
            u32::MAX,
            u32::MAX,
            None,
            NO_H3
        )
        .timeout,
        max
    );
    // Degenerate dimensions add no step work but keep the cold-load allowance.
    assert_eq!(
        video_stall_timeout_policy(None, "wan2_2_t2v_14b", 0, 0, 0, Some(1.0), NO_H3).timeout,
        Duration::from_secs(1200)
    );
    // The operator override stays absolute for Wan too.
    assert_eq!(
        video_stall_timeout_policy(Some("300"), "wan2_2_t2v_14b", 1280, 720, 81, None, NO_H3),
        VideoStallTimeoutPolicy {
            timeout: Duration::from_secs(300),
            pre_step: Duration::from_secs(300),
            basis: "operator_override",
        }
    );
}

#[test]
fn plan_builds_nested_media_path() {
    let request = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "A red fox runs"
    }));
    let plan = VideoPlan::new(&request, Path::new("/tmp/project"));
    assert!(plan
        .media_rel
        .starts_with(&format!("assets/videos/{}/", plan.genset_id)));
    assert!(plan.media_rel.ends_with(".mp4"));
    // The model id is slugified into the filename (F-003 / sc-11159): `ltx_2_3` -> `ltx-2-3`.
    assert!(plan.media_rel.contains("_ltx-2-3_"));
    assert!(plan.asset_id.starts_with("asset_"));
    assert_eq!(plan.family, "ltx-video");
    assert_eq!(
        plan.media_path,
        Path::new("/tmp/project").join(&plan.media_rel)
    );
}

/// F-003 / sc-11159: a path-traversal / absolute model id in the payload must NOT let the
/// rendered `.mp4` escape the project dir. The model id becomes a filename component in
/// `media_rel`, so a `../`, `..\`, or `/abs` id would otherwise place the media path (and
/// its later `create_dir_all` + write) outside `project_path`. Assert confinement per vector.
#[test]
fn plan_confines_malicious_model_id() {
    let project = Path::new("/tmp/project");
    for evil in [
        "../../../../etc/passwd",
        "..\\..\\..\\windows\\evil",
        "/etc/cron.d/pwn",
        "sub/dir/model",
    ] {
        let request = request(json!({
            "projectId": "p", "model": evil, "prompt": "A red fox runs"
        }));
        let plan = VideoPlan::new(&request, project);
        assert!(
            !plan.media_rel.contains(".."),
            "media_rel must not contain `..` for model id {evil:?}: {}",
            plan.media_rel
        );
        assert!(
            plan.media_rel
                .starts_with(&format!("assets/videos/{}/", plan.genset_id)),
            "media_rel escaped the videos dir for model id {evil:?}: {}",
            plan.media_rel
        );
        assert!(
            plan.media_path.starts_with(project),
            "media_path {:?} escaped project dir for model id {evil:?}",
            plan.media_path
        );
    }
}

#[test]
fn family_prefers_manifest_then_infers_from_model() {
    let manifest = request(json!({
        "projectId": "p", "model": "ltx_2_3",
        "modelManifestEntry": { "family": "ltx-custom" }
    }));
    assert_eq!(resolve_family(&manifest), "ltx-custom");
    assert_eq!(
        resolve_catalog_video_family(&manifest.model, &manifest.model_manifest_entry),
        resolve_family(&manifest),
        "admission and asset planning must use the exact same custom-family policy"
    );
    let ltx = request(json!({ "projectId": "p", "model": "ltx_2_3" }));
    assert_eq!(resolve_family(&ltx), "ltx-video");
    assert_eq!(
        resolve_catalog_video_family(&ltx.model, &ltx.model_manifest_entry),
        resolve_family(&ltx),
        "admission and asset planning must use the exact same LTX fallback"
    );
    let wan = request(json!({ "projectId": "p", "model": "wan_2_2_t2v_14b" }));
    assert_eq!(resolve_family(&wan), "wan-video");
    let other = request(json!({ "projectId": "p", "model": "mystery" }));
    assert_eq!(resolve_family(&other), "video");
}

#[test]
fn resolve_seed_prefers_explicit_then_hashes_prompt() {
    let explicit = request(json!({ "projectId": "p", "seed": 123 }));
    assert_eq!(resolve_video_seed(&explicit), 123);
    // No seed → deterministic from the prompt (re-run reproduces).
    let a = request(json!({ "projectId": "p", "prompt": "sunset" }));
    let b = request(json!({ "projectId": "p", "prompt": "sunset" }));
    assert_eq!(resolve_video_seed(&a), resolve_video_seed(&b));
    let c = request(json!({ "projectId": "p", "prompt": "sunrise" }));
    assert_ne!(resolve_video_seed(&a), resolve_video_seed(&c));
}

#[test]
fn stub_video_frames_have_correct_size_and_audio_split() {
    // LTX → audio present; the frame buffers are exactly width*height*3.
    let ltx = request(json!({
        "projectId": "p", "model": "ltx_2_3", "width": 256, "height": 256,
        "duration": 1.0, "fps": 9
    }));
    let decoded = generate_stub_video(&ltx, 7);
    assert_eq!(decoded.frames.len(), ltx.frame_count() as usize);
    assert_eq!(decoded.fps, 9);
    for frame in &decoded.frames {
        assert_eq!(frame.pixels.len(), 256 * 256 * 3);
    }
    let audio = decoded.audio.expect("LTX stub emits audio");
    assert_eq!(audio.sample_rate, 48_000);
    assert_eq!(audio.channels, 1);
    assert!(!audio.samples.is_empty());

    // Wan → no audio track (mirrors the engine).
    let wan = request(json!({
        "projectId": "p", "model": "wan_2_2_t2v_14b", "duration": 1.0, "fps": 16
    }));
    assert!(generate_stub_video(&wan, 7).audio.is_none());
}

#[test]
fn stub_frames_differ_across_time() {
    // The sweeping band makes frame 0 and a later frame differ (real motion).
    let request = request(json!({
        "projectId": "p", "model": "wan_2_2", "width": 256, "height": 64,
        "duration": 1.0, "fps": 16
    }));
    let decoded = generate_stub_video(&request, 3);
    assert!(decoded.frames.len() >= 2);
    assert_ne!(
        decoded.frames[0].pixels,
        decoded.frames[decoded.frames.len() - 1].pixels
    );
}

#[test]
fn wav_header_is_canonical_and_preserves_in_range_amplitude() {
    let audio = AudioTrack {
        samples: vec![0.0, 0.5, -0.25, 0.5],
        sample_rate: 48_000,
        channels: 1,
    };
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("a.wav");
    write_wav_pcm16(&audio, &path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[36..40], b"data");
    // 4 mono 16-bit samples → 8 bytes of PCM, 44-byte header.
    assert_eq!(bytes.len(), 44 + 8);
    // In-range PCM retains its amplitude rather than being normalized to full scale.
    let first = i16::from_le_bytes([bytes[44], bytes[45]]);
    let peak = i16::from_le_bytes([bytes[46], bytes[47]]);
    let trough = i16::from_le_bytes([bytes[48], bytes[49]]);
    assert_eq!(first, 0);
    assert_eq!(peak, 16_384);
    assert_eq!(trough, -8_192);
}

#[test]
fn wav_normalizes_only_over_range_audio() {
    let audio = AudioTrack {
        samples: vec![2.0, -1.0],
        sample_rate: 48_000,
        channels: 1,
    };
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("over-range.wav");
    write_wav_pcm16(&audio, &path).unwrap();
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(i16::from_le_bytes([bytes[44], bytes[45]]), i16::MAX);
    assert_eq!(i16::from_le_bytes([bytes[46], bytes[47]]), -16_384);
}

#[tokio::test]
async fn seedvr2_failed_mux_cleanup_removes_silent_and_partial_outputs() {
    let dir_guard = tempfile::tempdir().expect("temp dir");
    let dir = dir_guard.path();
    let media_path = dir.join("upscaled.mp4");
    let mux_tmp = dir.join("upscaled.audiomux.mp4");
    let poster_path = media_path.with_extension("poster.jpg");
    std::fs::write(&media_path, b"silent output").unwrap();
    std::fs::write(&mux_tmp, b"partial mux").unwrap();
    std::fs::write(&poster_path, b"orphaned poster").unwrap();

    cleanup_failed_seedvr2_mux(&media_path, &mux_tmp).await;

    assert!(!media_path.exists());
    assert!(!mux_tmp.exists());
    assert!(!poster_path.exists());
}

#[test]
fn seedvr2_output_guard_covers_the_full_post_encode_interval() {
    let dir_guard = tempfile::tempdir().expect("temp dir");
    let dir = dir_guard.path();
    let media_path = dir.join("upscaled.mp4");
    let mux_tmp = dir.join("upscaled.audiomux.mp4");
    let poster_path = media_path.with_extension("poster.jpg");
    std::fs::write(&media_path, b"silent output").unwrap();
    std::fs::write(&mux_tmp, b"partial mux").unwrap();
    std::fs::write(&poster_path, b"poster").unwrap();

    {
        let _guard = Seedvr2OutputGuard::new(&media_path, &mux_tmp);
        // Simulates any `?` after encode and before the completion update succeeds.
    }

    assert!(!media_path.exists());
    assert!(!mux_tmp.exists());
    assert!(!poster_path.exists());
}

#[test]
fn seedvr2_output_guard_preserves_published_outputs_after_disarm() {
    let dir_guard = tempfile::tempdir().expect("temp dir");
    let dir = dir_guard.path();
    let media_path = dir.join("upscaled.mp4");
    let mux_tmp = dir.join("upscaled.audiomux.mp4");
    let poster_path = media_path.with_extension("poster.jpg");
    std::fs::write(&media_path, b"published output").unwrap();
    std::fs::write(&mux_tmp, b"completed mux").unwrap();
    std::fs::write(&poster_path, b"published poster").unwrap();

    {
        let mut guard = Seedvr2OutputGuard::new(&media_path, &mux_tmp);
        guard.disarm();
    }

    assert!(media_path.exists());
    assert!(mux_tmp.exists());
    assert!(poster_path.exists());
}

#[test]
fn seedvr2_video_upscale_fact_records_lineage_flags() {
    let source = include_str!("seedvr2.rs");
    for required in [
        "\"sourceAssetId\": req.source_asset_id",
        "\"parents\": [req.source_asset_id]",
        "\"extra\": {",
        "\"isUpscaled\": true",
        "\"upscaledFromAssetId\": req.source_asset_id",
        "\"factor\": factor",
        "\"engine\": \"seedvr2\"",
    ] {
        assert!(
            source.contains(required),
            "video upscale fact must contain {required}"
        );
    }
}

#[test]
fn silent_audio_does_not_divide_by_zero() {
    let audio = AudioTrack {
        samples: vec![0.0; 16],
        sample_rate: 48_000,
        channels: 1,
    };
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("silent.wav");
    write_wav_pcm16(&audio, &path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes[44..].iter().all(|&b| b == 0));
}

#[test]
fn asset_fact_and_streaming_result_shape() {
    let request = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "A red fox",
        "duration": 4.0, "fps": 24, "width": 768, "height": 512,
        "sourceAssetId": "asset_src", "personTrackId": "track_1"
    }));
    let plan = VideoPlan::new(&request, Path::new("/tmp/project"));
    // Drive the real stub arm and measure what it produced — the funnel's exact sequence.
    let decoded = generate_stub_video(&request, 42);
    let clip = EncodedClip::measure(&decoded);
    let fact = video_asset_fact(
        &plan,
        42,
        "procedural_video",
        stub_raw_settings(&request),
        None,
        clip,
    );
    // Exhaustive, mirroring the image lane's key sweep (`image_jobs/tests.rs`). The recipe is
    // the ONLY record of what a user asked for, so a field silently dropped here is a field
    // the replay path (sc-12324) cannot reproduce — which is exactly how `fitMode` and the
    // multi-source ids went missing until sc-12345. Add a key here when you add one to the
    // fact; a spot-check would let the next one through.
    for key in [
        "type",
        "assetId",
        "mediaPath",
        "mimeType",
        "width",
        "height",
        "duration",
        "fps",
        "quality",
        "family",
        "seed",
        "displayName",
        "createdAt",
        "mode",
        "model",
        "adapter",
        "prompt",
        "negativePrompt",
        "loras",
        "rawAdapterSettings",
        "sourceAssetId",
        "lastFrameAssetId",
        "sourceClipAssetId",
        "bridgeRightClipAssetId",
        "fitMode",
        "sourceClipAssetIds",
        "referenceAssetIds",
        "referenceClipAssetId",
        "characterId",
        "characterLookId",
        "personTrackId",
        "replacementMode",
        "timelineContext",
    ] {
        assert!(fact.get(key).is_some(), "fact missing key {key}");
    }
    assert_eq!(fact["type"], json!("video"));
    assert_eq!(fact["mimeType"], json!("video/mp4"));
    assert_eq!(fact["mediaPath"], json!(plan.media_rel));
    assert_eq!(fact["adapter"], json!("procedural_video"));
    assert_eq!(fact["seed"], json!(42));
    // sc-12371 — THE SPLIT. LTX snaps 4.0 s x 24 fps (96 raw) onto its 8k+1 lattice, so the clip
    // is NOT 4.0 s. The fact must carry BOTH truths, because they feed different consumers:
    //
    //   `duration`/`fps`              -> `recipe.normalizedSettings` -> "re-run this generation"
    //   `encodedDuration`/`encodedFps` -> `asset.file`               -> what the mp4 really is
    //
    // Collapsing them either way is a bug: measured-into-normalizedSettings replays a 4 s ask as
    // 4.04 s (off the model's `limits.durations` menu, which sc-12347 now enforces), and
    // requested-into-file is the sc-12371 lie this story was filed for.
    let rendered = ltx_frame_count(96) as usize;
    assert_eq!(decoded.frames.len(), rendered);
    assert_ne!(
        rendered, 96,
        "the probe must discriminate: LTX has to actually snap 96 here, or requested and \
             measured agree and this pins nothing"
    );
    // The REPLAY knobs: exactly what the user picked, untouched.
    assert_eq!(fact["duration"], json!(4.0));
    assert_eq!(fact["fps"], json!(24));
    // The FILE facts: measured off the clip.
    assert_eq!(fact["encodedFrameCount"], json!(rendered));
    assert_eq!(fact["encodedFps"], json!(24));
    assert_eq!(fact["rawAdapterSettings"]["frameCount"], json!(rendered));
    assert!(
        (fact["encodedDuration"].as_f64().expect("encodedDuration") - rendered as f64 / 24.0).abs()
            < 1e-9,
        "encodedDuration must be the encoded frames over the encoded fps"
    );
    assert_ne!(
        fact["encodedDuration"],
        json!(4.0),
        "the REQUESTED 4.0 s is not the file's duration — if this ever matches, a \
             `request.duration` regression in the file block would pass unnoticed"
    );
    assert_eq!(fact["sourceAssetId"], json!("asset_src"));
    assert_eq!(fact["personTrackId"], json!("track_1"));
    assert_eq!(fact["displayName"], json!("A red fox"));
    assert_eq!(fact["rawAdapterSettings"]["stub"], json!(true));

    let result = streaming_result(&plan, &fact, "procedural_video");
    assert_eq!(result["expectedCount"], json!(1));
    assert_eq!(result["adapter"], json!("procedural_video"));
    assert_eq!(result["assetWrites"].as_array().unwrap().len(), 1);
    assert_eq!(result["generationSet"]["count"], json!(1));
}

/// The fit and the list-valued source ids reach the fact (sc-12345). These arrive as
/// TOP-LEVEL payload fields, so the `advanced.clone()` every real `*_raw_settings` builder
/// starts with does not carry them — `video_asset_fact` is their only path onto the recipe.
/// ads2v is the densest mode: source clip + reference clip + subject references at once.
#[test]
fn asset_fact_records_fit_and_multi_source_ids() {
    let ads2v = request(json!({
        "projectId": "p", "model": "bernini_2", "mode": "ads2v",
        "prompt": "the hero drives past",
        "sourceClipAssetId": "clip_main",
        "referenceClipAssetId": "clip_ref",
        "referenceAssetIds": ["ref_1", "ref_2"],
        "fitMode": "pad",
    }));
    let plan = VideoPlan::new(&ads2v, Path::new("/tmp/project"));
    // The clip these ids ride on is irrelevant to them, but it is not optional: `video_asset_fact`
    // requires the MEASURED clip so no caller can record a predicted length (sc-12371).
    let clip = EncodedClip {
        frames: 81,
        fps: 16,
        has_audio: false,
    };
    let fact = video_asset_fact(&plan, 5, "mlx_bernini", json!({}), None, clip);
    assert_eq!(fact["referenceClipAssetId"], json!("clip_ref"));
    assert_eq!(fact["referenceAssetIds"], json!(["ref_1", "ref_2"]));
    assert_eq!(fact["fitMode"], json!("pad"));

    // mv2v carries the clip array instead; the other list stays empty rather than absent.
    let mv2v = request(json!({
        "projectId": "p", "model": "bernini_2", "mode": "multi_video_to_video",
        "prompt": "stitch them", "sourceClipAssetIds": ["clip_a", "clip_b"],
    }));
    let mv2v_plan = VideoPlan::new(&mv2v, Path::new("/tmp/project"));
    let mv2v_fact = video_asset_fact(&mv2v_plan, 5, "mlx_bernini", json!({}), None, clip);
    assert_eq!(mv2v_fact["sourceClipAssetIds"], json!(["clip_a", "clip_b"]));
    assert_eq!(mv2v_fact["referenceAssetIds"], json!([]));
}

/// A replace_person asset fact carries the `replacementStatus` object the API folds into
/// the video sidecar (sc-3521); a non-replace fact omits it.
#[test]
fn asset_fact_embeds_replacement_status_when_present() {
    let request = request(json!({
        "projectId": "p", "model": "wan_2_2", "mode": "replace_person",
        "prompt": "swap the hero", "personTrackId": "track_9"
    }));
    let plan = VideoPlan::new(&request, Path::new("/tmp/project"));
    let status = json!({ "replacementActive": true, "maskMode": "segmentation" });
    let clip = EncodedClip {
        frames: 81,
        fps: 16,
        has_audio: false,
    };
    let fact = video_asset_fact(&plan, 7, "mlx_wan_vace", json!({}), Some(status), clip);
    assert_eq!(fact["replacementStatus"]["replacementActive"], json!(true));
    assert_eq!(fact["replacementStatus"]["maskMode"], json!("segmentation"));
    // Without a status the key is absent (the non-replace paths).
    let bare = video_asset_fact(&plan, 7, "mlx_wan", json!({}), None, clip);
    assert!(bare.get("replacementStatus").is_none());
}

/// SceneWorks `replacementMode` strings → engine `ReplacementMode` (default FaceOnly).
#[cfg(target_os = "macos")]
#[test]
fn replacement_mode_maps_the_three_granularities() {
    assert_eq!(
        replacement_mode_from("face_only"),
        ReplacementMode::FaceOnly
    );
    assert_eq!(
        replacement_mode_from("full_person_keep_outfit"),
        ReplacementMode::FullPersonKeepOutfit
    );
    assert_eq!(
        replacement_mode_from("full_person_replace_outfit"),
        ReplacementMode::FullPersonReplaceOutfit
    );
    assert_eq!(replacement_mode_from("nonsense"), ReplacementMode::FaceOnly);
}

/// SCAIL-2 maps the SceneWorks video mode to the engine `video_mode` task: cross-identity
/// `replace_person` → "replacement" (engine flips `replace_flag`), everything else (standalone
/// `animate_character`) → "animation" (sc-5448 / sc-5452).
#[cfg(target_os = "macos")]
#[test]
fn scail2_mode_maps_replacement_vs_animation() {
    assert_eq!(scail2_engine_video_mode("replace_person"), "replacement");
    assert_eq!(scail2_engine_video_mode("animate_character"), "animation");
    assert_eq!(scail2_engine_video_mode("text_to_video"), "animation");
}

/// The replacement status records the actual engine adapter, so a SCAIL-2-backed person-replace
/// (sc-5452) reports `mlx_scail2` (not the Wan-VACE default).
#[cfg(target_os = "macos")]
#[test]
fn replacement_status_records_scail2_adapter() {
    let track = json!({ "id": "trk_1", "status": { "maskState": "active" } });
    let status =
        replacement_status_value(&track, "trk_1", "segmentation", 1.0, 1, 81, SCAIL2_ADAPTER);
    assert_eq!(status["replacementAdapter"], json!("mlx_scail2"));
    assert_eq!(status["replacementActive"], json!(true));
    assert_eq!(status["controlFrameCount"], json!(81));
}

/// The Wan-VACE conditioning is one ControlClip (frames + per-frame mask) followed by one
/// Reference per character image; mismatched frame/mask counts fail clearly.
#[cfg(target_os = "macos")]
#[test]
fn vace_conditioning_builds_control_clip_plus_references() {
    let frame = |v: u8| Image {
        width: 2,
        height: 2,
        pixels: vec![v; 12],
    };
    let mask = || image::RgbImage::from_pixel(2, 2, image::Rgb([255, 255, 255]));
    let conditioning = build_vace_conditioning(
        vec![frame(10), frame(20)],
        vec![mask(), mask()],
        vec![frame(30)],
        0.75,
        ReplacementMode::FullPersonKeepOutfit,
    )
    .expect("conditioning builds");
    assert_eq!(conditioning.len(), 2); // 1 ControlClip + 1 Reference
    match &conditioning[0] {
        Conditioning::ControlClip {
            frames,
            mask,
            masking_strength,
            start_frame,
            mode,
        } => {
            assert_eq!(frames.len(), 2);
            assert_eq!(mask.len(), 2);
            assert_eq!(*masking_strength, 0.75);
            assert_eq!(*start_frame, 0);
            assert_eq!(*mode, ReplacementMode::FullPersonKeepOutfit);
        }
        other => panic!("expected ControlClip, got {other:?}"),
    }
    assert!(matches!(conditioning[1], Conditioning::Reference { .. }));
    // A frame/mask count mismatch is rejected.
    assert!(build_vace_conditioning(
        vec![frame(1)],
        vec![mask(), mask()],
        Vec::new(),
        1.0,
        ReplacementMode::FaceOnly,
    )
    .is_err());
}

/// sc-3812 extend: the ControlClip pins the real tail frames at the front (mask black = keep)
/// and fills the rest of the budget with a neutral-gray generated span (mask white), no refs.
#[cfg(target_os = "macos")]
#[test]
fn extend_vace_conditioning_pins_tail_and_generates_rest() {
    let anchor = |v: u8| Image {
        width: 2,
        height: 2,
        pixels: vec![v; 12],
    };
    let req = request(json!({
        "projectId": "p", "model": "wan_2_2", "mode": "extend_clip",
        "prompt": "keep walking", "sourceClipAssetId": "clip_a"
    }));
    let conditioning =
        build_extend_bridge_vace_conditioning(&req, 2, 2, 5, vec![anchor(11), anchor(22)], None)
            .expect("extend conditioning builds");
    assert_eq!(conditioning.len(), 1); // ControlClip only, no Reference
    match &conditioning[0] {
        Conditioning::ControlClip { frames, mask, .. } => {
            assert_eq!(frames.len(), 5);
            assert_eq!(mask.len(), 5);
            // First two are the real tail frames, kept (black mask).
            assert_eq!(frames[0].pixels[0], 11);
            assert_eq!(frames[1].pixels[0], 22);
            assert_eq!(mask[0].pixels[0], 0);
            assert_eq!(mask[1].pixels[0], 0);
            // The rest is the neutral-gray generated span (white mask).
            assert_eq!(frames[2].pixels[0], 128);
            assert_eq!(frames[4].pixels[0], 128);
            assert_eq!(mask[2].pixels[0], 255);
            assert_eq!(mask[4].pixels[0], 255);
        }
        other => panic!("expected ControlClip, got {other:?}"),
    }
}

/// sc-3812 bridge: both clips' boundary anchors are kept at the two ends; the gap between them
/// is the generated span. A missing right clip / over-budget anchors fail clearly.
#[cfg(target_os = "macos")]
#[test]
fn bridge_vace_conditioning_keeps_both_ends_generates_gap() {
    let anchor = |v: u8| Image {
        width: 1,
        height: 1,
        pixels: vec![v; 3],
    };
    let req = request(json!({
        "projectId": "p", "model": "wan_2_2", "mode": "video_bridge",
        "prompt": "connect", "sourceClipAssetId": "left", "bridgeRightClipAssetId": "right"
    }));
    let conditioning = build_extend_bridge_vace_conditioning(
        &req,
        1,
        1,
        5,
        vec![anchor(10)],
        Some(vec![anchor(90)]),
    )
    .expect("bridge conditioning builds");
    match &conditioning[0] {
        Conditioning::ControlClip { frames, mask, .. } => {
            assert_eq!(frames.len(), 5);
            // Left end kept, gap generated, right end kept.
            assert_eq!((frames[0].pixels[0], mask[0].pixels[0]), (10, 0));
            assert_eq!((frames[1].pixels[0], mask[1].pixels[0]), (128, 255));
            assert_eq!((frames[3].pixels[0], mask[3].pixels[0]), (128, 255));
            assert_eq!((frames[4].pixels[0], mask[4].pixels[0]), (90, 0));
        }
        other => panic!("expected ControlClip, got {other:?}"),
    }
    // video_bridge without a right clip is rejected.
    assert!(build_extend_bridge_vace_conditioning(&req, 1, 1, 5, vec![anchor(10)], None).is_err());
    // Anchors that leave no gap are rejected.
    assert!(build_extend_bridge_vace_conditioning(
        &req,
        1,
        1,
        5,
        vec![anchor(1), anchor(2), anchor(3)],
        Some(vec![anchor(4), anchor(5)]),
    )
    .is_err());
}

/// sc-3812 motion anchor: defaults to ~⅓ of the budget (halved per side for bridge), honors an
/// explicit `motionAnchorFrames`, and always clamps so ≥5 frames stay generatable.
#[cfg(target_os = "macos")]
#[test]
fn extend_anchor_frames_defaults_and_clamps() {
    let extend = request(json!({
        "projectId": "p", "model": "wan_2_2", "mode": "extend_clip", "prompt": "x"
    }));
    assert_eq!(extend_anchor_frames(&extend, 81), 27); // 81/3
    let bridge = request(json!({
        "projectId": "p", "model": "wan_2_2", "mode": "video_bridge", "prompt": "x"
    }));
    assert_eq!(extend_anchor_frames(&bridge, 81), 13); // (81/3)/2

    let explicit = request(json!({
        "projectId": "p", "model": "wan_2_2", "mode": "extend_clip", "prompt": "x",
        "advanced": { "motionAnchorFrames": 4 }
    }));
    assert_eq!(extend_anchor_frames(&explicit, 81), 4);

    // Over-budget request clamps so 5 frames remain to generate (81 - 5 = 76).
    let greedy = request(json!({
        "projectId": "p", "model": "wan_2_2", "mode": "extend_clip", "prompt": "x",
        "advanced": { "motionAnchorFrames": 999 }
    }));
    assert_eq!(extend_anchor_frames(&greedy, 81), 76);
    // Minimum-length clip still yields a usable anchor.
    assert_eq!(extend_anchor_frames(&extend, 5), 1);
}

/// `replacement_status_value` reports the honest mask/track provenance the sidecar folds in.
#[cfg(target_os = "macos")]
#[test]
fn replacement_status_reads_track_and_counts() {
    let track = json!({
        "id": "track_42",
        "status": { "maskState": "active", "personTrackingActive": true },
        "corrections": [ { "frameIndex": 0 }, { "frameIndex": 3 } ]
    });
    // 0.5 is exactly representable as f32 so the JSON widen to f64 is exact.
    let status = replacement_status_value(
        &track,
        "ignored",
        "segmentation",
        0.5,
        2,
        81,
        WAN_VACE_ADAPTER,
    );
    assert_eq!(status["personDetectionActive"], json!(true));
    assert_eq!(status["personTrackingActive"], json!(true));
    assert_eq!(status["replacementActive"], json!(true));
    assert_eq!(status["replacementAdapter"], json!("mlx_wan_vace"));
    assert_eq!(status["maskMode"], json!("segmentation"));
    assert_eq!(status["maskState"], json!("active"));
    assert_eq!(status["maskingStrength"], json!(0.5));
    assert_eq!(status["personTrackId"], json!("track_42"));
    assert_eq!(status["characterReferenceCount"], json!(2));
    assert_eq!(status["controlFrameCount"], json!(81));
    assert_eq!(status["usedCorrections"], json!(true));
    assert_eq!(status["correctionCount"], json!(2));
}

/// An assembled Wan-VACE snapshot dir if one is present (env override or the app-managed
/// default), else `None` so the real-weight smoke skips.
#[cfg(target_os = "macos")]
fn wan_vace_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("SCENEWORKS_MLX_WAN_VACE_DIR") {
        let path = PathBuf::from(dir.trim());
        if wan_vace_dir_is_complete(&path) {
            return Some(path);
        }
    }
    let home = std::env::var("HOME").ok()?;
    let path =
        PathBuf::from(home).join("Library/Application Support/SceneWorks/data/models/mlx/wan_vace");
    wan_vace_dir_is_complete(&path).then_some(path)
}

/// Real in-process Wan-VACE replace_person through the engine: load the assembled snapshot
/// and denoise a tiny 5-frame clip from a synthetic control clip (gray frames + a centered
/// box mask) + one reference, asserting frames come back RGB8-sized with streamed progress.
/// `#[ignore]` — the weights live outside CI; run manually on a Mac where the snapshot is
/// assembled (the real-Mac GPU parity gate, sc-3521).
#[cfg(target_os = "macos")]
#[ignore = "loads the real Wan-VACE snapshot; run manually on a Mac with it assembled"]
#[test]
fn wan_vace_real_weights() {
    let Some(model_dir) = wan_vace_dir() else {
        eprintln!("skipping wan_vace_real_weights: no assembled wan_vace snapshot found");
        return;
    };
    let (w, h) = (256u32, 256u32);
    let gray = || Image {
        width: w,
        height: h,
        pixels: vec![118u8; (w * h * 3) as usize],
    };
    let frames: Vec<Image> = (0..5).map(|_| gray()).collect();
    let masks: Vec<image::RgbImage> = (0..5)
        .map(|_| {
            crate::person_replace::box_mask(
                Some(&json!({ "x": 0.3, "y": 0.2, "width": 0.4, "height": 0.6 })),
                w,
                h,
            )
        })
        .collect();
    let conditioning =
        build_vace_conditioning(frames, masks, vec![gray()], 1.0, ReplacementMode::FaceOnly)
            .expect("conditioning builds");
    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id: "wan_vace",
        model_dir,
        conditioning,
        prompt: "a person walking, cinematic".to_owned(),
        width: w,
        height: h,
        frames: 5,
        fps: 16,
        steps: Some(8),
        seed: 7,
        control_scale: Some(1.0),
        ..VideoGenInput::default()
    };
    let cancel = CancelFlag::new();
    let mut steps = 0u32;
    let mut on_progress = |progress: Progress| {
        if let Progress::Step { .. } = progress {
            steps += 1;
        }
    };
    let decoded = run_video_generation(input, &cancel, &mut on_progress).expect("VACE generation");
    assert!(decoded.fps >= 1);
    assert!(decoded.audio.is_none(), "Wan-VACE emits no audio");
    assert!(steps > 0, "denoise progress streamed");
    assert!(decoded
        .frames
        .iter()
        .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize));
}

/// A Bernini MLX snapshot dir if present: env override (`SCENEWORKS_MLX_BERNINI_DIR`), then the
/// bring-up staging / cache dirs, then the app-managed default. `None` ⇒ the smoke skips.
#[cfg(target_os = "macos")]
fn bernini_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("SCENEWORKS_MLX_BERNINI_DIR") {
        let path = PathBuf::from(dir.trim());
        if path.join("config.json").is_file() {
            return Some(path);
        }
    }
    let home = std::env::var("HOME").ok()?;
    for rel in [
        ".cache/mlx-gen-models/bernini-mlx-upload",
        ".cache/mlx-gen-models/bernini_full_mlx_bf16",
        "Library/Application Support/SceneWorks/data/models/mlx/bernini",
    ] {
        let path = PathBuf::from(&home).join(rel);
        if path.join("config.json").is_file() {
            return Some(path);
        }
    }
    None
}

/// Test-only override for the quant tier a Bernini smoke loads (sc-4709): `SCENEWORKS_BERNINI_
/// SMOKE_QUANT` = `8` → Q8, `0` → bf16 (no quant), anything else / unset → Q4 (the committed
/// default). Lets the manual smokes profile peak memory at either tier without changing the
/// product default (e.g. capturing the Q8 video peak this story tracks).
#[cfg(target_os = "macos")]
fn bernini_smoke_quant() -> Option<Quant> {
    match std::env::var("SCENEWORKS_BERNINI_SMOKE_QUANT")
        .ok()
        .and_then(|v| v.trim().parse::<i64>().ok())
    {
        Some(bits) if bits <= 0 => None,
        Some(bits) if bits > 4 => Some(Quant::Q8),
        _ => Some(Quant::Q4),
    }
}

/// A test-only `usize`/`u32` env override, falling back to `default` when unset/unparseable.
#[cfg(target_os = "macos")]
fn bernini_smoke_u32(key: &str, default: u32) -> u32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(default)
}

/// Real in-process Bernini text-to-video through the WORKER registry path (epic 4699 / sc-4707):
/// `crate::inference_runtime::load("bernini")` (proves runtime-macos includes Bernini — the
/// "no generator registered" trap) → Q4 → a tiny t2v clip, asserting RGB8 frames
/// stream back with denoise progress. Also confirms the lean published `SceneWorks/bernini-mlx`
/// snapshot loads. `#[ignore]` — weights live outside CI; run on a Mac with the snapshot present.
/// The quant tier (`SCENEWORKS_BERNINI_SMOKE_QUANT`) and dims (`..._W`/`_H`/`_FRAMES`/`_STEPS`)
/// are env-overridable for memory profiling (sc-4709 Q8 peak); defaults reproduce the Q4 run.
#[cfg(target_os = "macos")]
#[ignore = "loads the real Bernini snapshot; run manually on a Mac with SceneWorks/bernini-mlx present"]
#[test]
fn bernini_t2v_real_weights() {
    let Some(model_dir) = bernini_dir() else {
        eprintln!("skipping bernini_t2v_real_weights: no Bernini MLX snapshot found");
        return;
    };
    let w = bernini_smoke_u32("SCENEWORKS_BERNINI_SMOKE_W", 832);
    let h = bernini_smoke_u32("SCENEWORKS_BERNINI_SMOKE_H", 480);
    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id: "bernini",
        model_dir,
        quant: bernini_smoke_quant(),
        prompt: "a golden retriever puppy running across a sunlit meadow, cinematic".to_owned(),
        width: w,
        height: h,
        frames: bernini_smoke_u32("SCENEWORKS_BERNINI_SMOKE_FRAMES", 17),
        fps: 16,
        steps: Some(bernini_smoke_u32("SCENEWORKS_BERNINI_SMOKE_STEPS", 20)),
        seed: 7,
        video_mode: Some("t2v".to_owned()),
        ..VideoGenInput::default()
    };
    let cancel = CancelFlag::new();
    let mut steps = 0u32;
    let mut on_progress = |progress: Progress| {
        if let Progress::Step { .. } = progress {
            steps += 1;
        }
    };
    let decoded =
        run_video_generation(input, &cancel, &mut on_progress).expect("bernini t2v generation");
    assert!(decoded.fps >= 1);
    assert!(steps > 0, "denoise progress streamed");
    assert!(!decoded.frames.is_empty(), "frames returned");
    assert!(decoded
        .frames
        .iter()
        .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize));
}

/// The SceneWorks mode → engine guidance-task mapping (sc-4703). Pure; runs in CI on Mac.
#[cfg(target_os = "macos")]
#[test]
fn bernini_engine_video_mode_maps_each_sceneworks_mode() {
    assert_eq!(bernini_engine_video_mode("text_to_video"), "t2v");
    assert_eq!(bernini_engine_video_mode("video_to_video"), "v2v");
    assert_eq!(bernini_engine_video_mode("reference_to_video"), "r2v");
    assert_eq!(
        bernini_engine_video_mode("reference_video_to_video"),
        "rv2v"
    );
    // Multi-source modes (sc-5425).
    assert_eq!(bernini_engine_video_mode("multi_video_to_video"), "mv2v");
    assert_eq!(bernini_engine_video_mode("ads2v"), "ads2v");
    // Unknown / unset falls back to plain text-to-video.
    assert_eq!(bernini_engine_video_mode("image_to_video"), "t2v");
    assert_eq!(bernini_engine_video_mode(""), "t2v");
}

/// Only the `bernini` catalog id routes to the Bernini engine (sc-4707). Other video
/// families (Wan/LTX/SVD/image-typed ids) are `None` so they keep their own routing.
#[cfg(target_os = "macos")]
#[test]
fn bernini_engine_id_maps_only_the_bernini_family() {
    assert_eq!(bernini_engine_id("bernini"), Some("bernini"));
    assert_eq!(bernini_engine_id("wan_2_2"), None);
    assert_eq!(bernini_engine_id("wan_2_2_t2v_14b"), None);
    assert_eq!(bernini_engine_id("ltx_2_3"), None);
    assert_eq!(bernini_engine_id("z_image_turbo"), None);
    assert_eq!(bernini_engine_id(""), None);
}

/// Bernini load quantization (sc-4709): Q4 is the default (the validated 64 GB-fitting tier),
/// `mlxQuantize` opts up to Q8 or down to bf16 (`<= 0`), and the control parses from a JSON
/// number or a string. The snapshot is ~93 GB at bf16 so a missing control NEVER means bf16.
#[cfg(target_os = "macos")]
#[test]
fn bernini_resolve_quant_defaults_q4_and_honors_override() {
    let quant = |advanced: Value| {
        resolve_bernini_quant(&request(json!({ "projectId": "p", "advanced": advanced })))
    };
    // No control → Q4 default (never bf16).
    assert!(matches!(quant(json!({})), Some(Quant::Q4)));
    // Explicit tiers (number).
    assert!(matches!(
        quant(json!({ "mlxQuantize": 4 })),
        Some(Quant::Q4)
    ));
    assert!(matches!(
        quant(json!({ "mlxQuantize": 8 })),
        Some(Quant::Q8)
    ));
    // `<= 0` opts into bf16 (no quantization) for power users with ample RAM.
    assert!(quant(json!({ "mlxQuantize": 0 })).is_none());
    assert!(quant(json!({ "mlxQuantize": -1 })).is_none());
    // String forms parse the same (the advanced map can carry stringly-typed values).
    assert!(matches!(
        quant(json!({ "mlxQuantize": "8" })),
        Some(Quant::Q8)
    ));
    assert!(matches!(
        quant(json!({ "mlxQuantize": " 4 " })),
        Some(Quant::Q4)
    ));
    assert!(quant(json!({ "mlxQuantize": "0" })).is_none());
    // A bits value between 4 and 8 rounds to the nearest supported tier (> 4 ⇒ Q8).
    assert!(matches!(
        quant(json!({ "mlxQuantize": 6 })),
        Some(Quant::Q8)
    ));
}

/// Raw-settings lineage captured on a real Bernini asset (sc-4709): the real-inference marker,
/// the catalog model id, the produced frame count / fps, the resolved engine guidance task
/// (`berniniTask`), and a pass-through of the user's advanced controls.
#[cfg(target_os = "macos")]
#[test]
fn bernini_raw_settings_capture_lineage_and_task() {
    let req = request(json!({
        "projectId": "p",
        "model": "bernini",
        "mode": "reference_video_to_video",
        "duration": 5,
        "fps": 16,
        "advanced": { "mlxQuantize": 8, "userKnob": "keep-me" }
    }));
    let raw = bernini_raw_settings(&req);
    let raw = raw.as_object().expect("raw settings is an object");
    assert_eq!(raw["realModelInference"], json!(true));
    assert_eq!(raw["model"], json!("bernini"));
    assert_eq!(raw["fps"], json!(req.fps));
    // No frameCount: this builder is exactly where the sc-12371 bug lived (it recorded
    // `request.frame_count()` = the raw 150 while `generate_bernini` rendered 149). The clip's
    // length is now stamped from the encoded frames at the funnel — see
    // `no_raw_settings_builder_records_its_own_frame_count`.
    assert!(raw.get("frameCount").is_none());
    // The SceneWorks mode resolved to its engine guidance task for observability/lineage.
    assert_eq!(raw["berniniTask"], json!("rv2v"));
    // The user's advanced controls survive verbatim (provenance).
    assert_eq!(raw["userKnob"], json!("keep-me"));
    assert_eq!(raw["mlxQuantize"], json!(8));
}

/// Bernini conditioning resolution enforces each editing/reference mode's required media
/// (sc-4703 / sc-4709), failing loudly BEFORE any IO when it is missing — defense in depth
/// behind the API-side validation. `text_to_video` needs none and resolves to empty
/// conditioning. The guards fire before touching the api / job / disk, so a minimal snapshot
/// suffices (mirrors `video_clip_conditioning_requires_ic_lora`).
#[cfg(target_os = "macos")]
#[tokio::test]
async fn bernini_conditioning_enforces_required_media() {
    // Offline: this builds a real `ApiClient`, and the guards under test are all that stand
    // between it and the network. Pinned so a regression that moves a guard AFTER the I/O fails
    // locally and loudly instead of dialing the real API/hub (sc-12380).
    let settings = offline_settings();
    let api = ApiClient::new(&settings);
    let job: JobSnapshot = serde_json::from_value(json!({
        "id": "job-bernini-1",
        "type": "video_generate",
        "status": "preparing",
        "projectId": "p",
        "projectName": "P",
        "payload": {},
        "result": {},
        "requestedGpu": "auto",
        "assignedGpu": null,
        "workerId": null,
        "progress": 0,
        "stage": "preparing",
        "message": "",
        "error": null,
        "etaSeconds": null,
        "attempts": 1,
        "cancelRequested": false,
        "createdAt": "2026-06-14T00:00:00Z",
        "updatedAt": "2026-06-14T00:00:00Z"
    }))
    .expect("job snapshot");
    let resolve = |mode: &str, extra: Value| {
        let mut payload = json!({ "projectId": "p", "model": "bernini", "prompt": "go" });
        payload
            .as_object_mut()
            .unwrap()
            .insert("mode".to_owned(), json!(mode));
        for (k, v) in extra.as_object().cloned().unwrap_or_default() {
            payload.as_object_mut().unwrap().insert(k, v);
        }
        let req = request(payload);
        let api = &api;
        let settings = &settings;
        let job = &job;
        async move { resolve_bernini_conditioning(api, settings, job, &req, Path::new("/tmp/p")).await }
    };

    // text_to_video needs no source media → empty conditioning, no IO.
    let t2v = resolve("text_to_video", json!({}))
        .await
        .expect("t2v resolves");
    assert!(t2v.is_empty(), "t2v needs no conditioning");

    // video_to_video / reference_video_to_video require a source clip.
    let v2v_err = resolve("video_to_video", json!({}))
        .await
        .unwrap_err()
        .to_string();
    assert!(
        v2v_err.contains("source clip"),
        "v2v missing-clip error: {v2v_err}"
    );
    let rv2v_err = resolve("reference_video_to_video", json!({}))
        .await
        .unwrap_err()
        .to_string();
    assert!(
        rv2v_err.contains("source clip"),
        "rv2v missing-clip error: {rv2v_err}"
    );

    // reference_to_video requires at least one reference image.
    let r2v_err = resolve("reference_to_video", json!({}))
        .await
        .unwrap_err()
        .to_string();
    assert!(
        r2v_err.contains("reference image"),
        "r2v missing-refs error: {r2v_err}"
    );
}

/// Real in-process Bernini editing/reference/multi-source video modes through the engine
/// (sc-4703 / sc-4709 / sc-5425): drive v2v (synthetic source clip → `VideoClip`), r2v
/// (synthetic reference → `MultiReference`), rv2v (both), mv2v (two source clips), and ads2v
/// (source clip + reference clip + reference), asserting each mode loads, consumes its
/// conditioning, and streams RGB8 frames. `#[ignore]` — weights live outside CI; run on a Mac
/// with the `SceneWorks/bernini-mlx` snapshot.
#[cfg(target_os = "macos")]
#[ignore = "loads the real Bernini snapshot; run manually on a Mac with SceneWorks/bernini-mlx present"]
#[test]
fn bernini_editing_reference_modes_real_weights() {
    let Some(model_dir) = bernini_dir() else {
        eprintln!("skipping bernini_editing_reference_modes_real_weights: no snapshot found");
        return;
    };
    let (w, h) = (256u32, 256u32);
    let frame = |shade: u8| Image {
        width: w,
        height: h,
        pixels: vec![shade; (w * h * 3) as usize],
    };
    // Two 5-frame synthetic source clips and one synthetic subject reference.
    let clip: Vec<Image> = (0..5).map(|i| frame(60 + i * 12)).collect();
    let clip_b: Vec<Image> = (0..5).map(|i| frame(40 + i * 16)).collect();
    let reference = frame(150);
    let video_clip = |frames: Vec<Image>| Conditioning::VideoClip {
        frames,
        frame_idx: 0,
        strength: 1.0,
    };

    let cases: &[(&str, Vec<Conditioning>)] = &[
        ("v2v", vec![video_clip(clip.clone())]),
        (
            "r2v",
            vec![Conditioning::MultiReference {
                images: vec![reference.clone()],
            }],
        ),
        (
            "rv2v",
            vec![
                video_clip(clip.clone()),
                Conditioning::MultiReference {
                    images: vec![reference.clone()],
                },
            ],
        ),
        // mv2v: two source clips, no references.
        (
            "mv2v",
            vec![video_clip(clip.clone()), video_clip(clip_b.clone())],
        ),
        // ads2v: source clip + reference clip + reference image (videos first, then images).
        (
            "ads2v",
            vec![
                video_clip(clip.clone()),
                video_clip(clip_b.clone()),
                Conditioning::MultiReference {
                    images: vec![reference.clone()],
                },
            ],
        ),
    ];

    for (task, conditioning) in cases {
        let input = VideoGenInput {
            sampler: None,
            scheduler: None,
            engine_id: "bernini",
            model_dir: model_dir.clone(),
            quant: Some(Quant::Q4),
            conditioning: conditioning.clone(),
            prompt: "the subject walks through a neon-lit street, cinematic".to_owned(),
            width: w,
            height: h,
            frames: 5,
            fps: 16,
            steps: Some(8),
            seed: 11,
            video_mode: Some((*task).to_owned()),
            ..VideoGenInput::default()
        };
        let cancel = CancelFlag::new();
        let mut steps = 0u32;
        let mut on_progress = |progress: Progress| {
            if let Progress::Step { .. } = progress {
                steps += 1;
            }
        };
        let decoded = run_video_generation(input, &cancel, &mut on_progress)
            .unwrap_or_else(|error| panic!("bernini {task} generation: {error}"));
        assert!(steps > 0, "{task}: denoise progress streamed");
        assert!(!decoded.frames.is_empty(), "{task}: frames returned");
        assert!(
            decoded
                .frames
                .iter()
                .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize),
            "{task}: frames are RGB8-sized"
        );
    }
}

// ===================== SCAIL-2 validation (epic 5439 / sc-5450) =====================

/// Only the `scail2_14b` catalog id routes to the SCAIL-2 engine (sc-5448). Every other video
/// family (Wan/LTX/SVD/Bernini/image ids) is `None`, so they keep their own routing.
#[cfg(target_os = "macos")]
#[test]
fn scail2_engine_id_maps_only_the_scail2_family() {
    assert_eq!(scail2_engine_id("scail2_14b"), Some("scail2_14b"));
    assert_eq!(scail2_engine_id("bernini"), None);
    assert_eq!(scail2_engine_id("wan_2_2"), None);
    assert_eq!(scail2_engine_id("ltx_2_3"), None);
    assert_eq!(scail2_engine_id("scail2"), None);
    assert_eq!(scail2_engine_id(""), None);
}

/// The off-Mac resolver must consume the exact Model Manager q4/q8/bf16 directory, require both the
/// provider-owned complete layout and the packed marker, and never fall back from the user's tier.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_scail2_resolves_exact_model_manager_tier_fail_closed() {
    let _env = crate::test_env::EnvVars::set(&[
        ("HF_HUB_CACHE", ""),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", ""),
    ]);
    assert_eq!(
        sceneworks_core::mlx_tier_completeness::SCAIL2_TIER_FILES,
        runtime_cuda::providers::scail2::SHARED_TIER_FILES,
        "API/MLX completeness and the pinned candle provider must require identical package files"
    );
    let data = tempfile::Builder::new()
        .prefix("sw_candle_scail2_shared_")
        .tempdir()
        .expect("temp dir");
    // SW-7285: off-Mac the packed q4/q8 tiers install from the catalog's Candle-native GGML twin,
    // so the Model Manager snapshot this resolver reads is the twin row's.
    let twin = crate::platform_tier_roots::tier_source(
        &crate::JsonObject::new(),
        "scail2_14b",
        "q4",
        SCAIL2_REPO,
    )
    .expect("scail2 q4 is twinned off-Mac");
    assert_eq!(twin.repo, "SceneWorks/scail2-candle");
    let snapshot = huggingface_repo_cache_path(data.path(), &twin.repo)
        .expect("repo cache path")
        .join("snapshots")
        .join(&twin.revision);
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..crate::test_env::offline_settings()
    };

    let write_complete_tier = |tier: Scail2CandleTier, marker: Value| {
        let path = snapshot.join(tier.key());
        std::fs::create_dir_all(&path).unwrap();
        for file in runtime_cuda::providers::scail2::SHARED_TIER_FILES {
            std::fs::write(path.join(file), b"").unwrap();
        }
        std::fs::write(
            path.join("config.json"),
            serde_json::to_vec(&marker).unwrap(),
        )
        .unwrap();
        path
    };

    // A directory or one plausible tensor is not an install. Missing any provider-required file
    // must keep routing closed and name Model Manager as the repair path.
    let incomplete_q4 = snapshot.join("q4");
    std::fs::create_dir_all(&incomplete_q4).unwrap();
    std::fs::write(incomplete_q4.join("dit.safetensors"), b"").unwrap();
    let error = resolve_managed_candle_scail2_model(&settings, Scail2CandleTier::Q4)
        .unwrap_err()
        .to_string();
    assert!(error.contains("Model Manager"), "got: {error}");
    assert!(error.contains("q4"), "got: {error}");

    let q4 = write_complete_tier(
        Scail2CandleTier::Q4,
        json!({ "quantization": { "bits": 4, "storage": "ggml" } }),
    );
    assert_eq!(
        resolve_managed_candle_scail2_model(&settings, Scail2CandleTier::Q4)
            .unwrap()
            .model_dir,
        q4
    );
    assert_eq!(
        resolve_managed_candle_scail2_model(&settings, Scail2CandleTier::Q4)
            .unwrap()
            .tier,
        Scail2CandleTier::Q4
    );

    let q8 = write_complete_tier(
        Scail2CandleTier::Q8,
        json!({ "quantization": { "bits": 8, "storage": "ggml" } }),
    );
    assert_eq!(
        resolve_managed_candle_scail2_model(&settings, Scail2CandleTier::Q8)
            .unwrap()
            .model_dir,
        q8
    );

    // q8 must not use a complete q4 tier. The selector's marker is checked independently of
    // directory name so a mixed or copied package cannot be misreported as q8.
    std::fs::write(
        q8.join("config.json"),
        serde_json::to_vec(&json!({ "quantization": { "bits": 4, "storage": "ggml" } })).unwrap(),
    )
    .unwrap();
    let mixed = resolve_managed_candle_scail2_model(&settings, Scail2CandleTier::Q8)
        .unwrap_err()
        .to_string();
    assert!(mixed.contains("q8"), "got: {mixed}");
    assert!(mixed.contains("No q4/q8 fallback"), "got: {mixed}");
    std::fs::write(
        q8.join("config.json"),
        serde_json::to_vec(&json!({ "quantization": { "bits": 8, "storage": "ggml" } })).unwrap(),
    )
    .unwrap();

    std::fs::remove_file(q8.join("t5_encoder.safetensors")).unwrap();
    let partial = resolve_managed_candle_scail2_model(&settings, Scail2CandleTier::Q8)
        .unwrap_err()
        .to_string();
    assert!(partial.contains("q8"), "got: {partial}");
    assert!(partial.contains("No q4/q8 fallback"), "got: {partial}");
}

/// Existing manually assembled candle snapshots remain a compatibility fallback, but only when the
/// provider accepts their complete legacy component shape.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_scail2_preserves_complete_legacy_layout_only() {
    let _env = crate::test_env::EnvVars::set(&[
        ("HF_HUB_CACHE", ""),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", ""),
    ]);
    let data = tempfile::Builder::new()
        .prefix("sw_candle_scail2_legacy_")
        .tempdir()
        .expect("temp dir");
    let legacy = data.path().join("models").join("candle").join("scail2");
    for component in ["transformer", "text_encoder", "vae", "clip", "tokenizer"] {
        std::fs::create_dir_all(legacy.join(component)).unwrap();
    }
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    assert!(resolve_managed_candle_scail2_model(&settings, Scail2CandleTier::Bf16).is_err());

    std::fs::write(legacy.join("tokenizer/tokenizer.json"), b"").unwrap();
    assert_eq!(
        resolve_managed_candle_scail2_model(&settings, Scail2CandleTier::Bf16)
            .unwrap()
            .model_dir,
        legacy
    );
    assert!(
        resolve_managed_candle_scail2_model(&settings, Scail2CandleTier::Q4).is_err(),
        "a legacy dense tree must never satisfy a packed q4 request"
    );
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_scail2_tier_selector_is_exact_and_adapter_safe() {
    let request_with = |advanced: Value| request(json!({ "projectId": "p", "advanced": advanced }));
    assert_eq!(
        resolve_candle_scail2_tier(&request_with(json!({})), false).unwrap(),
        Scail2CandleTier::Bf16,
        "the off-Mac default remains the established dense baseline"
    );
    assert_eq!(
        resolve_candle_scail2_tier(&request_with(json!({ "mlxQuantize": 4 })), false).unwrap(),
        Scail2CandleTier::Q4
    );
    assert_eq!(
        resolve_candle_scail2_tier(&request_with(json!({ "mlxQuantize": "8" })), false).unwrap(),
        Scail2CandleTier::Q8
    );
    assert_eq!(
        resolve_candle_scail2_tier(&request_with(json!({ "mlxQuantize": 0 })), false).unwrap(),
        Scail2CandleTier::Bf16
    );
    assert_eq!(
        resolve_candle_scail2_tier(&request_with(json!({})), true).unwrap(),
        Scail2CandleTier::Bf16,
        "adapter-bearing default requests retain the valid dense flow"
    );
    for value in [json!("q8"), json!(4.0)] {
        let payload = json!({ "projectId": "p", "advanced": { "mlxQuantize": value } });
        let payload = payload.as_object().unwrap();
        assert!(VideoRequest::from_resolved(payload, payload).is_err());
    }
    // SW-7185: a bit count admission reads as q8 is bound to the q8 tier the binding froze.
    assert_eq!(
        resolve_candle_scail2_tier(&request_with(json!({ "mlxQuantize": 6 })), false).unwrap(),
        Scail2CandleTier::Q8
    );
    let adapter_error =
        resolve_candle_scail2_tier(&request_with(json!({ "mlxQuantize": 8 })), true)
            .unwrap_err()
            .to_string();
    assert!(
        adapter_error.contains("cannot merge adapters"),
        "{adapter_error}"
    );
    assert!(adapter_error.contains("bf16"), "{adapter_error}");
}

/// SCAIL-2 load quantization (sc-5450): Q4 is the default (the validated ~16 GB tier),
/// `mlxQuantize` opts up to Q8 or down to bf16 (`<= 0`), parsing a JSON number or string. The
/// bf16 snapshot is ~47 GB so a missing control NEVER means bf16. Mirrors the Bernini quant test.
#[cfg(target_os = "macos")]
#[test]
fn scail2_resolve_quant_defaults_q4_and_honors_override() {
    let quant = |advanced: Value| {
        resolve_scail2_quant(&request(json!({ "projectId": "p", "advanced": advanced })))
    };
    assert!(matches!(quant(json!({})), Some(Quant::Q4)));
    assert!(matches!(
        quant(json!({ "mlxQuantize": 4 })),
        Some(Quant::Q4)
    ));
    assert!(matches!(
        quant(json!({ "mlxQuantize": 8 })),
        Some(Quant::Q8)
    ));
    assert!(quant(json!({ "mlxQuantize": 0 })).is_none());
    assert!(quant(json!({ "mlxQuantize": -1 })).is_none());
    // String forms parse the same; a tier between 4 and 8 rounds up to Q8.
    assert!(matches!(
        quant(json!({ "mlxQuantize": "8" })),
        Some(Quant::Q8)
    ));
    assert!(matches!(
        quant(json!({ "mlxQuantize": " 4 " })),
        Some(Quant::Q4)
    ));
    assert!(quant(json!({ "mlxQuantize": "0" })).is_none());
    assert!(matches!(
        quant(json!({ "mlxQuantize": 6 })),
        Some(Quant::Q8)
    ));
}

/// Raw-settings lineage on a real SCAIL-2 asset (sc-5450): the real-inference marker, the catalog
/// model id, the produced frame count / fps, the resolved engine task (`scail2Task`), and a
/// pass-through of the user's advanced controls. `replace_person` → "replacement",
/// `animate_character` → "animation".
#[cfg(target_os = "macos")]
#[test]
fn scail2_raw_settings_capture_lineage_and_task() {
    let raw_for = |mode: &str| {
        let req = request(json!({
            "projectId": "p",
            "model": "scail2_14b",
            "mode": mode,
            "duration": 5,
            "fps": 16,
            "advanced": { "mlxQuantize": 4, "userKnob": "keep-me" }
        }));
        let raw = scail2_raw_settings(&req, false);
        (raw, req)
    };
    let (raw, req) = raw_for("animate_character");
    let raw = raw.as_object().expect("raw settings is an object");
    assert_eq!(raw["realModelInference"], json!(true));
    assert_eq!(raw["model"], json!("scail2_14b"));
    assert_eq!(raw["fps"], json!(req.fps));
    // No frameCount — the other half of the sc-12371 bug (recorded the raw count while
    // `generate_scail2` rendered the Wan stride). Stamped at the funnel now.
    assert!(raw.get("frameCount").is_none());
    assert_eq!(raw["scail2Task"], json!("animation"));
    assert_eq!(raw["userKnob"], json!("keep-me"));
    // No lightning LoRA ⇒ no effective-recipe override recorded (engine quality defaults stand).
    assert!(raw.get("scail2Lightning").is_none());
    assert!(raw.get("effectiveSteps").is_none());
    // replace_person resolves to the replacement task (flips the engine replace_flag).
    let (raw_replace, _) = raw_for("replace_person");
    assert_eq!(raw_replace["scail2Task"], json!("replacement"));
}

/// The lightx2v lightning toggle (sc-5700): selecting a diff-patch LoRA applies the step-distill
/// recipe — 8 steps, CFG off (guidance 1.0), scheduler shift 1.0 — with an explicit user step
/// count still honored, and the effective recipe is recorded on the asset. Without lightning the
/// sampling is all-`None` (the engine's quality defaults stand, unchanged).
#[cfg(target_os = "macos")]
#[test]
fn scail2_lightning_recipe_overrides_sampling_and_records() {
    let req = request(json!({
        "projectId": "p", "model": "scail2_14b", "mode": "animate_character",
        "duration": 5, "fps": 16, "advanced": {}
    }));
    // Non-lightning: untouched (engine defaults).
    assert_eq!(scail2_sampling(&req, false), (None, None, None));
    // Lightning: CFG off + shift 1.0 forced, steps default 8.
    assert_eq!(
        scail2_sampling(&req, true),
        (Some(8), Some(1.0), Some(1.0)),
        "lightning applies the 8-step CFG-off recipe"
    );
    // An explicit step count overrides the accelerator default.
    let req_steps = request(json!({
        "projectId": "p", "model": "scail2_14b", "mode": "animate_character",
        "duration": 5, "fps": 16, "advanced": { "steps": 4 }
    }));
    assert_eq!(
        scail2_sampling(&req_steps, true),
        (Some(4), Some(1.0), Some(1.0))
    );
    let experimental = request(json!({
        "projectId": "p", "model": "scail2_14b", "mode": "animate_character",
        "advanced": { "steps": 6, "guidanceScale": 1.5, "schedulerShift": 18.375 }
    }));
    for lightning in [false, true] {
        assert_eq!(
            scail2_sampling(&experimental, lightning),
            (Some(6), Some(1.5), Some(18.375))
        );
    }
    // The effective recipe is recorded for observability when lightning is active.
    let raw = scail2_raw_settings(&req, true);
    let raw = raw.as_object().unwrap();
    assert_eq!(raw["scail2Lightning"], json!(true));
    assert_eq!(raw["effectiveSteps"], json!(8));
    assert_eq!(raw["effectiveGuidanceScale"], json!(1.0));
    assert_eq!(raw["effectiveSchedulerShift"], json!(1.0));
}

/// SCAIL-2 conditioning resolution fails loudly BEFORE any IO when its required media is missing
/// (sc-5450 — defense in depth behind the API-side validation): `animate_character` needs a
/// reference character image, and the integrated `replace_person` backend needs a person track.
/// Both guards fire before touching the api / job / disk, so a minimal job suffices.
#[cfg(target_os = "macos")]
#[tokio::test]
async fn scail2_conditioning_guards_fire_before_io() {
    // "before_io" is the whole claim of this test — `offline_settings` is what makes a broken
    // claim fail locally rather than reach the real API/hub (sc-12380).
    let settings = offline_settings();
    let api = ApiClient::new(&settings);
    let job: JobSnapshot = serde_json::from_value(json!({
        "id": "job-scail2-1",
        "type": "video_generate",
        "status": "preparing",
        "projectId": "p",
        "projectName": "P",
        "payload": {},
        "result": {},
        "requestedGpu": "auto",
        "assignedGpu": null,
        "workerId": null,
        "progress": 0,
        "stage": "preparing",
        "message": "",
        "error": null,
        "etaSeconds": null,
        "attempts": 1,
        "cancelRequested": false,
        "createdAt": "2026-06-14T00:00:00Z",
        "updatedAt": "2026-06-14T00:00:00Z"
    }))
    .expect("job snapshot");

    // animate_character with no reference image / source asset → reference guard.
    let animate_req = request(json!({
        "projectId": "p", "model": "scail2_14b", "mode": "animate_character", "prompt": "go"
    }));
    let animate_err =
        resolve_scail2_conditioning(&api, &settings, &job, &animate_req, Path::new("/tmp/p"))
            .await
            .unwrap_err()
            .to_string();
    assert!(
        animate_err.contains("reference character image"),
        "animate missing-reference error: {animate_err}"
    );

    // replace_person with no person track → person-track guard.
    let replace_req = request(json!({
        "projectId": "p", "model": "scail2_14b", "mode": "replace_person", "prompt": "go"
    }));
    let replace_err = resolve_scail2_replace_conditioning(
        &api,
        &settings,
        &job,
        &replace_req,
        Path::new("/tmp/p"),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(
        replace_err.contains("person track"),
        "replace missing-track error: {replace_err}"
    );
}

/// One shared assembler is the parity boundary for both MLX and Candle. It must retain every
/// reference's own mask and caller order, reject the missing-pair and seven-reference cases, and
/// never substitute the image-only generic MultiReference carrier.
#[cfg(native_lane)]
#[test]
fn scail2_multi_reference_conditioning_is_ordered_paired_and_bounded() {
    let image = |shade| Image {
        width: 1,
        height: 1,
        pixels: vec![shade, shade, shade],
    };
    let driving = vec![image(200)];
    let driving_mask = vec![image(201)];

    for count in [1usize, 2, 6] {
        let pairs: Vec<_> = (0..count)
            .map(|index| (image(index as u8), image(index as u8 + 32)))
            .collect();
        let conditioning = super::scail2::scail2_animate_conditioning(
            pairs,
            driving.clone(),
            driving_mask.clone(),
        )
        .expect("1–6 reference/mask pairs must be valid");
        assert_eq!(conditioning.len(), count * 2 + 1);
        for index in 0..count {
            match &conditioning[index * 2] {
                Conditioning::Reference { image, strength } => {
                    assert_eq!(
                        image.pixels[0], index as u8,
                        "reference {index} keeps its order"
                    );
                    assert_eq!(*strength, None);
                }
                other => panic!("entry {} must be Reference, got {other:?}", index * 2),
            }
            match &conditioning[index * 2 + 1] {
                Conditioning::Mask { image } => assert_eq!(
                    image.pixels[0],
                    index as u8 + 32,
                    "reference {index} must retain its own mask"
                ),
                other => panic!("entry {} must be Mask, got {other:?}", index * 2 + 1),
            }
        }
        assert!(matches!(
            conditioning.last(),
            Some(Conditioning::ControlClip { .. })
        ));
        assert!(
            !conditioning
                .iter()
                .any(|item| matches!(item, Conditioning::MultiReference { .. })),
            "SCAIL-2 must never emit bare image-only MultiReference conditioning"
        );
    }

    let empty =
        super::scail2::scail2_animate_conditioning(vec![], driving.clone(), driving_mask.clone())
            .expect_err("a missing reference/mask pair must fail before engine dispatch")
            .to_string();
    assert!(
        empty.contains("at least one reference character"),
        "got: {empty}"
    );
    let seven = super::scail2::scail2_animate_conditioning(
        (0..7)
            .map(|index| (image(index), image(index + 32)))
            .collect(),
        driving,
        driving_mask,
    )
    .expect_err("a seventh pair must not be silently dropped")
    .to_string();
    assert!(
        seven.contains("at most 6 reference characters"),
        "got: {seven}"
    );
}

/// Cancellation is checked at each reference boundary, so a user cancellation after one masked
/// reference cannot continue into later character segmentation.
#[cfg(native_lane)]
#[test]
fn scail2_multi_reference_segmentation_stops_between_references_on_cancel() {
    let image = |shade| Image {
        width: 1,
        height: 1,
        pixels: vec![shade, shade, shade],
    };
    let cancel = CancelFlag::new();
    let mut seen = Vec::new();
    let result = super::scail2::segment_scail2_references(
        vec![image(1), image(2)],
        &cancel,
        |reference, _| {
            seen.push(reference.pixels[0]);
            cancel.cancel();
            Ok(image(reference.pixels[0] + 32))
        },
    );
    assert!(
        matches!(result, Err(WorkerError::Canceled(_))),
        "got: {result:?}"
    );
    assert_eq!(
        seen,
        vec![1],
        "the second reference must not begin after cancellation"
    );
}

/// Loading every requested reference fails closed before segmentation if one asset has disappeared;
/// a missing second character must not result in the first character being rendered by itself.
#[cfg(native_lane)]
#[test]
fn scail2_missing_reference_asset_fails_before_masking() {
    let data_dir = tempfile::tempdir().expect("data dir creates");
    let project_dir = tempfile::tempdir().expect("project dir creates");
    let error = crate::image_jobs::load_reference_image(
        data_dir.path(),
        "project-scail2",
        "missing-second-character",
        project_dir.path(),
    )
    .expect_err("a missing ordered reference asset must stop the job")
    .to_string();
    assert!(
        error.contains("reference asset missing-second-character"),
        "missing asset error must identify the rejected reference, got: {error}"
    );
}

/// Both backend-specific resolvers must enter the same paired-reference helper. This source-level
/// contract runs even in a lightweight build that does not link MLX or Candle.
#[test]
fn scail2_multi_reference_resolvers_stay_backend_parity_twins() {
    const MLX: &str = include_str!("scail2.rs");
    const CANDLE: &str = include_str!("candle.rs");
    for (backend, source) in [("MLX", MLX), ("Candle", CANDLE)] {
        assert!(
            source.contains("segment_scail2_references(references, &flag"),
            "{backend} must independently segment every ordered reference through the shared helper"
        );
        assert!(
            source.contains("MAX_SCAIL2_REFERENCE_CHARACTERS"),
            "{backend} must reject a seventh reference even for legacy/retry payloads"
        );
    }
}

/// A SCAIL-2 MLX snapshot dir if present: env override (`SCENEWORKS_MLX_SCAIL2_DIR`), then the
/// bring-up convert/staging dirs, then the app-managed default. `None` ⇒ the smoke skips.
#[cfg(target_os = "macos")]
fn scail2_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("SCENEWORKS_MLX_SCAIL2_DIR") {
        let path = PathBuf::from(dir.trim());
        if path.join("config.json").is_file() {
            return Some(path);
        }
    }
    let home = std::env::var("HOME").ok()?;
    for rel in [
        ".cache/scail2-mlx-convert",
        ".cache/mlx-gen-models/scail2-mlx-upload",
        "Library/Application Support/SceneWorks/data/models/mlx/scail2",
    ] {
        let path = PathBuf::from(&home).join(rel);
        if path.join("config.json").is_file() {
            return Some(path);
        }
    }
    None
}

/// A synthetic SCAIL-2 color-coded mask: a centered blue rectangle (person 0) on a solid `bg`,
/// matching the engine's 7-class color scheme (only the chromatic channels matter, not the exact
/// silhouette — the smoke proves the engine consumes the shape and streams frames, not parity).
#[cfg(target_os = "macos")]
fn scail2_smoke_color_mask(w: u32, h: u32, bg: [u8; 3]) -> Image {
    let (wu, hu) = (w as usize, h as usize);
    let mut px = vec![0u8; wu * hu * 3];
    for chunk in px.as_chunks_mut::<3>().0 {
        chunk.copy_from_slice(&bg);
    }
    for y in (hu / 4)..(3 * hu / 4) {
        for x in (wu / 4)..(3 * wu / 4) {
            let o = (y * wu + x) * 3;
            px[o..o + 3].copy_from_slice(&crate::scail2_masks::PALETTE[0]);
        }
    }
    Image {
        width: w,
        height: h,
        pixels: px,
    }
}

/// Real in-process SCAIL-2 through the WORKER registry path (epic 5439 / sc-5450): drive both
/// engine tasks — `animation` (standalone `animate_character`) and `replacement` (cross-identity
/// `replace_person`) — with a synthetic reference + color mask + driving clip + per-frame color
/// masks, asserting each `video_mode` loads via `crate::inference_runtime::load("scail2_14b")`
/// (proving runtime-macos includes SCAIL-2 — the "no generator registered"
/// trap), consumes the conditioning, and streams RGB8 frames with denoise progress. The driving
/// background follows the replacement convention (animation → black, replacement → white).
/// `#[ignore]` — the ~47 GB snapshot lives outside CI; run manually on a Mac where it is present
/// (Q4 ≈ 16 GB peak). The bg conventions mirror `scail2_masks` (sc-5448 / sc-5452).
#[cfg(target_os = "macos")]
#[ignore = "loads the real SCAIL-2 snapshot (~47 GB); run manually on a Mac where the scail2 weights are present"]
#[test]
fn scail2_animation_and_replacement_real_weights() {
    let Some(model_dir) = scail2_dir() else {
        eprintln!("skipping scail2_animation_and_replacement_real_weights: no snapshot found");
        return;
    };
    let (w, h) = (256u32, 256u32);
    let frame = |shade: u8| Image {
        width: w,
        height: h,
        pixels: vec![shade; (w * h * 3) as usize],
    };
    // 5 driving frames → one clean VAE-aligned segment (the engine keeps ((T-1)/4)*4 + 1).
    let driving: Vec<Image> = (0..5).map(|i| frame(50 + i * 20)).collect();
    let reference = frame(160);

    // animation keeps the reference's world (driving bg black, ref bg white); cross-identity
    // replacement keeps the driving's world (driving bg white, ref bg black) — sc-5448 / sc-5452.
    for (task, driving_bg, reference_bg) in [
        (
            "animation",
            crate::scail2_masks::BG_BLACK,
            crate::scail2_masks::BG_WHITE,
        ),
        (
            "replacement",
            crate::scail2_masks::BG_WHITE,
            crate::scail2_masks::BG_BLACK,
        ),
    ] {
        let reference_mask = scail2_smoke_color_mask(w, h, reference_bg);
        let driving_masks: Vec<Image> = driving
            .iter()
            .map(|_| scail2_smoke_color_mask(w, h, driving_bg))
            .collect();
        let conditioning = vec![
            Conditioning::Reference {
                image: reference.clone(),
                strength: None,
            },
            Conditioning::Mask {
                image: reference_mask,
            },
            Conditioning::ControlClip {
                frames: driving.clone(),
                mask: driving_masks,
                masking_strength: 1.0,
                start_frame: 0,
                mode: ReplacementMode::default(),
            },
        ];
        let input = VideoGenInput {
            sampler: None,
            scheduler: None,
            engine_id: "scail2_14b",
            model_dir: model_dir.clone(),
            quant: Some(Quant::Q4),
            conditioning,
            prompt: "the character walks forward, cinematic".to_owned(),
            width: w,
            height: h,
            frames: 5,
            fps: 16,
            steps: Some(8),
            seed: 11,
            video_mode: Some(task.to_owned()),
            ..VideoGenInput::default()
        };
        let cancel = CancelFlag::new();
        let mut steps = 0u32;
        let mut on_progress = |progress: Progress| {
            if let Progress::Step { .. } = progress {
                steps += 1;
            }
        };
        let decoded = run_video_generation(input, &cancel, &mut on_progress)
            .unwrap_or_else(|error| panic!("scail2 {task} generation: {error}"));
        assert!(steps > 0, "{task}: denoise progress streamed");
        assert!(!decoded.frames.is_empty(), "{task}: frames returned");
        assert!(
            decoded
                .frames
                .iter()
                .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize),
            "{task}: frames are RGB8-sized"
        );
    }
}

/// Real in-process Wan-VACE extend/bridge through the engine (sc-3812): build the tier-C
/// control clip (real anchor frames pinned + a neutral generated span, no references) and run
/// the assembled snapshot, asserting RGB8 frames stream back. `#[ignore]` — the weights live
/// outside CI; run manually on a Mac with the snapshot assembled (the real-Mac gate; the A/B
/// vs the TI2V-5B single-frame path is the practical fidelity judge, sc-3800).
#[cfg(target_os = "macos")]
#[ignore = "loads the real Wan-VACE snapshot; run manually on a Mac with it assembled"]
#[test]
fn wan_vace_extend_bridge_real_weights() {
    let Some(model_dir) = wan_vace_dir() else {
        eprintln!("skipping wan_vace_extend_bridge_real_weights: no assembled snapshot found");
        return;
    };
    let (w, h) = (256u32, 256u32);
    // Two distinct real "source" frames as the extend motion anchor; the engine generates the
    // remaining 3 frames of the 5-frame budget over the neutral span.
    let anchor = |v: u8| Image {
        width: w,
        height: h,
        pixels: vec![v; (w * h * 3) as usize],
    };
    let req = request(json!({
        "projectId": "p", "model": "wan_2_2", "mode": "extend_clip",
        "prompt": "the camera keeps gliding forward, cinematic",
        "sourceClipAssetId": "clip_a"
    }));
    let conditioning =
        build_extend_bridge_vace_conditioning(&req, w, h, 5, vec![anchor(90), anchor(110)], None)
            .expect("extend conditioning builds");
    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id: "wan_vace",
        model_dir,
        conditioning,
        prompt: req.prompt.clone(),
        width: w,
        height: h,
        frames: 5,
        fps: 16,
        steps: Some(8),
        seed: 11,
        control_scale: Some(1.0),
        ..VideoGenInput::default()
    };
    let cancel = CancelFlag::new();
    let mut steps = 0u32;
    let mut on_progress = |progress: Progress| {
        if let Progress::Step { .. } = progress {
            steps += 1;
        }
    };
    let decoded =
        run_video_generation(input, &cancel, &mut on_progress).expect("VACE extend generation");
    assert_eq!(decoded.frames.len(), 5);
    assert!(decoded.audio.is_none(), "Wan-VACE emits no audio");
    assert!(steps > 0, "denoise progress streamed");
    assert!(decoded
        .frames
        .iter()
        .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize));
}

/// Wan model-id → engine-id mapping + the family predicates that drive routing.
#[cfg(target_os = "macos")]
#[test]
fn wan_engine_id_maps_the_three_models() {
    assert_eq!(wan_engine_id("wan_2_2"), Some("wan2_2_ti2v_5b"));
    assert_eq!(wan_engine_id("wan_2_2_t2v_14b"), Some("wan2_2_t2v_14b"));
    assert_eq!(wan_engine_id("wan_2_2_i2v_14b"), Some("wan2_2_i2v_14b"));
    assert_eq!(wan_engine_id("ltx_2_3"), None);
    assert_eq!(wan_engine_id("z_image_turbo"), None);
    // sc-3459: VACE-Fun is a replace_person/control engine, NOT a base Wan T2V/I2V engine —
    // it must stay out of `wan_engine_id` so a replace_person job routes to `generate_wan_vace_fun`
    // (the dual-expert `wan2_2_vace_fun_14b` engine), never the base txt/img→video path.
    assert_eq!(wan_engine_id("wan_2_2_vace_fun_14b"), None);
}

/// sc-20686: the MLX Wan-family load quantization is the provider crate's `product_load` decision
/// (the single source the Metal campaign loads through): VACE-Fun defaults to Q4, `wan_vace` stays
/// dense, and a packed Wan tier never requantizes while a flat root takes the pick.
#[cfg(target_os = "macos")]
#[test]
fn wan_load_quant_is_the_product_decision() {
    let absent = request(json!({ "projectId": "p" }));
    let q8 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 8 } }));
    let quant = |engine_id, request, packed| wan_load_quant(engine_id, request, packed).unwrap();
    assert_eq!(
        quant("wan2_2_vace_fun_14b", &absent, false),
        Some(Quant::Q4)
    );
    assert_eq!(quant("wan2_2_vace_fun_14b", &q8, false), Some(Quant::Q8));
    assert_eq!(quant("wan_vace", &absent, false), None);
    assert_eq!(quant("wan_vace", &q8, false), Some(Quant::Q8));
    assert_eq!(quant("wan2_2_t2v_14b", &q8, true), None);
    assert_eq!(quant("wan2_2_t2v_14b", &q8, false), Some(Quant::Q8));
    assert!(wan_load_quant("ltx_2_3", &absent, false).is_err());
}

/// Per-model sampling (sc-4997 / sc-10047): with the Lightning toggle on (the default) both A14B
/// MoE models (T2V + I2V) force the 4-step Lightning preset (CFG off); the dense 5B honors an
/// explicit user `steps`/`guidanceScale` and otherwise applies the interim default with CFG retained.
#[cfg(target_os = "macos")]
#[test]
fn wan_sampling_overrides_both_14b_and_5b_interim() {
    let req = request(json!({ "projectId": "p" }));
    // Both A14B MoE models default to Lightning on → forced 4-step / guide 1.0.
    assert_eq!(wan_sampling("wan2_2_t2v_14b", &req), (Some(4), Some(1.0)));
    assert_eq!(wan_sampling("wan2_2_i2v_14b", &req), (Some(4), Some(1.0)));
    // 5B, no override → interim default steps, CFG left to the engine (None ⇒ guide 5.0).
    assert_eq!(
        wan_sampling("wan2_2_ti2v_5b", &req),
        (Some(WAN5B_INTERIM_STEPS), None)
    );
    // 5B honors an explicit user steps + guidanceScale (e.g. the ComfyUI fast settings).
    let over = request(json!({
        "projectId": "p", "advanced": { "steps": 6, "guidanceScale": 1.0 }
    }));
    assert_eq!(wan_sampling("wan2_2_ti2v_5b", &over), (Some(6), Some(1.0)));
    // The 14B Lightning preset (toggle on) ignores user steps/guidance — the distill forces 4/1.0.
    assert_eq!(wan_sampling("wan2_2_t2v_14b", &over), (Some(4), Some(1.0)));
    assert_eq!(wan_sampling("wan2_2_i2v_14b", &over), (Some(4), Some(1.0)));
}

/// sc-10047: `wan_lightning_on` — default-on toggle. Absent / explicit `true` on an A14B MoE model
/// ⇒ on; explicit `false` ⇒ off; the dense 5B and any non-Wan engine are never Lightning.
#[cfg(target_os = "macos")]
#[test]
fn wan_lightning_on_defaults_on_for_a14b_and_honors_toggle() {
    let absent = request(json!({ "projectId": "p" }));
    // A14B MoE: absent ⇒ default-on (backward compatible with the prior always-on behavior).
    assert!(wan_lightning_on("wan2_2_t2v_14b", &absent));
    assert!(wan_lightning_on("wan2_2_i2v_14b", &absent));
    // Explicit true ⇒ on.
    let on = request(json!({ "projectId": "p", "advanced": { "lightning": true } }));
    assert!(wan_lightning_on("wan2_2_t2v_14b", &on));
    assert!(wan_lightning_on("wan2_2_i2v_14b", &on));
    // Explicit false ⇒ off.
    let off = request(json!({ "projectId": "p", "advanced": { "lightning": false } }));
    assert!(!wan_lightning_on("wan2_2_t2v_14b", &off));
    assert!(!wan_lightning_on("wan2_2_i2v_14b", &off));
    // The dense 5B and non-Wan engines are never Lightning regardless of the flag.
    assert!(!wan_lightning_on("wan2_2_ti2v_5b", &absent));
    assert!(!wan_lightning_on("wan2_2_ti2v_5b", &on));
    assert!(!wan_lightning_on("some_other_engine", &on));
}

/// sc-10047: with the Lightning toggle OFF, the A14B MoE models run the native multi-step CFG
/// recipe — honor an explicit user `steps`/`guidanceScale`, else `None` so the engine's config.json
/// A14B non-distill defaults (40 steps, dual CFG) stand. 5B is unaffected by the toggle.
#[cfg(target_os = "macos")]
#[test]
fn wan_sampling_toggle_off_runs_native_multistep_cfg() {
    // Toggle off, no user override → (None, None): the engine's A14B non-distill defaults stand.
    let off = request(json!({ "projectId": "p", "advanced": { "lightning": false } }));
    assert_eq!(wan_sampling("wan2_2_t2v_14b", &off), (None, None));
    assert_eq!(wan_sampling("wan2_2_i2v_14b", &off), (None, None));
    // Toggle off, user override → honored (multi-step + CFG on).
    let off_over = request(json!({
        "projectId": "p",
        "advanced": { "lightning": false, "steps": 30, "guidanceScale": 4.0 }
    }));
    assert_eq!(
        wan_sampling("wan2_2_t2v_14b", &off_over),
        (Some(30), Some(4.0))
    );
    assert_eq!(
        wan_sampling("wan2_2_i2v_14b", &off_over),
        (Some(30), Some(4.0))
    );
    // Toggle on with the same overrides → still the forced 4-step Lightning preset.
    let on_over = request(json!({
        "projectId": "p",
        "advanced": { "lightning": true, "steps": 30, "guidanceScale": 4.0 }
    }));
    assert_eq!(
        wan_sampling("wan2_2_t2v_14b", &on_over),
        (Some(4), Some(4.0))
    );
    // 5B ignores the lightning flag entirely (no toggle) — interim default steps still apply.
    let five_b = request(json!({ "projectId": "p", "advanced": { "lightning": false } }));
    assert_eq!(
        wan_sampling("wan2_2_ti2v_5b", &five_b),
        (Some(WAN5B_INTERIM_STEPS), None)
    );
}

/// `advanced.mlxQuantize` maps to a quant level; absent → dense / engine-resolved.
#[cfg(target_os = "macos")]
#[test]
fn wan_quant_maps_mlx_quantize() {
    let q4 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 4 } }));
    assert_eq!(resolve_wan_quant(&q4), Some(Quant::Q4));
    let q8 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 8 } }));
    assert_eq!(resolve_wan_quant(&q8), Some(Quant::Q8));
    let dense = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 0 } }));
    assert_eq!(resolve_wan_quant(&dense), None);
    let absent = request(json!({ "projectId": "p" }));
    assert_eq!(resolve_wan_quant(&absent), None);
}

/// Write the six files that make a Wan2.2 A14B tier subdir COMPLETE
/// ([`wan_tier_is_complete`]), so [`wan_tier_subdir`] treats it as present.
#[cfg(target_os = "macos")]
fn write_complete_wan_tier(root: &Path, tier: &str) {
    let dir = root.join(tier);
    std::fs::create_dir_all(&dir).unwrap();
    for file in [
        "high_noise_model.safetensors",
        "low_noise_model.safetensors",
        "t5_encoder.safetensors",
        "vae.safetensors",
        "tokenizer.json",
        "config.json",
    ] {
        std::fs::write(dir.join(file), b"x").unwrap();
    }
}

/// `mlxQuantize` selects the preferred A14B tier, then falls back to the always-smaller
/// present tiers (bf16 is only ever tried when explicitly requested).
#[cfg(target_os = "macos")]
#[test]
fn wan_tier_order_prefers_then_falls_back() {
    let bf16 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 0 } }));
    assert_eq!(wan_tier_order(&bf16), &["bf16", "q8", "q4"]);
    let q8 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 8 } }));
    assert_eq!(wan_tier_order(&q8), &["q8", "q4"]);
    // An explicit Q4 pick stays q4-first (never overridden by the q8 default).
    let q4 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 4 } }));
    assert_eq!(wan_tier_order(&q4), &["q4", "q8"]);
    // sc-10859: an absent knob defaults q4-first on the video lane (the sc-10726 app-wide q8 default
    // is NOT applied to video — no MLX video Q8 lever, so a silent q8 only risks an OOM). bf16 is
    // never in a default job's search path (no OOM by accident).
    let absent = request(json!({ "projectId": "p" }));
    assert_eq!(wan_tier_order(&absent), &["q4", "q8"]);
}

/// SW-7185: a video loader's preferred tier is the tier admission and the portable binding select
/// (`requested_runtime_variant`), not its own reading of the bit count: the top-level `variant` over
/// `advanced.quantTier` over `advanced.mlxQuantize`, with `5..=8` ⇒ q8 and `>= 9` ⇒ bf16.
#[cfg(native_lane)]
#[test]
fn video_loaders_prefer_the_tier_admission_selected() {
    use sceneworks_core::model_artifacts::artifact_selection::requested_runtime_variant;
    for fields in [
        json!({"variant": "q4", "advanced": {"mlxQuantize": 8}}),
        json!({"variant": "bf16", "advanced": {"mlxQuantize": 4}}),
        json!({"advanced": {"quantTier": "q8", "mlxQuantize": 4}}),
        json!({"advanced": {"mlxQuantize": 6}}),
        json!({"advanced": {"mlxQuantize": 12}}),
    ] {
        let mut payload = json!({"projectId": "p", "model": "wan_2_2"});
        for (key, field) in fields.as_object().unwrap() {
            payload[key] = field.clone();
        }
        let admitted = requested_runtime_variant(payload.as_object().unwrap());
        let request = request(payload);
        assert_eq!(
            Some(mochi_tier_order(&request)[0]),
            admitted.as_deref(),
            "mochi {fields}"
        );
        #[cfg(target_os = "macos")]
        assert_eq!(
            Some(wan_tier_order(&request)[0]),
            admitted.as_deref(),
            "wan {fields}"
        );
    }
}

/// [`wan_tier_subdir`] resolves the requested tier, falls back to a smaller COMPLETE
/// tier, ignores a partially-downloaded one, and returns `None` for a legacy flat root.
#[cfg(target_os = "macos")]
#[test]
fn wan_tier_subdir_resolves_and_falls_back() {
    let root_guard = tempfile::Builder::new()
        .prefix("sw_wan_tier_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    // Legacy flat root (no tier subdirs) → None (caller keeps root + load-time quant).
    let q8_req = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 8 } }));
    assert_eq!(wan_tier_subdir(root, &q8_req), None);

    // Only q4 present: a q8 request falls back to the smaller complete q4 tier.
    write_complete_wan_tier(root, "q4");
    assert_eq!(wan_tier_subdir(root, &q8_req), Some(root.join("q4")));

    // A partial q8 (missing a file) is skipped, still falling back to q4.
    std::fs::create_dir_all(root.join("q8")).unwrap();
    std::fs::write(root.join("q8").join("config.json"), b"x").unwrap();
    assert_eq!(wan_tier_subdir(root, &q8_req), Some(root.join("q4")));

    // Completed q8 now wins for an explicit q8 request; but a DEFAULT job (no mlxQuantize) resolves
    // q4-first on the video lane even with q8 installed (sc-10859: the sc-10726 app-wide q8 default
    // is not applied to video — no MLX video Q8 lever). An explicit q4 pick still resolves q4.
    write_complete_wan_tier(root, "q8");
    assert_eq!(wan_tier_subdir(root, &q8_req), Some(root.join("q8")));
    let default_req = request(json!({ "projectId": "p" }));
    assert_eq!(wan_tier_subdir(root, &default_req), Some(root.join("q4")));
    let q4_req = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 4 } }));
    assert_eq!(wan_tier_subdir(root, &q4_req), Some(root.join("q4")));

    // bf16 request with no bf16 tier falls back to q8 (never silently to a default).
    let bf16_req = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 0 } }));
    assert_eq!(wan_tier_subdir(root, &bf16_req), Some(root.join("q8")));
}

/// Every Wan quant-matrix tier repo (TI2V-5B sc-9941 / T2V sc-9942 / I2V sc-9943) must pin an
/// exact commit (not the mutable `main`) so an upstream re-push can't swap a checkpoint the
/// on-demand fetch loads (mirrors the LTX/SeedVR2 pins). `wan_tier_repo` also routes each model id
/// to its own repo+revision.
#[cfg(target_os = "macos")]
#[test]
fn wan_tier_revisions_are_pinned_commits_not_main() {
    for (label, revision) in [
        ("TI2V-5B", WAN_TI2V_5B_REVISION),
        ("T2V", WAN_T2V_14B_REVISION),
        ("I2V", WAN_I2V_14B_REVISION),
    ] {
        assert_ne!(
            revision, "main",
            "the {label} tier repo must pin a fixed revision before release"
        );
        assert_eq!(
            revision.len(),
            40,
            "a pinned HF revision is a 40-char commit sha ({label})"
        );
        assert!(
            revision
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "the pinned {label} revision must be lowercase hex"
        );
    }
    // Each quant-matrix model id routes to its own repo + revision (the 5B engine's request.model
    // is `wan_2_2`); a model with no hosted matrix has no tier repo.
    assert_eq!(
        wan_tier_repo("wan_2_2"),
        Some((WAN_TI2V_5B_REPO, WAN_TI2V_5B_REVISION))
    );
    assert_eq!(
        wan_tier_repo("wan_2_2_t2v_14b"),
        Some((WAN_T2V_14B_REPO, WAN_T2V_14B_REVISION))
    );
    assert_eq!(
        wan_tier_repo("wan_2_2_i2v_14b"),
        Some((WAN_I2V_14B_REPO, WAN_I2V_14B_REVISION))
    );
    assert_eq!(wan_tier_repo("bernini"), None);
}

/// sc-9945: the Bernini quant-matrix repo must pin an exact commit (not the mutable `main`) so an
/// upstream re-push can't swap a checkpoint the on-demand tier fetch loads. INTENTIONALLY red until
/// the tiers are hosted and `BERNINI_REVISION` is pinned to the real commit (mirrors sc-9941's flow).
#[cfg(target_os = "macos")]
#[test]
fn bernini_tier_revision_is_pinned_commit_not_main() {
    assert_ne!(
        BERNINI_REVISION, "main",
        "the Bernini tier repo must pin a fixed revision before release"
    );
    assert_eq!(
        BERNINI_REVISION.len(),
        40,
        "a pinned HF revision is a 40-char commit sha"
    );
    assert!(
        BERNINI_REVISION
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "the pinned Bernini revision must be lowercase hex"
    );
}

/// sc-9945: a COMPLETE Bernini tier (all [`BERNINI_TIER_FILES`], incl. the planner's nested
/// `mllm/tokenizer.json`) resolves for the requested quant, and a missing preferred tier falls
/// through to the next smaller complete tier — never silently to the wrong one. Composite: the three
/// packable weights live in the SAME tier subdir as the dense remainder, so one resolution covers
/// both the planner and the renderer.
#[cfg(target_os = "macos")]
#[test]
fn bernini_tier_subdir_resolves_complete_tier() {
    let root_guard = tempfile::Builder::new()
        .prefix("bernini-tier-test-")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    let make_tier = |tier: &str| {
        for file in BERNINI_TIER_FILES {
            let path = root.join(tier).join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"x").unwrap();
        }
    };
    make_tier("q4");
    make_tier("q8");

    // No explicit pick: the default is LANE-DEPENDENT (sc-10859), clamped to what's on disk. The
    // VIDEO lane defaults q4-first (OOM carve-out); the IMAGE lane keeps epic-10721's q8 default.
    assert_eq!(
        bernini_tier_subdir(root, None, BERNINI_VIDEO_DEFAULT_TIER_ORDER),
        Some(root.join("q4"))
    );
    assert_eq!(
        bernini_tier_subdir(root, None, BERNINI_IMAGE_DEFAULT_TIER_ORDER),
        Some(root.join("q8"))
    );
    // Explicit picks are lane-independent (`default_order` is consulted ONLY for `None`).
    // An explicit Q4 pick stays q4 (never overridden by a default).
    assert_eq!(
        bernini_tier_subdir(root, Some(4), BERNINI_IMAGE_DEFAULT_TIER_ORDER),
        Some(root.join("q4"))
    );
    // Q8 (bits >= 8) → q8.
    assert_eq!(
        bernini_tier_subdir(root, Some(8), BERNINI_VIDEO_DEFAULT_TIER_ORDER),
        Some(root.join("q8"))
    );
    // bf16 (bits <= 0) with no bf16 tier falls back to q8 (never silently to a default).
    assert_eq!(
        bernini_tier_subdir(root, Some(0), BERNINI_VIDEO_DEFAULT_TIER_ORDER),
        Some(root.join("q8"))
    );
    // An incomplete tier (missing the nested planner tokenizer) is not resolved.
    std::fs::remove_file(root.join("q8").join("mllm/tokenizer.json")).unwrap();
    assert_eq!(
        bernini_tier_subdir(root, Some(8), BERNINI_VIDEO_DEFAULT_TIER_ORDER),
        Some(root.join("q4"))
    );
}

/// The single-expert TI2V-5B tier (sc-9941) is COMPLETE with one `model.safetensors` (not the
/// A14B two-expert set), and `wan_tier_subdir` resolves it for the `wan_2_2` model id.
#[cfg(target_os = "macos")]
#[test]
fn wan_tier_ti2v_5b_single_expert_completeness() {
    assert_eq!(wan_tier_files("wan_2_2"), WAN_TI2V_5B_TIER_FILES);
    assert_eq!(wan_tier_files("wan_2_2_t2v_14b"), WAN_A14B_TIER_FILES);

    let root_guard = tempfile::Builder::new()
        .prefix("sw_wan5b_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    let dir = root.join("q4");
    std::fs::create_dir_all(&dir).unwrap();
    for file in WAN_TI2V_5B_TIER_FILES {
        std::fs::write(dir.join(file), b"x").unwrap();
    }
    // Complete for the 5B (single transformer) but NOT for the A14B set (missing the experts).
    assert!(wan_tier_is_complete(&dir, WAN_TI2V_5B_TIER_FILES));
    assert!(!wan_tier_is_complete(&dir, WAN_A14B_TIER_FILES));

    let req = request(json!({ "projectId": "p", "model": "wan_2_2" }));
    assert_eq!(wan_tier_subdir(root, &req), Some(dir));
}

/// Write the six files plus the tier-matching config marker that make a SCAIL-2 tier subdir COMPLETE
/// ([`scail2_tier_is_complete`]), so [`scail2_tier_subdir`] treats it as present.
#[cfg(target_os = "macos")]
fn write_complete_scail2_tier(root: &Path, tier: &str) {
    let dir = root.join(tier);
    std::fs::create_dir_all(&dir).unwrap();
    for file in sceneworks_core::mlx_tier_completeness::SCAIL2_TIER_FILES {
        std::fs::write(dir.join(file), b"x").unwrap();
    }
    let config = match tier {
        "bf16" => json!({}),
        "q4" => json!({ "quantization": { "bits": 4, "group_size": 64 } }),
        "q8" => json!({ "quantization": { "bits": 8, "group_size": 64 } }),
        _ => panic!("unsupported SCAIL-2 test tier {tier}"),
    };
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
}

/// `mlxQuantize` selects the preferred SCAIL-2 tier, then falls back to the always-smaller present
/// tiers (bf16 is only ever tried when explicitly requested) — mirrors [`wan_tier_order`].
#[cfg(target_os = "macos")]
#[test]
fn scail2_tier_order_prefers_then_falls_back() {
    let bf16 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 0 } }));
    assert_eq!(scail2_tier_order(&bf16), &["bf16", "q8", "q4"]);
    let q8 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 8 } }));
    assert_eq!(scail2_tier_order(&q8), &["q8", "q4"]);
    // An explicit Q4 pick stays q4-first — the SAME arm as the no-pick default now (sc-10859),
    // which is exactly why the resolver no longer needs its old raw-mlxQuantize-presence check.
    let q4 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 4 } }));
    assert_eq!(scail2_tier_order(&q4), &["q4", "q8"]);
    // sc-10859: an absent knob defaults q4-first on the video lane (NOT the sc-10726 app-wide q8 —
    // no MLX video Q8 lever); bf16 is never in a default job's search path (no OOM by accident).
    let absent = request(json!({ "projectId": "p" }));
    assert_eq!(scail2_tier_order(&absent), &["q4", "q8"]);
}

/// [`scail2_tier_subdir`] resolves the requested tier, falls back to a smaller COMPLETE tier,
/// ignores a partially-downloaded one, and returns `None` for a legacy flat root.
#[cfg(target_os = "macos")]
#[test]
fn scail2_tier_subdir_resolves_and_falls_back() {
    let root_guard = tempfile::Builder::new()
        .prefix("sw_scail2_tier_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    // Legacy flat root (no tier subdirs) → None (caller keeps root + load-time quant).
    let q8_req = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 8 } }));
    assert_eq!(scail2_tier_subdir(root, &q8_req), None);

    // Only q4 present: a q8 request falls back to the smaller complete q4 tier.
    write_complete_scail2_tier(root, "q4");
    assert_eq!(scail2_tier_subdir(root, &q8_req), Some(root.join("q4")));

    // A partial q8 (missing files) is skipped, still falling back to q4.
    std::fs::create_dir_all(root.join("q8")).unwrap();
    std::fs::write(root.join("q8").join("config.json"), b"x").unwrap();
    assert_eq!(scail2_tier_subdir(root, &q8_req), Some(root.join("q4")));

    // Completed q8 now wins for an explicit q8 request; but a DEFAULT job (no mlxQuantize) resolves
    // q4-first on the video lane even with q8 installed (sc-10859: the sc-10726 app-wide q8 default
    // is not applied to video — no MLX video Q8 lever). An explicit q4 pick still resolves q4.
    write_complete_scail2_tier(root, "q8");
    assert_eq!(scail2_tier_subdir(root, &q8_req), Some(root.join("q8")));
    let default_req = request(json!({ "projectId": "p" }));
    assert_eq!(
        scail2_tier_subdir(root, &default_req),
        Some(root.join("q4"))
    );
    let q4_req = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 4 } }));
    assert_eq!(scail2_tier_subdir(root, &q4_req), Some(root.join("q4")));

    // bf16 request with no bf16 tier falls back to q8 (never silently to a default).
    let bf16_req = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 0 } }));
    assert_eq!(scail2_tier_subdir(root, &bf16_req), Some(root.join("q8")));
}

/// The SCAIL-2 quant-matrix tier repo (sc-9944) must pin an exact commit (not the mutable `main`)
/// so an upstream re-push can't swap a checkpoint the on-demand fetch loads (mirrors the Wan pins),
/// and `scail2_tier_repo` routes only the `scail2_14b` id to it.
#[cfg(target_os = "macos")]
#[test]
fn scail2_tier_revision_is_pinned_commit_not_main() {
    assert_ne!(
        SCAIL2_REVISION, "main",
        "the SCAIL-2 tier repo must pin a fixed revision before release"
    );
    assert_eq!(
        SCAIL2_REVISION.len(),
        40,
        "a pinned HF revision is a 40-char commit sha"
    );
    assert!(
        SCAIL2_REVISION
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "the pinned SCAIL-2 revision must be lowercase hex"
    );
    assert_eq!(
        scail2_tier_repo("scail2_14b"),
        Some((SCAIL2_REPO, SCAIL2_REVISION))
    );
    assert_eq!(scail2_tier_repo("wan_2_2"), None);
    assert_eq!(scail2_tier_repo("bernini"), None);
}

/// The `.high_noise.safetensors` → `.low_noise.safetensors` sibling convention
/// (case-insensitive; only fires when the sibling file exists).
#[cfg(target_os = "macos")]
#[test]
fn wan_moe_sibling_pairs_high_and_low() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_moe_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let high = dir.join("char.high_noise.safetensors");
    let low = dir.join("char.low_noise.safetensors");
    std::fs::write(&high, b"x").unwrap();
    // No sibling yet → None.
    assert_eq!(wan_moe_low_noise_sibling(&high), None);
    std::fs::write(&low, b"x").unwrap();
    assert_eq!(wan_moe_low_noise_sibling(&high), Some(low));
    // A single-file (non-high-noise) LoRA never pairs.
    let single = dir.join("plain.safetensors");
    std::fs::write(&single, b"x").unwrap();
    assert_eq!(wan_moe_low_noise_sibling(&single), None);
}

/// Minimal valid safetensors (8-byte LE header length + JSON header), optionally stamping
/// `__metadata__.networkType` so `classify_adapter` can distinguish peft LoKr from plain LoRA.
#[cfg(native_lane)]
fn write_lora_fixture(path: &Path, network_type: Option<&str>) {
    std::fs::create_dir_all(path.parent().expect("LoRA fixture has a parent")).unwrap();
    let mut meta = serde_json::Map::new();
    meta.insert("format".to_owned(), json!("pt"));
    if let Some(nt) = network_type {
        meta.insert("networkType".to_owned(), json!(nt));
    }
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_owned(), Value::Object(meta));
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut buffer = (header_bytes.len() as u64).to_le_bytes().to_vec();
    buffer.extend_from_slice(&header_bytes);
    std::fs::write(path, buffer).unwrap();
}

/// Wan-VACE is single-dense: each user LoRA/LoKr resolves to one shared spec with
/// `moe_expert: None` (no Lightning, no high/low split), the kind set by the file's metadata,
/// and the scale taken from the request `weight` (sc-3893).
#[cfg(target_os = "macos")]
#[test]
fn wan_vace_adapters_are_single_dense() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_vace_lora_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let plain = dir.join("style.safetensors");
    let lokr = dir.join("char.safetensors");
    write_lora_fixture(&plain, None);
    write_lora_fixture(&lokr, Some("lokr"));

    let req = request(json!({
        "projectId": "p",
        "loras": [
            { "path": plain.to_string_lossy(), "weight": 0.5 },
            { "path": lokr.to_string_lossy(), "weight": 0.9 },
        ],
    }));
    // sc-5723: LoRA paths are confined to the app data dir, so point data_dir at
    // the fixture dir the temp LoRAs live in.
    let settings = Settings {
        data_dir: dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let specs = resolve_wan_vace_adapters(&settings, &req).expect("resolve vace adapters");
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].path, plain);
    assert_eq!(specs[0].kind, AdapterKind::Lora);
    assert!((specs[0].scale - 0.5).abs() < 1e-6);
    assert!(specs[0].moe_expert.is_none(), "VACE is single-dense");
    assert!(specs[0].pass_scales.is_none());
    assert_eq!(specs[1].kind, AdapterKind::Lokr);
    assert!((specs[1].scale - 0.9).abs() < 1e-6);
    assert!(specs[1].moe_expert.is_none());

    // Over the per-job cap → a clear payload error (mirrors the base Wan path).
    let many: Vec<Value> = (0..MAX_JOB_LORAS + 1)
        .map(|_| json!({ "path": plain.to_string_lossy() }))
        .collect();
    let over = request(json!({ "projectId": "p", "loras": many }));
    assert!(matches!(
        resolve_wan_vace_adapters(&settings, &over),
        Err(WorkerError::InvalidPayload(_))
    ));
}

/// sc-20686: a TI2V-5B-only install carries just the `wan_2_2` soft co-requisite files from the
/// T2V-A14B repo — its `q4/` UMT5/VAE/tokenizer, no experts, no config — and the VACE base resolver
/// must find them there (the assembly needs nothing else from the 14B snapshot).
#[cfg(target_os = "macos")]
#[test]
fn wan_vace_base_resolves_from_a_ti2v_5b_only_install() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_wan_vace_base_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let _env = EnvVars::set(&[(
        "HF_HUB_CACHE",
        fake_hf_hub_dir(dir).to_str().expect("utf-8 fixture hub"),
    )]);
    let settings = Settings {
        data_dir: dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    assert_eq!(
        resolve_wan_vace_base_dir(&settings),
        None,
        "nothing installed yet"
    );
    let q4 = fake_hf_hub_dir(dir)
        .join("models--SceneWorks--wan2.2-t2v-a14b-mlx")
        .join("snapshots")
        .join("991eb255c544bbb2e1f1e07da4355c2f0a5337b7")
        .join("q4");
    std::fs::create_dir_all(&q4).unwrap();
    for name in [
        "t5_encoder.safetensors",
        "vae.safetensors",
        "tokenizer.json",
    ] {
        std::fs::write(q4.join(name), name).unwrap();
    }
    let base = resolve_wan_vace_base_dir(&settings).expect("the co-requisite tier files resolve");
    assert_eq!(base.canonicalize().unwrap(), q4.canonicalize().unwrap());
}

/// Lay down a fake `lightx2v/Wan2.2-Lightning` HF snapshot under `data_dir` with the
/// per-architecture high/low pair, so [`resolve_lightning_loras`] resolves the Lightning
/// distill in a hermetic test (mirrors `write_complete_wan_tier`). Returns the two file paths.
#[cfg(target_os = "macos")]
fn write_fake_wan_lightning(data_dir: &Path, engine_id: &str) -> (PathBuf, PathBuf) {
    let subdir = match engine_id {
        "wan2_2_t2v_14b" => "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1",
        "wan2_2_i2v_14b" => "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1",
        other => panic!("no Lightning subdir for {other}"),
    };
    let base = data_dir
        .join("cache")
        .join("huggingface")
        .join("hub")
        .join("models--lightx2v--Wan2.2-Lightning")
        .join("snapshots")
        .join("deadbeefdeadbeefdeadbeefdeadbeefdeadbeef")
        .join(subdir);
    std::fs::create_dir_all(&base).unwrap();
    let high = base.join("high_noise_model.safetensors");
    let low = base.join("low_noise_model.safetensors");
    std::fs::write(&high, b"x").unwrap();
    std::fs::write(&low, b"x").unwrap();
    (high, low)
}

/// sc-10047: `resolve_wan_adapters` gates the A14B Lightning distill pair on the default-on
/// toggle. Toggle on (default) → the high/low Lightning pair is prepended (per-expert tagged),
/// then user LoRAs. Toggle off → NO Lightning adapters, but user LoRAs are still honored. Only an
/// explicit `lightning:false` opts out; absent defaults to on (backward compatible). This test is
/// hermetic: it pins `HF_HUB_CACHE` at its own fixture hub for the whole body (sc-13898), so the
/// fake snapshot resolves regardless of the ambient HF cache env.
#[cfg(target_os = "macos")]
#[test]
fn wan_adapters_gate_lightning_on_toggle() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_wan_light_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    // PIN the hub cache at this fixture's own dir for the whole test. `huggingface_hub_cache_dir`
    // reads `HF_HUB_CACHE` (then `HUGGINGFACE_HUB_CACHE` / `HF_HOME`) BEFORE `data_dir`, so the old
    // "skip if any HF var is set" guard raced a concurrent test's `EnvVars::set` writer: a real HF
    // path landing between the guard and the resolve pointed the cache elsewhere and the fake
    // Lightning snapshot went missing (sc-13898, the "env locks protect writers, not readers"
    // class). `EnvVars` holds the crate-wide env lock until it drops at end of test, closing the
    // window; pinning the value also means this never silently no-ops on a box with an HF var set.
    let _env = EnvVars::set(&[(
        "HF_HUB_CACHE",
        fake_hf_hub_dir(dir).to_str().expect("utf-8 fixture hub"),
    )]);
    let (high, low) = write_fake_wan_lightning(dir, "wan2_2_t2v_14b");
    // A user LoRA lives under data_dir so the confinement check passes.
    let user_lora = dir.join("style.safetensors");
    write_lora_fixture(&user_lora, None);

    let settings = Settings {
        data_dir: dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };

    // Toggle ON (default / absent) → Lightning high/low pair, then the user LoRA (3 specs).
    for adv in [json!({}), json!({ "lightning": true })] {
        let req = request(json!({
            "projectId": "p",
            "advanced": adv,
            "loras": [ { "path": user_lora.to_string_lossy(), "weight": 0.5 } ],
        }));
        let specs = resolve_wan_adapters(&settings, &req, "wan2_2_t2v_14b")
            .expect("resolve adapters (lightning on)");
        assert_eq!(specs.len(), 3, "lightning pair + user lora");
        assert_eq!(specs[0].path, high);
        assert_eq!(specs[0].moe_expert, Some(MoeExpert::High));
        assert_eq!(specs[1].path, low);
        assert_eq!(specs[1].moe_expert, Some(MoeExpert::Low));
        // The user LoRA is the single-file shared spec (no high_noise sibling).
        assert_eq!(specs[2].path, user_lora);
        assert!(specs[2].moe_expert.is_none());
        assert!((specs[2].scale - 0.5).abs() < 1e-6);
    }

    // Toggle OFF → NO Lightning adapters; the user LoRA is still applied (1 spec).
    let off = request(json!({
        "projectId": "p",
        "advanced": { "lightning": false },
        "loras": [ { "path": user_lora.to_string_lossy(), "weight": 0.5 } ],
    }));
    let specs = resolve_wan_adapters(&settings, &off, "wan2_2_t2v_14b")
        .expect("resolve adapters (lightning off)");
    assert_eq!(specs.len(), 1, "no Lightning, user LoRA only");
    assert_eq!(specs[0].path, user_lora);
    assert!(specs[0].moe_expert.is_none());

    // Toggle OFF works even when the Lightning snapshot is absent (nothing to resolve): remove
    // the fake snapshot and confirm the off path still succeeds with just the user LoRA.
    std::fs::remove_file(&high).unwrap();
    std::fs::remove_file(&low).unwrap();
    let specs_no_light = resolve_wan_adapters(&settings, &off, "wan2_2_t2v_14b")
        .expect("lightning-off needs no Lightning snapshot");
    assert_eq!(specs_no_light.len(), 1);
}

/// sc-5723 (WKA-002): a LoRA path from the (attacker-controllable) payload that
/// resolves outside every app-managed root is rejected before the file is opened —
/// the worker must not be pointed at an arbitrary host `.safetensors`. The fixture
/// lives in a sibling temp dir that is NOT under the configured `data_dir`.
#[cfg(target_os = "macos")]
#[test]
fn lora_path_outside_app_managed_root_is_rejected() {
    let data_dir_guard = tempfile::Builder::new()
        .prefix("sw_lora_data_")
        .tempdir()
        .expect("temp dir");
    let data_dir = data_dir_guard.path();
    let outside_guard = tempfile::Builder::new()
        .prefix("sw_lora_evil_")
        .tempdir()
        .expect("temp dir");
    let outside = outside_guard.path();
    let evil = outside.join("evil.safetensors");
    write_lora_fixture(&evil, None);

    let settings = Settings {
        data_dir: data_dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let req = request(json!({
        "projectId": "p",
        "loras": [ { "path": evil.to_string_lossy(), "weight": 0.5 } ],
    }));
    // The HF cache roots are env-derived; this temp path is under neither, so it
    // must be refused. (Guard against the host's real HF cache happening to be a
    // parent — vanishingly unlikely for a fresh uuid temp dir.)
    let result = resolve_wan_vace_adapters(&settings, &req);
    assert!(
        matches!(result, Err(WorkerError::InvalidPayload(_))),
        "expected out-of-root LoRA to be rejected, got {result:?}"
    );
}

/// SCAIL-2 is single-dense like Wan-VACE (sc-5451/sc-5686): each user LoRA/LoKr (and the bundled
/// Bias-Aware DPO LoRA, which arrives the same way) resolves to one shared spec with
/// `moe_expert: None` and no `pass_scales`, the kind set by the file's metadata, scale from
/// `weight`; over the per-job cap is a clear payload error.
#[cfg(target_os = "macos")]
#[test]
fn scail2_adapters_are_single_dense() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_scail2_lora_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let plain = dir.join("dpo.safetensors");
    let lokr = dir.join("char.safetensors");
    write_lora_fixture(&plain, None);
    write_lora_fixture(&lokr, Some("lokr"));

    let req = request(json!({
        "projectId": "p",
        "loras": [
            { "path": plain.to_string_lossy(), "weight": 1.0 },
            { "path": lokr.to_string_lossy(), "weight": 0.7 },
        ],
    }));
    // sc-5723: LoRA paths are confined to the app data dir, so point data_dir at
    // the fixture dir the temp LoRAs live in.
    let settings = Settings {
        data_dir: dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let specs = resolve_scail2_adapters(&settings, &req).expect("resolve scail2 adapters");
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].path, plain);
    assert_eq!(specs[0].kind, AdapterKind::Lora);
    assert!((specs[0].scale - 1.0).abs() < 1e-6);
    assert!(specs[0].moe_expert.is_none(), "SCAIL-2 is single-dense");
    assert!(specs[0].pass_scales.is_none());
    assert_eq!(specs[1].kind, AdapterKind::Lokr);
    assert!((specs[1].scale - 0.7).abs() < 1e-6);
    assert!(specs[1].moe_expert.is_none());

    let many: Vec<Value> = (0..MAX_JOB_LORAS + 1)
        .map(|_| json!({ "path": plain.to_string_lossy() }))
        .collect();
    let over = request(json!({ "projectId": "p", "loras": many }));
    assert!(matches!(
        resolve_scail2_adapters(&settings, &over),
        Err(WorkerError::InvalidPayload(_))
    ));
}

/// sc-8830 drift-fix regression: the shared [`resolve_lora_file`] resolves a `.safetensors`
/// nested in a **subdirectory** of the LoRA dir (via core's recursive `first_safetensors_path`).
/// The old candle twin `candle_resolve_lora_file` used a shallow non-recursive `read_dir`, so it
/// returned "LoRA has no .safetensors" for exactly this shape — a latent candle-lane bug that
/// converging on the core helper fixes. Both backends now resolve it identically.
#[cfg(native_lane)]
#[test]
fn resolve_lora_file_finds_nested_safetensors() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_lora_nested_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let nested = dir.join("adapter");
    std::fs::create_dir_all(&nested).unwrap();
    let weight = nested.join("model.safetensors");
    write_lora_fixture(&weight, None);

    let settings = Settings {
        data_dir: dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    // Point the resolver at the LoRA dir (not the file); it must recurse into `adapter/`.
    // No declared file → falls back to the recursive scan.
    let resolved = resolve_lora_file(&settings, dir.to_path_buf(), None)
        .expect("nested .safetensors must resolve");
    assert_eq!(resolved, weight.canonicalize().unwrap());
}

/// sc-10221: a trained LoRA's folder holds step checkpoints alongside the final
/// adapter; the video resolver must load the manifest-declared final file, not an
/// arbitrary sibling the directory scan might pick.
#[cfg(native_lane)]
#[test]
fn resolve_lora_file_prefers_declared_over_checkpoint() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_lora_ckpt_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let final_adapter = dir.join("my_style.safetensors");
    write_lora_fixture(&dir.join("my_style-step250.safetensors"), None);
    write_lora_fixture(&final_adapter, None);

    let settings = Settings {
        data_dir: dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let resolved = resolve_lora_file(&settings, dir.to_path_buf(), Some("my_style.safetensors"))
        .expect("declared adapter must resolve");
    assert_eq!(resolved, final_adapter.canonicalize().unwrap());
}

/// sc-8830: the shared [`resolve_dense_adapters`] enforces exactly the `max_loras` cap it is
/// handed — one shared count guard for every dense family (Wan-VACE / SCAIL-2, both backends).
#[cfg(target_os = "macos")]
#[test]
fn resolve_dense_adapters_honors_the_max_lora_cap() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_dense_cap_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let plain = dir.join("style.safetensors");
    write_lora_fixture(&plain, None);
    let settings = Settings {
        data_dir: dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };

    // Two LoRAs under a cap of 1 → rejected; the same two under a cap of 2 → accepted.
    let two: Vec<Value> = (0..2)
        .map(|_| json!({ "path": plain.to_string_lossy(), "weight": 0.5 }))
        .collect();
    let req = request(json!({ "projectId": "p", "loras": two }));
    assert!(matches!(
        resolve_dense_adapters(&settings, &req, 1),
        Err(WorkerError::InvalidPayload(_))
    ));
    let specs = resolve_dense_adapters(&settings, &req, 2).expect("under cap resolves");
    assert_eq!(specs.len(), 2);
    assert!(specs.iter().all(|s| s.moe_expert.is_none()));
}

/// sc-8830: [`non_empty_negative_prompt`] trims and maps empty/whitespace to `None` (so engines
/// see "no negative", not the empty string) and passes a real negative through trimmed.
#[cfg(native_lane)]
#[test]
fn non_empty_negative_prompt_trims_and_drops_empty() {
    let empty = request(json!({ "projectId": "p", "negativePrompt": "   " }));
    assert_eq!(non_empty_negative_prompt(&empty), None);
    let missing = request(json!({ "projectId": "p" }));
    assert_eq!(non_empty_negative_prompt(&missing), None);
    let real = request(json!({ "projectId": "p", "negativePrompt": "  blurry  " }));
    assert_eq!(non_empty_negative_prompt(&real), Some("blurry".to_owned()));
}

/// sc-8830: the shared [`resolve_mlx_dense_quant`] (Bernini / SCAIL-2) defaults to Q4, honors
/// `mlxQuantize: 8` → Q8, and treats `<= 0` as bf16 (`None`) — never defaulting to bf16.
///
/// The Q4 default is the OWNED exception to epic 10721's app-wide Q8 default (sc-10750): this
/// resolver is the legacy flat-snapshot load-time quant + the on-demand tier-fetch gate, where Q4 is
/// the OOM-safe / no-surprise-download floor. The modern turnkey default (Q8-clamped-to-installed)
/// lives in [`bernini_tier_order`] / [`scail2_tier_order`], not here. This assertion guards that
/// decision — do not flip it to Q8 without the sc-10733 (S8) capability clamp.
#[cfg(target_os = "macos")]
#[test]
fn resolve_mlx_dense_quant_defaults_q4_and_honors_override() {
    let default = request(json!({ "projectId": "p" }));
    assert_eq!(resolve_mlx_dense_quant(&default), Some(Quant::Q4));
    let q8 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 8 } }));
    assert_eq!(resolve_mlx_dense_quant(&q8), Some(Quant::Q8));
    let q4 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 4 } }));
    assert_eq!(resolve_mlx_dense_quant(&q4), Some(Quant::Q4));
    let bf16 = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": 0 } }));
    assert_eq!(resolve_mlx_dense_quant(&bf16), None);
    // String forms parse the same way (the payload knob can arrive as a JSON string).
    let q8_str = request(json!({ "projectId": "p", "advanced": { "mlxQuantize": "8" } }));
    assert_eq!(resolve_mlx_dense_quant(&q8_str), Some(Quant::Q8));
}

/// A locally-converted Wan2.2 TI2V-5B dir if one is present (env override or the
/// app-managed default), else `None` so the real-weight smoke skips.
#[cfg(target_os = "macos")]
fn wan_5b_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("SCENEWORKS_MLX_WAN5B_DIR") {
        let path = PathBuf::from(dir.trim());
        if path.join("config.json").is_file() {
            return Some(path);
        }
    }
    let home = std::env::var("HOME").ok()?;
    let path =
        PathBuf::from(home).join("Library/Application Support/SceneWorks/data/models/mlx/wan_2_2");
    path.join("config.json").is_file().then_some(path)
}

/// Real in-process Wan2.2 TI2V-5B T2V through the engine (the lightest Wan model —
/// ~10 GB, safe on a 128 GB Mac). Loads the converted 5B snapshot and denoises a
/// tiny 5-frame clip, asserting frames come back RGB8-sized with streamed progress.
/// `#[ignore]` — the weights live outside CI; run manually where they are present.
#[cfg(target_os = "macos")]
#[ignore = "loads the real Wan2.2 TI2V-5B weights; run manually on a Mac with them present"]
#[test]
fn wan_5b_real_weights() {
    let Some(model_dir) = wan_5b_dir() else {
        eprintln!("skipping wan_5b_real_weights: no converted TI2V-5B dir found");
        return;
    };
    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id: "wan2_2_ti2v_5b",
        model_dir,
        prompt: "a calm ocean wave at sunset, cinematic".to_owned(),
        width: 256,
        height: 256,
        frames: 5,
        fps: 16,
        steps: Some(8),
        seed: 7,
        ..VideoGenInput::default()
    };
    let cancel = CancelFlag::new();
    let mut steps = 0u32;
    let mut on_progress = |progress: Progress| {
        if let Progress::Step { .. } = progress {
            steps += 1;
        }
    };
    let decoded =
        run_video_generation(input, &cancel, &mut on_progress).expect("5B T2V generation");
    assert_eq!(decoded.frames.len(), 5, "5 frames (1 + 4·1)");
    assert!(decoded.fps >= 1);
    assert!(decoded.audio.is_none(), "Wan emits no audio");
    assert!(steps > 0, "denoise progress streamed");
    assert!(decoded
        .frames
        .iter()
        .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize));
}

/// Real in-process load+generate verification for the Wan2.2 T2V-A14B quant-matrix tiers
/// (sc-9942, epic 8506). For each tier subdir present under `$SCENEWORKS_WAN_T2V_14B_TIER_OUT`
/// (`bf16/`/`q8/`/`q4/`, e.g. the wan_t2v_14b_tier_build output), loads the tier through the SAME
/// engine path a job uses (`run_video_generation`, `quant: None` — the pre-packed config.json is
/// authoritative) and denoises a tiny 5-frame clip, asserting the frames come back RGB8-sized and
/// NON-degenerate (real pixel variance, so a broken packed load surfaces instead of silent noise).
/// This is the on-device evidence that every hosted tier loads packed with no install-time convert
/// peak. Runs a few CFG steps WITHOUT the Lightning distill so it is self-contained (no LoRA
/// download); output is a coherence check, not a quality bar. `#[ignore]` — needs the built tiers
/// (~28–69 GB each) + a big-memory Mac; the cache limit is capped so loading bf16 then q8 then q4
/// in one process does not accumulate residue (sc-5567).
///
/// ```sh
/// export SCENEWORKS_WAN_T2V_14B_TIER_OUT=<tier-out-root>   # holds bf16/ q8/ q4/
/// cargo test -p sceneworks-worker --release --lib wan_t2v_14b_tier_real_weights -- --ignored --nocapture
/// ```
#[cfg(target_os = "macos")]
#[ignore = "loads the built Wan2.2 T2V-A14B tiers; run manually on a Mac where they are present"]
#[test]
fn wan_t2v_14b_tier_real_weights() {
    let Some(root) = std::env::var_os("SCENEWORKS_WAN_T2V_14B_TIER_OUT").map(PathBuf::from) else {
        eprintln!("skipping wan_t2v_14b_tier_real_weights: set SCENEWORKS_WAN_T2V_14B_TIER_OUT");
        return;
    };
    // Cap the buffer cache so three sequential heavy loads release between tiers (sc-5567).
    mlx_rs::memory::set_cache_limit(0);
    let mut verified = 0;
    for tier in ["bf16", "q8", "q4"] {
        let dir = root.join(tier);
        if !wan_tier_is_complete(&dir, WAN_A14B_TIER_FILES) {
            eprintln!("skipping {tier}: {} is not a complete tier", dir.display());
            continue;
        }
        eprintln!("verifying {tier} tier → {}", dir.display());
        let input = VideoGenInput {
            sampler: None,
            scheduler: None,
            engine_id: "wan2_2_t2v_14b",
            model_dir: dir.clone(),
            // Pre-packed tier: config.json carries the quant; the engine reconstructs the experts
            // packed and rejects a conflicting override, so load with None (the worker path does
            // the same in resolve_wan_tier_dir_and_quant).
            quant: None,
            prompt: "a calm ocean wave at sunset, cinematic".to_owned(),
            // A few CFG steps WITHOUT the Lightning distill — enough to exercise the packed
            // experts + VAE decode and produce non-degenerate frames for a load check.
            width: 256,
            height: 256,
            frames: 5,
            fps: 16,
            steps: Some(6),
            guidance: Some(5.0),
            seed: 7,
            ..VideoGenInput::default()
        };
        let cancel = CancelFlag::new();
        let mut steps = 0u32;
        let mut on_progress = |progress: Progress| {
            if let Progress::Step { .. } = progress {
                steps += 1;
            }
        };
        let decoded = run_video_generation(input, &cancel, &mut on_progress)
            .unwrap_or_else(|e| panic!("{tier} tier T2V generation failed: {e:?}"));
        // The engine's temporal VAE fixes the decoded frame count (a 5-latent-frame request
        // decodes to 8 RGB frames for the A14B); assert a real multi-frame clip, not an exact
        // count.
        assert!(
            decoded.frames.len() > 1,
            "{tier}: got {} frames, expected a multi-frame clip",
            decoded.frames.len()
        );
        assert!(steps > 0, "{tier}: denoise progress streamed");
        assert!(
            decoded
                .frames
                .iter()
                .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize),
            "{tier}: frames are RGB8-sized"
        );
        // Non-degenerate: a broken packed load tends to decode to a flat/NaN frame. Require real
        // spatial variance in the first frame.
        let f0 = &decoded.frames[0];
        let mean = f0.pixels.iter().map(|&p| p as f64).sum::<f64>() / f0.pixels.len() as f64;
        let var = f0
            .pixels
            .iter()
            .map(|&p| (p as f64 - mean).powi(2))
            .sum::<f64>()
            / f0.pixels.len() as f64;
        assert!(
            var.sqrt() > 3.0,
            "{tier}: frame 0 looks degenerate (std {:.2}) — packed load likely broken",
            var.sqrt()
        );
        mlx_rs::memory::clear_cache();
        verified += 1;
    }
    assert!(
        verified > 0,
        "no tier subdirs found under SCENEWORKS_WAN_T2V_14B_TIER_OUT"
    );
    eprintln!("verified {verified} tier(s)");
}

/// Locate a tier subdir (`q4`/`q8`/`bf16`) for a hosted Wan A14B mirror, honoring an explicit
/// env override first, then the HF hub cache (`~/.cache/huggingface/hub/models--<repo>/snapshots/
/// <rev>/<tier>`). Returns the tier dir only when it is a COMPLETE A14B tier (the six-file set),
/// else `None` so the on-device test skips cleanly. Used by
/// [`wan_a14b_lightning_additive_ondevice`] to drive the real q4 tier + Lightning additive path
/// (sc-10049, epic 10043) exactly as a job does.
#[cfg(target_os = "macos")]
fn wan_a14b_cached_tier(env_var: &str, repo: &str, tier: &str) -> Option<PathBuf> {
    if let Ok(root) = std::env::var(env_var) {
        let dir = PathBuf::from(root.trim()).join(tier);
        if wan_tier_is_complete(&dir, WAN_A14B_TIER_FILES) {
            return Some(dir);
        }
    }
    // HF hub cache: models--<org>--<name>/snapshots/<rev>/<tier>.
    let home = std::env::var("HOME").ok()?;
    let cache = PathBuf::from(&home)
        .join(".cache/huggingface/hub")
        .join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots");
    let snapshots = std::fs::read_dir(&cache).ok()?;
    for entry in snapshots.flatten() {
        let dir = entry.path().join(tier);
        if wan_tier_is_complete(&dir, WAN_A14B_TIER_FILES) {
            return Some(dir);
        }
    }
    None
}

/// Resolve the cached Lightning distill high/low pair for an A14B engine straight from the HF
/// hub cache (the same layout [`resolve_lightning_loras`] reads under `data_dir`, but pointed at
/// `~/.cache/huggingface`). Returns `None` when the pair is absent so the on-device test skips.
#[cfg(target_os = "macos")]
fn wan_a14b_cached_lightning(engine_id: &str) -> Option<(PathBuf, PathBuf)> {
    let subdir = match engine_id {
        "wan2_2_t2v_14b" => "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1",
        "wan2_2_i2v_14b" => "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1",
        _ => return None,
    };
    let home = std::env::var("HOME").ok()?;
    let cache = PathBuf::from(&home)
        .join(".cache/huggingface/hub/models--lightx2v--Wan2.2-Lightning/snapshots");
    for entry in std::fs::read_dir(&cache).ok()?.flatten() {
        let base = entry.path().join(subdir);
        let high = base.join("high_noise_model.safetensors");
        let low = base.join("low_noise_model.safetensors");
        if high.is_file() && low.is_file() {
            return Some((high, low));
        }
    }
    None
}

/// **sc-10049 (epic 10043) — the on-device close of the loop on sc-10030.** Drives the REAL
/// Wan2.2 T2V-A14B **q4** tier through the exact engine path a job uses (`run_video_generation`
/// → `crate::inference_runtime::load` → `Generator::generate`) with the Lightning distill pair installed as
/// **forward-time additive adapters** on the pre-quantized (packed) experts. This is the exact
/// case that FAILED before this epic with the mlx-gen `model.rs:614` rejection —
/// `"LoRA adapters on a pre-quantized snapshot need dequantize-then-merge … not yet wired"` —
/// and must now complete a 4-step distilled clip with the base STAYING packed (the low-memory-Mac
/// guarantee this epic exists for: NO ~28 GB/expert dense dequant spike).
///
/// Three sub-cases on the same cached q4 tier:
///   1. **Lightning ON, 4 steps** — the Lightning high/low pair (per-expert tagged) as additive
///      adapters; asserts a coherent multi-frame clip (the additive path completed, no 614 error).
///   2. **Lightning OFF, multi-step CFG** — no adapters, several CFG steps; the native recipe
///      still runs on the packed tier (regression guard the toggle-off path is intact).
///   3. **Lightning ON + a plain user LoRA** — the distill pair PLUS a single-file plain LoRA
///      (the additive user-LoRA path on a packed base). A real Civitai-style LoRA is used when
///      `SCENEWORKS_WAN_USER_LORA` points at one; otherwise the low-noise Lightning half doubles
///      as a valid single-file plain-LoRA fixture (same PEFT `diffusion_model.`-prefixed keys),
///      still exercising the plain-LoRA additive install onto the packed experts.
///
/// Peak RSS is sampled around each generation and printed so the run's log is the memory evidence
/// (a dequant-then-merge of a 14B bf16 expert would spike ~28 GB/expert; the packed q4 path holds
/// far below that). `#[ignore]` — needs the cached q4 tier + the Lightning pair + a Metal device.
///
/// ```sh
/// # tiers + Lightning are auto-discovered in ~/.cache/huggingface; override the tier root with
/// # SCENEWORKS_WAN_T2V_14B_TIER_OUT and a user LoRA with SCENEWORKS_WAN_USER_LORA if desired.
/// cargo test -p sceneworks-worker --release --lib \
///   wan_a14b_lightning_additive_ondevice -- --ignored --nocapture
/// ```
#[cfg(target_os = "macos")]
#[ignore = "loads the real Wan2.2 T2V-A14B q4 tier + Lightning pair; run manually on a Mac (sc-10049)"]
#[test]
fn wan_a14b_lightning_additive_ondevice() {
    const ENGINE: &str = "wan2_2_t2v_14b";
    let Some(tier) = wan_a14b_cached_tier(
        "SCENEWORKS_WAN_T2V_14B_TIER_OUT",
        "SceneWorks/wan2.2-t2v-a14b-mlx",
        "q4",
    ) else {
        eprintln!(
            "skipping wan_a14b_lightning_additive_ondevice: no complete q4 T2V-A14B tier in \
                 ~/.cache/huggingface (or SCENEWORKS_WAN_T2V_14B_TIER_OUT/q4)"
        );
        return;
    };
    let Some((light_high, light_low)) = wan_a14b_cached_lightning(ENGINE) else {
        eprintln!(
            "skipping wan_a14b_lightning_additive_ondevice: Lightning distill pair not cached"
        );
        return;
    };
    eprintln!("q4 tier   → {}", tier.display());
    eprintln!("lightning → {}", light_high.display());

    // Cap the buffer cache so the sequential heavy loads release between sub-cases (sc-5567).
    mlx_rs::memory::set_cache_limit(0);

    // Sub-case common frame/coherence assertions.
    fn assert_coherent(label: &str, decoded: &DecodedVideo, steps: u32) {
        assert!(
            decoded.frames.len() > 1,
            "{label}: got {} frames, expected a multi-frame clip",
            decoded.frames.len()
        );
        assert!(steps > 0, "{label}: denoise progress streamed");
        assert!(
            decoded
                .frames
                .iter()
                .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize),
            "{label}: frames are RGB8-sized"
        );
        let f0 = &decoded.frames[0];
        let mean = f0.pixels.iter().map(|&p| p as f64).sum::<f64>() / f0.pixels.len() as f64;
        let var = f0
            .pixels
            .iter()
            .map(|&p| (p as f64 - mean).powi(2))
            .sum::<f64>()
            / f0.pixels.len() as f64;
        assert!(
            var.sqrt() > 3.0,
            "{label}: frame 0 looks degenerate (std {:.2}) — additive load likely broken",
            var.sqrt()
        );
        eprintln!(
            "{label}: OK — {} frames, {steps} steps, frame0 std {:.2}",
            decoded.frames.len(),
            var.sqrt()
        );
    }

    let run = |label: &str, adapters: Vec<AdapterSpec>, steps: u32, guidance: Option<f32>| {
        let input = VideoGenInput {
            sampler: None,
            scheduler: None,
            engine_id: ENGINE,
            model_dir: tier.clone(),
            // Pre-packed q4 tier: config.json is authoritative, so load with None (the worker
            // path does the same). Adapters install ADDITIVELY on the packed experts.
            quant: None,
            adapters: PreparedVideoAdapters {
                specs: adapters,
                pins: BTreeMap::new(),
            },
            prompt: "a calm ocean wave at sunset, cinematic".to_owned(),
            width: 256,
            height: 256,
            frames: 5,
            fps: 16,
            steps: Some(steps),
            guidance,
            seed: 7,
            ..VideoGenInput::default()
        };
        let cancel = CancelFlag::new();
        let mut n_steps = 0u32;
        let mut on_progress = |p: Progress| {
            if let Progress::Step { .. } = p {
                n_steps += 1;
            }
        };
        // Reset the MLX GPU allocator's peak counter so `get_peak_memory` below reports THIS
        // sub-case's peak — the number a dense dequant-then-merge would blow up (a 14B bf16
        // expert dequant is ~28 GB/expert; the packed q4 additive path stays far below that).
        mlx_rs::memory::reset_peak_memory();
        let decoded = run_video_generation(input, &cancel, &mut on_progress)
            .unwrap_or_else(|e| panic!("{label} generation failed: {e:?}"));
        assert_coherent(label, &decoded, n_steps);
        let mlx_peak_gib = mlx_rs::memory::get_peak_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "{label}: MLX peak GPU mem {mlx_peak_gib:.2} GiB, process RSS {} MiB",
            peak_rss_mib()
        );
        // Guard: the packed q4 additive path must hold well under a dense dequant spike. Two
        // dequantized 14B bf16 experts alone would be ~56 GB resident; assert the MLX peak stays
        // below a generous 40 GB ceiling so a regression that dequantizes-then-merges is caught.
        assert!(
            mlx_peak_gib < 40.0,
            "{label}: MLX peak {mlx_peak_gib:.2} GiB — a dense per-expert dequant spike \
                 (~28 GB/expert) appears to have happened; the packed q4 additive path regressed"
        );
        mlx_rs::memory::clear_cache();
    };

    // 1) Lightning ON, 4 steps — the exact pre-epic model.rs:614 failure case, now additive.
    run(
        "q4+lightning(4-step)",
        vec![
            moe_adapter(light_high.clone(), 1.0, AdapterKind::Lora, MoeExpert::High),
            moe_adapter(light_low.clone(), 1.0, AdapterKind::Lora, MoeExpert::Low),
        ],
        4,
        None,
    );

    // 2) Lightning OFF — native multi-step CFG on the packed tier (regression guard).
    run("q4+lightning-off(6-step CFG)", Vec::new(), 6, Some(5.0));

    // 3) Lightning ON + a plain single-file user LoRA (additive user-LoRA on a packed base).
    let user_lora = std::env::var("SCENEWORKS_WAN_USER_LORA")
        .ok()
        .map(|s| PathBuf::from(s.trim().to_owned()))
        .filter(|p| p.is_file())
        // Fall back to the low-noise Lightning half as a valid single-file plain LoRA fixture.
        .unwrap_or_else(|| light_low.clone());
    eprintln!("user LoRA → {}", user_lora.display());
    run(
        "q4+lightning+userLoRA",
        vec![
            moe_adapter(light_high.clone(), 1.0, AdapterKind::Lora, MoeExpert::High),
            moe_adapter(light_low.clone(), 1.0, AdapterKind::Lora, MoeExpert::Low),
            // Single-file → shared across both experts (moe_expert: None), the plain-LoRA
            // additive path (the exact user-Civitai-LoRA shape).
            AdapterSpec::new(user_lora, 0.6, AdapterKind::Lora),
        ],
        4,
        None,
    );
}

/// Best-effort current-process resident set size in MiB, read dependency-free via `ps -o rss=`
/// (macOS reports RSS in KiB). Used only to print memory evidence in the on-device tests — a
/// coarse guard that the packed q4 additive path holds well below a dense per-expert dequant
/// spike (~28 GB/expert). Returns 0 when `ps` is unavailable / unparsable (evidence-only).
#[cfg(target_os = "macos")]
fn peak_rss_mib() -> u64 {
    let pid = std::process::id().to_string();
    let out = match std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
    {
        Ok(o) if o.status.success() => o.stdout,
        _ => return 0,
    };
    String::from_utf8_lossy(&out)
        .trim()
        .parse::<u64>()
        .map(|kib| kib / 1024)
        .unwrap_or(0)
}

/// **sc-10049 (epic 10043) — the I2V sibling of [`wan_a14b_lightning_additive_ondevice`].**
/// Drives the REAL Wan2.2 **I2V**-A14B **q4** tier with a synthesized start frame + the Lightning
/// distill pair installed additively on the packed experts. Same close-the-loop assertion as the
/// T2V case (the pre-epic `model.rs:614` rejection is gone; a 4-step distilled clip completes with
/// the base staying packed), for the image-to-video engine. A start image is REQUIRED for I2V, so
/// the test builds a small gradient RGB8 frame (no asset store needed) and passes it as the
/// `Conditioning::Reference`. Prints the MLX GPU peak per sub-case as the memory evidence and
/// asserts it holds below the dense-dequant ceiling. `#[ignore]` — needs the cached I2V q4 tier +
/// the I2V Lightning pair + a Metal device.
///
/// ```sh
/// cargo test -p sceneworks-worker --release --lib \
///   wan_i2v_a14b_lightning_additive_ondevice -- --ignored --nocapture
/// ```
#[cfg(target_os = "macos")]
#[ignore = "loads the real Wan2.2 I2V-A14B q4 tier + Lightning pair; run manually on a Mac (sc-10049)"]
#[test]
fn wan_i2v_a14b_lightning_additive_ondevice() {
    const ENGINE: &str = "wan2_2_i2v_14b";
    let Some(tier) = wan_a14b_cached_tier(
        "SCENEWORKS_WAN_I2V_14B_TIER_OUT",
        "SceneWorks/wan2.2-i2v-a14b-mlx",
        "q4",
    ) else {
        eprintln!(
            "skipping wan_i2v_a14b_lightning_additive_ondevice: no complete q4 I2V-A14B tier"
        );
        return;
    };
    let Some((light_high, light_low)) = wan_a14b_cached_lightning(ENGINE) else {
        eprintln!("skipping wan_i2v_a14b_lightning_additive_ondevice: Lightning pair not cached");
        return;
    };
    eprintln!("q4 I2V tier → {}", tier.display());

    mlx_rs::memory::set_cache_limit(0);

    // A small non-flat start frame (diagonal gradient) so the VAE-encoded `y` is meaningful.
    let (w, h) = (256u32, 256u32);
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            pixels.push((x % 256) as u8);
            pixels.push((y % 256) as u8);
            pixels.push(((x + y) % 256) as u8);
        }
    }
    let start = gen_core::Image {
        width: w,
        height: h,
        pixels,
    };
    let conditioning = vec![Conditioning::Reference {
        image: start,
        strength: None,
    }];

    let run = |label: &str, adapters: Vec<AdapterSpec>, steps: u32, guidance: Option<f32>| {
        let input = VideoGenInput {
            sampler: None,
            scheduler: None,
            engine_id: ENGINE,
            model_dir: tier.clone(),
            quant: None,
            adapters: PreparedVideoAdapters {
                specs: adapters,
                pins: BTreeMap::new(),
            },
            conditioning: conditioning.clone(),
            prompt: "a calm ocean wave at sunset, cinematic".to_owned(),
            width: w,
            height: h,
            frames: 5,
            fps: 16,
            steps: Some(steps),
            guidance,
            seed: 7,
            ..VideoGenInput::default()
        };
        let cancel = CancelFlag::new();
        let mut n_steps = 0u32;
        let mut on_progress = |p: Progress| {
            if let Progress::Step { .. } = p {
                n_steps += 1;
            }
        };
        mlx_rs::memory::reset_peak_memory();
        let decoded = run_video_generation(input, &cancel, &mut on_progress)
            .unwrap_or_else(|e| panic!("{label} I2V generation failed: {e:?}"));
        assert!(
            decoded.frames.len() > 1,
            "{label}: expected a multi-frame clip, got {}",
            decoded.frames.len()
        );
        assert!(n_steps > 0, "{label}: denoise progress streamed");
        assert!(
            decoded
                .frames
                .iter()
                .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize),
            "{label}: frames RGB8-sized"
        );
        let f0 = &decoded.frames[0];
        let mean = f0.pixels.iter().map(|&p| p as f64).sum::<f64>() / f0.pixels.len() as f64;
        let var = f0
            .pixels
            .iter()
            .map(|&p| (p as f64 - mean).powi(2))
            .sum::<f64>()
            / f0.pixels.len() as f64;
        assert!(
            var.sqrt() > 3.0,
            "{label}: frame 0 degenerate (std {:.2})",
            var.sqrt()
        );
        let mlx_peak_gib = mlx_rs::memory::get_peak_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "{label}: OK — {} frames, {n_steps} steps, std {:.2}, MLX peak {mlx_peak_gib:.2} GiB",
            decoded.frames.len(),
            var.sqrt()
        );
        assert!(
            mlx_peak_gib < 40.0,
            "{label}: MLX peak {mlx_peak_gib:.2} GiB — dense dequant spike; q4 additive regressed"
        );
        mlx_rs::memory::clear_cache();
    };

    // I2V q4 Lightning ON (4-step) — the close-the-loop case for the image-to-video engine.
    run(
        "i2v-q4+lightning(4-step)",
        vec![
            moe_adapter(light_high, 1.0, AdapterKind::Lora, MoeExpert::High),
            moe_adapter(light_low, 1.0, AdapterKind::Lora, MoeExpert::Low),
        ],
        4,
        None,
    );
}

/// Real in-process load+generate verification for the Wan2.2 **TI2V-5B** quant-matrix tiers
/// (sc-9941, epic 8506) — the single-expert sibling of [`wan_t2v_14b_tier_real_weights`]. For each
/// tier subdir present under `$SCENEWORKS_WAN_TI2V_5B_TIER_OUT` (`bf16/`/`q8/`/`q4/`, the
/// wan_ti2v_5b_tier_build output), loads the tier through the SAME engine path a job uses
/// (`run_video_generation`, `quant: None` — the pre-packed config.json is authoritative) and
/// denoises a tiny text-to-video clip, asserting the frames come back RGB8-sized and NON-degenerate
/// (real pixel variance, so a broken packed load surfaces instead of silent noise). This is the
/// on-device evidence that every hosted 5B tier loads packed (single `model.safetensors`
/// transformer) with no install-time convert peak. Runs a few CFG steps so it is self-contained;
/// output is a coherence check, not a quality bar. `#[ignore]` — needs the built tiers + a Metal
/// device; the cache limit is capped so loading bf16 then q8 then q4 in one process does not
/// accumulate residue (sc-5567).
///
/// ```sh
/// export SCENEWORKS_WAN_TI2V_5B_TIER_OUT=<tier-out-root>   # holds bf16/ q8/ q4/
/// cargo test -p sceneworks-worker --release --lib wan_ti2v_5b_tier_real_weights -- --ignored --nocapture
/// ```
#[cfg(target_os = "macos")]
#[ignore = "loads the built Wan2.2 TI2V-5B tiers; run manually on a Mac where they are present"]
#[test]
fn wan_ti2v_5b_tier_real_weights() {
    let Some(root) = std::env::var_os("SCENEWORKS_WAN_TI2V_5B_TIER_OUT").map(PathBuf::from) else {
        eprintln!("skipping wan_ti2v_5b_tier_real_weights: set SCENEWORKS_WAN_TI2V_5B_TIER_OUT");
        return;
    };
    // Cap the buffer cache so three sequential loads release between tiers (sc-5567).
    mlx_rs::memory::set_cache_limit(0);
    let mut verified = 0;
    for tier in ["bf16", "q8", "q4"] {
        let dir = root.join(tier);
        if !wan_tier_is_complete(&dir, WAN_TI2V_5B_TIER_FILES) {
            eprintln!("skipping {tier}: {} is not a complete tier", dir.display());
            continue;
        }
        eprintln!("verifying {tier} tier → {}", dir.display());
        let input = VideoGenInput {
            sampler: None,
            scheduler: None,
            engine_id: "wan2_2_ti2v_5b",
            model_dir: dir.clone(),
            // Pre-packed tier: config.json carries the quant; the engine reconstructs the
            // transformer packed and rejects a conflicting override, so load with None (the worker
            // path does the same in resolve_wan_tier_dir_and_quant).
            quant: None,
            prompt: "a calm ocean wave at sunset, cinematic".to_owned(),
            width: 256,
            height: 256,
            frames: 5,
            fps: 24,
            steps: Some(8),
            seed: 7,
            ..VideoGenInput::default()
        };
        let cancel = CancelFlag::new();
        let mut steps = 0u32;
        let mut on_progress = |progress: Progress| {
            if let Progress::Step { .. } = progress {
                steps += 1;
            }
        };
        let decoded = run_video_generation(input, &cancel, &mut on_progress)
            .unwrap_or_else(|e| panic!("{tier} tier TI2V-5B generation failed: {e:?}"));
        assert!(
            decoded.frames.len() > 1,
            "{tier}: got {} frames, expected a multi-frame clip",
            decoded.frames.len()
        );
        assert!(steps > 0, "{tier}: denoise progress streamed");
        assert!(
            decoded
                .frames
                .iter()
                .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize),
            "{tier}: frames are RGB8-sized"
        );
        // Non-degenerate: a broken packed load tends to decode to a flat/NaN frame. Require real
        // spatial variance in the first frame.
        let f0 = &decoded.frames[0];
        let mean = f0.pixels.iter().map(|&p| p as f64).sum::<f64>() / f0.pixels.len() as f64;
        let var = f0
            .pixels
            .iter()
            .map(|&p| (p as f64 - mean).powi(2))
            .sum::<f64>()
            / f0.pixels.len() as f64;
        assert!(
            var.sqrt() > 3.0,
            "{tier}: frame 0 looks degenerate (std {:.2}) — packed load likely broken",
            var.sqrt()
        );
        mlx_rs::memory::clear_cache();
        verified += 1;
    }
    assert!(
        verified > 0,
        "no tier subdirs found under SCENEWORKS_WAN_TI2V_5B_TIER_OUT"
    );
    eprintln!("verified {verified} tier(s)");
}

/// Real in-process load+generate verification for the Wan2.2 **I2V-A14B** quant-matrix tiers
/// (sc-9943, epic 8506) — the image→video sibling of [`wan_t2v_14b_tier_real_weights`]. For each
/// tier subdir present under `$SCENEWORKS_WAN_I2V_14B_TIER_OUT` (`bf16/`/`q8/`/`q4/`, the
/// wan_i2v_14b_tier_build output), loads the tier through the SAME engine path a job uses
/// (`run_video_generation`, `quant: None` — the pre-packed config.json is authoritative) and,
/// conditioning on a synthetic START IMAGE (the I2V in_dim-36 image-concat path a T2V run does not
/// exercise), denoises a tiny clip — asserting the frames come back RGB8-sized and NON-degenerate
/// (real pixel variance, so a broken packed load or a mis-wired image-cond path surfaces instead of
/// silent noise). This is the on-device evidence that every hosted I2V tier loads packed with no
/// install-time convert peak AND drives the image conditioning. Runs a few CFG steps WITHOUT the
/// Lightning distill so it is self-contained (no LoRA download); output is a coherence check, not a
/// quality bar. `#[ignore]` — needs the built tiers (~28–69 GB each) + a big-memory Mac; the cache
/// limit is capped so loading bf16 then q8 then q4 in one process does not accumulate residue
/// (sc-5567).
///
/// ```sh
/// export SCENEWORKS_WAN_I2V_14B_TIER_OUT=<tier-out-root>   # holds bf16/ q8/ q4/
/// cargo test -p sceneworks-worker --release --lib wan_i2v_14b_tier_real_weights -- --ignored --nocapture
/// ```
#[cfg(target_os = "macos")]
#[ignore = "loads the built Wan2.2 I2V-A14B tiers; run manually on a Mac where they are present"]
#[test]
fn wan_i2v_14b_tier_real_weights() {
    let Some(root) = std::env::var_os("SCENEWORKS_WAN_I2V_14B_TIER_OUT").map(PathBuf::from) else {
        eprintln!("skipping wan_i2v_14b_tier_real_weights: set SCENEWORKS_WAN_I2V_14B_TIER_OUT");
        return;
    };
    const W: u32 = 256;
    const H: u32 = 256;
    // A non-degenerate synthetic start frame (a smooth two-axis gradient) so the image-concat
    // conditioning carries real content the engine can propagate — fit through the SAME
    // `fit_engine_image` the I2V resolve path calls, so the reference reaches the engine exactly
    // as a job's would.
    let source = {
        let mut pixels = Vec::with_capacity((W * H * 3) as usize);
        for y in 0..H {
            for x in 0..W {
                pixels.push((x * 255 / W) as u8);
                pixels.push((y * 255 / H) as u8);
                pixels.push(128);
            }
        }
        crate::image_jobs::fit_engine_image(
            Image {
                width: W,
                height: H,
                pixels,
            },
            W,
            H,
            "pad",
        )
        .expect("fit synthetic I2V start frame")
    };
    // Cap the buffer cache so three sequential heavy loads release between tiers (sc-5567).
    mlx_rs::memory::set_cache_limit(0);
    let mut verified = 0;
    for tier in ["bf16", "q8", "q4"] {
        let dir = root.join(tier);
        if !wan_tier_is_complete(&dir, WAN_A14B_TIER_FILES) {
            eprintln!("skipping {tier}: {} is not a complete tier", dir.display());
            continue;
        }
        eprintln!("verifying {tier} tier → {}", dir.display());
        let input = VideoGenInput {
            sampler: None,
            scheduler: None,
            engine_id: "wan2_2_i2v_14b",
            model_dir: dir.clone(),
            // Pre-packed tier: config.json carries the quant; the engine reconstructs the experts
            // packed and rejects a conflicting override, so load with None (the worker path does
            // the same in resolve_wan_tier_dir_and_quant).
            quant: None,
            // The I2V-defining input: a source frame the engine VAE-encodes into its channel-concat
            // conditioning (the in_dim-36 path). Without it the I2V engine errors, so this also
            // proves the image-cond wiring on each packed tier.
            conditioning: vec![Conditioning::Reference {
                image: source.clone(),
                strength: None,
            }],
            prompt: "the camera slowly pushes in, cinematic".to_owned(),
            // A few CFG steps WITHOUT the Lightning distill — enough to exercise the packed
            // experts + VAE decode and produce non-degenerate frames for a load check.
            width: W,
            height: H,
            frames: 5,
            fps: 16,
            steps: Some(6),
            guidance: Some(5.0),
            seed: 7,
            ..VideoGenInput::default()
        };
        let cancel = CancelFlag::new();
        let mut steps = 0u32;
        let mut on_progress = |progress: Progress| {
            if let Progress::Step { .. } = progress {
                steps += 1;
            }
        };
        let decoded = run_video_generation(input, &cancel, &mut on_progress)
            .unwrap_or_else(|e| panic!("{tier} tier I2V generation failed: {e:?}"));
        // The engine's temporal VAE fixes the decoded frame count (a 5-latent-frame request
        // decodes to a multi-frame clip for the A14B); assert a real multi-frame clip.
        assert!(
            decoded.frames.len() > 1,
            "{tier}: got {} frames, expected a multi-frame clip",
            decoded.frames.len()
        );
        assert!(steps > 0, "{tier}: denoise progress streamed");
        assert!(
            decoded
                .frames
                .iter()
                .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize),
            "{tier}: frames are RGB8-sized"
        );
        // Non-degenerate: a broken packed load or dropped image-cond tends to decode to a
        // flat/NaN frame. Require real spatial variance in the first frame.
        let f0 = &decoded.frames[0];
        let mean = f0.pixels.iter().map(|&p| p as f64).sum::<f64>() / f0.pixels.len() as f64;
        let var = f0
            .pixels
            .iter()
            .map(|&p| (p as f64 - mean).powi(2))
            .sum::<f64>()
            / f0.pixels.len() as f64;
        assert!(
            var.sqrt() > 3.0,
            "{tier}: frame 0 looks degenerate (std {:.2}) — packed load likely broken",
            var.sqrt()
        );
        mlx_rs::memory::clear_cache();
        verified += 1;
    }
    assert!(
        verified > 0,
        "no tier subdirs found under SCENEWORKS_WAN_I2V_14B_TIER_OUT"
    );
    eprintln!("verified {verified} tier(s)");
}

/// Real-weight image→video fit smoke (sc-6139): proves the Crop/Pad pre-fit reaches the
/// engine and the engine renders the chosen off-aspect output without re-stretching. A
/// solid-color SQUARE source is fit to a 448×256 landscape via the SAME `fit_engine_image`
/// the I2V resolve paths call — `pad` letterboxes (black side bars), `crop` fills+trims —
/// asserted deterministically; then the pad-fit reference drives a tiny TI2V-5B I2V clip and
/// the decoded frames are asserted to be exactly 448×256 (a re-stretch would change the
/// aspect). Frame 0 is dumped to `$TMPDIR/sc6139_i2v_pad_frame0.png` for a visual bar check.
/// `#[ignore]` — needs the converted TI2V-5B weights; run manually on a Mac where present.
#[cfg(target_os = "macos")]
#[ignore = "loads the real Wan2.2 TI2V-5B weights; run manually on a Mac with them present"]
#[test]
fn image_to_video_fit_real_weights() {
    // Off-aspect output: a square source must letterbox (pad) or fill+trim (crop).
    const OUT_W: u32 = 448; // 14·32
    const OUT_H: u32 = 256; // 8·32
                            // A solid non-black square so pad's black bars are unambiguous against the content.
    let mk_square = || Image {
        width: 256,
        height: 256,
        pixels: [200u8, 80, 40].repeat((256 * 256) as usize),
    };
    let is_black_col = |img: &Image, x: u32| -> bool {
        (0..img.height).all(|y| {
            let i = ((y * img.width + x) * 3) as usize;
            img.pixels[i] == 0 && img.pixels[i + 1] == 0 && img.pixels[i + 2] == 0
        })
    };

    // PAD: contained (fit height), centered → black bars on the left/right edges.
    let padded =
        crate::image_jobs::fit_engine_image(mk_square(), OUT_W, OUT_H, "pad").expect("pad fit");
    assert_eq!((padded.width, padded.height), (OUT_W, OUT_H));
    assert!(is_black_col(&padded, 0), "pad: left edge is a black bar");
    assert!(
        is_black_col(&padded, OUT_W - 1),
        "pad: right edge is a black bar"
    );
    let ci = ((OUT_H / 2 * OUT_W + OUT_W / 2) * 3) as usize;
    assert_eq!(
        &padded.pixels[ci..ci + 3],
        &[200, 80, 40],
        "pad: center keeps the source color"
    );

    // CROP: covered (fit width), center-cropped → fully filled, no black border.
    let cropped =
        crate::image_jobs::fit_engine_image(mk_square(), OUT_W, OUT_H, "crop").expect("crop fit");
    assert_eq!((cropped.width, cropped.height), (OUT_W, OUT_H));
    assert!(
        !is_black_col(&cropped, 0),
        "crop: left edge is filled, not a bar"
    );
    assert!(
        !is_black_col(&cropped, OUT_W - 1),
        "crop: right edge is filled, not a bar"
    );

    // Real-weight run: the pad-fit reference drives a tiny TI2V-5B I2V clip. If the engine
    // re-stretched the reference it could not land at the output aspect; asserting the decoded
    // frames are exactly OUT_W×OUT_H confirms the pre-fit reference is consumed as-is.
    let Some(model_dir) = wan_5b_dir() else {
        eprintln!("skipping image_to_video_fit_real_weights: no converted TI2V-5B dir found");
        return;
    };
    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id: "wan2_2_ti2v_5b",
        model_dir,
        conditioning: vec![Conditioning::Reference {
            image: padded,
            strength: None,
        }],
        prompt: "a slow gentle camera move, cinematic".to_owned(),
        width: OUT_W,
        height: OUT_H,
        frames: 5,
        fps: 16,
        steps: Some(8),
        seed: 7,
        ..VideoGenInput::default()
    };
    let cancel = CancelFlag::new();
    let mut steps = 0u32;
    let mut on_progress = |progress: Progress| {
        if let Progress::Step { .. } = progress {
            steps += 1;
        }
    };
    let decoded = run_video_generation(input, &cancel, &mut on_progress)
        .expect("TI2V-5B I2V generation from a pad-fit square reference");
    assert_eq!(decoded.frames.len(), 5, "5 frames (1 + 4·1)");
    assert!(steps > 0, "denoise progress streamed");
    for f in &decoded.frames {
        assert_eq!(
            (f.width, f.height),
            (OUT_W, OUT_H),
            "engine renders the requested off-aspect output (no re-stretch)"
        );
        assert_eq!(f.pixels.len(), (f.width * f.height * 3) as usize);
    }
    // Dump frame 0 so the pad letterbox is visually verifiable.
    let frame0 = &decoded.frames[0];
    if let Some(buf) = image::RgbImage::from_raw(frame0.width, frame0.height, frame0.pixels.clone())
    {
        let out = std::env::temp_dir().join("sc6139_i2v_pad_frame0.png");
        let _ = buf.save(&out);
        eprintln!("wrote pad-fit I2V frame 0 to {}", out.display());
    }
}

/// Real-weight perf probe for the TI2V-5B (sc-4997): measures the load / DiT-denoise /
/// VAE-decode wall-clock split at a configurable resolution, frame count, step count, and
/// CFG — to ground the "under 10 min" target on real numbers instead of estimates. Env-driven
/// so configs run without recompiling. MUST be `--release` (debug MLX timing is meaningless):
///   SCENEWORKS_MLX_WAN5B_DIR=~/.cache/mlx-gen-models/wan_2_2_ti2v_5b_mlx_bf16 \
///   WAN_TIMING_W=1280 WAN_TIMING_H=720 WAN_TIMING_FRAMES=121 WAN_TIMING_STEPS=20 WAN_TIMING_CFG=on \
///   cargo test -p sceneworks-worker --release --lib wan_5b_timing -- --ignored --nocapture
/// CFG: `off`/`1` ⇒ guide 1.0 (no CFG); a number ⇒ that scale; `on`/unset ⇒ engine default (5.0).
#[cfg(target_os = "macos")]
#[test]
#[ignore = "real-weight perf probe; needs the converted TI2V-5B snapshot + a Metal device"]
fn wan_5b_timing() {
    use std::time::Instant;
    let Some(model_dir) = wan_5b_dir() else {
        eprintln!("skipping wan_5b_timing: no converted TI2V-5B dir found");
        return;
    };
    let env_u32 = |k: &str, d: u32| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(d)
    };
    let width = env_u32("WAN_TIMING_W", 1280);
    let height = env_u32("WAN_TIMING_H", 720);
    let frames = env_u32("WAN_TIMING_FRAMES", 121);
    let steps = env_u32("WAN_TIMING_STEPS", 20);
    let guidance = match std::env::var("WAN_TIMING_CFG")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("off") | Some("1") | Some("1.0") => Some(1.0_f32),
        Some("on") | Some("") | None => None,
        Some(other) => other.parse().ok(),
    };
    // Optional MLX memory-limit override (GB): lowers `get_memory_limit()` so the z48 vae22
    // decode tile planner (`auto_tiling_budgeted`) picks SMALLER tiles — to test whether a
    // smaller decode working-set is faster than the default "largest tile under budget" (sc-5089).
    let mem_limit_gb = env_u32("WAN_TIMING_MEM_LIMIT_GB", 0);
    if mem_limit_gb > 0 {
        let prev = mlx_rs::memory::set_memory_limit((mem_limit_gb as usize) * 1024 * 1024 * 1024);
        eprintln!(
            "WAN5B_TIMING mem_limit set to {mem_limit_gb} GB (was {:.0} GB)",
            prev as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    mlx_rs::memory::reset_peak_memory();
    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id: "wan2_2_ti2v_5b",
        model_dir,
        prompt: "a calm ocean wave at sunset, cinematic".to_owned(),
        width,
        height,
        frames,
        fps: 24,
        steps: Some(steps),
        guidance,
        seed: 7,
        ..VideoGenInput::default()
    };
    let cancel = CancelFlag::new();
    let start = Instant::now();
    let mut first_step: Option<Instant> = None;
    let mut last_step: Option<Instant> = None;
    let mut decode_at: Option<Instant> = None;
    let mut dit_peak_bytes: Option<usize> = None;
    let mut on_progress = |progress: Progress| match progress {
        Progress::Step { .. } => {
            let now = Instant::now();
            first_step.get_or_insert(now);
            last_step = Some(now);
        }
        Progress::Decoding => {
            decode_at.get_or_insert(Instant::now());
            // Peak so far = the DiT-denoise peak (the VAE decode is the *next* stage).
            dit_peak_bytes.get_or_insert(mlx_rs::memory::get_peak_memory());
        }
        Progress::Loading(_) => {}
        Progress::PromptEncodingComplete
        | Progress::PromptUpsamplingComplete
        | Progress::PostProcessing => {}
        Progress::ConditioningComplete | Progress::Upsampling { .. } => {}
    };
    let decoded = run_video_generation(input, &cancel, &mut on_progress).expect("5B generation");
    let end = Instant::now();
    let total_peak_bytes = mlx_rs::memory::get_peak_memory();
    let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    let secs = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64();
    let fs = first_step.unwrap_or(start);
    let dec = decode_at.or(last_step).unwrap_or(end);
    eprintln!(
        "WAN5B_TIMING {width}x{height} frames={frames} steps={steps} cfg={} => \
             total={:.1}s load={:.1}s dit={:.1}s vae={:.1}s | peak_dit={:.0}GB peak_total={:.0}GB \
             out_frames={}",
        guidance.map_or_else(|| "5.0(default)".to_owned(), |g| format!("{g}")),
        secs(start, end),
        secs(start, fs),
        secs(fs, dec),
        secs(dec, end),
        gib(dit_peak_bytes.unwrap_or(0)),
        gib(total_peak_bytes),
        decoded.frames.len(),
    );
}

/// LTX model-id → engine-id mapping (both base + eros load the one engine model).
#[cfg(target_os = "macos")]
#[test]
fn ltx_engine_id_maps_base_and_eros() {
    assert_eq!(ltx_engine_id("ltx_2_3"), Some("ltx_2_3"));
    assert_eq!(ltx_engine_id("ltx_2_3_eros"), Some("ltx_2_3"));
    assert_eq!(ltx_engine_id("ltx_2_5"), Some("ltx_2_5"));
    assert_eq!(ltx_engine_id("wan_2_2"), None);
    assert_eq!(ltx_engine_id("z_image_turbo"), None);
}

/// SC-21578: omission is the product default, but an explicit unknown/type-mismatched selector
/// must never become the distilled component by accident.
#[cfg(target_os = "macos")]
#[test]
fn ltx25_transformer_variant_defaults_and_refuses_unknown_values() {
    let base = request(json!({ "projectId": "p", "model": "ltx_2_5", "prompt": "a fox" }));
    assert_eq!(
        ltx25_transformer_variant(&base).unwrap(),
        Ltx25TransformerVariant::Distilled
    );
    let dev = request(json!({
        "projectId": "p", "model": "ltx_2_5", "prompt": "a fox",
        "advanced": { "transformerVariant": "dev" }
    }));
    assert_eq!(
        ltx25_transformer_variant(&dev).unwrap(),
        Ltx25TransformerVariant::Dev
    );
    for invalid in [json!("turbo"), json!(30), json!(false)] {
        if !invalid.is_string() {
            let payload = json!({"projectId":"p","model":"ltx_2_5","prompt":"a fox",
                "advanced":{"transformerVariant":invalid}});
            let payload = payload.as_object().unwrap();
            assert!(VideoRequest::from_resolved(payload, payload).is_err());
            continue;
        }
        let invalid = request(json!({
            "projectId": "p", "model": "ltx_2_5", "prompt": "a fox",
            "advanced": { "transformerVariant": invalid }
        }));
        assert!(ltx25_transformer_variant(&invalid).is_err());
    }
}

#[cfg(native_lane)]
#[test]
fn ltx25_generation_controls_reach_typed_provider_options_and_explicit_duration_wins() {
    let automatic = request(json!({
        "projectId": "p",
        "model": "ltx_2_5",
        "prompt": "a fox",
        "fps": 25,
        "modelManifestEntry": { "limits": { "hardMaxDuration": 15 } },
        "advanced": {
            "vaeDecoder": "diffusion",
            "autoDuration": true,
            "autoDurationMinSeconds": 2,
            "autoDurationMaxSeconds": 15,
            "temporalUpsampleRounds": 2
        }
    }));
    let options = ltx25_generation_options(&automatic).expect("valid LTX-2.5 controls");
    assert!(options.use_diffusion_decoder);
    assert_eq!(options.temporal_upsample_rounds, Some(2));
    assert_eq!(
        options.auto_duration,
        Some(gen_core::duration_head::AutoDurationRange {
            min_seconds: 2.0,
            max_seconds: 15.0,
        })
    );
    assert_eq!(
        options.planning_frames, 377,
        "admission plans against the max range aligned up to 8k+1"
    );

    let explicit = request(json!({
        "projectId": "p",
        "model": "ltx_2_5",
        "prompt": "a fox",
        "duration": 7,
        "fps": 25,
        "advanced": {
            "autoDuration": true,
            "autoDurationMinSeconds": 2,
            "autoDurationMaxSeconds": -1
        }
    }));
    let options = ltx25_generation_options(&explicit).expect("explicit duration wins");
    assert_eq!(options.auto_duration, None);
    assert_eq!(options.planning_frames, 177);
    let malformed = json!({"projectId":"p","model":"ltx_2_5","prompt":"a fox",
        "duration":7,"advanced":{"autoDurationMinSeconds":"ignored"}});
    let malformed = malformed.as_object().unwrap();
    assert!(VideoRequest::from_resolved(malformed, malformed).is_err());

    let wrong_model = request(json!({
        "projectId": "p",
        "model": "ltx_2_3",
        "advanced": { "temporalUpsampleRounds": 1 }
    }));
    assert!(ltx25_generation_options(&wrong_model).is_err());

    // `transformerVariant` is a 2.5-only key like its siblings, and is only ever consulted for
    // `ltx_2_5` — so a non-2.5 request carrying it must fail closed too, not be silently dropped.
    for wrong_model_key in [
        "vaeDecoder",
        "autoDuration",
        "autoDurationMinSeconds",
        "autoDurationMaxSeconds",
        "temporalUpsampleRounds",
        "transformerVariant",
    ] {
        let carried = json!({
            "projectId": "p",
            "model": "ltx_2_3",
            "advanced": { wrong_model_key: "dev" }
        });
        let carried = carried.as_object().unwrap();
        match VideoRequest::from_resolved(carried, carried) {
            Ok(carried) => assert!(
                ltx25_generation_options(&carried).is_err(),
                "advanced.{wrong_model_key} is an LTX-2.5-only control and must be rejected on ltx_2_3"
            ),
            Err(_) => assert!(
                !matches!(wrong_model_key, "vaeDecoder" | "transformerVariant"),
                "text-valued advanced.{wrong_model_key} must reach the model gate"
            ),
        }
    }

    let dead_guidance = request(json!({
        "projectId": "p",
        "model": "ltx_2_5",
        "advanced": { "transformerVariant": "dev", "guidanceScale": 4.2 }
    }));
    assert!(ltx25_generation_options(&dead_guidance).is_err());
}

/// Both lanes' `VideoGenInput` must NAME their fitted-memory axes rather than inherit the
/// `..VideoGenInput::default()` `None`/`None`, which admission reads as "no declared pipeline
/// shape" and which therefore can never match measured curve evidence
/// (`curve_evidence_covers_request` / `fitted_or_floor_phase_peaks` both bail on either `None`).
/// The candle arm inherited them, so no candle `ltx_2_5` request could reach its curves.
///
/// This asserts the ONE shared derivation both arms now feed those two fields from, and that each
/// arm's struct literal actually names them.
#[cfg(native_lane)]
#[test]
fn ltx_memory_axes_declare_one_pipeline_shape_for_both_lanes() {
    use sceneworks_core::memory_calibration::{
        Ltx25Decoder, Ltx25TransformerVariant as MemVariant,
    };

    let axes = |model: &str, advanced: Value| {
        let request = request(json!({
            "projectId": "p", "model": model, "prompt": "a fox", "advanced": advanced
        }));
        let options = ltx25_generation_options(&request).expect("valid controls");
        ltx_memory_axes(&request, options.use_diffusion_decoder).expect("memory axes resolve")
    };

    // ltx_2_5 default (distilled) + conv decoder.
    assert_eq!(
        axes("ltx_2_5", json!({})),
        (Some(MemVariant::Distilled), Some(Ltx25Decoder::Conv))
    );
    // The dev selector reaches the variant axis.
    assert_eq!(
        axes("ltx_2_5", json!({ "transformerVariant": "dev" })),
        (Some(MemVariant::Dev), Some(Ltx25Decoder::Conv))
    );
    // The diffusion VAE selector reaches the decoder axis.
    assert_eq!(
        axes(
            "ltx_2_5",
            json!({ "transformerVariant": "dev", "vaeDecoder": "diffusion" })
        ),
        (Some(MemVariant::Dev), Some(Ltx25Decoder::DiffVae))
    );
    // LTX-2.3 has no variant axis; the MLX arm has always recorded it as the distilled shape.
    assert_eq!(
        axes("ltx_2_3", json!({})),
        (Some(MemVariant::Distilled), Some(Ltx25Decoder::Conv))
    );
    assert_eq!(
        axes("ltx_2_3_eros", json!({})),
        (Some(MemVariant::Distilled), Some(Ltx25Decoder::Conv))
    );

    // A non-LTX model carries no LTX-2.5 axes at all — the candle arm shares one `VideoGenInput`
    // literal with Wan, Mochi and SVD.
    let wan = request(json!({ "projectId": "p", "model": "wan_2_2", "prompt": "a fox" }));
    assert_eq!(
        ltx_memory_axes(&wan, false).expect("non-LTX axes resolve"),
        (None, None)
    );

    // An unknown selector is a payload error here rather than a silent fallback to distilled.
    let invalid = request(json!({
        "projectId": "p", "model": "ltx_2_5", "prompt": "a fox",
        "advanced": { "transformerVariant": "turbo" }
    }));
    assert!(ltx_memory_axes(&invalid, false).is_err());

    // Each arm's `VideoGenInput` literal must actually NAME both fields; inheriting them from the
    // `..default()` tail is the regression this test exists to catch, and no runtime assertion can
    // see it (the loader probe only observes the LoadSpec and the GenerationRequest).
    for (lane, source) in [
        ("candle", include_str!("candle.rs")),
        ("mlx", include_str!("ltx.rs")),
    ] {
        let literal = source
            .split_once("let input = VideoGenInput {")
            .unwrap_or_else(|| panic!("the {lane} arm builds a VideoGenInput"))
            .1
            .split_once("..VideoGenInput::default()")
            .unwrap_or_else(|| panic!("the {lane} VideoGenInput literal has a default tail"))
            .0;
        assert!(
            literal.contains("memory_transformer_variant,") && literal.contains("memory_decoder,"),
            "both fitted-memory axes must be named in the {lane} VideoGenInput literal: {literal}"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn ltx25_tier_completeness_pins_the_real_split_component_surface() {
    let tier = tempfile::tempdir().expect("ltx25 tier");
    for file in LTX25_TIER_REQUIRED_FILES {
        std::fs::write(tier.path().join(file), "x").expect("tier component marker");
    }
    assert!(ltx25_dir_is_complete(tier.path()));

    for file in LTX25_TIER_REQUIRED_FILES {
        let path = tier.path().join(file);
        std::fs::remove_file(&path).expect("remove one required component");
        assert!(
            !ltx25_dir_is_complete(tier.path()),
            "a tier missing {file} must fail closed"
        );
        std::fs::write(path, "x").expect("restore required component");
    }
}

/// SceneWorks bundle resolution (sc-5608): `ltx_bundle_subdir` picks the requested quant subdir,
/// prefers a complete one over an incomplete sibling, and `bundled_ltx_gemma_dir` finds `gemma/`.
#[cfg(target_os = "macos")]
#[test]
fn ltx_bundle_subdir_picks_quant_and_finds_gemma() {
    fn write_complete_ltx_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        for file in [
            "connector.safetensors",
            "transformer.safetensors",
            "upsampler.safetensors",
            "vae_decoder.safetensors",
            "vae_encoder.safetensors",
            "audio_vae.safetensors",
            "vocoder.safetensors",
        ] {
            std::fs::write(dir.join(file), b"x").unwrap();
        }
    }
    let root_guard = tempfile::Builder::new()
        .prefix("sw_ltx_bundle_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    let (q4, q8, bf16) = (root.join("q4"), root.join("q8"), root.join("bf16"));
    write_complete_ltx_dir(&q4);
    write_complete_ltx_dir(&q8);
    write_complete_ltx_dir(&bf16);
    write_complete_gemma_dir(&root.join("gemma"));

    // Each tier order prefers its own subdir (default q4, mlxQuantize:8 q8, mlxQuantize<=0 bf16).
    assert_eq!(
        ltx_bundle_subdir(root, &["q4", "q8"]).as_deref(),
        Some(q4.as_path())
    );
    assert_eq!(
        ltx_bundle_subdir(root, &["q8", "q4"]).as_deref(),
        Some(q8.as_path())
    );
    assert_eq!(
        ltx_bundle_subdir(root, &["bf16", "q8", "q4"]).as_deref(),
        Some(bf16.as_path())
    );
    // The default order never loads the huge bf16 tier even when present.
    assert_eq!(
        ltx_bundle_subdir(root, &["q4", "q8"]).as_deref(),
        Some(q4.as_path())
    );

    // The gemma encoder is found as a sibling of the loaded quant dir.
    assert_eq!(
        bundled_ltx_gemma_dir(&q4).as_deref(),
        Some(root.join("gemma").as_path())
    );

    // An incomplete preferred subdir falls back to the complete sibling (q8 → q4, bf16 → q8).
    std::fs::remove_file(q8.join("vocoder.safetensors")).unwrap();
    assert_eq!(
        ltx_bundle_subdir(root, &["q8", "q4"]).as_deref(),
        Some(q4.as_path())
    );
    std::fs::remove_file(bf16.join("vocoder.safetensors")).unwrap();
    assert_eq!(
        ltx_bundle_subdir(root, &["bf16", "q8", "q4"]).as_deref(),
        Some(q4.as_path())
    );

    // No complete subdir → None; no gemma sibling → None.
    let bare_guard = tempfile::Builder::new()
        .prefix("sw_ltx_bare_")
        .tempdir()
        .expect("temp dir");
    let bare = bare_guard.path();
    std::fs::create_dir_all(bare.join("q4")).unwrap();
    assert!(ltx_bundle_subdir(bare, &["q4", "q8"]).is_none());
    assert!(bundled_ltx_gemma_dir(&bare.join("q4")).is_none());
}

/// A pre-hotfix install keeps q4/q8 in the old snapshot while bf16 lands in the bumped snapshot.
/// The requested tier must win across revisions; otherwise a bf16 request silently runs q8.
#[cfg(target_os = "macos")]
#[test]
fn ltx_bundle_subdir_across_revisions_prefers_tier_over_revision() {
    fn write_complete_ltx_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        for file in [
            "connector.safetensors",
            "transformer.safetensors",
            "upsampler.safetensors",
            "vae_decoder.safetensors",
            "vae_encoder.safetensors",
            "audio_vae.safetensors",
            "vocoder.safetensors",
        ] {
            std::fs::write(dir.join(file), b"x").unwrap();
        }
    }

    let cache = tempfile::tempdir().expect("temp cache");
    let snapshots = cache.path().join("snapshots");
    let old = snapshots.join(LTX_BUNDLE_PRE_BF16_REVISION);
    let bumped = snapshots.join(LTX_BUNDLE_REVISION);
    write_complete_ltx_dir(&old.join("q4"));
    write_complete_ltx_dir(&old.join("q8"));
    write_complete_ltx_dir(&bumped.join("bf16"));

    assert_eq!(
        ltx_bundle_subdir(&old, &["bf16", "q8", "q4"]).as_deref(),
        Some(old.join("q8").as_path()),
        "precondition: a single-snapshot lookup downgrades bf16 to q8"
    );
    assert_eq!(
        ltx_bundle_subdir_across_revisions(&old, &["bf16", "q8", "q4"]).as_deref(),
        Some(bumped.join("bf16").as_path()),
        "bf16 in a sibling revision must beat q8 in the selected revision"
    );
    assert_eq!(
        ltx_bundle_subdir_across_revisions(&bumped, &["q4", "q8"]).as_deref(),
        Some(old.join("q4").as_path()),
        "the default tier remains reachable in the pre-hotfix snapshot"
    );

    write_complete_ltx_dir(&bumped.join("q4"));
    assert_eq!(
        ltx_bundle_subdir_across_revisions(&old, &["q4"]).as_deref(),
        Some(bumped.join("q4").as_path()),
        "the immutable current pin wins when both compatible revisions contain the tier"
    );

    let unrelated = snapshots.join("ffffffffffffffffffffffffffffffffffffffff");
    write_complete_ltx_dir(&unrelated.join("bf16"));
    std::fs::remove_file(bumped.join("bf16/vocoder.safetensors")).unwrap();
    assert_eq!(
        ltx_bundle_subdir_across_revisions(&unrelated, &["bf16", "q8", "q4"]).as_deref(),
        Some(old.join("q8").as_path()),
        "an arbitrary cached revision must never bypass the immutable pin or its proven parent"
    );

    let flat = tempfile::tempdir().expect("flat cache");
    write_complete_ltx_dir(&flat.path().join("sibling").join("bf16"));
    write_complete_ltx_dir(&flat.path().join("selected").join("q4"));
    assert_eq!(
        ltx_bundle_subdir_across_revisions(&flat.path().join("selected"), &["bf16", "q8", "q4"])
            .as_deref(),
        Some(flat.path().join("selected").join("q4").as_path()),
        "legacy flat layouts must not scan unrelated sibling directories"
    );
}

/// Build the exact split cache created when an existing install downloads bf16 after the pin bump.
/// No refs/main is written, so the real resolver's most-files fallback selects the old snapshot.
#[cfg(target_os = "macos")]
fn ltx_split_revision_hub(tag: &str) -> tempfile::TempDir {
    fn write_complete_ltx_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        for file in [
            "connector.safetensors",
            "transformer.safetensors",
            "upsampler.safetensors",
            "vae_decoder.safetensors",
            "vae_encoder.safetensors",
            "audio_vae.safetensors",
            "vocoder.safetensors",
        ] {
            std::fs::write(dir.join(file), b"x").unwrap();
        }
    }

    let hub = tempfile::Builder::new()
        .prefix(&format!("sw_ltx_hub_{tag}_"))
        .tempdir()
        .expect("temp hub");
    let snapshots = hub
        .path()
        .join(format!(
            "models--{}",
            sceneworks_core::hf_home::safe_repo_dir_name(LTX_BUNDLE_REPO).expect("LTX repo slug")
        ))
        .join("snapshots");
    let old = snapshots.join(LTX_BUNDLE_PRE_BF16_REVISION);
    write_complete_ltx_dir(&old.join("q4"));
    write_complete_ltx_dir(&old.join("q8"));
    write_complete_gemma_dir(&old.join("gemma"));
    write_complete_ltx_dir(&snapshots.join(LTX_BUNDLE_REVISION).join("bf16"));
    hub
}

#[cfg(target_os = "macos")]
fn ltx_with_hermetic_cache<T>(hub: &Path, body: impl FnOnce() -> T) -> T {
    temp_env_vars(
        &[
            ("HF_HUB_CACHE", hub.to_str().expect("utf-8 hub")),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", ""),
            ("SCENEWORKS_MLX_LTX_DIR", ""),
            ("SCENEWORKS_MLX_LTX_EROS_DIR", ""),
            ("LTX_GEMMA_DIR", ""),
        ],
        body,
    )
}

/// Drive the production resolver over the split cache, rather than only testing its helper.
#[cfg(target_os = "macos")]
#[test]
fn resolve_ltx_model_dir_reaches_bf16_in_a_sibling_revision() {
    let hub = ltx_split_revision_hub("resolve");
    let data = tempfile::tempdir().expect("temp data");
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..offline_settings()
    };
    let request_for = |bits: Option<i64>| {
        let advanced = bits.map_or_else(|| json!({}), |bits| json!({ "mlxQuantize": bits }));
        request(json!({
            "projectId": "p", "model": "ltx_2_3", "prompt": "x", "advanced": advanced
        }))
    };
    let snapshots = hub
        .path()
        .join(format!(
            "models--{}",
            sceneworks_core::hf_home::safe_repo_dir_name(LTX_BUNDLE_REPO).expect("slug")
        ))
        .join("snapshots");

    let (bf16, q8, default) = ltx_with_hermetic_cache(hub.path(), || {
        (
            resolve_ltx_model_dir(&settings, &request_for(Some(0))),
            resolve_ltx_model_dir(&settings, &request_for(Some(8))),
            resolve_ltx_model_dir(&settings, &request_for(None)),
        )
    });

    assert_eq!(
        bf16.expect("bf16 resolves"),
        snapshots.join(LTX_BUNDLE_REVISION).join("bf16")
    );
    let old = snapshots.join(LTX_BUNDLE_PRE_BF16_REVISION);
    assert_eq!(q8.expect("q8 resolves"), old.join("q8"));
    assert_eq!(default.expect("default resolves"), old.join("q4"));
}

/// The guard's private manifest locator wins over complete operator and mutable app installs.
/// A missing frozen byte must fail instead of falling back to either unverified source.
#[cfg(target_os = "macos")]
#[test]
fn portable_ltx_primary_and_gemma_ignore_operator_overrides() {
    fn write_complete_ltx_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        for file in [
            "connector.safetensors",
            "transformer.safetensors",
            "upsampler.safetensors",
            "vae_decoder.safetensors",
            "vae_encoder.safetensors",
            "audio_vae.safetensors",
            "vocoder.safetensors",
        ] {
            std::fs::write(dir.join(file), b"x").unwrap();
        }
    }

    let temp = tempfile::tempdir().unwrap();
    let frozen_snapshot = temp.path().join("frozen");
    let frozen_model = frozen_snapshot.join("q4");
    let frozen_gemma = frozen_snapshot.join("gemma");
    let override_model = temp.path().join("operator-model");
    let override_gemma = temp.path().join("operator-gemma");
    write_complete_ltx_dir(&frozen_model);
    write_complete_ltx_dir(&override_model);
    write_complete_gemma_dir(&frozen_gemma);
    write_complete_gemma_dir(&override_gemma);
    let settings = Settings {
        data_dir: temp.path().to_path_buf(),
        ..offline_settings()
    };
    write_complete_ltx_dir(&settings.data_dir.join("models/mlx/ltx_2_3_base_q4"));
    let request = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "frozen",
        "advanced": {"__portableFrozenSources": true, "__portableBoundTier": "q4"},
        "modelManifestEntry": {"paths": {"model": frozen_model}}
    }));
    temp_env_vars(
        &[
            ("SCENEWORKS_MLX_LTX_DIR", override_model.to_str().unwrap()),
            ("LTX_GEMMA_DIR", override_gemma.to_str().unwrap()),
        ],
        || {
            // The overlay is process-wide: install it under the crate env lock so a concurrent
            // resolver test (resolve_ltx_eros_gemma_prefers_local_sibling) never observes it.
            let _frozen_scope =
                sceneworks_core::model_artifacts::local_preference::prefer_portable_snapshots(
                    vec![
                    sceneworks_core::model_artifacts::local_preference::LocalArtifactOverlayEntry {
                        repository: LTX_BUNDLE_REPO.to_owned(),
                        revision: LTX_BUNDLE_REVISION.to_owned(),
                        snapshot_root: frozen_snapshot.clone(),
                        files: Vec::new(),
                    },
                ],
                )
                .unwrap();
            assert_eq!(
                resolve_ltx_model_dir(&settings, &request).unwrap(),
                frozen_model
            );
            assert_eq!(portable_ltx_gemma_dir().unwrap(), frozen_gemma);
            std::fs::remove_file(frozen_model.join("vocoder.safetensors")).unwrap();
            assert!(resolve_ltx_model_dir(&settings, &request).is_err());
            std::fs::remove_file(frozen_gemma.join("config.json")).unwrap();
            assert!(portable_ltx_gemma_dir().is_err());
        },
    );
}

#[cfg(target_os = "macos")]
#[test]
fn portable_ltx25_primary_uses_bound_variant_and_tier() {
    let temp = tempfile::tempdir().unwrap();
    let frozen = temp.path().join("frozen");
    let selected = frozen.join("dev/q8");
    std::fs::create_dir_all(&selected).unwrap();
    for file in LTX25_TIER_REQUIRED_FILES {
        std::fs::write(selected.join(file), b"x").unwrap();
    }
    let settings = Settings {
        data_dir: temp.path().to_path_buf(),
        ..offline_settings()
    };
    let payload = json!({
        "projectId": "p", "model": "ltx_2_5", "prompt": "frozen",
        "advanced": {"transformerVariant": "dev", "mlxQuantize": 8,
                     "__portableFrozenSources": true, "__portableBoundTier": "q8"},
        "modelManifestEntry": {"paths": {"model": frozen}}
    });
    let selected_request = request(payload.clone());
    assert_eq!(
        resolve_ltx_model_dir(&settings, &selected_request).unwrap(),
        selected
    );
    let mut missing_tier = payload;
    missing_tier["advanced"]
        .as_object_mut()
        .unwrap()
        .remove("__portableBoundTier");
    assert!(resolve_ltx_model_dir(&settings, &request(missing_tier)).is_err());
}

/// LTX-2.5 is a sealed public bundle. A mutable main ref or a larger sibling snapshot must never
/// replace the exact revision named by the builtin manifest.
#[cfg(target_os = "macos")]
#[test]
fn resolve_ltx25_model_dir_uses_the_immutable_bundle_revision() {
    fn write_complete_ltx25_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        for file in LTX25_TIER_REQUIRED_FILES {
            std::fs::write(dir.join(file), b"x").unwrap();
        }
    }

    let hub = tempfile::tempdir().expect("LTX-2.5 hub");
    let repo_cache = hub.path().join(format!(
        "models--{}",
        sceneworks_core::hf_home::safe_repo_dir_name(LTX25_BUNDLE_REPO).expect("LTX-2.5 repo slug")
    ));
    let pinned = repo_cache.join("snapshots").join(LTX25_BUNDLE_REVISION);
    write_complete_ltx25_dir(&pinned.join("distilled/q4"));

    let mutable_revision = "ffffffffffffffffffffffffffffffffffffffff";
    let mutable = repo_cache.join("snapshots").join(mutable_revision);
    write_complete_ltx25_dir(&mutable.join("distilled/q4"));
    write_complete_ltx25_dir(&mutable.join("dev/q4"));
    std::fs::create_dir_all(repo_cache.join("refs")).unwrap();
    std::fs::write(repo_cache.join("refs/main"), mutable_revision).unwrap();

    let data = tempfile::tempdir().expect("LTX-2.5 data");
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..offline_settings()
    };
    let request = request(json!({
        "projectId": "p",
        "model": "ltx_2_5",
        "prompt": "immutable revision"
    }));
    let resolved =
        ltx_with_hermetic_cache(hub.path(), || resolve_ltx_model_dir(&settings, &request));

    assert_eq!(
        resolved.expect("pinned LTX-2.5 tier resolves"),
        pinned.join("distilled/q4"),
        "runtime selection must ignore refs/main and larger cached siblings"
    );
}

/// A complete tier in any revision is already provisioned. Presence checks must not contact the Hub
/// for it, while a tier missing from every revision must still attempt the fetch.
#[cfg(target_os = "macos")]
#[test]
fn ensure_ltx_tier_present_skips_fetch_for_a_sibling_revision() {
    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("test runtime")
            .block_on(future)
    }

    let hub = ltx_split_revision_hub("ensure");
    let data = tempfile::tempdir().expect("temp data");
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..offline_settings()
    };
    let api = ApiClient::new(&settings);
    let job: JobSnapshot = serde_json::from_value(json!({
        "id": "job-ltx-tier-1",
        "type": "video_generate",
        "status": "running",
        "projectId": "p",
        "projectName": "P",
        "payload": { "model": "ltx_2_3" },
        "result": {},
        "requestedGpu": "auto",
        "assignedGpu": null,
        "workerId": "test-worker",
        "progress": 0,
        "stage": "queued",
        "message": "",
        "error": null,
        "etaSeconds": null,
        "attempts": 1,
        "cancelRequested": false,
        "createdAt": "2026-08-13T00:00:00Z",
        "updatedAt": "2026-08-13T00:00:00Z"
    }))
    .expect("job snapshot");
    let ltx = |bits: i64| {
        request(json!({
            "projectId": "p", "model": "ltx_2_3", "prompt": "x",
            "advanced": { "mlxQuantize": bits }
        }))
    };

    let (bf16, q8) = ltx_with_hermetic_cache(hub.path(), || {
        (
            block_on(ensure_ltx_bf16_present(&api, &settings, &job, &ltx(0))),
            block_on(ensure_ltx_q8_present(&api, &settings, &job, &ltx(8))),
        )
    });
    assert!(
        bf16.is_ok(),
        "bf16 in a sibling must not dial the Hub: {bf16:?}"
    );
    assert!(q8.is_ok(), "q8 in the selected snapshot is present: {q8:?}");

    let bare = tempfile::tempdir().expect("bare hub");
    let bare_snapshot = bare
        .path()
        .join(format!(
            "models--{}",
            sceneworks_core::hf_home::safe_repo_dir_name(LTX_BUNDLE_REPO).expect("slug")
        ))
        .join("snapshots")
        .join(LTX_BUNDLE_PRE_BF16_REVISION);
    write_complete_gemma_dir(&bare_snapshot.join("gemma"));
    let missing = ltx_with_hermetic_cache(bare.path(), || {
        block_on(ensure_ltx_bf16_present(&api, &settings, &job, &ltx(0)))
    });
    assert!(
        missing.is_err(),
        "bf16 absent from every revision must still attempt a fetch"
    );
}

/// Lay down a complete Gemma-3 text-encoder snapshot at `dir`: config, tokenizer, a two-shard
/// index, and the shards it maps. Mirrors the real bundle `gemma/` so the completeness +
/// eros-resolution tests are hermetic.
#[cfg(native_lane)]
fn write_tiny_safetensors(path: &Path) {
    let header = br#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.push(0);
    std::fs::write(path, bytes).unwrap();
}

#[cfg(native_lane)]
fn write_complete_gemma_dir(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), br#"{"model_type":"gemma3_text"}"#).unwrap();
    std::fs::write(dir.join("tokenizer.json"), br#"{"model":{"type":"BPE"}}"#).unwrap();
    std::fs::write(
            dir.join("model.safetensors.index.json"),
            br#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
    write_tiny_safetensors(&dir.join("model-00001-of-00002.safetensors"));
    write_tiny_safetensors(&dir.join("model-00002-of-00002.safetensors"));
}

#[cfg(target_os = "macos")]
fn bound_video_options(value: Value) -> sceneworks_core::video_request::VideoOptions {
    let payload = json!({ "advanced": value });
    let payload = payload.as_object().expect("video payload");
    sceneworks_core::video_request::VideoOptions::bind(
        &sceneworks_core::resolved_options::BindingInput::new(payload, payload),
    )
    .expect("canonical video options")
}

/// sc-13800: the public option list is generic/stable, but the operator-staged alternate is only
/// enumerated after the shared completeness resolver says it is available.
#[cfg(target_os = "macos")]
#[test]
fn ltx_text_encoder_options_hide_unstaged_alternate() {
    let default_only = ltx_text_encoder_options(false);
    assert_eq!(
        default_only
            .iter()
            .map(|option| option.id.as_str())
            .collect::<Vec<_>>(),
        vec![DEFAULT_TEXT_ENCODER_ID]
    );
    assert!(default_only[0].is_default);

    let staged = ltx_text_encoder_options(true);
    assert_eq!(
        staged
            .iter()
            .map(|option| option.id.as_str())
            .collect::<Vec<_>>(),
        vec![DEFAULT_TEXT_ENCODER_ID, AMORAL_TEXT_ENCODER_ID]
    );
    assert!(!staged[1].is_default);
}

/// sc-13800: the stable selector generalizes the raw boolean without weakening compatibility.
/// Unknown/non-string/conflicting choices are validation errors, never silent defaults.
#[cfg(target_os = "macos")]
#[test]
fn ltx_text_encoder_selector_is_strict_and_legacy_compatible() {
    assert_eq!(
        selected_ltx_text_encoder(&bound_video_options(json!({}))).unwrap(),
        LtxTextEncoderSelection::Default
    );
    assert_eq!(
        selected_ltx_text_encoder(&bound_video_options(json!({
            "textEncoderModel": AMORAL_TEXT_ENCODER_ID
        })))
        .unwrap(),
        LtxTextEncoderSelection::Amoral
    );
    let authored = json!({"advanced":{"textEncoderModel":AMORAL_TEXT_ENCODER_ID}});
    let effective = json!({"advanced":{
        "textEncoderModel":AMORAL_TEXT_ENCODER_ID,
        "useUncensoredEnhancer":false
    }});
    let options = sceneworks_core::video_request::VideoOptions::bind(
        &sceneworks_core::resolved_options::BindingInput::new(
            authored.as_object().unwrap(),
            effective.as_object().unwrap(),
        ),
    )
    .unwrap();
    assert_eq!(
        selected_ltx_text_encoder(&options).unwrap(),
        LtxTextEncoderSelection::Amoral
    );
    assert_eq!(
        selected_ltx_text_encoder(&bound_video_options(json!({
            "useUncensoredEnhancer": true
        })))
        .unwrap(),
        LtxTextEncoderSelection::Amoral
    );

    for bad in [
        json!({ "textEncoderModel": "unknown_encoder" }),
        json!({ "textEncoderModel": 7 }),
        json!({
            "textEncoderModel": DEFAULT_TEXT_ENCODER_ID,
            "useUncensoredEnhancer": true
        }),
        json!({
            "textEncoderModel": AMORAL_TEXT_ENCODER_ID,
            "useUncensoredEnhancer": false
        }),
        json!({ "useUncensoredEnhancer": "true" }),
    ] {
        let payload = json!({ "advanced": bad });
        let payload = payload.as_object().unwrap();
        let options = sceneworks_core::video_request::VideoOptions::bind(
            &sceneworks_core::resolved_options::BindingInput::new(payload, payload),
        );
        assert!(
            options.is_err()
                || matches!(
                    selected_ltx_text_encoder(options.as_ref().unwrap()),
                    Err(WorkerError::InvalidPayload(_))
                ),
            "invalid selector input must fail as a user-facing payload error"
        );
    }
}

/// A selected alternate must both be active (prompt enhancement on) and fully staged before model
/// load. The returned directory is the one later placed in LoadSpec.components, so this assertion is
/// mutation-sensitive to the non-default choice.
#[cfg(target_os = "macos")]
#[test]
fn selected_ltx_text_encoder_fails_early_or_stages_exact_alternate() {
    let advanced = bound_video_options(json!({
        "enhancePrompt": true,
        "textEncoderModel": AMORAL_TEXT_ENCODER_ID
    }));
    let staged = PathBuf::from("/operator/staged/amoral-gemma");
    let (use_alternate, resolved) =
        resolve_selected_ltx_text_encoder(&advanced, Some(staged.clone())).unwrap();
    assert!(use_alternate);
    assert_eq!(resolved.as_deref(), Some(staged.as_path()));

    let missing = resolve_selected_ltx_text_encoder(&advanced, None)
        .expect_err("a selected but unstaged alternate must fail");
    assert!(matches!(missing, WorkerError::InvalidPayload(_)));
    assert!(missing.to_string().contains("not staged"));

    let disabled = bound_video_options(json!({
        "enhancePrompt": false,
        "textEncoderModel": AMORAL_TEXT_ENCODER_ID
    }));
    let error = resolve_selected_ltx_text_encoder(&disabled, Some(staged))
        .expect_err("an alternate that would be ignored must not silently pass");
    assert!(error.to_string().contains("prompt enhancement is off"));

    let (use_alternate, resolved) =
        resolve_selected_ltx_text_encoder(&bound_video_options(json!({})), None).unwrap();
    assert!(!use_alternate);
    assert!(resolved.is_none());
}

/// LTX-2.5 shares the adapter id used for runtime option discovery but not LTX-2.3's alternate
/// Gemma-3 surface. The stock enhancer remains independently opt-in through `enhancePrompt`.
#[cfg(target_os = "macos")]
#[test]
fn ltx25_rejects_inherited_alternate_text_encoder_selection() {
    let stock = bound_video_options(json!({ "enhancePrompt": true }));
    let (use_alternate, staged) =
        resolve_ltx_text_encoder_for_model("ltx_2_5", &stock, None).unwrap();
    assert!(!use_alternate);
    assert!(staged.is_none());

    for alternate in [
        json!({
            "enhancePrompt": true,
            "textEncoderModel": AMORAL_TEXT_ENCODER_ID
        }),
        json!({ "enhancePrompt": true, "useUncensoredEnhancer": true }),
    ] {
        let error = resolve_ltx_text_encoder_for_model(
            "ltx_2_5",
            &bound_video_options(alternate),
            Some(PathBuf::from("/operator/staged/amoral-gemma")),
        )
        .expect_err("LTX-2.5 must reject the inherited alternate encoder");
        assert!(matches!(error, WorkerError::InvalidPayload(_)));
        assert!(error.to_string().contains("LTX-2.5"));
    }
}

/// Keep selector rejection ahead of every expensive or externally visible phase, and keep the
/// resolved directory wired into the engine input. This source-order guard complements the pure
/// resolver tests because the async generation seam otherwise requires real LTX weights.
#[cfg(target_os = "macos")]
#[test]
fn generate_ltx_validates_and_stages_the_selector_before_side_effects() {
    let source = include_str!("ltx.rs");
    let generate = source
        .split_once("pub(super) async fn generate_ltx(")
        .expect("generate_ltx exists")
        .1;
    let selector = generate
        .find("resolve_ltx_text_encoder_for_model(")
        .expect("selector resolution");
    for side_effect in [
        "resolve_video_clip_conditioning(",
        "ensure_ltx_q8_present(",
        "ensure_ltx_bf16_present(",
        "ensure_ltx_gemma_present(",
    ] {
        assert!(
            selector < generate.find(side_effect).expect("side-effect call"),
            "selector validation must precede {side_effect}"
        );
    }
    let input = generate
        .split_once("let input = VideoGenInput {")
        .expect("engine input")
        .1;
    assert!(
        input.contains("uncensored_enhancer_dir,"),
        "the resolved alternate directory must reach VideoGenInput"
    );
}

/// `ltx_gemma_dir_is_complete`: needs config + tokenizer + every shard a non-empty index maps
/// (or a lone single-file checkpoint); missing load inputs and malformed/empty maps all fail.
#[cfg(native_lane)]
#[test]
fn ltx_gemma_completeness_requires_config_and_all_shards() {
    // The traversal case below plants a decoy at `root.parent()`, so the guard has to own the
    // PARENT as well — handing back the guard's own directory would put that decoy straight in the
    // shared temp root, where only a trailing `remove_file` (skipped on panic) took it away.
    let root_guard = tempfile::Builder::new()
        .prefix("sw_gemma_ok_")
        .tempdir()
        .expect("temp dir");
    let root_owned = root_guard.path().join("gemma");
    let root = root_owned.as_path();
    write_complete_gemma_dir(root);
    assert!(ltx_gemma_dir_is_complete(root));

    // A missing shard the index references → incomplete (a partial download must not pass).
    std::fs::remove_file(root.join("model-00002-of-00002.safetensors")).unwrap();
    assert!(!ltx_gemma_dir_is_complete(root));

    // Missing config.json → incomplete even with weights present.
    write_tiny_safetensors(&root.join("model-00002-of-00002.safetensors"));
    std::fs::remove_file(root.join("config.json")).unwrap();
    assert!(!ltx_gemma_dir_is_complete(root));

    // Missing tokenizer.json → incomplete even with config + all weights present.
    std::fs::write(root.join("config.json"), br#"{"model_type":"gemma3_text"}"#).unwrap();
    std::fs::remove_file(root.join("tokenizer.json")).unwrap();
    assert!(!ltx_gemma_dir_is_complete(root));

    // Empty or non-string weight maps must not pass vacuously.
    std::fs::write(root.join("tokenizer.json"), br#"{"model":{"type":"BPE"}}"#).unwrap();
    std::fs::write(
        root.join("model.safetensors.index.json"),
        br#"{"weight_map":{}}"#,
    )
    .unwrap();
    assert!(!ltx_gemma_dir_is_complete(root));
    std::fs::write(
        root.join("model.safetensors.index.json"),
        br#"{"weight_map":{"bad":42}}"#,
    )
    .unwrap();
    assert!(!ltx_gemma_dir_is_complete(root));

    // An index cannot escape its snapshot through either portable traversal syntax or an absolute
    // path, even when the target outside the Gemma dir is a structurally valid safetensors file.
    let outside_name = format!("sw_gemma_outside_{}.safetensors", Uuid::new_v4().simple());
    let outside = root.parent().unwrap().join(&outside_name);
    write_tiny_safetensors(&outside);
    for unsafe_shard in [
        format!("../{outside_name}"),
        format!(r"..\{outside_name}"),
        outside.display().to_string(),
    ] {
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::json!({"weight_map":{"bad":&unsafe_shard}}).to_string(),
        )
        .unwrap();
        assert!(
            !ltx_gemma_dir_is_complete(root),
            "unsafe indexed shard must be rejected: {unsafe_shard}"
        );
    }

    // A present but structurally invalid shard is just as incomplete as a missing shard.
    std::fs::write(
        root.join("model.safetensors.index.json"),
        br#"{"weight_map":{"bad":"model-00001-of-00002.safetensors"}}"#,
    )
    .unwrap();
    std::fs::write(
        root.join("model-00001-of-00002.safetensors"),
        b"placeholder",
    )
    .unwrap();
    assert!(
        !ltx_gemma_dir_is_complete(root),
        "filename-only shard placeholders must not be resolved by the worker"
    );

    // Single-file checkpoint (no index) is complete once config + tokenizer + weights exist.
    let single_guard = tempfile::Builder::new()
        .prefix("sw_gemma_1f_")
        .tempdir()
        .expect("temp dir");
    let single = single_guard.path();
    std::fs::write(
        single.join("config.json"),
        br#"{"model_type":"gemma3_text"}"#,
    )
    .unwrap();
    std::fs::write(
        single.join("tokenizer.json"),
        br#"{"model":{"type":"BPE"}}"#,
    )
    .unwrap();
    assert!(!ltx_gemma_dir_is_complete(single));
    std::fs::write(single.join("model.safetensors"), b"x").unwrap();
    assert!(
        !ltx_gemma_dir_is_complete(single),
        "filename-only placeholder weights must not be advertised as loadable"
    );
    write_tiny_safetensors(&single.join("model.safetensors"));
    assert!(ltx_gemma_dir_is_complete(single));
}

/// sc-14377: filtered HF downloads can split one managed bundle across revisions. The selected
/// Q8 tier may live in one snapshot while the complete Gemma co-requisite lives in another; the
/// base resolver must still pass that Gemma through `LoadSpec::text_encoder`. A partial Gemma
/// beside the selected tier must not shadow the complete sibling revision.
#[cfg(target_os = "macos")]
#[test]
fn bundled_ltx_gemma_resolves_across_split_snapshot_revisions() {
    let root_guard = tempfile::Builder::new()
        .prefix("sw_ltx_split_")
        .tempdir()
        .expect("temp dir");
    let root = root_guard.path();
    let snapshots = root.join("models--SceneWorks--ltx-2.3-mlx/snapshots");
    let tier_snapshot = snapshots.join("tier-revision");
    let tier = tier_snapshot.join("q8");
    std::fs::create_dir_all(&tier).unwrap();

    // A torn co-requisite beside the selected tier cannot win.
    let partial = tier_snapshot.join("gemma");
    std::fs::create_dir_all(&partial).unwrap();
    std::fs::write(partial.join("config.json"), b"{}").unwrap();

    // The managed co-requisite is complete, but was downloaded at a different revision.
    let complete = snapshots.join("gemma-revision").join("gemma");
    write_complete_gemma_dir(&complete);

    assert_eq!(
        bundled_ltx_gemma_dir(&tier).as_deref(),
        Some(complete.as_path()),
        "a complete Gemma in another snapshot revision must satisfy the selected LTX tier"
    );

    // This fallback is deliberately limited to HF's snapshots/<revision>/<tier> shape: a local
    // conversion with no sibling Gemma must not scan unrelated directories.
    let local = root.join("models/mlx/ltx_2_3_base_q8");
    std::fs::create_dir_all(&local).unwrap();
    assert!(bundled_ltx_gemma_dir(&local).is_none());
}

/// sc-13664: the operator `$LTX_GEMMA_DIR` override now RIDES `LoadSpec::text_encoder` (the MLX LTX
/// provider deleted its own env read), so the worker resolves it to a path instead of returning
/// `None` to defer to the deleted fallback. Pure over the raw env value (no process-global mutation):
/// a complete dir resolves to `Some`, an incomplete dir → `None` (a bad override never shadows a good
/// bundled/cache gemma), and an unset override → `None`.
#[cfg(target_os = "macos")]
#[test]
fn ltx_gemma_override_path_requires_complete_dir() {
    let complete_guard = tempfile::Builder::new()
        .prefix("sw_gemma_ovr_ok_")
        .tempdir()
        .expect("temp dir");
    let complete = complete_guard.path();
    write_complete_gemma_dir(complete);
    assert_eq!(
        ltx_gemma_override_path(Some(complete.as_os_str().to_owned())).as_deref(),
        Some(complete),
        "a complete $LTX_GEMMA_DIR resolves to the TE path (rides the spec)"
    );

    // A set-but-incomplete override yields None so a good bundled/cache gemma still wins.
    std::fs::remove_file(complete.join("model-00002-of-00002.safetensors")).unwrap();
    assert!(
        ltx_gemma_override_path(Some(complete.as_os_str().to_owned())).is_none(),
        "an incomplete $LTX_GEMMA_DIR must not win"
    );

    // Unset override → None (the bundled/cache resolution proceeds).
    assert!(ltx_gemma_override_path(None).is_none());
}

/// Codex review of PR #3379 (4559512305): the Candle LTX and SCAIL-2 tier selectors read the
/// verified binding's frozen tier when the request names none, instead of their own default, so a
/// sibling tier installed beside the served package is never selected. Malformed explicit values
/// are still refused. Portable cores of Candle-only selectors, so they run on every native lane.
#[cfg(native_lane)]
#[test]
fn candle_video_tier_selectors_honor_the_frozen_tier_and_refuse_malformed_values() {
    use sceneworks_core::payload_util::ResolvedQuantSelection as Selection;

    // SCAIL-2: the unselected baseline is dense bf16; a binding frozen at q4 runs q4.
    assert_eq!(
        super::candle::candle_scail2_tier_key(Selection::Unselected),
        Ok("bf16")
    );
    assert_eq!(
        super::candle::candle_scail2_tier_key(Selection::Bound(4)),
        Ok("q4")
    );
    assert_eq!(
        super::candle::candle_scail2_tier_key(Selection::Bound(8)),
        Ok("q8")
    );
    assert!(super::candle::candle_scail2_tier_key(Selection::Explicit(6)).is_err());

    // LTX: the unselected default is q4; a binding frozen at q8 runs q8.
    assert_eq!(
        super::candle::candle_ltx_tier_key(Selection::Unselected),
        Some("q4")
    );
    assert_eq!(
        super::candle::candle_ltx_tier_key(Selection::Bound(8)),
        Some("q8")
    );
    assert_eq!(
        super::candle::candle_ltx_tier_key(Selection::Bound(0)),
        Some("bf16")
    );

    // An explicit `null` keeps each selector's original meaning and never takes the bound tier:
    // SCAIL-2 reads it as "no tier named" (dense bf16); LTX fails it closed.
    assert_eq!(
        super::candle::candle_scail2_tier_key(Selection::Null),
        Ok("bf16")
    );
    assert_eq!(super::candle::candle_ltx_tier_key(Selection::Null), None);
    // Every value the Candle LTX source resolver test refuses still refuses (tests.rs, the
    // `unsupported LTX Candle tier ... must fail closed` loop), except bits <= 0, which select bf16
    // here and are refused by the bundle lookup, which has no bf16 tier.
    for invalid in [5, 7, 9] {
        assert_eq!(
            super::candle::candle_ltx_tier_key(Selection::Explicit(invalid)),
            None,
            "{invalid}"
        );
    }
}

/// `resolve_ltx_eros_gemma_dir`: a complete `models/mlx/gemma` sibling of the eros checkpoint wins;
/// an incomplete/absent sibling with no bundle snapshot → `None` (provider surfaces the clear
/// "set LTX_GEMMA_DIR" error). The override path returning `None` by design is exercised by
/// [`ltx_gemma_override_path_requires_complete_dir`].
#[cfg(target_os = "macos")]
#[test]
fn resolve_ltx_eros_gemma_prefers_local_sibling() {
    // The resolver reads `$LTX_GEMMA_DIR` and the HF cache env chain BEFORE `data_dir`, so pin all
    // of them removed under the crate env lock. The prior `if $LTX_GEMMA_DIR is set { return }`
    // guard read the env WITHOUT the lock — under full-suite load, a concurrent
    // `ltx_with_hermetic_cache` test's pinned `HF_HUB_CACHE` (whose fixture hub holds a COMPLETE
    // bundle gemma) made the first `is_none()` assert observe `Some` (2026-08-17 flake).
    let _env = crate::test_env::EnvVars::set(&[
        ("LTX_GEMMA_DIR", ""),
        ("HF_HUB_CACHE", ""),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", ""),
    ]);
    let data_guard = tempfile::Builder::new()
        .prefix("sw_eros_gemma_")
        .tempdir()
        .expect("temp dir");
    let data = data_guard.path();
    let mlx = data.join("models").join("mlx");
    let eros = mlx.join("ltx_2_3_eros");
    std::fs::create_dir_all(&eros).unwrap();
    let settings = Settings {
        data_dir: data.to_path_buf(),
        ..crate::test_env::offline_settings()
    };

    // No sibling gemma and no bundle snapshot in this fresh data dir → None.
    assert!(resolve_ltx_eros_gemma_dir(&settings, &eros).is_none());

    // A complete `models/mlx/gemma` sibling is resolved as the eros TE.
    let gemma = mlx.join("gemma");
    write_complete_gemma_dir(&gemma);
    assert_eq!(
        resolve_ltx_eros_gemma_dir(&settings, &eros).as_deref(),
        Some(gemma.as_path())
    );

    // An incomplete sibling does not win (falls through to the absent bundle → None).
    std::fs::remove_file(gemma.join("model-00001-of-00002.safetensors")).unwrap();
    assert!(resolve_ltx_eros_gemma_dir(&settings, &eros).is_none());
}

/// sc-18809: the eros gemma RESOLVER's bundle fallback must share ONE predicate with its probe.
/// Widening `ensure_ltx_bundle_gemma_present` to the cross-revision `bundled_ltx_gemma_dir` scan while
/// this resolver kept a single-snapshot `huggingface_snapshot_dir(..).join("gemma")` check left the
/// probe STRICTLY MORE PERMISSIVE than the resolver — an inversion that is fatal exactly here: the
/// probe reports gemma present and skips the fetch, then the resolver returns `None`, and the eros job
/// dead-ends on the provider's required-`LoadSpec::text_encoder` error instead of self-healing by
/// fetching as it did before this story.
///
/// The fixture moves the split-revision hub's `gemma/` onto the BUMPED snapshot, so the snapshot
/// `resolve_huggingface_snapshot_dir` selects (pre-bump, q4 7 + q8 7 = 14 files) has no `gemma/` at
/// all while the sibling (bf16 7 + gemma 5 = 12) holds the only complete one. Under the single-snapshot
/// form this resolves `None`; under the shared predicate it reaches the sibling revision.
#[cfg(target_os = "macos")]
#[test]
fn resolve_ltx_eros_gemma_reaches_a_sibling_revision() {
    let hub_guard = ltx_split_revision_hub("eros_gemma");
    let hub = hub_guard.path();
    let snapshots = hub
        .join(format!(
            "models--{}",
            sceneworks_core::hf_home::safe_repo_dir_name(LTX_BUNDLE_REPO).expect("slug")
        ))
        .join("snapshots");
    let pre_bump = snapshots.join("254989c3ca7ee691187647f350b112c0c448789d");
    let bumped = snapshots.join(LTX_BUNDLE_REVISION);
    // Move gemma OFF the most-files snapshot onto the sibling: the selected snapshot keeps 14 files
    // (q4 + q8) against the sibling's 12 (bf16 + gemma), so the SELECTION is unchanged and the only
    // complete `gemma/` is one revision over.
    std::fs::rename(pre_bump.join("gemma"), bumped.join("gemma")).unwrap();

    let data_guard = tempfile::Builder::new()
        .prefix("sw_eros_gemma_sibling_")
        .tempdir()
        .expect("temp dir");
    let eros = data_guard
        .path()
        .join("models")
        .join("mlx")
        .join("ltx_2_3_eros");
    std::fs::create_dir_all(&eros).unwrap();
    let settings = Settings {
        data_dir: data_guard.path().to_path_buf(),
        ..offline_settings()
    };

    let (selected, resolved) = ltx_with_hermetic_cache(hub, || {
        (
            crate::model_jobs::huggingface_snapshot_dir(&settings.data_dir, LTX_BUNDLE_REPO),
            resolve_ltx_eros_gemma_dir(&settings, &eros),
        )
    });
    assert_eq!(
        selected.as_deref(),
        Some(pre_bump.as_path()),
        "fixture premise: the most-files heuristic must still select the gemma-LESS snapshot, or \
         this test stops discriminating"
    );
    assert_eq!(
        resolved.as_deref(),
        Some(bumped.join("gemma").as_path()),
        "the eros resolver must see the gemma its own probe already sees — a single-snapshot bundle \
         fallback returns `None` here while `ensure_ltx_bundle_gemma_present` reports it present, so \
         the job dead-ends on the required-`LoadSpec::text_encoder` error"
    );
}

/// sc-8827 (F-025): the LTX Gemma-encoder dir rides `LoadSpec::text_encoder` (via
/// `VideoGenInput::text_encoder_dir`) instead of the process-global `$LTX_GEMMA_DIR`. This asserts
/// the path flows through `video_load_spec` onto the spec — `None` maps to `None` (env/`<root>`
/// fallback in the provider), a dir maps to `Some(WeightsSource::Dir(..))`.
#[cfg(native_lane)]
#[test]
fn video_load_spec_threads_text_encoder_dir() {
    let base = VideoGenInput {
        engine_id: "ltx_2_3",
        model_dir: PathBuf::from("/models/ltx/q4"),
        ..VideoGenInput::default()
    };
    // No override → text_encoder None (the provider reads its env/`<root>` fallback).
    assert!(
        video_load_spec(&base).text_encoder.is_none(),
        "no text_encoder_dir ⇒ no spec override"
    );
    // No uncensored enhancer ⇒ empty components map (video providers stage nothing by default).
    assert!(
        video_load_spec(&base).components.is_empty(),
        "no uncensored_enhancer_dir ⇒ empty components"
    );
    // An explicit gemma dir rides the spec as a Dir source.
    let gemma = PathBuf::from("/models/ltx/gemma");
    let with_te = VideoGenInput {
        text_encoder_dir: Some(gemma.clone()),
        ..base
    };
    assert!(
        matches!(video_load_spec(&with_te).text_encoder, Some(WeightsSource::Dir(ref p)) if *p == gemma),
        "text_encoder_dir rides LoadSpec::text_encoder as a Dir source"
    );
    assert!(
        video_load_spec(&with_te).components.is_empty(),
        "`text_encoder_dir` is the LoadSpec::text_encoder field — it must NOT also land in the \
         components map, which is where MiniMax-H3's packed per-tier encoder goes (sc-19120)"
    );

    // sc-19120 / sc-19506: MiniMax-H3's packed per-tier text encoder is a COMPONENT, not the
    // `text_encoder` field. `mlx-gen-minimax-h3::resolve_text_encoder_dir` reads
    // `spec.components["text_encoder"]` and falls back to `<weights>/text_encoder` when it is
    // absent, so an unstaged packed encoder is a silent dense load rather than an error.
    let packed_te = PathBuf::from("/models/minimax-h3-mlx/q4/text_encoder");
    let with_component_te = VideoGenInput {
        engine_id: "minimax_h3",
        model_dir: PathBuf::from("/models/minimax-h3"),
        text_encoder_component_dir: Some(packed_te.clone()),
        ..VideoGenInput::default()
    };
    let spec = video_load_spec(&with_component_te);
    assert!(
        spec.text_encoder.is_none(),
        "the packed encoder must not leak onto LoadSpec::text_encoder — that field is LTX's seam"
    );
    assert!(
        matches!(spec.components.get("text_encoder"), Some(WeightsSource::Dir(p)) if *p == packed_te),
        "text_encoder_component_dir rides LoadSpec::components[\"text_encoder\"]"
    );

    // sc-13664: a resolved amoral-enhancer dir is staged as the `uncensored_enhancer` component so
    // the MLX LTX provider loads it on demand (the provider's `$LTX_UNCENSORED_GEMMA_DIR` / HF-cache
    // scan is deleted); no other components are added.
    let amoral = PathBuf::from("/models/ltx/amoral-gemma");
    let with_enh = VideoGenInput {
        engine_id: "ltx_2_3",
        model_dir: PathBuf::from("/models/ltx/q4"),
        uncensored_enhancer_dir: Some(amoral.clone()),
        ..VideoGenInput::default()
    };
    let spec = video_load_spec(&with_enh);
    assert!(
        matches!(spec.components.get("uncensored_enhancer"), Some(WeightsSource::Dir(p)) if *p == amoral),
        "uncensored_enhancer_dir rides LoadSpec::components as a Dir source"
    );
    assert_eq!(
        spec.components.len(),
        1,
        "only the enhancer component is staged"
    );

    let ltx25 = VideoGenInput {
        engine_id: "ltx_2_5",
        model_dir: PathBuf::from("/models/ltx-2.5-mlx/dev/q4"),
        ..VideoGenInput::default()
    };
    let spec = video_load_spec(&ltx25);
    assert!(
        spec.text_encoder.is_none(),
        "LTX-2.5 resolves its packed generation encoder from split_model.json"
    );
    assert!(
        matches!(spec.components.get("enhancer"), Some(WeightsSource::Dir(path)) if path == &PathBuf::from("/models/ltx-2.5-mlx/enhancer")),
        "the stock enhancer must resolve from the snapshot root, not the selected tier"
    );
    assert_eq!(
        spec.offload_policy,
        OffloadPolicy::Sequential,
        "LTX-2.5 must stage its major components sequentially"
    );
    assert_eq!(
        spec.load_shape,
        gen_core::LoadShape::DeferredMaterialization,
        "an adapter-free LTX-2.5 load must make bounded transformer residency reachable"
    );
    let candle_ltx25 = VideoGenInput {
        engine_id: "ltx_2_5_distilled",
        model_dir: PathBuf::from("/models/ltx-2.5-mlx/dev/q4"),
        ..VideoGenInput::default()
    };
    assert!(
        video_load_spec(&candle_ltx25).components.is_empty(),
        "the Candle provider must not receive the MLX-only enhancer component"
    );
    let adapted_ltx25 = VideoGenInput {
        engine_id: "ltx_2_5_distilled",
        model_dir: PathBuf::from("/models/ltx-2.5-mlx/distilled/q4"),
        adapters: PreparedVideoAdapters {
            specs: vec![AdapterSpec::new(
                PathBuf::from("/models/ltx-2.5-mlx/distilled_lora/refinement.safetensors"),
                1.0,
                gen_core::AdapterKind::Lora,
            )],
            pins: BTreeMap::new(),
        },
        ..VideoGenInput::default()
    };
    let spec = video_load_spec(&adapted_ltx25);
    assert_eq!(spec.offload_policy, OffloadPolicy::Sequential);
    assert_eq!(
        spec.load_shape,
        gen_core::LoadShape::EagerMaterialization,
        "adapter-bearing LTX-2.5 loads must not claim bounded transformer residency"
    );

    let diffvae = VideoGenInput {
        engine_id: "ltx_2_5_distilled",
        model_dir: PathBuf::from("/models/ltx-2.5-mlx/distilled/q8"),
        use_diffusion_decoder: true,
        ..VideoGenInput::default()
    };
    assert!(
        matches!(
            video_load_spec(&diffvae).components.get("diffusion_video_vae"),
            Some(WeightsSource::File(path))
                if path == &PathBuf::from(
                    "/models/ltx-2.5-mlx/distilled/q8/vae_diffusion_decoder.safetensors"
                )
        ),
        "the DiffVAE selector stages the exact selected tier component"
    );
}

/// sc-12631 / sc-13175 / sc-14625: the candle video engines that require the provider's sequential
/// `candle.vramGbByTier` peak load with `OffloadPolicy::Sequential` — the A14B (T2V + I2V) so its two
/// 14B experts swap one-resident-at-a-time, and the dense TI2V-5B (sc-13175) so its UMT5 TE + z48 VAE
/// are flushed off-GPU around the denoise. That residency is the coupling that makes the gate's
/// admission number truthful. SVD-XT stages conditioner → UNet → VAE decode, while LTX has no
/// offload lifecycle and stays `Resident`. Both halves are pinned: the policy predicate AND that
/// `video_load_spec` actually threads it onto the `LoadSpec`
/// (a decoupled predicate that never reached the spec would silently OOM on the resident path the gate
/// did not size for).
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_sequential_video_engines_offload_others_resident() {
    for id in [
        "svd_xt",
        "wan2_2_ti2v_5b",
        "wan2_2_t2v_14b",
        "wan2_2_i2v_14b",
    ] {
        assert_eq!(
            candle_video_offload_policy(id),
            OffloadPolicy::Sequential,
            "{id} must offload (sized by its measured sequential peak, not the resident load)"
        );
        // Mirror `generate_candle_video_using`, which sets the input's policy from the predicate;
        // this pins that `video_load_spec` then threads it onto the `LoadSpec` (the coupling that
        // makes the sequential-peak gate truthful).
        let input = VideoGenInput {
            engine_id: id,
            offload_policy: candle_video_offload_policy(id),
            ..VideoGenInput::default()
        };
        assert_eq!(
            video_load_spec(&input).offload_policy,
            OffloadPolicy::Sequential,
            "{id}: video_load_spec must thread Sequential onto the LoadSpec"
        );
    }
    // LTX carries no offload lifecycle — forcing it sequential would be a no-op that misleads.
    let id = "ltx_2_3_distilled";
    assert_eq!(
        candle_video_offload_policy(id),
        OffloadPolicy::Resident,
        "{id} must stay resident"
    );
    let input = VideoGenInput {
        engine_id: id,
        offload_policy: candle_video_offload_policy(id),
        ..VideoGenInput::default()
    };
    assert_eq!(
        video_load_spec(&input).offload_policy,
        OffloadPolicy::Resident,
        "{id}: video_load_spec must keep Resident"
    );
}

/// The SVD production arm returns before the generic Wan/LTX input builder. Exercise the exact
/// builder that arm calls so moving Sequential only onto the later generic input cannot silently
/// restore the resident/OOM path.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_svd_production_input_threads_sequential_into_load_spec() {
    let request = request(json!({
        "projectId": "p",
        "model": "svd",
        "mode": "image_to_video",
        "width": 1024,
        "height": 576,
        "fps": 7,
        "seed": 42,
        "advanced": { "numFrames": 25, "decodeChunkSize": 8, "steps": 25 }
    }));
    let input = candle_svd_input(
        "svd_xt",
        PathBuf::from("/models/svd"),
        Vec::new(),
        &request,
        SvdVramPreflight {
            frames: 25,
            decode_chunk_size: 8,
            steps: 25,
        },
    );
    assert_eq!(input.offload_policy, OffloadPolicy::Sequential);
    assert_eq!(
        video_load_spec(&input).offload_policy,
        OffloadPolicy::Sequential,
        "the exact production SVD input must load the measured sequential lifecycle"
    );
}

/// Q8 opt-in detection (sc-5679): `advanced.mlxQuantize: 8` (int or string) → true; absent / Q4
/// → false. Drives both the resolve quant preference and the on-demand q8 fetch.
#[cfg(target_os = "macos")]
#[test]
fn ltx_wants_q8_reads_mlx_quantize() {
    let with = |adv: Value| {
        request(json!({ "projectId": "p", "model": "ltx_2_3", "prompt": "x", "advanced": adv }))
    };
    assert!(ltx_wants_q8(&with(json!({ "mlxQuantize": 8 }))));
    assert!(ltx_wants_q8(&with(json!({ "mlxQuantize": "8" }))));
    assert!(!ltx_wants_q8(&with(json!({ "mlxQuantize": 4 }))));
    assert!(!ltx_wants_q8(&request(
        json!({ "projectId": "p", "model": "ltx_2_3", "prompt": "x" })
    )));
}

/// bf16 opt-in detection (sc-8513): `advanced.mlxQuantize <= 0` (int or string) → true; Q4/Q8 /
/// absent → false. Drives the dense-tier preference + the on-demand bf16 fetch. Also asserts the
/// tier order the three cases resolve to (bf16 only ever tried on an explicit opt-in).
#[cfg(target_os = "macos")]
#[test]
fn ltx_wants_bf16_and_tier_order() {
    let with = |adv: Value| {
        request(json!({ "projectId": "p", "model": "ltx_2_3", "prompt": "x", "advanced": adv }))
    };
    assert!(ltx_wants_bf16(&with(json!({ "mlxQuantize": 0 }))));
    assert!(ltx_wants_bf16(&with(json!({ "mlxQuantize": -1 }))));
    assert!(ltx_wants_bf16(&with(json!({ "mlxQuantize": "0" }))));
    assert!(!ltx_wants_bf16(&with(json!({ "mlxQuantize": 4 }))));
    assert!(!ltx_wants_bf16(&with(json!({ "mlxQuantize": 8 }))));
    let plain = request(json!({ "projectId": "p", "model": "ltx_2_3", "prompt": "x" }));
    assert!(!ltx_wants_bf16(&plain));

    assert_eq!(
        ltx_bundle_tier_order(&with(json!({ "mlxQuantize": 0 }))),
        &["bf16", "q8", "q4"]
    );
    assert_eq!(
        ltx_bundle_tier_order(&with(json!({ "mlxQuantize": 8 }))),
        &["q8", "q4"]
    );
    // sc-10859: a plain request (no mlxQuantize) defaults q4-first on the video lane (NOT the
    // sc-10726 app-wide q8 — no MLX video Q8 lever); bf16 stays out of the default search path.
    assert_eq!(ltx_bundle_tier_order(&plain), &["q4", "q8"]);
    // An explicit Q4 pick stays q4-first.
    assert_eq!(
        ltx_bundle_tier_order(&with(json!({ "mlxQuantize": 4 }))),
        &["q4", "q8"]
    );
}

#[cfg(target_os = "macos")]
#[test]
fn svd_engine_id_maps_only_svd() {
    assert_eq!(svd_engine_id("svd"), Some("svd_xt"));
    assert_eq!(svd_engine_id("ltx_2_3"), None);
    assert_eq!(svd_engine_id("wan_2_2"), None);
    assert_eq!(svd_engine_id("svd_xt"), None);
}

/// SVD knobs resolve advanced → manifest entry → builtin default, then clamp; `conditioningFps`
/// reads the `condFps` manifest key. Mirrors the torch `svd_video` `_pipeline_kwargs` mapping.
#[cfg(target_os = "macos")]
#[test]
fn svd_knobs_resolve_advanced_over_manifest_over_default() {
    // Bare request → builtin defaults.
    let bare = request(json!({ "projectId": "p", "model": "svd", "sourceAssetId": "a" }));
    assert_eq!(
        resolved_svd_i32(&bare, "numFrames", "numFrames", 25, 1, 25),
        25
    );
    assert_eq!(
        resolved_svd_i32(&bare, "motionBucketId", "motionBucketId", 127, 1, 255),
        127
    );
    assert_eq!(
        resolved_svd_i32(&bare, "conditioningFps", "condFps", 7, 1, 30),
        7
    );
    assert_eq!(
        resolved_svd_i32(&bare, "decodeChunkSize", "decodeChunkSize", 8, 1, 64),
        8
    );
    assert_eq!(
        resolved_svd_f32(&bare, "noiseAugStrength", "noiseAugStrength", 0.02),
        0.02
    );
    assert_eq!(svd_steps(&bare), 25); // balanced

    // Manifest entry overrides the builtin default; advanced overrides the manifest.
    let layered = request(json!({
        "projectId": "p", "model": "svd", "sourceAssetId": "a", "quality": "fast",
        "modelManifestEntry": {
            "motionBucketId": 180, "condFps": 6, "noiseAugStrength": 0.1,
            "steps": { "fast": 12, "balanced": 25, "best": 30 }
        },
        "advanced": { "motionBucketId": 200, "decodeChunkSize": "16" }
    }));
    // advanced wins for motionBucketId; manifest wins for condFps + noiseAug.
    assert_eq!(
        resolved_svd_i32(&layered, "motionBucketId", "motionBucketId", 127, 1, 255),
        200
    );
    assert_eq!(
        resolved_svd_i32(&layered, "conditioningFps", "condFps", 7, 1, 30),
        6
    );
    assert_eq!(
        resolved_svd_f32(&layered, "noiseAugStrength", "noiseAugStrength", 0.02),
        0.1
    );
    // numeric string parses.
    assert_eq!(
        resolved_svd_i32(&layered, "decodeChunkSize", "decodeChunkSize", 8, 1, 64),
        16
    );
    // steps from manifest's quality ladder (fast).
    assert_eq!(svd_steps(&layered), 12);

    // Out-of-range values clamp to the engine-safe bounds.
    let extreme = request(json!({
        "projectId": "p", "model": "svd", "sourceAssetId": "a",
        "advanced": { "motionBucketId": 999, "numFrames": 99, "decodeChunkSize": 0 }
    }));
    assert_eq!(
        resolved_svd_i32(&extreme, "motionBucketId", "motionBucketId", 127, 1, 255),
        255
    );
    assert_eq!(
        resolved_svd_i32(&extreme, "numFrames", "numFrames", 25, 1, 25),
        25
    );
    assert_eq!(
        resolved_svd_i32(&extreme, "decodeChunkSize", "decodeChunkSize", 8, 1, 64),
        1
    );
}

/// Locate the cached SVD-XT diffusers snapshot (the stock HF repo the engine loads directly), or
/// `None` if absent — `$SCENEWORKS_MLX_SVD_DIR` else the default HF hub cache.
#[cfg(target_os = "macos")]
fn svd_real_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("SCENEWORKS_MLX_SVD_DIR") {
        let path = PathBuf::from(dir.trim());
        if svd_dir_is_complete(&path) {
            return Some(path);
        }
    }
    let snaps = PathBuf::from(std::env::var("HOME").ok()?)
        .join(".cache/huggingface/hub")
        .join("models--stabilityai--stable-video-diffusion-img2vid-xt")
        .join("snapshots");
    std::fs::read_dir(&snaps)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .find(|path| svd_dir_is_complete(path))
}

/// Real in-process SVD-XT image→video through the engine: load the stock diffusers snapshot,
/// animate a synthetic reference image into a tiny clip, and assert the decode seam returns the
/// requested RGB8 frames at the OUTPUT/playback fps (decoupled from the conditioning fps; sc-3764)
/// with NO audio and streamed denoise progress. Exercises the worker's `run_video_generation`
/// path (with the sc-3523 motion knobs) end to end. `#[ignore]` — the weights live outside CI.
#[cfg(target_os = "macos")]
#[ignore = "loads the real SVD-XT weights; run manually on a Mac with the checkpoint cached"]
#[test]
fn svd_real_weights_image_to_video() {
    let Some(model_dir) = svd_real_dir() else {
        eprintln!("skipping svd_real_weights_image_to_video: no SVD-XT checkpoint found");
        return;
    };
    let (w, h) = (64u32, 64u32);
    let mut pixels = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 3) as usize;
            pixels[i] = (x * 255 / w) as u8;
            pixels[i + 1] = (y * 255 / h) as u8;
            pixels[i + 2] = 128;
        }
    }
    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id: "svd_xt",
        model_dir,
        width: 256,
        height: 256,
        frames: 4,
        // Playback fps (24) distinct from the conditioning fps (7) to prove the decouple (sc-3764).
        fps: 24,
        steps: Some(2),
        seed: 7,
        conditioning: vec![Conditioning::Reference {
            image: Image {
                width: w,
                height: h,
                pixels,
            },
            strength: None,
        }],
        motion_bucket_id: Some(127.0),
        noise_aug_strength: Some(0.02),
        decode_chunk_size: Some(2),
        conditioning_fps: Some(7),
        ..VideoGenInput::default()
    };
    let cancel = CancelFlag::new();
    let mut steps = 0u32;
    let mut on_progress = |progress: Progress| {
        if let Progress::Step { .. } = progress {
            steps += 1;
        }
    };
    let decoded =
        run_video_generation(input, &cancel, &mut on_progress).expect("svd i2v generation");
    assert_eq!(decoded.frames.len(), 4, "4 frames");
    assert_eq!(
        decoded.fps, 24,
        "output fps follows the playback fps, not the conditioning fps (sc-3764)"
    );
    assert!(decoded.audio.is_none(), "SVD emits no audio");
    assert!(steps > 0, "denoise progress streamed");
    assert!(decoded
        .frames
        .iter()
        .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize));
}

/// sc-14625's SceneWorks-side real route: load the CUDA provider through the pinned runtime bundle
/// with sequential offload, render a one-step 25-frame 1024x576 clip, run the same libx264 encoder
/// used by production, and verify both the physical MP4 and routing/provenance facts. The full
/// 25-step memory gate lives in inference's ignored smoke; one step here keeps this independent
/// worker/encoder/provenance gate practical while retaining the same peak shapes and decode recipe.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[ignore = "loads real SVD-XT weights and requires CUDA plus ffmpeg/ffprobe"]
#[test]
fn svd_cuda_real_weights_encode_h264_and_preserve_provenance() {
    let model_dir = PathBuf::from(
        std::env::var("SCENEWORKS_CUDA_SVD_DIR")
            .expect("set SCENEWORKS_CUDA_SVD_DIR to the complete SVD-XT snapshot"),
    );
    assert!(
        svd_dir_is_complete(&model_dir),
        "SCENEWORKS_CUDA_SVD_DIR is not a complete SVD-XT snapshot"
    );

    let (source_w, source_h) = (64u32, 64u32);
    let mut source_pixels = vec![0u8; (source_w * source_h * 3) as usize];
    for y in 0..source_h {
        for x in 0..source_w {
            let i = ((y * source_w + x) * 3) as usize;
            source_pixels[i] = (x * 255 / source_w) as u8;
            source_pixels[i + 1] = (y * 255 / source_h) as u8;
            source_pixels[i + 2] = ((x + y) % 251) as u8;
        }
    }

    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id: "svd_xt",
        model_dir,
        width: 1024,
        height: 576,
        frames: 25,
        fps: 7,
        steps: Some(1),
        seed: 42,
        conditioning: vec![Conditioning::Reference {
            image: Image {
                width: source_w,
                height: source_h,
                pixels: source_pixels,
            },
            strength: None,
        }],
        motion_bucket_id: Some(127.0),
        noise_aug_strength: Some(0.02),
        decode_chunk_size: Some(8),
        conditioning_fps: Some(7),
        ..VideoGenInput::default()
    };
    let spec = LoadSpec::new(WeightsSource::Dir(input.model_dir.clone()))
        .with_offload_policy(OffloadPolicy::Sequential);
    let generator = crate::inference_runtime::load("svd_xt", &spec)
        .expect("load pinned candle SVD provider sequentially");
    assert!(
        generator
            .descriptor()
            .capabilities
            .supports_sequential_offload
    );

    let cancel = CancelFlag::new();
    let mut progress_events = 0usize;
    let decoded =
        run_loaded_video_generation(generator.as_ref(), input, &cancel, &mut |_progress| {
            progress_events += 1
        })
        .expect("real CUDA SVD generation");
    assert_eq!(decoded.frames.len(), 25);
    assert_eq!(decoded.fps, 7);
    assert!(decoded.audio.is_none());
    assert!(progress_events > 0);
    assert!(decoded
        .frames
        .iter()
        .all(|frame| (frame.width, frame.height) == (1024, 576)));

    let clip = EncodedClip::measure(&decoded);
    let temp = tempfile::tempdir().expect("temp output dir");
    let media_path = temp.path().join("svd-real.mp4");
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime")
        .block_on(encode_media(&media_path, decoded, None, None))
        .expect("SceneWorks libx264 encode");

    let probe = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
        ])
        .arg(&media_path)
        .output()
        .expect("run ffprobe");
    assert!(
        probe.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let probe: Value = serde_json::from_slice(&probe.stdout).expect("ffprobe JSON");
    let stream = &probe["streams"][0];
    assert_eq!(stream["codec_name"], json!("h264"));
    assert_eq!(stream["width"], json!(1024));
    assert_eq!(stream["height"], json!(576));
    assert_eq!(stream["avg_frame_rate"], json!("7/1"));
    assert_eq!(stream["nb_read_frames"], json!("25"));

    let request = request(json!({
        "projectId": "p",
        "model": "svd",
        "mode": "image_to_video",
        "width": 1024,
        "height": 576,
        "fps": 7,
        "seed": 42,
        "advanced": { "numFrames": 25, "decodeChunkSize": 8, "steps": 1 }
    }));
    let plan = VideoPlan::new(&request, temp.path());
    let fact = video_asset_fact(
        &plan,
        resolve_video_seed(&request),
        candle_video_adapter_label("svd_xt"),
        svd_raw_settings(&request),
        None,
        clip,
    );
    let raw = &fact["rawAdapterSettings"];
    assert_eq!(candle_video_engine_id(&request.model), Some("svd_xt"));
    assert_eq!(candle_video_adapter_label("svd_xt"), "candle_svd");
    assert_eq!(fact["seed"], json!(42));
    assert_eq!(fact["model"], json!("svd"));
    assert_eq!(fact["adapter"], json!("candle_svd"));
    assert_eq!(raw["model"], json!("svd"));
    assert_eq!(raw["frameCount"], json!(25));
    assert_eq!(raw["fps"], json!(7));
    assert_eq!(raw["realModelInference"], json!(true));
}

/// SeedVR2 video upscale (epic 4811 / sc-4816) end-to-end against the real 3B weights:
/// drives the same `run_loaded_video_generation` path the `video_upscale` handler uses
/// (a `VideoClip` of LR frames + a target size + `softness`), asserting an upscaled,
/// frame-count-preserving clip comes back. `#[ignore]` — the ~7 GB checkpoint lives outside
/// CI; run manually with `SCENEWORKS_SEEDVR2_DIR` pointed at a `numz/SeedVR2_comfyUI` snapshot
/// (e.g. the HF cache dir), on a Metal device.
#[cfg(target_os = "macos")]
#[test]
#[ignore = "loads the real SeedVR2 3B weights (~7GB); run manually with SCENEWORKS_SEEDVR2_DIR set"]
fn seedvr2_video_upscale_real_weights() {
    let dir = std::env::var("SCENEWORKS_SEEDVR2_DIR")
        .expect("set SCENEWORKS_SEEDVR2_DIR to a numz/SeedVR2_comfyUI checkpoint snapshot dir");
    // 8 low-res frames (a multiple of 4 ≥ 8 so the 4:1 causal-VAE compression preserves the
    // count) fed as the LR `VideoClip`; target = 2× (both ÷16).
    let frames: Vec<Image> = (0..8)
        .map(|i| Image {
            width: 64,
            height: 48,
            pixels: stub_video_rgb8(64, 48, 7, i, 8),
        })
        .collect();
    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id: "seedvr2_3b",
        model_dir: PathBuf::from(dir),
        conditioning: vec![Conditioning::VideoClip {
            frames,
            frame_idx: 0,
            strength: 1.0,
        }],
        width: 128,
        height: 96,
        frames: 8,
        fps: 16,
        seed: 0,
        softness: Some(0.3),
        ..VideoGenInput::default()
    };
    let cancel = CancelFlag::new();
    let decoded = run_video_generation(input, &cancel, &mut |_| {})
        .expect("seedvr2 video upscale generation");
    assert_eq!(
        decoded.frames.len(),
        8,
        "frame count preserved (chunk multiple-of-4, ≥8)"
    );
    assert!(
        decoded
            .frames
            .iter()
            .all(|f| f.width == 128 && f.height == 96),
        "every frame upscaled to the target 128x96"
    );
    assert!(
        decoded
            .frames
            .iter()
            .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize),
        "RGB8 buffers are well-formed"
    );
    assert!(
        decoded.audio.is_none(),
        "the engine emits no audio (worker muxes the source)"
    );
}

// sc-9595: streaming worker-window chunking for the SeedVR2 upscale (replaces the sc-8829 host-RAM
// cap). The seam-correctness guarantee is that WORKER-WINDOWED streaming assembly is FRAME-IDENTICAL
// to a single whole-clip `video::assemble_overlap` — same frame count, order, and cross-fade blend —
// reusing the engine's own public `plan_chunks`/`assemble_overlap` one level up. These tests model
// the engine as a deterministic per-chunk upscale (a pure function of its source pixel window +
// seed, which is what `pipeline::preprocess_chunk` guarantees), exactly as the real driver does, and
// exercise the `Seedvr2StreamAssembler`. Real-weight PIXEL identity of an internally sub-chunked
// worker window is a GPU-golden concern the ignore-gated smokes don't run (see the PR notes).

/// A single-channel synthetic frame (1×1 RGB, all bytes = `v`) — enough to test frame identity,
/// ordering, and the cross-fade blend byte-exactly.
#[cfg(native_lane)]
fn syn_frame(v: u8) -> Image {
    Image {
        width: 1,
        height: 1,
        pixels: vec![v, v, v],
    }
}

/// Model the engine's whole-clip upscale over synthetic frames: `plan_chunks` at engine chunk `c`,
/// each chunk = the (identity-)upscaled source window (clamp-padded past the end, like
/// `preprocess_chunk`), then `assemble_overlap`. Mirrors `pipeline::generate_video` exactly, minus
/// the real tensor pass — the deterministic per-chunk structure is what worker windowing must
/// reproduce.
#[cfg(native_lane)]
fn engine_whole_clip_synthetic(src: &[Image], c: i32, ov: i32) -> Vec<Image> {
    let n = src.len() as i32;
    let plan = seedvr2_video::plan_chunks(n, c, ov);
    let mut chunk_frames: Vec<Vec<Image>> = Vec::with_capacity(plan.len());
    for chunk in &plan {
        let mut frames = Vec::with_capacity(chunk.len as usize);
        for j in 0..chunk.len {
            let idx = (chunk.start + j).clamp(0, n - 1) as usize;
            frames.push(src[idx].clone());
        }
        chunk_frames.push(frames);
    }
    seedvr2_video::assemble_overlap(&plan, &chunk_frames, n, ov)
}

/// Drive the worker-window streaming path over synthetic frames: `plan_chunks` at the worker chunk
/// size, upscale each window via `engine_whole_clip_synthetic` (the engine re-plans internally at
/// engine chunk `engine_c` over the LOCAL window), and cross-fade across worker windows with the
/// `Seedvr2StreamAssembler`. Returns the streamed frame sequence + the max retained-tail length
/// observed (the memory bound).
#[cfg(native_lane)]
fn worker_streamed_synthetic(
    src: &[Image],
    worker_chunk: i32,
    engine_c: i32,
    ov: i32,
) -> (Vec<Image>, usize) {
    let n = src.len() as i32;
    let plan = seedvr2_video::plan_chunks(n, worker_chunk, ov);
    let mut assembler = Seedvr2StreamAssembler::new(n, ov);
    let mut out: Vec<Image> = Vec::new();
    let mut max_tail = 0usize;
    for chunk in &plan {
        let start = chunk.start.max(0) as usize;
        if start >= src.len() {
            break;
        }
        let end = (start + chunk.len.max(0) as usize).min(src.len());
        let window_src: Vec<Image> = src[start..end].to_vec();
        let upscaled = engine_whole_clip_synthetic(&window_src, engine_c, ov);
        out.extend(assembler.push_window(chunk.start, upscaled));
        max_tail = max_tail.max(assembler.retained.len());
    }
    out.extend(assembler.finish());
    (out, max_tail)
}

/// THE core seam-correctness guarantee (sc-9595): windowed streaming assembly is frame-identical to
/// a single whole-clip `assemble_overlap`, across a sweep of frame counts, worker-chunk sizes, and
/// engine-chunk sizes — including where the worker chunk and engine chunk differ. Byte-exact on the
/// synthetic frames, so both the frame ORDER and the cross-fade BLEND match the whole-clip path.
#[cfg(native_lane)]
#[test]
fn seedvr2_stream_matches_whole_clip_assembly() {
    let ov = seedvr2_video::DEFAULT_OVERLAP;
    let mut cases = 0;
    for n in [1usize, 5, 8, 12, 16, 20, 28, 40, 41, 64, 100, 137, 256, 257] {
        let src: Vec<Image> = (0..n)
            .map(|i| syn_frame(((i * 13 + 5) % 251) as u8))
            .collect();
        for &worker_chunk in &[16i32, 20, 32, 64] {
            for &engine_c in &[8i32, 12, 16, 24, 32] {
                let whole = engine_whole_clip_synthetic(&src, engine_c, ov);
                let (streamed, _) = worker_streamed_synthetic(&src, worker_chunk, engine_c, ov);
                assert_eq!(
                    streamed.len(),
                    n,
                    "frame count preserved (n={n}, worker={worker_chunk}, engine={engine_c})"
                );
                assert_eq!(
                    streamed, whole,
                    "windowed == whole-clip (n={n}, worker={worker_chunk}, engine={engine_c})"
                );
                cases += 1;
            }
        }
    }
    assert!(cases > 200, "swept a broad matrix ({cases} cases)");
}

/// The streaming assembler holds BOUNDED memory: the retained tail never exceeds one worker window
/// plus the overlap, regardless of clip length — the property that removes the whole-clip host-RAM
/// footprint the sc-8829 cap existed to bound.
#[cfg(native_lane)]
#[test]
fn seedvr2_stream_retains_bounded_tail() {
    let ov = seedvr2_video::DEFAULT_OVERLAP;
    let worker_chunk = SEEDVR2_WORKER_CHUNK_FRAMES;
    // A long clip that would be tens of GB of RGB8 whole — the exact case the cap rejected.
    let n = 4000usize;
    let src: Vec<Image> = (0..n).map(|i| syn_frame((i % 251) as u8)).collect();
    let (streamed, max_tail) = worker_streamed_synthetic(&src, worker_chunk, 16, ov);
    assert_eq!(streamed.len(), n, "every frame emitted, in order");
    // The retained tail is at most one merged worker window (worker_chunk + a partial next window's
    // overlap), never the whole clip — orders of magnitude below `n`.
    assert!(
        max_tail as i32 <= worker_chunk + ov + 1,
        "retained tail {max_tail} bounded by one window (~{}), not the {n}-frame clip",
        worker_chunk + ov
    );
}

/// Frame ORDER is preserved end-to-end: each streamed frame carries its source ordinal through the
/// (identity) upscale + cross-fade, so the sequence is monotonic and complete (no drops/dupes/swaps)
/// even across worker-window boundaries with a partial trailing window.
#[cfg(native_lane)]
#[test]
fn seedvr2_stream_preserves_frame_order() {
    let ov = seedvr2_video::DEFAULT_OVERLAP;
    // 150 frames, worker chunk 64 → 3 worker windows with a partial last one; a value per ordinal.
    let n = 150usize;
    let src: Vec<Image> = (0..n).map(|i| syn_frame((i % 251) as u8)).collect();
    let (streamed, _) = worker_streamed_synthetic(&src, SEEDVR2_WORKER_CHUNK_FRAMES, 16, ov);
    assert_eq!(streamed.len(), n);
    // Non-overlap frames pass through unblended → equal to the source ordinal value; overlap frames
    // are cross-faded but between two IDENTICAL-value windows here only at seams. Compare to the
    // whole-clip oracle for the exact expected values.
    let whole = engine_whole_clip_synthetic(&src, 16, ov);
    assert_eq!(
        streamed, whole,
        "streamed frames match the whole-clip oracle"
    );
}

/// Cap removal (sc-9595): a clip that the sc-8829 cap would have REJECTED (huge whole-clip RGB8
/// footprint) now streams to completion with the correct frame count and no error — the capability
/// narrowing is gone. (The removed `check_seedvr2_host_ram` / `seedvr2_estimated_host_bytes`
/// helpers no longer exist; this test would not compile if a hard cap were reintroduced in the
/// streaming path.)
#[cfg(native_lane)]
#[test]
fn seedvr2_stream_upscales_formerly_capped_clip() {
    let ov = seedvr2_video::DEFAULT_OVERLAP;
    // ~4300 frames — the finding's pathological few-minute 1080p clip the old cap rejected outright.
    let n = 4300usize;
    let src: Vec<Image> = (0..n).map(|i| syn_frame((i % 251) as u8)).collect();
    let (streamed, max_tail) = worker_streamed_synthetic(&src, SEEDVR2_WORKER_CHUNK_FRAMES, 16, ov);
    assert_eq!(
        streamed.len(),
        n,
        "the formerly-capped clip streams in full"
    );
    assert!(
        (max_tail as i32) < n as i32 / 10,
        "peak retained frames stay far below the whole clip (bounded memory)"
    );
}

/// The `ScratchDir` RAII guard removes the (multi-GB, in prod) output PNG scratch on the ERROR path
/// (sc-9595 review): dropping an ARMED guard deletes a populated dir — this is the guarantee that
/// covers a create_dir_all / progress-POST / encode `?`-return or a cancel between the stream and the
/// encode, where the old code leaked the whole 4× sequence. Disarming (the success path, after the
/// caller already removed the dir) makes Drop a no-op so it can't fight a concurrent same-name reuse.
#[cfg(native_lane)]
#[test]
fn scratch_dir_guard_cleans_up_on_drop_and_respects_disarm() {
    let base_guard = tempfile::Builder::new()
        .prefix("sceneworks_seedvr2_scratchtest_")
        .tempdir()
        .expect("temp dir");
    let base = base_guard.path();

    // ARMED guard dropped (error path): a populated dir + a nested file are removed on Drop.
    let armed_dir = base.join("armed");
    std::fs::create_dir_all(&armed_dir).unwrap();
    std::fs::write(armed_dir.join("frame_00001.png"), b"not-a-real-png").unwrap();
    assert!(armed_dir.exists(), "precondition: scratch populated");
    {
        let _guard = ScratchDir::new(armed_dir.clone());
        // Simulate the post-stream encode span returning Err before any manual cleanup: the guard
        // goes out of scope here without disarming.
    }
    assert!(
        !armed_dir.exists(),
        "armed guard's Drop must remove the leaked output scratch on the error path"
    );

    // DISARMED guard dropped (success path): the caller already removed the dir, and Drop must NOT
    // re-remove — modelled by a dir the guard deliberately leaves intact.
    let disarmed_dir = base.join("disarmed");
    std::fs::create_dir_all(&disarmed_dir).unwrap();
    {
        let mut guard = ScratchDir::new(disarmed_dir.clone());
        guard.disarm();
    }
    assert!(
        disarmed_dir.exists(),
        "disarmed guard's Drop must be a no-op (caller owns cleanup)"
    );

    // A guard over an ALREADY-removed dir drops cleanly (benign NotFound, no panic).
    let missing_dir = base.join("missing");
    {
        let _guard = ScratchDir::new(missing_dir.clone());
    }
    assert!(!missing_dir.exists());
}

/// `advanced.noAudio` maps to the engine's `video_mode = "no_audio"`; enhance flags
/// flow through. Asserts the LTX request build (the VideoGenInput, pre-load).
#[cfg(target_os = "macos")]
#[test]
fn ltx_advanced_flags_map_to_video_gen_input() {
    let req = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "a fox",
        "advanced": { "noAudio": true, "enhancePrompt": true }
    }));
    assert!(advanced::bool(&req.advanced, "noAudio"));
    assert!(advanced::bool(&req.advanced, "enhancePrompt"));
    assert!(!advanced::bool(&req.advanced, "useUncensoredEnhancer"));
    // LTX adapters: a plain user LoRA is uniform (no per-pass schedule, no moe tag).
    let settings = crate::test_env::offline_settings();
    let none = resolve_ltx_adapters(&settings, &req).unwrap();
    assert!(none.is_empty());
}

/// The fixture's own HF hub cache: the path `huggingface_hub_cache_dir` falls back to for this
/// `data_dir`. Pin `HF_HUB_CACHE` here (see [`ltx_eros_auto_injects_distill_lora_per_pass`]) and
/// the resolver returns this dir outright rather than by fallback, so the fixture no longer
/// depends on the ambient environment being unset.
#[cfg(target_os = "macos")]
fn fake_hf_hub_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("cache").join("huggingface").join("hub")
}

/// Lay down a fake HF snapshot file under `data_dir`
/// (`cache/huggingface/hub/models--<org>--<name>/snapshots/<rev>/<file>`) and return its path, so
/// [`resolve_ltx_distill_adapter`] resolves hermetically (mirrors `write_fake_wan_lightning`).
#[cfg(target_os = "macos")]
fn write_fake_hf_lora(data_dir: &Path, repo: &str, file: &str) -> PathBuf {
    write_fake_hf_lora_at(
        data_dir,
        repo,
        "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
        file,
    )
}

/// [`write_fake_hf_lora`] at a caller-chosen revision, for the LTX-2.5 adapter — which resolves
/// through the PINNED [`LTX25_BUNDLE_REVISION`] resolver, so an arbitrary revision is exactly what
/// must NOT satisfy it.
#[cfg(target_os = "macos")]
fn write_fake_hf_lora_at(data_dir: &Path, repo: &str, revision: &str, file: &str) -> PathBuf {
    let snapshot = fake_hf_hub_dir(data_dir)
        .join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots")
        .join(revision);
    std::fs::create_dir_all(&snapshot).unwrap();
    let path = snapshot.join(file);
    write_lora_fixture(&path, None);
    path
}

/// The `ltx_2_3_eros` manifest shape [`resolve_ltx_distill_adapter`] reads: `mlx.autoDistillLora`
/// per-pass strengths plus the `resources.distilledLora` repo/file.
#[cfg(target_os = "macos")]
fn eros_manifest_entry(repo: &str, file: &str) -> Value {
    json!({
        "mlx": { "autoDistillLora": { "stage1Strength": 1.0, "stage2Strength": 0.4 } },
        "resources": { "distilledLora": { "repo": repo, "file": file } },
    })
}

/// Regression (10Eros noise): `ltx_2_3_eros` is not pre-distilled, so `resolve_ltx_adapters` must
/// auto-inject its cond_safe distill LoRA at per-pass strengths (1.0 first pass / 0.4 upscale) ahead
/// of any user LoRAs — the injection was lost in the sc-3037 Python→Rust video cutover, leaving the
/// undistilled base to collapse to noise. Strengths honor `advanced.distillStage*Strength`;
/// `advanced.useDistillLora = false` opts out.
#[cfg(target_os = "macos")]
#[test]
fn ltx_eros_auto_injects_distill_lora_per_pass() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_eros_distill_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    // PIN the hub cache at this fixture's own dir for the whole test, rather than depending on
    // the ambient environment. `huggingface_hub_cache_dir` reads `HF_HUB_CACHE` FIRST and returns
    // it outright, so this alone decides the resolver — whatever the host or a concurrent test
    // holds in the lower-priority `HUGGINGFACE_HUB_CACHE` / `HF_HOME`.
    //
    // This replaces a read-then-use ("skip if any HF var is set", then resolve) that was wrong
    // twice over: process-global `set_var` from another test could land between the check and the
    // use (sc-12380), AND on any box with an ambient HF cache the guard turned "env is set" into
    // a silent PASS that asserted nothing. Pinning removes both — there is no window to race and
    // no configuration in which this test quietly stops testing. `EnvVars` holds the crate-wide
    // env lock until it drops at end of test, so no concurrent writer can retarget the resolver.
    let _env = EnvVars::set(&[(
        "HF_HUB_CACHE",
        fake_hf_hub_dir(dir).to_str().expect("utf-8 fixture hub"),
    )]);
    let repo = "TenStrip/LTX2.3_Distilled_Lora_1.1_Experiments";
    let file = "ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors";
    let distill = write_fake_hf_lora(dir, repo, file);
    let settings = Settings {
        data_dir: dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };

    // Default: the distill LoRA is injected alone, at per-pass 1.0/0.4.
    let req = request(json!({
        "projectId": "p", "model": "ltx_2_3_eros", "prompt": "a fox",
        "modelManifestEntry": eros_manifest_entry(repo, file),
    }));
    let specs = resolve_ltx_adapters(&settings, &req).expect("resolve eros adapters");
    assert_eq!(specs.len(), 1, "the distill LoRA must be injected");
    assert_eq!(specs[0].path, distill);
    assert_eq!(specs[0].kind, AdapterKind::Lora);
    assert_eq!(specs[0].pass_scales, Some(vec![1.0, 0.4]));

    // A user LoRA stacks AFTER the distill (the distill is the model's base recipe).
    let user = dir.join("style.safetensors");
    write_lora_fixture(&user, None);
    let req_user = request(json!({
        "projectId": "p", "model": "ltx_2_3_eros", "prompt": "a fox",
        "modelManifestEntry": eros_manifest_entry(repo, file),
        "loras": [ { "path": user.to_string_lossy(), "weight": 0.5 } ],
    }));
    let specs = resolve_ltx_adapters(&settings, &req_user).expect("resolve eros + user");
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].pass_scales, Some(vec![1.0, 0.4]), "distill first");
    assert!(
        specs[1].pass_scales.is_none(),
        "user LoRA is uniform per-pass"
    );
    assert!((specs[1].scale - 0.5).abs() < 1e-6);

    // `advanced` overrides the per-pass strengths.
    let req_override = request(json!({
        "projectId": "p", "model": "ltx_2_3_eros", "prompt": "a fox",
        "modelManifestEntry": eros_manifest_entry(repo, file),
        "advanced": { "distillStage1Strength": 0.8, "distillStage2Strength": 0.2 },
    }));
    let specs = resolve_ltx_adapters(&settings, &req_override).expect("override strengths");
    assert_eq!(specs[0].pass_scales, Some(vec![0.8, 0.2]));

    // Opt-out disables the injection entirely (no user LoRAs → empty).
    let req_off = request(json!({
        "projectId": "p", "model": "ltx_2_3_eros", "prompt": "a fox",
        "modelManifestEntry": eros_manifest_entry(repo, file),
        "advanced": { "useDistillLora": false },
    }));
    assert!(resolve_ltx_adapters(&settings, &req_off)
        .unwrap()
        .is_empty());
}

/// Dev is a raw stage-one transformer: the shipped refinement adapter must arrive with `[0, 1]`
/// scales, resolved from the PINNED bundle revision the rest of the LTX-2.5 load is bound to.
/// Distilled is already refined and must not install that same adapter a second time.
///
/// `useDistillLora: false` is a rejection on dev (it contradicts a required component) and an
/// accepted no-op on distilled (which attaches no adapter either way) — see
/// [`resolve_ltx_distill_adapter`].
#[cfg(target_os = "macos")]
#[test]
fn ltx25_dev_attaches_stage_two_refinement_and_distilled_does_not() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_ltx25_distill_")
        .tempdir()
        .unwrap();
    let dir = dir_guard.path();
    let _env = EnvVars::set(&[(
        "HF_HUB_CACHE",
        fake_hf_hub_dir(dir).to_str().expect("utf-8 fixture hub"),
    )]);
    let repo = "SceneWorks/ltx-2.5-mlx";
    let file = "distilled_lora/ltx-2.5-22b-distilled-lora-450-bf16.safetensors";
    // Staged at the IMMUTABLE bundle revision, because that is the only one the 2.5 arm now reads.
    let adapter = write_fake_hf_lora_at(dir, repo, super::ltx::LTX25_BUNDLE_REVISION, file);
    let settings = Settings {
        data_dir: dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let manifest = json!({
        "id": "ltx_2_5", "family": "ltx-video", "type": "video",
        "capabilities": ["text_to_video"],
        "optionRouteFacts": { "videoMlxRouted": true, "candleVideoRouted": true },
        "mlx": { "autoDistillLora": { "stage1Strength": 0.0, "stage2Strength": 1.0 } },
        "resources": { "distilledLora": { "repo": repo, "file": file } }
    });
    let resolved = |value: Value| {
        let authored = value.as_object().unwrap();
        let effective = sceneworks_core::options::request_validation::resolve(
            "video",
            authored,
            manifest.as_object().unwrap(),
        )
        .unwrap();
        VideoRequest::from_resolved(authored, &effective).unwrap()
    };
    let dev = resolved(json!({
        "projectId": "p", "model": "ltx_2_5", "mode": "text_to_video", "prompt": "a fox",
        "advanced": { "transformerVariant": "dev" },
        "modelManifestEntry": manifest,
    }));
    assert_eq!(
        dev.options()
            .distill_stage1_strength
            .as_ref()
            .map(|bound| bound.value),
        Some(0.0),
        "shared resolution must materialize the manifest's first-pass default"
    );
    assert_eq!(
        dev.options()
            .distill_stage2_strength
            .as_ref()
            .map(|bound| bound.value),
        Some(1.0),
        "shared resolution must materialize the manifest's second-pass default"
    );
    let specs = resolve_ltx_adapters(&settings, &dev).expect("dev refinement adapter");
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].path, adapter);
    assert_eq!(specs[0].pass_scales, Some(vec![0.0, 1.0]));
    assert!(
        specs[0].path.starts_with(
            fake_hf_hub_dir(dir)
                .join(format!("models--{}", repo.replace('/', "--")))
                .join("snapshots")
                .join(super::ltx::LTX25_BUNDLE_REVISION)
        ),
        "the 2.5 refinement adapter must come out of the pinned bundle snapshot, not whichever \
         snapshot the unpinned most-files fallback happens to prefer: {}",
        specs[0].path.display()
    );

    // Opting out of a REQUIRED component is a payload error on dev rather than a silently ignored
    // knob — the same contract the `distillStage*Strength` overrides get below.
    let dev_opt_out = request(json!({
        "projectId": "p", "model": "ltx_2_5", "prompt": "a fox",
        "advanced": { "transformerVariant": "dev", "useDistillLora": false },
        "modelManifestEntry": manifest,
    }));
    let message = resolve_ltx_adapters(&settings, &dev_opt_out)
        .expect_err("dev cannot run without its stage-two refinement adapter")
        .to_string();
    assert!(
        message.contains("useDistillLora"),
        "the refusal must name the knob it rejects: {message}"
    );

    // The dev contract refuses authored scales, including values equal to the
    // manifest defaults; provenance, not numeric equality, decides the policy.
    for (key, value) in [
        ("distillStage1Strength", 0.0),
        ("distillStage1Strength", 1.0),
        ("distillStage2Strength", 1.0),
        ("distillStage2Strength", 0.0),
    ] {
        let mut advanced = json!({ "transformerVariant": "dev" });
        advanced[key] = json!(value);
        let override_scales = resolved(json!({
            "projectId": "p", "model": "ltx_2_5", "mode": "text_to_video", "prompt": "a fox",
            "advanced": advanced,
            "modelManifestEntry": manifest,
        }));
        assert!(
            resolve_ltx_adapters(&settings, &override_scales).is_err(),
            "authored {key} must be refused even when the other scale is defaulted"
        );
    }

    let invalid_contract = request(json!({
        "projectId": "p", "model": "ltx_2_5", "prompt": "a fox",
        "advanced": { "transformerVariant": "dev" },
        "modelManifestEntry": {
            "mlx": { "autoDistillLora": { "stage1Strength": 1.0, "stage2Strength": 0.4 } },
            "resources": { "distilledLora": { "repo": repo, "file": file } }
        }
    }));
    assert!(resolve_ltx_adapters(&settings, &invalid_contract).is_err());

    let missing_contract = request(json!({
        "projectId": "p", "model": "ltx_2_5", "prompt": "a fox",
        "advanced": { "transformerVariant": "dev" },
        "modelManifestEntry": { "resources": { "distilledLora": { "repo": repo, "file": file } } }
    }));
    assert!(resolve_ltx_adapters(&settings, &missing_contract).is_err());

    let distilled = request(json!({
        "projectId": "p", "model": "ltx_2_5", "prompt": "a fox",
        "modelManifestEntry": manifest,
    }));
    assert!(resolve_ltx_adapters(&settings, &distilled)
        .unwrap()
        .is_empty());

    // Distilled attaches no refinement adapter with or without the knob, so `false` describes what
    // actually happens and is accepted — the refusal above is scoped to where it would lie.
    let distilled_opt_out = request(json!({
        "projectId": "p", "model": "ltx_2_5", "prompt": "a fox",
        "advanced": { "useDistillLora": false },
        "modelManifestEntry": manifest,
    }));
    assert!(resolve_ltx_adapters(&settings, &distilled_opt_out)
        .expect("useDistillLora: false is a truthful no-op on the distilled variant")
        .is_empty());

    let missing = request(json!({
        "projectId": "p", "model": "ltx_2_5", "prompt": "a fox",
        "advanced": { "transformerVariant": "dev" },
        "modelManifestEntry": {
            "mlx": { "autoDistillLora": { "stage1Strength": 0.0, "stage2Strength": 1.0 } },
            "resources": { "distilledLora": { "repo": repo, "file": "distilled_lora/missing.safetensors" } }
        }
    }));
    assert!(resolve_ltx_adapters(&settings, &missing).is_err());
}

/// The LTX-2.5 refinement LoRA lives in the same repo as the checkpoint bundle, so it must be bound
/// to the same immutable [`LTX25_BUNDLE_REVISION`]. An adapter present ONLY under some other
/// snapshot of that repo — the shape a mutable `refs/main` re-push or a larger cached sibling
/// produces — must not be loadable. Mutating the 2.5 arm back to `huggingface_snapshot_dir` turns
/// this red, because the unpinned resolver happily returns that other snapshot.
#[cfg(target_os = "macos")]
#[test]
fn ltx25_refinement_adapter_only_resolves_at_the_pinned_bundle_revision() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_ltx25_unpinned_")
        .tempdir()
        .unwrap();
    let dir = dir_guard.path();
    let _env = EnvVars::set(&[(
        "HF_HUB_CACHE",
        fake_hf_hub_dir(dir).to_str().expect("utf-8 fixture hub"),
    )]);
    let repo = "SceneWorks/ltx-2.5-mlx";
    let file = "distilled_lora/ltx-2.5-22b-distilled-lora-450-bf16.safetensors";
    // Only an UNPINNED snapshot exists. `write_fake_hf_lora`'s revision is the arbitrary one.
    write_fake_hf_lora(dir, repo, file);
    let settings = Settings {
        data_dir: dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let dev = request(json!({
        "projectId": "p", "model": "ltx_2_5", "prompt": "a fox",
        "advanced": { "transformerVariant": "dev" },
        "modelManifestEntry": {
            "mlx": { "autoDistillLora": { "stage1Strength": 0.0, "stage2Strength": 1.0 } },
            "resources": { "distilledLora": { "repo": repo, "file": file } }
        }
    }));
    let message = resolve_ltx_adapters(&settings, &dev)
        .expect_err("an off-revision snapshot must not satisfy the pinned 2.5 adapter")
        .to_string();
    assert!(
        message.contains("not installed"),
        "the miss must surface as the actionable co-requisite error: {message}"
    );

    // 10Eros keeps the UNPINNED co-requisite lookup: its LoRA ships in its own repo, with no bundle
    // revision to agree with, so the same fixture shape must still resolve there.
    let eros_repo = "SceneWorks/ltx-2.3-eros-distill-lora";
    let eros_adapter = write_fake_hf_lora(dir, eros_repo, file);
    let eros = request(json!({
        "projectId": "p", "model": "ltx_2_3_eros", "prompt": "a fox",
        "modelManifestEntry": eros_manifest_entry(eros_repo, file),
    }));
    let specs = resolve_ltx_adapters(&settings, &eros).expect("eros still resolves unpinned");
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].path, eros_adapter);
}

/// A model that declares `mlx.autoDistillLora` but whose co-requisite distill LoRA is not installed
/// fails with an actionable payload error rather than silently degrading to noise; a model that
/// declares no `autoDistillLora` (base `ltx_2_3`) injects nothing.
#[cfg(target_os = "macos")]
#[test]
fn ltx_distill_lora_missing_errors_and_base_model_is_noop() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_eros_missing_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    // PIN the hub cache at this fixture's own (empty) dir for the whole test, the hermetic pattern
    // of `ltx_eros_auto_injects_distill_lora_per_pass`. Nothing is staged under it, so the distill
    // LoRA is genuinely missing → the resolver must error. The old "skip if any HF var is set"
    // guard both raced a concurrent `EnvVars::set` writer (sc-13898) and was a silent PASS on any
    // box with an ambient HF cache set; pinning removes both. `EnvVars` holds the crate-wide env
    // lock until it drops, so no concurrent writer can retarget the resolver mid-test.
    let _env = EnvVars::set(&[(
        "HF_HUB_CACHE",
        fake_hf_hub_dir(dir).to_str().expect("utf-8 fixture hub"),
    )]);
    let settings = Settings {
        data_dir: dir.to_path_buf(),
        ..crate::test_env::offline_settings()
    };

    // Declared distill LoRA, but nothing on disk → actionable error (not silent noise).
    let repo = "TenStrip/LTX2.3_Distilled_Lora_1.1_Experiments";
    let file = "ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors";
    let req = request(json!({
        "projectId": "p", "model": "ltx_2_3_eros", "prompt": "a fox",
        "modelManifestEntry": eros_manifest_entry(repo, file),
    }));
    assert!(matches!(
        resolve_ltx_adapters(&settings, &req),
        Err(WorkerError::InvalidPayload(_))
    ));

    // Base `ltx_2_3` declares no `autoDistillLora` → no injection.
    let base = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "a fox",
        "modelManifestEntry": { "family": "ltx-video" },
    }));
    assert!(resolve_ltx_adapters(&settings, &base).unwrap().is_empty());
}

/// The FLF keyframe knobs (sc-3055) parse from JSON numbers + numeric strings and fall back
/// to their defaults — these drive the two `Keyframe` strengths + the first keyframe's index.
#[cfg(target_os = "macos")]
#[test]
fn advanced_numeric_helpers_parse_flf_keyframe_knobs() {
    let req = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "a fox",
        "mode": "first_last_frame",
        "advanced": {
            "imageConditioningStrength": 0.8,        // JSON number
            "lastFrameConditioningStrength": "0.65",  // numeric string
            "imageFrameIndex": 2
        }
    }));
    assert_eq!(
        advanced::f32(&req.advanced, "imageConditioningStrength", 1.0),
        0.8
    );
    assert_eq!(
        advanced::f32(&req.advanced, "lastFrameConditioningStrength", 1.0),
        0.65
    );
    assert_eq!(advanced::i32(&req.advanced, "imageFrameIndex", 0), 2);
    // Absent keys → the fully-pinned defaults (strength 1.0, first index 0).
    let bare = request(json!({ "projectId": "p", "model": "ltx_2_3", "prompt": "a fox" }));
    assert_eq!(
        advanced::f32(&bare.advanced, "imageConditioningStrength", 1.0),
        1.0
    );
    assert_eq!(
        advanced::f32(&bare.advanced, "lastFrameConditioningStrength", 1.0),
        1.0
    );
    assert_eq!(advanced::i32(&bare.advanced, "imageFrameIndex", 0), 0);
}

#[cfg(native_lane)]
#[test]
fn ltx_i2v_strength_is_accepted_and_keyed_as_its_own_admission_axis() {
    let defaulted = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "a fox",
        "mode": "image_to_video"
    }));
    assert_eq!(ltx_i2v_conditioning_strength(&defaulted).unwrap(), 1.0);

    let explicit = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "a fox",
        "mode": "image_to_video", "advanced": { "imageConditioningStrength": 1.0 }
    }));
    assert_eq!(ltx_i2v_conditioning_strength(&explicit).unwrap(), 1.0);

    // sc-20799: a previously-valid non-1.0 strength must still RUN. It is resolved, not refused.
    for (value, expected) in [
        (json!(0.8), 0.8_f32),
        (json!("0.8"), 0.8_f32),
        (json!(0.0), 0.0_f32),
    ] {
        let permissive = request(json!({
            "projectId": "p", "model": "ltx_2_3", "prompt": "a fox",
            "mode": "image_to_video", "advanced": { "imageConditioningStrength": value }
        }));
        assert_eq!(
            ltx_i2v_conditioning_strength(&permissive).unwrap(),
            expected
        );
    }

    // What actually keeps the 1.0 receipt un-borrowable is the admission overlay, not a refusal:
    // every distinct strength is a distinct key, so no two strengths share an evidence identity.
    let overlay_for = |strength: f32| {
        let mut input = VideoGenInput {
            engine_id: "ltx_2_3",
            ..VideoGenInput::default()
        };
        input.conditioning = vec![Conditioning::Reference {
            image: gen_core::Image {
                width: 512,
                height: 512,
                pixels: Vec::new(),
            },
            strength: Some(strength),
        }];
        video_admission_overlay(&input, "", None)
            .unwrap()
            .expect("LTX reference overlay")
    };
    let pinned = overlay_for(1.0);
    let loosened = overlay_for(0.8);
    let other = overlay_for(0.5);
    assert_ne!(pinned, loosened);
    assert_ne!(loosened, other);
    assert_eq!(pinned, overlay_for(1.0));
}

/// `resolve_keyframe_conditioning` fails clearly when an FLF source/last-frame asset id is
/// missing (the guards run before any project/image IO, so no fixture is needed).
#[cfg(target_os = "macos")]
#[test]
fn keyframe_conditioning_requires_both_frame_assets() {
    let settings = crate::test_env::offline_settings();
    // No sourceAssetId.
    let no_first = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "a fox",
        "mode": "first_last_frame", "lastFrameAssetId": "asset_last"
    }));
    let err = resolve_keyframe_conditioning(&settings, &no_first, Path::new("/tmp/p"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("source image"), "got: {err}");
    // sourceAssetId but no lastFrameAssetId.
    let no_last = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "a fox",
        "mode": "first_last_frame", "sourceAssetId": "asset_first"
    }));
    let err = resolve_keyframe_conditioning(&settings, &no_last, Path::new("/tmp/p"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("last-frame image"), "got: {err}");
}

/// FLF on a 14B Wan MoE engine is rejected at the conditioning resolver (defence-in-depth
/// behind the routing gate, which already restricts FLF to `wan_2_2`/TI2V-5B).
#[cfg(native_lane)]
#[test]
fn wan_flf_rejected_on_non_ti2v_engine() {
    let settings = crate::test_env::offline_settings();
    let req = request(json!({
        "projectId": "p", "model": "wan_2_2_t2v_14b", "prompt": "a fox",
        "mode": "first_last_frame",
        "sourceAssetId": "a", "lastFrameAssetId": "b"
    }));
    let err = resolve_wan_conditioning(&settings, &req, Path::new("/tmp/p"), "wan2_2_t2v_14b")
        .unwrap_err()
        .to_string();
    assert!(err.contains("TI2V-5B"), "got: {err}");
}

/// A 1×1 RGB [`Image`] for clip-conditioning construction tests (the engine resizes; the
/// content is irrelevant — only the variant / frame_idx / strength mapping is under test).
#[cfg(native_lane)]
#[test]
fn wan5_conditioning_rejects_stale_media_before_asset_io() {
    let settings = crate::test_env::offline_settings();
    for payload in [
        json!({
            "projectId": "p", "model": "wan_2_2", "prompt": "a fox",
            "mode": "text_to_video", "sourceAssetId": "stale"
        }),
        json!({
            "projectId": "p", "model": "wan_2_2", "prompt": "a fox",
            "mode": "image_to_video", "sourceAssetId": "first", "lastFrameAssetId": "stale"
        }),
    ] {
        let req = request(payload);
        let error = resolve_wan_conditioning(
            &settings,
            &req,
            Path::new("/definitely/not/read"),
            "wan2_2_ti2v_5b",
        )
        .expect_err("contradictory media must fail before asset loading")
        .to_string();
        assert!(error.contains("must not carry"), "got: {error}");
    }
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_eros_resolves_the_manifest_managed_bundle_gemma() {
    let bundle_guard = tempfile::Builder::new()
        .prefix("sw_candle_eros_bundle_")
        .tempdir()
        .expect("temp dir");
    let gemma = bundle_guard.path().join("gemma");
    write_complete_gemma_dir(&gemma);
    assert_eq!(
        complete_ltx_bundle_gemma_dir(Some(bundle_guard.path().to_path_buf())).as_deref(),
        Some(gemma.as_path()),
        "fresh Eros installs must consume SceneWorks/ltx-2.3-mlx/gemma"
    );
    std::fs::remove_file(gemma.join("model-00002-of-00002.safetensors")).unwrap();
    assert!(complete_ltx_bundle_gemma_dir(Some(bundle_guard.path().to_path_buf())).is_none());
}

#[cfg(target_os = "macos")]
fn pixel(n: u8) -> Image {
    Image {
        width: 1,
        height: 1,
        pixels: vec![n, n, n],
    }
}

/// extend_clip → one `VideoClip` pinned at latent frame 0, strength `videoConditioningStrength`
/// (default 1.0); the bridge-only right knob is ignored.
#[cfg(target_os = "macos")]
#[test]
fn video_clip_conditioning_extend_maps_single_clip_at_zero() {
    let req = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "extend it",
        "mode": "extend_clip",
        "advanced": { "videoConditioningStrength": 0.7 }
    }));
    let cond = build_video_clip_conditioning(&req, vec![pixel(1), pixel(2)], None).unwrap();
    assert_eq!(cond.len(), 1);
    match &cond[0] {
        Conditioning::VideoClip {
            frames,
            frame_idx,
            strength,
        } => {
            assert_eq!(frames.len(), 2);
            assert_eq!(*frame_idx, 0);
            assert_eq!(*strength, 0.7);
        }
        other => panic!("expected VideoClip, got {other:?}"),
    }
}

/// video_bridge → left clip at 0 (`videoConditioningStrength`) + right clip at -1
/// (`bridgeRightVideoConditioningStrength`); both default to 1.0 when absent.
#[cfg(target_os = "macos")]
#[test]
fn video_clip_conditioning_bridge_maps_left_zero_right_tail() {
    let req = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "bridge them",
        "mode": "video_bridge",
        "advanced": { "bridgeRightVideoConditioningStrength": "0.5" }
    }));
    let cond = build_video_clip_conditioning(&req, vec![pixel(1)], Some(vec![pixel(2), pixel(3)]))
        .unwrap();
    assert_eq!(cond.len(), 2);
    match (&cond[0], &cond[1]) {
        (
            Conditioning::VideoClip {
                frames: left,
                frame_idx: left_idx,
                strength: left_strength,
            },
            Conditioning::VideoClip {
                frames: right,
                frame_idx: right_idx,
                strength: right_strength,
            },
        ) => {
            assert_eq!(left.len(), 1);
            assert_eq!(*left_idx, 0);
            assert_eq!(*left_strength, 1.0); // default
            assert_eq!(right.len(), 2);
            assert_eq!(*right_idx, -1); // engine negative-from-end (lf + idx)
            assert_eq!(*right_strength, 0.5); // numeric-string advanced knob
        }
        other => panic!("expected two VideoClips, got {other:?}"),
    }
}

/// video_bridge without the right clip frames is a construction error (defence behind the
/// resolver's `bridgeRightClipAssetId` guard).
#[cfg(target_os = "macos")]
#[test]
fn video_clip_conditioning_bridge_requires_right_clip() {
    let req = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "bridge them",
        "mode": "video_bridge"
    }));
    let err = build_video_clip_conditioning(&req, vec![pixel(1)], None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("right-side source clip"), "got: {err}");
}

/// Wan extend_clip → one boundary `Keyframe` at latent frame 0 (the source clip's last frame),
/// strength `videoConditioningStrength` (default 1.0); the right frame is ignored (sc-3357).
#[cfg(target_os = "macos")]
#[test]
fn wan_boundary_conditioning_extend_pins_last_frame_at_zero() {
    let req = request(json!({
        "projectId": "p", "model": "wan_2_2", "prompt": "extend it",
        "mode": "extend_clip",
        "advanced": { "videoConditioningStrength": 0.7 }
    }));
    let cond = build_wan_boundary_conditioning(&req, pixel(1), Some(pixel(2))).unwrap();
    assert_eq!(cond.len(), 1);
    match &cond[0] {
        Conditioning::Keyframe {
            frame_idx,
            strength,
            ..
        } => {
            assert_eq!(*frame_idx, 0);
            assert_eq!(*strength, 0.7);
        }
        other => panic!("expected Keyframe, got {other:?}"),
    }
}

/// Wan video_bridge → left clip's last frame at 0 (`videoConditioningStrength`) + right clip's
/// first frame at -1 (`bridgeRightVideoConditioningStrength`); mechanically FLF (sc-3357).
#[cfg(target_os = "macos")]
#[test]
fn wan_boundary_conditioning_bridge_pins_both_boundaries() {
    let req = request(json!({
        "projectId": "p", "model": "wan_2_2", "prompt": "bridge them",
        "mode": "video_bridge",
        "advanced": { "bridgeRightVideoConditioningStrength": "0.5" }
    }));
    let cond = build_wan_boundary_conditioning(&req, pixel(1), Some(pixel(2))).unwrap();
    assert_eq!(cond.len(), 2);
    match (&cond[0], &cond[1]) {
        (
            Conditioning::Keyframe {
                frame_idx: left_idx,
                strength: left_strength,
                ..
            },
            Conditioning::Keyframe {
                frame_idx: right_idx,
                strength: right_strength,
                ..
            },
        ) => {
            assert_eq!(*left_idx, 0);
            assert_eq!(*left_strength, 1.0); // default
            assert_eq!(*right_idx, -1); // engine negative-from-end
            assert_eq!(*right_strength, 0.5); // numeric-string advanced knob
        }
        other => panic!("expected two Keyframes, got {other:?}"),
    }
}

/// Wan video_bridge without the right boundary frame is a construction error (defence behind
/// the resolver's `bridgeRightClipAssetId` guard).
#[cfg(target_os = "macos")]
#[test]
fn wan_boundary_conditioning_bridge_requires_right_frame() {
    let req = request(json!({
        "projectId": "p", "model": "wan_2_2", "prompt": "bridge them",
        "mode": "video_bridge"
    }));
    let err = build_wan_boundary_conditioning(&req, pixel(1), None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("right-side source clip"), "got: {err}");
}

/// The IC-LoRA detector matches the torch `lora_looks_like_ic_lora` markers (flags, role,
/// and "ic-lora" / "ltx-2-3-ic-" in id/name/path/files) and rejects an ordinary LoRA.
#[cfg(target_os = "macos")]
#[test]
fn ic_lora_detection_matches_torch_markers() {
    // Explicit flags.
    assert!(loras_contain_ic_lora(&[json!({ "icLora": true })]));
    assert!(loras_contain_ic_lora(&[json!({ "isIcLora": true })]));
    // conditioningRole (with the `-`/`_` normalisation).
    assert!(loras_contain_ic_lora(&[
        json!({ "conditioningRole": "IC-Lora" })
    ]));
    // Name / id / path markers.
    assert!(loras_contain_ic_lora(&[
        json!({ "name": "LTX-2.3-22b-IC-LoRA-Union-Control" })
    ]));
    assert!(loras_contain_ic_lora(&[
        json!({ "id": "ltx_2_3_ic_union" })
    ]));
    assert!(loras_contain_ic_lora(&[
        json!({ "source": { "files": ["my-ic-lora.safetensors"] } })
    ]));
    // A bare string id.
    assert!(loras_contain_ic_lora(&[json!("some-ic-lora-v2")]));
    // An ordinary LoRA is not an IC-LoRA.
    assert!(!loras_contain_ic_lora(&[
        json!({ "name": "cinematic-style", "path": "/loras/cinematic.safetensors" })
    ]));
    assert!(!loras_contain_ic_lora(&[]));
}

/// extend/bridge conditioning fails clearly (before any IO) when no IC-LoRA is installed —
/// mirrors the torch gate; without the adapter the appended clip tokens are inert.
#[cfg(target_os = "macos")]
#[tokio::test]
async fn video_clip_conditioning_requires_ic_lora() {
    // The IC-LoRA gate returning before any I/O is the claim; pin the network fields so a
    // regression that breaks it fails locally instead of dialing out (sc-12380).
    let settings = offline_settings();
    let api = ApiClient::new(&settings);
    // The IC-LoRA gate is the resolver's first check, so it returns before touching `job`
    // / the api / disk — a minimal snapshot suffices.
    let job: JobSnapshot = serde_json::from_value(json!({
        "id": "job-extend-1",
        "type": "video_extend",
        "status": "preparing",
        "projectId": "p",
        "projectName": "P",
        "payload": {},
        "result": {},
        "requestedGpu": "auto",
        "assignedGpu": null,
        "workerId": null,
        "progress": 0,
        "stage": "preparing",
        "message": "",
        "error": null,
        "etaSeconds": null,
        "attempts": 1,
        "cancelRequested": false,
        "createdAt": "2026-06-09T00:00:00Z",
        "updatedAt": "2026-06-09T00:00:00Z"
    }))
    .expect("job snapshot");
    let req = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "extend it",
        "mode": "extend_clip", "sourceClipAssetId": "clip_a",
        "loras": [{ "name": "cinematic-style" }]
    }));
    let err = resolve_video_clip_conditioning(&api, &settings, &job, &req, Path::new("/tmp/p"))
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("IC-LoRA"), "got: {err}");
}

/// An LTX-2.3 snapshot **complete for the current engine** ([`ltx_dir_is_complete`]),
/// else `None` so the smoke skips. Checks `$SCENEWORKS_MLX_LTX_DIR`, the turnkey SceneWorks
/// bundle's `q4/`/`q8/` subdirs in the HF cache ([`LTX_BUNDLE_REPO`], `SceneWorks/ltx-2.3-mlx`),
/// and the app-managed `<data>/models/mlx/*` dirs (which predate the audio+i2v layout, so skip).
#[cfg(target_os = "macos")]
fn ltx_complete_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("SCENEWORKS_MLX_LTX_DIR") {
        candidates.push(PathBuf::from(dir.trim()));
    }
    if let Ok(home) = std::env::var("HOME") {
        let hub = PathBuf::from(&home).join(".cache/huggingface/hub");
        // The turnkey SceneWorks bundle: each snapshot carries `q4/` + `q8/` checkpoint subdirs.
        let snapshots = hub
            .join("models--SceneWorks--ltx-2.3-mlx")
            .join("snapshots");
        if let Ok(entries) = std::fs::read_dir(&snapshots) {
            for snapshot in entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
                candidates.push(snapshot.join("q4"));
                candidates.push(snapshot.join("q8"));
            }
        }
        let base =
            PathBuf::from(home).join("Library/Application Support/SceneWorks/data/models/mlx");
        for id in [
            "ltx_2_3_base_q4",
            "ltx_2_3_base_q8",
            "ltx_2_3_eros",
            "ltx_2_3",
        ] {
            candidates.push(base.join(id));
        }
    }
    candidates.into_iter().find(|dir| ltx_dir_is_complete(dir))
}

/// Real in-process LTX-2.3 T2V **with synchronized audio** through the engine. Loads a
/// complete converted snapshot + the cached Gemma TE and denoises a tiny 9-frame clip,
/// asserting frames come back RGB8-sized **and an audio track is produced** with streamed
/// progress. `#[ignore]` + skips unless a complete snapshot is present (the cached
/// `ltx_2_3_base_*` dirs predate the engine's vocoder/vae_encoder layout).
#[cfg(target_os = "macos")]
#[ignore = "loads the real LTX-2.3 weights + Gemma TE; needs a snapshot complete for the current engine"]
#[test]
fn ltx_real_weights_with_audio() {
    let Some(model_dir) = ltx_complete_dir() else {
        eprintln!("skipping ltx_real_weights_with_audio: no complete LTX snapshot found");
        return;
    };
    // The bundle ships gemma beside the q4/q8 dir; thread it onto the LoadSpec (matches the worker
    // path, sc-8827) so the smoke needs no separate mlx-community/gemma snapshot in the HF cache.
    let text_encoder_dir = resolve_bundled_ltx_gemma_dir(&model_dir);
    let input = VideoGenInput {
        sampler: None,
        scheduler: None,
        engine_id: "ltx_2_3",
        model_dir,
        prompt: "a calm ocean wave at sunset, gentle surf".to_owned(),
        width: 256,
        height: 256,
        frames: 9,
        fps: 24,
        seed: 7,
        text_encoder_dir,
        ..VideoGenInput::default()
    };
    let cancel = CancelFlag::new();
    let mut steps = 0u32;
    let mut on_progress = |progress: Progress| {
        if let Progress::Step { .. } = progress {
            steps += 1;
        }
    };
    let decoded =
        run_video_generation(input, &cancel, &mut on_progress).expect("LTX A/V generation");
    assert_eq!(decoded.frames.len(), 9, "9 frames (1 + 8·1)");
    let audio = decoded
        .audio
        .expect("LTX produces a synchronized audio track");
    assert!(audio.sample_rate >= 1 && !audio.samples.is_empty());
    assert!(steps > 0, "denoise progress streamed");
    assert!(decoded
        .frames
        .iter()
        .all(|f| f.pixels.len() == (f.width * f.height * 3) as usize));
}

/// Full encode → mp4 + poster, exercised against a real ffmpeg. Skips when no
/// ffmpeg is reachable (SCENEWORKS_FFMPEG or `ffmpeg` on PATH) so it never fails a
/// host without the binary; CI with ffmpeg runs it for real.
#[tokio::test]
async fn encode_stub_to_mp4_with_audio_and_poster() {
    if !ffmpeg_reachable() {
        eprintln!("skipping encode_stub_to_mp4_with_audio_and_poster: ffmpeg not found");
        return;
    }
    let request = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "fox",
        "duration": 1.0, "fps": 9, "width": 128, "height": 128
    }));
    let decoded = generate_stub_video(&request, 11);
    assert!(decoded.audio.is_some());
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_vid_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let media_path = dir.join("clip.mp4");
    encode_media(&media_path, decoded, None, None)
        .await
        .unwrap();
    assert!(media_path.exists(), "mp4 must be written");
    assert!(media_path.metadata().unwrap().len() > 0);
    assert!(
        media_path.with_extension("poster.jpg").exists(),
        "poster must be extracted"
    );
    // Intermediates are cleaned up.
    assert!(!media_path.with_extension("frames").exists());
    assert!(!media_path.with_extension("enc.mp4").exists());
    assert!(!media_path.with_extension("audio.wav").exists());
}

/// **The AV mux policy at the container (sc-19425).** The mux step bounds the file at the PICTURE's
/// length and never lets the soundtrack decide it.
///
/// `-shortest` is the thing this must not be. When the soundtrack is even marginally shorter it wins
/// and pays for winning in discarded video frames — measured at 5 of MiniMax-H3's 14 legal frame
/// counts, up to 3 frames lost for a 10 µs deficit, with the container still advertising the audio's
/// duration. See [`audio_mux_args`] for the full table.
///
/// Pure arg-shape, so it runs on every host including those with no ffmpeg; the behaviour it stands
/// for is measured by `the_audio_mux_keeps_every_frame_at_every_minimax_h3_duration` below.
#[test]
fn the_audio_mux_bounds_the_clip_at_the_picture_not_the_soundtrack() {
    let args = audio_mux_args(
        Path::new("/tmp/e.mp4"),
        Path::new("/tmp/a.wav"),
        Path::new("/tmp/m.mp4"),
        124,
        24,
    );
    assert!(
        !args.iter().any(|a| a == "-shortest"),
        "`-shortest` lets the soundtrack shorten the picture: {args:?}"
    );
    let t = args
        .iter()
        .position(|a| a == "-t")
        .expect("the mux must bound the output explicitly");
    // 124 / 24 = 5.1666666…, rounded to the microsecond. Asserted as the literal string because the
    // value ffmpeg is handed is what decides whether the last frame survives; restating it as
    // `format!("{:.6}", 124.0 / 24.0)` would only repeat the implementation.
    assert_eq!(args[t + 1], "5.166667");
    assert!(args.iter().any(|a| a == "-map_metadata"), "sc-15956 tag");

    // INPUT IDENTITY (sc-19549, same gap as the SeedVR2 sibling below). `-map_metadata 0` names its
    // input by INDEX, so "the sc-15956 tag comes from the VIDEO, never from the WAV" holds only
    // while the encoded picture is the FIRST `-i`. Swapping the two leaves the assertion above
    // green — `-map_metadata 0` is still present — while the tag is taken off the WAV instead, and
    // the unmapped default stream selection changes under it. Pinned here because this half runs on
    // every host and the measured half skips wherever ffmpeg is absent.
    let inputs: Vec<&str> = args
        .iter()
        .enumerate()
        .filter(|(index, arg)| arg.as_str() == "-i" && index + 1 < args.len())
        .map(|(index, _)| args[index + 1].as_str())
        .collect();
    assert_eq!(
        inputs,
        ["/tmp/e.mp4", "/tmp/a.wav"],
        "input 0 must be the encoded picture and input 1 the soundtrack: {args:?}"
    );

    // Every legal MiniMax-H3 duration bounds at its own frame count. The NINE inexact rungs are
    // where that has content: at those the soundtrack's own grid length
    // (`round(frames / 24 · 40) · 800 / 32000`) is ±8.33 ms away, so a bound taken off the audio
    // would land measurably elsewhere. Counted, so this loop cannot quietly become the five
    // exactly-aligned rungs where every candidate policy agrees.
    let mut inexact = 0;
    for &frames in &sceneworks_core::video_request::MINIMAX_H3_LEGAL_FRAME_COUNTS {
        let args = audio_mux_args(
            Path::new("e"),
            Path::new("a"),
            Path::new("m"),
            frames as usize,
            sceneworks_core::video_request::MINIMAX_H3_FPS,
        );
        let bound: f64 = args[args.iter().position(|a| a == "-t").unwrap() + 1]
            .parse()
            .expect("a decimal seconds bound");
        let picture = f64::from(frames) / f64::from(sceneworks_core::video_request::MINIMAX_H3_FPS);
        assert!(
            (bound - picture).abs() < 1e-6,
            "{frames}: bounded at {bound} s, picture is {picture} s"
        );
        // ...and the bound cannot cut the final frame, whose pts is a whole interval earlier.
        assert!(
            bound > f64::from(frames - 1) / 24.0,
            "{frames}: the bound must sit past the last frame's presentation time"
        );
        // What a soundtrack-derived bound would have been: the audio latent grid's own length.
        let soundtrack = (f64::from(frames) / 24.0 * 40.0).round() * 800.0 / 32_000.0;
        if (soundtrack - picture).abs() > 1e-9 {
            inexact += 1;
            assert!(
                (bound - soundtrack).abs() > 8.0e-3,
                "{frames}: the bound {bound} s is the soundtrack's {soundtrack} s, not the \
                 picture's {picture} s"
            );
        }
    }
    assert_eq!(
        inexact, 15,
        "fifteen of the twenty-two rungs must distinguish the two candidate bounds"
    );

    // Degenerate fps mirrors `encode_inner`'s own `.max(1)` clamp rather than dividing by zero.
    let zero = audio_mux_args(Path::new("e"), Path::new("a"), Path::new("m"), 9, 0);
    assert_eq!(
        zero[zero.iter().position(|a| a == "-t").unwrap() + 1],
        "9.000000"
    );
}

/// The measured half of the guard above: run the real two-step encode at **all twenty-two** MiniMax-H3
/// legal frame counts with a soundtrack fitted to the picture, and decode the resulting mp4 back.
/// Every frame must survive.
///
/// Two axes, and they fail independently. **Completeness:** every frame the engine produced is in
/// the file. **Truthfulness (AC2):** the container advertises the duration of the picture it holds
/// — see [`assert_duration_matches_picture`]. Under `-shortest` both go red, at 124, 175, 226, 277
/// and 328: the five counts whose fitted track rounds a third of a sample SHORT. Sampling only
/// 141/192/243/294/345 (the exactly-aligned five) would pass for either policy, which is why the
/// loop is the whole lattice.
///
/// 64x64 keeps the lattice sweep cheap; the policy is about timestamps, not pixels. Skips when no
/// ffmpeg is reachable, like the sibling encode tests.
#[tokio::test]
async fn the_audio_mux_keeps_every_frame_at_every_minimax_h3_duration() {
    if !ffmpeg_reachable() {
        eprintln!(
            "skipping the_audio_mux_keeps_every_frame_at_every_minimax_h3_duration: no ffmpeg"
        );
        return;
    }
    let fps = sceneworks_core::video_request::MINIMAX_H3_FPS;
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_mux_av_")
        .tempdir()
        .expect("temp dir");
    let mut checked = 0;
    for &frames in &sceneworks_core::video_request::MINIMAX_H3_LEGAL_FRAME_COUNTS {
        let count = frames as usize;
        // MiniMax-H3's delivered soundtrack: 32 kHz stereo, `round(frames / fps · 32000)` samples
        // per channel — the engine's `fit_audio_to_video` target, NOT the audio grid's
        // `round(frames / fps · 40) · 800`.
        let per_channel = (f64::from(frames) / f64::from(fps) * 32_000.0).round() as usize;
        let decoded = DecodedVideo {
            frames: (0..count)
                .map(|i| RgbFrame {
                    width: 64,
                    height: 64,
                    pixels: vec![(i % 251) as u8; 64 * 64 * 3],
                })
                .collect(),
            fps,
            audio: Some(AudioTrack {
                samples: vec![0.05; per_channel * 2],
                sample_rate: 32_000,
                channels: 2,
            }),
            adapter_apply_reports: Vec::new(),
            veda_execution: None,
            execution_report: None,
        };
        let media_path = dir_guard.path().join(format!("clip_{frames}.mp4"));
        encode_media(&media_path, decoded, None, None)
            .await
            .expect("encode + mux");
        let held = probe_frame_count(&media_path).expect("a decodable frame count");
        // The container must advertise the duration it ACTUALLY holds. Measured against the frame
        // count the file carries rather than the count we asked for, because that is what
        // "truthful" means and it is what gives this assertion reach independent of the count
        // check below. MEASURED: reverting to `-shortest` leaves the container still advertising
        // the nominal 5.170 s at 124 while the file holds 122 frames (5.083 s) — so the same bound
        // written against `count` is GREEN under that mutation at all supported rungs and guards
        // nothing. This form is red at every trimming count.
        assert_duration_matches_picture(&media_path, held, fps);
        assert_eq!(
            held, count,
            "{frames} frames: the muxed mp4 must hold every frame the engine produced"
        );
        checked += 1;
    }
    assert_eq!(
        checked, 22,
        "all twenty-two lattice rungs must be exercised"
    );

    // The other direction, which is what `-shortest` was there for and why "just delete the flag"
    // is not the fix: a soundtrack twice the picture's length must not extend the container.
    // Unbounded, this same command produces a 10.33 s file around 5.17 s of picture.
    let frames = 124usize;
    let decoded = DecodedVideo {
        frames: (0..frames)
            .map(|i| RgbFrame {
                width: 64,
                height: 64,
                pixels: vec![(i % 251) as u8; 64 * 64 * 3],
            })
            .collect(),
        fps,
        audio: Some(AudioTrack {
            samples: vec![
                0.05;
                2 * (frames as f64 / f64::from(fps) * 32_000.0).round() as usize * 2
            ],
            sample_rate: 32_000,
            channels: 2,
        }),
        adapter_apply_reports: Vec::new(),
        veda_execution: None,
        execution_report: None,
    };
    let media_path = dir_guard.path().join("long_audio.mp4");
    encode_media(&media_path, decoded, None, None)
        .await
        .expect("encode + mux");
    // The same bound as the loop, not a loose `< 6.0`: 0.83 s of slop around a 5.1667 s picture
    // would have passed a container advertising anything from the picture's length to sixteen
    // extra frames of it. Unbounded, this command produces 10.33 s here.
    let held = probe_frame_count(&media_path).expect("a decodable frame count");
    assert_duration_matches_picture(&media_path, held, fps);
    assert_eq!(held, frames);
}

/// The container's advertised duration must be the duration of the picture it actually holds
/// (sc-19425 AC2) — a player reading `mvhd` and a decoder counting frames must agree.
///
/// The tolerance is 20 ms, which sits between two measured quantities. Below it: ffmpeg prints
/// `Duration:` to centiseconds, so the read itself carries ±5 ms, and across all twenty-two lattice
/// rungs the residual is exactly that ±5 ms and never more. Above it: one frame at 24 fps is
/// 41.7 ms, so 20 ms is under HALF a frame interval and a container off by even a single frame
/// cannot pass (measured: 45 ms at the one-frame rungs, 87–123 ms at the two- and three-frame ones).
fn assert_duration_matches_picture(path: &Path, held_frames: usize, fps: u32) {
    let advertised = probe_duration_seconds(path).expect("a container duration");
    let picture = held_frames as f64 / f64::from(fps.max(1));
    assert!(
        (advertised - picture).abs() < 0.02,
        "the container advertises {advertised} s for the {held_frames} frames it holds \
         ({picture} s of picture)"
    );
}

/// The container's own advertised `Duration:` — the number a player shows, read off the same
/// ffmpeg probe.
fn probe_duration_seconds(path: &Path) -> Option<f64> {
    let stderr = probe_stderr(path)?;
    let rest = stderr.split("Duration: ").nth(1)?;
    let hms = rest.split(',').next()?;
    let mut parts = hms.split(':');
    let h: f64 = parts.next()?.trim().parse().ok()?;
    let m: f64 = parts.next()?.parse().ok()?;
    let s: f64 = parts.next()?.parse().ok()?;
    Some(h * 3600.0 + m * 60.0 + s)
}

/// Decode `path` and return the frame count ffmpeg counts, the same `-f null -` probe
/// `media_jobs::probe_source_frame_count` uses (no `ffprobe`: the desktop bundle ships none).
fn probe_frame_count(path: &Path) -> Option<usize> {
    let stderr = probe_stderr(path)?;
    stderr
        .rsplit("frame=")
        .next()
        .and_then(|tail| tail.split_whitespace().next())
        .and_then(|n| n.parse().ok())
}

/// One decoding `-f null -` pass over `path`, returning ffmpeg's stderr. Shared by the two probes
/// above so they read the same run's report rather than two.
///
/// The pass DECODES rather than stream-copying, and that is load-bearing rather than incidental.
/// MEASURED on ffmpeg 6.1.1-3ubuntu5 (what `apt-get install ffmpeg` puts on `ubuntu-latest`, the
/// runner this lane's `checks` job uses): under `-c copy` that build emits no `frame=` token at
/// all — its stats line is `size=N/A time=00:00:01.87 bitrate=N/A speed=1.28e+03x` — so
/// [`probe_frame_count`] parsed `None` and both measured mux tests died on their `expect`. Decoding
/// restores the counter (`frame=   48`) there. ffmpeg 9.0.1 prints `frame=` either way, which is
/// why this went unnoticed against the bundled 7.1 the sibling doc comments were measured on; the
/// decoding form is the one that agrees across both.
///
/// Decoding also makes the count VFR-honest rather than a container claim — MEASURED on 6.1.1, the
/// variable-rate fixture below reports `frame=   32` real frames.
fn probe_stderr(path: &Path) -> Option<String> {
    let program = std::env::var("SCENEWORKS_FFMPEG")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .unwrap_or_else(|| "ffmpeg".to_owned());
    let out = std::process::Command::new(program)
        .args([
            "-hide_banner",
            "-nostdin",
            "-i",
            &path.display().to_string(),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ])
        .output()
        .ok()?;
    Some(String::from_utf8_lossy(&out.stderr).into_owned())
}

/// **The SeedVR2 upscale mux obeys the same AV policy as the generation mux (sc-19549).** sc-19425
/// removed `-shortest` from the generation mux and left this one behind, on a SHIPPED path where the
/// soundtrack being handed authority over the picture is the user's own source audio and the picture
/// it truncates is the user's own upscaled footage.
///
/// Pure arg-shape, so it runs on every host including those with no ffmpeg; the behaviour it stands
/// for is measured by
/// [`the_seedvr2_upscale_mux_keeps_every_frame_for_short_long_vfr_and_absent_source_audio`].
#[test]
fn the_seedvr2_upscale_mux_bounds_the_clip_at_the_picture_not_the_source_audio() {
    let args = seedvr2_audio_mux_args(
        Path::new("/tmp/upscaled.mp4"),
        Path::new("/tmp/source.mp4"),
        Path::new("/tmp/mux.mp4"),
        48,
        &Seedvr2SourceTiming::from_fps(24),
    );
    assert!(
        !args.iter().any(|a| a == "-shortest"),
        "`-shortest` lets the user's own soundtrack shorten their own picture: {args:?}"
    );
    let t = args
        .iter()
        .position(|a| a == "-t")
        .expect("the upscale mux must bound the output explicitly");
    // 48 / 24 = 2 s exactly. Asserted as the literal string because the value ffmpeg is handed is
    // what decides whether the tail frames survive.
    assert_eq!(args[t + 1], "2.000000");
    // …and it must be an OUTPUT option. `-t` written after the output path is a different (and
    // inert) command; the bound has to sit before the file it bounds.
    assert!(
        t + 1 < args.len() - 1,
        "the bound must precede the output path: {args:?}"
    );

    // ONE policy, not two spellings of it: the bound this path emits is byte-identical to the one
    // the generation mux emits for the same picture. The inexact rungs are the ones with content —
    // at 124/24 the two would diverge in the sixth decimal if either recomputed it its own way.
    for (frames, fps) in [(48usize, 24u32), (124, 24), (345, 24), (151, 30), (9, 0)] {
        let upscale = seedvr2_audio_mux_args(
            Path::new("u"),
            Path::new("s"),
            Path::new("o"),
            frames,
            &Seedvr2SourceTiming::from_fps(fps),
        );
        let generation =
            audio_mux_args(Path::new("e"), Path::new("a"), Path::new("m"), frames, fps);
        let upscale_bound = &upscale[upscale.iter().position(|a| a == "-t").unwrap() + 1];
        let generation_bound = &generation[generation.iter().position(|a| a == "-t").unwrap() + 1];
        assert_eq!(
            upscale_bound, generation_bound,
            "{frames}@{fps}: the two mux paths must bound at the same number"
        );
    }

    // Degenerate fps mirrors `encode_inner`'s own `.max(1)` clamp rather than dividing by zero.
    let zero = seedvr2_audio_mux_args(
        Path::new("u"),
        Path::new("s"),
        Path::new("o"),
        9,
        &Seedvr2SourceTiming::from_fps(0),
    );
    assert_eq!(
        zero[zero.iter().position(|a| a == "-t").unwrap() + 1],
        "9.000000"
    );

    // INPUT IDENTITY, which every other claim here rests on and which nothing else here pins.
    // `-map 0:v:0`, `-map 1:a:0?` and `-map_metadata 0` all name inputs by INDEX, so the bound
    // being "read off the picture" is true only while the picture is the FIRST `-i` and the user's
    // source is the SECOND. Swapping the two leaves every assertion above and below GREEN — the
    // flag multiset is byte-identical — while ffmpeg maps the SOURCE's video, the PICTURE's audio,
    // and takes the sc-15956 workflow tag off the user's own container. MEASURED with the bundled
    // ffmpeg 7.1 on the exact fixture the sibling measured test builds: the swapped vector yields
    // **50 frames at an advertised 2.08 s** where the correct one yields 48 at 2.00 s. Only a
    // decoded frame count sees that, and that half skips wherever ffmpeg is absent — so input order
    // is pinned HERE too, on the half that runs everywhere.
    let inputs: Vec<&str> = args
        .iter()
        .enumerate()
        .filter(|(index, arg)| arg.as_str() == "-i" && index + 1 < args.len())
        .map(|(index, _)| args[index + 1].as_str())
        .collect();
    assert_eq!(
        inputs,
        ["/tmp/upscaled.mp4", "/tmp/source.mp4"],
        "input 0 must be the upscaled picture and input 1 the user's source clip: {args:?}"
    );

    // The rest of the vector this story must not disturb: audio stays OPTIONAL (a silent source is
    // not an error), the picture stays a straight copy, and the sc-15956 workflow tag keeps coming
    // from input 0 rather than from the user's source container.
    assert!(
        args.windows(2)
            .any(|w| w == ["-map".to_owned(), "1:a:0?".to_owned()]),
        "source audio must stay optional: {args:?}"
    );
    assert!(
        args.windows(2)
            .any(|w| w == ["-c:v".to_owned(), "copy".to_owned()]),
        "the upscaled picture must not be re-encoded: {args:?}"
    );
    assert!(
        args.windows(2)
            .any(|w| w == ["-map_metadata".to_owned(), "0".to_owned()]),
        "sc-15956 tag must come from the upscaled video, not the source: {args:?}"
    );
    assert!(
        args.windows(2)
            .any(|w| w == ["-movflags".to_owned(), "+faststart".to_owned()]),
        "faststart must survive the mux: {args:?}"
    );
}

/// The measured half of the guard above: run the REAL mux command over a real 48-frame picture and
/// four real source clips, and decode the results back. Every frame must survive, and the container
/// must advertise the duration it actually holds.
///
/// **Why 48 frames at 24 fps.** The defect has to be EXPRESSIBLE at the count chosen. MEASURED with
/// the bundled ffmpeg 7.1 on this exact vector: a 2.000000 s picture against 1.99 s of source audio
/// keeps all 48 frames even under `-shortest` — AAC pads out to a whole 1024-sample frame, so a
/// deficit under ~21 ms is invisible and a probe built on one is inert while reporting green. At
/// 1.5 s of audio the same command keeps **33 of 48** and advertises 1.51 s for the 1.375 s of
/// picture it holds. The margin is what makes the defect reach the file, not the frame count on its
/// own.
///
/// **Two axes, and they fail independently.** *Completeness* — every upscaled frame is in the file —
/// is what `-shortest` breaks (short-audio case). *Truthfulness* — the container advertises the
/// picture it holds — is what dropping the flag outright breaks (long-audio case: MEASURED 4.01 s of
/// container around 2.00 s of picture, with all 48 frames present, so the count check alone is GREEN
/// there). Neither assertion subsumes the other and both are needed.
///
/// 64x64 keeps four mux passes cheap; the policy is about timestamps, not pixels. Skips when no
/// ffmpeg is reachable, like the sibling encode tests.
#[tokio::test]
async fn the_seedvr2_upscale_mux_keeps_every_frame_for_short_long_vfr_and_absent_source_audio() {
    if !ffmpeg_reachable() {
        eprintln!(
            "skipping the_seedvr2_upscale_mux_keeps_every_frame_for_short_long_vfr_and_absent_source_audio: no ffmpeg"
        );
        return;
    }
    let fps = 24u32;
    let frames = 48usize;
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_seedvr2_mux_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();

    // Stand-in for what `encode_seedvr2_stream` writes: exactly `frames` pictures on a constant
    // `-r fps` timebase, which is what that step produces by construction from the numbered PNG
    // sequence — the property the bound is read off.
    let upscaled = dir.join("upscaled.mp4");
    run_ffmpeg(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=24",
            "-frames:v",
            "48",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "24",
        ]
        .iter()
        .map(|a| (*a).to_owned())
        .chain(std::iter::once(upscaled.display().to_string()))
        .collect(),
        None,
    )
    .await
    .expect("build the upscaled picture fixture");
    assert_eq!(
        probe_frame_count(&upscaled),
        Some(frames),
        "the picture fixture must itself hold every frame before anything is muxed onto it"
    );

    /// Build a source clip: `audio_secs` of a sine (or no audio track at all), over a video stream
    /// that is either 24 fps CFR or genuinely variable.
    async fn write_source_clip(path: &Path, audio_secs: Option<f64>, variable: bool) {
        let mut args: Vec<String> = vec![
            "ffmpeg",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-t",
            "3.0",
            "-i",
            "testsrc=size=64x64:rate=24",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        if let Some(secs) = audio_secs {
            args.extend(
                ["-f", "lavfi", "-t"]
                    .into_iter()
                    .map(str::to_owned)
                    .chain(std::iter::once(format!("{secs}")))
                    .chain(
                        [
                            "-i",
                            "sine=frequency=440:sample_rate=48000",
                            "-map",
                            "0:v",
                            "-map",
                            "1:a",
                        ]
                        .into_iter()
                        .map(str::to_owned),
                    ),
            );
        }
        if variable {
            // Keep an irregular subset of the source frames at their original presentation times.
            args.extend(
                [
                    "-vf",
                    "select='not(mod(n,3))+gt(mod(n,17),13)',setpts=PTS-STARTPTS",
                    "-fps_mode",
                    "vfr",
                ]
                .into_iter()
                .map(str::to_owned),
            );
        }
        args.extend(
            ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
                .into_iter()
                .map(str::to_owned),
        );
        if audio_secs.is_some() {
            args.extend(["-c:a", "aac"].into_iter().map(str::to_owned));
        }
        args.push(path.display().to_string());
        run_ffmpeg(args, None)
            .await
            .expect("build the source clip fixture");
    }

    // (label, audio seconds, variable frame rate). `None` audio is the `-map 1:a:0?` optionality
    // this story must not break while bounding the file.
    let cases: [(&str, Option<f64>, bool); 4] = [
        ("audio_shorter", Some(1.5), false),
        ("audio_longer", Some(4.0), false),
        ("audio_shorter_vfr", Some(1.5), true),
        ("audio_absent", None, false),
    ];
    let mut checked = 0;
    for (label, audio_secs, variable) in cases {
        let source = dir.join(format!("source_{label}.mp4"));
        write_source_clip(&source, audio_secs, variable).await;
        if variable {
            // The VFR fixture must genuinely disagree with the picture's timebase, or the case is
            // decoration. MEASURED: 32 frames advertised over 2.88 s — ~11 fps average against a
            // 24 tbr declaration — so a bound taken off input 1 in any form would land elsewhere.
            let source_frames = probe_frame_count(&source).expect("a decodable source frame count");
            let source_seconds = probe_duration_seconds(&source).expect("a source duration");
            assert!(
                (source_seconds - source_frames as f64 / f64::from(fps)).abs() > 0.5,
                "{label}: the source must not be 24 fps CFR ({source_frames} frames over \
                 {source_seconds} s)"
            );
            assert_ne!(
                source_frames, frames,
                "{label}: the source must not happen to hold the picture's frame count"
            );
        }

        let out = dir.join(format!("mux_{label}.mp4"));
        run_ffmpeg(
            seedvr2_audio_mux_args(
                &upscaled,
                &source,
                &out,
                frames,
                &Seedvr2SourceTiming::from_fps(fps),
            ),
            None,
        )
        .await
        .expect("the source-audio passthrough mux");

        let held = probe_frame_count(&out).expect("a decodable frame count");
        // Measured against what the file ACTUALLY holds rather than what we asked for, which is
        // what gives this assertion reach independent of the count check below: under `-shortest`
        // the short-audio case advertises 1.51 s for 33 frames (1.375 s), so the same assertion
        // written against `frames` would be green on the damaged file.
        assert_duration_matches_picture(&out, held, fps);
        assert_eq!(
            held, frames,
            "{label}: the muxed mp4 must hold every upscaled frame"
        );
        checked += 1;
    }
    assert_eq!(checked, 4, "all four source shapes must be exercised");
}

/// Probe `path` with the production SeedVR2 probe command and read back its frame count and timing.
async fn seedvr2_measure(path: &Path) -> (u64, Seedvr2SourceTiming) {
    let (probe, timing) = probe_seedvr2_with_context(seedvr2_source_probe_args(path), None)
        .await
        .expect("the production SeedVR2 streaming probe");
    (probe.frame_count, timing)
}

/// Run ffmpeg synchronously (the measurement helpers below read its stderr), honouring
/// `SCENEWORKS_FFMPEG` like the production runner.
fn ffmpeg_stderr(args: &[&str]) -> Option<String> {
    let program = std::env::var("SCENEWORKS_FFMPEG")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .unwrap_or_else(|| "ffmpeg".to_owned());
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    Some(String::from_utf8_lossy(&out.stderr).into_owned())
}

/// The length of ONE stream of `path` (`map` = `0:v:0` / `0:a:0`), not the container's: stream-copy
/// just that stream into its own file and read that file's `Duration:`. The container duration of a
/// muxed clip is the longest of its streams, so it cannot tell the picture's length from the sound's.
fn probe_stream_seconds(path: &Path, map: &str, scratch: &Path) -> Option<f64> {
    let single = scratch.join(format!(
        "stream_{}_{}.mp4",
        map.replace(':', "_"),
        path.file_stem()?.to_string_lossy()
    ));
    ffmpeg_stderr(&[
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        &path.display().to_string(),
        "-map",
        map,
        "-c",
        "copy",
        &single.display().to_string(),
    ])?;
    probe_duration_seconds(&single)
}

/// The H.264 level a clip was encoded at: `AVCLevelIndication`, the fourth byte of the `avcC`
/// record (version, profile, compatibility, level).
fn avc_level(path: &Path) -> Option<u8> {
    let bytes = std::fs::read(path).ok()?;
    let at = bytes.windows(4).position(|w| w == b"avcC")?;
    bytes.get(at + 4 + 3).copied()
}

/// When `path`'s audio first stops being silent: the first `silence_end` silencedetect reports.
fn first_sound_seconds(path: &Path) -> Option<f64> {
    let stderr = ffmpeg_stderr(&[
        "-hide_banner",
        "-nostdin",
        "-i",
        &path.display().to_string(),
        "-map",
        "0:a:0",
        "-af",
        "silencedetect=noise=-30dB:d=0.05",
        "-f",
        "null",
        "-",
    ])?;
    stderr
        .split("silence_end: ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// Run the production SeedVR2 timing path over a real `source` clip with the engine replaced by an
/// identity "upscale": the probe command, the decode command, the renumbering the stream does (the
/// decode writes `in_%05d.png` from 1, the engine side writes `frame_%05d.png` from 0),
/// `encode_seedvr2_stream`, and the source-audio mux. Returns the source's measured timing, its frame
/// count and the muxed output; the frames stay in `dir/frames`.
async fn seedvr2_identity_round_trip(
    dir: &Path,
    source: &Path,
) -> (Seedvr2SourceTiming, usize, PathBuf) {
    let (frame_count, timing) = seedvr2_measure(source).await;
    let count = frame_count as usize;
    let decoded = dir.join("decoded");
    let frames = dir.join("frames");
    std::fs::create_dir_all(&decoded).expect("decode dir");
    std::fs::create_dir_all(&frames).expect("frames dir");
    run_ffmpeg(seedvr2_source_decode_args(source, &decoded), None)
        .await
        .expect("the SeedVR2 decode command");
    for index in 0..count {
        std::fs::rename(
            decoded.join(format!("in_{:05}.png", index + 1)),
            frames.join(format!("frame_{index:05}.png")),
        )
        .expect("the decode writes exactly the probed frames");
    }
    assert!(
        !decoded.join(format!("in_{:05}.png", count + 1)).exists(),
        "the decode must not write more frames than the probe counted"
    );
    let upscaled = dir.join("upscaled.mp4");
    encode_seedvr2_stream(&upscaled, &frames, count, &timing.frames, None, None)
        .await
        .expect("encode_seedvr2_stream");
    let out = dir.join("out.mp4");
    run_ffmpeg(
        seedvr2_audio_mux_args(&upscaled, source, &out, count, &timing),
        None,
    )
    .await
    .expect("the source-audio mux");
    (timing, count, out)
}

/// **sc-24391 AC1/AC2, measured.** An imported clip (no sidecar `fps` exists for one) upscales at its
/// own exact rate with its own soundtrack still in sync. Before the fix every case here encoded at a
/// 24 fps fallback: the 29.97 clip came out 25% longer than its audio (MEASURED on the identical
/// command chain: 299 frames, 12.46 s of picture against 10 s of sound).
///
/// The output is re-measured with the same probe, so `Constant { 30000, 1001 }` back means every
/// output frame sits on the exact NTSC grid, not on a rounded 30 (which drifts 0.1%). The lengths are
/// read per STREAM, so the picture is checked against the source and the sound against the picture.
#[tokio::test]
async fn seedvr2_upscale_keeps_an_imported_clips_exact_rate_and_audio_sync() {
    if !ffmpeg_reachable() {
        eprintln!(
            "skipping seedvr2_upscale_keeps_an_imported_clips_exact_rate_and_audio_sync: no ffmpeg"
        );
        return;
    }
    let frames = 48usize;
    for (rate, num, den) in [
        ("30000/1001", 30000u64, 1001u64),
        ("25", 25, 1),
        ("24", 24, 1),
    ] {
        let dir_guard = tempfile::Builder::new()
            .prefix("sw_seedvr2_timing_")
            .tempdir()
            .expect("temp dir");
        let dir = dir_guard.path();
        let picture = frames as f64 * den as f64 / num as f64;
        let one_frame = den as f64 / num as f64;
        let source = dir.join("source.mp4");
        run_ffmpeg(
            [
                "ffmpeg".to_owned(),
                "-nostdin".to_owned(),
                "-y".to_owned(),
                "-f".to_owned(),
                "lavfi".to_owned(),
                "-i".to_owned(),
                format!("testsrc=size=64x64:rate={rate}"),
                "-f".to_owned(),
                "lavfi".to_owned(),
                "-t".to_owned(),
                format!("{picture:.6}"),
                "-i".to_owned(),
                "sine=frequency=440:sample_rate=48000".to_owned(),
                "-map".to_owned(),
                "0:v".to_owned(),
                "-map".to_owned(),
                "1:a".to_owned(),
                "-frames:v".to_owned(),
                frames.to_string(),
                "-c:v".to_owned(),
                "libx264".to_owned(),
                "-pix_fmt".to_owned(),
                "yuv420p".to_owned(),
                "-c:a".to_owned(),
                "aac".to_owned(),
                source.display().to_string(),
            ]
            .into(),
            None,
        )
        .await
        .expect("build the source clip");

        let (timing, count, out) = seedvr2_identity_round_trip(dir, &source).await;
        assert_eq!(
            timing.frames,
            Seedvr2Timing::Constant { num, den },
            "{rate}: the source's own rate"
        );
        assert_eq!(count, frames, "{rate}: every source frame");

        let (out_frames, out_timing) = seedvr2_measure(&out).await;
        assert_eq!(out_frames, frames as u64, "{rate}: every frame survives");
        assert_eq!(
            out_timing.frames,
            Seedvr2Timing::Constant { num, den },
            "{rate}: the upscaled clip runs at the source's exact rate"
        );
        let video = probe_stream_seconds(&out, "0:v:0", dir).expect("the picture's length");
        assert!(
            (video - picture).abs() < one_frame,
            "{rate}: the upscaled picture is {video} s, the source picture {picture} s"
        );
        let audio = probe_stream_seconds(&out, "0:a:0", dir).expect("the source audio was muxed");
        assert!(
            (audio - video).abs() < one_frame,
            "{rate}: {audio} s of audio under {video} s of picture"
        );
    }
}

/// **sc-24391 AC3, measured.** A genuinely variable-rate source keeps every frame at its own
/// timestamp: the upscaled clip, re-measured, has exactly the source's per-frame offsets in the
/// source's own time base, its picture is as long as the source's picture (to within the final
/// frame, whose display duration is the one quantity a variable-rate stream does not pin down), and
/// x264 sizes its H.264 level for the clip's real mean rate rather than the time base (sc-24391
/// review: level 3.2 instead of 1.0 for these 64x64 frames, 6.2 instead of 4.0 at 1080p).
#[tokio::test]
async fn seedvr2_upscale_keeps_every_frame_of_a_variable_rate_clip_at_its_own_time() {
    if !ffmpeg_reachable() {
        eprintln!(
            "skipping seedvr2_upscale_keeps_every_frame_of_a_variable_rate_clip_at_its_own_time: no ffmpeg"
        );
        return;
    }
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_seedvr2_vfr_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let source = dir.join("source.mp4");
    // The sibling mux test's variable-rate recipe: an irregular subset of a 24 fps clip kept at its
    // original presentation times.
    run_ffmpeg(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-t",
            "3.0",
            "-i",
            "testsrc=size=64x64:rate=24",
            "-f",
            "lavfi",
            "-t",
            "3.0",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-vf",
            "select='not(mod(n,3))+gt(mod(n,17),13)',setpts=PTS-STARTPTS",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
        ]
        .iter()
        .map(|a| (*a).to_owned())
        .chain(std::iter::once(source.display().to_string()))
        .collect(),
        None,
    )
    .await
    .expect("build the variable-rate source clip");

    let (timing, count, out) = seedvr2_identity_round_trip(dir, &source).await;
    let Seedvr2Timing::Variable {
        timescale,
        offsets,
        last_duration,
    } = &timing.frames
    else {
        panic!("the fixture must be variable-rate, or this case proves nothing: {timing:?}");
    };
    assert_eq!(offsets.len(), count);

    let (out_frames, out_timing) = seedvr2_measure(&out).await;
    assert_eq!(out_frames, count as u64, "every frame survives");
    assert_eq!(
        out_timing.frames, timing.frames,
        "every upscaled frame sits at its source frame's exact time"
    );

    let source_video = probe_stream_seconds(&source, "0:v:0", dir).expect("the source picture");
    let video = probe_stream_seconds(&out, "0:v:0", dir).expect("the upscaled picture");
    let last_frame = *last_duration as f64 / *timescale as f64;
    assert!(
        (video - source_video).abs() < last_frame,
        "the upscaled picture is {video} s, the source picture {source_video} s"
    );

    // The level x264 picks for the same frames encoded constant-rate at the clip's own mean rate.
    let cfr = dir.join("cfr.mp4");
    encode_seedvr2_stream(
        &cfr,
        &dir.join("frames"),
        count,
        &Seedvr2Timing::from_fps(timing.frames.nominal_fps(count)),
        None,
        None,
    )
    .await
    .expect("a constant-rate encode of the same frames");
    let level = avc_level(&out).expect("an avcC record");
    assert_eq!(
        Some(level),
        avc_level(&cfr),
        "the variable-rate encode must be sized for the clip's mean rate, not its time base"
    );
}

/// **sc-24391 review, measured.** A source whose first video frame starts after its audio (a capture,
/// a trimmed export) keeps its sound on its pictures. The upscaled picture starts at 0, so the mux
/// enters the source's audio at the first frame's time; without that, everything heard here would
/// play half a second late against what is seen.
///
/// The fixture's tone starts at source t = 1.0 s and its first frame at 0.5 s, so in the output the
/// tone must start 0.5 s in, to within one frame.
#[tokio::test]
async fn seedvr2_upscale_keeps_audio_in_sync_when_the_first_frame_starts_late() {
    if !ffmpeg_reachable() {
        eprintln!(
            "skipping seedvr2_upscale_keeps_audio_in_sync_when_the_first_frame_starts_late: no ffmpeg"
        );
        return;
    }
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_seedvr2_start_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let source = dir.join("source.mp4");
    run_ffmpeg(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-t",
            "2.0",
            "-i",
            "testsrc=size=64x64:rate=24",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=exprs='if(gte(t,1),sin(2*PI*440*t),0)':s=48000:d=3",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-vf",
            "setpts=PTS+0.5/TB",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
        ]
        .iter()
        .map(|a| (*a).to_owned())
        .chain(std::iter::once(source.display().to_string()))
        .collect(),
        None,
    )
    .await
    .expect("build the late-start source clip");
    let source_tone = first_sound_seconds(&source).expect("the source's tone");
    assert!(
        (source_tone - 1.0).abs() < 1.0 / 24.0,
        "the fixture's tone must start at 1.0 s, found {source_tone}"
    );

    let (timing, _count, out) = seedvr2_identity_round_trip(dir, &source).await;
    assert!(
        (timing.start_micros as f64 / 1e6 - 0.5).abs() < 0.001,
        "the probe must see the first frame 0.5 s in: {timing:?}"
    );
    let tone = first_sound_seconds(&out).expect("the upscaled clip's tone");
    assert!(
        (tone - 0.5).abs() < 1.0 / 24.0,
        "the tone heard at source 1.0 s (0.5 s after the first frame) plays at {tone} s"
    );
}

/// **sc-24391 review, measured.** A source that changes resolution mid-stream (two MPEG-TS segments
/// joined byte for byte, 64x64 then 96x64) makes FFmpeg rebuild the probe's filter graph, which
/// restarts `showinfo`'s frame numbering. The probe must still read all twenty frames: the
/// pre-sc-24391 pipeline upscaled this file, and failing it now would be a regression.
#[tokio::test]
async fn seedvr2_probe_reads_a_source_that_changes_resolution_mid_stream() {
    if !ffmpeg_reachable() {
        eprintln!(
            "skipping seedvr2_probe_reads_a_source_that_changes_resolution_mid_stream: no ffmpeg"
        );
        return;
    }
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_seedvr2_reinit_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let mut joined = Vec::new();
    for (index, size) in ["64x64", "96x64"].into_iter().enumerate() {
        let segment = dir.join(format!("segment_{index}.ts"));
        run_ffmpeg(
            [
                "ffmpeg".to_owned(),
                "-nostdin".to_owned(),
                "-y".to_owned(),
                "-f".to_owned(),
                "lavfi".to_owned(),
                "-i".to_owned(),
                format!("testsrc=size={size}:rate=24"),
                "-frames:v".to_owned(),
                "10".to_owned(),
                "-output_ts_offset".to_owned(),
                format!("{}", index as f64 * 10.0 / 24.0),
                "-c:v".to_owned(),
                "libx264".to_owned(),
                "-pix_fmt".to_owned(),
                "yuv420p".to_owned(),
                segment.display().to_string(),
            ]
            .into(),
            None,
        )
        .await
        .expect("build a TS segment");
        joined.extend(std::fs::read(&segment).expect("read the segment"));
    }
    let source = dir.join("joined.ts");
    std::fs::write(&source, joined).expect("write the joined source");

    let stderr =
        crate::media_jobs::run_ffmpeg_capture_stderr(seedvr2_source_probe_args(&source), None)
            .await
            .expect("the SeedVR2 probe command");
    assert!(
        stderr.matches("config in time_base").count() >= 2,
        "the fixture must actually reconfigure the probe's filter graph, or this proves nothing"
    );
    let probe = parse_seedvr2_source_probe(&stderr).expect("a frame count and geometry");
    assert_eq!(probe.frame_count, 20);
    assert!(
        parse_seedvr2_source_timing(&stderr, probe.frame_count).is_some(),
        "the probe must read the timing across the reconfiguration"
    );
}

#[tokio::test]
async fn encode_media_rejects_malformed_raw_frame_before_starting_ffmpeg() {
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_vid_bad_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let media_path = dir.join("clip.mp4");
    let decoded = DecodedVideo {
        frames: vec![RgbFrame {
            width: 4,
            height: 4,
            pixels: vec![0; 4 * 4 * 3 - 1],
        }],
        fps: 24,
        audio: None,
        adapter_apply_reports: Vec::new(),
        veda_execution: None,
        execution_report: None,
    };

    let error = encode_media(&media_path, decoded, None, None)
        .await
        .expect_err("malformed RGB buffer must be rejected before FFmpeg");

    assert!(error.to_string().contains("frame buffer size mismatch"));
    assert!(!media_path.exists());
}

/// Is a real ffmpeg reachable — `SCENEWORKS_FFMPEG`, or `ffmpeg` on PATH?
///
/// **The soft skip is for developer hosts and must never stay soft on a lane that means to run
/// these tests (sc-19549).** A measured test that returns early prints one line and reports `ok` in
/// 0.03 s, which is indistinguishable from a real green at a glance — so a CI lane with no ffmpeg
/// silently guards nothing while looking exactly like a lane that guards everything. The convention
/// was inherited from sc-19425, whose `the_audio_mux_keeps_every_frame_at_every_minimax_h3_duration`
/// carried a doc comment asserting "CI with ffmpeg runs it for real" that nothing enforced: MEASURED
/// at the time of this change, no file under `.github/workflows/` installed ffmpeg or set
/// `SCENEWORKS_FFMPEG`, and the bundled binary is gitignored (`.gitignore`, `apps/desktop/ffmpeg/`),
/// so whether any of these tests ever ran rested entirely on the runner image.
///
/// The arg-shape halves do not substitute for the measured ones. MEASURED with the bundled ffmpeg
/// 7.1 on the fixture the sibling tests build: swapping the two `-i` inputs produces **50 frames at
/// an advertised 2.08 s** instead of 48 at 2.00 s, and every arg-shape assertion stays green across
/// that swap because the flag multiset is identical. Only a decoded frame count sees it.
///
/// So a lane that declares a real ffmpeg sets `SCENEWORKS_REQUIRE_FFMPEG=1` (`.github/workflows/
/// check.yml`, the `checks` job, which installs ffmpeg immediately before `npm run rust:check` —
/// the job whose `cargo test` covers `sceneworks-worker` as a workspace default member). With it
/// set, "no ffmpeg" is a FAILURE rather than a skip, so the install step being dropped, the binary
/// being renamed, or the variable going missing turns the lane red instead of quiet. Hosts that
/// never set it — a developer's laptop with no ffmpeg — skip exactly as before.
pub(crate) fn ffmpeg_reachable() -> bool {
    let reachable = if std::env::var("SCENEWORKS_FFMPEG")
        .ok()
        .is_some_and(|path| !path.trim().is_empty() && Path::new(&path).exists())
    {
        true
    } else {
        std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    };

    assert!(
        reachable || !ffmpeg_is_required(),
        "SCENEWORKS_REQUIRE_FFMPEG is set, so this lane declares a real ffmpeg, but neither \
         SCENEWORKS_FFMPEG nor `ffmpeg` on PATH resolves to one. The measured AV-mux tests would \
         otherwise have skipped and reported `ok` (sc-19549)."
    );
    reachable
}

/// Does this lane promise a real ffmpeg? Set (to anything but empty or `0`) by the CI lanes that
/// install one, which is what turns [`ffmpeg_reachable`]'s skip into a failure.
pub(crate) fn ffmpeg_is_required() -> bool {
    std::env::var("SCENEWORKS_REQUIRE_FFMPEG")
        .ok()
        .is_some_and(|flag| !matches!(flag.trim(), "" | "0"))
}

/// F-118: video upscale accepts only 2x and 4x. Any other factor is rejected with a clear error
/// rather than silently coerced to 2x (which produced a quietly-different output). Compiled on
/// both the macOS and candle lanes, matching the gate on [`resolve_video_upscale_factor`].
#[cfg(native_lane)]
#[test]
fn video_upscale_factor_accepts_2_and_4_rejects_others() {
    assert_eq!(resolve_video_upscale_factor(2).expect("2x"), 2);
    assert_eq!(resolve_video_upscale_factor(4).expect("4x"), 4);
    for bad in [0u8, 1, 3, 5, 8] {
        let err = resolve_video_upscale_factor(bad)
            .expect_err("unsupported factor must be rejected, not coerced");
        assert!(
            matches!(err, WorkerError::InvalidPayload(ref m) if m.contains("factor 2 or 4")),
            "factor {bad} should yield a clear InvalidPayload error, got {err:?}"
        );
    }
}

// Candle video lane labeling + engine-mapping unit tests (sc-5099). Windows/candle-gated; pure maps.
#[cfg(all(test, not(target_os = "macos"), feature = "backend-candle"))]
mod candle_video_label_tests {
    use super::*;

    #[test]
    fn candle_video_engine_ids_map_5b_ltx_and_14b() {
        assert_eq!(candle_video_engine_id("wan_2_2"), Some("wan2_2_ti2v_5b"));
        // The Wan2.2 14B dual-expert MoE pair (sc-5175): T2V (text→video) + I2V (image→video).
        assert_eq!(
            candle_video_engine_id("wan_2_2_t2v_14b"),
            Some("wan2_2_t2v_14b")
        );
        assert_eq!(
            candle_video_engine_id("wan_2_2_i2v_14b"),
            Some("wan2_2_i2v_14b")
        );
        // ltx maps to the candle distilled id, not the MLX `ltx_2_3`.
        assert_eq!(candle_video_engine_id("ltx_2_3"), Some("ltx_2_3_distilled"));
        // SVD maps to the candle `svd_xt` engine (sc-5493).
        assert_eq!(candle_video_engine_id("svd"), Some("svd_xt"));
        // sc-18902: exact-head Candle/CUDA acceptance rendered unresolved noise from Eros's
        // undistilled dense checkpoint. Until Candle has a complete validated distill recipe it
        // must not resolve an engine id or advertise this model.
        assert_eq!(candle_video_engine_id("ltx_2_3_eros"), None);
        assert!(!is_candle_video_engine("ltx_2_3_eros"));
        for model in [
            "wan_2_2",
            "wan_2_2_t2v_14b",
            "wan_2_2_i2v_14b",
            "ltx_2_3",
            "svd",
        ] {
            assert!(is_candle_video_engine(model), "{model}");
        }
    }

    #[test]
    fn candle_ltx_user_lora_resolves_and_reaches_the_load_spec() {
        let data_dir_guard = tempfile::Builder::new()
            .prefix("sw_candle_ltx_lora_")
            .tempdir()
            .expect("temp data dir");
        let data_dir = data_dir_guard.path();
        let lora_dir = data_dir.join("loras");
        std::fs::create_dir_all(&lora_dir).unwrap();
        let lora = lora_dir.join("style.safetensors");
        write_lora_fixture(&lora, None);
        let settings = Settings {
            data_dir: data_dir.to_path_buf(),
            ..crate::test_env::offline_settings()
        };
        let request = request(json!({
            "projectId": "p",
            "model": "ltx_2_3",
            "mode": "text_to_video",
            "prompt": "a fox",
            "loras": [{ "path": lora.to_string_lossy(), "weight": "0.55" }],
        }));

        let adapters = resolve_ltx_user_adapters(&settings, &request)
            .expect("Candle LTX user LoRA should resolve");
        assert_eq!(adapters.len(), 1);
        assert_eq!(adapters[0].path, lora);
        assert_eq!(adapters[0].kind, gen_core::AdapterKind::Lora);
        assert!((adapters[0].scale - 0.55).abs() < 1e-6);
        assert!(adapters[0].pass_scales.is_none());

        let input = VideoGenInput {
            engine_id: "ltx_2_3_distilled",
            adapters,
            ..VideoGenInput::default()
        };
        let spec = video_load_spec(&input);
        assert_eq!(spec.adapters.len(), 1);
        assert_eq!(spec.adapters[0].path, lora);
        assert!((spec.adapters[0].scale - 0.55).abs() < 1e-6);
    }

    #[test]
    fn candle_ltx_admission_uses_provider_footprint_and_adapter_bytes() {
        let root = tempfile::tempdir().unwrap();
        let tier = root.path().join("q4");
        let gemma = root.path().join("gemma");
        std::fs::create_dir_all(&tier).unwrap();
        std::fs::create_dir_all(&gemma).unwrap();
        // The footprint registry counts exact safetensors files. Sparse-set lengths keep the fixture
        // tiny while proving the live arithmetic across DiT/connector/encoder/decoder/Gemma.
        for (path, bytes) in [
            (tier.join("transformer.safetensors"), 1024),
            (tier.join("connector.safetensors"), 2048),
            (tier.join("vae_decoder.safetensors"), 4096),
            (tier.join("vae_encoder.safetensors"), 8192),
            (gemma.join("model.safetensors"), 16384),
        ] {
            let file = std::fs::File::create(path).unwrap();
            file.set_len(bytes).unwrap();
        }
        std::fs::write(
            tier.join("quantize_config.json"),
            r#"{"quantization":{"bits":4,"group_size":64}}"#,
        )
        .unwrap();
        let adapter = root.path().join("style.safetensors");
        let file = std::fs::File::create(&adapter).unwrap();
        file.set_len(32768).unwrap();

        let input = VideoGenInput {
            engine_id: "ltx_2_3_distilled",
            model_dir: tier,
            text_encoder_dir: Some(gemma),
            adapters: PreparedVideoAdapters {
                specs: vec![AdapterSpec::new(adapter, 1.0, gen_core::AdapterKind::Lora)],
                pins: BTreeMap::new(),
            },
            ..VideoGenInput::default()
        };
        assert_eq!(
            ltx_resident_weight_bytes(&input).unwrap(),
            1024 + 2048 + 4096 + 8192 + 16384 + 32768,
            "conditioned LTX must charge the provider-selected VAE encoder and additive adapter"
        );
    }

    #[test]
    fn candle_video_adapter_labels_are_per_family() {
        // Every wan engine (5B + 14B T2V/I2V) reports the shared `candle_wan` adapter.
        for engine_id in ["wan2_2_ti2v_5b", "wan2_2_t2v_14b", "wan2_2_i2v_14b"] {
            assert_eq!(
                candle_video_adapter_label(engine_id),
                "candle_wan",
                "{engine_id}"
            );
        }
        assert_eq!(
            candle_video_adapter_label("ltx_2_3_distilled"),
            "candle_ltx"
        );
        assert_eq!(candle_video_adapter_label("svd_xt"), "candle_svd");
        // Mochi (sc-11992) must have its OWN arm. The `_` fall-through is the Wan default, so a
        // missing arm silently stamps `candle_wan` onto a Mochi asset's sidecar + telemetry — wrong
        // provenance with no error anywhere.
        assert_eq!(candle_video_adapter_label("mochi_1"), "candle_mochi");
        assert_ne!(
            candle_video_adapter_label("mochi_1"),
            CANDLE_WAN_ADAPTER,
            "mochi_1 must not fall through to the Wan adapter label"
        );
    }

    /// **The candle-lane routing trap** (sc-11992). B1 declared Windows served
    /// (`VideoModelCaps::new("mochi_1", true, true, false, false)` ⇒ `candle_video_routed`), and A6
    /// validated the lane on Blackwell against the very same hosted tiers. If `candle_video_engine_id`
    /// does not resolve `mochi_1`, `is_candle_video_engine` is false, `resolve_candle_video_route`
    /// never reaches its generic arm, and the job lands on `CandleVideoRoute::Stub` — handing the user
    /// a PROCEDURAL FAKE VIDEO rather than an error. That is a silent wrong-output bug, so it is
    /// pinned here rather than left to the descriptor.
    #[test]
    fn candle_mochi_resolves_the_engine_and_never_falls_to_the_stub() {
        // ONE engine id on BOTH backends — no `_distilled`-style split (contrast ltx above).
        assert_eq!(candle_video_engine_id("mochi_1"), Some("mochi_1"));
        assert!(
            is_candle_video_engine("mochi_1"),
            "mochi_1 MUST be a candle video engine or Windows silently renders a procedural stub"
        );

        // The generic candle arm is reached for a t2v mochi job (the shape B1's router allows
        // through: text_to_video, no source asset, no LoRA).
        let settings = Settings {
            backend_candle_enabled: true,
            ..crate::test_env::offline_settings()
        };
        let payload = json!({
            "projectId": "p", "model": "mochi_1", "mode": "text_to_video", "prompt": "p"
        });
        let req = VideoRequest::from_payload(payload.as_object().expect("object"));
        assert_eq!(
            resolve_candle_video_route(&req, &settings)
                .expect("route resolution must not fail for this fixture"),
            CandleVideoRoute::CandleVideo,
            "a t2v mochi job must route to the candle video engine, NOT the stub"
        );
    }

    /// The candle default repo must be Mochi's own. No Mochi manifest entry carries a top-level
    /// `repo`, so `candle_video_repo` falls through to this default — and the `_` arm is Wan's, which
    /// would send the loader at a Wan diffusers snapshot.
    #[test]
    fn candle_mochi_default_repo_is_the_shared_mochi_turnkey() {
        assert_eq!(
            candle_video_default_repo("mochi_1"),
            "SceneWorks/mochi-1-mlx"
        );
        assert_ne!(
            candle_video_default_repo("mochi_1"),
            CANDLE_WAN_5B_REPO,
            "mochi_1 must not inherit Wan's default repo"
        );
        // ONE repo serves BOTH backends — the candle default IS the MLX repo (A6's `.scales`-detect
        // seam ingests the mlx-affine tiers 1:1; `SceneWorks/mochi-1-candle` was never published).
        assert_eq!(candle_video_default_repo("mochi_1"), MOCHI_REPO);

        // With no manifest `repo` (the shipped Mochi entry), the resolved repo is that default.
        let payload = json!({
            "projectId": "p", "model": "mochi_1", "mode": "text_to_video", "prompt": "p"
        });
        let req = VideoRequest::from_payload(payload.as_object().expect("object"));
        assert_eq!(candle_video_repo(&req, "mochi_1"), "SceneWorks/mochi-1-mlx");
    }

    #[test]
    fn candle_video_default_repos_are_per_engine() {
        assert_eq!(
            candle_video_default_repo("wan2_2_ti2v_5b"),
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
        );
        assert_eq!(
            candle_video_default_repo("wan2_2_t2v_14b"),
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
        );
        assert_eq!(
            candle_video_default_repo("wan2_2_i2v_14b"),
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
        );
        assert_eq!(
            candle_video_default_repo("ltx_2_3_distilled"),
            "SceneWorks/ltx-2.3-mlx"
        );
        // SVD-XT loads the stock diffusers img2vid-xt snapshot directly (sc-5493).
        assert_eq!(
            candle_video_default_repo("svd_xt"),
            "stabilityai/stable-video-diffusion-img2vid-xt"
        );
    }

    #[test]
    fn candle_ltx_source_resolver_prepares_exact_tiers_without_promoting_q8() {
        let temp = tempfile::tempdir().expect("tempdir");
        let snapshots = temp.path().join("snapshots");
        let current = snapshots.join(LTX_BUNDLE_REVISION);
        let q4 = current.join("q4");
        let q8 = current.join("q8");
        std::fs::create_dir_all(&q4).expect("q4");
        std::fs::create_dir_all(&q8).expect("q8");
        std::fs::write(q4.join("transformer.safetensors"), "x").expect("transformer");
        std::fs::write(q4.join("quantize_config.json"), "{}").expect("quant config");
        std::fs::write(q8.join("transformer.safetensors"), "x").expect("transformer");
        std::fs::write(q8.join("quantize_config.json"), "{}").expect("quant config");

        let q4_request = request(json!({
            "projectId": "p", "model": "ltx_2_3", "advanced": { "mlxQuantize": 4 }
        }));
        let q8_request = request(json!({
            "projectId": "p", "model": "ltx_2_3", "advanced": { "mlxQuantize": 8 }
        }));
        let default_request = request(json!({ "projectId": "p", "model": "ltx_2_3" }));

        let (resolved, quant) =
            candle_ltx_tier_subdir(&current, "ltx_2_3_distilled", "ltx_2_3", &q4_request)
                .expect("base LTX q4 tier");
        assert_eq!(resolved, q4);
        assert_eq!(
            quant, None,
            "the q4 files are already packed; the provider must not quantize them again"
        );

        // Drive the exact production hand-off into the provider. The resolver's marker is copied to
        // `VideoGenInput::quant`, then `video_load_spec` copies that field onto `LoadSpec::quantize`.
        // Pinning the final spec prevents a future tier-selection refactor from reintroducing Q4
        // on-the-fly quantization while a resolver-only assertion still passes.
        let input = VideoGenInput {
            engine_id: "ltx_2_3_distilled",
            model_dir: resolved,
            quant,
            ..VideoGenInput::default()
        };
        let spec = video_load_spec(&input);
        assert!(
            spec.quantize.is_none(),
            "production LTX provider spec must load the pre-packed q4 tier with quantize=None"
        );
        // This directly exercises reusable source plumbing below the product router. The core route
        // remains the authority that withholds q8 until terminal evidence advances its capability.
        let (resolved_q8, q8_quant) =
            candle_ltx_tier_subdir(&current, "ltx_2_3_distilled", "ltx_2_3", &q8_request)
                .expect("base LTX q8 tier");
        assert_eq!(resolved_q8, q8, "an explicit q8 request must select q8");
        assert!(
            q8_quant.is_none(),
            "the pre-packed q8 tier must not request a second load-time quantization"
        );
        assert_eq!(
            candle_ltx_tier_subdir(&current, "ltx_2_3_distilled", "ltx_2_3", &default_request,)
                .map(|(dir, _)| dir),
            Some(q4.clone()),
            "the no-override default remains q4"
        );
        // SW-7185: a bit count admission reads as q8 (`5..=8`) is bound to its canonical 8, so it
        // loads the q8 tier the portable binding froze rather than failing after admission.
        for admitted_q8 in [5, 7] {
            let request = request(json!({
                "projectId": "p", "model": "ltx_2_3", "advanced": { "mlxQuantize": admitted_q8 }
            }));
            assert_eq!(
                candle_ltx_tier_subdir(&current, "ltx_2_3_distilled", "ltx_2_3", &request)
                    .map(|(dir, _)| dir),
                Some(q8.clone()),
                "mlxQuantize {admitted_q8} is admitted q8"
            );
        }
        for invalid_tier in [
            json!(0),
            json!(9),
            json!("bf16"),
            json!("8.0"),
            Value::Null,
            json!(8.0),
            json!({ "bits": 8 }),
        ] {
            let value = json!({
                "projectId": "p", "model": "ltx_2_3",
                "advanced": { "mlxQuantize": invalid_tier.clone() }
            });
            let payload = value.as_object().unwrap();
            match VideoRequest::from_resolved(payload, payload) {
                Ok(invalid) => assert!(
                    candle_ltx_tier_subdir(&current, "ltx_2_3_distilled", "ltx_2_3", &invalid)
                        .is_none(),
                    "unsupported LTX Candle tier {invalid_tier} must fail closed"
                ),
                Err(_) => assert!(
                    invalid_tier.is_string()
                        || invalid_tier.is_object()
                        || invalid_tier == json!(8.0),
                    "integer and null tiers must reach the resolver: {invalid_tier}"
                ),
            }
        }
        assert!(
            candle_ltx_tier_subdir(&current, "ltx_2_3_distilled", "ltx_2_3_eros", &q4_request,)
                .is_none(),
            "Eros stays on its dense standalone checkpoint"
        );

        std::fs::remove_file(q8.join("quantize_config.json")).expect("tear q8 tier");
        assert!(
            candle_ltx_tier_subdir(&current, "ltx_2_3_distilled", "ltx_2_3", &q8_request,)
                .is_none(),
            "an explicit q8 request must never silently select q4"
        );
        std::fs::remove_file(q4.join("quantize_config.json")).expect("tear tier");
        assert!(
            candle_ltx_tier_subdir(&current, "ltx_2_3_distilled", "ltx_2_3", &q4_request,)
                .is_none(),
            "a partial q4 tier is never selected"
        );

        let split = tempfile::tempdir().expect("split cache");
        let snapshots = split.path().join("snapshots");
        let prior = snapshots.join(LTX_BUNDLE_PRE_BF16_REVISION);
        let current = snapshots.join(LTX_BUNDLE_REVISION);
        for (dir, tier) in [(&prior, "q4"), (&current, "q8")] {
            let tier_dir = dir.join(tier);
            std::fs::create_dir_all(&tier_dir).expect("tier dir");
            std::fs::write(tier_dir.join("transformer.safetensors"), "x").expect("transformer");
            std::fs::write(tier_dir.join("quantize_config.json"), "{}").expect("quant marker");
        }
        assert_eq!(
            candle_ltx_tier_subdir(&prior, "ltx_2_3_distilled", "ltx_2_3", &q8_request)
                .map(|(dir, _)| dir),
            Some(current.join("q8")),
            "an on-demand q8 tier in the current revision must beat q4 in the selected prior revision"
        );

        let unapproved = tempfile::tempdir().expect("unapproved cache");
        let unapproved_snapshots = unapproved.path().join("snapshots");
        let arbitrary = unapproved_snapshots.join("arbitrary-revision");
        for tier in ["q4", "q8"] {
            let tier_dir = arbitrary.join(tier);
            std::fs::create_dir_all(&tier_dir).expect("arbitrary tier dir");
            std::fs::write(tier_dir.join("transformer.safetensors"), "x")
                .expect("arbitrary transformer");
            std::fs::write(tier_dir.join("quantize_config.json"), "{}")
                .expect("arbitrary quant marker");
        }
        for request in [&q4_request, &q8_request, &default_request] {
            assert!(
                candle_ltx_tier_subdir(&arbitrary, "ltx_2_3_distilled", "ltx_2_3", request,)
                    .is_none(),
                "a complete tier selected from an unapproved revision must not satisfy Candle LTX"
            );
        }
    }

    #[test]
    fn candle_ltx25_resolver_uses_split_manifest_and_selects_every_exact_tier() {
        let root = tempfile::tempdir().expect("ltx25 bundle");
        for variant in ["distilled", "dev"] {
            for tier in ["q4", "q8", "bf16"] {
                let dir = root.path().join(variant).join(tier);
                std::fs::create_dir_all(&dir).expect("tier dir");
                for file in LTX25_TIER_REQUIRED_FILES {
                    std::fs::write(dir.join(file), "x").expect("2.5 tier component marker");
                }
            }
        }

        for (bits, tier, expected_quant) in [
            (4, "q4", Some(Quant::Q4)),
            (8, "q8", Some(Quant::Q8)),
            (0, "bf16", None),
            (-1, "bf16", None),
        ] {
            for variant in ["distilled", "dev"] {
                let request = request(json!({
                    "projectId": "p",
                    "model": "ltx_2_5",
                    "advanced": {
                        "mlxQuantize": bits,
                        "transformerVariant": variant,
                    }
                }));
                let (resolved, quant) =
                    candle_ltx_tier_subdir(root.path(), "ltx_2_5_distilled", "ltx_2_5", &request)
                        .expect("exact LTX-2.5 variant/tier");
                assert_eq!(resolved, root.path().join(variant).join(tier));
                assert_eq!(
                    quant, expected_quant,
                    "the selected split tier's physical numeric identity must reach LoadSpec"
                );
                let spec = video_load_spec(&VideoGenInput {
                    engine_id: "ltx_2_5_distilled",
                    model_dir: resolved,
                    quant,
                    ..VideoGenInput::default()
                });
                assert_eq!(
                    spec.quantize, expected_quant,
                    "the Candle provider rejects a LoadSpec whose selector disagrees with the physical tier"
                );
            }
        }

        let default = request(json!({ "projectId": "p", "model": "ltx_2_5" }));
        assert_eq!(
            candle_ltx_tier_subdir(root.path(), "ltx_2_5_distilled", "ltx_2_5", &default,),
            Some((root.path().join("distilled/q4"), Some(Quant::Q4))),
            "omitted selectors retain the distilled q4 default"
        );

        let q8 = request(json!({
            "projectId": "p",
            "model": "ltx_2_5",
            "advanced": { "mlxQuantize": 8 }
        }));
        assert_eq!(
            candle_ltx_tier_subdir(root.path(), "ltx_2_5_distilled", "ltx_2_5", &q8),
            Some((root.path().join("distilled/q8"), Some(Quant::Q8))),
            "q8 is a first-class candle tier: it resolves the distilled q8 split bundle and \
             carries its exact numeric identity"
        );

        // The ladder is still exactly q4/q8/bf16, and an off-ladder bit count never silently
        // downgrades to the default q4 tier: SW-7185 binds it to the tier admission froze
        // (`5..=8` ⇒ q8), so it loads that exact tier.
        let off_ladder = request(json!({
            "projectId": "p",
            "model": "ltx_2_5",
            "advanced": { "mlxQuantize": 6 }
        }));
        assert_eq!(
            candle_ltx_tier_subdir(root.path(), "ltx_2_5_distilled", "ltx_2_5", &off_ladder),
            Some((root.path().join("distilled/q8"), Some(Quant::Q8))),
            "mlxQuantize 6 is admitted q8 and must load q8, never the default q4"
        );

        std::fs::remove_file(root.path().join("dev/bf16/text_encoder.safetensors"))
            .expect("tear exact tier");
        let missing = request(json!({
            "projectId": "p",
            "model": "ltx_2_5",
            "advanced": { "mlxQuantize": 0, "transformerVariant": "dev" }
        }));
        assert!(
            candle_ltx_tier_subdir(root.path(), "ltx_2_5_distilled", "ltx_2_5", &missing,)
                .is_none(),
            "a dev bf16 tier missing its self-contained text encoder must not downgrade to another tier or variant"
        );
    }

    #[test]
    fn candle_ltx_q8_fetch_is_on_demand_and_never_required_when_complete() {
        fn block_on<F: std::future::Future>(future: F) -> F::Output {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime")
                .block_on(future)
        }

        let hub = tempfile::tempdir().expect("hub");
        let repo_cache = hub.path().join(format!(
            "models--{}",
            sceneworks_core::hf_home::safe_repo_dir_name(LTX_BUNDLE_REPO).expect("repo slug")
        ));
        let snapshots = repo_cache.join("snapshots");
        let current = snapshots.join(LTX_BUNDLE_REVISION);
        let prior = snapshots.join(LTX_BUNDLE_PRE_BF16_REVISION);
        for (snapshot, tier) in [(&current, "q4"), (&prior, "q8")] {
            let dir = snapshot.join(tier);
            std::fs::create_dir_all(&dir).expect("tier dir");
            std::fs::write(dir.join("transformer.safetensors"), "x").expect("transformer");
            std::fs::write(dir.join("quantize_config.json"), "{}").expect("quant marker");
        }
        std::fs::create_dir_all(repo_cache.join("refs")).expect("refs");
        std::fs::write(repo_cache.join("refs/main"), LTX_BUNDLE_REVISION).expect("refs/main");
        let data = tempfile::tempdir().expect("data");
        let settings = Settings {
            data_dir: data.path().to_path_buf(),
            ..offline_settings()
        };
        let api = ApiClient::new(&settings);
        let job: JobSnapshot = serde_json::from_value(json!({
            "id": "job-candle-ltx-q8", "type": "video_generate", "status": "running",
            "projectId": "p", "projectName": "P", "payload": { "model": "ltx_2_3" },
            "result": {}, "requestedGpu": "auto", "assignedGpu": null, "workerId": "test-worker",
            "progress": 0, "stage": "queued", "message": "", "error": null, "etaSeconds": null,
            "attempts": 1, "cancelRequested": false,
            "createdAt": "2026-08-13T00:00:00Z", "updatedAt": "2026-08-13T00:00:00Z"
        }))
        .expect("job snapshot");
        // The MLX bundle's cross-revision compatibility is exercised on an UNTWINNED entry (the
        // pre-SW-7285 shape: no Candle twin rows, packed rows on every OS). The shipped catalog now
        // routes off-Mac q8 to the Candle-native GGML twin, which
        // `candle_ltx_packed_tiers_bind_the_os_candle_twin_row` covers.
        let mut untwinned =
            sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap()
                ["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|entry| entry["id"] == "ltx_2_3")
                .unwrap()
                .clone();
        let downloads = untwinned["downloads"].as_array_mut().unwrap();
        downloads.retain(|row| row["repo"] != "SceneWorks/ltx-2.3-candle");
        for row in downloads.iter_mut() {
            if matches!(row["variant"].as_str(), Some("q4" | "q8")) {
                row["platforms"] = json!(["macos", "windows", "linux"]);
            }
        }
        let q8 = request(json!({
            "projectId": "p", "model": "ltx_2_3", "advanced": { "mlxQuantize": 8 },
            "modelManifestEntry": untwinned,
        }));

        let cached = temp_env_vars(
            &[
                ("HF_HUB_CACHE", hub.path().to_str().expect("utf-8 hub")),
                ("HUGGINGFACE_HUB_CACHE", ""),
                ("HF_HOME", ""),
            ],
            || block_on(ensure_candle_ltx_q8_present(&api, &settings, &job, &q8)),
        );
        assert!(
            cached.is_ok(),
            "q8 cached only in the approved parent revision must skip the offline network: {cached:?}"
        );

        std::fs::remove_file(prior.join("q8/quantize_config.json")).expect("tear q8");
        let arbitrary = snapshots.join("arbitrary-complete-revision").join("q8");
        std::fs::create_dir_all(&arbitrary).expect("arbitrary q8");
        std::fs::write(arbitrary.join("transformer.safetensors"), "x")
            .expect("arbitrary transformer");
        std::fs::write(arbitrary.join("quantize_config.json"), "{}")
            .expect("arbitrary quant marker");
        std::fs::write(repo_cache.join("refs/main"), "arbitrary-complete-revision")
            .expect("mutable refs/main");
        let missing = temp_env_vars(
            &[
                ("HF_HUB_CACHE", hub.path().to_str().expect("utf-8 hub")),
                ("HUGGINGFACE_HUB_CACHE", ""),
                ("HF_HOME", ""),
            ],
            || block_on(ensure_candle_ltx_q8_present(&api, &settings, &job, &q8)),
        );
        assert!(
            missing.is_err(),
            "an arbitrary refs/main q8 must not suppress the fixed-revision q8/* fetch or load q4"
        );

        let current_q8 = current.join("q8");
        std::fs::create_dir_all(&current_q8).expect("current q8");
        std::fs::write(current_q8.join("transformer.safetensors"), "x")
            .expect("current transformer");
        std::fs::write(current_q8.join("quantize_config.json"), "{}")
            .expect("current quant marker");
        let current_cached = temp_env_vars(
            &[
                ("HF_HUB_CACHE", hub.path().to_str().expect("utf-8 hub")),
                ("HUGGINGFACE_HUB_CACHE", ""),
                ("HF_HOME", ""),
            ],
            || block_on(ensure_candle_ltx_q8_present(&api, &settings, &job, &q8)),
        );
        assert!(
            current_cached.is_ok(),
            "q8 in the approved current revision must be accepted even when refs/main is arbitrary: \
             {current_cached:?}"
        );
    }

    #[test]
    fn candle_video_engine_ids_map_svd() {
        assert_eq!(candle_video_engine_id("svd"), Some("svd_xt"));
        assert!(is_candle_video_engine("svd"));
    }

    /// sc-14625: the complete default recipe proven on 32 GB must pass the real candle preflight and
    /// retain the routing/recipe provenance required by the story.
    #[test]
    fn candle_svd_default_profile_preserves_provenance_after_vram_preflight() {
        let request = request(json!({
            "projectId": "p",
            "model": "svd",
            "mode": "image_to_video",
            "width": 1024,
            "height": 576,
            "advanced": { "numFrames": 25, "decodeChunkSize": 8, "steps": 25 }
        }));
        let preflight = svd_vram_preflight(
            &request,
            "0",
            crate::vram_gate::apply_vram_cap(None, Some(32.0)),
        )
        .expect("the real-hardware-validated default profile is admitted");
        assert_eq!(preflight.frames, 25);
        assert_eq!(preflight.decode_chunk_size, 8);
        assert_eq!(preflight.steps, 25);
        assert_eq!(candle_video_engine_id(&request.model), Some("svd_xt"));
        assert_eq!(candle_video_adapter_label("svd_xt"), "candle_svd");

        let raw = svd_raw_settings(&request);
        assert_eq!(raw["model"], json!("svd"));
        assert_eq!(raw["numFrames"], json!(25));
        assert_eq!(raw["decodeChunkSize"], json!(8));
        assert_eq!(raw["steps"], json!(25));
        assert_eq!(raw["realModelInference"], json!(true));
    }

    /// The production-order pin remains discriminating after admitting the measured default: a recipe
    /// just beyond the measured boundary must still refuse before snapshot resolution, source-image
    /// IO, or the supplied loader.
    #[test]
    fn generate_candle_svd_refuses_an_unvalidated_32gb_recipe_before_loading() {
        let probe = ArmProbe::default();
        let request = request(json!({
            "projectId": "p",
            "model": "svd",
            "mode": "image_to_video",
            "quality": "fast",
            "width": 1024,
            "height": 576,
            "advanced": { "numFrames": 25, "decodeChunkSize": 9, "steps": 25 }
        }));
        let settings = offline_settings();
        let job = mochi_job_snapshot();
        let loader = probe.loader();
        let out = temp_env_var(crate::vram_gate::CUDA_VRAM_CAP_ENV, "32", || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("test runtime builds")
                .block_on(generate_candle_video_using(
                    &ApiClient::new(&settings),
                    &settings,
                    &job,
                    &request,
                    std::path::Path::new(""),
                    "candle",
                    loader,
                ))
        });

        let message = out
            .err()
            .expect("the over-limit SVD recipe must be rejected on a 32 GB card")
            .to_string();
        assert!(
            message.contains("rejected before model load")
                && message.contains("decode-chunk-9")
                && message.contains("decodeChunkSize=8")
                && message.contains("25 steps"),
            "the production arm must surface the measured SVD boundary: {message}"
        );
        assert!(
            !probe.loaded(),
            "the SVD preflight must refuse before snapshot resolution and engine load"
        );
    }

    #[test]
    fn candle_video_conditioning_matches_each_native_request_shape() {
        let settings = crate::test_env::offline_settings();
        let project_path = std::path::Path::new("");
        // Text-to-video requests never build conditioning.
        for engine_id in ["wan2_2_ti2v_5b", "wan2_2_t2v_14b", "ltx_2_3_distilled"] {
            let payload = json!({ "mode": "text_to_video" });
            let request = VideoRequest::from_payload(payload.as_object().expect("object"));
            let conditioning =
                resolve_candle_video_conditioning(&settings, &request, project_path, engine_id)
                    .expect("txt2video conditioning resolves");
            assert!(
                conditioning.is_empty(),
                "{engine_id} text_to_video must be unconditioned"
            );
        }
        // The 14B I2V + SVD-XT require a source image — a request without one errors before touching
        // disk (sc-5175 / sc-5493).
        for engine_id in [
            "wan2_2_ti2v_5b",
            "wan2_2_i2v_14b",
            "ltx_2_3_distilled",
            "svd_xt",
        ] {
            let payload = json!({ "mode": "image_to_video" });
            let no_source = VideoRequest::from_payload(payload.as_object().expect("object"));
            assert!(
                resolve_candle_video_conditioning(&settings, &no_source, project_path, engine_id)
                    .is_err(),
                "{engine_id} without a source image must error"
            );
        }
    }

    /// The candle Wan Lightning toggle (sc-10138) drives the sampling recipe: A14B MoE default-on
    /// (absent flag) ⇒ 4-step / CFG-off; explicit opt-out ⇒ native multi-step CFG (engine defaults, or a
    /// user override); the dense 5B has no toggle and applies the interim step default.
    #[test]
    fn candle_wan_lightning_toggle_drives_sampling() {
        let req = |advanced: Value| request(json!({ "advanced": advanced }));

        for moe in ["wan2_2_t2v_14b", "wan2_2_i2v_14b"] {
            // Default-on (absent flag): the 4-step / CFG-off Lightning recipe.
            let on = req(json!({}));
            assert!(wan_lightning_on(moe, &on), "{moe} default-on");
            assert_eq!(
                wan_sampling(moe, &on),
                (Some(4), Some(1.0)),
                "{moe} lightning recipe"
            );

            // Explicit opt-out → native multi-step CFG: no user override ⇒ (None, None) so the engine
            // config defaults stand; a user override is honored verbatim.
            let off = req(json!({ "lightning": false }));
            assert!(!wan_lightning_on(moe, &off), "{moe} opt-out");
            assert_eq!(
                wan_sampling(moe, &off),
                (None, None),
                "{moe} native defaults"
            );
            let off_override =
                req(json!({ "lightning": false, "steps": 30, "guidanceScale": 3.5 }));
            assert_eq!(wan_sampling(moe, &off_override), (Some(30), Some(3.5)));
        }

        // Dense TI2V-5B: no Lightning toggle (always off), interim step default, user override wins.
        let five_b = req(json!({}));
        assert!(!wan_lightning_on("wan2_2_ti2v_5b", &five_b));
        assert_eq!(
            wan_sampling("wan2_2_ti2v_5b", &five_b),
            (Some(WAN5B_INTERIM_STEPS), None)
        );
        assert_eq!(
            wan_sampling("wan2_2_ti2v_5b", &req(json!({ "steps": 12 }))).0,
            Some(12)
        );
    }

    /// (sc-10027 / sc-10726) `candle_wan_tier_subdir` picks the q4/q8 subdir per `advanced.mlxQuantize`
    /// (default q8 when installed, clamped to q4), falls back through the tier order, requires a complete
    /// tier, and returns `None` for a non-wan engine or a flat/dense repo with no tier subdirs.
    #[test]
    fn candle_wan_tier_subdir_resolves_by_mlx_quantize() {
        let root_guard = tempfile::Builder::new()
            .prefix("sc10027_wan_tier_")
            .tempdir()
            .expect("temp dir");
        let root = root_guard.path();
        // Complete q4 + q8 A14B tiers (transformer + transformer_2 + text_encoder + vae + tokenizer).
        for tier in ["q4", "q8"] {
            for sub in [
                "transformer",
                "transformer_2",
                "text_encoder",
                "vae",
                "tokenizer",
            ] {
                std::fs::create_dir_all(root.join(tier).join(sub)).unwrap();
            }
        }
        let req = |adv: Value| request(json!({ "advanced": adv }));

        // Default (no mlxQuantize) → q8 when installed (sc-10726), clamped to what's on disk.
        let (d, q) = candle_wan_tier_subdir(root, "wan2_2_t2v_14b", &req(json!({}))).unwrap();
        assert!(d.ends_with("q8"));
        assert_eq!(q, Some(Quant::Q8));
        // An explicit Q4 pick stays q4 (never overridden by the q8 default).
        let (d, q) =
            candle_wan_tier_subdir(root, "wan2_2_t2v_14b", &req(json!({ "mlxQuantize": 4 })))
                .unwrap();
        assert!(d.ends_with("q4"));
        assert_eq!(q, Some(Quant::Q4));
        // mlxQuantize = 8 → q8.
        let (d, q) =
            candle_wan_tier_subdir(root, "wan2_2_t2v_14b", &req(json!({ "mlxQuantize": 8 })))
                .unwrap();
        assert!(d.ends_with("q8"));
        assert_eq!(q, Some(Quant::Q8));
        // bf16 requested but no bf16 tier present → falls back through q8/q4 (never a missing dir).
        let (d, _) =
            candle_wan_tier_subdir(root, "wan2_2_t2v_14b", &req(json!({ "mlxQuantize": 0 })))
                .unwrap();
        assert!(d.ends_with("q8") || d.ends_with("q4"));
        // Non-wan engine → None (ltx loads its flat snapshot).
        assert!(candle_wan_tier_subdir(root, "ltx_2_3_distilled", &req(json!({}))).is_none());
        // A flat repo (the dense Wan-AI/*-Diffusers fallback — no tier subdirs) → None.
        let flat_guard = tempfile::Builder::new()
            .prefix("sc10027_flat_")
            .tempdir()
            .expect("temp dir");
        let flat = flat_guard.path();
        assert!(candle_wan_tier_subdir(flat, "wan2_2_t2v_14b", &req(json!({}))).is_none());
    }
}

// ---------------------------------------------------------------------------
// The embedded workflow envelope (sc-15956)
// ---------------------------------------------------------------------------

/// Build the envelope a clip of `payload` would carry, and write it where the encoder reads it.
fn workflow_document(directory: &Path, payload: serde_json::Map<String, Value>) -> PathBuf {
    use sceneworks_core::workflow_share::{embeddable_video_workflow_share, WorkflowAssetFacts};
    let facts = WorkflowAssetFacts {
        mode: "text_to_video".to_owned(),
        model: "ltx_2_3".to_owned(),
        prompt: "a fox crossing a frozen river".to_owned(),
        negative_prompt: String::new(),
        seed: 4242,
        width: Some(128),
        height: Some(128),
    };
    let share = embeddable_video_workflow_share(&facts, &payload).expect("under the ceiling");
    let path = directory.join("workflow.ffmeta");
    sceneworks_core::workflow_mp4::write_workflow_metadata_file(&share, &path).expect("written");
    path
}

fn video_workflow_payload() -> serde_json::Map<String, Value> {
    json!({
        "mode": "text_to_video",
        "model": "ltx_2_3",
        "prompt": "a fox crossing a frozen river",
        "duration": 1.0,
        "fps": 9,
        "quality": "balanced",
        "width": 128,
        "height": 128,
        "personTrackId": "track_9f3c1b2a",
        "replacementMode": "full_person_replace_outfit",
        "advanced": {
            "motion": "slow push-in",
            "precision": "fp8",
            "replacementModeLabel": "Full Person, Replace Outfit",
            "selectedPersonTrack": { "name": "Sarah Whitfield" }
        }
    })
    .as_object()
    .expect("an object")
    .clone()
}

/// **The end-to-end proof.** The envelope written before the encode is readable out of the
/// finished mp4, after every step the encoder runs.
///
/// That chain is three ffmpeg invocations, not one — the libx264 encode, the AAC audio mux, and the
/// `+faststart` remux — and the tag has to survive all three. The audio arm matters most: it is the
/// only step with two inputs, and ffmpeg's multi-input metadata default is the exact behaviour that
/// bites the timeline export (see `media_jobs::export_metadata_tests`).
///
/// Skips when no ffmpeg is reachable, like every other real-binary test in this file.
#[tokio::test]
async fn the_envelope_survives_the_whole_encode_chain() {
    if !ffmpeg_reachable() {
        eprintln!("skipping the_envelope_survives_the_whole_encode_chain: ffmpeg not found");
        return;
    }
    // `ltx_2_3` makes the stub emit an audio track, so the two-input mux step runs.
    let request = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "fox",
        "duration": 1.0, "fps": 9, "width": 128, "height": 128
    }));
    let decoded = generate_stub_video(&request, 11);
    assert!(decoded.audio.is_some(), "the audio arm must actually run");

    let dir_guard = tempfile::Builder::new()
        .prefix("sw_wf_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let media_path = dir.join("clip.mp4");
    let document = workflow_document(dir, video_workflow_payload());

    encode_media(&media_path, decoded, Some(document.as_path()), None)
        .await
        .unwrap();

    let read = sceneworks_core::workflow_mp4::read_workflow_metadata_file(&media_path)
        .expect("the clip is readable")
        .expect("the clip carries its recipe through encode + audio mux + faststart");
    assert_eq!(
        read.kind,
        sceneworks_core::workflow_share::WORKFLOW_KIND_VIDEO
    );
    assert_eq!(read.prompt, "a fox crossing a frozen river");
    assert_eq!(read.duration_seconds, Some(1.0));
    assert_eq!(read.fps, Some(9));
    assert_eq!(read.advanced.get("motion"), Some(&json!("slow push-in")));

    // The clip still plays: the tag did not displace the moov or break the framing.
    assert!(media_path.metadata().unwrap().len() > 0);
    assert!(media_path.with_extension("poster.jpg").exists());

    // And the withholding holds all the way to the bytes on disk — the acceptance criterion, read
    // out of a real file rather than off a struct.
    let bytes = std::fs::read(&media_path).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    for secret in [
        "track_9f3c1b2a",
        "Sarah Whitfield",
        "full_person_replace_outfit",
        "Full Person, Replace Outfit",
        "selectedPersonTrack",
    ] {
        assert!(
            !text.contains(secret),
            "`{secret}` reached the mp4 on disk — a shared video must not disclose that it was \
             made by replacing a specific person"
        );
    }
    // A hardware-budget knob is dropped too, so this is the allow-list running and not a blanket.
    assert!(
        !text.contains("fp8"),
        "`precision` is a hardware budget and must not travel"
    );
}

/// `None` still writes exactly the file it wrote before — the setting-off / no-payload path.
#[tokio::test]
async fn no_document_means_no_tag_and_an_otherwise_identical_clip() {
    if !ffmpeg_reachable() {
        eprintln!("skipping no_document_means_no_tag_and_an_otherwise_identical_clip: no ffmpeg");
        return;
    }
    let request = request(json!({
        "projectId": "p", "model": "wan2_2_t2v_14b", "prompt": "fox",
        "duration": 1.0, "fps": 9, "width": 128, "height": 128
    }));
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_wf_off_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let media_path = dir.join("clip.mp4");
    encode_media(&media_path, generate_stub_video(&request, 11), None, None)
        .await
        .unwrap();
    assert!(media_path.exists());
    assert_eq!(
        sceneworks_core::workflow_mp4::read_workflow_metadata_file(&media_path).expect("readable"),
        None,
        "with the setting off there must be no recipe in the file at all"
    );
}

/// **The survival measurement, as a test.** The tag outlives a representative re-encode, and dies
/// on a deliberate strip.
///
/// The negative case is asserted alongside the positive one on purpose: "it survives everything"
/// would be a false claim about this container, and the story asks for the honest matrix. What is
/// proved here is the boundary — a transcode that carries metadata forward keeps the recipe, and a
/// pipeline that strips metadata removes it, which is what a platform re-encode does.
#[tokio::test]
async fn the_tag_survives_a_re_encode_and_dies_on_a_deliberate_strip() {
    if !ffmpeg_reachable() {
        eprintln!(
            "skipping the_tag_survives_a_re_encode_and_dies_on_a_deliberate_strip: no ffmpeg"
        );
        return;
    }
    let request = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "fox",
        "duration": 1.0, "fps": 9, "width": 128, "height": 128
    }));
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_wf_re_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let source = dir.join("clip.mp4");
    let document = workflow_document(dir, video_workflow_payload());
    encode_media(
        &source,
        generate_stub_video(&request, 11),
        Some(document.as_path()),
        None,
    )
    .await
    .unwrap();

    let read_back = |path: &Path| {
        sceneworks_core::workflow_mp4::read_workflow_metadata_file(path).expect("readable")
    };
    assert!(read_back(&source).is_some(), "the source must carry it");

    // 1. A `-c copy` remux — a container rewrite, what a "fix this file" tool does.
    let remux = dir.join("remux.mp4");
    run_ffmpeg(
        vec![
            "ffmpeg".to_owned(),
            "-nostdin".to_owned(),
            "-y".to_owned(),
            "-i".to_owned(),
            source.to_string_lossy().into_owned(),
            "-c".to_owned(),
            "copy".to_owned(),
            remux.to_string_lossy().into_owned(),
        ],
        None,
    )
    .await
    .unwrap();
    assert!(
        read_back(&remux).is_some(),
        "a `-c copy` remux must keep it"
    );

    // 2. A scale + bitrate change — the shape of a delivery transcode.
    let scaled = dir.join("scaled.mp4");
    run_ffmpeg(
        vec![
            "ffmpeg".to_owned(),
            "-nostdin".to_owned(),
            "-y".to_owned(),
            "-i".to_owned(),
            source.to_string_lossy().into_owned(),
            "-vf".to_owned(),
            "scale=64:64".to_owned(),
            "-b:v".to_owned(),
            "200k".to_owned(),
            scaled.to_string_lossy().into_owned(),
        ],
        None,
    )
    .await
    .unwrap();
    let survived = read_back(&scaled).expect("a scale + bitrate re-encode must keep it");
    assert_eq!(
        survived.prompt, "a fox crossing a frozen river",
        "and keep it INTACT, not truncated"
    );

    // 3. THE NEGATIVE CASE: a pipeline that strips metadata. This is what a platform re-encode
    //    does, and it is why the sharing premise for video is weaker than for a PNG chunk.
    let stripped = dir.join("stripped.mp4");
    run_ffmpeg(
        vec![
            "ffmpeg".to_owned(),
            "-nostdin".to_owned(),
            "-y".to_owned(),
            "-i".to_owned(),
            source.to_string_lossy().into_owned(),
            "-map_metadata".to_owned(),
            "-1".to_owned(),
            "-c".to_owned(),
            "copy".to_owned(),
            stripped.to_string_lossy().into_owned(),
        ],
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        read_back(&stripped),
        None,
        "a deliberate strip removes it — stated as a fact of this container rather than hidden"
    );

    // 4. THE SECOND NEGATIVE (sc-15956 review): HLS segmentation, at `-c copy` throughout. Nothing
    //    is re-encoded and the streams are untouched, so this is the case a reader would predict
    //    survives — and it does not, because MPEG-TS has no `ilst` to carry the tag through and the
    //    mp4 is rebuilt from segments that never held it. Named rather than inferred, because
    //    "I only re-packaged it" is exactly the reasoning that gets this wrong.
    let segments = dir.join("hls");
    std::fs::create_dir_all(&segments).unwrap();
    run_ffmpeg(
        vec![
            "ffmpeg".to_owned(),
            "-nostdin".to_owned(),
            "-y".to_owned(),
            "-i".to_owned(),
            source.to_string_lossy().into_owned(),
            "-c".to_owned(),
            "copy".to_owned(),
            "-f".to_owned(),
            "hls".to_owned(),
            "-hls_time".to_owned(),
            "1".to_owned(),
            "-hls_list_size".to_owned(),
            "0".to_owned(),
            "-hls_segment_filename".to_owned(),
            segments.join("seg%03d.ts").to_string_lossy().into_owned(),
            segments.join("out.m3u8").to_string_lossy().into_owned(),
        ],
        None,
    )
    .await
    .unwrap();
    let reassembled = dir.join("reassembled.mp4");
    run_ffmpeg(
        vec![
            "ffmpeg".to_owned(),
            "-nostdin".to_owned(),
            "-y".to_owned(),
            "-i".to_owned(),
            segments.join("out.m3u8").to_string_lossy().into_owned(),
            "-c".to_owned(),
            "copy".to_owned(),
            reassembled.to_string_lossy().into_owned(),
        ],
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        read_back(&reassembled),
        None,
        "an HLS round trip loses the tag even at `-c copy` — MPEG-TS has no `ilst`, so the mp4 is          rebuilt from segments that never carried it. Recorded as a measured limit of this          container, not hidden behind \"it survives a remux\"."
    );
}

// ---------------------------------------------------------------------------
// The SECOND libx264 site: the video upscale (sc-15956 review)
// ---------------------------------------------------------------------------

/// Worker settings pointed at a scratch config dir, so the embed toggle is this test's rather than
/// the install's. The preference defaults to ON when the file is absent, which is what an empty
/// scratch dir gives.
fn upscale_settings(config_dir: &Path) -> Settings {
    let mut settings = crate::test_env::offline_settings();
    settings.config_dir = config_dir.to_path_buf();
    settings
}

/// A `video_upscale` job carrying the payload `VideoUpscalePanel.onUpscale` really posts.
fn upscale_job_snapshot(payload: Value) -> JobSnapshot {
    serde_json::from_value(json!({
        "id": "job-upscale-1",
        "type": "video_upscale",
        "status": "running",
        "projectId": "p",
        "projectName": null,
        "payload": payload,
        "result": {},
        "requestedGpu": "auto",
        "assignedGpu": null,
        "workerId": "test-worker",
        "progress": 0.0,
        "stage": "queued",
        "message": "queued",
        "error": null,
        "etaSeconds": null,
        "elapsedSeconds": null,
        "attempts": 1,
        "sourceJobId": null,
        "duplicateOfJobId": null,
        "cancelRequested": false,
        "createdAt": "2026-07-16T00:00:00Z",
        "updatedAt": "2026-07-16T00:00:00Z",
        "startedAt": null,
        "finishedAt": null
    }))
    .expect("the upscale job snapshot parses")
}

/// The payload the panel posts, with the source clip's display name in it — which is routinely
/// somebody's original filename, and must not travel.
fn upscale_payload() -> Value {
    json!({
        "projectId": "p",
        "sourceAssetId": "asset_9f3c1b2a",
        "factor": 4,
        "engine": "seedvr2",
        "model": "seedvr2_3b",
        "softness": 0.25,
        "displayName": "sarah-audition-take3 (4x upscaled)"
    })
}

/// **The upscale lane's end-to-end proof.** An upscaled clip carries a recipe of its OWN.
///
/// sc-15956 shipped with `encode_media` described as "the ONE funnel every generated clip is
/// encoded through". There are two libx264 sites in this crate, and this was the other one: a
/// `video_upscale` wrote a clip with no envelope at all while the image lane's exact analogue
/// (`upscale_jobs::run_image_upscale_job`) embedded one. The seam lint could not see it, because it
/// discovers by `WorkflowShare` mentions and this file had none.
///
/// What is asserted is the whole chain the job runs: build the envelope from the real payload,
/// write the `ffmetadata` document, encode a PNG sequence through `encode_seedvr2_stream`, and read
/// the recipe back out of the finished mp4.
#[tokio::test]
async fn the_upscaled_clip_carries_its_own_recipe() {
    if !ffmpeg_reachable() {
        eprintln!("skipping the_upscaled_clip_carries_its_own_recipe: ffmpeg not found");
        return;
    }
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_up_wf_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let frames = dir.join("frames");
    std::fs::create_dir_all(&frames).unwrap();
    for index in 0..3_u32 {
        image::RgbImage::from_pixel(64, 64, image::Rgb([16, 32, 48]))
            .save(frames.join(format!("frame_{index:05}.png")))
            .unwrap();
    }

    let job = upscale_job_snapshot(upscale_payload());
    let req: sceneworks_core::contracts::VideoUpscaleRequest =
        serde_json::from_value(upscale_payload()).unwrap();
    let settings = upscale_settings(&dir.join("config"));
    let media_path = dir.join("upscaled.mp4");
    let document = media_path.with_extension("workflow.ffmeta");

    let embedded = seedvr2_workflow_metadata(
        &settings, &job, &req, "seedvr2", 4, 8080, 640, 360, &document,
    );
    assert!(
        embedded,
        "with the preference at its default the upscale lane must embed"
    );
    assert!(document.exists(), "the ffmetadata document must be written");

    encode_seedvr2_stream(
        &media_path,
        &frames,
        3,
        &Seedvr2Timing::from_fps(8),
        Some(document.as_path()),
        None,
    )
    .await
    .unwrap();

    let read = sceneworks_core::workflow_mp4::read_workflow_metadata_file(&media_path)
        .expect("the upscaled clip is readable")
        .expect("...and carries its recipe");
    assert_eq!(
        read.kind,
        sceneworks_core::workflow_share::WORKFLOW_KIND_VIDEO
    );
    // THIS pass, not the source clip's: an upscale has no prompt, and its mode and model name the
    // upscaler rather than whatever generated the input.
    assert_eq!(read.mode, "video_upscale");
    assert_eq!(read.model, "seedvr2_3b");
    assert_eq!(read.prompt, "");
    let upscale = read.upscale.expect("the applied pass is recorded");
    assert!(upscale.enabled);
    assert_eq!(upscale.factor, Some(4));
    assert_eq!(upscale.engine.as_deref(), Some("seedvr2"));
    assert_eq!(upscale.softness, Some(0.25));
    // The geometry is the SOURCE geometry — the recipe is "take this clip and upscale it 4x".
    assert_eq!((read.width, read.height), (Some(640), Some(360)));
    // And the input travels by SHAPE: a clip to start from, never the asset id.
    assert_eq!(read.inputs.len(), 1);
    assert_eq!(
        read.inputs[0].kind,
        sceneworks_core::workflow_share::INPUT_KIND_SOURCE_CLIP
    );
    assert_eq!(read.inputs[0].count, 1);

    // The two things in that payload that must never reach a shared file.
    let bytes = std::fs::read(&media_path).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    for secret in ["asset_9f3c1b2a", "sarah-audition-take3"] {
        assert!(
            !text.contains(secret),
            "`{secret}` reached the upscaled mp4 on disk"
        );
    }

    assert!(media_path.with_extension("poster.jpg").exists());
}

/// The same lane with the preference OFF writes exactly the clip it wrote before.
#[tokio::test]
async fn an_upscale_with_the_setting_off_carries_nothing() {
    if !ffmpeg_reachable() {
        eprintln!("skipping an_upscale_with_the_setting_off_carries_nothing: ffmpeg not found");
        return;
    }
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_up_off_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();
    let frames = dir.join("frames");
    let config = dir.join("config");
    std::fs::create_dir_all(&frames).unwrap();
    std::fs::create_dir_all(&config).unwrap();
    std::fs::write(
        sceneworks_core::app_paths::ui_preferences_file(&config),
        r#"{"embedWorkflowInImages":false}"#,
    )
    .unwrap();
    for index in 0..2_u32 {
        image::RgbImage::from_pixel(64, 64, image::Rgb([8, 8, 8]))
            .save(frames.join(format!("frame_{index:05}.png")))
            .unwrap();
    }

    let job = upscale_job_snapshot(upscale_payload());
    let req: sceneworks_core::contracts::VideoUpscaleRequest =
        serde_json::from_value(upscale_payload()).unwrap();
    let settings = upscale_settings(&config);
    let media_path = dir.join("upscaled.mp4");
    let document = media_path.with_extension("workflow.ffmeta");

    assert!(
        !seedvr2_workflow_metadata(&settings, &job, &req, "seedvr2", 4, 1, 640, 360, &document),
        "the video upscale honours the SAME switch as every other lane"
    );
    assert!(
        !document.exists(),
        "and writes no metadata document when it is off"
    );

    encode_seedvr2_stream(
        &media_path,
        &frames,
        2,
        &Seedvr2Timing::from_fps(8),
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        sceneworks_core::workflow_mp4::read_workflow_metadata_file(&media_path).expect("readable"),
        None
    );
}

/// The `.workflow.ffmeta` scratch is removed BEFORE the encode's error propagates, on both lanes.
///
/// A structural pin rather than a behavioural one, for the reason `media_jobs`'s
/// "`mux_segments` must pass `-map_metadata` explicitly" is: the failure is an ORDERING inside an
/// async job function that needs a live `ApiClient` to reach, and the ordering is exactly what a
/// future edit would undo. `encode_media(...).await?` used to sit in front of the `remove_file`, so
/// a failed or cancelled encode left the full envelope — prompt in plaintext — in the user's
/// project permanently, beside no video.
#[test]
fn the_workflow_metadata_scratch_does_not_outlive_a_failed_encode() {
    for (name, source, call) in [
        (
            "video_jobs/mod.rs",
            include_str!("mod.rs"),
            "let encoded = encode_media(",
        ),
        (
            "video_jobs/seedvr2.rs",
            include_str!("seedvr2.rs"),
            "let encode_result = encode_seedvr2_stream(",
        ),
    ] {
        let start = source
            .find(call)
            .unwrap_or_else(|| panic!("{name} no longer binds its encode result: {call}"));
        let rest = &source[start..];
        let removal = rest
            .find("remove_file(&workflow_metadata)")
            .unwrap_or_else(|| panic!("{name} never removes the workflow metadata scratch"));
        let propagation = rest
            .find("?;")
            .unwrap_or_else(|| panic!("{name} never propagates the encode result"));
        assert!(
            removal < propagation,
            "{name} propagates the encode error before removing `*.workflow.ffmeta`. \
             That leaves the whole envelope — the prompt in plaintext — in the user's project \
             after a failed or cancelled encode. Bind the result, remove the scratch, THEN `?`."
        );
    }
}

/// Every person-shaped string a hostile payload can carry, checked against the PUBLISHED bytes of
/// both encode lanes and of the poster frame beside them (sc-15956 review).
///
/// The story's acceptance criterion is about a file, so this reads files. The existing
/// `the_envelope_survives_the_whole_encode_chain` greps five strings out of one clip; this is the
/// widened form the review asked to see re-run after the second write seam landed: every id, name,
/// filename, path, label and KEY NAME the payload carries, against the generated clip, the upscaled
/// clip, and both posters — a poster is a separate file written from the same source and is just as
/// shareable.
///
/// Key names are in the list on purpose. A key that survived would mean the allow-list emitted an
/// empty-valued entry rather than dropping the field, which is the shape a sanitizer regression
/// takes before it starts leaking values.
const PERSON_TRACK_STRINGS: &[&str] = &[
    "track_9f3c1b2a",
    "Sarah Whitfield",
    "Whitfield",
    "sarah-audition-take3.mov",
    "sarah-audition-take3",
    "asset_7c1d3e",
    "D:/Clients/Acme",
    "Clients/Acme",
    "/Users/michael",
    "0001.png",
    "0002.png",
    "selectedPersonTrack",
    "sourceDisplayName",
    "replacementModeLabel",
    "Full Person, Keep Outfit",
    "full_person_keep_outfit",
    "personTrackId",
    "replacementMode",
    "timelineContext",
    "Acme Q4 Cut",
    "tl_44ff21",
    "quantTier",
];

/// The widest person-replacement payload the Video Studio can post.
fn hostile_person_payload() -> serde_json::Map<String, Value> {
    json!({
        "mode": "replace_person",
        "model": "wan_2_2_vace_fun_14b",
        "prompt": "the same shot, continuous motion",
        "duration": 1.0,
        "fps": 9,
        "quality": "balanced",
        "width": 128,
        "height": 128,
        "personTrackId": "track_9f3c1b2a",
        "replacementMode": "full_person_keep_outfit",
        "advanced": {
            "motion": "static",
            "quantTier": "q8",
            "replacementModeLabel": "Full Person, Keep Outfit",
            "selectedPersonTrack": {
                "id": "track_9f3c1b2a",
                "name": "Sarah Whitfield",
                "sourceDisplayName": "sarah-audition-take3.mov",
                "sourceAssetId": "asset_7c1d3e",
                "frames": [
                    { "mask": "D:/Clients/Acme/masks/0001.png" },
                    { "mask": "/Users/michael/masks/0002.png" }
                ]
            },
            "timelineContext": {
                "timelineId": "tl_44ff21",
                "timelineName": "Acme Q4 Cut",
                "sourceAssetId": "asset_7c1d3e"
            }
        }
    })
    .as_object()
    .expect("an object")
    .clone()
}

fn assert_no_person_track_strings(path: &Path, what: &str) {
    let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{what} reads: {error}"));
    let text = String::from_utf8_lossy(&bytes);
    for secret in PERSON_TRACK_STRINGS {
        assert!(
            !text.contains(secret),
            "`{secret}` reached {what} on disk. A shared video must not disclose WHO was replaced, \
             which track, or which variant of a replacement ran."
        );
    }
}

#[tokio::test]
async fn no_person_track_string_reaches_a_published_clip_or_its_poster() {
    if !ffmpeg_reachable() {
        eprintln!(
            "skipping no_person_track_string_reaches_a_published_clip_or_its_poster: no ffmpeg"
        );
        return;
    }
    let dir_guard = tempfile::Builder::new()
        .prefix("sw_regrep_")
        .tempdir()
        .expect("temp dir");
    let dir = dir_guard.path();

    // Lane one: a GENERATED clip, through `encode_media` and its three ffmpeg steps.
    let request = request(json!({
        "projectId": "p", "model": "ltx_2_3", "prompt": "the same shot, continuous motion",
        "duration": 1.0, "fps": 9, "width": 128, "height": 128
    }));
    let generated = dir.join("generated.mp4");
    let document = workflow_document(dir, hostile_person_payload());
    encode_media(
        &generated,
        generate_stub_video(&request, 11),
        Some(document.as_path()),
        None,
    )
    .await
    .unwrap();
    assert!(
        sceneworks_core::workflow_mp4::read_workflow_metadata_file(&generated)
            .expect("readable")
            .is_some(),
        "the clip must be carrying an envelope, or this test proves nothing"
    );
    assert_no_person_track_strings(&generated, "the generated clip");
    assert_no_person_track_strings(&generated.with_extension("poster.jpg"), "its poster");

    // Lane two: an UPSCALED clip, through `encode_seedvr2_stream`. Its payload has no person track
    // in it at all — the point is that the SOURCE clip's recipe is never inherited, so nothing the
    // source disclosed can arrive by that route either.
    let frames = dir.join("frames");
    std::fs::create_dir_all(&frames).unwrap();
    for index in 0..2_u32 {
        image::RgbImage::from_pixel(64, 64, image::Rgb([9, 9, 9]))
            .save(frames.join(format!("frame_{index:05}.png")))
            .unwrap();
    }
    let job = upscale_job_snapshot(upscale_payload());
    let req: sceneworks_core::contracts::VideoUpscaleRequest =
        serde_json::from_value(upscale_payload()).unwrap();
    let settings = upscale_settings(&dir.join("config"));
    let upscaled = dir.join("upscaled.mp4");
    let upscale_document = upscaled.with_extension("workflow.ffmeta");
    assert!(seedvr2_workflow_metadata(
        &settings,
        &job,
        &req,
        "seedvr2",
        4,
        3,
        640,
        360,
        &upscale_document
    ));
    encode_seedvr2_stream(
        &upscaled,
        &frames,
        2,
        &Seedvr2Timing::from_fps(8),
        Some(upscale_document.as_path()),
        None,
    )
    .await
    .unwrap();
    assert!(
        sceneworks_core::workflow_mp4::read_workflow_metadata_file(&upscaled)
            .expect("readable")
            .is_some(),
        "the upscaled clip must be carrying an envelope too"
    );
    assert_no_person_track_strings(&upscaled, "the upscaled clip");
    assert_no_person_track_strings(&upscaled.with_extension("poster.jpg"), "its poster");
}

// ---------------------------------------------------------------------------
// MiniMax-H3 / Hailuo 3.0 (epic 17137 / sc-19508) — the MLX dispatch arm.
//
// Everything below drives the REAL arm (`generate_minimax_h3_using` is what `generate_minimax_h3`
// delegates to, one line, no logic) or the REAL predicates the arm and the router share. Nothing
// here re-implements a loader or a route: the recurring failure in this class is a smoke that
// replicates the engine plumbing and goes green over a broken registration.
// ---------------------------------------------------------------------------

/// A MiniMax-H3 payload for `model`, with whatever extra keys the test needs.
#[cfg(native_lane)]
fn minimax_h3_request(model: &str, extra: Value) -> VideoRequest {
    let mut payload = json!({
        "projectId": "p",
        "model": model,
        "mode": if model == "minimax_h3_ref" { "reference_to_video" } else { "text_to_video" },
        "prompt": "a lighthouse keeper hums",
    });
    let object = payload.as_object_mut().expect("object payload");
    for (key, value) in extra.as_object().cloned().unwrap_or_default() {
        object.insert(key, value);
    }
    request(payload)
}

#[cfg(native_lane)]
#[test]
fn h3_turbo_schedule_wins_over_resolved_model_defaults() {
    let authored = json!({
        "model":"minimax_h3",
        "loras":[{"id":"minimax_h3_turbo_4step_768p"}]
    });
    let mut effective = authored.clone();
    effective["advanced"] = json!({"steps":50,"schedulerShift":12.0});
    let request = VideoRequest::from_resolved(
        authored.as_object().unwrap(),
        effective.as_object().unwrap(),
    )
    .unwrap();
    let (steps, shift, recipe) = super::minimax_h3::minimax_h3_sampling(&request).unwrap();
    assert_eq!((steps, shift), (Some(4), Some(6.0)));
    assert!(recipe.is_some());

    let mut authored = authored;
    authored["advanced"] = json!({"steps":7,"schedulerShift":9.0});
    effective["advanced"] = authored["advanced"].clone();
    let request = VideoRequest::from_resolved(
        authored.as_object().unwrap(),
        effective.as_object().unwrap(),
    )
    .unwrap();
    let (steps, shift, _) = super::minimax_h3::minimax_h3_sampling(&request).unwrap();
    assert_eq!((steps, shift), (Some(7), Some(9.0)));
}

/// Write ONE MiniMax-H3 DiT partition under tier dir `dir`: the `config.json` the engine parses plus
/// a shard index naming `shards`, all of which land.
///
/// Deliberately the same shape `sceneworks_core::mlx_tier_completeness` reads — `config.json` plus
/// every shard the index names — because that predicate is what the resolver under test calls. A
/// fixture that merely created the directory would satisfy a `<tier>/<partition>/*` glob and prove
/// nothing about the completeness rule sc-19078 established.
#[cfg(target_os = "macos")]
fn seed_minimax_h3_partition(dir: &Path, partition: &str) {
    let partition = dir.join(partition);
    std::fs::create_dir_all(&partition).expect("partition dir");
    let shards = [
        "diffusion_pytorch_model-00001-of-00002.safetensors",
        "diffusion_pytorch_model-00002-of-00002.safetensors",
    ];
    let weight_map = shards
        .iter()
        .enumerate()
        .map(|(index, shard)| {
            (
                format!("blocks.{index}.attn.to_q.weight"),
                Value::String((*shard).to_owned()),
            )
        })
        .collect::<serde_json::Map<_, _>>();
    std::fs::write(
        partition.join("diffusion_pytorch_model.safetensors.index.json"),
        json!({ "weight_map": weight_map }).to_string(),
    )
    .expect("shard index");
    std::fs::write(partition.join("config.json"), "{}").expect("dit config");
    for shard in shards {
        std::fs::write(partition.join(shard), b"weights").expect("shard");
    }
}

/// A tier root carrying `tiers`, each with the `partitions` named. Returns the guard so the caller
/// controls the lifetime (a dropped `TempDir` deletes the fixture mid-test).
#[cfg(target_os = "macos")]
fn minimax_h3_tier_root(prefix: &str, tiers: &[&str], partitions: &[&str]) -> tempfile::TempDir {
    let guard = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir()
        .expect("temp dir");
    for tier in tiers {
        for partition in partitions {
            seed_minimax_h3_partition(&guard.path().join(tier), partition);
        }
        // The PACKED per-tier text encoder (sc-19120). It exists in the rehost for q4 and q8 ONLY —
        // bf16 reads the dense upstream component instead — so seeding it for every tier would hide
        // the tier-dependent resolution `minimax_h3_text_encoder_dir` performs.
        //
        // BOTH probed files, off the shared constant (sc-19558): the floor checks `config.json` AND
        // `model.safetensors.index.json`, and a fixture writing only the first would leave every
        // packed-tier test asserting against a refusal instead of a resolve.
        if matches!(*tier, "q4" | "q8") {
            let text_encoder = guard
                .path()
                .join(tier)
                .join(sceneworks_core::mlx_tier_completeness::MINIMAX_H3_TEXT_ENCODER_DIR);
            std::fs::create_dir_all(&text_encoder).expect("packed text encoder dir");
            for file in sceneworks_core::mlx_tier_completeness::MINIMAX_H3_TEXT_ENCODER_PROBED_FILES
            {
                std::fs::write(text_encoder.join(file), "{}").expect("te probe");
            }
        }
    }
    guard
}

/// A shared/base snapshot root carrying every component `mlx-gen-minimax-h3::load` probes under
/// `spec.weights` — the upstream repo's half of the install, which is a DIFFERENT download from the
/// tiers.
///
/// It writes the probed **FILES**, and derives which ones from
/// `mlx_tier_completeness::minimax_h3_shared_probe_paths` rather than restating a directory list.
/// sc-19558 moved the completeness gate from `is_dir()` to `is_file()` precisely because an
/// interrupted co-requisite download leaves the directory behind — the `FL2VA/audio_vae/` case makes
/// it concrete, since that directory exists as soon as any one of its thirteen entries lands — so a
/// directory-only fixture described an install the resolver now refuses, and a hand-copied file list
/// here would drift from the gate the same way the catalog drifted from the loader.
///
/// The DENSE upstream text encoder is seeded too. It is present only at bf16 in a real install, but
/// harmless here: a q4 resolve reads the tier root instead and never looks at this path.
#[cfg(target_os = "macos")]
fn minimax_h3_base_root(prefix: &str) -> tempfile::TempDir {
    let guard = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir()
        .expect("temp dir");
    for probe in minimax_h3_base_root_probes(guard.path()) {
        std::fs::create_dir_all(probe.parent().expect("a probe is a nested path"))
            .expect("component dir");
        std::fs::write(&probe, "{}").expect("probed file");
    }
    guard
}

/// Every path `minimax_h3_base_root` writes: the shared floor plus the DENSE upstream text encoder,
/// which is where `minimax_h3_text_encoder_dir` sends a bf16 resolve.
#[cfg(target_os = "macos")]
fn minimax_h3_base_root_probes(root: &Path) -> Vec<std::path::PathBuf> {
    sceneworks_core::mlx_tier_completeness::minimax_h3_shared_probe_paths(
        root,
        &root.join(sceneworks_core::mlx_tier_completeness::MINIMAX_H3_TEXT_ENCODER_DIR),
    )
}

/// A `JobSnapshot` for a MiniMax-H3 video job.
#[cfg(target_os = "macos")]
fn minimax_h3_job_snapshot() -> JobSnapshot {
    serde_json::from_value(json!({
        "id": "job-minimax-h3-1",
        "type": "video_generate",
        "status": "running",
        "projectId": null,
        "projectName": null,
        "payload": { "model": "minimax_h3" },
        "result": {},
        "requestedGpu": "auto",
        "assignedGpu": null,
        "workerId": "test-worker",
        "progress": 0.0,
        "stage": "queued",
        "message": "queued",
        "error": null,
        "etaSeconds": null,
        "elapsedSeconds": null,
        "attempts": 1,
        "sourceJobId": null,
        "duplicateOfJobId": null,
        "cancelRequested": false,
        "createdAt": "2026-08-14T00:00:00Z",
        "updatedAt": "2026-08-14T00:00:00Z",
        "startedAt": null,
        "completedAt": null,
        "canceledAt": null,
        "lastHeartbeatAt": null
    }))
    .expect("the minimax-h3 job snapshot deserializes")
}

/// The `data_dir` [`drive_minimax_h3_arm`] runs under. Named rather than inlined because the LoRA
/// confinement (`normalize_app_managed_lora_path`) admits only paths UNDER the data dir, so a test
/// that stages an adapter for the arm has to stage it here — anywhere else and the arm rejects the
/// file for the confinement reason rather than exercising the recipe (sc-18726).
#[cfg(target_os = "macos")]
fn minimax_h3_data_dir(tier_root: &Path) -> PathBuf {
    tier_root.join("arm-data-dir")
}

/// Drive the REAL `generate_minimax_h3_using` against `probe`, with both roots pointed at fixtures.
///
/// Every network field is unroutable (`offline_settings`) and `HF_HUB_CACHE` is pinned at an empty
/// dir, so reaching the hub would fail loudly instead of depending on a dev box's real cache — the
/// sc-12380 trap. The two `*_DIR` overrides are the supported operator seams the resolver reads
/// first, which is what lets this run with no snapshot layout at all.
#[cfg(target_os = "macos")]
fn drive_minimax_h3_arm(
    tier_root: &Path,
    base_root: &Path,
    probe: &ArmProbe,
    request: &VideoRequest,
) -> WorkerResult<(DecodedVideo, Value)> {
    // The t2va/fl2va arms resolve no media, so the project root is never read and a placeholder is
    // honest. The Ref2VA arms DO read it — they take `drive_minimax_h3_arm_in_project`.
    let project_path = tier_root.join("unused-project");
    drive_minimax_h3_arm_in_project(tier_root, base_root, probe, request, &project_path)
}

/// [`drive_minimax_h3_arm`] with the project root supplied — the Ref2VA form.
///
/// A reference asset id resolves through `ProjectStore::get_asset` to a PROJECT-RELATIVE
/// `file.path`, which `safe_project_path` joins under this root. So an arm carrying references only
/// reaches the engine when the root is the staged project's own
/// ([`stage_minimax_h3_reference_project`]).
#[cfg(target_os = "macos")]
fn drive_minimax_h3_arm_in_project(
    tier_root: &Path,
    base_root: &Path,
    probe: &ArmProbe,
    request: &VideoRequest,
    project_path: &Path,
) -> WorkerResult<(DecodedVideo, Value)> {
    drive_minimax_h3_arm_in_project_with_env(
        tier_root,
        base_root,
        probe,
        request,
        project_path,
        &[],
    )
}

/// [`drive_minimax_h3_arm_in_project`] with extra env vars pinned in the SAME
/// [`crate::test_env::temp_env_vars`] scope. The env lock is NOT reentrant, so a test that needs
/// e.g. [`crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV`] (the sc-17153 fit-gate coupling tripwire) must
/// thread it through here rather than wrapping the harness in a second `temp_env_var`, which would
/// self-deadlock.
#[cfg(target_os = "macos")]
fn drive_minimax_h3_arm_in_project_with_env(
    tier_root: &Path,
    base_root: &Path,
    probe: &ArmProbe,
    request: &VideoRequest,
    project_path: &Path,
    extra_env: &[(&str, &str)],
) -> WorkerResult<(DecodedVideo, Value)> {
    drive_minimax_h3_arm_in_project_with_loader(
        tier_root,
        base_root,
        request,
        project_path,
        extra_env,
        probe.loader(),
    )
}

#[cfg(target_os = "macos")]
fn drive_minimax_h3_arm_in_project_with_loader(
    tier_root: &Path,
    base_root: &Path,
    request: &VideoRequest,
    project_path: &Path,
    extra_env: &[(&str, &str)],
    loader: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Generator>> + Send + 'static,
) -> WorkerResult<(DecodedVideo, Value)> {
    let settings = Settings {
        data_dir: minimax_h3_data_dir(tier_root),
        ..offline_settings()
    };
    let job = minimax_h3_job_snapshot();
    let hf_cache = tier_root.join("unused-hf-cache");
    if request
        .model_manifest_entry
        .get("importComponentTier")
        .is_some()
    {
        crate::minimax_h3_import_fixture::install_fixture_snapshots(
            &hf_cache, tier_root, base_root,
        );
    }
    let project_path = project_path.to_path_buf();
    let mut env: Vec<(&str, &str)> = vec![
        ("HF_HUB_CACHE", hf_cache.to_str().expect("utf-8 hub")),
        (
            crate::video_jobs::minimax_h3::MINIMAX_H3_TIER_DIR_ENV,
            tier_root.to_str().expect("utf-8 tier root"),
        ),
        (
            crate::video_jobs::minimax_h3::MINIMAX_H3_BASE_DIR_ENV,
            base_root.to_str().expect("utf-8 base root"),
        ),
    ];
    env.extend_from_slice(extra_env);
    crate::test_env::temp_env_vars(&env, || {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("test runtime builds")
            .block_on(crate::video_jobs::minimax_h3::generate_minimax_h3_using(
                &ApiClient::new(&settings),
                &settings,
                &job,
                request,
                &project_path,
                "minimax_h3",
                "mlx",
                loader,
            ))
    })
}

/// sc-17159 → sc-19508 (epic 17137) — a MiniMax-H3 job NEVER degrades to a procedural fake clip.
///
/// Without a fail-loud gate the Stub path calls `generate_stub_video` and returns a synthesized clip
/// AT THE REQUESTED GEOMETRY — indistinguishable from a real render until watched. That is the
/// silent degradation sc-4176 added `ensure_video_engine_weights` to prevent.
///
/// **What sc-19508 changed.** sc-17159 filled the slot with an unconditional refusal carrying a
/// hard-coded "not in the pinned inference revision" string, because there was no dispatch arm to
/// fall through to. There is one now, so the refusal is DERIVED: the arm asks the registry whether
/// the engine is linked.
///
/// **What sc-19721 changed.** The pin moved and the engine IS linked, so layer (1) of
/// `ensure_minimax_h3_renderable` no longer fires — exactly the substitution the pre-bump version of
/// this test demanded in its own premise assertion. The property under test is unchanged and is the
/// whole point of the design: with the engine present but the weights unprovisioned, the ladder must
/// STILL fall to `Stub` and the fail-loud gate must STILL refuse. It is layer (3) that refuses now,
/// and its error is the resolver's own — `InvalidPayload`, naming the missing snapshot — rather than
/// the `Engine` variant layer (1) produced. Asserting the variant AND the reason is what makes that
/// substitution visible instead of silent.
///
/// The refusal is asserted by ITS OWN reason, not by `is_err()`: a bare error check would go inert
/// the moment the request were rejected for some unrelated cause (sc-19488).
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_never_degrades_to_a_fake_video() {
    let data_dir_guard = tempfile::Builder::new()
        .prefix("minimax_h3_route_")
        .tempdir()
        .expect("temp dir");
    let settings = Settings {
        data_dir: data_dir_guard.path().to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    // sc-19721: HERMETIC, and newly load-bearing. Before the pin bump the refusal short-circuited on
    // "engine not registered" and never touched the filesystem, so no env var could reach it. Now
    // the resolver runs, and `SCENEWORKS_MLX_MINIMAX_H3_*_DIR` / `HF_HUB_CACHE` are written by other
    // tests in this SAME process — a concurrent writer pointing them at a staged tier would make
    // `resolve_minimax_h3_load` succeed here, route the request to `VideoRoute::MiniMaxH3`, and fail
    // this test for a reason that has nothing to do with it (observed, not theorised). Pinning them
    // takes the crate-wide env lock, which is the only thing that makes the read atomic.
    let _env = crate::test_env::EnvVars::set(&[
        (crate::video_jobs::minimax_h3::MINIMAX_H3_TIER_DIR_ENV, ""),
        (crate::video_jobs::minimax_h3::MINIMAX_H3_BASE_DIR_ENV, ""),
        (
            "HF_HUB_CACHE",
            data_dir_guard
                .path()
                .join("no-such-hub")
                .to_str()
                .expect("utf-8 hub path"),
        ),
    ]);
    // The premise this whole test rests on, asserted rather than assumed: the engine IS in the
    // linked bundle, so the refusal below is the weights-unprovisioned one and not the
    // engine-absent one. If a future pin drops the provider, this fires FIRST and says so, instead
    // of the assertions below passing for the WRONG reason — an engine-absent refusal would satisfy
    // "it refused" while proving nothing about the unprovisioned-install path.
    assert!(
        crate::video_jobs::minimax_h3::minimax_h3_engine_is_registered(),
        "the linked inference bundle no longer registers minimax_h3 — the pin moved backwards off \
         the sc-17137 inference feature head. This guard would then be re-testing layer (1), which \
         is not the property it is here for."
    );

    // Every declared mode of BOTH partitions, so no shape slips past on a route the ladder happens
    // to match for another reason.
    for (model, mode) in [
        ("minimax_h3", "text_to_video"),
        ("minimax_h3", "image_to_video"),
        ("minimax_h3", "first_last_frame"),
        ("minimax_h3_ref", "reference_to_video"),
    ] {
        let req = request(json!({
            "projectId": "p", "model": model, "mode": mode, "prompt": "a lighthouse keeper hums",
            // A real Ref2VA payload, so the reference partition is exercised with the shape it
            // actually receives rather than an empty one that would be refused for a second reason.
            "referenceAssetIds": if model == "minimax_h3_ref" { json!(["asset-1"]) } else { json!([]) },
        }));
        assert_eq!(
            resolve_video_route(&req, &settings),
            VideoRoute::Stub,
            "{model}/{mode}: with no engine in the linked bundle the ladder must fall through to \
             Stub, where the fail-loud gate runs"
        );
        let err = ensure_video_engine_weights(&req, &settings)
            .expect_err("a MiniMax-H3 job MUST fail loudly, never render a fake video");
        let WorkerError::InvalidPayload(message) = err else {
            panic!(
                "{model}/{mode}: expected the resolver's WorkerError::InvalidPayload. A \
                 WorkerError::Engine here would mean layer (1) fired — the engine went missing \
                 from the bundle — which is a different failure this test is not about."
            );
        };
        assert!(
            message.contains(model),
            "{model}/{mode}: the error must name the model: {message}"
        );
        assert!(
            message.contains("is not downloaded"),
            "{model}/{mode}: the error must name the real cause — the weights are unprovisioned, \
             which is the refusal that survives the pin bump: {message}"
        );
        assert!(
            message.contains("Model Manager"),
            "{model}/{mode}: the error must tell the user how to fix it, so the failure cannot be \
             mistaken for a finished job: {message}"
        );
        assert!(
            !message.contains("not in the pinned inference revision"),
            "{model}/{mode}: layer (1)'s pre-bump string must be GONE — the engine is linked now, \
             and leaving that reason reachable would be a lie about why the job failed: {message}"
        );
    }

    // The arm is keyed on the MiniMax-H3 family alone: a model that legitimately falls through to
    // the stub (a test/unknown id with no engine family) is untouched, so this refusal did not
    // become a blanket "every stub job errors".
    let unknown = request(json!({
        "projectId": "p", "model": "totally_unknown_model", "mode": "text_to_video", "prompt": "p"
    }));
    assert_eq!(resolve_video_route(&unknown, &settings), VideoRoute::Stub);
    assert!(
        ensure_video_engine_weights(&unknown, &settings).is_ok(),
        "a non-engine model id keeps the stub as its intended path"
    );
}

/// The `VideoRoute::MiniMaxH3` tail arm is REACHED once the engine is ready (sc-19508).
///
/// Without this the arm would be untestable: `minimax_h3_available` requires the engine to be
/// REGISTERED, and the permanent pin supplies that provider. Declaration is not reachability —
/// this drives the real ladder with the readiness seam so the live arm cannot be deleted unnoticed.
///
/// The false half remains load-bearing for the separate readiness seam: it proves that an unavailable
/// provider still falls to `Stub`, while the true half proves the registered Candle/MLX route arm.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_reaches_its_own_route_arm_once_the_engine_is_ready() {
    let data_dir_guard = tempfile::Builder::new()
        .prefix("minimax_h3_route_arm_")
        .tempdir()
        .expect("temp dir");
    let settings = Settings {
        data_dir: data_dir_guard.path().to_path_buf(),
        ..offline_settings()
    };
    for (model, mode, extra) in [
        ("minimax_h3", "text_to_video", json!({})),
        (
            "minimax_h3",
            "image_to_video",
            json!({ "sourceAssetId": "a" }),
        ),
        (
            "minimax_h3",
            "first_last_frame",
            json!({ "sourceAssetId": "a", "lastFrameAssetId": "b" }),
        ),
        (
            "minimax_h3_ref",
            "reference_to_video",
            json!({ "referenceAssetIds": ["r1"] }),
        ),
    ] {
        let mut payload = json!({
            "projectId": "p", "model": model, "mode": mode, "prompt": "a lighthouse keeper hums",
        });
        let object = payload.as_object_mut().expect("object payload");
        for (key, value) in extra.as_object().cloned().unwrap_or_default() {
            object.insert(key, value);
        }
        let req = request(payload);
        assert_eq!(
            resolve_video_route_with(&req, &settings, true),
            VideoRoute::MiniMaxH3("minimax_h3"),
            "{model}/{mode}: a ready MiniMax-H3 engine must reach its OWN arm — and carry the one \
             registry id both partitions load, not a per-partition id the registry has never heard of"
        );
        assert_eq!(
            resolve_video_route_with(&req, &settings, false),
            VideoRoute::Stub,
            "{model}/{mode}: with the engine absent the ladder must still fall to Stub, where the \
             fail-loud gate refuses instead of returning a procedural clip"
        );
    }

    // The tail arm must not have widened the ladder: a model served by an earlier arm keeps its
    // route regardless of MiniMax readiness, so routing for every pre-existing model is unchanged.
    let mochi = request(json!({
        "projectId": "p", "model": "mochi_1", "mode": "text_to_video", "prompt": "p"
    }));
    assert_eq!(
        resolve_video_route_with(&mochi, &settings, true),
        resolve_video_route_with(&mochi, &settings, false),
        "MiniMax readiness must not change any other model's route"
    );
}

/// Both catalog partitions are scheduler-reachable and select the real provider rather than a
/// procedural stub.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_minimax_h3_resolves_the_real_route_not_stub() {
    let settings = Settings {
        backend_candle_enabled: true,
        ..offline_settings()
    };
    for (model, mode) in [
        ("minimax_h3", "text_to_video"),
        ("minimax_h3", "image_to_video"),
        ("minimax_h3", "first_last_frame"),
        ("minimax_h3_ref", "reference_to_video"),
    ] {
        let req = request(json!({
            "projectId": "p", "model": model, "mode": mode, "prompt": "a lighthouse keeper hums"
        }));
        assert_eq!(
            resolve_candle_video_route(&req, &settings)
                .expect("MiniMax-H3 route resolution must succeed for this fixture"),
            CandleVideoRoute::MiniMaxH3("minimax_h3"),
            "{model}/{mode} must dispatch to the real Candle MiniMax-H3 route, never Stub"
        );
        let expected = vec!["minimax_h3"];
        assert_eq!(
            runtime_descriptor_engine_ids(model, mode),
            expected,
            "each partition's shipped modes must be scheduler-reachable"
        );
    }
}

#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_minimax_h3_tier_selection_defaults_q4_and_preserves_explicit_precision() {
    use crate::video_jobs::minimax_h3::candle_minimax_h3_tier;

    let cases = [
        (json!({}), ("q4", Some(Quant::Q4))),
        (json!({ "mlxQuantize": 4 }), ("q4", Some(Quant::Q4))),
        (json!({ "mlxQuantize": "8" }), ("q8", Some(Quant::Q8))),
        (json!({ "mlxQuantize": 0 }), ("bf16", None)),
    ];
    for (advanced, expected) in cases {
        let req = request(json!({
            "projectId": "p",
            "model": "minimax_h3",
            "mode": "text_to_video",
            "prompt": "a lighthouse keeper hums",
            "advanced": advanced
        }));
        assert_eq!(candle_minimax_h3_tier(&req), expected);
    }
}

/// The scheduler-visible base route must combine the two installed snapshots exactly as the pinned
/// Candle provider expects: shared components and dense bf16 from upstream, packed q4/q8 DiT and
/// text encoder from the SceneWorks tier rehost. This is a filesystem resolver test, not just an
/// enum test, and it also guards the final `VideoGenInput` wiring from silently swapping a root.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_minimax_h3_resolves_exact_installed_roots_for_every_tier() {
    use crate::video_jobs::minimax_h3::resolve_candle_minimax_h3_load;

    let _env = crate::test_env::EnvVars::set(&[
        ("HF_HUB_CACHE", ""),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", ""),
    ]);
    const UPSTREAM: &str = "MiniMaxAI/MiniMax-H3";
    // Off-Mac q4/q8 read the Candle-native GGML tiers, never the MLX-affine rehost (whose packed
    // projections would be repacked into the saved-quantization cache on first load).
    const REHOST: &str = crate::video_jobs::minimax_h3::CANDLE_MINIMAX_H3_TIER_REPO;
    const REVISION: &str = "1111111111111111111111111111111111111111";

    let data = tempfile::Builder::new()
        .prefix("sw_candle_minimax_h3_roots_")
        .tempdir()
        .expect("temp dir");
    let stage = |repo: &str| {
        let root = huggingface_repo_cache_path(data.path(), repo)
            .expect("repo cache path")
            .join("snapshots")
            .join(REVISION);
        std::fs::create_dir_all(&root).expect("snapshot dir");
        std::fs::create_dir_all(root.join("text_encoder")).expect("upstream text encoder");
        std::fs::write(root.join("text_encoder/config.json"), b"{}").expect("TE config");
        root
    };
    let upstream = stage(UPSTREAM);
    let rehost = stage(REHOST);
    assert_eq!(REHOST, "SceneWorks/minimax-h3-candle");
    // A decoy MLX tier: if the resolver still read it, the asserted dirs below would not match.
    let mlx = stage("SceneWorks/minimax-h3-mlx");
    for tier in ["q4", "q8"] {
        std::fs::create_dir_all(mlx.join(tier).join("transformer")).expect("mlx transformer");
        std::fs::write(mlx.join(tier).join("transformer/config.json"), b"{}").expect("config");
        std::fs::create_dir_all(rehost.join(tier).join("transformer")).expect("packed transformer");
        std::fs::write(rehost.join(tier).join("transformer/config.json"), b"{}")
            .expect("transformer config");
        std::fs::create_dir_all(rehost.join(tier).join("text_encoder"))
            .expect("packed text encoder");
        std::fs::write(rehost.join(tier).join("text_encoder/config.json"), b"{}")
            .expect("TE config");
    }
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..offline_settings()
    };

    for (advanced, tier, quant) in [
        (json!({}), "q4", Some(Quant::Q4)),
        (json!({ "mlxQuantize": 8 }), "q8", Some(Quant::Q8)),
        (json!({ "mlxQuantize": 0 }), "bf16", None),
    ] {
        let req = request(json!({
            "projectId": "p",
            "model": "minimax_h3",
            "mode": "text_to_video",
            "prompt": "a lighthouse keeper hums",
            "advanced": advanced
        }));
        let load = resolve_candle_minimax_h3_load(&settings, &req).expect("installed tier");
        assert_eq!(
            load.root, upstream,
            "shared and bf16 root is always upstream"
        );
        assert_eq!(load.tier, tier);
        assert_eq!(load.quant, quant);
        if quant.is_some() {
            assert_eq!(load.dit_dir, Some(rehost.join(tier).join("transformer")));
            assert_eq!(
                load.text_encoder_dir,
                Some(rehost.join(tier).join("text_encoder"))
            );
        } else {
            assert_eq!(
                load.dit_dir, None,
                "bf16 DiT resolves under the upstream root"
            );
            assert_eq!(
                load.text_encoder_dir, None,
                "bf16 text encoder resolves under the upstream root"
            );
        }
        assert!(
            load.dit_dir
                .as_ref()
                .is_none_or(|path| !path.to_string_lossy().contains("transformer_ref")),
            "SC-20755 must never activate the reference partition"
        );
    }

    const SOURCE: &str = include_str!("minimax_h3.rs");
    let candle_arm = SOURCE
        .split_once("pub(super) async fn generate_candle_minimax_h3(")
        .expect("Candle entrypoint")
        .1;
    let input = candle_arm
        .split_once("let input = VideoGenInput {")
        .expect("Candle input")
        .1
        .split_once("};")
        .expect("Candle input closes")
        .0;
    for mapping in [
        "model_dir: load.root",
        "quant: load.quant",
        "dit_component_dir: load.dit_dir",
        "text_encoder_component_dir: load.text_encoder_dir",
    ] {
        assert!(
            input.contains(mapping),
            "missing exact LoadSpec mapping: {mapping}"
        );
    }
}

/// Ref2VA must select the hosted sibling DiT at all three tiers while preserving the base route's
/// packed text-encoder split. A torn selected tier fails before provider construction.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_minimax_h3_ref_resolves_hosted_partition_and_rejects_torn_tiers() {
    use crate::video_jobs::minimax_h3::resolve_candle_minimax_h3_load;

    let _env = crate::test_env::EnvVars::set(&[
        ("HF_HUB_CACHE", ""),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", ""),
    ]);
    const UPSTREAM: &str = "MiniMaxAI/MiniMax-H3";
    // q4/q8 come from the Candle-native GGML tiers; the dense bf16 Ref2VA pair has no packed form
    // and stays on the MLX rehost.
    const REHOST: &str = "SceneWorks/minimax-h3-candle";
    const BF16_REHOST: &str = "SceneWorks/minimax-h3-mlx";
    const REVISION: &str = "2222222222222222222222222222222222222222";
    let data = tempfile::Builder::new()
        .prefix("sw_candle_minimax_h3_ref_roots_")
        .tempdir()
        .expect("temp dir");
    let stage = |repo: &str| {
        let root = huggingface_repo_cache_path(data.path(), repo)
            .expect("repo cache path")
            .join("snapshots")
            .join(REVISION);
        std::fs::create_dir_all(&root).expect("snapshot dir");
        root
    };
    let upstream = stage(UPSTREAM);
    std::fs::create_dir_all(upstream.join("text_encoder")).expect("dense text encoder");
    std::fs::write(upstream.join("text_encoder/config.json"), b"{}").expect("TE config");
    let packed = stage(REHOST);
    let dense = stage(BF16_REHOST);
    let rehost_for = |tier: &str| if tier == "bf16" { &dense } else { &packed };
    for tier in ["q4", "q8", "bf16"] {
        let rehost = rehost_for(tier);
        std::fs::create_dir_all(rehost.join(tier).join("transformer")).expect("base transformer");
        std::fs::write(rehost.join(tier).join("transformer/config.json"), b"{}")
            .expect("base transformer config");
        std::fs::create_dir_all(rehost.join(tier).join("transformer_ref"))
            .expect("reference transformer");
        std::fs::write(rehost.join(tier).join("transformer_ref/config.json"), b"{}")
            .expect("reference transformer config");
    }
    let rehost = &packed;
    for tier in ["q4", "q8"] {
        std::fs::create_dir_all(rehost.join(tier).join("text_encoder"))
            .expect("packed text encoder");
        std::fs::write(rehost.join(tier).join("text_encoder/config.json"), b"{}")
            .expect("TE config");
    }
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..offline_settings()
    };

    for (advanced, tier, quant) in [
        (json!({}), "q4", Some(Quant::Q4)),
        (json!({ "mlxQuantize": 8 }), "q8", Some(Quant::Q8)),
        (json!({ "mlxQuantize": 0 }), "bf16", None),
    ] {
        let req = request(json!({
            "projectId": "p",
            "model": "minimax_h3_ref",
            "mode": "reference_to_video",
            "prompt": "a lighthouse keeper hums",
            "advanced": advanced
        }));
        let load = resolve_candle_minimax_h3_load(&settings, &req).expect("complete ref tier");
        assert_eq!(load.root, upstream);
        assert_eq!(load.tier, tier);
        assert_eq!(load.quant, quant);
        let tier_rehost = rehost_for(tier);
        assert_eq!(
            load.dit_dir,
            Some(tier_rehost.join(tier).join("transformer"))
        );
        assert_eq!(
            load.dit_dir
                .as_deref()
                .and_then(std::path::Path::parent)
                .map(|parent| parent.join("transformer_ref")),
            Some(tier_rehost.join(tier).join("transformer_ref"))
        );
        assert_eq!(
            load.text_encoder_dir,
            quant.map(|_| rehost.join(tier).join("text_encoder"))
        );
    }

    std::fs::remove_dir_all(rehost.join("q8").join("transformer_ref"))
        .expect("remove selected partition");
    let torn = request(json!({
        "projectId": "p",
        "model": "minimax_h3_ref",
        "mode": "reference_to_video",
        "prompt": "a lighthouse keeper hums",
        "advanced": { "mlxQuantize": 8 }
    }));
    let error = resolve_candle_minimax_h3_load(&settings, &torn).expect_err("torn tier refused");
    assert!(error.to_string().contains("missing transformer_ref"));
}

/// The engine-presence check reads the REGISTRY, not a pinned revision string (sc-19508).
///
/// This is the substitution sc-17159's guard asked for, and the property that makes the whole arm
/// writable before sc-18650: the engine is reached through `media().load(id, spec)` — a runtime
/// lookup keyed on a string — so nothing needs the provider importable at compile time. What it
/// needs is the id PRESENT in the registry.
///
/// Both halves are load-bearing, and sc-19721's pin bump FLIPPED which one is which. The engine is
/// now in the linked bundle, so `minimax_h3` resolves; the discriminating negative is an id the
/// registry genuinely does not carry. A check stubbed to answer "present" to everything fails the
/// negative half, and one stubbed to answer "absent" — which would make every MiniMax job refuse
/// forever while looking exactly like the pre-bump world — fails the positive half. That second
/// failure mode is the one this test exists for now: before the bump it was the passing state.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_engine_presence_is_read_from_the_registry() {
    assert!(
        crate::inference_runtime::media_descriptor("minimax_h3").is_some(),
        "minimax_h3 IS registered at the pinned inference revision (sc-19721 moved the pin onto \
         the sc-17137 inference feature head, which is where mlx-gen-catalog first re-exports it)"
    );
    assert!(
        crate::inference_runtime::media_descriptor("wan2_2_t2v_14b").is_some(),
        "the probe must resolve a long-registered video engine too, or the assertion above says \
         nothing about MiniMax specifically"
    );
    assert!(
        crate::inference_runtime::media_descriptor("minimax_h4").is_none(),
        "the probe must discriminate: an id the bundle does not carry has to resolve to None, or \
         `is_some()` above would pass against a registry that answers Some to everything"
    );
    assert!(
        crate::video_jobs::minimax_h3::minimax_h3_engine_is_registered(),
        "the helper must agree with the registry read it claims to perform"
    );
}

/// BOTH catalog entries resolve to the SAME engine id, and nothing else does.
///
/// The story description asked for `minimax_h3` → "the base transformer provider" and
/// `minimax_h3_ref` → "the transformer_ref provider". **There is no second provider.**
/// `mlx-gen-minimax-h3` registers one `MODEL_ID = "minimax_h3"`; the two catalog entries own two DiT
/// partition DIRECTORIES of it, and the engine picks between them from the conditioning. A second
/// engine id would have produced an unknown-model load error at run time — green in every
/// compile-time check.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_engine_id_is_one_id_for_both_partitions() {
    use crate::video_jobs::minimax_h3::minimax_h3_engine_id;
    assert_eq!(minimax_h3_engine_id("minimax_h3"), Some("minimax_h3"));
    assert_eq!(minimax_h3_engine_id("minimax_h3_ref"), Some("minimax_h3"));
    for outside in ["mochi_1", "wan_2_2", "krea_realtime_14b", "minimax_h4"] {
        assert_eq!(
            minimax_h3_engine_id(outside),
            None,
            "{outside} is outside the family — a broader match would steal it from its own arm"
        );
    }
}

/// The conditioning SHAPE must agree with the catalog entry's DiT partition (sc-19508).
///
/// This is the "would FAIL if the wrong partition were resolved" acceptance criterion, against the
/// mechanism that exists. `transformer/` and `transformer_ref/` ship the same `config.json` and the
/// same 638 tensor names — only the values differ — so a request that lands on the wrong one RUNS
/// and returns plausible video. There is no error to catch downstream; the shape check is the only
/// thing between a catalog id and a silently-wrong 18.78 GB checkpoint.
///
/// Every refusal is asserted on its own wording, never `is_err()`.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_refuses_a_shape_that_would_load_the_other_partition() {
    use crate::video_jobs::minimax_h3::minimax_h3_validate_partition;

    // The shapes that are CORRECT for their entry — the discriminating half. Without these the
    // whole test would pass against a validator hard-wired to refuse everything.
    for (model, extra) in [
        ("minimax_h3", json!({})),
        ("minimax_h3", json!({ "sourceAssetId": "a" })),
        (
            "minimax_h3",
            json!({ "sourceAssetId": "a", "lastFrameAssetId": "b" }),
        ),
        ("minimax_h3", json!({ "lastFrameAssetId": "b" })),
        ("minimax_h3_ref", json!({ "referenceAssetIds": ["r1"] })),
        (
            "minimax_h3_ref",
            json!({ "referenceAssetIds": ["r1"], "referenceAudioAssetIds": ["a1"] }),
        ),
    ] {
        let req = minimax_h3_request(model, extra);
        assert!(
            minimax_h3_validate_partition(&req).is_ok(),
            "{model}: this shape belongs to the entry it was submitted against and must be admitted"
        );
    }

    // A reference on the BASE entry would resolve ref2va and denoise on `transformer_ref/`.
    let wrong_partition = minimax_h3_request("minimax_h3", json!({ "referenceAssetIds": ["r1"] }));
    let message = minimax_h3_validate_partition(&wrong_partition)
        .expect_err("a reference on the base entry must be refused")
        .to_string();
    assert!(
        message.contains("minimax_h3_ref"),
        "the refusal must name the entry that DOES serve references: {message}"
    );

    // A keyframe on the REFERENCE entry would resolve fl2va and denoise on `transformer/`.
    let wrong_way = minimax_h3_request("minimax_h3_ref", json!({ "sourceAssetId": "a" }));
    let message = minimax_h3_validate_partition(&wrong_way)
        .expect_err("a keyframe-only payload on the reference entry must be refused")
        .to_string();
    assert!(
        message.contains("at least one reference"),
        "the refusal must say what the reference entry actually needs: {message}"
    );

    // Both at once is a hard error upstream too (`MiniMaxH3Task::resolve`); refused here so the
    // user gets a SceneWorks-worded reason before a 53 GB text encoder is mapped.
    let both = minimax_h3_request(
        "minimax_h3_ref",
        json!({ "sourceAssetId": "a", "referenceAssetIds": ["r1"] }),
    );
    let message = minimax_h3_validate_partition(&both)
        .expect_err("keyframes AND references are two different tasks")
        .to_string();
    assert!(
        message.contains("both keyframes and references"),
        "the refusal must name the collision: {message}"
    );

    // Audio-only leaves the visual stream unconditioned — upstream's `before_encoder.py` raises on
    // `set(kinds) == {"audio"}` because an audio reference never reaches the reference conditioner.
    // Refused here first, before any load. sc-19574 lifted the RULE into
    // `sceneworks_core::video_request::classify_reference_set`, which the API and the MCP tool read
    // too, so this asserts the worker's end of a decision the three now share rather than the only
    // layer that held it.
    let audio_only = minimax_h3_request(
        "minimax_h3_ref",
        json!({ "referenceAudioAssetIds": ["a1"] }),
    );
    let message = minimax_h3_validate_partition(&audio_only)
        .expect_err("an audio-only reference set must be refused")
        .to_string();
    assert!(
        message.contains("audio-only"),
        "the refusal must name the shape: {message}"
    );
    // WHICH refusal: a reference-free request hits a DIFFERENT arm with a different reason, and an
    // `is_err()`-shaped assertion could not tell them apart. Both are `InvalidPayload`, so the
    // message is the only discriminator.
    let none_at_all = minimax_h3_request("minimax_h3_ref", json!({}));
    let message = minimax_h3_validate_partition(&none_at_all)
        .expect_err("a reference-free r2v request must be refused")
        .to_string();
    assert!(
        message.contains("requires at least one reference") && !message.contains("audio-only"),
        "an empty reference set must report the empty-set reason, not the audio one: {message}"
    );
    // …and an image alongside the same audio is accepted, so the audio list is a companion rather
    // than a disqualifier. Without this leg the assertion above would pass for a guard that
    // refused every request carrying audio at all.
    let image_and_audio = minimax_h3_request(
        "minimax_h3_ref",
        json!({ "referenceAssetIds": ["r1"], "referenceAudioAssetIds": ["a1"] }),
    );
    minimax_h3_validate_partition(&image_and_audio)
        .expect("an image + audio reference set is the shape Ref2VA serves");

    // 🔴 THIS LEG WAS AN `expect_err` UNTIL sc-18650. It pinned a blanket "video references are not
    // renderable in this build" refusal that outlived both of its premises: sc-19721's pin bump made
    // `Conditioning::ReferenceVideo` and the engine's advertisement of it real, and this story built
    // the SceneWorks half — `resolve_minimax_h3_clip_conditioning` decodes a clip into frames, the
    // rate they carry, and the clip's own soundtrack. The capability is what is pinned now.
    //
    // The shape gate must stay SILENT about clips: everything a clip can get wrong is knowable only
    // from the asset, so it is refused by the decode (which still runs before any weight is read),
    // not guessed at here. See `minimax_h3_reference_clip_shape_refusals`.
    let clips = minimax_h3_request(
        "minimax_h3_ref",
        json!({ "referenceAssetIds": ["r1"], "sourceClipAssetIds": ["c1"] }),
    );
    minimax_h3_validate_partition(&clips)
        .expect("image + clip is a renderable Ref2VA set since sc-18650");
    // …and a CLIP-ONLY set too: `classify_reference_set` counts a clip as a visual reference, so a
    // clip alone conditions the visual stream and is not the audio-only shape.
    let clips_only = minimax_h3_request("minimax_h3_ref", json!({ "sourceClipAssetIds": ["c1"] }));
    minimax_h3_validate_partition(&clips_only).expect("a clip alone conditions the visual stream");
    // The clip lists still belong to the REFERENCE partition. The base entry has no reference
    // conditioning at all, and a clip must not be the one reference kind that sneaks past that.
    let base_with_clip = minimax_h3_request("minimax_h3", json!({ "sourceClipAssetIds": ["c1"] }));
    let message = minimax_h3_validate_partition(&base_with_clip)
        .expect_err("the base checkpoint has no reference conditioning")
        .to_string();
    assert!(
        message.contains("minimax_h3_ref"),
        "the refusal must point at the entry that does load the reference partition: {message}"
    );
    // A clip alongside a keyframe is STILL refused: fl2va and ref2va are different checkpoints and
    // the engine refuses `(keyframes, references)` outright.
    let clip_and_keyframe = minimax_h3_request(
        "minimax_h3_ref",
        json!({ "sourceAssetId": "k1", "sourceClipAssetIds": ["c1"] }),
    );
    let message = minimax_h3_validate_partition(&clip_and_keyframe)
        .expect_err("keyframes and references are different tasks")
        .to_string();
    assert!(
        message.contains("keyframes and references"),
        "the refusal must name the two-task collision: {message}"
    );
}

/// The shape refusals a reference clip still earns — and why each one is genuinely unrenderable
/// rather than merely unbuilt (sc-18650).
///
/// Both are the ENGINE's own rules, moved to the first layer that can see the evidence. The frame
/// floor otherwise fires inside `encode_prompt_ref2va` with the 66.7 GB conditioner already mapped;
/// the aspect bound otherwise fires inside `Ref2VaReferences::new` after every clip in the request
/// has been decoded. Neither is a new gate.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_reference_clip_shape_refusals() {
    use crate::video_jobs::minimax_h3::{
        minimax_h3_validate_reference_clip, MINIMAX_H3_MIN_REFERENCE_CLIP_FRAMES,
    };
    let frame = |width: u32, height: u32| Image {
        width,
        height,
        pixels: vec![0; (width * height * 3) as usize],
    };
    let clip = |width: u32, height: u32, count: usize| vec![frame(width, height); count];

    // The floor is DERIVED: 24 fps sampled at 2 fps merges in groups of 2, so the second sampled
    // frame sits at index 12 and the clip must reach it. A literal here would not notice a rate
    // change; re-deriving it is the point.
    assert_eq!(
        MINIMAX_H3_MIN_REFERENCE_CLIP_FRAMES, 13,
        "round((2 - 1) * 24 / 2) + 1 = 13 frames, 0.5417 s"
    );

    minimax_h3_validate_reference_clip("minimax_h3_ref", "c1", &clip(1280, 720, 13))
        .expect("exactly the floor is renderable — the bound is inclusive");

    let message = minimax_h3_validate_reference_clip("minimax_h3_ref", "c1", &clip(1280, 720, 12))
        .expect_err("one frame under the floor cannot fill a merged conditioner group")
        .to_string();
    assert!(
        message.contains("12 frames") && message.contains("13 frames"),
        "the refusal must state what was supplied and what is needed: {message}"
    );
    assert!(
        message.contains("No output was produced"),
        "a pre-render refusal must say nothing was rendered: {message}"
    );

    let message = minimax_h3_validate_reference_clip("minimax_h3_ref", "c1", &[])
        .expect_err("an undecodable clip has nothing to condition on")
        .to_string();
    assert!(
        message.contains("no decodable frames"),
        "an empty decode must report itself as such, not as a short clip: {message}"
    );

    // 1:4 to 4:1, either way up. `4.0` exactly is inside; past it the engine's canvas resolver has
    // no size to give.
    minimax_h3_validate_reference_clip("minimax_h3_ref", "c1", &clip(2048, 512, 24))
        .expect("4:1 is the widest the model reads a reference at");
    minimax_h3_validate_reference_clip("minimax_h3_ref", "c1", &clip(512, 2048, 24))
        .expect("1:4 is the tallest");
    for (w, h) in [(2049u32, 512u32), (512, 2049)] {
        let message = minimax_h3_validate_reference_clip("minimax_h3_ref", "c1", &clip(w, h, 24))
            .expect_err("outside 1:4..4:1 there is no canvas")
            .to_string();
        assert!(
            message.contains("1:4 to 4:1") && message.contains(&format!("{w}x{h}")),
            "the refusal must name the bound and the shape: {message}"
        );
    }
}

/// The extraction chain, which is where "a reference does not bind the canvas" is either honored or
/// silently broken (sc-18650).
///
/// Everything asserted here is invisible in a rendered clip: a padded reference still renders, an
/// upscaled one still renders, a reference resampled to the request's fps still renders. The filter
/// string is the only place these decisions exist.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_reference_clip_filter_never_pads_or_upscales() {
    use crate::video_jobs::minimax_h3::{
        minimax_h3_reference_clip_filter, MINIMAX_H3_CANVAS_MAX_PIXELS,
        MINIMAX_H3_CANVAS_SHORT_EDGE, MINIMAX_H3_REFERENCE_CLIP_FPS,
    };
    let filter = minimax_h3_reference_clip_filter(
        MINIMAX_H3_REFERENCE_CLIP_FPS,
        MINIMAX_H3_CANVAS_SHORT_EDGE,
        MINIMAX_H3_CANVAS_MAX_PIXELS,
    );

    assert_eq!(
        MINIMAX_H3_REFERENCE_CLIP_FPS, 24,
        "the engine resamples every reference onto its own 24 fps"
    );
    assert!(
        filter.starts_with("fps=24,"),
        "the clip is put ON the engine's own rate here, so the `fps` the conditioning declares is \
         the rate the frames actually carry: {filter}"
    );
    assert!(
        !filter.contains("pad="),
        "a reference does NOT bind the generated canvas, so letterbox bars added here would be \
         conditioned on as picture — this is exactly where the Wan-VACE / LTX clip readers differ, \
         and copying their recipe is the easy mistake: {filter}"
    );
    assert!(
        !filter.contains("force_original_aspect_ratio"),
        "`decrease` caps the LONG edge, which would hand the engine a clip below its own canvas \
         for it to upscale back: {filter}"
    );
    assert!(
        filter.contains("min(iw,768)") && filter.contains("min(ih,768)"),
        "the SHORT edge is capped at the engine's canvas short edge and never scaled up: {filter}"
    );

    // The mirrored budget is the engine's own, read out of the pinned bundle rather than trusted as
    // a literal — the same tie `pinned_engine_geometry` makes for the manifest's `maxPixels`.
    assert_eq!(
        MINIMAX_H3_CANVAS_MAX_PIXELS,
        runtime_macos::providers::minimax_h3::pipeline::CANVAS_MAX_PIXELS,
        "the extraction's area bound must be the canvas budget the pinned engine actually enforces"
    );

    // The SHORT edge alone does not bound the picture. Past `max_pixels / short_edge²` = 1.75:1 the
    // area is the binding term, and a cinemascope clip decoded on the short-edge rule alone
    // materializes well above the canvas the engine then refits it to.
    assert!(
        filter.contains("sqrt(1032192*ih/iw)") && filter.contains("sqrt(1032192*iw/ih)"),
        "the area budget must be in the scale expression on BOTH orientations: {filter}"
    );

    // The same arithmetic the filter string spells, so the two cannot drift: for a landscape source
    // the constrained axis is the height, `min(ih, short_edge, sqrt(max_pixels * ih / iw))`, and the
    // width follows the preserved aspect ratio on the `-1` axis. Truncated, because ffmpeg's scale
    // expressions evaluate to integers.
    let budget = u64::from(MINIMAX_H3_CANVAS_MAX_PIXELS);
    let decoded = |iw: f64, ih: f64| -> (u64, u64) {
        let short = f64::from(MINIMAX_H3_CANVAS_SHORT_EDGE);
        let area = f64::from(MINIMAX_H3_CANVAS_MAX_PIXELS);
        if iw >= ih {
            let h = ih.min(short).min((area * ih / iw).sqrt()).floor();
            ((h * iw / ih).floor() as u64, h as u64)
        } else {
            let w = iw.min(short).min((area * iw / ih).sqrt()).floor();
            (w as u64, (w * ih / iw).floor() as u64)
        }
    };

    // 2.39:1 — a scope master. The short-edge rule alone gives 1836x768 = 1_410_048 px, 37% over
    // the engine's budget; with the area term the decode lands inside it.
    let (w, h) = decoded(2560.0, 1072.0);
    assert!(
        w * h <= budget,
        "a 2.39:1 source must decode inside the engine's canvas budget, got {w}x{h} = {} px",
        w * h
    );
    assert!(
        h < u64::from(MINIMAX_H3_CANVAS_SHORT_EDGE),
        "past 1.75:1 the AREA is the binding bound, not the short edge: {h}"
    );

    // 16:9 is already over budget at a 768 short edge (768 x 1365), so the area term binds there
    // too — this is the common case, not an exotic one.
    let (w, h) = decoded(1920.0, 1080.0);
    assert!(
        w * h <= budget && h < u64::from(MINIMAX_H3_CANVAS_SHORT_EDGE),
        "16:9 must also land inside the budget: {w}x{h}"
    );

    // At or below 1.75:1 the short edge still binds, and nothing is scaled UP.
    assert_eq!(
        decoded(1344.0, 768.0),
        (1344, 768),
        "exactly the budget at exactly the short edge must pass through untouched"
    );
    assert_eq!(
        decoded(320.0, 240.0),
        (320, 240),
        "a source below the canvas is NEVER upscaled here — the engine's own resolver does that"
    );

    // Portrait is the same rule the other way up.
    let (w, h) = decoded(1072.0, 2560.0);
    assert!(
        w * h <= budget && w < u64::from(MINIMAX_H3_CANVAS_SHORT_EDGE),
        "the portrait branch must carry the identical bound: {w}x{h}"
    );
}

/// A blank `sourceClipAssetIds` entry is refused rather than turned into a path component.
///
/// Deliberately a DIRECT call: `string_list` drops blank entries at parse
/// (`parses_mv2v_and_ads2v_multi_source_fields`), so no HTTP payload can reach this refusal and no
/// payload-level test can exercise it. It guards the producers that never touch that parser — a
/// replayed job row, a hand-built `VideoRequest` — where an empty id resolves to the project
/// directory rather than to a clip.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_blank_clip_asset_id_is_refused() {
    use crate::video_jobs::minimax_h3::minimax_h3_clip_asset_id;

    assert_eq!(
        minimax_h3_clip_asset_id("minimax_h3_ref", "  clip-a  ").expect("a real id passes"),
        "clip-a",
        "the id is trimmed on the way through, so a padded id is not a distinct asset"
    );

    for blank in ["", "   ", "\t\n"] {
        let message = minimax_h3_clip_asset_id("minimax_h3_ref", blank)
            .expect_err("a blank id names no asset")
            .to_string();
        assert!(
            message.contains("sourceClipAssetIds") && message.contains("blank"),
            "the refusal must name the field and the fault: {message}"
        );
        assert!(
            message.starts_with("minimax_h3_ref:"),
            "every refusal in this arm leads with the model id: {message}"
        );
    }
}

/// Whether a clip carries a soundtrack is read off the extraction's own stderr — INPUT streams only.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_clip_audio_detection_reads_the_input_section() {
    use crate::video_jobs::minimax_h3::minimax_h3_clip_input_has_audio;
    let with_audio = "Input #0, mov,mp4,m4a, from 'clip.mp4':\n  \
        Stream #0:0[0x1](und): Video: h264 (High), yuv420p, 1920x1080, 30 fps\n  \
        Stream #0:1[0x2](und): Audio: aac (LC), 48000 Hz, stereo, fltp, 128 kb/s\n\
        Output #0, image2, to 'ref_%05d.png':\n  Stream #0:0: Video: png, rgb24\n";
    assert!(minimax_h3_clip_input_has_audio(with_audio));

    let silent = "Input #0, mov,mp4,m4a, from 'clip.mp4':\n  \
        Stream #0:0[0x1](und): Video: h264 (High), yuv420p, 1920x1080, 30 fps\n\
        Output #0, image2, to 'ref_%05d.png':\n  Stream #0:0: Video: png, rgb24\n";
    assert!(
        !minimax_h3_clip_input_has_audio(silent),
        "a silent source must condition on motion alone rather than send ffmpeg after a stream \
         that is not there"
    );

    // The OUTPUT section is not evidence about the source. Today nothing writes audio out of this
    // chain, so a whole-buffer parser would pass — and would start lying the moment one did.
    let audio_only_in_output = "Input #0, mov,mp4,m4a, from 'clip.mp4':\n  \
        Stream #0:0[0x1](und): Video: h264 (High), yuv420p, 1920x1080, 30 fps\n\
        Output #0, wav, to 'out.wav':\n  Stream #0:0: Audio: pcm_s16le, 32000 Hz, stereo\n";
    assert!(
        !minimax_h3_clip_input_has_audio(audio_only_in_output),
        "an OUTPUT audio stream says nothing about whether the SOURCE carried one"
    );
}

/// Frame order survives the extraction — the one property of a motion reference that is completely
/// invisible in the rendered output when it is wrong (sc-18650).
///
/// The zero-padded `%05d` pattern is what makes the lexical `paths.sort()` the numeric one. Written
/// against a real on-disk sequence rather than a mocked one because the collision the padding
/// prevents (`ref_10.png` before `ref_2.png`) only exists in the filesystem.
#[cfg(target_os = "macos")]
#[tokio::test]
async fn minimax_h3_reference_clip_frames_keep_source_order() {
    // A held `tempfile` guard, never a hand-built path under the shared temp root: the name is
    // unique per CALL (a pid is not — a run landing on a recycled pid inherits leftovers) and the
    // cleanup rides on `Drop`, so it survives the panic of a failing assertion below. This is the
    // shape `no_test_fixture_builds_a_path_under_the_shared_temp_root` enforces (sc-17707).
    let guard = tempfile::Builder::new()
        .prefix("sw_mm_h3_ref_order_")
        .tempdir()
        .expect("fixture dir");
    let dir = guard.path().to_path_buf();
    // Twelve frames, so the numbering crosses the 9 -> 10 boundary an unpadded pattern reorders.
    for index in 0..12u8 {
        let image = image::RgbImage::from_pixel(2, 2, image::Rgb([index, index, index]));
        image
            .save_with_format(
                dir.join(format!("ref_{index:05}.png")),
                image::ImageFormat::Png,
            )
            .expect("fixture frame");
    }
    let frames = crate::video_jobs::minimax_h3::minimax_h3_load_reference_frames(dir.clone())
        .await
        .expect("frames load");
    assert_eq!(
        frames.iter().map(|f| f.pixels[0]).collect::<Vec<_>>(),
        (0..12u8).collect::<Vec<_>>(),
        "the decoded frames must be in clip order — a shuffled motion reference still renders a \
         plausible clip, so nothing downstream would notice"
    );
}

/// Keyframes anchor the FIRST and LAST frame, and references keep the caller's order (sc-19508).
///
/// Both are invisible in the output when wrong. A keyframe at any index other than the two ends is
/// a hard engine reject; a reference list in the wrong order changes the `<Picture i>` labels and
/// the shared rotary clock, so the render silently differs.
///
/// The last anchor is the EXPLICIT `frames - 1` (sc-26691): before the shared keyframe contract
/// (inference #1405) the Candle engine clamped a negative `frame_idx` to `0`, so the old `-1`
/// became a second FIRST anchor and the first CUDA `first_last_frame` campaign case (run
/// 41303430895) failed with "both keyframes anchor First". Compiled on the Candle lane too — this test was macOS-only, so the one
/// backend that misread `-1` never ran it.
#[cfg(native_lane)]
#[test]
fn minimax_h3_conditioning_anchors_and_reference_order() {
    use crate::video_jobs::minimax_h3::minimax_h3_conditioning;
    // The real campaign request: 1344x768, 24 fps, duration 5.1667 s -> 124 frames (17n + 5).
    const FRAMES: u32 = 124;
    let image = |tag: u8| Image {
        width: 2,
        height: 2,
        pixels: vec![tag; 12],
    };
    let anchors = |c: &[Conditioning]| -> Vec<i32> {
        c.iter()
            .filter_map(|c| match c {
                Conditioning::Keyframe { frame_idx, .. } => Some(*frame_idx),
                _ => None,
            })
            .collect()
    };

    assert!(
        minimax_h3_conditioning(FRAMES, None, None, Vec::new(), Vec::new(), Vec::new()).is_empty(),
        "t2va conditions on nothing"
    );
    assert_eq!(
        anchors(&minimax_h3_conditioning(
            FRAMES,
            Some(image(1)),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new()
        )),
        vec![0],
        "a first frame alone anchors index 0"
    );
    assert_eq!(
        anchors(&minimax_h3_conditioning(
            FRAMES,
            None,
            Some(image(2)),
            Vec::new(),
            Vec::new(),
            Vec::new()
        )),
        vec![123],
        "a last frame alone anchors the explicit last index, frames - 1"
    );
    let both = minimax_h3_conditioning(
        FRAMES,
        Some(image(1)),
        Some(image(2)),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    assert_eq!(
        anchors(&both),
        vec![0, 123],
        "first_last_frame is TWO anchors, one at each end — the same list at the same index would \
         be refused as two keyframes on one end"
    );
    // The images must land on the anchors they were given for, not merely be present.
    let Conditioning::Keyframe { image: first, .. } = &both[0] else {
        panic!("the first conditioning entry is a keyframe");
    };
    assert_eq!(
        first.pixels[0], 1,
        "the FIRST-frame asset must be the one anchored at index 0"
    );

    // Reference order: images, then video clips, then audio — the order the engine's own
    // `request_references` walks the variants in, and the only one the three separate payload lists
    // can express. Tagged pixels/samples make a re-ordering visible; a length check alone would
    // pass against a shuffled list.
    let track = |tag: f32| gen_core::AudioTrack {
        samples: vec![tag],
        sample_rate: 32_000,
        channels: 2,
        stems: Vec::new(),
    };
    let audio = |tag: f32| Conditioning::ReferenceAudio {
        audio: track(tag),
        strength: None,
    };
    let clip = |tag: u8, sound: Option<f32>| Conditioning::ReferenceVideo {
        frames: vec![image(tag)],
        fps: 24.0,
        audio: sound.map(track),
    };
    let refs = minimax_h3_conditioning(
        FRAMES,
        None,
        None,
        vec![image(7), image(8), image(9)],
        vec![clip(20, None), clip(21, Some(0.75))],
        vec![audio(0.25), audio(0.5)],
    );
    let order: Vec<String> = refs
        .iter()
        .map(|c| match c {
            Conditioning::Reference { image, .. } => format!("i{}", image.pixels[0]),
            Conditioning::ReferenceVideo { frames, .. } => format!("v{}", frames[0].pixels[0]),
            Conditioning::ReferenceAudio { audio, .. } => format!("a{}", audio.samples[0]),
            other => format!("unexpected:{other:?}"),
        })
        .collect();
    assert_eq!(
        order,
        vec!["i7", "i8", "i9", "v20", "v21", "a0.25", "a0.5"],
        "reference order is semantic — images, then clips, then audio, each in submission order"
    );
    // A video reference's OWN soundtrack rides the `ReferenceVideo` variant and must NOT be split
    // out into a standalone `ReferenceAudio`: that would be a different request (its own rotary
    // slot, and one of the three standalone audio-reference cap slots a clip's own soundtrack does
    // not consume). The split would be invisible in `order` above, which sees only the variant.
    let Conditioning::ReferenceVideo { audio: carried, .. } = &refs[4] else {
        panic!("the second clip is a video reference");
    };
    assert_eq!(
        carried.as_ref().map(|a| a.samples[0]),
        Some(0.75),
        "a clip's soundtrack stays ON the clip"
    );
    assert_eq!(
        refs.iter()
            .filter(|c| matches!(c, Conditioning::ReferenceAudio { .. }))
            .count(),
        2,
        "the clip's soundtrack must not have become a third standalone audio reference"
    );
}

/// Every MiniMax-H3 keyframe index must land on an end BOTH engines read the same way (sc-26691).
///
/// Since inference #1405 both engines resolve keyframes through ONE shared contract,
/// `gen_core_h3::h3_keyframe::resolve_keyframe_slots` — so this checks the worker's indices against
/// that very function (via `validate_minimax_h3_keyframes`) instead of a hand-written mirror of one
/// engine's rule: an index it accepts is honoured identically on Candle and MLX.
#[cfg(native_lane)]
#[test]
fn minimax_h3_first_last_anchors_resolve_to_distinct_ends_under_the_shared_contract() {
    use crate::video_jobs::minimax_h3::{
        minimax_h3_conditioning, minimax_h3_last_frame_index, validate_minimax_h3_keyframes,
    };
    use gen_core_h3::h3_keyframe::{KeyframeAnchor, KeyframeSlots};
    let image = |tag: u8| Image {
        width: 2,
        height: 2,
        pixels: vec![tag; 12],
    };
    let keyframe = |frame_idx: i32| Conditioning::Keyframe {
        image: image(1),
        frame_idx,
        strength: 1.0,
    };
    // 124 is the campaign's 5.1667 s @ 24 fps request; 22 and 243 are other `17n + 5` counts (a
    // short clip and a ~10 s one), so the index is not accidentally right for one count only.
    for frames in [22_u32, 124, 243] {
        let both = minimax_h3_conditioning(
            frames,
            Some(image(1)),
            Some(image(2)),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            validate_minimax_h3_keyframes(&both, frames).expect("first+last resolves"),
            KeyframeSlots {
                first: Some(0),
                last: Some(1)
            },
            "{frames} frames"
        );
        let last_only = minimax_h3_conditioning(
            frames,
            None,
            Some(image(2)),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            validate_minimax_h3_keyframes(&last_only, frames)
                .expect("last-only resolves")
                .anchors(),
            vec![KeyframeAnchor::Last],
            "a last-frame-only request anchors the LAST frame, never the first ({frames} frames)"
        );
    }
    // Under the shared contract -1 is the LAST frame too (the old Candle clamp read it as FIRST).
    assert_eq!(
        validate_minimax_h3_keyframes(&[keyframe(0), keyframe(-1)], 124)
            .unwrap()
            .anchors(),
        vec![KeyframeAnchor::First, KeyframeAnchor::Last]
    );
    // Interior, out-of-range, other negative and duplicate anchors are refused, never clamped.
    for (idxs, needle) in [
        (vec![0, 60], "interior"),
        (vec![0, 124], "out of range"),
        (vec![-2], "negative"),
        (vec![0, 0], "same end"),
        (vec![123, -1], "same end"),
    ] {
        let conditioning: Vec<Conditioning> = idxs.iter().map(|&i| keyframe(i)).collect();
        let error = validate_minimax_h3_keyframes(&conditioning, 124).unwrap_err();
        assert!(
            error.starts_with("MiniMax-H3 keyframe: ") && error.contains(needle),
            "{idxs:?}: {error}"
        );
    }
    assert!(
        validate_minimax_h3_keyframes(&[], 124).unwrap().is_empty(),
        "no keyframes is t2va/ref2va, not an error"
    );
    assert_eq!(minimax_h3_last_frame_index(124), 123);
    assert_eq!(minimax_h3_last_frame_index(1), 0);
    assert_eq!(
        minimax_h3_last_frame_index(0),
        0,
        "saturates, never wraps to -1"
    );
    assert_eq!(
        minimax_h3_last_frame_index(u32::MAX),
        i32::MAX,
        "saturates, never wraps negative"
    );
}

/// The recorded task follows the CONDITIONING, which is what the engine derives the partition from.
#[cfg(native_lane)]
#[test]
fn minimax_h3_task_is_derived_from_the_conditioning() {
    use crate::video_jobs::minimax_h3::{minimax_h3_conditioning, minimax_h3_task};
    let image = Image {
        width: 2,
        height: 2,
        pixels: vec![0; 12],
    };
    assert_eq!(
        minimax_h3_task(&minimax_h3_conditioning(
            124,
            None,
            None,
            Vec::new(),
            Vec::new(),
            Vec::new()
        )),
        "t2va"
    );
    assert_eq!(
        minimax_h3_task(&minimax_h3_conditioning(
            124,
            Some(image.clone()),
            None,
            Vec::new(),
            Vec::new(),
            Vec::new()
        )),
        "fl2va"
    );
    assert_eq!(
        minimax_h3_task(&minimax_h3_conditioning(
            124,
            None,
            None,
            vec![image.clone()],
            Vec::new(),
            Vec::new()
        )),
        "ref2va",
        "a reference set denoises on transformer_ref/ — the asset record is the only place a \
         wrong-partition render is visible after the fact"
    );
    // A CLIP-ONLY reference set is the same partition, and `minimax_h3_task` had no
    // `ReferenceVideo` arm while the variant could not be built (sc-18650). Without this leg the
    // record would read `t2va` for a render that denoised on `transformer_ref/` — a wrong-partition
    // claim in the one field whose job is to say which checkpoint ran.
    assert_eq!(
        minimax_h3_task(&minimax_h3_conditioning(
            124,
            None,
            None,
            Vec::new(),
            vec![Conditioning::ReferenceVideo {
                frames: vec![image],
                fps: 24.0,
                audio: None,
            }],
            Vec::new()
        )),
        "ref2va",
        "a clip-only reference set is still ref2va"
    );
}

/// A tier is loadable only with BOTH DiT partitions, and the error names the missing half.
///
/// `mlx_tier_completeness`'s two predicates are independent BY DESIGN so the Model Manager can
/// report each catalog entry honestly. The ENGINE's `load` probes `transformer/config.json` AND
/// `transformer_ref/config.json` on every load regardless of task, so a one-partition install
/// reports "installed" in the UI and cannot render. This resolver is where that gap is closed.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_tier_resolution_requires_both_dit_partitions() {
    use crate::video_jobs::minimax_h3::{
        resolve_minimax_h3_load, MINIMAX_H3_BASE_DIR_ENV, MINIMAX_H3_TIER_DIR_ENV,
    };
    let base = minimax_h3_base_root("minimax_h3_base_");
    let req = minimax_h3_request("minimax_h3", json!({}));
    let settings = Settings {
        data_dir: base.path().join("unused-data-dir"),
        ..offline_settings()
    };

    let resolve = |tier_root: &Path| {
        crate::test_env::temp_env_vars(
            &[
                (
                    MINIMAX_H3_TIER_DIR_ENV,
                    tier_root.to_str().expect("utf-8 tier root"),
                ),
                (
                    MINIMAX_H3_BASE_DIR_ENV,
                    base.path().to_str().expect("utf-8 base root"),
                ),
            ],
            || resolve_minimax_h3_load(&settings, &req),
        )
    };

    // Both partitions ⇒ resolves, and points at the BASE partition dir (the provider swings to its
    // `transformer_ref` sibling for a ref2va render).
    let complete = minimax_h3_tier_root("mm_both_", &["q4"], &["transformer", "transformer_ref"]);
    let load = resolve(complete.path()).expect("a complete q4 tier resolves");
    assert_eq!(load.tier, "q4");
    assert_eq!(load.quant, Some(Quant::Q4));
    assert_eq!(load.dit_dir, complete.path().join("q4").join("transformer"));
    assert_eq!(
        load.root,
        base.path(),
        "spec.weights is the UPSTREAM root — the shared components live there, not in the tier repo"
    );

    // Base partition only — the `minimax_h3` download without `minimax_h3_ref`.
    let base_only = minimax_h3_tier_root("mm_base_", &["q4"], &["transformer"]);
    let message = resolve(base_only.path())
        .expect_err("one partition is not a loadable tier")
        .to_string();
    assert!(
        message.contains("only one of the two MiniMax-H3 DiT partitions"),
        "the error must say which half is missing rather than 'not downloaded': {message}"
    );

    // Reference partition only — the mirror case, so the message is not accidentally one-sided.
    let ref_only = minimax_h3_tier_root("mm_ref_", &["q4"], &["transformer_ref"]);
    let message = resolve(ref_only.path())
        .expect_err("one partition is not a loadable tier")
        .to_string();
    assert!(
        message.contains("only one of the two MiniMax-H3 DiT partitions"),
        "the reference-only install must get the same actionable error: {message}"
    );

    // Nothing installed at all is a DIFFERENT message — "download the tier", not "you have half".
    let empty = tempfile::Builder::new()
        .prefix("mm_empty_")
        .tempdir()
        .expect("temp dir");
    let message = resolve(empty.path())
        .expect_err("an empty tier root does not resolve")
        .to_string();
    assert!(
        message.contains("no complete MiniMax-H3 tier found"),
        "an empty install must not be reported as a torn one: {message}"
    );
}

/// sc-19558 — **a shared probe that is missing is refused BY NAME**, one probe at a time, with the
/// probe's DIRECTORY left in place.
///
/// 🔴 THE DIRECTORY STAYS. That is the whole defect: an interrupted co-requisite download leaves
/// `vae/` (or `tokenizer/`, or the packed `q4/text_encoder/`) present and empty, so the sc-19573
/// `is_dir()` floor read the install COMPLETE and the failure moved into the engine, past the only
/// layer that could name it. Every mutation below is `remove_file`, and the parent directory is
/// asserted to survive, so a regression to a directory probe cannot pass this test.
///
/// Deleting all of them at once would prove the SET is gated, not each member: a gate that checked
/// only `vae/config.json` would pass that and still admit a snapshot with no tokenizer. The control
/// resolve after each restore is equally load-bearing — without it a resolver that refused
/// unconditionally would sweep clean.
///
/// Driven off `minimax_h3_shared_probe_paths` at the root the TIER resolves to (sc-19573), so the
/// two probes that live under `<tier>/q4/text_encoder` are swept as well as the six under the
/// upstream snapshot. A list restated here would drift from the gate the same way the catalog
/// drifted from the loader.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_resolution_names_each_missing_shared_probe() {
    use crate::video_jobs::minimax_h3::{
        resolve_minimax_h3_load, MINIMAX_H3_BASE_DIR_ENV, MINIMAX_H3_TIER_DIR_ENV,
    };
    let base = minimax_h3_base_root("mm_probe_base_");
    let req = minimax_h3_request("minimax_h3", json!({}));
    let settings = Settings {
        data_dir: base.path().join("unused-data-dir"),
        ..offline_settings()
    };
    let tier = minimax_h3_tier_root(
        "mm_probe_tier_",
        &["q4"],
        &["transformer", "transformer_ref"],
    );
    let resolve = || {
        crate::test_env::temp_env_vars(
            &[
                (
                    MINIMAX_H3_TIER_DIR_ENV,
                    tier.path().to_str().expect("utf-8 tier root"),
                ),
                (
                    MINIMAX_H3_BASE_DIR_ENV,
                    base.path().to_str().expect("utf-8 base root"),
                ),
            ],
            || resolve_minimax_h3_load(&settings, &req),
        )
    };

    resolve().expect("the control: a complete base root and a complete q4 tier resolve");

    // `q4` is what an unqualified request resolves to, so this is the install the sweep describes.
    let probes = sceneworks_core::mlx_tier_completeness::minimax_h3_shared_probe_paths(
        base.path(),
        &sceneworks_core::mlx_tier_completeness::minimax_h3_text_encoder_dir(
            tier.path(),
            base.path(),
            "q4",
        ),
    );
    assert!(
        probes.len() >= 8,
        "the probe list collapsed to {} entries — a vacuous sweep proves nothing",
        probes.len()
    );
    // The packed text encoder must really be in the sweep, not merely assumed to be: it is the one
    // probe that lives outside the upstream snapshot.
    assert!(
        probes
            .iter()
            .any(|probe| probe.starts_with(tier.path().join("q4"))),
        "the q4 packed text encoder must be part of the shared floor: {probes:?}"
    );

    for probe in &probes {
        let parent = probe.parent().expect("a probe is a nested path").to_owned();
        let saved = std::fs::read(probe).expect("the fixture wrote every probed file");
        std::fs::remove_file(probe).expect("remove one probe");
        assert!(
            parent.is_dir(),
            "the mutation must leave {} behind — a directory probe would still pass",
            parent.display()
        );
        let message = resolve()
            .expect_err("a missing shared probe must be refused before the engine loads")
            .to_string();
        assert!(
            message.contains(&probe.display().to_string()),
            "the refusal must name `{}` rather than restating the whole list: {message}",
            probe.display()
        );
        std::fs::write(probe, saved).expect("restore the probe");
        resolve()
            .unwrap_or_else(|e| panic!("restoring `{}` must resolve again: {e}", probe.display()));
    }
}

/// sc-19120 / sc-19506 — a q4/q8 tier's PACKED text encoder is STAGED, and the dense upstream one
/// is the fallback rather than the default.
///
/// This closes a silent half-landing. sc-19120 published packed q4/q8 text encoders beside the DiT
/// tiers and declared them in the manifest as per-tier `coRequisite` rows, so the bytes downloaded —
/// but nothing put the directory on the `LoadSpec`, and `mlx-gen-minimax-h3::resolve_text_encoder_dir`
/// falls back to `<spec.weights>/text_encoder`, the UPSTREAM DENSE bf16 Qwen3-VL-32B. A q4 render
/// therefore still loaded the 53.07 GB dense conditioner: the largest component in the family, at
/// full width, on the tier a user picked precisely because bf16 does not fit.
///
/// Three cases: a tier WITH a packed TE stages it, a tier WITHOUT one is REFUSED by name, and a
/// TORN one — the directory present but the shard index missing, which is what an interrupted
/// download leaves behind and what sc-19517 found on the hosted `bf16/transformer/` — is refused by
/// name too, rather than staged for the provider to fail on.
///
/// ⚠️ CASES 1 AND 3 CHANGED SHAPE WHEN sc-19558 MET sc-19573, and the change is deliberate. sc-19506
/// made a q4 tier with no usable packed encoder FALL BACK to `<weights>/text_encoder`. sc-19573 made
/// the encoder's ROOT tier-dependent, and under that resolution a q4 install has no upstream
/// `text_encoder/` to fall back TO — the co-requisite row is `variant: "bf16"`-scoped. So the
/// fallback would have been to a path that is absent by design, producing a hard error inside the
/// engine on `text_encoder/config.json`; and where it did resolve, it would put a q4 render on the
/// 53 GB dense conditioner, which is the sc-19506 defect wearing a different hat. Refusing by name
/// is the only outcome that is both loadable-or-actionable.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_resolution_stages_the_packed_text_encoder_when_the_tier_ships_one() {
    use crate::video_jobs::minimax_h3::{
        resolve_minimax_h3_load, MINIMAX_H3_BASE_DIR_ENV, MINIMAX_H3_TIER_DIR_ENV,
    };
    let base = minimax_h3_base_root("mm_te_base_");
    let req = minimax_h3_request("minimax_h3", json!({}));
    let settings = Settings {
        data_dir: base.path().join("unused-data-dir"),
        ..offline_settings()
    };
    let resolve = |tier_root: &Path| {
        crate::test_env::temp_env_vars(
            &[
                (
                    MINIMAX_H3_TIER_DIR_ENV,
                    tier_root.to_str().expect("utf-8 tier root"),
                ),
                (
                    MINIMAX_H3_BASE_DIR_ENV,
                    base.path().to_str().expect("utf-8 base root"),
                ),
            ],
            || resolve_minimax_h3_load(&settings, &req),
        )
    };

    // The shipped shape: `config.json` + the shard index the rehost publishes for the component.
    let packed = minimax_h3_tier_root(
        "mm_te_packed_",
        &["q4"],
        &["transformer", "transformer_ref"],
    );
    let te = packed
        .path()
        .join("q4")
        .join(sceneworks_core::mlx_tier_completeness::MINIMAX_H3_TEXT_ENCODER_DIR);
    let load = resolve(packed.path()).expect("a complete q4 tier resolves");
    assert_eq!(
        load.text_encoder_dir,
        Some(te.clone()),
        "a q4 tier that ships a packed text encoder must stage it — an unstaged one means the q4 \
         render loads the 53 GB dense conditioner and the tier buys nothing on it"
    );

    // TORN: the directory exists, the index does not. Named, not silently swapped for a fallback.
    std::fs::remove_file(te.join("model.safetensors.index.json")).expect("remove te index");
    assert!(te.is_dir(), "the mutation must leave the directory behind");
    let message = resolve(packed.path())
        .expect_err("an interrupted packed-text-encoder download must not resolve")
        .to_string();
    assert!(
        message.contains(
            &te.join("model.safetensors.index.json")
                .display()
                .to_string()
        ),
        "the refusal must name the missing shard index: {message}"
    );

    // ABSENT ENTIRELY — a pre-sc-19120 install. Same refusal, naming the config this time.
    std::fs::remove_dir_all(&te).expect("drop the packed text encoder");
    let message = resolve(packed.path())
        .expect_err("a q4 tier with no packed text encoder must not resolve")
        .to_string();
    assert!(
        message.contains(&te.join("config.json").display().to_string()),
        "the refusal must name the packed encoder the q4 tier is supposed to ship: {message}"
    );
}

/// The shared components are a SEPARATE download from the tiers, and their absence says so.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_resolution_names_the_missing_shared_components() {
    use crate::video_jobs::minimax_h3::{
        resolve_minimax_h3_load, MINIMAX_H3_BASE_DIR_ENV, MINIMAX_H3_TIER_DIR_ENV,
    };
    let tiers = minimax_h3_tier_root("mm_shared_", &["q4"], &["transformer", "transformer_ref"]);
    // A base root holding every shared component DIRECTORY and not one of the files inside them —
    // the shape an interrupted co-requisite download leaves behind, and the shape the sc-19573
    // `is_dir()` floor certified as complete (sc-19558). `FL2VA/audio_vae/` is the case the
    // assertion below names, because its constructor documents live ONLY in the FL2VA sources.
    let base = tempfile::Builder::new()
        .prefix("mm_torn_base_")
        .tempdir()
        .expect("temp dir");
    for probe in minimax_h3_base_root_probes(base.path()) {
        std::fs::create_dir_all(probe.parent().expect("a probe is a nested path"))
            .expect("component dir");
    }
    let req = minimax_h3_request("minimax_h3", json!({}));
    let settings = Settings {
        data_dir: base.path().join("unused-data-dir"),
        ..offline_settings()
    };
    let message = crate::test_env::temp_env_vars(
        &[
            (
                MINIMAX_H3_TIER_DIR_ENV,
                tiers.path().to_str().expect("utf-8"),
            ),
            (
                MINIMAX_H3_BASE_DIR_ENV,
                base.path().to_str().expect("utf-8"),
            ),
        ],
        || resolve_minimax_h3_load(&settings, &req),
    )
    .expect_err("a torn shared install must not resolve")
    .to_string();
    assert!(
        message.contains("FL2VA/audio_vae"),
        "the error must name the component that is actually missing, since the tiers and the \
         shared components are separate downloads: {message}"
    );
}

/// sc-19573 — a PACKED-tier install has no upstream `text_encoder/`, and must still resolve.
///
/// sc-19120 made the Qwen3-VL-32B encoder a per-tier artifact: q4 and q8 read a packed copy hosted
/// beside the DiT tiers, and their catalog rows are `variant`-scoped, so a q4 install never fetches
/// the dense upstream component. The shared-completeness check probed `<base_root>/text_encoder`
/// unconditionally, which meant EVERY q4 and q8 install was refused before it reached the engine,
/// blaming the shared floor for a path that tier is correct not to have.
///
/// Asserted in both directions on purpose. A test that only proved q4 resolves would also pass if the
/// text encoder had simply stopped being checked at all — so the bf16 half below proves the probe is
/// still live, and the third block proves the packed encoder is load-bearing for q4 specifically.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_resolves_the_text_encoder_at_the_root_its_tier_actually_ships_it_in() {
    use crate::video_jobs::minimax_h3::{
        resolve_minimax_h3_load, MINIMAX_H3_BASE_DIR_ENV, MINIMAX_H3_TIER_DIR_ENV,
    };
    let tiers = minimax_h3_tier_root(
        "mm_te_",
        &["q4", "bf16"],
        &["transformer", "transformer_ref"],
    );
    let base = minimax_h3_base_root("mm_te_base_");
    let settings = Settings {
        data_dir: base.path().join("unused-data-dir"),
        ..offline_settings()
    };
    // `mlxQuantize: 0` is the bf16 (dense) request — `resolve_mlx_dense_quant` maps <= 0 to `None`,
    // which is what puts bf16 first in the tier order. Absent would mean q4.
    let resolve = |tier_root: &Path, base_root: &Path, quantize: i64| {
        let req = minimax_h3_request(
            "minimax_h3",
            json!({ "advanced": { "mlxQuantize": quantize } }),
        );
        crate::test_env::temp_env_vars(
            &[
                (
                    MINIMAX_H3_TIER_DIR_ENV,
                    tier_root.to_str().expect("utf-8 tier root"),
                ),
                (
                    MINIMAX_H3_BASE_DIR_ENV,
                    base_root.to_str().expect("utf-8 base root"),
                ),
            ],
            || resolve_minimax_h3_load(&settings, &req),
        )
    };

    // q4 with the upstream text encoder DELETED — the exact on-disk shape a q4 install produces.
    let q4_base = tempfile::Builder::new()
        .prefix("mm_te_q4_base_")
        .tempdir()
        .expect("temp dir");
    copy_dir_recursive(base.path(), q4_base.path());
    std::fs::remove_dir_all(
        q4_base
            .path()
            .join(sceneworks_core::mlx_tier_completeness::MINIMAX_H3_TEXT_ENCODER_DIR),
    )
    .expect("drop the upstream text encoder");
    let load = resolve(tiers.path(), q4_base.path(), 4)
        .expect("a q4 install with only the packed text encoder must resolve");
    assert_eq!(load.tier, "q4");
    assert_eq!(
        load.text_encoder_dir,
        Some(tiers.path().join("q4").join("text_encoder")),
        "the packed encoder must be STAGED, not merely downloaded — without this the 18.7 GB \
         sc-19120 added is fetched and never opened"
    );

    // 🔴 REACHABILITY, not merely declaration (sc-19573 review). Asserting the SceneWorks-side
    // struct field alone proves nothing about the engine: `mlx-gen-minimax-h3` resolves its text
    // encoder ONLY from `spec.components["text_encoder"]` (`resolve_text_encoder_dir`), and
    // `spec.text_encoder` — the LTX external-Gemma field — has ZERO references anywhere in that
    // crate. Staged on the wrong field, a q4 job would fall through to `<weights>/text_encoder`,
    // which a packed-tier install correctly does not have, and hard-error INSIDE the engine on the
    // missing `text_encoder/config.json`. So assert the field the engine reads, on the built spec.
    let spec = video_load_spec(&VideoGenInput {
        engine_id: "minimax_h3",
        model_dir: q4_base.path().to_path_buf(),
        dit_component_dir: Some(load.dit_dir.clone()),
        text_encoder_component_dir: load.text_encoder_dir.clone(),
        ..VideoGenInput::default()
    });
    assert!(
        matches!(
            spec.components.get("text_encoder"),
            Some(WeightsSource::Dir(dir)) if *dir == tiers.path().join("q4").join("text_encoder")
        ),
        "the packed encoder must land in components[\"text_encoder\"] — the only seam \
         mlx-gen-minimax-h3 reads: {:?}",
        spec.components
    );
    assert!(
        spec.text_encoder.is_none(),
        "LoadSpec::text_encoder is the LTX seam and is never read by this engine; staging there \
         moves the failure from before the engine to inside it: {:?}",
        spec.text_encoder
    );

    // bf16 reads the dense upstream component and passes nothing on the spec: `None` is what leaves
    // the provider on its own `<root>/text_encoder`, which is exactly where that component is.
    let load = resolve(tiers.path(), base.path(), 0)
        .expect("a bf16 install with the upstream text encoder resolves");
    assert_eq!(load.tier, "bf16");
    assert_eq!(load.text_encoder_dir, None);

    // …and bf16 is genuinely REFUSED without it, so the probe is not merely skipped for that tier.
    let message = resolve(tiers.path(), q4_base.path(), 0)
        .expect_err("bf16 without the upstream text encoder must not resolve")
        .to_string();
    assert!(
        message.contains("text encoder"),
        "the bf16 refusal must name the text encoder: {message}"
    );

    // The packed encoder is load-bearing for q4 in the same way — remove it and q4 stops resolving.
    let torn_tiers =
        minimax_h3_tier_root("mm_te_torn_", &["q4"], &["transformer", "transformer_ref"]);
    std::fs::remove_dir_all(torn_tiers.path().join("q4").join("text_encoder"))
        .expect("drop the packed encoder");
    let message = resolve(torn_tiers.path(), q4_base.path(), 4)
        .expect_err("q4 without the packed text encoder must not resolve")
        .to_string();
    assert!(
        message.contains("text encoder") && message.contains("q4"),
        "the q4 refusal must name the tier's own encoder rather than the upstream one: {message}"
    );
}

/// Copy `from` into `to` recursively — a fixture helper, not a general-purpose utility.
#[cfg(target_os = "macos")]
fn copy_dir_recursive(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("destination dir");
    for entry in std::fs::read_dir(from).expect("readable source dir") {
        let entry = entry.expect("readable entry");
        let target = to.join(entry.file_name());
        if entry.file_type().expect("file type").is_dir() {
            copy_dir_recursive(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).expect("copy file");
        }
    }
}

/// **The caller-side pin.** Drives the REAL arm end to end and asserts on what reached the engine.
///
/// Four things are checked here because each is invisible in the output when wrong:
///
/// * the `17n + 5` frame count (the Wan `4k + 1` stride would hand the engine an off-lattice count
///   it hard-rejects — the two lattices are NOT nested);
/// * the tier's DiT staged as the `"transformer"` COMPONENT while `spec.weights` names the upstream
///   root (swap them and the loader either cannot find `text_encoder/` or loads the unquantized
///   upstream DiT — a full-precision render on a machine sized for q4);
/// * the quant marker, which the provider ASSERTS against the staged tier rather than applying;
/// * the absence of `guidance` / `negative_prompt`, which this guidance-distilled checkpoint rejects.
#[cfg(target_os = "macos")]
#[test]
fn generate_minimax_h3_using_hands_the_engine_the_lattice_count_and_the_staged_tier() {
    let tiers = minimax_h3_tier_root("mm_arm_", &["q4"], &["transformer", "transformer_ref"]);
    let base = minimax_h3_base_root("mm_arm_base_");
    let probe = ArmProbe::default();
    // 6.0 s at MiniMax-H3's one cadence is 144 raw frames, which is OFF the `17n + 5` lattice — so
    // the coercion has to actually MOVE it (to 158) and this cannot pass against an arm that
    // forwards the raw count. Stated explicitly rather than leaning on the resolved default: a
    // payload with no `modelManifestEntry` gets a generic duration, which would make what this
    // asserts depend on a default it is not testing.
    // The payload deliberately CARRIES a negative prompt and a guidance scale. Both assertions
    // below say the arm must not forward them; against an empty payload they would be asserting a
    // default and would stay green if someone wired either field through.
    let request = minimax_h3_request(
        "minimax_h3",
        json!({
            "duration": 6.0,
            "fps": 24,
            "negativePrompt": "blurry, watermark",
            "advanced": { "guidanceScale": 7.5 },
        }),
    );

    let (_decoded, raw_settings) =
        drive_minimax_h3_arm(tiers.path(), base.path(), &probe, &request)
            .expect("a t2va job with a complete q4 tier and shared components runs");

    assert_eq!(
        request.raw_frame_count(),
        144,
        "the fixture must hand the arm an OFF-lattice count, or the coercion is a no-op here"
    );
    assert_eq!(
        probe.engine_frames(),
        158,
        "the ARM must snap onto the `17n + 5` lattice (17 x 9 + 5 = 158), the first legal count at \
         or above 144"
    );
    assert_eq!(
        (probe.engine_frames() - 5) % 17,
        0,
        "and it must be a genuine lattice point, not a hard-coded number that happens to match"
    );
    assert_ne!(
        probe.engine_frames(),
        wan_frame_count(request.raw_frame_count()),
        "the probe must discriminate: routing this arm through the Wan 4k+1 stride is the exact \
         bug the epic's retracted '4k+1' claim would have produced, and the engine never refits"
    );

    let spec = probe.spec.lock().unwrap().clone().expect("a load ran");
    // `WeightsSource` is not `PartialEq`, so unwrap each to the directory it names.
    let source_dir = |source: Option<&WeightsSource>| match source {
        Some(WeightsSource::Dir(dir)) => Some(dir.clone()),
        _ => None,
    };
    assert_eq!(
        source_dir(Some(&spec.weights)),
        Some(base.path().to_path_buf()),
        "spec.weights must be the UPSTREAM root — every shared component is probed under it"
    );
    assert_eq!(
        source_dir(spec.components.get("transformer")),
        Some(tiers.path().join("q4").join("transformer")),
        "the tiered DiT must ride the components map: it lives in a different repo from the \
         shared components, and `weights` can only name one root"
    );
    // 🔴 The packed per-tier text encoder (sc-19120), on the seam the ENGINE reads — asserted here,
    // on the spec the arm actually built, rather than on the SceneWorks-side struct field.
    // `mlx-gen-minimax-h3::resolve_text_encoder_dir` matches ONLY
    // `spec.components.get("text_encoder")`; `spec.text_encoder` has zero references in that entire
    // crate. Staged there instead, a q4 load falls through to `<weights>/text_encoder` — which this
    // fixture's packed-tier base root does not have — and hard-errors inside the engine.
    assert_eq!(
        source_dir(spec.components.get("text_encoder")),
        Some(tiers.path().join("q4").join("text_encoder")),
        "the packed q4 text encoder must ride components[\"text_encoder\"], the only seam the \
         engine resolves it from"
    );
    assert!(
        spec.text_encoder.is_none(),
        "`LoadSpec::text_encoder` is LTX's external-Gemma seam and is never read by this engine: \
         {:?}",
        spec.text_encoder
    );
    assert_eq!(
        spec.quantize,
        Some(Quant::Q4),
        "the arm must carry the resolved tier's quant onto the LoadSpec — the provider asserts it \
         against the tier's own marker rather than quantizing at load"
    );

    let engine_request = probe
        .request
        .lock()
        .unwrap()
        .clone()
        .expect("the arm reached the engine");
    assert_eq!(
        engine_request.fps,
        Some(24),
        "MiniMax-H3 has ONE cadence; the engine errors on anything else"
    );
    assert!(
        !request.negative_prompt.trim().is_empty(),
        "the fixture must SUPPLY a negative prompt, or the assertion below tests a default"
    );
    assert!(
        engine_request.negative_prompt.is_none(),
        "guidance-distilled: the checkpoint has no unconditional branch and REJECTS a negative \
         prompt — the manifest declares the axis false and the worker must not forward it"
    );
    assert!(
        request.advanced.contains_key("guidanceScale"),
        "same: the fixture must supply a guidance scale for the next assertion to discriminate"
    );
    assert!(
        engine_request.guidance.is_none(),
        "there is no guidance axis on this checkpoint — a forwarded scale would be rejected by \
         `validate_request`, and the Video Studio hides the control"
    );
    assert!(
        engine_request.conditioning.is_empty(),
        "a t2va payload conditions on nothing"
    );

    assert_eq!(
        raw_settings["minimaxH3Tier"],
        json!("q4"),
        "the asset must record the tier that actually LOADED"
    );
    assert_eq!(
        raw_settings["minimaxH3Task"],
        json!("t2va"),
        "and the task that actually DENOISED — the only durable evidence of WHICH of the two \
         structurally-identical DiT partitions ran"
    );
    assert_eq!(raw_settings["realModelInference"], json!(true));
}

/// sc-17153 — the fit-gate COUPLING tripwire: the MiniMax-H3 load path runs through the generic
/// pre-load admission gate, and that gate reads the PER-TIER bytes the load actually stages.
///
/// The mirror of the Wan lane's `wan_candle_blocks_drive_the_video_fit_gate_and_reject` /
/// `mochi_preflight_rejects_the_5s_default_on_a_64gb_mac` pattern, for the seam H3 actually has:
/// this family adds NO per-family gate code — `mlx_fit_gate::apply_residency_policy` is generic and
/// runs on the generator cache's cold-load path (`generator_cache.rs`), pricing the staged
/// `components["transformer"]` / `components["text_encoder"]` dirs because they resolve OUTSIDE
/// `spec.weights` (`spec_component_bytes`, sc-15154). That coupling is exactly what `minMemoryGb`'s
/// honesty rests on (the blanket floor gates visibility; THIS gate is the per-tier admission), and
/// nothing pinned it for H3: delete the `apply_residency_policy` call on the cold-load path, or
/// stage the tier inside `spec.weights` where the component scan skips it, and every other H3 test
/// stays green while a 66 GB bf16 load sails onto a 16 GB Mac and MLX SIGKILLs the worker.
///
/// Both halves run at the SAME emulated 16 GB budget, so what splits them is ONLY the staged
/// tier's on-disk bytes — which is the coupling claim:
///  * a q4 DiT at its real hosted size (18.78 GB — the manifest's exact `estimatedSizeBytes`,
///    sparse on disk) must be REFUSED with the gate's actionable message, BEFORE the loader runs
///    (18.78 GB staged weights alone exceed the 16 − 2 GB reserve ceiling, so not even the
///    sc-12179 weights-floor admission can rescue it);
///  * the same arm, same budget, with a small tier is ADMITTED and reaches the engine — proving
///    the refusal above is byte-driven, not a blanket family reject.
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_load_path_is_coupled_to_the_per_tier_admission_bytes() {
    // The q4 base-partition bytes the manifest hosts (`config/manifests/builtin.models.jsonc`,
    // `files: ["q4/transformer/*"]`). The gate prices the STAGED partition — `transformer_ref` is
    // resolved by the engine as a sibling and is deliberately not staged, so it is not inflated.
    const MINIMAX_H3_Q4_DIT_BYTES: u64 = 18_780_109_783;

    let tiers = minimax_h3_tier_root(
        "mm_fitgate_big_",
        &["q4"],
        &["transformer", "transformer_ref"],
    );
    let partition = tiers.path().join("q4").join("transformer");
    let shards: Vec<std::path::PathBuf> = std::fs::read_dir(&partition)
        .expect("fixture partition")
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
        .collect();
    assert!(
        !shards.is_empty(),
        "the fixture partition must carry shards to inflate"
    );
    let per_shard = MINIMAX_H3_Q4_DIT_BYTES / shards.len() as u64;
    let remainder = MINIMAX_H3_Q4_DIT_BYTES % shards.len() as u64;
    for (index, shard) in shards.iter().enumerate() {
        let len = per_shard + u64::from(index == 0) * remainder;
        std::fs::OpenOptions::new()
            .write(true)
            .open(shard)
            .expect("open shard")
            .set_len(len)
            .expect("sparse-inflate shard to the hosted size");
    }
    let base = minimax_h3_base_root("mm_fitgate_base_");
    let probe = ArmProbe::default();
    let request = minimax_h3_request("minimax_h3", json!({}));
    let project = tiers.path().join("unused-project");
    let message = match drive_minimax_h3_arm_in_project_with_env(
        tiers.path(),
        base.path(),
        &probe,
        &request,
        &project,
        &[(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "16")],
    ) {
        Ok(_) => panic!(
            "an 18.78 GB staged q4 DiT cannot fit a 16 GB Mac even one component at a time — \
             admitting it is the wired-overcommit SIGKILL the pre-load gate exists to prevent"
        ),
        Err(error) => error.to_string(),
    };
    assert!(
        message.contains("minimax_h3"),
        "the refusal names the model: {message}"
    );
    assert!(
        message.contains("unified memory"),
        "the refusal is the fit gate's actionable message, not a loader error: {message}"
    );
    assert!(
        !probe.loaded(),
        "the gate must refuse BEFORE `inference_runtime::load` allocates — a post-load refusal \
         cannot exist, because MLX's default error handler is exit(-1)"
    );

    // The admit half: same budget, small tier ⇒ the decision flips on the tier bytes alone and the
    // arm reaches the engine. Without this, the reject half would stay green against a gate that
    // blanket-refuses the family.
    let small_tiers = minimax_h3_tier_root(
        "mm_fitgate_small_",
        &["q4"],
        &["transformer", "transformer_ref"],
    );
    let small_base = minimax_h3_base_root("mm_fitgate_small_base_");
    let small_probe = ArmProbe::default();
    let small_project = small_tiers.path().join("unused-project");
    drive_minimax_h3_arm_in_project_with_env(
        small_tiers.path(),
        small_base.path(),
        &small_probe,
        &request,
        &small_project,
        &[(crate::mlx_fit_gate::MLX_MEMORY_CAP_ENV, "16")],
    )
    .expect("a tier whose staged bytes fit the same 16 GB budget must be admitted");
    assert!(
        small_probe.loaded(),
        "the admitted load must actually reach the loader — the pair proves the gate is coupled \
         to the per-tier bytes, not to the family id"
    );
}

/// sc-19120 / sc-19506 — the ARM puts the packed text encoder on the `LoadSpec`, and leaves the key
/// ABSENT when the tier has none.
///
/// `minimax_h3_resolution_stages_the_packed_text_encoder_when_the_tier_ships_one` pins the
/// RESOLVER, and `video_load_spec_threads_text_encoder_dir` pins the `VideoGenInput` → `LoadSpec`
/// mapping. Neither covers the ONE line between them — `text_encoder_component_dir: load.text_encoder_dir` in
/// `generate_minimax_h3_using` — and dropping that line was measured to leave both of those tests
/// green while every q4 render silently went back to the 53 GB dense conditioner. This is the seam
/// test that makes it red.
///
/// Both directions, because only the positive one is a claim about the fix and only the negative one
/// keeps the fallback honest: an absent key is what sends the provider to `<weights>/text_encoder`,
/// which is CORRECT for the dense bf16 tier.
///
/// The negative case is BF16, not "a q4 tier with the packed component deleted" (which is what it
/// was before sc-19558 met sc-19573). Under the tier-aware root resolution a q4 install has no
/// upstream `text_encoder/` to fall back TO — the co-requisite row is `variant: "bf16"`-scoped — so
/// that shape is now REFUSED by the shared floor rather than resolved onto a fallback, and
/// `minimax_h3_resolution_stages_the_packed_text_encoder_when_the_tier_ships_one` is what pins the
/// refusal. bf16 is the tier where an absent key is genuinely correct, so it is the one that keeps
/// this direction non-vacuous.
#[cfg(target_os = "macos")]
#[test]
fn generate_minimax_h3_using_stages_the_packed_text_encoder_onto_the_load_spec() {
    let source_dir = |source: Option<&WeightsSource>| match source {
        Some(WeightsSource::Dir(dir)) => Some(dir.clone()),
        _ => None,
    };
    let base = minimax_h3_base_root("mm_te_arm_base_");
    let request = minimax_h3_request("minimax_h3", json!({}));

    // bf16 ships no packed text encoder — the key must be absent so the provider falls back to the
    // dense upstream copy under `spec.weights`. `mlxQuantize: 0` is what selects the dense tier
    // (`resolve_mlx_dense_quant` maps <= 0 to `None`); absent would mean q4.
    let bare = minimax_h3_tier_root(
        "mm_te_arm_bare_",
        &["bf16"],
        &["transformer", "transformer_ref"],
    );
    let dense_request =
        minimax_h3_request("minimax_h3", json!({ "advanced": { "mlxQuantize": 0 } }));
    let probe = ArmProbe::default();
    drive_minimax_h3_arm(bare.path(), base.path(), &probe, &dense_request)
        .expect("a t2va job with a complete bf16 tier and shared components runs");
    let spec = probe.spec.lock().unwrap().clone().expect("a load ran");
    assert!(
        !spec.components.contains_key("text_encoder"),
        "a tier with no packed text encoder must leave the key ABSENT — that absence is what \
         selects the provider's `<weights>/text_encoder` fallback"
    );

    // A q4 tier, whose packed component `minimax_h3_tier_root` seeds with the shipped shape:
    // `config.json` + the shard index. Both are load-bearing — the shared floor probes each.
    let packed = minimax_h3_tier_root(
        "mm_te_arm_packed_",
        &["q4"],
        &["transformer", "transformer_ref"],
    );
    let te = packed
        .path()
        .join("q4")
        .join(sceneworks_core::mlx_tier_completeness::MINIMAX_H3_TEXT_ENCODER_DIR);
    // A SECOND base root, not a reuse of the first: the shared video funnel caches the loaded
    // generator, and a second drive against the same `spec.weights` is served from that cache
    // without calling the loader at all — which would leave `probe.spec` empty and the assertion
    // below reading a load that never happened.
    let base = minimax_h3_base_root("mm_te_arm_base2_");
    let probe = ArmProbe::default();
    drive_minimax_h3_arm(packed.path(), base.path(), &probe, &request)
        .expect("a t2va job with a complete q4 tier and shared components runs");
    let spec = probe.spec.lock().unwrap().clone().expect("a load ran");
    assert_eq!(
        source_dir(spec.components.get("text_encoder")),
        Some(te),
        "the packed per-tier text encoder must ride `LoadSpec::components[\"text_encoder\"]` — that \
         is the key `mlx-gen-minimax-h3::resolve_text_encoder_dir` reads, and without it a q4 \
         render loads the dense 53 GB conditioner and the tier buys nothing on it"
    );
    assert_eq!(
        source_dir(Some(&spec.weights)),
        Some(base.path().to_path_buf()),
        "and it must NOT displace `spec.weights`, which stays the upstream root carrying the VAEs, \
         the tokenizer and the dense text encoder the fallback needs"
    );
}

/// The engine's synchronized soundtrack reaches the asset instead of being dropped (sc-19508).
///
/// MiniMax-H3 emits video AND stereo audio in ONE pass. A clip that lost its soundtrack still plays,
/// so nothing downstream notices — which is why this is pinned at the arm rather than assumed from
/// the funnel's shape. `DecodedVideo::audio` already carries `GenerationOutput::Video { audio }`
/// generically (LTX-2.3 built it); this asserts the MiniMax arm actually inherits that path rather
/// than needing bespoke plumbing, and would fail if the arm ever stopped going through the shared
/// funnel.
#[cfg(target_os = "macos")]
#[test]
fn generate_minimax_h3_using_carries_the_engine_soundtrack_to_the_asset() {
    let tiers = minimax_h3_tier_root("mm_av_", &["q4"], &["transformer", "transformer_ref"]);
    let base = minimax_h3_base_root("mm_av_base_");
    let probe = ArmProbe {
        // The family's declared output: 32 kHz interleaved stereo.
        audio: Some(gen_core::AudioTrack {
            samples: vec![0.25, -0.25, 0.5, -0.5],
            sample_rate: 32_000,
            channels: 2,
            stems: Vec::new(),
        }),
        ..ArmProbe::default()
    };
    let request = minimax_h3_request("minimax_h3", json!({}));

    let (decoded, _raw) = drive_minimax_h3_arm(tiers.path(), base.path(), &probe, &request)
        .expect("the arm runs against the probe");

    let track = decoded
        .audio
        .expect("the joint audio+video family's soundtrack must reach the asset, not be dropped");
    assert_eq!(track.sample_rate, 32_000);
    assert_eq!(track.channels, 2);
    assert_eq!(
        track.samples,
        vec![0.25, -0.25, 0.5, -0.5],
        "the samples must arrive unmodified — a re-synthesized or truncated track would still \
         play, so only comparing the payload catches it"
    );

    // The discriminating half: the same arm over a SILENT engine must yield no track, so this test
    // cannot pass against a `DecodedVideo` that fabricates one.
    //
    // It runs against FRESH fixture roots on purpose. The funnel loads through
    // `generator_cache::with_cached_generator_using`, keyed on the engine id AND the `LoadSpec` — so
    // a second run over the same roots would be a cache HIT, silently reuse the loud generator
    // above, and "prove" the opposite of what it claims while still passing. Different roots means a
    // different spec, which means the silent loader actually runs.
    let silent_tiers =
        minimax_h3_tier_root("mm_silent_", &["q4"], &["transformer", "transformer_ref"]);
    let silent_base = minimax_h3_base_root("mm_silent_base_");
    let silent = ArmProbe::default();
    let (decoded, _raw) =
        drive_minimax_h3_arm(silent_tiers.path(), silent_base.path(), &silent, &request)
            .expect("the arm runs against a silent probe too");
    assert!(
        silent.loaded(),
        "the silent probe's loader must actually have run — a cache hit here would reuse the \
         generator above and invert what this half proves"
    );
    assert!(
        decoded.audio.is_none(),
        "an engine that returned no audio must not gain one in the arm"
    );
}

/// The arm refuses a wrong-partition shape BEFORE it loads anything (sc-19508).
///
/// `probe.loaded()` is what makes this a pre-load assertion rather than just an error check: it is
/// only ever set from inside the loader. A validator moved after the load would leave every message
/// assertion above green while the 53 GB text encoder was already mapped.
#[cfg(target_os = "macos")]
#[test]
fn generate_minimax_h3_using_refuses_a_wrong_partition_shape_before_loading() {
    let tiers = minimax_h3_tier_root("mm_shape_", &["q4"], &["transformer", "transformer_ref"]);
    let base = minimax_h3_base_root("mm_shape_base_");
    let probe = ArmProbe::default();
    // A reference on the BASE entry: the engine would resolve ref2va and denoise on the reference
    // partition, returning plausible video from the wrong checkpoint.
    let request = minimax_h3_request("minimax_h3", json!({ "referenceAssetIds": ["r1"] }));

    let message = drive_minimax_h3_arm(tiers.path(), base.path(), &probe, &request)
        .err()
        .expect("a reference on the base entry must be refused")
        .to_string();
    assert!(
        message.contains("minimax_h3_ref"),
        "the refusal must point at the entry that serves references: {message}"
    );
    assert!(
        !probe.loaded(),
        "the shape check must run BEFORE the load — a wrong-partition job must never pay for a \
         53 GB text encoder, let alone render from the wrong DiT"
    );
}

/// sc-19558: every file `mlx-gen-minimax-h3::load` probes under the UPSTREAM root is supplied by a
/// macOS download row of the catalog entry that needs it.
///
/// The defect this closes was a MISSING DOWNLOAD ROW, not a wrong one: `tokenizer/` and the three
/// `FL2VA/audio_vae/` constructor documents were probed by the loader and by
/// `minimax_h3_shared_is_complete`, and supplied by nothing — so a manifest-driven install of ANY
/// tier failed the completeness gate before it reached the loader, on both catalog entries.
///
/// Deliberately NOT `#[cfg(target_os = "macos")]`. The probe list is a fact about the manifest and
/// the engine's own loop, and it is on the Linux lane that a macOS-only row is easiest to delete by
/// accident. `mlx_tier_completeness` is an unfenced core module for the same reason.
///
/// Overlaps `minimax_h3_downloads_cover_every_path_the_loader_probes` (sceneworks-core) without
/// duplicating it, and both are kept: core's asks the TIER-SCOPED question over every tier and both
/// entries, including the DiT partitions; this one asks the PLATFORM-SCOPED question — that the
/// `platforms: ["macos"]` rows against the upstream repo, and not the candle rows that happen to
/// name the same paths, are what supply the MLX lane's shared floor.
///
/// Mutation checks (each verified RED by construction of the assertion): delete either new row from
/// either entry; narrow `"tokenizer/*"` to `"tokenizer/tokenizer_config.json"`; drop
/// `"FL2VA/audio_vae/config.yaml"` from the three-document list.
#[test]
fn minimax_h3_download_set_covers_every_probed_shared_file_on_every_platform() {
    use sceneworks_core::builtin_manifests::BUILTIN_MANIFESTS;
    use sceneworks_core::jsonc::strip_jsonc_comments;

    // The upstream snapshot `spec.weights` resolves to. Spelled here rather than imported because
    // `MINIMAX_H3_BASE_REPO` is macOS-fenced and this test is not; the two are tied together below.
    const UPSTREAM_REPO: &str = "MiniMaxAI/MiniMax-H3";
    #[cfg(target_os = "macos")]
    assert_eq!(UPSTREAM_REPO, super::minimax_h3::MINIMAX_H3_BASE_REPO);

    let raw = BUILTIN_MANIFESTS
        .iter()
        .find(|(name, _)| *name == "builtin.models.jsonc")
        .map(|(_, contents)| *contents)
        .expect("builtin.models.jsonc present");
    let manifest: Value =
        serde_json::from_str(&strip_jsonc_comments(raw)).expect("builtin models parses as JSON");

    // Every probe of a BF16 install, snapshot-relative. bf16 is the tier whose text encoder comes
    // from the upstream repo (`minimax_h3_text_encoder_dir` sends q4/q8 to the rehost instead), so
    // it is the tier that makes this the complete upstream set — and the upstream `text_encoder`
    // row IS `variant: "bf16"`-scoped, so it must be declared somewhere.
    //
    // Both roots EMPTY so the enumerator yields the relative spelling a `files` pattern is written
    // in. Read from `mlx_tier_completeness` rather than restated: a second hand-copied list here
    // would drift from the gate exactly the way the catalog drifted from the loader.
    let empty = Path::new("");
    let probes: Vec<String> =
        sceneworks_core::mlx_tier_completeness::minimax_h3_shared_probe_paths(
            empty,
            &sceneworks_core::mlx_tier_completeness::minimax_h3_text_encoder_dir(
                empty, empty, "bf16",
            ),
        )
        .iter()
        // `to_string_lossy` yields NATIVE separators, so this is `FL2VA\audio_vae\config.json` on
        // Windows while the declared patterns are Hugging Face download globs, which are always
        // `/`. Comparing them raw passes on macOS/Linux and fails only on the Windows candle lane.
        .map(|probe| probe.to_string_lossy().replace('\\', "/"))
        .collect();
    assert!(
        probes.len() >= 8,
        "the probe list collapsed to {} entries — a vacuous sweep proves nothing",
        probes.len()
    );

    for entry_id in ["minimax_h3", "minimax_h3_ref"] {
        let model = manifest["models"]
            .as_array()
            .expect("models array")
            .iter()
            .find(|model| model["id"].as_str() == Some(entry_id))
            .unwrap_or_else(|| panic!("{entry_id} present in the builtin catalog"));

        // Each platform's rows against the upstream repo. The tier rows live in the SceneWorks
        // rehost; the upstream rows supply `spec.weights`. `candle-gen-minimax-h3` probes the same
        // shared files (`<root>/tokenizer/tokenizer.json` included), so an off-Mac platform with a
        // probe no row supplies is the same unloadable install (sc-26691: no tokenizer off-Mac).
        for platform in ["macos", "windows", "linux"] {
            let patterns: Vec<&str> = model["downloads"]
                .as_array()
                .unwrap_or_else(|| panic!("{entry_id} declares downloads"))
                .iter()
                .filter(|row| row["repo"].as_str() == Some(UPSTREAM_REPO))
                .filter(|row| {
                    row["platforms"]
                        .as_array()
                        .is_some_and(|p| p.iter().any(|v| v.as_str() == Some(platform)))
                })
                .flat_map(|row| row["files"].as_array().into_iter().flatten())
                .filter_map(|f| f.as_str())
                .collect();
            assert!(
                !patterns.is_empty(),
                "{entry_id} declares no {platform} {UPSTREAM_REPO} rows at all"
            );

            for probe in &probes {
                let covered = patterns
                    .iter()
                    .any(|pattern| match pattern.strip_suffix('*') {
                        // `tokenizer/*` covers `tokenizer/tokenizer.json`. The retained trailing `/` is
                        // what stops `vae/*` from claiming `audio_vae/config.json`.
                        Some(prefix) => probe.starts_with(prefix),
                        None => *pattern == probe.as_str(),
                    });
                assert!(
                covered,
                "{entry_id}: the MiniMax-H3 loader probes `{probe}` under the {UPSTREAM_REPO} \
                 snapshot, but no {platform} download row supplies it. A probe with no row is not a \
                 slow download — it is an install that fails the completeness gate before the \
                 loader runs. Declared patterns: {patterns:?}"
            );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MiniMax-H3 turbo recipe — the DRIVABLE CHAIN (epic 17137, sc-18726 / sc-18727).
//
// The failure these guard against is not "the control does not render". It is the one this epic has
// shipped three times: a control that exists, a payload field that carries its value, and a worker
// that never reads it. So every test below drives the REAL arm and asserts on what reached the
// ENGINE — the step count, the video shift, and the adapter file itself — rather than on any
// intermediate state.
//
// Every asserted value is NON-DEFAULT on purpose. The model's `defaults.steps` is 50 and the
// engine's own `VIDEO_SIGMA_SHIFT` is 12.0, so an arm that forwarded nothing could not pass.
// ---------------------------------------------------------------------------

/// Stage a turbo adapter file under the arm's data dir and return the payload `loras` entry naming
/// it — the shape `serialize_job_lora` produces for a catalog-backed selection (`id` + `path` +
/// `weight`).
///
/// The `id` is what the recipe resolves from, and it is a REAL catalog id: the resolver reads the
/// embedded builtin manifest, so a made-up id resolves to no recipe and every assertion below would
/// silently be asserting the base regime.
#[cfg(target_os = "macos")]
fn minimax_h3_turbo_lora(tier_root: &Path, lora_id: &str) -> Value {
    let dir = minimax_h3_data_dir(tier_root).join("loras");
    std::fs::create_dir_all(&dir).expect("lora dir");
    let file = dir.join(format!("{lora_id}.safetensors"));
    write_lora_fixture(&file, None);
    json!({ "id": lora_id, "path": file.to_string_lossy(), "weight": 1.0 })
}

/// Stage a real image reference for the Ref2VA arms: a project in the arm's own `ProjectStore`, a
/// decodable PNG under it, and the indexed asset record `load_reference_image` resolves.
///
/// Returns `(project_id, project_path, asset_id)`. Both are needed by the caller: the id goes in the
/// request (`minimax_h3_request`'s default `projectId` is a placeholder no store has heard of) and
/// the path goes to [`drive_minimax_h3_arm_in_project`].
///
/// Registered through `persist_generated_asset` — the same door the image lane writes its own
/// outputs with — rather than by hand-writing a sidecar, so this proves the resolution against the
/// asset shape references actually have.
#[cfg(target_os = "macos")]
fn stage_minimax_h3_reference_project(data_dir: &Path) -> (String, PathBuf, String) {
    let store = ProjectStore::new(data_dir.to_path_buf(), "worker");
    let project = store
        .create_project("sc18726_ref")
        .expect("project creates");
    let project_path = PathBuf::from(&project.path);
    let asset_id = "mm_h3_ref_1";
    let media_rel = "assets/images/reference.png";
    let media_path = project_path.join(media_rel);
    std::fs::create_dir_all(media_path.parent().expect("image dir")).expect("image dir creates");
    // A real decodable PNG, not a touched file: `load_reference_image` runs `decode_image_any` and
    // an empty file would fail there — which would leave this arm stopping one frame later than the
    // fallback it replaces rather than reaching the engine.
    image::RgbImage::from_pixel(64, 64, image::Rgb([32u8, 96, 200]))
        .save(&media_path)
        .expect("reference png writes");
    store
        .persist_generated_asset(
            &project.id,
            "job-sc18726",
            "genset-sc18726",
            &json!({
                "type": "image",
                "assetId": asset_id,
                "mediaPath": media_rel,
                "mimeType": "image/png",
                "width": 64,
                "height": 64,
                "displayName": "reference.png",
                "createdAt": "2026-08-15T00:00:00Z",
            }),
        )
        .expect("reference asset persists");
    (project.id, project_path, asset_id.to_owned())
}

/// Stage a real VIDEO reference clip for the Ref2VA arms (sc-18650) — an encoded mp4 under the
/// project plus the indexed asset record `ltx::resolve_clip_media_path` resolves.
///
/// `luma(i) = 10 + i * step` fills frame `i`, so the decoded frames carry their own index as a
/// signal that survives an H.264 round trip. Frame ORDER is the property this exists to make
/// checkable: a shuffled motion reference still renders a plausible clip, so nothing downstream
/// notices.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
async fn stage_minimax_h3_clip_asset(
    store: &ProjectStore,
    project_id: &str,
    project_path: &Path,
    asset_id: &str,
    width: u32,
    height: u32,
    count: usize,
    step: u8,
    with_audio: bool,
) {
    let fps = sceneworks_core::video_request::MINIMAX_H3_FPS;
    let media_rel = format!("assets/videos/{asset_id}.mp4");
    let media_path = project_path.join(&media_rel);
    std::fs::create_dir_all(media_path.parent().expect("video dir")).expect("video dir creates");
    let decoded = DecodedVideo {
        frames: (0..count)
            .map(|index| {
                let luma = 10u8.saturating_add((index as u8).wrapping_mul(step));
                RgbFrame {
                    width,
                    height,
                    pixels: vec![luma; (width * height * 3) as usize],
                }
            })
            .collect(),
        fps,
        audio: with_audio.then(|| AudioTrack {
            samples: vec![0.05; (count * 32_000 / fps as usize) * 2],
            sample_rate: 32_000,
            channels: 2,
        }),
        adapter_apply_reports: Vec::new(),
        veda_execution: None,
        execution_report: None,
    };
    encode_media(&media_path, decoded, None, None)
        .await
        .expect("the fixture clip encodes");
    store
        .persist_generated_asset(
            project_id,
            "job-sc18650",
            "genset-sc18650",
            &json!({
                "type": "video",
                "assetId": asset_id,
                "mediaPath": media_rel,
                "mimeType": "video/mp4",
                "width": width,
                "height": height,
                "fps": fps,
                "displayName": format!("{asset_id}.mp4"),
                "createdAt": "2026-08-19T00:00:00Z",
            }),
        )
        .expect("clip asset persists");
}

/// 🔴 **THE CHAIN, clip half (sc-18650).** A `sourceClipAssetIds` entry reaches the engine as
/// `Conditioning::ReferenceVideo` carrying the frames, the rate they actually carry, and the clip's
/// own soundtrack — through the REAL arm, against a real ffmpeg, from a real project asset.
///
/// This is the test the blanket "video references are not renderable in this build" refusal stood
/// in place of. Every assertion below is a decision that is INVISIBLE in a rendered clip:
///
/// * a padded reference renders (and conditions on letterbox bars as picture);
/// * a reference put on the REQUEST's canvas renders (and silently makes references bind geometry,
///   which is the one thing `ref2va` is defined by not doing);
/// * a reference declaring the request's fps renders (25% fast, per the engine's own note);
/// * a shuffled reference renders;
/// * a soundtrack split into a standalone `ReferenceAudio` renders (as a different request, on a
///   different rotary slot, consuming one of the three audio cap slots);
/// * an untruncated reference renders (conditioned against picture it is 40% longer than).
///
/// Skips when no ffmpeg is reachable, like the sibling encode tests.
#[cfg(target_os = "macos")]
#[test]
fn a_reference_clip_with_veda_reaches_the_engine_as_reference_video_conditioning() {
    if !ffmpeg_reachable() {
        eprintln!(
            "skipping a_reference_clip_reaches_the_engine_as_reference_video_conditioning: no \
             ffmpeg"
        );
        return;
    }
    let tiers = minimax_h3_tier_root("mm_clip_", &["q4"], &["transformer", "transformer_ref"]);
    let base = minimax_h3_base_root("mm_clip_base_");
    let data_dir = minimax_h3_data_dir(tiers.path());
    let store = ProjectStore::new(data_dir.clone(), "worker");
    let project = store
        .create_project("sc18650_clips")
        .expect("project creates");
    let project_path = PathBuf::from(&project.path);
    let fixtures = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("fixture runtime builds");
    // A 1600x900 clip WITH a soundtrack: 900 is over the engine's 768 canvas short edge, so this
    // one carries the geometry claim. 24 frames, comfortably over the 13-frame conditioner floor
    // and well under any render's frame count, so it is never truncated.
    fixtures.block_on(stage_minimax_h3_clip_asset(
        &store,
        &project.id,
        &project_path,
        "mm_h3_clip_wide",
        1600,
        900,
        24,
        9,
        true,
    ));
    // A tiny clip LONGER than the render, with a soundtrack that is longer with it: this one
    // carries both truncation claims — the picture cut to the render's frame count, and the
    // soundtrack cut to the span of the picture that survived. 160x90 keeps 200 frames cheap.
    fixtures.block_on(stage_minimax_h3_clip_asset(
        &store,
        &project.id,
        &project_path,
        "mm_h3_clip_long",
        160,
        90,
        200,
        3,
        true,
    ));
    // A SILENT clip: motion alone. Also the third reference, which is the per-modality cap.
    fixtures.block_on(stage_minimax_h3_clip_asset(
        &store,
        &project.id,
        &project_path,
        "mm_h3_clip_silent",
        160,
        90,
        24,
        3,
        false,
    ));

    let request = minimax_h3_request(
        "minimax_h3_ref",
        json!({
            "projectId": project.id,
            "duration": 5.2,
            "fps": 24,
            "advanced": {"veda":{"enabled":true,"generated":"32","reference":"0%","fullAttentionLayers":"49","fullAttentionSteps":"0,49"}},
            "sourceClipAssetIds": [
                "mm_h3_clip_wide", "mm_h3_clip_long", "mm_h3_clip_silent",
            ],
        }),
    );
    let expected_frames = sceneworks_core::video_request::video_frame_count(
        &request.model,
        request.raw_frame_count(),
    );
    let probe = ArmProbe::default();
    let (_decoded, raw) =
        drive_minimax_h3_arm_in_project(tiers.path(), base.path(), &probe, &request, &project_path)
            .expect("a clip-bearing Ref2VA job runs");
    let engine = probe
        .request
        .lock()
        .unwrap()
        .clone()
        .expect("the arm reached the engine");

    assert_eq!(
        engine.veda.as_ref().unwrap().reference,
        gen_core::VedaBudget::SparsityPercent(0.0)
    );
    assert_eq!(
        engine.veda.as_ref().unwrap().full_attention_steps,
        vec![0, 49]
    );
    let clips: Vec<(&Vec<gen_core::Image>, f32, Option<&gen_core::AudioTrack>)> = engine
        .conditioning
        .iter()
        .filter_map(|item| match item {
            gen_core::Conditioning::ReferenceVideo { frames, fps, audio } => {
                Some((frames, *fps, audio.as_ref()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        clips.len(),
        3,
        "all three clips must reach the engine, in submission order: {:?}",
        engine
            .conditioning
            .iter()
            .map(|c| c.kind())
            .collect::<Vec<_>>()
    );

    // --- clip 1: geometry, rate, order, soundtrack --------------------------------------------
    let (wide_frames, wide_fps, wide_audio) = &clips[0];
    assert_eq!(
        *wide_fps, 24.0,
        "the declared rate must be the rate the frames CARRY — the decode put them on the engine's \
         own 24 fps, so this is measured data and not a default"
    );
    assert_eq!(
        wide_frames.len(),
        24,
        "a clip shorter than the render keeps every frame"
    );
    // 1600x900 is 16:9, and 16:9 laid on a 768 short edge is 1365x768 — already 32% ABOVE the
    // engine's 768·1344 canvas budget. So the AREA is the binding bound here, not the short edge:
    // `min(900, 768, sqrt(1032192 · 900 / 1600)) = 762`. This is the common case, not an exotic
    // one, which is why the short-edge-only rule this replaced materialized nearly every landscape
    // reference above the canvas the engine then refits it to. NOT the request's canvas either, and
    // NOT padded to it: a reference does not bind the generated geometry.
    let expected_height = (1_032_192.0f64 * 900.0 / 1600.0).sqrt().min(768.0);
    assert!(
        f64::from(wide_frames[0].height) <= expected_height
            && expected_height - f64::from(wide_frames[0].height) <= 1.0,
        "the short edge must land on the engine's own area-constrained value ~{expected_height:.0}, \
         got {}",
        wide_frames[0].height
    );
    assert!(
        u64::from(wide_frames[0].width) * u64::from(wide_frames[0].height) <= 1_032_192,
        "a decoded reference must land inside the engine's canvas area budget — {}x{} is {} px",
        wide_frames[0].width,
        wide_frames[0].height,
        u64::from(wide_frames[0].width) * u64::from(wide_frames[0].height)
    );
    let expected_width = (1600.0 * f64::from(wide_frames[0].height) / 900.0f64).round() as u32;
    assert!(
        wide_frames[0].width.abs_diff(expected_width) <= 1,
        "the aspect ratio must survive the extraction untouched — {}x{} against an expected \
         ~{expected_width}x{expected_height:.0}. A `pad=` recipe would have produced the request's \
         canvas with bars, which renders and conditions on the bars",
        wide_frames[0].width,
        wide_frames[0].height
    );
    assert!(
        wide_frames
            .iter()
            .all(|frame| frame.width == wide_frames[0].width
                && frame.height == wide_frames[0].height),
        "every frame of one clip shares one size"
    );
    // Frame ORDER. `luma(i) = 10 + 9i` over 24 frames spans 10..217 in steps of 9, so an H.264
    // round trip cannot reorder two frames without inverting the ramp. Asserted as a strict
    // increase with a tolerance well inside one step.
    let ramp: Vec<i32> = wide_frames
        .iter()
        .map(|frame| i32::from(frame.pixels[frame.pixels.len() / 2]))
        .collect();
    for pair in ramp.windows(2) {
        assert!(
            pair[1] - pair[0] > 4,
            "the frames must arrive in clip order — a shuffled motion reference still renders a \
             plausible clip, so nothing downstream would notice: {ramp:?}"
        );
    }
    let carried = wide_audio.expect("a clip with a soundtrack conditions on it");
    assert_eq!(
        carried.sample_rate, 32_000,
        "the engine ships NO resampler and refuses anything but its audio VAE's rate at its own \
         boundary, so the caller has to land on it exactly"
    );
    assert_eq!(carried.channels, 2);
    assert!(
        !carried.samples.is_empty(),
        "an empty waveform is refused by `Ref2VaReferences::new`"
    );
    // Cut to the span of the picture that was actually kept, not left at the source's length: the
    // engine encodes the whole track. 24 frames at 24 fps is 1 s; allow a frame of slop either way.
    let seconds = carried.samples.len() as f64 / 2.0 / 32_000.0;
    assert!(
        (seconds - 1.0).abs() < 0.1,
        "the soundtrack must be bounded by the picture it accompanies, got {seconds:.3} s against \
         1.000 s of frames"
    );

    // --- clip 2: truncation, of the picture AND of the soundtrack with it ----------------------
    let (long_frames, long_fps, long_audio) = &clips[1];
    assert_eq!(*long_fps, 24.0);
    assert!(
        expected_frames < 200,
        "the fixture must actually be longer than the render, or the truncation is unproved"
    );
    assert_eq!(
        long_frames.len(),
        expected_frames as usize,
        "a clip longer than the render is cut to the render's own frame count — the engine \
         truncates there too, and decoding the rest only to throw it away is the cheap half of the \
         mistake"
    );
    // The soundtrack has to be cut WITH the picture. The engine encodes the whole track, so an
    // untruncated one would condition 8.33 s of audio against 5.875 s of frames — and would pass
    // any assertion written only against the frame count.
    let long_carried = long_audio.expect("this fixture carries a soundtrack");
    let long_seconds = long_carried.samples.len() as f64 / 2.0 / 32_000.0;
    let picture_seconds = f64::from(expected_frames) / 24.0;
    assert!(
        (long_seconds - picture_seconds).abs() < 0.1,
        "the soundtrack must be bounded by the picture that survived truncation — got \
         {long_seconds:.3} s against {picture_seconds:.3} s of frames (the source holds 8.333 s)"
    );

    // --- clip 3: motion alone ------------------------------------------------------------------
    let (_silent_frames, _silent_fps, silent_audio) = &clips[2];
    assert!(
        silent_audio.is_none(),
        "a silent source conditions on motion alone rather than on an invented waveform"
    );

    // The record has to say what happened: whether a clip's own soundtrack was conditioned on is
    // decided from the source file, so it appears nowhere in the payload and nowhere in the output.
    assert_eq!(raw["minimaxH3Task"], json!("ref2va"));
    assert_eq!(raw["minimaxH3ReferenceClips"], json!(3));
    assert_eq!(
        raw["minimaxH3ReferenceClipSoundtracks"],
        json!(2),
        "one of the three fixtures is silent — a constant here would pass against all of them"
    );

    // --- and the refusal that has to land BEFORE the weights ----------------------------------
    // A clip too short to fill one merged conditioner group is refused by the engine too, but only
    // from inside `encode_prompt_ref2va` — with the 66.7 GB conditioner already mapped. The probe's
    // loader is the discriminator: an `is_err()` assertion alone would pass for a refusal that
    // still paid for the load.
    fixtures.block_on(stage_minimax_h3_clip_asset(
        &store,
        &project.id,
        &project_path,
        "mm_h3_clip_short",
        160,
        90,
        6,
        20,
        false,
    ));
    let short = minimax_h3_request(
        "minimax_h3_ref",
        json!({
            "projectId": project.id,
            "duration": 5.2,
            "fps": 24,
            "sourceClipAssetIds": ["mm_h3_clip_short"],
        }),
    );
    let short_probe = ArmProbe::default();
    let message = match drive_minimax_h3_arm_in_project(
        tiers.path(),
        base.path(),
        &short_probe,
        &short,
        &project_path,
    ) {
        Ok(_) => panic!("a clip under the conditioner floor cannot be conditioned on"),
        Err(error) => error.to_string(),
    };
    assert!(
        message.contains("13 frames") && message.contains("No output was produced"),
        "the refusal must name the floor and say nothing was rendered: {message}"
    );
    assert!(
        short_probe.spec.lock().unwrap().is_none(),
        "the refusal must land BEFORE the engine is loaded — the defect is knowable from the asset \
         alone, and the alternative is paying for a 66.7 GB conditioner to be told so"
    );
}

/// 🔴 **THE CHAIN.** A selected turbo variant reaches the engine as its own `(steps, video shift)`
/// AND as a loaded adapter, and the base regime is byte-identical to what shipped before.
///
/// Both halves are required and neither is sufficient:
///
/// * **the recipe without the adapter** renders the BASE checkpoint on a 4-step schedule, which
///   sc-18729 measured as visibly undercooked (motion 1.117 against the LoRA's 5.612) — a fast
///   render of the wrong thing;
/// * **the adapter without the recipe** is what sc-18725 actually shipped: a 692M-parameter residual
///   stacked onto a 50-step render, slower than the base and off-distribution.
///
/// The `off` arm is the control. Without it, an arm that unconditionally forced `(4, 6.0)` would
/// pass the `on` arm and destroy every non-turbo MiniMax-H3 render.
#[cfg(target_os = "macos")]
#[test]
fn a_selected_turbo_variant_changes_the_job_that_reaches_the_engine() {
    let tiers = minimax_h3_tier_root("mm_turbo_", &["q4"], &["transformer", "transformer_ref"]);
    let base = minimax_h3_base_root("mm_turbo_base_");

    // --- turbo OFF: the base regime, unchanged ------------------------------------------------
    let off_probe = ArmProbe::default();
    let off = minimax_h3_request("minimax_h3", json!({}));
    let (_decoded, off_raw) = drive_minimax_h3_arm(tiers.path(), base.path(), &off_probe, &off)
        .expect("a plain t2va job runs");
    let off_request = off_probe
        .request
        .lock()
        .unwrap()
        .clone()
        .expect("the arm reached the engine");
    assert_eq!(
        (off_request.steps, off_request.scheduler_shift),
        (None, None),
        "with no accelerator the arm must pass NOTHING, so the engine's own 50 steps / shift 12.0 \
         stand exactly as they did before sc-18726"
    );
    let off_spec = off_probe.spec.lock().unwrap().clone().expect("a load ran");
    assert!(
        off_spec.adapters.is_empty(),
        "a job with no LoRAs must load none"
    );
    assert_eq!(off_raw["minimaxH3Turbo"], json!("off"));
    assert_eq!(off_raw["effectiveSteps"], Value::Null);
    assert_eq!(off_raw["effectiveSchedulerShift"], Value::Null);

    // --- turbo ON: the 768p variant's OWN recipe ----------------------------------------------
    let on_probe = ArmProbe::default();
    let lora = minimax_h3_turbo_lora(tiers.path(), "minimax_h3_turbo_4step_768p");
    let lora_path = lora["path"].as_str().expect("a staged path").to_owned();
    let on = minimax_h3_request("minimax_h3", json!({ "loras": [lora] }));
    let (_decoded, on_raw) = drive_minimax_h3_arm(tiers.path(), base.path(), &on_probe, &on)
        .expect("a t2va job carrying the turbo adapter runs");
    let on_request = on_probe
        .request
        .lock()
        .unwrap()
        .clone()
        .expect("the arm reached the engine");
    assert_eq!(
        on_request.steps,
        Some(4),
        "the variant's own NFE must reach the engine — 4, not the model's default 50, and not the \
         5 a SceneWorks-side +1 would produce (the engine appends the terminal sigma itself)"
    );
    assert_eq!(
        on_request.scheduler_shift,
        Some(6.0),
        "the variant's own VIDEO shift must reach the engine — 6.0, the one published variant that \
         differs from the base 12.0, so this cannot pass against a hardcoded default"
    );
    let on_spec = on_probe.spec.lock().unwrap().clone().expect("a load ran");
    assert_eq!(
        on_spec
            .adapters
            .iter()
            .map(|adapter| {
                std::fs::canonicalize(&adapter.path)
                    .expect("the loaded adapter resolves to its staged file")
            })
            .collect::<Vec<_>>(),
        vec![std::fs::canonicalize(&lora_path).expect("the staged adapter canonicalizes")],
        "the adapter itself must reach the LOAD — before sc-18726 the arm passed `Vec::new()` and \
         every selected MiniMax-H3 LoRA was silently dropped here"
    );
    assert_eq!(
        on_raw["minimaxH3Turbo"],
        json!("minimax_h3_turbo_4step_768p")
    );
    assert_eq!(on_raw["effectiveSteps"], json!(4));
    assert_eq!(on_raw["effectiveSchedulerShift"], json!(6.0));
    assert_eq!(
        on_raw["effectiveAudioSchedulerShift"],
        json!(3.0),
        "the asset records the WHOLE schedule — the audio shift the engine is fixed at, not just \
         the video half the request can move"
    );
}

/// The built-in accelerator and a community trainer LoRA are a STACK, not mutually exclusive
/// modes: both files reach the engine in payload order while only the built-in id supplies the
/// sampling recipe. This is the plumbing shape used by sc-21028 (Turbo + Civitai/Kohya style).
#[cfg(target_os = "macos")]
#[test]
fn built_in_turbo_and_community_lora_with_veda_reach_the_engine_as_one_stack() {
    let tiers = minimax_h3_tier_root("mm_stacked_", &["q4"], &["transformer", "transformer_ref"]);
    let base = minimax_h3_base_root("mm_stacked_base_");
    let probe = ArmProbe::default();
    let turbo = minimax_h3_turbo_lora(tiers.path(), "minimax_h3_turbo_4step_768p");
    let community = minimax_h3_turbo_lora(tiers.path(), "community_kohya_style_rank16");
    let expected_paths = [&turbo, &community]
        .map(|lora| {
            std::fs::canonicalize(lora["path"].as_str().expect("staged adapter path"))
                .expect("staged adapter canonicalizes")
        })
        .to_vec();
    let request = minimax_h3_request(
        "minimax_h3",
        json!({ "loras": [turbo, community],"advanced":{"veda":{"enabled":true}} }),
    );

    let (_decoded, raw) = drive_minimax_h3_arm(tiers.path(), base.path(), &probe, &request)
        .expect("Turbo plus a community LoRA runs as one adapter stack");
    let engine_request = probe
        .request
        .lock()
        .unwrap()
        .clone()
        .expect("the arm reached the engine");
    assert_eq!(
        (engine_request.steps, engine_request.scheduler_shift),
        (Some(4), Some(6.0)),
        "the built-in id must still drive its non-default recipe"
    );
    assert!(engine_request.veda.as_ref().unwrap().enabled);
    let load = probe.spec.lock().unwrap().clone().expect("a load ran");
    assert_eq!(
        load.adapters
            .iter()
            .map(|adapter| {
                std::fs::canonicalize(&adapter.path)
                    .expect("the loaded adapter resolves to its staged file")
            })
            .collect::<Vec<_>>(),
        expected_paths,
        "neither adapter may be dropped or reordered before the engine load"
    );
    assert_eq!(
        load.adapters
            .iter()
            .map(|adapter| adapter.scale)
            .collect::<Vec<_>>(),
        vec![1.0, 1.0],
        "the community residual and built-in residual keep independent runtime scales"
    );
    assert_eq!(raw["minimaxH3Turbo"], json!("minimax_h3_turbo_4step_768p"));
}

/// Each published variant carries its OWN recipe to the engine — the property a single constant, a
/// format sniff, or a `role: accelerator` boolean could not have.
///
/// The four files disagree pairwise: the two 4-step fl2v ones share an NFE and differ on shift, the
/// 8-step one shares the shift with `4step_v01` and differs on NFE. Any implementation that
/// collapses the set to one recipe fails at least one arm.
#[cfg(target_os = "macos")]
#[test]
fn every_turbo_variant_with_veda_drives_its_own_recipe_to_the_engine() {
    let tiers = minimax_h3_tier_root("mm_variants_", &["q4"], &["transformer", "transformer_ref"]);
    let base = minimax_h3_base_root("mm_variants_base_");
    // The ref2v arm is driven at the ENGINE SEAM like the other three, not through the pure sampling
    // function: the ref2v adapter is the one variant paired with the OTHER DiT partition, so the
    // partition it is unique to is exactly the one a function-level assertion would leave unproved.
    // That takes a real reference on disk, because `resolve_minimax_h3_conditioning` decodes one
    // before the arm ever builds a `GenerationRequest`.
    let (project_id, project_path, reference_id) =
        stage_minimax_h3_reference_project(&minimax_h3_data_dir(tiers.path()));
    for (model, lora_id, steps, shift) in [
        ("minimax_h3", "minimax_h3_turbo_4step_768p", 4u32, 6.0f32),
        ("minimax_h3", "minimax_h3_turbo_8step", 8, 12.0),
        ("minimax_h3", "minimax_h3_turbo_4step_v01", 4, 12.0),
        ("minimax_h3_ref", "minimax_h3_ref2v_turbo_4step", 4, 12.0),
        (
            "minimax_h3_ref",
            "minimax_h3_ref2v_turbo_8step_768p",
            8,
            12.0,
        ),
    ] {
        let lora = minimax_h3_turbo_lora(tiers.path(), lora_id);
        let veda = json!({"enabled":true,"generated":"90%","reference":"12",
            "fullAttentionLayers":"0,49","fullAttentionSteps":"0,3"});
        // The reference partition needs a reference, or the SHAPE validator refuses before the
        // recipe is ever consulted.
        let extra = if model == "minimax_h3_ref" {
            json!({
                "loras": [lora],
                "projectId": project_id,
                "referenceAssetIds": [reference_id],
                "advanced":{"veda":veda},
            })
        } else {
            json!({ "loras": [lora], "advanced":{"veda":veda} })
        };
        let request = minimax_h3_request(model, extra);
        let probe = ArmProbe::default();
        drive_minimax_h3_arm_in_project(tiers.path(), base.path(), &probe, &request, &project_path)
            .unwrap_or_else(|error| panic!("{lora_id} renders: {error}"));
        let engine = probe
            .request
            .lock()
            .unwrap()
            .clone()
            .expect("the arm reached the engine");
        assert_eq!(
            engine.veda.as_ref().unwrap().reference,
            gen_core::VedaBudget::KeyTiles(12)
        );
        assert_eq!(
            engine.veda.as_ref().unwrap().full_attention_steps,
            vec![0, 3]
        );
        assert_eq!(
            (engine.steps, engine.scheduler_shift),
            (Some(steps), Some(shift)),
            "{lora_id} must drive its OWN (steps, video shift) to the engine"
        );
        // The ref2v arm additionally has to have gone through the REFERENCE path to get here, or
        // the partition this variant is distilled for is still unproved at the seam. The
        // conditioning the arm built is what discriminates.
        if model == "minimax_h3_ref" {
            assert!(
                engine
                    .conditioning
                    .iter()
                    .any(|item| matches!(item, gen_core::Conditioning::Reference { .. })),
                "the ref2v arm must reach the engine carrying its reference, not as a bare t2va \
                 request that happened to resolve the same recipe: {:?}",
                engine.conditioning
            );
        }
    }
}

/// Explicit Advanced controls override the selected accelerator’s recommended defaults.
#[cfg(target_os = "macos")]
#[test]
fn explicit_steps_and_shift_override_the_variant_defaults() {
    let tiers = minimax_h3_tier_root("mm_override_", &["q4"], &["transformer", "transformer_ref"]);
    let base = minimax_h3_base_root("mm_override_base_");
    let probe = ArmProbe::default();
    let lora = minimax_h3_turbo_lora(tiers.path(), "minimax_h3_turbo_8step");
    // 6 is neither the variant's 8, nor the model default 50, nor the other variants' 4 — so no
    // value elsewhere in the system can produce this number by accident. 9.0 is likewise not the
    // variant's/engine's 12.0 nor the 768p variant's 6.0.
    let request = minimax_h3_request(
        "minimax_h3",
        json!({ "loras": [lora], "advanced": { "steps": 6, "schedulerShift": 9.0 } }),
    );

    drive_minimax_h3_arm(tiers.path(), base.path(), &probe, &request).expect("the job runs");
    let engine = probe
        .request
        .lock()
        .unwrap()
        .clone()
        .expect("the arm reached the engine");
    assert_eq!(
        engine.steps,
        Some(6),
        "an explicit step count must win over the variant's own"
    );
    assert_eq!(
        engine.scheduler_shift,
        Some(9.0),
        "Advanced shift overrides the recommended Turbo default"
    );
}

/// Two accelerators asking for different schedules are refused BEFORE anything loads.
///
/// A render has one schedule; silently picking the first would run a job at numbers the user can see
/// they did not choose. `probe.loaded()` makes this a pre-load assertion — the refusal must not cost
/// a 53 GB text-encoder load.
#[cfg(target_os = "macos")]
#[test]
fn two_conflicting_turbo_variants_are_refused_before_the_load() {
    let tiers = minimax_h3_tier_root("mm_conflict_", &["q4"], &["transformer", "transformer_ref"]);
    let base = minimax_h3_base_root("mm_conflict_base_");
    let probe = ArmProbe::default();
    let request = minimax_h3_request(
        "minimax_h3",
        json!({
            "loras": [
                minimax_h3_turbo_lora(tiers.path(), "minimax_h3_turbo_4step_768p"),
                minimax_h3_turbo_lora(tiers.path(), "minimax_h3_turbo_8step"),
            ]
        }),
    );

    let message = drive_minimax_h3_arm(tiers.path(), base.path(), &probe, &request)
        .err()
        .expect("two different schedules cannot both govern one render")
        .to_string();
    assert!(
        message.contains("MiniMax-H3 Turbo (4-step, 768p)")
            && message.contains("MiniMax-H3 Turbo (8-step)"),
        "the refusal names both adapters: {message}"
    );
    assert!(
        !probe.loaded(),
        "a contradictory selection must be refused before the load"
    );
}

/// A plain (non-accelerator) MiniMax-H3 LoRA loads its weights and leaves the schedule alone.
///
/// The complement of the chain test: it proves the adapter plumbing is genuinely general rather than
/// a turbo-only special case, and that the recipe keys on the catalog id rather than on "any LoRA is
/// present".
#[cfg(target_os = "macos")]
#[test]
fn a_plain_minimax_h3_lora_loads_without_changing_the_schedule() {
    let tiers = minimax_h3_tier_root("mm_plain_", &["q4"], &["transformer", "transformer_ref"]);
    let base = minimax_h3_base_root("mm_plain_base_");
    let probe = ArmProbe::default();
    let lora = minimax_h3_turbo_lora(tiers.path(), "some_user_style_lora");
    let request = minimax_h3_request("minimax_h3", json!({ "loras": [lora] }));

    let (_decoded, raw) = drive_minimax_h3_arm(tiers.path(), base.path(), &probe, &request)
        .expect("a job carrying a plain LoRA runs");
    let engine = probe
        .request
        .lock()
        .unwrap()
        .clone()
        .expect("the arm reached the engine");
    assert_eq!(
        (engine.steps, engine.scheduler_shift),
        (None, None),
        "a LoRA with no declared recipe must not move the schedule"
    );
    let spec = probe.spec.lock().unwrap().clone().expect("a load ran");
    assert_eq!(
        spec.adapters.len(),
        1,
        "…and must still be LOADED — the plumbing is general, not turbo-only"
    );
    assert_eq!(raw["minimaxH3Turbo"], json!("off"));
}

// ---- Plan-backed video routing refusals (epic 20398, sc-20651) ----

/// The MLX-lane twin of the candle refusals below (sc-20651 feature-end review minor).
///
/// Non-H3 plan-backed entries have no MLX plan lane. The router now refuses them before the
/// builtin-id ladder (sc-26680), rather than allowing the procedural stub arm. The legacy weight
/// gate remains a second refusal boundary. Removing the plan alone preserves stub routing.
#[cfg(target_os = "macos")]
#[test]
fn a_plan_backed_video_request_refuses_on_macos_instead_of_reaching_the_stub() {
    let settings = crate::test_env::offline_settings();
    let payload = |entry: Value| {
        request(json!({
            "projectId": "project-1",
            "model": "imported_wan_2_2_abc123",
            "mode": "text_to_video",
            "prompt": "a fox",
            "modelManifestEntry": entry
        }))
    };

    let plan_backed = payload(json!({
        "id": "imported_wan_2_2_abc123",
        "family": "wan-video",
        "importPlan": { "checkpointId": "ckpt_wan_abc123" }
    }));
    assert_eq!(
        resolve_video_route(&plan_backed, &settings),
        VideoRoute::NoPlanLane,
        "a plan-backed Wan entry must be refused before the builtin-id ladder"
    );
    let message = match wan::ensure_video_engine_weights(&plan_backed, &settings) {
        Err(WorkerError::InvalidPayload(message)) => message,
        Err(other) => panic!("expected an InvalidPayload refusal, got {other:?}"),
        Ok(()) => panic!("a plan-backed entry must never pass the gate that guards stub output"),
    };
    assert!(
        message.contains("[checkpoint-plan:no-video-lane]")
            && message.contains("\"ckpt_wan_abc123\""),
        "the refusal must carry the shared tag and name the checkpoint: {message}"
    );

    // Control: without the plan the same id keeps its pre-epic behaviour — through the gate, to the
    // stub — so the refusal is keyed on the plan and nothing else.
    let unplanned = payload(json!({
        "id": "imported_wan_2_2_abc123",
        "family": "wan-video"
    }));
    assert_eq!(resolve_video_route(&unplanned, &settings), VideoRoute::Stub);
    assert!(
        wan::ensure_video_engine_weights(&unplanned, &settings).is_ok(),
        "an entry with no plan must be untouched by this gate"
    );
}

/// A `VideoRequest` for an imported plan-backed checkpoint: `family` + `importPlan.checkpointId` on
/// the forwarded `modelManifestEntry`, no installed component paths.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn plan_backed_video_request(family: &str, mode: &str) -> VideoRequest {
    request(json!({
        "projectId": "project-1",
        "model": "imported_wan_2_2_abc123",
        "mode": mode,
        "prompt": "a fox",
        "modelManifestEntry": {
            "id": "imported_wan_2_2_abc123",
            "family": family,
            "importPlan": { "checkpointId": "ckpt_wan_abc123" }
        }
    }))
}

/// The message every plan-backed router refusal must carry, asserted through the ROUTER accessor so
/// a refusal that stops at a resolver and is swallowed on the way out still fails.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn plan_backed_router_refusal(request: &VideoRequest, settings: &Settings) -> String {
    match resolve_candle_video_route_for_test(request, settings) {
        Err(WorkerError::InvalidPayload(message)) => message,
        Err(other) => panic!("expected an InvalidPayload refusal, got {other:?}"),
        Ok(()) => panic!("a plan-backed entry must never resolve to a renderable route here"),
    }
}

/// **The video twin of `into_unclaimed_refusal`.** `resolve_candle_video_route`'s terminal arm is
/// `CandleVideoRoute::Stub`, which COMPLETES the job with procedural video — and the
/// `!backend_candle_enabled` early-out reached it before any plan-backed check existed, so an
/// imported checkpoint on a candle-disabled worker SUCCEEDED with a moving gradient.
///
/// The control at the end is what makes this an assertion about the plan rather than about the
/// setting: the identical request WITHOUT `importPlan` still resolves, so only the plan flips it.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn a_plan_backed_video_request_refuses_instead_of_stubbing_when_candle_is_disabled() {
    let settings = Settings {
        backend_candle_enabled: false,
        ..crate::test_env::offline_settings()
    };
    let message = plan_backed_router_refusal(
        &plan_backed_video_request("wan-video", "text_to_video"),
        &settings,
    );
    assert!(
        message.contains("[checkpoint-plan:no-video-lane]")
            && message.contains("\"ckpt_wan_abc123\"")
            && message.contains("candle backend is disabled"),
        "the refusal must name the checkpoint and the reason: {message}"
    );

    // Control: the same disabled worker still stubs a NON-plan-backed request, unchanged.
    assert!(
        resolve_candle_video_route_for_test(
            &request(json!({
                "projectId": "project-1",
                "model": "wan_2_2",
                "mode": "text_to_video",
                "prompt": "a fox"
            })),
            &settings,
        )
        .is_ok(),
        "the refusal must be keyed on the plan, not on the disabled backend"
    );
}

/// The `replace_person` / `extend_clip` / `video_bridge` arms are evaluated BEFORE the ComfyUI Wan
/// arm, so an imported checkpoint on those modes used to be routed into a builtin Wan-VACE /
/// SCAIL-2 lane that loads SceneWorks' own weights and never reads the plan's bytes — a silent
/// substitution, not a stub. It must refuse by name instead, and the refusal must say which mode
/// the plan-backed lane actually serves.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn a_plan_backed_video_request_refuses_every_mode_the_plan_lane_does_not_serve() {
    let settings = Settings {
        backend_candle_enabled: true,
        ..crate::test_env::offline_settings()
    };
    for mode in [
        "replace_person",
        "extend_clip",
        "video_bridge",
        "image_to_video",
        "first_last_frame",
        "animate_character",
    ] {
        let message =
            plan_backed_router_refusal(&plan_backed_video_request("wan-video", mode), &settings);
        assert!(
            message.contains("[checkpoint-plan:no-video-lane]")
                && message.contains("\"ckpt_wan_abc123\"")
                && message.contains("text_to_video only")
                && message.contains(mode),
            "{mode} must refuse by name: {message}"
        );
    }
}

/// No candle video lane loads a checkpoint plan for any family but Wan, and the ladder's other
/// engine arms are routed off the MODEL ID — which an imported checkpoint never matches — so a
/// plan-backed entry of another family would land on `Stub`. Refuse, naming the family.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn a_plan_backed_video_request_of_a_family_with_no_video_lane_refuses_by_name() {
    let settings = Settings {
        backend_candle_enabled: true,
        ..crate::test_env::offline_settings()
    };
    let message = plan_backed_router_refusal(
        &plan_backed_video_request("ltx-video", "text_to_video"),
        &settings,
    );
    assert!(
        message.contains("[checkpoint-plan:no-video-lane]")
            && message.contains("\"ckpt_wan_abc123\"")
            && message.contains("\"ltx-video\""),
        "the refusal must name the checkpoint and the family: {message}"
    );
}

/// The committed LTX-2.5 weights file inventory records per-file sizes of ONE artifact revision,
/// and every component-delta row in `config/memory-anchors.json` is recomputed from it. That only
/// holds while the inventory describes the revision the product actually ships, so the two are
/// bound here: a pin bump that moves [`LTX25_BUNDLE_REVISION`] without regenerating the inventory
/// reds this test instead of leaving the drift to a grep sweep.
///
/// Shape, not population: it asserts the two agree and pins neither value.
#[cfg(native_lane)]
#[test]
fn the_ltx25_weights_inventory_describes_the_shipped_bundle_revision() {
    const INVENTORY: &str = include_str!("../../../../config/ltx25-weights-file-inventory.json");
    let inventory: serde_json::Value =
        serde_json::from_str(INVENTORY).expect("the weights inventory parses");
    assert_eq!(
        inventory["repo"].as_str(),
        Some(LTX25_BUNDLE_REPO),
        "the inventory must describe the shipped LTX-2.5 bundle repository"
    );
    assert_eq!(
        inventory["revision"].as_str(),
        Some(LTX25_BUNDLE_REVISION),
        "config/ltx25-weights-file-inventory.json is pinned to a different revision than the \
         shipped bundle — regenerate it for the new pin, or the component deltas price files from \
         a revision the product does not load"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_veda_enabled_and_off_reach_the_real_offline_load_and_request_seams() {
    for enabled in [None, Some(false), Some(true)] {
        let tiers =
            minimax_h3_tier_root("mm_veda_arm_", &["q4"], &["transformer", "transformer_ref"]);
        let base = minimax_h3_base_root("mm_veda_base_");
        let probe = ArmProbe::default();
        let advanced = enabled
            .map(|enabled| json!({"veda":{"enabled":enabled}}))
            .unwrap_or(json!({}));
        let request = minimax_h3_request("minimax_h3", json!({"advanced":advanced}));
        drive_minimax_h3_arm(tiers.path(), base.path(), &probe, &request).unwrap();
        let req = probe.request.lock().unwrap().clone().unwrap();
        assert_eq!(req.veda.as_ref().map(|v| v.enabled), enabled.filter(|v| *v));
        assert!(
            !probe
                .spec
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .components
                .contains_key("veda_predictor"),
            "empty offline cache must not stage a predictor or fetch one, even when enabled"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_veda_complete_controls_reach_native_request_without_changing_tiers_or_turbo() {
    for tier in ["q4", "q8", "bf16"] {
        let tiers = minimax_h3_tier_root(
            "mm_veda_full_",
            &[tier],
            &["transformer", "transformer_ref"],
        );
        let base = minimax_h3_base_root("mm_veda_full_base_");
        let probe = ArmProbe::default();
        let lora = minimax_h3_turbo_lora(tiers.path(), "minimax_h3_turbo_8step");
        let controls = json!({"enabled":true,"generated":"32","reference":"0%","fullAttentionLayers":"49,2–0","fullAttentionSteps":"0;7"});
        let request = minimax_h3_request(
            "minimax_h3",
            json!({"loras":[lora],"advanced":{"veda":controls,"mlxQuantize": if tier == "bf16" { 0 } else if tier == "q8" { 8 } else { 4 }}}),
        );
        let (_, raw) = drive_minimax_h3_arm(tiers.path(), base.path(), &probe, &request).unwrap();
        let captured = probe.request.lock().unwrap().clone().unwrap();
        let veda = captured.veda.unwrap();
        assert_eq!(veda.generated, gen_core::VedaBudget::KeyTiles(32));
        assert_eq!(veda.reference, gen_core::VedaBudget::SparsityPercent(0.0));
        assert_eq!(veda.full_attention_layers, vec![0, 1, 2, 49]);
        assert_eq!(veda.full_attention_steps, vec![0, 7]);
        assert_eq!(captured.steps, Some(8));
        assert_eq!(
            probe.spec.lock().unwrap().as_ref().unwrap().adapters.len(),
            1
        );
        assert_eq!(raw["veda"], controls);
        assert_eq!(raw["minimaxH3Tier"], tier);
        assert!(!probe
            .spec
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .components
            .contains_key("veda_predictor"));
    }
}
#[cfg(native_lane)]
#[test]
fn minimax_h3_veda_shared_native_conversion_matches_frozen_contract_and_refuses_before_work() {
    for model in ["minimax_h3", "minimax_h3_ref"] {
        for (generated, reference) in [("90%", "12"), ("32", "0%"), ("2.5%", "99.9%")] {
            let request = minimax_h3_request(
                model,
                json!({"advanced":{"veda":{"enabled":true,"generated":generated,"reference":reference,"fullAttentionLayers":"2–0;49","fullAttentionSteps":"7~0"}}}),
            );
            let v = super::minimax_h3::requested_h3_veda(&request, Some(8))
                .unwrap()
                .unwrap();
            assert_eq!(
                v.generated,
                generated.parse::<gen_core::VedaBudget>().unwrap()
            );
            assert_eq!(
                v.reference,
                reference.parse::<gen_core::VedaBudget>().unwrap()
            );
            assert_eq!(
                v.full_attention_layers,
                gen_core::VedaRequest::parse_indices("2–0;49", 50).unwrap()
            );
            assert_eq!(
                v.full_attention_steps,
                gen_core::VedaRequest::parse_indices("7~0", 8).unwrap()
            );
            v.validate(50, 8).unwrap();
        }
    }
    for wire in [
        json!({"enabled":"true"}),
        json!({"enabled":false,"reference":"100%"}),
        json!({"enabled":true,"fullAttentionSteps":"4"}),
    ] {
        let payload = json!({"projectId":"p","model":"minimax_h3","prompt":"a fox",
            "advanced":{"veda":wire}});
        let payload = payload.as_object().unwrap();
        match VideoRequest::from_resolved(payload, payload) {
            Err(_) => {}
            Ok(request) => {
                assert!(super::minimax_h3::requested_h3_veda(&request, Some(4)).is_err())
            }
        }
    }
}
// The report getter must run after generate, on the same generator, for each job.
#[cfg(native_lane)]
#[test]
fn veda_outcome_survives_post_generation_conversion_and_never_replays_stale_facts() {
    struct OutcomeGenerator {
        inner: ProbeGenerator,
        next: std::cell::RefCell<Option<gen_core::VedaExecutionReport>>,
        observed: std::cell::RefCell<Option<gen_core::VedaExecutionReport>>,
    }
    impl Generator for OutcomeGenerator {
        fn descriptor(&self) -> &gen_core::ModelDescriptor {
            self.inner.descriptor()
        }
        fn validate(&self, _: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }
        fn veda_execution_report(&self) -> Option<gen_core::VedaExecutionReport> {
            self.observed.borrow().clone()
        }
        fn generate(
            &self,
            request: &GenerationRequest,
            progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            *self.observed.borrow_mut() = self.next.borrow_mut().take();
            self.inner.generate(request, progress)
        }
    }
    let generator = OutcomeGenerator {
        inner: ProbeGenerator {
            descriptor: gen_core::ModelDescriptor {
                id: "minimax_h3",
                family: "minimax_h3",
                backend: "test",
                modality: gen_core::Modality::Video,
                capabilities: Default::default(),
                required_components: &[],
                control_kinds: None,
                encoder_contract: None,
                denoiser_output_latent_space: None,
            },
            request: Default::default(),
            adapter_reports: Default::default(),
            audio: None,
        },
        next: Default::default(),
        observed: Default::default(),
    };
    let sparse = gen_core::VedaExecutionReport {
        requested: true,
        kernel: Some("actual-native-kernel".into()),
        plan: Some("trained_T".into()),
        plan_grid: Some([2, 8, 9]),
        execution_grid: Some([2, 7, 9]),
        sparse_calls: 2,
        dense_calls: 1,
        selected_token_pairs: 4375,
        dense_token_pairs: 10000,
        ..Default::default()
    };
    let controls = json!({"enabled":true,"generated":"90%","reference":"12"});
    let mut raw = json!({"veda":controls,"vedaExecution":{"effective":"forged-request-value"}});
    for report in [
        sparse,
        gen_core::VedaExecutionReport {
            requested: true,
            dense_calls: 3,
            selected_token_pairs: 10000,
            dense_token_pairs: 10000,
            fallback_reason: Some("missing managed predictor".into()),
            ..Default::default()
        },
        gen_core::VedaExecutionReport {
            requested: true,
            dense_calls: 3,
            selected_token_pairs: 10000,
            dense_token_pairs: 10000,
            fallback_reason: Some("actual-device self-test forced failure".into()),
            ..Default::default()
        },
    ] {
        *generator.next.borrow_mut() = Some(report.clone());
        let decoded = run_loaded_video_generation(
            &generator,
            VideoGenInput {
                veda: Some(gen_core::VedaRequest {
                    enabled: true,
                    ..Default::default()
                }),
                ..Default::default()
            },
            &CancelFlag::new(),
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(
            decoded.veda_execution.as_ref(),
            Some(&report.outcome_json())
        );
        let mut metrics = sceneworks_core::contracts::GenerationMetrics::default();
        wan::record_video_veda_metrics(&mut metrics, decoded.veda_execution.as_ref());
        assert_eq!(
            serde_json::to_value(&metrics).unwrap()["vedaExecution"],
            report.outcome_json()
        );
        raw = record_veda_outcome(raw, decoded.veda_execution.as_ref());
        let saved: Value = serde_json::from_str(&serde_json::to_string(&raw).unwrap()).unwrap();
        assert_eq!(saved["vedaExecution"], report.outcome_json());
        assert_eq!(saved["veda"], controls);
        if report.sparse_calls == 0 {
            assert_eq!(saved["vedaExecution"]["effective"], "dense");
            assert_eq!(saved["vedaExecution"]["totalAttentionFraction"], 1.0);
        }
    }
    let later = run_loaded_video_generation(
        &generator,
        VideoGenInput::default(),
        &CancelFlag::new(),
        &mut |_| {},
    )
    .unwrap();
    assert!(later.veda_execution.is_none());
    let mut metrics = sceneworks_core::contracts::GenerationMetrics {
        veda_execution: Some(json!({"effective":"sparse"})),
        ..Default::default()
    };
    wan::record_video_veda_metrics(&mut metrics, later.veda_execution.as_ref());
    assert!(metrics.veda_execution.is_none());
    assert!(record_veda_outcome(raw, later.veda_execution.as_ref())
        .get("vedaExecution")
        .is_none());
}

#[test]
fn veda_result_persistence_discards_request_carried_observations_without_provider_report() {
    let raw = json!({"veda":{"enabled":true},"vedaExecution":{"effective":"sparse"}});
    let cleaned = record_veda_outcome(raw, None);
    assert!(cleaned.get("vedaExecution").is_none());
    assert_eq!(cleaned["veda"]["enabled"], true);
}

#[cfg(target_os = "macos")]
struct VedaAdmissionProbe(Box<dyn Generator>);
#[cfg(target_os = "macos")]
impl Generator for VedaAdmissionProbe {
    fn descriptor(&self) -> &gen_core::ModelDescriptor {
        self.0.descriptor()
    }
    fn validate(&self, r: &GenerationRequest) -> gen_core::Result<()> {
        self.0.validate(r)
    }
    fn generate(
        &self,
        r: &GenerationRequest,
        p: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.0.generate(r, p)
    }
    fn veda_workspace_bound(
        &self,
        r: gen_core_h3::veda::workspace::Request<'_>,
    ) -> gen_core::Result<Option<gen_core_h3::veda::workspace::WorkspaceBound>> {
        if let Some(veda) = r.veda.filter(|v| v.enabled) {
            assert_eq!(veda.generated, gen_core::VedaBudget::KeyTiles(32));
            assert_eq!(veda.reference, gen_core::VedaBudget::SparsityPercent(0.0));
            assert_eq!(veda.full_attention_layers, vec![0, 1, 49]);
            assert_eq!(veda.full_attention_steps, vec![0, 7]);
            Err(gen_core::Error::Msg(
                "CPU Veda admission bound refusal before generate".into(),
            ))
        } else {
            Ok(None)
        }
    }
}
#[cfg(target_os = "macos")]
#[test]
fn minimax_h3_veda_queued_request_prices_bound_before_engine_generate() {
    for enabled in [false, true] {
        let tiers = minimax_h3_tier_root(
            "h3_veda_admission_",
            &["q4"],
            &["transformer", "transformer_ref"],
        );
        let base = minimax_h3_base_root("h3_veda_admission_base_");
        let probe = ArmProbe::default();
        let request = minimax_h3_request(
            "minimax_h3",
            json!({"advanced":{"steps":8,"veda":{"enabled":enabled,"generated":"32","reference":"0%","fullAttentionLayers":"0-1,49","fullAttentionSteps":"0,7"}}}),
        );
        let loader = probe.loader();
        let result = drive_minimax_h3_arm_in_project_with_loader(
            tiers.path(),
            base.path(),
            &request,
            &tiers.path().join("unused-project"),
            &[],
            move |id, spec| {
                let inner = loader(id, spec)?;
                Ok(Box::new(VedaAdmissionProbe(inner)))
            },
        );
        if enabled {
            let error = result
                .err()
                .expect("enabled bound refusal must propagate before generation");
            assert!(error
                .to_string()
                .contains("CPU Veda admission bound refusal"));
            assert!(probe.request.lock().unwrap().is_none());
        } else {
            assert!(result.is_ok());
            assert!(probe.request.lock().unwrap().is_some());
        }
    }
}

// Imported dense MiniMax-H3 DiT import → plan → worker → provider seam (sc-26680). A child module so
// it reuses this suite's harness (`ArmProbe`, `drive_minimax_h3_arm`, the tier/base fixtures).
#[path = "minimax_h3_import_tests.rs"]
mod minimax_h3_import_tests;

#[cfg(target_os = "macos")]
#[test]
fn shared_mlx_family_dirs_preserve_override_managed_and_snapshot_resolution() {
    let temp = tempfile::tempdir().unwrap();
    let settings = Settings {
        data_dir: temp.path().join("data"),
        ..offline_settings()
    };
    for (env, name, repo) in [
        (
            "SCENEWORKS_MLX_BERNINI_DIR",
            "bernini",
            "SceneWorks/bernini-mlx",
        ),
        (
            "SCENEWORKS_MLX_SCAIL2_DIR",
            "scail2",
            "SceneWorks/scail2-mlx",
        ),
        (
            "SCENEWORKS_MLX_KREA_REALTIME_DIR",
            "krea_realtime",
            "SceneWorks/krea-realtime-14b-mlx",
        ),
    ] {
        let managed = settings.data_dir.join("models/mlx").join(name);
        let override_dir = temp.path().join(format!("override-{name}"));
        let hub = temp.path().join("hub");
        let repo_cache = hub.join(format!("models--{}", repo.replace('/', "--")));
        let revision = "a".repeat(40);
        let snapshot = repo_cache.join("snapshots").join(&revision);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(repo_cache.join("refs")).unwrap();
        std::fs::write(repo_cache.join("refs/main"), &revision).unwrap();
        std::fs::write(snapshot.join("config.json"), "{}").unwrap();
        std::fs::create_dir_all(&managed).unwrap();
        std::fs::write(managed.join("config.json"), "{}").unwrap();
        std::fs::create_dir_all(&override_dir).unwrap();
        std::fs::write(override_dir.join("config.json"), "{}").unwrap();
        temp_env_vars(
            &[
                (env, override_dir.to_str().unwrap()),
                ("HF_HUB_CACHE", hub.to_str().unwrap()),
                ("HUGGINGFACE_HUB_CACHE", ""),
                ("HF_HOME", ""),
            ],
            || {
                assert_eq!(
                    resolve_mlx_family_dir(&settings, env, name, repo).unwrap(),
                    override_dir
                );
                std::fs::remove_file(override_dir.join("config.json")).unwrap();
                assert_eq!(
                    resolve_mlx_family_dir(&settings, env, name, repo).unwrap(),
                    managed
                );
                std::fs::remove_file(managed.join("config.json")).unwrap();
                assert_eq!(
                    resolve_mlx_family_dir(&settings, env, name, repo).unwrap(),
                    snapshot
                );
                std::fs::remove_dir_all(&repo_cache).unwrap();
                let error = resolve_mlx_family_dir(&settings, env, name, repo)
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains(env) && error.contains(repo) && error.contains("Model Manager")
                );
            },
        );
    }
}

/// Filesystem-only regression: every video adapter family preserves the exact selection token
/// through LoadSpec preparation. Neither a model nor an accelerator is loaded here.
#[cfg(native_lane)]
#[test]
fn video_prepared_adapter_tokens_reject_swaps_for_every_user_route() {
    for route in ["dense", "wan", "ltx", "h3", "krea"] {
        let data = tempfile::tempdir().unwrap();
        let dir = data.path().canonicalize().unwrap().join("loras/style");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("final.safetensors");
        write_lora_fixture(&file, Some("lokr"));
        write_lora_fixture(&dir.join("step.safetensors"), None);
        let settings = Settings {
            data_dir: data.path().to_path_buf(),
            ..crate::test_env::offline_settings()
        };
        let request = request(
            json!({"model":"ltx_2_3", "advanced":{"lightning":false}, "loras":[{"path":dir,"files":["final.safetensors"],"weight":"0.75"},{"path":file}]}),
        );
        let prepared = match route {
            "dense" => resolve_dense_adapters(&settings, &request, MAX_JOB_LORAS),
            "wan" => resolve_wan_adapters(&settings, &request, "wan2_2_ti2v_5b"),
            "h3" => super::minimax_h3::resolve_minimax_h3_adapters(&settings, &request),
            "krea" => {
                #[cfg(target_os = "macos")]
                {
                    resolve_krea_realtime_adapters(&settings, &request)
                }
                #[cfg(not(target_os = "macos"))]
                {
                    continue;
                }
            }
            _ => resolve_ltx_user_adapters(&settings, &request),
        }
        .unwrap();
        assert_eq!(prepared.len(), 2);
        assert_eq!(
            prepared.pins.len(),
            1,
            "duplicate lexical entries retain one exact token"
        );
        assert_eq!(prepared[0].path, file.canonicalize().unwrap());
        assert_eq!(prepared[0].kind, AdapterKind::Lokr);
        assert_eq!(prepared[0].scale, 0.75);
        assert_eq!(prepared[1].scale, 1.0);
        let mut spec = LoadSpec::new(WeightsSource::Dir(data.path().to_path_buf()))
            .with_adapters(prepared.specs.clone());
        // H3's source-owned receipt finalizes a full pin set first; matching classification
        // tokens must compose without replacing or weakening that finalized receipt.
        spec.prepare_with_file_pins(prepared.pins.values().cloned())
            .unwrap();
        prepared.install(&mut spec).unwrap();
        assert!(spec.prepared_file_pins().is_prepared());
        std::fs::rename(&file, dir.join("old.safetensors")).unwrap();
        write_lora_fixture(&file, None);
        assert!(
            prepared.install(&mut spec).is_err(),
            "{route} must not re-pin a swapped adapter"
        );
    }
}

#[cfg(all(unix, native_lane))]
#[test]
fn video_prepared_adapter_tokens_reconfine_directory_children_and_moe_siblings() {
    let data = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let external = outside.path().join("outside.safetensors");
    write_lora_fixture(&external, None);
    let dir = data.path().join("loras/style");
    std::fs::create_dir_all(&dir).unwrap();
    let child = dir.join("final.safetensors");
    std::os::unix::fs::symlink(&external, &child).unwrap();
    let req = request(json!({"loras":[{"path":dir,"files":["final.safetensors"]}]}));
    assert!(resolve_dense_adapters(&settings, &req, MAX_JOB_LORAS).is_err());
    let high = data.path().join("loras/pair.high_noise.safetensors");
    write_lora_fixture(&high, None);
    let low = high.with_file_name("pair.low_noise.safetensors");
    std::os::unix::fs::symlink(&external, &low).unwrap();
    let req = request(json!({"advanced":{"lightning":false},"loras":[{"path":high}]}));
    assert!(resolve_wan_adapters(&settings, &req, "wan2_2_t2v_14b").is_err());
}

#[cfg(native_lane)]
#[test]
fn video_prepared_repeated_selection_cannot_replace_the_classification_identity() {
    let data = tempfile::tempdir().unwrap();
    let file = data.path().join("loras/style.safetensors");
    write_lora_fixture(&file, None);
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let lora = json!({"path":file});
    let mut prepared = PreparedVideoAdapters::default();
    prepared.user(&settings, &lora, "ltx_2_3").unwrap();
    std::fs::rename(&file, file.with_extension("old")).unwrap();
    write_lora_fixture(&file, Some("lokr"));
    assert!(prepared.user(&settings, &lora, "ltx_2_3").is_err());
}

#[cfg(all(unix, native_lane))]
#[test]
fn video_prepared_adapter_tokens_preserve_lexical_alias_retarget_detection() {
    let data = tempfile::tempdir().unwrap();
    let first = data.path().join("loras/first.safetensors");
    let second = data.path().join("loras/second.safetensors");
    write_lora_fixture(&first, None);
    write_lora_fixture(&second, None);
    let alias = data.path().join("loras/alias.safetensors");
    std::os::unix::fs::symlink(&first, &alias).unwrap();
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let request = request(json!({"loras":[{"path":alias}]}));
    let prepared = resolve_dense_adapters(&settings, &request, MAX_JOB_LORAS).unwrap();
    assert_eq!(
        prepared[0].path, alias,
        "the caller's lexical entry must be retained"
    );
    assert_eq!(
        prepared.pins[&alias].canonical_target_path(),
        first.canonicalize().unwrap()
    );
    std::fs::remove_file(&alias).unwrap();
    std::os::unix::fs::symlink(&second, &alias).unwrap();
    let mut spec = LoadSpec::new(WeightsSource::Dir(data.path().to_path_buf()))
        .with_adapters(prepared.specs.clone());
    assert!(
        prepared.install(&mut spec).is_err(),
        "even a same-root alias retarget invalidates classification"
    );
}

#[cfg(native_lane)]
#[test]
fn video_prepared_ltx_auto_distill_classification_and_load_retain_one_token() {
    let _env = crate::test_env::isolate_hf_cache();
    let data = tempfile::tempdir().unwrap();
    let repo = "example/distill";
    let snapshot = crate::huggingface_repo_cache_path(data.path(), repo)
        .unwrap()
        .join("snapshots")
        .join("b".repeat(40));
    let file = snapshot.join("distill.safetensors");
    write_lora_fixture(&file, Some("lokr"));
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    let request = request(
        json!({"model":"ltx_2_3_eros","modelManifestEntry":{"mlx":{"autoDistillLora":{"stage1Strength":1.0,"stage2Strength":0.4}},"resources":{"distilledLora":{"repo":repo,"file":"distill.safetensors"}}}}),
    );
    let prepared = resolve_ltx_adapters(&settings, &request).unwrap();
    assert_eq!(prepared[0].kind, AdapterKind::Lokr);
    assert_eq!(prepared[0].pass_scales, Some(vec![1.0, 0.4]));
    assert_eq!(prepared.pins.len(), 1);
    std::fs::rename(&file, snapshot.join("old.safetensors")).unwrap();
    write_lora_fixture(&file, None);
    let mut spec = LoadSpec::new(WeightsSource::Dir(data.path().to_path_buf()))
        .with_adapters(prepared.specs.clone());
    assert!(prepared.install(&mut spec).is_err());
}

/// A real FFmpeg showinfo stream outgrows the shared diagnostic tail in a short clip.
/// Keep every PTS and the initial time base, while bounding unrelated log/partial-line storage.
#[test]
fn seedvr2_streaming_probe_preserves_all_timing_beyond_the_diagnostic_tail() {
    let frames = 1200_u64;
    let pts: Vec<String> = (0..frames).map(|i| (i * 1001).to_string()).collect();
    let refs: Vec<&str> = pts.iter().map(String::as_str).collect();
    let mut log = String::from(
        "Input Video: h264, yuv420p, 1920x1080\nOutput Video: wrapped_avframe, yuv420p, 960x540\n",
    );
    log.push_str(&showinfo_log("1/30000", "30000/1001", &refs));
    log.push_str(&"unrelated metadata ".repeat(20_000));
    log.push_str(&format!("\nframe= {frames}\n"));
    let limit = sceneworks_core::media_process::STDERR_LIMIT;
    assert!(log.len() > 4 * limit);
    assert_eq!(
        parse_seedvr2_source_timing(&log[log.len() - limit..], frames),
        None,
        "the former tail-only consumer loses the initial time base and frames"
    );
    for chunk_size in [7, 8192, log.len()] {
        let mut collector = sceneworks_core::media_process::ParsedStderr::new(
            Seedvr2ProbeCollector::default(),
            Seedvr2ProbeCollector::read_line,
        );
        for chunk in log.as_bytes().chunks(chunk_size) {
            collector.push(chunk);
            assert!(collector.buffered_log_bytes() <= 2 * limit);
        }
        let collector = collector.complete();
        assert!(collector.as_ref().len() <= limit);
        let (probe, timing) = collector
            .data
            .result()
            .expect("complete structured timing survives every chunk split");
        assert_eq!(
            probe,
            Seedvr2SourceProbe {
                frame_count: frames,
                width: 960,
                height: 540
            }
        );
        assert_eq!(
            timing.frames,
            Seedvr2Timing::Constant {
                num: 30000,
                den: 1001
            }
        );
        assert_eq!(timing.start_micros, 0);
    }
}

#[cfg(all(unix, native_lane))]
#[tokio::test]
async fn seedvr2_streaming_probe_uses_the_shared_process_lifecycle_for_long_logs() {
    // Shell emits only a recorded showinfo-shaped transport fixture; no media/model inference.
    let script = r#"
        printf 'Output Video: wrapped_avframe, yuv420p, 16x16\n' >&2
        printf '[Parsed_showinfo_0 @ 0x1] config in time_base: 1/30000, frame_rate: 30/1\n' >&2
        i=0
        while [ "$i" -lt 1200 ]; do
            printf '[Parsed_showinfo_0 @ 0x1] n: %d pts: %d pts_time:0 fmt:yuv420p s:16x16 diagnostic-padding\n' "$i" "$((i * 1000))" >&2
            i=$((i + 1))
        done
        printf 'frame= 1200\n' >&2
    "#;
    let (probe, timing) = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        probe_seedvr2_with_context(vec!["sh".into(), "-c".into(), script.into()], None),
    )
    .await
    .expect("bounded fixture process")
    .expect("complete process timing");
    assert_eq!(
        probe,
        Seedvr2SourceProbe {
            frame_count: 1200,
            width: 16,
            height: 16
        }
    );
    assert_eq!(timing.frames, Seedvr2Timing::Constant { num: 30, den: 1 });
}

/// SW-7285 S1 fixture: the shipped `model_id` entry with its `mlx_repo` packed q4/q8 rows twinned
/// onto `candle_repo` (MLX narrowed to macOS, the twin for windows/linux) — the manifest shape a
/// family's Candle-twin story ships.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
fn sw7285_twinned_entry(model_id: &str, mlx_repo: &str, candle_repo: &str) -> Value {
    let manifest =
        sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc").unwrap();
    let mut entry = manifest["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == model_id)
        .unwrap()
        .clone();
    let downloads = entry["downloads"].as_array_mut().unwrap();
    // A family whose twin already ships (SW-7285) drops it, so the fixture pin is the only twin.
    downloads.retain(|row| row["repo"] != candle_repo);
    let mut twins = Vec::new();
    for row in downloads.iter_mut() {
        if matches!(row["variant"].as_str(), Some("q4" | "q8")) && row["repo"] == mlx_repo {
            row["platforms"] = json!(["macos"]);
            let mut twin = row.clone();
            twin["repo"] = json!(candle_repo);
            twin["revision"] = json!("c0ffee0000000000000000000000000000000002");
            twin["platforms"] = json!(["windows", "linux"]);
            twins.push(twin);
        }
    }
    assert!(!twins.is_empty());
    downloads.extend(twins);
    entry
}

/// SW-7285 S1: the Candle LTX bundle binds the OS twin row for a packed tier (LTX-2.5 and 2.3), and
/// keeps the immutable MLX bundle for bf16.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_ltx_packed_tiers_bind_the_os_candle_twin_row() {
    for (model, engine, mlx, candle, published_revision) in [
        (
            "ltx_2_5",
            "ltx_2_5_distilled",
            LTX25_BUNDLE_REPO,
            "SceneWorks/ltx-2.5-candle",
            "7ff1e7230bb555f37c55cd55a343e51289e3897e",
        ),
        (
            "ltx_2_3",
            "ltx_2_3_distilled",
            LTX_BUNDLE_REPO,
            "SceneWorks/ltx-2.3-candle",
            "b308ef3423d6320f325a2ef52333e7c2f7fc6591",
        ),
    ] {
        let twin = sw7285_twinned_entry(model, mlx, candle);
        let shipped = sceneworks_core::builtin_manifests::builtin_manifest("builtin.models.jsonc")
            .unwrap()["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == model)
            .unwrap()
            .clone();
        for (bits, twinned) in [(4, true), (8, true), (0, false)] {
            let with = |entry: &Value| {
                request(json!({
                    "projectId": "p",
                    "model": model,
                    "advanced": { "mlxQuantize": bits },
                    "modelManifestEntry": entry,
                }))
            };
            let source = candle_ltx_twin_source(&with(&twin), engine);
            assert_eq!(
                source.as_ref().map(|source| source.repo.as_str()),
                twinned.then_some(candle),
                "{model} bits={bits}"
            );
            if let Some(source) = source {
                assert_eq!(source.revision, "c0ffee0000000000000000000000000000000002");
            }
            // The shipped catalog declares the published twin (SW-7285 wave 2): packed tiers bind
            // it at its own pin; bf16 keeps the MLX bundle.
            let published = candle_ltx_twin_source(&with(&shipped), engine);
            assert_eq!(
                published.as_ref().map(|source| source.repo.as_str()),
                twinned.then_some(candle),
                "{model} bits={bits} (shipped)"
            );
            if let Some(source) = published {
                assert_eq!(source.revision, published_revision, "{model}");
            }
        }
        // A mismatched engine/model pair is never redirected.
        let eros = request(json!({
            "projectId": "p", "model": "ltx_2_3_eros", "advanced": { "mlxQuantize": 4 },
            "modelManifestEntry": twin,
        }));
        assert_eq!(candle_ltx_twin_source(&eros, "ltx_2_3_distilled"), None);
    }
}

/// SW-7285 S1: the Candle LTX-2.3 twin tier is `<twin snapshot>/<tier>` exactly (no MLX bundle
/// parent-revision scan), and only a complete tier resolves.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_ltx_2_3_twin_tier_resolves_under_the_twin_root_only() {
    let root = tempfile::tempdir().unwrap();
    let q4 = root.path().join("q4");
    std::fs::create_dir_all(&q4).unwrap();
    let req = request(json!({
        "projectId": "p", "model": "ltx_2_3", "advanced": { "mlxQuantize": 4 },
    }));
    assert_eq!(
        candle_ltx_twin_tier_subdir(root.path(), "ltx_2_3_distilled", "ltx_2_3", &req),
        None,
        "an incomplete tier never resolves"
    );
    std::fs::write(q4.join("transformer.safetensors"), b"w").unwrap();
    std::fs::write(q4.join("quantize_config.json"), b"{}").unwrap();
    assert_eq!(
        candle_ltx_twin_tier_subdir(root.path(), "ltx_2_3_distilled", "ltx_2_3", &req),
        Some((q4, None))
    );
}

/// SW-7285 S1: SCAIL-2's Model-Manager tier binds the OS twin row for q4/q8 (its error names the
/// twin pin it looked for) and the pinned MLX re-host for bf16 and the shipped catalog.
#[cfg(all(not(target_os = "macos"), feature = "backend-candle"))]
#[test]
fn candle_scail2_packed_tiers_bind_the_os_candle_twin_row() {
    let _env = crate::test_env::EnvVars::set(&[
        ("HF_HUB_CACHE", ""),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", ""),
    ]);
    let data = tempfile::tempdir().unwrap();
    let settings = Settings {
        data_dir: data.path().to_path_buf(),
        ..crate::test_env::offline_settings()
    };
    const CANDLE: &str = "SceneWorks/scail2-candle";
    let twin = sw7285_twinned_entry("scail2_14b", SCAIL2_REPO, CANDLE);
    let twin = twin.as_object().unwrap();
    for tier in [Scail2CandleTier::Q4, Scail2CandleTier::Q8] {
        let error = resolve_managed_candle_scail2_model_for_entry(&settings, twin, tier)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(CANDLE) && error.contains("c0ffee0000000000000000000000000000000002"),
            "{error}"
        );
        // The shipped catalog declares the published twin (SW-7285): its packed tiers bind
        // `SceneWorks/scail2-candle` at its own pin, never the MLX re-host.
        let shipped = resolve_managed_candle_scail2_model(&settings, tier)
            .unwrap_err()
            .to_string();
        assert!(
            shipped.contains(CANDLE)
                && shipped.contains("b091ec1e6b8e528b55707d4dc88c4f49a4c1ae6e"),
            "{shipped}"
        );
    }
    let bf16 =
        resolve_managed_candle_scail2_model_for_entry(&settings, twin, Scail2CandleTier::Bf16)
            .unwrap_err()
            .to_string();
    assert!(bf16.contains(SCAIL2_REPO), "{bf16}");

    // A complete twin q4 tier resolves from the twin snapshot.
    let snapshot = huggingface_repo_cache_path(data.path(), CANDLE)
        .unwrap()
        .join("snapshots")
        .join("c0ffee0000000000000000000000000000000002")
        .join("q4");
    std::fs::create_dir_all(&snapshot).unwrap();
    for file in runtime_cuda::providers::scail2::SHARED_TIER_FILES {
        std::fs::write(snapshot.join(file), b"").unwrap();
    }
    // The twin's real marker: GGML block storage, no MLX group size.
    std::fs::write(
        snapshot.join("config.json"),
        serde_json::to_vec(&json!({ "quantization": { "bits": 4, "storage": "ggml" } })).unwrap(),
    )
    .unwrap();
    assert_eq!(
        resolve_managed_candle_scail2_model_for_entry(&settings, twin, Scail2CandleTier::Q4)
            .unwrap()
            .model_dir,
        snapshot
    );
    // A GGML marker that names the wrong width is still refused.
    std::fs::write(
        snapshot.join("config.json"),
        serde_json::to_vec(&json!({ "quantization": { "bits": 8, "storage": "ggml" } })).unwrap(),
    )
    .unwrap();
    assert!(
        resolve_managed_candle_scail2_model_for_entry(&settings, twin, Scail2CandleTier::Q4)
            .is_err()
    );
}
