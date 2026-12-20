
#[test]
fn now_matches_python_second_precision() {
    let value = now_rfc3339();

    assert!(value.ends_with('Z'));
    assert!(!value.trim_end_matches('Z').contains('.'));
}

#[test]
fn ffmpeg_helper_shapes_match_python_timeline_exporter() {
    assert_eq!(output_dimensions("16:9", 720), (1280, 720));
    assert_eq!(output_dimensions("9:16", 720), (720, 1280));
    assert_eq!(output_dimensions("1:1", 721), (722, 722));

    let concat = concat_file_contents(
        [
            PathBuf::from(r"C:\renders\clip one's.mp4"),
            PathBuf::from("nested/two.mp4"),
        ]
        .iter(),
    );
    assert!(concat.contains("C:/renders/clip one'\\''s.mp4"));
    assert!(concat.contains("file 'nested/two.mp4'"));

    let asset_id = fresh_asset_id();
    assert!(asset_id.starts_with("asset_"));
    assert_eq!(asset_id.len(), "asset_".len() + 32);
    assert!(asset_id["asset_".len()..]
        .chars()
        .all(|character| character.is_ascii_hexdigit()));
}

#[test]
fn plan_segments_inserts_gaps_and_totals_duration() {
    let items = vec![
        json!({"assetId": "a", "timelineStart": 1.0, "timelineEnd": 3.0}),
        json!({"assetId": "b", "timelineStart": 3.0, "timelineEnd": 5.0}),
        json!({"assetId": "c", "timelineStart": 6.5, "timelineEnd": 8.0}),
    ];

    let (plan, duration) = plan_segments(&items).expect("plan succeeds");

    assert_eq!(plan.len(), 3);
    // Leading hole before the first item becomes a black gap.
    assert_eq!(plan[0].leading_gap, Some(1.0));
    // Abutting items leave no gap.
    assert_eq!(plan[1].leading_gap, None);
    // Interior hole between items becomes a gap of the missing span.
    assert_eq!(plan[2].leading_gap, Some(1.5));
    // Total duration is the running max of item ends.
    assert_eq!(duration, 8.0);
}

#[test]
fn plan_segments_carries_item_transitions() {
    let items = vec![
        json!({
            "assetId": "a",
            "timelineStart": 0.0,
            "timelineEnd": 2.0,
            "transitionIn": {"type": "crossfade", "duration": 0.8}
        }),
        json!({"assetId": "b", "timelineStart": 2.0, "timelineEnd": 4.0}),
    ];

    let (plan, _) = plan_segments(&items).expect("plan succeeds");

    assert_eq!(plan[0].transition.as_deref(), Some("crossfade"));
    assert_eq!(plan[0].transition_duration, 0.8);
    // Missing transitionIn falls back to the default transition duration.
    assert_eq!(plan[1].transition, None);
    assert_eq!(
        plan[1].transition_duration,
        DEFAULT_TRANSITION_DURATION_SECONDS
    );
}

#[test]
fn plan_segments_rejects_nonpositive_item_span() {
    let items = vec![json!({"assetId": "a", "timelineStart": 2.0, "timelineEnd": 2.0})];

    let error = plan_segments(&items).expect_err("zero-length span rejects");

    assert!(matches!(error, WorkerError::InvalidPayload(_)));
    assert!(error.to_string().contains("timelineEnd must be greater"));
}

#[test]
fn person_detection_jitter_uses_python_sha256_bytes() {
    let detections = candidate_people(1280, 720, "asset_source_clip", 1.25);

    assert_eq!(detections[0]["box"]["x"].as_f64(), Some(0.338));
    assert_eq!(detections[1]["box"]["x"].as_f64(), Some(0.579));
    assert_eq!(detections[2]["box"]["x"].as_f64(), Some(0.134));
}

#[test]
fn missing_crossfade_duration_defaults_to_python_mux_duration() {
    let missing = json!(null);
    assert_eq!(
        value_f64(&missing, DEFAULT_TRANSITION_DURATION_SECONDS),
        0.5
    );
    assert_eq!(crossfade_duration(0.5), 0.5);
    assert_eq!(crossfade_duration(0.0), 0.1);
    assert_eq!(crossfade_duration(2.0), 1.5);
}

#[test]
fn path_and_error_helpers_are_bounded_and_defensive() {
    let temp = tempdir().expect("tempdir creates");
    let error = safe_project_path(temp.path(), "").expect_err("empty relative path rejects");
    assert!(matches!(error, WorkerError::InvalidPayload(message)
        if message == "Project-relative path is required."));

    // sc-4278 / F-MLXW-14: load_reference_image and resolve_clip_media_path route
    // sidecar-sourced media paths through safe_project_path, so a traversal or
    // absolute path (from a poisoned, user-editable sidecar) must be rejected
    // rather than escaping the project.
    for unsafe_rel in ["../../etc/passwd", "assets/../../secret.png", "/etc/passwd"] {
        let error = safe_project_path(temp.path(), unsafe_rel)
            .expect_err("traversal/absolute path rejects");
        assert!(
            error.to_string().contains("Unsafe project-relative path"),
            "{unsafe_rel} should be rejected as unsafe, got {error}"
        );
    }
    // A normal project-relative media path still resolves under the project root.
    let safe = safe_project_path(temp.path(), "assets/images/x.png").expect("safe path resolves");
    let canonical_root = temp.path().canonicalize().expect("project root resolves");
    assert_eq!(safe, canonical_root.join("assets/images/x.png"));
    assert!(safe.ends_with("assets/images/x.png"));

    let noisy = (0..100)
        .map(|index| format!("line {index} caf\u{e9}"))
        .collect::<Vec<_>>()
        .join("\n");
    let tail = bounded_tail(&noisy, 10, 37);

    assert!(tail.contains("caf\u{e9}"));
    assert!(!tail.contains("line 1 "));
    assert_eq!(tail.chars().count(), 37);
    assert_eq!(bounded_tail("aé日", 1, 2), "é日");
    assert_eq!(bounded_tail("aé日", 1, 0), "");
}

#[test]
fn model_destinations_are_constrained_to_data_models() {
    let temp = tempdir().expect("tempdir creates");
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = temp.path().to_path_buf();
    // sc-9812: the confinement helpers canonicalize the deepest existing ancestor of a
    // (possibly not-yet-created) target, so the returned path is expressed via the
    // canonical data-dir root (on macOS `/var` -> `/private/var`). Build the expected
    // prefix from the canonical tempdir so `starts_with` matches.
    let canonical_root = temp.path().canonicalize().expect("tempdir canonicalizes");
    let models_root = super::normalize_absolute_path(&canonical_root.join("models"))
        .expect("models root normalizes");
    let fallback = temp.path().join("models").join("fallback");

    // model_download/model_import: a targetDir under data/models is accepted.
    let mut payload = JsonObject::new();
    payload.insert(
        "targetDir".to_owned(),
        Value::String(
            temp.path()
                .join("models")
                .join("z_image_turbo")
                .display()
                .to_string(),
        ),
    );
    let resolved = resolve_model_import_target(&settings, &payload, fallback.clone())
        .expect("destination under data/models is accepted");
    assert!(resolved.starts_with(&models_root));

    // No targetDir falls back to the supplied (contained) default.
    let resolved_fallback =
        resolve_model_import_target(&settings, &JsonObject::new(), fallback.clone())
            .expect("fallback under data/models is accepted");
    assert!(resolved_fallback.starts_with(&models_root));

    // A targetDir outside data/models is rejected (arbitrary write blocked).
    let mut escape = JsonObject::new();
    escape.insert(
        "targetDir".to_owned(),
        Value::String(
            temp.path()
                .join("ssh")
                .join("authorized_keys")
                .display()
                .to_string(),
        ),
    );
    let error = resolve_model_import_target(&settings, &escape, fallback)
        .expect_err("destination outside data/models is rejected");
    assert!(error.to_string().contains("data/models"));

    // model_convert: only a direct child of the managed MLX conversion root is accepted.
    let ok = resolve_model_convert_output(
        &settings.data_dir,
        &temp
            .path()
            .join("models")
            .join("mlx")
            .join("wan")
            .display()
            .to_string(),
    )
    .expect("direct MLX convert output is accepted");
    assert_eq!(ok.parent(), Some(models_root.join("mlx").as_path()));

    let nested = temp
        .path()
        .join("models")
        .join("mlx")
        .join("nested")
        .join("wan")
        .display()
        .to_string();
    let nested_error = resolve_model_convert_output(&settings.data_dir, &nested)
        .expect_err("nested output falls outside the finalizer/recovery contract");
    assert!(nested_error.to_string().contains("direct child"));

    let wrong_managed_root = temp
        .path()
        .join("models")
        .join("custom")
        .display()
        .to_string();
    let wrong_root_error = resolve_model_convert_output(&settings.data_dir, &wrong_managed_root)
        .expect_err("other managed model roots are not conversion destinations");
    assert!(wrong_root_error.to_string().contains("direct child"));

    let traversal = temp
        .path()
        .join("models")
        .join("..")
        .join("escape")
        .display()
        .to_string();
    let convert_error = resolve_model_convert_output(&settings.data_dir, &traversal)
        .expect_err("convert output escaping data/models is rejected");
    assert!(convert_error.to_string().contains("models/mlx"));
}

#[cfg(unix)]
#[test]
fn lora_paths_resolve_symlinks_before_root_check() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    let lora_dir = data_dir.join("loras");
    let outside_dir = temp.path().join("outside");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    std::fs::create_dir_all(&outside_dir).expect("outside dir creates");

    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir.clone();

    let safe = lora_dir.join("safe.safetensors");
    std::fs::write(&safe, b"safe").expect("safe lora writes");
    let normalized =
        super::normalize_app_managed_lora_path(&settings, &safe).expect("safe lora accepted");
    assert_eq!(
        normalized,
        safe.canonicalize().expect("safe lora canonicalizes")
    );

    let outside = outside_dir.join("escape.safetensors");
    std::fs::write(&outside, b"outside").expect("outside lora writes");
    let link = lora_dir.join("escape-link.safetensors");
    std::os::unix::fs::symlink(&outside, &link).expect("symlink creates");

    let error = super::normalize_app_managed_lora_path(&settings, &link)
        .expect_err("symlink target outside managed roots rejects");
    assert!(error.to_string().contains("LoRA path must be inside"));
}

/// sc-11649: the Hugging Face hub cache stores each file as an extensionless
/// `blobs/<sha>` object with a `snapshots/…/<name>.safetensors` **symlink** pointing at
/// it. Confining an HF-cached adapter canonicalizes that symlink to the blob, which has no
/// `.safetensors` extension — and mlx-rs's safetensors loader rejects an extensionless path
/// with "Unsupported file format", so every Krea 2 edit (whose required
/// `krea2_identity_edit` LoRA is HF-cached, its `installedPath` pointing straight at the
/// snapshot symlink) failed to load. The confinement must therefore return a path that both
/// resolves to the confined blob AND keeps the `.safetensors` extension the loader needs.
#[cfg(unix)]
#[test]
fn lora_paths_keep_safetensors_extension_for_hf_blob_symlink() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    // Mimic the HF hub layout under a managed root: an extensionless `blobs/<sha>` object
    // with a `snapshots/<rev>/<name>.safetensors` symlink pointing at it.
    let repo = data_dir
        .join("loras")
        .join("models--acme--krea2-identity-edit");
    let blobs = repo.join("blobs");
    let snapshot = repo.join("snapshots").join("deadbeef");
    std::fs::create_dir_all(&blobs).expect("blobs dir creates");
    std::fs::create_dir_all(&snapshot).expect("snapshot dir creates");
    let blob = blobs.join("78b403a45024d51c24b618046ec1176c346416951f8f4c6c707d1b337ae1d40f");
    std::fs::write(&blob, b"adapter").expect("blob writes");
    let link = snapshot.join("krea2_identity_edit_v1_2.safetensors");
    std::os::unix::fs::symlink(&blob, &link).expect("snapshot symlink creates");

    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir;

    // The adapter resolves (its canonical target is confined) AND the returned path keeps the
    // `.safetensors` extension mlx-rs demands — not the extensionless canonical blob.
    let resolved = super::normalize_app_managed_lora_path(&settings, &link)
        .expect("HF-cached adapter is accepted");
    assert_eq!(
        resolved.extension().and_then(|extension| extension.to_str()),
        Some("safetensors"),
        "confined adapter path must keep the .safetensors extension (got {})",
        resolved.display()
    );
    assert_eq!(
        resolved.canonicalize().expect("resolved path canonicalizes"),
        blob.canonicalize().expect("blob canonicalizes"),
        "the extension-preserving path must still name the confined blob"
    );
}

/// epic 10451 / sc-10452: an operator-configured external root (a ComfyUI `models/`
/// tree) is readable for adapters, in place — no copy into `<data>/loras`. The same
/// path is rejected when no root is configured, which is the default and therefore
/// the behaviour every existing install keeps.
#[test]
fn lora_paths_admit_operator_configured_external_roots() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(data_dir.join("loras")).expect("lora dir creates");
    // Mimic the real tree: nested subdirectory under `<root>/loras`.
    let comfy_root = temp.path().join("ComfyUI").join("models");
    let comfy_loras = comfy_root.join("loras").join("Wan");
    std::fs::create_dir_all(&comfy_loras).expect("comfy lora dir creates");
    let adapter = comfy_loras.join("detailz-wan.safetensors");
    std::fs::write(&adapter, b"adapter").expect("adapter writes");

    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir;

    // Default (no external roots): the ComfyUI file is outside every managed root.
    let error = super::normalize_app_managed_lora_path(&settings, &adapter)
        .expect_err("external path rejects while the feature is off");
    assert!(error.to_string().contains("LoRA path must be inside"));

    // Operator opts in: the very same path now resolves, canonicalized.
    settings.external_model_roots = vec![comfy_root];
    let normalized = super::normalize_app_managed_lora_path(&settings, &adapter)
        .expect("adapter under an external root is accepted");
    assert_eq!(
        normalized,
        adapter.canonicalize().expect("adapter canonicalizes")
    );
}

/// Phase 2 (sc-10668) widened the **base-model** confinement the same way: an external
/// ComfyUI base component (DiT / text-encoder / VAE) is read in place from a configured
/// root. Off by default it rejects; opted in it resolves; a sibling stays rejected.
#[test]
fn model_paths_admit_operator_configured_external_roots() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(&data_dir).expect("data dir creates");
    let comfy_root = temp.path().join("ComfyUI").join("models");
    let unet = comfy_root.join("unet");
    std::fs::create_dir_all(&unet).expect("unet dir creates");
    let dit = unet.join("z_image_turbo_bf16.safetensors");
    std::fs::write(&dit, b"weights").expect("dit writes");
    let dit_str = dit.display().to_string();

    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir;

    // Off by default: the ComfyUI base file is outside every managed root.
    let error = super::normalize_app_managed_model_path(&settings, &dit_str, "Model")
        .expect_err("external base path rejects while the feature is off");
    assert!(error.to_string().contains("must be inside"), "{error}");

    // Operator opts in: the same path now resolves, canonicalized.
    settings.external_model_roots = vec![comfy_root];
    let normalized = super::normalize_app_managed_model_path(&settings, &dit_str, "Model")
        .expect("base component under an external root is accepted");
    assert_eq!(normalized, dit.canonicalize().expect("dit canonicalizes"));

    // A sibling outside the root stays rejected — no arbitrary-file-read widening.
    let secret = temp.path().join("secret.safetensors");
    std::fs::write(&secret, b"secret").expect("secret writes");
    super::normalize_app_managed_model_path(&settings, &secret.display().to_string(), "Model")
        .expect_err("a sibling of the external root is still rejected");
}

/// sc-18306: imported providers re-open the selected single-file DiT for streamed transformer
/// windows. Confinement must therefore validate the canonical target but retain the lexical symlink
/// entry, whose extension and lstat identity are part of the load contract.
#[cfg(unix)]
#[test]
fn model_file_paths_keep_the_confined_symlink_entry() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    let blobs = data_dir.join("models").join("blobs");
    let snapshot = data_dir
        .join("models")
        .join("snapshots")
        .join("deadbeef");
    std::fs::create_dir_all(&blobs).expect("blobs dir creates");
    std::fs::create_dir_all(&snapshot).expect("snapshot dir creates");
    let blob = blobs.join("extensionless-content-addressed-object");
    std::fs::write(&blob, b"weights").expect("blob writes");
    let link = snapshot.join("imported-dit.safetensors");
    std::os::unix::fs::symlink(&blob, &link).expect("snapshot symlink creates");

    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir;
    let resolved = super::normalize_app_managed_model_file_path(
        &settings,
        &link.display().to_string(),
        "Imported DiT",
    )
    .expect("confined model file accepted");

    assert_eq!(resolved, link);
    assert_eq!(
        resolved.extension().and_then(|extension| extension.to_str()),
        Some("safetensors")
    );
    assert_eq!(
        resolved.canonicalize().expect("resolved canonicalizes"),
        blob.canonicalize().expect("blob canonicalizes")
    );

    let outside = temp.path().join("outside.safetensors");
    std::fs::write(&outside, b"outside weights").expect("outside fixture writes");
    let escape = snapshot.join("escape.safetensors");
    std::os::unix::fs::symlink(&outside, &escape).expect("escaping symlink creates");
    super::normalize_app_managed_model_file_path(
        &settings,
        &escape.display().to_string(),
        "Imported DiT",
    )
    .expect_err("a lexical model-file entry cannot admit a canonical target outside every root");

    let outside_entry = temp.path().join("outside-entry.safetensors");
    std::os::unix::fs::symlink(&blob, &outside_entry).expect("inward symlink creates");
    super::normalize_app_managed_model_file_path(
        &settings,
        &outside_entry.display().to_string(),
        "Imported DiT",
    )
    .expect_err("a model-file entry outside every root cannot be admitted by an inward target");
}

#[cfg(unix)]
#[test]
fn pinned_model_files_detect_persistent_final_and_intermediate_symlink_aba() {
    use std::os::unix::fs::symlink;

    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    let models = data_dir.join("models");
    std::fs::create_dir_all(&models).expect("models dir creates");
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir;

    // Final-entry sequence: A -> B -> a newly-created link back to A. Both persistent states are
    // rejected; the path-token contract intentionally does not claim to catch an active actor that
    // swaps and restores the original pathname object wholly inside one read callback.
    let a = models.join("a");
    let b = models.join("b");
    std::fs::write(&a, b"same-size-A").expect("A writes");
    std::fs::write(&b, b"same-size-B").expect("B writes");
    let final_link = models.join("final.safetensors");
    symlink(&a, &final_link).expect("final A link creates");
    let final_pin = super::pin_app_managed_model_file(&settings, &final_link, "Model")
        .expect("final link pins");
    std::fs::remove_file(&final_link).expect("final A link removes");
    symlink(&b, &final_link).expect("final B link creates");
    final_pin
        .ensure_unchanged()
        .expect_err("persistent final A-to-B retarget is rejected");
    std::fs::remove_file(&final_link).expect("final B link removes");
    // Recreate the same resolved target through a different lexical spelling. A filesystem may
    // immediately reuse the deleted link's inode and ctime, so repeating the identical link text
    // would make the fixture depend on allocator timing rather than the entry fingerprint contract.
    symlink(Path::new("./a"), &final_link).expect("recreated final A link creates");
    final_pin
        .ensure_unchanged()
        .expect_err("recreated final A entry is not the pinned entry");

    // Intermediate-component sequence with the same shape. The leaf spelling and contents remain
    // unchanged; lstat identity on the parent symlink is what closes the replacement gap.
    let tree_a = models.join("tree-a");
    let tree_b = models.join("tree-b");
    std::fs::create_dir_all(&tree_a).expect("tree A creates");
    std::fs::create_dir_all(&tree_b).expect("tree B creates");
    std::fs::write(tree_a.join("model.safetensors"), b"same").expect("tree A model writes");
    std::fs::write(tree_b.join("model.safetensors"), b"same").expect("tree B model writes");
    let active = models.join("active");
    symlink(&tree_a, &active).expect("active A link creates");
    let intermediate_path = active.join("model.safetensors");
    let intermediate_pin =
        super::pin_app_managed_model_file(&settings, &intermediate_path, "Model")
            .expect("intermediate link pins");
    std::fs::remove_file(&active).expect("active A link removes");
    symlink(&tree_b, &active).expect("active B link creates");
    intermediate_pin
        .ensure_unchanged()
        .expect_err("persistent intermediate A-to-B retarget is rejected");
    std::fs::remove_file(&active).expect("active B link removes");
    symlink(Path::new("./tree-a"), &active).expect("recreated active A link creates");
    intermediate_pin
        .ensure_unchanged()
        .expect_err("recreated intermediate A entry is not the pinned component");
}

#[test]
fn prepared_route_shapes_install_the_exact_file_token_sets() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    let models = data_dir.join("models");
    std::fs::create_dir_all(&models).expect("models dir creates");
    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir;

    let make = |name: &str| {
        let path = models.join(name);
        std::fs::write(&path, format!("weights-{name}")).expect("fixture writes");
        path
    };
    let primary = make("primary.safetensors");
    let control = make("control.safetensors");
    let adapter_a = make("adapter-a.safetensors");
    let adapter_b = make("adapter-b.safetensors");
    let text_encoder = make("text-encoder.safetensors");
    let vae = make("vae.safetensors");

    let pin = |path: &Path| {
        super::pin_app_managed_model_file(&settings, path, "Route source")
            .expect("route source pins")
    };
    let assert_shape = |label: &str,
                        mut spec: gen_core::LoadSpec,
                        paths: &[&Path]| {
        let pins = paths.iter().map(|path| pin(path)).collect::<Vec<_>>();
        super::prepare_load_spec_with_file_pins(&mut spec, pins, label)
            .expect("route spec prepares");
        let mut actual = spec
            .prepared_file_pins()
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        let mut expected = paths.iter().map(|path| path.to_path_buf()).collect::<Vec<_>>();
        actual.sort();
        expected.sort();
        expected.dedup();
        assert_eq!(actual, expected, "{label} exact prepared File set");
        spec.validate_prepared_file_pins()
            .expect("exact route set validates");
    };

    assert_shape(
        "Krea imported normal",
        gen_core::LoadSpec::new(gen_core::WeightsSource::File(primary.clone())).with_adapters(vec![
            gen_core::AdapterSpec::new(adapter_a.clone(), 0.5, gen_core::AdapterKind::Lora),
            gen_core::AdapterSpec::new(adapter_b.clone(), 0.7, gen_core::AdapterKind::Lokr),
        ]),
        &[&primary, &adapter_a, &adapter_b],
    );
    assert_shape(
        "Krea imported pose",
        gen_core::LoadSpec::new(gen_core::WeightsSource::File(primary.clone()))
            .with_control(gen_core::WeightsSource::File(control.clone()))
            .with_adapters(vec![gen_core::AdapterSpec::new(
                adapter_a.clone(),
                1.0,
                gen_core::AdapterKind::Lora,
            )]),
        &[&primary, &control, &adapter_a],
    );
    assert_shape(
        "ComfyUI Z-Image",
        gen_core::LoadSpec::new(gen_core::WeightsSource::File(primary.clone()))
            .with_component(
                gen_core::COMFYUI_TEXT_ENCODER_COMPONENT,
                gen_core::WeightsSource::File(text_encoder.clone()),
            )
            .with_component(
                gen_core::COMFYUI_VAE_COMPONENT,
                gen_core::WeightsSource::File(vae.clone()),
            ),
        &[&primary, &text_encoder, &vae],
    );
    assert_shape(
        "ComfyUI Qwen-Image",
        gen_core::LoadSpec::new(gen_core::WeightsSource::File(primary.clone())).with_component(
            gen_core::COMFYUI_VAE_COMPONENT,
            gen_core::WeightsSource::File(vae.clone()),
        ),
        &[&primary, &vae],
    );
    assert_shape(
        "ComfyUI FLUX.2",
        gen_core::LoadSpec::new(gen_core::WeightsSource::File(primary.clone())),
        &[&primary],
    );
}

/// Configuring an external root must widen the allow-list to *that root only* — a
/// sibling directory stays rejected. Without this, "point at my ComfyUI folder"
/// would quietly become "read anything on the host", which is the arbitrary-file-read
/// primitive the confinement exists to close (epic 4484).
#[test]
fn external_roots_do_not_admit_paths_outside_them() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(data_dir.join("loras")).expect("lora dir creates");
    let comfy_root = temp.path().join("comfy");
    std::fs::create_dir_all(comfy_root.join("loras")).expect("comfy dir creates");
    let secrets = temp.path().join("secrets");
    std::fs::create_dir_all(&secrets).expect("secrets dir creates");
    let stolen = secrets.join("id_rsa");
    std::fs::write(&stolen, b"secret").expect("secret writes");

    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir;
    settings.external_model_roots = vec![comfy_root];

    let error = super::normalize_app_managed_lora_path(&settings, &stolen)
        .expect_err("a sibling of the external root is still rejected");
    assert!(error.to_string().contains("LoRA path must be inside"));
}

/// A configured root that does not exist (unmounted drive, typo) must not error the
/// whole confinement check — it simply never matches.
#[test]
fn missing_external_root_is_inert_rather_than_fatal() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    let lora_dir = data_dir.join("loras");
    std::fs::create_dir_all(&lora_dir).expect("lora dir creates");
    let managed = lora_dir.join("safe.safetensors");
    std::fs::write(&managed, b"safe").expect("safe lora writes");

    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir;
    settings.external_model_roots = vec![temp.path().join("not-mounted")];

    // The managed path still resolves; the absent root neither errors nor admits.
    super::normalize_app_managed_lora_path(&settings, &managed)
        .expect("a missing external root leaves managed roots working");
}

// sc-8877 / F-075: the write-target confinement helpers must canonicalize before the
// root check so a symlink planted under a managed root can't smuggle a write outside
// via a purely-lexical `starts_with`. Covers all five that used the weaker check.
#[cfg(unix)]
#[test]
fn app_managed_helpers_resolve_symlinks_before_root_check() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    let models_dir = data_dir.join("models");
    let loras_dir = data_dir.join("loras");
    let outside_dir = temp.path().join("outside");
    std::fs::create_dir_all(&models_dir).expect("models dir creates");
    std::fs::create_dir_all(&loras_dir).expect("loras dir creates");
    std::fs::create_dir_all(&outside_dir).expect("outside dir creates");

    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir.clone();

    // A symlink under a managed root pointing at an outside dir: a lexical
    // `starts_with` would accept it; canonicalization must make each helper reject it.
    let outside_target = outside_dir.join("escape");
    std::fs::create_dir_all(&outside_target).expect("outside target creates");

    // normalize_app_managed_path (write target confined to data_dir)
    let path_link = data_dir.join("path-escape");
    std::os::unix::fs::symlink(&outside_target, &path_link).expect("symlink creates");
    let err =
        super::normalize_app_managed_path(&settings, &path_link.display().to_string(), "Path")
            .expect_err("symlinked path escape rejects");
    assert!(err.to_string().contains("app-managed directory"));

    // normalize_app_managed_model_path (read source confined to data_dir/hf_cache)
    let model_link = models_dir.join("model-escape");
    std::os::unix::fs::symlink(&outside_target, &model_link).expect("symlink creates");
    let err = super::normalize_app_managed_model_path(
        &settings,
        &model_link.display().to_string(),
        "Model",
    )
    .expect_err("symlinked model escape rejects");
    assert!(err.to_string().contains("app-managed directory"));

    // resolve_lora_import_target (write target confined to data/loras)
    let lora_link = loras_dir.join("lora-escape");
    std::os::unix::fs::symlink(&outside_target, &lora_link).expect("symlink creates");
    let mut lora_payload = JsonObject::new();
    lora_payload.insert(
        "targetDir".to_owned(),
        Value::String(lora_link.display().to_string()),
    );
    let err = super::resolve_lora_import_target(&settings, &lora_payload, loras_dir.clone())
        .expect_err("symlinked lora targetDir escape rejects");
    assert!(err.to_string().contains("data/loras"));

    // resolve_model_import_target (write target confined to data/models)
    let import_link = models_dir.join("import-escape");
    std::os::unix::fs::symlink(&outside_target, &import_link).expect("symlink creates");
    let mut model_payload = JsonObject::new();
    model_payload.insert(
        "targetDir".to_owned(),
        Value::String(import_link.display().to_string()),
    );
    let err = super::resolve_model_import_target(&settings, &model_payload, models_dir.clone())
        .expect_err("symlinked model targetDir escape rejects");
    assert!(err.to_string().contains("data/models"));

    // resolve_model_convert_output (write target confined to data/models)
    let convert_link = models_dir.join("convert-escape");
    std::os::unix::fs::symlink(&outside_target, &convert_link).expect("symlink creates");
    let err = super::resolve_model_convert_output(
        &settings.data_dir,
        &convert_link.display().to_string(),
    )
        .expect_err("symlinked convert outputDir escape rejects");
    assert!(err.to_string().contains("data/models"));

    // Sanity: a genuine dir under a managed root still resolves (not over-rejected).
    let real = models_dir.join("real_model");
    std::fs::create_dir_all(&real).expect("real model dir creates");
    super::normalize_app_managed_model_path(&settings, &real.display().to_string(), "Model")
        .expect("a real managed dir is still accepted");
}

// sc-9812 / F-075 follow-up: the sc-8877 fix canonicalizes before the confinement
// check, but `normalize_existing_or_absolute` fell back to purely-*lexical*
// normalization whenever `canonicalize` returned `NotFound` — which fires as soon as
// the *leaf* is absent, even if an *intermediate* directory is a symlink escaping the
// root. So `<data>/loras/evil-symlink/newdir` (evil-symlink -> outside, newdir not yet
// created) resolved lexically and still satisfied `starts_with(<data>)`. The fix
// canonicalizes the deepest existing ancestor (resolving the intermediate symlink)
// before re-appending the missing tail, so the confinement check now catches it.
#[cfg(unix)]
#[test]
fn intermediate_dir_symlink_escape_with_nonexistent_leaf_is_rejected() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    let loras_dir = data_dir.join("loras");
    let outside_dir = temp.path().join("outside");
    std::fs::create_dir_all(&loras_dir).expect("loras dir creates");
    std::fs::create_dir_all(&outside_dir).expect("outside dir creates");

    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir.clone();

    // 1. A normal not-yet-existing leaf under the root still resolves and passes.
    let fresh_leaf = loras_dir.join("brand-new-dir");
    let normalized =
        super::normalize_app_managed_path(&settings, &fresh_leaf.display().to_string(), "Path")
            .expect("a not-yet-created leaf under the root is still accepted");
    // The resolved path stays under the (canonicalized) managed root.
    assert!(normalized.starts_with(
        data_dir
            .canonicalize()
            .expect("data dir canonicalizes")
    ));

    // 2. An existing valid path under the root still passes.
    let existing = loras_dir.join("existing-dir");
    std::fs::create_dir_all(&existing).expect("existing dir creates");
    super::normalize_app_managed_path(&settings, &existing.display().to_string(), "Path")
        .expect("an existing dir under the root is still accepted");

    // 3. The exploit: an *intermediate* directory symlink escaping the root, with a
    //    nonexistent leaf beyond it. Pre-fix this passed the lexical `starts_with`.
    let outside_target = outside_dir.join("escape");
    std::fs::create_dir_all(&outside_target).expect("outside target creates");
    let evil_symlink = loras_dir.join("evil-symlink");
    std::os::unix::fs::symlink(&outside_target, &evil_symlink).expect("symlink creates");
    let escaped = evil_symlink.join("newdir"); // newdir does not exist yet
    let err =
        super::normalize_app_managed_path(&settings, &escaped.display().to_string(), "Path")
            .expect_err("intermediate-symlink escape with a nonexistent leaf rejects");
    assert!(err.to_string().contains("app-managed directory"));

    // 4. Regression guard for sc-8877: a *leaf* symlink escape is still rejected.
    let leaf_symlink = loras_dir.join("leaf-escape");
    std::os::unix::fs::symlink(&outside_target, &leaf_symlink).expect("symlink creates");
    let err = super::normalize_app_managed_path(
        &settings,
        &leaf_symlink.display().to_string(),
        "Path",
    )
    .expect_err("leaf-symlink escape still rejects");
    assert!(err.to_string().contains("app-managed directory"));
}

// sc-8821 / F-019: payload-supplied weight filenames (`advanced.controlWeights.filename`,
// `advanced.pidCheckpoint.filename`) are joined under a resolved HF snapshot / app-cache
// dir, so they must be a single plain path component — traversal, absolute paths, and
// sub-paths are rejected before any join.
#[test]
fn weight_filenames_are_confined_to_plain_components() {
    // Plain filenames pass through (trimmed).
    assert_eq!(
        super::safe_weight_filename("model.safetensors", "advanced.controlWeights.filename")
            .expect("plain filename accepted"),
        "model.safetensors"
    );
    assert_eq!(
        super::safe_weight_filename("  model.safetensors  ", "advanced.controlWeights.filename")
            .expect("surrounding whitespace trimmed"),
        "model.safetensors"
    );

    for unsafe_name in [
        "../../etc/hosts",
        "..",
        ".",
        "",
        "/etc/hosts",
        "sub/dir.safetensors",
        "..\\..\\secrets.safetensors",
        "sub\\dir.safetensors",
        "model.safetensors/",
    ] {
        let error = super::safe_weight_filename(unsafe_name, "advanced.controlWeights.filename")
            .expect_err("non-plain filename rejected");
        assert!(
            error
                .to_string()
                .contains("advanced.controlWeights.filename"),
            "error names the offending field for {unsafe_name:?}: {error}"
        );
    }
}

// sc-8803 / F-002: LoRA/model import *source* paths are client-supplied over the
// unauthenticated jobs API; the worker must confine them before copying (or, for
// uploads, moving) the file into an app-listable directory.
#[test]
fn import_source_paths_are_confined_to_app_managed_roots() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    let staged_dir = data_dir
        .join("cache")
        .join("lora-uploads")
        .join("upload-abc");
    let loras_dir = data_dir.join("loras").join("existing");
    let outside_dir = temp.path().join("outside");
    std::fs::create_dir_all(&staged_dir).expect("staged dir creates");
    std::fs::create_dir_all(&loras_dir).expect("loras dir creates");
    std::fs::create_dir_all(&outside_dir).expect("outside dir creates");

    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir.clone();

    // Uploaded (move-mode) sources are accepted only from the staged-upload cache.
    let staged_file = staged_dir.join("lora.safetensors");
    std::fs::write(&staged_file, b"staged").expect("staged file writes");
    let mut uploaded = JsonObject::new();
    uploaded.insert("uploadedSourcePath".to_owned(), Value::Bool(true));
    let resolved = super::resolve_import_source_path(
        &settings,
        &uploaded,
        &staged_file.display().to_string(),
        "lora-uploads",
        "LoRA import sourcePath",
    )
    .expect("staged upload source accepted");
    assert!(resolved.ends_with("lora.safetensors"));

    // Uploaded flag with a source elsewhere in data_dir is rejected: move mode
    // would otherwise delete arbitrary app-managed files.
    let installed_file = loras_dir.join("installed.safetensors");
    std::fs::write(&installed_file, b"installed").expect("installed file writes");
    let error = super::resolve_import_source_path(
        &settings,
        &uploaded,
        &installed_file.display().to_string(),
        "lora-uploads",
        "LoRA import sourcePath",
    )
    .expect_err("uploaded source outside the staged-upload cache rejects");
    assert!(error
        .to_string()
        .contains("LoRA import sourcePath must be inside"));

    // Copy-mode sources under data_dir are accepted (re-import of an installed file).
    let copy_payload = JsonObject::new();
    super::resolve_import_source_path(
        &settings,
        &copy_payload,
        &installed_file.display().to_string(),
        "lora-uploads",
        "LoRA import sourcePath",
    )
    .expect("data_dir source accepted for copy-mode import");

    // The model-import upload cache confines the same way.
    let model_staged = data_dir
        .join("cache")
        .join("model-uploads")
        .join("upload-def");
    std::fs::create_dir_all(&model_staged).expect("model staged dir creates");
    let model_file = model_staged.join("model.safetensors");
    std::fs::write(&model_file, b"model").expect("model file writes");
    super::resolve_import_source_path(
        &settings,
        &uploaded,
        &model_file.display().to_string(),
        "model-uploads",
        "Model import sourcePath",
    )
    .expect("staged model upload accepted");

    // An absolute path outside data_dir (the exfiltration primitive) is rejected
    // in both modes.
    let secret = outside_dir.join("id_rsa");
    std::fs::write(&secret, b"secret").expect("secret writes");
    for payload in [&uploaded, &copy_payload] {
        let error = super::resolve_import_source_path(
            &settings,
            payload,
            &secret.display().to_string(),
            "lora-uploads",
            "LoRA import sourcePath",
        )
        .expect_err("host path outside app-managed roots rejects");
        assert!(error
            .to_string()
            .contains("LoRA import sourcePath must be inside"));
    }

    // A `..` traversal that starts inside data_dir but escapes is rejected.
    let traversal = data_dir
        .join("loras")
        .join("..")
        .join("..")
        .join("outside")
        .join("id_rsa");
    super::resolve_import_source_path(
        &settings,
        &copy_payload,
        &traversal.display().to_string(),
        "lora-uploads",
        "LoRA import sourcePath",
    )
    .expect_err("traversal escape rejects");

    // An empty source path is rejected.
    super::resolve_import_source_path(
        &settings,
        &copy_payload,
        "  ",
        "lora-uploads",
        "LoRA import sourcePath",
    )
    .expect_err("empty source path rejects");
}

// Symlinks resolve before the root check, so a link planted inside data_dir cannot
// smuggle an outside file through the import copy.
#[cfg(unix)]
#[test]
fn import_source_symlink_escape_is_rejected() {
    let temp = tempdir().expect("tempdir creates");
    let data_dir = temp.path().join("data");
    let loras_dir = data_dir.join("loras");
    let outside_dir = temp.path().join("outside");
    std::fs::create_dir_all(&loras_dir).expect("loras dir creates");
    std::fs::create_dir_all(&outside_dir).expect("outside dir creates");

    let mut settings = test_settings("http://127.0.0.1".to_owned(), None);
    settings.data_dir = data_dir.clone();

    let outside_file = outside_dir.join("escape.safetensors");
    std::fs::write(&outside_file, b"outside").expect("outside file writes");
    let link = loras_dir.join("escape-link.safetensors");
    std::os::unix::fs::symlink(&outside_file, &link).expect("symlink creates");

    let error = super::resolve_import_source_path(
        &settings,
        &JsonObject::new(),
        &link.display().to_string(),
        "lora-uploads",
        "LoRA import sourcePath",
    )
    .expect_err("symlink target outside managed roots rejects");
    assert!(error
        .to_string()
        .contains("LoRA import sourcePath must be inside"));
}

// sc-8898 / F-096: a missing import source now surfaces the friendly "LoRA source
// not found" message. Previously `canonicalize()` failed NotFound first and the
// `!exists()` branch that built this message was dead, so the user only saw the
// raw OS error.
#[tokio::test]
async fn missing_lora_import_source_reports_friendly_not_found() {
    let temp = tempdir().expect("tempdir creates");
    let missing = temp.path().join("does-not-exist.safetensors");
    let target_dir = temp.path().join("target");

    let error = import_lora_source_path(&missing, &target_dir, false)
        .await
        .expect_err("missing source errors");

    match error {
        WorkerError::Io(io_error) => {
            assert_eq!(io_error.kind(), std::io::ErrorKind::NotFound);
            assert!(
                io_error.to_string().contains("LoRA source not found"),
                "unexpected message: {io_error}"
            );
        }
        other => panic!("expected NotFound Io error, got {other:?}"),
    }
    // The target dir is not created for a missing source (the copy never runs).
    assert!(!target_dir.exists());
}

#[tokio::test]
async fn ffmpeg_runner_surfaces_bounded_stderr_from_failing_process() {
    let args = if cfg!(windows) {
        let command = (1..=30)
            .map(|index| format!("echo ffmpeg-line-{index} 1>&2"))
            .collect::<Vec<_>>()
            .join(" & ");
        vec![
            "cmd".to_owned(),
            "/C".to_owned(),
            format!("{command} & exit /B 7"),
        ]
    } else {
        vec![
            "sh".to_owned(),
            "-c".to_owned(),
            "for i in $(seq 1 30); do echo ffmpeg-line-$i >&2; done; exit 7".to_owned(),
        ]
    };

    let error = run_ffmpeg(args, None)
        .await
        .expect_err("non-zero process returns an error");

    match error {
        WorkerError::Engine(message) => {
            assert!(message.contains("ffmpeg-line-30"));
            assert!(!message.contains("ffmpeg-line-1"));
            assert!(message.len() <= 2000);
        }
        other => panic!("expected Engine, got {other:?}"),
    }
}

const FFMPEG_LIFECYCLE_IO_GUARD: Duration = Duration::from_secs(30);
const FFMPEG_LIFECYCLE_DEADLINE: Duration = Duration::from_secs(60);

fn ffmpeg_lifecycle_helper_command(dir: &Path) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(std::env::current_exe().expect("test binary"));
    command
        .args([
            "--exact",
            "tests::ffmpeg_timeout_helper_child",
            "--nocapture",
        ])
        .env(FFMPEG_TIMEOUT_HELPER_ENV, "1")
        .env(FFMPEG_TIMEOUT_HELPER_DIR_ENV, dir);
    command
}

async fn wait_ffmpeg_helper_started(dir: &Path) -> u32 {
    tokio::time::timeout(FFMPEG_LIFECYCLE_IO_GUARD, async {
        loop {
            if let Some(pid) = std::fs::read_to_string(dir.join("started"))
                .ok()
                .and_then(|value| value.parse().ok())
            {
                if std::fs::metadata(dir.join("heartbeat")).is_ok_and(|meta| meta.len() > 0) {
                    return pid;
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the real helper started and emitted a heartbeat")
}

async fn assert_ffmpeg_helper_stopped(dir: &Path, pid: u32) {
    #[cfg(unix)]
    assert!(
        !sceneworks_core::process::pid_alive_u32(pid),
        "helper {pid} must already be reaped"
    );
    let beats = || std::fs::metadata(dir.join("heartbeat")).map_or(0, |meta| meta.len());
    let before = beats();
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(
        beats(),
        before,
        "helper {pid} continued to run after lifecycle teardown"
    );
}

#[test]
#[ignore = "subprocess helper for normal FFmpeg lifecycle completion"]
fn ffmpeg_normal_completion_child() {
    println!("ffmpeg-normal-completion-stdout");
    eprintln!("ffmpeg-normal-completion");
}

fn synthetic_ffmpeg_success_args() -> Vec<String> {
    vec![
        std::env::current_exe()
            .expect("test binary")
            .to_string_lossy()
            .into_owned(),
        "--exact".into(),
        "tests::ffmpeg_normal_completion_child".into(),
        "--ignored".into(),
        "--nocapture".into(),
    ]
}

#[derive(Clone)]
struct FfmpegLifecycleStubState {
    cancel_requested: Arc<AtomicBool>,
    fail_heartbeat: Arc<AtomicBool>,
    heartbeats: Arc<AtomicUsize>,
    busy_heartbeat: Arc<tokio::sync::Notify>,
    progress: Arc<std::sync::Mutex<Vec<Value>>>,
}

impl FfmpegLifecycleStubState {
    fn new(cancel_requested: bool) -> Self {
        Self {
            cancel_requested: Arc::new(AtomicBool::new(cancel_requested)),
            fail_heartbeat: Arc::new(AtomicBool::new(false)),
            heartbeats: Arc::new(AtomicUsize::new(0)),
            busy_heartbeat: Arc::default(),
            progress: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }
}

async fn spawn_ffmpeg_lifecycle_stub(state: FfmpegLifecycleStubState) -> String {
    use sceneworks_core::contracts::{WorkerHeartbeatRequest, WorkerStatus};

    async fn heartbeat_route(
        State(state): State<FfmpegLifecycleStubState>,
        Json(heartbeat): Json<WorkerHeartbeatRequest>,
    ) -> Response {
        state.heartbeats.fetch_add(1, Ordering::SeqCst);
        if state.fail_heartbeat.load(Ordering::SeqCst) {
            return (
                axum::http::StatusCode::CONFLICT,
                Json(json!({"detail":"fixture heartbeat failure"})),
            )
                .into_response();
        }
        if heartbeat.status == WorkerStatus::Busy && heartbeat.current_job_id.is_some() {
            state.busy_heartbeat.notify_one();
        }
        Json(worker_snapshot_json("test-worker")).into_response()
    }
    async fn job_route(
        State(state): State<FfmpegLifecycleStubState>,
        axum::extract::Path(job_id): axum::extract::Path<String>,
    ) -> Response {
        Json(job_snapshot_json(
            &job_id,
            state.cancel_requested.load(Ordering::SeqCst),
        ))
        .into_response()
    }
    async fn progress_route(
        State(state): State<FfmpegLifecycleStubState>,
        axum::extract::Path(job_id): axum::extract::Path<String>,
        Json(payload): Json<Value>,
    ) -> Response {
        state.progress.lock().expect("progress lock").push(payload);
        Json(job_snapshot_json(
            &job_id,
            state.cancel_requested.load(Ordering::SeqCst),
        ))
        .into_response()
    }
    let app = Router::new()
        .route(
            "/api/v1/workers/:worker_id/heartbeat",
            post(heartbeat_route),
        )
        .merge(crate::test_api_stub::job_progress_routes(
            job_route,
            progress_route,
        ))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener binds");
    let address = listener.local_addr().expect("listener has address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    format!("http://{address}")
}

#[test]
fn ffmpeg_runner_deadline_configuration_is_finite_and_fail_closed() {
    let default = ffmpeg_execution_timeout_from(None);
    assert!(default > Duration::ZERO);
    assert_eq!(
        ffmpeg_execution_timeout_from(Some("37")),
        Duration::from_secs(37)
    );
    assert_eq!(ffmpeg_execution_timeout_from(Some("0")), default);
    assert_eq!(ffmpeg_execution_timeout_from(Some("invalid")), default);

    let huge = u64::MAX.to_string();
    assert_eq!(
        ffmpeg_execution_timeout_from(Some(&huge)),
        FFMPEG_EXECUTION_TIMEOUT_MAX,
        "an oversized environment value is capped instead of reaching Instant arithmetic"
    );
    let deadline = std::panic::catch_unwind(|| ffmpeg_execution_deadline(Duration::MAX));
    let (_, effective) = deadline.expect("Duration::MAX deadline construction must not panic");
    assert_eq!(effective, FFMPEG_EXECUTION_TIMEOUT_MAX);
}

#[tokio::test]
async fn ffmpeg_runner_context_free_timeout_cleans_blocked_stdin_and_is_typed() {
    let temp = tempdir().expect("helper directory");
    let run = run_ffmpeg_test_command(
        ffmpeg_lifecycle_helper_command(temp.path()),
        None,
        // The started helper never reads stdin; this cannot fit into the pipe buffer.
        Some(vec![vec![0_u8; 2 * 1024 * 1024]]),
        FFMPEG_LIFECYCLE_DEADLINE,
    );
    tokio::pin!(run);
    let pid = tokio::select! {
        result = &mut run => panic!("helper exited before its readiness signal: {result:?}"),
        pid = wait_ffmpeg_helper_started(temp.path()) => pid,
    };
    // Advance the actual lifecycle deadline only after the real child is running. Cleanup/reaping
    // runs in real time; the I/O guard is independent of the deadline semantics under test.
    tokio::time::pause();
    tokio::time::advance(FFMPEG_LIFECYCLE_DEADLINE).await;
    tokio::time::resume();
    let error = tokio::time::timeout(FFMPEG_LIFECYCLE_IO_GUARD, run)
        .await
        .expect("bounded cleanup")
        .expect_err("a context-free FFmpeg child must hit its execution deadline");
    assert!(
        matches!(error, WorkerError::Io(ref error) if error.kind() == std::io::ErrorKind::TimedOut)
    );
    assert_ffmpeg_helper_stopped(temp.path(), pid).await;
}

#[tokio::test]
async fn ffmpeg_runner_job_context_timeout_keeps_heartbeat_and_is_typed() {
    let state = FfmpegLifecycleStubState::new(false);
    let base_url = spawn_ffmpeg_lifecycle_stub(state.clone()).await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    settings.worker_id = "ffmpeg-timeout-worker".to_owned();
    settings.heartbeat_seconds = 15;
    let api = ApiClient::new(&settings);
    let context = FfmpegContext::new(&api, &settings, "job-21742", "cancel fixture");

    let temp = tempdir().expect("helper directory");
    let run = run_ffmpeg_test_command(
        ffmpeg_lifecycle_helper_command(temp.path()),
        Some(context),
        None,
        FFMPEG_LIFECYCLE_DEADLINE,
    );
    tokio::pin!(run);
    let ready = async {
        let (pid, heartbeat) = tokio::join!(
            wait_ffmpeg_helper_started(temp.path()),
            tokio::time::timeout(FFMPEG_LIFECYCLE_IO_GUARD, state.busy_heartbeat.notified()),
        );
        heartbeat.expect("the immediate lifecycle tick must send a Busy heartbeat");
        pid
    };
    let pid = tokio::select! {
        result = &mut run => panic!("FFmpeg finished before child readiness and Busy heartbeat: {result:?}"),
        pid = ready => pid,
    };
    tokio::time::pause();
    tokio::time::advance(FFMPEG_LIFECYCLE_DEADLINE).await;
    tokio::time::resume();
    let error = tokio::time::timeout(FFMPEG_LIFECYCLE_IO_GUARD, run)
        .await
        .expect("the elapsed execution deadline must stop FFmpeg")
        .expect_err("a job-context FFmpeg child must hit the same deadline");
    assert_ffmpeg_helper_stopped(temp.path(), pid).await;
    assert!(state.heartbeats.load(Ordering::SeqCst) >= 1);
    match error {
        WorkerError::Io(error) => assert_eq!(error.kind(), std::io::ErrorKind::TimedOut),
        other => panic!("expected a typed TimedOut I/O error, got {other:?}"),
    }
}

#[tokio::test]
async fn ffmpeg_runner_job_context_preserves_normal_completion_and_explicit_cancel() {
    let normal_state = FfmpegLifecycleStubState::new(false);
    let normal_base = spawn_ffmpeg_lifecycle_stub(normal_state.clone()).await;
    let mut normal_settings = test_settings(normal_base.clone(), None);
    normal_settings.api_url = normal_base;
    let normal_api = ApiClient::new(&normal_settings);
    let normal_context =
        FfmpegContext::new(&normal_api, &normal_settings, "job-normal", "not canceled");
    let stderr = run_ffmpeg_capture_stderr_with_timeout(
        synthetic_ffmpeg_success_args(),
        Some(normal_context),
        FFMPEG_LIFECYCLE_DEADLINE,
    )
    .await
    .expect("normal job-context completion stays successful");
    assert!(stderr.contains("ffmpeg-normal-completion"));

    let cancel_state = FfmpegLifecycleStubState::new(false);
    let cancel_base = spawn_ffmpeg_lifecycle_stub(cancel_state.clone()).await;
    let mut cancel_settings = test_settings(cancel_base.clone(), None);
    cancel_settings.api_url = cancel_base;
    let cancel_api = ApiClient::new(&cancel_settings);
    let cancel_context = FfmpegContext::new(
        &cancel_api,
        &cancel_settings,
        "job-cancel",
        "FFmpeg canceled by test.",
    );
    let temp = tempdir().expect("helper directory");
    let run = run_ffmpeg_test_command(
        ffmpeg_lifecycle_helper_command(temp.path()),
        Some(cancel_context),
        None,
        FFMPEG_LIFECYCLE_DEADLINE,
    );
    tokio::pin!(run);
    let pid = tokio::select! {
        result = &mut run => panic!("helper exited before cancellation: {result:?}"),
        pid = wait_ffmpeg_helper_started(temp.path()) => pid,
    };
    cancel_state.cancel_requested.store(true, Ordering::SeqCst);
    let error = tokio::time::timeout(FFMPEG_LIFECYCLE_IO_GUARD, run)
        .await
        .expect("bounded cancellation cleanup")
        .expect_err("an explicit cancel still wins before the deadline");
    assert_ffmpeg_helper_stopped(temp.path(), pid).await;
    assert!(matches!(
        error,
        WorkerError::Canceled(ref message) if message == "FFmpeg canceled by test."
    ));
    assert!(cancel_state.heartbeats.load(Ordering::SeqCst) >= 1);
    assert!(
        cancel_state
            .progress
            .lock()
            .expect("progress lock")
            .iter()
            .any(|payload| payload["status"] == "canceled"),
        "explicit cancellation must retain its terminal job update"
    );
}

#[tokio::test]
async fn ffmpeg_runner_heartbeat_failure_is_preserved_and_cleans_the_child() {
    let state = FfmpegLifecycleStubState::new(false);
    let base_url = spawn_ffmpeg_lifecycle_stub(state.clone()).await;
    let mut settings = test_settings(base_url.clone(), None);
    settings.api_url = base_url;
    let api = ApiClient::new(&settings);
    let context = FfmpegContext::new(&api, &settings, "job-heartbeat", "not canceled");
    let temp = tempdir().expect("helper directory");
    let run = run_ffmpeg_test_command(
        ffmpeg_lifecycle_helper_command(temp.path()),
        Some(context),
        None,
        FFMPEG_LIFECYCLE_DEADLINE,
    );
    tokio::pin!(run);
    let pid = tokio::select! {
        result = &mut run => panic!("helper exited before the heartbeat failure: {result:?}"),
        pid = wait_ffmpeg_helper_started(temp.path()) => pid,
    };
    state.fail_heartbeat.store(true, Ordering::SeqCst);
    let error = tokio::time::timeout(FFMPEG_LIFECYCLE_IO_GUARD, run)
        .await
        .expect("bounded heartbeat cleanup")
        .expect_err("the heartbeat failure must propagate before the execution deadline");
    assert!(matches!(
        error,
        WorkerError::Api {
            status: reqwest::StatusCode::CONFLICT,
            ..
        }
    ));
    assert_ffmpeg_helper_stopped(temp.path(), pid).await;
}

const FFMPEG_OPEN_PIPE_DIR_ENV: &str = "SCENEWORKS_FFMPEG_OPEN_PIPE_DIR";

#[test]
#[ignore = "subprocess helper invoked explicitly by the open-pipe lifecycle regression"]
fn ffmpeg_open_pipe_parent_child() {
    let dir = PathBuf::from(std::env::var_os(FFMPEG_OPEN_PIPE_DIR_ENV).expect("fixture directory"));
    std::fs::write(dir.join("parent-pid"), std::process::id().to_string()).unwrap();
    // The direct child exits after spawning a holder that inherits stderr.
    let child = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            "tests::ffmpeg_open_pipe_holder_child",
            "--ignored",
            "--nocapture",
        ])
        .stdin(StdStdio::null())
        .stdout(StdStdio::null())
        .stderr(StdStdio::inherit())
        .spawn()
        .expect("spawn inherited-stderr holder");
    drop(child);
}

#[test]
#[ignore = "subprocess helper invoked explicitly by the open-pipe lifecycle regression"]
fn ffmpeg_open_pipe_holder_child() {
    let dir = PathBuf::from(std::env::var_os(FFMPEG_OPEN_PIPE_DIR_ENV).expect("fixture directory"));
    std::fs::write(dir.join("holder-pid"), std::process::id().to_string()).unwrap();
    // Real inherited stderr remains open until the test explicitly releases it, even if the host
    // delays the parent's startup or the test itself. Dropping the fixture dir also releases it.
    for _ in 0..2_400 {
        if !dir.is_dir() || dir.join("release").exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = std::fs::write(dir.join("holder-done"), b"done");
}

async fn wait_ffmpeg_fixture_marker(path: &Path) -> u32 {
    tokio::time::timeout(FFMPEG_LIFECYCLE_IO_GUARD, async {
        loop {
            if let Some(pid) = std::fs::read_to_string(path)
                .ok()
                .and_then(|text| text.parse::<u32>().ok())
            {
                return pid;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("fixture process published its PID")
}

#[tokio::test]
async fn ffmpeg_runner_deadline_covers_an_inherited_open_stderr_pipe_after_child_exit() {
    let temp = tempdir().expect("fixture directory");
    let mut command = tokio::process::Command::new(std::env::current_exe().expect("test binary"));
    command
        .args([
            "--exact",
            "tests::ffmpeg_open_pipe_parent_child",
            "--ignored",
            "--nocapture",
        ])
        .env(FFMPEG_OPEN_PIPE_DIR_ENV, temp.path());
    let run = run_ffmpeg_test_command(command, None, None, FFMPEG_LIFECYCLE_DEADLINE);
    tokio::pin!(run);
    let ready = async {
        let parent_pid = wait_ffmpeg_fixture_marker(&temp.path().join("parent-pid")).await;
        let holder_pid = wait_ffmpeg_fixture_marker(&temp.path().join("holder-pid")).await;
        assert_ne!(parent_pid, holder_pid);
        tokio::time::timeout(FFMPEG_LIFECYCLE_IO_GUARD, async {
            while tokio::task::spawn_blocking(move || {
                sceneworks_core::process::pid_alive_u32(parent_pid)
            })
            .await
            .expect("probe direct child")
            {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("direct child must exit while holder keeps stderr open");
    };
    tokio::select! {
        result = &mut run => panic!("runner finished before inherited pipe became the sole live work: {result:?}"),
        _ = ready => {},
    }
    tokio::time::pause();
    tokio::time::advance(FFMPEG_LIFECYCLE_DEADLINE).await;
    tokio::time::resume();
    let result = tokio::time::timeout(FFMPEG_LIFECYCLE_IO_GUARD, run).await;
    // Release the deliberately inherited holder even if the lifecycle assertion fails.
    std::fs::write(temp.path().join("release"), b"go").unwrap();
    tokio::time::timeout(FFMPEG_LIFECYCLE_IO_GUARD, async {
        while !temp.path().join("holder-done").is_file() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("inherited holder drained");
    let error = result
        .expect("bounded stderr join")
        .expect_err("an inherited open stderr pipe must not outlive the execution deadline");
    match error {
        WorkerError::Io(error) => {
            assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
            assert!(
                !error.to_string().contains("cleanup also failed"),
                "already-exited direct child cleanup: {error}"
            );
        }
        other => panic!("expected a typed open-pipe timeout, got {other:?}"),
    }
}

const FFMPEG_TIMEOUT_HELPER_ENV: &str = "SCENEWORKS_FFMPEG_TIMEOUT_HELPER";
const FFMPEG_TIMEOUT_HELPER_DIR_ENV: &str = "SCENEWORKS_FFMPEG_TIMEOUT_HELPER_DIR";

#[test]
fn ffmpeg_timeout_helper_child() {
    if std::env::var_os(FFMPEG_TIMEOUT_HELPER_ENV).is_none() {
        return;
    }
    let dir = PathBuf::from(
        std::env::var_os(FFMPEG_TIMEOUT_HELPER_DIR_ENV).expect("helper directory is configured"),
    );
    std::fs::write(dir.join("started"), std::process::id().to_string())
        .expect("helper records its PID");
    // Beat until killed. The run is bounded well past the test's widest deadline, so a helper the
    // lifecycle failed to kill still exits on its own instead of leaking past the suite.
    let mut heartbeat = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("heartbeat"))
        .expect("helper opens its heartbeat");
    for _ in 0..1_200 {
        std::io::Write::write_all(&mut heartbeat, b".").expect("a live helper beats");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The helper is a re-exec of this whole test binary, so its startup time is the runner's, not
/// ours: under a loaded CI host it can exceed a one-second deadline before `main` even runs. A run
/// whose deadline fired before the helper started proves nothing about killing a live child, so it
/// is retried with a wider deadline rather than asserted on.
const FFMPEG_TIMEOUT_HELPER_DEADLINES: [Duration; 3] = [
    Duration::from_secs(1),
    Duration::from_secs(5),
    Duration::from_secs(20),
];

#[tokio::test]
async fn ffmpeg_probe_timeout_kills_and_reaps_the_real_helper_process() {
    let mut started = None;
    for deadline in FFMPEG_TIMEOUT_HELPER_DEADLINES {
        let temp = tempdir().expect("tempdir creates");
        let mut command =
            tokio::process::Command::new(std::env::current_exe().expect("test binary"));
        command
            .args([
                "--exact",
                "tests::ffmpeg_timeout_helper_child",
                "--nocapture",
            ])
            .env(FFMPEG_TIMEOUT_HELPER_ENV, "1")
            .env(FFMPEG_TIMEOUT_HELPER_DIR_ENV, temp.path());

        let error = run_ffmpeg_probe_command_with_timeout(command, deadline)
            .await
            .expect_err("the direct-probe lifecycle must time out its real child");
        assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
        if let Ok(pid) = std::fs::read_to_string(temp.path().join("started")) {
            started = Some((temp, pid));
            break;
        }
    }
    let (temp, pid) =
        started.expect("the helper started before the widest deadline on at least one attempt");
    let pid = pid.parse::<u32>().expect("helper PID parses");

    #[cfg(unix)]
    {
        let alive = std::process::Command::new("kill")
            .arg("-0")
            .arg(pid.to_string())
            .stdout(StdStdio::null())
            .stderr(StdStdio::null())
            .status()
            .expect("probe helper PID")
            .success();
        assert!(!alive, "timed-out helper PID {pid} must already be reaped");
    }
    #[cfg(windows)]
    let _ = pid;

    // A live helper appends every 50 ms; a killed one never beats again. Comparing two reads well
    // apart proves the timed-out child was killed rather than merely having its wait future dropped.
    let beats = || {
        std::fs::metadata(temp.path().join("heartbeat")).map_or(0, |metadata| metadata.len())
    };
    let before = beats();
    tokio::time::sleep(Duration::from_millis(1_000)).await;
    assert_eq!(beats(), before, "the timed-out helper PID {pid} kept running");
}

#[cfg(native_lane)]
#[tokio::test]
async fn ffmpeg_frame_count_probe_wrapper_preserves_timeout_but_not_ordinary_failure() {
    let temp = tempdir().expect("tempdir creates");
    let mut timeout_command =
        tokio::process::Command::new(std::env::current_exe().expect("test binary"));
    timeout_command
        .args([
            "--exact",
            "tests::ffmpeg_timeout_helper_child",
            "--nocapture",
        ])
        .env(FFMPEG_TIMEOUT_HELPER_ENV, "1")
        .env(FFMPEG_TIMEOUT_HELPER_DIR_ENV, temp.path());
    let error = probe_source_frame_count_command_with_timeout(
        timeout_command,
        Duration::from_secs(1),
    )
    .await
    .expect_err("the frame-count wrapper must not mutate TimedOut into unknown/None");
    match error {
        WorkerError::Io(error) => assert_eq!(error.kind(), std::io::ErrorKind::TimedOut),
        other => panic!("expected a typed frame-count timeout, got {other:?}"),
    }

    let missing = temp.path().join("missing-ffmpeg");
    let ordinary = probe_source_frame_count_command_with_timeout(
        tokio::process::Command::new(missing),
        Duration::from_secs(1),
    )
    .await
    .expect("ordinary unavailable probe remains a safe per-frame fallback");
    assert_eq!(ordinary, None);
}
