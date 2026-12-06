//! Pure host synthetic MiniMax-H3 DiT import fixtures (`test-support` only) shared by API
//! surface tests without pulling in worker or native inference crates.

use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

pub fn write_safetensors(path: &Path, entries: &[(&str, &str)], fill: u8) {
    let mut header = Map::new();
    let mut offset = 0_u64;
    for (name, dtype) in entries {
        let width = match *dtype {
            "F16" | "BF16" => 2,
            "F32" => 4,
            _ => 1,
        };
        header.insert(
            (*name).to_owned(),
            json!({"dtype": dtype, "shape": [1], "data_offsets": [offset, offset + width]}),
        );
        offset += width;
    }
    let encoded = serde_json::to_vec(&Value::Object(header)).expect("header serializes");
    let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
    bytes.extend(encoded);
    bytes.resize(bytes.len() + offset as usize, fill);
    std::fs::create_dir_all(path.parent().expect("parent")).expect("dir creates");
    std::fs::write(path, bytes).expect("fixture writes");
}

pub fn write_minimax_h3_dit_dir(dir: &Path) {
    let config = h3_fixture_config();
    let shapes = crate::minimax_h3_codec::H3Config(config.clone())
        .shapes()
        .unwrap();
    let mut header = Map::new();
    let mut offset = 0_u64;
    for (name, shape) in shapes {
        let dtype = if name.starts_with("audio_") {
            "F32"
        } else {
            "BF16"
        };
        let size = shape.iter().product::<usize>() as u64 * if dtype == "F32" { 4 } else { 2 };
        header.insert(
            name,
            json!({"dtype":dtype,"shape":shape,"data_offsets":[offset,offset+size]}),
        );
        offset += size;
    }
    let encoded = serde_json::to_vec(&header).unwrap();
    let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
    bytes.extend(encoded);
    bytes.resize(bytes.len() + offset as usize, 0x3a);
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("diffusion_pytorch_model.safetensors"), bytes).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
}

pub fn h3_fixture_config() -> Value {
    let mut config = crate::minimax_h3_codec::H3Config::published().0;
    for (key, value) in [
        ("num_layers", 1),
        ("num_refiner_layers", 1),
        ("num_attention_heads", 2),
        ("attention_head_dim", 6),
        ("hidden_size", 8),
        ("ffn_dim", 8),
        ("in_channels", 24),
        ("audio_in_channels", 32),
        ("text_dim", 5120),
        ("freq_dim", 4),
        ("time_embed_hidden_dim", 8),
        ("time_embed_dim", 4),
        ("rope_freq_dim", 1),
    ] {
        config[key] = json!(value);
    }
    config
}

pub struct ManagedMiniMaxH3Import {
    pub entry: Map<String, Value>,
    pub install_dir: PathBuf,
    pub checkpoint_id: String,
    pub plan_id: String,
    pub semantic_digest: String,
    _cache_root: Option<crate::hf_home::test_support::CacheRootGuard>,
}

pub fn stage_managed_minimax_h3_import(data_dir: &Path, model_id: &str) -> ManagedMiniMaxH3Import {
    stage_managed_minimax_h3_import_layout(data_dir, model_id, "dense")
}

pub fn stage_managed_minimax_h3_import_layout(
    data_dir: &Path,
    model_id: &str,
    layout: &str,
) -> ManagedMiniMaxH3Import {
    stage_managed_minimax_h3_import_source(data_dir, model_id, layout, "fl2va")
}

pub fn stage_managed_minimax_h3_import_source(
    data_dir: &Path,
    model_id: &str,
    layout: &str,
    partition: &str,
) -> ManagedMiniMaxH3Import {
    stage_managed_minimax_h3_import_source_with_tier(data_dir, model_id, layout, partition, "q4")
}

pub fn stage_managed_minimax_h3_import_source_with_tier(
    data_dir: &Path,
    model_id: &str,
    layout: &str,
    partition: &str,
    component_tier: &str,
) -> ManagedMiniMaxH3Import {
    stage_managed_minimax_h3_import_source_with_tier_and_configs(
        data_dir,
        model_id,
        layout,
        partition,
        component_tier,
        false,
        write_shared_configs,
    )
}

pub fn stage_managed_minimax_h3_import_source_with_tier_and_configs(
    data_dir: &Path,
    model_id: &str,
    layout: &str,
    partition: &str,
    component_tier: &str,
    include_registered_fl2va_weights: bool,
    write_configs: impl Fn(&Path, &Path),
) -> ManagedMiniMaxH3Import {
    assert!(matches!(component_tier, "q4" | "q8" | "bf16"));
    let cache_root = crate::hf_home::test_support::CacheRootGuard::new_if_unregistered(
        data_dir.to_owned(),
        data_dir.join("cache/fixture-hub"),
    );
    stage_component_snapshots_with(data_dir, include_registered_fl2va_weights, write_configs);
    let source = data_dir.join("models/incoming").join(model_id);
    write_minimax_h3_dit_dir(&source);
    let mut files = vec![
        "diffusion_pytorch_model.safetensors".to_owned(),
        "config.json".to_owned(),
    ];
    if matches!(
        layout,
        "native" | "convrot" | "pruned" | "pruned-other" | "w4a8"
    ) {
        let pruned = matches!(layout, "pruned" | "pruned-other" | "w4a8");
        let mut config = h3_fixture_config();
        if matches!(layout, "convrot" | "pruned" | "pruned-other" | "w4a8") {
            config["hidden_size"] = json!(256);
            config["attention_head_dim"] = json!(128);
            config["ffn_dim"] = json!(256);
            config["time_embed_dim"] = json!(64);
        }
        let source_config = crate::minimax_h3_codec::H3Config(config.clone());
        let shapes = if pruned {
            source_config.pruned_shapes(1025, 8).unwrap()
        } else {
            source_config.shapes().unwrap()
        };
        let mut header = Map::new();
        header.insert(
            "__metadata__".into(),
            json!({"h3_config":config.to_string()}),
        );
        let mut payload = Vec::new();
        for (canonical, mut shape) in shapes {
            let table = canonical == "adaln_t_table";
            let reduced = pruned
                && (canonical.contains(".adaln_proj.linear.")
                    || canonical.starts_with("norm_out.linear."));
            let reduced_weight = reduced && canonical.ends_with(".weight");
            let folded_bias = reduced && canonical.ends_with(".bias");
            if canonical.ends_with(".attn.to_k.weight") || canonical.ends_with(".attn.to_v.weight")
            {
                continue;
            }
            let mut key = canonical
                .replace("transformer_blocks.", "blocks.")
                .replace("token_refiner.refiner_blocks.", "token_refiner.blocks.")
                .replace(".attn.to_out.0.", ".attn.out_proj.")
                .replace(".attn.norm_q.", ".attn.q_norm.")
                .replace(".attn.norm_k.", ".attn.k_norm.")
                .replace(".ff.net.0.proj.", ".mlp.fc1.")
                .replace(".ff.net.2.", ".mlp.fc2.");
            if key.ends_with(".attn.to_q.weight") {
                key = key.replace(".attn.to_q.weight", ".attn.qkv_proj.weight");
                shape[0] *= 3;
            }
            for (canonical, raw) in [
                ("proj_in.", "video_patch_proj."),
                ("audio_proj_in.", "audio_patch_proj."),
                ("context_embedder.", "condition_proj."),
                ("time_embedder.linear_1.", "time_embedder.proj_in."),
                ("time_embedder.linear_2.", "time_embedder.proj_out."),
                ("norm_out.norm.", "final_layer.norm."),
                ("norm_out.linear.", "final_layer.adaln_proj.linear."),
                ("proj_out.", "final_layer.video_out."),
                ("audio_proj_out.", "final_layer.audio_out."),
            ] {
                if let Some(rest) = key.strip_prefix(canonical) {
                    key = format!("{raw}{rest}");
                    break;
                }
            }
            let quantized = matches!(layout, "convrot" | "pruned" | "pruned-other" | "w4a8")
                && (key.starts_with("blocks.")
                    || (layout == "w4a8" && key.starts_with("token_refiner.blocks.")))
                && shape.len() == 2
                && key.ends_with(".weight")
                && (key.contains(".attn.")
                    || key.contains(".mlp.")
                    || (!pruned && key.contains(".adaln_proj.linear.")));
            let w4a8 = layout == "w4a8" && quantized && key.starts_with("blocks.");
            if w4a8 {
                shape[1] /= 2;
            }
            let dtype = if quantized {
                "I8"
            } else if reduced_weight {
                "BF16"
            } else if folded_bias {
                "F16"
            } else {
                "F32"
            };
            let offset = payload.len();
            if table {
                for row in 0..1025 {
                    for column in 0..8 {
                        let mut value = ((row as f32 / 1024.0) - 0.5) * (column + 1) as f32 / 32.0;
                        if layout == "pruned-other" && row == 0 && column == 3 {
                            value += 0.125;
                        }
                        payload.extend_from_slice(&value.to_le_bytes());
                    }
                }
            } else if reduced_weight {
                for row in 0..shape[0] {
                    for column in 0..shape[1] {
                        let value = ((row % 7 + 1) * (column + 1)) as f32 / 512.0;
                        payload.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
                    }
                }
            } else if folded_bias {
                for row in 0..shape[0] {
                    let bits = [0xac00u16, 0xa800, 0, 0x2800, 0x2c00][row % 5];
                    payload.extend_from_slice(&bits.to_le_bytes());
                }
            } else {
                let size = shape.iter().product::<usize>() * if quantized { 1 } else { 4 };
                payload.resize(offset + size, if quantized { 0 } else { 0x3a });
                if quantized {
                    for row in 0..shape[0] {
                        payload[offset + row * shape[1]] = 58;
                    }
                }
            }
            header.insert(
                key.clone(),
                json!({"dtype":dtype,"shape":shape,"data_offsets":[offset,payload.len()]}),
            );
            if w4a8 {
                let base = key.strip_suffix(".weight").unwrap();
                let offset = payload.len();
                payload.resize(offset + shape[0] * shape[1] / 8, 0x38);
                header.insert(format!("{base}.weight_s_rel"), json!({"dtype":"F8_E4M3","shape":[shape[0],shape[1]/8],"data_offsets":[offset,payload.len()]}));
                let offset = payload.len();
                for _ in 0..shape[0] {
                    payload.extend(0.125f32.to_le_bytes());
                }
                header.insert(
                    format!("{base}.weight_s_channel"),
                    json!({"dtype":"F32","shape":[shape[0]],"data_offsets":[offset,payload.len()]}),
                );
                let offset = payload.len();
                for i in 0..16 {
                    payload.extend((i as f32 - 7.5).to_le_bytes());
                }
                header.insert(
                    format!("{base}.weight_codebook"),
                    json!({"dtype":"F32","shape":[16],"data_offsets":[offset,payload.len()]}),
                );
                let descriptor =
                    json!({"format":"asym_w4a8_int8","group_size":16,"convrot_groupsize":256})
                        .to_string()
                        .into_bytes();
                let offset = payload.len();
                payload.extend_from_slice(&descriptor);
                header.insert(format!("{base}.comfy_quant"), json!({"dtype":"U8","shape":[descriptor.len()],"data_offsets":[offset,payload.len()]}));
            } else if quantized {
                let base = key.strip_suffix(".weight").unwrap();
                let offset = payload.len();
                for _ in 0..shape[0] {
                    payload.extend(0.125f32.to_le_bytes());
                }
                header.insert(format!("{base}.weight_scale"), json!({"dtype":"F32","shape":[shape[0],1],"data_offsets":[offset,payload.len()]}));
                let descriptor = json!({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":if shape[1] == 64 {64} else {256}}).to_string().into_bytes();
                let offset = payload.len();
                payload.extend_from_slice(&descriptor);
                header.insert(format!("{base}.comfy_quant"), json!({"dtype":"U8","shape":[descriptor.len()],"data_offsets":[offset,payload.len()]}));
            }
        }
        let encoded = serde_json::to_vec(&header).unwrap();
        let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
        bytes.extend(encoded);
        bytes.extend(payload);
        std::fs::write(source.join("renamed-user-checkpoint.safetensors"), bytes).unwrap();
        files = vec!["renamed-user-checkpoint.safetensors".into()];
    } else if layout == "sharded" {
        let file = source.join("diffusion_pytorch_model.safetensors");
        let bytes = std::fs::read(&file).unwrap();
        let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let original: Map<String, Value> = serde_json::from_slice(&bytes[8..8 + len]).unwrap();
        let mut index = Map::new();
        files = vec![
            "config.json".into(),
            "diffusion_pytorch_model.safetensors.index.json".into(),
        ];
        for part in 0..2 {
            let name = format!("renamed-part-{part}.safetensors");
            let mut header = Map::new();
            let mut payload = Vec::new();
            for (i, (key, value)) in original.iter().enumerate() {
                if i % 2 != part {
                    continue;
                }
                let start = value["data_offsets"][0].as_u64().unwrap() as usize;
                let end = value["data_offsets"][1].as_u64().unwrap() as usize;
                let offset = payload.len();
                payload.extend_from_slice(&bytes[8 + len + start..8 + len + end]);
                let mut value = value.clone();
                value["data_offsets"] = json!([offset, payload.len()]);
                header.insert(key.clone(), value);
                index.insert(key.clone(), json!(name));
            }
            let encoded = serde_json::to_vec(&header).unwrap();
            let mut output = (encoded.len() as u64).to_le_bytes().to_vec();
            output.extend(encoded);
            output.extend(payload);
            std::fs::write(source.join(&name), output).unwrap();
            files.push(name);
        }
        std::fs::write(
            source.join("diffusion_pytorch_model.safetensors.index.json"),
            json!({"weight_map":index}).to_string(),
        )
        .unwrap();
        std::fs::remove_file(file).unwrap();
    }
    let store = crate::checkpoint_plan_store::CheckpointPlanStore::open(data_dir);
    let ingest = crate::checkpoint_ingest::ManagedIngest::begin(
        &store,
        model_id,
        crate::checkpoint_import::ManagedProvenanceV1 {
            source: "local".to_owned(),
            ..Default::default()
        },
    )
    .expect("ingest begins");
    for file in &files {
        ingest
            .stage_copy_file(&source.join(file), file)
            .expect("stages");
    }
    let declaration = json!({"family":"minimax-h3","baseModel":if partition == "ref2va" {"minimax_h3_ref"} else {"minimax_h3"},
        "minimaxH3Partition":partition,"importComponentTier":component_tier,"downloads":component_downloads(component_tier,partition)});
    let context = captured_component_context(data_dir, declaration.as_object().unwrap());
    let install = ingest
        .finalize_with_context(
            if matches!(
                layout,
                "native" | "convrot" | "pruned" | "pruned-other" | "w4a8"
            ) {
                "renamed-user-checkpoint.safetensors"
            } else if layout == "sharded" {
                "renamed-part-0.safetensors"
            } else {
                "diffusion_pytorch_model.safetensors"
            },
            None,
            context,
        )
        .expect("a supported H3 DiT commits");
    let semantic_digest = install.compiled.record.plan.semantic_digest.clone();
    let mut entry = json!({
        "id": model_id,
        "name": "Imported H3 fine-tune",
        "type": "image",
        "family": "minimax-h3",
        "baseModel": if partition == "ref2va" { "minimax_h3_ref" } else { "minimax_h3" },
        "minimaxH3Partition": partition,
        "importComponentTier": component_tier,
        "downloads": component_downloads(component_tier, partition),
        "importPlan": {
            "checkpointId": install.checkpoint_id,
            "planId": install.compiled.plan.plan_id,
            "semanticDigest": semantic_digest,
        },
        "paths": { "model": install.install_path.display().to_string() },
    })
    .as_object()
    .cloned()
    .expect("object");
    let assembly = crate::minimax_h3_import::MiniMaxH3ImportAssembly::from_declared_plan(
        &install.compiled.plan,
        &entry,
    )
    .expect("explicit complete assembly");
    crate::minimax_h3_import::stamp_imported_minimax_h3_entry(&mut entry, &assembly);
    crate::lora_family::apply_model_manifest_defaults(&mut entry, "video", Some("minimax-h3"));
    ManagedMiniMaxH3Import {
        entry,
        install_dir: install.install_path.clone(),
        checkpoint_id: install.checkpoint_id.clone(),
        plan_id: install.compiled.plan.plan_id.clone(),
        semantic_digest,
        _cache_root: cache_root,
    }
}

fn registered_component_revision(repo: &str) -> &'static str {
    let rows = crate::builtin_manifests::builtin_model_entry("minimax_h3")
        .expect("minimax_h3 is a registered builtin")["downloads"]
        .as_array()
        .expect("registered minimax_h3 downloads");
    let mut revisions = rows
        .iter()
        .filter(|row| row["repo"] == repo)
        .filter_map(|row| row["revision"].as_str());
    let revision = revisions.next().expect("registered component repository");
    assert!(
        revisions.all(|other| other == revision),
        "{repo}: the registered base pins one revision per component repository"
    );
    revision
}

pub fn shared_revision() -> &'static str {
    registered_component_revision("MiniMaxAI/MiniMax-H3")
}

pub fn tier_revision() -> &'static str {
    registered_component_revision("SceneWorks/minimax-h3-mlx")
}

pub fn captured_component_context(
    data_dir: &Path,
    entry: &Map<String, Value>,
) -> std::collections::BTreeMap<String, Value> {
    use crate::model_artifacts::provenance::{
        capture_h3_component_closure_with_check, import_declaration_context, MODEL_DECLARATION_KEY,
    };
    let library = crate::hf_home::model_source_library(data_dir);
    assert!(
        library.root().starts_with(data_dir.parent().unwrap()),
        "component capture fixtures require a private per-data cache guard"
    );
    let declaration = json!({"family":entry.get("family"),"baseModel":entry.get("baseModel"),
        "minimaxH3Partition":entry.get("minimaxH3Partition"),"importComponentTier":entry.get("importComponentTier"),
        "downloads":entry.get("downloads")});
    let declaration = declaration.as_object().unwrap();
    let mut context =
        import_declaration_context(declaration).expect("fixture declaration is valid");
    context
        .get_mut(MODEL_DECLARATION_KEY)
        .expect("fixture declaration context")["componentClosure"] =
        capture_h3_component_closure_with_check(data_dir, declaration, &|| Ok(()))
            .expect("complete real fixture component closure");
    context
}

pub fn shared_component_snapshot(data_dir: &Path) -> PathBuf {
    component_snapshot(data_dir, "MiniMaxAI/MiniMax-H3", shared_revision())
}

pub fn tier_component_snapshot(data_dir: &Path) -> PathBuf {
    component_snapshot(data_dir, "SceneWorks/minimax-h3-mlx", tier_revision())
}

fn component_snapshot(data_dir: &Path, repo: &str, revision: &str) -> PathBuf {
    crate::hf_home::model_source_library(data_dir)
        .repository_root(repo)
        .expect("fixture component repository")
        .join("snapshots")
        .join(revision)
}

pub fn restage_component_snapshots(data_dir: &Path) {
    restage_component_snapshots_with(data_dir, false, write_shared_configs);
}

pub fn restage_component_snapshots_with(
    data_dir: &Path,
    include_registered_fl2va_weights: bool,
    write_configs: impl Fn(&Path, &Path),
) {
    assert!(
        crate::hf_home::model_source_library(data_dir)
            .root()
            .starts_with(data_dir.parent().unwrap()),
        "fixture reset must never address a real/shared HF cache"
    );
    for repo in ["MiniMaxAI/MiniMax-H3", "SceneWorks/minimax-h3-mlx"] {
        let root = crate::hf_home::model_source_library(data_dir)
            .repository_root(repo)
            .expect("fixture component repository");
        if root.exists() {
            std::fs::remove_dir_all(&root).expect("fixture snapshot reset removes the repo tree");
        }
    }
    stage_component_snapshots_with(data_dir, include_registered_fl2va_weights, write_configs);
}

pub fn stage_component_snapshots(data_dir: &Path) {
    stage_component_snapshots_with(data_dir, false, write_shared_configs);
}

pub fn stage_component_snapshots_with(
    data_dir: &Path,
    include_registered_fl2va_weights: bool,
    write_configs: impl Fn(&Path, &Path),
) {
    let library = crate::hf_home::model_source_library(data_dir);
    assert!(
        library.root().starts_with(data_dir.parent().unwrap()),
        "fixture component snapshots require a private data-root cache guard"
    );
    let base = library
        .repository_root("MiniMaxAI/MiniMax-H3")
        .unwrap()
        .join("snapshots")
        .join(shared_revision());
    let tiers = library
        .repository_root("SceneWorks/minimax-h3-mlx")
        .unwrap()
        .join("snapshots")
        .join(tier_revision());
    fn copy_missing(source: &Path, target: &Path) {
        std::fs::create_dir_all(target).unwrap();
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            let destination = target.join(entry.file_name());
            if entry.path().is_dir() {
                copy_missing(&entry.path(), &destination);
            } else if !destination.exists() {
                std::fs::copy(entry.path(), destination).unwrap();
            }
        }
    }
    let scratch = data_dir.join("cache/synthetic-component-staging");
    let scratch_base = scratch.join("base");
    let scratch_tiers = scratch.join("tiers");
    for tier in ["q4", "q8", "bf16"] {
        let encoder = if tier == "bf16" {
            scratch_base.join("text_encoder")
        } else {
            scratch_tiers.join(tier).join("text_encoder")
        };
        write_configs(&scratch_base, &encoder);
        write_companion(&scratch_tiers.join(tier).join("transformer_ref"));
        write_companion(&scratch_tiers.join(tier).join("transformer"));
    }
    write_companion(&scratch_base.join("transformer"));
    if include_registered_fl2va_weights {
        write_registered_fl2va_weights(&scratch_base);
    }
    copy_missing(&scratch_base, &base);
    copy_missing(&scratch_tiers, &tiers);
}

pub fn stage_registered_closure_components(data_dir: &Path) {
    let snapshot = shared_component_snapshot(data_dir);
    assert!(
        snapshot.starts_with(data_dir.parent().unwrap()),
        "fixture component staging must never address a real/shared HF cache"
    );
    write_registered_fl2va_weights(&snapshot);
}

fn write_registered_fl2va_weights(base: &Path) {
    let weights = base.join("FL2VA/audio_vae/model.safetensors");
    if registered_fl2va_row_is_a_directory() && !weights.exists() {
        write_safetensors(&weights, &[("weight", "F16")], 0x2d);
    }
}

fn registered_fl2va_row_is_a_directory() -> bool {
    let mut base = Value::Object(
        crate::builtin_manifests::builtin_model_entry("minimax_h3")
            .expect("minimax_h3 is a registered builtin")
            .clone(),
    );
    crate::model_artifacts::artifact_selection::retain_downloads_for_os(
        &mut base,
        std::env::consts::OS,
    );
    base["downloads"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|row| row["componentId"] == "fl2va_audio_vae_config")
        .flat_map(|row| row["files"].as_array().into_iter().flatten())
        .filter_map(Value::as_str)
        .any(|file| file.ends_with("/*"))
}

pub fn component_downloads(tier: &str, partition: &str) -> Vec<Value> {
    let mut rows = Vec::new();
    for (id, dir) in [
        ("tokenizer", "tokenizer"),
        ("video_vae", "vae"),
        ("audio_vae", "audio_vae"),
        ("fl2va_audio_vae_config", "FL2VA/audio_vae"),
    ] {
        rows.push(json!({"provider":"huggingface","repo":"MiniMaxAI/MiniMax-H3","revision":shared_revision(),"coRequisite":true,"componentId":id,"subdir":dir,"files":if id == "fl2va_audio_vae_config" { json!(["FL2VA/audio_vae/config.json","FL2VA/audio_vae/config.yaml","FL2VA/audio_vae/metadata.json"]) } else { json!([format!("{dir}/*")]) }}));
    }
    let encoder = if tier == "bf16" {
        "text_encoder".to_owned()
    } else {
        format!("{tier}/text_encoder")
    };
    rows.push(json!({"provider":"huggingface","repo":if tier == "bf16" { "MiniMaxAI/MiniMax-H3" } else { "SceneWorks/minimax-h3-mlx" },"revision":if tier == "bf16" {shared_revision()} else {tier_revision()},"coRequisite":true,"variant":tier,"componentId":"text_encoder","subdir":encoder,"files":[format!("{encoder}/*")]}));
    if partition != "hybrid" {
        let companion = if partition == "ref2va" {
            "transformer"
        } else {
            "transformer_ref"
        };
        let dir = format!("{tier}/{companion}");
        rows.push(json!({"provider":"huggingface","repo":"SceneWorks/minimax-h3-mlx","revision":tier_revision(),"coRequisite":true,"variant":tier,"subdir":dir,"files":[format!("{dir}/*")]}));
    }
    rows
}

pub fn write_companion(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    write_safetensors(&dir.join("fixture.safetensors"), &[("weight", "F16")], 0x2a);
    std::fs::write(
        dir.join("diffusion_pytorch_model.safetensors.index.json"),
        json!({"weight_map":{"weight":"fixture.safetensors"}}).to_string(),
    )
    .unwrap();
}

pub fn write_shared_configs(root: &Path, encoder: &Path) {
    let put = |path: PathBuf, value: Value| {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, value.to_string()).unwrap();
    };
    put(
        encoder.join("config.json"),
        json!({"text_config":{"hidden_size":5120}}),
    );
    put(
        encoder.join("model.safetensors.index.json"),
        json!({"weight_map":{"weight":"fixture.safetensors"}}),
    );
    write_safetensors(
        &encoder.join("fixture.safetensors"),
        &[("weight", "F16")],
        0x2a,
    );
    for (dir, channels) in [("vae", 24), ("audio_vae", 32)] {
        put(
            root.join(dir).join("config.json"),
            json!({"latent_channels":channels}),
        );
        write_safetensors(
            &root.join(dir).join("fixture.safetensors"),
            &[("weight", "F16")],
            0x2b,
        );
    }
    put(
        root.join("tokenizer/tokenizer.json"),
        json!({"model":{"type":"BPE","vocab":{},"merges":[]}}),
    );
    put(root.join("tokenizer/tokenizer_config.json"), json!({}));
    for name in ["config.json", "metadata.json"] {
        put(root.join("FL2VA/audio_vae").join(name), json!({}));
    }
    std::fs::write(
        root.join("FL2VA/audio_vae/config.yaml"),
        "model_config: {}\n",
    )
    .unwrap();
}
