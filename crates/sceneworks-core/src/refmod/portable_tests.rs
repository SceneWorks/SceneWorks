//! SW-6058: portable RefMods against an independent corpus — real community and upstream headers
//! with synthesized tensors, legacy sidecars and mode aliases, a RefLoRA bundle, and corrupt,
//! oversized and non-finite files — plus an emulation of upstream's loader (`core.py`
//! `read_refmod_meta` + `H3RefMod.load`) that every exported file must satisfy.

use super::*;
use crate::refmod::catalog::{
    load_catalogued_refmod_artifact, refmod_artifact_state, RefModArtifactStatus,
};
use crate::refmod::fixtures::{
    community_refmod, reflora_bundle, small_meta, small_refmod, synthesize_safetensors,
    COMMUNITY_REFMOD_HEADERS, REFLORA_BUNDLE_HEADER,
};
use crate::refmod::{linked_refmod_engine, refmod_artifact_path};
use serde_json::{json, Value};

const NOW: &str = "2026-12-01T00:00:00Z";

/// What upstream's loader reads from a file, emulated from `core.py` without torch:
/// `read_refmod_meta` (header `refmod_meta` → `json.loads`, else the legacy sidecar) and
/// `H3RefMod.load` (`load_file(...)["latent"]`, `int(meta.get(...))`, `normalize_mode`, the
/// defaults). Panics wherever upstream would raise.
#[derive(Debug, PartialEq)]
struct UpstreamMod {
    name: String,
    kind: String,
    latent_shape: Vec<u64>,
    dtype: String,
    latent_h: i64,
    latent_w: i64,
    latent_t: i64,
    mode: String,
    source: String,
    source_shape: String,
    pool: String,
    optimize_steps: i64,
    tags: Vec<String>,
    description: String,
    concept_type: String,
    latent_payload: Vec<u8>,
}

fn py_int(value: Option<&Value>, default: i64) -> i64 {
    match value {
        None => default,
        Some(Value::Number(n)) => n
            .as_i64()
            .unwrap_or_else(|| n.as_f64().expect("number") as i64),
        Some(Value::String(s)) => s.trim().parse().expect("int(str)"),
        Some(other) => panic!("upstream int() raises on {other}"),
    }
}

fn py_str(value: Option<&Value>, default: &str) -> String {
    match value {
        None => default.to_owned(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

fn upstream_load(bytes: &[u8], sidecar: Option<&str>, stem: &str) -> UpstreamMod {
    // safetensors container: u64 LE header length, JSON header, contiguous payload.
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).expect("header JSON");
    let payload = &bytes[8 + header_len..];
    let meta: Value = match header
        .pointer("/__metadata__/refmod_meta")
        .and_then(Value::as_str)
    {
        Some(text) => serde_json::from_str(text).expect("refmod_meta is a JSON string"),
        None => serde_json::from_str(sidecar.expect("no header meta and no sidecar"))
            .expect("sidecar JSON"),
    };
    // `load_file(...)["latent"]`.
    let latent = header.get("latent").expect("`latent` tensor");
    let shape: Vec<u64> = latent["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|axis| axis.as_u64().unwrap())
        .collect();
    let dtype = latent["dtype"].as_str().unwrap().to_owned();
    let [start, end] = [0, 1].map(|i| latent["data_offsets"][i].as_u64().unwrap() as usize);
    assert_eq!(
        end - start,
        shape.iter().product::<u64>() as usize * 2,
        "an F16 payload"
    );
    assert!(end <= payload.len(), "payload covers the tensor");
    let kind = py_str(meta.get("kind"), "image");
    // `nodes:199`: only image/video mods are listed.
    assert!(matches!(kind.as_str(), "image" | "video"), "{kind}");
    let mode = match py_str(meta.get("mode"), "training").as_str() {
        "full" => "encode".to_owned(),
        "pooled" => "training".to_owned(),
        other => other.to_owned(),
    };
    let description = match meta.get("description") {
        None | Some(Value::Null) => String::new(),
        Some(value) => py_str(Some(value), ""),
    };
    let concept_type = match py_str(meta.get("concept_type"), "generic") {
        s if s.is_empty() => "generic".to_owned(),
        s => s,
    };
    UpstreamMod {
        name: py_str(meta.get("name"), stem),
        kind,
        latent_h: py_int(meta.get("latent_h"), shape[3] as i64),
        latent_w: py_int(meta.get("latent_w"), shape[4] as i64),
        latent_t: py_int(meta.get("latent_t"), shape[2] as i64),
        latent_shape: shape,
        dtype,
        mode,
        source: py_str(meta.get("source"), ""),
        source_shape: py_str(meta.get("source_shape"), ""),
        pool: py_str(meta.get("pool"), ""),
        optimize_steps: py_int(meta.get("optimize_steps"), 0),
        tags: meta
            .get("tags")
            .and_then(Value::as_array)
            .map(|tags| {
                tags.iter()
                    .map(|tag| tag.as_str().unwrap().to_owned())
                    .collect()
            })
            .unwrap_or_default(),
        description,
        concept_type,
        latent_payload: payload[start..end].to_vec(),
    }
}

fn header_meta(bytes: &[u8]) -> serde_json::Map<String, Value> {
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
    serde_json::from_str::<Value>(header["__metadata__"]["refmod_meta"].as_str().unwrap())
        .unwrap()
        .as_object()
        .unwrap()
        .clone()
}

fn import(file_name: &str, bytes: Vec<u8>) -> PreparedRefModImport {
    prepare_refmod_import(&RefModImportSource::new(file_name, bytes), NOW)
        .unwrap_or_else(|refusal| panic!("{file_name}: {refusal}"))
}

fn refusal(file_name: &str, bytes: Vec<u8>) -> RefModImportRefusal {
    prepare_refmod_import(&RefModImportSource::new(file_name, bytes), NOW).unwrap_err()
}

#[test]
fn every_community_refmod_imports_with_its_metadata_latent_and_hint_intact() {
    for (stem, header) in COMMUNITY_REFMOD_HEADERS {
        let source = community_refmod(stem);
        let file = format!("{stem}.safetensors");
        let before = upstream_load(&source, None, stem);
        let prepared = import(&file, source.clone());
        // Upstream reads the stored file exactly as it read the source.
        assert_eq!(upstream_load(&prepared.bytes, None, stem), before, "{stem}");
        // Every key the publisher wrote survives verbatim; SceneWorks adds only its namespace.
        let written = header_meta(&source);
        let stored = header_meta(&prepared.bytes);
        for (key, value) in &written {
            assert_eq!(stored.get(key), Some(value), "{stem}: {key}");
        }
        // Beyond the namespace, only upstream keys the publisher omitted are added, at the values
        // upstream's loader defaults them to (the upstream_load equality above proves it).
        let added: Vec<_> = stored
            .keys()
            .filter(|key| !written.contains_key(*key))
            .collect();
        assert!(
            added.iter().all(|key| matches!(
                key.as_str(),
                "sceneworks" | "description" | "concept_type" | "_format_version"
            )),
            "{stem}: {added:?}"
        );
        let imports = &stored["sceneworks"]["imports"];
        assert_eq!(imports[0]["sourceFileName"], file);
        assert_eq!(
            imports[0]["sourceSha256"],
            crate::hashing::sha256_bytes(&source)
        );
        assert_eq!(imports[0]["importedAt"], NOW);
        assert_eq!(imports[0]["metadataSource"], "header");
        assert!(prepared.embedded);
        // The inspector reads the published geometry and the upstream prompt hint.
        let header: Value = serde_json::from_str(header).unwrap();
        let shape: Vec<usize> = header["latent"]["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let inspection = &prepared.inspection;
        assert_eq!(inspection.latent_shape.to_vec(), shape, "{stem}");
        assert_eq!(inspection.dtype, "F16");
        assert_eq!(
            inspection.token_count as usize,
            shape[2] * (shape[3] / 2) * (shape[4] / 2)
        );
        assert_eq!(prepared.facts.token_count, inspection.token_count);
        let expected_hint = if before.description.is_empty() {
            String::new()
        } else {
            format!("{}: {}", before.concept_type, before.description)
        };
        assert_eq!(inspection.prompt_hint, expected_hint, "{stem}");
        assert_eq!(inspection.imports.len(), 1);
    }
    let adele = import(
        "minimaxh3_adele_v1_refmod.safetensors",
        community_refmod("minimaxh3_adele_v1_refmod"),
    );
    assert_eq!(adele.inspection.token_count, 8192);
    assert_eq!(
        adele.inspection.prompt_hint,
        "identity: RefMod dataset adele"
    );
    assert_eq!(adele.inspection.concept_type, "identity");
    assert!(adele.inspection.concept_description.is_some());
    assert_eq!(adele.inspection.mode, "encode");
    assert_eq!(adele.inspection.mode_alias, None);
}

#[test]
fn the_legacy_pooled_alias_is_normalized_for_readers_and_kept_in_the_file() {
    let source = community_refmod("vanellope_example");
    let prepared = import("vanellope_example.safetensors", source);
    let inspection = &prepared.inspection;
    assert_eq!(inspection.mode, "training");
    assert_eq!(inspection.mode_alias.as_deref(), Some("pooled"));
    assert_eq!(prepared.facts.mode, "training");
    assert_eq!(header_meta(&prepared.bytes)["mode"], "pooled");
    assert_eq!(prepared.import["modeAlias"], "pooled");
    // No description and no concept type: upstream's defaults, and no hint.
    assert_eq!(inspection.concept_type, "generic");
    assert_eq!(inspection.description, "");
    assert_eq!(inspection.prompt_hint, "");
    assert_eq!(inspection.optimize_steps, 500);
    assert_eq!(inspection.latent_shape, [1, 24, 44, 16, 16]);
    // Export keeps the spelling; upstream normalizes it on load.
    let export = export_refmod_artifact(&prepared.bytes, &RefModExportOptions::default()).unwrap();
    assert_eq!(header_meta(&export.bytes)["mode"], "pooled");
    assert_eq!(
        upstream_load(&export.bytes, None, "vanellope_example").mode,
        "training"
    );
}

#[test]
fn a_legacy_sidecar_supplies_metadata_and_is_embedded_on_import() {
    let mut meta = small_meta("legacy", "a red coat");
    meta["mode"] = json!("full");
    meta["concept_type"] = json!("clothing");
    let bare = small_refmod(None, [1, 2, 4], "F16", 3);
    let sidecar = meta.to_string().into_bytes();
    let upstream_before = upstream_load(&bare, Some(&meta.to_string()), "legacy");
    let source = RefModImportSource::new("legacy.safetensors", bare.clone()).with_sidecar(Some(
        RefModSidecar {
            file_name: "legacy.json".to_owned(),
            bytes: sidecar.clone(),
        },
    ));
    let prepared = prepare_refmod_import(&source, NOW).unwrap();
    assert_eq!(prepared.import["metadataSource"], "sidecar");
    assert_eq!(prepared.import["sidecar"]["fileName"], "legacy.json");
    assert_eq!(
        prepared.import["sidecar"]["sha256"],
        crate::hashing::sha256_bytes(&sidecar)
    );
    assert_eq!(prepared.inspection.mode, "encode");
    assert_eq!(prepared.inspection.mode_alias.as_deref(), Some("full"));
    assert_eq!(prepared.inspection.prompt_hint, "clothing: a red coat");
    // The stored file is self-contained: upstream reads it without the sidecar.
    assert_eq!(
        upstream_load(&prepared.bytes, None, "legacy"),
        upstream_before
    );
    // The exported legacy sidecar is the same metadata object upstream would read.
    let export = export_refmod_artifact(&prepared.bytes, &RefModExportOptions::default()).unwrap();
    let exported_sidecar: Value = serde_json::from_str(&export.sidecar).unwrap();
    for (key, value) in meta.as_object().unwrap() {
        assert_eq!(&exported_sidecar[key], value, "{key}");
    }
    assert_eq!(export.sidecar_file_name(), "legacy.json");
    // A file whose header lacks metadata with no sidecar is refused before anything is written.
    assert_eq!(
        refusal("legacy.safetensors", bare.clone()).code,
        "missing_metadata"
    );
    // A malformed sidecar is "absent", exactly as upstream treats it.
    let broken = RefModImportSource::new("legacy.safetensors", bare.clone()).with_sidecar(Some(
        RefModSidecar {
            file_name: "legacy.json".to_owned(),
            bytes: b"{not json".to_vec(),
        },
    ));
    assert_eq!(
        prepare_refmod_import(&broken, NOW).unwrap_err().code,
        "missing_metadata"
    );
    // A sidecar for another file is refused by name.
    let foreign = RefModImportSource::new("legacy.safetensors", bare.clone()).with_sidecar(Some(
        RefModSidecar {
            file_name: "other.json".to_owned(),
            bytes: sidecar.clone(),
        },
    ));
    assert_eq!(
        prepare_refmod_import(&foreign, NOW).unwrap_err().code,
        "bad_sidecar"
    );
    // A header with metadata wins over a sidecar (upstream's precedence): the sidecar is unused.
    let embedded = small_refmod(Some(&small_meta("embedded", "")), [1, 2, 4], "F16", 3);
    let both = RefModImportSource::new("embedded.safetensors", embedded).with_sidecar(Some(
        RefModSidecar {
            file_name: "embedded.json".to_owned(),
            bytes: sidecar,
        },
    ));
    let prepared = prepare_refmod_import(&both, NOW).unwrap();
    assert_eq!(prepared.import["metadataSource"], "header");
    assert!(prepared.import.get("sidecar").is_none());
    assert_eq!(prepared.inspection.name, "embedded");
}

#[test]
fn untrusted_files_are_refused_with_typed_actionable_errors() {
    let meta = small_meta("x", "");
    let small =
        |meta: &Value, shape: [usize; 3], dtype: &str| small_refmod(Some(meta), shape, dtype, 1);
    // Not a safetensors file at all, and a truncated one.
    assert_eq!(
        refusal("x.safetensors", b"garbage bytes here".to_vec()).code,
        "not_safetensors"
    );
    let mut truncated = small(&meta, [1, 2, 4], "F16");
    truncated.truncate(truncated.len() - 10);
    assert_eq!(refusal("x.safetensors", truncated).code, "not_safetensors");
    // An unrelated safetensors file (a LoRA): the long tensor list is shortened.
    let mut lora = serde_json::Map::new();
    for index in 0..40 {
        lora.insert(
            format!("diffusion_model.blocks.{index}.attn.lora_down.weight"),
            json!({"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 0]}),
        );
    }
    let unrelated = refusal(
        "lora.safetensors",
        synthesize_safetensors(&Value::Object(lora), 0),
    );
    assert_eq!(unrelated.code, "unrelated_safetensors");
    assert!(
        unrelated.message.contains("and 35 more"),
        "{}",
        unrelated.message
    );
    assert!(
        unrelated.message.contains("not a RefMod"),
        "{}",
        unrelated.message
    );
    // The RefLoRA bundle (real metadata, format v5) is named as one, small or full-size.
    let bundle = refusal("minimaxh3_aaliyah_v1_reflora.safetensors", reflora_bundle());
    assert_eq!(bundle.code, "reflora_bundle");
    assert!(
        bundle.message.contains("RefLoRA bundle"),
        "{}",
        bundle.message
    );
    let header_prefix = reflora_bundle()[..8 + REFLORA_BUNDLE_HEADER.len() + 64].to_vec();
    let full_size = RefModImportSource {
        file_name: "minimaxh3_aaliyah_v1_reflora.safetensors".to_owned(),
        bytes: header_prefix,
        total_bytes: 150_176_144,
        sidecar: None,
        origin: None,
    };
    let oversized_bundle = prepare_refmod_import(&full_size, NOW).unwrap_err();
    assert_eq!(oversized_bundle.code, "reflora_bundle");
    assert!(oversized_bundle.message.contains("150176144 bytes"));
    // A `latent` whose metadata declares the bundle kind is refused by name too.
    let mut bundle_meta = small_meta("x", "");
    bundle_meta["kind"] = json!("bundle");
    assert_eq!(
        refusal("x.safetensors", small(&bundle_meta, [1, 2, 4], "F16")).code,
        "reflora_bundle"
    );
    // An oversized file that is not a bundle: size never proves validity either way.
    let big = RefModImportSource {
        file_name: "big.safetensors".to_owned(),
        bytes: small(&meta, [1, 2, 4], "F16"),
        total_bytes: REFMOD_MAX_IMPORT_BYTES + 1,
        sidecar: None,
        origin: None,
    };
    assert_eq!(
        prepare_refmod_import(&big, NOW).unwrap_err().code,
        "oversized"
    );
    // Wrong dtype, wrong channel count, odd axis, extra tensor.
    assert_eq!(
        refusal("x.safetensors", small(&meta, [1, 2, 4], "I32")).code,
        "wrong_dtype"
    );
    let mut channels = serde_json::Map::new();
    channels.insert(
        "__metadata__".into(),
        json!({"refmod_meta": meta.to_string()}),
    );
    channels.insert(
        "latent".into(),
        json!({"dtype": "F16", "shape": [1, 23, 1, 2, 4], "data_offsets": [0, 0]}),
    );
    assert_eq!(
        refusal(
            "x.safetensors",
            synthesize_safetensors(&Value::Object(channels.clone()), 0)
        )
        .code,
        "wrong_shape"
    );
    let mut odd_meta = meta.clone();
    odd_meta["latent_h"] = json!(3);
    assert_eq!(
        refusal("x.safetensors", small(&odd_meta, [1, 3, 4], "F16")).code,
        "wrong_shape"
    );
    channels.insert(
        "latent".into(),
        json!({"dtype": "F16", "shape": [1, 24, 1, 2, 4], "data_offsets": [0, 0]}),
    );
    channels.insert(
        "extra".into(),
        json!({"dtype": "F16", "shape": [2], "data_offsets": [0, 0]}),
    );
    assert_eq!(
        refusal(
            "x.safetensors",
            synthesize_safetensors(&Value::Object(channels), 0)
        )
        .code,
        "wrong_tensors"
    );
    // Non-finite values (NaN and infinity) in F16 and F32.
    for (dtype, bad) in [
        ("F16", 0x7e00u32),
        ("F16", 0x7c00),
        ("F32", 0x7fc0_0000),
        ("F32", 0x7f80_0000),
    ] {
        let mut bytes = small(&meta, [1, 2, 4], dtype);
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let at = 8 + header_len + 5 * if dtype == "F16" { 2 } else { 4 };
        if dtype == "F16" {
            bytes[at..at + 2].copy_from_slice(&(bad as u16).to_le_bytes());
        } else {
            bytes[at..at + 4].copy_from_slice(&bad.to_le_bytes());
        }
        let refused = refusal("x.safetensors", bytes);
        assert_eq!(
            refused.code, "non_finite",
            "{dtype} {bad:#x}: {}",
            refused.message
        );
    }
    // Metadata that disagrees with the latent, or with itself.
    let mut mismatch = meta.clone();
    mismatch["latent_w"] = json!(8);
    assert_eq!(
        refusal("x.safetensors", small(&mismatch, [1, 2, 4], "F16")).code,
        "metadata_mismatch"
    );
    assert_eq!(
        refusal("x.safetensors", small(&meta, [2, 2, 4], "F16")).code,
        "metadata_mismatch"
    );
    let mut tags = meta.clone();
    tags["tags"] = json!("not a list");
    assert_eq!(
        refusal("x.safetensors", small(&tags, [1, 2, 4], "F16")).code,
        "bad_metadata"
    );
    // A latent above the 65,536-token bound.
    let mut huge = meta.clone();
    huge["latent_h"] = json!(512);
    huge["latent_w"] = json!(514);
    let refused = refusal("x.safetensors", small(&huge, [1, 512, 514], "F16"));
    assert_eq!(refused.code, "too_many_tokens", "{}", refused.message);
    // Only .safetensors files are RefMods.
    assert_eq!(
        refusal("x.json", small(&meta, [1, 2, 4], "F16")).code,
        "bad_file_name"
    );
}

#[test]
fn import_export_import_round_trips_metadata_hints_and_provenance() {
    // A SceneWorks-created RefMod: its provenance carries the recipe and source fingerprints.
    let mut meta = small_meta("Ada", "a woman with red hair");
    meta["sceneworks"] = json!({
        "source_fingerprints": ["f".repeat(64)],
        "recipe": crate::refmod::RefModRecipe::identity("Ada"),
        "engine_revision": "e".repeat(40),
        "backend": "mlx",
        "jobId": "job_1",
    });
    meta["custom_tool_key"] = json!({"kept": true});
    let created = small_refmod(Some(&meta), [1, 2, 4], "F16", 9);
    let first = import("Ada.safetensors", created.clone());
    assert_eq!(
        first.inspection.extra_keys,
        vec!["custom_tool_key".to_owned()]
    );
    assert!(first.inspection.recipe.is_some());
    let export = export_refmod_artifact(
        &first.bytes,
        &RefModExportOptions {
            name: Some("Ada (2)".to_owned()),
            strip_provenance: false,
        },
    )
    .unwrap();
    assert_eq!(export.file_name(), "Ada (2).safetensors");
    let second = import(&export.file_name(), export.bytes.clone());
    let inspection = &second.inspection;
    assert_eq!(inspection.name, "Ada (2)");
    assert_eq!(inspection.description, "a woman with red hair");
    assert_eq!(inspection.prompt_hint, "identity: a woman with red hair");
    assert_eq!(inspection.recipe, first.inspection.recipe);
    assert_eq!(inspection.extra_keys, vec!["custom_tool_key".to_owned()]);
    assert_eq!(
        header_meta(&second.bytes)["custom_tool_key"],
        json!({"kept": true})
    );
    let provenance = inspection.provenance.as_ref().unwrap();
    assert_eq!(provenance["source_fingerprints"], json!(["f".repeat(64)]));
    assert_eq!(provenance["jobId"], "job_1");
    assert_eq!(
        inspection.imports.len(),
        2,
        "each import appends its record"
    );
    assert_eq!(inspection.imports[0]["sourceFileName"], "Ada.safetensors");
    assert_eq!(
        inspection.imports[1]["sourceFileName"],
        "Ada (2).safetensors"
    );
    // The latent never changes across the trip.
    assert_eq!(second.latent_sha256, first.latent_sha256);
    assert_eq!(
        upstream_load(&created, None, "Ada").latent_payload,
        upstream_load(&second.bytes, None, "Ada").latent_payload
    );
    // Stripping provenance removes only the namespace; upstream still loads it identically.
    let stripped = export_refmod_artifact(
        &second.bytes,
        &RefModExportOptions {
            name: None,
            strip_provenance: true,
        },
    )
    .unwrap();
    let stripped_meta = header_meta(&stripped.bytes);
    assert!(!stripped_meta.contains_key("sceneworks"));
    assert_eq!(stripped_meta["custom_tool_key"], json!({"kept": true}));
    let mut expected = upstream_load(&second.bytes, None, "x");
    expected.name = "Ada (2)".to_owned();
    assert_eq!(upstream_load(&stripped.bytes, None, "x"), expected);
}

#[test]
fn a_bf16_or_f32_latent_keeps_its_dtype_and_values() {
    for dtype in ["BF16", "F32"] {
        let source = small_refmod(Some(&small_meta("b", "")), [1, 2, 4], dtype, 4);
        let prepared = import("b.safetensors", source.clone());
        assert_eq!(prepared.inspection.dtype, dtype);
        let read = |bytes: &[u8]| {
            gen_core::refmod::RefModArtifact::read_safetensors_bytes(bytes, None, "b")
                .unwrap()
                .latent
        };
        assert_eq!(read(&prepared.bytes), read(&source));
    }
}

#[test]
fn a_foreign_sceneworks_value_is_preserved_and_the_import_recorded_in_the_catalog_only() {
    let mut meta = small_meta("f", "");
    meta["sceneworks"] = json!("another tool's string");
    let prepared = import(
        "f.safetensors",
        small_refmod(Some(&meta), [1, 2, 4], "F16", 2),
    );
    assert!(!prepared.embedded);
    assert_eq!(
        header_meta(&prepared.bytes)["sceneworks"],
        "another tool's string"
    );
    assert_eq!(prepared.import["sourceFileName"], "f.safetensors");
}

#[test]
fn import_names_are_sanitized_bounded_and_never_collide() {
    let inspection = import(
        "a.safetensors",
        small_refmod(Some(&small_meta(" left/right ", "")), [1, 2, 4], "F16", 0),
    )
    .inspection;
    assert_eq!(refmod_import_name(None, &inspection).unwrap(), "left_right");
    assert_eq!(
        refmod_import_name(Some("  Mine "), &inspection).unwrap(),
        "Mine"
    );
    assert_eq!(
        refmod_import_name(Some("  "), &inspection)
            .unwrap_err()
            .code,
        "bad_name"
    );
    assert_eq!(
        refmod_import_name(Some(&"x".repeat(121)), &inspection)
            .unwrap_err()
            .code,
        "bad_name"
    );
    assert_eq!(unique_refmod_name("Ada", ["Bob"]), "Ada");
    assert_eq!(unique_refmod_name("Ada", ["ada", "Ada (2)"]), "Ada (3)");
    let long = "y".repeat(120);
    let unique = unique_refmod_name(&long, [long.as_str()]);
    assert_eq!(unique.chars().count(), 120);
    assert!(unique.ends_with(" (2)"));
    assert_eq!(refmod_export_file_stem("a:b*c?/d"), "a_b_c__d");
    assert_eq!(refmod_export_file_stem(" ..  "), "refmod");
    assert_eq!(file_stem("dir/sub\\name.v1.safetensors"), "name.v1");
}

#[test]
fn relink_accepts_only_the_same_latent() {
    let source = small_refmod(Some(&small_meta("r", "")), [1, 2, 4], "F16", 5);
    let prepared = import("r.safetensors", source.clone());
    let stored_sha = crate::hashing::sha256_bytes(&prepared.bytes);
    let entry = json!({
        "id": "refmod_r", "name": "r", "artifactSha256": stored_sha,
        "latentSha256": prepared.latent_sha256,
    });
    // The exact stored file is republished verbatim.
    let exact = prepare_refmod_relink(
        &entry,
        &RefModImportSource::new("moved.safetensors", prepared.bytes.clone()),
        NOW,
    )
    .unwrap();
    assert!(exact.exact);
    assert_eq!(exact.bytes, prepared.bytes);
    // The original community file carries the same latent: rewritten like an import.
    let original = prepare_refmod_relink(
        &entry,
        &RefModImportSource::new("r.safetensors", source),
        NOW,
    )
    .unwrap();
    assert!(!original.exact);
    assert_eq!(original.latent_sha256, prepared.latent_sha256);
    // A different latent is a different RefMod.
    let other = small_refmod(Some(&small_meta("r", "")), [1, 2, 4], "F16", 6);
    let refused = prepare_refmod_relink(
        &entry,
        &RefModImportSource::new("other.safetensors", other.clone()),
        NOW,
    )
    .unwrap_err();
    assert_eq!(refused.code, "relink_mismatch");
    assert!(refused.message.contains("Import it as a new RefMod"));
    // Without a latent fingerprint, only the exact file relinks.
    let legacy = json!({"id": "refmod_r", "name": "r", "artifactSha256": stored_sha});
    assert_eq!(
        prepare_refmod_relink(
            &legacy,
            &RefModImportSource::new("o.safetensors", other),
            NOW
        )
        .unwrap_err()
        .code,
        "relink_mismatch"
    );
    // An invalid file is refused for what it is.
    assert_eq!(
        prepare_refmod_relink(
            &entry,
            &RefModImportSource::new("g.safetensors", b"junk".to_vec()),
            NOW
        )
        .unwrap_err()
        .code,
        "not_safetensors"
    );
}

fn publish_fixture(data: &std::path::Path, id: &str, bytes: &[u8]) -> String {
    let path = refmod_artifact_path(data, id).unwrap();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, bytes).unwrap();
    crate::hashing::sha256_bytes(bytes)
}

#[test]
fn the_catalog_reports_installed_missing_and_stale_artifacts() {
    let data = tempfile::tempdir().unwrap();
    let bytes = import(
        "s.safetensors",
        small_refmod(Some(&small_meta("s", "")), [1, 2, 4], "F16", 1),
    )
    .bytes;
    let sha = publish_fixture(data.path(), "refmod_s", &bytes);
    let entry = json!({"id": "refmod_s", "name": "S", "artifactSha256": sha});
    assert_eq!(
        refmod_artifact_state(data.path(), &entry).status,
        RefModArtifactStatus::Installed
    );
    // Changed on disk → stale (the digest cache notices the change).
    std::thread::sleep(std::time::Duration::from_millis(20));
    let mut changed = bytes.clone();
    let last = changed.len() - 1;
    changed[last] ^= 0x01;
    std::fs::write(
        refmod_artifact_path(data.path(), "refmod_s").unwrap(),
        &changed,
    )
    .unwrap();
    let stale = refmod_artifact_state(data.path(), &entry);
    assert_eq!(stale.status, RefModArtifactStatus::Stale);
    assert!(stale.message.unwrap().contains("Relink"));
    // Removed → missing.
    std::fs::remove_file(refmod_artifact_path(data.path(), "refmod_s").unwrap()).unwrap();
    let missing = refmod_artifact_state(data.path(), &entry);
    assert_eq!(missing.status, RefModArtifactStatus::Missing);
    let message = missing.message.unwrap();
    assert!(message.contains("removed or moved"), "{message}");
    // These messages reach the browser and MCP clients: the file's name, never this machine's path.
    let local = data.path().to_string_lossy().into_owned();
    assert!(
        message.contains("refmod_s.safetensors does not exist"),
        "{message}"
    );
    assert!(!message.contains(&local), "{message}");
    // A symlinked RefMod directory is never followed.
    #[cfg(unix)]
    {
        let elsewhere = tempfile::tempdir().unwrap();
        let dir = refmod_artifact_path(data.path(), "refmod_s").unwrap();
        let dir = dir.parent().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        std::fs::write(elsewhere.path().join("refmod_s.safetensors"), &bytes).unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), dir).unwrap();
        let linked = refmod_artifact_state(data.path(), &entry);
        assert_eq!(linked.status, RefModArtifactStatus::Missing);
        let refused = load_catalogued_refmod_artifact(
            linked_refmod_engine().as_ref(),
            data.path(),
            "refmod_s",
            "“S” (refmod_s)",
            Some(&sha),
        )
        .unwrap_err();
        for message in [linked.message.unwrap(), refused.to_string()] {
            assert!(message.contains("symbolic link"), "{message}");
            assert!(!message.contains(&local), "{message}");
        }
        // A file that is there but cannot be read (here, a directory in its place).
        std::fs::remove_file(dir).unwrap();
        std::fs::create_dir_all(dir.join("refmod_s.safetensors")).unwrap();
        let unreadable = load_catalogued_refmod_artifact(
            linked_refmod_engine().as_ref(),
            data.path(),
            "refmod_s",
            "“S” (refmod_s)",
            Some(&sha),
        )
        .unwrap_err()
        .to_string();
        assert!(
            unreadable.contains("refmod_s.safetensors cannot be read"),
            "{unreadable}"
        );
        assert!(!unreadable.contains(&local), "{unreadable}");
    }
}

#[test]
fn the_catalogued_load_refuses_missing_stale_and_invalid_artifacts_against_the_pin() {
    let engine = linked_refmod_engine();
    let data = tempfile::tempdir().unwrap();
    let bytes = import(
        "g.safetensors",
        small_refmod(Some(&small_meta("g", "")), [1, 2, 4], "F16", 1),
    )
    .bytes;
    let sha = publish_fixture(data.path(), "refmod_g", &bytes);
    let loaded = load_catalogued_refmod_artifact(
        engine.as_ref(),
        data.path(),
        "refmod_g",
        "“Good” (refmod_g)",
        Some(&sha),
    )
    .unwrap();
    assert_eq!(loaded.bytes, bytes);
    let refuse = |id: &str, label: &str, expected: Option<&str>| {
        load_catalogued_refmod_artifact(engine.as_ref(), data.path(), id, label, expected)
            .unwrap_err()
    };
    let missing = refuse("refmod_gone", "“Gone” (refmod_gone)", Some(&sha));
    assert_eq!(missing.code(), "refmod_missing");
    assert!(missing.to_string().contains("“Gone”"), "{missing}");
    assert!(
        !missing
            .to_string()
            .contains(&*data.path().to_string_lossy()),
        "{missing}"
    );
    let stale = refuse("refmod_g", "'refmod_g'", Some(&"0".repeat(64)));
    assert_eq!(stale.code(), "refmod_stale");
    assert!(stale.to_string().contains("changed on disk"));
    let junk_sha = publish_fixture(data.path(), "refmod_j", b"junk");
    let invalid = refuse("refmod_j", "'refmod_j'", Some(&junk_sha));
    assert_eq!(invalid.code(), "refmod_invalid");
    assert!(invalid.to_string().contains("failed validation"));
    // The label helper names a catalog entry the way every refusal does.
    assert_eq!(
        crate::refmod::refmod_entry_label(&json!({"name": "Ada"}), "refmod_a"),
        "“Ada” (refmod_a)"
    );
    assert_eq!(
        crate::refmod::refmod_entry_label(&json!({}), "refmod_a"),
        "'refmod_a'"
    );
}

#[test]
fn global_and_project_libraries_share_the_artifact_layout() {
    let config = std::path::Path::new("/cfg");
    let project = std::path::Path::new("/projects/p1");
    assert_eq!(
        crate::refmod::refmod_global_manifest_path(config),
        config.join("manifests").join("user.refmods.jsonc")
    );
    assert_eq!(
        crate::refmod::refmod_project_manifest_path(project),
        project.join("refmods").join("manifest.jsonc")
    );
    assert_eq!(
        refmod_artifact_path(project, "refmod_a").unwrap(),
        project.join("refmods/refmod_a/refmod_a.safetensors")
    );
    use crate::refmod::RefModScope;
    assert_eq!(RefModScope::parse(None).unwrap(), RefModScope::Global);
    assert_eq!(
        RefModScope::parse(Some("global")).unwrap(),
        RefModScope::Global
    );
    assert_eq!(
        RefModScope::parse(Some("project")).unwrap(),
        RefModScope::Project
    );
    assert!(RefModScope::parse(Some("team"))
        .unwrap_err()
        .message
        .contains("global or project"));
}

/// The local `full`/`pooled` alias table must stay identical to the engine reader's
/// normalization: for every spelling, the inspector's (mode, alias) agree with what
/// `RefModArtifact` reads back.
#[test]
fn the_mode_alias_mirror_matches_the_engine_reader() {
    for written in ["full", "pooled", "encode", "training", "something_else"] {
        let mut meta = small_meta("m", "");
        meta["mode"] = json!(written);
        let bytes = small_refmod(Some(&meta), [1, 2, 4], "F16", 2);
        let engine = gen_core::refmod::RefModArtifact::read_safetensors_bytes(&bytes, None, "m")
            .unwrap()
            .meta
            .mode;
        let inspection = inspect_refmod_artifact(&bytes).unwrap();
        assert_eq!(inspection.mode, engine, "{written}");
        assert_eq!(
            inspection.mode_alias.as_deref(),
            (engine != written).then_some(written),
            "{written}"
        );
    }
}

#[test]
fn a_header_length_past_the_end_of_the_file_is_named_precisely() {
    let mut bytes = (1_000_000u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    let refused = refusal("x.safetensors", bytes);
    assert_eq!(refused.code, "not_safetensors");
    assert!(
        refused.message.contains(
            "its first 8 bytes declare a 1000000-byte header in a 10-byte file); it is corrupt"
        ),
        "{}",
        refused.message
    );
    assert!(!refused.message.contains("  "), "{}", refused.message);
}

#[test]
fn a_relink_to_the_original_file_keeps_the_entrys_provenance() {
    let source = small_refmod(Some(&small_meta("r", "red coat")), [1, 2, 4], "F16", 5);
    let prepared = import("r.safetensors", source.clone());
    let entry = json!({
        "id": "refmod_r", "name": "r",
        "artifactSha256": "f".repeat(64),
        "latentSha256": prepared.latent_sha256,
        "provenance": {"jobId": "job_1", "recipe": {"mode": "encode"}, "source_fingerprints": ["a".repeat(64)]},
    });
    let relinked = prepare_refmod_relink(
        &entry,
        &RefModImportSource::new("r.safetensors", source),
        NOW,
    )
    .unwrap();
    let provenance = header_meta(&relinked.bytes)["sceneworks"].clone();
    assert_eq!(provenance["jobId"], "job_1");
    assert_eq!(provenance["source_fingerprints"], json!(["a".repeat(64)]));
    assert_eq!(provenance["imports"][0]["sourceFileName"], "r.safetensors");
    assert_eq!(relinked.inspection.description, "red coat");
    let fields = crate::refmod::refmod_catalog_metadata(&relinked.inspection);
    assert_eq!(fields["description"], "red coat");
    assert_eq!(fields["conceptType"], "identity");
    assert_eq!(fields["latent"], json!({"t": 1, "h": 2, "w": 4}));
    assert_eq!(fields["modeAlias"], Value::Null);
}

#[test]
fn downloaded_imports_record_their_origin_and_are_reinspected_from_disk() {
    let mut origin = serde_json::Map::new();
    origin.insert("repo".to_owned(), json!("someone/refmods"));
    origin.insert("file".to_owned(), json!("h3/a.safetensors"));
    let source = RefModImportSource::new(
        "a.safetensors",
        small_refmod(Some(&small_meta("a", "")), [1, 2, 4], "F16", 3),
    )
    .with_origin(Some(origin));
    let prepared = prepare_refmod_import(&source, NOW).unwrap();
    assert_eq!(prepared.import["repo"], "someone/refmods");
    assert_eq!(
        header_meta(&prepared.bytes)["sceneworks"]["imports"][0]["file"],
        "h3/a.safetensors"
    );
    let again = crate::refmod::prepared_from_published(
        prepared.bytes.clone(),
        prepared.import.clone(),
        prepared.embedded,
    )
    .unwrap();
    assert_eq!(again.inspection, prepared.inspection);
    assert_eq!(again.latent_sha256, prepared.latent_sha256);
    assert_eq!(again.source_sha256, prepared.source_sha256);
    assert_eq!(
        crate::refmod::prepared_from_published(b"junk".to_vec(), Value::Null, false)
            .unwrap_err()
            .code,
        "not_safetensors"
    );
}

#[test]
fn the_import_source_shape_rule_names_every_malformed_source() {
    use crate::refmod::{refmod_import_source_shape_error as rule, RefModImportSourceShape as S};
    let ok = [
        S {
            path: true,
            ..S::default()
        },
        S {
            content: true,
            file_name: true,
            sidecar: true,
            name: true,
            ..S::default()
        },
        S {
            repo: true,
            files: Some(2),
            revision: true,
            ..S::default()
        },
        S {
            repo: true,
            files: Some(1),
            name: true,
            ..S::default()
        },
        S {
            source_url: true,
            name: true,
            ..S::default()
        },
    ];
    for shape in ok {
        assert_eq!(rule(shape), None, "{shape:?}");
    }
    for (shape, needle) in [
        (S::default(), "exactly one of"),
        (
            S {
                path: true,
                repo: true,
                files: Some(1),
                ..S::default()
            },
            "exactly one of",
        ),
        (
            S {
                path: true,
                file_name: true,
                ..S::default()
            },
            "a path source",
        ),
        (
            S {
                content: true,
                ..S::default()
            },
            "needs fileName",
        ),
        (
            S {
                content: true,
                file_name: true,
                files: Some(1),
                ..S::default()
            },
            "belong to a repo",
        ),
        (
            S {
                repo: true,
                ..S::default()
            },
            "explicitly",
        ),
        (
            S {
                repo: true,
                files: Some(0),
                ..S::default()
            },
            "explicitly",
        ),
        (
            S {
                repo: true,
                files: Some(2),
                name: true,
                ..S::default()
            },
            "single file",
        ),
        (
            S {
                repo: true,
                files: Some(1),
                sidecar: true,
                ..S::default()
            },
            "a repo source",
        ),
        (
            S {
                source_url: true,
                revision: true,
                ..S::default()
            },
            "a sourceUrl source",
        ),
    ] {
        let message = rule(shape).unwrap_or_else(|| panic!("{shape:?} must be refused"));
        assert!(message.contains(needle), "{shape:?}: {message}");
    }
    use crate::refmod::refmod_repo_file_error as file;
    assert_eq!(file("h3/adele_refmod.safetensors"), None);
    for bad in [
        "",
        "/abs.safetensors",
        "../x.safetensors",
        "a\\b.safetensors",
        "*.safetensors",
        "a//b.safetensors",
        "notes.json",
    ] {
        assert!(file(bad).is_some(), "{bad}");
    }
}

#[cfg(unix)]
#[test]
fn the_digest_cache_notices_a_same_size_same_mtime_replacement() {
    let data = tempfile::tempdir().unwrap();
    let a = import(
        "a.safetensors",
        small_refmod(Some(&small_meta("a", "")), [1, 2, 4], "F16", 1),
    )
    .bytes;
    let b = import(
        "a.safetensors",
        small_refmod(Some(&small_meta("a", "")), [1, 2, 4], "F16", 2),
    )
    .bytes;
    assert_eq!(a.len(), b.len());
    let sha = publish_fixture(data.path(), "refmod_c", &a);
    let entry = json!({"id": "refmod_c", "artifactSha256": sha});
    assert_eq!(
        refmod_artifact_state(data.path(), &entry).status,
        RefModArtifactStatus::Installed
    );
    // Replace the file with same-length bytes and restore its mtime: a new inode (or ctime) still
    // invalidates the cached digest.
    let path = refmod_artifact_path(data.path(), "refmod_c").unwrap();
    let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
    let staged = path.with_extension("tmp");
    std::fs::write(&staged, &b).unwrap();
    std::fs::rename(&staged, &path).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(modified)
        .unwrap();
    assert_eq!(
        std::fs::metadata(&path).unwrap().modified().unwrap(),
        modified
    );
    assert_eq!(
        refmod_artifact_state(data.path(), &entry).status,
        RefModArtifactStatus::Stale
    );
}

/// SW-6062: the engine's oversized-sidecar refusal is classified as an oversized import.
#[test]
fn an_oversized_sidecar_is_an_oversized_import() {
    let refusal = classify_refmod_error(&EngineError::SidecarTooLarge {
        path: "adele.json".to_owned(),
        bytes: 2 << 20,
        max: 1 << 20,
    });
    assert_eq!(refusal.code, "oversized");
}
