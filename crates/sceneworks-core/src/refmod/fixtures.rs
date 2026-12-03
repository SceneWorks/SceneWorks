//! Test fixtures for portable RefMods (SW-6058): real community/upstream headers with synthesized
//! tensors, so import/export are proved against files as they exist in the wild without shipping
//! any weights.
//!
//! The headers in `tests/fixtures/refmod/` were fetched with HTTP Range requests (header bytes only)
//! from the community RefMods `minimaxh3_{aaliyah,acropolis,adele,agusia}_v1_refmod.safetensors`
//! (Hugging Face dataset `malcolmrey/various`, `h3-center/`), upstream's legacy example
//! `mods/vanellope_example.safetensors` (ComfyUI-MiniMaxH3Mod `d0aea342`, `mode: pooled`, no
//! description/concept type), and the RefLoRA bundle `minimaxh3_aaliyah_v1_reflora.safetensors`
//! (its metadata verbatim, trimmed to three of its 600 LoRA tensors plus `ref_0`). Every header is
//! byte-for-byte what the publisher wrote; only tensor payloads are synthesized.

use serde_json::{json, Map, Value};

/// `(file stem, header JSON)` for every real standalone RefMod header in the corpus.
pub const COMMUNITY_REFMOD_HEADERS: [(&str, &str); 5] = [
    (
        "minimaxh3_aaliyah_v1_refmod",
        include_str!("../../tests/fixtures/refmod/minimaxh3_aaliyah_v1_refmod.header.json"),
    ),
    (
        "minimaxh3_acropolis_v1_refmod",
        include_str!("../../tests/fixtures/refmod/minimaxh3_acropolis_v1_refmod.header.json"),
    ),
    (
        "minimaxh3_adele_v1_refmod",
        include_str!("../../tests/fixtures/refmod/minimaxh3_adele_v1_refmod.header.json"),
    ),
    (
        "minimaxh3_agusia_v1_refmod",
        include_str!("../../tests/fixtures/refmod/minimaxh3_agusia_v1_refmod.header.json"),
    ),
    (
        "vanellope_example",
        include_str!("../../tests/fixtures/refmod/vanellope_example.header.json"),
    ),
];

/// The RefLoRA bundle header (metadata verbatim, tensors trimmed).
pub const REFLORA_BUNDLE_HEADER: &str =
    include_str!("../../tests/fixtures/refmod/minimaxh3_aaliyah_v1_reflora.trimmed.header.json");

/// A deterministic finite value for element `index`, exactly representable in F16 and BF16.
pub fn fixture_value(index: usize, salt: u32) -> f32 {
    let step = (index as u64)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(salt as u64)
        % 257;
    (step as f32 - 128.0) / 64.0
}

fn encode(dtype: &str, value: f32, out: &mut Vec<u8>) {
    match dtype {
        "F16" => out.extend_from_slice(&gen_core::numeric::f16_bits(value).to_le_bytes()),
        "BF16" => out.extend_from_slice(&gen_core::numeric::bf16_bits(value).to_le_bytes()),
        "F32" => out.extend_from_slice(&value.to_le_bytes()),
        "F64" => out.extend_from_slice(&f64::from(value).to_le_bytes()),
        "I32" => out.extend_from_slice(&(value as i32).to_le_bytes()),
        other => panic!("fixture dtype {other} is not synthesized"),
    }
}

/// A complete safetensors file for `header`: every tensor's payload synthesized in its declared
/// dtype and shape (offsets recomputed contiguously in the header's offset order), the
/// `__metadata__` kept verbatim. `salt` varies the values between otherwise identical fixtures.
pub fn synthesize_safetensors(header: &Value, salt: u32) -> Vec<u8> {
    let object = header
        .as_object()
        .expect("a safetensors header is an object");
    let mut tensors: Vec<(&String, &Value)> = object
        .iter()
        .filter(|(name, _)| name.as_str() != "__metadata__")
        .collect();
    tensors.sort_by_key(|(_, info)| {
        info.pointer("/data_offsets/0")
            .and_then(Value::as_u64)
            .unwrap_or(0)
    });
    let mut out_header = Map::new();
    if let Some(metadata) = object.get("__metadata__") {
        out_header.insert("__metadata__".to_owned(), metadata.clone());
    }
    let mut payload = Vec::new();
    for (name, info) in tensors {
        let dtype = info["dtype"].as_str().expect("dtype");
        let shape: Vec<usize> = info["shape"]
            .as_array()
            .expect("shape")
            .iter()
            .map(|axis| axis.as_u64().expect("axis") as usize)
            .collect();
        let elements = shape.iter().product::<usize>();
        let start = payload.len();
        for index in 0..elements {
            encode(dtype, fixture_value(index, salt), &mut payload);
        }
        out_header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let mut header_bytes = serde_json::to_vec(&Value::Object(out_header)).expect("header json");
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}

/// A community RefMod by stem, synthesized from its real header.
pub fn community_refmod(stem: &str) -> Vec<u8> {
    let (_, header) = COMMUNITY_REFMOD_HEADERS
        .iter()
        .find(|(name, _)| *name == stem)
        .unwrap_or_else(|| panic!("no community header {stem}"));
    synthesize_safetensors(&serde_json::from_str(header).expect("header json"), 0)
}

/// The RefLoRA bundle, synthesized from its (trimmed) real header.
pub fn reflora_bundle() -> Vec<u8> {
    synthesize_safetensors(
        &serde_json::from_str(REFLORA_BUNDLE_HEADER).expect("header json"),
        0,
    )
}

/// A small RefMod: one `latent` `[1, 24, t, h, w]` in `dtype` with `refmod_meta` (`None`: no
/// metadata in the header, as a legacy sidecar file has).
pub fn small_refmod(
    meta: Option<&Value>,
    [t, h, w]: [usize; 3],
    dtype: &str,
    salt: u32,
) -> Vec<u8> {
    let mut header = Map::new();
    if let Some(meta) = meta {
        header.insert(
            "__metadata__".to_owned(),
            json!({ "refmod_meta": meta.to_string() }),
        );
    }
    header.insert(
        "latent".to_owned(),
        json!({"dtype": dtype, "shape": [1, 24, t, h, w], "data_offsets": [0, 0]}),
    );
    synthesize_safetensors(&Value::Object(header), salt)
}

/// A valid image RefMod's `refmod_meta` (format v2, every upstream key).
pub fn small_meta(name: &str, description: &str) -> Value {
    json!({
        "name": name, "kind": "image", "latent_h": 2, "latent_w": 4, "latent_t": 1,
        "mode": "encode", "source": "image", "source_shape": "1x2x4", "pool": "full-res 64x32px",
        "optimize_steps": 0, "tags": ["1 img, 0 vid"], "description": description,
        "concept_type": "identity", "_format_version": 2,
    })
}
