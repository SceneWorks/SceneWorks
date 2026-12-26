//! Portable MOSS product policy. Native artifacts, device and source selection stay in core.
use crate::contracts::JsonObject;
use gen_core_moss_image_policy::{
    MossDmdPrecision, MossImageAcceleration, MossImageOptions, MossImageResolved, MossImageVariant,
    MossPolicyRequest,
};
use serde_json::{json, Value};
#[derive(Clone, Debug)]
pub struct MossRequest {
    pub prompt: String,
    pub prompt_batch: Vec<String>,
    pub policy: MossPolicyRequest,
}
impl std::ops::Deref for MossRequest {
    type Target = MossPolicyRequest;
    fn deref(&self) -> &Self::Target {
        &self.policy
    }
}
impl std::ops::DerefMut for MossRequest {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.policy
    }
}
fn variant_for_model(model: &str) -> Option<MossImageVariant> {
    match model {
        "moss_image_base" => Some(MossImageVariant::Base),
        "moss_image_sft" => Some(MossImageVariant::Sft),
        _ => None,
    }
}
pub const OPTIONS_KEY: &str = "mossImage";
pub const EDIT_OPTIONS_KEY: &str = "mossImageEdit";
pub const EDIT_REPORT_KEY: &str = "mossImageEditExecutionReport";
pub const EDIT_PURPOSE: &str = "moss_image_edit";
/// Edit controls as a request carries them. An omitted edge follows the output size.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AuthoredEditOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_max_edge: Option<u32>,
    pub use_kv_cache: bool,
}
impl Default for AuthoredEditOptions {
    fn default() -> Self {
        Self {
            reference_max_edge: None,
            use_kv_cache: true,
        }
    }
}
impl AuthoredEditOptions {
    /// References sit centred on the output at their own size, so one smaller than the output covers
    /// only its middle and the model invents the rest (SW-7693). Unset, the edge is the output's.
    pub fn resolve(self, width: u32, height: u32) -> EditOptions {
        EditOptions {
            reference_max_edge: self
                .reference_max_edge
                .unwrap_or_else(|| width.max(height).clamp(16, 4096)),
            use_kv_cache: self.use_kv_cache,
        }
    }
}
/// Edit controls as a render runs and records them.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct EditOptions {
    pub reference_max_edge: u32,
    pub use_kv_cache: bool,
}
impl Default for EditOptions {
    fn default() -> Self {
        Self {
            reference_max_edge: 512,
            use_kv_cache: true,
        }
    }
}
/// Shared discovery contract; runtime validation remains `edit_options`.
pub fn edit_options_schema() -> Value {
    json!({
        "type": "object", "additionalProperties": false,
        "properties": {
            "reference_max_edge": {"type": "integer", "minimum": 16, "maximum": 4096, "description": "Omitted, it is the longer side of the output."},
            "use_kv_cache": {"type": "boolean", "default": true}
        }
    })
}
pub fn edit_options(advanced: &JsonObject) -> Result<AuthoredEditOptions, String> {
    let options: AuthoredEditOptions = advanced.get(EDIT_OPTIONS_KEY).map_or_else(
        || Ok(AuthoredEditOptions::default()),
        |v| serde_json::from_value(v.clone()).map_err(|e| format!("advanced.mossImageEdit: {e}")),
    )?;
    if options
        .reference_max_edge
        .is_some_and(|edge| !(16..=4096).contains(&edge))
    {
        return Err("MOSS edit reference_max_edge must be in 16..=4096".into());
    }
    Ok(options)
}
/// The ordered plural carrier is authoritative. Aliases may only repeat its first element.
/// Never trim, deduplicate, or truncate semantic reference slots.
pub fn edit_reference_ids(payload: &JsonObject) -> Result<Vec<String>, String> {
    let ids = edit_reference_slots(payload)?;
    if !(1..=4).contains(&ids.len()) {
        return Err("MOSS edit requires one to four ordered reference slots".into());
    }
    Ok(ids)
}
/// Resolve carriers without applying an execution-cardinality policy. Sharing describes slots;
/// enqueue still applies the runtime's current bound through `edit_reference_ids`.
pub fn edit_reference_slots(payload: &JsonObject) -> Result<Vec<String>, String> {
    let mut ids = match payload.get("referenceAssetIds") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(values)) => values
            .iter()
            .map(|v| {
                v.as_str()
                    .filter(|s| !s.is_empty() && s.trim() == *s)
                    .map(str::to_owned)
                    .ok_or_else(|| {
                        "referenceAssetIds must contain nonempty exact asset ids".to_owned()
                    })
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err("referenceAssetIds must be an array".into()),
    };
    for key in ["referenceAssetId", "sourceAssetId"] {
        if let Some(value) = payload.get(key).filter(|v| !v.is_null()) {
            let id = value
                .as_str()
                .filter(|s| !s.is_empty() && s.trim() == *s)
                .ok_or_else(|| format!("{key} must be a nonempty exact asset id"))?;
            if ids.is_empty() {
                ids.push(id.to_owned());
            } else if ids[0] != id {
                return Err(format!("{key} conflicts with the ordered MOSS references"));
            }
        }
    }
    Ok(ids)
}
pub fn is_edit(payload: &JsonObject) -> bool {
    payload.get("mode").and_then(Value::as_str) == Some("edit_image")
}
/// Every optional package a request runs on. An edit loads the edit adapter beside whatever
/// acceleration package it selects (the 4-step, 8-step or DMD2 LoRA stacks under the adapter).
pub fn request_purposes(payload: &JsonObject, options: &MossImageOptions) -> Vec<&'static str> {
    is_edit(payload)
        .then_some(EDIT_PURPOSE)
        .into_iter()
        .chain(purpose(options))
        .collect()
}
pub const REPORT_KEY: &str = "mossImageExecutionReport";
/// `advanced.mossImage.prompt_enhancer`: the in-job enhancer's knobs and recorded captions.
pub const PROMPT_ENHANCER_KEY: &str = "prompt_enhancer";
/// The optional download that gives MOSS's text encoder its language-model head.
pub const PROMPT_ENHANCER_COMPONENT: &str = "moss-prompt-enhancer-head";
pub const PROMPT_ENHANCER_PURPOSE: &str = "moss_prompt_enhancer";
pub fn is_moss(model: &str) -> bool {
    variant_for_model(model).is_some()
}
/// Product editing availability for the actual enqueue lane, independent of ordinary/DMD support.
pub fn edit_backend_eligible(model: &str, backend: &str) -> bool {
    is_moss(model) && matches!(backend, "mlx" | "candle")
}

const MODES: [MossImageAcceleration; 8] = [
    MossImageAcceleration::Off,
    MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
    MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
    MossImageAcceleration::Turbo4Bf16,
    MossImageAcceleration::Turbo4Fp32,
    MossImageAcceleration::Turbo8Bf16,
    MossImageAcceleration::Turbo8Fp32,
    MossImageAcceleration::Dmd2Bf16,
];

/// Whether what a component purpose belongs to runs on an imported transformer. The FP32 modes
/// replace it or expand its weights; the prompt enhancer never touches it.
pub fn purpose_runs_on_import(name: &str) -> bool {
    name == PROMPT_ENHANCER_PURPOSE
        || MODES
            .into_iter()
            .any(|mode| !mode.is_full_fp32() && mode_purpose(mode) == Some(name))
}

/// Discovery metadata only. Request validation always uses the native strict serde + resolver.
pub fn options_schema() -> Value {
    let modes = MODES
        .into_iter()
        .map(|acceleration| {
            serde_json::to_value(MossImageOptions {
                acceleration,
                ..Default::default()
            })
            .expect("options serialize")["acceleration"]
                .clone()
        })
        .collect::<Vec<_>>();
    let layers = json!({"type":"array","items":{"type":"integer","minimum":0,"maximum":41}});
    json!({"type":"object","additionalProperties":false,"properties":{
        "acceleration":{"type":"string","enum":modes,"default":"off"},
        "max_sequence_length":{"type":"integer","minimum":1,"maximum":4096,"default":4096},
        "uncond_skip_layers":{"anyOf":[{"type":"null"},layers.clone()]},
        "uncond_skip_start":{"anyOf":[{"type":"null"},{"type":"number","minimum":0,"maximum":1}]},
        "uncond_skip_stop":{"anyOf":[{"type":"null"},{"type":"number","minimum":0,"maximum":1}]},
        "training_shift":{"anyOf":[{"type":"null"},{"type":"number","exclusiveMinimum":0}]},
        "slg":{"anyOf":[{"type":"null"},{"type":"object","additionalProperties":false,"required":["layers","scale","start","stop"],"properties":{"layers":layers.clone(),"scale":{"type":"number","minimum":0},"start":{"type":"number","minimum":0,"maximum":1},"stop":{"type":"number","minimum":0,"maximum":1}}}]},
        "prompt_enhancer":{"type":"object","additionalProperties":false,"properties":{
            "captions":{"type":"array","items":{"type":"string","minLength":1}},
            "system_prompt":{"type":"string","default":gen_core_moss_image_policy::MOSS_PROMPT_ENHANCER_SYSTEM_PROMPT},
            "sampling":{"type":"boolean","default":true},
            "top_k":{"type":"integer","minimum":0,"default":gen_core_moss_image_policy::MOSS_PROMPT_ENHANCER_TOP_K},
            "top_p":{"type":"number","minimum":0,"maximum":1,"default":0.95},
            "min_p":{"type":"number","minimum":0,"maximum":1,"default":0.05},
            "repetition_penalty":{"type":"number","exclusiveMinimum":0,"default":1.0},
            "presence_penalty":{"type":"number","default":0.0},
            "seed":{"type":"integer","minimum":0},
            "thinking":{"type":"boolean","default":false}
        }},
        "pag":{"anyOf":[{"type":"null"},{"type":"object","additionalProperties":false,"required":["scale"],"properties":{"scale":{"type":"number","minimum":0,"maximum":15},"layers":{"anyOf":[{"type":"null"},layers]},"start":{"anyOf":[{"type":"null"},{"type":"number","minimum":0,"maximum":1}]},"stop":{"anyOf":[{"type":"null"},{"type":"number","minimum":0,"maximum":1}]},"adaptive_scale":{"anyOf":[{"type":"null"},{"type":"number","minimum":0}]}}}]}
    }})
}
pub fn options(advanced: &JsonObject) -> Result<MossImageOptions, String> {
    match advanced.get(OPTIONS_KEY) {
        None => Ok(MossImageOptions::default()),
        Some(value) => {
            serde_json::from_value(value.clone()).map_err(|e| format!("advanced.mossImage: {e}"))
        }
    }
}
pub fn purpose(options: &MossImageOptions) -> Option<&'static str> {
    mode_purpose(options.acceleration)
}
fn mode_purpose(mode: MossImageAcceleration) -> Option<&'static str> {
    match mode {
        MossImageAcceleration::Off => None,
        MossImageAcceleration::Turbo4Bf16 => Some("moss_turbo4_bf16"),
        MossImageAcceleration::Turbo4Fp32 => Some("moss_turbo4_fp32"),
        MossImageAcceleration::Turbo8Bf16 => Some("moss_turbo8_bf16"),
        MossImageAcceleration::Turbo8Fp32 => Some("moss_turbo8_fp32"),
        MossImageAcceleration::Dmd2Bf16 => Some("moss_dmd2_bf16"),
        MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16) => {
            Some("moss_dmd_unmerged_bf16")
        }
        MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32) => Some("moss_dmd_full_fp32"),
    }
}
fn number(advanced: &JsonObject, key: &str) -> Result<Option<f32>, String> {
    advanced
        .get(key)
        .map(|v| {
            v.as_f64()
                .filter(|n| n.is_finite() && (*n as f32).is_finite())
                .map(|n| n as f32)
                .ok_or_else(|| format!("advanced.{key} must be a finite number"))
        })
        .transpose()
}
fn integer(object: &JsonObject, key: &str, fallback: u32) -> Result<u32, String> {
    object.get(key).map_or(Ok(fallback), |v| {
        v.as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("{key} must be an unsigned integer"))
    })
}
fn text(advanced: &JsonObject, key: &str) -> Result<Option<String>, String> {
    advanced
        .get(key)
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("advanced.{key} must be a string"))
        })
        .transpose()
}
fn meaningful(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Bool(v) => *v,
        _ => true,
    }
}
/// Validate the FINAL post-preset / post-merge payload. Omitted acceleration is always OFF.
/// This also returns the exact native request fields used by worker planning; no copied defaults.
pub fn native_request(
    payload: &JsonObject,
    entry: &JsonObject,
) -> Result<Option<MossRequest>, String> {
    let advanced_inputs = crate::moss_advanced::options(payload)?;
    let model = payload.get("model").and_then(Value::as_str).unwrap_or("");
    let advanced = payload
        .get("advanced")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let policy_model = entry
        .get("policyModel")
        .and_then(Value::as_str)
        .unwrap_or(model);
    let Some(variant) = variant_for_model(policy_model) else {
        return if advanced.contains_key(OPTIONS_KEY) || advanced.contains_key(EDIT_OPTIONS_KEY) {
            Err("advanced.mossImage is only supported by MOSS-Image Base/SFT".into())
        } else {
            Ok(None)
        };
    };
    if payload.get("advanced").is_some_and(|v| !v.is_object()) {
        return Err("advanced must be an object".into());
    }
    let edit = is_edit(payload);
    if payload
        .get("mode")
        .and_then(Value::as_str)
        .is_some_and(|s| s != "text_to_image" && s != "edit_image")
    {
        return Err("MOSS-Image supports text_to_image or explicit edit_image".into());
    }
    if edit {
        edit_reference_ids(payload)?;
        edit_options(&advanced)?;
    } else if advanced.contains_key(EDIT_OPTIONS_KEY) {
        return Err("advanced.mossImageEdit requires edit_image".into());
    }
    // The in-job enhancer rewrites text-to-image prompts; its knobs mean nothing without it.
    let enhance = advanced.get("enhancePrompt") == Some(&Value::Bool(true));
    if enhance && edit {
        return Err("MOSS-Image prompt enhancement runs on text_to_image, not edit_image".into());
    }
    if !enhance
        && advanced
            .get(OPTIONS_KEY)
            .and_then(Value::as_object)
            .is_some_and(|options| options.contains_key(PROMPT_ENHANCER_KEY))
    {
        return Err(format!(
            "advanced.mossImage.{PROMPT_ENHANCER_KEY} requires advanced.enhancePrompt=true"
        ));
    }
    for key in [
        "sourceAssetId",
        "referenceAssetId",
        "referenceAssetIds",
        "maskAssetId",
        "characterId",
        "characterLookId",
    ] {
        if edit && ["sourceAssetId", "referenceAssetId", "referenceAssetIds"].contains(&key) {
            continue;
        }
        if payload.get(key).is_some_and(meaningful) {
            return Err(format!(
                "MOSS-Image does not support {key}; remove the conditioning/adapter"
            ));
        }
    }
    if advanced.contains_key("flashAttn") {
        return Err("MOSS-Image does not support advanced.flashAttn".into());
    }
    // Edits run the exact rounded attention on every backend; a lossy request would be ignored there.
    if edit
        && advanced
            .get(crate::lossy_attention::LOSSY_ATTENTION_KEY)
            .is_some_and(|value| !value.is_null())
    {
        return Err("MOSS-Image editing does not support advanced.lossyAttention".into());
    }
    for key in [
        "poses",
        "controlImage",
        "controlMode",
        "controlWeights",
        "controlScale",
        "controlnetScale",
        "ipAdapterScale",
        "viewAngle",
        "strength",
        "trueCfgScale",
        "cfgInterval",
        "phases",
        "captionOverflow",
        "textEncoderModel",
        "transparentBackground",
        "usePid",
        "decoder",
        "mlxQuantize",
        "guidanceEta",
        "guidanceMomentum",
        "guidanceNormThreshold",
    ] {
        if advanced.get(key).is_some_and(meaningful) {
            return Err(format!("MOSS-Image does not support advanced.{key}"));
        }
    }
    if payload
        .get("hiresFix")
        .and_then(|v| v.get("enabled"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        return Err("MOSS-Image does not support hiresFix".into());
    }
    let defaults = entry.get("defaults").and_then(Value::as_object);
    let (dw, dh) = if edit {
        (512, 512)
    } else {
        crate::image_request::default_resolution(entry).unwrap_or((1024, 1024))
    };
    let opts = options(&advanced)?;
    if policy_model != model && opts.acceleration.is_full_fp32() {
        return Err("An imported MOSS-Image checkpoint cannot run an FP32 acceleration mode: it would replace or expand the imported weights. Use turbo8_bf16, dmd2_bf16 or unmerged_bf16, or turbo4_bf16 on an SFT import".into());
    }
    let pag = if let Some(raw) = advanced.get(crate::pag::PAG_KEY).filter(|v| !v.is_null()) {
        let cap = crate::pag::capability_from_entry(entry)
            .map_err(|e| e.detail)?
            .unwrap_or_else(gen_core_moss_image_policy::moss_image_pag_capability);
        let (cfg, _) =
            crate::pag::validate_pag_value_with_capability(raw, &cap).map_err(|e| e.detail)?;
        Some(cfg)
    } else {
        None
    };
    let mut request = MossRequest {
        prompt: payload
            .get("prompt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        prompt_batch: Vec::new(),
        policy: MossPolicyRequest {
            width: integer(payload, "width", dw)?,
            height: integer(payload, "height", dh)?,
            count: integer(
                payload,
                "count",
                defaults
                    .and_then(|v| v.get("count"))
                    .and_then(Value::as_u64)
                    .unwrap_or(1) as u32,
            )?,
            moss_image: Some(opts),
            pag,
            negative_prompt: payload
                .get("negativePrompt")
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or("negativePrompt must be a string")
                })
                .transpose()?,
            guidance: number(&advanced, "guidanceScale")?,
            sampler: text(&advanced, "sampler")?,
            scheduler: text(&advanced, "scheduler")?,
            scheduler_shift: number(&advanced, "schedulerShift")?,
            guidance_method: text(&advanced, "guidanceMethod")?,
            ..Default::default()
        },
    };
    if advanced.contains_key("steps") {
        request.steps = Some(integer(&advanced, "steps", 50)?);
    }
    if let Some(prompts) = payload.get("prompts") {
        request.prompt_batch = serde_json::from_value::<Vec<String>>(prompts.clone())
            .map_err(|_| "prompts must be a string array")?;
        if !request.prompt_batch.is_empty() {
            if request.prompt != request.prompt_batch[0] {
                return Err("prompt must equal prompts[0]".into());
            }
            request.prompt.clear();
        }
    }
    if advanced_inputs
        .as_ref()
        .is_some_and(|a| a.negative_prompts.is_some())
    {
        request.negative_prompt = None;
    }
    let expanded = request
        .count
        .checked_mul(
            request
                .prompt_batch
                .len()
                .max(crate::moss_advanced::batch_hint(payload))
                .max(1) as u32,
        )
        .ok_or("image count overflow")?;
    if expanded == 0 || expanded > 8 {
        return Err("MOSS-Image prompts × count must be in 1..=8".into());
    }
    if let Some(error) = crate::image_limits::image_dimension_error(
        model,
        request.width,
        request.height,
        entry,
        16,
        4096,
    ) {
        return Err(error);
    }
    if edit {
        request.policy = gen_core_moss_image_policy::apply_edit_defaults(&request.policy)
            .map_err(|e| e.to_string())?;
    }
    let resolved =
        MossImageResolved::resolve(variant, &request.policy).map_err(|e| e.to_string())?;
    if edit {
        request
            .moss_image
            .as_mut()
            .expect("MOSS options")
            .training_shift = Some(resolved.training_shift);
    }
    Ok(Some(request))
}

/// Materialize only controls accepted by this exact MOSS route; DMD forbids ordinary-only fields.
pub fn materialize(
    authored: &JsonObject,
    entry: &JsonObject,
    effective: &mut JsonObject,
) -> Result<(), String> {
    crate::moss_advanced::normalize_carrier(effective)?;
    let Some(request) = native_request(authored, entry)? else {
        return Ok(());
    };
    let model = authored
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let policy_model = entry
        .get("policyModel")
        .and_then(Value::as_str)
        .unwrap_or(model);
    let variant = variant_for_model(policy_model).expect("MOSS request");
    let resolved =
        MossImageResolved::resolve(variant, &request.policy).map_err(|error| error.to_string())?;
    for (key, value) in [
        ("width", request.width),
        ("height", request.height),
        ("count", request.count),
    ] {
        effective.insert(key.into(), json!(value));
    }
    let advanced = effective
        .entry("advanced")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .expect("validated advanced");
    advanced.insert("steps".into(), json!(resolved.steps));
    advanced.insert("guidanceScale".into(), json!(resolved.guidance));
    let mut options = request.moss_image.clone().expect("MOSS options");
    // Every mode but DMD's fixed step codes samples the flow schedule, so its shift, training shift
    // and skipped layers are recorded as resolved (the 4-step, 8-step and DMD2 LoRAs included).
    if !matches!(resolved.acceleration, MossImageAcceleration::Dmd(_)) {
        options.training_shift = Some(resolved.training_shift);
        options.uncond_skip_layers = Some(resolved.uncond_skip_layers);
        advanced.insert("schedulerShift".into(), json!(resolved.shift));
    }
    advanced.insert(
        OPTIONS_KEY.into(),
        serde_json::to_value(options).expect("MOSS options"),
    );
    if is_edit(authored) {
        advanced.insert(
            EDIT_OPTIONS_KEY.into(),
            serde_json::to_value(edit_options(advanced)?.resolve(request.width, request.height))
                .expect("MOSS edit options"),
        );
    }
    Ok(())
}

#[cfg(test)]
mod imported_policy_tests {
    use super::*;
    /// SW-7693: an omitted reference edge follows the output; a chosen one is kept.
    #[test]
    fn omitted_reference_edge_follows_the_output() {
        let resolve = |advanced: Value, width, height| {
            edit_options(advanced.as_object().unwrap())
                .unwrap()
                .resolve(width, height)
                .reference_max_edge
        };
        for omitted in [json!({}), json!({"mossImageEdit":{"use_kv_cache":false}})] {
            assert_eq!(resolve(omitted.clone(), 512, 512), 512);
            assert_eq!(resolve(omitted.clone(), 1024, 1536), 1536);
            assert_eq!(resolve(omitted, 2048, 1152), 2048);
        }
        let chosen = json!({"mossImageEdit":{"reference_max_edge":512}});
        assert_eq!(resolve(chosen, 2048, 2048), 512);
        let mut effective = json!({"model":"moss_image_sft","mode":"edit_image","prompt":"p",
            "referenceAssetIds":["a"],"width":1024,"height":768});
        let authored = effective.as_object().unwrap().clone();
        materialize(
            &authored,
            &JsonObject::new(),
            effective.as_object_mut().unwrap(),
        )
        .unwrap();
        assert_eq!(
            effective["advanced"]["mossImageEdit"],
            json!({"reference_max_edge":1024,"use_kv_cache":true})
        );
    }
    /// Image Studio shows the engine's default enhancer system prompt for editing, so its copy
    /// must be the engine constant byte for byte.
    #[test]
    fn studio_enhancer_system_prompt_is_the_engine_default() {
        let text = include_str!("../../../apps/web/src/mossPromptEnhancerText.js");
        let web = include_str!("../../../apps/web/src/mossPromptEnhancer.js");
        let literal =
            serde_json::to_string(gen_core_moss_image_policy::MOSS_PROMPT_ENHANCER_SYSTEM_PROMPT)
                .unwrap();
        assert!(
            text.contains(&format!("MOSS_ENHANCER_SYSTEM_PROMPT = {literal};")),
            "apps/web/src/mossPromptEnhancerText.js must carry the engine's enhancer system prompt"
        );
        use gen_core_moss_image_policy as policy;
        let schema = options_schema();
        let knobs = &schema["properties"]["prompt_enhancer"]["properties"];
        for (key, value) in [
            (
                "temperature",
                policy::MOSS_PROMPT_ENHANCER_TEMPERATURE.to_string(),
            ),
            (
                "max_tokens",
                policy::MOSS_PROMPT_ENHANCER_MAX_TOKENS.to_string(),
            ),
            ("top_k", policy::MOSS_PROMPT_ENHANCER_TOP_K.to_string()),
            ("top_p", policy::MOSS_PROMPT_ENHANCER_TOP_P.to_string()),
            ("min_p", policy::MOSS_PROMPT_ENHANCER_MIN_P.to_string()),
        ] {
            if let Some(default) = knobs[key].get("default") {
                assert_eq!(default.to_string(), value, "schema default for {key}");
            }
            assert!(
                web.contains(&format!("  {key}: {value},")),
                "the Studio's {key} default must be the engine's {value}"
            );
        }
    }
    /// The whole request check, as enqueue and the Studio run it, for an import by its own id.
    #[test]
    fn an_enhanced_request_for_an_import_validates_end_to_end() {
        let specs: Value = serde_json::from_str(include_str!(
            "../../../config/manifests/registry/specs.json"
        ))
        .unwrap();
        for base in ["moss_image_base", "moss_image_sft"] {
            let mut entry = specs[base]["product"].as_object().unwrap().clone();
            entry.insert("id".into(), json!("serenity"));
            entry.insert("family".into(), json!("moss-image"));
            entry.insert("policyModel".into(), json!(base));
            let check = |mode: &str, tokens: u64| {
                let payload = json!({"projectId":"p","model":"serenity","mode":mode,
                    "prompt":"a cat","advanced":{
                    "enhancePrompt":true,"enhanceTemperature":0.9,"enhanceMaxTokens":tokens,
                    "mossImage":{"prompt_enhancer":{"top_k":10}}}});
                crate::request_validation::validate("image", payload.as_object().unwrap(), &entry)
            };
            check("text_to_image", 32_768).unwrap();
            assert!(check("text_to_image", 32_769).is_err());
            assert!(check("edit_image", 4_096).is_err());
        }
    }
    #[test]
    fn prompt_enhancer_knobs_need_enhance_prompt_and_text_to_image() {
        let specs: Value = serde_json::from_str(include_str!(
            "../../../config/manifests/registry/specs.json"
        ))
        .unwrap();
        let mut entry = specs["moss_image_sft"]["product"]
            .as_object()
            .unwrap()
            .clone();
        entry.insert("id".into(), json!("moss_image_sft"));
        let payload = |advanced: Value, mode: &str| {
            json!({"model":"moss_image_sft","mode":mode,"prompt":"a cat","advanced":advanced})
                .as_object()
                .unwrap()
                .clone()
        };
        let knobs = json!({"mossImage":{"prompt_enhancer":{"top_k":10}}});
        let error = native_request(&payload(knobs, "text_to_image"), &entry).unwrap_err();
        assert!(
            error.contains("requires advanced.enhancePrompt=true"),
            "{error}"
        );
        let on = json!({"enhancePrompt":true,"mossImage":{"prompt_enhancer":{"top_k":10,"captions":["a cat on a mat"]}}});
        let request = native_request(&payload(on, "text_to_image"), &entry)
            .expect("enhanced text request")
            .expect("a MOSS request");
        let enhancer = request
            .moss_image
            .clone()
            .and_then(|options| options.prompt_enhancer)
            .expect("enhancer knobs");
        assert_eq!(enhancer.top_k, 10);
        assert_eq!(enhancer.captions, vec!["a cat on a mat".to_owned()]);
        assert_eq!(
            options_schema()["properties"]["prompt_enhancer"]["properties"]["system_prompt"]
                ["default"],
            json!(gen_core_moss_image_policy::MOSS_PROMPT_ENHANCER_SYSTEM_PROMPT)
        );
    }
    #[test]
    fn sft_catalog_sampling_turbo4_and_four_mp_use_native_validation() {
        let specs: Value = serde_json::from_str(include_str!(
            "../../../config/manifests/registry/specs.json"
        ))
        .unwrap();
        let mut entry = specs["moss_image_sft"]["product"]
            .as_object()
            .unwrap()
            .clone();
        entry.insert("id".into(), json!("moss_image_sft"));
        assert!(crate::image_limits::image_dimension_error(
            "moss_image_sft",
            2048,
            2048,
            &entry,
            256,
            2048
        )
        .is_none());
        assert!(crate::image_limits::image_dimension_error(
            "moss_image_sft",
            2560,
            1536,
            &entry,
            256,
            2048
        )
        .is_none());
        assert!(crate::image_limits::image_dimension_error(
            "moss_image_sft",
            4096,
            4096,
            &entry,
            256,
            2048
        )
        .is_some());
        for mode in [
            "off",
            "turbo4_bf16",
            "turbo4_fp32",
            "turbo8_bf16",
            "turbo8_fp32",
            "dmd2_bf16",
        ] {
            for sampler in ["euler", "er_sde", "lcm"] {
                for scheduler in [
                    "moss_training_grid",
                    "simple",
                    "beta",
                    "normal",
                    "sgm_uniform",
                ] {
                    let payload = json!({"model":"moss_image_sft", "prompt":"a sign", "width":2048, "height":2048,
                        "advanced":{"sampler":sampler,"scheduler":scheduler,"mossImage":{"acceleration":mode}}})
                        .as_object().unwrap().clone();
                    let request = native_request(&payload, &entry).unwrap().unwrap();
                    assert_eq!(request.sampler.as_deref(), Some(sampler));
                    assert_eq!(request.scheduler.as_deref(), Some(scheduler));
                }
            }
        }
        let payload = json!({"model":"moss_image_sft", "prompt":"a sign", "advanced":{"mossImage":{"acceleration":"turbo4_fp32"}}}).as_object().unwrap().clone();
        let mut effective = payload.clone();
        materialize(&payload, &entry, &mut effective).unwrap();
        assert_eq!(effective["advanced"]["steps"], 4);
        assert_eq!(effective["advanced"]["guidanceScale"], 1.0);
        assert_eq!(
            purpose(&options(effective["advanced"].as_object().unwrap()).unwrap()),
            Some("moss_turbo4_fp32")
        );
    }
    /// The turbo and DMD2 LoRAs run the flow sampler: their CFG 1 and shift are defaults, never a
    /// lock. A user's CFG, negative prompt, shift, step count, SLG and skipped layers resolve as sent.
    #[test]
    fn flow_accelerations_keep_every_control_adjustable() {
        let specs: Value = serde_json::from_str(include_str!(
            "../../../config/manifests/registry/specs.json"
        ))
        .unwrap();
        for (model, mode) in [
            ("moss_image_sft", "turbo4_bf16"),
            ("moss_image_sft", "turbo8_bf16"),
            ("moss_image_base", "turbo8_bf16"),
            ("moss_image_base", "dmd2_bf16"),
        ] {
            let mut entry = specs[model]["product"].as_object().unwrap().clone();
            entry.insert("id".into(), json!(model));
            let payload = json!({"model":model,"prompt":"a sign","negativePrompt":"blurry",
                "advanced":{"steps":12,"guidanceScale":4.0,"schedulerShift":3.0,
                    "mossImage":{"acceleration":mode,"training_shift":2.0,"uncond_skip_layers":[22],
                        "slg":{"layers":[7,8,9],"scale":2.0,"start":0.01,"stop":0.5}}}})
            .as_object()
            .unwrap()
            .clone();
            let mut effective = payload.clone();
            materialize(&payload, &entry, &mut effective).unwrap();
            let advanced = &effective["advanced"];
            assert_eq!(advanced["steps"], 12, "{model} {mode}");
            assert_eq!(advanced["guidanceScale"], 4.0, "{model} {mode}");
            assert_eq!(advanced["schedulerShift"], 3.0, "{model} {mode}");
            assert_eq!(
                advanced["mossImage"]["training_shift"], 2.0,
                "{model} {mode}"
            );
            assert_eq!(advanced["mossImage"]["uncond_skip_layers"], json!([22]));
            assert_eq!(advanced["mossImage"]["slg"]["stop"], 0.5);
        }
    }
    #[test]
    fn imported_id_reuses_base_validation_and_materialization() {
        let authored = json!({"model":"serenity","prompt":"a pine forest","mode":"text_to_image",
            "width":512,"height":512,"count":1,"advanced":{"mossImage":{"acceleration":"off","max_sequence_length":2048}}})
            .as_object().unwrap().clone();
        let entry = json!({"id":"serenity","policyModel":"moss_image_base","defaults":{"steps":50,"guidanceScale":3,"schedulerShift":5}})
            .as_object().unwrap().clone();
        let native = native_request(&authored, &entry).unwrap().unwrap();
        assert_eq!(
            native
                .policy
                .moss_image
                .as_ref()
                .unwrap()
                .max_sequence_length,
            2048
        );
        let mut effective = authored.clone();
        materialize(&authored, &entry, &mut effective).unwrap();
        assert_eq!(effective["model"], "serenity");
        assert_eq!(effective["advanced"]["steps"], 50);
        let mut invalid = authored;
        invalid["advanced"]["mossImage"]["max_sequence_length"] = json!(0);
        assert!(native_request(&invalid, &entry).is_err());
    }
    /// Serenity's author recommends Euler with the Simple scheduler. Every checkpoint takes it,
    /// with or without a step mode, and Base fine-tunes take both eight-step LoRAs.
    #[test]
    fn a_base_import_takes_samplers_schedulers_and_both_eight_step_loras() {
        let entry = json!({"id":"serenity","policyModel":"moss_image_base"})
            .as_object()
            .unwrap()
            .clone();
        let run = |mode: &str, sampler: &str, scheduler: &str| {
            let payload = json!({"model":"serenity","prompt":"a portrait","width":1024,"height":1024,
                "advanced":{"sampler":sampler,"scheduler":scheduler,"mossImage":{"acceleration":mode}}});
            native_request(payload.as_object().unwrap(), &entry)
        };
        for mode in ["off", "turbo8_bf16", "dmd2_bf16"] {
            for (sampler, scheduler) in [
                ("euler", "simple"),
                ("er_sde", "beta"),
                ("lcm", "moss_training_grid"),
            ] {
                let request = run(mode, sampler, scheduler).unwrap().unwrap();
                assert_eq!(request.sampler.as_deref(), Some(sampler), "{mode}");
                assert_eq!(request.scheduler.as_deref(), Some(scheduler), "{mode}");
            }
        }
        // The four-step LoRA was distilled on SFT, and no FP32 mode runs on an import.
        for mode in ["turbo4_bf16", "turbo8_fp32", "full_fp32"] {
            assert!(run(mode, "euler", "simple").is_err(), "{mode}");
        }
    }
    /// A step mode adds low-rank rows beside the imported weights; an FP32 mode would replace or
    /// expand them. INT8 attention reaches text to image only, since edits run their own attention.
    #[test]
    fn an_sft_import_takes_unmerged_step_modes_and_int8_attention_only_where_they_run() {
        let entry = json!({"id":"sft-int8","policyModel":"moss_image_sft"})
            .as_object()
            .unwrap()
            .clone();
        let run = |mode: &str, advanced: Value| {
            let mut payload = json!({"model":"sft-int8","prompt":"a sign","mode":mode,
                "width":1024,"height":1024,"advanced":advanced});
            if mode == "edit_image" {
                payload["referenceAssetIds"] = json!(["source"]);
            }
            native_request(payload.as_object().unwrap(), &entry)
        };
        for mode in ["unmerged_bf16", "turbo4_bf16", "turbo8_bf16", "dmd2_bf16"] {
            let request = run("text_to_image", json!({"mossImage":{"acceleration":mode}}));
            assert!(request.unwrap().is_some(), "{mode}");
        }
        for mode in ["full_fp32", "turbo4_fp32", "turbo8_fp32"] {
            let error = run("text_to_image", json!({"mossImage":{"acceleration":mode}}))
                .err()
                .unwrap();
            assert!(error.contains("FP32 acceleration"), "{mode}: {error}");
        }
        let lossy = json!({"lossyAttention":{"int8":{}}});
        assert!(run("text_to_image", lossy.clone()).is_ok());
        assert!(run("edit_image", json!({})).is_ok());
        let error = run("edit_image", lossy).err().unwrap();
        assert!(error.contains("advanced.lossyAttention"), "{error}");
    }
}
