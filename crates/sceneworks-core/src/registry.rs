//! Static model registry. Every shipped builtin projects from the validated product manifest,
//! native descriptor export, and evidence store. Host-specific bindings are added by consumers.
use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde_json::{Map, Value};

mod spec;
#[cfg(test)]
pub(crate) use spec::GeneratorRoute;
pub use spec::{supports_hires_fix, ModelSpec, PagSpec, RoutePolicy};
#[allow(dead_code)]
// Build-time parser validates the serialized policy; runtime reads that projection.
mod memory_route_policy;
pub use memory_route_policy::{CalibrationParent, DeclaredMemoryRoute};
mod exceptions;
pub use exceptions::{approved_backend_exceptions, ApprovedBackendException};
mod trainer_routes;
pub(crate) use trainer_routes::{expected_backend_local_trainer_id, native_training_kernels};
#[cfg(test)]
pub(crate) use trainer_routes::{native_trainer_serves, offered_network_types};
#[allow(dead_code)] // Shared with build.rs, where every shipped evidence row is validated.
mod evidence;
#[cfg(test)]
mod policy;
pub mod route_bindings;
pub use evidence::{builtin_memory_evidence, project_builtin_memory_evidence};

static BUILTINS: LazyLock<BTreeMap<String, ModelSpec>> = LazyLock::new(|| {
    serde_json::from_str(include_str!(concat!(
        env!("OUT_DIR"),
        "/model-registry.json"
    )))
    .expect("validated build-time ModelSpec registry")
});
static MEMORY_ROUTE_POLICY: LazyLock<memory_route_policy::MemoryRoutePolicyDocument> =
    LazyLock::new(|| {
        serde_json::from_str(include_str!(concat!(
            env!("OUT_DIR"),
            "/memory-route-policy.json"
        )))
        .expect("validated build-time memory route policy")
    });
static LEGACY_PREVIEW: LazyLock<BTreeMap<String, BTreeMap<String, bool>>> = LazyLock::new(|| {
    serde_json::from_str(include_str!(concat!(
        env!("OUT_DIR"),
        "/legacy-model-preview.json"
    )))
    .expect("validated legacy preview feature export")
});

/// The checked-in projection of inference's `SHARED_ATTENTION_ROUTING` (SW-6132): which lossy
/// attention kernels each candle provider's attention can take. Serialized from the linked table by
/// the candle worker, whose test fails on drift, so this is the same facts rather than a copy.
static SHARED_ATTENTION: LazyLock<sceneworks_options::lossy_attention::SharedAttentionFacts> =
    LazyLock::new(|| {
        serde_json::from_str(include_str!(
            "../../../config/engine-capabilities/attention/shared-attention-routing.candle.json"
        ))
        .expect("checked-in shared attention routing facts")
    });

/// Every candle provider's shared-attention routing (see [`SHARED_ATTENTION`]).
pub fn shared_attention_facts() -> &'static sceneworks_options::lossy_attention::SharedAttentionFacts
{
    &SHARED_ATTENTION
}

pub fn builtin_model_spec(id: &str) -> Option<&'static ModelSpec> {
    BUILTINS.get(id)
}

/// Whether a packed turnkey tier keeps its text encoder in dense BF16. Such a package supplies
/// its transformer quantization through its weights, with no load-time quantization.
pub fn dense_text_encoder_tier(mlx: Option<&Value>) -> bool {
    mlx.and_then(|mlx| mlx.get("denseTextEncoderTier"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// All build-validated builtin specs in stable model-id order.
pub fn builtin_model_specs() -> impl Iterator<Item = &'static ModelSpec> {
    BUILTINS.values()
}

/// Declaration-owned load selectors, checked against native routes and memory evidence at build.
pub fn declared_memory_routes() -> &'static [DeclaredMemoryRoute] {
    &MEMORY_ROUTE_POLICY.declared_routes
}

impl CalibrationParent {
    pub fn tier<'a>(&'a self, tier: &'a str) -> &'a str {
        self.tier_map.get(tier).map(String::as_str).unwrap_or(tier)
    }
}

pub fn calibration_parent(model_id: &str) -> Option<&'static CalibrationParent> {
    MEMORY_ROUTE_POLICY.calibration_parents.get(model_id)
}

/// The pinned download for a built-in adapter required by the checkpoint recipe.
/// User-provided adapters are charged by the ordinary request overlay accounting.
pub fn calibration_parent_adapter_bytes(model_id: &str) -> u64 {
    let Some(parent) = calibration_parent(model_id) else {
        return 0;
    };
    if let Some(bytes) = parent.required_adapter_bytes {
        return bytes;
    }
    let Some(repo) = parent.required_adapter_repository.as_deref() else {
        return 0;
    };
    crate::builtin_manifests::builtin_manifest("builtin.models.jsonc")
        .ok()
        .and_then(|manifest| manifest["models"].as_array())
        .and_then(|models| {
            models
                .iter()
                .find(|model| model["id"].as_str() == Some(model_id))
        })
        .and_then(|model| model["downloads"].as_array())
        .and_then(|downloads| {
            downloads.iter().find(|download| {
                download["repo"].as_str() == Some(repo)
                    && download["coRequisite"].as_bool() == Some(true)
            })
        })
        .and_then(|download| download["estimatedSizeBytes"].as_u64())
        .unwrap_or(0)
}

/// The preview feature export includes registered builtins and historical job aliases that have
/// no public catalog row. An absent lane is unknown rather than unsupported.
pub fn preview_feature(id: &str) -> Option<&'static BTreeMap<String, bool>> {
    if let Some(spec) = builtin_model_spec(id) {
        return (!spec.preview_by_backend.is_empty()).then_some(&spec.preview_by_backend);
    }
    LEGACY_PREVIEW.get(id)
}

impl ModelSpec {
    /// Immutable route declarations for the portable static validator. Author choices cannot
    /// grant a backend route or provider capability.
    pub fn option_route_facts(&self) -> Value {
        let (mlx, candle, i2v, vace) = match &self.routing {
            Some(RoutePolicy::Video {
                video_mlx_routed,
                candle_video_routed,
                candle_video_i2v,
                candle_video_vace,
            }) => (
                *video_mlx_routed,
                *candle_video_routed,
                *candle_video_i2v,
                *candle_video_vace,
            ),
            _ => (false, false, false, false),
        };
        let lora = candle
            && self
                .video_routes
                .get("candle")
                .into_iter()
                .flatten()
                .flat_map(|route| &route.engines)
                .any(|engine| engine.supports_lora);
        serde_json::json!({"videoMlxRouted":mlx,"candleVideoRouted":candle,"candleVideoI2v":i2v,"candleVideoVace":vace,"candleVideoLora":lora})
    }
    /// NAG metadata published by the linked provider.
    pub fn nag_value(&self) -> Option<Value> {
        self.nag
            .as_ref()
            .map(|nag| serde_json::to_value(nag).expect("serializable NAG capability"))
    }

    /// A video model's per-mode NAG capabilities (`model["nagModes"]`), when it declares any.
    pub fn nag_modes_value(&self) -> Option<Value> {
        (!self.nag_modes.is_empty()).then(|| {
            serde_json::to_value(&self.nag_modes).expect("serializable NAG mode capabilities")
        })
    }

    /// The model's NAG facts per checkpoint variant (`model["nagVariants"]`), when its routes
    /// declare variants.
    pub fn nag_variants_value(&self) -> Option<Value> {
        self.nag_variants.as_ref().map(|variants| {
            serde_json::to_value(variants).expect("serializable NAG checkpoint variants")
        })
    }

    pub fn pag_value(&self) -> Option<Value> {
        self.pag
            .as_ref()
            .map(|pag| serde_json::to_value(pag).expect("serializable PAG spec"))
    }
    /// The candle engines a request for this model can select: the image route's generator, the
    /// direct-dispatch identity engine a bespoke image product loads (`pulid_flux_dev` ->
    /// `pulid_flux`, `instantid_realvisxl` -> `instantid`, when the candle export registers it), or
    /// every video mode's engines (which lane serves them, generic or bespoke, is routing's
    /// concern). Empty when the model has no candle engine.
    pub fn candle_attention_provider_ids(&self) -> Vec<&str> {
        let bespoke = (self.product.model_type == "image")
            .then(|| route_bindings::bespoke_image_route_id(&self.product.id))
            .flatten()
            .filter(|id| {
                crate::sga_capabilities::for_backend("candle")
                    .is_some_and(|export| export.routes.contains_key(*id))
            });
        let mut ids: Vec<&str> = self
            .routes
            .get("candle")
            .map(|route| route.id.as_str())
            .into_iter()
            .chain(bespoke)
            .chain(
                self.video_routes
                    .get("candle")
                    .into_iter()
                    .flatten()
                    .flat_map(|route| &route.engines)
                    .map(|engine| engine.id.as_str()),
            )
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Which lossy attention kernels (`advanced.lossyAttention`, SW-6132) this model's candle
    /// attention can take, from [`shared_attention_facts`]. `None` for a model with no candle
    /// route or with an engine whose attention is bespoke: the option is refused there.
    pub fn lossy_attention_capability(
        &self,
    ) -> Option<sceneworks_options::lossy_attention::LossyAttentionCapability> {
        let ids = self.candle_attention_provider_ids();
        if ids.is_empty() {
            return None;
        }
        shared_attention_facts().capability_for(ids)
    }

    /// [`Self::lossy_attention_capability`] as the catalog's `lossyAttention` JSON.
    pub fn lossy_attention_value(&self) -> Option<Value> {
        self.lossy_attention_capability().map(|capability| {
            serde_json::to_value(capability).expect("serializable lossy attention capability")
        })
    }

    /// Computed Feature availability flags (`features.low_res_start`), when the native route supports them.
    pub fn features_value(&self) -> Option<Value> {
        (!self.features.is_empty())
            .then(|| serde_json::to_value(&self.features).expect("serializable features map"))
    }
    /// Computed Feature applicability details (`feature_details.low_res_start`), when the native route supports them.
    pub fn feature_details_value(&self) -> Option<Value> {
        (!self.feature_details.is_empty()).then(|| {
            serde_json::to_value(&self.feature_details).expect("serializable feature details map")
        })
    }

    /// Author choices may change display text, visibility, product menus and valid defaults. Native
    /// routes, immutable download identities, restrictions, and evidence always come from the
    /// static spec. Credentials, install observations and physical bindings are added by their host.
    pub fn project(&self, user: Option<&Value>) -> Value {
        let mut model = serde_json::to_value(&self.product).expect("serializable product model");
        if let Some(user) = user.and_then(Value::as_object) {
            self.apply_author_choices(&mut model, user);
        }
        let mut facts = Map::new();
        for (backend, evidence) in &self.evidence {
            facts.insert(
                backend.clone(),
                serde_json::to_value(evidence).expect("serializable backend evidence"),
            );
        }
        if !self.model_evidence.is_empty() {
            facts.insert(
                "model".to_owned(),
                Value::Object(self.model_evidence.clone()),
            );
        }
        if !self.depth_evidence.is_empty() {
            facts.insert(
                "depth".to_owned(),
                Value::Object(self.depth_evidence.clone()),
            );
        }
        if !self.download_evidence.is_empty() {
            facts.insert(
                "downloads".to_owned(),
                serde_json::to_value(&self.download_evidence)
                    .expect("serializable download evidence"),
            );
        }
        model["optionRouteFacts"] = self.option_route_facts();
        for (key, value) in [
            (sceneworks_options::nag::NAG_KEY, self.nag_value()),
            (
                sceneworks_options::nag::NAG_MODES_KEY,
                self.nag_modes_value(),
            ),
            (
                sceneworks_options::nag::NAG_VARIANTS_KEY,
                self.nag_variants_value(),
            ),
        ] {
            if let Some(value) = value {
                model[key] = value;
            } else if let Some(object) = model.as_object_mut() {
                object.remove(key);
            }
        }
        if let Some(pag) = self.pag_value() {
            model["pag"] = pag;
        } else if let Some(object) = model.as_object_mut() {
            object.remove("pag");
        }
        let lossy_key = sceneworks_options::lossy_attention::CAPABILITY_KEY;
        if let Some(capability) = self.lossy_attention_value() {
            model[lossy_key] = capability;
        } else if let Some(object) = model.as_object_mut() {
            object.remove(lossy_key);
        }
        if let Some(features) = self.features_value() {
            model["features"] = features;
        } else if let Some(object) = model.as_object_mut() {
            object.remove("features");
        }
        if let Some(feature_details) = self.feature_details_value() {
            model["feature_details"] = feature_details;
        } else if let Some(object) = model.as_object_mut() {
            object.remove("feature_details");
        }
        evidence::project_memory_evidence(&mut model, &Value::Object(facts))
            .expect("build-validated static model evidence projection");
        model
    }

    fn apply_author_choices(&self, model: &mut Value, user: &Map<String, Value>) {
        if let Some(name) = user.get("name").and_then(Value::as_str) {
            model["name"] = Value::from(name);
        }
        if let Some(hidden) = user.get("hidden").and_then(Value::as_bool) {
            model["hidden"] = Value::from(hidden);
        }
        if let Some(ui) = user.get("ui").and_then(Value::as_object) {
            for key in [
                "label",
                "description",
                "durationHint",
                "promptHint",
                "defaultPrompt",
                "defaultNegativePrompt",
            ] {
                if let Some(text) = ui.get(key).and_then(Value::as_str) {
                    model["ui"][key] = Value::from(text);
                }
            }
        }
        // Author menus can narrow shipped choices, never supply another native capability. Keep
        // defaults inside the effective menu even when an existing user's override narrows it.
        let limits = user.get("limits");
        let defaults = user.get("defaults");
        for (menu, default) in [
            ("resolutions", "resolution"),
            ("count", "count"),
            ("samplers", "sampler"),
            ("schedulers", "scheduler"),
        ] {
            // Not every builtin declares every menu: video/audio/utility products may
            // have no `count` (or no `limits` at all). A presentation-only override for
            // such a model must not panic — there is simply no menu to narrow.
            let Some(offered) = model["limits"][menu].as_array() else {
                continue;
            };
            if let Some(requested) = limits
                .and_then(|limits| limits.get(menu))
                .and_then(Value::as_array)
            {
                if !requested.is_empty()
                    && requested.iter().enumerate().all(|(i, value)| {
                        offered.contains(value) && !requested[..i].contains(value)
                    })
                {
                    let current = &model["defaults"][default];
                    if (!current.is_null() && !requested.contains(current))
                        || (current.is_null() && !requested.iter().any(|value| value == "default"))
                    {
                        model["defaults"][default] = requested[0].clone();
                    }
                    model["limits"][menu] = Value::Array(requested.clone());
                }
            }
            if let Some(choice) = defaults.and_then(|defaults| defaults.get(default)) {
                if model["limits"][menu]
                    .as_array()
                    .is_some_and(|offered| offered.contains(choice))
                {
                    model["defaults"][default] = choice.clone();
                }
            }
        }
        let Some(defaults) = defaults.and_then(Value::as_object) else {
            return;
        };
        if let Some(steps) = defaults.get("steps").and_then(Value::as_u64) {
            if (1..=u64::from(u32::MAX)).contains(&steps) {
                model["defaults"]["steps"] = steps.into();
            }
        }
        if self
            .product
            .fields
            .get("image")
            .and_then(|image| image.get("supportsGuidance"))
            .and_then(Value::as_bool)
            == Some(true)
        {
            if let Some(guidance) = defaults.get("guidanceScale").and_then(Value::as_f64) {
                if guidance >= 0.0 {
                    model["defaults"]["guidanceScale"] = guidance.into();
                }
            }
        }
    }
}

#[cfg(test)]
mod assemble;
#[cfg(test)]
mod parity_contract_tests;
#[cfg(test)]
mod tests;

/// Add `low_res_start` to an image entry when only the host's `backend` supports it. The compiled
/// `features` list what every backend of a model supports, so an engine that gained the feature on
/// one backend is otherwise invisible there. An imported checkpoint takes the fact from the provider
/// that generates it, for the one family whose imported lane carries the option (Krea 2).
pub fn project_backend_low_res_start(object: &mut Map<String, Value>, backend: &str) {
    const FEATURE: &str = "low_res_start";
    let already_offered = object
        .get("features")
        .and_then(|features| features.get(FEATURE))
        == Some(&Value::Bool(true));
    if already_offered || object.get("type").and_then(Value::as_str) != Some("image") {
        return;
    }
    let id = object.get("id").and_then(Value::as_str).unwrap_or_default();
    let spec = builtin_model_spec(id).or_else(|| {
        (object.get("family").and_then(Value::as_str) == Some("krea_2"))
            .then(|| crate::jobs_store::imported_entry_routes(backend, object))?
            .into_iter()
            .find(|route| route.operation == "generate")
            .and_then(|route| builtin_model_spec(&route.provider_id))
    });
    let Some(detail) = spec
        .and_then(|spec| spec.routes.get(backend))
        .and_then(|route| route.features.get(FEATURE))
        .filter(|detail| detail.get("applicable") == Some(&Value::Bool(true)))
    else {
        return;
    };
    for (key, value) in [
        ("features", Value::Bool(true)),
        ("feature_details", detail.clone()),
    ] {
        if let Some(values) = object
            .entry(key)
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()
        {
            values.insert(FEATURE.to_owned(), value);
        }
    }
}

/// Replace reserved routing and capability facts with compiled policy; imported/user rows cannot
/// forge lanes or native Perturbed-Attention Guidance support.
pub fn project_option_route_facts(entry: &mut Value) {
    let id = entry
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let facts = crate::jobs_store::video_route_facts(&id);
    if let Some(object) = entry.as_object_mut() {
        if facts.mlx || facts.candle {
            object.insert(
                "optionRouteFacts".into(),
                serde_json::json!({
                    "videoMlxRouted":facts.mlx, "candleVideoRouted":facts.candle,
                    "candleVideoI2v":facts.candle_i2v, "candleVideoVace":facts.candle_vace,
                    "candleVideoLora":facts.candle_lora
                }),
            );
        } else {
            object.remove("optionRouteFacts");
        }
        let attention_provider = if let Some(spec) = builtin_model_spec(&id) {
            Some(spec)
        } else if object.get("type").and_then(Value::as_str) == Some("image") {
            ["mlx", "candle"]
                .into_iter()
                .flat_map(|backend| crate::jobs_store::imported_entry_routes(backend, object))
                .find(|route| route.source != "comfy_ui_tree" && route.operation == "generate")
                .and_then(|route| builtin_model_spec(&route.provider_id))
        } else {
            None
        };
        for (key, capability) in [
            ("pag", attention_provider.and_then(ModelSpec::pag_value)),
            ("nag", attention_provider.and_then(ModelSpec::nag_value)),
            (
                sceneworks_options::nag::NAG_MODES_KEY,
                attention_provider.and_then(ModelSpec::nag_modes_value),
            ),
            (
                sceneworks_options::nag::NAG_VARIANTS_KEY,
                attention_provider.and_then(ModelSpec::nag_variants_value),
            ),
        ] {
            if let Some(value) = capability {
                object.insert(key.into(), value);
            } else {
                object.remove(key);
            }
        }
        let (trusted_features, trusted_feature_details) =
            if let Some(spec) = builtin_model_spec(&id) {
                (spec.features_value(), spec.feature_details_value())
            } else {
                (None, None)
            };
        if let Some(features) = trusted_features {
            object.insert("features".into(), features);
        } else {
            object.remove("features");
        }
        if let Some(feature_details) = trusted_feature_details {
            object.insert("feature_details".into(), feature_details);
        } else {
            object.remove("feature_details");
        }
    }
}
