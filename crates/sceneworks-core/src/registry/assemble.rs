//! APP-1 static layer: assemble typed [`ModelSpec`] records from the v2 product manifest,
//! measured evidence store, router policy, preview support, and canonical `sga.capabilities/2`
//! hardware-free exports (`SW-6983`, `REG-3`, `HOOK-4`).
use super::policy;
use super::route_bindings;
use super::spec::{
    BackendEvidence, GeneratorRoute, ModelSpec, PagRouteCapability, PagSpec, ProductModel,
    ProviderRoute, RouteCheckpointVariant, RouteCheckpointVariants, VideoRoute,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

const SGA_SCHEMA_VERSION: &str = "sga.capabilities/2";

#[derive(Deserialize)]
struct SgaCapabilitiesExport {
    schema_version: String,
    backend: String,
    #[serde(default)]
    routes: BTreeMap<String, SgaRoute>,
    #[serde(default)]
    audio_routes: BTreeMap<String, SgaRoute>,
    #[serde(default)]
    captioners: BTreeMap<String, Value>,
    #[serde(default)]
    embedders: SgaEmbedders,
    #[serde(default)]
    llm_models: BTreeMap<String, Value>,
    #[serde(default)]
    transcribers: BTreeMap<String, Value>,
    #[serde(default)]
    transforms: SgaTransforms,
}

#[derive(Default, Deserialize)]
struct SgaEmbedders {
    #[serde(default)]
    image: BTreeMap<String, Value>,
    #[serde(default)]
    text: BTreeMap<String, Value>,
    #[serde(default)]
    voice: BTreeMap<String, Value>,
    #[serde(default)]
    audio: BTreeMap<String, Value>,
}

#[derive(Default, Deserialize)]
struct SgaTransforms {
    #[serde(default)]
    image: BTreeMap<String, Value>,
    #[serde(default)]
    audio: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct SgaRoute {
    route_id: String,
    family: String,
    backend: String,
    modality: String,
    #[serde(default)]
    solvers: Vec<String>,
    #[serde(default)]
    schedules: Vec<String>,
    guidance: SgaGuidance,
    conditioning: SgaConditioning,
    adapters: SgaAdapters,
    quant: SgaQuant,
    #[serde(default)]
    features: Vec<SgaFeatureApplicability>,
    capabilities: SgaCapabilities,
    /// Absent on a route with one checkpoint identity and in exports that predate the field.
    #[serde(default)]
    checkpoint_variants: Option<SgaCheckpointVariants>,
}

/// `routes.<id>.checkpoint_variants`: each variant's complete capability surface, of which the
/// registry reads the NAG capability.
#[derive(Deserialize)]
struct SgaCheckpointVariants {
    axis: String,
    default: String,
    variants: BTreeMap<String, SgaCheckpointVariant>,
}

#[derive(Deserialize)]
struct SgaCheckpointVariant {
    capabilities: SgaVariantCapabilities,
}

#[derive(Deserialize)]
struct SgaVariantCapabilities {
    #[serde(default)]
    nag: Option<sceneworks_options::nag::NagCapability>,
}

#[derive(Deserialize)]
struct SgaGuidance {
    #[serde(default)]
    methods: Vec<String>,
    #[serde(default)]
    pag: Option<PagRouteCapability>,
    #[serde(default)]
    nag: Option<sceneworks_options::nag::NagCapability>,
}

#[derive(Deserialize)]
struct SgaConditioning {
    #[serde(default)]
    kinds: Vec<String>,
}

#[derive(Deserialize)]
struct SgaAdapters {
    #[serde(default)]
    supports_lora: bool,
    #[serde(default)]
    supports_lokr: bool,
}

#[derive(Deserialize)]
struct SgaQuant {
    #[serde(default)]
    supported_tiers: Vec<String>,
}

#[derive(Deserialize)]
struct SgaCapabilities {
    #[serde(default)]
    supports_preview: bool,
    #[serde(default)]
    supports_prompt_enhancement: bool,
}

#[derive(Clone, Deserialize, Serialize)]
struct SgaFeatureApplicability {
    feature_id: String,
    version: u32,
    class: String,
    applicable: bool,
    parameter_schema: Value,
    relations: Value,
    hook_points: Vec<String>,
    memory_effect: Value,
    reasons: Vec<Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    conditioned_routes: BTreeMap<String, Value>,
}

impl SgaRoute {
    fn to_generator_route(&self) -> GeneratorRoute {
        let mut features = BTreeMap::new();
        for feature in &self.features {
            if feature.applicable {
                let value = serde_json::to_value(feature)
                    .expect("serializable ExportedFeatureApplicabilityV2");
                features.insert(feature.feature_id.clone(), value);
            }
        }
        GeneratorRoute {
            id: self.route_id.clone(),
            family: self.family.clone(),
            backend: self.backend.clone(),
            modality: self.modality.clone(),
            conditioning: self.conditioning.kinds.clone(),
            supported_quants: self.quant.supported_tiers.clone(),
            supports_lora: self.adapters.supports_lora,
            supports_lokr: self.adapters.supports_lokr,
            supports_preview: self.capabilities.supports_preview,
            supports_prompt_enhancement: self.capabilities.supports_prompt_enhancement,
            samplers: self.solvers.clone(),
            schedulers: self.schedules.clone(),
            supported_guidance_methods: self.guidance.methods.clone(),
            pag: self.guidance.pag.clone(),
            nag: self.guidance.nag,
            features,
            checkpoint_variants: self.checkpoint_variants.as_ref().map(|declared| {
                RouteCheckpointVariants {
                    axis: declared.axis.clone(),
                    default: declared.default.clone(),
                    variants: declared
                        .variants
                        .iter()
                        .map(|(id, variant)| {
                            (
                                id.clone(),
                                RouteCheckpointVariant {
                                    nag: variant.capabilities.nag,
                                },
                            )
                        })
                        .collect(),
                }
            }),
        }
    }
}

struct ParsedExport {
    backend: String,
    routes: BTreeMap<String, GeneratorRoute>,
    audio_routes: BTreeMap<String, GeneratorRoute>,
    captioner_ids: BTreeSet<String>,
    image_embedder_ids: BTreeSet<String>,
    text_embedder_ids: BTreeSet<String>,
    text_llm_ids: BTreeSet<String>,
    audio_voice_embedder_ids: BTreeSet<String>,
    audio_transform_ids: BTreeSet<String>,
    audio_transcriber_ids: BTreeSet<String>,
    audio_embedder_ids: BTreeSet<String>,
    transform_ids: BTreeSet<String>,
}

impl ParsedExport {
    fn from_sga(expected_backend: &str, raw: SgaCapabilitiesExport) -> Result<Self, String> {
        if raw.schema_version != SGA_SCHEMA_VERSION || raw.backend != expected_backend {
            return Err(format!(
                "unsupported {expected_backend} sga.capabilities/2 export schema ({:?}) or backend ({:?})",
                raw.schema_version, raw.backend
            ));
        }
        let routes = raw
            .routes
            .into_iter()
            .map(|(id, route)| (id, route.to_generator_route()))
            .collect();
        let audio_routes = raw
            .audio_routes
            .into_iter()
            .map(|(id, route)| (id, route.to_generator_route()))
            .collect();
        Ok(Self {
            backend: raw.backend,
            routes,
            audio_routes,
            captioner_ids: raw.captioners.into_keys().collect(),
            image_embedder_ids: raw.embedders.image.into_keys().collect(),
            text_embedder_ids: raw.embedders.text.into_keys().collect(),
            text_llm_ids: raw.llm_models.into_keys().collect(),
            audio_voice_embedder_ids: raw.embedders.voice.into_keys().collect(),
            audio_transform_ids: raw.transforms.audio.into_keys().collect(),
            audio_transcriber_ids: raw.transcribers.into_keys().collect(),
            audio_embedder_ids: raw.embedders.audio.into_keys().collect(),
            transform_ids: raw.transforms.image.into_keys().collect(),
        })
    }

    fn generator(&self, id: &str, backend: &str) -> Option<&GeneratorRoute> {
        self.routes
            .get(id)
            .filter(|route| route.backend == backend)
            .or_else(|| {
                self.audio_routes
                    .get(id)
                    .filter(|route| route.backend == backend)
            })
    }

    fn provider(&self, id: &str, backend: &str) -> Vec<ProviderRoute> {
        let mut routes = Vec::new();
        if let Some(generator) = self
            .audio_routes
            .get(id)
            .filter(|route| route.backend == backend)
        {
            routes.push(ProviderRoute {
                kind: "audio_generator".to_owned(),
                id: id.to_owned(),
                generator: Some(generator.clone()),
            });
        }
        for (kind, ids) in [
            ("captioner", &self.captioner_ids),
            ("image_embedder", &self.image_embedder_ids),
            ("text_embedder", &self.text_embedder_ids),
            ("text_llm", &self.text_llm_ids),
            ("audio_voice_embedder", &self.audio_voice_embedder_ids),
            ("audio_transform", &self.audio_transform_ids),
            ("audio_transcriber", &self.audio_transcriber_ids),
            ("audio_embedder", &self.audio_embedder_ids),
            ("transform", &self.transform_ids),
        ] {
            if ids.contains(id) {
                routes.push(ProviderRoute {
                    kind: kind.to_owned(),
                    id: id.to_owned(),
                    generator: None,
                });
            }
        }
        routes
    }
}

pub fn assemble(
    products: &str,
    evidence: &str,
    route_policy: &str,
    preview_features: &str,
    dumps: &[(&str, &str)],
) -> Result<BTreeMap<String, ModelSpec>, String> {
    let document: Value = serde_json::from_str(products).map_err(|e| e.to_string())?;
    let products = document
        .as_array()
        .or_else(|| document.get("models").and_then(Value::as_array))
        .ok_or("registry product document needs a models array")?;
    let route_policy = policy::parse(route_policy)?;
    let preview_document: Value =
        serde_json::from_str(preview_features).map_err(|e| e.to_string())?;
    if preview_document["version"] != 1 {
        return Err("unsupported preview feature export version".to_owned());
    }
    let preview: BTreeMap<String, BTreeMap<String, bool>> = serde_json::from_value(
        preview_document
            .get("models")
            .cloned()
            .ok_or("preview feature export has no models")?,
    )
    .map_err(|e| format!("invalid preview feature export: {e}"))?;
    if preview
        .values()
        .flat_map(|lanes| lanes.keys())
        .any(|backend| backend != "mlx" && backend != "candle")
    {
        return Err("unknown preview feature backend".to_owned());
    }
    let product_types: BTreeMap<_, _> = products
        .iter()
        .filter_map(|row| Some((row.get("id")?.as_str()?, row.get("type")?.as_str()?)))
        .collect();
    for (id, kind, legacy) in route_policy
        .image
        .iter()
        .map(|row| (row.id.as_str(), "image", row.legacy_alias))
        .chain(
            route_policy
                .video
                .iter()
                .map(|row| (row.id.as_str(), "video", row.legacy_alias)),
        )
    {
        if legacy != !product_types.contains_key(id)
            || product_types
                .get(id)
                .is_some_and(|product_kind| *product_kind != kind)
        {
            return Err(format!(
                "invalid legacy marker or modality for route policy {id}"
            ));
        }
    }
    let mut evidence: BTreeMap<String, Value> =
        serde_json::from_str(evidence).map_err(|e| e.to_string())?;
    let mut exports = BTreeMap::new();
    for &(backend, contents) in dumps {
        let raw: SgaCapabilitiesExport =
            serde_json::from_str(contents).map_err(|e| e.to_string())?;
        let parsed = ParsedExport::from_sga(backend, raw)?;
        if exports.insert(backend, parsed).is_some() {
            return Err(format!("duplicate {backend} sga.capabilities/2 export"));
        }
    }
    let mut specs = BTreeMap::new();
    for row in products {
        let mut product: ProductModel =
            serde_json::from_value(row.clone()).map_err(|e| format!("invalid product: {e}"))?;
        let id = product.id.clone();
        let downloads = product
            .fields
            .get("downloads")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("builtin {id} needs downloads"))?;
        if downloads.iter().any(|download| {
            download.get("provider").and_then(Value::as_str) != Some("huggingface")
                || download
                    .get("repo")
                    .and_then(Value::as_str)
                    .is_none_or(|repo| crate::hf_repo_id::namespaced(repo) != Ok(repo))
                || download
                    .get("revision")
                    .and_then(Value::as_str)
                    .is_some_and(|revision| {
                        revision.len() != 40
                            || !revision
                                .bytes()
                                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
                    })
        }) {
            return Err(format!(
                "builtin {id} needs valid download repositories and revisions"
            ));
        }
        let raw_evidence = evidence
            .remove(&id)
            .unwrap_or_else(|| Value::Object(Default::default()));
        let model_evidence = raw_evidence
            .get("model")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let depth_evidence = raw_evidence
            .get("depth")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let download_evidence = raw_evidence
            .get("downloads")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|row| {
                row.as_object()
                    .cloned()
                    .ok_or_else(|| format!("invalid {id} download evidence"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut lanes = BTreeMap::new();
        for backend in ["mlx", "candle"] {
            if let Some(fields) = raw_evidence.get(backend) {
                let parsed: BackendEvidence = serde_json::from_value(fields.clone())
                    .map_err(|error| format!("invalid {id}/{backend} evidence: {error}"))?;
                lanes.insert(backend.to_owned(), parsed);
            }
        }
        let mut routes = BTreeMap::new();
        let mut video_routes = BTreeMap::new();
        let mut provider_routes = BTreeMap::new();
        for (&backend, export) in &exports {
            if product.model_type == "image" {
                if let Some(provider) = route_bindings::image_route_id(&id, |candidate| {
                    export.routes.contains_key(candidate)
                }) {
                    if let Some(route) = export.generator(provider, backend) {
                        routes.insert(backend.to_owned(), route.clone());
                    }
                }
            }
            if product.model_type == "video" {
                let mut video = Vec::new();
                for &mode in route_bindings::VIDEO_MODES {
                    let engine_ids = route_bindings::video_route_ids(backend, &id, mode);
                    if engine_ids.is_empty() {
                        continue;
                    }
                    let mut engines = Vec::new();
                    for &engine in engine_ids {
                        if let Some(route) = export.generator(engine, backend) {
                            engines.push(route.clone());
                        }
                    }
                    if !engines.is_empty() {
                        video.push(VideoRoute {
                            mode: mode.to_owned(),
                            engines,
                        });
                    }
                }
                if !video.is_empty() {
                    video_routes.insert(backend.to_owned(), video);
                }
            }
            let mut providers = export.provider(&id, backend);
            if let Some(vector) = product
                .fields
                .get("vector")
                .and_then(|vector| vector.get("providers"))
                .and_then(|providers| providers.get(backend))
            {
                let provider = vector
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("invalid {id}/{backend} vector provider"))?;
                if vector.get("available").and_then(Value::as_bool) == Some(true) {
                    let vector_route_registered = export.routes.get(&id).is_some_and(|route| {
                        route.modality == "vector" && route.backend == export.backend
                    });
                    if !vector_route_registered || !export.text_llm_ids.contains(provider) {
                        return Err(format!(
                            "unregistered {id}/{backend} vector route or backing LLM provider {provider}"
                        ));
                    }
                    providers.push(ProviderRoute {
                        kind: "text_llm".to_owned(),
                        id: provider.to_owned(),
                        generator: None,
                    });
                }
            }
            if !providers.is_empty() {
                provider_routes.insert(backend.to_owned(), providers);
            }
        }
        // Shared sampler menus cannot advertise a named method absent on a native image route.
        if product.model_type == "image" && !routes.is_empty() {
            if let Some(limits) = product
                .fields
                .get_mut("limits")
                .and_then(Value::as_object_mut)
            {
                for field in ["samplers", "schedulers"] {
                    if let Some(values) = limits.get_mut(field).and_then(Value::as_array_mut) {
                        values.retain(|value| {
                            value == "default"
                                || value.as_str().is_some_and(|name| {
                                    routes.values().all(|route| {
                                        let native = if field == "samplers" {
                                            &route.samplers
                                        } else {
                                            &route.schedulers
                                        };
                                        native.iter().any(|item| item == name)
                                    })
                                })
                        });
                    }
                }
            }
        }
        let pag = if product.model_type == "image" {
            let pag_routes: Vec<(&str, &Option<PagRouteCapability>)> = if !routes.is_empty() {
                routes
                    .iter()
                    .map(|(backend, route)| (backend.as_str(), &route.pag))
                    .collect()
            } else if let Some(adapter) = product.fields.get("adapter").and_then(Value::as_str) {
                exports
                    .iter()
                    .filter_map(|(&backend, export)| {
                        export
                            .generator(adapter, backend)
                            .map(|route| (backend, &route.pag))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if let Some((_, first)) = pag_routes.first() {
                for (backend, candidate) in pag_routes.iter().skip(1) {
                    if *candidate != *first {
                        return Err(format!(
                            "PAG capability mismatch across backends for {id} ({backend})"
                        ));
                    }
                }
                first.as_ref().map(PagSpec::from)
            } else {
                None
            }
        } else {
            None
        };
        let (nag, nag_modes) = match product.model_type.as_str() {
            "image" => {
                let capabilities: Vec<_> = routes.values().map(|route| route.nag).collect();
                (
                    agree_nag_across_backends(
                        &id,
                        &capabilities,
                        product_default_guidance(&product),
                    )?,
                    BTreeMap::new(),
                )
            }
            "video" => video_nag(&id, &product, &video_routes)?,
            _ => (None, BTreeMap::new()),
        };
        // A model whose routes declare checkpoint variants validates NAG per selected variant; its
        // top-level facts are the default variant's, for consumers that read one capability.
        let nag_variants = checkpoint_variant_nag(&id, &product, &routes, &video_routes)?;
        let (nag, nag_modes) = match &nag_variants {
            Some(variants) => {
                let default = &variants.variants[&variants.default];
                (default.nag, default.nag_modes.clone())
            }
            None => (nag, nag_modes),
        };
        let mut features = BTreeMap::new();
        let mut feature_details = BTreeMap::new();
        let mut generator_routes: Vec<&GeneratorRoute> = Vec::new();
        if !routes.is_empty() {
            // Prefer MLX then Candle ordering for deterministic detail selection.
            for backend in ["mlx", "candle"] {
                if let Some(route) = routes.get(backend) {
                    generator_routes.push(route);
                }
            }
            for (backend, route) in &routes {
                if backend != "mlx" && backend != "candle" {
                    generator_routes.push(route);
                }
            }
        }
        if !video_routes.is_empty() {
            for backend in ["mlx", "candle"] {
                if let Some(modes) = video_routes.get(backend) {
                    for mode in modes {
                        generator_routes.extend(mode.engines.iter());
                    }
                }
            }
            for (backend, modes) in &video_routes {
                if backend != "mlx" && backend != "candle" {
                    for mode in modes {
                        generator_routes.extend(mode.engines.iter());
                    }
                }
            }
        }
        if !provider_routes.is_empty() {
            for backend in ["mlx", "candle"] {
                if let Some(providers) = provider_routes.get(backend) {
                    generator_routes.extend(providers.iter().filter_map(|p| p.generator.as_ref()));
                }
            }
            for (backend, providers) in &provider_routes {
                if backend != "mlx" && backend != "candle" {
                    generator_routes.extend(providers.iter().filter_map(|p| p.generator.as_ref()));
                }
            }
        }
        if let Some(primary_route) = generator_routes.first() {
            let candidate_ids: BTreeSet<&str> =
                primary_route.features.keys().map(String::as_str).collect();
            for feature_id in candidate_ids {
                let all_applicable = generator_routes.iter().all(|route| {
                    route
                        .features
                        .get(feature_id)
                        .and_then(|detail| detail.get("applicable"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                });
                if all_applicable {
                    features.insert(feature_id.to_owned(), true);
                    if let Some(detail) = primary_route.features.get(feature_id) {
                        feature_details.insert(feature_id.to_owned(), detail.clone());
                    }
                }
            }
        }
        if specs
            .insert(
                id.clone(),
                ModelSpec {
                    product,
                    routing: route_policy.for_model(&id),
                    preview_by_backend: preview.get(&id).cloned().unwrap_or_default(),
                    pag,
                    nag,
                    nag_modes,
                    nag_variants,
                    features,
                    feature_details,
                    routes,
                    video_routes,
                    provider_routes,
                    evidence: lanes,
                    model_evidence,
                    download_evidence,
                    depth_evidence,
                },
            )
            .is_some()
        {
            return Err(format!("duplicate product {id}"));
        }
    }
    if !evidence.is_empty() {
        let unknown: BTreeSet<_> = evidence.keys().collect();
        return Err(format!("orphan evidence rows: {unknown:?}"));
    }
    Ok(specs)
}

/// The product's declared `defaults.guidanceScale`, when it has one.
fn product_default_guidance(product: &ProductModel) -> Option<f32> {
    product
        .fields
        .get("defaults")
        .and_then(|defaults| defaults.get("guidanceScale"))
        .and_then(Value::as_f64)
        .map(|value| value as f32)
}

/// One product's NAG capability from every backend route that serves it.
///
/// Backends must declare the same capability. The one field allowed to differ is the default
/// classifier-free guidance: an engine's default belongs to its route, and a product served by a
/// shared route (a distilled variant on its base route) or by engines with different recipe
/// defaults runs at the product's own default, as a sampler or variant default replaces the route
/// default inside the engine (`NagCapability::with_selected_default`). That disagreement resolves
/// to the product's declared `defaults.guidanceScale` only when it is one of the declared route
/// defaults; anything else is refused, as before.
fn agree_nag_across_backends(
    id: &str,
    capabilities: &[Option<sceneworks_options::nag::NagCapability>],
    product_default: Option<f32>,
) -> Result<Option<sceneworks_options::nag::NagCapability>, String> {
    let Some(first) = capabilities.first().copied() else {
        return Ok(None);
    };
    if capabilities.iter().all(|candidate| *candidate == first) {
        return Ok(first);
    }
    let mismatch = || format!("NAG capability mismatch across backends for {id}");
    let (Some(first), Some(default)) = (first, product_default) else {
        return Err(mismatch());
    };
    let mut declares_default = false;
    for candidate in capabilities {
        let Some(candidate) = candidate else {
            return Err(mismatch());
        };
        if candidate.with_selected_default(Some(first.default_guidance)) != first {
            return Err(mismatch());
        }
        declares_default |= candidate.default_guidance == default;
    }
    if !declares_default {
        return Err(mismatch());
    }
    Ok(Some(first.with_selected_default(Some(default))))
}

type VideoNag = (
    Option<sceneworks_options::nag::NagCapability>,
    BTreeMap<String, sceneworks_options::nag::NagCapability>,
);

/// A video product's NAG facts from every engine that serves each of its modes (SW-7523).
///
/// A mode offers NAG only when every engine serving it, on every backend, declares a capability: a
/// request is validated before the host picks a backend or engine, so one engine without NAG makes
/// the mode refuse it. The engines of a mode must agree on what turns classifier-free guidance off
/// and on which request number is guidance; their default guidance must agree or resolve to the
/// product's declared default (as [`agree_nag_across_backends`]). Engines may differ in geometry
/// (a mode served by Wan TI2V-5B on one backend and Wan-VACE 14B on another), so the mode's
/// workspace and temporal row law are the envelope of theirs, which never prices a request below
/// any engine that may run it.
///
/// The top-level capability is the envelope of every mode, a representative for consumers that
/// read one capability per model (the studio control, `list_models`). Its default guidance is the
/// modes' common default, else the product's declared default when a mode declares it, else the
/// default of the product's first listed NAG mode. Validation reads the per-mode facts.
fn video_nag(
    id: &str,
    product: &ProductModel,
    video_routes: &BTreeMap<String, Vec<VideoRoute>>,
) -> Result<VideoNag, String> {
    let mut by_mode: BTreeMap<&str, Vec<Option<sceneworks_options::nag::NagCapability>>> =
        BTreeMap::new();
    for modes in video_routes.values() {
        for route in modes {
            by_mode
                .entry(route.mode.as_str())
                .or_default()
                .extend(route.engines.iter().map(|engine| engine.nag));
        }
    }
    let product_default = product_default_guidance(product);
    let mut nag_modes = BTreeMap::new();
    for (mode, capabilities) in by_mode {
        let Some(declared) = capabilities.into_iter().collect::<Option<Vec<_>>>() else {
            continue;
        };
        let defaults: Vec<f32> = declared.iter().map(|c| c.default_guidance).collect();
        let default = agreed_default(&defaults, product_default).ok_or_else(|| {
            format!("NAG default guidance mismatch across engines for {id} {mode}")
        })?;
        nag_modes.insert(mode.to_owned(), nag_envelope(id, &declared, default)?);
    }
    let all: Vec<_> = nag_modes.values().copied().collect();
    let Some(first) = all.first() else {
        return Ok((None, nag_modes));
    };
    let defaults: Vec<f32> = all.iter().map(|c| c.default_guidance).collect();
    let listed_first = product
        .fields
        .get("capabilities")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .find_map(|mode| nag_modes.get(mode))
        .unwrap_or(first);
    let default =
        agreed_default(&defaults, product_default).unwrap_or(listed_first.default_guidance);
    Ok((Some(nag_envelope(id, &all, default)?), nag_modes))
}

/// A product's NAG facts per checkpoint variant (SW-7523), when any route serving it declares
/// `checkpoint_variants` in its capability export; `None` otherwise.
///
/// Every declaring route must agree on the axis, the default and the variant ids (a request selects
/// one variant before the host picks a backend), and the axis must select a registered `advanced`
/// option ([`sceneworks_options::nag::checkpoint_variant_field`]); anything else fails the build.
/// Each variant's facts are computed exactly as the product's own ([`agree_nag_across_backends`]
/// for an image, [`video_nag`] for a video), with every declaring route's NAG capability replaced by
/// that variant's: a variant whose loaded provider declares no NAG offers none on that route.
fn checkpoint_variant_nag(
    id: &str,
    product: &ProductModel,
    routes: &BTreeMap<String, GeneratorRoute>,
    video_routes: &BTreeMap<String, Vec<VideoRoute>>,
) -> Result<Option<sceneworks_options::nag::NagCheckpointVariants>, String> {
    use sceneworks_options::nag::{
        checkpoint_variant_field, NagCheckpointVariants, NagVariantFacts,
    };
    let declared: Vec<&RouteCheckpointVariants> = routes
        .values()
        .chain(
            video_routes
                .values()
                .flatten()
                .flat_map(|mode| mode.engines.iter()),
        )
        .filter_map(|route| route.checkpoint_variants.as_ref())
        .collect();
    let Some(first) = declared.first() else {
        return Ok(None);
    };
    if declared.iter().any(|candidate| {
        candidate.axis != first.axis
            || candidate.default != first.default
            || !candidate.variants.keys().eq(first.variants.keys())
    }) {
        return Err(format!(
            "checkpoint variant declarations disagree across routes for {id}"
        ));
    }
    if first.variants.len() < 2 || !first.variants.contains_key(&first.default) {
        return Err(format!(
            "{id}: checkpoint variants need at least two variants including the default {:?}",
            first.default
        ));
    }
    let field = checkpoint_variant_field(&first.axis).ok_or_else(|| {
        format!(
            "{id}: checkpoint-variant axis {:?} selects no registered advanced option",
            first.axis
        )
    })?;
    let scoped = |route: &GeneratorRoute, variant: &str| {
        let mut route = route.clone();
        if let Some(declared) = &route.checkpoint_variants {
            route.nag = declared.variants[variant].nag;
        }
        route
    };
    let mut variants = BTreeMap::new();
    for variant in first.variants.keys() {
        let facts = if product.model_type == "image" {
            let capabilities: Vec<_> = routes
                .values()
                .map(|route| scoped(route, variant).nag)
                .collect();
            NagVariantFacts {
                nag: agree_nag_across_backends(
                    id,
                    &capabilities,
                    product_default_guidance(product),
                )?,
                nag_modes: BTreeMap::new(),
            }
        } else {
            let scoped_routes: BTreeMap<String, Vec<VideoRoute>> = video_routes
                .iter()
                .map(|(backend, modes)| {
                    let modes = modes
                        .iter()
                        .map(|mode| VideoRoute {
                            mode: mode.mode.clone(),
                            engines: mode
                                .engines
                                .iter()
                                .map(|engine| scoped(engine, variant))
                                .collect(),
                        })
                        .collect();
                    (backend.clone(), modes)
                })
                .collect();
            let (nag, nag_modes) = video_nag(id, product, &scoped_routes)?;
            NagVariantFacts { nag, nag_modes }
        };
        variants.insert(variant.clone(), facts);
    }
    Ok(Some(NagCheckpointVariants {
        field: field.to_owned(),
        default: first.default.clone(),
        variants,
    }))
}

/// The one default several capabilities share, else the product's declared default when one of
/// them declares it; `None` when they disagree otherwise.
fn agreed_default(defaults: &[f32], product_default: Option<f32>) -> Option<f32> {
    let first = *defaults.first()?;
    if defaults.iter().all(|default| *default == first) {
        return Some(first);
    }
    product_default.filter(|default| defaults.contains(default))
}

/// One capability covering every capability in `capabilities` (non-empty) with `default_guidance`:
/// the CFG-off value and guidance kind must agree; the workspace and video row law are the
/// conservative envelope (larger dimensions and token bounds, finer patch, frame stride and
/// temporal patch, unbounded guided frames when any engine carries the whole clip).
fn nag_envelope(
    id: &str,
    capabilities: &[sceneworks_options::nag::NagCapability],
    default_guidance: f32,
) -> Result<sceneworks_options::nag::NagCapability, String> {
    use sceneworks_options::nag::{NagCapability, NagVideoRows, NagWorkspace};
    let mismatch = || format!("NAG capability mismatch across video engines for {id}");
    let first = capabilities.first().ok_or_else(mismatch)?;
    if capabilities.iter().any(|candidate| {
        candidate.cfg_off_guidance != first.cfg_off_guidance || candidate.guidance != first.guidance
    }) {
        return Err(mismatch());
    }
    let workspace = capabilities
        .iter()
        .map(|candidate| candidate.workspace)
        .collect::<Option<Vec<_>>>()
        .and_then(|workspaces| {
            workspaces.into_iter().reduce(|a, b| NagWorkspace {
                hidden_size: a.hidden_size.max(b.hidden_size),
                intermediate_size: a.intermediate_size.max(b.intermediate_size),
                text_embedding_width: a.text_embedding_width.max(b.text_embedding_width),
                max_text_tokens: a.max_text_tokens.max(b.max_text_tokens),
                max_edit_text_tokens: a.max_edit_text_tokens.max(b.max_edit_text_tokens),
                activation_element_bytes: a
                    .activation_element_bytes
                    .max(b.activation_element_bytes),
                image_patch_edge: a.image_patch_edge.min(b.image_patch_edge),
            })
        });
    let video = if capabilities
        .iter()
        .all(|candidate| candidate.video.is_none())
    {
        None
    } else {
        capabilities
            .iter()
            .map(|candidate| candidate.video)
            .collect::<Option<Vec<_>>>()
            .ok_or_else(mismatch)?
            .into_iter()
            .reduce(|a, b| NagVideoRows {
                frame_stride: a.frame_stride.min(b.frame_stride),
                temporal_patch: a.temporal_patch.min(b.temporal_patch),
                max_guided_frames: if a.max_guided_frames == 0 || b.max_guided_frames == 0 {
                    0
                } else {
                    a.max_guided_frames.max(b.max_guided_frames)
                },
            })
    };
    Ok(NagCapability {
        default_guidance,
        cfg_off_guidance: first.cfg_off_guidance,
        workspace,
        guidance: first.guidance,
        video,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_nag_default_disagreement_resolves_only_to_a_declared_product_default() {
        let base = sceneworks_options::nag::NagCapability::new(4.0, 1.0);
        let distilled = base.with_selected_default(Some(1.0));
        let both = [Some(distilled), Some(base)];
        assert_eq!(
            agree_nag_across_backends("m", &both, Some(1.0)).unwrap(),
            Some(distilled)
        );
        assert_eq!(
            agree_nag_across_backends("m", &both, Some(4.0)).unwrap(),
            Some(base)
        );
        for product_default in [None, Some(2.0)] {
            assert!(agree_nag_across_backends("m", &both, product_default).is_err());
        }
        let other_cfg_off = sceneworks_options::nag::NagCapability::new(4.0, 0.0);
        assert!(
            agree_nag_across_backends("m", &[Some(base), Some(other_cfg_off)], Some(4.0)).is_err()
        );
        assert!(agree_nag_across_backends("m", &[Some(base), None], Some(4.0)).is_err());
        assert_eq!(
            agree_nag_across_backends("m", &[Some(base), Some(base)], None).unwrap(),
            Some(base)
        );
        assert_eq!(
            agree_nag_across_backends("m", &[], Some(1.0)).unwrap(),
            None
        );
    }

    fn route(id: &str, nag: Option<sceneworks_options::nag::NagCapability>) -> GeneratorRoute {
        GeneratorRoute {
            id: id.to_owned(),
            family: "f".to_owned(),
            backend: "candle".to_owned(),
            modality: "video".to_owned(),
            conditioning: Vec::new(),
            supported_quants: Vec::new(),
            supports_lora: false,
            supports_lokr: false,
            supports_preview: false,
            supports_prompt_enhancement: false,
            samplers: Vec::new(),
            schedulers: Vec::new(),
            supported_guidance_methods: Vec::new(),
            pag: None,
            nag,
            features: BTreeMap::new(),
            checkpoint_variants: None,
        }
    }

    fn with_variants(
        mut route: GeneratorRoute,
        axis: &str,
        variants: &[(&str, Option<sceneworks_options::nag::NagCapability>)],
    ) -> GeneratorRoute {
        route.checkpoint_variants = Some(RouteCheckpointVariants {
            axis: axis.to_owned(),
            default: variants[0].0.to_owned(),
            variants: variants
                .iter()
                .map(|(id, nag)| ((*id).to_owned(), RouteCheckpointVariant { nag: *nag }))
                .collect(),
        });
        route
    }

    #[test]
    fn checkpoint_variants_scope_nag_per_variant_from_the_declared_routes() {
        use sceneworks_options::nag::{NagCapability, NagVideoRows};
        let cap = NagCapability::new(1.0, 1.0).with_video_rows(NagVideoRows::new(8, 1));
        let product: ProductModel = serde_json::from_value(serde_json::json!({
            "id": "v", "name": "V", "family": "f", "type": "video",
            "capabilities": ["text_to_video"]
        }))
        .unwrap();
        let declared = |route_id: &str| {
            with_variants(
                route(route_id, Some(cap)),
                "transformer_variant",
                &[("guided", Some(cap)), ("plain", None)],
            )
        };
        let mode = |engines: Vec<GeneratorRoute>| VideoRoute {
            mode: "text_to_video".to_owned(),
            engines,
        };
        let video_routes = BTreeMap::from([
            ("candle".to_owned(), vec![mode(vec![declared("a")])]),
            ("mlx".to_owned(), vec![mode(vec![declared("b")])]),
        ]);
        let variants = checkpoint_variant_nag("v", &product, &BTreeMap::new(), &video_routes)
            .unwrap()
            .unwrap();
        assert_eq!(variants.field, "transformerVariant");
        assert_eq!(variants.default, "guided");
        assert_eq!(variants.variants["guided"].nag_modes["text_to_video"], cap);
        assert_eq!(variants.variants["guided"].nag, Some(cap));
        // The variant whose providers declare no NAG offers none in any mode, although the routes'
        // own (default-variant) capability declares it.
        assert!(!variants.variants["plain"].declares_nag());

        // A route without the declaration keeps its own capability for every variant.
        let mixed = BTreeMap::from([(
            "candle".to_owned(),
            vec![mode(vec![declared("a"), route("c", Some(cap))])],
        )]);
        let variants = checkpoint_variant_nag("v", &product, &BTreeMap::new(), &mixed)
            .unwrap()
            .unwrap();
        assert!(variants.variants["guided"].declares_nag());
        assert!(!variants.variants["plain"].declares_nag());

        // No declaration: no variants.
        let undeclared =
            BTreeMap::from([("candle".to_owned(), vec![mode(vec![route("a", Some(cap))])])]);
        assert!(
            checkpoint_variant_nag("v", &product, &BTreeMap::new(), &undeclared)
                .unwrap()
                .is_none()
        );

        // Disagreeing declarations, or an axis without a registered option, fail the build.
        let disagreeing = BTreeMap::from([
            ("candle".to_owned(), vec![mode(vec![declared("a")])]),
            (
                "mlx".to_owned(),
                vec![mode(vec![with_variants(
                    route("b", Some(cap)),
                    "transformer_variant",
                    &[("guided", Some(cap)), ("other", None)],
                )])],
            ),
        ]);
        assert!(checkpoint_variant_nag("v", &product, &BTreeMap::new(), &disagreeing).is_err());
        let unregistered = BTreeMap::from([(
            "candle".to_owned(),
            vec![mode(vec![with_variants(
                route("a", Some(cap)),
                "decoder_variant",
                &[("guided", Some(cap)), ("plain", None)],
            )])],
        )]);
        let error =
            checkpoint_variant_nag("v", &product, &BTreeMap::new(), &unregistered).unwrap_err();
        assert!(error.contains("no registered advanced option"), "{error}");
    }

    #[test]
    fn shipped_ltx_2_5_declares_nag_only_on_the_variant_that_serves_it() {
        // Read from the exported per-variant surfaces on both backends, never from the model id.
        let spec = crate::registry::builtin_model_spec("ltx_2_5").unwrap();
        for backend in ["mlx", "candle"] {
            let engines: Vec<_> = spec.video_routes[backend]
                .iter()
                .flat_map(|mode| &mode.engines)
                .collect();
            assert!(!engines.is_empty(), "{backend}");
            for engine in engines {
                let declared = engine.checkpoint_variants.as_ref().unwrap();
                assert_eq!(declared.axis, "transformer_variant");
                assert!(declared.variants["distilled"].nag.is_some(), "{backend}");
                assert!(declared.variants["dev"].nag.is_none(), "{backend}");
            }
        }
        let variants = spec.nag_variants.as_ref().unwrap();
        assert_eq!(variants.field, "transformerVariant");
        assert_eq!(variants.default, "distilled");
        assert_eq!(
            variants
                .variants
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["dev", "distilled"]
        );
        assert!(!variants.variants["dev"].declares_nag());
        let distilled = &variants.variants["distilled"];
        assert!(distilled.nag_modes.contains_key("text_to_video"));
        // The top-level facts are the default variant's.
        assert_eq!(spec.nag, distilled.nag);
        assert_eq!(spec.nag_modes, distilled.nag_modes);
        // A model whose routes declare no variants has none.
        assert!(crate::registry::builtin_model_spec("wan_2_2")
            .unwrap()
            .nag_variants
            .is_none());
    }

    #[test]
    fn video_nag_is_per_mode_and_needs_every_serving_engine_to_declare_it() {
        use sceneworks_options::nag::{NagCapability, NagVideoRows, NagWorkspace};
        let workspace = |hidden: u32, patch: u32| NagWorkspace {
            hidden_size: hidden,
            intermediate_size: 16,
            text_embedding_width: 4,
            max_text_tokens: 8,
            max_edit_text_tokens: 8,
            activation_element_bytes: 4,
            image_patch_edge: patch,
        };
        let small = NagCapability::new(5.0, 1.0)
            .with_workspace(workspace(8, 32))
            .with_video_rows(NagVideoRows::new(4, 1));
        let large = NagCapability::new(5.0, 1.0)
            .with_workspace(workspace(16, 16))
            .with_video_rows(NagVideoRows::new(4, 1).with_max_guided_frames(3));
        let i2v = NagCapability::new(3.5, 1.0)
            .with_workspace(workspace(8, 32))
            .with_video_rows(NagVideoRows::new(4, 1));
        let mode = |mode: &str, engines: Vec<GeneratorRoute>| VideoRoute {
            mode: mode.to_owned(),
            engines,
        };
        let video_routes = BTreeMap::from([
            (
                "candle".to_owned(),
                vec![
                    mode("text_to_video", vec![route("a", Some(small))]),
                    mode("image_to_video", vec![route("b", Some(i2v))]),
                    mode("extend_clip", vec![route("c", Some(large))]),
                    mode("video_bridge", vec![route("d", None)]),
                ],
            ),
            (
                "mlx".to_owned(),
                vec![
                    mode("text_to_video", vec![route("a", Some(small))]),
                    // One backend serving a mode with two engines of different geometry.
                    mode(
                        "extend_clip",
                        vec![route("a", Some(small)), route("c", Some(large))],
                    ),
                    mode("video_bridge", vec![route("a", Some(small))]),
                ],
            ),
        ]);
        let product: ProductModel = serde_json::from_value(serde_json::json!({
            "id": "v", "name": "V", "family": "f", "type": "video",
            "capabilities": ["image_to_video", "text_to_video"]
        }))
        .unwrap();
        let (top, modes) = video_nag("v", &product, &video_routes).unwrap();
        // A mode one serving engine lacks NAG on refuses it; the others are declared.
        assert_eq!(
            modes.keys().map(String::as_str).collect::<Vec<_>>(),
            ["extend_clip", "image_to_video", "text_to_video"]
        );
        assert_eq!(modes["text_to_video"], small);
        assert_eq!(modes["image_to_video"].default_guidance, 3.5);
        // Engines of one mode with different geometry price at their envelope.
        let extend = modes["extend_clip"];
        let extend_workspace = extend.workspace.unwrap();
        assert_eq!(
            (
                extend_workspace.hidden_size,
                extend_workspace.image_patch_edge
            ),
            (16, 16)
        );
        assert_eq!(extend.video.unwrap().max_guided_frames, 0);
        // The representative takes the first listed NAG mode's default when the modes disagree
        // and the product declares none.
        let top = top.unwrap();
        assert_eq!(top.default_guidance, 3.5);
        assert_eq!(top.workspace.unwrap().hidden_size, 16);

        // A mode whose engines disagree on what turns CFG off cannot be offered as one route.
        let other_off = NagCapability::new(5.0, 0.0).with_workspace(workspace(8, 32));
        let conflicting = BTreeMap::from([(
            "candle".to_owned(),
            vec![mode(
                "text_to_video",
                vec![route("a", Some(small)), route("b", Some(other_off))],
            )],
        )]);
        assert!(video_nag("v", &product, &conflicting).is_err());
        // No video route at all: no NAG.
        let (top, modes) = video_nag("v", &product, &BTreeMap::new()).unwrap();
        assert!(top.is_none() && modes.is_empty());
    }

    #[test]
    fn shipped_video_models_declare_nag_from_their_engines() {
        for (id, mode) in [
            ("ltx_2_5", "text_to_video"),
            ("wan_2_2", "extend_clip"),
            ("wan_2_2_i2v_14b", "image_to_video"),
            ("minimax_h3", "first_last_frame"),
            ("scail2_14b", "animate_character"),
        ] {
            let spec = crate::registry::builtin_model_spec(id).unwrap();
            assert!(spec.nag.is_some(), "{id}");
            assert!(spec.nag_modes.contains_key(mode), "{id}/{mode}");
            assert_eq!(spec.features.get("nag"), Some(&true), "{id}");
        }
        let svd = crate::registry::builtin_model_spec("svd").unwrap();
        assert!(svd.nag.is_none() && svd.nag_modes.is_empty());
    }

    #[test]
    fn removing_a_routed_video_engine_removes_its_typed_route() {
        let products = crate::jsonc::strip_jsonc_comments(include_str!(
            "../../../../config/manifests/builtin.models.jsonc"
        ));
        let evidence = include_str!("../../../../config/manifests/registry/evidence.json");
        let policy = include_str!("../../../../config/manifests/registry/route-policy.json");
        let preview = crate::jsonc::strip_jsonc_comments(include_str!(
            "../../../../config/manifests/builtin.preview-support.jsonc"
        ));
        let mlx = include_str!("../../../../config/engine-capabilities/sga/macos-mlx.json");
        let candle = include_str!("../../../../config/engine-capabilities/sga/candle-cuda.json");
        let original = assemble(
            &products,
            evidence,
            policy,
            &preview,
            &[("mlx", mlx), ("candle", candle)],
        )
        .unwrap();
        for (backend, dump, model, route_id, mode) in [
            ("mlx", mlx, "ltx_2_5", "ltx_2_5", "text_to_video"),
            (
                "candle",
                candle,
                "ltx_2_5",
                "ltx_2_5_distilled",
                "text_to_video",
            ),
            (
                "mlx",
                mlx,
                "krea_realtime_14b",
                "krea_realtime_14b",
                "image_to_video",
            ),
            (
                "candle",
                candle,
                "minimax_h3",
                "minimax_h3",
                "first_last_frame",
            ),
        ] {
            assert!(original[model]
                .video_routes
                .get(backend)
                .is_some_and(|routes| routes.iter().any(|route| route.mode == mode)));
            let mut changed: Value = serde_json::from_str(dump).unwrap();
            assert!(changed["routes"]
                .as_object_mut()
                .unwrap()
                .remove(route_id)
                .is_some());
            let changed = serde_json::to_string(&changed).unwrap();
            let dumps = if backend == "mlx" {
                [("mlx", changed.as_str()), ("candle", candle)]
            } else {
                [("mlx", mlx), ("candle", changed.as_str())]
            };
            let projected = assemble(&products, evidence, policy, &preview, &dumps).unwrap();
            assert!(
                !projected[model]
                    .video_routes
                    .get(backend)
                    .is_some_and(|routes| routes.iter().any(|route| route.mode == mode)),
                "{backend}/{model}/{mode} must disappear when route {route_id} is removed from sga.capabilities/2"
            );
        }
    }
}
