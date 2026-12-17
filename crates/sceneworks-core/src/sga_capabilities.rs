//! Embedded canonical `sga.capabilities/2` capability exports (`SW-6983`, `REG-3`, `M8`).
//!
//! Every SceneWorks consumer reads these hardware-free, versioned, deterministic exports instead
//! of legacy `config/engine-capabilities/*.json` dumps. The linked worker engine remains
//! authoritative at runtime and verifies itself against these exports via
//! [`gen_core::export::verify_runtime_against_export`].

use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::LazyLock;

pub use gen_core::export::{
    canonical_bytes_equal, semantic_equal, verify_runtime_against_export, CapabilitiesExportV2,
    ExportDisagreement, ExportDisagreementError, ExportDisagreementKind,
    ExportedFeatureApplicabilityV2, ExportedImportedModelEntry, ExportedRouteV2,
    ExportedTrainerEntry, CAPABILITIES_EXPORT_SCHEMA_VERSION, FEATURE_SET_CANDLE_CPU,
    FEATURE_SET_CANDLE_CUDA, FEATURE_SET_IOS_LLM_ONLY, FEATURE_SET_IOS_MEDIA,
    FEATURE_SET_MACOS_MLX,
};

pub const MACOS_MLX_JSON: &str =
    include_str!("../../../config/engine-capabilities/sga/macos-mlx.json");
pub const CANDLE_CUDA_JSON: &str =
    include_str!("../../../config/engine-capabilities/sga/candle-cuda.json");
pub const CANDLE_CPU_JSON: &str =
    include_str!("../../../config/engine-capabilities/sga/candle-cpu.json");
pub const IOS_MEDIA_JSON: &str =
    include_str!("../../../config/engine-capabilities/sga/ios-media.json");
pub const IOS_LLM_ONLY_JSON: &str =
    include_str!("../../../config/engine-capabilities/sga/ios-llm-only.json");

static MACOS_MLX: LazyLock<CapabilitiesExportV2> = LazyLock::new(|| {
    CapabilitiesExportV2::from_json_bytes(MACOS_MLX_JSON.as_bytes())
        .expect("embedded sga.capabilities/2 macos-mlx export must parse")
});

static CANDLE_CUDA: LazyLock<CapabilitiesExportV2> = LazyLock::new(|| {
    CapabilitiesExportV2::from_json_bytes(CANDLE_CUDA_JSON.as_bytes())
        .expect("embedded sga.capabilities/2 candle-cuda export must parse")
});

static CANDLE_CPU: LazyLock<CapabilitiesExportV2> = LazyLock::new(|| {
    CapabilitiesExportV2::from_json_bytes(CANDLE_CPU_JSON.as_bytes())
        .expect("embedded sga.capabilities/2 candle-cpu export must parse")
});

static IOS_MEDIA: LazyLock<CapabilitiesExportV2> = LazyLock::new(|| {
    CapabilitiesExportV2::from_json_bytes(IOS_MEDIA_JSON.as_bytes())
        .expect("embedded sga.capabilities/2 ios-media export must parse")
});

static IOS_LLM_ONLY: LazyLock<CapabilitiesExportV2> = LazyLock::new(|| {
    CapabilitiesExportV2::from_json_bytes(IOS_LLM_ONLY_JSON.as_bytes())
        .expect("embedded sga.capabilities/2 ios-llm-only export must parse")
});

/// Canonical `sga.capabilities/2` export for the shipping macOS MLX desktop/server lane.
pub fn macos_mlx() -> &'static CapabilitiesExportV2 {
    &MACOS_MLX
}

/// Canonical `sga.capabilities/2` export for the shipping Windows/Linux Candle CUDA lane.
pub fn candle_cuda() -> &'static CapabilitiesExportV2 {
    &CANDLE_CUDA
}

/// Canonical `sga.capabilities/2` export for the shipping Candle CPU bundle.
pub fn candle_cpu() -> &'static CapabilitiesExportV2 {
    &CANDLE_CPU
}

/// Canonical `sga.capabilities/2` export for the shipping iOS media+LLM bundle.
pub fn ios_media() -> &'static CapabilitiesExportV2 {
    &IOS_MEDIA
}

/// Canonical `sga.capabilities/2` export for the shipping iOS LLM-only bundle.
pub fn ios_llm_only() -> &'static CapabilitiesExportV2 {
    &IOS_LLM_ONLY
}

/// Primary shipping export for a SceneWorks desktop/server backend (`"mlx"` or `"candle"`).
pub fn for_backend(backend: &str) -> Option<&'static CapabilitiesExportV2> {
    match backend {
        "mlx" => Some(macos_mlx()),
        "candle" => Some(candle_cuda()),
        _ => None,
    }
}

/// Shipping export by canonical `feature_set` identifier.
pub fn for_feature_set(feature_set: &str) -> Option<&'static CapabilitiesExportV2> {
    match feature_set {
        FEATURE_SET_MACOS_MLX => Some(macos_mlx()),
        FEATURE_SET_CANDLE_CUDA => Some(candle_cuda()),
        FEATURE_SET_CANDLE_CPU => Some(candle_cpu()),
        FEATURE_SET_IOS_MEDIA => Some(ios_media()),
        FEATURE_SET_IOS_LLM_ONLY => Some(ios_llm_only()),
        _ => None,
    }
}

/// All five canonical shipping exports in deterministic order.
pub fn all_shipping() -> [(&'static str, &'static CapabilitiesExportV2); 5] {
    [
        (FEATURE_SET_MACOS_MLX, macos_mlx()),
        (FEATURE_SET_CANDLE_CUDA, candle_cuda()),
        (FEATURE_SET_CANDLE_CPU, candle_cpu()),
        (FEATURE_SET_IOS_MEDIA, ios_media()),
        (FEATURE_SET_IOS_LLM_ONLY, ios_llm_only()),
    ]
}

/// One route's declared checkpoint variants (`routes.<id>.checkpoint_variants`, SW-7523) with each
/// variant's NAG capability: what a provider loaded with that checkpoint serves.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteCheckpointVariantNag {
    /// The export axis (`transformer_variant`).
    pub axis: String,
    /// The variant loaded when the request selects none.
    pub default: String,
    /// Variant id -> its NAG capability (`None`: the loaded variant cannot run NAG).
    pub variants: BTreeMap<String, Option<gen_core::NagCapability>>,
}

/// The variant a request selects on a route that declares checkpoint variants.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectedCheckpointVariant {
    /// The registered `advanced` option selecting the axis, `None` for an axis SceneWorks has not
    /// registered (the request can then select only the default).
    pub field: Option<&'static str>,
    pub value: String,
    /// The selected variant's NAG capability; `None` when it declares none or is not declared.
    pub nag: Option<gen_core::NagCapability>,
}

impl RouteCheckpointVariantNag {
    /// The variant `authored` selects (the value of the selecting option, `None` when absent), else
    /// the declared default.
    pub fn select(
        &self,
        authored: impl FnOnce(&'static str) -> Option<String>,
    ) -> SelectedCheckpointVariant {
        let field = sceneworks_options::nag::checkpoint_variant_field(&self.axis);
        let value = field
            .and_then(authored)
            .unwrap_or_else(|| self.default.clone());
        let nag = self.variants.get(&value).copied().flatten();
        SelectedCheckpointVariant { field, value, nag }
    }
}

#[derive(Deserialize)]
struct RawExportVariants {
    #[serde(default)]
    routes: BTreeMap<String, RawRouteVariants>,
}

#[derive(Deserialize)]
struct RawRouteVariants {
    #[serde(default)]
    checkpoint_variants: Option<RawCheckpointVariants>,
}

#[derive(Deserialize)]
struct RawCheckpointVariants {
    axis: String,
    default: String,
    variants: BTreeMap<String, RawCheckpointVariant>,
}

#[derive(Deserialize)]
struct RawCheckpointVariant {
    capabilities: RawVariantCapabilities,
}

#[derive(Deserialize)]
struct RawVariantCapabilities {
    #[serde(default)]
    nag: Option<gen_core::NagCapability>,
}

fn route_variants_of(json: &str) -> BTreeMap<String, RouteCheckpointVariantNag> {
    let raw: RawExportVariants = serde_json::from_str(json)
        .expect("embedded sga.capabilities/2 export checkpoint variants must parse");
    raw.routes
        .into_iter()
        .filter_map(|(id, route)| {
            let declared = route.checkpoint_variants?;
            Some((
                id,
                RouteCheckpointVariantNag {
                    axis: declared.axis,
                    default: declared.default,
                    variants: declared
                        .variants
                        .into_iter()
                        .map(|(variant, facts)| (variant, facts.capabilities.nag))
                        .collect(),
                },
            ))
        })
        .collect()
}

// Read from the export JSON itself so the declaration is available whatever the linked gen-core's
// typed `ExportedRouteV2` carries.
static ROUTE_VARIANTS: LazyLock<
    BTreeMap<&'static str, BTreeMap<String, RouteCheckpointVariantNag>>,
> = LazyLock::new(|| {
    BTreeMap::from([
        ("mlx", route_variants_of(MACOS_MLX_JSON)),
        ("candle", route_variants_of(CANDLE_CUDA_JSON)),
    ])
});

/// The checkpoint variants the shipping export of `backend` (`"mlx"` or `"candle"`) declares for
/// generator route `route_id`, `None` when the route has one checkpoint identity.
pub fn route_checkpoint_variant_nag(
    backend: &str,
    route_id: &str,
) -> Option<&'static RouteCheckpointVariantNag> {
    ROUTE_VARIANTS.get(backend)?.get(route_id)
}

/// Normalize `ExportedImportedModelEntry.source` into SceneWorks' persisted `importSourceShape`
/// vocabulary (`"comfyui_tree"` -> `"comfy_ui_tree"`).
pub fn normalize_import_source_shape(source: &str) -> &str {
    match source {
        "comfyui_tree" => "comfy_ui_tree",
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_five_shipping_exports_parse_and_roundtrip_canonically() {
        for (feature_set, export) in all_shipping() {
            assert_eq!(export.schema_version, CAPABILITIES_EXPORT_SCHEMA_VERSION);
            assert_eq!(export.feature_set, feature_set);
            let canonical = export.to_canonical_json_bytes().unwrap();
            let reparsed = CapabilitiesExportV2::from_json_bytes(&canonical).unwrap();
            assert!(semantic_equal(export, &reparsed));
        }
        assert_eq!(macos_mlx().backend, "mlx");
        assert_eq!(macos_mlx().platform, "macos");
        assert_eq!(candle_cuda().backend, "candle");
        assert_eq!(candle_cuda().platform, "cuda");
        assert_eq!(candle_cpu().backend, "candle");
        assert_eq!(candle_cpu().platform, "cpu");
        assert_eq!(ios_media().backend, "mlx");
        assert_eq!(ios_media().platform, "ios");
        assert_eq!(ios_llm_only().backend, "mlx");
        assert_eq!(ios_llm_only().platform, "ios");
        assert!(ios_llm_only().routes.is_empty());
        assert_eq!(ios_media().routes.len(), 7);
    }

    #[test]
    fn exported_checkpoint_variants_declare_nag_per_transformer_variant() {
        for (backend, route) in [("mlx", "ltx_2_5"), ("candle", "ltx_2_5_distilled")] {
            let declared = route_checkpoint_variant_nag(backend, route)
                .unwrap_or_else(|| panic!("{backend}/{route} declares checkpoint variants"));
            assert_eq!(declared.axis, "transformer_variant");
            assert_eq!(declared.default, "distilled");
            assert!(declared.variants["distilled"].is_some(), "{backend}");
            assert!(declared.variants["dev"].is_none(), "{backend}");
            let dev = declared.select(|field| {
                assert_eq!(field, "transformerVariant");
                Some("dev".to_owned())
            });
            assert_eq!(dev.field, Some("transformerVariant"));
            assert_eq!(dev.value, "dev");
            assert!(dev.nag.is_none());
            let default = declared.select(|_| None);
            assert_eq!(default.value, "distilled");
            assert!(default.nag.is_some());
            // A value the route does not declare serves no NAG.
            assert!(declared.select(|_| Some("turbo".to_owned())).nag.is_none());
        }
        assert!(route_checkpoint_variant_nag("candle", "wan2_2_ti2v_5b").is_none());
        assert!(route_checkpoint_variant_nag("candle", "ltx_2_3_distilled").is_none());
        assert!(route_checkpoint_variant_nag("other", "ltx_2_5").is_none());
    }
}
