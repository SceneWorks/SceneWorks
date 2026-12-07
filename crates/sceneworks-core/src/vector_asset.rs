//! Shared vector asset metadata contract between API persistence and the vector worker.

use serde_json::{json, Value};

pub const VECTOR_SANITIZER_VERSION: &str = "sceneworks-static-svg-v2";
pub const VECTOR_RENDERER_VERSION: &str = "resvg-0.45";

/// Build the flat vector asset fact consumed by the API's generated-asset
/// persistence boundary. Kept public for the API contract test: the test must
/// exercise the exact producer shape rather than a hand-written approximation.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn build_vector_asset_fact(
    asset_id: &str,
    generation_set_id: &str,
    width: u32,
    height: u32,
    created_at: &str,
    mode: &str,
    model: &str,
    adapter: &str,
    prompt: &str,
    source_asset_id: Option<&str>,
    sampling: Value,
    detail_budget: Value,
    workflow: Option<Value>,
) -> Value {
    let title: String = prompt.chars().take(56).collect();
    let title = title.trim();
    let display_name = format!(
        "{} #1",
        if title.is_empty() {
            "Generated vector"
        } else {
            title
        }
    );
    json!({
        "assetId": asset_id,
        "type": "vector",
        "mediaPath": format!("assets/images/{generation_set_id}/{asset_id}/vector.svg"),
        "mimeType": "image/svg+xml",
        "width": width,
        "height": height,
        "displayName": display_name,
        "createdAt": created_at,
        "mode": mode,
        "model": model,
        "adapter": adapter,
        "prompt": prompt,
        "negativePrompt": "",
        "sourceAssetId": source_asset_id,
        "sampling": sampling,
        "detailBudget": detail_budget,
        "sanitizerVersion": VECTOR_SANITIZER_VERSION,
        "rendererVersion": VECTOR_RENDERER_VERSION,
        "workflow": workflow,
        "count": 1,
        "normalizedWidth": width,
        "normalizedHeight": height,
        "preview": {
            "path": format!("assets/images/{generation_set_id}/{asset_id}/preview.png"),
            "mimeType": "image/png",
            "width": width,
            "height": height,
        },
    })
}
