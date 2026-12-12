//! Shared text-encoder metadata types, LTX Gemma directory lookup, and backend-neutral
//! text-encoder option fallbacks.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::Value;

use crate::hf_snapshot::{huggingface_pinned_snapshot_dir, huggingface_snapshot_dir};
use crate::safetensors::gemma_text_encoder_dir_is_complete;

pub const LTX_BUNDLE_REPO: &str = "SceneWorks/ltx-2.3-mlx";
pub const LTX_BUNDLE_REVISION: &str = "01df27d308466533aa09d251e3aebdcc627d07eb";

#[cfg(target_os = "macos")]
const LTX_UNCENSORED_GEMMA_REPO: &str = "TheCluster/amoral-gemma-3-12B-v2-mlx-4bit";

pub const DEFAULT_TEXT_ENCODER_ID: &str = "default";
pub const AMORAL_TEXT_ENCODER_ID: &str = "ltx_amoral_gemma_3_12b";

/// A selectable prompt text encoder surfaced by the Image Studio model catalog.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageTextEncoderOption {
    pub id: String,
    pub label: String,
    pub description: String,
    pub is_default: bool,
}

/// A selectable prompt text encoder surfaced by the Video Studio model catalog.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TextEncoderOption {
    pub id: String,
    pub label: String,
    pub description: String,
    pub is_default: bool,
}

/// The complete Gemma-3 text encoder managed with a resolved LTX dir, if present.
pub fn bundled_ltx_gemma_dir(model_dir: &Path) -> Option<PathBuf> {
    let selected_snapshot = model_dir.parent()?;
    let gemma = selected_snapshot.join("gemma");
    if gemma_text_encoder_dir_is_complete(&gemma) {
        return Some(gemma);
    }

    let snapshots = selected_snapshot.parent()?;
    if snapshots.file_name().and_then(|name| name.to_str()) != Some("snapshots") {
        return None;
    }

    let mut revisions: Vec<PathBuf> = std::fs::read_dir(snapshots)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir() && path != selected_snapshot)
        .collect();
    revisions.sort();
    revisions
        .into_iter()
        .map(|snapshot| snapshot.join("gemma"))
        .find(|candidate| gemma_text_encoder_dir_is_complete(candidate))
}

/// The catalog Gemma co-requisite installed alongside the platform-specific LTX-2.3 DiT.
pub fn ltx_catalog_gemma_dir(data_dir: &Path) -> Option<PathBuf> {
    let snapshot = huggingface_pinned_snapshot_dir(data_dir, LTX_BUNDLE_REPO, LTX_BUNDLE_REVISION)
        .or_else(|| huggingface_snapshot_dir(data_dir, LTX_BUNDLE_REPO))?;
    bundled_ltx_gemma_dir(&snapshot.join("gemma"))
}

#[cfg(target_os = "macos")]
pub fn resolve_ltx_uncensored_enhancer_dir(data_dir: &Path) -> Option<PathBuf> {
    if let Some(raw) = std::env::var_os("LTX_UNCENSORED_GEMMA_DIR") {
        let dir = PathBuf::from(raw);
        if gemma_text_encoder_dir_is_complete(&dir) {
            return Some(dir);
        }
    }
    let snapshot = huggingface_snapshot_dir(data_dir, LTX_UNCENSORED_GEMMA_REPO)?;
    gemma_text_encoder_dir_is_complete(&snapshot).then_some(snapshot)
}

#[cfg(target_os = "macos")]
pub fn ltx_text_encoder_options(alternate_staged: bool) -> Vec<TextEncoderOption> {
    let mut options = vec![TextEncoderOption {
        id: DEFAULT_TEXT_ENCODER_ID.to_owned(),
        label: "Shipped Gemma 3 12B (default)".to_owned(),
        description: "Uses the Gemma text encoder installed with LTX.".to_owned(),
        is_default: true,
    }];
    if alternate_staged {
        options.push(TextEncoderOption {
            id: AMORAL_TEXT_ENCODER_ID.to_owned(),
            label: "Amoral Gemma 3 12B (operator staged)".to_owned(),
            description:
                "Uses the complete alternate Gemma snapshot already staged by the operator."
                    .to_owned(),
            is_default: false,
        });
    }
    options
}

/// Enumerate the complete text encoders this runtime can offer for a model adapter.
pub fn text_encoder_options_for_adapter(adapter: &str, data_dir: &Path) -> Vec<TextEncoderOption> {
    #[cfg(target_os = "macos")]
    {
        if adapter == "ltx_video" {
            return ltx_text_encoder_options(
                resolve_ltx_uncensored_enhancer_dir(data_dir).is_some(),
            );
        }
    }
    let _ = (adapter, data_dir);
    Vec::new()
}

/// API-only / no-native-runtime fallback for [`image_text_encoder_options_for_catalog`]: without
/// a linked native provider registry there are no provider-advertised encoder contracts.
pub fn image_text_encoder_options_for_catalog_without_native_runtime(
    catalog: &[Value],
) -> Vec<Vec<ImageTextEncoderOption>> {
    vec![Vec::new(); catalog.len()]
}

/// API-only / no-native-runtime fallback for [`image_text_encoder_options`].
pub fn image_text_encoder_options_without_native_runtime() -> Vec<ImageTextEncoderOption> {
    Vec::new()
}

/// API-only / no-native-runtime fallback for [`resolve_image_text_encoder_selection`]:
/// `"default"` resolves to `Ok(None)`, while any explicit alternate selection refuses identically
/// to a non-native worker build.
pub fn resolve_image_text_encoder_selection_without_native_runtime(
    selection_id: &str,
) -> Result<Option<Value>, String> {
    if selection_id == DEFAULT_TEXT_ENCODER_ID {
        Ok(None)
    } else {
        Err("the active runtime has no descriptor for this model".to_owned())
    }
}
