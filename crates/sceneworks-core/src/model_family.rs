//! Canonical architecture identities and spelling aliases shared by model/adapter detectors.
//! Tensor signatures and compatibility remain in their owning detectors: sharing an identity does
//! not assert identical generation, conditioning, size, or loader support.

pub const FLUX: &str = "flux";
pub const FLUX2: &str = "flux2";
pub const FLUX3: &str = "flux3";
pub const CHROMA: &str = "chroma";
pub const KREA_2: &str = "krea_2";
pub const KREA_REALTIME: &str = "krea-realtime";
pub const MAGE_FLOW: &str = "mage-flow";
pub const BOOGU: &str = "boogu";
pub const MOSS_IMAGE: &str = "moss-image";
pub const MINIMAX_H3: &str = "minimax-h3";
/// MiniMax-H3-Image (SW-7100): its own family. Its DiT reuses H3's layer names but drops the audio
/// stream and adds six per-step `pdd_proj_out` heads, and it decodes through a 2-D VAE, so neither
/// H3's fine-tune import nor H3's LoRAs apply to it. Every needle that would match `minimax-h3`
/// is checked against this identity FIRST.
pub const MINIMAX_H3_IMAGE: &str = "minimax-h3-image";
/// MiniMax-H3-Image-PE (SW-7102): the image model's prompt expander, a Qwen3.8-27B fine-tune that
/// runs on the text-LLM lane. A utility family of its own: it is never a checkpoint, LoRA base or
/// image route, but it is under the same MiniMax-H3-Image Community License.
pub const MINIMAX_H3_IMAGE_PE: &str = "minimax-h3-image-pe";
pub const QWEN_IMAGE: &str = "qwen-image";
pub const QWEN_IMAGE_2_1: &str = "qwen-image-2-1";
pub const WAN_VIDEO: &str = "wan-video";
pub const LTX_VIDEO: &str = "ltx-video";
pub const MOCHI: &str = "mochi";
pub const SDXL: &str = "sdxl";
pub const SD3: &str = "sd3";
pub const SD1_5: &str = "sd1.5";
pub const Z_IMAGE: &str = "z-image";
pub const ANIMA: &str = "anima";
pub const IDEOGRAM: &str = "ideogram";
pub const IDEOGRAM_4_6_DEV: &str = "ideogram-4-6-dev";
pub const IRIS: &str = "iris";
pub const LENS: &str = "lens";
pub const KOLORS: &str = "kolors";
pub const SVD: &str = "svd";
pub const BERNINI: &str = "bernini";

/// Exact catalog IDs of the retired built-ins (image, video and utility). A family, engine or
/// adapter alias may instead be the ID of a persisted user checkpoint whose files still need a
/// cleanup action, so only these exact IDs are dropped from the catalog outright.
pub const RETIRED_BUILTIN_MODEL_IDS: &[&str] = &[
    "boogu_image",
    "boogu_image_turbo",
    "boogu_image_edit",
    "lens",
    "lens_turbo",
    "mage_flow_base",
    "mage_flow",
    "mage_flow_turbo",
    "mage_flow_edit_base",
    "mage_flow_edit",
    "mage_flow_edit_turbo",
    "bernini",
    "bernini_image",
    "krea_realtime_14b",
    "svd",
    "aura_sr_v2",
];

/// Video Studio modes whose only serving models are retired. The list and its refusal text live
/// with the portable video request shape so the shape gate and this guard cannot disagree.
pub use sceneworks_options::video_request::{
    retired_video_mode, retired_video_mode_detail, RETIRED_VIDEO_MODES,
};

/// Retired model identities (catalog IDs, families, engine IDs and adapter labels) are recognized
/// only to refuse execution and new imports. Never map one onto a retained model.
pub fn retired_model_family(identity: &str) -> Option<&'static str> {
    match identity
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_")
        .as_str()
    {
        "boogu" | "boogu_image" | "boogu_image_turbo" | "boogu_image_edit" | "mlx_boogu"
        | "candle_boogu" => Some("Boogu-Image"),
        "lens" | "lens_turbo" | "lens_lora" | "lens_turbo_lora" | "candle_lens" | "mlx_lens" => {
            Some("Lens")
        }
        "mageflow"
        | "mage_flow"
        | "mage_flow_base"
        | "mage_flow_turbo"
        | "mage_flow_edit"
        | "mage_flow_edit_base"
        | "mage_flow_edit_turbo"
        | "mage_flow_lora"
        | "mage_flow_base_lora"
        | "mage_flow_edit_base_lora"
        | "mlx_mage"
        | "candle_mage"
        | "mlx_mage_finetuned"
        | "candle_mage_finetuned"
        | "mage_finetuned" => Some("Mage-Flow"),
        "bernini" | "bernini_image" | "bernini_renderer" | "mlx_bernini" | "candle_bernini" => {
            Some("Bernini")
        }
        "krea_realtime" | "krea_realtime_14b" | "mlx_krea_realtime" | "candle_krea_realtime" => {
            Some("Krea Realtime")
        }
        "svd"
        | "svd_xt"
        | "svd_video"
        | "video_svd"
        | "mlx_svd"
        | "candle_svd"
        | "stable_video_diffusion" => Some("Stable Video Diffusion"),
        "aura_sr" | "aura_sr_v2" | "aurasr" | "aurasr_v2" => Some("AuraSR"),
        _ => None,
    }
}

pub fn retired_model_detail(identity: &str) -> Option<String> {
    let family = retired_model_family(identity)?;
    Some(format!(
        "'{identity}' uses {family}, which is no longer supported. Choose a supported model from the catalog."
    ))
}

pub fn retired_model_entry(entry: &serde_json::Map<String, serde_json::Value>) -> Option<&str> {
    [
        "id",
        "family",
        "adapter",
        "baseModel",
        "engineModel",
        "providerModel",
        "sourceFamily",
    ]
    .into_iter()
    .filter_map(|key| entry.get(key).and_then(serde_json::Value::as_str))
    .find(|identity| retired_model_family(identity).is_some())
}
pub const SCAIL2: &str = "scail2";
pub const SENSENOVA_U1: &str = "sensenova-u1";

/// Exact spelling aliases shared by all family vocabularies. Model variants such as FLUX.2
/// klein/dev and Qwen 2.1 remain distinct identities; this is never an architecture-compatibility
/// table. Broader file/repository-name heuristics remain target-specific.
pub fn exact_identity(value: &str) -> Option<&'static str> {
    match value.trim().to_ascii_lowercase().replace('_', "-").as_str() {
        "flux" => Some(FLUX),
        "flux2" | "flux-2" | "flux.2" => Some(FLUX2),
        "flux3" => Some(FLUX3),
        "chroma" => Some(CHROMA),
        "krea2" | "krea-2" => Some(KREA_2),
        "krea-realtime" => Some(KREA_REALTIME),
        "mageflow" | "mage-flow" => Some(MAGE_FLOW),
        "boogu" | "boogu-image" => Some(BOOGU),
        "mossimage" | "moss-image" => Some(MOSS_IMAGE),
        "minimaxh3" | "minimax-h3" => Some(MINIMAX_H3),
        "minimaxh3image" | "minimax-h3-image" => Some(MINIMAX_H3_IMAGE),
        "qwenimage" | "qwen-image" => Some(QWEN_IMAGE),
        "qwen-image-2-1" | "qwen-image-2.1" => Some(QWEN_IMAGE_2_1),
        "wan" | "wan-video" => Some(WAN_VIDEO),
        "ltx" | "ltx-video" => Some(LTX_VIDEO),
        "mochi" => Some(MOCHI),
        "sdxl" | "stable diffusion xl" | "stablediffusionxl" => Some(SDXL),
        "sd3" => Some(SD3),
        "sd1" | "sd1.5" => Some(SD1_5),
        "zimage" | "z-image" => Some(Z_IMAGE),
        "anima" => Some(ANIMA),
        "ideogram" => Some(IDEOGRAM),
        "ideogram-4-6-dev"
        | "ideogram-4.6-dev"
        | "ideogram4.6-dev"
        | "ideogram-ai/ideogram-4.6-dev" => Some(IDEOGRAM_4_6_DEV),
        "iris" => Some(IRIS),
        "lens" => Some(LENS),
        "kolors" => Some(KOLORS),
        "svd" => Some(SVD),
        "bernini" => Some(BERNINI),
        "scail2" => Some(SCAIL2),
        "sensenova-u1" => Some(SENSENOVA_U1),
        _ => None,
    }
}

/// Canonical stored family identity, preserving unknown/custom families.
pub fn canonical(value: &str) -> String {
    exact_identity(value)
        .map(str::to_owned)
        .unwrap_or_else(|| normalized(value))
}

/// Normalized comparison spelling. The stored Krea identity remains `krea_2`.
pub(crate) fn normalized(value: &str) -> String {
    let normalized = value.trim().to_ascii_lowercase().replace('_', "-");
    match normalized.as_str() {
        "krea2" => "krea-2".to_owned(),
        _ => normalized,
    }
}

/// Conservative diffusers class-name aliases. Directory-specific config checks remain with callers.
pub fn diffusers_class_name_to_family(class_name: &str) -> Option<String> {
    let normalized = class_name.trim();
    let lower = normalized.to_ascii_lowercase();
    match lower.as_str() {
        "zimagepipeline"
        | "zimageimg2imgpipeline"
        | "zimageturbopipeline"
        | "zimageturboimg2imgpipeline" => Some(Z_IMAGE.to_owned()),
        "qwenimagepipeline" | "qwenimageimg2imgpipeline" | "qwenimageeditpipeline" => {
            Some(QWEN_IMAGE.to_owned())
        }
        "lenspipeline" => Some(LENS.to_owned()),
        "booguimagepipeline" | "boogupipeline" => Some(BOOGU.to_owned()),
        // Directory detection additionally validates transformer/config.json before accepting this
        // family; this mapping is also used by callers that already hold a trusted class name.
        "mageflowpipeline" => Some(MAGE_FLOW.to_owned()),
        // Anima (epic 10512). Its diffusers modular pipeline (`AnimaModularPipeline`) is the
        // `model_index.json` `_class_name` a diffusers-format Anima export would carry.
        "animamodularpipeline" => Some(ANIMA.to_owned()),
        "fluxpipeline" | "fluximg2imgpipeline" | "fluxinpaintpipeline" => Some(FLUX.to_owned()),
        "chromapipeline" | "chromaimg2imgpipeline" => Some(CHROMA.to_owned()),
        "kolorspipeline" | "kolorsimg2imgpipeline" => Some(KOLORS.to_owned()),
        "wanpipeline" | "wani2vpipeline" | "wantext2videopipeline" => Some(WAN_VIDEO.to_owned()),
        "ltxpipeline" | "ltxvideopipeline" | "ltximagetovideopipeline" => {
            Some(LTX_VIDEO.to_owned())
        }
        "stablediffusion3pipeline"
        | "stablediffusion3img2imgpipeline"
        | "stablediffusion3inpaintpipeline" => Some(SD3.to_owned()),
        "stablediffusionpipeline" | "stablediffusionimg2imgpipeline" => Some(SD1_5.to_owned()),
        "stablediffusionxlpipeline" | "stablediffusionxlimg2imgpipeline" => Some(SDXL.to_owned()),
        _ => None,
    }
}

/// Checkpoint descriptors first preserve explicit canonical identities and generation aliases.
/// Broad class/path heuristics are fallback evidence only; loader admission remains separate.
pub(crate) fn checkpoint_descriptor_family(value: &str) -> Option<String> {
    if let Some(family) = exact_identity(value) {
        return Some(family.to_owned());
    }
    let lower = value.to_ascii_lowercase();
    for (needle, family) in [
        // MiniMax-H3-Image (SW-7100): `MiniMaxH3ImageTransformer2DModel` /
        // `AutoencoderKLMiniMaxH3Image` contain `minimaxh3`, so the image family's needles come
        // before H3's or every H3-Image descriptor would read as an H3 video checkpoint.
        ("minimaxh3image", MINIMAX_H3_IMAGE),
        ("minimax_h3_image", MINIMAX_H3_IMAGE),
        ("minimax-h3-image", MINIMAX_H3_IMAGE),
        // MiniMax-H3's diffusers `_class_name` (`MiniMaxH3Transformer3DModel`, sc-26680). First so
        // no broader needle below can claim it.
        ("minimaxh3", MINIMAX_H3),
        ("minimax_h3", MINIMAX_H3),
        ("minimax-h3", MINIMAX_H3),
        ("stable diffusion xl", SDXL),
        ("stablediffusionxl", SDXL),
        ("sdxl", SDXL),
        ("qwenimage", QWEN_IMAGE),
        ("qwen_image", QWEN_IMAGE),
        ("qwen-image", QWEN_IMAGE),
        ("flux2", FLUX2),
        ("flux.2", FLUX2),
        ("flux", FLUX),
        ("wan", WAN_VIDEO),
        ("z_image", Z_IMAGE),
        ("z-image", Z_IMAGE),
        ("booguimage", BOOGU),
        ("boogu_image", BOOGU),
        ("boogu-image", BOOGU),
        ("lenstransformer", LENS),
        ("mageflow", MAGE_FLOW),
        ("mage_flow", MAGE_FLOW),
        ("mage-flow", MAGE_FLOW),
        ("krea", KREA_2),
        ("ltx", LTX_VIDEO),
        ("ideogram", IDEOGRAM),
        ("anima", ANIMA),
        ("cosmos", ANIMA),
    ] {
        if lower.contains(needle) {
            return Some(family.to_owned());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_descriptor_identities_precede_ambiguous_substring_evidence() {
        for (label, expected) in [
            ("qwen-image-2-1", QWEN_IMAGE_2_1),
            ("QWEN_IMAGE_2_1", QWEN_IMAGE_2_1),
            ("krea-realtime", KREA_REALTIME),
            ("krea_2", KREA_2),
        ] {
            assert_eq!(
                checkpoint_descriptor_family(label).as_deref(),
                Some(expected)
            );
        }
        assert_eq!(
            checkpoint_descriptor_family("QwenImageTransformer2DModel").as_deref(),
            Some(QWEN_IMAGE)
        );
        assert_eq!(
            checkpoint_descriptor_family("MiniMaxH3Transformer3DModel").as_deref(),
            Some(MINIMAX_H3)
        );
        // SW-7100: the image family's class names contain `minimaxh3` and must not read as H3.
        for label in [
            "MiniMaxH3ImageTransformer2DModel",
            "AutoencoderKLMiniMaxH3Image",
            "minimax_h3_image",
            "minimax-h3-image",
        ] {
            assert_eq!(
                checkpoint_descriptor_family(label).as_deref(),
                Some(MINIMAX_H3_IMAGE),
                "{label}"
            );
        }
        assert_eq!(exact_identity("minimax_h3_image"), Some(MINIMAX_H3_IMAGE));
        assert_eq!(canonical("MiniMax_H3_Image"), MINIMAX_H3_IMAGE);
        assert_eq!(
            checkpoint_descriptor_family("unrecognized architecture"),
            None
        );
    }
}
