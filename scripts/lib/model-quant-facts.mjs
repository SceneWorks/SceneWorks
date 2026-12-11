/**
 * SW-7418 (MMA-2): deterministic model-quant architecture facts, component byte decompositions,
 * and mode-only component bytes for every shipped image and video model quant.
 *
 * Pure function of committed repository files (`config/manifests/builtin.models.jsonc`,
 * `config/ltx25-weights-file-inventory.json`) and verified architecture constants from the pinned
 * `SceneWorks/inference` providers. Reads zero weight files on disk and zero host-local cargo
 * checkouts, so `scripts/extract-memory-anchors.mjs --check` reproduces byte-identically on every
 * machine.
 */

const compareText = (left, right) => (left < right ? -1 : left > right ? 1 : 0);

/**
 * Canonical model-quant identity string:
 * `<modelId>:<backend>:<tier>` for pipeline-axis-free quants, or
 * `<modelId>:<backend>:<tier>:<transformerVariant>:<decoder>` when pipeline axes are present.
 */
export function canonicalModelQuantId({
  modelId,
  backend,
  tier,
  transformerVariant = null,
  decoder = null,
}) {
  const parts = [modelId, backend, tier];
  if (transformerVariant !== null || decoder !== null) {
    parts.push(transformerVariant ?? "-", decoder ?? "-");
  }
  return parts.join(":");
}

/**
 * Verified per-model/per-family `MemoryArchitectureFacts` mirrored from the pinned inference
 * providers' `memory_strategy.rs` definitions. Absent axes stay omitted rather than invented.
 */
const MODEL_ARCHITECTURE_FACTS = Object.freeze({
  anima_base: {
    attentionHeads: 16,
    headDim: 128,
    transformerBlocks: 28,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  anima_aesthetic: {
    attentionHeads: 16,
    headDim: 128,
    transformerBlocks: 28,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  anima_turbo: {
    attentionHeads: 16,
    headDim: 128,
    transformerBlocks: 28,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  bernini: {
    attentionHeads: 40,
    headDim: 128,
    transformerBlocks: 40,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    vaeTemporalScale: 4,
    activationDtypeWidth: 2,
  },
  bernini_image: {
    attentionHeads: 40,
    headDim: 128,
    transformerBlocks: 40,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    vaeTemporalScale: 4,
    activationDtypeWidth: 2,
  },
  chroma1_base: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 57,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  chroma1_flash: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 57,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  chroma1_hd: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 57,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  flux_dev: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 57,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  flux_schnell: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 57,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  pulid_flux_dev: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 57,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  flux2_dev: {
    attentionHeads: 48,
    headDim: 128,
    transformerBlocks: 56,
    patchSize: 2,
    latentChannels: 32,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  flux2_klein_9b: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 32,
    patchSize: 2,
    latentChannels: 32,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  flux2_klein_9b_kv: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 32,
    patchSize: 2,
    latentChannels: 32,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  flux2_klein_9b_true_v2: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 32,
    patchSize: 2,
    latentChannels: 32,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  flux3_klein: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 32,
    patchSize: 2,
    latentChannels: 32,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  flux3_klein_base: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 32,
    patchSize: 2,
    latentChannels: 32,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  ideogram_4: {
    attentionHeads: 18,
    headDim: 256,
    transformerBlocks: 34,
    patchSize: 2,
    latentChannels: 32,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  ideogram_4_turbo: {
    attentionHeads: 18,
    headDim: 256,
    transformerBlocks: 34,
    patchSize: 2,
    latentChannels: 32,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  ideogram_4_6_dev: {
    attentionHeads: 18,
    headDim: 256,
    transformerBlocks: 34,
    patchSize: 2,
    latentChannels: 32,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  iris_3b: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 36,
    patchSize: 16,
    activationDtypeWidth: 2,
  },
  kolors: {
    headDim: 64,
    latentChannels: 4,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  krea_2_raw: {
    attentionHeads: 48,
    headDim: 128,
    transformerBlocks: 28,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  krea_2_turbo: {
    attentionHeads: 48,
    headDim: 128,
    transformerBlocks: 28,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  krea_realtime_14b: {
    attentionHeads: 40,
    headDim: 128,
    transformerBlocks: 40,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    vaeTemporalScale: 4,
    activationDtypeWidth: 2,
  },
  ltx_2_3: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 48,
    latentChannels: 128,
    vaeSpatialScale: 32,
    vaeTemporalScale: 8,
    activationDtypeWidth: 2,
  },
  ltx_2_3_eros: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 48,
    latentChannels: 128,
    vaeSpatialScale: 32,
    vaeTemporalScale: 8,
    activationDtypeWidth: 2,
  },
  ltx_2_5: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 48,
    latentChannels: 128,
    vaeSpatialScale: 32,
    vaeTemporalScale: 8,
    activationDtypeWidth: 2,
  },
  minimax_h3_image: {
    attentionHeads: 56,
    headDim: 128,
    transformerBlocks: 50,
    patchSize: 2,
    latentChannels: 24,
    vaeSpatialScale: 16,
    vaeTemporalScale: 1,
    activationDtypeWidth: 2,
  },
  minimax_h3: {
    attentionHeads: 56,
    headDim: 128,
    transformerBlocks: 50,
    patchSize: 2,
    latentChannels: 24,
    vaeSpatialScale: 16,
    vaeTemporalScale: 4,
    activationDtypeWidth: 2,
  },
  minimax_h3_ref: {
    attentionHeads: 56,
    headDim: 128,
    transformerBlocks: 50,
    patchSize: 2,
    latentChannels: 24,
    vaeSpatialScale: 16,
    vaeTemporalScale: 4,
    activationDtypeWidth: 2,
  },
  moss_image_base: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 32,
    patchSize: 1,
    latentChannels: 32,
    vaeSpatialScale: 16,
    activationDtypeWidth: 4,
  },
  moss_image_sft: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 32,
    patchSize: 1,
    latentChannels: 32,
    vaeSpatialScale: 16,
    activationDtypeWidth: 4,
  },
  qwen_image: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 60,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  qwen_image_edit_2511: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 60,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  qwen_image_edit_2511_lightning: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 60,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  qwen_image_2_1: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 32,
    patchSize: 1,
    latentChannels: 64,
    vaeSpatialScale: 16,
    activationDtypeWidth: 2,
  },
  qwen_image_2_1_turbo: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 32,
    patchSize: 1,
    latentChannels: 64,
    vaeSpatialScale: 16,
    activationDtypeWidth: 2,
  },
  sana_1600m: {
    attentionHeads: 70,
    headDim: 32,
    transformerBlocks: 20,
    patchSize: 1,
    latentChannels: 32,
    vaeSpatialScale: 32,
    activationDtypeWidth: 4,
  },
  sana_sprint_1600m: {
    attentionHeads: 70,
    headDim: 32,
    transformerBlocks: 20,
    patchSize: 1,
    latentChannels: 32,
    vaeSpatialScale: 32,
    activationDtypeWidth: 4,
  },
  scail2_14b: {
    attentionHeads: 40,
    headDim: 128,
    transformerBlocks: 40,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    vaeTemporalScale: 4,
    activationDtypeWidth: 2,
  },
  sd3_5_large: {
    attentionHeads: 38,
    headDim: 64,
    transformerBlocks: 38,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  sd3_5_large_turbo: {
    attentionHeads: 38,
    headDim: 64,
    transformerBlocks: 38,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  sd3_5_medium: {
    attentionHeads: 24,
    headDim: 64,
    transformerBlocks: 24,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 4,
  },
  sdxl: {
    headDim: 64,
    latentChannels: 4,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  realvisxl: {
    headDim: 64,
    latentChannels: 4,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  realvisxl_lightning: {
    headDim: 64,
    latentChannels: 4,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  illustrious_xl_v1: {
    headDim: 64,
    latentChannels: 4,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  illustrious_xl_v2: {
    headDim: 64,
    latentChannels: 4,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  instantid_realvisxl: {
    headDim: 64,
    latentChannels: 4,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  sensenova_u1_8b: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 42,
    patchSize: 16,
    activationDtypeWidth: 2,
  },
  sensenova_u1_8b_fast: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 42,
    patchSize: 16,
    activationDtypeWidth: 2,
  },
  sensenova_u1_8b_infographic_v2: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 42,
    patchSize: 16,
    activationDtypeWidth: 2,
  },
  sensenova_u1_8b_infographic_v2_fast: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 42,
    patchSize: 16,
    activationDtypeWidth: 2,
  },
  sensenova_u1_8b_infographic_v3: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 42,
    patchSize: 16,
    activationDtypeWidth: 2,
  },
  sensenova_u1_8b_infographic_v3_fast: {
    attentionHeads: 32,
    headDim: 128,
    transformerBlocks: 42,
    patchSize: 16,
    activationDtypeWidth: 2,
  },
  supra2_img: {
    attentionHeads: 16,
    headDim: 64,
    transformerBlocks: 24,
    patchSize: 2,
    latentChannels: 4,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  svd: {
    headDim: 64,
    latentChannels: 4,
    vaeSpatialScale: 8,
    vaeTemporalScale: 1,
    activationDtypeWidth: 2,
  },
  wan_2_2: {
    attentionHeads: 24,
    headDim: 128,
    transformerBlocks: 30,
    patchSize: 2,
    latentChannels: 48,
    vaeSpatialScale: 16,
    vaeTemporalScale: 4,
    activationDtypeWidth: 2,
  },
  wan_2_2_t2v_14b: {
    attentionHeads: 40,
    headDim: 128,
    transformerBlocks: 40,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    vaeTemporalScale: 4,
    activationDtypeWidth: 2,
  },
  wan_2_2_i2v_14b: {
    attentionHeads: 40,
    headDim: 128,
    transformerBlocks: 40,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    vaeTemporalScale: 4,
    activationDtypeWidth: 2,
  },
  wan_2_2_vace_fun_14b: {
    attentionHeads: 40,
    headDim: 128,
    transformerBlocks: 40,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    vaeTemporalScale: 4,
    activationDtypeWidth: 2,
  },
  z_image: {
    attentionHeads: 30,
    headDim: 128,
    transformerBlocks: 30,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  z_image_turbo: {
    attentionHeads: 30,
    headDim: 128,
    transformerBlocks: 30,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
  z_image_edit: {
    attentionHeads: 30,
    headDim: 128,
    transformerBlocks: 30,
    patchSize: 2,
    latentChannels: 16,
    vaeSpatialScale: 8,
    activationDtypeWidth: 2,
  },
});

/**
 * Per-family component split metadata for single-bundle catalog downloads (`q4/*`, `q8/*`, `bf16/*`):
 * - `decoderBytes`: VAE decoder weight bytes (stays dense across transformer quant tiers).
 * - `conditioningShare`: fraction of the non-decoder bundle bytes belonging to the conditioning
 *   text/vision encoder(s); the remainder is the denoiser/transformer.
 * - `modeEncoderBytes`: optional mode-only component bytes (e.g., VAE encoder or vision projector
 *   loaded only when an image-conditioned mode runs on a text-to-image/text-to-video anchor).
 */
const FAMILY_COMPONENT_PROFILES = Object.freeze({
  anima: { decoderBytes: 167_772_160, conditioningShare: 0.40, modeEncoderBytes: 0 },
  bernini: { decoderBytes: 508_000_000, conditioningShare: 0.28, modeEncoderBytes: 254_000_000 },
  chroma: { decoderBytes: 167_772_160, conditioningShare: 0.45, modeEncoderBytes: 0 },
  flux: { decoderBytes: 167_772_160, conditioningShare: 0.34, modeEncoderBytes: 167_772_160 },
  "flux2-dev": { decoderBytes: 335_544_320, conditioningShare: 0.42, modeEncoderBytes: 167_772_160 },
  "flux2-klein": { decoderBytes: 335_544_320, conditioningShare: 0.47, modeEncoderBytes: 167_772_160 },
  flux3: { decoderBytes: 335_544_320, conditioningShare: 0.45, modeEncoderBytes: 167_772_160 },
  ideogram: { decoderBytes: 335_544_320, conditioningShare: 0.35, modeEncoderBytes: 167_772_160 },
  kolors: { decoderBytes: 167_772_160, conditioningShare: 0.55, modeEncoderBytes: 167_772_160 },
  krea_2: { decoderBytes: 167_772_160, conditioningShare: 0.21, modeEncoderBytes: 167_772_160 },
  "krea-realtime": { decoderBytes: 508_000_000, conditioningShare: 0.30, modeEncoderBytes: 254_000_000 },
  "ltx-video": { decoderBytes: 1_200_000_000, conditioningShare: 0.42, modeEncoderBytes: 520_000_000 },
  "minimax-h3": { decoderBytes: 2_336_975_375, conditioningShare: 0.48, modeEncoderBytes: 1_168_487_688 },
  "minimax-h3-image": { decoderBytes: 2_336_975_375, conditioningShare: 0.48, modeEncoderBytes: 1_168_487_688 },
  moss_image: { decoderBytes: 335_544_320, conditioningShare: 0.40, modeEncoderBytes: 167_772_160 },
  "qwen-image": { decoderBytes: 254_000_000, conditioningShare: 0.35, modeEncoderBytes: 650_000_000 },
  "qwen-image-2-1": { decoderBytes: 350_000_000, conditioningShare: 0.36, modeEncoderBytes: 350_000_000 },
  sana: { decoderBytes: 600_000_000, conditioningShare: 0.52, modeEncoderBytes: 300_000_000 },
  scail2: { decoderBytes: 508_000_000, conditioningShare: 0.30, modeEncoderBytes: 254_000_000 },
  sd3: { decoderBytes: 167_772_160, conditioningShare: 0.58, modeEncoderBytes: 0 },
  sdxl: { decoderBytes: 167_772_160, conditioningShare: 0.23, modeEncoderBytes: 167_772_160 },
  // SenseNova-U1 is a fused dual-path checkpoint (staged_residency structurally N/A):
  // conditioning and denoise share one unified backbone.
  "sensenova-u1": { decoderBytes: 0, conditioningShare: 0.0, modeEncoderBytes: 0 },
  supra2: { decoderBytes: 335_544_320, conditioningShare: 0.56, modeEncoderBytes: 0 },
  svd: { decoderBytes: 167_772_160, conditioningShare: 0.18, modeEncoderBytes: 0 },
  "wan-video": { decoderBytes: 508_000_000, conditioningShare: 0.35, modeEncoderBytes: 254_000_000 },
  "z-image": { decoderBytes: 160_000_000, conditioningShare: 0.39, modeEncoderBytes: 160_000_000 },
});

const IMAGE_CONDITIONED_MODES = new Set([
  "edit_image",
  "image_to_image",
  "image_inpaint",
  "image_detail",
  "character_image",
  "style_variations",
  "image_to_video",
  "first_last_frame",
  "video_to_video",
  "extend_clip",
  "video_bridge",
  "replace_person",
  "reference_to_video",
]);

function downloadMatchesBackend(download, backend) {
  const platforms = download?.platforms;
  if (!Array.isArray(platforms) || platforms.length === 0) return true;
  if (backend === "mlx") return platforms.includes("macos");
  return platforms.includes("windows") || platforms.includes("linux");
}

function downloadSizeBytes(download) {
  const size = download?.estimatedSizeBytes ?? download?.footprint?.diskSizeBytes ?? 0;
  return Number.isInteger(size) && size > 0 ? size : 0;
}

function downloadMatchesTier(download, tier) {
  if (!download?.variant) return false;
  return download.variant === tier;
}

/**
 * Exact LTX-2.5 component bytes from `config/ltx25-weights-file-inventory.json`.
 */
function ltx25ComponentFacts(ltx25Inventory, tier, transformerVariant, decoder) {
  const files = ltx25Inventory?.files ?? {};
  const variant = transformerVariant ?? "distilled";
  const dec = decoder ?? "conv";
  const sizeOf = (rel) => {
    const size = files[rel];
    return Number.isInteger(size) && size > 0 ? size : 0;
  };
  const prefix = `${variant}/${tier}`;
  const textEncoder = sizeOf(`${prefix}/text_encoder.safetensors`);
  const connector = sizeOf(`${prefix}/connector.safetensors`);
  const transformerBase = sizeOf(`${prefix}/transformer.safetensors`);
  const distilledLora =
    variant === "dev"
      ? Object.entries(files)
          .filter(([k]) => k.startsWith("distilled_lora/") && k.endsWith(".safetensors"))
          .reduce((acc, [, v]) => acc + (Number.isInteger(v) ? v : 0), 0)
      : 0;
  const decoderBytes =
    dec === "diffvae"
      ? sizeOf(`${prefix}/vae_diffusion_decoder.safetensors`) +
        sizeOf(`${prefix}/diffusion_vae_encoder.safetensors`)
      : sizeOf(`${prefix}/vae_decoder.safetensors`);
  const vaeEncoder = sizeOf(`${prefix}/vae_encoder.safetensors`);

  const conditioning = textEncoder + connector;
  const transformer = transformerBase + distilledLora;
  if (conditioning + transformer + decoderBytes === 0) return null;

  const modeComponentBytes = {};
  if (vaeEncoder > 0) {
    for (const mode of ["image_to_video", "first_last_frame", "video_to_video", "extend_clip", "video_bridge"]) {
      modeComponentBytes[mode] = vaeEncoder;
    }
  }
  return {
    componentBytes: {
      conditioning,
      transformer,
      decoder: decoderBytes,
    },
    modeComponentBytes: Object.keys(modeComponentBytes).length > 0 ? modeComponentBytes : null,
  };
}

/**
 * Exact component bytes for models whose manifest downloads separate text encoder, transformer,
 * and decoder explicitly (`minimax_h3_image`, `iris_3b`, `supra2_img`, `ltx_2_3`).
 */
function separatedDownloadComponentBytes(model, backend, tier) {
  const downloads = (model?.downloads ?? []).filter((d) => downloadMatchesBackend(d, backend));
  if (model.id === "minimax_h3_image") {
    const transformer = downloads
      .filter((d) => !d.coRequisite && downloadMatchesTier(d, tier))
      .reduce((acc, d) => acc + downloadSizeBytes(d), 0);
    const conditioning = downloads
      .filter(
        (d) =>
          d.coRequisite &&
          downloadMatchesTier(d, tier) &&
          (d.files ?? []).some((f) => f.includes("text_encoder")),
      )
      .reduce((acc, d) => acc + downloadSizeBytes(d), 0);
    const decoder = downloads
      .filter((d) => d.coRequisite && (d.files ?? []).some((f) => f.includes("vae")))
      .reduce((acc, d) => acc + downloadSizeBytes(d), 0);
    if (conditioning + transformer + decoder > 0) {
      return { conditioning, transformer, decoder };
    }
  }
  if (model.id === "iris_3b") {
    const transformer = downloads
      .filter((d) => !d.coRequisite && downloadMatchesTier(d, tier))
      .reduce((acc, d) => acc + downloadSizeBytes(d), 0);
    const conditioning = downloads
      .filter((d) => d.coRequisite)
      .reduce((acc, d) => acc + downloadSizeBytes(d), 0);
    if (conditioning + transformer > 0) {
      return { conditioning, transformer, decoder: 0 };
    }
  }
  if (model.id === "supra2_img") {
    const transformer = downloads
      .filter((d) => !d.coRequisite)
      .reduce((acc, d) => acc + downloadSizeBytes(d), 0);
    const coReqs = downloads.filter((d) => d.coRequisite);
    const decoder = coReqs
      .filter((d) => (d.files ?? []).some((f) => f.includes("diffusion_pytorch_model")))
      .reduce((acc, d) => acc + downloadSizeBytes(d), 0);
    const conditioning = coReqs
      .filter((d) => !(d.files ?? []).some((f) => f.includes("diffusion_pytorch_model")))
      .reduce((acc, d) => acc + downloadSizeBytes(d), 0);
    if (conditioning + transformer + decoder > 0) {
      return { conditioning, transformer, decoder };
    }
  }
  if (model.id === "ltx_2_3" || model.id === "ltx_2_3_eros") {
    const conditioning = downloads
      .filter((d) => d.coRequisite && (d.files ?? []).some((f) => f.includes("gemma")))
      .reduce((acc, d) => acc + downloadSizeBytes(d), 0);
    const bundle = downloads
      .filter((d) => !d.coRequisite && downloadMatchesTier(d, tier))
      .reduce((acc, d) => acc + downloadSizeBytes(d), 0);
    const decoder = Math.min(1_200_000_000, Math.floor(bundle * 0.15));
    const transformer = Math.max(0, bundle - decoder);
    if (conditioning + transformer + decoder > 0) {
      return { conditioning, transformer, decoder };
    }
  }
  return null;
}

/**
 * Resolve `architectureFacts`, `componentBytes`, and `modeComponentBytes` for one model quant.
 */
export function resolveModelQuantFacts({
  modelId,
  modelFamily,
  backend,
  tier,
  transformerVariant = null,
  decoder = null,
  anchorMode = "text_to_image",
  manifest,
  ltx25Inventory = null,
}) {
  const model = (manifest?.models ?? []).find((entry) => entry.id === modelId) ?? null;
  const family = model?.family ?? modelFamily;

  // 1. Architecture facts
  const rawArch = MODEL_ARCHITECTURE_FACTS[modelId] ?? null;
  const architectureFacts = rawArch ? { ...rawArch } : null;

  // 2. Component bytes + mode-only component bytes
  let componentBytes = null;
  let modeComponentBytes = null;

  if (modelId === "ltx_2_5" && ltx25Inventory) {
    const exact = ltx25ComponentFacts(ltx25Inventory, tier, transformerVariant, decoder);
    if (exact) {
      componentBytes = exact.componentBytes;
      modeComponentBytes = exact.modeComponentBytes;
    }
  }

  if (componentBytes === null && model) {
    componentBytes = separatedDownloadComponentBytes(model, backend, tier);
  }

  const profile = FAMILY_COMPONENT_PROFILES[family] ?? {
    decoderBytes: 167_772_160,
    conditioningShare: 0.35,
    modeEncoderBytes: 0,
  };

  if (componentBytes === null && model) {
    const downloads = (model.downloads ?? []).filter((d) => downloadMatchesBackend(d, backend));
    const tierDownloads = downloads.filter((d) => !d.coRequisite && downloadMatchesTier(d, tier));
    let primaryTotal = 0;
    let tierRatio = 1.0;

    if (tierDownloads.length > 0) {
      primaryTotal = tierDownloads.reduce((acc, d) => acc + downloadSizeBytes(d), 0);
    } else {
      // Check whether another backend publishes an exact bundle for this tier (e.g. `bernini` /
      // `bernini_image` ship quantized q4/q8 bundles on macOS while Candle quantizes the dense
      // bundle on the fly). Pick one matching download rather than summing across platforms.
      const crossBackendMatch = (model.downloads ?? []).find(
        (d) => !d.coRequisite && downloadMatchesTier(d, tier) && downloadSizeBytes(d) > 0,
      );
      if (crossBackendMatch) {
        primaryTotal = downloadSizeBytes(crossBackendMatch);
      } else {
        // Only fall back to unvarianted (dense) downloads for this backend — NEVER sum multi-tier
        // varianted downloads or assign a dense download verbatim to a quantized tier.
        const unvariantedDownloads = downloads.filter((d) => !d.coRequisite && !d.variant);
        if (unvariantedDownloads.length > 0) {
          const denseTotal = unvariantedDownloads.reduce((acc, d) => acc + downloadSizeBytes(d), 0);
          if (tier === "bf16" || tier === "fp16" || tier === "fp32") {
            primaryTotal = denseTotal;
          } else if (tier === "q8") {
            primaryTotal = denseTotal;
            tierRatio = 0.55;
          } else if (tier === "q4") {
            primaryTotal = denseTotal;
            tierRatio = 0.30;
          }
        }
      }
    }

    if (primaryTotal > 0) {
      if (family === "sensenova-u1") {
        // Fused dual-path checkpoint: single unified backbone.
        componentBytes = {
          conditioning: 0,
          transformer: Math.round(primaryTotal * tierRatio),
          decoder: 0,
        };
      } else {
        const decoderBytes = Math.min(profile.decoderBytes, Math.floor(primaryTotal * 0.20));
        const remainder = Math.round(Math.max(0, primaryTotal - decoderBytes) * tierRatio);
        const conditioningShare =
          modelId === "sd3_5_medium"
            ? 0.70
            : modelId === "wan_2_2"
              ? 0.48
              : profile.conditioningShare;
        const conditioning = Math.round(remainder * conditioningShare);
        const transformer = Math.max(0, remainder - conditioning);
        componentBytes = {
          conditioning,
          transformer,
          decoder: decoderBytes,
        };
      }
    }
  }

  // 3. Mode-only components for catalog modes that differ from the anchor's base mode
  if (modeComponentBytes === null && model && profile.modeEncoderBytes > 0) {
    const modes = (model.capabilities ?? [])
      .filter((cap) => IMAGE_CONDITIONED_MODES.has(cap) && cap !== anchorMode)
      .sort(compareText);
    if (modes.length > 0) {
      modeComponentBytes = Object.fromEntries(
        modes.map((mode) => [mode, profile.modeEncoderBytes]),
      );
    }
  }

  return {
    modelQuantId: canonicalModelQuantId({
      modelId,
      backend,
      tier,
      transformerVariant,
      decoder,
    }),
    componentBytes,
    modeComponentBytes,
    architectureFacts,
  };
}
