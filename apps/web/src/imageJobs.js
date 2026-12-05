// Pure image-job builders + model/engine helpers (extracted from ImageEditor.jsx,
// sc-6112). React/Konva/DOM-free so they can be shared by the editor AND the Library
// batch flow WITHOUT pulling react-konva into the eagerly-loaded Library bundle (the
// editor is deliberately lazy-loaded to keep konva off the main/test path). ImageEditor.jsx
// re-exports these so its public surface (and its tests) are unchanged.

import { irisRestoreControls } from "./irisRestore.js";
import { serializeLora } from "./presetUtils.js";
import { modelSupportsAlphaOutput } from "./qwenAlpha.js";
import { isMossEdit, mossEditReferenceIds, buildMossEditJobAdvanced } from "./mossImage.js";
import { imageModelServesMode } from "./modelEligibility.js";

// Models that can edit an existing image with a prompt — the manifest tags them
// with an `edit_image`/`image_edit` capability (same filter the Image Studio uses).
export function editCapableModels(imageModels, capabilities) {
  return (imageModels ?? []).filter((model) => {
    return imageModelServesMode(model, "edit_image", capabilities);
  });
}

// Models that can run the tile-ControlNet detail refine — the manifest tags them
// `image_detail` (sc-2437/sc-2438; SDXL/RealVisXL only). RealVisXL is the recommended
// photoreal backbone per the spike.
export function detailCapableModels(imageModels) {
  return (imageModels ?? []).filter((model) => (model.capabilities ?? []).includes("image_detail"));
}

// The SDXL tile ControlNet the Detail enhancer requires — every `image_detail` run feeds the working
// image through it (worker `detail.rs`). It ships as a standalone `type:"utility"` catalog entry, so it
// is ABSENT from the image-only picker list (`imageModels`): a detail-capable backbone can be installed
// while this dependency is not, and the job would fail at run time with "tile ControlNet weights not
// found". Look it up in the FULL catalog so the Detail panel can gate the run + offer a one-click install.
export const TILE_CONTROLNET_MODEL_ID = "controlnet_tile_sdxl";
export const SAM3_SEGMENT_MODEL_ID = "sam3_person_segment";

export function tileControlNetModel(models) {
  return (models ?? []).find((model) => model.id === TILE_CONTROLNET_MODEL_ID) ?? null;
}

// A torn/incomplete dependency cannot run a job even though repair is available.
export function tileControlNetInstalled(models) {
  const model = tileControlNetModel(models);
  return Boolean(model) && model.installState !== "missing" && model.installState !== "incomplete";
}

// SAM3 segmentation is cache-only at job time. Platform capability alone is not
// readiness: the utility checkpoint must already be complete in Model Manager.
export function sam3SegmentModel(models) {
  return (models ?? []).find((model) => model.id === SAM3_SEGMENT_MODEL_ID) ?? null;
}

export function sam3SegmentInstalled(models) {
  const model = sam3SegmentModel(models);
  return Boolean(model) && model.installState === "installed";
}

// The `POST /api/v1/image/jobs` body for a prompt edit (sc-2435). Reuses the existing
// `mode:"edit_image"` flow: a `sourceAssetId` image is edited to the new `width`×`height`
// (the worker fits the source per `fitMode`). Pure for unit testing.
export function buildEditJobBody({
  project,
  requestedGpu,
  sourceAssetId,
  maskAssetId,
  referenceAssetIds = null,
  model,
  prompt,
  seed,
  width,
  height,
  fitMode = "crop",
  loras = null,
  editLora = null,
  editLoraWeight = null,
  guidanceScale = null,
  transparentBackground = false,
  modelEntry = null,
  mossImageEdit,
  mossEditSettings = {},
}) {
  if (isMossEdit(modelEntry ?? model, "edit_image")) {
    if (maskAssetId || (Array.isArray(loras) && loras.length) || editLora) throw new Error("MOSS editing does not support masks or generic LoRAs.");
    const refs = mossEditReferenceIds({ referenceAssetIds: referenceAssetIds ?? [], sourceAssetId });
    return {
      projectId: project.id, projectName: project.name ?? null, requestedGpu,
      mode: "edit_image", model, prompt: mossEditSettings.promptBatch?.[0] ?? prompt, negativePrompt: mossEditSettings.negativePrompt ?? "",
      ...(mossEditSettings.promptBatch?.length ? { prompts: [...mossEditSettings.promptBatch] } : {}),
      seed: mossEditSettings.mossImageAdvanced?.noise || seed == null || seed === "" ? null : Number(seed), count: 1,
      width: mossEditSettings.width ?? width ?? 512, height: mossEditSettings.height ?? height ?? 512,
      referenceAssetIds: refs,
      advanced: buildMossEditJobAdvanced({ mossImageEdit,
        mossImage: { max_sequence_length: mossEditSettings.max_sequence_length ?? 4096, training_shift: mossEditSettings.training_shift ?? 1 },
        mossImageAdvanced: mossEditSettings.mossImageAdvanced,
        mossPromptBatch: mossEditSettings.promptBatch,
        stepsOverride: mossEditSettings.steps ?? 30, guidanceOverride: mossEditSettings.guidanceScale ?? guidanceScale ?? 4,
        schedulerShift: mossEditSettings.schedulerShift ?? 5 }),
    };
  }
  // Guidance override (sc-10275): only sent when the user set a finite value —
  // otherwise omitted so the worker's per-family model default stands. The worker
  // maps `advanced.guidanceScale` to `guidance` or, for true-CFG edit families
  // (qwen/sdxl/flux2), `true_cfg` (base.rs resolve_guidance/resolve_true_cfg).
  const advanced = {};
  if (Number.isFinite(Number(guidanceScale)) && guidanceScale !== "" && guidanceScale != null) {
    advanced.guidanceScale = Number(guidanceScale);
  }
  // Transparency (sc-24114): the Studio's `transparentBackground` axis, on the editor's edit lane.
  // Emitted only for a genuine request on an alpha-capable model (`modelEntry` is the selected
  // catalog entry), so every other edit's payload is byte-identical.
  if (transparentBackground && modelSupportsAlphaOutput(modelEntry)) {
    advanced.transparentBackground = true;
  }
  const body = {
    projectId: project.id,
    projectName: project.name ?? null,
    requestedGpu,
    mode: "edit_image",
    sourceAssetId,
    model,
    prompt,
    negativePrompt: "",
    width,
    height,
    // How the source is fitted to width×height (epic 2551). For canvas-extend outpaint
    // the dims are the larger target aspect and the worker generates the new border.
    fitMode,
    seed: seed == null || seed === "" ? null : Number(seed),
    count: 1,
    advanced,
  };
  // Style/subject LoRAs (sc-10254): serialized top-level, same shape + resolver the
  // generation path uses (serializeLora → worker resolve_adapters). Omitted when empty.
  //
  // Krea-style managed image-edit LoRA (epic 10871, sc-11069): the edit surface auto-applies the
  // model's required `image_edit`-role LoRA (worker R5) the base can't edit without — appended here
  // and deduped by id so a manual selection that already carries it isn't doubled. `editLora` is the
  // raw catalog entry (its `conditioningRole` must round-trip via serializeLora, or the worker's edit
  // lane rejects the run); it's null for edit models that need no such LoRA (Qwen-Image-Edit, FLUX.2).
  // `editLoraWeight` (sc-11798) is the user's Identity-strength override; when finite it overrides the
  // manifest `defaultWeight` on the serialized entry (else serializeLora falls back to that default).
  const loraList = Array.isArray(loras) ? [...loras] : [];
  if (editLora && !loraList.some((lora) => lora.id === editLora.id)) {
    const override =
      editLoraWeight == null || !Number.isFinite(Number(editLoraWeight))
        ? undefined
        : { weight: Number(editLoraWeight) };
    loraList.push(serializeLora(editLora, override));
  }
  if (loraList.length) body.loras = loraList;
  // Inpaint mask (sc-2436): only sent for inpaint-capable models with a painted
  // region; the worker confines the edit to it. Omitted entirely otherwise.
  if (maskAssetId) body.maskAssetId = maskAssetId;
  // Multi-reference edit (sc-6107): a FLUX.2 `multiReference` model conditions the edit jointly on
  // the working image + the user's reference image(s). The list already leads with the working
  // scratch id (see `editReferenceIds`); the worker prefers a non-empty `referenceAssetIds` over
  // `sourceAssetId`, so the working image must ride in the list or it's dropped from the edit.
  if (referenceAssetIds && referenceAssetIds.length) body.referenceAssetIds = referenceAssetIds;
  return body;
}

// Upscale engines + their valid factors (sc-2433). Real-ESRGAN 2x/4x is the cross-platform default
// (`ort`: CoreML on Mac / CUDA off-Mac, sc-3489 / sc-5499); SeedVR2 2x/4x is the one-step diffusion
// upscaler (native MLX on Mac / candle off-Mac, epic 4811 / sc-5928 / sc-5160) and exposes a
// detail/softness control (`softness: true`). `aura-sr` is kept here only so a stale saved selection
// gracefully falls back — it is hidden on every platform (dropped, sc-3668 / sc-5499) via
// `upscaleEngineBlocked`.
//
// `iris` (sc-25683) is the Iris-3B restoration transform. It is NOT sized by `factors`: it takes any
// positive `scale` (default 4×; 1× restores without resizing) plus input sizing and colour fix, and
// its preview comes from the engine planner (see irisRestore.js). `factors: [4]` only keeps the
// shared factor state defined while it is selected; no surface renders factors for a `restoration`
// engine. It is offered only where a native lane exists AND its own task entry is installed.
export const UPSCALE_ENGINES = [
  { key: "real-esrgan", label: "Real-ESRGAN", factors: [2, 4] },
  { key: "seedvr2", label: "SeedVR2", factors: [2, 4], softness: true },
  { key: "iris", label: "Iris restore", factors: [4], restoration: true },
  { key: "aura-sr", label: "AuraSR", factors: [4] },
];

export function upscaleFactorsForEngine(engineKey) {
  const found = UPSCALE_ENGINES.find((entry) => entry.key === engineKey);
  return found ? found.factors : [2, 4];
}

export function upscaleEngineHasSoftness(engineKey) {
  return Boolean(UPSCALE_ENGINES.find((entry) => entry.key === engineKey)?.softness);
}

// Whether an engine is a scale-sized restoration engine (Iris, sc-25683) rather than a 2×/4× factor
// upscaler.
export function upscaleEngineIsRestoration(engineKey) {
  return Boolean(UPSCALE_ENGINES.find((entry) => entry.key === engineKey)?.restoration);
}

// The `POST /api/v1/jobs` body for a standalone image_upscale job (sc-2431). The
// worker reads sourceAssetId/factor/engine from the payload; displayName names the
// result. `softness` (0..1) is a SeedVR2-only detail knob (sc-4815) — omitted for engines
// that ignore it. Pure for unit testing.
//
// The Iris restoration engine (sc-25683) carries `scale` / `inputSizing` / `colorFix` instead of
// `factor` (the API and worker refuse a factor for it by name), from `restore`.
export function buildUpscaleJobBody({ project, requestedGpu, sourceAssetId, factor, engine, displayName, softness, restore }) {
  const payload = upscaleEngineIsRestoration(engine)
    ? { projectId: project.id, sourceAssetId, engine, displayName, ...irisRestoreControls(restore) }
    : { projectId: project.id, sourceAssetId, factor, engine, displayName };
  if (upscaleEngineHasSoftness(engine) && typeof softness === "number") {
    payload.softness = softness;
  }
  return {
    type: "image_upscale",
    projectId: project.id,
    projectName: project.name ?? null,
    requestedGpu,
    payload,
  };
}

// DLSS 5 (SW-F396). The choices and defaults of `sceneworks_core::dlss5::Dlss5Settings`, which
// validates them. `skin: null` leaves skin to the model.
export const DLSS5_STYLES = [
  { key: "default", label: "Default" },
  { key: "natural", label: "Natural" },
  { key: "cinematic", label: "Cinematic" },
];
export const DLSS5_DEFAULTS = { style: "default", strength: 1, structure: 1, tone: 1, skin: null };
// The smallest side the tool can run on (`dlss5::MIN_SIDE`).
export const DLSS5_MIN_SIDE = 256;

// The `POST /api/v1/jobs` body for an image_dlss5 job. Which program runs is the host's setting and
// never part of a request.
export function buildDlss5JobBody({ project, requestedGpu, sourceAssetId, settings, displayName }) {
  const { skin, ...rest } = settings;
  return {
    type: "image_dlss5",
    projectId: project.id,
    projectName: project.name ?? null,
    requestedGpu,
    payload: {
      projectId: project.id,
      sourceAssetId,
      displayName,
      settings: skin === null ? rest : { ...rest, skin },
    },
  };
}

// The `POST /api/v1/jobs` body for a standalone image_detail job (sc-2438). Same
// generic-jobs shape as upscale; the worker reads model + advanced.strength/cnScale
// from the payload (recipe defaults locked by the sc-2437 spike). Pure for testing.
export function buildDetailJobBody({ project, requestedGpu, sourceAssetId, model, strength, cnScale, displayName }) {
  return {
    type: "image_detail",
    projectId: project.id,
    projectName: project.name ?? null,
    requestedGpu,
    payload: {
      projectId: project.id,
      sourceAssetId,
      model,
      displayName,
      advanced: { strength, cnScale },
    },
  };
}
