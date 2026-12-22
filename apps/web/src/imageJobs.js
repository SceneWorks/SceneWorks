// Pure image-job builders + model/engine helpers (extracted from ImageEditor.jsx,
// sc-6112). React/Konva/DOM-free so they can be shared by the editor AND the Library
// batch flow WITHOUT pulling react-konva into the eagerly-loaded Library bundle (the
// editor is deliberately lazy-loaded to keep konva off the main/test path). ImageEditor.jsx
// re-exports these so its public surface (and its tests) are unchanged.

import { isIdeogram46, ideogram46Defaults, ideogram46Advanced, validateIdeogram46Prompt } from "./ideogram46.js";
import { irisRestoreControls } from "./irisRestore.js";
import { serializeLora } from "./presetUtils.js";
import { modelSupportsAlphaOutput } from "./qwenAlpha.js";
import { isMossEdit, mossEditReferenceIds, buildMossEditJobAdvanced } from "./mossImage.js";
import { imageModelServesMode } from "./modelEligibility.js";
import { kandinskyRequestControls, upscaleEngineHasCreativity, upscaleEngineHasSoftness, upscaleEngineIsRestoration } from "./upscaleEngineCatalog.js";

export {
  DEFAULT_UPSCALE_CREATIVITY,
  UPSCALE_ENGINES,
  upscaleFactorsForEngine,
  upscaleEngineHasSoftness,
  upscaleEngineHasCreativity,
  upscaleEngineIsRestoration,
  kandinskyControlsFromRecord,
  kandinskyRequestControls,
} from "./upscaleEngineCatalog.js";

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
  ideogram46 = ideogram46Defaults,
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
      fitMode,
      advanced: {
        // Resolved by the editor against the model's declared capability; absent when off.
        ...(mossEditSettings.pagBlock ? { pag: mossEditSettings.pagBlock } : {}),
        ...(mossEditSettings.nagBlock ? { nag: mossEditSettings.nagBlock } : {}),
        ...buildMossEditJobAdvanced({ mossImageEdit,
        // One flat settings object holds the MOSS options; the builder reads only its own keys.
        mossImage: mossEditSettings,
        sampler: mossEditSettings.sampler, scheduler: mossEditSettings.scheduler,
        mossDmdSteps: mossEditSettings.mossDmdSteps, mossAccelGuidance: mossEditSettings.mossAccelGuidance, mossAccelShift: mossEditSettings.mossAccelShift,
        mossImageAdvanced: mossEditSettings.mossImageAdvanced,
        mossPromptBatch: mossEditSettings.promptBatch,
        stepsOverride: mossEditSettings.steps ?? 30, guidanceOverride: mossEditSettings.guidanceScale ?? guidanceScale ?? 4,
        schedulerShift: mossEditSettings.schedulerShift ?? 5 }) },
    };
  }
  // Guidance override (sc-10275): only sent when the user set a finite value —
  // otherwise omitted so the worker's per-family model default stands. The worker
  // maps `advanced.guidanceScale` to `guidance` or, for true-CFG edit families
  // (qwen/sdxl/flux2), `true_cfg` (base.rs resolve_guidance/resolve_true_cfg).
  const dev = isIdeogram46(modelEntry ?? model);
  if (dev) validateIdeogram46Prompt(prompt, ideogram46);
  const advanced = dev ? ideogram46Advanced(ideogram46) : {};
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
    ...(dev ? { referenceAssetIds: referenceAssetIds ?? [sourceAssetId] } : { sourceAssetId }),
    model,
    ...(dev && ideogram46.tier ? { variant: ideogram46.tier } : {}),
    prompt,
    negativePrompt: "",
    width: dev && ideogram46.matchFirst ? 0 : width,
    height: dev && ideogram46.matchFirst ? 0 : height,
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

// The `POST /api/v1/jobs` body for a standalone image_upscale job (sc-2431). The
// worker reads sourceAssetId/factor/engine from the payload; displayName names the
// result. `softness` (0..1) is a SeedVR2-only detail knob (sc-4815) — omitted for engines
// that ignore it. Pure for unit testing.
//
// The Iris restoration engine (sc-25683) carries `scale` / `inputSizing` / `colorFix` instead of
// `factor` (the API and worker refuse a factor for it by name), from `restore`.
export function buildUpscaleJobBody({ project, requestedGpu, sourceAssetId, factor, engine, displayName, softness, creativity, kandinsky, restore }) {
  const payload = upscaleEngineIsRestoration(engine)
    ? { projectId: project.id, sourceAssetId, engine, displayName, ...irisRestoreControls(restore) }
    : { projectId: project.id, sourceAssetId, factor, engine, displayName };
  if (upscaleEngineHasSoftness(engine) && typeof softness === "number") {
    payload.softness = softness;
  }
  if (upscaleEngineHasCreativity(engine)) {
    Object.assign(payload, kandinskyRequestControls(creativity, kandinsky));
  }
  return {
    type: "image_upscale",
    projectId: project.id,
    projectName: project.name ?? null,
    requestedGpu,
    payload,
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
