import { upgradeCarrier } from "./requestUpgrade.js";
import { jobsApi } from "./api/jobsResources.js";
import { imageApi } from "./api/imageResources.js";

import { recipeResolution } from "./recipeFields.js";
import { isMossImage, isMossEdit, mossLegacyDmd, mossEditReferenceIds, mossEditControlsError, mossEditWireOptions } from "./mossImage.js";
import { mossComponentState } from "./mossImageComponents.js";
import { mossReplayOptions } from "./mossPromptEnhancer.js";

// Older assets can outlive their job row. Replay their recorded inputs without opening a form.
// The prompt is already composed; reapplying its preset/style would wrap it a second time.
export function imageRecipeRequest(asset, models = []) {
  const shared = upgradeCarrier(asset.generationSet?.recipe ?? {}, "recipe");
  const own = upgradeCarrier(asset.recipe ?? {}, "recipe");
  const recipe = { ...shared, ...own,
    normalizedSettings: { ...shared.normalizedSettings, ...own.normalizedSettings },
    rawAdapterSettings: { ...shared.rawAdapterSettings, ...own.rawAdapterSettings } };
  if (!recipe.model) throw new Error("This image has no recorded generation model.");
  const settings = recipe.normalizedSettings;
  const raw = recipe.rawAdapterSettings;
  const selectedModel = models.find((model) => model.id === recipe.model) ?? recipe.model;
  // Old sidecars did not record all edit inputs. Never turn a masked/multi-reference edit into
  // an unmasked single-source generation just because the original job has been purged.
  if (recipe.mode === "edit_image" && !isMossEdit(selectedModel, recipe.mode) && !["sourceAssetId", "referenceAssetIds", "maskAssetId", "fitMode"].every((key) => Object.hasOwn(raw, key) || Object.hasOwn(settings, key))) {
    throw new Error("The original edit job is no longer stored and this recipe lacks its complete source/mask settings. Use this recipe to review the inputs before generating.");
  }
  const [width, height] = (recipeResolution(recipe) ?? "").split("x").map(Number);
  const advanced = { ...raw };
  // Keep removals explicit for workflow-share coverage: this replays existing controls, it
  // authors no new advanced keys. Processing inputs move to the request fields below.
  delete advanced.promptBatch;
  delete advanced.upscale;
  delete advanced.hiresFix;
  delete advanced.mossImageExecutionReport;
  delete advanced.moss_image_execution_report;
  delete advanced.mossImageEditExecutionReport;
  delete advanced.moss_image_edit_execution_report;
  delete advanced.nagExecutionReport;
  delete advanced.nag_execution_report;
  delete advanced.pagExecutionReport;
  delete advanced.pag_execution_report;
  delete advanced.stepCacheExecutionReport;
  delete advanced.step_cache_execution_report;
  // SW-6132: the worker-owned lossy attention receipt; the request (`lossyAttention`) replays whole.
  delete advanced.attentionExecution;
  delete advanced.mossImageSampleIndex;
  delete advanced.checkpointWeightFacts;
  delete advanced.memoryStrategy;
  delete advanced.memoryEvidenceRevision;
  delete advanced.realModelInference;
  delete advanced.promptEnhancement;
  const prompts = Array.isArray(raw.promptBatch) ? raw.promptBatch : [];
  // MOSS's enhancer replays this image's recorded caption rather than writing a new one.
  const mossImage = isMossImage(selectedModel) && !isMossEdit(selectedModel, recipe.mode)
    ? mossReplayOptions(raw, raw.promptEnhancement, { prompts })
    : null;
  if (mossImage) advanced.mossImage = mossImage;
  return {
    mode: recipe.mode ?? "text_to_image",
    model: recipe.model,
    prompt: prompts[0] ?? recipe.prompt ?? "",
    ...(prompts.length ? { prompts } : {}),
    negativePrompt: recipe.negativePrompt ?? "",
    seed: null,
    count: settings.count ?? 1,
    ...(width && height ? { width, height } : {}),
    loras: recipe.loras ?? [],
    // SW-7367: the saved RefMods, pinned to the files this image used, and their composition.
    ...(settings.refModIds?.length ? { refModIds: settings.refModIds } : {}),
    ...(settings.refModComposition ? { refModComposition: settings.refModComposition } : {}),
    characterId: settings.characterId ?? null,
    characterLookId: settings.characterLookId ?? null,
    sourceAssetId: raw.sourceAssetId ?? settings.sourceAssetId ?? (isMossEdit(selectedModel, recipe.mode) ? null : asset.lineage?.sourceAssetId ?? null),
    referenceAssetId: raw.referenceAssetId ?? settings.referenceAssetId ?? null,
    referenceAssetIds: raw.referenceAssetIds ?? settings.referenceAssetIds ?? [],
    maskAssetId: raw.maskAssetId ?? settings.maskAssetId ?? null,
    fitMode: raw.fitMode ?? settings.fitMode ?? "crop",
    upscale: raw.upscale ?? settings.upscale,
    hiresFix: raw.hiresFix ?? settings.hiresFix,
    presetPromptResolvedClientSide: true,
    presetLorasResolvedClientSide: true,
    advanced,
  };
}

// What a duplicate of the original job changes: a fresh seed, and for an enhanced MOSS image its
// recorded caption, so only the image is new.
function duplicateReplayChanges(original, asset, model, seed) {
  const recorded = original.payload?.advanced ?? {};
  const mossImage = isMossImage(model) && !isMossEdit(model, original.payload?.mode)
    ? mossReplayOptions(recorded, asset.recipe?.rawAdapterSettings?.promptEnhancement, { prompts: original.payload?.prompts ?? [] })
    : null;
  if (!mossImage) return { seed, seeds: [] };
  const advanced = { ...recorded };
  advanced.mossImage = mossImage;
  return { seed, seeds: [], advanced };
}

// Background replay uses the same MOSS pre-enqueue checks as the visible Studio.
async function validateMossReplay(request, { models = [], assets = [], projectId, loadAsset, isCurrentProject }) {
  const advanced = request?.advanced ?? {}, model = models.find((item) => item.id === request?.model);
  if (!isMossImage(model ?? request?.model)) return;
  if (!model) throw new Error("The recorded MOSS model is unavailable. Refresh Models before regenerating.");
  if (!mossComponentState(model, advanced.mossImage, request.mode).ready) throw new Error("Install or repair the exact selected MOSS component before regenerating.");
  if (!isMossEdit(model, request.mode)) return;
  // The 4-step, 8-step and DMD2 LoRAs replay in edit; DMD's fixed step codes have no edit sampler.
  if (mossLegacyDmd(advanced.mossImage)) throw new Error("Choose 8-step Euler sampling or turn acceleration off before regenerating a MOSS edit: the original 8-step sampler cannot edit.");
  const references = mossEditReferenceIds(request);
  if (loadAsset) {
    const { mossTensorReferences } = await import("./mossImageAdvanced.js");
    const ids = [...new Set([...references, ...mossTensorReferences(advanced.mossImageAdvanced).map(([, ref]) => ref.assetId)])];
    const known = new Map(assets.map((item) => [item.id, item]));
    // Replay owns these records only for this enqueue. Queue keeps its output-only
    // catalog, and large input libraries never become resident as a side effect.
    for (const id of ids) {
      if (!isCurrentProject()) return;
      if (known.has(id)) continue;
      try { const item = await loadAsset(id); if (item?.id) known.set(item.id, item); }
      catch (error) { if (error.status !== 404) throw error; }
    }
    assets = [...known.values()];
  }
  if (references.some((id) => !assets.some((item) => item.id === id && item.type === "image" && item.projectId === projectId))) throw new Error("A MOSS reference is missing from this project. Reacquire that exact slot before regenerating.");
  mossEditWireOptions(advanced.mossImageEdit);
  const issue = mossEditControlsError({ ...advanced, ...advanced.mossImage });
  if (issue) throw new Error(issue);
  // Keep advanced picker validation out of the eager App bundle until an actual MOSS replay.
  const { mossAdvancedIssue } = await import("./mossImageAdvancedValidation.js");
  const advancedIssue = mossAdvancedIssue(advanced.mossImageAdvanced, { assets: assets.filter((item) => item.projectId === projectId), prompt: request.prompt ?? "", prompts: request.prompts ?? [], negativePrompt: request.negativePrompt ?? "", count: request.count ?? 1, width: request.width, height: request.height, context: advanced.mossImage?.max_sequence_length ?? 4096, upscaleEnabled: request.upscale?.enabled });
  if (advancedIssue) throw new Error(advancedIssue);
}

export async function regenerateImage({ asset, projectId, projectName, token, requestedGpu, models, assets, loadModels, loadAsset, beforeCreate, onCreated, isCurrentProject }) {
  if (asset?.type !== "image") return null;
  if (!projectId || asset.projectId !== projectId) throw new Error("Open this image's project before regenerating it.");
  const jobId = asset.generationSet?.jobId ?? asset.lineage?.jobId;
  let original;
  if (jobId) {
    try {
      original = await jobsApi.item(jobId, token);
    } catch (error) {
      if (error.status !== 404) throw error;
    }
  }
  if (!isCurrentProject()) return null;
  if (!models?.length && loadModels) models = await loadModels();
  if (!isCurrentProject()) return null;
  if (!original) {
    const request = imageRecipeRequest(asset, models);
    await validateMossReplay(request, { models, assets, projectId, loadAsset, isCurrentProject });
    if (!isCurrentProject()) return null;
    if ((await beforeCreate()) === false || !isCurrentProject()) return null;
    const job = await imageApi.imageJobs(token, {
      method: "POST",
      body: JSON.stringify({ ...request, projectId, projectName, requestedGpu }),
    });
    onCreated(job);
    return job;
  }
  if (original.projectId !== projectId || !["image_generate", "image_edit"].includes(original.type)) {
    throw new Error("This image's original job is not an image-generation job in this project.");
  }
  await validateMossReplay(original.payload, { models, assets, projectId, loadAsset, isCurrentProject });
  if (!isCurrentProject()) return null;
  if ((await beforeCreate()) === false || !isCurrentProject()) return null;
  // Duplicate bypasses the typed image route's random-seed generation. A null seed would reuse
  // the old seeds array (or the worker's deterministic fallback), so supply fresh randomness.
  const originalModel = models?.find((model) => model.id === original.payload?.model) ?? original.payload?.model;
  const seed = isMossEdit(originalModel, original.payload?.mode) && original.payload?.advanced?.mossImageAdvanced?.noise ? null : crypto.getRandomValues(new Uint32Array(1))[0];
  const job = await jobsApi.duplicate(jobId, token, {
    method: "POST",
    body: JSON.stringify({ requestedGpu, payloadChanges: duplicateReplayChanges(original, asset, originalModel, seed) }),
  });
  onCreated(job);
  return job;
}
