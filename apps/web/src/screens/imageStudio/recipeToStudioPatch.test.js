import { describe, expect, it } from "vitest";
import { recipeToStudioPatch } from "./recipeToStudioPatch.js";
import { isOfferedUpscaleEngine } from "../../upscaleEngineCatalog.js";
const context = { model: "old", advancedDefaultsModel: "old", mossEditActive: false,
  recipeMode: (recipe) => recipe.mode ?? "text_to_image", ipAdapterScale: 0.7,
  controlnetScale: 0.8, trueCfgScale: 4, img2imgStrength: 0.5, textStyleGain: 1, controlScale: 1 };
const launch = (rawAdapterSettings = {}, extra = {}) => ({ id: "launch", view: "Image", replaySeed: 0,
  recipe: { model: "new", prompt: "composed prompt", rawAdapterSettings, normalizedSettings: {}, ...extra } });

describe("recipeToStudioPatch", () => {
  it.each(["Scaled FP8 (E4M3)", "INT8-ConvRot", "NVFP4"])("upgrades %s recipes to their source precision", (label) => {
    const request = launch({ quantTier: "q8", mlxQuantize: 8, mlxQuantizeExplicit: true, steps: 12 });
    const known = { ...context, models: [{ id: "new", sourcePrecision: { label } }] };
    expect(recipeToStudioPatch(request, known).values).toMatchObject({ recipeTierRequest: null, stepsOverride: 12 });
    expect(recipeToStudioPatch(request, context).values.recipeTierRequest).toEqual({ model: "new", tier: "q8" });
    expect(request.recipe.rawAdapterSettings.mlxQuantize).toBe(8);
  });
  it.each(["edit_image", "character_image", "text_to_image"])("restores Fit for %s and clears an absent saved choice", (mode) => {
    for (const fitMode of ["crop", "pad"]) {
      expect(recipeToStudioPatch(launch({ fitMode }, { mode }), context).values.fitMode).toBe(fitMode);
      expect(recipeToStudioPatch(launch({}, { mode, normalizedSettings: { fitMode } }), context).values.fitMode).toBe(fitMode);
    }
    expect(recipeToStudioPatch(launch({}, { mode }), context).values.fitMode).toBe("crop");
  });
  it("normalizes a replay without mutating its source or clearing absent reference selections", () => {
    const request = launch({ styleId: "style", stylePrompt: "original prompt", strength: 0, usePid: true });
    const before = structuredClone(request);
    const { values, flags } = recipeToStudioPatch(request, context);
    expect(request).toEqual(before);
    expect(values).toMatchObject({ prompt: "original prompt", seed: "0", styleId: "style", img2imgStrength: 0,
      ipAdapterScale: 0.7, usePid: true, textEncoderModel: { value: null, modelId: "new" } });
    expect(values).not.toHaveProperty("referenceAssetIds");
    expect(flags).toMatchObject({ skipReferenceTuningReset: true, skipAdvancedDefaultsReset: true,
      referenceTuningDeclaredArmed: false, promptEdited: true });
    expect(recipeToStudioPatch({ view: "Video" }, context)).toBeNull();
  });
  it("restores flashAttn from the recipe: an opt-out stays off, absent means on (SW-7276)", () => {
    expect(recipeToStudioPatch(launch({ flashAttn: false }), context).values.flashAttn).toBe(false);
    expect(recipeToStudioPatch(launch({}), context).values.flashAttn).toBe(true);
    expect(recipeToStudioPatch(launch({ flashAttn: true }), context).values.flashAttn).toBe(true);
  });
  it("keeps explicit empty references and same-model reset ownership", () => {
    const { values, flags } = recipeToStudioPatch(launch({}, { model: "old", normalizedSettings: { referenceAssetIds: [] } }), context);
    expect(values.referenceAssetIds).toEqual([]);
    expect(flags.skipReferenceTuningReset).toBe(false);
    expect(flags.skipAdvancedDefaultsReset).toBeUndefined();
  });
  it("seeds an edit's reference list with its source when the recipe recorded an empty list", () => {
    // The shape every one-image MiniMax-H3-Image edit records: the source beside an empty list.
    const recorded = { normalizedSettings: { sourceAssetId: "recorded-source", referenceAssetIds: [] }, mode: "edit_image" };
    const fromViewer = recipeToStudioPatch({ ...launch({}, recorded), assetId: "edited-output", sourceAssetId: "lineage-source" }, context).values;
    expect(fromViewer).toMatchObject({ referenceAssetIds: ["lineage-source"], sourceAssetId: "lineage-source" });
    const fromRecipe = recipeToStudioPatch({ ...launch({}, recorded), assetId: "edited-output" }, context).values;
    expect(fromRecipe.referenceAssetIds).toEqual(["recorded-source"]);
    // A recorded multi-reference list is still authoritative, and no source means no reference.
    const multi = { normalizedSettings: { sourceAssetId: "recorded-source", referenceAssetIds: ["a", "b"] }, mode: "edit_image" };
    expect(recipeToStudioPatch({ ...launch({}, multi), sourceAssetId: "lineage-source" }, context).values.referenceAssetIds).toEqual(["a", "b"]);
    expect(recipeToStudioPatch({ ...launch({}, { mode: "edit_image", normalizedSettings: { referenceAssetIds: [] } }), assetId: "edited-output" }, context).values.referenceAssetIds).toEqual([]);
  });
  it("restores a recorded Real-ESRGAN alias as the shipped engine and keeps a retired engine as recorded", () => {
    for (const engine of ["real_esrgan", "realesrgan", "Real-ESRGAN"]) {
      const { values } = recipeToStudioPatch(launch({ upscale: { enabled: true, factor: 4, engine } }), context);
      expect(values.upscaleEngine).toBe("real-esrgan");
      expect(isOfferedUpscaleEngine(values.upscaleEngine)).toBe(true);
    }
    const retired = recipeToStudioPatch(launch({ upscale: { enabled: true, factor: 4, engine: "aura-sr" } }), context).values;
    expect(retired.upscaleEngine).toBe("aura-sr");
    expect(isOfferedUpscaleEngine(retired.upscaleEngine)).toBe(false);
  });
  it("keeps engine and factor application order in the patch", () => {
    const { values } = recipeToStudioPatch(launch({ upscale: { enabled: true, factor: 4, engine: "real_esrgan", softness: 0.5 } }), context);
    expect(Object.keys(values).filter((key) => key.startsWith("upscale")))
      .toEqual(["upscaleEnabled", "upscaleFactor", "upscaleEngine", "upscaleSoftness"]);

    const kandinsky = recipeToStudioPatch(
      launch({ upscale: { enabled: true, factor: 2, engine: "kandinsky-imagesr", creativity: 7 } }),
      context,
    ).values;
    expect(kandinsky).toMatchObject({
      upscaleEnabled: true,
      upscaleFactor: 2,
      upscaleEngine: "kandinsky-imagesr",
      upscaleCreativity: 7,
      upscaleKandinsky: null,
    });

    const kandinskyRawT = recipeToStudioPatch(
      launch({
        upscale: {
          enabled: true,
          factor: 4,
          engine: "kandinsky-imagesr",
          oneStepT: 0.21,
          overlap: 0.25,
          tileBatchSize: 2,
          tileSize: 1024,
        },
      }),
      context,
    ).values;
    expect(kandinskyRawT).toMatchObject({
      upscaleEnabled: true,
      upscaleFactor: 4,
      upscaleEngine: "kandinsky-imagesr",
      upscaleCreativity: 4,
      upscaleKandinsky: {
        oneStepT: 0.21,
        overlap: 0.25,
        tileBatchSize: 2,
        tileSize: 1024,
      },
    });
  });
  // A turbo/DMD2 render with CFG conditioned on the negative it sent; DMD's fixed step codes have
  // no negative branch, so only they restore the inactive ordinary one.
  it.each([["turbo8_bf16", false], ["dmd2_bf16", false], ["turbo4_bf16", false], ["unmerged_bf16", true]])("replays the active negative prompt of a %s recipe", (acceleration, ordinaryNegative) => {
    const ordinary = { options: { acceleration: "off" }, steps: 40, guidanceScale: 4.5, negativePrompt: "ordinary negative", schedulerShift: 6 };
    const appearance = { camera: null, film: "film-kodak-tri-x-400", looks: [], lighting: null };
    const withAppearance = launch({ steps: 8, guidanceScale: 3, mossImage: { acceleration }, mossOrdinarySettings: ordinary, appearance, appearancePrompt: "Subject: a dancer", appearanceNegativePrompt: "blurry, watermark" }, { negativePrompt: "blurry, watermark, preset negatives" });
    const plain = launch({ steps: 8, guidanceScale: 3, mossImage: { acceleration }, mossOrdinarySettings: ordinary }, { negativePrompt: "blurry, preset negatives" });
    expect(recipeToStudioPatch(withAppearance, context).values.negativePrompt).toBe(ordinaryNegative ? "ordinary negative" : "blurry, watermark");
    const values = recipeToStudioPatch(plain, context).values;
    expect(values.negativePrompt).toBe(ordinaryNegative ? "ordinary negative" : "blurry, preset negatives");
    expect(values).toMatchObject({ stepsOverride: 40, guidanceOverride: 4.5 });
    if (!ordinaryNegative) expect(values).toMatchObject({ mossAccelGuidance: 3, schedulerShift: 6 });
  });
  // Before flow modes sent SLG, skipped layers and training shift, a turbo recipe recorded them only
  // in its inactive ordinary settings; replay must not switch them on.
  it.each([["turbo8_bf16", false], ["dmd2_bf16", false], ["unmerged_bf16", true]])("replays a %s recipe's recorded MOSS options", (acceleration, ordinaryOptions) => {
    const ordinary = { options: { acceleration: "off", training_shift: 2, slg: { layers: [22], scale: 2, start: 0, stop: 0.5 } }, steps: 40, guidanceScale: 3, negativePrompt: "", schedulerShift: 6 };
    const { values } = recipeToStudioPatch(launch({ steps: 8, mossImage: { acceleration, max_sequence_length: 2048 }, mossOrdinarySettings: ordinary }), context);
    if (ordinaryOptions) expect(values.mossImage).toMatchObject({ acceleration, training_shift: 2, slg: ordinary.options.slg });
    else expect(values.mossImage).toEqual({ acceleration, max_sequence_length: 2048 });
  });
  it("restores raw appearance inputs and multiple look IDs rather than already composed text", () => {
    const appearance = { camera: null, film: "film-kodak-tri-x-400", looks: ["look-moody-dark", "look-light-leaks"], lighting: null };
    const { values, flags } = recipeToStudioPatch(launch({ appearance, appearancePrompt: "Subject: a dancer", appearanceNegativePrompt: "authored", styleId: "style" }, { negativePrompt: "authored, recipe negatives" }), context);
    expect(values.appearance).toEqual(appearance);
    expect(values.prompt).toBe("Subject: a dancer");
    expect(values.negativePrompt).toBe("authored");
    expect(values.styleId).toBe("style");
    expect(flags.clearGeneralStack).toBe(true);
    const old = recipeToStudioPatch(launch({ appearance }, {}), context).values;
    expect(old.appearance.looks).toEqual([]);
    expect(old.prompt).toBe("composed prompt");
  });

  it("restores an appearance batch from its authored carrier, preserving the worker's effective batch", () => {
    const { values } = recipeToStudioPatch(launch({ appearance: { looks: ["look-moody-dark"] }, appearancePrompt: "a fox",
      appearancePromptBatch: ["a fox", "a cat"], promptBatch: ["Description: a fox\nLook: dark", "Description: a cat\nLook: dark"],
      mossImageAdvanced: { output: "images" }, styleId: "style" }, { model: "moss_image_base", mode: "edit_image" }), context);
    expect(values.mossPromptBatch).toEqual(["a fox", "a cat"]);
    expect(values.prompt).toBe("a fox");
    expect(values.styleId).toBe("style");
    expect(values.appearance.looks).toEqual(["look-moody-dark"]);
  });

  it("restores PAG settings while scrubbing read-only execution reports", () => {
    const withPag = recipeToStudioPatch(
      launch({
        pag: { scale: 1.5, layers: [2, 5], start: 0.1, stop: 0.85, adaptiveScale: 0.25 },
        pagExecutionReport: {
          scale: 1.5,
          adaptiveScale: 0.25,
          layers: [2, 5],
          start: 0.1,
          stop: 0.85,
          activeSteps: 18,
          totalSteps: 28,
        },
      }),
      context,
    );
    expect(withPag.values.pag).toEqual({
      scale: "1.5",
      layers: "2, 5",
      start: "0.1",
      stop: "0.85",
      adaptiveScale: "0.25",
    });

    const withoutPag = recipeToStudioPatch(
      launch({
        pagExecutionReport: {
          scale: 1.5,
          adaptiveScale: 0,
          layers: [2, 5],
          start: 0.1,
          stop: 0.85,
          activeSteps: 18,
          totalSteps: 28,
        },
      }),
      context,
    );
    expect(withoutPag.values.pag).toEqual({
      scale: "",
      layers: "",
      start: "",
      stop: "",
      adaptiveScale: "",
    });

    const withNestedMossPag = recipeToStudioPatch(
      launch(
        {
          mossImage: {
            acceleration: "off",
            max_sequence_length: 4096,
            pag: { scale: 1.75, layers: [20, 20], start: 0.1, stop: 0.8 },
          },
        },
        { model: "moss_image_sft", mode: "edit_image" },
      ),
      context,
    );
    expect(withNestedMossPag.values.pag).toEqual({
      scale: "1.75",
      layers: "20",
      start: "0.1",
      stop: "0.8",
      adaptiveScale: "",
    });
    expect(withNestedMossPag.values.mossImage).not.toHaveProperty("pag");
  });

  it.each(["edit_image", "text_to_image"])("replays a DMD2 %s recipe that recorded no sampler on DMD2's LCM", (mode) => {
    const { values } = recipeToStudioPatch(launch({ mossImage: { acceleration: "dmd2_bf16" }, steps: 8 }, { model: "moss_image_base", mode }), context);
    expect({ sampler: values.sampler, scheduler: values.scheduler }).toEqual({ sampler: "lcm", scheduler: "default" });
  });

  it("replays an accelerated MOSS edit with its active options and the edit author's ordinary controls", () => {
    const mossImage = { acceleration: "turbo8_bf16", max_sequence_length: 4096, uncond_skip_layers: [22], uncond_skip_start: 0, uncond_skip_stop: 0.5 };
    const { values } = recipeToStudioPatch(
      launch({ mossImage, steps: 12, guidanceScale: 3, schedulerShift: 2, sampler: "er_sde", scheduler: "simple" }, { model: "moss_image_sft", mode: "edit_image" }),
      context,
    );
    expect(values.mossImage).toMatchObject(mossImage);
    expect({ steps: values.mossDmdSteps, guidance: values.mossAccelGuidance, shift: values.mossAccelShift }).toEqual({ steps: 12, guidance: 3, shift: 2 });
    // Turning acceleration off returns to the edit author's 30 steps, CFG 4, shift 5 and Euler grid.
    expect({ steps: values.stepsOverride, guidance: values.guidanceOverride, shift: values.schedulerShift }).toEqual({ steps: 30, guidance: 4, shift: 5 });
    expect(values.mossOrdinarySampling).toEqual({ sampler: "euler", scheduler: "moss_training_grid" });
  });

});
