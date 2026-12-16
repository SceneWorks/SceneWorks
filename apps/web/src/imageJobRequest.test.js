import { describe, expect, it } from "vitest";

import { buildImageJobRequest, imageJobReferences, imageRewriteReferenceIds } from "./imageJobRequest.js";
import { serializeCaption } from "./ideogramCaption.js";
import { createImageRequestBuilder, createPromptComposer } from "./screens/imageStudio/imageRequestPlan.js";

// sc-11219 (F-031): the batch job-request builder used to be a hand-copied twin of the single
// Generate payload that had DRIFTED — the batch copy dropped the top-level `referenceAssetId`
// img2img branch and omitted `pidTarget` + the `supportsImg2img`/`img2imgReferenceAssetId`/
// `img2imgStrength` trio from `advanced`. So a batch on an img2img-capable model (Krea 2 Turbo)
// silently ignored the reference image and a PiD "2K" batch rendered at the 4K default. Both paths
// now go through buildImageJobRequest; these tests pin that a batch-style call (with the per-item
// prompt / caption / [WxH] override) produces the same img2img + PiD payload as single Generate.

// A studio state for an img2img-capable text-to-image model with a "Start from an image"
// reference picked and the PiD decoder set to the 2K tier — exactly the settings the drifted
// batch copy used to silently discard.
function img2imgPidState(overrides = {}) {
  return {
    // Prompt / resolution overrides (the one legitimate single-vs-batch difference).
    promptToSend: "a fox",
    submitIntent: "a fox",
    sendStructured: false,
    submitCaption: null,
    submitBackend: null,
    resolutionOverride: null,
    resolution: "1024x1024",
    // Shared studio settings.
    mode: "text_to_image",
    negativePrompt: "",
    model: "krea-2-turbo",
    count: 1,
    seed: "",
    posePayload: [],
    width: 1024,
    height: 1024,
    recipePresetId: null,
    characterId: null,
    characterLookId: null,
    multiReference: false,
    editSecondPair: null,
    sourceAssetId: null,
    controlPreprocessSourceId: null,
    referenceAssetIds: [],
    fitMode: "crop",
    editInpaintCapable: false,
    referenceAssetId: null,
    // The img2img trio: an img2img-capable model with a reference chosen in the shared panel.
    supportsImg2img: true,
    img2imgReferenceAssetId: "start-image-asset",
    img2imgStrength: 0.42,
    loras: [],
    upscaleEnabled: false,
    upscaleFactor: 2,
    upscaleEngine: "realesrgan",
    upscaleSoftness: 0.5,
    hiresFixEnabled: false,
    hiresFixSteps: 0,
    hiresFixDenoisingStrength: 0.7,
    hiresFixUpscaleBy: 2,
    hiresFixCfgScale: "",
    // Advanced knobs — everything default except the PiD 2K tier.
    sampler: "default",
    scheduler: "default",
    schedulerShift: "",
    stepsOverride: "",
    guidanceOverride: "",
    guidanceMethod: "cfg",
    flashAttn: true,
    promptEnhance: false,
    enhancePrompt: false,


    showTierPicker: false,
    quantTier: "default",
    showPidToggle: true,
    usePid: true,
    pidTarget: "2k",
    showDecoderPicker: false,
    decoder: "native",
    hideReferenceStrength: false,
    ipAdapterScale: 0.8,
    identityStructure: false,
    controlnetScale: 0.5,
    variationStrength: false,
    trueCfgScale: 4,
    viewAngles: false,
    viewAngle: "",
    faceRestore: false,
    controlActive: false,
    activeControlMode: null,
    controlPassthroughId: null,
    effectiveControlScale: 0.7,
    controlOverlayId: null,
    ...overrides,
  };
}

it.each([
  ["krea_2", false], ["flux2_dev", true], ["flux3", true], ["moss_image_base", true],
])("dataset edits replace all old reference slots and native prompt batches for %s", (model, multiReference) => {
  const settings = img2imgPidState({
    mode: "edit_image", model, selectedModel: { id: model, family: model === "moss_image_base" ? "moss_image" : model }, multiReference,
    count: 4, sourceAssetId: "old", editSecondPair: ["old", "second"],
    referenceAssetIds: ["old", "second"], referenceAssetId: "old", mossImageEdit: {},
    flux3ReferenceIds: ["old", "second"],
  });
  const mossEdit = model === "moss_image_base";
  const builder = createImageRequestBuilder({
    settings, mossEdit, mossPromptBatch: ["old prompt", "other old prompt"], promptCharLimit: 4000,
    composeJobPrompt: createPromptComposer({ generalStack: [], selectedModel: settings.selectedModel }),
  });
  const request = builder.buildBatchJobRequest("Keep {{red|blue}}", { editSourceAssetId: "dataset-source" });
  expect(request).toMatchObject({ prompt: "Keep {{red|blue}}", count: 1 });
  expect(request.prompts).toBeUndefined();
  expect(request.sourceAssetId || request.referenceAssetIds[0]).toBe("dataset-source");
  expect(JSON.stringify(request)).not.toContain('"old"');
  expect(JSON.stringify(request)).not.toContain('"second"');
  expect(request.referenceAssetId).toBeFalsy();
});

it.each(["crop", "pad"])("preserves %s for Edit, ordered Character and dataset requests", (fitMode) => {
  for (const model of ["minimax_h3_image", "qwen_image_2_1", "flux3_klein", "moss_image_sft", "krea_2"]) {
    const settings = img2imgPidState({ mode: "edit_image", model, selectedModel: { id: model },
      sourceAssetId: "source", referenceAssetIds: ["source"], multiReference: true,
      fitMode, mossImageEdit: {}, supportsImg2img: false });
    expect(buildImageJobRequest(settings).fitMode).toBe(fitMode);
    const builder = createImageRequestBuilder({ settings, mossEdit: model === "moss_image_sft",
      composeJobPrompt: (prompt) => prompt });
    expect(builder.buildBatchJobRequest("edit", { editSourceAssetId: "dataset-image" }).fitMode).toBe(fitMode);
  }
  expect(buildImageJobRequest(img2imgPidState({ mode: "character_image", model: "flux3_klein",
    selectedModel: { id: "flux3_klein" }, orderedCharacterReferences: true,
    referenceAssetIds: ["character"], fitMode })).fitMode).toBe(fitMode);
});

describe("buildImageJobRequest", () => {
  it("sends original layout and attachment ids identically for single and batch overrides", () => {
    const flux3Layout = { version: 1, boxes: [{ id: "remove", desc: "vase", from: "ref_image_0",
      reference_id: "instance-b", src_bbox: [0, -0.123456789012345, 1, 1], tgt_bbox: null }] };
    const state = img2imgPidState({ model: "flux3_klein", selectedModel: { id: "flux3_klein", family: "flux3", type: "image" }, mode: "edit_image", multiReference: true,
      supportsImg2img: false, referenceAssetIds: ["same", "same"], flux3Layout,
      flux3ReferenceIds: ["instance-a", "instance-b"] });
    const single = buildImageJobRequest(state);
    const batch = buildImageJobRequest({ ...state, promptToSend: "batch vase", resolutionOverride: { width: 512, height: 768 } });
    expect(single.advanced.flux3_layout).toBe(flux3Layout);
    expect(batch.advanced.flux3_layout).toEqual(single.advanced.flux3_layout);
    expect(batch.advanced.flux3_reference_ids).toEqual(["instance-a", "instance-b"]);
    expect(batch.referenceAssetIds).toEqual(["same", "same"]);
    const unrelated = buildImageJobRequest({ ...state, model: "flux2_dev",
      selectedModel: { id: "flux2_dev", family: "flux2", type: "image" } });
    expect(unrelated.advanced).not.toHaveProperty("flux3_layout");
    expect(unrelated.advanced).not.toHaveProperty("flux3_reference_ids");
  });
  it.each([
    ["hidden stale pickers", { sourceAssetId: "hidden-source", referenceAssetIds: ["hidden-reference"] },
      { sourceAssetId: null, referenceAssetIds: undefined, referenceAssetId: null }],
    ["control preprocessing", { controlPreprocessSourceId: "control-source" },
      { sourceAssetId: "control-source", referenceAssetIds: undefined, referenceAssetId: null }],
    ["single edit source", { mode: "edit_image", sourceAssetId: "source", controlPreprocessSourceId: "control" },
      { sourceAssetId: "source", referenceAssetIds: undefined, referenceAssetId: null }],
    ["ordered edit pair", { mode: "edit_image", sourceAssetId: "source", editSecondPair: ["source", "second"] },
      { sourceAssetId: null, referenceAssetIds: ["source", "second"], referenceAssetId: null }],
    ["multi-reference edit", { mode: "edit_image", multiReference: true, sourceAssetId: "hidden", referenceAssetIds: ["first", "second"] },
      { sourceAssetId: null, referenceAssetIds: ["first", "second"], referenceAssetId: null }],
    ["character over img2img", { mode: "character_image", referenceAssetId: "character", supportsImg2img: true },
      { sourceAssetId: null, referenceAssetIds: undefined, referenceAssetId: "character" }],
    ["img2img over hidden character", { referenceAssetId: "hidden-character", supportsImg2img: true },
      { sourceAssetId: null, referenceAssetIds: undefined, referenceAssetId: "start-image-asset" }],
  ])("uses identical canonical references for eligibility and submission: %s", (_label, overrides, expected) => {
    const state = img2imgPidState({ supportsImg2img: false, ...overrides });
    expect(imageJobReferences(state)).toEqual(expected);
    expect(buildImageJobRequest(state)).toMatchObject(expected);
  });
  it.each([
    ["retained reference, model without img2img (H3-Image t2i)",
      { referenceAssetId: "retained", supportsImg2img: false }, []],
    ["retained reference, control source, t2i without img2img",
      { referenceAssetId: "retained", controlPreprocessSourceId: "control" }, []],
    ["img2img start image", { supportsImg2img: true }, ["start-image-asset"]],
    ["single edit source", { mode: "edit_image", sourceAssetId: "source" }, ["source"]],
    ["edit with ordered references",
      { mode: "edit_image", multiReference: true, referenceAssetIds: ["first", "second"] }, ["first", "second"]],
  ])("grounds the prompt expander in the sent references only: %s", (_label, overrides, expected) => {
    const state = img2imgPidState({ supportsImg2img: false, ...overrides });
    expect(imageRewriteReferenceIds(imageJobReferences(state), state.mode)).toEqual(expected);
  });
  it("emits Hires.fix only when enabled and preserves inherit semantics", () => {
    const enabled = buildImageJobRequest(
      img2imgPidState({
        img2imgReferenceAssetId: "",
        usePid: false,
        hiresFixEnabled: true,
        hiresFixSteps: "",
        hiresFixDenoisingStrength: 0.6,
        hiresFixUpscaleBy: 1.75,
        hiresFixCfgScale: "",
      }),
    );
    expect(enabled.hiresFix).toEqual({
      enabled: true,
      steps: 0,
      denoisingStrength: 0.6,
      upscaleBy: 1.75,
    });

    const overridden = buildImageJobRequest(
      img2imgPidState({
        img2imgReferenceAssetId: "",
        usePid: false,
        hiresFixEnabled: true,
        hiresFixSteps: 18,
        hiresFixCfgScale: 5.5,
      }),
    );
    expect(overridden.hiresFix.steps).toBe(18);
    expect(overridden.hiresFix.cfgScale).toBe(5.5);
    expect(buildImageJobRequest(img2imgPidState()).hiresFix).toBeUndefined();
  });

  it("sends the Iris post-processing pass by scale / input sizing / colour fix — never a factor (sc-25683)", () => {
    const iris = buildImageJobRequest(
      img2imgPidState({
        img2imgReferenceAssetId: "",
        usePid: false,
        upscaleEnabled: true,
        upscaleEngine: "iris",
        upscaleFactor: 2,
        upscaleRestore: { scale: 1.5, inputSizing: "original", colorFix: false },
      }),
    );
    expect(iris.upscale).toEqual({ enabled: true, engine: "iris", scale: 1.5, inputSizing: "original", colorFix: false });
    const esrgan = buildImageJobRequest(
      img2imgPidState({
        img2imgReferenceAssetId: "",
        usePid: false,
        upscaleEnabled: true,
        upscaleEngine: "real-esrgan",
        upscaleFactor: 4,
        upscaleRestore: { scale: 1.5 },
      }),
    );
    expect(esrgan.upscale).toEqual({ enabled: true, factor: 4, engine: "real-esrgan" });

    const kandinsky = buildImageJobRequest(
      img2imgPidState({
        img2imgReferenceAssetId: "",
        usePid: false,
        upscaleEnabled: true,
        upscaleEngine: "kandinsky-imagesr",
        upscaleFactor: 4,
        upscaleSoftness: 0.7,
        upscaleCreativity: 6,
      }),
    );
    expect(kandinsky.upscale).toEqual({ enabled: true, factor: 4, engine: "kandinsky-imagesr", creativity: 6 });

    const kandinskyRawT = buildImageJobRequest(
      img2imgPidState({
        img2imgReferenceAssetId: "",
        usePid: false,
        upscaleEnabled: true,
        upscaleEngine: "kandinsky-imagesr",
        upscaleFactor: 2,
        upscaleCreativity: 8,
        upscaleKandinsky: { oneStepT: 0.21, overlap: 0.25, tileBatchSize: 2, tileSize: 1024 },
      }),
    );
    expect(kandinskyRawT.upscale).toEqual({
      enabled: true,
      factor: 2,
      engine: "kandinsky-imagesr",
      oneStepT: 0.21,
      overlap: 0.25,
      tileBatchSize: 2,
      tileSize: 1024,
    });
  });

  it("routes the img2img reference to the top-level referenceAssetId on an img2img model", () => {
    // The branch the drifted batch copy dropped (it hardcoded character-only referenceAssetId).
    const request = buildImageJobRequest(img2imgPidState());
    expect(request.referenceAssetId).toBe("start-image-asset");
  });

  it("captures the reference name for queued-job errors only when it belongs to the emitted img2img input", () => {
    const details = { assetId: "start-image-asset", name: "Portrait reference", filePath: "assets/uploads/portrait.jpg" };
    const state = img2imgPidState({ imageReferenceDetails: details });
    expect(buildImageJobRequest(state).advanced.imageReference).toEqual(details);
    for (const overrides of [{ supportsImg2img: false }, { mode: "character_image" }, { img2imgReferenceAssetId: "other" }]) {
      expect(buildImageJobRequest({ ...state, ...overrides }).advanced.imageReference).toBeUndefined();
    }
  });

  it("emits advanced.strength for the img2img trio (dropped by the drifted batch copy)", () => {
    const request = buildImageJobRequest(img2imgPidState());
    expect(request.advanced.strength).toBe(0.42);
  });

  // sc-10733's explicit-tier marker crosses THIS layer on its way to buildImageJobAdvanced.
  // It was computed by ImageStudio and consumed by buildImageJobAdvanced, but never
  // destructured or forwarded here — so `advanced.mlxQuantizeExplicit` never reached a
  // payload and a deliberate sticky tier stayed silently downtierable by the worker.
  it("forwards tierExplicit so a deliberate tier pick reaches advanced.mlxQuantizeExplicit", () => {
    const explicit = buildImageJobRequest(
      img2imgPidState({ quantTier: "q4", tierExplicit: true }),
    );
    expect(explicit.advanced.mlxQuantize).toBe(4);
    expect(explicit.advanced.mlxQuantizeExplicit).toBe(true);
  });

  it("omits mlxQuantizeExplicit for a DERIVED tier, so the worker may still downtier it", () => {
    const derived = buildImageJobRequest(
      img2imgPidState({ quantTier: "q4", tierExplicit: false }),
    );
    expect(derived.advanced.mlxQuantize).toBe(4);
    expect(derived.advanced.mlxQuantizeExplicit).toBeUndefined();
  });

  it("emits advanced.pidTarget:'2k' when the PiD 2K tier is selected (dropped by the batch copy)", () => {
    const request = buildImageJobRequest(img2imgPidState());
    expect(request.advanced.usePid).toBe(true);
    expect(request.advanced.pidTarget).toBe("2k");
  });

  it("forwards the descriptor-derived alternate decoder selection", () => {
    const request = buildImageJobRequest(
      img2imgPidState({
        showPidToggle: true,
        usePid: false,
        showDecoderPicker: true,
        decoder: "wan_2_1_vae",
      }),
    );
    expect(request.advanced.decoder).toBe("wan_2_1_vae");
    expect(request.advanced.usePid).toBeUndefined();
  });

  it("produces an identical img2img + PiD payload for a batch-style call as for single Generate", () => {
    // Single Generate: no per-prompt resolution override.
    const single = buildImageJobRequest(img2imgPidState());
    // Batch: a per-prompt prompt + [WxH] directive rides `overrides`, everything else identical.
    const batch = buildImageJobRequest(
      img2imgPidState({
        promptToSend: "a fox in the snow",
        submitIntent: "a fox in the snow",
        resolutionOverride: { width: 1280, height: 720 },
      }),
    );

    // The img2img/PiD-relevant fields the drift affected must match single exactly.
    expect(batch.referenceAssetId).toBe(single.referenceAssetId);
    expect(batch.advanced.strength).toBe(single.advanced.strength);
    expect(batch.advanced.usePid).toBe(single.advanced.usePid);
    expect(batch.advanced.pidTarget).toBe(single.advanced.pidTarget);

    // The ONLY intended differences are the prompt + the per-prompt resolution.
    expect(batch.prompt).toBe("a fox in the snow");
    expect(batch.width).toBe(1280);
    expect(batch.height).toBe(720);
    expect(batch.advanced.resolution).toBe("1280x720");

    // Everything else is byte-identical to single Generate.
    const stripVariant = (req) => {
      const { prompt: _p, width: _w, height: _h, advanced, ...rest } = req;
      const { resolution: _r, ...advRest } = advanced;
      return { ...rest, advanced: advRest };
    };
    expect(stripVariant(batch)).toEqual(stripVariant(single));
  });

  it("keeps the top-level referenceAssetId as the character reference in character_image mode", () => {
    // Regression guard: the img2img branch must not steal the character-reference slot.
    const request = buildImageJobRequest(
      img2imgPidState({
        mode: "character_image",
        referenceAssetId: "character-ref",
        supportsImg2img: false,
        img2imgReferenceAssetId: null,
      }),
    );
    expect(request.referenceAssetId).toBe("character-ref");
    expect(request.advanced).not.toHaveProperty("strength");
  });

  it("keeps a character reference but fails closed on a stale unsupported enhancement state", () => {
    const request = buildImageJobRequest(
      img2imgPidState({
        mode: "character_image",
        referenceAssetId: "character-ref",
        supportsImg2img: false,
        img2imgReferenceAssetId: null,
        // The route gate has already turned false, but React may not have committed the effect that
        // clears the sticky checkbox state yet. The submit builder must remain independently safe.
        promptEnhance: false,
        enhancePrompt: true,
      }),
    );
    expect(request.referenceAssetId).toBe("character-ref");
    expect(request.advanced).not.toHaveProperty("enhancePrompt");
  });

  // Krea 2 multi-phase denoise round-trip (epic 13879 S5, sc-13885): a krea_2_raw t2i job with the
  // editor active carries the serialized `advanced.phases` verbatim, and the phase LoRA indices
  // point into the request's OWN `loras` array — the SAME order the worker resolves to
  // `LoadSpec::adapters`. The canonical S4 example: 4 steps Raw CFG-on base-only, then 4 steps Raw +
  // the turbo LoRA (index 1) CFG off.
  it("round-trips advanced.phases only when multi-phase is active, indexing the request's own loras", () => {
    const loras = [
      { id: "style-lora", name: "Watercolor" },
      { id: "krea2_turbo_accel", name: "Krea Turbo" },
    ];
    const canonicalPhases = [
      { steps: 4, guidance: 3.5, loras: [] },
      { steps: 4, guidance: 0, loras: [{ index: 1 }] },
    ];
    const state = img2imgPidState({
      model: "krea_2_raw",
      supportsImg2img: false,
      img2imgReferenceAssetId: null,
      showPidToggle: false,
      usePid: false,
      loras,
      multiPhaseActive: true,
      phases: canonicalPhases,
    });

    const request = buildImageJobRequest(state);
    // The phase list rides advanced.phases unchanged (the worker parse shape).
    expect(request.advanced.phases).toEqual(canonicalPhases);
    // Index 1 in the phase's loras resolves to the turbo LoRA in the request's own loras array.
    expect(request.loras[request.advanced.phases[1].loras[0].index].id).toBe("krea2_turbo_accel");

    // Inactive editor → NO advanced.phases (a single-phase Raw job is byte-for-byte unchanged).
    expect(
      buildImageJobRequest({ ...state, multiPhaseActive: false }).advanced,
    ).not.toHaveProperty("phases");
  });
});

// sc-13224: the Style axis applied to a structured JSON-caption model (Ideogram 4). The style is
// merged into `style_description.aesthetics` and the caption re-serialized — NOT wrapped in prose.
describe("buildImageJobRequest — Style axis on a structured caption model", () => {
  const CAPTION = {
    style_description: { aesthetics: "moody", lighting: "low key", photo: "f/1.8" },
    compositional_deconstruction: { background: "an alley", elements: [] },
  };

  function structuredStyleState(overrides = {}) {
    return img2imgPidState({
      model: "ideogram_4",
      supportsImg2img: false,
      img2imgReferenceAssetId: null,
      sendStructured: true,
      submitCaption: CAPTION,
      submitBackend: null,
      promptToSend: serializeCaption(CAPTION),
      submitIntent: "an alley",
      styleId: "cinematic-style",
      styleText: "cinematic watercolor",
      ...overrides,
    });
  }

  it("merges the style into style_description.aesthetics and re-serializes (user words first)", () => {
    const request = buildImageJobRequest(structuredStyleState());
    expect(request.prompt).toBe(
      serializeCaption({
        style_description: {
          aesthetics: "moody. cinematic watercolor",
          lighting: "low key",
          photo: "f/1.8",
        },
        compositional_deconstruction: { background: "an alley", elements: [] },
      }),
    );
  });

  it("sets presetPromptResolvedClientSide so the server does not double-inject", () => {
    const request = buildImageJobRequest(structuredStyleState());
    expect(request.presetPromptResolvedClientSide).toBe(true);
  });

  it("records styleId (and an empty stylePrompt) in advanced for replay", () => {
    const request = buildImageJobRequest(structuredStyleState());
    expect(request.advanced.styleId).toBe("cinematic-style");
    expect(request.advanced.stylePrompt).toBe("");
    // The recipe caption stays the PRE-injection caption so replay re-injects once, not twice.
    expect(request.advanced.structuredPrompt.caption).toEqual(CAPTION);
  });

  it("sends the caption unchanged when no style is selected", () => {
    const request = buildImageJobRequest(structuredStyleState({ styleId: null, styleText: "" }));
    expect(request.prompt).toBe(serializeCaption(CAPTION));
    expect(request.advanced).not.toHaveProperty("styleId");
    expect(request.presetPromptResolvedClientSide).toBeUndefined();
  });

  it("leaves the prose (non-structured) style path unchanged", () => {
    const request = buildImageJobRequest(
      img2imgPidState({
        model: "krea-2-turbo",
        promptToSend: "a fox in the snow",
        styleId: "cinematic-style",
        styleText: "cinematic watercolor",
      }),
    );
    expect(request.prompt).toBe("Description: a fox in the snow\nStyle: cinematic watercolor");
    expect(request.presetPromptResolvedClientSide).toBe(true);
  });
});
