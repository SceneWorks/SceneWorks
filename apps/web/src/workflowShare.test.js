// The drop path's client-side half (sc-15951, epic 15945): what is worth uploading, and how a
// `WorkflowShare` becomes the recipe the Image Studio's existing injection effect already reads.
import { describe, expect, it } from "vitest";

import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { composeImageJobPrompt } from "./imageJobRequest.js";
import { composeNegativePrompt } from "./data/appearanceCatalog.js";
import { styleTextForId } from "./data/styleCatalog.js";
import { recipeToStudioPatch } from "./screens/imageStudio/recipeToStudioPatch.js";
import { validateChainedDenoiseImport } from "./workflowChainedImportValidation.js";

import {
  assetImportedWorkflow,
  isChainedDenoisePassesActive,
  isLowResStartActive,
  looksLikeWorkflowCandidate,
  MAX_WORKFLOW_INSPECT_BYTES,
} from "./embeddedWorkflow.js";
import {
  ADVANCED_PREFILL,
  OMITTED_CHAINED_DENOISE_PASSES,
  OMITTED_LOW_RES_START,
  PREFILL_CONTROL,
  PREFILL_NONE,
  PREFILL_PROMPT,
  recipeFromWorkflowShare,
  revalidatePortableWorkflowShare,
  validateChainedDenoisePassesShare,
  validateLowResStartShare,
  WORKFLOW_SHARE_LEGACY_VERSION,
  WORKFLOW_SHARE_SCHEMA_VERSION,
  workflowChainedDenoisePasses,
  workflowHasMissingInputs,
  workflowInputSlots,
  workflowInstallable,
  workflowLoras,
  workflowModelId,
  workflowModelUnknown,
  workflowNotRestored,
  workflowPhases,
  workflowReplaySeed,
  workflowShareSchemaVersion,
  workflowResolutionLabel,
  workflowSettingRows,
  workflowUnresolved,
} from "./workflowShare.js";

const PNG_HEAD = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

function pngFile(name = "shared.png", trailing = 64) {
  const bytes = new Uint8Array([...PNG_HEAD, ...new Array(trailing).fill(0)]);
  return new File([bytes], name, { type: "image/png" });
}

function share(overrides = {}) {
  return {
    sceneworksWorkflow: "image",
    schemaVersion: 1,
    producer: { name: "SceneWorks", url: "https://example.invalid", version: "0.8.1" },
    mode: "text_to_image",
    model: "krea_2_turbo",
    prompt: "a lighthouse in heavy fog, cinematic",
    negativePrompt: "text, watermark",
    seed: 880412,
    width: 1024,
    height: 1536,
    count: 4,
    advanced: { steps: 28, guidanceScale: 3.5, sampler: "euler", resolution: "1024x1536" },
    ...overrides,
  };
}

function report(overrides = {}) {
  return {
    model: {
      slug: "krea_2_turbo",
      state: "resolved",
      catalogId: "krea_2_turbo",
      name: "Krea 2 Turbo",
      detail: "Krea 2 Turbo is installed on this machine.",
    },
    loras: [],
    styles: [],
    inputs: [],
    omitted: [],
    runnable: true,
    inputImagesRequired: 0,
    ...overrides,
  };
}

describe("imported appearance and style replay", () => {
  const model = "moss_image_base";
  const appearance = { film: "film-kodak-tri-x-400", looks: ["look-moody-dark"] };
  const authored = ["Subject: a lighthouse\nStyle: hand-painted edges", "Subject: a fox\nStyle: precise pencil"];
  const negative = "bad anatomy";
  const compose = (prompt, selection, styleId) => composeImageJobPrompt({ promptToSend: prompt, sendStructured: false,
    model, appearance: selection, styleText: styleTextForId(styleId) });
  const context = { model, advancedDefaultsModel: model, mossEditActive: false, recipeMode: (recipe) => recipe.mode };
  const styleReport = (resolved) => report({ model: { state: "resolved", catalogId: model },
    styles: resolved ? [{ field: "styleId", id: "ghibli-style", state: "resolved" }] : [{ field: "styleId", id: "ghibli-style", state: "missing" }] });

  it.each(["single", "batch", "edit"])("preserves the effective positive/negative and %s prompts when a catalog style is unavailable", (kind) => {
    const effective = authored.map((prompt) => compose(prompt, appearance, "ghibli-style"));
    const effectiveNegative = composeNegativePrompt(negative, effective[0].appearanceNegative);
    const source = share({ model, mode: kind === "edit" ? "edit_image" : "text_to_image", styleId: "ghibli-style",
      prompt: effective[0].prompt, negativePrompt: effectiveNegative,
      advanced: { styleId: "ghibli-style", stylePrompt: authored[0], appearance, appearancePrompt: authored[0], appearanceNegativePrompt: negative,
        ...(kind === "single" ? {} : { promptBatch: effective.map((item) => item.prompt), appearancePromptBatch: authored }),
        ...(kind === "edit" ? { mossImageAdvanced: { output: "images" } } : {}) } });
    const before = structuredClone(source);
    const recipe = recipeFromWorkflowShare(source, styleReport(false));
    for (const key of ["styleId", "stylePrompt", "appearance", "appearancePrompt", "appearanceNegativePrompt", "appearancePromptBatch"]) {
      expect(recipe.rawAdapterSettings).not.toHaveProperty(key);
    }
    const { values, flags } = recipeToStudioPatch({ view: "Image", recipe }, context);
    expect(values.prompt).toBe(effective[0].prompt);
    expect(values.styleId).toBeNull();
    expect(values.appearance.looks).toEqual([]);
    expect(flags.clearGeneralStack).toBe(true);
    const replayed = compose(values.prompt, values.appearance, values.styleId);
    expect(replayed.prompt).toBe(effective[0].prompt);
    expect(composeNegativePrompt(values.negativePrompt, replayed.appearanceNegative)).toBe(effectiveNegative);
    if (kind === "batch") expect(values.batchPromptsText).toBe(effective.map((item) => item.prompt).join("\n---\n"));
    if (kind === "edit") expect(values.mossPromptBatch).toEqual(effective.map((item) => item.prompt));
    for (const row of workflowSettingRows(source, styleReport(false)).filter((row) => row.key.startsWith("appearance"))) {
      expect(row.restored).toBe(false);
      expect(row.detail).toContain("kept in the composed prompts");
    }
    expect(workflowSettingRows(source, styleReport(false)).find((row) => row.key === "promptBatch")?.restored).toBe(kind === "single" ? undefined : true);
    expect(source).toEqual(before);
  });

  it.each([true, false])("retains editable appearance inputs when catalog style resolution is %s or no catalog style was selected", (withStyle) => {
    const styleId = withStyle ? "ghibli-style" : null;
    const effective = compose(authored[0], appearance, styleId);
    const source = share({ model, styleId, prompt: effective.prompt,
      negativePrompt: composeNegativePrompt(negative, effective.appearanceNegative),
      advanced: { ...(withStyle ? { styleId, stylePrompt: authored[0] } : {}), appearance, appearancePrompt: authored[0], appearanceNegativePrompt: negative } });
    const here = withStyle ? styleReport(true) : report({ model: { state: "resolved", catalogId: model } });
    const recipe = recipeFromWorkflowShare(source, here);
    const { values } = recipeToStudioPatch({ view: "Image", recipe }, context);
    expect(recipe.uiPreserveComposedPrompt).toBeUndefined();
    expect(values.prompt).toBe(authored[0]);
    expect(values.appearance).toMatchObject(appearance);
    const replayed = compose(values.prompt, values.appearance, values.styleId);
    expect(replayed.prompt).toBe(effective.prompt);
    expect(composeNegativePrompt(values.negativePrompt, replayed.appearanceNegative)).toBe(source.negativePrompt);
    expect(workflowSettingRows(source, here).find((row) => row.key === "appearance").restored).toBe(true);
  });
});

describe("looksLikeWorkflowCandidate", () => {
  it("accepts a PNG", async () => {
    await expect(looksLikeWorkflowCandidate(pngFile())).resolves.toBe(true);
  });

  it("refuses a non-PNG without asking the server", async () => {
    // The whole point of the prescreen: the endpoint stages the WHOLE body to disk before it
    // looks at a byte, so a 400 MB TIFF would be uploaded just to be told it is not a PNG.
    const tiff = new File([new Uint8Array([0x49, 0x49, 0x2a, 0x00, 1, 2, 3, 4, 5])], "scan.tiff", {
      type: "image/tiff",
    });
    await expect(looksLikeWorkflowCandidate(tiff)).resolves.toBe(false);
    const text = new File(["a plain note, dropped by accident"], "notes.txt", {
      type: "text/plain",
    });
    await expect(looksLikeWorkflowCandidate(text)).resolves.toBe(false);
  });

  it("refuses a file over the endpoint's own cap rather than uploading it to be 413'd", async () => {
    const huge = pngFile("huge.png");
    Object.defineProperty(huge, "size", { value: MAX_WORKFLOW_INSPECT_BYTES + 1 });
    await expect(looksLikeWorkflowCandidate(huge)).resolves.toBe(false);
  });

  it("refuses a file too short to hold a signature, and a non-file", async () => {
    await expect(looksLikeWorkflowCandidate(new File([new Uint8Array([0x89])], "x.png"))).resolves.toBe(
      false,
    );
    await expect(looksLikeWorkflowCandidate(null)).resolves.toBe(false);
    await expect(looksLikeWorkflowCandidate({})).resolves.toBe(false);
  });

  it("answers false rather than throwing when the file cannot be read", async () => {
    const unreadable = {
      size: 4096,
      slice: () => ({
        arrayBuffer: () => Promise.reject(new Error("permission revoked")),
      }),
    };
    await expect(looksLikeWorkflowCandidate(unreadable)).resolves.toBe(false);
  });
});

describe("recipeFromWorkflowShare", () => {
  it("replays Ideogram 4.6 reference slots, first-reference sizing and local prompt settings", () => {
    const model = "ideogram_4_6_dev";
    const advanced = { ideogram46: { snapback: false }, enhancePrompt: true, enhanceMaxTokens: 180, enhanceTemperature: 0.5 };
    const workflow = share({ mode: "edit_image", model, advanced, width: undefined, height: undefined,
      inputs: [{ kind: "reference", count: 2 }] });
    const recipe = recipeFromWorkflowShare(workflow, report({ model: { state: "resolved", catalogId: model } }),
      { models: [{ id: model, family: "ideogram-4-6-dev" }], referenceAssetIds: ["local", "local"] });
    expect(recipe.rawAdapterSettings).toMatchObject({ ...advanced, referenceAssetIds: ["local", "local"] });
    expect(recipe.uiDimensionIntent).toEqual({ width: null, height: null });
  });

  it("retains original layout JSON and attachment-instance order when binding replacement reference assets", () => {
    const layout = { version: 1, boxes: [
      { id: "label", desc: '猫 "vase"', bbox: [0, -0.123456789012345, 1, 1] },
      { id: "removal", desc: "remove", from: "ref_image_1", reference_id: "second-instance", src_bbox: [0, 0, 1, 1], tgt_bbox: null },
    ] };
    const recipe = recipeFromWorkflowShare(share({ mode: "edit_image", model: "flux3_klein",
      advanced: { flux3_layout: layout, flux3_reference_ids: ["first-instance", "second-instance"] } }),
    report({ model: { state: "resolved", catalogId: "flux3_klein" } }),
    { referenceAssetIds: ["local-duplicate", "local-duplicate"] });
    expect(recipe.rawAdapterSettings.flux3_layout).toEqual(layout);
    expect(recipe.rawAdapterSettings.flux3_reference_ids).toEqual(["first-instance", "second-instance"]);
    expect(recipe.rawAdapterSettings.referenceAssetIds).toEqual(["local-duplicate", "local-duplicate"]);
  });
  it("keeps reference geometry intent while the model is unresolved and drops it for a non-FLUX3 family", () => {
    const workflow = share({ model: "flux3_klein", width: 16, height: undefined,
      inputs: [{ kind: "reference", count: 1 }] });
    const resolved = report({ model: { state: "resolved", catalogId: "flux3_klein" } });
    const picked = { referenceAssetIds: ["reference-83x67"] };
    expect(recipeFromWorkflowShare(workflow, resolved, { ...picked, models: [] }).uiDimensionIntent)
      .toEqual({ width: 16, height: null });
    expect(recipeFromWorkflowShare(workflow, resolved,
      { ...picked, models: [{ id: "flux3_klein", family: "flux2", type: "image" }] }))
      .not.toHaveProperty("uiDimensionIntent");
  });
  it("only assigns optional reference geometry intent to FLUX3 image workflows with picked reference slots", () => {
    const workflow = share({ model: "flux3_klein", width: 16, height: undefined,
      inputs: [{ kind: "reference", count: 1 }] });
    const resolved = report({ model: { state: "resolved", catalogId: "flux3_klein" } });
    const models = [{ id: "flux3_klein", family: "flux3", type: "image" }];
    const picked = { referenceAssetIds: ["reference-83x67"], models };
    const recipe = recipeFromWorkflowShare(workflow, resolved, picked);
    expect(recipe.uiDimensionIntent).toEqual({ width: 16, height: null });
    expect(recipe.rawAdapterSettings).not.toHaveProperty("flux3ReferenceEditing");
    expect(recipeFromWorkflowShare(workflow, resolved)).not.toHaveProperty("uiDimensionIntent");
    expect(recipeFromWorkflowShare({ ...workflow, inputs: [] }, resolved, picked)).not.toHaveProperty("uiDimensionIntent");
    expect(recipeFromWorkflowShare({ ...workflow, sceneworksWorkflow: "video" }, resolved, picked)).not.toHaveProperty("uiDimensionIntent");
    expect(recipeFromWorkflowShare(share(), report(), picked)).not.toHaveProperty("uiDimensionIntent");
    const sourceWorkflow = { ...workflow, inputs: [{ kind: "source", count: 1 }] };
    expect(recipeFromWorkflowShare(sourceWorkflow, resolved, { sourceAssetId: "source-83x67", models })
      .uiDimensionIntent).toEqual({ width: 16, height: null });
    expect(recipeFromWorkflowShare(sourceWorkflow, resolved)).not.toHaveProperty("uiDimensionIntent");
    expect(recipeFromWorkflowShare(sourceWorkflow, resolved, { sourceAssetId: " ", models }))
      .not.toHaveProperty("uiDimensionIntent");
  });
  it("populates the fields the studio's injection effect reads", () => {
    const recipe = recipeFromWorkflowShare(share(), report());
    expect(recipe.mode).toBe("text_to_image");
    expect(recipe.model).toBe("krea_2_turbo");
    expect(recipe.prompt).toBe("a lighthouse in heavy fog, cinematic");
    expect(recipe.negativePrompt).toBe("text, watermark");
    expect(recipe.normalizedSettings.width).toBe(1024);
    expect(recipe.normalizedSettings.height).toBe(1536);
    // `recipeResolution` builds "1024x1536" out of these, which is what setResolution takes.
    expect(recipe.rawAdapterSettings.steps).toBe(28);
    expect(recipe.rawAdapterSettings.guidanceScale).toBe(3.5);
    expect(recipe.rawAdapterSettings.sampler).toBe("euler");
  });

  it("drops invalid numeric controls and restores finite values as numbers", () => {
    const recipe = recipeFromWorkflowShare(
      share({
        advanced: {
          schedulerShift: "2.5",
          steps: 0,
          guidanceScale: -1.25,
          ipAdapterScale: "not a number",
          controlnetConditioningScale: Infinity,
          trueCfgScale: "NaN",
          strength: "",
          textStyleGain: {},
          controlScale: [],
        },
      }),
      report(),
    );

    expect(recipe.rawAdapterSettings).toMatchObject({
      schedulerShift: 2.5,
      steps: 0,
      guidanceScale: -1.25,
    });
    for (const key of [
      "ipAdapterScale",
      "controlnetConditioningScale",
      "trueCfgScale",
      "strength",
      "textStyleGain",
      "controlScale",
    ]) {
      expect(recipe.rawAdapterSettings).not.toHaveProperty(key);
    }
  });

  it("always asks for ONE image, whatever batch the shared file came out of", () => {
    // The envelope's seed identifies one image; `count` came from the batch the run requested.
    // Replaying both would reproduce the shared image as the first of a 4-image batch.
    const recipe = recipeFromWorkflowShare(share({ count: 4 }), report());
    expect(recipe.normalizedSettings.count).toBe(1);
  });

  it("carries sanitized pose coordinates for replay and does not invent an omitted selection", () => {
    const poses = [
      { keypoints: [[0.1, 0.2]], hands: [[[0.3, 0.4]]], face: [[0.5, 0.6]] },
      { keypoints: [[0.7, 0.8]] },
    ];
    const shared = share({ advanced: { poses, faceRestore: true } });
    const recipe = recipeFromWorkflowShare(shared, report());
    expect(recipe.rawAdapterSettings.poses).toEqual(poses);
    expect(workflowSettingRows(shared, report()).find((row) => row.key === "poses")).toMatchObject({
      restored: true,
      value: "2 poses",
    });

    const omitted = recipeFromWorkflowShare(share({ advanced: { faceRestore: true } }), report());
    expect(omitted.rawAdapterSettings).not.toHaveProperty("poses");
  });

  it("restores an explicit alternate decoder and does not invent the native default", () => {
    const selected = share({ advanced: { decoder: "wan_2_1_vae" } });
    const recipe = recipeFromWorkflowShare(selected, report());
    expect(recipe.rawAdapterSettings.decoder).toBe("wan_2_1_vae");
    expect(workflowSettingRows(selected, report()).find((row) => row.key === "decoder")).toMatchObject({
      label: "Alternate decoder",
      restored: true,
      value: "wan_2_1_vae",
    });

    const native = recipeFromWorkflowShare(share({ advanced: { steps: 28 } }), report());
    expect(native.rawAdapterSettings).not.toHaveProperty("decoder");
  });

  it("does not prefill a model this install cannot resolve", () => {
    const missing = report({
      model: {
        slug: "some_private_model",
        state: "missing",
        detail: "No model matching `some_private_model` is in this install's catalog…",
      },
      runnable: false,
    });
    const recipe = recipeFromWorkflowShare(share({ model: "some_private_model" }), missing);
    expect(recipe.model).toBeUndefined();
    expect(recipe.prompt).toBe("a lighthouse in heavy fog, cinematic");
  });

  it("does not prefill a model that is merely installable — the picker would drop it", () => {
    // `generationModelsForType` filters on `modelInstallComplete`, so an id with no row behind
    // it would set a select to a value that has no option. Named in the panel instead.
    const installable = report({
      model: {
        slug: "krea_2_turbo",
        state: "installable",
        catalogId: "krea_2_turbo",
        name: "Krea 2 Turbo",
        install: { method: "POST", path: "/api/v1/models/krea_2_turbo/download" },
        detail: "Krea 2 Turbo is in the model catalog but is not downloaded…",
      },
      runnable: false,
    });
    expect(recipeFromWorkflowShare(share(), installable).model).toBeUndefined();
    expect(workflowModelId(installable)).toBeNull();
  });

  it("selects resolved LoRAs by catalog id with their weights, and drops the rest", () => {
    const withLoras = report({
      loras: [
        {
          name: "Film Grain",
          repo: "acme/film-grain",
          weight: 0.65,
          state: "resolved",
          catalogId: "film_grain",
          detail: "Film Grain is installed.",
        },
        {
          name: "Someone's private LoRA",
          state: "missing",
          detail: "No LoRA on this install matches `Someone's private LoRA`…",
        },
        {
          name: "Aurora",
          state: "installable",
          catalogId: "aurora_v3",
          detail: "Aurora is in the LoRA catalog but is not downloaded…",
        },
      ],
      runnable: false,
    });
    expect(workflowLoras(withLoras)).toEqual([{ id: "film_grain", weight: 0.65 }]);
    expect(recipeFromWorkflowShare(share(), withLoras).loras).toEqual([
      { id: "film_grain", weight: 0.65 },
    ]);
  });

  it("carries a resolved LoRA with no recorded weight as a bare id", () => {
    const withLora = report({
      loras: [{ name: "Film Grain", state: "resolved", catalogId: "film_grain", detail: "ok" }],
    });
    expect(workflowLoras(withLora)).toEqual([{ id: "film_grain" }]);
  });

  it("keeps the style round-trip only when the style catalog has the id", () => {
    const styled = share({
      styleId: "ghibli-style",
      advanced: { styleId: "ghibli-style", stylePrompt: "a lighthouse", steps: 20 },
    });
    const resolvedStyle = report({
      styles: [
        {
          field: "styleId",
          id: "ghibli-style",
          state: "resolved",
          name: "Ghibli Style",
          detail: "ok",
        },
      ],
    });
    const kept = recipeFromWorkflowShare(styled, resolvedStyle);
    expect(kept.rawAdapterSettings.styleId).toBe("ghibli-style");
    expect(kept.rawAdapterSettings.stylePrompt).toBe("a lighthouse");

    // Unresolved: dropping both keys is what makes the studio use the already-COMPOSED prompt
    // instead of re-selecting a picker entry this catalog does not have.
    const missingStyle = report({
      styles: [
        {
          field: "styleId",
          id: "ghibli-style",
          state: "missing",
          detail: "No style matching `ghibli-style`…",
        },
      ],
      runnable: false,
    });
    const dropped = recipeFromWorkflowShare(styled, missingStyle);
    expect(dropped.rawAdapterSettings.styleId).toBeUndefined();
    expect(dropped.rawAdapterSettings.stylePrompt).toBeUndefined();
    expect(dropped.prompt).toBe("a lighthouse in heavy fog, cinematic");
  });

  it("moves the top-level upscale and fitMode into the raw settings the effect reads", () => {
    const edit = share({
      mode: "edit_image",
      fitMode: "contain",
      upscale: { enabled: true, factor: 2, engine: "seedvr2", softness: 0.2 },
    });
    const recipe = recipeFromWorkflowShare(edit, report());
    expect(recipe.mode).toBe("edit_image");
    expect(recipe.rawAdapterSettings.fitMode).toBe("contain");
    expect(recipe.rawAdapterSettings.upscale).toEqual({
      enabled: true,
      factor: 2,
      engine: "seedvr2",
      softness: 0.2,
    });
  });

  it("does not alias the envelope's own advanced map", () => {
    // The panel renders the envelope beside the recipe; a shared reference would let the
    // studio-facing edits (the style strip, the upscale graft) rewrite what is displayed.
    const source = share({ styleId: "x", advanced: { styleId: "x", stylePrompt: "raw", steps: 4 } });
    recipeFromWorkflowShare(source, report({ runnable: false }));
    expect(source.advanced.styleId).toBe("x");
    expect(source.advanced.stylePrompt).toBe("raw");
  });

  it("prefills nothing that had to be looked up when no report was supplied", () => {
    const recipe = recipeFromWorkflowShare(share());
    expect(recipe.model).toBeUndefined();
    expect(recipe.loras).toEqual([]);
    expect(recipe.prompt).toBe("a lighthouse in heavy fog, cinematic");
  });

  it("is null for a null share", () => {
    expect(recipeFromWorkflowShare(null, report())).toBeNull();
  });
});

describe("workflowReplaySeed", () => {
  it("reproduces this image's own seed, including zero", () => {
    expect(workflowReplaySeed(share({ seed: 880412 }))).toBe("880412");
    expect(workflowReplaySeed(share({ seed: 0 }))).toBe("0");
  });

  it("is null when the file recorded no seed", () => {
    expect(workflowReplaySeed(share({ seed: null }))).toBeNull();
    expect(workflowReplaySeed({})).toBeNull();
  });
});

describe("workflowUnresolved", () => {
  it("names every requirement that does not resolve, omissions included", () => {
    const rows = workflowUnresolved(
      report({
        model: { slug: "x", state: "missing", detail: "no model" },
        loras: [{ name: "y", state: "installable", detail: "not downloaded" }],
        styles: [{ field: "styleId", id: "z", state: "missing", detail: "no style" }],
        inputs: [
          { kind: "source", count: 1, state: "userSupplied", detail: "Needs a source image." },
        ],
        omitted: [{ field: "loras", detail: "The LoRA list was not recorded." }],
        runnable: false,
      }),
    );
    // `input` is absent on purpose: `ResolutionReport::runnable` excludes input images (nothing on
    // this machine could ever have supplied someone else's source image), so counting them here
    // made a perfectly runnable edit share read "2 things … cannot be reproduced on this install".
    // The panel still RENDERS every input row — this list is what the verdict counts.
    expect(rows.map((row) => row.kind)).toEqual(["model", "lora", "style", "omitted"]);
    expect(rows.map((row) => row.detail)).toContain("The LoRA list was not recorded.");
  });

  it("counts nothing for a runnable recipe that merely needs an image from the user", () => {
    const rows = workflowUnresolved(
      report({
        inputs: [
          { kind: "source", count: 1, state: "userSupplied", detail: "Needs a source image." },
        ],
        runnable: true,
      }),
    );
    expect(rows).toEqual([]);
  });

  it("is empty for a fully resolved report", () => {
    expect(workflowUnresolved(report())).toEqual([]);
    expect(workflowUnresolved(null)).toEqual([]);
  });
});

describe("display helpers", () => {
  it("labels the geometry, or nothing when the envelope carried none", () => {
    expect(workflowResolutionLabel(share())).toBe("1024 × 1536");
    expect(workflowResolutionLabel(share({ width: null, height: null }))).toBeNull();
  });

  it("shows every advanced knob in the file, labelled where a label exists", () => {
    const rows = workflowSettingRows(
      share({ advanced: { steps: 28, someFutureKnob: "on", usePid: true, stylePrompt: "hidden" } }),
    );
    const byKey = Object.fromEntries(rows.map((row) => [row.key, row]));
    expect(byKey.steps.label).toBe("Steps");
    expect(byKey.usePid.value).toBe("On");
    // A knob nobody has written a label for is still a knob that changed the image.
    expect(byKey.someFutureKnob.label).toBe("someFutureKnob");
    // Prose and structures are shown elsewhere, not squeezed into the scalar grid.
    expect(byKey.stylePrompt).toBeUndefined();
  });
});

// ---- The one table both halves read -----------------------------------------------------------

const HERE = dirname(fileURLToPath(import.meta.url));
const ENVELOPE_DOC = resolve(HERE, "../../../docs/workflow-share-envelope.md");

// The `advanced` keys the ENVELOPE can carry, read out of the pinned table in
// `docs/workflow-share-envelope.md`. That table is itself pinned to `ADVANCED_KEY_RULES` in both
// directions by `crates/sceneworks-core/tests/workflow_share_doc.rs`, so reading it here fails the
// moment a key is added to the contract and not to `ADVANCED_PREFILL` — which is what stops a new
// knob being displayed as restored while reaching no control.
function sharedAdvancedKeysFromTheContract() {
  const doc = readFileSync(ENVELOPE_DOC, "utf8");
  const block = doc.split("<!-- PINNED: advanced-shared -->")[1]?.split("<!-- END PINNED")[0] ?? "";
  const keys = [...block.matchAll(/^\|\s*`([A-Za-z][\w.]*)`\s*\|/gm)].map((match) => match[1]);
  expect(keys.length).toBeGreaterThan(20); // the parse still works
  return keys;
}

// A plausible value per key, so one envelope can carry the whole table.
function sampleValueFor(key) {
  switch (key) {
    case "lowResStart":
      return { version: 1, k: 4, scale: 0.5 };
    case "mossImageAdvanced":
      return { output: "images" };
    case "promptBatch":
    case "appearancePromptBatch":
      return ["one", "two"];
    case "appearance":
      return { film: "film-kodak-portra-400", looks: ["look-moody-dark"] };
    case "appearancePrompt":
      return "a lighthouse";
    case "appearanceNegativePrompt":
      return "blur";
    case "poses":
      return [{ keypoints: [1, 2] }, { keypoints: [3, 4] }];
    case "phases":
      return [{ steps: 4, guidance: 3.5, loras: [] }];
    case "structuredPrompt":
      return { intent: "a lighthouse" };
    case "h3ImageSampler":
      return { sampler: "lcm", sNoise: 1.1, sNoiseEnd: 0.9, noiseClipStd: 0 };
    case "nag":
      return { negativePrompt: "watermark", phi: 4, tau: 2.5, alpha: 0.25 };
    case "nagExecutionReport":
      return { phi: 4, tau: 2.5, alpha: 0.25, activeSteps: 8, totalSteps: 8 };
    case "pag":
      return { scale: 1.5, layers: [2, 5], start: 0.1, stop: 0.9 };
    case "pagExecutionReport":
      return {
        scale: 1.5,
        adaptiveScale: 0,
        layers: [2, 5],
        start: 0.1,
        stop: 0.9,
        activeSteps: 18,
        totalSteps: 28,
      };
    case "stepCache":
      return {
        enabled: true,
        strategy: "tea_cache",
        threshold: 0.15,
        firstStepsToKeep: 1,
        lastStepsToKeep: 1,
        maxConsecutiveSkips: 2,
      };
    case "stepCacheExecutionReport":
      return {
        strategy: "tea_cache",
        threshold: 0.15,
        skippedSteps: 8,
        evaluatedSteps: 20,
      };
    case "veda":
      return {
        enabled: true,
        generated: "90%",
        reference: "90%",
        fullAttentionLayers: "0",
        fullAttentionSteps: "0",
      };
    case "enhancePrompt":
    case "usePid":
    case "faceRestore":
    case "autoDuration":
    case "noAudio":
      return true;
    case "pidTarget":
      return "2k";
    case "controlMode":
      return "depth";
    case "sampler":
      return "euler";
    case "scheduler":
      return "shift";
    case "guidanceMethod":
      return "cfg";
    case "resolution":
      return "1024x1536";
    case "styleId":
      return "ghibli";
    case "stylePrompt":
      return "a lighthouse";
    case "systemMessage":
      return "You are a storyboard artist.";
    case "viewAngle":
      return "three_quarter";
    case "angleSet":
      return "turnaround_4";
    case "transformerVariant":
      return "dev";
    case "vaeDecoder":
      // The wire contract is "conv" | "diffusion" (crates/sceneworks-core/src/video_request.rs
      // `requested_ltx25_vae_decoder`); "diffvae" is the calibration-plan spelling, not this one.
      return "diffusion";
    case "autoDurationMinSeconds":
      return 3;
    case "autoDurationMaxSeconds":
      return 9;
    case "temporalUpsampleRounds":
      return 1;
    default:
      return 0.75;
  }
}

describe("ADVANCED_PREFILL is the source of truth for both the prefill and the panel", () => {
  it("classifies every advanced key the envelope contract can carry, and no others", () => {
    expect(Object.keys(ADVANCED_PREFILL).sort()).toEqual(sharedAdvancedKeysFromTheContract().sort());
  });

  it("gives every entry a known disposition, and every unapplied one a reason", () => {
    for (const entry of Object.values(ADVANCED_PREFILL)) {
      expect([PREFILL_CONTROL, PREFILL_PROMPT, PREFILL_NONE]).toContain(entry.prefill);
      expect(entry.label.length).toBeGreaterThan(0);
      if (entry.prefill === PREFILL_NONE) {
        // "Not restored" with no reason reads like a bug rather than a decision.
        expect(entry.detail?.length ?? 0).toBeGreaterThan(20);
      } else {
        expect(entry.detail).toBeUndefined();
      }
    }
  });

  // THE ANTI-DRIFT TEST. Marking is worthless if it can disagree with the prefill, so both are
  // derived from the same table against ONE envelope carrying every key: whatever the recipe
  // carries is exactly what the panel does not mark, and vice versa.
  it("marks exactly the rows the recipe does not carry", () => {
    const everyKey = Object.fromEntries(
      Object.keys(ADVANCED_PREFILL).map((key) => [key, sampleValueFor(key)]),
    );
    const here = report({
      styles: [{ field: "styleId", id: "ghibli", name: "Ghibli", state: "resolved", detail: "ok" }],
    });
    const testShare = share({ sceneworksWorkflow: "video", mode: "text_to_video", advanced: everyKey });
    const recipe = recipeFromWorkflowShare(testShare, here);
    const rows = workflowSettingRows(testShare, here);

    const carried = new Set(Object.keys(recipe.rawAdapterSettings));
    for (const row of rows) {
      expect(row.restored).toBe(carried.has(row.key));
      if (!row.restored) {
        expect(row.detail.length).toBeGreaterThan(20);
      }
    }
    // …and the unrestored ones are exactly the lanes an envelope carries that THIS studio has no
    // control for, plus `structuredPrompt`, whose caption object does not travel (sc-15952 — the
    // prompt is restored as prose instead, and the row says so). Pose coordinates now hydrate
    // session-only picker records through the ordinary pose-selection path (sc-16132).
    //
    // The remaining video-only keys (sc-15956) are here for the first reason, not the second: they
    // travel intact in a shared MP4 and replay in Video Studio, which is a different panel.
    // `textEncoderModel` is no longer in that set because Image Studio now has the same authored
    // selector and restores its opaque id.
    expect(
      rows
        .filter((row) => !row.restored)
        .map((row) => row.key)
        .sort(),
    ).toEqual([
      "angleSet",
      "autoDuration",
      "autoDurationMaxSeconds",
      "autoDurationMinSeconds",
      "bridgeRightVideoConditioningStrength",
      "chainedDenoisePasses",
      "cnScale",
      "enhanceMaxTokens",
      "enhanceTemperature",
      "flux3_layout",
      "flux3_reference_ids",
      "ideogram46",
      "imageGuidanceScale",
      "lightning",
      "lowResStart",
      "mossImageEditExecutionReport",
      "mossImageExecutionReport",
      "mossImageSampleIndex",
      "motionAnchorFrames",
      "nagExecutionReport",
      "noAudio",
      "pagExecutionReport",
      "stepCacheExecutionReport",
      "structuredPrompt",
      "systemMessage",
      "temporalUpsampleRounds",
      "timelineAction",
      "transformerVariant",
      "trimOverlap",
      "vaeDecoder",
      "videoConditioningStrength",
    ]);
  });

  it("routes a video share's complete authored Veda request to Video Studio only", () => {
    const veda = {
      enabled: true,
      generated: "90.5%",
      reference: "12",
      fullAttentionLayers: Array.from({ length: 50 }, (_, index) => index).join(","),
      fullAttentionSteps: Array.from({ length: 200 }, (_, index) => index).join(","),
    };
    const video = share({
      sceneworksWorkflow: "video",
      mode: "text_to_video",
      advanced: { veda, vedaExecution: { effective: "dense", fallbackReason: "runtime fact" } },
    });
    const recipe = recipeFromWorkflowShare(video, report());
    expect(recipe.mode).toBe("text_to_video");
    expect(recipe.rawAdapterSettings.veda).toEqual(veda);
    expect(recipe.rawAdapterSettings.vedaExecution).toBeUndefined();
    expect(workflowSettingRows(video, report()).find((row) => row.key === "veda")).toMatchObject({
      label: "Veda",
      restored: true,
      value: "Recorded",
    });

    const image = share({ advanced: { veda } });
    expect(recipeFromWorkflowShare(image, report()).rawAdapterSettings.veda).toBeUndefined();
    expect(workflowSettingRows(image, report()).find((row) => row.key === "veda")).toMatchObject({
      restored: false,
      detail: "Video Studio only.",
    });
  });

  it.each([true, false])("restores the portable LTX-2.3 mute toggle (%s) on the supported route", (noAudio) => {
    const video = share({
      sceneworksWorkflow: "video", mode: "text_to_video", model: "ltx_2_3",
      advanced: { noAudio },
    });
    const resolved = report({ model: { state: "resolved", catalogId: "ltx_2_3" } });
    const mlx = { macCapabilities: { macGatingActive: true } };
    const candle = { macCapabilities: { candleGatingActive: true } };
    expect(recipeFromWorkflowShare(video, resolved, mlx).rawAdapterSettings.noAudio).toBe(noAudio);
    expect(workflowSettingRows(video, resolved, mlx)).toEqual([
      expect.objectContaining({ label: "Mute generated audio", restored: true }),
    ]);
    for (const [source, resolution, backend] of [
      [video, resolved, candle],
      [video, report({ model: { state: "resolved", catalogId: "ltx_2_5" } }), mlx],
      [{ ...video, sceneworksWorkflow: "image" }, resolved, mlx],
    ]) {
      expect(recipeFromWorkflowShare(source, resolution, backend).rawAdapterSettings).not.toHaveProperty("noAudio");
      expect(workflowNotRestored(source, resolution, backend)).toEqual([
        expect.objectContaining({ key: "noAudio", detail: expect.stringContaining("LTX-2.3 on MLX") }),
      ]);
    }
  });

  it("replays mute against the resolved or explicitly substituted video model", () => {
    const video = share({
      sceneworksWorkflow: "video", mode: "text_to_video", model: "ltx_2_3",
      advanced: { noAudio: true },
    });
    const mlx = { macCapabilities: { macGatingActive: true } };
    const missing = report({ model: { state: "missing", catalogId: "ltx_2_3" } });
    const resolvedLtx = report({ model: { state: "resolved", catalogId: "ltx_2_3" } });
    const resolvedOther = report({ model: { state: "resolved", catalogId: "ltx_2_5" } });
    for (const [resolution, substituteModelId, expectedModel, restored] of [
      [resolvedLtx, "ltx_2_5", "ltx_2_3", true],
      [resolvedOther, "ltx_2_3", "ltx_2_5", false],
      [missing, "ltx_2_3", "ltx_2_3", true],
      [missing, "ltx_2_5", "ltx_2_5", false],
      [missing, null, undefined, false],
    ]) {
      const options = { ...mlx, substituteModelId };
      const recipe = recipeFromWorkflowShare(video, resolution, options);
      expect(recipe.model).toBe(expectedModel);
      expect(recipe.rawAdapterSettings.noAudio).toBe(restored ? true : undefined);
      expect(workflowSettingRows(video, resolution, options)[0].restored).toBe(restored);
    }
  });

  // `styleId` is the one CONDITIONAL entry: it is applied, but only when this install has the
  // style — so its row follows the report rather than the table's optimism.
  it("marks a styleId this install does not have, and restores one it does", () => {
    const styled = share({ advanced: { styleId: "ghibli", stylePrompt: "a lighthouse" } });
    const absent = workflowSettingRows(styled, report());
    expect(absent[0].key).toBe("styleId");
    expect(absent[0].restored).toBe(false);
    expect(recipeFromWorkflowShare(styled, report()).rawAdapterSettings.styleId).toBeUndefined();

    const here = report({
      styles: [{ field: "styleId", id: "ghibli", name: "Ghibli", state: "resolved", detail: "ok" }],
    });
    expect(workflowSettingRows(styled, here)[0].restored).toBe(true);
    expect(recipeFromWorkflowShare(styled, here).rawAdapterSettings.styleId).toBe("ghibli");
  });

  it("keeps a key the panel has never heard of out of the recipe, and marks it", () => {
    const unknown = share({ advanced: { someFutureKnob: "on" } });
    const rows = workflowSettingRows(unknown);
    expect(rows.map((row) => row.key)).toEqual(["someFutureKnob"]);
    expect(rows[0].restored).toBe(false);
    expect(recipeFromWorkflowShare(unknown, report()).rawAdapterSettings.someFutureKnob).toBeUndefined();
  });
});

describe("workflowNotRestored", () => {
  it("does not report replayable pose coordinates as unrestored", () => {
    const rows = workflowNotRestored(
      share({
        advanced: { steps: 28, cnScale: 0.4, poses: [{ keypoints: [] }, { keypoints: [] }] },
      }),
    );
    expect(rows.map((row) => row.key)).toEqual(["cnScale"]);
  });

  it("names a RESOLVED style preset, which is installed here and still not replayed", () => {
    const styles = [
      { field: "stylePreset", id: "cine", name: "Cinematic", state: "resolved", detail: "ok" },
    ];
    const rows = workflowNotRestored(share({ advanced: {} }), report({ styles }));
    expect(rows.map((row) => row.key)).toEqual(["stylePreset"]);
    // …and the recipe no longer carries the dead `stylePreset` assignment nothing ever read.
    expect(recipeFromWorkflowShare(share(), report({ styles })).stylePreset).toBeUndefined();
  });

  it("leaves an UNRESOLVED style preset to the report, which already blocks on it", () => {
    const styles = [
      { field: "stylePreset", id: "cine", name: "Cinematic", state: "missing", detail: "gone" },
    ];
    expect(workflowNotRestored(share({ advanced: {} }), report({ styles }))).toEqual([]);
    expect(workflowUnresolved(report({ styles, runnable: false })).map((row) => row.kind)).toEqual([
      "style",
    ]);
  });
});

describe("workflowPhases", () => {
  const loraRequirement = (name, catalogId) => ({
    name,
    state: catalogId ? "resolved" : "missing",
    catalogId: catalogId ?? undefined,
    detail: "…",
  });

  it("reindexes each phase's LoRA references onto the resolved subset", () => {
    // The envelope's indices point into the ORIGINAL request's LoRA list. `workflowLoras` drops the
    // unresolved middle entry, so index 2 has to become index 1 — leaving it alone would silently
    // activate a different adapter, which is worse than not replaying the schedule at all.
    const withLoras = report({
      loras: [
        loraRequirement("Grain", "film_grain"),
        loraRequirement("A private LoRA", null),
        loraRequirement("Turbo", "krea2_turbo_accel"),
      ],
      runnable: false,
    });
    const phases = workflowPhases(
      share({
        advanced: {
          phases: [
            { steps: 4, guidance: 3.5, loras: [] },
            { steps: 4, guidance: 0, loras: [{ index: 2, weight: 0.9 }, { index: 1 }] },
            { steps: 2, guidance: 1, loras: [{ index: 0 }] },
          ],
        },
      }),
      withLoras,
    );
    expect(phases).toEqual([
      { steps: 4, guidance: 3.5, loras: [] },
      { steps: 4, guidance: 0, loras: [{ index: 1, weight: 0.9 }] },
      { steps: 2, guidance: 1, loras: [{ index: 0 }] },
    ]);
    expect(workflowLoras(withLoras)).toEqual([{ id: "film_grain" }, { id: "krea2_turbo_accel" }]);
  });

  it("is null when the envelope carried no schedule", () => {
    expect(workflowPhases(share(), report())).toBeNull();
    expect(workflowPhases(share({ advanced: { phases: [] } }), report())).toBeNull();
    expect(recipeFromWorkflowShare(share(), report()).rawAdapterSettings.phases).toBeUndefined();
  });
});

// ---- The envelope on an imported asset (sc-15952) --------------------------------------------

describe("assetImportedWorkflow", () => {
  it("finds the envelope import recorded, and nothing else", () => {
    const envelope = { sceneworksWorkflow: "image", schemaVersion: 1 };
    expect(assetImportedWorkflow({ extra: { importedWorkflow: envelope } })).toBe(envelope);
    // The common case: an image imported from any of the billions of PNGs with no chunk in them.
    // `extra` exists; the key does not. A truthiness check on `extra` would answer yes here.
    expect(assetImportedWorkflow({ extra: { source: "upload" } })).toBeNull();
    expect(assetImportedWorkflow({ extra: {} })).toBeNull();
    expect(assetImportedWorkflow({})).toBeNull();
    expect(assetImportedWorkflow(null)).toBeNull();
    // A scalar under the key is not an envelope.
    expect(assetImportedWorkflow({ extra: { importedWorkflow: "yes" } })).toBeNull();
  });
});

// ---- What the missing-inputs view is derived from (sc-15952) ---------------------------------

describe("the missing-inputs derivations", () => {
  it("offers an install only for the state that publishes one", () => {
    // `install_for` in `workflow_resolution.rs` clears the action for every state but
    // `installable`, so a button anywhere else would be a button that cannot work.
    expect(workflowInstallable(report())).toEqual([]);
    const rows = workflowInstallable(
      report({
        model: {
          slug: "krea_2_turbo",
          state: "installable",
          catalogId: "krea_2_turbo",
          name: "Krea 2 Turbo",
          detail: "not downloaded",
          install: { method: "POST", path: "/api/v1/models/krea_2_turbo/download" },
        },
        loras: [
          { name: "Film Grain", state: "installable", catalogId: "film_grain", detail: "d" },
          { name: "Aurora v3", state: "missing", detail: "user-trained" },
          { name: "Here", state: "resolved", catalogId: "here", detail: "d" },
        ],
      }),
    );
    expect(rows.map((row) => `${row.kind}:${row.id}`)).toEqual([
      "model:krea_2_turbo",
      "lora:film_grain",
    ]);
  });

  it("tells an unknown model apart from one that merely needs downloading", () => {
    // Installing the model the file NAMES reproduces the image; substituting one does not. Only
    // the first of those gets a substitute picker.
    expect(workflowModelUnknown(report())).toBe(false);
    expect(
      workflowModelUnknown(report({ model: { slug: "x", state: "installable", detail: "d" } })),
    ).toBe(false);
    expect(workflowModelUnknown(report({ model: { slug: "x", state: "missing", detail: "d" } }))).toBe(
      true,
    );
  });

  it("expands an input requirement into one slot per image", () => {
    // `reference` travels as ONE entry carrying a count — never as N entries — so a reader that
    // maps over `inputs` renders half a two-reference recipe.
    const slots = workflowInputSlots(
      report({
        inputs: [
          { kind: "source", count: 1, state: "userSupplied", detail: "Needs a source image." },
          { kind: "reference", count: 2, state: "userSupplied", detail: "Needs 2 reference images." },
          { kind: "mask", count: 1, state: "userSupplied", detail: "Needs a mask." },
        ],
      }),
    );
    expect(slots).toHaveLength(4);
    expect(slots.map((slot) => slot.label)).toEqual([
      "Source image",
      "Reference image 1 of 2",
      "Reference image 2 of 2",
      "Mask",
    ]);
    // Only the kinds the launch seam can actually carry get a picker.
    expect(slots.map((slot) => slot.pickable)).toEqual([true, true, true, false]);
    // The report's sentence is shown once per requirement, not once per slot.
    expect(slots.map((slot) => slot.detail)).toEqual([
      "Needs a source image.",
      "Needs 2 reference images.",
      "",
      "Needs a mask.",
    ]);
    expect(slots[3].elsewhere).toContain("Image Editor");
    // The mask row names the OUTCOME of proceeding without it, not only where the control lives:
    // Image Studio has no mask control, so the CTA edits the whole frame instead of the region.
    expect(slots[3].elsewhere).toMatch(/whole image/i);
    expect(slots[3].elsewhere).toMatch(/different edit from the one you were sent/i);
  });

  it("floors an absent count at one slot, the way the report floors its own total", () => {
    const slots = workflowInputSlots(
      report({ inputs: [{ kind: "source", count: 0, state: "userSupplied", detail: "d" }] }),
    );
    expect(slots).toHaveLength(1);
  });

  it("has nothing to show for a recipe this install can run outright", () => {
    // The acceptance criterion behind the component's `return null`.
    expect(workflowHasMissingInputs(report())).toBe(false);
    expect(workflowHasMissingInputs(null)).toBe(false);
    // …including one whose only problems are ones nobody can act on. `omitted` makes the report
    // unrunnable and belongs to the report rows, not to a section of things to do.
    expect(
      workflowHasMissingInputs(
        report({
          runnable: false,
          omitted: [{ field: "loras", detail: "dropped whole" }],
          loras: [{ name: "Aurora v3", state: "missing", detail: "user-trained" }],
          styles: [{ field: "styleId", id: "ghibli", state: "missing", detail: "absent" }],
        }),
      ),
    ).toBe(false);
    // …and something for each of the three it CAN act on.
    expect(
      workflowHasMissingInputs(report({ model: { slug: "x", state: "missing", detail: "d" } })),
    ).toBe(true);
    expect(
      workflowHasMissingInputs(
        report({ inputs: [{ kind: "source", count: 1, state: "userSupplied", detail: "d" }] }),
      ),
    ).toBe(true);
  });
});

// ---- Prefilling a partially-resolvable recipe (sc-15952) -------------------------------------

describe("recipeFromWorkflowShare — the user's own answers", () => {
  const unknownModel = report({
    runnable: false,
    model: { slug: "someones_private_model", state: "missing", detail: "not here" },
    loras: [{ name: "Aurora v3", state: "missing", detail: "user-trained" }],
  });

  it("prefills everything that resolved and names no model when nothing did", () => {
    // "Partially-resolvable prefills the resolved fields and lists the rest": the prompt, the
    // geometry and the allow-listed knobs all land; the model and the LoRA do not, and neither is
    // reached for.
    const recipe = recipeFromWorkflowShare(share(), unknownModel);
    expect(recipe.prompt).toBe("a lighthouse in heavy fog, cinematic");
    expect(recipe.normalizedSettings).toEqual({ width: 1024, height: 1536, count: 1 });
    expect(recipe.rawAdapterSettings.steps).toBe(28);
    expect(recipe.rawAdapterSettings.sampler).toBe("euler");
    expect(recipe.model).toBeUndefined();
    expect(recipe.loras).toEqual([]);
  });

  it("carries a model the USER chose, and never one it chose itself", () => {
    expect(
      recipeFromWorkflowShare(share(), unknownModel, { substituteModelId: "z_image_turbo" }).model,
    ).toBe("z_image_turbo");
    // No substitute → no model, whatever the picker's placeholder happens to be.
    for (const empty of ["", null, undefined]) {
      expect(
        recipeFromWorkflowShare(share(), unknownModel, { substituteModelId: empty }).model,
      ).toBeUndefined();
    }
  });

  it("never lets a substitute displace a model this install actually resolved", () => {
    // The resolved id is what the FILE asked for. A substitute is only ever reached for when there
    // was no resolution — that is the difference between a choice and a fallback.
    expect(
      recipeFromWorkflowShare(share(), report(), { substituteModelId: "z_image_turbo" }).model,
    ).toBe("krea_2_turbo");
  });

  it("carries the reference images the user picked, in order", () => {
    const recipe = recipeFromWorkflowShare(share(), report(), {
      referenceAssetIds: ["ref_one", "ref_two"],
    });
    expect(recipe.rawAdapterSettings.referenceAssetIds).toEqual(["ref_one", "ref_two"]);
    // The single-reference control the studio has always read, so one pick lands even on a model
    // with no plural picker.
    expect(recipe.rawAdapterSettings.referenceAssetId).toBe("ref_one");
    // Nothing picked writes nothing, so a recorded recipe's own selection is never cleared.
    const bare = recipeFromWorkflowShare(share(), report());
    expect(bare.rawAdapterSettings.referenceAssetIds).toBeUndefined();
    expect(bare.rawAdapterSettings.referenceAssetId).toBeUndefined();
  });

  it("leaves a structured recipe's prompt as the prose the model received", () => {
    // The decided answer to "does the builder rehydrate?" — no. The envelope reduces
    // `structuredPrompt` to its scalars and drops the caption object, so there is nothing for the
    // builder to load; the top-level `prompt` is the exact string that made the image. The recipe
    // therefore carries no `structuredPrompt` at all rather than one the studio silently ignores.
    const structured = share({
      advanced: { structuredPrompt: { intent: "a lighthouse", runtimePrompt: "{…}" }, steps: 28 },
    });
    const recipe = recipeFromWorkflowShare(structured, report());
    expect(recipe.rawAdapterSettings.structuredPrompt).toBeUndefined();
    expect(recipe.prompt).toBe("a lighthouse in heavy fog, cinematic");
    // …and the panel says so rather than dropping it silently.
    const row = workflowSettingRows(structured, report()).find(
      (entry) => entry.key === "structuredPrompt",
    );
    expect(row.restored).toBe(false);
    expect(row.detail).toContain("restored as prose");
    expect(
      workflowNotRestored(structured, report()).some((entry) => entry.key === "structuredPrompt"),
    ).toBe(true);
  });
});


describe("MOSS exported workflow replay", () => {
 it.each(["off","unmerged_bf16","full_fp32"])("restores requested %s author options and never replays an outcome receipt",(acceleration)=>{
  const options={acceleration,max_sequence_length:1024,uncond_skip_layers:[],slg:{layers:[],scale:0.5,start:0,stop:1}};
  const workflow=share({model:"moss_image_sft",prompt:'日本語 <tag> {"items":[]}',advanced:{mossImage:options,mossImageExecutionReport:{forged:"display-only"},steps:6}});
  const recipe=recipeFromWorkflowShare(workflow,report());
  expect(recipe.rawAdapterSettings.mossImage).toEqual(options);expect(recipe.rawAdapterSettings).not.toHaveProperty("mossImageExecutionReport");expect(recipe.prompt).toBe(workflow.prompt);
  expect(workflowSettingRows(workflow).find(row=>row.key==="mossImage").restored).toBe(true);expect(workflowSettingRows(workflow).find(row=>row.key==="mossImageExecutionReport").restored).toBe(false);
 });
});

describe("PAG exported workflow replay", () => {
  it("restores authored pag options and displays pagExecutionReport without replaying it", () => {
    const pag = { scale: 1.5, layers: [2, 5], start: 0.1, stop: 0.9, adaptiveScale: 0.25 };
    const pagExecutionReport = {
      scale: 1.5,
      adaptiveScale: 0.25,
      layers: [2, 5],
      start: 0.1,
      stop: 0.9,
      activeSteps: 18,
      totalSteps: 28,
    };
    const workflow = share({
      model: "flux2_dev",
      advanced: { pag, pagExecutionReport, steps: 28 },
    });
    const recipe = recipeFromWorkflowShare(workflow, report({ model: { state: "resolved", catalogId: "flux2_dev" } }));
    expect(recipe.rawAdapterSettings.pag).toEqual(pag);
    expect(recipe.rawAdapterSettings).not.toHaveProperty("pagExecutionReport");
    const rows = workflowSettingRows(workflow);
    expect(rows.find((row) => row.key === "pag")).toMatchObject({
      label: "Perturbed-Attention Guidance",
      restored: true,
    });
    expect(rows.find((row) => row.key === "pagExecutionReport")).toMatchObject({
      label: "PAG execution receipt",
      restored: false,
      value: "Recorded",
    });
  });
});

describe("Step Cache exported workflow replay (SW-7444)", () => {
  it("restores authored stepCache options and displays stepCacheExecutionReport without replaying it", () => {
    const stepCache = {
      enabled: true,
      strategy: "tea_cache",
      threshold: 0.15,
      firstStepsToKeep: 2,
      lastStepsToKeep: 1,
      maxConsecutiveSkips: 3,
    };
    const stepCacheExecutionReport = {
      strategy: "tea_cache",
      threshold: 0.15,
      skippedSteps: 8,
      evaluatedSteps: 20,
    };
    const workflow = share({
      model: "flux2_dev",
      advanced: { stepCache, stepCacheExecutionReport, steps: 28 },
    });
    const recipe = recipeFromWorkflowShare(
      workflow,
      report({ model: { state: "resolved", catalogId: "flux2_dev" } }),
    );
    expect(recipe.rawAdapterSettings.stepCache).toEqual(stepCache);
    expect(recipe.rawAdapterSettings).not.toHaveProperty("stepCacheExecutionReport");
    const rows = workflowSettingRows(workflow);
    expect(rows.find((row) => row.key === "stepCache")).toMatchObject({
      label: "Diffusion step caching",
      restored: true,
    });
    expect(rows.find((row) => row.key === "stepCacheExecutionReport")).toMatchObject({
      label: "Step-cache execution receipt",
      restored: false,
      value: "Recorded",
    });
  });
});

describe("Low Res Start share versioning and portable import revalidation (SW-6943)", () => {
  it("emits outer schemaVersion 2 for active lowResStart and schemaVersion 1 for expressible content", () => {
    expect(isLowResStartActive(undefined)).toBe(false);
    expect(isLowResStartActive(null)).toBe(false);
    expect(isLowResStartActive(false)).toBe(false);
    expect(isLowResStartActive({ version: 1, k: 3, scale: 0.5 })).toBe(true);

    expect(workflowShareSchemaVersion({ advanced: { steps: 9 } })).toBe(WORKFLOW_SHARE_LEGACY_VERSION);
    expect(workflowShareSchemaVersion({ advanced: { lowResStart: null } })).toBe(WORKFLOW_SHARE_LEGACY_VERSION);
    expect(workflowShareSchemaVersion({ advanced: { lowResStart: false } })).toBe(WORKFLOW_SHARE_LEGACY_VERSION);
    expect(workflowShareSchemaVersion({ advanced: { lowResStart: { version: 1, k: 3, scale: 0.5 } } }))
      .toBe(WORKFLOW_SHARE_SCHEMA_VERSION);
  });

  it("refuses unknown outer schema versions, missing recipe version, and higher lowResStart.version", () => {
    const activeV2 = share({
      schemaVersion: 2,
      advanced: { steps: 9, lowResStart: { version: 1, k: 3, scale: 0.5 } },
    });
    expect(validateLowResStartShare(activeV2)).toEqual({ ok: true, schemaVersion: 2 });

    expect(validateLowResStartShare({ ...activeV2, schemaVersion: 3 })).toMatchObject({
      ok: false,
      code: "UnsupportedSchemaVersion",
      field: "schemaVersion",
    });

    expect(
      validateLowResStartShare({
        ...activeV2,
        advanced: { lowResStart: { k: 3, scale: 0.5 } },
      }),
    ).toMatchObject({
      ok: false,
      code: "MissingRecipeVersion",
      field: "advanced.lowResStart.version",
    });

    expect(
      validateLowResStartShare({
        ...activeV2,
        advanced: { lowResStart: { version: 2, k: 3, scale: 0.5 } },
      }),
    ).toMatchObject({
      ok: false,
      code: "UnsupportedSchemaVersion",
      field: "advanced.lowResStart.version",
    });
  });

  it("revalidates portable import against local route availability and records advanced.lowResStart in omitted when stripped", () => {
    const activeV2 = share({
      schemaVersion: 2,
      model: "z_image_turbo",
      width: 1024,
      height: 1024,
      advanced: { steps: 9, lowResStart: { version: 1, k: 3, scale: 0.5 } },
    });
    const supportedEntry = {
      id: "z_image_turbo",
      defaults: { steps: 9 },
      resolution: { multipleOf: 16, minDimension: 64 },
      features: { low_res_start: true },
    };
    const kept = revalidatePortableWorkflowShare(activeV2, supportedEntry);
    expect(kept.schemaVersion).toBe(2);
    expect(kept.advanced.lowResStart).toEqual({ version: 1, k: 3, scale: 0.5 });

    const unsupportedEntry = {
      id: "flux_dev",
      defaults: { steps: 28 },
      features: {},
    };
    const stripped = revalidatePortableWorkflowShare(activeV2, unsupportedEntry);
    expect(stripped.schemaVersion).toBe(1);
    expect(stripped.advanced.lowResStart).toBeUndefined();
    expect(stripped.omitted).toContain(OMITTED_LOW_RES_START);

    // 512x512 with scale=0.25 produces 128x128 < canonical minDimension 256 when resolution is omitted:
    const tooSmallGridV2 = share({
      schemaVersion: 2,
      model: "flux_dev",
      width: 512,
      height: 512,
      advanced: { steps: 28, lowResStart: { version: 1, k: 3, scale: 0.25 } },
    });
    const entryWithoutResolutionOverride = {
      id: "flux_dev",
      defaults: { steps: 28 },
      features: { low_res_start: true },
    };
    const strippedSmallGrid = revalidatePortableWorkflowShare(
      tooSmallGridV2,
      entryWithoutResolutionOverride,
    );
    expect(strippedSmallGrid.schemaVersion).toBe(1);
    expect(strippedSmallGrid.advanced.lowResStart).toBeUndefined();
    expect(strippedSmallGrid.omitted).toContain(OMITTED_LOW_RES_START);
  });

  it("restores a supported v2 low-res start workflow through recipeFromWorkflowShare into Studio state", () => {
    const fluxV2Share = share({
      schemaVersion: 2,
      model: "flux_dev",
      mode: "text_to_image",
      width: 1024,
      height: 1024,
      advanced: {
        steps: 28,
        guidanceScale: 3.5,
        sampler: "euler",
        resolution: "1024x1024",
        lowResStart: { version: 1, k: 8, scale: 0.5 },
      },
    });
    const fluxReport = report({
      model: {
        slug: "flux_dev",
        state: "resolved",
        catalogId: "flux_dev",
        name: "FLUX.1 Dev",
        detail: "FLUX.1 Dev is installed on this machine.",
      },
    });
    const fluxModels = [
      {
        id: "flux_dev",
        defaults: { steps: 28 },
        resolution: { multipleOf: 16, minDimension: 256 },
        features: { low_res_start: true },
      },
    ];

    const rows = workflowSettingRows(fluxV2Share, fluxReport, { models: fluxModels });
    const lowResRow = rows.find((row) => row.key === "lowResStart");
    expect(lowResRow).toMatchObject({
      key: "lowResStart",
      restored: true,
    });
    expect(workflowNotRestored(fluxV2Share, fluxReport, { models: fluxModels })).toEqual([]);

    const recipe = recipeFromWorkflowShare(fluxV2Share, fluxReport, { models: fluxModels });
    expect(recipe.rawAdapterSettings.lowResStart).toEqual({
      version: 1,
      k: 8,
      scale: 0.5,
    });

    const patch = recipeToStudioPatch(
      { view: "Image", recipe },
      {
        model: "flux_dev",
        advancedDefaultsModel: "flux_dev",
        mossEditActive: false,
        recipeMode: (r) => r.mode,
      },
    );
    expect(patch.values.lowResStart).toEqual({
      version: 1,
      enabled: true,
      k: 8,
      scale: 0.5,
    });
  });
});

describe("shared RefMods (SW-7369)", () => {
  const sha = (digit) => digit.repeat(64);
  const refMods = [
    // Imported here, so its file is not the sender's.
    { artifactSha256: sha("a"), catalogSha256: sha("c"), strength: 0.4, options: { copies: 2 }, state: "resolved", catalogId: "refmod_here", name: "Here", detail: "ok" },
    { artifactSha256: sha("b"), strength: 1, state: "missing", detail: "RefMod 2 of 2 (file bbbbbbbbbbbb…) is not saved on this install." },
  ];
  const refModComposition = { retention: 0.5 };

  it.each(["image", "video"])("restores the %s recipe's matched RefMods, pinned to this install's file, and names the missing one", (kind) => {
    const source = share({ sceneworksWorkflow: kind, model: "minimax_h3_image", refModComposition });
    const recipe = recipeFromWorkflowShare(source, report({ refMods }));
    expect(recipe.normalizedSettings).toMatchObject({
      refModIds: [{ id: "refmod_here", strength: 0.4, options: { copies: 2 }, artifactSha256: sha("c"), name: "Here" }],
      refModComposition,
    });
    expect(workflowUnresolved(report({ refMods }))).toEqual([{ kind: "refMod", state: "missing", detail: refMods[1].detail }]);
  });

  it("leaves no composition behind for a RefMod added later when none of the recipe's is here", () => {
    const stepCurve = { direction: "concept_at_end", shape: "ease", value: 1 };
    const restored = (composition, found) =>
      recipeFromWorkflowShare(share({ refModComposition: composition }), report({ refMods: found })).normalizedSettings;
    expect(restored(refModComposition, [refMods[1]])).not.toHaveProperty("refModComposition");
    // The step curve also acts on reference images, so it is kept as a request without RefMods keeps it.
    expect(restored({ ...refModComposition, stepCurve }, [refMods[1]]).refModComposition).toEqual({ stepCurve });
    expect(restored({ ...refModComposition, stepCurve }, refMods).refModComposition).toEqual({ ...refModComposition, stepCurve });
  });

  it("restores none for a workflow without RefMods", () => {
    const { normalizedSettings } = recipeFromWorkflowShare(share(), report());
    expect(normalizedSettings).not.toHaveProperty("refModIds");
    expect(normalizedSettings).not.toHaveProperty("refModComposition");
  });
});

describe("SW-7048 · chainedDenoisePasses share v2, decimal u64 seed, and portable revalidation", () => {
  const activePasses = {
    version: 1,
    passes: [
      {
        pass_role: "pass_0",
        steps: 10,
        denoise: 1.0,
        seed_policy: { kind: "explicit", seed: "18446744073709551615" },
      },
      {
        pass_role: "pass_1",
        steps: 6,
        denoise: 0.45,
        transition: { kind: "renoise" },
      },
    ],
  };

  it("emits schemaVersion 2 only when active and validates decimal u64 seeds and version bounds", () => {
    expect(isChainedDenoisePassesActive(null)).toBe(false);
    expect(isChainedDenoisePassesActive(false)).toBe(false);
    expect(isChainedDenoisePassesActive(activePasses)).toBe(true);
    expect(workflowShareSchemaVersion({ advanced: {} })).toBe(WORKFLOW_SHARE_LEGACY_VERSION);
    expect(workflowShareSchemaVersion({ advanced: { chainedDenoisePasses: activePasses } })).toBe(
      WORKFLOW_SHARE_SCHEMA_VERSION,
    );

    const v2Share = share({
      schemaVersion: WORKFLOW_SHARE_SCHEMA_VERSION,
      model: "flux_dev",
      advanced: { chainedDenoisePasses: activePasses },
    });
    expect(validateChainedDenoisePassesShare(v2Share)).toMatchObject({ ok: true, schemaVersion: 2 });

    // Active under schemaVersion 1 is refused.
    expect(
      validateChainedDenoisePassesShare({ ...v2Share, schemaVersion: 1 }),
    ).toMatchObject({ ok: false, code: "Malformed", field: "schemaVersion" });

    // Unknown nested version is refused.
    expect(
      validateChainedDenoisePassesShare({
        ...v2Share,
        advanced: { chainedDenoisePasses: { ...activePasses, version: 2 } },
      }),
    ).toMatchObject({ ok: false, code: "UnsupportedSchemaVersion", field: "advanced.chainedDenoisePasses.version" });

    // Invalid decimal u64 seed is refused.
    expect(
      validateChainedDenoisePassesShare({
        ...v2Share,
        advanced: {
          chainedDenoisePasses: {
            version: 1,
            passes: [{ pass_role: "pass_0", steps: 10, denoise: 1.0, seed_policy: { kind: "explicit", seed: "18446744073709551616" } }],
          },
        },
      }),
    ).toMatchObject({ ok: false, code: "Malformed" });
  });

  it("revalidates portable import onto supported vs unsupported routes and restores into ImageStudio patch", () => {
    const v2Share = share({
      schemaVersion: WORKFLOW_SHARE_SCHEMA_VERSION,
      model: "flux_dev",
      advanced: { chainedDenoisePasses: activePasses },
    });

    const supported = revalidatePortableWorkflowShare(v2Share, {
      id: "flux_dev",
      features: { chained_denoise_passes: true },
    });
    expect(supported.schemaVersion).toBe(WORKFLOW_SHARE_SCHEMA_VERSION);
    expect(supported.advanced.chainedDenoisePasses).toEqual(activePasses);

    const unsupported = revalidatePortableWorkflowShare(v2Share, {
      id: "flux3_klein",
      features: { chained_denoise_passes: false },
    });
    expect(unsupported.schemaVersion).toBe(WORKFLOW_SHARE_LEGACY_VERSION);
    expect(unsupported.advanced.chainedDenoisePasses).toBeUndefined();
    expect(unsupported.omitted).toContain(OMITTED_CHAINED_DENOISE_PASSES);

    const recipe = recipeFromWorkflowShare(
      v2Share,
      report({ model: { state: "resolved", catalogId: "flux_dev", detail: "ok" } }),
    );
    expect(recipe.rawAdapterSettings.chainedDenoisePasses).toEqual(activePasses);

    const patch = recipeToStudioPatch(
      { view: "Image", recipe },
      {
        model: "flux_dev",
        advancedDefaultsModel: "flux_dev",
        mossEditActive: false,
        recipeMode: (r) => r.mode,
      },
    );
    expect(patch.values.chainedDenoisePasses.enabled).toBe(true);
    expect(patch.values.chainedDenoisePasses.passes[0].explicit_seed).toBe("18446744073709551615");
  });

  it("validates pass transitions, history, seed_policy kinds, phases exclusion, and whole-job limits", () => {
    const mkShare = (passes, extraAdvanced = {}, extraShare = {}) =>
      share({
        schemaVersion: WORKFLOW_SHARE_SCHEMA_VERSION,
        model: "flux_dev",
        ...extraShare,
        advanced: {
          chainedDenoisePasses: { version: 1, passes },
          ...extraAdvanced,
        },
      });

    // Pass 0 cannot use continue; pass > 0 cannot use start.
    expect(
      validateChainedDenoisePassesShare(mkShare([{ transition: { kind: "continue" } }])),
    ).toMatchObject({ ok: false, code: "Malformed", field: "advanced.chainedDenoisePasses.passes[0].transition" });
    expect(
      validateChainedDenoisePassesShare(
        mkShare([{ transition: { kind: "start" } }, { transition: { kind: "start" } }]),
      ),
    ).toMatchObject({ ok: false, code: "Malformed", field: "advanced.chainedDenoisePasses.passes[1].transition" });

    // Unknown transition kind, unknown key, zero factors/dims are refused.
    expect(
      validateChainedDenoisePassesShare(mkShare([{ transition: { kind: "bogus" } }])),
    ).toMatchObject({ ok: false, code: "Malformed" });
    expect(
      validateChainedDenoisePassesShare(mkShare([{ transition: { kind: "start", extra: 1 } }])),
    ).toMatchObject({ ok: false, code: "Malformed" });
    expect(
      validateChainedDenoisePassesShare(
        mkShare([
          { transition: { kind: "start" } },
          { transition: { kind: "latent_resample", spatial_factor: [0, 2], temporal_factor: 1 } },
        ]),
      ),
    ).toMatchObject({ ok: false, code: "Malformed" });
    expect(
      validateChainedDenoisePassesShare(
        mkShare([
          { transition: { kind: "start" } },
          { transition: { kind: "pixel_round_trip", width: 0, height: 1024 } },
        ]),
      ),
    ).toMatchObject({ ok: false, code: "Malformed" });

    // history="carry" refused on pass 0 and across non-continue transitions; allowed on continue.
    expect(
      validateChainedDenoisePassesShare(mkShare([{ history: "carry" }])),
    ).toMatchObject({ ok: false, code: "Malformed", field: "advanced.chainedDenoisePasses.passes[0].history" });
    expect(
      validateChainedDenoisePassesShare(
        mkShare([{ transition: { kind: "start" } }, { transition: { kind: "renoise" }, history: "carry" }]),
      ),
    ).toMatchObject({ ok: false, code: "Malformed", field: "advanced.chainedDenoisePasses.passes[1].history" });
    expect(
      validateChainedDenoisePassesShare(
        mkShare([{ transition: { kind: "start" } }, { transition: { kind: "continue" }, history: "carry" }]),
      ),
    ).toMatchObject({ ok: true });

    // Invalid seed_policy kind is refused; valid kinds pass.
    expect(
      validateChainedDenoisePassesShare(mkShare([{ seed_policy: { kind: "random_junk" } }])),
    ).toMatchObject({ ok: false, code: "Malformed", field: "advanced.chainedDenoisePasses.passes[0].seed_policy" });
    expect(
      validateChainedDenoisePassesShare(mkShare([{ seed_policy: { kind: "absolute_domain_separated" } }])),
    ).toMatchObject({ ok: true });

    // revalidatePortableWorkflowShare strips chainedDenoisePasses when combined with active phases.
    const withPhases = mkShare(activePasses.passes, { phases: [{ steps: 10 }] });
    const revalPhases = revalidatePortableWorkflowShare(withPhases, {
      id: "krea_2_raw",
      features: { chained_denoise_passes: true },
    });
    expect(revalPhases.advanced.chainedDenoisePasses).toBeUndefined();
    expect(revalPhases.omitted).toContain(OMITTED_CHAINED_DENOISE_PASSES);

    // revalidatePortableWorkflowShare strips chainedDenoisePasses when exceeding whole-job limits.
    const heavyPasses = Array.from({ length: 16 }, (_, i) => ({
      pass_role: `p_${i}`,
      steps: 180,
      denoise: 1.0,
      sampler: "heun",
      guidance: 7.0,
      guidance_operator: "pag",
    }));
    const overLimits = mkShare(heavyPasses, {}, { count: 4 });
    const revalOver = revalidatePortableWorkflowShare(overLimits, {
      id: "flux_dev",
      defaults: { steps: 28, guidanceScale: 3.5 },
      features: { chained_denoise_passes: true },
    });
    expect(revalOver.advanced.chainedDenoisePasses).toBeUndefined();
    expect(revalOver.omitted).toContain(OMITTED_CHAINED_DENOISE_PASSES);
  });

  it("refuses incompatible per-pass sampler/PAG and honors authoritative shared validation on import", async () => {
    const shareWithSampler = {
      sceneworksWorkflow: "image",
      schemaVersion: 2,
      model: "flux_dev",
      mode: "text_to_image",
      prompt: "studio portrait",
      width: 1024,
      height: 1024,
      advanced: {
        chainedDenoisePasses: {
          version: 1,
          passes: [{ pass_role: "base", steps: 12, sampler: "dpmpp_2m", denoise: 1.0 }],
        },
      },
    };
    const eulerOnlyModel = {
      id: "flux_dev",
      features: { chained_denoise_passes: true },
      defaults: { steps: 20, sampler: "euler", guidanceScale: 3.5 },
      limits: { samplers: ["euler"] },
    };
    const strippedSampler = revalidatePortableWorkflowShare(shareWithSampler, eulerOnlyModel);
    expect(strippedSampler.advanced.chainedDenoisePasses).toBeUndefined();
    expect(strippedSampler.omitted).toContain(OMITTED_CHAINED_DENOISE_PASSES);

    const rowsSampler = workflowSettingRows(shareWithSampler, null, { models: [eulerOnlyModel] });
    expect(rowsSampler.find((row) => row.key === "chainedDenoisePasses")?.restored).toBe(false);

    // PAG guidance_operator on a target without PAG support is stripped.
    const shareWithPag = {
      ...shareWithSampler,
      advanced: {
        chainedDenoisePasses: {
          version: 1,
          passes: [{ pass_role: "base", steps: 12, guidance_operator: "pag", denoise: 1.0 }],
        },
      },
    };
    const strippedPag = revalidatePortableWorkflowShare(shareWithPag, eulerOnlyModel);
    expect(strippedPag.advanced.chainedDenoisePasses).toBeUndefined();
    expect(strippedPag.omitted).toContain(OMITTED_CHAINED_DENOISE_PASSES);

    // Authoritative shared request-validation transport (`validateChainedDenoiseImport`) refusal
    // strips chainedDenoisePasses and marks the setting as not restored.
    const previousTestServer = globalThis.__sceneworksOptionsTestServer;
    globalThis.__sceneworksOptionsTestServer = async ({ requests }) =>
      requests.map(() => ({
        state: "invalid",
        refusal: {
          field: "advanced.chainedDenoisePasses.passes[0].sampler",
          detail: "pass 0 sampler 'dpmpp_2m' is not supported by 'flux_dev'",
        },
        metadataSource: "server",
        liveChecks: "server",
      }));
    try {
      const serverResult = await validateChainedDenoiseImport(shareWithSampler, {
        modelEntry: { id: "flux_dev", features: { chained_denoise_passes: true } },
      });
      expect(serverResult).toMatchObject({ state: "invalid" });
      const rowsFromServer = workflowSettingRows(shareWithSampler, null, {
        models: [{ id: "flux_dev", features: { chained_denoise_passes: true } }],
        chainedValidation: serverResult,
      });
      expect(rowsFromServer.find((row) => row.key === "chainedDenoisePasses")?.restored).toBe(false);
    } finally {
      globalThis.__sceneworksOptionsTestServer = previousTestServer;
    }
  });

  it("reindexes chained-pass adapter overrides onto the compacted restored LoRA stack", () => {
    const shareWithAdapters = {
      sceneworksWorkflow: "image",
      schemaVersion: 2,
      model: "flux_dev",
      mode: "text_to_image",
      prompt: "editorial portrait",
      width: 1024,
      height: 1024,
      advanced: {
        chainedDenoisePasses: {
          version: 1,
          passes: [
            {
              pass_role: "base",
              steps: 10,
              denoise: 1.0,
              adapters: [
                { adapter: 0, weight: 0.5 },
                { adapter: 1, weight: 0.2 },
              ],
            },
            {
              pass_role: "refine",
              steps: 6,
              denoise: 0.4,
              transition: { kind: "renoise" },
              adapters: [{ adapter: 2, weight: 0.8 }],
            },
          ],
        },
      },
    };
    // Original LoRA stack [A, B, C] where A (index 0) is missing, leaving [B -> 0, C -> 1].
    const report = {
      model: { state: "resolved", catalogId: "flux_dev", name: "FLUX.1 [dev]" },
      loras: [
        { state: "missing", name: "A" },
        { state: "resolved", catalogId: "lora-b", name: "B" },
        { state: "resolved", catalogId: "lora-c", name: "C" },
      ],
    };
    const reindexed = workflowChainedDenoisePasses(shareWithAdapters, report);
    expect(reindexed.passes[0].adapters).toEqual([{ adapter: 0, weight: 0.2 }]);
    expect(reindexed.passes[1].adapters).toEqual([{ adapter: 1, weight: 0.8 }]);

    const recipe = recipeFromWorkflowShare(shareWithAdapters, report, {
      models: [{ id: "flux_dev", features: { chained_denoise_passes: true } }],
    });
    expect(recipe.rawAdapterSettings.chainedDenoisePasses.passes[0].adapters).toEqual([
      { adapter: 0, weight: 0.2 },
    ]);
    expect(recipe.rawAdapterSettings.chainedDenoisePasses.passes[1].adapters).toEqual([
      { adapter: 1, weight: 0.8 },
    ]);
  });
});
