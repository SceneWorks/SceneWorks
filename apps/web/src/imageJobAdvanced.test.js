import { describe, expect, it } from "vitest";

import { buildImageJobAdvanced, imageStrictControlAdvanced } from "./imageJobAdvanced.js";

// sc-8854 (F-052): the `advanced` payload is the app's highest-drift surface — every
// conditional spread encodes an omit-when-default rule that keeps saved recipes
// byte-identical across releases. These tests pin those rules so the extraction from
// ImageStudio.submit() is provably behavior-preserving and future edits stay honest.

// A state shaped so every optional spread is OFF: the payload should carry only the
// always-present keys (resolution + flashAttn:false when flashAttn is off).
function offState(overrides = {}) {
  return {
    resolution: "1024x1024",
    sendStructured: false,
    submitIntent: "",
    submitCaption: null,
    submitBackend: null,
    sampler: "default",
    scheduler: "default",
    schedulerShift: "",
    stepsOverride: "",
    guidanceOverride: "",
    guidanceMethod: "cfg",
    supportsTextEncoderSelection: false,
    textEncoderModel: "default",
    defaultTextEncoderId: "default",
    flashAttn: true,
    promptEnhance: false,
    enhancePrompt: false,


    showTierPicker: false,
    quantTier: "default",
    showPidToggle: false,
    usePid: false,
    showDecoderPicker: false,
    decoder: "native",
    mode: "text_to_image",
    referenceAssetId: null,
    hideReferenceStrength: false,
    ipAdapterScale: 0.8,
    identityStructure: false,
    controlnetScale: 0.5,
    variationStrength: false,
    trueCfgScale: 4,
    viewAngles: false,
    viewAngle: "",
    posePayload: [],
    faceRestore: false,
    controlActive: false,
    activeControlMode: null,
    controlPassthroughId: null,
    effectiveControlScale: 0.7,
    supportsImg2img: false,
    img2imgReferenceAssetId: null,
    img2imgStrength: 0.5,
    supportsTextStyle: false,
    textStyleGain: 1.0,
    ...overrides,
  };
}

const flux3 = (id) => ({ id, family: "flux3", type: "image" });

it.each([
  ["fp8_e4m3_scalar", "Scaled FP8 (E4M3)"],
  ["int8-convrot", "INT8-ConvRot"],
  ["nvfp4", "NVFP4"],
])("uses the %s source even with saved conversion controls", (format, label) => {
  const selectedModel = { sourcePrecision: { format, label } };
  for (const quantTier of ["q4", "q8", "bf16", "int8-convrot", "nvfp4", "fp8r", "w4a8"]) {
    const advanced = buildImageJobAdvanced(offState({
      selectedModel, quantTier, tierExplicit: true, showTierPicker: true,
    }));
    for (const key of ["quantTier", "mlxQuantize", "mlxQuantizeExplicit", "convRot"]) {
      expect(advanced).not.toHaveProperty(key);
    }
  }
  expect(buildImageJobAdvanced(offState({
    selectedModel,
  }))).not.toHaveProperty("mlxQuantize");
});

describe("buildImageJobAdvanced", () => {
  it.each(["flux3_klein", "flux3_klein_base", "flux3_custom"])("emits original nondefault layout and ordered attachment ids for %s", (model) => {
    const flux3Layout = { version: 1, boxes: [
      { id: "placement", desc: '猫 "vase"', bbox: [0, -0.123456789012345, 1, 1] },
      { id: "remove", desc: "remove vase", from: "ref_image_1", reference_id: "second", src_bbox: [0, 0, 1, 1], tgt_bbox: null },
    ] };
    const flux3ReferenceIds = ["first", "second"];
    const advanced = buildImageJobAdvanced(offState({ model, selectedModel: flux3(model), flux3Layout, flux3ReferenceIds }));
    expect(advanced.flux3_layout).toBe(flux3Layout);
    expect(advanced.flux3_reference_ids).toEqual(flux3ReferenceIds);
    expect(advanced).not.toHaveProperty("strength");
  });

  it("omits layout defaults and prevents stale layout leaking to unsupported models", () => {
    const flux3Layout = { version: 1, boxes: [{ id: "placement", desc: "vase", bbox: [0, 0, 1, 1] }] };
    for (const model of ["flux2_dev", "flux3_unreleased", undefined]) {
      const selectedModel = model ? { id: model, family: model === "flux2_dev" ? "flux2" : "other", type: "image" } : undefined;
      const advanced = buildImageJobAdvanced(offState({ model, selectedModel, flux3Layout, flux3ReferenceIds: ["slot"] }));
      expect(advanced).not.toHaveProperty("flux3_layout");
      expect(advanced).not.toHaveProperty("flux3_reference_ids");
    }
    expect(buildImageJobAdvanced(offState({ model: "flux3_klein", selectedModel: flux3("flux3_klein"), flux3Layout: { version: 1, boxes: [] } })))
      .toEqual({ resolution: "1024x1024" });
  });
  it("emits only the always-present keys when every optional knob is at its default", () => {
    const advanced = buildImageJobAdvanced(offState());
    // flashAttn:true (default-on) is omitted; nothing else leaks.
    expect(advanced).toEqual({ resolution: "1024x1024" });
  });

  it("emits flashAttn:false only when flash attention is toggled off", () => {
    expect(buildImageJobAdvanced(offState({ flashAttn: true }))).not.toHaveProperty("flashAttn");
    expect(buildImageJobAdvanced(offState({ flashAttn: false })).flashAttn).toBe(false);
  });

  it("emits lossyAttention only as an explicit, resolved opt-in (SW-6132)", () => {
    expect(buildImageJobAdvanced(offState())).not.toHaveProperty("lossyAttention");
    expect(buildImageJobAdvanced(offState({ lossyAttention: null }))).not.toHaveProperty("lossyAttention");
    expect(buildImageJobAdvanced(offState({ lossyAttention: { int8: {} } })).lossyAttention).toEqual({ int8: {} });
    expect(
      buildImageJobAdvanced(offState({ lossyAttention: { sol: { topkRatio: 0.5 } } })).lossyAttention,
    ).toEqual({ sol: { topkRatio: 0.5 } });
  });

  it("omits sampler/scheduler when default and includes them otherwise", () => {
    expect(buildImageJobAdvanced(offState())).not.toHaveProperty("sampler");
    const custom = buildImageJobAdvanced(offState({ sampler: "euler", scheduler: "karras" }));
    expect(custom.sampler).toBe("euler");
    expect(custom.scheduler).toBe("karras");
  });

  it("omits the bundled encoder and emits only an explicit alternate encoder", () => {
    expect(
      buildImageJobAdvanced(
        offState({
          supportsTextEncoderSelection: true,
          textEncoderModel: "default",
          defaultTextEncoderId: "default",
        }),
      ),
    ).not.toHaveProperty("textEncoderModel");

    expect(
      buildImageJobAdvanced(
        offState({
          supportsTextEncoderSelection: true,
          textEncoderModel: "text_encoder_0123456789abcdef0123456789abcdef",
          defaultTextEncoderId: "default",
        }),
      ).textEncoderModel,
    ).toBe("text_encoder_0123456789abcdef0123456789abcdef");
  });

  it("preserves an unavailable authored encoder id so the API can fail closed", () => {
    const advanced = buildImageJobAdvanced(
      offState({
        supportsTextEncoderSelection: true,
        textEncoderModel: "text_encoder_removed",
        defaultTextEncoderId: "default",
      }),
    );
    expect(advanced.textEncoderModel).toBe("text_encoder_removed");
  });

  it("emits advanced.strength only for an img2img model with a reference (sc-8593)", () => {
    // No img2img support → omitted even with a reference asset present.
    expect(
      buildImageJobAdvanced(offState({ img2imgReferenceAssetId: "ref-1", img2imgStrength: 0.4 })),
    ).not.toHaveProperty("strength");
    // img2img model but no reference picked → omitted.
    expect(
      buildImageJobAdvanced(offState({ supportsImg2img: true, img2imgReferenceAssetId: null })),
    ).not.toHaveProperty("strength");
    // img2img model + a picked reference → the full-range strength rides advanced.
    expect(
      buildImageJobAdvanced(
        offState({ supportsImg2img: true, img2imgReferenceAssetId: "ref-1", img2imgStrength: 0.4 }),
      ).strength,
    ).toBe(0.4);
  });

  it("emits advanced.textStyleGain only for a Krea model off the 1.0 default (sc-11878)", () => {
    // No text-style support → omitted even off-default.
    expect(
      buildImageJobAdvanced(offState({ textStyleGain: 1.5 })),
    ).not.toHaveProperty("textStyleGain");
    // Supported but at the 1.0 no-op default → omitted (recipes stay byte-identical).
    expect(
      buildImageJobAdvanced(offState({ supportsTextStyle: true, textStyleGain: 1.0 })),
    ).not.toHaveProperty("textStyleGain");
    // Supported + off-default → rides advanced.
    expect(
      buildImageJobAdvanced(offState({ supportsTextStyle: true, textStyleGain: 1.5 })).textStyleGain,
    ).toBe(1.5);
  });

  it("emits advanced.phases only when multi-phase is active AND non-empty (sc-13885)", () => {
    // The canonical S4 example is ALREADY serialized (index-shaped) by the time it reaches the
    // builder — serializePhases runs in ImageStudio, where the selected-LoRA list resolves ids.
    const canonicalPhases = [
      { steps: 4, guidance: 3.5, loras: [] },
      { steps: 4, guidance: 0, loras: [{ index: 0 }] },
    ];
    // Inactive (editor off / non-Krea model) → NOTHING emitted even with a phase list present, so a
    // single-phase Raw job is byte-for-byte unchanged.
    expect(
      buildImageJobAdvanced(offState({ multiPhaseActive: false, phases: canonicalPhases })),
    ).toEqual({ resolution: "1024x1024" });
    // Active but empty → still omitted.
    expect(
      buildImageJobAdvanced(offState({ multiPhaseActive: true, phases: [] })),
    ).not.toHaveProperty("phases");
    // Active + non-empty → the phase list rides advanced.phases VERBATIM (the worker's parse shape).
    expect(
      buildImageJobAdvanced(offState({ multiPhaseActive: true, phases: canonicalPhases })).phases,
    ).toEqual(canonicalPhases);
  });

  it("omits guidanceMethod for the engine no-op 'cfg' and rides a non-default method", () => {
    expect(buildImageJobAdvanced(offState({ guidanceMethod: "cfg" }))).not.toHaveProperty("guidanceMethod");
    expect(buildImageJobAdvanced(offState({ guidanceMethod: "cfg_pp" })).guidanceMethod).toBe("cfg_pp");
  });

  it("sends explicit finite shift independently of the selected scheduler", () => {
    // An explicit shift also applies to the native scheduler.
    expect(
      buildImageJobAdvanced(offState({ scheduler: "default", schedulerShift: "3" })).schedulerShift,
    ).toBe(3);
    // Curated scheduler + finite shift → coerced to Number and sent.
    expect(
      buildImageJobAdvanced(offState({ scheduler: "karras", schedulerShift: "3" })).schedulerShift,
    ).toBe(3);
    // Invalid and cleared overrides are omitted, so the engine retains its own default.
    expect(
      buildImageJobAdvanced(offState({ scheduler: "karras", schedulerShift: "abc" })),
    ).not.toHaveProperty("schedulerShift");
    for (const schedulerShift of ["", null, undefined]) {
      expect(buildImageJobAdvanced(offState({ scheduler: "default", schedulerShift }))).not.toHaveProperty("schedulerShift");
    }
    expect(buildImageJobAdvanced(offState({ schedulerShift: "18.375" })).schedulerShift).toBe(18.375);

  });

  it("coerces step/guidance overrides and omits empty strings", () => {
    expect(buildImageJobAdvanced(offState({ stepsOverride: "", guidanceOverride: "" }))).toEqual({
      resolution: "1024x1024",
    });
    const set = buildImageJobAdvanced(offState({ stepsOverride: "28", guidanceOverride: "3.5" }));
    expect(set.steps).toBe(28);
    expect(set.guidanceScale).toBe(3.5);
  });

  it("emits enhancePrompt only when the model declares the toggle and it is on", () => {
    expect(buildImageJobAdvanced(offState({ promptEnhance: true, enhancePrompt: false }))).not.toHaveProperty(
      "enhancePrompt",
    );
    expect(buildImageJobAdvanced(offState({ promptEnhance: false, enhancePrompt: true }))).not.toHaveProperty(
      "enhancePrompt",
    );
    expect(
      buildImageJobAdvanced(offState({ promptEnhance: true, enhancePrompt: true })).enhancePrompt,
    ).toBe(true);
  });

  it("maps the picked quant tier to mlxQuantize (bf16->0, q8->8, q4->4) and omits the 'default' pseudo-tier", () => {
    expect(buildImageJobAdvanced(offState({ showTierPicker: true, quantTier: "q4" })).mlxQuantize).toBe(4);
    expect(buildImageJobAdvanced(offState({ showTierPicker: true, quantTier: "bf16" })).mlxQuantize).toBe(0);
    // "default" → tierQuantize null → omitted.
    expect(buildImageJobAdvanced(offState({ showTierPicker: true, quantTier: "default" }))).not.toHaveProperty(
      "mlxQuantize",
    );
  });

  it("marks mlxQuantizeExplicit only for a deliberate pick, so the worker downtiers only the default (sc-10733)", () => {
    // A deliberate/sticky pick → the worker HONORS it (no silent downtier).
    const explicit = buildImageJobAdvanced(offState({ quantTier: "q8", tierExplicit: true }));
    expect(explicit.mlxQuantize).toBe(8);
    expect(explicit.mlxQuantizeExplicit).toBe(true);
    // The pure default (no sticky) omits the flag → the worker may capability-downtier it. Additive, so
    // default recipes stay byte-identical (no new key).
    const dflt = buildImageJobAdvanced(offState({ quantTier: "q8", tierExplicit: false }));
    expect(dflt.mlxQuantize).toBe(8);
    expect(dflt).not.toHaveProperty("mlxQuantizeExplicit");
    // Never emitted without a tier (non-matrix / "default" pseudo-tier).
    expect(
      buildImageJobAdvanced(offState({ quantTier: "default", tierExplicit: true })),
    ).not.toHaveProperty("mlxQuantizeExplicit");
  });

  it("carries the resolved tier even when the picker is hidden — single-tier install (sc-12090)", () => {
    // The #1516 leak: only one tier installed → picker hidden (`showTierPicker: false`) → the tier
    // state (e.g. q4) was dropped, so the worker defaulted to q8 against a tier the user never
    // downloaded. Now the resolved tier rides the payload regardless of the picker's visibility.
    expect(buildImageJobAdvanced(offState({ showTierPicker: false, quantTier: "q4" })).mlxQuantize).toBe(4);
    expect(buildImageJobAdvanced(offState({ showTierPicker: false, quantTier: "q8" })).mlxQuantize).toBe(8);
    // A non-matrix model keeps `quantTier` empty/"default" → still omitted (without a model-specific override).
    expect(buildImageJobAdvanced(offState({ showTierPicker: false, quantTier: "default" }))).not.toHaveProperty(
      "mlxQuantize",
    );
  });

  it("emits convRot (not mlxQuantize) for the INT8-ConvRot tier (sc-9300)", () => {
    const advanced = buildImageJobAdvanced(
      offState({ showTierPicker: true, quantTier: "int8-convrot" }),
    );
    expect(advanced.convRot).toBe(true);
    // The online-rotation int8 DiT is not a bits-based quant, so it must NOT leak an mlxQuantize.
    expect(advanced).not.toHaveProperty("mlxQuantize");
    // convRot is only emitted when the tier picker is shown AND int8-convrot is picked.
    expect(buildImageJobAdvanced(offState({ showTierPicker: false, quantTier: "int8-convrot" }))).not.toHaveProperty(
      "convRot",
    );
    expect(buildImageJobAdvanced(offState({ showTierPicker: true, quantTier: "q4" }))).not.toHaveProperty("convRot");
  });

  it("emits quantTier (not mlxQuantize) for the NVFP4 tier (sc-11042)", () => {
    const advanced = buildImageJobAdvanced(offState({ showTierPicker: true, quantTier: "nvfp4" }));
    expect(advanced.quantTier).toBe("nvfp4");
    // NVFP4 is not a bits-based quant (~4.5 effective bits/weight), so it must NOT leak an
    // mlxQuantize — `4` there would select the int4-affine q4 tier (epic 11037 SC#5 aliasing).
    expect(advanced).not.toHaveProperty("mlxQuantize");
    // …and it is a different tier from int8-convrot, so it never sends that signal either.
    expect(advanced).not.toHaveProperty("convRot");
    // quantTier is only emitted when the tier picker is shown AND nvfp4 is picked.
    expect(
      buildImageJobAdvanced(offState({ showTierPicker: false, quantTier: "nvfp4" })),
    ).not.toHaveProperty("quantTier");
  });

  it("emits quantTier (never mlxQuantize or convRot) for the W4A8 tier, picker shown or not (SW-6135)", () => {
    for (const showTierPicker of [true, false]) {
      const advanced = buildImageJobAdvanced(offState({ showTierPicker, quantTier: "w4a8" }));
      expect(advanced.quantTier).toBe("w4a8");
      // int4 weights: `4` would select the int4-affine q4 tier, so no bit count may ride along.
      expect(advanced).not.toHaveProperty("mlxQuantize");
      expect(advanced).not.toHaveProperty("mlxQuantizeExplicit");
      expect(advanced).not.toHaveProperty("convRot");
    }
  });

  // epic 11037 SC#5: no existing tier's payload changes. A q4/q8/bf16 pick never carries the NVFP4
  // label, so it can never be silently re-routed to the FP4 tier — on Blackwell or anywhere else.
  it("never emits quantTier for a bits-based tier (sc-11042)", () => {
    for (const [tier, bits] of [
      ["q4", 4],
      ["q8", 8],
      ["bf16", 0],
    ]) {
      const advanced = buildImageJobAdvanced(offState({ showTierPicker: true, quantTier: tier }));
      expect(advanced).not.toHaveProperty("quantTier");
      // …and the tier's own mlxQuantize value is untouched.
      expect(advanced.mlxQuantize).toBe(bits);
    }
  });

  it("emits usePid only when the PiD toggle is shown and on", () => {
    expect(buildImageJobAdvanced(offState({ showPidToggle: false, usePid: true }))).not.toHaveProperty("usePid");
    expect(buildImageJobAdvanced(offState({ showPidToggle: true, usePid: true })).usePid).toBe(true);
  });

  it("emits an alternate decoder only for an available picker selection and never with PiD", () => {
    expect(buildImageJobAdvanced(offState({ decoder: "wan_2_1_vae" }))).not.toHaveProperty("decoder");
    expect(buildImageJobAdvanced(offState({ showDecoderPicker: true, decoder: "native" }))).not.toHaveProperty(
      "decoder",
    );
    expect(
      buildImageJobAdvanced(offState({ showDecoderPicker: true, decoder: "wan_2_1_vae" })).decoder,
    ).toBe("wan_2_1_vae");
    expect(
      buildImageJobAdvanced(
        offState({
          showDecoderPicker: true,
          decoder: "wan_2_1_vae",
          showPidToggle: true,
          usePid: true,
        }),
      ),
    ).not.toHaveProperty("decoder");
  });

  it("emits pidTarget only for a shown+on PiD toggle set to 2k (4k is the worker default)", () => {
    // 2K → emitted alongside usePid.
    const twoK = buildImageJobAdvanced(offState({ showPidToggle: true, usePid: true, pidTarget: "2k" }));
    expect(twoK.pidTarget).toBe("2k");
    expect(twoK.usePid).toBe(true);
    // 4K (default) → omitted, keeping existing usePid recipes byte-identical.
    expect(buildImageJobAdvanced(offState({ showPidToggle: true, usePid: true, pidTarget: "4k" }))).not.toHaveProperty(
      "pidTarget",
    );
    // 2K but PiD off / toggle hidden → never emitted (can't shrink a native-VAE gen).
    expect(buildImageJobAdvanced(offState({ showPidToggle: true, usePid: false, pidTarget: "2k" }))).not.toHaveProperty(
      "pidTarget",
    );
    expect(buildImageJobAdvanced(offState({ showPidToggle: false, usePid: true, pidTarget: "2k" }))).not.toHaveProperty(
      "pidTarget",
    );
  });

  it("embeds a structured-prompt recipe only for structured submissions", () => {
    expect(buildImageJobAdvanced(offState({ sendStructured: false }))).not.toHaveProperty("structuredPrompt");
    const structured = buildImageJobAdvanced(
      offState({ sendStructured: true, submitIntent: "a cat", submitCaption: { subject: "cat" }, submitBackend: "llm" }),
    );
    expect(structured.structuredPrompt).toMatchObject({ intent: "a cat", magicPromptBackend: "llm", edited: false });
  });

  describe("character-reference gating", () => {
    const charRef = { mode: "character_image", referenceAssetId: "ref-1" };

    it("gates ipAdapterScale on a character reference that is not hidden", () => {
      expect(buildImageJobAdvanced(offState(charRef)).ipAdapterScale).toBe(0.8);
      expect(
        buildImageJobAdvanced(offState({ ...charRef, hideReferenceStrength: true })),
      ).not.toHaveProperty("ipAdapterScale");
      // No reference → omitted regardless.
      expect(buildImageJobAdvanced(offState({ mode: "character_image", referenceAssetId: null }))).not.toHaveProperty(
        "ipAdapterScale",
      );
    });

    it("gates controlnetConditioningScale on identityStructure + reference", () => {
      expect(
        buildImageJobAdvanced(offState({ ...charRef, identityStructure: true, controlnetScale: 0.6 }))
          .controlnetConditioningScale,
      ).toBe(0.6);
      expect(buildImageJobAdvanced(offState({ ...charRef, identityStructure: false }))).not.toHaveProperty(
        "controlnetConditioningScale",
      );
    });

    it("suppresses viewAngle when a pose is selected (pose supersedes head angle)", () => {
      const base = { ...charRef, viewAngles: true, viewAngle: "three_quarter" };
      expect(buildImageJobAdvanced(offState(base)).viewAngle).toBe("three_quarter");
      expect(
        buildImageJobAdvanced(offState({ ...base, posePayload: [{ id: "p1", keypoints: [] }] })),
      ).not.toHaveProperty("viewAngle");
    });
  });

  describe("pose + strict control", () => {
    it("emits poses + faceRestore when a pose payload is present", () => {
      const poses = [{ id: "p1", keypoints: [1, 2] }];
      const advanced = buildImageJobAdvanced(offState({ posePayload: poses, faceRestore: true }));
      expect(advanced.poses).toBe(poses);
      expect(advanced.faceRestore).toBe(true);
    });

    it("rides controlMode only for a non-pose active control mode, plus controlScale whenever active", () => {
      const pose = buildImageJobAdvanced(offState({ controlActive: true, activeControlMode: "pose" }));
      expect(pose).not.toHaveProperty("controlMode");
      expect(pose.controlScale).toBe(0.7);

      const canny = buildImageJobAdvanced(
        offState({ controlActive: true, activeControlMode: "canny", effectiveControlScale: 0.9 }),
      );
      expect(canny.controlMode).toBe("canny");
      expect(canny.controlScale).toBe(0.9);
    });

    it("rides controlImage only for a passthrough control map", () => {
      expect(buildImageJobAdvanced(offState({ controlPassthroughId: null }))).not.toHaveProperty("controlImage");
      expect(
        buildImageJobAdvanced(offState({ controlActive: true, controlPassthroughId: "map-1" })).controlImage,
      ).toBe("map-1");
    });
  });
});

// sc-25681: Iris-3B's controls. A shift-axis model sends its shift with no scheduler picked; the
// resolved CFG interval and a non-default caption-overflow policy ride verbatim; and every one of
// them is absent when not set, so other models' payloads stay byte-identical.
describe("buildImageJobAdvanced — sc-25681 sampling controls", () => {
  it("sends explicit shift without requiring an axis flag or scheduler menu", () => {
    expect(buildImageJobAdvanced(offState({ schedulerShift: 4, supportsSchedulerShift: true })).schedulerShift).toBe(4);
    expect(buildImageJobAdvanced(offState({ schedulerShift: 4 })).schedulerShift).toBe(4);
    expect(
      buildImageJobAdvanced(offState({ schedulerShift: 2, scheduler: "karras" })).schedulerShift,
    ).toBe(2);
  });

  it("carries the interval and policy only when set", () => {
    const set = buildImageJobAdvanced(offState({ cfgInterval: [0.1, 0.9], captionOverflow: "error" }));
    expect(set.cfgInterval).toEqual([0.1, 0.9]);
    expect(set.captionOverflow).toBe("error");
    const unset = buildImageJobAdvanced(offState({ cfgInterval: null, captionOverflow: "default" }));
    expect(unset).not.toHaveProperty("cfgInterval");
    expect(unset).not.toHaveProperty("captionOverflow");
    expect(buildImageJobAdvanced(offState())).not.toHaveProperty("cfgInterval");
  });
});

// SW-7106: MiniMax-H3-Image's sampler block rides `advanced.h3ImageSampler` only when the studio
// resolved one (LCM or Euler); every other model sends nothing.
describe("buildImageJobAdvanced — SW-7106 MiniMax-H3-Image sampler", () => {
  it("carries the resolved block verbatim and omits it otherwise", () => {
    const block = { sampler: "lcm", sNoise: 1.1, sNoiseEnd: 0.9, noiseClipStd: 0 };
    expect(buildImageJobAdvanced(offState({ h3ImageSampler: block })).h3ImageSampler).toEqual(block);
    expect(buildImageJobAdvanced(offState({ h3ImageSampler: null }))).not.toHaveProperty("h3ImageSampler");
    expect(buildImageJobAdvanced(offState())).not.toHaveProperty("h3ImageSampler");
  });
});

// SW-6942: Two-phase low-resolution start recipe rides `advanced.lowResStart` only when enabled
// and resolved on a participating noise-start route; disabled or non-participating routes omit it.
describe("buildImageJobAdvanced — SW-6942 lowResStart", () => {
  it("carries the resolved lowResStart block verbatim and omits it when disabled", () => {
    const block = { version: 1, k: 8, scale: 0.5 };
    expect(buildImageJobAdvanced(offState({ lowResStart: block })).lowResStart).toEqual(block);
    expect(buildImageJobAdvanced(offState({ lowResStart: null }))).not.toHaveProperty("lowResStart");
    expect(buildImageJobAdvanced(offState())).not.toHaveProperty("lowResStart");
  });
});

// SW-7523: Image Studio's NAG gate reads `imageStrictControlAdvanced`; the builder emits exactly
// those strict-control carriers, so the gate never disagrees with the request the server validates.
describe("buildImageJobAdvanced - SW-7523 strict-control carriers", () => {
  it("emits exactly the carriers imageStrictControlAdvanced reports, in the builder's key order", () => {
    const pose = [{ id: "pose_1" }];
    for (const state of [
      {},
      { posePayload: pose, faceRestore: true },
      { controlActive: true, activeControlMode: "pose" },
      { controlActive: true, activeControlMode: "canny", controlPassthroughId: "map" },
      { controlActive: true, activeControlMode: "pose", controlOverlayId: "overlay" },
      { controlOverlayId: "overlay" },
    ]) {
      const carriers = imageStrictControlAdvanced(offState(state));
      const advanced = buildImageJobAdvanced(offState(state));
      for (const key of ["poses", "controlMode", "controlImage", "controlWeights"]) {
        expect(advanced[key]).toEqual(carriers[key]);
        expect(Object.hasOwn(advanced, key)).toBe(Object.hasOwn(carriers, key));
      }
    }
    const keys = Object.keys(buildImageJobAdvanced(offState({
      posePayload: pose, controlActive: true, activeControlMode: "canny",
      controlPassthroughId: "map", controlOverlayId: "overlay",
    })));
    const order = ["poses", "faceRestore", "controlMode", "controlImage", "controlScale", "controlWeights"];
    expect(keys.filter((key) => order.includes(key))).toEqual(order);
  });
});