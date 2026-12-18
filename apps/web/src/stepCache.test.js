import { describe, expect, it } from "vitest";
import { buildImageJobAdvanced } from "./imageJobAdvanced.js";
import { IMAGE_OPTION_REGISTRY } from "./optionPanels/imageSchema.js";
import { VIDEO_OPTION_REGISTRY } from "./optionPanels/videoSchema.js";
import { buildOptionContext, evaluatePredicate } from "./optionPanels/predicates.js";
import { IMAGE_CUSTOM_RENDERERS } from "./screens/imageStudio/imageOptionRenderers.jsx";
import { VIDEO_CUSTOM_RENDERERS } from "./screens/videoStudio/videoOptionRenderers.jsx";
import { useVideoSubmission } from "./screens/videoStudio/useVideoSubmission.js";
import { resolveStepCache, stepCacheDefaults, stepCacheFromRecipe } from "./stepCache.js";

function baseImageState(overrides = {}) {
  return {
    resolution: "1024x1024",
    sendStructured: false,
    sampler: "default",
    scheduler: "default",
    schedulerShift: "",
    stepsOverride: "",
    guidanceOverride: "",
    guidanceMethod: "cfg",
    flashAttn: true,
    promptEnhance: false,
    enhancePrompt: false,
    selectedModel: { id: "flux2_dev", family: "flux2-dev", type: "image" },
    transparentBackground: false,
    showTierPicker: false,
    quantTier: "",
    tierExplicit: false,
    showPidToggle: false,
    usePid: false,
    pidTarget: "4k",
    showDecoderPicker: false,
    decoder: "native",
    mode: "text_to_image",
    referenceAssetId: "",
    hideReferenceStrength: false,
    ipAdapterScale: 0.6,
    identityStructure: false,
    controlnetScale: 0.8,
    variationStrength: false,
    trueCfgScale: 1.0,
    supportsImg2img: false,
    img2imgReferenceAssetId: "",
    img2imgStrength: 0.5,
    supportsTextStyle: false,
    textStyleGain: 1.0,
    viewAngles: [],
    viewAngle: "",
    posePayload: [],
    faceRestore: false,
    controlActive: false,
    multiPhaseActive: false,
    phases: [],
    ...overrides,
  };
}

describe("diffusion step caching (SW-7444 / OPT-17)", () => {
  it("defaults to OFF and omits stepCache from image job advanced payload", () => {
    const defaults = stepCacheDefaults();
    expect(defaults.enabled).toBe(false);
    expect(resolveStepCache({ options: defaults })).toEqual({ block: null, error: null });

    const advDefault = buildImageJobAdvanced(baseImageState());
    expect(advDefault).not.toHaveProperty("stepCache");

    const advNull = buildImageJobAdvanced(baseImageState({ stepCache: null }));
    expect(advNull).not.toHaveProperty("stepCache");
  });

  it("emits stepCache cleanly on explicit opt-in including zero-skip floor and bounds", () => {
    const resolved = resolveStepCache({
      options: {
        enabled: true,
        strategy: "tea_cache",
        threshold: "0.15",
        firstStepsToKeep: "2",
        lastStepsToKeep: "1",
        maxConsecutiveSkips: "3",
      },
      applicable: true,
    });
    expect(resolved).toEqual({
      block: {
        enabled: true,
        strategy: "tea_cache",
        threshold: 0.15,
        firstStepsToKeep: 2,
        lastStepsToKeep: 1,
        maxConsecutiveSkips: 3,
      },
      error: null,
    });

    const adv = buildImageJobAdvanced(baseImageState({ stepCache: resolved.block }));
    expect(adv.stepCache).toEqual(resolved.block);

    // Exact zero-skip floor (threshold == 0) is valid and forwarded.
    const zeroFloor = resolveStepCache({
      options: { enabled: true, strategy: "first_block_cache", threshold: "0" },
      applicable: true,
    });
    expect(zeroFloor).toEqual({
      block: {
        enabled: true,
        strategy: "first_block_cache",
        threshold: 0,
      },
      error: null,
    });
  });

  it("omits stepCache when not applicable and fails closed on invalid bounds or distilled modes", () => {
    // Non-applicable model silently omits even if enabled in sticky state.
    expect(
      resolveStepCache({
        options: { enabled: true, strategy: "tea_cache", threshold: "0.15" },
        applicable: false,
      }),
    ).toEqual({ block: null, error: null });

    // Negative threshold fails closed.
    const neg = resolveStepCache({
      options: { enabled: true, strategy: "first_block_cache", threshold: "-0.05" },
      applicable: true,
    });
    expect(neg.block).toBeNull();
    expect(neg.error).toMatch(/threshold/i);

    // Non-integer protected step bound fails closed.
    const badBound = resolveStepCache({
      options: { enabled: true, threshold: "0.12", firstStepsToKeep: "1.5" },
      applicable: true,
    });
    expect(badBound.block).toBeNull();
    expect(badBound.error).toMatch(/non-negative integer/i);

    // Distilled modes fail closed cleanly.
    expect(
      resolveStepCache({
        options: { enabled: true, threshold: "0.12" },
        applicable: true,
        lightning: true,
      }).error,
    ).toMatch(/Lightning/i);

    expect(
      resolveStepCache({
        options: { enabled: true, threshold: "0.12" },
        applicable: true,
        transformerVariant: "distilled",
      }).error,
    ).toMatch(/distilled/i);

    expect(
      resolveStepCache({
        options: { enabled: true, threshold: "0.12" },
        applicable: true,
        sampler: "lcm",
      }).error,
    ).toMatch(/samplers/i);
  });

  it("restores active and inactive recipes cleanly via stepCacheFromRecipe", () => {
    expect(stepCacheFromRecipe(undefined).enabled).toBe(false);
    expect(stepCacheFromRecipe(null).enabled).toBe(false);
    expect(stepCacheFromRecipe({}).enabled).toBe(false);
    expect(stepCacheFromRecipe({ enabled: false, threshold: 0.15 }).enabled).toBe(false);

    expect(
      stepCacheFromRecipe({
        strategy: "tea_cache",
        threshold: 0,
        first_steps_to_keep: 2,
        last_steps_to_keep: 1,
        max_consecutive_skips: 4,
      }),
    ).toEqual({
      enabled: true,
      strategy: "tea_cache",
      threshold: "0",
      firstStepsToKeep: "2",
      lastStepsToKeep: "1",
      maxConsecutiveSkips: "4",
    });
  });

  it("registers stepCache custom renderer in both Image and Video registries and excludes distilled turbo siblings in panel schema", () => {
    expect(typeof IMAGE_CUSTOM_RENDERERS.stepCache).toBe("function");
    expect(typeof VIDEO_CUSTOM_RENDERERS.stepCache).toBe("function");

    const imageSpec = IMAGE_OPTION_REGISTRY.byId("advanced.stepCache");
    const videoSpec = VIDEO_OPTION_REGISTRY.byId("advanced.stepCache");
    expect(imageSpec?.ui?.renderer).toBe("stepCache");
    expect(videoSpec?.ui?.renderer).toBe("stepCache");

    for (const [model, expected] of [
      [{ id: "flux2_dev", family: "flux2-dev", type: "image" }, true],
      [{ id: "qwen_image_2_1", family: "qwen-image-2-1", type: "image" }, true],
      [{ id: "qwen_image_2_1_turbo", family: "qwen-image-2-1", type: "image" }, false],
      [{ id: "sd3_5_large", family: "sd3", type: "image" }, true],
      [{ id: "sd3_5_large_turbo", family: "sd3", type: "image" }, false],
      [{ id: "ideogram_4", family: "ideogram", type: "image" }, true],
      [{ id: "ideogram_4_turbo", family: "ideogram", type: "image" }, false],
      [{ id: "flux2_klein_9b", family: "flux2-klein", type: "image" }, false],
    ]) {
      expect(
        evaluatePredicate(imageSpec.appliesWhen, buildOptionContext({ operation: "text_to_image", model })),
      ).toBe(expected);
    }

    for (const [model, expected] of [
      [{ id: "wan_2_2", family: "wan-video", type: "video" }, true],
      [{ id: "ltx_2_3", family: "ltx-video", type: "video" }, true],
      [{ id: "ltx_2_5", family: "ltx-video", type: "video" }, true],
      [{ id: "mochi_1", family: "mochi", type: "video" }, true],
      [{ id: "unlisted_video", family: "unlisted-video", type: "video" }, false],
    ]) {
      expect(
        evaluatePredicate(videoSpec.appliesWhen, buildOptionContext({ operation: "text_to_video", model })),
      ).toBe(expected);
    }
  });

  it("emits stepCache in useVideoSubmission only when explicitly enabled", () => {
    const baseVideoArgs = {
      submitting: false,
      executionTierBlockMessage: null,
      setSubmitting: () => {},
      stackActive: false,
      composedStack: {},
      createVideoJob: async () => ({}),
      mode: "text_to_video",
      styleApplied: false,
      composedStylePrompt: "",
      prompt: "ocean waves",
      supportsNegativePrompt: true,
      negativePrompt: "",
      model: "wan_2_2",
      duration: 2,
      fps: 24,
      width: 832,
      height: 480,
      quality: "balanced",
      seed: "",
      selectedPreset: null,
      outgoingSourceClipAssetIds: [],
      outgoingReferenceAssetIds: [],
      outgoingReferenceAudioAssetIds: [],
      selectedLoras: [],
      effectiveLoraWeight: () => 1,
      veda: { enabled: false },
      resolution: "832x480",
      durationHint: "",
      motion: "static",
      selectedTrack: null,
      replacementMode: "face_only",
      replacementModeLabels: { face_only: "Face Only" },
      selectedModel: { id: "wan_2_2", family: "wan-video", type: "video" },
      flashAttn: true,
      lossyAttention: null,
      stepCache: null,
      supportsTextEncoderSelection: false,
      showTorchQuantization: false,
      quantization: "auto",
      selectedTierQuantize: null,
      sampler: "default",
      scheduler: "default",
      schedulerShift: "",
      showLightning: false,
      lightning: false,
      lightningActive: false,
      stepsPinned: false,
      stepsOffMenu: false,
      stepsOverride: "",
      supportsGuidance: true,
      guidanceOverride: "",
      showsLegacyLtxGuidanceControls: false,
      showClipStrength: false,
    };

    const offDraft = useVideoSubmission(baseVideoArgs).draft;
    expect(offDraft.advanced).not.toHaveProperty("stepCache");

    const optIn = { enabled: true, strategy: "first_block_cache", threshold: 0.12 };
    const onDraft = useVideoSubmission({ ...baseVideoArgs, stepCache: optIn }).draft;
    expect(onDraft.advanced.stepCache).toEqual(optIn);
  });
});
