import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import JSON5 from "json5";
import { describe, expect, it } from "vitest";
import {
  AUDIO_MODES,
  DEFAULT_CAPABILITIES,
  DEFAULT_DOCUMENT_MODEL_ID,
  VIDEO_MODES,
  VECTOR_MODES,
  activeGatingBackend,
  angleModelUsable,
  audioModelServesMode,
  audioModelUsable,
  availableModels,
  blockedModels,
  characterModelUsable,
  candleVideoTierPickerAvailable,
  documentDownloadOffers,
  documentModelUsable,
  featureBlock,
  gatingActive,
  generationModelsForType,
  downloadOffersFor,
  hasUsableModelFor,
  imageModelServesMode,
  imageModelUsable,
  isValidCapabilitiesPayload,
  lokrOnWanBlocked,
  ltxIcLoraRequired,
  hiresFixUnsupported,
  isFlux3ImageModel,
  missingRequiredModels,
  modelBlock,
  modelFeatureBlock,
  pickDocumentModelId,
  poseModelUsable,
  reasonText,
  servedBackend,
  supportedControlModes,
  controlOverlayBaseModelFor,
  trainingKernelBlocked,
  upscaleEngineBlocked,
  videoModeBlock,
  videoModelServesMode,
  videoModelUsable,
  visionCaptionModelUsable,
  vectorModelAvailability,
  vectorModelServesMode,
  vectorModelUsable,
  wanLightningAvailable,
  wanPairedLoraAvailable,
} from "./modelEligibility.js";
import { VISION_CAPTION_MODEL_ID } from "./constants.js";
import { fallbackModels } from "./testSupport/builtinModels.js";

const caps = DEFAULT_CAPABILITIES; // gating off → Mac blocks are no-ops

it("derives Wan A14B Lightning and paired-LoRA controls from shipped catalog facts", () => {
  const expected = ["wan_2_2_i2v_14b", "wan_2_2_t2v_14b"];
  expect(fallbackModels.filter(wanLightningAvailable).map((model) => model.id).sort()).toEqual(expected);
  expect(fallbackModels.filter(wanPairedLoraAvailable).map((model) => model.id).sort()).toEqual(expected);
  const imported = { ...fallbackModels.find((model) => model.id === expected[0]), importedSource: { ownershipMode: "managed" } };
  expect(wanLightningAvailable(imported)).toBe(false);
  expect(wanPairedLoraAvailable(imported)).toBe(false);
});

// The API serves only the download rows whose `platforms` include the host OS
// (`retain_downloads_for_os`), and the Lightning distill pair is a macOS-only row. Availability
// must not depend on that filtered list: the Candle worker fetches the pair on first use.
it("serves the Wan A14B Lightning toggle on every platform's catalog", () => {
  const forOs = (model, os) => {
    const downloads = model.downloads ?? [];
    if (!downloads.some((row) => row.platforms)) return model;
    return { ...model, downloads: downloads.filter((row) => !row.platforms || row.platforms.includes(os)) };
  };
  for (const os of ["macos", "windows", "linux"]) {
    const catalog = fallbackModels.map((model) => forOs(model, os));
    expect(catalog.filter(wanLightningAvailable).map((model) => model.id).sort(), os)
      .toEqual(["wan_2_2_i2v_14b", "wan_2_2_t2v_14b"]);
    expect(catalog.filter(wanPairedLoraAvailable).map((model) => model.id).sort(), os)
      .toEqual(["wan_2_2_i2v_14b", "wan_2_2_t2v_14b"]);
  }
  const t2v = fallbackModels.find((model) => model.id === "wan_2_2_t2v_14b");
  expect(forOs(t2v, "windows").downloads.some((row) => row.repo === "lightx2v/Wan2.2-Lightning")).toBe(false);
});

it("requires IC-LoRA only for the shipped LTX generations and their clip modes", () => {
  const expected = ["ltx_2_3", "ltx_2_3_eros", "ltx_2_5"];
  expect(fallbackModels.filter((model) => ltxIcLoraRequired(model, "video_bridge")).map((model) => model.id).sort()).toEqual(expected);
  const ltx = fallbackModels.find((model) => model.id === "ltx_2_3");
  expect(ltxIcLoraRequired(ltx, "text_to_video")).toBe(false);
  expect(ltxIcLoraRequired({ ...ltx, importedSource: { ownershipMode: "managed" } }, "video_bridge")).toBe(false);
});

it("derives the seven native Candle video tier pickers from shipped variant ladders", () => {
  expect(fallbackModels.filter(candleVideoTierPickerAvailable).map((model) => model.id).sort()).toEqual([
    "ltx_2_5", "minimax_h3", "minimax_h3_ref", "scail2_14b",
    "wan_2_2", "wan_2_2_i2v_14b", "wan_2_2_t2v_14b",
  ]);
  const ltx25 = fallbackModels.find((model) => model.id === "ltx_2_5");
  expect(candleVideoTierPickerAvailable({ ...ltx25, importedSource: { ownershipMode: "managed" } })).toBe(false);
});

it("excludes Hires.fix only through the typed supportsHiresFix fact", () => {
  const lightning = { id: "realvisxl_lightning", family: "sdxl", type: "image",
    defaults: { steps: 5 }, image: { supportsHiresFix: false } };
  expect(hiresFixUnsupported(lightning)).toBe(true);
  // A user override of the default step count cannot re-enable Hires.fix.
  expect(hiresFixUnsupported({ ...lightning, defaults: { steps: 30 } })).toBe(true);
  // A 5-step SDXL entry without the fact (or with it true) is not excluded.
  const fiveStep = { id: "other_sdxl", family: "sdxl", type: "image", defaults: { steps: 5 } };
  expect(hiresFixUnsupported(fiveStep)).toBe(false);
  expect(hiresFixUnsupported({ ...fiveStep, image: { supportsHiresFix: true } })).toBe(false);
  expect(hiresFixUnsupported(undefined)).toBe(false);
});

it("detects the FLUX.3 image family by family and type, not by id", () => {
  expect(isFlux3ImageModel({ id: "flux3_custom", family: "flux3", type: "image" })).toBe(true);
  expect(isFlux3ImageModel({ id: "flux3_klein", family: "flux3", type: "video" })).toBe(false);
  expect(isFlux3ImageModel({ id: "flux3_klein", family: "flux2", type: "image" })).toBe(false);
  expect(isFlux3ImageModel(undefined)).toBe(false);
});

describe("modelEligibility predicates", () => {
  it("uses the provider's overlay catalog for imported Krea fine tunes", () => {
    for (const id of ["kreamania", "sick_ollie"]) {
      expect(controlOverlayBaseModelFor({ id, ui: {
        controlOverlay: true, controlOverlayBaseModel: "krea_2_turbo",
      } })).toBe("krea_2_turbo");
    }
    expect(controlOverlayBaseModelFor({ id: "krea_2_turbo", ui: { controlOverlay: true } }))
      .toBe("krea_2_turbo");
    expect(controlOverlayBaseModelFor({ id: "unrelated" })).toBeNull();
  });
  it("routes StarVector image_to_svg by backend and offers missing installs", () => {
    const model = {
      id: "starvector_1b",
      type: "vector",
      capabilities: ["image_to_svg"],
      vector: { providers: {
        mlx: { id: "mlx-starvector-1b", available: true },
        candle: { id: "candle-starvector-1b", available: true },
      } },
      installState: "installed",
      cacheState: "complete",
    };
    expect(VECTOR_MODES).toEqual(["image_to_svg", "text_to_svg"]);
    expect(vectorModelServesMode(model, "image_to_svg", { platform: "macos" })).toBe(true);
    expect(vectorModelServesMode(model, "text_to_svg", { platform: "macos" })).toBe(false);
    expect(vectorModelAvailability(model, "image_to_svg", { platform: "macos" })).toMatchObject({
      available: true,
      backend: "mlx",
      providerId: "mlx-starvector-1b",
    });
    const missing = { ...model, installState: "missing", cacheState: "missing", downloadable: true };
    expect(vectorModelAvailability(missing, "image_to_svg", { platform: "win32" })).toMatchObject({
      available: false,
      reason: "model_missing",
      backend: "candle",
    });
    expect(downloadOffersFor([missing], vectorModelUsable, { platform: "win32" })).toEqual([missing]);
    const unavailable = {
      ...model,
      vector: { providers: { ...model.vector.providers, candle: {
        id: "candle-starvector-1b",
        available: false,
        reason: "pending_terminal_inference_pin",
      } } },
    };
    expect(vectorModelAvailability(unavailable, "image_to_svg", { platform: "win32" })).toMatchObject({
      available: false,
      reason: "pending_terminal_inference_pin",
      backend: "candle",
    });

    const eightB = {
      ...model,
      id: "starvector_8b",
      vector: { providers: {
        mlx: { id: "mlx-starvector-8b", available: false, reason: "pending_terminal_candidate" },
        candle: { id: "candle-starvector-8b", available: false, reason: "pending_terminal_candidate" },
      } },
    };
    expect(vectorModelAvailability(eightB, "image_to_svg", { platform: "win32" })).toMatchObject({
      available: false,
      backend: "candle",
      reason: "pending_terminal_candidate",
    });
    expect(vectorModelServesMode(eightB, "text_to_svg", { platform: "win32" })).toBe(false);
  });

  it("imageModelUsable matches image models serving a mode, rejects other types", () => {
    expect(imageModelUsable({ type: "image", capabilities: ["text_to_image"] }, caps)).toBe(true);
    expect(imageModelUsable({ type: "image", capabilities: ["edit_image"] }, caps)).toBe(true);
    expect(imageModelUsable({ type: "image", capabilities: [] }, caps)).toBe(false);
    expect(imageModelUsable({ type: "video", capabilities: ["text_to_image"] }, caps)).toBe(false);
    expect(imageModelUsable({ type: "image", capabilities: ["style_variations"] }, caps)).toBe(false);
  });

  // sc-13634 (#1780) made ImageStudio's picker treat an ABSENT capability array as a legacy
  // record that served Text; this shared mirror had kept the old `?? []` reading, so the two
  // disagreed for exactly those records. The distinction that matters is absent vs explicit:
  // an explicit [] (or an edit-only list) must still never serve Text.
  it("imageModelServesMode treats an ABSENT capability array as legacy Text, but not an explicit one", () => {
    expect(imageModelServesMode({ type: "image" }, "text_to_image", caps)).toBe(true);
    expect(imageModelUsable({ type: "image" }, caps)).toBe(true);

    expect(imageModelServesMode({ type: "image", capabilities: [] }, "text_to_image", caps)).toBe(false);
    expect(
      imageModelServesMode({ type: "image", capabilities: ["edit_image"] }, "text_to_image", caps),
    ).toBe(false);
    // A legacy record still only serves Text — the other three modes need a real declaration.
    expect(imageModelServesMode({ type: "image" }, "edit_image", caps)).toBe(false);
    expect(imageModelServesMode({ type: "image" }, "character_image", caps)).toBe(false);
    expect(imageModelServesMode({ type: "image" }, "style_variations", caps)).toBe(false);
  });

  it("videoModelUsable matches video models with a video capability", () => {
    expect(videoModelUsable({ type: "video", capabilities: ["text_to_video"] }, caps)).toBe(true);
    expect(videoModelUsable({ type: "video", capabilities: ["animate_character"] }, caps)).toBe(true);
    expect(videoModelUsable({ type: "video", capabilities: [] }, caps)).toBe(false);
    expect(videoModelUsable({ type: "image", capabilities: ["text_to_video"] }, caps)).toBe(false);
    const eros = { type: "video", macOnly: true, capabilities: ["text_to_video"] };
    expect(videoModelUsable(eros, { ...caps, platform: "macos" })).toBe(true);
    expect(videoModelUsable(eros, { ...caps, platform: "windows" })).toBe(false);
    expect(videoModelUsable(eros, { ...caps, platform: "linux" })).toBe(false);
    expect(videoModelUsable(eros, { ...caps, platform: "" })).toBe(false);
  });

  it("SC-18902 withdraws Eros from off-Mac pickers and offers without hiding base LTX", () => {
    const windows = { ...caps, platform: "windows" };
    const base = {
      id: "ltx_2_3",
      type: "video",
      capabilities: ["text_to_video"],
      installState: "installed",
      downloadable: true,
    };
    const eros = {
      id: "ltx_2_3_eros",
      type: "video",
      macOnly: true,
      capabilities: ["text_to_video"],
      installState: "missing",
      downloadable: false,
      usable: false,
      recommended: true,
    };
    expect(generationModelsForType([base, eros], "video").map((model) => model.id)).toEqual(["ltx_2_3"]);
    expect(downloadOffersFor([eros], videoModelUsable, windows)).toEqual([]);
    expect(videoModelUsable(base, windows)).toBe(true);

    const unknownFallback = fallbackModels.filter((model) =>
      videoModelUsable(model, { ...caps, platform: "" }),
    );
    expect(unknownFallback.some((model) => model.id === "ltx_2_3_eros")).toBe(false);
    expect(unknownFallback.some((model) => model.id === "ltx_2_3")).toBe(true);

    const macEros = { ...eros, installState: "missing", downloadable: true, usable: true };
    expect(downloadOffersFor([macEros], videoModelUsable, { ...caps, platform: "macos" }).map((model) => model.id)).toEqual([
      "ltx_2_3_eros",
    ]);
  });

  it("documentModelUsable requires an interleave-capable image model", () => {
    expect(documentModelUsable({ type: "image", capabilities: ["interleave"] }, caps)).toBe(true);
    expect(documentModelUsable({ type: "image", capabilities: ["text_to_image"] }, caps)).toBe(false);
  });

  // SW-F408: Infographic V3 is the Document Studio default, in lockstep with the API's default.
  describe("Document Studio default model (SW-F408)", () => {
    const V3 = DEFAULT_DOCUMENT_MODEL_ID;
    const interleave = (id) => ({ id, type: "image", capabilities: ["text_to_image", "interleave"] });

    it("is SenseNova-U1 8B Infographic V3, the same id the Rust options crate defaults to", () => {
      expect(V3).toBe("sensenova_u1_8b_infographic_v3");
      const rust = readFileSync(
        resolve(dirname(fileURLToPath(import.meta.url)), "../../../crates/sceneworks-options/src/sensenova_validation.rs"),
        "utf8",
      );
      expect(rust).toContain(`pub const DEFAULT_SENSENOVA_MODEL_ID: &str = "${V3}";`);
      const shipped = fallbackModels.find((model) => model.id === V3);
      expect(shipped, "the default must ship in the builtin catalog").toBeTruthy();
      expect(documentModelUsable(shipped, caps)).toBe(true);
    });

    it("keeps a still-offered pick, else falls back to V3, else the first interleave model", () => {
      const models = [interleave("other_interleave"), interleave(V3)];
      expect(pickDocumentModelId(models, "other_interleave")).toBe("other_interleave");
      expect(pickDocumentModelId(models, "")).toBe(V3);
      // A saved draft naming a retired model lands on V3, not on list order.
      expect(pickDocumentModelId(models, "sensenova_u1_8b")).toBe(V3);
      expect(pickDocumentModelId(models, "sensenova_u1_8b_infographic_v2")).toBe(V3);
      expect(pickDocumentModelId([interleave("other_interleave")], "sensenova_u1_8b")).toBe("other_interleave");
      expect(pickDocumentModelId([], "sensenova_u1_8b")).toBe("");
    });

    it("offers V3 first when no interleave model is installed", () => {
      const models = [
        { ...interleave("other_interleave"), installState: "missing" },
        { ...interleave(`${V3}_fast`), installState: "missing" },
        { ...interleave(V3), installState: "missing" },
      ];
      expect(documentDownloadOffers(models, caps).map((model) => model.id)).toEqual([
        V3,
        "other_interleave",
        `${V3}_fast`,
      ]);
      // An installed V3 is not re-offered.
      expect(documentDownloadOffers([{ ...interleave(V3), installState: "installed" }], caps)).toEqual([]);
    });

    it("the shipped catalog's interleave offers are the V3 pair, V3 first", () => {
      const offers = documentDownloadOffers(
        fallbackModels.map((model) => ({ ...model, installState: "missing" })),
        caps,
      ).map((model) => model.id);
      expect(offers[0]).toBe(V3);
      expect(offers).not.toContain("sensenova_u1_8b");
      expect(offers).not.toContain("sensenova_u1_8b_fast");
      expect(offers).not.toContain("sensenova_u1_8b_infographic_v2");
      expect(offers).not.toContain("sensenova_u1_8b_infographic_v2_fast");
    });
  });

  it("angle/pose predicates read the ui flags", () => {
    expect(angleModelUsable({ ui: { viewAngles: [{ id: "front" }] } }, caps)).toBe(true);
    expect(angleModelUsable({ ui: { viewAngles: [] } }, caps)).toBe(false);
    expect(poseModelUsable({ ui: { poseLibrary: true } }, caps)).toBe(true);
    expect(poseModelUsable({ ui: {} }, caps)).toBe(false);
    expect(characterModelUsable({ ui: { poseLibrary: true } }, caps)).toBe(true);
    expect(characterModelUsable({ ui: { viewAngles: [{ id: "front" }] } }, caps)).toBe(true);
    expect(characterModelUsable({ ui: {} }, caps)).toBe(false);
  });

  it("re-lights an imported pose picker when any active MLX provider route serves pose", () => {
    const activeMac = { ...DEFAULT_CAPABILITIES, macGatingActive: true, platform: "macos" };
    const importedKrea = {
      id: "user_kreamania",
      type: "image",
      family: "krea_2",
      ui: { poseLibrary: true, poseControlScale: true, controlModes: ["pose"] },
      macSupport: { supported: true, features: { pose: true } },
    };
    expect(poseModelUsable(importedKrea, activeMac)).toBe(true);

    expect(
      poseModelUsable(
        { ...importedKrea, macSupport: { supported: true, features: { pose: false } } },
        activeMac,
      ),
    ).toBe(false);
  });

  it("hasUsableModelFor counts complete models, not missing or torn ones", () => {
    const installed = { id: "b", type: "image", capabilities: ["text_to_image"], installState: "installed" };
    const incomplete = { id: "c", type: "image", capabilities: ["text_to_image"], installState: "incomplete" };
    const missing = { id: "a", type: "image", capabilities: ["text_to_image"], installState: "missing" };
    expect(hasUsableModelFor([missing, installed], imageModelUsable, caps)).toBe(true);
    expect(hasUsableModelFor([incomplete], imageModelUsable, caps)).toBe(false);
    expect(hasUsableModelFor([missing], imageModelUsable, caps)).toBe(false);
  });

  it("generation pickers retain usable stale models and exclude missing, torn, and cleanup-only models", () => {
    const models = [
      { id: "stale-image", type: "image", installState: "installed", updateAvailable: true },
      { id: "retired-checkpoint", type: "image", installState: "installed", usable: false, retiredCleanupOnly: true },
      { id: "torn-image", type: "image", installState: "incomplete" },
      { id: "missing-image", type: "image", installState: "missing" },
      { id: "stale-video", type: "video", installState: "installed", updateAvailable: true },
    ];
    expect(generationModelsForType(models, "image").map((model) => model.id)).toEqual(["stale-image"]);
    expect(generationModelsForType(models, "video").map((model) => model.id)).toEqual(["stale-video"]);
  });

  it.each([
    ["installed current", "installed", false, true],
    ["installed usable-stale", "installed", true, true],
    ["missing", "missing", false, false],
    ["torn/incomplete", "incomplete", false, false],
  ])("screen gates classify %s consistently in every Studio mode", (_label, installState, updateAvailable, expected) => {
    const cases = [
      [{ id: "image", type: "image", capabilities: ["text_to_image"], installState, updateAvailable }, imageModelUsable],
      [{ id: "video", type: "video", capabilities: ["text_to_video"], installState, updateAvailable }, videoModelUsable],
      [{ id: "document", type: "image", capabilities: ["interleave"], installState, updateAvailable }, documentModelUsable],
      [{ id: "angle", ui: { viewAngles: [{ id: "front" }] }, installState, updateAvailable }, angleModelUsable],
      [{ id: "pose", ui: { poseLibrary: true }, installState, updateAvailable }, poseModelUsable],
      [{ id: "character", ui: { poseLibrary: true }, installState, updateAvailable }, characterModelUsable],
      [{ id: VISION_CAPTION_MODEL_ID, type: "utility", macOnly: false, installState, updateAvailable }, visionCaptionModelUsable],
    ];
    for (const [model, predicate] of cases) {
      expect(hasUsableModelFor([model], predicate, caps), `${model.id} gate`).toBe(expected);
    }
  });

  // SD3.5 surfacing + eligibility/gating (epic 7841 / sc-7873). The three native MLX variants are
  // text-to-image image models, so they are usable on Image Studio (text_to_image mode) when their
  // macSupport oracle reports supported. Under active Mac gating an unsupported variant (e.g. one
  // without an MLX engine, or any model off-Mac) is blocked from the picker; with gating off the Mac
  // blocks are no-ops so they always surface (Image Studio is the macOnly-aware path).
  it("imageModelUsable surfaces the SD3.5 variants and respects Mac gating", () => {
    const activeCaps = { ...DEFAULT_CAPABILITIES, macGatingActive: true, platform: "macos" };
    for (const id of ["sd3_5_large", "sd3_5_large_turbo", "sd3_5_medium"]) {
      const supported = {
        id,
        type: "image",
        capabilities: ["text_to_image"],
        macSupport: { supported: true, features: {} },
      };
      // Mac-supported native MLX variant → usable on Image Studio under active gating.
      expect(imageModelUsable(supported, activeCaps)).toBe(true);
      // Gating off (non-Mac / observe mode) → Mac block is a no-op, still usable.
      expect(imageModelUsable(supported, caps)).toBe(true);
      // Unsupported (no MLX engine for this variant) → hidden from the picker under active gating.
      const unsupported = { ...supported, macSupport: { supported: false } };
      expect(imageModelUsable(unsupported, activeCaps)).toBe(false);
    }
  });

  // Reference-image vision captioner gate (epic 8102, sc-8110; cross-platform via epic 8103, sc-8116).
  // The captioner is a single pinned utility model; usability = "this IS that model AND it can run
  // here". As of sc-8116 the catalog flips macOnly:false (the candle qwen3_vl vision tower landed in
  // candle-llm sc-8080), so the feature lights up on Windows/Linux too; the macOnly guard is kept
  // defensively for any future macOnly:true entry.
  it("visionCaptionModelUsable matches only the captioner model and is cross-platform (macOnly:false)", () => {
    const captioner = { id: VISION_CAPTION_MODEL_ID, type: "utility", macOnly: false };
    // Usable on every platform now (macOS / Windows / Linux) + pre-load empty platform.
    expect(visionCaptionModelUsable(captioner, { ...caps, platform: "macos" })).toBe(true);
    expect(visionCaptionModelUsable(captioner, { ...caps, platform: "windows" })).toBe(true);
    expect(visionCaptionModelUsable(captioner, { ...caps, platform: "linux" })).toBe(true);
    expect(visionCaptionModelUsable(captioner, caps)).toBe(true); // platform "" → no-op pre-load
    // Defensive macOnly guard: a macOnly:true entry still hides off Mac, surfaces on Mac.
    const macOnlyCaptioner = { ...captioner, macOnly: true };
    expect(visionCaptionModelUsable(macOnlyCaptioner, { ...caps, platform: "windows" })).toBe(false);
    expect(visionCaptionModelUsable(macOnlyCaptioner, { ...caps, platform: "macos" })).toBe(true);
    // A different model id is never the captioner.
    expect(visionCaptionModelUsable({ id: "some_other_model", macOnly: false }, { ...caps, platform: "macos" })).toBe(false);
    // Active Mac gating with the model's MLX oracle reporting unsupported → blocked.
    const blockedCaps = { ...DEFAULT_CAPABILITIES, macGatingActive: true, platform: "macos" };
    const unsupported = { ...captioner, macSupport: { supported: false } };
    expect(visionCaptionModelUsable(unsupported, blockedCaps)).toBe(false);
  });

  it("hasUsableModelFor / downloadOffersFor drive the captioner gate (sc-8110, cross-platform sc-8116)", () => {
    const macCaps = { ...caps, platform: "macos" };
    const installed = { id: VISION_CAPTION_MODEL_ID, type: "utility", macOnly: false, installState: "installed" };
    const missing = { id: VISION_CAPTION_MODEL_ID, type: "utility", macOnly: false, installState: "missing", recommended: true };
    // Present (installed) → screen is "ready".
    expect(hasUsableModelFor([installed], visionCaptionModelUsable, macCaps)).toBe(true);
    // Absent (missing) → not ready, and it surfaces as a recommended-first download offer.
    expect(hasUsableModelFor([missing], visionCaptionModelUsable, macCaps)).toBe(false);
    expect(downloadOffersFor([missing], visionCaptionModelUsable, macCaps).map((m) => m.id)).toEqual([
      VISION_CAPTION_MODEL_ID,
    ]);
    // On Windows the captioner is now usable too (epic 8103), so it surfaces the same download offer.
    expect(
      downloadOffersFor([missing], visionCaptionModelUsable, { ...caps, platform: "windows" }).map((m) => m.id),
    ).toEqual([VISION_CAPTION_MODEL_ID]);
  });

  it("supportedControlModes gates on ui.controlModes, canonical-ordered + deduped", () => {
    // A backbone advertising all three → all three, canonical order regardless of declared order.
    expect(supportedControlModes({ ui: { controlModes: ["depth", "pose", "canny"] } })).toEqual([
      "pose",
      "canny",
      "depth",
    ]);
    // Pose-only backbone → only pose (the picker would show a single tab).
    expect(supportedControlModes({ ui: { controlModes: ["pose"] } })).toEqual(["pose"]);
    // Canny+depth (no pose) → exactly those, in canonical order.
    expect(supportedControlModes({ ui: { controlModes: ["depth", "canny"] } })).toEqual(["canny", "depth"]);
    // Unknown modes are dropped (the worker only admits pose/canny/depth); dupes collapse.
    expect(supportedControlModes({ ui: { controlModes: ["pose", "POSE", "scribble", "canny"] } })).toEqual([
      "pose",
      "canny",
    ]);
    // No controlModes / no ui → empty (the panel hides).
    expect(supportedControlModes({ ui: {} })).toEqual([]);
    expect(supportedControlModes({})).toEqual([]);
    expect(supportedControlModes(null)).toEqual([]);
  });

  it("downloadOffersFor prefers recommended and skips installed or unavailable entries", () => {
    const models = [
      { id: "rec", type: "image", capabilities: ["text_to_image"], installState: "missing", recommended: true },
      { id: "plain", type: "image", capabilities: ["text_to_image"], installState: "missing" },
      { id: "done", type: "image", capabilities: ["text_to_image"], installState: "installed", recommended: true },
      { id: "unusable", type: "image", capabilities: ["text_to_image"], installState: "missing", usable: false, recommended: true },
      { id: "unavailable", type: "image", capabilities: ["text_to_image"], installState: "missing", downloadable: false, recommended: true },
    ];
    expect(downloadOffersFor(models, imageModelUsable, caps).map((m) => m.id)).toEqual(["rec"]);
    // No recommended among eligible → fall back to all eligible (not installed).
    const noRec = models.filter((m) => m.id === "plain");
    expect(downloadOffersFor(noRec, imageModelUsable, caps).map((m) => m.id)).toEqual(["plain"]);
  });
});

// Audio Studio eligibility (epic 13400, sc-13403). audioModelServesMode is capability-driven: it
// reads only the model's `audio` sub-block (voices / editModes / conditioning / sampleRates), never
// the id. The five A2-seeded models must each map to EXACTLY one of speech/sfx/music/voiceclone and
// fail the other three, so the assertions below discriminate (a model must reject wrong modes).
describe("audio model eligibility (sc-13403)", () => {
  // Minimal fixtures mirroring the `audio` sub-blocks of the five seeded catalog models.
  const kokoro = {
    id: "kokoro_82m",
    type: "audio",
    audio: { voices: [{ id: "af_heart" }, { id: "am_michael" }], sampleRates: [24000], languages: ["en-US"], maxDurationSecs: 30 },
  };
  const moss = {
    id: "moss_sfx_v2",
    type: "audio",
    audio: { sampleRates: [48000], languages: ["en", "zh"], maxDurationSecs: 30 },
  };
  const acestep = {
    id: "acestep_v15_turbo",
    type: "audio",
    audio: { sampleRates: [48000], editModes: ["inpaint", "repaint", "extend"], conditioning: ["AudioEdit"], maxDurationSecs: 600 },
  };
  const openvoice = {
    id: "openvoice_v2",
    type: "audio",
    audio: { sampleRates: [22050], conditioning: ["ReferenceAudio"] },
  };
  const chatterbox = {
    id: "chatterbox_ve",
    type: "audio",
    audio: { conditioning: ["VoiceEmbedding"] },
  };
  // Native clone-TTS generator (sc-13412): ReferenceAudio + VoiceEmbedding, no voices/editModes → it
  // serves ONLY voiceclone (a text→waveform clone generator), exactly like the converter/embedder.
  const chatterboxTts = {
    id: "chatterbox_tts",
    type: "audio",
    audio: {
      languages: ["en", "en-US"],
      sampleRates: [24000],
      maxDurationSecs: 30,
      conditioning: ["VoiceEmbedding", "ReferenceAudio"],
    },
  };
  // Streaming TTS (sc-13675): NO voice bank — it serves "speech" via audio.supportsStreaming, and
  // must stay OFF "sfx" (the residual generator) despite advertising sampleRates.
  const mossTtsRealtime = {
    id: "moss_tts_realtime",
    type: "audio",
    audio: { languages: ["en", "zh"], sampleRates: [24000], maxDurationSecs: 2400, supportsStreaming: true },
  };
  // Multi-speaker dialogue TTS (sc-13676): NO voice bank — it serves "speech" via
  // audio.supportsMultiSpeaker (+ maxSpeakers), and must stay OFF "sfx" despite advertising sampleRates.
  const mossTtsd = {
    id: "moss_ttsd_v05",
    type: "audio",
    audio: { languages: ["zh", "en"], sampleRates: [24000], maxDurationSecs: 300, supportsMultiSpeaker: true, maxSpeakers: 2 },
  };

  // YuE lyrics2song (sc-19383): no editModes, so `supportsSegmentedLyrics` is its music signal. The
  // CoT checkpoint would otherwise fall into the residual sfx bucket (it advertises sampleRates), and
  // the ICL checkpoint into voiceclone (its ReferenceAudio is a song prompt, not a voice to clone).
  const yueCot = {
    id: "yue_en_cot",
    type: "audio",
    audio: { languages: ["en"], sampleRates: [44100], supportsGuidance: true, supportsSegmentedLyrics: true, supportsRepetitionPenalty: true, supportsOutputLimiter: true },
  };
  const yueIcl = {
    id: "yue_en_icl",
    type: "audio",
    audio: {
      languages: ["en"],
      sampleRates: [44100],
      conditioning: ["ReferenceAudio"],
      supportsGuidance: true,
      supportsSegmentedLyrics: true,
      supportsRepetitionPenalty: true,
      supportsReferenceRegion: true,
      supportsOutputLimiter: true,
    },
  };

  const seeded = [
    ["YuE CoT (lyrics2song)", yueCot, "music"],
    ["YuE ICL (lyrics2song, reference song prompt)", yueIcl, "music"],
    ["Kokoro-82M", kokoro, "speech"],
    ["MOSS-TTS-Realtime (streaming)", mossTtsRealtime, "speech"],
    ["MOSS-TTSD (multi-speaker)", mossTtsd, "speech"],
    ["MOSS-SoundEffect-v2", moss, "sfx"],
    ["ACE-Step v1.5 Turbo", acestep, "music"],
    ["OpenVoice V2", openvoice, "voiceclone"],
    ["Chatterbox-VE", chatterbox, "voiceclone"],
    ["Chatterbox Clone-TTS", chatterboxTts, "voiceclone"],
  ];

  it("exposes the four Audio Studio mode keys in order", () => {
    expect(AUDIO_MODES).toEqual(["speech", "music", "sfx", "voiceclone"]);
  });

  it.each(seeded)("%s serves exactly its capability-derived mode and rejects the others", (_label, model, expectedMode) => {
    expect(audioModelServesMode(model, expectedMode), `${model.id} should serve ${expectedMode}`).toBe(true);
    for (const mode of AUDIO_MODES.filter((m) => m !== expectedMode)) {
      expect(audioModelServesMode(model, mode), `${model.id} must NOT serve ${mode}`).toBe(false);
    }
  });

  it("ACE-Step is music (editModes) and NOT voiceclone (its conditioning is AudioEdit, not a voice signal)", () => {
    expect(audioModelServesMode(acestep, "music")).toBe(true);
    expect(audioModelServesMode(acestep, "voiceclone")).toBe(false);
    // MOSS is the residual generator (sfx) — not music, because it advertises no editModes.
    expect(audioModelServesMode(moss, "music")).toBe(false);
    expect(audioModelServesMode(moss, "sfx")).toBe(true);
  });

  it("MOSS-TTS-Realtime serves speech via supportsStreaming (no voice bank) and NOT sfx", () => {
    // The streaming TTS has no voices — the streaming capability is its speech signal (sc-13675).
    expect(audioModelServesMode(mossTtsRealtime, "speech")).toBe(true);
    // It must NOT leak into the residual sfx bucket even though it advertises sampleRates.
    expect(audioModelServesMode(mossTtsRealtime, "sfx")).toBe(false);
    expect(audioModelServesMode(mossTtsRealtime, "music")).toBe(false);
    expect(audioModelServesMode(mossTtsRealtime, "voiceclone")).toBe(false);
    // And a plain (non-streaming) voiceless generator with the SAME sample-rate block stays sfx —
    // proving the classifier keys on the streaming flag, not on the absence of voices alone.
    const plainSfx = { id: "x", type: "audio", audio: { sampleRates: [24000], languages: ["en"] } };
    expect(audioModelServesMode(plainSfx, "speech")).toBe(false);
    expect(audioModelServesMode(plainSfx, "sfx")).toBe(true);
  });

  it("MOSS-TTSD serves speech via supportsMultiSpeaker (no voice bank) and NOT sfx", () => {
    // The multi-speaker dialogue TTS has no voices — the multi-speaker capability is its speech
    // signal (sc-13676), exactly as streaming is MOSS-TTS-Realtime's.
    expect(audioModelServesMode(mossTtsd, "speech")).toBe(true);
    // It must NOT leak into the residual sfx bucket even though it advertises sampleRates.
    expect(audioModelServesMode(mossTtsd, "sfx")).toBe(false);
    expect(audioModelServesMode(mossTtsd, "music")).toBe(false);
    expect(audioModelServesMode(mossTtsd, "voiceclone")).toBe(false);
    // A plain (non-multi-speaker) voiceless generator with the SAME sample-rate block stays sfx —
    // proving the classifier keys on the multi-speaker flag, not on the absence of voices alone.
    const plainSfx = { id: "y", type: "audio", audio: { sampleRates: [24000], languages: ["en"] } };
    expect(audioModelServesMode(plainSfx, "speech")).toBe(false);
    expect(audioModelServesMode(plainSfx, "sfx")).toBe(true);
  });

  it("audioModelServesMode is empty-block / unknown-mode safe", () => {
    expect(audioModelServesMode({ type: "audio" }, "speech")).toBe(false); // no audio block
    expect(audioModelServesMode({ type: "audio", audio: {} }, "sfx")).toBe(false); // empty block
    expect(audioModelServesMode(kokoro, "banana")).toBe(false); // unknown mode
    expect(audioModelServesMode(null, "speech")).toBe(false);
  });

  it("audioModelUsable matches audio models serving ≥1 mode, rejects other types + non-serving blocks", () => {
    for (const [, model] of seeded) {
      expect(audioModelUsable(model, caps), `${model.id} usable`).toBe(true);
    }
    // Wrong type → not usable even with an audio block.
    expect(audioModelUsable({ ...kokoro, type: "video" }, caps)).toBe(false);
    // Audio type but no serviceable capability (e.g. metadata-only block) → not usable.
    expect(audioModelUsable({ id: "bare", type: "audio", audio: { languages: ["en"] } }, caps)).toBe(false);
    expect(audioModelUsable({ id: "none", type: "audio" }, caps)).toBe(false);
  });

  it("audioModels resolve from a live catalog and from fallbackModels", () => {
    // Live-catalog fixture: installed audio entries surface; missing/torn/non-audio are excluded.
    const liveCatalog = [
      { ...kokoro, installState: "installed" },
      { ...acestep, installState: "installed", updateAvailable: true },
      { ...moss, installState: "missing" },
      { id: "some-video", type: "video", installState: "installed" },
    ];
    expect(generationModelsForType(liveCatalog, "audio").map((m) => m.id)).toEqual(["kokoro_82m", "acestep_v15_turbo"]);

    // Fallback mirror: the constants.js audio entries resolve the same models, and each still maps to
    // its correct capability-driven mode (proves the fallback carries the discriminating fields).
    const fallbackAudio = generationModelsForType(fallbackModels, "audio");
    expect(fallbackAudio.map((m) => m.id).sort()).toEqual(
      [
        "acestep_v15_turbo",
        "chatterbox_tts",
        "chatterbox_ve",
        "kokoro_82m",
        "moss_sfx_v2",
        "moss_tts_realtime",
        "moss_ttsd_v05",
        "openvoice_v2",
        "yue2",
        "yue_en_cot",
        "yue_en_icl",
        "yue_zh_cot",
        "yue_zh_icl",
        "yue_jp_kr_cot",
        "yue_jp_kr_icl",
      ].sort(),
    );
    const expectedMode = {
      kokoro_82m: "speech",
      moss_tts_realtime: "speech",
      moss_ttsd_v05: "speech",
      moss_sfx_v2: "sfx",
      acestep_v15_turbo: "music",
      openvoice_v2: "voiceclone",
      chatterbox_ve: "voiceclone",
      chatterbox_tts: "voiceclone",
      yue_en_cot: "music",
      yue_en_icl: "music",
      yue_zh_cot: "music",
      yue_zh_icl: "music",
      yue_jp_kr_cot: "music",
      yue_jp_kr_icl: "music",
    };
    for (const model of fallbackAudio) {
      if (model.audio?.supportsSymbolicSong) {
        expect(AUDIO_MODES.every((mode) => !audioModelServesMode(model, mode))).toBe(true);
        continue;
      }
      expect(audioModelServesMode(model, expectedMode[model.id]), `fallback ${model.id}`).toBe(true);
      for (const mode of AUDIO_MODES.filter((m) => m !== expectedMode[model.id])) {
        expect(audioModelServesMode(model, mode), `fallback ${model.id} must NOT serve ${mode}`).toBe(false);
      }
    }
    // Kokoro is the recommended default in the fallback list.
    expect(fallbackAudio.find((m) => m.id === "kokoro_82m")?.recommended).toBe(true);
  });
});

describe("missingRequiredModels", () => {
  const catalog = [
    { id: "person_detector", name: "YOLO11m Person Detector", installState: "installed" },
    { id: "dwpose_pose_detector", name: "DWPose Pose Detector", installState: "missing" },
    { id: "torn_one", name: "Torn", installState: "incomplete" },
  ];

  it("returns only the entries that are not install-complete", () => {
    expect(missingRequiredModels(catalog, ["person_detector", "dwpose_pose_detector"])).toEqual([
      catalog[1],
    ]);
  });

  it("treats a torn install as missing — it fails to load exactly the same way", () => {
    expect(missingRequiredModels(catalog, ["torn_one"]).map((m) => m.id)).toEqual(["torn_one"]);
  });

  it("preserves the caller's declaration order", () => {
    const ids = ["torn_one", "dwpose_pose_detector"];
    expect(missingRequiredModels(catalog, ids).map((m) => m.id)).toEqual(ids);
  });

  // The load-bearing rule, shared with the Pose Library gate: `models` is [] on first render and an
  // older API may not declare a utility entry at all, while the worker still resolves it. Reading
  // "absent" as "missing" would block a working install on every mount.
  it("treats an id with no catalog entry as satisfied", () => {
    expect(missingRequiredModels(catalog, ["not_in_catalog"])).toEqual([]);
    expect(missingRequiredModels([], ["dwpose_pose_detector"])).toEqual([]);
  });

  it("tolerates missing arguments", () => {
    expect(missingRequiredModels(undefined, undefined)).toEqual([]);
    expect(missingRequiredModels(catalog, undefined)).toEqual([]);
  });
});

// THE CLASS GUARD, web half (sc-17159, GH #2074). `VIDEO_MODES` is a reachability gate, not a
// display list: `videoModelUsable` requires a model to serve at least one mode IN THIS ARRAY, and
// `VideoStudio.jsx` refuses to generate a replayed recipe whose mode it does not contain. So a
// capability the shipped manifest advertises but this array omits makes the model unusable in the
// Video Studio however completely the server is wired.
//
// Read off BOTH real sources, like its Rust siblings — the advertisement from the shipped
// `builtin.models.jsonc` bytes, the admission from the real exported `VIDEO_MODES`:
//   * `every_declared_video_capability_is_submittable` (apps/rust-api) — the API allow-list;
//   * `every_declared_video_capability_is_claimable_by_some_lane` (sceneworks-core) — the lanes.
// The `fallbackModels` mirror is checked too, because App.jsx serves it to the real picker before
// the catalog loads, and a mirror that drops a capability hides a mode for that whole window.
describe("declared video capabilities are all offerable", () => {
  const HERE = dirname(fileURLToPath(import.meta.url));
  const manifestPath = resolve(HERE, "../../../config/manifests/builtin.models.jsonc");
  const manifest = JSON5.parse(readFileSync(manifestPath, "utf8"));
  const shipped = (Array.isArray(manifest) ? manifest : manifest.models).filter(
    (entry) => entry.type === "video",
  );

  it("reads a real video catalog, so the assertions below are not vacuous", () => {
    // Ten since Bernini, Krea Realtime and SVD were retired (SW-7541).
    expect(shipped.length).toBeGreaterThanOrEqual(10);
    expect(shipped.flatMap((entry) => entry.capabilities ?? []).length).toBeGreaterThanOrEqual(30);
  });

  it("VIDEO_MODES admits every capability the shipped manifest advertises", () => {
    for (const entry of shipped) {
      expect(Array.isArray(entry.capabilities), `${entry.id} declares capabilities`).toBe(true);
      for (const mode of entry.capabilities) {
        expect(
          VIDEO_MODES,
          `${entry.id} advertises "${mode}" but VIDEO_MODES omits it, so videoModelServesMode can ` +
            `never return true for it and the model is dropped from the Video Studio entirely`,
        ).toContain(mode);
      }
    }
  });

  it("the fallbackModels mirror declares the same capabilities as the manifest", () => {
    for (const entry of shipped) {
      const mirrored = fallbackModels.find((model) => model.id === entry.id);
      if (!mirrored) continue; // the mirror is deliberately partial; only drift is the defect.
      expect(
        [...(mirrored.capabilities ?? [])].sort(),
        `${entry.id}: the constants.js mirror the picker uses before the catalog loads must not ` +
          `drop or invent a capability`,
      ).toEqual([...entry.capabilities].sort());
    }
  });

  // sc-19504. The withdrawal, asserted where it is actually LOAD-BEARING.
  //
  // On a Mac the First/Last tab was already hidden for this model — `macSupport.features.videoModes`
  // is built by mapping the real `video_mode_is_mlx_eligible`, which says false. OFF-Mac
  // `macGatingActive` is false, `macVideoModeBlock` is inert, and `videoModelServesMode` collapses
  // to `capabilities.includes(mode)` alone. So `capabilities` was the ONLY thing between a
  // Windows/Linux user and a tab whose every submission queued forever — which is why the fix is
  // the manifest array and not a gating flag.
  it("the 14B I2V no longer offers First/Last Frame — on any platform", () => {
    const entry = shipped.find((model) => model.id === "wan_2_2_i2v_14b");
    expect(entry, "wan_2_2_i2v_14b is a shipped video model").toBeTruthy();
    expect(entry.capabilities).not.toContain("first_last_frame");
    expect(entry.ui?.recommendedFor ?? []).not.toContain("first_last_frame");

    // Off-Mac: gating inactive, so this is `capabilities` speaking for itself.
    const offMac = { ...DEFAULT_CAPABILITIES, macGatingActive: false, platform: "win32" };
    expect(videoModelServesMode(entry, "first_last_frame", offMac)).toBe(false);
    // …and the modes a lane really does serve are untouched, so the withdrawal narrowed one
    // capability rather than the model. Without this the assertion above would pass on an entry
    // that had lost every capability.
    for (const mode of ["image_to_video", "extend_clip", "video_bridge"]) {
      expect(videoModelServesMode(entry, mode, offMac), `still serves ${mode}`).toBe(true);
    }
    expect(videoModelUsable({ ...entry, macSupport: undefined }, offMac)).toBe(true);
  });

  // sc-19570. THE OFF-MAC GATE, asserted with a FOREIGN-platform fixture.
  //
  // This is the same shape as the sc-19504 guard above, generalised: `capabilities` was the only
  // thing between a Windows/Linux user and a tab whose every submission queued forever, for
  // THIRTEEN advertised pairs rather than one. sc-19504 fixed its pair by withdrawing the
  // capability, which is not available here — every pair below renders correctly on a Mac, so the
  // manifest is right and the missing piece was a per-platform gate.
  //
  // The fixture is what makes this a real check. On the host these tests run on there is no
  // off-Mac anything: `candleGatingActive` arrives from `GET /api/v1/capabilities/mac` and is
  // false on a Mac, so every helper in modelEligibility.js is inert. Tagging the caps object with the
  // foreign platform is what runs the branch.
  it("an MLX-only video mode is not offered off-Mac, and is still offered on a Mac", () => {
    // The per-model block the API now emits, in the shape `model_candle_support` serializes.
    const candleSupport = (served) => ({
      supported: served.length > 0,
      features: { videoModes: Object.fromEntries(VIDEO_MODES.map((m) => [m, served.includes(m)])) },
    });
    const offMac = { ...DEFAULT_CAPABILITIES, candleGatingActive: true, platform: "linux" };
    const onMac = { ...DEFAULT_CAPABILITIES, macGatingActive: true, platform: "darwin" };

    // LTX-2.3: candle serves `text_to_video` and nothing else, and the Mac serves all six.
    const ltx = shipped.find((model) => model.id === "ltx_2_3");
    expect(ltx, "ltx_2_3 is a shipped video model").toBeTruthy();
    const ltxOffMac = { ...ltx, candleSupport: candleSupport(["text_to_video"]) };
    const ltxOnMac = {
      ...ltx,
      macSupport: { supported: true, features: { videoModes: Object.fromEntries(VIDEO_MODES.map((m) => [m, ltx.capabilities.includes(m)])) } },
      candleSupport: candleSupport(["text_to_video"]),
    };
    for (const mode of [
      "image_to_video",
      "first_last_frame",
      "extend_clip",
      "video_bridge",
      "replace_person",
    ]) {
      expect(
        videoModelServesMode(ltxOffMac, mode, offMac),
        `ltx_2_3 + ${mode} has no off-Mac lane and must not be offered there`,
      ).toBe(false);
      // …and is STILL offered on a Mac. Breaking the platform where it works, to fix the one where
      // it does not, is the failure this leg exists to catch.
      expect(
        videoModelServesMode(ltxOnMac, mode, onMac),
        `ltx_2_3 + ${mode} renders on a Mac and must stay offered there`,
      ).toBe(true);
    }
    // The mode candle DOES serve is untouched, so the gate narrowed the tab list rather than the
    // model — without this the assertions above would pass on a block that hid everything.
    expect(videoModelServesMode(ltxOffMac, "text_to_video", offMac)).toBe(true);
    expect(videoModelUsable(ltxOffMac, offMac)).toBe(true);

    // A model with NO off-Mac lane at all disappears from the picker rather than showing every tab
    // disabled: `wan_2_2_vace_fun_14b` advertises `replace_person` alone and candle does not route
    // it, so `candleSupport.supported` is false.
    const vaceFun = shipped.find((model) => model.id === "wan_2_2_vace_fun_14b");
    const vaceOffMac = { ...vaceFun, candleSupport: candleSupport([]) };
    expect(videoModelServesMode(vaceOffMac, "replace_person", offMac)).toBe(false);
    expect(videoModelUsable(vaceOffMac, offMac)).toBe(false);
    expect(downloadOffersFor([{ ...vaceOffMac, installState: "missing" }], videoModelUsable, offMac))
      .toEqual([]);

    // …and on a Mac, that same model is offered. Two platforms, two answers, one model.
    const vaceOnMac = {
      ...vaceFun,
      macSupport: { supported: true, features: { videoModes: { replace_person: true } } },
      candleSupport: candleSupport([]),
    };
    expect(videoModelServesMode(vaceOnMac, "replace_person", onMac)).toBe(true);
    expect(videoModelUsable(vaceOnMac, onMac)).toBe(true);
  });

  // The switch itself: with `candleGatingActive` false — a Mac, or any client before the
  // capabilities endpoint has answered — the block is inert even when it says `false`. A gate that
  // read `candleSupport` unconditionally would hide Mac-served tabs on the Mac.
  it("the candle block is inert until off-Mac gating is active", () => {
    const model = {
      type: "video",
      capabilities: ["image_to_video"],
      candleSupport: { supported: false, features: { videoModes: { image_to_video: false } } },
    };
    for (const inert of [
      DEFAULT_CAPABILITIES,
      { ...DEFAULT_CAPABILITIES, macGatingActive: true, platform: "darwin" },
    ]) {
      expect(videoModelServesMode(model, "image_to_video", inert)).toBe(true);
      expect(videoModelUsable(model, inert)).toBe(true);
    }
    const offMac = { ...DEFAULT_CAPABILITIES, candleGatingActive: true, platform: "win32" };
    expect(videoModelServesMode(model, "image_to_video", offMac)).toBe(false);
    expect(videoModelUsable(model, offMac)).toBe(false);
  });

  it("both MiniMax-H3 partitions are usable in the Video Studio, each on its own modes", () => {
    // The regression this pins: the family installs on macOS ONLY, so if the server ever answers
    // `macSupport.supported: false` for it again (it did until sc-17159 added the VIDEO_MODEL_CAPS
    // rows), `macModelBlock` drops it from the picker on the only platform it runs on.
    const gating = { ...DEFAULT_CAPABILITIES, macGatingActive: true, platform: "darwin" };
    for (const [id, served] of [
      ["minimax_h3", ["text_to_video", "image_to_video", "first_last_frame"]],
      ["minimax_h3_ref", ["reference_to_video"]],
    ]) {
      const entry = shipped.find((model) => model.id === id);
      const model = {
        ...entry,
        macSupport: {
          supported: true,
          features: {
            videoModes: Object.fromEntries(VIDEO_MODES.map((m) => [m, served.includes(m)])),
          },
        },
      };
      expect(videoModelUsable(model, gating), `${id} must be usable on a Mac`).toBe(true);
      for (const mode of VIDEO_MODES) {
        expect(videoModelServesMode(model, mode, gating), `${id} serves ${mode}?`).toBe(
          served.includes(mode),
        );
      }
      // …and blocked outright the moment the server says the Mac lane does not serve it, which is
      // what makes the assertion above about routing rather than about the manifest alone.
      expect(
        videoModelUsable({ ...model, macSupport: { supported: false, reason: null } }, gating),
      ).toBe(false);
    }
  });
});

// sc-22998: YuE2 plans a SYMBOLIC SONG (audio.supportsSymbolicSong). Its request — style, lyrics, a
// score plan and a decoder choice — is none of the four Audio Studio modes, and on its sample rate
// alone it would otherwise fall into the residual sfx bucket and be offered as a sound-effect model.
// Read off the shipped catalog bytes, so the entry the picker would actually receive is judged.
describe("a symbolic-song model serves no existing Audio Studio mode (sc-22998)", () => {
  const HERE = dirname(fileURLToPath(import.meta.url));
  const manifest = JSON5.parse(
    readFileSync(resolve(HERE, "../../../config/manifests/builtin.models.jsonc"), "utf8"),
  );
  const yue2 = manifest.models.find((entry) => entry.id === "yue2");

  it("the shipped yue2 entry advertises the symbolic-song capability", () => {
    expect(yue2?.audio?.supportsSymbolicSong).toBe(true);
    expect(yue2.audio.sampleRates).toEqual([48000]);
  });

  it.each(AUDIO_MODES)("yue2 does not serve %s", (mode) => {
    expect(audioModelServesMode(yue2, mode)).toBe(false);
  });

  it("the same block without the flag is picked up as sfx, so the flag is what keeps it out", () => {
    const { supportsSymbolicSong: _flag, ...withoutFlag } = yue2.audio;
    expect(audioModelServesMode({ ...yue2, audio: withoutFlag }, "sfx")).toBe(true);
  });
});

// Unified backend-neutral served-availability helpers (migrated from deleted macGating.test.js
// and candleGating.test.js in APP-3 / SW-7043).
describe("unified served-availability helpers", () => {
  const mlxGating = {
    macGatingActive: true,
    candleGatingActive: false,
    platform: "macos",
    notAvailableLabel: "Not available on Mac (MLX only)",
    features: {
      imageUpscale: {
        supported: false,
        reason: { feature: "image_upscale (Real-ESRGAN)", detail: "torch path.", suggestedEpic: "sc-3489" },
      },
      imageUpscaleSeedvr2: { supported: true },
    },
    training: {
      supportedKernels: ["z_image_lora", "sdxl_lora", "ltx_mlx_lora"],
      lokrOnWanSupported: false,
    },
  };

  const candleGating = {
    macGatingActive: false,
    candleGatingActive: true,
    platform: "linux",
    notAvailableLabel: "Not available on Mac (MLX only)",
    features: {
      imageUpscale: { supported: true },
      imageUpscaleSeedvr2: { supported: true },
      imageUpscaleIris: { supported: true },
    },
    training: {
      supportedKernels: ["z_image_lora", "qwen_image_2_1_lora"],
      candleSupportedKernels: ["qwen_image_2_1_lora", "z_image_lora"],
      lokrOnWanSupported: false,
    },
  };

  const mlxBlockedModel = {
    id: "kolors",
    macSupport: { supported: false, reason: { detail: "no MLX engine.", suggestedEpic: "epic 3532" } },
    candleSupport: { supported: true },
  };
  const candleBlockedModel = {
    id: "ltx_2_3_eros",
    macSupport: { supported: true },
    candleSupport: { supported: false, reason: { detail: "no candle engine." } },
  };
  const mlxModel = {
    id: "z_image_turbo",
    macSupport: { supported: true, features: { pose: true, reference: false, edit: false, lycoris: true } },
    candleSupport: { supported: true, features: {} },
  };

  it("stays completely inert pre-load and in observe mode", () => {
    for (const inert of [
      DEFAULT_CAPABILITIES,
      { ...mlxGating, macGatingActive: false, candleGatingActive: false },
    ]) {
      expect(gatingActive(inert)).toBe(false);
      expect(activeGatingBackend(inert)).toBeNull();
      expect(modelBlock(mlxBlockedModel, inert)).toBeNull();
      expect(modelBlock(candleBlockedModel, inert)).toBeNull();
      expect(modelFeatureBlock(mlxModel, inert, "reference")).toBeNull();
      expect(featureBlock(inert, "imageUpscale")).toBeNull();
      expect(trainingKernelBlocked(inert, "kolors_lora")).toBe(false);
      expect(availableModels([mlxBlockedModel, candleBlockedModel, mlxModel], inert)).toHaveLength(3);
      expect(blockedModels([mlxBlockedModel, candleBlockedModel, mlxModel], inert)).toHaveLength(0);
    }
  });

  it("identifies active gating backend, served backend, and valid capability payloads", () => {
    expect(activeGatingBackend(mlxGating)).toBe("mlx");
    expect(activeGatingBackend(candleGating)).toBe("candle");
    expect(servedBackend(mlxGating)).toBe("mlx");
    expect(servedBackend(candleGating)).toBe("candle");
    expect(servedBackend(DEFAULT_CAPABILITIES)).toBe("candle");
    expect(isValidCapabilitiesPayload(mlxGating)).toBe(true);
    expect(isValidCapabilitiesPayload(candleGating)).toBe(true);
    expect(isValidCapabilitiesPayload({ candleGatingActive: true })).toBe(true);
    expect(isValidCapabilitiesPayload(null)).toBe(false);
    expect(isValidCapabilitiesPayload([])).toBe(false);
    expect(isValidCapabilitiesPayload({})).toBe(false);
  });

  it("blocks unsupported models and partitions available/blocked lists per active backend", () => {
    const macBlock = modelBlock(mlxBlockedModel, mlxGating);
    expect(macBlock?.blocked).toBe(true);
    expect(macBlock?.backend).toBe("mlx");
    expect(macBlock?.text).toContain("Not available on Mac (MLX only)");
    expect(macBlock?.text).toContain("epic 3532");
    expect(modelBlock(mlxModel, mlxGating)).toBeNull();
    expect(modelBlock(candleBlockedModel, mlxGating)).toBeNull();

    const offMacBlock = modelBlock(candleBlockedModel, candleGating);
    expect(offMacBlock?.blocked).toBe(true);
    expect(offMacBlock?.backend).toBe("candle");
    expect(offMacBlock?.text).toContain("Not available on this platform (macOS/MLX only)");
    expect(offMacBlock?.text).toContain("no candle engine.");
    expect(modelBlock(mlxBlockedModel, candleGating)).toBeNull();

    expect(availableModels([mlxBlockedModel, mlxModel], mlxGating).map((m) => m.id)).toEqual(["z_image_turbo"]);
    expect(blockedModels([mlxBlockedModel, mlxModel], mlxGating).map((m) => m.id)).toEqual(["kolors"]);
    expect(availableModels([candleBlockedModel, mlxModel], candleGating).map((m) => m.id)).toEqual(["z_image_turbo"]);
    expect(blockedModels([candleBlockedModel, mlxModel], candleGating).map((m) => m.id)).toEqual(["ltx_2_3_eros"]);
  });

  it("blocks per-model features only when the active backend marks the flag false", () => {
    expect(modelFeatureBlock(mlxModel, mlxGating, "pose")).toBeNull();
    const refBlock = modelFeatureBlock(mlxModel, mlxGating, "reference");
    expect(refBlock?.blocked).toBe(true);
    expect(refBlock?.text).toContain("not available in the native flow on Mac");
    expect(modelFeatureBlock(mlxModel, candleGating, "reference")).toBeNull();
    const candleFeatureBlocked = {
      id: "custom_image",
      candleSupport: { supported: true, features: { edit: false } },
    };
    expect(modelFeatureBlock(candleFeatureBlocked, candleGating, "edit")?.blocked).toBe(true);
  });

  it("blocks global features from served capability flags and surfaces reason text", () => {
    const block = featureBlock(mlxGating, "imageUpscale");
    expect(block?.blocked).toBe(true);
    expect(block?.text).toContain("sc-3489");
    expect(featureBlock(mlxGating, "lycoris")).toBeNull();
    expect(featureBlock(candleGating, "imageUpscale")).toBeNull();
    expect(
      featureBlock({ ...candleGating, features: { videoUpscale: { supported: false, reason: { detail: "disabled" } } } }, "videoUpscale")?.blocked,
    ).toBe(true);
    expect(reasonText(mlxGating, null)).toBe("Not available on Mac (MLX only)");
  });

  it("gates upscale engines off platform-intrinsic capability flags independent of gating switches", () => {
    expect(upscaleEngineBlocked(mlxGating, "real-esrgan")).toBe(false);
    expect(upscaleEngineBlocked(candleGating, "real-esrgan")).toBe(false);

    expect(upscaleEngineBlocked(mlxGating, "seedvr2")).toBe(false);
    expect(upscaleEngineBlocked(DEFAULT_CAPABILITIES, "seedvr2")).toBe(true);
    expect(upscaleEngineBlocked(candleGating, "seedvr2")).toBe(false);

    expect(upscaleEngineBlocked(DEFAULT_CAPABILITIES, "iris")).toBe(true);
    expect(upscaleEngineBlocked(candleGating, "iris")).toBe(false);
    expect(upscaleEngineBlocked({ ...DEFAULT_CAPABILITIES, features: { imageUpscaleIris: { supported: false } } }, "iris")).toBe(true);

    expect(upscaleEngineBlocked(DEFAULT_CAPABILITIES, "kandinsky-imagesr")).toBe(true);
    expect(upscaleEngineBlocked({ ...DEFAULT_CAPABILITIES, features: { imageUpscaleKandinskyImagesr: { supported: true } } }, "kandinsky-imagesr")).toBe(false);
    expect(upscaleEngineBlocked({ ...DEFAULT_CAPABILITIES, features: { imageUpscaleKandinskyImagesr: { supported: false } } }, "kandinsky-imagesr")).toBe(true);
  });

  it("blocks unsupported training kernels per active backend and unblocks immediately when served", () => {
    expect(trainingKernelBlocked(mlxGating, "kolors_lora")).toBe(true);
    expect(trainingKernelBlocked(mlxGating, "z_image_lora")).toBe(false);
    expect(trainingKernelBlocked(mlxGating, "ltx_mlx_lora")).toBe(false);

    expect(trainingKernelBlocked(candleGating, "qwen_image_2_1_edit_lora")).toBe(true);
    expect(trainingKernelBlocked(candleGating, "qwen_image_2_1_lora")).toBe(false);
    expect(trainingKernelBlocked({ candleGatingActive: true, training: {} }, "qwen_image_2_1_edit_lora")).toBe(false);
    expect(trainingKernelBlocked(candleGating, "")).toBe(false);

    const withEdit = {
      ...candleGating,
      training: { candleSupportedKernels: [...candleGating.training.candleSupportedKernels, "qwen_image_2_1_edit_lora"] },
    };
    expect(trainingKernelBlocked(withEdit, "qwen_image_2_1_edit_lora")).toBe(false);

    expect(lokrOnWanBlocked(mlxGating, "wan_lora")).toBe(true);
    expect(lokrOnWanBlocked(mlxGating, "z_image_lora")).toBe(false);
    expect(lokrOnWanBlocked(candleGating, "wan_lora")).toBe(false);
  });

  it("blocks unsupported video modes per active backend without claiming torch-only on Mac", () => {
    const video = {
      id: "wan_2_2",
      macSupport: { features: { videoModes: { image_to_video: true, replace_person: false } } },
      candleSupport: { features: { videoModes: { image_to_video: false, replace_person: true } } },
    };
    expect(videoModeBlock(video, mlxGating, "image_to_video")).toBeNull();
    const macBlock = videoModeBlock(video, mlxGating, "replace_person");
    expect(macBlock?.blocked).toBe(true);
    expect(macBlock?.text).not.toMatch(/torch/i);

    expect(videoModeBlock(video, candleGating, "replace_person")).toBeNull();
    const offMacBlock = videoModeBlock(video, candleGating, "image_to_video");
    expect(offMacBlock?.blocked).toBe(true);
    expect(offMacBlock?.text).toContain("Not available on this platform");
  });
});
