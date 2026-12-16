import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { currentCandidate } from "../testUtils/catalogBaseline/candidate.js";
import {
  AUDIO_MODES,
  DEFAULT_CAPABILITIES,
  VECTOR_MODES,
  VIDEO_MODES,
  activeGatingBackend,
  audioModelServesMode,
  audioModelUsable,
  availableModels,
  blockedModels,
  characterModelUsable,
  documentModelUsable,
  featureBlock,
  gatingActive,
  imageModelServesMode,
  imageModelUsable,
  modelBlock,
  modelFeatureBlock,
  trainingKernelBlocked,
  upscaleEngineBlocked,
  vectorModelUsable,
  videoModeBlock,
  videoModelServesMode,
  videoModelUsable,
} from "../modelEligibility.js";
import {
  defaultVideoModelIdFor,
  isLtx23PipelineModel,
  isLtx25VideoModel,
} from "../screens/videoStudio/videoTierHelpers.js";
import { isMossImage, isMossImageCatalogEntry } from "../mossImageIdentity.js";
import { defaultTurboVariant } from "../minimaxH3Turbo.js";
import { trainingBaseTier } from "../trainingBase.js";
import { evaluatePredicate, buildOptionContext } from "./predicates.js";
import { VIDEO_OPTION_REGISTRY } from "./videoSchema.js";
import { IMAGE_OPTION_REGISTRY } from "./imageSchema.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const WEB_SRC_ROOT = resolve(HERE, "..");
const THIS_FILE = fileURLToPath(import.meta.url);

const IMAGE_MODES = ["text_to_image", "edit_image", "character_image"];
const UPSCALE_ENGINES = ["real-esrgan", "aura-sr", "seedvr2", "iris"];
const GLOBAL_FEATURE_KEYS = [
  "datasetCaptioning",
  "imageDepth",
  "imageSegment",
  "imageUpscale",
  "personDetect",
  "poseFromPhoto",
  "videoUpscale",
];

function collectSourceFiles(dir) {
  const results = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "node_modules" || entry.name === "dist") continue;
      results.push(...collectSourceFiles(full));
    } else if ([".js", ".jsx"].includes(extname(entry.name))) {
      results.push(full);
    }
  }
  return results;
}

describe("OPT-2 / HOOK-4: backend-neutral served availability and legacy gating removal (SW-7043)", () => {
  const catalog = currentCandidate();

  beforeEach(() => {
    vi.restoreAllMocks();
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("verifies every catalog model × backend × mode × studio × training target matches served capability contracts", () => {
    const capabilityStates = {
      macos: catalog.platforms.macos,
      windows: catalog.platforms.windows,
      linux: catalog.platforms.linux,
      preload: DEFAULT_CAPABILITIES,
      observeMac: { ...catalog.platforms.macos, macGatingActive: false, candleGatingActive: false },
    };

    let verifiedTuples = 0;

    for (const [stateName, caps] of Object.entries(capabilityStates)) {
      const backend = activeGatingBackend(caps);
      const active = gatingActive(caps);
      expect(active, `${stateName}: gatingActive`).toBe(backend !== null);

      for (const model of catalog.models) {
        const expectedSupport =
          backend === "mlx" ? model.macSupport : backend === "candle" ? model.candleSupport : null;
        const expectedBlocked = active && expectedSupport?.supported === false;
        expect(Boolean(modelBlock(model, caps)), `${stateName}/${model.id} modelBlock`).toBe(expectedBlocked);
        verifiedTuples++;

        // Image modes & studio eligibility
        for (const mode of IMAGE_MODES) {
          const featureKey = mode === "edit_image" ? "edit" : mode === "character_image" ? "reference" : null;
          const expectedFeatureBlocked =
            Boolean(featureKey && active && expectedSupport?.features?.[featureKey] === false);
          if (featureKey) {
            expect(
              Boolean(modelFeatureBlock(model, caps, featureKey)),
              `${stateName}/${model.id} feature ${featureKey}`,
            ).toBe(expectedFeatureBlocked);
          }
          const declared = Array.isArray(model.capabilities);
          const list = declared ? model.capabilities : [];
          const expectedServes =
            mode === "edit_image"
              ? (list.includes("edit_image") || list.includes("image_edit")) && !expectedFeatureBlocked
              : mode === "character_image"
                ? list.includes("character_image") && !expectedFeatureBlocked
                : !declared || list.includes("text_to_image");
          expect(imageModelServesMode(model, mode, caps), `${stateName}/${model.id}/${mode}`).toBe(expectedServes);
          verifiedTuples++;
        }

        const expectedImageUsable =
          model.type === "image" &&
          !expectedBlocked &&
          IMAGE_MODES.some((mode) => imageModelServesMode(model, mode, caps));
        expect(imageModelUsable(model, caps), `${stateName}/${model.id} imageModelUsable`).toBe(expectedImageUsable);

        // Video modes & studio eligibility
        for (const mode of VIDEO_MODES) {
          const expectedModeBlocked = active && expectedSupport?.features?.videoModes?.[mode] === false;
          expect(Boolean(videoModeBlock(model, caps, mode)), `${stateName}/${model.id}/${mode} block`).toBe(
            expectedModeBlocked,
          );
          expect(videoModelServesMode(model, mode, caps), `${stateName}/${model.id}/${mode} serves`).toBe(
            Boolean(model.capabilities?.includes(mode)) && !expectedModeBlocked,
          );
          verifiedTuples++;
        }

        const expectedVideoUsable =
          model.type === "video" &&
          !expectedBlocked &&
          !(model.macOnly === true && (caps.platform ?? "") !== "macos") &&
          VIDEO_MODES.some((mode) => videoModelServesMode(model, mode, caps));
        expect(videoModelUsable(model, caps), `${stateName}/${model.id} videoModelUsable`).toBe(expectedVideoUsable);

        // Audio / Document / Character / Vector studio usability
        expect(audioModelUsable(model, caps)).toBe(
          model.type === "audio" &&
            !expectedBlocked &&
            AUDIO_MODES.some((mode) => audioModelServesMode(model, mode)),
        );
        expect(documentModelUsable(model, caps)).toBe(
          model.type === "image" &&
            !expectedBlocked &&
            Array.isArray(model.capabilities) &&
            model.capabilities.includes("interleave"),
        );
        const expectedPoseBlocked = active && expectedSupport?.features?.pose === false;
        expect(
          Boolean(modelFeatureBlock(model, caps, "pose")),
          `${stateName}/${model.id} feature pose`,
        ).toBe(expectedPoseBlocked);
        expect(characterModelUsable(model, caps)).toBe(
          (!expectedBlocked && Array.isArray(model.ui?.viewAngles) && model.ui.viewAngles.length > 0) ||
            (!expectedBlocked && !expectedPoseBlocked && Boolean(model.ui?.poseLibrary)),
        );
        const vectorBackend = caps.platform === "macos" || caps.platform === "darwin" ? "mlx" : "candle";
        expect(vectorModelUsable(model, caps)).toBe(
          model.type === "vector" &&
            VECTOR_MODES.some(
              (mode) =>
                Boolean(model.capabilities?.includes(mode)) &&
                model.vector?.providers?.[vectorBackend]?.available === true,
            ),
        );
        verifiedTuples += 4;
      }

      // Partition invariants
      const avail = availableModels(catalog.models, caps);
      const blocked = blockedModels(catalog.models, caps);
      expect(avail.length + blocked.length).toBe(catalog.models.length);
      expect(blocked.every((m) => Boolean(modelBlock(m, caps)))).toBe(true);
      expect(avail.every((m) => !modelBlock(m, caps))).toBe(true);

      // Global features
      for (const key of GLOBAL_FEATURE_KEYS) {
        const expected = active && caps.features?.[key]?.supported === false;
        expect(Boolean(featureBlock(caps, key)), `${stateName}/feature/${key}`).toBe(expected);
        verifiedTuples++;
      }

      // Upscale engines (gating-independent intrinsic capability flags)
      for (const engine of UPSCALE_ENGINES) {
        const expected =
          engine === "seedvr2"
            ? caps.features?.imageUpscaleSeedvr2?.supported !== true
            : engine === "aura-sr"
              ? caps.features?.imageUpscaleAuraSr?.supported !== true
              : engine === "iris"
                ? caps.features?.imageUpscaleIris?.supported !== true
                : engine === "kandinsky-imagesr"
                  ? caps.features?.imageUpscaleKandinskyImagesr?.supported !== true
                  : false;
        expect(upscaleEngineBlocked(caps, engine), `${stateName}/upscale/${engine}`).toBe(expected);
        verifiedTuples++;
      }

      // Training targets
      for (const target of catalog.trainingTargets.targets) {
        const expectedKernelBlocked =
          !active || !target.kernel
            ? false
            : backend === "mlx"
              ? !(caps.training?.supportedKernels ?? []).includes(target.kernel)
              : Array.isArray(caps.training?.candleSupportedKernels) &&
                !caps.training.candleSupportedKernels.includes(target.kernel);
        expect(trainingKernelBlocked(caps, target.kernel), `${stateName}/train/${target.id}`).toBe(
          expectedKernelBlocked,
        );
        verifiedTuples++;
      }
    }

    expect(verifiedTuples).toBeGreaterThan(10000);
  });

  it("verifies APP-3 resolved inventory rows (37, 39, 41, 45) across all 137 catalog models with zero id-literal drift", () => {
    // Row 37: LTX-2.3 pipeline vs LTX-2.5 vs default video route
    expect(catalog.models.filter(isLtx25VideoModel).map((m) => m.id)).toEqual(["ltx_2_5"]);
    expect(catalog.models.filter(isLtx23PipelineModel).map((m) => m.id)).toEqual(["ltx_2_3"]);
    const videoModels = catalog.models.filter((m) => m.type === "video");
    expect(defaultVideoModelIdFor(videoModels)).toBe("ltx_2_3");
    // Reordering LTX-2.5 ahead of LTX-2.3 still picks recommended LTX-2.3
    const ltx25 = videoModels.find((m) => m.id === "ltx_2_5");
    const ltx23 = videoModels.find((m) => m.id === "ltx_2_3");
    expect(defaultVideoModelIdFor([ltx25, ltx23])).toBe("ltx_2_3");

    // Row 39: MOSS Image live catalog predicate
    expect(catalog.models.filter(isMossImageCatalogEntry).map((m) => m.id).sort()).toEqual([
      "moss_image_base",
      "moss_image_sft",
    ]);

    // Row 41: MiniMax-H3 default turbo variant selection from served capabilities
    const h3 = catalog.models.find((m) => m.id === "minimax_h3");
    const h3Ref = catalog.models.find((m) => m.id === "minimax_h3_ref");
    const variants = [
      { id: "minimax_h3_turbo_8step" },
      { id: "minimax_h3_turbo_4step_768p" },
      { id: "minimax_h3_ref2v_turbo_4step" },
    ];
    expect(defaultTurboVariant(h3, variants)?.id).toBe("minimax_h3_turbo_4step_768p");
    expect(defaultTurboVariant(h3Ref, variants)?.id).toBe("minimax_h3_ref2v_turbo_4step");

    // Row 45: trainingBaseTier derives LTX QLoRA q4 tier from served family metadata
    const ltxTargets = catalog.models
      .filter((m) => m.family === "ltx-video" && (m.downloads ?? []).some((d) => d.variant === "q4"))
      .map((m) => ({
        id: m.id,
        tier: trainingBaseTier({
          ...m,
          variants: [...new Set(m.downloads.map((d) => d.variant).filter(Boolean))].map((variant) => ({
            variant,
            installState: "installed",
          })),
        }),
      }));
    expect(ltxTargets).toEqual([
      { id: "ltx_2_3", tier: "q4" },
      { id: "ltx_2_5", tier: "q4" },
    ]);
  });

  it("HOOK-4 / OPT-2: flipping served capabilities or ModelSpec metadata flips availability with zero table edits", () => {
    const macCaps = catalog.platforms.macos;
    const linuxCaps = catalog.platforms.linux;

    // 1. Flipping a served model support flag immediately gates a model on that backend only.
    const zImage = catalog.models.find((m) => m.id === "z_image_turbo");
    expect(imageModelUsable(zImage, macCaps)).toBe(true);
    const macDisabledZ = { ...zImage, macSupport: { ...zImage.macSupport, supported: false } };
    expect(imageModelUsable(macDisabledZ, macCaps)).toBe(false);
    expect(imageModelUsable(macDisabledZ, linuxCaps)).toBe(true);

    // 2. Flipping a served per-model feature flag immediately gates that studio mode.
    const mossSft = catalog.models.find((m) => m.id === "moss_image_sft");
    expect(imageModelServesMode(mossSft, "edit_image", macCaps)).toBe(true);
    const macNoEditMoss = {
      ...mossSft,
      macSupport: { ...mossSft.macSupport, features: { ...mossSft.macSupport?.features, edit: false } },
    };
    expect(imageModelServesMode(macNoEditMoss, "edit_image", macCaps)).toBe(false);
    expect(imageModelServesMode(macNoEditMoss, "edit_image", linuxCaps)).toBe(true);

    // 3. Flipping a served videoMode flag immediately gates that video mode on the target backend.
    const ltx23 = catalog.models.find((m) => m.id === "ltx_2_3");
    expect(videoModelServesMode(ltx23, "image_to_video", linuxCaps)).toBe(true);
    const linuxNoI2v = {
      ...ltx23,
      candleSupport: {
        ...ltx23.candleSupport,
        features: {
          ...ltx23.candleSupport?.features,
          videoModes: { ...ltx23.candleSupport?.features?.videoModes, image_to_video: false },
        },
      },
    };
    expect(videoModelServesMode(linuxNoI2v, "image_to_video", linuxCaps)).toBe(false);
    expect(videoModelServesMode(linuxNoI2v, "image_to_video", macCaps)).toBe(true);

    // 4. Flipping a served training kernel immediately blocks/unblocks it.
    expect(trainingKernelBlocked(linuxCaps, "z_image_lora")).toBe(false);
    const withoutZKernel = {
      ...linuxCaps,
      training: {
        ...linuxCaps.training,
        candleSupportedKernels: linuxCaps.training.candleSupportedKernels.filter((k) => k !== "z_image_lora"),
      },
    };
    expect(trainingKernelBlocked(withoutZKernel, "z_image_lora")).toBe(true);

    // 5. Flipping a served global feature or upscale engine flag flips availability immediately.
    expect(upscaleEngineBlocked(linuxCaps, "seedvr2")).toBe(false);
    expect(
      upscaleEngineBlocked(
        { ...linuxCaps, features: { ...linuxCaps.features, imageUpscaleSeedvr2: { supported: false } } },
        "seedvr2",
      ),
    ).toBe(true);
    expect(featureBlock(macCaps, "videoUpscale")).toBeNull();
    expect(
      featureBlock(
        { ...macCaps, features: { ...macCaps.features, videoUpscale: { supported: false } } },
        "videoUpscale",
      )?.blocked,
    ).toBe(true);

    // 6. Option-panel predicates & served ModelSpec helpers light up for unseen model IDs carrying
    //    served metadata — and stay off when only a historical ID is passed without metadata.
    const unseenMoss = { id: "moss_image_nextgen", family: "moss_image", type: "image", capabilities: ["text_to_image", "edit_image"] };
    expect(isMossImage(unseenMoss)).toBe(true);
    expect(isMossImage({ id: "moss_image_base" })).toBe(false);
    const mossSpec = IMAGE_OPTION_REGISTRY.require("advanced.mossImage");
    expect(evaluatePredicate(mossSpec.appliesWhen, buildOptionContext({ model: unseenMoss }))).toBe(true);
    expect(
      evaluatePredicate(mossSpec.appliesWhen, buildOptionContext({ model: { ...unseenMoss, family: "other" } })),
    ).toBe(false);

    const unseenLtx25 = {
      id: "ltx_nextgen_25",
      family: "ltx-video",
      type: "video",
      loraCompatibility: { generation: "2.5" },
    };
    expect(isLtx25VideoModel(unseenLtx25)).toBe(true);
    expect(isLtx25VideoModel({ id: "ltx_2_5", family: "other", type: "video" })).toBe(false);
    const ltxPipelineSpec = VIDEO_OPTION_REGISTRY.require("advanced.ltxPipeline");
    expect(
      evaluatePredicate(
        ltxPipelineSpec.appliesWhen,
        buildOptionContext({ model: { id: "custom_ltx", resources: { distilledCheckpoint: { file: "x" } } } }),
      ),
    ).toBe(true);
    expect(
      evaluatePredicate(ltxPipelineSpec.appliesWhen, buildOptionContext({ model: { id: "ltx_2_3", resources: {} } })),
    ).toBe(false);
  });

  it("static source guard: deleted per-backend gating modules, tests, and exports are absent from apps/web/src", () => {
    const deletedPaths = [
      "macGating.js",
      "candleGating.js",
      "macGating.test.js",
      "candleGating.test.js",
    ];
    for (const rel of deletedPaths) {
      expect(existsSync(resolve(WEB_SRC_ROOT, rel)), `${rel} must remain deleted`).toBe(false);
    }

    const forbiddenSymbols = [
      "macGatingActive",
      "candleGatingActive",
      "macModelBlock",
      "candleModelBlock",
      "macModelFeatureBlock",
      "macVideoModeBlock",
      "candleVideoModeBlock",
      "macFeatureBlock",
      "macUpscaleEngineBlocked",
      "macTrainingKernelBlocked",
      "candleTrainingKernelBlocked",
      "macAvailableModels",
      "macBlockedModels",
      "candleAvailableModels",
      "DEFAULT_MAC_CAPABILITIES",
      "MAC_NOT_AVAILABLE_LABEL",
      "CANDLE_NOT_AVAILABLE_LABEL",
      "macReasonText",
      "ltxVideoModelId",
      "ltx25VideoModelId",
    ];

    const exportOrImportRegex = new RegExp(
      `(?:export\\s+(?:async\\s+)?(?:function|const|let|var)\\s+(${forbiddenSymbols.join("|")})\\b|import\\s*\\{[^}]*\\b(${forbiddenSymbols.join("|")})\\b[^}]*\\})`,
      "g",
    );

    const violations = [];
    for (const file of collectSourceFiles(WEB_SRC_ROOT)) {
      if (file === THIS_FILE) continue;
      const content = readFileSync(file, "utf8");
      for (const match of content.matchAll(exportOrImportRegex)) {
        violations.push(`${file.slice(WEB_SRC_ROOT.length + 1)}: ${match[0].trim()}`);
      }
    }
    expect(violations).toEqual([]);
  });
});
