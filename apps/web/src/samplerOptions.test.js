import { describe, expect, it } from "vitest";
import {
  GUIDANCE_METHOD_LABELS,
  SAMPLER_LABELS,
  SCHEDULER_LABELS,
  guidanceDefaultFromModel,
  guidanceMethodDefaultFromModel,
  guidanceMethodOptionsFromModel,
  maxStepsForModel,
  negativePromptInertAtGuidance,
  samplerDefaultFromModel,
  samplerOptionsFromModel,
  schedulerDefaultFromModel,
  schedulerOptionsFromModel,
  schedulerShiftDefaultFromModel,
  stepsDefaultFromModel,
  stepsMenuFromModel,
  guidanceIsOff,
  patchGridHint,
  nativeResolutionHint,
  promptTokenLimitHint,
} from "./samplerOptions.js";
import { fallbackModels } from "./testSupport/builtinModels.js";
import candidateCatalog from "./testUtils/catalogBaseline/candidate-catalog.json";

it.each(["candle", "mlx"])("projects MOSS SFT sampling menus and author defaults for %s", backend => {
  const model = candidateCatalog.models.find(model => model.id === "moss_image_sft");
  expect(samplerOptionsFromModel(model, backend)).toEqual(expect.arrayContaining(["euler", "er_sde"]));
  expect(schedulerOptionsFromModel(model, backend).sort()).toEqual(["beta", "moss_training_grid", "normal", "sgm_uniform", "simple"]);
  expect(samplerDefaultFromModel(model)).toBe("euler");
  expect(schedulerDefaultFromModel(model)).toBe("moss_training_grid");
});

describe("samplerOptions", () => {
  it("falls back to default-only when limits are missing", () => {
    expect(samplerOptionsFromModel(undefined)).toEqual(["default"]);
    expect(samplerOptionsFromModel({})).toEqual(["default"]);
    expect(schedulerOptionsFromModel({})).toEqual(["default"]);
  });

  it("returns options in canonical order regardless of manifest ordering", () => {
    const model = { limits: { samplers: ["uni_pc", "default", "euler"] } };
    expect(samplerOptionsFromModel(model)).toEqual(["default", "euler", "uni_pc"]);
  });

  it("preserves unknown sampler keys (forward-compat)", () => {
    const model = { limits: { samplers: ["default", "euler", "future"] } };
    expect(samplerOptionsFromModel(model)).toEqual(["default", "euler", "future"]);
  });

  it("scheduler options are ordered canonically", () => {
    const model = {
      limits: {
        schedulers: ["beta", "default", "karras", "sgm_uniform"],
      },
    };
    expect(schedulerOptionsFromModel(model)).toEqual([
      "default",
      "karras",
      "sgm_uniform",
      "beta",
    ]);
  });

  it("resolves the per-backend limits override (epic 7114)", () => {
    // SDXL-shaped asymmetry: full curated on MLX (base), narrow on candle.
    const model = {
      limits: { samplers: ["default", "euler", "dpmpp_2m"] },
      candle: { limits: { samplers: ["default", "ddim"] } },
    };
    expect(samplerOptionsFromModel(model, "mlx")).toEqual(["default", "euler", "dpmpp_2m"]);
    expect(samplerOptionsFromModel(model, "candle")).toEqual(["default", "ddim"]);
    // No / unknown backend falls back to the base menu.
    expect(samplerOptionsFromModel(model)).toEqual(["default", "euler", "dpmpp_2m"]);
    // Backend-asymmetric sampler menus: default-only on MLX (base), curated on candle.
    const asymmetric = {
      limits: { samplers: ["default"] },
      candle: { limits: { samplers: ["default", "euler", "heun"] } },
    };
    expect(samplerOptionsFromModel(asymmetric, "mlx")).toEqual(["default"]);
    expect(samplerOptionsFromModel(asymmetric, "candle")).toEqual(["default", "euler", "heun"]);
  });

  it("default helpers read defaults block with sensible fallbacks", () => {
    const model = {
      defaults: {
        sampler: "dpmpp_2m",
        scheduler: "karras",
        schedulerShift: 4.5,
        steps: 20,
        guidanceScale: 3.5,
      },
    };
    expect(samplerDefaultFromModel(model)).toBe("dpmpp_2m");
    expect(schedulerDefaultFromModel(model)).toBe("karras");
    expect(schedulerShiftDefaultFromModel(model)).toBe(4.5);
    expect(stepsDefaultFromModel(model)).toBe(20);
    expect(guidanceDefaultFromModel(model)).toBe(3.5);
  });

  it("invalid default values fall back gracefully", () => {
    expect(samplerDefaultFromModel({ defaults: { sampler: "" } })).toBe("default");
    expect(schedulerShiftDefaultFromModel({ defaults: { schedulerShift: -1 } })).toBe(3.0);
    expect(stepsDefaultFromModel({ defaults: { steps: 0 } })).toBeNull();
    expect(guidanceDefaultFromModel({ defaults: { guidanceScale: "n/a" } })).toBeNull();
  });

  // sc-19502 — `limits.steps` is the EXACT set of renderable step counts. The studio pins the Steps
  // control when there is exactly one, so this reader must agree with the backend gate
  // (`allowed_steps` in crates/sceneworks-core/src/video_request.rs) about what counts as a menu.
  it("reads limits.steps as an exact menu and treats an unusable one as no menu", () => {
    expect(stepsMenuFromModel({ limits: { steps: [8] } })).toEqual([8]);
    expect(stepsMenuFromModel({ limits: { steps: [4, 8] } })).toEqual([4, 8]);

    // No menu declared — the overwhelmingly common case, and it must stay unpinned.
    expect(stepsMenuFromModel(undefined)).toBeNull();
    expect(stepsMenuFromModel({})).toBeNull();
    expect(stepsMenuFromModel({ limits: {} })).toBeNull();

    // Unusable declarations fall back to NO menu rather than pinning the control to nothing — the
    // same tolerance the Rust reader has, because a stricter UI would block legal requests.
    expect(stepsMenuFromModel({ limits: { steps: [] } })).toBeNull();
    expect(stepsMenuFromModel({ limits: { steps: [0] } })).toBeNull();
    expect(stepsMenuFromModel({ limits: { steps: [8.5] } })).toBeNull();
    expect(stepsMenuFromModel({ limits: { steps: ["8"] } })).toBeNull();
    expect(stepsMenuFromModel({ limits: { steps: [null] } })).toBeNull();
    expect(stepsMenuFromModel({ limits: { steps: 8 } })).toBeNull();

    // A partially-unusable menu keeps its usable entries, matching the Rust reader.
    expect(stepsMenuFromModel({ limits: { steps: [8, 0, "12"] } })).toEqual([8]);
  });

  // sc-19502 — exercise the Steps reader with the actual shipped manifest through
  // the test-only loader. Runtime studios receive this policy through the live API.
  it("the fallback catalog pins LTX to its single baked step count", () => {
    for (const id of ["ltx_2_3", "ltx_2_3_eros"]) {
      const model = fallbackModels.find((entry) => entry.id === id);
      expect(model, `${id} present in the fallback catalog`).toBeTruthy();
      expect(stepsMenuFromModel(model), `${id} step menu`).toEqual([8]);
      // …and the studio's own default is that one legal value, so the common path never trips the
      // enqueue gate.
      expect(stepsDefaultFromModel(model), `${id} default steps`).toBe(8);
    }

    // A model without a declared menu keeps a free Steps control.
    expect(stepsMenuFromModel({ type: "video", limits: {} })).toBeNull();
  });

  it("guidance methods fall back to cfg-only and order canonically (epic 7434)", () => {
    // No advertisement → cfg-only, so the studio hides the picker (length 1).
    expect(guidanceMethodOptionsFromModel(undefined)).toEqual(["cfg"]);
    expect(guidanceMethodOptionsFromModel({})).toEqual(["cfg"]);
    // Manifest ordering is normalized to the canonical guidance order.
    const model = { limits: { guidanceMethods: ["cfg_pp", "cfg"] } };
    expect(guidanceMethodOptionsFromModel(model)).toEqual(["cfg", "cfg_pp"]);
  });

  it("resolves guidance methods per-backend — CFG++ is MLX-only (sc-7447)", () => {
    // SDXL-shaped: MLX advertises cfg_pp via the mlx override; candle (base) is cfg-only.
    const sdxl = {
      limits: { guidanceMethods: ["cfg"] },
      mlx: { limits: { guidanceMethods: ["cfg", "cfg_pp"] } },
    };
    expect(guidanceMethodOptionsFromModel(sdxl, "mlx")).toEqual(["cfg", "cfg_pp"]);
    expect(guidanceMethodOptionsFromModel(sdxl, "candle")).toEqual(["cfg"]);
    // No / unknown backend falls back to the base (cfg-only) menu.
    expect(guidanceMethodOptionsFromModel(sdxl)).toEqual(["cfg"]);
  });

  it("guidance default is cfg unless the model pins one", () => {
    expect(guidanceMethodDefaultFromModel(undefined)).toBe("cfg");
    expect(guidanceMethodDefaultFromModel({})).toBe("cfg");
    expect(guidanceMethodDefaultFromModel({ defaults: { guidanceMethod: "" } })).toBe("cfg");
    expect(guidanceMethodDefaultFromModel({ defaults: { guidanceMethod: "cfg_pp" } })).toBe(
      "cfg_pp",
    );
  });

  it("guidance labels cover the full vocabulary (epic 7434)", () => {
    for (const key of ["cfg", "cfg_rescale", "apg", "cfg_pp"]) {
      expect(GUIDANCE_METHOD_LABELS[key]).toBeTruthy();
    }
  });

  it("labels cover the full curated menu (epic 7114)", () => {
    for (const key of [
      "default",
      "euler",
      "euler_ancestral",
      "heun",
      "dpmpp_2m",
      "dpmpp_sde",
      "uni_pc",
      "lcm",
      "ddim",
    ]) {
      expect(SAMPLER_LABELS[key]).toBeTruthy();
    }
    for (const key of [
      "default",
      "normal",
      "simple",
      "karras",
      "exponential",
      "sgm_uniform",
      "beta",
      "ddim_uniform",
    ]) {
      expect(SCHEDULER_LABELS[key]).toBeTruthy();
    }
  });
  it("exposes Qwen Image 2.1's curated solver menu on both lanes (sc-24114)", () => {
    // Both providers publish curated_sampler_names()/curated_scheduler_names() and honour
    // req.sampler/req.scheduler, so the studio dropdown must appear (length > 1) with that menu.
    const qwen = fallbackModels.find((model) => model.id === "qwen_image_2_1");
    for (const backend of ["mlx", "candle", null]) {
      expect(samplerOptionsFromModel(qwen, backend)).toEqual([
        "default", "euler", "euler_ancestral", "heun", "dpmpp_2m", "dpmpp_sde", "uni_pc",
        "lcm", "ddim", "dpmpp_2m_sde", "er_sde",
      ]);
      expect(schedulerOptionsFromModel(qwen, backend)).toEqual([
        "default", "normal", "simple", "karras", "exponential", "sgm_uniform", "beta",
        "ddim_uniform", "beta57",
      ]);
    }
  });

  // sc-25679 — Iris-3B ships a 100-step default above the historical 80 ceiling.
  it("raises the Steps ceiling to the model's own default", () => {
    expect(maxStepsForModel({ defaults: { steps: 100 } })).toBe(100);
    expect(maxStepsForModel({ defaults: { steps: 40 } })).toBe(80);
    expect(maxStepsForModel(null)).toBe(80);
  });

  // sc-25679 — the negative prompt is the CFG unconditional for a declaring model.
  it("marks the negative prompt inert only at guidance 1.0 for a declaring model", () => {
    const iris = { image: { negativePromptRequiresGuidance: true }, defaults: { guidanceScale: 3.0 } };
    expect(negativePromptInertAtGuidance(iris, "")).toBe(false);
    expect(negativePromptInertAtGuidance(iris, "1")).toBe(true);
    expect(negativePromptInertAtGuidance(iris, 1)).toBe(true);
    expect(negativePromptInertAtGuidance(iris, "2.5")).toBe(false);
    expect(
      negativePromptInertAtGuidance({ ...iris, defaults: { guidanceScale: 1.0 } }, ""),
    ).toBe(true);
    const undeclared = { defaults: { guidanceScale: 1.0 } };
    expect(negativePromptInertAtGuidance(undeclared, "")).toBe(false);
  });
});

describe("sc-25681 image sampling-control declarations", () => {
  const iris = {
    id: "iris_3b",
    name: "Iris 3B",
    defaults: { guidanceScale: 3.0, schedulerShift: 4.0, sampler: "dpmpp_2m" },
    limits: { samplers: ["dpmpp_2m", "euler"], requiresDimensionsMultipleOf: 16 },
    image: { patchGridVisibleBelow: 1024 },
  };
  const plain = { id: "plain", defaults: { guidanceScale: 3.0 } };

  it("reads the sampler menu and shift default", () => {
    expect(samplerOptionsFromModel(iris)).toEqual(["euler", "dpmpp_2m"]);
    expect(samplerDefaultFromModel(iris)).toBe("dpmpp_2m");
    expect(schedulerShiftDefaultFromModel(iris)).toBe(4.0);
  });

  it("guidance is off exactly at 1.0, override or default", () => {
    expect(guidanceIsOff(iris, "1")).toBe(true);
    expect(guidanceIsOff(iris, "")).toBe(false);
    expect(guidanceIsOff({ defaults: { guidanceScale: 1 } }, "")).toBe(true);
  });

  it("hints at the patch grid below the declared side and never otherwise", () => {
    expect(patchGridHint(iris, 1024, 1024)).toBeNull();
    expect(patchGridHint(iris, 1216, 832)).toBe("Below 1024px a side, Iris 3B shows a visible patch grid.");
    expect(patchGridHint(plain, 512, 512)).toBeNull();
  });
});

describe("Supra2-IMG interface hints (sc-24215)", () => {
  const supra2 = {
    name: "Supra2-IMG",
    image: { supportsNegativePrompt: false, maxPromptTokens: 128 },
    limits: { resolutions: ["256x256"], minDimension: 256, maxDimension: 256 },
  };

  it("states a single native size and never a free-size range", () => {
    expect(nativeResolutionHint(supra2)).toBe("Supra2-IMG renders at its native 256×256 only.");
    expect(nativeResolutionHint({ name: "Q", limits: { minDimension: 32, maxDimension: 2752 } })).toBeNull();
    expect(nativeResolutionHint({ name: "P", limits: {} })).toBeNull();
    expect(nativeResolutionHint(undefined)).toBeNull();
  });

  it("reads a declared step ceiling and keeps the generic one otherwise", () => {
    expect(maxStepsForModel({ ...supra2, limits: { ...supra2.limits, hardMaxSteps: 100000 } })).toBe(100000);
    expect(maxStepsForModel(supra2)).toBe(80);
    expect(maxStepsForModel({ defaults: { steps: 100 } })).toBe(100);
  });

  it("states the declared prompt-token budget and its truncation", () => {
    expect(promptTokenLimitHint(supra2)).toBe(
      "Supra2-IMG reads up to 128 prompt tokens; anything longer is truncated and the image is flagged.",
    );
    expect(promptTokenLimitHint({ name: "P", image: {} })).toBeNull();
    expect(promptTokenLimitHint({ name: "P", image: { maxPromptTokens: 0 } })).toBeNull();
  });

  it("says a refusing engine refuses a longer prompt instead of truncating it (SW-7163)", () => {
    expect(promptTokenLimitHint({ name: "Krea 2 Turbo", image: { maxPromptTokens: 1024, promptOverflow: "refuse" } })).toBe(
      "Krea 2 Turbo reads up to 1,024 prompt tokens; a longer prompt is refused.",
    );
    // The declared limit is the text-to-image one; edit encodes with its own, larger limit.
    expect(
      promptTokenLimitHint({ name: "Krea 2 Turbo", image: { maxPromptTokens: 1024, promptOverflow: "refuse" } }, "edit_image"),
    ).toBeNull();
  });
});

it("uses the provider's CFG-off value for offset guidance", () => {
  const model = { image: { negativePromptRequiresGuidance: true, guidanceOffValue: 0 }, defaults: { guidanceScale: 0 } };
  expect(negativePromptInertAtGuidance(model, "")).toBe(true);
  expect(negativePromptInertAtGuidance(model, "0")).toBe(true);
  expect(negativePromptInertAtGuidance(model, "1.5")).toBe(false);
});
