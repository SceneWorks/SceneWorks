import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GeneratedOptionPanel } from "../GeneratedOptionPanel.jsx";
import { IMAGE_OPTION_REGISTRY } from "../imageSchema.js";
import { buildOptionContext, evaluatePredicate, resolveDefaultRule } from "../predicates.js";
import { createCustomRendererRegistry } from "../customRenderers.js";
import {
  SAMPLER_LABELS,
  SCHEDULER_LABELS,
  samplerOptionsFromModel,
  schedulerOptionsFromModel,
} from "../../samplerOptions.js";
import { resolutionEnvelope, resolutionFor } from "../../aspectResolution.js";
import { imageModelServesMode, imageModelUsable } from "../../modelEligibility.js";
import { modelPreviewSupport } from "../../previewSupport.js";

/**
 * Exact `ModelSpec::project(...)` JSON shape emitted by `sceneworks-core` for an unseen
 * existing-class `z-image` model (`pat3_demo_z_image`) added purely via data + graph (`PAT-3`).
 * Zero edits to `apps/web/src/` are required for this unseen model to render with complete
 * steps, guidance, sampler/scheduler menus, aspect/size constraints, and feature toggles.
 */
const PAT3_PROJECTED_MODEL = Object.freeze({
  id: "pat3_demo_z_image",
  name: "PAT-3 Demo Z-Image",
  family: "z-image",
  type: "image",
  adapter: "z_image_diffusers",
  capabilities: ["text_to_image"],
  image: {
    negativePromptRequiresGuidance: true,
    supportsHiresFix: true,
  },
  defaults: {
    resolution: "1024x1024",
    steps: 50,
    guidanceScale: 4.0,
    count: 1,
    sampler: "default",
    scheduler: "default",
  },
  limits: {
    resolutions: ["512x512", "768x768", "1024x1024", "1280x720", "720x1280"],
    minDimension: 512,
    maxDimension: 2048,
    requiresDimensionsMultipleOf: 16,
    count: [1, 2, 4],
    samplers: ["default", "euler", "euler_ancestral", "heun", "dpmpp_2m", "uni_pc"],
    schedulers: ["default", "normal", "simple", "karras", "beta"],
  },
  loraCompatibility: {
    families: ["z-image"],
    types: ["style", "enhance", "character"],
  },
  pag: {
    numBlocks: 30,
    blockDomain: "layers",
    defaultLayers: [15],
    defaultStart: 0.0,
    defaultStop: 1.0,
    recommendedScale: 1.5,
    maxScale: 15.0,
  },
  features: {
    low_res_start: true,
    bounded_decode: true,
    bounded_attention: true,
  },
  feature_details: {
    low_res_start: {
      feature_id: "low_res_start",
      version: 1,
      class: "recipe",
      applicable: true,
    },
  },
  preview: {
    byBackend: {
      mlx: true,
      candle: true,
    },
  },
  macSupport: {
    supported: true,
    features: {
      edit: false,
      reference: false,
      pose: false,
    },
  },
  candleSupport: {
    supported: true,
    features: {
      edit: false,
      reference: false,
      pose: false,
    },
  },
  mlx: {
    standardTierLayout: true,
    quantize: 4,
    minMemoryGb: 24,
    measured: true,
  },
  candle: {
    standardTierLayout: true,
    supportsSequentialOffload: true,
    minMemoryGb: 24,
    vramGbByTier: { q4: 20.0, q8: 25.0, bf16: 34.0 },
    measured: true,
  },
  ui: {
    label: "PAT-3 Demo Z-Image",
    description: "Existing-class z-image fixture for PAT-3 zero-code-edit verification.",
    promptGuide: "prompt-guides/z-image.md",
  },
});

const MAC_CAPABILITIES = Object.freeze({
  platform: "macos",
  macGatingActive: true,
  candleGatingActive: false,
  features: {},
  training: { supportedKernels: [] },
});

describe("SW-7066 / PAT-3: unseen existing-class ModelSpec renders in Web UI with zero apps/web/src edits", () => {
  let container;
  let root;

  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    vi.restoreAllMocks();
  });

  it("derives eligibility, preview support, sampler/scheduler menus, defaults, and aspect/size constraints purely from projected ModelSpec", () => {
    // 1. Served eligibility + preview support work immediately for an unseen model ID.
    expect(imageModelUsable(PAT3_PROJECTED_MODEL, MAC_CAPABILITIES)).toBe(true);
    expect(imageModelServesMode(PAT3_PROJECTED_MODEL, "text_to_image", MAC_CAPABILITIES)).toBe(true);
    expect(imageModelServesMode(PAT3_PROJECTED_MODEL, "edit_image", MAC_CAPABILITIES)).toBe(false);
    expect(modelPreviewSupport(PAT3_PROJECTED_MODEL, "mlx")).toBe(true);
    expect(modelPreviewSupport(PAT3_PROJECTED_MODEL, "candle")).toBe(true);

    // 2. Sampler and scheduler menus are derived from `limits.samplers` / `limits.schedulers`
    //    and ordered + labeled without adding the model ID anywhere in `samplerOptions.js`.
    const samplers = samplerOptionsFromModel(PAT3_PROJECTED_MODEL, "mlx");
    const schedulers = schedulerOptionsFromModel(PAT3_PROJECTED_MODEL, "mlx");
    expect(samplers).toEqual(["default", "euler", "euler_ancestral", "heun", "dpmpp_2m", "uni_pc"]);
    expect(schedulers).toEqual(["default", "normal", "simple", "karras", "beta"]);
    for (const id of samplers) {
      expect(SAMPLER_LABELS[id], `missing label for sampler ${id}`).toBeTruthy();
    }
    for (const id of schedulers) {
      expect(SCHEDULER_LABELS[id], `missing label for scheduler ${id}`).toBeTruthy();
    }

    // 3. Aspect/size envelope derives stride, bounds, and megapixel band directly from projected limits.
    const envelope = resolutionEnvelope(PAT3_PROJECTED_MODEL, PAT3_PROJECTED_MODEL.limits.resolutions);
    expect(envelope.fixed).toBe(false);
    expect(envelope.stride).toBe(16);
    expect(envelope.minSide).toBe(512);
    expect(envelope.maxSide).toBe(2048);
    expect(envelope.minArea).toBe(512 * 512);
    expect(envelope.maxArea).toBe(1024 * 1024);
    const derivedSquare = resolutionFor({ id: "1:1", width: 1, height: 1 }, 0.5625, envelope);
    const [w, h] = derivedSquare.split("x").map(Number);
    expect(w % envelope.stride).toBe(0);
    expect(h % envelope.stride).toBe(0);
    expect(w).toBeGreaterThanOrEqual(envelope.minSide);
    expect(w).toBeLessThanOrEqual(envelope.maxSide);

    // 4. OptionSpec predicates & defaults resolve directly off the projected ModelSpec.
    const ctx = buildOptionContext({ operation: "text_to_image", model: PAT3_PROJECTED_MODEL });
    expect(resolveDefaultRule(IMAGE_OPTION_REGISTRY.require("advanced.steps").default, ctx)).toBe(50);
    expect(resolveDefaultRule(IMAGE_OPTION_REGISTRY.require("advanced.guidanceScale").default, ctx)).toBe(4.0);
    expect(resolveDefaultRule(IMAGE_OPTION_REGISTRY.require("advanced.resolution").default, ctx)).toBe("1024x1024");
    expect(evaluatePredicate(IMAGE_OPTION_REGISTRY.require("advanced.steps").appliesWhen, ctx)).toBe(true);
    expect(evaluatePredicate(IMAGE_OPTION_REGISTRY.require("advanced.guidanceScale").appliesWhen, ctx)).toBe(true);
    expect(evaluatePredicate(IMAGE_OPTION_REGISTRY.require("advanced.sampler").appliesWhen, ctx)).toBe(true);
    expect(evaluatePredicate(IMAGE_OPTION_REGISTRY.require("advanced.scheduler").appliesWhen, ctx)).toBe(true);
    expect(evaluatePredicate(IMAGE_OPTION_REGISTRY.require("advanced.lowResStart").appliesWhen, ctx)).toBe(true);
    expect(evaluatePredicate(IMAGE_OPTION_REGISTRY.require("advanced.pag").appliesWhen, ctx)).toBe(true);
    expect(evaluatePredicate(IMAGE_OPTION_REGISTRY.require("image.hiresFix.enabled").appliesWhen, ctx)).toBe(true);
    // Unrelated family/absent-feature controls remain cleanly hidden.
    expect(evaluatePredicate(IMAGE_OPTION_REGISTRY.require("advanced.nag").appliesWhen, ctx)).toBe(false);
    expect(evaluatePredicate(IMAGE_OPTION_REGISTRY.require("advanced.mossImage").appliesWhen, ctx)).toBe(false);
  });

  it("renders GeneratedOptionPanel controls (steps, guidance, sampler, scheduler, lowResStart, PAG, Hires.fix) and hides gated features when flipped off", async () => {
    const samplers = samplerOptionsFromModel(PAT3_PROJECTED_MODEL, "mlx");
    const schedulers = schedulerOptionsFromModel(PAT3_PROJECTED_MODEL, "mlx");
    const onStepsChange = vi.fn();
    const onGuidanceChange = vi.fn();
    const onSamplerChange = vi.fn();
    const onSchedulerChange = vi.fn();
    const onHiresChange = vi.fn();

    const customRenderers = createCustomRendererRegistry({
      lowResStart: ({ spec }) => <div data-testid="pat3-low-res-start">{spec.id}</div>,
      pag: ({ spec, ctx }) => (
        <div data-testid="pat3-pag" data-blocks={ctx.model.pag?.numBlocks}>
          {spec.id}
        </div>
      ),
    });

    const ctx = buildOptionContext({ operation: "text_to_image", model: PAT3_PROJECTED_MODEL });
    const items = [
      {
        id: "advanced.steps",
        binding: {
          id: "pat3-steps",
          value: PAT3_PROJECTED_MODEL.defaults.steps,
          parse: Number,
          onChange: onStepsChange,
        },
      },
      {
        id: "advanced.guidanceScale",
        binding: {
          id: "pat3-guidance",
          value: PAT3_PROJECTED_MODEL.defaults.guidanceScale,
          parse: Number,
          onChange: onGuidanceChange,
        },
      },
      {
        id: "advanced.sampler",
        binding: {
          id: "pat3-sampler",
          value: "default",
          options: samplers.map((value) => ({ value, label: SAMPLER_LABELS[value] })),
          onChange: onSamplerChange,
        },
      },
      {
        id: "advanced.scheduler",
        binding: {
          id: "pat3-scheduler",
          value: "default",
          options: schedulers.map((value) => ({ value, label: SCHEDULER_LABELS[value] })),
          onChange: onSchedulerChange,
        },
      },
      {
        id: "image.hiresFix.enabled",
        binding: {
          id: "pat3-hires",
          value: false,
          onChange: onHiresChange,
        },
      },
      {
        id: "advanced.lowResStart",
        binding: {
          value: null,
          onChange: () => {},
        },
      },
      {
        id: "advanced.pag",
        binding: {
          value: null,
          onChange: () => {},
        },
      },
      {
        id: "advanced.nag",
        binding: {
          value: null,
          onChange: () => {},
        },
      },
    ];

    await act(async () => {
      root.render(
        <GeneratedOptionPanel
          className="pat3-panel"
          context={ctx}
          customRenderers={customRenderers}
          items={items}
          registry={IMAGE_OPTION_REGISTRY}
        />,
      );
    });

    const stepsEl = container.querySelector("#pat3-steps");
    const guidanceEl = container.querySelector("#pat3-guidance");
    const samplerEl = container.querySelector("#pat3-sampler");
    const schedulerEl = container.querySelector("#pat3-scheduler");
    const hiresEl = container.querySelector("#pat3-hires");
    const lowResEl = container.querySelector('[data-testid="pat3-low-res-start"]');
    const pagEl = container.querySelector('[data-testid="pat3-pag"]');

    expect(stepsEl?.value).toBe("50");
    expect(guidanceEl?.value).toBe("4");
    expect([...samplerEl.options].map((opt) => opt.value)).toEqual(samplers);
    expect([...schedulerEl.options].map((opt) => opt.value)).toEqual(schedulers);
    expect(hiresEl?.checked).toBe(false);
    expect(lowResEl?.textContent).toBe("advanced.lowResStart");
    expect(pagEl?.getAttribute("data-blocks")).toBe("30");

    // Flipping `features.low_res_start` to false hides the feature toggle automatically.
    const withoutLowRes = {
      ...PAT3_PROJECTED_MODEL,
      features: { ...PAT3_PROJECTED_MODEL.features, low_res_start: false },
    };
    await act(async () => {
      root.render(
        <GeneratedOptionPanel
          className="pat3-panel"
          context={buildOptionContext({ operation: "text_to_image", model: withoutLowRes })}
          customRenderers={customRenderers}
          items={items}
          registry={IMAGE_OPTION_REGISTRY}
        />,
      );
    });
    expect(container.querySelector('[data-testid="pat3-low-res-start"]')).toBeNull();
    expect(container.querySelector("#pat3-steps")).not.toBeNull();
  });
});
