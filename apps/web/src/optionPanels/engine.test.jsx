import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { evaluatePredicate, resolveDefaultRule, shouldEmitOptionValue } from "./predicates.js";
import { applyOptionEffects, evaluateActiveEffects, isTargetExcluded } from "./effects.js";
import { CORE_CUSTOM_RENDERERS, createCustomRendererRegistry, isEnumeratedCustomRenderer } from "./customRenderers.js";
import { IMAGE_OPTION_REGISTRY } from "./imageSchema.js";
import { SIMPLE_AUDIO_OPTION_REGISTRY, SIMPLE_VIDEO_OPTION_REGISTRY } from "./simpleSchema.js";
import { GeneratedOptionControl, GeneratedOptionDisclosure } from "./GeneratedOptionControl.jsx";
import { GeneratedOptionPanel } from "./GeneratedOptionPanel.jsx";
import { issue, summarize } from "../validation/issues.js";

beforeEach(() => {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
});

describe("optionPanels predicate, default, and effect engine", () => {
  it("evaluates every OptionSpec Predicate variant consistently with Rust", () => {
    const ctx = {
      operation: "text_to_image",
      model: {
        type: "image",
        family: "moss_image",
        adapter: "pulid_flux",
        capabilities: ["text_to_image", "edit_image"],
        image: { supportsGuidance: true, supportsCfgInterval: false },
        loraCompatibility: { types: ["acceleration"] },
        features: { low_res_start: true },
      },
      features: { id: "moss_image", supports_lora: true, decoders: ["alt"] },
      target: { id: "moss_image_lora", kernel: "moss_lora", limits: { supportsWeightNoise: false } },
    };

    expect(evaluatePredicate("always", ctx)).toBe(true);
    expect(evaluatePredicate({ operation: "text_to_image" }, ctx)).toBe(true);
    expect(evaluatePredicate({ operation: "edit_image" }, ctx)).toBe(false);
    expect(evaluatePredicate({ modality: "image" }, ctx)).toBe(true);
    expect(evaluatePredicate({ family: "moss_image" }, ctx)).toBe(true);
    expect(evaluatePredicate({ capability: "edit_image" }, ctx)).toBe(true);
    expect(evaluatePredicate({ adapter: "pulid_flux" }, ctx)).toBe(true);
    expect(evaluatePredicate({ generator: "moss_image" }, ctx)).toBe(true);
    expect(evaluatePredicate({ modelField: "image.supportsGuidance" }, ctx)).toBe(true);
    expect(evaluatePredicate({ modelField: "image.supportsCfgInterval" }, ctx)).toBe(false);
    expect(evaluatePredicate({ modelNotFalse: "image.supportsGuidance" }, ctx)).toBe(true);
    expect(evaluatePredicate({ modelNotFalse: "image.supportsCfgInterval" }, ctx)).toBe(false);
    expect(evaluatePredicate({ modelNotFalse: "image.unsetFlag" }, ctx)).toBe(true);
    expect(evaluatePredicate({ modelContains: ["loraCompatibility.types", "acceleration"] }, ctx)).toBe(true);
    expect(evaluatePredicate({ feature: "low_res_start" }, ctx)).toBe(true);
    expect(evaluatePredicate({ feature: "supports_lora" }, ctx)).toBe(true);
    expect(evaluatePredicate({ feature: "missing" }, ctx)).toBe(false);
    // Explicit disable in ctx.features (false or []) must not fall back to model.features.
    const disabledFeatureCtx = {
      ...ctx,
      model: { ...ctx.model, features: { low_res_start: true, decoders: ["alt"] } },
      features: { id: "moss_image", low_res_start: false, decoders: [] },
    };
    expect(evaluatePredicate({ feature: "low_res_start" }, disabledFeatureCtx)).toBe(false);
    expect(evaluatePredicate({ feature: "decoders" }, disabledFeatureCtx)).toBe(false);
    expect(evaluatePredicate({ trainingKernel: "moss_lora" }, ctx)).toBe(true);
    expect(evaluatePredicate({ trainingId: "moss_image_lora" }, ctx)).toBe(true);
    expect(evaluatePredicate({ trainingTarget: "limits.supportsWeightNoise" }, ctx)).toBe(false);
    expect(evaluatePredicate({ not: { family: "sdxl" } }, ctx)).toBe(true);
    expect(evaluatePredicate({ all: [{ modality: "image" }, { not: { family: "sdxl" } }] }, ctx)).toBe(true);
    expect(evaluatePredicate({ any: [{ modality: "video" }, { family: "moss_image" }] }, ctx)).toBe(true);
  });

  it("resolves default rules and emit-when-default semantics", () => {
    const ctx = { model: { defaults: { steps: 25, guidanceScale: 4 } } };
    expect(resolveDefaultRule({ literal: "\"4k\"" }, ctx)).toBe("4k");
    expect(resolveDefaultRule({ model: "defaults.steps" }, ctx)).toBe(25);
    expect(resolveDefaultRule("absent", ctx)).toBeUndefined();

    const stepsSpec = IMAGE_OPTION_REGISTRY.require("advanced.steps");
    expect(shouldEmitOptionValue(stepsSpec, "", ctx)).toBe(false);
    expect(shouldEmitOptionValue(stepsSpec, 25, ctx)).toBe(false);
    expect(shouldEmitOptionValue(stepsSpec, 30, ctx)).toBe(true);
    expect(shouldEmitOptionValue({ ...stepsSpec, ui: { ...stepsSpec.ui, emitWhenDefault: true } }, 25, ctx)).toBe(true);
  });

  it("executes declared OptionSpec side effects and computes exclusions", () => {
    const pid = IMAGE_OPTION_REGISTRY.require("advanced.usePid");
    const upscale = IMAGE_OPTION_REGISTRY.require("image.upscale.enabled");
    const hires = IMAGE_OPTION_REGISTRY.require("image.hiresFix.enabled");
    const decoder = IMAGE_OPTION_REGISTRY.require("advanced.decoder");
    const mossAccel = IMAGE_OPTION_REGISTRY.require("advanced.mossImage.acceleration");
    const phases = IMAGE_OPTION_REGISTRY.require("advanced.phases");

    const setDecoder = vi.fn();
    const setHires = vi.fn();
    const setUpscale = vi.fn();
    const setPid = vi.fn();

    applyOptionEffects(pid, true, {
      "advanced.decoder": setDecoder,
      "image.hiresFix": setHires,
      "image.upscale": setUpscale,
    });
    expect(setDecoder).toHaveBeenCalledWith("native");
    expect(setHires).toHaveBeenCalledWith(false);
    expect(setUpscale).toHaveBeenCalledWith(false);

    applyOptionEffects(upscale, true, { "image.hiresFix.enabled": setHires, "advanced.usePid": setPid });
    expect(setHires).toHaveBeenCalledTimes(2);
    expect(setPid).toHaveBeenCalledWith(false);

    setPid.mockClear();
    applyOptionEffects(decoder, "alt_vae", { "advanced.usePid": setPid });
    expect(setPid).toHaveBeenCalledWith(false);

    expect(isTargetExcluded([pid, upscale, hires], { "advanced.usePid": true }, "image.hiresFix.enabled")).toBe(true);
    expect(isTargetExcluded([pid, upscale, hires], { "advanced.usePid": false }, "image.hiresFix.enabled")).toBe(false);

    const dmdEffects = evaluateActiveEffects([mossAccel], { "advanced.mossImage.acceleration": "turbo8_bf16" });
    expect(dmdEffects.excluded.has("image.negativePrompt")).toBe(true);
    expect(dmdEffects.overrides.has("advanced.steps")).toBe(true);

    const phaseEffects = evaluateActiveEffects([phases], { "advanced.phases": true });
    expect(phaseEffects.excluded.has("advanced.usePid")).toBe(true);
    expect(phaseEffects.excluded.has("image.hiresFix")).toBe(true);
  });

  it("enumerates all 12 core structured custom renderers and rejects unregistered ones", () => {
    for (const name of CORE_CUSTOM_RENDERERS) {
      expect(isEnumeratedCustomRenderer(name)).toBe(true);
      expect(IMAGE_OPTION_REGISTRY.customRenderers).toContain(name);
    }
    expect(() => createCustomRendererRegistry({ unapprovedWidget: () => null })).toThrow(/Unregistered custom renderer/);
    expect(SIMPLE_VIDEO_OPTION_REGISTRY.byId("video.duration")).toBeTruthy();
    expect(SIMPLE_AUDIO_OPTION_REGISTRY.byId("audio.voice")).toBeTruthy();
  });
});

describe("GeneratedOptionPanel and GeneratedOptionDisclosure rendering", () => {
  let container;
  let root;

  beforeEach(() => {
    container = document.createElement("div");
    document.body.append(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
  });

  it("defaults disclosures collapsed and renders primitives + custom renderers with invalidProps", async () => {
    const onCountChange = vi.fn();
    const onUpscaleChange = vi.fn();
    const onClearHires = vi.fn();
    const validationSummary = summarize([issue.error("count", "Count must be 1..8")]);
    const customRenderers = createCustomRendererRegistry({
      numberPair: ({ label, binding }) => (
        <label>
          {label}
          <input value={binding.value} onChange={(e) => binding.onChange(e.target.value)} />
        </label>
      ),
    });

    await act(async () => {
      root.render(
        <div>
          <GeneratedOptionDisclosure summary="Advanced">
            <span>Hidden body</span>
          </GeneratedOptionDisclosure>
          <GeneratedOptionPanel
            className="studio-grid"
            context={{ operation: "text_to_image", model: { type: "image", image: { supportsCfgInterval: true } } }}
            customRenderers={customRenderers}
            effectSetters={{ "image.hiresFix.enabled": onClearHires }}
            items={[
              { id: "image.count", binding: { value: 4, parse: Number, onChange: onCountChange } },
              { id: "advanced.cfgInterval", binding: { value: "0.2, 0.8", onChange: () => {} } },
              { id: "image.upscale.enabled", binding: { value: false, onChange: onUpscaleChange } },
            ]}
            registry={IMAGE_OPTION_REGISTRY}
            validationSummary={validationSummary}
          />
        </div>,
      );
    });

    const details = container.querySelector("details");
    expect(details.open).toBe(false);

    const countInput = container.querySelector('input[type="number"]');
    expect(countInput.getAttribute("aria-invalid")).toBe("true");
    expect(countInput.min).toBe("1");
    expect(countInput.max).toBe("8");

    const upscaleCheckbox = container.querySelector('input[type="checkbox"]');
    await act(async () => upscaleCheckbox.click());
    expect(onUpscaleChange).toHaveBeenCalledWith(true);
    expect(onClearHires).toHaveBeenCalledWith(false);
  });

  it("matches canonical validation field paths for advanced.* and nested request options, and honors explicit overrides", async () => {
    const validationSummary = summarize([
      issue.error("advanced.steps", "Steps must be positive"),
      issue.error("hiresFix.steps", "Hires steps out of range"),
      issue.error("advanced.nag", "NAG alpha out of range"),
      issue.error("upscale.factor", "Factor must be 2 or 4"),
      issue.error("custom.alias", "Custom error"),
    ]);
    const customRenderers = createCustomRendererRegistry({
      nag: ({ invalidProps: attrs }) => <input data-testid="nag-control" {...attrs} />,
    });

    await act(async () => {
      root.render(
        <GeneratedOptionPanel
          className="studio-grid"
          context={{
            operation: "text_to_image",
            model: { type: "image", supportsHiresFix: true, nag: true },
          }}
          customRenderers={customRenderers}
          items={[
            {
              id: "advanced.steps",
              skipPredicate: true,
              binding: { id: "opt-steps", value: 0, onChange: () => {} },
            },
            {
              id: "image.hiresFix.steps",
              skipPredicate: true,
              binding: { id: "opt-hires-steps", value: 999, onChange: () => {} },
            },
            {
              id: "advanced.nag",
              skipPredicate: true,
              binding: { value: {}, onChange: () => {} },
            },
            {
              id: "image.upscale.factor",
              skipPredicate: true,
              binding: { id: "opt-upscale-factor", options: [2, 4], value: 2, onChange: () => {} },
            },
            {
              id: "advanced.guidanceScale",
              skipPredicate: true,
              binding: { id: "opt-guidance-ok", value: 4, onChange: () => {} },
            },
            {
              id: "image.seed",
              skipPredicate: true,
              binding: {
                id: "opt-explicit-array",
                validationField: ["unrelated.field", "custom.alias"],
                value: "",
                onChange: () => {},
              },
            },
            {
              id: "advanced.steps",
              key: "override-nonmatching",
              skipPredicate: true,
              binding: {
                id: "opt-explicit-override",
                validationField: "no.match",
                value: "",
                onChange: () => {},
              },
            },
          ]}
          registry={IMAGE_OPTION_REGISTRY}
          validationSummary={validationSummary}
        />,
      );
    });

    expect(container.querySelector("#opt-steps").getAttribute("aria-invalid")).toBe("true");
    expect(container.querySelector("#opt-hires-steps").getAttribute("aria-invalid")).toBe("true");
    expect(container.querySelector('[data-testid="nag-control"]').getAttribute("aria-invalid")).toBe("true");
    expect(container.querySelector("#opt-upscale-factor").getAttribute("aria-invalid")).toBe("true");
    expect(container.querySelector("#opt-guidance-ok").getAttribute("aria-invalid")).toBeNull();
    expect(container.querySelector("#opt-explicit-array").getAttribute("aria-invalid")).toBe("true");
    expect(container.querySelector("#opt-explicit-override").getAttribute("aria-invalid")).toBeNull();

    // Ensure hiresFix.steps error alone does not bleed onto advanced.steps (and vice versa).
    const hiresOnlySummary = summarize([issue.error("hiresFix.steps", "Hires steps out of range")]);
    await act(async () => {
      root.render(
        <GeneratedOptionPanel
          className="studio-grid"
          context={{ operation: "text_to_image", model: { type: "image" } }}
          items={[
            { id: "advanced.steps", skipPredicate: true, binding: { id: "only-steps", value: 20, onChange: () => {} } },
            { id: "image.hiresFix.steps", skipPredicate: true, binding: { id: "only-hires", value: 999, onChange: () => {} } },
          ]}
          registry={IMAGE_OPTION_REGISTRY}
          validationSummary={hiresOnlySummary}
        />,
      );
    });
    expect(container.querySelector("#only-steps").getAttribute("aria-invalid")).toBeNull();
    expect(container.querySelector("#only-hires").getAttribute("aria-invalid")).toBe("true");
  });

  it("suppresses spec.ui.placeholder when binding explicitly passes placeholder: undefined", async () => {
    await act(async () => {
      root.render(
        <GeneratedOptionPanel
          className="studio-grid"
          context={{ operation: "text_to_image", model: { type: "image" } }}
          items={[
            {
              id: "advanced.schedulerShift",
              key: "default-placeholder",
              skipPredicate: true,
              binding: { id: "shift-default", value: "", onChange: () => {} },
            },
            {
              id: "advanced.schedulerShift",
              key: "suppressed-placeholder",
              skipPredicate: true,
              binding: { id: "shift-suppressed", value: "", placeholder: undefined, onChange: () => {} },
            },
            {
              id: "advanced.schedulerShift",
              key: "custom-placeholder",
              skipPredicate: true,
              binding: { id: "shift-custom", value: "", placeholder: "Custom shift", onChange: () => {} },
            },
          ]}
          registry={IMAGE_OPTION_REGISTRY}
        />,
      );
    });

    expect(container.querySelector("#shift-default").getAttribute("placeholder")).toBe("Model default");
    expect(container.querySelector("#shift-suppressed").getAttribute("placeholder")).toBeNull();
    expect(container.querySelector("#shift-custom").getAttribute("placeholder")).toBe("Custom shift");
  });

  it("supports range field layout with hint outside label and guards null radioGroup options", async () => {
    const onRangeChange = vi.fn();
    await act(async () => {
      root.render(
        <div>
          <GeneratedOptionControl
            binding={{
              renderer: "range",
              layout: "field",
              className: "control-scale-field",
              rowClassName: "lora-weight-row",
              valueClassName: "lora-weight-value",
              labelNode: <span>Pose lock strength</span>,
              ariaLabel: "Pose lock strength",
              min: 0,
              max: 2,
              step: 0.05,
              value: 0.75,
              valueDisplay: "0.75",
              onChange: onRangeChange,
              hint: <p className="field-hint">Hint outside label</p>,
              after: <div className="after-note">After</div>,
            }}
            spec={{ id: "advanced.controlScale", key: "controlScale", ui: { label: "Pose lock strength", renderer: "range" } }}
          />
          <GeneratedOptionControl
            binding={{
              renderer: "range",
              layout: "field",
              id: "labeled-range",
              value: 1,
              valueDisplay: "1.0",
              onChange: onRangeChange,
              hint: <p className="field-hint">Separate hint</p>,
            }}
            spec={{ id: "test.range", key: "range", ui: { label: "Strength", renderer: "range" } }}
          />
          <GeneratedOptionControl
            binding={{
              renderer: "radioGroup",
              options: [null, { value: "a", label: "Option A", tooltip: "Tip A" }],
              value: "a",
              onChange: () => {},
            }}
            spec={{ id: "test.radio", key: "radio", ui: { label: "Choice", renderer: "radioGroup" } }}
          />
        </div>,
      );
    });

    const field = container.querySelector(".control-scale-field");
    expect(field?.tagName).toBe("DIV");
    expect(field?.querySelector(".lora-weight-row > span:first-child")?.textContent).toBe("Pose lock strength");
    expect(field?.querySelector(".lora-weight-row .lora-weight-value")?.textContent).toBe("0.75");
    expect(field?.querySelector('input[type="range"]')?.getAttribute("aria-label")).toBe("Pose lock strength");
    expect(field?.querySelector("p.field-hint")?.textContent).toBe("Hint outside label");
    expect(field?.querySelector("label p.field-hint")).toBeNull();
    expect(container.querySelector(".after-note")?.textContent).toBe("After");

    const labeledRange = container.querySelector("#labeled-range");
    const rangeLabel = container.querySelector('label[for="labeled-range"]');
    expect(rangeLabel?.textContent).toBe("Strength");
    expect(rangeLabel?.querySelector("p.field-hint")).toBeNull();
    expect(labeledRange?.getAttribute("aria-label")).toBeNull();

    const radios = [...container.querySelectorAll('input[type="radio"]')];
    expect(radios).toHaveLength(2);
    expect(radios[0].closest("label")?.getAttribute("title")).toBeNull();
    expect(radios[1].closest("label")?.getAttribute("title")).toBe("Tip A");
  });
});
