import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { imageStrictControlAdvanced } from "./imageJobAdvanced.js";
import {
  CHECKPOINT_VARIANT_FIELDS,
  NAG_BLOCKING_CONDITIONING,
  nagBlockingConditioning,
  nagCapabilityForModel,
  nagDefaults,
  nagFromRecipe,
  nagGuidanceOff,
  nagVariantForModel,
  resolveNag,
} from "./nagControls.js";
import {
  declaresNagVariantField,
  nagVariantBlock,
  nagVariantSelection,
  nagVariantUnavailableReason,
} from "./nagVariants.js";

const cfg = { defaultGuidance: 4, cfgOffGuidance: 1 };
const embedded = { defaultGuidance: 1, cfgOffGuidance: 1, guidance: "embedded" };
const active = { ...nagDefaults(), enabled: true, negativePrompt: "watermark" };

// The table the server rule (crates/sceneworks-options/tests/nag_route_cases.rs) is checked against.
const ROUTES = JSON.parse(readFileSync(
  resolve(dirname(fileURLToPath(import.meta.url)), "../../../crates/sceneworks-options/tests/fixtures/nag_route_cases.json"),
  "utf8",
));

describe("image NAG route table shared with the server (SW-7523)", () => {
  it.each(ROUTES.cases.map((row) => [row.name, row]))("%s", (_name, row) => {
    expect(nagBlockingConditioning(row.payload.advanced)).toBe(row.blockedBy);
  });

  it("covers every blocking carrier", () => {
    for (const carrier of NAG_BLOCKING_CONDITIONING) {
      expect(ROUTES.cases.some((row) => row.blockedBy === `advanced.${carrier}`)).toBe(true);
    }
  });

  it("gates on exactly the strict-control carriers the studio request emits", () => {
    const pose = [{ id: "pose_1" }];
    const studio = (state) => ({
      posePayload: [], controlActive: false, activeControlMode: null,
      controlPassthroughId: null, controlOverlayId: null, ...state,
    });
    for (const [state, blockedBy] of [
      [{}, null],
      [{ posePayload: pose }, "advanced.poses"],
      // The pose panel open with nothing selected emits only controlScale: not strict control.
      [{ controlActive: true, activeControlMode: "pose" }, null],
      [{ controlActive: true, activeControlMode: "canny" }, "advanced.controlMode"],
      [{ controlPassthroughId: "map" }, "advanced.controlImage"],
      [{ controlActive: true, activeControlMode: "pose", controlOverlayId: "overlay" }, "advanced.controlWeights"],
      // An overlay picked while the panel is closed is not sent, so it does not block NAG.
      [{ controlOverlayId: "overlay" }, null],
    ]) {
      // `buildImageJobAdvanced` emits these same carriers (pinned in imageJobAdvanced.test.js).
      expect(nagBlockingConditioning(imageStrictControlAdvanced(studio(state)))).toBe(blockedBy);
    }
  });

  it("names the blocking carrier when strict control is why NAG cannot run", () => {
    expect(resolveNag({ options: active, capability: cfg, supported: false, blockedBy: "advanced.poses", cfgOff: true }).error)
      .toBe("NAG cannot run with strict control conditioning (advanced.poses). Turn NAG off or remove the pose/control input.");
  });
});

describe("shared NAG controls (SW-7523)", () => {
  it("reads the capability only from the declared object", () => {
    expect(nagCapabilityForModel({ id: "krea_2_raw" })).toBeNull();
    expect(nagCapabilityForModel({ nag: { defaultGuidance: 4 } })).toBeNull();
    expect(nagCapabilityForModel({ id: "anything", nag: cfg })).toBe(cfg);
  });

  it("reads a video model's capability from its mode, the one the server validates", () => {
    const i2v = { defaultGuidance: 3.5, cfgOffGuidance: 1 };
    const video = { nag: cfg, nagModes: { text_to_video: cfg, image_to_video: i2v } };
    expect(nagCapabilityForModel(video, "image_to_video")).toBe(i2v);
    expect(nagCapabilityForModel(video, "text_to_video")).toBe(cfg);
    // A mode the model does not declare NAG on offers none, despite the representative `nag`.
    expect(nagCapabilityForModel(video, "extend_clip")).toBeNull();
    // Without a mode (image surfaces, help gates) the representative capability answers.
    expect(nagCapabilityForModel(video)).toBe(cfg);
  });

  it("reads a model's capability from the selected checkpoint variant's declared facts", () => {
    // The default variant declares NAG (mirrored at the top level); the other declares none.
    const declared = { nag: cfg, nagModes: { text_to_video: cfg } };
    const model = {
      ...declared,
      nagVariants: { field: "transformerVariant", default: "guided", variants: { guided: declared, plain: {} } },
    };
    expect(CHECKPOINT_VARIANT_FIELDS).toContain(model.nagVariants.field);
    for (const selected of [undefined, {}, { transformerVariant: null }, { transformerVariant: "guided" }]) {
      expect(nagCapabilityForModel(model, "text_to_video", selected)).toBe(cfg);
      expect(nagVariantBlock(model, selected)).toBeNull();
    }
    // The variant declaring no NAG offers none, whatever the top level says, and is named as why.
    const plain = { transformerVariant: "plain" };
    expect(nagVariantForModel(model, plain)).toEqual({ field: "transformerVariant", value: "plain", facts: {} });
    expect(nagCapabilityForModel(model, "text_to_video", plain)).toBeNull();
    expect(nagCapabilityForModel(model, undefined, plain)).toBeNull();
    const blocked = nagVariantBlock(model, plain);
    expect(blocked).toMatchObject({ value: "plain" });
    expect(nagVariantUnavailableReason(blocked)).toBe("NAG is not available with the selected checkpoint variant (plain).");
    expect(nagVariantUnavailableReason(null)).toBeNull();
    expect(resolveNag({ options: active, capability: null, supported: true, blockedVariant: blocked, cfgOff: true }).error)
      .toBe("NAG is not available with the selected checkpoint variant (plain). Turn NAG off or select a variant that supports it.");
    // An undeclared value offers none either; NAG off is never blocked.
    expect(nagVariantBlock(model, { transformerVariant: "other" })).toMatchObject({ value: "other", facts: null });
    expect(resolveNag({ options: { ...active, phi: "0" }, capability: null, supported: true, blockedVariant: blocked, cfgOff: true }).error)
      .toBeNull();
    // A model without variants ignores the selection; an unregistered selecting option selects nothing.
    expect(nagVariantForModel(declared, plain)).toBeNull();
    expect(nagCapabilityForModel(declared, "text_to_video", plain)).toBe(cfg);
    const unreadable = { ...declared, nagVariants: { ...model.nagVariants, field: "decoder" } };
    expect(nagVariantForModel(unreadable, plain)).toBeNull();
    // ...and a declaration the client cannot read offers nothing, as the server refuses it.
    expect(nagCapabilityForModel(unreadable, "text_to_video")).toBeNull();
  });

  it("selects the variant from the options the outgoing request carries, not a model family", () => {
    const declared = { nag: cfg, nagModes: { text_to_video: cfg } };
    const model = {
      ...declared,
      nagVariants: { field: "transformerVariant", default: "guided", variants: { guided: declared, plain: {} } },
    };
    expect(declaresNagVariantField(model, "transformerVariant")).toBe(true);
    expect(declaresNagVariantField(model, "vaeDecoder")).toBe(false);
    expect(declaresNagVariantField(declared, "transformerVariant")).toBe(false);
    // The declared field's value as sent; an omitted option is the server's declared default.
    expect(nagVariantSelection(model, { transformerVariant: "plain", vaeDecoder: "x" })).toEqual({ transformerVariant: "plain" });
    expect(nagVariantSelection(model, {})).toEqual({ transformerVariant: null });
    expect(nagCapabilityForModel(model, "text_to_video", nagVariantSelection(model, {}))).toBe(cfg);
    expect(nagVariantBlock(model, nagVariantSelection(model, { transformerVariant: "plain" })))
      .toMatchObject({ value: "plain" });
    // A model without (readable) variants selects nothing, whatever the request carries.
    expect(nagVariantSelection(declared, { transformerVariant: "plain" })).toEqual({});
    const unreadable = { ...declared, nagVariants: { ...model.nagVariants, field: "decoder" } };
    expect(nagVariantSelection(unreadable, { decoder: "plain" })).toEqual({});
    expect(declaresNagVariantField(unreadable, "decoder")).toBe(false);
  });

  it("mirrors the engine's CFG-off test, including embedded guidance", () => {
    expect(nagGuidanceOff(null, "1")).toBe(false);
    expect(nagGuidanceOff(cfg, "")).toBe(false);
    expect(nagGuidanceOff(cfg, "1")).toBe(true);
    expect(nagGuidanceOff(cfg, 4)).toBe(false);
    // A regime whose sampler defaults CFG off (Lightning, an accelerator LoRA) supplies the default.
    expect(nagGuidanceOff(cfg, "", cfg.cfgOffGuidance)).toBe(true);
    expect(nagGuidanceOff(cfg, "3", cfg.cfgOffGuidance)).toBe(false);
    // An embedded guidance number is a network input, not CFG: only the route default decides.
    expect(nagGuidanceOff(embedded, "3.5")).toBe(true);
    expect(nagGuidanceOff({ ...embedded, defaultGuidance: 4 }, "1")).toBe(false);
  });


  it("resolves the wire block from the declared capability", () => {
    expect(resolveNag({ options: active, capability: cfg, supported: true, cfgOff: true })).toEqual({
      block: { negativePrompt: "watermark", phi: 4, tau: 2.5, alpha: 0.25 },
      preset: { negativePrompt: "watermark", phi: 4, tau: 2.5, alpha: 0.25 },
      error: null,
    });
    expect(resolveNag({ options: active, capability: null, supported: true, cfgOff: true }).error).toMatch(/unavailable/);
    expect(resolveNag({ options: active, capability: cfg, supported: true, cfgOff: false }).error)
      .toBe("NAG requires CFG off. Set all active guidance values to 1 or turn NAG off.");
    expect(resolveNag({ options: { ...active, alpha: "0" }, capability: null, supported: true, cfgOff: false }))
      .toEqual({ block: null, preset: null, error: null });
  });

  it("restores recorded wire values as the control's draft", () => {
    expect(nagFromRecipe(undefined)).toEqual(nagDefaults());
    expect(nagFromRecipe({ negativePrompt: "blur", phi: 6.25, tau: Math.fround(0.01), alpha: 0.125 })).toEqual({
      enabled: true,
      negativePrompt: "blur",
      phi: "6.25",
      tau: "0.01",
      alpha: "0.125",
    });
  });
});
