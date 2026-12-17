import { describe, expect, it } from "vitest";
import {
  nagCapabilityForModel,
  nagDefaults,
  nagFromRecipe,
  nagGuidanceOff,
  resolveNag,
} from "./nagControls.js";

const cfg = { defaultGuidance: 4, cfgOffGuidance: 1 };
const embedded = { defaultGuidance: 1, cfgOffGuidance: 1, guidance: "embedded" };
const active = { ...nagDefaults(), enabled: true, negativePrompt: "watermark" };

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
