import { describe, expect, it } from "vitest";
import { missingSelectedTrainingBase, missingTrainingBase, trainingBaseState, trainingBaseTier } from "./trainingBase.js";

// A /models-shaped base with per-variant install states (sc-8508). `installState` is the string the
// catalog emits per tier ("installed" / "missing").
function base(variants, installState = "installed") {
  return { installState, variants };
}
const v = (variant, installState) => ({ variant, installState });

describe("trainingBaseTier", () => {
  it("prefers a dedicated `training` variant over the bf16 inference tier", () => {
    // A model can ship q4/q8/bf16 MLX inference tiers AND a separate flat-diffusers training base.
    const model = base([v("q4", "installed"), v("q8", "missing"), v("bf16", "missing"), v("training", "missing")]);
    expect(trainingBaseTier(model)).toBe("training");
  });

  it("falls back to the dense bf16 tier when there is no training variant (Krea 2 Raw, epic 9992)", () => {
    const krea = base([v("q4", "installed"), v("q8", "installed"), v("bf16", "missing")]);
    expect(trainingBaseTier(krea)).toBe("bf16");
  });

  it("uses each LTX generation's packed q4 QLoRA tier via served family metadata (no model-id literals)", () => {
    for (const generation of ["2.3", "2.5"]) {
      const ltx = {
        ...base([v("q4", "installed"), v("q8", "missing"), v("bf16", "missing")]),
        id: `custom_ltx_${generation}`,
        family: "ltx-video",
        loraCompatibility: { generation },
      };
      expect(trainingBaseTier(ltx)).toBe("q4");
      expect(trainingBaseState(ltx)).toBe("installed");
    }
    // Id alone without `family: "ltx-video"` falls back to the standard bf16 rule.
    expect(
      trainingBaseTier({
        ...base([v("q4", "installed"), v("bf16", "missing")]),
        id: "ltx_2_3",
      }),
    ).toBe("bf16");
  });

  it("returns undefined for a non-matrix base (z-image / sdxl — trains on its default tier)", () => {
    expect(trainingBaseTier(base(undefined))).toBe(undefined);
    expect(trainingBaseTier(base([]))).toBe(undefined);
    expect(trainingBaseTier(base([v("q4", "installed"), v("q8", "missing")]))).toBe(undefined);
    expect(trainingBaseTier(undefined)).toBe(undefined);
  });
});

describe("trainingBaseState", () => {
  it("reports the TRAINING variant's own state — generation q4-installed but training-missing reads missing (the sc-8966 bug)", () => {
    const model = base(
      [v("q4", "installed"), v("q8", "missing"), v("bf16", "missing"), v("training", "missing")],
      // Top-level installState is "installed" (reflects the default q4 tier) — the OLD gate read this and
      // wrongly said "ready". The fix reads the training variant instead.
      "installed",
    );
    expect(trainingBaseState(model)).toBe("missing");
  });

  it("reports installed once the training base itself is present", () => {
    const model = base([v("q4", "installed"), v("training", "installed")], "installed");
    expect(trainingBaseState(model)).toBe("installed");
  });

  it("reports the bf16 tier's state for a training-variant-less matrix base (Krea)", () => {
    expect(trainingBaseState(base([v("q4", "installed"), v("bf16", "missing")]))).toBe("missing");
    expect(trainingBaseState(base([v("q4", "installed"), v("bf16", "installed")]))).toBe("installed");
  });

  it("falls back to the top-level installState for a non-matrix base", () => {
    expect(trainingBaseState(base([v("q4", "installed")], "installed"))).toBe("installed");
    expect(trainingBaseState(base(undefined, "missing"))).toBe("missing");
  });

  it("treats a training tier declared but absent from variants as missing (never a false ready)", () => {
    // Defensive: trainingBaseTier says "training" but no matching entry carries a state.
    const weird = { installState: "installed", variants: [{ variant: "training" }] };
    expect(trainingBaseState(weird)).toBe("missing");
  });
});

describe("missingTrainingBase", () => {
  const target = { id: "krea_lora" };
  it("uses the server's actual training admission verdict over a generation install state", () => {
    const model = { id: "krea", name: "Krea", ...base([v("q4", "installed"), v("bf16", "installed")]),
      trainingBaseStatuses: { [target.id]: { state: "tierMissing" } } };
    expect(missingTrainingBase(model, target)).toMatchObject({ tier: "bf16", message: expect.stringContaining("installed for generation") });
    model.trainingBaseStatuses[target.id].state = "ready";
    expect(missingTrainingBase(model, target)).toBeNull();
  });
  it("distinguishes an uninstalled base and respects a selectable training tier", () => {
    const model = { id: "krea", name: "Krea", ...base([v("q4", "missing"), v("bf16", "missing")], "missing") };
    expect(missingTrainingBase(model, target).message).toBe("Install Krea (bf16 tier) before starting training.");
    const h3Target = { id: "h3", limits: { baseTiers: ["auto", "bf16", "q8", "q4"] } };
    model.variants[0].installState = "installed";
    expect(missingTrainingBase(model, h3Target, "auto")).toBeNull();
    expect(missingTrainingBase(model, h3Target, "bf16").tier).toBe("bf16");
  });
});


it("uses Iris depth parent admission even when the depth export is missing", () => {
  const target = { id: "iris_3b_depth", kernel: "iris_train", baseModel: "iris_3b_depth" };
  const generation = { id: "iris_3b", name: "Iris 3B", installState: "installed" };
  const depth = { id: target.id, name: "Iris 3B Depth", installState: "missing",
    trainingBaseStatuses: { [target.id]: { depthParent: { state: "ready" } } } };
  expect(missingSelectedTrainingBase([generation, depth], target, { depthInit: "parent" })).toBeNull();
  expect(missingSelectedTrainingBase([generation, depth], target, { depthInit: "export" })).toMatchObject({ model: { id: target.id } });
  depth.trainingBaseStatuses[target.id].depthParent = { state: "coRequisiteMissing", detail: "The generation backbone is missing." };
  expect(missingSelectedTrainingBase([generation, depth], target, { depthInit: "parent" })).toMatchObject({ model: { id: "iris_3b" }, message: "The generation backbone is missing." });
});
