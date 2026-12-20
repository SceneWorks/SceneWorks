import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import JSON5 from "json5";
import { describe, expect, it } from "vitest";
import {
  DEFAULT_GENERATION_QUALITY,
  GENERATION_QUALITY_TIERS,
  allPossibleTiers,
  defaultTierSelection,
  effectiveTierLabel,
  installedTiers,
  isBelowFloor,
  tierPickerOptions,
  isConvRotTier,
  isNvfp4Tier,
  isW4a8Tier,
  isSelectableTier,
  modelQualityFloor,
  nativeTierEligibility,
  shouldShowTierPicker,
  tierLabel,
  quantizeTier,
  tierQuantize,
  INT8_CONVROT_TIER,
  NVFP4_TIER,
  W4A8_TIER,
  endpointEstimate,
  memoryLane,
  suggestTier,
  tierFits,
} from "./quantTier.js";
import candidate from "./testUtils/catalogBaseline/candidate-catalog.json";
import { needsLabel } from "./simple/SimpleModelManager.jsx";
import { projectBuiltinMemoryEvidence } from "../../../scripts/lib/builtin-memory-evidence.mjs";

it.each(["Scaled FP8 (E4M3)", "INT8-ConvRot", "NVFP4"])("does not offer conversion tiers for %s", (label) => {
  const model = { runtimeQuantTiers: ["q4", "q8", "bf16"], sourcePrecision: { label } };
  expect(installedTiers(model)).toEqual([]);
  expect(tierPickerOptions(model)).toEqual([]);
  expect(defaultTierSelection(model, "q4", { defaultQuality: "bf16", autoTier: "q8" })).toBeNull();
  expect(shouldShowTierPicker(model)).toBe(false);
  const builtin = { hasVariantMatrix: true, variants: [
    { variant: "q4", installState: "installed" }, { variant: "q8", installState: "installed" },
  ] };
  expect(shouldShowTierPicker(builtin)).toBe(true);
  expect(defaultTierSelection(builtin, "q4", { defaultQuality: "bf16" })).toBe("q4");
});

it.each(["BF16", "FP16", "FP32"])("explains creating and reusing saved quants from %s", (sourceLabel) => {
  const model = {
    runtimeQuantTiers: ["q4", "q8", "bf16"],
    sourceConversion: { sourceLabel, targetTiers: ["q4", "q8"], persistence: "resolved_artifact_cache" },
  };
  const options = tierPickerOptions(model);
  for (const tier of ["q4", "q8"]) {
    const option = options.find((item) => item.tier === tier);
    expect(option.disabled).toBe(false);
    expect(option.label).toContain("quantize & save");
    expect(option.conversionHint).toMatch(/First use quantizes and saves/);
    expect(option.conversionHint).toMatch(/Later generations reuse/);
  }
  expect(options.find((item) => item.tier === "bf16")).toEqual({ tier: "bf16", label: `${sourceLabel} (source)`, disabled: false });
  expect(shouldShowTierPicker(model)).toBe(true);
});

// The shipped catalog projects product facts from the manifest and memory facts from the evidence
// store. Use that same projection for the catalog-shaped fixtures below.
const MANIFEST_PATH = resolve(
  dirname(fileURLToPath(import.meta.url)),
  "../../../config/manifests/builtin.models.jsonc",
);
const EVIDENCE_PATH = resolve(
  dirname(fileURLToPath(import.meta.url)),
  "../../../config/manifests/registry/evidence.json",
);
const manifestById = new Map(
  projectBuiltinMemoryEvidence(
    JSON5.parse(readFileSync(MANIFEST_PATH, "utf8")),
    JSON.parse(readFileSync(EVIDENCE_PATH, "utf8")),
  ).models.map((model) => [model.id, model]),
);

// The native catalog fixture (`dump-ui-catalog`) carries the API-served memory guidance.
const candidateModels = candidate.models;
const candidateById = new Map(candidateModels.map((model) => [model.id, model]));

// Build a /models-shaped model with a variant matrix. `installed` is the set of tier keys whose
// files are present (installState "installed"); every other declared tier reports "missing".
function matrixModel({ tiers = ["q4", "q8", "bf16"], installed = [], defaultTier = "q4" } = {}) {
  return {
    id: "z_image_turbo",
    hasVariantMatrix: true,
    variants: tiers.map((tier) => ({
      variant: tier,
      default: tier === defaultTier,
      installState: installed.includes(tier) ? "installed" : "missing",
    })),
  };
}

describe("quantTier mapping", () => {
  it("maps known tiers to mlxQuantize values (bf16→0, q8→8, q4→4)", () => {
    expect(tierQuantize("bf16")).toBe(0);
    expect(tierQuantize("q8")).toBe(8);
    expect(tierQuantize("q4")).toBe(4);
  });

  it("returns null for the 'default' pseudo-variant and unknown keys", () => {
    expect(tierQuantize("default")).toBe(null);
    expect(tierQuantize("q2")).toBe(null);
    expect(tierQuantize(undefined)).toBe(null);
  });

  it("maps an mlxQuantize value back to its tier, round-tripping tierQuantize", () => {
    for (const tier of ["bf16", "q8", "q4"]) {
      expect(quantizeTier(tierQuantize(tier))).toBe(tier);
    }
    // bf16 is 0 — the falsy value a truthiness check would drop.
    expect(quantizeTier(0)).toBe("bf16");
  });

  it("returns null when no tier produced the value", () => {
    expect(quantizeTier(2)).toBe(null);
    expect(quantizeTier(undefined)).toBe(null);
    expect(quantizeTier(null)).toBe(null);
    // A recipe that never recorded a tier must not resolve to one.
    expect(quantizeTier("q4")).toBe(null);
  });

  it("labels known tiers and falls back to the raw key", () => {
    expect(tierLabel("bf16")).toBe("Full precision (bf16)");
    expect(tierLabel("q8")).toBe("Q8 (balanced)");
    expect(tierLabel("q4")).toBe("Q4 (smallest)");
    expect(tierLabel(INT8_CONVROT_TIER)).toBe("INT8-ConvRot (candle, sm_89+)");
    expect(tierLabel("mystery")).toBe("mystery");
  });
});

describe("INT8-ConvRot tier (sc-9300)", () => {
  it("is a selectable tier but has no mlxQuantize value", () => {
    expect(isConvRotTier(INT8_CONVROT_TIER)).toBe(true);
    expect(isConvRotTier("q4")).toBe(false);
    expect(isSelectableTier(INT8_CONVROT_TIER)).toBe(true);
    // It rides a distinct advanced.convRot signal, not mlxQuantize — so tierQuantize is null.
    expect(tierQuantize(INT8_CONVROT_TIER)).toBe(null);
  });

  it("is offered only when convRotEligible (candle + sm_89 worker present)", () => {
    const model = matrixModel({
      tiers: ["q4", INT8_CONVROT_TIER, "bf16"],
      installed: ["q4", INT8_CONVROT_TIER, "bf16"],
    });
    // Eligible host (default): the tier appears, ordered between q4 and bf16.
    expect(installedTiers(model)).toEqual(["q4", INT8_CONVROT_TIER, "bf16"]);
    // Ineligible host (macOS/MLX or pre-Ada NVIDIA — no int8_convrot worker): the tier is hidden.
    expect(installedTiers(model, { convRotEligible: false })).toEqual(["q4", "bf16"]);
  });

  it("is never seeded as the default selection on an ineligible host", () => {
    const model = matrixModel({
      tiers: [INT8_CONVROT_TIER, "bf16"],
      installed: [INT8_CONVROT_TIER, "bf16"],
      defaultTier: INT8_CONVROT_TIER,
    });
    // Eligible: the declared default (convrot) is picked.
    expect(defaultTierSelection(model, null)).toBe(INT8_CONVROT_TIER);
    // Ineligible: convrot is filtered out, so the remaining installed tier (bf16) is picked.
    expect(defaultTierSelection(model, null, { convRotEligible: false })).toBe("bf16");
  });

  it("does not count a hidden convrot tier toward the picker's >1 threshold", () => {
    const model = matrixModel({
      tiers: ["bf16", INT8_CONVROT_TIER],
      installed: ["bf16", INT8_CONVROT_TIER],
    });
    expect(shouldShowTierPicker(model)).toBe(true);
    // On an ineligible host only bf16 remains → single tier → no picker.
    expect(shouldShowTierPicker(model, { convRotEligible: false })).toBe(false);
  });
});

describe("W4A8 tier (SW-6135)", () => {
  const worker = (capabilities, status = "online") => ({ capabilities, status });
  const krea = () => ({
    id: "krea_2_turbo",
    family: "krea_2",
    type: "image",
    hasVariantMatrix: true,
    variants: [
      { variant: "q4", installState: "installed" },
      { variant: W4A8_TIER, installState: "installed" },
      { variant: "q8", installState: "installed" },
      { variant: "bf16", installState: "installed" },
    ],
  });

  it("is a selectable non-bits tier with its own label", () => {
    expect(isW4a8Tier(W4A8_TIER)).toBe(true);
    expect(isW4a8Tier("q4")).toBe(false);
    expect(isSelectableTier(W4A8_TIER)).toBe(true);
    // Rides advanced.quantTier: an mlxQuantize of 4 would select the int4-affine q4 tier.
    expect(tierQuantize(W4A8_TIER)).toBe(null);
    expect(tierLabel(W4A8_TIER)).toBe("W4A8 (candle, sm_80+)");
  });

  it("is offered only when a live worker advertises the w4a8 capability", () => {
    const model = krea();
    // A caller that forwards no capabilities hides it (the flag defaults false, like FP8R).
    expect(installedTiers(model)).toEqual(["q4", "q8", "bf16"]);
    for (const workers of [[], [worker(["candle", "int8_convrot", "nvfp4"])], [worker(["w4a8"], "offline")]]) {
      expect(installedTiers(model, nativeTierEligibility(model, workers))).toEqual(["q4", "q8", "bf16"]);
    }
    const caps = nativeTierEligibility(model, [worker(["candle", "w4a8"])]);
    expect(caps.w4a8Eligible).toBe(true);
    // Ordered between NVFP4 and INT8-ConvRot: q4 < w4a8 < q8 < bf16.
    expect(installedTiers(model, caps)).toEqual(["q4", W4A8_TIER, "q8", "bf16"]);
    expect(allPossibleTiers(model, caps)).toEqual(["q4", W4A8_TIER, "q8", "bf16"]);
  });

  it("is never seeded as the default on an ineligible host", () => {
    const model = { ...krea(), defaultTier: W4A8_TIER };
    expect(defaultTierSelection(model, W4A8_TIER)).not.toBe(W4A8_TIER);
    expect(defaultTierSelection(model, W4A8_TIER, { w4a8Eligible: true })).toBe(W4A8_TIER);
  });
});

describe("NVFP4 tier (sc-11042, epic 11037)", () => {
  it("is a selectable tier but has no mlxQuantize value", () => {
    expect(isNvfp4Tier(NVFP4_TIER)).toBe(true);
    expect(isNvfp4Tier("q4")).toBe(false);
    expect(isSelectableTier(NVFP4_TIER)).toBe(true);
    // It rides a distinct advanced.quantTier signal, not mlxQuantize — so tierQuantize is null.
    // Critically NOT 4: `mlxQuantize: 4` names the int4-affine q4 tier, so sending it for NVFP4 would
    // alias one creative choice onto another (epic 11037 SC#5).
    expect(tierQuantize(NVFP4_TIER)).toBe(null);
    expect(tierLabel(NVFP4_TIER)).toBe("NVFP4 (candle, Blackwell sm_120+)");
  });

  it("is offered only when nvfp4Eligible (candle + sm_120 Blackwell worker present)", () => {
    const model = matrixModel({
      tiers: ["q4", NVFP4_TIER, "bf16"],
      installed: ["q4", NVFP4_TIER, "bf16"],
    });
    // Eligible host (default): the tier appears, ordered just above q4.
    expect(installedTiers(model)).toEqual(["q4", NVFP4_TIER, "bf16"]);
    // Ineligible host (macOS/MLX or pre-Blackwell NVIDIA — no nvfp4 worker): the tier is hidden even
    // though its files are installed.
    expect(installedTiers(model, { nvfp4Eligible: false })).toEqual(["q4", "bf16"]);
  });

  it("gates independently of the convrot tier", () => {
    const model = matrixModel({
      tiers: ["q4", NVFP4_TIER, INT8_CONVROT_TIER],
      installed: ["q4", NVFP4_TIER, INT8_CONVROT_TIER],
    });
    // An sm_89 Ada host clears ConvRot but NOT NVFP4 — the real hardware split this gate exists for.
    expect(installedTiers(model, { nvfp4Eligible: false })).toEqual(["q4", INT8_CONVROT_TIER]);
    // Both hidden (macOS/MLX).
    expect(installedTiers(model, { convRotEligible: false, nvfp4Eligible: false })).toEqual(["q4"]);
    // Both offered (an sm_120 candle host).
    expect(installedTiers(model)).toEqual(["q4", NVFP4_TIER, INT8_CONVROT_TIER]);
  });

  it("does not count a hidden nvfp4 tier toward the picker's >1 threshold", () => {
    const model = matrixModel({
      tiers: ["bf16", NVFP4_TIER],
      installed: ["bf16", NVFP4_TIER],
    });
    expect(shouldShowTierPicker(model)).toBe(true);
    // On an ineligible host only bf16 remains → single tier → no picker.
    expect(shouldShowTierPicker(model, { nvfp4Eligible: false })).toBe(false);
  });

  // epic 11037 SC#5 at the UI layer: NVFP4 is an explicit choice, never a default anyone lands on.
  it("is never the app-wide default quality vocabulary", () => {
    expect(GENERATION_QUALITY_TIERS).not.toContain(NVFP4_TIER);
    // …so even asking for it as the global default falls back to the q8 base rather than selecting it.
    const model = matrixModel({
      tiers: ["q4", NVFP4_TIER, "q8"],
      installed: ["q4", NVFP4_TIER, "q8"],
      defaultTier: null,
    });
    expect(defaultTierSelection(model, null, { defaultQuality: NVFP4_TIER })).toBe("q8");
  });

  it("is never seeded as the default over an installed q4/q8 (SC#5: no auto-swap of q4)", () => {
    const model = matrixModel({
      tiers: ["q4", NVFP4_TIER, "q8"],
      installed: ["q4", NVFP4_TIER, "q8"],
      defaultTier: null,
    });
    // On a fully NVFP4-eligible Blackwell host with the tier installed, the default is still q8 — the
    // presence of FP4 hardware never re-points an existing tier's default.
    expect(defaultTierSelection(model, null)).toBe("q8");
    // A q4 sticky stays q4 — it is NOT silently upgraded to NVFP4 on Blackwell (the Option B this
    // story rejected). This is the web-side twin of the worker's SC#5 regression guard.
    expect(defaultTierSelection(model, "q4")).toBe("q4");
    // NVFP4 is reachable as a sticky — i.e. only because the user explicitly picked it before.
    expect(defaultTierSelection(model, NVFP4_TIER)).toBe(NVFP4_TIER);
  });

  it("never participates in a quality-floor comparison", () => {
    // NVFP4 is a distinct numeric regime, not a rung on the bf16/q8/q4 ladder — ranking it against a
    // floor would be a category error, so it is never flagged as "below floor".
    expect(isBelowFloor(NVFP4_TIER, { minQualityTier: "q8" })).toBe(false);
    expect(isBelowFloor(NVFP4_TIER, { minQualityTier: "bf16" })).toBe(false);
  });
});

describe("installedTiers", () => {
  it("returns only installed quant tiers, in smallest→largest order", () => {
    const model = matrixModel({ installed: ["bf16", "q4"] });
    expect(installedTiers(model)).toEqual(["q4", "bf16"]);
  });

  it("returns [] for a model with no variant matrix", () => {
    expect(installedTiers({ id: "test_non_matrix", hasVariantMatrix: false, variants: [] })).toEqual([]);
    expect(installedTiers({ id: "x" })).toEqual([]);
    expect(installedTiers(undefined)).toEqual([]);
  });

  it("excludes the single-variant 'default' pseudo-tier", () => {
    const single = {
      id: "single",
      hasVariantMatrix: false,
      variants: [{ variant: "default", installState: "installed", default: true }],
    };
    expect(installedTiers(single)).toEqual([]);
  });

  it("excludes tiers that are declared but not installed", () => {
    const model = matrixModel({ installed: ["q4"] });
    expect(installedTiers(model)).toEqual(["q4"]);
  });
});

describe("shouldShowTierPicker", () => {
  it("shows the picker only when more than one tier is installed", () => {
    expect(shouldShowTierPicker(matrixModel({ installed: ["q4", "bf16"] }))).toBe(true);
    expect(shouldShowTierPicker(matrixModel({ installed: ["q4"] }))).toBe(false);
    expect(shouldShowTierPicker(matrixModel({ installed: [] }))).toBe(false);
    expect(shouldShowTierPicker({ id: "x", hasVariantMatrix: false })).toBe(false);
  });
});

describe("quantTier — video model reuse (sc-12165)", () => {
  const videoModel = (installed) => ({
    id: "tiered_video",
    type: "video",
    hasVariantMatrix: true,
    variants: ["q4", "q8", "bf16"].map((variant) => ({
      variant,
      installState: installed.includes(variant) ? "installed" : "missing",
    })),
  });

  it("derives installed MLX video tiers through the model-agnostic helpers", () => {
    const model = videoModel(["q4", "q8"]);
    expect(installedTiers(model)).toEqual(["q4", "q8"]);
    expect(shouldShowTierPicker(model)).toBe(true);
    expect(defaultTierSelection(model, null, { defaultQuality: "q4" })).toBe("q4");
  });
});

describe("defaultTierSelection", () => {
  it("prefers the last-used tier when it is still installed", () => {
    const model = matrixModel({ installed: ["q4", "q8", "bf16"] });
    expect(defaultTierSelection(model, "q8")).toBe("q8");
    expect(defaultTierSelection(model, "bf16")).toBe("bf16");
  });

  it("ignores a last-used tier that is no longer installed", () => {
    const model = matrixModel({ installed: ["q4", "bf16"] });
    // q8 was last used but is now uninstalled → fall through to the declared default (q4).
    expect(defaultTierSelection(model, "q8")).toBe("q4");
  });

  it("falls back to the declared default tier when installed", () => {
    const model = matrixModel({ installed: ["q8", "bf16"], defaultTier: "q8" });
    expect(defaultTierSelection(model, null)).toBe("q8");
  });

  it("honors an installed declared default tier over the q8 base default", () => {
    const model = matrixModel({ installed: ["q4", "bf16"], defaultTier: "q4" });
    // Declared default q4 is installed → picked (the manifest's per-model default still wins).
    expect(defaultTierSelection(model, undefined)).toBe("q4");
  });

  it("does not implicitly select an NVFP4 download default for generation", () => {
    const model = matrixModel({ tiers: ["q4", "q8", "nvfp4"], installed: ["q4", "q8", "nvfp4"], defaultTier: "nvfp4" });
    expect(defaultTierSelection(model, null, { nvfp4Eligible: true })).toBe("q8");
    expect(defaultTierSelection(model, "nvfp4", { nvfp4Eligible: true })).toBe("nvfp4");
  });

  it("prefers q8 by default when installed and no declared default/last-used applies (sc-10726)", () => {
    // No declared default, no last-used → the app-wide q8 base default is seeded when q8 is installed.
    const model = matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "none" });
    expect(defaultTierSelection(model, undefined)).toBe("q8");
  });

  it("clamps the q8 base default to q4 when only q4 is installed (sc-10726)", () => {
    // Q8 base default falls back to q4 when q8 isn't on disk — never seeds a tier that isn't installed.
    const model = matrixModel({ tiers: ["q4", "q8", "bf16"], installed: ["q4"], defaultTier: "none" });
    expect(defaultTierSelection(model, undefined)).toBe("q4");
  });

  it("falls back to the first installed tier when neither a declared default, q8, nor q4 is present", () => {
    const model = matrixModel({ tiers: ["bf16"], installed: ["bf16"], defaultTier: "none" });
    expect(defaultTierSelection(model, undefined)).toBe("bf16");
  });

  it("returns null when nothing is installed", () => {
    expect(defaultTierSelection(matrixModel({ installed: [] }), null)).toBe(null);
    expect(defaultTierSelection({ id: "x", hasVariantMatrix: false }, null)).toBe(null);
  });
});

// Global "default generation quality" setting (epic 10721 / sc-10728): the app-wide base default is
// no longer hardcoded q8 — the caller passes the user's persisted preference as options.defaultQuality
// (precedence rung 3: below the per-(screen,model) sticky, above clamp-to-installed). Absent/invalid
// falls back to q8 (the historical base + worker default), so every existing call site is unchanged.
describe("defaultTierSelection — global defaultQuality setting (sc-10728)", () => {
  it("exposes q8 as the app-wide default and bf16|q8|q4 as the setting's vocabulary", () => {
    expect(DEFAULT_GENERATION_QUALITY).toBe("q8");
    expect(GENERATION_QUALITY_TIERS).toEqual(["bf16", "q8", "q4"]);
  });

  it("defaults the base to q8 when no defaultQuality is supplied", () => {
    const model = matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "none" });
    // No options / empty options → the q8 base default (unchanged legacy behavior).
    expect(defaultTierSelection(model, null)).toBe("q8");
    expect(defaultTierSelection(model, null, {})).toBe("q8");
  });

  it("uses the supplied global setting as the base default for a no-sticky model", () => {
    const model = matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "none" });
    expect(defaultTierSelection(model, null, { defaultQuality: "bf16" })).toBe("bf16");
    expect(defaultTierSelection(model, null, { defaultQuality: "q4" })).toBe("q4");
    expect(defaultTierSelection(model, null, { defaultQuality: "q8" })).toBe("q8");
  });

  it("applies the global setting to convert-at-install (mlxTiers) models too", () => {
    const model = convertModel({ mlxTiers: ["q4", "q8", "bf16"] });
    expect(defaultTierSelection(model, null, { defaultQuality: "bf16" })).toBe("bf16");
    expect(defaultTierSelection(model, null, { defaultQuality: "q4" })).toBe("q4");
  });

  it("lets a per-(screen,model) sticky (lastUsed) still beat the global setting", () => {
    const model = matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "none" });
    // Global setting says bf16, but the user has a sticky q4 for this model → sticky wins (rung 2).
    expect(defaultTierSelection(model, "q4", { defaultQuality: "bf16" })).toBe("q4");
  });

  it("clamps the global setting to installed (bf16 set, only q4 installed → q4)", () => {
    const model = matrixModel({ tiers: ["q4", "q8", "bf16"], installed: ["q4"], defaultTier: "none" });
    expect(defaultTierSelection(model, null, { defaultQuality: "bf16" })).toBe("q4");
  });

  it("falls up from an uninstalled global setting to the nearest clean installed tier", () => {
    // Global setting q4, but only q8 + bf16 are installed → clamp up to the clean q8, never null.
    const model = matrixModel({ tiers: ["q4", "q8", "bf16"], installed: ["q8", "bf16"], defaultTier: "none" });
    expect(defaultTierSelection(model, null, { defaultQuality: "q4" })).toBe("q8");
  });

  it("ignores an invalid global setting and uses the q8 base default", () => {
    const model = matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "none" });
    expect(defaultTierSelection(model, null, { defaultQuality: "int8-convrot" })).toBe("q8");
    expect(defaultTierSelection(model, null, { defaultQuality: "bogus" })).toBe("q8");
  });

  it("still honors a manifest-declared default over the global setting", () => {
    // The declared per-model default (rung above the base) is honored even when the global setting differs.
    const model = matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "q4" });
    expect(defaultTierSelection(model, null, { defaultQuality: "bf16" })).toBe("q4");
  });

  it("does not let the global setting override an ineligible convrot host filter", () => {
    // defaultQuality can only ever be bf16|q8|q4, so it never re-introduces a hidden convrot tier.
    const model = matrixModel({
      tiers: [INT8_CONVROT_TIER, "bf16"],
      installed: [INT8_CONVROT_TIER, "bf16"],
      defaultTier: "none",
    });
    expect(
      defaultTierSelection(model, null, { defaultQuality: "q4", convRotEligible: false }),
    ).toBe("bf16");
  });
});

// Convert-at-install models (sc-10730): tiers are convert OUTPUTS surfaced as `mlxTiers` (a plain array
// of installed tier keys), NOT the download variant-matrix. The Studio picker reads them so Anima et al.
// get a generation-time tier selector without touching the Models download panel (`hasVariantMatrix`).
function convertModel({ mlxTiers = ["bf16", "q8", "q4"] } = {}) {
  return { id: "anima_base", hasVariantMatrix: false, mlxTiers };
}

describe("quantTier — convert-at-install mlxTiers (sc-10730)", () => {
  it("installedTiers reads mlxTiers, smallest→largest", () => {
    expect(installedTiers(convertModel({ mlxTiers: ["q4", "bf16", "q8"] }))).toEqual([
      "q4",
      "q8",
      "bf16",
    ]);
  });

  it("shows the picker when >1 convert-output tier is present", () => {
    expect(shouldShowTierPicker(convertModel({ mlxTiers: ["bf16", "q8", "q4"] }))).toBe(true);
    expect(shouldShowTierPicker(convertModel({ mlxTiers: ["q8"] }))).toBe(false);
  });

  it("preselects q8 (not q4) so the picker never silently re-sends the washed q4", () => {
    expect(defaultTierSelection(convertModel(), null)).toBe("q8");
    // bf16 when q8 absent (clean-tier fallback), never q4 by default
    expect(defaultTierSelection(convertModel({ mlxTiers: ["bf16", "q4"] }), null)).toBe("bf16");
  });

  it("a last-used convert tier still wins over the q8 default", () => {
    expect(defaultTierSelection(convertModel(), "q4")).toBe("q4");
  });

  it("mlxTiers logic does not disturb download-matrix models (which now also default q8, sc-10726)", () => {
    // A bare non-matrix model with no mlxTiers still surfaces no tiers.
    expect(installedTiers({ id: "x", hasVariantMatrix: false })).toEqual([]);
    // Download-matrix models honor the same app-wide q8 base default (epic 10721 / sc-10726),
    // consistent with the worker resolvers — not the old q4-hard-default.
    expect(
      defaultTierSelection(
        matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "none" }),
        null,
      ),
    ).toBe("q8");
  });
});

describe("quantTier — provider-owned runtime tiers", () => {
  const imported = { id: "external_base_krea", runtimeQuantTiers: ["q8", "bf16", "q4"] };

  it("offers every provider-advertised runtime quant without download-state gating", () => {
    expect(installedTiers(imported)).toEqual(["q4", "q8", "bf16"]);
    expect(allPossibleTiers(imported)).toEqual(["q4", "q8", "bf16"]);
    expect(tierPickerOptions(imported)).toEqual([
      { tier: "q4", label: "Q4 (smallest)", disabled: false },
      { tier: "q8", label: "Q8 (balanced)", disabled: false },
      { tier: "bf16", label: "Full precision (bf16)", disabled: false },
    ]);
    expect(defaultTierSelection(imported, null)).toBe("q8");
  });
});

// Per-model quality floor (sc-10731, epic 10721): the backend surfaces the manifest `mlx.minQualityTier`
// as a top-level `minQualityTier`. `defaultTierSelection` clamps the DEFAULT (rungs 2–4) UP to it — a
// floored model (Anima base/aesthetic = q8) never lets a low global setting / fallback land the default
// on the washed q4 — while an EXPLICIT below-floor picker pick is honored + flagged (`isBelowFloor`).
function flooredConvertModel({ mlxTiers = ["q4", "q8", "bf16"], floor = "q8" } = {}) {
  return { id: "anima_base", hasVariantMatrix: false, mlxTiers, minQualityTier: floor };
}

describe("modelQualityFloor / isBelowFloor (sc-10731)", () => {
  it("reads a valid declared floor and ignores absent/invalid ones", () => {
    expect(modelQualityFloor({ minQualityTier: "q8" })).toBe("q8");
    expect(modelQualityFloor({ minQualityTier: "bf16" })).toBe("bf16");
    expect(modelQualityFloor({ minQualityTier: "q2" })).toBe(null);
    expect(modelQualityFloor({})).toBe(null);
    expect(modelQualityFloor(undefined)).toBe(null);
  });

  it("flags a tier below the floor, not one at/above it", () => {
    const model = { minQualityTier: "q8" };
    expect(isBelowFloor("q4", model)).toBe(true);
    expect(isBelowFloor("q8", model)).toBe(false);
    expect(isBelowFloor("bf16", model)).toBe(false);
    // No floor → nothing is ever below it.
    expect(isBelowFloor("q4", { minQualityTier: undefined })).toBe(false);
    // A non-quality tier (int8-convrot) never participates in a floor compare.
    expect(isBelowFloor(INT8_CONVROT_TIER, model)).toBe(false);
  });
});

describe("defaultTierSelection — per-model quality floor (sc-10731)", () => {
  it("clamps a low global setting UP to the floor (acceptance #1: global q4 + Anima base → q8)", () => {
    const model = flooredConvertModel({ mlxTiers: ["q4", "q8", "bf16"], floor: "q8" });
    // Global "default quality" is q4, but the model floors at q8 → the DEFAULT resolves q8, never q4.
    expect(defaultTierSelection(model, null, { defaultQuality: "q4" })).toBe("q8");
    // The plain q8 base default is already at the floor → still q8.
    expect(defaultTierSelection(model, null)).toBe("q8");
  });

  it("raises a declared default below the floor up to the floor", () => {
    // A download-matrix model that (hypothetically) declares a q4 default but floors at q8 → q8.
    const model = {
      ...matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "q4" }),
      minQualityTier: "q8",
    };
    expect(defaultTierSelection(model, null)).toBe("q8");
  });

  it("caps the floor at what's installed (floor q8, only q4 on disk → q4)", () => {
    const model = flooredConvertModel({ mlxTiers: ["q4"], floor: "q8" });
    expect(defaultTierSelection(model, null, { defaultQuality: "q4" })).toBe("q4");
  });

  it("prefers the clean bf16 over the washed q4 when the floor tier is absent", () => {
    // Floor q8 not installed; bf16 (above the floor) + q4 present → the clean-tier fallback picks bf16.
    const model = flooredConvertModel({ mlxTiers: ["q4", "bf16"], floor: "q8" });
    expect(defaultTierSelection(model, null, { defaultQuality: "q4" })).toBe("bf16");
  });

  it("still honors a below-floor STICKY (rung 1) — a prior explicit pick is not re-floored", () => {
    const model = flooredConvertModel({ mlxTiers: ["q4", "q8", "bf16"], floor: "q8" });
    // The user explicitly stickied q4 for this model before → honored as-is (the picker re-flags it).
    expect(defaultTierSelection(model, "q4")).toBe("q4");
  });

  it("leaves non-floored models unaffected (acceptance #3)", () => {
    // No floor (no `minQualityTier`) → the app-wide q8 base default and a q4 global setting both
    // resolve exactly as before.
    const model = { id: "anima_base", hasVariantMatrix: false, mlxTiers: ["q4", "q8", "bf16"] };
    expect(defaultTierSelection(model, null)).toBe("q8");
    expect(defaultTierSelection(model, null, { defaultQuality: "q4" })).toBe("q4");
    // And a bf16 global setting is not lowered by any floor.
    expect(defaultTierSelection(model, null, { defaultQuality: "bf16" })).toBe("bf16");
  });
});

// sc-10732 — acceptance #1 (WEB ANALOG of the worker `default_tier_is_q8_not_q4_regression` guard).
// Epic 10721 moved the app-wide gen-time default OFF the old blind q4 to q8 (sc-10726), matching the
// worker's `preferred_tier(None, None) == "q8"`. If a future change reverts `DEFAULT_GENERATION_QUALITY`
// (or the no-options fallback base) back to q4, these fail loudly on the CI-runnable web side too.
describe("defaultTierSelection — q8-not-q4 base-default revert guard (sc-10732)", () => {
  it("keeps the app-wide base default constant at q8, never q4", () => {
    expect(DEFAULT_GENERATION_QUALITY).toBe("q8");
    expect(DEFAULT_GENERATION_QUALITY).not.toBe("q4");
  });

  it("resolves the no-sticky/no-setting default to q8 (not q4) for matrix AND convert models", () => {
    // Download-matrix model: no sticky, no declared default, no global setting → the q8 base default.
    const matrix = matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "none" });
    expect(defaultTierSelection(matrix, null)).toBe("q8");
    expect(defaultTierSelection(matrix, null)).not.toBe("q4");
    // Convert-at-install (mlxTiers) model — the same base default, so the picker never silently
    // re-sends the washed q4 (the sc-10714 Anima quality bug epic 10721 fixed).
    const convert = convertModel({ mlxTiers: ["q4", "q8", "bf16"] });
    expect(defaultTierSelection(convert, null)).toBe("q8");
    expect(defaultTierSelection(convert, null)).not.toBe("q4");
  });
});

// sc-10732 — the FULL precedence LADDER in one place, so the rung ORDER (not just each rung in
// isolation, as the sc-10727/28/31 suites above cover) is locked coherently: peel rungs from the top on
// one floored convert model —
//   sticky (rung 1, un-floored) > global setting (rung 3) > floor clamp > installed clamp > first installed.
describe("defaultTierSelection — full precedence ladder (sc-10732)", () => {
  const floored = () => flooredConvertModel({ mlxTiers: ["q4", "q8", "bf16"], floor: "q8" });

  it("rung 1: a below-floor sticky beats BOTH the global setting and the floor", () => {
    // Sticky q4 (a prior EXPLICIT pick) wins over a bf16 global setting and is NOT re-floored up to q8.
    // Combines two rungs the isolated suites test separately — sticky-beats-global and sticky-below-floor.
    expect(defaultTierSelection(floored(), "q4", { defaultQuality: "bf16" })).toBe("q4");
  });

  it("rung 3: with no sticky, the global setting (above the floor) drives the default", () => {
    expect(defaultTierSelection(floored(), null, { defaultQuality: "bf16" })).toBe("bf16");
  });

  it("floor clamp: a global setting BELOW the floor is raised to the floor, never landing on q4", () => {
    expect(defaultTierSelection(floored(), null, { defaultQuality: "q4" })).toBe("q8");
  });

  it("installed clamp: the floor is capped by what's on disk (floor q8, only q4 installed → q4)", () => {
    const model = flooredConvertModel({ mlxTiers: ["q4"], floor: "q8" });
    expect(defaultTierSelection(model, null, { defaultQuality: "q4" })).toBe("q4");
  });

  it("first-installed fallback: a lone tier outside the clean-fallback chain is the last resort", () => {
    // bf16 alone: no sticky/global/declared/floor; base q8 + fallback [q8,q4] are all absent → the sole
    // installed tier (rung 4 / `tiers[0]`), proving the bottom of the ladder.
    const model = matrixModel({ tiers: ["bf16"], installed: ["bf16"], defaultTier: "none" });
    expect(defaultTierSelection(model, null)).toBe("bf16");
  });
});

// A variant-matrix model where SOME tiers are installed, some torn (present-but-incomplete), some
// cleanly absent — the exact mix the picker must render "all shown, only installed selectable".
function mixedMatrixModel() {
  return {
    id: "z_image_turbo",
    hasVariantMatrix: true,
    variants: [
      { variant: "q4", installState: "installed", cacheState: "complete" },
      { variant: "q8", installState: "missing", cacheState: "incomplete" }, // torn: DiT present, tokenizer gone
      { variant: "bf16", installState: "missing", cacheState: "missing" }, // never downloaded
    ],
  };
}

describe("allPossibleTiers — the full display set (all tiers, installed or not)", () => {
  it("returns EVERY declared variant tier, installed or not, in display order", () => {
    // Only q4 is installed, yet all three must be listed so the un-downloaded ones can render disabled.
    expect(allPossibleTiers(mixedMatrixModel())).toEqual(["q4", "q8", "bf16"]);
  });

  it("differs from installedTiers, which stays the selectable (safe-to-send) subset", () => {
    const model = mixedMatrixModel();
    expect(installedTiers(model)).toEqual(["q4"]);
    expect(allPossibleTiers(model)).toEqual(["q4", "q8", "bf16"]);
  });

  it("uses the richer mlxTierStates set for convert-at-install models when present", () => {
    const model = {
      id: "sana_sprint_1600m",
      hasVariantMatrix: false,
      mlxTierStates: [
        { tier: "q4", installState: "installed", cacheState: "complete" },
        { tier: "q8", installState: "installed", cacheState: "complete" },
        { tier: "bf16", installState: "missing", cacheState: "missing" },
      ],
    };
    expect(allPossibleTiers(model)).toEqual(["q4", "q8", "bf16"]);
    expect(installedTiers(model)).toEqual(["q4", "q8"]);
  });

  it("falls back to the legacy installed-only mlxTiers list when no richer field exists", () => {
    // No mlxTierStates: an un-upgraded catalog keeps today's installed-only display, no regression.
    expect(allPossibleTiers({ id: "anima_base", hasVariantMatrix: false, mlxTiers: ["q4", "q8"] })).toEqual([
      "q4",
      "q8",
    ]);
  });

  it("returns [] when the model exposes no tier information", () => {
    expect(allPossibleTiers({ id: "test_non_matrix", hasVariantMatrix: false })).toEqual([]);
    expect(allPossibleTiers(undefined)).toEqual([]);
  });
});

describe("tierPickerOptions — show all, disable the un-downloaded", () => {
  it("marks installed tiers selectable and un-installed tiers disabled", () => {
    const options = tierPickerOptions(mixedMatrixModel());
    expect(options.map((o) => o.tier)).toEqual(["q4", "q8", "bf16"]);
    expect(options.map((o) => o.disabled)).toEqual([false, true, true]);
  });

  it("labels a torn (incomplete) tier distinctly from a never-downloaded one", () => {
    const byTier = Object.fromEntries(tierPickerOptions(mixedMatrixModel()).map((o) => [o.tier, o.label]));
    expect(byTier.q4).toBe("Q4 (smallest)"); // installed → plain label, no suffix
    expect(byTier.q8).toBe("Q8 (balanced) — download incomplete"); // torn → re-download hint
    expect(byTier.bf16).toBe("Full precision (bf16) — not downloaded"); // cleanly absent
  });

  it("never marks an installed tier disabled (the selectable set is installedTiers verbatim)", () => {
    const model = matrixModel({ tiers: ["q4", "q8", "bf16"], installed: ["q4", "bf16"] });
    const disabledInstalled = tierPickerOptions(model).filter(
      (o) => o.disabled && installedTiers(model).includes(o.tier),
    );
    expect(disabledInstalled).toEqual([]);
  });

  it("labels a component-floored tier as a mixed effective profile", () => {
    const model = matrixModel({ installed: ["q4"] });
    model.precisionFloors = [
      { component: "textEncoder", selectedTier: "q4", residentTier: "q8" },
      { component: "transformerHead", selectedTier: "q4", residentTier: "q8" },
    ];
    expect(effectiveTierLabel("q4", model)).toBe(
      "Q4 (smallest) — text encoder layers + transformer head at Q8",
    );
    expect(tierPickerOptions(model).find((option) => option.tier === "q4")?.label).not.toBe(
      "Q4 (smallest)",
    );
    expect(effectiveTierLabel("q8", model)).toBe("Q8 (balanced)");
  });
});

describe("defaultTierSelection — capability-aware Auto base (epic 10721 R1/R3/R4)", () => {
  // `defaultTier: "none"` mirrors the real catalog, which never emits `variant.default` — so the dead
  // rung-2 `declared` never masks the Auto base under test.
  it("uses options.autoTier as the base when the global quality is Auto (or unset)", () => {
    const model = matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "none" });
    // Auto suggested bf16 (small model / roomy Mac) → default bf16.
    expect(defaultTierSelection(model, null, { defaultQuality: "auto", autoTier: "bf16" })).toBe("bf16");
    // Auto suggested q4 (heavy model / small Mac) → default q4, even though bf16 IS installed — Auto
    // respects what fits, it doesn't just grab the highest installed.
    expect(defaultTierSelection(model, null, { defaultQuality: "auto", autoTier: "q4" })).toBe("q4");
    // An absent defaultQuality behaves like Auto (the new default).
    expect(defaultTierSelection(model, null, { autoTier: "q8" })).toBe("q8");
  });

  it("an explicit global tier setting overrides Auto", () => {
    const model = matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "none" });
    expect(defaultTierSelection(model, null, { defaultQuality: "q4", autoTier: "bf16" })).toBe("q4");
  });

  it("a saved sticky overrides Auto; an uninstalled sticky reverts to Auto (not q8)", () => {
    const model = matrixModel({ tiers: ["q4", "q8", "bf16"], installed: ["q4", "bf16"], defaultTier: "none" });
    // Saved bf16, still installed → honored over Auto's q4 suggestion.
    expect(defaultTierSelection(model, "bf16", { defaultQuality: "auto", autoTier: "q4" })).toBe("bf16");
    // Saved q8 no longer installed (user deleted it) → revert to Auto's q4 suggestion, NOT a flat q8.
    expect(defaultTierSelection(model, "q8", { defaultQuality: "auto", autoTier: "q4" })).toBe("q4");
  });

  it("falls back to q8 only when Auto has no signal (autoTier null — no memory / no matrix)", () => {
    const model = matrixModel({ installed: ["q4", "q8", "bf16"], defaultTier: "none" });
    expect(defaultTierSelection(model, null, { defaultQuality: "auto", autoTier: null })).toBe("q8");
  });

  it("clamps the Auto suggestion to what's installed", () => {
    // Auto suggested bf16 but it isn't downloaded → nearest installed clean tier (q8), never null.
    const model = matrixModel({ tiers: ["q4", "q8", "bf16"], installed: ["q4", "q8"], defaultTier: "none" });
    expect(defaultTierSelection(model, null, { defaultQuality: "auto", autoTier: "bf16" })).toBe("q8");
  });

  it("clamps the Auto suggestion UP to the model quality floor", () => {
    // Auto suggested q4, but the model's floor is q8 → raised to q8 (floor wins over the suggestion).
    const model = flooredConvertModel({ mlxTiers: ["q4", "q8", "bf16"], floor: "q8" });
    expect(defaultTierSelection(model, null, { defaultQuality: "auto", autoTier: "q4" })).toBe("q8");
  });
});

// sc-24109 — Qwen Image 2.1 ships ONE bf16 artifact and has no precision tier on either backend:
// the MLX provider advertises [Q4, Q8] and, since inference #1007, so does the Candle provider —
// so the picker must be OPEN on both platforms. It stayed closed at sc-24109 only because the
// catalog declared no tier at all, not because the picker was told to hide one.
//
// ⚠️ THE MODEL OBJECT IS DERIVED FROM THE SHIPPED MANIFEST, NOT HAND-WRITTEN. `installedTiers` /
// `allPossibleTiers` / `shouldShowTierPicker` read only `runtimeQuantTiers`, `hasVariantMatrix` +
// `variants`, `mlxTierStates` and `mlxTiers` — so a literal `{ id, type, installState }` object
// asserts nothing about Qwen 2.1 at all: `{}` passes it too, and removing the `variant` rows from
// the catalog would not red it. `projectTierShapes` below therefore rebuilds those exact fields
// from `config/manifests/builtin.models.jsonc` the way `apply_variant_fields` /
// `model_has_variant_matrix` / `apply_mac_and_mlx_fields` do server-side, so the catalog is what is
// under test. The "negative control" case proves the derivation is live by running it over a
// mutated copy of the SAME entry.
describe("qwen_image_2_1 tier surface", () => {
  // The three tier shapes GET /models can emit, derived from a manifest entry:
  //   * `hasVariantMatrix` / `variants` — any supported, non-co-requisite download carrying a
  //     non-empty `variant` (apps/rust-api/src/models.rs `model_has_variant_matrix`). A model with
  //     no matrix still gets a one-element `"default"` pseudo-variant, which `isSelectableTier`
  //     rejects. A `pendingArtifact` row is STILL a variant — the tier axis is real before the
  //     bytes exist — but its `installState` is `"pending"` rather than `"missing"`.
  //   * `mlxTiers` / `mlxTierStates` — convert-at-install models only, gated on
  //     `mlx.requiresConversion === true` (`entry_requires_converted_artifact_here`).
  //   * `runtimeQuantTiers` — IMPORTED entries only, projected from the import provider's
  //     descriptor. A builtin id never carries it.
  function projectTierShapes(entry) {
    const downloads = Array.isArray(entry.downloads) ? entry.downloads : [];
    const primaries = downloads.filter((download) => download?.coRequisite !== true);
    const declared = primaries
      .map((download) => download?.variant)
      .filter((variant) => typeof variant === "string" && variant.trim() !== "");
    const hasVariantMatrix = declared.length > 0;
    const stateFor = (download) => {
      if (download?.pendingArtifact === true) {
        return { installState: "pending", cacheState: "missing" };
      }
      return { installState: "installed", cacheState: "complete" };
    };
    const projected = {
      id: entry.id,
      type: entry.type,
      installState: "installed",
      cacheState: "complete",
      hasVariantMatrix,
      variants: hasVariantMatrix
        ? primaries
            .filter((download) => typeof download?.variant === "string" && download.variant !== "")
            .map((download) => ({
              variant: download.variant,
              pendingArtifact: download.pendingArtifact === true,
              // Mirrors `ModelVariantState::tier_deletable` (apps/rust-api/src/models.rs): a
              // scoped row, OR a scope-less row that is the SOLE download on its repo — that
              // repo's whole snapshot is the tier (`is_sole_repo_tier`).
              tierDeletable:
                download.pendingArtifact !== true &&
                ((Array.isArray(download.files) && download.files.length > 0) ||
                  downloads.filter((other) => other?.repo === download.repo).length === 1),
              ...stateFor(download),
            }))
        : [{ variant: "default", installState: "installed", cacheState: "complete" }],
    };
    if (entry?.mlx?.requiresConversion === true) {
      projected.mlxTiers = declared.length > 0 ? declared : ["bf16"];
    }
    return projected;
  }

  // GET /models serves the rows THIS host installs (`retain_downloads_for_os`). SW-7285 platform-splits
  // the packed q8/q4 rows (MLX re-host on macOS, Candle-native GGML twin off-Mac), so each host's
  // projection is taken from its own narrowed entry — three tiers on every host.
  const forHost = (raw, os) => ({
    ...raw,
    downloads: raw.downloads.filter(
      (download) => !Array.isArray(download.platforms) || download.platforms.includes(os),
    ),
  });
  const shipped = manifestById.get("qwen_image_2_1");
  const entry = forHost(shipped, "macos");
  const qwenImage21 = projectTierShapes(entry);
  const qwenImage21Windows = projectTierShapes(forHost(shipped, "windows"));

  it("is in the shipped catalog with three tier artifacts and no convert-at-install tiers", () => {
    // The facts the projection above rests on, asserted directly so a catalog change cannot slip
    // through as "the projection happened to produce the right shape".
    expect(entry, "qwen_image_2_1 must be in builtin.models.jsonc").toBeTruthy();
    const primaries = entry.downloads.filter((download) => download?.coRequisite !== true);
    expect(primaries).toHaveLength(3);
    expect(primaries.map((download) => download.variant)).toEqual(["bf16", "q8", "q4"]);
    // sc-24112 is a DOWNLOAD matrix, not a convert-at-install one: the tiers are fetched, never
    // produced on the user's machine. `mlxTiers` must stay undefined or the Studio would render a
    // convert picker for a model with nothing to convert.
    expect(entry.mlx?.requiresConversion).toBeUndefined();
    expect(qwenImage21.mlxTiers).toBeUndefined();
    expect(qwenImage21.runtimeQuantTiers).toBeUndefined();
    // `mlx.quantize` is the lane's DEFAULT TIER, which is a different statement from the tier set.
    expect(entry.mlx?.quantize).toBe(8);
    expect(entry.candle?.quantize).toBeUndefined();
    expect(qwenImage21.hasVariantMatrix).toBe(true);
  });

  // The helper orders tiers LIGHTEST FIRST, which is the order the picker renders them in.
  //
  // TWO SURFACES, TWO QUESTIONS — and conflating them is the trap here. `allPossibleTiers` is the
  // OFFER: every tier the catalog advertises, which is what the Model Manager's download panel
  // renders with a per-tier button. `shouldShowTierPicker` is the GENERATION-time selector, and it
  // opens only once more than one tier is actually INSTALLED — there is nothing to choose between
  // otherwise. The q8/q4 artifacts are published (sc-24114), so against the SHIPPED entry the
  // offer is all three and, with them installed, the selector is open.
  it("offers all three tiers", () => {
    expect(allPossibleTiers(qwenImage21)).toEqual(["q4", "q8", "bf16"]);
    expect(shouldShowTierPicker(qwenImage21)).toBe(true);
  });

  it("offers the same three tiers on a Windows/CUDA host", () => {
    // Both providers declare [Q4, Q8] after inference #1007, so neither host-eligibility gate may
    // narrow this set — and the gates can only ever REMOVE candle-only tiers, never conjure one.
    // This is the assertion that would red if someone narrowed the picker on the Candle lane,
    // which sc-24109's truth would have required and #1007 undid.
    for (const options of [
      { convRotEligible: true, nvfp4Eligible: true },
      { convRotEligible: false, nvfp4Eligible: false },
    ]) {
      expect(allPossibleTiers(qwenImage21Windows, options)).toEqual(["q4", "q8", "bf16"]);
    }
  });

  it("counts only the published tier as INSTALLED when q8/q4 are pending", () => {
    // The sc-24112 PENDING shape, re-imposed on the shipped entry (the shipped catalog left it at
    // sc-24114): the tier axis is real before the artifacts are, and `installedTiers` reads install
    // state, so it must show only what can actually be loaded.
    const pendingShape = projectTierShapes({
      ...entry,
      downloads: entry.downloads.map((download) =>
        download.variant === "bf16" ? download : { ...download, pendingArtifact: true },
      ),
    });
    expect(installedTiers(pendingShape)).toEqual(["bf16"]);
    expect(shouldShowTierPicker(pendingShape)).toBe(false);
    const pending = pendingShape.variants.filter((variant) => variant.pendingArtifact);
    expect(pending.map((variant) => variant.variant)).toEqual(["q8", "q4"]);
    expect(pending.every((variant) => variant.installState === "pending")).toBe(true);
    // A pending tier carries no per-tier delete: there is nothing on disk to reclaim.
    expect(pending.every((variant) => variant.tierDeletable === false)).toBe(true);
    // The published bf16 tier is the whole upstream repo (`files: []`), and it is the ONLY row on
    // `Qwen/Qwen-Image-2.1` — q8/q4 live in the SceneWorks re-host — so that repo's snapshot IS
    // the tier and the per-tier delete reclaims it on its own (sc-24112 review: 30.86 GiB that was
    // otherwise unreclaimable short of deleting the model).
    const bf16 = pendingShape.variants.find((variant) => variant.variant === "bf16");
    expect(bf16.tierDeletable).toBe(true);
  });

  it("AFTER THE UPLOAD: all three tiers install, and each reclaims on its own", () => {
    // LIVE since sc-24114: the SHIPPED entry, unmodified — the q8/q4 rows pin the published
    // re-host revision and carry no `pendingArtifact`.
    expect(entry.downloads.some((download) => download.pendingArtifact === true)).toBe(false);
    const published = qwenImage21;
    expect(installedTiers(published)).toEqual(["q4", "q8", "bf16"]);
    // …and with three installed tiers the generation-time selector opens, on both platforms.
    expect(shouldShowTierPicker(published)).toBe(true);
    expect(
      shouldShowTierPicker(published, { convRotEligible: false, nvfp4Eligible: false }),
    ).toBe(true);
    const deletable = published.variants
      .filter((variant) => variant.tierDeletable)
      .map((variant) => variant.variant);
    expect(deletable).toEqual(["bf16", "q8", "q4"]);
  });

  it("NEGATIVE CONTROL: the derivation closes the picker when the catalog declares no variants", () => {
    // The emptiness the sc-24109 revision of this suite asserted has to be a consequence of the
    // catalog, not of a hand-written stub — so run the SAME projection over the SAME entry with
    // the tier tags removed and watch the picker close.
    const untiered = projectTierShapes({
      ...entry,
      downloads: [{ ...entry.downloads[0], variant: undefined }],
    });
    expect(untiered.hasVariantMatrix).toBe(false);
    expect(installedTiers(untiered)).toEqual([]);
    expect(allPossibleTiers(untiered)).toEqual([]);
    expect(shouldShowTierPicker(untiered)).toBe(false);
  });
});

// SW-7384 — a tiered describer is offered the tiers its worker accepts: each threshold is the floor
// the worker admits against (a Mac's total memory, a card's free memory), not the image models'
// resident-plus-transient estimate. Driven off the served catalog fixture.
describe("tiered describer tiers in the Model Manager", () => {
  function catalogModel(id) {
    const entry = manifestById.get(id);
    return {
      id,
      hasVariantMatrix: true,
      installState: "missing",
      memoryGuidance: candidateById.get(id).memoryGuidance,
      variants: [
        ...new Set(
          entry.downloads
            .filter((download) => download.coRequisite !== true && download.variant)
            .map((download) => download.variant),
        ),
      ].map((variant) => ({ variant, installState: "missing", cacheState: "missing" })),
    };
  }
  const variantOf = (model, tier) => model.variants.find((variant) => variant.variant === tier);

  // *Mutation that reds this:* quoting Qwen4 q4 from its resident weights plus the image transient
  // (about 39 GB), which flags q4 over budget on the 32 GB Mac its worker accepts it on.
  it("offers Qwen4 q4 and not q8 on a 32 GB Mac, q8 on a 64 GB Mac and q4 on a 24 GB card", () => {
    const model = catalogModel("vision_describe_qwen4_35b_a3b");
    const mac = { model, backend: "mlx" };
    expect(suggestTier(model, 32, mac)).toBe("q4");
    expect(tierFits(variantOf(model, "q4"), 32, mac)).toBe(true);
    expect(tierFits(variantOf(model, "q8"), 32, mac)).toBe(false);
    expect(suggestTier(model, 48, mac)).toBe("q4");
    expect(suggestTier(model, 64, mac)).toBe("q8");
    expect(suggestTier(model, 96, mac)).toBe("bf16");
    const card = { model, backend: "candle" };
    expect(suggestTier(model, 23.99, card)).toBe("q4");
    expect(tierFits(variantOf(model, "q4"), 23.99, card)).toBe(true);
    expect(tierFits(variantOf(model, "q8"), 23.99, card)).toBe(false);
  });

  it("offers Qwen3.8 each tier from its own floor", () => {
    const model = catalogModel("vision_describe_qwen3_8_27b");
    const mac = { model, backend: "mlx" };
    expect(tierFits(variantOf(model, "q4"), 32, mac)).toBe(true);
    expect(suggestTier(model, 32, mac)).toBe("q4");
    expect(suggestTier(model, 48, mac)).toBe("q8");
    expect(suggestTier(model, 64, mac)).toBe("q8");
    expect(suggestTier(model, 96, mac)).toBe("bf16");
    expect(suggestTier(model, 23.99, { model, backend: "candle" })).toBe("q4");
  });

  it("offers Gemma 4 31B and 26B-A4B each tier from its own floor", () => {
    const gemma31 = catalogModel("vision_describe_gemma4_31b");
    const mac31 = { model: gemma31, backend: "mlx" };
    expect(tierFits(variantOf(gemma31, "q4"), 32, mac31)).toBe(false);
    expect(suggestTier(gemma31, 36, mac31)).toBe("q4");
    expect(tierFits(variantOf(gemma31, "q4"), 36, mac31)).toBe(true);
    expect(tierFits(variantOf(gemma31, "q8"), 36, mac31)).toBe(false);
    expect(suggestTier(gemma31, 48, mac31)).toBe("q8");
    expect(suggestTier(gemma31, 96, mac31)).toBe("bf16");
    const card31 = { model: gemma31, backend: "candle" };
    expect(suggestTier(gemma31, 24, card31)).toBe("q4");
    expect(tierFits(variantOf(gemma31, "q8"), 24, card31)).toBe(false);
    expect(suggestTier(gemma31, 40, card31)).toBe("q8");
    expect(suggestTier(gemma31, 80, card31)).toBe("bf16");

    const gemma26 = catalogModel("vision_describe_gemma4_26b_a4b");
    const mac26 = { model: gemma26, backend: "mlx" };
    expect(tierFits(variantOf(gemma26, "q4"), 24, mac26)).toBe(false);
    expect(suggestTier(gemma26, 32, mac26)).toBe("q4");
    expect(suggestTier(gemma26, 48, mac26)).toBe("q8");
    expect(suggestTier(gemma26, 64, mac26)).toBe("bf16");
    const card26 = { model: gemma26, backend: "candle" };
    expect(suggestTier(gemma26, 20, card26)).toBe("q4");
    expect(suggestTier(gemma26, 32, card26)).toBe("q8");
    expect(suggestTier(gemma26, 64, card26)).toBe("bf16");
  });
});

// sc-24112 review — the per-tier floors reach the Model Manager's fit questions, driven off the
// SHIPPED catalog rather than hand-typed numbers. Since SW-7032 every memory number is the API's
// served `memoryGuidance` (here the native catalog fixture the Rust dump emits); the web only reads it.
describe("qwen_image_2_1 per-tier memory floors in the Model Manager", () => {
  const entry = manifestById.get("qwen_image_2_1");
  const served = candidateById.get("qwen_image_2_1").memoryGuidance;
  // Catalog-shaped: the variant rows the /models projection emits, plus the served guidance.
  function catalogModel() {
    return {
      id: entry.id,
      mlx: entry.mlx,
      candle: entry.candle,
      hasVariantMatrix: true,
      installState: "missing",
      memoryGuidance: served,
      variants: entry.downloads
        .filter((download) => download.coRequisite !== true && download.variant)
        .map((download) => ({
          variant: download.variant,
          installState: "missing",
          cacheState: "missing",
        })),
    };
  }
  const variantOf = (model, tier) => model.variants.find((variant) => variant.variant === tier);

  // *Mutation that reds this:* the API dropping the per-tier floor veto — the Candle lane has no
  // measured row, so bf16 then reads "unknown ⇒ fits" on a 32 GB card.
  it("tells a 32 GB host that q4 fits and bf16 does not, on both lanes", () => {
    const model = catalogModel();
    for (const backend of ["mlx", "candle"]) {
      const options = { model, backend };
      expect(tierFits(variantOf(model, "q4"), 32, options), `${backend} q4`).toBe(true);
      expect(tierFits(variantOf(model, "bf16"), 32, options), `${backend} bf16`).toBe(false);
    }
    // The pre-selected tier is the densest that fits: q8 on a 32 GB card (its 30 floor admits
    // it), q4 on a 32 GB Mac (q8's footprint estimate is over 32 x 0.9).
    expect(suggestTier(model, 32, { backend: "candle" })).toBe("q8");
    expect(suggestTier(model, 32, { backend: "mlx" })).toBe("q4");
  });

  // The Simple Model Manager's "needs N GB" label, end to end through its served rows.
  // *Mutation that reds this:* the API serving the scalar as the entry floor — every row then
  // quotes the scalar 45.
  it("labels the Simple Model Manager row with the floor of the tier it would run", () => {
    const published = catalogModel();
    const withInstalled = (tiers) => ({
      ...published,
      installState: "installed",
      variants: published.variants.map((variant) =>
        tiers.includes(variant.variant)
          ? { ...variant, installState: "installed", cacheState: "complete" }
          : variant,
      ),
    });
    for (const backend of ["mlx", "candle"]) {
      // Not installed: the entry floor is the lightest installable tier's own row, on both lanes.
      expect(needsLabel(published, { backend }), backend).toBe(
        `needs ${entry[backend].minMemoryGbByTier.q4} GB`,
      );
      expect(memoryLane(published, backend).entryFloorGb).toBe(entry[backend].minMemoryGbByTier.q4);
      expect(memoryLane(published, backend).entryFloorGb).toBeLessThan(entry[backend].minMemoryGb);
    }
    // Installed, Candle: the installed tiers' own floors, the HEAVIEST ruling once bf16 is there
    // too (the picker can switch to it). No Candle peak estimate exists, so the floors are the label.
    const candle = entry.candle.minMemoryGbByTier;
    expect(needsLabel(withInstalled(["q4"]), { backend: "candle" })).toBe(`needs ${candle.q4} GB`);
    expect(needsLabel(withInstalled(["q4", "bf16"]), { backend: "candle" })).toBe(
      `needs ${candle.bf16} GB`,
    );
    // Installed, MLX: the lane's footprint ESTIMATE may raise the label above the floor (it may
    // never lower it) — so q4 reads its estimate, and never the whole model's scalar.
    const mlxQ4 = Number(needsLabel(withInstalled(["q4"]), { backend: "mlx" }).match(/\d+/)[0]);
    expect(mlxQ4).toBeGreaterThanOrEqual(entry.mlx.minMemoryGbByTier.q4);
    expect(mlxQ4).toBeLessThan(entry.mlx.minMemoryGb);
  });
});

describe("Simple Model Manager uses the actual default download memory tier", () => {
  it("names the measured heavier default and falls back to a minimum when no default is known", () => {
    const model = { ...matrixModel({ defaultTier: "q8" }), installState: "missing", memoryGuidance: { mlx: {
      entryFloorGb: 8, tiers: { q4: { measuredHostGb: 12 }, q8: { measuredHostGb: 24 }, bf16: { measuredHostGb: 48 } },
    } } };
    expect(needsLabel(model, { backend: "mlx" })).toBe("needs 24 GB");
    const unknown = { ...model, variants: model.variants.map((row) => ({ ...row, default: false })) };
    expect(needsLabel(unknown, { backend: "mlx" })).toBe("from 12 GB");
  });
});

// SW-7032 pre-capabilities no-op: an entry the API has not served guidance for (an older sidecar
// during an app update) gets no suggestion, no over-budget flag, no floor label and every resolution
// — the web never falls back to hand-held numbers.
describe("served memory guidance absent", () => {
  it("is a no-op on every reader", () => {
    const model = {
      id: "qwen_image_2_1",
      hasVariantMatrix: true,
      mlx: { minMemoryGb: 45, minMemoryGbByTier: { q4: 21 } },
      variants: ["bf16", "q8", "q4"].map((variant) => ({
        variant,
        installState: "installed",
        footprint: { peakMemoryBytes: 200 * 1024 ** 3 },
      })),
      limits: { resolutions: ["1024x1024", "2048x2048"] },
    };
    for (const backend of ["mlx", "candle"]) {
      expect(memoryLane(model, backend)).toBeNull();
      expect(suggestTier(model, 8, { backend })).toBeNull();
      expect(tierFits(model.variants[0], 8, { model, backend })).toBe(true);
      expect(endpointEstimate(model, "q4", backend)).toBeNull();
      expect(needsLabel(model, { backend, hostMemoryGb: 8 })).toBeNull();
    }
    // With no suggestion, the studio default takes its documented no-signal base.
    expect(defaultTierSelection(model, null, { autoTier: suggestTier(model, 8) })).toBe("q8");
  });
});

// SW-7032: the web suggestion is a pure function of the served thresholds. Changing a served value
// changes the suggestion with no web edit; an unknown host reading or a null threshold always fits.
describe("served tier suggestion", () => {
  const lane = (thresholds) => ({
    suggestion: Object.entries(thresholds).map(([tier, minHostGb]) => ({ tier, minHostGb })),
    tiers: Object.fromEntries(Object.entries(thresholds).map(([tier, minHostGb]) => [tier, { minHostGb }])),
  });
  const model = (mlx, candle = lane({})) => ({
    hasVariantMatrix: true,
    variants: ["q4", "q8", "bf16"].map((variant) => ({ variant, installState: "missing" })),
    memoryGuidance: { mlx, candle },
  });

  it("walks the served fidelity order and falls back to its smallest tier", () => {
    const served = model(lane({ bf16: 60, q8: 40, q4: 24 }), lane({ bf16: 50, q8: 30, q4: null }));
    expect(suggestTier(served, 64, { backend: "mlx" })).toBe("bf16");
    expect(suggestTier(served, 48, { backend: "mlx" })).toBe("q8");
    expect(suggestTier(served, 8, { backend: "mlx" })).toBe("q4");
    expect(suggestTier(served, null, { backend: "mlx" })).toBe("bf16");
    // Each lane reads only its own thresholds; a null threshold always fits.
    expect(suggestTier(served, 32, { backend: "candle" })).toBe("q8");
    expect(suggestTier(served, 8, { backend: "candle" })).toBe("q4");
    expect(tierFits({ variant: "bf16" }, 59.99, { model: served, backend: "mlx" })).toBe(false);
    expect(tierFits({ variant: "bf16" }, 60, { model: served, backend: "mlx" })).toBe(true);
  });

  it("follows a changed served threshold with no web change", () => {
    const before = model(lane({ bf16: 60, q8: 40, q4: 24 }));
    const after = model(lane({ bf16: 30, q8: 20, q4: 12 }));
    expect(suggestTier(before, 32, { backend: "mlx" })).toBe("q4");
    expect(suggestTier(after, 32, { backend: "mlx" })).toBe("bf16");
  });

  it("only suggests tiers the entry still declares", () => {
    const served = model(lane({ bf16: 60, q8: 40, q4: 24 }));
    const withoutBf16 = { ...served, variants: served.variants.filter((variant) => variant.variant !== "bf16") };
    expect(suggestTier(withoutBf16, 512, { backend: "mlx" })).toBe("q8");
    expect(suggestTier({ ...served, hasVariantMatrix: false }, 512, { backend: "mlx" })).toBeNull();
  });
});

// Platform-shaped catalogs (the frozen harness feeds every platform the unfiltered downloads, so it
// cannot see these): the shipped native catalog's served guidance on a Mac host (MLX lane) and on a
// CUDA host (Candle lane), across a host-memory ladder, never suggests a tier its own lane says
// does not fit while a lighter one does, and is monotone in host memory.
describe("shipped catalog served suggestions per platform lane", () => {
  const HOSTS = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 512];
  const order = ["q4", "q8", "bf16"];
  for (const backend of ["mlx", "candle"]) {
    it(`${backend}: suggestions fit and never shrink as host memory grows`, () => {
      let checked = 0;
      for (const entry of candidateModels) {
        const variants = [...new Set((entry.downloads ?? []).map((download) => download.variant).filter(Boolean))]
          .map((variant) => ({ variant, installState: "missing" }));
        const model = { ...entry, hasVariantMatrix: variants.length > 1, variants };
        if (suggestTier(model, null, { backend }) === null) continue;
        let previous = -1;
        for (const host of HOSTS) {
          const suggested = suggestTier(model, host, { backend });
          const fits = (tier) => tierFits({ variant: tier }, host, { model, backend });
          const rank = order.indexOf(suggested);
          expect(rank, `${entry.id}@${host}`).toBeGreaterThanOrEqual(previous);
          previous = rank;
          if (fits(suggested)) {
            const heavier = order.slice(rank + 1).filter((tier) => variants.some((v) => v.variant === tier));
            for (const tier of heavier) expect(fits(tier), `${entry.id}@${host} ${tier}`).toBe(false);
          }
          checked += 1;
        }
      }
      expect(checked).toBeGreaterThan(0);
    });
  }
});

describe("bound H3 imported component precision (sc-26686 review)", () => {
  it.each(["bf16", "q4", "q8"])("keeps %s as the only valid default regardless of stale or global preferences", (tier) => {
    const model = { id: "community_h3", family: "minimax-h3", importComponentTier: tier, runtimeQuantTiers: [tier], installState: "installed" };
    expect(installedTiers(model)).toEqual([tier]);
    expect(defaultTierSelection(model, "q8", { defaultQuality: "q4" })).toBe(tier);
    expect(tierPickerOptions(model)).toEqual([{ tier, label: tierLabel(tier), disabled: false }]);
    expect(shouldShowTierPicker(model)).toBe(false);
    expect(tierQuantize(tier)).toBe(tier === "bf16" ? 0 : tier === "q8" ? 8 : 4);
  });
});

describe("FLUX 3 native format capability and installed artifacts", () => {
  const worker = (capabilities, status = "online") => ({ capabilities, status });
  const model = { id: "flux3_klein", family: "flux3", type: "image", hasVariantMatrix: true, variants: [
    { variant: "q4", installState: "installed" },
    { variant: "fp8r", installState: "installed" },
    { variant: "nvfp4", installState: "missing" },
  ] };
  it("requires provider-specific live caps, not an engine advertisement or legacy NVFP4", () => {
    for (const workers of [[], [worker(["candle", "nvfp4"])], [worker(["fp8r", "flux3_nvfp4"], "offline")]]) {
      expect(installedTiers(model, nativeTierEligibility(model, workers))).toEqual(["q4"]);
      expect(allPossibleTiers(model, nativeTierEligibility(model, workers))).toEqual(["q4"]);
    }
    const caps = nativeTierEligibility(model, [worker(["fp8r", "flux3_nvfp4"])]);
    expect(installedTiers(model, caps)).toEqual(["q4", "fp8r"]);
    expect(tierPickerOptions(model, caps)).toEqual([
      { tier: "q4", label: "Q4 (smallest)", disabled: false },
      { tier: "nvfp4", label: "NVFP4 (candle, Blackwell sm_120+) — not downloaded", disabled: true },
      { tier: "fp8r", label: "FP8R (candle, sm_89+)", disabled: false },
    ]);
    expect(nativeTierEligibility({ id: "flux2_dev" }, [worker(["nvfp4"]) ]).nvfp4Eligible).toBe(true);
    expect(nativeTierEligibility({ id: "flux3_klein_base", family: "flux3", type: "image" }, [worker(["nvfp4"]) ]).nvfp4Eligible).toBe(false);
    expect(nativeTierEligibility({ id: "flux3_pup", family: "flux3", type: "utility" }, [worker(["nvfp4"]) ]).nvfp4Eligible).toBe(true);
  });
  it("does not invent unavailable base derivations or alias FP8R to affine quantization", () => {
    const base = { ...model, id: "flux3_klein_base", variants: [{ variant: "bf16", installState: "missing" }] };
    const caps = nativeTierEligibility(base, [worker(["fp8r", "flux3_nvfp4"])]);
    expect(installedTiers(base, caps)).toEqual([]);
    expect(allPossibleTiers(base, caps)).toEqual(["bf16"]);
    expect(tierQuantize("fp8r")).toBeNull();
    expect(isSelectableTier("fp8r")).toBe(true);
    expect(GENERATION_QUALITY_TIERS).not.toContain("fp8r");
    expect(defaultTierSelection(model, "fp8r", nativeTierEligibility(model, [worker(["fp8r"]) ]))).toBe("fp8r");
  });
});
