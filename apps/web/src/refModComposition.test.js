// SW-6059 — the web half of the shared RefMod composition parity table: drafts, presets and
// replays keep every per-RefMod option, artifact pin and composition setting in the engine's wire
// form, and the prompt hint is applied only by an explicit call.

import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  applyPromptHint,
  arrayBufferBase64,
  base64Blob,
  curvePolyline,
  describeRefModComposition,
  describeRefModOptions,
  editableRefModComposition,
  formatControlPoints,
  isArtifactSha256,
  normalizeRefModComposition,
  normalizeRefModOptions,
  parseControlPoints,
  parsePerFrameValues,
  retentionValue,
  unnamedAxisRefModMessage,
} from "./refModComposition.js";
import { normalizeRefModSelections } from "./videoModelLimits.js";

const TABLE = JSON.parse(
  readFileSync(
    resolve(
      dirname(fileURLToPath(import.meta.url)),
      "../../../crates/sceneworks-options/tests/fixtures/ref_mod_composition_cases.json",
    ),
    "utf8",
  ),
);
const ACCEPTED = TABLE.cases.filter((row) => row.expect.ok);

describe("RefMod composition wire form (SW-6059)", () => {
  it.each(ACCEPTED.map((row) => [row.name, row]))("%s round-trips through a draft unchanged", (_name, row) => {
    const restored = normalizeRefModSelections(row.refModIds);
    expect(restored.map((entry) => entry.id)).toEqual(row.refModIds.map((entry) => entry.id));
    restored.forEach((entry, index) => {
      // Every option the engine accepted survives, exactly; an identity row stays bare.
      expect(entry.options).toEqual(row.refModIds[index].options);
      expect(entry.strength).toBe(row.refModIds[index].strength ?? 1);
    });
    // The composition keeps every non-identity setting as authored (a legacy preset name stays a
    // name the engine reads); "-1" scrambling is the identity and is not sent.
    const composition = normalizeRefModComposition(row.refModComposition);
    const effective = row.expect.effectiveComposition;
    if (effective && Object.keys(effective).length === 0) {
      expect(composition).toBeNull();
    } else if (row.refModComposition) {
      expect(composition).toEqual(row.refModComposition);
    } else {
      expect(composition).toBeNull();
    }
    // A second pass is a fixed point: a saved draft reads back identically forever.
    expect(normalizeRefModSelections(restored)).toEqual(restored);
    expect(normalizeRefModComposition(composition)).toEqual(composition);
  });

  it("keeps artifact pins and drops malformed ones", () => {
    const sha = "ab".repeat(32);
    expect(isArtifactSha256(sha)).toBe(true);
    expect(isArtifactSha256(sha.toUpperCase())).toBe(false);
    expect(
      normalizeRefModSelections([
        { id: "refmod_a", strength: 0.5, artifactSha256: sha, options: { copies: 1 } },
        { id: "refmod_b", artifactSha256: "nope" },
      ]),
    ).toEqual([
      { id: "refmod_a", strength: 0.5, artifactSha256: sha },
      { id: "refmod_b", strength: 1 },
    ]);
  });

  it("drops a malformed curve whole rather than thinning it", () => {
    expect(normalizeRefModOptions({ frameCurve: { type: "perFrame", values: [1, "x", 0] } })).toBeUndefined();
    expect(normalizeRefModOptions({ frameCurve: { type: "controlPoints", points: [[0, 0], [1]] } })).toBeUndefined();
    expect(normalizeRefModOptions({ copies: 3, axis: { axis: "mood", side: "c" } })).toEqual({ copies: 3 });
  });

  it("identity compositions are not sent and retention reads as a number", () => {
    expect(normalizeRefModComposition({ retention: 1, axes: [], scrambleSeed: -1 })).toBeNull();
    expect(retentionValue({ retention: "weak_reference" })).toBe(0.15);
    expect(retentionValue(null)).toBe(1);
    expect(normalizeRefModComposition({ axes: [{ id: "", value: 0.5 }, { id: "mood", value: -1 }] })).toEqual({
      axes: [{ id: "mood", value: -1 }],
    });
  });
});

describe("prompt hints are applied only on request", () => {
  it("appends the hint once, after the prompt", () => {
    expect(applyPromptHint("A cellist on a rooftop", "character: a red-haired cellist")).toBe(
      "A cellist on a rooftop. character: a red-haired cellist",
    );
    expect(applyPromptHint("A cellist.", "style: rain")).toBe("A cellist. style: rain");
    expect(applyPromptHint("", "style: rain")).toBe("style: rain");
    expect(applyPromptHint("A cellist. style: rain", "style: rain")).toBe("A cellist. style: rain");
    expect(applyPromptHint("A cellist", "")).toBe("A cellist");
  });
});

describe("curve helpers", () => {
  it("draws samples into the preview box and parses the text editors", () => {
    expect(curvePolyline([{ x: 0, y: 0 }, { x: 1, y: 1 }], 100, 50, 0)).toBe("0.0,50.0 100.0,0.0");
    // A single sample (an image RefMod) is drawn flat across the box.
    expect(curvePolyline([{ x: 0, y: 1 }], 100, 50, 0)).toBe("0.0,0.0 100.0,0.0");
    expect(parseControlPoints("0:0, 0.5:1, 1:0.25")).toEqual([[0, 0], [0.5, 1], [1, 0.25]]);
    expect(parseControlPoints("0:0, 1")).toBeNull();
    expect(formatControlPoints([[0, 0], [1, 0.5]])).toBe("0:0, 1:0.5");
    expect(parsePerFrameValues("1, 0.5 0")).toEqual([1, 0.5, 0]);
    expect(parsePerFrameValues("1, x")).toBeNull();
  });

  it("moves preset file bytes through base64 losslessly", () => {
    const bytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0, 255, 7]);
    const encoded = arrayBufferBase64(bytes.buffer);
    expect(encoded).toBe(Buffer.from(bytes).toString("base64"));
    const blob = base64Blob(encoded, "image/png");
    expect(blob.type).toBe("image/png");
    expect(blob.size).toBe(bytes.length);
  });
});

// SW-6062: the preset setters keep the editing form, so "None" puts an in-progress edit back —
// an axis being renamed, and the RefMods on it — instead of the wire form that drops both.
describe("editing forms survive a preset undo", () => {
  it("keeps unnamed axes and axis indexes, and is its own canonical form", () => {
    const composition = { retention: 0.7, axes: [{ id: "", value: -1 }, { id: "tone", value: 0.5 }] };
    expect(editableRefModComposition(composition)).toEqual(composition);
    expect(normalizeRefModComposition(composition)).toEqual({ retention: 0.7, axes: [{ id: "tone", value: 0.5 }] });
    const selections = [{ id: "refmod_ada", strength: 1, options: { axis: { axis: "", side: "b", index: 0 } } }];
    expect(normalizeRefModSelections(selections, { editing: true })).toEqual(selections);
    expect(normalizeRefModSelections(selections)).toEqual([{ id: "refmod_ada", strength: 1 }]);
  });

  it("names the RefMod and the axis it is stranded on", () => {
    const composition = { axes: [{ id: "mood", value: 1 }, { id: " ", value: -1 }] };
    const selections = [
      { id: "refmod_ada", strength: 1, options: { axis: { axis: "mood", side: "b" } } },
      { id: "refmod_bo", strength: 1, options: { axis: { axis: "", side: "a", index: 1 } } },
    ];
    expect(unnamedAxisRefModMessage(selections, composition, new Map([["refmod_bo", "Bo"]]))).toContain(
      "“Bo” is on axis 2, which has no name",
    );
    expect(unnamedAxisRefModMessage(selections.slice(0, 1), composition)).toBe("");
    expect(unnamedAxisRefModMessage([], null)).toBe("");
  });
});

describe("collapsed-row summaries", () => {
  it("says Default when nothing is set", () => {
    expect(describeRefModOptions(undefined)).toBe("Default");
    expect(describeRefModComposition(null)).toBe("Default");
  });

  it("names each option that is set", () => {
    const axes = [{ id: "time", value: 0.5 }];
    expect(describeRefModOptions({ copies: 3, axis: { axis: "time", side: "b" } }, axes)).toBe("3 copies · time B");
  });

  it("names each composition setting that is set", () => {
    expect(
      describeRefModComposition({ retention: 0.4, axes: [{ id: "time", value: 0.5 }], scrambleSeed: 42 }),
    ).toBe("Retention 0.40 · 1 axis · Scramble 42");
  });
});
