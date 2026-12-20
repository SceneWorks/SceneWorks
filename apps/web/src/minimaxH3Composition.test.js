import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  contributingRefModCount,
  minimaxH3AnchorAssetError,
  minimaxH3CheckpointName,
  minimaxH3CompositionError,
  minimaxH3ContinuationModel,
  minimaxH3FramesForDuration,
  minimaxH3GuideKeptFrames,
  minimaxH3LinkedResolution,
  minimaxH3LinkedSourceError,
  resolveMinimaxH3Continuity,
  MINIMAX_H3_GUIDE_LENGTHS,
} from "./minimaxH3Composition.js";

// SW-6060: the SAME table the Rust rule, the claim predicates, the MCP tool and the worker read.
const TABLE = JSON.parse(
  readFileSync(
    resolve(dirname(fileURLToPath(import.meta.url)), "../../../crates/sceneworks-options/tests/fixtures/h3_composition_cases.json"),
    "utf8",
  ),
);

describe("MiniMax-H3 composition (SW-6060)", () => {
  it.each(TABLE.cases.map((row) => [row.name, row]))("%s", (_name, row) => {
    const error = minimaxH3CompositionError(row.payload, row.frames);
    expect(error === null).toBe(row.accept);
    if (row.accept) {
      // The checkpoint the studio shows is the one the engine is told to load.
      expect(minimaxH3CheckpointName(row.payload.model)).toBe(row.checkpoint);
    } else {
      expect(error.startsWith(row.payload.model)).toBe(true);
    }
  });

  it("mirrors the engine's guide arithmetic and duration lattice", () => {
    expect([0, 1, 4, 5, 6, 21, 22, 38, 39, 40].map(minimaxH3GuideKeptFrames)).toEqual([0, 1, 1, 5, 5, 5, 22, 22, 39, 39]);
    for (const length of MINIMAX_H3_GUIDE_LENGTHS) {
      expect(minimaxH3GuideKeptFrames(length)).toBe(length);
    }
    // The menu runs to the longest guide the longest clip can take, and the rule agrees: every
    // offered length fits a 481-frame continuation, and nothing past it is offered.
    expect(MINIMAX_H3_GUIDE_LENGTHS.at(-1)).toBe(464);
    expect(MINIMAX_H3_GUIDE_LENGTHS).toContain(107);
    for (const length of MINIMAX_H3_GUIDE_LENGTHS) {
      expect(
        minimaxH3CompositionError(
          { model: "minimax_h3", mode: "extend_clip", sourceClipAssetId: "clip", advanced: { motionAnchorFrames: length } },
          481,
        ),
      ).toBeNull();
    }
    expect(
      minimaxH3CompositionError(
        { model: "minimax_h3", mode: "extend_clip", sourceClipAssetId: "clip", advanced: { motionAnchorFrames: 481 } },
        481,
      ),
    ).not.toBeNull();
    expect(minimaxH3FramesForDuration(5.1667)).toBe(124);
    expect(minimaxH3FramesForDuration(5.5)).toBe(141);
    expect(minimaxH3FramesForDuration(30)).toBe(481);
  });

  it("offers continuation only for clips a catalog H3 entry rendered, on that entry", () => {
    expect(minimaxH3ContinuationModel({ type: "video", recipe: { model: "minimax_h3_ref" } })).toBe("minimax_h3_ref");
    expect(minimaxH3ContinuationModel({ type: "video", generationSet: { recipe: { model: "minimax_h3" } } })).toBe("minimax_h3");
    expect(minimaxH3ContinuationModel({ type: "video", recipe: { model: "ltx_2_5" } })).toBeNull();
    expect(minimaxH3ContinuationModel({ type: "image", recipe: { model: "minimax_h3" } })).toBeNull();
    expect(minimaxH3ContinuationModel(null)).toBeNull();
  });

  it("leaves other models to their own rules", () => {
    expect(minimaxH3CompositionError({ model: "ltx_2_5", mode: "extend_clip" })).toBeNull();
  });

  // SW-6062: a contributing RefMod partners an audio reference, counted exactly as the Rust rule
  // (`contributing_ref_mod_count`) counts it.
  it("counts only contributing RefMods as an audio reference's visual partner", () => {
    const audio = (refModIds, refModComposition) => ({
      model: "minimax_h3_ref",
      mode: "reference_to_video",
      referenceAudioAssetIds: ["voice"],
      refModIds,
      refModComposition,
    });
    expect(minimaxH3CompositionError(audio([{ id: "a" }]))).toBeNull();
    for (const [refModIds, composition] of [
      [[{ id: "a", strength: 0 }], undefined],
      [[{ id: "a", strength: "1" }], undefined],
      [[{ id: "a", copies: 2 }], undefined],
      [[{ id: "a" }], { retention: 0 }],
      [[{ id: "a", options: { axis: { axis: "mood", side: "b" } } }], { axes: [{ id: "mood", value: -0.5 }] }],
      [[{ id: "a", options: { axis: { axis: "mood", side: "a" } } }], { axes: [{ id: "mood", value: 0 }] }],
    ]) {
      expect(minimaxH3CompositionError(audio(refModIds, composition))).toMatch(/contributing RefMod/);
    }
    expect(
      contributingRefModCount(
        audio([{ id: "a", options: { axis: { axis: "mood", side: "a" } } }, { id: "b", strength: 0.5 }], {
          axes: [{ id: "mood", value: -0.5 }],
          retention: "weak_reference",
        }),
      ),
    ).toBe(2);
    // Base still refuses every native reference, audio beside a RefMod included.
    expect(
      minimaxH3CompositionError({
        model: "minimax_h3",
        mode: "text_to_video",
        referenceAudioAssetIds: ["voice"],
        refModIds: [{ id: "a" }],
      }),
    ).toMatch(/base checkpoint/);
  });
});

const CONTINUITY_CASES = JSON.parse(
  readFileSync(
    resolve(dirname(fileURLToPath(import.meta.url)), "../../../tests/fixtures/h3_continuity_cases.json"),
    "utf8",
  ),
);

describe("MiniMax-H3 linked takes", () => {
  it.each(CONTINUITY_CASES)("$name", ({ payload, renderFrames, expected, errorContains }) => {
    const resolved = resolveMinimaxH3Continuity(payload, renderFrames);
    if (errorContains) {
      expect(resolved.error).toBeTruthy();
    } else {
      expect(resolved).toEqual({ settings: expected });
    }
  });

  it("requires the saved source's model, geometry, overlap and audio", () => {
    const source = {
      id: "take",
      type: "video",
      file: { width: 1344, height: 768 },
      recipe: { model: "minimax_h3", rawAdapterSettings: { minimaxH3Tier: "q8" } },
      h3Continuity: { version: 1, tailFrames: 22, windowFrames: 192, hasAudio: true },
    };
    const request = { source, model: "minimax_h3", settings: { audioHoldFrames: 0 } };
    expect(minimaxH3LinkedSourceError(request)).toBeNull();
    expect(minimaxH3LinkedSourceError({ ...request, model: "minimax_h3_ref" })).toContain("same MiniMax-H3 model");
    expect(minimaxH3LinkedResolution({ file: { width: 640, height: 384 } })).toBe("640x384");
    expect(minimaxH3LinkedSourceError({ ...request, source: { ...source, file: {} } })).toContain("no recorded resolution");
    expect(minimaxH3LinkedSourceError({ ...request, source: { ...source, recipe: { model: "minimax_h3" } } })).toContain("no recorded model tier");
    expect(minimaxH3LinkedSourceError({ ...request, settings: { overlapFrames: 39 } })).toContain("Reduce the overlap");
    const silent = { ...source, h3Continuity: { ...source.h3Continuity, hasAudio: false } };
    expect(minimaxH3LinkedSourceError({ ...request, source: silent })).toBeNull();
    expect(minimaxH3LinkedSourceError({ ...request, source: silent, settings: {} })).toContain("no saved audio");
    expect(minimaxH3LinkedSourceError({ ...request, source: null })).toContain("ordinary Extend");
  });
});

it("uses the original H3 scene tail only when a legacy closing plane is clean", () => {
  const scene = { id: "scene", h3Continuity: { version: 1, tailFrames: 22, hasSceneTail: false } };
  const settings = { protection: { scene: "replace", sceneAssetId: "scene", front: { frame: "tail" } } };
  const sources = { settings, compatibleAssets: [scene], videoAssets: [scene], steps: 4 };
  expect(minimaxH3AnchorAssetError(sources)).toBeNull();
  scene.h3Continuity.endAnchorAssetId = "held_end";
  expect(minimaxH3AnchorAssetError(sources)).toContain("held anchor");
  scene.h3Continuity.version = 2;
  scene.h3Continuity.hasSceneTail = true;
  expect(minimaxH3AnchorAssetError(sources)).toBeNull();
});
