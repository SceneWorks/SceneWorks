// SW-7481 — unit coverage for the Prompt Builder tile generator's pure logic and its resumable
// loop. Nothing here renders: the API is never contacted and `render` is a stub.
import { describe, expect, it } from "vitest";

import { PROMPT_BUILDER_CATALOG } from "../src/screens/promptBuilder/catalog.js";
import schema from "../../../packages/schemas/prompt-builder.schema.json";

import {
  BUNDLE_THRESHOLD_MB,
  countByStep,
  enumerateTiles,
  formatMarkdown,
  parseArgs,
  runTiles,
  selectTiles,
  summarize,
  tilePrompt,
  tilePublicPath,
  tileRelativePath,
} from "./generate-prompt-builder-tiles.mjs";

const IMAGE_PATTERN = new RegExp(schema.$defs.option.properties.image.pattern);
const quiet = { log() {}, warn() {}, error() {} };

describe("enumerateTiles on the shipped catalog", () => {
  const tiles = enumerateTiles(PROMPT_BUILDER_CATALOG);

  it("covers every non-style option exactly once and no style option", () => {
    const expected = PROMPT_BUILDER_CATALOG.steps
      .flatMap((step) => step.categories.flatMap((category) => category.options))
      .filter((option) => option.source.catalog !== "styles")
      .map((option) => option.id);
    expect(tiles.map((tile) => tile.optionId).sort()).toEqual([...expected].sort());
    expect(new Set(tiles.map((tile) => tile.path)).size).toBe(tiles.length);
    expect(tiles.some((tile) => tile.stepId === "style")).toBe(false);
  });

  it("gives every appearance entry a tile keyed by its existing id", () => {
    const appearance = tiles.filter((tile) => tile.source === "appearance");
    expect(appearance.length).toBeGreaterThan(0);
    for (const tile of appearance) {
      expect(tile.path).toBe(`appearance/${tile.optionId}.webp`);
    }
  });

  it("puts every tile at a public path the catalog schema accepts as an option image", () => {
    for (const tile of tiles) {
      expect(tilePublicPath(tile.path)).toMatch(IMAGE_PATTERN);
    }
  });

  it("makes the option phrase part of each tile prompt", () => {
    for (const tile of tiles) {
      const phrase = tile.phrase.replace(/[.!?]+$/, "").toLowerCase();
      expect(tile.prompt.toLowerCase()).toContain(phrase);
    }
  });
});

describe("tile path scheme and variants", () => {
  it("maps variant-free, per-variant and appearance tiles", () => {
    expect(tileRelativePath({ stepId: "pose", optionId: "pose-body-seated" })).toBe("pose/pose-body-seated.webp");
    expect(tileRelativePath({ stepId: "subject", optionId: "subject-age-thirties", variant: "man" })).toBe(
      "subject/man/subject-age-thirties.webp",
    );
    expect(tileRelativePath({ stepId: "camera-light", optionId: "film-x", appearance: true })).toBe(
      "appearance/film-x.webp",
    );
  });

  it("renders one tile per variant an option declares, on that variant's subject", () => {
    const catalog = {
      steps: [
        {
          id: "subject",
          categories: [
            {
              id: "subject-facial-hair",
              options: [
                {
                  id: "subject-facial-hair-beard",
                  phrase: "a full beard",
                  source: { catalog: "authored" },
                  variants: { man: { phrase: "a full, neatly trimmed beard" } },
                },
                {
                  id: "subject-age-thirties",
                  phrase: "in their thirties",
                  source: { catalog: "authored" },
                  variants: { man: { phrase: "a man in his thirties" }, woman: {}, person: {} },
                },
              ],
            },
          ],
        },
      ],
    };
    const tiles = enumerateTiles(catalog);
    expect(tiles.map((tile) => tile.path)).toEqual([
      "subject/man/subject-facial-hair-beard.webp",
      "subject/man/subject-age-thirties.webp",
      "subject/woman/subject-age-thirties.webp",
      "subject/person/subject-age-thirties.webp",
    ]);
    expect(tiles[0].prompt).toContain("of a man, a full, neatly trimmed beard");
    expect(tiles[2].prompt).toContain("of a woman, in their thirties");
    expect(tiles[3].prompt).toContain("of an adult person, in their thirties");
  });

  it("leaves an option alone when its image names another file, and keeps one already at its tile path", () => {
    const catalog = {
      steps: [
        {
          id: "pose",
          categories: [
            {
              id: "pose-body",
              options: [
                { id: "a", phrase: "standing", source: { catalog: "authored" }, image: "/prompt-builder/custom/a.png" },
                { id: "b", phrase: "sitting", source: { catalog: "authored" }, image: "/prompt-builder/pose/b.webp" },
              ],
            },
          ],
        },
      ],
    };
    expect(enumerateTiles(catalog).map((tile) => tile.optionId)).toEqual(["b"]);
  });
});

describe("tilePrompt", () => {
  it("frames people by category and keeps the setup fixed", () => {
    const hair = tilePrompt({ stepId: "subject", categoryId: "subject-hair", phrase: "full, springy curls" });
    expect(hair).toMatch(/^Head-and-shoulders portrait photograph of an adult person, full, springy curls\./);
    expect(hair).toContain("plain grey t-shirt");
    const outfit = tilePrompt({ stepId: "clothing", categoryId: "clothing-outfit", phrase: "wearing a yellow raincoat" });
    expect(outfit).toMatch(/^Full-body photograph/);
    expect(outfit).not.toContain("plain grey t-shirt");
  });

  it("renders environments empty and camera/light options on one reference scene", () => {
    expect(tilePrompt({ stepId: "environment", categoryId: "environment-setting", phrase: "in a quiet library" })).toContain(
      "empty scene in a quiet library, no people",
    );
    expect(tilePrompt({ stepId: "environment", categoryId: "environment-weather", phrase: "in light rain" })).toContain(
      "empty village square",
    );
    const a = tilePrompt({ stepId: "camera-light", categoryId: "camera-angle", phrase: "low camera angle looking up" });
    const b = tilePrompt({ stepId: "camera-light", categoryId: "camera-film", phrase: "Dense blues and reds." });
    expect(a.split(". ")[0]).toBe(b.split(". ")[0]);
    expect(a).toMatch(/Low camera angle looking up\.$/);
  });
});

describe("selectTiles", () => {
  const tiles = enumerateTiles(PROMPT_BUILDER_CATALOG);

  it("--sample spreads the pick over every step, deterministically", () => {
    const picked = selectTiles(tiles, { sample: 20 });
    expect(picked).toHaveLength(20);
    expect(selectTiles(tiles, { sample: 20 })).toEqual(picked);
    const steps = countByStep(picked);
    expect(Object.keys(steps).sort()).toEqual(Object.keys(countByStep(tiles)).sort());
    for (const count of Object.values(steps)) expect(count).toBe(4);
  });

  it("filters by step and by option id or tile key, then limits", () => {
    expect(selectTiles(tiles, { steps: ["environment"] }).every((tile) => tile.stepId === "environment")).toBe(true);
    expect(selectTiles(tiles, { ids: ["pose-body-seated", "appearance/film-kodak-portra-400"] }).map((t) => t.key)).toEqual([
      "pose/pose-body-seated",
      "appearance/film-kodak-portra-400",
    ]);
    expect(selectTiles(tiles, { limit: 3 })).toEqual(tiles.slice(0, 3));
  });
});

describe("runTiles (resumable loop, API stubbed)", () => {
  const tiles = enumerateTiles(PROMPT_BUILDER_CATALOG).slice(0, 4);

  it("skips existing tiles, records a tile that keeps failing and carries on", async () => {
    const rendered = [];
    const calls = new Map();
    const records = await runTiles(tiles, {
      out: "/out",
      exists: (path) => path === `/out/${tiles[0].path}`,
      sizeKB: () => 12.5,
      backoffMs: 0,
      log: quiet,
      render: async (tile) => {
        calls.set(tile.key, (calls.get(tile.key) ?? 0) + 1);
        if (tile.key === tiles[1].key) throw new Error("worker exploded");
        if (tile.key === tiles[2].key && calls.get(tile.key) === 1) throw new Error("transient");
        rendered.push(tile.key);
        return { kb: 20, seconds: 3 };
      },
    });
    expect(records.map((r) => r.status)).toEqual(["skipped", "failed", "rendered", "rendered"]);
    expect(records[0].kb).toBe(12.5);
    expect(records[1].error).toBe("worker exploded");
    expect(calls.get(tiles[0].key)).toBeUndefined();
    expect(calls.get(tiles[1].key)).toBe(3);
    expect(calls.get(tiles[2].key)).toBe(2);
    expect(rendered).toEqual([tiles[2].key, tiles[3].key]);
  });

  it("re-renders existing tiles with force", async () => {
    const records = await runTiles(tiles.slice(0, 1), {
      out: "/out",
      force: true,
      exists: () => true,
      log: quiet,
      render: async () => ({ kb: 9, seconds: 1 }),
    });
    expect(records[0].status).toBe("rendered");
  });
});

describe("summarize and formatMarkdown", () => {
  const records = [
    { key: "subject/a", stepId: "subject", status: "rendered", kb: 20, seconds: 40 },
    { key: "subject/b", stepId: "subject", status: "rendered", kb: 10, seconds: 4 },
    { key: "environment/c", stepId: "environment", status: "rendered", kb: 30, seconds: 6 },
    { key: "pose/d", stepId: "pose", status: "skipped", kb: 99 },
    { key: "pose/e", stepId: "pose", status: "failed", error: "x" },
  ];

  it("measures rendered tiles only and leaves the first (model-load) tile out of the warm mean", () => {
    const s = summarize(records, { catalogStepCounts: { subject: 100, environment: 10, pose: 50 } });
    expect([s.rendered, s.skipped, s.failed]).toEqual([3, 1, 1]);
    expect(s.meanKB).toBe(20);
    expect(s.firstTileSeconds).toBe(40);
    expect(s.warmMeanSeconds).toBe(5);
    expect(s.byStep.subject).toEqual({ rendered: 2, meanKB: 15, warmMeanSeconds: 4 });
    // Per-step weighting: 100*15 + 10*30 + 50*20 (pose unsampled → overall mean) KB.
    expect(s.projection.catalog.tiles).toBe(160);
    expect(s.projection.catalog.totalMB).toBe(Number(((100 * 15 + 10 * 30 + 50 * 20) / 1024).toFixed(2)));
    expect(s.projection.catalog.hours).toBe(Number(((100 * 4 + 10 * 6 + 50 * 5) / 3600).toFixed(2)));
    expect(s.projection.projectedTiles).toBeNull();
  });

  it("projects to --projected-tiles against the E24 threshold", () => {
    const s = summarize(records, { projectedTiles: 2500 });
    expect(s.projection.projectedTiles.totalMB).toBe(Number(((20 * 2500) / 1024).toFixed(2)));
    expect(s.projection.projectedTiles.withinBundleThreshold).toBe((20 * 2500) / 1024 <= BUNDLE_THRESHOLD_MB);
  });

  it("writes the per-tile numbers and the projection into the markdown", () => {
    const report = {
      sourceSha: "abc",
      host: { runnerName: "nax-macos-2", platform: "darwin", arch: "arm64", cpu: "M", memoryGiB: 128 },
      model: "z_image_turbo",
      seed: 1,
      size: 1024,
      tile: 256,
      encoder: { quality: 80, version: "1.6.0" },
      catalogTileCount: 160,
      catalogStepCounts: { subject: 100, environment: 10, pose: 50 },
      selection: { selectedTiles: 5 },
      tiles: records,
      summary: summarize(records, { catalogStepCounts: { subject: 100, environment: 10, pose: 50 }, projectedTiles: 2500 }),
    };
    const md = formatMarkdown(report);
    expect(md).toContain("| 1 | subject/a | rendered | 20 | 40 |");
    expect(md).toContain("Projection (whole current catalog, per-step means): 160 tiles");
    expect(md).toContain("Projection (--projected-tiles): 2500 tiles");
  });
});

describe("parseArgs", () => {
  it("applies defaults and resolves the API base and encoder from env", () => {
    const opts = parseArgs([], { SCENEWORKS_API_PORT: "9100", CWEBP: "/opt/bin/cwebp" });
    expect(opts).toMatchObject({
      model: "z_image_turbo",
      seed: 20240719,
      size: 1024,
      tile: 256,
      quality: 80,
      base: "http://127.0.0.1:9100",
      cwebp: "/opt/bin/cwebp",
      dryRun: false,
      force: false,
    });
    expect(opts.out.endsWith("apps/web/public/prompt-builder")).toBe(true);
  });

  it("parses selection, output and projection flags", () => {
    const opts = parseArgs(
      ["--steps", "subject, pose", "--ids", "a,b", "--sample", "20", "--limit", "5", "--projected-tiles", "2500", "--base", "http://h:1/", "--dry-run", "--force"],
      {},
    );
    expect(opts).toMatchObject({
      steps: ["subject", "pose"],
      ids: ["a", "b"],
      sample: 20,
      limit: 5,
      projectedTiles: 2500,
      base: "http://h:1",
      cwebp: "cwebp",
      dryRun: true,
      force: true,
    });
  });

  it("rejects unknown flags and bad numbers", () => {
    expect(() => parseArgs(["--nope"], {})).toThrow(/Unknown flag/);
    expect(() => parseArgs(["--sample", "0"], {})).toThrow(/--sample/);
    expect(() => parseArgs(["--quality", "101"], {})).toThrow(/--quality/);
  });
});

