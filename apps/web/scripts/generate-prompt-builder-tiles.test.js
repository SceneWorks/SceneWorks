// SW-7481 — unit coverage for the Prompt Builder tile generator's pure logic and its resumable
// loop. Nothing here renders: the API is never contacted and `render` is a stub.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

import { afterEach, describe, expect, it } from "vitest";

import { PROMPT_BUILDER_CATALOG, resolvePromptBuilderCatalog } from "../src/screens/promptBuilder/catalog.js";
import schema from "../../../packages/schemas/prompt-builder.schema.json";

import {
  BUNDLE_THRESHOLD_MB,
  countByStep,
  enumerateTiles,
  formatMarkdown,
  FRAMINGS,
  masterRelativePath,
  OPTION_FRAMING,
  parseArgs,
  PERSON_NEUTRAL,
  personFraming,
  progressLogger,
  removeStaleTemps,
  renderTimeoutMs,
  runTiles,
  seedCandidates,
  selectTiles,
  staleTiles,
  subjectWithPhrase,
  summarize,
  TILE_RERENDERS,
  tilePrompt,
  tilePublicPath,
  tileRelativePath,
  tileTempPath,
  writeTileAtomically,
} from "./generate-prompt-builder-tiles.mjs";

const IMAGE_PATTERN = new RegExp(schema.$defs.imagePath.pattern);
const quiet = { log() {}, warn() {}, error() {} };

describe("enumerateTiles on the shipped catalog", () => {
  const tiles = enumerateTiles(PROMPT_BUILDER_CATALOG);

  it("re-renders a listed tile with its own seed and extra sentence, and lists only catalog tiles", () => {
    const keys = new Set(enumerateTiles(PROMPT_BUILDER_CATALOG, { rerenders: {} }).map((tile) => tile.key));
    for (const [key, fix] of Object.entries(TILE_RERENDERS)) {
      expect([key, keys.has(key)]).toEqual([key, true]);
      expect(typeof fix.reason === "string" && fix.reason.trim().length > 0).toBe(true);
      // An entry changes the render, or records a tile that still fails after the last render
      // and ships as the best attempt.
      const changes = fix.seed !== undefined || Boolean(fix.append) || Boolean(fix.phrase);
      expect([key, changes || fix.reason.includes("Shipped as the best attempt")]).toEqual([key, true]);
    }
    const key = "subject/woman/subject-build-stocky";
    const plain = enumerateTiles(PROMPT_BUILDER_CATALOG, { rerenders: {} }).find((tile) => tile.key === key);
    const fixed = enumerateTiles(PROMPT_BUILDER_CATALOG, {
      rerenders: { [key]: { seed: 7, append: "Wide hips and a thick waist.", reason: "drawn slim" } },
    });
    expect(plain.seed).toBe(null);
    expect(fixed.find((tile) => tile.key === key)).toMatchObject({ seed: 7, prompt: `${plain.prompt} Wide hips and a thick waist.` });
    expect(fixed.filter((tile) => tile.seed !== null).map((tile) => tile.key)).toEqual([key]);
    // A re-render's phrase replaces the option's wording in that tile's prompt only.
    const holga = "appearance/camera-holga";
    const own = enumerateTiles(PROMPT_BUILDER_CATALOG, { rerenders: { [holga]: { phrase: "a toy-camera look", reason: "a ring" } } }).find(
      (tile) => tile.key === holga,
    );
    expect(own.phrase).toBe("a toy-camera look");
    expect(own.prompt).toMatch(/^A toy-camera look\. /);
  });

  it("covers every non-style option in every variant it exists in, and no style option", () => {
    const expected = PROMPT_BUILDER_CATALOG.steps.flatMap((step) =>
      step.categories.flatMap((category) =>
        category.options
          .filter((option) => option.source.catalog !== "styles")
          .flatMap((option) =>
            category.subjectVariants
              ? Object.keys(option.variants).map((variant) => `${option.id}@${variant}`)
              : [`${option.id}@-`],
          ),
      ),
    );
    expect(tiles.map((tile) => `${tile.optionId}@${tile.variant ?? "-"}`).sort()).toEqual([...expected].sort());
    expect(new Set(tiles.map((tile) => tile.path)).size).toBe(tiles.length);
    expect(tiles.some((tile) => tile.stepId === "style")).toBe(false);
  });

  it("shows every person tile fully clothed unless its category is the outfit itself", () => {
    const person = tiles.filter((tile) => ["subject", "pose", "clothing"].includes(tile.stepId));
    expect(person.length).toBeGreaterThan(0);
    for (const tile of person) {
      expect(tile.prompt.includes("Fully clothed")).toBe(personFraming(tile.categoryId) !== "outfit");
    }
  });

  it("leads every tile prompt with its option's phrase, and every person tile with an adult", () => {
    // A setting phrase is a place ("in a sunlit kitchen"), so it completes "an empty scene ...";
    // the SW-7481 sample rendered those as intended.
    for (const tile of tiles.filter((item) => item.categoryId !== "environment-setting")) {
      const phrase = tile.phrase.replace(/[.!?]+$/, "").toLowerCase();
      // At most the subject ("An adult person wearing ") comes before the phrase.
      expect([tile.key, tile.prompt.toLowerCase().indexOf(phrase)]).toEqual([tile.key, expect.toSatisfy((at) => at >= 0 && at <= 24)]);
      if (["subject", "pose", "clothing"].includes(tile.stepId)) {
        expect(tile.prompt).toMatch(/^An adult (?:man|woman|person)\b|^A (?:man|woman|person) (?:in|of|aged)\b/);
      }
    }
  });

  it("renders each variant of a variant category with that variant's own phrase", () => {
    const facialHair = tiles.filter((tile) => tile.optionId === "subject-facial-hair-stubble");
    expect(facialHair.map((tile) => tile.path)).toEqual([
      "subject/man/subject-facial-hair-stubble.webp",
      "subject/person/subject-facial-hair-stubble.webp",
    ]);
    const option = PROMPT_BUILDER_CATALOG.categoryById
      .get("subject-facial-hair")
      .options.find((item) => item.id === "subject-facial-hair-stubble");
    expect(facialHair[0].phrase).toBe(option.variants.man.phrase);
    expect(facialHair[0].prompt).toMatch(new RegExp(`^An adult man with ${option.variants.man.phrase}\\.`));
    expect(facialHair[1].prompt).toMatch(new RegExp(`^An adult person with ${option.variants.person.phrase}\\.`));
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

  // A manifest in the shipped shape (SW-7475), resolved by the real resolver.
  const form = (phrase, image) => ({ phrase, tag: phrase, ...(image ? { image } : {}) });
  const resolved = resolvePromptBuilderCatalog(
    {
      schemaVersion: 1,
      steps: [
        {
          id: "subject",
          title: "Subject",
          categories: [
            {
              id: "subject-facial-hair",
              title: "Facial hair",
              subjectVariants: true,
              options: [
                { id: "subject-facial-hair-beard", title: "Beard", variants: { man: form("a full beard"), person: form("a full beard") } },
                {
                  id: "subject-age-thirties",
                  title: "Thirties",
                  variants: {
                    man: form("a man in his thirties"),
                    woman: form("a woman in her thirties", "/prompt-builder/custom/thirties-woman.png"),
                    person: form("an adult in their thirties", "/prompt-builder/subject/person/subject-age-thirties.webp"),
                  },
                },
              ],
            },
          ],
        },
        {
          id: "environment",
          title: "Environment",
          categories: [
            {
              id: "environment-setting",
              title: "Setting",
              options: [{ id: "environment-setting-beach", title: "Beach", phrase: "on a beach", tag: "beach", image: "/prompt-builder/custom/beach.png" }],
            },
          ],
        },
      ],
    },
    { styleGroups: [], appearanceEntries: [] },
  );

  it("renders one tile per variant an option lists, from that variant's own phrase", () => {
    expect(resolved.problems).toEqual([]);
    const tiles = enumerateTiles(resolved);
    expect(tiles.map((tile) => tile.path)).toEqual([
      "subject/man/subject-facial-hair-beard.webp",
      "subject/person/subject-facial-hair-beard.webp",
      "subject/man/subject-age-thirties.webp",
      "subject/person/subject-age-thirties.webp",
    ]);
    expect(tiles[2].prompt).toMatch(/^A man in his thirties\. Head-and-shoulders portrait/);
    expect(tiles[3].prompt.startsWith(`An adult in their thirties. ${PERSON_NEUTRAL} Head-and-shoulders portrait`)).toBe(true);
  });

  it("refuses a variant-free category in a variant step rather than giving every variant one tile", () => {
    const shared = {
      steps: [{ id: "pose", categories: [{ id: "pose-gaze", options: [{ id: "up", phrase: "looking up", image: null }] }] }],
    };
    expect(() => enumerateTiles(shared)).toThrow(/pose-gaze in step pose does not depend on the subject variant/);
  });

  it("skips a variant tile only when that variant's own image names another file", () => {
    // woman points at a custom file → skipped; person points at its own tile path → kept; the
    // variant-free setting option points elsewhere → skipped.
    const keys = enumerateTiles(resolved).map((tile) => tile.key);
    expect(keys).not.toContain("subject/woman/subject-age-thirties");
    expect(keys).toContain("subject/person/subject-age-thirties");
    expect(keys.some((key) => key.includes("beach"))).toBe(false);
  });

  it("never lets an option-level image suppress the man and woman tiles", () => {
    const category = resolved.categoryById.get("subject-facial-hair");
    const option = category.options.find((item) => item.id === "subject-age-thirties");
    // An option-level image naming one file (here the person tile) must not skip man or woman.
    const withOptionImage = {
      steps: [
        {
          id: "subject",
          categories: [
            {
              ...category,
              options: [
                {
                  ...option,
                  image: "/prompt-builder/subject/person/subject-age-thirties.webp",
                  variants: { ...option.variants, woman: { ...option.variants.woman, image: null } },
                },
              ],
            },
          ],
        },
      ],
    };
    expect(enumerateTiles(withOptionImage).map((tile) => tile.key)).toEqual([
      "subject/man/subject-age-thirties",
      "subject/woman/subject-age-thirties",
      "subject/person/subject-age-thirties",
    ]);
  });
});

describe("tilePrompt", () => {
  const STUDIO = "Plain light-grey studio backdrop, soft even lighting, photorealistic, sharp focus.";

  it("leads with the option's phrase on the subject, then the category's framing, clothing and studio", () => {
    const stocky = tilePrompt({
      stepId: "subject",
      categoryId: "subject-build",
      phrase: "a short, solid, stocky build",
      variant: "woman",
    });
    expect(stocky).toBe(
      `An adult woman with a short, solid, stocky build. ${FRAMINGS.build.text.replace("{phrase}", "a short, solid, stocky build")} ${FRAMINGS.build.outfit} ${STUDIO}`,
    );
    // The arm framing names the tattoos again: without it the dev-Mac run drew a plain bare arm.
    const tattoos = tilePrompt({
      stepId: "subject",
      categoryId: "subject-skin-detail",
      optionId: "subject-skin-tattoos",
      phrase: "a sleeve of fine-line tattoos down one arm",
      variant: "man",
    });
    expect(tattoos).toContain("held relaxed at the side, showing a sleeve of fine-line tattoos down one arm, the dark tattoo ink");
    const hair = tilePrompt({ stepId: "subject", categoryId: "subject-hair", phrase: "full, springy curls" });
    expect(hair).toBe(
      `An adult person with full, springy curls. ${PERSON_NEUTRAL} ${FRAMINGS.portrait.text} ${FRAMINGS.portrait.outfit} ${STUDIO}`,
    );
    // Only a Person tile asks for an androgynous face; man and woman do not.
    for (const variant of ["man", "woman"]) {
      expect(tilePrompt({ stepId: "subject", categoryId: "subject-hair", phrase: "curls", variant })).not.toContain(PERSON_NEUTRAL);
    }
  });

  it("joins each phrase shape to the subject grammatically", () => {
    expect(subjectWithPhrase("subject", "an adult man", "a man in his early twenties")).toBe("a man in his early twenties");
    expect(subjectWithPhrase("subject", "an adult man", "of East Asian heritage")).toBe("an adult man of East Asian heritage");
    expect(subjectWithPhrase("pose", "an adult woman", "standing upright, her shoulders relaxed")).toBe(
      "an adult woman standing upright, her shoulders relaxed",
    );
    expect(subjectWithPhrase("pose", "an adult woman", "seen in side profile")).toBe("an adult woman seen in side profile");
    expect(subjectWithPhrase("pose", "an adult woman", "arms folded across the chest")).toBe(
      "an adult woman with arms folded across the chest",
    );
    expect(subjectWithPhrase("clothing", "an adult man", "white canvas sneakers")).toBe("an adult man wearing white canvas sneakers");
    expect(subjectWithPhrase("clothing", "an adult man", "wearing teal medical scrubs")).toBe("an adult man wearing teal medical scrubs");
  });

  it("frames each person category by its trait: head, close-up, whole body, hands or feet", () => {
    const expected = {
      portrait: [
        "subject-age",
        "subject-skin",
        "subject-hair",
        "subject-hair-colour",
        "subject-facial-hair",
        "subject-ethnicity",
        "pose-expression",
        "pose-gaze",
        "clothing-headwear",
        "clothing-eyewear",
      ],
      // Close-ups: these traits did not show at 256 px in a portrait or full length (SW-7482 review).
      mouth: ["subject-lips"],
      eyes: ["subject-eyes"],
      face: ["subject-skin-detail"],
      waist: ["clothing-belts"],
      bag: ["clothing-bags"],
      build: ["subject-build"],
      // Waist-up cut the head off every tile of the second SW-7482 sample, so there is none.
      fullBody: ["pose-body", "pose-orientation", "pose-hands", "pose-legs", "clothing-scarves"],
      outfit: ["clothing-outfit"],
      jewelry: ["clothing-jewelry"],
      hands: ["clothing-gloves", "clothing-watches"],
      feet: ["clothing-footwear"],
    };
    // An option whose trait sits elsewhere than its category's framing has its own.
    const byOption = {
      "subject-skin-tattoos": ["subject-skin-detail", "arm"],
      "clothing-jewelry-stud-earrings": ["clothing-jewelry", "ear"],
      "clothing-jewelry-hoop-earrings": ["clothing-jewelry", "ear"],
      "clothing-jewelry-nose-stud": ["clothing-jewelry", "nose"],
      "clothing-jewelry-signet-ring": ["clothing-jewelry", "hands"],
      "clothing-jewelry-stacked-rings": ["clothing-jewelry", "hands"],
      "clothing-jewelry-bangles": ["clothing-jewelry", "hands"],
      "clothing-jewelry-beaded-bracelet": ["clothing-jewelry", "hands"],
    };
    for (const [framing, categories] of Object.entries(expected)) {
      for (const categoryId of categories) expect([categoryId, personFraming(categoryId)]).toEqual([categoryId, framing]);
    }
    expect(Object.keys(OPTION_FRAMING).sort()).toEqual(Object.keys(byOption).sort());
    for (const [optionId, [categoryId, framing]] of Object.entries(byOption)) {
      expect([optionId, personFraming(categoryId, optionId)]).toEqual([optionId, framing]);
      expect(PROMPT_BUILDER_CATALOG.categoryById.get(categoryId).options.some((option) => option.id === optionId)).toBe(true);
    }
    expect(personFraming("clothing-jewelry", "clothing-jewelry-pearls")).toBe("jewelry");
    expect(tilePrompt({ stepId: "clothing", categoryId: "clothing-jewelry", optionId: "clothing-jewelry-nose-stud", phrase: "a tiny silver nose stud", variant: "woman" })).toContain(
      FRAMINGS.nose.text,
    );
    // Every framing that shows the head puts the whole head in frame with room above it; full
    // length also keeps the feet in. Below the shoulders the face is named, or the model crops it
    // off like a clothing mock-up (the first SW-7482 sample), and the figure wears no bare t-shirt.
    for (const name of ["portrait", "jewelry", "fullBody", "build", "outfit"]) {
      expect(FRAMINGS[name].text).toMatch(/above the top of the head|clear space above the head/);
    }
    for (const name of ["fullBody", "build", "outfit"]) {
      expect(FRAMINGS[name].text).toMatch(/from the top of the head to the feet, the face clearly visible/);
    }
    for (const name of ["fullBody", "build"]) expect(FRAMINGS[name].outfit).not.toMatch(/t-shirt/);
    expect(Object.keys(FRAMINGS).sort()).toEqual([...new Set([...Object.keys(expected), ...Object.values(byOption).map(([, framing]) => framing)])].sort());
    expect(FRAMINGS.build.text).toContain("{phrase}");
    // A frame that ends above the waist names no trousers (they pulled the SW-7481 sample's
    // portraits down to the torso).
    for (const name of ["portrait", "jewelry", "hands"]) expect(FRAMINGS[name].outfit).not.toMatch(/trousers/);
  });

  it("gives every person category of the shipped catalog a framing, and refuses one without", () => {
    for (const step of PROMPT_BUILDER_CATALOG.steps.filter((item) => ["subject", "pose", "clothing"].includes(item.id))) {
      for (const category of step.categories) expect(FRAMINGS[personFraming(category.id)]).toBeDefined();
    }
    expect(() => tilePrompt({ stepId: "pose", categoryId: "pose-new", phrase: "x" })).toThrow(/no tile framing.*pose-new/);
  });

  it("dresses every person fully clothed, except where the option is the outfit", () => {
    for (const variant of ["man", "woman", "person"]) {
      for (const categoryId of ["subject-build", "subject-age", "pose-body", "pose-expression", "clothing-footwear", "clothing-watches"]) {
        const stepId = categoryId.split("-")[0];
        expect(tilePrompt({ stepId, categoryId, phrase: "a lean frame", variant })).toContain("Fully clothed");
      }
    }
    const swimwear = tilePrompt({
      stepId: "clothing",
      categoryId: "clothing-outfit",
      phrase: "wearing a classic navy one-piece swimsuit",
      variant: "woman",
    });
    expect(swimwear).toBe(`An adult woman wearing a classic navy one-piece swimsuit. ${FRAMINGS.outfit.text} ${STUDIO}`);
    expect(swimwear).not.toContain("t-shirt");
  });

  it("leads environments and camera/light tiles with the option too", () => {
    expect(tilePrompt({ stepId: "environment", categoryId: "environment-setting", phrase: "in a quiet library" })).toContain(
      "empty scene in a quiet library, no people",
    );
    expect(tilePrompt({ stepId: "environment", categoryId: "environment-weather", phrase: "in light rain" })).toMatch(
      /^In light rain\. Wide photograph of an empty village square/,
    );
    const a = tilePrompt({ stepId: "camera-light", categoryId: "camera-shot-size", phrase: "extreme close-up on the face" });
    const b = tilePrompt({ stepId: "camera-light", categoryId: "camera-film", phrase: "Dense blues and reds." });
    expect(a).toMatch(/^Extreme close-up on the face\. Photograph of an adult person in a denim jacket standing still and facing the camera, the face clearly visible/);
    expect(a.slice(a.indexOf("Photograph"))).toBe(b.slice(b.indexOf("Photograph")));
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
    expect(
      selectTiles(tiles, {
        ids: ["pose-expression-laughing", "subject/woman/subject-age-young-adult", "appearance/film-kodak-portra-400"],
      }).map((t) => t.key),
    ).toEqual([
      "subject/woman/subject-age-young-adult",
      "pose/man/pose-expression-laughing",
      "pose/woman/pose-expression-laughing",
      "pose/person/pose-expression-laughing",
      "appearance/film-kodak-portra-400",
    ]);
    // An option id selects the tile of every variant the option exists in.
    expect(selectTiles(tiles, { ids: ["subject-facial-hair-stubble"] }).map((t) => t.variant)).toEqual(["man", "person"]);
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
      exists: (path) => path === join("/out", tiles[0].path),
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

  it("re-renders an existing tile listed as stale, and skips the rest", async () => {
    const records = await runTiles(tiles.slice(0, 2), {
      out: "/out",
      stale: new Set([tiles[1].key]),
      exists: () => true,
      sizeKB: () => 1,
      log: quiet,
      render: async () => ({ kb: 9, seconds: 1 }),
    });
    expect(records.map((record) => record.status)).toEqual(["skipped", "rendered"]);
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

  it("stops when the first tile to render still fails after its retries, passing each attempt number", async () => {
    const attempts = [];
    const records = await runTiles(tiles, {
      out: "/out",
      exists: (path) => path === join("/out", tiles[0].path),
      sizeKB: () => 12.5,
      backoffMs: 0,
      log: quiet,
      stopIfFirstRenderFails: true,
      render: async (tile, attempt) => {
        attempts.push([tile.key, attempt]);
        throw new Error("model never loaded");
      },
    });
    expect(records.map((r) => r.status)).toEqual(["skipped", "failed"]);
    expect(attempts).toEqual([
      [tiles[1].key, 1],
      [tiles[1].key, 2],
      [tiles[1].key, 3],
    ]);
  });

  it("keeps going past a failed tile once a tile has rendered", async () => {
    const records = await runTiles(tiles, {
      out: "/out",
      exists: () => false,
      backoffMs: 0,
      log: quiet,
      stopIfFirstRenderFails: true,
      render: async (tile) => {
        if (tile.key === tiles[1].key) throw new Error("one bad prompt");
        return { kb: 20, seconds: 3 };
      },
    });
    expect(records.map((r) => r.status)).toEqual(["rendered", "failed", "rendered", "rendered"]);
  });
});

describe("temp tiles (interrupted runs)", () => {
  let out;
  afterEach(() => {
    if (out) rmSync(out, { recursive: true, force: true });
  });

  it("writes through a hidden .tmp name that never matches *.webp", () => {
    out = mkdtempSync(join(tmpdir(), `pb-tiles-${process.pid}-`));
    const tile = join(out, "subject", "man", "subject-age-thirties.webp");
    expect(tileTempPath(tile)).toBe(join(out, "subject", "man", ".subject-age-thirties.webp.tmp"));
    expect(tileTempPath(tile).endsWith(".webp")).toBe(false);
    writeTileAtomically(tile, Buffer.from("RIFF"));
    expect(readdirSync(join(out, "subject", "man"))).toEqual(["subject-age-thirties.webp"]);
  });

  it("removes stale temp tiles under --out at startup and nothing else", () => {
    out = mkdtempSync(join(tmpdir(), `pb-tiles-${process.pid}-`));
    mkdirSync(join(out, "pose", "woman"), { recursive: true });
    mkdirSync(join(out, "appearance"), { recursive: true });
    const stale = [join(out, "pose", "woman", ".pose-body-seated.webp.tmp"), join(out, "appearance", ".film-x.webp.tmp")];
    const kept = [join(out, "pose", "woman", "pose-body-standing.webp"), join(out, "appearance", "notes.tmp")];
    for (const path of [...stale, ...kept]) writeFileSync(path, "x");
    expect(removeStaleTemps(out).sort()).toEqual([join("appearance", ".film-x.webp.tmp"), join("pose", "woman", ".pose-body-seated.webp.tmp")]);
    for (const path of stale) expect(existsSync(path)).toBe(false);
    for (const path of kept) expect(existsSync(path)).toBe(true);
    expect(removeStaleTemps(join(out, "missing"))).toEqual([]);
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

  it("projects to --projected-tiles at the unweighted overall means, against the E24 threshold", () => {
    const s = summarize(records, { projectedTiles: 2500 });
    expect(s.projection.projectedTiles.totalMB).toBe(Number(((20 * 2500) / 1024).toFixed(2)));
    expect(s.projection.projectedTiles.withinBundleThreshold).toBe((20 * 2500) / 1024 <= BUNDLE_THRESHOLD_MB);
    expect(s.projection.projectedByStep).toBeNull();
  });

  it("weights --projected-tiles-by-step by each step's measured means", () => {
    const byStep = { subject: 700, pose: 600, environment: 250 };
    const s = summarize(records, { projectedTilesByStep: byStep, projectedTiles: 1550 });
    // subject 15 KB / 4 s, environment 30 KB / 6 s, pose unsampled → overall 20 KB / 5 s.
    const kb = 700 * 15 + 600 * 20 + 250 * 30;
    expect(s.projection.projectedByStep).toEqual({
      tiles: 1550,
      totalMB: Number((kb / 1024).toFixed(2)),
      hours: Number(((700 * 4 + 600 * 5 + 250 * 6) / 3600).toFixed(2)),
      withinBundleThreshold: kb / 1024 <= BUNDLE_THRESHOLD_MB,
    });
    // Same total tile count, different answer: the unweighted line ignores the step mix.
    expect(s.projection.projectedTiles.totalMB).toBe(Number(((1550 * 20) / 1024).toFixed(2)));
    expect(s.projection.projectedByStep.totalMB).not.toBe(s.projection.projectedTiles.totalMB);
  });

  it("writes the per-tile numbers and the projection into the markdown", () => {
    const report = {
      sourceSha: "abc",
      host: { runnerName: "nax-macos-2", platform: "darwin", arch: "arm64", cpu: "M", memoryGiB: 128 },
      model: "z_image_turbo",
      seed: 1,
      size: 1024,
      tile: 256,
      encoder: { name: "@jsquash/webp", quality: 80, version: "1.5.0" },
      catalogTileCount: 160,
      catalogStepCounts: { subject: 100, environment: 10, pose: 50 },
      selection: { selectedTiles: 5 },
      tiles: records,
      summary: summarize(records, {
        catalogStepCounts: { subject: 100, environment: 10, pose: 50 },
        projectedTiles: 2500,
        projectedTilesByStep: { subject: 700, pose: 600 },
      }),
    };
    const md = formatMarkdown(report);
    expect(md).toContain("| 1 | subject/a | rendered | 20 | 40 |");
    expect(md).toContain("tile 256px WebP (@jsquash/webp 1.5.0, q80)");
    expect(md).toContain("Projection (whole current catalog, weighted by step): 160 tiles");
    expect(md).toContain("Projection (--projected-tiles-by-step, weighted by step): 1300 tiles");
    expect(md).toContain("Projection (--projected-tiles, unweighted overall means): 2500 tiles");
  });
});

describe("parseArgs", () => {
  it("applies defaults and resolves the API base from env", () => {
    const opts = parseArgs([], { SCENEWORKS_API_PORT: "9100" });
    expect(opts).toMatchObject({
      model: "z_image_turbo",
      seed: 20240719,
      size: 1024,
      tile: 256,
      quality: 80,
      base: "http://127.0.0.1:9100",
      projectedTilesByStep: null,
      dryRun: false,
      force: false,
    });
    expect(opts.out.endsWith(join("apps", "web", "public", "prompt-builder"))).toBe(true);
    expect(opts.masters).toBeUndefined();
  });

  it("renders seed candidates beside the tiles, never over them", () => {
    expect(parseArgs(["--candidates", "4", "--out", "c"], {}).candidates).toBe(4);
    // Without an explicit --out the candidates would land in the bundled tile folder.
    expect(() => parseArgs(["--candidates", "4"], {})).toThrow(/--candidates needs an explicit --out/);
    expect(() => parseArgs(["--candidate-ids", "a", "--out", "c"], {})).toThrow(/--candidate-ids needs --candidates/);
    expect(parseArgs(["--candidates", "2", "--candidate-ids", "a, b/c", "--out", "c"], {}).candidateIds).toEqual(["a", "b/c"]);
    const [plain, reseeded] = [
      { key: "pose/pose-legs-crossed", path: "pose/pose-legs-crossed.webp", seed: null },
      { key: "camera-light/camera-angle-low", path: "camera-light/camera-angle-low.webp", seed: 20240721 },
    ];
    expect(seedCandidates([plain], {})).toEqual([plain]);
    expect(seedCandidates([plain, reseeded], { candidates: 2, seed: 7 }).map((tile) => [tile.key, tile.seed, tile.path])).toEqual([
      ["pose/pose-legs-crossed@s8", 8, "candidates/pose/pose-legs-crossed.s8.webp"],
      ["pose/pose-legs-crossed@s9", 9, "candidates/pose/pose-legs-crossed.s9.webp"],
      ["camera-light/camera-angle-low@s20240722", 20240722, "candidates/camera-light/camera-angle-low.s20240722.webp"],
      ["camera-light/camera-angle-low@s20240723", 20240723, "candidates/camera-light/camera-angle-low.s20240723.webp"],
    ]);
    // With candidate ids, every tile renders and only the named ones (option id or key) get candidates.
    const lips = { key: "subject/man/subject-lips-full", optionId: "subject-lips-full", path: "subject/man/subject-lips-full.webp", seed: null };
    expect(
      seedCandidates([plain, reseeded, lips], { candidates: 1, candidateIds: ["subject-lips-full", "camera-light/camera-angle-low"], seed: 7 }).map(
        (tile) => tile.key,
      ),
    ).toEqual(["pose/pose-legs-crossed", "camera-light/camera-angle-low", "camera-light/camera-angle-low@s20240722", "subject/man/subject-lips-full", "subject/man/subject-lips-full@s8"]);
  });

  it("re-renders a resumed tile whose prompt or seed differs from the previous run's report", () => {
    const tiles = [
      { key: "a", prompt: "same", seed: null },
      { key: "b", prompt: "new wording", seed: null },
      { key: "c", prompt: "same", seed: 9 },
      { key: "d", prompt: "same", seed: null },
      { key: "e", prompt: "same", seed: null },
      { key: "f", prompt: "same", seed: null },
    ];
    const previous = {
      seed: 7,
      tiles: [
        { key: "a", prompt: "same", status: "rendered" },
        { key: "b", prompt: "old wording", status: "rendered" },
        { key: "c", prompt: "same", status: "skipped" },
        { key: "d", prompt: "same", seed: 8, status: "rendered" },
        { key: "e", prompt: "same", status: "failed" },
      ],
    };
    // a matches (both on the run seed 7); b changed wording; c and d changed seed; e failed; f is new.
    expect([...staleTiles(tiles, previous, { seed: 7 })].sort()).toEqual(["b", "c", "d", "e", "f"]);
    expect([...staleTiles(tiles.slice(0, 1), previous, { seed: 8 })]).toEqual(["a"]);
    expect(parseArgs(["--previous-report", "r.json"], {}).previousReport).toBe(resolve("r.json"));
  });

  it("takes a masters folder, whose files share the tile paths with .png", () => {
    expect(parseArgs(["--masters", "m"], {}).masters).toBe(resolve("m"));
    expect(masterRelativePath("subject/woman/subject-build-stocky.webp")).toBe("subject/woman/subject-build-stocky.png");
  });

  it("parses selection, output and projection flags", () => {
    const opts = parseArgs(
      [
        "--steps", "subject, pose", "--ids", "a,b", "--sample", "20", "--limit", "5", "--projected-tiles", "2500",
        "--projected-tiles-by-step", "subject=700, camera-light=150", "--base", "http://h:1/", "--dry-run", "--force",
      ],
      {},
    );
    expect(opts).toMatchObject({
      steps: ["subject", "pose"],
      ids: ["a", "b"],
      sample: 20,
      limit: 5,
      projectedTiles: 2500,
      projectedTilesByStep: { subject: 700, "camera-light": 150 },
      base: "http://h:1",
      dryRun: true,
      force: true,
    });
  });

  it("rejects unknown flags, the retired --cwebp, and bad numbers", () => {
    expect(() => parseArgs(["--nope"], {})).toThrow(/Unknown flag/);
    expect(() => parseArgs(["--cwebp", "/opt/bin/cwebp"], {})).toThrow(/Unknown flag/);
    expect(() => parseArgs(["--sample", "0"], {})).toThrow(/--sample/);
    expect(() => parseArgs(["--quality", "101"], {})).toThrow(/--quality/);
    expect(() => parseArgs(["--projected-tiles-by-step", "subject"], {})).toThrow(/<step>=<count>/);
    expect(() => parseArgs(["--projected-tiles-by-step", "subject=0"], {})).toThrow(/subject/);
    expect(() => parseArgs(["--first-tile-timeout", "0"], {})).toThrow(/--first-tile-timeout/);
    expect(() => parseArgs(["--tile-timeout", "ten"], {})).toThrow(/--tile-timeout/);
  });

  it("gives only the first attempt at the first tile (model load) the longer job time limit", () => {
    const defaults = parseArgs([], {});
    expect(defaults).toMatchObject({ firstTileTimeout: 2700, tileTimeout: 600, stallTimeout: 600, progressLog: null });
    expect(renderTimeoutMs(defaults, false)).toBe(2_700_000);
    expect(renderTimeoutMs(defaults, false, 1)).toBe(2_700_000);
    expect(renderTimeoutMs(defaults, false, 2)).toBe(600_000);
    expect(renderTimeoutMs(defaults, true, 1)).toBe(600_000);
    const custom = parseArgs(
      ["--first-tile-timeout", "3600", "--tile-timeout", "120", "--stall-timeout", "90", "--progress-log", "p.log"],
      {},
    );
    expect(renderTimeoutMs(custom, false)).toBe(3_600_000);
    expect(renderTimeoutMs(custom, true)).toBe(120_000);
    expect(custom.stallTimeout).toBe(90);
    expect(custom.progressLog.endsWith("p.log")).toBe(true);
  });

  it("writes timestamped progress lines to stdout and the progress log", () => {
    const written = [];
    const appended = [];
    const progress = progressLogger("/x/progress.log", {
      write: (line) => written.push(line),
      append: (file, text) => appended.push([file, text]),
      now: () => new Date("2026-12-09T17:40:05Z"),
    });
    progress("subject/man: submit");
    expect(written).toEqual(["[17:40:05Z] subject/man: submit"]);
    expect(appended).toEqual([["/x/progress.log", "[17:40:05Z] subject/man: submit\n"]]);
    const stdoutOnly = [];
    progressLogger(null, { write: (line) => stdoutOnly.push(line), append: () => expect.fail("no file") })("x");
    expect(stdoutOnly).toHaveLength(1);
  });
});

// SW-7479: Vite and Vitest load a JSON import without `with { type: "json" }`; plain Node, which
// runs this CLI, refuses it (ERR_IMPORT_ATTRIBUTE_MISSING). Load the script's whole module graph
// (catalog.js, styleCatalog.js and their JSON) in a real Node child process so that cannot hide.
describe("the generator under plain Node", () => {
  it("loads its module graph and prints --help", () => {
    // Vitest runs from apps/web, and under jsdom import.meta.url is not a file: URL.
    const script = resolve(process.cwd(), "scripts/generate-prompt-builder-tiles.mjs");
    const result = spawnSync(process.execPath, [script, "--help"], { encoding: "utf8", timeout: 30_000 });
    expect(result.stderr).not.toMatch(/ERR_IMPORT_ATTRIBUTE_MISSING/);
    expect(result.status).toBe(0);
    expect(result.stdout).toMatch(/^generate-prompt-builder-tiles/);
  });
});

