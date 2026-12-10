// SW-7481 (feature SW-F401, requirement E23) — render one Prompt Builder preview tile per option
// and subject variant through the local rust-api, the same way generate-style-thumbnails.mjs
// renders the Style picker thumbnails (and through the same client, lib/rust-api-image-client.mjs).
//
// WHAT IT RENDERS. Every option the shipped catalog declares — the manifest
// config/manifests/builtin.prompt-builder.json resolved by
// apps/web/src/screens/promptBuilder/catalog.js — except Style options, which already have
// thumbnails in apps/web/public/style-thumbs. Appearance entries (builtin.appearance.json, the
// Camera and light step's camera/film/look/lighting references) get a tile here too. A tile whose
// catalog `image` already points somewhere other than its tile path below is left alone. The
// script reads whatever the manifest declares, so the full catalog (SW-7480) needs no change here.
//
// TILE PATH SCHEME (relative to --out, default apps/web/public/prompt-builder; the app serves it
// as /prompt-builder/..., which is what an option's `image` field holds — see the schema pattern
// in packages/schemas/prompt-builder.schema.json, which allows no dots in the stem):
//
//   <step>/<option-id>.webp            an option that does not depend on the subject variant
//   <step>/<variant>/<option-id>.webp  one tile per subject variant (man | woman | person) an
//                                      option of a `subjectVariants` category exists in (E7)
//   appearance/<entry-id>.webp         a builtin.appearance.json entry, keyed by its existing id
//                                      whatever step references it (E21)
//
// VARIANTS. Every authored Subject, Pose and Clothing category has `subjectVariants` (the resolver
// reports one that does not, SW-7482), and the resolver keeps each option as
// `{ id, title, variants: { man|woman|person: { phrase, tag, negative, image } } }` listing only
// the variants it exists in (SW-7475). Each listed variant renders its own tile from its own
// phrase on that variant's subject (SUBJECT_NOUNS); the tile is skipped only when that variant's
// own `image` names another file — never because of an option-level image. A Person tile also
// asks for an androgynous face (PERSON_NEUTRAL): "an adult person" alone drew a man nearly every
// time. Style, Environment and Camera and light options render once, with no variant.
//
// SUBJECT PROMPTS. Each tile's prompt leads with the option's own phrase, so the trait it shows
// dominates, then a fixed setup, so the option is the only thing that changes between tiles of a
// category (tilePrompt):
//   - Subject / Pose / Clothing: an adult man, woman or person with the phrase, framed by the
//     category's entry in CATEGORY_FRAMING, or the option's in OPTION_FRAMING (head-and-shoulders
//     for face and head traits; close-ups of the mouth, eyes, face, ear, nose, arm, waist or the
//     bag where a small trait would not show at 256 px; full length, with the face named, for
//     build, body and hand poses, outfits and scarves; the hands or feet for gloves, watches,
//     rings, bracelets and footwear), in a plain grey studio. Every tile says "fully clothed" and wears neutral clothing that fits its framing,
//     except an outfit tile, where the option is the outfit (a modest full-length shot).
//   - Environment: the setting as an empty scene, or time-of-day / weather on a fixed empty square;
//   - Camera and light (shot size, angle, camera, film, look, lighting): the option, then one fixed
//     reference scene with a person facing the camera.
// Every tile uses the same --seed and z_image_turbo's own defaults (steps, guidance) at --size,
// except a tile listed in prompt-builder-tile-rerenders.json: one that failed the content or framing
// check gets its own seed, an extra prompt sentence and/or its own wording of the phrase there,
// with the reason (TILE_RERENDERS).
//
// A TILE'S LASTING SOURCE is its prompt and seed, not a stored image: rendering the same prompt at
// the same seed gives a byte-identical tile (SW-7482 re-rendered 60 tiles and compared them), so
// the lossless masters a CI run keeps (30-day artifact retention) are a convenience, and any tile
// can be re-made from this file, the catalog and prompt-builder-tile-rerenders.json.
// No negative prompt is sent: z_image_turbo honours one only with classifier-free guidance on, and
// at its default guidance 0 the worker refuses a non-empty negative (image_jobs/lane_controls.rs),
// so content safety rests on the positive wording above.
//
// ENCODER. Tiles are 256 px WebP. The PNG the API returns is decoded, resized (lanczos3) and
// encoded in-process by WebAssembly codecs (lib/webp-tile-encoder.mjs: @jsquash/png, /resize and
// /webp, apps/web devDependencies), so every host takes the same code path and needs no image
// tool; an encoder that cannot load fails before any render. Each tile is written to a hidden
// `.<name>.webp.tmp` beside it and renamed, so an interrupted run never leaves a partial `*.webp`
// that the resume rule would skip; leftover temp files under --out are removed at start.
//
// TIME LIMITS. The first attempt at the first tile to render may take up to --first-tile-timeout
// (default 2700 s): it pays for the worker's first load of the model, including verifying its files
// on a host that has not yet verified them. Every other attempt gets --tile-timeout (default 600 s).
// A job whose status, progress, stage and message stop changing for --stall-timeout (default 600 s)
// fails early. A job that fails, runs out of time or stalls is cancelled through the API and
// reported with its whole snapshot. If the first tile still fails after its retries, the run stops:
// the model never rendered, so the remaining tiles would only repeat the same wait.
//
// PROGRESS. Every 60 s while a job runs, and at each tile's start and end, a timestamped line goes
// to stdout and, with --progress-log <file>, is appended to that file.
//
// RESUMABLE. An existing tile is skipped unless --force. With --previous-report <report.json> (the
// report of the run whose tiles seeded --out), an existing tile is skipped only when that report
// rendered or kept it with the same prompt and seed; any other is rendered again (staleTiles). Each
// tile retries 3 times and a failure is recorded and skipped; the run continues and exits 1 at the
// end if anything failed.
//
// SEED CANDIDATES. --candidates N renders a selected tile at the N seeds after its own, under
// candidates/ as `<tile path>.s<seed>.webp`, for a person to pick one and record its seed; with
// --candidate-ids only those tiles get candidates, and every selected tile is rendered as well.
// --candidates needs an explicit --out, so candidates never land in the bundled tile folder.
//
// MEASUREMENT REPORT (--report <file.json>, plus <file>.md beside it). Rewritten after every tile:
// per-tile KB and seconds (submit to tile written, plus the job's own started→completed time),
// model, seed, source SHA and host, and projections of the total size and render time against the
// 50 MB bundle threshold of E24: to the whole current catalog and to --projected-tiles-by-step
// (e.g. subject=700,pose=600), both weighting each step's measured means by its tile count, and
// to --projected-tiles (one total at the unweighted overall means).
//
// Usage (from apps/web):
//   npm run gen:prompt-builder-tiles -- --dry-run                    # list every tile + payload
//   npm run gen:prompt-builder-tiles -- --dry-run --sample 20       # the 20-tile measurement set
//   npm run gen:prompt-builder-tiles -- --sample 20 --report /tmp/r.json
//   npm run gen:prompt-builder-tiles -- --steps subject,pose --project <projectId>
//
// The rust-api base URL resolves exactly like generate-style-thumbnails.mjs: --base, else
// http://{--host|SCENEWORKS_API_HOST|127.0.0.1}:{--port|SCENEWORKS_API_PORT|8000}.

import { execFileSync } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { cpus, totalmem } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { PROMPT_BUILDER_CATALOG, SUBJECT_VARIANTS, VARIANT_STEP_IDS } from "../src/screens/promptBuilder/catalog.js";
import {
  assertApiReachable,
  buildJobPayload,
  jobProgressLine,
  createScratchProject,
  parsePort,
  renderImage,
  resolveBaseUrl,
  shouldSkip,
  withRetries,
} from "./lib/rust-api-image-client.mjs";
import { loadTileEncoder, WEBP_METHOD, webpSize } from "./lib/webp-tile-encoder.mjs";
import tileRerenders from "./prompt-builder-tile-rerenders.json" with { type: "json" };

// Repo root (this file lives at apps/web/scripts/). Under Vitest import.meta.url is not a file:
// URL, so fall back to the CWD (apps/web) → repo root; tests never use the default paths.
const REPO_ROOT = (() => {
  try {
    return fileURLToPath(new URL("../../../", import.meta.url));
  } catch {
    return resolve(process.cwd(), "..", "..");
  }
})();

/** Steps whose categories may depend on the subject variant (E7); their tiles show a person. */
export const VARIANT_STEPS = new Set(VARIANT_STEP_IDS);

/** Subject wording per variant; `person` is the gender-neutral default for variant-free options. */
export const SUBJECT_NOUNS = Object.freeze({
  person: "an adult person",
  man: "an adult man",
  woman: "an adult woman",
});
export const DEFAULT_VARIANT = "person";
/**
 * Said right after the subject on every Person tile of a variant step: "an adult person" alone drew
 * a man in about 55 of 57 tiles (SW-7482 review), so the Person tiles read as male, not neutral.
 */
export const PERSON_NEUTRAL = "The person is androgynous, with a face that reads as neither clearly a man nor a woman.";

/**
 * How a person tile is framed, and what neutral clothing it wears (`outfit`, null where the option
 * is the outfit). The SW-7481 sample cropped the top of the head off most person tiles: a framing
 * that only said "portrait" or "full-body" and an outfit that named trousers pulled the frame down
 * to the torso. So every framing that shows the head says where the frame's top edge is, and a
 * framing that ends above the waist dresses the person in a t-shirt only.
 */
export const FRAMINGS = Object.freeze({
  portrait: {
    text: "Head-and-shoulders portrait photograph, centred, framed from just above the top of the head down to the upper chest, the whole head and hair in frame with clear space above the head.",
    outfit: "Fully clothed in a plain grey crew-neck t-shirt.",
  },
  jewelry: {
    text: "Close portrait photograph, centred, framed from just above the top of the head down to the chest, the whole face and head in frame, one hand resting lightly at the collarbone.",
    outfit: "Fully clothed in a plain grey crew-neck t-shirt.",
  },
  hands: {
    text: "Close-up photograph of the hands and forearms, held in front of the body.",
    outfit: "Fully clothed in a plain grey crew-neck t-shirt.",
  },
  feet: {
    text: "Close-up photograph of the lower legs and feet, standing on the studio floor.",
    outfit: "Fully clothed in dark full-length trousers.",
  },
  // The first SW-7482 sample cut the head off most waist-up and full-length tiles: a figure in a
  // plain t-shirt on grey reads as a headless clothing mock-up. Naming the face and the distance, in
  // a sweater, kept the head on 13 of 16 full-length tiles of the second sample; a waist-up framing
  // still cut it off on all 5, so hand poses, scarves and belts are shown full length too.
  fullBody: {
    text: "Full-length photograph taken from a distance, centred, the whole person in frame from the top of the head to the feet, the face clearly visible, with clear space above the head and below the feet.",
    outfit: "Fully clothed in a plain grey sweater and dark full-length trousers.",
  },
  // A lone figure on grey hides its build (the sample's stocky woman came out slim), so the build
  // framing names the trait a second time and dresses it in fitted clothes. {phrase} is the option's.
  build: {
    text: "Full-length photograph taken from a distance, centred, the whole person in frame from the top of the head to the feet, the face clearly visible, with clear space above the head and below the feet, the body shape plain to see: {phrase}.",
    outfit: "Fully clothed in a fitted plain grey sweater and fitted dark full-length trousers.",
  },
  outfit: {
    text: "Full-length photograph taken from a distance, centred, a relaxed natural standing pose, the whole person in frame from the top of the head to the feet, the face clearly visible, with clear space above the head and below the feet.",
    outfit: null,
  },
  // Close-ups (SW-7482 review): at 256 px a head-and-shoulders or full-length tile hid small traits
  // (lip shapes, eye colours, a beauty mark, a nose stud, a chain belt), so these frame the trait.
  mouth: {
    text: "Extreme close-up photograph of the lower face, framed from just below the nose to the chin, centred on the mouth, the lips sharp and filling the frame.",
    outfit: "Fully clothed in a plain grey crew-neck t-shirt.",
  },
  eyes: {
    text: "Extreme close-up photograph of the eyes, framed from the eyebrows to the bridge of the nose, both eyes open, sharp and looking into the camera, the colour of the irises clearly visible.",
    outfit: "Fully clothed in a plain grey crew-neck t-shirt.",
  },
  face: {
    text: "Close-up photograph of the face, framed from the hairline to the chin, facing the camera, the skin of the cheeks and forehead sharp and clearly visible in fine detail.",
    outfit: "Fully clothed in a plain grey crew-neck t-shirt.",
  },
  // The first dev-Mac run showed a plain bare arm on all three tattoo tiles: the arm framing never
  // named the tattoos, so like the build framing it names the trait again. {phrase} is the option's.
  arm: {
    text: "Close-up photograph of one bare arm from the shoulder to the hand, held relaxed at the side, showing {phrase}, the dark tattoo ink sharp and clearly visible on the skin.",
    outfit: "Fully clothed in a plain grey short-sleeved t-shirt.",
  },
  ear: {
    text: "Close-up photograph of the side of the head in profile, centred on the ear, the hair tucked back behind the ear, the earlobe sharp and clearly visible.",
    outfit: "Fully clothed in a plain grey crew-neck t-shirt.",
  },
  nose: {
    text: "Close-up photograph of the face, framed from the eyebrows to the mouth, centred on the nose, the nose sharp and clearly visible.",
    outfit: "Fully clothed in a plain grey crew-neck t-shirt.",
  },
  waist: {
    text: "Photograph of the body from the chest to the knees, centred on the waist, the belt fully visible at the waistband.",
    outfit: "Fully clothed in a plain grey t-shirt tucked into dark full-length trousers, so the whole waistband shows.",
  },
  bag: {
    text: "Photograph of the body from the shoulders to the knees, centred, the bag clearly visible against the body.",
    outfit: "Fully clothed in a plain grey sweater and dark full-length trousers.",
  },
});

/**
 * The framing of every person category (Subject, Pose and Clothing), by category id: the trait
 * decides it, so every option of a category shares one framing unless OPTION_FRAMING names the
 * option. Face and head traits are head-and-shoulders; lips, eyes and skin detail are close-ups of
 * the mouth, eyes and face; belts the waist and bags the body from shoulders to knees; body traits,
 * hand poses, outfits and scarves are full length; gloves and watches are close-ups of the hands
 * and footwear of the feet. A category missing here is refused (personFraming), so a new catalog
 * category has to be given a framing rather than falling back to a guess.
 */
export const CATEGORY_FRAMING = Object.freeze({
  "subject-age": "portrait",
  "subject-build": "build",
  "subject-skin": "portrait",
  "subject-skin-detail": "face",
  "subject-hair": "portrait",
  "subject-hair-colour": "portrait",
  "subject-facial-hair": "portrait",
  "subject-eyes": "eyes",
  "subject-lips": "mouth",
  "subject-ethnicity": "portrait",
  "pose-body": "fullBody",
  "pose-expression": "portrait",
  "pose-orientation": "fullBody",
  "pose-gaze": "portrait",
  "pose-hands": "fullBody",
  "pose-legs": "fullBody",
  "clothing-outfit": "outfit",
  "clothing-footwear": "feet",
  "clothing-headwear": "portrait",
  "clothing-eyewear": "portrait",
  "clothing-jewelry": "jewelry",
  "clothing-bags": "bag",
  "clothing-gloves": "hands",
  "clothing-scarves": "fullBody",
  "clothing-belts": "waist",
  "clothing-watches": "hands",
});

/**
 * Options whose trait sits somewhere other than their category's framing shows: a tattoo sleeve on
 * the arm (skin detail is a face close-up), earrings at the ear, a nose stud at the nose, and rings
 * and bracelets on the hands (jewellery is otherwise a necklace portrait).
 */
export const OPTION_FRAMING = Object.freeze({
  "subject-skin-tattoos": "arm",
  "clothing-jewelry-stud-earrings": "ear",
  "clothing-jewelry-hoop-earrings": "ear",
  "clothing-jewelry-nose-stud": "nose",
  "clothing-jewelry-signet-ring": "hands",
  "clothing-jewelry-stacked-rings": "hands",
  "clothing-jewelry-bangles": "hands",
  "clothing-jewelry-beaded-bracelet": "hands",
});

/**
 * The framing name of a person tile: the option's own (OPTION_FRAMING), else its category's;
 * throws for a category with none (see CATEGORY_FRAMING).
 */
export function personFraming(categoryId, optionId = null) {
  const name = CATEGORY_FRAMING[categoryId];
  if (!name) throw new Error(`no tile framing for person category "${categoryId}": add it to CATEGORY_FRAMING`);
  return (optionId && OPTION_FRAMING[optionId]) || name;
}

const STUDIO = "Plain light-grey studio backdrop, soft even lighting, photorealistic, sharp focus.";
const EMPTY_SQUARE = "Wide photograph of an empty village square with a stone fountain and leafy trees, no people";
const REFERENCE_SCENE =
  "Photograph of an adult person in a denim jacket standing still and facing the camera, the face clearly visible, a red bicycle parked beside them on a quiet tree-lined street";

/** Capitalize the first letter and make sure the text ends with sentence punctuation. */
function sentence(text) {
  const t = String(text ?? "").trim();
  if (!t) return "";
  const capped = t[0].toUpperCase() + t.slice(1);
  return /[.!?]$/.test(capped) ? capped : `${capped}.`;
}

// A phrase that already names the subject ("a woman in her early twenties").
const NAMES_SUBJECT = /^(?:a|an)\s+(?:adult|man|woman|person)\b/i;
// A phrase that follows the noun directly: a participle ("standing upright", "seen in profile",
// "crouched low"), "of ... heritage", or the clothing step's "wearing ...".
const FOLLOWS_NOUN = /^(?:\w+ing|seen|caught|turned|crouched|of)\b/i;

/**
 * The tile's subject with the option's phrase: "an adult woman with a short, solid, stocky build",
 * "an adult man standing upright", "a woman in her early twenties", "an adult person wearing white
 * canvas sneakers". Pure.
 */
export function subjectWithPhrase(stepId, noun, text) {
  if (NAMES_SUBJECT.test(text)) return text;
  if (stepId === "clothing") return /^wearing\b/i.test(text) ? `${noun} ${text}` : `${noun} wearing ${text}`;
  return FOLLOWS_NOUN.test(text) ? `${noun} ${text}` : `${noun} with ${text}`;
}

/**
 * The image prompt for one tile. Every prompt leads with the option's own phrase, so the trait the
 * tile illustrates dominates; the fixed setup follows it:
 *   - Subject / Pose / Clothing: the subject with the phrase, then the category's framing
 *     (CATEGORY_FRAMING), the neutral clothing that framing wears (none where the option is the
 *     outfit) and the plain grey studio;
 *   - Environment: a setting as an empty scene, or time of day / weather on a fixed empty square;
 *   - Camera and light: the option, then one fixed reference scene with a person facing the camera.
 * Pure; `variant` picks the subject wording, and `optionId` an option's own framing (OPTION_FRAMING).
 */
export function tilePrompt({ stepId, categoryId, optionId = null, phrase, variant }) {
  const noun = SUBJECT_NOUNS[variant ?? DEFAULT_VARIANT] ?? SUBJECT_NOUNS[DEFAULT_VARIANT];
  const text = String(phrase ?? "").trim().replace(/[.!?]+$/, "");
  if (VARIANT_STEPS.has(stepId)) {
    const framing = FRAMINGS[personFraming(categoryId, optionId)];
    const setup = framing.text.replace("{phrase}", text);
    const neutral = (variant ?? DEFAULT_VARIANT) === "person" ? PERSON_NEUTRAL : null;
    return [sentence(subjectWithPhrase(stepId, noun, text)), neutral, setup, framing.outfit, STUDIO].filter(Boolean).join(" ");
  }
  if (stepId === "environment") {
    if (/-(?:time|weather|season)\b/.test(categoryId)) {
      return `${sentence(text)} ${sentence(EMPTY_SQUARE)} Photorealistic.`;
    }
    return `${sentence(`wide photograph of an empty scene ${text}, no people`)} Natural light, photorealistic.`;
  }
  if (stepId === "camera-light") {
    return `${sentence(text)} ${sentence(REFERENCE_SCENE)}`;
  }
  return `${sentence(text)} Photorealistic.`;
}

/**
 * The tiles one resolved option needs, as `[{ variant, phrase, image }]`: one per variant it exists
 * in (SUBJECT_VARIANTS order) when its category depends on the subject variant, else one with
 * `variant: null`. A variant tile's `image` is that variant's own only: an option-level image (the
 * schema allows none on a variant option, and the resolver drops one) would name a single file for
 * all variants, so falling back to it would suppress the other variants' tiles.
 */
function optionForms(stepId, category, option) {
  if (!category.subjectVariants) {
    // A variant step's tiles are per variant (SW-7482): a variant-free category there would give
    // every variant one shared tile, so it is refused rather than rendered once.
    if (VARIANT_STEPS.has(stepId)) throw new Error(`category ${category.id} in step ${stepId} does not depend on the subject variant`);
    return [{ variant: null, phrase: option.phrase, image: option.image ?? null }];
  }
  return SUBJECT_VARIANTS.filter((variant) => option.variants?.[variant]).map((variant) => {
    const form = option.variants[variant];
    return { variant, phrase: form.phrase, image: form.image ?? null };
  });
}

/**
 * The per-tile re-renders (prompt-builder-tile-rerenders.json), by tile key:
 * `{ seed?, phrase?, append?, reason }` — `phrase` replaces the option's phrase in the tile prompt
 * only (never the catalog's wording). A key that names no catalog tile is refused by the generator
 * test.
 */
export const TILE_RERENDERS = Object.freeze(tileRerenders.tiles ?? {});

/** Tile path relative to --out (see TILE PATH SCHEME). */
export function tileRelativePath({ stepId, optionId, variant, appearance }) {
  if (appearance) return `appearance/${optionId}.webp`;
  return variant ? `${stepId}/${variant}/${optionId}.webp` : `${stepId}/${optionId}.webp`;
}

/** A tile's lossless master, relative to --masters: the tile path with .png for .webp. */
export function masterRelativePath(tilePath) {
  return tilePath.replace(/\.webp$/, ".png");
}

/** The URL path the app serves a tile at — the value an option's catalog `image` holds. */
export function tilePublicPath(relativePath) {
  return `/prompt-builder/${relativePath}`;
}

/**
 * Every tile the resolved catalog needs, in catalog order: one per authored option (or one per
 * variant it exists in) and one per appearance entry. Style options are excluded (they use the
 * existing style thumbnails), and so is an option whose `image` already names a different file.
 * Each tile is `{ key, stepId, categoryId, optionId, variant, source, phrase, prompt, path, seed }`;
 * `seed` is null unless `rerenders` (TILE_RERENDERS by default) gives the tile its own, a
 * re-render's `phrase` stands in for the option's (and is the tile's `phrase`), and its `append`
 * sentence ends the prompt.
 */
export function enumerateTiles(catalog, { rerenders = TILE_RERENDERS } = {}) {
  const tiles = [];
  const seen = new Set();
  for (const step of catalog.steps) {
    for (const category of step.categories) {
      for (const option of category.options) {
        const sourceCatalog = option.source?.catalog ?? "authored";
        if (sourceCatalog === "styles") continue;
        const appearance = sourceCatalog === "appearance";
        for (const { variant, phrase: catalogPhrase, image } of optionForms(step.id, category, option)) {
          const path = tileRelativePath({ stepId: step.id, optionId: option.id, variant, appearance });
          if (image && image !== tilePublicPath(path)) continue;
          if (seen.has(path)) continue;
          seen.add(path);
          const key = path.replace(/\.webp$/, "");
          const rerender = rerenders[key];
          const phrase = rerender?.phrase ?? catalogPhrase;
          const prompt = tilePrompt({ stepId: step.id, categoryId: category.id, optionId: option.id, phrase, variant });
          tiles.push({
            key,
            stepId: step.id,
            categoryId: category.id,
            optionId: option.id,
            variant,
            source: sourceCatalog,
            phrase,
            prompt: rerender?.append ? `${prompt} ${rerender.append.trim()}` : prompt,
            path,
            seed: rerender?.seed ?? null,
          });
        }
      }
    }
  }
  return tiles;
}

/**
 * With `candidates` = N, a tile gets N renders at the N seeds after its own (the re-render seed or
 * --seed), written under candidates/ as `<tile path>.s<seed>.webp` and never over the tile itself;
 * a person then picks one and records its seed in prompt-builder-tile-rerenders.json (SW-7482).
 * Without `candidateIds` every selected tile is replaced by its candidates (its own seed is the
 * render being replaced); with them, only the tiles they match (option id or tile key) get
 * candidates, after the tile itself, and every other tile is kept as it is. Without `candidates`
 * the tiles are returned unchanged.
 */
export function seedCandidates(tiles, { candidates = null, candidateIds = null, seed = DEFAULTS.seed } = {}) {
  if (!candidates) return tiles;
  const wanted = candidateIds?.length ? new Set(candidateIds) : null;
  const candidatesOf = (tile) =>
    Array.from({ length: candidates }, (_, k) => {
      const candidateSeed = (tile.seed ?? seed) + 1 + k;
      return {
        ...tile,
        key: `${tile.key}@s${candidateSeed}`,
        seed: candidateSeed,
        path: `candidates/${tile.path.replace(/\.webp$/, `.s${candidateSeed}.webp`)}`,
      };
    });
  if (!wanted) return tiles.flatMap(candidatesOf);
  return tiles.flatMap((tile) => (wanted.has(tile.optionId) || wanted.has(tile.key) ? [tile, ...candidatesOf(tile)] : [tile]));
}

/**
 * The keys of the tiles a resumed run must render again although their file exists: those the
 * previous run's report (`previous`, the report.json of the run whose tiles seeded --out) did not
 * render or keep, or kept with another prompt or seed than the tile has now. A record's seed is its
 * own, else that report's run-wide seed; a tile's is its own, else `seed`.
 */
export function staleTiles(tiles, previous, { seed = DEFAULTS.seed } = {}) {
  const records = new Map(
    (previous?.tiles ?? []).filter((record) => record.status === "rendered" || record.status === "skipped").map((record) => [record.key, record]),
  );
  const stale = new Set();
  for (const tile of tiles) {
    const record = records.get(tile.key);
    const recordSeed = record?.seed ?? previous?.seed;
    if (!record || record.prompt !== tile.prompt || recordSeed !== (tile.seed ?? seed)) stale.add(tile.key);
  }
  return stale;
}

/** `k` items spread evenly over `items`, in order. */
function spread(items, k) {
  if (k >= items.length) return items;
  return Array.from({ length: k }, (_, i) => items[Math.floor((i * items.length) / k)]);
}

/**
 * Narrow the tile list: --steps and --ids filter (an id matches an option id or a tile key), then
 * --sample N keeps N tiles shared as equally as possible between the steps and spread evenly
 * within each step (deterministic, so the 20-tile measurement covers every step's kind of picture
 * — studio person, empty scene, reference scene — rather than the first categories), then --limit
 * keeps the first N.
 */
export function selectTiles(tiles, { steps = null, ids = null, sample = null, limit = null } = {}) {
  let out = tiles;
  if (steps?.length) {
    const wanted = new Set(steps);
    out = out.filter((tile) => wanted.has(tile.stepId));
  }
  if (ids?.length) {
    const wanted = new Set(ids);
    out = out.filter((tile) => wanted.has(tile.optionId) || wanted.has(tile.key));
  }
  if (sample != null && sample < out.length) {
    const groups = [...Map.groupBy(out, (tile) => tile.stepId).values()];
    const take = groups.map(() => 0);
    for (let left = sample; left > 0; ) {
      groups.forEach((group, i) => {
        if (left > 0 && take[i] < group.length) {
          take[i] += 1;
          left -= 1;
        }
      });
    }
    out = groups.flatMap((group, i) => spread(group, take[i]));
  }
  if (limit != null) {
    out = out.slice(0, limit);
  }
  return out;
}

const DEFAULTS = Object.freeze({
  model: "z_image_turbo",
  seed: 20240719,
  // z_image_turbo's catalog default resolution; the tile is a downscale of it.
  size: 1024,
  tile: 256,
  quality: 80,
  // Seconds a job may take before it counts as failed: the first rendered tile of a run includes
  // the model's first load (and file verification on a fresh host); later tiles are warm.
  firstTileTimeout: 2700,
  tileTimeout: 600,
  stallTimeout: 600,
  progressLog: null,
  base: undefined,
  host: undefined,
  port: undefined,
  out: resolve(REPO_ROOT, "apps/web/public/prompt-builder"),
  report: null,
  project: null,
  steps: null,
  ids: null,
  sample: null,
  limit: null,
  projectedTiles: null,
  projectedTilesByStep: null,
  sourceSha: null,
  dryRun: false,
  force: false,
  candidates: null,
  candidateIds: null,
  previousReport: null,
});

const list = (raw) =>
  String(raw)
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);

/**
 * Parse argv into options (DEFAULTS overlaid). Unknown flags throw. `env` is injected so the
 * base-URL resolution is testable without mutating process.env.
 */
export function parseArgs(argv, env = process.env) {
  const opts = { ...DEFAULTS };
  let outGiven = false;
  const toInt = (flag, raw, min = 0) => {
    const n = Number.parseInt(raw, 10);
    if (!/^\d+$/.test(String(raw).trim()) || n < min) {
      throw new Error(`${flag} expects an integer >= ${min}, got "${raw}"`);
    }
    return n;
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = () => {
      const v = argv[i + 1];
      if (v === undefined) {
        throw new Error(`${arg} expects a value`);
      }
      i += 1;
      return v;
    };
    switch (arg) {
      case "--model":
        opts.model = next();
        break;
      case "--seed":
        opts.seed = toInt(arg, next());
        break;
      case "--size":
        opts.size = toInt(arg, next(), 64);
        break;
      case "--tile":
        opts.tile = toInt(arg, next(), 16);
        break;
      case "--quality":
        opts.quality = toInt(arg, next());
        if (opts.quality > 100) throw new Error(`--quality expects 0-100, got ${opts.quality}`);
        break;
      case "--first-tile-timeout":
        opts.firstTileTimeout = toInt(arg, next(), 1);
        break;
      case "--tile-timeout":
        opts.tileTimeout = toInt(arg, next(), 1);
        break;
      case "--stall-timeout":
        opts.stallTimeout = toInt(arg, next(), 1);
        break;
      case "--progress-log":
        opts.progressLog = resolve(next());
        break;
      case "--project":
        opts.project = next();
        break;
      case "--base":
        opts.base = next().replace(/\/+$/, "");
        break;
      case "--host":
        opts.host = next();
        break;
      case "--port":
        opts.port = parsePort(next(), "--port");
        break;
      case "--out":
        opts.out = resolve(next());
        outGiven = true;
        break;
      case "--report":
        opts.report = resolve(next());
        break;
      case "--masters":
        opts.masters = resolve(next());
        break;
      case "--steps":
        opts.steps = list(next());
        break;
      case "--ids":
        opts.ids = list(next());
        break;
      case "--sample":
        opts.sample = toInt(arg, next(), 1);
        break;
      case "--limit":
        opts.limit = toInt(arg, next(), 1);
        break;
      case "--projected-tiles":
        opts.projectedTiles = toInt(arg, next(), 1);
        break;
      case "--projected-tiles-by-step":
        opts.projectedTilesByStep = Object.fromEntries(
          list(next()).map((pair) => {
            const [stepId, count, extra] = pair.split("=").map((part) => part.trim());
            if (!stepId || count === undefined || extra !== undefined) {
              throw new Error(`${arg} expects <step>=<count>[,...], got "${pair}"`);
            }
            return [stepId, toInt(`${arg} ${stepId}`, count, 1)];
          }),
        );
        break;
      case "--source-sha":
        opts.sourceSha = next();
        break;
      case "--dry-run":
        opts.dryRun = true;
        break;
      case "--force":
        opts.force = true;
        break;
      case "--candidates":
        opts.candidates = toInt(arg, next(), 1);
        break;
      case "--candidate-ids":
        opts.candidateIds = list(next());
        break;
      case "--previous-report":
        opts.previousReport = resolve(next());
        break;
      case "--help":
      case "-h":
        opts.help = true;
        break;
      default:
        throw new Error(`Unknown flag: ${arg}`);
    }
  }
  // Candidates go under <out>/candidates/: never into the bundled tile folder by default.
  if (opts.candidates && !outGiven) throw new Error("--candidates needs an explicit --out, so candidates stay out of the bundled tiles");
  if (opts.candidateIds && !opts.candidates) throw new Error("--candidate-ids needs --candidates");
  opts.base = resolveBaseUrl({ base: opts.base, host: opts.host, port: opts.port }, env);
  return opts;
}

// ---------------------------------------------------------------------------
// Measurement report (pure).
// ---------------------------------------------------------------------------

const round = (n, digits = 2) => (Number.isFinite(n) ? Number(n.toFixed(digits)) : null);
const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
function percentile(xs, p) {
  if (!xs.length) return null;
  const sorted = [...xs].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.ceil((p / 100) * sorted.length) - 1)];
}

/** Bundle threshold from E24: tiles ship inside the app when the total is at most this. */
export const BUNDLE_THRESHOLD_MB = 50;

/** Tile count per step id, e.g. `{ subject: 13, ..., appearance tiles under camera-light }`. */
export function countByStep(tiles) {
  const counts = {};
  for (const tile of tiles) counts[tile.stepId] = (counts[tile.stepId] ?? 0) + 1;
  return counts;
}

/**
 * Summarize tile records into the measurement: size and time statistics over the tiles this run
 * RENDERED (skipped tiles have no timing), the first tile's time separately (it includes the model
 * load), per-step means, and projections. The catalog projection weights each step's mean by that
 * step's tile count in `catalogStepCounts` (a step with no rendered sample uses the overall mean),
 * because a studio portrait and a busy street scene compress differently. `projectedTilesByStep`
 * (e.g. `{ subject: 700, pose: 600 }`, the full catalog's estimated tiles per step) is weighted the
 * same way. `projectedTiles` (one total) uses the unweighted overall means.
 */
export function summarize(
  records,
  { catalogStepCounts = {}, projectedTiles = null, projectedTilesByStep = null } = {},
) {
  const rendered = records.filter((r) => r.status === "rendered");
  const kb = rendered.map((r) => r.kb);
  const seconds = rendered.map((r) => r.seconds);
  const warm = seconds.slice(1);
  const meanKB = mean(kb);
  const warmMeanSeconds = mean(warm.length ? warm : seconds);
  const firstKey = rendered[0]?.key;
  const byStep = {};
  for (const [stepId, group] of Map.groupBy(rendered, (r) => r.stepId)) {
    const warmGroup = group.filter((r) => r.key !== firstKey);
    byStep[stepId] = {
      rendered: group.length,
      meanKB: round(mean(group.map((r) => r.kb))),
      warmMeanSeconds: round(mean((warmGroup.length ? warmGroup : group).map((r) => r.seconds))),
    };
  }
  const projection = (count, totalKB, totalSeconds) => ({
    tiles: count,
    totalMB: round(totalKB / 1024),
    hours: totalSeconds == null ? null : round(totalSeconds / 3600),
    withinBundleThreshold: totalKB / 1024 <= BUNDLE_THRESHOLD_MB,
  });
  // Each step's count times that step's means; a step with no rendered sample uses the overall ones.
  const weighted = (stepCounts) => {
    const tiles = Object.values(stepCounts ?? {}).reduce((a, b) => a + b, 0);
    if (tiles === 0 || meanKB == null) return null;
    let totalKB = 0;
    let totalSeconds = 0;
    for (const [stepId, count] of Object.entries(stepCounts)) {
      totalKB += count * (byStep[stepId]?.meanKB ?? meanKB);
      totalSeconds += count * (byStep[stepId]?.warmMeanSeconds ?? warmMeanSeconds);
    }
    return projection(tiles, totalKB, totalSeconds);
  };
  const projected =
    projectedTiles == null || meanKB == null
      ? null
      : projection(projectedTiles, meanKB * projectedTiles, warmMeanSeconds * projectedTiles);
  return {
    rendered: rendered.length,
    skipped: records.filter((r) => r.status === "skipped").length,
    failed: records.filter((r) => r.status === "failed").length,
    totalKB: round(kb.reduce((a, b) => a + b, 0)),
    meanKB: round(meanKB),
    medianKB: round(percentile(kb, 50)),
    p95KB: round(percentile(kb, 95)),
    maxKB: round(kb.length ? Math.max(...kb) : null),
    meanSeconds: round(mean(seconds)),
    medianSeconds: round(percentile(seconds, 50)),
    firstTileSeconds: round(seconds[0] ?? null),
    warmMeanSeconds: round(warmMeanSeconds),
    byStep,
    bundleThresholdMB: BUNDLE_THRESHOLD_MB,
    projection: {
      catalog: weighted(catalogStepCounts),
      projectedByStep: weighted(projectedTilesByStep),
      projectedTiles: projected,
    },
  };
}

/** Markdown rendering of a report: the per-tile table, then the summary and projection. */
export function formatMarkdown(report) {
  const s = report.summary;
  const lines = [
    `# Prompt Builder tile measurement`,
    "",
    `- source SHA: \`${report.sourceSha ?? "unknown"}\``,
    `- host: ${report.host.runnerName ?? "local"} (${report.host.platform}/${report.host.arch}, ${report.host.cpu}, ${report.host.memoryGiB} GiB)`,
    `- model: \`${report.model}\`, seed ${report.seed}, render ${report.size}px, tile ${report.tile}px WebP (${report.encoder.name} ${report.encoder.version}, q${report.encoder.quality})`,
    `- selected ${report.selection.selectedTiles} of ${report.catalogTileCount} catalog tiles`,
    "",
    "| # | tile | status | KB | seconds | job seconds | backend |",
    "|---|---|---|---|---|---|---|",
    ...report.tiles.map(
      (t, i) =>
        `| ${i + 1} | ${t.key} | ${t.status} | ${t.kb ?? ""} | ${t.seconds ?? ""} | ${t.jobSeconds ?? ""} | ${t.backend ?? ""} |`,
    ),
    "",
    `Rendered ${s.rendered}, skipped ${s.skipped}, failed ${s.failed}.`,
    `KB per tile: mean ${s.meanKB}, median ${s.medianKB}, p95 ${s.p95KB}, max ${s.maxKB}; total ${s.totalKB} KB.`,
    `Seconds per tile: mean ${s.meanSeconds}, median ${s.medianSeconds}; first tile ${s.firstTileSeconds} (includes model load), warm mean ${s.warmMeanSeconds}.`,
    "",
    "| step | rendered | mean KB | warm mean seconds | catalog tiles |",
    "|---|---|---|---|---|",
    ...Object.entries(report.catalogStepCounts).map(
      ([stepId, count]) =>
        `| ${stepId} | ${s.byStep[stepId]?.rendered ?? 0} | ${s.byStep[stepId]?.meanKB ?? ""} | ${s.byStep[stepId]?.warmMeanSeconds ?? ""} | ${count} |`,
    ),
    "",
  ];
  for (const [label, p] of [
    ["whole current catalog, weighted by step", s.projection.catalog],
    ["--projected-tiles-by-step, weighted by step", s.projection.projectedByStep],
    ["--projected-tiles, unweighted overall means", s.projection.projectedTiles],
  ]) {
    if (p) {
      lines.push(
        `Projection (${label}): ${p.tiles} tiles ≈ ${p.totalMB} MB, ≈ ${p.hours} h at the warm means; ` +
          `${p.withinBundleThreshold ? "within" : "OVER"} the ${s.bundleThresholdMB} MB bundle threshold.`,
      );
    }
  }
  return `${lines.join("\n")}\n`;
}

// ---------------------------------------------------------------------------
// I/O (only reached by main()).
// ---------------------------------------------------------------------------

/** The hidden name a tile is written under before its rename: `.<name>.webp.tmp` beside it. */
export function tileTempPath(outPath) {
  return join(dirname(outPath), `.${basename(outPath)}.tmp`);
}

const TEMP_TILE = /^\.[^/\\]+\.webp\.tmp$/;

/** Write a tile through its temp name and a rename, so no partial `*.webp` is ever visible. */
export function writeTileAtomically(outPath, bytes) {
  mkdirSync(dirname(outPath), { recursive: true });
  const tmp = tileTempPath(outPath);
  try {
    writeFileSync(tmp, bytes);
    renameSync(tmp, outPath);
  } catch (error) {
    rmSync(tmp, { force: true });
    throw error;
  }
}

/** Delete the temp tiles an interrupted run left under `out`; returns their paths relative to it. */
export function removeStaleTemps(out) {
  if (!existsSync(out)) return [];
  const stale = readdirSync(out, { recursive: true })
    .map(String)
    .filter((rel) => TEMP_TILE.test(basename(rel)));
  for (const rel of stale) rmSync(join(out, rel), { force: true });
  return stale;
}

function sourceSha(opts) {
  if (opts.sourceSha) return opts.sourceSha;
  try {
    return execFileSync("git", ["rev-parse", "HEAD"], { cwd: REPO_ROOT, encoding: "utf8" }).trim();
  } catch {
    return null;
  }
}

// No host name, home path or user name in the report: a runner is identified by its runner name.
function hostFacts(env) {
  return {
    runnerName: env.RUNNER_NAME ?? null,
    platform: process.platform,
    arch: process.arch,
    cpu: cpus()[0]?.model ?? "unknown",
    memoryGiB: Math.round(totalmem() / 2 ** 30),
    node: process.version,
  };
}

const seconds = (fromIso, toIso) => {
  const ms = Date.parse(toIso) - Date.parse(fromIso);
  return Number.isFinite(ms) ? round(ms / 1000) : null;
};

/**
 * How long one job may take: the first-tile limit for the first attempt until a tile has rendered,
 * the per-tile limit for every other attempt (a retry finds the model already loading or loaded).
 */
export function renderTimeoutMs(opts, warm, attempt = 1) {
  return (!warm && attempt === 1 ? opts.firstTileTimeout : opts.tileTimeout) * 1000;
}

/** A timestamped progress line to stdout and, when given, appended to `file`. */
export function progressLogger(file, { write = (line) => console.log(line), append = appendFileSync, now = () => new Date() } = {}) {
  return (message) => {
    const line = `[${now().toISOString().slice(11, 19)}Z] ${message}`;
    write(line);
    if (file) append(file, `${line}\n`);
  };
}

async function renderTile(opts, encoder, tile, { timeoutMs, onProgress } = {}) {
  const started = Date.now();
  const payload = buildJobPayload({
    prompt: tile.prompt,
    model: opts.model,
    seed: tile.seed ?? opts.seed,
    size: opts.size,
    projectId: opts.project,
  });
  const { png, job } = await renderImage(opts.base, payload, {
    timeoutMs,
    stallMs: opts.stallTimeout * 1000,
    onProgress,
  });
  const { webp, master } = opts.masters
    ? await encoder.encodePngWithMaster(png, opts)
    : { webp: await encoder.encodePng(png, opts), master: null };
  const size = webpSize(webp);
  if (size?.width !== opts.tile || size?.height !== opts.tile) {
    throw new Error(`encoded tile is ${size ? `${size.width}x${size.height}` : "not WebP"}, expected ${opts.tile}x${opts.tile}`);
  }
  // The master first: a tile on disk is skipped on resume, so it must never exist without its master.
  if (master) writeTileAtomically(join(opts.masters, masterRelativePath(tile.path)), master);
  writeTileAtomically(join(opts.out, tile.path), webp);
  return {
    kb: round(webp.byteLength / 1024),
    seconds: round((Date.now() - started) / 1000),
    jobSeconds: seconds(job.startedAt, job.completedAt),
    jobId: job.id,
    backend: job.backend ?? null,
    workerId: job.workerId ?? null,
  };
}

/**
 * The resumable batch loop. For each tile: skip it when its file exists (unless `force`, or its
 * key is in `stale`: a resumed tile whose prompt or seed changed, see staleTiles), else
 * `render(tile, attempt)` it with retries; a tile that still fails is recorded as failed and the
 * loop goes on — except that with `stopIfFirstRenderFails`, a failure before any tile has rendered
 * ends the loop (the model never rendered, so the rest would repeat the same wait).
 * `onRecord` receives each record as it lands (the caller rewrites the report). `render`, `exists`
 * and `sizeKB` are injected so the loop is unit-testable without an API or files.
 */
export async function runTiles(
  tiles,
  {
    out,
    force = false,
    stale = new Set(),
    render,
    onRecord = () => {},
    exists = existsSync,
    sizeKB = (path) => round(statSync(path).size / 1024),
    attempts = 3,
    backoffMs = 1000,
    stopIfFirstRenderFails = false,
    log = console,
  },
) {
  const records = [];
  let rendered = false;
  for (let i = 0; i < tiles.length; i += 1) {
    const tile = tiles[i];
    const label = `[${i + 1}/${tiles.length}] ${tile.key}`;
    const outPath = join(out, tile.path);
    const base = { key: tile.key, stepId: tile.stepId, path: tile.path, prompt: tile.prompt, ...(tile.seed != null ? { seed: tile.seed } : {}) };
    // A record without a seed used the run-wide one (the report's top-level `seed`); staleTiles reads it so.
    let record;
    if (shouldSkip(outPath, force || stale.has(tile.key), exists)) {
      record = { ...base, status: "skipped", kb: sizeKB(outPath) };
      log.log(`${label} SKIP (exists)`);
    } else {
      const { ok, value, error } = await withRetries((attempt) => render(tile, attempt), {
        attempts,
        backoffMs,
        label,
        log: log.warn,
      });
      if (ok) {
        rendered = true;
        record = { ...base, status: "rendered", ...value };
        log.log(`${label} ✓ ${value.kb} KB, ${value.seconds} s`);
      } else {
        record = { ...base, status: "failed", error: error?.message ?? "unknown" };
        log.error(`${label} FAIL(${record.error})`);
      }
    }
    records.push(record);
    onRecord(record);
    if (stopIfFirstRenderFails && record.status === "failed" && !rendered) {
      log.error(`stopping: the first tile to render failed after ${attempts} attempts; ${tiles.length - i - 1} tile(s) not attempted`);
      break;
    }
  }
  return records;
}

function printHelp() {
  console.log(
    [
      "generate-prompt-builder-tiles — one 256 px WebP preview per Prompt Builder option/variant (SW-7481)",
      "",
      "Selection:",
      "  --steps <a,b>         only these step ids (subject,pose,clothing,environment,camera-light)",
      "  --ids <a,b>           only these option ids or tile keys (e.g. subject/man/subject-age-thirties)",
      "  --sample <n>          n tiles spread evenly over the selection (the 20-tile measurement)",
      "  --limit <n>           first n tiles of the selection",
      "Rendering:",
      "  --model <id>          generation model (default z_image_turbo)",
      "  --seed <int>          fixed seed for every tile (default 20240719)",
      "  --size <px>           native render size, width = height (default 1024)",
      "  --tile <px>           tile size (default 256)",
      "  --quality <0-100>     WebP quality (default 80)",
      "  --project <id>        target project (omit → auto-create a scratch project)",
      "  --base <url> | --host <h> --port <n>   rust-api (default http://127.0.0.1:8000 or env)",
      "  --first-tile-timeout <s>  first attempt at the first tile: model load (default 2700)",
      "  --tile-timeout <s>    job time limit for every other attempt (default 600)",
      "  --stall-timeout <s>   fail a job whose status/progress/message stop changing (default 600)",
      "  --progress-log <file> append timestamped progress lines here as well as stdout",
      "Output:",
      "  --out <dir>           tile root (default apps/web/public/prompt-builder)",
      "  --report <file.json>  write the measurement report (+ .md) after every tile",
      "  --masters <dir>       also write each rendered tile's lossless PNG master (same pixels, same path)",
      "  --candidates <n>      render each selected tile at the n seeds after its own under candidates/, to pick one",
      "                        (needs an explicit --out)",
      "  --candidate-ids <a,b> only these option ids or tile keys get candidates; every selected tile renders too",
      "  --previous-report <f> report.json of the run whose tiles seeded --out: re-render a tile it did not",
      "                        make with the same prompt and seed",
      "  --projected-tiles-by-step <step=n,...>  project size/time to these per-step tile counts,",
      "                        weighted by each step's measured means (e.g. subject=700,pose=600)",
      "  --projected-tiles <n> also project to n tiles at the unweighted overall means",
      "  --source-sha <sha>    recorded in the report (default: git rev-parse HEAD)",
      "  --dry-run             print tiles, prompts and payloads; no network, no files",
      "  --force               re-render tiles that already exist (default: skip them)",
    ].join("\n"),
  );
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    return;
  }

  const catalog = PROMPT_BUILDER_CATALOG;
  if (catalog.problems.length) {
    throw new Error(`Prompt Builder catalog has problems:\n  ${catalog.problems.join("\n  ")}`);
  }
  const allTiles = enumerateTiles(catalog);
  const catalogStepCounts = countByStep(allTiles);
  const unknownSteps = Object.keys(opts.projectedTilesByStep ?? {}).filter((stepId) => !(stepId in catalogStepCounts));
  if (unknownSteps.length) {
    throw new Error(
      `--projected-tiles-by-step names step(s) with no tiles: ${unknownSteps.join(", ")} (tile steps: ${Object.keys(catalogStepCounts).join(", ")})`,
    );
  }
  const tiles = seedCandidates(selectTiles(allTiles, opts), opts);
  // Load the codecs first, so a broken encoder stops the run before any render.
  const encoder = await loadTileEncoder();

  if (opts.dryRun) {
    console.log(`DRY RUN — ${tiles.length} of ${allTiles.length} catalog tile(s); no network calls, no files written.`);
    console.log(`target base: ${opts.base}\nout: ${opts.out}\nencoder: ${encoder.name} ${encoder.version} (loaded)\n`);
    tiles.forEach((tile, i) => {
      const payload = buildJobPayload({
        prompt: tile.prompt,
        model: opts.model,
        seed: tile.seed ?? opts.seed,
        size: opts.size,
        projectId: opts.project ?? "<auto-created-at-runtime>",
      });
      console.log(`[${i + 1}/${tiles.length}] ${tile.key} → ${join(opts.out, tile.path)}`);
      console.log(`  payload: ${JSON.stringify(payload)}\n`);
    });
    return;
  }

  await assertApiReachable(opts.base);
  if (!opts.project) {
    opts.project = await createScratchProject(opts.base, "Prompt Builder Tiles");
    console.log(`Auto-created scratch project: ${opts.project}`);
  }
  mkdirSync(opts.out, { recursive: true });
  for (const rel of removeStaleTemps(opts.out)) console.log(`removed stale temp tile ${rel}`);
  const stale = opts.previousReport ? staleTiles(tiles, JSON.parse(readFileSync(opts.previousReport, "utf8")), opts) : new Set();
  if (opts.previousReport) console.log(`previous report: ${stale.size} of ${tiles.length} tile(s) changed prompt or seed (or are new) and render again`);

  const report = {
    schemaVersion: 1,
    kind: "prompt_builder_tile_measurement",
    startedAt: new Date().toISOString(),
    sourceSha: sourceSha(opts),
    host: hostFacts(process.env),
    model: opts.model,
    seed: opts.seed,
    size: opts.size,
    tile: opts.tile,
    encoder: { name: encoder.name, version: encoder.version, quality: opts.quality, method: WEBP_METHOD },
    catalogTileCount: allTiles.length,
    catalogStepCounts,
    projectedTilesByStep: opts.projectedTilesByStep,
    projectedTiles: opts.projectedTiles,
    selection: {
      steps: opts.steps,
      ids: opts.ids,
      sample: opts.sample,
      limit: opts.limit,
      selectedTiles: tiles.length,
    },
    tiles: [],
    summary: null,
  };
  const summaryOf = (records) =>
    summarize(records, {
      catalogStepCounts,
      projectedTiles: opts.projectedTiles,
      projectedTilesByStep: opts.projectedTilesByStep,
    });
  const saveReport = () => {
    if (!opts.report) return;
    report.summary = summaryOf(report.tiles);
    mkdirSync(dirname(opts.report), { recursive: true });
    writeFileSync(opts.report, `${JSON.stringify(report, null, 2)}\n`);
    writeFileSync(opts.report.replace(/\.json$/, "") + ".md", formatMarkdown(report));
  };

  // The first job that renders loads the model: its first attempt gets the long limit.
  const progress = progressLogger(opts.progressLog);
  let warm = false;
  progress(
    `job time limits: first attempt at the first tile ${opts.firstTileTimeout}s, every other attempt ` +
      `${opts.tileTimeout}s, stall ${opts.stallTimeout}s; ${tiles.length} tile(s)`,
  );
  await runTiles(tiles, {
    out: opts.out,
    force: opts.force,
    stale,
    stopIfFirstRenderFails: true,
    render: async (tile, attempt) => {
      const timeoutMs = renderTimeoutMs(opts, warm, attempt);
      progress(`${tile.key}: submit (attempt ${attempt}, limit ${timeoutMs / 1000}s)`);
      const record = await renderTile(opts, encoder, tile, {
        timeoutMs,
        onProgress: (snap, elapsedMs) => progress(`${tile.key}: ${Math.round(elapsedMs / 1000)}s ${jobProgressLine(snap)}`),
      });
      warm = true;
      progress(`${tile.key}: done ${record.kb} KB in ${record.seconds}s (job ${record.jobSeconds}s)`);
      return record;
    },
    onRecord: (record) => {
      report.tiles.push(record);
      saveReport();
    },
  });

  report.finishedAt = new Date().toISOString();
  saveReport();
  const summary = summaryOf(report.tiles);
  console.log("\n─── Summary ───");
  console.log(formatMarkdown({ ...report, summary }));
  console.log(`tiles: ${opts.out}${opts.report ? `\nreport: ${opts.report}` : ""}`);
  if (summary.failed > 0) {
    process.exitCode = 1;
  }
}

// Only run main() when invoked directly (not when imported by the test).
if (process.argv[1] && basename(process.argv[1]) === "generate-prompt-builder-tiles.mjs") {
  main().catch((err) => {
    console.error(`fatal: ${err.message}`);
    process.exitCode = 1;
  });
}
