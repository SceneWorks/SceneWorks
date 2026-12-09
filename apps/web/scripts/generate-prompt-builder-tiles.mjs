// SW-7481 (feature SW-F401, requirement E23) — render one Prompt Builder preview tile per option
// and subject variant through the local rust-api, the same way generate-style-thumbnails.mjs
// renders the Style picker thumbnails (and through the same client, lib/rust-api-image-client.mjs).
//
// WHAT IT RENDERS. Every option the shipped catalog declares — the manifest
// config/manifests/builtin.prompt-builder.json resolved by
// apps/web/src/screens/promptBuilder/catalog.js — except Style options, which already have
// thumbnails in apps/web/public/style-thumbs. Appearance entries (builtin.appearance.json, the
// Camera and light step's camera/film/look/lighting references) get a tile here too. An option
// whose catalog `image` already points somewhere other than its tile path below is left alone.
// The script reads whatever the manifest declares, so the full catalog (SW-7480) needs no change
// here.
//
// TILE PATH SCHEME (relative to --out, default apps/web/public/prompt-builder; the app serves it
// as /prompt-builder/..., which is what an option's `image` field holds — see the schema pattern
// in packages/schemas/prompt-builder.schema.json, which allows no dots in the stem):
//
//   <step>/<option-id>.webp            an authored option that does not depend on the variant
//   <step>/<variant>/<option-id>.webp  one tile per subject variant (man | woman | person) of an
//                                      authored Subject/Pose/Clothing option that declares
//                                      `variants` (E7, SW-7475/SW-7480)
//   appearance/<entry-id>.webp         a builtin.appearance.json entry, keyed by its existing id
//                                      whatever step references it (E21)
//
// VARIANTS. A resolved option may carry `variants: { <variant-id>: { phrase } }` listing only the
// variants it exists in (E7). Each one renders its own tile from its own phrase, on that variant's
// subject (SUBJECT_NOUNS). An option without `variants` renders once, on the gender-neutral
// "person" subject. If SW-7475 resolves variants in another shape, adapt `optionVariants` only.
//
// SUBJECT PROMPTS. Each tile's prompt makes the option the visible subject on a fixed setup, so
// the option is the only thing that changes between tiles of a category (tilePrompt):
//   - Subject / Pose / Clothing: the option on a neutral person in a plain grey studio, framed by
//     category (portrait for hair/face/expression/eyewear..., waist-up for hand accessories,
//     full body for build/body pose/outfits/footwear);
//   - Environment: the setting as an empty scene, or time-of-day / weather on a fixed empty square;
//   - Camera and light (shot size, angle, camera, film, look, lighting): the option applied to
//     one fixed reference scene.
// Every tile uses the same --seed and z_image_turbo's own defaults (steps, guidance) at --size.
//
// ENCODER. Tiles are 256 px WebP written by `cwebp` (libwebp), the only WebP encoder available on
// the render hosts without a new dependency: macOS `sips` reads WebP but cannot write it, the
// Homebrew ffmpeg on the Macs is built without libwebp, and the web package has no image library.
// Pass --cwebp <path> (or CWEBP=<path>) for a non-PATH binary; a missing encoder fails before any
// render. Each tile is written to a temporary name and renamed, so an interrupted run never leaves
// a partial tile that the resume rule would then skip.
//
// RESUMABLE. An existing tile is skipped unless --force. Each tile retries 3 times and a failure
// is recorded and skipped; the run continues and exits 1 at the end if anything failed.
//
// MEASUREMENT REPORT (--report <file.json>, plus <file>.md beside it). Rewritten after every tile:
// per-tile KB and seconds (submit to tile written, plus the job's own started→completed time),
// model, seed, source SHA and host, and a projection of the total size and render time to the
// whole catalog (and to --projected-tiles, e.g. the requirements doc's ~2,500 estimate) against
// the 50 MB bundle threshold of E24.
//
// Usage (from apps/web):
//   npm run gen:prompt-builder-tiles -- --dry-run                    # list every tile + payload
//   npm run gen:prompt-builder-tiles -- --dry-run --sample 20       # the 20-tile measurement set
//   npm run gen:prompt-builder-tiles -- --sample 20 --report /tmp/r.json
//   npm run gen:prompt-builder-tiles -- --steps subject,pose --project <projectId>
//
// The rust-api base URL resolves exactly like generate-style-thumbnails.mjs: --base, else
// http://{--host|SCENEWORKS_API_HOST|127.0.0.1}:{--port|SCENEWORKS_API_PORT|8000}.

import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import * as nodeModule from "node:module";
import { cpus, hostname, totalmem, tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  assertApiReachable,
  buildJobPayload,
  createScratchProject,
  parsePort,
  renderImage,
  resolveBaseUrl,
  shouldSkip,
  withRetries,
} from "./lib/rust-api-image-client.mjs";

// Repo root (this file lives at apps/web/scripts/). Under Vitest import.meta.url is not a file:
// URL, so fall back to the CWD (apps/web) → repo root; tests never use the default paths.
const REPO_ROOT = (() => {
  try {
    return fileURLToPath(new URL("../../../", import.meta.url));
  } catch {
    return resolve(process.cwd(), "..", "..");
  }
})();

/** Steps whose authored options depend on the subject variant (E7). */
export const VARIANT_STEPS = new Set(["subject", "pose", "clothing"]);

/** Subject wording per variant; `person` is the gender-neutral default for variant-free options. */
export const SUBJECT_NOUNS = Object.freeze({
  person: "an adult person",
  man: "a man",
  woman: "a woman",
});
export const DEFAULT_VARIANT = "person";

const PORTRAIT = "head-and-shoulders portrait photograph";
const WAIST_UP = "waist-up photograph";
const FULL_BODY = "full-body photograph";

// Framing by category id (first match wins), then by step. Category ids follow `<step>-<name>`.
const CATEGORY_FRAMING = [
  [/-(?:build|body|legs|outfit|footwear)\b/, FULL_BODY],
  [/-(?:hands|accessories|bags|gloves|belts|watches)\b/, WAIST_UP],
  [/-(?:age|skin|hair|facial-hair|eyes|lips|ethnicity|expression|gaze|orientation|headwear|eyewear|jewelry|scarves)\b/, PORTRAIT],
];
const STEP_FRAMING = { subject: PORTRAIT, pose: FULL_BODY, clothing: FULL_BODY };

const STUDIO = "Plain light-grey studio backdrop, soft even lighting, photorealistic, sharp focus.";
const NEUTRAL_WARDROBE = "Wearing a plain grey t-shirt and dark trousers.";
const EMPTY_SQUARE =
  "Wide photograph of an empty village square with a stone fountain and leafy trees, no people";
const REFERENCE_SCENE =
  "Photograph of a person in a denim jacket standing beside a red bicycle on a quiet tree-lined street";

/** Capitalize the first letter and make sure the text ends with sentence punctuation. */
function sentence(text) {
  const t = String(text ?? "").trim();
  if (!t) return "";
  const capped = t[0].toUpperCase() + t.slice(1);
  return /[.!?]$/.test(capped) ? capped : `${capped}.`;
}

function framingFor(stepId, categoryId) {
  for (const [pattern, framing] of CATEGORY_FRAMING) {
    if (pattern.test(categoryId)) return framing;
  }
  return STEP_FRAMING[stepId] ?? FULL_BODY;
}

/**
 * The image prompt for one tile: the option's phrase on the fixed setup of its step (see the
 * header). Pure; `variant` picks the subject wording for Subject/Pose/Clothing.
 */
export function tilePrompt({ stepId, categoryId, phrase, variant }) {
  const noun = SUBJECT_NOUNS[variant ?? DEFAULT_VARIANT] ?? SUBJECT_NOUNS[DEFAULT_VARIANT];
  const text = String(phrase ?? "").trim().replace(/[.!?]+$/, "");
  if (VARIANT_STEPS.has(stepId)) {
    const framing = framingFor(stepId, categoryId);
    const wardrobe = stepId === "clothing" ? "" : ` ${NEUTRAL_WARDROBE}`;
    return `${sentence(`${framing} of ${noun}, ${text}`)}${wardrobe} ${STUDIO}`;
  }
  if (stepId === "environment") {
    if (/-(?:time|weather|season)\b/.test(categoryId)) {
      return `${sentence(`${EMPTY_SQUARE}, ${text}`)} Photorealistic.`;
    }
    return `${sentence(`wide photograph of an empty scene ${text}, no people`)} Natural light, photorealistic.`;
  }
  if (stepId === "camera-light") {
    return `${sentence(REFERENCE_SCENE)} ${sentence(text)}`;
  }
  return `${sentence(text)} Photorealistic.`;
}

/** Variants an option exists in, as `[{ variant, phrase }]`, or null when it is variant-free. */
function optionVariants(option) {
  const variants = option.variants;
  if (!variants || typeof variants !== "object" || Array.isArray(variants)) return null;
  const list = Object.entries(variants)
    .filter(([id]) => Object.hasOwn(SUBJECT_NOUNS, id))
    .map(([variant, value]) => ({ variant, phrase: value?.phrase?.trim() || option.phrase }));
  return list.length ? list : null;
}

/** Tile path relative to --out (see TILE PATH SCHEME). */
export function tileRelativePath({ stepId, optionId, variant, appearance }) {
  if (appearance) return `appearance/${optionId}.webp`;
  return variant ? `${stepId}/${variant}/${optionId}.webp` : `${stepId}/${optionId}.webp`;
}

/** The URL path the app serves a tile at — the value an option's catalog `image` holds. */
export function tilePublicPath(relativePath) {
  return `/prompt-builder/${relativePath}`;
}

/**
 * Every tile the resolved catalog needs, in catalog order: one per authored option (or one per
 * variant it exists in) and one per appearance entry. Style options are excluded (they use the
 * existing style thumbnails), and so is an option whose `image` already names a different file.
 * Each tile is `{ key, stepId, categoryId, optionId, variant, source, phrase, prompt, path }`.
 */
export function enumerateTiles(catalog) {
  const tiles = [];
  const seen = new Set();
  for (const step of catalog.steps) {
    for (const category of step.categories) {
      for (const option of category.options) {
        const sourceCatalog = option.source?.catalog ?? "authored";
        if (sourceCatalog === "styles") continue;
        const appearance = sourceCatalog === "appearance";
        const variants = (!appearance && VARIANT_STEPS.has(step.id) && optionVariants(option)) || [
          { variant: null, phrase: option.phrase },
        ];
        for (const { variant, phrase } of variants) {
          const path = tileRelativePath({ stepId: step.id, optionId: option.id, variant, appearance });
          if (option.image && option.image !== tilePublicPath(path)) continue;
          if (seen.has(path)) continue;
          seen.add(path);
          tiles.push({
            key: path.replace(/\.webp$/, ""),
            stepId: step.id,
            categoryId: category.id,
            optionId: option.id,
            variant,
            source: sourceCatalog,
            phrase,
            prompt: tilePrompt({ stepId: step.id, categoryId: category.id, phrase, variant }),
            path,
          });
        }
      }
    }
  }
  return tiles;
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
  sourceSha: null,
  cwebp: undefined,
  dryRun: false,
  force: false,
});

const list = (raw) =>
  String(raw)
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);

/**
 * Parse argv into options (DEFAULTS overlaid). Unknown flags throw. `env` is injected so the
 * base-URL and encoder resolution are testable without mutating process.env.
 */
export function parseArgs(argv, env = process.env) {
  const opts = { ...DEFAULTS };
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
        break;
      case "--report":
        opts.report = resolve(next());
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
      case "--source-sha":
        opts.sourceSha = next();
        break;
      case "--cwebp":
        opts.cwebp = next();
        break;
      case "--dry-run":
        opts.dryRun = true;
        break;
      case "--force":
        opts.force = true;
        break;
      case "--help":
      case "-h":
        opts.help = true;
        break;
      default:
        throw new Error(`Unknown flag: ${arg}`);
    }
  }
  opts.base = resolveBaseUrl({ base: opts.base, host: opts.host, port: opts.port }, env);
  opts.cwebp = opts.cwebp ?? env.CWEBP ?? "cwebp";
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
 * because a studio portrait and a busy street scene compress differently. `projectedTiles` (e.g.
 * the ~2,500 full-catalog estimate) uses the overall means.
 */
export function summarize(records, { catalogStepCounts = {}, projectedTiles = null } = {}) {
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
  let catalog = null;
  const catalogTiles = Object.values(catalogStepCounts).reduce((a, b) => a + b, 0);
  if (catalogTiles > 0 && meanKB != null) {
    let totalKB = 0;
    let totalSeconds = 0;
    for (const [stepId, count] of Object.entries(catalogStepCounts)) {
      totalKB += count * (byStep[stepId]?.meanKB ?? meanKB);
      totalSeconds += count * (byStep[stepId]?.warmMeanSeconds ?? warmMeanSeconds);
    }
    catalog = projection(catalogTiles, totalKB, totalSeconds);
  }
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
    projection: { catalog, projectedTiles: projected },
  };
}

/** Markdown rendering of a report: the per-tile table, then the summary and projection. */
export function formatMarkdown(report) {
  const s = report.summary;
  const lines = [
    `# Prompt Builder tile measurement`,
    "",
    `- source SHA: \`${report.sourceSha ?? "unknown"}\``,
    `- host: ${report.host.runnerName ?? report.host.hostname} (${report.host.platform}/${report.host.arch}, ${report.host.cpu}, ${report.host.memoryGiB} GiB)`,
    `- model: \`${report.model}\`, seed ${report.seed}, render ${report.size}px, tile ${report.tile}px WebP (cwebp q${report.encoder.quality}, ${report.encoder.version})`,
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
    ["whole current catalog, per-step means", s.projection.catalog],
    ["--projected-tiles", s.projection.projectedTiles],
  ]) {
    if (p) {
      lines.push(
        `Projection (${label}): ${p.tiles} tiles ≈ ${p.totalMB} MB, ≈ ${p.hours} h at the warm mean; ` +
          `${p.withinBundleThreshold ? "within" : "OVER"} the ${s.bundleThresholdMB} MB bundle threshold.`,
      );
    }
  }
  return `${lines.join("\n")}\n`;
}

// ---------------------------------------------------------------------------
// I/O (only reached by main()).
// ---------------------------------------------------------------------------

/**
 * Load the shipped catalog under plain Node. catalog.js imports its JSON without an import
 * attribute (Vite resolves that, Node refuses it), so add `type: "json"` to .json imports through
 * a module resolve hook before importing it. Needs Node >= 22.15 (module.registerHooks).
 */
async function loadCatalog() {
  if (typeof nodeModule.registerHooks !== "function") {
    throw new Error(`Node ${process.version} lacks module.registerHooks; use Node 22.15 or newer.`);
  }
  nodeModule.registerHooks({
    resolve(specifier, context, nextResolve) {
      const resolved = nextResolve(specifier, context);
      if (resolved.url.startsWith("file:") && resolved.url.endsWith(".json")) {
        return { ...resolved, importAttributes: { ...context.importAttributes, type: "json" } };
      }
      return resolved;
    },
  });
  const { PROMPT_BUILDER_CATALOG } = await import("../src/screens/promptBuilder/catalog.js");
  if (PROMPT_BUILDER_CATALOG.problems.length) {
    throw new Error(`Prompt Builder catalog has problems:\n  ${PROMPT_BUILDER_CATALOG.problems.join("\n  ")}`);
  }
  return PROMPT_BUILDER_CATALOG;
}

/** Resolve the cwebp encoder and its version, or fail with how to install it. */
function requireCwebp(bin) {
  const probe = spawnSync(bin, ["-version"], { encoding: "utf8" });
  if (probe.error || probe.status !== 0) {
    throw new Error(
      `WebP encoder \`${bin}\` not found or not runnable (${probe.error?.message ?? `exit ${probe.status}`}). ` +
        "Tiles are encoded with libwebp's cwebp: install it (macOS: `brew install webp`) or pass " +
        "--cwebp <path> / CWEBP=<path>.",
    );
  }
  return probe.stdout.split("\n")[0].trim();
}

function encodeWebp(bin, pngPath, outPath, { tile, quality }) {
  const tmp = `${outPath}.partial.webp`;
  const result = spawnSync(
    bin,
    ["-quiet", "-q", String(quality), "-m", "6", "-resize", String(tile), String(tile), pngPath, "-o", tmp],
    { encoding: "utf8" },
  );
  if (result.status !== 0) {
    rmSync(tmp, { force: true });
    throw new Error(`cwebp failed: ${result.stderr || result.stdout || `exit ${result.status}`}`);
  }
  renameSync(tmp, outPath);
}

function sourceSha(opts) {
  if (opts.sourceSha) return opts.sourceSha;
  try {
    return execFileSync("git", ["rev-parse", "HEAD"], { cwd: REPO_ROOT, encoding: "utf8" }).trim();
  } catch {
    return null;
  }
}

function hostFacts(env) {
  return {
    runnerName: env.RUNNER_NAME ?? null,
    hostname: hostname(),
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

async function renderTile(opts, tile, scratchDir) {
  const started = Date.now();
  const payload = buildJobPayload({
    prompt: tile.prompt,
    model: opts.model,
    seed: opts.seed,
    size: opts.size,
    projectId: opts.project,
  });
  const { png, job } = await renderImage(opts.base, payload);
  const pngPath = join(scratchDir, `${tile.key.replaceAll("/", "__")}.png`);
  writeFileSync(pngPath, png);
  const outPath = join(opts.out, tile.path);
  mkdirSync(dirname(outPath), { recursive: true });
  try {
    encodeWebp(opts.cwebp, pngPath, outPath, opts);
  } finally {
    rmSync(pngPath, { force: true });
  }
  return {
    kb: round(statSync(outPath).size / 1024),
    seconds: round((Date.now() - started) / 1000),
    jobSeconds: seconds(job.startedAt, job.completedAt),
    jobId: job.id,
    backend: job.backend ?? null,
    workerId: job.workerId ?? null,
  };
}

/**
 * The resumable batch loop. For each tile: skip it when its file exists (unless `force`), else
 * `render` it with retries; a tile that still fails is recorded as failed and the loop goes on.
 * `onRecord` receives each record as it lands (the caller rewrites the report). `render`, `exists`
 * and `sizeKB` are injected so the loop is unit-testable without an API or files.
 */
export async function runTiles(
  tiles,
  {
    out,
    force = false,
    render,
    onRecord = () => {},
    exists = existsSync,
    sizeKB = (path) => round(statSync(path).size / 1024),
    attempts = 3,
    backoffMs = 1000,
    log = console,
  },
) {
  const records = [];
  for (let i = 0; i < tiles.length; i += 1) {
    const tile = tiles[i];
    const label = `[${i + 1}/${tiles.length}] ${tile.key}`;
    const outPath = join(out, tile.path);
    const base = { key: tile.key, stepId: tile.stepId, path: tile.path, prompt: tile.prompt };
    let record;
    if (shouldSkip(outPath, force, exists)) {
      record = { ...base, status: "skipped", kb: sizeKB(outPath) };
      log.log(`${label} SKIP (exists)`);
    } else {
      const { ok, value, error } = await withRetries(() => render(tile), { attempts, backoffMs, label, log: log.warn });
      if (ok) {
        record = { ...base, status: "rendered", ...value };
        log.log(`${label} ✓ ${value.kb} KB, ${value.seconds} s`);
      } else {
        record = { ...base, status: "failed", error: error?.message ?? "unknown" };
        log.error(`${label} FAIL(${record.error})`);
      }
    }
    records.push(record);
    onRecord(record);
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
      "  --quality <0-100>     cwebp quality (default 80)",
      "  --cwebp <path>        cwebp binary (default $CWEBP or cwebp on PATH)",
      "  --project <id>        target project (omit → auto-create a scratch project)",
      "  --base <url> | --host <h> --port <n>   rust-api (default http://127.0.0.1:8000 or env)",
      "Output:",
      "  --out <dir>           tile root (default apps/web/public/prompt-builder)",
      "  --report <file.json>  write the measurement report (+ .md) after every tile",
      "  --projected-tiles <n> also project size/time to n tiles (e.g. 2500 for the full catalog)",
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

  const catalog = await loadCatalog();
  const allTiles = enumerateTiles(catalog);
  const tiles = selectTiles(allTiles, opts);

  if (opts.dryRun) {
    console.log(`DRY RUN — ${tiles.length} of ${allTiles.length} catalog tile(s); no network calls, no files written.`);
    console.log(`target base: ${opts.base}\nout: ${opts.out}\n`);
    tiles.forEach((tile, i) => {
      const payload = buildJobPayload({
        prompt: tile.prompt,
        model: opts.model,
        seed: opts.seed,
        size: opts.size,
        projectId: opts.project ?? "<auto-created-at-runtime>",
      });
      console.log(`[${i + 1}/${tiles.length}] ${tile.key} → ${join(opts.out, tile.path)}`);
      console.log(`  payload: ${JSON.stringify(payload)}\n`);
    });
    return;
  }

  const encoderVersion = requireCwebp(opts.cwebp);
  await assertApiReachable(opts.base);
  if (!opts.project) {
    opts.project = await createScratchProject(opts.base, "Prompt Builder Tiles");
    console.log(`Auto-created scratch project: ${opts.project}`);
  }
  mkdirSync(opts.out, { recursive: true });
  const scratchDir = mkdtempSync(join(tmpdir(), "prompt-builder-tiles-"));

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
    encoder: { name: "cwebp", version: encoderVersion, quality: opts.quality, method: 6 },
    catalogTileCount: allTiles.length,
    catalogStepCounts: countByStep(allTiles),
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
  const saveReport = () => {
    if (!opts.report) return;
    report.summary = summarize(report.tiles, {
      catalogStepCounts: report.catalogStepCounts,
      projectedTiles: opts.projectedTiles,
    });
    mkdirSync(dirname(opts.report), { recursive: true });
    writeFileSync(opts.report, `${JSON.stringify(report, null, 2)}\n`);
    writeFileSync(opts.report.replace(/\.json$/, "") + ".md", formatMarkdown(report));
  };

  try {
    await runTiles(tiles, {
      out: opts.out,
      force: opts.force,
      render: (tile) => renderTile(opts, tile, scratchDir),
      onRecord: (record) => {
        report.tiles.push(record);
        saveReport();
      },
    });
  } finally {
    rmSync(scratchDir, { recursive: true, force: true });
  }

  report.finishedAt = new Date().toISOString();
  saveReport();
  const summary = summarize(report.tiles, {
    catalogStepCounts: report.catalogStepCounts,
    projectedTiles: opts.projectedTiles,
  });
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
