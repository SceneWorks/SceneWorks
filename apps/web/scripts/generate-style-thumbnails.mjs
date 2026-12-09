// sc-13135 — Batch-generate one preview thumbnail per style for the Style picker.
//
// There is no UI to do this except 286 manual Image Studio runs (8 group-level "overall"
// styles + 278 sub-styles). This script drives the local rust-api to generate one image per
// style id from a fixed seed (so the STYLE is the only variable), downscales each result to a
// small square thumb via macOS `sips`, and writes `<out>/<id>.png`. It is resumable (skips ids
// whose thumb already exists) and never aborts the whole batch on a single failure.
//
// Reference-prompt (subject) resolution per style id (referencePromptForId):
//   (a) an explicit --prompt flag → that text for ALL ids (global override), else
//   (b) the PER-STYLE tailored subject from styleThumbnailPrompts.json (the default), else
//   (c) the built-in fallback (referencePromptFallback, "a red fox in a snowy forest").
// The per-style subjects give each thumb a subject that flatters its style instead of forcing
// one fox onto all 286; --prompt remains the escape hatch to render every style from one subject.
//
// The outgoing `prompt` is composed CLIENT-SIDE (composeStyledPrompt + styleTextForId), NOT
// by sending a `styleId` to the API — so the script works on any API build, current or older,
// regardless of whether that build knows about the Style axis.
//
// Usage (from apps/web):
//   npm run gen:style-thumbnails -- --dry-run --limit 3      # inspect payloads, no I/O
//   npm run gen:style-thumbnails -- --project <projectId>    # generate into an existing project
//   npm run gen:style-thumbnails                             # auto-create a scratch project
//
// Notes on --model: the default `z_image_turbo` is a fast, always-available model. Passing
// `--model krea_2_turbo` gives the tuned "reference look" the picker was designed around, but
// that model needs a ~20GB manual download first (it is not provisioned by default).
//
// Targeting a non-default rust-api: pass `--host <h>` and/or `--port <n>` to compose the base
// URL, or `--base <url>` to override it wholesale. `--host`/`--port` default to the SAME env
// vars rust-api reads (apps/rust-api/src/server.rs) — `SCENEWORKS_API_HOST` and
// `SCENEWORKS_API_PORT` — so a server configured via those env vars is targeted automatically.
// Resolution order for the base URL:
//   1. --base <url>                          (verbatim; trailing slash trimmed; wins over all)
//   2. http://{host}:{port} where
//        host = --host  | SCENEWORKS_API_HOST | 127.0.0.1
//        port = --port  | SCENEWORKS_API_PORT | 8000

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { basename, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { composeStyledPrompt } from "../src/styleComposer.js";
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

// The shared client (lib/rust-api-image-client.mjs) owns these; re-exported so this script's
// public surface (and its unit test) is unchanged.
export { buildJobPayload, parsePort, resolveBaseUrl, shouldSkip };

// styleCatalog.js is the canonical accessor (STYLE_GROUPS + styleTextForId). It loaded styles.json
// with no `with { type: "json" }` attribute, which plain Node (which runs this CLI) rejects; SW-7479
// added the attribute (the Prompt Builder tile generator imports it under Node). This script still
// loads the SAME styles.json through createRequire (require() reads JSON natively) and
// reconstructs the two accessors with byte-identical semantics: a sub-style id → its `prompt`, a
// group id → that group's `description` (sc-13171). The unit test imports the REAL styleTextForId
// from styleCatalog.js and asserts this reconstruction matches, so any drift fails CI.
const require = createRequire(import.meta.url);
const CATALOG = require("../src/data/styles.json");
export const STYLE_GROUPS = CATALOG.groups;

// Per-style tailored thumbnail SUBJECT prompts, keyed by style id (sc-13135). Loaded through the
// same createRequire() shim as styles.json so plain Node reads the JSON natively. `prompts[id]` is
// the default reference prompt for each id; `referencePromptFallback` covers any id not present.
export const THUMBNAIL_PROMPTS = require("../src/data/styleThumbnailPrompts.json");

const STYLE_TEXT_BY_ID = new Map();
for (const group of STYLE_GROUPS) {
  STYLE_TEXT_BY_ID.set(group.id, group.description);
  for (const style of group.styles) {
    STYLE_TEXT_BY_ID.set(style.id, style.prompt);
  }
}

/** Free-text style prompt for a style/group id, or null when unknown (mirrors styleCatalog.js). */
function styleTextForId(id) {
  return id ? STYLE_TEXT_BY_ID.get(id) ?? null : null;
}

// Repo root (this file lives at apps/web/scripts/); the default --out is resolved from here so
// the script produces the same paths no matter the caller's CWD. Under plain Node import.meta.url
// is a file: URL; under Vitest it is a virtual scheme fileURLToPath rejects, so fall back to the
// CWD (apps/web) → repo root. The default out dir is never used for I/O in the tests, only here.
const REPO_ROOT = (() => {
  try {
    return fileURLToPath(new URL("../../../", import.meta.url));
  } catch {
    return resolve(process.cwd(), "..", "..");
  }
})();

const SIPS_BIN = "/usr/bin/sips";

const DEFAULTS = Object.freeze({
  // Global fallback subject; per-style prompts (styleThumbnailPrompts.json) are the real default,
  // and referencePromptForId only uses this raw value when --prompt is set explicitly.
  prompt: "a red fox in a snowy forest",
  // Set true only when the user passes --prompt (global override); see referencePromptForId.
  promptExplicit: false,
  model: "z_image_turbo",
  seed: 20240719,
  size: 1024,
  thumb: 128,
  // base is resolved from --base / --host / --port / env in parseArgs (see resolveBaseUrl); the
  // raw flag values below start unset so "not provided" is distinguishable from an explicit value.
  base: undefined,
  host: undefined,
  port: undefined,
  out: resolve(REPO_ROOT, "apps/web/public/style-thumbs"),
  project: null,
  keepFull: null,
  limit: null,
  concurrency: 1,
  dryRun: false,
  force: false,
});

// ---------------------------------------------------------------------------
// Pure logic (exported for the unit test — no I/O in here).
// ---------------------------------------------------------------------------

/**
 * Every style id to render, in stable order: for each of the 8 groups, the GROUP id (its
 * "overall" style, sc-13171) first, then each of that group's sub-style ids. Ids are globally
 * unique across the catalog, so the flat list has no duplicates (286 total for the shipped data).
 */
export function enumerateStyleIds() {
  const ids = [];
  for (const group of STYLE_GROUPS) {
    ids.push(group.id);
    for (const style of group.styles) {
      ids.push(style.id);
    }
  }
  return ids;
}

/**
 * Compose the exact outgoing `prompt` for one style id, wrapping the shared reference prompt in
 * the catalog style text. Resolves BOTH sub-style ids and group ids via styleTextForId (a group
 * id resolves to that group's description). Mirrors what the live studio preview sends.
 */
export function composeThumbnailPrompt(id, referencePrompt) {
  return composeStyledPrompt({ styleText: styleTextForId(id), userPrompt: referencePrompt });
}

/**
 * Resolve the reference (subject) prompt for one style id (sc-13135). Precedence:
 *   (a) an EXPLICIT --prompt flag (args.promptExplicit) → args.prompt for every id, else
 *   (b) the per-style tailored subject promptMap.prompts[id] if present, else
 *   (c) the fallback promptMap.referencePromptFallback (or the built-in DEFAULTS.prompt).
 * Pure — no I/O; promptMap is injected (defaults to the bundled THUMBNAIL_PROMPTS) so it is
 * unit-testable. The result is fed to composeThumbnailPrompt, which wraps it in the style text.
 */
export function referencePromptForId(id, args = {}, promptMap = THUMBNAIL_PROMPTS) {
  if (args.promptExplicit) {
    return args.prompt;
  }
  const perStyle = promptMap?.prompts?.[id];
  if (typeof perStyle === "string" && perStyle.trim() !== "") {
    return perStyle;
  }
  return promptMap?.referencePromptFallback ?? DEFAULTS.prompt;
}

/** Final thumbnail path for a style id: `<outDir>/<id>.png`. */
export function thumbnailPath(outDir, id) {
  return `${outDir}/${id}.png`;
}

/**
 * Parse `--flag value` / `--bool` argv into a resolved options object (DEFAULTS overlaid with
 * overrides). Unknown flags throw so a typo fails loud instead of silently no-op'ing. `env` is
 * injected so base-URL resolution (resolveBaseUrl) is testable without mutating process.env.
 */
export function parseArgs(argv, env = process.env) {
  const opts = { ...DEFAULTS };
  const toInt = (flag, raw) => {
    const n = Number.parseInt(raw, 10);
    if (!Number.isFinite(n)) {
      throw new Error(`${flag} expects an integer, got "${raw}"`);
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
      case "--prompt":
        opts.prompt = next();
        // Mark that the user set --prompt explicitly so referencePromptForId treats it as a
        // GLOBAL override over the per-style prompts (opts.prompt keeps its default otherwise).
        opts.promptExplicit = true;
        break;
      case "--model":
        opts.model = next();
        break;
      case "--seed":
        opts.seed = toInt(arg, next());
        break;
      case "--size":
        opts.size = toInt(arg, next());
        break;
      case "--thumb":
        opts.thumb = toInt(arg, next());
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
        opts.out = next();
        break;
      case "--keep-full":
        opts.keepFull = next();
        break;
      case "--limit":
        opts.limit = toInt(arg, next());
        break;
      case "--concurrency":
        opts.concurrency = toInt(arg, next());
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
  // Collapse --base / --host / --port / env into the single base URL the rest of the script uses.
  opts.base = resolveBaseUrl({ base: opts.base, host: opts.host, port: opts.port }, env);
  return opts;
}

// ---------------------------------------------------------------------------
// I/O helpers (only reached by main()).
// ---------------------------------------------------------------------------

function requireSips() {
  if (!existsSync(SIPS_BIN)) {
    throw new Error(
      `${SIPS_BIN} not found. This script relies on macOS \`sips\` to downscale thumbnails ` +
        `(sharp/ffmpeg are not available here). Run on macOS, or add a resize step.`,
    );
  }
}

function resizeToThumb(fullPath, thumbOut, thumbPx) {
  const result = spawnSync(SIPS_BIN, ["-z", String(thumbPx), String(thumbPx), fullPath, "--out", thumbOut], {
    encoding: "utf8",
  });
  if (result.status !== 0) {
    throw new Error(`sips resize failed: ${result.stderr || result.stdout || `exit ${result.status}`}`);
  }
}

/**
 * Generate one thumbnail end-to-end: submit → poll → download → sips-resize → write thumb.
 * The full-res PNG is written to a temp path, resized, then discarded (unless --keep-full).
 */
async function generateOne(opts, id) {
  const prompt = composeThumbnailPrompt(id, referencePromptForId(id, opts));
  const payload = buildJobPayload({
    prompt,
    model: opts.model,
    seed: opts.seed,
    size: opts.size,
    projectId: opts.project,
  });

  const { png: buf } = await renderImage(opts.base, payload);

  const fullPath = opts.keepFull
    ? `${opts.keepFull}/${id}.png`
    : `${opts.out}/.${id}.full.png`;
  writeFileSync(fullPath, buf);

  const thumbOut = thumbnailPath(opts.out, id);
  try {
    resizeToThumb(fullPath, thumbOut, opts.thumb);
  } finally {
    if (!opts.keepFull) {
      try {
        rmSync(fullPath, { force: true });
      } catch {
        // best-effort cleanup of the temp full-res file
      }
    }
  }
}

function printHelp() {
  console.log(
    [
      "generate-style-thumbnails — one preview thumbnail per style (sc-13135)",
      "",
      "Flags:",
      "  --prompt <text>     GLOBAL reference-prompt override for every id (default: per-style",
      "                      subjects from styleThumbnailPrompts.json; fallback \"a red fox in a snowy forest\")",
      "  --model <id>        gen model (default: z_image_turbo; krea_2_turbo = tuned look, ~20GB dl)",
      "  --seed <int>        fixed seed shared across styles (default: 20240719)",
      "  --size <px>         native gen size, sent as width+height (default: 1024)",
      "  --thumb <px>        final downscaled square size (default: 128)",
      "  --project <id>      target project (omit → auto-create a scratch project)",
      "  --base <url>        rust-api base URL, verbatim (overrides --host/--port and env)",
      "  --host <h>          rust-api host (default: $SCENEWORKS_API_HOST or 127.0.0.1)",
      "  --port <n>          rust-api port (default: $SCENEWORKS_API_PORT or 8000)",
      "  --out <dir>         thumbnail output dir (default: apps/web/public/style-thumbs)",
      "  --keep-full <dir>   also keep native-res PNGs here (default: discard after resize)",
      "  --limit <n>         only process the first N ids (testing)",
      "  --concurrency <n>   workers (default: 1, serial — one GPU)",
      "  --dry-run           compose + print payloads/paths; no network, no files",
      "  --force             regenerate even if <out>/<id>.png exists (default: skip existing)",
    ].join("\n"),
  );
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    return;
  }

  let ids = enumerateStyleIds();
  if (opts.limit != null) {
    ids = ids.slice(0, opts.limit);
  }

  if (opts.dryRun) {
    console.log(`DRY RUN — ${ids.length} id(s), no network calls, no files written.`);
    console.log(`target base: ${opts.base}`);
    console.log(
      opts.promptExplicit
        ? `reference: --prompt override "${opts.prompt}" applied to ALL ids\n`
        : "reference: per-style prompts (styleThumbnailPrompts.json), fallback for unknown ids\n",
    );
    ids.forEach((id, i) => {
      const reference = referencePromptForId(id, opts);
      const prompt = composeThumbnailPrompt(id, reference);
      const payload = buildJobPayload({
        prompt,
        model: opts.model,
        seed: opts.seed,
        size: opts.size,
        projectId: opts.project ?? "<auto-created-at-runtime>",
      });
      console.log(`[${i + 1}/${ids.length}] ${id} → ${thumbnailPath(opts.out, id)}`);
      console.log(`  reference: ${JSON.stringify(reference)}`);
      console.log(`  payload: ${JSON.stringify(payload)}`);
      console.log(`  prompt:  ${JSON.stringify(prompt)}\n`);
    });
    return;
  }

  requireSips();
  await assertApiReachable(opts.base);

  if (!opts.project) {
    opts.project = await createScratchProject(opts.base, "Style Thumbnails");
    console.log(`Auto-created scratch project: ${opts.project}`);
  }

  mkdirSync(opts.out, { recursive: true });
  if (opts.keepFull) {
    mkdirSync(opts.keepFull, { recursive: true });
  }

  if (opts.concurrency !== 1) {
    console.warn(`(--concurrency ${opts.concurrency} requested; running serially — one GPU worker.)`);
  }

  const total = ids.length;
  let generated = 0;
  let skipped = 0;
  const failed = [];

  for (let i = 0; i < total; i += 1) {
    const id = ids[i];
    const label = `[${i + 1}/${total}] ${id}`;
    const thumb = thumbnailPath(opts.out, id);

    if (shouldSkip(thumb, opts.force)) {
      skipped += 1;
      console.log(`${label} SKIP (exists)`);
      continue;
    }

    const { ok, error: lastErr } = await withRetries(() => generateOne(opts, id), { label });

    if (ok) {
      generated += 1;
      console.log(`${label} ✓`);
    } else {
      failed.push({ id, reason: lastErr?.message ?? "unknown" });
      console.error(`${label} FAIL(${lastErr?.message ?? "unknown"})`);
    }
  }

  console.log("\n─── Summary ───");
  console.log(`generated: ${generated}`);
  console.log(`skipped:   ${skipped}`);
  console.log(`failed:    ${failed.length}`);
  if (failed.length > 0) {
    console.log("failed ids:");
    for (const f of failed) {
      console.log(`  - ${f.id}: ${f.reason}`);
    }
  }
  console.log(`thumbnails: ${opts.out}`);

  if (failed.length > 0) {
    process.exitCode = 1;
  }
}

// Only run main() when invoked directly (not when imported by the test).
if (process.argv[1] && basename(process.argv[1]) === "generate-style-thumbnails.mjs") {
  main().catch((err) => {
    console.error(`fatal: ${err.message}`);
    process.exitCode = 1;
  });
}
