// SW-7371 (feature SW-F389): the MiniMax-H3-Image suite of the RefMod terminal harness. It drives the
// built app (API, job queue, worker, project files) through RefMods on still images, with the same
// owned app as the video suite (scripts/h3-refmod-terminal.mjs, whose cases are unchanged).
//
//   node scripts/h3-refmod-terminal-image.mjs preflight   no model: dispatch, pins, case plan, which
//                                                         model files this runner lacks
//   node scripts/h3-refmod-terminal-image.mjs models      download the missing model files and, when
//                                                         a Mac's cache is a network share, copy them to local disk
//                                                         (the phase fails when the disk has no room)
//   node scripts/h3-refmod-terminal-image.mjs campaign    build the app and run the cases
//   node scripts/h3-refmod-terminal-image.mjs stop        after a cancel: stop what is still running
//                                                         and finish the report
//
// Every picture it uses is synthetic: the run renders the subject itself and draws the reference
// shapes, so the evidence may hold images. It still refuses runner paths. The inference repository's
// own runs prove the engine (image quality, every RefMod kind, streaming); this proves the product.
//
// Environment, set by .github/workflows/h3-refmod-image-terminal.yml: H3RM_BACKEND (mlx|cuda),
// H3RM_SCENEWORKS_SHA, H3RM_INFERENCE_SHA, H3RM_EXPECTED_RUNNER, H3RM_REQUEST ({cuda_uuid?, cases?}),
// H3RM_WORK (run directory, deleted at the end), H3RM_EVIDENCE (uploaded), H3RM_MODEL_LIBRARY (a
// Hugging Face home), H3RM_STAGE (where a Mac puts its local copy), H3RM_INFERENCE_CHECKOUT.
// Local override: H3RM_SKIP_PIN_CHECK=1.
import assert from "node:assert/strict";
import { execFile as execFileCallback, spawn, spawnSync } from "node:child_process";
import { appendFileSync } from "node:fs";
import { appendFile, mkdir, readFile, readdir, rm, stat, writeFile } from "node:fs/promises";
import { registerHooks } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { promisify } from "node:util";
import {
  DEFAULT_RENDER, REFERENCE_MODEL, assertPins, cap, h3FrameCount, resolveCaptures, validateDispatch,
} from "./h3-refmod-terminal-plan.mjs";
import {
  EVIDENCE_REFUSED, OwnedApp, clipDelta, clipFrames, importLoraFile, installAdapters, outputOf,
  privateSpellings, projectFile, refModEntry, runCase, safetensorsBytes, saveJson, stripPaths, upload,
} from "./h3-refmod-terminal.mjs";
import { enterMacMetalExecution } from "./lib/apple-metal-execution-lock.mjs";
import { fileSha256, sha256 } from "./lib/file-sha256.mjs";
import { stripJsoncComments } from "./lib/jsonc.mjs";
import { expandSelector, readCatalog, readPatternEvidence, routeDownloadRows, snapshotDir } from "./tier2-ab.mjs";

const execFile = promisify(execFileCallback);
const SELF = fileURLToPath(import.meta.url);
const ROOT = path.resolve(path.dirname(SELF), "..");
const GIB = 1024 ** 3;

export const IMAGE_PLAN_ID = "sw-f389-h3-image-refmod-terminal-v1";
export const IMAGE_MODEL = "minimax_h3_image";
export const IMAGE_RUNNER_MLX = "nax-macos-2";
export const SLOT_CAP = 16;
// 1024x1024 at bf16: the size and tier the inference probe timed (run 47243374151).
const SIZE = 1024;
const STEPS = 6;
const TIER = "bf16";
// A public MiniMax-H3-Image LoRA under the model's own licence, the one the inference probe uses.
export const LORA = Object.freeze({
  key: "tanaami", repo: "syntaxdiffusion/tanaami-style-h3-image-lora", revision: "3804b381526a3e537c7961942ba4861a831b2d39",
  file: "tanaami_h3_image_lora_2000.safetensors", sha256: "67cd076a13358f604d87b60d560e4ae6434394e45cc4486b9172ad3a9c96e1ba",
});
// The shortest H3 video the earlier RefMod campaign rendered: 4 steps with the Reference turbo LoRA.
const TURBO = Object.freeze({ id: "minimax_h3_ref2v_turbo_4step", steps: 4 });
// What the worker charges per RefMod token (crates/sceneworks-worker/src/ref_mod_conditioning.rs):
// derived, never measured. The report puts the measured peaks beside it.
export const CHARGE_BYTES_PER_TOKEN = 253_824;
// The Mac worker is stopped above this physical footprint. The bf16 render measured 54.5 GB (SW-7104).
export const MLX_CAP_GIB = 80;
const MLX_HEADROOM_GIB = 10;
const MLX_WALL_SECONDS = 6 * 3600;
const RENDER_SECONDS = 3600;
// One submission can take the API's 300 s model-file check plus 180 s for the worker to prove a source
// (portable_admission.rs). A check cut off at 300 s goes on in the background and keeps every file it
// finished, so the same request is sent again, for at most this long.
const SUBMIT_REQUEST_MS = 600_000;
const MODEL_CHECK_SECONDS = 1800;
// Mean difference (0..255, decoded at 64x36) a RefMod must make to the same request without it.
const REFMOD_CONTRAST_MIN = 2;

const PROMPTS = Object.freeze({
  subject: "A studio photograph of a single hand-knitted owl toy: teal and mustard patchwork wings, one large purple button eye and one small orange button eye, a red and white striped scarf with a tiny brass bell. The whole toy stands centred on a plain light grey backdrop, soft even light.",
  scene: "A photograph of a knitted owl toy sitting on a wooden bookshelf beside old books, warm window light.",
  pictures: "A photograph of a knitted owl toy sitting on a wooden bookshelf, with the object from <Picture 1> on its left and the object from <Picture 2> on its right, warm window light.",
  video: "The knitted owl toy from the reference sits on a wooden bookshelf and turns its head slightly, warm window light.",
});

// Feature acceptance tests this suite does not run, and what already proves them.
export const EXISTING_EVIDENCE = Object.freeze({
  AT2: "Quality comparison (RefMod, native reference, neither; stacked, video and pooled RefMods): inference run 47243374151 on MLX and CUDA. Not repeated here.",
  AT3: "Full strength and retention use the stored latent unchanged: shared gen-core fixtures in ordinary CI. The product half (zero strength equals text to image) is image.zero-strength.",
  AT4: "Slot expansion, RoPE, row classes, PAG prefix, admission counts and the 16-slot error on both backends: unit tests in ordinary CI. The product half (the refusal a user sees) is image.refusals.",
  AT5: "Existing text-to-image, edit and LoRA behaviour, CI and the merge order: the final pull requests.",
  ENCODER: "A RefMod made with only MiniMax-H3-Image installed is byte-identical to one made with the H3 video encoder: runs 47226904190 (CUDA) and 47226899847 (MLX). create.json records which encoder this run used.",
});

// ── the plan ─────────────────────────────────────────────────────────────────────────────────
const image = (body) => ({
  projectId: cap("project.id"), requestedGpu: cap("env.requestedGpu"), mode: "text_to_image", model: IMAGE_MODEL,
  prompt: PROMPTS.scene, negativePrompt: "", seed: 7371, width: SIZE, height: SIZE, count: 1, loras: [],
  advanced: { steps: STEPS, mlxQuantize: 16, mlxQuantizeExplicit: true }, ...body,
});
const refMod = (of, strength = 1, options) => ({ id: cap(`${of}.refModId`), strength, ...(options ? { options } : {}) });

/**
 * The ordered cases. `needs` are the cases whose results one reads. A render states what it must
 * equal (`samePixelsAs`) or differ from (`differsFrom`, one case or several; `contrastMin` applies to
 * each). Every render is also held to the engine's own execution report: the reference slots it
 * packed must be exactly the request's images, RefMod copies and latent frames, at its strength and
 * step mixes. That proves each setting arrived without another render. Candle makes no report with a
 * LoRA loaded, so the LoRA cases rest on pixels.
 */
export function buildImagePlan(backend) {
  const STILL = "image.create-still", CLIP = "image.create-clip";
  const render = (id, at, proves, body, extra = {}) => ({ id, at, proves, kind: "render", jobType: "image_generate", request: image(body), ...extra });
  const cases = [
    { id: "image.setup", at: ["AT1"], kind: "setup", needs: [], proves: "project, licence acknowledgment, LoRA import, drawn reference shapes" },
    render("image.subject", ["AT1"], "the synthetic subject every RefMod is made from", { prompt: PROMPTS.subject, seed: 66 }, { needs: ["image.setup"] }),
    { id: STILL, at: ["AT1"], kind: "create", needs: ["image.subject"], proves: "a RefMod created through the app from one picture has one latent frame",
      request: { inputs: [{ kind: "asset", assetId: cap("image.subject.asset_id") }], recipe: { name: "sw7371 owl", conceptType: "identity" }, requestedGpu: cap("env.requestedGpu"), scope: "project" }, frames: { exactly: 1 } },
    { id: CLIP, at: ["AT1", "AT2"], kind: "create", needs: ["image.subject"], proves: "a RefMod created through the app from a clip has several latent frames",
      source: "clip", request: { inputs: [{ kind: "asset", assetId: cap("asset.clip") }], recipe: { name: "sw7371 owl clip", conceptType: "identity" }, requestedGpu: cap("env.requestedGpu"), scope: "project" }, frames: { atLeast: 2 } },
    render("image.plain", ["AT1", "AT3"], "the same request without a RefMod", {}, { needs: ["image.setup"] }),
    render("image.zero-strength", ["AT3"], "a RefMod at strength 0 gives exactly the text-to-image pixels and takes no slot",
      { refModIds: [refMod(STILL, 0)] }, { needs: [STILL, "image.plain"], samePixelsAs: "image.plain" }),
    render("image.refmod", ["AT1"], "a RefMod alone, with no reference image",
      { refModIds: [refMod(STILL)] }, { needs: [STILL, "image.plain"], differsFrom: "image.plain", contrastMin: REFMOD_CONTRAST_MIN }),
    render("image.natives", ["AT1"], "the same two reference images without a RefMod",
      { mode: "edit_image", prompt: PROMPTS.pictures, referenceAssetIds: [cap("asset.disc"), cap("asset.square")] }, { needs: ["image.setup"], jobType: "image_edit" }),
    render("image.refmod-natives", ["AT1"], "a RefMod beside two reference images: the engine packed both images and then the RefMod, and the RefMod changes the picture",
      { mode: "edit_image", prompt: PROMPTS.pictures, referenceAssetIds: [cap("asset.disc"), cap("asset.square")], refModIds: [refMod(STILL)] },
      { needs: [STILL, "image.natives"], jobType: "image_edit", differsFrom: "image.natives", contrastMin: REFMOD_CONTRAST_MIN }),
    render("image.lora", ["AT1"], "the same MiniMax-H3-Image LoRA without a RefMod",
      { loras: [{ id: cap("lora.id"), weight: 1 }] }, { needs: ["image.plain"], differsFrom: "image.plain", contrastMin: REFMOD_CONTRAST_MIN }),
    render("image.refmod-lora", ["AT1"], "a RefMod with a LoRA: different from the RefMod alone and from the LoRA alone",
      { refModIds: [refMod(STILL)], loras: [{ id: cap("lora.id"), weight: 1 }] },
      { needs: [STILL, "image.refmod", "image.lora"], differsFrom: ["image.refmod", "image.lora"], contrastMin: REFMOD_CONTRAST_MIN }),
    render("image.refmod-frames", ["AT1", "AT2"], "a multi-frame RefMod: the engine packed every latent frame, one slot each",
      { refModIds: [refMod(CLIP)] }, { needs: [CLIP, "image.plain"], differsFrom: "image.plain", contrastMin: REFMOD_CONTRAST_MIN }),
    render("image.composition", ["AT1"], "copies and retention through the app: the engine packed two copies, each at strength 0.5",
      { refModIds: [refMod(STILL, 1, { copies: 2 })], refModComposition: { retention: 0.5 } }, { needs: [STILL, "image.refmod"], differsFrom: "image.refmod" }),
    render("image.step-curve", ["AT1"], "a denoising-step curve through the app: the engine used the previewed mix at each step, and it changes over the render",
      { refModIds: [refMod(STILL)], refModComposition: { stepCurve: { direction: "concept_at_end", shape: "linear", value: 1 } } },
      { needs: [STILL, "image.refmod"], differsFrom: "image.refmod", stepMixes: STEPS }),
    { id: "image.refusals", at: ["AT4"], kind: "refusals", needs: [STILL, CLIP], proves: "more than 16 slots, another image model and a changed file are refused by name and queue nothing" },
    ...(backend === "cuda" ? [{
      id: "video.refmod", at: ["AT1"], kind: "video", needs: [STILL], proves: "MiniMax-H3 video still renders with the same RefMod after the loader it shares moved (SW-7367)",
      request: {
        projectId: cap("project.id"), requestedGpu: cap("env.requestedGpu"), model: REFERENCE_MODEL, mode: "reference_to_video", prompt: PROMPTS.video,
        seed: 7371, width: DEFAULT_RENDER.width, height: DEFAULT_RENDER.height, fps: DEFAULT_RENDER.fps, duration: DEFAULT_RENDER.duration,
        advanced: { steps: TURBO.steps }, loras: [{ id: TURBO.id, strength: 1 }], refModIds: [refMod(STILL)],
      },
    }] : []),
    { id: "image.restart", at: ["AT1"], kind: "restart", needs: [STILL, CLIP, "image.composition"], proves: "the source picture and clip are deleted, the app and worker restart, and both RefMods stay installed" },
    { id: "image.replay", at: ["AT1"], kind: "replay", needs: ["image.restart", "image.composition"], of: "image.composition", samePixelsAs: "image.composition",
      proves: "the image's own history record, read by the web app's replay code, renders the same pixels after the restart" },
  ];
  return cases;
}

/** `request.cases` and everything they need, or every case. */
export function selectImageCases(plan, wanted) {
  if (wanted === null) return new Set(plan.map((c) => c.id));
  const byId = new Map(plan.map((c) => [c.id, c])), selected = new Set();
  const visit = (id) => {
    assert.ok(byId.has(id), `request.cases names no case "${id}"; the cases are ${[...byId.keys()].join(", ")}`);
    if (selected.has(id)) return;
    selected.add(id);
    byId.get(id).needs.forEach(visit);
  };
  wanted.forEach(visit);
  return selected;
}

export function normalizeImageRequest(request) {
  const { cuda_uuid: cudaUuid = null, cases = null, ...unknown } = request;
  assert.deepEqual(Object.keys(unknown), [], "the image suite's request takes only cuda_uuid and cases");
  if (cases !== null) assert.ok(Array.isArray(cases) && cases.length > 0 && cases.every((id) => typeof id === "string"), "request.cases must be a non-empty list of case ids");
  return { cudaUuid, cases };
}

/** The slots a render packs: native images first, then each contributing RefMod's frames per copy. */
export function expectedSlots(request, framesOf) {
  const native = request.referenceAssetIds?.length ?? 0;
  const perRefMod = (request.refModIds ?? []).map((entry) => (entry.strength === 0 ? 0 : framesOf(entry.id) * (entry.options?.copies ?? 1)));
  return { native, perRefMod, total: native + perRefMod.reduce((a, b) => a + b, 0) };
}

/**
 * The slots the engine must report, in packed order: each native image, then each contributing
 * RefMod's copies and their latent frames at strength times retention (32-bit floats, as the engine
 * computes them). `latentOf` gives a RefMod's `{t, h, w}`.
 */
export function expectedPackedSlots(request, latentOf) {
  const slots = (request.referenceAssetIds ?? []).map((_, index) => ({ source: "image", index }));
  const retention = Math.fround(request.refModComposition?.retention ?? 1);
  for (const [index, entry] of (request.refModIds ?? []).filter((e) => e.strength !== 0).entries()) {
    const { t, h, w } = latentOf(entry.id), strength = Math.fround(Math.fround(entry.strength) * retention);
    for (let copy = 0; copy < (entry.options?.copies ?? 1); copy += 1) for (let frame = 0; frame < t; frame += 1) slots.push({ source: "refmod", index, copy, frame, latent: [h, w], strength });
  }
  return slots;
}

const findKey = (value, key) => {
  if (!value || typeof value !== "object") return undefined;
  if (!Array.isArray(value) && key in value) return value[key];
  for (const child of Object.values(value)) { const found = findKey(child, key); if (found !== undefined) return found; }
  return undefined;
};
const fromBits = (bits) => new Float32Array(new Uint32Array([bits]).buffer)[0];

/**
 * The reference slots and step mixes in a job's execution receipt, which the engine writes from the
 * request it received. MLX and Candle nest the same fact differently. Null when the engine gave no
 * report; no slots when it reported a render without references.
 */
export function engineSlots(receipt) {
  const policy = findKey(receipt, "quality_policy");
  if (policy === undefined) return null;
  const fact = findKey(policy, "h3_image_reference_slots");
  return {
    slots: (findKey(fact, "slots") ?? []).map(({ strength_bits: bits, ...slot }) => (bits === undefined ? slot : { ...slot, strength: fromBits(bits) })),
    step_mixes: (findKey(fact, "step_mix_bits") ?? []).map(fromBits),
  };
}

export function readInputs(env, platform = process.platform) {
  const backend = env.H3RM_BACKEND;
  const dispatch = { sceneworksSha: env.H3RM_SCENEWORKS_SHA, inferenceSha: env.H3RM_INFERENCE_SHA, backend, expectedRunner: env.H3RM_EXPECTED_RUNNER, runnerName: env.RUNNER_NAME };
  validateDispatch(dispatch);
  if (backend === "mlx") assert.equal(dispatch.expectedRunner, IMAGE_RUNNER_MLX, `the MLX image suite runs on ${IMAGE_RUNNER_MLX} only`);
  if (env.RUNNER_NAME) assert.equal(platform === "darwin" ? "mlx" : "cuda", backend, `a ${platform} runner cannot run the ${backend} lane`);
  const options = normalizeImageRequest(JSON.parse(env.H3RM_REQUEST || "{}"));
  const plan = buildImagePlan(backend);
  return { backend, dispatch, options, plan, selected: selectImageCases(plan, options.cases) };
}

// ── model files ──────────────────────────────────────────────────────────────────────────────
/** Every pinned file the cases read, as `[{repo, revision, files}]`, from the app's own catalog. */
export async function requiredSnapshots({ backend, selected, hub, root = ROOT, platform = backend === "mlx" ? "darwin" : "win32" }) {
  const [catalog, listings] = await Promise.all([readCatalog(root), readPatternEvidence(root)]);
  const rowsOf = (id, tier) => routeDownloadRows(catalog.find((m) => m.id === id), { platform, tier }).required;
  const merge = (rows) => {
    const merged = new Map();
    for (const { repo, revision, files } of rows) {
      const key = `${repo}@${revision}`;
      const names = files.flatMap((f) => (f.includes("*") ? expandSelector(f, listings.get(key) ?? []) : [f]));
      assert.ok(names.length, `${key}: config/download-pattern-evidence.json lists no file for ${files.join(", ")}`);
      if (!merged.has(key)) merged.set(key, { repo, revision, files: new Set() });
      for (const name of names) merged.get(key).files.add(name);
    }
    return [...merged.values()].map((s) => ({ ...s, files: [...s.files].sort() }));
  };
  const rows = [...rowsOf(IMAGE_MODEL, TIER), { repo: LORA.repo, revision: LORA.revision, files: [LORA.file] }];
  if (selected.has("video.refmod")) {
    // The video app picks an installed tier itself: use one this runner has, else fetch the default.
    let tier = "q4";
    for (const candidate of ["q4", "q8", "bf16"]) if (!(await missingFiles(hub, merge(rowsOf(REFERENCE_MODEL, candidate)))).length) { tier = candidate; break; }
    rows.push(...rowsOf(REFERENCE_MODEL, tier));
    const { loras } = JSON.parse(stripJsoncComments(await readFile(path.join(root, "config", "manifests", "builtin.loras.jsonc"), "utf8")));
    const { repo, revision, file } = loras.find((l) => l.id === TURBO.id).source;
    rows.push({ repo, revision, files: [file] });
  }
  return merge(rows);
}

/** The snapshots with only the files `hub` lacks; a snapshot it holds completely is left out. */
export async function missingFiles(hub, snapshots) {
  const present = (file) => stat(file).then((s) => s.isFile() && s.size > 0, () => false);
  const out = [];
  for (const s of snapshots) {
    const files = [];
    for (const name of s.files) if (!(await present(path.join(snapshotDir(hub, s.repo, s.revision), ...name.split("/"))))) files.push(name);
    if (files.length) out.push({ ...s, files });
  }
  return out;
}

/** Run a child with its output on ours; `capture` returns its stdout instead. */
function runTool(command, args, { env = process.env, capture = false, spawnImpl = spawn } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawnImpl(command, args, { cwd: ROOT, env, stdio: ["ignore", capture ? "pipe" : "inherit", "inherit"], windowsHide: true });
    let out = "";
    child.stdout?.on("data", (chunk) => { out += chunk; });
    child.once("error", reject);
    child.once("exit", (code) => (code === 0 ? resolve(out) : reject(new Error(`${path.basename(command)} ${path.basename(args.find((a) => /\.py$/.test(a)) ?? "")} failed (exit ${code})`))));
  });
}

/**
 * Fetch the files this runner's Hugging Face cache lacks, then make them local. The Mac's cache can be
 * a network share, where every render would read ~125 GB again, so inference's
 * stage_snapshots_locally.py copies them to H3RM_STAGE, hash-checked. Without room for them plus 50 GB
 * the script fails, and so does this phase: it never falls back to rendering from the share. It copies
 * only what the image suite reads, so a staged Mac holds no H3 video encoder and creates its
 * RefMods with H3-Image's own.
 */
export async function models(env, { run = runTool } = {}) {
  const { backend, selected } = readInputs(env);
  const library = env.H3RM_MODEL_LIBRARY, hub = path.join(library, "hub");
  await mkdir(hub, { recursive: true });
  const snapshots = await requiredSnapshots({ backend, selected, hub });
  const missing = await missingFiles(hub, snapshots);
  const started = Date.now();
  const count = (list) => list.reduce((n, s) => n + s.files.length, 0);
  console.log(`model files: ${count(snapshots)} needed, ${count(missing)} missing from this runner's cache`);
  if (missing.length) {
    const venv = path.join(env.RUNNER_TEMP, `h3-refmod-image-hf-${env.GITHUB_RUN_ID}-${env.GITHUB_RUN_ATTEMPT}`);
    const win = process.platform === "win32";
    const python = path.join(venv, ...(win ? ["Scripts", "python.exe"] : ["bin", "python"]));
    const hf = { ...env, HF_HUB_CACHE: hub, HF_HUB_DISABLE_XET: "1", HF_HUB_DISABLE_IMPLICIT_TOKEN: "1", HF_HUB_DISABLE_TELEMETRY: "1", HF_HUB_OFFLINE: "0" };
    await run(win ? "py" : "python3.12", [...(win ? ["-3.12"] : []), "-I", "-m", "venv", venv]);
    await run(python, ["-I", "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "-r", path.join(ROOT, ".github", "requirements-hf.txt")]);
    for (const [i, plan] of missing.entries()) {
      console.log(`downloading ${plan.files.length} file(s) of ${plan.repo}@${plan.revision.slice(0, 12)}`);
      const file = path.join(env.RUNNER_TEMP, `h3-refmod-image-provision-${i}.json`);
      await writeFile(file, JSON.stringify(plan));
      for (let attempt = 1; ; attempt += 1) {
        try { await run(python, ["-I", "-B", path.join(ROOT, "scripts", "ci", "sensenova_product_provision.py"), file, `${file}.receipt`], { env: hf }); break; } catch (error) {
          if (attempt === 3) throw error;
          console.log(`::warning::${plan.repo} download attempt ${attempt} failed`);
        }
      }
    }
    assert.deepEqual(await missingFiles(hub, snapshots), [], "model files are still missing after the download");
  }
  let use = hub;
  if (backend === "mlx") {
    const copies = snapshots.flatMap((s) => ["--copy", path.relative(hub, snapshotDir(hub, s.repo, s.revision)), ...s.files]);
    const out = await run("python3.12", ["-I", path.join(env.H3RM_INFERENCE_CHECKOUT, "scripts", "ci", "stage_snapshots_locally.py"), "--hub", hub, "--dest", path.join(env.H3RM_STAGE, "hub"), ...copies], { capture: true });
    use = out.trim().split("\n").at(-1);
    assert.ok((await stat(use).catch(() => null))?.isDirectory(), "the staging script named no hub directory");
    // The copy holds snapshots only; give each repository the `main` reference a download writes.
    if (use !== hub) for (const repo of snapshots) {
      const refs = path.join(path.dirname(path.dirname(snapshotDir(use, repo.repo, repo.revision))), "refs");
      await mkdir(refs, { recursive: true });
      await writeFile(path.join(refs, "main"), repo.revision);
    }
  }
  const record = {
    snapshots: snapshots.map((s) => ({ repo: s.repo, revision: s.revision, files: s.files.length })),
    downloaded: missing.map((s) => ({ repo: s.repo, files: s.files.length })),
    copied_to_local_disk: use !== hub, seconds: Math.round((Date.now() - started) / 1000),
  };
  await mkdir(env.H3RM_EVIDENCE, { recursive: true });
  await saveJson(path.join(env.H3RM_EVIDENCE, "models.json"), record);
  if (env.GITHUB_ENV) await appendFile(env.GITHUB_ENV, `H3RM_MODEL_LIBRARY=${path.dirname(use)}\n`);
  console.log(JSON.stringify(record));
  return { ...record, library: path.dirname(use) };
}

// ── the owned app, with a Mac memory guard and a stop that a cancel can use ──────────────────
/** Free unified memory in GiB as `memory_pressure` reports it, or null. */
function freeMacMemoryGib() {
  const free = spawnSync("/usr/bin/memory_pressure", ["-Q"], { encoding: "utf8" }).stdout?.match(/free percentage: (\d+)%/);
  return free ? (os.totalmem() * Number(free[1])) / 100 / GIB : null;
}

const processLog = (work) => path.join(work, "processes.jsonl");
const recordProcess = (work, pid, match) => appendFileSync(processLog(work), `${JSON.stringify({ pid, match })}\n`);

export class ImageApp extends OwnedApp {
  constructor({ freeMemoryGib = freeMacMemoryGib, ...options }) {
    super({ submitTimeoutMs: SUBMIT_REQUEST_MS, ...options });
    this.freeMemoryGib = freeMemoryGib;
    const spawnPlain = this.spawnImpl;
    // Every child is recorded, so `stop` can find what a cancelled job left running.
    this.spawnImpl = (command, args, spawnOptions) => {
      const guarded = this.backend === "mlx" && spawnOptions.env?.SCENEWORKS_WORKER_ONLY === "1";
      const child = guarded
        ? spawnPlain("python3.12", ["-I", path.join(ROOT, "scripts", "ci", "iris-mlx-real-weights", "tree_guard.py"), String(MLX_CAP_GIB), String(MLX_WALL_SECONDS), this.treeLog(), "--", command, ...args], spawnOptions)
        : spawnPlain(command, args, spawnOptions);
      child.guarded = guarded;
      if (child.pid) recordProcess(this.work, child.pid, guarded ? "tree_guard.py" : path.basename(command));
      if (command === "cargo") { this.buildProcess = child; child.once("exit", () => { this.buildProcess = null; }); }
      return child;
    };
  }
  treeLog() { return path.join(this.work, `worker-${this.epoch}-output.log`); }
  /** The file the worker's own log lines are in. */
  get workerLog() { return this.worker?.logFile ?? null; }
  /**
   * On a Mac the worker runs under the repository's footprint guard: SIGTERM above MLX_CAP_GIB. The
   * driver then sees a dead worker, fails the case with its last log lines and writes the report.
   */
  async spawnService(name, extraEnv, options) {
    if (name === "worker" && this.backend === "mlx") {
      const free = this.freeMemoryGib();
      assert.ok(free !== null && free >= MLX_CAP_GIB + MLX_HEADROOM_GIB, `not started: ${free === null ? "unknown" : free.toFixed(1)} GiB of memory free, and the ${MLX_CAP_GIB} GiB worker cap needs ${MLX_CAP_GIB + MLX_HEADROOM_GIB}`);
    }
    const child = await super.spawnService(name, extraEnv, options);
    if (child.guarded) { child.guardLog = child.logFile; child.logFile = this.treeLog(); }
    return child;
  }
  async deathReport(child) {
    const guard = child.guardLog ? (await readFile(child.guardLog, "utf8").catch(() => "")).split("\n").filter((l) => l.startsWith("GUARD") || l.startsWith("exit=")).join("; ") : "";
    return `${guard ? `${guard}; ` : ""}${await super.deathReport(child)}`;
  }
  /** SIGTERM the guarded worker, not its guard: the guard then outlives it and prints its peak. */
  signal(child, force) {
    if (child.guarded && !force) spawnSync("/usr/bin/pkill", ["-TERM", "-P", String(child.pid)]);
    else super.signal(child, force);
  }
  // A Metal worker gets two minutes to finish its step before it is killed.
  async kill(child, options) { return super.kill(child, { ...options, ...(this.backend === "mlx" ? { graceMs: 120_000 } : {}) }); }
  async waitJob(id, options = {}) {
    this.currentJob = id;
    try { return await super.waitJob(id, { seconds: RENDER_SECONDS, ...options }); } finally { this.currentJob = null; }
  }
  assertRunning() { if (this.interrupted) throw Object.assign(new Error(this.interrupted), { fatal: true }); }
  async waitFor(fn, seconds, label) { return super.waitFor(async () => { this.assertRunning(); return fn(); }, seconds, label); }
  async start() { this.assertRunning(); return super.start(); }
  /** Stop everything once; every wait then fails with `reason`. */
  async interrupt(reason) {
    if (this.interrupted) return;
    this.interrupted = reason;
    this.buildProcess?.kill("SIGTERM");
    await this.stop();
  }
  // A stop already under way is awaited before another, so the report is written with nothing running.
  async stop() {
    const before = this.stopping;
    this.stopping = (async () => { await before; await super.stop(); })();
    await this.stopping;
  }
  /** How the worker's physical memory peaked over its life, per start (Mac only). */
  async guardPeaks() {
    const out = [];
    for (let epoch = 1; epoch <= this.epoch; epoch += 1) {
      const line = (await readFile(path.join(this.work, `worker-${epoch}.log`), "utf8").catch(() => "")).split("\n").find((l) => l.startsWith("exit="));
      const value = (key) => Number(line?.match(new RegExp(`${key}=(\\d+)`))?.[1]) || null;
      if (line) out.push({ app_start: epoch, peak_tree_sampled_bytes: value("peak_tree_sampled_bytes"), tree_lifetime_max_sum_bytes: value("tree_lifetime_max_sum_bytes"), stopped: line.match(/stopped="([^"]+)"/)?.[1] ?? null });
    }
    return out;
  }
}

// ── measurements ─────────────────────────────────────────────────────────────────────────────
/**
 * What admission planned for one render, from the worker's log lines of that render: the selected
 * strategy, and the estimated peak before and after its safety margin. The worker logs the peak only
 * for an estimated candidate, and its Mac memory limit only when one applied; a missing one is null.
 */
export function admissionFromLog(text) {
  const out = { strategy: null, basis: null, raw_peak_bytes: null, admitted_peak_bytes: null, mlx_limit_bytes: null };
  for (const line of text.split("\n")) {
    if (!line.includes("{")) continue;
    let event; try { event = JSON.parse(line.slice(line.indexOf("{"))); } catch { continue; }
    if (event.event === "generation_memory_policy_applied") out.strategy = event.strategy ?? out.strategy;
    if (event.event === "mlx_request_memory_limit_applied") out.mlx_limit_bytes = Number(event.evidenceCeilingBytes) || out.mlx_limit_bytes;
    if (event.widened_peak_bytes !== undefined && JSON.stringify(event).includes("selection uses an estimate-backed candidate")) {
      Object.assign(out, { strategy: event.strategy ?? out.strategy, basis: event.basis ?? null, raw_peak_bytes: Number(event.raw_peak_bytes), admitted_peak_bytes: Number(event.widened_peak_bytes) });
    }
  }
  out.admitted_peak_bytes ??= out.mlx_limit_bytes;
  return out;
}

async function measurements(app, jobId, logFile, logStart) {
  let metrics = null;
  // The worker posts its measurements just after it completes the job.
  for (let i = 0; i < 10 && !metrics?.peakMemoryBytes; i += 1) {
    if (i) await new Promise((resolve) => setTimeout(resolve, 500));
    metrics = (await app.call("GET", `/api/v1/jobs/${encodeURIComponent(jobId)}/metrics`)).value;
  }
  const log = logFile ? (await readFile(logFile).catch(() => Buffer.alloc(0))).subarray(logStart).toString("utf8") : "";
  const admission = admissionFromLog(log);
  const peak = metrics?.peakMemoryBytes ?? null;
  return {
    total_ms: metrics?.totalMs ?? null, load_ms: metrics?.loadMs ?? null, sample_ms: metrics?.sampleMs ?? null, decode_ms: metrics?.decodeMs ?? null,
    peak_memory_bytes: peak, ...admission,
    peak_over_admitted: peak && admission.admitted_peak_bytes ? Number((peak / admission.admitted_peak_bytes).toFixed(4)) : null,
  };
}

/**
 * The measured memory of each RefMod render beside the charge the app derives for it. The baseline is
 * image.plain: the same request without a RefMod. The derived column is the per-token charge only; a
 * step curve's own workspace is not in it. Reported, never a gate.
 */
export function memoryReport(cases) {
  const plain = cases.find((c) => c.id === "image.plain")?.measured?.peak_memory_bytes ?? null;
  return cases.filter((c) => c.measured && c.kind !== "video").map((c) => ({
    case: c.id, peak_memory_bytes: c.measured.peak_memory_bytes, admitted_peak_bytes: c.measured.admitted_peak_bytes, peak_over_admitted: c.measured.peak_over_admitted, strategy: c.measured.strategy,
    refmod_tokens: c.slots?.refmod_tokens ?? 0, derived_charge_bytes: (c.slots?.refmod_tokens ?? 0) * CHARGE_BYTES_PER_TOKEN,
    measured_over_plain_bytes: plain !== null && c.measured.peak_memory_bytes !== null ? c.measured.peak_memory_bytes - plain : null,
  }));
}

const ffmpeg = async (args, options = {}) => {
  // execFile's message carries the whole command line, with runner paths: name only what failed.
  try { return (await execFile("ffmpeg", ["-v", "error", "-y", ...args], { maxBuffer: 1 << 28, ...options })).stdout; } catch (error) { throw new Error(`ffmpeg failed (${error.code ?? "unknown"}): ${stripPaths(String(error.stderr ?? "")).slice(0, 500)}`); }
};

/** Decoded RGB of an image: its size, its digest, and how much its pixels vary. */
export async function decodedPixels(file, { width = SIZE, height = SIZE } = {}) {
  const rgb = await ffmpeg(["-i", file, "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"], { encoding: "buffer" });
  assert.equal(rgb.length, width * height * 3, `the image is not ${width}x${height}`);
  let sum = 0, squares = 0;
  for (const v of rgb) { sum += v; squares += v * v; }
  const mean = sum / rgb.length;
  return { pixels_sha256: sha256(rgb), pixel_stddev: Number(Math.sqrt(squares / rgb.length - mean * mean).toFixed(3)) };
}

// ── the web app's own replay ─────────────────────────────────────────────────────────────────
/**
 * The request Image Studio builds to regenerate a stored image: apps/web/src/regenerateImage.js, run
 * as is. The module is written for Vite, so Node needs two shims: JSON imports, and `import.meta.env`.
 */
export async function webReplayRequest(asset) {
  const web = pathToFileURL(path.join(ROOT, "apps", "web", "src") + path.sep).href;
  const hooks = registerHooks({
    load(url, context, next) {
      if (!url.startsWith(web)) return next(url, context);
      if (url.endsWith(".json")) return next(url, { ...context, importAttributes: { type: "json" } });
      const loaded = next(url, context);
      return { ...loaded, source: String(loaded.source).replaceAll("import.meta.env", "({})") };
    },
  });
  try { return (await import(`${web}regenerateImage.js`)).imageRecipeRequest(asset); } finally { hooks.deregister(); }
}

// ── evidence ─────────────────────────────────────────────────────────────────────────────────
const EVIDENCE_NAME = /^[a-z0-9.-]+\.(?:json|png|html|txt)$/;

// Every key and string of a JSON value: an escaped quote in the file's own text can look like a path.
const textOf = (value) => (typeof value === "string" ? [value] : value && typeof value === "object" ? Object.entries(value).flatMap(([k, v]) => [k, ...textOf(v)]) : []);

/** Files that may not be uploaded: an unexpected kind, or any runner path, in text or inside an image. */
export async function evidenceViolations(dir, secrets) {
  const out = [];
  for (const name of await readdir(dir)) {
    if (name === EVIDENCE_REFUSED) continue;
    if (!EVIDENCE_NAME.test(name)) { out.push({ file: name, reason: "unexpected file" }); continue; }
    const bytes = await readFile(path.join(dir, name)), text = bytes.toString("latin1");
    const spelled = secrets.flatMap((s) => [...privateSpellings(s), s.replaceAll("\\", "/")]);
    if (spelled.some((s) => text.includes(s) || bytes.includes(Buffer.from(s)))) out.push({ file: name, reason: "runner path" });
    else if (!name.endsWith(".png") && (name.endsWith(".json") ? textOf(JSON.parse(text)) : [text]).some((t) => stripPaths(t) !== t)) out.push({ file: name, reason: "absolute path" });
  }
  return out;
}

async function enforceEvidence(dir, secrets) {
  const violations = await evidenceViolations(dir, secrets);
  if (!violations.length) return;
  for (const { file } of violations) await rm(path.join(dir, file), { force: true, recursive: true });
  await writeFile(path.join(dir, EVIDENCE_REFUSED), `evidence refused: ${violations.length} file(s) removed; nothing in this directory may be uploaded\n`);
  throw new Error(`evidence refused: ${violations.map((v) => `${v.reason} (${path.extname(v.file) || "no extension"})`).join(", ")}`);
}

const gb = (bytes) => (bytes == null ? "–" : `${(bytes / 1e9).toFixed(2)}`);
const html = (value) => String(value ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/** A labelled page of every render, and one plain grid of the same images in the same order. */
export async function contactSheet(evidence, receipt) {
  const shown = receipt.cases.filter((c) => c.image);
  if (!shown.length) return;
  const tiles = shown.map((c) => `<figure><img src="${html(c.image)}" alt="${html(c.id)}"><figcaption><b>${html(c.id)}</b> (${html(c.status)})<br>${html(c.proves)}<br>${c.seconds ?? "–"} s · peak ${gb(c.measured?.peak_memory_bytes)} GB · admitted ${gb(c.measured?.admitted_peak_bytes)} GB · ${c.slots?.total ?? 0} slot(s)</figcaption></figure>`);
  await writeFile(path.join(evidence, "contact-sheet.html"), `<!doctype html><meta charset="utf-8"><title>H3-Image RefMods, ${html(receipt.identity.backend)}</title><style>body{font:14px system-ui;margin:16px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px}figure{margin:0}img{width:100%}</style><h1>MiniMax-H3-Image RefMods through the app: ${html(receipt.identity.backend)}, ${html(receipt.status)}</h1><p>Every image is machine-generated with MiniMax-H3 models from synthetic references.</p><main>${tiles.join("")}</main>\n`);
  const columns = 4, rows = Math.ceil(shown.length / columns);
  const scaled = shown.map((_, i) => `[${i}:v]scale=320:320:force_original_aspect_ratio=decrease,pad=320:320:(ow-iw)/2:(oh-ih)/2,setsar=1,format=rgb24[t${i}]`);
  await ffmpeg([...shown.flatMap((c) => ["-i", path.join(evidence, c.image)]), "-filter_complex", `${scaled.join(";")};${shown.map((_, i) => `[t${i}]`).join("")}concat=n=${shown.length}:v=1:a=0,tile=${columns}x${rows}`, "-frames:v", "1", "-map_metadata", "-1", path.join(evidence, "contact-sheet.png")]);
  receipt.contact_sheet = { file: "contact-sheet.png", labelled: "contact-sheet.html", columns, order: shown.map((c) => c.id) };
}

export function imageVerdict(receipt) {
  const of = (status) => receipt.cases.filter((c) => c.status === status).map((c) => c.id);
  const unfinished = receipt.cases.filter((c) => !["passed", "not_selected"].includes(c.status)).map((c) => c.id);
  return { status: unfinished.length === 0 && of("passed").length ? "passed" : "failed", complete: of("not_selected").length === 0, failed: of("failed"), blocked: of("blocked"), not_selected: of("not_selected") };
}

export function summarizeImage(receipt) {
  return {
    plan_id: receipt.plan_id, backend: receipt.identity.backend, runner: receipt.identity.runner_name, status: receipt.status, error: receipt.error ?? null, verdict: receipt.verdict ?? null,
    by_acceptance_test: Object.fromEntries(["AT1", "AT2", "AT3", "AT4"].map((at) => [at, Object.fromEntries(receipt.cases.filter((c) => c.at.includes(at)).map((c) => [c.id, c.status]))])),
    existing_evidence: receipt.existing_evidence, seconds: Object.fromEntries(receipt.cases.filter((c) => c.seconds != null).map((c) => [c.id, c.seconds])), memory: receipt.memory ?? null,
  };
}

/** Write the report from `receipt`, whatever state the run ended in, then check what may be uploaded. */
async function finishReport({ evidence, receipt, secrets }) {
  receipt.memory = memoryReport(receipt.cases);
  receipt.verdict = imageVerdict(receipt);
  receipt.finished_at = new Date().toISOString();
  await contactSheet(evidence, receipt).catch((error) => { receipt.contact_sheet = { error: stripPaths(error.message) }; });
  await saveJson(path.join(evidence, "receipt.json"), receipt);
  await saveJson(path.join(evidence, "summary.json"), summarizeImage(receipt));
  await enforceEvidence(evidence, secrets);
}

const secretsOf = (env) => [env.H3RM_WORK, env.H3RM_EVIDENCE, env.H3RM_MODEL_LIBRARY, env.H3RM_STAGE, env.RUNNER_TEMP, ROOT, os.homedir()].filter(Boolean).map((p) => path.resolve(p)); // dev-host: allow-path redaction

// ── phases ───────────────────────────────────────────────────────────────────────────────────
export async function preflight(env, { modelCheck = true } = {}) {
  const inputs = readInputs(env);
  if (env.H3RM_SKIP_PIN_CHECK !== "1") {
    const manifests = await Promise.all(["Cargo.toml", "crates/sceneworks-worker/Cargo.toml"].map((f) => readFile(path.join(ROOT, f), "utf8")));
    assertPins(manifests, await readFile(path.join(ROOT, "Cargo.lock"), "utf8"), inputs.dispatch.inferenceSha);
  }
  for (const tool of ["ffmpeg", "ffprobe"]) assert.equal(spawnSync(tool, ["-version"]).status, 0, `${tool} is required on PATH`);
  const receipt = {
    schema_version: 1, kind: "h3_image_refmod_terminal", plan_id: IMAGE_PLAN_ID, status: "passed",
    identity: { backend: inputs.backend, sceneworks_sha: inputs.dispatch.sceneworksSha, inference_sha: inputs.dispatch.inferenceSha, expected_runner: inputs.dispatch.expectedRunner, runner_name: env.RUNNER_NAME ?? null },
    references: "synthetic: the run renders its subject and draws its reference shapes", existing_evidence: EXISTING_EVIDENCE,
    render: { width: SIZE, height: SIZE, steps: STEPS, tier: TIER }, started_at: new Date().toISOString(),
    cases: inputs.plan.map(({ id, at, kind, proves, needs, request }) => ({ id, at, kind, proves, needs, request: request ?? null, status: inputs.selected.has(id) ? "pending" : "not_selected" })),
  };
  if (modelCheck) {
    const hub = path.join(env.H3RM_MODEL_LIBRARY, "hub");
    const missing = await missingFiles(hub, await requiredSnapshots({ ...inputs, hub }));
    receipt.models_missing = missing.map((s) => ({ repo: s.repo, files: s.files.length }));
  }
  await mkdir(env.H3RM_EVIDENCE, { recursive: true });
  await saveJson(path.join(env.H3RM_EVIDENCE, "preflight.json"), receipt);
  await enforceEvidence(env.H3RM_EVIDENCE, secretsOf(env));
  return { ...inputs, receipt };
}

export async function campaign(env, { App = ImageApp } = {}) {
  const { backend, plan, selected, receipt } = await preflight(env, { modelCheck: false });
  const work = env.H3RM_WORK, evidence = env.H3RM_EVIDENCE, secrets = secretsOf(env);
  assert.ok(work && path.resolve(work) !== path.resolve(evidence), "the run directory must be separate from the uploaded evidence");
  await mkdir(work, { recursive: true });
  recordProcess(work, process.pid, path.basename(SELF));
  receipt.status = "running";
  const save = () => saveJson(path.join(evidence, "receipt.json"), receipt);
  const app = new App({ backend, work, modelLibrary: env.H3RM_MODEL_LIBRARY, env });
  const recordError = (error) => stripPaths(String(error?.message ?? error), secrets).slice(0, 4000);
  const captures = { env: { requestedGpu: app.gpuId }, asset: {} };
  const onSignal = (signal) => {
    console.log(`stopping: the run received ${signal}`);
    app.interrupt(`the run was stopped by ${signal}`).catch((error) => { receipt.cleanup_error = recordError(error); });
  };
  process.on("SIGINT", onSignal); process.on("SIGTERM", onSignal);
  let doing = "building the app", since = Date.now();
  const progress = (text) => { doing = text; since = Date.now(); console.log(`${new Date().toISOString()} ${text}`); };
  const ticker = setInterval(async () => {
    const job = app.currentJob ? (await app.call("GET", `/api/v1/jobs/${encodeURIComponent(app.currentJob)}`)).value : null;
    console.log(`${new Date().toISOString()} ${doing}: ${Math.round((Date.now() - since) / 1000)} s${job?.status ? `, job ${job.status}, ${stripPaths(String(job.message ?? ""), secrets)}` : app.submitting ? `, ${app.submitting}` : ""}`);
  }, 60_000);
  ticker.unref();
  try {
    progress("building the app");
    receipt.build = { ...(await app.build()), seconds: Math.round((Date.now() - since) / 1000) };
    progress("starting the app");
    await app.start();
    Object.assign(receipt, { model_library: app.library ?? null, worker: app.workerId });
    await save();
    for (const c of plan.filter(({ id }) => selected.has(id))) {
      app.assertRunning();
      const r = receipt.cases.find(({ id }) => id === c.id);
      const blockedBy = c.needs.filter((id) => receipt.cases.find((x) => x.id === id).status !== "passed");
      if (blockedBy.length) { Object.assign(r, { status: "blocked", error: `needs ${blockedBy.join(", ")}` }); await save(); continue; }
      progress(c.id);
      r.status = "running"; r.started_at = new Date().toISOString();
      await save();
      const submitsBefore = app.submits?.length ?? 0;
      try {
        // Facts are kept as they are learned, so a failed case still reports its image and timings.
        await runImageCase(c, { app, captures, work, evidence, record: r, backend });
        r.status = "passed";
      } catch (error) { r.status = "failed"; r.error = recordError(error); }
      r.submits = (app.submits ?? []).slice(submitsBefore);
      r.finished_at = new Date().toISOString();
      console.log(`${c.id}: ${r.status}${r.seconds != null ? ` in ${r.seconds} s` : ""}${r.error ? `: ${r.error}` : ""}`);
      await save();
    }
    app.assertRunning();
    receipt.status = imageVerdict(receipt).status;
  } catch (error) {
    receipt.status = app.interrupted ? "interrupted" : "failed";
    receipt.error = recordError(error);
  } finally {
    clearInterval(ticker);
    progress("stopping the app and writing the report");
    await app.stop().catch((error) => { receipt.cleanup_error = recordError(error); });
    receipt.worker_memory = await app.guardPeaks?.() ?? [];
    if (receipt.status !== "passed") await writeFailureLogs(work, evidence, secrets);
    await finishReport({ evidence, receipt, secrets });
    process.off("SIGINT", onSignal); process.off("SIGTERM", onSignal);
  }
  return receipt;
}

/** The last lines of each log, without runner paths: the run directory is deleted after the job. */
async function writeFailureLogs(work, evidence, secrets) {
  const logs = (await readdir(work).catch(() => [])).filter((f) => f.endsWith(".log")).sort();
  const parts = await Promise.all(logs.map(async (f) => `===== ${f}\n${(await readFile(path.join(work, f), "utf8")).split(/\r?\n/).slice(-200).map((line) => stripPaths(line.slice(0, 2000), secrets)).join("\n")}\n`));
  if (parts.length) await writeFile(path.join(evidence, "failure-logs.txt"), parts.join("\n"));
}

/**
 * Queue a render. Two refusals pass with time, and only those are tried again: the API's check of the
 * model files reached its 300 s limit (a first render of ~135 GB on a slow disk; the check goes on and
 * resumes), or the worker has not yet advertised a newly imported LoRA.
 */
export async function submitJob(app, route, body, { modelCheckSeconds = MODEL_CHECK_SECONDS, pauseMs = 2000 } = {}) {
  const started = Date.now();
  let unadvertised = 0;
  app.submitting = "waiting for the API, which checks the model files before it queues a job";
  try {
    for (;;) {
      app.assertRunning();
      const response = await app.call("POST", route, body);
      if (response.status >= 200 && response.status < 300) return response.value;
      const answer = JSON.stringify(response.value), seconds = Math.round((Date.now() - started) / 1000);
      const checking = response.status === 409 && answer.includes("Model-file verification timed out");
      const again = checking ? seconds < modelCheckSeconds : response.status === 409 && answer.includes("no eligible worker advertises") && (unadvertised += 1) <= 30;
      if (!again) throw new Error(`the request was refused after ${seconds} s (HTTP ${response.status}): ${answer.slice(0, 2000)}`);
      if (checking) console.log(`${new Date().toISOString()} the API is still checking the model files after ${seconds} s; asking again, for at most ${modelCheckSeconds} s`);
      await new Promise((resolve) => setTimeout(resolve, pauseMs));
    }
  } finally { app.submitting = null; }
}

/** What the engine says it packed, held to the request. `stepMixes` are the preview's, or null. */
async function checkEngineSlots(app, jobId, body, latentOf, stepMixes) {
  let response;
  // The API serves the receipt once it has finished filing the job's outputs.
  for (let i = 0; i < 20; i += 1) {
    if (i) await new Promise((resolve) => setTimeout(resolve, 500));
    response = await app.call("GET", `/api/v1/jobs/${encodeURIComponent(jobId)}/execution-receipt`);
    if (response.status !== 409) break;
  }
  const reported = response.status === 200 ? engineSlots(response.value) : null;
  if (!reported) {
    assert.ok(body.loras?.length, `the engine gave no execution report (HTTP ${response.status}), so nothing shows which references it used`);
    return { available: false };
  }
  const want = expectedPackedSlots(body, latentOf);
  assert.deepEqual(reported.slots, want, "the reference slots the engine packed, against the request");
  const mixes = want.length ? stepMixes ?? Array(STEPS).fill(1) : [];
  assert.ok(reported.step_mixes.length === mixes.length && mixes.every((m, i) => Math.abs(m - reported.step_mixes[i]) < 1e-4), `the engine's step mixes are ${reported.step_mixes.join(", ") || "none"}, not ${mixes.join(", ") || "none"}`);
  return { available: true, ...reported };
}

export async function runImageCase(c, { app, captures, work, evidence, record, backend }) {
  const projectId = captures.project?.id;
  const entryOf = (refModId) => Object.values(captures).find((v) => v?.refModId === refModId);

  /** Submit, wait, keep the picture, and check the image's own record of its RefMods. */
  async function renderImage(body, jobType) {
    const logFile = app.workerLog, logStart = logFile ? (await stat(logFile).catch(() => ({ size: 0 }))).size : 0;
    const started = Date.now();
    const job = await submitJob(app, "/api/v1/image/jobs", body);
    assert.equal(job.type, jobType, "the job type");
    const done = await app.waitJob(job.id);
    record.seconds = Number(((Date.now() - started) / 1000).toFixed(1));
    const output = await outputOf(app, done, captures);
    Object.assign(record, { job_id: done.id, job_backend: done.backend ?? null });
    // A re-encoded copy: the app's PNG carries the request inside it.
    const name = `${c.id}.png`;
    await ffmpeg(["-i", output.file, "-frames:v", "1", "-map_metadata", "-1", path.join(evidence, name)]);
    record.image = name;
    record.output = { file_sha256: output.sha256, bytes: output.bytes, ...(await decodedPixels(output.file)) };
    record.measured = await measurements(app, done.id, logFile, logStart);
    captures[c.id] = { asset_id: output.assetId, file: output.file, sha256: output.sha256, pixels: record.output.pixels_sha256 };
    assert.ok(record.output.pixel_stddev > 3, `the image is blank (pixel standard deviation ${record.output.pixel_stddev})`);
    const sidecar = JSON.parse(await readFile(sidecarOf(output.file), "utf8"));
    record.history_record = historyRefMods(sidecar);
    assertHistory(sidecar, body, (id) => entryOf(id)?.artifact_sha256);
    record.engine = await checkEngineSlots(app, done.id, body, (id) => entryOf(id).latent, record.slots?.step_mixes);
    record.compared = [];
    const compare = async (id, facts) => {
      const other = captures[id];
      const row = { with: id, same_pixels: other.pixels === record.output.pixels_sha256, same_file_bytes: other.sha256 === output.sha256, mean_abs_delta: await clipDelta(output.file, other.file), ...facts };
      record.compared.push(row);
      return row;
    };
    if (c.samePixelsAs) {
      const row = await compare(c.samePixelsAs);
      assert.ok(row.same_pixels, `the pixels differ from ${row.with} (mean difference ${row.mean_abs_delta.toFixed(4)} of 255)`);
    }
    for (const id of [c.differsFrom ?? []].flat()) {
      const row = await compare(id, { minimum: c.contrastMin ?? null });
      assert.ok(!row.same_pixels, `the pixels equal ${id}: what this case adds did not reach the render`);
      if (c.contrastMin) assert.ok(row.mean_abs_delta > c.contrastMin, `it moved only ${row.mean_abs_delta.toFixed(3)} from ${id} (needs more than ${c.contrastMin})`);
    }
  }

  switch (c.kind) {
    case "setup": {
      const project = await app.must("POST", "/api/v1/projects", { name: `SW-7371 H3-Image RefMods ${backend}` });
      captures.project = { id: project.id, path: project.path ?? (await app.must("GET", `/api/v1/projects/${project.id}`)).path };
      assert.ok(captures.project.path, "the project records no directory");
      await app.must("PUT", `/api/v1/models/${IMAGE_MODEL}/license-acknowledgment`, null);
      const media = path.join(work, "media");
      await mkdir(media, { recursive: true });
      // Two drawn references: a crimson disc and a cobalt square.
      for (const [name, color, shape] of [["disc", "0xE8E2D0", "r='if(lte(hypot(X-384,Y-384),250),190,232)':g='if(lte(hypot(X-384,Y-384),250),24,226)':b='if(lte(hypot(X-384,Y-384),250),48,208)'"], ["square", "0xD8E4EC", "r='if(between(X,160,608)*between(Y,160,608),16,216)':g='if(between(X,160,608)*between(Y,160,608),58,228)':b='if(between(X,160,608)*between(Y,160,608),190,236)'"]]) {
        const file = path.join(media, `${name}.png`);
        await ffmpeg(["-f", "lavfi", "-i", `color=c=${color}:size=768x768`, "-vf", `format=gbrp,geq=${shape}`, "-frames:v", "1", "-pix_fmt", "rgb24", file]);
        captures.asset[name] = await upload(app, captures.project.id, file, `drawn-${name}`);
      }
      const lora = path.join(snapshotDir(path.join(app.modelLibrary, "hub"), LORA.repo, LORA.revision), LORA.file);
      const digest = await fileSha256(lora);
      assert.equal(digest, LORA.sha256, "the cached LoRA is not the pinned file");
      record.lora = {};
      await importLoraFile(app, { key: LORA.key, path: lora, sha256: digest, bytes: (await stat(lora)).size }, record.lora, readFile, "minimax-h3-image");
      Object.assign(record.lora, { repo: LORA.repo, revision: LORA.revision });
      captures.lora = { id: record.lora.id };
      return;
    }
    case "render": {
      const body = resolveCaptures(c.request, captures);
      if (body.refModIds) record.slots = await composedSlots(app, body, (id) => entryOf(id).latent.t, c.stepMixes);
      return renderImage(body, c.jobType);
    }
    case "create": {
      if (c.source === "clip") {
        // 17 frames of a slow zoom over the rendered subject.
        const file = path.join(work, "media", "owl-zoom.mp4");
        await ffmpeg(["-loop", "1", "-i", captures["image.subject"].file, "-vf", "scale=1536:1536,zoompan=z='1+0.02*on':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=768x768:fps=24", "-frames:v", "17", "-pix_fmt", "yuv420p", "-c:v", "libx264", file]);
        captures.asset.clip = await upload(app, projectId, file, "owl-zoom");
      }
      const h3 = path.join(app.modelLibrary, "hub", "models--MiniMaxAI--MiniMax-H3", "snapshots");
      const h3Encoder = (await Promise.all((await readdir(h3).catch(() => [])).map((revision) => stat(path.join(h3, revision, "vae")).catch(() => null)))).some(Boolean);
      const started = Date.now();
      const { recipe, preview_plan: _plan, ...out } = await runCase(c, { app, captures, inputs: { options: { thresholds: {} } }, work, env: {} });
      const job = await app.must("GET", `/api/v1/jobs/${encodeURIComponent(out.job_id)}`);
      Object.assign(record, out, { seconds: Number(((Date.now() - started) / 1000).toFixed(1)), recipe_mode: recipe?.mode ?? null, encoder_model: job.payload?.model ?? null, made_without_h3_video_encoder: job.payload?.model === IMAGE_MODEL });
      if (!h3Encoder) assert.equal(record.encoder_model, IMAGE_MODEL, "without the H3 video encoder the app must use H3-Image's own");
      if (c.frames.exactly) assert.equal(out.latent.t, c.frames.exactly, "latent frames");
      else assert.ok(out.latent.t >= c.frames.atLeast && out.latent.t <= SLOT_CAP, `${out.latent.t} latent frame(s); this case needs ${c.frames.atLeast} to ${SLOT_CAP}`);
      return;
    }
    case "refusals": return refusals();
    case "video": {
      record.adapters = {};
      await installAdapters(app, { options: { turbo: TURBO } }, record.adapters);
      const body = resolveCaptures(c.request, captures);
      const logFile = app.workerLog, logStart = logFile ? (await stat(logFile).catch(() => ({ size: 0 }))).size : 0;
      const started = Date.now();
      const done = await app.waitJob((await submitJob(app, "/api/v1/video/jobs", body)).id);
      record.seconds = Number(((Date.now() - started) / 1000).toFixed(1));
      const output = await outputOf(app, done, captures);
      record.output = { file_sha256: output.sha256, bytes: output.bytes, frames: await clipFrames(output.file) };
      const name = `${c.id}.png`;
      await ffmpeg(["-i", output.file, "-vf", `select=eq(n\\,${Math.floor(record.output.frames / 2)})`, "-frames:v", "1", "-map_metadata", "-1", path.join(evidence, name)]);
      Object.assign(record, { job_id: done.id, image: name, measured: await measurements(app, done.id, logFile, logStart) });
      assert.equal(record.output.frames, h3FrameCount(DEFAULT_RENDER), "the clip's frame count");
      const sidecar = JSON.parse(await readFile(sidecarOf(output.file), "utf8"));
      record.history_record = historyRefMods(sidecar);
      assertHistory(sidecar, body, (id) => entryOf(id)?.artifact_sha256);
      return;
    }
    case "restart": {
      const sources = [captures["image.subject"].asset_id, captures.asset.clip];
      for (const id of sources) {
        await app.must("DELETE", `/api/v1/projects/${projectId}/assets/${id}`);
        // Permanent: the default moves the file to the OS trash, which on macOS asks Finder and hangs on a
        // runner with no desktop session (run 47267835643).
        await app.must("DELETE", `/api/v1/projects/${projectId}/assets/${id}/purge?permanent=true`);
      }
      assert.equal(await stat(captures["image.subject"].file).catch(() => null), null, "the source picture must be gone from the project");
      const left = new Set((await app.must("GET", `/api/v1/projects/${projectId}/assets`)).map((a) => a.id));
      assert.ok(!sources.some((id) => left.has(id)), "the project must list neither source after their deletion");
      const before = { api: app.api?.pid ?? null, worker: app.worker?.pid ?? null };
      await app.restart();
      const after = { api: app.api?.pid ?? null, worker: app.worker?.pid ?? null };
      assert.ok(before.api !== after.api && before.worker !== after.worker, "both processes must be new");
      record.deleted_sources = sources.length; record.app_start = app.epoch; record.refmods = {};
      for (const id of ["image.create-still", "image.create-clip"]) {
        const entry = await refModEntry(app, captures[id].refModId, projectId);
        record.refmods[id] = { install_state: entry.installState, artifact_sha256: entry.artifactSha256 };
        assert.equal(entry.installState, "installed", `${id} after the restart`);
        assert.equal(entry.artifactSha256, captures[id].artifact_sha256, `${id}: the file changed`);
      }
      return;
    }
    case "replay": {
      const sidecar = JSON.parse(await readFile(sidecarOf(captures[c.of].file), "utf8"));
      const request = await webReplayRequest(sidecar);
      // Regenerate asks for a new seed; the same image needs the recorded one.
      assert.ok(Number.isInteger(sidecar.recipe?.seed), "the history record holds no seed");
      const body = { ...request, seed: sidecar.recipe.seed, projectId, requestedGpu: captures.env.requestedGpu };
      record.request = { ...body, projectId: undefined };
      record.request_from = "the image's .sceneworks.json file, through apps/web/src/regenerateImage.js";
      return renderImage(body, "image_generate");
    }
    default: throw new Error(`${c.id}: unknown case kind ${c.kind}`);
  }

  async function refusals() {
    const before = new Set((await app.must("GET", "/api/v1/jobs")).map((j) => j.id));
    const still = captures["image.create-still"], clip = captures["image.create-clip"];
    record.refused = [];
    const refuse = async (what, body, needles) => {
      const response = await app.call("POST", "/api/v1/image/jobs", body);
      const detail = stripPaths(String(response.value?.detail ?? JSON.stringify(response.value)), [work, app.modelLibrary]);
      record.refused.push({ what, status: response.status, detail: detail.slice(0, 1000) });
      assert.ok(response.status >= 400 && response.status < 500, `${what}: expected a refusal, got HTTP ${response.status}`);
      for (const needle of needles) assert.ok(detail.includes(needle), `${what}: the refusal must say "${needle}": ${detail.slice(0, 500)}`);
    };
    const body = (over) => resolveCaptures(image(over), captures);
    const copies = Math.min(10, Math.ceil((SLOT_CAP + 1) / clip.latent.t));
    await refuse("more than 16 reference slots", body({ refModIds: [{ id: still.refModId, strength: 1, options: { copies: 10 } }, { id: clip.refModId, strength: 1, options: { copies } }] }), [clip.refModId, "sw7371 owl clip", "16 reference slots"]);
    await refuse("another image model", body({ model: "z_image_turbo", advanced: {}, refModIds: [{ id: still.refModId, strength: 1 }] }), ["z_image_turbo takes no RefMods"]);
    // A throwaway RefMod built in memory, whose file then changes on disk.
    const meta = { name: "sw7371 changed", kind: "image", latent_h: 4, latent_w: 4, latent_t: 1, mode: "encode" };
    const imported = await app.must("POST", "/api/v1/ref-mods/import", { sources: [{ fileName: "sw7371_changed.safetensors", contentBase64: safetensorsBytes({ meta }).toString("base64") }], scope: "project", projectId });
    const id = imported.imported?.[0]?.id;
    assert.ok(id, "the throwaway RefMod must import");
    const file = projectFile(captures.project.path, path.join("refmods", id, `${id}.safetensors`));
    const bytes = await readFile(file);
    bytes[bytes.length - 2] ^= 1;
    await writeFile(file, bytes);
    await refuse("a RefMod whose file changed", body({ refModIds: [{ id, strength: 1 }] }), ["changed"]);
    // Importing a local RefMod file queues nothing, so any new job came from a refused request.
    const added = (await app.must("GET", "/api/v1/jobs")).filter((j) => !before.has(j.id));
    record.queued_by_refusals = added.length;
    assert.equal(added.length, 0, `the refused requests queued ${added.length} job(s): ${added.map((j) => j.type).join(", ")}`);
  }
}

/** The image's history record beside it: `<name>.sceneworks.json`. */
export const sidecarOf = (file) => path.join(path.dirname(file), `${path.parse(file).name}.sceneworks.json`);
const historyRefMods = (sidecar) => ({ seed: sidecar.recipe?.seed ?? null, refModIds: sidecar.recipe?.normalizedSettings?.refModIds ?? null, refModComposition: sidecar.recipe?.normalizedSettings?.refModComposition ?? null });

/** The record must name each RefMod that was used, its settings, the exact file, and the composition. */
export function assertHistory(sidecar, body, digestOf) {
  const { refModIds: recorded, refModComposition } = historyRefMods(sidecar);
  for (const used of (body.refModIds ?? []).filter((r) => r.strength !== 0)) {
    const row = (recorded ?? []).find((r) => r.id === used.id);
    assert.ok(row, "the history record names no RefMod this render used");
    assert.equal(row.strength, used.strength, "the recorded RefMod strength");
    assert.equal(row.artifactSha256, digestOf(used.id), "the recorded RefMod file digest");
    if (used.options) assert.deepEqual(row.options, used.options, "the recorded RefMod options");
  }
  if (body.refModComposition) assert.deepEqual(refModComposition, body.refModComposition, "the recorded composition");
}

/** The app's composition preview for the request: the slots it will pack, checked against our own count. */
async function composedSlots(app, body, framesOf, stepMixes) {
  const preview = await app.must("POST", "/api/v1/video/ref-mods/compose", body);
  const slots = preview.imageSlots;
  assert.ok(slots, "the composition preview holds no imageSlots: this build has no image composition (SW-7368)");
  const want = expectedSlots(body, framesOf);
  assert.deepEqual({ native: slots.native, perRefMod: slots.perRefMod, total: slots.total, cap: slots.cap }, { ...want, cap: SLOT_CAP }, "the reference slots the app counts");
  if (stepMixes) {
    assert.equal(slots.stepMixes?.length, stepMixes, "one mix per denoising step");
    assert.ok(new Set(slots.stepMixes).size > 1, `the curve must change the reference between steps: ${slots.stepMixes.join(", ")}`);
  }
  return { ...want, refmod_tokens: preview.refModTokens ?? null, step_mixes: slots.stepMixes ?? null };
}

// ── stopping what a cancelled job left ───────────────────────────────────────────────────────
function commandLine(pid) {
  const found = process.platform === "win32"
    ? spawnSync("powershell", ["-NoProfile", "-Command", `(Get-CimInstance Win32_Process -Filter "ProcessId=${pid}").CommandLine`], { encoding: "utf8" })
    : spawnSync("ps", ["-o", "command=", "-p", String(pid)], { encoding: "utf8" });
  return (found.stdout ?? "").trim();
}

/**
 * Stop the processes a run recorded and that still run the same program: first the driver, which
 * stops the app and writes its report itself, then whatever remains. A pid since reused is left alone.
 * GitHub ends a cancelled job after five minutes, so this takes at most about three.
 */
export async function stopLeftovers(work, { graceMs = 150_000 } = {}) {
  const rows = (await readFile(processLog(work), "utf8").catch(() => "")).split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const alive = ({ pid, match }) => pid !== process.pid && commandLine(pid).includes(match);
  const until = async (list, ms) => { const end = Date.now() + ms; while (list.some(alive) && Date.now() < end) await new Promise((r) => setTimeout(r, 1000)); return list.filter(alive); };
  const term = ({ pid, match }) => {
    if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(pid), "/T", "/F"]);
    else if (match === "tree_guard.py") spawnSync("/usr/bin/pkill", ["-TERM", "-P", String(pid)]);
    else try { process.kill(pid, "SIGTERM"); } catch { /* already gone */ }
  };
  const found = rows.filter(alive);
  const driver = found.filter((r) => r.match === path.basename(SELF));
  driver.forEach(term);
  await until(driver, graceMs);
  const rest = found.filter(alive);
  rest.forEach(term);
  const stuck = await until(rest, 30_000);
  for (const { pid } of stuck) try { process.kill(pid, "SIGKILL"); } catch { /* already gone */ }
  await until(stuck, 10_000);
  const left = found.filter(alive);
  assert.equal(left.length, 0, `${left.length} process(es) of this run are still running`);
  return found.length;
}

export async function stop(env, options) {
  const stopped = await stopLeftovers(env.H3RM_WORK, options);
  const file = path.join(env.H3RM_EVIDENCE, "receipt.json");
  const receipt = await readFile(file, "utf8").then(JSON.parse, () => null);
  // A driver that could not finish (a hard kill) left its last saved state.
  if (receipt?.status === "running") {
    Object.assign(receipt, { status: "interrupted", error: "the job was cancelled or its driver was killed" });
    for (const c of receipt.cases) if (c.status === "running") c.status = "interrupted";
    const secrets = secretsOf(env);
    await writeFailureLogs(env.H3RM_WORK, env.H3RM_EVIDENCE, secrets);
    await finishReport({ evidence: env.H3RM_EVIDENCE, receipt, secrets });
  }
  console.log(`stopped ${stopped} leftover process(es)`);
  return { stopped, status: receipt?.status ?? null };
}

async function main() {
  const phase = process.argv[2];
  assert.ok(["preflight", "models", "campaign", "stop"].includes(phase), "usage: h3-refmod-terminal-image.mjs preflight|models|campaign|stop");
  if (phase === "preflight") { const { receipt } = await preflight(process.env); console.log(JSON.stringify({ status: receipt.status, cases: receipt.cases.filter((c) => c.status === "pending").map((c) => c.id), models_missing: receipt.models_missing })); return; }
  if (phase === "models") { await models(process.env); return; }
  if (phase === "stop") { await stop(process.env); return; }
  // One Metal model job per Mac at a time; the wait ends well inside the step's own limit.
  if (process.env.H3RM_BACKEND === "mlx" && process.platform === "darwin" && await enterMacMetalExecution(9000)) return;
  const receipt = await campaign(process.env);
  console.log(JSON.stringify(summarizeImage(receipt)));
  if (receipt.status !== "passed") process.exitCode = 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === SELF) {
  main().catch((error) => { console.error(stripPaths(error.message, secretsOf(process.env))); process.exitCode = 1; });
}
