// SW-6062 (feature SW-F281): the app-level driver of the ONE terminal real-weight RefMod campaign.
//
//   node scripts/h3-refmod-terminal.mjs preflight        metadata only: dispatch identity, runner,
//                                                        pins, asset hashes, case plan, receipt schema
//   node scripts/h3-refmod-terminal.mjs campaign         build the owned API + worker, run the plan
//   node scripts/h3-refmod-terminal.mjs comfy-reference  the optional ComfyUI reference lane
//
// Inputs come from the environment (the reusable workflow sets them from the dispatch request):
//   H3RM_BACKEND (mlx|cuda), H3RM_SCENEWORKS_SHA, H3RM_INFERENCE_SHA, H3RM_EXPECTED_RUNNER,
//   H3RM_ASSET_ROOT (the operator's private copy of the selected images, read in place),
//   H3RM_SELECTION (the selection manifest; default <asset root>/selection.json),
//   H3RM_REQUEST (JSON: render, lora, turbo, community_license_acknowledged, thresholds, ...),
//   H3RM_WORK (runner-local work root: app state, media, renders, exports — NEVER uploaded),
//   H3RM_EVIDENCE (the uploaded evidence directory: receipt + summary JSON only),
//   H3RM_MODEL_LIBRARY (the HF home the product binds), H3RM_INFERENCE_CHECKOUT (for the upstream
//   exchange harness), H3RM_UPSTREAM_PYTHON (private CPU torch venv; AT2 upstream re-save),
//   H3RM_COMFY_URL + H3RM_COMFY_WORKFLOW (comfy-reference only).
//
// Personal media policy: the selection images, every RefMod extracted from them and every render
// stay under H3RM_WORK on the runner. The evidence directory receives JSON with hashes, settings,
// job/checkpoint identities, backend and scores — never image, video or tensor bytes.
import assert from "node:assert/strict";
import { execFile as execFileCallback, spawn, spawnSync } from "node:child_process";
import { mkdir, open, readFile, readdir, rename, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import {
  BACKENDS, COMMUNITY, assertPins, buildCasePlan, buildComfyPlan, normalizeOptions, parseSelection,
  receiptSkeleton, resolveCaptures, validateDispatch, validatePlan, validateSchema, verdict, verifySelection,
} from "./h3-refmod-terminal-plan.mjs";
import { enterMacMetalExecution, metalChildOptions } from "./lib/apple-metal-execution-lock.mjs";
import { bindMetallib } from "./ci/memory-catalog/bind-metallib.mjs";
import { fileSha256, sha256 } from "./lib/file-sha256.mjs";

const execFile = promisify(execFileCallback);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const FIXTURES = path.join(ROOT, "tests", "fixtures", "h3-refmod-acceptance");
const PORT = 17962;
const DEFAULT_THRESHOLDS = Object.freeze({ sameMax: 1.0, contrastMin: 2.0 });
const MEDIA_EXT = /\.(png|jpe?g|gif|webp|mp4|mov|webm|wav|mp3|safetensors)$/i;

const fileSha = (file) => fileSha256(file);

/** Read and check every input that does not need a model. Shared by preflight and the campaign. */
export async function loadInputs(env, { readFileImpl = readFile, platform = process.platform } = {}) {
  const backend = env.H3RM_BACKEND;
  const dispatch = { sceneworksSha: env.H3RM_SCENEWORKS_SHA, inferenceSha: env.H3RM_INFERENCE_SHA, backend, expectedRunner: env.H3RM_EXPECTED_RUNNER, runnerName: env.RUNNER_NAME };
  validateDispatch(dispatch);
  if (env.RUNNER_NAME) assert.equal(platform === "darwin" ? "mlx" : "cuda", backend, `a ${platform} runner cannot run the ${backend} lane`);
  const assetRoot = env.H3RM_ASSET_ROOT;
  assert.ok(assetRoot, "H3RM_ASSET_ROOT is required: the operator's private copy of the selected images (MLX: read in place on the Mac; CUDA: a private copy on the Windows runner). The campaign never downloads personal images.");
  const selectionPath = env.H3RM_SELECTION || path.join(assetRoot, "selection.json");
  let raw;
  try { raw = await readFileImpl(selectionPath, "utf8"); } catch (error) { throw new Error(`selection manifest ${selectionPath} is missing (${error.code ?? error.message})`); }
  const selection = parseSelection(JSON.parse(raw));
  const verified = await verifySelection(selection, assetRoot, { read: readFileImpl });
  const request = JSON.parse(env.H3RM_REQUEST || "{}");
  const options = normalizeOptions(request);
  const thresholds = { ...DEFAULT_THRESHOLDS, ...(request.thresholds ?? {}) };
  return { dispatch, backend, assetRoot, selectionPath, selection, verified, options, thresholds, request };
}

export async function preflight(env, deps = {}) {
  const evidence = env.H3RM_EVIDENCE;
  assert.ok(evidence, "H3RM_EVIDENCE is required");
  await mkdir(evidence, { recursive: true });
  const inputs = await loadInputs(env, deps);
  const plan = (env.H3RM_PHASE === "comfy-reference" ? buildComfyPlan : buildCasePlan)(inputs.backend, inputs.selection, inputs.options);
  const planCheck = validatePlan(plan);
  const receipt = receiptSkeleton({ phase: "preflight", ...inputs.dispatch, plan });
  const schema = JSON.parse(await readFile(path.join(FIXTURES, "receipt.schema.json"), "utf8"));
  const schemaErrors = validateSchema(schema, receipt);
  assert.deepEqual(schemaErrors, [], `receipt skeleton violates receipt.schema.json: ${schemaErrors.join("; ")}`);
  if (env.H3RM_SKIP_PIN_CHECK !== "1") {
    const manifests = await Promise.all(["Cargo.toml", "crates/sceneworks-worker/Cargo.toml"].map((f) => readFile(path.join(ROOT, f), "utf8").catch(() => "")));
    assertPins(manifests, await readFile(path.join(ROOT, "Cargo.lock"), "utf8"), inputs.dispatch.inferenceSha);
  }
  const tools = {};
  for (const tool of ["ffmpeg", "ffprobe"]) {
    const probe = (deps.spawnSync ?? spawnSync)(tool, ["-version"], { encoding: "utf8" });
    tools[tool] = probe.status === 0 ? probe.stdout.split("\n")[0] : null;
    assert.ok(tools[tool], `${tool} is required on PATH (frame extraction and synthetic non-personal media)`);
  }
  if (plan.cases.some((c) => c.op === "upstream-resave") && env.H3RM_PHASE === "campaign") {
    assert.ok(env.H3RM_INFERENCE_CHECKOUT && env.H3RM_UPSTREAM_PYTHON, "AT2's upstream re-save needs H3RM_INFERENCE_CHECKOUT and H3RM_UPSTREAM_PYTHON");
  }
  receipt.phase = "preflight";
  receipt.status = "passed";
  receipt.preflight = {
    selection: { manifest_sha256: sha256(await (deps.readFileImpl ?? readFile)(inputs.selectionPath)), persons: inputs.selection.names, files_verified: inputs.verified.length },
    plan: planCheck, options: inputs.options, thresholds: inputs.thresholds, tools,
    pin_check: env.H3RM_SKIP_PIN_CHECK === "1" ? "skipped (local preflight)" : "passed",
    model_execution: false,
  };
  await saveJson(path.join(evidence, "preflight.json"), receipt);
  return { receipt, plan, inputs };
}

async function saveJson(file, value) {
  const tmp = `${file}.tmp`;
  await writeFile(tmp, JSON.stringify(value, null, 2) + "\n");
  await rename(tmp, file);
}

/** Refuse to let personal media or tensors into the uploaded evidence directory. */
export async function assertEvidenceIsMediaFree(dir) {
  const walk = async (d) => (await readdir(d, { withFileTypes: true })).flatMap((e) => e.isDirectory() ? [] : [path.join(d, e.name)]);
  const offending = (await walk(dir)).filter((f) => MEDIA_EXT.test(f));
  assert.deepEqual(offending, [], `evidence directory must hold no media or tensors: ${offending.join(", ")}`);
}

// ── the owned app ────────────────────────────────────────────────────────────────────────────
export class OwnedApp {
  constructor({ backend, work, modelLibrary, env, log, gpuId }) {
    Object.assign(this, { backend, work, modelLibrary, env, log, gpuId: gpuId ?? BACKENDS[backend].requestedGpu, url: `http://127.0.0.1:${PORT}`, epoch: 0, api: null, worker: null });
    this.state = path.join(work, "app-state");
    this.workerId = `sw6062-${backend}-${env.GITHUB_RUN_ID ?? "local"}`;
  }
  childEnv() {
    const env = { ...this.env };
    for (const key of Object.keys(env)) if (key.startsWith("SCENEWORKS_") || key.startsWith("H3RM_") || /TOKEN|SECRET|PASSWORD|CREDENTIAL|API_KEY/i.test(key)) delete env[key];
    const hub = path.join(this.modelLibrary, "hub");
    Object.assign(env, {
      SCENEWORKS_DATA_DIR: path.join(this.state, "data"), SCENEWORKS_CONFIG_DIR: path.join(this.state, "config"),
      SCENEWORKS_JOBS_DB_PATH: path.join(this.state, "data", "cache", "jobs.db"), SCENEWORKS_CREDENTIALS_DIR: path.join(this.state, "credentials"),
      SCENEWORKS_API_HOST: "127.0.0.1", SCENEWORKS_API_PORT: String(PORT), SCENEWORKS_API_URL: this.url,
      SCENEWORKS_WORKER_ID: this.workerId, SCENEWORKS_POLL_SECONDS: "1", SCENEWORKS_HEARTBEAT_SECONDS: "2",
      SCENEWORKS_GPU_ID: this.gpuId,
      SCENEWORKS_BACKEND_MLX_ENABLED: this.backend === "mlx" ? "1" : "0", SCENEWORKS_BACKEND_CANDLE_ENABLED: this.backend === "cuda" ? "1" : "0",
      ...(this.backend === "mlx" ? { SCENEWORKS_MLX_REQUIRED: "1", SCENEWORKS_MLX_UNSUPPORTED_MODE: "enforce" } : { SCENEWORKS_CANDLE_REQUIRED: "1", SCENEWORKS_CANDLE_UNSUPPORTED_MODE: "enforce" }),
      HF_HOME: this.modelLibrary, HF_HUB_CACHE: hub, HUGGINGFACE_HUB_CACHE: hub,
      ...(this.metallib ? { PMETAL_METALLIB_PATH: this.metallib } : {}),
    });
    return env;
  }
  async build() {
    const args = ["build", "--release", "--locked", "-p", "sceneworks-rust-api", "--bin", "sceneworks-rust-api", "--message-format=json-render-diagnostics"];
    if (this.backend === "cuda") args.push("--features", "sceneworks-rust-api/backend-candle");
    const target = path.join(this.work, "target");
    await this.run("cargo", args, { ...this.env, CARGO_TARGET_DIR: target }, "build");
    this.binary = path.join(target, "release", process.platform === "win32" ? "sceneworks-rust-api.exe" : "sceneworks-rust-api");
    const built = { command: ["cargo", ...args], binary_sha256: await fileSha(this.binary) };
    if (this.backend === "mlx") {
      // The test-free release binary carries no compiled-in metallib: bind this build's own mlx-sys output.
      const native = await bindMetallib({ messages: path.join(this.work, "build.log"), lockFile: path.join(ROOT, "Cargo.lock"), targetRoot: target, temporaryRoot: this.work, consumer: "app", explicitOverride: this.env.PMETAL_METALLIB_PATH ?? "", explicitNativeDirectory: this.env.PMETAL_MLX_PREBUILT_DIR ?? "" });
      this.metallib = native.path;
      built.metallib = { path: native.path, receipt: path.basename(native.receipt) };
    }
    return built;
  }
  async run(command, args, env, name) {
    const log = await open(path.join(this.work, `${name}.log`), "a");
    try {
      const child = spawn(command, args, { cwd: ROOT, env, stdio: ["ignore", log.fd, log.fd] });
      const code = await new Promise((resolve, reject) => { child.once("error", reject); child.once("exit", resolve); });
      assert.equal(code, 0, `${name} failed (exit ${code}); see ${name}.log on the runner`);
    } finally { await log.close(); }
  }
  async spawnService(name, extraEnv) {
    const log = await open(path.join(this.work, `${name}-${this.epoch}.log`), "a");
    const options = { cwd: ROOT, env: { ...this.childEnv(), ...extraEnv }, stdio: ["ignore", log.fd, log.fd], detached: process.platform !== "win32" };
    const child = spawn(this.binary, [], this.backend === "mlx" ? metalChildOptions(options) : options);
    child.logHandle = log;
    child.done = new Promise((resolve) => child.once("exit", (code, signal) => resolve({ code, signal })));
    return child;
  }
  async start() {
    this.epoch += 1;
    await mkdir(path.join(this.state, "data", "cache"), { recursive: true });
    await mkdir(path.join(this.state, "credentials"), { recursive: true });
    if (this.epoch === 1) await execFile(process.execPath, ["-e", `require('fs').cpSync(${JSON.stringify(path.join(ROOT, "config"))}, ${JSON.stringify(path.join(this.state, "config"))}, {recursive: true})`]);
    this.api = await this.spawnService("api", {});
    await this.waitFor(async () => (await this.call("GET", "/api/v1/health")).value?.readiness?.status === "ready", 300, "API readiness");
    await this.startWorker();
    if (this.epoch === 1) {
      const relocation = await this.must("POST", "/api/v1/model-library/relocate", { path: this.modelLibrary });
      assert.equal(relocation.hfHome, this.modelLibrary, "the product must bind the runner's model library");
    }
  }
  async startWorker() {
    this.worker = await this.spawnService("worker", { SCENEWORKS_WORKER_ONLY: "1", SCENEWORKS_WORKER_CHILD: "1" });
    return this.waitFor(async () => {
      const workers = (await this.call("GET", "/api/v1/workers")).value;
      return Array.isArray(workers) && workers.find((w) => w.id === this.workerId && w.status === "idle");
    }, 300, "worker registration");
  }
  async kill(child, { force }) {
    if (!child || child.exitCode !== null || child.signalCode !== null) return;
    if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(child.pid), "/T", ...(force ? ["/F"] : [])]);
    else process.kill(-child.pid, force ? "SIGKILL" : "SIGTERM");
    const timeout = new Promise((resolve) => setTimeout(resolve, 30_000, "timeout"));
    if ((await Promise.race([child.done, timeout])) === "timeout") {
      if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(child.pid), "/T", "/F"]); else process.kill(-child.pid, "SIGKILL");
      await child.done;
    }
    await child.logHandle.close().catch(() => {});
  }
  async killWorker() { await this.kill(this.worker, { force: true }); this.worker = null; }
  async stop() { await this.kill(this.worker, { force: false }); await this.kill(this.api, { force: false }); this.worker = this.api = null; }
  async restart() { await this.stop(); await this.start(); }
  async call(method, route, body) {
    try {
      const isForm = body instanceof FormData;
      const response = await fetch(this.url + route, { method, signal: AbortSignal.timeout(120_000), headers: isForm || body === undefined ? {} : { "content-type": "application/json" }, body: body === undefined ? undefined : isForm ? body : JSON.stringify(body) });
      const text = await response.text();
      let value; try { value = text ? JSON.parse(text) : null; } catch { value = text; }
      return { status: response.status, value, headers: response.headers };
    } catch (error) { return { status: 0, value: { error: error.message } }; }
  }
  async must(method, route, body) {
    const response = await this.call(method, route, body);
    assert.ok(response.status >= 200 && response.status < 300, `API ${method} ${route} refused (${response.status}): ${JSON.stringify(response.value).slice(0, 2000)}`);
    return response.value;
  }
  async waitFor(fn, seconds, label) {
    const end = Date.now() + seconds * 1000;
    while (Date.now() < end) {
      const value = await fn().catch(() => false);
      if (value) return value;
      await new Promise((resolve) => setTimeout(resolve, 2000));
    }
    throw new Error(`${label} timed out after ${seconds} s`);
  }
  async waitJob(id, { seconds = 6 * 3600, accept = ["completed"] } = {}) {
    return this.waitFor(async () => {
      const job = await this.must("GET", `/api/v1/jobs/${encodeURIComponent(id)}`);
      if (["completed", "failed", "canceled"].includes(job.status)) {
        assert.ok(accept.includes(job.status), `job ${id} ended ${job.status}: ${job.error ?? ""}`);
        return job;
      }
      return false;
    }, seconds, `job ${id}`);
  }
}

// ── non-personal synthetic media (masks, a short clip, a GIF, a voice-free audio bed) ─────────
export async function makeSyntheticMedia(dir, run = (cmd, args) => execFile(cmd, args, { maxBuffer: 1 << 24 })) {
  await mkdir(dir, { recursive: true });
  const f = (name) => path.join(dir, name);
  const jobs = [
    ["video", "clip.mp4", ["-f", "lavfi", "-i", "testsrc2=size=768x432:rate=24:duration=2.6", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-y"]],
    ["gif", "loop.gif", ["-f", "lavfi", "-i", "testsrc2=size=384x216:rate=10:duration=1", "-y"]],
    ["audio", "tone.wav", ["-f", "lavfi", "-i", "sine=frequency=220:duration=5", "-ac", "2", "-ar", "32000", "-y"]],
    ["mask_image", "mask_image.png", ["-f", "lavfi", "-i", "color=black:size=1024x1024,drawbox=x=256:y=128:w=512:h=768:color=white:t=fill", "-frames:v", "1", "-y"]],
    ["mask_video", "mask_video.png", ["-f", "lavfi", "-i", "color=black:size=768x432,drawbox=x=192:y=54:w=384:h=324:color=white:t=fill", "-frames:v", "1", "-y"]],
    ["mask_gif", "mask_gif.png", ["-f", "lavfi", "-i", "color=black:size=384x216,drawbox=x=96:y=27:w=192:h=162:color=white:t=fill", "-frames:v", "1", "-y"]],
  ];
  const out = {};
  for (const [key, name, args] of jobs) { await run("ffmpeg", ["-v", "error", ...args, f(name)]); out[key] = f(name); }
  return out;
}

// ── portable-file fixtures built in memory (no personal data) ──────────────────────────────────
export function safetensorsBytes({ meta, dtype = "F16", shape = [1, 24, 1, 4, 4], payload, extraTensors = {} }) {
  const elements = shape.reduce((a, b) => a * b, 1);
  const width = { F16: 2, BF16: 2, F32: 4, I32: 4 }[dtype];
  const data = payload ?? Buffer.alloc(elements * width, 0x11);
  const header = { latent: { dtype, shape, data_offsets: [0, data.length] } };
  let offset = data.length;
  const blobs = [data];
  for (const [name, bytes] of Object.entries(extraTensors)) { header[name] = { dtype: "F16", shape: [bytes.length / 2], data_offsets: [offset, offset + bytes.length] }; offset += bytes.length; blobs.push(bytes); }
  if (meta !== undefined) header.__metadata__ = { refmod_meta: typeof meta === "string" ? meta : JSON.stringify(meta) };
  let json = Buffer.from(JSON.stringify(header));
  json = Buffer.concat([json, Buffer.alloc((8 - (json.length % 8)) % 8, 0x20)]);
  const len = Buffer.alloc(8); len.writeBigUInt64LE(BigInt(json.length));
  return Buffer.concat([len, json, ...blobs]);
}
const META = (over = {}) => ({ name: "fixture", kind: "image", latent_h: 4, latent_w: 4, latent_t: 1, mode: "encode", ...over });
export function legacyFixtures() {
  return [
    { name: "legacy_sidecar_pooled", expect: "import", bytes: safetensorsBytes({ meta: undefined }), sidecar: Buffer.from(JSON.stringify(META({ name: "legacy sidecar", mode: "pooled" }))) },
    { name: "legacy_full_alias", expect: "import", bytes: safetensorsBytes({ meta: META({ name: "legacy full", mode: "full" }) }) },
    { name: "legacy_pooled_alias_video", expect: "import", bytes: safetensorsBytes({ meta: META({ name: "legacy pooled video", kind: "video", latent_t: 3, mode: "pooled" }), shape: [1, 24, 3, 4, 4] }) },
    { name: "legacy_no_kind_multi_frame", expect: "refuse", bytes: safetensorsBytes({ meta: { name: "no kind", latent_h: 4, latent_w: 4, mode: "pooled" }, shape: [1, 24, 3, 4, 4] }) },
  ];
}
export function malformedFixtures() {
  const nan = Buffer.alloc(24 * 16 * 2, 0x11); nan.writeUInt16LE(0x7e00, 0);
  return [
    { name: "wrong-dtype", bytes: safetensorsBytes({ meta: META(), dtype: "I32" }) },
    { name: "nan", bytes: safetensorsBytes({ meta: META(), payload: nan }) },
    { name: "oversize", bytes: safetensorsBytes({ meta: META({ latent_h: 1024, latent_w: 1024 }), shape: [1, 24, 1, 1024, 1024] }) },
    { name: "bad-metadata", bytes: safetensorsBytes({ meta: "{not json" }) },
    { name: "reflora-bundle", bytes: safetensorsBytes({ meta: META({ kind: "bundle" }), extraTensors: { "lora_unet.down": Buffer.alloc(8) } }) },
  ];
}

// ── the campaign ─────────────────────────────────────────────────────────────────────────────
export async function campaign(env, deps = {}) {
  const { receipt, plan, inputs } = await preflight({ ...env, H3RM_PHASE: env.H3RM_PHASE ?? "campaign" }, deps);
  const work = env.H3RM_WORK, evidence = env.H3RM_EVIDENCE;
  assert.ok(work && path.resolve(work) !== path.resolve(evidence), "H3RM_WORK must be a runner-local directory separate from the uploaded evidence");
  assert.ok(env.H3RM_MODEL_LIBRARY, "H3RM_MODEL_LIBRARY (the runner's Hugging Face home) is required");
  await mkdir(work, { recursive: true });
  receipt.phase = env.H3RM_PHASE ?? "campaign"; receipt.status = "running";
  const save = async () => { await saveJson(path.join(evidence, "receipt.json"), receipt); };
  const record = (id) => receipt.cases.find((c) => c.id === id);
  // CUDA: the card index the product schedules on (the H3 terminal lanes use card 1 of the two).
  const requestedGpu = inputs.backend === "cuda" ? String(inputs.request.cuda_device ?? "1") : BACKENDS.mlx.requestedGpu;
  const app = (deps.App ? new deps.App() : new OwnedApp({ backend: inputs.backend, work, modelLibrary: env.H3RM_MODEL_LIBRARY, env, gpuId: requestedGpu }));
  const captures = { env: { requestedGpu }, dataset: {}, asset: {}, curve: {} };
  const renders = {};
  try {
    receipt.build = await app.build();
    await app.start();
    receipt.worker = app.workerId;
    await save();
    for (const c of plan.cases) {
      const r = record(c.id);
      if (c.required === false && !(c.kind === "render" && c.request)) continue;
      r.started_at = new Date().toISOString();
      try {
        Object.assign(r, await runCase(c, { app, captures, inputs, work, renders, receipt, env }));
        r.status = "passed";
      } catch (error) {
        r.status = "failed"; r.error = String(error.message ?? error).slice(0, 4000);
      }
      r.finished_at = new Date().toISOString();
      await save();
    }
    Object.assign(receipt, { verdict: verdict(receipt) });
    receipt.status = receipt.verdict.status;
  } catch (error) {
    receipt.status = "failed"; receipt.error = String(error.message ?? error);
  } finally {
    await app.stop().catch((error) => { receipt.cleanup_error = error.message; });
    receipt.finished_at = new Date().toISOString();
    await save();
    await saveJson(path.join(evidence, "summary.json"), summarize(receipt));
    await assertEvidenceIsMediaFree(evidence);
  }
  return receipt;
}

export function summarize(receipt) {
  return {
    plan_id: receipt.plan_id, backend: receipt.identity.backend, status: receipt.status, verdict: receipt.verdict ?? null,
    by_acceptance_test: Object.fromEntries(["AT1", "AT2", "AT3", "AT4"].map((at) => [at, Object.fromEntries(receipt.cases.filter((c) => c.at === at).map((c) => [c.id, c.status]))])),
    scores: Object.fromEntries(receipt.cases.filter((c) => c.scores).map((c) => [c.id, c.scores])),
  };
}

async function upload(app, projectId, file, mime) {
  const form = new FormData();
  form.append("file", new Blob([await readFile(file)], { type: mime }), path.basename(file));
  return (await app.must("POST", `/api/v1/projects/${projectId}/assets`, form)).id;
}
const mimeOf = (file) => ({ ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".mp4": "video/mp4", ".wav": "audio/wav" })[path.extname(file).toLowerCase()] ?? "application/octet-stream";

async function refModEntry(app, id, projectId) {
  return app.must("GET", `/api/v1/ref-mods/${encodeURIComponent(id)}?projectId=${encodeURIComponent(projectId)}`);
}
async function listRefMods(app, projectId) {
  const value = await app.must("GET", `/api/v1/ref-mods?projectId=${encodeURIComponent(projectId)}`);
  return value.refMods ?? value.refmods ?? value.items ?? value;
}
const refModIdOf = (job) => job.result?.refModId ?? job.payload?.refModId;

/** The rendered file a video job published: the asset's `file.path` (state-relative on the runner). */
async function outputOf(app, job, projectId, state) {
  const result = job.result ?? {};
  const assetId = result.assetId ?? result.assetIds?.[0] ?? result.outputs?.[0]?.assetId ?? result.outputAssetId;
  assert.ok(assetId, `job ${job.id} published no output asset: ${JSON.stringify(result).slice(0, 500)}`);
  const asset = await app.must("GET", `/api/v1/projects/${projectId}/assets/${assetId}`);
  const rel = asset.file?.path ?? asset.path;
  assert.ok(rel, `asset ${assetId} records no file path`);
  const file = path.isAbsolute(rel) ? rel : path.join(state, "data", rel);
  return { assetId, file, sha256: await fileSha(file), bytes: (await stat(file)).size };
}

/** Mean |Δ| (0..255) between two clips, decoded at 64x36 RGB for every frame. */
export async function clipDelta(a, b, run = (cmd, args) => execFile(cmd, args, { encoding: "buffer", maxBuffer: 1 << 28 })) {
  const decode = async (file) => (await run("ffmpeg", ["-v", "error", "-i", file, "-an", "-vf", "scale=64:36:flags=area", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])).stdout;
  const [x, y] = await Promise.all([decode(a), decode(b)]);
  assert.equal(x.length, y.length, "the two clips differ in frame count or size");
  let sum = 0; for (let i = 0; i < x.length; i += 1) sum += Math.abs(x[i] - y[i]);
  return sum / x.length;
}

async function faceScores(app, c, output, { captures, work, projectId }) {
  if (!c.score?.length) return null;
  const frames = path.join(work, "frames", c.id.replace(/[^a-z0-9.-]/gi, "_"));
  await mkdir(frames, { recursive: true });
  const picks = [];
  for (const [label, filter] of [["first", "select=eq(n\\,0)"], ["middle", "select=eq(n\\,62)"], ["last", "select=eq(n\\,123)"]]) {
    const file = path.join(frames, `${label}.png`);
    await execFile("ffmpeg", ["-v", "error", "-i", output.file, "-vf", filter, "-frames:v", "1", "-y", file]);
    picks.push({ label, file, assetId: await upload(app, projectId, file, "image/png") });
  }
  const scores = {};
  for (const person of [...c.score, ...(c.leakage ?? [])]) {
    const source = captures.asset[person].heldOut[1];
    scores[person] = { role: c.score.includes(person) ? "identity" : "leakage", frames: {} };
    for (const pick of picks) {
      const job = await app.must("POST", "/api/v1/face-likeness/compare", { projectId, sourceAssetId: source, candidateAssetId: pick.assetId });
      const done = await app.waitJob(job.id, { seconds: 1800 });
      scores[person].frames[pick.label] = { detected: done.result?.detected ?? null, score: done.result?.score ?? null, reason: done.result?.reason ?? null };
    }
    const numeric = Object.values(scores[person].frames).map((f) => f.score).filter((s) => typeof s === "number");
    scores[person].mean = numeric.length ? numeric.reduce((a, b) => a + b, 0) / numeric.length : null;
  }
  return scores;
}

export async function runCase(c, ctx) {
  const { app, captures, inputs, work, renders, receipt, env } = ctx;
  const projectId = captures.project?.id;
  const state = app.state;
  switch (c.kind) {
    case "setup": {
      captures.project = await app.must("POST", "/api/v1/projects", { name: `SW-6062 RefMod terminal ${inputs.backend}` });
      for (const person of inputs.selection.names) {
        captures.asset[person] = { creation: [], heldOut: [] };
        for (const [key, list] of [["creation", inputs.selection.persons[person].creation], ["heldOut", inputs.selection.persons[person].heldOut]]) {
          for (const entry of list) captures.asset[person][key].push(await upload(app, captures.project.id, path.join(inputs.assetRoot, entry.file), mimeOf(entry.file)));
        }
        const items = captures.asset[person].creation.map((assetId) => ({ assetId, caption: { text: `photo of ${person}` } }));
        captures.dataset[person] = (await app.must("POST", `/api/v1/projects/${captures.project.id}/training/datasets`, { name: `sw6062 ${person}`, items })).id;
      }
      const media = await makeSyntheticMedia(path.join(work, "media"));
      captures.asset.media = {};
      for (const [key, file] of Object.entries(media)) captures.asset.media[key] = await upload(app, captures.project.id, file, mimeOf(file));
      return { project_id: captures.project.id, uploaded: inputs.verified.length, datasets: captures.dataset, synthetic_media: Object.keys(media) };
    }
    case "create": {
      const body = resolveCaptures(c.request, captures);
      const preview = await app.must("POST", `/api/v1/projects/${projectId}/ref-mods/preview`, body);
      const job = await app.must("POST", `/api/v1/projects/${projectId}/ref-mods/jobs`, body);
      const done = await app.waitJob(job.id);
      const id = refModIdOf(done);
      assert.ok(id, `${c.id}: the completed job names no refModId`);
      const entry = await refModEntry(app, id, projectId);
      assert.equal(entry.installState, "installed", `${c.id}: ${id} is ${entry.installState}`);
      const out = { job_id: done.id, refModId: id, artifact_sha256: entry.artifactSha256 ?? entry.latentSha256 ?? null, recipe: entry.recipe ?? body.recipe, preview_plan: preview.plan ?? preview, tokens: entry.tokens ?? entry.tokenCount ?? null, latent_shape: entry.latentShape ?? null, worker: done.workerId, backend: done.backend };
      if (c.expect?.mode) assert.equal(entry.recipe?.mode ?? entry.mode, c.expect.mode, `${c.id}: mode`);
      captures[c.id] = out;
      return out;
    }
    case "lifecycle": return lifecycle(c, ctx);
    case "render": return render(c, ctx);
    case "exchange": return exchange(c, ctx);
    case "import": return importCase(c, ctx);
    case "refusal": return refusal(c, ctx);
    case "comfy-reference": return comfyReference(c);
    default: throw new Error(`${c.id}: unknown case kind ${c.kind}`);
  }

  async function lifecycle(cs) {
    if (cs.op === "retain" || cs.op === "restart") {
      if (cs.op === "restart") await app.restart();
      const retained = {};
      for (const ref of cs.refmods) {
        const entry = await refModEntry(app, captures[ref].refModId, projectId);
        assert.equal(entry.installState, "installed", `${ref} after ${cs.op}: ${entry.installState}`);
        const now = entry.artifactSha256 ?? entry.latentSha256 ?? null;
        if (cs.op === "restart") assert.equal(now, captures[ref].artifact_sha256, `${ref}: artifact changed across the restart`);
        retained[ref] = { refModId: entry.id, artifact_sha256: now, recipe_retained: Boolean(entry.recipe), install_state: entry.installState };
      }
      return { retained, epoch: app.epoch };
    }
    if (cs.op === "delete-originals") {
      const deleted = [];
      for (const person of inputs.selection.names) for (const id of captures.asset[person].creation) {
        await app.must("DELETE", `/api/v1/projects/${projectId}/assets/${id}`);
        await app.call("DELETE", `/api/v1/projects/${projectId}/assets/${id}/purge`);
        deleted.push(id);
      }
      for (const key of ["video", "gif"]) { const id = captures.asset.media[key]; deleted.push(id); }
      return { deleted_creation_assets: deleted.length, note: "creation images deleted and purged; held-out images stay for keyframes and scoring; the synthetic clip stays for continuation/Ref2VA" };
    }
    if (cs.op === "batch-kill-worker") {
      const before = (await listRefMods(app, projectId)).length;
      const body = resolveCaptures(cs.request, captures);
      const job = await app.must("POST", `/api/v1/projects/${projectId}/ref-mods/batch/jobs`, body);
      await app.waitFor(async () => {
        const current = await app.must("GET", `/api/v1/jobs/${job.id}`);
        return (current.result?.items ?? current.payload?.items ?? []).some((i) => i.status === "completed" || i.status === "registered");
      }, 4 * 3600, "first batch item");
      await app.killWorker();
      const killedAt = new Date().toISOString();
      await app.startWorker();
      const final = await app.waitFor(async () => { const j = await app.must("GET", `/api/v1/jobs/${job.id}`); return ["completed", "failed", "canceled"].includes(j.status) && j; }, 6 * 3600, "batch after worker restart");
      const items = (final.result?.items ?? final.payload?.items ?? []).map((i) => ({ name: i.name, status: i.status, refModId: i.refModId ?? null, error: i.error ?? null }));
      assert.equal(items.length, 3, "every batch item must report an outcome");
      assert.ok(items.every((i) => i.status && i.status !== "planned"), `every item reaches an outcome: ${JSON.stringify(items)}`);
      const after = (await listRefMods(app, projectId)).length;
      return { job_id: job.id, killed_at: killedAt, final_status: final.status, items, catalog_delta: after - before, retries: final.attempts ?? null };
    }
    if (cs.op === "cancel-create") {
      const listing = async () => (await listRefMods(app, projectId)).map((e) => e.id).sort();
      const filesUnder = async () => (await readdir(path.join(state, "data", "refmods")).catch(() => [])).sort();
      const [beforeIds, beforeFiles] = [await listing(), await filesUnder()];
      const job = await app.must("POST", `/api/v1/projects/${projectId}/ref-mods/jobs`, resolveCaptures(cs.request, captures));
      await app.waitFor(async () => (await app.must("GET", `/api/v1/jobs/${job.id}`)).status === "running", 1800, "creation start");
      await app.must("POST", `/api/v1/jobs/${job.id}/cancel`, {});
      const done = await app.waitJob(job.id, { accept: ["canceled"], seconds: 1800 });
      const [afterIds, afterFiles] = [await listing(), await filesUnder()];
      assert.deepEqual(afterIds, beforeIds, "a canceled creation must leave no catalog entry");
      assert.deepEqual(afterFiles, beforeFiles, "a canceled creation must leave no artifact directory");
      return { job_id: done.id, status: done.status, catalog_unchanged: true, files_unchanged: true };
    }
    throw new Error(`${cs.id}: unknown lifecycle op ${cs.op}`);
  }

  async function render(cs) {
    if (cs.curveImport) {
      const imported = await app.must("POST", "/api/v1/video/ref-mods/curves/import", cs.curveImport);
      captures.curve.fade_in = { type: "envelope", ...imported.curve };
    }
    const body = resolveCaptures(cs.request, captures);
    const composed = body.refModIds?.length ? await app.call("POST", "/api/v1/video/ref-mods/compose", body) : null;
    if (composed) assert.ok(composed.status < 300, `${cs.id}: compose refused (${composed.status}): ${JSON.stringify(composed.value).slice(0, 1000)}`);
    const job = await app.must("POST", "/api/v1/video/jobs", body);
    const done = await app.waitJob(job.id);
    const output = await outputOf(app, done, projectId, state);
    renders[cs.id] = output;
    const out = {
      job_id: done.id, backend: done.backend, worker: done.workerId, model: done.payload?.model, mode: done.payload?.mode,
      final_settings: done.payload, // the resolved request, incl. the server-pinned artifactSha256 per RefMod
      task: done.result?.task ?? done.result?.h3Task ?? null, checkpoint: done.result?.checkpoint ?? done.result?.h3Checkpoint ?? null,
      composition: composed?.value ?? null, output: { asset_id: output.assetId, sha256: output.sha256, bytes: output.bytes },
    };
    for (const [key, cmp] of [["sameAs", "le"], ["contrastWith", "gt"]]) {
      if (!cs[key]) continue;
      const other = renders[cs[key]];
      assert.ok(other, `${cs.id}: ${cs[key]} has no output to compare`);
      const delta = await clipDelta(output.file, other.file);
      out[key === "sameAs" ? "same_as" : "contrast_with"] = { case: cs[key], mean_abs_delta: delta, identical_bytes: other.sha256 === output.sha256 };
      if (cmp === "le") assert.ok(delta <= inputs.thresholds.sameMax, `${cs.id}: differs from ${cs[key]} by ${delta.toFixed(3)} > ${inputs.thresholds.sameMax}`);
      else assert.ok(delta > inputs.thresholds.contrastMin, `${cs.id}: moved only ${delta.toFixed(3)} from ${cs[key]} (needs > ${inputs.thresholds.contrastMin})`);
    }
    if (cs.baseline?.sha256) out.baseline = { expected_sha256: cs.baseline.sha256, matches: cs.baseline.sha256 === output.sha256 };
    out.scores = await faceScores(app, cs, output, { captures, work, projectId });
    return out;
  }

  async function exchange(cs) {
    const dir = path.join(work, "exchange");
    if (cs.op === "export") {
      await mkdir(path.join(dir, "sceneworks_export"), { recursive: true });
      const files = [];
      for (const ref of cs.refmods) {
        for (const provenance of ["keep", "strip"]) {
          const response = await fetch(`${app.url}/api/v1/ref-mods/${captures[ref].refModId}/export?provenance=${provenance}&format=safetensors&projectId=${projectId}`);
          assert.ok(response.ok, `${ref}: export ${provenance} refused (${response.status})`);
          const bytes = Buffer.from(await response.arrayBuffer());
          const stem = `app_${ref.replace(/[^a-z0-9]/gi, "_")}_${provenance}`;
          await writeFile(path.join(dir, "sceneworks_export", `${stem}.safetensors`), bytes);
          files.push({ ref, provenance, stem, sha256: sha256(bytes), bytes: bytes.length });
        }
        const sidecar = await fetch(`${app.url}/api/v1/ref-mods/${captures[ref].refModId}/export?format=sidecar&projectId=${projectId}`);
        assert.ok(sidecar.ok, `${ref}: sidecar export refused (${sidecar.status})`);
      }
      captures.exports = files;
      return { files, location: "runner-local exchange/sceneworks_export (derived from personal images; never uploaded)" };
    }
    if (cs.op === "upstream-resave") {
      const harness = path.join(env.H3RM_INFERENCE_CHECKOUT, "scripts", "ci", "refmod_upstream_exchange.py");
      await execFile(env.H3RM_UPSTREAM_PYTHON, ["-I", harness, "fetch", "--work", dir], { maxBuffer: 1 << 24 });
      const result = spawnSync(env.H3RM_UPSTREAM_PYTHON, ["-I", harness, "upstream-resave", "--work", dir], { encoding: "utf8", maxBuffer: 1 << 24 });
      const report = JSON.parse(await readFile(path.join(dir, "upstream_resave.json"), "utf8"));
      assert.equal(result.status, 0, `upstream re-save differs: ${JSON.stringify(report.rows.filter((r) => !r.ok))}`);
      return { status: report.status, torch: report.torch, upstream_commit: report.upstream_commit, rows: report.rows.map((r) => ({ stem: r.stem, ok: r.ok, problems: r.problems, latent_sha256: r.object.latent_sha256 })) };
    }
    if (cs.op === "reimport") {
      const rows = [];
      for (const file of captures.exports) {
        const bytes = await readFile(path.join(dir, "upstream_resaved", `${file.stem}.safetensors`));
        const imported = await app.must("POST", "/api/v1/ref-mods/import", { sources: [{ fileName: `${file.stem}_upstream.safetensors`, contentBase64: bytes.toString("base64") }], scope: "project", projectId });
        const entry = (imported.imported ?? [])[0];
        assert.ok(entry?.id, `${file.stem}: SceneWorks refused upstream's re-save: ${JSON.stringify(imported.rejected ?? imported).slice(0, 800)}`);
        const back = Buffer.from(await (await fetch(`${app.url}/api/v1/ref-mods/${entry.id}/export?provenance=strip&format=safetensors&projectId=${projectId}`)).arrayBuffer());
        const original = await readFile(path.join(dir, "sceneworks_export", `${file.stem.replace(/_keep$/, "_strip")}.safetensors`));
        const tensor = (buf) => { const n = Number(buf.readBigUInt64LE(0)); return sha256(buf.subarray(8 + n)); };
        const meta = (buf) => { const n = Number(buf.readBigUInt64LE(0)); return JSON.parse(JSON.parse(buf.subarray(8, 8 + n).toString()).__metadata__.refmod_meta); };
        const a = meta(original), b = meta(back);
        const keys = ["name", "kind", "latent_h", "latent_w", "latent_t", "mode", "source", "source_shape", "pool", "optimize_steps", "tags", "description", "concept_type", "_format_version"];
        const differing = keys.filter((k) => JSON.stringify(a[k]) !== JSON.stringify(b[k]));
        assert.equal(tensor(back), tensor(original), `${file.stem}: the tensor changed across the round trip`);
        assert.deepEqual(differing, [], `${file.stem}: metadata changed across the round trip: ${differing.join(", ")}`);
        rows.push({ stem: file.stem, refModId: entry.id, tensor_bit_exact: true, metadata_key_for_key: true });
      }
      return { rows };
    }
    throw new Error(`${cs.id}: unknown exchange op ${cs.op}`);
  }

  async function importCase(cs) {
    if (cs.op === "legacy-fixtures") {
      const rows = [];
      for (const fixture of legacyFixtures()) {
        const response = await app.call("POST", "/api/v1/ref-mods/import", { sources: [{ fileName: `${fixture.name}.safetensors`, contentBase64: fixture.bytes.toString("base64"), ...(fixture.sidecar ? { sidecarBase64: fixture.sidecar.toString("base64") } : {}) }], scope: "project", projectId });
        const imported = response.value?.imported?.length ?? 0, rejected = response.value?.rejected ?? [];
        const got = imported ? "import" : "refuse";
        rows.push({ name: fixture.name, expect: fixture.expect, got, status: response.status, refusal: rejected[0] ?? null });
        assert.equal(got, fixture.expect, `${fixture.name}: expected ${fixture.expect}, got ${got} (${JSON.stringify(response.value).slice(0, 500)})`);
      }
      return { rows };
    }
    if (cs.op === "community") {
      const body = resolveCaptures(cs.request, captures);
      const response = await app.must("POST", "/api/v1/ref-mods/import", body);
      const job = response.job ?? response.jobs?.[0];
      assert.ok(job?.id, "the Hugging Face import must queue a download job");
      const done = await app.waitJob(job.id, { seconds: 3600, accept: ["completed", "failed"] });
      const items = done.result?.items ?? done.result?.imported ?? [];
      const names = (list) => list.map((i) => i.fileName ?? i.file ?? i.source?.file ?? i.name);
      const imported = names(items.filter((i) => (i.status ?? "imported") === "imported" || i.id));
      const refused = names(done.result?.rejected ?? items.filter((i) => i.status === "refused" || i.refusal));
      for (const f of cs.expect.imported) assert.ok(imported.some((n) => String(n).includes(f.replace(".safetensors", ""))), `${f} was not imported`);
      for (const f of cs.expect.refused) assert.ok(refused.some((n) => String(n).includes(f.replace(".safetensors", ""))), `${f} was not refused`);
      return { repo: COMMUNITY.repo, revision: COMMUNITY.revision, license: COMMUNITY.license, license_acknowledged: true, job_id: done.id, imported, refused, refusals: done.result?.rejected ?? null };
    }
    throw new Error(`${cs.id}: unknown import op ${cs.op}`);
  }

  async function comfyReference(cs) {
    const exportDir = path.join(work, "exchange", "sceneworks_export");
    const refmods = cs.refmodFiles.map((name) => path.join(exportDir, name));
    for (const file of refmods) await stat(file).catch(() => { throw new Error(`${file} is missing: run the campaign on this runner first (AT2 exports)`); });
    const body = resolveCaptures(cs.request, captures);
    const template = JSON.parse(await readFile(env.H3RM_COMFY_WORKFLOW, "utf8"));
    const frames = Math.round(body.duration * body.fps);
    const workflow = fillComfyWorkflow(template, { REFMOD_PATH: refmods[0], REFMOD_PATHS: refmods.join(","), PROMPT: body.prompt, SEED: body.seed, STEPS: body.advanced.steps, WIDTH: body.width, HEIGHT: body.height, FRAMES: frames });
    const comfy = env.H3RM_COMFY_URL.replace(/\/$/, "");
    const queued = await (await fetch(`${comfy}/prompt`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ prompt: workflow }) })).json();
    assert.ok(queued.prompt_id, `ComfyUI refused the workflow: ${JSON.stringify(queued).slice(0, 1000)}`);
    const history = await app.waitFor(async () => { const h = await (await fetch(`${comfy}/history/${queued.prompt_id}`)).json(); return h[queued.prompt_id]?.outputs && h[queued.prompt_id]; }, 4 * 3600, "ComfyUI render");
    const media = Object.values(history.outputs).flatMap((o) => [...(o.gifs ?? []), ...(o.videos ?? []), ...(o.images ?? [])]).find((m) => /\.(mp4|webm|mov)$/i.test(m.filename));
    assert.ok(media, "the ComfyUI workflow produced no video output");
    const bytes = Buffer.from(await (await fetch(`${comfy}/view?${new URLSearchParams({ filename: media.filename, subfolder: media.subfolder ?? "", type: media.type ?? "output" })}`)).arrayBuffer());
    const file = path.join(work, "comfy", `${cs.id.replace(/[^a-z0-9.-]/gi, "_")}${path.extname(media.filename)}`);
    await mkdir(path.dirname(file), { recursive: true });
    await writeFile(file, bytes);
    const output = { file, sha256: sha256(bytes), bytes: bytes.length };
    return { of: cs.of, prompt_id: queued.prompt_id, settings: { prompt: body.prompt, seed: body.seed, steps: body.advanced.steps, width: body.width, height: body.height, frames }, refmod_files: cs.refmodFiles, output: { sha256: output.sha256, bytes: output.bytes }, scores: await faceScores(app, cs, output, { captures, work, projectId }) };
  }

  async function refusal(cs) {
    if (cs.op === "malformed-imports") {
      const rows = [];
      for (const fixture of malformedFixtures()) {
        const response = await app.call("POST", "/api/v1/ref-mods/import", { sources: [{ fileName: `${fixture.name}.safetensors`, contentBase64: fixture.bytes.toString("base64") }], scope: "project", projectId });
        const imported = response.value?.imported?.length ?? 0;
        const reason = response.value?.rejected?.[0] ?? response.value?.error ?? response.value;
        rows.push({ name: fixture.name, status: response.status, refused: imported === 0, reason });
        assert.equal(imported, 0, `${fixture.name} must be refused`);
        assert.ok(JSON.stringify(reason).length > 20, `${fixture.name}: the refusal must say why`);
      }
      return { rows };
    }
    if (cs.op === "token-overflow") {
      const body = resolveCaptures(cs.request, captures);
      const before = (await app.must("GET", `/api/v1/jobs?limit=1000`)).length ?? null;
      const response = await app.call("POST", "/api/v1/video/jobs", body);
      assert.ok(response.status >= 400 && response.status < 500, `token overflow must be refused at submit, got ${response.status}`);
      const message = JSON.stringify(response.value);
      assert.match(message, /token/i, "the refusal must name the token budget");
      return { status: response.status, message: message.slice(0, 2000), jobs_before: before };
    }
    throw new Error(`${cs.id}: unknown refusal op ${cs.op}`);
  }
}

// ── the optional ComfyUI reference lane ─────────────────────────────────────────────────────
// Renders the same seeded settings through an operator-provisioned ComfyUI + MiniMax-H3 install
// (cv-oracle-provision on the CUDA box) with the RefMods the campaign exported, and scores them
// with the same face-likeness jobs. H3RM_COMFY_WORKFLOW is an API-format workflow whose strings
// `{{REFMOD_PATH}}`, `{{PROMPT}}`, `{{SEED}}`, `{{STEPS}}`, `{{WIDTH}}`, `{{HEIGHT}}`, `{{FRAMES}}`
// are substituted per case. Outputs stay on the runner.
export function fillComfyWorkflow(template, values) {
  let text = JSON.stringify(template);
  for (const [key, value] of Object.entries(values)) text = text.split(`{{${key}}}`).join(String(value).replace(/\\/g, "\\\\").replace(/"/g, '\\"'));
  const left = text.match(/\{\{[A-Z_]+\}\}/g);
  assert.ok(!left, `workflow placeholders left unfilled: ${left?.join(", ")}`);
  return JSON.parse(text);
}

async function main() {
  const phase = process.argv[2];
  assert.ok(["preflight", "campaign", "comfy-reference"].includes(phase), "usage: h3-refmod-terminal.mjs preflight|campaign|comfy-reference");
  const env = { ...process.env, H3RM_PHASE: phase };
  if (phase === "preflight") {
    const { receipt } = await preflight(env);
    console.log(JSON.stringify({ status: receipt.status, ...receipt.preflight.plan, files_verified: receipt.preflight.selection.files_verified }));
    return;
  }
  if (phase === "comfy-reference") {
    assert.ok(env.H3RM_COMFY_URL && env.H3RM_COMFY_WORKFLOW, "comfy-reference needs H3RM_COMFY_URL and H3RM_COMFY_WORKFLOW (operator-provisioned ComfyUI)");
  }
  // One Metal model job per Mac at a time (the shared host lock); a re-exec holds it for the run.
  if (env.H3RM_BACKEND === "mlx" && process.platform === "darwin" && await enterMacMetalExecution(24 * 3600)) return;
  const receipt = await campaign(env);
  console.log(JSON.stringify(summarize(receipt)));
  if (receipt.status !== "passed") process.exitCode = 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((error) => { console.error(error.stack ?? error.message); process.exitCode = 1; });
}
