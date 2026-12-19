// SW-6062: the H3 RefMod terminal harness without a model, an app or personal images.
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import http from "node:http";
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { UPSTREAM_HARNESS_SHIM, clipFrames, makeSyntheticMedia, presetRefModSettings, scoredFrames, runCase, uniqueNameForm } from "./h3-refmod-terminal.mjs";
import { applyScope, assertSameCampaign, captureProducer, comfyVerdict, h3AdmittedSize, h3FrameCount, lookupCapture } from "./h3-refmod-terminal-plan.mjs";
import { spawnSync } from "node:child_process";
import { BASELINE_RENDERS, EVIDENCE_REFUSED, OwnedApp, SUBMIT_TIMEOUT_MS, isSubmitRoute, stripPaths, assertEvidenceIsPrivate, baseline, baselineCheckout as baselineCheckoutOf, campaign, lockedInferenceRev, clipDelta, enforceEvidencePrivacy, judgePreexisting, privateValues, fillComfyWorkflow, installAdapters, latentDistance, legacyFixtures, malformedFixtures, preflight, projectFile, readAssetConfig, readLatent, readLoraFile, safetensorsBytes, summarize, treeOf } from "./h3-refmod-terminal.mjs";
import { ACCEPTANCE_TESTS, BACKENDS, DEFAULT_THRESHOLDS, PREEXISTING_CASE_ID, caseDependencies, assertPins, preexistingRefLoraRequest, requestDigest, buildCasePlan, buildComfyPlan, faceVerdict, normalizeOptions, parseSelection, resolveCaptures, validateDispatch, validatePlan, verdict } from "./h3-refmod-terminal-plan.mjs";
import { sha256 } from "./lib/file-sha256.mjs";

const SHA = "a".repeat(40), PIN = "b".repeat(40), UUID = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe";
const REAL_KEYS = ["zz_private_alice", "zz_private_bob"];

/** A synthetic two-person asset root with private-looking keys: placeholder bytes, never images. */
async function assetRoot() {
  const root = await mkdtemp(path.join(tmpdir(), "sw6062-assets-"));
  const manifest = { source_root: root, persons: {}, sha256: {} };
  for (const key of REAL_KEYS) {
    await mkdir(path.join(root, key));
    manifest.persons[key] = { creation: [], held_out: [] };
    for (let i = 0; i < 10; i += 1) {
      const file = `${key}/IMG_${i}.png`, bytes = Buffer.from(`${key}-${i}`);
      await writeFile(path.join(root, file), bytes);
      manifest.sha256[file] = sha256(bytes);
      manifest.persons[key][i < 8 ? "creation" : "held_out"].push({ file, width: 2000, height: 2000, note: "placeholder" });
    }
  }
  await writeFile(path.join(root, "selection.json"), JSON.stringify(manifest));
  const config = path.join(root, "asset-config.json");
  await writeFile(config, JSON.stringify({ asset_root: root }));
  return { root, manifest, config };
}
const options = (over = {}, backend = "mlx") => normalizeOptions({ lora: { id: "my_h3_lora" }, turbo: { id: "minimax_h3_ref2v_turbo", steps: 4 }, community_license_acknowledged: true, preexisting_baseline: { sha256: "c".repeat(64) }, ...(backend === "cuda" ? { cuda_uuid: UUID } : {}), ...over }, backend);

test("person keys are pseudonymized and never appear in case ids or messages", async () => {
  const { manifest, root } = await assetRoot();
  const selection = parseSelection(manifest);
  assert.deepEqual(selection.subjects, ["subject_a", "subject_b"]);
  assert.equal(selection.persons.subject_a.creation.length, 8);
  const plan = buildCasePlan("mlx", selection, options());
  const text = JSON.stringify(plan);
  for (const key of REAL_KEYS) assert.ok(!plan.cases.some((c) => c.id.includes(key)) && !text.includes(`sw6062 ${key}`), "no real key in case ids or names");
  const escaping = structuredClone(manifest);
  escaping.persons[REAL_KEYS[0]].creation[0].file = "../secret.png";
  escaping.sha256["../secret.png"] = "c".repeat(64);
  assert.throws(() => parseSelection(escaping), (error) => /subject_a creation\[0\]: must be relative/.test(error.message) && !error.message.includes(REAL_KEYS[0]));
  await rm(root, { recursive: true });
});

test("every acceptance test has required, gated cases on both backends and captures resolve earlier", async () => {
  const { manifest, root } = await assetRoot();
  const selection = parseSelection(manifest);
  for (const backend of Object.keys(BACKENDS)) {
    const plan = buildCasePlan(backend, selection, options({}, backend));
    const check = validatePlan(plan);
    assert.deepEqual(check.notRun, [], "with every input present nothing is skipped");
    for (const at of ACCEPTANCE_TESTS) assert.ok(plan.cases.some((c) => c.at === at), at);
    const ids = plan.cases.map((c) => c.id);
    for (const id of ["at1.identity.subject_a", "at1.mixed.pooled", "at1.mixed.refined", "at2.numeric.identity", "at2.numeric.refined", "at1.delete-originals", "at1.restart", "at3.base.text-only", "at3.reference.text-only", "at2.reimport", "at2.community", "at3.base.image-to-video-refmod", "at3.base.keyframes-refmod", "at3.base.continuation-trim-refmod", "at3.base.lora-refmod", "at3.reference.ref2va-refmod", "at3.reference.audio-refmod-only", "at3.reference.turbo-refmod", "at3.control.zero-strength", "at3.control.disabled", "at3.control.retention", "at3.control.retention-preset", "at3.control.frame-curve-control-points", "at3.control.frame-curve-per-frame", "at3.control.legacy-curve-preset", "at3.curves.presets", "at3.settings.preset-and-replay", "at3.two-character.none", "at3.two-character", "at3.determinism.repeat", "at4.batch-recovery", "at4.cancel-before-publication", "at4.malformed", "at4.token-overflow", "at4.sequential.without", "at4.preexisting-ref-lora"]) assert.ok(ids.includes(id), id);
    assert.ok(ids.indexOf("at1.delete-originals") < ids.indexOf("at1.restart") && ids.indexOf("at1.restart") < ids.indexOf("at1.render.identity"), "renders happen after the originals are gone and the app restarted");
    for (const c of plan.cases.filter((x) => x.face === "identity")) assert.ok(["at3.base.text-only", "at3.reference.text-only"].includes(c.baseline), `${c.id}: identity gate is measured against a no-RefMod baseline`);
    assert.equal(plan.cases.find((c) => c.id === "at3.two-character").face, "leakage");
    assert.equal(plan.cases.find((c) => c.id === "at3.control.axis-positive").face, "dominant:subject_b");
  }
  await rm(root, { recursive: true });
});

test("optional cases are reported not_run with the input that enables them, never passed", async () => {
  const { manifest, root } = await assetRoot();
  const plan = buildCasePlan("mlx", parseSelection(manifest), normalizeOptions({}, "mlx"));
  assert.deepEqual(validatePlan(plan).notRun.sort(), ["at2.community", "at3.base.lora-refmod", "at3.reference.turbo-refmod", "at4.preexisting-ref-lora"]);
  const lora = buildCasePlan("mlx", parseSelection(manifest), normalizeOptions({ lora: { id: "l" } }, "mlx"));
  const pre = lora.cases.find((c) => c.id === "at4.preexisting-ref-lora");
  assert.equal(pre.required, false, "a LoRA without a recorded baseline cannot prove 'unchanged'");
  assert.equal(pre.gate, "request.preexisting_baseline");
  const receipt = { cases: plan.cases.map((c) => ({ id: c.id, at: c.at, required: c.required !== false, status: c.required === false ? "not_run" : "passed" })) };
  assert.equal(verdict(receipt).status, "passed");
  assert.ok(verdict(receipt).not_run.includes("at2.community"));
  assert.throws(() => normalizeOptions({ community_license_acknowledged: "yes" }), /boolean/);
  assert.throws(() => normalizeOptions({}, "cuda"), /cuda_uuid/);
  await rm(root, { recursive: true });
});

test("face gates: identity vs the no-RefMod baseline, two-character leakage, dominance", () => {
  const t = DEFAULT_THRESHOLDS;
  const frames = (score, detected = true) => ({ first: { detected, score }, middle: { detected, score }, last: { detected, score } });
  const id = { id: "x", face: "identity", score: ["subject_a"] };
  assert.equal(faceVerdict(id, { subject_a: { mean: 0.6, frames: frames(0.6) } }, { subject_a: { mean: 0.3 } }, t).passed, true);
  assert.equal(faceVerdict(id, { subject_a: { mean: 0.32, frames: frames(0.32) } }, { subject_a: { mean: 0.3 } }, t).passed, false, "below the margin");
  assert.equal(faceVerdict(id, { subject_a: { mean: 0.9, frames: { first: { detected: true, score: 0.9 }, middle: { detected: false }, last: { detected: false } } } }, { subject_a: { mean: 0.3 } }, t).passed, false, "face detected in fewer than two frames");
  const two = { id: "y", face: "leakage", score: ["subject_a", "subject_b"] };
  assert.equal(faceVerdict(two, { regions: { left: { subject_a: 0.6, subject_b: 0.2 }, right: { subject_a: 0.1, subject_b: 0.5 } } }, null, t).passed, true);
  assert.equal(faceVerdict(two, { regions: { left: { subject_a: 0.3, subject_b: 0.4 }, right: { subject_a: 0.1, subject_b: 0.5 } } }, null, t).passed, false, "left half leaks subject_b");
  assert.equal(faceVerdict({ id: "z", face: "dominant:subject_b", score: ["subject_a", "subject_b"] }, { subject_a: { mean: 0.2 }, subject_b: { mean: 0.5 } }, null, t).passed, true);
  assert.equal(faceVerdict({ id: "r", face: "record" }, null, null, t).passed, true);
});

test("captures resolve and an unresolved one is refused", () => {
  assert.deepEqual(resolveCaptures({ a: { $cap: "x.y" }, list: [{ $cap: "x.z.0" }] }, { x: { y: 1, z: ["q"] } }), { a: 1, list: ["q"] });
  assert.throws(() => resolveCaptures({ $cap: "x.missing" }, { x: {} }), /unresolved capture/);
});

test("runner routing: either Mac unless a unique label pins one; CUDA listeners are pinned by name", () => {
  assert.deepEqual(validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "mlx", expectedRunner: "any", runnerName: "nax-macos-2" }), { pinned: false });
  assert.deepEqual(validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "mlx", expectedRunner: "nax-macos", runnerName: "nax-macos" }), { pinned: true });
  assert.throws(() => validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "mlx", expectedRunner: "nax-macos", runnerName: "nax-macos-2" }), /other than expected_runner/);
  assert.throws(() => validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "mlx", expectedRunner: "nax-macos-3" }), /unique label/);
  assert.throws(() => validateDispatch({ sceneworksSha: "main", inferenceSha: PIN, backend: "mlx", expectedRunner: "any" }), /40-hex/);
  assert.throws(() => validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "cuda", expectedRunner: "michael-trx50", runnerName: "other" }), /other than expected_runner/);
  assert.equal(BACKENDS.mlx.pinLabels["nax-macos"], "signing");
  assert.deepEqual(validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "mlx", expectedRunner: "nax-macos-2", runnerName: "nax-macos-2" }), { pinned: true });
  assert.throws(() => validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "mlx", expectedRunner: "nax-macos-2", runnerName: "nax-macos" }), /other than expected_runner/);
});

test("pins must all resolve the dispatched inference SHA", () => {
  const manifest = `x = { git = "https://github.com/SceneWorks/inference", rev = "${PIN}" }`;
  const lock = `source = "git+https://github.com/SceneWorks/inference?rev=${PIN}#${PIN}"`;
  assertPins([manifest], lock, PIN);
  assert.throws(() => assertPins([manifest], lock, SHA), /not the dispatched/);
});

test("preflight verifies every hash without a model and leaks no key, path or file name", async () => {
  const { root, manifest, config } = await assetRoot();
  const evidence = await mkdtemp(path.join(tmpdir(), "sw6062-evidence-"));
  const env = { H3RM_BACKEND: "mlx", H3RM_SCENEWORKS_SHA: SHA, H3RM_INFERENCE_SHA: PIN, H3RM_EXPECTED_RUNNER: "any", H3RM_ASSET_CONFIG: config, H3RM_EVIDENCE: evidence, H3RM_SKIP_PIN_CHECK: "1", H3RM_PHASE: "preflight" };
  const tools = { spawnSync: () => ({ status: 0, stdout: "ffmpeg version test\n" }) };
  const { receipt } = await preflight(env, tools);
  assert.equal(receipt.status, "passed");
  assert.equal(receipt.preflight.selection.files_verified, 20);
  assert.equal(receipt.preflight.model_execution, false);
  for (const file of await readdir(evidence)) {
    const text = await readFile(path.join(evidence, file), "utf8");
    for (const secret of [...REAL_KEYS, root, "IMG_"]) assert.ok(!text.includes(secret), `${file} leaks ${secret === root ? "the asset root" : secret}`);
  }
  await writeFile(path.join(root, manifest.persons[REAL_KEYS[1]].held_out[1].file), "tampered");
  await assert.rejects(preflight(env, tools), (error) => /subject_b held_out\[1\]: sha256 does not match/.test(error.message) && !error.message.includes(REAL_KEYS[1]));
  await assert.rejects(preflight({ ...env, H3RM_ASSET_CONFIG: path.join(root, "absent.json") }, tools), /no private asset config on this runner/);
  await rm(root, { recursive: true });
  await rm(evidence, { recursive: true });
});

test("the evidence directory refuses media, real keys and the asset location", async () => {
  const dir = await mkdtemp(path.join(tmpdir(), "sw6062-ev-"));
  await writeFile(path.join(dir, "receipt.json"), JSON.stringify({ subjects: ["subject_a"] }));
  await assertEvidenceIsPrivate(dir, REAL_KEYS);
  await writeFile(path.join(dir, "leak.json"), JSON.stringify({ name: REAL_KEYS[0] }));
  await assert.rejects(assertEvidenceIsPrivate(dir, REAL_KEYS), /private value/);
  await rm(path.join(dir, "leak.json"));
  await writeFile(path.join(dir, "render.mp4"), "x");
  await assert.rejects(assertEvidenceIsPrivate(dir, REAL_KEYS), /no media or tensors/);
  await rm(dir, { recursive: true });
});

test("the private asset config is required, expanded and never echoed", async () => {
  const { root, config } = await assetRoot();
  const loaded = await readAssetConfig(config);
  assert.equal(loaded.assetRoot, root);
  assert.equal(loaded.selectionPath, path.join(root, "selection.json"));
  await assert.rejects(readAssetConfig(""), /H3RM_ASSET_CONFIG is required/);
  await rm(root, { recursive: true });
});

test("project files resolve under the project directory and refuse escapes; trees include partials", async () => {
  const project = await mkdtemp(path.join(tmpdir(), "sw6062-project-"));
  assert.equal(projectFile(project, "assets/a.mp4"), path.join(project, "assets/a.mp4"));
  assert.throws(() => projectFile(project, "../outside.mp4"), /escaped the project/);
  await mkdir(path.join(project, "refmods", "rm_1"), { recursive: true });
  await writeFile(path.join(project, "refmods", ".refmod-x.partial"), "");
  await writeFile(path.join(project, "refmods", "rm_1", "rm_1.safetensors"), "");
  assert.deepEqual(await treeOf(path.join(project, "refmods")), [".refmod-x.partial", path.join("rm_1", "rm_1.safetensors")].sort());
  assert.deepEqual(await treeOf(path.join(project, "absent")), []);
  await rm(project, { recursive: true });
});

test("portable-file fixtures carry the declared defects; legacy no-kind T>1 imports as video", () => {
  const parse = (buf) => { const n = Number(buf.readBigUInt64LE(0)); assert.equal(n % 8, 0); return JSON.parse(buf.subarray(8, 8 + n)); };
  for (const f of [...legacyFixtures(), ...malformedFixtures()]) assert.ok(parse(f.bytes).latent, f.name);
  const byName = Object.fromEntries(malformedFixtures().map((f) => [f.name, f]));
  assert.equal(parse(byName["wrong-dtype"].bytes).latent.dtype, "I32");
  assert.ok(byName.oversize.bytes.length > 32 * 1024 * 1024, "oversize exceeds the 32 MiB file bound");
  assert.equal(parse(byName["bad-metadata"].bytes).__metadata__.refmod_meta, "{not json");
  const legacy = Object.fromEntries(legacyFixtures().map((f) => [f.name, f]));
  assert.equal(legacy.legacy_no_kind_multi_frame.expect, "import");
  assert.deepEqual(legacy.legacy_no_kind_multi_frame.read, { kind: "video", latent_t: 3 });
});

test("latents decode from F16/BF16/F32 and distances are peak-relative and relative-L2", () => {
  const f16 = Buffer.alloc(24 * 16 * 2); f16.writeUInt16LE(0x3c00, 0); // 1.0
  const a = readLatent(safetensorsBytes({ meta: { name: "a" }, payload: f16 }));
  assert.equal(a.values[0], 1);
  assert.deepEqual(a.shape, [1, 24, 1, 4, 4]);
  const bf = Buffer.alloc(24 * 16 * 2); bf.writeUInt16LE(0x3f80, 0); // 1.0
  assert.equal(readLatent(safetensorsBytes({ meta: { name: "b" }, dtype: "BF16", payload: bf })).values[0], 1);
  const d = latentDistance({ shape: [2], values: Float32Array.from([1, 2]) }, { shape: [2], values: Float32Array.from([1, 2.2]) });
  assert.ok(Math.abs(d.peakRelative - 0.2 / 2.2) < 1e-6);
  // [1, C=2, T=2, 1, 1]: frame 1 alone is off, and the other frame does not dilute it.
  const frames = latentDistance({ shape: [1, 2, 2, 1, 1], values: [1, 1.1, 1, 1.1] }, { shape: [1, 2, 2, 1, 1], values: [1, 1, 1, 1] });
  assert.ok(Math.abs(frames.worstFrameRelativeL2 - 0.1) < 1e-9 && frames.relativeL2 < 0.08);
  assert.throws(() => latentDistance({ shape: [1], values: [0] }, { shape: [2], values: [0, 0] }), /shapes differ/);
});

test("the ComfyUI lane reuses the campaign: numeric parity on the AT2 inputs and render comparisons", async () => {
  const filled = fillComfyWorkflow({ "1": { inputs: { path: "{{REFMOD_PATH}}", text: "{{PROMPT}}", seed: "{{SEED}}" } } }, { REFMOD_PATH: "C:\\w\\a.safetensors", PROMPT: 'say "hi"', SEED: 6062 });
  assert.equal(filled["1"].inputs.path, "C:\\w\\a.safetensors");
  assert.throws(() => fillComfyWorkflow({ a: "{{STEPS}}" }, {}), /unfilled/);
  const { manifest, root } = await assetRoot();
  const plan = buildComfyPlan("cuda", parseSelection(manifest), options({}, "cuda"));
  assert.ok(!plan.cases.some((c) => c.kind === "setup"), "the comfy lane never re-uploads the images");
  assert.deepEqual(plan.cases.filter((c) => c.kind === "comfy-extract").map((c) => c.of), ["at2.numeric.identity", "at2.numeric.pooled", "at2.numeric.refined"]);
  assert.deepEqual(plan.cases.find((c) => c.id === "comfy.at3.two-character").refmodFiles, ["app_at1_identity_subject_a_strip.safetensors", "app_at1_identity_subject_b_strip.safetensors"]);
  await rm(root, { recursive: true });
});

test("the summary groups outcomes per acceptance test with gate verdicts only", () => {
  const summary = summarize({ plan_id: "p", identity: { backend: "cuda", runner_name: "r" }, status: "passed", cases: [{ id: "at3.x", at: "AT3", status: "passed", face: { gate: "identity", passed: true } }, { id: "at2.community", at: "AT2", status: "not_run" }] });
  assert.equal(summary.by_acceptance_test.AT2["at2.community"], "not_run");
  assert.deepEqual(summary.gates["at3.x"], { gate: "identity", passed: true });
});

// ── adapters: the operator's LoRA file and the builtin turbo, installed into the fresh app ─────
const TURBO = "minimax_h3_ref2v_turbo_4step";
const LORA_KEY = "celshading";
/** A small kohya-style H3 LoRA header (MLP only, rank 16): placeholder bytes, no real weights. */
const loraBytes = () => safetensorsBytes({ meta: { name: "lora" }, dtype: "F16", shape: [16, 4], extraTensors: { "lora_unet_blocks_30_mlp_fc1.lora_up.weight": Buffer.alloc(8) } });

/**
 * The fake App: the production routes the installer calls, answering as the real server does. An
 * import or download answers 201 with a queued job snapshot; the job then walks its status script
 * one step per `GET /api/v1/jobs/:id`, and only on `completed` does the catalog row appear or flip
 * to installed, carrying what the server records (the declared family, the installed file's
 * sha256). `terminal` is the REAL shared helper (OwnedApp.prototype.terminal) over a simulated
 * clock, so terminal states and the timeout are the driver's own. Overrides: `importReply` /
 * `downloadReply` replace a route's answer, `importScript` / `downloadScript` the job's statuses.
 */
class FakeApp {
  constructor({ catalog = [], importReply, importScript = ["running", "completed"], downloadReply, downloadScript = ["running", "completed"] } = {}) {
    Object.assign(this, { catalog: structuredClone(catalog), importReply, importScript, downloadReply, downloadScript, calls: [], jobs: {}, clock: 0, workerId: "fake", epoch: 1 });
  }
  queue(id, payload, script, onComplete) {
    this.jobs[id] = { snapshot: { id, status: "queued", payload, error: null }, script: [...script], onComplete };
    return { status: 201, value: structuredClone(this.jobs[id].snapshot) };
  }
  async call(method, route, body) {
    this.calls.push({ method, route, body });
    if (method === "GET" && route === "/api/v1/loras") return { status: 200, value: structuredClone(this.catalog) };
    const job = route.match(/^\/api\/v1\/jobs\/([^/?]+)$/);
    if (method === "GET" && job) {
      const entry = this.jobs[decodeURIComponent(job[1])];
      if (!entry) return { status: 404, value: { detail: "Job not found" } };
      if (entry.script.length) {
        entry.snapshot.status = entry.script.shift();
        if (entry.snapshot.status === "completed") entry.onComplete?.();
        if (["failed", "interrupted"].includes(entry.snapshot.status)) entry.snapshot.error = entry.snapshot.status === "failed" ? "LoRA import failed." : "worker stopped";
      }
      return { status: 200, value: structuredClone(entry.snapshot) };
    }
    if (method === "POST" && route === "/api/v1/loras/import") {
      if (this.importReply) return this.importReply;
      const file = body.get("file"), bytes = Buffer.from(await file.arrayBuffer());
      const family = body.get("family"), name = body.get("name");
      const loraId = `${family.replace(/-/g, "_")}_${name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}`;
      return this.queue("imp", { loraId, name, family, scope: body.get("scope") }, this.importScript, () => this.catalog.push({ id: loraId, name, family, scope: body.get("scope"), files: [file.name], installState: "installed", sha256: sha256(bytes) }));
    }
    const download = route.match(/^\/api\/v1\/loras\/([^/]+)\/download$/);
    if (method === "POST" && download) {
      if (this.downloadReply) return this.downloadReply;
      const id = decodeURIComponent(download[1]);
      return this.queue("dl", { loraId: id }, this.downloadScript, () => { this.catalog.find((r) => r.id === id).installState = "installed"; });
    }
    return { status: 404, value: { detail: `fake app: no route ${method} ${route}` } };
  }
  async must(method, route, body) { const r = await this.call(method, route, body); assert.ok(r.status < 300, `${route} ${r.status}`); return r.value; }
  /** OwnedApp.waitFor on a simulated clock: each poll costs the real 2 s interval, without sleeping. */
  async waitFor(fn, seconds, label) {
    for (const end = this.clock + seconds; this.clock < end; this.clock += 2) {
      const value = await fn().catch(() => false);
      if (value) return value;
    }
    throw new Error(`${label} timed out after ${seconds} s`);
  }
  terminal(id, seconds) { return OwnedApp.prototype.terminal.call(this, id, seconds); }
  async build() { return { fake: true }; }
  async start() {}
  async stop() {}
  renders() { return this.calls.filter((c) => c.route.includes("/video/") || c.route.includes("/ref-mods") || c.route.includes("/projects")); }
}
const turboRow = (installState, family = "minimax-h3") => ({ id: TURBO, family, installState, modelIds: ["minimax_h3_ref"] });

/** A private config with a lora_files entry next to the asset root, plus the LoRA file itself. */
async function loraSetup(bytes = loraBytes()) {
  const assets = await assetRoot();
  const dir = await mkdtemp(path.join(tmpdir(), "sw6062-lora-"));
  const file = path.join(dir, "MMH3-Private-Name.safetensors");
  if (bytes) await writeFile(file, bytes);
  await writeFile(assets.config, JSON.stringify({ asset_root: assets.root, lora_files: { [LORA_KEY]: file } }));
  return { ...assets, dir, file, cleanup: async () => { await rm(assets.root, { recursive: true }); await rm(dir, { recursive: true }); } };
}
const loraInputs = async (file, request = { lora: { file_key: LORA_KEY, strength: 0.8 }, turbo: { id: TURBO, steps: 4 } }) => {
  const options = normalizeOptions(request, "mlx");
  return { options, loraFiles: { [LORA_KEY]: file }, loraFile: options.lora?.file_key ? await readLoraFile(LORA_KEY, { [LORA_KEY]: file }) : null };
};

test("request.lora names a catalog id or a private file key, never both; file cases render the app's id", async () => {
  assert.throws(() => normalizeOptions({ lora: { id: "x", file_key: "y" } }), /exactly one of id .* or file_key/);
  assert.throws(() => normalizeOptions({ lora: {} }), /exactly one of/);
  assert.throws(() => normalizeOptions({ lora: { file_key: "../MMH3.safetensors" } }), /never a path/);
  const { manifest, root } = await assetRoot();
  const plan = buildCasePlan("mlx", parseSelection(manifest), options({ lora: { file_key: LORA_KEY, strength: 0.8 } }));
  assert.deepEqual(plan.cases.find((c) => c.id === "at3.base.lora-refmod").request.loras, [{ id: { $cap: "adapters.lora.id" }, strength: 0.8 }]);
  assert.deepEqual(plan.cases.find((c) => c.id === "at4.preexisting-ref-lora").request.loras, [{ id: { $cap: "adapters.lora.id" }, strength: 0.8 }]);
  assert.deepEqual(validatePlan(plan).notRun, [], "a file-named LoRA enables the same cases as an installed id");
  const noBaseline = buildCasePlan("mlx", parseSelection(manifest), normalizeOptions({ lora: { file_key: LORA_KEY } }, "mlx"));
  const pre = noBaseline.cases.find((c) => c.id === "at4.preexisting-ref-lora");
  assert.equal(pre.required, false, "without preexisting_baseline AT4's pre-existing case stays not_run");
  assert.equal(pre.gate, "request.preexisting_baseline");
  assert.ok(noBaseline.cases.find((c) => c.id === "at3.base.lora-refmod").required);
  await rm(root, { recursive: true });
});

test("install success: the LoRA file imports through the upload route as minimax-h3; a cached turbo is used as is", async () => {
  const s = await loraSetup();
  const inputs = await loraInputs(s.file);
  const app = new FakeApp({ catalog: [turboRow("installed")] });
  const out = await installAdapters(app, inputs);
  const upload = app.calls.find((c) => c.route === "/api/v1/loras/import");
  assert.equal(upload.body.get("family"), "minimax-h3");
  assert.equal(upload.body.get("scope"), "global");
  assert.equal(upload.body.get("file").name, `${LORA_KEY}.safetensors`, "uploaded under a neutral name");
  assert.equal(out.lora.status, "installed");
  assert.equal(out.lora.id, "minimax_h3_sw6062_celshading", "the id the app returned");
  assert.equal(out.lora.sha256, sha256(loraBytes()));
  assert.deepEqual({ family: out.lora.family, install_state: out.lora.install_state, catalog_sha256: out.lora.catalog_sha256, job_id: out.lora.job_id }, { family: "minimax-h3", install_state: "installed", catalog_sha256: sha256(loraBytes()), job_id: "imp" }, "what the catalog recorded after the job completed");
  assert.ok(app.calls.some((c) => c.route === "/api/v1/jobs/imp"), "the driver waited on the import job");
  assert.deepEqual({ source: out.turbo.source, status: out.turbo.status }, { source: "model_library", status: "installed" });
  assert.ok(!app.calls.some((c) => c.route.endsWith("/download")), "a turbo already in the model library is not downloaded");
  const text = JSON.stringify(out);
  for (const secret of [s.file, s.dir, "MMH3-Private-Name"]) assert.ok(!text.includes(secret), "the record never carries the file's path or name");
  await s.cleanup();
});

test("a missing or unnamed LoRA file is refused at preflight, naming the key and never the path", async () => {
  const s = await loraSetup(null);
  await assert.rejects(readLoraFile(LORA_KEY, { [LORA_KEY]: s.file }), (e) => /lora_files.celshading is missing on this runner \(ENOENT\)/.test(e.message) && !e.message.includes(s.dir));
  await assert.rejects(readLoraFile("other", { [LORA_KEY]: s.file }), /"other" is not in this runner's private config/);
  await writeFile(s.file, "not a safetensors file at all");
  await assert.rejects(readLoraFile(LORA_KEY, { [LORA_KEY]: s.file }), /not a safetensors file/);
  await rm(s.file);
  const evidence = await mkdtemp(path.join(tmpdir(), "sw6062-evidence-"));
  const env = { H3RM_BACKEND: "mlx", H3RM_SCENEWORKS_SHA: SHA, H3RM_INFERENCE_SHA: PIN, H3RM_EXPECTED_RUNNER: "any", H3RM_ASSET_CONFIG: s.config, H3RM_EVIDENCE: evidence, H3RM_SKIP_PIN_CHECK: "1", H3RM_PHASE: "preflight", H3RM_REQUEST: JSON.stringify({ lora: { file_key: LORA_KEY } }) };
  const tools = { spawnSync: () => ({ status: 0, stdout: "ffmpeg version test\n" }) };
  await assert.rejects(preflight(env, tools), /lora_files.celshading is missing/);
  await writeFile(s.file, loraBytes());
  const { receipt } = await preflight(env, tools);
  assert.deepEqual(receipt.preflight.lora_file, { file_key: LORA_KEY, sha256: sha256(loraBytes()), bytes: loraBytes().length, tensors: 2 });
  for (const f of await readdir(evidence)) assert.ok(!(await readFile(path.join(evidence, f), "utf8")).includes(s.dir), `${f} leaks the LoRA file's location`);
  await rm(evidence, { recursive: true });
  await s.cleanup();
});

test("rejected import validation fails the install with the product's reason, at the route or in the job", async () => {
  const s = await loraSetup();
  const inputs = await loraInputs(s.file);
  const refused = new FakeApp({ catalog: [turboRow("installed")], importReply: { status: 400, value: { detail: "LoRA file appears to be a wan model, but family was declared as minimax-h3." } } });
  const out = {};
  await assert.rejects(installAdapters(refused, inputs, out), /file_key "celshading": the product refused the import as a minimax-h3 LoRA \(HTTP 400\): LoRA file appears to be a wan model/);
  assert.deepEqual({ status: out.lora.status, http_status: out.lora.http_status, sha256: out.lora.sha256 }, { status: "rejected", http_status: 400, sha256: sha256(loraBytes()) });
  assert.equal(out.turbo, undefined, "nothing after a refused import is attempted");
  const failedJob = new FakeApp({ catalog: [turboRow("installed")], importScript: ["running", "failed"] });
  await assert.rejects(installAdapters(failedJob, inputs, {}), /import job imp ended failed: LoRA import failed\./);
  assert.ok(!failedJob.catalog.some((r) => r.id.startsWith("minimax_h3_sw6062")), "a failed import leaves no catalog entry");
  await s.cleanup();
});

test("turbo: a builtin without weights is fetched by the product's download; a refused or absent one stops the run", async () => {
  const inputs = await loraInputs(null, { turbo: { id: TURBO, steps: 4 } });
  const app = new FakeApp({ catalog: [turboRow("missing")] });
  const out = await installAdapters(app, inputs);
  assert.ok(app.calls.some((c) => c.method === "POST" && c.route === `/api/v1/loras/${TURBO}/download`));
  assert.deepEqual({ source: out.turbo.source, status: out.turbo.status, job_id: out.turbo.job_id, install_state: out.turbo.install_state }, { source: "product_download", status: "installed", job_id: "dl", install_state: "installed" });
  assert.equal(out.lora, undefined);
  const raced = await installAdapters(new FakeApp({ catalog: [turboRow("missing")], downloadReply: { status: 400, value: { detail: "LoRA is already installed", code: "lora_already_installed" } } }), inputs).catch((e) => e);
  assert.ok(raced instanceof Error && /is missing after the product's download/.test(raced.message), "an already-installed answer is re-checked against the catalog");
  await assert.rejects(installAdapters(new FakeApp({ catalog: [turboRow("missing")], downloadReply: { status: 403, value: { detail: "requires accepting its license" } } }), inputs), /request.turbo.id "minimax_h3_ref2v_turbo_4step" is not installed and the product refused its download \(HTTP 403\): requires accepting its license/);
  await assert.rejects(installAdapters(new FakeApp({ catalog: [turboRow("missing")], downloadScript: ["running", "failed"] }), inputs), /download job dl ended failed: LoRA import failed\./);
  await assert.rejects(installAdapters(new FakeApp({ catalog: [] }), inputs), /not in the fresh app's LoRA catalog/);
  await assert.rejects(installAdapters(new FakeApp({ catalog: [] }), await loraInputs(null, { lora: { id: "my_user_lora" } })), /request.lora.id "my_user_lora" is not in the fresh app's LoRA catalog .* request.lora.file_key/);
});

test("the campaign installs adapters before any case and stops with no render when the install fails", async () => {
  const s = await loraSetup();
  const evidence = await mkdtemp(path.join(tmpdir(), "sw6062-evidence-"));
  const work = await mkdtemp(path.join(tmpdir(), "sw6062-work-"));
  const env = { H3RM_BACKEND: "mlx", H3RM_SCENEWORKS_SHA: SHA, H3RM_INFERENCE_SHA: PIN, H3RM_EXPECTED_RUNNER: "any", H3RM_ASSET_CONFIG: s.config, H3RM_EVIDENCE: evidence, H3RM_WORK: work, H3RM_MODEL_LIBRARY: work, H3RM_SKIP_PIN_CHECK: "1", H3RM_PHASE: "campaign", H3RM_INFERENCE_CHECKOUT: "x", H3RM_UPSTREAM_PYTHON: "x", H3RM_REQUEST: JSON.stringify({ lora: { file_key: LORA_KEY }, turbo: { id: TURBO, steps: 4 } }) };
  let app;
  const App = class extends FakeApp { constructor() { super({ catalog: [turboRow("installed")], importReply: { status: 400, value: { detail: "Unsupported MiniMax-H3 adapter namespace or layout" } } }); app = this; } };
  const receipt = await campaign(env, { App, spawnSync: () => ({ status: 0, stdout: "ffmpeg version test\n" }) });
  assert.equal(receipt.status, "failed");
  assert.match(receipt.error, /refused the import as a minimax-h3 LoRA/);
  assert.equal(receipt.adapters.lora.status, "rejected");
  assert.deepEqual(app.renders(), [], "no project, RefMod or render request reaches the app");
  assert.ok(receipt.cases.every((c) => c.status === "pending" || c.status === "not_run"));
  for (const f of await readdir(evidence)) assert.ok(!(await readFile(path.join(evidence, f), "utf8")).includes(s.dir), `${f} leaks the LoRA file's location`);
  await Promise.all([rm(evidence, { recursive: true }), rm(work, { recursive: true }), s.cleanup()]);
});

test("the evidence check catches a Windows path in its JSON-escaped spelling", async () => {
  const dir = await mkdtemp(path.join(tmpdir(), "sw6062-ev-"));
  const windows = "C:\\sw\\x.safetensors";
  await writeFile(path.join(dir, "receipt.json"), JSON.stringify({ error: `could not read ${windows}` }));
  assert.ok(!(await readFile(path.join(dir, "receipt.json"), "utf8")).includes(windows), "the raw spelling is not in the JSON");
  await assert.rejects(assertEvidenceIsPrivate(dir, [windows]), /private value/);
  await writeFile(path.join(dir, "receipt.json"), `plain ${windows}`);
  await assert.rejects(assertEvidenceIsPrivate(dir, [windows]), /private value/, "the raw spelling is still caught");
  await writeFile(path.join(dir, "receipt.json"), JSON.stringify({ file_key: "celshading" }));
  await assertEvidenceIsPrivate(dir, [windows]);
  await rm(dir, { recursive: true });
});

test("an accepted import or download without a job id fails at once instead of waiting out the timeout", async () => {
  const s = await loraSetup();
  const imported = new FakeApp({ catalog: [turboRow("installed")], importReply: { status: 201, value: { status: "queued" } } });
  await assert.rejects(installAdapters(imported, await loraInputs(s.file)), /import was accepted \(HTTP 201\) but the product named no job id/);
  assert.equal(imported.clock, 0, "no polling happened");
  const downloaded = new FakeApp({ catalog: [turboRow("missing")], downloadReply: { status: 201, value: { id: null } } });
  const out = {};
  await assert.rejects(installAdapters(downloaded, await loraInputs(null, { turbo: { id: TURBO, steps: 4 } }), out), /request.turbo.id "minimax_h3_ref2v_turbo_4step": the download was accepted \(HTTP 201\) but the product named no job id/);
  assert.equal(out.turbo.status, "failed");
  assert.equal(downloaded.clock, 0);
  await s.cleanup();
});

test("an interrupted install job is terminal in the shared helper; a job that never ends times out", async () => {
  const s = await loraSetup();
  const inputs = await loraInputs(s.file);
  const interrupted = new FakeApp({ catalog: [turboRow("installed")], importScript: ["running", "interrupted", "running"] });
  const out = {};
  await assert.rejects(installAdapters(interrupted, inputs, out), /import job imp ended interrupted: worker stopped/);
  assert.equal(interrupted.clock, 2, "the second poll saw `interrupted` and stopped waiting");
  assert.deepEqual({ status: out.lora.status, job_status: out.lora.job_status }, { status: "rejected", job_status: "interrupted" });
  const stuck = new FakeApp({ catalog: [turboRow("installed")], importScript: Array(10_000).fill("running") });
  await assert.rejects(installAdapters(stuck, inputs), /job imp timed out after 1800 s/);
  assert.equal(stuck.clock, 1800, "the wait is bounded by the import's 1800 s");
  const slowDownload = new FakeApp({ catalog: [turboRow("missing")], downloadScript: Array(10_000).fill("running") });
  await assert.rejects(installAdapters(slowDownload, await loraInputs(null, { turbo: { id: TURBO, steps: 4 } })), /job dl timed out after 10800 s/);
  await s.cleanup();
});

test("a catalog adapter of another family is refused before any download or render", async () => {
  const inputs = await loraInputs(null, { turbo: { id: TURBO, steps: 4 } });
  for (const [family, label] of [["wan", "wan"], [null, "family-less"]]) {
    const app = new FakeApp({ catalog: [turboRow("missing", family)] });
    const out = {};
    await assert.rejects(installAdapters(app, inputs, out), new RegExp(`request.turbo.id "${TURBO}" is a ${label} LoRA in the catalog, not minimax-h3`));
    assert.equal(out.turbo.status, "wrong_family");
    assert.ok(!app.calls.some((c) => c.route.endsWith("/download")), "no download of a wrong-family adapter");
  }
  const spelled = await installAdapters(new FakeApp({ catalog: [turboRow("installed", "MiniMax_H3")] }), inputs);
  assert.equal(spelled.turbo.status, "installed", "family spellings canonicalize as the product's do");
});

// ── the `baseline` phase: AT4's pre-feature digest from a build without RefMods ──────────────────
const BASE_SHA = "c".repeat(40), BASE_PIN = "9335f21caba7139c63600a9f0fba8e69ec62c90b";
/** A fake baseline checkout: a Cargo.lock pinning one inference commit, and no RefMod sources. */
async function baselineCheckout({ revs = [BASE_PIN], refmods = false } = {}) {
  const root = await mkdtemp(path.join(tmpdir(), "sw6062-baseline-src-"));
  await writeFile(path.join(root, "Cargo.lock"), revs.map((r, i) => `[[package]]\nname = "c${i}"\nsource = "git+https://github.com/SceneWorks/inference?rev=${r}#${r}"\n`).join("\n"));
  if (refmods) { await mkdir(path.join(root, "apps", "rust-api", "src"), { recursive: true }); await writeFile(path.join(root, "apps", "rust-api", "src", "refmods.rs"), ""); }
  return root;
}
/**
 * The fake App plus the project, upload and video routes a render takes. Each render is its own job
 * (`vid-<n>`) whose clip lands in the project as `assets/out-<n>.mp4`, with bytes `clips[n]`.
 */
class FakeRenderApp extends FakeApp {
  constructor(opts = {}) { const { clips = [Buffer.from("fake mp4 bytes"), Buffer.from("fake mp4 bytes")], ...rest } = opts; super({ catalog: [turboRow("missing")], ...rest }); Object.assign(this, { project: null, clips, renders_: 0, written: [] }); }
  async call(method, route, body) {
    if (method === "POST" && route === "/api/v1/projects") {
      this.calls.push({ method, route, body });
      this.project = await mkdtemp(path.join(tmpdir(), "sw6062-baseline-project-"));
      return { status: 201, value: { id: "p1", path: this.project } };
    }
    if (method === "POST" && route === "/api/v1/projects/p1/assets") { this.calls.push({ method, route, body }); return { status: 201, value: { id: "asset-1" } }; }
    if (method === "GET" && route === "/api/v1/projects/p1/assets") { this.calls.push({ method, route }); return { status: 200, value: Array.from({ length: this.renders_ }, (_, n) => ({ id: `out-${n}`, file: { path: `assets/out-${n}.mp4` } })) }; }
    if (method === "POST" && route === "/api/v1/video/jobs") {
      this.calls.push({ method, route, body });
      const n = this.renders_++, id = `vid-${n}`;
      return this.queue(id, structuredClone(body), ["running", "completed"], () => {
        Object.assign(this.jobs[id].snapshot, { result: { assetIds: [`out-${n}`] }, backend: "mlx" });
        this.written.push(mkdir(path.join(this.project, "assets"), { recursive: true }).then(() => writeFile(path.join(this.project, "assets", `out-${n}.mp4`), this.clips[n])));
      });
    }
    return super.call(method, route, body);
  }
  async waitJob(id, options) { const job = await OwnedApp.prototype.waitJob.call(this, id, options); await Promise.all(this.written); return job; }
}
async function baselineEnv(s, over = {}) {
  const evidence = await mkdtemp(path.join(tmpdir(), "sw6062-evidence-"));
  const work = await mkdtemp(path.join(tmpdir(), "sw6062-baseline-work-"));
  const root = await baselineCheckout(over.checkout);
  const request = { lora: { file_key: LORA_KEY, strength: 0.8 }, turbo: { id: TURBO, steps: 4 }, ...(over.request ?? {}) };
  const env = { H3RM_BACKEND: "mlx", H3RM_SCENEWORKS_SHA: SHA, H3RM_INFERENCE_SHA: PIN, H3RM_EXPECTED_RUNNER: "any", H3RM_ASSET_CONFIG: s.config, H3RM_EVIDENCE: evidence, H3RM_WORK: work, H3RM_MODEL_LIBRARY: work, H3RM_SKIP_PIN_CHECK: "1", H3RM_BASELINE_ROOT: root, H3RM_BASELINE_SCENEWORKS_SHA: BASE_SHA, H3RM_REQUEST: JSON.stringify(request), ...(over.env ?? {}) };
  return { env, evidence, work, root, request, cleanup: () => Promise.all([evidence, work, root].map((d) => rm(d, { recursive: true, force: true }))) };
}
const tools = { spawnSync: () => ({ status: 0, stdout: "ffmpeg version test\n" }) };
/** The baseline checkout's HEAD as `git rev-parse` prints it. */
const atBase = { ...tools, gitHead: async () => `${BASE_SHA}\n` };
/** A clipDelta stand-in that behaves like the real one on the two ends: identical bytes measure 0. */
const realisticDelta = (log = []) => async (a, b) => { log.push([path.basename(a), path.basename(b)]); return (await readFile(a)).equals(await readFile(b)) ? 0 : 2.5; };

test("baseline: builds the baseline checkout, imports the LoRA, renders only AT4's request and records its digest", async () => {
  const s = await loraSetup();
  const b = await baselineEnv(s);
  let app, constructedWith;
  const App = class extends FakeRenderApp { constructor(args) { super(); app = this; constructedWith = args; } };
  const measured = [];
  const out = await baseline({ ...b.env, RUNNER_NAME: undefined }, { App, clipDelta: realisticDelta(measured), ...atBase });
  assert.equal(out.status, "passed", out.error);
  assert.equal(constructedWith.root, path.resolve(b.root), "the app is built from the baseline checkout, not the feature's");
  assert.equal(constructedWith.work, b.work);
  const opts = normalizeOptions(b.request, "mlx");
  const planned = buildCasePlan("mlx", parseSelection(JSON.parse(await readFile(path.join(s.root, "selection.json"), "utf8"))), opts).cases.find((c) => c.id === PREEXISTING_CASE_ID);
  assert.deepEqual(planned.request, preexistingRefLoraRequest(opts, "subject_a"), "the campaign's AT4 request comes from the same builder");
  assert.deepEqual({ case_id: out.case_id, baseline_sceneworks_sha: out.baseline_sceneworks_sha, inference_sha: out.inference_sha, backend: out.backend, request_sha256: out.request_sha256, output_sha256: out.output_sha256 },
    { case_id: PREEXISTING_CASE_ID, baseline_sceneworks_sha: BASE_SHA, inference_sha: BASE_PIN, backend: "mlx", request_sha256: requestDigest(planned.request), output_sha256: sha256(app.clips[0]) });
  const video = app.calls.filter((c) => c.route === "/api/v1/video/jobs");
  assert.equal(video.length, 2, "AT4's request, rendered twice");
  assert.deepEqual(video[1].body, video[0].body, "the repeat is the identical request");
  assert.deepEqual(out.outputs.map((o) => [o.render, o.job_id, o.sha256]), [[0, "vid-0", sha256(app.clips[0])], [1, "vid-1", sha256(app.clips[1])]]);
  assert.deepEqual(measured, [BASELINE_RENDERS], "the repeat difference is measured between the two renders kept in the run directory");
  assert.deepEqual({ byte_equal: out.baseline_repeat.byte_equal, mean_abs_delta: out.baseline_repeat.mean_abs_delta, threshold: out.baseline_repeat.threshold, reproducible: out.baseline_repeat.reproducible }, { byte_equal: true, mean_abs_delta: 0, threshold: 1, reproducible: true });
  const referenceSha = sha256(Buffer.from(`${REAL_KEYS[0]}-8`));
  const manifestSha = sha256(await readFile(path.join(s.root, "selection.json")));
  assert.deepEqual(out.inputs, { lora_file_sha256: sha256(loraBytes()), lora_id: null, reference_image: "subject_a held_out[0]", reference_image_matches: true, selection_manifest_sha256: manifestSha }, "the uploaded record: the LoRA file's digest, and only that the reference image matched the manifest");
  const uploaded = await readFile(path.join(b.evidence, "baseline.json"), "utf8");
  assert.ok(!uploaded.includes(referenceSha), "no per-photo digest leaves the run directory");
  for (const digest of Object.values(JSON.parse(await readFile(path.join(s.root, "selection.json"), "utf8")).sha256)) assert.ok(!uploaded.includes(digest), "no selection image's digest is uploaded");
  const local = JSON.parse(await readFile(path.join(b.work, "baseline.json"), "utf8"));
  assert.equal(local.inputs.reference_image_sha256, referenceSha, "the runner-local record keeps it for the campaign's comparison");
  assert.deepEqual((await readdir(b.work)).filter((f) => !f.startsWith(".")).sort(), ["at4-baseline-0.mp4", "at4-baseline-1.mp4", "baseline.json"], "the renders and the record stay in the runner-local run directory");
  assert.deepEqual(await readFile(path.join(b.work, "at4-baseline-0.mp4")), app.clips[0]);
  assert.deepEqual({ model: video[0].body.model, mode: video[0].body.mode, seed: video[0].body.seed, steps: video[0].body.advanced.steps, refs: video[0].body.referenceAssetIds, loras: video[0].body.loras, refModIds: video[0].body.refModIds },
    { model: "minimax_h3_ref", mode: "reference_to_video", seed: 6062, steps: 30, refs: ["asset-1"], loras: [{ id: "minimax_h3_sw6062_celshading", strength: 0.8 }], refModIds: undefined });
  assert.equal(app.calls.filter((c) => c.route === "/api/v1/projects/p1/assets" && c.method === "POST").length, 1, "only the one held-out image is uploaded");
  assert.ok(!app.calls.some((c) => c.route.endsWith("/download")), "the turbo adapter is not part of the baseline");
  assert.deepEqual((await readdir(b.evidence)).sort(), ["baseline.json", "preflight.json"]);
  const text = await readFile(path.join(b.evidence, "baseline.json"), "utf8");
  for (const secret of [s.file, s.dir, s.root, ...REAL_KEYS, b.root]) assert.ok(!text.includes(secret), "baseline.json carries no private value or checkout location");
  // The operator feeds both digests to the campaign; the plan carries them to the AT4 render.
  const fed = buildCasePlan("mlx", parseSelection(JSON.parse(await readFile(path.join(s.root, "selection.json"), "utf8"))), normalizeOptions({ ...b.request, preexisting_baseline: { sha256: out.output_sha256, request_sha256: out.request_sha256 } }, "mlx")).cases.find((c) => c.id === PREEXISTING_CASE_ID);
  assert.deepEqual({ required: fed.required, baselineSha256: fed.baselineSha256, baselineRequestSha256: fed.baselineRequestSha256, digest: requestDigest(fed.request) }, { required: true, baselineSha256: out.output_sha256, baselineRequestSha256: out.request_sha256, digest: out.request_sha256 });
  await rm(app.project, { recursive: true });
  await Promise.all([b.cleanup(), s.cleanup()]);
});

test("baseline refuses a checkout with RefMods, an ambiguous pin, reused state, a missing LoRA or the feature commit", async () => {
  const s = await loraSetup();
  const cases = [
    [{ checkout: { refmods: true } }, /already contains RefMods/],
    [{ checkout: { revs: [BASE_PIN, PIN] } }, /pin exactly one inference commit, found 2/],
    [{ request: { lora: null } }, /needs request.lora/],
    [{ env: { H3RM_BASELINE_SCENEWORKS_SHA: SHA } }, /must not be the feature commit/],
    [{ env: { H3RM_BASELINE_SCENEWORKS_SHA: "main" } }, /40-hex SceneWorks commit without RefMods/],
  ];
  for (const [over, expected] of cases) {
    const b = await baselineEnv(s, over);
    let built = false;
    const App = class extends FakeRenderApp { async build() { built = true; return {}; } };
    await assert.rejects(baseline(b.env, { App, ...atBase }), expected);
    assert.equal(built, false, `${expected}: refused before any build`);
    await b.cleanup();
  }
  const b = await baselineEnv(s);
  await mkdir(path.join(b.work, "app-state"));
  await assert.rejects(baseline(b.env, { App: FakeRenderApp, ...atBase }), /fresh run directory; app-state is already there/);
  await b.cleanup();
  const moved = await baselineEnv(s);
  let builtAtWrongHead = false;
  await assert.rejects(baseline(moved.env, { App: class extends FakeRenderApp { async build() { builtAtWrongHead = true; return {}; } }, ...tools, gitHead: async () => "d".repeat(40) }), /the baseline checkout is at d{40}, not baseline_sceneworks_sha/);
  assert.equal(builtAtWrongHead, false);
  await moved.cleanup();
  const failing = await baselineEnv(s);
  const Refused = class extends FakeRenderApp { constructor() { super({ importReply: { status: 400, value: { detail: "Unsupported MiniMax-H3 adapter namespace or layout" } } }); } };
  const out = await baseline(failing.env, { App: Refused, ...atBase });
  assert.equal(out.status, "failed");
  assert.match(out.error, /refused the import as a minimax-h3 LoRA/);
  assert.equal(out.output_sha256, undefined, "no digest without a render");
  assert.ok(JSON.parse(await readFile(path.join(failing.evidence, "baseline.json"), "utf8")).error, "the failure is in the evidence");
  const noisy = await baselineEnv(s);
  const Differing = class extends FakeRenderApp { constructor() { super({ clips: [Buffer.from("render a"), Buffer.from("render b")] }); } };
  const repeat = (await baseline(noisy.env, { App: Differing, clipDelta: realisticDelta(), ...atBase })).baseline_repeat;
  assert.deepEqual({ byte_equal: repeat.byte_equal, mean_abs_delta: repeat.mean_abs_delta, reproducible: repeat.reproducible }, { byte_equal: false, mean_abs_delta: 2.5, reproducible: false }, "a repeat beyond the threshold is recorded as not reproducible");
  await noisy.cleanup();
  await Promise.all([failing.cleanup(), s.cleanup()]);
});

test("the AT4 request digest ignores key order and app-local ids, and changes with any setting", () => {
  const opts = normalizeOptions({ lora: { file_key: LORA_KEY } }, "mlx");
  const request = preexistingRefLoraRequest(opts, "subject_a");
  const reordered = Object.fromEntries(Object.entries(request).reverse());
  assert.equal(requestDigest(reordered), requestDigest(request));
  assert.notEqual(requestDigest(preexistingRefLoraRequest(normalizeOptions({ lora: { file_key: LORA_KEY }, render: { seed: 7 } }, "mlx"), "subject_a")), requestDigest(request));
  assert.notEqual(requestDigest(preexistingRefLoraRequest(normalizeOptions({ lora: { file_key: LORA_KEY, strength: 0.5 } }, "mlx"), "subject_a")), requestDigest(request));
  assert.deepEqual(request.loras, [{ id: { $cap: "adapters.lora.id" }, strength: 1 }], "the LoRA is a capture, so the digest never holds an app's id");
  assert.throws(() => normalizeOptions({ preexisting_baseline: { sha256: "c".repeat(64), request_sha256: "nope" } }), /request_sha256 must be the baseline.json request_sha256/);
});

// ── the campaign's AT4 judgement against a baseline run directory ─────────────────────────────
/**
 * A baseline run directory as the baseline phase leaves it (`<work_root>/<run>-<attempt>-baseline`):
 * its record and its two renders, from the LoRA file and reference image the fixtures use.
 */
async function baselineRunDir({ runner = "nax-macos", backend = "mlx", repeat = 0.3, status = "passed", requestSha = null, inputs = {} } = {}) {
  const parent = await mkdtemp(path.join(tmpdir(), "sw6062-work-root-"));
  const dir = path.join(parent, "77-1-baseline");
  await mkdir(dir);
  const first = Buffer.from("baseline render 0");
  await writeFile(path.join(dir, BASELINE_RENDERS[0]), first);
  await writeFile(path.join(dir, BASELINE_RENDERS[1]), Buffer.from("baseline render 1"));
  const request = requestSha ?? requestDigest(preexistingRefLoraRequest(normalizeOptions({ lora: { file_key: LORA_KEY } }, "mlx"), "subject_a"));
  const recorded = { lora_file_sha256: sha256(loraBytes()), lora_id: null, reference_image: "subject_a held_out[0]", reference_image_sha256: sha256(Buffer.from(`${REAL_KEYS[0]}-8`)), ...inputs };
  await writeFile(path.join(dir, "baseline.json"), JSON.stringify({ case_id: PREEXISTING_CASE_ID, status, backend, runner, baseline_sceneworks_sha: BASE_SHA, inference_sha: BASE_PIN, request_sha256: request, inputs: recorded, outputs: [{ render: 0, sha256: sha256(first) }, { render: 1, sha256: "e".repeat(64) }], baseline_repeat: { byte_equal: false, mean_abs_delta: repeat, threshold: 1 } }));
  return { parent, dir, firstSha: sha256(first), request, work: path.join(parent, "88-1"), cleanup: () => rm(parent, { recursive: true }) };
}

test("campaign: the baseline run (by id, on this runner) enables AT4 with its digests; anything else is refused by name", async () => {
  const s = await loraSetup();
  const run = await baselineRunDir();
  const evidence = await mkdtemp(path.join(tmpdir(), "sw6062-evidence-"));
  const env = { H3RM_BACKEND: "mlx", H3RM_SCENEWORKS_SHA: SHA, H3RM_INFERENCE_SHA: PIN, H3RM_EXPECTED_RUNNER: "nax-macos", RUNNER_NAME: "nax-macos", H3RM_ASSET_CONFIG: s.config, H3RM_EVIDENCE: evidence, H3RM_SKIP_PIN_CHECK: "1", H3RM_PHASE: "preflight", H3RM_WORK: run.work, H3RM_BASELINE_RUN: "77-1", H3RM_REQUEST: JSON.stringify({ lora: { file_key: LORA_KEY } }) };
  const mac = { ...tools, platform: "darwin" };
  const { plan, receipt, inputs } = await preflight(env, mac);
  assert.equal(inputs.baselineDir, run.dir, "derived from work_root and the run id, never passed as a path");
  const at4 = plan.cases.find((c) => c.id === PREEXISTING_CASE_ID);
  assert.deepEqual({ required: at4.required, baselineSha256: at4.baselineSha256, baselineRequestSha256: at4.baselineRequestSha256 }, { required: true, baselineSha256: run.firstSha, baselineRequestSha256: run.request });
  assert.equal(receipt.preflight.baseline_run.runner, "nax-macos");
  assert.ok(!(await readFile(path.join(evidence, "preflight.json"), "utf8")).includes(run.parent), "no runner directory in the evidence");
  const refused = async (over, expected, label) => {
    const error = await preflight({ ...env, ...over }, mac).catch((e) => e);
    assert.ok(error instanceof Error && expected.test(error.message), `${label}: ${error?.message}`);
    assert.ok(!error.message.includes(run.parent), `${label}: the error names no runner path`);
  };
  await refused({ RUNNER_NAME: "nax-macos-2", H3RM_EXPECTED_RUNNER: "any" }, /must run on the baseline's runner \(nax-macos\), not nax-macos-2/, "another runner");
  await refused({ H3RM_REQUEST: JSON.stringify({ lora: { file_key: LORA_KEY }, preexisting_baseline: { sha256: "f".repeat(64) } }) }, /disagrees with the baseline run's first render/, "explicit digest");
  await refused({ H3RM_BASELINE_RUN: "../x" }, /baseline_run must be the baseline's "<run id>-<attempt>"/, "a path for a run id");
  await refused({ H3RM_BASELINE_RUN: "99-1" }, /holds no baseline.json/, "an unknown run");
  for (const [label, fixture, expected] of [
    ["failed baseline", { status: "failed" }, /did not pass \(failed\)/],
    ["wrong backend", { backend: "cuda" }, /the baseline ran on the cuda lane, not mlx/],
    ["other LoRA file", { inputs: { lora_file_sha256: "a".repeat(64) } }, /the baseline rendered a different LoRA file \(lora_files.celshading sha256 [0-9a-f]{64} vs the baseline's a{64}\)/],
    ["other reference image", { inputs: { reference_image_sha256: "b".repeat(64) } }, /the baseline rendered a different reference image \(subject_a held_out\[0\] in the selection manifest differs from the baseline's\)/],
  ]) {
    const other = await baselineRunDir(fixture);
    await refused({ H3RM_WORK: other.work }, expected, label);
    await other.cleanup();
  }
  await rm(path.join(run.dir, BASELINE_RENDERS[0]));
  await refused({}, /the baseline run's first render at4-baseline-0.mp4 is missing \(ENOENT\)/, "missing render");
  await writeFile(path.join(run.dir, BASELINE_RENDERS[0]), "replaced");
  await refused({}, /the baseline run's first render at4-baseline-0.mp4 was altered: sha256 [0-9a-f]{64}, recorded [0-9a-f]{64}/, "altered render");
  await Promise.all([run.cleanup(), rm(evidence, { recursive: true }), s.cleanup()]);
});

test("clipDelta errors and the evidence check never carry a runner path", async () => {
  const dir = await mkdtemp(path.join(tmpdir(), "sw6062-run-"));
  const fail = async () => { throw Object.assign(new Error(`Command failed: ffmpeg -v error -i ${dir}/at4-baseline-0.mp4`), { code: 1 }); };
  const error = await clipDelta(path.join(dir, "a.mp4"), path.join(dir, "at4-baseline-0.mp4"), fail).catch((e) => e);
  assert.match(error.message, /^ffmpeg could not decode (a|at4-baseline-0)\.mp4 \(1\)$/);
  assert.ok(!error.message.includes(dir));
  const evidence = await mkdtemp(path.join(tmpdir(), "sw6062-ev-"));
  await writeFile(path.join(evidence, "receipt.json"), JSON.stringify({ error: `see ${dir}` }));
  const inputs = { selectionRaw: JSON.stringify({ persons: {} }), assetRoot: "/a/b", selectionPath: "/a/b/s.json", loraFiles: {}, baselineDir: null };
  await assert.rejects(assertEvidenceIsPrivate(evidence, privateValues(inputs, [dir])), /private value/);
  await Promise.all([rm(dir, { recursive: true }), rm(evidence, { recursive: true })]);
});

test("OwnedApp builds, copies config and spawns from its root, and refuses a busy port or a dead API", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "sw6062-root-"));
  const work = await mkdtemp(path.join(tmpdir(), "sw6062-app-work-"));
  await mkdir(path.join(root, "config", "manifests"), { recursive: true });
  await writeFile(path.join(root, "config", "manifests", "marker.jsonc"), "{}");
  // No dev-host here: the build keeps cargo's default folder, which cargo metadata names.
  const buildFolder = path.join(work, "cargo-default-build");
  const binary = path.join(buildFolder, "release", process.platform === "win32" ? "sceneworks-rust-api.exe" : "sceneworks-rust-api");
  const cargoExec = (command, args, options) => {
    assert.deepEqual([command, args[0], options.cwd, options.env.CARGO_TARGET_DIR], ["cargo", "metadata", root, undefined]);
    return JSON.stringify({ target_directory: buildFolder });
  };
  await mkdir(path.dirname(binary), { recursive: true });
  await writeFile(binary, "binary");
  const spawned = [];
  const child = (exitCode = null) => { const listeners = {}; return { exitCode, signalCode: null, pid: 1, once: (event, fn) => { listeners[event] = fn; if (event === "exit" && exitCode !== null) setImmediate(() => fn(exitCode)); } }; };
  const spawnImpl = (command, args, options) => { spawned.push({ command, args, cwd: options.cwd }); return command === "cargo" ? child(0) : child(spawned.length === 2 && dead ? 1 : null); };
  let dead = false;
  class Probed extends OwnedApp {
    async call(method, route) {
      if (route === "/api/v1/health") return { status: 200, value: { readiness: { status: "ready" } } };
      if (route === "/api/v1/workers") return { status: 200, value: [{ id: this.workerId, status: "idle" }, UTILITY_WORKER] };
      if (route === "/api/v1/model-library") return { status: 200, value: { configuredLibraryPath: path.join(this.modelLibrary, "hub"), expectedLibrary: null, probeStatus: "available", available: true } };
      if (route === "/api/v1/model-library/relocate") throw new Error("the driver must never relocate the library");
      return { status: 404, value: null };
    }
  }
  const app = new Probed({ backend: "cuda", work, modelLibrary: work, env: { CARGO_TARGET_DIR: path.join(work, "private-target") }, root, spawnImpl, cargoExec, portInUse: async () => false }); // dev-host: allow-path test fixture: a caller's folder the build must drop
  const built = await app.build();
  assert.equal(built.binary_sha256, sha256(Buffer.from("binary")));
  await app.start();
  assert.deepEqual(spawned.map((c) => [c.command === binary ? "binary" : c.command, c.cwd]), [["cargo", root], ["binary", root], ["binary", root]], "cargo, the API and the worker all run from the root checkout");
  assert.ok(spawned[0].args.includes("sceneworks-rust-api/backend-candle"));
  assert.equal(await readFile(path.join(work, "app-state", "config", "manifests", "marker.jsonc"), "utf8"), "{}", "the app's config is copied from the root checkout");
  await assert.rejects(new Probed({ backend: "cuda", work, modelLibrary: work, env: {}, root, spawnImpl, portInUse: async () => true }).start(), /port 17962 is already in use/);
  dead = true; spawned.length = 1;
  const stale = new Probed({ backend: "cuda", work, modelLibrary: work, env: {}, root, spawnImpl, portInUse: async () => false });
  stale.binary = binary;
  // The API died while a stale listener answered: the readiness wait (or the post-readiness check) says so.
  await assert.rejects(stale.start(), /API readiness: the api process exited \(code 1\)|the spawned API exited \(1\) although port 17962 answered/);
  await Promise.all([rm(root, { recursive: true }), rm(work, { recursive: true })]);
});

test("AT4 judgement: bytes, else the repeat standard against the baseline's first render; a non-reproducible baseline fails", async () => {
  const run = await baselineRunDir();
  const opts = normalizeOptions({ lora: { file_key: LORA_KEY }, preexisting_baseline: { sha256: run.firstSha, request_sha256: run.request } }, "mlx");
  const cs = buildCasePlan("mlx", { subjects: ["subject_a", "subject_b"], persons: {} }, opts).cases.find((c) => c.id === PREEXISTING_CASE_ID);
  const baselineRun = { file: path.join(run.dir, BASELINE_RENDERS[0]), repeat: { mean_abs_delta: 0.3 } };
  const thresholds = DEFAULT_THRESHOLDS;
  const calls = [];
  const delta = (d) => async (a, b) => { calls.push([a, b]); return d; };
  const same = await judgePreexisting(cs, { sha256: run.firstSha, file: "/run/at4.mp4" }, { baselineRun, thresholds, clipDeltaImpl: delta(9) });
  assert.deepEqual({ passed: same.passed, byte_equal: same.byte_equal, mean_abs_delta: same.mean_abs_delta, threshold: same.threshold }, { passed: true, byte_equal: true, mean_abs_delta: 0, threshold: 1 });
  assert.equal(calls.length, 0, "equal bytes need no pixel measurement");
  const near = await judgePreexisting(cs, { sha256: "d".repeat(64), file: "/run/at4.mp4" }, { baselineRun, thresholds, clipDeltaImpl: delta(0.8) });
  assert.deepEqual({ passed: near.passed, byte_equal: near.byte_equal, mean_abs_delta: near.mean_abs_delta, baseline_repeat: near.baseline_repeat }, { passed: true, byte_equal: false, mean_abs_delta: 0.8, baseline_repeat: { mean_abs_delta: 0.3 } });
  assert.deepEqual(calls.at(-1), ["/run/at4.mp4", baselineRun.file], "measured against the baseline's FIRST render");
  const far = await judgePreexisting(cs, { sha256: "d".repeat(64), file: "/run/at4.mp4" }, { baselineRun, thresholds, clipDeltaImpl: delta(1.7) }).catch((e) => e);
  assert.match(far.message, /differs from the baseline's first render by 1\.700 > 1 \(baseline repeat 0\.3, byte_equal false\)/);
  assert.deepEqual({ passed: far.record.passed, mean_abs_delta: far.record.mean_abs_delta }, { passed: false, mean_abs_delta: 1.7 }, "the failure keeps its numbers for the receipt");
  const noisy = await judgePreexisting(cs, { sha256: run.firstSha, file: "/run/at4.mp4" }, { baselineRun: { ...baselineRun, repeat: { mean_abs_delta: 1.2 } }, thresholds, clipDeltaImpl: delta(0) }).catch((e) => e);
  assert.match(noisy.message, /the baseline is not reproducible: its own repeat differs by 1\.2 > 1/, "never widened, even when the bytes match");
  const other = { ...cs, request: { ...cs.request, seed: 1 } };
  await assert.rejects(judgePreexisting(other, { sha256: run.firstSha, file: "x" }, { baselineRun, thresholds }), /this request differs from the one the baseline rendered/);
  await assert.rejects(judgePreexisting(cs, { sha256: "d".repeat(64), file: "x" }, { baselineRun: null, thresholds }), /without baseline_run the pixel difference cannot be measured/);
  assert.ok((await judgePreexisting(cs, { sha256: run.firstSha, file: "x" }, { baselineRun: null, thresholds })).passed, "a digest-only baseline still passes on equal bytes");
  await rm(run.dir, { recursive: true });
});

// ── a privacy refusal withholds the whole evidence directory ─────────────────────────────────
test("a privacy violation deletes the offending files and writes the refusal marker; a clean directory gets none", async () => {
  const dir = await mkdtemp(path.join(tmpdir(), "sw6062-ev-"));
  await writeFile(path.join(dir, "receipt.json"), JSON.stringify({ status: "failed", cases: [] }));
  await enforceEvidencePrivacy(dir, REAL_KEYS);
  assert.deepEqual(await readdir(dir), ["receipt.json"], "a failed but private run keeps its evidence for upload");
  await writeFile(path.join(dir, "leak.json"), JSON.stringify({ error: `could not read ${REAL_KEYS[0]}` }));
  await writeFile(path.join(dir, "frame.png"), "x");
  await assert.rejects(enforceEvidencePrivacy(dir, REAL_KEYS), /no media or tensors: frame.png/);
  assert.deepEqual((await readdir(dir)).sort(), [EVIDENCE_REFUSED, "receipt.json"].sort(), "the offending files are gone and the marker withholds the rest");
  await rm(dir, { recursive: true });
});

test("every phase refuses its evidence on a leak: campaign and baseline", async () => {
  const s = await loraSetup();
  // A product error that echoes a real person key lands in the receipt (path stripping cannot know a
  // key is private); the driver must refuse it, and the job summary must still say what happened.
  const echo = { status: 400, value: { detail: `no dataset for ${REAL_KEYS[0]}` } };
  const evidence = await mkdtemp(path.join(tmpdir(), "sw6062-evidence-"));
  const work = await mkdtemp(path.join(tmpdir(), "sw6062-work-"));
  const summaryFile = path.join(work, "step-summary.md");
  const env = { H3RM_BACKEND: "mlx", H3RM_SCENEWORKS_SHA: SHA, H3RM_INFERENCE_SHA: PIN, H3RM_EXPECTED_RUNNER: "any", H3RM_ASSET_CONFIG: s.config, H3RM_EVIDENCE: evidence, H3RM_WORK: work, H3RM_MODEL_LIBRARY: work, H3RM_SKIP_PIN_CHECK: "1", H3RM_PHASE: "campaign", H3RM_INFERENCE_CHECKOUT: "x", H3RM_UPSTREAM_PYTHON: "x", H3RM_REQUEST: JSON.stringify({ lora: { file_key: LORA_KEY } }), GITHUB_STEP_SUMMARY: summaryFile };
  const Leaky = class extends FakeApp { constructor() { super({ importReply: echo }); } };
  await assert.rejects(campaign(env, { App: Leaky, ...tools }), /receipt.json(, summary.json)? carries a private value/);
  const left = await readdir(evidence);
  assert.ok(left.includes(EVIDENCE_REFUSED) && !left.includes("receipt.json"), `campaign: ${left}`);
  const summary = await readFile(summaryFile, "utf8");
  assert.match(summary, /evidence withheld by the privacy check/);
  assert.match(summary, /\| at1\.setup \| pending \|/, "every case is listed with its status");
  assert.match(summary, /\| \(run\) \| failed \| \(withheld: still carried a private value\) \|/, "an error that still carries a private value is withheld");
  for (const secret of [...REAL_KEYS, s.root, s.dir, work]) assert.ok(!summary.includes(secret), "the summary itself passes the privacy check");
  const b = await baselineEnv(s);
  const LeakyRender = class extends FakeRenderApp { constructor() { super({ importReply: echo }); } };
  await assert.rejects(baseline(b.env, { App: LeakyRender, ...atBase }), /baseline.json carries a private value/);
  const baselineLeft = await readdir(b.evidence);
  assert.ok(baselineLeft.includes(EVIDENCE_REFUSED) && !baselineLeft.includes("baseline.json"), `baseline: ${baselineLeft}`);
  await Promise.all([rm(evidence, { recursive: true }), rm(work, { recursive: true }), b.cleanup(), s.cleanup()]);
});

test("workflow: the refusal marker skips the summary and the upload; any other failure still uploads", async () => {
  const workflow = await readFile(new URL("../.github/workflows/h3-refmod-terminal.yml", import.meta.url), "utf8");
  const step = (name) => {
    const start = workflow.indexOf(`- name: ${name}`);
    assert.ok(start >= 0, name);
    const next = workflow.indexOf("\n      - ", start + 1);
    return workflow.slice(start, next < 0 ? undefined : next);
  };
  const gate = step("Check whether the driver refused the evidence");
  assert.match(gate, /id: evidence_gate/);
  assert.match(gate, /if: always\(\)/);
  assert.ok(gate.includes(`$H3RM_EVIDENCE/${EVIDENCE_REFUSED}`), "the gate reads the driver's own marker name");
  assert.match(gate, /refused=true/);
  for (const name of ["Write the job summary", "Retain the JSON evidence"]) {
    assert.match(step(name), /if: \$\{\{ always\(\) && steps\.evidence_gate\.outputs\.refused != 'true' \}\}/, `${name}: skipped on refusal, kept on any other failure`);
  }
  assert.ok(workflow.indexOf("- name: Check whether the driver refused the evidence") < workflow.indexOf("- name: Write the job summary"), "the gate runs before the steps it gates");
});

// ── each phase runs with ONLY the env the workflow sets (derived from the YAML) ──────────────
/**
 * The H3RM_* names the workflow sets for one dispatch: the job's `env:` block plus every name a step
 * that runs for this phase/backend appends to GITHUB_ENV. Step conditions are evaluated on
 * `inputs.phase` / `inputs.backend` (`always()` is true); a condition on anything else counts as true.
 */
function workflowH3rmEnv(yaml, { phase, backend }) {
  const names = new Set();
  const job = yaml.match(/\n {4}env:\n((?: {6}[A-Z0-9_]+: .*\n)+)/);
  assert.ok(job, "the job has an env block");
  for (const [, name] of job[1].matchAll(/^ {6}([A-Z0-9_]+):/gm)) if (name.startsWith("H3RM_")) names.add(name);
  const steps = yaml.slice(yaml.indexOf("\n    steps:\n")).split(/\n {6}- /).slice(1);
  assert.ok(steps.length > 5, "the workflow's steps were found");
  const runs = (condition) => {
    if (!condition) return true;
    let expr = condition.trim().replace(/^\$\{\{\s*/, "").replace(/\s*\}\}$/, "");
    if (/steps\.|github\.|hashFiles|fromJSON|format\(/.test(expr)) return true;
    expr = expr.replace(/always\(\)/g, "true").replace(/inputs\.phase/g, JSON.stringify(phase)).replace(/inputs\.backend/g, JSON.stringify(backend)).replace(/==/g, "===").replace(/!===/g, "!==");
    assert.match(expr, /^[\s"'a-z0-9\-=!&|()]*$/i, `an unexpected step condition: ${condition}`);
    return Function(`return (${expr});`)();
  };
  for (const step of steps) {
    if (!runs(step.match(/^ {8}if: (.+)$/m)?.[1])) continue;
    for (const line of step.split("\n").filter((l) => l.includes("GITHUB_ENV"))) for (const [, name] of line.matchAll(/(H3RM_[A-Z0-9_]+)=/g)) names.add(name);
  }
  return names;
}

test("every H3RM_* the driver reads in production is one the workflow sets; the rest are named local overrides", async () => {
  const yaml = await readFile(new URL("../.github/workflows/h3-refmod-terminal.yml", import.meta.url), "utf8");
  const driver = await readFile(new URL("./h3-refmod-terminal.mjs", import.meta.url), "utf8");
  const read = new Set([...driver.matchAll(/env\.(H3RM_[A-Z0-9_]+)/g)].map((m) => m[1]));
  const set = new Set(["preflight", "campaign", "baseline", "comfy-reference"].flatMap((phase) => ["mlx", "cuda"].flatMap((backend) => [...workflowH3rmEnv(yaml, { phase, backend })])));
  const localOnly = { H3RM_PHASE: "set by the driver's main() from argv", H3RM_SKIP_PIN_CHECK: "local preflight only", H3RM_BASELINE_ROOT: "test/local override of ../baseline", H3RM_BASELINE_RUN_DIR: "test/local override of the derived baseline run dir" };
  assert.deepEqual([...read].filter((n) => !set.has(n) && !localOnly[n]).sort(), [], "the driver reads a name the workflow never sets");
  for (const name of Object.keys(localOnly)) assert.ok(!set.has(name), `${name} is local-only: the workflow must not set it`);
  assert.ok(workflowH3rmEnv(yaml, { phase: "campaign", backend: "mlx" }).has("H3RM_UPSTREAM_PYTHON"));
  assert.ok(!workflowH3rmEnv(yaml, { phase: "baseline", backend: "cuda" }).has("H3RM_UPSTREAM_PYTHON"), "the venv step is campaign-only");
});

test("preflight, baseline and campaign each run with only the workflow's env, chained like the real dispatches", async () => {
  const yaml = await readFile(new URL("../.github/workflows/h3-refmod-terminal.yml", import.meta.url), "utf8");
  const s = await loraSetup();
  const workRoot = await mkdtemp(path.join(tmpdir(), "sw6062-work-root-"));
  const checkout = await baselineCheckout();
  const pin = lockedInferenceRev(await readFile(new URL("../Cargo.lock", import.meta.url), "utf8"));
  const request = JSON.stringify({ lora: { file_key: LORA_KEY } });
  // What each workflow-set name holds on a runner (the resolve step's derivations); a name the YAML
  // starts setting without a value here fails the test, so this list cannot drift silently.
  const values = (run, phase) => {
    const dir = path.join(workRoot, `${run}${phase === "baseline" ? "-baseline" : ""}`);
    return {
      H3RM_BACKEND: "mlx", H3RM_SCENEWORKS_SHA: SHA, H3RM_INFERENCE_SHA: pin, H3RM_EXPECTED_RUNNER: "nax-macos", H3RM_REQUEST: request,
      H3RM_PHASE_INPUT: phase, H3RM_BASELINE_SCENEWORKS_SHA: phase === "baseline" ? BASE_SHA : "", H3RM_BASELINE_RUN: phase === "campaign" ? "77-1" : "",
      H3RM_ASSET_CONFIG: s.config, H3RM_MODEL_LIBRARY: workRoot, H3RM_WORK: dir, H3RM_CAMPAIGN_DIR: dir, H3RM_EVIDENCE: path.join(workRoot, `evidence-${run}-${phase}`),
      H3RM_INFERENCE_CHECKOUT: path.join(workRoot, "inference"), H3RM_UPSTREAM_PYTHON: path.join(workRoot, "venv", "python"),
    };
  };
  const envFor = (run, phase, argvPhase) => {
    const names = workflowH3rmEnv(yaml, { phase, backend: "mlx" });
    const all = values(run, phase);
    const env = { RUNNER_NAME: "nax-macos", GITHUB_RUN_ID: run.split("-")[0], GITHUB_RUN_ATTEMPT: "1", H3RM_PHASE: argvPhase };
    for (const name of names) { assert.ok(name in all, `the workflow now sets ${name}: give it a runner value here`); env[name] = all[name]; }
    return env;
  };
  const deps = { ...tools, platform: "darwin", baselineRoot: checkout, gitHead: async () => BASE_SHA };
  for (const [run, phase] of [["77-1", "baseline"], ["88-1", "campaign"]]) {
    await mkdir(values(run, phase).H3RM_WORK, { recursive: true });
    await mkdir(values(run, phase).H3RM_EVIDENCE, { recursive: true });
  }
  // The metadata preflight step of the baseline dispatch, then its baseline step.
  assert.equal((await preflight(envFor("77-1", "baseline", "preflight"), deps)).receipt.status, "passed");
  const base = await baseline(envFor("77-1", "baseline", "baseline"), { ...deps, App: FakeRenderApp, clipDelta: realisticDelta() });
  assert.equal(base.status, "passed", base.error);
  // The campaign dispatch on the same runner, naming the baseline by run id only.
  const pre = await preflight(envFor("88-1", "campaign", "preflight"), deps);
  assert.equal(pre.plan.cases.find((c) => c.id === PREEXISTING_CASE_ID).required, true, "AT4 is enabled from the derived baseline run directory");
  const receipt = await campaign(envFor("88-1", "campaign", "campaign"), { ...deps, App: class extends FakeApp { constructor() { super({ importReply: { status: 400, value: { detail: "stop here" } } }); } } });
  assert.match(receipt.error, /stop here/, "the campaign got past every env check to the app");
  assert.ok(!(await readdir(values("88-1", "campaign").H3RM_EVIDENCE)).includes(EVIDENCE_REFUSED), "an ordinary failure writes no refusal marker");
  await Promise.all([rm(workRoot, { recursive: true }), rm(checkout, { recursive: true }), s.cleanup()]);
});

test("the baseline checkout is found beside the driver's checkout without any env value, or refused without its path", async () => {
  const checkout = await baselineCheckout();
  assert.equal(await baselineCheckoutOf({}, { baselineRoot: checkout }), path.resolve(checkout));
  const missing = path.join(checkout, "absent");
  const error = await baselineCheckoutOf({}, { baselineRoot: missing }).catch((e) => e);
  assert.match(error.message, /no baseline checkout beside this one \(\.\.\/baseline\)/);
  assert.ok(!error.message.includes(checkout), "the error names no path");
  const defaulted = await baselineCheckoutOf({}, {}).catch((e) => e);
  assert.ok(defaulted instanceof Error ? /\.\.\/baseline/.test(defaulted.message) : defaulted === path.resolve(new URL("..", import.meta.url).pathname, "..", "baseline"), "the default is ../baseline beside this checkout");
  await rm(checkout, { recursive: true });
});

// ── the owned app's processes: the worker's held stdin, and waits that see a dead process ────
/** A spawned child as Node gives it: exit code/signal, an `exit` event, and (when piped) a stdin. */
function fakeChild({ piped, onStdinEnd } = {}) {
  const child = new EventEmitter();
  Object.assign(child, { pid: 4242, exitCode: null, signalCode: null, exit(code) { if (child.exitCode !== null) return; child.exitCode = code; child.emit("exit", code, null); } });
  if (piped) child.stdin = { ended: false, endedAt: null, on() {}, end() { this.ended = true; this.endedAt = Date.now(); onStdinEnd?.(child); } };
  return child;
}
/** The API's in-process CPU utility loop as /api/v1/workers lists it (abridged capabilities). */
const UTILITY_WORKER = Object.freeze({ id: "rust-utility-worker-inprocess-0", gpuId: "cpu", status: "idle", capabilities: ["cpu", "lora_download", "lora_import", "model_download", "ref_mod_import"] });
async function appFixture({ worker = {}, registers = true, library, utility = true, ...appOptions } = {}) {
  const work = await mkdtemp(path.join(tmpdir(), "sw6062-proc-"));
  await mkdir(path.join(work, "app-state", "config"), { recursive: true });
  const spawned = [];
  const signals = [];
  const libraryCalls = [];
  const spawnImpl = (command, args, options) => {
    const isWorker = options.env.SCENEWORKS_WORKER_ONLY === "1";
    // A Windows worker child stops gracefully on stdin EOF, as the product's worker does.
    const child = fakeChild({ piped: options.stdio[0] === "pipe", onStdinEnd: (c) => setImmediate(() => c.exit(0)) });
    spawned.push({ name: isWorker ? "worker" : "api", stdin: options.stdio[0], env: options.env, child });
    if (isWorker) worker.onSpawn?.(child, work);
    return child;
  };
  class App extends OwnedApp {
    signal(child, force) { signals.push({ name: child.serviceName, force, at: Date.now() }); setImmediate(() => child.exit(1)); }
    async call(method, route) {
      if (route === "/api/v1/health") return { status: 200, value: { readiness: { status: "ready" } } };
      if (route === "/api/v1/workers") return { status: 200, value: registers ? [{ id: this.workerId, status: "idle", capabilities: ["mlx"] }, ...(utility ? [UTILITY_WORKER] : [])] : [] };
      if (route === "/api/v1/model-library") { libraryCalls.push(method); return { status: 200, value: library ? library(this.modelLibrary) : { configuredLibraryPath: path.join(this.modelLibrary, "hub"), expectedLibrary: null, probeStatus: "available", available: true } }; }
      if (route === "/api/v1/model-library/relocate") throw new Error("the driver must never relocate the library");
      return { status: 404, value: null };
    }
  }
  const app = new App({ backend: "cuda", work, modelLibrary: work, env: {}, root: ROOT_DIR, spawnImpl, portInUse: async () => false, platform: "win32", ...appOptions });
  app.binary = path.join(work, "sceneworks-rust-api.exe");
  return { app, work, spawned, signals, libraryCalls, cleanup: () => rm(work, { recursive: true }) };
}
const ROOT_DIR = path.resolve(new URL("..", import.meta.url).pathname);

test("the worker gets a piped stdin that stays open until stop(), which closes it before any signal", async () => {
  const f = await appFixture();
  await f.app.start();
  const worker = f.spawned.find((s) => s.name === "worker"), api = f.spawned.find((s) => s.name === "api");
  assert.equal(worker.stdin, "pipe", "the worker's stdin is a pipe the driver holds");
  assert.equal(worker.env.SCENEWORKS_WORKER_CHILD, "1", "the worker stays a supervised child");
  assert.equal(api.stdin, "ignore", "the API has no stdin shutdown contract (it stops on Ctrl-C / SIGTERM / parent PID)");
  assert.equal(worker.child.stdin.ended, false, "still open after start");
  await new Promise((resolve) => setTimeout(resolve, 50));
  assert.equal(worker.child.exitCode, null, "and the worker keeps running");
  await f.app.stop();
  assert.equal(worker.child.stdin.ended, true, "stop() closes the worker's stdin");
  assert.equal(worker.child.exitCode, 0, "the worker stopped gracefully on EOF");
  assert.deepEqual(f.signals.map((s) => s.name), ["api"], "no taskkill for a worker that stopped on EOF; the API is signalled");
  await f.cleanup();
});

test("stop() falls back to a signal when the worker ignores its closed stdin, after a bounded wait", async () => {
  const f = await appFixture({ worker: { onSpawn: (child) => { child.stdin.end = function () { this.ended = true; this.endedAt = Date.now(); }; } } });
  await f.app.start();
  const worker = f.spawned.find((s) => s.name === "worker");
  await f.app.kill(worker.child, { force: false, graceMs: 50 });
  assert.ok(worker.child.stdin.ended, "stdin closed first");
  const signal = f.signals.find((s) => s.name === "worker");
  assert.ok(signal && signal.at >= worker.child.stdin.endedAt + 40, "the signal comes only after the grace period");
  assert.equal(worker.child.exitCode, 1);
  await f.cleanup();
});

test("a worker that exits right after spawning fails the registration wait at once, with its code and log tail", async () => {
  const f = await appFixture({ registers: false, worker: { onSpawn: (child, work) => setTimeout(async () => {
    await writeFile(path.join(work, "worker-1.log"), `INFO worker registered\nINFO reading ${work}${path.sep}app-state${path.sep}config\nINFO offline heartbeat sent\n`);
    child.exit(0);
  }, 20) } });
  const started = Date.now();
  const error = await f.app.start().catch((e) => e);
  assert.ok(error instanceof Error, "start() rejects");
  assert.match(error.message, /^worker registration: the worker process exited \(code 0\); last log lines:\nINFO worker registered\nINFO reading <path>\nINFO offline heartbeat sent$/);
  assert.ok(!error.message.includes(f.work), "the log tail carries no runner path");
  assert.ok(Date.now() - started < 1500, `failed at once, not after the 300 s timeout (${Date.now() - started} ms)`);
  await f.cleanup();
});

test("stripPaths removes runner directories and absolute paths from log lines", () => {
  assert.equal(stripPaths("opened C:\\sw-work\\run\\api-1.log for append", []), "opened <path> for append");
  assert.equal(stripPaths("read /Users/someone/x.mp4: ENOENT", []), "read <path>: ENOENT");
  assert.equal(stripPaths("job abc at 12:30 via http://127.0.0.1:17962/api/v1/jobs", []), "job abc at 12:30 via http://127.0.0.1:17962/api/v1/jobs");
  assert.equal(stripPaths("cwd=relative/dir state=/opt/run/x", []), "cwd=relative/dir state=<path>");
});

// ── the model library binds through HF_HOME at spawn, as the desktop shell does ──────────────
test("the library is bound by HF_HOME at spawn and read back write-free; relocate is never called", async () => {
  const f = await appFixture();
  await f.app.start();
  assert.deepEqual(f.libraryCalls, ["GET"], "one write-free probe, no relocate");
  for (const s of f.spawned) {
    assert.equal(s.env.HF_HOME, f.work, `${s.name}: HF_HOME names the model library`);
    assert.equal(s.env.HF_HUB_CACHE, path.join(f.work, "hub"), `${s.name}: the hub cache follows it`);
  }
  assert.deepEqual(f.app.library, { mechanism: "spawn_env_hf_home", configured_library_matches: true, available: true, probe_status: "available", identity_bound: false });
  await f.app.stop();
  // A restart re-spawns with the same env and does not probe again.
  await f.app.start();
  assert.deepEqual(f.libraryCalls, ["GET"]);
  await f.app.stop();
  await f.cleanup();
});

test("a product that reads another library, or cannot read this one, is refused without printing a path", async () => {
  const elsewhere = await appFixture({ library: () => ({ configuredLibraryPath: "/Users/someone/.cache/huggingface/hub", expectedLibrary: null, probeStatus: "available", available: true }) });
  const error = await elsewhere.app.start().catch((e) => e);
  assert.match(error.message, /^the product does not read the runner's model library: HF_HOME at spawn did not reach it$/);
  await elsewhere.app.stop(); await elsewhere.cleanup();
  const absent = await appFixture({ library: (lib) => ({ configuredLibraryPath: path.join(lib, "hub"), expectedLibrary: null, probeStatus: "unavailable", available: false }) });
  const unavailable = await absent.app.start().catch((e) => e);
  assert.equal(unavailable.message, "the runner's model library is not available to the product (unavailable)");
  await absent.app.stop(); await absent.cleanup();
});

test("the campaign and baseline receipts record which library mechanism the run used", async () => {
  const s = await loraSetup();
  const b = await baselineEnv(s);
  const Bound = class extends FakeRenderApp { async start() { this.library = { mechanism: "spawn_env_hf_home", configured_library_matches: true, available: true, probe_status: "available", identity_bound: false }; } };
  const out = await baseline(b.env, { App: Bound, clipDelta: realisticDelta(), ...atBase });
  assert.equal(out.status, "passed", out.error);
  assert.equal(out.model_library.mechanism, "spawn_env_hf_home");
  assert.equal(JSON.parse(await readFile(path.join(b.evidence, "baseline.json"), "utf8")).model_library.mechanism, "spawn_env_hf_home");
  const evidence = await mkdtemp(path.join(tmpdir(), "sw6062-evidence-"));
  const work = await mkdtemp(path.join(tmpdir(), "sw6062-work-"));
  const env = { H3RM_BACKEND: "mlx", H3RM_SCENEWORKS_SHA: SHA, H3RM_INFERENCE_SHA: PIN, H3RM_EXPECTED_RUNNER: "any", H3RM_ASSET_CONFIG: s.config, H3RM_EVIDENCE: evidence, H3RM_WORK: work, H3RM_MODEL_LIBRARY: work, H3RM_SKIP_PIN_CHECK: "1", H3RM_PHASE: "campaign", H3RM_INFERENCE_CHECKOUT: "x", H3RM_UPSTREAM_PYTHON: "x", H3RM_REQUEST: JSON.stringify({ lora: { file_key: LORA_KEY } }) };
  const Campaign = class extends FakeApp { constructor() { super({ importReply: { status: 400, value: { detail: "stop" } } }); } async start() { this.library = { mechanism: "spawn_env_hf_home" }; } };
  const receipt = await campaign(env, { App: Campaign, ...tools });
  assert.equal(receipt.model_library.mechanism, "spawn_env_hf_home");
  await Promise.all([rm(evidence, { recursive: true }), rm(work, { recursive: true }), b.cleanup(), s.cleanup()]);
});

// ── the API runs the desktop's in-process utility loops; a job nobody can claim fails fast ────
test("the API is spawned with the desktop's utility loops on and no worker identity; the GPU worker keeps its own", async () => {
  const f = await appFixture();
  await f.app.start();
  const api = f.spawned.find((s) => s.name === "api").env, worker = f.spawned.find((s) => s.name === "worker").env;
  assert.equal(api.SCENEWORKS_RUN_UTILITY_INPROCESS, "true", "lora_import / lora_download / ref_mod_import are claimed by the API's in-process utility loops");
  assert.equal(api.SCENEWORKS_TRUST_LOOPBACK, "true");
  assert.equal(api.SCENEWORKS_WORKER_ID, undefined, "the utility loops must not register under the GPU worker's id");
  assert.equal(api.SCENEWORKS_GPU_ID, undefined);
  assert.deepEqual({ only: worker.SCENEWORKS_WORKER_ONLY, child: worker.SCENEWORKS_WORKER_CHILD, id: worker.SCENEWORKS_WORKER_ID, gpu: worker.SCENEWORKS_GPU_ID, utility: worker.SCENEWORKS_RUN_UTILITY_INPROCESS }, { only: "1", child: "1", id: f.app.workerId, gpu: "0", utility: undefined });
  assert.deepEqual(f.app.utilityWorkers, ["rust-utility-worker-inprocess-0"], "start() waits for a registered utility worker");
  await f.app.stop();
  await f.cleanup();
});

/** An app whose job stays queued; the clock jumps 70 s per reading so the stall bound passes on the second poll. */
async function stalledApp({ type = "lora_import", workers }) {
  const f = await appFixture();
  let t = 0;
  f.app.now = () => (t += 70_000);
  f.app.call = async (method, route) => {
    if (route.startsWith("/api/v1/jobs/")) return { status: 200, value: { id: "job_1", type, status: "queued", message: `Waiting for an available worker. (${f.work})` } };
    if (route === "/api/v1/workers") return { status: 200, value: workers };
    return { status: 404, value: null };
  };
  return f;
}

test("a job queued past the stall bound with no worker advertising its capability fails at once, naming type, workers and message", async () => {
  const f = await stalledApp({ workers: [{ id: "sw6062-cuda-1", status: "idle", capabilities: ["candle", "video_generate"] }] });
  const started = Date.now();
  const error = await f.app.terminal("job_1", 3600).catch((e) => e);
  assert.ok(error instanceof Error);
  assert.match(error.message, /^job job_1 \(lora_import\) stayed queued for 120 s with no worker claiming it: no live worker advertises lora_import; queue message: Waiting for an available worker\. \(<path>\); workers: sw6062-cuda-1 \(idle\): candle, video_generate$/);
  assert.ok(!error.message.includes(f.work), "the queue message is path-stripped");
  assert.ok(Date.now() - started < 10_000, "fails on the stall bound, not the job timeout");
  await f.cleanup();
});

test("the stall check routes by the job's claim capability and keeps waiting while a capable worker is busy", async () => {
  const idleCapable = await stalledApp({ type: "ref_mod_batch_create", workers: [{ id: "gpu", status: "idle", capabilities: ["ref_mod_create"] }] });
  await assert.rejects(idleCapable.app.terminal("job_1", 3600), /\(ref_mod_batch_create\) stayed queued .*an idle worker advertises ref_mod_create but does not claim it/);
  await idleCapable.cleanup();
  const f = await appFixture();
  const job = { id: "job_2", type: "lora_import", status: "queued", message: "Waiting" };
  f.app.call = async () => ({ status: 200, value: [{ id: "u", status: "busy", capabilities: ["lora_import"] }, { id: "gpu", status: "idle", capabilities: ["candle"] }] });
  await f.app.assertClaimable(job);
  f.app.call = async () => ({ status: 200, value: [{ id: "u", status: "busy", capabilities: ["lora_import"] }] });
  await f.app.assertClaimable(job);
  await f.cleanup();
});

// ── submissions wait past the API's own model-file capture cap, once, and are timed ──────────
/** A local API stand-in: `routes[path]` = { delayMs, status, body }; counts every request. */
async function slowApi(routes) {
  const hits = [];
  const server = http.createServer((request, response) => {
    hits.push(`${request.method} ${request.url}`);
    const r = routes[request.url] ?? { status: 404, body: { detail: "no route" } };
    setTimeout(() => { response.writeHead(r.status ?? 200, { "content-type": "application/json" }); response.end(JSON.stringify(r.body ?? {})); }, r.delayMs ?? 0);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { url: `http://127.0.0.1:${server.address().port}`, hits, close: () => new Promise((resolve) => { server.closeAllConnections?.(); server.close(resolve); }) };
}
const apiApp = (url, over = {}) => Object.assign(new OwnedApp({ backend: "cuda", work: tmpdir(), modelLibrary: tmpdir(), env: {}, ...over }), { url });

test("job submissions get the long timeout and a recorded duration; every other request keeps the short one", async () => {
  assert.equal(SUBMIT_TIMEOUT_MS, 360_000, "above the API's 300 s SOURCE_CAPTURE_TIMEOUT");
  for (const route of ["/api/v1/video/jobs", "/api/v1/image/jobs", "/api/v1/jobs/job_1/retry", "/api/v1/jobs/job_1/duplicate"]) assert.ok(isSubmitRoute(route), route);
  for (const route of ["/api/v1/jobs/job_1", "/api/v1/video/ref-mods/compose", "/api/v1/projects/p/ref-mods/jobs", "/api/v1/loras/import"]) assert.ok(!isSubmitRoute(route), route);
  const api = await slowApi({ "/api/v1/video/jobs": { delayMs: 300, status: 201, body: { id: "job_1" } }, "/api/v1/jobs/job_1/duplicate": { delayMs: 300, status: 201, body: { id: "job_2" } }, "/api/v1/workers": { delayMs: 300, body: [] } });
  const app = apiApp(api.url, { requestTimeoutMs: 100, submitTimeoutMs: 2000 });
  assert.deepEqual(await app.must("POST", "/api/v1/video/jobs", { model: "minimax_h3_ref" }), { id: "job_1" }, "a slow submit outlasts the ordinary request timeout");
  assert.deepEqual(await app.must("POST", "/api/v1/jobs/job_1/duplicate", { payloadChanges: {} }), { id: "job_2" });
  assert.equal((await app.call("GET", "/api/v1/workers")).status, 0, "an ordinary request still times out at the short bound");
  assert.deepEqual(app.submits.map((s) => [s.route, s.status]), [["/api/v1/video/jobs", 201], ["/api/v1/jobs/:id/duplicate", 201]]);
  assert.ok(app.submits.every((s) => s.duration_ms >= 280 && s.duration_ms < 2000), JSON.stringify(app.submits));
  await api.close();
});

test("the API's own model-file verification timeout is reported as is, and a silent API fails after one attempt", async () => {
  const detail = "Model-file verification timed out. Check that the model library is reachable, then retry Generate.";
  const api = await slowApi({ "/api/v1/video/jobs": { status: 409, body: { detail, code: "portable_admission_incomplete" } }, "/api/v1/image/jobs": { delayMs: 1000, status: 201, body: {} } });
  const app = apiApp(api.url, { requestTimeoutMs: 100, submitTimeoutMs: 200 });
  const refused = await app.must("POST", "/api/v1/video/jobs", {}).catch((e) => e);
  assert.equal(refused.message, `API POST /api/v1/video/jobs: ${detail}`);
  const silent = await app.must("POST", "/api/v1/image/jobs", {}).catch((e) => e);
  assert.match(silent.message, /^API POST \/api\/v1\/image\/jobs gave no answer within 0\.2 s \(no answer within 0\.2 s\)$/);
  assert.deepEqual(api.hits, ["POST /api/v1/video/jobs", "POST /api/v1/image/jobs"], "one attempt each, no retry");
  assert.deepEqual(app.submits.map((s) => s.status), [409, 0], "a refused or silent submit is still timed");
  await api.close();
});

test("the baseline records its two submissions' durations", async () => {
  const s = await loraSetup();
  const b = await baselineEnv(s);
  const Timed = class extends FakeRenderApp {
    constructor() { super(); this.submits = []; }
    async call(method, route, body) { const r = await super.call(method, route, body); if (route === "/api/v1/video/jobs") this.submits.push({ route, status: r.status, duration_ms: 1234 }); return r; }
  };
  const out = await baseline(b.env, { App: Timed, clipDelta: realisticDelta(), ...atBase });
  assert.equal(out.status, "passed", out.error);
  assert.deepEqual(out.submits, [{ route: "/api/v1/video/jobs", status: 201, duration_ms: 1234 }, { route: "/api/v1/video/jobs", status: 201, duration_ms: 1234 }]);
  assert.deepEqual(JSON.parse(await readFile(path.join(b.evidence, "baseline.json"), "utf8")).submits.length, 2);
  await Promise.all([b.cleanup(), s.cleanup()]);
});

// ── one place records case errors (paths stripped); dependents of a failed case are blocked ──
test("an fs error with a private path inside a case reaches the evidence as <path>, the gate holds, and dependents are blocked", async () => {
  const s = await loraSetup();
  const evidence = await mkdtemp(path.join(tmpdir(), "sw6062-evidence-"));
  const work = await mkdtemp(path.join(tmpdir(), "sw6062-work-"));
  const project = await mkdtemp(path.join(tmpdir(), "sw6062-proj-"));
  const missing = path.join(s.root, s.manifest.persons[REAL_KEYS[0]].creation[0].file);
  const env = { H3RM_BACKEND: "mlx", H3RM_SCENEWORKS_SHA: SHA, H3RM_INFERENCE_SHA: PIN, H3RM_EXPECTED_RUNNER: "any", H3RM_ASSET_CONFIG: s.config, H3RM_EVIDENCE: evidence, H3RM_WORK: work, H3RM_MODEL_LIBRARY: work, H3RM_SKIP_PIN_CHECK: "1", H3RM_PHASE: "campaign", H3RM_INFERENCE_CHECKOUT: "x", H3RM_UPSTREAM_PYTHON: "x", H3RM_REQUEST: "{}" };
  const Vanishing = class extends FakeApp {
    // The image disappears after preflight verified it: setup's upload throws Node's raw ENOENT,
    // whose message carries the full private path (asset root + person-key folder).
    async start() { await rm(missing); }
    async call(method, route, body) {
      if (method === "POST" && route === "/api/v1/projects") return { status: 201, value: { id: "p1", path: project } };
      return super.call(method, route, body);
    }
  };
  const receipt = await campaign(env, { App: Vanishing, ...tools });
  const setup = receipt.cases.find((c) => c.id === "at1.setup");
  assert.equal(setup.status, "failed");
  assert.match(setup.error, /^ENOENT: no such file or directory, open '<path>'$/);
  assert.ok(!(await readdir(evidence)).includes(EVIDENCE_REFUSED), "the privacy gate does not trip");
  const text = await readFile(path.join(evidence, "receipt.json"), "utf8");
  for (const secret of [s.root, ...REAL_KEYS, "IMG_0"]) assert.ok(!text.includes(secret), "no private value in the receipt");
  const blocked = receipt.cases.filter((c) => c.status === "blocked");
  assert.ok(blocked.length > 40, `the cases that need setup are blocked, not crashed (${blocked.length})`);
  assert.ok(blocked.every((c) => c.blocked_by.includes("at1.setup") && c.error.startsWith("blocked by ")), "each names its dependency");
  assert.ok(!receipt.cases.some((c) => /TypeError|Cannot read properties|is not iterable/.test(c.error ?? "")), "no cascading TypeError");
  assert.equal(receipt.verdict.status, "failed");
  assert.ok(receipt.verdict.failed.some((f) => f.startsWith("at2.reimport: blocked (blocked by at1.setup, at2.export, at2.upstream-resave)")));
  await Promise.all([rm(evidence, { recursive: true }), rm(work, { recursive: true }), rm(project, { recursive: true }), s.cleanup()]);
});

test("case dependencies: captures, refmod lists, comparisons and the exchange chain; the batch lists distinct datasets", async () => {
  const { manifest, root } = await assetRoot();
  const plan = buildCasePlan("mlx", parseSelection(manifest), options());
  const ids = new Set(plan.cases.map((c) => c.id));
  const deps = (id) => caseDependencies(plan.cases.find((c) => c.id === id), ids);
  assert.deepEqual(deps("at1.setup"), []);
  assert.deepEqual(deps("at2.upstream-resave"), ["at1.setup", "at2.export"]);
  assert.deepEqual(deps("at2.reimport"), ["at1.setup", "at2.export", "at2.upstream-resave"]);
  assert.deepEqual(deps("at3.curves.presets"), ["at1.mixed.refined", "at1.setup"]);
  assert.deepEqual(deps("at3.settings.preset-and-replay"), ["at1.setup", "at3.control.retention"]);
  assert.deepEqual(deps("at3.determinism.repeat"), ["at1.identity.subject_a", "at1.setup", "at3.base.text-only", "at3.base.text-refmod"]);
  const batch = plan.cases.find((c) => c.id === "at4.batch-recovery").request.items.map((i) => i.datasetId.$cap);
  assert.equal(new Set(batch).size, batch.length, `each dataset once: ${batch}`);
  assert.deepEqual(batch, ["dataset.subject_a", "dataset.subject_b", "dataset.subject_a_alt"]);
  await rm(root, { recursive: true });
});

// ── a wait for one job state stops when the job ends in another ───────────────────────────────
/** An OwnedApp whose API answers from `routes(method, route)`; the real waitFor and job waits run. */
function scriptedApp(routes) {
  const app = new OwnedApp({ backend: "cuda", work: tmpdir(), modelLibrary: tmpdir(), env: {} });
  app.call = async (method, route, body) => routes(method, route, body) ?? { status: 404, value: { detail: `no route ${method} ${route}` } };
  return app;
}

test("cancel-before-publication fails at once when the creation job ends before it runs", async () => {
  const { manifest, root } = await assetRoot();
  const project = await mkdtemp(path.join(tmpdir(), "sw6062-proj-"));
  const plan = buildCasePlan("cuda", parseSelection(manifest), options({}, "cuda"));
  const cs = plan.cases.find((c) => c.id === "at4.cancel-before-publication");
  let cancels = 0;
  const app = scriptedApp((method, route) => {
    if (route.startsWith("/api/v1/ref-mods?")) return { status: 200, value: { refMods: [] } };
    if (method === "POST" && route === "/api/v1/projects/p1/ref-mods/jobs") return { status: 201, value: { id: "job_c" } };
    if (route === "/api/v1/jobs/job_c") return { status: 200, value: { id: "job_c", type: "ref_mod_create", status: "failed", error: `portable model binding: training plan has no target (${project}${path.sep}refmods)` } };
    if (route.endsWith("/cancel")) { cancels += 1; return { status: 200, value: {} }; }
  });
  const captures = { project: { id: "p1", path: project }, env: { requestedGpu: "0" }, dataset: { subject_a: "ds_a", subject_b: "ds_b" } };
  const started = Date.now();
  const error = await runCase(cs, { app, captures, inputs: { options: options({}, "cuda"), selection: parseSelection(manifest), backend: "cuda" }, work: project, env: {}, receipt: { cases: [] }, plan }).catch((e) => e);
  assert.equal(error.message, "creation start: job job_c reached failed instead: portable model binding: training plan has no target (<path>)");
  assert.ok(Date.now() - started < 1000, "no 1800 s wait on a finished job");
  assert.equal(cancels, 0, "nothing to cancel");
  await Promise.all([rm(project, { recursive: true }), rm(root, { recursive: true })]);
});

test("every job-state wait stops on a different terminal state; the wanted state still returns", async () => {
  for (const [status, wanted] of [["completed", "running"], ["canceled", "running"], ["interrupted", "running"]]) {
    const app = scriptedApp((method, route) => route === "/api/v1/jobs/j" ? { status: 200, value: { id: "j", status, message: "worker stopped" } } : undefined);
    const error = await app.waitForJobState("j", (job) => job.status === wanted, 1800, "creation start").catch((e) => e);
    assert.equal(error.message, `creation start: job j reached ${status} instead: worker stopped`);
  }
  let polls = 0;
  const app = scriptedApp((method, route) => route === "/api/v1/jobs/j" ? { status: 200, value: { id: "j", status: ++polls < 2 ? "queued" : "running" } } : undefined);
  assert.equal((await app.waitForJobState("j", (job) => job.status === "running", 60, "creation start")).status, "running");
  // The batch's kill window: a batch that ends before one item succeeds (or after all do) stops the wait.
  const { manifest, root } = await assetRoot();
  const project = await mkdtemp(path.join(tmpdir(), "sw6062-proj-"));
  const plan = buildCasePlan("cuda", parseSelection(manifest), options({}, "cuda"));
  const batchApp = scriptedApp((method, route) => {
    if (route.startsWith("/api/v1/ref-mods?")) return { status: 200, value: { refMods: [] } };
    if (method === "POST" && route === "/api/v1/projects/p1/ref-mods/batch/jobs") return { status: 201, value: { id: "job_b" } };
    if (route.startsWith("/api/v1/jobs/job_b/result-items")) return { status: 200, value: { items: [{ index: 0, status: "failed" }, { index: 1, status: "failed" }, { index: 2, status: "failed" }] } };
    if (route === "/api/v1/jobs/job_b") return { status: 200, value: { id: "job_b", status: "failed", error: "every item failed" } };
  });
  const captures = { project: { id: "p1", path: project }, env: { requestedGpu: "0" }, dataset: { subject_a: "a", subject_b: "b", subject_a_alt: "c" } };
  const started = Date.now();
  const batchError = await runCase(plan.cases.find((c) => c.id === "at4.batch-recovery"), { app: batchApp, captures, inputs: { options: options({}, "cuda") }, work: project, env: {}, receipt: { cases: [] }, plan }).catch((e) => e);
  assert.equal(batchError.message, "first batch item: job job_b reached failed instead: every item failed");
  assert.ok(Date.now() - started < 1000, "no 4 h wait on a finished batch");
  await Promise.all([rm(project, { recursive: true }), rm(root, { recursive: true })]);
});

// ── creation captures, read back exactly as the API registers a created RefMod ───────────────
/**
 * The API's real shapes for a completed `ref_mod_create`: the job result
 * (crates/sceneworks-worker/src/refmod_jobs.rs `ref_mod_completion_result`) and the catalog entry
 * (apps/rust-api/src/refmods.rs, `origin: "created"`, plus `installState` from the catalog read).
 */
function createdRefModApi({ latentT = 1, entryOverrides = {} } = {}) {
  const created = new Map();
  let n = 0;
  return (method, route, body) => {
    if (method === "POST" && route === "/api/v1/projects/p1/ref-mods/preview") return { status: 200, value: { plan: { latentShape: [24, latentT, 32, 32], estimatedTokens: 256 * latentT }, exact: true } };
    if (method === "POST" && route === "/api/v1/projects/p1/ref-mods/jobs") {
      const id = `rm_${++n}`, sha = String(n).repeat(64).slice(0, 64);
      created.set(id, { sha, recipe: body.recipe });
      return { status: 201, value: { id: `job_${id}`, type: "ref_mod_create", status: "queued", payload: { refModId: id } } };
    }
    const job = route.match(/^\/api\/v1\/jobs\/job_(rm_\d+)$/);
    if (job) {
      const { sha } = created.get(job[1]);
      return { status: 200, value: { id: `job_${job[1]}`, type: "ref_mod_create", status: "completed", workerId: "sw6062-cuda-1", backend: "candle", payload: { refModId: job[1] },
        result: { refModId: job[1], artifactSha256: sha, artifactBytes: 4096, kind: latentT > 1 ? "video" : "image", latentT, latentH: 32, latentW: 32, tokenCount: 256 * latentT, extraction: { latentShape: [24, latentT, 32, 32], tokens: 256 * latentT, sources: 3, stackedFrames: latentT, keptFrames: latentT } } } };
    }
    const entry = route.match(/^\/api\/v1\/ref-mods\/(rm_\d+)\?projectId=p1$/);
    if (entry) {
      const { sha, recipe } = created.get(entry[1]);
      return { status: 200, value: { id: entry[1], name: recipe.name, mode: recipe.mode ?? "encode", recipe: { ...recipe, mode: recipe.mode ?? "encode" }, kind: latentT > 1 ? "video" : "image",
        latent: { t: latentT, h: 32, w: 32 }, tokenCount: 256 * latentT, extraction: { latentShape: [24, latentT, 32, 32], tokens: 256 * latentT }, artifactSha256: sha, artifactBytes: 4096, origin: "created", installState: "installed", ...entryOverrides } };
    }
  };
}

test("a created RefMod's captures resolve for its dependents (dotted case ids), including the per-frame curve length", async () => {
  const { manifest, root } = await assetRoot();
  const selection = parseSelection(manifest);
  const plan = buildCasePlan("cuda", selection, options({}, "cuda"));
  const captures = { project: { id: "p1", path: root }, env: { requestedGpu: "0" }, dataset: { subject_a: "ds_a", subject_b: "ds_b" }, asset: { subject_a: { creation: ["a0", "a1"], heldOut: ["h0", "h1"] }, media: { video: "v", gif: "g", mask_image: "m1", mask_video: "m2", mask_gif: "m3" } }, curve: {}, renders: {}, scores: {} };
  const ctx = (app) => ({ app, captures, inputs: { options: options({}, "cuda"), selection, backend: "cuda" }, work: root, env: {}, receipt: { cases: [] }, plan });
  const out = await runCase(plan.cases.find((c) => c.id === "at1.identity.subject_a"), ctx(scriptedApp(createdRefModApi())));
  assert.deepEqual({ refModId: out.refModId, latent: out.latent, tokens: out.tokens, latent_shape: out.latent_shape }, { refModId: "rm_1", latent: { t: 1, h: 32, w: 32 }, tokens: 256, latent_shape: [24, 1, 32, 32] });
  const render = resolveCaptures(plan.cases.find((c) => c.id === "at1.render.identity").request, captures);
  assert.equal(render.refModIds[0].id, "rm_1", "the render resolves at1.identity.subject_a.refModId");
  await runCase(plan.cases.find((c) => c.id === "at1.mixed.refined"), ctx(scriptedApp(createdRefModApi({ latentT: 16 }))));
  assert.equal(captures["at1.mixed.refined"].latent.t, 16);
  // The per-frame render computes its curve from latent.t, then stops at the (unrouted) submit.
  const perFrame = await runCase(plan.cases.find((c) => c.id === "at3.control.frame-curve-per-frame"), ctx(scriptedApp(() => undefined))).catch((e) => e);
  assert.ok(perFrame instanceof Error && !/multi-frame latent shape/.test(perFrame.message), perFrame.message);
  assert.equal(captures.curve.perFrame.values.length, 16, "one value per RefMod latent frame");
  await rm(root, { recursive: true });
});

test("a creation whose entry lacks the captures dependents need fails, naming them; an unrecorded capture names its producer", async () => {
  const { manifest, root } = await assetRoot();
  const selection = parseSelection(manifest);
  const plan = buildCasePlan("cuda", selection, options({}, "cuda"));
  const captures = { project: { id: "p1", path: root }, env: { requestedGpu: "0" }, dataset: { subject_a: "ds_a" } };
  const error = await runCase(plan.cases.find((c) => c.id === "at1.identity.subject_a"), { app: scriptedApp(createdRefModApi({ entryOverrides: { latent: null, tokenCount: null } })), captures, inputs: { options: options({}, "cuda"), selection }, work: root, env: {}, receipt: { cases: [] }, plan }).catch((e) => e);
  assert.match(error.message, /at1\.identity\.subject_a: rm_1 completed but its catalog entry lacks the captures later cases need: latent\.t, latent\.h, latent\.w, tokens/);
  assert.equal(captures["at1.identity.subject_a"], undefined, "nothing recorded for dependents to read");
  const ids = new Set(plan.cases.map((c) => c.id));
  const miss = (() => { try { resolveCaptures({ $cap: "at1.identity.subject_a.refModId" }, captures); } catch (e) { return e; } })();
  assert.equal(miss.capture, "at1.identity.subject_a.refModId");
  assert.equal(captureProducer(miss.capture, ids), "at1.identity.subject_a");
  assert.equal(captureProducer("dataset.subject_a_alt", ids), "at1.setup");
  assert.equal(lookupCapture({ "at1.mixed.refined": { refModId: "x" }, "at1.mixed": { refined: "wrong" } }, "at1.mixed.refined.refModId"), "x", "the longest key wins");
  await rm(root, { recursive: true });
});

test("the upstream re-save shim registers core.py before executing it; the bare harness load fails without it", { skip: spawnSync("python3", ["--version"]).status !== 0 && "python3 unavailable" }, async () => {
  const dir = await mkdtemp(path.join(tmpdir(), "sw6062-shim-"));
  const core = "from __future__ import annotations\nfrom dataclasses import dataclass\n@dataclass\nclass H3RefMod:\n    name: str\n";
  await mkdir(path.join(dir, "work", "upstream"), { recursive: true });
  await writeFile(path.join(dir, "work", "upstream", "core.py"), core);
  const harness = [
    "import hashlib, importlib.util, json, sys", "from pathlib import Path",
    `UPSTREAM_CORE_SHA256 = '${sha256(Buffer.from(core))}'`,
    "class ExchangeError(Exception): pass",
    "def sha256_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()",
    "def load_upstream_core(work):",
    "    spec = importlib.util.spec_from_file_location('h3refmod_upstream_core', work / 'upstream' / 'core.py')",
    "    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m",
    "def main(argv):",
    "    work = Path(argv[argv.index('--work') + 1]); core = load_upstream_core(work)",
    "    (work / 'upstream_resave.json').write_text(json.dumps({'status': 'passed', 'name': core.H3RefMod('x').name})); return 0",
    "if __name__ == '__main__': sys.exit(main(sys.argv[1:]))",
  ].join("\n");
  await writeFile(path.join(dir, "harness.py"), harness);
  const bare = spawnSync("python3", ["-I", path.join(dir, "harness.py"), "upstream-resave", "--work", path.join(dir, "work")], { encoding: "utf8" });
  assert.notEqual(bare.status, 0, "the harness as published fails on core.py's dataclasses");
  assert.match(bare.stderr, /NoneType/);
  const shimmed = spawnSync("python3", ["-I", "-c", UPSTREAM_HARNESS_SHIM, path.join(dir, "harness.py"), "upstream-resave", "--work", path.join(dir, "work")], { encoding: "utf8" });
  assert.equal(shimmed.status, 0, shimmed.stderr);
  assert.deepEqual(JSON.parse(await readFile(path.join(dir, "work", "upstream_resave.json"), "utf8")), { status: "passed", name: "x" });
  await rm(dir, { recursive: true });
});

// ── continuation geometry, and the re-import's documented naming rule ─────────────────────────
test("the continuation renders at the H3-admitted canvas and extends a clip made at that size; no other request changes", async () => {
  assert.deepEqual(h3AdmittedSize({ width: 768, height: 432 }), { width: 768, height: 416 });
  assert.deepEqual(h3AdmittedSize({ width: 1024, height: 576 }), { width: 1024, height: 576 });
  const { manifest, root } = await assetRoot();
  const opts = options({ lora: { file_key: LORA_KEY } });
  const plan = buildCasePlan("mlx", parseSelection(manifest), opts);
  const continuation = plan.cases.find((c) => c.id === "at3.base.continuation-trim-refmod").request;
  assert.deepEqual({ width: continuation.width, height: continuation.height, clip: continuation.sourceClipAssetId.$cap }, { width: 768, height: 416, clip: "asset.media.continuation" });
  for (const c of plan.cases.filter((x) => x.kind === "render" && x.request && x.id !== "at3.base.continuation-trim-refmod")) assert.deepEqual([c.request.width, c.request.height], [768, 432], `${c.id} keeps the default render`);
  assert.deepEqual(plan.cases.find((c) => c.id === PREEXISTING_CASE_ID).request, preexistingRefLoraRequest(opts, "subject_a"), "AT4's pinned request is untouched");
  const calls = [];
  const media = await makeSyntheticMedia(root, async (cmd, args) => { calls.push(args.join(" ")); }, { continuation: h3AdmittedSize(opts.render) });
  assert.ok(media.continuation.endsWith("continuation.mp4"));
  assert.ok(calls.some((a) => a.includes("testsrc2=size=768x416:rate=24") && a.endsWith("continuation.mp4")), "the continued clip is made at the admitted canvas");
  await rm(root, { recursive: true });
});

test("the re-import accepts only the product's uniqueness form of the name; every other key must match exactly", async () => {
  assert.equal(uniqueNameForm("sw6062 identity subject_a", "sw6062 identity subject_a"), "same");
  assert.equal(uniqueNameForm("sw6062 identity subject_a (2)", "sw6062 identity subject_a"), "suffix 2");
  assert.equal(uniqueNameForm("sw6062 identity subject_a (1)", "sw6062 identity subject_a"), null, "the rule starts at (2)");
  assert.equal(uniqueNameForm("renamed", "sw6062 identity subject_a"), null);
  const long = "y".repeat(120);
  assert.equal(uniqueNameForm(`${"y".repeat(116)} (2)`, long), "suffix 2", "the stem is cut to keep 120 characters");
  assert.equal(uniqueNameForm(`${long} (2)`, long), null);

  const work = await mkdtemp(path.join(tmpdir(), "sw6062-reimport-"));
  const dir = path.join(work, "exchange");
  await mkdir(path.join(dir, "upstream_resaved"), { recursive: true });
  await mkdir(path.join(dir, "sceneworks_export"), { recursive: true });
  const meta = { name: "sw6062 identity subject_a", kind: "image", latent_h: 4, latent_w: 4, latent_t: 1, mode: "encode", tags: [], description: "", concept_type: "identity", _format_version: 5 };
  const original = safetensorsBytes({ meta });
  await writeFile(path.join(dir, "sceneworks_export", "app_at1_identity_subject_a_strip.safetensors"), original);
  await writeFile(path.join(dir, "upstream_resaved", "app_at1_identity_subject_a_keep.safetensors"), original);
  const plan = buildCasePlan("mlx", { subjects: ["subject_a", "subject_b"], persons: {} }, options());
  const reimport = plan.cases.find((c) => c.id === "at2.reimport");
  const run = async (backMeta) => {
    const app = scriptedApp((method, route) => method === "POST" && route === "/api/v1/ref-mods/import" ? { status: 200, value: { imported: [{ id: "rm_9", name: backMeta.name }] } } : undefined);
    app.bytes = async () => safetensorsBytes({ meta: backMeta });
    const captures = { project: { id: "p1", path: work }, exports: [{ stem: "app_at1_identity_subject_a_keep" }] };
    return runCase(reimport, { app, captures, inputs: { options: options() }, work, env: {}, receipt: { cases: [] }, plan });
  };
  const ok = await run({ ...meta, name: "sw6062 identity subject_a (2)" });
  assert.deepEqual(ok.rows[0].name, { original: "sw6062 identity subject_a", reimported: "sw6062 identity subject_a (2)", rule: "suffix 2" });
  await assert.rejects(run({ ...meta, name: "something else" }), /re-imported name "something else" is neither "sw6062 identity subject_a" nor its uniqueness form/);
  await assert.rejects(run({ ...meta, name: "sw6062 identity subject_a (2)", mode: "training" }), /metadata changed across the round trip: mode/);
  await rm(work, { recursive: true });
});

test("a trimmed continuation is scored on frames it really holds, and its trimmed length is checked", async () => {
  const { manifest } = await assetRoot();
  const plan = buildCasePlan("cuda", parseSelection(manifest), options({ lora: { file_key: LORA_KEY } }));
  const cs = plan.cases.find((c) => c.id === "at3.base.continuation-trim-refmod");
  const requested = h3FrameCount(cs.request);
  assert.deepEqual([124 / 24, 5, 125 / 24, 158 / 24].map((duration) => h3FrameCount({ duration, fps: 24 })), [124, 124, 141, 158]);
  assert.equal(cs.expectFrames, requested - cs.request.advanced.motionAnchorFrames);
  assert.deepEqual(scoredFrames(124), [["first", 0], ["middle", 62], ["last", 123]], "an untrimmed clip keeps its sampled frames");
  assert.ok(scoredFrames(cs.expectFrames).every(([, n]) => n < cs.expectFrames));
  assert.equal(await clipFrames("/run/a.mp4", async () => ({ stdout: "102\n" })), 102);
  const error = await clipFrames("/private/run/a.mp4", async () => { throw Object.assign(new Error("Command failed: ffprobe /private/run/a.mp4"), { code: 1 }); }).catch((e) => e);
  assert.match(error.message, /a\.mp4/);
  assert.doesNotMatch(error.message, /private/);
});

test("a saved preset is compared without the file pins the API drops on save", () => {
  const job = { refModIds: [{ id: "refmod_a", strength: 1, options: { retention: 0.5 }, artifactSha256: "a".repeat(64) }], refModComposition: { retention: 0.4 } };
  assert.deepEqual(presetRefModSettings(job), { refModIds: [{ id: "refmod_a", strength: 1, options: { retention: 0.5 } }], refModComposition: { retention: 0.4 } });
  assert.ok(job.refModIds[0].artifactSha256, "the job's own pin is untouched, so the submitted preset is still compared with it");
});

test("preset-and-replay runs to the end against the API's contracts: pins dropped on save, payloadChanges required", async () => {
  const { manifest } = await assetRoot();
  const project = await mkdtemp(path.join(tmpdir(), "sw6062-proj-"));
  await writeFile(path.join(project, "clip.mp4"), "clip");
  const plan = buildCasePlan("cuda", parseSelection(manifest), options({}, "cuda"));
  const cs = plan.cases.find((c) => c.id === "at3.settings.preset-and-replay");
  const pin = { artifactSha256: "a".repeat(64) };
  const payload = { model: "minimax_h3", mode: "text_to_video", prompt: "p", refModIds: [{ id: "rm_1", strength: 1, ...pin }], refModComposition: { retention: 0.4 } };
  const jobs = new Map();
  let preset = null, replayPayload = payload;
  const finish = (id, body) => { jobs.set(id, { id, status: "completed", payload: body, result: { assetIds: ["out"] } }); return { status: 201, value: { id } }; };
  const app = scriptedApp((method, route, body) => {
    if (route.startsWith("/api/v1/recipe-presets")) {
      if (method === "GET") return { status: 200, value: [preset] };
      preset = { ...body, id: "preset_1", defaults: { ...body.defaults, refModIds: body.defaults.refModIds.map(({ artifactSha256: _pin, ...entry }) => entry) } };
      return { status: 201, value: preset };
    }
    if (route === "/api/v1/video/ref-mods/compose") return { status: 200, value: {} };
    if (route === "/api/v1/video/jobs") return finish("job_preset", { ...body, refModIds: body.refModIds.map((entry) => ({ ...entry, ...pin })) });
    if (route === "/api/v1/jobs/job_1/duplicate") return body?.payloadChanges ? finish("job_replay", replayPayload) : { status: 422, value: { detail: "missing field `payloadChanges`" } };
    if (route.startsWith("/api/v1/jobs/")) return { status: 200, value: jobs.get(route.split("/").at(-1)) };
    if (route === "/api/v1/projects/p1/assets") return { status: 200, value: [{ id: "out", file: { path: "clip.mp4" } }] };
  });
  const captures = { project: { id: "p1", path: project }, env: { requestedGpu: "0" }, renders: { [cs.of]: { file: path.join(project, "clip.mp4") } }, "at1.identity.subject_a": { refModId: "rm_1" } };
  const ctx = { app, captures, inputs: { options: options({}, "cuda"), selection: parseSelection(manifest), backend: "cuda" }, work: project, env: {}, plan, clipDeltaImpl: async () => 0, receipt: { cases: [{ id: cs.of, status: "passed", job_id: "job_1", final_settings: payload }] } };
  const out = await runCase(cs, ctx);
  assert.deepEqual([out.preset_job_id, out.replay_job_id, out.settings_identical, out.mean_abs_delta], ["job_preset", "job_replay", true, { preset: 0, replay: 0 }]);
  replayPayload = { ...payload, refModIds: [{ ...payload.refModIds[0], artifactSha256: "b".repeat(64) }] };
  await assert.rejects(runCase(cs, ctx), /replay: resolved RefMod settings/);
});

test("the ComfyUI extraction reads the file extract_mod.py writes under its output directory", async () => {
  const { manifest, root } = await assetRoot();
  const work = await mkdtemp(path.join(tmpdir(), "sw6062-comfy-"));
  const selection = parseSelection(manifest), opts = options({}, "cuda");
  const cs = buildComfyPlan("cuda", selection, opts).cases.find((c) => c.id === "comfy.extract.identity");
  const bytes = safetensorsBytes({ meta: { name: "x" } });
  await mkdir(path.join(work, "exchange", "sceneworks_export"), { recursive: true });
  await writeFile(path.join(work, "exchange", "sceneworks_export", "app_at2_numeric_identity_strip.safetensors"), bytes);
  let env = null, argv = null;
  const spawnImpl = (python, args, o) => {
    env = o.env; argv = args;
    const flag = (name) => args[args.indexOf(name) + 1];
    writeFileSync(path.join(flag("--output"), `${flag("--name")}.safetensors`), bytes); // as extract_mod.py main() saves it
    return { status: 0, stdout: "", stderr: "" };
  };
  const ctx = { app: scriptedApp(() => undefined), captures: { project: { id: "p1", path: work }, media: { video: "clip.mp4" } }, inputs: { options: opts, selection, assetRoot: root, backend: "cuda", request: { comfy: { python: "py", node_dir: "node", vae: "vae" } } }, work, env: {}, receipt: { cases: [] }, plan: {}, spawnImpl };
  const out = await runCase(cs, ctx);
  assert.equal(out.distance.peakRelative, 0);
  assert.deepEqual([argv[argv.indexOf("--max-frames") + 1], argv[argv.indexOf("--max-edge") + 1]], ["240", "16384"], "the app's load-time caps");
  assert.equal(env.CUDA_VISIBLE_DEVICES, opts.cudaUuid, "the extractor uses the campaign's card");
});

test("the ComfyUI render queues the reference workflow with RefMod names, an H3 canvas and no placeholder left", async () => {
  const { manifest } = await assetRoot();
  const work = await mkdtemp(path.join(tmpdir(), "sw6062-comfy-"));
  const selection = parseSelection(manifest), opts = options({}, "cuda");
  const cs = buildComfyPlan("cuda", selection, opts).cases.find((c) => c.id === "comfy.at3.two-character");
  const exported = path.join(work, "exchange", "sceneworks_export"), refmodsDir = path.join(work, "refmods");
  await mkdir(exported, { recursive: true });
  for (const name of cs.refmodFiles) await writeFile(path.join(exported, name), name);
  let prompt = null;
  const server = http.createServer((req, res) => {
    let raw = ""; req.on("data", (d) => { raw += d; }); req.on("end", () => { prompt = JSON.parse(raw).prompt; res.end(JSON.stringify({ error: { type: "prompt_outputs_failed_validation", message: "installed: private_name" }, node_errors: { 30: { class_type: "MiniMaxH3RefModsLoader", errors: [{ type: "value_not_in_list", details: "private_name", extra_info: { input_name: "mod_1" } }] } } })); });
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const captures = { project: { id: "p1", path: work }, env: { requestedGpu: "1" }, "at1.identity.subject_a": { refModId: "a" }, "at1.identity.subject_b": { refModId: "b" } };
  const ctx = { app: scriptedApp(() => undefined), captures, inputs: { options: opts, selection, backend: "cuda", request: { comfy: { url: `http://127.0.0.1:${server.address().port}`, refmods_dir: refmodsDir } } }, work, env: {}, receipt: { cases: [] }, campaignReceipt: { cases: [] }, plan: {} };
  const refused = await runCase(cs, ctx).catch((e) => e);
  assert.equal(refused.message, "ComfyUI refused the workflow: prompt_outputs_failed_validation; 30 MiniMaxH3RefModsLoader: value_not_in_list mod_1", "and names nothing installed");
  server.closeAllConnections?.(); server.close();
  const node = (type) => Object.values(prompt).find((n) => n.class_type === type).inputs;
  const loader = node("MiniMaxH3RefModsLoader"), names = cs.refmodFiles.map((f) => `${f.replace(/\.safetensors$/, "")}_${sha256(Buffer.from(f)).slice(0, 12)}`);
  assert.deepEqual([loader.mod_1, loader.mod_2, loader.mod_3, loader.mod_8], [...names, "(none)", "(none)"]);
  assert.deepEqual((await readdir(refmodsDir)).sort(), names.map((n) => `${n}.safetensors`).sort(), "the loader lists them by file name, and a name carries the digest the node caches by");
  const image = node("MiniMaxH3ImageToVideo");
  assert.deepEqual([image.width, image.height, image.length].map(Number), [768, 416, 124]);
  assert.equal(Number(node("BasicScheduler").steps), opts.render.steps);
  assert.equal(node("KSamplerSelect").sampler_name, "euler", "the engine's own solver (h3_video_euler_v1)");
});

test("the reference comparison needs the RefMod at work in both renders and judges leakage on the half-frame regions", () => {
  const t = DEFAULT_THRESHOLDS;
  const seen = (mean, detected = 3) => ({ a: { mean, frames: { first: { detected: detected > 0 }, middle: { detected: detected > 1 }, last: { detected: detected > 2 } } } });
  const one = { score: ["a"] }, base = seen(0);
  const identity = (ours, theirs) => comfyVerdict(one, ours, theirs, base, t).passed;
  assert.equal(identity(seen(0.7), seen(0.75)), true);
  assert.equal(identity(seen(0.9), seen(0.4)), true, "retaining more than the reference passes");
  assert.equal(identity(seen(0.4), seen(0.75)), false, "retaining much less fails");
  assert.equal(identity(seen(0.01), seen(0.02)), false, "two renders that ignore the RefMod agree but prove nothing");
  assert.equal(identity(seen(0.7), seen(0.75, 1)), false, "one detected frame is not a reference");
  const two = { score: ["a", "b"], regions: true };
  const halves = (la, lb, ra, rb) => ({ a: { mean: 0 }, b: { mean: 0 }, regions: { left: { a: la, b: lb }, right: { a: ra, b: rb } } });
  const leakage = (ours, theirs) => comfyVerdict(two, ours, theirs, null, t).passed;
  assert.equal(leakage(halves(0.5, 0, 0, 0.3), halves(0.5, 0, 0, 0.4)), true);
  assert.equal(leakage(halves(0.5, 0, 0.4, 0.3), halves(0.5, 0, 0, 0.4)), false, "the right half leaks more than the reference");
  assert.equal(leakage(halves(0.5, 0, 0, null), halves(0.5, 0, 0, 0.4)), false);
  assert.equal(leakage(halves(0.5, 0, 0, 0.3), halves(null, 0, 0, 0.4)), false, "an unscored reference half is not a comparison");
});

test("the ComfyUI lane refuses a campaign directory it cannot be compared with", () => {
  const now = { backend: "cuda", selectionSha256: "s", inferenceSha: "i", options: { render: { steps: 30 } } };
  const receipt = (over = {}) => ({ status: "passed", identity: { backend: "cuda", inference_sha: "i" }, preflight: { selection: { manifest_sha256: "s" }, options: { render: { steps: 30 } } }, ...over });
  assertSameCampaign(receipt(), now);
  for (const over of [{ status: "failed" }, { identity: { backend: "mlx", inference_sha: "i" } }, { identity: { backend: "cuda", inference_sha: "old" } }, { preflight: { selection: { manifest_sha256: "x" }, options: { render: { steps: 30 } } } }, { preflight: { selection: { manifest_sha256: "s" }, options: { render: { steps: 4 } } } }]) assert.throws(() => assertSameCampaign(receipt(over), now));
});

test("the creation scope runs RefMod extraction only and cannot stand in for a full campaign", async () => {
  const { manifest, root } = await assetRoot();
  await rm(root, { recursive: true, force: true });
  const selection = parseSelection(manifest), opts = options({ scope: "creation" }, "cuda");
  const campaignPlan = applyScope(buildCasePlan("cuda", selection, opts));
  const running = campaignPlan.cases.filter((c) => c.required !== false);
  assert.ok(running.every((c) => ["setup", "create", "exchange"].includes(c.kind)), running.map((c) => c.id).join());
  // Every extraction the ComfyUI lane compares is created and exported; its dependencies run too.
  const extract = applyScope(buildComfyPlan("cuda", selection, opts)).cases.filter((c) => c.required !== false);
  assert.deepEqual([...new Set(extract.map((c) => c.kind))], ["comfy-extract"]);
  const ids = new Set(campaignPlan.cases.map((c) => c.id)), kept = new Set(running.map((c) => c.id));
  for (const id of [...extract.map((c) => c.of), "at2.export", ...running.flatMap((c) => caseDependencies(c, ids))]) assert.ok(kept.has(id), id);
  assert.ok(campaignPlan.cases.filter((c) => !kept.has(c.id)).every((c) => c.gate && c.skipReason));
  // The default keeps the whole plan.
  const full = buildCasePlan("cuda", selection, options({}, "cuda"));
  assert.equal(applyScope(full), full);
  assert.throws(() => options({ scope: "some" }, "cuda"), /request\.scope/);
  const receipt = { status: "passed", identity: { backend: "cuda", inference_sha: "i" }, preflight: { selection: { manifest_sha256: "s" }, options: { scope: "creation", render: opts.render } } };
  const now = { backend: "cuda", selectionSha256: "s", inferenceSha: "i" };
  assertSameCampaign(receipt, { ...now, options: opts });
  assert.throws(() => assertSameCampaign(receipt, { ...now, options: full.options }), /another scope/);
});

test("the cases scope runs the named cases and their dependencies, and nothing else", async () => {
  const { manifest, root } = await assetRoot();
  await rm(root, { recursive: true, force: true });
  const selection = parseSelection(manifest), named = ["at3.reference.turbo-refmod", "at4.sequential.without", PREEXISTING_CASE_ID];
  const plan = applyScope(buildCasePlan("mlx", selection, options({ scope: "cases", cases: named })));
  assert.deepEqual(plan.cases.filter((c) => c.required !== false).map((c) => c.id),
    ["at1.setup", "at1.identity.subject_a", "at3.base.text-only", "at3.reference.text-only", "at3.reference.turbo-refmod", "at4.sequential.with", "at4.sequential.without", PREEXISTING_CASE_ID]);
  assert.ok(plan.cases.filter((c) => c.required === false).every((c) => c.gate && c.skipReason));
  assert.throws(() => applyScope(buildCasePlan("mlx", selection, options({ scope: "cases", cases: ["at9.none"] }))), /no case at9\.none/);
  assert.throws(() => applyScope(buildCasePlan("mlx", selection, options({ scope: "cases", cases: named, turbo: null }))), /needs request\.turbo/);
  assert.throws(() => options({ scope: "cases" }), /request\.cases/);
  assert.throws(() => options({ cases: named }), /request\.cases/);
});
