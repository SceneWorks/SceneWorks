// SW-6062: the H3 RefMod terminal harness without a model, an app or personal images.
import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { assertEvidenceIsPrivate, fillComfyWorkflow, latentDistance, legacyFixtures, malformedFixtures, preflight, projectFile, readAssetConfig, readLatent, safetensorsBytes, summarize, treeOf } from "./h3-refmod-terminal.mjs";
import { ACCEPTANCE_TESTS, BACKENDS, DEFAULT_THRESHOLDS, assertPins, buildCasePlan, buildComfyPlan, faceVerdict, normalizeOptions, parseSelection, resolveCaptures, validateDispatch, validatePlan, verdict } from "./h3-refmod-terminal-plan.mjs";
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
  assert.throws(() => validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "mlx", expectedRunner: "nax-macos-2" }), /unique label/);
  assert.throws(() => validateDispatch({ sceneworksSha: "main", inferenceSha: PIN, backend: "mlx", expectedRunner: "any" }), /40-hex/);
  assert.throws(() => validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "cuda", expectedRunner: "michael-trx50", runnerName: "other" }), /other than expected_runner/);
  assert.equal(BACKENDS.mlx.pinLabels["nax-macos"], "signing");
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
