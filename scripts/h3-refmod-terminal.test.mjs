// SW-6062: the H3 RefMod terminal harness without a model, an app or personal images.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { assertEvidenceIsMediaFree, fillComfyWorkflow, legacyFixtures, malformedFixtures, preflight, safetensorsBytes, summarize } from "./h3-refmod-terminal.mjs";
import { ACCEPTANCE_TESTS, BACKENDS, assertPins, buildCasePlan, buildComfyPlan, normalizeOptions, parseSelection, resolveCaptures, validateDispatch, validatePlan, verdict } from "./h3-refmod-terminal-plan.mjs";

const SHA = "a".repeat(40), PIN = "b".repeat(40);
const hex = (bytes) => createHash("sha256").update(bytes).digest("hex");

/** A synthetic two-person asset root: placeholder bytes, never images of anyone. */
async function assetRoot() {
  const root = await mkdtemp(path.join(tmpdir(), "sw6062-assets-"));
  const manifest = { source_root: root, persons: {}, sha256: {} };
  for (const person of ["person_a", "person_b"]) {
    await mkdir(path.join(root, person));
    manifest.persons[person] = { creation: [], held_out: [] };
    for (let i = 0; i < 10; i += 1) {
      const file = `${person}/IMG_${i}.png`, bytes = Buffer.from(`${person}-${i}`);
      await writeFile(path.join(root, file), bytes);
      manifest.sha256[file] = hex(bytes);
      manifest.persons[person][i < 8 ? "creation" : "held_out"].push({ file, width: 2000, height: 2000, note: "placeholder" });
    }
  }
  await writeFile(path.join(root, "selection.json"), JSON.stringify(manifest));
  return { root, manifest };
}

test("the selection manifest is parsed in the operator's shape and paths stay inside the root", async () => {
  const { manifest, root } = await assetRoot();
  const selection = parseSelection(manifest);
  assert.deepEqual(selection.names, ["person_a", "person_b"]);
  assert.equal(selection.persons.person_a.creation.length, 8);
  assert.equal(selection.persons.person_b.heldOut.length, 2);
  assert.throws(() => parseSelection({ ...manifest, persons: { person_a: manifest.persons.person_a } }), /two persons/);
  const escaping = structuredClone(manifest);
  escaping.persons.person_a.creation[0].file = "../secret.png";
  escaping.sha256["../secret.png"] = "c".repeat(64);
  assert.throws(() => parseSelection(escaping), /relative inside the asset root/);
  const undigested = structuredClone(manifest);
  delete undigested.sha256["person_b/IMG_9.png"];
  assert.throws(() => parseSelection(undigested), /no digest/);
  await rm(root, { recursive: true });
});

test("every acceptance test has required cases on both backends and every capture resolves earlier", async () => {
  const { manifest, root } = await assetRoot();
  const selection = parseSelection(manifest);
  for (const backend of Object.keys(BACKENDS)) {
    const plan = buildCasePlan(backend, selection, normalizeOptions({ lora: { id: "my_h3_lora" }, turbo: { id: "minimax_h3_ref2v_turbo", steps: 4 }, community_license_acknowledged: true }));
    const check = validatePlan(plan);
    assert.deepEqual(check.notRun, [], "with every input present nothing is skipped");
    for (const at of ACCEPTANCE_TESTS) assert.ok(plan.cases.some((c) => c.at === at), at);
    const ids = plan.cases.map((c) => c.id);
    for (const id of ["at1.identity.person_a", "at1.mixed.pooled", "at1.mixed.refined", "at1.delete-originals", "at1.restart", "at2.reimport", "at2.community", "at3.base.keyframes-refmod", "at3.base.continuation-trim-refmod", "at3.base.lora-refmod", "at3.reference.ref2va-refmod", "at3.reference.turbo-refmod", "at3.control.zero-strength", "at3.control.disabled", "at3.control.legacy-curve-preset", "at3.two-character", "at3.determinism.repeat", "at4.batch-recovery", "at4.cancel-before-publication", "at4.malformed", "at4.token-overflow", "at4.sequential.without", "at4.preexisting-ref-lora"]) assert.ok(ids.includes(id), id);
    assert.ok(ids.indexOf("at1.delete-originals") < ids.indexOf("at1.restart") && ids.indexOf("at1.restart") < ids.indexOf("at1.render.identity"), "renders happen after the originals are gone and the app restarted");
    const identity = plan.cases.find((c) => c.id === "at1.identity.person_a");
    assert.deepEqual(identity.expect, { mode: "encode", conceptType: "identity", maxTokens: 8192, shortEdge: 1024 });
    const mixed = plan.cases.find((c) => c.id === "at1.mixed.refined");
    assert.equal(mixed.request.inputs.length, 3);
    assert.equal(mixed.request.mask.kind, "perSource");
  }
  await rm(root, { recursive: true });
});

test("community import defaults to off and is reported not_run, never passed", async () => {
  const { manifest, root } = await assetRoot();
  const plan = buildCasePlan("mlx", parseSelection(manifest), normalizeOptions({}));
  const community = plan.cases.find((c) => c.id === "at2.community");
  assert.equal(community.required, false);
  assert.equal(community.gate, "community_license_acknowledged");
  const { notRun } = validatePlan(plan);
  assert.deepEqual(notRun.sort(), ["at2.community", "at3.base.lora-refmod", "at3.reference.turbo-refmod", "at4.preexisting-ref-lora"]);
  const receipt = { cases: plan.cases.map((c) => ({ id: c.id, at: c.at, required: c.required !== false, status: c.required === false ? "not_run" : "passed" })) };
  const v = verdict(receipt);
  assert.equal(v.status, "passed");
  assert.ok(v.not_run.includes("at2.community"));
  assert.throws(() => normalizeOptions({ community_license_acknowledged: "yes" }), /boolean/);
  await rm(root, { recursive: true });
});

test("captures resolve and an unresolved one is refused", () => {
  const value = resolveCaptures({ a: { $cap: "x.y" }, list: [{ $cap: "x.z.0" }] }, { x: { y: 1, z: ["q"] } });
  assert.deepEqual(value, { a: 1, list: ["q"] });
  assert.throws(() => resolveCaptures({ $cap: "x.missing" }, { x: {} }), /unresolved capture/);
});

test("dispatch identity: exact SHAs, the MLX listener allow-list and the landed runner", () => {
  validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "mlx", expectedRunner: "nax-macos-2", runnerName: "nax-macos-2" });
  assert.throws(() => validateDispatch({ sceneworksSha: "main", inferenceSha: PIN, backend: "mlx", expectedRunner: "nax-macos" }), /40-hex/);
  assert.throws(() => validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "mlx", expectedRunner: "michael-trx50" }), /must be one of/);
  assert.throws(() => validateDispatch({ sceneworksSha: SHA, inferenceSha: PIN, backend: "cuda", expectedRunner: "michael-trx50", runnerName: "other" }), /other than expected_runner/);
  assert.deepEqual(BACKENDS.mlx.labels, ["self-hosted", "macOS", "ARM64", "real-weights", "rw-mage"]);
  assert.deepEqual(BACKENDS.cuda.labels, ["self-hosted", "windows", "cuda", "real-weights"]);
});

test("pins must all resolve the dispatched inference SHA", () => {
  const manifest = `x = { git = "https://github.com/SceneWorks/inference", rev = "${PIN}" }`;
  const lock = `source = "git+https://github.com/SceneWorks/inference?rev=${PIN}#${PIN}"`;
  assertPins([manifest], lock, PIN);
  assert.throws(() => assertPins([manifest], lock, SHA), /not the dispatched/);
});

test("preflight verifies every asset hash, the plan and the receipt schema without a model", async () => {
  const { root, manifest } = await assetRoot();
  const evidence = await mkdtemp(path.join(tmpdir(), "sw6062-evidence-"));
  const env = { H3RM_BACKEND: "mlx", H3RM_SCENEWORKS_SHA: SHA, H3RM_INFERENCE_SHA: PIN, H3RM_EXPECTED_RUNNER: "nax-macos", H3RM_ASSET_ROOT: root, H3RM_EVIDENCE: evidence, H3RM_SKIP_PIN_CHECK: "1", H3RM_PHASE: "preflight" };
  const tools = { spawnSync: () => ({ status: 0, stdout: "ffmpeg version test\n" }) };
  const { receipt } = await preflight(env, tools);
  assert.equal(receipt.status, "passed");
  assert.equal(receipt.preflight.selection.files_verified, 20);
  assert.equal(receipt.preflight.model_execution, false);
  const saved = JSON.parse(await readFile(path.join(evidence, "preflight.json"), "utf8"));
  assert.ok(!JSON.stringify(saved).includes("person_a-0"), "no asset bytes in the evidence");
  await writeFile(path.join(root, manifest.persons.person_b.held_out[1].file), "tampered");
  await assert.rejects(preflight(env, tools), /does not match the selection manifest/);
  await assert.rejects(preflight({ ...env, H3RM_ASSET_ROOT: "" }, tools), /H3RM_ASSET_ROOT is required/);
  await assert.rejects(preflight(env, { spawnSync: () => ({ status: 1, stdout: "" }) }), /does not match|ffmpeg is required/);
  await rm(root, { recursive: true });
  await rm(evidence, { recursive: true });
});

test("the evidence directory refuses media and tensors", async () => {
  const dir = await mkdtemp(path.join(tmpdir(), "sw6062-ev-"));
  await writeFile(path.join(dir, "receipt.json"), "{}");
  await assertEvidenceIsMediaFree(dir);
  await writeFile(path.join(dir, "render.mp4"), "x");
  await assert.rejects(assertEvidenceIsMediaFree(dir), /no media or tensors/);
  await rm(dir, { recursive: true });
});

test("portable-file fixtures are well-formed safetensors with the declared defects", () => {
  const parse = (buf) => { const n = Number(buf.readBigUInt64LE(0)); assert.equal(n % 8, 0); return JSON.parse(buf.subarray(8, 8 + n)); };
  for (const f of [...legacyFixtures(), ...malformedFixtures()]) assert.ok(parse(f.bytes).latent, f.name);
  const byName = Object.fromEntries(malformedFixtures().map((f) => [f.name, f]));
  assert.equal(parse(byName["wrong-dtype"].bytes).latent.dtype, "I32");
  assert.ok(byName.oversize.bytes.length > 32 * 1024 * 1024, "oversize exceeds the 32 MiB file bound");
  assert.equal(parse(byName["bad-metadata"].bytes).__metadata__.refmod_meta, "{not json");
  const legacy = Object.fromEntries(legacyFixtures().map((f) => [f.name, f]));
  assert.equal(parse(legacy.legacy_sidecar_pooled.bytes).__metadata__, undefined);
  assert.equal(legacy.legacy_no_kind_multi_frame.expect, "refuse");
  assert.equal(parse(safetensorsBytes({ meta: { name: "x" } })).latent.shape.join(","), "1,24,1,4,4");
});

test("the ComfyUI reference lane fills every placeholder and refuses leftovers", async () => {
  const filled = fillComfyWorkflow({ "1": { inputs: { path: "{{REFMOD_PATH}}", text: "{{PROMPT}}", seed: "{{SEED}}" } } }, { REFMOD_PATH: "C:\\w\\a.safetensors", PROMPT: 'say "hi"', SEED: 6062 });
  assert.equal(filled["1"].inputs.path, "C:\\w\\a.safetensors");
  assert.equal(filled["1"].inputs.text, 'say "hi"');
  assert.throws(() => fillComfyWorkflow({ a: "{{STEPS}}" }, {}), /unfilled/);
  const { manifest, root } = await assetRoot();
  const plan = buildComfyPlan("cuda", parseSelection(manifest), normalizeOptions({}));
  assert.equal(plan.cases[0].id, "at1.setup");
  assert.deepEqual(plan.cases.find((c) => c.id === "comfy.at3.two-character").refmodFiles, ["app_at1_identity_person_a_strip.safetensors", "app_at1_identity_person_b_strip.safetensors"]);
  await rm(root, { recursive: true });
});

test("the summary groups case outcomes per acceptance test and carries only scores", () => {
  const summary = summarize({ plan_id: "p", identity: { backend: "cuda" }, status: "passed", cases: [{ id: "at3.x", at: "AT3", status: "passed", scores: { person_a: { mean: 0.7 } } }, { id: "at2.community", at: "AT2", status: "not_run" }] });
  assert.equal(summary.by_acceptance_test.AT2["at2.community"], "not_run");
  assert.equal(summary.scores["at3.x"].person_a.mean, 0.7);
});
