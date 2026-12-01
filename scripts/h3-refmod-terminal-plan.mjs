// SW-6062 (feature SW-F281): the case plan, asset selection and receipt contract of the ONE
// terminal real-weight RefMod campaign. Pure data + validation: no I/O beyond reading the
// selection manifest and hashing the files it names, no model, no network.
//
// The plan is one ordered list of cases per backend. Every case names the feature acceptance test
// it evidences (AT1..AT4), the production API request it makes (with `{"$cap": "<name>.<path>"}`
// references to values earlier cases captured) and what it records.
// scripts/h3-refmod-terminal.mjs executes it; `--preflight` validates it without loading a model.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { sha256 } from "./lib/file-sha256.mjs";

export const PLAN_ID = "sw-f281-refmod-terminal-v1";
export const BACKENDS = Object.freeze({
  mlx: { labels: ["self-hosted", "macOS", "ARM64", "real-weights", "rw-mage"], requestedGpu: "mlx", runners: ["nax-macos", "nax-macos-2"] },
  cuda: { labels: ["self-hosted", "windows", "cuda", "real-weights"], requestedGpu: "0", runners: null },
});
export const BASE_MODEL = "minimax_h3";
export const REFERENCE_MODEL = "minimax_h3_ref";
export const COMMUNITY = Object.freeze({
  repo: "malcolmrey/minimaxh3",
  revision: "10f31036a851b78add2619ea7d17d87d76a9ec70",
  license: "apache-2.0",
  refmods: ["minimaxh3_adele_v1_refmod.safetensors", "minimaxh3_agusia_v1_refmod.safetensors"],
  refused: ["minimaxh3_aaliyah_v1_reflora.safetensors"],
});
// Render defaults: the smallest legal MiniMax-H3 clip (124 frames at 24 fps) at a 16:9 canvas.
export const DEFAULT_RENDER = Object.freeze({ width: 768, height: 432, fps: 24, duration: 124 / 24, steps: 30, seed: 6062 });
export const ACCEPTANCE_TESTS = Object.freeze(["AT1", "AT2", "AT3", "AT4"]);
export const PROMPTS = Object.freeze({
  single: "The person looks into the camera, turns slightly and smiles; soft window light, steady close-up.",
  two: "Two people talk at a cafe table. On the left, the first person, in a dark jacket, gestures while speaking. On the right, the second person, in a light sweater, listens and nods. Static medium shot.",
});

const SHA = /^[0-9a-f]{40}$/;
const HEX64 = /^[0-9a-f]{64}$/;
export const cap = (ref) => ({ $cap: ref });

/** Read the selection manifest: {source_root, persons: {name: {creation, held_out}}, sha256: {file: hex}}. */
export function parseSelection(value) {
  assert.ok(value && typeof value === "object" && !Array.isArray(value), "selection manifest must be a JSON object");
  assert.ok(value.persons && typeof value.persons === "object", "selection.persons is required");
  assert.ok(value.sha256 && typeof value.sha256 === "object", "selection.sha256 is required");
  const names = Object.keys(value.persons).sort();
  assert.ok(names.length >= 2, "the campaign needs two persons (two-character scene, cross-subject leakage)");
  const persons = {};
  for (const name of names) {
    const list = (key) => {
      const entries = value.persons[name]?.[key];
      assert.ok(Array.isArray(entries) && entries.length > 0, `persons.${name}.${key} must be a nonempty list`);
      return entries.map((entry) => {
        const file = typeof entry === "string" ? entry : entry?.file;
        assert.ok(typeof file === "string" && file.length > 0, `persons.${name}.${key}[].file is required`);
        assert.ok(!path.isAbsolute(file) && !/^[A-Za-z]:/.test(file) && !file.split(/[\\/]/).includes(".."), `${file}: must be relative inside the asset root`);
        const sha256 = String(value.sha256[file] ?? "").toLowerCase();
        assert.match(sha256, HEX64, `${file}: selection.sha256 has no digest for it`);
        return { file, sha256 };
      });
    };
    persons[name] = { creation: list("creation"), heldOut: list("held_out") };
    assert.ok(persons[name].creation.length >= 3, `persons.${name}.creation needs at least three images`);
    assert.ok(persons[name].heldOut.length >= 2, `persons.${name}.held_out needs two images (keyframes and scoring)`);
  }
  return { sourceRoot: value.source_root ?? null, persons, names };
}

/** Hash every selected file under `root`; refuse any absence or mismatch, before anything else runs. */
export async function verifySelection(selection, root, { read = readFile } = {}) {
  assert.ok(root, "asset root is required: the campaign reads the operator's private copy and never fetches personal images");
  const verified = [];
  for (const name of selection.names) {
    for (const entry of [...selection.persons[name].creation, ...selection.persons[name].heldOut]) {
      let bytes;
      try { bytes = await read(path.join(root, entry.file)); } catch (error) { throw new Error(`asset ${entry.file} is missing under the asset root (${error.code ?? error.message})`); }
      const actual = sha256(bytes);
      assert.equal(actual, entry.sha256, `asset ${entry.file}: sha256 ${actual} does not match the selection manifest`);
      verified.push({ file: entry.file, sha256: actual, bytes: bytes.length });
    }
  }
  return verified;
}

/** Campaign options from the dispatch request, every default spelled out. */
export function normalizeOptions(request = {}) {
  const lora = request.lora ?? null;
  const turbo = request.turbo ?? null;
  if (lora !== null) assert.ok(typeof lora.id === "string" && lora.id, "request.lora.id must name an installed MiniMax-H3 LoRA");
  if (turbo !== null) assert.ok(typeof turbo.id === "string" && turbo.id && Number.isInteger(turbo.steps), "request.turbo needs {id, steps}");
  const render = { ...DEFAULT_RENDER, ...(request.render ?? {}) };
  for (const key of ["width", "height", "fps", "steps", "seed"]) assert.ok(Number.isInteger(render[key]) && render[key] > 0, `render.${key} must be a positive integer`);
  assert.ok(request.community_license_acknowledged === undefined || typeof request.community_license_acknowledged === "boolean", "community_license_acknowledged must be a boolean");
  return {
    render,
    lora,
    turbo,
    communityLicenseAcknowledged: request.community_license_acknowledged === true,
    comfyReference: request.comfy_reference === true,
    preexistingBaseline: request.preexisting_baseline ?? null,
  };
}

const video = (opts, body) => ({
  projectId: cap("project.id"), requestedGpu: cap("env.requestedGpu"), prompt: PROMPTS.single, seed: opts.render.seed,
  width: opts.render.width, height: opts.render.height, fps: opts.render.fps, duration: opts.render.duration,
  advanced: { steps: opts.render.steps }, ...body,
});
const refmod = (id, strength = 1, options) => ({ id: cap(id), strength, ...(options ? { options } : {}) });
const recipe = (name, mode) => ({
  identity: { name, conceptType: "identity" },
  pooled: { name, mode: "training", refineSteps: 0, conceptType: "identity" },
  refined: { name, mode: "training", refineSteps: 500, conceptType: "identity" },
}[mode]);

/**
 * The ordered case plan for one backend. Kinds: `setup`, `create` (Training Studio preview + job +
 * catalog entry), `lifecycle` (retain, delete originals, restart, batch recovery, cancel),
 * `render` (Video Studio compose + submit + output + face scores), `exchange`/`import`/`refusal`
 * (portable files), `comfy-reference` (the optional, separately dispatched reference lane).
 * A case with `required: false` is reported `not_run` with its `gate` (the input that enables it).
 */
export function buildCasePlan(backend, selection, options) {
  assert.ok(BACKENDS[backend], `backend must be mlx or cuda, got ${backend}`);
  const opts = options ?? normalizeOptions();
  const [a, b] = selection.names;
  const cases = [];
  const add = (c) => { assert.ok(!cases.some((x) => x.id === c.id), `duplicate case ${c.id}`); cases.push({ backend, required: true, ...c }); };

  // AT1 — create through the Training Studio API path, retain, delete originals, restart, render.
  add({ id: "at1.setup", at: "AT1", kind: "setup" });
  for (const person of [a, b]) {
    add({ id: `at1.identity.${person}`, at: "AT1", kind: "create", person,
      request: { inputs: [{ kind: "dataset", datasetId: cap(`dataset.${person}`) }], recipe: recipe(`sw6062 identity ${person}`, "identity"), requestedGpu: cap("env.requestedGpu"), scope: "project" },
      expect: { mode: "encode", conceptType: "identity", maxTokens: 8192, shortEdge: 1024 } });
  }
  for (const mode of ["pooled", "refined"]) {
    add({ id: `at1.mixed.${mode}`, at: "AT1", kind: "create", person: a,
      request: { inputs: [{ kind: "asset", assetId: cap(`asset.${a}.creation.0`) }, { kind: "asset", assetId: cap("asset.media.video") }, { kind: "asset", assetId: cap("asset.media.gif") }],
        mask: { kind: "perSource", assetIds: [cap("asset.media.mask_image"), cap("asset.media.mask_video"), cap("asset.media.mask_gif")] },
        recipe: recipe(`sw6062 mixed ${mode}`, mode), requestedGpu: cap("env.requestedGpu"), scope: "project" },
      expect: { mode: "training", kind: "video" } });
  }
  const created = [`at1.identity.${a}`, `at1.identity.${b}`, "at1.mixed.pooled", "at1.mixed.refined"];
  add({ id: "at1.retain", at: "AT1", kind: "lifecycle", op: "retain", refmods: created });
  add({ id: "at1.delete-originals", at: "AT1", kind: "lifecycle", op: "delete-originals" });
  add({ id: "at1.restart", at: "AT1", kind: "lifecycle", op: "restart", refmods: created });
  const A = `at1.identity.${a}.refModId`, B = `at1.identity.${b}.refModId`, mixed = "at1.mixed.refined.refModId", pooled = "at1.mixed.pooled.refModId";
  add({ id: "at1.render.identity", at: "AT1", kind: "render", score: [a], leakage: [b], request: video(opts, { model: BASE_MODEL, mode: "text_to_video", refModIds: [refmod(A)] }) });
  add({ id: "at1.render.mixed", at: "AT1", kind: "render", score: [a], request: video(opts, { model: REFERENCE_MODEL, mode: "reference_to_video", refModIds: [refmod(mixed), refmod(pooled, 0.6)] }) });

  // AT2 (app half) — export both provenance modes, upstream load/save on the runner (the files are
  // derived from personal images and never leave it), re-import; legacy fixtures; community files.
  add({ id: "at2.export", at: "AT2", kind: "exchange", op: "export", refmods: [`at1.identity.${a}`, `at1.identity.${b}`, "at1.mixed.refined"] });
  add({ id: "at2.upstream-resave", at: "AT2", kind: "exchange", op: "upstream-resave" });
  add({ id: "at2.reimport", at: "AT2", kind: "exchange", op: "reimport" });
  add({ id: "at2.legacy", at: "AT2", kind: "import", op: "legacy-fixtures" });
  add({ id: "at2.community", at: "AT2", kind: "import", op: "community",
    required: opts.communityLicenseAcknowledged, gate: "community_license_acknowledged",
    ...(opts.communityLicenseAcknowledged ? {} : { skipReason: "the malcolmrey/minimaxh3 licence was not acknowledged for this dispatch" }),
    request: { sources: [{ repo: COMMUNITY.repo, revision: COMMUNITY.revision, files: [...COMMUNITY.refmods, ...COMMUNITY.refused] }], scope: "project", projectId: cap("project.id"), licenseAcknowledged: true },
    expect: { imported: COMMUNITY.refmods, refused: COMMUNITY.refused } });

  // AT3 — the coverage inventory, every render seeded, recorded and face-scored.
  const base = (id, body, extra = {}) => add({ id, at: "AT3", kind: "render", score: [a], leakage: [b], ...extra, request: video(opts, { model: BASE_MODEL, mode: "text_to_video", ...body }) });
  const ref = (id, body, extra = {}) => add({ id, at: "AT3", kind: "render", score: [a], leakage: [b], ...extra, request: video(opts, { model: REFERENCE_MODEL, mode: "reference_to_video", ...body }) });
  const gated = (id, gate, reason) => add({ id, at: "AT3", kind: "render", required: false, gate, skipReason: reason });
  base("at3.base.text-only", {});
  base("at3.base.text-refmod", { refModIds: [refmod(A)] }, { contrastWith: "at3.base.text-only" });
  base("at3.base.keyframes-refmod", { mode: "first_last_frame", sourceAssetId: cap(`asset.${a}.heldOut.0`), lastFrameAssetId: cap(`asset.${a}.heldOut.1`), refModIds: [refmod(A)] });
  base("at3.base.continuation-trim-refmod", { mode: "extend_clip", sourceClipAssetId: cap("asset.media.video"), advanced: { steps: opts.render.steps, motionAnchorFrames: 22, trimOverlap: true }, refModIds: [refmod(A)] });
  if (opts.lora) base("at3.base.lora-refmod", { loras: [{ id: opts.lora.id, strength: opts.lora.strength ?? 1 }], refModIds: [refmod(A)] });
  else gated("at3.base.lora-refmod", "request.lora", "no installed MiniMax-H3 LoRA was named (request.lora)");
  ref("at3.reference.refmods-alone", { refModIds: [refmod(A), refmod(mixed, 0.5)] });
  ref("at3.reference.ref2va-refmod", { referenceAssetIds: [cap(`asset.${a}.heldOut.0`)], sourceClipAssetIds: [cap("asset.media.video")], referenceAudioAssetIds: [cap("asset.media.audio")], refModIds: [refmod(A)] });
  if (opts.turbo) ref("at3.reference.turbo-refmod", { loras: [{ id: opts.turbo.id, strength: 1 }], advanced: { steps: opts.turbo.steps }, refModIds: [refmod(A)] });
  else gated("at3.reference.turbo-refmod", "request.turbo", "no installed Ref2VA turbo adapter was named (request.turbo)");
  base("at3.control.zero-strength", { refModIds: [refmod(A, 0)] }, { sameAs: "at3.base.text-only" });
  base("at3.control.disabled", {}, { sameAs: "at3.control.zero-strength" });
  base("at3.control.fractional", { refModIds: [refmod(A, 0.5)] }, { contrastWith: "at3.base.text-refmod" });
  base("at3.control.copies", { refModIds: [refmod(A, 1, { copies: 3 })] }, { contrastWith: "at3.base.text-refmod" });
  for (const [side, value] of [["a", 0.6], ["b", -0.6]]) {
    add({ id: `at3.control.axis-${side}`, at: "AT3", kind: "render", score: [a, b],
      request: video(opts, { model: BASE_MODEL, mode: "text_to_video", refModIds: [refmod(A, 1, { axis: { axis: "who", side: "a" } }), refmod(B, 1, { axis: { axis: "who", side: "b" } })], refModComposition: { axes: [{ id: "who", value }] } }) });
  }
  add({ id: "at3.control.scramble", at: "AT3", kind: "render", score: [a, b], request: video(opts, { model: BASE_MODEL, mode: "text_to_video", refModIds: [refmod(A, 1, { copies: 2 }), refmod(B)], refModComposition: { scrambleSeed: 42 } }) });
  base("at3.control.frame-curve", { refModIds: [refmod(mixed, 1, { frameCurve: { type: "envelope", direction: "concept_at_start", shape: "linear", value: 1 } })] });
  base("at3.control.step-curve", { refModIds: [refmod(A)], refModComposition: { stepCurve: { direction: "concept_at_end", shape: "linear", value: 1 } } });
  base("at3.control.legacy-curve-preset", { refModIds: [refmod(mixed, 1, { frameCurve: cap("curve.fade_in") })] }, { curveImport: { legacyName: "fade_in" } });
  add({ id: "at3.two-character", at: "AT3", kind: "render", score: [a, b], request: video(opts, { model: BASE_MODEL, mode: "text_to_video", prompt: PROMPTS.two, refModIds: [refmod(A), refmod(B)] }) });
  base("at3.determinism.repeat", { refModIds: [refmod(A)] }, { sameAs: "at3.base.text-refmod" });

  // AT4 — recovery, cancellation, refusals, conditioning isolation, the unchanged pre-existing case.
  add({ id: "at4.batch-recovery", at: "AT4", kind: "lifecycle", op: "batch-kill-worker",
    request: { items: [{ datasetId: cap(`dataset.${a}`), name: "sw6062 batch a" }, { datasetId: cap(`dataset.${b}`), name: "sw6062 batch b" }, { datasetId: cap(`dataset.${a}`), name: "sw6062 batch a2" }], recipe: recipe("sw6062 batch", "identity"), requestedGpu: cap("env.requestedGpu"), scope: "project" } });
  add({ id: "at4.cancel-before-publication", at: "AT4", kind: "lifecycle", op: "cancel-create",
    request: { inputs: [{ kind: "dataset", datasetId: cap(`dataset.${b}`) }], recipe: recipe("sw6062 cancel", "refined"), requestedGpu: cap("env.requestedGpu"), scope: "project" } });
  add({ id: "at4.malformed", at: "AT4", kind: "refusal", op: "malformed-imports" });
  add({ id: "at4.token-overflow", at: "AT4", kind: "refusal", op: "token-overflow", request: video(opts, { model: BASE_MODEL, mode: "text_to_video", refModIds: [refmod(A, 1, { copies: 10 }), refmod(B, 1, { copies: 10 })] }) });
  add({ id: "at4.sequential.with", at: "AT4", kind: "render", score: [a], request: video(opts, { model: BASE_MODEL, mode: "text_to_video", refModIds: [refmod(A)] }) });
  add({ id: "at4.sequential.without", at: "AT4", kind: "render", sameAs: "at3.base.text-only", request: video(opts, { model: BASE_MODEL, mode: "text_to_video" }) });
  if (opts.lora) add({ id: "at4.preexisting-ref-lora", at: "AT4", kind: "render", score: [a], baseline: opts.preexistingBaseline, request: video(opts, { model: REFERENCE_MODEL, mode: "reference_to_video", referenceAssetIds: [cap(`asset.${a}.heldOut.0`)], loras: [{ id: opts.lora.id, strength: opts.lora.strength ?? 1 }] }) });
  else add({ id: "at4.preexisting-ref-lora", at: "AT4", kind: "render", required: false, gate: "request.lora", skipReason: "no installed MiniMax-H3 LoRA was named (request.lora)" });

  return { planId: PLAN_ID, backend, persons: [a, b], options: opts, cases };
}

/** The optional ComfyUI reference lane's cases: the same seeded settings rendered by upstream. */
export function buildComfyPlan(backend, selection, options) {
  const plan = buildCasePlan(backend, selection, options);
  const of = ["at3.base.text-refmod", "at3.two-character"];
  const setup = plan.cases.find((c) => c.id === "at1.setup");
  const comfy = plan.cases.filter((c) => of.includes(c.id)).map((c) => ({ ...c, id: `comfy.${c.id}`, kind: "comfy-reference", of: c.id, required: true,
    // The upstream render reads the campaign's provenance-stripped exports by file, in request order.
    refmodFiles: c.request.refModIds.map((r) => `app_${r.id.$cap.replace(/\.refModId$/, "").replace(/[^a-z0-9]/gi, "_")}_strip.safetensors`),
    request: { ...c.request, refModIds: undefined } }));
  return { ...plan, cases: [setup, ...comfy] };
}

/** Structural checks the preflight runs on a built plan. */
export function validatePlan(plan) {
  const ids = new Set();
  for (const c of plan.cases) {
    assert.ok(!ids.has(c.id), `duplicate case ${c.id}`); ids.add(c.id);
    assert.ok(ACCEPTANCE_TESTS.includes(c.at), `${c.id}: unknown acceptance test ${c.at}`);
    if (c.required === false) assert.ok(c.gate, `${c.id}: an optional case must name the input that enables it`);
    if (c.kind === "render" && c.required !== false) assert.ok(c.request?.model && c.request?.mode, `${c.id}: render without a model/mode`);
  }
  for (const at of ACCEPTANCE_TESTS) assert.ok(plan.cases.some((c) => c.at === at && c.required !== false), `${at} has no required case`);
  const setup = new Set(["project", "env", "dataset", "asset", "curve"]);
  const seen = new Set();
  const walk = (value, c) => {
    if (Array.isArray(value)) return value.forEach((v) => walk(v, c));
    if (!value || typeof value !== "object") return;
    if ("$cap" in value) {
      const head = value.$cap.split(".")[0];
      const earlier = [...seen].some((id) => value.$cap.startsWith(`${id}.`));
      assert.ok(setup.has(head) || earlier, `${c.id}: capture ${value.$cap} names no earlier case`);
      return;
    }
    Object.values(value).forEach((v) => walk(v, c));
  };
  for (const c of plan.cases) { walk(c.request, c); seen.add(c.id); }
  for (const c of plan.cases) for (const key of ["sameAs", "contrastWith"]) if (c[key]) assert.ok(ids.has(c[key]) && plan.cases.findIndex((x) => x.id === c[key]) < plan.cases.indexOf(c), `${c.id}: ${key} ${c[key]} is not an earlier case`);
  return { cases: plan.cases.length, required: plan.cases.filter((c) => c.required !== false).length, notRun: plan.cases.filter((c) => c.required === false).map((c) => c.id) };
}

/** Dispatch identity checks shared by preflight and the campaign. */
export function validateDispatch({ sceneworksSha, inferenceSha, backend, expectedRunner, runnerName }) {
  assert.match(sceneworksSha ?? "", SHA, "sceneworks_sha must be a 40-hex commit");
  assert.match(inferenceSha ?? "", SHA, "inference_sha must be a 40-hex commit");
  assert.ok(BACKENDS[backend], "backend must be mlx or cuda");
  assert.ok(typeof expectedRunner === "string" && expectedRunner, "expected_runner is required");
  if (BACKENDS[backend].runners) assert.ok(BACKENDS[backend].runners.includes(expectedRunner), `MLX expected_runner must be one of ${BACKENDS[backend].runners.join(", ")}`);
  if (runnerName) assert.equal(runnerName, expectedRunner, "this job landed on a runner other than expected_runner");
}

/** Every inference git dependency and lock entry must resolve the dispatched inference SHA. */
export function assertPins(manifests, lock, expected) {
  for (const manifest of manifests) {
    const pins = [...manifest.matchAll(/git\s*=\s*"https:\/\/github.com\/SceneWorks\/inference"\s*,\s*rev\s*=\s*"([^"]+)"/g)].map((m) => m[1]);
    const stray = pins.find((pin) => pin !== expected);
    assert.ok(stray === undefined, `inference pin ${stray} is not the dispatched ${expected}`);
  }
  const locked = [...lock.matchAll(/source = "git\+https:\/\/github.com\/SceneWorks\/inference\?rev=([^#]+)#([^"]+)"/g)];
  assert.ok(locked.length > 0 && locked.every((m) => m[1] === expected && m[2] === expected), "Cargo.lock must resolve the dispatched inference SHA");
}

/** A JSON-schema subset (type/required/properties/items/enum/pattern/additionalProperties:false). */
export function validateSchema(schema, value, at = "$") {
  const errors = [];
  const type = Array.isArray(value) ? "array" : value === null ? "null" : typeof value === "number" && Number.isInteger(value) ? "integer" : typeof value;
  const types = [schema.type].flat().filter(Boolean);
  if (types.length && !types.includes(type) && !(type === "integer" && types.includes("number"))) return [`${at}: expected ${types.join("|")}, got ${type}`];
  if (schema.enum && !schema.enum.includes(value)) errors.push(`${at}: ${JSON.stringify(value)} not in ${JSON.stringify(schema.enum)}`);
  if (schema.pattern && typeof value === "string" && !new RegExp(schema.pattern).test(value)) errors.push(`${at}: does not match ${schema.pattern}`);
  if (type === "object") {
    for (const key of schema.required ?? []) if (!(key in value)) errors.push(`${at}.${key}: required`);
    for (const [key, sub] of Object.entries(schema.properties ?? {})) if (key in value) errors.push(...validateSchema(sub, value[key], `${at}.${key}`));
    if (schema.additionalProperties === false) for (const key of Object.keys(value)) if (!(key in (schema.properties ?? {}))) errors.push(`${at}.${key}: not allowed`);
  }
  if (type === "array" && schema.items) value.forEach((item, i) => errors.push(...validateSchema(schema.items, item, `${at}[${i}]`)));
  return errors;
}

/** The receipt every run (preflight or campaign) starts from. */
export function receiptSkeleton({ phase, backend, sceneworksSha, inferenceSha, expectedRunner, runnerName, plan }) {
  return {
    schema_version: 1, kind: "h3_refmod_terminal", plan_id: PLAN_ID, phase, status: "running",
    identity: { backend, sceneworks_sha: sceneworksSha, inference_sha: inferenceSha, expected_runner: expectedRunner, runner_name: runnerName ?? null, runner_labels: BACKENDS[backend]?.labels ?? [] },
    started_at: new Date().toISOString(),
    personal_media_policy: "selection images and every artifact derived from them stay on the runner; the uploaded evidence carries hashes, settings, ids and scores only",
    cases: plan.cases.map((c) => ({ id: c.id, at: c.at, kind: c.kind, required: c.required !== false, status: c.required === false ? "not_run" : "pending", ...(c.skipReason ? { reason: c.skipReason } : {}), ...(c.gate ? { gate: c.gate } : {}) })),
  };
}

/** Resolve `{"$cap": "a.b.c"}` references against the captures map; refuse any that is unresolved. */
export function resolveCaptures(value, captures) {
  if (Array.isArray(value)) return value.map((v) => resolveCaptures(v, captures));
  if (!value || typeof value !== "object") return value;
  if ("$cap" in value) {
    const found = value.$cap.split(".").reduce((node, key) => (node == null ? undefined : node[key]), captures);
    assert.ok(found !== undefined, `unresolved capture ${value.$cap}`);
    return found;
  }
  return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, resolveCaptures(v, captures)]));
}

/** The final verdict: every required case passed; optional cases are reported, never counted. */
export function verdict(receipt) {
  const required = receipt.cases.filter((c) => c.required);
  const failed = required.filter((c) => c.status !== "passed").map((c) => `${c.id}: ${c.status}${c.error ? ` (${c.error})` : ""}`);
  return { status: failed.length ? "failed" : "passed", failed, not_run: receipt.cases.filter((c) => c.status === "not_run").map((c) => c.id) };
}
