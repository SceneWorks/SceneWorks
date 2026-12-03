// SW-6062 (feature SW-F281): the case plan, asset selection and receipt contract of the ONE
// terminal real-weight RefMod campaign. Pure data + validation: no I/O beyond reading the
// selection manifest and hashing the files it names, no model, no network.
//
// The plan is one ordered list of cases per backend. Every case names the feature acceptance test
// it evidences (AT1..AT4), the production API request it makes (with `{"$cap": "<name>.<path>"}`
// references to values earlier cases captured), the gate its outcome is held to, and what it
// records. scripts/h3-refmod-terminal.mjs executes it; `preflight` validates it without a model.
//
// PRIVACY: the selection manifest's person keys are personal. They are mapped, in sorted order, to
// the pseudonyms `subject_a`, `subject_b`, … here, and only the pseudonyms appear in case ids,
// dataset names, score keys, receipts and summaries. The real keys and every asset path stay in
// memory on the runner (needed only to read the files) and never reach an output.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { sha256 } from "./lib/file-sha256.mjs";

export const PLAN_ID = "sw-f281-refmod-terminal-v2";
export const BACKENDS = Object.freeze({
  // Both Macs carry every rw-* label; `signing` is unique to nax-macos and `cv-validation` to nax-macos-2, so pinning a Mac adds its label.
  // Any other MLX request accepts either Mac and records which one ran.
  mlx: { labels: ["self-hosted", "macOS", "ARM64", "real-weights", "rw-mage"], pinLabels: { "nax-macos": "signing", "nax-macos-2": "cv-validation" }, requestedGpu: "mlx" },
  // Each approved CUDA listener carries its own name as a label; the card is bound by UUID, so the
  // product sees exactly one device, `0`.
  cuda: { labels: ["self-hosted", "windows", "cuda", "real-weights"], requestedGpu: "0" },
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
// Gate thresholds. All face numbers are ArcFace cosine similarities from SceneWorks' own
// face-likeness compare job (crates/sceneworks-worker/src/face_likeness_compare_jobs.rs).
// They are INITIAL values chosen for this campaign (no prior real-weight measurement exists); every
// run records the measured values next to them so the next campaign can re-derive them.
export const DEFAULT_THRESHOLDS = Object.freeze({
  // A RefMod render's identity score must beat the no-RefMod render of the same prompt and seed by
  // at least this much (mean over first/middle/last frames), with a face detected in >= 2 frames.
  identityMargin: 0.05,
  // Two-character scene: each half's score for its own subject must exceed the other subject's by
  // at least this much (a cross-subject leakage bound).
  leakageMargin: 0.02,
  // ComfyUI reference lane: how far SceneWorks' identity or own-minus-other margin may fall below the reference's.
  comfyScoreTolerance: 0.15,
  // Mean |Δ| (0..255, 64x36 decode) two renders may differ by and still count as the same render.
  sameMax: 1.0,
  // Mean |Δ| a conditioning change must move a render by.
  contrastMin: 2.0,
  // Extraction parity against upstream extract_mod.py (ComfyUI's VAE, fp16).
  // encode: the worst latent frame's relative L2. A single worst value says little here: upstream
  // against itself on the campaign's inputs differs by 9% of the peak at fp16 vs fp32 and 14% at
  // bf16, where its worst frame's relative L2 is 0.8% and 2.8%. The bound is that 2.8% spread; the
  // non-PIL resize this comparison found measured 4.3% and fails it.
  // pooled: peak-relative max |Δ| (pooling averages the single values out).
  // refined adds 500 Adam steps on top, so its bound is a looser relative L2.
  latentEncodeFrameRelL2: 0.03,
  latentPooledPeakRel: 0.02,
  latentRefinedRelL2: 0.1,
});
export const ACCEPTANCE_TESTS = Object.freeze(["AT1", "AT2", "AT3", "AT4"]);
export const PROMPTS = Object.freeze({
  single: "The person looks into the camera, turns slightly and smiles; soft window light, steady close-up.",
  two: "Two people talk at a cafe table. On the left, the first person, in a dark jacket, gestures while speaking. On the right, the second person, in a light sweater, listens and nods. Static medium shot.",
});

const SHA = /^[0-9a-f]{40}$/;
const HEX64 = /^[0-9a-f]{64}$/;
export const FILE_KEY = /^[a-z0-9][a-z0-9_-]{0,63}$/i;
const UUID = /^GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$/;
export const cap = (ref) => ({ $cap: ref });
export const pseudonym = (index) => `subject_${String.fromCharCode(97 + index)}`;

/**
 * Read the selection manifest ({source_root, persons: {key: {creation, held_out}}, sha256}) and
 * pseudonymize it. The returned `subjects` are `subject_a`, `subject_b`, …; each entry keeps its
 * `file` (relative, needed to read it) and a `label` (`subject_a creation[2]`) for every message.
 */
export function parseSelection(value) {
  assert.ok(value && typeof value === "object" && !Array.isArray(value), "selection manifest must be a JSON object");
  assert.ok(value.persons && typeof value.persons === "object", "selection.persons is required");
  assert.ok(value.sha256 && typeof value.sha256 === "object", "selection.sha256 is required");
  const keys = Object.keys(value.persons).sort();
  assert.ok(keys.length >= 2, "the campaign needs two persons (two-character scene, cross-subject leakage)");
  const subjects = keys.map((_, i) => pseudonym(i));
  const persons = {};
  keys.forEach((key, i) => {
    const subject = subjects[i];
    const list = (field, label) => {
      const entries = value.persons[key]?.[field];
      assert.ok(Array.isArray(entries) && entries.length > 0, `${subject}.${field} must be a nonempty list`);
      return entries.map((entry, n) => {
        const file = typeof entry === "string" ? entry : entry?.file;
        const tag = `${subject} ${label}[${n}]`;
        assert.ok(typeof file === "string" && file.length > 0, `${tag}: file is required`);
        assert.ok(!path.isAbsolute(file) && !/^[A-Za-z]:/.test(file) && !file.split(/[\\/]/).includes(".."), `${tag}: must be relative inside the asset root`);
        const digest = String(value.sha256[file] ?? "").toLowerCase();
        assert.match(digest, HEX64, `${tag}: selection.sha256 has no digest for it`);
        return { file, sha256: digest, label: tag };
      });
    };
    persons[subject] = { creation: list("creation", "creation"), heldOut: list("held_out", "held_out") };
    assert.ok(persons[subject].creation.length >= 3, `${subject}.creation needs at least three images`);
    assert.ok(persons[subject].heldOut.length >= 2, `${subject}.held_out needs two images (keyframes/references and scoring)`);
  });
  return { persons, subjects };
}

/** Hash every selected file under `root`; refuse any absence or mismatch, before anything else runs. */
export async function verifySelection(selection, root, { read = readFile } = {}) {
  assert.ok(root, "asset root is required: the campaign reads the operator's private copy and never fetches personal images");
  let count = 0;
  for (const subject of selection.subjects) {
    for (const entry of [...selection.persons[subject].creation, ...selection.persons[subject].heldOut]) {
      let bytes;
      try { bytes = await read(path.join(root, entry.file)); } catch (error) { throw new Error(`${entry.label} is missing under the asset root (${error.code ?? "unreadable"})`); }
      assert.equal(sha256(bytes), entry.sha256, `${entry.label}: sha256 does not match the selection manifest`);
      count += 1;
    }
  }
  return count;
}

/** Campaign options from the dispatch request, every default spelled out. */
export function normalizeOptions(request = {}, backend = "mlx") {
  const lora = request.lora ?? null;
  const turbo = request.turbo ?? null;
  // request.lora names EITHER a catalog id ({id}) OR a LoRA file through the runner's private
  // config ({file_key}: a label the config's `lora_files` maps to a path). A file is installed into
  // the fresh app through the production import before any render, and its cases use the id the
  // app returns (the `adapters.lora.id` capture).
  if (lora !== null) {
    const hasId = typeof lora.id === "string" && lora.id !== "", hasFile = typeof lora.file_key === "string" && lora.file_key !== "";
    assert.ok(hasId !== hasFile, "request.lora needs exactly one of id (an installed MiniMax-H3 LoRA) or file_key (a key of the private config's lora_files)");
    if (hasFile) assert.match(lora.file_key, FILE_KEY, "request.lora.file_key must be a short label (letters, digits, _ or -), never a path");
    assert.ok(lora.strength === undefined || typeof lora.strength === "number", "request.lora.strength must be a number");
  }
  if (turbo !== null) assert.ok(typeof turbo.id === "string" && turbo.id && Number.isInteger(turbo.steps), "request.turbo needs {id, steps}");
  const render = { ...DEFAULT_RENDER, ...(request.render ?? {}) };
  for (const key of ["width", "height", "fps", "steps", "seed"]) assert.ok(Number.isInteger(render[key]) && render[key] > 0, `render.${key} must be a positive integer`);
  assert.ok(request.community_license_acknowledged === undefined || typeof request.community_license_acknowledged === "boolean", "community_license_acknowledged must be a boolean");
  if (backend === "cuda") assert.match(String(request.cuda_uuid ?? ""), UUID, "request.cuda_uuid must name the card this campaign may use (nvidia-smi --query-gpu=uuid) — never the card in use for training");
  const baseline = request.preexisting_baseline ?? null;
  if (baseline !== null) {
    assert.match(String(baseline.sha256 ?? ""), HEX64, "request.preexisting_baseline.sha256 must be the output digest the pre-feature build produced");
    // Optional: the baseline phase's request_sha256, so the campaign proves it rendered the same request.
    if (baseline.request_sha256 !== undefined) assert.match(String(baseline.request_sha256), HEX64, "request.preexisting_baseline.request_sha256 must be the baseline.json request_sha256");
  }
  const scope = request.scope ?? "full";
  assert.ok(["full", "creation", "cases"].includes(scope), 'request.scope must be "full" (default), "creation" or "cases"');
  const cases = request.cases ?? null;
  assert.equal(cases !== null, scope === "cases", 'request.cases goes with request.scope "cases"');
  if (cases !== null) assert.ok(Array.isArray(cases) && cases.length > 0 && cases.every((id) => typeof id === "string"), "request.cases must be a non-empty list of case ids");
  return {
    scope, cases, render, lora, turbo, cudaUuid: request.cuda_uuid ?? null,
    communityLicenseAcknowledged: request.community_license_acknowledged === true,
    preexistingBaseline: baseline,
    thresholds: { ...DEFAULT_THRESHOLDS, ...(request.thresholds ?? {}) },
  };
}

/**
 * The canvas MiniMax-H3 renders `render` at: each edge clamped to 256..1920 and floored to the
 * model's dimension multiple, 32 by default (crates/sceneworks-core/src/video_request.rs
 * `normalized_dimensions`; the H3 catalog entries declare no override), e.g. 768x432 -> 768x416.
 */
export function h3AdmittedSize(render) {
  const edge = (value) => Math.floor(Math.min(1920, Math.max(256, value)) / 32) * 32;
  return { width: edge(render.width), height: edge(render.height) };
}

/** Frames H3 renders for a request: aligned up to 17k + 5, at least 124 (video_request.rs `minimax_h3_frame_count`). */
export const h3FrameCount = (render) => Math.max(124, Math.ceil((Math.round(render.duration * render.fps) - 5) / 17) * 17 + 5);

const video = (opts, body) => ({
  projectId: cap("project.id"), requestedGpu: cap("env.requestedGpu"), prompt: PROMPTS.single, seed: opts.render.seed,
  width: opts.render.width, height: opts.render.height, fps: opts.render.fps, duration: opts.render.duration,
  advanced: { steps: opts.render.steps }, ...body,
});
// The LoRA a case renders with: the named catalog id, or the id the app returned for the file.
const loraRow = (opts) => ({ id: opts.lora.file_key ? cap("adapters.lora.id") : opts.lora.id, strength: opts.lora.strength ?? 1 });
const refmod = (id, strength = 1, options) => ({ id: cap(id), strength, ...(options ? { options } : {}) });
const recipe = (name, mode) => ({
  identity: { name, conceptType: "identity" },
  pooled: { name, mode: "training", refineSteps: 0, conceptType: "identity" },
  refined: { name, mode: "training", refineSteps: 500, conceptType: "identity" },
}[mode]);

/**
 * AT4's pre-existing case: the Reference checkpoint with a native held-out reference and the LoRA,
 * no RefMods. The ONE builder for both the campaign (feature build) and the `baseline` phase (a
 * build without RefMods), so the two render the same request with the same seed and settings.
 */
export const PREEXISTING_CASE_ID = "at4.preexisting-ref-lora";
export function preexistingRefLoraRequest(opts, subject) {
  assert.ok(opts.lora, "the pre-existing reference + LoRA case needs request.lora");
  return video(opts, { model: REFERENCE_MODEL, mode: "reference_to_video", referenceAssetIds: [cap(`asset.${subject}.heldOut.0`)], loras: [loraRow(opts)] });
}

/** Canonical JSON (sorted keys) of an UNRESOLVED plan request: equal across builds and app instances. */
export function requestDigest(request) {
  const canonical = (v) => (Array.isArray(v) ? v.map(canonical) : v && typeof v === "object" ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, canonical(v[k])])) : v);
  return sha256(Buffer.from(JSON.stringify(canonical(request))));
}

/**
 * The ordered case plan for one backend. Kinds: `setup`, `create`, `lifecycle`, `render`
 * (compose + submit + output + gated face scores), `exchange`/`import`/`refusal`, `curves`,
 * `settings`. A case with `required: false` is reported `not_run` with the `gate` input that
 * enables it — never `passed`.
 *
 * Face gates (`face`): `identity` — face detected in >= 2 of 3 frames and the identity mean beats
 * the `baseline` render (same prompt/seed, no RefMod) by `identityMargin`; `leakage` — in the
 * two-character scene each half scores its own subject above the other by `leakageMargin`;
 * `dominant:<subject>` — that subject scores above the other; `record` — scored, not gated.
 */
export function buildCasePlan(backend, selection, options) {
  assert.ok(BACKENDS[backend], `backend must be mlx or cuda, got ${backend}`);
  const opts = options ?? normalizeOptions({}, "mlx");
  const [a, b] = selection.subjects;
  const cases = [];
  const add = (c) => { assert.ok(!cases.some((x) => x.id === c.id), `duplicate case ${c.id}`); cases.push({ backend, required: true, ...c }); };
  const notRun = (c, gate, reason) => add({ ...c, required: false, gate, skipReason: reason });

  // AT1 — create through the Training Studio API path, retain, delete originals, restart, render.
  add({ id: "at1.setup", at: "AT1", kind: "setup" });
  for (const subject of [a, b]) {
    add({ id: `at1.identity.${subject}`, at: "AT1", kind: "create",
      request: { inputs: [{ kind: "dataset", datasetId: cap(`dataset.${subject}`) }], recipe: recipe(`sw6062 identity ${subject}`, "identity"), requestedGpu: cap("env.requestedGpu"), scope: "project" },
      expect: { mode: "encode" } });
  }
  for (const mode of ["pooled", "refined"]) {
    add({ id: `at1.mixed.${mode}`, at: "AT1", kind: "create",
      request: { inputs: [{ kind: "asset", assetId: cap(`asset.${a}.creation.0`) }, { kind: "asset", assetId: cap("asset.media.video") }, { kind: "asset", assetId: cap("asset.media.gif") }],
        mask: { kind: "perSource", assetIds: [cap("asset.media.mask_image"), cap("asset.media.mask_video"), cap("asset.media.mask_gif")] },
        recipe: recipe(`sw6062 mixed ${mode}`, mode), requestedGpu: cap("env.requestedGpu"), scope: "project" },
      expect: { mode: "training" } });
  }
  // Unmasked twins on the inputs upstream extract_mod.py can take (two stills + the clip), so the
  // ComfyUI lane can compare SceneWorks' extraction with upstream's own (AT2 numeric parity).
  for (const mode of ["identity", "pooled", "refined"]) {
    add({ id: `at2.numeric.${mode}`, at: "AT2", kind: "create",
      request: { inputs: [{ kind: "asset", assetId: cap(`asset.${a}.creation.0`) }, { kind: "asset", assetId: cap(`asset.${a}.creation.1`) }, { kind: "asset", assetId: cap("asset.media.video") }],
        recipe: recipe(`sw6062 numeric ${mode}`, mode), requestedGpu: cap("env.requestedGpu"), scope: "project" },
      expect: { mode: mode === "identity" ? "encode" : "training" } });
  }
  const created = [`at1.identity.${a}`, `at1.identity.${b}`, "at1.mixed.pooled", "at1.mixed.refined"];
  add({ id: "at1.retain", at: "AT1", kind: "lifecycle", op: "retain", refmods: created });
  add({ id: "at1.delete-originals", at: "AT1", kind: "lifecycle", op: "delete-originals" });
  add({ id: "at1.restart", at: "AT1", kind: "lifecycle", op: "restart", refmods: created });
  const A = `at1.identity.${a}.refModId`, B = `at1.identity.${b}.refModId`, mixed = "at1.mixed.refined.refModId", pooled = "at1.mixed.pooled.refModId";
  const base = (id, body, extra = {}) => add({ id, at: "AT3", kind: "render", score: [a], face: "identity", baseline: "at3.base.text-only", ...extra, request: video(opts, { model: BASE_MODEL, mode: "text_to_video", ...body }) });
  const ref = (id, body, extra = {}) => add({ id, at: "AT3", kind: "render", score: [a], face: "identity", baseline: "at3.reference.text-only", ...extra, request: video(opts, { model: REFERENCE_MODEL, mode: "reference_to_video", ...body }) });
  // The no-RefMod baselines every identity gate is measured against (same prompt and seed).
  base("at3.base.text-only", {}, { at: "AT1", face: "record", baseline: undefined });
  ref("at3.reference.text-only", {}, { at: "AT1", face: "record", baseline: undefined });
  base("at1.render.identity", { refModIds: [refmod(A)] }, { at: "AT1" });
  ref("at1.render.mixed", { refModIds: [refmod(mixed), refmod(pooled, 0.6)] }, { at: "AT1" });

  // AT2 (app half) — export both provenance modes, upstream load/save on the runner (the files are
  // derived from personal images and never leave it), re-import; legacy fixtures; community files.
  const exported = [`at1.identity.${a}`, `at1.identity.${b}`, "at1.mixed.refined", "at2.numeric.identity", "at2.numeric.pooled", "at2.numeric.refined"];
  add({ id: "at2.export", at: "AT2", kind: "exchange", op: "export", refmods: exported });
  add({ id: "at2.upstream-resave", at: "AT2", kind: "exchange", op: "upstream-resave", needs: ["at2.export"] });
  add({ id: "at2.reimport", at: "AT2", kind: "exchange", op: "reimport", needs: ["at2.export", "at2.upstream-resave"] });
  add({ id: "at2.legacy", at: "AT2", kind: "import", op: "legacy-fixtures" });
  const community = { id: "at2.community", at: "AT2", kind: "import", op: "community",
    request: { sources: [{ repo: COMMUNITY.repo, revision: COMMUNITY.revision, files: [...COMMUNITY.refmods, ...COMMUNITY.refused] }], scope: "project", projectId: cap("project.id"), licenseAcknowledged: true },
    expect: { imported: COMMUNITY.refmods, refused: COMMUNITY.refused } };
  if (opts.communityLicenseAcknowledged) add(community);
  else notRun(community, "community_license_acknowledged", "the malcolmrey/minimaxh3 licence was not acknowledged for this dispatch");

  // AT3 — the coverage inventory, every render seeded, recorded and face-gated.
  base("at3.base.text-refmod", { refModIds: [refmod(A)] }, { contrastWith: "at3.base.text-only" });
  base("at3.base.image-to-video-refmod", { mode: "image_to_video", sourceAssetId: cap(`asset.${a}.heldOut.0`), refModIds: [refmod(A)] });
  base("at3.base.keyframes-refmod", { mode: "first_last_frame", sourceAssetId: cap(`asset.${a}.heldOut.0`), lastFrameAssetId: cap(`asset.${a}.heldOut.1`), refModIds: [refmod(A)] }, { face: "record" });
  // A continuation renders at the H3-admitted canvas and extends a clip made at that same size (the
  // product refuses a continued clip whose aspect differs from the render's by more than 3%). Only
  // this case: AT4's pre-existing request, pinned by request_sha256, keeps the default render.
  const admitted = h3AdmittedSize(opts.render);
  base("at3.base.continuation-trim-refmod", { mode: "extend_clip", width: admitted.width, height: admitted.height, sourceClipAssetId: cap("asset.media.continuation"), advanced: { steps: opts.render.steps, motionAnchorFrames: 22, trimOverlap: true }, refModIds: [refmod(A)] }, { expectFrames: h3FrameCount(opts.render) - 22 });
  if (opts.lora) base("at3.base.lora-refmod", { loras: [loraRow(opts)], refModIds: [refmod(A)] });
  else notRun({ id: "at3.base.lora-refmod", at: "AT3", kind: "render" }, "request.lora", "no MiniMax-H3 LoRA was named (request.lora: id or file_key)");
  ref("at3.reference.refmods-alone", { refModIds: [refmod(A), refmod(mixed, 0.5)] });
  ref("at3.reference.ref2va-refmod", { referenceAssetIds: [cap(`asset.${a}.heldOut.0`)], sourceClipAssetIds: [cap("asset.media.video")], referenceAudioAssetIds: [cap("asset.media.audio")], refModIds: [refmod(A)] }, { face: "record" });
  ref("at3.reference.audio-refmod-only", { referenceAudioAssetIds: [cap("asset.media.audio")], refModIds: [refmod(A)] });
  if (opts.turbo) ref("at3.reference.turbo-refmod", { loras: [{ id: opts.turbo.id, strength: 1 }], advanced: { steps: opts.turbo.steps }, refModIds: [refmod(A)] });
  else notRun({ id: "at3.reference.turbo-refmod", at: "AT3", kind: "render" }, "request.turbo", "no Ref2VA turbo adapter was named (request.turbo)");
  base("at3.control.zero-strength", { refModIds: [refmod(A, 0)] }, { sameAs: "at3.base.text-only", face: "record" });
  base("at3.control.disabled", {}, { sameAs: "at3.control.zero-strength", face: "record" });
  base("at3.control.fractional", { refModIds: [refmod(A, 0.5)] }, { contrastWith: "at3.base.text-refmod", face: "record" });
  base("at3.control.retention", { refModIds: [refmod(A)], refModComposition: { retention: 0.4 } }, { contrastWith: "at3.base.text-refmod", face: "record" });
  base("at3.control.retention-preset", { refModIds: [refmod(A)], refModComposition: { retention: "attribute_transfer" } }, { sameAs: "at3.control.retention", face: "record" });
  base("at3.control.copies", { refModIds: [refmod(A, 1, { copies: 3 })] }, { contrastWith: "at3.base.text-refmod" });
  // Positive axis values select side b (subject_b), negative side a (the composition fixture rule).
  for (const [tag, value, dominant] of [["positive", 0.6, b], ["negative", -0.6, a]]) {
    add({ id: `at3.control.axis-${tag}`, at: "AT3", kind: "render", score: [a, b], face: `dominant:${dominant}`,
      request: video(opts, { model: BASE_MODEL, mode: "text_to_video", refModIds: [refmod(A, 1, { axis: { axis: "who", side: "a" } }), refmod(B, 1, { axis: { axis: "who", side: "b" } })], refModComposition: { axes: [{ id: "who", value }] } }) });
  }
  add({ id: "at3.control.scramble", at: "AT3", kind: "render", score: [a, b], face: "record", request: video(opts, { model: BASE_MODEL, mode: "text_to_video", refModIds: [refmod(A, 1, { copies: 2 }), refmod(B)], refModComposition: { scrambleSeed: 42 } }) });
  base("at3.control.frame-curve-envelope", { refModIds: [refmod(mixed, 1, { frameCurve: { type: "envelope", direction: "concept_at_start", shape: "linear", value: 1 } })] }, { face: "record" });
  base("at3.control.frame-curve-control-points", { refModIds: [refmod(mixed, 1, { frameCurve: { type: "controlPoints", points: [[0, 0.2], [0.5, 1], [1, 0.2]] } })] }, { face: "record" });
  base("at3.control.frame-curve-per-frame", { refModIds: [refmod(mixed, 1, { frameCurve: cap("curve.perFrame") })] }, { face: "record", perFrameOf: "at1.mixed.refined" });
  base("at3.control.step-curve", { refModIds: [refmod(A)], refModComposition: { stepCurve: { direction: "concept_at_end", shape: "linear", value: 1 } } }, { face: "record" });
  base("at3.control.legacy-curve-preset", { refModIds: [refmod(mixed, 1, { frameCurve: cap("curve.fade_in") })] }, { face: "record", curveImport: { legacyName: "fade_in" } });
  add({ id: "at3.curves.presets", at: "AT3", kind: "curves", refmod: mixed });
  add({ id: "at3.settings.preset-and-replay", at: "AT3", kind: "settings", of: "at3.control.retention" });
  add({ id: "at3.two-character.none", at: "AT3", kind: "render", score: [a, b], face: "record", regions: true, request: video(opts, { model: BASE_MODEL, mode: "text_to_video", prompt: PROMPTS.two }) });
  add({ id: "at3.two-character", at: "AT3", kind: "render", score: [a, b], face: "leakage", regions: true, request: video(opts, { model: BASE_MODEL, mode: "text_to_video", prompt: PROMPTS.two, refModIds: [refmod(A), refmod(B)] }) });
  base("at3.determinism.repeat", { refModIds: [refmod(A)] }, { sameAs: "at3.base.text-refmod" });

  // AT4 — recovery, cancellation, refusals, conditioning isolation, the unchanged pre-existing case.
  add({ id: "at4.batch-recovery", at: "AT4", kind: "lifecycle", op: "batch-kill-worker",
    // Three DISTINCT datasets (the API refuses a dataset listed twice: each dataset makes one RefMod);
    // the third is subject_a's second-half creation set, so two items still share one identity.
    request: { items: [{ datasetId: cap(`dataset.${a}`), name: "sw6062 batch 1" }, { datasetId: cap(`dataset.${b}`), name: "sw6062 batch 2" }, { datasetId: cap(`dataset.${a}_alt`), name: "sw6062 batch 3" }], recipe: recipe("sw6062 batch", "identity"), requestedGpu: cap("env.requestedGpu"), scope: "project" } });
  add({ id: "at4.cancel-before-publication", at: "AT4", kind: "lifecycle", op: "cancel-create",
    request: { inputs: [{ kind: "dataset", datasetId: cap(`dataset.${b}`) }], recipe: recipe("sw6062 cancel", "refined"), requestedGpu: cap("env.requestedGpu"), scope: "project" } });
  add({ id: "at4.malformed", at: "AT4", kind: "refusal", op: "malformed-imports" });
  // The engine's expanded-token ceiling (REFMOD_MAX_EXPANDED_TOKENS = 429,408): one imported
  // synthetic [24, 16, 128, 128] RefMod (65,536 tokens) at 7 copies is 458,752 tokens.
  add({ id: "at4.token-overflow", at: "AT4", kind: "refusal", op: "token-overflow", request: video(opts, { model: BASE_MODEL, mode: "text_to_video", refModIds: [{ id: cap("oversized.refModId"), strength: 1, options: { copies: 7 } }] }) });
  base("at4.sequential.with", { refModIds: [refmod(A)] }, { at: "AT4" });
  base("at4.sequential.without", {}, { at: "AT4", sameAs: "at3.base.text-only", needs: ["at4.sequential.with"], face: "record" });
  const preexisting = { id: PREEXISTING_CASE_ID, at: "AT4", kind: "render", score: [a], face: "record",
    request: opts.lora ? preexistingRefLoraRequest(opts, a) : undefined,
    baselineSha256: opts.preexistingBaseline?.sha256, baselineRequestSha256: opts.preexistingBaseline?.request_sha256 };
  if (opts.lora && opts.preexistingBaseline) add(preexisting);
  else notRun(preexisting, opts.lora ? "request.preexisting_baseline" : "request.lora", opts.lora ? "no pre-feature output digest was given to compare against (request.preexisting_baseline)" : "no MiniMax-H3 LoRA was named (request.lora: id or file_key)");

  return { planId: PLAN_ID, backend, subjects: [a, b], options: opts, cases };
}

/**
 * `request.scope: "creation"` re-checks RefMod extraction alone, after a change that only touches
 * it: the export the ComfyUI extraction compares, and what that export needs. Every other case is
 * recorded as not run, so the receipt cannot pass for a full campaign.
 *
 * `request.scope: "cases"` re-runs the cases `request.cases` names, with what they depend on, after
 * a campaign that left only those open. The rest is recorded as not run in the same way.
 */
export function applyScope(plan) {
  const { scope } = plan.options;
  if (scope === "full") return plan;
  const ids = new Set(plan.cases.map((c) => c.id)), keep = new Set();
  const visit = (id) => { if (!keep.has(id)) { keep.add(id); caseDependencies(plan.cases.find((c) => c.id === id), ids).forEach(visit); } };
  if (scope === "cases") {
    for (const id of plan.options.cases) {
      const c = plan.cases.find((x) => x.id === id);
      assert.ok(c, `request.cases: no case ${id} in this plan`);
      assert.ok(c.required !== false, `request.cases: ${id} needs ${c.gate}`);
      visit(id);
    }
  } else plan.cases.filter((c) => c.kind === "comfy-extract" || c.id === "at2.export").forEach((c) => visit(c.id));
  const reason = scope === "cases" ? 'request.scope "cases" runs the named cases and their dependencies only' : 'request.scope "creation" runs RefMod extraction only';
  return { ...plan, cases: plan.cases.map((c) => keep.has(c.id) ? c : { ...c, required: false, gate: "request.scope", skipReason: reason }) };
}

/**
 * The optional ComfyUI reference lane (CUDA, dispatched separately after the campaign on the same
 * runner): numeric extraction parity against upstream extract_mod.py on the AT2 numeric inputs, and
 * the same seeded renders through the reference workflow, face-scored against the campaign's own.
 */
export function buildComfyPlan(backend, selection, options) {
  const plan = buildCasePlan(backend, selection, options);
  const cases = [];
  for (const mode of ["identity", "pooled", "refined"]) cases.push({ id: `comfy.extract.${mode}`, at: "AT2", kind: "comfy-extract", of: `at2.numeric.${mode}`, mode, required: true, backend });
  for (const id of ["at3.base.text-refmod", "at3.two-character"]) {
    const c = plan.cases.find((x) => x.id === id);
    cases.push({ ...c, id: `comfy.${id}`, kind: "comfy-render", of: id, required: true,
      refmodFiles: c.request.refModIds.map((r) => `app_${r.id.$cap.replace(/\.refModId$/, "").replace(/[^a-z0-9]/gi, "_")}_strip.safetensors`) });
  }
  return { ...plan, cases };
}

// Capture heads the setup case produces; `env` and `adapters` exist before any case runs, and
// `curve` / `oversized` are produced inside the case that uses them.
const SETUP_HEADS = new Set(["project", "dataset", "asset"]);

/**
 * The earlier cases `c` cannot run without: the setup case for project/dataset/asset captures,
 * every case a capture, `refmods` list, `refmod`, `needs`, `of`, `sameAs`, `contrastWith`,
 * `baseline` or `perFrameOf` names, limited to `ids` (the cases in this receipt). A case whose
 * dependency did not pass is reported `blocked` with that id instead of failing on its absence.
 */
export function caseDependencies(c, ids) {
  const deps = new Set();
  const byCapture = (ref) => {
    const head = ref.split(".")[0];
    if (SETUP_HEADS.has(head)) return deps.add("at1.setup");
    const owner = [...ids].filter((id) => ref.startsWith(`${id}.`)).sort((x, y) => y.length - x.length)[0];
    if (owner) deps.add(owner);
  };
  const walk = (value) => {
    if (Array.isArray(value)) return value.forEach(walk);
    if (!value || typeof value !== "object") return;
    if ("$cap" in value) return byCapture(value.$cap);
    Object.values(value).forEach(walk);
  };
  if (c.kind !== "setup") deps.add("at1.setup");
  walk(c.request);
  if (typeof c.refmod === "string") byCapture(c.refmod);
  for (const id of [...(c.refmods ?? []), ...(c.needs ?? []), c.of, c.sameAs, c.contrastWith, c.baseline, c.perFrameOf]) if (id) deps.add(id);
  deps.delete(c.id);
  return [...deps].filter((id) => ids.has(id)).sort();
}

/** Structural checks the preflight runs on a built plan. */
export function validatePlan(plan) {
  const ids = new Set();
  for (const c of plan.cases) {
    assert.ok(!ids.has(c.id), `duplicate case ${c.id}`); ids.add(c.id);
    assert.ok(ACCEPTANCE_TESTS.includes(c.at), `${c.id}: unknown acceptance test ${c.at}`);
    if (c.required === false) assert.ok(c.gate, `${c.id}: an optional case must name the input that enables it`);
    if (c.kind === "render" && c.required !== false) {
      assert.ok(c.request?.model && c.request?.mode, `${c.id}: render without a model/mode`);
      assert.ok(c.face, `${c.id}: render without a face gate`);
      if (c.face === "identity") assert.ok(c.baseline, `${c.id}: identity gate without a no-RefMod baseline`);
    }
  }
  for (const at of ACCEPTANCE_TESTS) assert.ok(plan.cases.some((c) => c.at === at && c.required !== false), `${at} has no required case`);
  const setup = new Set(["project", "env", "dataset", "asset", "curve", "oversized", "adapters"]);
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
  const index = (id) => plan.cases.findIndex((x) => x.id === id);
  for (const c of plan.cases) {
    walk(c.request, c); seen.add(c.id);
    for (const key of ["sameAs", "contrastWith", "baseline", "of", "perFrameOf"]) {
      if (c[key] && !c.kind.startsWith("comfy")) assert.ok(index(c[key]) >= 0 && index(c[key]) < index(c.id), `${c.id}: ${key} ${c[key]} is not an earlier case`);
    }
  }
  return { cases: plan.cases.length, required: plan.cases.filter((c) => c.required !== false).length, notRun: plan.cases.filter((c) => c.required === false).map((c) => c.id) };
}

/** Dispatch identity checks shared by preflight and the campaign. */
export function validateDispatch({ sceneworksSha, inferenceSha, backend, expectedRunner, runnerName }) {
  assert.match(sceneworksSha ?? "", SHA, "sceneworks_sha must be a 40-hex commit");
  assert.match(inferenceSha ?? "", SHA, "inference_sha must be a 40-hex commit");
  assert.ok(BACKENDS[backend], "backend must be mlx or cuda");
  assert.ok(typeof expectedRunner === "string" && expectedRunner, "expected_runner is required (MLX: nax-macos, or any)");
  // Assert the landed runner only where a unique label pins it: a named CUDA listener, or the Mac
  // whose unique label routes it. An unpinned MLX request accepts either Mac and records which ran.
  const pinned = backend === "cuda" || Boolean(BACKENDS.mlx.pinLabels[expectedRunner]);
  if (backend === "mlx") assert.ok(expectedRunner === "any" || pinned, `MLX expected_runner must be "any" or one of ${Object.keys(BACKENDS.mlx.pinLabels).join(", ")} (a Mac with a unique label)`);
  if (pinned && runnerName) assert.equal(runnerName, expectedRunner, "this job landed on a runner other than expected_runner");
  return { pinned };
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
    schema_version: 2, kind: "h3_refmod_terminal", plan_id: PLAN_ID, phase, status: "running",
    identity: { backend, sceneworks_sha: sceneworksSha, inference_sha: inferenceSha, expected_runner: expectedRunner, runner_name: runnerName ?? null, runner_labels: BACKENDS[backend]?.labels ?? [] },
    subjects: plan.subjects,
    started_at: new Date().toISOString(),
    personal_media_policy: "person keys are pseudonymized (subject_a, subject_b); the selection images and every artifact derived from them stay on the runner; the uploaded evidence carries hashes, settings, ids and scores only",
    gate_rules: {
      identity: "face detected in >= 2 of first/middle/last frames AND mean identity score − the no-RefMod baseline render's (same prompt/seed) >= thresholds.identityMargin",
      leakage: "two-character scene: left half scores subject_a above subject_b and right half subject_b above subject_a, each by >= thresholds.leakageMargin",
      dominant: "the named subject's mean score exceeds the other's",
      comfy: "identity: SceneWorks and the ComfyUI reference both pass the identity gate over the no-RefMod baseline and the SceneWorks mean is at most thresholds.comfyScoreTolerance below the reference's; two-character: each half's own-minus-other margin is at most comfyScoreTolerance below the reference's (both sides scored)",
      threshold_source: "initial campaign values (DEFAULT_THRESHOLDS in scripts/h3-refmod-terminal-plan.mjs) or the dispatch request's thresholds; measured values are recorded beside them",
      thresholds: plan.options.thresholds,
    },
    cases: plan.cases.map((c) => ({ id: c.id, at: c.at, kind: c.kind, required: c.required !== false, status: c.required === false ? "not_run" : "pending", ...(c.skipReason ? { reason: c.skipReason } : {}), ...(c.gate ? { gate: c.gate } : {}) })),
  };
}

/**
 * Look up a capture path. Case ids contain dots (`at1.identity.subject_a`), so the head is the
 * LONGEST captures key the path starts with, then the rest is walked by `.`.
 */
export function lookupCapture(captures, ref) {
  const key = Object.keys(captures ?? {}).filter((k) => ref === k || ref.startsWith(`${k}.`)).sort((a, b) => b.length - a.length)[0];
  if (key === undefined) return undefined;
  const rest = ref.slice(key.length + 1);
  return (rest ? rest.split(".") : []).reduce((node, part) => (node == null ? undefined : node[part]), captures[key]);
}

/** The case that produces capture `ref`: the setup case for its heads, else the longest case-id prefix. */
export function captureProducer(ref, ids) {
  if (SETUP_HEADS.has(ref.split(".")[0])) return ids.has("at1.setup") ? "at1.setup" : null;
  return [...ids].filter((id) => ref.startsWith(`${id}.`)).sort((a, b) => b.length - a.length)[0] ?? null;
}

/** Resolve `{"$cap": "a.b.c"}` references against the captures map; refuse any that is unresolved. */
export function resolveCaptures(value, captures) {
  if (Array.isArray(value)) return value.map((v) => resolveCaptures(v, captures));
  if (!value || typeof value !== "object") return value;
  if ("$cap" in value) {
    const found = lookupCapture(captures, value.$cap);
    if (found === undefined) throw Object.assign(new Error(`unresolved capture ${value.$cap}`), { capture: value.$cap });
    return found;
  }
  return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, resolveCaptures(v, captures)]));
}

/** Hold a render's face scores to its gate. Returns {gate, passed, detail}. */
export function faceVerdict(c, scores, baselineScores, thresholds) {
  const mean = (subject, s = scores) => s?.[subject]?.mean ?? null;
  if (!c.face || c.face === "record") return { gate: "record", passed: true, detail: "scored, not gated" };
  if (c.face === "identity") {
    const [subject] = c.score;
    const detected = Object.values(scores?.[subject]?.frames ?? {}).filter((f) => f.detected).length;
    const now = mean(subject), before = mean(subject, baselineScores);
    const margin = now !== null && before !== null ? now - before : null;
    const passed = detected >= 2 && margin !== null && margin >= thresholds.identityMargin;
    return { gate: "identity", passed, detail: { detected_frames: detected, score: now, baseline_score: before, margin, required_margin: thresholds.identityMargin } };
  }
  if (c.face === "leakage") {
    const [a, b] = c.score;
    const left = scores?.regions?.left ?? {}, right = scores?.regions?.right ?? {};
    const own = [(left[a] ?? -1) - (left[b] ?? 1), (right[b] ?? -1) - (right[a] ?? 1)];
    const passed = own.every((d) => d >= thresholds.leakageMargin);
    return { gate: "leakage", passed, detail: { left, right, own_minus_other: own, required_margin: thresholds.leakageMargin } };
  }
  if (c.face.startsWith("dominant:")) {
    const winner = c.face.slice("dominant:".length), loser = c.score.find((s) => s !== winner);
    const passed = mean(winner) !== null && mean(loser) !== null && mean(winner) > mean(loser);
    return { gate: c.face, passed, detail: { [winner]: mean(winner), [loser]: mean(loser) } };
  }
  throw new Error(`${c.id}: unknown face gate ${c.face}`);
}

/**
 * AT3's comparison with the reference workflow. Better than the reference is never a failure.
 * Identity: both renders must show the RefMod at work (the ordinary identity gate over the same
 * no-RefMod baseline) and SceneWorks must not retain less than the reference, within tolerance.
 * Two characters: face scoring sees only the largest face of a frame, so only the half-frame
 * regions separate the subjects; neither half may leak more than the reference, within tolerance.
 */
export function comfyVerdict(cs, ours, reference, baselineScores, thresholds) {
  const tolerance = thresholds.comfyScoreTolerance;
  if (cs.regions) {
    const [a, b] = cs.score;
    const complete = [ours, reference].every((s) => ["left", "right"].every((side) => [a, b].every((x) => typeof s?.regions?.[side]?.[x] === "number")));
    const sceneworks = faceVerdict({ ...cs, face: "leakage" }, ours, null, thresholds).detail, theirs = faceVerdict({ ...cs, face: "leakage" }, reference, null, thresholds).detail;
    const passed = complete && sceneworks.own_minus_other.every((d, i) => d >= theirs.own_minus_other[i] - tolerance);
    return { gate: "comfy-leakage", passed, detail: { sceneworks, reference: theirs, every_region_scored: complete, tolerance } };
  }
  const judge = (s) => faceVerdict({ ...cs, face: "identity" }, s, baselineScores, thresholds);
  const sceneworks = judge(ours), theirs = judge(reference);
  const passed = sceneworks.passed && theirs.passed && sceneworks.detail.score >= theirs.detail.score - tolerance;
  return { gate: "comfy-identity", passed, detail: { sceneworks, reference: theirs, tolerance } };
}

/** The comparison is only meaningful against the campaign it reuses: same backend, people, commit of the engine and settings. */
export function assertSameCampaign(receipt, { backend, selectionSha256, inferenceSha, options }) {
  assert.equal(receipt.status, "passed", "the campaign in campaign_run_dir did not pass");
  assert.equal(receipt.identity?.backend, backend, "campaign_run_dir holds another backend's campaign");
  assert.equal(receipt.identity?.inference_sha, inferenceSha, "campaign_run_dir ran another inference commit");
  assert.equal(receipt.preflight?.selection?.manifest_sha256, selectionSha256, "campaign_run_dir used another selection manifest");
  assert.equal(receipt.preflight?.options?.scope ?? "full", options.scope ?? "full", "campaign_run_dir ran another scope");
  assert.deepEqual(receipt.preflight?.options?.render, options.render, "campaign_run_dir rendered with other settings");
}

/** The final verdict: every required case passed; optional cases are reported, never counted. */
export function verdict(receipt) {
  const required = receipt.cases.filter((c) => c.required);
  const failed = required.filter((c) => c.status !== "passed").map((c) => `${c.id}: ${c.status}${c.error ? ` (${c.error})` : ""}`);
  return { status: failed.length ? "failed" : "passed", failed, not_run: receipt.cases.filter((c) => c.status === "not_run").map((c) => c.id) };
}
