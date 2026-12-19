// SW-6062 (feature SW-F281): the app-level driver of the ONE terminal real-weight RefMod campaign.
//
//   node scripts/h3-refmod-terminal.mjs preflight        metadata only: dispatch identity, runner,
//                                                        pins, asset hashes, case plan, receipt schema
//   node scripts/h3-refmod-terminal.mjs campaign         build the owned API + worker, run the plan
//   node scripts/h3-refmod-terminal.mjs comfy-reference  the optional ComfyUI reference lane, run on
//                                                        the campaign's own run directory
//   node scripts/h3-refmod-terminal.mjs baseline         AT4's pre-feature digest: build the app from
//                                                        the baseline checkout beside this one
//                                                        (../baseline, WITHOUT RefMods), render only
//                                                        at4.preexisting-ref-lora, write baseline.json
//
// Inputs (the reusable workflow sets them; none of them is a personal value):
//   H3RM_BACKEND (mlx|cuda), H3RM_SCENEWORKS_SHA, H3RM_INFERENCE_SHA, H3RM_EXPECTED_RUNNER,
//   H3RM_ASSET_CONFIG (runner-local JSON {asset_root, selection, lora_files}: the PRIVATE asset
//   location, and `lora_files` = {"<file_key>": "<path>"} naming LoRA files by a non-personal key),
//   H3RM_REQUEST (JSON options, see normalizeOptions), H3RM_WORK (runner-local run directory: app
//   state, media, renders, exports, captures — NEVER uploaded), H3RM_EVIDENCE (the uploaded JSON
//   evidence directory), H3RM_MODEL_LIBRARY, H3RM_INFERENCE_CHECKOUT, H3RM_UPSTREAM_PYTHON,
//   and for comfy-reference: H3RM_CAMPAIGN_DIR (the campaign's run directory) plus request.comfy =
//   {url, python, node_dir, vae, refmods_dir} (the operator-provisioned ComfyUI install on the runner;
//   the workflow it renders is tests/fixtures/h3-refmod-acceptance/comfy-reference-workflow.json).
//
// Personal media policy: person keys become subject_a/subject_b (plan module); the asset location is
// read from a runner-local config and masked by the workflow; images, RefMods, renders, frames and
// exports stay under H3RM_WORK; the evidence directory is JSON only and the driver refuses to finish
// if a media or tensor file, a real person key or the asset location appears in it.
import assert from "node:assert/strict";
import { execFile as execFileCallback, spawn, spawnSync } from "node:child_process";
import { copyFile, mkdir, open, readFile, readdir, rename, rm, stat, writeFile } from "node:fs/promises";
import http from "node:http";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import {
  BACKENDS, COMMUNITY, FILE_KEY, PREEXISTING_CASE_ID, captureProducer, caseDependencies, h3AdmittedSize, assertPins, preexistingRefLoraRequest, requestDigest, applyScope, buildCasePlan, buildComfyPlan, assertSameCampaign, comfyVerdict, faceVerdict, normalizeOptions, parseSelection,
  receiptSkeleton, resolveCaptures, validateDispatch, validatePlan, validateSchema, verdict, verifySelection, h3FrameCount,
} from "./h3-refmod-terminal-plan.mjs";
import { enterMacMetalExecution, metalChildOptions } from "./lib/apple-metal-execution-lock.mjs";
import { bindMetallib } from "./ci/memory-catalog/bind-metallib.mjs";
import { cargoBinary, cargoBuildEnv, cargoTargetDir } from "./lib/cargo-target-dir.mjs";
import { fileSha256, sha256 } from "./lib/file-sha256.mjs";

const execFile = promisify(execFileCallback);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const FIXTURES = path.join(ROOT, "tests", "fixtures", "h3-refmod-acceptance");
const PORT = 17962;
/**
 * Runs the inference repo's refmod_upstream_exchange.py with its `load_upstream_core` replaced by
 * one that registers core.py in sys.modules before executing it (same sha256 check). Without that,
 * Python 3.12's dataclass processing of core.py (postponed annotations) looks the module up in
 * sys.modules, finds None and raises, so the harness exits before writing upstream_resave.json.
 * argv: <harness> <phase> --work <dir>.
 */
export const UPSTREAM_HARNESS_SHIM = [
  "import importlib.util, sys",
  "spec = importlib.util.spec_from_file_location('refmod_upstream_exchange', sys.argv[1])",
  "h = importlib.util.module_from_spec(spec); sys.modules[spec.name] = h; spec.loader.exec_module(h)",
  "def load_upstream_core(work):",
  "    core = work / 'upstream' / 'core.py'",
  "    if h.sha256_file(core) != h.UPSTREAM_CORE_SHA256:",
  "        raise h.ExchangeError('upstream core.py does not match the frozen commit')",
  "    s = importlib.util.spec_from_file_location('h3refmod_upstream_core', core)",
  "    m = importlib.util.module_from_spec(s); sys.modules[s.name] = m; s.loader.exec_module(m)",
  "    return m",
  "h.load_upstream_core = load_upstream_core",
  "sys.exit(h.main(sys.argv[2:]))",
].join("\n");
// crates/sceneworks-core/src/refmod/portable.rs REFMOD_MAX_NAME_CHARS.
const REFMOD_MAX_NAME_CHARS = 120;
/**
 * How `actual` relates to `base` under the product's `unique_refmod_name`: "same" when equal,
 * "suffix N" when it is the rule's candidate `<stem truncated to fit> (N)` for some N >= 2, else null.
 */
export function uniqueNameForm(actual, base) {
  if (typeof actual !== "string" || typeof base !== "string") return null;
  if (actual === base) return "same";
  const match = actual.match(/ \((\d+)\)$/);
  if (!match || Number(match[1]) < 2) return null;
  const suffix = ` (${match[1]})`;
  const stem = [...base].slice(0, REFMOD_MAX_NAME_CHARS - [...suffix].length).join("").trimEnd();
  return actual === `${stem}${suffix}` ? `suffix ${match[1]}` : null;
}
// Job types that route by another type's capability (crates/sceneworks-core/src/jobs_store.rs
// `required_capability`); every other job routes by the capability named like its type.
const CLAIM_CAPABILITY = Object.freeze({ ref_mod_batch_create: "ref_mod_create", control_training: "lora_train", dataset_subject_mask: "image_segment" });
/** A wait's fatal error for a job that ended in a state the wait was not for. */
export function jobEndedError(label, job) {
  const detail = job.error ?? job.message ?? "";
  return Object.assign(new Error(`${label}: job ${job.id} reached ${job.status} instead${detail ? `: ${stripPaths(String(detail))}` : ""}`), { fatal: true });
}
// contracts.rs JobStatus: the states a job never leaves (`interrupted` included: retry makes a new job).
export const TERMINAL_JOB_STATUSES = Object.freeze(["completed", "failed", "canceled", "interrupted"]);
const MEDIA_EXT = /\.(png|jpe?g|gif|webp|mp4|mov|webm|wav|mp3|safetensors)$/i;
const expandHome = (p) => (p && p.startsWith("~/") ? path.join(os.homedir(), p.slice(2)) : p); // dev-host: allow-path user-supplied path (the operator config and its entries)

/**
 * Read the runner-local private asset config: {asset_root, selection?, lora_files?}. Never logged.
 * `lora_files` maps a short, non-personal key (the request's `lora.file_key`) to a LoRA file on this
 * runner, so the public request never carries a path.
 */
export async function readAssetConfig(file, { readFileImpl = readFile } = {}) {
  assert.ok(file, "H3RM_ASSET_CONFIG is required: the runner-local file naming the private asset copy");
  let raw;
  try { raw = await readFileImpl(expandHome(file), "utf8"); } catch (error) { throw new Error(`no private asset config on this runner (${error.code ?? "unreadable"}): place the operator's copy of the selected images on this runner and write the config the workflow names. The campaign never downloads personal images.`); }
  const config = JSON.parse(raw);
  assert.ok(typeof config.asset_root === "string" && config.asset_root, "the private asset config needs asset_root");
  const assetRoot = expandHome(config.asset_root);
  const loraFiles = {};
  if (config.lora_files !== undefined) {
    assert.ok(config.lora_files && typeof config.lora_files === "object" && !Array.isArray(config.lora_files), "the private asset config's lora_files must be an object of {file_key: path}");
    for (const [key, file] of Object.entries(config.lora_files)) {
      assert.match(key, FILE_KEY, "each lora_files key must be a short label (letters, digits, _ or -)");
      assert.ok(typeof file === "string" && file, `lora_files.${key} must name a file`);
      loraFiles[key] = expandHome(file);
    }
  }
  return { assetRoot, selectionPath: expandHome(config.selection || path.join(assetRoot, "selection.json")), loraFiles };
}

/** Read and check every input that does not need a model. Shared by preflight and the campaign. */
export async function loadInputs(env, { readFileImpl = readFile, platform = process.platform } = {}) {
  const backend = env.H3RM_BACKEND;
  const dispatch = { sceneworksSha: env.H3RM_SCENEWORKS_SHA, inferenceSha: env.H3RM_INFERENCE_SHA, backend, expectedRunner: env.H3RM_EXPECTED_RUNNER, runnerName: env.RUNNER_NAME };
  const { pinned } = validateDispatch(dispatch);
  if (env.RUNNER_NAME) assert.equal(platform === "darwin" ? "mlx" : "cuda", backend, `a ${platform} runner cannot run the ${backend} lane`);
  const { assetRoot, selectionPath, loraFiles } = await readAssetConfig(env.H3RM_ASSET_CONFIG, { readFileImpl });
  let raw;
  try { raw = await readFileImpl(selectionPath, "utf8"); } catch (error) { throw new Error(`the selection manifest named by the private asset config is missing (${error.code ?? "unreadable"})`); }
  const selection = parseSelection(JSON.parse(raw));
  const verified = await verifySelection(selection, assetRoot, { read: readFileImpl });
  const request = JSON.parse(env.H3RM_REQUEST || "{}");
  const options = normalizeOptions(request, backend);
  const loraFile = options.lora?.file_key ? await readLoraFile(options.lora.file_key, loraFiles, { readFileImpl }) : null;
  const baselineDir = env.H3RM_PHASE !== "baseline" ? baselineRunDir(env) : null;
  const baselineRun = baselineDir ? await readBaselineRun(baselineDir, env, { options, backend, loraFile, selection }, { readFileImpl }) : null;
  return { dispatch, pinned, backend, assetRoot, selectionPath, selectionRaw: raw, selection, verified, options, request, loraFiles, loraFile, baselineRun, baselineDir };
}

// The baseline phase's runner-local record and its first render, inside its run directory.
export const BASELINE_RECORD = "baseline.json";
export const BASELINE_RENDERS = ["at4-baseline-0.mp4", "at4-baseline-1.mp4"];

/**
 * The baseline run directory a campaign compares AT4 with. The workflow passes only the baseline's
 * run id (`baseline_run`: "<run id>-<attempt>"); the directory is derived on the runner, beside this
 * run's own directory under work_root, exactly as the baseline phase named it. H3RM_BASELINE_RUN_DIR
 * is a local-only override (never set by the workflow).
 */
export function baselineRunDir(env) {
  if (env.H3RM_BASELINE_RUN) {
    assert.match(env.H3RM_BASELINE_RUN, /^[0-9]+-[0-9]+$/, "baseline_run must be the baseline's \"<run id>-<attempt>\"");
    assert.ok(env.H3RM_WORK, "baseline_run needs H3RM_WORK to find work_root");
    return path.join(path.dirname(path.resolve(env.H3RM_WORK)), `${env.H3RM_BASELINE_RUN}-baseline`);
  }
  return env.H3RM_BASELINE_RUN_DIR || null;
}

/** The inputs AT4 renders from: the LoRA file's digest and the reference image's (selection manifest). */
export function preexistingInputs({ options, loraFile, selection }) {
  const [subject] = selection.subjects;
  return { lora_file_sha256: options.lora?.file_key ? loraFile.sha256 : null, lora_id: options.lora?.file_key ? null : options.lora?.id ?? null, reference_image: `${subject} held_out[0]`, reference_image_sha256: selection.persons[subject].heldOut[0].sha256 };
}

/**
 * Read a baseline run directory (runner-local) for AT4. It must come from a passed baseline of this
 * backend on THIS runner, rendered from the same LoRA file and reference image, and its first render
 * must still be there with its recorded digest. Its first render's digest and request digest become
 * `preexisting_baseline` (an explicit request value must agree), so the plan enables AT4 and the
 * campaign refuses a different request. Errors name the input, never a path.
 */
export async function readBaselineRun(dir, env, { options, backend, loraFile, selection }, { readFileImpl = readFile } = {}) {
  let record;
  try { record = JSON.parse(await readFileImpl(path.join(dir, BASELINE_RECORD), "utf8")); } catch (error) { throw new Error(`the baseline run directory holds no ${BASELINE_RECORD} from a baseline run on this runner (${error.code ?? "unreadable"})`); }
  assert.equal(record.case_id, PREEXISTING_CASE_ID, `the baseline run's ${BASELINE_RECORD} is not an AT4 baseline`);
  assert.equal(record.status, "passed", `the baseline run did not pass (${record.status})`);
  assert.equal(record.backend, backend, `the baseline ran on the ${record.backend} lane, not ${backend}`);
  assert.equal(env.RUNNER_NAME ?? null, record.runner ?? null, `the campaign must run on the baseline's runner (${record.runner ?? "unrecorded"}), not ${env.RUNNER_NAME ?? "an unnamed runner"}`);
  const ours = preexistingInputs({ options, loraFile, selection });
  const theirs = record.inputs ?? {};
  if (ours.lora_file_sha256 !== null || theirs.lora_file_sha256) assert.equal(theirs.lora_file_sha256 ?? null, ours.lora_file_sha256, `the baseline rendered a different LoRA file (lora_files.${options.lora?.file_key ?? "?"} sha256 ${ours.lora_file_sha256} vs the baseline's ${theirs.lora_file_sha256 ?? "none"})`);
  assert.equal(theirs.reference_image_sha256 ?? null, ours.reference_image_sha256, `the baseline rendered a different reference image (${ours.reference_image} in the selection manifest differs from the baseline's)`);
  const [first] = record.outputs ?? [];
  assert.ok(first?.sha256 && record.baseline_repeat, "the baseline record carries no first render or repeat measurement");
  const file = path.join(dir, BASELINE_RENDERS[0]);
  let digest;
  try { digest = await fileSha256(file); } catch (error) { throw new Error(`the baseline run's first render ${BASELINE_RENDERS[0]} is missing (${error.code ?? "unreadable"})`); }
  assert.equal(digest, first.sha256, `the baseline run's first render ${BASELINE_RENDERS[0]} was altered: sha256 ${digest}, recorded ${first.sha256}`);
  const given = options.preexistingBaseline;
  if (given?.sha256) assert.equal(given.sha256, first.sha256, "request.preexisting_baseline.sha256 disagrees with the baseline run's first render");
  if (given?.request_sha256) assert.equal(given.request_sha256, record.request_sha256, "request.preexisting_baseline.request_sha256 disagrees with the baseline run");
  options.preexistingBaseline = { ...(given ?? {}), sha256: first.sha256, request_sha256: record.request_sha256 };
  return { dir, file, sha256: first.sha256, request_sha256: record.request_sha256, repeat: record.baseline_repeat, inputs: theirs, baseline_sceneworks_sha: record.baseline_sceneworks_sha, inference_sha: record.inference_sha, runner: record.runner ?? null };
}

/**
 * AT4's verdict, by the campaign's own determinism standard (`at3.determinism.repeat`): the same
 * request (request_sha256), and either the baseline's bytes or a mean |Δ| (clipDelta, every frame
 * at 64x36) to the baseline's FIRST render within thresholds.sameMax. A baseline whose own repeat
 * already exceeds that threshold is non-reproducible, and the case fails. Throws with the numbers.
 */
export async function judgePreexisting(cs, output, { baselineRun, thresholds, clipDeltaImpl = clipDelta }) {
  const threshold = thresholds.sameMax;
  const record = {
    expected_sha256: cs.baselineSha256, actual_sha256: output.sha256, byte_equal: cs.baselineSha256 === output.sha256,
    request_sha256: requestDigest(cs.request), expected_request_sha256: cs.baselineRequestSha256 ?? null,
    threshold, threshold_source: "thresholds.sameMax (the at3.determinism.repeat standard)",
    baseline_repeat: baselineRun?.repeat ?? null, mean_abs_delta: null, passed: false,
  };
  const fail = (why) => Object.assign(new Error(`${cs.id}: ${why}`), { record });
  if (cs.baselineRequestSha256 && record.request_sha256 !== cs.baselineRequestSha256) throw fail(`this request differs from the one the baseline rendered (request_sha256 ${record.request_sha256} vs ${cs.baselineRequestSha256})`);
  if (baselineRun && !(baselineRun.repeat.mean_abs_delta <= threshold)) throw fail(`the baseline is not reproducible: its own repeat differs by ${baselineRun.repeat.mean_abs_delta} > ${threshold}`);
  if (record.byte_equal) return Object.assign(record, { passed: true, mean_abs_delta: 0 });
  if (!baselineRun) throw fail(`the render's sha256 ${output.sha256} differs from the baseline's ${cs.baselineSha256}, and without baseline_run the pixel difference cannot be measured`);
  record.mean_abs_delta = await clipDeltaImpl(output.file, baselineRun.file);
  if (!(record.mean_abs_delta <= threshold)) throw fail(`differs from the baseline's first render by ${record.mean_abs_delta.toFixed(3)} > ${threshold} (baseline repeat ${baselineRun.repeat.mean_abs_delta}, byte_equal false)`);
  return Object.assign(record, { passed: true });
}

/**
 * Resolve `request.lora.file_key` through the private config and check the file without an app:
 * it exists and is a safetensors file with at least one tensor. Errors name the key, never the path.
 */
export async function readLoraFile(key, loraFiles, { readFileImpl = readFile } = {}) {
  const file = loraFiles?.[key];
  assert.ok(file, `request.lora.file_key "${key}" is not in this runner's private config: add "lora_files": {"${key}": "<path to the .safetensors>"} to it`);
  let bytes;
  try { bytes = await readFileImpl(file); } catch (error) { throw new Error(`the LoRA file lora_files.${key} is missing on this runner (${error.code ?? "unreadable"}): copy it there or fix the private config`); }
  const tensors = safetensorsTensorCount(bytes);
  assert.ok(tensors > 0, `the LoRA file lora_files.${key} is not a safetensors file with tensors`);
  return { key, path: file, sha256: sha256(bytes), bytes: bytes.length, tensors };
}

function safetensorsTensorCount(buf) {
  if (!Buffer.isBuffer(buf) || buf.length < 8) return 0;
  const n = Number(buf.readBigUInt64LE(0));
  if (n <= 0 || 8 + n > buf.length) return 0;
  try { return Object.keys(JSON.parse(buf.subarray(8, 8 + n).toString("utf8"))).filter((k) => k !== "__metadata__").length; } catch { return 0; }
}

/** Values that must never reach the evidence: the asset location and the manifest's real keys. */
export function privateValues(inputs, runnerPaths = []) {
  const keys = Object.keys(JSON.parse(inputs.selectionRaw).persons ?? {});
  // Runner-local directories (run dirs, the baseline run dir and checkout) are not personal, but they
  // name the runner's home: no uploaded file needs them, so a leak is refused like the others.
  return [inputs.assetRoot, inputs.selectionPath, ...keys, ...Object.values(inputs.loraFiles ?? {}), inputs.baselineDir, ...runnerPaths.map((p) => p && path.resolve(p))].filter((v) => typeof v === "string" && v.length >= 3);
}

export async function preflight(env, deps = {}) {
  const evidence = env.H3RM_EVIDENCE;
  assert.ok(evidence, "H3RM_EVIDENCE is required");
  await mkdir(evidence, { recursive: true });
  const inputs = await loadInputs(env, deps);
  const full = buildCasePlan(inputs.backend, inputs.selection, inputs.options);
  const planCheck = validatePlan(full);
  const plan = applyScope(env.H3RM_PHASE === "comfy-reference" ? buildComfyPlan(inputs.backend, inputs.selection, inputs.options) : full);
  const receipt = receiptSkeleton({ phase: env.H3RM_PHASE === "comfy-reference" ? "comfy-reference" : "preflight", ...inputs.dispatch, plan });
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
  if (env.H3RM_PHASE === "campaign") assert.ok(env.H3RM_INFERENCE_CHECKOUT && env.H3RM_UPSTREAM_PYTHON, "AT2's upstream re-save needs H3RM_INFERENCE_CHECKOUT and H3RM_UPSTREAM_PYTHON");
  if (env.H3RM_PHASE === "baseline") {
    await baselineCheckout(env, deps);
    assert.match(env.H3RM_BASELINE_SCENEWORKS_SHA ?? "", /^[0-9a-f]{40}$/, "baseline_sceneworks_sha must be a 40-hex SceneWorks commit without RefMods");
    assert.notEqual(env.H3RM_BASELINE_SCENEWORKS_SHA, inputs.dispatch.sceneworksSha, "baseline_sceneworks_sha must not be the feature commit");
    assert.ok(inputs.options.lora, `the baseline renders ${PREEXISTING_CASE_ID}, which needs request.lora (id or file_key)`);
  }
  if (env.H3RM_PHASE === "comfy-reference") {
    assert.ok(env.H3RM_CAMPAIGN_DIR, "comfy-reference needs campaign_run_dir: the campaign's run directory on this runner");
    for (const key of ["url", "python", "node_dir", "vae", "refmods_dir"]) assert.ok(inputs.request.comfy?.[key], `comfy-reference needs request.comfy.${key}`);
  }
  receipt.status = "passed";
  receipt.preflight = {
    runner: { name: env.RUNNER_NAME ?? null, pinned: inputs.pinned },
    selection: { manifest_sha256: sha256(Buffer.from(inputs.selectionRaw)), subjects: inputs.selection.subjects, files_verified: inputs.verified },
    plan: planCheck, options: { ...inputs.options, cudaUuid: inputs.options.cudaUuid ? "set" : null }, tools,
    pin_check: env.H3RM_SKIP_PIN_CHECK === "1" ? "skipped (local preflight)" : "passed",
    // The operator's LoRA file by key and digest; its path and file name stay on the runner.
    baseline_run: inputs.baselineRun ? { lora_file_matches: true, reference_image_matches: true, request_sha256: inputs.baselineRun.request_sha256, first_render_sha256: inputs.baselineRun.sha256, repeat: inputs.baselineRun.repeat, baseline_sceneworks_sha: inputs.baselineRun.baseline_sceneworks_sha, inference_sha: inputs.baselineRun.inference_sha, runner: inputs.baselineRun.runner } : null,
    lora_file: inputs.loraFile ? { file_key: inputs.loraFile.key, sha256: inputs.loraFile.sha256, bytes: inputs.loraFile.bytes, tensors: inputs.loraFile.tensors } : null,
    model_execution: false,
  };
  await saveJson(path.join(evidence, "preflight.json"), receipt);
  await enforceEvidencePrivacy(evidence, privateValues(inputs));
  return { receipt, plan, inputs };
}

export async function saveJson(file, value) {
  const tmp = `${file}.tmp`;
  await writeFile(tmp, JSON.stringify(value, null, 2) + "\n");
  await rename(tmp, file);
}

/**
 * Every spelling a private value can take in the evidence: as is, and JSON-escaped (a Windows path's
 * backslashes are doubled inside a JSON string, so the raw spelling never matches it there).
 */
export const privateSpellings = (secret) => [...new Set([secret, JSON.stringify(secret).slice(1, -1)])];

/** Every evidence file that may not be uploaded: media/tensors, or text carrying a private value. */
export async function findPrivacyViolations(dir, secrets = []) {
  const files = (await readdir(dir, { withFileTypes: true })).filter((e) => e.isFile() && e.name !== EVIDENCE_REFUSED).map((e) => e.name);
  const violations = files.filter((f) => MEDIA_EXT.test(f)).map((file) => ({ file, reason: "media" }));
  for (const file of files.filter((f) => !MEDIA_EXT.test(f))) {
    const text = await readFile(path.join(dir, file), "utf8");
    if (secrets.some((s) => privateSpellings(s).some((spelling) => text.includes(spelling)))) violations.push({ file, reason: "private value" });
  }
  return violations;
}

/** Refuse media/tensors, real person keys and the private asset location in the uploaded evidence. */
export async function assertEvidenceIsPrivate(dir, secrets = []) {
  const violations = await findPrivacyViolations(dir, secrets);
  const media = violations.filter((v) => v.reason === "media").map((v) => v.file);
  assert.deepEqual(media, [], `evidence directory must hold no media or tensors: ${media.join(", ")}`);
  const leaked = violations.filter((v) => v.reason === "private value").map((v) => v.file);
  assert.equal(leaked.length, 0, `${leaked.join(", ")} carries a private value (a real person key, the asset location, a LoRA file or runner location)`);
}

/**
 * When the privacy gate withholds the evidence, a long run still says what happened: the case ids,
 * statuses and path-stripped errors go to the job summary (GITHUB_STEP_SUMMARY), and nothing else.
 * The text is checked against the same private values; an error that still carries one is withheld.
 */
export async function writeRefusalSummary(env, cases, secrets, strip) {
  if (!env.GITHUB_STEP_SUMMARY) return null;
  const leaks = (text) => secrets.some((s) => privateSpellings(s).some((spelling) => text.includes(spelling)));
  const cell = (text) => String(text ?? "").replace(/[|\r\n]+/g, " ").slice(0, 300);
  const rows = cases.map((c) => {
    const error = c.error ? cell(strip(c.error)) : "";
    return `| ${cell(c.id)} | ${cell(c.status)} | ${error && !leaks(error) ? error : error ? "(withheld: still carried a private value)" : ""} |`;
  });
  const text = ["### H3 RefMod terminal: evidence withheld by the privacy check", "", "Nothing was uploaded. Case outcomes:", "", "| case | status | error |", "| --- | --- | --- |", ...rows, ""].join("\n");
  if (leaks(text)) return null;
  await writeFile(env.GITHUB_STEP_SUMMARY, text, { flag: "a" });
  return text;
}

/**
 * The marker that withholds the WHOLE evidence directory from upload. The workflow's upload step is
 * skipped when it exists, so a privacy failure uploads nothing, while an ordinary failure (a failed
 * case) still uploads its JSON evidence.
 */
export const EVIDENCE_REFUSED = "evidence-refused";

/**
 * The privacy check every phase ends with. On a violation (or when the check itself cannot run) it
 * deletes the offending files, writes the refusal marker, and rethrows: nothing from this directory
 * is uploaded.
 */
export async function enforceEvidencePrivacy(dir, secrets = []) {
  try {
    await assertEvidenceIsPrivate(dir, secrets);
  } catch (error) {
    const violations = await findPrivacyViolations(dir, secrets).catch(() => []);
    for (const { file } of violations) await rm(path.join(dir, file), { force: true });
    await writeFile(path.join(dir, EVIDENCE_REFUSED), `evidence refused by the privacy check; ${violations.length} file(s) removed; nothing in this directory may be uploaded\n`);
    throw error;
  }
}

// ── the owned app ────────────────────────────────────────────────────────────────────────────
export class OwnedApp {
  // `root` is the SceneWorks checkout the app is built and run from: this one for the campaign, the
  // baseline checkout for the `baseline` phase.
  // `spawnImpl` / `execFileImpl` / `cargoExec` / `portInUse` / `platform` are seams for tests; the
  // defaults are Node's own (`cargoExec`: the synchronous dev-host/cargo-metadata lookups).
  constructor({ backend, work, modelLibrary, env, gpuId, root = ROOT, spawnImpl = spawn, execFileImpl = execFile, cargoExec, portInUse = isPortInUse, platform = process.platform, queuedStallSeconds = 120, port = PORT, now = Date.now, requestTimeoutMs = 120_000, submitTimeoutMs = SUBMIT_TIMEOUT_MS }) {
    Object.assign(this, { spawnImpl, execFileImpl, cargoExec, portInUse, platform, queuedStallSeconds, port, now, requestTimeoutMs, submitTimeoutMs, submits: [], backend, work, modelLibrary, env, root, gpuId: gpuId ?? BACKENDS[backend].requestedGpu, url: `http://127.0.0.1:${port}`, epoch: 0, api: null, worker: null });
    this.state = path.join(work, "app-state");
    this.workerId = `sw6062-${backend}-${env.GITHUB_RUN_ID ?? "local"}`;
  }
  // The environment both processes share. Role-specific values are in apiEnv / workerEnv, mirroring
  // the desktop shell's two spawns (apps/desktop/src/setup.rs: the API sidecar and the GPU worker).
  childEnv() {
    const env = { ...this.env };
    for (const key of Object.keys(env)) if (key.startsWith("SCENEWORKS_") || key.startsWith("H3RM_") || /TOKEN|SECRET|PASSWORD|CREDENTIAL|API_KEY/i.test(key)) delete env[key];
    const hub = path.join(this.modelLibrary, "hub");
    Object.assign(env, {
      SCENEWORKS_DATA_DIR: path.join(this.state, "data"), SCENEWORKS_CONFIG_DIR: path.join(this.state, "config"),
      SCENEWORKS_JOBS_DB_PATH: path.join(this.state, "data", "cache", "jobs.db"), SCENEWORKS_CREDENTIALS_DIR: path.join(this.state, "credentials"),
      SCENEWORKS_API_HOST: "127.0.0.1", SCENEWORKS_API_PORT: String(this.port), SCENEWORKS_API_URL: this.url,
      SCENEWORKS_POLL_SECONDS: "1", SCENEWORKS_HEARTBEAT_SECONDS: "2",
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
    // The checkout's dev-host build slot, else cargo's default build folder. Windows keeps its
    // persistent work-root build folder until SW-F409 moves it (checkout wipes <repo>\target).
    const buildEnv = cargoBuildEnv(this.root, { env: this.env, exec: this.cargoExec, windowsTarget: path.join(this.work, "target") }); // dev-host: allow-path Windows work-root build folder until SW-F409
    const target = cargoTargetDir(this.root, { env: buildEnv, exec: this.cargoExec });
    await this.run("cargo", args, buildEnv, "build");
    this.binary = cargoBinary("sceneworks-rust-api", { root: this.root, env: buildEnv, exec: this.cargoExec });
    const built = { command: ["cargo", ...args], binary_sha256: await fileSha256(this.binary) };
    if (this.backend === "mlx") {
      // The release binary carries no compiled-in metallib: bind this build's own mlx-sys output.
      const native = await bindMetallib({ messages: path.join(this.work, "build.log"), lockFile: path.join(this.root, "Cargo.lock"), targetRoot: target, temporaryRoot: this.work, consumer: "app", explicitOverride: this.env.PMETAL_METALLIB_PATH ?? "", explicitNativeDirectory: this.env.PMETAL_MLX_PREBUILT_DIR ?? "" });
      this.metallib = native.path;
      built.metallib_bound = true;
    }
    return built;
  }
  async run(command, args, env, name) {
    const log = await open(path.join(this.work, `${name}.log`), "a");
    try {
      const child = this.spawnImpl(command, args, { cwd: this.root, env, stdio: ["ignore", log.fd, log.fd] });
      const code = await new Promise((resolve, reject) => { child.once("error", reject); child.once("exit", resolve); });
      assert.equal(code, 0, `${name} failed (exit ${code}); see ${name}.log in the runner's run directory`);
    } finally { await log.close(); }
  }
  // `stdin: "pipe"` hands the child a stdin this driver holds open until `kill`: a supervised worker
  // child (SCENEWORKS_WORKER_CHILD=1) on Windows treats stdin EOF as its graceful-shutdown request
  // (crates/sceneworks-worker/src/lib.rs `wait_for_parent_stdin_close`, as the product supervisor
  // holds it), so an "ignore"d stdin made it exit about a second after registering.
  async spawnService(name, extraEnv, { stdin = "ignore" } = {}) {
    const logFile = path.join(this.work, `${name}-${this.epoch}.log`);
    const log = await open(logFile, "a");
    const options = { cwd: this.root, env: { ...this.childEnv(), ...extraEnv }, stdio: [stdin, log.fd, log.fd], detached: this.platform !== "win32" };
    const child = this.spawnImpl(this.binary, [], this.backend === "mlx" ? metalChildOptions(options) : options);
    Object.assign(child, { logHandle: log, logFile, serviceName: name });
    // The pipe closes on the child's side when it exits; never let that EPIPE crash the driver.
    child.stdin?.on?.("error", () => {});
    child.done = new Promise((resolve) => child.once("exit", (code, signal) => resolve({ code, signal })));
    return child;
  }
  /** The tracked API/worker processes that have exited (a deliberately killed worker is untracked). */
  exitedServices() {
    return [this.api, this.worker].filter((c) => c && (c.exitCode !== null || c.signalCode !== null));
  }
  /** Why a tracked process died: its exit code or signal and its log's last lines, paths stripped. */
  async deathReport(child) {
    const text = await readFile(child.logFile, "utf8").catch(() => "");
    const tail = text.split(/\r?\n/).filter(Boolean).slice(-20).map((line) => stripPaths(line, [this.work, this.root, this.modelLibrary]));
    return `the ${child.serviceName} process exited (${child.exitCode !== null ? `code ${child.exitCode}` : `signal ${child.signalCode}`}); last log lines:\n${tail.join("\n") || "(none)"}`;
  }
  async start() {
    this.epoch += 1;
    await mkdir(path.join(this.state, "data", "cache"), { recursive: true });
    await mkdir(path.join(this.state, "credentials"), { recursive: true });
    const config = path.join(this.state, "config");
    if (!(await stat(config).catch(() => null))) await this.execFileImpl(process.execPath, ["-e", `require('fs').cpSync(${JSON.stringify(path.join(this.root, "config"))}, ${JSON.stringify(config)}, {recursive: true})`]);
    // A stale API left on the fixed port would answer the readiness probe in place of this build's.
    assert.ok(!(await this.portInUse(this.port)), `port ${this.port} is already in use: stop the process holding it before the run`);
    this.api = await this.spawnService("api", this.apiEnv());
    await this.waitFor(async () => (await this.call("GET", "/api/v1/health")).value?.readiness?.status === "ready", 300, "API readiness");
    assert.ok(this.api.exitCode === null && this.api.signalCode === null, `the spawned API exited (${this.api.exitCode ?? this.api.signalCode}) although port ${this.port} answered: another process owns it`);
    await this.startWorker();
    if (this.epoch === 1) this.library = await this.verifyModelLibrary();
  }
  /**
   * The model library binds the way the product's desktop shell binds it: the API and the worker
   * are SPAWNED with HF_HOME (and the hub cache vars) naming it (childEnv; apps/desktop/src/setup.rs
   * `select_huggingface_home` / `huggingface_cache_env`), whether it is a local disk or a network
   * share. `POST /api/v1/model-library/relocate` is the UI's "move the library" action: it must prove
   * the volume's physical identity and refuses one it cannot identify (an SMB share on macOS), so the
   * driver never calls it. This only reads back, write-free, that the product reads that library.
   */
  async verifyModelLibrary() {
    const status = await this.must("GET", "/api/v1/model-library");
    const expected = path.resolve(this.modelLibrary, "hub");
    // assert.ok, not assert.equal: equal's diff would print both runner paths into the receipt.
    assert.ok(path.resolve(String(status?.configuredLibraryPath ?? "")) === expected, "the product does not read the runner's model library: HF_HOME at spawn did not reach it");
    assert.ok(status.available === true, `the runner's model library is not available to the product (${status.probeStatus ?? "unknown"})`);
    return { mechanism: "spawn_env_hf_home", configured_library_matches: true, available: true, probe_status: status.probeStatus ?? null, identity_bound: Boolean(status.expectedLibrary) };
  }
  async startWorker() {
    this.worker = await this.spawnService("worker", this.workerEnv(), { stdin: "pipe" });
    await this.waitFor(async () => {
      const workers = (await this.call("GET", "/api/v1/workers")).value;
      return Array.isArray(workers) && workers.find((w) => w.id === this.workerId && w.status === "idle");
    }, 300, "worker registration");
    // The API's in-process CPU utility loops claim lora_import / lora_download / ref_mod_import and
    // the other utility jobs; wait until one is registered, as the desktop app's API always has them.
    this.utilityWorkers = await this.waitFor(async () => {
      const workers = (await this.call("GET", "/api/v1/workers")).value;
      const utility = Array.isArray(workers) ? workers.filter((w) => w.id !== this.workerId && (w.capabilities ?? []).includes("lora_import")) : [];
      return utility.length > 0 && utility.map((w) => w.id).sort();
    }, 120, "utility worker registration");
  }
  /**
   * The API sidecar's role env, as the desktop shell spawns it (apps/desktop/src/setup.rs, the API
   * command): the in-process CPU utility worker loops ON (`SCENEWORKS_RUN_UTILITY_INPROCESS`,
   * read at apps/rust-api/src/server.rs `run_utility_inprocess`, started by
   * apps/rust-api/src/lib.rs `spawn_inprocess_utility_worker`) and loopback trusted. No worker id
   * or GPU id: the utility loops take their own (`rust-utility-worker-inprocess-*`, gpu `cpu`).
   */
  apiEnv() {
    return { SCENEWORKS_RUN_UTILITY_INPROCESS: "true", SCENEWORKS_TRUST_LOOPBACK: "true" };
  }
  /** The GPU worker's role env: worker-only mode, a supervised child, its own id and GPU. */
  workerEnv() {
    return { SCENEWORKS_WORKER_ONLY: "1", SCENEWORKS_WORKER_CHILD: "1", SCENEWORKS_WORKER_ID: this.workerId, SCENEWORKS_GPU_ID: this.gpuId };
  }
  /** Deliver a stop to the child's process tree: taskkill on Windows, SIGTERM/SIGKILL to the group elsewhere. */
  signal(child, force) {
    if (this.platform === "win32") spawnSync("taskkill", ["/PID", String(child.pid), "/T", ...(force ? ["/F"] : [])]);
    else process.kill(-child.pid, force ? "SIGKILL" : "SIGTERM");
  }
  async kill(child, { force, graceMs = 30_000 }) {
    const exited = () => child.exitCode !== null || child.signalCode !== null;
    // Cleared when the child ends, so the timer never outlives it.
    const within = (ms) => new Promise((resolve) => {
      const timer = setTimeout(resolve, ms, false);
      child.done.then(() => { clearTimeout(timer); resolve(true); });
    });
    if (child && !exited()) {
      // Graceful first: close the held stdin (a Windows worker child's shutdown request) and give it
      // a bounded wait; Unix workers take SIGTERM, so they go straight to the signal below.
      if (!force && child.stdin) {
        child.stdin.end();
        if (this.platform === "win32") await within(graceMs);
      }
      if (!exited()) {
        this.signal(child, force);
        if (!(await within(graceMs))) { this.signal(child, true); await child.done; }
      }
    }
    await child?.logHandle?.close().catch(() => {});
  }
  // The worker crash case: SIGKILL the worker tree. On MLX this can interrupt a command buffer; it
  // is the one deliberate kill in the campaign (AT4 batch recovery) and happens between extractions.
  async killWorker() { const worker = this.worker; this.worker = null; if (worker) await this.kill(worker, { force: true }); }
  async stop() {
    const { worker, api } = this;
    this.worker = this.api = null;
    if (worker) await this.kill(worker, { force: false });
    if (api) await this.kill(api, { force: false });
  }
  async restart() { await this.stop(); await this.start(); }
  async call(method, route, body) {
    if (method === "POST" && isSubmitRoute(route)) return this.submit(route, body);
    try {
      const isForm = body instanceof FormData;
      const response = await fetch(this.url + route, { method, signal: AbortSignal.timeout(this.requestTimeoutMs), headers: isForm || body === undefined ? {} : { "content-type": "application/json" }, body: body === undefined ? undefined : isForm ? body : JSON.stringify(body) });
      const text = await response.text();
      let value; try { value = text ? JSON.parse(text) : null; } catch { value = text; }
      return { status: response.status, value };
    } catch (error) { return { status: 0, value: { error: error.message } }; }
  }
  /**
   * A job submission. The API binds the job's model files inside the request: the first submit for
   * a model set SHA-256s every receipted file (apps/rust-api/src/portable_admission.rs, under its
   * own 300 s `SOURCE_CAPTURE_TIMEOUT`), 145-190 s cold on a network library. So a submit waits
   * past that cap (node:http, since fetch's own 300 s header timeout would cut it first), and each
   * one's duration is recorded. One attempt; never retried.
   */
  async submit(route, body) {
    const started = Date.now();
    const response = await jsonRequest(this.url + route, { method: "POST", body, timeoutMs: this.submitTimeoutMs });
    this.submits.push({ route: route.replace(/\/jobs\/[^/]+\//, "/jobs/:id/"), status: response.status, duration_ms: Date.now() - started });
    return response;
  }
  async must(method, route, body) {
    const response = await this.call(method, route, body);
    const detail = response.value?.detail ?? response.value?.error;
    if (typeof detail === "string" && detail.startsWith("Model-file verification timed out")) throw new Error(`API ${method} ${route}: ${detail}`);
    if (response.status === 0 && isSubmitRoute(route)) throw new Error(`API ${method} ${route} gave no answer within ${this.submitTimeoutMs / 1000} s (${detail ?? "no detail"})`);
    assert.ok(response.status >= 200 && response.status < 300, `API ${method} ${route} refused (${response.status}): ${JSON.stringify(response.value).slice(0, 2000)}`);
    return response.value;
  }
  async bytes(route) {
    const response = await fetch(this.url + route, { signal: AbortSignal.timeout(120_000) });
    assert.ok(response.ok, `API GET ${route} refused (${response.status})`);
    return Buffer.from(await response.arrayBuffer());
  }
  // Every wait fails at once when the API or worker exits: a dead process never burns the timeout.
  async waitFor(fn, seconds, label) {
    const end = Date.now() + seconds * 1000;
    while (Date.now() < end) {
      const dead = this.exitedServices()[0];
      if (dead) throw new Error(`${label}: ${await this.deathReport(dead)}`);
      const value = await fn().catch((error) => { if (error?.fatal) throw error; return false; });
      if (value) return value;
      const deaths = [this.api, this.worker].filter(Boolean).map((c) => c.done);
      await Promise.race([new Promise((resolve) => setTimeout(resolve, 2000)), ...deaths]);
    }
    const dead = this.exitedServices()[0];
    if (dead) throw new Error(`${label}: ${await this.deathReport(dead)}`);
    throw new Error(`${label} timed out after ${seconds} s`);
  }
  /**
   * Wait until job `id` satisfies `wanted`. Reaching a terminal state that `wanted` does not accept
   * (failed, canceled, interrupted, or completed while waiting for `running`) fails at once with the
   * job's status and path-stripped error, instead of polling a finished job until the timeout.
   */
  async waitForJobState(id, wanted, seconds, label) {
    return this.waitFor(async () => {
      const job = await this.must("GET", `/api/v1/jobs/${encodeURIComponent(id)}`);
      if (wanted(job)) return job;
      if (TERMINAL_JOB_STATUSES.includes(job.status)) throw jobEndedError(label, job);
      return false;
    }, seconds, label);
  }
  async terminal(id, seconds = 6 * 3600) {
    let queuedSince = null;
    return this.waitFor(async () => {
      const job = await this.must("GET", `/api/v1/jobs/${encodeURIComponent(id)}`);
      if (TERMINAL_JOB_STATUSES.includes(job.status)) return job;
      if (job.status !== "queued") { queuedSince = null; return false; }
      queuedSince ??= this.now();
      if (this.now() - queuedSince >= this.queuedStallSeconds * 1000) await this.assertClaimable(job);
      return false;
    }, seconds, `job ${id}`);
  }
  /**
   * A job queued past the stall bound fails at once when no worker can take it: no live worker
   * advertises the capability it routes by, or one that does sits idle without claiming it. A
   * capable worker that is busy keeps the wait going.
   */
  async assertClaimable(job) {
    const workers = (await this.call("GET", "/api/v1/workers")).value;
    const list = Array.isArray(workers) ? workers : [];
    const need = CLAIM_CAPABILITY[job.type] ?? job.type;
    const capable = list.filter((w) => (w.capabilities ?? []).includes(need));
    const idle = list.filter((w) => w.status === "idle");
    if (!idle.length || (capable.length && !capable.some((w) => w.status === "idle"))) return;
    const workerList = list.map((w) => `${w.id} (${w.status}): ${(w.capabilities ?? []).join(", ") || "no capabilities"}`).join("; ") || "none";
    throw Object.assign(new Error(`job ${job.id} (${job.type}) stayed queued for ${this.queuedStallSeconds} s with no worker claiming it: ${capable.length ? `an idle worker advertises ${need} but does not claim it` : `no live worker advertises ${need}`}; queue message: ${stripPaths(String(job.message ?? ""))}; workers: ${workerList}`), { fatal: true });
  }
  async waitJob(id, { seconds = 6 * 3600, accept = ["completed"] } = {}) {
    const job = await this.terminal(id, seconds);
    assert.ok(accept.includes(job.status), `job ${id} ended ${job.status}: ${job.error ?? ""}`);
    return job;
  }
  /** Every record of a batch job, paging `/result-items` as the worker's own recovery does. */
  async resultItems(id) {
    const items = [];
    let offset = 0;
    for (;;) {
      const page = await this.must("GET", `/api/v1/jobs/${encodeURIComponent(id)}/result-items?offset=${offset}&limit=100`);
      items.push(...(page.items ?? []));
      if (typeof page.nextOffset !== "number" || page.nextOffset <= offset) return items;
      offset = page.nextOffset;
    }
  }
}

// ── adapters the plan renders with, installed into the fresh app before any case ──────────────
export const LORA_FAMILY = "minimax-h3";
const canonicalFamily = (f) => String(f ?? "").trim().toLowerCase().replace(/_/g, "-");
async function catalogRow(app, id) {
  const rows = await app.must("GET", "/api/v1/loras");
  return (Array.isArray(rows) ? rows : []).find((row) => row.id === id) ?? null;
}
const detailOf = (value) => (typeof value === "string" ? value : value?.detail ?? value?.error ?? JSON.stringify(value)).toString().slice(0, 1500);

/**
 * Install every adapter the plan uses through the production API, filling `out` as it goes (a
 * failure leaves what happened in the receipt) and throwing an actionable error before any render:
 *   lora (file_key) — the Models screen's upload import, family minimax-h3 (detection alone cannot
 *                     settle a partial kohya H3 LoRA), rendered by the id the app returns;
 *   lora (id), turbo — a catalog entry: used as is when its weights are in the model library,
 *                     otherwise fetched by the product's own LoRA download.
 */
export async function installAdapters(app, inputs, out = {}, { readFileImpl = readFile } = {}) {
  const { lora, turbo } = inputs.options;
  if (lora?.file_key) await importLoraFile(app, inputs.loraFile, (out.lora = {}), readFileImpl);
  else if (lora?.id) await ensureCatalogLora(app, lora.id, "request.lora.id", (out.lora = {}));
  if (turbo) await ensureCatalogLora(app, turbo.id, "request.turbo.id", (out.turbo = {}));
  return out;
}

export async function importLoraFile(app, file, record, readFileImpl, family = LORA_FAMILY) {
  const key = file.key;
  Object.assign(record, { source: "file", file_key: key, sha256: file.sha256, bytes: file.bytes, family_requested: family, route: "POST /api/v1/loras/import (multipart upload, scope global)", status: "pending" });
  let bytes;
  try { bytes = await readFileImpl(file.path); } catch (error) { record.status = "missing"; throw new Error(`the LoRA file lora_files.${key} is no longer readable on this runner (${error.code ?? "unreadable"})`); }
  assert.equal(sha256(bytes), file.sha256, `the LoRA file lora_files.${key} changed after preflight`);
  const form = new FormData();
  // A neutral upload name: the product never sees the operator's file name or folder.
  form.append("name", `sw6062 ${key}`);
  form.append("family", family);
  form.append("scope", "global");
  form.append("file", new Blob([bytes], { type: "application/octet-stream" }), `${key}.safetensors`);
  const response = await app.call("POST", "/api/v1/loras/import", form);
  if (response.status < 200 || response.status >= 300) {
    Object.assign(record, { status: "rejected", http_status: response.status, reason: detailOf(response.value) });
    throw new Error(`request.lora.file_key "${key}": the product refused the import as a ${family} LoRA (HTTP ${response.status}): ${record.reason}`);
  }
  record.job_id = response.value?.id ?? null;
  if (!record.job_id) {
    record.status = "rejected";
    throw new Error(`request.lora.file_key "${key}": the import was accepted (HTTP ${response.status}) but the product named no job id to wait on`);
  }
  const done = await app.terminal(record.job_id, 1800);
  if (done.status !== "completed") {
    Object.assign(record, { status: "rejected", job_status: done.status, reason: detailOf(done.error ?? done.message ?? "") });
    throw new Error(`request.lora.file_key "${key}": the import job ${record.job_id} ended ${done.status}: ${record.reason}`);
  }
  const id = done.payload?.loraId ?? response.value?.payload?.loraId;
  const row = id ? await catalogRow(app, id) : null;
  assert.ok(row, `request.lora.file_key "${key}": the import completed but the LoRA catalog has no entry ${id ?? "(no loraId)"}`);
  Object.assign(record, { id, family: row.family ?? null, install_state: row.installState ?? null, catalog_sha256: row.sha256 ?? null });
  assert.equal(row.installState, "installed", `request.lora.file_key "${key}": ${id} is ${row.installState} after the import`);
  assert.equal(canonicalFamily(row.family), family, `request.lora.file_key "${key}": ${id} was installed as family ${row.family}, not ${family}`);
  record.status = "installed";
}

async function ensureCatalogLora(app, id, label, record) {
  Object.assign(record, { id, status: "pending" });
  let row = await catalogRow(app, id);
  if (!row) {
    record.status = "absent";
    throw new Error(`${label} "${id}" is not in the fresh app's LoRA catalog (it has only the builtin LoRAs): name a user LoRA with request.lora.file_key and the private config's lora_files`);
  }
  record.family = row.family ?? null;
  if (canonicalFamily(row.family) !== LORA_FAMILY) {
    record.status = "wrong_family";
    throw new Error(`${label} "${id}" is a ${row.family ?? "family-less"} LoRA in the catalog, not ${LORA_FAMILY}: name a MiniMax-H3 adapter`);
  }
  if (row.installState === "installed") return Object.assign(record, { source: "model_library", install_state: "installed", catalog_sha256: row.sha256 ?? null, status: "installed" });
  Object.assign(record, { source: "product_download", route: `POST /api/v1/loras/${id}/download` });
  const response = await app.call("POST", `/api/v1/loras/${encodeURIComponent(id)}/download`, { requestedGpu: "auto" });
  if (response.value?.code === "lora_already_installed") record.source = "model_library";
  else if (response.status < 200 || response.status >= 300) {
    Object.assign(record, { status: "failed", http_status: response.status, reason: detailOf(response.value) });
    throw new Error(`${label} "${id}" is not installed and the product refused its download (HTTP ${response.status}): ${record.reason}`);
  } else {
    record.job_id = response.value?.id ?? null;
    if (!record.job_id) {
      record.status = "failed";
      throw new Error(`${label} "${id}": the download was accepted (HTTP ${response.status}) but the product named no job id to wait on`);
    }
    const done = await app.terminal(record.job_id, 3 * 3600);
    if (done.status !== "completed") {
      Object.assign(record, { status: "failed", job_status: done.status, reason: detailOf(done.error ?? done.message ?? "") });
      throw new Error(`${label} "${id}" is not installed and its download job ${record.job_id} ended ${done.status}: ${record.reason}`);
    }
  }
  row = await catalogRow(app, id);
  Object.assign(record, { install_state: row?.installState ?? null, catalog_sha256: row?.sha256 ?? null });
  assert.equal(row?.installState, "installed", `${label} "${id}" is ${row?.installState ?? "absent"} after the product's download`);
  record.status = "installed";
  return record;
}

/**
 * A log line with every filesystem path replaced by `<path>`: the given runner directories first,
 * then any absolute Windows or Unix path. Log tails go into errors, and errors into the evidence.
 */
export function stripPaths(line, known = []) {
  let out = line;
  // A known directory takes the rest of its path with it: a relative tail can name private things
  // (a person key folder under the asset root).
  const escape = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  for (const dir of known.filter(Boolean).sort((a, b) => b.length - a.length)) for (const spelling of privateSpellings(path.resolve(dir))) out = out.replace(new RegExp(`${escape(spelling)}[^\\s"'\`,;:)\\]]*`, "g"), "<path>");
  return out.replace(/(?:\b[A-Za-z]:[\\/]|\\\\|(?<![\w.])\/(?:Users|home|Volumes|private|var|tmp|opt|mnt|srv|root|etc)\/)[^\s"'`,;:)\]]*/g, "<path>");
}

// Above the API's own 300 s model-file capture cap (portable_admission.rs SOURCE_CAPTURE_TIMEOUT).
export const SUBMIT_TIMEOUT_MS = 360_000;
/**
 * The submissions that bind model files in the request: video/image job creation, and job retry /
 * duplicate (both re-bind a generation payload: apps/rust-api/src/jobs.rs retry_job, duplicate_job).
 */
export function isSubmitRoute(route) {
  return /^\/api\/v1\/(?:video|image)\/jobs(?:\?|$)|^\/api\/v1\/jobs\/[^/]+\/(?:retry|duplicate)(?:\?|$)/.test(route);
}

/** One JSON request over node:http with a single overall timeout (no fetch header/body caps). */
export function jsonRequest(url, { method, body, timeoutMs }) {
  return new Promise((resolve) => {
    const payload = body === undefined ? undefined : Buffer.from(JSON.stringify(body));
    const request = http.request(url, { method, headers: payload ? { "content-type": "application/json", "content-length": payload.length } : {} }, (response) => {
      const chunks = [];
      response.on("data", (chunk) => chunks.push(chunk));
      response.on("end", () => {
        clearTimeout(timer);
        const text = Buffer.concat(chunks).toString("utf8");
        let value; try { value = text ? JSON.parse(text) : null; } catch { value = text; }
        resolve({ status: response.statusCode, value });
      });
      response.on("error", (error) => { clearTimeout(timer); resolve({ status: 0, value: { error: error.message } }); });
    });
    const timer = setTimeout(() => request.destroy(new Error(`no answer within ${timeoutMs / 1000} s`)), timeoutMs);
    request.on("error", (error) => { clearTimeout(timer); resolve({ status: 0, value: { error: error.message } }); });
    if (payload) request.write(payload);
    request.end();
  });
}

/** Whether something already accepts connections on 127.0.0.1:`port`. */
export function isPortInUse(port, host = "127.0.0.1") {
  return new Promise((resolve) => {
    const socket = net.createConnection({ port, host });
    socket.setTimeout(2000);
    socket.once("connect", () => { socket.destroy(); resolve(true); });
    socket.once("timeout", () => { socket.destroy(); resolve(false); });
    socket.once("error", () => resolve(false));
  });
}

// ── non-personal synthetic media (masks, a short clip, a GIF, a voice-free audio bed) ─────────
export async function makeSyntheticMedia(dir, run = (cmd, args) => execFile(cmd, args, { maxBuffer: 1 << 24 }), { continuation = null } = {}) {
  await mkdir(dir, { recursive: true });
  const f = (name) => path.join(dir, name);
  const jobs = [
    ["video", "clip.mp4", ["-f", "lavfi", "-i", "testsrc2=size=768x432:rate=24:duration=2.6", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-y"]],
    // The clip a continuation extends, at exactly the canvas the H3 render is admitted at, so the
    // product's guide-aspect rule (the continued clip must match the render's aspect) holds.
    ...(continuation ? [["continuation", "continuation.mp4", ["-f", "lavfi", "-i", `testsrc2=size=${continuation.width}x${continuation.height}:rate=24:duration=2.6`, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-y"]]] : []),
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
    { name: "legacy_sidecar_pooled", expect: "import", bytes: safetensorsBytes({ meta: undefined }), sidecar: Buffer.from(JSON.stringify(META({ name: "legacy sidecar", mode: "pooled" }))), read: { kind: "image", latent_t: 1 } },
    { name: "legacy_full_alias", expect: "import", bytes: safetensorsBytes({ meta: META({ name: "legacy full", mode: "full" }) }), read: { kind: "image", latent_t: 1 } },
    { name: "legacy_pooled_alias_video", expect: "import", bytes: safetensorsBytes({ meta: META({ name: "legacy pooled video", kind: "video", latent_t: 3, mode: "pooled" }), shape: [1, 24, 3, 4, 4] }), read: { kind: "video", latent_t: 3 } },
    // No `kind` with T > 1: the engine infers `video` from the tensor's frame count.
    { name: "legacy_no_kind_multi_frame", expect: "import", bytes: safetensorsBytes({ meta: { name: "no kind", latent_h: 4, latent_w: 4, mode: "pooled" }, shape: [1, 24, 3, 4, 4] }), read: { kind: "video", latent_t: 3 } },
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

/** The `latent` tensor of a RefMod file as float32 values (F16/BF16/F32), plus its shape. */
export function readLatent(buf) {
  const n = Number(buf.readBigUInt64LE(0));
  const header = JSON.parse(buf.subarray(8, 8 + n).toString());
  const { dtype, shape, data_offsets: [s, e] } = header.latent;
  const raw = buf.subarray(8 + n + s, 8 + n + e);
  const f16 = (h) => { const sign = h & 0x8000 ? -1 : 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff; return exp === 0 ? sign * 2 ** -14 * (frac / 1024) : exp === 31 ? (frac ? NaN : sign * Infinity) : sign * 2 ** (exp - 15) * (1 + frac / 1024); };
  const out = new Float32Array(raw.length / (dtype === "F32" ? 4 : 2));
  for (let i = 0; i < out.length; i += 1) {
    if (dtype === "F32") out[i] = raw.readFloatLE(i * 4);
    else if (dtype === "F16") out[i] = f16(raw.readUInt16LE(i * 2));
    else { const b = Buffer.alloc(4); b.writeUInt16LE(raw.readUInt16LE(i * 2), 2); out[i] = b.readFloatLE(0); }
  }
  return { shape, values: out, meta: header.__metadata__?.refmod_meta ? JSON.parse(header.__metadata__.refmod_meta) : null };
}

/** Peak-relative max |Δ| and relative L2 between two latents of one shape. */
export function latentDistance(a, b) {
  assert.deepEqual(a.shape, b.shape, `latent shapes differ: ${JSON.stringify(a.shape)} vs ${JSON.stringify(b.shape)}`);
  let peak = 0, maxDiff = 0, diff2 = 0, ref2 = 0;
  for (let i = 0; i < a.values.length; i += 1) {
    const d = a.values[i] - b.values[i];
    peak = Math.max(peak, Math.abs(b.values[i])); maxDiff = Math.max(maxDiff, Math.abs(d)); diff2 += d * d; ref2 += b.values[i] ** 2;
  }
  // Per latent frame for [1, C, T, H, W]: one bad still must not hide behind accurate video frames.
  const [, channels = 1, frames = 1, height = 1, width = 1] = a.shape.length === 5 ? a.shape : [1, 1, 1, 1, a.values.length];
  let worstFrame = 0;
  for (let t = 0; t < frames; t += 1) {
    let fd = 0, fr = 0;
    for (let c = 0; c < channels; c += 1) for (let i = (c * frames + t) * height * width, end = i + height * width; i < end; i += 1) { fd += (a.values[i] - b.values[i]) ** 2; fr += b.values[i] ** 2; }
    worstFrame = Math.max(worstFrame, Math.sqrt(fd / (fr || 1)));
  }
  return { peakRelative: maxDiff / (peak || 1), relativeL2: Math.sqrt(diff2 / (ref2 || 1)), worstFrameRelativeL2: worstFrame };
}

// ── the campaign ─────────────────────────────────────────────────────────────────────────────
export async function campaign(env, deps = {}) {
  const phase = env.H3RM_PHASE ?? "campaign";
  const { receipt, plan, inputs } = await preflight({ ...env, H3RM_PHASE: phase }, deps);
  const comfy = phase === "comfy-reference";
  const work = comfy ? env.H3RM_CAMPAIGN_DIR : env.H3RM_WORK, evidence = env.H3RM_EVIDENCE;
  assert.ok(work && path.resolve(work) !== path.resolve(evidence), "the run directory must be runner-local and separate from the uploaded evidence");
  assert.ok(env.H3RM_MODEL_LIBRARY, "H3RM_MODEL_LIBRARY (the runner's Hugging Face home) is required");
  if (inputs.baselineDir) assert.notEqual(path.resolve(inputs.baselineDir), path.resolve(work), "baseline_run must name the baseline's own run, not this one");
  await mkdir(work, { recursive: true });
  receipt.phase = phase; receipt.status = "running";
  const secrets = privateValues(inputs, [work]);
  const save = async () => { await saveJson(path.join(evidence, "receipt.json"), receipt); await saveJson(path.join(work, `receipt-${phase}.json`), receipt); };
  const app = deps.App ? new deps.App() : new OwnedApp({ backend: inputs.backend, work, modelLibrary: env.H3RM_MODEL_LIBRARY, env });
  // The comfy lane reuses the campaign's captures (project, asset ids, RefMod ids): no re-upload.
  const captures = comfy
    ? JSON.parse(await readFile(path.join(work, "captures.json"), "utf8").catch(() => { throw new Error("H3RM_CAMPAIGN_DIR holds no captures.json: run the campaign on this runner first"); }))
    : { env: { requestedGpu: BACKENDS[inputs.backend].requestedGpu }, dataset: {}, asset: {}, curve: {}, renders: {}, scores: {} };
  const campaignReceipt = comfy ? JSON.parse(await readFile(path.join(work, "receipt-campaign.json"), "utf8")) : null;
  if (comfy) assertSameCampaign(campaignReceipt, { backend: inputs.backend, selectionSha256: sha256(Buffer.from(inputs.selectionRaw)), inferenceSha: inputs.dispatch.inferenceSha, options: inputs.options });
  const record = (id) => receipt.cases.find((c) => c.id === id);
  // Every error recorded in the evidence goes through here: a thrown fs or child-process error
  // (ENOENT, "Command failed: …") carries the full path it touched, and a path in the receipt makes
  // the privacy gate withhold the whole run.
  const runnerPaths = [work, evidence, env.H3RM_MODEL_LIBRARY, inputs.assetRoot, inputs.selectionPath, inputs.baselineDir, ROOT, ...Object.values(inputs.loraFiles ?? {})];
  const recordError = (error) => stripPaths(String(error?.message ?? error), runnerPaths).slice(0, 4000);
  const caseIds = new Set(receipt.cases.map((c) => c.id));
  try {
    receipt.build = await app.build();
    await app.start();
    receipt.model_library = app.library ?? null;
    receipt.utility_workers = app.utilityWorkers ?? null;
    receipt.worker = app.workerId;
    receipt.identity.runner_name = env.RUNNER_NAME ?? null;
    await save();
    if (!comfy) {
      // Before any render: the fresh app has no user LoRAs and may lack the builtin adapters' weights.
      receipt.adapters = {};
      try { await installAdapters(app, inputs, receipt.adapters, deps); } finally { await save(); }
      captures.adapters = Object.fromEntries(Object.entries(receipt.adapters).map(([role, a]) => [role, { id: a.id }]));
    }
    for (const c of plan.cases) {
      const r = record(c.id);
      if (c.required === false) continue;
      // A case whose dependency did not pass is blocked by it, once, instead of failing on the
      // missing capture with a TypeError that hides the real cause.
      const blockedBy = caseDependencies(c, caseIds).filter((id) => record(id)?.status !== "passed");
      if (blockedBy.length) {
        Object.assign(r, { status: "blocked", blocked_by: blockedBy, error: `blocked by ${blockedBy.join(", ")}` });
        await save();
        continue;
      }
      r.started_at = new Date().toISOString();
      const submitsBefore = app.submits?.length ?? 0;
      try {
        Object.assign(r, await runCase(c, { app, captures, inputs, work, receipt, env, plan, campaignReceipt, clipDeltaImpl: deps.clipDelta }));
        r.status = r.gate_passed === false ? "failed" : "passed";
        if (r.gate_passed === false) r.error = `gate ${r.face?.gate ?? ""} failed`;
      } catch (error) {
        // A capture a passed dependency never recorded: blocked by the case that should have.
        const producer = error?.capture ? captureProducer(error.capture, caseIds) : null;
        if (producer) Object.assign(r, { status: "blocked", blocked_by: [producer], error: `blocked by ${producer}: it recorded no ${error.capture}` });
        else { r.status = "failed"; r.error = recordError(error); }
      }
      // Each submission's wall time (the first one per model set carries the cold model-file hash).
      if (app.submits && app.submits.length > submitsBefore) r.submits = app.submits.slice(submitsBefore);
      r.finished_at = new Date().toISOString();
      await writeFile(path.join(work, "captures.json"), JSON.stringify(captures, null, 2));
      await save();
    }
    receipt.verdict = verdict(receipt);
    receipt.status = receipt.verdict.status;
  } catch (error) {
    receipt.status = "failed"; receipt.error = recordError(error);
  } finally {
    await app.stop().catch((error) => { receipt.cleanup_error = recordError(error); });
    receipt.finished_at = new Date().toISOString();
    await save();
    await saveJson(path.join(evidence, "summary.json"), summarize(receipt));
    await enforceEvidencePrivacy(evidence, secrets).catch(async (error) => { await writeRefusalSummary(env, [...receipt.cases, ...(receipt.error ? [{ id: "(run)", status: receipt.status, error: receipt.error }] : [])], secrets, recordError); throw error; });
  }
  return receipt;
}

/** The inference commit a checkout pins: exactly one across its Cargo.lock. */
export function lockedInferenceRev(lock) {
  const revs = [...new Set([...lock.matchAll(/git\+https:\/\/github\.com\/SceneWorks\/inference\?rev=([0-9a-f]{40})/g)].map((m) => m[1]))];
  assert.equal(revs.length, 1, `the baseline checkout must pin exactly one inference commit, found ${revs.length}`);
  return revs[0];
}

/**
 * The `baseline` phase: AT4's pre-feature digest. Builds a FRESH app from the baseline checkout (a
 * SceneWorks commit without RefMods) in its own run directory, installs the LoRA through the same
 * `lora_files` / `file_key` import, renders only `at4.preexisting-ref-lora` (built by the same
 * function the campaign uses, same seed and settings), and writes evidence/baseline.json. Its
 * `output_sha256` is what the campaign's `request.preexisting_baseline.sha256` takes, and its
 * `request_sha256` what `request.preexisting_baseline.request_sha256` takes.
 */
export async function baseline(env, deps = {}) {
  const { inputs } = await preflight({ ...env, H3RM_PHASE: "baseline" }, deps);
  const read = deps.readFileImpl ?? readFile;
  const root = await baselineCheckout(env, deps), work = env.H3RM_WORK, evidence = env.H3RM_EVIDENCE;
  assert.ok(work && path.resolve(work) !== path.resolve(evidence), "the run directory must be runner-local and separate from the uploaded evidence");
  assert.ok(env.H3RM_MODEL_LIBRARY, "H3RM_MODEL_LIBRARY (the runner's Hugging Face home) is required");
  // Never the feature's app state or run directory: a fresh directory, holding no app and no campaign.
  for (const name of ["app-state", "captures.json", "receipt-campaign.json"]) {
    assert.ok(!(await stat(path.join(work, name)).catch(() => null)), `the baseline needs a fresh run directory; ${name} is already there`);
  }
  assert.ok(!(await stat(path.join(root, "apps", "rust-api", "src", "refmods.rs")).catch(() => null)), "baseline_sceneworks_sha already contains RefMods: name a commit from before the feature");
  const inferenceSha = lockedInferenceRev(await read(path.join(root, "Cargo.lock"), "utf8"));
  const head = String(await (deps.gitHead ?? gitHead)(root)).trim();
  assert.equal(head, env.H3RM_BASELINE_SCENEWORKS_SHA, `the baseline checkout is at ${head || "no commit"}, not baseline_sceneworks_sha`);
  await mkdir(work, { recursive: true });
  const [subject] = inputs.selection.subjects;
  const request = preexistingRefLoraRequest(inputs.options, subject);
  // The reference image's own digest is derived from a personal photo: it stays in the runner-local
  // record only. The uploaded record says that the image matched the selection manifest, and names
  // the manifest by its whole-file hash, as the preflight receipt does.
  const { reference_image_sha256: referenceSha, ...shared } = preexistingInputs(inputs);
  // `true` because the preflight refused any selection file whose sha256 differs from the manifest.
  const publicInputs = { ...shared, reference_image_matches: true, selection_manifest_sha256: sha256(Buffer.from(inputs.selectionRaw)) };
  const out = {
    kind: "h3_refmod_at4_baseline", schema_version: 1, case_id: PREEXISTING_CASE_ID, status: "running",
    baseline_sceneworks_sha: env.H3RM_BASELINE_SCENEWORKS_SHA, inference_sha: inferenceSha,
    driver_sceneworks_sha: inputs.dispatch.sceneworksSha, backend: inputs.backend, runner: env.RUNNER_NAME ?? null, expected_runner: inputs.dispatch.expectedRunner,
    request_sha256: requestDigest(request), inputs: publicInputs, render: inputs.options.render, subject, started_at: new Date().toISOString(),
  };
  const baselinePaths = [work, evidence, env.H3RM_MODEL_LIBRARY, inputs.assetRoot, inputs.selectionPath, root, ROOT, ...Object.values(inputs.loraFiles ?? {})];
  const app = deps.App ? new deps.App({ root, work }) : new OwnedApp({ backend: inputs.backend, work, modelLibrary: env.H3RM_MODEL_LIBRARY, env, root });
  try {
    out.build = await app.build();
    await app.start();
    out.model_library = app.library ?? null;
    out.utility_workers = app.utilityWorkers ?? null;
    out.worker = app.workerId;
    out.adapters = {};
    await installAdapters(app, { ...inputs, options: { ...inputs.options, turbo: null } }, out.adapters, deps);
    const captures = { env: { requestedGpu: BACKENDS[inputs.backend].requestedGpu }, adapters: { lora: { id: out.adapters.lora.id } }, asset: { [subject]: { heldOut: [] } } };
    const project = await app.must("POST", "/api/v1/projects", { name: `SW-6062 RefMod AT4 baseline ${inputs.backend}` });
    captures.project = { id: project.id, path: project.path ?? (await app.must("GET", `/api/v1/projects/${project.id}`)).path };
    assert.ok(captures.project.path, "the project records no directory");
    // Only the one image the case uses, under the campaign's own neutral name.
    captures.asset[subject].heldOut.push(await upload(app, captures.project.id, path.join(inputs.assetRoot, inputs.selection.persons[subject].heldOut[0].file), `${subject}-heldOut-0`));
    // The same request twice in this one app run: the baseline's own repeat is the reproducibility
    // the campaign's AT4 comparison is held to. Both renders stay in the runner-local run directory.
    out.outputs = [];
    for (const [n, name] of BASELINE_RENDERS.entries()) {
      const job = await app.must("POST", "/api/v1/video/jobs", resolveCaptures(request, captures));
      const done = await app.waitJob(job.id);
      const output = await outputOf(app, done, captures);
      try { await copyFile(output.file, path.join(work, name)); } catch (error) { throw new Error(`could not keep render ${n} as ${name} in the run directory (${error.code ?? "failed"})`); }
      out.outputs.push({ render: n, job_id: done.id, job_backend: done.backend ?? null, model: done.payload?.model ?? null, mode: done.payload?.mode ?? null, sha256: output.sha256, bytes: output.bytes });
    }
    const threshold = inputs.options.thresholds.sameMax;
    const delta = await (deps.clipDelta ?? clipDelta)(path.join(work, BASELINE_RENDERS[0]), path.join(work, BASELINE_RENDERS[1]));
    out.baseline_repeat = { byte_equal: out.outputs[0].sha256 === out.outputs[1].sha256, mean_abs_delta: delta, threshold, threshold_source: "thresholds.sameMax (the at3.determinism.repeat standard)", reproducible: delta <= threshold, measure: "clipDelta: mean |Δ| (0..255) over every frame decoded at 64x36 RGB" };
    out.output_sha256 = out.outputs[0].sha256;
    out.status = "passed";
  } catch (error) {
    out.status = "failed"; out.error = stripPaths(String(error.message ?? error), baselinePaths).slice(0, 4000);
  } finally {
    out.submits = app.submits ?? [];
    await app.stop().catch((error) => { out.cleanup_error = stripPaths(String(error.message ?? error), baselinePaths); });
    out.finished_at = new Date().toISOString();
    await saveJson(path.join(evidence, BASELINE_RECORD), out);
    // The runner-local copy the campaign reads through baseline_run (beside the two renders), with
    // the reference image's digest the uploaded copy leaves out.
    await saveJson(path.join(work, BASELINE_RECORD), { ...out, inputs: { ...out.inputs, reference_image_sha256: referenceSha } });
    const secrets = privateValues(inputs, [work, root]);
    await enforceEvidencePrivacy(evidence, secrets).catch(async (error) => { await writeRefusalSummary(env, [{ id: out.case_id, status: out.status, error: out.error }], secrets, (e) => stripPaths(String(e), baselinePaths)); throw error; });
  }
  return out;
}

/**
 * The baseline checkout: `../baseline` beside the checkout this driver runs from (the workflow checks
 * baseline_sceneworks_sha out there), resolved from the driver's own location, so no public env value
 * carries it. `deps.baselineRoot` and H3RM_BASELINE_ROOT are local/test overrides the workflow never
 * sets. Errors never print the path.
 */
export async function baselineCheckout(env, deps = {}) {
  const root = path.resolve(deps.baselineRoot || env.H3RM_BASELINE_ROOT || path.join(ROOT, "..", "baseline"));
  assert.notEqual(root, ROOT, "the baseline checkout must be separate from the feature's");
  const found = await stat(root).catch(() => null);
  assert.ok(found?.isDirectory(), "no baseline checkout beside this one (../baseline): the workflow checks baseline_sceneworks_sha out there before the baseline phase");
  return root;
}

async function gitHead(root) {
  try { return (await execFile("git", ["-C", root, "rev-parse", "HEAD"])).stdout; } catch (error) { throw new Error(`the baseline checkout has no readable git HEAD (${error.code ?? "failed"})`); }
}

export function summarize(receipt) {
  return {
    plan_id: receipt.plan_id, backend: receipt.identity.backend, runner: receipt.identity.runner_name, status: receipt.status, verdict: receipt.verdict ?? null,
    by_acceptance_test: Object.fromEntries(["AT1", "AT2", "AT3", "AT4"].map((at) => [at, Object.fromEntries(receipt.cases.filter((c) => c.at === at).map((c) => [c.id, c.status]))])),
    gates: Object.fromEntries(receipt.cases.filter((c) => c.face).map((c) => [c.id, { gate: c.face.gate, passed: c.face.passed }])),
  };
}

export async function upload(app, projectId, file, name) {
  const form = new FormData();
  const mime = { ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".mp4": "video/mp4", ".wav": "audio/wav" }[path.extname(file).toLowerCase()] ?? "application/octet-stream";
  // Uploaded under a neutral name: the product never sees the manifest's folder or file names.
  form.append("file", new Blob([await readFile(file)], { type: mime }), `${name}${path.extname(file).toLowerCase()}`);
  return (await app.must("POST", `/api/v1/projects/${projectId}/assets`, form)).id;
}
export async function refModEntry(app, id, projectId) { return app.must("GET", `/api/v1/ref-mods/${encodeURIComponent(id)}?projectId=${encodeURIComponent(projectId)}`); }
async function listRefMods(app, projectId) {
  const value = await app.must("GET", `/api/v1/ref-mods?projectId=${encodeURIComponent(projectId)}`);
  return value.refMods ?? value.refmods ?? value.items ?? value;
}
const refModIdOf = (job) => job.result?.refModId ?? job.payload?.refModId;

/** A path the product records relative to the project directory, refused if it escapes it. */
export function projectFile(projectPath, rel) {
  const file = path.resolve(projectPath, rel), relative = path.relative(projectPath, file);
  assert.ok(relative && !relative.startsWith("..") && !path.isAbsolute(relative), "a recorded project file escaped the project directory");
  return file;
}

/** Every file under `dir` (dotfiles and `.partial` temporaries included), relative and sorted. */
export async function treeOf(dir) {
  const out = [];
  const walk = async (d) => {
    for (const e of await readdir(d, { withFileTypes: true }).catch((error) => (error.code === "ENOENT" ? [] : Promise.reject(error)))) {
      const p = path.join(d, e.name);
      if (e.isDirectory()) await walk(p); else out.push(path.relative(dir, p));
    }
  };
  await walk(dir);
  return out.sort();
}

/** The rendered file a video job published, under the PROJECT directory (asset `file.path`). */
export async function outputOf(app, job, captures) {
  const result = job.result ?? {};
  const assetId = result.assetIds?.[0] ?? result.assetId ?? result.assets?.[0]?.id;
  assert.ok(assetId, `job ${job.id} published no output asset`);
  const asset = (await app.must("GET", `/api/v1/projects/${captures.project.id}/assets`)).find((row) => row.id === assetId);
  assert.ok(asset?.file?.path, `asset ${assetId} records no file path`);
  const file = projectFile(captures.project.path, asset.file.path);
  return { assetId, file, sha256: await fileSha256(file), bytes: (await stat(file)).size };
}

/** Mean |Δ| (0..255) between two clips, decoded at 64x36 RGB for every frame. */
export async function clipDelta(a, b, run = (cmd, args) => execFile(cmd, args, { encoding: "buffer", maxBuffer: 1 << 28 })) {
  // Errors name the file, never its directory (execFile's message carries the full command line).
  const decode = async (file) => {
    try { return (await run("ffmpeg", ["-v", "error", "-i", file, "-an", "-vf", "scale=64:36:flags=area", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])).stdout; } catch (error) { throw new Error(`ffmpeg could not decode ${path.basename(file)} (${error.code ?? "failed"})`); }
  };
  const [x, y] = await Promise.all([decode(a), decode(b)]);
  assert.equal(x.length, y.length, "the two clips differ in frame count or size");
  let sum = 0; for (let i = 0; i < x.length; i += 1) sum += Math.abs(x[i] - y[i]);
  return sum / x.length;
}

/** The frames a clip really holds; a continuation that trims its overlap is shorter than its request. */
export async function clipFrames(file, run = (cmd, args) => execFile(cmd, args)) {
  let stdout;
  try { ({ stdout } = await run("ffprobe", ["-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", file])); } catch (error) { throw new Error(`ffprobe could not read ${path.basename(file)} (${error.code ?? "failed"})`); }
  const count = Number.parseInt(String(stdout), 10);
  assert.ok(count > 0, `${path.basename(file)} holds no readable frames`);
  return count;
}

/** The first, middle and last frame indices of a clip of `count` frames. */
export const scoredFrames = (count) => [["first", 0], ["middle", Math.floor(count / 2)], ["last", count - 1]];

/** What a saved preset keeps of a job's RefMod settings: everything but the file pins, which the API
 *  drops on save and resolves again at submit (`strip_recipe_preset_ref_mod_pins`). */
export const presetRefModSettings = ({ refModIds, refModComposition }) => ({ refModIds: refModIds.map(({ artifactSha256: _pin, ...entry }) => entry), refModComposition });

/** Face-likeness scores of first/middle/last frames against each subject's held_out[1] (never an input). */
async function faceScores(app, c, output, { captures, work }) {
  if (!c.score?.length) return null;
  const projectId = captures.project.id;
  const frames = path.join(work, "frames", c.id.replace(/[^a-z0-9.-]/gi, "_"));
  await mkdir(frames, { recursive: true });
  const compare = async (subject, candidateAssetId) => {
    const job = await app.must("POST", "/api/v1/face-likeness/compare", { projectId, sourceAssetId: captures.asset[subject].heldOut[1], candidateAssetId });
    const done = await app.waitJob(job.id, { seconds: 1800 });
    return { detected: done.result?.detected ?? null, score: done.result?.score ?? null, reason: done.result?.reason ?? null };
  };
  const scores = {};
  const picks = [];
  const points = scoredFrames(output.frames ?? await clipFrames(output.file));
  const middle = points[1][1];
  for (const [label, n] of points) {
    const file = path.join(frames, `${label}.png`);
    await execFile("ffmpeg", ["-v", "error", "-i", output.file, "-vf", `select=eq(n\\,${n})`, "-frames:v", "1", "-y", file]);
    picks.push({ label, file, assetId: await upload(app, projectId, file, `frame-${label}`) });
  }
  for (const subject of c.score) {
    scores[subject] = { frames: {} };
    for (const pick of picks) scores[subject].frames[pick.label] = await compare(subject, pick.assetId);
    const numeric = Object.values(scores[subject].frames).map((f) => f.score).filter((s) => typeof s === "number");
    scores[subject].mean = numeric.length ? numeric.reduce((x, y) => x + y, 0) / numeric.length : null;
  }
  if (c.regions) {
    // The two-character prompt places subject_a on the left and subject_b on the right.
    scores.regions = {};
    for (const [side, crop] of [["left", "crop=iw/2:ih:0:0"], ["right", "crop=iw/2:ih:iw/2:0"]]) {
      const file = path.join(frames, `middle-${side}.png`);
      await execFile("ffmpeg", ["-v", "error", "-i", output.file, "-vf", `select=eq(n\\,${middle}),${crop}`, "-frames:v", "1", "-y", file]);
      const assetId = await upload(app, projectId, file, `frame-middle-${side}`);
      scores.regions[side] = {};
      for (const subject of c.score) scores.regions[side][subject] = (await compare(subject, assetId)).score;
    }
  }
  return scores;
}

export async function runCase(c, ctx) {
  const { app, captures, inputs, work, env, campaignReceipt } = ctx;
  const thresholds = inputs.options.thresholds;
  const projectId = captures.project?.id;
  switch (c.kind) {
    case "setup": {
      const project = await app.must("POST", "/api/v1/projects", { name: `SW-6062 RefMod terminal ${inputs.backend}` });
      captures.project = { id: project.id, path: project.path ?? (await app.must("GET", `/api/v1/projects/${project.id}`)).path };
      assert.ok(captures.project.path, "the project records no directory");
      for (const subject of inputs.selection.subjects) {
        captures.asset[subject] = { creation: [], heldOut: [] };
        for (const [key, list] of [["creation", inputs.selection.persons[subject].creation], ["heldOut", inputs.selection.persons[subject].heldOut]]) {
          for (const [n, entry] of list.entries()) captures.asset[subject][key].push(await upload(app, captures.project.id, path.join(inputs.assetRoot, entry.file), `${subject}-${key}-${n}`));
        }
        const items = captures.asset[subject].creation.map((assetId) => ({ assetId, caption: { text: `a photo of ${subject}` } }));
        captures.dataset[subject] = (await app.must("POST", `/api/v1/projects/${captures.project.id}/training/datasets`, { name: `sw6062 ${subject}`, items })).id;
      }
      // A second, distinct dataset of subject_a (its second-half creation images) for AT4's batch,
      // which may not list one dataset twice.
      const [first] = inputs.selection.subjects;
      const half = captures.asset[first].creation.slice(Math.floor(captures.asset[first].creation.length / 2));
      captures.dataset[`${first}_alt`] = (await app.must("POST", `/api/v1/projects/${captures.project.id}/training/datasets`, { name: `sw6062 ${first} alt`, items: half.map((assetId) => ({ assetId, caption: { text: `a photo of ${first}` } })) })).id;
      const media = await makeSyntheticMedia(path.join(work, "media"), undefined, { continuation: h3AdmittedSize(inputs.options.render) });
      captures.media = media;
      captures.asset.media = {};
      for (const [key, file] of Object.entries(media)) captures.asset.media[key] = await upload(app, captures.project.id, file, `synthetic-${key}`);
      return { uploaded: inputs.verified, datasets: Object.keys(captures.dataset), synthetic_media: Object.keys(media) };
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
      if (c.expect?.mode) assert.equal(entry.recipe?.mode ?? entry.mode, c.expect.mode, `${c.id}: mode`);
      // The catalog entry as the API registers a created RefMod (apps/rust-api/src/refmods.rs, the
      // `origin: "created"` entry): `latent: {t, h, w}`, `tokenCount`, `artifactSha256`, and the
      // extractor's record in `extraction.latentShape`.
      const out = { job_id: done.id, refModId: id, artifact_sha256: entry.artifactSha256 ?? null, recipe: entry.recipe ?? body.recipe, preview_plan: preview.plan ?? null, tokens: entry.tokenCount ?? null, latent: entry.latent ?? null, latent_shape: entry.extraction?.latentShape ?? null, worker: done.workerId, backend: done.backend };
      // The captures later cases read: a creation that cannot record them does not pass.
      const missing = [["refModId", typeof out.refModId === "string" && out.refModId], ["artifact_sha256", /^[0-9a-f]{64}$/.test(String(out.artifact_sha256))], ["latent.t", Number.isInteger(out.latent?.t) && out.latent.t > 0], ["latent.h", Number.isInteger(out.latent?.h)], ["latent.w", Number.isInteger(out.latent?.w)], ["tokens", Number.isInteger(out.tokens)]].filter(([, ok]) => !ok).map(([name]) => name);
      assert.deepEqual(missing, [], `${c.id}: ${id} completed but its catalog entry lacks the captures later cases need: ${missing.join(", ")}`);
      captures[c.id] = out;
      return out;
    }
    case "lifecycle": return lifecycle(c);
    case "render": return render(c);
    case "exchange": return exchange(c);
    case "import": return importCase(c);
    case "refusal": return refusal(c);
    case "curves": return curves(c);
    case "settings": return settings(c);
    case "comfy-extract": return comfyExtract(c);
    case "comfy-render": return comfyRender(c);
    default: throw new Error(`${c.id}: unknown case kind ${c.kind}`);
  }

  async function lifecycle(cs) {
    if (cs.op === "retain" || cs.op === "restart") {
      if (cs.op === "restart") await app.restart();
      const retained = {};
      for (const ref of cs.refmods) {
        const entry = await refModEntry(app, captures[ref].refModId, projectId);
        assert.equal(entry.installState, "installed", `${ref} after ${cs.op}: ${entry.installState}`);
        if (cs.op === "restart") assert.equal(entry.artifactSha256 ?? null, captures[ref].artifact_sha256, `${ref}: artifact changed across the restart`);
        retained[ref] = { refModId: entry.id, artifact_sha256: entry.artifactSha256 ?? null, recipe_retained: Boolean(entry.recipe), install_state: entry.installState };
      }
      return { retained, epoch: app.epoch };
    }
    if (cs.op === "delete-originals") {
      let deleted = 0, purged = 0;
      const refused = [];
      for (const subject of inputs.selection.subjects) for (const id of captures.asset[subject].creation) {
        const removal = await app.call("DELETE", `/api/v1/projects/${projectId}/assets/${id}`);
        if (removal.status >= 200 && removal.status < 300) deleted += 1; else refused.push({ id, status: removal.status });
        const purge = await app.call("DELETE", `/api/v1/projects/${projectId}/assets/${id}/purge`);
        if (purge.status >= 200 && purge.status < 300) purged += 1;
      }
      const expected = inputs.selection.subjects.reduce((n, s) => n + captures.asset[s].creation.length, 0);
      assert.equal(deleted, expected, `every creation original must be deleted (${refused.length} refused)`);
      return { deleted_creation_assets: deleted, purged_creation_assets: purged, note: "held-out images stay for keyframes, references and scoring; the synthetic clip stays for continuation and Ref2VA" };
    }
    if (cs.op === "batch-kill-worker") {
      const before = (await listRefMods(app, projectId)).length;
      const body = resolveCaptures(cs.request, captures);
      const job = await app.must("POST", `/api/v1/projects/${projectId}/ref-mods/batch/jobs`, body);
      // Kill the worker once the first item has succeeded and a later one has not.
      const firstDone = await app.waitFor(async () => {
        const items = await app.resultItems(job.id);
        const ok = items.filter((i) => i.status === "succeeded");
        if (ok.length >= 1 && ok.length < items.length) return ok[0];
        // A batch that ended (failed, canceled, or finished every item before the kill window) can
        // never reach the state this case kills the worker in.
        const current = await app.must("GET", `/api/v1/jobs/${encodeURIComponent(job.id)}`);
        if (TERMINAL_JOB_STATUSES.includes(current.status)) throw jobEndedError("first batch item", current);
        return false;
      }, 4 * 3600, "first batch item");
      const keptFile = projectFile(captures.project.path, path.join("refmods", firstDone.refModId, `${firstDone.refModId}.safetensors`));
      const keptMtime = (await stat(keptFile)).mtimeMs;
      await app.killWorker();
      const killedAt = new Date().toISOString();
      await app.startWorker();
      const stopped = await app.terminal(job.id, 3600);
      const stoppedItems = (await app.resultItems(job.id)).map((i) => ({ index: i.index, status: i.status }));
      assert.ok(stoppedItems.some((i) => i.status === "interrupted" || i.status === "failed") || stopped.status === "completed", "the killed batch must report its unfinished items as interrupted or failed");
      // The product recovers a stopped batch by RETRY, which keeps every succeeded record whose
      // artifact still has the recorded digest and extracts only the rest.
      const retried = stopped.status === "completed" ? stopped : await app.must("POST", `/api/v1/jobs/${job.id}/retry`, {});
      const final = await app.waitJob(retried.id, { seconds: 6 * 3600 });
      const items = await app.resultItems(final.id);
      assert.equal(items.length, 3, "every batch item must report an outcome");
      assert.ok(items.every((i) => i.status === "succeeded"), `every item must end succeeded: ${JSON.stringify(items.map((i) => i.status))}`);
      const kept = items.find((i) => i.refModId === firstDone.refModId);
      assert.ok(kept && kept.artifactSha256 === firstDone.artifactSha256, "the item that succeeded before the kill must be kept with its recorded digest");
      assert.equal((await stat(keptFile)).mtimeMs, keptMtime, "the kept item must not be extracted again");
      const after = (await listRefMods(app, projectId)).length;
      assert.equal(after - before, 3, `the catalog must grow by exactly the batch's three items, grew by ${after - before}`);
      return { job_id: job.id, retry_job_id: final.id, killed_at: killedAt, stopped_status: stopped.status, stopped_items: stoppedItems, final_items: items.map((i) => ({ index: i.index, status: i.status, refModId: i.refModId, artifactSha256: i.artifactSha256 })), kept_before_kill: firstDone.refModId, catalog_delta: after - before };
    }
    if (cs.op === "cancel-create") {
      // Project-scope RefMods publish under <project>/refmods (with `.refmod-*.partial` temporaries).
      const storage = path.join(captures.project.path, "refmods");
      const listing = async () => (await listRefMods(app, projectId)).map((e) => e.id).sort();
      const [beforeIds, beforeFiles] = [await listing(), await treeOf(storage)];
      const job = await app.must("POST", `/api/v1/projects/${projectId}/ref-mods/jobs`, resolveCaptures(cs.request, captures));
      await app.waitForJobState(job.id, (j) => j.status === "running", 1800, "creation start");
      await app.must("POST", `/api/v1/jobs/${job.id}/cancel`, {});
      const done = await app.waitJob(job.id, { accept: ["canceled"], seconds: 1800 });
      const [afterIds, afterFiles] = [await listing(), await treeOf(storage)];
      assert.deepEqual(afterIds, beforeIds, "a canceled creation must leave no catalog entry");
      assert.deepEqual(afterFiles, beforeFiles, "a canceled creation must leave no file, partial or published, under the project's refmods/");
      return { job_id: done.id, status: done.status, catalog_unchanged: true, files_unchanged: true, files_checked: afterFiles.length };
    }
    throw new Error(`${cs.id}: unknown lifecycle op ${cs.op}`);
  }

  async function submitAndRender(cs, body) {
    const composed = body.refModIds?.length ? await app.call("POST", "/api/v1/video/ref-mods/compose", body) : null;
    if (composed) assert.ok(composed.status < 300, `${cs.id}: compose refused (${composed.status}): ${JSON.stringify(composed.value).slice(0, 1000)}`);
    const job = await app.must("POST", "/api/v1/video/jobs", body);
    const done = await app.waitJob(job.id);
    const output = await outputOf(app, done, captures);
    return { composed, done, output };
  }

  async function render(cs) {
    if (cs.curveImport) {
      const imported = await app.must("POST", "/api/v1/video/ref-mods/curves/import", cs.curveImport);
      captures.curve.fade_in = { type: "envelope", ...imported.curve };
    }
    if (cs.perFrameOf) {
      // A per-frame curve has one value per RefMod latent frame (gen-core refmod compose
      // `frame_strengths(e.frames)`), i.e. the entry's `latent.t`.
      const frames = captures[cs.perFrameOf].latent?.t ?? (await refModEntry(app, captures[cs.perFrameOf].refModId, projectId)).latent?.t;
      assert.ok(Number.isInteger(frames) && frames > 1, `${cs.id}: ${cs.perFrameOf} has no multi-frame latent shape`);
      captures.curve.perFrame = { type: "perFrame", values: Array.from({ length: frames }, (_, i) => Number((0.2 + (0.8 * i) / (frames - 1)).toFixed(4))) };
    }
    const body = resolveCaptures(cs.request, captures);
    const { composed, done, output } = await submitAndRender(cs, body);
    output.frames = await clipFrames(output.file);
    if (cs.expectFrames) assert.equal(output.frames, cs.expectFrames, `${cs.id}: the clip's frame count is wrong`);
    captures.renders[cs.id] = { file: output.file, sha256: output.sha256, job_id: done.id };
    const out = {
      job_id: done.id, backend: done.backend, worker: done.workerId, model: done.payload?.model, mode: done.payload?.mode,
      final_settings: done.payload, // the resolved request, incl. the server-pinned artifactSha256 per RefMod
      task: done.result?.task ?? done.result?.h3Task ?? null, checkpoint: done.result?.checkpoint ?? done.result?.h3Checkpoint ?? null,
      composition: composed?.value ?? null, output: { asset_id: output.assetId, sha256: output.sha256, bytes: output.bytes, frames: output.frames },
    };
    for (const [key, cmp] of [["sameAs", "le"], ["contrastWith", "gt"]]) {
      if (!cs[key]) continue;
      const other = captures.renders[cs[key]];
      assert.ok(other, `${cs.id}: ${cs[key]} has no output to compare`);
      const delta = await clipDelta(output.file, other.file);
      out[key === "sameAs" ? "same_as" : "contrast_with"] = { case: cs[key], mean_abs_delta: delta, identical_bytes: other.sha256 === output.sha256, threshold: cmp === "le" ? thresholds.sameMax : thresholds.contrastMin };
      if (cmp === "le") assert.ok(delta <= thresholds.sameMax, `${cs.id}: differs from ${cs[key]} by ${delta.toFixed(3)} > ${thresholds.sameMax}`);
      else assert.ok(delta > thresholds.contrastMin, `${cs.id}: moved only ${delta.toFixed(3)} from ${cs[key]} (needs > ${thresholds.contrastMin})`);
    }
    if (cs.baselineSha256) {
      try { out.preexisting_baseline = await judgePreexisting(cs, output, { baselineRun: inputs.baselineRun, thresholds, clipDeltaImpl: ctx.clipDeltaImpl }); } catch (error) { ctx.receipt.cases.find((r) => r.id === cs.id).preexisting_baseline = error.record ?? null; throw error; }
    }
    out.scores = await faceScores(app, cs, output, { captures, work });
    captures.scores[cs.id] = out.scores;
    out.face = faceVerdict(cs, out.scores, cs.baseline ? captures.scores[cs.baseline] : null, thresholds);
    out.gate_passed = out.face.passed;
    return out;
  }

  async function exchange(cs) {
    const dir = path.join(work, "exchange");
    if (cs.op === "export") {
      await mkdir(path.join(dir, "sceneworks_export"), { recursive: true });
      const files = [];
      for (const ref of cs.refmods) {
        for (const provenance of ["keep", "strip"]) {
          const bytes = await app.bytes(`/api/v1/ref-mods/${captures[ref].refModId}/export?provenance=${provenance}&format=safetensors&projectId=${projectId}`);
          const stem = `app_${ref.replace(/[^a-z0-9]/gi, "_")}_${provenance}`;
          await writeFile(path.join(dir, "sceneworks_export", `${stem}.safetensors`), bytes);
          files.push({ ref, provenance, stem, sha256: sha256(bytes), bytes: bytes.length });
        }
        await app.bytes(`/api/v1/ref-mods/${captures[ref].refModId}/export?format=sidecar&projectId=${projectId}`);
      }
      captures.exports = files;
      return { files, location: "runner-local exchange/sceneworks_export (derived from personal images; never uploaded)" };
    }
    if (cs.op === "upstream-resave") {
      const harness = path.join(env.H3RM_INFERENCE_CHECKOUT, "scripts", "ci", "refmod_upstream_exchange.py");
      await execFile(env.H3RM_UPSTREAM_PYTHON, ["-I", harness, "fetch", "--work", dir], { maxBuffer: 1 << 24 });
      // Run the harness through UPSTREAM_HARNESS_SHIM: its `load_upstream_core` executes core.py
      // without registering it in sys.modules, and core.py's dataclasses (with postponed
      // annotations) then fail on Python 3.12 before anything is written.
      const result = spawnSync(env.H3RM_UPSTREAM_PYTHON, ["-I", "-c", UPSTREAM_HARNESS_SHIM, harness, "upstream-resave", "--work", dir], { encoding: "utf8", maxBuffer: 1 << 24 });
      const reportFile = path.join(dir, "upstream_resave.json");
      if (!(await stat(reportFile).catch(() => null))) {
        const tail = String(result.stderr ?? "").trim().split(/\r?\n/).slice(-6).join(" | ");
        throw new Error(`the upstream re-save wrote no report (exit ${result.status ?? result.signal}): ${tail || "no output"}`);
      }
      const report = JSON.parse(await readFile(reportFile, "utf8"));
      assert.equal(result.status, 0, `upstream re-save differs: ${JSON.stringify(report.rows.filter((r) => !r.ok).map((r) => ({ stem: r.stem, problems: r.problems })))}`);
      return { status: report.status, torch: report.torch, upstream_commit: report.upstream_commit, rows: report.rows.map((r) => ({ stem: r.stem, ok: r.ok, problems: r.problems, latent_sha256: r.object.latent_sha256 })) };
    }
    if (cs.op === "reimport") {
      const rows = [];
      const metaKeys = ["name", "kind", "latent_h", "latent_w", "latent_t", "mode", "source", "source_shape", "pool", "optimize_steps", "tags", "description", "concept_type", "_format_version"];
      const metaOf = (buf) => { const n = Number(buf.readBigUInt64LE(0)); return JSON.parse(JSON.parse(buf.subarray(8, 8 + n).toString()).__metadata__.refmod_meta); };
      const tensorOf = (buf) => { const n = Number(buf.readBigUInt64LE(0)); return sha256(buf.subarray(8 + n)); };
      for (const file of captures.exports) {
        const bytes = await readFile(path.join(dir, "upstream_resaved", `${file.stem}.safetensors`));
        const imported = await app.must("POST", "/api/v1/ref-mods/import", { sources: [{ fileName: `${file.stem}_upstream.safetensors`, contentBase64: bytes.toString("base64") }], scope: "project", projectId });
        const entry = (imported.imported ?? [])[0];
        assert.ok(entry?.id, `${file.stem}: SceneWorks refused upstream's re-save: ${JSON.stringify(imported.rejected ?? imported).slice(0, 800)}`);
        const back = await app.bytes(`/api/v1/ref-mods/${entry.id}/export?provenance=strip&format=safetensors&projectId=${projectId}`);
        const original = await readFile(path.join(dir, "sceneworks_export", `${file.stem.replace(/_keep$/, "_strip")}.safetensors`));
        const a = metaOf(original), b = metaOf(back);
        // The name is the library's: an import never shadows an existing RefMod, so re-importing a
        // file whose name the original still holds is named by the documented uniqueness rule
        // (crates/sceneworks-core/src/refmod/portable.rs `unique_refmod_name`: "base (2)", "(3)"…,
        // within 120 characters), and the export writes the entry's name. Every other key must match.
        const differing = metaKeys.filter((k) => k !== "name" && JSON.stringify(a[k]) !== JSON.stringify(b[k]));
        assert.equal(tensorOf(back), tensorOf(original), `${file.stem}: the tensor changed across the round trip`);
        assert.deepEqual(differing, [], `${file.stem}: metadata changed across the round trip: ${differing.join(", ")}`);
        const nameRule = uniqueNameForm(b.name, a.name);
        assert.ok(nameRule, `${file.stem}: the re-imported name ${JSON.stringify(b.name)} is neither ${JSON.stringify(a.name)} nor its uniqueness form`);
        assert.equal(entry.name ?? b.name, b.name, `${file.stem}: the exported name differs from the catalog entry's`);
        rows.push({ stem: file.stem, refModId: entry.id, tensor_bit_exact: true, metadata_key_for_key: true, name: { original: a.name, reimported: b.name, rule: nameRule } });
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
        const entry = response.value?.imported?.[0];
        const got = entry ? "import" : "refuse";
        assert.equal(got, fixture.expect, `${fixture.name}: expected ${fixture.expect}, got ${got} (${JSON.stringify(response.value).slice(0, 500)})`);
        const row = { name: fixture.name, expect: fixture.expect, got, status: response.status };
        if (entry) {
          // Read it back through the product: kind and latent_t as the engine settled them.
          const bytes = await app.bytes(`/api/v1/ref-mods/${entry.id}/export?provenance=strip&format=safetensors&projectId=${projectId}`);
          const latent = readLatent(bytes);
          row.read = { kind: latent.meta?.kind, latent_t: latent.meta?.latent_t, tensor_frames: latent.shape[2] };
          assert.equal(row.read.kind, fixture.read.kind, `${fixture.name}: kind`);
          assert.equal(row.read.latent_t, fixture.read.latent_t, `${fixture.name}: latent_t`);
          assert.equal(row.read.tensor_frames, fixture.read.latent_t, `${fixture.name}: tensor frames`);
        }
        rows.push(row);
      }
      return { rows };
    }
    if (cs.op === "community") {
      const body = resolveCaptures(cs.request, captures);
      const response = await app.must("POST", "/api/v1/ref-mods/import", body);
      const job = response.job ?? response.jobs?.[0];
      assert.ok(job?.id, "the Hugging Face import must queue a download job");
      const done = await app.waitJob(job.id, { seconds: 3600, accept: ["completed", "failed"] });
      // refmod_import_jobs.rs: one record per item {index, refModId, source: "<repo>/<file>", status, code?, error?}.
      const items = done.result?.items ?? await app.resultItems(done.id);
      const bySource = (file) => items.find((i) => i.source === `${COMMUNITY.repo}/${file}`);
      for (const f of cs.expect.imported) assert.equal(bySource(f)?.status, "imported", `${f} was not imported: ${JSON.stringify(bySource(f) ?? null)}`);
      for (const f of cs.expect.refused) assert.equal(bySource(f)?.status, "rejected", `${f} was not refused: ${JSON.stringify(bySource(f) ?? null)}`);
      return { repo: COMMUNITY.repo, revision: COMMUNITY.revision, license: COMMUNITY.license, license_acknowledged: true, job_id: done.id, items: items.map((i) => ({ source: i.source, status: i.status, code: i.code ?? null, error: i.error ?? null, refModId: i.refModId })) };
    }
    throw new Error(`${cs.id}: unknown import op ${cs.op}`);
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
      // A synthetic (non-personal) [24, 16, 128, 128] RefMod: 65,536 tokens, 12.6 MB, inside the
      // 32 MiB file bound; at 7 copies it exceeds the engine's 429,408-token ceiling.
      const oversized = safetensorsBytes({ meta: META({ name: "sw6062 oversized", kind: "video", latent_t: 16, latent_h: 128, latent_w: 128, mode: "training" }), shape: [1, 24, 16, 128, 128] });
      const imported = await app.must("POST", "/api/v1/ref-mods/import", { sources: [{ fileName: "sw6062_oversized.safetensors", contentBase64: oversized.toString("base64") }], scope: "project", projectId });
      assert.ok(imported.imported?.[0]?.id, "the oversized synthetic RefMod must import (it is within the file bound)");
      captures.oversized = { refModId: imported.imported[0].id };
      const body = resolveCaptures(cs.request, captures);
      const composed = await app.call("POST", "/api/v1/video/ref-mods/compose", body);
      const response = await app.call("POST", "/api/v1/video/jobs", body);
      for (const [label, r] of [["compose", composed], ["submit", response]]) {
        assert.ok(r.status >= 400 && r.status < 500, `${label}: a stack above the token ceiling must be refused, got ${r.status}`);
        const message = JSON.stringify(r.value);
        assert.ok(message.includes("458752") && message.includes("429408"), `${label}: the refusal must name the total and the 429,408-token ceiling: ${message.slice(0, 500)}`);
      }
      return { compose_status: composed.status, submit_status: response.status, message: JSON.stringify(response.value).slice(0, 2000) };
    }
    throw new Error(`${cs.id}: unknown refusal op ${cs.op}`);
  }

  // PNG and JSON curve presets survive export -> import, and the compose preview samples the same
  // curve from every representation (envelope, imported JSON, imported PNG, legacy name).
  async function curves(cs) {
    const envelope = { direction: "concept_at_start", shape: "ease", value: 0.8 };
    const rows = {};
    for (const format of ["json", "png"]) {
      const exported = await app.must("POST", "/api/v1/video/ref-mods/curves/export", { curve: envelope, format, name: `sw6062-${format}` });
      const imported = await app.must("POST", "/api/v1/video/ref-mods/curves/import", { data: exported.data });
      assert.deepEqual(imported.curve, envelope, `${format}: the imported curve differs from the exported one`);
      rows[format] = { file_name: exported.fileName, mime_type: exported.mimeType, sha256: sha256(Buffer.from(exported.data, "base64")), imported: imported.curve };
    }
    const preview = async (curve) => {
      const composed = await app.must("POST", "/api/v1/video/ref-mods/compose", { projectId, model: "minimax_h3", mode: "text_to_video", width: inputs.options.render.width, height: inputs.options.render.height, fps: inputs.options.render.fps, duration: inputs.options.render.duration, refModIds: [{ id: captures[cs.refmod.replace(/\.refModId$/, "")].refModId, strength: 1, options: { frameCurve: { type: "envelope", ...curve } } }] });
      return composed.frameCurves?.[0]?.points;
    };
    const samples = { envelope: await preview(envelope), json: await preview(rows.json.imported), png: await preview(rows.png.imported) };
    assert.ok(Array.isArray(samples.envelope) && samples.envelope.length > 1, "compose must preview the frame curve samples");
    assert.deepEqual(samples.json, samples.envelope, "the JSON preset previews a different curve");
    assert.deepEqual(samples.png, samples.envelope, "the PNG preset previews a different curve");
    return { presets: rows, preview_points: samples.envelope.length, previews_agree: true };
  }

  // Settings survive a saved preset (re-applied to a new submission) and replay of the finished job.
  // The preset stores no file pins by design; once submitted, both carry the same RefMod rows, pinned artifact digests and composition, and render the same.
  async function settings(cs) {
    const original = ctx.receipt.cases.find((r) => r.id === cs.of);
    assert.equal(original?.status, "passed", `${cs.id}: ${cs.of} did not pass`);
    const pinned = (payload) => ({ refModIds: payload.refModIds, refModComposition: payload.refModComposition ?? null });
    const preset = await app.must("POST", `/api/v1/recipe-presets?scope=project&projectId=${projectId}`, {
      name: `sw6062 ${cs.of}`, model: original.final_settings.model, workflow: original.final_settings.mode,
      defaults: { prompt: original.final_settings.prompt, ...pinned(original.final_settings) },
    });
    const stored = (await app.must("GET", `/api/v1/recipe-presets?scope=project&projectId=${projectId}`)).find?.((p) => p.id === preset.id) ?? preset;
    assert.deepEqual(pinned(stored.defaults ?? {}), presetRefModSettings(pinned(original.final_settings)), "the saved preset changed the RefMod settings");
    const reapplied = await submitAndRender(cs, { ...resolveCaptures(ctx.plan.cases.find((x) => x.id === cs.of).request, captures), ...pinned(stored.defaults) });
    const duplicate = await app.must("POST", `/api/v1/jobs/${original.job_id}/duplicate`, { payloadChanges: {} });
    const replayed = await app.waitJob(duplicate.id);
    const replayOutput = await outputOf(app, replayed, captures);
    for (const [label, payload] of [["preset", reapplied.done.payload], ["replay", replayed.payload]]) {
      assert.deepEqual(pinned(payload), pinned(original.final_settings), `${label}: resolved RefMod settings or pinned digests differ from the original`);
    }
    const originalFile = captures.renders[cs.of].file;
    const measure = ctx.clipDeltaImpl ?? clipDelta;
    const deltas = { preset: await measure(reapplied.output.file, originalFile), replay: await measure(replayOutput.file, originalFile) };
    for (const [label, delta] of Object.entries(deltas)) assert.ok(delta <= thresholds.sameMax, `${label}: render differs from the original by ${delta.toFixed(3)}`);
    return { preset_id: preset.id, preset_job_id: reapplied.done.id, replay_job_id: replayed.id, settings_identical: true, mean_abs_delta: deltas };
  }

  // ComfyUI reference lane — upstream extract_mod.py on the AT2 numeric inputs (same files, same
  // order), compared with the campaign's own extraction within the documented tolerances.
  async function comfyExtract(cs) {
    const ours = readLatent(await readFile(path.join(work, "exchange", "sceneworks_export", `app_${cs.of.replace(/[^a-z0-9]/gi, "_")}_strip.safetensors`)));
    const [a] = inputs.selection.subjects;
    const images = inputs.selection.persons[a].creation.slice(0, 2).map((e) => path.join(inputs.assetRoot, e.file));
    // extract_mod.py's --output is a directory; it writes `<output>/<name>.safetensors`.
    const outDir = path.join(work, "comfy"), out = path.join(outDir, `${cs.id}.safetensors`);
    await mkdir(outDir, { recursive: true });
    await rm(out, { force: true });
    const mode = cs.mode === "identity" ? ["--mode", "encode", "--resolution", "1024", "--max-tokens", "8192", "--concept-type", "identity"] : ["--mode", "training", "--identity", cs.mode === "refined" ? "500" : "0", "--pool", "16", "--latent-frames", "16", "--max-tokens", "5120"];
    // The app's load-time caps are the upstream node's (240 video frames, no still shrink before the
    // resize); the standalone extractor defaults to 60 frames and shrinks long edges over 2048.
    const args = [path.join(ctx.inputs.request.comfy.node_dir, "extract_mod.py"), ...images.flatMap((i) => ["--image", i]), "--video", captures.media.video, "--vae", ctx.inputs.request.comfy.vae, "--name", cs.id, "--output", outDir, "--max-frames", "240", "--max-edge", "16384", ...mode];
    // The same card as the campaign; the extractor's output names the images, so it stays in the run directory.
    const gpu = inputs.options.cudaUuid ? { CUDA_VISIBLE_DEVICES: inputs.options.cudaUuid } : {};
    const run = (ctx.spawnImpl ?? spawnSync)(ctx.inputs.request.comfy.python, args, { encoding: "utf8", maxBuffer: 1 << 24, env: { ...process.env, ...gpu } });
    await writeFile(path.join(outDir, `${cs.id}.log`), `${run.stdout ?? ""}\n${run.stderr ?? ""}`);
    assert.equal(run.status, 0, `upstream extract_mod.py failed (exit ${run.status})`);
    const theirs = readLatent(await readFile(out));
    const distance = latentDistance(ours, theirs);
    const bound = cs.mode === "identity" ? { metric: "worstFrameRelativeL2", max: thresholds.latentEncodeFrameRelL2 } : cs.mode === "pooled" ? { metric: "peakRelative", max: thresholds.latentPooledPeakRel } : { metric: "relativeL2", max: thresholds.latentRefinedRelL2 };
    assert.ok(distance[bound.metric] <= bound.max, `${cs.id}: ${bound.metric} ${distance[bound.metric].toExponential(3)} exceeds ${bound.max}`);
    return { of: cs.of, shape: ours.shape, distance, bound, cpu_independent_math: "crates/sceneworks-core refmod test_vectors (upstream pure-math vectors, CPU)" };
  }

  // ComfyUI reference lane — the same seeded settings through the operator's reference workflow,
  // scored by the same face-likeness jobs and compared with the campaign's scores.
  async function comfyRender(cs) {
    const exportDir = path.join(work, "exchange", "sceneworks_export");
    const refmods = cs.refmodFiles.map((name) => path.join(exportDir, name));
    for (const file of refmods) await stat(file).catch(() => { throw new Error(`${path.basename(file)} is missing from the campaign run directory (AT2 exports)`); });
    const body = resolveCaptures(cs.request, captures);
    const template = JSON.parse(await readFile(path.join(FIXTURES, "comfy-reference-workflow.json"), "utf8"));
    // The reference node picks RefMods by file name from its own folder, in up to eight slots.
    // The node caches a loaded RefMod by name for the server's lifetime, so the name carries the digest.
    const names = [];
    for (const file of refmods) names.push(`${path.basename(file, ".safetensors")}_${(await fileSha256(file)).slice(0, 12)}`);
    await mkdir(ctx.inputs.request.comfy.refmods_dir, { recursive: true });
    for (const [i, file] of refmods.entries()) await copyFile(file, path.join(ctx.inputs.request.comfy.refmods_dir, `${names[i]}.safetensors`));
    const slots = Object.fromEntries(Array.from({ length: 8 }, (_, i) => [`REFMOD_${i + 1}`, names[i] ?? "(none)"]));
    const size = h3AdmittedSize(body), frames = h3FrameCount(body);
    const workflow = fillComfyWorkflow(template, { ...slots, PROMPT: body.prompt, SEED: body.seed, STEPS: body.advanced.steps, WIDTH: size.width, HEIGHT: size.height, FRAMES: frames });
    const comfy = ctx.inputs.request.comfy.url.replace(/\/$/, "");
    const queued = await (await fetch(`${comfy}/prompt`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ prompt: workflow }) })).json();
    // ComfyUI's refusal lists every installed model and RefMod name: keep only which node failed and how.
    const refusal = [queued.error?.type, ...Object.entries(queued.node_errors ?? {}).map(([id, n]) => `${id} ${n.class_type}: ${(n.errors ?? []).map((e) => `${e.type} ${e.extra_info?.input_name ?? ""}`.trim()).join(", ")}`)].filter(Boolean).join("; ");
    assert.ok(queued.prompt_id, `ComfyUI refused the workflow: ${refusal.slice(0, 1000)}`);
    const history = await app.waitFor(async () => {
      const entry = (await (await fetch(`${comfy}/history/${queued.prompt_id}`)).json())[queued.prompt_id];
      // ComfyUI records a failed prompt in its history too; stop on it instead of waiting 4 h.
      if (entry?.status?.status_str === "error") throw Object.assign(new Error(`ComfyUI render: prompt ${queued.prompt_id} failed`), { fatal: true });
      return entry?.outputs && entry;
    }, 4 * 3600, "ComfyUI render");
    const media = Object.values(history.outputs).flatMap((o) => [...(o.gifs ?? []), ...(o.videos ?? []), ...(o.images ?? [])]).find((m) => /\.(mp4|webm|mov)$/i.test(m.filename));
    assert.ok(media, "the ComfyUI workflow produced no video output");
    const bytes = Buffer.from(await (await fetch(`${comfy}/view?${new URLSearchParams({ filename: media.filename, subfolder: media.subfolder ?? "", type: media.type ?? "output" })}`)).arrayBuffer());
    const file = path.join(work, "comfy", `${cs.id.replace(/[^a-z0-9.-]/gi, "_")}${path.extname(media.filename)}`);
    await mkdir(path.dirname(file), { recursive: true });
    await writeFile(file, bytes);
    const scores = await faceScores(app, cs, { file }, { captures, work });
    const ours = campaignReceipt.cases.find((r) => r.id === cs.of)?.scores ?? captures.scores[cs.of];
    assert.ok(ours, `${cs.of} has no campaign scores to compare`);
    const verdictOf = comfyVerdict(cs, ours, scores, captures.scores["at3.base.text-only"], thresholds);
    return { of: cs.of, prompt_id: queued.prompt_id, settings: { prompt: body.prompt, seed: body.seed, steps: body.advanced.steps, ...size, frames, workflow_sha256: sha256(Buffer.from(JSON.stringify(template))) }, output: { sha256: sha256(bytes), bytes: bytes.length }, scores, face: verdictOf, gate_passed: verdictOf.passed };
  }
}

/** Fill `{{KEY}}` placeholders in an API-format ComfyUI workflow; refuse leftovers. Numbers stay strings: ComfyUI converts them. */
export function fillComfyWorkflow(template, values) {
  let text = JSON.stringify(template);
  for (const [key, value] of Object.entries(values)) text = text.split(`{{${key}}}`).join(String(value).replace(/\\/g, "\\\\").replace(/"/g, '\\"'));
  const left = text.match(/\{\{[A-Z_]+\}\}/g);
  assert.ok(!left, `workflow placeholders left unfilled: ${left?.join(", ")}`);
  return JSON.parse(text);
}

async function main() {
  const phase = process.argv[2];
  assert.ok(["preflight", "campaign", "comfy-reference", "baseline"].includes(phase), "usage: h3-refmod-terminal.mjs preflight|campaign|comfy-reference|baseline");
  const env = { ...process.env, H3RM_PHASE: phase };
  if (phase === "preflight") {
    const { receipt } = await preflight(env);
    console.log(JSON.stringify({ status: receipt.status, ...receipt.preflight.plan, files_verified: receipt.preflight.selection.files_verified, subjects: receipt.preflight.selection.subjects }));
    return;
  }
  // One Metal model job per Mac at a time (the shared host lock); a re-exec holds it for the run.
  if (env.H3RM_BACKEND === "mlx" && process.platform === "darwin" && await enterMacMetalExecution(24 * 3600)) return;
  if (phase === "baseline") {
    const result = await baseline(env);
    console.log(JSON.stringify({ case_id: result.case_id, status: result.status, output_sha256: result.output_sha256 ?? null, request_sha256: result.request_sha256, baseline_repeat: result.baseline_repeat ?? null, error: result.error ?? null }));
    if (result.status !== "passed") process.exitCode = 1;
    return;
  }
  const receipt = await campaign(env);
  console.log(JSON.stringify(summarize(receipt)));
  if (receipt.status !== "passed") process.exitCode = 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((error) => { console.error(error.message); process.exitCode = 1; });
}
