#!/usr/bin/env node
import { legacySortedValue as stable, legacySortedJson } from "./lib/canonical-json.mjs";
import { sha256 as sha256Bytes, fileSha256 as sha256File } from "./lib/file-sha256.mjs";

import { enterMacMetalExecution, metalChildOptions } from "./lib/apple-metal-execution-lock.mjs";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { link, mkdir, mkdtemp, readFile, readdir, realpath, rename, rm, stat, writeFile } from "node:fs/promises";
import { readFileSync } from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

import { providerClosureDigest } from "./inference-closure-digest.mjs";
import { connectWatchdogCompletion } from "./lib/watchdog-completion.mjs";
import { hashArtifactInventory } from "./hash-artifact-inventory.mjs";
import { OWNED_ACCOUNTING_KIND, validateOwnedProcessAccountingRecord } from "./lib/flux3-owned-accounting-contract.mjs";
import { identityRuntimeResidentBytes, ltx25CalibrationSuffix } from "./lib/memory-catalog.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CALIBRATION_SCHEMA = JSON.parse(
  readFileSync(path.join(ROOT, "packages/schemas/memory-calibration.schema.json"), "utf8"),
);
/**
 * sc-22514: the ANCHOR PLAN schema. One anchor per (modelId, tier, backend lane) is the entire
 * measurement obligation of epic 22505, and the plan format is where that is made structural — see
 * the schema's own `$comment`.
 */
export const ANCHOR_PLAN_SCHEMA = JSON.parse(
  readFileSync(path.join(ROOT, "packages/schemas/memory-anchor-plan.schema.json"), "utf8"),
);
export const ANCHOR_PLAN_PATH = "config/memory-calibration-plan.json";
export const HARNESS_VERSION = "sceneworks-memory-v5";
// sc-18864 bumped the RECORD SHAPE (per-phase `deviceBytes`/`wiredBytes` removed) without changing
// the measuring instrument, so the bundle schema version moves and the harness version does not.
export const SCHEMA_VERSION = 6;
// sc-21715: the record-status universe, READ from the bundle schema rather than transcribed here, so
// a status added there cannot leave a downstream tally silently partial. Every consumer that
// partitions a bundle by status (`summary.calibrationRunsByStatus`) derives its keys from this list.
export const RECORD_STATUSES = Object.freeze([...CALIBRATION_SCHEMA.$defs.record.properties.status.enum]);
export const REQUIRED_SCENARIOS = [
  "exact_fit", "unknown_budget", "stale_evidence", "warm_repeat",
  "cancel", "error", "loadability", "overlay",
];
const RUNGS = [
  "resident", "staged_residency", "bounded_decode",
  "bounded_attention", "bounded_transformer_residency",
];
const RUNG_SET = new Set(RUNGS);
/// Persisted spellings of `gen_core::LoadShape`. Eager and deferred measurements are not
/// interchangeable, so this is a receipt axis rather than a fingerprint naming convention.
export const LOAD_SHAPES = ["eager_materialization", "deferred_materialization"];
export const LTX25_TRANSFORMER_VARIANTS = ["distilled", "dev"];
export const LTX25_DECODERS = ["conv", "diffvae"];
// The public authority is intentionally fixed here as well as in the native adapter: the harness
// must reject a merely SHA-shaped snapshot before it hashes hundreds of GiB or starts Metal work.
// The focused selector test binds these literals back to config/download-pattern-evidence.json.
export const LTX25_CAPTURE_REPOSITORY = "SceneWorks/ltx-2.5-mlx";
export const LTX25_CAPTURE_REVISION = "081658ce6886cacba20817ce0359bbefef706ff2";
// SW-7285: off-Mac the packed q4/q8 LTX-2.5 tiers install from the Candle-native GGML twin. A Candle
// q4/q8 capture binds its tier root there (`--ltx25-tier-snapshot-root`) while the enhancer and the
// official refinement LoRA stay in the MLX bundle above.
export const LTX25_CANDLE_TWIN_REPOSITORY = "SceneWorks/ltx-2.5-candle";
export const LTX25_CANDLE_TWIN_REVISION = "7ff1e7230bb555f37c55cd55a343e51289e3897e";
const PHYSICAL_MLX_SESSION_OUTPUT_ROLES = Object.freeze([
  "request", "selected_rgb", "reference_rgb",
]);
const PHYSICAL_MLX_AV_SESSION_OUTPUT_ROLES = Object.freeze([
  "request", "selected_av", "reference_av",
]);
const PHYSICAL_MLX_PROVIDER_OUTPUT_ROLES = Object.freeze([
  "selected_rgb", "reference_rgb",
]);
const PHYSICAL_MLX_AV_PROVIDER_OUTPUT_ROLES = Object.freeze([
  "selected_av", "reference_av",
]);
// sc-22738: a video capture is ONE measured render, so a single-render A/V session carries the
// `selected_av` receipt alone — there is no warm repeat to file as `reference_av`. Sessions that
// carry both roles were captured under the previous two-render arm and stay valid as they are.
const PHYSICAL_MLX_SINGLE_AV_SESSION_OUTPUT_ROLES = Object.freeze(["request", "selected_av"]);
const PHYSICAL_MLX_SINGLE_AV_PROVIDER_OUTPUT_ROLES = Object.freeze(["selected_av"]);
const PHYSICAL_MLX_RGB_BASENAME = /^(implan-[0-9a-f]{20})-(selected_rgb|reference_rgb)-([1-9][0-9]*)x([1-9][0-9]*)-([0-9a-f]{64})\.rgb$/;
const PHYSICAL_MLX_AV_BASENAME = /^(implan-[0-9a-f]{20})-(selected_av|reference_av)-([1-9][0-9]*)x([1-9][0-9]*)-f([1-9][0-9]*)-([0-9a-f]{64})\.avbin$/;

function physicalMlxExpectedRoles(outputs, includeRequest) {
  const hasAv = outputs?.some((output) => output?.role === "selected_av" || output?.role === "reference_av");
  if (!hasAv) return includeRequest ? PHYSICAL_MLX_SESSION_OUTPUT_ROLES : PHYSICAL_MLX_PROVIDER_OUTPUT_ROLES;
  const hasReferenceAv = outputs.some((output) => output?.role === "reference_av");
  if (!hasReferenceAv) {
    return includeRequest ? PHYSICAL_MLX_SINGLE_AV_SESSION_OUTPUT_ROLES : PHYSICAL_MLX_SINGLE_AV_PROVIDER_OUTPUT_ROLES;
  }
  return includeRequest ? PHYSICAL_MLX_AV_SESSION_OUTPUT_ROLES : PHYSICAL_MLX_AV_PROVIDER_OUTPUT_ROLES;
}


function validateExactOutputReceipts(outputs, expectedRoles, label) {
  if (!Array.isArray(outputs) || outputs.length !== expectedRoles.length) {
    fail(`${label} requires exactly ${expectedRoles.length} typed output receipts`);
  }
  const roles = new Set();
  const paths = new Set();
  for (const output of outputs) {
    object(output, `${label}[]`);
    text(output.role, `${label}[].role`);
    text(output.path, `${label}[].path`);
    if (!/^[0-9a-f]{64}$/.test(output.sha256)) {
      fail(`${label}[].sha256 must be a lowercase SHA-256 digest`);
    }
    if (!Number.isSafeInteger(output.bytes) || output.bytes <= 0) {
      fail(`${label}[].bytes must be a positive safe integer`);
    }
    if (roles.has(output.role)) fail(`${label} repeats output role ${output.role}`);
    if (paths.has(output.path)) fail(`${label} repeats output path ${output.path}`);
    roles.add(output.role);
    paths.add(output.path);
  }
  const expected = new Set(expectedRoles);
  if (roles.size !== expected.size || [...roles].some((role) => !expected.has(role))) {
    fail(`${label} must contain exactly ${expectedRoles.join(", ")}`);
  }
}

function physicalMlxRgbMetadata(output, label) {
  const match = path.posix.basename(output.path).match(PHYSICAL_MLX_RGB_BASENAME);
  if (!match || match[2] !== output.role) {
    fail(`${label} path must bind its logical case, RGB role, dimensions, and content digest`);
  }
  const width = Number(match[3]);
  const height = Number(match[4]);
  const expectedBytes = width * height * 3;
  if (!Number.isSafeInteger(expectedBytes) || output.bytes !== expectedBytes) {
    fail(`${label} byte count must equal its encoded RGB dimensions`);
  }
  if (output.sha256 !== match[5]) {
    fail(`${label} SHA-256 must match its content-addressed filename`);
  }
  return { logicalCaseId: match[1], width, height };
}

function physicalMlxAvMetadata(output, label) {
  const match = path.posix.basename(output.path).match(PHYSICAL_MLX_AV_BASENAME);
  if (!match || match[2] !== output.role) {
    fail(`${label} path must bind its logical case, A/V role, geometry, frames, and content digest`);
  }
  if (output.sha256 !== match[6]) {
    fail(`${label} SHA-256 must match its content-addressed filename`);
  }
  return {
    logicalCaseId: match[1],
    width: Number(match[3]),
    height: Number(match[4]),
    frames: Number(match[5]),
  };
}

export function parsePhysicalMlxAvContent(bytes, label = "physical MLX A/V output") {
  const magic = Buffer.from("SCENEWORKS_AV1\0", "ascii");
  if (bytes.length < 45 || !bytes.subarray(0, magic.length).equals(magic)) {
    fail(`${label} must begin with the canonical SCENEWORKS_AV1 header`);
  }
  let offset = magic.length;
  const width = bytes.readUInt32LE(offset); offset += 4;
  const height = bytes.readUInt32LE(offset); offset += 4;
  const frames = bytes.readUInt32LE(offset); offset += 4;
  const fps = bytes.readUInt32LE(offset); offset += 4;
  const sampleRateHz = bytes.readUInt32LE(offset); offset += 4;
  const channels = bytes.readUInt16LE(offset); offset += 2;
  const sampleCount = Number(bytes.readBigUInt64LE(offset)); offset += 8;
  if (![width, height, frames, fps, sampleRateHz, channels, sampleCount]
      .every((value) => Number.isSafeInteger(value) && value > 0)) {
    fail(`${label} canonical A/V header contains a zero or unsafe dimension`);
  }
  for (let frame = 0; frame < frames; frame += 1) {
    if (offset + 16 > bytes.length) fail(`${label} frame ${frame} header is truncated`);
    const frameWidth = bytes.readUInt32LE(offset); offset += 4;
    const frameHeight = bytes.readUInt32LE(offset); offset += 4;
    const pixelLength = Number(bytes.readBigUInt64LE(offset)); offset += 8;
    const expected = frameWidth * frameHeight * 3;
    if (frameWidth !== width || frameHeight !== height || !Number.isSafeInteger(expected)
        || pixelLength !== expected || offset + pixelLength > bytes.length) {
      fail(`${label} frame ${frame} does not match the canonical RGB geometry`);
    }
    offset += pixelLength;
  }
  const pcmBytes = sampleCount * 4;
  if (!Number.isSafeInteger(pcmBytes) || offset + pcmBytes !== bytes.length) {
    fail(`${label} PCM payload length does not match sampleCount`);
  }
  return {
    width, height, frames, fps, sampleRateHz, channels, sampleCount,
    pcmSha256: createHash("sha256").update(bytes.subarray(offset)).digest("hex"),
  };
}

function physicalMlxOutputMetadata(output, label) {
  return output.role === "selected_av" || output.role === "reference_av"
    ? physicalMlxAvMetadata(output, label)
    : physicalMlxRgbMetadata(output, label);
}

function validatePhysicalMlxSessionReceipts(session) {
  const sourceDirectory = path.posix.dirname(session.sourcePath);
  if (session.sourcePath !== `${sourceDirectory}/${session.id}.log`) {
    fail(`${session.id}: physical MLX sourcePath must be named from the session id`);
  }
  const request = session.outputs.find((output) => output.role === "request");
  if (request.path !== `${sourceDirectory}/${session.id}.request.json`) {
    fail(`${session.id}: request receipt must share the source directory and session id`);
  }
  for (const output of session.outputs.filter((candidate) => candidate.role !== "request")) {
    if (path.posix.dirname(output.path) !== sourceDirectory) {
      fail(`${session.id}: physical MLX RGB receipts must share the source directory`);
    }
    physicalMlxOutputMetadata(output, `${session.id}.${output.role}`);
  }
}

function validatePhysicalMlxOutputsAgainstRecord(record, session) {
  for (const output of session.outputs.filter((candidate) => candidate.role !== "request")) {
    const metadata = physicalMlxOutputMetadata(output, `${session.id}.${output.role}`);
    if (metadata.logicalCaseId !== record.logicalCaseId
        || metadata.width !== record.target.geometry.width
        || metadata.height !== record.target.geometry.height
        || (metadata.frames !== undefined && metadata.frames !== record.target.geometry.frames)) {
      fail(`${record.id}: physical MLX output receipt does not match the measured logical case geometry`);
    }
  }
  // A typed audio comparison is selected-versus-REFERENCE PCM, so it is coupled to the
  // `reference_av` receipt, not to the A/V kind as such: a single-render video session (sc-22738)
  // carries `selected_av` and no audio comparison.
  const hasReferenceAv = session.outputs.some((output) => output.role === "reference_av");
  if (hasReferenceAv !== (record.quality.audio !== undefined)) {
    fail(`${record.id}: physical MLX reference A/V receipt and typed audio quality must be present together`);
  }
  if (hasReferenceAv) validateAudioQuality(record);
}

function validateAudioQuality(record) {
  const audio = record.quality.audio;
  object(audio, `${record.id}.quality.audio`);
  if (audio.result !== "passed") fail(`${record.id}: A/V audio quality did not pass`);
  for (const field of ["sampleRateHz", "channels", "sampleCount"]) {
    if (!Number.isSafeInteger(audio[field]) || audio[field] <= 0) {
      fail(`${record.id}.quality.audio.${field} must be a positive safe integer`);
    }
  }
  for (const field of ["selectedPcmSha256", "referencePcmSha256"]) {
    if (!/^[0-9a-f]{64}$/.test(audio[field])) {
      fail(`${record.id}.quality.audio.${field} must be a lowercase SHA-256 digest`);
    }
  }
  for (const metric of [
    "maximumAbsoluteError", "meanAbsoluteError", "rootMeanSquareError",
    "maximumAbsoluteErrorThreshold", "meanAbsoluteErrorThreshold",
    "rootMeanSquareErrorThreshold",
  ]) number(audio[metric], `${record.id}.quality.audio.${metric}`);
  if (audio.maximumAbsoluteError > audio.maximumAbsoluteErrorThreshold
      || audio.meanAbsoluteError > audio.meanAbsoluteErrorThreshold
      || audio.rootMeanSquareError > audio.rootMeanSquareErrorThreshold) {
    fail(`${record.id}: audio quality threshold exceeded`);
  }
}

export function validatePhysicalMlxAvContentsAgainstRecord(record, avContents, label) {
  if (avContents.size === 0) return;
  const selected = avContents.get("selected_av");
  const reference = avContents.get("reference_av");
  const outputFps = record.diagnostics?.measurements?.find(
    (measurement) => measurement.name === "outputFps",
  )?.value;
  const measurement = (name) => record.diagnostics?.measurements?.find((entry) => entry.name === name)?.value;
  if (!selected) fail(`${label}: an A/V session must carry the selected_av render`);
  if (!reference) {
    // sc-22738: one measured render, no reference. The track's identity is bound to the record's
    // own `audio*` measurements instead of a selected-versus-reference `quality.audio` block.
    if (record.quality.audio !== undefined) {
      fail(`${label}: typed audio quality needs a reference_av render this session did not make`);
    }
    if (selected.width !== record.target.geometry.width
        || selected.height !== record.target.geometry.height
        || selected.frames !== record.target.geometry.frames
        || selected.fps !== outputFps
        || selected.sampleRateHz !== measurement("audioSampleRate")
        || selected.channels !== measurement("audioChannels")
        || selected.sampleCount !== measurement("audioSamples")) {
      fail(`${label}: canonical A/V header differs from measured video/audio identity`);
    }
    return;
  }
  validateAudioQuality(record);
  const audio = record.quality.audio;
  for (const content of [selected, reference]) {
    if (!content
        || content.width !== record.target.geometry.width
        || content.height !== record.target.geometry.height
        || content.frames !== record.target.geometry.frames
        || content.fps !== outputFps
        || content.sampleRateHz !== audio.sampleRateHz
        || content.channels !== audio.channels
        || content.sampleCount !== audio.sampleCount) {
      fail(`${label}: canonical A/V header differs from measured video/audio identity`);
    }
  }
  if (selected.pcmSha256 !== audio.selectedPcmSha256
      || reference.pcmSha256 !== audio.referencePcmSha256) {
    fail(`${label}: canonical A/V PCM hashes differ from quality.audio`);
  }
}

export function physicalMlxSessionId({
  kind, logicalCaseId, capturedAt, repositories, hardware, stdoutSha256,
}) {
  return `ims-${digest({
    kind,
    logicalCaseId,
    capturedAt,
    repositories,
    hardware,
    stdoutSha256,
  }).slice(0, 20)}`;
}

function physicalMlxDerivation(sessionId) {
  const direct = { kind: "direct", sourceSessionIds: [sessionId] };
  return {
    memory: direct,
    quality: direct,
    negativeMutation: direct,
    lifecycle: direct,
    loadability: direct,
    overlay: direct,
    justification: "Exact physical MLX provider response, artifact inventory, and selected/reference outputs are preserved as immutable capture receipts.",
  };
}

// sc-18864. The immutable provider-stdout receipts under `docs/calibration/` were emitted by the
// schema-v4 adapter, which wrote `deviceBytes` and `wiredBytes` as verbatim copies of
// `allocatorBytes`. The receipts are byte-immutable provenance and must NOT be rewritten, so the
// v4 -> v5 projection happens here, during reconstruction, and only for a receipt that actually
// carries the aliasing the adapter is known to have produced. A receipt whose aliases are NOT
// copies is refused outright rather than normalised: it would mean the adapter measured something
// the field names claimed, and this projection would be discarding a real reading.
export function projectPhaseMetricsToSchemaV5(observedMemory, label) {
  if (!observedMemory || typeof observedMemory !== "object") return observedMemory;
  const projected = {};
  for (const [phaseName, values] of Object.entries(observedMemory)) {
    if (!values || typeof values !== "object" || !("deviceBytes" in values || "wiredBytes" in values)) {
      projected[phaseName] = values;
      continue;
    }
    const { deviceBytes, wiredBytes, ...rest } = values;
    for (const [alias, aliasValue] of [["deviceBytes", deviceBytes], ["wiredBytes", wiredBytes]]) {
      if (aliasValue !== rest.allocatorBytes) {
        fail(`${label}.${phaseName}.${alias} is ${aliasValue}, not a copy of allocatorBytes ${rest.allocatorBytes}`);
      }
    }
    projected[phaseName] = rest;
  }
  return projected;
}

function recordFromPhysicalMlxResponse(providerResponse, request, session) {
  const { sourceCapture, ...fragment } = providerResponse;
  if (fragment.observedMemory) {
    fragment.observedMemory = projectPhaseMetricsToSchemaV5(
      fragment.observedMemory,
      `${session.id}.providerResponse.observedMemory`,
    );
  }
  const planned = request.planned;
  const baseInput = sourceCapture.inputs.find((input) => input?.role === "base");
  const record = {
    ...fragment,
    artifact: { ...fragment.artifact, inventorySha256: baseInput.sha256 },
    logicalCaseId: planned.logicalCaseId,
    evidenceScope: planned.evidenceScope,
    backend: planned.backend,
    loadShape: fragment.loadShape,
    repositories: request.repositories,
    hardware: request.hardware,
    target: planned.target,
    strategy: fragment.strategy,
    ...(planned.sourceProvenance ? { sourceProvenance: planned.sourceProvenance } : {}),
    calibrationFingerprint: planned.calibrationFingerprint,
    fixture: planned.fixture,
    harnessVersion: HARNESS_VERSION,
    derivation: physicalMlxDerivation(session.id),
  };
  record.id = recordId(record);
  return record;
}

async function writeImmutableReceipt(file, contents) {
  const bytes = Buffer.isBuffer(contents) ? contents : Buffer.from(contents, "utf8");
  try {
    await writeFile(file, bytes, { flag: "wx" });
  } catch (error) {
    if (error?.code !== "EEXIST") throw error;
    const existing = await readFile(file);
    if (!existing.equals(bytes)) fail(`immutable source receipt already exists with different bytes: ${file}`);
  }
}
export function canonicalJson(value) {
  return legacySortedJson(value, { space: 2, newline: true });
}
function digest(value) {
  return sha256Bytes(JSON.stringify(stable(value)));
}
function fail(message) {
  throw new Error(`memory-strategy calibration: ${message}`);
}
function object(value, label) {
  if (!value || typeof value !== "object" || Array.isArray(value)) fail(`${label} must be an object`);
}
function text(value, label) {
  if (typeof value !== "string" || !value.trim()) fail(`${label} must be a non-empty string`);
}
function number(value, label, positive = false) {
  if (!Number.isFinite(value) || (positive ? value <= 0 : value < 0)) {
    fail(`${label} must be a ${positive ? "positive" : "nonnegative"} finite number`);
  }
}
function equal(left, right) {
  return JSON.stringify(stable(left)) === JSON.stringify(stable(right));
}

function requiresPhysicalMlxProvenanceForCurrency(record) {
  return record.backend === "mlx"
    && record.target.modelId === "qwen_image"
    && ["q4", "bf16"].includes(record.target.tier)
    && record.evidenceScope === "authoritative"
    && ["complete", "runtime_complete"].includes(record.status);
}

function validateCurrentPhysicalMlxProvenance(record, inferenceClosureDigests) {
  if (!requiresPhysicalMlxProvenanceForCurrency(record)) return;
  const provider = `${record.backend}:${record.target.provider}`;
  const live = inferenceClosureDigests?.[provider];
  if (
    live
    && record.repositories.inference.closureDigest === live
    && record.sourceProvenance !== "physical_mlx_v1"
  ) {
    fail(
      `${record.id}: current authoritative Qwen MLX ${record.target.tier} evidence requires ` +
        "sourceProvenance=physical_mlx_v1 and its validated physical source-session derivation",
    );
  }
}

function isNormalizedCalibrationPath(value) {
  if (typeof value !== "string" || !value.startsWith("docs/calibration/")) return false;
  const parts = value.split("/");
  return path.posix.normalize(value) === value
    && parts.every((part) => part && part !== "." && part !== "..");
}

function schemaTypeMatches(value, type) {
  if (type === "null") return value === null;
  if (type === "array") return Array.isArray(value);
  if (type === "object") return value !== null && typeof value === "object" && !Array.isArray(value);
  if (type === "integer") return Number.isInteger(value);
  if (type === "number") return typeof value === "number" && Number.isFinite(value);
  return typeof value === type;
}

function resolveLocalRef(root, reference) {
  if (!reference.startsWith("#/")) fail(`runtime schema validator supports only local refs, got ${reference}`);
  return reference
    .slice(2)
    .split("/")
    .reduce((value, token) => value[token.replaceAll("~1", "/").replaceAll("~0", "~")], root);
}

function schemaErrors(value, schema, root = schema, location = "$") {
  if (schema.$ref) return schemaErrors(value, resolveLocalRef(root, schema.$ref), root, location);
  const errors = [];
  if (schema.allOf) {
    for (const part of schema.allOf) errors.push(...schemaErrors(value, part, root, location));
  }
  if (schema.oneOf) {
    const matching = schema.oneOf.filter((part) => schemaErrors(value, part, root, location).length === 0);
    if (matching.length !== 1) errors.push(`${location}: expected exactly one schema branch, matched ${matching.length}`);
  }
  if (schema.if && schemaErrors(value, schema.if, root, location).length === 0 && schema.then) {
    errors.push(...schemaErrors(value, schema.then, root, location));
  }
  if (schema.const !== undefined && !equal(value, schema.const)) errors.push(`${location}: value does not equal const`);
  if (schema.enum && !schema.enum.some((candidate) => equal(value, candidate))) errors.push(`${location}: value is outside enum`);
  if (schema.type) {
    const types = Array.isArray(schema.type) ? schema.type : [schema.type];
    if (!types.some((type) => schemaTypeMatches(value, type))) {
      errors.push(`${location}: expected type ${types.join("|")}`);
      return errors;
    }
  }
  if (typeof value === "string") {
    if (schema.minLength !== undefined && value.length < schema.minLength) errors.push(`${location}: string is too short`);
    if (schema.pattern && !new RegExp(schema.pattern).test(value)) errors.push(`${location}: string does not match pattern`);
  }
  if (typeof value === "number") {
    if (schema.minimum !== undefined && value < schema.minimum) errors.push(`${location}: number is below minimum`);
    if (schema.exclusiveMinimum !== undefined && value <= schema.exclusiveMinimum) {
      errors.push(`${location}: number is below exclusive minimum`);
    }
  }
  if (Array.isArray(value)) {
    if (schema.minItems !== undefined && value.length < schema.minItems) errors.push(`${location}: array has too few items`);
    if (schema.maxItems !== undefined && value.length > schema.maxItems) errors.push(`${location}: array has too many items`);
    if (schema.uniqueItems && new Set(value.map((item) => JSON.stringify(stable(item)))).size !== value.length) {
      errors.push(`${location}: array items must be unique`);
    }
    if (schema.items) value.forEach((item, index) => errors.push(...schemaErrors(item, schema.items, root, `${location}[${index}]`)));
    if (schema.contains && !value.some((item, index) => schemaErrors(item, schema.contains, root, `${location}[${index}]`).length === 0)) {
      errors.push(`${location}: array does not contain required item`);
    }
  }
  if (value !== null && typeof value === "object" && !Array.isArray(value)) {
    for (const required of schema.required ?? []) {
      if (!Object.hasOwn(value, required)) errors.push(`${location}.${required}: required property is missing`);
    }
    if (schema.minProperties !== undefined && Object.keys(value).length < schema.minProperties) {
      errors.push(`${location}: object has too few properties`);
    }
    const properties = schema.properties ?? {};
    for (const [key, child] of Object.entries(value)) {
      // sc-22514: `propertyNames` is what makes the anchor plan's one-per-cell rule structural, so
      // the runtime validator has to enforce it rather than trust an editor's JSON-Schema plugin.
      if (schema.propertyNames) {
        errors.push(...schemaErrors(key, schema.propertyNames, root, `${location}.${key}<key>`));
      }
      if (properties[key]) errors.push(...schemaErrors(child, properties[key], root, `${location}.${key}`));
      else if (schema.additionalProperties === false) errors.push(`${location}.${key}: unexpected property`);
      else if (schema.additionalProperties && typeof schema.additionalProperties === "object") {
        errors.push(...schemaErrors(child, schema.additionalProperties, root, `${location}.${key}`));
      }
    }
  }
  return errors;
}

function validateSchema(value) {
  const errors = schemaErrors(value, CALIBRATION_SCHEMA);
  if (errors.length) fail(`schema validation failed: ${errors.slice(0, 8).join("; ")}`);
}

export function logicalCaseId(spec) {
  return `implan-${digest({
    harnessVersion: spec.harnessVersion ?? HARNESS_VERSION,
    evidenceScope: spec.evidenceScope,
    backend: spec.backend,
    loadShape: spec.loadShape,
    target: spec.target,
    strategy: spec.strategy,
    sourceProvenance: spec.sourceProvenance,
    calibrationFingerprint: spec.calibrationFingerprint,
    fixture: spec.fixture,
    negative: spec.negative === true || spec.status === "negative_complete",
  }).slice(0, 20)}`;
}

/** `repositories` with the derived closure digest stripped, for identity hashing only. */
function repositoriesIdentity(repositories) {
  const { inference, ...rest } = repositories ?? {};
  if (!inference) return repositories;
  const { closureDigest, ...inferenceIdentity } = inference;
  return { ...rest, inference: inferenceIdentity };
}

export function recordId(record) {
  return `imc-${digest({
    harnessVersion: record.harnessVersion,
    evidenceScope: record.evidenceScope,
    // sc-17774: `inference.closureDigest` is DERIVED provenance — it is a pure function of
    // (provider, inference revision), both of which are already inside this identity — so it is
    // excluded. Including it would rotate all 65 record ids on a field that carries no new identity,
    // and every `evidenceRecords` reference in the manifest and matrix would have to be rewritten
    // for nothing.
    repositories: repositoriesIdentity(record.repositories),
    backend: record.backend,
    loadShape: record.loadShape,
    hardware: record.hardware,
    artifact: record.artifact,
    target: record.target,
    strategy: record.strategy,
    sourceProvenance: record.sourceProvenance,
    calibrationFingerprint: record.calibrationFingerprint,
    fixture: record.fixture,
  }).slice(0, 20)}`;
}

/**
 * One exceeded bound's content-derived id (sc-22738). Same construction and same exclusions as
 * [`recordId`] — the derived `inference.closureDigest` is a pure function of terms already inside
 * the identity — plus the two figures that ARE the bound's claim. A second hard stop of the same
 * cell at the same geometry on the same host that reaches a different footprint is a DIFFERENT
 * bound and gets a different id, because the inequality it states is different.
 */
export function exceededBoundId(bound) {
  return `exc-${digest({
    harnessVersion: bound.harnessVersion,
    repositories: repositoriesIdentity(bound.repositories),
    backend: bound.backend,
    loadShape: bound.loadShape,
    hardware: bound.hardware,
    artifact: bound.artifact,
    target: bound.target,
    referenceCount: bound.referenceCount,
    observedFootprintBytes: bound.observedFootprintBytes,
    ceilingBytes: bound.ceilingBytes,
    calibrationFingerprint: bound.calibrationFingerprint,
  }).slice(0, 20)}`;
}

function validateEngagedRungs(strategy, label) {
  const engaged = strategy.engagedRungs;
  if (!Array.isArray(engaged) || engaged.length === 0) {
    fail(`${label}.engagedRungs must be a non-empty canonical rung set`);
  }
  if (engaged.some((rung) => !RUNG_SET.has(rung))) {
    fail(`${label}.engagedRungs contains an invalid rung`);
  }
  const canonical = RUNGS.filter((rung) => engaged.includes(rung));
  if (!equal(engaged, canonical)) {
    fail(`${label}.engagedRungs must be unique and in canonical rung order`);
  }
  if (!engaged.includes("resident") || !engaged.includes(strategy.rung)) {
    fail(`${label}.engagedRungs must include resident and the selected rung`);
  }
}

function validateRepositories(record) {
  object(record.repositories, `${record.id}.repositories`);
  for (const name of ["sceneWorks", "inference"]) {
    const repo = record.repositories[name];
    object(repo, `${record.id}.repositories.${name}`);
    if (!/^[0-9a-f]{7,40}$/.test(repo.revision)) fail(`${record.id}: ${name} revision must be a git SHA`);
    if (typeof repo.dirty !== "boolean") fail(`${record.id}: ${name}.dirty must be boolean`);
  }
  text(record.repositories.sceneWorks.matrixSourceRevision, `${record.id}.repositories.sceneWorks.matrixSourceRevision`);
}

function validateHardware(record) {
  const hardware = record.hardware;
  object(hardware, `${record.id}.hardware`);
  text(hardware.probe, `${record.id}.hardware.probe`);
  number(hardware.memoryBytes, `${record.id}.hardware.memoryBytes`, true);
  if (record.backend === "candle") {
    for (const key of ["deviceId", "name", "computeCapability", "driverVersion", "runtimeVersion"]) {
      text(hardware[key], `${record.id}.hardware.${key}`);
    }
  } else {
    for (const key of ["model", "chip", "osVersion", "metalDevice"]) {
      text(hardware[key], `${record.id}.hardware.${key}`);
    }
    number(hardware.mlxMemoryLimitBytes, `${record.id}.hardware.mlxMemoryLimitBytes`, true);
    number(hardware.wiredLimitBytes, `${record.id}.hardware.wiredLimitBytes`, true);
  }
}

// sc-18864: schema v5 carries the two counters MLX actually exposes plus their documented sum.
// `deviceBytes`/`wiredBytes` are gone — both adapters emitted them as copies of `allocatorBytes`,
// which is how every committed MLX record asserted wired residency above its own probed ceiling.
// `allocatorBytes` is DERIVED, so the rule here is an IDENTITY, not an ordering: an ordering is
// what let one number wear three names and drift from its own definition.
export const PHASE_METRICS = Object.freeze(["activeBytes", "allocatorBytes", "reclaimableBytes"]);

function validatePhaseMetrics(metrics, label) {
  object(metrics, label);
  for (const phase of ["conditioning", "denoise", "decode", "overall"]) {
    const values = metrics[phase];
    object(values, `${label}.${phase}`);
    for (const metric of PHASE_METRICS) {
      number(values[metric], `${label}.${phase}.${metric}`);
    }
    if (values.allocatorBytes !== values.activeBytes + values.reclaimableBytes) {
      fail(`${label}.${phase}: allocator bytes must equal active plus reclaimable bytes`);
    }
  }
  for (const metric of PHASE_METRICS) {
    const phaseMax = Math.max(metrics.conditioning[metric], metrics.denoise[metric], metrics.decode[metric]);
    if (metrics.overall[metric] < phaseMax) fail(`${label}.overall.${metric} must cover phase peaks`);
  }
}

function validatePredicted(predicted, label) {
  object(predicted, label);
  for (const phase of ["conditioning", "denoise", "decode", "overall"]) number(predicted[phase], `${label}.${phase}`);
  if (predicted.overall < Math.max(predicted.conditioning, predicted.denoise, predicted.decode)) {
    fail(`${label}.overall must cover phase peaks`);
  }
}

function validateRuntimePredicted(predicted, label) {
  object(predicted, label);
  const keys = Object.keys(predicted);
  if (keys.length === 1 && keys[0] === "overall") {
    number(predicted.overall, `${label}.overall`);
    return;
  }
  validatePredicted(predicted, label);
}

function validateRuntimeObserved(observed, label) {
  object(observed, label);
  const keys = Object.keys(observed);
  if (keys.length === 1 && keys[0] === "overall") {
    object(observed.overall, `${label}.overall`);
    const overallKeys = Object.keys(observed.overall);
    if (overallKeys.length !== 1 || overallKeys[0] !== "activeBytes") {
      fail(`${label}.overall must contain only the measured activeBytes high-water mark`);
    }
    number(observed.overall.activeBytes, `${label}.overall.activeBytes`);
    return;
  }
  validatePhaseMetrics(observed, label);
}

function validateComplete(record) {
  if (record.repositories.sceneWorks.dirty || record.repositories.inference.dirty) {
    fail(`${record.id}: complete evidence cannot come from a dirty repository`);
  }
  validatePredicted(record.predictedPeakBytes, `${record.id}.predictedPeakBytes`);
  if (record.measurementKind !== OWNED_ACCOUNTING_KIND) {
    validatePhaseMetrics(record.observedMemory, `${record.id}.observedMemory`);
  }
  object(record.sweep, `${record.id}.sweep`);
  if (!Array.isArray(record.sweep.axes)) {
    fail(`${record.id}: sweep axes must be an array`);
  }
  if (record.sweep.axes.length === 0 && Object.keys(record.strategy.parameters).length > 0) {
    fail(`${record.id}: a parameterized complete strategy must sweep at least one axis`);
  }
  const axisNames = record.sweep.axes.map((axis) => axis.parameter);
  if (new Set(axisNames).size !== axisNames.length) fail(`${record.id}: sweep axes must be unique`);
  for (const axis of record.sweep.axes) {
    text(axis.parameter, `${record.id}.sweep.axis.parameter`);
    if (
      !Array.isArray(axis.testedValues) ||
      axis.testedValues.length < 1 ||
      new Set(axis.testedValues).size !== axis.testedValues.length
    ) fail(`${record.id}: ${axis.parameter} tested values must be nonempty and unique`);
  }
  if (record.sweep.rangeVerified !== true) fail(`${record.id}: complete evidence must verify its range`);
  if (!Array.isArray(record.sweep.cases) || record.sweep.cases.length < 1) {
    fail(`${record.id}: complete evidence needs at least one executed case`);
  }
  const passedCases = record.sweep.cases.filter((item) => item.result === "passed");
  const caseKeys = record.sweep.cases.map((item) => JSON.stringify(stable(item.parameters)));
  if (new Set(caseKeys).size !== caseKeys.length) fail(`${record.id}: executed sweep cases must be unique`);
  if (!passedCases.some((item) => equal(item.parameters, record.strategy.parameters))) {
    fail(`${record.id}: exact strategy parameters were not a passed executed case`);
  }
  for (const axis of record.sweep.axes) {
    const actual = [...new Set(passedCases.map((item) => item.parameters[axis.parameter]))].sort();
    const declared = [...axis.testedValues].sort();
    if (!equal(actual, declared) || actual.length < 1) {
      fail(`${record.id}: ${axis.parameter} range is not derived from passed executed cases`);
    }
  }
  const scenarios = new Map(record.scenarios.map((item) => [item.name, item]));
  if (record.scenarios.length !== REQUIRED_SCENARIOS.length || scenarios.size !== REQUIRED_SCENARIOS.length) {
    fail(`${record.id}: scenarios must be unique`);
  }
  for (const name of REQUIRED_SCENARIOS) {
    const scenario = scenarios.get(name);
    if (!scenario) fail(`${record.id}: missing ${name} scenario`);
    if (name === "overlay") {
      if (!["passed", "not_applicable"].includes(scenario.result)) fail(`${record.id}: overlay did not pass`);
      if (scenario.result === "not_applicable") text(scenario.reason, `${record.id}.overlay.reason`);
    } else if (scenario.result !== "passed") {
      fail(`${record.id}: ${name} scenario did not pass`);
    }
  }
  const exact = scenarios.get("exact_fit");
  number(exact.predictedBytes, `${record.id}.exact_fit.predictedBytes`);
  number(exact.effectiveBudgetBytes, `${record.id}.exact_fit.effectiveBudgetBytes`);
  if (exact.predictedBytes !== exact.effectiveBudgetBytes) fail(`${record.id}: exact_fit must exercise equality`);
  for (const name of ["cancel", "error"]) {
    if (scenarios.get(name).cleanupVerified !== true || scenarios.get(name).warmFollowUpPassed !== true) {
      fail(`${record.id}: ${name} must clean up and pass a warm follow-up`);
    }
  }
  if (
    record.quality.result !== "passed" ||
    (record.quality.identicalLatents !== true && record.quality.identicalInputs !== true)
  ) {
    fail(`${record.id}: complete quality evidence must pass with identical latents or identical inputs`);
  }
  text(record.quality.contract, `${record.id}.quality.contract`);
  for (const metric of ["maximumError", "meanError", "maximumErrorThreshold", "meanErrorThreshold"]) {
    number(record.quality[metric], `${record.id}.quality.${metric}`);
  }
  if (
    record.quality.maximumError > record.quality.maximumErrorThreshold ||
    record.quality.meanError > record.quality.meanErrorThreshold
  ) fail(`${record.id}: quality threshold exceeded`);
  const mutation = record.negativeMutation;
  object(mutation, `${record.id}.negativeMutation`);
  if (mutation.result !== "failed_as_expected" || !mutation.measured) {
    fail(`${record.id}: negative mutation must be measured and fail as expected`);
  }
  number(mutation.maximumError, `${record.id}.negativeMutation.maximumError`);
  number(mutation.meanError, `${record.id}.negativeMutation.meanError`);
  if (
    mutation.maximumError <= record.quality.maximumErrorThreshold &&
    mutation.meanError <= record.quality.meanErrorThreshold
  ) fail(`${record.id}: negative mutation did not breach a threshold`);
  if (record.loadability.result !== "passed") fail(`${record.id}: loadability did not pass`);
  text(record.loadability.resolvedPathFingerprint, `${record.id}.loadability.resolvedPathFingerprint`);
  assertResidencyFitsHardware(record);
}

// sc-18864. The quantity that must physically fit is the NON-RECLAIMABLE residency — the live-array
// peak. `allocatorBytes` adds an instantaneous end-of-phase cache reading to a peak-over-window, so
// it is an upper bound across two instants and legitimately exceeds physical memory on a capture
// that completed (a real LTX render co-existed 7.46 GiB above recommendedMaxWorkingSetSize). This
// used to read `deviceBytes`, which was that bound under another name.
function assertResidencyFitsHardware(record) {
  // Owned-process WDDM working-set samples certify an observed operating envelope only.
  // The shared contract validates them; none is an allocator/live-array residency metric.
  if (record.measurementKind === OWNED_ACCOUNTING_KIND) return;
  const resident = record.observedMemory.overall.activeBytes;
  if (resident > record.hardware.memoryBytes) {
    fail(`${record.id}: overall resident bytes exceed probed hardware memory`);
  }
  if (record.backend === "mlx" && resident > record.hardware.wiredLimitBytes) {
    fail(`${record.id}: overall wired bytes exceed the probed wired ceiling`);
  }
}

function validateNegative(record) {
  const mutation = record.negativeMutation;
  object(mutation, `${record.id}.negativeMutation`);
  if (mutation.result !== "failed_as_expected" || mutation.measured !== true) {
    fail(`${record.id}: negative case was not a measured expected failure`);
  }
  if (!equal(mutation.parameters, record.strategy.parameters)) {
    fail(`${record.id}: negative mutation parameters do not match the planned strategy parameters`);
  }
  text(record.quality.contract, `${record.id}.quality.contract`);
  for (const metric of ["maximumErrorThreshold", "meanErrorThreshold"]) {
    number(record.quality[metric], `${record.id}.quality.${metric}`);
  }
  number(mutation.maximumError, `${record.id}.negativeMutation.maximumError`);
  number(mutation.meanError, `${record.id}.negativeMutation.meanError`);
  if (
    mutation.maximumError <= record.quality.maximumErrorThreshold &&
    mutation.meanError <= record.quality.meanErrorThreshold
  ) fail(`${record.id}: negative case did not breach a threshold`);
}

function validateRuntimeComplete(record) {
  const identity = identityRuntimeResidentBytes(record) !== null;
  if (record.target.overlay !== "none" && !identity) {
    fail(`${record.id}: runtime-complete evidence requires a plain route or proven native identity execution`);
  }
  if (record.repositories.sceneWorks.dirty || record.repositories.inference.dirty) {
    fail(`${record.id}: runtime-complete evidence cannot come from a dirty repository`);
  }
  validateRuntimePredicted(record.predictedPeakBytes, `${record.id}.predictedPeakBytes`);
  if (record.measurementKind !== OWNED_ACCOUNTING_KIND) {
    validateRuntimeObserved(record.observedMemory, `${record.id}.observedMemory`);
  }
  const [soleCase] = record.sweep.cases;
  if (
    record.sweep.rangeVerified !== true ||
    record.sweep.cases.length !== 1 ||
    soleCase?.result !== "passed" ||
    !equal(soleCase.parameters, record.strategy.parameters)
  ) fail(`${record.id}: runtime-complete evidence needs exactly one passed case matching its strategy parameters`);
  const scenarios = new Map(record.scenarios.map((item) => [item.name, item]));
  if (record.scenarios.length !== REQUIRED_SCENARIOS.length || scenarios.size !== REQUIRED_SCENARIOS.length) {
    fail(`${record.id}: runtime-complete scenarios must be unique and exhaustive`);
  }
  for (const name of ["exact_fit", "unknown_budget", "stale_evidence", "loadability"]) {
    if (scenarios.get(name)?.result !== "passed") fail(`${record.id}: ${name} must pass for runtime activation`);
  }
  const lifecycle = ["warm_repeat", "cancel", "error"].map((name) => scenarios.get(name));
  const lifecycleNotRun = lifecycle.every((scenario) => scenario?.result === "not_run");
  const parityOnlyLifecycle = lifecycle[0]?.result === "passed"
    && lifecycle.slice(1).every((scenario) => scenario?.result === "not_run");
  const lifecyclePassed = lifecycle.every((scenario) => scenario?.result === "passed")
    && lifecycle.slice(1).every((scenario) =>
      scenario.cleanupVerified === true && scenario.warmFollowUpPassed === true);
  if (!lifecycleNotRun && !parityOnlyLifecycle && !lifecyclePassed) {
    fail(`${record.id}: runtime lifecycle must be entirely not_run, parity-only, or fully passed with cleanup and recovery`);
  }
  for (const [index, name] of ["warm_repeat", "cancel", "error"].entries()) {
    text(lifecycle[index].reason, `${record.id}.${name}.reason`);
  }
  const exact = scenarios.get("exact_fit");
  number(exact.predictedBytes, `${record.id}.exact_fit.predictedBytes`);
  number(exact.effectiveBudgetBytes, `${record.id}.exact_fit.effectiveBudgetBytes`);
  if (exact.predictedBytes !== exact.effectiveBudgetBytes) fail(`${record.id}: exact_fit must exercise equality`);
  const overlay = scenarios.get("overlay");
  if (overlay?.result !== (identity ? "passed" : "not_applicable")) {
    fail(`${record.id}: runtime-complete evidence requires the matching overlay scenario`);
  }
  text(overlay.reason, `${record.id}.overlay.reason`);
  if (record.negativeMutation !== null) fail(`${record.id}: unexecuted negative mutation must remain null`);
  text(record.quality.contract, `${record.id}.quality.contract`);
  if (record.quality.warmPasses === 0) {
    // sc-22738: a single-render video receipt. The determinism comparison was NOT run, so the
    // record says `not_run` and carries no figure; it degrades to "not measured", never to a
    // refusal and never to a synthetic number. The thresholds it would be judged by still travel.
    if (record.quality.result !== "not_run") {
      fail(`${record.id}: quality.warmPasses 0 declares an unrun comparison, so quality.result must be not_run`);
    }
    for (const metric of ["maximumError", "meanError", "rootMeanSquareError"]) {
      if (record.quality[metric] !== undefined) {
        fail(`${record.id}: quality.warmPasses 0 cannot carry quality.${metric}`);
      }
    }
    if (record.quality.audio !== undefined) fail(`${record.id}: quality.warmPasses 0 cannot carry typed audio quality`);
    for (const metric of ["maximumErrorThreshold", "meanErrorThreshold", "rootMeanSquareErrorThreshold"]) {
      number(record.quality[metric], `${record.id}.quality.${metric}`);
    }
  } else {
    if (
      record.quality.result !== "passed" ||
      record.quality.identicalInputs !== true
    ) fail(`${record.id}: runtime-complete quality evidence must pass with identical inputs`);
    for (const metric of [
      "maximumError", "meanError", "rootMeanSquareError",
      "maximumErrorThreshold", "meanErrorThreshold", "rootMeanSquareErrorThreshold",
    ]) {
      number(record.quality[metric], `${record.id}.quality.${metric}`);
    }
    if (
      record.quality.maximumError > record.quality.maximumErrorThreshold ||
      record.quality.meanError > record.quality.meanErrorThreshold ||
      record.quality.rootMeanSquareError > record.quality.rootMeanSquareErrorThreshold
    ) fail(`${record.id}: runtime-complete quality threshold exceeded`);
  }
  if (record.loadability.result !== "passed") fail(`${record.id}: runtime-complete loadability did not pass`);
  text(record.loadability.resolvedPathFingerprint, `${record.id}.loadability.resolvedPathFingerprint`);
  // The wired ceiling was checked only on `complete` before sc-18864, which is exactly how three
  // runtime-complete `mlx:flux2_dev` records shipped claiming up to 26.0 GB more wired residency
  // than the probed limit allows. Both statuses now run the same check.
  assertResidencyFitsHardware(record);
}

// sc-18864 review: `diagnostics.measurements.predictedOverallCeiling` is a DIAGNOSTIC COPY of the
// typed `predictedPeakBytes.overall`. The LTX arm derives both from `predicted_ceiling` over the
// same `overall.active` peak and says so in its own comment ("Agrees with the emitted
// predictedPeakBytes.overall by construction"). Nothing compared them, so when this story moved
// `predictedPeakBytes` onto the resident peak, all 14 committed LTX records kept a diagnostic still
// computed over the `allocatorBytes` co-existence bound: 2.5-4x the typed field sitting beside it,
// and `imc-2c064567893ea869006e` publishing 149.79 GB of predicted demand on a 130.57 GB host — the
// exact impossible figure this story exists to remove. An unchecked copy is a SECOND, UNVERSIONED
// DEFINITION of one quantity, which is the drift this story closes. The rule is EQUALITY, not an
// ordering: an ordering is what let the two spellings diverge in the first place.
function validateDiagnosticCeilingAgreesWithTypedField(record) {
  const measurements = record.diagnostics?.measurements;
  if (!Array.isArray(measurements)) return;
  const declared = measurements.find((entry) => entry?.name === "predictedOverallCeiling");
  const typed = record.predictedPeakBytes?.overall;
  if (declared === undefined || typeof typed !== "number") return;
  if (declared.value !== typed) {
    fail(
      `${record.id}: diagnostics predictedOverallCeiling ${declared.value} must equal ` +
        `predictedPeakBytes.overall ${typed}`,
    );
  }
}

export function validateRecord(record) {
  object(record, "record");
  text(record.id, "record.id");
  text(record.logicalCaseId, `${record.id}.logicalCaseId`);
  // sc-21715: read from the schema (`RECORD_STATUSES`) rather than transcribed, so this check and
  // every downstream tally admit exactly the same set.
  if (!RECORD_STATUSES.includes(record.status)) {
    fail(`${record.id}: invalid status`);
  }
  if (!["authoritative", "candidate", "fixture"].includes(record.evidenceScope)) {
    fail(`${record.id}: invalid evidenceScope`);
  }
  if (!["mlx", "candle"].includes(record.backend)) fail(`${record.id}: invalid backend`);
  if (!["eager_materialization", "deferred_materialization"].includes(record.loadShape)) {
    fail(`${record.id}: invalid loadShape`);
  }
  validateRepositories(record);
  validateHardware(record);
  object(record.artifact, `${record.id}.artifact`);
  for (const key of ["repository", "resolvedRevision", "variant"]) text(record.artifact[key], `${record.id}.artifact.${key}`);
  if (record.artifact.inventorySha256 !== undefined && !/^[0-9a-f]{64}$/.test(record.artifact.inventorySha256)) {
    fail(`${record.id}.artifact.inventorySha256 must be a lowercase SHA-256 digest`);
  }
  object(record.target, `${record.id}.target`);
  for (const key of ["modelId", "provider", "tier", "mode", "overlay"]) text(record.target[key], `${record.id}.target.${key}`);
  if (record.target.modelId === "ltx_2_5") {
    if (!LTX25_TRANSFORMER_VARIANTS.includes(record.target.transformerVariant)) {
      fail(
        `${record.id}.target.transformerVariant must identify an LTX-2.5 transformer ` +
          `(${LTX25_TRANSFORMER_VARIANTS.join("|")})`,
      );
    }
    if (!LTX25_DECODERS.includes(record.target.decoder)) {
      fail(
        `${record.id}.target.decoder must identify an LTX-2.5 decoder ` +
          `(${LTX25_DECODERS.join("|")})`,
      );
    }
  }
  for (const key of ["width", "height", "batch", "frames"]) number(record.target.geometry[key], `${record.id}.target.geometry.${key}`, true);
  object(record.strategy, `${record.id}.strategy`);
  if (!RUNG_SET.has(record.strategy.rung)) fail(`${record.id}: invalid rung`);
  validateEngagedRungs(record.strategy, `${record.id}.strategy`);
  object(record.strategy.parameters, `${record.id}.strategy.parameters`);
  text(record.fixture, `${record.id}.fixture`);
  text(record.calibrationFingerprint, `${record.id}.calibrationFingerprint`);
  text(record.capturedAt, `${record.id}.capturedAt`);
  if (Number.isNaN(Date.parse(record.capturedAt))) fail(`${record.id}: invalid capturedAt`);
  // The measuring instrument's version is provenance, not a currency gate. Required
  // fields and deterministic identity below still validate the actual record contract.
  if (!/^sceneworks-memory-v[1-9][0-9]*$/.test(record.harnessVersion ?? "")) fail(`${record.id}: invalid harnessVersion`);
  if (record.logicalCaseId !== logicalCaseId(record)) fail(`${record.id}: logical identity mismatch`);
  if (record.id !== recordId(record)) fail(`${record.id}: deterministic identity mismatch`);
  object(record.loadability, `${record.id}.loadability`);
  object(record.quality, `${record.id}.quality`);
  if (record.quality.audio !== undefined) validateAudioQuality(record);
  if (!Array.isArray(record.scenarios)) fail(`${record.id}: scenarios must be an array`);
  if (["measurementKind", "ownedProcessMemory", "observedExecutionRecipe", "observedExecutionRecipeSha256", "observedOperatingConditions", "unavailableMetrics"].some((key) => Object.hasOwn(record, key))) {
    // Fail closed for incomplete/unknown accounting dialects too, including non-complete records.
    // Do not project these samples into observedMemory or predictive-fit authorization.
    validateOwnedProcessAccountingRecord(record);
  }
  validateDiagnosticCeilingAgreesWithTypedField(record);
  if (record.status === "complete") validateComplete(record);
  if (record.status === "runtime_complete") validateRuntimeComplete(record);
  if (record.status === "negative_complete") validateNegative(record);
  return record;
}

export function validateBundle(bundle) {
  validateSchema(bundle);
  object(bundle, "bundle");
  if (bundle.schemaVersion !== SCHEMA_VERSION || !Array.isArray(bundle.records)) {
    fail("invalid bundle envelope");
  }
  const sessions = new Map();
  const inventoryInputs = new Map();
  for (const session of bundle.sourceSessions ?? []) {
    if (sessions.has(session.id)) fail(`duplicate source session ${session.id}`);
    if (!isNormalizedCalibrationPath(session.sourcePath)) {
      fail(`${session.id}: sourcePath must be a normalized path under docs/calibration`);
    }
    if (session.kind === "physical_mlx") {
      validateExactOutputReceipts(
        session.outputs,
        physicalMlxExpectedRoles(session.outputs, true),
        `${session.id}.outputs`,
      );
      validatePhysicalMlxSessionReceipts(session);
      for (const output of session.outputs) {
        if (!isNormalizedCalibrationPath(output.path)) {
          fail(`${session.id}: physical MLX output must be a normalized path under docs/calibration`);
        }
      }
    }
    const requiresExactInputs = session.claims.some((claim) =>
      ["loadability", "quality", "negative_mutation"].includes(claim));
    if (requiresExactInputs && session.inputs.length === 0) {
      fail(`${session.id}: artifact claims require exact inputs`);
    }
    if (session.target && requiresExactInputs) {
      const hasBase = session.inputs.some((input) => input.role === "base" && input.variant === session.target.tier);
      const hasOverlay = session.target.overlay === "control"
        ? session.inputs.some((input) => input.role === "control")
        : session.target.overlay === "lora"
          ? session.inputs.some((input) => input.role === "adapter")
          : true;
      if (!hasBase || !hasOverlay) fail(`${session.id}: artifact claim is missing its exact tier/overlay inputs`);
    }
    sessions.set(session.id, session);
    if (session.kind === "static_analysis" && !session.target) {
      for (const input of session.inputs) {
        const key = `${input.role}\0${input.variant}`;
        const existing = inventoryInputs.get(key);
        if (existing && !equal(existing, input)) fail(`inventory sessions disagree on exact ${input.role}/${input.variant} input identity`);
        inventoryInputs.set(key, input);
      }
    }
  }
  const ids = new Set();
  for (const record of bundle.records) {
    validateRecord(record);
    if (ids.has(record.id)) fail(`duplicate record ${record.id}`);
    ids.add(record.id);
    const requiresZImageDerivation = record.backend === "candle"
      && record.target.modelId === "z_image"
      && record.evidenceScope === "authoritative"
      && record.status === "complete";
    const isAuthoritativeQwenMlx = record.backend === "mlx"
      && record.target.modelId === "qwen_image"
      && record.evidenceScope === "authoritative"
      && ["complete", "runtime_complete"].includes(record.status);
    if (record.sourceProvenance !== undefined
        && (record.sourceProvenance !== "physical_mlx_v1" || !isAuthoritativeQwenMlx)) {
      fail(`${record.id}: sourceProvenance is valid only for complete authoritative Qwen MLX evidence`);
    }
    const requiresQwenMlxDerivation = isAuthoritativeQwenMlx
      && record.sourceProvenance === "physical_mlx_v1";
    const provenancePolicy = requiresZImageDerivation
      ? "z_image"
      : requiresQwenMlxDerivation ? "qwen_image" : null;
    const requiresDerivation = provenancePolicy !== null;
    const requiresAudioDerivation = record.quality.audio !== undefined;
    if (requiresQwenMlxDerivation && !record.artifact.inventorySha256) {
      fail(`${record.id}: authoritative Qwen MLX evidence requires an exact artifact inventory`);
    }
    if (requiresDerivation && !record.derivation) fail(`${record.id}: missing source-session derivation`);
    if (requiresAudioDerivation && !record.derivation) {
      fail(`${record.id}: typed audio quality requires physical source-session derivation`);
    }
    if (record.derivation) {
      const derivationSessionIds = new Set();
      for (const [claim, reference] of Object.entries(record.derivation).filter(([key]) => key !== "justification")) {
        const sourceClaim = claim === "negativeMutation" ? "negative_mutation" : claim;
        for (const sessionId of reference.sourceSessionIds) {
          derivationSessionIds.add(sessionId);
          const session = sessions.get(sessionId);
          if (!session) fail(`${record.id}: missing source session ${sessionId}`);
          if (!session.claims.includes(sourceClaim)) fail(`${record.id}: ${sessionId} does not claim ${sourceClaim}`);
          if (requiresQwenMlxDerivation && session.kind !== "physical_mlx") {
            fail(`${record.id}: authoritative Qwen MLX derivation requires a physical_mlx source session`);
          }
          if (requiresDerivation) {
            validateSourceInputsAgainstRecord(record, session, sourceClaim, inventoryInputs, provenancePolicy);
          }
          if (record.target.modelId === "ltx_2_5") {
            if (!session.target) {
              fail(`${record.id}: ${sessionId} is an LTX derivation source without a target identity`);
            }
            for (const [sourceField, recordField] of [
              ["tier", record.target.tier],
              ["mode", record.target.mode],
              ["overlay", record.target.overlay],
              ["rung", record.strategy.rung],
              ["transformerVariant", record.target.transformerVariant],
              ["decoder", record.target.decoder],
            ]) {
              if (session.target[sourceField] !== recordField) {
                fail(`${record.id}: ${sessionId} has the wrong LTX ${sourceField} identity`);
              }
            }
          }
          if (["memory", "quality", "overlay"].includes(claim)
              && session.target && session.target.tier !== record.target.tier) {
            fail(`${record.id}: ${claim} cannot cross precision tiers`);
          }
          if (claim === "memory" && session.target && session.target.rung !== record.strategy.rung) {
            fail(`${record.id}: memory cannot cross ladder rungs`);
          }
          if (["quality", "overlay"].includes(claim) && reference.kind === "direct"
              && session.target && session.target.overlay !== record.target.overlay) {
            fail(`${record.id}: direct ${claim} cannot cross overlays`);
          }
        }
      }
      if (!["direct", "conservative_upper_bound"].includes(record.derivation.memory.kind)) {
        fail(`${record.id}: invalid memory derivation kind`);
      }
      if (record.derivation.loadability.kind !== "direct") {
        fail(`${record.id}: loadability must be direct`);
      }
      if (requiresDerivation) {
        const exactInputs = new Map();
        for (const sessionId of record.derivation.loadability.sourceSessionIds) {
          for (const input of sessions.get(sessionId).inputs) {
            const existing = exactInputs.get(input.role);
            if (existing && !equal(existing, input)) {
              fail(`${record.id}: loadability sources disagree on exact ${input.role} input identity`);
            }
            exactInputs.set(input.role, input);
          }
        }
      }
      if (requiresQwenMlxDerivation && derivationSessionIds.size !== 1) {
        fail(`${record.id}: authoritative Qwen MLX claims must share one physical capture session`);
      }
      if (requiresQwenMlxDerivation) {
        const [sessionId] = derivationSessionIds;
        validatePhysicalMlxOutputsAgainstRecord(record, sessions.get(sessionId));
      }
      if (requiresAudioDerivation) {
        const audioSourceIds = record.derivation.quality.sourceSessionIds;
        if (audioSourceIds.length !== 1) {
          fail(`${record.id}: typed audio quality must bind exactly one physical A/V source session`);
        }
        const audioSession = sessions.get(audioSourceIds[0]);
        if (audioSession?.kind !== "physical_mlx") {
          fail(`${record.id}: typed audio quality source must be physical_mlx`);
        }
        validatePhysicalMlxOutputsAgainstRecord(record, audioSession);
      }
      if (record.target.modelId === "ltx_2_5") {
        for (const sessionId of derivationSessionIds) {
          const session = sessions.get(sessionId);
          if (session.kind === "physical_mlx") {
            validatePhysicalMlxOutputsAgainstRecord(record, session);
          }
        }
      }
    }
  }
  const boundIds = new Set();
  for (const bound of bundle.exceededBounds ?? []) {
    validateExceededBound(bound);
    if (boundIds.has(bound.id)) fail(`duplicate exceeded bound ${bound.id}`);
    boundIds.add(bound.id);
  }
  return bundle;
}

/**
 * One exceeded bound's invariants beyond the schema's shape (sc-22738).
 *
 * All three are about the inequality being a real one. A footprint under the ceiling did not come
 * from a hard stop — EQUAL is admissible and is what a `metal_submissions_ignored` bound records,
 * because a refusal the guard never saw is witnessed only up to the sampler's own peak, and that
 * peak is then both the reading and the highest line the run is known to have crossed; a footprint
 * above the whole host is not a reading of that host; and an id that
 * is not the content digest of the bound's own identity would let two different measurements share
 * a row. The Rust loader re-checks the first two against this very file, so a bundle that passes
 * here and a store row that passes there cannot disagree.
 */
export function validateExceededBound(bound) {
  object(bound, "exceeded bound");
  if (bound.observedFootprintBytes < bound.ceilingBytes) {
    fail(
      `${bound.id}: observed footprint ${bound.observedFootprintBytes} is under the hard-stop ` +
        `ceiling ${bound.ceilingBytes} — that is not a run the guard stopped`,
    );
  }
  if (bound.observedFootprintBytes > bound.hardware.memoryBytes) {
    fail(`${bound.id}: observed footprint exceeds the whole capture host's memory`);
  }
  if (bound.id !== exceededBoundId(bound)) {
    fail(`${bound.id}: id is not the digest of its own identity (expected ${exceededBoundId(bound)})`);
  }
}

function validateSourceInputsAgainstRecord(record, session, sourceClaim, inventoryInputs, provenancePolicy) {
  const fingerprint = record.loadability.resolvedPathFingerprint ?? "";
  for (const input of session.inputs) {
    const expectedInput = inventoryInputs.get(`${input.role}\0${input.variant}`);
    if (expectedInput) {
      if (!equal(expectedInput, input)) fail(`${record.id}: ${session.id} input differs from its exact inventory identity`);
    } else if (provenancePolicy !== "qwen_image" || session.kind !== "physical_mlx") {
      fail(`${record.id}: ${session.id} has no canonical ${input.role}/${input.variant} inventory`);
    }
    if (input.role === "base") {
      if (input.repository !== record.artifact.repository
          || input.resolvedRevision !== record.artifact.resolvedRevision) {
        fail(`${record.id}: ${session.id} base input does not match record artifact identity`);
      }
      const expectedTier = session.target?.tier ?? record.target.tier;
      if (input.variant !== expectedTier) fail(`${record.id}: ${session.id} base input has the wrong tier variant`);
      if (provenancePolicy === "qwen_image" && input.sha256 !== record.artifact.inventorySha256) {
        fail(`${record.id}: ${session.id} base input does not match the record artifact inventory`);
      }
    }
    const exactOverlaySource = (!session.target || session.target.overlay === record.target.overlay)
      && ["quality", "loadability", "overlay"].includes(sourceClaim);
    if (!exactOverlaySource) continue;
    const token = input.role === "base"
      ? `${input.repository}@${input.resolvedRevision}:${input.variant}`
      : input.role === "control"
        ? `+${input.repository}@${input.resolvedRevision}`
        : `+lora@${input.resolvedRevision}`;
    if (!fingerprint.includes(token)) {
      fail(`${record.id}: ${session.id} input is absent from the record artifact fingerprint`);
    }
  }
}


/** The receipt's physical path under the first root that holds it, or `null` when none does. */
async function findReceiptPath(relativePath, roots) {
  for (const root of roots) {
    const physicalRoot = await realpath(root);
    const candidate = path.resolve(physicalRoot, relativePath);
    const relative = path.relative(physicalRoot, candidate);
    if (!relative || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) continue;
    try {
      const physical = await realpath(candidate);
      const physicalRelative = path.relative(physicalRoot, physical);
      if (physicalRelative && !physicalRelative.startsWith(`..${path.sep}`) && !path.isAbsolute(physicalRelative)) {
        return physical;
      }
    } catch (error) {
      if (error?.code !== "ENOENT") throw error;
    }
  }
  return null;
}

async function resolveReceiptPath(relativePath, roots) {
  return (await findReceiptPath(relativePath, roots)) ?? fail(`missing immutable source receipt ${relativePath}`);
}

/**
 * sc-22738: a physical MLX session's RENDERED outputs (`selected_*` / `reference_*`) are not part of
 * the committed evidence tree — the 2026-09-07 LTX-2.5 rerun put six 165–176 MB `.avbin` renders
 * into three anchor commits and GitHub refused the push. The bundle's `outputs[]` receipt (content
 * digest, byte length, geometry and frames, all also spelled in the content-addressed filename) and
 * the quality metrics derived from the bytes ARE the evidence. The bytes are verified against that
 * receipt at capture (`capturePlannedCase`, against the provider's `localPath`) and again at ingest,
 * where `--source-root` names the raw capture directory and `requireRenderedOutputs` makes their
 * absence a failure. Anywhere else they are verified when present and accepted on the receipt when
 * not. The `request` receipt and the session log are required everywhere.
 */
function isRenderedOutput(output) {
  return output.role !== "request";
}

/**
 * A `repositories` block with the DERIVED closure digest removed, for comparing a record against the
 * immutable receipts it was reconstructed from.
 *
 * `repositories.inference.closureDigest` is a pure function of the `revision` beside it and the
 * `CLOSURE_DIGEST_VERSION` in force, so it carries no capture fact the revision does not already
 * pin. Comparing it against a receipt made the receipts assert an ALGORITHM rather than a capture,
 * which is what made a digest-version bump unrepresentable: `--restamp` legitimately re-derives
 * every record's digest at its own revision, and the equality then read that re-derivation as
 * tampering. Everything the receipt actually witnesses — revision, dirtiness, hardware, capture
 * time, and every measurement — is still compared exactly. Whether a digest is the RIGHT function of
 * its revision is a separate question, answered by `backfill-closure-digests.mjs --verify`, which
 * re-derives all 109 against a real inference clone rather than trusting a stored copy.
 */
function capturedProvenance(repositories) {
  return {
    ...repositories,
    inference: Object.fromEntries(
      Object.entries(repositories?.inference ?? {}).filter(([key]) => key !== "closureDigest"),
    ),
  };
}

/** A record compared on everything the immutable receipts witness. See [`capturedProvenance`]. */
function recordAsWitnessed(record) {
  return { ...record, repositories: capturedProvenance(record.repositories) };
}

export async function validateSourceSessionFiles(
  bundle,
  extraRoot = null,
  inferenceClosureDigests = null,
  { requireRenderedOutputs = false } = {},
) {
  validateBundle(bundle);
  if (inferenceClosureDigests) {
    for (const record of bundle.records) {
      validateCurrentPhysicalMlxProvenance(record, inferenceClosureDigests);
    }
  }
  const roots = [...new Set([extraRoot, ROOT].filter(Boolean).map((root) => path.resolve(root)))];
  for (const session of bundle.sourceSessions ?? []) {
    const sourceFile = await resolveReceiptPath(session.sourcePath, roots);
    const sourceBytes = await readFile(sourceFile);
    if (createHash("sha256").update(sourceBytes).digest("hex") !== session.stdoutSha256) {
      fail(`${session.id}: sourcePath no longer matches stdoutSha256`);
    }
    if (session.kind !== "physical_mlx") continue;
    const boundRecords = bundle.records.filter((record) => Object.entries(record.derivation ?? {})
      .filter(([key]) => key !== "justification")
      .some(([, reference]) => reference.sourceSessionIds.includes(session.id)));
    if (boundRecords.length !== 1) {
      fail(`${session.id}: physical MLX session must bind exactly one evidence record`);
    }
    const record = boundRecords[0];
    const requestOutput = session.outputs.find((output) => output.role === "request");
    const avContents = new Map();
    for (const output of session.outputs) {
      const outputFile = isRenderedOutput(output) && !requireRenderedOutputs
        ? await findReceiptPath(output.path, roots)
        : await resolveReceiptPath(output.path, roots);
      // See `isRenderedOutput`: the render is not in the tree; its receipt is the evidence.
      if (outputFile === null) continue;
      const outputBytes = await readFile(outputFile);
      if (createHash("sha256").update(outputBytes).digest("hex") !== output.sha256
          || outputBytes.length !== output.bytes) {
        fail(`${session.id}: output ${output.path} no longer matches its SHA-256 receipt`);
      }
      if (output.role === "selected_av" || output.role === "reference_av") {
        avContents.set(
          output.role,
          parsePhysicalMlxAvContent(outputBytes, `${session.id}.${output.role}`),
        );
      }
    }
    validatePhysicalMlxAvContentsAgainstRecord(record, avContents, session.id);
    const requestBytes = await readFile(await resolveReceiptPath(requestOutput.path, roots));
    let request;
    try {
      request = JSON.parse(requestBytes.toString("utf8"));
    } catch {
      fail(`${session.id}: request receipt must contain JSON`);
    }
    if (canonicalJson(request) !== requestBytes.toString("utf8")) {
      fail(`${session.id}: request receipt must contain canonical JSON`);
    }
    if (request.action !== "run" || !request.planned) {
      fail(`${session.id}: request receipt must describe one fresh planned case`);
    }
    for (const key of [
      "logicalCaseId", "evidenceScope", "backend", "loadShape", "target", "strategy",
      "sourceProvenance", "calibrationFingerprint", "fixture",
    ]) {
      if (!equal(request.planned[key], record[key])) {
        fail(`${session.id}: request receipt ${key} does not match its evidence record`);
      }
    }
    const expectedSessionTarget = {
      tier: request.planned.target.tier,
      mode: request.planned.target.mode,
      overlay: request.planned.target.overlay,
      ...(request.planned.target.transformerVariant
        ? { transformerVariant: request.planned.target.transformerVariant }
        : {}),
      ...(request.planned.target.decoder ? { decoder: request.planned.target.decoder } : {}),
      rung: request.planned.strategy.rung,
    };
    if (!equal(capturedProvenance(request.repositories), capturedProvenance(record.repositories))
        || !equal(capturedProvenance(session.repositories), capturedProvenance(record.repositories))
        || !equal(request.hardware, record.hardware)
        || !equal(session.hardware, record.hardware)
        || session.capturedAt !== record.capturedAt
        || !equal(session.target, expectedSessionTarget)) {
      fail(`${session.id}: request receipt provenance does not match its evidence record`);
    }
    let providerResponse;
    try {
      providerResponse = JSON.parse(sourceBytes.toString("utf8"));
    } catch {
      fail(`${session.id}: provider response receipt must contain JSON`);
    }
    object(providerResponse, `${session.id}.providerResponse`);
    object(providerResponse.sourceCapture, `${session.id}.providerResponse.sourceCapture`);
    if (providerResponse.sourceCapture.kind !== session.kind
        || !equal(providerResponse.sourceCapture.inputs, session.inputs)
        || !equal(providerResponse.sourceCapture.claims, session.claims)
        || providerResponse.capturedAt !== session.capturedAt) {
      fail(`${session.id}: provider response source inputs, claims, or capture time do not match the session receipt`);
    }
    validateExactOutputReceipts(
      providerResponse?.sourceCapture?.outputs,
      physicalMlxExpectedRoles(providerResponse?.sourceCapture?.outputs, false),
      `${session.id}.providerResponse.sourceCapture.outputs`,
    );
    for (const providerOutput of providerResponse.sourceCapture.outputs) {
      physicalMlxOutputMetadata(
        providerOutput,
        `${session.id}.providerResponse.sourceCapture.outputs[${providerOutput.role}]`,
      );
      const sessionOutput = session.outputs.find((output) => output.role === providerOutput.role);
      if (!equal(
        {
          role: providerOutput.role,
          path: providerOutput.path,
          sha256: providerOutput.sha256,
          bytes: providerOutput.bytes,
        },
        sessionOutput,
      )) {
        fail(`${session.id}: provider response output attestation does not match the session receipt`);
      }
    }
    const expectedSessionId = physicalMlxSessionId({
      kind: providerResponse.sourceCapture.kind,
      logicalCaseId: request.planned.logicalCaseId,
      capturedAt: providerResponse.capturedAt,
      repositories: session.repositories,
      hardware: session.hardware,
      stdoutSha256: session.stdoutSha256,
    });
    if (session.id !== expectedSessionId) {
      fail(`${session.id}: physical MLX session id does not match its provider response digest`);
    }
    const reconstructedRecord = recordFromPhysicalMlxResponse(providerResponse, request, session);
    if (!equal(recordAsWitnessed(reconstructedRecord), recordAsWitnessed(record))) {
      fail(`${session.id}: provider response measurements do not match the evidence record`);
    }
  }
  return bundle;
}

export function evidenceSemantics(record, revisions) {
  validateRecord(record);
  if (record.evidenceScope === "fixture") return "fixture";
  if (record.evidenceScope === "candidate") return "candidate";
  if (record.status === "negative_complete") return "negative";
  if (!["complete", "runtime_complete"].includes(record.status)) return "gated";

  // sc-17774: currency is decided by the PROVIDER'S OWN compile closure, never by the inference pin.
  //
  // This used to read `record.repositories.inference.revision === revisions.inference`. The unit of
  // invalidation was therefore the whole inference repository at commit granularity: a commit to
  // `mlx-gen-z-image` demoted `flux2_dev`, and a documentation-only commit demoted all six
  // calibrated providers. Measured over the 90 days to `fbb00d6b`, all 2812 non-merge commits
  // demoted everything. The comment that used to sit here already stated the intended policy —
  // "invalidation is owned by calibrationBinding's provider ABI fingerprint" — and then the line
  // below it did the opposite for the inference side. That gap is what this change closes.
  //
  // The closure digest is derived in `scripts/inference-closure-digest.mjs` and lives in
  // `config/inference-provider-closures.json`; the record carries the digest it was captured under.
  const captured = record.repositories.inference.closureDigest;
  // Keyed `<backend>:<provider>` — a provider id alone is not unique. `krea_2_turbo_control` exists
  // on both mlx and candle with different crates, so the bare id would compare one backend's
  // measurements against the other backend's code.
  const provider = `${record.backend}:${record.target.provider}`;
  const live = revisions.inferenceClosureDigests?.[provider];
  // sc-22512: fail SAFE, not closed. Both of these used to `fail()` — a record carrying no captured
  // digest, and a lane carrying no declaration — so the ABSENCE of currency bookkeeping reddened
  // every consumer of this function, including `npm run check`. Under E8 absence never blocks: it
  // only withholds an improvement.
  //
  // `historical` is that answer, and it is strictly conservative. It is NOT the pin-equality
  // fallback this replaced (which would have let an unrelated commit decide currency, and could
  // read `current`): a record with no currency term to compare simply cannot certify a cell, so the
  // consumer falls back to the analytic estimate. The remedy is still to capture or declare — that
  // is now an improvement to make rather than a gate to clear.
  if (!captured || !live) return "historical";
  validateCurrentPhysicalMlxProvenance(record, revisions.inferenceClosureDigests);
  return captured === live ? "current" : "historical";
}

/**
 * The anchor COMPOSITION, fixed per backend lane rather than planned (sc-22514).
 *
 * An anchor is the one render a lane's derivation law can price everything else from, so the
 * composition is a property of the LAW, not an operator choice: `isDerivable` in
 * scripts/extract-memory-anchors.mjs accepts any MLX composition but accepts a candle anchor ONLY
 * when `staged_residency` is engaged and nothing deeper is. Planning the rung would let a capture
 * spend hours producing a render the extractor then refuses, and would reopen the rung grid this
 * story closed.
 *
 * ONE ESCAPE, and it is not an operator knob either (sc-22734): a plan row may carry its own
 * `strategy`, and it exists for a provider whose CONTRACT refuses the lane default. SenseNova
 * classifies `StagedResidency` as `StructurallyNotApplicable` on both lanes — it is one fused
 * dual-path transformer with no separable conditioning component, so there is no phase boundary to
 * release — and `contract.validate_selection` therefore rejects the candle default rung before any
 * weight is read. The override makes those rows plan the RESIDENT rung, which the contract admits.
 * It is derived, not chosen: a test in scripts/measure-memory-catalog.test.mjs requires a row's
 * effective rung to be `resident` exactly when the model's manifest lane block declares a
 * `memoryStrategyStructuralExemptions.staged_residency`, so this cannot be used to pick a rung the
 * architecture does not force.
 *
 * ## Where the values live (sc-22738)
 *
 * NOT here. `crates/sceneworks-worker/src/inference_runtime.rs` walks this same plan and asks each
 * row's contract to `validate_selection` the rung it will be captured at, and it used to RESPELL
 * these two defaults in Rust (`lane_default_rung`: mlx -> "resident", candle -> "staged_residency")
 * with nothing binding the two spellings — a lane default changed here would have left the Rust
 * walk asserting the OLD rung and still green. Both sides now read
 * `config/anchor-lane-default-strategy.json`, the Rust one through `include_str!`, so a change to
 * the composition is a change to one file and reds the walk unless the contracts follow.
 *
 * Read synchronously at module load and fail-closed: a missing lane, rung or engaged-rung list
 * throws here rather than degrading to a default composition no law authorized.
 */
export const ANCHOR_LANE_DEFAULT_STRATEGY_PATH = "config/anchor-lane-default-strategy.json";

function loadAnchorStrategy() {
  const declared = JSON.parse(
    readFileSync(path.join(ROOT, ANCHOR_LANE_DEFAULT_STRATEGY_PATH), "utf8"),
  ).lanes;
  const lanes = {};
  for (const backend of ["mlx", "candle"]) {
    const entry = declared?.[backend];
    if (typeof entry?.rung !== "string" || !Array.isArray(entry.engagedRungs) || entry.engagedRungs.length === 0) {
      fail(
        `${ANCHOR_LANE_DEFAULT_STRATEGY_PATH} declares no usable default composition for the ${backend} lane`,
      );
    }
    lanes[backend] = Object.freeze({
      rung: entry.rung,
      engagedRungs: Object.freeze([...entry.engagedRungs]),
      parameters: Object.freeze({}),
    });
  }
  return Object.freeze(lanes);
}

export const ANCHOR_STRATEGY = loadAnchorStrategy();

/**
 * SW-F363: `<lane> -> Set<provider>` of engines that stage EVERY request whatever rung is selected
 * (`enginesThatAlwaysStage` in the same file). Their least-optimized achievable anchor is the
 * staged composition: `validatePlan` makes their rows engage `staged_residency` and refuses a
 * `:resident` regime row for them, which would claim a render the engine cannot produce.
 */
function loadEnginesThatAlwaysStage() {
  const declared = JSON.parse(
    readFileSync(path.join(ROOT, ANCHOR_LANE_DEFAULT_STRATEGY_PATH), "utf8"),
  ).enginesThatAlwaysStage ?? {};
  return Object.freeze(Object.fromEntries(
    ["mlx", "candle"].map((backend) => [backend, new Set(declared[backend] ?? [])]),
  ));
}

export const ENGINES_THAT_ALWAYS_STAGE = loadEnginesThatAlwaysStage();

/**
 * `<modelId>:<tier>:<backend>[:<regime>]` — the anchor plan's key. The first three segments are the
 * cell identity itself; the optional fourth names one of the cell's regime anchors (SW-F363):
 *
 * - `resident`  — no memory optimization engaged. Only where the base row does not ALREADY plan
 *   the resident composition (the candle lane default is `staged_residency`); on MLX the base row
 *   is the resident anchor and a `:resident` row would measure it twice.
 * - `optimized` — every optimization the provider contract implements, engaged at once, with the
 *   one exact parameter tuple each bounded rung executes at.
 * - `lora`      — the base row's composition with one LoRA installed through `LoadSpec::adapters`.
 * - `resident_large` — the resident composition again, at a STRICTLY LARGER geometry than the base
 *   row's. The one regime whose request differs from its cell's: with the `resident` (or resident
 *   base) anchor it gives the image law a second measured size, so resident activation growth is
 *   measured rather than extrapolated from one point.
 *
 * Together with the base row that is the AGENTS.md two-anchor rule (the lowest- and highest-memory
 * fits are measured, everything between is derived) plus one overlay witness. The enum is closed,
 * so a regime grid is as unwritable as a rung grid.
 */
export const ANCHOR_REGIMES = Object.freeze(["resident", "optimized", "lora", "resident_large"]);
const ANCHOR_KEY = /^([a-z][a-z0-9_]*):(default|q4|q8|bf16|fp8r|nvfp4|fp8|nf4|int8-convrot):(mlx|candle)(?::(dev|distilled):(conv|diffvae))?(?::(resident|optimized|lora|resident_large))?$/;

export function parseAnchorKey(key) {
  const match = ANCHOR_KEY.exec(typeof key === "string" ? key : "");
  if (!match || (["fp8", "nf4", "int8-convrot"].includes(match[2])
      && (match[1] !== "ideogram_4_6_dev" || match[3] !== "candle")) ||
      (match?.[4] && (match[1] !== "ltx_2_5" || !ltx25CalibrationSuffix(match[3], match[4], match[5])))) {
    fail(`anchor key ${JSON.stringify(key)} must be <modelId>:<tier>:<backend>[:<transformerVariant>:<decoder>][:<regime>]`);
  }
  return { modelId: match[1], tier: match[2], backend: match[3], regime: match[6] ?? null,
    ...(match[4] ? { transformerVariant: match[4], decoder: match[5] } : {}) };
}

/** The base (cell) key a regime key belongs to; a base key is its own. */
export function baseAnchorKey(key) {
  const { modelId, tier, backend, transformerVariant, decoder } = parseAnchorKey(key);
  return `${modelId}:${tier}:${backend}${ltx25CalibrationSuffix(backend, transformerVariant, decoder)}`;
}

/**
 * The parameter(s) each bounded rung executes at — gen-core's `validate_selected_parameters`
 * requires exactly these for an engaged rung (`transformerWindowComponent` has a DiT default, so it
 * is optional) and refuses them for a rung the selection does not engage.
 */
const RUNG_PARAMETERS = Object.freeze({
  // gen-core's cost order never engages staging under a deeper rung (`MemoryStrategy::engages`):
  // only selecting it, or `stageResidency: true` beside a deeper rung, does. So the flag is
  // required exactly when a deeper rung engages it — see `validateStrategyParameters`.
  staged_residency: Object.freeze({ required: [], optional: ["stageResidency"] }),
  bounded_decode: Object.freeze({ required: ["decodeTileEdge", "decodeOverlap"], optional: [] }),
  bounded_attention: Object.freeze({ required: ["attentionChunkSize"], optional: [] }),
  bounded_transformer_residency: Object.freeze({
    required: ["transformerWindowSize"],
    optional: ["transformerWindowComponent"],
  }),
});

/** The composition `planAnchor` sends for a row: its own `strategy`, else the lane default. */
export function plannedAnchorStrategy(anchor, backend) {
  const strategy = anchor.strategy ?? ANCHOR_STRATEGY[backend];
  return {
    rung: strategy.rung,
    engagedRungs: [...strategy.engagedRungs],
    parameters: { ...(strategy.parameters ?? {}) },
  };
}

function validateStrategyParameters(key, strategy) {
  const engaged = new Set(strategy.engagedRungs);
  const allowed = new Set();
  for (const [rung, { required, optional }] of Object.entries(RUNG_PARAMETERS)) {
    if (!engaged.has(rung)) continue;
    for (const name of required) {
      if (!Object.hasOwn(strategy.parameters, name)) {
        fail(`anchor plan is invalid: ${key}: strategy engages ${rung} but names no parameters.${name}`);
      }
      allowed.add(name);
    }
    for (const name of optional) allowed.add(name);
  }
  const explicitStaging = engaged.has("staged_residency") && strategy.rung !== "staged_residency";
  if (explicitStaging !== (strategy.parameters.stageResidency === true)) {
    fail(
      `anchor plan is invalid: ${key}: parameters.stageResidency is true exactly when a rung deeper ` +
        "than staged_residency engages it (gen-core engages staging under a deeper rung only on that flag)",
    );
  }
  for (const name of Object.keys(strategy.parameters)) {
    if (!allowed.has(name)) {
      fail(`anchor plan is invalid: ${key}: strategy.parameters.${name} belongs to no rung the strategy engages`);
    }
  }
}

/** The fields a regime row shares with its base row: the cell's request, not its composition. */
const REGIME_SHARED_FIELDS = Object.freeze([
  "provider", "mode", "referenceCount", "transformerVariant", "decoder", "geometry", "evidenceScope",
]);

/** Hold one regime row to its base row and to its regime (SW-F363). */
function validateRegimeRow(plan, key, regime, backend) {
  const anchor = plan.anchors[key];
  const baseKey = baseAnchorKey(key);
  // A cell can retain its explicit resident record as the request baseline when
  // the former lane-default row was only an intermediate composition.
  const base = plan.anchors[baseKey] ?? plan.anchors[`${baseKey}:resident`];
  if (!base) fail(`anchor plan is invalid: ${key}: a regime row needs its base row ${baseKey} or explicit resident baseline`);
  for (const field of REGIME_SHARED_FIELDS) {
    if (regime === "resident_large" && field === "geometry") continue;
    if (!equal(anchor[field], base[field])) {
      fail(`anchor plan is invalid: ${key}: ${field} must equal the base row ${baseKey}'s — a regime changes the composition, never the request`);
    }
  }
  const strategy = plannedAnchorStrategy(anchor, backend);
  const baseStrategy = plannedAnchorStrategy(base, backend);
  if (regime === "lora") {
    if (anchor.overlay !== "lora" || base.overlay !== "none") {
      fail(`anchor plan is invalid: ${key}: a lora regime row plans overlay "lora" over an overlay-free base row`);
    }
    if (!equal(strategy, baseStrategy)) {
      fail(`anchor plan is invalid: ${key}: a lora regime row renders the base row ${baseKey}'s composition`);
    }
    return;
  }
  if (anchor.overlay !== base.overlay) {
    fail(`anchor plan is invalid: ${key}: overlay must equal the base row ${baseKey}'s`);
  }
  if (!anchor.strategy) fail(`anchor plan is invalid: ${key}: a ${regime} regime row states its strategy`);
  if (regime === "resident_large") {
    const g = anchor.geometry ?? {};
    const b = base.geometry ?? {};
    if (g.batch !== b.batch || g.frames !== b.frames || g.frames !== 1) {
      fail(`anchor plan is invalid: ${key}: a resident_large row is a still image at the base row ${baseKey}'s batch`);
    }
    if (!(g.width * g.height > b.width * b.height)) {
      fail(`anchor plan is invalid: ${key}: a resident_large row renders strictly more pixels than the base row ${baseKey}`);
    }
    if (ENGINES_THAT_ALWAYS_STAGE[backend].has(anchor.provider)) {
      fail(`anchor plan is invalid: ${key}: ${anchor.provider} stages every request on ${backend}, so a resident render cannot be captured`);
    }
    if (!equal(strategy, { rung: "resident", engagedRungs: ["resident"], parameters: {} })) {
      fail(`anchor plan is invalid: ${key}: the resident_large regime engages the resident rung alone`);
    }
    return;
  }
  if (regime === "resident") {
    if (ENGINES_THAT_ALWAYS_STAGE[backend].has(anchor.provider)) {
      fail(
        `anchor plan is invalid: ${key}: ${anchor.provider} stages every request on ${backend}, so its ` +
          "least-optimized anchor is the staged base row and a resident render cannot be captured",
      );
    }
    if (!equal(strategy, { rung: "resident", engagedRungs: ["resident"], parameters: {} })) {
      fail(`anchor plan is invalid: ${key}: the resident regime engages the resident rung alone`);
    }
    if (base !== anchor && baseStrategy.rung === "resident") {
      fail(`anchor plan is invalid: ${key}: the base row ${baseKey} already plans the resident composition`);
    }
    return;
  }
  // optimized: the deepest engaged rung is the selected one, and it engages strictly more than the
  // base row does. That every rung the CONTRACT implements is engaged is the contract's question,
  // answered weights-free by crates/sceneworks-worker/src/inference_runtime.rs.
  const order = [...RUNG_SET];
  const deepest = [...strategy.engagedRungs].sort((left, right) => order.indexOf(left) - order.indexOf(right)).at(-1);
  if (strategy.rung !== deepest) {
    fail(`anchor plan is invalid: ${key}: the optimized regime selects its deepest engaged rung ${deepest}, not ${strategy.rung}`);
  }
  if (
    !baseStrategy.engagedRungs.every((rung) => strategy.engagedRungs.includes(rung))
    || strategy.engagedRungs.length <= baseStrategy.engagedRungs.length
  ) {
    fail(`anchor plan is invalid: ${key}: the optimized regime engages strictly more than the base row ${baseKey}`);
  }
}

/**
 * Model ids the anchor plan may name, derived from the typed catalog registry
 * (`config/manifests/registry/specs.json` and `config/manifests/registry/evidence.json`).
 *
 * The schema's key pattern only constrains the SHAPE of a model id, so without this a plan could
 * name an INVENTED model — `krea_2_turbo_b:q4:mlx`, a byte-for-byte copy of `krea_2_turbo:q4:mlx` —
 * and buy itself a schema-valid second measurement of one physical cell.
 */
let catalogModelIdsCache;
function catalogModelIds() {
  if (catalogModelIdsCache !== undefined) return catalogModelIdsCache;
  const ids = new Set();
  for (const relative of [
    "config/manifests/registry/specs.json",
    "config/manifests/registry/evidence.json",
  ]) {
    try {
      const parsed = JSON.parse(readFileSync(path.join(ROOT, relative), "utf8"));
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        for (const id of Object.keys(parsed)) {
          if (typeof id === "string" && id) ids.add(id);
        }
      }
    } catch {
      // Fall through to check the other source.
    }
  }
  return (catalogModelIdsCache = ids.size ? ids : null);
}

/**
 * Schema-validate an anchor plan. The plan cannot express a second measurement of one cell, a
 * geometry or parameter sweep, a rung grid, a negative case or a batch group — see
 * packages/schemas/memory-anchor-plan.schema.json. Nothing here re-checks those by hand: the
 * schema is the enforcement, and this is the seam that runs it.
 *
 * The one thing the schema CANNOT see is whether a well-shaped model id names a real model, so
 * that is checked here against `catalogModelIds()`.
 */
function validatePlanContents(plan, requireCanonicalCalibration) {
  object(plan, "anchor plan");
  const errors = schemaErrors(plan, ANCHOR_PLAN_SCHEMA);
  if (errors.length) fail(`anchor plan is invalid: ${errors.slice(0, 8).join("; ")}`);
  const knownModelIds = catalogModelIds();
  const calibrationParents = JSON.parse(readFileSync(path.join(ROOT, "config/manifests/registry/memory-route-policy.json"), "utf8")).calibrationParents ?? {};
  for (const [key, anchor] of Object.entries(plan.anchors)) {
    const { modelId, tier, backend, regime } = parseAnchorKey(key);
    // Synthetic plans used by the test suites are exempt, and can only be exempt while they are
    // BOTH named `fixture_*` and scoped `fixture` — a scope that derives no closure digest and can
    // never become current evidence. An `authoritative` or `candidate` anchor has no such door.
    const syntheticFixture = modelId.startsWith("fixture_") && anchor.evidenceScope === "fixture";
    if (knownModelIds && !syntheticFixture && !knownModelIds.has(modelId)) {
      fail(
        `${key}: model id ${JSON.stringify(modelId)} is not a typed catalog model in ` +
          "config/manifests/registry/{specs,evidence}.json; an invented model id is a " +
          "second measurement of an existing cell wearing a new name",
      );
    }
    if (requireCanonicalCalibration && !syntheticFixture && calibrationParents[modelId]) {
      fail(`${key}: checkpoint derives calibration from ${calibrationParents[modelId].modelId}; remove the independent capture`);
    }
    if (modelId === "ltx_2_5" && (!anchor.transformerVariant || !anchor.decoder)) {
      fail(`${key}: an LTX-2.5 anchor requires transformerVariant and decoder`);
    }
    if (modelId === "ltx_2_5" && baseAnchorKey(key) !== `${modelId}:${tier}:${backend}${ltx25CalibrationSuffix(backend, anchor.transformerVariant, anchor.decoder)}`) {
      fail(`${key}: LTX-2.5 calibration key must identify its exact transformer and decoder`);
    }
    if (modelId !== "ltx_2_5" && (anchor.transformerVariant || anchor.decoder)) {
      fail(`${key}: transformerVariant/decoder are LTX-2.5 axes only`);
    }
    if (modelId === "ideogram_4_6_dev") {
      const base = baseAnchorKey(key);
      if (!["bf16", "q4", "q8", "fp8", "nf4", "int8-convrot"].includes(tier)
        || anchor.provider !== modelId || anchor.overlay !== "none"
        || ![null, "optimized"].includes(regime) || !plan.anchors[`${base}:optimized`]
        || (regime === null && !equal(plannedAnchorStrategy(anchor, backend),
          { rung: "resident", engagedRungs: ["resident"], parameters: {} }))
        || (regime === "optimized" && !["resident", "staged_residency", "bounded_decode",
          "bounded_attention", "bounded_transformer_residency"].every(
          rung => anchor.strategy?.engagedRungs?.includes(rung)))
        || (regime === "optimized" && anchor.fixture !== plan.anchors[base]?.fixture)) {
        fail(`${key}: Ideogram 4.6 Dev requires a resident base and one fully optimized anchor for the same installed tier`);
      }
    }
    validateStrategyParameters(key, plannedAnchorStrategy(anchor, backend));
    if (anchor.residentOnly && (
      ![null, "resident"].includes(regime) ||
      plannedAnchorStrategy(anchor, backend).rung !== "resident" ||
      plan.anchors[`${baseAnchorKey(key)}:optimized`]
    )) {
      fail(`${key}: a resident-only provider has one resident endpoint and no optimized row`);
    }
    // SW-F363: a row of an always-staging engine records the staging it renders under.
    if (
      ENGINES_THAT_ALWAYS_STAGE[backend].has(anchor.provider)
      && !plannedAnchorStrategy(anchor, backend).engagedRungs.includes("staged_residency")
    ) {
      fail(
        `anchor plan is invalid: ${key}: ${anchor.provider} stages every request on ${backend}, so the ` +
          "row's composition must engage staged_residency to record what the engine renders",
      );
    }
    if (regime) validateRegimeRow(plan, key, regime, backend);
  }
  return plan;
}

export function validatePlan(plan) {
  return validatePlanContents(plan, true);
}

/** Every planned anchor, in key order. */
export function planAnchors(plan) {
  validatePlan(plan);
  return Object.keys(plan.anchors).sort().map((key) => planAnchor(plan, key));
}

/**
 * The ONE planned case for one anchor key.
 *
 * The wire shape the adapters consume is unchanged — `expectedResult`, `negative`,
 * `modelLoadPolicy` and `modelLoadGroup` are still sent — but they are CONSTANTS now rather than
 * plan fields: an anchor capture is one fresh model load of one passing case, and there is no
 * spelling of the plan that says otherwise.
 */
export function planAnchor(plan, key) {
  validatePlan(plan);
  return plannedAnchorCase(plan, key);
}

/** The separate adapter-equivalence proof replays a frozen request. It may
 * exercise a derived checkpoint, but its fixture never enters the catalog plan.
 */
export function planProofAnchor(plan, key) {
  validatePlanContents(plan, false);
  return plannedAnchorCase(plan, key);
}

function plannedAnchorCase(plan, key) {
  const { modelId, tier, backend, regime } = parseAnchorKey(key);
  const anchor = plan.anchors[key];
  if (!anchor) {
    fail(`unknown anchor ${JSON.stringify(key)}; the plan declares: ${Object.keys(plan.anchors).sort().join(", ")}`);
  }
  const spec = {
    evidenceScope: anchor.evidenceScope,
    backend,
    loadShape: anchor.loadShape,
    target: {
      provider: anchor.provider,
      modelId,
      tier,
      mode: anchor.mode,
      ...(anchor.referenceCount !== undefined ? { referenceCount: anchor.referenceCount } : {}),
      overlay: anchor.overlay,
      ...(anchor.transformerVariant ? { transformerVariant: anchor.transformerVariant } : {}),
      ...(anchor.decoder ? { decoder: anchor.decoder } : {}),
      // SW-F363: present on a regime row only, so a base row's case and record ids are unchanged.
      ...(regime ? { anchorRegime: regime } : {}),
      geometry: anchor.geometry,
    },
    // The row's one exact parameter tuple travels with its rung (SW-F363); a row without a bounded
    // rung sends `{}`, exactly as before.
    strategy: plannedAnchorStrategy(anchor, backend),
    ...(anchor.sourceProvenance ? { sourceProvenance: anchor.sourceProvenance } : {}),
    calibrationFingerprint: anchor.calibrationFingerprint,
    fixture: anchor.fixture,
    negative: false,
  };
  return {
    logicalCaseId: logicalCaseId(spec),
    ...spec,
    expectedResult: "passed",
    modelLoadPolicy: "fresh_per_case",
    modelLoadGroup: null,
  };
}

const LTX25_CAPTURE_TIERS = ["q4", "q8", "bf16"];
/**
 * The engine provider each lane's adapter loads LTX-2.5 through — the SAME public snapshot, under
 * two different engine ids (sc-22725). MLX's arm is `ltx_2_5` (mlx.rs); Candle's is
 * `ltx_2_5_distilled` (candle.rs `LTX25_ID`, `candle-gen-ltx` `MODEL_25_ID`). The snapshot binding
 * is therefore a MODEL-level fact, not an MLX-only one, and this table is what keeps the refusal
 * honest: a lane not listed here, or a plan row naming some other provider on a listed lane, is
 * still refused rather than silently prepared against the wrong artifact family.
 */
export const LTX25_LANE_PROVIDERS = Object.freeze({ mlx: "ltx_2_5", candle: "ltx_2_5_distilled" });
function ltx25ArtifactKey(planned) {
  const variant = planned?.target?.transformerVariant;
  const tier = planned?.target?.tier;
  if (!LTX25_TRANSFORMER_VARIANTS.includes(variant) || !LTX25_CAPTURE_TIERS.includes(tier)) {
    fail(`LTX-2.5 capture target requires transformerVariant=${
      LTX25_TRANSFORMER_VARIANTS.join("|")
    } and tier=${LTX25_CAPTURE_TIERS.join("|")}`);
  }
  return `${variant}/${tier}`;
}

async function requireLtx25File(file, label) {
  let metadata;
  try {
    metadata = await stat(file);
  } catch (error) {
    fail(`${label} is missing at ${file}: ${error.message}`);
  }
  if (!metadata.isFile() || metadata.size < 1) fail(`${label} must be one non-empty file at ${file}`);
  return metadata;
}

async function hashLtx25File(file, label, trustedRoot) {
  const metadata = await requireLtx25File(file, label);
  const physical = await realpath(file);
  const boundary = await realpath(trustedRoot);
  const relation = path.relative(boundary, physical);
  if (!relation || relation.startsWith("..") || path.isAbsolute(relation)) {
    fail(`${label} escaped the repository cache boundary at ${file}`);
  }
  let bytes = 0;
  let digest;
  try {
    digest = await sha256File(physical, { onChunk: chunk => { bytes += chunk.length; } });
  } catch (error) {
    fail(`hash ${label} at ${file}: ${error.message}`);
  }
  if (bytes !== metadata.size) fail(`${label} changed size while it was being hashed at ${file}`);
  return { path: file, bytes, sha256: digest };
}

export async function prepareLtx25CaptureArtifacts(
  snapshotRoot,
  plannedCases,
  inventoryFor = hashArtifactInventory,
  tierSnapshotRoot = null,
) {
  if (typeof snapshotRoot !== "string" || !snapshotRoot || !path.isAbsolute(snapshotRoot)) {
    fail("--ltx25-snapshot-root must be one absolute path");
  }
  if (!Array.isArray(plannedCases) || plannedCases.length === 0) {
    fail("LTX-2.5 snapshot preparation requires at least one selected case");
  }
  if (plannedCases.some((planned) =>
    planned.target?.modelId !== "ltx_2_5" ||
    planned.target?.provider !== LTX25_LANE_PROVIDERS[planned.backend])) {
    fail(
      "--ltx25-snapshot-root is valid only for the ltx_2_5 plan on a lane that loads its own " +
        `LTX-2.5 provider (${Object.entries(LTX25_LANE_PROVIDERS)
          .map(([backend, provider]) => `${backend}:${provider}`)
          .join(", ")})`,
    );
  }

  const requested = path.resolve(snapshotRoot);
  let resolved;
  try {
    resolved = await realpath(requested);
  } catch (error) {
    fail(`cannot canonicalize --ltx25-snapshot-root ${requested}: ${error.message}`);
  }
  if (resolved !== requested) {
    fail(`--ltx25-snapshot-root must be the canonical snapshot path, got ${requested} -> ${resolved}`);
  }
  const snapshotsDirectory = path.dirname(resolved);
  const repositoryDirectory = path.dirname(snapshotsDirectory);
  const expectedRepositoryDirectory = `models--${LTX25_CAPTURE_REPOSITORY.replaceAll("/", "--")}`;
  if (
    path.basename(resolved) !== LTX25_CAPTURE_REVISION ||
    path.basename(snapshotsDirectory) !== "snapshots" ||
    path.basename(repositoryDirectory) !== expectedRepositoryDirectory
  ) {
    fail(
      `--ltx25-snapshot-root must be ${expectedRepositoryDirectory}/snapshots/${LTX25_CAPTURE_REVISION}`,
    );
  }

  const enhancer = path.join(resolved, "enhancer");
  const enhancerRequired = plannedCases.some((planned) => planned.backend !== "candle");
  let enhancerArtifact = null;
  let enhancerEntries = null;
  try {
    enhancerEntries = await readdir(enhancer);
  } catch (error) {
    if (enhancerRequired || error?.code !== "ENOENT") {
      fail(`LTX-2.5 enhancer directory is missing at ${enhancer}: ${error.message}`);
    }
  }
  if (enhancerEntries !== null) {
    if (enhancerEntries.length === 0) fail(`LTX-2.5 enhancer directory is empty at ${enhancer}`);
    const canonicalEnhancer = await realpath(enhancer);
    if (canonicalEnhancer !== enhancer) fail(`LTX-2.5 enhancer root must be canonical: ${enhancer}`);
    let enhancerInventory;
    try {
      enhancerInventory = await inventoryFor(enhancer, { trustedRoot: repositoryDirectory });
    } catch (error) {
      fail(`hash LTX-2.5 enhancer artifact inventory: ${error.message}`);
    }
    if (!Number.isSafeInteger(enhancerInventory.bytes) || enhancerInventory.bytes <= 0 ||
        !/^[0-9a-f]{64}$/.test(enhancerInventory.sha256)) {
      fail("LTX-2.5 enhancer artifact inventory is malformed");
    }
    enhancerArtifact = {
      root: enhancer,
      bytes: enhancerInventory.bytes,
      sha256: enhancerInventory.sha256,
    };
  }
  const needsDevAdapter = plannedCases.some(
    (planned) => planned.target.transformerVariant === "dev",
  );
  const devAdapter = needsDevAdapter
    ? await hashLtx25File(
        path.join(resolved, "distilled_lora", "ltx-2.5-22b-distilled-lora-450-bf16.safetensors"),
        "LTX-2.5 dev refinement adapter",
        repositoryDirectory,
      )
    : null;

  // The tier roots' own snapshot: the MLX bundle, or (SW-7285) the Candle twin for a Candle q4/q8
  // capture, validated as exactly the twin's pinned snapshot.
  let tierResolved = resolved;
  let tierRepositoryDirectory = repositoryDirectory;
  let tierIdentity = { repository: LTX25_CAPTURE_REPOSITORY, revision: LTX25_CAPTURE_REVISION };
  if (tierSnapshotRoot !== null) {
    if (typeof tierSnapshotRoot !== "string" || !path.isAbsolute(tierSnapshotRoot)) {
      fail("--ltx25-tier-snapshot-root must be one absolute path");
    }
    if (plannedCases.some((planned) => planned.backend !== "candle" || !["q4", "q8"].includes(planned.target.tier))) {
      fail("--ltx25-tier-snapshot-root binds only a Candle q4/q8 LTX-2.5 capture");
    }
    const requestedTier = path.resolve(tierSnapshotRoot);
    try {
      tierResolved = await realpath(requestedTier);
    } catch (error) {
      fail(`cannot canonicalize --ltx25-tier-snapshot-root ${requestedTier}: ${error.message}`);
    }
    if (tierResolved !== requestedTier) {
      fail(`--ltx25-tier-snapshot-root must be the canonical snapshot path, got ${requestedTier} -> ${tierResolved}`);
    }
    tierRepositoryDirectory = path.dirname(path.dirname(tierResolved));
    const expectedTwin = `models--${LTX25_CANDLE_TWIN_REPOSITORY.replaceAll("/", "--")}`;
    if (
      path.basename(tierResolved) !== LTX25_CANDLE_TWIN_REVISION ||
      path.basename(path.dirname(tierResolved)) !== "snapshots" ||
      path.basename(tierRepositoryDirectory) !== expectedTwin
    ) {
      fail(`--ltx25-tier-snapshot-root must be ${expectedTwin}/snapshots/${LTX25_CANDLE_TWIN_REVISION}`);
    }
    tierIdentity = { repository: LTX25_CANDLE_TWIN_REPOSITORY, revision: LTX25_CANDLE_TWIN_REVISION };
  }

  const artifacts = new Map();
  const keys = [...new Set(plannedCases.map(ltx25ArtifactKey))].sort();
  for (const key of keys) {
    const root = path.join(tierResolved, ...key.split("/"));
    let canonicalRoot;
    try {
      canonicalRoot = await realpath(root);
    } catch (error) {
      fail(`LTX-2.5 nested artifact root ${key} is missing at ${root}: ${error.message}`);
    }
    if (canonicalRoot !== root) fail(`LTX-2.5 nested artifact root ${key} must be canonical: ${root}`);
    await requireLtx25File(path.join(root, "split_model.json"), `LTX-2.5 ${key} split manifest`);
    const matching = plannedCases.filter((planned) => ltx25ArtifactKey(planned) === key);
    if (matching.some((planned) => planned.target.decoder === "conv")) {
      await requireLtx25File(path.join(root, "vae_decoder.safetensors"), `LTX-2.5 ${key} ConvVAE decoder`);
    }
    if (matching.some((planned) => planned.target.decoder === "diffvae")) {
      await requireLtx25File(
        path.join(root, "vae_diffusion_decoder.safetensors"),
        `LTX-2.5 ${key} DiffVAE decoder`,
      );
    }
    let inventory;
    try {
      inventory = await inventoryFor(root, { trustedRoot: tierRepositoryDirectory });
    } catch (error) {
      fail(`hash LTX-2.5 ${key} artifact inventory: ${error.message}`);
    }
    if (!Number.isSafeInteger(inventory.bytes) || inventory.bytes <= 0 ||
        !/^[0-9a-f]{64}$/.test(inventory.sha256)) {
      fail(`LTX-2.5 ${key} artifact inventory is malformed`);
    }
    artifacts.set(key, { root, bytes: inventory.bytes, sha256: inventory.sha256 });
  }
  return {
    snapshotRoot: resolved,
    tierSnapshotRoot: tierSnapshotRoot === null ? null : tierResolved,
    repository: tierIdentity.repository,
    revision: tierIdentity.revision,
    enhancer: enhancerArtifact,
    devAdapter,
    artifacts,
  };
}

async function assertLtx25ArtifactsStable(sealed, plannedCases, inventoryFor = hashArtifactInventory) {
  const observed = await prepareLtx25CaptureArtifacts(
    sealed.snapshotRoot,
    plannedCases,
    inventoryFor,
    sealed.tierSnapshotRoot ?? null,
  );
  for (const field of ["snapshotRoot", "tierSnapshotRoot", "repository", "revision", "enhancer"]) {
    if (!equal(observed[field], sealed[field])) {
      fail(`LTX-2.5 ${field} changed after campaign preparation`);
    }
  }
  if (sealed.devAdapter) {
    const observedDevAdapter = observed.devAdapter ?? await hashLtx25File(
      sealed.devAdapter.path,
      "LTX-2.5 dev refinement adapter",
      path.dirname(path.dirname(sealed.snapshotRoot)),
    );
    if (!equal(observedDevAdapter, sealed.devAdapter)) {
      fail("LTX-2.5 devAdapter changed after campaign preparation");
    }
  }
  for (const key of new Set(plannedCases.map(ltx25ArtifactKey))) {
    if (!equal(observed.artifacts.get(key), sealed.artifacts.get(key))) {
      fail(`LTX-2.5 ${key} artifact inventory changed during provider execution`);
    }
  }
}

export function ltx25ProviderEnvironment(prepared, planned, baseEnvironment = process.env) {
  const environment = { ...baseEnvironment };
  for (const name of [
    "SCENEWORKS_LTX25_ROOT",
    "SCENEWORKS_ADAPTER_WEIGHTS_ROOT",
    "SCENEWORKS_ADAPTER_REPOSITORY",
    "SCENEWORKS_ADAPTER_REVISION",
    "SCENEWORKS_ADAPTER_COMPONENT_ENHANCER",
    "SCENEWORKS_ADAPTER_COMPONENT_DIFFUSION_VIDEO_VAE",
    "SCENEWORKS_ADAPTER_ADAPTERS_JSON",
    "SCENEWORKS_ADAPTER_SOURCE_INPUTS_JSON",
    "SCENEWORKS_MEMORY_MODEL_BYTES",
    "SCENEWORKS_MEMORY_MODEL_INVENTORY_SHA256",
    "SCENEWORKS_LTX25_ENHANCER_BYTES",
    "SCENEWORKS_LTX25_ENHANCER_INVENTORY_SHA256",
    "SCENEWORKS_LTX25_DEV_ADAPTER_BYTES",
    "SCENEWORKS_LTX25_DEV_ADAPTER_SHA256",
    "SCENEWORKS_LTX25_DISTILL_LORA_ROOT",
  ]) delete environment[name];
  environment.SCENEWORKS_LTX25_REPOSITORY = prepared.repository;
  environment.SCENEWORKS_LTX25_REVISION = prepared.revision;
  environment.SCENEWORKS_ADAPTER_REPOSITORY = prepared.repository;
  environment.SCENEWORKS_ADAPTER_REVISION = prepared.revision;
  if (planned) {
    const key = ltx25ArtifactKey(planned);
    const artifact = prepared.artifacts.get(key);
    if (!artifact) fail(`LTX-2.5 prepared snapshot has no inventory for ${key}`);
    environment.SCENEWORKS_LTX25_ROOT = artifact.root;
    environment.SCENEWORKS_ADAPTER_WEIGHTS_ROOT = artifact.root;
    if (planned.target.decoder === "diffvae") {
      environment.SCENEWORKS_ADAPTER_COMPONENT_DIFFUSION_VIDEO_VAE = path.join(artifact.root, "vae_diffusion_decoder.safetensors");
    }
    environment.SCENEWORKS_MEMORY_MODEL_BYTES = String(artifact.bytes);
    environment.SCENEWORKS_MEMORY_MODEL_INVENTORY_SHA256 = artifact.sha256;
    if (prepared.enhancer) {
      environment.SCENEWORKS_LTX25_ENHANCER_BYTES = String(prepared.enhancer.bytes);
      environment.SCENEWORKS_LTX25_ENHANCER_INVENTORY_SHA256 = prepared.enhancer.sha256;
      if (prepared.enhancer.root) {
        environment.SCENEWORKS_ADAPTER_COMPONENT_ENHANCER = prepared.enhancer.root;
      }
    }
    const extraSourceInputs = ltx25ExpectedSourceInputs(prepared, planned).filter((input) => input.role !== "base");
    if (extraSourceInputs.length > 0) {
      environment.SCENEWORKS_ADAPTER_SOURCE_INPUTS_JSON = JSON.stringify(extraSourceInputs);
    }
    if (planned.target.transformerVariant === "dev") {
      if (!prepared.devAdapter) fail("LTX-2.5 prepared snapshot has no dev adapter inventory");
      environment.SCENEWORKS_LTX25_DEV_ADAPTER_BYTES = String(prepared.devAdapter.bytes);
      environment.SCENEWORKS_LTX25_DEV_ADAPTER_SHA256 = prepared.devAdapter.sha256;
      // The Candle arm resolves the official stage-two refinement LoRA from the snapshot ROOT
      // (candle.rs `ltx25_official_dev_adapter` → `SCENEWORKS_LTX25_DISTILL_LORA_ROOT`, joined with
      // `distilled_lora/…`), where the MLX arm takes the file's bytes/digest.
      //
      // Both lanes bind the selected dev refinement adapter from the same
      // prepared, re-hashed snapshot.
      environment.SCENEWORKS_LTX25_DISTILL_LORA_ROOT = prepared.snapshotRoot;
      if (prepared.devAdapter.path) {
        environment.SCENEWORKS_ADAPTER_ADAPTERS_JSON = JSON.stringify([
          {
            path: prepared.devAdapter.path,
            scale: 1.0,
            kind: "lora",
            role: "adapter",
            name: "dev_refinement_lora",
            repository: prepared.repository,
            revision: prepared.revision,
          },
        ]);
      }
    }
  }
  return environment;
}

function ltx25ExpectedSourceInputs(prepared, planned) {
  const key = ltx25ArtifactKey(planned);
  const artifact = prepared.artifacts.get(key);
  if (!artifact) fail(`LTX-2.5 prepared snapshot has no inventory for ${key}`);
  const inputs = [{
    role: "base",
    path: artifact.root,
    bytes: artifact.bytes,
    sha256: artifact.sha256,
    repository: prepared.repository,
    resolvedRevision: prepared.revision,
    variant: planned.target.tier,
  }];
  if (prepared.enhancer) {
    inputs.push({
      role: "enhancer",
      path: prepared.enhancer.root,
      bytes: prepared.enhancer.bytes,
      sha256: prepared.enhancer.sha256,
      repository: prepared.repository,
      resolvedRevision: prepared.revision,
      variant: "enhancer",
    });
  }
  if (planned.target.transformerVariant === "dev") {
    if (!prepared.devAdapter) fail("LTX-2.5 prepared snapshot has no dev adapter inventory");
    inputs.push({
      role: "adapter",
      path: prepared.devAdapter.path,
      bytes: prepared.devAdapter.bytes,
      sha256: prepared.devAdapter.sha256,
      repository: prepared.repository,
      resolvedRevision: prepared.revision,
      variant: "dev_refinement_lora",
    });
  }
  return inputs;
}

/**
 * Content identity of a source-session input: everything that identifies the bytes, minus the
 * absolute snapshot `path`, which is machine-layout state rather than artifact identity.
 */
function ltx25InputContentIdentity(input) {
  return {
    role: input?.role,
    bytes: input?.bytes,
    sha256: input?.sha256,
    repository: input?.repository,
    resolvedRevision: input?.resolvedRevision,
    variant: input?.variant,
  };
}

function execute(command, args, input, { env, forwardStderr = false } = {}) {
  return new Promise((resolve, reject) => {
    const hasInput = input !== undefined;
    const child = spawn(command, args, metalChildOptions({
      stdio: [hasInput ? "pipe" : "ignore", "pipe", "pipe"],
      windowsHide: true,
      ...(env ? { env } : {}),
    }));
    let stdout = "";
    let stderr = "";
    let spawnError;
    let stdinError;
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
      if (forwardStderr) process.stderr.write(chunk);
    });
    child.on("error", (error) => (spawnError = error));
    child.stdin?.on("error", (error) => (stdinError = error));
    child.on("close", (code) => {
      if (spawnError) return reject(new Error(`could not start ${command}: ${spawnError.message}`));
      if (stdinError) {
        return reject(
          new Error(
            `${command} closed its provider-protocol stdin before consuming the JSON request: ${stdinError.message}`,
          ),
        );
      }
      return code === 0
        ? resolve(stdout)
        : reject(new Error(`${command} exited ${code}: ${stderr.trim() || "no stderr"}`));
    });
    if (hasInput) child.stdin.end(input);
  });
}

/**
 * Capture ONE anchor: one provider probe, one provider render, one record (sc-22514).
 *
 * This replaces `runProviderPlan`, whose job was to drive a campaign — a rung/geometry/parameter
 * grid, batched model loads, resume against a prior bundle, negative cases and per-invocation
 * checkpoints. Epic 22505 makes one anchor per (model, tier, lane) the whole measurement
 * obligation, so there is nothing left for a campaign to schedule: the unit of work IS the unit of
 * evidence, and a re-run is one more command rather than a resumable state machine.
 *
 * The output is a bundle in the same `{records: [...]}` shape the retained corpora use, with
 * exactly one record, so scripts/extract-memory-anchors.mjs consumes it unchanged.
 */
export async function captureAnchor({ plan, anchorKey, ...rest }) {
  return capturePlannedCase({ planned: planAnchor(plan, anchorKey), ...rest });
}

/**
 * The `repositories` block every capture and every bound carries: both HEADs, both dirty flags, and
 * the SceneWorks matrix source revision. Shared by [`capturePlannedCase`] and
 * [`recordExceededBound`] so a bound's provenance is assembled by the same code a record's is.
 */
async function probeRepositoryState({ sceneWorksRepo, inferenceRepo }) {
  const gitState = async (repo, sceneWorks = false) => ({
    revision: (await execute("git", ["-C", repo, "rev-parse", "HEAD"])).trim(),
    dirty: Boolean((await execute("git", ["-C", repo, "status", "--porcelain"])).trim()),
    ...(sceneWorks
      ? {
          matrixSourceRevision: `source-tree:${(
            await execute("git", ["-C", repo, "rev-parse", "HEAD^{tree}"])
          ).trim()}`,
        }
      : {}),
  });
  return {
    sceneWorks: await gitState(sceneWorksRepo, true),
    inference: await gitState(inferenceRepo),
  };
}

/** The lane closure digest resolver both capture arms stamp their `repositories.inference` with. */
function laneClosureDigestFor({ sceneWorksRepo, inferenceRepo }) {
  return async (laneKey, revision) => {
    const declarations = JSON.parse(
      await readFile(path.join(sceneWorksRepo, "config/inference-provider-closures.json"), "utf8"),
    );
    const crateDir = declarations.providers?.[laneKey]?.crate;
    // sc-22512: an undeclared lane does not REFUSE the capture. Returning no digest is the
    // conservative answer: the record carries no currency term, so it can never read `current`
    // and can never certify a cell. The measurement is still taken. Declaring the lane promotes
    // it later.
    if (!crateDir) return undefined;
    return providerClosureDigest({ repo: inferenceRepo, revision, provider: laneKey, crateDir })
      .digest;
  };
}

/**
 * The guard's verdict, read off its own event log (sc-22738).
 *
 * The `hard_stop` reason is the authority for BOTH figures — the guard spells them into it as
 * `physical_footprint_at_or_above_<ceiling>:observed_<footprint>` at the instant it fired — and the
 * final `sample` is cross-checked against it, so a truncated or interleaved log cannot yield a
 * bound whose footprint no sample ever saw. A log with no `hard_stop` returns `null`: the capture
 * failed for some other reason, and inventing a bound from its last sample would state an
 * inequality nothing measured.
 */
export function parseWatchdogHardStop(body) {
  let stop = null;
  let lastSample = null;
  for (const line of String(body).split("\n")) {
    if (!line.trim()) continue;
    const event = JSON.parse(line);
    if (event.event === "sample") lastSample = event;
    if (event.event === "hard_stop" && !stop) stop = event;
  }
  if (!stop) return null;
  const match = /^physical_footprint_at_or_above_(\d+):observed_(\d+)$/.exec(String(stop.reason));
  if (!match) {
    // sc-22738: the SECOND guard against a false lower bound, behind the runner's own
    // (`measure-memory-catalog.mjs` returns `runtime_budget_exceeded` for a wall-clock stop —
    // whether the guard made it or the runner's backstop did — before it ever calls
    // `record-exceeded`). A wall-clock stop is the case this is now most likely to see: the
    // probe ran out of its `--max-runtime-seconds` budget wherever its footprint happened to be,
    // which is not a line it was witnessed to cross. Anything that is not a footprint stop is
    // refused here for the same reason, whatever put it in the log.
    const runtime = /^runtime_at_or_above_(\d+(?:\.\d+)?)s$/.exec(String(stop.reason));
    fail(
      `watchdog hard stop ${JSON.stringify(stop.reason)} is not a physical-footprint stop; only a ` +
        "footprint stop states a lower bound on the render's peak" +
        (runtime
          ? `. This is a WALL-CLOCK stop: the probe reached its ${runtime[1]}s budget, which measures ` +
            "no memory at all — the capture is a failure, not an exceedance"
          : ""),
    );
  }
  const ceilingBytes = Number(match[1]);
  const observedFootprintBytes = Number(match[2]);
  if (!Number.isSafeInteger(ceilingBytes) || !Number.isSafeInteger(observedFootprintBytes)) {
    fail("watchdog hard stop states figures outside the safe integer range");
  }
  if (lastSample && lastSample.physicalFootprintBytes !== observedFootprintBytes) {
    fail(
      `watchdog hard stop claims footprint ${observedFootprintBytes} but its last sample read ` +
        `${lastSample.physicalFootprintBytes}`,
    );
  }
  return { reason: stop.reason, ceilingBytes, observedFootprintBytes };
}

/**
 * The two tokens Metal's process-scoped refusal is identified by (sc-22738, measured 2026-09-06).
 *
 * BOTH are required. The phrase alone appears in prose — this file, the runbook, a memory note —
 * and a stderr that merely mentions the failure mode is not one that suffered it; the IOGPU status
 * code is what the driver itself emits alongside it. Requiring the pair is what keeps a log line
 * about the hazard from being mistaken for the hazard.
 */
export const METAL_SUBMISSIONS_IGNORED_CODE = "00000004";
export const METAL_SUBMISSIONS_IGNORED_PHRASE = "kIOGPUCommandBufferCallbackErrorSubmissionsIgnored";

/**
 * Whether a provider's captured stderr carries Metal's submissions-ignored refusal.
 *
 * `[METAL] Command buffer execution failed: Ignored (for causing prior/excessive GPU errors)
 * (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)` — the engine surfaces it verbatim
 * out of mlx-c, so the adapter's exit-1 stderr is the only witness there is. The guard sees nothing:
 * it never fired, because `phys_footprint` never reached the kill line.
 */
export function metalSubmissionsIgnored(stderr) {
  const text = String(stderr ?? "");
  return text.includes(METAL_SUBMISSIONS_IGNORED_CODE) && text.includes(METAL_SUBMISSIONS_IGNORED_PHRASE);
}

/**
 * How far BELOW the wired limit the last good sample may sit and still be read as a wired-limit
 * refusal: 2% (sc-22738).
 *
 * Derived from the sampler, not chosen for comfort. The guard samples every 2 s, so the reading is
 * always at least one interval stale by the time Metal refuses. On the `flux2_dev:bf16:mlx` refusal
 * this rule was written from, the terminal climb was 679,821,816 bytes in 2.22 s (~306 MB/s), so one
 * interval of lag is ~612 MB — 0.70% of this host's 87,044,670,532-byte wired limit — and the peak
 * actually landed 56,660,196 bytes (0.065%) under it. 2% is ~2.8 intervals at that rate: loose
 * enough that a faster terminal climb still classifies, tight enough that a refusal taken WELL below
 * the limit is not laundered into a memory bound. A refusal outside the band is refused here and
 * stays a `capture_failed`: it was a GPU fault of some other kind, and nothing measured a ceiling.
 */
export const METAL_REFUSAL_TOLERANCE = 0.02;

/**
 * The peak `phys_footprint` the guard sampled, and the number of samples behind it (sc-22738).
 *
 * The PEAK, not the last sample: a refused process is torn down while the sampler is still running,
 * so the tail of the stream reads the shrinking husk (29 MB on the flux2 refusal) rather than the
 * render. A stream with no sample states no footprint and is refused rather than defaulted.
 */
export function parseWatchdogPeak(body) {
  let peak = null;
  let samples = 0;
  for (const line of String(body).split("\n")) {
    if (!line.trim()) continue;
    const event = JSON.parse(line);
    if (event.event !== "sample") continue;
    samples += 1;
    const footprint = event.physicalFootprintBytes;
    if (!Number.isSafeInteger(footprint) || footprint <= 0) {
      fail(`watchdog sample states a non-positive physical footprint ${JSON.stringify(footprint)}`);
    }
    if (peak === null || footprint > peak) peak = footprint;
  }
  if (peak === null) fail("the watchdog event log carries no sample, so it states no footprint at all");
  return { observedFootprintBytes: peak, samples };
}

/**
 * A process-scoped Metal refusal read as a measured bound (sc-22738, measured 2026-09-06).
 *
 * WHAT THE RUN PROVED. `flux2_dev:bf16:mlx` rendered for 775 s under the guard, reached a sampled
 * peak of 86,988,010,336 bytes — 0.065% under this host's 87,044,670,532-byte Metal wired limit —
 * and the adapter then exited 1 with the driver's own submissions-ignored refusal. The guard never
 * fired (its kill line is 94,822,600,832), so `parseWatchdogHardStop` reads nothing and the run used
 * to end as `capture_failed` with the store keeping no trace, while production went on admitting
 * the identical request at the ladder's bf16 rung.
 *
 * WHICH FIGURES THE BOUND CARRIES, AND WHY NOT THE WIRED LIMIT. `observedFootprintBytes` is the peak
 * the sampler actually read, and `ceilingBytes` is that same figure — the highest line the run is
 * WITNESSED to have crossed. Recording the wired limit as the ceiling would state that the run got
 * past a line it was only ever observed 56 MB short of, and `sceneworks_core::memory_anchor`'s
 * loader refuses exactly that (`observed_footprint_bytes < ceiling_bytes`). The limit is not lost:
 * it is carried on `hardware.wiredLimitBytes`, named in `reason`, and — as `wiredLimitBytes` — is
 * the term the tolerance band above is measured against, so a reader sees the whole gap.
 *
 * The two quantities are not interchangeable for a further reason `watchdogCeilings` already states:
 * `phys_footprint` counts every non-Metal page the group owns, the wired limit ceilings Metal
 * buffers alone. Their near-coincidence here is corroboration that the refusal was memory pressure,
 * which is all the tolerance band is asked to decide.
 */
function metalRefusalBound({ eventBody, providerStderr, wiredLimitBytes, hardware }) {
  if (!metalSubmissionsIgnored(providerStderr)) {
    fail(
      "the captured provider stderr carries no Metal submissions-ignored refusal " +
        `(${METAL_SUBMISSIONS_IGNORED_CODE}:${METAL_SUBMISSIONS_IGNORED_PHRASE}); a failure that ` +
        "names no refusal states no bound",
    );
  }
  if (!Number.isSafeInteger(wiredLimitBytes) || wiredLimitBytes <= 0) {
    fail("--wired-limit-bytes must be a positive safe integer");
  }
  // The runner passes the limit its OWN probe read before the capture; the probe above read it
  // again after. A host whose Metal policy moved between the two is a host neither reading speaks
  // for, so the bound is refused rather than keyed on whichever figure arrived last.
  if (hardware.wiredLimitBytes !== wiredLimitBytes) {
    fail(
      `--wired-limit-bytes ${wiredLimitBytes} is not the wired limit this adapter probes ` +
        `(${hardware.wiredLimitBytes}); the host's Metal ceiling moved during the capture`,
    );
  }
  const { observedFootprintBytes } = parseWatchdogPeak(eventBody);
  if (observedFootprintBytes > hardware.memoryBytes) {
    fail(`peak footprint ${observedFootprintBytes} exceeds the whole capture host's memory`);
  }
  const floor = Math.floor(wiredLimitBytes * (1 - METAL_REFUSAL_TOLERANCE));
  if (observedFootprintBytes < floor) {
    fail(
      `peak footprint ${observedFootprintBytes} is more than ${METAL_REFUSAL_TOLERANCE * 100}% under ` +
        `the ${wiredLimitBytes}-byte wired limit (floor ${floor}); this refusal was not taken at the ` +
        "wired limit, so it bounds nothing",
    );
  }
  return {
    observedFootprintBytes,
    ceilingBytes: observedFootprintBytes,
    reason: `metal_submissions_ignored:observed_${observedFootprintBytes}:wired_limit_${wiredLimitBytes}`,
  };
}

/**
 * Turn ONE footprint hard stop into retained evidence (sc-22738, epic 22723 E4/E5).
 *
 * Before this arm existed a hard stop stamped NOTHING. The capture process group was killed, the
 * runner logged `capture_failed`, and the single fact the run had established — that this cell's
 * peak is at least the footprint the guard saw — was thrown away, leaving production admitting the
 * request it had just had to kill. The bundle this writes goes through the same `check` → `ingest`
 * → extract → stamp → matrix path a completed capture does, so a bound is stamped, packaged and
 * committed by the machinery that already exists rather than by a second one.
 *
 * WHAT THIS ARM DOES NOT DO: it does not run the provider's render. It probes the adapter for the
 * host's hardware — the same `action: "probe"` a capture takes first — reads the guard's event log,
 * and binds the artifact the runner had set in the environment. There is no fragment to trust,
 * because there is no completed run; every field is either the plan's, the repositories', the
 * probe's, the runner's artifact binding, or the guard's.
 */
export async function recordExceededBound({
  plan, anchorKey, providerCommand, sceneWorksRepo, inferenceRepo, watchdogEventFile, artifact,
  providerStderrFile = null, wiredLimitBytes = null,
  closureDigestFor = null, executeProvider = execute, now = () => new Date(),
}) {
  if (!Array.isArray(providerCommand) || !providerCommand.length) {
    fail("provider command must be a JSON argv array");
  }
  const planned = planAnchor(plan, anchorKey);
  object(artifact, "artifact");
  for (const field of ["repository", "resolvedRevision", "variant"]) {
    text(artifact[field], `artifact.${field}`);
  }
  const eventBody = await readFile(watchdogEventFile, "utf8");
  // TWO admissible sources, in this order. The guard's own hard stop is the authoritative one: it
  // states both figures itself. A process-scoped Metal refusal is the alternative — the guard never
  // fired, so the run's only witnesses are the sampler's stream and the adapter's stderr — and it is
  // consulted ONLY when there is no hard stop to read.
  const stop = parseWatchdogHardStop(eventBody);
  const providerStderr = providerStderrFile === null ? null : await readFile(providerStderrFile, "utf8");
  if (!stop && providerStderr === null) {
    fail(
      `${watchdogEventFile} records no watchdog hard stop, and no --provider-stderr was given to ` +
        "read a process-scoped refusal out of",
    );
  }
  const repositories = await probeRepositoryState({ sceneWorksRepo, inferenceRepo });
  const probeOutput = await executeProvider(
    providerCommand[0],
    providerCommand.slice(1),
    canonicalJson({ action: "probe", repositories }),
  );
  const probe = JSON.parse(probeOutput);
  const after = await probeRepositoryState({ sceneWorksRepo, inferenceRepo });
  if (!equal(repositories, after)) fail("repository HEAD or dirty state changed during the probe");
  const lane = `${planned.backend}:${planned.target.provider}`;
  const resolveDigest = closureDigestFor ?? laneClosureDigestFor({ sceneWorksRepo, inferenceRepo });
  const digestForLane = planned.evidenceScope === "authoritative"
    ? await resolveDigest(lane, repositories.inference.revision)
    : undefined;
  const measured = stop ?? metalRefusalBound({
    eventBody, providerStderr, wiredLimitBytes, hardware: probe.hardware,
  });
  const bound = {
    logicalCaseId: planned.logicalCaseId,
    backend: planned.backend,
    // The plan's declared shape, not a provider attestation: the run was killed before the adapter
    // could attest anything, and the load shape is what the capture ASKED for. It is stated rather
    // than omitted because the bound is keyed on it — a deferred-materialization run reaches a
    // different footprint than an eager one, and neither may borrow the other's inequality.
    loadShape: planned.loadShape,
    repositories: digestForLane
      ? { ...repositories, inference: { ...repositories.inference, closureDigest: digestForLane } }
      : repositories,
    hardware: probe.hardware,
    artifact,
    target: planned.target,
    // Preserve the declared conditioning cardinality, including when the capture stops early.
    // Older plans omit it; new reference probes must not produce reference-free bounds.
    referenceCount: planned.target.referenceCount ?? 0,
    observedFootprintBytes: measured.observedFootprintBytes,
    ceilingBytes: measured.ceilingBytes,
    reason: measured.reason,
    eventFileSha256: createHash("sha256").update(eventBody).digest("hex"),
    // The refusal's own witness, hashed for the same reason the event log is: a bound whose stated
    // cause cannot be re-read is a claim standing on nothing.
    ...(stop || providerStderr === null
      ? {}
      : { providerStderrSha256: createHash("sha256").update(providerStderr).digest("hex") }),
    calibrationFingerprint: planned.calibrationFingerprint,
    capturedAt: now().toISOString(),
    harnessVersion: HARNESS_VERSION,
  };
  const bundle = {
    schemaVersion: SCHEMA_VERSION,
    harnessVersion: HARNESS_VERSION,
    records: [],
    exceededBounds: [{ id: exceededBoundId(bound), ...bound }],
  };
  return validateBundle(bundle);
}

/**
 * The capture primitive: one planned case in, one single-record bundle out.
 *
 * `captureAnchor` is the only production caller and derives its `planned` from the anchor plan. This
 * arm is separate for ONE reason: `scripts/run-ltx-safety-canary.mjs` drives a frozen SC-18946
 * campaign row — retained historical data in the pre-collapse grid shape, pinned by logical case id
 * in the runner and the adapter alike — through the same request/record assembly. It is not a way to
 * express a measurement the anchor plan cannot.
 */
export async function capturePlannedCase({
  planned, providerCommand, sceneWorksRepo, inferenceRepo,
  onProviderInvocation, rawLogDir = null, sourcePathPrefix = null, ltx25SnapshotRoot = null,
  ltx25TierSnapshotRoot = null,
  // sc-17774: injectable so this runner's own tests can drive synthetic repositories, which have no
  // inference crate layout to derive a real closure from. Production always uses the default.
  closureDigestFor = null,
  // SC-20191 keeps the canonical request/record assembly here while allowing the one contained
  // campaign entry to transport the provider request through its sealed watchdog wrapper.
  executeProvider = execute,
}) {
  if (!Array.isArray(providerCommand) || !providerCommand.length) fail("provider command must be a JSON argv array");
  if (Boolean(rawLogDir) !== Boolean(sourcePathPrefix)) {
    fail("--raw-log-dir and --source-path-prefix must be supplied together");
  }
  if (sourcePathPrefix) {
    const parts = sourcePathPrefix.split("/");
    if (!/^docs\/calibration\/[A-Za-z0-9._/-]+$/.test(sourcePathPrefix)
        || path.posix.normalize(sourcePathPrefix) !== sourcePathPrefix
        || parts.some((part) => !part || part === "." || part === "..")) {
      fail("source path prefix must be a normalized path under docs/calibration");
    }
  }
  if (rawLogDir) {
    await mkdir(rawLogDir, { recursive: true });
    rawLogDir = await realpath(rawLogDir);
    for (const [name, repo] of [["SceneWorks", sceneWorksRepo], ["inference", inferenceRepo]]) {
      const relative = path.relative(await realpath(repo), rawLogDir);
      if (!relative.startsWith("..") && !path.isAbsolute(relative)) {
        fail(`raw log directory must be outside the ${name} checkout so capture provenance cannot dirty it`);
      }
    }
  }
  object(planned, "planned case");
  // sc-17774: stamp the provider's compile-closure digest AT CAPTURE TIME. The runner already has a
  // live inference checkout, so the captured half of the currency comparison is derived here rather
  // than backfilled later. The LANE decides which closure is measured, and a lane is
  // `<backend>:<provider>` — the key `config/inference-provider-closures.json` and
  // `evidenceSemantics` both use.
  const lane = `${planned.backend}:${planned.target.provider}`;
  const closureDigest =
    closureDigestFor ?? laneClosureDigestFor({ sceneWorksRepo, inferenceRepo });
  const probeRepositories = () => probeRepositoryState({ sceneWorksRepo, inferenceRepo });
  // The stability probe deliberately carries NO closure digest: the digest is a pure function of
  // (lane, inference revision), and the revision is compared here, so hashing it again would only
  // re-derive a value that cannot move while `revision` holds still.
  const repositories = await probeRepositories();
  const assertRepositoriesStable = async () => {
    const after = await probeRepositories();
    if (!equal(repositories, after)) fail("repository HEAD or dirty state changed during provider execution");
  };
  if (ltx25SnapshotRoot && planned.target.modelId !== "ltx_2_5") {
    fail("--ltx25-snapshot-root captures an ltx_2_5 anchor only");
  }
  if (planned.target.modelId === "ltx_2_5" && !ltx25SnapshotRoot) {
    fail("an ltx_2_5 anchor requires --ltx25-snapshot-root for artifact binding");
  }
  if (ltx25TierSnapshotRoot && !ltx25SnapshotRoot) {
    fail("--ltx25-tier-snapshot-root requires --ltx25-snapshot-root for the enhancer and refinement LoRA");
  }
  const ltx25Artifacts = ltx25SnapshotRoot
    ? await prepareLtx25CaptureArtifacts(ltx25SnapshotRoot, [planned], undefined, ltx25TierSnapshotRoot)
    : null;
  let probeOutput;
  try {
    probeOutput = await executeProvider(
      providerCommand[0],
      providerCommand.slice(1),
      canonicalJson({ action: "probe", repositories }),
      ltx25Artifacts ? { env: ltx25ProviderEnvironment(ltx25Artifacts) } : undefined,
    );
  } finally {
    if (ltx25Artifacts) await assertLtx25ArtifactsStable(ltx25Artifacts, [planned]);
  }
  const probe = JSON.parse(probeOutput);
  await assertRepositoriesStable();
  // Only an authoritative capture can ever be `current` — `evidenceSemantics` short-circuits
  // fixture and candidate scopes before the comparison is reached — so a non-authoritative anchor
  // derives nothing and needs neither an inference crate layout nor a declarations file. That is
  // what lets the schema-mutation suite drive this runner against a synthetic repo.
  const digestForLane = planned.evidenceScope === "authoritative"
    ? await closureDigest(lane, repositories.inference.revision)
    : undefined;
  const stampedRepositories = digestForLane
    ? { ...repositories, inference: { ...repositories.inference, closureDigest: digestForLane } }
    : repositories;
  const providerRequest = canonicalJson({
    action: "run",
    planned,
    repositories: stampedRepositories,
    repositoryPaths: { sceneWorks: sceneWorksRepo, inference: inferenceRepo },
    hardware: probe.hardware,
  });
  if (ltx25Artifacts) await assertLtx25ArtifactsStable(ltx25Artifacts, [planned]);
  onProviderInvocation?.({ action: "run", cases: [planned] });
  let providerOutput;
  try {
    providerOutput = await executeProvider(
      providerCommand[0],
      providerCommand.slice(1),
      providerRequest,
      {
        forwardStderr: true,
        ...(ltx25Artifacts ? { env: ltx25ProviderEnvironment(ltx25Artifacts, planned) } : {}),
      },
    );
  } finally {
    if (ltx25Artifacts) await assertLtx25ArtifactsStable(ltx25Artifacts, [planned]);
  }
  await assertRepositoriesStable();
  const fragment = JSON.parse(providerOutput);
  const sourceCapture = fragment.sourceCapture;
  delete fragment.sourceCapture;
  if (rawLogDir && !sourceCapture) {
    fail(`${planned.logicalCaseId}: configured raw-log provenance requires provider sourceCapture`);
  }
  if (!fragment.strategy || typeof fragment.strategy !== "object" || Array.isArray(fragment.strategy)) {
    fail(`${planned.logicalCaseId}: provider fragment.strategy must attest the executed strategy`);
  }
  validateEngagedRungs(fragment.strategy, `${planned.logicalCaseId}.provider strategy`);
  if (!equal(fragment.strategy, planned.strategy)) {
    fail(`${planned.logicalCaseId}: adapter measured strategy does not match the anchor composition`);
  }
  // The materialization shape is a RECEIPT field: the adapter attests what its run actually loaded
  // under, and the plan only declares what that anchor is expected to select. Taking
  // `planned.loadShape` here would stamp the record with the plan's claim and make the field
  // unfalsifiable. Cross-check instead, and fail closed on divergence.
  if (!LOAD_SHAPES.includes(fragment.loadShape)) {
    fail(`${planned.logicalCaseId}: provider fragment must attest a loadShape (${LOAD_SHAPES.join("|")})`);
  }
  if (fragment.loadShape !== planned.loadShape) {
    fail(
      `${planned.logicalCaseId}: adapter measured loadShape ${fragment.loadShape} but the plan ` +
        `declared ${planned.loadShape}`,
    );
  }
  const record = {
    ...fragment,
    logicalCaseId: planned.logicalCaseId,
    evidenceScope: planned.evidenceScope,
    backend: planned.backend,
    loadShape: fragment.loadShape,
    repositories: stampedRepositories,
    hardware: probe.hardware,
    target: planned.target,
    strategy: fragment.strategy,
    ...(planned.sourceProvenance ? { sourceProvenance: planned.sourceProvenance } : {}),
    calibrationFingerprint: planned.calibrationFingerprint,
    fixture: planned.fixture,
    harnessVersion: HARNESS_VERSION,
  };
  const sourceSessions = [];
  if (sourceCapture) {
    if (!rawLogDir || !sourcePathPrefix) {
      fail(`${planned.logicalCaseId}: provider returned sourceCapture without configured raw-log provenance`);
    }
    object(sourceCapture, `${planned.logicalCaseId}.sourceCapture`);
    if (sourceCapture.kind !== "physical_mlx") {
      fail(`${planned.logicalCaseId}: unsupported source capture kind ${JSON.stringify(sourceCapture.kind)}`);
    }
    if (!Array.isArray(sourceCapture.inputs) || sourceCapture.inputs.length === 0) {
      fail(`${planned.logicalCaseId}: physical MLX source capture requires exact inputs`);
    }
    if (ltx25Artifacts && !equal(
      sourceCapture.inputs,
      ltx25ExpectedSourceInputs(ltx25Artifacts, planned),
    )) {
      fail(`${planned.logicalCaseId}: LTX-2.5 source inputs do not match the sealed artifact inventories`);
    }
    validateExactOutputReceipts(
      sourceCapture.outputs,
      physicalMlxExpectedRoles(sourceCapture.outputs, false),
      `${planned.logicalCaseId}.sourceCapture.outputs`,
    );
    if (!Array.isArray(sourceCapture.claims) || sourceCapture.claims.length === 0) {
      fail(`${planned.logicalCaseId}: physical MLX source capture requires explicit claims`);
    }
    const baseInput = sourceCapture.inputs.find((input) => input?.role === "base");
    if (!baseInput || baseInput.repository !== fragment.artifact?.repository
        || baseInput.resolvedRevision !== fragment.artifact?.resolvedRevision
        || baseInput.variant !== fragment.artifact?.variant) {
      fail(`${planned.logicalCaseId}: physical MLX source input must match the measured artifact exactly`);
    }
    if (record.artifact.inventorySha256 !== undefined
        && record.artifact.inventorySha256 !== baseInput.sha256) {
      fail(`${planned.logicalCaseId}: provider artifact inventory disagrees with sourceCapture`);
    }
    record.artifact.inventorySha256 = baseInput.sha256;
    const stdoutSha256 = createHash("sha256").update(providerOutput).digest("hex");
    const sessionId = physicalMlxSessionId({
      kind: sourceCapture.kind,
      logicalCaseId: planned.logicalCaseId,
      capturedAt: fragment.capturedAt,
      repositories: stampedRepositories,
      hardware: probe.hardware,
      stdoutSha256,
    });
    const sourcePath = `${sourcePathPrefix}/${sessionId}.log`;
    const receiptDir = path.join(rawLogDir, ...sourcePathPrefix.split("/"));
    await mkdir(receiptDir, { recursive: true });
    await writeImmutableReceipt(path.join(receiptDir, `${sessionId}.log`), providerOutput);
    const requestFileName = `${sessionId}.request.json`;
    await writeImmutableReceipt(path.join(receiptDir, requestFileName), providerRequest);
    const outputs = [{
      role: "request",
      path: `${sourcePathPrefix}/${requestFileName}`,
      sha256: createHash("sha256").update(providerRequest).digest("hex"),
      bytes: Buffer.byteLength(providerRequest),
    }];
    const avContents = new Map();
    for (const output of sourceCapture.outputs) {
      object(output, `${planned.logicalCaseId}.sourceCapture.outputs[]`);
      text(output.role, `${planned.logicalCaseId}.sourceCapture.outputs[].role`);
      text(output.path, `${planned.logicalCaseId}.sourceCapture.outputs[].path`);
      text(output.localPath, `${planned.logicalCaseId}.sourceCapture.outputs[].localPath`);
      const metadata = physicalMlxOutputMetadata(
        output,
        `${planned.logicalCaseId}.sourceCapture.outputs[${output.role}]`,
      );
      if (metadata.logicalCaseId !== planned.logicalCaseId
          || metadata.width !== planned.target.geometry.width
          || metadata.height !== planned.target.geometry.height
          || (metadata.frames !== undefined && metadata.frames !== planned.target.geometry.frames)) {
        fail(`${planned.logicalCaseId}: physical MLX provider output has the wrong logical case geometry`);
      }
      const outputRelative = path.posix.relative(sourcePathPrefix, output.path);
      if (!outputRelative || outputRelative.startsWith("../") || path.posix.isAbsolute(outputRelative)) {
        fail(`${planned.logicalCaseId}: physical MLX output path must stay under ${sourcePathPrefix}`);
      }
      if (!path.isAbsolute(output.localPath)) {
        fail(`${planned.logicalCaseId}: physical MLX local output path must be absolute`);
      }
      const physicalOutputPath = await realpath(output.localPath);
      const localRelative = path.relative(rawLogDir, physicalOutputPath);
      if (!localRelative || localRelative.startsWith(`..${path.sep}`) || path.isAbsolute(localRelative)) {
        fail(`${planned.logicalCaseId}: physical MLX local output must stay under the raw log directory`);
      }
      const bytes = await readFile(physicalOutputPath);
      const actualSha256 = createHash("sha256").update(bytes).digest("hex");
      if (actualSha256 !== output.sha256 || bytes.length !== output.bytes) {
        fail(`${planned.logicalCaseId}: physical MLX provider output differs from its provider attestation`);
      }
      if (output.role === "selected_av" || output.role === "reference_av") {
        const content = parsePhysicalMlxAvContent(
          bytes,
          `${planned.logicalCaseId}.sourceCapture.outputs[${output.role}]`,
        );
        const outputFps = record.diagnostics?.measurements?.find(
          (measurement) => measurement.name === "outputFps",
        )?.value;
        if (content.width !== planned.target.geometry.width
            || content.height !== planned.target.geometry.height
            || content.frames !== planned.target.geometry.frames
            || content.fps !== outputFps) {
          fail(`${planned.logicalCaseId}: canonical A/V header differs from measured geometry/FPS`);
        }
        avContents.set(output.role, content);
      }
      outputs.push({
        role: output.role,
        path: output.path,
        sha256: output.sha256,
        bytes: output.bytes,
      });
    }
    validatePhysicalMlxAvContentsAgainstRecord(record, avContents, planned.logicalCaseId);
    validateExactOutputReceipts(
      outputs,
      physicalMlxExpectedRoles(outputs, true),
      `${sessionId}.outputs`,
    );
    record.derivation = physicalMlxDerivation(sessionId);
    sourceSessions.push({
      id: sessionId,
      kind: sourceCapture.kind,
      command: JSON.stringify(providerCommand),
      sourcePath,
      capturedAt: fragment.capturedAt,
      repositories: stampedRepositories,
      hardware: probe.hardware,
      target: {
        tier: planned.target.tier,
        mode: planned.target.mode,
        overlay: planned.target.overlay,
        ...(planned.target.transformerVariant
          ? { transformerVariant: planned.target.transformerVariant }
          : {}),
        ...(planned.target.decoder ? { decoder: planned.target.decoder } : {}),
        rung: planned.strategy.rung,
      },
      stdoutSha256,
      inputs: sourceCapture.inputs,
      outputs,
      claims: sourceCapture.claims,
      result: "passed",
    });
  }
  if (record.status === "negative_complete") {
    fail(`${planned.logicalCaseId}: an anchor capture cannot return a negative result`);
  }
  record.id = recordId(record);
  validateRecord(record);
  const bundle = {
    schemaVersion: SCHEMA_VERSION,
    harnessVersion: HARNESS_VERSION,
    ...(sourceSessions.length ? { sourceSessions } : {}),
    records: [record],
  };
  validateBundle(bundle);
  return bundle;
}

async function readJson(file) {
  return JSON.parse(await readFile(path.resolve(ROOT, file), "utf8"));
}
async function liveInferenceClosureDigests() {
  const declarations = await readJson("config/inference-provider-closures.json");
  return Object.fromEntries(
    Object.entries(declarations.providers ?? {}).map(([provider, declaration]) => [
      provider,
      declaration.digest,
    ]),
  );
}
export async function atomicWrite(file, value) {
  const destination = path.resolve(ROOT, file);
  const temporary = `${destination}.tmp-${process.pid}`;
  await writeFile(temporary, canonicalJson(value));
  await rename(temporary, destination);
}

async function main() {
  const [command, ...args] = process.argv.slice(2);
  const value = (flag) => {
    const indexes = args.flatMap((arg, index) => arg === flag ? [index] : []);
    if (indexes.length > 1) fail(`${flag} may be supplied only once`);
    if (indexes.length === 0) return undefined;
    const selected = args[indexes[0] + 1];
    if (!selected || selected.startsWith("--")) fail(`${flag} requires one value`);
    return selected;
  };
  // Every writing arm destinations through `atomicWrite`, which resolves its argument against ROOT
  // — so an omitted `--output` used to surface as a raw `TypeError` from `path.resolve` rather than
  // as the usage error it is.
  const outputPath = () => value("--output") ?? fail("--output is required");
  if (command === "check") {
    const closureDigests = await liveInferenceClosureDigests();
    return void await validateSourceSessionFiles(
      await readJson(value("--input")),
      value("--source-root") ? path.resolve(value("--source-root")) : null,
      closureDigests,
      // A raw capture directory must still hold every render it attested (sc-22738).
      { requireRenderedOutputs: Boolean(value("--source-root")) },
    );
  }
  if (command === "plan") {
    // Print the anchor obligation. There is nothing to expand: the plan IS the case list.
    const plan = validatePlan(await readJson(value("--plan") ?? ANCHOR_PLAN_PATH));
    return void await atomicWrite(outputPath(), {
      harnessVersion: HARNESS_VERSION,
      anchors: planAnchors(plan),
    });
  }
  if (command === "ingest") {
    const closureDigests = await liveInferenceClosureDigests();
    return void await atomicWrite(outputPath(), await validateSourceSessionFiles(
      await readJson(value("--input")),
      value("--source-root") ? path.resolve(value("--source-root")) : null,
      closureDigests,
      { requireRenderedOutputs: Boolean(value("--source-root")) },
    ));
  }
  if (command === "capture") {
    // Under the catalog's guard (sc-26246) this root may exit only after the guard has committed a
    // final sample — on failure too, so a refusal still exits with its own status. Without a guard
    // socket in the environment the completion client is a no-op.
    const output = path.resolve(ROOT, outputPath());
    const completion = await connectWatchdogCompletion();
    try {
      let failure = null;
      try {
        // Resource/plan refusals must take the same completion-handshake failure path. The
        // entry helper refuses fresh acquisition inside an existing physical watchdog; real
        // catalog captures inherit the lease acquired outside that watchdog.
        const executionPlan = await readJson(value("--plan") ?? ANCHOR_PLAN_PATH);
        const executionCase = planAnchor(executionPlan, value("--anchor"));
        if (executionCase.backend === "mlx" && await enterMacMetalExecution(1800)) return process.exitCode;
        await atomicWrite(output, await captureAnchor({
          plan: executionPlan,
          anchorKey: value("--anchor"),
          providerCommand: JSON.parse(value("--provider-command")),
          sceneWorksRepo: path.resolve(value("--sceneworks-repo")),
          inferenceRepo: path.resolve(value("--inference-repo")),
          rawLogDir: value("--raw-log-dir") ? path.resolve(value("--raw-log-dir")) : null,
          sourcePathPrefix: value("--source-path-prefix"),
          ltx25SnapshotRoot: value("--ltx25-snapshot-root") ?? null,
          ltx25TierSnapshotRoot: value("--ltx25-tier-snapshot-root") ?? null,
        }));
      } catch (error) {
        failure = error;
      }
      // The completion evidence is THIS capture's output alone, in a private directory: the shared
      // captures directory grows with the walk and may hold files this run never wrote.
      await mkdir(path.dirname(output), { recursive: true });
      const evidence = await mkdtemp(path.join(path.dirname(output), `.${path.basename(output)}.completion-`));
      try {
        if (!failure) await link(output, path.join(evidence, path.basename(output)));
        await completion.complete(evidence);
      } catch (completionError) {
        // The capture's own failure is what the runner classifies; never let this one replace it.
        if (!failure) throw completionError;
        failure.message += `; watchdog completion also failed: ${completionError.message}`;
      } finally {
        await rm(evidence, { recursive: true, force: true });
      }
      if (failure) throw failure;
      return;
    } finally {
      completion.close();
    }
  }
  if (command === "record-exceeded") {
    return void await atomicWrite(outputPath(), await recordExceededBound({
      plan: await readJson(value("--plan") ?? ANCHOR_PLAN_PATH),
      anchorKey: value("--anchor"),
      providerCommand: JSON.parse(value("--provider-command")),
      sceneWorksRepo: path.resolve(value("--sceneworks-repo")),
      inferenceRepo: path.resolve(value("--inference-repo")),
      watchdogEventFile: path.resolve(value("--watchdog-events") ?? fail("--watchdog-events is required")),
      artifact: JSON.parse(value("--artifact") ?? fail("--artifact is required")),
      // Both optional and both only consulted when the guard's log carries no hard stop: the
      // process-scoped Metal refusal arm (sc-22738).
      providerStderrFile: value("--provider-stderr") ? path.resolve(value("--provider-stderr")) : null,
      wiredLimitBytes: value("--wired-limit-bytes") ? Number(value("--wired-limit-bytes")) : null,
    }));
  }
  fail("usage: capture|record-exceeded|check|ingest|plan (see docs/memory-calibration-harness.md)");
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
