#!/usr/bin/env node
import { fileSha256 as hashFile } from "./lib/file-sha256.mjs";
// sc-26691: explicit, source-bound terminal execution. No ordinary CI/model execution.
import assert from 'node:assert/strict';
import { campaignProfileArgs } from './lib/h3-campaign-build-profile.mjs';
import { stripVerbatim } from './lib/windows-verbatim-path.mjs';
import { isServicePort } from './lib/h3-owned-processes.mjs';
import { assertExpectedRunner, assertWritePathOffWeights } from './h3-finetune-terminal-stage.mjs';
import { createHash } from 'node:crypto';
import { createWriteStream } from 'node:fs';
import { mkdir, readFile, realpath, rename, stat, writeFile, copyFile } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { promisify } from 'node:util';
import { execFile } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {assertRecordedAssertion} from './h3-finetune-terminal-api.mjs';
import { deterministicAnchorRejection } from './lib/h3-peer-lane.mjs';
import { operationalCases, operationalCaseById, BROAD_MATRIX_CASES, OPERATIONAL_CASE_DEFS, validateMatrixDecision, buildCatalogCoverage, catalogCoverageCounts, summarizeUniqueExecutions, chooseMatrixBackend, MATRIX_CONDITIONING_FIELDS, assertDeclaredBackendSteps, validateNativeWitnessMarkers, CONDITIONING_WITNESS_SELECTOR, ADAPTER_WITNESS_SELECTOR } from './h3-finetune-terminal-reduced.mjs';
export function plannedCases(p) {return p.inventory==='reduced-v1'?operationalCases(p.backend):requiredCases();}
export function executionCases(p) {
  if(p.matrixDecision){validateMatrixDecision(p.matrixDecision);if(p.matrixDecision.status==='selected'){assert.ok(p.matrixAnchors,'measured inline anchors required before asymmetry');assert.deepEqual(p.matrixDecision,chooseMatrixBackend({anchors:p.matrixAnchors}),'matrix choice must derive from measured anchors');}}
  return p.cases.filter(c=>!(p.inventory==='reduced-v1'&&p.matrixDecision?.status==='selected'&&c.backend===p.matrixDecision.displacedBackend&&BROAD_MATRIX_CASES.includes(c.slug)));
}
export const isSourceCancelCase = c => c.kind==='source-cancel'||c.id.endsWith('.generation-source-prep-cancel');
const exec = promisify(execFile);
export const SOURCE = { repo: 'WarmBloodAban/Minimax-h3_Singularity', revision: 'a56850c870825d6a8ae501a595c4dbbbc77bbc7e' };
export const ARTIFACTS = [
  'Minimax-h3_Singularity_ref2va_v2_int8.safetensors',
  'Minimax-h3_Singularity_ref2va_v1.3_int8.safetensors',
  'Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors',
  'Minimax-h3_Singularity_ref2va_v1.3_Pruned_w4a8.safetensors',
];
// Mechanism coverage, not a claim that every checkpoint supports every operation.
export const SURFACE = {
  numeric: ['tensor-mapping', 'convrot', 'pruned-interpolation', 'w4a8'],
  capability: ['text', 'image', 'first-last-frame', 'last-frame-only', 'video', 'ordered-multimodal', 'audio-reference', 'hybrid', 'turbo', 'lora', 'lokr'],
  generalization: ['renamed', 'independent-finetune', 'native-single', 'sharded-diffusers', 'dense-f16', 'dense-bf16', 'dense-f32', 'existing-families', 'ltx-add-select-generate', 'compatible-base'],
  lifecycle: ['managed-linked-equivalence', 'restart-replay', 'source-drift', 'interruption-retry', 'removal', 'cancel', 'generation-source-prep-cancel', 'relink-rescan', 'leases', 'duplicate', 'bounded-loading', 'cold-warm-staged', 'provenance-license'],
};
export function requiredCases() {
  return ['mlx', 'cuda'].flatMap(backend => [
    ...ARTIFACTS.map((artifact, i) => ({ id: `${backend}.artifact.${i}`, backend, group: 'artifact', artifact })),
    ...Object.entries(SURFACE).flatMap(([group, checks]) => checks.map(check => ({ id: `${backend}.${group}.${check}`, backend, group }))),
  ]);
}
const absolutePath = v => typeof v === 'string' && (path.posix.isAbsolute(v) || path.win32.isAbsolute(v));
const sha40 = v => assert.match(v ?? '', /^[a-f0-9]{40}$/);
const sha64 = v => assert.match(v ?? '', /^[a-f0-9]{64}$/);
const typedSha256 = (v, field) => assert.match(v ?? '', /^sha256:[a-f0-9]{64}$/, `${field} must be a typed sha256:<64 hex> commitment`);
const positive = v => assert.ok(Number.isFinite(v) && v > 0, 'positive measured value required');
const json = async p => JSON.parse(await readFile(p, 'utf8'));
// Final delivery links arrive after hardware execution; they are not execution inputs.
const digest = ({ delivery: _delivery, matrixDecision:_decision, matrixAnchors:_anchors, proofIndex:_retainedProofs, ...inputs }) => createHash('sha256').update(JSON.stringify(inputs)).digest('hex');
export const executionPlanDigest = digest;
export { hashFile };
async function save(p, value) {
  await writeFile(`${p}.tmp`, JSON.stringify(value, null, 2) + '\n', { flag: 'w' });
  await rename(`${p}.tmp`, p);
}
export function validatePlan(p) {
  assert.equal(p.version, 1);
  sha40(p.sceneworks); sha40(p.inference);
  assert.deepEqual(p.source, SOURCE);
  assert.ok(absolutePath(p.output), 'external absolute output required');
  assert.ok(p.responsibleTask === 'sc-26691');
  assert.ok(typeof p.nextAuthorizedAction === 'string' && p.nextAuthorizedAction.length > 10);
  assert.equal(p.cases.length, plannedCases(p).length, 'complete declared operational inventory required');
  assert.equal(new Set(p.cases.map(c => c.id)).size, p.cases.length);
  for (const expected of plannedCases(p)) {
    const c = p.cases.find(c => c.id === expected.id);
    for (const [k, v] of Object.entries(expected)) assert.deepEqual(c?.[k], v, `missing/mismatched ${expected.id}.${k}`);
    if(p.inventory==='reduced-v1'&&c.group==='artifact')assert.equal(c.artifact,ARTIFACTS[c.index-1],'frozen source cannot be relabeled');
    // sc-26691 (2026-10-30): every bound sampling requests its case's declared per-backend steps.
    if(p.inventory==='reduced-v1')for(const e of c.declaredSourceBindings??[])if(e.family!=='ltx')assertDeclaredBackendSteps(c,e.sampling);
    assert.ok(Number.isInteger(c.timeoutSeconds) && c.timeoutSeconds > 0 && c.timeoutSeconds <= 7200);
    assert.ok(Array.isArray(c.command) && c.command.length > 0 && c.command.every(s => typeof s === 'string'));
    assert.ok(Array.isArray(c.inputs) && c.inputs.length > 0);
    for (const input of c.inputs) { sha64(input.sha256); assert.ok(absolutePath(input.path)); }
    assert.ok(typeof c.evidence === 'string' && c.evidence.length > 0);
    positive(c.loadHostBudgetBytes); positive(c.loadDeviceBudgetBytes);
    if (c.runtime?.scenario) {
      assert.ok(absolutePath(c.runtime.scenario) && c.inputs.some(i => i.path === c.runtime.scenario && i.role === 'scenario'), 'actual bound API scenario required');
      assert.ok(isServicePort(c.runtime.port) && typeof c.runtime.gpuId === 'string', 'owned service port (0 = OS-assigned per epoch) and device configuration required');
    }
    if(c.kind==='actual-artifact-probe'){assert.ok(c.actualArtifactProbe && c.inputs.some(i=>i.role==='checkpoint') && (p.preparationState==='awaiting-inline-assets'||c.inputs.some(i=>i.role==='staging-receipt')),'actual payload probe and full staging authority required');}
    else if (c.group === 'numeric' && c.numericProof?.kind === 'native-pinned-fixture') {
      sha40(c.referenceRevision);
      assert.ok(c.numericProof.tests?.length && c.inputs.some(i => i.role === 'numeric-fixture') && c.inputs.some(i => i.role === 'reference'), 'actual native comparisons and pinned fixture/reference inputs required');
    } else if (c.group === 'numeric') {
      sha40(c.referenceRevision); compareNumeric([0], [0], c.tolerance);
      assert.ok(Array.isArray(c.referenceCommand) && c.referenceCommand.length > 0 && c.referenceCommand.every(s => typeof s === 'string'));
      assert.ok(typeof c.referenceOutput === 'string' && c.referenceOutput.length > 0);
    }
    if (c.group === 'capability') { positive(c.minimumControlDelta); assert.ok(['video', 'audio'].includes(c.controlStream)); }
  }
  return p;
}
export function authorized(p, c) {
  assert.notEqual(p.proof_kind,'unit_fake','unit_fake is not campaign authorization');
  assert.equal(process.env.GITHUB_ACTIONS, 'true', 'real services/native commands are explicit Actions-only');
  assert.equal(process.env.H3_TERMINAL_AUTHORIZED_PAIR, `${p.sceneworks}:${p.inference}`);
  if (c.backend === 'mlx') assertExpectedRunner({ backend: 'mlx' });
  else assert.equal(process.platform,'win32');
}
export async function sourcePair(p, root, inferenceRoot) {
  for (const [dir, revision] of [[root, p.sceneworks], [inferenceRoot, p.inference]]) {
    assert.equal((await exec('git', ['rev-parse', 'HEAD'], { cwd: dir })).stdout.trim(), revision, 'source revision drift');
    assert.equal((await exec('git', ['status', '--porcelain'], { cwd: dir })).stdout.trim(), '', 'source must stay clean');
  }
  const cargo = await readFile(path.join(root, 'crates/sceneworks-worker/Cargo.toml'), 'utf8');
  assert.ok(cargo.includes(`rev = "${p.inference}"`), 'permanent paired inference pin required');
  await exec('git', ['merge-base', '--is-ancestor', p.inference, 'origin/main'], { cwd: inferenceRoot });
  const out = await realpath(p.output);
  for (const dir of [root, inferenceRoot]) {
    const rel = path.relative(await realpath(dir), out);
    assert.ok(rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel), 'outputs must be outside source trees');
  }
}
export async function verifiedStagingRoot(p) {
  if(!p.assetStaging)return null;
  const spec=p.assetStaging;sha64(spec.receipt.sha256);assert.ok(absolutePath(spec.root)&&absolutePath(spec.receipt.path));
  const root=await realpath(spec.root);assert.equal(path.basename(path.dirname(root)),'sc26691-private','only the private run staging root is admitted');
  assert.match(path.basename(root),/^\d+-\d+$/,'per-run staging root required');
  assert.equal(await realpath(spec.receipt.path),path.join(root,'h3-stage-receipt.json'));
  assert.equal(await hashFile(spec.receipt.path),spec.receipt.sha256,'full staging receipt changed');
  const receipt=await json(spec.receipt.path);assert.equal(receipt.kind,'h3-finetune-stage-receipt');assert.equal(receipt.proof_kind,'frozen_stage_content');assert.equal(receipt.status,'completed');assert.equal(receipt.producer.codeSha,p.sceneworks);assert.equal(await realpath(receipt.settings.privateRoot),root);
  const marker=await json(path.join(root,'sc26691-owner.json'));assert.equal(marker.codeSha,p.sceneworks);assert.equal(marker.runId,receipt.producer.runId);assert.equal(marker.runAttempt,receipt.producer.runAttempt);assert.equal(await realpath(marker.root),root);
  for(const file of receipt.files){assert.equal(file.status,'completed');assert.equal(file.observedSha256,file.expectedSha256);assert.equal(file.actualBytes,file.expectedBytes);assert.ok(file.explicitAcknowledgment,'explicit per-asset legal authority required');const relative=path.relative(root,await realpath(file.finalPath));assert.ok(relative&&!relative.startsWith('..')&&!path.isAbsolute(relative));}
  return root;
}
export async function allowedInputRoots(p,root,inferenceRoot){return [p.output,root,inferenceRoot,...(p.nativeEvidence?.root?[p.nativeEvidence.root]:[]),...(p.assetStaging?[await verifiedStagingRoot(p)]:[])];}
export async function verifyInputs(c, allowedRoots) {
  const roots = allowedRoots ? await Promise.all(allowedRoots.map(async root => ({ logical: path.resolve(root), actual: await realpath(root) }))) : undefined;
  const below = (root, file) => { const rel = path.relative(root, file); return rel && !rel.startsWith('..') && !path.isAbsolute(rel); };
  for (const input of c.inputs) {
    if (roots) { const candidate = path.resolve(input.path); assert.ok(roots.some(r => below(r.logical, candidate) || below(r.actual, candidate)), 'input outside task staging or paired source roots'); const actual = await realpath(candidate); assert.ok(roots.some(r => below(r.actual, actual)), 'input symlink escapes task/source roots'); }
    assert.equal(await hashFile(input.path), input.sha256, `content changed: ${input.path}`);
  }
}
export async function verifyCaseInputs(p,c,roots) {
  if(c.kind!=='actual-artifact-probe')return verifyInputs(c,roots);
  const parent=c.inputs.find(i=>i.role==='staging-receipt');assert.ok(parent,'actual probe needs the completed full staging receipt');
  await verifyInputs({...c,inputs:c.inputs.filter(i=>i.role!=='checkpoint')},roots);
  const receipt=await json(parent.path),root=await verifiedStagingRoot({...p,assetStaging:{root:receipt.settings.privateRoot,receipt:parent}});
  for(const input of c.inputs.filter(i=>i.role==='checkpoint')){const actual=await realpath(input.path),relative=path.relative(root,actual);assert.ok(relative&&!relative.startsWith('..')&&!path.isAbsolute(relative));const file=receipt.files.find(f=>path.resolve(f.finalPath)===path.resolve(input.path)&&f.observedSha256===input.sha256);assert.ok(file,'checkpoint is not an actually full-hash-verified staged artifact');assert.equal((await stat(actual)).size,file.actualBytes);}
  // No second whole-file read: the native/CPU probes bind only the selected raw ranges and trust
  // the full-file digest already established by the stager. Both trust boundaries are recorded.
}
export function verifyFrozenArtifact(c, catalog) {
  assert.equal(catalog.sha, SOURCE.revision, 'wrong frozen HF revision');
  const file = catalog.siblings?.find(s => s.rfilename === c.artifact);
  sha64(file?.lfs?.sha256);
  const input = c.inputs.find(i => i.role === 'checkpoint' && i.artifact === c.artifact);
  assert.equal(input?.sha256, file.lfs.sha256, 'checkpoint is not the frozen source artifact');
  return file;
}
async function fetchFrozenCatalog(c) {
  const url = `https://huggingface.co/api/models/${SOURCE.repo}/revision/${SOURCE.revision}?blobs=true`;
  const r = await fetch(url, { signal: AbortSignal.timeout(30000) });
  assert.ok(r.ok, `frozen source metadata HTTP ${r.status}; no substitution permitted`);
  const catalog = await r.json(); verifyFrozenArtifact(c, catalog); return catalog;
}
export function compareNumeric(candidate, reference, tolerance) {
  assert.ok(Array.isArray(candidate) && candidate.length > 0 && candidate.length === reference.length);
  assert.ok(Number.isFinite(tolerance.atol) && tolerance.atol >= 0 && Number.isFinite(tolerance.rtol) && tolerance.rtol >= 0);
  let maxAbs = 0;
  candidate.forEach((v, i) => {
    const r = reference[i];
    assert.ok(Number.isFinite(v) && Number.isFinite(r));
    maxAbs = Math.max(maxAbs, Math.abs(v - r));
    assert.ok(Math.abs(v - r) <= tolerance.atol + tolerance.rtol * Math.abs(r), `numeric mismatch at ${i}`);
  });
  return { elements: candidate.length, maxAbs };
}
export function executedTests(log) {
  const matches = [...log.matchAll(/test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;/g)];
  assert.ok(matches.length > 0, 'missing actual test execution');
  let passed = 0;
  for (const m of matches) { assert.equal(+m[2], 0); assert.equal(+m[3], 0, 'ignored tests are not evidence'); passed += +m[1]; }
  assert.ok(passed > 0, 'zero executed tests');
  return passed;
}
// ffprobe metadata is not decoding. Decode both streams completely; corrupt/missing AV fails.
export async function decodeAV(file, command = exec) {
  positive((await stat(file)).size);
  const { stdout } = await command('ffprobe', ['-v', 'error', '-count_frames', '-show_streams', '-of', 'json', file]);
  const streams = JSON.parse(stdout).streams;
  for (const type of ['video', 'audio']) {
    const stream = streams.find(s => s.codec_type === type);
    assert.ok(stream, `missing decoded ${type}`);
    positive(Number(stream.nb_read_frames)); positive(Number(stream.duration));
  }
  await command('ffmpeg', ['-v', 'error', '-xerror', '-i', file, '-map', '0:v:0', '-map', '0:a:0', '-f', 'null', '-'], { timeout: 300000, maxBuffer: 1048576 });
  return { sha256: await hashFile(file), streams, video: streams.find(s => s.codec_type === 'video'), audio: streams.find(s => s.codec_type === 'audio') };
}
// ---------------------------------------------------------------------------
// Request-bound AV acceptance (terminal review finding 14).
//
// `decodeAV` proves the file decodes; it does NOT prove the file is the media
// the request asked for. A complete 4-frame clip decodes and is "positive", so
// every length/geometry trap below used to pass. These are ports of the SAME
// resolved ladders the engine is handed, not a second implementation:
//
//   * temporal lattice and raw frame count:
//     crates/sceneworks-core/src/video_request.rs
//       `raw_frame_count` (427-438) rounds `duration * fps`,
//       `video_frame_count` (486-496) selects the family arm,
//       `MINIMAX_H3_LEGAL_FRAME_COUNTS` (523-525) = 124..481 step 17,
//       `MINIMAX_H3_FPS` (529) = 24,
//       `minimax_h3_frame_count` (556-563) aligns UP to the next rung,
//       `ltx_frame_count` (573-587) nearest 8k+1 (min 9),
//       `wan_frame_count` (593-596) floor 4k+1 (min 5),
//       `mochi_frame_count` (610-620) nearest 6k+1 (min 7).
//   * spatial grid: `dimension_multiple_of` (1721-1730) defaults to 32;
//     `config/manifests/builtin.models.jsonc` declares 32 for MiniMax-H3
//     (the SIZE_MULTIPLE the VAE/DiT enforce) and 64 for LTX-2.3/2.5.
//   * audio coverage: MiniMax-H3 is 32 kHz stereo and the engine fits the
//     waveform to the picture at `round(frames / fps * 32000)` samples per
//     channel (inference `mlx-gen-minimax-h3/src/audio_config.rs:48`,
//     `AUDIO_SAMPLE_RATE = 32_000`; SceneWorks
//     `crates/sceneworks-worker/src/video_jobs/tests.rs:15144-15166`).
//   * mux rule: `audio_mux_args` (video_jobs/mod.rs:1691-1767) encodes AAC and
//     bounds the file at `frames / fps` with `-t`, so decoded audio may differ
//     from the picture only by the codec's own frame/padding quantum — one AAC
//     frame (1024 samples) — not by an arbitrary slack.
// ---------------------------------------------------------------------------
export const MINIMAX_H3_LEGAL_FRAME_COUNTS = Object.freeze([124, 141, 158, 175, 192, 209, 226, 243, 260, 277, 294, 311, 328, 345, 362, 379, 396, 413, 430, 447, 464, 481]);
export const MINIMAX_H3_FPS = 24;
export const MINIMAX_H3_AUDIO_SAMPLE_RATE = 32_000;
export const MINIMAX_H3_AUDIO_CHANNELS = 2;
const DEFAULT_SPATIAL_STRIDE = 32; // core `DEFAULT_DIMENSION_MULTIPLE`
const LTX_SPATIAL_STRIDE = 64;     // LTX-2.3/2.5 `requiresDimensionsMultipleOf`
const isLtxModel = model => typeof model === 'string' && model.startsWith('ltx');
const isMochiModel = model => typeof model === 'string' && model.startsWith('mochi');
const isMinimaxH3Model = model => typeof model === 'string' && model.startsWith('minimax_h3');
export const rawFrameCount = (duration, fps) => Math.max(1, Math.round(Number(duration) * Number(fps)));
export const minimaxH3FrameCount = raw => MINIMAX_H3_LEGAL_FRAME_COUNTS.find(legal => legal >= raw) ?? MINIMAX_H3_LEGAL_FRAME_COUNTS[MINIMAX_H3_LEGAL_FRAME_COUNTS.length - 1];
export function ltxFrameCount(raw) {
  const frameCount = Math.max(9, raw), lower = frameCount - ((frameCount - 1) % 8), upper = lower + 8;
  if (lower < 9) return upper;
  return frameCount - lower <= upper - frameCount ? lower : upper;
}
export const wanFrameCount = raw => Math.max(5, Math.max(1, raw) - ((Math.max(1, raw) - 1) % 4));
export function mochiFrameCount(raw) {
  const frameCount = Math.max(7, raw), lower = frameCount - ((frameCount - 1) % 6), upper = lower + 6;
  return frameCount - lower <= upper - frameCount ? lower : upper;
}
// Mirrors `video_frame_count`: LTX, Mochi and MiniMax-H3 are explicit arms and the
// fallback is Wan, exactly as the Rust ladder documents.
export function videoFrameCount(model, raw) {
  if (isLtxModel(model)) return ltxFrameCount(raw);
  if (isMochiModel(model)) return mochiFrameCount(raw);
  if (isMinimaxH3Model(model)) return minimaxH3FrameCount(raw);
  return wanFrameCount(raw);
}
// True only for a value the engine's own lattice admits (`17n+5` + the supported duration range
// for H3, `8k+1`, `6k+1`, `4k+1` for the others).
export function isLegalFrameCount(model, frames) {
  if (!Number.isInteger(frames) || frames <= 0) return false;
  if (isLtxModel(model)) return frames >= 9 && (frames - 1) % 8 === 0;
  if (isMochiModel(model)) return frames >= 7 && (frames - 1) % 6 === 0;
  if (isMinimaxH3Model(model)) return MINIMAX_H3_LEGAL_FRAME_COUNTS.includes(frames);
  return frames >= 5 && (frames - 1) % 4 === 0;
}
const spatialStride = (model, contract) => Number.isInteger(contract.spatialStride) && contract.spatialStride > 0
  ? contract.spatialStride
  : isLtxModel(model) ? LTX_SPATIAL_STRIDE : DEFAULT_SPATIAL_STRIDE;
// Encoder frame quanta that legitimately move a stream's decoded duration/start.
// AAC/MP3/AC-3 have fixed samples-per-frame; Opus defaults to 20 ms packets; PCM
// and the lossless codecs encode sample-exact durations. `null` means "no
// source-derived rule", which the validator refuses rather than guessing.
export function audioFrameSamples(codec, sampleRate) {
  switch (codec) {
    case 'aac': return 1024;
    case 'mp3': return 1152;
    case 'ac3': case 'eac3': return 1536;
    case 'opus': return Math.round(Number(sampleRate) * 0.02);
    case 'pcm_s16le': case 'pcm_s24le': case 'pcm_s32le': case 'pcm_f32le': case 'pcm_f64le': case 'flac': case 'alac': return 1;
    default: return null;
  }
}
const finiteNumber = (value, what) => {
  const number = typeof value === 'string' && value.trim() !== '' ? Number(value) : value;
  assert.ok(typeof number === 'number' && Number.isFinite(number), `${what} required`);
  return number;
};
// "24/1" -> 24. `0/0` (VFR / unknown) returns null so callers can refuse it.
function rational(value) {
  const match = /^(\d+)\/(\d+)$/.exec(String(value ?? ''));
  if (!match || Number(match[2]) === 0) return null;
  return Number(match[1]) / Number(match[2]);
}
function resolvedAudioRequirement(model, contract) {
  const declared = contract.audio;
  if (declared !== undefined) {
    assert.ok(declared && typeof declared === 'object', 'resolved contract audio must be an object');
    assert.equal(typeof declared.required, 'boolean', 'resolved contract audio.required must be declared');
    return declared;
  }
  if (isMinimaxH3Model(model)) return { required: true, sampleRate: MINIMAX_H3_AUDIO_SAMPLE_RATE, channels: MINIMAX_H3_AUDIO_CHANNELS, codec: 'aac' };
  if (isLtxModel(model)) return { required: true }; // 24 kHz core / 48 kHz with BWE: caller must resolve it.
  return { required: false };
}
/**
 * Pure request-bound acceptance for a decoded media job.
 *
 * @param {object} decoded            `decodeAV` result: `{ streams }`.
 * @param {object} request            queued job payload (model, fps, width, height, duration).
 * @param {object} resolvedContract   resolved model contract:
 *   { model, fps, width, height, frameCount?, spatialStride?, maxPixels?,
 *     audio?: { required, sampleRate?, channels?, codec?, frameSamples? } }
 *
 * Throws unless the decoded streams are exactly the media the request resolved
 * to. Returns the resolved lattice facts as the verification receipt.
 */
export function validateAVAgainstRequest(decoded, request, resolvedContract) {
  assert.ok(decoded && Array.isArray(decoded.streams), 'decoded AV streams required');
  assert.ok(request && typeof request === 'object', 'resolved request required');
  assert.ok(resolvedContract && typeof resolvedContract === 'object', 'resolved AV contract required');
  const model = resolvedContract.model ?? request.model;
  assert.ok(typeof model === 'string' && model.length > 0, 'resolved model id required');
  const fps = finiteNumber(resolvedContract.fps ?? request.fps, 'resolved fps');
  assert.ok(Number.isInteger(fps) && fps > 0, 'resolved fps must be a positive integer');
  assert.equal(finiteNumber(request.fps, 'request fps'), fps, 'request fps differs from the resolved contract');
  const width = finiteNumber(resolvedContract.width ?? request.width, 'resolved width');
  const height = finiteNumber(resolvedContract.height ?? request.height, 'resolved height');
  for (const [axis, value] of [['width', width], ['height', height]]) {
    assert.ok(Number.isInteger(value) && value > 0, `resolved ${axis} must be a positive integer`);
    assert.equal(finiteNumber(request[axis], `request ${axis}`), value, `request ${axis} differs from the resolved contract`);
  }
  const duration = finiteNumber(request.duration, 'request duration');
  assert.ok(duration > 0, 'request duration must be positive');
  // The engine REFUSES out-of-window H3 durations rather than clamping them
  // (`duration_limit_error`); compare H3's declared durations at the same four-decimal
  // precision as its menu and native range validation.
  const lastH3Rung = MINIMAX_H3_LEGAL_FRAME_COUNTS[MINIMAX_H3_LEGAL_FRAME_COUNTS.length - 1];
  const hardMin = resolvedContract.hardMinDuration ?? (isMinimaxH3Model(model) ? MINIMAX_H3_LEGAL_FRAME_COUNTS[0] / MINIMAX_H3_FPS : undefined);
  const hardMax = resolvedContract.hardMaxDuration ?? (isMinimaxH3Model(model) ? lastH3Rung / MINIMAX_H3_FPS : undefined);
  const boundarySeconds = value => isMinimaxH3Model(model) ? Math.round(value * 10_000) / 10_000 : value;
  if (hardMin !== undefined) assert.ok(boundarySeconds(duration) >= boundarySeconds(finiteNumber(hardMin, 'contract hardMinDuration')) - (isMinimaxH3Model(model) ? 0 : 1e-4), `request duration ${duration}s is below the renderable minimum`);
  if (hardMax !== undefined) assert.ok(boundarySeconds(duration) <= boundarySeconds(finiteNumber(hardMax, 'contract hardMaxDuration')) + (isMinimaxH3Model(model) ? 0 : 1e-6), `request duration ${duration}s is above the renderable maximum; the engine refuses rather than shortens`);
  const stride = spatialStride(model, resolvedContract);
  for (const [axis, value] of [['width', width], ['height', height]]) assert.equal(value % stride, 0, `resolved ${axis} ${value} is off the model's ${stride}px spatial grid`);
  if (resolvedContract.maxPixels !== undefined) {
    const maxPixels = finiteNumber(resolvedContract.maxPixels, 'resolved maxPixels');
    assert.ok(maxPixels > 0 && width * height <= maxPixels, `resolved canvas ${width}x${height} exceeds the model's ${maxPixels}px area budget`);
  }
  // The request's own lattice snap is authoritative; a supplied contract frame
  // count can only AGREE with it, never loosen it.
  const frameCount = videoFrameCount(model, rawFrameCount(duration, fps));
  assert.ok(isLegalFrameCount(model, frameCount), `resolved frame count ${frameCount} is not on ${model}'s temporal lattice`);
  if (resolvedContract.frameCount !== undefined) assert.equal(finiteNumber(resolvedContract.frameCount, 'resolved frameCount'), frameCount, 'resolved frameCount is not the request lattice snap');
  const video = decoded.streams.find(stream => stream.codec_type === 'video');
  assert.ok(video, 'actual decoded video stream required');
  const decodedFrameCount = finiteNumber(video.nb_read_frames, 'decoded video frame count');
  assert.ok(Number.isInteger(decodedFrameCount) && decodedFrameCount > 0, 'decoded video frame count must be a positive integer');
  assert.equal(decodedFrameCount, frameCount, `decoded video holds ${decodedFrameCount} frames but the request resolved to ${frameCount}`);
  if (video.nb_frames !== undefined && video.nb_frames !== 'N/A') assert.equal(finiteNumber(video.nb_frames, 'container frame count'), frameCount, 'container frame count differs from the resolved lattice');
  const avgFps = rational(video.avg_frame_rate), realFps = rational(video.r_frame_rate);
  assert.ok(avgFps !== null, 'decoded average frame rate required');
  assert.ok(realFps !== null, 'decoded real frame rate required (constant-rate stream)');
  assert.ok(Math.abs(avgFps - fps) < 1e-9, `decoded average fps ${avgFps} differs from the resolved ${fps}`);
  assert.ok(Math.abs(realFps - fps) < 1e-9, `decoded real fps ${realFps} differs from the resolved ${fps} (not a constant-rate stream)`);
  for (const [axis, expected] of [['width', width], ['height', height]]) assert.equal(finiteNumber(video[axis], `decoded ${axis}`), expected, `decoded ${axis} differs from the resolved ${expected}`);
  const frameDuration = 1 / fps;
  const expectedDuration = frameCount / fps;
  const decodedDuration = finiteNumber(video.duration, 'decoded video duration');
  assert.ok(decodedDuration > 0, 'decoded video duration must be positive');
  // The container's timestamp quantum is one video frame; the exact frame count
  // above is what makes a short clip impossible, this only binds its timestamps.
  assert.ok(Math.abs(decodedDuration - expectedDuration) <= frameDuration + 1e-9, `decoded video lasts ${decodedDuration}s but the resolved ${frameCount} frames at ${fps}fps are ${expectedDuration}s`);
  const videoStart = finiteNumber(video.start_time ?? 0, 'decoded video start time');
  assert.ok(Math.abs(videoStart) <= frameDuration + 1e-9, `decoded video starts at ${videoStart}s, not the request origin`);
  const requirement = resolvedAudioRequirement(model, resolvedContract);
  const audio = decoded.streams.find(stream => stream.codec_type === 'audio');
  if (requirement.required) assert.ok(audio, 'missing decoded audio stream required by the resolved contract');
  const report = { model, fps, width, height, frameCount, durationSeconds: expectedDuration, video: { duration: decodedDuration, startTime: videoStart, codec: video.codec_name ?? null }, audio: null };
  if (!audio) return report;
  const codec = audio.codec_name;
  assert.ok(typeof codec === 'string' && codec.length > 0, 'decoded audio codec required');
  const sampleRate = finiteNumber(audio.sample_rate, 'decoded audio sample rate');
  const channels = finiteNumber(audio.channels, 'decoded audio channels');
  assert.ok(Number.isInteger(sampleRate) && sampleRate > 0, 'decoded audio sample rate must be a positive integer');
  assert.ok(Number.isInteger(channels) && channels > 0, 'decoded audio channels must be a positive integer');
  if (requirement.sampleRate !== undefined) assert.equal(sampleRate, finiteNumber(requirement.sampleRate, 'contract audio sample rate'), 'decoded audio sample rate differs from the resolved contract');
  if (requirement.channels !== undefined) assert.equal(channels, finiteNumber(requirement.channels, 'contract audio channels'), 'decoded audio channels differ from the resolved contract');
  if (requirement.codec !== undefined) assert.equal(codec, requirement.codec, 'decoded audio codec differs from the resolved contract');
  const declaredFrameSamples = requirement.frameSamples !== undefined ? finiteNumber(requirement.frameSamples, 'contract audio frameSamples') : undefined;
  const frameSamples = declaredFrameSamples ?? audioFrameSamples(codec, sampleRate);
  assert.ok(Number.isInteger(frameSamples) && frameSamples > 0, `no source-derived padding rule for audio codec ${codec}; declare contract.audio.frameSamples`);
  // One codec frame + one sample is the real padding quantum after `-t` trims to
  // the picture. Anything shorter means the soundtrack does not cover the clip;
  // anything longer means it was not bounded to the picture.
  const audioTolerance = (frameSamples + 1) / sampleRate;
  const expectedAudioSamples = Math.round(expectedDuration * sampleRate);
  const audioDuration = finiteNumber(audio.duration, 'decoded audio duration');
  assert.ok(audioDuration > 0, 'decoded audio duration must be positive');
  assert.ok(Math.abs(audioDuration - expectedDuration) <= audioTolerance, `decoded audio lasts ${audioDuration}s but the resolved picture is ${expectedDuration}s (${expectedAudioSamples} samples; tolerance ${audioTolerance}s)`);
  const audioStart = finiteNumber(audio.start_time ?? 0, 'decoded audio start time');
  assert.ok(Math.abs(audioStart - videoStart) <= Math.max(audioTolerance, frameDuration) + 1e-9, `decoded audio starts at ${audioStart}s while video starts at ${videoStart}s`);
  report.audio = { codec, sampleRate, channels, duration: audioDuration, startTime: audioStart, expectedSamples: expectedAudioSamples, toleranceSeconds: audioTolerance, frameSamples };
  return report;
}
// The single call a completed-media job should make: decode (real ffprobe count +
// full ffmpeg decode in production) and then bind it to the resolved request.
export async function decodeAndValidateAV(file, request, resolvedContract, command = exec) {
  const decoded = await decodeAV(file, command);
  return { decoded, verification: validateAVAgainstRequest(decoded, request, resolvedContract) };
}
export function sensitivityDecision(interventionDelta, repeatedBaselineDelta, minimumDelta, maximumBaselineDelta) {
  positive(minimumDelta);
  assert.ok(Number.isFinite(maximumBaselineDelta) && maximumBaselineDelta >= 0, 'predeclared baseline bound required');
  for (const v of [interventionDelta, repeatedBaselineDelta]) assert.ok(Number.isFinite(v) && v >= 0);
  assert.ok(repeatedBaselineDelta <= maximumBaselineDelta, 'nondeterministic baseline exceeds declared bound; unresolved sensitivity');
  const threshold = Math.max(minimumDelta, 3 * repeatedBaselineDelta);
  assert.ok(interventionDelta > threshold, 'conditioning/adapters ignored or below baseline noise floor');
  return { interventionDelta, repeatedBaselineDelta, threshold };
}
export async function compareControlMedia(baseline, repeated, intervention, stream, minimumDelta, maximumBaselineDelta, decode = decodeAV, delta = decodedDelta) {
  assert.ok(['video', 'audio'].includes(stream));
  const media = await Promise.all([baseline, repeated, intervention].map(file => decode(file)));
  const noise = await delta(baseline, repeated, stream), changed = await delta(baseline, intervention, stream);
  return { ...sensitivityDecision(changed, noise, minimumDelta, maximumBaselineDelta), stream, media };
}
export async function decodedDelta(a, b, stream, command = exec) {
  const samples = async file => {
    const args = stream === 'video'
      ? ['-an', '-vf', 'fps=1,scale=16:16', '-pix_fmt', 'rgb24', '-f', 'rawvideo']
      : ['-vn', '-ac', '1', '-ar', '8000', '-f', 'f32le'];
    const { stdout } = await command('ffmpeg', ['-v', 'error', '-xerror', '-i', file, ...args, 'pipe:1'], { encoding: 'buffer', timeout: 300000, maxBuffer: 1048576 });
    if (stream === 'video') return [...stdout].map(v => v / 255);
    assert.equal(stdout.length % 4, 0);
    return Array.from({ length: stdout.length / 4 }, (_, i) => stdout.readFloatLE(i * 4));
  };
  const x = await samples(a), y = await samples(b);
  assert.ok(x.length > 0 && x.length === y.length, 'control geometry/duration differs');
  let squared = 0;
  x.forEach((v, i) => { assert.ok(Number.isFinite(v) && Number.isFinite(y[i])); squared += (v - y[i]) ** 2; });
  return Math.sqrt(squared / x.length);
}
// ---------------------------------------------------------------------------
// Non-degenerate rendered content (sc-26691).
//
// Every decode, lattice and sensitivity check above passed on renders that were grey
// structured noise: the importer split native fused QKV with the wrong row order, the
// model still produced a complete, correctly timed, decodable AV file, and the controls
// still differed from each other. These are pure post-render pixel checks on the bound
// output (no inference compute), on 32x32 area-downsampled RGB (`scale=32:32:flags=area`):
//
// * Spatial detail: per frame, the mean over R/G/B of the per-channel population standard
//   deviation. The clip's MEDIAN frame must reach `spatialStdFloor` (a median tolerates
//   legitimate fades/flashes). Measured (fixtures/h3-rendered-content-frames.json):
//   37 degenerate campaign renders (CUDA run 41310045937 reduced cases, 2,728 frames, and
//   the MLX verification lane, 1,860 frames) never exceed 0.0281 on ANY frame, clip medians
//   <= 0.0225; known-good stock H3 ref2va renders (inference run 38651288414, Veda off/on,
//   246 frames) never fall below 0.182 on any frame. The 0.07 floor is 2.5x the worst
//   degenerate frame and 2.6x below the worst good frame.
// * Keyframe resemblance (first/last-frame conditioning only): the conditioned output frame
//   (first for `sourceAssetId`, last for `lastFrameAssetId`) against the keyframe image must
//   reach luma Pearson correlation >= 0.4 AND RMSE <= 0.6 x the RMSE of a flat mid-grey
//   frame against the same keyframe. The grey baseline is what a content-free render scores,
//   so this is relative to an unrelated baseline rather than an absolute pixel budget.
//   Measured: degenerate first/last frames vs their keyframes correlate -0.077..0.131 with
//   grey ratio 0.928..0.994 (88 pairs); real but unrelated content (the good Veda frames vs
//   the same grid keyframes) correlates -0.124..0.035 with ratio 1.068..1.133. No real
//   conditioned-good H3 render existed when this was calibrated (every campaign render was
//   degenerate), so both bounds sit far on the permissive side of a faithful keyframe
//   (correlation ~1, ratio ~0.1 after a VAE round trip) and should be re-read against the
//   first good GPU render.
export const RENDERED_CONTENT = Object.freeze({ size: 32, spatialStdFloor: 0.07, keyframeMinCorrelation: 0.4, keyframeMaxGreyRatio: 0.6 });
const contentPixels = RENDERED_CONTENT.size * RENDERED_CONTENT.size;
const contentFrame = frame => {
  assert.ok(frame && frame.length === contentPixels * 3, `rendered-content frame must be ${RENDERED_CONTENT.size}x${RENDERED_CONTENT.size} rgb24`);
  return frame;
};
export function frameSpatialStd(frame) {
  contentFrame(frame);
  let total = 0;
  for (let channel = 0; channel < 3; channel++) {
    let sum = 0, squared = 0;
    for (let i = channel; i < frame.length; i += 3) { const v = frame[i] / 255; sum += v; squared += v * v; }
    const mean = sum / contentPixels;
    total += Math.sqrt(Math.max(0, squared / contentPixels - mean * mean));
  }
  return total / 3;
}
export function keyframeResemblance(frame, keyframe) {
  contentFrame(frame); contentFrame(keyframe);
  const luma = f => Array.from({ length: contentPixels }, (_, i) => (f[3 * i] + f[3 * i + 1] + f[3 * i + 2]) / 765);
  const a = luma(frame), b = luma(keyframe), ma = a.reduce((s, v) => s + v, 0) / contentPixels, mb = b.reduce((s, v) => s + v, 0) / contentPixels;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < contentPixels; i++) { const x = a[i] - ma, y = b[i] - mb; dot += x * y; na += x * x; nb += y * y; }
  const correlation = na > 0 && nb > 0 ? dot / Math.sqrt(na * nb) : 0;
  let error = 0, grey = 0;
  for (let i = 0; i < frame.length; i++) { const k = keyframe[i] / 255; error += (frame[i] / 255 - k) ** 2; grey += (0.5 - k) ** 2; }
  assert.ok(grey > 0, 'keyframe must not be flat mid-grey');
  return { correlation, greyRatio: Math.sqrt(error / grey) };
}
/**
 * frames: decoded 32x32 rgb24 frames in presentation order.
 * keyframes: [{ position: 'first' | 'last', frame, assetId? }].
 * Throws on a degenerate render; returns the measured receipt.
 */
export function assertRenderedContent(frames, keyframes = []) {
  assert.ok(Array.isArray(frames) && frames.length > 0, 'decoded rendered frames required');
  const stds = frames.map(frameSpatialStd), sorted = [...stds].sort((x, y) => x - y);
  const median = sorted.length % 2 ? sorted[(sorted.length - 1) / 2] : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2;
  assert.ok(median >= RENDERED_CONTENT.spatialStdFloor, `rendered video is degenerate: median frame spatial std ${median.toFixed(4)} is below the ${RENDERED_CONTENT.spatialStdFloor} content floor (grey/structured-noise output)`);
  const report = { size: RENDERED_CONTENT.size, frames: frames.length, spatialStd: { median, min: sorted[0], max: sorted[sorted.length - 1], floor: RENDERED_CONTENT.spatialStdFloor }, keyframes: [] };
  for (const keyframe of keyframes) {
    assert.ok(['first', 'last'].includes(keyframe?.position), 'keyframe position must be first or last');
    const measured = keyframeResemblance(keyframe.position === 'first' ? frames[0] : frames[frames.length - 1], keyframe.frame);
    assert.ok(measured.correlation >= RENDERED_CONTENT.keyframeMinCorrelation && measured.greyRatio <= RENDERED_CONTENT.keyframeMaxGreyRatio, `rendered ${keyframe.position} frame does not resemble its keyframe: correlation ${measured.correlation.toFixed(3)} (min ${RENDERED_CONTENT.keyframeMinCorrelation}), grey-relative RMSE ${measured.greyRatio.toFixed(3)} (max ${RENDERED_CONTENT.keyframeMaxGreyRatio})`);
    report.keyframes.push({ position: keyframe.position, assetId: keyframe.assetId ?? null, ...measured });
  }
  return report;
}
export async function decodeContentFrames(file, command = exec, { single = false } = {}) {
  const size = RENDERED_CONTENT.size, bytes = contentPixels * 3;
  const { stdout } = await command('ffmpeg', ['-v', 'error', '-xerror', '-i', file, '-an', ...(single ? ['-frames:v', '1'] : []), '-vf', `scale=${size}:${size}:flags=area`, '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'], { encoding: 'buffer', timeout: 300000, maxBuffer: 64 * 1048576 });
  assert.ok(stdout.length > 0 && stdout.length % bytes === 0, 'rendered-content decode produced no whole frames');
  return Array.from({ length: stdout.length / bytes }, (_, i) => stdout.subarray(i * bytes, (i + 1) * bytes));
}
// keyframes: [{ position, file, assetId? }] naming the bound conditioning image files.
export async function verifyRenderedContent(file, keyframes = [], command = exec) {
  const frames = await decodeContentFrames(file, command);
  const decoded = [];
  for (const keyframe of keyframes) decoded.push({ position: keyframe.position, assetId: keyframe.assetId, frame: (await decodeContentFrames(keyframe.file, command, { single: true }))[0] });
  return assertRenderedContent(frames, decoded);
}
// The native comparison binary lives under the run's output root, or — on Windows, where that root
// is too deep for cargo/nvcc — in the run root's short `<run>-<attempt>-native` sibling (cargoTarget).
export function assertOwnedNativeBinary(output, binary) {
  if (!path.relative(output, binary).startsWith('..')) return contained(output, binary);
  const parent = path.dirname(output);
  assert.match(path.relative(parent, contained(parent, binary)).split(path.sep)[0], /^\d+-\d+-native$/, 'native binary outside the run-owned output');
  return binary;
}
const contained = (base, name) => {
  const p = path.resolve(base, name), rel = path.relative(base, p);
  assert.ok(rel !== '' && !rel.startsWith('..') && !path.isAbsolute(rel), 'evidence path escapes case directory');
  return p;
};
export function validatePeakMetrics(metrics, c) {
  if(metrics?.kind==='owned-worker-epochs'){
    assert.ok(metrics.epochs?.length>=2&&new Set(metrics.epochs.map(epoch=>epoch.pid)).size===metrics.epochs.length,'distinct actual worker epochs required');
    for(const epoch of metrics.epochs){assert.ok(!epoch.metrics.kind,'epoch measurements must be directly attributed observations');validatePeakMetrics(epoch.metrics,c);for(const observation of Object.values(epoch.metrics.observations)){assert.equal(observation.attribution.pid,epoch.pid);for(const sample of observation.samples)assert.equal(sample.pid,epoch.pid,'epoch sample belongs to a different PID');}}
    for(const key of ['hostPeakBytes','devicePeakBytes','loadHostPeakBytes','loadDevicePeakBytes'])assert.equal(metrics[key],Math.max(...metrics.epochs.map(epoch=>epoch.metrics[key])),'aggregate must be the maximum across distinct process epochs, not their sum');
    return;
  }
  const hostMethods = ['sampled-process-rss', 'os-rss-high-water'];
  const deviceMethods = ['sampled-process-cuda-used', 'sampled-device-used', 'sampled-native-allocated', 'native-allocated-high-water', 'mlx-allocator-cumulative-high-water'];
  for (const [name, bytesKey] of [['host', 'hostPeakBytes'], ['device', 'devicePeakBytes'], ['loadHost', 'loadHostPeakBytes'], ['loadDevice', 'loadDevicePeakBytes']]) {
    positive(metrics?.[bytesKey]);
    const o = metrics.observations?.[name], device = name.toLowerCase().includes('device');
    assert.ok((device ? deviceMethods : hostMethods).includes(o?.method), 'honest peak observation method required');
    assert.equal(o.sampled, o.method.startsWith('sampled-'));
    if (o.method === 'sampled-process-cuda-used') assert.equal(c.backend, 'cuda');
    if (o.method === 'mlx-allocator-cumulative-high-water') assert.equal(c.backend, 'mlx');
    const start = Date.parse(o.window?.start), end = Date.parse(o.window?.end);
    assert.ok(Number.isFinite(start) && Number.isFinite(end) && end >= start, 'observed peak window required');
    assert.equal(o.window.phase, name.startsWith('load') ? 'loading' : 'case');
    assert.ok((name.startsWith('load') ? ['full-case-load-inclusive', 'native-loading-windows'] : ['full-case']).includes(o.window.coverage), 'source acquisition alone does not cover deferred native loading');
    if (o.window.coverage === 'full-case-load-inclusive') assert.ok(o.bounds?.includes('full-case-load-inclusive-upper-bound'), 'whole-case bound is not an exact loading-phase peak');
    assert.ok(o.attribution?.scope && o.attribution?.meaning, 'peak attribution and exact meaning required');
    if (device) assert.ok(o.attribution.deviceId, 'device attribution required');
    if (o.method === 'sampled-device-used') {
      assert.equal(o.attribution.scope, 'device'); assert.equal(o.attribution.includesOtherProcesses, true);
      assert.ok(o.bounds?.includes('observed-device-global-bound'), 'device-global bound is not model/process allocation evidence');
    } else assert.ok(Number.isSafeInteger(o.attribution.pid) && o.attribution.pid > 0, 'process attribution required');
    assert.ok(Array.isArray(o.blindspots) && o.blindspots.every(v => typeof v === 'string' && v.length > 0));
    assert.ok(Array.isArray(o.samples) && o.samples.length > 0, 'actual peak observations required');
    if (o.sampled) { positive(o.intervalMs); assert.ok(o.samples.length >= 2 && o.blindspots.length > 0, 'sampled peaks must disclose sampling blindspots'); }
    if (o.method === 'mlx-allocator-cumulative-high-water' || o.method === 'os-rss-high-water') {
      assert.equal(o.attribution.scope, 'process-lifetime');
      assert.equal(o.attribution.includesPriorAllocations, true, 'cumulative highwater is not window-local');
    }
    for (const sample of o.samples) {
      const at = Date.parse(sample.at);
      assert.ok(at >= start && at <= end && Number.isFinite(sample.bytes) && sample.bytes >= 0, 'sample outside observation window or invalid bytes');
    }
    assert.equal(o.samples.reduce((peak, sample) => Math.max(peak, sample.bytes), 0), metrics[bytesKey], 'peak differs from retained observations');
  }
  assert.ok(metrics.loadHostPeakBytes <= c.loadHostBudgetBytes && metrics.loadDevicePeakBytes <= c.loadDeviceBudgetBytes, 'loading exceeds declared budgets');
}
export function normalizeLoadEvent(raw) {
  const fields = raw?.fields ?? raw;
  assert.equal(fields?.event, 'h3_import_prepared_load');
  assert.equal(fields.seal_validated, true);
  assert.ok(['Cold', 'Warm'].includes(fields.cache_state));
  const parse = value => typeof value === 'string' ? JSON.parse(value) : value;
  const optionNumber = value => {
    if (value === null || value === 'None') return null;
    const number = typeof value === 'number' ? value : Number(/^Some\(([^)]+)\)$/.exec(value ?? '')?.[1]);
    assert.ok(Number.isFinite(number), 'missing/invalid observed sampling field'); return number;
  };
  assert.ok(fields.backend && fields.backend !== 'cpu', 'CPU fallback cannot prove native H3 acceptance');
  return { kind: 'prepared-native-load-closure', jobId: fields.jobId, providerId: fields.provider, backend: fields.native_backend, deviceLabel: fields.backend, identity: parse(fields.identity), prepared_sources: parse(fields.prepared_sources), seed: fields.seed, operation: fields.operation, steps: optionNumber(fields.steps), schedulerShift: optionNumber(fields.scheduler_shift), cacheState: fields.cache_state };
}
export async function validateEvidence(p, c, dir, log, decode = decodeAV, delta = decodedDelta) {
  const canonical = plannedCases(p).find(item => item.id === c.id);
  assert.ok(canonical, 'unknown acceptance case');
  for (const [key, value] of Object.entries(canonical)) assert.deepEqual(c[key], value, 'case reclassification cannot weaken acceptance');
  if(c.kind==='actual-artifact-probe'){const {verifyActualArtifactProbe}=await import('./h3-finetune-terminal-artifact-probe.mjs');return verifyActualArtifactProbe(p,c,dir,{contentReadback:true});}
  const e = await json(contained(dir, c.evidence));
  assert.equal(e.status, 'executed');
  assert.notEqual(e.proof_kind, 'unit_fake', 'unit_fake cannot be campaign evidence');
  assert.equal(e.sceneworks, p.sceneworks); assert.equal(e.inference, p.inference);
  assert.equal(e.caseId, c.id); assert.equal(e.backend, c.backend);
  if(isSourceCancelCase(c))for(const key of ['av','loadEvent','completedJob','runtimeIdentity','metrics'])assert.equal(e[key],undefined,'cold cancellation proves teardown only: no completed load, AV or peak');
  assert.ok(e.hardware?.device && e.hardware?.driver, 'physical hardware identity required');
  const modelExecution = c.kind==='full-av' || ['artifact', 'capability'].includes(c.group) || /\.(bounded-loading|cold-warm-staged)$/.test(c.id);
  if (modelExecution) {
    // Honest post-acquisition sealed closure, not a per-tensor read census or intended plan.
    assert.ok(e.runtimeIdentity?.checkpointSha256, 'actual loaded checkpoint content identity required');
    assert.ok(c.inputs.some(i => i.role === 'checkpoint' && i.sha256 === e.runtimeIdentity.checkpointSha256), 'wrong/stock checkpoint loaded');
    for (const key of ['topology', 'quantization', 'components', 'adapters', 'operation', 'samplingPolicy', 'planId']) assert.ok(e.runtimeIdentity[key] != null, `missing runtime ${key}`);
    for (const component of e.runtimeIdentity.components) assert.ok(c.inputs.some(i => i.sha256 === component.sha256), 'unverified runtime component');
    // The product emits the TYPED commitment `sha256:<64 hex>` (checkpoint_import_contracts.rs);
    // bare hex here refused every real render after it completed (run 40797546305).
    typedSha256(e.runtimeIdentity.semanticDigest, 'runtimeIdentity.semanticDigest');
    const closure = normalizeLoadEvent(e.loadEvent);
    assert.equal(closure.kind, 'prepared-native-load-closure');
    assert.equal(closure.jobId, e.completedJob?.id); assert.ok(closure.jobId);
    assert.equal(e.completedJob.status, 'completed'); assert.equal(closure.backend, c.backend);
    assert.ok(closure.providerId && closure.providerId === e.completedJob.providerId);
    assert.equal(closure.operation, e.runtimeIdentity.operation); assert.equal(closure.seed, e.runtimeIdentity.seed);
    assert.equal(closure.steps, e.runtimeIdentity.samplingPolicy.steps);
    assert.equal(closure.schedulerShift, e.runtimeIdentity.samplingPolicy.schedulerShift);
    assert.equal(closure.identity.planId, e.runtimeIdentity.planId);
    assert.equal(closure.identity.semanticDigest, e.runtimeIdentity.semanticDigest);
    assert.ok(closure.identity.sourceFiles.some(i => i.sha256 === e.runtimeIdentity.checkpointSha256), 'missing sealed checkpoint identity');
    assert.ok(closure.prepared_sources.length > 0, 'missing native prepared closure');
    for (const input of closure.identity.sourceFiles) assert.ok(c.inputs.some(i => i.sha256 === input.sha256), 'native source closure differs from verified inputs');
    const reclaimed = await caseStorageReclaim(p, c, dir);
    for (const input of closure.prepared_sources) {
      // A passed case's own model copies are reclaimed (sc-26691) once its evidence is recorded; a
      // re-validation then holds each removed file to the content hash this same validator verified
      // before removal, bound to the passed execution record, and to the same ownership rule.
      if (await reclaimed?.removedFile(input)) continue;
      // Imports may create native derivatives during this case; don't invent their hashes in
      // the pre-run plan. Verify their actual bytes after acquisition, confined to task state.
      const resolved = await realpath(input.path), relative = path.relative(await realpath(p.output), resolved);
      // The product spells paths it canonicalized in verbatim form (`\\?\E:\...`), e.g. a linked
      // checkpoint read in place below its verbatim library root (sc-26691); compare the spelling-free path.
      const declared = c.inputs.some(i => path.resolve(stripVerbatim(i.path)) === path.resolve(stripVerbatim(input.path)) && i.sha256 === input.sha256);
      assert.ok(declared || (relative !== '' && !relative.startsWith('..') && !path.isAbsolute(relative)), 'undeclared prepared source outside task state');
      assert.equal(await hashFile(input.path), input.sha256, 'prepared source content changed');
    }
    validatePeakMetrics(e.metrics, c);
  } else assert.ok(c.inputs.some(i => i.sha256 === e.testInputSha256), 'executed test input identity required');
  const files = [];
  for (const name of e.files ?? []) { const f = contained(dir, name); files.push({ path: name, sha256: await hashFile(f) }); }
  assert.ok(files.length > 0, 'missing supporting evidence');
  let av, numeric;
  if (c.kind==='full-av' || ['artifact', 'capability'].includes(c.group)) {
    assert.equal(e.completedJob.output, e.av, 'successful output not bound to native job');
    av = await decode(contained(dir, e.av));
    if (c.group === 'artifact') {
      assert.deepEqual(e.source, SOURCE); assert.equal(e.artifact, c.artifact);
      const catalogPath = path.join(dir, 'source-catalog.json');
      verifyFrozenArtifact(c, await json(catalogPath));
      files.push({ path: 'source-catalog.json', sha256: await hashFile(catalogPath) });
      assert.equal(e.runtimeIdentity.checkpointSha256, c.inputs.find(i => i.artifact === c.artifact)?.sha256);
    } else if(c.group==='capability') {
      // Paired intervention: same checkpoint/seed, changed conditioning/routing/adapter.
      assert.ok(e.control?.intervention, 'causal conditioning control required');
      assert.equal(e.control.checkpointSha256, e.runtimeIdentity.checkpointSha256);
      assert.ok(Number.isSafeInteger(e.runtimeIdentity.seed));
      assert.equal(e.control.seed, e.runtimeIdentity.seed);
      const controlAV = await decode(contained(dir, e.control.av));
      assert.notEqual(controlAV.sha256, av.sha256, 'conditioning/adapters ignored');
      // Compute a scale-sensitive delta from decoded media, not a producer-claimed scalar/hash.
      const measuredDelta = await delta(contained(dir, e.av), contained(dir, e.control.av), c.controlStream);
      assert.ok(measuredDelta >= c.minimumControlDelta, 'conditioning/adapters ignored');
      files.push({ path: e.control.av, sha256: await hashFile(contained(dir, e.control.av)), measuredDelta, stream: c.controlStream });
    }
  } else {
    if (c.group !== 'numeric' && e.apiTranscript) {
      const transcript = await json(contained(dir, e.apiTranscript));
      assert.equal(transcript.caseId, c.id);
      const assertions = transcript.transcript.filter(r => r.assertion);
      assert.ok(assertions.length > 0, 'no API assertions executed');
      for (const a of assertions) assertRecordedAssertion(a);
      assert.ok(log.includes(`H3_API_ASSERTIONS_EXECUTED=${assertions.length}`), 'API driver did not complete');
      files.push({ path: e.apiTranscript, sha256: await hashFile(contained(dir, e.apiTranscript)) });
    } else executedTests(log);
    if (c.group === 'numeric' && c.numericProof?.kind === 'native-pinned-fixture') {
      const { validateComparisonProof } = await import('./h3-finetune-terminal-runtime.mjs');
      const proof = await json(contained(dir, e.nativeComparison));
      assert.equal(proof.sceneworks, p.sceneworks); assert.equal(proof.inference, p.inference);
      assertOwnedNativeBinary(await realpath(p.output), await realpath(proof.binary.path));
      assert.equal(await hashFile(proof.binary.path), proof.binary.sha256, 'compiled native binary changed');
      for (const input of [...proof.fixtures, ...proof.referenceBlobs]) assert.equal(await hashFile(input.path), input.sha256);
      let nativeLog = '';
      for (const run of proof.runs) { const text = await readFile(contained(dir, run.log), 'utf8'); nativeLog += text + '\n'; }
      for (const item of proof.supporting ?? []) assert.equal(executedTests(await readFile(contained(dir, item.log), 'utf8')), item.passed);
      numeric = validateComparisonProof(c, proof, nativeLog);
      files.push({ path: e.nativeComparison, sha256: await hashFile(contained(dir, e.nativeComparison)) });
    } else if (c.group === 'numeric') {
      sha40(e.reference?.revision); sha64(e.reference?.sha256);
      assert.equal(e.reference.revision, c.referenceRevision, 'reference revision drift');
      assert.ok(c.inputs.some(i => i.role === 'reference' && i.sha256 === e.reference.sha256), 'unpinned executable reference');
      assert.equal(e.numeric.reference, c.referenceOutput);
      const candidatePath = contained(dir, e.numeric.candidate), referencePath = contained(dir, e.numeric.reference);
      const referenceRun = await json(path.join(dir, 'reference-execution.json'));
      assert.deepEqual(referenceRun.command, c.referenceCommand);
      assert.equal(referenceRun.revision, c.referenceRevision);
      assert.equal(referenceRun.outputSha256, await hashFile(referencePath), 'executable reference output was replaced');
      numeric = compareNumeric(await json(candidatePath), await json(referencePath), c.tolerance);
      files.push({ path: e.numeric.candidate, sha256: await hashFile(candidatePath) }, { path: e.numeric.reference, sha256: await hashFile(referencePath) });
    }
  }
  let runtime, sourceCancel;
  if (isSourceCancelCase(c)) {
    const { verifyGenerationSourcePrepCancel } = await import('./h3-finetune-terminal-runtime.mjs');
    sourceCancel = await verifyGenerationSourcePrepCancel(p, c, dir, { receiptName: e.sourceCancelReceipt });
    assert.equal(e.runtimeBindings,'source-job-output.json','canceled preparation still requires actual service/source/binary verification, not a successful load');
  }
  if (e.runtimeBindings) {
    assert.equal(e.runtimeBindings, 'source-job-output.json');
    const { verifyAPIBindings } = await import('./h3-finetune-terminal-runtime.mjs');
    runtime = await verifyAPIBindings(p, c, dir, decode, delta);
  }
  return { evidenceSha256: await hashFile(contained(dir, c.evidence)), processLogSha256: createHash('sha256').update(log).digest('hex'), files, ...(av ? { av } : {}), ...(numeric ? { numeric } : {}), ...(runtime ? { runtime } : {}), ...(sourceCancel ? { sourceCancel } : {}) };
}
/** Where a case process records how long its cooperative shutdown is still entitled to (see OwnedService.drain). */
export const CASE_SHUTDOWN_BOUND_FILE = 'shutdown-bound.json';
/** Post-deadline window without a recorded bound: default cancel drains, the Idle wait and three bounded owned exits. */
export const CASE_SHUTDOWN_GRACE_SECONDS = 900;
/** After SIGTERM, how long the harness waits before SIGKILL of its own case process (POSIX only; see runProcess). */
export const CASE_KILL_GRACE_SECONDS = 30;
/**
 * The window a case keeps between its soft deadline and its hard deadline for the owned-service
 * shutdown the case process performs itself: a default cancel drain (120 s), the Idle wait (120 s)
 * and three bounded owned exits (3 x 185 s), plus the kill grace and margin. A test pins it to the
 * runtime's own constants.
 */
export const CASE_SHUTDOWN_RESERVE_MS = 20 * 60 * 1000;
/** timeout-minutes of the terminal job in .github/workflows/h3-finetune-terminal.yml (a test pins it). */
export const ACTIONS_JOB_TIMEOUT_MS = 1440 * 60 * 1000;
/**
 * Kept free at the end of the Actions job for the always() evidence/staging uploads and for the
 * setup steps that run before the job start is recorded (H3_TERMINAL_JOB_STARTED_AT).
 */
export const LANE_FINALIZE_RESERVE_MS = 45 * 60 * 1000;
const MAX_TIMER_MS = 2 ** 31 - 1;
// No shell interpolation. Contract with the case process (sc-26691):
// - The case process receives its soft deadline (H3_CASE_DEADLINE_MS) and its hard deadline
//   (H3_CASE_HARD_DEADLINE_MS). Past the soft one it cancels and drains its owned service within
//   the worker's own advertised stall budget, capped so that drain + the bounded owned shutdown end
//   before the hard deadline, records that bound in <case dir>/shutdown-bound.json, and performs the
//   graceful owned-service shutdown ITSELF. That is the only graceful path on every OS.
// - Terminating the case process here is the last resort, after max(deadline + grace, the recorded
//   bound) and never later than the hard deadline. It targets only the child this function spawned.
//   POSIX: SIGTERM, then SIGKILL after a further grace; the owned worker/API are separate processes
//   that see their guardian pipe close and shut down on their own. Windows: child.kill() is
//   TerminateProcess, and libuv places non-detached children in a kill-on-close job object, so the
//   owned worker/API/guardian die with it, mid-kernel and with truncated logs. Hence the case
//   process's own pre-deadline shutdown; on Windows the kill only ever removes a wedged process.
// Nothing here waits unbounded; the Actions job timeout is not the only bound (a wedged drain held
// the lane for 6.5 h in run 40797515762).
export async function runProcess(argv, { cwd, env, logPath, timeoutSeconds, graceSeconds = CASE_SHUTDOWN_GRACE_SECONDS, killGraceSeconds = CASE_KILL_GRACE_SECONDS, shutdownBoundPath, hardDeadlineMs = Infinity, now = Date.now, platform = process.platform, readBound = file => readFile(file, 'utf8') }) {
  const output = createWriteStream(logPath, { flags: 'wx' });
  await new Promise((resolve, reject) => { output.once('open', resolve); output.once('error', reject); });
  const child = spawn(argv[0], argv.slice(1), { cwd, env, stdio: ['ignore', 'pipe', 'pipe'], shell: false });
  child.stdout.pipe(output, { end: false }); child.stderr.pipe(output, { end: false });
  let settled = false, expired = false, terminated = null, escalation, kill, timer;
  const exited = new Promise((resolve, reject) => {
    child.once('error', error => { settled = true; clearTimeout(timer); reject(error); });
    // Settle at once: a clean exit just before the deadline is never misreported as a timeout, and
    // no escalation timer can be armed for a process that is already gone.
    child.once('exit', (code, signal) => { settled = true; clearTimeout(timer); clearTimeout(escalation); clearTimeout(kill); resolve({ code, signal }); });
  });
  const closed = new Promise(resolve => child.once('close', resolve));
  const recordedBound = async () => {
    if (!shutdownBoundPath) return null;
    try { const bound = JSON.parse(await readBound(shutdownBoundPath)); return bound?.kind === 'h3-case-shutdown-bound' && bound.pid === child.pid && Number.isFinite(bound.deadlineMs) ? bound : null; }
    catch { return null; } // Absent, or mid-rename: the next check re-reads it.
  };
  const arm = (fn, ms) => { const handle = setTimeout(fn, Math.max(0, Math.min(ms, MAX_TIMER_MS))); handle.unref(); return handle; };
  let firstEscalationAt;
  const escalate = async () => {
    if (settled) return;
    const bound = await recordedBound();
    if (settled) return; // The process may have exited while the bound was being read.
    const at = now(), target = Math.min(hardDeadlineMs, Math.max(firstEscalationAt, bound?.deadlineMs ?? -Infinity));
    if (target > at) { escalation = arm(escalate, target - at); return; }
    terminated = { pid: child.pid, at: new Date(at).toISOString(), bound: bound ? { deadline: new Date(bound.deadlineMs).toISOString(), source: bound.source, jobId: bound.jobId } : null };
    const windows = platform === 'win32';
    output.write(`H3_CASE_TERMINATED: case process ${child.pid} did not finish its cooperative shutdown within ${bound ? `its recorded bound (${bound.source})` : `the ${graceSeconds} s post-deadline grace`}${target === hardDeadlineMs ? ' capped by the hard deadline' : ''}; ${windows ? 'TerminateProcess of the harness\'s own child PID (its job object takes any owned service still running with it)' : `SIGTERM to the harness's own child PID, SIGKILL in ${killGraceSeconds} s`}.\n`);
    child.kill('SIGTERM');
    if (!windows) kill = arm(() => { if (!settled) { output.write(`H3_CASE_KILLED: case process ${child.pid} survived SIGTERM for ${killGraceSeconds} s; SIGKILL.\n`); child.kill('SIGKILL'); } }, killGraceSeconds * 1000);
  };
  timer = arm(() => {
    if (settled) return;
    expired = true; firstEscalationAt = now() + graceSeconds * 1000;
    output.write(`H3_CASE_TIMEOUT: explicit case deadline exceeded; failure. The case process performs its own owned-service shutdown (worker-advertised drain bound, else ${graceSeconds} s, never past the hard deadline) before the harness terminates its own child PID.\n`);
    escalation = arm(escalate, Math.min(firstEscalationAt, hardDeadlineMs) - now());
  }, timeoutSeconds * 1000);
  try {
    const { code, signal } = await exited;
    // A grandchild that inherited the pipes must not hold the step open after the case process went.
    await Promise.race([closed, new Promise(resolve => setTimeout(resolve, 5000).unref())]);
    assert.ok(!terminated, `case exceeded its ${timeoutSeconds} s deadline and its cooperative shutdown bound; the harness terminated its own case process ${terminated?.pid} (${signal ?? code}); failed, never accepted on resume`);
    assert.ok(!expired, 'case exceeded timeout; failed, never accepted on resume');
    assert.equal(code, 0, 'case process failed');
  } finally { clearTimeout(timer); clearTimeout(escalation); clearTimeout(kill); await new Promise(resolve => output.end(resolve)); }
}
/**
 * The last moment this lane's work may run: the earlier of its persisted 24 h budget and this
 * Actions job's own timeout (from H3_TERMINAL_JOB_STARTED_AT), minus the finalize reserve. The
 * budget's deadline alone (lane start + 86400 s) is never before the job's 1440-minute timeout on a
 * first dispatch, so a bound at it could never fire before Actions killed the job, and left nothing
 * for the always() evidence steps.
 */
export function laneWorkDeadline(budget, { jobStartedAt = process.env.H3_TERMINAL_JOB_STARTED_AT } = {}) {
  const job = jobStartedAt === undefined || jobStartedAt === '' ? NaN : Date.parse(jobStartedAt);
  return Math.min(budget ? Date.parse(budget.deadline) : Infinity, Number.isFinite(job) ? job + ACTIONS_JOB_TIMEOUT_MS : Infinity) - LANE_FINALIZE_RESERVE_MS;
}
/** A case's soft (scenario) and hard (process) deadlines; the gap always fits at least the owned-service shutdown. */
export function caseDeadlines({ timeoutSeconds, now = Date.now(), workDeadline = Infinity }) {
  // The hard deadline is the lane's work deadline: within it, a cancelled job may take the worker's
  // whole advertised stall budget to turn terminal before the case process shuts its service down.
  const hard = workDeadline;
  return { soft: Math.min(now + timeoutSeconds * 1000, hard - CASE_SHUTDOWN_RESERVE_MS), hard };
}
/**
 * The per-step part of an anchor from the API job progress the case transcript retains (both
 * engines post it): "Generating frames — step N/M." is posted when step N COMPLETES (with the job's
 * updatedAt), so a step's time is the gap between consecutive completions. Step 1's gap from the
 * previous message also carries the render-component load, so the per-step time is taken over
 * steps 2..N only — (t(N) - t(first)) / (N - first) — and step 1 lands in the fixed part. The last
 * step's completion is its own "step M/M" when a poll saw it, else the job's next message
 * ("Decoding frames."). Real MLX run 41135700602 reference anchor: steps done at 00:11:45,
 * 00:17:08, 00:22:13, 00:27:18 (311 s/step over steps 2..4) after a ~6 min component load from
 * 00:05:52. Returns null when no generate job reached its last declared step.
 */
export function stepSplitFromProgress(transcript, steps) {
  const entries = Array.isArray(transcript) ? transcript : Array.isArray(transcript?.transcript) ? transcript.transcript : [];
  const jobs = new Map();
  for (const entry of entries) {
    const r = entry?.result;
    if (entry?.method !== 'GET' || !/\/api\/v1\/jobs\//.test(entry.route ?? '') || !r?.id) continue;
    const at = Date.parse(r.updatedAt); if (!Number.isFinite(at)) continue;
    if (!jobs.has(r.id)) jobs.set(r.id, []);
    const match = /\bstep (\d+)\/(\d+)\b/.exec(r.message ?? '');
    jobs.get(r.id).push({ at, step: match && Number(match[2]) === steps ? Number(match[1]) : null });
  }
  let spanMs = 0, spanSteps = 0, measuredJobs = 0;
  for (const events of jobs.values()) {
    const done = new Map(); let last = -1;
    events.forEach((event, i) => { if (event.step !== null) { if (!done.has(event.step)) done.set(event.step, event.at); last = i; } });
    if (last < 0) continue;
    if (!done.has(steps)) { const next = events.slice(last + 1).find(event => event.step === null); if (next) done.set(steps, next.at); }
    const first = Math.min(...done.keys());
    if (!done.has(steps) || first >= steps || done.get(steps) < done.get(first)) continue;
    spanMs += done.get(steps) - done.get(first); spanSteps += steps - first; measuredJobs++;
  }
  return measuredJobs ? { stepMs: spanMs / spanSteps, jobs: measuredJobs } : null;
}
/**
 * The measured cost model of one inline anchor: its wall time split into the per-case fixed part
 * (import, normalization, encoders, component load, step 1, decode) and its per-denoise-step time.
 * The uniform source is the API job progress in the anchor's api-transcript.json
 * (stepSplitFromProgress), present on both engines: the MLX worker logs no per-step lines, and
 * run 41135700602 refused its peer wait because the whole 66 min anchor wall was charged per step.
 * The worker's "minimax-h3: denoise step done" elapsed_ms lines (CUDA) are used only when the
 * transcript has no step progress. Real CUDA run 40903166111: the reference anchor was 2687 s with
 * 4 x ~54 s steps, the prompt anchor 858 s with 4 x ~18 s, so the fixed part dominates and a step
 * count must not scale the whole wall. With neither source the whole wall is attributed to its
 * steps: a pessimistic, labelled basis, never a guess in the optimistic direction.
 */
export function anchorTimingFromLogs({ wallMs, steps, logText = '', transcript }) {
  assert.ok(Number.isFinite(wallMs) && wallMs > 0 && Number.isInteger(steps) && steps > 0, 'measured anchor wall and its declared step count required');
  const progress = transcript === undefined ? null : stepSplitFromProgress(transcript, steps);
  if (progress) return { wallMs, steps, stepMs: progress.stepMs, fixedMs: Math.max(0, wallMs - progress.jobs * steps * progress.stepMs), basis: 'job-progress-step-split (steps 2..N; step 1 and component load in the fixed part)' };
  const stepMs = [];
  for (const line of logText.split('\n')) { try { const event = JSON.parse(line); if (event.message === 'minimax-h3: denoise step done' && Number.isFinite(Number(event.elapsed_ms))) stepMs.push(Number(event.elapsed_ms)); } catch {} }
  if (stepMs.length >= steps) { const perStep = stepMs.slice(-steps).reduce((a, b) => a + b, 0) / steps; return { wallMs, steps, stepMs: perStep, fixedMs: Math.max(0, wallMs - steps * perStep), basis: 'measured-step-split' }; }
  return { wallMs, steps, stepMs: wallMs / steps, fixedMs: 0, basis: 'whole-wall-per-step (no per-step timing logged)' };
}
/** This lane's own anchor timings, read from its retained anchor case directories. */
export async function ownAnchorTimings(p, backend) {
  const { readdir } = await import('node:fs/promises');
  const timings = {};
  for (const [role, index] of [['reference', 1], ['prompt', 15]]) {
    const c = p.cases.find(v => v.backend === backend && v.index === index); assert.ok(c, `${backend} anchor case ${index} missing`);
    const dir = contained(p.output, c.id), row = await json(path.join(dir, 'execution.json')); assert.equal(row.status, 'passed', `${c.id} anchor has not passed`);
    const names = await readdir(dir);
    let logText = '', transcript;
    for (const name of names.filter(name => /^worker-\d+\.log$/.test(name)).sort()) logText += await readFile(path.join(dir, name), 'utf8') + '\n';
    if (names.includes('api-transcript.json')) transcript = await json(path.join(dir, 'api-transcript.json'));
    timings[role] = anchorTimingFromLogs({ wallMs: Date.parse(row.completed) - Date.parse(row.started), steps: c.declaredSourceBindings?.[0]?.sampling?.steps, logText, transcript });
  }
  return timings;
}
/**
 * The measured estimate of one remaining case on this lane: the fixed part of the anchor it shares
 * its model/conditioning family with (the singularity reference family, or the hybrid/independent
 * prompt family) plus its OWN declared step count at that anchor's per-step time. The numeric
 * probes and the cold source-preparation cancel run no denoise; they are charged the reference
 * anchor's fixed part (an import-scale preparation).
 */
export function estimateCaseMs(c, timings) {
  const def = OPERATIONAL_CASE_DEFS.find(v => v.slug === c.slug);
  if (c.kind !== 'full-av') return timings.reference.fixedMs || timings.reference.wallMs;
  const anchor = def?.assetSet === 'singularity' ? timings.reference : timings.prompt;
  const steps = c.declaredSourceBindings?.[0]?.sampling?.steps ?? anchor.steps;
  return anchor.fixedMs + steps * anchor.stepMs;
}
/**
 * The cases this lane still runs after its anchors under either matrix outcome: the SELECTED
 * backend runs every remaining case; the displaced one omits BROAD_MATRIX_CASES (executionCases),
 * so the displaced allocation is what this lane runs regardless of the decision.
 */
export function remainingLaneCases(p, backend, { displaced = false } = {}) {
  return p.cases.filter(c => c.backend === backend && ![1, 15].includes(c.index) && !(displaced && BROAD_MATRIX_CASES.includes(c.slug)));
}
const sumMs = rows => rows.reduce((sum, row) => sum + row.ms, 0);
const hours = ms => `${(ms / 3600000).toFixed(2)} h`;
/**
 * When the peer-anchor wait must give up. Before the peer's anchors arrive the matrix decision is
 * unknown, so the wait reserves only the work this lane runs under EITHER outcome — the displaced
 * allocation — plus one case shutdown reserve: the lane's work deadline minus that. Reserving the
 * selected allocation assumed this lane wins before the peer was measured and refused the MLX
 * lane's wait outright (run 41135700602). Whether the selected allocation fits is decided after the
 * decision, by assertLaneAllocationFits. A lane that cannot fit even its guaranteed cases refuses
 * at once with its own distinct error, never with a wait deadline already in the past.
 */
export function peerAnchorWaitDeadline(p, backend, budget, { jobStartedAt, timings, now = Date.now() } = {}) {
  assert.ok(timings?.reference && timings?.prompt, 'the peer-anchor wait is sized from this lane\'s own measured anchor timings');
  const estimate = cases => cases.map(c => ({ caseId: c.id, ms: Math.round(estimateCaseMs(c, timings)) }));
  const guaranteed = estimate(remainingLaneCases(p, backend, { displaced: true })), selected = estimate(remainingLaneCases(p, backend));
  const guaranteedMs = sumMs(guaranteed), selectedMs = sumMs(selected), work = laneWorkDeadline(budget, { jobStartedAt });
  const deadline = work - guaranteedMs - CASE_SHUTDOWN_RESERVE_MS;
  if (deadline <= now) throw new Error(`adaptive_matrix: this ${backend} lane cannot fit even its guaranteed cases: the ${guaranteed.length} cases it runs under either matrix outcome need an estimated ${hours(guaranteedMs)} plus the ${hours(CASE_SHUTDOWN_RESERVE_MS)} case shutdown reserve, but only ${hours(Math.max(0, work - now))} remain before its work deadline ${new Date(work).toISOString()}; it does not wait for the paired lane's anchors. Estimate basis: reference ${timings.reference.basis}; prompt ${timings.prompt.basis}.`);
  return { deadline, workDeadline: work, guaranteedMs, selectedMs, reserveMs: guaranteedMs + CASE_SHUTDOWN_RESERVE_MS, guaranteedCases: guaranteed.length, selectedCases: selected.length, perCase: selected, basis: { reference: timings.reference.basis, prompt: timings.prompt.basis } };
}
/**
 * After the matrix decision: the allocation the decision gave this lane (executionCases) must fit
 * its work deadline. The displaced allocation always fits when the peer wait ended before its
 * deadline; the selected one may not, and fails here with the numbers instead of running cases
 * into their deadlines.
 */
export function assertLaneAllocationFits(plan, backend, budget, { jobStartedAt, timings, now = Date.now() } = {}) {
  assert.ok(timings?.reference && timings?.prompt, 'the allocation check uses this lane\'s own measured anchor timings');
  const cases = executionCases(plan).filter(c => c.backend === backend && ![1, 15].includes(c.index));
  const ms = sumMs(cases.map(c => ({ ms: Math.round(estimateCaseMs(c, timings)) }))), work = laneWorkDeadline(budget, { jobStartedAt });
  const role = plan.matrixDecision?.status === 'selected' ? (plan.matrixDecision.displacedBackend === backend ? 'displaced' : 'selected') : 'unresolved';
  if (now + ms + CASE_SHUTDOWN_RESERVE_MS > work) throw new Error(`adaptive_matrix: the matrix decision gave this ${backend} lane the ${role} allocation (${cases.length} cases, an estimated ${hours(ms)} plus the ${hours(CASE_SHUTDOWN_RESERVE_MS)} case shutdown reserve), but only ${hours(Math.max(0, work - now))} remain before its work deadline ${new Date(work).toISOString()}; the ${role} allocation does not fit this lane's 24 h budget.`);
  return { role, cases: cases.length, estimatedMs: ms, workDeadline: work, slackMs: work - now - ms - CASE_SHUTDOWN_RESERVE_MS };
}
export async function laneBudget(p,backend,{now=Date.now(),startedAt=process.env.H3_TERMINAL_LANE_STARTED_AT}={}) {
  const filename=contained(p.output,`lane-budget-${backend}.json`),totalSeconds=86400;
  let budget;try{budget=await json(filename);}catch(error){if(error.code!=='ENOENT')throw error;}
  if(!budget){const start=startedAt===undefined?now:Date.parse(startedAt);assert.ok(Number.isFinite(start)&&start<=now,'valid original lane start required');budget={kind:'h3-terminal-lane-budget',backend,sceneworks:p.sceneworks,inference:p.inference,planSha256:digest(p),startedAt:new Date(start).toISOString(),deadline:new Date(start+totalSeconds*1000).toISOString(),totalSeconds};await writeFile(filename,JSON.stringify(budget,null,2)+'\n',{flag:'wx'});}
  assert.equal(budget.backend,backend);assert.equal(budget.planSha256,digest(p),'lane budget cannot be reset by changing the execution plan');assert.equal(budget.totalSeconds,totalSeconds);assert.equal(Date.parse(budget.deadline)-Date.parse(budget.startedAt),totalSeconds*1000);
  const remainingSeconds=Math.floor((Date.parse(budget.deadline)-now)/1000);assert.ok(remainingSeconds>0,'whole terminal lane exceeded its original 24-hour budget; a new dispatch cannot reset it');return {...budget,remainingSeconds};
}
export async function verifyMatrixAdmission(p) {
  if(p.matrixDecision?.status!=='selected')return;
  executionCases(p);
  const proofs=await loadRetainedProofIndex(p);for(const backend of ['mlx','cuda'])assert.ok(proofs.some(proof=>proof.kind==='cheap-causal-witness'&&proof.backend===backend&&proof.surfaceEvidence),'cannot omit real matrix cases before both actual encoded-native witnesses have passed');
  const anchors=Array.isArray(p.matrixAnchors)?p.matrixAnchors:Object.values(p.matrixAnchors).flat();
  // A declared prior decision's anchors were measured at ITS SceneWorks source, recorded with the
  // SHA difference to this plan; everything else about them (pin, receipt hashes, wall time) holds.
  if(p.priorMatrixDecision){assert.equal(p.priorMatrixDecision.kind,PRIOR_DECISION_KIND);sha40(p.priorMatrixDecision.sourceSha);assert.deepEqual(p.priorMatrixDecision.decision,p.matrixDecision,'prior decision record differs from the plan decision');assert.equal(p.priorMatrixDecision.sourceShaDifference?.from,p.priorMatrixDecision.sourceSha);assert.equal(p.priorMatrixDecision.sourceShaDifference?.to,p.sceneworks);assert.ok(Array.isArray(p.priorMatrixDecision.sourceShaDifference.files));}
  // A recorded inference pin change: the anchors ran at the prior pin, this plan at a descendant.
  const inferenceChange=p.priorMatrixDecision?.inferenceChange;
  if(inferenceChange!==undefined){sha40(inferenceChange?.prior);assert.equal(inferenceChange.own,p.inference,'recorded inference change does not end at this plan\'s pin');assert.notEqual(inferenceChange.prior,inferenceChange.own);assert.equal(inferenceChange.descends,true,'an adopted inference change must descend');assert.ok(Array.isArray(inferenceChange.firstParentLog)&&inferenceChange.firstParentLog.length>0,'recorded inference change carries its first-parent log');}
  const anchorSha=p.priorMatrixDecision?.sourceSha??p.sceneworks,anchorPin=inferenceChange?.prior??p.inference;
  for(const anchor of anchors){sha64(anchor.receiptInput?.sha256);assert.equal(await hashFile(anchor.receiptInput.path),anchor.receiptInput.sha256);const row=await json(anchor.receiptInput.path);assert.equal(row.status,'passed');assert.equal(row.caseId,anchor.caseId);assert.equal(row.sceneworks,anchorSha);assert.equal(row.inference,anchorPin);assert.ok(row.runId&&row.runAttempt&&row.verified?.files?.length);assert.equal(Date.parse(row.completed)-Date.parse(row.started),anchor.wallMs,'anchor must be measured from the actual inline execution, never an estimate');assert.equal(anchor.sourceSha,anchorSha);assert.equal(anchor.pinSha,anchorPin);}
}
// ---------------------------------------------------------------------------
// Per-case model storage (sc-26691). Each real case's owned service writes its own import copy, a
// normalized bundle and an assembly companion (~65 GiB for one 31.7 GiB checkpoint), and a run
// ran E: out of space after 5–6 cases. Once a case is recorded PASSED — evidence and receipt
// hashes retained — exactly that case's own model copies are removed, inside this run's root.
export const CASE_FREE_SPACE_HEADROOM_BYTES = 16 * 2 ** 30;
const GIB = bytes => (bytes / 2 ** 30).toFixed(1);
/** The owned service root of one case: `<output>/services/<case id>`, never anything wider. */
function caseServiceRoot(p, c) { return contained(contained(p.output, 'services'), c.id); }
/** The directories a passed case's reclaim may remove — all strictly below its own service root. */
export async function caseReclaimTargets(p, c, { readdirImpl } = {}) {
  const { readdir } = await import('node:fs/promises');
  const root = caseServiceRoot(p, c), targets = [contained(root, 'data/models/imports'), contained(root, 'data/models/resolved')];
  const assemblies = contained(root, 'data/cache/minimax-h3-assemblies');
  let entries = [];
  try { entries = await (readdirImpl ?? readdir)(assemblies, { withFileTypes: true }); } catch (error) { if (error.code !== 'ENOENT') throw error; }
  // Both assembly task paths: `transformer` (hard links on Windows for a base partition, but a FULL
  // private copy for hybrid cases, 20-40 GB each) and `transformer_ref`. Each is walked without
  // following links, so a hard link only drops its own name and a symlink is unlinked as itself.
  for (const entry of entries) if (entry.isDirectory()) for (const task of ['transformer', 'transformer_ref']) targets.push(contained(contained(assemblies, entry.name), task));
  return { root, targets };
}
/** Refuse a case before any work when the run volume cannot hold its copies (2× checkpoint + headroom). */
export async function assertCaseFreeSpace(p, c, { statfsImpl, statImpl } = {}) {
  const checkpoint = c.inputs?.find(i => i.role === 'checkpoint');
  if (!checkpoint || !c.runtime?.scenario) return null;
  const { statfs } = await import('node:fs/promises');
  const bytes = (await (statImpl ?? stat)(checkpoint.path)).size, fs = await (statfsImpl ?? statfs)(p.output);
  const free = Number(fs.bavail) * Number(fs.bsize), need = 2 * bytes + CASE_FREE_SPACE_HEADROOM_BYTES;
  assert.ok(free >= need, `insufficient free space for ${c.id}: ${GIB(free)} GiB free on the run volume, need >= ${GIB(need)} GiB (2 x checkpoint ${GIB(bytes)} GiB + ${GIB(CASE_FREE_SPACE_HEADROOM_BYTES)} GiB headroom). Passed cases' own model copies are already reclaimed; free space outside this run, never by deleting staging or the shared cache.`);
  return { free, need };
}
/** The retained reclaim record for a case, bound to its passed execution receipt, or null. */
export async function caseStorageReclaim(p, c, dir) {
  let record;
  try { record = await json(path.join(dir, 'storage-reclaim.json')); } catch (error) { if (error.code === 'ENOENT') return null; throw error; }
  assert.equal(record.kind, 'case-storage-reclaim'); assert.equal(record.caseId, c.id);
  const execution = path.join(dir, 'execution.json');
  assert.equal(await hashFile(execution), record.executionSha256, 'storage reclaim record is not bound to this passed execution');
  assert.equal((await json(execution)).status, 'passed');
  const { root } = await caseReclaimTargets(p, c);
  const removed = new Map(record.preparedFiles.map(f => [stripVerbatim(f.path), f.sha256]));
  return {
    record,
    /** True only for a recorded, confined prepared file that is actually gone; a file still on disk is re-hashed as usual. */
    async removedFile(input) {
      const lexical = stripVerbatim(input.path);
      if (removed.get(lexical) !== input.sha256) return false;
      const rel = path.relative(root, path.resolve(lexical));
      assert.ok(rel !== '' && !rel.startsWith('..') && !path.isAbsolute(rel), 'reclaimed prepared source outside its case service root');
      assert.ok(record.removed.some(target => { const r = path.relative(target, path.resolve(lexical)); return r !== '' && !r.startsWith('..') && !path.isAbsolute(r); }), 'prepared source was not below a reclaimed directory');
      try { await stat(lexical); return false; } catch (error) { if (error.code !== 'ENOENT') throw error; }
      return true;
    },
  };
}
// Assembly task paths are links, not copies: Unix stages each `minimax-h3-assemblies/<key>/{transformer,
// transformer_ref}` as ONE directory symlink (provenance.rs `stage_h3_component_with_receipts`),
// Windows as a real directory of per-file hard links. On macOS a Ref2VA case's transformer_ref is a
// symlink to its own `data/models/resolved/.../bundle`; another partition points it at the resident
// companion in the service's HF hub. The reclaim therefore never follows a link: every entry is
// classified by lstat, a link (symlink or junction) is unlinked as itself, and whatever it points at
// is reclaimed only when that is ITSELF a reclaim target. A hard link is a plain file name; unlinking
// it never removes the other names of the same bytes.
const RECLAIM_KINDS = ['file', 'dir', 'link'];
function reclaimEntryKind(info) {
  if (info.isSymbolicLink()) return 'link';
  if (info.isFile()) return 'file';
  if (info.isDirectory()) return 'dir';
  return info.isSocket() ? 'socket' : info.isFIFO() ? 'fifo' : info.isBlockDevice() ? 'block device' : info.isCharacterDevice() ? 'character device' : 'unknown';
}
/** Plan a target's removal by an lstat walk: refuses any unexpected type BEFORE anything is removed. */
async function planReclaimTree(target, root, fsImpl) {
  const links = [];
  const walk = async entry => {
    const kind = reclaimEntryKind(await fsImpl.lstat(entry));
    assert.ok(RECLAIM_KINDS.includes(kind), `reclaim refuses an unexpected ${kind} at ${entry}; nothing was removed`);
    if (kind === 'link') {
      const pointsAt = path.resolve(path.dirname(entry), await fsImpl.readlink(entry)), rel = path.relative(root, pointsAt);
      links.push({ path: entry, target: pointsAt, targetInsideServiceRoot: rel !== '' && !rel.startsWith('..') && !path.isAbsolute(rel) });
    } else if (kind === 'dir') for (const name of await fsImpl.readdir(entry)) await walk(path.join(entry, name));
  };
  await walk(target);
  return links;
}
/** Remove a tree without ever following a link; each entry is re-classified at removal time. */
export async function removeTreeNoFollow(target, fsImpl) {
  const kind = reclaimEntryKind(await fsImpl.lstat(target));
  if (kind === 'link') {
    // A Windows directory symlink or junction may need rmdir; either way only the link goes.
    try { await fsImpl.unlink(target); } catch (error) { if (!['EPERM', 'EISDIR'].includes(error.code)) throw error; await fsImpl.rmdir(target); }
  } else if (kind === 'file') await fsImpl.unlink(target);
  else if (kind === 'dir') { for (const name of await fsImpl.readdir(target)) await removeTreeNoFollow(path.join(target, name), fsImpl); await fsImpl.rmdir(target); }
  else throw new Error(`reclaim refuses an unexpected ${kind} at ${target}`);
}
/** Remove a PASSED case's own model copies, recording what went and the hashes it was verified at. */
export async function reclaimCaseModelStorage(p, c, dir, { removeImpl, fsOverrides } = {}) {
  // fsOverrides is a unit seam for entry types a host filesystem cannot create (a Windows socket).
  const fsImpl = { ...(await import('node:fs/promises')), ...fsOverrides };
  // Only ever this run's own private root: on Actions the output root is `<run>-<attempt>-...`.
  if (process.env.GITHUB_RUN_ID) assert.ok(path.basename(p.output).startsWith(`${process.env.GITHUB_RUN_ID}-${process.env.GITHUB_RUN_ATTEMPT}-`), 'storage reclaim is confined to this run\'s own private root');
  const { root, targets } = await caseReclaimTargets(p, c);
  try { await fsImpl.lstat(root); } catch (error) { if (error.code === 'ENOENT') return null; throw error; }
  const execution = path.join(dir, 'execution.json'), receipt = await json(execution);
  assert.equal(receipt.status, 'passed', 'only a recorded passed case is reclaimed');
  const realRoot = await realpath(root), present = [], links = [];
  for (const target of targets) {
    try { await fsImpl.lstat(target); } catch (error) { if (error.code === 'ENOENT') continue; throw error; }
    // The target itself may be a link (it is unlinked, never followed), but no directory between
    // the service root and it may be: its real parent must be exactly its lexical parent.
    const lexicalParent = path.relative(root, path.dirname(target)), realParent = path.relative(realRoot, await realpath(path.dirname(target)));
    assert.ok(lexicalParent !== '' && !lexicalParent.startsWith('..') && !path.isAbsolute(lexicalParent), 'reclaim target escapes the case service root');
    assert.equal(realParent, lexicalParent, `reclaim target escapes the case service root through a linked parent: ${target}`);
    links.push(...await planReclaimTree(target, root, fsImpl));
    present.push(target);
  }
  const remove = removeImpl ?? (target => removeTreeNoFollow(target, fsImpl));
  // A record already retained (an interrupted reclaim, or a resumed passed case): finish removing
  // exactly what it names, never anything it does not.
  const prior = await caseStorageReclaim(p, c, dir);
  if (prior) {
    for (const target of present) assert.ok(prior.record.removed.includes(target), 'reclaim target is not named by the retained reclaim record');
    for (const target of present) await remove(target);
    return prior.record;
  }
  const below = (base, file) => { const r = path.relative(base, path.resolve(stripVerbatim(file))); return r !== '' && !r.startsWith('..') && !path.isAbsolute(r); };
  const e = await json(contained(dir, c.evidence)), events = [e.loadEvent];
  try { for (const binding of (await json(path.join(dir, 'source-job-output.json'))).bindings ?? []) events.push(binding.event); } catch (error) { if (error.code !== 'ENOENT') throw error; }
  const preparedFiles = [];
  for (const event of events.filter(Boolean)) for (const s of normalizeLoadEvent(event).prepared_sources) if (present.some(t => below(t, s.path)) && !preparedFiles.some(f => f.path === s.path)) preparedFiles.push({ path: s.path, sha256: s.sha256 });
  const record = { kind: 'case-storage-reclaim', caseId: c.id, executionSha256: await hashFile(execution), serviceRoot: root, removed: present, links, preparedFiles, reclaimedAt: new Date().toISOString(), meaning: 'This passed case\'s own import copy, normalized bundle and assembly task directories (transformer, transformer_ref) were removed after its evidence and receipt hashes were recorded; re-validation holds each removed prepared file to the hash recorded here. Each link was unlinked as itself; its target was never followed or removed through the link.' };
  await writeFile(path.join(dir, 'storage-reclaim.json'), JSON.stringify(record, null, 2) + '\n', { flag: 'wx' });
  for (const target of present) await remove(target);
  return record;
}
/**
 * Reclaim after a recorded PASS. A reclaim failure never fails the case or the lane by itself: the
 * receipt stays PASSED, the failure is recorded in `storage-reclaim-failure.json` and annotated, and a
 * resume retries it. The space is gated where it is actually needed: the next case's
 * `assertCaseFreeSpace` (2x checkpoint + headroom) refuses before any work when the unreclaimed copies
 * leave too little room, so the run volume is never exhausted silently.
 */
export async function reclaimPassedCaseStorage(p, c, dir, options = {}) {
  try { return { reclaimed: await reclaimCaseModelStorage(p, c, dir, options) }; }
  catch (error) {
    let executionSha256 = null; try { executionSha256 = await hashFile(path.join(dir, 'execution.json')); } catch {}
    let recordWritten = false; try { await stat(path.join(dir, 'storage-reclaim.json')); recordWritten = true; } catch {}
    const failure = { kind: 'case-storage-reclaim-failure', caseId: c.id, executionSha256, error: error.message, recordWritten, failedAt: new Date().toISOString(), meaning: 'The case PASSED and its evidence is intact; only the per-case storage reclaim failed. Its copies stay on the run volume; the next case\'s free-space preflight refuses if that room is needed, and a resume retries the reclaim.' };
    await writeFile(path.join(dir, 'storage-reclaim-failure.json'), JSON.stringify(failure, null, 2) + '\n');
    const message = `storage reclaim failed after ${c.id} PASSED (the case stays passed; the next case's free-space preflight gates the room): ${error.message}`;
    console.error(process.env.GITHUB_ACTIONS === 'true' ? `::warning title=H3 case storage reclaim failed::${message}` : `H3_STORAGE_RECLAIM_FAILED: ${message}`);
    return { failed: failure };
  }
}
export async function runCase(p, id, root, inferenceRoot) {
  assert.notEqual(p.proof_kind, 'unit_fake', 'unit_fake plan is not campaign authorization');
  assert.notEqual(p.preparationState,'awaiting-inline-assets','reduced plan incomplete: inline assets and full staging receipt must bind before execution');
  assert.equal(process.env.GITHUB_ACTIONS, 'true', 'native campaign execution is Actions-only');
  assert.equal(process.env.H3_TERMINAL_AUTHORIZED_PAIR, `${p.sceneworks}:${p.inference}`, 'explicit final pair authorization required');
  validatePlan(p); await sourcePair(p, root, inferenceRoot);
  const c = executionCases(p).find(c => c.id === id); assert.ok(c, 'unknown or intentionally omitted operational case');
  if (c.backend === 'mlx') assertExpectedRunner({ backend: 'mlx' });
  else assert.equal(process.platform, 'win32');
  // Every case write lands below the output root, which must be on the work root, never the weights volume.
  assertWritePathOffWeights(p.output, { what: 'case output root' });
  // A lane running on a declared prior decision runs only the subset that decision admitted.
  if (p.priorMatrixDecision) assert.ok(p.priorMatrixDecision.subsetCaseIds.includes(id), `${id} is not in the declared prior-decision subset`);
  await verifyMatrixAdmission(p);
  const budget=p.inventory==='reduced-v1'?await laneBudget(p,c.backend):null;
  // The soft deadline ends the scenario; the hard one leaves the case process room for its own
  // owned-service shutdown and bounds runProcess. Both stay inside the lane budget AND the job timeout.
  const {soft:caseDeadline,hard:caseHardDeadline}=caseDeadlines({timeoutSeconds:c.timeoutSeconds,workDeadline:laneWorkDeadline(budget)});
  await verifyCaseInputs(p,c, await allowedInputRoots(p, root, inferenceRoot));
  assert.ok(Date.now()<caseDeadline,'single-case timeout expired during input validation');
  const dir = contained(p.output, c.id); await mkdir(dir, { recursive: true });
  const identity = { planSha256: digest(p), caseId: id, command: c.command, sceneworks: p.sceneworks, inference: p.inference, runId: process.env.GITHUB_RUN_ID, runAttempt: process.env.GITHUB_RUN_ATTEMPT, responsibleTask: p.responsibleTask, timeoutSeconds: c.timeoutSeconds, ...(budget?{laneBudget:{startedAt:budget.startedAt,deadline:budget.deadline,totalSeconds:budget.totalSeconds}}:{}), nextAuthorizedAction: p.nextAuthorizedAction };
  const statePath = path.join(dir, 'execution.json');
  let previous;
  try { previous = await json(statePath); } catch (e) { if (e.code !== 'ENOENT') throw e; }
  if (previous) {
    assert.equal(previous.planSha256, identity.planSha256, 'resume plan drift');
    assert.equal(previous.status, 'passed', 'interrupted/failed case requires a new output directory, not silent overwrite');
    const verified = await validateEvidence(p, c, dir, await readFile(path.join(dir, 'process.log'), 'utf8'));
    assert.deepEqual(verified, previous.verified, 'resume evidence drift');
    await reclaimPassedCaseStorage(p, c, dir);
    return previous;
  }
  await assertCaseFreeSpace(p, c);
  let passed;
  const started=new Date().toISOString();
  await save(statePath, { ...identity, status: 'running', started });
  try {
    if (c.group === 'artifact') await save(path.join(dir, 'source-catalog.json'), await fetchFrozenCatalog(c));
    const options = { cwd: root, env: { ...process.env, H3_CASE_DIR: dir, H3_CASE_ID: id, H3_INFERENCE_ROOT: inferenceRoot, H3_TIMEOUT_SECONDS: String(Math.max(1,Math.floor((caseDeadline-Date.now())/1000))), H3_CASE_DEADLINE_MS:String(caseDeadline), H3_CASE_HARD_DEADLINE_MS:String(caseHardDeadline) }, timeoutSeconds: Math.max(1,Math.floor((caseDeadline-Date.now())/1000)), shutdownBoundPath: path.join(dir, CASE_SHUTDOWN_BOUND_FILE), hardDeadlineMs: caseHardDeadline };
    if (c.group === 'numeric' && c.kind!=='actual-artifact-probe' && c.numericProof?.kind !== 'native-pinned-fixture') {
      await runProcess(c.referenceCommand, { ...options, logPath: path.join(dir, 'reference.log') });
      await save(path.join(dir, 'reference-execution.json'), { command: c.referenceCommand, revision: c.referenceRevision, outputSha256: await hashFile(contained(dir, c.referenceOutput)) });
    }
    let command = c.command;
    if (c.kind==='actual-artifact-probe' || c.runtime?.scenario || c.numericProof?.kind === 'native-pinned-fixture' || c.fixtureProof?.kind === 'source-bound-assertions') {
      const adapterPlan = path.join(dir, 'adapter-plan.json'); await save(adapterPlan, p);
      command = [process.execPath, path.join(root, 'scripts/h3-finetune-terminal-runtime.mjs'), c.kind==='actual-artifact-probe' ? 'actual-artifact-probe' : c.numericProof?.kind === 'native-pinned-fixture' ? 'numeric' : c.fixtureProof?.kind === 'source-bound-assertions' ? 'fixture' : 'api', adapterPlan, id, root, inferenceRoot];
      await save(path.join(dir, 'adapter-command.json'), { command, responsibleTask: p.responsibleTask });
    }
    await runProcess(command, { ...options, logPath: path.join(dir, 'process.log') });
    await sourcePair(p, root, inferenceRoot); await verifyCaseInputs(p,c, await allowedInputRoots(p, root, inferenceRoot));
    const verified = await validateEvidence(p, c, dir, await readFile(path.join(dir, 'process.log'), 'utf8'));
    const receipt = { ...identity, started, status: 'passed', completed: new Date().toISOString(), verified };
    await save(statePath, receipt);
    passed = receipt;
  } catch (error) { await save(statePath, { ...identity, status: 'failed', error: error.message }); throw error; }
  // Outside the try: a reclaim failure must never rewrite a recorded PASSED case as failed, and it
  // is recorded rather than failing the lane (see reclaimPassedCaseStorage).
  await reclaimPassedCaseStorage(p, c, dir);
  return passed;
}
export function validateDelivery(p) {
  const d = p.delivery;
  assert.ok(d, 'missing integrated delivery records');
  const link = v => assert.match(v ?? '', /^https:\/\//);
  assert.ok(Array.isArray(d.requiredCI) && d.requiredCI.length > 0);
  for (const check of d.requiredCI) { assert.ok([p.sceneworks, p.inference].includes(check.headSha), 'CI source mismatch'); assert.equal(check.conclusion, 'success'); link(check.url); }
  // The combined epic/production review precedes the permanent pin, so its source
  // pair need not be the later stationary campaign pair. Bind any intervening delta
  // to the focused final-pair review instead of demanding a second whole-branch review.
  const review = d.featureEndReview;
  sha40(review?.sceneworks); sha40(review?.inference);
  assert.equal(review.scope, 'epic-requirements-and-production-delta');
  assert.equal(review.unresolvedFindings, 0); link(review.url);
  if (review.sceneworks !== p.sceneworks || review.inference !== p.inference || d.lateDeltaReview) {
    const late = d.lateDeltaReview;
    assert.ok(late, 'changed reviewed pair requires focused late-delta review');
    assert.equal(late.scope, 'late-pin-generated-repair-delta');
    assert.equal(late.baseSceneworks, review.sceneworks); assert.equal(late.baseInference, review.inference);
    assert.equal(late.sceneworks, p.sceneworks); assert.equal(late.inference, p.inference);
    assert.equal(late.unresolvedFindings, 0); link(late.url);
  }
  assert.equal(d.inferenceMain?.sha, p.inference); link(d.inferenceMain.url);
  sha40(d.sceneworksMain?.sha); assert.equal(d.sceneworksMain.sourceCommit, p.sceneworks); assert.equal(d.sceneworksMain.inferencePin, p.inference); link(d.sceneworksMain.url);
  assert.ok(Array.isArray(d.shortcutReadbacks) && d.shortcutReadbacks.some(r => r.id === 26679) && d.shortcutReadbacks.some(r => r.id === 26691));
  for (const r of d.shortcutReadbacks) { assert.ok(r.observedState && r.readAt); link(r.url); }
  assert.ok(Array.isArray(d.limitations) && d.limitations.length === 0, 'unresolved limitations are not a pass');
  // These are recorded readbacks, not an authorization to merge or mutate the tracker.
}
export function validateBackendReadback(p, backend, r, { allowUnitFake = false } = {}) {
  assert.equal(r.kind, 'backend-content-readback');
  assert.ok(r.proof_kind === 'campaign_content_reverified' || (allowUnitFake && r.proof_kind === 'unit_fake'), 'unit_fake readback is not campaign evidence');
  assert.equal(r.backend, backend); validatePlan(r.plan); if (!allowUnitFake) assert.notEqual(r.plan.proof_kind, 'unit_fake');
  assert.equal(r.plan.sceneworks, p.sceneworks); assert.equal(r.plan.inference, p.inference); assert.deepEqual(r.plan.source, p.source);
  assert.equal(r.planSha256, digest(r.plan)); assert.ok(r.verificationRunId && r.verificationRunAttempt);
  const expected = executionCases(r.plan).filter(c => c.backend === backend);
  assert.equal(r.cases.length, expected.length); assert.equal(new Set(r.cases.map(c => c.id)).size, expected.length);
  for (const c of expected) {
    const row = r.cases.find(v => v.id === c.id), planned = r.plan.cases.find(v => v.id === c.id);
    assert.ok(row && row.runId && row.runAttempt && row.verified?.files?.length); sha64(row.executionSha256);
    assert.deepEqual(row.sourceInputs, planned.inputs); assert.equal(row.planSha256, r.planSha256);
  }
  return r;
}
export async function backendComplete(p, backend) {
  const selected = executionCases(p).filter(v => v.backend === backend); assert.ok(selected.length);
  for (const c of selected) {
    let r; try { r = await json(path.join(contained(p.output, c.id), 'execution.json')); } catch (error) { if (error.code === 'ENOENT') return false; throw error; }
    if (r.status !== 'passed' || r.planSha256 !== digest(p)) return false;
  }
  return true;
}
export async function verifyBackend(p, backend, root, inferenceRoot) {
  assert.notEqual(p.preparationState,'awaiting-inline-assets','cannot verify an unbound inline-asset plan');
  validatePlan(p); await verifyMatrixAdmission(p); const { authorized } = await import('./h3-finetune-terminal-runtime.mjs');
  const selected = executionCases(p).filter(c => c.backend === backend); assert.ok(selected.length); authorized(p, selected[0]);
  await sourcePair(p, root, inferenceRoot); const cases = [];
  for (const c of selected) {
    await verifyCaseInputs(p,c, await allowedInputRoots(p, root, inferenceRoot)); const dir = contained(p.output, c.id), executionPath = path.join(dir, 'execution.json'), r = await json(executionPath);
    assert.equal(r.status, 'passed'); assert.equal(r.planSha256, digest(p)); assert.ok(r.runId && r.runAttempt);
    const verified = await validateEvidence(p, c, dir, await readFile(path.join(dir, 'process.log'), 'utf8'));
    assert.deepEqual(verified, r.verified);
    cases.push({ id: c.id, runId: r.runId, runAttempt: r.runAttempt, planSha256: r.planSha256, executionSha256: await hashFile(executionPath), sourceInputs: c.inputs, verified });
  }
  await sourcePair(p, root, inferenceRoot);
  const r = { kind: 'backend-content-readback', proof_kind: 'campaign_content_reverified', backend, plan: p, planSha256: digest(p), verificationRunId: process.env.GITHUB_RUN_ID, verificationRunAttempt: process.env.GITHUB_RUN_ATTEMPT, readAt: new Date().toISOString(), cases };
  if(p.inventory==='reduced-v1'){const {verifyReducedControls}=await import('./h3-finetune-terminal-runtime.mjs');r.crossCaseControls=await verifyReducedControls(p,backend);r.coverage=await reducedCoverageReport(p,cases.map(row=>({c:p.cases.find(c=>c.id===row.id),row,dir:contained(p.output,row.id)})),await loadRetainedProofIndex(p));}
  validateBackendReadback(p, backend, r);
  const filename = path.join(p.output, `backend-readback-${backend}.json`);
  try { await writeFile(filename, JSON.stringify(r, null, 2) + '\n', { flag: 'wx' }); }
  catch (error) { if (error.code !== 'EEXIST') throw error; const previous = validateBackendReadback(p, backend, await json(filename)); assert.deepEqual(previous.cases, r.cases); return { path: filename, readback: previous }; }
  return { path: filename, readback: r };
}
export async function verifyPortableCase(p, c, dir, row) {
  assert.equal(await hashFile(path.join(dir, 'execution.json')), row.executionSha256, 'downloaded execution record differs from backend readback');
  const execution = await json(path.join(dir, 'execution.json')); assert.equal(execution.status, 'passed'); assert.equal(execution.planSha256, row.planSha256); assert.equal(execution.runId, row.runId); assert.equal(execution.runAttempt, row.runAttempt); assert.deepEqual(execution.verified, row.verified);
  if(c.kind==='actual-artifact-probe'){const {verifyActualArtifactProbe}=await import('./h3-finetune-terminal-artifact-probe.mjs');return verifyActualArtifactProbe(p,c,dir,{contentReadback:false});}
  const v = row.verified, log = await readFile(path.join(dir, 'process.log'), 'utf8');
  assert.equal(createHash('sha256').update(log).digest('hex'), v.processLogSha256);
  const e = await json(contained(dir, c.evidence)); assert.equal(e.status, 'executed'); assert.notEqual(e.proof_kind, 'unit_fake');
  assert.deepEqual([e.sceneworks, e.inference], [p.sceneworks, p.inference]); assert.equal(e.caseId, c.id); assert.equal(e.backend, c.backend);
  assert.equal(await hashFile(contained(dir, c.evidence)), v.evidenceSha256);
  for (const file of v.files) assert.equal(await hashFile(contained(dir, file.path)), file.sha256, 'downloaded supporting evidence drift');
  if (e.av) { const media = await decodeAV(contained(dir, e.av)); if (v.av) assert.equal(media.sha256, v.av.sha256); }
  if (c.group === 'artifact') verifyFrozenArtifact(c, await json(contained(dir, 'source-catalog.json')));
  if (e.runtimeBindings) {
    const { verifyAPIBindings } = await import('./h3-finetune-terminal-runtime.mjs');
    assert.deepEqual(await verifyAPIBindings(p, c, dir, decodeAV, decodedDelta, { contentReadback: true }), v.runtime);
  } else if (c.group === 'capability') {
    await decodeAV(contained(dir, e.control.av));
    assert.ok(await decodedDelta(contained(dir, e.av), contained(dir, e.control.av), c.controlStream) >= c.minimumControlDelta);
  }
  if (c.group === 'numeric' && c.numericProof?.kind === 'native-pinned-fixture') {
    const { validateComparisonProof } = await import('./h3-finetune-terminal-runtime.mjs');
    const proof = await json(contained(dir, e.nativeComparison)); let actual = '';
    for (const run of proof.runs) actual += await readFile(contained(dir, run.log), 'utf8') + '\n';
    assert.deepEqual(validateComparisonProof(c, proof, actual), v.numeric);
  } else if (c.group === 'numeric') compareNumeric(await json(contained(dir, e.numeric.candidate)), await json(contained(dir, e.numeric.reference)), c.tolerance);
  else if (e.apiTranscript) { const t = await json(contained(dir, e.apiTranscript)); assert.equal(t.caseId, c.id); const a = t.transcript.filter(r => r.assertion); assert.ok(a.length); for (const item of a) assertRecordedAssertion(item); assert.ok(log.includes(`H3_API_ASSERTIONS_EXECUTED=${a.length}`)); }
  else if (!['artifact','capability'].includes(c.group)) executedTests(log);
  if (isSourceCancelCase(c)) {
    const { verifyGenerationSourcePrepCancel } = await import('./h3-finetune-terminal-runtime.mjs');
    assert.deepEqual(await verifyGenerationSourcePrepCancel(p, c, dir, { contentReadback: true, receiptName: e.sourceCancelReceipt }), v.sourceCancel);
  }
  return { id: c.id, inputContentReverifiedOn: c.backend, evidenceReverifiedLocally: true };
}
export async function loadRetainedProofIndex(p) {
  const proofs=[];
  for(const proof of p.proofIndex??[]){
    assert.ok(proof.receiptInput&&proof.logInputs?.length,'retained proof needs a hash-bound receipt and actual execution logs');
    for(const input of [proof.receiptInput,...proof.logInputs]){sha64(input.sha256);assert.equal(await hashFile(input.path),input.sha256,'retained proof content changed');}
    assert.ok(typeof proof.claim==='string'&&proof.claim.length>10&&Array.isArray(proof.limitations),'retained proof must state its exact claim and limitations');
    const {fixtureBindings}=await import('./h3-finetune-terminal-cases.mjs');
    for(const id of proof.catalogIds){const [,group,...suffix]=id.split('.');const check=suffix.join('.'),selector=group==='numeric'&&check==='tensor-mapping'?'minimax_h3_codec::tests::actual_native_bytes_normalize_through_persisted_plan_and_shared_cache_in_all_precisions':fixtureBindings[group]?.[check]?.[2];if(proof.kind!=='cheap-causal-witness')assert.ok(selector&&proof.testSelectors.includes(selector),`no specific retained CPU/API selector authority for ${id}; leave it UNPROVEN`);}
    const receipt=await json(proof.receiptInput.path);assert.notEqual(receipt.proof_kind,'unit_fake');
    assert.ok(receipt.status==='passed'||receipt.job_conclusion==='success','retained proof did not pass');
    assert.equal(receipt.sourceSha??receipt.source,proof.sourceSha,'retained source receipt mismatch');
    assert.equal(proof.sourceSha,proof.repository==='sceneworks'?p.sceneworks:(p.nativeEvidence?.sha??p.inference),'retained proof must identify the executed paired source');
    const logs=(await Promise.all(proof.logInputs.map(i=>readFile(i.path,'utf8')))).join('\n');
    for(const selector of proof.testSelectors){const exact=logs.split('\n').some(line=>line.trim()===`test ${selector} ... ok`),named=logs.includes(`test ${selector} ...`)&&(receipt.executed_names?.includes(selector)||receipt.cases?.some(c=>c.name===selector&&c.exitCode===0&&c.command.includes('--exact')));assert.ok(exact||named,'retained selector has not actually passed');}
    const surfaceEvidence=proof.kind==='cheap-causal-witness'?validateNativeWitnessMarkers(logs,{backend:proof.backend,testSelectors:proof.testSelectors,adapters:proof.adapterStack===true}):undefined;
    assert.ok(executedTests(logs)>0,'no actual native/CPU test completion');
    assert.ok(!/test result: FAILED|[1-9]\d* failed;|[1-9]\d* ignored;/.test(logs),'failed or ignored native execution is not proof');
    proofs.push({...proof,...(surfaceEvidence?{surfaceEvidence}:{})});
  }
  return proofs;
}
// sc-26691: each conditioning asset in an anchor recipe carries the AUTHORED source identity the
// bootstrap recorded on its plan input (casebook ffmpeg recipe, or pinned dataset row). Every lane
// renders the bytes with its own host ffmpeg, so the matrix compares this identity (see
// matrixComparableRecipe) and keeps the byte sha256 as per-backend evidence. Fails closed: an asset
// without a recorded identity, or bytes claimed by two different identities, is refused.
export function attachConditioningSources(recipe,inputs=[]) {
  const out=structuredClone(recipe);
  const attach=(entry,label)=>{
    if(typeof entry==='string')return entry;
    const matches=inputs.filter(input=>input.sha256===entry?.sha256&&typeof input.role==='string'&&input.role.startsWith('conditioning-'));
    assert.ok(matches.length&&matches.every(input=>input.source&&typeof input.source==='object'),`anchor conditioning ${label} (sha256 ${entry?.sha256}) has no authored source identity on its plan input; host-rendered bytes are never compared across backends`);
    assert.equal(new Set(matches.map(input=>JSON.stringify(input.source))).size,1,`anchor conditioning ${label} bytes are claimed by two different source identities`);
    return {...entry,source:structuredClone(matches[0].source)};
  };
  for(const field of MATRIX_CONDITIONING_FIELDS)if(out[field]!==undefined)out[field]=Array.isArray(out[field])?out[field].map((entry,index)=>attach(entry,`${field}[${index}]`)):attach(out[field],field);
  return out;
}
export async function writeInlineAnchorBundle(p,backend) {
  const {normalizedControlRequest}=await import('./h3-finetune-terminal-runtime.mjs');
  const directory=contained(p.output,`inline-anchor-bundle-${backend}`);await mkdir(directory);
  const files=[],anchors=[],proofs=[];
  const copy=async(input,name)=>{const destination=contained(directory,name);await copyFile(input.path,destination);assert.equal(await hashFile(destination),input.sha256);files.push({path:name,sha256:input.sha256});return {path:name,sha256:input.sha256};};
  for(const c of p.cases.filter(c=>c.backend===backend&&[1,15].includes(c.index))){
    const dir=contained(p.output,c.id),executionPath=path.join(dir,'execution.json'),row=await json(executionPath);assert.equal(row.status,'passed');assert.equal(row.planSha256,digest(p));assert.ok(row.runId&&row.runAttempt);
    const e=await json(contained(dir,c.evidence)),bundle=await json(path.join(dir,'source-job-output.json')),binding=bundle.bindings[0],request=bundle.requests.find(v=>v.route==='/api/v1/video/jobs')?.request;
    const normalized=normalizedControlRequest(request,{conditioningBindings:bundle.conditioningBindings,runtimeIdentity:binding.runtimeIdentity,declaredSourceBindings:c.declaredSourceBindings});
    const recipe=attachConditioningSources(Object.fromEntries(['model','mode','prompt','seed','advanced','loras',...MATRIX_CONDITIONING_FIELDS].filter(k=>normalized[k]!==undefined).map(k=>[k,normalized[k]])),c.inputs);
    const wallMs=Date.parse(row.completed)-Date.parse(row.started);positive(wallMs);
    const receiptInput=await copy({path:executionPath,sha256:await hashFile(executionPath)},`${c.index}.execution.json`);
    anchors.push({backend,caseId:c.id,role:c.index===1?'reference':'prompt',wallMs,recipe,geometry:Object.fromEntries(['width','height','duration','fps'].map(k=>[k,request[k]])),sourceSha:p.sceneworks,pinSha:p.inference,hardware:JSON.stringify(e.hardware),receiptInput,measurement:'actual inline execution/build/acquisition/AV-validation elapsed; initial input audit excluded'});
  }
  assert.equal(anchors.length,2,'first actual reference and hybrid anchors required');
  for(const proof of(await loadRetainedProofIndex(p)).filter(v=>v.kind==='cheap-causal-witness'&&v.backend===backend)){
    const receiptInput=await copy(proof.receiptInput,`witness-${proofs.length}.json`),logInputs=[];for(const input of proof.logInputs)logInputs.push(await copy(input,`witness-${proofs.length}-${logInputs.length}.log`));proofs.push({...proof,receiptInput,logInputs});
  }
  const packet={version:1,backend,sceneworks:p.sceneworks,productPin:p.inference,nativeEvidenceSha:p.nativeEvidence.sha,runId:process.env.GITHUB_RUN_ID,runAttempt:process.env.GITHUB_RUN_ATTEMPT,anchors,proofs,files};await writeFile(path.join(directory,'anchors.json'),JSON.stringify(packet,null,2)+'\n',{flag:'wx'});return directory;
}
// The peer artifact is per run attempt; its packet must carry that same run AND attempt.
export async function receiveInlineAnchorBundle(p,backend,directory,{expectedRunId,expectedRunAttempt}={}) {
  assert.ok(expectedRunId!==undefined&&expectedRunAttempt!==undefined,'the peer anchor artifact run id and attempt are required');
  assert.ok((await stat(contained(directory,'anchors.json'))).size<=8*1024*1024,'anchor metadata size bound exceeded');
  const packet=await json(contained(directory,'anchors.json'));
  // A packet whose identity or workload cannot pair with this lane is rejected DETERMINISTICALLY: no
  // later poll can change it, and the peer applies the same checks to this lane's packet (both lanes
  // used to poll each other for ~9 h). Run/attempt labels and file integrity stay ordinary rejections.
  deterministicAnchorRejection(()=>{assert.equal(packet.version,1);assert.equal(packet.backend,backend==='mlx'?'cuda':'mlx');assert.ok(Array.isArray(packet.files)&&packet.files.length<=32);assert.equal(packet.anchors?.length,2);assert.equal(packet.sceneworks,p.sceneworks);assert.equal(packet.productPin,p.inference);assert.equal(packet.nativeEvidenceSha,p.nativeEvidence.sha);});assert.equal(String(packet.runId),String(expectedRunId));assert.equal(String(packet.runAttempt),String(expectedRunAttempt),'anchor packet attempt does not match its artifact');
  for(const file of packet.files){const name=contained(directory,file.path),actual=await realpath(name);contained(await realpath(directory),actual);assert.ok((await stat(actual)).size<=64*1024*1024,'anchor exchange contains metadata only');assert.equal(await hashFile(actual),file.sha256);}
  const rebase=input=>{assert.ok(packet.files.some(f=>f.path===input.path&&f.sha256===input.sha256),'anchor packet omitted a referenced receipt/log');return {...input,path:contained(directory,input.path)};};
  const peerAnchors=packet.anchors.map(anchor=>({...anchor,receiptInput:rebase(anchor.receiptInput)}));
  const own=await json(contained(p.output,`inline-anchor-bundle-${backend}/anchors.json`));
  p.matrixAnchors=[...own.anchors.map(anchor=>({...anchor,receiptInput:{...anchor.receiptInput,path:contained(p.output,`inline-anchor-bundle-${backend}/${anchor.receiptInput.path}`)}})),...peerAnchors];
  for(const proof of packet.proofs){const value={...proof,receiptInput:rebase(proof.receiptInput),logInputs:proof.logInputs.map(rebase)};if(!(p.proofIndex??[]).some(v=>v.id===value.id))p.proofIndex=[...(p.proofIndex??[]),value];}
  p.matrixDecision=deterministicAnchorRejection(()=>chooseMatrixBackend({anchors:p.matrixAnchors}));await deterministicAnchorRejection(()=>verifyMatrixAdmission(p));return p.matrixDecision;
}
export async function ensureInlineNativeWitnesses(p,backend,swRoot,{run=runProcess,productRoot}={}) {
  authorized(p,{backend});assert.equal(process.env.GITHUB_EVENT_NAME,'workflow_dispatch');
  assert.ok(productRoot,'separate product checkout is required');await sourcePair(p,swRoot,productRoot);await laneBudget(p,backend);
  const retained=await loadRetainedProofIndex(p),existing=retained.find(v=>v.kind==='cheap-causal-witness'&&v.backend===backend&&v.adapterStack===true&&v.surfaceEvidence);
  if(existing){
    // A witness adopted with a declared prior decision is keyed to the same native evidence SHA; the
    // reuse is recorded (priorMatrixDecision.reusedNativeWitnesses) and its files retained, never silent.
    const reuse=p.priorMatrixDecision?.reusedNativeWitnesses?.find(v=>v.id===existing.id);
    if(reuse){assert.equal(existing.sourceSha,p.nativeEvidence?.sha,'a reused native witness must be keyed to this lane\'s native evidence SHA');return {status:'reused-prior-decision-witness',proof:existing,reuse};}
    return {status:'reused-passed-receipt',proof:existing};
  }
  assert.ok(['mlx','cuda'].includes(backend));
  const native=p.nativeEvidence;assert.ok(native?.root&&native.sha);sha40(native.sha);
  const sourceCheck=async()=>{assert.equal((await exec('git',['rev-parse','HEAD'],{cwd:native.root})).stdout.trim(),native.sha);assert.equal((await exec('git',['status','--porcelain'],{cwd:native.root})).stdout.trim(),'');};await sourceCheck();
  assertWritePathOffWeights(p.output,{what:'native witness output root'});
  const dir=contained(p.output,`native-witnesses-${backend}`);await mkdir(dir);
  const receiptPath=path.join(dir,'receipt.json'),log=path.join(dir,'native.log'),selectors=[CONDITIONING_WITNESS_SELECTOR,ADAPTER_WITNESS_SELECTOR];
  const receipt={schema:1,status:'running',sourceSha:native.sha,productPin:p.inference,nativeEvidence:native,backend,runId:process.env.GITHUB_RUN_ID,runAttempt:process.env.GITHUB_RUN_ATTEMPT,configuration:{syntheticOnly:true,encodedSeamOnly:true,downloads:false,...(backend==='mlx'?{mlxTreeCapGiB:8}:{})},cases:[]};await save(receiptPath,receipt);
  try{
    for(const leaf of ['hf','data','tmp'])await mkdir(path.join(dir,leaf));
    const env={...process.env,CARGO_TARGET_DIR:path.join(p.output,`native-target-${native.sha}-${backend}`),CARGO_PROFILE_TEST_DEBUG:'0',CARGO_PROFILE_DEV_DEBUG:'0',...(backend==='cuda'?{RUSTC_WRAPPER:''}:{}),HF_HOME:path.join(dir,'hf'),HF_HUB_CACHE:path.join(dir,'hf','hub'),HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1',SCENEWORKS_DATA_DIR:path.join(dir,'data'),TMPDIR:path.join(dir,'tmp')}; // dev-host: allow-path campaign-owned build folder: receipts re-hash this binary on resume
    const build=['cargo','test','--locked',...campaignProfileArgs(),'--manifest-path',path.join(native.root,'Cargo.toml'),'-p',backend==='mlx'?'mlx-gen-minimax-h3':'candle-gen-minimax-h3',...(backend==='cuda'?['--features','cuda']:[]),'--test','integration','--no-run','--message-format=json'];
    await run(build,{cwd:native.root,env,logPath:path.join(dir,'build.log'),timeoutSeconds:3600});
    const binaries=[];for(const line of(await readFile(path.join(dir,'build.log'),'utf8')).split('\n')){try{const v=JSON.parse(line);if(v.reason==='compiler-artifact'&&v.target?.name==='integration'&&v.profile?.test&&v.executable)binaries.push(v.executable);}catch{}}
    assert.equal(new Set(binaries).size,1,'one exact native integration executable required');
    if(backend==='mlx'){const {observeMetalCase}=await import('./ci/h3-import-native-proof.mjs');observeMetalCase('inline-two-native-causal-witnesses',receipt,()=>{});}else{assert.equal(env.CUDA_VISIBLE_DEVICES,'1','physical GPU 1 only; GPU 0 is the owner display GPU');assert.equal(env.CUDA_DEVICE_ORDER,'PCI_BUS_ID');}await save(receiptPath,receipt);
    const args=[...selectors,'--exact','--ignored','--nocapture','--test-threads=1'];
    const command=backend==='mlx'?['python3.12','-I',path.join(swRoot,'scripts/ci/iris-mlx-real-weights/tree_guard.py'),'8','360',log,'--',binaries[0],...args]:[binaries[0],...args];
    await run(command,{cwd:swRoot,env,logPath:backend==='mlx'?path.join(dir,'guard.log'):log,timeoutSeconds:420});
    const text=await readFile(log,'utf8');assert.equal(executedTests(text),2,'exactly the two approved ignored native witnesses must pass');for(const selector of selectors)assert.ok(text.includes(`test ${selector} ...`),'both exact witness names must actually execute');
    receipt.surfaceEvidence=validateNativeWitnessMarkers(text,{backend,testSelectors:selectors,adapters:true});await sourceCheck();receipt.status='passed';receipt.cases=selectors.map(name=>({name,exitCode:0,command:[binaries[0],...args],log:'native.log'}));await save(receiptPath,receipt);
    const proof={id:`native-encoded-surface-${backend}-${native.sha}`,kind:'cheap-causal-witness',status:'passed',repository:'inference',sourceSha:native.sha,backend,adapterStack:true,catalogIds:requiredCases().filter(c=>c.backend===backend&&c.group==='capability').map(c=>c.id),config:receipt.configuration,runRef:`actions:${receipt.runId}/${receipt.runAttempt}`,testSelectors:selectors,claim:'Actual native encoded conditioning and adapter-stack causal witnesses; no raw preprocessing or end-to-end AV claim.',limitations:['Encoded DiT seam only; omitted AV contrasts remain NOT proven.'],receiptInput:{path:receiptPath,sha256:await hashFile(receiptPath)},logInputs:[{path:log,sha256:await hashFile(log)}]};
    p.proofIndex=[...(p.proofIndex??[]),proof];return {status:'executed-two-native-witnesses',proof};
  }catch(error){receipt.status='failed';receipt.error=error.message;await save(receiptPath,receipt);throw error;}
}
export async function reducedCoverageReport(p,caseRecords,proofs=[]) {
  const realReceipts=[],executionRows=[];
  for(const {c,row,dir}of caseRecords){
    assert.equal(row.status??'passed','passed');
    const v=row.verified;assert.ok(v,'verified actual execution required');
    const evidence=c.kind==='full-av'?{jobIds:v.runtime?.jobs??[]}:c.kind==='source-cancel'?{cancelReceipt:v.sourceCancel?.jobId?`${c.id}/${v.sourceCancel.jobId}`:null}:{artifactSha256:c.inputs.find(i=>i.role==='checkpoint')?.sha256,probeReceipt:c.actualArtifactProbe?.receipt};
    realReceipts.push({caseId:c.id,backend:c.backend,status:'passed',sourceSha:p.sceneworks,runRef:`actions:${row.runId}/${row.runAttempt}`,evidence});
    for(const jobId of evidence.jobIds??[])executionRows.push({caseId:c.id,backend:c.backend,jobId,sourceSha:p.sceneworks,modelKey:c.modelKey});
  }
  const mapping=buildCatalogCoverage({catalog:requiredCases(),realReceipts,proofIndex:proofs,matrixDecision:p.matrixDecision});
  const uniqueJobs=summarizeUniqueExecutions(executionRows);assert.equal(uniqueJobs.conflicts.length,0,'one real job cannot have conflicting identities');
  const unproven=mapping.unproven.map(item=>({...item,surfaceEvidence:item.cellId.includes('.capability.')?'Native encoded conditioning witnesses and a real mixed render, when individually passed, exercise the surface; an omitted end-to-end render cell is NOT thereby proven on this backend.':null}));
  return {inventory:'reduced-v1',catalogCells:mapping.coverage.length,operationalCases:caseRecords.length,manifestCases:p.cases.length,counts:catalogCoverageCounts(mapping.coverage),coverage:mapping.coverage,unproven,uniqueJobs,matrixDecision:p.matrixDecision??{status:'unresolved',reason:'No measured inline anchors yet; no backend assumed faster.'},retainedSurfaceEvidence:proofs.filter(v=>v.kind==='cheap-causal-witness').map(v=>({id:v.id,backend:v.backend,sourceSha:v.sourceSha,scope:v.surfaceEvidence})),nativeEvidence:p.nativeEvidence??null,productPin:p.inference,scope:'Actual-artifact probes prove selected projections, not full QKV/FFN mapping. Cold cancellation completes no native load and claims no peak. Native encoded witnesses do not prove raw preprocessing or omitted AV contrasts.'};
}
// ---------------------------------------------------------------------------
// Declared prior measured matrix decision (sc-26691, 2026-11-01). A lane may run an explicit case
// subset at a NEW SceneWorks SHA without a fresh peer anchor exchange by adopting the matrix
// decision a named earlier run already MEASURED: that run's retained adapter plan (its decision and
// the anchor receipt hashes it was computed from) and both lanes' retained anchor packets are
// re-validated, the decision is recomputed from those anchors and must equal the retained one, and
// the record names the run, both packets, the lane's allocation, what already passed there, the
// subset this lane runs, and the git difference between the two SceneWorks SHAs. It is recorded in
// the plan (and so in every case's planSha256), never inferred.
export const PRIOR_DECISION_KIND = 'h3-prior-matrix-decision';
// The fields of a case definition that decide WHAT it executes (paths, staged copies and service
// details are per-run and excluded). Input byte identities are compared and recorded separately.
export const CASE_WORKLOAD_FIELDS = Object.freeze(['backend', 'index', 'slug', 'kind', 'group', 'modelKey', 'assetSet', 'conditioning', 'adapterRecipe', 'backendSteps', 'baseline', 'repeatsOf', 'acceptance']);
async function readRetainedAnchorPacket(directory, { backend, sceneworks, inference, nativeEvidenceSha, runId, runAttempt }) {
  assert.ok((await stat(contained(directory, 'anchors.json'))).size <= 8 * 1024 * 1024, 'anchor metadata size bound exceeded');
  const packet = await json(contained(directory, 'anchors.json'));
  assert.equal(packet.version, 1); assert.equal(packet.backend, backend, `retained ${backend} anchor packet names ${packet.backend}`);
  assert.equal(packet.sceneworks, sceneworks, `retained ${backend} anchors were not measured at the prior decision's source`);
  assert.equal(packet.productPin, inference, `retained ${backend} anchors use another inference pin`);
  assert.equal(packet.nativeEvidenceSha, nativeEvidenceSha, `retained ${backend} anchors use another native evidence SHA`);
  assert.equal(String(packet.runId), String(runId), `retained ${backend} anchor packet run id differs from its artifact's run`);
  assert.equal(String(packet.runAttempt), String(runAttempt), `retained ${backend} anchor packet attempt differs from its artifact`);
  assert.equal(packet.anchors?.length, 2); assert.ok(Array.isArray(packet.files) && packet.files.length <= 32);
  for (const file of packet.files) { const actual = await realpath(contained(directory, file.path)); contained(await realpath(directory), actual); assert.ok((await stat(actual)).size <= 64 * 1024 * 1024, 'anchor exchange contains metadata only'); assert.equal(await hashFile(actual), file.sha256, `retained ${backend} anchor file ${file.path} changed`); }
  const rebase = input => { assert.ok(packet.files.some(f => f.path === input.path && f.sha256 === input.sha256), 'anchor packet omitted a referenced receipt/log'); return { ...input, path: contained(directory, input.path) }; };
  return { anchors: packet.anchors.map(anchor => ({ ...anchor, receiptInput: rebase(anchor.receiptInput) })), proofs: (packet.proofs ?? []).map(proof => ({ ...proof, receiptInput: rebase(proof.receiptInput), logInputs: proof.logInputs.map(rebase) })) };
}
/**
 * Adopt a declared prior decision into a fresh reduced plan for `backend`.
 * - decisionRun: {runId, attempt, backend} of the run whose retained evidence carries the decision.
 * - decisionPlan: that run's retained post-decision adapter plan (any case's adapter-plan.json).
 * - packets: {mlx:{directory, runId, runAttempt}, cuda:{...}} — both lanes' retained anchor packets.
 * - priorEvidenceRoot: the decision run's retained case evidence; its PASSED cases count only for
 *   the same backend and are excluded from (never re-run in) the subset.
 * - caseIds: an explicit subset, or null for "the lane's allocation minus what already passed".
 * - changedFiles: `git diff --name-only <prior sha>..<this sha>`.
 * - inferenceAncestry: ({prior, own}) => {prior, own, descends, firstParentLog}, read from the lane's
 *   inference checkout (lib/h3-prior-decision.mjs inferencePinAncestry). Needed only when the prior
 *   decision was measured at another inference pin: the decision is adopted across that change only
 *   when this lane's pin DESCENDS from the prior pin, with the native evidence SHA unchanged, and the
 *   retained packets/passed cases are validated against THEIR recorded pin (the prior one). The
 *   change is recorded as `inferenceChange`, never hidden.
 * - laneRun: {runId, attempt, evidenceRoot, plan} — this lane's OWN earlier run on the same declared
 *   decision (request `prior_lane_run`), when the decision run is the other backend's and so carries
 *   none of this lane's passes (the MLX lane on run 41213935677's cuda decision continuing its run
 *   41331644188). That run must have adopted exactly this decision run and decision, for this lane,
 *   at this lane's inference pin and native evidence, and must not itself continue another run. Its
 *   PASSED cases (each bound to the adapter plan it ran under) are excluded from, and refused in, the
 *   subset, and recorded as `priorLaneRun.passedCaseIds`; verify-split-backend combines the two runs.
 */
export async function adoptPriorMatrixDecision(p, { backend, decisionRun, decisionPlan, packets, priorEvidenceRoot, caseIds = null, changedFiles, inferenceAncestry = null, laneRun = null }) {
  assert.equal(p.inventory, 'reduced-v1', 'a prior matrix decision applies to the reduced inventory only');
  assert.ok(['mlx', 'cuda'].includes(backend));
  assert.ok(p.matrixDecision === undefined && p.matrixAnchors === undefined && p.priorMatrixDecision === undefined, 'a prior decision is adopted once, into a plan without its own decision');
  assert.match(String(decisionRun?.runId ?? ''), /^\d+$/, 'prior decision run id required'); assert.match(String(decisionRun?.attempt ?? ''), /^\d+$/, 'prior decision run attempt required');
  assert.ok(['mlx', 'cuda'].includes(decisionRun.backend), 'prior decision run backend required');
  const prior = decisionPlan;
  validateMatrixDecision(prior?.matrixDecision); assert.equal(prior?.matrixDecision?.status, 'selected', 'the declared prior run must carry a measured, selected matrix decision');
  sha40(prior.sceneworks); assert.equal(prior.inventory, 'reduced-v1'); assert.deepEqual(prior.source, p.source);
  assert.equal(prior.nativeEvidence?.sha, p.nativeEvidence?.sha, 'the prior decision must share this lane\'s native evidence SHA');
  // The decision run's anchors and passed cases ran at ITS inference pin. A lane at another pin adopts
  // the decision only when that pin descends from the prior one (and the native evidence SHA above is
  // identical); the change is recorded plainly, with the first-parent log between the two pins.
  let inferenceChange = null;
  if (prior.inference !== p.inference) {
    sha40(prior.inference); sha40(p.inference);
    assert.equal(typeof inferenceAncestry, 'function', `the prior decision was measured at inference ${prior.inference}, not this lane's ${p.inference}; adopting it across a pin change needs the lane's inference ancestry`);
    const ancestry = await inferenceAncestry({ prior: prior.inference, own: p.inference });
    assert.equal(ancestry?.prior, prior.inference, 'inference ancestry answered for another prior pin'); assert.equal(ancestry?.own, p.inference, 'inference ancestry answered for another lane pin');
    assert.equal(ancestry.descends, true, `this lane's inference pin ${p.inference} does not descend from the prior decision's pin ${prior.inference}; the decision is not adopted across it`);
    assert.ok(Array.isArray(ancestry.firstParentLog) && ancestry.firstParentLog.length > 0 && ancestry.firstParentLog.every(line => typeof line === 'string' && line), 'the first-parent inference log between the two pins must be recorded');
    inferenceChange = { prior: prior.inference, own: p.inference, descends: true, firstParentLog: [...ancestry.firstParentLog] };
  }
  assert.ok(Array.isArray(changedFiles) && changedFiles.every(file => typeof file === 'string'), 'the git difference between the two SceneWorks SHAs must be recorded');
  assert.equal(String(packets?.[decisionRun.backend]?.runId), String(decisionRun.runId), 'the decision run\'s own anchor packet must come from that run');
  assert.equal(String(packets?.[decisionRun.backend]?.runAttempt), String(decisionRun.attempt), 'the decision run\'s own anchor packet must come from that attempt');
  const loaded = {};
  for (const b of ['mlx', 'cuda']) { assert.ok(packets?.[b]?.directory, `retained ${b} anchor packet required`); loaded[b] = await readRetainedAnchorPacket(packets[b].directory, { backend: b, sceneworks: prior.sceneworks, inference: prior.inference, nativeEvidenceSha: p.nativeEvidence.sha, runId: packets[b].runId, runAttempt: packets[b].runAttempt }); }
  const anchors = [...loaded.mlx.anchors, ...loaded.cuda.anchors];
  const key = anchor => `${anchor.backend}|${anchor.caseId}|${anchor.receiptInput?.sha256}|${anchor.wallMs}`;
  assert.deepEqual(anchors.map(key).sort(), (prior.matrixAnchors ?? []).map(key).sort(), 'the retained anchor packets are not the anchors the prior decision was measured from');
  const decision = chooseMatrixBackend({ anchors });
  assert.deepEqual(decision, prior.matrixDecision, 'the matrix decision recomputed from the retained anchors differs from the retained decision');
  p.matrixAnchors = anchors; p.matrixDecision = decision;
  // The packets' native witnesses ran at the SAME native evidence SHA (checked per packet above), so
  // they are reused rather than re-run, and the reuse is explicit: each one is recorded with its run,
  // receipt/log hashes and output-relative retained paths, and the workflow retains those packet
  // directories with the case evidence, so verify-split-backend re-hashes them from retained files.
  const retained = abs => { const rel = path.relative(p.output, abs); assert.ok(rel && !rel.startsWith('..') && !path.isAbsolute(rel), `${abs} is not under the lane output root; reused evidence must be retained with the lane`); return rel.split(path.sep).join('/'); };
  const reusedNativeWitnesses = [];
  for (const b of ['mlx', 'cuda']) for (const proof of loaded[b].proofs) {
    assert.equal(proof.kind, 'cheap-causal-witness', `retained ${b} anchor packet carries a non-witness proof ${proof.id}`);
    assert.equal(proof.backend, b, `retained ${b} anchor packet carries a ${proof.backend} witness`);
    assert.equal(proof.sourceSha, p.nativeEvidence.sha, `reused ${b} native witness ${proof.id} is not keyed to this lane's native evidence SHA`);
    reusedNativeWitnesses.push({ id: proof.id, backend: b, nativeEvidenceSha: proof.sourceSha, runRef: proof.runRef ?? null,
      packet: { runId: String(packets[b].runId), runAttempt: String(packets[b].runAttempt) }, testSelectors: [...proof.testSelectors],
      receipt: { path: retained(proof.receiptInput.path), sha256: proof.receiptInput.sha256 }, logs: proof.logInputs.map(input => ({ path: retained(input.path), sha256: input.sha256 })) });
    if (!(p.proofIndex ?? []).some(v => v.id === proof.id)) p.proofIndex = [...(p.proofIndex ?? []), proof];
  }
  const allocation = executionCases(p).filter(c => c.backend === backend).map(c => c.id), priorPassed = [];
  if (backend === decisionRun.backend) for (const id of allocation) {
    let row; try { row = await json(path.join(contained(priorEvidenceRoot, id), 'execution.json')); } catch (error) { if (error.code !== 'ENOENT') throw error; }
    if (row?.status !== 'passed') continue;
    assert.equal(String(row.runId), String(decisionRun.runId)); assert.equal(String(row.runAttempt), String(decisionRun.attempt)); assert.equal(row.sceneworks, prior.sceneworks); assert.equal(row.inference, prior.inference);
    priorPassed.push(id);
  }
  // This lane's own earlier run on the same decision: its passes are this lane's evidence, so the
  // "already passed" rule is evaluated against IT, not against the other backend's decision run.
  let priorLaneRun = null;
  if (laneRun) {
    assert.match(String(laneRun.runId ?? ''), /^\d+$/, 'prior lane run id required'); assert.match(String(laneRun.attempt ?? ''), /^\d+$/, 'prior lane run attempt required');
    assert.notEqual(decisionRun.backend, backend, `the decision run ${decisionRun.runId} is this ${backend} lane's own run; its passed cases already count, so no separate prior lane run is named`);
    const lp = laneRun.plan, lr = lp?.priorMatrixDecision;
    assert.ok(lr && lr.kind === PRIOR_DECISION_KIND, `prior lane run ${laneRun.runId} did not run on a declared prior matrix decision`);
    assert.equal(lr.laneBackend, backend, `prior lane run ${laneRun.runId} is a ${lr.laneBackend} lane, not ${backend}`);
    assert.deepEqual(lr.decisionRun, { runId: String(decisionRun.runId), attempt: String(decisionRun.attempt), backend: decisionRun.backend }, `prior lane run ${laneRun.runId} adopted another decision run`);
    assert.equal(lr.priorLaneRun, undefined, `prior lane run ${laneRun.runId} itself continued another run; lane runs are not chained`);
    assert.deepEqual(lp.matrixDecision, decision, `prior lane run ${laneRun.runId} ran under another matrix decision`); assert.deepEqual(lr.allocation, allocation, `prior lane run ${laneRun.runId} had another ${backend} allocation`);
    sha40(lp.sceneworks); assert.deepEqual(lp.source, p.source);
    assert.equal(lp.inference, p.inference, `prior lane run ${laneRun.runId} ran at inference ${lp.inference}, not this lane's ${p.inference}; a lane continuation keeps its pin`);
    assert.equal(lp.nativeEvidence?.sha, p.nativeEvidence?.sha, 'the prior lane run must share this lane\'s native evidence SHA');
    const lanePassed = [];
    for (const id of allocation) {
      const dir = contained(laneRun.evidenceRoot, id);
      let row; try { row = await json(path.join(dir, 'execution.json')); } catch (error) { if (error.code !== 'ENOENT') throw error; }
      if (row?.status !== 'passed') continue;
      const ran = await json(path.join(dir, 'adapter-plan.json'));
      assert.equal(digest(ran), row.planSha256, `${id}: prior lane run's retained adapter plan is not the plan the case ran under`); assert.deepEqual(ran.priorMatrixDecision, lr, `${id} ran under another prior-decision record in run ${laneRun.runId}`);
      assert.equal(String(row.runId), String(laneRun.runId)); assert.equal(String(row.runAttempt), String(laneRun.attempt)); assert.equal(row.sceneworks, lp.sceneworks); assert.equal(row.inference, lp.inference);
      assert.ok(lr.subsetCaseIds.includes(id), `${id} passed in run ${laneRun.runId} outside its declared subset`);
      lanePassed.push(id);
    }
    priorLaneRun = { runId: String(laneRun.runId), attempt: String(laneRun.attempt), sceneworks: lp.sceneworks, inference: lp.inference, passedCaseIds: lanePassed };
  }
  const lanePassed = priorLaneRun?.passedCaseIds ?? [];
  const subset = caseIds ? caseIds.map(String) : allocation.filter(id => !priorPassed.includes(id) && !lanePassed.includes(id));
  assert.ok(subset.length > 0, 'the prior-decision subset is empty'); assert.equal(new Set(subset).size, subset.length, 'duplicate subset case');
  for (const id of subset) {
    assert.ok(allocation.includes(id), `${id} is not in the ${backend} lane's allocation under the prior decision`);
    assert.ok(!priorPassed.includes(id), `${id} already PASSED in run ${decisionRun.runId}; a prior-decision subset never re-runs it`);
    assert.ok(!lanePassed.includes(id), `${id} already PASSED in the ${backend} lane's run ${priorLaneRun?.runId}; a prior-decision subset never re-runs it`);
  }
  // The prior run measured its decision on ITS case definitions. Every allocated case is compared with
  // this plan's definition: a difference is recorded, and a subset case whose WORKLOAD changed (or
  // that the prior plan never defined) is refused, since the adopted allocation was not measured on it.
  // A retained adapter plan defines only its own backend's cases, so a lane of the OTHER backend is
  // compared with the same-slug counterpart (backend and backend-prefixed case references normalised).
  assert.ok(Array.isArray(prior.cases), 'the prior decision plan must carry its case definitions');
  const caseDefinitionBasis = backend === decisionRun.backend ? 'same-case' : 'peer-backend-counterpart';
  const identities = c => (c?.inputs ?? []).map(input => `${input.role}:${input.sha256}`).sort();
  const comparable = (c, field) => (['baseline', 'repeatsOf'].includes(field) && typeof c[field] === 'string' ? c[field].replace(/^(mlx|cuda)\./, '<backend>.') : c[field]);
  const caseDefinitionDifferences = [];
  for (const id of allocation) {
    const after = p.cases.find(c => c.id === id);
    assert.ok(after, `${id} is allocated but not defined in this plan`);
    const before = caseDefinitionBasis === 'same-case' ? prior.cases.find(c => c.id === id) : prior.cases.find(c => c.slug === after.slug && c.backend === decisionRun.backend);
    const fields = caseDefinitionBasis === 'same-case' ? CASE_WORKLOAD_FIELDS : CASE_WORKLOAD_FIELDS.filter(field => field !== 'backend');
    const workloadFields = before ? fields.filter(field => JSON.stringify(comparable(before, field)) !== JSON.stringify(comparable(after, field))) : ['(not defined in the prior plan)'];
    const otherFields = before ? [...['sensitivity', 'timeoutSeconds'].filter(field => JSON.stringify(before[field]) !== JSON.stringify(after[field])), ...(JSON.stringify(identities(before)) === JSON.stringify(identities(after)) ? [] : ['inputIdentities'])] : [];
    if (workloadFields.length || otherFields.length) caseDefinitionDifferences.push({ id, subset: subset.includes(id), workloadFields, otherFields });
  }
  const changed = caseDefinitionDifferences.filter(d => d.subset && d.workloadFields.length);
  assert.equal(changed.length, 0, `subset case workload changed since run ${decisionRun.runId}, whose decision this lane would adopt: ${changed.map(d => `${d.id} (${d.workloadFields.join(', ')})`).join('; ')}`);
  p.priorMatrixDecision = {
    kind: PRIOR_DECISION_KIND, laneBackend: backend,
    decisionRun: { runId: String(decisionRun.runId), attempt: String(decisionRun.attempt), backend: decisionRun.backend },
    anchorPackets: Object.fromEntries(['mlx', 'cuda'].map(b => [b, { runId: String(packets[b].runId), runAttempt: String(packets[b].runAttempt), retainedDirectory: retained(packets[b].directory) }])),
    reusedNativeWitnesses,
    sourceSha: prior.sceneworks, decision, allocation, priorPassedCaseIds: priorPassed, subsetCaseIds: subset,
    notCovered: allocation.filter(id => !priorPassed.includes(id) && !lanePassed.includes(id) && !subset.includes(id)),
    ...(priorLaneRun ? { priorLaneRun } : {}),
    caseDefinitionBasis, caseDefinitionDifferences,
    sourceShaDifference: { from: prior.sceneworks, to: p.sceneworks, files: [...changedFiles] },
    ...(inferenceChange ? { inferenceChange } : {}),
    meaning: 'Matrix allocation adopted from a decision MEASURED in the named prior run (recomputed from its retained anchors). The anchors ran at sourceShaDifference.from; this lane runs at .to. Cases in priorPassedCaseIds are that run\'s evidence and are re-validated separately (verify-split-backend), never re-labelled as this run\'s. reusedNativeWitnesses ran at the same native evidence SHA in the named packet runs; this lane does not re-run them, and their retained receipts/logs are re-hashed by verify-split-backend.'
      + (inferenceChange ? ' The anchors, packets and priorPassedCaseIds ran at inference inferenceChange.prior and were validated against that pin; this lane runs at inferenceChange.own, which descends from it (first-parent log recorded). The native evidence SHA is unchanged.' : '')
      + (priorLaneRun ? ' priorLaneRun is this lane\'s own earlier run on the same decision (at its recorded SceneWorks SHA, this lane\'s inference pin); its passedCaseIds are that run\'s evidence, excluded from this subset and combined with it by verify-split-backend.' : ''),
  };
  await verifyMatrixAdmission(p);
  return p.priorMatrixDecision;
}
// ---------------------------------------------------------------------------
// Split-backend content readback (sc-26691). One backend's allocation executed across TWO runs at
// different SceneWorks SHAs (a prior run's passed cases plus a prior-decision subset run). Each
// case is re-validated against the exact plan it ran under (its retained adapter-plan.json, bound
// by planSha256), every case is attributed to its segment and SHA, the segments must share one
// measured decision and native evidence, and one inference pin unless the subset segment's record
// declares a (descendant) inference change, in which case each segment runs at its recorded pin and
// the pin is reported per segment and case. A gap is reported as a gap. This is NOT the
// single-SHA backend readback and is never accepted as one.
// A reused witness re-verified from the segment's retained files (output-relative paths), bound to
// the proof the plan actually carried.
async function verifyReusedNativeWitness(plan, entry, caseRoot) {
  assert.equal(entry.nativeEvidenceSha, plan.nativeEvidence?.sha, `reused witness ${entry.id} is not keyed to the segment's native evidence SHA`);
  const proof = (plan.proofIndex ?? []).find(v => v.id === entry.id);
  assert.ok(proof && proof.kind === 'cheap-causal-witness' && proof.backend === entry.backend, `reused witness ${entry.id} is not in the plan's proof index`);
  assert.equal(proof.receiptInput.sha256, entry.receipt.sha256, `reused witness ${entry.id} receipt differs from the plan's proof`);
  assert.deepEqual(proof.logInputs.map(v => v.sha256), entry.logs.map(v => v.sha256), `reused witness ${entry.id} logs differ from the plan's proof`);
  for (const input of [entry.receipt, ...entry.logs]) assert.equal(await hashFile(contained(caseRoot, input.path)), input.sha256, `reused witness ${entry.id} retained file ${input.path} changed or is missing`);
  const receipt = await json(contained(caseRoot, entry.receipt.path));
  assert.equal(receipt.status, 'passed', `reused witness ${entry.id} receipt did not pass`);
  assert.equal(receipt.sourceSha, entry.nativeEvidenceSha, `reused witness ${entry.id} receipt names another native SHA`);
  return { ...entry, reverifiedFromRetainedFiles: true };
}
export async function verifySplitBackendEvidence({ backend, segments }, { verifyCase = verifyPortableCase, controls } = {}) {
  const { readdir } = await import('node:fs/promises');
  assert.ok(['mlx', 'cuda'].includes(backend));
  // A split readback is exactly the declared decision run plus the one subset run that adopted it.
  assert.ok(Array.isArray(segments) && segments.length === 2, 'a split readback names exactly two run segments: the prior-decision run and its subset run');
  assert.notEqual(segments[0].label, segments[1].label, 'segment labels must differ');
  const rows = [], plans = [];
  for (const segment of segments) {
    assert.ok(typeof segment.label === 'string' && segment.label, 'segment label required'); assert.ok(absolutePath(segment.caseRoot), 'absolute segment case root required');
    assert.match(String(segment.runId ?? ''), /^\d+$/); assert.match(String(segment.attempt ?? ''), /^\d+$/);
    const entries = (await readdir(segment.caseRoot, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      if (!entry.isDirectory() || !entry.name.startsWith(`${backend}.`)) continue;
      const dir = contained(segment.caseRoot, entry.name), executionPath = path.join(dir, 'execution.json');
      let row; try { row = await json(executionPath); } catch (error) { if (error.code === 'ENOENT') continue; throw error; }
      if (row.status !== 'passed') continue;
      const plan = await json(path.join(dir, 'adapter-plan.json'));
      assert.equal(digest(plan), row.planSha256, `${entry.name}: retained adapter plan is not the plan the case ran under`);
      assert.equal(String(row.runId), String(segment.runId), `${entry.name}: executed in run ${row.runId}, not segment ${segment.label}`); assert.equal(String(row.runAttempt), String(segment.attempt));
      assert.equal(row.sceneworks, plan.sceneworks); assert.equal(row.inference, plan.inference, `${entry.name}: executed at inference ${row.inference}, but the plan it ran under pins ${plan.inference}`);
      const c = plan.cases.find(v => v.id === entry.name); assert.ok(c && c.backend === backend);
      const executionSha256 = await hashFile(executionPath);
      await verifyCase(plan, c, dir, { executionSha256, planSha256: row.planSha256, runId: row.runId, runAttempt: row.runAttempt, verified: row.verified });
      rows.push({ id: c.id, segment: segment.label, runId: String(row.runId), runAttempt: String(row.runAttempt), sceneworks: plan.sceneworks, inference: plan.inference, planSha256: row.planSha256, executionSha256, dir });
      plans.push({ segment: segment.label, caseId: c.id, plan });
    }
  }
  const duplicate = rows.find((row, index) => rows.findIndex(other => other.id === row.id) !== index);
  assert.ok(!duplicate, `case ${duplicate?.id} passed in more than one segment; a split readback attributes each case to exactly one run`);
  // Tie the readback to the prior-decision record: the subset segment is the one whose plans carry it,
  // and the other segment must be the decision run that record names. Roles come from the record, not
  // from the manifest's order, so the result is the same whichever way the segments are listed.
  // The subset segment is the one whose record ties the other segment to it: either the record's
  // decisionRun (a same-backend decision run, the CUDA lane on run 41213935677) or its priorLaneRun (this
  // lane's own earlier run on a decision measured by the OTHER backend, the MLX lane's run 41331644188
  // on run 41213935677's cuda decision). In the second case both segments ran under a prior decision.
  const recordOf = segment => {
    const own = plans.filter(v => v.segment === segment.label);
    if (!own.some(v => v.plan.priorMatrixDecision)) return null;
    for (const v of own) { assert.ok(v.plan.priorMatrixDecision, `${v.caseId} in segment ${segment.label} did not run under the prior decision its other cases ran under`); assert.deepEqual(v.plan.priorMatrixDecision, own[0].plan.priorMatrixDecision, `${v.caseId} ran under another prior-decision record`); }
    return own[0].plan.priorMatrixDecision;
  };
  const records = new Map(segments.map(segment => [segment.label, recordOf(segment)]));
  const adopting = segments.filter(segment => records.get(segment.label));
  const namesLaneRun = (segment, other) => { const r = records.get(segment.label)?.priorLaneRun; return Boolean(r) && String(r.runId) === String(other.runId) && String(r.attempt) === String(other.attempt); };
  let subsetSegment;
  if (adopting.length === 2) {
    const continuing = adopting.filter(segment => namesLaneRun(segment, segments.find(other => other !== segment)));
    assert.equal(continuing.length, 1, 'both segments ran under a prior decision, so exactly one must continue the other as its recorded priorLaneRun');
    subsetSegment = continuing[0];
  } else {
    assert.equal(adopting.length, 1, 'exactly one segment must have run under a declared prior matrix decision (the subset run)');
    subsetSegment = adopting[0];
  }
  const priorSegment = segments.find(segment => segment !== subsetSegment);
  const subsetPlans = plans.filter(v => v.segment === subsetSegment.label);
  const record = records.get(subsetSegment.label), laneRun = record.priorLaneRun ?? null;
  assert.equal(record.kind, PRIOR_DECISION_KIND); assert.equal(record.laneBackend, backend, `the subset segment's prior decision is for the ${record.laneBackend} lane`);
  if (laneRun) {
    // The other segment is this lane's own earlier run on the SAME decision run and decision.
    assert.ok(namesLaneRun(subsetSegment, priorSegment), `segment ${priorSegment.label} is run ${priorSegment.runId} attempt ${priorSegment.attempt}, not the prior lane run ${laneRun.runId} attempt ${laneRun.attempt} the subset segment continues`);
    const laneRecord = records.get(priorSegment.label);
    assert.ok(laneRecord, `segment ${priorSegment.label} (the prior lane run) did not run under a declared prior decision`);
    assert.equal(laneRecord.kind, PRIOR_DECISION_KIND); assert.equal(laneRecord.laneBackend, backend, `the prior lane run's decision is for the ${laneRecord.laneBackend} lane`);
    assert.deepEqual(laneRecord.decisionRun, record.decisionRun, 'the prior lane run adopted another decision run than the subset run');
    assert.equal(laneRecord.priorLaneRun, undefined, 'the prior lane run itself continued another run; lane runs are not chained');
  } else {
    assert.equal(record.decisionRun.backend, backend, `the prior decision run ${record.decisionRun.runId} is a ${record.decisionRun.backend} run; its passed cases never count for ${backend} (name this lane's own earlier run as prior_lane_run instead)`);
    assert.equal(String(priorSegment.runId), String(record.decisionRun.runId), `segment ${priorSegment.label} is run ${priorSegment.runId}, not the decision run ${record.decisionRun.runId} the subset segment adopted`);
    assert.equal(String(priorSegment.attempt), String(record.decisionRun.attempt), `segment ${priorSegment.label} is attempt ${priorSegment.attempt}, not the decision run's attempt ${record.decisionRun.attempt}`);
  }
  for (const row of rows) {
    if (row.segment === subsetSegment.label) { assert.ok(record.subsetCaseIds.includes(row.id), `${row.id} ran in the subset segment but is not in its declared subsetCaseIds`); assert.equal(row.sceneworks, record.sourceShaDifference.to, `${row.id} did not run at the subset SHA`); }
    else if (laneRun) { assert.ok(laneRun.passedCaseIds.includes(row.id), `${row.id} from the prior lane run is not among the record's priorLaneRun.passedCaseIds`); assert.equal(row.sceneworks, laneRun.sceneworks, `${row.id} did not run at the prior lane run's SHA`); }
    else { assert.ok(record.priorPassedCaseIds.includes(row.id), `${row.id} from the decision run is not among the record's priorPassedCaseIds`); assert.equal(row.sceneworks, record.sourceSha, `${row.id} did not run at the decision run's SHA`); }
  }
  // One pin across both segments, unless the record declares the change: then the decision-run
  // segment ran at inferenceChange.prior and the subset segment at inferenceChange.own.
  const inferenceChange = record.inferenceChange ?? null;
  if (inferenceChange) { assert.equal(inferenceChange.descends, true, 'the recorded inference change does not descend'); assert.ok(Array.isArray(inferenceChange.firstParentLog) && inferenceChange.firstParentLog.length > 0, 'the recorded inference change carries no first-parent log'); }
  // A prior lane run ran at this lane's own pin (adoption refuses otherwise), recorded as priorLaneRun.inference.
  const expectedPin = segmentLabel => (segmentLabel === subsetSegment.label ? (inferenceChange ? inferenceChange.own : subsetPlans[0].plan.inference) : laneRun ? laneRun.inference : inferenceChange ? inferenceChange.prior : subsetPlans[0].plan.inference);
  // The decision run measured its decision from its own first reference and prompt cases (the
  // anchors), so those two cases ran BEFORE the decision existed: their retained plans carry no
  // matrixDecision/matrixAnchors (both outside the plan digest, so planSha256 names the same plan as
  // the run's later cases). Such a case is accepted only in the decision-run segment, only as this
  // backend's anchor the decision names, and only when its execution receipt is byte-identical to the
  // anchor receipt in the decision run's retained packet (re-hashed below) that the subset plan's
  // matrixAnchors were adopted from. Every other case must have run under the decision itself.
  const decisionAnchorIds = laneRun ? [] : Object.values(record.decision.anchorIds ?? {}).map(ids => ids?.[backend]).filter(Boolean);
  const preDecisionAnchorCases = [];
  for (const v of plans) {
    if (v.plan.matrixDecision === undefined) {
      assert.ok(v.segment === priorSegment.label && !laneRun && decisionAnchorIds.includes(v.caseId), `segment ${v.segment} case ${v.caseId} ran under no matrix decision; only the decision run's own ${backend} anchors ran before the decision was measured`);
      assert.ok(v.plan.matrixAnchors === undefined && v.plan.priorMatrixDecision === undefined, `${v.caseId} carries anchors or a prior decision but no matrix decision`);
      const row = rows.find(r => r.id === v.caseId && r.segment === v.segment);
      const decided = rows.find(r => r.segment === v.segment && plans.some(o => o.segment === v.segment && o.caseId === r.id && o.plan.matrixDecision !== undefined));
      if (decided) assert.equal(row.planSha256, decided.planSha256, `${v.caseId} ran under another plan than the decision run's later cases`);
      preDecisionAnchorCases.push(v.caseId);
    } else assert.deepEqual(v.plan.matrixDecision, record.decision, `segment ${v.segment} case ${v.caseId} ran under another matrix decision`);
    assert.equal(v.plan.inference, expectedPin(v.segment), inferenceChange ? `segment ${v.segment} case ${v.caseId} ran at inference ${v.plan.inference}, not the pin the recorded inference change names for that segment (${expectedPin(v.segment)})` : 'segments use different inference pins and the prior-decision record declares no inference change');
    assert.equal(v.plan.nativeEvidence?.sha, subsetPlans[0].plan.nativeEvidence?.sha, 'segments use different native evidence');
  }
  const reference = subsetPlans[0].plan, allocation = executionCases(reference).filter(c => c.backend === backend).map(c => c.id);
  assert.deepEqual(allocation, record.allocation, 'the subset plan\'s allocation is not the one its prior-decision record adopted');
  for (const row of rows) assert.ok(allocation.includes(row.id), `${row.id} is outside the ${backend} allocation under the shared decision`);
  rows.sort((a, b) => allocation.indexOf(a.id) - allocation.indexOf(b.id));
  const missing = allocation.filter(id => !rows.some(row => row.id === id));
  const bySegment = [priorSegment, subsetSegment].map((segment, index) => ({ label: segment.label, role: index ? 'prior-decision-subset' : laneRun ? 'prior-lane-run' : 'decision-run', runId: String(segment.runId), attempt: String(segment.attempt), sceneworks: [...new Set(rows.filter(r => r.segment === segment.label).map(r => r.sceneworks))], inference: [...new Set(rows.filter(r => r.segment === segment.label).map(r => r.inference))], cases: rows.filter(r => r.segment === segment.label).map(r => r.id) }));
  const reusedNativeWitnesses = [];
  for (const entry of record.reusedNativeWitnesses ?? []) reusedNativeWitnesses.push({ ...await verifyReusedNativeWitness(reference, entry, subsetSegment.caseRoot), segment: subsetSegment.label });
  if (preDecisionAnchorCases.length) {
    const packet = record.anchorPackets?.[backend];
    assert.ok(packet?.retainedDirectory, `the prior-decision record retains no ${backend} anchor packet to bind the decision run's pre-decision anchor cases to`);
    assert.equal(String(packet.runId), String(record.decisionRun.runId), `the retained ${backend} anchor packet is not the decision run's`); assert.equal(String(packet.runAttempt), String(record.decisionRun.attempt), `the retained ${backend} anchor packet is not the decision run attempt's`);
    const loaded = await readRetainedAnchorPacket(contained(subsetSegment.caseRoot, packet.retainedDirectory), { backend, sceneworks: record.sourceSha, inference: expectedPin(priorSegment.label), nativeEvidenceSha: reference.nativeEvidence?.sha, runId: packet.runId, runAttempt: packet.runAttempt });
    for (const id of preDecisionAnchorCases) {
      const anchor = loaded.anchors.find(a => a.caseId === id), row = rows.find(r => r.id === id && r.segment === priorSegment.label);
      assert.ok(anchor, `${id}: the decision run's retained ${backend} anchor packet does not carry it`);
      assert.ok((reference.matrixAnchors ?? []).some(m => m.backend === backend && m.caseId === id && m.receiptInput?.sha256 === anchor.receiptInput.sha256 && m.wallMs === anchor.wallMs), `retained ${backend} anchor ${id} is not an anchor the subset plan adopted its decision from`);
      assert.equal(row.executionSha256, anchor.receiptInput.sha256, `${id}: execution receipt is not the anchor receipt the decision was measured from`);
    }
  }
  let crossCaseControls = null;
  if (!missing.length) {
    const dirs = new Map(rows.map(row => [row.id, row.dir])), segmentOf = new Map(rows.map(row => [row.id, row.segment]));
    const { verifyReducedControls } = await import('./h3-finetune-terminal-runtime.mjs');
    const results = await (controls ?? verifyReducedControls)(reference, backend, { caseDir: c => dirs.get(c.id) });
    crossCaseControls = results.map(result => ({ ...result, crossSegment: new Set([result.caseId, result.baselineCaseId, result.repeatedCaseId].filter(Boolean).map(id => segmentOf.get(id))).size > 1 }));
  }
  return {
    kind: 'split-backend-content-readback', proof_kind: 'campaign_content_reverified_split', singleShaBackendReadback: false, backend,
    status: missing.length ? 'split-backend-incomplete' : 'split-backend-content-reverified',
    matrixDecision: record.decision, priorMatrixDecision: record,
    inference: reference.inference, inferenceChange, nativeEvidenceSha: reference.nativeEvidence?.sha ?? null,
    segments: bySegment, allocation, missing, crossCaseControls, reusedNativeWitnesses, preDecisionAnchorCases,
    cases: rows.map(({ dir: _dir, ...row }) => row),
    meaning: 'Each case re-validated against the plan it actually ran under and attributed to its own run and SceneWorks SHA. The decision-run segment must be the run the subset segment\'s prior-decision record names, its cases must be that record\'s priorPassedCaseIds and the subset segment\'s cases its subsetCaseIds; segment roles come from the record, so the result does not depend on manifest order. Cases from different SHAs are listed separately; cross-segment controls are flagged crossSegment. preDecisionAnchorCases are the decision run\'s own anchor cases, which ran before the decision was measured; each is bound to its retained anchor receipt. reusedNativeWitnesses are native witnesses the subset segment adopted from its decision\'s anchor packets (same native evidence SHA) instead of running its own; each was re-hashed from the segment\'s retained files. inference is the subset segment\'s pin; each segment and case lists the pin it actually ran at, and inferenceChange (when not null) is the recorded, descendant pin change between the decision run and the subset run. This is not a single-SHA backend readback.',
  };
}
export async function verifyCampaign(p) {
  validatePlan(p);
  if (p.backendReadbacks) {
    await verifyMatrixAdmission(p);
    const records=[];
    for (const backend of ['mlx', 'cuda']) {
      const spec = p.backendReadbacks[backend]; assert.ok(spec?.path && spec.caseRoot, 'both native backend content readbacks and retained case files required');
      const r = validateBackendReadback(p, backend, await json(spec.path));assert.deepEqual(r.plan.matrixDecision,p.matrixDecision);
      for (const row of r.cases){const c=r.plan.cases.find(c=>c.id===row.id),dir=contained(spec.caseRoot,row.id);await verifyPortableCase(r.plan,c,dir,row);records.push({c,row,dir});}
      if(p.inventory==='reduced-v1'){const {verifyReducedControls}=await import('./h3-finetune-terminal-runtime.mjs');await verifyReducedControls(r.plan,backend,{caseRoot:spec.caseRoot});}
    }
    validateDelivery(p);
    if(p.inventory==='reduced-v1'){const coverage=await reducedCoverageReport(p,records,await loadRetainedProofIndex(p));return {status:coverage.unproven.length?'reduced-evidence-reverified-with-explicit-unproven':'reduced-evidence-reverified',requiredReducedComplete:true,catalogComplete:coverage.unproven.length===0,...coverage};}
    return { status: 'hardware-evidence-complete-delivery-recorded', sceneworks: p.sceneworks, inference: p.inference, cases: p.cases.length, inputVerification: 'actual native host readbacks; all retained evidence/AV reverified locally' };
  }
  const records=[];
  for (const c of executionCases(p)) {
    await verifyInputs(c);
    const dir = contained(p.output, c.id), r = await json(path.join(dir, 'execution.json'));
    assert.equal(r.status, 'passed', `not executed: ${c.id}`); assert.equal(r.planSha256, digest(p));
    assert.ok(r.runId && r.runAttempt, 'missing Actions execution identity');
    assert.deepEqual(await validateEvidence(p, c, dir, await readFile(path.join(dir, 'process.log'), 'utf8')), r.verified);
    records.push({c,row:r,dir});
  }
  // Hardware evidence alone is not integrated delivery / tracker completion.
  validateDelivery(p);
  if(p.inventory==='reduced-v1'){const {verifyReducedControls}=await import('./h3-finetune-terminal-runtime.mjs');for(const backend of ['mlx','cuda'])await verifyReducedControls(p,backend);const coverage=await reducedCoverageReport(p,records,await loadRetainedProofIndex(p));return {status:coverage.unproven.length?'reduced-evidence-reverified-with-explicit-unproven':'reduced-evidence-reverified',requiredReducedComplete:true,catalogComplete:coverage.unproven.length===0,...coverage};}
  return { status: 'hardware-evidence-complete-delivery-recorded', sceneworks: p.sceneworks, inference: p.inference, cases: p.cases.length };
}
async function terminalCLI() {
  const [mode, planFile, ...args] = process.argv.slice(2);
  try {
    if (mode === 'list') console.log(JSON.stringify({ source: SOURCE, inventory:'reduced-v1', cases: operationalCases(), regressionCatalog:requiredCases() }, null, 2));
    else if (mode === 'compare-control') {
      assert.equal(args.length, 5, 'compare-control BASE REPEAT INTERVENTION video|audio MIN_DELTA MAX_BASELINE_DELTA');
      console.log(JSON.stringify(await compareControlMedia(planFile, args[0], args[1], args[2], Number(args[3]), Number(args[4])), null, 2));
    } else if (mode === 'case-plan') {
      const { concretePlan } = await import('./h3-finetune-terminal-cases.mjs');
      console.log(JSON.stringify(concretePlan(planFile, args[0], args[1]), null, 2));
    } else if (mode === 'prepare-cases') {
      const { prepareCases } = await import('./h3-finetune-terminal-cases.mjs');
      console.log(JSON.stringify(await prepareCases(await json(planFile), args[0]), null, 2));
    } else if (mode === 'prepare-lokr') {
      const { prepareControlledLoKr } = await import('./h3-finetune-terminal-cases.mjs');
      console.log(JSON.stringify(await prepareControlledLoKr(await json(planFile), args[0]), null, 2));
    } else if (mode === 'bind-plan') {
      const { finalizeCampaignPlan } = await import('./h3-finetune-terminal-cases.mjs');
      console.log(JSON.stringify(await finalizeCampaignPlan(await json(planFile), args[0]), null, 2));
    } else if (mode === 'verify-split-backend') {
      console.log(JSON.stringify(await verifySplitBackendEvidence(await json(planFile)), null, 2));
    } else {
      const p = validatePlan(await json(planFile));
      if (mode === 'run-case') {
        const receipt = await runCase(p, args[0], args[1], args[2]), c = p.cases.find(v => v.id === args[0]);
        if (await backendComplete(p, c.backend)) {
          const filename = path.join(p.output, `backend-readback-${c.backend}.json`); let previous;
          try { previous = validateBackendReadback(p, c.backend, await json(filename)); } catch (error) { if (error.code !== 'ENOENT') throw error; }
          if (previous) assert.equal(previous.planSha256, digest(p)); else await verifyBackend(p, c.backend, args[1], args[2]);
          await copyFile(filename, path.join(contained(p.output, c.id), 'backend-readback.json'));
        }
        console.log(JSON.stringify(receipt));
      } else if (mode === 'verify-backend') console.log(JSON.stringify(await verifyBackend(p, args[0], args[1], args[2])));
      else if (mode === 'verify') console.log(JSON.stringify(await verifyCampaign(p)));
      else if (mode === 'check-plan') console.log(`complete inventory: ${p.cases.length} cases; no execution claimed`);
      else throw new Error('usage: h3-finetune-terminal.mjs list | case-plan SW_ROOT INFERENCE_ROOT STAGE_ROOT | prepare-cases PARAMETERS NEW_STAGE_ROOT | bind-plan PARAMETERS PREPARED_ROOT | prepare-lokr SPEC NEW_DIRECTORY | compare-control BASE REPEAT INTERVENTION video|audio MIN_DELTA MAX_BASELINE_DELTA | check-plan PLAN | run-case PLAN CASE SW_ROOT INFERENCE_ROOT | verify-backend PLAN mlx|cuda SW_ROOT INFERENCE_ROOT | verify PLAN | verify-split-backend MANIFEST');
    }
  } catch (e) { console.error(e.message); process.exitCode = 1; }
}
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) terminalCLI();
