#!/usr/bin/env node
// sc27984: explicit bounded product acceptance, separate from ordinary CI.
import assert from 'node:assert/strict';
import { spawn, execFile as execFileCb } from 'node:child_process';
import { promisify } from 'node:util';
import { createHash } from 'node:crypto';
import { readFile, readdir, rm, writeFile, appendFile, mkdir, mkdtemp, open, stat, statfs, realpath } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { stripJsoncComments } from './lib/jsonc.mjs';
import { cargoBuildEnv, cargoTargetDir } from './lib/cargo-target-dir.mjs';
import { assertPins } from './qwen-image-2-1-app-lifecycle.mjs';
import { enterMacMetalExecution, metalChildOptions } from './lib/apple-metal-execution-lock.mjs';
const execFile = promisify(execFileCb);
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const NATIVE_CASES = ['image_mlx', 'image_cuda', 'audio', 'training'];
export const CUDA_CASES = ['image_cuda', 'audio', 'training'];
const senseNovaCases = ['sensenova_q4', 'sensenova_q8', 'sensenova_bf16', 'sensenova_bf16_product'];
// SW-F394 AT5: Qwen4-35B-A3B installed through the app and run in both image-to-prompt features.
export const QWEN4_CASES = ['qwen4_q4', 'qwen4_q8', 'qwen4_bf16'];
// SW-F397 AT5: Gemma 4 31B and 26B-A4B installed through the app and run in both image-to-prompt features.
export const GEMMA4_CASES = [
  'gemma4_31b_q4', 'gemma4_31b_q8', 'gemma4_31b_bf16',
  'gemma4_26b_a4b_q4', 'gemma4_26b_a4b_q8', 'gemma4_26b_a4b_bf16',
];
export const TIERED_DESCRIBER_CASES = [...QWEN4_CASES, ...GEMMA4_CASES];
export const VIDEO_MOTION_CASE = 'qwen4_video_motion';
export const LTX_CATALOG_CASE = 'ltx25_catalog_training';
export const CASES = [...NATIVE_CASES, 'cuda_all', 'ort_cpu', ...senseNovaCases, ...TIERED_DESCRIBER_CASES, VIDEO_MOTION_CASE, LTX_CATALOG_CASE];
const usesTieredDescriberInstall = selectedCase => selectedCase === VIDEO_MOTION_CASE || TIERED_DESCRIBER_CASES.includes(selectedCase);
const qwen4Model = 'vision_describe_qwen4_35b_a3b';
function tieredDescriberCase(selectedCase) {
  if (QWEN4_CASES.includes(selectedCase)) {
    return { family: 'qwen4', model: qwen4Model, tier: selectedCase.slice('qwen4_'.length) };
  }
  if (selectedCase?.startsWith('gemma4_31b_')) {
    return { family: 'gemma4_31b', model: 'vision_describe_gemma4_31b', tier: selectedCase.slice('gemma4_31b_'.length) };
  }
  if (selectedCase?.startsWith('gemma4_26b_a4b_')) {
    return { family: 'gemma4_26b_a4b', model: 'vision_describe_gemma4_26b_a4b', tier: selectedCase.slice('gemma4_26b_a4b_'.length) };
  }
  return null;
}
// The labels the Qwen4 cases run on (workflow `runs-on`); `mac_runner` names the Mac label set.
export const QWEN4_RUNNERS = {
  mlx: ['self-hosted', 'macOS', 'ARM64', 'real-weights', 'cv-validation'],
  cuda: ['self-hosted', 'Windows', 'X64', 'cuda', 'real-weights'],
};
// `cv-validation` and the legacy `nax-macos-2` both select the cv-validation label, as in
// qwen38-describer-mlx-validation.yml; the dev Mac is not selectable.
export const QWEN4_MAC_RUNNERS = ['cv-validation', 'nax-macos-2'];
// The download keeps this much free beside the tier (the qwen38 MLX validation's margin).
export const QWEN4_FREE_MARGIN_BYTES = 25 * 1024 ** 3;
const senseNovaModel = 'vision_sensenova_loop_9b';
const senseNovaRepo = 'sensenova/SenseNova-Loop-9B';
const senseNovaRevision = '3e1ba6e8ac98090f9f7c03a55f26269eb3850fb6';
export const API_TEST_TARGET = {args:['--lib'],name:'sceneworks_rust_api',source:'apps/rust-api/src/lib.rs'};
// Match WORKER_ENTRY_STACK_BYTES and the established MOSS native libtest harness.
export const NATIVE_TEST_STACK_BYTES = 8 * 1024 * 1024;
export function nativeTestEnvironment(env) {
  return {...env,RUST_MIN_STACK:String(NATIVE_TEST_STACK_BYTES)};
}
export const ORT_FILTER = 'model_io::tests::external_initializer_session_creation_acceptance';
export function ortSmokeRequired(selectedCase, platform) { return selectedCase === 'ort_cpu' && platform === 'win32'; }
// SW-7130 (E10): the ORT smoke never uses the installed app's runtime in the user's app data. The
// workflow stages the pinned wheel into run-owned scratch (scripts/provision-ort-runtime.py).
export function ortRuntimePath(env) {
  const runtime=env.ORT_DYLIB_PATH;
  assert(runtime && path.win32.isAbsolute(runtime) && path.win32.basename(runtime).toLowerCase()==='onnxruntime.dll','ORT_DYLIB_PATH must name the CI-provisioned onnxruntime.dll (scripts/provision-ort-runtime.py); no runtime is downloaded here');
  const resolved=path.win32.resolve(runtime).toLowerCase();
  for (const root of [env.APPDATA,env.LOCALAPPDATA].filter(Boolean).map(value=>path.win32.join(value,'SceneWorks').toLowerCase()))
    assert(resolved!==root && !resolved.startsWith(root+'\\'),'ORT_DYLIB_PATH must not point into the SceneWorks app data');
  return runtime;
}
export function ignoredTestRegistration(stdout, filter) {
  const tests=stdout.split(/\r?\n/).map(line=>line.trim()).filter(line=>line.endsWith(': test'));
  assert.deepEqual(tests,[`${filter}: test`],`exact ignored test is not registered: ${filter}`);
  return {filter,registered:true};
}
export function validateOrtReceipt(value) {
  assert.equal(value.kind,'sc27980-ort-session-acceptance');
  assert.equal(value.passed,true); assert.equal(value.executionProvider,'CPUExecutionProvider');
  assert.equal(value.tensorValuesVerified,true); assert.equal(value.outputs,4);
  assert.equal(value.externalFileBytes,16 * 1024 * 1024); assert.equal(value.selectedExternalBytes,40);
  for(const field of ['nestedExternalData','omittedLength','aliasesAndOverlaps','decimalOffsetPadding','sourceModelUnchanged','missingTruncatedOverflowRefusals']) assert.equal(value[field],true,`ORT acceptance missing ${field}`);
}

export function validateLtxCatalogReceipt(value, controller, selection) {
  assert.equal(value.case, LTX_CATALOG_CASE);
  assert.equal(value.status, 'passed');
  assert.equal(value.sourceSha, controller.sourceSha);
  assert.equal(value.inferenceSha, controller.inferenceSha);
  assert.equal(selection.sourceOffline, true, 'training must use the offline Catalog dataset');
  assert(['darwin', 'win32'].includes(controller.platform), 'native macOS or Windows receipt required');
  const training = value.training;
  assert.equal(training?.backend, controller.platform === 'darwin' ? 'mlx' : 'cuda');
  assert.equal(training?.stepsCompleted, 200);
  const items = selection.dataset?.items;
  assert(Array.isArray(items) && items.length >= 3, 'the proof needs clips for cache, cold and warm preparation');
  assert(Array.isArray(training.clips), 'the native run must identify its prepared clips');
  assert.deepEqual(
    training.clips.map(clip => [clip.itemId, clip.mediaSha256, clip.caption]),
    items.map(item => [item.id, item.contentHash, item.caption.text]),
    'trained clips must match the saved media and captions in order',
  );
  assert.deepEqual(
    training.clips.map(clip => clip.reused),
    items.map((_, index) => index === 0),
    'retry must reuse only the first durable clip',
  );
  assert(Number.isFinite(training.finalLoss));
  assert.match(training.adapter?.sha256 ?? '', /^[a-f0-9]{64}$/);
  assert(training.adapter?.nonzeroB > 0, 'trained adapter must contain an updated B factor');
}

export function admission(env, platform = process.platform, { execute = true } = {}) {
  assert(CASES.includes(env.LOAD_PROGRESS_CASE), 'select exactly one known LOAD_PROGRESS_CASE');
  assert(['darwin', 'win32'].includes(platform), 'native macOS or Windows runner required');
  assert(/^[a-f0-9]{40}$/.test(env.LOAD_PROGRESS_SOURCE_SHA ?? ''), 'exact source SHA required');
  assert(/^[a-f0-9]{40}$/.test(env.LOAD_PROGRESS_INFERENCE_SHA ?? ''), 'exact inference SHA required');
  assert(env.LOAD_PROGRESS_OUTPUT && (platform==='win32'?path.win32:path.posix).isAbsolute(env.LOAD_PROGRESS_OUTPUT), 'absolute unique output directory required');
  const cpu = env.LOAD_PROGRESS_CASE === 'ort_cpu';
  if (env.LOAD_PROGRESS_BACKEND !== undefined) assert.equal(env.LOAD_PROGRESS_BACKEND,cpu?'cpu':platform==='darwin'?'mlx':'cuda','case/backend mismatch');
  if (cpu) {
    assert.equal(platform,'win32','ORT CPU case needs Windows');
    assert.equal(env.SCENEWORKS_GPU_ID,'cpu','CPU device required');
    for (const key of ['CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES']) assert.equal(env[key],'',`${key} must be empty for CPU`);
    return ORT_FILTER;
  }
  if (platform === 'darwin') {
    assert(!['image_cuda','cuda_all',VIDEO_MOTION_CASE].includes(env.LOAD_PROGRESS_CASE), 'CUDA case needs Windows');
    if (env.LOAD_PROGRESS_CASE === LTX_CATALOG_CASE) {
      assert(QWEN4_MAC_RUNNERS.includes(env.LOAD_PROGRESS_MAC_RUNNER ?? 'cv-validation'), 'LTX catalog training requires cv-validation');
      if (execute) assert(env.GITHUB_ACTIONS === 'true' && env.RUNNER_ENVIRONMENT === 'self-hosted' && env.RUNNER_NAME === 'nax-macos-2',
        'LTX catalog training requires the secondary cv-validation Actions runner');
    } else if (TIERED_DESCRIBER_CASES.includes(env.LOAD_PROGRESS_CASE)) {
      assert(QWEN4_MAC_RUNNERS.includes(env.LOAD_PROGRESS_MAC_RUNNER ?? 'cv-validation'), 'mac_runner must be cv-validation or nax-macos-2');
      if (execute) assert(env.GITHUB_ACTIONS === 'true' && env.RUNNER_ENVIRONMENT === 'self-hosted' && env.RUNNER_NAME && env.RUNNER_NAME !== 'nax-macos',
        'Tiered describer MLX execution requires the self-hosted cv-validation Actions runner, never the dev Mac');
    } else if (execute && senseNovaCases.includes(env.LOAD_PROGRESS_CASE)) {
      const runner = env.LOAD_PROGRESS_MAC_GO === 'true' ? 'nax-macos' : 'nax-macos-2';
      assert(env.GITHUB_ACTIONS === 'true' && env.RUNNER_ENVIRONMENT === 'self-hosted' && env.RUNNER_NAME === runner,
        `SenseNova MLX execution requires the selected self-hosted Actions runner ${runner}`);
    } else if (execute) assert.equal(env.LOAD_PROGRESS_MAC_GO, 'true', "Michael's explicit dev Mac GPU go required");
  } else {
    assert.notEqual(env.LOAD_PROGRESS_CASE, 'image_mlx', 'MLX case needs Mac');
    // Bind this dedicated acceptance to the authorized physical GPU1.
    for (const key of ['SCENEWORKS_GPU_ID', 'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES']) assert.equal(env[key], '1', `${key}=1 required`);
    assert.equal(env.CUDA_DEVICE_ORDER, 'PCI_BUS_ID');
  }
  const tiered = tieredDescriberCase(env.LOAD_PROGRESS_CASE);
  const family = senseNovaCases.includes(env.LOAD_PROGRESS_CASE) ? 'sensenova' : tiered ? tiered.family : env.LOAD_PROGRESS_CASE;
  return `tests::load_progress_acceptance::${family}`;
}
export function workflowEnvironment(env, platform = process.platform) {
  const paths = platform === 'win32' ? path.win32 : path.posix;
  assert.equal(env.DISPATCH_SHA, env.LOAD_PROGRESS_SOURCE_SHA, 'dispatch must match selected source');
  const selected = { ...env };
  for (const key of ['LOAD_PROGRESS_OUTPUT']) {
    assert(env[key] && paths.isAbsolute(env[key]) && !/[\r\n]/.test(env[key]), `${key} must be absolute`);
    selected[key] = paths.normalize(env[key]);
  }
  assert(['cpu','cuda','mlx'].includes(selected.LOAD_PROGRESS_BACKEND),'explicit workflow backend required');
  admission(selected, platform, { execute: env.BUILD_ONLY !== 'true' });
  return {
    environment: `LOAD_PROGRESS_OUTPUT=${selected.LOAD_PROGRESS_OUTPUT}\n`,
    // Artifact v7 forbids literal dot/dotdot segments, even in absolute paths.
    output: `directory=${selected.LOAD_PROGRESS_OUTPUT.replaceAll('\\', '/')}\n`,
  };
}
// Pure registered-dispatcher selector. It cannot start or load anything.
export function dispatchOptions(inputs, dispatchedSha) {
  assert.equal(inputs.profile, 'load-progress-acceptance');
  assert.equal(inputs.ref, dispatchedSha, 'ref must equal exact dispatched source SHA');
  assert(['mlx','candle'].includes(inputs.backend), 'backend must be mlx or candle');
  const options=JSON.parse(inputs.moss_options_json || '{}' );
  assert(options && typeof options==='object' && !Array.isArray(options), 'load progress options must be an object');
  assert(Object.keys(options).every(key=>['case','hf_hub_cache','build_only','mac_go'].includes(key)), 'unknown load progress option');
  for(const key of ['build_only','mac_go']) assert(options[key]===undefined || typeof options[key]==='boolean', `${key} must be boolean`);
  const cpu=options.case==='ort_cpu';
  if(cpu) assert.equal(inputs.backend,'candle','ORT CPU requires the Windows candle compiler');
  const backend=cpu?'cpu':inputs.backend==='mlx'?'mlx':'cuda', platform=backend==='mlx'?'darwin':'win32';
  // Qwen4 / Gemma 4 install into their own empty hub; every other GPU case reads an existing frozen hub.
  if(!cpu && !usesTieredDescriberInstall(options.case)) assert(typeof options.hf_hub_cache==='string' && (platform==='win32'?path.win32:path.posix).isAbsolute(options.hf_hub_cache), 'absolute existing HF hub cache required');
  assert(!/[\r\n]/.test(options.hf_hub_cache??''), 'invalid cache path');
  const selected={case:options.case,backend,hf_hub_cache:cpu?'':options.hf_hub_cache??'',build_only:options.build_only??true,mac_go:options.mac_go??false};
  // The hosted selector cannot attest the destination machine. Both runner preflight and the
  // native entry check it on-site. Legacy dev Mac execution still requires the explicit go here.
  const requireExecutionApproval = !selected.build_only && !senseNovaCases.includes(selected.case) && !usesTieredDescriberInstall(selected.case) && selected.case !== LTX_CATALOG_CASE;
  admission({LOAD_PROGRESS_CASE:selected.case,LOAD_PROGRESS_SOURCE_SHA:inputs.ref,LOAD_PROGRESS_INFERENCE_SHA:inputs.inference_sha,LOAD_PROGRESS_OUTPUT:platform==='win32'?'C:/load-progress':'/tmp/load-progress',LOAD_PROGRESS_MAC_GO:String(selected.mac_go),LOAD_PROGRESS_BACKEND:backend,SCENEWORKS_GPU_ID:cpu?'cpu':'1',CUDA_VISIBLE_DEVICES:cpu?'':'1',NVIDIA_VISIBLE_DEVICES:cpu?'':'1',CUDA_DEVICE_ORDER:'PCI_BUS_ID'},platform,{execute:requireExecutionApproval}); // dev-host: allow-path placeholder for the selector's admission check, never created
  return selected;
}
// Exact manifest filenames only: metadata/stat, no recursive scans, hashes or model reads.
export async function cacheInventory(hub, selectedCase, manifest = null, platform = process.platform) {
  assert(hub && path.isAbsolute(hub), 'explicit absolute HF_HUB_CACHE required');
  const models=manifest ?? JSON.parse(stripJsoncComments(await readFile(path.join(root,'config/manifests/builtin.models.jsonc'),'utf8'))).models;
  const senseNova = senseNovaCases.includes(selectedCase);
  const model=senseNova ? senseNovaModel : selectedCase==='audio'?'chatterbox_tts':'moss_image_sft';
  const entry=models.find(m=>m.id===model); assert(entry, 'shipped selected model missing');
  const rows=new Map();
  const tier = senseNova ? selectedCase.split('_')[1] : undefined;
  const os = platform === 'darwin' ? 'macos' : 'windows';
  const sources = senseNova ? entry.downloads.filter(row => row.variant === tier && (!row.platforms || row.platforms.includes(os))) : entry.downloads;
  if (senseNova) {
    const primaries = sources.filter(row => row.coRequisite !== true);
    assert.equal(primaries.length, 1, 'one published row required for the selected SenseNova tier and platform');
    const [source] = primaries;
    assert(source.pendingArtifact !== true && source.revision !== '0'.repeat(40), 'selected SenseNova tier is not published');
    assert(source.files?.length && source.files.some(name => /\.(safetensors|gguf)$/.test(name)), 'declared weights required');
    if (tier === 'bf16') {
      assert.equal(source.repo, senseNovaRepo);
      assert.equal(source.revision, senseNovaRevision);
      const publisher = JSON.parse(await readFile(path.join(root,'scripts/fixtures/sensenova-loop-9b-publisher.json'),'utf8'));
      assert.deepEqual([...source.files].sort(), Object.keys(publisher.files).sort(), 'official shard or native metadata differs from the publisher inventory');
    } else {
      assert(source.platforms?.includes(os) && !(os === 'macos' ? source.platforms.includes('windows') : source.platforms.includes('macos')) && source.repo !== senseNovaRepo, 'backend-specific quantized snapshot required');
    }
    const companions = sources.filter(row => row.coRequisite === true);
    assert(companions.length <= 1, 'one SenseNova companion per selected tier');
    for (const companion of companions) {
      assert.equal(companion.componentId, 'mtp_head');
      assert.equal(companion.repo, senseNovaRepo);
      assert.equal(companion.revision, senseNovaRevision);
      const publisher = JSON.parse(await readFile(path.join(root,'scripts/fixtures/sensenova-loop-9b-mtp-publisher.json'),'utf8'));
      assert.deepEqual([...companion.files].sort(), Object.keys(publisher.files).sort(), 'official companion differs from publisher inventory');
    }
  }
  for(const source of sources) {
    assert(/^[a-f0-9]{40}$/.test(source.revision), 'immutable snapshot required');
    for(const file of source.files) {
      assert(typeof file==='string' && !file.includes('*') && !file.includes('..') && !path.isAbsolute(file),'exact manifest file required');
      const target=path.join(hub,`models--${source.repo.replaceAll('/','--')}`,'snapshots',source.revision,file);
      const row={repo:source.repo,revision:source.revision,file,path:target,component:source.componentId??null};
      try { const metadata=await stat(target); assert(metadata.isFile()&&metadata.size>0,'empty/non-file artifact'); Object.assign(row,{present:true,bytes:metadata.size}); }
      catch(error) { Object.assign(row,{present:false,error:error.code??error.message}); }
      rows.set(`${source.repo}@${source.revision}/${file}`,row);
    }
  }
  const files=[...rows.values()];
  return {model,tier,hub,requiredFiles:files.length,presentFiles:files.filter(f=>f.present).length,totalPresentBytes:files.reduce((sum,f)=>sum+(f.bytes??0),0),missing:files.filter(f=>!f.present),files};
}
const catalogModels = async () => JSON.parse(stripJsoncComments(await readFile(path.join(root,'config/manifests/builtin.models.jsonc'),'utf8'))).models;
const tierPrefix = (row) => `${row.variant}/`;
// The rows a tiered describer (Qwen4 or Gemma 4) tier install requests on `platform`: the tier's
// own row and the co-requisites every tier shares (e.g. DFlash2 for Qwen4, Google's assistant for
// Gemma 4 31B, none for Gemma 4 26B-A4B). Each primary pattern lies in the tier's folder; every
// other tier's row is listed as excluded. Catalog data only: nothing is read from a hub or downloaded.
export async function tieredDescriberInstallPlan(selectedCase, platform = process.platform, manifest = null) {
  assert(usesTieredDescriberInstall(selectedCase), 'Gemma 4 or Qwen4 case required');
  if (selectedCase === VIDEO_MOTION_CASE) assert.equal(platform, 'win32', 'CUDA case needs Windows');
  const { model, tier } = selectedCase === VIDEO_MOTION_CASE
    ? { model: qwen4Model, tier: 'q4' }
    : tieredDescriberCase(selectedCase);
  const os = platform === 'darwin' ? 'macos' : 'windows';
  const entry = (manifest ?? await catalogModels()).find(item => item.id === model);
  assert(entry, `shipped ${model} entry missing`);
  const rows = entry.downloads.filter(row => !row.platforms || row.platforms.includes(os));
  const primaries = rows.filter(row => row.coRequisite !== true);
  const selected = primaries.filter(row => row.variant === tier);
  assert.equal(selected.length, 1, `one ${tier} row on ${os} required`);
  const companions = rows.filter(row => row.coRequisite === true && (row.variant === undefined || row.variant === tier));
  for (const row of [...selected, ...companions]) {
    assert(/^[a-f0-9]{40}$/.test(row.revision), 'immutable snapshot required');
    assert(row.files?.length && row.files.every(file => typeof file === 'string' && !file.includes('..') && !path.isAbsolute(file)), 'relative file patterns required');
  }
  assert(selected[0].files.every(file => file.startsWith(tierPrefix(selected[0]))), `every ${tier} pattern must lie in ${tier}/`);
  const excluded = primaries.filter(row => row.variant !== tier);
  for (const row of excluded) assert(row.files.every(file => file.startsWith(tierPrefix(row))), `every ${row.variant} pattern must lie in ${row.variant}/`);
  const install = [...selected, ...companions].map(row => ({repo:row.repo, revision:row.revision, variant:row.variant ?? null, coRequisite:row.coRequisite === true, files:row.files, estimatedSizeBytes:row.estimatedSizeBytes ?? 0}));
  return {model, tier, os, install, plannedBytes:install.reduce((sum, row) => sum + row.estimatedSizeBytes, 0),
    excluded:excluded.map(row => ({repo:row.repo, variant:row.variant, files:row.files}))};
}
export const qwen4InstallPlan = tieredDescriberInstallPlan;
// Training opens Dev/q4. The portable source guard still binds and checks the complete q4
// download (both trees), plus the one audio encoder selected by automatic preparation.
export async function ltxCatalogAssetPlan(platform = process.platform, manifest = null) {
  assert(['darwin','win32'].includes(platform), 'native LTX training platform required');
  const os = platform === 'darwin' ? 'macos' : 'windows';
  const model = 'ltx_2_5';
  const tier = 'q4';
  const entry = (manifest ?? await catalogModels()).find(row => row.id === model);
  const rows = entry?.downloads?.filter(row => row.variant === tier && (!row.platforms || row.platforms.includes(os))) ?? [];
  const primary = rows.filter(row => row.coRequisite !== true);
  const audio = rows.filter(row => row.coRequisite === true && row.componentId === 'ltx25_clip_audio_encoder');
  assert.equal(primary.length, 1, `one pinned q4 training base required on ${os}`);
  assert.equal(audio.length, 1, `one pinned audio encoder required on ${os}`);
  assert.deepEqual([...primary[0].files].sort(), ['dev/q4/*','distilled/q4/*']);
  assert.equal(audio[0].files.length, 1);
  assert.match(audio[0].files[0], /\/ltx-2\.5-audio-vae-bf16\.safetensors$/);
  assert.match(audio[0].expectedSha256 ?? '', /^[a-f0-9]{64}$/);
  assert(Number.isSafeInteger(audio[0].expectedSizeBytes) && audio[0].expectedSizeBytes > 0, 'pinned audio encoder byte count required');
  const install = [...primary, ...audio].map(row => {
    assert(/^[a-f0-9]{40}$/.test(row.revision) && !/^0+$/.test(row.revision), 'immutable LTX snapshot required');
    assert(row.files.every(file => typeof file === 'string' && !file.includes('..') && !path.posix.isAbsolute(file) && !path.win32.isAbsolute(file)), 'relative LTX artifact selector required');
    return {repo:row.repo, revision:row.revision, variant:row.variant, coRequisite:row.coRequisite === true, component:row.componentId ?? null, files:row.files,
      expectedSha256:row.expectedSha256, expectedSizeBytes:row.expectedSizeBytes};
  });
  return {model,tier,os,install,excluded:[]};
}

export async function authorizedLtxHub(hub, output, checkout = root) {
  assert(hub && path.isAbsolute(hub), 'explicit absolute HF_HUB_CACHE required');
  const resolved = await realpath(hub);
  const outside = (parent, candidate) => path.isAbsolute(path.relative(parent, candidate)) || outsideCheckout(parent, candidate);
  const overlaps = (a, b) => !outside(a, b) || !outside(b, a);
  assert((await stat(resolved)).isDirectory() && resolved !== path.parse(resolved).root &&
    !overlaps(await realpath(checkout), resolved) && !overlaps(await realpath(output), resolved),
    'LTX model provisioning needs an existing external Hugging Face cache directory');
  return resolved;
}

async function ltxCatalogCache(hub, pinned) {
  const files = [];
  for (const row of pinned.install) {
    for (const {path:file,size:expectedBytes} of row.resolvedFiles) {
      const target = path.join(hub, `models--${row.repo.replaceAll('/','--')}`, 'snapshots', row.revision, file);
      const metadata = await stat(target).catch(() => null);
      files.push({repo:row.repo,revision:row.revision,component:row.component,file,present:expectedBytes > 0 && metadata?.isFile() === true && metadata.size === expectedBytes,expectedBytes,bytes:metadata?.size ?? 0});
    }
  }
  return {requiredFiles:files.length,missing:files.filter(file => !file.present),files};
}
// The manifest/download glob contract (Rust `glob::Pattern` defaults: `*` and `?` also cross `/`).
export function globMatches(pattern, value) {
  const source = pattern.replace(/[.+^${}()|[\]\\]/g, '\\$&').replaceAll('*', '.*').replaceAll('?', '.');
  return new RegExp(`^${source}$`).test(value);
}
// Metadata-only resolution of a plan against the pinned Hugging Face trees: the concrete files the
// install requests, and how many files of the other tiers each repository holds that it does not.
export async function resolveInstallFiles(plan, fetchImpl = fetch) {
  const listings = new Map();
  const listing = async (repo, revision) => {
    const key = `${repo}@${revision}`;
    if (!listings.has(key)) {
      const files = [];
      let url = `https://huggingface.co/api/models/${repo}/tree/${revision}?recursive=true`;
      for (let page = 0; url && page < 100; page += 1) {
        const response = await fetchImpl(url, {headers:{'user-agent':'sceneworks-ci'}});
        assert(response.ok, `tree listing failed for ${key}: ${response.status}`);
        for (const item of await response.json()) if (item.type === 'file') files.push({path:item.path, size:item.size, sha256:item.lfs?.oid});
        url = /<([^>]+)>;\s*rel="next"/.exec(response.headers.get('link') ?? '')?.[1];
      }
      listings.set(key, files);
    }
    return listings.get(key);
  };
  const install = [];
  for (const row of plan.install) {
    const files = (await listing(row.repo, row.revision)).filter(file => row.files.some(pattern => globMatches(pattern, file.path)));
    for (const pattern of row.files) assert(files.some(file => globMatches(pattern, file.path)), `${row.repo}: nothing matches ${pattern}`);
    if (row.expectedSha256) {
      assert.equal(files.length, 1, 'a pinned digest identifies one artifact');
      assert.equal(files[0].sha256, row.expectedSha256, 'publisher audio encoder digest differs from the compiled manifest');
      assert.equal(files[0].size, row.expectedSizeBytes, 'publisher audio encoder size differs from the compiled manifest');
    }
    install.push({...row, resolved:files.map(file => file.path), resolvedFiles:files, resolvedBytes:files.reduce((sum, file) => sum + (file.size ?? 0), 0)});
  }
  const tierRepo = plan.install.find(row => !row.coRequisite);
  const repository = await listing(tierRepo.repo, tierRepo.revision);
  const excluded = plan.excluded.filter(row => row.repo === tierRepo.repo).map(row => {
    const files = repository.filter(file => row.files.some(pattern => globMatches(pattern, file.path)));
    const requested = files.filter(file => install.some(selected => selected.resolved.includes(file.path)));
    assert.equal(requested.length, 0, `the ${plan.tier} install would request ${row.variant} files`);
    return {variant:row.variant, filesInRepository:files.length, requested:0};
  });
  return {install, excluded};
}
// The runner labels and command the workflow uses for a selected dispatch (mirrors its runs-on).
export function pinnedModelDispatch(selectedCase, backend, {buildOnly = false, macRunner = 'cv-validation'} = {}) {
  assert((usesTieredDescriberInstall(selectedCase) || selectedCase === LTX_CATALOG_CASE) && ['mlx','cuda'].includes(backend));
  if (selectedCase === VIDEO_MOTION_CASE) assert.equal(backend, 'cuda', 'CUDA case needs Windows');
  assert(QWEN4_MAC_RUNNERS.includes(macRunner));
  const node = `node scripts/load-progress-acceptance.mjs${buildOnly ? ' --build-only' : ''}`;
  const command = backend === 'mlx' || buildOnly ? node
    : `python -I scripts/ci/windows_cuda_execution.py --actor load-progress-acceptance --budget-minutes ${QWEN4_CUDA_BUDGET_MINUTES} --cuda-ordinals 0 --probe-visible 1 --require-physical-index 1 -- ${node}`;
  return {runsOn:QWEN4_RUNNERS[backend], command};
}
export const tieredDescriberDispatch = pinnedModelDispatch;
export const qwen4Dispatch = pinnedModelDispatch;
export const QWEN4_CUDA_BUDGET_MINUTES = 400;

export function needsPublicProvision(caseName, cache, {buildOnly, checkOnly}) {
  return !buildOnly && !checkOnly && ['sensenova_q4','sensenova_q8'].includes(caseName) && cache.missing.some(row => row.repo !== senseNovaRepo);
}

export function ltxProvisionPlans(cache) {
  const groups = new Map();
  for (const row of cache.missing) {
    assert(/^SceneWorks\/ltx-2\.5-(mlx|candle)$/.test(row.repo) && /^[a-f0-9]{40}$/.test(row.revision),
      'LTX provisioning accepts only pinned published SceneWorks model snapshots');
    const key = `${row.repo}@${row.revision}`;
    if (!groups.has(key)) groups.set(key, {repo:row.repo, revision:row.revision, files:[]});
    groups.get(key).files.push(row.file);
  }
  return [...groups.values()];
}

async function provisionPublicSnapshots(plans, evidence, env) {
  assert(env.RUNNER_TEMP && path.isAbsolute(env.RUNNER_TEMP), 'job-local runner temp required for provisioning');
  const venv = await mkdtemp(path.join(env.RUNNER_TEMP, 'public-model-provision-'));
  const windows = process.platform === 'win32';
  const python = path.join(venv, windows ? 'Scripts/python.exe' : 'bin/python');
  const opts = {cwd:root, env:{...env, HF_HUB_OFFLINE:'0', HF_HUB_DISABLE_IMPLICIT_TOKEN:'1',
    HF_HUB_DISABLE_TELEMETRY:'1', HF_HUB_DISABLE_PROGRESS_BARS:'1'}, windowsHide:true};
  const homebrewPython = '/opt/homebrew/bin/python3';
  const systemPython = windows ? 'python' :
    ((await stat(homebrewPython).catch(() => null))?.isFile() ? homebrewPython : 'python3');
  await execFile(systemPython, ['-m','venv',venv], opts);
  await execFile(python, ['-m','pip','install','--disable-pip-version-check','--no-input','-r','.github/requirements-hf.txt'], opts);
  for (const [index, selection] of plans.entries()) {
    const suffix = plans.length > 1 ? `-${index + 1}` : '';
    const plan = path.join(evidence, `provision-plan${suffix}.json`);
    await writeFile(plan, JSON.stringify(selection));
    await execFile(python, ['-I','-B','scripts/ci/sensenova_product_provision.py',plan,
      path.join(evidence,`provision-receipt${suffix}.json`)], opts);
  }
}

async function provisionQuant(cache, evidence, env) {
  // The gated official companion must already be installed.
  const files = cache.files.filter(row => row.repo !== senseNovaRepo);
  const {repo, revision} = files[0];
  assert(files.every(row => row.repo === repo && row.revision === revision));
  await provisionPublicSnapshots([{repo, revision, files:files.map(row => row.file)}], evidence, env);
}

export function childEnvironment(env, state, evidence, platform = process.platform) {
  const child = { ...env };
  if(env.LOAD_PROGRESS_CASE==='ort_cpu') Object.assign(child,{SCENEWORKS_GPU_ID:'cpu',CUDA_VISIBLE_DEVICES:'',NVIDIA_VISIBLE_DEVICES:''});
  if (platform === 'win32') {
    const keys = Object.keys(child).filter(key => key.toLowerCase() === 'path');
    const value = env.PATH ?? keys.map(key => env[key]).find(value => value !== undefined) ?? '';
    for (const key of keys) delete child[key];
    child.PATH = value;
  }
  for (const key of Object.keys(child)) if (/TOKEN|SECRET|PASSWORD|CREDENTIAL|API_KEY/i.test(key) || (key.startsWith('SCENEWORKS_') && !['SCENEWORKS_GPU_ID', 'SCENEWORKS_METAL_EXECUTION_LOCK_FD'].includes(key))) delete child[key];
  Object.assign(child, { HF_HUB_OFFLINE:'1', TRANSFORMERS_OFFLINE:'1', HF_DATASETS_OFFLINE:'1', LOAD_PROGRESS_STATE_ROOT:state, LOAD_PROGRESS_OUTPUT:evidence, CARGO_BUILD_JOBS:'2', CARGO_INCREMENTAL:'0', RUST_TEST_THREADS:'1' });
  return child;
}
export function outsideCheckout(checkout, candidate, paths = path) {
  const relative = paths.relative(checkout, candidate);
  return relative === '..' || relative.startsWith(`..${paths.sep}`);
}
export async function freshOutput(requested, checkout = root) {
  const output = path.resolve(requested);
  assert(outsideCheckout(checkout,output), 'output must be outside checkout');
  await mkdir(path.dirname(output), { recursive:true });
  // Resolve the existing parent before creating output; a symlink must not hide the checkout.
  const parent = await realpath(path.dirname(output));
  assert(outsideCheckout(checkout,parent), 'output parent must physically be outside checkout');
  await mkdir(output); // EEXIST is a fail-closed fresh-attempt requirement.
  const evidence = path.join(output,'evidence'); await mkdir(evidence);
  return {output,evidence};
}
// Windows keeps its build folder outside the checkout until SW-7254 (SW-F409) moves it to a slot.
function windowsTarget(env,output){
  const target=path.resolve(env.LOAD_PROGRESS_TARGET_DIR ?? path.join(path.dirname(output),`sc27980-target-${env.LOAD_PROGRESS_SOURCE_SHA}-win32`)); // dev-host: allow-path Windows folder until SW-7254
  assert(path.relative(root,target).startsWith(`..${path.sep}`),'build target must be outside checkout');
  return target;
}
// One CUDA build folder (the checkout's dev-host build slot, else cargo's default), three existing
// bounded jobs; no matrix or additional model settings.
export async function runCudaAll(env, options = {}, runCase = run, { exec } = {}) {
  const {output,evidence}=await freshOutput(env.LOAD_PROGRESS_OUTPUT);
  const target=cargoTargetDir(root,{env:cargoBuildEnv(root,{env,exec,...(process.platform==='win32'?{windowsTarget:windowsTarget(env,output)}:{})}),exec});
  const receipt={schemaVersion:1,case:'cuda_all',status:'running',sourceSha:env.LOAD_PROGRESS_SOURCE_SHA,inferenceSha:env.LOAD_PROGRESS_INFERENCE_SHA,startedAt:new Date().toISOString(),requiredCases:CUDA_CASES,target,cases:[]};
  const persist=()=>writeFile(path.join(evidence,'controller.json'),JSON.stringify(receipt,null,2)+'\n');
  await persist();
  try {
    const expected=options.checkOnly?'checked-no-model-execution':options.buildOnly?'compiled-no-model-execution':'passed';
    const selected=options.checkOnly||options.buildOnly?['image_cuda']:CUDA_CASES;
    for(const selectedCase of selected) {
      const caseOutput=path.join(output,selectedCase);
      const child=await runCase({...env,LOAD_PROGRESS_CASE:selectedCase,LOAD_PROGRESS_OUTPUT:caseOutput,...(process.platform==='win32'?{LOAD_PROGRESS_TARGET_DIR:target}:{})},options);
      assert.equal(child.case,selectedCase); assert.equal(child.status,expected);
      assert.equal(child.sourceSha,env.LOAD_PROGRESS_SOURCE_SHA); assert.equal(child.inferenceSha,env.LOAD_PROGRESS_INFERENCE_SHA);
      receipt.cases.push({case:selectedCase,status:child.status,receipt:path.relative(output,path.join(caseOutput,'evidence/controller.json'))});
      await persist();
    }
    if (expected==='passed') assert.deepEqual(receipt.cases.map(item=>item.case),CUDA_CASES,'all three real jobs must pass');
    receipt.status=expected; return receipt;
  } catch(error) { receipt.status='failed'; receipt.error=error.message; throw error; }
  finally { receipt.finishedAt=new Date().toISOString(); await persist(); }
}
export async function run(env = process.env, { checkOnly = false, buildOnly = false } = {}) {
  const filter = admission(env, process.platform, { execute: !checkOnly && !buildOnly });
  if (env.LOAD_PROGRESS_CASE==='cuda_all') return runCudaAll(env,{checkOnly,buildOnly});
  const cpu=ortSmokeRequired(env.LOAD_PROGRESS_CASE,process.platform);
  const {output,evidence}=await freshOutput(env.LOAD_PROGRESS_OUTPUT);
  const receipt = { schemaVersion:1, case:env.LOAD_PROGRESS_CASE, status:'preflight', sourceSha:env.LOAD_PROGRESS_SOURCE_SHA, inferenceSha:env.LOAD_PROGRESS_INFERENCE_SHA, startedAt:new Date().toISOString(), platform:process.platform, architecture:process.arch, runner:env.RUNNER_NAME ?? null, executionBackend:cpu?'cpu':process.platform==='darwin'?'mlx':'cuda', libtestStackBytes:NATIVE_TEST_STACK_BYTES, test:filter };
  const persist = () => writeFile(path.join(evidence,'controller.json'), JSON.stringify(receipt,null,2)+'\n');
  // Cargo builds into the checkout's dev-host build slot, else its default build folder.
  const childEnv = cargoBuildEnv(root,{env:childEnvironment(env,path.join(output,'state'),path.join(evidence,'case')),...(process.platform==='win32'?{windowsTarget:windowsTarget(env,output)}:{})});
  const git = async (...args) => (await execFile('git',args,{cwd:root})).stdout.trim();
  try {
    assert.equal(await git('rev-parse','HEAD'),env.LOAD_PROGRESS_SOURCE_SHA);
    assert.equal(await git('status','--porcelain'),'','clean frozen source required');
    const manifests = await Promise.all(['Cargo.toml','crates/sceneworks-worker/Cargo.toml','crates/sceneworks-memory-adapter/Cargo.toml'].map(file=>readFile(path.join(root,file),'utf8')));
    const lock = await readFile(path.join(root,'Cargo.lock'),'utf8'); assertPins(manifests,lock,env.LOAD_PROGRESS_INFERENCE_SHA);
    const provenance = JSON.parse(await readFile(path.join(root,'config/inference-third-party-source.json'),'utf8'));
    assert.equal(provenance.inferenceRevision,env.LOAD_PROGRESS_INFERENCE_SHA,'source provenance must match final pin');
    receipt.lockSha256 = createHash('sha256').update(lock).digest('hex');
    // Record resolved mlx-rs source identity without requiring a particular pre-terminal pin.
    receipt.mlxSources = [...new Set([...lock.matchAll(/source = "(git\+https:\/\/github.com\/michaeltrefry\/mlx-rs[^"\n]+)"/g)].map(m=>m[1]))];
    if(cpu) {
      receipt.device={executionProvider:'CPUExecutionProvider',gpuId:'cpu',cudaVisibleDevices:'',nvidiaVisibleDevices:''};
    } else if (process.platform === 'darwin') {
      const hardware = JSON.parse((await execFile('system_profiler',['SPHardwareDataType','-json'],{timeout:30000})).stdout);
      receipt.hardware = hardware.SPHardwareDataType?.map(({chip_type,physical_memory,machine_model})=>({chip_type,physical_memory,machine_model}));
    } else {
      receipt.hardware = (await execFile('nvidia-smi',['-i','1','--query-gpu=index,uuid,name,memory.total','--format=csv,noheader'],{timeout:30000})).stdout.trim();
      receipt.device = {gpuId:'1',cudaVisibleDevices:'1',nvidiaVisibleDevices:'1',cudaDeviceOrder:'PCI_BUS_ID'};
    }
    await persist();
    const tieredDescriber = usesTieredDescriberInstall(env.LOAD_PROGRESS_CASE);
    const ltx = env.LOAD_PROGRESS_CASE === LTX_CATALOG_CASE;
    if (checkOnly && !senseNovaCases.includes(env.LOAD_PROGRESS_CASE) && !tieredDescriber && !ltx) { receipt.status='checked-no-model-execution'; return receipt; }
    if (ltx) {
      receipt.assetPlan = await ltxCatalogAssetPlan();
      if (!buildOnly) {
        const hub = await authorizedLtxHub(env.HF_HUB_CACHE, output);
        childEnv.HF_HUB_CACHE = hub;
        const pinned = await resolveInstallFiles(receipt.assetPlan);
        receipt.cache = await ltxCatalogCache(hub, pinned);
        const plans = ltxProvisionPlans(receipt.cache);
        await persist();
        if (!checkOnly && plans.length) {
          await provisionPublicSnapshots(plans, evidence, childEnv);
          receipt.cache = await ltxCatalogCache(hub, pinned);
          await persist();
        }
        assert.equal(receipt.cache.missing.length, 0, 'the pinned LTX training assets must be present; see controller.json');
      }
    } else if (tieredDescriber) {
      // The run installs the tier itself into an empty hub under the output (disk checked after the build).
      receipt.installPlan = await tieredDescriberInstallPlan(env.LOAD_PROGRESS_CASE);
      await persist();
    } else if (!buildOnly && !cpu) {
      receipt.cache=await cacheInventory(env.HF_HUB_CACHE,env.LOAD_PROGRESS_CASE); await persist();
      if (needsPublicProvision(env.LOAD_PROGRESS_CASE, receipt.cache, {buildOnly, checkOnly})) {
        await provisionQuant(receipt.cache, evidence, childEnv);
        receipt.cache = await cacheInventory(env.HF_HUB_CACHE, env.LOAD_PROGRESS_CASE);
        await persist();
      }
      assert.equal(receipt.cache.missing.length,0,'provision missing frozen model files before acceptance; see controller.json');
    }
    if (checkOnly) { receipt.status='checked-no-model-execution'; return receipt; }
    const execute = async (command,args,name) => {
      const log = await open(path.join(evidence,`${name}.log`),'wx');
      try {
        // Only native libtest execution gets the production worker stack; preparation is unchanged.
        const executionEnv=['native','ort-native'].includes(name)?nativeTestEnvironment(childEnv):childEnv;
        const child = spawn(command,args,metalChildOptions({cwd:root,env:executionEnv,stdio:['ignore',log.fd,log.fd],windowsHide:true}));
        const result = await new Promise((resolve,reject)=>{child.once('error',reject);child.once('exit',(code,signal)=>resolve({code,signal}));});
        assert.equal(result.code,0,`${name} failed (${JSON.stringify(result)}); inspect retained log`);
      } finally { await log.close(); }
    };
    const compileTest = async (packageName, targetArgs, targetName, logName) => {
      const args = ['test','--locked','-p',packageName,...targetArgs,'--no-run','--message-format=json-render-diagnostics','-j','2'];
      const features = [];
      if (process.platform === 'win32') features.push('backend-candle');
      if (packageName === 'sceneworks-rust-api') features.push('worker-test-support');
      if (features.length) args.push('--features',features.join(','));
      await execute('cargo',args,logName);
      const messages=(await readFile(path.join(evidence,`${logName}.log`),'utf8')).split(/\r?\n/).flatMap(line=>{try{return [JSON.parse(line)];}catch{return [];}});
      const artifacts=messages.filter(v=>v.reason==='compiler-artifact' && v.target?.name===targetName && v.profile?.test && v.executable);
      assert.equal(artifacts.length,1,'exact compiled test executable required');
      const executable=artifacts[0].executable; assert((await stat(executable)).isFile());
      return {path:executable,sha256:createHash('sha256').update(await readFile(executable)).digest('hex')};
    };
    const ortRequired=ortSmokeRequired(env.LOAD_PROGRESS_CASE,process.platform);
    if (ortRequired && !buildOnly) {
      const runtime=ortRuntimePath(env);
      const metadata=await stat(runtime); assert(metadata.isFile(),'existing ONNX Runtime DLL required');
      childEnv.ORT_DYLIB_PATH=runtime;
      childEnv.PATH=path.dirname(runtime)+path.delimiter+(childEnv.PATH??'');
      childEnv.SCENEWORKS_LOAD_PROGRESS_ORT_EVIDENCE=path.join(evidence,'ort-session.json');
      receipt.ortRuntime={path:runtime,bytes:metadata.size,sha256:createHash('sha256').update(await readFile(runtime)).digest('hex')};
    }
    receipt.status='building'; await persist();
    if(!cpu) receipt.binary=await compileTest('sceneworks-rust-api',API_TEST_TARGET.args,API_TEST_TARGET.name,'build');
    if (ortRequired) receipt.ortBinary=await compileTest('sceneworks-worker',['--lib'],'sceneworks_worker','ort-build');
    const listIgnored=async (binary,testName,logName)=>{
      // The same compiler-artifact executable/hash is listed and subsequently executed.
      // Libtest listing invokes no test body, model or ORT session.
      await execute(binary.path,[testName,'--list','--ignored','--exact'],logName);
      return ignoredTestRegistration(await readFile(path.join(evidence,`${logName}.log`),'utf8'),testName);
    };
    if(!cpu) receipt.testRegistration=await listIgnored(receipt.binary,filter,'tests-list');
    if (ortRequired) receipt.ortTestRegistration=await listIgnored(receipt.ortBinary,ORT_FILTER,'ort-tests-list');
    if (buildOnly) { receipt.status='compiled-no-model-execution'; return receipt; }
    if (ortRequired) {
      receipt.status='ort-session-smoke'; await persist();
      await execute(receipt.ortBinary.path,[ORT_FILTER,'--ignored','--exact','--nocapture','--test-threads=1'],'ort-native');
      receipt.ortSmoke=JSON.parse(await readFile(path.join(evidence,'ort-session.json'),'utf8'));
      // The ignored smoke asserts actual ORT session construction and byte ranges internally.
      validateOrtReceipt(receipt.ortSmoke);
      receipt.status='passed'; return receipt;
    }
    const executable=receipt.binary.path;
    if (tieredDescriber) {
      // After the build, which may itself have used the margin: the tier and the margin must fit now.
      const disk = await statfs(output);
      receipt.disk = {freeBytes:disk.bavail * disk.bsize, requiredBytes:receipt.installPlan.plannedBytes + QWEN4_FREE_MARGIN_BYTES};
      await persist();
      assert(receipt.disk.freeBytes >= receipt.disk.requiredBytes, 'not enough free disk for the tier install; see controller.json');
    }
    receipt.status='running'; await persist();
    // One fresh libtest process, one exact ignored test; no cargo test zero-match success.
    await execute(executable,[filter,'--ignored','--exact','--nocapture','--test-threads=1'],'native');
    const result = JSON.parse(await readFile(path.join(evidence,'case','receipt.json'),'utf8'));
    assert.equal(result.case,env.LOAD_PROGRESS_CASE); assert.equal(result.status,'passed');
    if (ltx) {
      const selection = JSON.parse(await readFile(path.join(evidence, 'case', 'catalog-selection.json'), 'utf8'));
      validateLtxCatalogReceipt(result, receipt, selection);
    }
    // The test-only setup stop point (LOAD_PROGRESS_QWEN4_SETUP_ONLY) never counts as acceptance.
    assert.notEqual(result.setupOnly, true, 'a setup-only run is not an acceptance run');
    if (result.case === VIDEO_MOTION_CASE) {
      assert.equal(result.sourceSha, receipt.sourceSha);
      assert.equal(result.inferenceSha, receipt.inferenceSha);
      assert.equal(result.catalogId, receipt.installPlan.model);
      assert.equal(result.variant, receipt.installPlan.tier);
      assert.equal(result.motionCaption?.backend, 'cuda');
      assert.equal(result.motionCaption?.manualPreserved, true);
      assert.equal(result.motionCaption?.visibleMotionDescribed, true);
      assert.equal(result.motionCaption?.sourceUnchanged, true);
    }
    if (senseNovaCases.includes(result.case) || TIERED_DESCRIBER_CASES.includes(result.case)) {
      assert.equal(result.sourceSha, receipt.sourceSha);
      assert.equal(result.inferenceSha, receipt.inferenceSha);
      const selected = receipt.installPlan ?? receipt.cache;
      assert.equal(result.catalogId, selected.model);
      assert.equal(result.variant, selected.tier);
      const {formatPromptBatch} = await import('../apps/web/src/promptBatchDescribe.js');
      const {serializePromptBatchExport, fromPromptBatchImport} = await import('../apps/web/src/promptBatchIO.js');
      const page = JSON.parse(await readFile(path.join(evidence,'case','batch-result-items.json'), 'utf8'));
      const formatted = formatPromptBatch(page.items.map(row => ({...row, fields:row})));
      assert.equal(formatted.skipped.length, 0);
      const prompts = formatted.text.split('\n---\n');
      assert.equal(prompts.length, 2);
      assert(prompts.every(prompt => /^\[3:2\]\n(?:Description|Pose|Style|Camera|Composition|Lighting|Environment): /.test(prompt)), 'Studio batch formatting lost a scene or its aspect ratio');
      const exported = serializePromptBatchExport({name:QWEN4_CASES.includes(result.case) ? 'Qwen4 describer acceptance' : GEMMA4_CASES.includes(result.case) ? 'Gemma 4 describer acceptance' : 'SenseNova product acceptance', prompts, variables:[]});
      assert.deepEqual(fromPromptBatchImport(exported).prompts, prompts);
      await writeFile(path.join(evidence,'studio-prompt-batch.json'), exported);
    }
    if (TIERED_DESCRIBER_CASES.includes(result.case)) {
      // (d) The API's default describer is the one the web app names when nothing is chosen.
      const {VISION_CAPTION_MODEL_ID, VISION_CAPTION_MODEL_REPO} = await import('../apps/web/src/constants.js');
      assert.deepEqual([result.defaultDescriber?.catalogId, result.defaultDescriber?.model], [VISION_CAPTION_MODEL_ID, VISION_CAPTION_MODEL_REPO]);
      // The test's own removal is recorded; the controller's finally and the workflow remove what it left.
    }
    if (['sensenova_q4','sensenova_bf16_product',...TIERED_DESCRIBER_CASES].includes(result.case)) {
      const {validateVisionCaption} = await import('../apps/web/src/ideogramCaption.js');
      const validation = validateVisionCaption(result.structuredCaption);
      assert(validation.ok, `Studio rejected the generated structured caption: ${JSON.stringify(validation)}`);
      receipt.studioCaptionValidated = true;
    }
    receipt.status='passed'; return receipt;
  } catch(error) { receipt.status='failed'; receipt.error=error.message; throw error; }
  finally {
    // The native test removes its hub itself; this covers a test that failed or died before that.
    if (usesTieredDescriberInstall(env.LOAD_PROGRESS_CASE)) receipt.removedHubs = await removeQwen4Hubs(output).catch(error => [`failed: ${error.message}`]);
    receipt.finishedAt=new Date().toISOString(); await persist();
  }
}
// Remove only `<output>/state/<app state>/data/qwen4-fresh-hub`, the hub a Qwen4 case installed into.
export const QWEN4_HUB = 'qwen4-fresh-hub';
export async function removeQwen4Hubs(output) {
  const state = path.join(output, 'state');
  const removed = [];
  for (const entry of await readdir(state, {withFileTypes:true}).catch(() => [])) {
    if (!entry.isDirectory()) continue;
    const hub = path.join(state, entry.name, 'data', QWEN4_HUB);
    if (!(await stat(hub).catch(() => null))?.isDirectory()) continue;
    await rm(hub, {recursive:true, force:true});
    removed.push(hub);
  }
  return removed;
}
if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  if (process.argv.includes('--help')) {
    process.stdout.write('Set LOAD_PROGRESS_CASE=image_mlx|image_cuda|audio|training|cuda_all|ort_cpu|sensenova_q4|sensenova_q8|sensenova_bf16|sensenova_bf16_product|qwen4_q4|qwen4_q8|qwen4_bf16|gemma4_31b_q4|gemma4_31b_q8|gemma4_31b_bf16|gemma4_26b_a4b_q4|gemma4_26b_a4b_q8|gemma4_26b_a4b_bf16|qwen4_video_motion|ltx25_catalog_training, LOAD_PROGRESS_SOURCE_SHA, LOAD_PROGRESS_INFERENCE_SHA, LOAD_PROGRESS_OUTPUT. SenseNova MLX uses the secondary rw-llm Actions runner unless an explicit dev Mac go selects the primary; other MLX cases require LOAD_PROGRESS_MAC_GO=true; Windows GPU cases use physical GPU1. ort_cpu uses CPU only with empty CUDA/NVIDIA visibility and GPU_ID=cpu. --check-only validates source/device metadata; --build-only compiles ignored tests without model execution. cuda_all runs the three existing CUDA jobs sequentially with one shared build target. Qwen4 and Gemma 4 cases install their tier through the app into an empty run-owned hub (MLX on the cv-validation runner); qwen4_video_motion runs one CUDA q4 clip caption. --plan --case <qwen4_*|gemma4_*> --backend mlx|cuda [--resolve] prints the dispatch and the files the install requests without running anything. Use --plan --case ltx25_catalog_training --backend mlx|cuda --resolve to inspect the required frozen training assets. Run at the final clean pin pair.\n');
  } else if (process.argv.includes('--plan')) {
    // Metadata-only dry run of a tiered describer (Qwen4 / Gemma 4) or LTX catalog dispatch: labels, command and the files the install requests.
    try {
      const arg = (name, fallback) => { const at = process.argv.indexOf(name); return at < 0 ? fallback : process.argv[at + 1]; };
      const selectedCase = arg('--case'), backend = arg('--backend', selectedCase === VIDEO_MOTION_CASE ? 'cuda' : 'mlx');
      assert(['mlx','cuda'].includes(backend), 'native backend required');
      const platform = backend === 'mlx' ? 'darwin' : 'win32';
      const ltx = selectedCase === LTX_CATALOG_CASE;
      const plan = ltx ? await ltxCatalogAssetPlan(platform) : await tieredDescriberInstallPlan(selectedCase, platform);
      const report = {case:selectedCase, backend, ...pinnedModelDispatch(selectedCase, backend, {macRunner:arg('--mac-runner','cv-validation')}), ...(ltx ? {assetPlan:plan} : {installPlan:plan})};
      if (process.argv.includes('--resolve')) report.resolved = await resolveInstallFiles(plan);
      process.stdout.write(JSON.stringify(report, null, 2) + '\n');
    } catch(error) { process.stderr.write(`${error.message}\n`); process.exitCode=1; }
  } else if (process.argv.includes('--workflow-preflight')) {
    try {
      const prepared = workflowEnvironment(process.env);
      assert(process.env.GITHUB_ENV && process.env.GITHUB_OUTPUT, 'workflow command files required');
      await appendFile(process.env.GITHUB_ENV, prepared.environment);
      await appendFile(process.env.GITHUB_OUTPUT, prepared.output);
    } catch(error) { process.stderr.write(`${error.message}\n`); process.exitCode=1; }
  } else {
    try {
      const checkOnly=process.argv.includes('--check-only'), buildOnly=process.argv.includes('--build-only');
      admission(process.env,process.platform,{execute:!checkOnly&&!buildOnly});
      if (!checkOnly && !buildOnly && process.env.LOAD_PROGRESS_CASE!=='ort_cpu' && await enterMacMetalExecution(3600)) { /* existing lease helper owns child */ }
      else await run(process.env,{checkOnly,buildOnly});
    } catch(error) { process.stderr.write(`${error.message}\n`); process.exitCode=1; }
  }
}
