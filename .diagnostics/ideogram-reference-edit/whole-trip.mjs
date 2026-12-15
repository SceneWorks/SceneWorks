#!/usr/bin/env node
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { request as httpRequest } from 'node:http';
import { mkdir, mkdtemp, readFile, realpath, rename, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';

const command = promisify(execFile);
const modelId = 'ideogram_4_6_dev';
const family = 'ideogram-4-6-dev';
const legacyIds = ['ideogram_4', 'ideogram_4_turbo'];
const baseRepo = 'ideogram-ai/Ideogram-4.6-dev';
const baseRevision = '3293483fef40536b15b2edbb9696ecb870432493';
const sourceCursor = '8712a47eef70d9d49ccee34edce695191c2eee06';
const defaultRoot = '/Users/michael/.codex/worktrees/sw-f403-app/SceneWorks';
const authorText = 'A teal circle resting on a pale yellow background in soft daylight.';
const authorEdit = 'Change the circle in reference 1 to the orange color of the circle in reference 2.';
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const exactSha = /^[a-f0-9]{40}$/;

const args = new Set(process.argv.slice(2));
assert(process.argv.length === args.size + 2 && [...args].every(value => ['--dry', '--live', '--4k', '--magic', '--pair'].includes(value)),
  'Use --dry or --live, optionally --4k, --magic, or --pair');
assert(!(args.has('--dry') && args.has('--live')), 'Choose dry or live');
const live = args.has('--live');
const big = args.has('--4k');
const textSize = big ? [4096, 4096] : args.has('--pair') ? [512, 512] : [1024, 1024];
const firstSize = big ? [4096, 4096] : args.has('--pair') ? [512, 384] : [1025, 769];
const secondSize = big ? [2048, 2048] : [480, 704];
const root = await realpath(process.env.SW_SMOKE_APP_ROOT ?? defaultRoot);
const load = relative => import(pathToFileURL(path.join(root, relative)).href);
const [
  { assertOwnedHealth, boundApiUrl, assertServedPng },
  { syntheticPng },
  { ideogram46Advanced, ideogram46FromRecipe, validateIdeogram46Prompt },
] = await Promise.all([
  load('scripts/flux3-image-klein-app-lifecycle.mjs'),
  load('scripts/qwen-image-2-1-app-lifecycle.mjs'),
  load('apps/web/src/ideogram46.js'),
]);
const optionAliases = JSON.parse(await readFile(path.join(root, 'apps/web/src/optionUpgradeMetadata.json'), 'utf8')).aliases;

function jobBody(projectId, catalog, { mode, prompt, referenceAssetIds, size, options, seed = 16402, tier = 'bf16',
  steps = 12, gpu }) {
  assert.equal(catalog.id, modelId);
  validateIdeogram46Prompt(prompt, options);
  return {
    projectId, model: modelId, mode, prompt, negativePrompt: '', seed,
    width: size[0], height: size[1], count: 1, variant: tier, loras: [],
    ...(referenceAssetIds.length ? { referenceAssetIds } : {}),
    ...(gpu ? { requestedGpu: gpu } : {}),
    advanced: { ...ideogram46Advanced(options), steps },
  };
}

function replay(projectId, catalog, recipe, gpu) {
  const raw = recipe.rawAdapterSettings;
  const options = ideogram46FromRecipe(recipe);
  const size = options.matchFirst ? [0, 0] : raw.ideogram46RequestedSize ??
    [recipe.normalizedSettings.width, recipe.normalizedSettings.height];
  return jobBody(projectId, catalog, {
    mode: recipe.mode, prompt: recipe.prompt, referenceAssetIds: raw.referenceAssetIds ??
      recipe.normalizedSettings.referenceAssetIds ?? [],
    size, options, seed: recipe.seed, steps: raw.steps ?? raw.numInferenceSteps,
    tier: raw.quantTier ?? 'bf16', gpu,
  });
}

function sameEdit(actual, expected) {
  for (const field of ['model', 'mode', 'prompt', 'seed', 'width', 'height', 'count', 'variant', 'referenceAssetIds']) {
    assert.deepEqual(actual[field], expected[field], `edit replay differs in ${field}`);
  }
  assert.deepEqual(actual.advanced?.ideogram46, expected.advanced?.ideogram46, 'edit replay changed the Dev controls');
  assert.equal(actual.advanced?.enhancePrompt, expected.advanced?.enhancePrompt, 'edit replay changed prompt mode');
  assert.equal(actual.advanced?.steps, expected.advanced?.steps, 'edit replay changed the sampling steps');
}

function editCase(projectId, catalog, refs, tier, gpu) {
  return jobBody(projectId, catalog, { mode: 'edit_image', prompt: authorEdit,
    size: args.has('--pair') ? firstSize : [0, 0], referenceAssetIds: refs,
    options: { promptMode: 'raw', matchFirst: !args.has('--pair'), snapback: !live },
    tier, gpu });
}

function provePositive(job, body) {
  assert.equal(job.type, body.mode === 'edit_image' ? 'image_edit' : 'image_generate');
  assert.equal(job.projectId, body.projectId);
  for (const key of ['mode', 'model', 'prompt', 'seed', 'width', 'height', 'count']) {
    assert.deepEqual(job.payload?.[key], body[key], `typed job changed ${key}`);
  }
  assert.deepEqual(job.payload?.referenceAssetIds ?? [], body.referenceAssetIds ?? []);
  assert.equal(job.payload?.advanced?.enhancePrompt, body.advanced.enhancePrompt);
  assert.equal(job.payload?.advanced?.ideogram46?.snapback, false);
}

function assertRecipe(recipe, body, size) {
  assert.equal(recipe.model, modelId);
  assert.equal(recipe.mode, body.mode);
  assert.equal(recipe.prompt, body.prompt, 'the saved recipe must retain the authored prompt');
  assert.equal(recipe.seed, body.seed);
  const normalized = recipe.normalizedSettings;
  assert.equal(normalized.family, family);
  assert.deepEqual([normalized.width, normalized.height], size, 'normalized recipe must retain delivered size');
  const refs = body.referenceAssetIds ?? [];
  assert.deepEqual(normalized.referenceAssetIds, refs, 'normalized recipe lost ordered reference slots');
  const raw = recipe.rawAdapterSettings;
  assert.equal(raw.realModelInference, true);
  assert.deepEqual(raw.referenceAssetIds, refs, 'raw recipe lost ordered reference slots');
  assert.deepEqual(raw.ideogram46RequestedSize, [body.width, body.height], 'raw size intent must stay independent of rendered size');
  assert.equal(raw.ideogram46?.snapback, body.advanced.ideogram46.snapback);
  assert.equal(raw.enhancePrompt, body.advanced.enhancePrompt);
  if (body.advanced.enhancePrompt) {
    assert.equal(raw.promptEnhancement?.outcome, 'enhanced', 'Magic Prompt must complete without falling back');
    assert.equal(raw.promptEnhancement.originalPrompt, body.prompt, 'Magic Prompt changed the authored prompt');
    assert(typeof raw.promptEnhancement.effectivePrompt === 'string'
      && raw.promptEnhancement.effectivePrompt !== body.prompt, 'Magic Prompt must retain a separate effective caption');
  }
}

// The library upgrades old option names when it reads a recipe: it adds the current name and keeps
// the old one. The sidecar and the job result keep the recipe as the worker wrote it.
function asLibraryReads(recipe) {
  const upgraded = structuredClone(recipe);
  const raw = upgraded.rawAdapterSettings;
  for (const { key, aliases } of optionAliases.filter(rule => rule.location === 'advanced')) {
    const alias = aliases.find(name => Object.hasOwn(raw, name));
    if (alias && !Object.hasOwn(raw, key)) raw[key] = raw[alias];
  }
  return upgraded;
}

async function git(...argv) {
  return (await command('git', ['-C', root, ...argv])).stdout.trim();
}

const head = await git('rev-parse', 'HEAD');
if (!live) {
  await git('cat-file', '-e', sourceCursor);
  const catalog = { id: modelId, family };
  const refs = ['synthetic-first', 'synthetic-second'];
  const request = editCase('synthetic-project', catalog, refs, 'bf16');
  const recipe = { model: modelId, adapter: 'mlx_ideogram_4_6_dev', mode: 'edit_image',
    prompt: authorEdit, seed: 16402, loras: [],
    normalizedSettings: { family, width: firstSize[0], height: firstSize[1], referenceAssetIds: refs, count: 1 },
    rawAdapterSettings: { realModelInference: true, referenceAssetIds: refs,
      ideogram46RequestedSize: [0, 0], enhancePrompt: false, ideogram46: { snapback: true }, steps: 12, quantTier: 'bf16' } };
  assertRecipe(recipe, request, firstSize);
  sameEdit(replay(request.projectId, catalog, recipe), request);
  assert.throws(() => sameEdit({ ...request, referenceAssetIds: [...refs].reverse() }, request), /referenceAssetIds/);
  assert.throws(() => assertRecipe({ ...recipe,
    normalizedSettings: { ...recipe.normalizedSettings, width: 0 } }, request, firstSize), /delivered size/);
  const a = syntheticPng(false, ...firstSize), b = syntheticPng(true, ...secondSize);
  assertServedPng(a, a, ...firstSize);
  assertServedPng(b, b, ...secondSize);
  assert.notEqual(sha(a), sha(b));
  const text = jobBody('synthetic-project', catalog, { mode: 'text_to_image', prompt: authorText,
    size: textSize, referenceAssetIds: [], options: { promptMode: 'magic', matchFirst: false, snapback: false } });
  const textRecipe = { ...recipe, mode: text.mode, prompt: text.prompt,
    normalizedSettings: { family, width: textSize[0], height: textSize[1], referenceAssetIds: [], count: 1 },
    rawAdapterSettings: { ...recipe.rawAdapterSettings, referenceAssetIds: [],
      ideogram46RequestedSize: textSize, enhancePrompt: true, ideogram46: { snapback: false },
      promptEnhancement: { outcome: 'enhanced', originalPrompt: authorText, effectivePrompt: 'Synthetic caption for the dry assertion.' } } };
  assertRecipe(textRecipe, text, textSize);
  assert.throws(() => assertRecipe({ ...textRecipe, prompt: 'Synthetic caption for the dry assertion.' }, text, textSize),
    /retain the authored prompt/);
  console.log(JSON.stringify({ status: 'dry-validated', appSource: head, sourceCursor,
    fixtures: [{ size: firstSize, sha256: sha(a) }, { size: secondSize, sha256: sha(b) }],
    textSize, replay: 'rebuilt the typed request from the saved recipe and production Dev options' }, null, 2));
} else {
  await execute();
}

async function execute() {
  const env = process.env;
  assert(exactSha.test(env.SW_SMOKE_APP_SHA ?? '') && env.SW_SMOKE_APP_SHA === head,
    'The smoke client requires the selected exact App checkout SHA');
  assert.equal(await git('status', '--porcelain'), '', 'The live smoke requires a clean App checkout');
  assert(exactSha.test(env.SW_SMOKE_INFERENCE_SHA ?? ''), 'The live smoke requires the exact inference pin');
  const lock = await readFile(path.join(root, 'Cargo.lock'), 'utf8');
  const locked = new Set([...lock.matchAll(/source = "git\+https:\/\/github\.com\/SceneWorks\/inference\?rev=[a-f0-9]{40}#([a-f0-9]{40})"/g)].map(match => match[1]));
  assert.deepEqual([...locked], [env.SW_SMOKE_INFERENCE_SHA], 'The checkout lock must agree with the requested native pin');
  assert.equal(env.SW_SMOKE_LICENSE_ACK, '1', 'Use installed weights with the publisher terms already accepted');
  assert(path.isAbsolute(env.SW_SMOKE_STATE ?? '') && path.isAbsolute(env.SW_SMOKE_API_LOG ?? ''),
    'Owned App state and API log must be absolute paths');
  const state = await realpath(env.SW_SMOKE_STATE);
  assert(path.isAbsolute(env.SW_SMOKE_MODEL_STORAGE ?? ''), 'An owned model storage root is required');
  const storage = await realpath(env.SW_SMOKE_MODEL_STORAGE);
  const backend = env.SW_SMOKE_BACKEND;
  assert(['mlx', 'candle'].includes(backend), 'Choose the exact native backend');
  const workerId = env.SW_SMOKE_WORKER_ID;
  const gpu = env.SW_SMOKE_GPU_ID;
  assert(typeof workerId === 'string' && workerId.length > 6 && gpu, 'An owned registered native worker ID and GPU ID are required');
  const pid = Number(env.SW_SMOKE_API_PID);
  assert(Number.isSafeInteger(pid) && pid > 1, 'An owned API process ID is required');
  const alive = () => process.kill(pid, 0);
  alive();
  const url = boundApiUrl(await readFile(await ownedPath(env.SW_SMOKE_API_LOG, state), 'utf8'));
  assert(url, 'The owned API log must contain its loopback listener event');
  const tier = env.SW_SMOKE_TIER ?? 'bf16';
  assert(['bf16', 'q4', 'q8', ...(backend === 'candle' ? ['fp8', 'nf4', 'int8-convrot'] : [])].includes(tier), 'The tier must be native on the selected backend');

  const output = path.join(path.dirname(fileURLToPath(import.meta.url)), 'whole-trip-evidence');
  await mkdir(output, { recursive: true, mode: 0o700 });
  const evidence = await mkdtemp(path.join(output, backend + '-'));
  const receipt = { status: 'running', appSource: head, inferenceRevision: env.SW_SMOKE_INFERENCE_SHA,
    backend, workerId, tier, checks: [], events: [] };
  const save = async () => {
    const temporary = path.join(evidence, '.receipt.tmp');
    await writeFile(temporary, JSON.stringify(receipt, null, 2) + '\n', { mode: 0o600 });
    await rename(temporary, path.join(evidence, 'receipt.json'));
  };
  const check = async (name, value) => { receipt.checks.push({ name, ...value }); await save(); };

  async function exchange(method, route, body, { binary = false } = {}) {
    alive();
    // The first job in a fresh app state hashes all 38 GB of installed weights before the API answers.
    const jobRoute = route === '/api/v1/image/jobs';
    const limits = { '/api/v1/models': 240_000, '/api/v1/image/jobs': 900_000 };
    const signal = AbortSignal.timeout(limits[route] ?? 60_000);
    let health, response;
    try { health = await fetch(url + '/api/v1/health', { signal, redirect: 'error' }); }
    catch { throw new Error('Owned API health endpoint is unavailable'); }
    assert.equal(health.status, 200);
    await assertOwnedHealth(await health.json(), state);
    try {
      response = jobRoute ? await postJson(url + route, body, signal)
        : await fetch(url + route, { method, signal, redirect: 'error',
        headers: body && !(body instanceof FormData) ? { 'content-type': 'application/json' } : undefined,
        body: body && !(body instanceof FormData) ? JSON.stringify(body) : body });
    } catch (error) { throw new Error(`The owned API request did not finish (${error.name}): ${method} ${route}`); }
    const value = binary
      ? Buffer.from(await response.arrayBuffer())
      : await response.json().catch(() => null);
    alive();
    return { status: response.status, value };
  }
  async function must(method, route, body, options) {
    const result = await exchange(method, route, body, options);
    assertAccepted(result);
    return result.value;
  }
  const jobs = id => '/api/v1/jobs/' + encodeURIComponent(id);
  const projectRoute = (id, resource = '') => '/api/v1/projects/' + encodeURIComponent(id) + resource;
  const allModels = () => must('GET', '/api/v1/models');
  const workers = () => must('GET', '/api/v1/workers');
  const catalogRow = rows => rows.find(row => row.id === modelId);
  const variantRow = model => model.variants?.find(row => row.variant === tier) ??
    (tier === 'bf16' ? model : undefined);
  const chosenDownload = model => model.downloads?.find(row => row.variant === tier && row.coRequisite !== true);

  async function completed(jobId, owner, seconds) {
    const started = Date.now();
    let last;
    let queuedAt = Date.now();
    while (Date.now() - started < 1000 * seconds) {
      const job = await must('GET', jobs(jobId));
      assert(!job.workerId || job.workerId === owner, 'A foreign worker claimed the isolated job');
      const verifying = job.status === 'pending_verification';
      if (verifying) queuedAt = Date.now();
      const event = { id: jobId, status: job.status, stage: job.stage, workerId: job.workerId, backend: job.backend,
        ...(verifying ? { message: job.message, progress: job.progress } : {}) };
      const signature = JSON.stringify(event);
      if (signature !== last) { last = signature; receipt.events.push(event); await save(); }
      assert(!['failed', 'canceled'].includes(job.status), job.error ?? 'Owned job failed or canceled');
      if (job.status === 'completed') {
        assert.equal(job.workerId, owner);
        return job;
      }
      if (!job.workerId && Date.now() - queuedAt > 300_000) throw new Error('Owned job remained unclaimed');
      await new Promise(resolve => setTimeout(resolve, 1500));
    }
    throw new Error('Owned job exceeded its wait budget');
  }

  async function submit(body, expectedSize, label) {
    const accepted = await submitJob(() => exchange('POST', '/api/v1/image/jobs', body), save, receipt);
    provePositive(accepted, body);
    receipt.events.push({ id: accepted.id, status: accepted.status, label });
    await save();
    const job = await completed(accepted.id, workerId, 2700);
    provePositive(job, body);
    assert.equal(job.backend, backend);
    const adapter = backend + '_ideogram_4_6_dev';
    assert.equal(job.result?.model, modelId);
    assert.equal(job.result?.adapter, adapter);
    const assets = await must('GET', projectRoute(body.projectId, '/assets'));
    const generated = assets.filter(item => item.lineage?.jobId === job.id);
    assert.equal(generated.length, 1, 'The project library must have one image from the completed job');
    const [asset] = generated;
    if (job.result?.assetIds) assert.deepEqual(job.result.assetIds, [asset.id]);
    assert(asset && asset.projectId === body.projectId && asset.lineage?.jobId === job.id,
      'Job result, owned project library and lineage must identify the same image');
    const media = await ownedPath(path.join(project.path, asset.file.path), project.path);
    const side = await ownedPath(media.replace(/\.png$/, '.sceneworks.json'), project.path);
    const sidecar = JSON.parse(await readFile(side, 'utf8'));
    // Keep the result before any check can fail, so a failed check does not cost another GPU run.
    const evidenceImage = label.replaceAll(' ', '-') + '.png';
    await writeFile(path.join(evidence, evidenceImage), await readFile(media), { mode: 0o600, flag: 'wx' });
    await writeFile(path.join(evidence, 'recipes.json'), JSON.stringify({ sidecar: sidecar.recipe,
      library: asset.recipe, jobResult: job.result.assets?.[0]?.recipe ?? null }, null, 2), { mode: 0o600 });
    assert.deepEqual(asLibraryReads(sidecar.recipe), asset.recipe, 'Library hydration changed the persisted recipe');
    if (job.result.assets?.length) assert.deepEqual(asLibraryReads(job.result.assets[0].recipe), asset.recipe);
    if (job.result.generationSetId) assert.equal(asset.generationSetId, job.result.generationSetId);
    assert.deepEqual([asset.file.width, asset.file.height], expectedSize);
    assertRecipe(asset.recipe, body, expectedSize);
    const encoded = asset.file.path.split('/').map(encodeURIComponent).join('/');
    const bytes = await must('GET', projectRoute(body.projectId, '/files/' + encoded), undefined, { binary: true });
    assertServedPng(bytes, await readFile(media), ...expectedSize);
    await check(label, { evidenceImage, jobId: job.id, assetId: asset.id, sha256: sha(bytes),
      deliveredSize: expectedSize, orderedReferences: asset.recipe.normalizedSettings.referenceAssetIds,
      requestedSize: asset.recipe.rawAdapterSettings.ideogram46RequestedSize,
      authoredPrompt: asset.recipe.prompt, seed: asset.recipe.seed, stepCount: asset.recipe.rawAdapterSettings.steps, snapback: asset.recipe.rawAdapterSettings.ideogram46?.snapback,
      effectivePrompt: asset.recipe.rawAdapterSettings.promptEnhancement?.effectivePrompt ?? null });
    return asset.recipe;
  }

  let project;
  try {
    const inventory = await workers();
    const owner = inventory.find(row => row.id === workerId);
    assert(owner && owner.status === 'idle' && owner.gpuId === gpu && owner.capabilities?.includes('gpu'),
      'The exact native worker must be idle in the isolated app');
    if (backend === 'candle') assert(owner.capabilities.includes('candle'));
    else assert(owner.gpuName === 'Apple Silicon (MLX)' && !owner.capabilities.includes('candle'));
    assert(inventory.filter(row => row.capabilities?.includes('gpu')).every(row => row.id === workerId),
      'The isolated app must expose only its chosen native GPU worker');
    const catalog = await allModels();
    const model = catalogRow(catalog);
    assert(model?.family === family && model.gated === true && model.credentialHost === 'huggingface.co'
      && model.requiresLicenseAcknowledgment === true, 'The exact gated Ideogram 4.6 Dev entry must be present');
    for (const id of legacyIds) {
      const legacy = catalog.find(item => item.id === id);
      assert(legacy?.family === 'ideogram' && !legacy.downloads?.some(row => row.repo === baseRepo),
        'Both legacy entries must retain their own model family and source');
    }
    const source = chosenDownload(model);
    assert(source?.provider === 'huggingface' && exactSha.test(source.revision ?? ''));
    if (['bf16', 'q4', 'q8'].includes(tier)) assert(source.repo === baseRepo && source.revision === baseRevision);
    const installedVariant = variantRow(model);
    const installed = model;
    const previouslyVerifiedInstall = env.SW_SMOKE_EDIT_ONLY === '1' && tier === 'bf16';
    const cachedSnapshot = path.join(storage, 'models--ideogram-ai--Ideogram-4.6-dev', 'snapshots', baseRevision);
    if (!previouslyVerifiedInstall) {
      assert.equal(installedVariant?.installState, 'installed', 'Stage a verified model install before the offline run');
    }
    const installedRoot = await ownedPath(installedVariant?.installedPath || cachedSnapshot, storage);
    let affineManifestSha256;
    if (['q4', 'q8'].includes(tier)) {
      const manifest = await ownedPath(path.join(installedRoot, source.localDerivation.weightsFile), installedRoot);
      const bytes = await readFile(manifest);
      assert.equal(bytes.length, source.localDerivation.weightsBytes);
      affineManifestSha256 = sha(bytes);
      assert.equal(affineManifestSha256, source.localDerivation.weightsSha256);
    } else {
      const snapshotRoot = path.basename(installedRoot) === source.revision ? installedRoot
        : await ownedPath(path.join(installedRoot, 'snapshots', source.revision), storage);
      assert.equal(path.basename(snapshotRoot), source.revision, 'Installed snapshot path must name the exact revision');
      const license = source.files?.find(name => name.endsWith('/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL'));
      assert(license, 'Catalog must include the pinned agreement as an installed file');
      await ownedPath(path.join(snapshotRoot, license), storage);
    }
    await check('Verified installed model and legacy identities', { repository: source.repo,
      resolvedRevision: source.revision, catalogInstallState: installedVariant?.installState,
      affineManifestSha256, legacy: legacyIds });

    project = await must('POST', '/api/v1/projects', { name: 'Ideogram 4.6 local smoke test' });
    await ownedPath(project.path, path.join(state, 'data', 'projects'));
    const refs = [];
    for (const [index, size] of [firstSize, secondSize].entries()) {
      const bytes = syntheticPng(index === 1, ...size);
      const form = new FormData();
      form.append('file', new Blob([bytes], { type: 'image/png' }), 'synthetic-reference-' + index + '.png');
      const asset = await must('POST', projectRoute(project.id, '/assets'), form);
      assert.equal(asset.projectId, project.id);
      assert(asset.id && !refs.includes(asset.id));
      refs.push(asset.id);
      await check('authored reference upload', { ordinal: index, assetId: asset.id, sha256: sha(bytes), size });
    }

    if (!args.has('--pair')) {
      const before = await must('GET', projectRoute(project.id, '/assets'));
      const refused = await exchange('POST', '/api/v1/image/jobs', {
        ...editCase(project.id, installed, refs, tier, gpu), width: 0, height: 1024,
      });
      assert([400, 422].includes(refused.status) && !refused.value?.id
        && JSON.stringify(refused.value ?? {}).includes('specify both width and height'),
        'Typed API must reject mixed auto-size dimensions');
      const legacyResponses = [];
      for (const id of legacyIds) {
        const mismatch = await exchange('POST', '/api/v1/image/jobs', {
          ...editCase(project.id, installed, refs, tier, gpu), model: id, width: 512, height: 512,
        });
        assert([400, 422].includes(mismatch.status) && !mismatch.value?.id
          && JSON.stringify(mismatch.value ?? {}).includes('advanced.ideogram46 requires Ideogram 4.6 Dev'),
          'A legacy model must reject Dev-specific controls');
        legacyResponses.push({ model: id, statusCode: mismatch.status });
      }
      const after = await must('GET', projectRoute(project.id, '/assets'));
      assert.deepEqual(after.map(asset => asset.id).sort(), before.map(asset => asset.id).sort(),
        'A rejected request changed the project library');
      await check('typed edit rejection', { statusCode: refused.status, legacy: legacyResponses });
    }

    const text = jobBody(project.id, installed, { mode: 'text_to_image', prompt: authorText,
      referenceAssetIds: [], size: textSize, options: { promptMode: args.has('--magic') ? 'magic' : 'raw',
        matchFirst: false, snapback: false }, tier, gpu });
    if (env.SW_SMOKE_EDIT_ONLY !== '1') await submit(text, textSize, 'ordinary typed text generation');
    assert.equal(env.SW_SMOKE_EDIT_ONLY, '1');
    assert(args.has('--pair'));
    const edit = editCase(project.id, installed, refs, tier, gpu);
    const recipe = await submit(edit, firstSize, args.has('--pair') ? 'ordered two-reference edit' : 'ordered two-reference edit and first-reference sizing');
    const next = replay(project.id, installed, recipe, gpu);
    sameEdit(next, edit);
    if (!args.has('--pair')) await submit(next, firstSize, 'saved Studio recipe replay');
    receipt.status = 'passed';
  } catch (error) {
    receipt.status = 'failed';
    receipt.failure = redact(error.message, env);
    throw new Error(receipt.failure);
  } finally {
    await save();
    console.log(`Evidence saved to ${evidence}`);
  }
}

function assertAccepted({ status, value }) {
  assert(status >= 200 && status < 300, `Owned API request failed (HTTP ${status}): ${value?.detail ?? 'no detail'}`);
}

// SW-7527: model-file verification no longer runs inside the request. A slow first check must be
// accepted as a pending_verification job, never refused with the old five-minute 409.
async function submitJob(send, save, receipt) {
  const started = Date.now();
  const result = await send();
  const timedOut = result.status === 409 && result.value?.detail?.startsWith('Model-file verification timed out');
  receipt.events.push({ label: 'job request answered', statusCode: result.status, jobStatus: result.value?.status,
    seconds: Math.round((Date.now() - started) / 100) / 10 });
  await save();
  assert(!timedOut, 'The API still refused the first Generate with the model-file verification timeout');
  assertAccepted(result);
  return result.value;
}

// Built-in fetch stops after 300 seconds without response headers, whatever its signal allows.
function postJson(target, body, signal) {
  return new Promise((resolve, reject) => {
    const request = httpRequest(target, { method: 'POST', signal, headers: { 'content-type': 'application/json' } }, async response => {
      try {
        const chunks = [];
        for await (const chunk of response) chunks.push(chunk);
        const text = Buffer.concat(chunks).toString('utf8');
        resolve({ status: response.statusCode, json: async () => JSON.parse(text) });
      } catch (error) { reject(error); }
    });
    request.once('error', reject);
    request.end(JSON.stringify(body));
  });
}

async function ownedPath(file, root) {
  const actual = await realpath(file);
  const relative = path.relative(await realpath(root), actual);
  assert(relative && !path.isAbsolute(relative) && relative !== '..' && !relative.startsWith('..' + path.sep),
    'App path escaped its owned root');
  return actual;
}

function redact(value, env) {
  const secrets = [env.HF_TOKEN].filter(Boolean);
  for (const secret of secrets) value = value.replaceAll(secret, '[redacted]');
  return value.slice(0, 300);
}
