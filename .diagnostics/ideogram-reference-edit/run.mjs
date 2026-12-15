import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import { cp, mkdir, mkdtemp, open, readFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';

const app = process.cwd();
const scratch = dirname(fileURLToPath(import.meta.url));
const load = name => import(pathToFileURL(join(app, 'scripts', name)).href);
const { assertOwnedHealth, bindOwnedEnv, boundApiUrl } = await load('flux3-image-klein-app-lifecycle.mjs');
const { buildChildEnv } = await load('qwen-image-2-1-app-lifecycle.mjs');
const state = await mkdtemp(join(process.env.EDIT_PROOF_STATE, 'state-'));
const trusted = join(state, 'data/cache/trusted-pinned-files');
const model = join(state, 'data/models/ideogram-ai__Ideogram-4.6-dev');
for (const directory of [trusted, model, join(state, 'credentials'), join(state, 'xet')]) {
  await mkdir(directory, { recursive: true });
}
const ledger = '8358905fa7f0780a461726ba0036ec8f13c965c32efed155cbf45455455459c4.json';
await cp(join(scratch, ledger), join(trusted, ledger));
await cp(join(scratch, '.sceneworks-download-complete.json'), join(model, '.sceneworks-download-complete.json'));
await cp(join(app, 'config'), join(state, 'config'), { recursive: true });
const workerId = 'ideogram-offline-' + process.pid;
const identity = {state, workerId};
const hub = process.env.EDIT_PROOF_HUB;
const weights = dirname(hub);
const childEnv = buildChildEnv({PATH:process.env.PATH, HOME:state, TMPDIR:state}, {
  ...identity, weights, hub, xet:join(state, 'xet')
});
Object.assign(childEnv, {
  HF_HUB_OFFLINE:'1', TRANSFORMERS_OFFLINE:'1', SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE:'1',
  SCENEWORKS_MLX_MEMORY_CAP_GB:process.env.SW_SMOKE_EDIT_ONLY === '1' ? '48' : '40',
  ...(process.env.PMETAL_METALLIB_PATH ? {PMETAL_METALLIB_PATH:process.env.PMETAL_METALLIB_PATH} : {})
});
const exe = process.env.EDIT_PROOF_BIN;
const processes = [];
async function launch(command, args, env, name) {
  const log = await open(join(state, name + '.log'), 'wx', 0o600);
  try {
    const child = spawn(command, args, {env, stdio:['ignore',log.fd,log.fd]});
    const done = new Promise((yes, no) => {
      child.once('error', no);
      child.once('exit', (code, signal) => yes({code,signal}));
    });
    done.catch(() => {});
    processes.push({child,done});
    return {child,done};
  } finally {
    await log.close();
  }
}
async function wait(check, name) {
  for (let i=0; i<120; i++) {
    assert(processes.every(({child}) => child.exitCode === null && child.signalCode === null), 'Owned process exited before ' + name);
    const result = await check();
    if (result) return result;
    await delay(500);
  }
  throw new Error(name + ' timed out');
}
console.log('Owned proof state ' + state);
try {
  const server = await launch(exe, [], {...bindOwnedEnv(childEnv, identity), SCENEWORKS_RUN_UTILITY_INPROCESS:'0'}, 'api');
  const url = await wait(async () => boundApiUrl(await readFile(join(state,'api.log'),'utf8')), 'loopback listener');
  const get = async pathname => {
    const response = await fetch(url + pathname, {redirect:'error',signal:AbortSignal.timeout(5000)});
    assert.equal(response.status, 200);
    return response.json();
  };
  await wait(async () => {
    const health = await get('/api/v1/health');
    if (health.readiness?.status !== 'ready') return false;
    await assertOwnedHealth(health,state);
    return true;
  }, 'owned API health');
  await launch(exe, [], {...bindOwnedEnv(childEnv, identity, url),SCENEWORKS_WORKER_ONLY:'1'}, 'worker');
  await wait(async () => (await get('/api/v1/workers')).find(row =>
    row.id === workerId && row.status === 'idle' && row.gpuId === 'mlx'), 'native MLX worker');
  const git = args => execFileSync('git', args, {encoding:'utf8'}).trim();
  const client = 'whole-trip.mjs';
  const clientArgs = ['--live', '--pair'];
  const result = await launch(process.execPath,[join(scratch,client),...clientArgs], {
    ...childEnv, SW_SMOKE_APP_ROOT:app, SW_SMOKE_APP_SHA:git(['rev-parse','HEAD']),
    SW_SMOKE_INFERENCE_SHA:'fee979c19705ba4b0ec807185a32396f862ab62e',
    SW_SMOKE_STATE:state, SW_SMOKE_API_LOG:join(state,'api.log'), SW_SMOKE_MODEL_STORAGE:hub,
    SW_SMOKE_BACKEND:'mlx', SW_SMOKE_WORKER_ID:workerId, SW_SMOKE_GPU_ID:'mlx',
    SW_SMOKE_API_PID:String(server.child.pid), SW_SMOKE_LICENSE_ACK:'1',
    SW_SMOKE_EDIT_ONLY: '1'
  },'client');
  assert.equal((await result.done).code,0,'Offline pair client failed. See the owned client and worker logs.');
  console.log(await readFile(join(state,'client.log'),'utf8'));
} finally {
  for (const {child} of processes.reverse()) if (child.exitCode === null && child.signalCode === null) child.kill('SIGTERM');
  await Promise.race([Promise.allSettled(processes.map(x => x.done)),delay(3500)]);
  for (const {child} of processes) if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL');
  // The workflow deletes the state directory, so keep the logs with the uploaded evidence.
  const logs = join(scratch, 'whole-trip-evidence', 'logs');
  await mkdir(logs, {recursive:true});
  for (const name of ['api', 'worker', 'client']) {
    await cp(join(state, name + '.log'), join(logs, name + '.log')).catch(error => console.error(`No ${name} log: ${error.code}`));
  }
}
