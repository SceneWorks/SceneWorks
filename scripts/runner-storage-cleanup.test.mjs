import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, writeFile, readFile, rm, link } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { disposableTargets, mossOwner, retiredOwners, sweepMoss, runAttempt, prepareDevHost, devHostFolder, main } from '../.github/actions/cleanup-runner-storage/index.mjs';

const execute = promisify(execFile);
const here = resolve(dirname(fileURLToPath(import.meta.url)), '../.github/actions/cleanup-runner-storage');
const day = 86400000;
const now = Date.parse('2026-10-27T12:00:00Z');
const runtime = root => ({ root, hfHome: join(root, 'hf'), backend: 'cuda', sourceSha: 'a'.repeat(40), inferenceSha: 'b'.repeat(40) });

test('Windows workflows register post cleanup before cache uploads are registered', async () => {
  const repo = resolve(here, '../../..');
  const action = await readFile(join(here, 'action.yml'), 'utf8');
  assert.match(action, /post: index\.mjs\s+post-if: always\(\)/);
  if (existsSync(join(repo, '.github/workflows/windows-candle.yml'))) {
    const workflow = await readFile(join(repo, '.github/workflows/windows-candle.yml'), 'utf8');
    assert.ok(workflow.indexOf('uses: ./.github/actions/cleanup-runner-storage') >= 0);
    assert.ok(workflow.indexOf('uses: ./.github/actions/cleanup-runner-storage') < workflow.indexOf('uses: ./.github/actions/prepare-rust-runner'));
    const mossPath = join(repo, '.github/workflows/moss-edit-terminal.yml');
    if (existsSync(mossPath)) {
      const moss = await readFile(mossPath, 'utf8');
      assert.match(moss, /ref: \$\{\{ github.workflow_sha \}\}\s+path: runner-storage-tooling\s+sparse-checkout: \.github\/actions\/cleanup-runner-storage/);
      assert.ok(moss.indexOf('uses: ./runner-storage-tooling/.github/actions/cleanup-runner-storage') < moss.indexOf('node source\\scripts\\moss-edit-terminal-actions.mjs smoke'));
      assert.match(moss, /cleanup-runner-storage\s+with:\s+moss: 'true'/);
    }
  } else {
    const workflow = await readFile(join(repo, '.github/workflows/ci.yml'), 'utf8');
    for (const name of ['windows-cuda-check', 'windows-cuda']) {
      const block = workflow.split(`\n  ${name}:`)[1].split(/\n  [\w-]+:/)[0];
      const register = block.indexOf('uses: ./.github/actions/cleanup-runner-storage');
      assert.ok(register >= 0 && register < block.indexOf('uses: Swatinem/rust-cache@'), name);
    }
  }
});

test('managed workflows register owned storage and confirm publication before post cleanup', async () => {
  const repo = resolve(here, '../../..');
  const names = existsSync(join(repo, '.github/workflows/h3-finetune-terminal.yml')) ? ['h3-finetune-terminal.yml', 'memory-catalog-campaign.yml'] : ['model-inference-proofs.yml'];
  for (const name of names) {
    const workflow = await readFile(join(repo, '.github/workflows', name), 'utf8');
    assert.match(workflow, /dev-host: 'true'/);
    assert.match(workflow, /DEV_HOST_WORK_UPLOADS_COMPLETE=true/);
    assert.match(workflow, /steps\.\w+_artifact\.outcome == 'success'/);
    assert.ok(workflow.indexOf('dev-host:') < workflow.lastIndexOf('uses: actions/upload-artifact@'));
  }
  if (names.includes('memory-catalog-campaign.yml')) {
    const memory = await readFile(join(repo, '.github/workflows/memory-catalog-campaign.yml'), 'utf8');
    assert.doesNotMatch(memory, /INFERENCE_CLONE_DIR: 'D:\\memory-catalog-inference'/);
    assert.match(memory, /INFERENCE_CLONE_DIR=\$env:DEV_HOST_ROOT\\cache\\memory-catalog-inference/);
    assert.match(memory, /ADAPTER=%CARGO_TARGET_DIR%\\release\\memory-candle-adapter\.exe/);
    assert.ok(memory.indexOf('Keep workflow tooling outside product source checks') < memory.indexOf('Check out workflow-owned storage tooling'));
  }
});

async function fixture(t, base = tmpdir()) {
  const path = await mkdtemp(join(base, 'runner-storage-test-'));
  t.after(async () => {
    const full = resolve(path);
    assert.equal(dirname(full), resolve(base));
    assert.ok(full.startsWith(join(resolve(base), 'runner-storage-test-')));
    await rm(full, { recursive: true, force: true });
  });
  return path;
}

test('only checkout targets and the exact current MOSS attempt are disposable', () => {
  const workspace = resolve('runner/repo/repo');
  const current = resolve(workspace, '../moss-sc-26752/moss-execute-123-2-cuda');
  const env = { GITHUB_RUN_ID: '123', GITHUB_RUN_ATTEMPT: '2', MOSS_ROOT: current, CARGO_TARGET_DIR: resolve('shared/target') }; // dev-host: allow-path test fixture
  assert.deepEqual(disposableTargets(workspace, env), [resolve(workspace, 'target'), resolve(workspace, 'source/target'), resolve(workspace, 'inference/target'), resolve(current, 'target')]); // dev-host: allow-path test fixture
  for (const bad of [resolve('shared/moss-execute-123-2-cuda'), resolve(workspace, '../moss-sc-26752/moss-execute-123-1-cuda')]) {
    assert.equal(disposableTargets(workspace, { ...env, MOSS_ROOT: bad }).length, 3);
  }
});

test('MOSS ownership binds the namespace, backend, source pair and private HF leaf', () => {
  const root = resolve('moss-execute-123-2-cuda');
  assert.deepEqual(mossOwner(root, runtime(root)), { run: '123', attempt: '2', root });
  for (const patch of [{ root: resolve('another') }, { hfHome: resolve('shared') }, { backend: 'mlx' }, { sourceSha: 'unknown' }]) assert.equal(mossOwner(root, { ...runtime(root), ...patch }), null);
  assert.equal(mossOwner(resolve('moss-bundle-123-2'), runtime(resolve('moss-bundle-123-2'))), null);
});

test('retain current, unknown and active owners, the newest two completed owners, and a full day of recovery', () => {
  const rows = [1, 2, 3, 4, 5].map(i => ({ run: String(i), status: 'completed', updated_at: new Date(now - i * day).toISOString() }));
  rows.push({ run: '6', status: 'in_progress', updated_at: new Date(now - 20 * day).toISOString() });
  rows.push({ run: '7', status: 'queued', updated_at: new Date(now - 20 * day).toISOString() });
  rows.push({ run: '8', status: 'completed', updated_at: 'unknown' });
  assert.deepEqual(retiredOwners(rows, now, '5').map(o => o.run), ['3', '4']);
  assert.deepEqual(retiredOwners(rows.slice(0, 3).map(o => ({ ...o, updated_at: new Date(now - 3600000).toISOString() })), now, '99'), []);
});

test('a completed attempt stays protected while a later attempt of its run is active', async t => {
  const run = { id: 123, run_attempt: 1, repository: { full_name: 'SceneWorks/SceneWorks' }, status: 'completed', updated_at: new Date(now - 5 * day).toISOString() };
  const replies = [run, { ...run, run_attempt: 2, status: 'in_progress' }];
  const urls = [];
  t.mock.method(globalThis, 'fetch', async url => { urls.push(url); return { ok: true, json: async () => replies.shift() }; });
  const value = await runAttempt({ run: '123', attempt: '1' }, { INPUT_TOKEN: 'test-token', GITHUB_REPOSITORY: 'SceneWorks/SceneWorks' });
  assert.equal(value.status, 'in_progress');
  assert.match(urls[0], /\/attempts\/1$/);
  assert.match(urls[1], /\/runs\/123$/);
});

async function mossFixture(t) {
  const root = await fixture(t), workspace = join(root, 'repo/repo');
  await mkdir(workspace, { recursive: true });
  const parent = resolve(workspace, '../moss-sc-26752');
  const owners = [];
  for (let i = 1; i <= 4; i++) {
    const path = join(parent, `moss-execute-${i}-1-cuda`);
    await mkdir(join(path, 'hf'), { recursive: true });
    await writeFile(join(path, 'runtime.json'), JSON.stringify(runtime(path)));
    owners.push(path);
  }
  const removed = [], calls = [];
  const storage = async (mode, path) => {
    if (['moss', 'cargo'].includes(mode)) removed.push(path);
    return { status: ['inspect-parent', 'moss-inputs'].includes(mode) ? 'verified' : 'removed', inputs: [] };
  };
  const attempt = async owner => { calls.push(owner.run); return { status: 'completed', updated_at: new Date(now - Number(owner.run) * day).toISOString() }; };
  return { workspace, parent, owners, removed, calls, storage, attempt, now, env: { GITHUB_RUN_ID: '99' } };
}

test('MOSS sweep deletes only expired owned leaves and rechecks completion', async t => {
  const f = await mossFixture(t);
  await sweepMoss(f.workspace, f.env, f);
  assert.deepEqual(f.removed, [join(f.owners[2], 'hf'), join(f.owners[3], 'hf')]);
  assert.equal(f.calls.filter(run => run === '3').length, 2);
  assert.equal(f.calls.filter(run => run === '1').length, 1);
});

test('MOSS sweep preserves explicit and bundle-referenced cache inputs', async t => {
  const f = await mossFixture(t), bundle = join(f.parent, 'moss-bundle-88-1');
  await mkdir(bundle);
  await writeFile(join(bundle, 'campaign.json'), JSON.stringify({ backends: { cuda: { hfHome: join(f.owners[3], 'hf') } } }));
  await sweepMoss(f.workspace, { ...f.env, MOSS_HF_HOME: join(f.owners[2], 'hf') }, f);
  assert.deepEqual(f.removed, []);
});

test('MOSS sweep preserves cache inputs referenced by a different listener', async t => {
  const f = await mossFixture(t);
  const storage = async (mode, path) => mode === 'moss-inputs' ? { status: 'verified', inputs: [join(f.owners[2], 'hf')] } : f.storage(mode, path);
  await sweepMoss(f.workspace, f.env, { ...f, storage });
  assert.deepEqual(f.removed, [join(f.owners[3], 'hf')]);
});

test('MOSS sweep skips if cross-listener inputs cannot be read', async t => {
  const f = await mossFixture(t);
  const storage = async (mode, path) => mode === 'moss-inputs' ? { status: 'skipped', reason: 'unreadable listener' } : f.storage(mode, path);
  await sweepMoss(f.workspace, f.env, { ...f, storage });
  assert.deepEqual(f.removed, []);
});

test('an API or ownership failure prevents the historical sweep', async t => {
  const f = await mossFixture(t);
  await sweepMoss(f.workspace, f.env, { ...f, attempt: async () => { throw Error('HTTP 403'); } });
  assert.deepEqual(f.removed, []);
  await writeFile(join(f.owners[0], 'runtime.json'), '{invalid');
  await sweepMoss(f.workspace, f.env, f);
  assert.deepEqual(f.removed, []);
});

test('a rerun which becomes active during the sweep retains its old cache', async t => {
  const f = await mossFixture(t), seen = new Set();
  const attempt = async o => {
    const result = await f.attempt(o);
    if (o.run === '3' && seen.has(o.run)) result.status = 'in_progress';
    seen.add(o.run); return result;
  };
  await sweepMoss(f.workspace, f.env, { ...f, attempt });
  assert.deepEqual(f.removed, [join(f.owners[3], 'hf')]);
});

test('a run which finishes again during the sweep gets a new recovery window', async t => {
  const f = await mossFixture(t), seen = new Set();
  const attempt = async o => {
    const result = await f.attempt(o);
    if (o.run === '3' && seen.has(o.run)) result.updated_at = new Date(now - 1000).toISOString();
    seen.add(o.run); return result;
  };
  await sweepMoss(f.workspace, f.env, { ...f, attempt });
  assert.deepEqual(f.removed, [join(f.owners[3], 'hf')]);
});

async function powershell(script, data) {
  const payload = Buffer.from(JSON.stringify(data)).toString('base64');
  const source = Buffer.from(join(here, 'storage.ps1')).toString('base64');
  const command = `$ErrorActionPreference='Stop'; . ([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('${source}'))) -Library; $fixture=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('${payload}'))|ConvertFrom-Json; ${script}`;
  const { stdout } = await execute('powershell.exe', ['-NoProfile', '-NonInteractive', '-EncodedCommand', Buffer.from(command, 'utf16le').toString('base64')], { windowsHide: true });
  return stdout.trim();
}

test('Windows deletion removes only a validated Cargo target and respects active Cargo locks', { skip: process.platform !== 'win32' }, async t => {
  const root = await fixture(t), target = join(root, 'target'); // dev-host: allow-path test fixture
  await mkdir(join(target, 'debug'), { recursive: true });
  await writeFile(join(target, '.rustc_info.json'), '{}');
  await writeFile(join(target, 'debug/.cargo-lock'), '');
  await writeFile(join(root, 'source.rs'), 'source');
  const blocked = await powershell(`$h=[IO.File]::Open(($fixture.target+'\\debug\\.cargo-lock'),[IO.FileMode]::Open,[IO.FileAccess]::ReadWrite,[IO.FileShare]::ReadWrite);try { try { Remove-StorageLeaf $fixture.target $fixture.root cargo $false @() 1|Out-Null;throw 'unexpected deletion' } catch { if(-not (Test-Path -LiteralPath $fixture.target)){throw};'blocked' } }finally{$h.Dispose()}`, { root, target });
  assert.equal(blocked, 'blocked');
  const output = JSON.parse(await powershell('Remove-StorageLeaf $fixture.target $fixture.root cargo $false @() 1 | ConvertTo-Json -Compress', { root, target }));
  assert.equal(output.status, 'removed');
  assert.equal(await readFile(join(root, 'source.rs'), 'utf8'), 'source');
});

test('Windows guards reject escaped paths, links, recent model writes and other active jobs', { skip: process.platform !== 'win32' }, async t => {
  const root = await fixture(t), target = join(root, 'target'); // dev-host: allow-path test fixture
  await mkdir(target); await writeFile(join(target, '.rustc_info.json'), '{}');
  const data = { root, target };
  assert.equal(await powershell(`try{Remove-StorageLeaf $fixture.target ($fixture.root+'\\other') cargo $true @() 1|Out-Null;throw 'allowed'}catch{if($_.Exception.Message -eq 'allowed'){throw};'blocked'}`, data), 'blocked');
  assert.equal(await powershell(`$link=$fixture.root+'\\linked';New-Item -ItemType Junction -Path $link -Target $fixture.target|Out-Null;try{try{Get-StorageTree $link|Out-Null;throw 'allowed'}catch{if($_.Exception.Message -eq 'allowed'){throw};'blocked'}}finally{[IO.Directory]::Delete($link)}`, data), 'blocked');
  assert.equal(await powershell(`$link=$fixture.root+'\\linked';New-Item -ItemType Junction -Path $link -Target $fixture.target|Out-Null;try{try{Assert-OrdinaryAncestors ($link+'\\.rustc_info.json');throw 'allowed'}catch{if($_.Exception.Message -eq 'allowed'){throw};'blocked'}}finally{[IO.Directory]::Delete($link)}`, data), 'blocked');
  assert.equal(await powershell(`$hf=$fixture.root+'\\hf';New-Item -ItemType Directory -Path $hf|Out-Null;Set-Content -LiteralPath ($hf+'\\weights') -Value 'fixture';try{Remove-StorageLeaf $hf $fixture.root moss $false @() 1|Out-Null;throw 'allowed'}catch{if($_.Exception.Message -eq 'allowed'){throw};'blocked'}`, data), 'blocked');
  const blockers = JSON.parse(await powershell(`@((Get-StorageBlocker $fixture.target moss @([pscustomobject]@{ProcessId=2;Name='Runner.Worker.exe';CommandLine='worker';ExecutablePath='C:\\runner\\Runner.Worker.exe'}) 1),(Get-StorageBlocker $fixture.target cargo @([pscustomobject]@{ProcessId=3;Name='test.exe';CommandLine='';ExecutablePath=($fixture.target+'\\debug\\test.exe')}) 1))|ConvertTo-Json -Compress`, data));
  assert.match(blockers[0], /Another Actions/);
  assert.match(blockers[1], /references/);
});

test('dev-host job folders are accepted in the root and per-host layouts only', () => {
  const root = resolve(tmpdir(), 'dev-host-root');
  assert.equal(devHostFolder(root, join(root, 't', '1234abcd')), root);
  assert.equal(devHostFolder(root, join(root, 'hosts', 'MICHAEL-TRX50', 't', '1234abcd')), join(root, 'hosts', 'MICHAEL-TRX50'));
  for (const work of [join(root, 'hosts', 't', '1234abcd'), join(root, 'other', 'host', 't', '1234abcd'), join(root, 'hosts', 'h', 'x', '1234abcd'),
    join(root, 'hosts', 'h', 't', 'not-hex'), join(dirname(root), 't', '1234abcd'), join(root, 'hosts', 'h', 'sub', 't', '1234abcd')]) {
    assert.equal(devHostFolder(root, work), null, work);
  }
});

test('job-work cleanup accepts both dev-host layouts and refuses other parents', { skip: process.platform !== 'win32' }, async () => {
  const data = { root: 'D:\\dev-host' };
  const check = parent => powershell(`if (Test-DevHostJobParent '${parent}' $fixture.root) { 'yes' } else { 'no' }`, data);
  assert.equal(await check('D:\\dev-host\\t'), 'yes');
  assert.equal(await check('D:\\dev-host\\hosts\\MICHAEL-TRX50\\t'), 'yes');
  assert.equal(await check('D:\\dev-host\\hosts\\t'), 'no');
  assert.equal(await check('D:\\dev-host\\other\\h\\t'), 'no');
  assert.equal(await check('D:\\dev-host\\hosts\\h\\x'), 'no');
  assert.equal(await check('D:\\dev-host\\hosts\\h\\sub\\t'), 'no');
  assert.equal(await check('D:\\elsewhere\\t'), 'no');
});

test('dev-host setup binds a fresh invocation, preserves Cargo consumers and keeps downloads on E', { skip: process.platform !== 'win32' }, async t => {
  // dev-host before 0.2.0 keeps job folders in <root>\\t; 0.2.0 and later in <root>\\hosts\\<host>\\t.
  const managed = process.env.DEV_HOST_ROOT && [join(process.env.DEV_HOST_ROOT, 't'), join(process.env.DEV_HOST_ROOT, 'hosts', process.env.COMPUTERNAME ?? '', 't')].find(dir => existsSync(dir));
  const base = managed || process.env.RUNNER_TEMP || tmpdir();
  if (!/^D:[\\/]/i.test(base)) { t.skip('A D: fixture directory is required for the Windows host storage policy'); return; }
  const root = await fixture(t, base), work = join(root, 't/1234abcd'), binary = join(root, 'dev-host.exe');
  await mkdir(work, { recursive: true }); await writeFile(binary, 'fixture');
  const env = { ...process.env, DEV_HOST_ROOT: root, DEV_HOST_BIN: binary, GITHUB_REPOSITORY: 'SceneWorks/test', GITHUB_WORKSPACE: root, GITHUB_RUN_ID: '123', GITHUB_RUN_ATTEMPT: '2', GITHUB_JOB: 'proof', RUNNER_NAME: 'runner', GITHUB_ENV: join(root, 'env'), GITHUB_STATE: join(root, 'state'), CARGO_TARGET_DIR: 'existing-target' }; // dev-host: allow-path test fixture
  const calls = [];
  const run = async (_binary, args) => { calls.push(args); return { stdout: args[0] === '--version' ? 'dev-host 0.1.1' : args[0] === 'check' ? 'ok' : `CARGO_TARGET_DIR=ignored\nTMPDIR=${work}\nTEMP=${work}\nTMP=${work}\n` }; }; // dev-host: allow-path test fixture
  const exports = await prepareDevHost(env, { run, nonce: 'owned-invocation' });
  assert.equal(exports.DEV_HOST_JOB_ROOT, work);
  assert.equal(exports.HF_HOME, 'E:\\huggingface');
  assert.equal(exports.HF_HUB_CACHE, 'E:\\huggingface\\hub');
  assert.doesNotMatch(await readFile(env.GITHUB_ENV, 'utf8'), /CARGO_TARGET_DIR/);
  assert.equal(JSON.parse(await readFile(join(work, '.actions-owner.json'), 'utf8')).nonce, 'owned-invocation');
  assert.ok(calls.some(args => args.includes('actions-123-2-owned-invocation')));
  await assert.rejects(prepareDevHost(env, { run, nonce: 'other-invocation' }), /already contains work/);
  const slotWork = join(root, 't/2345abcd'), target = join(root, 'build/managed-slot');
  await mkdir(slotWork, { recursive: true }); await mkdir(target, { recursive: true });
  const slotRun = async (_binary, args) => ({ stdout: args[0] === '--version' ? 'dev-host 0.1.1' : args[0] === 'check' ? 'ok' : `CARGO_TARGET_DIR=${target}\nTMPDIR=${slotWork}\n` }); // dev-host: allow-path metadata-only allocator fixture inside the test's managed root
  const slotExports = await prepareDevHost({ ...env, 'INPUT_CARGO-SLOT': 'true' }, { run: slotRun, nonce: 'managed-slot' });
  assert.equal(slotExports.CARGO_TARGET_DIR, target);
  assert.match(await readFile(env.GITHUB_ENV, 'utf8'), /CARGO_TARGET_DIR=/); // dev-host: allow-path asserts an environment export, not a filesystem path
  // dev-host 0.2.0 and later keep job folders and build slots in hosts/<host>/.
  // A rejected call has already claimed its job folder, so each call gets a fresh one.
  const own = join(root, 'hosts/HOST'), hostedWork = join(own, 't/3456abcd'), rejectedWork = join(own, 't/6789abcd'), hostedTarget = join(own, 'build/managed-slot');
  for (const dir of [hostedWork, rejectedWork, hostedTarget]) await mkdir(dir, { recursive: true });
  const hostedRun = (cargo, tmp = hostedWork) => async (_binary, args) => ({ stdout: args[0] === '--version' ? 'dev-host 0.3.1' : args[0] === 'check' ? 'ok' : `CARGO_TARGET_DIR=${cargo}\nTMPDIR=${tmp}\n` }); // dev-host: allow-path test fixture
  await assert.rejects(prepareDevHost({ ...env, 'INPUT_CARGO-SLOT': 'true' }, { run: hostedRun(target, rejectedWork), nonce: 'root-slot' }), /outside its managed build slots/);
  const rootRun = async (_binary, args) => ({ stdout: args[0] === '--version' ? 'dev-host 0.1.1' : args[0] === 'check' ? 'ok' : `CARGO_TARGET_DIR=${hostedTarget}\nTMPDIR=${join(root, 't/5678abcd')}\n` }); // dev-host: allow-path test fixture
  await mkdir(join(root, 't/5678abcd'), { recursive: true });
  await assert.rejects(prepareDevHost({ ...env, 'INPUT_CARGO-SLOT': 'true' }, { run: rootRun, nonce: 'hosted-slot-for-root-work' }), /outside its managed build slots/);
  const hostedExports = await prepareDevHost({ ...env, 'INPUT_CARGO-SLOT': 'true' }, { run: hostedRun(hostedTarget), nonce: 'hosted-slot' });
  assert.equal(hostedExports.DEV_HOST_JOB_ROOT, hostedWork);
  assert.equal(hostedExports.CARGO_TARGET_DIR, hostedTarget);
  const strayWork = join(root, 'other/HOST/t/4567abcd'); await mkdir(strayWork, { recursive: true });
  await assert.rejects(prepareDevHost(env, { run: async (_b, args) => ({ stdout: args[0] === '--version' ? 'dev-host 0.3.1' : args[0] === 'check' ? 'ok' : `TMPDIR=${strayWork}\n` }), nonce: 'stray' }), /unexpected job temp directory/);
});

test('post-job cleanup checks each job folder against its own t/ parent in both layouts', { skip: process.platform !== 'win32' }, async t => {
  const root = await fixture(t);
  for (const work of [join(root, 't', '1234abcd'), join(root, 'hosts', 'HOST', 't', '2345abcd')]) {
    await mkdir(work, { recursive: true });
    const calls = [];
    await main({ RUNNER_ENVIRONMENT: 'self-hosted', GITHUB_WORKSPACE: root, STATE_registered: 'true', STATE_dev_host_root: work, DEV_HOST_ROOT: root, DEV_HOST_WORK_UPLOADS_COMPLETE: 'true' },
      { storage: async (...args) => { calls.push(args); return { status: 'skipped' }; } });
    assert.deepEqual(calls.filter(call => call[0] === 'job-work'), [['job-work', work, dirname(work)]]);
  }
});

test('failed or unconfirmed publication preserves owned job work', { skip: process.platform !== 'win32' }, async t => {
  const root = await fixture(t), work = join(root, 't/1234abcd'); await mkdir(work, {recursive:true});
  await writeFile(join(work,'recovery'), 'keep');
  await main({RUNNER_ENVIRONMENT:'self-hosted', GITHUB_WORKSPACE:root, STATE_registered:'true', STATE_dev_host_root:work, DEV_HOST_ROOT:root});
  assert.equal(await readFile(join(work,'recovery'),'utf8'), 'keep');
});

test('Actions dev-host input reaches setup and post state, and failed barriers never start work', { skip: process.platform !== 'win32' }, async t => {
  const root=await fixture(t), state=join(root,'state'), prepared=[];
  const env={RUNNER_ENVIRONMENT:'self-hosted',GITHUB_WORKSPACE:root,GITHUB_STATE:state,'INPUT_DEV-HOST':'true'};
  await main(env,{storage:async mode=>{assert.equal(mode,'barrier');return {status:'registered'};},prepare:async received=>prepared.push(received)});
  assert.deepEqual(prepared,[env]); assert.equal(await readFile(state,'utf8'),'registered=true\n');
  await assert.rejects(main(env,{storage:async()=>({status:'skipped'}),prepare:async()=>assert.fail('barrier bypassed')}),/safety barrier/);
});

test('job cleanup retains mismatched owners and live files without deleting siblings', { skip: process.platform !== 'win32' }, async t => {
  const root = await fixture(t), work = join(root, '1234abcd'); await mkdir(work);
  const owner = { repository: 'SceneWorks/test', run: '123', attempt: '2', job: 'proof', runner: 'runner', nonce: 'owned' };
  await writeFile(join(work, '.actions-owner.json'), JSON.stringify(owner));
  await writeFile(join(work, 'a-evidence'), 'keep'); await writeFile(join(work, 'z-live'), 'keep');
  const setup = `$env:GITHUB_REPOSITORY='SceneWorks/test';$env:GITHUB_RUN_ID='123';$env:GITHUB_RUN_ATTEMPT='2';$env:GITHUB_JOB='proof';$env:RUNNER_NAME='runner';$env:STATE_dev_host_nonce='owned';`;
  const data = { root, work };
  assert.equal(await powershell(`${setup}$env:GITHUB_RUN_ATTEMPT='3';try{Remove-StorageLeaf $fixture.work $fixture.root job-work $false @() 1|Out-Null;throw 'allowed'}catch{if($_.Exception.Message -eq 'allowed'){throw};'blocked'}`, data), 'blocked');
  assert.equal(await powershell(`${setup}$h=[IO.File]::Open(($fixture.work+'\\z-live'),[IO.FileMode]::Open,[IO.FileAccess]::ReadWrite,[IO.FileShare]::ReadWrite);try{try{Remove-StorageLeaf $fixture.work $fixture.root job-work $false @() 1|Out-Null;throw 'allowed'}catch{if($_.Exception.Message -eq 'allowed'){throw};'blocked'}}finally{$h.Dispose()}`, data), 'blocked');
  assert.equal(await readFile(join(work, 'a-evidence'), 'utf8'), 'keep');
  assert.equal(await powershell(`${setup}$child=Start-Process powershell.exe -ArgumentList @('-NoProfile','-NonInteractive','-Command','Start-Sleep -Seconds 30') -WorkingDirectory $fixture.work -WindowStyle Hidden -PassThru;try{try{Remove-StorageLeaf $fixture.work $fixture.root job-work $false @() 1|Out-Null;throw 'allowed'}catch{if($_.Exception.Message -eq 'allowed'){throw};'blocked'}}finally{Stop-Process -Id $child.Id -Force}`, data), 'blocked');
  assert.equal(await readFile(join(work, 'a-evidence'), 'utf8'), 'keep');
  const result = JSON.parse(await powershell(`${setup}Remove-StorageLeaf $fixture.work $fixture.root job-work $false @() 1|ConvertTo-Json -Compress`, data));
  assert.equal(result.status, 'removed');
});

test('job cleanup deduplicates hard links while preserving readers through any alias', { skip: process.platform !== 'win32' }, async t => {
  const root=await fixture(t), work=join(root,'1234abcd'); await mkdir(work);
  const owner={repository:'SceneWorks/test',run:'123',attempt:'2',job:'proof',runner:'runner',nonce:'owned'};
  await writeFile(join(work,'.actions-owner.json'),JSON.stringify(owner));
  const source=join(root,'shared-model'); await writeFile(source,'model fixture');
  await link(source,join(work,'model-first')); await link(source,join(work,'model-second'));
  const setup=`$env:GITHUB_REPOSITORY='SceneWorks/test';$env:GITHUB_RUN_ID='123';$env:GITHUB_RUN_ATTEMPT='2';$env:GITHUB_JOB='proof';$env:RUNNER_NAME='runner';$env:STATE_dev_host_nonce='owned';`;
  const data={root,work,source};
  assert.equal(await powershell(`${setup}$h=[IO.File]::Open($fixture.source,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite);try{try{Remove-StorageLeaf $fixture.work $fixture.root job-work $false @() 1|Out-Null;throw 'allowed'}catch{if($_.Exception.Message -eq 'allowed'){throw};'blocked'}}finally{$h.Dispose()}`,data),'blocked');
  assert.equal(await readFile(join(work,'model-second'),'utf8'),'model fixture');
  const result=JSON.parse(await powershell(`${setup}Remove-StorageLeaf $fixture.work $fixture.root job-work $false @() 1|ConvertTo-Json -Compress`,data));
  assert.equal(result.status,'removed'); assert.equal(await readFile(source,'utf8'),'model fixture');
});
