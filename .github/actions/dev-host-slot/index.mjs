// Exports this job's dev-host build slot and scratch folder (SW-F366 E4). See action.yml.
import { execFile } from 'node:child_process';
import { appendFile, realpath } from 'node:fs/promises';
import { relative, isAbsolute, resolve } from 'node:path';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
import { devHostBinary } from '../../../scripts/lib/cargo-target-dir.mjs';

const run = promisify(execFile);
const inside = (child, parent) => { const r = relative(parent, child); return r === '' || (!r.startsWith('..') && !isAbsolute(r)); };

export async function selectSlot(env, { execute = run, platform = process.platform } = {}) {
  if (platform === 'win32') throw Error('Windows jobs take their slot from cleanup-runner-storage (cargo-slot: true)');
  if (!env.DEV_HOST_ROOT) {
    console.log('dev-host-slot: no DEV_HOST_ROOT on this runner, so cargo keeps its default build folder');
    return null;
  }
  if (!env.GITHUB_ENV) throw Error('dev-host-slot needs GITHUB_ENV');
  const root = await realpath(env.DEV_HOST_ROOT);
  const args = ['env', '--format', 'github', '--project', env.INPUT_PROJECT || 'sceneworks',
    '--worktree', resolve(env.INPUT_WORKTREE || env.GITHUB_WORKSPACE),
    '--session', `actions-${env.GITHUB_RUN_ID}-${env.GITHUB_RUN_ATTEMPT}-${env.GITHUB_JOB}`];
  if (env.INPUT_WARM === 'true') args.push('--warm');
  const { stdout } = await execute(devHostBinary(env, platform), args, { env });
  const values = Object.fromEntries(stdout.trim().split(/\r?\n/).map((line) => {
    const i = line.indexOf('=');
    return [line.slice(0, i), line.slice(i + 1)];
  }));
  for (const name of ['CARGO_TARGET_DIR', 'TMPDIR']) {
    if (!values[name] || !(inside(values[name], root) || inside(values[name], env.DEV_HOST_ROOT))) throw Error(`dev-host env gave ${name}=${values[name] ?? ''}, not a folder under ${root}`);
  }
  await appendFile(env.GITHUB_ENV, `CARGO_TARGET_DIR=${values.CARGO_TARGET_DIR}\nTMPDIR=${values.TMPDIR}\n`); // dev-host: allow-path value checked to lie under DEV_HOST_ROOT
  console.log(`dev-host-slot: CARGO_TARGET_DIR=${values.CARGO_TARGET_DIR} TMPDIR=${values.TMPDIR}`); // dev-host: allow-path value checked to lie under DEV_HOST_ROOT
  return values;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  selectSlot(process.env).catch((error) => {
    console.log(`::error::${error.message}`);
    process.exitCode = 1;
  });
}
