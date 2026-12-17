import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { selectSlot } from "./index.mjs";

function job(t, extra = {}) {
  const dir = mkdtempSync(path.join(tmpdir(), "dev-host-slot-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const githubEnv = path.join(dir, "github-env");
  return { dir, githubEnv, env: { DEV_HOST_ROOT: dir, DEV_HOST_BIN: "/bin/dev-host", GITHUB_ENV: githubEnv, GITHUB_WORKSPACE: "/w/SceneWorks/SceneWorks", GITHUB_RUN_ID: "7", GITHUB_RUN_ATTEMPT: "2", GITHUB_JOB: "nax", ...extra } };
}

test("exports the slot and scratch folder dev-host picks, warm when asked", async (t) => {
  const { dir, githubEnv, env } = job(t, { INPUT_WARM: "true" });
  const calls = [];
  const execute = async (bin, args) => { calls.push([bin, args]); return { stdout: `CARGO_TARGET_DIR=${dir}/hosts/h/build/sceneworks/k/slot-0\nTMPDIR=${dir}/hosts/h/t/0123abcd\n` }; }; // dev-host: allow-path test fixture
  await selectSlot(env, { execute, platform: "darwin" });
  assert.equal(readFileSync(githubEnv, "utf8"), `CARGO_TARGET_DIR=${dir}/hosts/h/build/sceneworks/k/slot-0\nTMPDIR=${dir}/hosts/h/t/0123abcd\n`); // dev-host: allow-path test fixture
  assert.deepEqual(calls, [["/bin/dev-host", ["env", "--format", "github", "--project", "sceneworks", "--worktree", "/w/SceneWorks/SceneWorks", "--session", "actions-7-2-nax", "--warm"]]]);
});

test("refuses a folder outside DEV_HOST_ROOT and writes nothing", async (t) => {
  const { githubEnv, env } = job(t);
  const execute = async () => ({ stdout: "CARGO_TARGET_DIR=/elsewhere/target\nTMPDIR=/elsewhere/t\n" }); // dev-host: allow-path test fixture
  await assert.rejects(selectSlot(env, { execute, platform: "darwin" }), /CARGO_TARGET_DIR=\/elsewhere\/target, not a folder under/); // dev-host: allow-path test fixture
  assert.throws(() => readFileSync(githubEnv), /ENOENT/);
});

test("does nothing on a runner without DEV_HOST_ROOT, and refuses Windows", async (t) => {
  const { env } = job(t);
  delete env.DEV_HOST_ROOT;
  assert.equal(await selectSlot(env, { execute: () => assert.fail("no dev-host call"), platform: "darwin" }), null);
  await assert.rejects(selectSlot(env, { platform: "win32" }), /cleanup-runner-storage/);
});
