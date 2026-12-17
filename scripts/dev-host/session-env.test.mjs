import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const script = path.join(path.dirname(fileURLToPath(import.meta.url)), "session-env.sh");
const skip = process.platform !== "darwin" && "session-env.sh runs on macOS only";

// A worktree plus a fake `dev-host` on PATH. Its `env` prints the arguments it got as an export
// and logs every call, so a test can count how often the script ran it.
function fixture(t) {
  const dir = realpathSync(mkdtempSync(path.join(tmpdir(), "session-env-")));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const worktree = path.join(dir, "wt");
  mkdirSync(worktree);
  execFileSync("git", ["init", "-q", worktree]);
  const bin = path.join(dir, "bin");
  mkdirSync(bin);
  const log = path.join(dir, "calls");
  writeFileSync(
    path.join(bin, "dev-host"),
    [
      "#!/bin/sh",
      `echo "$1" >>'${log}'`,
      'if [ "$1" = check ]; then',
      '  [ -z "${FAKE_CHECK_FAIL:-}" ] || { echo "the root marker is missing" >&2; exit 1; }',
      "  exit 0",
      "fi",
      "shift",
      '[ -z "${FAKE_ENV_SLEEP:-}" ] || exec sleep "$FAKE_ENV_SLEEP"',
      '[ -z "${FAKE_ENV_FAIL:-}" ] || { echo "cannot open slots.lock: Operation not permitted" >&2; exit 1; }',
      "echo \"export CARGO_TARGET_DIR='/slot'\"", // dev-host: allow-path test fixture
      "echo \"export FAKE_ARGS='$*'\"",
      'echo "a stdout line that is not an export"',
      "",
    ].join("\n"),
  );
  chmodSync(path.join(bin, "dev-host"), 0o755);
  const scratch = path.join(dir, "tmp");
  mkdirSync(scratch);
  const envFile = path.join(dir, "claude-env");
  writeFileSync(envFile, "");
  const run = (args, { input = "", env = {} } = {}) => {
    const base = {
      ...process.env,
      PATH: `${bin}:/usr/bin:/bin`,
      DEV_HOST_ROOT: "/root-under-test",
      TMPDIR: scratch,
      CLAUDE_PROJECT_DIR: worktree,
      CLAUDE_ENV_FILE: envFile,
    };
    delete base.CARGO_TARGET_DIR;
    return spawnSync(script, args, { input, encoding: "utf8", env: { ...base, ...env } });
  };
  const calls = () => (existsSync(log) ? readFileSync(log, "utf8").trim().split("\n") : []);
  return { worktree, envFile, run, calls };
}

test("the Claude hook appends this worktree's slot and session scratch to CLAUDE_ENV_FILE", { skip }, (t) => {
  const { worktree, envFile, run } = fixture(t);
  const result = run(["claude"], { input: '{"session_id": "abc-123", "source": "startup"}' });
  assert.equal(result.status, 0, result.stderr);
  assert.equal(
    result.stdout,
    "dev-host: Rust builds go to this worktree's build slot (CARGO_TARGET_DIR) and temp files to TMPDIR, both under /root-under-test.\n",
  );
  assert.equal(
    readFileSync(envFile, "utf8"),
    `export CARGO_TARGET_DIR='/slot'\nexport FAKE_ARGS='--format sh --project sceneworks --worktree ${worktree} --session abc-123'\n`, // dev-host: allow-path test fixture
  );
});

test("sh mode prints the exports keyed on the given session, once per session", { skip }, (t) => {
  const { worktree, envFile, run, calls } = fixture(t);
  const expected = `export CARGO_TARGET_DIR='/slot'\nexport FAKE_ARGS='--format sh --project sceneworks --worktree ${worktree} --session thread-9'\n`; // dev-host: allow-path test fixture
  for (let i = 0; i < 2; i++) {
    const result = run(["sh", "thread-9"]);
    assert.deepEqual([result.status, result.stdout, result.stderr], [0, expected, ""]);
  }
  assert.deepEqual(calls(), ["check", "env"]);
  assert.equal(readFileSync(envFile, "utf8"), "");
});

test("a root the session can't write (a sandbox) exports nothing, stays quiet and isn't retried in sh mode", { skip }, (t) => {
  const { worktree, envFile, run, calls } = fixture(t);
  const claude = run(["claude"], { input: "{}", env: { FAKE_ENV_FAIL: "1" } });
  assert.equal(
    claude.stdout,
    `dev-host: env failed or took over 4 s, so Rust builds in this session go to ${worktree}/target: cannot open slots.lock: Operation not permitted\n`, // dev-host: allow-path test fixture
  );
  assert.equal(readFileSync(envFile, "utf8"), "");
  for (let i = 0; i < 2; i++) {
    const sh = run(["sh", "x"], { env: { FAKE_ENV_FAIL: "1" } });
    assert.deepEqual([sh.status, sh.stdout, sh.stderr], [0, "", ""]);
  }
  assert.deepEqual(calls(), ["check", "env", "check", "env"]);
});

test("a dev-host env stuck on the slot lock is abandoned after 4 s", { skip }, (t) => {
  const { worktree, envFile, run } = fixture(t);
  const started = Date.now();
  const result = run(["claude"], { input: "{}", env: { FAKE_ENV_SLEEP: "30" } });
  assert.ok(Date.now() - started < 10_000, "the script waited for the stuck command");
  assert.equal(result.stdout, `dev-host: env failed or took over 4 s, so Rust builds in this session go to ${worktree}/target\n`); // dev-host: allow-path test fixture
  assert.equal(readFileSync(envFile, "utf8"), "");
});

test("a CARGO_TARGET_DIR the caller already set is left alone", { skip }, (t) => {
  const { envFile, run, calls } = fixture(t);
  const result = run(["claude"], { input: "{}", env: { CARGO_TARGET_DIR: "/mine" } }); // dev-host: allow-path test fixture
  assert.equal(result.status, 0, result.stderr);
  assert.equal(result.stdout, "dev-host: CARGO_TARGET_DIR is already set (/mine); left unchanged.\n");
  assert.equal(readFileSync(envFile, "utf8"), "");
  assert.deepEqual(calls(), []);
});

test("a failed dev-host check names the problem and exports nothing", { skip }, (t) => {
  const { worktree, envFile, run } = fixture(t);
  const result = run(["claude"], { input: "{}", env: { FAKE_CHECK_FAIL: "1" } });
  assert.equal(result.status, 0, result.stderr);
  assert.equal(result.stdout, `dev-host: check failed, so Rust builds in this session go to ${worktree}/target: the root marker is missing\n`); // dev-host: allow-path test fixture
  assert.equal(readFileSync(envFile, "utf8"), "");
  assert.equal(run(["sh", "x"], { env: { FAKE_CHECK_FAIL: "1" } }).stdout, "");
});
