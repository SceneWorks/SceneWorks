import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { cargoBinary, cargoBuildEnv, cargoTargetDir, devHostBinary } from "./cargo-target-dir.mjs";

const script = fileURLToPath(new URL("./cargo-target-dir.mjs", import.meta.url));
const repo = path.resolve(path.dirname(script), "..", "..");
const noExec = () => assert.fail("cargo must not run when CARGO_TARGET_DIR is set");

test("CARGO_TARGET_DIR answers directly, relative to the workspace root", () => {
  assert.equal(cargoTargetDir("/ws", { env: { CARGO_TARGET_DIR: "/slots/slot-1" }, exec: noExec }), path.resolve("/slots/slot-1")); // dev-host: allow-path test fixture
  assert.equal(cargoTargetDir("/ws", { env: { CARGO_TARGET_DIR: "out" }, exec: noExec }), path.resolve("/ws/out")); // dev-host: allow-path test fixture
});

test("without CARGO_TARGET_DIR, cargo metadata's target_directory answers, once per root", () => {
  const calls = [];
  const exec = (cmd, args, opts) => {
    calls.push([cmd, args, opts.cwd]);
    return JSON.stringify({ target_directory: path.resolve("/configured/target-dir") });
  };
  const root = path.resolve("/ws-config-" + process.pid);
  for (let i = 0; i < 2; i++) assert.equal(cargoTargetDir(root, { env: {}, exec }), path.resolve("/configured/target-dir"));
  assert.deepEqual(calls, [["cargo", ["metadata", "--format-version", "1", "--no-deps"], root]]);
});

test("a cargo failure names the root and cargo's own error", () => {
  const exec = () => { throw Object.assign(new Error("exit 101"), { stderr: "error: could not find `Cargo.toml`\n" }); };
  assert.throws(() => cargoTargetDir("/no-workspace-" + process.pid, { env: {}, exec }),
    /cargo metadata failed in \/no-workspace-\d+, so the build folder is unknown: error: could not find `Cargo.toml`/);
});

test("cargoBinary joins profile and name, with .exe on Windows", () => {
  const env = { CARGO_TARGET_DIR: "/slots/slot-2" }; // dev-host: allow-path test fixture
  assert.equal(cargoBinary("sceneworks-rust-api", { root: "/ws", env, platform: "linux" }), path.join(path.resolve("/slots/slot-2"), "release", "sceneworks-rust-api"));
  assert.equal(cargoBinary("sceneworks-rust-api", { root: "/ws", env, platform: "win32", profile: "debug" }), path.join(path.resolve("/slots/slot-2"), "debug", "sceneworks-rust-api.exe"));
});

test("the command line resolves a relative CARGO_TARGET_DIR against --root without running cargo", () => {
  // Portable: no Rust toolchain needed. The cargo metadata path is covered above with an injected executor.
  const env = { ...process.env, CARGO_TARGET_DIR: "slot-rel" }; // dev-host: allow-path test fixture
  const result = spawnSync(process.execPath, [script, "--root", repo], { env, encoding: "utf8" });
  assert.equal(result.status, 0, result.stderr);
  assert.equal(result.stdout.trim(), path.join(repo, "slot-rel")); // dev-host: allow-path test fixture
});

test("--github-env appends the folder to GITHUB_ENV under the given name", (t) => {
  const dir = mkdtempSync(path.join(tmpdir(), "cargo-target-dir-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const githubEnv = path.join(dir, "github-env");
  const env = { ...process.env, CARGO_TARGET_DIR: path.join(dir, "slot"), GITHUB_ENV: githubEnv }; // dev-host: allow-path test fixture
  const ok = spawnSync(process.execPath, [script, "--github-env", "SCENEWORKS_CARGO_TARGET_DIR"], { env, encoding: "utf8" });
  assert.equal(ok.status, 0, ok.stderr);
  assert.equal(readFileSync(githubEnv, "utf8"), `SCENEWORKS_CARGO_TARGET_DIR=${path.join(dir, "slot")}\n`); // dev-host: allow-path test fixture
  const bad = spawnSync(process.execPath, [script, "--github-env", "not a name"], { env, encoding: "utf8" });
  assert.notEqual(bad.status, 0);
  assert.match(bad.stderr, /--github-env takes a variable name/);
});

test("cargoBuildEnv drops a caller's folder and takes the dev-host slot", () => {
  const calls = [];
  const exec = (bin, args, options) => { calls.push([bin, args, options.env.CARGO_TARGET_DIR]); return "CARGO_TARGET_DIR=/root/hosts/h/build/inference/k/slot-0\nTMPDIR=/root/hosts/h/t/abcd1234\n"; }; // dev-host: allow-path test fixture
  const env = { DEV_HOST_ROOT: "/root", DEV_HOST_BIN: "/bin/dev-host", CARGO_TARGET_DIR: "/private/run/target", KEEP: "1" }; // dev-host: allow-path test fixture
  const out = cargoBuildEnv("/checkouts/inference", { project: "inference", env, exec, platform: "linux" });
  assert.equal(out.CARGO_TARGET_DIR, "/root/hosts/h/build/inference/k/slot-0");
  assert.equal(out.KEEP, "1");
  assert.deepEqual(calls, [["/bin/dev-host", ["env", "--format", "github", "--project", "inference", "--worktree", path.resolve("/checkouts/inference")], undefined]], "dev-host keeps an inherited folder, so it must not see one");
});

test("cargoBuildEnv on Windows drops the job's folder and takes its dev-host slot (SW-F409)", () => {
  const calls = [];
  const exec = (bin, args, options) => { calls.push([bin, args, options.env.CARGO_TARGET_DIR]); return "CARGO_TARGET_DIR=D:\\dev-host\\build\\sceneworks\\k\\slot-1\r\nTEMP=D:\\dev-host\\t\\abcd1234\r\n"; }; // dev-host: allow-path test fixture
  const env = { DEV_HOST_ROOT: "D:\\dev-host", DEV_HOST_BIN: "C:\\bin\\dev-host.exe", CARGO_TARGET_DIR: "D:\\job\\target" }; // dev-host: allow-path test fixture
  assert.equal(cargoBuildEnv("C:\\ws", { env, exec, platform: "win32" }).CARGO_TARGET_DIR, "D:\\dev-host\\build\\sceneworks\\k\\slot-1"); // dev-host: allow-path test fixture
  assert.deepEqual(calls, [["C:\\bin\\dev-host.exe", ["env", "--format", "github", "--project", "sceneworks", "--worktree", path.resolve("C:\\ws")], undefined]]); // dev-host: allow-path test fixture
});

test("devHostBinary on Windows finds the host's installed CLI before PATH", () => {
  const installed = "C:\\dev-host-tools\\dev-host.exe"; // dev-host: allow-path test fixture
  assert.equal(devHostBinary({}, "win32", (candidate) => candidate === installed), installed);
  assert.equal(devHostBinary({ LOCALAPPDATA: "C:\\Users\\m\\AppData\\Local" }, "win32", () => true), installed); // dev-host: allow-path test fixture
  assert.equal(devHostBinary({}, "win32", () => false), "dev-host");
  assert.equal(devHostBinary({ DEV_HOST_BIN: "X:\\dh.exe" }, "win32", () => true), "X:\\dh.exe"); // dev-host: allow-path test fixture
});

test("cargoBuildEnv without DEV_HOST_ROOT leaves cargo its default folder", () => {
  const out = cargoBuildEnv("/ws", { env: { CARGO_TARGET_DIR: "/private/run/target" }, exec: noExec, platform: "linux" }); // dev-host: allow-path test fixture
  assert.equal("CARGO_TARGET_DIR" in out, false);
});

test("cargoBuildEnv names the worktree when dev-host refuses", () => {
  const exec = () => { throw Object.assign(new Error("exit 1"), { stderr: "DEV_HOST_ROOT has no .dev-host-root marker\n" }); };
  assert.throws(() => cargoBuildEnv("/ws", { env: { DEV_HOST_ROOT: "/root", DEV_HOST_BIN: "x" }, exec, platform: "linux" }),
    /dev-host env failed for \/ws, so its build slot is unknown: DEV_HOST_ROOT has no \.dev-host-root marker/);
});
