import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { npmCommand, runNpm } from "./run-npm.mjs";

const bump = ["version", "1.2.3-rc.1+build.5", "--no-git-tag-version", "--allow-same-version"];

test("POSIX launches npm directly", () => {
  assert.deepEqual(npmCommand(bump, { platform: "linux" }), { file: "npm", args: bump, options: {} });
});

test("Windows launches the npm.cmd shim through cmd.exe", () => {
  const command = npmCommand(bump, { platform: "win32", env: { ComSpec: "C:\\Windows\\system32\\cmd.exe" } });
  assert.equal(command.file, "C:\\Windows\\system32\\cmd.exe");
  assert.deepEqual(command.args, ["/d", "/s", "/c", `"npm.cmd ${bump.join(" ")}"`]);
  assert.equal(command.options.windowsVerbatimArguments, true);
  assert.equal(npmCommand(bump, { platform: "win32", env: {} }).file, "cmd.exe");
});

test("Windows rejects arguments cmd.exe could reinterpret", () => {
  for (const arg of ["", "a b", "1.2.3&calc", "%PATH%", "^1.2.3", 'a"b', "a|b", "a>b", "a\nb", "!x!"]) {
    assert.throws(() => npmCommand(["version", arg], { platform: "win32", env: {} }), /not safe/, JSON.stringify(arg));
  }
});

test("a real npm bumps a package in the requested directory and reports failures", () => {
  const dir = mkdtempSync(join(tmpdir(), "run npm "));
  try {
    const manifest = join(dir, "package.json");
    writeFileSync(manifest, JSON.stringify({ name: "run-npm-fixture", version: "1.0.0" }));
    runNpm(["version", "1.2.3", "--no-git-tag-version", "--allow-same-version"], { cwd: dir, stdio: "pipe" });
    assert.equal(JSON.parse(readFileSync(manifest, "utf8")).version, "1.2.3");
    assert.throws(() => runNpm(["version", "not-a-version", "--no-git-tag-version"], { cwd: dir, stdio: "pipe" }));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
