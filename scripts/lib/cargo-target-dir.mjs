#!/usr/bin/env node
// Where cargo puts this workspace's build output. Agent sessions and dev-host CI jobs set
// CARGO_TARGET_DIR to a build slot outside the checkout, so nothing may assume <repo>/target;
// CARGO_TARGET_DIR wins over every cargo config, so it answers directly; otherwise `cargo metadata`
// answers for .cargo/config.toml and the default alike.
//
//   import { cargoTargetDir, cargoBuildEnv } from "./lib/cargo-target-dir.mjs";
//   cargo launches take cargoBuildEnv(worktree) and read outputs with the same env:
//   cargoTargetDir(worktree, { env: buildEnv }).
//   node scripts/lib/cargo-target-dir.mjs [--root DIR]            prints the folder
//   node scripts/lib/cargo-target-dir.mjs --github-env NAME       appends NAME=<folder> to
//                                                                 $GITHUB_ENV (any step shell)
import { execFileSync } from "node:child_process";
import { appendFileSync, existsSync, realpathSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const answers = new Map();

/** The absolute build folder of the cargo workspace at `root` (default: this repository). */
export function cargoTargetDir(root = repoRoot, { env = process.env, exec = execFileSync } = {}) {
  if (env.CARGO_TARGET_DIR) return path.resolve(root, env.CARGO_TARGET_DIR);
  const key = path.resolve(root);
  if (!answers.has(key)) {
    let out;
    try {
      out = exec("cargo", ["metadata", "--format-version", "1", "--no-deps"], {
        cwd: root, env, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], maxBuffer: 64 * 1024 * 1024,
      });
    } catch (error) {
      const detail = String(error.stderr ?? "").trim() || error.message;
      throw new Error(`cargo metadata failed in ${root}, so the build folder is unknown: ${detail}`);
    }
    const dir = JSON.parse(out).target_directory;
    if (typeof dir !== "string" || !path.isAbsolute(dir)) throw new Error(`cargo metadata in ${root} gave no absolute target_directory`);
    answers.set(key, dir);
  }
  return answers.get(key);
}

/** The dev-host CLI: DEV_HOST_BIN, else its install folder, else `dev-host` on PATH. */
export function devHostBinary(env = process.env, platform = process.platform) {
  if (env.DEV_HOST_BIN) return env.DEV_HOST_BIN;
  const installed = platform === "win32"
    ? env.LOCALAPPDATA && path.win32.join(env.LOCALAPPDATA, "dev-host", "bin", "dev-host.exe")
    : env.HOME && path.posix.join(env.HOME, ".local", "bin", "dev-host"); // dev-host: allow-path documented install folder
  return installed && existsSync(installed) ? installed : "dev-host";
}

/**
 * The environment for a cargo launch in the workspace at `worktree`: its dev-host build slot
 * (`dev-host env`) on a host with DEV_HOST_ROOT, else no CARGO_TARGET_DIR so cargo uses the
 * workspace's own default. Never a private folder of the caller's choosing (SW-F366 E4).
 * Windows keeps today's folders until SW-F409 moves its builds to D:\dev-host slots: the
 * caller's `windowsTarget`, else the job's own CARGO_TARGET_DIR.
 */
export function cargoBuildEnv(worktree, { project = "sceneworks", windowsTarget, env = process.env, exec = execFileSync, platform = process.platform } = {}) {
  const next = { ...env };
  if (platform === "win32") return windowsTarget ? { ...next, CARGO_TARGET_DIR: windowsTarget } : next; // dev-host: allow-path Windows folder until SW-7254
  delete next.CARGO_TARGET_DIR;
  if (!env.DEV_HOST_ROOT) return next;
  let out;
  try {
    // dev-host keeps an inherited CARGO_TARGET_DIR, so ask without it.
    out = exec(devHostBinary(env, platform), ["env", "--format", "github", "--project", project, "--worktree", path.resolve(worktree)], {
      env: next, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"],
    });
  } catch (error) {
    const detail = String(error.stderr ?? "").trim() || error.message;
    throw new Error(`dev-host env failed for ${worktree}, so its build slot is unknown: ${detail}`);
  }
  const slot = /^CARGO_TARGET_DIR=(.+)$/m.exec(out)?.[1]?.trim(); // dev-host: allow-path value read from dev-host env
  if (!slot) throw new Error(`dev-host env gave no CARGO_TARGET_DIR for ${worktree}`);
  next.CARGO_TARGET_DIR = slot; // dev-host: allow-path value read from dev-host env
  return next;
}

/** `<build folder>/<profile>/<name>` with the platform's executable suffix. */
export function cargoBinary(name, { profile = "release", root = repoRoot, platform = process.platform, ...options } = {}) {
  return path.join(cargoTargetDir(root, options), profile, platform === "win32" ? `${name}.exe` : name);
}

// Compare real paths so a call through a symlinked checkout still runs as a CLI.
const invokedAs = (() => { try { return realpathSync(process.argv[1] ?? ""); } catch { return null; } })();
if (invokedAs && invokedAs === realpathSync(fileURLToPath(import.meta.url))) {
  const args = process.argv.slice(2);
  const value = (flag) => {
    const i = args.indexOf(flag);
    if (i < 0) return undefined;
    if (!args[i + 1]) throw new Error(`${flag} needs a value`);
    return args[i + 1];
  };
  const dir = cargoTargetDir(path.resolve(value("--root") ?? repoRoot));
  const name = value("--github-env");
  if (name) {
    if (!/^[A-Z_][A-Z0-9_]*$/.test(name)) throw new Error(`--github-env takes a variable name, got ${name}`);
    if (!process.env.GITHUB_ENV) throw new Error("--github-env needs GITHUB_ENV (run it in a GitHub Actions step)");
    appendFileSync(process.env.GITHUB_ENV, `${name}=${dir}\n`);
    console.log(`${name}=${dir}`);
  } else {
    console.log(dir);
  }
}
