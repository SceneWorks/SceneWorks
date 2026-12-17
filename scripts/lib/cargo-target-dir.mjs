#!/usr/bin/env node
// Where cargo puts this workspace's build output. Agent sessions and dev-host CI jobs set
// CARGO_TARGET_DIR to a build slot outside the checkout, so nothing may assume <repo>/target;
// CARGO_TARGET_DIR wins over every cargo config, so it answers directly; otherwise `cargo metadata`
// answers for .cargo/config.toml and the default alike.
//
//   import { cargoTargetDir } from "./lib/cargo-target-dir.mjs";
//   node scripts/lib/cargo-target-dir.mjs [--root DIR]            prints the folder
//   node scripts/lib/cargo-target-dir.mjs --github-env NAME       appends NAME=<folder> to
//                                                                 $GITHUB_ENV (any step shell)
import { execFileSync } from "node:child_process";
import { appendFileSync, realpathSync } from "node:fs";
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
