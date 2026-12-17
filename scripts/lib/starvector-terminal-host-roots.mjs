#!/usr/bin/env node
// Resolves the roots the self-hosted macOS StarVector jobs read and prints them as KEY=VALUE
// lines for $GITHUB_ENV. The weight sets live on the Tower models share. The metrics Python
// venv is host-local, in this host's dev-host cache folder. A variable already set in the
// runner environment wins over its default.
import { execFileSync } from "node:child_process";
import os from "node:os";
import path from "node:path";
import { isExecutedModule } from "../starvector-terminal-cli.mjs";

export const STARVECTOR_MODELS_ROOT = "/Volumes/Models/sceneworks-ci"; // dev-host: allow-path models mount, E2

function fail(message) {
  throw new Error(`starvector terminal host roots: ${message}`);
}

function absolute(name, value) {
  if (typeof value !== "string" || !value || /[\r\n]/.test(value) || !path.posix.isAbsolute(value)) {
    fail(`${name} must be an absolute single-line path`);
  }
  return path.posix.normalize(value);
}

const isSet = (env, name) => typeof env[name] === "string" && env[name] !== "";

/** This host's dev-host folder, <DEV_HOST_ROOT>/hosts/<host>, from `dev-host lock-dir`. */
export function devHostFolder(env = process.env, run = execFileSync) {
  if (!isSet(env, "DEV_HOST_ROOT")) {
    fail("DEV_HOST_ROOT is not set. The runner's .env must set it on a self-hosted Mac: the StarVector metrics venv lives in this host's dev-host cache under it.");
  }
  const devHost = isSet(env, "DEV_HOST_BIN") ? env.DEV_HOST_BIN : path.join(os.homedir(), ".local", "bin", "dev-host"); // dev-host: allow-path documented installed CLI, independent of launchd PATH
  let lockDir;
  try {
    lockDir = String(run(devHost, ["lock-dir"], { encoding: "utf8", env, stdio: ["ignore", "pipe", "inherit"] })).trim();
  } catch (error) {
    fail(`\`${devHost} lock-dir\` failed: ${error.message}`);
  }
  return path.posix.dirname(absolute("dev-host lock-dir output", lockDir));
}

/** The metrics venv the provision workflow owns and may rebuild. */
export function ownedMetricsVenv(hostFolder) {
  return path.posix.join(absolute("dev-host host folder", hostFolder), "cache", "sceneworks", "starvector-metrics");
}

export function starvectorTerminalRoots(env, hostFolder) {
  const pick = (name, fallback) => absolute(name, isSet(env, name) ? env[name] : fallback());
  const root = pick("STARVECTOR_TERMINAL_ROOT", () => path.posix.join(STARVECTOR_MODELS_ROOT, "starvector-terminal"));
  const venv = pick("STARVECTOR_TERMINAL_METRICS_VENV", () => isSet(env, "STARVECTOR_TERMINAL_METRICS_PYTHON")
    ? path.posix.dirname(path.posix.dirname(env.STARVECTOR_TERMINAL_METRICS_PYTHON))
    : ownedMetricsVenv(hostFolder()));
  const python = pick("STARVECTOR_TERMINAL_METRICS_PYTHON", () => path.posix.join(venv, "bin", "python"));
  if (python !== path.posix.join(venv, "bin", "python")) fail("STARVECTOR_TERMINAL_METRICS_PYTHON must be bin/python inside STARVECTOR_TERMINAL_METRICS_VENV");
  return {
    STARVECTOR_TERMINAL_ROOT: root,
    STARVECTOR_TERMINAL_WEIGHTS_ROOT: pick("STARVECTOR_TERMINAL_WEIGHTS_ROOT", () => path.posix.join(root, "weights")),
    STARVECTOR_TERMINAL_METRICS_ROOT: pick("STARVECTOR_TERMINAL_METRICS_ROOT", () => path.posix.join(root, "metrics")),
    STARVECTOR_TERMINAL_METRICS_VENV: venv,
    STARVECTOR_TERMINAL_METRICS_PYTHON: python,
  };
}

export function starvectorSourceRoots(env) {
  return {
    STARVECTOR_SOURCE_ROOT: absolute("STARVECTOR_SOURCE_ROOT", isSet(env, "STARVECTOR_SOURCE_ROOT") ? env.STARVECTOR_SOURCE_ROOT : path.posix.join(STARVECTOR_MODELS_ROOT, "starvector-terminal-source")),
  };
}

export function main(argv = process.argv.slice(2), env = process.env, run = execFileSync) {
  const [command, ...rest] = argv;
  let lines;
  if (command === "terminal" && rest.length === 0) lines = starvectorTerminalRoots(env, () => devHostFolder(env, run));
  else if (command === "source" && rest.length === 0) lines = starvectorSourceRoots(env);
  else if (command === "owned-metrics-venv" && rest.length === 0) return `${ownedMetricsVenv(devHostFolder(env, run))}\n`;
  else fail("usage: terminal | source | owned-metrics-venv");
  return Object.entries(lines).map(([name, value]) => `${name}=${value}\n`).join("");
}

if (isExecutedModule(import.meta.url)) {
  try {
    process.stdout.write(main());
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
