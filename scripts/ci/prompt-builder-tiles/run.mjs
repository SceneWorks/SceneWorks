// SW-7481 (feature SW-F401, E23/E24) — render Prompt Builder preview tiles on a GPU Mac through
// the real app, for .github/workflows/prompt-builder-tiles.yml. Asset generation and measurement
// only: dispatch-only, gates nothing, never part of ordinary CI.
//
// What one run does, in order:
//   1. refuses anything but an Apple-silicon Mac, a runner other than the requested one or a
//      missing cwebp encoder — before the build, so a wrong host costs seconds;
//   2. builds the release sceneworks-rust-api from this exact checkout;
//   3. takes the host's cooperative Metal execution lease (scripts/lib/apple-metal-execution-lock.mjs;
//      the run re-executes under it, so the already-built step 2 is a no-op the second time),
//      refuses less free unified memory than the worker cap + 10 GiB, then starts the API
//      (isolated data/config under the output dir, port 0, in-process CPU utility worker for model
//      downloads) and one native MLX GPU worker, holding the lease, under the external
//      phys_footprint guard scripts/ci/iris-mlx-real-weights/tree_guard.py (SIGTERM at the cap —
//      the only kill path; MLX is never SIGKILLed);
//   4. installs z_image_turbo through the ordinary download job if the model library lacks it
//      (public Apache-2.0 re-host SceneWorks/z-image-turbo-mlx, default q4 tier);
//   5. runs apps/web/scripts/generate-prompt-builder-tiles.mjs against that API with the tile
//      options, writing tiles + report.json/report.md (per-tile KB and seconds, projection);
//   6. stops the worker and the API and records the worker's peak memory.
//
// Env: PB_TILES_OUTPUT (required, under RUNNER_TEMP), PB_TILES_OPTIONS (JSON, see tileArgs),
// PB_TILES_RUNNER_TARGET (any | secondary | primary), PB_TILES_HF_HOME (model library root; unset
// keeps the runner's own HF cache settings, i.e. the app's default ~/.cache/huggingface unless the
// runner exports HF_HOME/HF_HUB_CACHE), PB_TILES_WORKER_CAP_GIB
// (default 40), CARGO_TARGET_DIR (default ~/sceneworks-prompt-builder-tiles-target), CWEBP.
import { execFileSync, spawn, spawnSync } from "node:child_process";
import { closeSync, mkdirSync, openSync, readFileSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { enterMacMetalExecution, metalChildOptions } from "../../lib/apple-metal-execution-lock.mjs";

export const MODEL_ID = "z_image_turbo";
export const RUNNER_NAMES = Object.freeze({ secondary: "nax-macos-2", primary: "nax-macos" });

const INT_OPTIONS = { sample: "--sample", limit: "--limit", projected_tiles: "--projected-tiles" };
const LIST_OPTIONS = { steps: "--steps", ids: "--ids" };

/**
 * Translate the dispatch options JSON into tile-script flags. Accepted keys: sample, limit,
 * projected_tiles (positive integers), steps, ids (comma string or string array), force (boolean).
 * `{}` selects every catalog tile. Unknown keys and wrong types are refused.
 */
export function tileArgs(optionsJson) {
  let options;
  try {
    options = JSON.parse(optionsJson?.trim() || "{}");
  } catch {
    throw new Error("tile options must be a JSON object");
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new Error("tile options must be a JSON object");
  }
  const args = [];
  for (const [key, value] of Object.entries(options)) {
    if (Object.hasOwn(INT_OPTIONS, key)) {
      if (!Number.isInteger(value) || value < 1) throw new Error(`${key} must be a positive integer`);
      args.push(INT_OPTIONS[key], String(value));
    } else if (Object.hasOwn(LIST_OPTIONS, key)) {
      const items = Array.isArray(value) ? value : typeof value === "string" ? value.split(",") : null;
      if (!items || items.some((item) => typeof item !== "string" || !/^[a-z0-9][a-z0-9/-]*$/.test(item.trim()))) {
        throw new Error(`${key} must be a comma list of ids`);
      }
      args.push(LIST_OPTIONS[key], items.map((item) => item.trim()).join(","));
    } else if (key === "force") {
      if (typeof value !== "boolean") throw new Error("force must be a boolean");
      if (value) args.push("--force");
    } else {
      throw new Error(`unknown tile option "${key}"`);
    }
  }
  return args;
}

/** Refuse a runner other than the one a `secondary`/`primary` target names (`any` accepts all). */
export function assertRunnerTarget(target, runnerName) {
  if (target === "any") return;
  if (!Object.hasOwn(RUNNER_NAMES, target)) throw new Error(`runner target must be any, secondary or primary, got "${target}"`);
  if (runnerName !== RUNNER_NAMES[target]) {
    throw new Error(`runner target ${target} requires ${RUNNER_NAMES[target]}, landed on ${runnerName ?? "unknown"}`);
  }
}

/** The API's own `api_listening` announcement (SCENEWORKS_LOG_FORMAT=json) → its base URL. */
export function boundApiUrl(logText) {
  for (const line of logText.split("\n")) {
    let event;
    try {
      event = JSON.parse(line);
    } catch {
      continue;
    }
    const match = event?.event === "api_listening" && /^127\.0\.0\.1:(\d{1,5})$/.exec(event.address ?? "");
    if (match && Number(match[1]) > 0) return `http://127.0.0.1:${match[1]}`;
  }
  return undefined;
}

/**
 * The environment the owned API runs with: the runner's environment minus inherited SceneWorks
 * settings (the Metal lease descriptor is handed only to the GPU worker, by metalChildOptions),
 * plus isolated state. An explicit `hfHome` replaces the runner's HF cache settings; without one
 * the app resolves its model library exactly as it does for a user.
 */
export function apiEnv(env, { state, hfHome = null }) {
  const out = {};
  for (const [key, value] of Object.entries(env)) {
    if (key.startsWith("SCENEWORKS_")) continue;
    if (hfHome && ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME"].includes(key)) continue;
    out[key] = value;
  }
  if (hfHome) out.HF_HOME = hfHome;
  return {
    ...out,
    SCENEWORKS_DATA_DIR: path.join(state, "data"),
    SCENEWORKS_CONFIG_DIR: path.join(state, "config"),
    SCENEWORKS_API_HOST: "127.0.0.1",
    SCENEWORKS_API_PORT: "0",
    SCENEWORKS_LOG_FORMAT: "json",
    SCENEWORKS_RUN_UTILITY_INPROCESS: "1",
    SCENEWORKS_RUST_WORKER_GPU_ID: "cpu",
    SCENEWORKS_TRUST_LOOPBACK: "1",
    RUST_LOG: "info",
  };
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitFor(fn, seconds, label, alive) {
  const end = Date.now() + seconds * 1000;
  while (Date.now() < end) {
    alive();
    const value = await fn().catch(() => undefined);
    if (value) return value;
    await sleep(1000);
  }
  throw new Error(`${label} timed out after ${seconds}s`);
}

async function getJson(url, init) {
  const res = await fetch(url, { ...init, signal: AbortSignal.timeout(30_000) });
  if (!res.ok) throw new Error(`${init?.method ?? "GET"} ${url} → HTTP ${res.status}`);
  return res.json();
}

function freeGiB(memGiB) {
  const text = spawnSync("/usr/bin/memory_pressure", ["-Q"], { encoding: "utf8" }).stdout ?? "";
  const pct = /free percentage: (\d+)%/.exec(text)?.[1];
  return pct == null ? null : Math.floor((memGiB * Number(pct)) / 100);
}

function stop(child, label, { killAfterMs = null } = {}) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return Promise.resolve();
  const exited = new Promise((resolve) => child.once("exit", resolve));
  try {
    child.kill("SIGTERM");
  } catch {
    // already gone
  }
  if (killAfterMs == null) return exited;
  return Promise.race([exited, sleep(killAfterMs)]).then(() => {
    if (child.exitCode === null && child.signalCode === null) {
      console.warn(`${label} did not exit after SIGTERM; SIGKILL`);
      child.kill("SIGKILL");
    }
  });
}

async function main(env = process.env) {
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
  const output = path.resolve(env.PB_TILES_OUTPUT ?? "");
  if (!env.PB_TILES_OUTPUT || !env.RUNNER_TEMP || path.relative(path.resolve(env.RUNNER_TEMP), output).startsWith("..")) {
    throw new Error("PB_TILES_OUTPUT must be set and lie under RUNNER_TEMP");
  }
  const target = env.PB_TILES_RUNNER_TARGET || "any";
  const args = tileArgs(env.PB_TILES_OPTIONS);
  const capGiB = Number(env.PB_TILES_WORKER_CAP_GIB || 40);
  const hfHome = env.PB_TILES_HF_HOME ? path.resolve(env.PB_TILES_HF_HOME) : null;
  const cwebp = env.CWEBP || "cwebp";
  mkdirSync(output, { recursive: true });

  // 1. Host refusals, before the build.
  if (process.platform !== "darwin" || process.arch !== "arm64") throw new Error("Apple-silicon macOS required (MLX worker)");
  assertRunnerTarget(target, env.RUNNER_NAME);
  const encoder = spawnSync(cwebp, ["-version"], { encoding: "utf8" });
  if (encoder.status !== 0) {
    throw new Error(`cwebp not found on ${env.RUNNER_NAME ?? os.hostname()}; install libwebp (brew install webp) or set CWEBP`);
  }
  const memGiB = Math.round(os.totalmem() / 2 ** 30);
  const sha = execFileSync("git", ["rev-parse", "HEAD"], { cwd: root, encoding: "utf8" }).trim();
  const host = {
    runner: env.RUNNER_NAME ?? null,
    runnerTarget: target,
    hostname: os.hostname(),
    model: execFileSync("sysctl", ["-n", "hw.model"], { encoding: "utf8" }).trim(),
    cpu: os.cpus()[0]?.model ?? "unknown",
    macos: execFileSync("sw_vers", ["-productVersion"], { encoding: "utf8" }).trim(),
    unifiedMemoryGiB: memGiB,
    workerCapGiB: capGiB,
    hfCache: hfHome ?? env.HF_HUB_CACHE ?? env.HF_HOME ?? path.join(os.homedir(), ".cache", "huggingface"),
    cwebp: encoder.stdout.split("\n")[0].trim(),
    sourceSha: sha,
    tileArgs: args,
  };

  // 2. Build.
  const targetDir = env.CARGO_TARGET_DIR || path.join(os.homedir(), "sceneworks-prompt-builder-tiles-target");
  const build = spawnSync(
    "cargo",
    ["build", "--release", "--locked", "-p", "sceneworks-rust-api", "--bin", "sceneworks-rust-api"],
    { cwd: root, env: { ...env, CARGO_TARGET_DIR: targetDir }, stdio: "inherit" },
  );
  if (build.status !== 0) throw new Error("cargo build failed");
  const binary = path.join(targetDir, "release", "sceneworks-rust-api");

  // 3. Metal lease (re-executes this script under it and returns true in the outer process), then
  // the API and the guarded worker.
  if (await enterMacMetalExecution(Number(env.PB_TILES_LEASE_WAIT_SECONDS || 7200))) return process.exitCode ?? 1;
  // Under the lease: other GPU work on this host has drained, so free memory now is what the
  // worker gets. Refuse rather than start below the cap plus headroom.
  host.freeGiBUnderLease = freeGiB(memGiB);
  writeFileSync(path.join(output, "host.json"), `${JSON.stringify(host, null, 2)}\n`);
  console.log(JSON.stringify(host, null, 2));
  if (host.freeGiBUnderLease == null || host.freeGiBUnderLease < capGiB + 10) {
    throw new Error(`${host.freeGiBUnderLease ?? "unknown"} GiB free unified memory < worker cap ${capGiB} + 10 GiB; not starting`);
  }
  const state = path.join(output, "state");
  const logs = path.join(output, "logs");
  for (const dir of [path.join(state, "data"), path.join(state, "config"), logs]) mkdirSync(dir, { recursive: true });
  const baseEnv = apiEnv(env, { state, hfHome });
  const apiLog = path.join(logs, "api.log");
  const apiFd = openSync(apiLog, "w");
  const api = spawn(binary, [], { cwd: root, env: baseEnv, stdio: ["ignore", apiFd, apiFd] });
  closeSync(apiFd);
  let worker = null;
  const alive = () => {
    if (api.exitCode !== null || api.signalCode !== null) throw new Error("API exited; see logs/api.log");
    if (worker && (worker.exitCode !== null || worker.signalCode !== null)) {
      throw new Error("worker exited; see logs/worker.log and worker-guard.txt");
    }
  };
  let status = 1;
  try {
    const url = await waitFor(async () => boundApiUrl(readFileSync(apiLog, "utf8")), 180, "API port announcement", alive);
    await waitFor(
      async () => (await getJson(`${url}/api/v1/health`)).readiness?.status === "ready",
      180,
      "API readiness",
      alive,
    );
    const workerId = `prompt-builder-tiles-${env.GITHUB_RUN_ID ?? process.pid}`;
    const guardFd = openSync(path.join(output, "worker-guard.txt"), "w");
    worker = spawn(
      "python3.12",
      [
        path.join(root, "scripts/ci/iris-mlx-real-weights/tree_guard.py"),
        String(capGiB),
        String(Number(env.PB_TILES_WORKER_WALL_SECONDS || 6 * 3600)),
        path.join(logs, "worker.log"),
        "--",
        binary,
      ],
      metalChildOptions({
        cwd: root,
        env: {
          ...baseEnv,
          SCENEWORKS_WORKER_ONLY: "1",
          SCENEWORKS_API_URL: url,
          SCENEWORKS_WORKER_ID: workerId,
          SCENEWORKS_GPU_ID: "mlx",
          SCENEWORKS_RUN_UTILITY_INPROCESS: "0",
        },
        stdio: ["ignore", guardFd, guardFd],
      }),
    );
    closeSync(guardFd);
    await waitFor(
      async () => (await getJson(`${url}/api/v1/workers`)).some((w) => w.id === workerId && w.status === "idle"),
      300,
      "MLX worker registration",
      alive,
    );

    // 4. Model.
    const model = async () => (await getJson(`${url}/api/v1/models`)).find((m) => m.id === MODEL_ID);
    if ((await model())?.installState !== "installed") {
      console.log(`${MODEL_ID} not installed in the model library; installing through the ordinary download job`);
      const job = await getJson(`${url}/api/v1/models/${MODEL_ID}/download`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: "{}",
      });
      const done = await waitFor(
        async () => {
          const snap = await getJson(`${url}/api/v1/jobs/${job.id}`);
          return ["completed", "failed", "canceled", "interrupted"].includes(snap.status) && snap;
        },
        3600,
        `${MODEL_ID} download`,
        alive,
      );
      if (done.status !== "completed") throw new Error(`${MODEL_ID} download ${done.status}: ${done.error ?? ""}`);
      if ((await model())?.installState !== "installed") throw new Error(`${MODEL_ID} still not installed after download`);
    }

    // 5. Tiles.
    const run = spawnSync(
      process.execPath,
      [
        path.join(root, "apps/web/scripts/generate-prompt-builder-tiles.mjs"),
        "--base",
        url,
        "--model",
        MODEL_ID,
        "--out",
        path.join(output, "tiles"),
        "--report",
        path.join(output, "report.json"),
        "--source-sha",
        sha,
        "--cwebp",
        cwebp,
        ...args,
      ],
      { cwd: path.join(root, "apps/web"), env, stdio: "inherit" },
    );
    status = run.status ?? 1;
  } finally {
    // 6. Stop the worker first (SIGTERM only: the guard then reports its peak), then the API.
    if (worker) {
      const pids = spawnSync("/usr/bin/pgrep", ["-P", String(worker.pid)], { encoding: "utf8" }).stdout.trim().split(/\s+/).filter(Boolean);
      for (const pid of pids) {
        try {
          process.kill(Number(pid), "SIGTERM");
        } catch {
          // already gone
        }
      }
      await Promise.race([new Promise((resolve) => (worker.exitCode !== null ? resolve() : worker.once("exit", resolve))), sleep(120_000)]);
    }
    await stop(api, "API", { killAfterMs: 30_000 });
    try {
      console.log(`worker guard: ${readFileSync(path.join(output, "worker-guard.txt"), "utf8").trim()}`);
    } catch {
      // the worker never started
    }
  }
  return status;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main()
    .then((status) => {
      process.exitCode = status;
    })
    .catch((err) => {
      console.error(`::error::${err.message}`);
      process.exitCode = 1;
    });
}
