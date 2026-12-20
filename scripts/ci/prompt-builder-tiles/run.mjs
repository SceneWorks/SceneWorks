// SW-7481 (feature SW-F401, E23/E24) — render Prompt Builder preview tiles on a GPU Mac through
// the real app, for .github/workflows/prompt-builder-tiles.yml. Asset generation and measurement
// only: dispatch-only, gates nothing, never part of ordinary CI.
//
// PB_TILES_BACKEND chooses the host: `mlx` (default; nax-macos-2, steps 1-6 below) or `cuda` (the
// Windows real-weights CUDA listeners cuda-windows / cuda-windows-2, physical GPU1). On cuda:
//   - `--check` (first workflow step) validates the host, options and paths and dry-runs one tile
//     (catalog + WebP encoder), printing the plan; it builds nothing and runs no model;
//   - `--build-only` builds sceneworks-rust-api with the backend-candle feature (workflow step under
//     vcvars, outside the GPU lease);
//   - the render run itself refuses to start unless scripts/ci/windows_cuda_execution.py holds the
//     physical-GPU lease around it (SW_CI_CUDA_EXECUTION_ACTIVE), reuses that build, starts the API
//     and one Candle GPU worker with Candle on and MLX off, and guards the worker's host working
//     set (PB_TILES_WORKER_CAP_GIB, default 64) by sampling it every 5 s. Both app processes watch a
//     sentinel's PID (SCENEWORKS_PARENT_PID); the stop ends the sentinel, which is their graceful
//     shutdown on Windows, and only a process still alive after the grace is force-stopped.
// Steps 4 and 5 (model install through the ordinary download job, the tile script) and the output
// layout (tiles/, masters/, report.json, report.md, host.json, worker-guard.txt, progress.log,
// logs/) are the same on both backends.
//
// What one MLX run does, in order:
//   1. refuses anything but an Apple-silicon Mac, any runner but the target's Mac, or a tile script
//      that cannot load the catalog and its WebAssembly WebP encoder (a dry run of one tile) —
//      before the build, so a wrong host or a missing `npm ci` costs seconds;
//   2. builds the release sceneworks-rust-api from this exact checkout;
//   3. takes the host's cooperative Metal execution lease (scripts/lib/apple-metal-execution-lock.mjs;
//      the run re-executes under it, so the already-built step 2 is a no-op the second time),
//      refuses less free unified memory than the worker cap + 10 GiB, then starts the API
//      (isolated data/config under the output dir, port 0, in-process CPU utility worker for model
//      downloads) and one native MLX GPU worker, holding the lease, under the external
//      phys_footprint guard scripts/ci/iris-mlx-real-weights/tree_guard.py (SIGTERM at the cap —
//      the only kill path; MLX is never SIGKILLed);
//   4. reads the model catalog once, with its own long time limit (PB_TILES_CATALOG_TIMEOUT_SECONDS,
//      default 1800): the API's first GET /api/v1/models after start sweeps the install state of the
//      whole model library, and on nax-macos-2's full library that cold read takes well over the 30 s
//      the ordinary calls get (run 48343460879 aborted there and stopped the worker at +31 s). Then it
//      installs z_image_turbo through the ordinary download job if the model library lacks it
//      (public Apache-2.0 re-host SceneWorks/z-image-turbo-mlx, default q4 tier);
//   5. runs apps/web/scripts/generate-prompt-builder-tiles.mjs against that API with the tile
//      options, writing tiles + report.json/report.md (per-tile KB and seconds, projection);
//   6. stops the worker and the API and records the worker's peak memory.
//
// Env: PB_TILES_OUTPUT (required, under RUNNER_TEMP), PB_TILES_OPTIONS (JSON, see tileArgs),
// PB_TILES_RUNNER_TARGET (secondary, the only target), PB_TILES_CATALOG_TIMEOUT_SECONDS (default 1800),
// PB_TILES_HF_HOME (model library root; unset
// keeps the runner's own HF cache settings, i.e. the app's default ~/.cache/huggingface unless the
// runner exports HF_HOME/HF_HUB_CACHE), PB_TILES_WORKER_CAP_GIB
// (default 80: run 48348776406's worker peaked at 49.8 GiB phys_footprint rendering z_image_turbo at
// 1024 px on nax-macos-2 and the old 40 GiB cap stopped it after the first tile; the run still
// refuses to start with less than cap + 10 GiB free). Cargo builds into this checkout's dev-host build slot
// (cargoBuildEnv), else the workspace's default build folder.
import { execFile, execFileSync, spawn, spawnSync } from "node:child_process";
import { appendFileSync, closeSync, existsSync, mkdirSync, openSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

import { enterMacMetalExecution, metalChildOptions } from "../../lib/apple-metal-execution-lock.mjs";
import { cargoBinary, cargoBuildEnv } from "../../lib/cargo-target-dir.mjs";

export const MODEL_ID = "z_image_turbo";
// The Macs this job may run on: nax-macos-2 (`secondary`, the default) and, only when a dispatch
// names `primary`, the dev Mac nax-macos (Michael's machine, used on an explicit loan; its workflow
// label is `signing`, which only it carries).
export const RUNNER_NAMES = Object.freeze({ secondary: "nax-macos-2", primary: "nax-macos" });
// The dev Mac shares its 128 GiB with Michael's own apps, so its worker cap is lower: 64 GiB still
// clears the 49.8 GiB peak measured in run 48348776406, and the run needs cap + 10 GiB free to start.
const PRIMARY_MLX_CAP_GIB = 64;
// The Windows listeners that carry the real-weights label (the workflow's runs-on). The interactive
// DevWorks listener is never a target.
export const CUDA_RUNNERS = Object.freeze(["cuda-windows", "cuda-windows-2"]);
export const BACKENDS = Object.freeze(["mlx", "cuda"]);
// Physical GPU the CUDA lane binds (CUDA_VISIBLE_DEVICES and the lease's --require-physical-index).
export const CUDA_PHYSICAL_GPU = "1";
const WORKER_CAP_GIB = Object.freeze({ mlx: 80, cuda: 64 });

/** PB_TILES_BACKEND, `mlx` when unset; anything else is refused. */
export function tileBackend(env) {
  const backend = env.PB_TILES_BACKEND || "mlx";
  if (!BACKENDS.includes(backend)) throw new Error(`PB_TILES_BACKEND must be mlx or cuda, got "${backend}"`);
  return backend;
}

/** Refuse the wrong OS/CPU for the backend, and any runner the backend does not name. */
export function assertHost({ backend, target, runnerName, platform, arch }) {
  if (backend === "mlx") {
    if (platform !== "darwin" || arch !== "arm64") throw new Error("Apple-silicon macOS required (MLX worker)");
    assertRunnerTarget(target, runnerName);
    return;
  }
  if (platform !== "win32" || arch !== "x64") throw new Error("Windows x64 required (Candle CUDA worker)");
  if (!CUDA_RUNNERS.includes(runnerName)) {
    throw new Error(`the cuda backend runs only on ${CUDA_RUNNERS.join(" or ")}, landed on ${runnerName ?? "unknown"}`);
  }
}

/**
 * Everything a run decides before it builds or renders: backend, paths, build command, worker cap
 * and GPU. Pure (platform passed in), so the routing is testable off the host; `--check` prints it.
 */
export function planRun(env, { platform = process.platform, arch = process.arch, root } = {}) {
  const p = platform === "win32" ? path.win32 : path.posix;
  const backend = tileBackend(env);
  const target = env.PB_TILES_RUNNER_TARGET || "secondary";
  assertHost({ backend, target, runnerName: env.RUNNER_NAME, platform, arch });
  if (!env.PB_TILES_OUTPUT || !env.RUNNER_TEMP) throw new Error("PB_TILES_OUTPUT must be set and lie under RUNNER_TEMP");
  const output = p.resolve(env.PB_TILES_OUTPUT);
  const relative = p.relative(p.resolve(env.RUNNER_TEMP), output);
  if (!relative || relative.startsWith("..") || p.isAbsolute(relative)) {
    throw new Error("PB_TILES_OUTPUT must be set and lie under RUNNER_TEMP");
  }
  const defaultCap = backend === "mlx" && target === "primary" ? PRIMARY_MLX_CAP_GIB : WORKER_CAP_GIB[backend];
  const capGiB = Number(env.PB_TILES_WORKER_CAP_GIB || defaultCap);
  if (!Number.isFinite(capGiB) || capGiB <= 0) throw new Error("PB_TILES_WORKER_CAP_GIB must be a positive number");
  return {
    backend,
    target,
    tileArgs: tileArgs(env.PB_TILES_OPTIONS),
    output,
    tiles: p.join(output, "tiles"),
    masters: p.join(output, "masters"),
    report: p.join(output, "report.json"),
    tileScript: p.join(root, "apps", "web", "scripts", "generate-prompt-builder-tiles.mjs"),
    build: [
      "build", "--release", "--locked", "-p", "sceneworks-rust-api",
      ...(backend === "cuda" ? ["--features", "backend-candle"] : []),
      "--bin", "sceneworks-rust-api",
    ],
    capGiB,
    gpu: backend === "cuda" ? CUDA_PHYSICAL_GPU : "mlx",
    hfCacheFrom: hfCacheSource(env),
  };
}

/**
 * The GPU worker's environment on top of the API's: the worker-only switch, the API it serves, its
 * id and GPU. On cuda, Candle on and MLX off; the sentinel PID is the shutdown signal.
 */
export function workerEnv(baseEnv, { backend, url, workerId, parentPid = null }) {
  const out = {
    ...baseEnv,
    SCENEWORKS_WORKER_ONLY: "1",
    SCENEWORKS_API_URL: url,
    SCENEWORKS_WORKER_ID: workerId,
    SCENEWORKS_GPU_ID: backend === "cuda" ? CUDA_PHYSICAL_GPU : "mlx",
    SCENEWORKS_RUN_UTILITY_INPROCESS: "0",
  };
  if (parentPid != null) out.SCENEWORKS_PARENT_PID = String(parentPid);
  return out;
}

const INT_OPTIONS = { sample: "--sample", limit: "--limit", projected_tiles: "--projected-tiles", candidates: "--candidates" };
const LIST_OPTIONS = { steps: "--steps", ids: "--ids", candidate_ids: "--candidate-ids" };
const ID = /^[a-z0-9][a-z0-9/-]*$/;

/**
 * Translate the dispatch options JSON into tile-script flags. Accepted keys: sample, limit, candidates,
 * projected_tiles (positive integers), projected_tiles_by_step (object of step id → positive
 * integer), steps, ids, candidate_ids (comma string or string array), force (boolean),
 * resume_from_run (the run whose tiles artifact seeds this run; handled by the workflow, and its
 * report reaches the tile script as --previous-report, see main). `{}` selects every catalog tile.
 * Unknown keys and wrong types are refused.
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
      if (!items || items.some((item) => typeof item !== "string" || !ID.test(item.trim()))) {
        throw new Error(`${key} must be a comma list of ids`);
      }
      args.push(LIST_OPTIONS[key], items.map((item) => item.trim()).join(","));
    } else if (key === "projected_tiles_by_step") {
      const entries = value !== null && typeof value === "object" && !Array.isArray(value) ? Object.entries(value) : [];
      if (!entries.length || entries.some(([step, count]) => !ID.test(step) || !Number.isInteger(count) || count < 1)) {
        throw new Error("projected_tiles_by_step must map step ids to positive integers");
      }
      args.push("--projected-tiles-by-step", entries.map(([step, count]) => `${step}=${count}`).join(","));
    } else if (key === "force") {
      if (typeof value !== "boolean") throw new Error("force must be a boolean");
      if (value) args.push("--force");
    } else if (key === "resume_from_run") {
      // The workflow seeds the output with that run's tiles, masters and report before this runs;
      // main passes the report as --previous-report, so it needs no flag here.
      if (!Number.isInteger(value) || value < 1) throw new Error("resume_from_run must be a run id (positive integer)");
    } else {
      throw new Error(`unknown tile option "${key}"`);
    }
  }
  return args;
}

/** `--previous-report <file>` when the workflow seeded this run from an earlier one, else nothing. */
export function previousReportArgs(output, exists = existsSync) {
  const file = path.join(output, "previous-report.json");
  return exists(file) ? ["--previous-report", file] : [];
}

/** Refuse every target but `secondary` or `primary`, and every runner but the one it names. */
export function assertRunnerTarget(target, runnerName) {
  if (!Object.hasOwn(RUNNER_NAMES, target)) throw new Error(`runner target must be secondary or primary, got "${target}"`);
  if (runnerName !== RUNNER_NAMES[target]) {
    throw new Error(`runner target ${target} requires ${RUNNER_NAMES[target]}, landed on ${runnerName ?? "unknown"}`);
  }
}

/**
 * Which setting chose the model library (hf_home.rs order), named rather than as a path so the
 * host record carries no home directory or user name.
 */
export function hfCacheSource(env) {
  if (env.PB_TILES_HF_HOME) return "PB_TILES_HF_HOME";
  return ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME"].find((key) => env[key]) ?? "default ~/.cache/huggingface"; // dev-host: allow-path huggingface_hub default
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
export function apiEnv(env, { state, hfHome = null, backend = "mlx", parentPid = null }) {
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
    SCENEWORKS_CREDENTIALS_DIR: path.join(state, "credentials"),
    SCENEWORKS_API_HOST: "127.0.0.1",
    SCENEWORKS_API_PORT: "0",
    SCENEWORKS_LOG_FORMAT: "json",
    SCENEWORKS_RUN_UTILITY_INPROCESS: "1",
    SCENEWORKS_RUST_WORKER_GPU_ID: "cpu",
    SCENEWORKS_TRUST_LOOPBACK: "1",
    RUST_LOG: "info",
    ...(backend === "cuda" ? { SCENEWORKS_BACKEND_MLX_ENABLED: "false", SCENEWORKS_BACKEND_CANDLE_ENABLED: "true" } : {}),
    ...(parentPid != null ? { SCENEWORKS_PARENT_PID: String(parentPid) } : {}),
  };
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const execFileAsync = promisify(execFile);

/** A timestamped progress line to stdout and appended to `file` (the artifact's progress.log). */
export function progressLine(file, message, { now = new Date(), write = (line) => console.log(line), append = appendFileSync } = {}) {
  const line = `[${now.toISOString().slice(11, 19)}Z] ${message}`;
  write(line);
  append(file, `${line}\n`);
}

/** Run `promise` and log `label` with the elapsed seconds every `everyMs` until it settles. */
export async function withHeartbeat(promise, label, log, everyMs = 60_000) {
  const started = Date.now();
  const timer = setInterval(() => log(`${label}: still waiting, ${Math.round((Date.now() - started) / 1000)}s`), everyMs);
  try {
    return await promise;
  } finally {
    clearInterval(timer);
  }
}

/** The line a download job's snapshot logs every 60 s. */
export function downloadProgressLine(snap, seconds) {
  const pct = typeof snap?.progress === "number" ? ` progress=${snap.progress}` : "";
  return `download job ${snap?.status ?? "unknown"}${pct}${snap?.message ? ` "${snap.message}"` : ""} after ${seconds}s`;
}

async function waitFor(fn, seconds, label, alive) {
  const end = Date.now() + seconds * 1000;
  let lastError = null;
  while (Date.now() < end) {
    alive();
    const value = await fn().catch((err) => {
      lastError = err;
      return undefined;
    });
    if (value) return value;
    await sleep(1000);
  }
  throw new Error(`${label} timed out after ${seconds}s${lastError ? ` (last error: ${lastError.message})` : ""}`);
}

/** The error for a non-2xx API answer: method, route, status and the body the API sent, bounded. */
export function httpFailure(method, url, status, body) {
  const text = String(body ?? "").trim();
  const shown = text.length > 2000 ? `${text.slice(0, 2000)}… (${text.length} chars)` : text;
  return new Error(`${method} ${new URL(url).pathname} → HTTP ${status}${shown ? `: ${shown}` : ""}`);
}

/**
 * One JSON request to the owned API with its own time limit. node:http rather than fetch: Node's
 * fetch gives up on any response whose headers take more than 300 s, whatever its AbortSignal
 * says, and the API's cold catalog read can take longer than that on a full model library.
 */
export function requestJson(url, { method = "GET", body = null, timeoutSeconds = 30 } = {}) {
  return new Promise((resolve, reject) => {
    const payload = body == null ? null : JSON.stringify(body);
    const req = http.request(
      url,
      { method, headers: payload == null ? {} : { "content-type": "application/json", "content-length": Buffer.byteLength(payload) } },
      (res) => {
        const chunks = [];
        res.on("data", (chunk) => chunks.push(chunk));
        res.on("error", reject);
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          if (res.statusCode < 200 || res.statusCode > 299) return reject(httpFailure(method, url, res.statusCode, text));
          try {
            resolve(JSON.parse(text));
          } catch {
            reject(new Error(`${method} ${new URL(url).pathname} → HTTP ${res.statusCode} with a body that is not JSON: ${text.slice(0, 300)}`));
          }
        });
      },
    );
    req.setTimeout(timeoutSeconds * 1000, () => {
      req.destroy(new Error(`${method} ${new URL(url).pathname} got no answer within ${timeoutSeconds}s`));
    });
    req.on("error", reject);
    req.end(payload ?? undefined);
  });
}

function freeGiB(memGiB) {
  const text = spawnSync("/usr/bin/memory_pressure", ["-Q"], { encoding: "utf8" }).stdout ?? "";
  const pct = /free percentage: (\d+)%/.exec(text)?.[1];
  return pct == null ? null : Math.floor((memGiB * Number(pct)) / 100);
}

/** How long the worker gets to exit after SIGTERM, here and in the workflow's stop step. */
export const WORKER_STOP_SECONDS = 600;

/** The catalog read's own limit (see step 4 above). */
export function catalogTimeoutSeconds(env) {
  return Number(env.PB_TILES_CATALOG_TIMEOUT_SECONDS || 1800);
}

/**
 * Resolve true when `child` exits, or false after `ms`. The timer is cleared when the exit wins, so
 * a finished run never lingers on it (run 48367985202 held the Metal lease 129 s past the last
 * exit waiting on an uncleared 300 s timer).
 */
export function waitForExit(child, ms) {
  if (child.exitCode !== null || child.signalCode !== null) return Promise.resolve(true);
  return new Promise((resolve) => {
    const onExit = () => {
      clearTimeout(timer);
      resolve(true);
    };
    const timer = setTimeout(() => {
      child.off("exit", onExit);
      resolve(false);
    }, ms);
    child.once("exit", onExit);
  });
}

/** SIGTERM `child`; after `killAfterMs` without an exit, SIGKILL it. Only for the API (no GPU work). */
export async function stopChild(child, label, { killAfterMs, log = console.warn } = {}) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  try {
    child.kill("SIGTERM");
  } catch {
    // already gone
  }
  if (!(await waitForExit(child, killAfterMs)) && child.exitCode === null && child.signalCode === null) {
    log(`${label} did not exit after SIGTERM; SIGKILL`);
    child.kill("SIGKILL");
  }
}

const childPids = (pid) =>
  (spawnSync("/usr/bin/pgrep", ["-P", String(pid)], { encoding: "utf8" }).stdout ?? "")
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map(Number);

/** A 5 s stack sample of `pid` into `file` (macOS `sample`: reads stacks, sends no signal). */
const sampleStacks = (pid, file) => {
  const run = spawn("/usr/bin/sample", [String(pid), "5", "-file", file], { stdio: "ignore" });
  run.on("error", () => {});
  run.unref();
};

/**
 * Stop the guarded worker: SIGTERM, never SIGKILL, to each child of the guard (the worker binary;
 * the guard then records its peak and exits with it). Waits up to `waitMs` and logs how long the
 * exit took. A worker still running after `sampleAfterMs` has its stacks sampled into `sampleFile`
 * once, so a slow shutdown (run 48367985202: 171 s after SIGTERM, idle, nothing logged) shows what
 * it was doing.
 */
export async function stopWorker(
  guard,
  {
    waitMs = WORKER_STOP_SECONDS * 1000,
    sampleAfterMs = 30_000,
    sampleFile = null,
    log = console.log,
    listChildren = childPids,
    signal = (pid, name) => process.kill(pid, name),
    sample = sampleStacks,
  } = {},
) {
  if (guard.exitCode !== null || guard.signalCode !== null) return { exited: true, seconds: 0 };
  const started = Date.now();
  const pids = listChildren(guard.pid);
  for (const pid of pids) {
    try {
      signal(pid, "SIGTERM");
    } catch {
      // already gone
    }
  }
  const firstWait = Math.min(sampleAfterMs, waitMs);
  let exited = await waitForExit(guard, firstWait);
  if (!exited) {
    if (sampleFile) for (const pid of pids) sample(pid, sampleFile);
    exited = await waitForExit(guard, waitMs - firstWait);
  }
  const seconds = Math.round((Date.now() - started) / 1000);
  log(exited ? `worker exited ${seconds}s after SIGTERM` : `worker still running ${seconds}s after SIGTERM; not SIGKILLed`);
  return { exited, seconds };
}

/** Write `pids` to `file` whole: a temporary file renamed over it, so a reader never sees half. */
export function writePids(file, pids) {
  const temp = `${file}.${process.pid}.tmp`;
  writeFileSync(temp, `${JSON.stringify(pids)}\n`);
  renameSync(temp, file);
}

/** A check that throws once the API or the worker (once started) has exited, naming which. */
export function appAlive(api, getWorker, guardFile) {
  return () => {
    if (api.exitCode !== null || api.signalCode !== null) throw new Error("API exited; see logs/api.log");
    const worker = getWorker();
    if (worker && (worker.exitCode !== null || worker.signalCode !== null)) {
      let guard = "";
      try {
        guard = readFileSync(guardFile, "utf8").trim().split("\n").slice(-2).join(" | ");
      } catch {
        // no guard record
      }
      throw new Error(`worker exited (${guard || "no guard record"}); see logs/worker.log`);
    }
  };
}

/**
 * Wait for the tile script while checking `alive` every `everyMs`. If the API or the worker exits,
 * the tile script (plain node, no GPU) gets SIGTERM and the result carries the reason, instead of
 * every later job waiting queued with no worker to claim it (run 48348776406).
 */
export function watchTileRun(tileRun, alive, { everyMs = 1000, onGone = () => {} } = {}) {
  return new Promise((resolve, reject) => {
    let gone = null;
    const watch = setInterval(() => {
      try {
        alive();
      } catch (err) {
        clearInterval(watch);
        gone = err;
        onGone(err);
        tileRun.kill("SIGTERM");
      }
    }, everyMs);
    tileRun.once("error", (err) => {
      clearInterval(watch);
      reject(err);
    });
    tileRun.once("exit", (code) => {
      clearInterval(watch);
      resolve({ code: code ?? 1, gone });
    });
  });
}

const gib = (bytes) => (bytes / 2 ** 30).toFixed(1);

/** One sample of a Windows process's working set and peak working set, in bytes (Get-Process). */
export async function windowsWorkingSet(pid) {
  const script = `$p = Get-Process -Id ${Number(pid)} -ErrorAction Stop; "$($p.WorkingSet64) $($p.PeakWorkingSet64)"`;
  const { stdout } = await execFileAsync("powershell", ["-NoProfile", "-NonInteractive", "-Command", script], {
    timeout: 15_000,
    windowsHide: true,
  });
  const [workingSet, peak] = stdout.trim().split(/\s+/).map(Number);
  if (!Number.isFinite(workingSet) || !Number.isFinite(peak)) throw new Error(`unreadable working-set sample: ${stdout.trim()}`);
  return { workingSet, peak };
}

/**
 * The Candle worker's host-memory guard (the Windows counterpart of tree_guard.py's footprint cap):
 * sample its working set every `everyMs`, keep the peak, and once a sample is above `capBytes`
 * write the reason to `file` and call `onExceed` (which stops the app gracefully) exactly once.
 * `stop()` records the peak in `file` and returns it.
 */
export function startWorkingSetGuard(
  pid,
  { capBytes, file, onExceed, everyMs = 5000, sample = windowsWorkingSet, append = appendFileSync },
) {
  let peak = 0;
  let errors = 0;
  let tripped = false;
  let busy = false;
  const tick = async () => {
    if (busy) return;
    busy = true;
    try {
      const s = await sample(pid);
      peak = Math.max(peak, s.peak, s.workingSet);
      if (!tripped && s.workingSet > capBytes) {
        tripped = true;
        append(file, `worker working set ${gib(s.workingSet)} GiB exceeded the cap ${gib(capBytes)} GiB; stopping the app\n`);
        onExceed(s.workingSet);
      }
    } catch {
      errors += 1;
    } finally {
      busy = false;
    }
  };
  const timer = setInterval(() => void tick(), everyMs);
  return {
    tick,
    stop() {
      clearInterval(timer);
      append(file, `peak working set ${gib(peak)} GiB (cap ${gib(capBytes)} GiB), ${errors} failed samples\n`);
      return { peakBytes: peak, tripped, errors };
    },
  };
}

const taskkill = (pid) =>
  execFileAsync("taskkill", ["/PID", String(pid), "/T", "/F"], { timeout: 20_000, windowsHide: true }).catch(() => {});

/**
 * Stop the Windows app gracefully: end the sentinel both processes watch (SCENEWORKS_PARENT_PID, the
 * app's parent-death shutdown), give the worker `waitMs` and the API `apiWaitMs` to exit, and only
 * then force-stop a survivor's process tree. Returns what happened to each, for the log.
 */
export async function stopWindowsApp(
  { sentinel, worker, api },
  { waitMs = WORKER_STOP_SECONDS * 1000, apiWaitMs = 30_000, log = console.log, forceStop = taskkill } = {},
) {
  const started = Date.now();
  try {
    sentinel?.stdin?.end();
  } catch {
    // already gone
  }
  const results = {};
  for (const [name, child, ms] of [
    ["worker", worker, waitMs],
    ["api", api, apiWaitMs],
  ]) {
    if (!child) continue;
    let forced = false;
    if (!(await waitForExit(child, ms))) {
      forced = true;
      await forceStop(child.pid);
      await waitForExit(child, 15_000);
    }
    results[name] = { forced, seconds: Math.round((Date.now() - started) / 1000) };
    log(`${name} ${forced ? "force-stopped (taskkill /T /F) after the grace" : "exited"} ${results[name].seconds}s after the stop`);
  }
  if (sentinel && sentinel.exitCode === null && sentinel.signalCode === null) sentinel.kill();
  return results;
}

/** The parts of the host record that differ between the Mac and the Windows CUDA box. */
function hostFacts(backend) {
  if (backend === "mlx") {
    return {
      model: execFileSync("sysctl", ["-n", "hw.model"], { encoding: "utf8" }).trim(),
      macos: execFileSync("sw_vers", ["-productVersion"], { encoding: "utf8" }).trim(),
      unifiedMemoryGiB: Math.round(os.totalmem() / 2 ** 30),
    };
  }
  let gpu = null;
  try {
    gpu = execFileSync(
      "nvidia-smi",
      [`--id=${CUDA_PHYSICAL_GPU}`, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
      { encoding: "utf8", windowsHide: true, timeout: 30_000 },
    ).trim();
  } catch {
    // recorded as null
  }
  return {
    windows: os.release(),
    gpu,
    physicalGpu: CUDA_PHYSICAL_GPU,
    hostMemoryGiB: Math.round(os.totalmem() / 2 ** 30),
    freeHostMemoryGiB: Math.round(os.freemem() / 2 ** 30),
  };
}

/**
 * The cargo environment for this checkout (its dev-host build slot, else cargo's default build
 * folder) and the API binary the release build leaves there. The --build-only step and the render
 * step resolve the same slot, so the render finds the binary the build made.
 */
export function apiBuild(root, { env = process.env, exec, platform = process.platform } = {}) {
  const buildEnv = cargoBuildEnv(root, { env, exec, platform });
  return { env: buildEnv, binary: cargoBinary("sceneworks-rust-api", { root, platform, env: buildEnv, exec }) };
}

const cargoBuild = (plan, root, build) => {
  const result = spawnSync("cargo", plan.build, { cwd: root, env: build.env, stdio: "inherit" });
  if (result.status !== 0) throw new Error("cargo build failed");
};

async function main(env = process.env, argv = process.argv.slice(2)) {
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
  // 1. Host refusals (OS, CPU, runner, output under RUNNER_TEMP, tile options), before the build.
  const plan = planRun(env, { root });
  const { backend, output, capGiB, tileScript } = plan;
  const args = plan.tileArgs;
  const hfHome = env.PB_TILES_HF_HOME ? path.resolve(env.PB_TILES_HF_HOME) : null;
  mkdirSync(output, { recursive: true });
  const progressLog = path.join(output, "progress.log");
  const progress = (message) => progressLine(progressLog, message);

  if (argv.includes("--build-only")) {
    const build = apiBuild(root, { env });
    cargoBuild(plan, root, build);
    progress(`built ${path.basename(build.binary)} (${backend})`);
    return 0;
  }
  // A one-tile dry run loads the catalog and the WebAssembly encoder and checks the tile options. It
  // names the run's --out, as the render does: the tile script refuses --candidates without one.
  const probe = spawnSync(process.execPath, [tileScript, "--dry-run", "--out", plan.tiles, ...args, "--limit", "1"], {
    cwd: path.join(root, "apps/web"),
    encoding: "utf8",
  });
  if (probe.status !== 0) {
    throw new Error(`tile script dry run failed (run npm ci in apps/web?): ${(probe.stderr || probe.stdout).trim()}`);
  }
  const sha = execFileSync("git", ["rev-parse", "HEAD"], { cwd: root, encoding: "utf8" }).trim();
  if (argv.includes("--check")) {
    // Metadata only: parsed options, routing and paths. No build, no app, no model.
    const lines = probe.stdout.trim().split("\n");
    console.log(JSON.stringify({ check: "ok", sourceSha: sha, runner: env.RUNNER_NAME ?? null, ...plan, dryRun: lines.slice(-3) }, null, 2));
    return 0;
  }
  // No host name, home path or user name: the runner name identifies the host.
  const host = {
    runner: env.RUNNER_NAME ?? null,
    backend,
    runnerTarget: plan.target,
    cpu: os.cpus()[0]?.model ?? "unknown",
    ...hostFacts(backend),
    workerCapGiB: capGiB,
    hfCacheFrom: plan.hfCacheFrom,
    encoder: /^encoder: (.+) \(loaded\)$/m.exec(probe.stdout)?.[1] ?? null,
    sourceSha: sha,
    tileArgs: args,
  };

  // 2. Build (MLX; a no-op the second time, under the lease), or reuse the CUDA --build-only build
  // (made under vcvars, outside the GPU lease).
  const build = apiBuild(root, { env });
  if (backend === "mlx") cargoBuild(plan, root, build);
  else if (!existsSync(build.binary)) throw new Error(`${build.binary} is missing; the workflow builds it with --build-only first`);
  const binary = build.binary;

  // 3. The GPU lease. CUDA: windows_cuda_execution.py must already hold the physical-GPU lease
  // around this process. MLX: the host Metal lease (re-executes this script under it and returns
  // true in the outer process), then the API and the guarded worker.
  if (backend === "cuda") {
    if (!env.SW_CI_CUDA_EXECUTION_ACTIVE) {
      throw new Error("the cuda backend renders only under scripts/ci/windows_cuda_execution.py (no GPU lease held)");
    }
    progress(`CUDA lease held (physical GPU ${CUDA_PHYSICAL_GPU}); starting the API and the Candle worker`);
    writeFileSync(path.join(output, "host.json"), `${JSON.stringify(host, null, 2)}\n`);
    console.log(JSON.stringify(host, null, 2));
  } else {
    // The outer process only waits on the lease supervisor, which re-runs this script once it holds
    // the lease; until the inner run logs "Metal lease held", the wait is for the lease itself.
    if (!env.SCENEWORKS_METAL_EXECUTION_LOCK_FD) {
      progress(`built; waiting for the host Metal lease (limit ${Number(env.PB_TILES_LEASE_WAIT_SECONDS || 7200)}s)`);
      const leaseStarted = Date.now();
      const leaseTimer = setInterval(() => {
        const held = existsSync(progressLog) && readFileSync(progressLog, "utf8").includes("Metal lease held");
        if (!held) progress(`still waiting for the host Metal lease, ${Math.round((Date.now() - leaseStarted) / 1000)}s`);
        else clearInterval(leaseTimer);
      }, 60_000);
      try {
        if (await enterMacMetalExecution(Number(env.PB_TILES_LEASE_WAIT_SECONDS || 7200))) return process.exitCode ?? 1;
      } finally {
        clearInterval(leaseTimer);
      }
    } else if (await enterMacMetalExecution(Number(env.PB_TILES_LEASE_WAIT_SECONDS || 7200))) {
      return process.exitCode ?? 1;
    }
    progress("Metal lease held; starting the API and the MLX worker");
    // Under the lease: other GPU work on this host has drained, so free memory now is what the
    // worker gets. Refuse rather than start below the cap plus headroom.
    host.freeGiBUnderLease = freeGiB(host.unifiedMemoryGiB);
    writeFileSync(path.join(output, "host.json"), `${JSON.stringify(host, null, 2)}\n`);
    console.log(JSON.stringify(host, null, 2));
    if (host.freeGiBUnderLease == null || host.freeGiBUnderLease < capGiB + 10) {
      throw new Error(`${host.freeGiBUnderLease ?? "unknown"} GiB free unified memory < worker cap ${capGiB} + 10 GiB; not starting`);
    }
  }
  const state = path.join(output, "state");
  const logs = path.join(output, "logs");
  for (const dir of [path.join(state, "data"), path.join(state, "config"), logs]) mkdirSync(dir, { recursive: true });
  // CUDA: both app processes watch this sentinel's PID; ending its stdin is their graceful stop.
  const sentinel =
    backend === "cuda"
      ? spawn(process.execPath, ["-e", 'process.stdin.resume();process.stdin.on("end",()=>process.exit(0));'], {
          stdio: ["pipe", "ignore", "ignore"],
          windowsHide: true,
        })
      : null;
  const baseEnv = apiEnv(env, { state, hfHome, backend });
  const apiLog = path.join(logs, "api.log");
  const apiFd = openSync(apiLog, "w");
  const api = spawn(binary, [], {
    cwd: root,
    env: sentinel ? { ...baseEnv, SCENEWORKS_PARENT_PID: String(sentinel.pid) } : baseEnv,
    stdio: ["ignore", apiFd, apiFd],
    windowsHide: true,
  });
  closeSync(apiFd);
  // For the MLX workflow's always() stop step: on a cancel or job timeout this process gets no signal
  // (the lease supervisor runs it in its own session), so that step stops the worker gracefully and
  // then waits for the supervisor, which exits only once everything it owns has exited.
  const pidFile = path.join(output, "pids.json");
  const supervisor = env.SCENEWORKS_METAL_EXECUTION_LOCK_FD ? process.ppid : null;
  if (backend === "mlx") writePids(pidFile, { api: api.pid, workerGuard: null, supervisor });
  let worker = null;
  let memoryGuard = null;
  const guardFile = path.join(output, "worker-guard.txt");
  const alive = appAlive(api, () => worker, guardFile);
  const workerName = backend === "cuda" ? "Candle worker" : "MLX worker";
  let status = 1;
  try {
    const url = await waitFor(async () => boundApiUrl(readFileSync(apiLog, "utf8")), 180, "API port announcement", alive);
    await waitFor(
      async () => (await requestJson(`${url}/api/v1/health`)).readiness?.status === "ready",
      180,
      "API readiness",
      alive,
    );
    const workerId = `prompt-builder-tiles-${env.GITHUB_RUN_ID ?? process.pid}`;
    const environment = workerEnv(baseEnv, { backend, url, workerId, parentPid: sentinel?.pid ?? null });
    if (backend === "cuda") {
      const workerFd = openSync(path.join(logs, "worker.log"), "w");
      worker = spawn(binary, [], { cwd: root, env: environment, stdio: ["ignore", workerFd, workerFd], windowsHide: true });
      closeSync(workerFd);
      writeFileSync(guardFile, "");
      memoryGuard = startWorkingSetGuard(worker.pid, {
        capBytes: capGiB * 2 ** 30,
        file: guardFile,
        onExceed: () => {
          progress(`worker working set above the ${capGiB} GiB cap; stopping the app`);
          sentinel.stdin.end();
        },
      });
    } else {
      const guardFd = openSync(guardFile, "w");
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
        metalChildOptions({ cwd: root, env: environment, stdio: ["ignore", guardFd, guardFd] }),
      );
      closeSync(guardFd);
      writePids(pidFile, { api: api.pid, workerGuard: worker.pid, supervisor });
    }
    progress(`API ready; waiting for the ${workerName} to register`);
    await waitFor(
      async () => (await requestJson(`${url}/api/v1/workers`)).some((w) => w.id === workerId && w.status === "idle"),
      300,
      `${workerName} registration`,
      alive,
    );

    // 4. Model. The catalog read is the API's install-state sweep of the whole model library: cold
    // on the first read after start and after the download job invalidates it, so it gets its own
    // limit, and the run says how long it took.
    const catalogSeconds = catalogTimeoutSeconds(env);
    const model = async () => {
      const started = Date.now();
      progress(`reading the model catalog (cold install-state sweep; limit ${catalogSeconds}s)`);
      const models = await withHeartbeat(
        requestJson(`${url}/api/v1/models`, { timeoutSeconds: catalogSeconds }),
        "model catalog read",
        progress,
      );
      const entry = models.find((m) => m.id === MODEL_ID);
      progress(
        `model catalog: ${models.length} models in ${Math.round((Date.now() - started) / 1000)}s; ` +
          `${MODEL_ID} installState=${entry?.installState ?? "absent"}`,
      );
      return entry;
    };
    if ((await model())?.installState !== "installed") {
      progress(`${MODEL_ID} not installed in the model library; installing through the ordinary download job`);
      const job = await requestJson(`${url}/api/v1/models/${MODEL_ID}/download`, { method: "POST", body: {} });
      const downloadStarted = Date.now();
      let reportedAt = downloadStarted;
      const done = await waitFor(
        async () => {
          const snap = await requestJson(`${url}/api/v1/jobs/${job.id}`);
          if (Date.now() - reportedAt >= 60_000) {
            reportedAt = Date.now();
            progress(downloadProgressLine(snap, Math.round((reportedAt - downloadStarted) / 1000)));
          }
          return ["completed", "failed", "canceled", "interrupted"].includes(snap.status) && snap;
        },
        3600,
        `${MODEL_ID} download`,
        alive,
      );
      progress(`download job ${done.status} after ${Math.round((Date.now() - downloadStarted) / 1000)}s`);
      if (done.status !== "completed") {
        throw new Error(`${MODEL_ID} download ${done.status}; job: ${JSON.stringify(done).slice(0, 2000)}`);
      }
      const installed = await model();
      if (installed?.installState !== "installed") {
        throw new Error(`${MODEL_ID} still not installed after download: ${JSON.stringify(installed ?? null).slice(0, 2000)}`);
      }
    }

    // 5. Tiles, with the worker and the API watched (see watchTileRun).
    const tileRun = spawn(
      process.execPath,
      [
        tileScript,
        "--base",
        url,
        "--model",
        MODEL_ID,
        "--out",
        path.join(output, "tiles"),
        // Lossless 256 px masters of every rendered tile, kept in the artifact so a codec or
        // quality change can re-encode without a GPU (SW-7482).
        "--masters",
        path.join(output, "masters"),
        "--report",
        path.join(output, "report.json"),
        "--source-sha",
        sha,
        "--progress-log",
        progressLog,
        // A resumed run (resume_from_run): the earlier run's report, so a seeded tile whose prompt
        // or seed has changed since is rendered again instead of skipped.
        ...previousReportArgs(output),
        ...args,
      ],
      { cwd: path.join(root, "apps/web"), env, stdio: "inherit" },
    );
    const watched = await watchTileRun(tileRun, alive, {
      onGone: (err) => progress(`stopping the tile script: ${err.message}`),
    });
    status = watched.code;
    if (watched.gone) throw watched.gone;
  } finally {
    // 6. Stop the worker first, then the API. MLX: SIGTERM only, the worker's graceful stop path,
    // up to WORKER_STOP_SECONDS so an in-flight MLX command buffer can finish. CUDA: end the
    // sentinel (their parent-death shutdown) with the same grace, then force-stop only survivors.
    progress(`stopping the worker and the API (tile script exit ${status})`);
    if (backend === "cuda") {
      await stopWindowsApp({ sentinel, worker, api }, { log: progress });
      if (memoryGuard) progress(`worker memory guard: ${JSON.stringify(memoryGuard.stop())}`);
    } else {
      if (worker) await stopWorker(worker, { sampleFile: path.join(logs, "worker-stop-sample.txt"), log: progress });
      await stopChild(api, "API", { killAfterMs: 30_000 });
    }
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
