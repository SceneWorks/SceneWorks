// SW-7481 — checks of the Prompt Builder tile runner, its stop step and its dispatch-only workflow,
// with fake or stand-in processes. Nothing here builds, starts the app or renders.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { EventEmitter, once } from "node:events";
import { closeSync, mkdirSync, mkdtempSync, openSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  apiEnv,
  appAlive,
  assertRunnerTarget,
  boundApiUrl,
  catalogTimeoutSeconds,
  downloadProgressLine,
  hfCacheSource,
  httpFailure,
  previousReportArgs,
  progressLine,
  requestJson,
  stopChild,
  stopWorker,
  tileArgs,
  waitForExit,
  watchTileRun,
  withHeartbeat,
  writePids,
} from "./run.mjs";

const read = (rel) => readFile(new URL(`../../../${rel}`, import.meta.url), "utf8");

test("tile options JSON becomes tile-script flags and refuses anything else", () => {
  assert.deepEqual(tileArgs(""), []);
  assert.deepEqual(tileArgs("{}"), []);
  assert.deepEqual(tileArgs('{"sample":20,"projected_tiles":2500}'), ["--sample", "20", "--projected-tiles", "2500"]);
  assert.deepEqual(tileArgs('{"steps":"subject, pose","ids":["a","subject/man/b"],"limit":3,"force":true}'), [
    "--steps", "subject,pose", "--ids", "a,subject/man/b", "--limit", "3", "--force",
  ]);
  assert.deepEqual(tileArgs('{"force":false}'), []);
  assert.deepEqual(
    tileArgs('{"sample":20,"projected_tiles_by_step":{"subject":700,"pose":600,"clothing":800,"environment":250,"camera-light":150}}'),
    ["--sample", "20", "--projected-tiles-by-step", "subject=700,pose=600,clothing=800,environment=250,camera-light=150"],
  );
  assert.throws(() => tileArgs('{"projected_tiles_by_step":{}}'), /projected_tiles_by_step/);
  assert.throws(() => tileArgs('{"projected_tiles_by_step":{"subject":0}}'), /projected_tiles_by_step/);
  assert.throws(() => tileArgs('{"projected_tiles_by_step":{"a=b":1}}'), /projected_tiles_by_step/);
  assert.throws(() => tileArgs('{"projected_tiles_by_step":[700]}'), /projected_tiles_by_step/);
  assert.throws(() => tileArgs("[]"), /JSON object/);
  assert.throws(() => tileArgs("{nope"), /JSON object/);
  assert.throws(() => tileArgs('{"sample":0}'), /positive integer/);
  assert.throws(() => tileArgs('{"sample":"20"}'), /positive integer/);
  assert.throws(() => tileArgs('{"steps":"a b; rm"}'), /comma list/);
  assert.throws(() => tileArgs('{"model":"x"}'), /unknown tile option/);
  // resume_from_run is the workflow's: no tile-script flag, but a bad value is refused here too.
  assert.deepEqual(tileArgs('{"resume_from_run":48367985202,"sample":24}'), ["--sample", "24"]);
  assert.deepEqual(tileArgs('{"ids":"a","candidates":4}'), ["--ids", "a", "--candidates", "4"]);
  assert.deepEqual(tileArgs('{"candidates":2,"candidate_ids":["subject-lips-full","appearance/camera-holga"]}'), [
    "--candidates",
    "2",
    "--candidate-ids",
    "subject-lips-full,appearance/camera-holga",
  ]);
  assert.throws(() => tileArgs('{"candidate_ids":"Bad Id"}'), /candidate_ids must be a comma list of ids/);
  assert.throws(() => tileArgs('{"candidates":0}'), /candidates must be a positive integer/);
  assert.throws(() => tileArgs('{"resume_from_run":"48367985202"}'), /resume_from_run/);
  assert.throws(() => tileArgs('{"resume_from_run":0}'), /resume_from_run/);
});

test("every run writes and uploads a lossless master next to each tile", async () => {
  const script = await read("scripts/ci/prompt-builder-tiles/run.mjs");
  assert.match(script, /"--masters",\n\s+path\.join\(output, "masters"\),/);
  const workflow = await read(".github/workflows/prompt-builder-tiles.yml");
  assert.match(workflow, /\$\{\{ env\.PB_TILES_OUTPUT \}\}\/tiles\/\n\s+\$\{\{ env\.PB_TILES_OUTPUT \}\}\/masters\/\n/);
});

test("resume_from_run seeds the output with that run's kept tiles before the run, which skips them", async () => {
  const workflow = await read(".github/workflows/prompt-builder-tiles.yml");
  const at = (name) => workflow.indexOf(`- name: ${name}`);
  assert.ok(at("Find the run to resume from") < at("Download the earlier run's tiles"));
  assert.ok(at("Download the earlier run's tiles") < at("Seed this run's tiles from them"));
  assert.ok(at("Seed this run's tiles from them") < at("Build, start the app and render the selected tiles"));
  const download = workflow.slice(at("Download the earlier run's tiles"), at("Seed this run's tiles from them"));
  assert.match(download, /pattern: prompt-builder-tiles-\*\n/);
  assert.match(download, /run-id: \$\{\{ steps\.resume\.outputs\.run_id \}\}\n/);
  assert.match(download, /path: \$\{\{ env\.PB_TILES_OUTPUT \}\}\/resume\n/);
  assert.match(workflow, /cp -R "\$PB_TILES_OUTPUT\/resume\/tiles\/\." "\$PB_TILES_OUTPUT\/tiles\/"/);
  // The seeded tiles keep their masters, and the earlier report comes along to check them against.
  assert.match(workflow, /cp -R "\$PB_TILES_OUTPUT\/resume\/masters\/\." "\$PB_TILES_OUTPUT\/masters\/"/);
  assert.match(workflow, /cp "\$PB_TILES_OUTPUT\/resume\/report\.json" "\$PB_TILES_OUTPUT\/previous-report\.json"/);
  const script = await read("scripts/ci/prompt-builder-tiles/run.mjs");
  assert.match(script, /\.\.\.previousReportArgs\(output\),\n\s+\.\.\.args,/);
  assert.deepEqual(previousReportArgs("/o", () => false), []);
  assert.deepEqual(previousReportArgs("/o", (file) => file === "/o/previous-report.json"), ["--previous-report", "/o/previous-report.json"]);
  assert.match(workflow, /\npermissions:\n {2}contents: read\n(?: {2}#.*\n)? {2}actions: read\n/);
  const dispatcher = await read(".github/workflows/memory-catalog-campaign.yml");
  const job = dispatcher.slice(dispatcher.indexOf("\n  prompt-builder-tiles:\n"), dispatcher.indexOf("uses: ./.github/workflows/prompt-builder-tiles.yml"));
  assert.match(job, /permissions:\n {6}contents: read\n(?: {6}#.*\n)? {6}actions: read\n/);
});

test("only nax-macos-2 can run the job: primary and any are refused, and so is the dev Mac", () => {
  assert.doesNotThrow(() => assertRunnerTarget("secondary", "nax-macos-2"));
  assert.throws(() => assertRunnerTarget("secondary", "nax-macos"), /requires nax-macos-2/);
  assert.throws(() => assertRunnerTarget("secondary", undefined), /requires nax-macos-2/);
  for (const target of ["primary", "any", "other", ""]) {
    assert.throws(() => assertRunnerTarget(target, "nax-macos"), /must be secondary/);
    assert.throws(() => assertRunnerTarget(target, "nax-macos-2"), /must be secondary/);
  }
});

test("the host record names where the model library came from, never a path", () => {
  assert.equal(hfCacheSource({}), "default ~/.cache/huggingface");
  assert.equal(hfCacheSource({ HF_HOME: "/Users/someone/hf", HF_HUB_CACHE: "/Users/someone/hub" }), "HF_HUB_CACHE");
  assert.equal(hfCacheSource({ HF_HOME: "/Users/someone/hf" }), "HF_HOME");
  assert.equal(hfCacheSource({ PB_TILES_HF_HOME: "/x", HF_HOME: "/y" }), "PB_TILES_HF_HOME");
});

test("the API URL comes only from its own api_listening event", () => {
  assert.equal(boundApiUrl('noise\n{"event":"api_listening","address":"127.0.0.1:43123"}\n'), "http://127.0.0.1:43123");
  assert.equal(boundApiUrl('{"event":"api_listening","address":"0.0.0.0:43123"}'), undefined);
  assert.equal(boundApiUrl('{"event":"other","address":"127.0.0.1:1"}'), undefined);
});

test("the owned API gets isolated state, an explicit library when given, never inherited SceneWorks settings", () => {
  const env = apiEnv(
    { PATH: "/bin", SCENEWORKS_ACCESS_TOKEN: "x", SCENEWORKS_METAL_EXECUTION_LOCK_FD: "5", HF_HUB_CACHE: "/elsewhere", HF_HOME: "/old" },
    { state: "/tmp/s", hfHome: "/w" },
  );
  assert.equal(env.PATH, "/bin");
  assert.equal(env.HF_HOME, "/w");
  assert.equal(env.HF_HUB_CACHE, undefined);
  assert.equal(env.SCENEWORKS_ACCESS_TOKEN, undefined);
  assert.equal(env.SCENEWORKS_METAL_EXECUTION_LOCK_FD, undefined);
  assert.equal(env.SCENEWORKS_DATA_DIR, "/tmp/s/data");
  assert.equal(env.SCENEWORKS_API_PORT, "0");
  assert.equal(env.SCENEWORKS_RUN_UTILITY_INPROCESS, "1");
  const ambient = apiEnv({ HF_HUB_CACHE: "/runner/hub", SCENEWORKS_API_PORT: "8000" }, { state: "/tmp/s" });
  assert.equal(ambient.HF_HUB_CACHE, "/runner/hub", "without an explicit library the runner's HF cache stays");
  assert.equal(ambient.HF_HOME, undefined);
  assert.equal(ambient.SCENEWORKS_API_PORT, "0");
});

async function withStubApi(handler, body) {
  const server = createServer(handler);
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  try {
    return await body(`http://127.0.0.1:${server.address().port}`);
  } finally {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  }
}

test("an API refusal is reported with its route, status and body, bounded", () => {
  assert.equal(
    httpFailure("POST", "http://127.0.0.1:1/api/v1/models/z_image_turbo/download", 409, '{"detail":"license"}').message,
    'POST /api/v1/models/z_image_turbo/download → HTTP 409: {"detail":"license"}',
  );
  assert.equal(httpFailure("GET", "http://127.0.0.1:1/api/v1/models", 500, "").message, "GET /api/v1/models → HTTP 500");
  assert.match(httpFailure("GET", "http://127.0.0.1:1/x", 500, "y".repeat(5000)).message, /… \(5000 chars\)$/);
});

test("requestJson waits for a slow answer within its own limit, and names the route when the limit passes", async () => {
  await withStubApi(
    (req, res) => {
      if (req.url === "/slow") {
        setTimeout(() => res.end(JSON.stringify([{ id: "z_image_turbo", installState: "installed" }])), 1500);
      } else if (req.url === "/refused") {
        res.writeHead(422, { "content-type": "application/json" });
        res.end('{"detail":"source is not yet verified on this host"}');
      } else if (req.method === "POST") {
        let body = "";
        req.on("data", (chunk) => (body += chunk));
        req.on("end", () => res.end(JSON.stringify({ echoed: JSON.parse(body) })));
      }
    },
    async (base) => {
      assert.deepEqual(await requestJson(`${base}/slow`, { timeoutSeconds: 5 }), [
        { id: "z_image_turbo", installState: "installed" },
      ]);
      await assert.rejects(requestJson(`${base}/slow`, { timeoutSeconds: 1 }), /GET \/slow got no answer within 1s/);
      await assert.rejects(requestJson(`${base}/refused`), /GET \/refused → HTTP 422: .*not yet verified on this host/);
      assert.deepEqual(await requestJson(`${base}/post`, { method: "POST", body: {} }), { echoed: {} });
    },
  );
});

test("progress lines are timestamped and go to stdout and progress.log", async () => {
  const written = [];
  const appended = [];
  progressLine("/o/progress.log", "reading the model catalog", {
    now: new Date("2026-12-09T17:40:05Z"),
    write: (line) => written.push(line),
    append: (file, text) => appended.push([file, text]),
  });
  assert.deepEqual(written, ["[17:40:05Z] reading the model catalog"]);
  assert.deepEqual(appended, [["/o/progress.log", "[17:40:05Z] reading the model catalog\n"]]);
  assert.equal(
    downloadProgressLine({ status: "running", progress: 0.42, message: "q4/transformer/model.safetensors" }, 120),
    'download job running progress=0.42 "q4/transformer/model.safetensors" after 120s',
  );
  const beats = [];
  const value = await withHeartbeat(new Promise((resolve) => setTimeout(() => resolve("done"), 120)), "catalog", (m) => beats.push(m), 50);
  assert.equal(value, "done");
  assert.ok(beats.length >= 1 && beats.every((m) => /^catalog: still waiting, \d+s$/.test(m)), beats.join("|"));
});

test("the catalog read has its own long limit, not the 30 s of the ordinary calls", () => {
  assert.equal(catalogTimeoutSeconds({}), 1800);
  assert.equal(catalogTimeoutSeconds({ PB_TILES_CATALOG_TIMEOUT_SECONDS: "45" }), 45);
});

class FakeChild extends EventEmitter {
  constructor(pid = 4242, exitsOn = []) {
    super();
    this.pid = pid;
    this.exitCode = null;
    this.signalCode = null;
    this.signals = [];
    this.exitsOn = new Set(exitsOn);
  }

  kill(signal) {
    this.signals.push(signal);
    if (this.exitsOn.has(signal)) setImmediate(() => this.exit(null, signal));
    return true;
  }

  exit(code, signal = null) {
    this.exitCode = code;
    this.signalCode = signal;
    this.emit("exit", code, signal);
  }
}

const pendingTimers = () => process.getActiveResourcesInfo().filter((kind) => kind === "Timeout").length;

test("waiting for an exit clears its timer as soon as the child exits", async () => {
  const before = pendingTimers();
  const child = new FakeChild();
  setTimeout(() => child.exit(0), 10);
  const started = Date.now();
  assert.equal(await waitForExit(child, 300_000), true);
  assert.ok(Date.now() - started < 2000);
  assert.equal(pendingTimers(), before, "no 300 s timer left behind to hold the run open");
  assert.equal(child.listenerCount("exit"), 0);

  const stuck = new FakeChild();
  assert.equal(await waitForExit(stuck, 20), false);
  assert.equal(stuck.listenerCount("exit"), 0);
  assert.equal(await waitForExit(child, 300_000), true, "an exited child resolves at once");
  assert.equal(pendingTimers(), before);
});

test("the API gets SIGTERM, and SIGKILL only when it outlives its limit; neither leaves a timer", async () => {
  const before = pendingTimers();
  const api = new FakeChild(1, ["SIGTERM"]);
  await stopChild(api, "API", { killAfterMs: 300_000 });
  assert.deepEqual(api.signals, ["SIGTERM"]);
  assert.equal(pendingTimers(), before);

  const warned = [];
  const stuck = new FakeChild(2, ["SIGKILL"]);
  await stopChild(stuck, "API", { killAfterMs: 20, log: (line) => warned.push(line) });
  assert.deepEqual(stuck.signals, ["SIGTERM", "SIGKILL"]);
  assert.deepEqual(warned, ["API did not exit after SIGTERM; SIGKILL"]);
});

test("the worker is stopped by SIGTERM only, its exit time is logged, and a slow exit is sampled", async () => {
  const before = pendingTimers();
  const guard = new FakeChild(10);
  const signals = [];
  const lines = [];
  const quick = await stopWorker(guard, {
    listChildren: (pid) => (pid === 10 ? [11] : []),
    signal: (pid, name) => {
      signals.push([pid, name]);
      setTimeout(() => guard.exit(0), 10);
    },
    sample: () => assert.fail("a prompt exit is not sampled"),
    sampleFile: "/o/logs/worker-stop-sample.txt",
    log: (line) => lines.push(line),
  });
  assert.equal(quick.exited, true);
  assert.deepEqual(signals, [[11, "SIGTERM"]]);
  assert.match(lines[0], /^worker exited \d+s after SIGTERM$/);
  assert.equal(pendingTimers(), before, "the 600 s limit is cleared when the worker exits");

  const slow = new FakeChild(20);
  const sampled = [];
  const slowSignals = [];
  const slowLines = [];
  const result = await stopWorker(slow, {
    waitMs: 60,
    sampleAfterMs: 20,
    listChildren: () => [21],
    signal: (pid, name) => slowSignals.push([pid, name]),
    sample: (pid, file) => sampled.push([pid, file]),
    sampleFile: "/o/logs/worker-stop-sample.txt",
    log: (line) => slowLines.push(line),
  });
  assert.equal(result.exited, false);
  assert.deepEqual(slowSignals, [[21, "SIGTERM"]], "never SIGKILL");
  assert.deepEqual(sampled, [[21, "/o/logs/worker-stop-sample.txt"]]);
  assert.match(slowLines[0], /^worker still running \d+s after SIGTERM; not SIGKILLed$/);
});

test("pids.json is replaced whole, with the supervisor PID, and no temporary file is left", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "pb-tiles-pids-"));
  try {
    const file = path.join(dir, "pids.json");
    writePids(file, { api: 1, workerGuard: null, supervisor: 3 });
    writePids(file, { api: 1, workerGuard: 2, supervisor: 3 });
    assert.deepEqual(JSON.parse(readFileSync(file, "utf8")), { api: 1, workerGuard: 2, supervisor: 3 });
    assert.deepEqual(readdirSync(dir), ["pids.json"]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

/** A tile run, an API and a worker as fake children, watched every 5 ms. */
function watchedRun() {
  const dir = mkdtempSync(path.join(os.tmpdir(), "pb-tiles-watch-"));
  const guardFile = path.join(dir, "worker-guard.txt");
  writeFileSync(guardFile, "started\nexit=-15 peak_tree_sampled_gib=50.4 cap_gib=80\n");
  const api = new FakeChild(1);
  const worker = new FakeChild(2);
  const tileRun = new FakeChild(3, ["SIGTERM"]);
  const gone = [];
  const result = watchTileRun(tileRun, appAlive(api, () => worker, guardFile), {
    everyMs: 5,
    onGone: (err) => gone.push(err.message),
  }).finally(() => rmSync(dir, { recursive: true, force: true }));
  return { api, worker, tileRun, gone, result };
}

test("the tile run is stopped with the reason when the worker exits", async () => {
  const run = watchedRun();
  setTimeout(() => run.worker.exit(null, "SIGTERM"), 20);
  const { code, gone } = await run.result;
  assert.equal(code, 1);
  assert.match(gone.message, /^worker exited \(started \| exit=-15 peak_tree_sampled_gib=50\.4 cap_gib=80\); see logs\/worker\.log$/);
  assert.deepEqual(run.gone, [gone.message]);
  assert.deepEqual(run.tileRun.signals, ["SIGTERM"]);
});

test("the tile run is stopped with the reason when the API exits", async () => {
  const run = watchedRun();
  setTimeout(() => run.api.exit(101), 20);
  const { gone } = await run.result;
  assert.equal(gone.message, "API exited; see logs/api.log");
  assert.deepEqual(run.tileRun.signals, ["SIGTERM"]);
});

test("a tile run that finishes on its own is not reported as an app exit", async () => {
  const before = pendingTimers();
  const run = watchedRun();
  setTimeout(() => run.tileRun.exit(0), 40);
  assert.deepEqual(await run.result, { code: 0, gone: null });
  assert.deepEqual(run.gone, []);
  assert.deepEqual(run.tileRun.signals, []);
  assert.equal(pendingTimers(), before, "the 1 s watch is cleared");
});

/** The always() stop step's script against stand-in processes under a fresh output directory. */
async function withStopScene(fn) {
  const out = mkdtempSync(path.join(os.tmpdir(), "pb-tiles-stop-"));
  mkdirSync(path.join(out, "logs"));
  const started = [];
  const start = (command, args, options = {}) => {
    // Its own process group, so cleanup reaches a stand-in worker left running under its guard.
    const child = spawn(command, args, { stdio: "ignore", detached: true, ...options });
    started.push(child);
    return child;
  };
  const runStop = (env = {}) =>
    new Promise((resolve) => {
      const stop = spawn("bash", [stopScript, out], { env: { ...process.env, ...env }, stdio: ["ignore", "pipe", "pipe"] });
      let output = "";
      stop.stdout.on("data", (chunk) => (output += chunk));
      stop.stderr.on("data", (chunk) => (output += chunk));
      stop.on("exit", (code) => resolve({ code, output }));
    });
  try {
    await fn({ out, start, runStop });
  } finally {
    for (const child of started) {
      try {
        process.kill(-child.pid, "SIGKILL");
      } catch {
        // the group is gone
      }
    }
    rmSync(out, { recursive: true, force: true });
  }
}

const stopScript = fileURLToPath(new URL("./stop.sh", import.meta.url));
const exited = (child) => (child.exitCode !== null || child.signalCode !== null ? Promise.resolve() : once(child, "exit"));
// A worker that records each SIGTERM and exits on it (a SIGKILL would leave no record).
const WORKER = 'trap "echo TERM >> \\"$0\\"; exit 0" TERM; while :; do sleep 0.05; done';
// A worker that records SIGTERM and keeps running, for the limit case.
const STUBBORN_WORKER = 'trap "echo TERM >> \\"$0\\"" TERM; while :; do sleep 0.05; done';
// tree_guard.py's shape: runs one child and exits with it; its command line names the worker log.
const GUARD = "import subprocess, sys; sys.exit(subprocess.call(['bash', '-c', sys.argv[1], sys.argv[2]]))";
// The lease supervisor's shape: exits once the processes it owns have exited, here 2 s after the
// worker and the API (the run itself still has to stop), so the step's wait for it is exercised.
const SUPERVISOR = [
  "import os, sys, time",
  "pids = [int(p) for p in sys.argv[1:3]]",
  "def alive(pid):",
  "    try:",
  "        os.kill(pid, 0)",
  "        return True",
  "    except OSError:",
  "        return False",
  "while any(alive(p) for p in pids): time.sleep(0.05)",
  "time.sleep(2)",
].join("\n");

test("the stop step stops the worker by SIGTERM, then the API, then waits for the lease supervisor", async () => {
  await withStopScene(async ({ out, start, runStop }) => {
    const record = path.join(out, "worker-signals.txt");
    const guard = start("python3", ["-I", "-c", GUARD, WORKER, record, path.join(out, "logs", "worker.log")]);
    const apiLog = openSync(path.join(out, "logs", "api.log"), "w");
    const api = start("/bin/sleep", ["600"], { stdio: ["ignore", apiLog, "ignore"] });
    closeSync(apiLog);
    const supervisor = start("python3", ["-I", "-c", SUPERVISOR, String(guard.pid), String(api.pid), "metal_execution_lock.py", "--", "node", "scripts/ci/prompt-builder-tiles/run.mjs"]);
    writeFileSync(path.join(out, "pids.json"), JSON.stringify({ api: api.pid, workerGuard: guard.pid, supervisor: supervisor.pid }));
    await new Promise((resolve) => setTimeout(resolve, 300));

    const { code, output } = await runStop({ PB_TILES_STOP_WORKER_SECONDS: "20", PB_TILES_STOP_API_SECONDS: "20", PB_TILES_STOP_SUPERVISOR_SECONDS: "20" });
    assert.equal(code, 0, output);
    assert.match(output, /worker still running; SIGTERM and wait up to 20 s\nworker exited\n/);
    assert.match(output, /waiting up to 20 s for the Metal lease supervisor to exit/);
    assert.doesNotMatch(output, /::warning::/);
    await Promise.all([exited(guard), exited(api), exited(supervisor)]);
    assert.equal(readFileSync(record, "utf8"), "TERM\n", "the worker got SIGTERM once, and nothing else");
    assert.equal(guard.exitCode, 0);
    assert.equal(api.signalCode, "SIGTERM");
  });
});

test("a worker that outlives the limit is left running with a warning naming the orphan cleanup", async () => {
  await withStopScene(async ({ out, start, runStop }) => {
    const record = path.join(out, "worker-signals.txt");
    const guard = start("python3", ["-I", "-c", GUARD, STUBBORN_WORKER, record, path.join(out, "logs", "worker.log")]);
    writeFileSync(path.join(out, "pids.json"), JSON.stringify({ api: null, workerGuard: guard.pid, supervisor: null }));
    await new Promise((resolve) => setTimeout(resolve, 300));
    const { code, output } = await runStop({ PB_TILES_STOP_WORKER_SECONDS: "1" });
    assert.equal(code, 0, output);
    assert.match(output, /::warning::MLX worker still running after 1 s\. It is not SIGKILLed here, but the runner's orphan cleanup at job end will SIGKILL it\./);
    assert.equal(guard.exitCode, null, "still running: never SIGKILLed by the step");
    assert.equal(readFileSync(record, "utf8"), "TERM\n");
  });
});

test("the stop step leaves a process alone when its PID now names another program", async () => {
  await withStopScene(async ({ out, start, runStop }) => {
    const other = start("/bin/sleep", ["600"]);
    writeFileSync(path.join(out, "pids.json"), JSON.stringify({ api: other.pid, workerGuard: other.pid, supervisor: other.pid }));
    await new Promise((resolve) => setTimeout(resolve, 100));
    const { code, output } = await runStop({ PB_TILES_STOP_WORKER_SECONDS: "1", PB_TILES_STOP_API_SECONDS: "1", PB_TILES_STOP_SUPERVISOR_SECONDS: "1" });
    assert.equal(code, 0, output);
    assert.equal(output, "");
    assert.equal(other.exitCode, null);
    assert.equal(other.signalCode, null);
  });
});

test("the stop step exits cleanly on a missing, half-written or odd pids.json", async () => {
  await withStopScene(async ({ out, runStop }) => {
    assert.deepEqual(await runStop(), { code: 0, output: "" });
    for (const text of ['{"api": 12', "not json", '{"api": "12; rm -rf /", "workerGuard": -3, "supervisor": 0}']) {
      writeFileSync(path.join(out, "pids.json"), text);
      assert.deepEqual(await runStop(), { code: 0, output: "" }, text);
    }
  });
});

test("the stop step runs the stop script on always(), after the run and before the artifact is kept", async () => {
  const workflow = await read(".github/workflows/prompt-builder-tiles.yml");
  const stopAt = workflow.indexOf("- name: Stop the worker and the API gracefully");
  assert.ok(stopAt > workflow.indexOf("node scripts/ci/prompt-builder-tiles/run.mjs"));
  assert.ok(stopAt < workflow.indexOf("- name: Keep the tiles and the report"));
  const step = workflow.slice(stopAt, workflow.indexOf("- name: Publish the measurement"));
  assert.match(step, /if: always\(\)/);
  assert.match(step, /bash scripts\/ci\/prompt-builder-tiles\/stop\.sh "\$PB_TILES_OUTPUT"/);
  assert.match(workflow, /progress\.log\n/);
  assert.match(workflow, /logs\/\n/);
  assert.match(workflow, /if: failure\(\) \|\| cancelled\(\)/);
});

test("the tile workflow is manual-only, pinned to nax-macos-2, per-run and uploads tiles plus the report", async () => {
  const workflow = await read(".github/workflows/prompt-builder-tiles.yml");
  const triggers = workflow.slice(workflow.indexOf("\non:"), workflow.indexOf("\npermissions:"));
  assert.match(triggers, /workflow_dispatch:/);
  assert.match(triggers, /workflow_call:/);
  assert.doesNotMatch(triggers, /\n {2}(?:push|pull_request|schedule|merge_group):/);
  assert.match(triggers, /options: \[secondary\]\n/);
  assert.match(workflow, /runs-on: \[self-hosted, macOS, ARM64, rw-mage, cv-validation\]\n/);
  assert.doesNotMatch(workflow, /signing|primary|'any'/);
  assert.match(workflow, /group: prompt-builder-tiles-\$\{\{ github\.run_id \}\}-\$\{\{ github\.run_attempt \}\}\n/);
  assert.match(workflow, /cancel-in-progress: false/);
  assert.match(workflow, /npm ci --prefix apps\/web/);
  assert.doesNotMatch(workflow, /cwebp/i);
  assert.match(workflow, /node scripts\/ci\/prompt-builder-tiles\/run\.mjs/);
  assert.match(workflow, /report\.json/);
  assert.match(workflow, /tiles\//);

  const dispatcher = await read(".github/workflows/memory-catalog-campaign.yml");
  assert.match(dispatcher, /- prompt-builder-tiles\n/);
  const job = dispatcher.slice(dispatcher.indexOf("\n  prompt-builder-tiles:\n"));
  assert.match(job, /uses: \.\/\.github\/workflows\/prompt-builder-tiles\.yml\n {4}with:\n.*\n {6}runner_target: secondary\n/);
  const preflight = dispatcher.slice(dispatcher.indexOf("if (i.profile === 'prompt-builder-tiles')"));
  assert.match(
    preflight,
    /^if \(i\.profile === 'prompt-builder-tiles'\) \{\n.*\n.*\(i\.flux3_app_runner_target \|\| 'secondary'\) !== 'secondary'\) \{ console\.error\([^)]*\); process\.exit\(1\); \}\n\s*emit\('enabled','false'\); process\.exit\(0\);/,
  );
});
