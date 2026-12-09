// SW-7481 — source-only checks of the Prompt Builder tile runner and its dispatch-only workflow.
// Nothing here builds, starts the app or renders.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import { createServer } from "node:http";

import {
  apiEnv,
  assertRunnerTarget,
  boundApiUrl,
  downloadProgressLine,
  hfCacheSource,
  httpFailure,
  progressLine,
  requestJson,
  tileArgs,
  withHeartbeat,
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

test("the catalog read has its own long limit, not the 30 s of the ordinary calls", async () => {
  const source = await read("scripts/ci/prompt-builder-tiles/run.mjs");
  assert.match(source, /PB_TILES_CATALOG_TIMEOUT_SECONDS \|\| 1800/);
  assert.match(source, /requestJson\(`\$\{url\}\/api\/v1\/models`, \{ timeoutSeconds: catalogSeconds \}\)/);
  assert.doesNotMatch(source, /AbortSignal\.timeout|await fetch\(/);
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

test("a cancel or job timeout stops the worker with SIGTERM only, before the artifact is kept", async () => {
  const workflow = await read(".github/workflows/prompt-builder-tiles.yml");
  const stopAt = workflow.indexOf("- name: Stop the worker and the API gracefully");
  assert.ok(stopAt > workflow.indexOf("node scripts/ci/prompt-builder-tiles/run.mjs"));
  assert.ok(stopAt < workflow.indexOf("- name: Keep the tiles and the report"));
  const step = workflow.slice(stopAt, workflow.indexOf("- name: Publish the measurement"));
  assert.match(step, /if: always\(\)/);
  assert.match(step, /pgrep -P "\$guard"\); do kill -TERM/);
  assert.match(step, /seq 1 300/);
  assert.doesNotMatch(step.slice(0, step.indexOf('if runs "$api"')), /kill -(?:KILL|9)\b/);
  assert.match(workflow, /progress\.log\n/);
  assert.match(workflow, /if: failure\(\) \|\| cancelled\(\)/);
  const source = await read("scripts/ci/prompt-builder-tiles/run.mjs");
  assert.match(source, /pids\.json/);
  assert.match(source, /sleep\(300_000\)/);
  // The tile script runs while the worker and the API stay watched (run 48348776406 queued every
  // job after the guard stopped the worker), under a cap above the measured 49.8 GiB peak.
  assert.match(source, /const tileRun = spawn\(/);
  assert.match(source, /tileRun\.kill\("SIGTERM"\)/);
  assert.match(source, /PB_TILES_WORKER_CAP_GIB \|\| 80\)/);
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
