// SW-7481 — source-only checks of the Prompt Builder tile runner and its dispatch-only workflow.
// Nothing here builds, starts the app or renders.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import { apiEnv, assertRunnerTarget, boundApiUrl, hfCacheSource, tileArgs } from "./run.mjs";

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
