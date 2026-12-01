import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { NAG_ROUTES, dispatchPagAcceptanceOptions, pagExitCode, resolvePagConfig, selectPagRoutes } from "./pag-acceptance.mjs";
import {
  NAG_DEFAULTS,
  assertNagCancellation,
  evaluateNagRuns,
  nagRefusalCases,
  nagRunSpecs,
  observedNagDenoiseStep,
  waitForNagMetrics,
} from "./nag-acceptance-fixtures.mjs";

const SHA = "a".repeat(40);
test("NAG suite selects all required distinct production routes without changing PAG defaults", () => {
  assert.deepEqual(NAG_DEFAULTS, { phi: 4, tau: 2.5, alpha: 0.25 });
  assert.deepEqual(new Set(NAG_ROUTES.map((r) => r.id)), new Set([
    "nag-krea-turbo-t2i", "nag-krea-turbo-on-raw", "nag-z-image-turbo-t2i", "nag-krea-raw-t2i",
    "nag-krea-turbo-edit", "nag-krea-raw-edit", "nag-z-image-turbo-lora", "nag-krea-turbo-img2img",
    "nag-krea-raw-img2img", "nag-z-image-turbo-img2img",
  ]));
  const inputs = { profile: "tier2-ab", ref: SHA, backend: "mlx", moss_options_json: JSON.stringify({ suite: "nag-acceptance", preflight_only: false, stage_missing: true }) };
  assert.equal(dispatchPagAcceptanceOptions(inputs, SHA).suite, "nag-acceptance");
  assert.throws(() => dispatchPagAcceptanceOptions({ ...inputs, moss_options_json: '{"suite":"nag-acceptance","routes":["krea-turbo-t2i"]}' }, SHA), /unknown guidance route/);
  const cfg = resolvePagConfig({ PAG_ACCEPTANCE_SUITE: "nag-acceptance", PAG_ACCEPTANCE_BACKEND: "mlx", PAG_ACCEPTANCE_SOURCE_SHA: SHA, PAG_ACCEPTANCE_SOURCE_DIR: "/source", PAG_ACCEPTANCE_WORK: "/work" }, { platform: "darwin", home: "/home/test" });
  assert.equal(cfg.routes.length, 10);
  assert.equal(cfg.suite, "nag-acceptance");
});

test("Explicit NAG routes mix the original accelerator comparison with the frozen reference controls", () => {
  const ids = ["nag-krea-turbo-reference-t2i", "nag-krea-turbo-on-raw", "nag-z-image-turbo-reference-t2i"];
  assert.deepEqual(selectPagRoutes("", "nag-acceptance"), NAG_ROUTES);
  const inputs = {
    profile: "tier2-ab", ref: SHA, backend: "mlx",
    moss_options_json: JSON.stringify({ suite: "nag-acceptance", routes: ids, preflight_only: false, stage_missing: true }),
  };
  const dispatch = dispatchPagAcceptanceOptions(inputs, SHA);
  assert.equal(dispatch.routes, JSON.stringify(ids));
  assert.throws(() => selectPagRoutes(JSON.stringify(ids), "pag-acceptance"), /unknown guidance route/);
  assert.throws(() => selectPagRoutes(JSON.stringify([...ids, ids[0]]), "nag-acceptance"), /non-empty and unique/);
  const cfg = resolvePagConfig({
    PAG_ACCEPTANCE_SUITE: dispatch.suite, PAG_ACCEPTANCE_BACKEND: dispatch.backend,
    PAG_ACCEPTANCE_SOURCE_SHA: dispatch.source_sha, PAG_ACCEPTANCE_ROUTES: dispatch.routes,
    PAG_ACCEPTANCE_SOURCE_DIR: "/source", PAG_ACCEPTANCE_WORK: "/work",
  }, { platform: "darwin", home: "/home/test" });
  assert.deepEqual(cfg.routes.map(({ id }) => id), ids);
  for (const [index, originalId, seed] of [[0, "nag-krea-turbo-t2i", 71760], [2, "nag-z-image-turbo-t2i", 71770]]) {
    const route = cfg.routes[index];
    const original = NAG_ROUTES.find(({ id }) => id === originalId);
    const referenceNag = { negativePrompt: "Glasses.", phi: 4, tau: 2.5, alpha: 0.25 };
    assert.deepEqual(route, {
      ...original, id: ids[index], body: { ...original.body, prompt: "Portrait of AI researcher." },
      nagOn: referenceNag, nagCustom: { phi: 5, tau: 2.5, alpha: 0.25 },
    });
    assert.equal(route.body.seed, seed);
    assert.deepEqual(nagRunSpecs(route), [
      { label: "off", nag: null },
      { label: "phi_zero", nag: { ...referenceNag, phi: 0 } },
      { label: "alpha_zero", nag: { ...referenceNag, alpha: 0 } },
      { label: "nag_default", nag: referenceNag },
      { label: "nag_custom", nag: { ...referenceNag, phi: 5 } },
    ]);
  }
  const accelerator = cfg.routes[1];
  assert.equal(accelerator.body.seed, 71761);
  assert.deepEqual(accelerator.body.loras, [{ id: "krea2_turbo_accel", weight: 1 }]);
  assert.equal(accelerator.expectedSamplingRegime, "krea_2_turbo");
  assert.deepEqual(nagRunSpecs(accelerator).at(-1), {
    label: "nag_custom", nag: { negativePrompt: "eyeglasses", phi: 2, tau: 1.5, alpha: 0.5 },
  });
  const routes = cfg.routes.map(({ id, family }) => ({ id, family, status: "ran", verdict: "passed" }));
  const report = { mode: "run", requiredRoutes: ids, requiredFamilies: ["krea_2", "z_image"], routes };
  assert.equal(pagExitCode(report), 0);
  routes[0].status = "skipped";
  assert.equal(pagExitCode(report), 1);
});

test("Managed Windows NAG retains one confirmed evidence root until post cleanup", async () => {
  const workflow = await readFile(new URL("../.github/workflows/pag-acceptance.yml", import.meta.url), "utf8");
  const cuda = workflow.split(/^  cuda:\r?$/m)[1];
  assert.match(cuda, /\$env:RUNNER_TEMP = Join-Path \$env:PAG_ACCEPTANCE_WORK 'evidence'[\s\S]*windows_cuda_execution\.py/);
  assert.match(cuda, /path: \|[\s\S]*env\.PAG_ACCEPTANCE_WORK \}\}\/evidence\/[\s\S]*inputs\.suite != 'nag-acceptance' && format\(/);
  assert.match(cuda, /steps\.cuda-evidence\.outcome == 'success'[\s\S]*ARTIFACT_ID[\s\S]*ARTIFACT_DIGEST[\s\S]*DEV_HOST_WORK_UPLOADS_COMPLETE=true/);
  assert.match(cuda, /name: Remove scratch directories\s+if: \$\{\{ always\(\) && inputs\.suite != 'nag-acceptance' \}\}/);
});

test("NAG completeness refuses a skipped promised route even when its family passed elsewhere", () => {
  const report = { mode: "run", requiredFamilies: ["krea_2", "z_image"], requiredRoutes: NAG_ROUTES.map((r) => r.id), routes: NAG_ROUTES.map((r) => ({ id: r.id, family: r.family, status: "ran", verdict: "passed" })) };
  assert.equal(pagExitCode(report), 0);
  report.routes.find((r) => r.id === "nag-krea-raw-edit").status = "skipped";
  assert.equal(pagExitCode(report), 1);
});

function evidence(route, activeSteps = 8) {
  return nagRunSpecs(route).map((spec) => {
    const active = spec.nag && spec.nag.phi > 0 && spec.nag.alpha > 0;
    const receipt = active ? { phi: spec.nag.phi, tau: spec.nag.tau, alpha: spec.nag.alpha, activeSteps } : null;
    return { label: spec.label, status: "completed", progress: { monotonicProgress: true }, nagReport: receipt, shareNagReport: receipt,
      requestedRecipeNag: spec.nag, shareNag: spec.nag, contentSha256: active ? spec.label : "baseline",
      jobMetrics: { totalMs: 1000, peakMemoryBytes: 1024 }, samplingRegime: route.expectedSamplingRegime };
  });
}

test("NAG evidence refuses changed bypass pixels, fabricated receipts, lost overrides and missing device metrics", () => {
  const route = NAG_ROUTES[0];
  assert.equal(evaluateNagRuns(route, evidence(route)).verdict, "passed");
  let runs = evidence(route);
  runs[1].contentSha256 = "different";
  assert.throws(() => evaluateNagRuns(route, runs), /disabled NAG changed/);
  runs = evidence(route);
  runs[1].nagReport = { ...runs[3].nagReport };
  assert.throws(() => evaluateNagRuns(route, runs), /inactive NAG has receipt/);
  runs = evidence(route);
  runs[4].shareNag = { ...runs[4].shareNag, phi: 4 };
  assert.throws(() => evaluateNagRuns(route, runs), /requested NAG drift/);
  runs = evidence(route);
  runs[3].jobMetrics.peakMemoryBytes = null;
  assert.throws(() => evaluateNagRuns(route, runs), /missing native peak memory/);
  runs = evidence(route);
  runs[1].requestedRecipeNag = null;
  assert.throws(() => evaluateNagRuns(route, runs), /requested NAG drift/);
  runs = evidence(route);
  runs[4].contentSha256 = runs[3].contentSha256;
  assert.throws(() => evaluateNagRuns(route, runs), /changed NAG settings/);
  runs = evidence(route);
  runs[3].nagReport = { ...runs[3].nagReport, activeSteps: 0 };
  assert.throws(() => evaluateNagRuns(route, runs), /activeSteps/);
});

test("NAG verdict reports an unsuccessful arm before checking later missing arms", () => {
  const route = NAG_ROUTES.find(({ id }) => id === "nag-krea-turbo-on-raw");
  const completed = evidence(route).slice(0, 3);
  const error = "job failed: MLX prepared source accounting failed: unsupported: prepared accounting requires a finalized prepared LoadSpec";
  const failed = { label: "nag_default", status: "error", error };
  assert.throws(() => evaluateNagRuns(route, [...completed, failed]), (err) => {
    assert.ok(err.message.startsWith(`${route.id}/${failed.label}: ${error}`));
    return true;
  });
  assert.throws(() => evaluateNagRuns(route, completed), { code: "ERR_ASSERTION", actual: 3, expected: 5 });
});

test("NAG receipts prove the exact schedule on every full and truncated route", () => {
  const expected = {
    "nag-krea-turbo-t2i": 8,
    "nag-krea-turbo-on-raw": 8,
    "nag-z-image-turbo-t2i": 8,
    "nag-krea-raw-t2i": 52,
    "nag-krea-turbo-edit": 8,
    "nag-krea-raw-edit": 52,
    "nag-z-image-turbo-lora": 8,
    "nag-krea-turbo-img2img": 4,
    "nag-krea-raw-img2img": 21,
    "nag-z-image-turbo-img2img": 4,
  };
  for (const route of NAG_ROUTES) {
    const activeSteps = expected[route.id];
    if (route.mode === "img2img") {
      assert.equal(route.body.mode, "text_to_image");
      assert.equal(route.body.advanced.strength, 0.6);
      assert.equal(route.body.referenceStrength, undefined);
    }
    assert.equal(evaluateNagRuns(route, evidence(route, activeSteps)).verdict, "passed");
    assert.throws(() => evaluateNagRuns(route, evidence(route, activeSteps - 1)), /activeSteps differs from the executed schedule/);
  }
});

test("NAG metrics polling accepts delayed timing and memory after null and partial rows", async () => {
  const complete = { totalMs: 4200, peakMemoryBytes: 1024 };
  const responses = [null, { totalMs: 4200, peakMemoryBytes: null }, complete];
  let timestamp = 0;
  const metrics = await waitForNagMetrics(async () => responses.shift(), "mock job", {
    timeoutMs: 2000,
    now: () => timestamp,
    pause: async (ms) => { timestamp += ms; },
  });
  assert.deepEqual(metrics, complete);
  assert.equal(responses.length, 0);
  assert.equal(timestamp, 1000);
});

test("NAG metrics polling fails closed at the deadline if peak memory never arrives", async () => {
  let timestamp = 0;
  let reads = 0;
  await assert.rejects(waitForNagMetrics(async () => {
    reads++;
    return { totalMs: 4200, peakMemoryBytes: 0 };
  }, "mock job", {
    timeoutMs: 750,
    now: () => timestamp,
    pause: async (ms) => { timestamp += ms; },
  }), /mock job: timed out after 750ms waiting for NAG metrics \(missing native peak memory\)/);
  assert.equal(timestamp, 750);
  assert.equal(reads, 2);
});

test("NAG refusal probes preserve the valid fixture and independently address each admission rule", () => {
  const route = NAG_ROUTES.find(({ id }) => id === "nag-krea-raw-t2i");
  const baseline = { ...route.body, projectId: "owned-project", advanced: { ...route.body.advanced, nag: route.nagOn } };
  const original = structuredClone(baseline);
  const byLabel = Object.fromEntries(nagRefusalCases(baseline, "uploaded-image").map(({ label, body }) => [label, body]));
  const advanced = Object.fromEntries(Object.entries(byLabel).map(([label, body]) => [label, body.advanced]));
  for (const body of Object.values(byLabel)) {
    assert.equal(body.projectId, baseline.projectId);
    assert.equal(body.model, baseline.model);
    assert.equal(body.mode, "text_to_image");
  }
  assert.equal(advanced.phi_out_of_range.nag.phi, 20.0000001);
  assert.equal(advanced.tau_out_of_range.nag.tau, 0);
  assert.equal(advanced.alpha_out_of_range.nag.alpha, 1.01);
  assert.equal(advanced.blank_negative.nag.negativePrompt.trim(), "");
  assert.equal(advanced.active_cfg.guidanceScale, 3.5);
  assert.deepEqual(advanced.active_pag.pag, { scale: 1 });
  assert.equal(advanced.strict_control.controlMode, "canny");
  assert.equal(advanced.strict_control.controlImage, "uploaded-image");
  assert.deepEqual(baseline, original);
});

test("NAG cancellation requires actual in-progress denoising and no published output or receipt", () => {
  const running = { status: "running", stage: "generating", workerId: "owned-worker", progress: 0.18, message: "Image 1/1 — step 3/32." };
  assert.deepEqual(observedNagDenoiseStep(running, "owned-worker"), { step: 3, totalSteps: 32, progress: 0.18 });
  assert.equal(observedNagDenoiseStep(running, "other-worker"), null);
  assert.equal(observedNagDenoiseStep({ ...running, stage: "loading_model" }, "owned-worker"), null);
  assert.equal(observedNagDenoiseStep({ ...running, message: "Encoding prompt" }, "owned-worker"), null);
  assert.equal(observedNagDenoiseStep({ ...running, message: "Image 1/1 — step 32/32." }, "owned-worker"), null);

  const cancellation = {
    terminal: { ...running, status: "canceled", stage: "canceled", result: { assetIds: [], assetWrites: [] } },
    resultItems: { items: [], total: 0 },
    newAssetIds: [],
    workerId: "owned-worker",
  };
  assert.doesNotThrow(() => assertNagCancellation(cancellation));
  assert.throws(() => assertNagCancellation({ ...cancellation, terminal: running }), /terminal canceled/);
  assert.throws(() => assertNagCancellation({ ...cancellation, newAssetIds: ["unexpected-image"] }), /persisted an asset/);
  assert.throws(() => assertNagCancellation({ ...cancellation, resultItems: { total: 1 } }), /returned result items/);
  const reported = { ...cancellation.terminal, result: { recipe: { rawAdapterSettings: { nagExecutionReport: { activeSteps: 3 } } } } };
  assert.throws(() => assertNagCancellation({ ...cancellation, terminal: reported }), /fabricated an execution receipt/);
});
