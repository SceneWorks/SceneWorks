// SW-7071 (DEC-18): weights-free unit & contract tests for scripts/prove-memory-adapter-equivalence.mjs.
// Runs in ordinary CI with zero GPU, zero model weights, and zero Cargo builds.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmod, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { fileSha256 } from "./lib/file-sha256.mjs";
import { ANCHOR_PLAN_PATH, planAnchor } from "./memory-calibration-harness.mjs";
import {
  DEFAULT_PROOF_ROUTE_ID,
  PROOF_ROUTE_SPECS,
  adapterBuildArgs,
  buildAdapterChildEnv,
  buildComparisonContract,
  buildFrozenRunRequest,
  buildRefusalRequests,
  compareMemoryMetric,
  compareProbeResponses,
  compareRefusalResults,
  compareRunFragments,
  main,
  renderEquivalenceSummary,
  resolveEquivalenceConfig,
  resolveProofPlan,
  stageProofModel,
} from "./prove-memory-adapter-equivalence.mjs";
import {
  MEMORY_ADAPTER_EQUIVALENCE_SUITE,
  dispatchOptions,
  snapshotDir,
} from "./tier2-ab.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const BASE = "1c6a48fb28884aed1a65df0a51253b334e15da46";
const HEAD = "cb4e5739054b26137d03f586185fb3cb6d43935c";
const PIN = "ac2551fc3fe2a1d24c28bdf967625e9f61ae541f";
const GIB = 1024 ** 3;
const MIB = 1024 ** 2;

const mlxEnv = (overrides = {}) => ({
  TIER2_AB_BACKEND: "mlx",
  TIER2_AB_SUITE: MEMORY_ADAPTER_EQUIVALENCE_SUITE,
  TIER2_AB_BASE_SHA: BASE,
  TIER2_AB_HEAD_SHA: HEAD,
  TIER2_AB_INFERENCE_SHA: PIN,
  TIER2_AB_BASE_DIR: "/w/base",
  TIER2_AB_HEAD_DIR: "/w/head",
  TIER2_AB_WORK: "/t/work",
  ...overrides,
});

function sampleHardware(workflowBackend) {
  if (workflowBackend === "mlx") {
    return {
      probe: "synthetic mlx probe",
      memoryBytes: 128 * GIB,
      mlxMemoryLimitBytes: 96 * GIB,
      wiredLimitBytes: 96 * GIB,
      model: "Mac16,5",
      chip: "Apple M4 Max",
      osVersion: "26.2",
      metalDevice: "Apple M4 Max",
    };
  }
  return {
    probe: "synthetic cuda probe",
    memoryBytes: 96 * GIB,
    deviceId: "0",
    name: "NVIDIA RTX PRO 6000",
    computeCapability: "12.0",
    driverVersion: "580.1",
    runtimeVersion: "12.8",
  };
}

function sampleFragment({
  status = "runtime_complete",
  workflowBackend = "mlx",
  planned,
  repository = "SceneWorks/z-image-turbo-mlx",
  resolvedRevision = "bb2bc9893b3c49ae96c813350775f791a2e8bc80",
  variant = "q4",
  activeBytes = 6 * GIB,
  allocatorBytes = 7 * GIB,
  predictedOverallBytes = 8 * GIB,
  qualityResult = "passed",
  negativeMutation = null,
} = {}) {
  const phase = (a, alloc) => ({
    activeBytes: a,
    allocatorBytes: alloc,
    reclaimableBytes: Math.max(0, alloc - a),
  });
  const isMlx = workflowBackend === "mlx";
  const actualAlloc = isMlx ? allocatorBytes : activeBytes;
  const pred = status === "gated"
    ? null
    : {
        conditioning: predictedOverallBytes,
        denoise: predictedOverallBytes,
        decode: predictedOverallBytes,
        overall: predictedOverallBytes,
      };
  const scenarios = status === "gated"
    ? [
        { name: "exact_fit", result: "not_run", reason: "baseline five-rung candle capture" },
        { name: "unknown_budget", result: "not_run", reason: "baseline five-rung candle capture" },
        { name: "stale_evidence", result: "not_run", reason: "baseline five-rung candle capture" },
        { name: "warm_repeat", result: "not_run", reason: "baseline five-rung candle capture" },
        { name: "cancel", result: "not_run", reason: "baseline five-rung candle capture" },
        { name: "error", result: "not_run", reason: "baseline five-rung candle capture" },
        { name: "loadability", result: "passed" },
        { name: "overlay", result: "not_applicable", reason: "plain target" },
      ]
    : status === "complete"
      ? [
          { name: "exact_fit", result: "passed", predictedBytes: predictedOverallBytes, effectiveBudgetBytes: predictedOverallBytes },
          { name: "unknown_budget", result: "passed" },
          { name: "stale_evidence", result: "passed" },
          { name: "warm_repeat", result: "passed" },
          { name: "cancel", result: "passed", reason: "ok", cleanupVerified: true, warmFollowUpPassed: true },
          { name: "error", result: "passed", reason: "ok", cleanupVerified: true, warmFollowUpPassed: true },
          { name: "loadability", result: "passed" },
          { name: "overlay", result: "not_applicable", reason: "plain target" },
        ]
      : [
          { name: "exact_fit", result: "passed", predictedBytes: predictedOverallBytes, effectiveBudgetBytes: predictedOverallBytes },
          { name: "unknown_budget", result: "passed" },
          { name: "stale_evidence", result: "passed" },
          { name: "warm_repeat", result: "passed", reason: "matched" },
          { name: "cancel", result: "not_run", reason: "registered-route parity capture" },
          { name: "error", result: "not_run", reason: "registered-route parity capture" },
          { name: "loadability", result: "passed" },
          { name: "overlay", result: "not_applicable", reason: "plain target" },
        ];
  const quality = status === "gated"
    ? { result: "not_run" }
    : status === "complete"
      ? {
          contract: "same seed, conditioning, sampling, precision",
          identicalInputs: true,
          result: qualityResult,
          maximumError: 0,
          meanError: 0,
          maximumErrorThreshold: 3 / 255,
          meanErrorThreshold: 1 / 255,
        }
      : {
          contract: "registered route deterministic RGB comparison",
          identicalInputs: true,
          warmPasses: 1,
          result: qualityResult,
          maximumError: 0,
          meanError: 0,
          rootMeanSquareError: 0,
          maximumErrorThreshold: 3 / 255,
          meanErrorThreshold: 1 / 255,
          rootMeanSquareErrorThreshold: 1.5 / 255,
        };
  const neg = status === "complete"
    ? (negativeMutation ?? {
        parameters: planned.strategy.parameters,
        measured: true,
        result: "failed_as_expected",
        maximumError: 0.25,
        meanError: 0.1,
      })
    : negativeMutation;
  return {
    status,
    strategy: structuredClone(planned.strategy),
    loadShape: planned.loadShape,
    artifact: { repository, resolvedRevision, variant },
    sweep: {
      axes: [],
      cases: [{ parameters: planned.strategy.parameters, result: "passed" }],
      rangeVerified: status !== "gated",
    },
    scenarios,
    predictedPeakBytes: pred,
    observedMemory: {
      conditioning: phase(Math.round(activeBytes * 0.7), Math.round(actualAlloc * 0.7)),
      denoise: phase(activeBytes, actualAlloc),
      decode: phase(Math.round(activeBytes * 0.9), Math.round(actualAlloc * 0.9)),
      overall: phase(activeBytes, actualAlloc),
    },
    quality,
    negativeMutation: neg,
    loadability: {
      result: "passed",
      resolvedPathFingerprint: `${repository}@${resolvedRevision}:${variant}`,
    },
    diagnostics: {
      source: isMlx ? "memory-mlx-adapter" : "memory-candle-adapter",
      execution: "executed",
      notes: [],
      measurements: [],
    },
    capturedAt: "2026-12-06T20:00:00Z",
  };
}

test("resolveEquivalenceConfig validates inputs, pins GPU1 on CUDA, and rejects malformed configs", () => {
  const mlx = resolveEquivalenceConfig(mlxEnv(), { platform: "darwin", home: "/Users/runner" });
  assert.equal(mlx.backend, "mlx");
  assert.equal(mlx.adapterBackend, "mlx");
  assert.equal(mlx.routeId, DEFAULT_PROOF_ROUTE_ID);
  assert.equal(mlx.hubs[0], "/Users/runner/.cache/huggingface/hub");

  const cuda = resolveEquivalenceConfig(
    mlxEnv({
      TIER2_AB_BACKEND: "cuda",
      TIER2_AB_BASE_DIR: "D:\\w\\base",
      TIER2_AB_HEAD_DIR: "D:\\w\\head",
      TIER2_AB_WORK: "D:\\t\\work",
      TIER2_AB_HUBS: "E:\\huggingface\\hub",
      TIER2_AB_PHYSICAL_GPU: "1",
    }),
    { platform: "win32" },
  );
  assert.equal(cuda.adapterBackend, "candle");
  assert.equal(cuda.physicalGpu, "1");
  assert.deepEqual(cuda.hubs, ["E:\\huggingface\\hub"]);

  for (const bad of [
    { TIER2_AB_BACKEND: "cpu" },
    { TIER2_AB_SUITE: "tier2-ab" },
    { TIER2_AB_BASE_SHA: "main" },
    { TIER2_AB_HEAD_SHA: BASE },
    { TIER2_AB_INFERENCE_SHA: "not-a-sha" },
    { TIER2_AB_BASE_DIR: "relative/base" },
    { TIER2_AB_HEAD_DIR: "/w/base" },
    { TIER2_AB_WORK: "/w/base/nested" },
    { TIER2_AB_ROUTES: '["unknown:q4"]' },
    { TIER2_AB_ROUTES: '["z_image_turbo:q4","sdxl:q4"]' },
    { TIER2_AB_HUBS: "relative/hub" },
    { GITHUB_ACTIONS: "true", RUNNER_TEMP: "/other" },
  ]) {
    assert.throws(
      () => resolveEquivalenceConfig(mlxEnv(bad), { platform: "darwin", home: "/Users/runner" }),
      undefined,
      JSON.stringify(bad),
    );
  }

  assert.throws(
    () =>
      resolveEquivalenceConfig(
        mlxEnv({
          TIER2_AB_BACKEND: "cuda",
          TIER2_AB_BASE_DIR: "D:\\w\\base",
          TIER2_AB_HEAD_DIR: "D:\\w\\head",
          TIER2_AB_WORK: "D:\\t\\work",
          TIER2_AB_PHYSICAL_GPU: "0",
        }),
        { platform: "win32" },
      ),
    /physical GPU1/,
  );
});

test("buildAdapterChildEnv scrubs secrets and passes BOTH legacy and generic adapter env vars", () => {
  const route = PROOF_ROUTE_SPECS[DEFAULT_PROOF_ROUTE_ID];
  const host = {
    PATH: "/usr/bin",
    HOME: "/Users/runner",
    HF_TOKEN: "hf_secret",
    GITHUB_TOKEN: "ghs_secret",
    AWS_SECRET_ACCESS_KEY: "aws_secret",
    SCENEWORKS_STALE: "stale_value",
  };
  const mlxChild = buildAdapterChildEnv(host, {
    workflowBackend: "mlx",
    hub: "/Volumes/Models/huggingface/hub",
    route,
    repository: "SceneWorks/z-image-turbo-mlx",
    revision: "bb2bc9893b3c49ae96c813350775f791a2e8bc80",
    weightsRoot: "/Volumes/Models/huggingface/hub/models--SceneWorks--z-image-turbo-mlx/snapshots/bb2bc9893b3c49ae96c813350775f791a2e8bc80/q4",
    metallib: "/tmp/owned/mlx.metallib",
  });
  assert.equal(mlxChild.HF_TOKEN, undefined);
  assert.equal(mlxChild.GITHUB_TOKEN, undefined);
  assert.equal(mlxChild.AWS_SECRET_ACCESS_KEY, undefined);
  assert.equal(mlxChild.SCENEWORKS_STALE, undefined);
  assert.equal(mlxChild.HF_HUB_OFFLINE, "1");
  assert.equal(mlxChild.TRANSFORMERS_OFFLINE, "1");
  assert.equal(mlxChild.PMETAL_METALLIB_PATH, "/tmp/owned/mlx.metallib");
  assert.equal(mlxChild.SCENEWORKS_Z_IMAGE_REPOSITORY, "SceneWorks/z-image-turbo-mlx");
  assert.equal(mlxChild.SCENEWORKS_Z_IMAGE_REVISION, "bb2bc9893b3c49ae96c813350775f791a2e8bc80");
  assert.equal(mlxChild.SCENEWORKS_Z_IMAGE_ROOT, mlxChild.SCENEWORKS_ADAPTER_WEIGHTS_ROOT);
  assert.equal(mlxChild.SCENEWORKS_ADAPTER_REPOSITORY, "SceneWorks/z-image-turbo-mlx");
  assert.equal(mlxChild.SCENEWORKS_ADAPTER_REVISION, "bb2bc9893b3c49ae96c813350775f791a2e8bc80");

  const cudaChild = buildAdapterChildEnv(host, {
    workflowBackend: "cuda",
    physicalGpu: "1",
    hub: "E:\\huggingface\\hub",
    route,
    repository: "SceneWorks/z-image-turbo-mlx",
    revision: "bb2bc9893b3c49ae96c813350775f791a2e8bc80",
    weightsRoot: "E:\\huggingface\\hub\\models--SceneWorks--z-image-turbo-mlx\\snapshots\\bb2bc9893b3c49ae96c813350775f791a2e8bc80\\q4",
  });
  assert.equal(cudaChild.CUDA_DEVICE_ORDER, "PCI_BUS_ID");
  assert.equal(cudaChild.CUDA_VISIBLE_DEVICES, "1");
  assert.equal(cudaChild.NVIDIA_VISIBLE_DEVICES, "1");
  assert.equal(cudaChild.SCENEWORKS_GPU_ID, "1");
  assert.equal(cudaChild.SCENEWORKS_Z_IMAGE_ROOT, cudaChild.SCENEWORKS_ADAPTER_WEIGHTS_ROOT);
});

test("compareProbeResponses verifies hardware parity and typed head registeredRoutes", () => {
  const hw = sampleHardware("mlx");
  const ok = compareProbeResponses({
    workflowBackend: "mlx",
    provider: "z_image_turbo",
    baseProbe: { hardware: hw },
    headProbe: {
      hardware: hw,
      registeredRoutes: [
        { routeId: "z_image_turbo", backend: "mlx", modality: "image", capturable: true },
      ],
    },
  });
  assert.equal(ok.passed, true, ok.failures.join("; "));
  assert.equal(ok.registeredRouteCount, 1);

  assert.equal(
    compareProbeResponses({
      workflowBackend: "mlx",
      provider: "z_image_turbo",
      baseProbe: { hardware: hw },
      headProbe: {
        hardware: { ...hw, memoryBytes: hw.memoryBytes - 1 },
        registeredRoutes: [{ routeId: "z_image_turbo", backend: "mlx", capturable: true }],
      },
    }).passed,
    false,
  );
  assert.equal(
    compareProbeResponses({
      workflowBackend: "mlx",
      provider: "z_image_turbo",
      baseProbe: { hardware: hw },
      headProbe: { hardware: hw, registeredRoutes: [] },
    }).passed,
    false,
  );
  assert.equal(
    compareProbeResponses({
      workflowBackend: "cuda",
      provider: "z_image_turbo",
      baseProbe: { hardware: sampleHardware("cuda") },
      headProbe: {
        hardware: { ...sampleHardware("cuda"), deviceId: "1" },
        registeredRoutes: [{ routeId: "z_image_turbo", backend: "candle", capturable: true }],
      },
    }).passed,
    false,
  );
});

test("compareRunFragments validates contracts, admission scenarios, quality, and DEC-7 memory tolerances", async () => {
  const planFile = JSON.parse(await readFile(path.join(ROOT, ANCHOR_PLAN_PATH), "utf8"));

  // MLX: baseline `complete` vs candidate `runtime_complete` -> PASS
  const mlxCfg = resolveEquivalenceConfig(mlxEnv(), { platform: "darwin", home: "/Users/runner" });
  const mlxPlanned = planAnchor(planFile, "z_image_turbo:q4:mlx");
  const mlxHw = sampleHardware("mlx");
  const mlxArtifact = {
    repository: "SceneWorks/z-image-turbo-mlx",
    resolvedRevision: "bb2bc9893b3c49ae96c813350775f791a2e8bc80",
    variant: "q4",
    hubRoot: "/Volumes/Models/huggingface/hub",
    hubSnapshotPath: "/Volumes/Models/huggingface/hub/models--SceneWorks--z-image-turbo-mlx/snapshots/bb2bc9893b3c49ae96c813350775f791a2e8bc80",
    weightsRoot: "/Volumes/Models/huggingface/hub/models--SceneWorks--z-image-turbo-mlx/snapshots/bb2bc9893b3c49ae96c813350775f791a2e8bc80/q4",
  };
  const mlxContract = buildComparisonContract({
    cfg: mlxCfg,
    planned: mlxPlanned,
    artifact: mlxArtifact,
    inferencePin: PIN,
    baseBinarySha256: "a".repeat(64),
    headBinarySha256: "b".repeat(64),
  });
  const mlxBase = sampleFragment({ status: "complete", workflowBackend: "mlx", planned: mlxPlanned });
  const mlxHead = sampleFragment({
    status: "runtime_complete",
    workflowBackend: "mlx",
    planned: mlxPlanned,
    activeBytes: 6 * GIB + 128 * MIB,
    allocatorBytes: 7 * GIB + 512 * MIB,
    predictedOverallBytes: 8 * GIB + 256 * MIB,
  });
  const mlxOk = compareRunFragments({
    contract: mlxContract,
    planned: mlxPlanned,
    hardware: mlxHw,
    baseFragment: mlxBase,
    headFragment: mlxHead,
  });
  assert.equal(mlxOk.passed, true, mlxOk.failures.join("; "));
  assert.equal(mlxOk.statusTransition, "complete -> runtime_complete");
  assert.equal(mlxOk.baseValidation.passed, true);
  assert.equal(mlxOk.headValidation.passed, true);

  // CUDA: baseline `gated` vs candidate `runtime_complete` -> PASS
  const cudaCfg = resolveEquivalenceConfig(
    mlxEnv({
      TIER2_AB_BACKEND: "cuda",
      TIER2_AB_BASE_DIR: "D:\\w\\base",
      TIER2_AB_HEAD_DIR: "D:\\w\\head",
      TIER2_AB_WORK: "D:\\t\\work",
      TIER2_AB_HUBS: "E:\\huggingface\\hub",
    }),
    { platform: "win32" },
  );
  const cudaPlanned = planAnchor(planFile, "z_image_turbo:q4:candle");
  const cudaHw = sampleHardware("cuda");
  const cudaContract = buildComparisonContract({
    cfg: cudaCfg,
    planned: cudaPlanned,
    artifact: mlxArtifact,
    inferencePin: PIN,
  });
  const cudaOk = compareRunFragments({
    contract: cudaContract,
    planned: cudaPlanned,
    hardware: cudaHw,
    baseFragment: sampleFragment({ status: "gated", workflowBackend: "cuda", planned: cudaPlanned }),
    headFragment: sampleFragment({ status: "runtime_complete", workflowBackend: "cuda", planned: cudaPlanned }),
  });
  assert.equal(cudaOk.passed, true, cudaOk.failures.join("; "));
  assert.equal(cudaOk.statusTransition, "gated -> runtime_complete");

  // Failure cases: status mismatch, rung mismatch, quality fail, memory regression, scenario fail
  const mutations = [
    ["head status gated", (h) => { h.status = "gated"; }],
    ["strategy rung mismatch", (h) => { h.strategy.rung = "staged_residency"; h.strategy.engagedRungs = ["resident", "staged_residency"]; }],
    ["loadShape mismatch", (h) => { h.loadShape = "deferred_materialization"; }],
    ["quality failed", (h) => { h.quality.result = "failed"; }],
    ["negativeMutation non-null", (h) => { h.negativeMutation = { measured: true }; }],
    ["admission scenario failed", (h) => { h.scenarios.find((s) => s.name === "stale_evidence").result = "failed"; }],
    ["activeBytes exceeds DEC-7 tolerance", (h) => {
      h.observedMemory.overall.activeBytes = 8 * GIB;
      h.observedMemory.overall.allocatorBytes = 9 * GIB;
    }],
  ];
  for (const [label, mutate] of mutations) {
    const mutatedHead = structuredClone(mlxHead);
    mutate(mutatedHead);
    const result = compareRunFragments({
      contract: mlxContract,
      planned: mlxPlanned,
      hardware: mlxHw,
      baseFragment: mlxBase,
      headFragment: mutatedHead,
    });
    assert.equal(result.passed, false, `expected failure for: ${label}`);
  }
});

test("compareRefusalResults passes when both sides refuse cleanly and fails if either accepts", () => {
  const ok = compareRefusalResults([
    {
      name: "unsupported_provider",
      description: "refuse unknown provider",
      base: { exitCode: 1, stderr: "MLX memory adapter does not implement provider", stdout: "", durationSeconds: 0.05 },
      head: { exitCode: 1, stderr: "mlx registered-route adapter has no registered route", stdout: "", durationSeconds: 0.05 },
    },
  ]);
  assert.equal(ok.passed, true);

  const badHeadZero = compareRefusalResults([
    {
      name: "unsupported_provider",
      description: "refuse unknown provider",
      base: { exitCode: 1, stderr: "refused", stdout: "", durationSeconds: 0.05 },
      head: { exitCode: 0, stderr: "", stdout: '{"status":"runtime_complete"}', durationSeconds: 0.05 },
    },
  ]);
  assert.equal(badHeadZero.passed, false);
  assert.match(badHeadZero.failures[0], /head did not refuse cleanly/);
});

test("resolveProofPlan and stageProofModel bind real checked-in catalog, plan, and pattern evidence", async () => {
  for (const [workflowBackend, platform, hubs] of [
    ["mlx", "darwin", ["/nonexistent-hub"]],
    ["cuda", "win32", ["E:\\nonexistent-hub"]],
  ]) {
    const cfg = {
      ...resolveEquivalenceConfig(
        mlxEnv({
          TIER2_AB_BACKEND: workflowBackend,
          TIER2_AB_BASE_DIR: workflowBackend === "mlx" ? "/tmp/base-dir" : "D:\\tmp\\base-dir",
          TIER2_AB_HEAD_DIR: workflowBackend === "mlx" ? "/tmp/head-dir" : "D:\\tmp\\head-dir",
          TIER2_AB_WORK: workflowBackend === "mlx" ? "/tmp/t2ab-equiv-test" : "D:\\tmp\\t2ab-equiv-test",
          TIER2_AB_HUBS: JSON.stringify(hubs),
        }),
        { platform, home: "/Users/runner" },
      ),
      baseDir: ROOT,
      headDir: ROOT,
    };
    const missingFs = {
      stat: async () => { throw Object.assign(new Error("ENOENT"), { code: "ENOENT" }); },
      lstat: async () => { throw Object.assign(new Error("ENOENT"), { code: "ENOENT" }); },
      readdir: async () => [],
    };
    const plan = await resolveProofPlan(cfg, { platform, fs: missingFs });
    assert.equal(plan.anchorKey, `z_image_turbo:q4:${workflowBackend === "mlx" ? "mlx" : "candle"}`);
    assert.equal(plan.artifact.repository, "SceneWorks/z-image-turbo-mlx");
    assert.equal(plan.artifact.resolvedRevision, "bb2bc9893b3c49ae96c813350775f791a2e8bc80");
    assert.equal(plan.weightsPresent, false);
    assert.equal(plan.expectedFiles.length, 12);

    const calls = [];
    const staged = await stageProofModel(
      { HF_TOKEN: "hf_must_be_scrubbed" },
      cfg,
      plan,
      {
        fs: missingFs,
        runDownload: async (args, dlEnv) => {
          assert.equal(dlEnv.HF_TOKEN, undefined);
          assert.equal(dlEnv.HF_HUB_OFFLINE, "0");
          assert.equal(dlEnv.HF_HUB_DISABLE_IMPLICIT_TOKEN, "1");
          calls.push(args);
        },
      },
    );
    assert.equal(staged.staged, true);
    assert.equal(calls.length, 1);
    assert.equal(calls[0][0], "download");
    assert.equal(calls[0][1], "SceneWorks/z-image-turbo-mlx");
    assert.equal(calls[0].at(-3), "bb2bc9893b3c49ae96c813350775f791a2e8bc80");
    assert.equal(calls[0].at(-1), hubs[0]);

    // Refuse overwriting an existing dangling symlink.
    await assert.rejects(
      stageProofModel({}, cfg, plan, {
        fs: { ...missingFs, lstat: async () => ({ isSymbolicLink: () => true }) },
        runDownload: async () => assert.fail("must not download over dangling symlink"),
      }),
      /refusing to overwrite/,
    );
  }
});

test("end-to-end mocked paired proof writes frozen contract before render, verifies probe/run/refusal, and passes", async (t) => {
  if (process.platform === "win32") return; // POSIX shell stub test
  const dir = await mkdtemp(path.join(os.tmpdir(), "sw-7071-equiv-e2e-"));
  t.after(() => rm(dir, { recursive: true, force: true }));

  // Create two tiny clean git repos with matching Cargo.lock, catalog, plan, and pattern evidence.
  const initRepo = async (name) => {
    const repo = path.join(dir, name);
    await mkdir(path.join(repo, "config", "manifests"), { recursive: true });
    for (const rel of [
      "Cargo.lock",
      "config/manifests/builtin.models.jsonc",
      "config/memory-calibration-plan.json",
      "config/download-pattern-evidence.json",
    ]) {
      await writeFile(path.join(repo, rel), await readFile(path.join(ROOT, rel), "utf8"), "utf8");
    }
    const git = (...args) => {
      const r = spawnSync("git", ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", ...args], {
        cwd: repo,
        encoding: "utf8",
      });
      assert.equal(r.status, 0, r.stderr);
      return r.stdout.trim();
    };
    git("init", "-q");
    git("add", ".");
    git("commit", "-qm", `init ${name}`);
    return { repo, sha: git("rev-parse", "HEAD") };
  };
  const baseSide = await initRepo("base");
  const headSide = await initRepo("head");

  // Populate a tiny synthetic hub snapshot matching the 11 q4/* files in download-pattern-evidence.json.
  const hub = path.join(dir, "hub");
  const snap = snapshotDir(hub, "SceneWorks/z-image-turbo-mlx", "bb2bc9893b3c49ae96c813350775f791a2e8bc80");
  const evidenceJson = JSON.parse(await readFile(path.join(ROOT, "config/download-pattern-evidence.json"), "utf8"));
  const q4Files = evidenceJson.repos
    .find((r) => r.key === "SceneWorks/z-image-turbo-mlx@bb2bc9893b3c49ae96c813350775f791a2e8bc80")
    .files.filter((f) => f.startsWith("q4/"));
  for (const rel of q4Files) {
    const file = path.join(snap, rel);
    await mkdir(path.dirname(file), { recursive: true });
    await writeFile(file, "stub-weight-bytes", "utf8");
  }

  const work = path.join(dir, "work");
  const scratch = path.join(work, "scratch");
  await mkdir(path.join(scratch, "bin", "base"), { recursive: true });
  await mkdir(path.join(scratch, "bin", "head"), { recursive: true });

  const planFile = JSON.parse(await readFile(path.join(ROOT, ANCHOR_PLAN_PATH), "utf8"));
  const planned = planAnchor(planFile, "z_image_turbo:q4:mlx");
  const contractFile = path.join(work, "evidence", "comparison-contract.json");
  const writeStub = async (side, status, activeBytes) => {
    const binPath = path.join(scratch, "bin", side, "memory-mlx-adapter");
    const frag = sampleFragment({
      status,
      workflowBackend: "mlx",
      planned,
      activeBytes,
      allocatorBytes: activeBytes + GIB,
      predictedOverallBytes: activeBytes + 2 * GIB,
    });
    const script = `#!/usr/bin/env node
const fs = require("node:fs");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
if (input.action === "probe") {
  const hw = ${JSON.stringify(sampleHardware("mlx"))};
  const out = ${side === "head" ? `{ hardware: hw, registeredRoutes: [{ routeId: "z_image_turbo", backend: "mlx", modality: "image", capturable: true }] }` : `{ hardware: hw }`};
  process.stdout.write(JSON.stringify(out));
  process.exit(0);
}
if (input.planned?.target?.provider === "unsupported_sw7071_provider" || input.planned?.target?.tier === "unsupported_tier_sw7071") {
  process.stderr.write("${side} refused unsupported target\\n");
  process.exit(1);
}
// Prove comparison-contract.json was ALREADY frozen on disk BEFORE the first render!
if (!fs.existsSync(${JSON.stringify(contractFile)})) {
  process.stderr.write("comparison-contract.json missing before render!\\n");
  process.exit(2);
}
// Verify BOTH legacy and canonical env vars are set identically.
if (!process.env.SCENEWORKS_Z_IMAGE_ROOT || process.env.SCENEWORKS_Z_IMAGE_ROOT !== process.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT) {
  process.stderr.write("missing legacy or generic weights root env var\\n");
  process.exit(3);
}
process.stdout.write(${JSON.stringify(JSON.stringify(frag))});
`;
    await writeFile(binPath, script, "utf8");
    await chmod(binPath, 0o755);
    return { binary: binPath, binarySha256: await fileSha256(binPath), metallib: null, buildSeconds: 0.1 };
  };

  const built = {
    base: await writeStub("base", "complete", 6 * GIB),
    head: await writeStub("head", "runtime_complete", 6 * GIB + 64 * MIB),
  };
  await writeFile(
    path.join(scratch, "adapter-build.json"),
    JSON.stringify({
      schemaVersion: 1,
      suite: MEMORY_ADAPTER_EQUIVALENCE_SUITE,
      baseSha: baseSide.sha,
      headSha: headSide.sha,
      inferencePin: PIN,
      backend: "mlx",
      built,
    }),
    "utf8",
  );

  const runEnv = {
    ...process.env,
    TIER2_AB_BACKEND: "mlx",
    TIER2_AB_SUITE: MEMORY_ADAPTER_EQUIVALENCE_SUITE,
    TIER2_AB_BASE_SHA: baseSide.sha,
    TIER2_AB_HEAD_SHA: headSide.sha,
    TIER2_AB_INFERENCE_SHA: PIN,
    TIER2_AB_BASE_DIR: baseSide.repo,
    TIER2_AB_HEAD_DIR: headSide.repo,
    TIER2_AB_WORK: work,
    TIER2_AB_HUBS: hub,
  };
  delete runEnv.GITHUB_ACTIONS;

  const code = await main(["--run"], runEnv);
  const receipt = JSON.parse(await readFile(path.join(work, "evidence", "equivalence-proof-receipt.json"), "utf8"));
  assert.equal(code, 0, JSON.stringify({ fatal: receipt.fatal, failures: receipt.failures }));
  const contract = JSON.parse(await readFile(contractFile, "utf8"));
  const summary = await readFile(path.join(work, "evidence", "equivalence-proof-summary.md"), "utf8");
  assert.equal(receipt.status, "passed");
  assert.equal(receipt.probe.passed, true);
  assert.equal(receipt.comparison.passed, true);
  assert.equal(receipt.refusals.passed, true);
  assert.equal(receipt.hubMutation.changed, false);
  assert.equal(contract.inferencePin, PIN);
  assert.match(contract.frozenRequestSha256, /^[0-9a-f]{64}$/);
  assert.match(summary, /Memory Adapter Equivalence Proof \(mlx \/ mlx\) — PASSED/);
  assert.equal(renderEquivalenceSummary(receipt), summary);

  // Also prove a regression on head exits 1 with clear diagnostics.
  built.head = await writeStub("head", "runtime_complete", 9 * GIB);
  await writeFile(
    path.join(scratch, "adapter-build.json"),
    JSON.stringify({
      schemaVersion: 1,
      suite: MEMORY_ADAPTER_EQUIVALENCE_SUITE,
      baseSha: baseSide.sha,
      headSha: headSide.sha,
      inferencePin: PIN,
      backend: "mlx",
      built,
    }),
    "utf8",
  );
  const failCode = await main(["--run"], runEnv);
  assert.equal(failCode, 1);
  const failReceipt = JSON.parse(await readFile(path.join(work, "evidence", "equivalence-proof-receipt.json"), "utf8"));
  assert.equal(failReceipt.status, "failed");
  assert.ok(failReceipt.failures.some((msg) => /observedMemory\.overall\.activeBytes/.test(msg)));
});

test("adapterBuildArgs builds ONLY the adapter binary (never sceneworks-rust-api) and tier2-ab.yml wires SW-7071 safely", async () => {
  assert.deepEqual(adapterBuildArgs("mlx"), [
    "build", "--release", "--locked", "-p", "sceneworks-memory-adapter", "--features", "mlx", "--bin", "memory-mlx-adapter", "--message-format=json-render-diagnostics",
  ]);
  assert.deepEqual(adapterBuildArgs("cuda"), [
    "build", "--release", "--locked", "-p", "sceneworks-memory-adapter", "--features", "candle", "--bin", "memory-candle-adapter", "--message-format=json-render-diagnostics",
  ]);

  const dispatchMlx = dispatchOptions(
    {
      profile: "tier2-ab",
      ref: HEAD,
      backend: "mlx",
      inference_sha: PIN,
      download_missing: true,
      moss_options_json: JSON.stringify({
        suite: MEMORY_ADAPTER_EQUIVALENCE_SUITE,
        base_sha: BASE,
        head_sha: HEAD,
        preflight_only: false,
      }),
    },
    HEAD,
  );
  assert.deepEqual(dispatchMlx, {
    suite: MEMORY_ADAPTER_EQUIVALENCE_SUITE,
    cuda_physical_index: "1",
    base_sha: BASE,
    head_sha: HEAD,
    backend: "mlx",
    routes: "",
    hubs: "",
    preflight_only: false,
    inference_sha: PIN,
  });

  const workflow = await readFile(path.join(ROOT, ".github", "workflows", "tier2-ab.yml"), "utf8");
  assert.match(workflow, /memory-adapter-equivalence-mlx:/);
  assert.match(workflow, /runs-on: \[self-hosted, macOS, ARM64, real-weights, cv-validation\]/);
  assert.match(workflow, /memory-adapter-equivalence-cuda:/);
  assert.match(workflow, /windows_cuda_execution\.py --actor tier2-ab-cuda --min-free-mib 24576 --budget-minutes 90 --cuda-ordinals 0 --require-physical-index \$env:TIER2_AB_PHYSICAL_GPU -- node scripts\/prove-memory-adapter-equivalence\.mjs --run/);
  assert.match(workflow, /prove-memory-adapter-equivalence\.mjs --stage-model/);
  assert.match(workflow, /prove-memory-adapter-equivalence\.mjs --preflight-only/);
  assert.match(workflow, /prove-memory-adapter-equivalence\.mjs --build-only/);
  assert.match(workflow, /prove-memory-adapter-equivalence\.mjs --run/);
  assert.match(workflow, /prove-memory-adapter-equivalence\.mjs --cleanup/);
  assert.doesNotMatch(workflow, /secrets[.:]|HF_TOKEN:/);
});

test("compareMemoryMetric computes exact byte/percentage deltas and catches non-positive inputs", () => {
  const ok = compareMemoryMetric("active", 10 * GIB, 10 * GIB + 400 * MIB, {
    maxRelativeDeltaPct: 5,
    maxAbsoluteDeltaBytes: 512 * MIB,
  });
  assert.equal(ok.passed, true);
  assert.equal(ok.deltaBytes, 400 * MIB);

  const fail = compareMemoryMetric("active", 10 * GIB, 11 * GIB, {
    maxRelativeDeltaPct: 5,
    maxAbsoluteDeltaBytes: 512 * MIB,
  });
  assert.equal(fail.passed, false);
  assert.match(fail.reason, /exceeded allowed/);

  const zero = compareMemoryMetric("active", 0, 100, {
    maxRelativeDeltaPct: 5,
    maxAbsoluteDeltaBytes: 512 * MIB,
  });
  assert.equal(zero.passed, false);
});
