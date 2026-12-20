#!/usr/bin/env node
// SW-7071 (feature SW-F355, REQUIREMENTS DEC-18 & DEC-7):
// Bounded old-vs-new paired equivalence proof harness for `memory-mlx-adapter` and
// `memory-candle-adapter`.
//
// Reached ONLY via manual `workflow_dispatch` (`memory-catalog-campaign.yml` with
// `profile=tier2-ab` and `moss_options_json` carrying `"suite":"memory-adapter-equivalence"`),
// which invokes `tier2-ab.yml`. Ordinary CI never builds or executes real models; it runs only
// pure weights-free metadata/unit tests (`scripts/prove-memory-adapter-equivalence.test.mjs` and
// `scripts/tier2-ab.test.mjs`).
//
// Modes (env-configured so bash, cmd, and PowerShell share one interface):
//   --preflight-only  Validate inputs, clean checkouts, identical inference pins, tools, disk
//                     headroom, manifest/plan contracts, and hub snapshot presence without
//                     building or loading any model.
//   --stage-model     Opt-in staging of only the selected public manifest-pinned proof snapshot
//                     into the first hub root (explicit revision and verified file list).
//   --build-only      Build ONLY `memory-mlx-adapter` (macOS + bind-metallib) or
//                     `memory-candle-adapter` (Windows CUDA) for base then head in one shared
//                     attempt-owned `CARGO_TARGET_DIR` (reusing shared inference dependencies).
//   --run             Freeze `comparison-contract.json` BEFORE the first render, execute `probe`,
//                     `run` (identical frozen stdin JSON), and metadata-only refusal probes on
//                     both base and head, validate against `memory-calibration-harness.mjs`, and
//                     write `equivalence-proof-receipt.json` + `equivalence-proof-summary.md`.
//   --cleanup         Safely remove attempt-owned scratch and checkouts (never touching hubs).

import assert from "node:assert/strict";
import { execFile as execFileCallback, spawn } from "node:child_process";
import { copyFile, lstat, mkdir, open, readFile, readdir, stat, statfs, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

import { bindMetallib } from "./ci/memory-catalog/bind-metallib.mjs";
import { cargoBuildEnv, cargoTargetDir } from "./lib/cargo-target-dir.mjs";
import { fileSha256, sha256 } from "./lib/file-sha256.mjs";
import {
  HARNESS_VERSION,
  canonicalJson,
  logicalCaseId,
  planProofAnchor,
  projectPhaseMetricsToSchemaV5,
  recordId,
  validateRecord,
} from "./memory-calibration-harness.mjs";
import { lockedInferenceRevision } from "./select-windows-cargo-cache.mjs";
import {
  BACKENDS,
  CUDA_PHYSICAL_GPU,
  MEMORY_ADAPTER_EQUIVALENCE_ROUTE_IDS,
  MEMORY_ADAPTER_EQUIVALENCE_SUITE,
  SHA,
  absoluteFor,
  defaultHubs,
  diffObjects,
  expandSelector,
  hubFingerprint,
  nvidiaSmiPath,
  pmetalSource,
  readCatalog,
  readPatternEvidence,
  removeScratch,
  routeDownloadRows,
  routePresence,
  scrubSecrets,
  selectorProblems,
  sharedTargetWorkspaceCleanArgs,
  snapshotDir,
  validateAcceptancePlatform,
  workspaceMemberPackageNames,
} from "./tier2-ab.mjs";

const execFile = promisify(execFileCallback);
const fact = (value, message) => assert.ok(value, message);
const MIB = 1024 ** 2;
const GIB = 1024 ** 3;

export const PROOF_STORY = "SW-7071";
export const PROOF_DECISION = "DEC-18";
export const PROOF_SCHEMA_VERSION = 1;
export const DEFAULT_PROOF_ROUTE_ID = MEMORY_ADAPTER_EQUIVALENCE_ROUTE_IDS[0];

// SW-7071 compares the same frozen Z-Image Turbo request on both adapters.
// This is an explicit implementation-equivalence proof. Its geometry and
// composition must survive changes to the canonical base-model calibration schedule.
const PROOF_ANCHOR_PLAN = {
  schemaVersion: 1,
  anchors: {
    "z_image_turbo:q4:candle": {
      provider: "z_image_turbo", mode: "text_to_image", overlay: "none",
      geometry: { width: 1024, height: 1024, batch: 1, frames: 1 },
      evidenceScope: "authoritative", loadShape: "deferred_materialization",
      calibrationFingerprint: "z-image-cuda-staged-tiled-decode-bounded-attention-device-format-blocks-v2",
      fixture: "fresh-five-rung-z-image-turbo-q4-1024-seed16402-step2",
      strategy: { rung: "staged_residency", engagedRungs: ["resident", "staged_residency"] },
    },
    "z_image_turbo:q4:mlx": {
      provider: "z_image_turbo", mode: "text_to_image", overlay: "none",
      geometry: { width: 768, height: 768, batch: 1, frames: 1 },
      evidenceScope: "authoritative", loadShape: "eager_materialization",
      calibrationFingerprint: "z-image-mlx-independent-materialization-v4",
      fixture: "fresh-five-rung-z-image-q4-768-seed16402-step2",
      strategy: { rung: "resident", engagedRungs: ["resident"] },
    },
  },
};

export function proofPlanAnchor(anchorKey) {
  return planProofAnchor(PROOF_ANCHOR_PLAN, anchorKey);
}

export const CUDA_VRAM_SETTLE_SAMPLES = 5;
export const CUDA_VRAM_SETTLE_INTERVAL_MS = 200;
export const CUDA_VRAM_SETTLE_MAX_SPREAD_MIB = 64;
export const CUDA_VRAM_SETTLE_MAX_DRIFT_MIB = 64;
export const CUDA_VRAM_SETTLE_TIMEOUT_MS = 60_000;
const CUDA_VRAM_SETTLE_RETRY_MS = 500;
const NVIDIA_SMI_QUERY_TIMEOUT_MS = 10_000;

// Manifest-pinned, public, zero-co-requisite image route supported by both the pre-SW-7068
// baseline adapter (`1c6a48fb28`) and the SW-7068/SW-7069 registered-route generic adapter on
// BOTH macOS MLX and Windows CUDA with identical weights-free/production calibration fingerprints.
export const PROOF_ROUTE_SPECS = Object.freeze({
  "z_image_turbo:q4": Object.freeze({
    id: "z_image_turbo:q4",
    modelId: "z_image_turbo",
    provider: "z_image_turbo",
    tier: "q4",
    mode: "text_to_image",
    overlay: "none",
    seed: 16402,
    steps: 2,
    tieredSnapshot: true,
    legacyEnvPrefix: "SCENEWORKS_Z_IMAGE",
    statedDurationMinutes: Object.freeze({ mlx: 25, cuda: 30 }),
    perArmTimeoutMinutes: Object.freeze({ mlx: 15, cuda: 20 }),
    expectedStatusContract: Object.freeze({
      mlx: Object.freeze({
        baseAllowedStatuses: Object.freeze(["runtime_complete", "complete"]),
        baseExpectedStatus: "complete",
        headExpectedStatus: "runtime_complete",
        headMustPassValidateRuntimeComplete: true,
        baseMustPassValidateRecord: true,
        rationale:
          "Pre-SW-7068 MLX z_image_turbo emits `complete` (including full lifecycle probes) while "
          + "SW-7068 generic runner emits `runtime_complete` (parity-only lifecycle without fault "
          + "injection). Both pass memory-calibration-harness.mjs#validateRecord and must match on "
          + "strategy, loadShape, artifact, loadability, quality, all 4 admission scenarios, and "
          + "bounded peak memory.",
      }),
      cuda: Object.freeze({
        baseAllowedStatuses: Object.freeze(["runtime_complete", "gated"]),
        baseExpectedStatus: "gated",
        headExpectedStatus: "runtime_complete",
        headMustPassValidateRuntimeComplete: true,
        baseMustPassValidateRecord: true,
        rationale:
          "Pre-SW-7068 Candle five-rung routes intentionally emit `gated` (skipping warm-repeat "
          + "quality and admission probes) while SW-7068 generic runner upgrades them to "
          + "`runtime_complete` with full quality and admission probes. Both pass "
          + "memory-calibration-harness.mjs#validateRecord and must match on strategy, loadShape, "
          + "artifact, loadability, and bounded observed peak memory.",
      }),
    }),
  }),
});

export const ADMISSION_SCENARIOS = Object.freeze([
  "loadability",
  "exact_fit",
  "unknown_budget",
  "stale_evidence",
]);

export function adapterBackendFor(workflowBackend) {
  fact(BACKENDS.includes(workflowBackend), `backend must be one of ${BACKENDS.join("|")}`);
  return workflowBackend === "mlx" ? "mlx" : "candle";
}

export function toleranceProvenanceFor(workflowBackend) {
  fact(BACKENDS.includes(workflowBackend), `backend must be one of ${BACKENDS.join("|")}`);
  const isMlx = workflowBackend === "mlx";
  return {
    reference: "REQUIREMENTS DEC-7 & DEC-18 (SW-F355)",
    activePeak: {
      metric: "observedMemory.overall.activeBytes",
      maxRelativeDeltaPct: 5.0,
      maxAbsoluteDeltaBytes: 512 * MIB,
      rule: "abs(head - base) <= max(base * maxRelativeDeltaPct / 100, maxAbsoluteDeltaBytes)",
      rationale:
        "Identical inference pin, weights, geometry, seed, steps, loadShape, and strategy on the "
        + "same physical device; 5% / 512 MiB accommodates allocator page-rounding jitter while "
        + "catching any residency regression (e.g. accidental dense cast, missing offload, or "
        + "dropped cache release).",
    },
    allocatorAndPredictedPeak: {
      metrics: ["observedMemory.overall.allocatorBytes", "predictedPeakBytes.overall"],
      maxRelativeDeltaPct: isMlx ? 20.0 : 5.0,
      maxAbsoluteDeltaBytes: isMlx ? Math.round(1.5 * GIB) : 512 * MIB,
      rule: "abs(head - base) <= max(base * maxRelativeDeltaPct / 100, maxAbsoluteDeltaBytes)",
      rationale: isMlx
        ? "On MLX, allocatorBytes = activeBytes + Metal cache pool (reclaimableBytes). Baseline "
          + "1c6a48fb28 warms and clears cache before opening its measurement window while the "
          + "generic runner measures the cold first pass directly, so Metal cache pool retention "
          + "can differ even when live activeBytes is identical. Active peak stays strict at 5% / 512 MiB."
        : "On Candle CUDA, allocatorBytes equals activeBytes (reclaimableBytes = 0), so the same "
          + "strict 5% / 512 MiB tolerance applies.",
    },
  };
}

export function allocatorPolicyFor(workflowBackend, strategy, loadShape) {
  if (workflowBackend === "mlx") {
    return `mlx:${strategy.rung}/${loadShape}/standard-metal-allocator-cache`;
  }
  return `candle:${strategy.rung}/${loadShape}/sequential-offload-certifying-vram-probe`;
}

function pathsFor(platform) {
  return platform === "win32" ? path.win32 : path.posix;
}

function parseRouteSelection(value) {
  const text = (value ?? "").trim();
  if (!text || text === "default") return [DEFAULT_PROOF_ROUTE_ID];
  let list;
  if (text.startsWith("[")) {
    const parsed = JSON.parse(text);
    fact(
      Array.isArray(parsed) && parsed.every((item) => typeof item === "string" && item.trim()),
      "TIER2_AB_ROUTES must be a JSON array of non-empty strings",
    );
    list = parsed.map((item) => item.trim());
  } else {
    list = text.split(/[,\s]+/).map((item) => item.trim()).filter(Boolean);
  }
  fact(
    list.length === 1 && Object.hasOwn(PROOF_ROUTE_SPECS, list[0]),
    `memory-adapter-equivalence requires exactly one supported route (${Object.keys(PROOF_ROUTE_SPECS).join(", ")})`,
  );
  return list;
}

function parseHubSelection(value) {
  const text = (value ?? "").trim();
  if (!text || text === "default") return null;
  if (text.startsWith("[")) {
    const parsed = JSON.parse(text);
    fact(
      Array.isArray(parsed) && parsed.every((item) => typeof item === "string" && item.trim()),
      "TIER2_AB_HUBS must be a JSON array of non-empty strings",
    );
    return parsed.map((item) => item.trim());
  }
  return text.split(/[;\r\n]+/).map((item) => item.trim()).filter(Boolean);
}

export function resolveEquivalenceConfig(env, { platform = process.platform } = {}) {
  const paths = pathsFor(platform);
  const backend = env.TIER2_AB_BACKEND;
  fact(BACKENDS.includes(backend), `TIER2_AB_BACKEND must be one of ${BACKENDS.join("|")}`);
  const suite = env.TIER2_AB_SUITE || MEMORY_ADAPTER_EQUIVALENCE_SUITE;
  fact(
    suite === MEMORY_ADAPTER_EQUIVALENCE_SUITE,
    `TIER2_AB_SUITE must be ${MEMORY_ADAPTER_EQUIVALENCE_SUITE}, got ${suite}`,
  );
  const baseSha = env.TIER2_AB_BASE_SHA ?? "";
  const headSha = env.TIER2_AB_HEAD_SHA ?? "";
  fact(
    SHA.test(baseSha) && SHA.test(headSha),
    "TIER2_AB_BASE_SHA and TIER2_AB_HEAD_SHA must be exact 40-hex lowercase commit SHAs",
  );
  fact(baseSha !== headSha, "base and head SHAs must differ");
  const inferenceSha = (env.TIER2_AB_INFERENCE_SHA ?? "").trim();
  fact(inferenceSha === "" || SHA.test(inferenceSha), "TIER2_AB_INFERENCE_SHA must be empty or 40-hex");
  const absolute = (key) => {
    const value = env[key] ?? "";
    fact(absoluteFor(platform, value), `${key} must be an absolute path`);
    return paths.resolve(value);
  };
  const baseDir = absolute("TIER2_AB_BASE_DIR");
  const headDir = absolute("TIER2_AB_HEAD_DIR");
  const work = absolute("TIER2_AB_WORK");
  fact(baseDir !== headDir, "base and head checkouts must be separate directories");
  for (const dir of [baseDir, headDir]) {
    const rel = paths.relative(dir, work);
    fact(rel.startsWith("..") || paths.isAbsolute(rel), "work directory must be outside both checkouts");
  }
  if (env.GITHUB_ACTIONS === "true") {
    fact(env.RUNNER_TEMP && paths.isAbsolute(env.RUNNER_TEMP), "RUNNER_TEMP required in Actions");
    const rel = paths.relative(paths.resolve(env.RUNNER_TEMP), work);
    fact(rel && !rel.startsWith("..") && !paths.isAbsolute(rel), "TIER2_AB_WORK must be under RUNNER_TEMP in Actions");
  }
  const physicalGpu = env.TIER2_AB_PHYSICAL_GPU ?? CUDA_PHYSICAL_GPU;
  if (backend === "cuda") {
    fact(physicalGpu === CUDA_PHYSICAL_GPU, "memory-adapter-equivalence CUDA proof is pinned to physical GPU1");
  }
  const [routeId] = parseRouteSelection(env.TIER2_AB_ROUTES);
  const route = PROOF_ROUTE_SPECS[routeId];
  const hubs = parseHubSelection(env.TIER2_AB_HUBS) ?? defaultHubs(backend, env);
  fact(
    hubs.length > 0 && hubs.every((hub) => absoluteFor(platform, hub)),
    "every hub root must be an absolute path",
  );
  return {
    suite,
    backend,
    adapterBackend: adapterBackendFor(backend),
    physicalGpu,
    baseSha,
    headSha,
    inferenceSha,
    baseDir,
    headDir,
    work,
    routeId,
    route,
    hubs: hubs.map((hub) => paths.resolve(hub)),
    downloadMissing: env.TIER2_AB_DOWNLOAD_MISSING === "true",
    preflightOnlyDispatch: env.TIER2_AB_PREFLIGHT_ONLY === "true",
  };
}

export function buildAdapterChildEnv(env, {
  workflowBackend,
  physicalGpu = CUDA_PHYSICAL_GPU,
  hub,
  route,
  repository,
  revision,
  weightsRoot,
  metallib = null,
}) {
  const clean = scrubSecrets(env);
  for (const key of Object.keys(clean)) {
    if (key.toUpperCase().startsWith("SCENEWORKS_")) delete clean[key];
  }
  const child = {
    ...clean,
    HF_HUB_OFFLINE: "1",
    TRANSFORMERS_OFFLINE: "1",
    HF_HUB_DISABLE_IMPLICIT_TOKEN: "1",
    HF_HUB_CACHE: hub,
    HUGGINGFACE_HUB_CACHE: hub,
    HF_HOME: path.dirname(hub),
    // Canonical SW-7068 generic adapter variables:
    SCENEWORKS_ADAPTER_REPOSITORY: repository,
    SCENEWORKS_ADAPTER_REVISION: revision,
    SCENEWORKS_ADAPTER_WEIGHTS_ROOT: weightsRoot,
    // Legacy pre-SW-7068 adapter variables (read by 1c6a48fb28):
    [`${route.legacyEnvPrefix}_REPOSITORY`]: repository,
    [`${route.legacyEnvPrefix}_REVISION`]: revision,
    [`${route.legacyEnvPrefix}_ROOT`]: weightsRoot,
  };
  if (workflowBackend === "mlx") {
    if (metallib) child.PMETAL_METALLIB_PATH = metallib;
  } else {
    child.CUDA_DEVICE_ORDER = "PCI_BUS_ID";
    child.CUDA_VISIBLE_DEVICES = physicalGpu;
    child.NVIDIA_VISIBLE_DEVICES = physicalGpu;
    child.SCENEWORKS_GPU_ID = physicalGpu;
  }
  return child;
}

export function buildFrozenRunRequest({
  planned,
  hardware,
  baseSha,
  headSha,
  inferencePin,
  repository,
  resolvedRevision,
  variant,
  weightsRoot,
}) {
  return {
    action: "run",
    planned,
    hardware,
    repositories: {
      sceneWorks: { revision: headSha, matrixSourceRevision: headSha, dirty: false },
      inference: { revision: inferencePin, dirty: false },
    },
    weightsRoot,
    artifact: {
      repository,
      resolvedRevision,
      variant,
    },
    equivalenceBaselineSha: baseSha,
  };
}

export function buildRefusalRequests(frozenRunRequest) {
  const providerProbe = structuredClone(frozenRunRequest);
  providerProbe.planned.target.provider = "unsupported_sw7071_provider";
  providerProbe.planned.target.modelId = "unsupported_sw7071_provider";

  const tierProbe = structuredClone(frozenRunRequest);
  tierProbe.planned.target.tier = "unsupported_tier_sw7071";

  return [
    {
      name: "unsupported_provider",
      description: "Unregistered provider id must be refused pre-load by both baseline and candidate",
      request: providerProbe,
    },
    {
      name: "unsupported_tier",
      description: "Unsupported numeric tier on the target route must be refused pre-load by both baseline and candidate",
      request: tierProbe,
    },
  ];
}

export function buildComparisonContract({
  cfg,
  planned,
  artifact,
  inferencePin,
  baseBinarySha256 = null,
  headBinarySha256 = null,
  device = null,
  frozenRequestJson = null,
  refusalProbes = [],
  now = new Date(),
}) {
  const { route, backend, adapterBackend } = cfg;
  return {
    schemaVersion: PROOF_SCHEMA_VERSION,
    suite: MEMORY_ADAPTER_EQUIVALENCE_SUITE,
    story: PROOF_STORY,
    decision: PROOF_DECISION,
    frozenAt: now.toISOString(),
    baseSha: cfg.baseSha,
    headSha: cfg.headSha,
    inferencePin,
    baseBinarySha256,
    headBinarySha256,
    backend: adapterBackend,
    workflowBackend: backend,
    device,
    route: route.id,
    anchorKey: `${route.modelId}:${route.tier}:${adapterBackend}`,
    modelId: planned.target.modelId,
    provider: planned.target.provider,
    tier: planned.target.tier,
    mode: planned.target.mode,
    overlay: planned.target.overlay,
    geometry: planned.target.geometry,
    seed: route.seed,
    steps: route.steps,
    loadShape: planned.loadShape,
    strategy: planned.strategy,
    calibrationFingerprint: planned.calibrationFingerprint,
    fixture: planned.fixture,
    allocatorPolicy: allocatorPolicyFor(backend, planned.strategy, planned.loadShape),
    artifact: {
      repository: artifact.repository,
      resolvedRevision: artifact.resolvedRevision,
      variant: artifact.variant,
      hubRoot: artifact.hubRoot ?? null,
      hubSnapshotPath: artifact.hubSnapshotPath ?? null,
      weightsRoot: artifact.weightsRoot ?? null,
    },
    statedDurationMinutes: route.statedDurationMinutes[backend],
    perArmTimeoutMinutes: route.perArmTimeoutMinutes[backend],
    expectedStatusContract: route.expectedStatusContract[backend],
    toleranceProvenance: toleranceProvenanceFor(backend),
    frozenRequestSha256: frozenRequestJson ? sha256(frozenRequestJson) : null,
    refusalProbes: refusalProbes.map(({ name, description, request }) => ({
      name,
      description,
      requestSha256: sha256(canonicalJson(request)),
    })),
  };
}

export function compareProbeResponses({ workflowBackend, provider, baseProbe, headProbe }) {
  const adapterBackend = adapterBackendFor(workflowBackend);
  const failures = [];
  const checkHw = (label, probe) => {
    if (!probe || typeof probe !== "object" || !probe.hardware || typeof probe.hardware !== "object") {
      failures.push(`${label} probe did not return a hardware object`);
      return null;
    }
    if (!Number.isSafeInteger(probe.hardware.memoryBytes) || probe.hardware.memoryBytes <= 0) {
      failures.push(`${label} probe hardware.memoryBytes must be a positive integer`);
    }
    return probe.hardware;
  };
  const baseHw = checkHw("base", baseProbe);
  const headHw = checkHw("head", headProbe);
  if (baseHw && headHw) {
    if (baseHw.memoryBytes !== headHw.memoryBytes) {
      failures.push(`hardware.memoryBytes mismatch: base=${baseHw.memoryBytes}, head=${headHw.memoryBytes}`);
    }
    if (workflowBackend === "mlx") {
      if (baseHw.wiredLimitBytes !== headHw.wiredLimitBytes) {
        failures.push(`hardware.wiredLimitBytes mismatch: base=${baseHw.wiredLimitBytes}, head=${headHw.wiredLimitBytes}`);
      }
    } else if (baseHw.deviceId !== headHw.deviceId) {
      failures.push(`hardware.deviceId mismatch: base=${baseHw.deviceId}, head=${headHw.deviceId}`);
    }
  }
  const routes = headProbe?.registeredRoutes;
  let targetRoute = null;
  if (!Array.isArray(routes) || routes.length === 0) {
    failures.push("head probe did not emit a non-empty typed registeredRoutes array");
  } else {
    targetRoute = routes.find((entry) => entry?.routeId === provider) ?? null;
    if (!targetRoute) {
      failures.push(`head probe registeredRoutes is missing target provider ${provider}`);
    } else {
      if (targetRoute.capturable !== true) {
        failures.push(`head probe registeredRoutes[${provider}].capturable must be true`);
      }
      if (targetRoute.backend !== adapterBackend) {
        failures.push(`head probe registeredRoutes[${provider}].backend=${targetRoute.backend}, expected ${adapterBackend}`);
      }
    }
  }
  return {
    passed: failures.length === 0,
    failures,
    baseHardware: baseHw,
    headHardware: headHw,
    registeredRouteCount: Array.isArray(routes) ? routes.length : 0,
    targetRegisteredRoute: targetRoute,
  };
}

export function wrapFragmentAsRecord(fragment, { planned, hardware, sceneWorksSha, inferencePin }) {
  const cloned = structuredClone(fragment);
  delete cloned.sourceCapture;
  if (cloned.observedMemory) {
    cloned.observedMemory = projectPhaseMetricsToSchemaV5(
      cloned.observedMemory,
      `${planned.logicalCaseId}.observedMemory`,
    );
  }
  const record = {
    ...cloned,
    logicalCaseId: planned.logicalCaseId,
    evidenceScope: planned.evidenceScope,
    backend: planned.backend,
    loadShape: cloned.loadShape,
    repositories: {
      sceneWorks: { revision: sceneWorksSha, matrixSourceRevision: sceneWorksSha, dirty: false },
      inference: { revision: inferencePin, dirty: false },
    },
    hardware,
    target: planned.target,
    strategy: cloned.strategy,
    calibrationFingerprint: planned.calibrationFingerprint,
    fixture: planned.fixture,
    harnessVersion: HARNESS_VERSION,
  };
  record.logicalCaseId = logicalCaseId(record);
  record.id = recordId(record);
  return record;
}

export function compareMemoryMetric(label, baseBytes, headBytes, { maxRelativeDeltaPct, maxAbsoluteDeltaBytes }) {
  const validBase = Number.isFinite(baseBytes) && baseBytes > 0;
  const validHead = Number.isFinite(headBytes) && headBytes > 0;
  if (!validBase || !validHead) {
    return {
      label,
      baseBytes: baseBytes ?? null,
      headBytes: headBytes ?? null,
      deltaBytes: null,
      absDeltaBytes: null,
      deltaPct: null,
      allowedBytes: null,
      passed: false,
      reason: `${label} missing or non-positive reading (base=${baseBytes}, head=${headBytes})`,
    };
  }
  const deltaBytes = headBytes - baseBytes;
  const absDeltaBytes = Math.abs(deltaBytes);
  const deltaPct = (deltaBytes / baseBytes) * 100;
  const allowedBytes = Math.max(Math.round((baseBytes * maxRelativeDeltaPct) / 100), maxAbsoluteDeltaBytes);
  const passed = absDeltaBytes <= allowedBytes;
  return {
    label,
    baseBytes,
    headBytes,
    deltaBytes,
    absDeltaBytes,
    deltaPct: Number(deltaPct.toFixed(3)),
    allowedBytes,
    passed,
    ...(passed ? {} : {
      reason: `${label} delta ${deltaBytes} bytes (${deltaPct.toFixed(2)}%) exceeded allowed ${allowedBytes} bytes`,
    }),
  };
}

function scenarioMap(fragment) {
  return new Map((fragment?.scenarios ?? []).map((item) => [item?.name, item]));
}

export function compareRunFragments({
  contract,
  planned,
  hardware,
  baseFragment,
  headFragment,
}) {
  const failures = [];
  const statusRule = contract.expectedStatusContract;
  const tolerances = contract.toleranceProvenance;

  // 1. Wrap and validate both fragments through memory-calibration-harness.mjs#validateRecord
  //    (which invokes validateRuntimeComplete for `runtime_complete` and validateComplete for `complete`).
  let baseValidation = { passed: false, error: null, status: baseFragment?.status ?? null };
  let headValidation = { passed: false, error: null, status: headFragment?.status ?? null };
  try {
    const baseRecord = wrapFragmentAsRecord(baseFragment, {
      planned,
      hardware,
      sceneWorksSha: contract.baseSha,
      inferencePin: contract.inferencePin,
    });
    validateRecord(baseRecord);
    baseValidation = { passed: true, error: null, status: baseRecord.status, recordId: baseRecord.id };
  } catch (error) {
    baseValidation.error = error.message;
    failures.push(`base validateRecord failed: ${error.message}`);
  }
  try {
    const headRecord = wrapFragmentAsRecord(headFragment, {
      planned,
      hardware,
      sceneWorksSha: contract.headSha,
      inferencePin: contract.inferencePin,
    });
    validateRecord(headRecord);
    headValidation = { passed: true, error: null, status: headRecord.status, recordId: headRecord.id };
  } catch (error) {
    headValidation.error = error.message;
    failures.push(`head validateRecord/validateRuntimeComplete failed: ${error.message}`);
  }

  // 2. Status contract checks.
  if (headFragment?.status !== statusRule.headExpectedStatus) {
    failures.push(`head status=${headFragment?.status}, expected ${statusRule.headExpectedStatus}`);
  }
  if (!statusRule.baseAllowedStatuses.includes(baseFragment?.status)) {
    failures.push(
      `base status=${baseFragment?.status}, expected one of ${statusRule.baseAllowedStatuses.join("|")}`,
    );
  }
  const bothRuntimeComplete =
    baseFragment?.status === "runtime_complete" && headFragment?.status === "runtime_complete";
  const baseHasQualityAndAdmission = ["runtime_complete", "complete"].includes(baseFragment?.status);

  // 3. Exact contract parity on strategy, loadShape, artifact, loadability, sweep.
  const exactChecks = [
    ["strategy.rung", baseFragment?.strategy?.rung, headFragment?.strategy?.rung],
    ["strategy.engagedRungs", baseFragment?.strategy?.engagedRungs, headFragment?.strategy?.engagedRungs],
    ["strategy.parameters", baseFragment?.strategy?.parameters, headFragment?.strategy?.parameters],
    ["loadShape", baseFragment?.loadShape, headFragment?.loadShape],
    ["artifact.repository", baseFragment?.artifact?.repository, headFragment?.artifact?.repository],
    ["artifact.resolvedRevision", baseFragment?.artifact?.resolvedRevision, headFragment?.artifact?.resolvedRevision],
    ["artifact.variant", baseFragment?.artifact?.variant, headFragment?.artifact?.variant],
    ["loadability.result", baseFragment?.loadability?.result, headFragment?.loadability?.result],
    [
      "loadability.resolvedPathFingerprint",
      baseFragment?.loadability?.resolvedPathFingerprint,
      headFragment?.loadability?.resolvedPathFingerprint,
    ],
  ];
  for (const [field, left, right] of exactChecks) {
    if (JSON.stringify(left) !== JSON.stringify(right)) {
      failures.push(`${field} mismatch: base=${JSON.stringify(left)}, head=${JSON.stringify(right)}`);
    }
  }
  if (baseFragment?.loadability?.result !== "passed" || headFragment?.loadability?.result !== "passed") {
    failures.push(
      `loadability.result must be "passed" on both arms (base=${baseFragment?.loadability?.result}, head=${headFragment?.loadability?.result})`,
    );
  }
  if (baseFragment?.artifact?.repository !== contract.artifact.repository
      || baseFragment?.artifact?.resolvedRevision !== contract.artifact.resolvedRevision) {
    failures.push("measured artifact repository/revision diverged from frozen comparison contract");
  }
  if (headFragment?.negativeMutation !== null) {
    failures.push(`head negativeMutation must be null, got ${JSON.stringify(headFragment?.negativeMutation)}`);
  }
  if (baseFragment?.status !== "complete" && baseFragment?.negativeMutation !== null) {
    failures.push(`base negativeMutation must be null for status=${baseFragment?.status}`);
  }
  for (const [label, frag] of [["base", baseFragment], ["head", headFragment]]) {
    const cases = frag?.sweep?.cases;
    if (!Array.isArray(cases) || cases.length < 1 || cases[0]?.result !== "passed") {
      failures.push(`${label} sweep.cases[0].result must be "passed"`);
    }
  }
  if (headFragment?.sweep?.rangeVerified !== true) {
    failures.push("head sweep.rangeVerified must be true");
  }

  // 4. Quality & admission scenario checks.
  if (headFragment?.quality?.result !== "passed") {
    failures.push(`head quality.result must be "passed", got ${headFragment?.quality?.result}`);
  }
  const headScenarios = scenarioMap(headFragment);
  for (const name of ADMISSION_SCENARIOS) {
    if (headScenarios.get(name)?.result !== "passed") {
      failures.push(`head scenario ${name} must pass, got ${headScenarios.get(name)?.result}`);
    }
  }
  if (baseHasQualityAndAdmission) {
    if (baseFragment?.quality?.result !== "passed") {
      failures.push(`base quality.result must be "passed", got ${baseFragment?.quality?.result}`);
    }
    const baseScenarios = scenarioMap(baseFragment);
    for (const name of ADMISSION_SCENARIOS) {
      if (baseScenarios.get(name)?.result !== "passed") {
        failures.push(`base scenario ${name} must pass, got ${baseScenarios.get(name)?.result}`);
      }
    }
  }

  // 5. Observed memory & predictedPeakBytes comparisons (DEC-7).
  const memoryComparisons = {
    overallActive: compareMemoryMetric(
      "observedMemory.overall.activeBytes",
      baseFragment?.observedMemory?.overall?.activeBytes,
      headFragment?.observedMemory?.overall?.activeBytes,
      tolerances.activePeak,
    ),
    overallAllocator: compareMemoryMetric(
      "observedMemory.overall.allocatorBytes",
      baseFragment?.observedMemory?.overall?.allocatorBytes,
      headFragment?.observedMemory?.overall?.allocatorBytes,
      tolerances.allocatorAndPredictedPeak,
    ),
    predictedPeakOverall:
      baseFragment?.predictedPeakBytes?.overall != null && headFragment?.predictedPeakBytes?.overall != null
        ? compareMemoryMetric(
            "predictedPeakBytes.overall",
            baseFragment.predictedPeakBytes.overall,
            headFragment.predictedPeakBytes.overall,
            tolerances.allocatorAndPredictedPeak,
          )
        : {
            label: "predictedPeakBytes.overall",
            baseBytes: baseFragment?.predictedPeakBytes?.overall ?? null,
            headBytes: headFragment?.predictedPeakBytes?.overall ?? null,
            deltaBytes: null,
            absDeltaBytes: null,
            deltaPct: null,
            allowedBytes: null,
            passed: baseFragment?.status === "gated" && Number.isFinite(headFragment?.predictedPeakBytes?.overall) && headFragment.predictedPeakBytes.overall > 0,
            note: baseFragment?.status === "gated"
              ? "baseline gated fragment emits null predictedPeakBytes; candidate predictedPeakBytes verified positive via validateRuntimeComplete"
              : "missing predictedPeakBytes on an arm expected to emit it",
          },
  };
  for (const check of Object.values(memoryComparisons)) {
    if (!check.passed) failures.push(check.reason ?? `${check.label} comparison failed`);
  }

  const phases = ["conditioning", "denoise", "decode", "overall"];
  const perPhaseObservations = Object.fromEntries(
    phases.map((phase) => [
      phase,
      {
        base: baseFragment?.observedMemory?.[phase] ?? null,
        head: headFragment?.observedMemory?.[phase] ?? null,
      },
    ]),
  );

  return {
    passed: failures.length === 0,
    failures,
    bothRuntimeComplete,
    statusTransition: `${baseFragment?.status ?? "missing"} -> ${headFragment?.status ?? "missing"}`,
    baseValidation,
    headValidation,
    strategy: headFragment?.strategy ?? null,
    loadShape: headFragment?.loadShape ?? null,
    artifact: headFragment?.artifact ?? null,
    quality: {
      base: baseFragment?.quality ?? null,
      head: headFragment?.quality ?? null,
    },
    admissionScenarios: {
      base: Object.fromEntries(ADMISSION_SCENARIOS.map((name) => [name, scenarioMap(baseFragment).get(name)?.result ?? null])),
      head: Object.fromEntries(ADMISSION_SCENARIOS.map((name) => [name, headScenarios.get(name)?.result ?? null])),
    },
    memoryComparisons,
    perPhaseObservations,
    predictedPeakBytes: {
      base: baseFragment?.predictedPeakBytes ?? null,
      head: headFragment?.predictedPeakBytes ?? null,
    },
  };
}

export function compareRefusalResults(probeResults) {
  const failures = [];
  const entries = [];
  for (const item of probeResults) {
    const baseRefused = item.base.exitCode !== 0 && item.base.stderr.trim().length > 0 && !item.base.stdout.includes('"runtime_complete"');
    const headRefused = item.head.exitCode !== 0 && item.head.stderr.trim().length > 0 && !item.head.stdout.includes('"runtime_complete"');
    if (!baseRefused) {
      failures.push(`refusal probe ${item.name}: base did not refuse cleanly (exit=${item.base.exitCode})`);
    }
    if (!headRefused) {
      failures.push(`refusal probe ${item.name}: head did not refuse cleanly (exit=${item.head.exitCode})`);
    }
    entries.push({
      name: item.name,
      description: item.description,
      passed: baseRefused && headRefused,
      base: {
        refused: baseRefused,
        exitCode: item.base.exitCode,
        signal: item.base.signal ?? null,
        durationSeconds: item.base.durationSeconds,
        stderrFirstLine: item.base.stderr.trim().split(/\r?\n/)[0]?.slice(0, 300) ?? "",
      },
      head: {
        refused: headRefused,
        exitCode: item.head.exitCode,
        signal: item.head.signal ?? null,
        durationSeconds: item.head.durationSeconds,
        stderrFirstLine: item.head.stderr.trim().split(/\r?\n/)[0]?.slice(0, 300) ?? "",
      },
    });
  }
  return { passed: failures.length === 0 && entries.length > 0, failures, probes: entries };
}

const gib = (bytes) => (Number.isFinite(bytes) ? `${(bytes / GIB).toFixed(2)} GiB` : "–");
const pct = (value) => (Number.isFinite(value) ? `${value >= 0 ? "+" : ""}${value.toFixed(2)}%` : "–");
const secs = (value) => (Number.isFinite(value) ? `${value.toFixed(1)} s` : "–");

export function renderEquivalenceSummary(receipt) {
  const c = receipt.contract;
  const cmp = receipt.comparison;
  const lines = [
    `# Memory Adapter Equivalence Proof (${c.workflowBackend} / ${c.backend}) — ${receipt.status.toUpperCase()}`,
    "",
    `- story / decision: **${c.story} / ${c.decision}**`,
    `- verdict: **${receipt.status}** (exit ${receipt.exitCode})`,
    `- route: \`${c.route}\` (provider \`${c.provider}\`, model \`${c.modelId}\`, tier \`${c.tier}\`, geometry \`${c.geometry.width}x${c.geometry.height}\`, seed \`${c.seed}\`, steps \`${c.steps}\`)`,
    `- strategy / loadShape: \`${c.strategy.rung}\` (${c.strategy.engagedRungs.join(", ")}) / \`${c.loadShape}\``,
    `- base: \`${c.baseSha}\` (binary \`${c.baseBinarySha256 ?? "not built"}\`)`,
    `- head: \`${c.headSha}\` (binary \`${c.headBinarySha256 ?? "not built"}\`)`,
    `- inference pin: \`${c.inferencePin}\``,
    `- artifact: \`${c.artifact.repository}@${c.artifact.resolvedRevision}\` (\`${c.artifact.variant}\`)`,
    `- frozen request sha256: \`${c.frozenRequestSha256 ?? "–"}\``,
    `- stated bounded duration: ${c.statedDurationMinutes} min (per-arm timeout ${c.perArmTimeoutMinutes} min)`,
    `- window: ${receipt.startedAt} -> ${receipt.finishedAt ?? "running"}`,
    "",
  ];
  if (receipt.fatal) {
    lines.push(`**Fatal:** ${receipt.fatal}`, "");
  }
  if (receipt.probe) {
    lines.push(
      "## Probe Parity",
      "",
      `- passed: **${receipt.probe.passed}**`,
      `- hardware.memoryBytes: base=${gib(receipt.probe.baseHardware?.memoryBytes)}, head=${gib(receipt.probe.headHardware?.memoryBytes)}`,
      `- head registeredRoutes: ${receipt.probe.registeredRouteCount} routes (target \`${c.provider}\` present=${Boolean(receipt.probe.targetRegisteredRoute)})`,
      "",
    );
  }
  if (cmp) {
    const mc = cmp.memoryComparisons;
    lines.push(
      "## Paired Run Comparison",
      "",
      `- status transition: \`${cmp.statusTransition}\` (base validateRecord=${cmp.baseValidation.passed}, head validateRuntimeComplete=${cmp.headValidation.passed})`,
      `- base duration: ${secs(receipt.runs?.base?.durationSeconds)}, head duration: ${secs(receipt.runs?.head?.durationSeconds)}`,
      `- quality: base=\`${cmp.quality.base?.result ?? "–"}\`, head=\`${cmp.quality.head?.result ?? "–"}\``,
      `- admission scenarios (head): ${Object.entries(cmp.admissionScenarios.head).map(([k, v]) => `${k}=${v}`).join(", ")}`,
      "",
      "| Metric | Base | Head | Delta | Allowed | Result |",
      "|---|---:|---:|---:|---:|---|",
      `| observedMemory.overall.activeBytes | ${gib(mc.overallActive.baseBytes)} | ${gib(mc.overallActive.headBytes)} | ${pct(mc.overallActive.deltaPct)} | ${gib(mc.overallActive.allowedBytes)} | ${mc.overallActive.passed ? "PASS" : "FAIL"} |`,
      `| observedMemory.overall.allocatorBytes | ${gib(mc.overallAllocator.baseBytes)} | ${gib(mc.overallAllocator.headBytes)} | ${pct(mc.overallAllocator.deltaPct)} | ${gib(mc.overallAllocator.allowedBytes)} | ${mc.overallAllocator.passed ? "PASS" : "FAIL"} |`,
      `| predictedPeakBytes.overall | ${gib(mc.predictedPeakOverall.baseBytes)} | ${gib(mc.predictedPeakOverall.headBytes)} | ${pct(mc.predictedPeakOverall.deltaPct)} | ${gib(mc.predictedPeakOverall.allowedBytes)} | ${mc.predictedPeakOverall.passed ? "PASS" : "FAIL"} |`,
      "",
    );
  }
  if (receipt.cudaVramSettle) {
    const s = receipt.cudaVramSettle;
    const post = s.postBaseSettled ?? s.lastWindow ?? null;
    lines.push(
      "## CUDA WDDM VRAM Settle",
      "",
      `- gpu: \`GPU${s.gpu}\``,
      `- settled: **${s.settled}** (attempts=${s.attempts}, elapsedMs=${s.elapsedMs})`,
      `- pre-base baseline: median=${s.preBaseBaseline?.medianMib ?? s.preBaseBaselineMib ?? "–"} MiB, max=${s.preBaseBaseline?.maxMib ?? "–"} MiB`,
      `- post-base window: median=${post?.medianMib ?? s.postBaseSettledMib ?? "–"} MiB, max=${post?.maxMib ?? "–"} MiB, spread=${post?.spreadMib ?? "–"} MiB`,
      "",
    );
  }
  if (receipt.refusals) {
    lines.push("## Refusal Parity", "");
    for (const probe of receipt.refusals.probes) {
      lines.push(
        `- \`${probe.name}\`: **${probe.passed ? "PASS" : "FAIL"}** (base exit=${probe.base.exitCode}, head exit=${probe.head.exitCode})`,
      );
    }
    lines.push("");
  }
  if (receipt.failures?.length) {
    lines.push("## Failures", "");
    for (const failure of receipt.failures) lines.push(`- ${failure}`);
    lines.push("");
  }
  return lines.join("\n") + "\n";
}

// ---- subprocess & filesystem helpers ------------------------------------------------------------
const progress = (fields) => {
  const body = Object.entries(fields)
    .filter(([, value]) => value !== undefined && value !== null && value !== "")
    .map(([key, value]) => `${key}=${String(value).replace(/\s+/g, " ").slice(0, 300)}`)
    .join(" ");
  process.stdout.write(`[memory-adapter-equiv] ${new Date().toISOString()} ${body}\n`);
};

async function git(cwd, ...args) {
  return (await execFile("git", args, { cwd, timeout: 60_000, maxBuffer: 16 * 1024 * 1024 })).stdout.trim();
}

async function toolVersion(command, args) {
  try {
    const { stdout, stderr } = await execFile(command, args, { timeout: 20_000, windowsHide: true });
    return { available: true, version: `${stdout}${stderr}`.split(/\r?\n/)[0].slice(0, 200) };
  } catch (error) {
    return { available: false, error: error.message.slice(0, 200) };
  }
}

async function freeBytes(dir) {
  try {
    const info = await statfs(dir, { bigint: true });
    return Number(info.bavail * info.bsize);
  } catch {
    return null;
  }
}

async function sideIdentity(label, dir, sha) {
  const head = await git(dir, "rev-parse", "HEAD");
  const dirty = await git(dir, "status", "--porcelain");
  fact(head === sha, `${label} checkout ${dir} is at ${head}, expected ${sha}`);
  fact(dirty === "", `${label} checkout ${dir} is not clean`);
  const lock = await readFile(path.join(dir, "Cargo.lock"), "utf8");
  return {
    sha,
    checkout: dir,
    inferencePin: lockedInferenceRevision(lock),
    lockSha256: sha256(lock),
    pmetalSource: pmetalSource(lock),
  };
}

async function runLogged(command, args, { cwd, env, log }) {
  const handle = await open(log, "w");
  try {
    const child = spawn(command, args, { cwd, env, stdio: ["ignore", handle.fd, handle.fd], windowsHide: true });
    return await new Promise((resolve) => {
      child.once("error", (error) => resolve({ code: null, error: error.message }));
      child.once("exit", (code, signal) => resolve({ code, signal }));
    });
  } finally {
    await handle.close();
  }
}

async function tail(file, bytes = 64_000) {
  let handle;
  try {
    handle = await open(file, "r");
    const { size } = await handle.stat();
    const length = Math.min(size, bytes);
    const buffer = Buffer.alloc(length);
    const { bytesRead } = await handle.read(buffer, 0, length, size - length);
    return buffer.subarray(0, bytesRead).toString("utf8");
  } catch {
    return "";
  } finally {
    await handle?.close().catch(() => {});
  }
}

export async function invokeAdapterBinary({
  binary,
  stdinJson,
  env,
  cwd,
  timeoutMs,
  signal = null,
}) {
  const started = Date.now();
  return new Promise((resolve) => {
    const posix = process.platform !== "win32";
    const child = spawn(binary, [], {
      cwd,
      env,
      detached: posix,
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
    });
    const outChunks = [];
    const errChunks = [];
    let timedOut = false;
    let settled = false;

    const killTree = () => {
      if (!child.pid) return;
      if (process.platform === "win32") {
        spawn("taskkill", ["/PID", String(child.pid), "/T", "/F"], { stdio: "ignore", windowsHide: true });
      } else {
        try { process.kill(-child.pid, "SIGTERM"); } catch { /* gone */ }
        setTimeout(() => {
          try { process.kill(-child.pid, "SIGKILL"); } catch { /* gone */ }
        }, 5_000).unref();
      }
    };

    const timer = setTimeout(() => {
      timedOut = true;
      killTree();
    }, timeoutMs);
    const onAbort = () => {
      killTree();
    };
    signal?.addEventListener("abort", onAbort, { once: true });

    child.stdout.on("data", (chunk) => outChunks.push(chunk));
    child.stderr.on("data", (chunk) => errChunks.push(chunk));
    child.stdin.on("error", () => {});
    child.stdin.end(stdinJson, "utf8");

    const finish = (code, sig, spawnError = null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
      resolve({
        exitCode: code ?? (spawnError ? -1 : 1),
        signal: sig ?? null,
        timedOut,
        spawnError,
        durationSeconds: (Date.now() - started) / 1000,
        stdout: Buffer.concat(outChunks).toString("utf8"),
        stderr: Buffer.concat(errChunks).toString("utf8"),
      });
    };

    child.once("error", (error) => finish(-1, null, error.message));
    child.once("close", (code, sig) => finish(code, sig));
  });
}

// ---- CUDA WDDM VRAM settle helpers --------------------------------------------------------------
function defaultSleep(ms, signal = null) {
  if (ms <= 0) return Promise.resolve();
  if (signal?.aborted) return Promise.reject(signal.reason ?? new Error("aborted"));
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason ?? new Error("aborted"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/**
 * Resolve the physical CUDA GPU index to query with `nvidia-smi -i`.
 * Uses `cfg.physicalGpu`, `TIER2_AB_PHYSICAL_GPU`, single-index `CUDA_VISIBLE_DEVICES`, or `CUDA_PHYSICAL_GPU`.
 */
export function resolveCudaTargetGpu(env = process.env, cfg = null) {
  const cudaVisible = String(env?.CUDA_VISIBLE_DEVICES ?? "").trim();
  const physical = String(cfg?.physicalGpu ?? env?.TIER2_AB_PHYSICAL_GPU ?? "").trim();
  const candidate = physical || (/^\d+$/.test(cudaVisible) ? cudaVisible : "") || CUDA_PHYSICAL_GPU;
  fact(/^\d+$/.test(candidate), `CUDA target GPU must be a non-negative integer index, got ${JSON.stringify(candidate)}`);
  return candidate;
}

/**
 * Summarize a window of `nvidia-smi memory.used` samples (MiB) into min, max, median, and spread.
 */
export function summarizeVramWindow(samples) {
  fact(Array.isArray(samples) && samples.length > 0, "VRAM window requires at least one sample");
  for (const value of samples) {
    fact(Number.isFinite(value) && value >= 0, `invalid VRAM sample MiB: ${value}`);
  }
  const sorted = [...samples].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const medianMib = sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  const minMib = sorted[0];
  const maxMib = sorted[sorted.length - 1];
  return {
    samples: [...samples],
    minMib,
    maxMib,
    medianMib,
    spreadMib: maxMib - minMib,
  };
}

async function defaultQueryNvidiaSmiUsedMib({ smiPath, gpu, env, signal = null }) {
  const { stdout } = await execFile(
    smiPath,
    ["-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
    { env, timeout: NVIDIA_SMI_QUERY_TIMEOUT_MS, windowsHide: true, signal },
  );
  const trimmed = String(stdout).trim();
  const value = trimmed.length > 0 ? Number(trimmed) : NaN;
  if (!Number.isFinite(value) || value < 0) {
    throw new Error(`unreadable nvidia-smi memory.used for GPU ${gpu}: ${JSON.stringify(trimmed)}`);
  }
  return value;
}

/**
 * Sample a 5x200 ms `nvidia-smi memory.used` window on the target CUDA GPU.
 */
export async function sampleCudaVramWindow({
  gpu,
  env = process.env,
  platform = process.platform,
  smiPath = nvidiaSmiPath(env, platform),
  samplesCount = CUDA_VRAM_SETTLE_SAMPLES,
  intervalMs = CUDA_VRAM_SETTLE_INTERVAL_MS,
  queryUsedMib = defaultQueryNvidiaSmiUsedMib,
  sleep = defaultSleep,
  signal = null,
} = {}) {
  const targetGpu = gpu ?? resolveCudaTargetGpu(env);
  const samples = [];
  for (let i = 0; i < samplesCount; i += 1) {
    if (signal?.aborted) throw signal.reason ?? new Error("aborted during CUDA VRAM sampling");
    if (i > 0 && intervalMs > 0) await sleep(intervalMs, signal);
    samples.push(await queryUsedMib({ smiPath, gpu: targetGpu, env, signal }));
  }
  return {
    gpu: targetGpu,
    smiPath,
    ...summarizeVramWindow(samples),
    sampledAt: new Date().toISOString(),
  };
}

/**
 * Bounded WDDM VRAM settle wait between base and head `memory-candle-adapter.exe` invocations.
 * Requires `memory.used` spread <= 64 MiB AND window median/max within <= 64 MiB of the pre-base
 * baseline so `VramProbe::start_rendered().assert_stable_idle` on head does not panic on WDDM drain.
 * Fails closed with exact telemetry if the GPU does not settle within `timeoutMs`.
 */
export async function waitForCudaVramSettle({
  baseline,
  gpu,
  env = process.env,
  platform = process.platform,
  smiPath = nvidiaSmiPath(env, platform),
  samplesCount = CUDA_VRAM_SETTLE_SAMPLES,
  intervalMs = CUDA_VRAM_SETTLE_INTERVAL_MS,
  maxSpreadMib = CUDA_VRAM_SETTLE_MAX_SPREAD_MIB,
  maxDriftMib = CUDA_VRAM_SETTLE_MAX_DRIFT_MIB,
  timeoutMs = CUDA_VRAM_SETTLE_TIMEOUT_MS,
  retryDelayMs = CUDA_VRAM_SETTLE_RETRY_MS,
  sampleWindow = null,
  queryUsedMib = defaultQueryNvidiaSmiUsedMib,
  clock = Date.now,
  sleep = defaultSleep,
  signal = null,
  onProgress = progress,
} = {}) {
  fact(
    baseline && Number.isFinite(baseline.medianMib) && Number.isFinite(baseline.maxMib),
    "CUDA VRAM settle wait requires a sampled pre-base baseline with finite medianMib and maxMib",
  );
  const targetGpu = gpu ?? baseline.gpu ?? resolveCudaTargetGpu(env);
  const readWindow = sampleWindow
    ?? (() => sampleCudaVramWindow({
      gpu: targetGpu,
      env,
      platform,
      smiPath,
      samplesCount,
      intervalMs,
      queryUsedMib,
      sleep,
      signal,
    }));
  const preBaseBaseline = {
    samplesMib: Array.isArray(baseline.samples) ? [...baseline.samples] : null,
    minMib: Number.isFinite(baseline.minMib) ? baseline.minMib : null,
    maxMib: baseline.maxMib,
    medianMib: baseline.medianMib,
    spreadMib: Number.isFinite(baseline.spreadMib) ? baseline.spreadMib : null,
  };
  const started = clock();
  let attempts = 0;

  for (;;) {
    if (signal?.aborted) throw signal.reason ?? new Error("aborted waiting for CUDA VRAM settle");
    attempts += 1;
    const window = await readWindow({ attempt: attempts, gpu: targetGpu, env, smiPath, signal });
    const elapsedMs = Math.max(0, clock() - started);
    const medianDeltaMib = window.medianMib - baseline.medianMib;
    const maxDeltaMib = window.maxMib - baseline.medianMib;
    const settled = window.spreadMib <= maxSpreadMib
      && medianDeltaMib <= maxDriftMib
      && maxDeltaMib <= maxDriftMib;

    if (settled) {
      onProgress?.({
        phase: "cuda_vram_settled",
        gpu: targetGpu,
        attempts,
        elapsed_ms: elapsedMs,
        baseline_median_mib: baseline.medianMib,
        settled_median_mib: window.medianMib,
        settled_max_mib: window.maxMib,
        spread_mib: window.spreadMib,
      });
      return {
        settled: true,
        gpu: targetGpu,
        attempts,
        elapsedMs,
        preBaseBaselineMib: baseline.medianMib,
        postBaseSettledMib: window.medianMib,
        preBaseBaseline,
        postBaseSettled: {
          samplesMib: window.samples,
          minMib: window.minMib,
          maxMib: window.maxMib,
          medianMib: window.medianMib,
          spreadMib: window.spreadMib,
        },
        deltasMib: {
          median: medianDeltaMib,
          max: maxDeltaMib,
        },
        thresholdsMib: {
          maxSpreadMib,
          maxDriftMib,
          timeoutMs,
        },
      };
    }

    if (elapsedMs >= timeoutMs) {
      const failureTelemetry = {
        settled: false,
        gpu: targetGpu,
        attempts,
        elapsedMs,
        preBaseBaselineMib: baseline.medianMib,
        postBaseSettledMib: null,
        preBaseBaseline,
        lastWindow: {
          samplesMib: window.samples,
          minMib: window.minMib,
          maxMib: window.maxMib,
          medianMib: window.medianMib,
          spreadMib: window.spreadMib,
        },
        deltasMib: {
          median: medianDeltaMib,
          max: maxDeltaMib,
        },
        thresholdsMib: {
          maxSpreadMib,
          maxDriftMib,
          timeoutMs,
        },
      };
      const error = new Error(
        `CUDA GPU${targetGpu} WDDM VRAM did not settle within ${timeoutMs} ms after ${attempts} attempt(s) `
        + `(elapsed=${elapsedMs} ms): preBase={median=${baseline.medianMib} MiB, max=${baseline.maxMib} MiB, samples=${JSON.stringify(baseline.samples ?? [])}}, `
        + `lastWindow={median=${window.medianMib} MiB, max=${window.maxMib} MiB, spread=${window.spreadMib} MiB, samples=${JSON.stringify(window.samples)}}, `
        + `limits={maxSpreadMib=${maxSpreadMib}, maxDriftMib=${maxDriftMib}}`,
      );
      error.cudaVramSettle = failureTelemetry;
      throw error;
    }

    onProgress?.({
      phase: "cuda_vram_settling",
      gpu: targetGpu,
      attempt: attempts,
      elapsed_ms: elapsedMs,
      median_mib: window.medianMib,
      max_mib: window.maxMib,
      spread_mib: window.spreadMib,
      baseline_median_mib: baseline.medianMib,
    });
    await sleep(Math.min(retryDelayMs, timeoutMs - elapsedMs), signal);
  }
}

// ---- planning & staging -------------------------------------------------------------------------
export async function resolveProofPlan(cfg, { platform = process.platform, fs = { stat, readdir } } = {}) {
  const [baseCatalog, headCatalog, baseEvidence, headEvidence] = await Promise.all([
    readCatalog(cfg.baseDir),
    readCatalog(cfg.headDir),
    readPatternEvidence(cfg.baseDir),
    readPatternEvidence(cfg.headDir),
  ]);
  const { route, adapterBackend } = cfg;
  const anchorKey = `${route.modelId}:${route.tier}:${adapterBackend}`;
  const plannedHead = proofPlanAnchor(anchorKey);

  const baseModel = baseCatalog.find((entry) => entry.id === route.modelId);
  const headModel = headCatalog.find((entry) => entry.id === route.modelId);
  fact(baseModel && headModel, `model ${route.modelId} missing from base or head builtin catalog`);
  fact(headModel.gated !== true && baseModel.gated !== true, `proof model ${route.modelId} must be public (non-gated)`);

  const baseRows = routeDownloadRows(baseModel, { platform, tier: route.tier });
  const headRows = routeDownloadRows(headModel, { platform, tier: route.tier });
  assert.deepEqual(baseRows, headRows, `pinned download rows for ${route.id} differ between base and head`);
  fact(headRows.required.length === 1, `proof route ${route.id} must have one self-contained required download row`);
  const primaryRow = headRows.required[0];
  fact(
    SHA.test(primaryRow.revision) && primaryRow.files.length > 0,
    `proof route ${route.id} requires a pinned 40-hex revision and explicit file selectors`,
  );

  const evidenceKey = `${primaryRow.repo}@${primaryRow.revision}`;
  const headFiles = primaryRow.files.flatMap((selector) => expandSelector(selector, headEvidence.get(evidenceKey) ?? [])).sort();
  const baseFiles = primaryRow.files.flatMap((selector) => expandSelector(selector, baseEvidence.get(evidenceKey) ?? [])).sort();
  fact(
    headFiles.length > 0 && JSON.stringify(baseFiles) === JSON.stringify(headFiles),
    `download-pattern-evidence.json missing or divergent for ${evidenceKey}`,
  );
  fact(
    headFiles.every((file) => file.split("/").every((part) => /^[A-Za-z0-9_.-]+$/.test(part) && part !== "." && part !== "..")),
    `invalid snapshot member name in ${evidenceKey}`,
  );

  const checks = [];
  let selected = null;
  for (const hub of cfg.hubs) {
    const result = await routePresence(hub, headRows, fs, headEvidence);
    checks.push(result);
    if (result.complete) {
      selected = result;
      break;
    }
  }
  const selectedHub = selected?.hub ?? cfg.hubs[0];
  const hubSnapshotPath = snapshotDir(selectedHub, primaryRow.repo, primaryRow.revision, pathsFor(platform));
  const weightsRoot = route.tieredSnapshot
    ? pathsFor(platform).join(hubSnapshotPath, route.tier)
    : hubSnapshotPath;

  return {
    anchorKey,
    planned: plannedHead,
    rows: headRows,
    primaryRow,
    expectedFiles: headFiles,
    evidence: headEvidence,
    checks,
    weightsPresent: Boolean(selected),
    artifact: {
      repository: primaryRow.repo,
      resolvedRevision: primaryRow.revision,
      variant: route.tier,
      hubRoot: selectedHub,
      hubSnapshotPath,
      weightsRoot,
    },
  };
}

export async function stageProofModel(env, cfg, plan, { runDownload = null, fs = { stat, lstat }, signal = null } = {}) {
  if (plan.weightsPresent) {
    progress({ phase: "stage_skipped", reason: "snapshot already complete", hub: plan.artifact.hubRoot });
    return { staged: false, hub: plan.artifact.hubRoot, downloadedFiles: [] };
  }
  const hub = cfg.hubs[0];
  const snapshot = snapshotDir(hub, plan.primaryRow.repo, plan.primaryRow.revision);
  const missing = (
    await Promise.all(
      plan.primaryRow.files.map((selector) =>
        selectorProblems(snapshot, selector, { fs, evidenceFiles: plan.expectedFiles }),
      ),
    )
  ).flat();
  for (const file of missing) {
    try {
      await fs.lstat(path.join(snapshot, ...file.split("/")));
    } catch (error) {
      if (error.code === "ENOENT") continue;
      throw error;
    }
    throw new Error(`refusing to overwrite an existing unusable snapshot member: ${plan.primaryRow.repo}@${plan.primaryRow.revision}/${file}`);
  }
  if (!missing.length) {
    return { staged: false, hub, downloadedFiles: [] };
  }
  const args = [
    "download",
    plan.primaryRow.repo,
    ...missing,
    "--revision",
    plan.primaryRow.revision,
    "--cache-dir",
    hub,
  ];
  const downloadEnv = {
    ...scrubSecrets(env),
    HF_ENDPOINT: "https://huggingface.co",
    HF_HUB_OFFLINE: "0",
    HF_HUB_DISABLE_IMPLICIT_TOKEN: "1",
  };
  progress({
    phase: "stage_model",
    repo: plan.primaryRow.repo,
    revision: plan.primaryRow.revision,
    files: missing.length,
    hub,
  });
  if (runDownload) {
    await runDownload(args, downloadEnv);
  } else {
    const { firstAvailableHfCli } = await import("./measure-memory-catalog.mjs");
    const cli = await firstAvailableHfCli({ env: downloadEnv });
    fact(cli, "Hugging Face CLI (hf or huggingface-cli) is required for --stage-model");
    await execFile(cli, args, { env: downloadEnv, signal, timeout: 60 * 60_000, maxBuffer: 16 * 1024 * 1024 });
  }
  return { staged: true, hub, downloadedFiles: missing };
}

// ---- preflight, build, run, cleanup -------------------------------------------------------------
async function preflight(
  env,
  cfg,
  { platform = process.platform, arch = process.arch, toolVersion: checkToolVersion = toolVersion } = {},
) {
  validateAcceptancePlatform(cfg.backend, env, platform, arch);
  if (cfg.backend === "cuda") {
    for (const key of ["CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "SCENEWORKS_GPU_ID"]) {
      fact(env[key] === cfg.physicalGpu, `${key} must match physical GPU${cfg.physicalGpu}`);
    }
    fact(env.CUDA_DEVICE_ORDER === "PCI_BUS_ID", "CUDA_DEVICE_ORDER=PCI_BUS_ID required");
  }
  const [base, head] = await Promise.all([
    sideIdentity("base", cfg.baseDir, cfg.baseSha),
    sideIdentity("head", cfg.headDir, cfg.headSha),
  ]);
  fact(
    base.inferencePin && base.inferencePin === head.inferencePin,
    `base (${base.inferencePin}) and head (${head.inferencePin}) must pin the exact same inference revision`,
  );
  if (cfg.inferenceSha) {
    fact(
      head.inferencePin === cfg.inferenceSha,
      `inference pin ${head.inferencePin} differs from requested ${cfg.inferenceSha}`,
    );
  }
  if (cfg.backend === "mlx") {
    fact(
      base.pmetalSource && base.pmetalSource === head.pmetalSource,
      "base and head must pin the same pmetal-mlx-sys revision so one prebuilt MLX serves both builds",
    );
  }
  const tools = {
    cargo: await checkToolVersion("cargo", ["--version"]),
    node: await checkToolVersion(process.execPath, ["--version"]),
    git: await checkToolVersion("git", ["--version"]),
  };
  if (cfg.backend === "mlx") {
    tools.python312 = await checkToolVersion("python3.12", ["--version"]);
    fact(tools.python312.available, "python3.12 is required by the shared Metal execution lock");
  } else {
    tools.python = await checkToolVersion("python", ["--version"]);
    tools.nvidiaSmi = await checkToolVersion(nvidiaSmiPath(env, platform), [
      "-i",
      cfg.physicalGpu,
      "--query-gpu=index,uuid,name,memory.total",
      "--format=csv,noheader",
    ]);
    fact(tools.nvidiaSmi.available, `nvidia-smi cannot query physical GPU${cfg.physicalGpu}`);
  }
  await mkdir(cfg.work, { recursive: true });
  const workFreeBytes = await freeBytes(cfg.work);
  fact(
    workFreeBytes === null || workFreeBytes >= 20 * GIB,
    `only ${gib(workFreeBytes)} free for shared adapter target and evidence; at least 20 GiB required`,
  );
  const plan = await resolveProofPlan(cfg, { platform });
  return {
    base,
    head,
    inferencePin: head.inferencePin,
    tools,
    workFreeBytes,
    plan,
    device: {
      runnerName: env.RUNNER_NAME ?? null,
      platform,
      arch,
      totalMemoryBytes: os.totalmem(),
      physicalGpu: cfg.backend === "cuda" ? cfg.physicalGpu : null,
      nvidiaSmi: tools.nvidiaSmi?.version ?? null,
    },
  };
}

export function adapterBuildArgs(workflowBackend) {
  if (workflowBackend === "mlx") {
    return [
      "build",
      "--release",
      "--locked",
      "-p",
      "sceneworks-memory-adapter",
      "--features",
      "mlx",
      "--bin",
      "memory-mlx-adapter",
      "--message-format=json-render-diagnostics",
    ];
  }
  return [
    "build",
    "--release",
    "--locked",
    "-p",
    "sceneworks-memory-adapter",
    "--features",
    "candle",
    "--bin",
    "memory-candle-adapter",
    "--message-format=json-render-diagnostics",
  ];
}

async function buildAdapters(env, cfg, info) {
  const scratch = path.join(cfg.work, "scratch");
  const evidence = path.join(cfg.work, "evidence");
  await mkdir(scratch, { recursive: true });
  await mkdir(evidence, { recursive: true });

  const binName = cfg.backend === "mlx" ? "memory-mlx-adapter" : "memory-candle-adapter";
  const exe = process.platform === "win32" ? `${binName}.exe` : binName;
  const args = adapterBuildArgs(cfg.backend);
  const built = {};

  for (const label of ["base", "head"]) {
    const dir = label === "head" ? cfg.headDir : cfg.baseDir;
    const sha = label === "head" ? cfg.headSha : cfg.baseSha;
    const log = path.join(scratch, `adapter-build-${label}.jsonl`);
    const started = Date.now();
    // Each checkout builds into its own dev-host build slot (else cargo's default build folder);
    // the binary and its native libraries are copied out below, before the next build.
    const cargoEnv = cargoBuildEnv(dir, { env: scrubSecrets(env), windowsTarget: path.join(scratch, "target") }); // dev-host: allow-path Windows folder until SW-7254
    const target = cargoTargetDir(dir, { env: cargoEnv });

    if (label === "head" && built.base) {
      const { stdout } = await execFile(
        "cargo",
        ["metadata", "--locked", "--no-deps", "--format-version", "1"],
        { cwd: dir, env: cargoEnv, timeout: 5 * 60_000, maxBuffer: 64 * 1024 ** 2 },
      );
      const cleanArgs = sharedTargetWorkspaceCleanArgs(workspaceMemberPackageNames(JSON.parse(stdout)));
      const cleanLog = path.join(scratch, `adapter-clean-${label}.log`);
      const clean = await runLogged("cargo", cleanArgs, { cwd: dir, env: cargoEnv, log: cleanLog });
      if (clean.code !== 0) {
        await writeFile(path.join(evidence, `adapter-clean-${label}.tail.log`), await tail(cleanLog), "utf8");
        throw new Error(`${label} workspace clean failed (${JSON.stringify(clean)})`);
      }
    }

    progress({ phase: "build_start", side: label, bin: binName });
    const result = await runLogged("cargo", args, { cwd: dir, env: cargoEnv, log });
    if (result.code !== 0) {
      await writeFile(path.join(evidence, `adapter-build-${label}.tail.log`), await tail(log), "utf8");
      throw new Error(`${label} ${binName} release build failed (${JSON.stringify(result)}); see adapter-build-${label}.tail.log`);
    }
    fact(
      (await git(dir, "status", "--porcelain")) === "" && (await git(dir, "rev-parse", "HEAD")) === sha,
      `${label} build dirtied its checkout`,
    );

    let metallib = null;
    if (cfg.backend === "mlx") {
      const native = await bindMetallib({
        messages: log,
        lockFile: path.join(dir, "Cargo.lock"),
        targetRoot: target,
        temporaryRoot: scratch,
        consumer: "adapter",
        profile: "release",
        explicitOverride: env.PMETAL_METALLIB_PATH ?? "",
        explicitNativeDirectory: env.PMETAL_MLX_PREBUILT_DIR ?? "",
      });
      metallib = { path: native.path, sha256: native.sha256 };
    }

    const binDir = path.join(scratch, "bin", label);
    await mkdir(binDir, { recursive: true });
    for (const entry of await readdir(path.join(target, "release"), { withFileTypes: true })) {
      if (entry.isFile() && (entry.name === exe || /\.(dll|dylib|so)$/i.test(entry.name))) {
        await copyFile(path.join(target, "release", entry.name), path.join(binDir, entry.name));
      }
    }
    const binary = path.join(binDir, exe);
    const binarySha256 = await fileSha256(binary);
    built[label] = {
      binary,
      binarySha256,
      metallib,
      buildSeconds: (Date.now() - started) / 1000,
    };
    progress({ phase: "build_done", side: label, seconds: built[label].buildSeconds.toFixed(1) });
  }

  const manifest = {
    schemaVersion: PROOF_SCHEMA_VERSION,
    suite: MEMORY_ADAPTER_EQUIVALENCE_SUITE,
    baseSha: cfg.baseSha,
    headSha: cfg.headSha,
    inferencePin: info.inferencePin,
    backend: cfg.backend,
    built,
  };
  await writeFile(path.join(scratch, "adapter-build.json"), JSON.stringify(manifest, null, 2) + "\n", "utf8");
  return manifest;
}

export async function executePairedProof(env, cfg, info, signal, deps = {}) {
  const scratch = path.join(cfg.work, "scratch");
  const evidence = path.join(cfg.work, "evidence");
  const logsDir = path.join(evidence, "logs");
  await mkdir(logsDir, { recursive: true });

  fact(info.plan.weightsPresent, `proof snapshot is absent from all configured hubs (${cfg.hubs.join(", ")})`);
  if (cfg.backend === "cuda" && env.GITHUB_ACTIONS === "true") {
    fact(
      /^\d+$/.test(env.SW_CI_CUDA_EXECUTION_ACTIVE ?? ""),
      "Windows CUDA equivalence proof must run inside scripts/ci/windows_cuda_execution.py",
    );
  }

  const buildManifest = JSON.parse(await readFile(path.join(scratch, "adapter-build.json"), "utf8"));
  fact(
    buildManifest.baseSha === cfg.baseSha
      && buildManifest.headSha === cfg.headSha
      && buildManifest.backend === cfg.backend
      && buildManifest.inferencePin === info.inferencePin,
    "adapter-build.json belongs to a different base/head/backend/inferencePin",
  );
  const { built } = buildManifest;
  for (const side of ["base", "head"]) {
    fact(
      (await fileSha256(built[side].binary)) === built[side].binarySha256,
      `${side} adapter binary changed since build`,
    );
  }

  const childEnvFor = (side) =>
    buildAdapterChildEnv(env, {
      workflowBackend: cfg.backend,
      physicalGpu: cfg.physicalGpu,
      hub: info.plan.artifact.hubRoot,
      route: cfg.route,
      repository: info.plan.artifact.repository,
      revision: info.plan.artifact.resolvedRevision,
      weightsRoot: info.plan.artifact.weightsRoot,
      metallib: built[side].metallib?.path ?? null,
    });

  const repos = [...info.plan.rows.required, ...info.plan.rows.optional];
  const hubBefore = await hubFingerprint(info.plan.artifact.hubRoot, repos);

  // Step 1: Execute `{"action":"probe"}` on BOTH base and head.
  const probeStdin = canonicalJson({ action: "probe" });
  progress({ phase: "probe_start" });
  const baseProbeExec = await invokeAdapterBinary({
    binary: built.base.binary,
    stdinJson: probeStdin,
    env: childEnvFor("base"),
    cwd: cfg.baseDir,
    timeoutMs: 60_000,
    signal,
  });
  const headProbeExec = await invokeAdapterBinary({
    binary: built.head.binary,
    stdinJson: probeStdin,
    env: childEnvFor("head"),
    cwd: cfg.headDir,
    timeoutMs: 60_000,
    signal,
  });
  await Promise.all([
    writeFile(path.join(logsDir, "base-probe.stdout.json"), baseProbeExec.stdout, "utf8"),
    writeFile(path.join(logsDir, "base-probe.stderr.log"), baseProbeExec.stderr, "utf8"),
    writeFile(path.join(logsDir, "head-probe.stdout.json"), headProbeExec.stdout, "utf8"),
    writeFile(path.join(logsDir, "head-probe.stderr.log"), headProbeExec.stderr, "utf8"),
  ]);
  fact(baseProbeExec.exitCode === 0, `base probe failed (exit=${baseProbeExec.exitCode}): ${baseProbeExec.stderr.slice(0, 500)}`);
  fact(headProbeExec.exitCode === 0, `head probe failed (exit=${headProbeExec.exitCode}): ${headProbeExec.stderr.slice(0, 500)}`);
  const baseProbe = JSON.parse(baseProbeExec.stdout);
  const headProbe = JSON.parse(headProbeExec.stdout);
  const probeComparison = compareProbeResponses({
    workflowBackend: cfg.backend,
    provider: cfg.route.provider,
    baseProbe,
    headProbe,
  });

  // Step 2: Freeze the exact stdin JSON and write comparison-contract.json BEFORE the first render.
  const frozenRunRequest = buildFrozenRunRequest({
    planned: info.plan.planned,
    hardware: headProbe.hardware,
    baseSha: cfg.baseSha,
    headSha: cfg.headSha,
    inferencePin: info.inferencePin,
    repository: info.plan.artifact.repository,
    resolvedRevision: info.plan.artifact.resolvedRevision,
    variant: info.plan.artifact.variant,
    weightsRoot: info.plan.artifact.weightsRoot,
  });
  const frozenRunJson = canonicalJson(frozenRunRequest);
  const refusalSpecs = buildRefusalRequests(frozenRunRequest);
  const contract = buildComparisonContract({
    cfg,
    planned: info.plan.planned,
    artifact: info.plan.artifact,
    inferencePin: info.inferencePin,
    baseBinarySha256: built.base.binarySha256,
    headBinarySha256: built.head.binarySha256,
    device: { ...info.device, probedHardware: headProbe.hardware },
    frozenRequestJson: frozenRunJson,
    refusalProbes: refusalSpecs,
  });
  await writeFile(
    path.join(evidence, "comparison-contract.json"),
    JSON.stringify(contract, null, 2) + "\n",
    "utf8",
  );
  progress({
    phase: "contract_frozen",
    route: contract.route,
    request_sha256: contract.frozenRequestSha256.slice(0, 12),
    stated_min: contract.statedDurationMinutes,
  });

  // Step 3: Run BOTH base then head with the EXACT SAME frozen stdin JSON.
  // On Windows CUDA, sample the pre-base GPU baseline before `baseRunExec` and wait for WDDM
  // VRAM to drain and settle within <= 64 MiB spread and <= 64 MiB of baseline before starting
  // `headRunExec` (whose `VramProbe::assert_stable_idle` panics if max - min > 64 MiB).
  const sampleVram = deps.sampleCudaVramWindow ?? sampleCudaVramWindow;
  const waitVramSettle = deps.waitForCudaVramSettle ?? waitForCudaVramSettle;
  const cudaTargetGpu = cfg.backend === "cuda" ? resolveCudaTargetGpu(env, cfg) : null;
  let preBaseVram = null;
  let cudaVramSettle = null;
  if (cfg.backend === "cuda") {
    progress({ phase: "cuda_vram_baseline_start", gpu: cudaTargetGpu });
    preBaseVram = await sampleVram({ gpu: cudaTargetGpu, env, signal });
    progress({
      phase: "cuda_vram_baseline_done",
      gpu: cudaTargetGpu,
      median_mib: preBaseVram.medianMib,
      max_mib: preBaseVram.maxMib,
      spread_mib: preBaseVram.spreadMib,
    });
  }

  const timeoutMs = cfg.route.perArmTimeoutMinutes[cfg.backend] * 60_000;
  progress({ phase: "run_base_start", timeout_min: cfg.route.perArmTimeoutMinutes[cfg.backend] });
  const baseRunExec = await invokeAdapterBinary({
    binary: built.base.binary,
    stdinJson: frozenRunJson,
    env: childEnvFor("base"),
    cwd: cfg.baseDir,
    timeoutMs,
    signal,
  });
  await Promise.all([
    writeFile(path.join(logsDir, "base-run.stdout.json"), baseRunExec.stdout, "utf8"),
    writeFile(path.join(logsDir, "base-run.stderr.log"), baseRunExec.stderr, "utf8"),
  ]);
  progress({ phase: "run_base_done", exit: baseRunExec.exitCode, seconds: baseRunExec.durationSeconds.toFixed(1) });

  if (cfg.backend === "cuda") {
    progress({
      phase: "cuda_vram_settle_wait_start",
      gpu: cudaTargetGpu,
      baseline_median_mib: preBaseVram.medianMib,
      baseline_max_mib: preBaseVram.maxMib,
    });
    try {
      cudaVramSettle = await waitVramSettle({
        baseline: preBaseVram,
        gpu: cudaTargetGpu,
        env,
        signal,
      });
    } catch (error) {
      error.contract ??= contract;
      error.probe ??= probeComparison;
      throw error;
    }
  }

  progress({ phase: "run_head_start", timeout_min: cfg.route.perArmTimeoutMinutes[cfg.backend] });
  const headRunExec = await invokeAdapterBinary({
    binary: built.head.binary,
    stdinJson: frozenRunJson,
    env: childEnvFor("head"),
    cwd: cfg.headDir,
    timeoutMs,
    signal,
  });
  await Promise.all([
    writeFile(path.join(logsDir, "head-run.stdout.json"), headRunExec.stdout, "utf8"),
    writeFile(path.join(logsDir, "head-run.stderr.log"), headRunExec.stderr, "utf8"),
  ]);
  progress({ phase: "run_head_done", exit: headRunExec.exitCode, seconds: headRunExec.durationSeconds.toFixed(1) });

  // Step 4: Metadata-only refusal parity probes on BOTH base and head.
  const refusalExecs = [];
  for (const spec of refusalSpecs) {
    const refusalJson = canonicalJson(spec.request);
    const [baseRefusal, headRefusal] = await Promise.all([
      invokeAdapterBinary({
        binary: built.base.binary,
        stdinJson: refusalJson,
        env: childEnvFor("base"),
        cwd: cfg.baseDir,
        timeoutMs: 30_000,
        signal,
      }),
      invokeAdapterBinary({
        binary: built.head.binary,
        stdinJson: refusalJson,
        env: childEnvFor("head"),
        cwd: cfg.headDir,
        timeoutMs: 30_000,
        signal,
      }),
    ]);
    await Promise.all([
      writeFile(path.join(logsDir, `base-refusal-${spec.name}.stderr.log`), baseRefusal.stderr, "utf8"),
      writeFile(path.join(logsDir, `head-refusal-${spec.name}.stderr.log`), headRefusal.stderr, "utf8"),
    ]);
    refusalExecs.push({ ...spec, base: baseRefusal, head: headRefusal });
  }
  const refusals = compareRefusalResults(refusalExecs);

  // Step 5: Verify hub immutability and compare outputs.
  const hubAfter = await hubFingerprint(info.plan.artifact.hubRoot, repos);
  const hubChanged = JSON.stringify(hubBefore.repos) !== JSON.stringify(hubAfter.repos);
  const hubMutation = {
    changed: hubChanged,
    diff: hubChanged ? diffObjects(hubBefore.repos, hubAfter.repos, 200) : { count: 0, entries: [], truncated: false },
  };

  const failures = [...probeComparison.failures, ...refusals.failures];
  if (hubChanged) failures.push(`model hub snapshot mutated during proof (${hubMutation.diff.count} change(s))`);

  let baseFragment = null;
  let headFragment = null;
  if (baseRunExec.exitCode !== 0 || baseRunExec.timedOut) {
    failures.push(`base run failed (exit=${baseRunExec.exitCode}, timedOut=${baseRunExec.timedOut}): ${baseRunExec.stderr.slice(0, 500)}`);
  } else {
    try { baseFragment = JSON.parse(baseRunExec.stdout); } catch (error) {
      failures.push(`base run stdout is not valid JSON: ${error.message}`);
    }
  }
  if (headRunExec.exitCode !== 0 || headRunExec.timedOut) {
    failures.push(`head run failed (exit=${headRunExec.exitCode}, timedOut=${headRunExec.timedOut}): ${headRunExec.stderr.slice(0, 500)}`);
  } else {
    try { headFragment = JSON.parse(headRunExec.stdout); } catch (error) {
      failures.push(`head run stdout is not valid JSON: ${error.message}`);
    }
  }

  let comparison = null;
  if (baseFragment && headFragment) {
    comparison = compareRunFragments({
      contract,
      planned: info.plan.planned,
      hardware: headProbe.hardware,
      baseFragment,
      headFragment,
    });
    failures.push(...comparison.failures);
  }

  return {
    contract,
    probe: probeComparison,
    cudaVramSettle,
    runs: {
      base: {
        exitCode: baseRunExec.exitCode,
        signal: baseRunExec.signal,
        timedOut: baseRunExec.timedOut,
        durationSeconds: baseRunExec.durationSeconds,
      },
      head: {
        exitCode: headRunExec.exitCode,
        signal: headRunExec.signal,
        timedOut: headRunExec.timedOut,
        durationSeconds: headRunExec.durationSeconds,
      },
    },
    comparison,
    refusals,
    hubMutation,
    failures,
  };
}

async function cleanup(env, cfg) {
  const allowedRoots = [env.RUNNER_TEMP, env.GITHUB_WORKSPACE].filter(Boolean);
  fact(allowedRoots.length > 0, "--cleanup requires RUNNER_TEMP or GITHUB_WORKSPACE");
  const protectedRoots = [...cfg.hubs, ...defaultHubs(cfg.backend, env)];
  let failed = 0;
  for (const target of [cfg.work, cfg.baseDir, cfg.headDir]) {
    try {
      const result = await removeScratch(target, { allowedRoots, protectedRoots });
      progress({ phase: "cleanup", target, removed: result.removed });
    } catch (error) {
      failed += 1;
      progress({ phase: "cleanup_failed", target, reason: error.message });
    }
  }
  return failed ? 1 : 0;
}

export async function main(argv = process.argv.slice(2), env = process.env, deps = {}) {
  const modes = {
    "--preflight-only": "preflight",
    "--stage-model": "stage-model",
    "--build-only": "build",
    "--run": "run",
    "--cleanup": "cleanup",
  };
  fact(
    argv.length === 1 && modes[argv[0]],
    "exactly one of --preflight-only, --stage-model, --build-only, --run, --cleanup is required",
  );
  const mode = modes[argv[0]];
  const platform = deps.platform ?? process.platform;
  const arch = deps.arch ?? process.arch;
  const checkToolVersion = deps.toolVersion ?? toolVersion;
  const cfg = resolveEquivalenceConfig(env, { platform });
  if (mode === "cleanup") return cleanup(env, cfg);

  const startedAt = new Date().toISOString();
  const evidenceDir = path.join(cfg.work, "evidence");
  await mkdir(evidenceDir, { recursive: true });
  const controller = new AbortController();
  const onSignal = () => controller.abort(new Error("memory-adapter-equivalence interrupted by signal"));
  process.once("SIGTERM", onSignal);
  process.once("SIGINT", onSignal);

  const receipt = {
    schemaVersion: PROOF_SCHEMA_VERSION,
    suite: MEMORY_ADAPTER_EQUIVALENCE_SUITE,
    story: PROOF_STORY,
    decision: PROOF_DECISION,
    mode,
    status: "running",
    exitCode: 1,
    startedAt,
    finishedAt: null,
    contract: null,
    failures: [],
  };

  try {
    progress({ phase: "started", mode, backend: cfg.backend, route: cfg.routeId });
    const info = await preflight(env, cfg, { platform, arch, toolVersion: checkToolVersion });

    if (mode === "stage-model") {
      receipt.staging = await stageProofModel(env, cfg, info.plan, { signal: controller.signal });
      const rechecked = await resolveProofPlan(cfg, { platform });
      fact(rechecked.weightsPresent, `snapshot for ${cfg.routeId} is still incomplete after --stage-model`);
      receipt.contract = buildComparisonContract({
        cfg,
        planned: rechecked.planned,
        artifact: rechecked.artifact,
        inferencePin: info.inferencePin,
        device: info.device,
      });
      receipt.status = "passed";
      receipt.exitCode = 0;
      await writeFile(path.join(evidenceDir, "stage-model.json"), JSON.stringify(receipt, null, 2) + "\n", "utf8");
      return 0;
    }

    if (mode === "preflight") {
      receipt.contract = buildComparisonContract({
        cfg,
        planned: info.plan.planned,
        artifact: info.plan.artifact,
        inferencePin: info.inferencePin,
        device: info.device,
      });
      receipt.preflight = {
        weightsPresent: info.plan.weightsPresent,
        downloadMissingReady: cfg.downloadMissing || cfg.preflightOnlyDispatch,
        hubChecks: info.plan.checks,
        expectedFileCount: info.plan.expectedFiles.length,
        tools: info.tools,
        workFreeBytes: info.workFreeBytes,
      };
      // When dispatched for real execution (`preflight_only=false`), fail closed before building
      // if weights are absent; pure preflight dispatches report staging readiness cleanly.
      if (!cfg.preflightOnlyDispatch && !info.plan.weightsPresent) {
        throw new Error(
          `weights for ${cfg.routeId} are absent from all hubs (${cfg.hubs.join(", ")}); pass download_missing=true to stage the manifest-pinned public snapshot`,
        );
      }
      receipt.status = "passed";
      receipt.exitCode = 0;
      await writeFile(
        path.join(evidenceDir, "comparison-contract.json"),
        JSON.stringify(receipt.contract, null, 2) + "\n",
        "utf8",
      );
      await writeFile(path.join(evidenceDir, "preflight.json"), JSON.stringify(receipt, null, 2) + "\n", "utf8");
      return 0;
    }

    if (mode === "build") {
      const built = await buildAdapters(env, cfg, info);
      receipt.contract = buildComparisonContract({
        cfg,
        planned: info.plan.planned,
        artifact: info.plan.artifact,
        inferencePin: info.inferencePin,
        baseBinarySha256: built.built.base.binarySha256,
        headBinarySha256: built.built.head.binarySha256,
        device: info.device,
      });
      receipt.build = built;
      receipt.status = "passed";
      receipt.exitCode = 0;
      await writeFile(path.join(evidenceDir, "build.json"), JSON.stringify(receipt, null, 2) + "\n", "utf8");
      return 0;
    }

    const result = await executePairedProof(env, cfg, info, controller.signal, deps);
    Object.assign(receipt, result);
    receipt.status = result.failures.length === 0 ? "passed" : "failed";
    receipt.exitCode = result.failures.length === 0 ? 0 : 1;
  } catch (error) {
    receipt.status = "failed";
    receipt.fatal = error.message;
    if (error.contract) receipt.contract = error.contract;
    if (error.probe) receipt.probe = error.probe;
    if (error.cudaVramSettle) receipt.cudaVramSettle = error.cudaVramSettle;
    receipt.failures = [...(receipt.failures ?? []), error.message];
    receipt.exitCode = 1;
  } finally {
    process.removeListener("SIGTERM", onSignal);
    process.removeListener("SIGINT", onSignal);
    receipt.finishedAt = new Date().toISOString();
    if (mode === "run" || receipt.exitCode !== 0) {
      await writeFile(
        path.join(evidenceDir, "equivalence-proof-receipt.json"),
        JSON.stringify(receipt, null, 2) + "\n",
        "utf8",
      ).catch(() => {});
      if (receipt.contract) {
        const md = renderEquivalenceSummary(receipt);
        await writeFile(path.join(evidenceDir, "equivalence-proof-summary.md"), md, "utf8").catch(() => {});
        process.stdout.write(md);
      }
    }
  }
  return receipt.exitCode;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().then((code) => { process.exitCode = code; }).catch((error) => {
    process.stderr.write(`${error.stack ?? error.message}\n`);
    process.exitCode = 1;
  });
}
