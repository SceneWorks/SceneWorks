import assert from "node:assert/strict";
import { mkdtemp, mkdir, open, readdir, writeFile, readFile, stat, rm, symlink, realpath } from "node:fs/promises";
import { execFile, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { promisify } from "node:util";
import { homedir, tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { rustFacadeSource, rustFacadeSources } from "./lib/rust-facade-source.mjs";
import { pathToFileURL } from "node:url";

import {
  BACKEND_TIER_OVERRIDES,
  MEMORY_ROUTE_POLICY_PATH,
  OUT_OF_CATALOG_VIDEO_MODELS,
  ROUTE_POLICY_PATH,
  SGA_CAPABILITY_PATHS,
  loadMemoryCatalog,
  deriveTiers,
  reconcileCalibrationPlan,
  calibrationInventory,
  calibrationEndpointKeys,
  calibrationCatalogCells,
} from "./lib/memory-catalog.mjs";
import { routedLanes } from "./check-tier-integrity.mjs";
import { adapterCapturableProviders } from "./stale-lane-report.mjs";
import { hashArtifactInventory } from "./hash-artifact-inventory.mjs";
import { validateFlux3AnchorPrerequisites } from "./lib/flux3-resource-contract.mjs";

test("a current loader digest cannot mark an incomplete or different optimized composition as captured", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-endpoint-currency-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(path.join(root, "config"), { recursive: true });
  const key = "base:bf16:mlx:optimized";
  const digest = "a".repeat(64);
  const row = { provider: "base", mode: "text_to_image", overlay: "none", loadShape: "deferred_materialization", calibrationFingerprint: "identity", geometry: { width: 512, height: 512, batch: 1, frames: 1 }, strategy: { rung: "bounded_attention", engagedRungs: ["resident", "staged_residency", "bounded_attention"], parameters: { stageResidency: true, attentionChunkSize: 67108864 } } };
  const anchor = { modelId: "base", tier: "bf16", backend: "mlx", regime: "optimized", anchorRole: "optimized", source: { path: "evidence.json", recordId: "record", loaderClosureDigest: digest } };
  const evidence = { id: "record", backend: "mlx", calibrationFingerprint: row.calibrationFingerprint, loadShape: row.loadShape, target: { provider: row.provider, mode: row.mode, overlay: row.overlay, geometry: row.geometry }, strategy: row.strategy };
  await writeFile(path.join(root, PLAN_PATH), JSON.stringify({ anchors: { [key]: row } }));
  await writeFile(path.join(root, ANCHOR_LOADER_CONFIG_PATH), JSON.stringify({ models: { "base:mlx": { digest } } }));
  await writeFile(path.join(root, "evidence.json"), JSON.stringify({ records: [evidence] }));
  await writeFile(path.join(root, ANCHOR_STORE_PATH), JSON.stringify({ regimeAnchors: [anchor] }));
  assert.equal((await readRegimeAnchorCurrency(root)).get(key), true);
  await writeFile(path.join(root, ANCHOR_STORE_PATH), JSON.stringify({ regimeAnchors: [{ ...anchor, anchorRole: "interim" }] }));
  assert.equal((await readRegimeAnchorCurrency(root)).get(key), false);
  await writeFile(path.join(root, ANCHOR_STORE_PATH), JSON.stringify({ regimeAnchors: [anchor] }));
  await writeFile(path.join(root, "evidence.json"), JSON.stringify({ records: [{ ...evidence, strategy: { ...evidence.strategy, parameters: { stageResidency: true, attentionChunkSize: 134217728 } } }] }));
  assert.equal((await readRegimeAnchorCurrency(root)).get(key), false);
});

test("calibration reconciliation detects omitted untiered and converted quants and checkpoint-only duplicate schedules", () => {
  const base = { id: "base", family: "f", modality: "image", backends: ["mlx"], axes: { mlx: { tiers: ["default", "q4"] } }, resolvedRoutes: { mlx: "base" } };
  const child = { ...base, id: "fine_tune", calibrationParent: { modelId: "base" } };
  const catalog = { models: [base, child], manifest: { models: [base, child] }, specs: {}, calibrationParents: { fine_tune: child.calibrationParent } };
  const valid = { anchors: { "base:default:mlx": {}, "base:q4:mlx": {} } };
  assert.deepEqual(reconcileCalibrationPlan(catalog, valid).errors, []);
  const omitted = reconcileCalibrationPlan(catalog, { anchors: { "base:q4:mlx": {} } });
  assert.ok(omitted.errors.some((error) => error.key === "base:default:mlx" && error.status === "missing_plan_anchor"));
  const missingClosure = reconcileCalibrationPlan({ ...catalog, anchorClosures: {}, providerClosures: {} }, valid);
  assert.ok(missingClosure.errors.some((error) => error.key === "base:q4:mlx" && error.status === "lane_undeclared"));
  assert.ok(missingClosure.errors.some((error) => error.key === "base:q4:mlx" && error.status === "provider_undeclared"));
  const duplicate = reconcileCalibrationPlan(catalog, { anchors: { ...valid.anchors, "fine_tune:q4:mlx": {}, "base:q4:candle": {} } });
  assert.ok(duplicate.errors.some((error) => error.status === "duplicate_calibration"));
  assert.ok(duplicate.errors.some((error) => error.status === "unsupported_plan_cell"));
  const ambiguous = reconcileCalibrationPlan({ ...catalog, models: [base, { ...child, calibrationParent: undefined }] }, valid);
  assert.ok(ambiguous.errors.some((error) => error.status === "ambiguous_calibration_route"));
  const unresolved = calibrationInventory(catalog, valid, { anchors: [], regimeAnchors: [] });
  assert.ok(unresolved.models.find((model) => model.modelId === "fine_tune").cells.every((cell) => !cell.resident && !cell.optimized));
  const endpointCatalog = { ...catalog, defaultStrategy: { lanes: { mlx: { rung: "resident" } } } };
  assert.ok(reconcileCalibrationPlan(endpointCatalog, valid).errors.some(error => error.key === "base:q4:mlx" && error.status === "missing_optimized_endpoint"));
  const complete = { anchors: {
    "base:default:mlx": { residentOnly: true },
    "base:q4:mlx": {},
    "base:q4:mlx:optimized": { strategy: { rung: "bounded_attention" } },
  } };
  assert.deepEqual(reconcileCalibrationPlan(endpointCatalog, complete).errors, []);
  assert.deepEqual(calibrationEndpointKeys(endpointCatalog, complete, "mlx"), ["base:default:mlx", "base:q4:mlx", "base:q4:mlx:optimized"]);
  const noBaseline = { anchors: { ...complete.anchors, "base:q4:mlx": { strategy: { rung: "staged_residency" } } } };
  assert.ok(reconcileCalibrationPlan(endpointCatalog, noBaseline).errors.some(error => error.key === "base:q4:mlx" && error.status === "missing_resident_endpoint"));
  const historical = { anchors: { ...noBaseline.anchors, "base:q4:mlx:resident": { strategy: { rung: "resident" } }, "base:q4:mlx:resident_large": {}, "base:q4:mlx:lora": {} } };
  assert.deepEqual(calibrationEndpointKeys(endpointCatalog, historical, "mlx"), ["base:default:mlx", "base:q4:mlx:optimized", "base:q4:mlx:resident"]);
  const converted = { id: "new_anima", downloads: [{ repo: "example", platforms: ["macos"] }], mlx: { requiresConversion: true, converter: "anima_quant" } };
  assert.deepEqual(deriveTiers(converted, "mlx", "new_anima"), ["bf16", "q4", "q8"]);
  const coRequisite = { id: "video", downloads: [{ variant: "q4", platforms: ["windows"] }, { variant: "bf16", platforms: ["macos"] }, { coRequisite: true }] };
  assert.deepEqual(deriveTiers(coRequisite, "candle", "video"), ["q4"]);
});
import {
  ROOT,
  ADAPTER_LIB_PATH,
  MANIFEST_PATH,
  PLAN_PATH,
  PACKAGED_SOURCES_PATH,
  PROVIDER_FAMILIES,
  FLUX3_REPOSITORY,
  FLUX3_REVISION,
  FLUX3_BASE_REPOSITORY,
  FLUX3_BASE_REVISION,
  flux3Conversion,
  hashAnchorInventory,
  SDXL_COMPONENTS,
  SDXL_TIER_MAIN_TENSORS,
  providerFamily,
  anchorParts,
  anchorSlug,
  provisionIdentityBundles,
  provisionSdxlCampaign,
  appendPackagedSource,
  rustfmtMaxWidth,
  writePackagedSource,
  RUSTFMT_EDITION,
  capturedInCampaign,
  classifyAnchor,
  provisionIdeogram46Campaign,
  validateCampaignPlan,
  applyArtifactPreflightFailures,
  validateCanonicalCampaignPlan,
  requiredComponentsFor,
  artifactRootSuffix,
  incompleteTierWeights,
  validateSafetensorsHeader,
  corruptSafetensorsInTree,
  unlinkCorruptSafetensors,
  compiledInferencePin,
  familyFor,
  hubRoots,
  failureReason,
  withoutTrailingLiteral,
  stderrTail,
  FAILURE_REASON_LIMIT,
  extractSeedingNewAnchors,
  SEED_DIGEST,
  SENSENOVA_DISTILL_MERGED_MARKER,
  measureAnchor,
  parseArgs,
  providerCommand,
  planRun,
  readManifestModels,
  readPlan,
  snapshotPath,
  tierDownload,
  candleTwinRepo,
  familyArtifact,
  resolveArtifactRoot,
  parseSdxlRoutes,
  readSdxlCandleRoutes,
  sdxlCandleRouteDrift,
  parseDeclaredStrategySupport,
  RuntimeDependentStrategySupport,
  readDeclaredStrategySupport,
  compatibilityDefaultSupport,
  readCompatibilityDefaultSupport,
  SUPRA2_COMPONENTS,
  SUPRA2_REPOSITORY,
  SUPRA2_SOURCE_FILES,
  SDXL_ROUTES_PATH,
  SDXL_ROUTES_UNCHECKED,
  parseWanMlxSealedProviders,
  readWanMlxSealedProviders,
  wanMlxSealGap,
  WAN_MLX_LOADER_PATH,
  WAN_MLX_SEAL_UNCHECKED,
  WATCHDOG,
  LTX_Q4_F305_CRASH_FOOTPRINT_BYTES,
  UNIFIED_RESERVE_BYTES,
  guardsCapture,
  probeAdapter,
  watchdogCeilings,
  watchdogGuard,
  watchdogHardStop,
  watchdogPeakFootprint,
  runtimeBudgetStopSeconds,
  RUNTIME_BUDGET_STOP_PATTERN,
  PROBE_BUDGET_MARGIN,
  PROBE_BUDGET_MINUTES,
  VIDEO_RENDER_LOWER_BOUND_SECONDS,
  VIDEO_RENDER_WITNESSES_SECONDS,
  IMAGE_CAPTURE_WITNESSES_SECONDS,
  WITNESSED_CAPTURE_SECONDS,
  laneWitnessesByBackend,
  measuredFootprintBound,
  FOOTPRINT_BOUND_STOP_PATTERN,
  parseProbeBudgetMinutes,
  probeBudgetMinutes,
  probeLane,
  probeTimeoutMs,
  stopProcessTree,
  ADAPTER_PROBE_TIMEOUT_SECONDS,
  RUNNER_BACKSTOP_GRACE_SECONDS,
  RUNNER_STOP_GRACE_SECONDS,
  runtimeBudgetExceededReason,
  METAL_REFUSAL,
  ARTIFACT_UNSUPPORTED,
  artifactUnsupported,
  MINIMAX_UPSTREAM_ROOT_FILES,
  MINIMAX_TEXT_ENCODER_CONFIG,
  MINIMAX_TEXT_ENCODER_FILES,
  MINIMAX_TIER_DIT_FILES,
  requiredFilesFor,
  QWEN_EDIT_LIGHTNING_LORA,
  MINIMAX_H3_IMAGE_COMMUNITY_LORA,
  sideArtifactFor,
  recordAnchorKey,
  readRegimeAnchorCurrency,
  dryRunCompositionLine,
  LTX25_REPOSITORY,
  LTX_2_3_REPOSITORY,
  LTX25_DEV_REFINEMENT_LORA,
  LTX25_ENHANCER_DIR,
  INSTANTID_IDENTITY_BUNDLE_FILES,
  INSTANTID_CONTROLNET_WEIGHT_FILE,
  ANCHOR_STORE_PATH,
  ANCHOR_LOADER_CONFIG_PATH,
  DOCKERFILE_PATH,
  DOCKERFILE_EMBED_ANCHOR,
  insertEvidenceCopy,
  receiptDisposition,
  assertStageable,
  MAX_STAGED_FILE_BYTES,
  readExceededBounds,
  readTaskRouteCurrency,
  readTaskRouteEvidence,
  PROVIDER_CLOSURE_CONFIG_PATH,
  anchorDownloadTargets,
  hfDownloadArgv,
  hfDownloadArgvs,
  HF_DOTFILE_EXCLUDES,
  fetchAnchorSnapshots,
  hubGlobRegExp,
  HF_FETCH_BACKOFF_MS,
  hubFailureIsTransient,
  tierDownloadRows,
  manifestPlatform,
  HF_CLI_CANDIDATES,
  EMPTY_SNAPSHOT_PREFIX,
  directoryHasFiles,
  missingIndexedShards,
  SAFETENSORS_INDEX_PATTERN,
  inventoryUnusableReason,
  firstAvailableHfCli,
  DOWNLOAD_UNAVAILABLE_REASON,
  CONTAMINATION_ABORT_STREAK,
  contaminationPids,
  gpuComputeProcesses,
  nameContaminatingProcesses,
  contaminatedHostHalt,
  CO_TENANT_ATTEMPTS, CO_TENANT_MAX_SHIFT_MIB, CO_TENANT_SETTLE_MS, coTenantGpu, coTenantShift, sampleCardBaseline, settledCardBaseline,
  coTenantActivity, monitorCoTenants, parsePmon,
  CO_TENANT_RESERVE_MIB, CO_TENANT_UNKNOWN_REQUIREMENT_MAX_USED_MIB, CO_TENANT_ADMISSION_WAIT_MS, cardCensus, captureRequirement,
  coTenantAdmission, admitCard, coTenantCensusRecord, recordCoTenantCensus, coTenantIsActive, mibReading,
  walkAnchors,
} from "./measure-memory-catalog.mjs";

test("Ideogram 4.6 named CUDA tiers bind both exact snapshots and exclude the dense transformer", async t => {
  const hub = await mkdtemp(path.join(tmpdir(), "ideogram46-anchor-"));
  t.after(() => rm(hub, { recursive: true, force: true }));
  const modelId = "ideogram_4_6_dev";
  const original = {
    variant: "bf16", repo: "test/ideogram46-dev", revision: "1".repeat(40),
    files: ["tokenizer.json", "transformer.safetensors"], platforms: ["macos", "windows", "linux"],
  };
  const companion = {
    ...original, variant: "nf4", coRequisite: true, files: ["tokenizer.json"],
  };
  const publisher = {
    variant: "nf4", repo: "test/ideogram46-nf4", revision: "2".repeat(40),
    files: ["nf4.safetensors"], platforms: ["windows", "linux"],
  };
  const models = [{ id: modelId, downloads: [original, companion, publisher] }];
  const makeFile = async (entry, filename, data) => {
    const root = snapshotPath(hub, entry.repo, entry.revision);
    await mkdir(root, { recursive: true });
    await writeFile(path.join(root, filename), data);
  };
  await makeFile(companion, "tokenizer.json", "synthetic shared source");
  assert.throws(() => anchorParts("ideogram_4:nf4:candle"));
  assert.throws(() => anchorParts(`${modelId}:nf4:mlx`));
  const key = `${modelId}:nf4:candle`;
  const context = {
    models, backend: "candle", hubs: [hub], current: new Map(),
    captured: new Map(), declaredLanes: new Set([`${modelId}:candle`]),
    declaredProviders: new Set([`candle:${modelId}`]),
  };
  const planned = { provider: modelId, overlay: "none" };
  assert.equal((await classifyAnchor(key, planned, context)).status, "weights_missing");
  await makeFile(publisher, "nf4.safetensors", "synthetic named component");
  const row = await classifyAnchor(key, planned, context);
  assert.equal(row.status, "runnable", row.reason);
  assert.equal(row.env.SCENEWORKS_ADAPTER_COMPONENT_IDEOGRAM_4_6_NF4_SNAPSHOT, row.tierRoot);
  const before = await hashAnchorInventory(row);
  assert.equal(before.files, 2);
  await makeFile(original, "transformer.safetensors", "synthetic unused dense weight");
  assert.equal((await hashAnchorInventory(row)).sha256, before.sha256);
  await makeFile(companion, "tokenizer.json", "changed shared source");
  assert.notEqual((await hashAnchorInventory(row)).sha256, before.sha256);
  assert.deepEqual(anchorDownloadTargets(row, models).targets.map(target => target.include),
    [companion.files, publisher.files]);
});

test("Ideogram 4.6 affine preparation derives once per tier and binds the verified pack", async t => {
  const storage = await mkdtemp(path.join(tmpdir(), "ideogram46-campaign-"));
  t.after(() => rm(storage, { recursive: true, force: true }));
  const hub = path.join(storage, "hub");
  const workDir = path.join(storage, "evidence");
  const modelId = "ideogram_4_6_dev";
  const base = { variant: "bf16", repo: "test/ideogram46", revision: "1".repeat(40), files: ["model.json"] };
  const expected = "synthetic verified pack manifest";
  const affine = {
    ...base, variant: "q4",
    localDerivation: {
      fromVariant: "bf16", conversion: "ideogram-4-6-affine-cpu-g64-v1-q4",
      weightsFile: "ideogram-affine-pack.json", weightsBytes: Buffer.byteLength(expected),
      weightsSha256: createHash("sha256").update(expected).digest("hex"),
    },
  };
  const stock = snapshotPath(hub, base.repo, base.revision);
  await mkdir(stock, { recursive: true });
  await mkdir(workDir);
  await writeFile(path.join(stock, "model.json"), "synthetic BF16 data");
  const key = `${modelId}:q4:mlx`;
  const context = {
    models: [{ id: modelId, downloads: [base, affine] }], backend: "mlx", hubs: [hub],
    current: new Map(), captured: new Map(), declaredLanes: new Set([`${modelId}:mlx`]),
    declaredProviders: new Set([`mlx:${modelId}`]),
  };
  const planned = { provider: modelId, overlay: "none" };
  const row = await classifyAnchor(key, planned, context);
  assert.equal(row.status, "weights_missing");
  assert.deepEqual(row.affineProvision, { tier: "q4", source: stock });
  const args = { downloadMissing: false, workDir, adapter: "/ignored/mock-adapter" };
  let calls = 0;
  const invoke = async (_binary, _argv, { input }) => {
    calls += 1;
    const request = JSON.parse(input);
    assert.equal(request.action, "provision_ideogram46_affine");
    assert.equal(request.source, stock);
    assert.ok(!request.destination.startsWith(workDir + path.sep));
    await mkdir(path.join(request.destination, "q4", "text_encoder"), { recursive: true });
    await mkdir(path.join(request.destination, "q4", "transformer"), { recursive: true });
    await writeFile(path.join(request.destination, affine.localDerivation.weightsFile), expected);
    return { stdout: JSON.stringify({ tier: request.tier, verified: true }) };
  };
  assert.equal(await provisionIdeogram46Campaign([row], { ...args, dryRun: true }, invoke), null);
  assert.equal(await provisionIdeogram46Campaign([row], { ...args, list: true }, invoke), null);
  const missingBase = await classifyAnchor(key, planned, { ...context, hubs: [path.join(storage, "empty-hub")] });
  assert.equal(missingBase.status, "weights_missing");
  assert.equal(await provisionIdeogram46Campaign([missingBase], args, invoke), null);
  assert.equal(await provisionIdeogram46Campaign([{ ...row, current: true }], { ...args, skipCurrent: true }, invoke), null);
  assert.equal(calls, 0);
  const { roots, failures } = await provisionIdeogram46Campaign([row, { ...row, key: `${key}:optimized` }], args, invoke);
  assert.equal(calls, 1);
  assert.equal(failures.size, 0);
  const installed = await classifyAnchor(key, planned, { ...context, affineRoots: roots });
  assert.equal(installed.status, "runnable", installed.reason);
  assert.equal(installed.env.SCENEWORKS_ADAPTER_COMPONENT_IDEOGRAM_4_6_AFFINE_PACK, roots.get("q4"));
  await writeFile(path.join(roots.get("q4"), affine.localDerivation.weightsFile), expected.replace("verified", "modified"));
  assert.match((await classifyAnchor(key, planned, { ...context, affineRoots: roots })).reason, /differs from its catalog pin/);
});
import {
  ANCHOR_LANE_DEFAULT_STRATEGY_PATH,
  ANCHOR_STRATEGY,
  ENGINES_THAT_ALWAYS_STAGE,
  LTX25_LANE_PROVIDERS,
  parseWatchdogHardStop,
  planAnchor,
  parseAnchorKey,
  plannedAnchorStrategy,
  validatePlan,
} from "./memory-calibration-harness.mjs";

test("campaign validates the exact runnable native plans before dispatch, including LTX variants", async () => {
  const plan = await readPlan();
  const klein = "flux2_klein_9b:q4:mlx:optimized";
  const ltx = "ltx_2_5:bf16:mlx:dev:diffvae";
  const root = path.join(tmpdir(), "ltx-tier-snapshot");
  const rows = [
    { key: klein, status: "runnable", env: { SCENEWORKS_ADAPTER_WEIGHTS_ROOT: "klein-root" } },
    { key: ltx, status: "runnable", env: {}, ltx25SnapshotRoot: "bundle", ltx25TierSnapshotRoot: root },
    { key: "unused", status: "weights_missing", env: {} },
  ];
  const cases = [];
  const result = await validateCampaignPlan(rows, { adapter: "memory-mlx-adapter" }, plan,
    async (_command, _args, { input, env }) => {
      const request = JSON.parse(input);
      assert.equal(request.action, "validate_plan");
      cases.push(request.planned);
      if (request.planned.target.modelId === "flux2_klein_9b") {
        assert.equal(env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT, "klein-root");
        throw new Error("native plan fingerprint mismatch");
      }
      assert.equal(request.weightsRoot, path.join(root, "dev", "bf16"));
      return { stdout: JSON.stringify({ valid: true }) };
    });
  assert.deepEqual(cases, [planAnchor(plan, klein), planAnchor(plan, ltx)]);
  assert.equal(result.validated, 1);
  assert.deepEqual(result.failures, [{ key: klein, reason: "native plan fingerprint mismatch" }]);
});

test("native catalog preflight visits all canonical Candle endpoints regardless of the selected campaign", async () => {
  const catalog = await loadMemoryCatalog();
  const plan = await readPlan();
  const workDir = path.join(tmpdir(), "catalog-plan-only");
  const keys = calibrationEndpointKeys(catalog, plan, "candle");
  const cases = [];
  const result = await validateCanonicalCampaignPlan(catalog,
    { backend: "candle", adapter: "memory-candle-adapter", workDir, anchors: ["anima_base:default:candle:resident"] },
    plan, async (_command, _args, { input, env }) => {
      const request = JSON.parse(input);
      const { modelId, tier, transformerVariant } = request.planned.target;
      assert.equal(request.action, "validate_plan");
      cases.push(request.planned);
      if (modelId === "ltx_2_5") assert.equal(request.weightsRoot, path.join(workDir, "unprovisioned", modelId, transformerVariant, tier));
      if (modelId === "ideogram_4_6_dev" && tier === "fp8") {
        assert.equal(env.SCENEWORKS_ADAPTER_COMPONENT_IDEOGRAM_4_6_FP8_SNAPSHOT,
          path.join(workDir, "unprovisioned", "IDEOGRAM_4_6_FP8_SNAPSHOT"));
      }
      return { stdout: JSON.stringify({ valid: true }) };
    });
  assert.deepEqual(cases, keys.map(key => planAnchor(plan, key)));
  assert.deepEqual(result, { validated: keys.length, failures: [] });
});

test("MLX FLUX.1 BF16 plans use the deepest strategy available on the pinned sharded snapshots", async () => {
  const plan = await readPlan();
  for (const model of ["flux_dev", "flux_schnell", "pulid_flux_dev"]) {
    const dense = planAnchor(plan, `${model}:bf16:mlx:optimized`);
    assert.equal(dense.strategy.rung, "bounded_attention");
    assert.equal(dense.strategy.parameters.transformerWindowSize, undefined);
    for (const tier of ["q4", "q8"]) {
      const packed = planAnchor(plan, `${model}:${tier}:mlx:optimized`);
      assert.equal(packed.strategy.rung, "bounded_transformer_residency");
      assert.equal(packed.strategy.parameters.transformerWindowSize, 1);
    }
  }
});

test("dedicated identity model endpoints count only their exact reference-bearing overlay", async () => {
  const catalog = await loadMemoryCatalog();
  const plan = await readPlan();
  const identity = { modelId: "pulid_flux_dev", provider: "pulid_flux", backend: "mlx", tier: "bf16",
    mode: "character_image", overlay: "identity", referenceCount: 1, identityResidentBytes: 100 };
  const resident = { ...identity, id: "resident", anchorRole: "resident" };
  const optimized = { ...identity, id: "optimized", anchorRole: "optimized" };
  const cell = store => calibrationInventory(catalog, plan, store).models
    .find(model => model.modelId === identity.modelId).cells.find(cell => cell.key === "pulid_flux_dev:bf16:mlx");
  const qualified = cell({ anchors: [resident], regimeAnchors: [optimized] });
  assert.ok(qualified.resident && qualified.optimized);
  const invalid = cell({ anchors: [resident], regimeAnchors: [{ ...optimized, referenceCount: 0 }] });
  assert.ok(invalid.resident && !invalid.optimized);
});

test("artifact contract preflight validates both endpoint roles before capture", async () => {
  const plan = await readPlan();
  const optimized = ["flux_dev:bf16:mlx:optimized", "flux_dev:q4:mlx:optimized", "flux_dev:q8:mlx:optimized"];
  const rows = [...optimized, "flux_dev:bf16:mlx"].map(key => ({ key, status: "runnable", env: {} }));
  const result = await validateCampaignPlan(rows, { adapter: "memory-mlx-adapter" }, plan,
    async (_command, _args, { input }) => {
      const request = JSON.parse(input);
      assert.equal(request.action, "validate_artifact_plan");
      if (request.planned.target.tier === "bf16" && request.planned.target.anchorRegime === "optimized") throw new Error("installed artifact lacks the planned capability");
      return { stdout: JSON.stringify({ valid: true, artifactContract: request.planned.target.tier === "q4" ? "validated" : "deferred" }) };
    }, true);
  assert.deepEqual(result, {
    validated: 3, artifactValidated: 1,
    failures: [{ key: optimized[0], reason: "installed artifact lacks the planned capability" }],
  });
  const preflightRows = applyArtifactPreflightFailures(rows, result.failures);
  assert.deepEqual(preflightRows.filter(row => row.status === "runnable"), rows.slice(1));
  assert.deepEqual(preflightRows[0], { ...rows[0], status: "artifact_preflight_refused", reason: result.failures[0].reason });
});

const execFileAsync = promisify(execFile);
const REVISION = "0123456789abcdef0123456789abcdef01234567";
const UPSTREAM = "fedcba9876543210fedcba9876543210fedcba98";
const DOWNLOAD_REVISION = "abcdef0123456789abcdef0123456789abcdef01";

function fakeModels() {
  return [
    {
      id: "qwen_image",
      downloads: [
        { repo: "SceneWorks/qwen-image-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] },
        { repo: "SceneWorks/qwen-image-mlx", revision: REVISION, variant: "q8", files: ["q8/*"] },
        { repo: "SceneWorks/other", revision: UPSTREAM, coRequisite: true, files: ["x"] },
      ],
    },
    {
      id: "minimax_h3",
      downloads: [
        { repo: "SceneWorks/minimax-h3-mlx", revision: REVISION, variant: "q4", files: ["q4/transformer/*"] },
        { repo: "MiniMaxAI/MiniMax-H3", revision: UPSTREAM, coRequisite: true, files: ["vae/*"] },
      ],
    },
    // The reference entry is its own catalog model on the same engine id, and it stages the tier
    // tree at every tier (`transformer_ref/` ships only in the rehost) while still loading the
    // dense upstream root — so it resolves through its OWN manifest downloads.
    {
      id: "minimax_h3_ref",
      downloads: [
        { repo: "SceneWorks/minimax-h3-mlx", revision: REVISION, variant: "bf16", files: ["bf16/transformer_ref/*"] },
        { repo: "MiniMaxAI/MiniMax-H3", revision: UPSTREAM, coRequisite: true, files: ["vae/*"] },
      ],
    },
    { id: "ltx_2_5", downloads: [{ repo: "SceneWorks/ltx-2.5-mlx", revision: REVISION, variant: "q4", files: ["distilled/q4/*"] }] },
    { id: "z_image_turbo", downloads: [{ repo: "SceneWorks/z-image-turbo-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] }] },
    // The base model is a distinct engine provider with its own artifact family.
    { id: "z_image", downloads: [{ repo: "SceneWorks/z-image-mlx", revision: UPSTREAM, variant: "q8", files: ["q8/*"] }] },
    // The edit model is a catalog alias for the Turbo provider driven in edit_image mode: it ships
    // the Turbo weights (worker engines.rs `z_image_edit → z_image_turbo`).
    { id: "z_image_edit", downloads: [{ repo: "SceneWorks/z-image-turbo-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] }] },
    // sc-22727: two catalog models over ONE engine provider id, each with its own rehost.
    { id: "flux2_klein_9b", downloads: [{ repo: "SceneWorks/flux2-klein-9b-mlx", revision: REVISION, variant: "q8", files: ["q8/*"] }] },
    { id: "flux2_klein_9b_kv", downloads: [{ repo: "SceneWorks/flux2-klein-9b-kv-mlx", revision: UPSTREAM, variant: "q8", files: ["q8/*"] }] },
    // The two Qwen edit ids are ONE checkpoint on ONE rehost, routed to one engine provider; only
    // the Lightning id additionally loads the pinned distill LoRA, which no download ships.
    { id: "qwen_image_edit_2511", downloads: [{ repo: "SceneWorks/qwen-image-edit-2511-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] }] },
    { id: "qwen_image_edit_2511_lightning", downloads: [{ repo: "SceneWorks/qwen-image-edit-2511-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] }] },
    // The FLUX.1 family (sc-22726). `pulid_flux_dev` ships the SAME flux1-dev backbone downloads as
    // `flux_dev`; its identity stack is fetched on first use and is not a manifest download at all.
    { id: "flux_dev", downloads: [{ repo: "SceneWorks/flux1-dev-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] }] },
    { id: "pulid_flux_dev", downloads: [{ repo: "SceneWorks/flux1-dev-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] }] },
    // The SD3.5 family (sc-22730). Three DISTINCT engine providers, each with its own tiered
    // rehost — none is an alias for another's backbone, so each resolves its own env family.
    { id: "sd3_5_large", downloads: [{ repo: "SceneWorks/sd3.5-large-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] }] },
    { id: "sd3_5_large_turbo", downloads: [{ repo: "SceneWorks/sd3.5-large-turbo-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] }] },
    { id: "sd3_5_medium", downloads: [{ repo: "SceneWorks/sd3.5-medium-mlx", revision: UPSTREAM, variant: "q8", files: ["q8/*"] }] },
    // sc-22731. SANA is the one family whose two lanes load DIFFERENT repositories: the MLX lane
    // opens the per-tier SceneWorks turnkey, the Candle lane the upstream dense diffusers snapshot
    // at its root.
    {
      id: "sana_1600m",
      downloads: [
        { repo: "SceneWorks/Sana_1600M_1024px_mlx", revision: REVISION, variant: "q4", files: ["q4/*"], platforms: ["macos"] },
        { repo: "Efficient-Large-Model/Sana_1600M_1024px_diffusers", revision: UPSTREAM, variant: "bf16", files: [], platforms: ["windows", "linux"] },
      ],
    },
    // sc-22738: the InstantID route — the plain RealVisXL rehost plus the three caller-staged SDXL
    // components, and an identity stack that is no download at all but two staged directories.
    {
      id: "instantid_realvisxl",
      downloads: [
        { repo: "SceneWorks/realvisxl-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] },
        ...SDXL_COMPONENTS.map(({ repo }) => ({ repo, revision: UPSTREAM, coRequisite: true, files: ["*"] })),
      ],
    },
    // sc-22738: a plain SDXL-family member, for the half-staged tier-root case. Two tiers, because
    // the engine's packed and dense legs open DIFFERENT main tensor names.
    {
      id: "illustrious_xl_v1",
      downloads: [
        { repo: "SceneWorks/illustrious-xl-v1-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] },
        { repo: "SceneWorks/illustrious-xl-v1-mlx", revision: REVISION, variant: "bf16", files: ["bf16/*"] },
        ...SDXL_COMPONENTS.map(({ repo }) => ({ repo, revision: UPSTREAM, coRequisite: true, files: ["*"] })),
      ],
    },
    // The turnkey still family (sc-22732). Kolors and the two Lens models each ship every tier from
    // one repository; the two Ideogram models ship q4/q8 from the packed turnkey and bf16 from a
    // SECOND repository at a SECOND revision, which is the case the family's `tiers` override
    // exists for. Both Ideogram members carry both downloads, exactly as the manifest does.
    { id: "kolors", downloads: [{ repo: "SceneWorks/kolors-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] }] },
    {
      id: "ideogram_4",
      downloads: [
        { repo: "SceneWorks/ideogram-4-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] },
        { repo: "SceneWorks/ideogram-4", revision: UPSTREAM, variant: "bf16", files: ["bf16/*"] },
      ],
    },
    {
      id: "ideogram_4_turbo",
      downloads: [
        { repo: "SceneWorks/ideogram-4-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] },
        { repo: "SceneWorks/ideogram-4", revision: UPSTREAM, variant: "bf16", files: ["bf16/*"] },
      ],
    },
    // sc-22736: the first family whose ARTIFACT is per (lane, tier). The MLX rehost carries all
    // three tiers under one revision; the candle rehost carries the packed two; the candle bf16
    // leg is the UPSTREAM Diffusers checkpoint, which the manifest ships with NO revision and
    // whose weights sit at the snapshot root rather than under a `bf16/` subtree.
    {
      id: "wan_2_2",
      downloads: [
        { repo: "SceneWorks/wan2.2-ti2v-5b-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] },
        { repo: "SceneWorks/wan2.2-ti2v-5b-mlx", revision: REVISION, variant: "bf16", files: ["bf16/*"] },
        { repo: "SceneWorks/wan2.2-ti2v-5b-candle", revision: UPSTREAM, variant: "q4", files: ["q4/*"] },
        { repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers", variant: "bf16", files: [] },
      ],
    },
  ];
}

/**
 * Stage everything the pinned MiniMax-H3 loader opens for `tier`, in the two roots it opens them
 * in. Written from the same declarations `classifyAnchor` probes, so a file added to either
 * declaration is staged here with no edit — the tests that want a COMPLETE install say so by
 * calling this, and the one that wants a specific hole omits exactly that file.
 */
async function stageMinimaxFiles(hub, tier, { omit = [] } = {}) {
  const family = PROVIDER_FAMILIES.minimax_h3;
  const roots = [
    [snapshotPath(hub, "SceneWorks/minimax-h3-mlx", REVISION, tier),
      [...requiredFilesFor(family.requiredTierFiles, tier),
        ...requiredFilesFor(family.requiredTensorComponents, tier).map(name => `${name}/weights.safetensors`)]],
    [snapshotPath(hub, "MiniMaxAI/MiniMax-H3", UPSTREAM),
      [...requiredFilesFor(family.upstream.requiredFiles, tier),
        ...requiredFilesFor(family.upstream.requiredTensorComponents, tier).map(name => `${name}/weights.safetensors`)]],
  ];
  for (const [root, files] of roots) {
    for (const file of files) {
      if (omit.includes(file)) continue;
      await mkdir(path.join(root, path.dirname(file)), { recursive: true });
      const content = file.endsWith(".safetensors") ? tinySafetensors()
        : file.endsWith(".safetensors.index.json") ? JSON.stringify({ weight_map: { weight: "weights.safetensors" } })
        : "{}\n";
      await writeFile(path.join(root, file), content);
    }
  }
}

/**
 * The two artifacts the LTX-2.5 arms open BESIDE `<variant>/<tier>` (sc-22738), staged into the
 * snapshot root. `omit` names the one a test wants absent.
 */
async function stageLtx25SnapshotEntries(hub, { omit = [], tiers = ["q4", "q8", "bf16"] } = {}) {
  const snapshot = snapshotPath(hub, LTX25_REPOSITORY, REVISION);
  if (!omit.includes(LTX25_DEV_REFINEMENT_LORA)) {
    await mkdir(path.join(snapshot, path.dirname(LTX25_DEV_REFINEMENT_LORA)), { recursive: true });
    await writeFile(path.join(snapshot, LTX25_DEV_REFINEMENT_LORA), "lora");
  }
  if (!omit.includes(LTX25_ENHANCER_DIR)) await mkdir(path.join(snapshot, LTX25_ENHANCER_DIR), { recursive: true });
  for (const tier of tiers) {
    if (omit.includes(`distilled/${tier}`)) continue;
    const tierDir = path.join(snapshot, "distilled", tier);
    await mkdir(tierDir, { recursive: true });
    await writeFile(path.join(tierDir, "weights.safetensors"), tinySafetensors());
  }
}

/** The pinned Lightning distill LoRA file inside its already-staged snapshot (sc-22738). */
async function stageQwenLightningLora(hub, file = QWEN_EDIT_LIGHTNING_LORA.file) {
  const root = snapshotPath(hub, QWEN_EDIT_LIGHTNING_LORA.repo, QWEN_EDIT_LIGHTNING_LORA.revision);
  await mkdir(root, { recursive: true });
  await writeFile(path.join(root, file), "lora");
}

/**
 * A hub whose listed roots are STAGED, not merely present.
 *
 * sc-22738: every root gets a weight file in it. An empty directory is now a distinct host
 * condition (`EMPTY_SNAPSHOT_PREFIX` — the interrupted `Mage-Flow-Base/…/q4` fetch that aborted
 * CUDA run 34272596969 at cell 61), so a fixture that models a staged snapshot has to look like
 * one. `{ empty: true }` is how a test asks for the OTHER condition on purpose.
 */
async function fakeHub(layout, { empty = false } = {}) {
  const hub = await mkdtemp(path.join(tmpdir(), "catalog-hub-"));
  for (const [repo, revision, ...rest] of layout) {
    const root = snapshotPath(hub, repo, revision, ...rest);
    await mkdir(root, { recursive: true });
    if (!empty) await writeFile(path.join(root, "weights.safetensors"), tinySafetensors());
    // SW-6138: a tier root of a family that declares `requiredTensorComponents` is only a staged
    // root with those components in it, so the default fixture stages them; a test that wants a
    // partial mirror builds it with `empty` or by hand.
    if (!empty && rest.length === 1) {
      const declared = Object.values(PROVIDER_FAMILIES)
        .filter((family) => family.repo === repo && family.requiredTensorComponents)
        .flatMap((family) => requiredFilesFor(family.requiredTensorComponents, rest[0]));
      for (const component of new Set(declared)) {
        await mkdir(path.join(root, component), { recursive: true });
        await writeFile(path.join(root, component, "weights.safetensors"), tinySafetensors());
      }
    }
  }
  return hub;
}

function tinySafetensors() {
  const header = Buffer.from(JSON.stringify({ weight: { dtype: "F32", shape: [1], data_offsets: [0, 4] } }));
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(header.length));
  return Buffer.concat([prefix, header, Buffer.alloc(4)]);
}

test("identity campaign provisions the exact pinned loose files and shares the face snapshot", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-identity-provision-"));
  const hub = path.join(root, "hub");
  const workDir = path.join(root, "work");
  await mkdir(workDir);
  const names = ["SCENEWORKS_PULID_WEIGHTS", "SCENEWORKS_INSTANTID_WEIGHTS", "SCENEWORKS_INSTANTID_CONTROLNET"];
  const previous = new Map(names.map(name => [name, process.env[name]]));
  for (const name of names) delete process.env[name];
  const calls = [];
  try {
    const rows = [{ modelId: "pulid_flux_dev" }, { modelId: "instantid_realvisxl" }];
    const fetch = async (_cli, argv) => {
      const repo = argv[1];
      const revision = argv[argv.indexOf("--revision") + 1];
      const file = argv[argv.indexOf("--include") + 1];
      calls.push({ repo, revision, file });
      const target = snapshotPath(hub, repo, revision, file);
      await mkdir(path.dirname(target), { recursive: true });
      await writeFile(target, file.endsWith(".safetensors") ? tinySafetensors() : "{}");
      return { ok: true };
    };
    const staged = await provisionIdentityBundles(rows, { workDir, downloadMissing: true }, [hub], fetch);
    assert.deepEqual([...staged.failures], []);
    assert.deepEqual(new Set(staged.bound), new Set(names));
    assert.equal(calls.length, 8, "the shared face weights are fetched only once");
    assert.ok(calls.every(call => /^[0-9a-f]{40}$/.test(call.revision)));
    assert.deepEqual(await readFile(path.join(process.env.SCENEWORKS_PULID_WEIGHTS, "eva02_clip_l_336.safetensors")), tinySafetensors());
    assert.deepEqual(await readFile(path.join(process.env.SCENEWORKS_INSTANTID_WEIGHTS, "ip-adapter.safetensors")), tinySafetensors());
    assert.equal(await readFile(path.join(process.env.SCENEWORKS_INSTANTID_CONTROLNET, "config.json"), "utf8"), "{}");
    const backbone = path.join(root, "backbone");
    const copied = path.join(root, "copied");
    await mkdir(backbone);
    await mkdir(copied);
    await writeFile(path.join(backbone, "weight.safetensors"), tinySafetensors());
    const identityName = "ip-adapter.safetensors";
    await writeFile(path.join(copied, identityName), tinySafetensors());
    const inventory = bundle => hashAnchorInventory({ tierRoot: backbone, sideComponentInventory: [{ label: "face", root: bundle, files: [identityName] }] });
    const linked = await inventory(process.env.SCENEWORKS_INSTANTID_WEIGHTS);
    assert.equal((await inventory(copied)).sha256, linked.sha256);
    await writeFile(path.join(copied, identityName), Buffer.from("different"));
    assert.notEqual((await inventory(copied)).sha256, linked.sha256);
  } finally {
    for (const [name, value] of previous) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
    await rm(root, { recursive: true, force: true });
  }
});

test("SDXL Candle calibration stages cached repository metadata away from the shared snapshots", async t => {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-sdxl-provision-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const hub = path.join(root, "hub");
  const workDir = path.join(root, "work");
  await mkdir(workDir);
  const components = {};
  for (const component of SDXL_COMPONENTS) {
    const source = snapshotPath(hub, component.repo, REVISION);
    await mkdir(source, { recursive: true });
    await writeFile(path.join(source, "config.json"), "{}");
    components[component.env] = source;
    components[component.env.replace("SCENEWORKS_SDXL_", "SCENEWORKS_ADAPTER_")] = source;
  }
  const bigg = components.SCENEWORKS_SDXL_COMPONENT_TOKENIZER_CLIP_BIGG;
  await writeFile(path.join(bigg, ".gitattributes"), "*.bin filter=lfs");
  // A normal HF blob link stays bound to its actual bytes in the staged view.
  const blob = path.join(path.dirname(path.dirname(bigg)), "blobs", "source");
  await mkdir(path.dirname(blob));
  await writeFile(blob, tinySafetensors());
  await symlink(blob, path.join(bigg, "weight.safetensors"), "file");
  const rows = [];
  for (const tier of ["bf16", "q4", "q8"]) {
    const tierRoot = snapshotPath(hub, "SceneWorks/sdxl-base-mlx", REVISION, tier);
    await mkdir(tierRoot, { recursive: true });
    await writeFile(path.join(tierRoot, "model.safetensors"), tinySafetensors());
    await writeFile(path.join(tierRoot, ".gitignore"), "ignored");
    rows.push({ modelId: "sdxl", provider: "sdxl", key: `sdxl:${tier}:candle:optimized`,
      status: "runnable", tierRoot, roots: [], env: { ...components,
        SCENEWORKS_ADAPTER_WEIGHTS_ROOT: tierRoot, SCENEWORKS_SDXL_ROOT: tierRoot } });
  }
  // An unfinished download is never omitted as repository metadata.
  await writeFile(path.join(rows[2].tierRoot, "part.safetensors.incomplete"), "partial");
  const args = { backend: "candle", workDir };
  assert.equal(await provisionSdxlCampaign(rows, { ...args, dryRun: true }), null);
  const originalRoots = rows.map(row => row.tierRoot);
  const staged = await provisionSdxlCampaign(rows, args);
  assert.equal(path.dirname(staged.scratch), await realpath(root));
  assert.deepEqual(rows.slice(0, 2).map(row => row.status), ["runnable", "runnable"]);
  const cleanBigg = rows[0].env.SCENEWORKS_SDXL_COMPONENT_TOKENIZER_CLIP_BIGG;
  assert.notEqual(cleanBigg, bigg);
  assert.equal(cleanBigg, rows[1].env.SCENEWORKS_SDXL_COMPONENT_TOKENIZER_CLIP_BIGG);
  assert.equal(cleanBigg, rows[0].env.SCENEWORKS_ADAPTER_COMPONENT_TOKENIZER_CLIP_BIGG);
  assert.equal(cleanBigg, snapshotPath(staged.scratch, SDXL_COMPONENTS[1].repo, REVISION));
  assert.equal(rows[0].env.SCENEWORKS_SDXL_COMPONENT_TOKENIZER_CLIP_L, components.SCENEWORKS_SDXL_COMPONENT_TOKENIZER_CLIP_L);
  assert.deepEqual((await readdir(cleanBigg)).sort(), ["config.json", "weight.safetensors"]);
  assert.deepEqual(await readFile(path.join(cleanBigg, "weight.safetensors")), tinySafetensors());
  assert.equal(await readFile(path.join(bigg, ".gitattributes"), "utf8"), "*.bin filter=lfs");
  for (let i = 0; i < 2; i++) {
    const row = rows[i];
    assert.equal(row.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT, row.tierRoot);
    assert.equal(row.env.SCENEWORKS_SDXL_ROOT, row.tierRoot);
    assert.equal(row.tierRoot, snapshotPath(staged.scratch, "SceneWorks/sdxl-base-mlx", REVISION, ["bf16", "q4"][i]));
    assert.equal((await hashAnchorInventory(row)).sha256, (await hashAnchorInventory({ tierRoot: originalRoots[i] })).sha256);
    assert.equal(await readFile(path.join(originalRoots[i], ".gitignore"), "utf8"), "ignored");
  }
  assert.equal(rows[2].status, "artifact_preflight_refused");
  assert.match(rows[2].reason, /hidden or incomplete artifact.*part\.safetensors\.incomplete/);
  assert.equal(rows[2].tierRoot, originalRoots[2]);
});

test("SenseNova preflight detects config-only and truncated weights before capture", async () => {
  const modelId = "sensenova_u1_8b_infographic_v3";
  const repo = PROVIDER_FAMILIES[modelId].repo;
  const hub = await fakeHub([[repo, REVISION, "q4"]], { empty: true });
  const root = snapshotPath(hub, repo, REVISION, "q4");
  await writeFile(path.join(root, "config.json"), "{}");
  const models = [{ id: modelId, downloads: [{ repo, revision: REVISION, variant: "q4", files: ["q4/*"] }] }];
  const classify = (backend) => classifyAnchor(`${modelId}:q4:${backend}`, { provider: "sensenova_u1_8b" },
    { models, backend, hubs: [hub], current: new Map(), captured: new Map() });
  for (const backend of ["candle", "mlx"]) assert.equal((await classify(backend)).status, "weights_missing");
  const tensor = path.join(root, "model.safetensors");
  const valid = tinySafetensors();
  for (const bytes of [valid.subarray(0, 4), valid.subarray(0, valid.length - 1)]) {
    await writeFile(tensor, bytes);
    for (const backend of ["candle", "mlx"]) {
      const row = await classify(backend);
      assert.equal(row.status, "weights_missing");
      assert.match(row.reason, /incomplete weights.*model.safetensors/);
    }
  }
  await writeFile(tensor, valid);
  assert.deepEqual(await incompleteTierWeights(root), []);
  for (const backend of ["candle", "mlx"]) assert.equal((await classify(backend)).status, "runnable");
  await rm(tensor);
  assert.match((await incompleteTierWeights(root))[0], /no weights/);
});

test("anchor keys parse into their three parts and slug without separators", () => {
  assert.deepEqual(anchorParts("qwen_image:q4:mlx"), { modelId: "qwen_image", tier: "q4", backend: "mlx", regime: null });
  assert.equal(anchorSlug("qwen_image_edit_2511:bf16:candle"), "qwen-image-edit-2511-bf16-candle");
  assert.throws(() => anchorParts("qwen_image:fp8:mlx"), /not an anchor key/);
  // SW-F363: the optional regime segment, a closed set.
  assert.deepEqual(anchorParts("minimax_h3_image:q4:candle:optimized"), {
    modelId: "minimax_h3_image", tier: "q4", backend: "candle", regime: "optimized",
  });
  assert.equal(anchorSlug("minimax_h3_image:q4:mlx:lora"), "minimax-h3-image-q4-mlx-lora");
  assert.throws(() => anchorParts("minimax_h3_image:q4:mlx:staged"), /not an anchor key/);
  assert.equal(recordAnchorKey("m", "q4", "mlx"), "m:q4:mlx");
  assert.equal(recordAnchorKey("m", "q4", "mlx", "lora"), "m:q4:mlx:lora");
  assert.equal(recordAnchorKey("ltx_2_5", "q4", "mlx", "optimized", "dev", "conv"), "ltx_2_5:q4:mlx:optimized");
  assert.equal(recordAnchorKey("ltx_2_5", "q4", "candle", "optimized", "dev", "diffvae"), "ltx_2_5:q4:candle:dev:diffvae:optimized");
  assert.deepEqual(anchorParts("ltx_2_5:q4:candle:dev:diffvae:optimized"), { modelId: "ltx_2_5", tier: "q4", backend: "candle", regime: "optimized", transformerVariant: "dev", decoder: "diffvae" });
  assert.throws(() => anchorParts("ltx_2_5:q4:mlx:dev:conv:optimized"), /not an anchor key/);
});

test("argument parsing requires the backend and the out-of-tree work dir, and --hf-cache repeats", () => {
  assert.throws(() => parseArgs(["--work-dir", "/x"]), /--backend must be/);
  assert.throws(() => parseArgs(["--backend", "mlx"]), /--work-dir is required/);
  assert.throws(() => parseArgs(["--backend", "mlx", "--work-dir", "/x", "--inference-repo", "/i"]), /--adapter is required/);
  assert.throws(() => parseArgs(["--backend", "mlx", "--work-dir", "/x", "--inference-repo", "/i", "--dry-run", "--campaign", "a/b"]), /one path segment/);
  const args = parseArgs([
    "--backend", "candle", "--work-dir", "/x", "--inference-repo", "/i", "--dry-run",
    "--hf-cache", "/a", "--hf-cache", "/b", "--anchors", "z_image_turbo:q4:candle,qwen_image:q4:candle",
    "--skip-current", "--no-commit",
  ]);
  assert.deepEqual(args.hfCache, ["/a", "/b"]);
  assert.deepEqual(args.anchors, ["z_image_turbo:q4:candle", "qwen_image:q4:candle"]);
  assert.equal(args.skipCurrent, true);
  assert.equal(args.commit, false);
  assert.equal(hubRoots(["/a"])[0], "/a");
  assert.deepEqual(hubRoots([], { DEV_HOST_ROOT: "/dh" }, "darwin"), ["/Volumes/Models/huggingface/hub"]); // dev-host: allow-path test fixture
  assert.deepEqual(hubRoots([], { DEV_HOST_ROOT: "/dh", HF_HOME: "/hf" }, "darwin"), [path.join("/hf", "hub")]);
  assert.deepEqual(hubRoots([], { DEV_HOST_ROOT: "/dh", HF_HOME: "/hf", HF_HUB_CACHE: "/hub" }, "darwin"), ["/hub"]);
  assert.deepEqual(hubRoots([], {}, "darwin"), [path.join(homedir(), ".cache", "huggingface", "hub")]); // dev-host: allow-path test fixture
  assert.equal(parseArgs(["--backend", "mlx", "--list"]).list, true);
  assert.deepEqual(providerCommand('["node", "fixture.mjs", "dir"]'), ["node", "fixture.mjs", "dir"]);
  assert.deepEqual(providerCommand("target/release/memory-mlx-adapter"), [path.resolve("target/release/memory-mlx-adapter")]); // dev-host: allow-path test fixture
  assert.throws(() => providerCommand("[1]"), /non-empty array of strings/);
});

test("the tier download is the non-corequisite entry for the tier, so its revision names the snapshot", () => {
  const models = fakeModels();
  assert.equal(tierDownload(models, "qwen_image", "SceneWorks/qwen-image-mlx", "q8").variant, "q8");
  // An upstream family with no per-tier entry falls back to any exact-revision download from it.
  assert.equal(tierDownload(models, "minimax_h3", "MiniMaxAI/MiniMax-H3", "q4").revision, UPSTREAM);
  assert.throws(() => tierDownload(models, "qwen_image", "SceneWorks/nope", "q4"), /no download from/);
  assert.throws(() => tierDownload(models, "absent", "SceneWorks/qwen-image-mlx", "q4"), /no model absent/);
});

/**
 * sc-22736. Before the Wan 2.2 family every row rehosted all three tiers of both lanes in ONE
 * repository under a `<tier>/` subtree, so the family's `repo`/`env` was the whole answer. Wan
 * ships three shapes at once, and the worker selects between them the same way
 * (`crates/sceneworks-worker/src/video_jobs/candle.rs` `candle_wan_tier_repo_from_downloads`).
 *
 * Mutations this kills:
 * - dropping the `artifacts[backend][tier]` lookup (a candle bf16 plan would probe the packed
 *   rehost's non-existent `bf16/` subtree and report a stageable cell `weights_missing`);
 * - dropping `layout: "flat"` (the upstream Diffusers snapshot would be probed at `<root>/bf16`);
 * - resolving this fixture's unpinned upstream download through `tierDownload`'s any-revision fallback (which
 *   would name the PACKED rehost's revision for a dense checkpoint);
 * - reporting the unpinned-and-unstaged case with the ordinary "no repo@rev/tier" sentence, which
 *   sends an operator to fetch a revision the manifest never pinned.
 */
test("an artifact is resolved per (lane, tier), including an unpinned flat upstream fixture", async () => {
  const models = fakeModels();
  // A LOCAL family literal, not a `PROVIDER_FAMILIES` row: this test owns the mechanism, and the
  // mechanism must be provable before any family declares an arm that consumes it. The shape is
  // the one the Wan 2.2 manifest entries have — a per-lane rehost, packed tiers on the Candle
  // rehost, and the upstream unpinned Diffusers checkpoint as the Candle bf16 leg.
  const family = {
    env: "WAN_TI2V_5B",
    repo: "SceneWorks/wan2.2-ti2v-5b-mlx",
    arms: ["mlx", "candle"],
    artifacts: {
      candle: {
        q4: { repo: "SceneWorks/wan2.2-ti2v-5b-candle" },
        q8: { repo: "SceneWorks/wan2.2-ti2v-5b-candle" },
        bf16: { repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers", layout: "flat" },
      },
    },
  };
  assert.deepEqual(familyArtifact(family, "mlx", "bf16"), {
    env: "WAN_TI2V_5B", repo: "SceneWorks/wan2.2-ti2v-5b-mlx", layout: "tiered",
  });
  assert.deepEqual(familyArtifact(family, "candle", "q4"), {
    env: "WAN_TI2V_5B", repo: "SceneWorks/wan2.2-ti2v-5b-candle", layout: "tiered",
  });
  assert.deepEqual(familyArtifact(family, "candle", "bf16"), {
    env: "WAN_TI2V_5B", repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers", layout: "flat",
  });
  // A family with no `artifacts` block is unchanged: the row itself, tiered. Asserted against a
  // real shipped row so the override stays a per-family opt-in rather than a global change.
  assert.deepEqual(familyArtifact(PROVIDER_FAMILIES.qwen_image, "candle", "q8"), {
    env: PROVIDER_FAMILIES.qwen_image.env,
    repo: PROVIDER_FAMILIES.qwen_image.repo,
    layout: "tiered",
  });

  const hub = await fakeHub([
    ["SceneWorks/wan2.2-ti2v-5b-mlx", REVISION, "bf16"],
    ["SceneWorks/wan2.2-ti2v-5b-candle", UPSTREAM, "q4"],
    ["Wan-AI/Wan2.2-TI2V-5B-Diffusers", REVISION],
  ]);
  const mlx = await resolveArtifactRoot(models, "wan_2_2", "bf16", familyArtifact(family, "mlx", "bf16"), [hub]);
  assert.equal(mlx.root, snapshotPath(hub, "SceneWorks/wan2.2-ti2v-5b-mlx", REVISION, "bf16"));
  assert.equal(mlx.revision, REVISION);

  const packed = await resolveArtifactRoot(models, "wan_2_2", "q4", familyArtifact(family, "candle", "q4"), [hub]);
  assert.equal(packed.root, snapshotPath(hub, "SceneWorks/wan2.2-ti2v-5b-candle", UPSTREAM, "q4"));
  assert.equal(packed.revision, UPSTREAM, "the candle rehost's own revision, never the MLX one's");

  // The unpinned upstream leg: the revision is READ off whatever snapshot is staged, and the root
  // is the snapshot itself — there is no `bf16/` subtree in a Diffusers checkpoint.
  const flat = await resolveArtifactRoot(models, "wan_2_2", "bf16", familyArtifact(family, "candle", "bf16"), [hub]);
  assert.equal(flat.root, snapshotPath(hub, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", REVISION));
  assert.equal(flat.revision, REVISION);

  const bare = await fakeHub([]);
  const missing = await resolveArtifactRoot(models, "wan_2_2", "bf16", familyArtifact(family, "candle", "bf16"), [bare]);
  assert.equal(missing.root, null);
  assert.match(missing.reason, /shipped without a pinned revision/);
  const missingTier = await resolveArtifactRoot(models, "wan_2_2", "q4", familyArtifact(family, "candle", "q4"), [bare]);
  assert.equal(missingTier.root, null);
  assert.match(missingTier.reason, /^no SceneWorks\/wan2\.2-ti2v-5b-candle@[0-9a-f]{8}\/q4 on this host$/);
});

// sc-24112. A `pendingArtifact` download row carries the null-SHA placeholder for an artifact not yet
// on the Hub. It must classify as `weights_missing` NAMING the pending row — never a probe of
// `@00000000` — and `--download-missing` must report it unfetchable rather than pass the placeholder
// to `--revision`. A LOCAL manifest literal, so the test does not expire when the real upload pins
// the shipped rows.
test("a pendingArtifact tier is weights_missing and unfetchable, and its published siblings are not", async () => {
  const PENDING = "0".repeat(40);
  const models = [{
    id: "split_model",
    downloads: [
      { provider: "huggingface", repo: "Up/Stream", revision: REVISION, variant: "bf16", files: [] },
      { provider: "huggingface", repo: "SceneWorks/split-mlx", revision: PENDING, variant: "q8", pendingArtifact: true, files: ["q8/*"] },
      { provider: "huggingface", repo: "SceneWorks/split-mlx", revision: PENDING, variant: "q4", pendingArtifact: true, files: ["q4/*"] },
    ],
  }];
  const family = {
    env: "SPLIT", repo: "SceneWorks/split-mlx", arms: ["mlx", "candle"],
    tiers: { bf16: { env: "SPLIT_BF16", repo: "Up/Stream", layout: "flat" } },
  };
  const families = { split_model: family };
  const hub = await fakeHub([["Up/Stream", REVISION]]);

  const pending = await resolveArtifactRoot(models, "split_model", "q8", familyArtifact(family, "mlx", "q8"), [hub]);
  assert.equal(pending.root, null);
  assert.equal(pending.revision, null);
  assert.match(pending.reason, /^SceneWorks\/split-mlx\/q8 is a pendingArtifact download/);
  assert.ok(!pending.expected.includes(PENDING), "the placeholder SHA is never probed as a snapshot");

  const dense = await resolveArtifactRoot(models, "split_model", "bf16", familyArtifact(family, "candle", "bf16"), [hub]);
  assert.equal(dense.root, snapshotPath(hub, "Up/Stream", REVISION), "the flat bf16 leg is the snapshot root");

  const row = (tier, backend) => ({ key: `split_model:${tier}:${backend}`, modelId: "split_model", tier, backend, provider: "split_model" });
  const q4 = anchorDownloadTargets(row("q4", "candle"), models, { families, platform: "linux" });
  assert.deepEqual(q4.targets, []);
  assert.equal(q4.unfetchable.length, 1);
  assert.match(q4.unfetchable[0], /pendingArtifact/);
  const bf16 = anchorDownloadTargets(row("bf16", "mlx"), models, { families, platform: "macos" });
  assert.deepEqual(bf16.unfetchable, []);
  assert.deepEqual(bf16.targets.map((target) => [target.repo, target.revision, target.include]), [["Up/Stream", REVISION, []]]);
});

// sc-24112. Qwen-Image 2.1 is a split-repo family: its packed tiers are the SceneWorks re-host's
// `<tier>/` subdirs and its bf16 tier is the upstream snapshot at its ROOT, on both lanes. Asserted
// structurally so it holds before and after the terminal upload pins the re-host revision.
test("qwen_image_2_1 binds the packed re-host per tier and the upstream snapshot root at bf16", () => {
  const family = PROVIDER_FAMILIES.qwen_image_2_1;
  for (const backend of family.arms) {
    for (const tier of ["q4", "q8"]) {
      assert.deepEqual(familyArtifact(family, backend, tier), {
        env: "QWEN_IMAGE_2_1", repo: "SceneWorks/qwen-image-2-1-mlx", layout: "tiered",
      });
    }
    assert.deepEqual(familyArtifact(family, backend, "bf16"), {
      env: "QWEN_IMAGE_2_1_BF16", repo: "Qwen/Qwen-Image-2.1", layout: "flat",
    });
  }
});

// sc-25690. The three Iris-3B task routes are three fine-tunes in ONE upstream snapshot: the
// generation backbone at its ROOT and the depth / restoration exports in a named folder each. bf16 is
// the only tier, so no root carries a tier component on either lane, and one task's weights can
// never satisfy another task's cell. Structural: nothing here names a revision or counts a cell.
test("the Iris task routes bind the snapshot root, depth/ and upscaler/ of one upstream repository", () => {
  const roots = { iris_3b: [], iris_3b_depth: ["depth"], iris_3b_restore: ["upscaler"] };
  const envFamilies = new Set();
  for (const [id, suffix] of Object.entries(roots)) {
    const family = PROVIDER_FAMILIES[id];
    assert.deepEqual([...family.arms].sort(), ["candle", "mlx"], id);
    for (const backend of family.arms) {
      const artifact = familyArtifact(family, backend, "bf16");
      assert.equal(artifact.repo, "speridlabs/iris-3b", `${id} ${backend}`);
      assert.equal(artifact.layout, suffix.length === 0 ? "flat" : "subdir", `${id} ${backend}`);
      assert.deepEqual(artifactRootSuffix(artifact, "bf16"), suffix, `${id} ${backend}: never a tier folder`);
      envFamilies.add(artifact.env);
    }
  }
  assert.equal(envFamilies.size, 3, "one env family per task, never a shared one");
  // Generation alone stages a text encoder, on both lanes; the downstream engines refuse one.
  assert.deepEqual(
    requiredComponentsFor(PROVIDER_FAMILIES.iris_3b, "mlx"),
    requiredComponentsFor(PROVIDER_FAMILIES.iris_3b, "candle"),
  );
  assert.equal(requiredComponentsFor(PROVIDER_FAMILIES.iris_3b, "mlx").length, 1);
  for (const id of ["iris_3b_depth", "iris_3b_restore"]) {
    for (const backend of ["mlx", "candle"]) assert.deepEqual(requiredComponentsFor(PROVIDER_FAMILIES[id], backend), [], id);
  }
  assert.throws(
    () => artifactRootSuffix({ layout: "subdir", repo: "speridlabs/iris-3b", subdir: "depth/../.." }, "bf16"),
    /exactly one path segment/,
  );
});

// sc-25690. A host that holds ONE Iris task's files must classify the other two `weights_missing`
// by name — the snapshot directory exists for all three, so asking only whether the root holds a
// file called every cell runnable. Generation additionally needs its staged text encoder, whole:
// the tower config, the tokenizer, the shard index and every shard that index names.
test("an Iris cell is runnable only on the files its own task loads", async () => {
  const repo = "speridlabs/iris-3b";
  const encoder = "Qwen/Qwen3-VL-4B-Instruct";
  const models = [
    {
      id: "iris_3b",
      downloads: [
        { provider: "huggingface", repo, revision: REVISION, files: ["config.yaml", "model.safetensors"] },
        { provider: "huggingface", repo: encoder, revision: UPSTREAM, coRequisite: true, componentId: "text_encoder", files: ["config.json", "model-*.safetensors"] },
      ],
    },
    { id: "iris_3b_depth", downloads: [{ provider: "huggingface", repo, revision: REVISION, files: ["depth/config.yaml"] }] },
    { id: "iris_3b_restore", downloads: [{ provider: "huggingface", repo, revision: REVISION, files: ["upscaler/config.yaml"] }] },
  ];
  const hub = await fakeHub([[repo, REVISION]], { empty: true });
  const snapshot = snapshotPath(hub, repo, REVISION);
  const stage = async (dir, files) => {
    await mkdir(dir, { recursive: true });
    for (const file of files) await writeFile(path.join(dir, file), file.endsWith(".safetensors") ? tinySafetensors() : "w");
  };
  const classify = (id, backend) => classifyAnchor(`${id}:bf16:${backend}`, { provider: id },
    { models, backend, hubs: [hub], current: new Map(), captured: new Map() });

  // Only the depth export is staged.
  await stage(path.join(snapshot, "depth"), ["config.yaml", "model.safetensors", "empty_prompt.safetensors"]);
  for (const backend of ["mlx", "candle"]) {
    const depth = await classify("iris_3b_depth", backend);
    assert.equal(depth.status, "runnable", depth.reason);
    assert.deepEqual(depth.env, {
      SCENEWORKS_IRIS_3B_DEPTH_REPOSITORY: repo,
      SCENEWORKS_IRIS_3B_DEPTH_REVISION: REVISION,
      SCENEWORKS_IRIS_3B_DEPTH_ROOT: path.join(snapshot, "depth"),
      SCENEWORKS_ADAPTER_REPOSITORY: repo,
      SCENEWORKS_ADAPTER_REVISION: REVISION,
      SCENEWORKS_ADAPTER_WEIGHTS_ROOT: path.join(snapshot, "depth"),
    });
    assert.equal(depth.inventoryFiles, undefined, "a task folder is inventoried whole");
    const restore = await classify("iris_3b_restore", backend);
    assert.equal(restore.status, "weights_missing");
    assert.match(restore.reason, /upscaler on this host$/);
    const generation = await classify("iris_3b", backend);
    assert.equal(generation.status, "weights_missing");
    assert.match(generation.reason, /is missing config\.yaml, model\.safetensors/);
  }

  // A torn restoration export names what it lacks.
  await stage(path.join(snapshot, "upscaler"), ["config.yaml", "model.safetensors"]);
  const torn = await classify("iris_3b_restore", "candle");
  assert.equal(torn.status, "weights_missing");
  assert.match(torn.reason, /is missing empty_prompt\.safetensors/);

  // The generation backbone without its text encoder, then with a half-fetched one, then whole.
  await stage(snapshot, ["config.yaml", "model.safetensors"]);
  const noEncoder = await classify("iris_3b", "mlx");
  assert.equal(noEncoder.status, "weights_missing");
  assert.match(noEncoder.reason, /^no Qwen\/Qwen3-VL-4B-Instruct@/);
  const encoderRoot = snapshotPath(hub, encoder, UPSTREAM);
  await stage(encoderRoot, ["config.json", "tokenizer.json"]);
  await writeFile(
    path.join(encoderRoot, "model.safetensors.index.json"),
    JSON.stringify({ weight_map: { a: "model-00001-of-00002.safetensors", b: "model-00002-of-00002.safetensors" } }),
  );
  await writeFile(path.join(encoderRoot, "model-00001-of-00002.safetensors"), tinySafetensors());
  const halfEncoder = await classify("iris_3b", "candle");
  assert.equal(halfEncoder.status, "weights_missing");
  assert.match(halfEncoder.reason, /is missing model-00002-of-00002\.safetensors/);
  await writeFile(path.join(encoderRoot, "model-00002-of-00002.safetensors"), tinySafetensors());
  for (const backend of ["mlx", "candle"]) {
    const generation = await classify("iris_3b", backend);
    assert.equal(generation.status, "runnable", generation.reason);
    assert.deepEqual(generation.env, {
      SCENEWORKS_IRIS_3B_REPOSITORY: repo,
      SCENEWORKS_IRIS_3B_REVISION: REVISION,
      SCENEWORKS_IRIS_3B_ROOT: snapshot,
      SCENEWORKS_ADAPTER_REPOSITORY: repo,
      SCENEWORKS_ADAPTER_REVISION: REVISION,
      SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshot,
      SCENEWORKS_IRIS_3B_COMPONENT_TEXT_ENCODER: encoderRoot,
      SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER: encoderRoot,
    });
    // The snapshot root also holds the two task folders, so the generation cell inventories ONLY
    // its own files: its artifact identity must not depend on which other tasks are installed.
    assert.deepEqual(generation.inventoryFiles, ["config.yaml", "model.safetensors"]);
    const own = await hashArtifactInventory(generation.tierRoot, { includeFiles: generation.inventoryFiles });
    const whole = await hashArtifactInventory(generation.tierRoot);
    assert.equal(own.bytes, 1 + tinySafetensors().length, "only config.yaml plus model.safetensors");
    assert.ok(whole.bytes > own.bytes, "the whole tree also counts the staged task folders");
  }
});

// Enabling/weights-free tests only: these prove producer reach and artifact binding,
// NOT MLX execution, measurement quality or any physical memory number.
test("FLUX3 native producers bind the pinned original and exact local backend packages", async (t) => {
  assert.equal(flux3Conversion("candle", "q4"), "flux3-candle-ggml-q4_1-v1");
  assert.equal(flux3Conversion("candle", "q8"), "flux3-candle-ggml-q8_0-v1");
  assert.equal(flux3Conversion("mlx", "q4"), "flux3-mlx-affine-q4-g64-v1");
  assert.equal(flux3Conversion("mlx", "q8"), "flux3-mlx-affine-q8-g64-v1");
  const hub = await fakeHub([[FLUX3_REPOSITORY, FLUX3_REVISION]], { empty: true });
  const original = snapshotPath(hub, FLUX3_REPOSITORY, FLUX3_REVISION);
  const data = await mkdtemp(path.join(tmpdir(), "flux3-producer-"));
  t.after(() => rm(data, { recursive: true, force: true }));
  const prior = Object.fromEntries(["SCENEWORKS_DATA_DIR", "SCENEWORKS_FLUX3_KLEIN_DERIVED_ROOT"].map(k => [k, process.env[k]]));
  t.after(() => { for (const [k, value] of Object.entries(prior)) { if (value === undefined) delete process.env[k]; else process.env[k] = value; } });
  delete process.env.SCENEWORKS_DATA_DIR;
  delete process.env.SCENEWORKS_FLUX3_KLEIN_DERIVED_ROOT;
  const models = (await readManifestModels()).filter(model => model.id === "flux3_klein");
  const classify = (backend, tier) => classifyAnchor(`flux3_klein:${tier}:${backend}`, { provider: "flux3_klein" }, { models, backend, hubs: [hub], current: new Map(), captured: new Map() });
  const stage = async (root, files) => { for (const file of files) { await mkdir(path.dirname(path.join(root, file)), { recursive: true }); await writeFile(path.join(root, file), file.endsWith(".safetensors") ? tinySafetensors() : "fixture-not-weights"); } };
  const assertComponents = (row) => assert.deepEqual(
    Object.fromEntries(Object.entries(row.env).filter(([key]) => key.startsWith("SCENEWORKS_ADAPTER_COMPONENT_"))),
    {
      SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER: path.join(original, "text_encoder"),
      SCENEWORKS_ADAPTER_COMPONENT_AUTOENCODER: path.join(original, "ae.safetensors"),
    },
  );
  assert.equal((await classify("mlx", "q4")).status, "weights_missing");
  await stage(original, ["config.json", "model.safetensors", "ae.safetensors", "text_encoder/config.json", "text_encoder/tokenizer.json", "text_encoder/tokenizer_config.json", "text_encoder/model.safetensors"]);
  for (const backend of ["candle", "mlx"]) {
    const dense = await classify(backend, "bf16");
    assert.equal(dense.status, "runnable");
    assertComponents(dense);
    const absent = await classify(backend, "q4");
    assert.equal(absent.status, "weights_missing");
    assert.match(absent.reason, /native conversion is available/);
    assert.equal(absent.nativeProvision.coordinate, `flux3_klein:q4:${backend}`);
  }
  process.env.SCENEWORKS_DATA_DIR = data;
  const derived = path.join(data, "models", "derived", "flux3_klein");
  for (const tier of ["q4", "q8"]) {
    // A tempting snapshot/<tier> must NOT satisfy the local derivation.
    await stage(path.join(original, tier), ["config.json", "model.safetensors", "flux3-conversion-receipt.json", "LICENSE.md", "NOTICE.md"]);
    for (const backend of ["candle", "mlx"]) {
      assert.equal((await classify(backend, tier)).status, "weights_missing");
      const conversion = flux3Conversion(backend, tier);
      const root = path.join(derived, tier, conversion);
      await stage(root, ["config.json", "model.safetensors", "flux3-conversion-receipt.json", "LICENSE.md", "NOTICE.md"]);
      const row = await classify(backend, tier);
      assert.equal(row.status, "runnable", row.reason);
      assert.equal(row.env.SCENEWORKS_FLUX3_KLEIN_ROOT, root);
      assert.equal(row.env.SCENEWORKS_FLUX3_KLEIN_ORIGINAL_ROOT, original);
      assertComponents(row);
      assert.equal(row.env.SCENEWORKS_FLUX3_KLEIN_REPOSITORY, FLUX3_REPOSITORY);
      assert.equal(row.env.SCENEWORKS_FLUX3_KLEIN_REVISION, FLUX3_REVISION);
      assert.equal(row.artifact.variant, tier);
      assert.ok(row.inventoryFiles.includes("flux3-conversion-receipt.json"));
    }
  }
  for (const tier of ["fp8r", "nvfp4"]) {
    const root = path.join(original, "variants", tier);
    await stage(root, ["config.json", "model.safetensors", "hf_quant_config.json", "manifest.json"]);
    const repository = path.dirname(path.dirname(original));
    const blobs = path.join(repository, "blobs");
    await mkdir(blobs, { recursive: true });
    const blob = path.join(blobs, `named-${tier}`);
    await writeFile(blob, tinySafetensors());
    await rm(path.join(root, "model.safetensors"));
    await symlink(blob, path.join(root, "model.safetensors"), "file");
    const row = await classify("candle", tier);
    assert.equal(row.status, "runnable", row.reason);
    assertComponents(row);
    assert.equal(row.inventoryTrustedRoot, repository);
    assert.ok((await hashAnchorInventory(row)).bytes > 0);
  }
  process.env.SCENEWORKS_FLUX3_KLEIN_DERIVED_ROOT = path.join(data, "explicit-missing");
  assert.equal((await classify("candle", "q4")).status, "weights_missing", "explicit root overrides the data-dir default");
  delete process.env.SCENEWORKS_FLUX3_KLEIN_DERIVED_ROOT;
  // Inventory provenance includes real external files, not merely package metadata.
  const bound = await classify("candle", "q4");
  const first = await hashAnchorInventory(bound);
  const reordered = await hashAnchorInventory({ ...bound, externalComponents: [...bound.externalComponents].reverse() });
  assert.equal(first.sha256, reordered.sha256);
  assert.equal(first.bytes, reordered.bytes);
  assert.equal(first.files, 10, "five package files, four encoder files, one AE file");
  await writeFile(path.join(original, "text_encoder/model.safetensors"), "changed-encoder-bytes");
  const encoderChanged = await hashAnchorInventory(bound);
  assert.notEqual(encoderChanged.sha256, first.sha256);
  await writeFile(path.join(original, "ae.safetensors"), "changed-ae-bytes");
  assert.notEqual((await hashAnchorInventory(bound)).sha256, encoderChanged.sha256);
  // External components remain mandatory even for a whole converted package.
  await rm(path.join(original, "ae.safetensors"));
  await assert.rejects(hashAnchorInventory(bound), /ENOENT/);
  const missingAe = await classify("candle", "q4");
  assert.equal(missingAe.status, "weights_missing");
  assert.match(missingAe.reason, /ae.safetensors/);
  await stage(original, ["ae.safetensors"]);
  await writeFile(path.join(original, "text_encoder/model.safetensors.index.json"), JSON.stringify({ weight_map: { a: "missing-shard.safetensors" } }));
  const partial = await classify("mlx", "q8");
  assert.equal(partial.status, "weights_missing");
  assert.match(partial.reason, /missing-shard/);
});

test("Anima's nested HF split snapshot inventories its own repository blobs", async (t) => {
  const models = (await readManifestModels()).filter(model => model.id === "anima_base");
  const download = models[0].downloads.find(row => row.repo === "circlestone-labs/Anima");
  const hub = await fakeHub([[download.repo, download.revision, "split_files"]], { empty: true });
  t.after(() => rm(hub, { recursive: true, force: true }));
  const snapshot = snapshotPath(hub, download.repo, download.revision);
  const root = path.join(snapshot, "split_files");
  const repository = path.dirname(path.dirname(snapshot));
  const blobs = path.join(repository, "blobs");
  await mkdir(blobs, { recursive: true });
  const files = PROVIDER_FAMILIES.anima_base.requiredTierFiles;
  for (const [index, relative] of files.entries()) {
    const blob = path.join(blobs, `blob-${index}`);
    const target = path.join(root, relative);
    await writeFile(blob, tinySafetensors());
    await mkdir(path.dirname(target), { recursive: true });
    await symlink(blob, target, "file");
  }
  const row = await classifyAnchor("anima_base:bf16:mlx", { provider: "anima_base" }, {
    models, backend: "mlx", hubs: [hub], current: new Map(), captured: new Map(),
  });
  assert.equal(row.status, "runnable", row.reason);
  assert.equal(row.inventoryTrustedRoot, repository);
  const inventory = await hashAnchorInventory(row);
  assert.equal(inventory.files, files.length);
  assert.equal(inventory.bytes, tinySafetensors().length * files.length);

  const outside = path.join(hub, "another-repository-blob");
  await writeFile(outside, tinySafetensors());
  const target = path.join(root, files[0]);
  await rm(target);
  await symlink(outside, target, "file");
  await assert.rejects(hashAnchorInventory(row), /escaped its trusted root/);
});

test("FLUX3 base probes retain base identity and refuse unpinned conversions on both lanes", async (t) => {
  const data = await mkdtemp(path.join(tmpdir(), "flux3-base-unverified-"));
  t.after(() => rm(data, { recursive: true, force: true }));
  const prior = Object.fromEntries(["SCENEWORKS_DATA_DIR", "SCENEWORKS_FLUX3_KLEIN_DERIVED_ROOT"].map(key => [key, process.env[key]]));
  t.after(() => { for (const [key, value] of Object.entries(prior)) { if (value === undefined) delete process.env[key]; else process.env[key] = value; } });
  process.env.SCENEWORKS_DATA_DIR = data;
  delete process.env.SCENEWORKS_FLUX3_KLEIN_DERIVED_ROOT;
  const hub = await fakeHub([[FLUX3_REPOSITORY, FLUX3_REVISION]], { empty: true });
  const models = [{ id: "flux3_klein_base", downloads: [{ provider: "huggingface", repo: FLUX3_BASE_REPOSITORY, revision: FLUX3_BASE_REVISION, variant: "bf16", files: [] }] }];
  const classify = (backend, tier) => classifyAnchor(`flux3_klein_base:${tier}:${backend}`, { provider: "flux3_klein_base" }, { models, backend, hubs: [hub], current: new Map(), captured: new Map() });
  const original = snapshotPath(hub, FLUX3_BASE_REPOSITORY, FLUX3_BASE_REVISION);
  const stage = async (root, files) => { for (const file of files) { await mkdir(path.dirname(path.join(root, file)), { recursive: true }); await writeFile(path.join(root, file), file.endsWith(".safetensors") ? tinySafetensors() : "synthetic-not-weights"); } };
  for (const backend of ["candle", "mlx"]) {
    const missing = await classify(backend, "bf16");
    assert.equal(missing.status, "weights_missing");
    assert.match(missing.reason, /flux-3-image-klein-base.*pinned original/);
    assert.ok(missing.roots.some(row => row.path === original));
  }
  await stage(original, ["config.json", "model.safetensors", "ae.safetensors", "text_encoder/config.json", "text_encoder/tokenizer.json", "text_encoder/tokenizer_config.json", "text_encoder/model.safetensors"]);
  for (const backend of ["candle", "mlx"]) {
    const row = await classify(backend, "bf16");
    assert.equal(row.status, "runnable", row.reason); // Shape probe only, NOT a render or byte proof.
    assert.equal(row.env.SCENEWORKS_FLUX3_KLEIN_REPOSITORY, FLUX3_BASE_REPOSITORY);
    assert.equal(row.env.SCENEWORKS_FLUX3_KLEIN_REVISION, FLUX3_BASE_REVISION);
    assert.equal(row.env.SCENEWORKS_FLUX3_KLEIN_ORIGINAL_ROOT, original);
    assert.deepEqual(Object.keys(row.env).filter(key => key.startsWith("SCENEWORKS_ADAPTER_COMPONENT_")).sort(), [
      "SCENEWORKS_ADAPTER_COMPONENT_AUTOENCODER",
      "SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER",
    ]);
    for (const tier of ["q4", "q8"]) {
      // A self-reported conversion receipt and plausible files cannot replace independent pins.
      const unverified = path.join(data, "models", "derived", "flux3_klein_base", tier, flux3Conversion(backend, tier));
      await stage(unverified, ["config.json", "model.safetensors", "flux3-conversion-receipt.json", "LICENSE.md", "NOTICE.md"]);
      const missing = await classify(backend, tier);
      assert.equal(missing.status, "weights_missing");
      assert.match(missing.reason, /verified conversion output size and SHA-256 pins/);
    }
  }
  const verifiedModels = (await readManifestModels()).filter(model => model.id === "flux3_klein_base");
  for (const backend of ["candle", "mlx"]) {
    for (const tier of ["q4", "q8"]) {
      const coordinate = `flux3_klein_base:${tier}:${backend}`;
      const root = path.join(data, "models", "derived", "flux3_klein_base", tier, flux3Conversion(backend, tier));
      const row = await classifyAnchor(coordinate, { provider: "flux3_klein_base" }, {
        models: verifiedModels, backend, hubs: [hub], current: new Map(), captured: new Map(), nativeRoots: new Map([[coordinate, root]]),
      });
      assert.equal(row.status, "runnable", row.reason);
      assert.deepEqual(Object.fromEntries(Object.entries(row.env).filter(([key]) => key.startsWith("SCENEWORKS_ADAPTER_COMPONENT_"))), {
        SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER: path.join(original, "text_encoder"),
        SCENEWORKS_ADAPTER_COMPONENT_AUTOENCODER: path.join(original, "ae.safetensors"),
      });
    }
  }
  for (const tier of ["fp8r", "nvfp4"]) {
    const root = path.join(original, "variants", tier);
    await stage(root, ["config.json", "model.safetensors", "hf_quant_config.json"]);
    const torn = await classify("candle", tier);
    assert.equal(torn.status, "weights_missing");
    assert.match(torn.reason, /manifest.json/);
    await stage(root, ["manifest.json"]);
    const named = await classify("candle", tier);
    assert.equal(named.status, "runnable"); // Probe only.
    assert.deepEqual(Object.keys(named.env).filter(key => key.startsWith("SCENEWORKS_ADAPTER_COMPONENT_")).sort(), [
      "SCENEWORKS_ADAPTER_COMPONENT_AUTOENCODER",
      "SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER",
    ]);
  }
});

test("FLUX3 producer dispatch: all sixteen canonical anchors are published active rows, still unmeasured", async () => {
  const plan = await readPlan();
  const artifactPrerequisites = JSON.parse(await readFile(path.join(ROOT, "docs/testing/sc-26243-terminal-artifact-prerequisites.json"), "utf8"));
  const classification = validateFlux3AnchorPrerequisites({ models: await readManifestModels(), calibrationPlan: plan, artifactPrerequisites });
  assert.equal(classification.requiredCanonicalAnchors, 16);
  assert.equal(classification.activeCanonicalAnchors, 16);
  assert.equal(classification.blockedArtifactCoordinates.length, 0);
  assert.equal(classification.terminalAcceptance, "NOT_PROVEN");
  const blocked = new Map(artifactPrerequisites.obligations.map(row => [row.coordinate, row]));
  const activated = new Map(artifactPrerequisites.activated.map(row => [row.coordinate, row]));
  for (const tier of ["fp8r", "nvfp4"]) {
    const key = `flux3_klein:${tier}:candle`;
    assert.equal(anchorParts(key).tier, tier);
    assert.equal(parseAnchorKey(key).tier, tier);
    assert.equal(planAnchor(plan, key).target.tier, tier);
  }
  for (const tier of ["q3", "fp8", "fp8r_extra", "nvfp4_extra", "dense"]) {
    const key = `flux3_klein:${tier}:candle`;
    assert.throws(() => anchorParts(key), /not an anchor key/);
    assert.throws(() => parseAnchorKey(key), /anchor key/);
    const invalid = { ...plan, anchors: { [key]: plan.anchors["flux3_klein:bf16:candle"] } };
    assert.throws(() => validatePlan(invalid), /anchor plan is invalid/);
  }
  const genericRunner = await readFile(path.join(ROOT, "crates/sceneworks-memory-adapter/src/generic_runner.rs"), "utf8");
  assert.match(genericRunner, /run_registered_route/);
  assert.match(genericRunner, /\.load\(/);
  const arms = await adapterArms();
  for (const backend of ["candle", "mlx"]) {
    const providers = arms[backend];
    assert.ok(providers.includes("flux3_klein"), `${backend} must register flux3_klein in typed SGA capabilities`);
    assert.ok(providers.includes("flux3_klein_base"), `${backend} must register flux3_klein_base in typed SGA capabilities`);
    const base = plan.anchors[`flux3_klein_base:bf16:${backend}`];
    assert.equal(base.provider, "flux3_klein_base");
    assert.equal(base.calibrationFingerprint, `flux3-klein-base-${backend}-cfg-source-v1`);
    assert.equal(base.fixture, `flux3-klein-base-${backend}-bf16-1024-seed26243-step50`);
    assert.deepEqual(base.geometry, { width: 1024, height: 1024, batch: 1, frames: 1 });
    assert.equal(base.loadShape, "eager_materialization");
    for (const tier of ["bf16", "q4", "q8", ...(backend === "candle" ? ["fp8r", "nvfp4"] : [])]) {
      const row = plan.anchors[`flux3_klein:${tier}:${backend}`];
      assert.ok(row);
      assert.equal(row.fixture, `flux3-klein-${backend}-${tier}-1024-seed26243-step16`);
      assert.deepEqual(row.geometry, { width: 1024, height: 1024, batch: 1, frames: 1 });
      assert.equal(row.provider, "flux3_klein");
      assert.equal(row.loadShape, "eager_materialization");
      const baseKey = `flux3_klein_base:${tier}:${backend}`;
      const activeBaseTier = plan.anchors[baseKey];
      const blockedBaseTier = blocked.get(baseKey);
      assert.notEqual(Boolean(activeBaseTier), Boolean(blockedBaseTier), `${baseKey} must be in exactly one required inventory`);
      assert.equal(blockedBaseTier, undefined, "every base tier is published");
      // The base quants were artifact prerequisites; each is activated by its genuine conversion
      // evidence, which stays unmeasured.
      assert.equal(activated.has(baseKey), ["q4", "q8"].includes(tier));
      if (activated.has(baseKey)) assert.equal(activated.get(baseKey).measurement, "NOT_RUN");
      const baseTier = activeBaseTier ?? blockedBaseTier?.plannedAnchor;
      assert.ok(baseTier, `base ${backend}:${tier} is a REQUIRED canonical anchor`);
      assert.equal(baseTier.provider, "flux3_klein_base");
      assert.equal(baseTier.fixture, `flux3-klein-base-${backend}-${tier}-1024-seed26243-step50`);
      assert.deepEqual(baseTier.geometry, row.geometry);
      const suffix = tier === "bf16" ? "" : tier === "q4" || tier === "q8"
        ? backend === "candle" ? `-ggml-${tier === "q4" ? "q4-1" : "q8-0"}` : `-mlx-affine-${tier}-g64`
        : `-${tier}`;
      assert.equal(baseTier.calibrationFingerprint, `flux3-klein-base-${backend}-cfg-source-v1${suffix}`);
      if (activeBaseTier) assert.equal(planAnchor(plan, baseKey).target.modelId, "flux3_klein_base");
      else assert.equal(plan.anchors[baseKey], undefined, "blocked artifacts cannot enter the executable anchor plan");
    }
  }
});

// The pinned source and both co-requisites must be complete before provisioning.
// Only the converted native bundle is runnable; keep the original and both component inventories.
test("a Supra2 cell binds the upstream checkpoint and both pinned components on both lanes", async () => {
  const encoder = SUPRA2_COMPONENTS[0];
  const vae = SUPRA2_COMPONENTS[1];
  const encoderRevision = "1".repeat(40);
  const vaeRevision = "2".repeat(40);
  const models = [{
    id: "supra2_img",
    downloads: [
      { provider: "huggingface", repo: SUPRA2_REPOSITORY, revision: REVISION, files: SUPRA2_SOURCE_FILES },
      { provider: "huggingface", repo: encoder.repo, revision: encoderRevision, coRequisite: true, componentId: "text_encoder", files: encoder.files },
      { provider: "huggingface", repo: vae.repo, revision: vaeRevision, coRequisite: true, componentId: "vae", files: vae.files },
    ],
  }];
  const family = PROVIDER_FAMILIES.supra2_img;
  assert.deepEqual([...family.arms].sort(), ["candle", "mlx"]);
  for (const backend of family.arms) {
    const artifact = familyArtifact(family, backend, "bf16");
    assert.equal(artifact.layout, "flat", backend);
    assert.deepEqual(artifactRootSuffix(artifact, "bf16"), [], `${backend}: never a tier folder`);
    assert.equal(requiredComponentsFor(family, backend).length, 2, backend);
  }
  const hub = await fakeHub([[SUPRA2_REPOSITORY, REVISION]], { empty: true });
  const snapshot = snapshotPath(hub, SUPRA2_REPOSITORY, REVISION);
  const stage = async (dir, files) => {
    await mkdir(dir, { recursive: true });
    for (const file of files) await writeFile(path.join(dir, file), file.endsWith(".safetensors") ? tinySafetensors() : "w");
  };
  const classify = (backend, nativeRoots) => classifyAnchor(`supra2_img:bf16:${backend}`, { provider: "supra2_img" },
    { models, backend, hubs: [hub], current: new Map(), captured: new Map(), nativeRoots });

  // The snapshot directory exists, but not the checkpoint.
  await writeFile(path.join(snapshot, "README.md"), "w");
  const noSource = await classify("mlx");
  assert.equal(noSource.status, "weights_missing");
  assert.match(noSource.reason, /is missing model_final_ema\.pt/);

  await stage(snapshot, SUPRA2_SOURCE_FILES);
  const noEncoder = await classify("candle");
  assert.equal(noEncoder.status, "weights_missing");
  assert.match(noEncoder.reason, /^no google\/flan-t5-base@/);

  const encoderRoot = snapshotPath(hub, encoder.repo, encoderRevision);
  await stage(encoderRoot, ["config.json", "model.safetensors"]);
  const tornEncoder = await classify("mlx");
  assert.equal(tornEncoder.status, "weights_missing");
  assert.match(tornEncoder.reason, /is missing tokenizer\.json/);
  await stage(encoderRoot, ["tokenizer.json"]);
  const vaeRoot = snapshotPath(hub, vae.repo, vaeRevision);
  await stage(vaeRoot, vae.files);
  for (const backend of ["mlx", "candle"]) {
    const pending = await classify(backend);
    assert.equal(pending.status, "weights_missing");
    assert.deepEqual(pending.nativeProvision, {
      coordinate: `supra2_img:bf16:${backend}`, source: snapshot, action: "provision_supra2_native",
      tier: "bf16", textEncoder: encoderRoot, vae: vaeRoot,
    });
    const bundle = path.join(hub, `converted-${backend}`);
    const roots = new Map([[pending.nativeProvision.coordinate, bundle]]);
    await stage(bundle, ["supra2_bundle.json", "denoiser.safetensors"]);
    const tornBundle = await classify(backend, roots);
    assert.equal(tornBundle.status, "weights_missing");
    assert.match(tornBundle.reason, /conditioning.safetensors/);
    await stage(bundle, ["conditioning.safetensors"]);
    const row = await classify(backend, roots);
    assert.equal(row.status, "runnable", row.reason);
    assert.deepEqual(row.env, {
      SCENEWORKS_SUPRA2_IMG_REPOSITORY: SUPRA2_REPOSITORY,
      SCENEWORKS_SUPRA2_IMG_REVISION: REVISION,
      SCENEWORKS_SUPRA2_IMG_ROOT: bundle,
      SCENEWORKS_ADAPTER_REPOSITORY: SUPRA2_REPOSITORY,
      SCENEWORKS_ADAPTER_REVISION: REVISION,
      SCENEWORKS_ADAPTER_WEIGHTS_ROOT: bundle,
      SCENEWORKS_SUPRA2_IMG_COMPONENT_TEXT_ENCODER: encoderRoot,
      SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER: encoderRoot,
      SCENEWORKS_SUPRA2_IMG_COMPONENT_VAE: vaeRoot,
      SCENEWORKS_ADAPTER_COMPONENT_VAE: vaeRoot,
    });
    assert.deepEqual(row.inventoryFiles, ["supra2_bundle.json", "denoiser.safetensors", "conditioning.safetensors"]);
    assert.equal(row.inventoryTrustedRoot, bundle);
    assert.deepEqual(row.sideComponentInventory.map(component => component.root), [encoderRoot, vaeRoot, snapshot]);
  }
});

// sc-24217. The fourth override source reads gen-core's compatibility default — and ONLY when the
// entry point names no `strategies` at all; every other shape is no evidence.
test("a compatibility-default contract reads as Resident alone, and nothing else does", () => {
  const plain = "pub fn c() -> MemoryProviderContract { MemoryProviderContract::compatibility_default(ID, b) }";
  const support = compatibilityDefaultSupport(plain);
  assert.equal(support("resident"), "Implemented");
  for (const rung of ["staged_residency", "bounded_decode", "bounded_attention", "bounded_transformer_residency"]) {
    assert.equal(support(rung), "Missing", rung);
  }
  assert.equal(compatibilityDefaultSupport(`${plain}\nfn f(c: &mut C) { c.strategies = vec![]; }`), null);
  assert.equal(compatibilityDefaultSupport("fn c() { MemoryProviderContract { strategies: x() } }"), null);
  // A comment naming the default is not the default.
  assert.equal(compatibilityDefaultSupport("// MemoryProviderContract::compatibility_default(\nfn c() {}"), null);
});

test("classification: runnable anchors carry the adapter env family and the canonical tier root", async () => {
  const hub = await fakeHub([
    ["SceneWorks/qwen-image-mlx", REVISION, "q4"],
    ["SceneWorks/minimax-h3-mlx", REVISION, "q4"],
    ["MiniMaxAI/MiniMax-H3", UPSTREAM],
    ["SceneWorks/ltx-2.5-mlx", REVISION],
  ]);
  // sc-22738: a MiniMax cell is runnable only when the files the pinned loader opens are actually
  // there — the two DiT partitions and the packed text encoder in the tier root, and the six dense
  // documents in the upstream one. A bare directory tree is what this host really had, and what
  // `--list` used to call runnable.
  await stageMinimaxFiles(hub, "q4");
  await stageLtx25SnapshotEntries(hub);
  const context = { models: fakeModels(), backend: "mlx", hubs: [hub], current: new Map(), captured: new Map() };
  const qwen = await classifyAnchor("qwen_image:q4:mlx", { provider: "qwen_image" }, context);
  assert.equal(qwen.status, "runnable");
  assert.equal(qwen.physical, true, "the Qwen MLX arm needs the physical receipt session");
  assert.equal(qwen.sourceCapture, true, "and therefore the raw-log pair the receipt is written into");
  assert.deepEqual(qwen.env, {
    SCENEWORKS_QWEN_IMAGE_REPOSITORY: "SceneWorks/qwen-image-mlx",
    SCENEWORKS_QWEN_IMAGE_REVISION: REVISION,
    SCENEWORKS_QWEN_IMAGE_ROOT: snapshotPath(hub, "SceneWorks/qwen-image-mlx", REVISION, "q4"),
    SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/qwen-image-mlx",
    SCENEWORKS_ADAPTER_REVISION: REVISION,
    SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/qwen-image-mlx", REVISION, "q4"),
  });

  const minimax = await classifyAnchor("minimax_h3:q4:mlx", { provider: "minimax_h3" }, context);
  assert.equal(minimax.status, "runnable");
  assert.equal(minimax.physical, false);
  assert.equal(minimax.sourceCapture, false, "the MiniMax arm emits no sourceCapture; a raw-log pair would make the harness refuse the render");
  assert.equal(minimax.env.SCENEWORKS_MINIMAX_H3_UPSTREAM_ROOT, snapshotPath(hub, "MiniMaxAI/MiniMax-H3", UPSTREAM));
  assert.equal(minimax.env.SCENEWORKS_MINIMAX_H3_UPSTREAM_REVISION, UPSTREAM);

  const ltx = await classifyAnchor("ltx_2_5:q4:mlx", { provider: "ltx_2_5" }, context);
  assert.equal(ltx.status, "runnable");
  assert.equal(ltx.ltx25SnapshotRoot, snapshotPath(hub, "SceneWorks/ltx-2.5-mlx", REVISION));
  assert.deepEqual(ltx.env, {}, "the harness binds LTX-2.5's artifact roots itself");
  // sc-22738: NOT `physical` (the harness demands the currency receipt for qwen_image alone) but it
  // does emit a sourceCapture, so `measureAnchor` owes it the capture-dir pair.
  assert.equal(ltx.physical, false);
  assert.equal(ltx.sourceCapture, true, "mlx_ltx25.rs emits a physical_mlx sourceCapture on every run");
  const ltxCandle = await classifyAnchor("ltx_2_5:q4:candle", { provider: "ltx_2_5_distilled" }, {
    ...context, backend: "candle",
  });
  assert.equal(ltxCandle.status, "runnable", ltxCandle.reason);
  assert.equal(ltxCandle.sourceCapture, false, "the candle LTX-2.5 arm emits none; a raw-log pair would make the harness refuse it");

  const missingTier = await classifyAnchor("qwen_image:q8:mlx", { provider: "qwen_image" }, context);
  assert.equal(missingTier.status, "weights_missing");
  assert.match(missingTier.reason, /q8 on this host/);
});

// sc-22738. CUDA campaign run 34356681566 lost `qwen_image:bf16:candle` to `text encoder contract
// mismatch … field architecture_header expected qwen2_5_vl_text` against a `bf16/text_encoder`
// whose pinned revision is byte-identical to the one the same contract accepted for
// `qwen_image_edit_2511` on the same box: a partial shard set (no `model-00001-of-00004`, so no
// `model.layers.0.*`) is the only artifact that fails that signature, and `--list` had called the
// cell runnable because the tier-root probe asks only whether the directory holds a file. A sharded
// component's own index names the shards the engine will open, so an index naming an absent shard
// is `weights_missing` — named shard by shard — and eligible for the resuming `--download-missing`.
test("classification: a tier root whose safetensors index names an absent shard is weights_missing, not runnable", async () => {
  const hub = await fakeHub([["SceneWorks/qwen-image-mlx", REVISION, "q4"]]);
  const tierRoot = snapshotPath(hub, "SceneWorks/qwen-image-mlx", REVISION, "q4");
  const textEncoder = path.join(tierRoot, "text_encoder");
  await mkdir(textEncoder, { recursive: true });
  await writeFile(path.join(textEncoder, "model.safetensors.index.json"), JSON.stringify({
    metadata: { total_size: 2 },
    weight_map: {
      "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
      "model.layers.0.self_attn.q_proj.bias": "model-00001-of-00002.safetensors",
      "model.norm.weight": "model-00002-of-00002.safetensors",
    },
  }));
  await writeFile(path.join(textEncoder, "model-00002-of-00002.safetensors"), tinySafetensors());
  // Kolors' upstream index spelling is a shard index too; a derived dot-directory is not walked.
  await writeFile(path.join(tierRoot, "model.safetensors.index.fp16.json"), "");
  assert.equal(SAFETENSORS_INDEX_PATTERN.test("model.safetensors.index.fp16.json"), true);
  assert.equal(SAFETENSORS_INDEX_PATTERN.test("model.safetensors"), false);
  assert.equal(SAFETENSORS_INDEX_PATTERN.test("config.json"), false);
  const cache = path.join(textEncoder, ".candle-device-format-v1");
  await mkdir(cache, { recursive: true });
  await writeFile(path.join(cache, "model.safetensors.index.json"), JSON.stringify({ weight_map: { x: "gone.safetensors" } }));

  assert.deepEqual(await missingIndexedShards(tierRoot), [
    "model.safetensors.index.fp16.json (unreadable: Unexpected end of JSON input)",
    path.join("text_encoder", "model-00001-of-00002.safetensors"),
  ]);

  const context = { models: fakeModels(), backend: "mlx", hubs: [hub], current: new Map(), captured: new Map() };
  const partial = await classifyAnchor("qwen_image:q4:mlx", { provider: "qwen_image" }, context);
  assert.equal(partial.status, "weights_missing");
  assert.match(partial.reason, /is missing model\.safetensors\.index\.fp16\.json \(unreadable: .*\), text_encoder[\\/]model-00001-of-00002\.safetensors, which its own safetensors shard index names beside it; the mirror is partial and --download-missing resumes it$/);

  // Complete the mirror and the same root is runnable again: the probe is derived from the
  // artifact's own inventory, not a per-family declaration.
  await writeFile(path.join(textEncoder, "model-00001-of-00002.safetensors"), tinySafetensors());
  await writeFile(path.join(tierRoot, "model.safetensors.index.fp16.json"), JSON.stringify({ weight_map: {} }));
  assert.deepEqual(await missingIndexedShards(tierRoot), []);
  const complete = await classifyAnchor("qwen_image:q4:mlx", { provider: "qwen_image" }, context);
  assert.equal(complete.status, "runnable", complete.reason);
});

// sc-22738. The campaign lost a booked `minimax_h3:bf16:mlx` capture to
// `read …/models--MiniMaxAI--MiniMax-H3/snapshots/<rev>/text_encoder: No such file or directory`.
// `--list` had called the cell runnable because the upstream probe asked only whether the snapshot
// DIRECTORY existed — and the dense tree staged on that host holds `vae/`, `audio_vae/`,
// `tokenizer/` and `FL2VA/` but no `text_encoder/`. The loader's reads are declared now, per tier,
// in both roots, so an incomplete mirror is refused by name before anything is scheduled.
test("a minimax cell whose snapshot is missing a file the loader opens is weights_missing, by name", async () => {
  const layout = [
    ["SceneWorks/minimax-h3-mlx", REVISION, "q4"],
    ["SceneWorks/minimax-h3-mlx", REVISION, "bf16"],
    ["MiniMaxAI/MiniMax-H3", UPSTREAM],
  ];
  const planned = { provider: "minimax_h3" };

  // The exact host condition: everything but the dense text encoder. bf16 takes its TE from the
  // upstream root, so bf16 is refused — and q4 takes its own from the tier root, so q4 is NOT.
  const holed = await fakeHub(layout);
  await stageMinimaxFiles(holed, "q4");
  await stageMinimaxFiles(holed, "bf16", { omit: [MINIMAX_TEXT_ENCODER_CONFIG] });
  const context = (hub) => ({ models: fakeModels(), backend: "mlx", hubs: [hub], current: new Map(), captured: new Map() });
  const refused = await classifyAnchor("minimax_h3:bf16:mlx", planned, context(holed));
  assert.equal(refused.status, "weights_missing", refused.reason);
  assert.match(refused.reason, /text_encoder\/config\.json/);
  assert.ok(
    refused.reason.includes(snapshotPath(holed, "MiniMaxAI/MiniMax-H3", UPSTREAM)),
    `the refusal names the root it probed: ${refused.reason}`,
  );
  const unaffected = await classifyAnchor("minimax_h3:q4:mlx", planned, context(holed));
  assert.equal(unaffected.status, "runnable", unaffected.reason);

  // The reference entry rides the same declarations — it stages the tier tree at every tier and
  // still loads the dense root — so its bf16 cell is refused for the same missing file.
  const ref = await classifyAnchor("minimax_h3_ref:bf16:mlx", planned, context(holed));
  assert.equal(ref.status, "weights_missing", ref.reason);
  assert.match(ref.reason, /text_encoder\/config\.json/);

  // Each declared file, one at a time: dropping ANY of them refuses the cell, and no single one of
  // them is load-bearing for the others. A blanket "the snapshot is there" probe passes all of these.
  for (const file of [...MINIMAX_UPSTREAM_ROOT_FILES, ...MINIMAX_TEXT_ENCODER_FILES]) {
    const hub = await fakeHub(layout);
    await stageMinimaxFiles(hub, "bf16", { omit: [file] });
    const row = await classifyAnchor("minimax_h3:bf16:mlx", planned, context(hub));
    assert.equal(row.status, "weights_missing", `${file}: ${row.reason}`);
    assert.ok(row.reason.includes(file), `${file}: ${row.reason}`);
  }
  for (const file of [...MINIMAX_TIER_DIT_FILES, ...MINIMAX_TEXT_ENCODER_FILES]) {
    const hub = await fakeHub(layout);
    await stageMinimaxFiles(hub, "q4", { omit: [file] });
    const row = await classifyAnchor("minimax_h3:q4:mlx", planned, context(hub));
    assert.equal(row.status, "weights_missing", `${file}: ${row.reason}`);
    assert.ok(row.reason.includes(file), `${file}: ${row.reason}`);
  }

  // And a COMPLETE install is still runnable on both tiers, with the same env family as before.
  const whole = await fakeHub(layout);
  await stageMinimaxFiles(whole, "q4");
  await stageMinimaxFiles(whole, "bf16");
  for (const tier of ["q4", "bf16"]) {
    const row = await classifyAnchor(`minimax_h3:${tier}:mlx`, planned, context(whole));
    assert.equal(row.status, "runnable", `${tier}: ${row.reason}`);
    assert.equal(row.env.SCENEWORKS_MINIMAX_H3_UPSTREAM_ROOT, snapshotPath(whole, "MiniMaxAI/MiniMax-H3", UPSTREAM));
    assert.equal(row.env.SCENEWORKS_MINIMAX_H3_ROOT, snapshotPath(whole, "SceneWorks/minimax-h3-mlx", REVISION, tier));
    assert.equal(row.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT, row.env.SCENEWORKS_MINIMAX_H3_UPSTREAM_ROOT);
    assert.equal(row.env.SCENEWORKS_ADAPTER_COMPONENT_TRANSFORMER, path.join(row.tierRoot, "transformer"));
    if (tier === "q4") assert.equal(row.env.SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER, path.join(row.tierRoot, "text_encoder"));
    else assert.equal(row.env.SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER, undefined);
  }
});

test("packed Candle H3 calibration binds the upstream shared VAEs and staged tier components", async t => {
  const models = await readManifestModels();
  const repo = "SceneWorks/minimax-h3-candle";
  const upstreamRepo = "MiniMaxAI/MiniMax-H3";
  const hub = await mkdtemp(path.join(tmpdir(), "catalog-h3-candle-"));
  t.after(() => rm(hub, { recursive: true, force: true }));
  const upstream = snapshotPath(hub, upstreamRepo, tierDownload(models, "minimax_h3", upstreamRepo, "q4").revision);
  const stage = async (dir, files) => {
    for (const file of files) {
      await mkdir(path.dirname(path.join(dir, file)), { recursive: true });
      const content = file.endsWith(".safetensors") ? tinySafetensors()
        : file.endsWith(".safetensors.index.json") ? JSON.stringify({ weight_map: { weight: "weights.safetensors" } })
        : "{}";
      await writeFile(path.join(dir, file), content);
    }
  };
  await stage(upstream, [...MINIMAX_UPSTREAM_ROOT_FILES, "vae/weights.safetensors", "audio_vae/weights.safetensors"]);
  const context = { models, backend: "candle", hubs: [hub], current: new Map(), captured: new Map() };
  const resolve = tier => classifyAnchor(`minimax_h3:${tier}:candle:optimized`, { provider: "minimax_h3" }, context);
  for (const tier of ["q4", "q8"]) {
    const tierRoot = snapshotPath(hub, repo, tierDownload(models, "minimax_h3", repo, tier).revision, tier);
    // Production base Candle routing does not require transformer_ref or duplicate VAEs in the pack.
    await stage(tierRoot, ["transformer/config.json", "transformer/weights.safetensors", ...MINIMAX_TEXT_ENCODER_FILES, "text_encoder/weights.safetensors"]);
    const resolved = await resolve(tier);
    assert.equal(resolved.status, "runnable", resolved.reason);
    assert.equal(resolved.tierRoot, tierRoot);
    assert.equal(resolved.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT, upstream);
    assert.equal(resolved.env.SCENEWORKS_ADAPTER_COMPONENT_TRANSFORMER, path.join(tierRoot, "transformer"));
    assert.equal(resolved.env.SCENEWORKS_ADAPTER_COMPONENT_TEXT_ENCODER, path.join(tierRoot, "text_encoder"));
    assert.equal(resolved.env.SCENEWORKS_ADAPTER_COMPONENT_VAE, undefined);
    assert.equal(resolved.artifact.repository, repo);
    // The artifact receipt covers the tier and shared upstream weights actually used.
    const before = await hashAnchorInventory(resolved);
    const vae = path.join(upstream, "vae/weights.safetensors");
    const modified = tinySafetensors();
    modified[modified.length - 1] = 42;
    await writeFile(vae, modified);
    assert.notEqual((await hashAnchorInventory(resolved)).sha256, before.sha256);
    await rm(vae);
    const missing = await resolve(tier);
    assert.equal(missing.status, "weights_missing", missing.reason);
    assert.match(missing.reason, /vae\/\*\.safetensors/);
    await stage(upstream, ["vae/weights.safetensors"]);
    await rm(path.join(tierRoot, "text_encoder/weights.safetensors"));
    const missingEncoder = await resolve(tier);
    assert.equal(missingEncoder.status, "weights_missing");
    assert.match(missingEncoder.reason, /text_encoder/);
    await stage(tierRoot, ["text_encoder/weights.safetensors"]);
  }
});

test("the z-image family: the base model has its own env family, and the edit alias loads the Turbo artifact", async () => {
  const hub = await fakeHub([
    ["SceneWorks/z-image-mlx", UPSTREAM, "q8"],
    ["SceneWorks/z-image-turbo-mlx", REVISION, "q4"],
  ]);
  for (const backend of ["mlx", "candle"]) {
    const context = { models: fakeModels(), backend, hubs: [hub], current: new Map(), captured: new Map() };
    const base = await classifyAnchor(`z_image:q8:${backend}`, { provider: "z_image" }, context);
    assert.equal(base.status, "runnable", `${backend}: ${base.reason}`);
    assert.equal(base.physical, false);
    assert.deepEqual(base.env, {
      SCENEWORKS_Z_IMAGE_BASE_REPOSITORY: "SceneWorks/z-image-mlx",
      SCENEWORKS_Z_IMAGE_BASE_REVISION: UPSTREAM,
      SCENEWORKS_Z_IMAGE_BASE_ROOT: snapshotPath(hub, "SceneWorks/z-image-mlx", UPSTREAM, "q8"),
      SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/z-image-mlx",
      SCENEWORKS_ADAPTER_REVISION: UPSTREAM,
      SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/z-image-mlx", UPSTREAM, "q8"),
    }, "the base model must never be served from the Turbo family's env or artifact");
    const baseMissing = await classifyAnchor(`z_image:q4:${backend}`, { provider: "z_image" }, context);
    assert.equal(baseMissing.status, "weights_missing");
    assert.match(baseMissing.reason, /z-image-mlx@.*\/q4 on this host/);

    // The edit anchor's provider is the Turbo engine id; the tier root resolves through the
    // z_image_edit MANIFEST entry (which ships the Turbo weights), not through z_image_turbo's.
    const edit = await classifyAnchor(`z_image_edit:q4:${backend}`, { provider: "z_image_turbo", mode: "edit_image" }, context);
    assert.equal(edit.status, "runnable", `${backend}: ${edit.reason}`);
    assert.equal(edit.modelId, "z_image_edit");
    assert.deepEqual(edit.env, {
      SCENEWORKS_Z_IMAGE_REPOSITORY: "SceneWorks/z-image-turbo-mlx",
      SCENEWORKS_Z_IMAGE_REVISION: REVISION,
      SCENEWORKS_Z_IMAGE_ROOT: snapshotPath(hub, "SceneWorks/z-image-turbo-mlx", REVISION, "q4"),
      SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/z-image-turbo-mlx",
      SCENEWORKS_ADAPTER_REVISION: REVISION,
      SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/z-image-turbo-mlx", REVISION, "q4"),
    });
  }
});

test("each SD3.5 member binds its OWN artifact family on both lanes", async () => {
  // The three members share an engine crate but NOT an artifact: serving a Medium plan from Large
  // weights would re-label Large's peaks as Medium's. A member whose snapshot is absent must be
  // `weights_missing` — never satisfied by a sibling's staged root.
  const hub = await fakeHub([
    ["SceneWorks/sd3.5-large-mlx", REVISION, "q4"],
    ["SceneWorks/sd3.5-large-turbo-mlx", REVISION, "q4"],
  ]);
  for (const backend of ["mlx", "candle"]) {
    const context = { models: fakeModels(), backend, hubs: [hub], current: new Map(), captured: new Map() };
    const large = await classifyAnchor(`sd3_5_large:q4:${backend}`, { provider: "sd3_5_large" }, context);
    assert.equal(large.status, "runnable", `${backend}: ${large.reason}`);
    assert.deepEqual(large.env, {
      SCENEWORKS_SD3_5_LARGE_REPOSITORY: "SceneWorks/sd3.5-large-mlx",
      SCENEWORKS_SD3_5_LARGE_REVISION: REVISION,
      SCENEWORKS_SD3_5_LARGE_ROOT: snapshotPath(hub, "SceneWorks/sd3.5-large-mlx", REVISION, "q4"),
      SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/sd3.5-large-mlx",
      SCENEWORKS_ADAPTER_REVISION: REVISION,
      SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/sd3.5-large-mlx", REVISION, "q4"),
    });

    const turbo = await classifyAnchor(`sd3_5_large_turbo:q4:${backend}`, { provider: "sd3_5_large_turbo" }, context);
    assert.equal(turbo.status, "runnable", `${backend}: ${turbo.reason}`);
    assert.deepEqual(turbo.env, {
      SCENEWORKS_SD3_5_LARGE_TURBO_REPOSITORY: "SceneWorks/sd3.5-large-turbo-mlx",
      SCENEWORKS_SD3_5_LARGE_TURBO_REVISION: REVISION,
      SCENEWORKS_SD3_5_LARGE_TURBO_ROOT: snapshotPath(hub, "SceneWorks/sd3.5-large-turbo-mlx", REVISION, "q4"),
      SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/sd3.5-large-turbo-mlx",
      SCENEWORKS_ADAPTER_REVISION: REVISION,
      SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/sd3.5-large-turbo-mlx", REVISION, "q4"),
    });
    // Turbo is its own env family, so a Large root can never stand in for it.
    assert.notDeepEqual(Object.keys(turbo.env), Object.keys(large.env));

    // Medium's snapshot is NOT staged on this fake hub: it must report missing under its OWN
    // repository, not fall back to a sibling's.
    const medium = await classifyAnchor(`sd3_5_medium:q8:${backend}`, { provider: "sd3_5_medium" }, context);
    assert.equal(medium.status, "weights_missing", `${backend}: ${medium.reason}`);
    assert.match(medium.reason, /SceneWorks\/sd3\.5-medium-mlx@[0-9a-f]{8}\/q8/);
  }
});

// sc-22734 review. Nine `_fast` MLX cells hard-fail at capture — after the load, hours into a
// booked session — when a `_fast` tier root carries no `distill_merged.json`: both engines withhold
// the production calibration identity without it, so the harness sees an identity mismatch rather
// than a classification. `classifyAnchor` now reads the marker off the resolved tier root and
// refuses the cell by name before anything is scheduled.
test("a _fast sensenova tier root without the pre-merge marker is refused by name, not scheduled", async () => {
  const REPO = "SceneWorks/sensenova-u1-8b-infographic-v3-fast-mlx";
  const models = [
    { id: "sensenova_u1_8b_infographic_v3_fast", downloads: [{ repo: REPO, revision: REVISION, variant: "q4", files: ["q4/*"] }] },
    { id: "sensenova_u1_8b_infographic_v3", downloads: [{ repo: "SceneWorks/sensenova-u1-8b-infographic-v3-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] }] },
  ];
  const hub = await fakeHub([
    [REPO, REVISION, "q4"],
    ["SceneWorks/sensenova-u1-8b-infographic-v3-mlx", REVISION, "q4"],
  ]);
  const planned = { provider: "sensenova_u1_8b_fast" };
  for (const backend of ["mlx", "candle"]) {
    const context = { models, backend, hubs: [hub], current: new Map(), captured: new Map() };

    // The marker is absent: refused by NAME, and the reason cites the file and the root.
    const refused = await classifyAnchor(`sensenova_u1_8b_infographic_v3_fast:q4:${backend}`, planned, context);
    assert.equal(refused.status, "weights_missing", `${backend}: ${refused.reason}`);
    assert.match(refused.reason, new RegExp(SENSENOVA_DISTILL_MERGED_MARKER.replace(".", "\\.")));
    assert.match(refused.reason, /calibration identity/);
    assert.ok(
      refused.reason.includes(snapshotPath(hub, REPO, REVISION, "q4")),
      `${backend}: the refusal names the tier root it probed`,
    );

    // The QUALITY route declares no marker requirement, so the same hub runs it — proving the
    // probe is scoped to the `_fast` rows and is not a new blanket requirement.
    const quality = await classifyAnchor(
      `sensenova_u1_8b_infographic_v3:q4:${backend}`,
      { provider: "sensenova_u1_8b" },
      context,
    );
    assert.equal(quality.status, "runnable", `${backend}: ${quality.reason}`);
  }

  // Write the marker and the same cell becomes runnable on both lanes.
  await writeFile(path.join(snapshotPath(hub, REPO, REVISION, "q4"), SENSENOVA_DISTILL_MERGED_MARKER), "{}\n");
  for (const backend of ["mlx", "candle"]) {
    const context = { models, backend, hubs: [hub], current: new Map(), captured: new Map() };
    const runnable = await classifyAnchor(`sensenova_u1_8b_infographic_v3_fast:q4:${backend}`, planned, context);
    assert.equal(runnable.status, "runnable", `${backend}: ${runnable.reason}`);
    assert.equal(runnable.env.SCENEWORKS_SENSENOVA_U1_8B_INFOGRAPHIC_V3_FAST_ROOT, snapshotPath(hub, REPO, REVISION, "q4"));
  }
});

// Every `_fast` family row declares the marker requirement, and no quality row does — derived from
// the table, so a seventh route added to either half is covered with no edit here.
test("the marker requirement is declared on exactly the _fast sensenova family rows", () => {
  const sensenova = Object.entries(PROVIDER_FAMILIES).filter(([, row]) =>
    typeof row.provider === "string" && row.provider.startsWith("sensenova_u1_8b"));
  assert.ok(sensenova.length > 0, "the table declares SenseNova rows");
  for (const [modelId, row] of sensenova) {
    const expected = row.provider === "sensenova_u1_8b_fast" ? [SENSENOVA_DISTILL_MERGED_MARKER] : undefined;
    assert.deepEqual(row.requiredTierFiles, expected, modelId);
  }
});

test("the flux2-klein family: two catalog models on one provider id resolve their OWN artifacts", async () => {
  const hub = await fakeHub([
    ["SceneWorks/flux2-klein-9b-mlx", REVISION, "q8"],
    ["SceneWorks/flux2-klein-9b-kv-mlx", UPSTREAM, "q8"],
  ]);
  for (const backend of ["mlx", "candle"]) {
    const context = { models: fakeModels(), backend, hubs: [hub], current: new Map(), captured: new Map() };
    const base = await classifyAnchor(`flux2_klein_9b:q8:${backend}`, { provider: "flux2_klein_9b" }, context);
    assert.equal(base.status, "runnable", `${backend}: ${base.reason}`);
    assert.deepEqual(base.env, {
      SCENEWORKS_FLUX2_KLEIN_REPOSITORY: "SceneWorks/flux2-klein-9b-mlx",
      SCENEWORKS_FLUX2_KLEIN_REVISION: REVISION,
      SCENEWORKS_FLUX2_KLEIN_ROOT: snapshotPath(hub, "SceneWorks/flux2-klein-9b-mlx", REVISION, "q8"),
      SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/flux2-klein-9b-mlx",
      SCENEWORKS_ADAPTER_REVISION: REVISION,
      SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/flux2-klein-9b-mlx", REVISION, "q8"),
    });
    // The KV model shares `provider` with the row above and MUST NOT share its artifact family:
    // a KV plan served from the base rehost would re-label the base checkpoint's peaks.
    const kv = await classifyAnchor(`flux2_klein_9b_kv:q8:${backend}`, { provider: "flux2_klein_9b" }, context);
    assert.equal(kv.status, "runnable", `${backend}: ${kv.reason}`);
    assert.equal(kv.provider, "flux2_klein_9b", "both models load through one engine provider id");
    assert.deepEqual(kv.env, {
      SCENEWORKS_FLUX2_KLEIN_KV_REPOSITORY: "SceneWorks/flux2-klein-9b-kv-mlx",
      SCENEWORKS_FLUX2_KLEIN_KV_REVISION: UPSTREAM,
      SCENEWORKS_FLUX2_KLEIN_KV_ROOT: snapshotPath(hub, "SceneWorks/flux2-klein-9b-kv-mlx", UPSTREAM, "q8"),
      SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/flux2-klein-9b-kv-mlx",
      SCENEWORKS_ADAPTER_REVISION: UPSTREAM,
      SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/flux2-klein-9b-kv-mlx", UPSTREAM, "q8"),
    });
    // And the per-model override never leaks back into the shared row.
    assert.equal(providerFamily("flux2_klein_9b", "flux2_klein_9b").env, "FLUX2_KLEIN");
    assert.equal(providerFamily("flux2_klein_9b", "flux2_klein_9b_kv").env, "FLUX2_KLEIN_KV");
    assert.equal(providerFamily("flux2_klein_9b", "flux2_klein_9b_kv").variants, undefined);
    const missing = await classifyAnchor(`flux2_klein_9b_kv:q4:${backend}`, { provider: "flux2_klein_9b" }, context);
    assert.equal(missing.status, "weights_missing");
    assert.match(missing.reason, /flux2-klein-9b-kv-mlx@.*\/q4 on this host/);
  }
});

// sc-22728: the Qwen edit family is two catalog ids on ONE engine provider and ONE rehost, and the
// Lightning id needs a SECOND root the manifest does not ship (the pinned distill LoRA). Both roots
// must be derived, on both lanes, and neither id may be served without its own.
test("the qwen edit family derives the tier root on both lanes, and Lightning also derives its pinned distill LoRA", async () => {
  const lora = PROVIDER_FAMILIES.qwen_image_edit.sideArtifact.qwen_image_edit_2511_lightning;
  const hub = await fakeHub([
    ["SceneWorks/qwen-image-edit-2511-mlx", REVISION, "q4"],
    [lora.repo, lora.revision],
  ]);
  await stageQwenLightningLora(hub);
  for (const backend of ["mlx", "candle"]) {
    const context = { models: fakeModels(), backend, hubs: [hub], current: new Map(), captured: new Map() };
    const planned = { provider: "qwen_image_edit", mode: "edit_image" };
    const base = await classifyAnchor(`qwen_image_edit_2511:q4:${backend}`, planned, context);
    assert.equal(base.status, "runnable", `${backend}: ${base.reason}`);
    assert.equal(base.physical, false);
    assert.equal(base.sourceCapture, false, "the edit arm emits no sourceCapture, whatever it shares with qwen_image");
    assert.deepEqual(base.env, {
      SCENEWORKS_QWEN_IMAGE_EDIT_REPOSITORY: "SceneWorks/qwen-image-edit-2511-mlx",
      SCENEWORKS_QWEN_IMAGE_EDIT_REVISION: REVISION,
      SCENEWORKS_QWEN_IMAGE_EDIT_ROOT: snapshotPath(hub, "SceneWorks/qwen-image-edit-2511-mlx", REVISION, "q4"),
      SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/qwen-image-edit-2511-mlx",
      SCENEWORKS_ADAPTER_REVISION: REVISION,
      SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/qwen-image-edit-2511-mlx", REVISION, "q4"),
    }, "the production id loads the tier root and nothing else");

    const lightning = await classifyAnchor(`qwen_image_edit_2511_lightning:q4:${backend}`, planned, context);
    assert.equal(lightning.status, "runnable", `${backend}: ${lightning.reason}`);
    assert.equal(lightning.env.SCENEWORKS_QWEN_IMAGE_EDIT_ROOT, base.env.SCENEWORKS_QWEN_IMAGE_EDIT_ROOT, "one shared checkpoint");
    assert.equal(lightning.env.SCENEWORKS_QWEN_EDIT_LIGHTNING_LORA_REPOSITORY, lora.repo);
    assert.equal(lightning.env.SCENEWORKS_QWEN_EDIT_LIGHTNING_LORA_REVISION, lora.revision);
    assert.equal(
      lightning.env.SCENEWORKS_QWEN_EDIT_LIGHTNING_LORA_ROOT,
      snapshotPath(hub, lora.repo, lora.revision),
      "the distill LoRA snapshot, at the revision the engine pins",
    );
  }
  // Without the distill snapshot the Lightning cell is `weights_missing` — measurable, but not
  // runnable on this host — while the production id stays runnable off the same tier root.
  const tierOnly = await fakeHub([["SceneWorks/qwen-image-edit-2511-mlx", REVISION, "q4"]]);
  const context = { models: fakeModels(), backend: "mlx", hubs: [tierOnly], current: new Map(), captured: new Map() };
  const planned = { provider: "qwen_image_edit", mode: "edit_image" };
  assert.equal((await classifyAnchor("qwen_image_edit_2511:q4:mlx", planned, context)).status, "runnable");
  const missing = await classifyAnchor("qwen_image_edit_2511_lightning:q4:mlx", planned, context);
  assert.equal(missing.status, "weights_missing");
  assert.match(missing.reason, /Qwen-Image-Edit-2511-Lightning@/);
});

// sc-22738. The campaign lost all three `qwen_image_edit_2511_lightning:*:mlx` captures to
// `memory-strategy provider adapter: the Lightning distill LoRA is not at …-4steps-V1.0-bf16.safetensors`.
// `--list` had called them runnable because the side-artifact probe asked only whether the SNAPSHOT
// existed — and the snapshot staged on that host carries the 8-step distill, not the pinned 4-step
// one the arm joins. A present snapshot is not the pinned file.
test("a Lightning cell whose distill snapshot lacks the pinned LoRA file is weights_missing, by name", async () => {
  const lora = QWEN_EDIT_LIGHTNING_LORA;
  const planned = { provider: "qwen_image_edit", mode: "edit_image" };
  const layout = [
    ["SceneWorks/qwen-image-edit-2511-mlx", REVISION, "q4"],
    [lora.repo, lora.revision],
  ];
  // The exact host condition: the snapshot is there, holding the WRONG step count.
  const holed = await fakeHub(layout);
  await stageQwenLightningLora(holed, "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors");
  const context = (hub) => ({ models: fakeModels(), backend: "mlx", hubs: [hub], current: new Map(), captured: new Map() });
  const refused = await classifyAnchor("qwen_image_edit_2511_lightning:q4:mlx", planned, context(holed));
  assert.equal(refused.status, "weights_missing", refused.reason);
  assert.match(refused.reason, new RegExp(lora.file.replaceAll(".", "\\.")), "the reason names the file the arm opens");
  assert.ok(refused.reason.includes(snapshotPath(holed, lora.repo, lora.revision)), "and the literal root it looked in");
  // The base id shares the tier root and attaches no LoRA, so it is untouched by the refusal.
  assert.equal((await classifyAnchor("qwen_image_edit_2511:q4:mlx", planned, context(holed))).status, "runnable");
  // And with the pinned file staged, the same cell is runnable — the probe is the file, not the name.
  const complete = await fakeHub(layout);
  await stageQwenLightningLora(complete);
  const row = await classifyAnchor("qwen_image_edit_2511_lightning:q4:mlx", planned, context(complete));
  assert.equal(row.status, "runnable", row.reason);
});

// sc-22738. The same class of miss on the other two families whose arms open something the tier or
// snapshot probe never looked at: the LTX-2.5 stage-two refinement LoRA and stock enhancer, and the
// InstantID identity stack's staged files. A directory that exists but is half-staged is exactly as
// unloadable as an absent one, and calling either `runnable` books a capture that cannot open.
test("an LTX-2.5 snapshot missing what the arm opens beside the load root is weights_missing, by name", async () => {
  const context = (hub, backend) => ({ models: fakeModels(), backend, hubs: [hub], current: new Map(), captured: new Map() });
  // MLX needs both; Candle attaches the LoRA and never opens the enhancer.
  const noLora = await fakeHub([[LTX25_REPOSITORY, REVISION, "distilled"]]);
  await stageLtx25SnapshotEntries(noLora, { omit: [LTX25_DEV_REFINEMENT_LORA] });
  for (const [backend, provider] of [["mlx", "ltx_2_5"], ["candle", "ltx_2_5_distilled"]]) {
    const row = await classifyAnchor(`ltx_2_5:q4:${backend}`, { provider }, context(noLora, backend));
    assert.equal(row.status, "weights_missing", `${backend}: ${row.reason}`);
    assert.match(row.reason, /distilled_lora\/ltx-2\.5-22b-distilled-lora-450-bf16\.safetensors/);
  }
  const noEnhancer = await fakeHub([[LTX25_REPOSITORY, REVISION, "distilled"]]);
  await stageLtx25SnapshotEntries(noEnhancer, { omit: [LTX25_ENHANCER_DIR] });
  const mlx = await classifyAnchor("ltx_2_5:q4:mlx", { provider: "ltx_2_5" }, context(noEnhancer, "mlx"));
  assert.equal(mlx.status, "weights_missing", mlx.reason);
  assert.match(mlx.reason, /enhancer/);
  const candle = await classifyAnchor("ltx_2_5:q4:candle", { provider: "ltx_2_5_distilled" }, context(noEnhancer, "candle"));
  assert.equal(candle.status, "runnable", "the Candle arm never opens the enhancer, so it must not be required of it");

  // A snapshot carrying only `distilled/q4` must classify `q8` and `bf16` as `weights_missing`
  // so `--download-missing` fetches the missing tier instead of booking a doomed capture.
  const onlyQ4 = await fakeHub([[LTX25_REPOSITORY, REVISION, "distilled"]]);
  await stageLtx25SnapshotEntries(onlyQ4, { tiers: ["q4"] });
  assert.equal((await classifyAnchor("ltx_2_5:q4:candle", { provider: "ltx_2_5_distilled" }, context(onlyQ4, "candle"))).status, "runnable");
  const missingBf16 = await classifyAnchor("ltx_2_5:bf16:candle", { provider: "ltx_2_5_distilled" }, context(onlyQ4, "candle"));
  assert.equal(missingBf16.status, "weights_missing");
  assert.match(missingBf16.reason, /is missing distilled\/bf16/);
});

/** Stage the three main tensors `candle-gen-sdxl` opens in one SDXL tier root (sc-22738). */
async function stageSdxlTierMainTensors(hub, repo, revision, tier) {
  for (const file of SDXL_TIER_MAIN_TENSORS[tier]) {
    const target = snapshotPath(hub, repo, revision, tier, ...file.split("/"));
    await mkdir(path.dirname(target), { recursive: true });
    await writeFile(target, tinySafetensors());
  }
}

test("an InstantID cell whose staged identity stack is missing a file is weights_missing, by name", async () => {
  const hub = await fakeHub([
    ["SceneWorks/realvisxl-mlx", REVISION, "q4"],
    ...SDXL_COMPONENTS.map(({ repo }) => [repo, UPSTREAM]),
  ]);
  await stageSdxlTierMainTensors(hub, "SceneWorks/realvisxl-mlx", REVISION, "q4");
  const weights = await mkdtemp(path.join(tmpdir(), "instantid-weights-"));
  const controlnet = await mkdtemp(path.join(tmpdir(), "instantid-controlnet-"));
  const instantIdEnvKeys = ["SCENEWORKS_INSTANTID_WEIGHTS", "SCENEWORKS_INSTANTID_CONTROLNET"];
  const previous = Object.fromEntries(instantIdEnvKeys.map(key => [key, process.env[key]]));
  process.env.SCENEWORKS_INSTANTID_WEIGHTS = weights;
  process.env.SCENEWORKS_INSTANTID_CONTROLNET = controlnet;
  try {
    const planned = { provider: "instantid" };
    const context = { models: fakeModels(), backend: "mlx", hubs: [hub], current: new Map(), captured: new Map() };
    // Two empty directories: what `--list` used to call a staged identity stack.
    const bare = await classifyAnchor("instantid_realvisxl:q4:mlx", planned, context);
    assert.equal(bare.status, "weights_missing", bare.reason);
    assert.match(bare.reason, new RegExp(INSTANTID_IDENTITY_BUNDLE_FILES[0].replaceAll(".", "\\.")));
    // The bundle complete, the IdentityNet directory still empty: refused on its own file.
    for (const file of INSTANTID_IDENTITY_BUNDLE_FILES) await writeFile(path.join(weights, file), "weights");
    const half = await classifyAnchor("instantid_realvisxl:q4:mlx", planned, context);
    assert.equal(half.status, "weights_missing", half.reason);
    assert.match(half.reason, new RegExp(INSTANTID_CONTROLNET_WEIGHT_FILE.replaceAll(".", "\\.")));
    await writeFile(path.join(controlnet, INSTANTID_CONTROLNET_WEIGHT_FILE), "weights");
    const incomplete = await classifyAnchor("instantid_realvisxl:q4:mlx", planned, context);
    assert.equal(incomplete.status, "weights_missing");
    assert.match(incomplete.reason, /config\.json/);
    await writeFile(path.join(controlnet, "config.json"), "{}");
    const row = await classifyAnchor("instantid_realvisxl:q4:mlx", planned, context);
    assert.equal(row.status, "runnable", row.reason);
    assert.equal(row.env.SCENEWORKS_INSTANTID_WEIGHTS, weights);
    assert.equal(row.env.SCENEWORKS_INSTANTID_CONTROLNET, controlnet);
  } finally {
    // Preserve Windows environment-key semantics; restore only this fixture's overrides.
    for (const [key, value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
});

// sc-22738 — the SDXL family's own half-staged case, and the one that cost four cells. An SDXL tier
// root ALWAYS holds a `config.json` per component, so `directoryHasFiles` said yes to a root with
// no weights in it at all: the cell classified `runnable`, `--download-missing` skipped it (a
// runnable anchor is never re-fetched), and the load died four seconds in with a bare
// `The system cannot find the path specified. (os error 3)` — no path, no `unsupported:` prefix,
// because the engine's header reader falls through to `read_dir` on the absent file.
test("an SDXL tier root holding its JSONs but not its weights is weights_missing, and NAMES the tensor", async () => {
  const context = (hub) => ({
    models: fakeModels(), backend: "candle", hubs: [hub], current: new Map(), captured: new Map(),
    sdxlRoutes: null,
  });
  for (const [tier, tensor] of [
    ["q4", "unet/diffusion_pytorch_model.safetensors"],
    ["bf16", "unet/diffusion_pytorch_model.fp16.safetensors"],
  ]) {
    // `fakeHub` stages a file in the tier root, which is exactly the shape that used to pass.
    const hub = await fakeHub([
      ["SceneWorks/illustrious-xl-v1-mlx", REVISION, tier],
      ...SDXL_COMPONENTS.map(({ repo }) => [repo, UPSTREAM]),
    ]);
    const key = `illustrious_xl_v1:${tier}:candle`;
    const bare = await classifyAnchor(key, { provider: "sdxl" }, context(hub));
    assert.equal(bare.status, "weights_missing", `${key}: ${bare.reason}`);
    assert.match(bare.reason, new RegExp(tensor.replaceAll(".", "\\.")));

    // Stage what the engine opens and the same host is runnable — this is a host condition the
    // fetch can clear, never a permanent refusal.
    await stageSdxlTierMainTensors(hub, "SceneWorks/illustrious-xl-v1-mlx", REVISION, tier);
    const staged = await classifyAnchor(key, { provider: "sdxl" }, context(hub));
    assert.equal(staged.status, "runnable", `${key}: ${staged.reason}`);
  }
});

// sc-22738 — and a snapshot carrying the repository's own `.gitattributes` is STILL runnable. The
// dotfile is not the host's problem to declare: the fetch excludes it (`HF_DOTFILE_EXCLUDES`) and
// the inventory hash ignores it, so a cell is never demoted for holding one.
test("a staged snapshot carrying a .gitattributes is runnable, and the dotfile is not inventoried", async () => {
  const hub = await fakeHub([
    ["SceneWorks/illustrious-xl-v1-mlx", REVISION, "q4"],
    ...SDXL_COMPONENTS.map(({ repo }) => [repo, UPSTREAM]),
  ]);
  await stageSdxlTierMainTensors(hub, "SceneWorks/illustrious-xl-v1-mlx", REVISION, "q4");
  const tierRoot = snapshotPath(hub, "SceneWorks/illustrious-xl-v1-mlx", REVISION, "q4");
  const clean = await hashArtifactInventory(tierRoot);
  await writeFile(path.join(snapshotPath(hub, "SceneWorks/illustrious-xl-v1-mlx", REVISION), ".gitattributes"), "lfs\n");
  await writeFile(path.join(tierRoot, ".gitattributes"), "lfs\n");

  const row = await classifyAnchor("illustrious_xl_v1:q4:candle", { provider: "sdxl" }, {
    models: fakeModels(), backend: "candle", hubs: [hub], current: new Map(), captured: new Map(),
    sdxlRoutes: null,
  });
  assert.equal(row.status, "runnable", row.reason);
  assert.deepEqual(await hashArtifactInventory(tierRoot), clean, "a dotfile does not move the receipt");
});

/**
 * sc-22738. One SDXL-family model in the fixture manifest's shape: a tiered rehost plus the three
 * caller-staged components as co-requisites, exactly as the shipped manifest declares them.
 */
const SDXL_FIXTURE_MODEL = {
  id: "sdxl",
  downloads: [
    { repo: "SceneWorks/sdxl-base-mlx", revision: REVISION, variant: "q4", files: ["q4/*"] },
    ...SDXL_COMPONENTS.map(({ repo }) => ({ repo, revision: UPSTREAM, coRequisite: true, files: ["*"] })),
  ],
};

// sc-22738: a co-requisite is a co-requisite of the ENGINE that opens it, not of the model id. The
// two upstream SDXL components were bound on BOTH lanes, so an MLX `sdxl`/`realvisxl`/`illustrious`
// cell was booked `weights_missing` for a `laion/CLIP-ViT-bigG-14…` (or fp16-fix VAE) snapshot that
// `mlx-gen-sdxl` never opens: it declares `required_components: &[]` (mlx-gen-sdxl/src/model.rs:167)
// and loads `tokenizer/`, `tokenizer_2/` and `vae/` out of its own tier root
// (mlx-gen-sdxl/src/loader.rs:29-30,277,293). Only `candle-gen-sdxl` declares them
// (candle-gen-sdxl/src/lib.rs:593 → pipeline.rs:186-190), and only the candle adapter binary binds
// their env vars. The row must reflect what THIS lane's engine requires.
test("an SDXL co-requisite is required only on the lane whose engine opens it", async () => {
  const models = [...fakeModels(), SDXL_FIXTURE_MODEL];
  // Everything staged EXCEPT the CLIP-bigG tokenizer — the snapshot the MLX cells were blocked on.
  const bigG = "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k";
  const hub = await fakeHub([
    ["SceneWorks/sdxl-base-mlx", REVISION, "q4"],
    ...SDXL_COMPONENTS.filter(({ repo }) => repo !== bigG).map(({ repo }) => [repo, UPSTREAM]),
  ]);
  // The tier root is FULLY staged (sc-22738 `requiredTierFiles`), so the only thing either lane can
  // still be missing is the co-requisite — which is the whole question this case asks.
  await stageSdxlTierMainTensors(hub, "SceneWorks/sdxl-base-mlx", REVISION, "q4");
  const context = (backend) => ({ models, backend, hubs: [hub], current: new Map(), captured: new Map() });

  const mlx = await classifyAnchor("sdxl:q4:mlx", { provider: "sdxl" }, context("mlx"));
  assert.equal(mlx.status, "runnable", `the MLX engine never opens ${bigG}: ${mlx.reason}`);
  // Not merely "not the reason" — the lane binds no component env at all, because it reads none.
  for (const component of SDXL_COMPONENTS) {
    assert.equal(mlx.env[component.env], undefined, `${component.env} must not be bound on the MLX lane`);
  }
  assert.ok(
    !mlx.roots.some((root) => root.label.startsWith("component ")),
    "an MLX SDXL row must not even report a component root it will never read",
  );
  // …and it is not a fetch either: `--download-missing` must never book the component snapshots for
  // a lane that does not need them. `anchorDownloadTargets` names exactly what `classifyAnchor` probes.
  const mlxTargets = anchorDownloadTargets(mlx, models, { platform: "macos" });
  assert.deepEqual(
    mlxTargets.targets.map((target) => target.repo),
    ["SceneWorks/sdxl-base-mlx"],
    "the MLX SDXL cell fetches its tier root and nothing else",
  );

  // The same cell on candle is unchanged: the engine requires all three, so an absent one is
  // `weights_missing`, named.
  const candle = await classifyAnchor("sdxl:q4:candle", { provider: "sdxl" }, context("candle"));
  assert.equal(candle.status, "weights_missing", "candle-gen-sdxl require_components all three");
  assert.match(candle.reason, new RegExp(bigG.replaceAll(".", "\\.")));
  const candleTargets = anchorDownloadTargets(candle, models, { platform: "macos" });
  assert.deepEqual(
    candleTargets.targets.map((target) => target.repo).sort(),
    ["SceneWorks/sdxl-base-mlx", ...SDXL_COMPONENTS.map(({ repo }) => repo)].sort(),
    "the candle SDXL cell fetches its tier root AND all three co-requisites",
  );
});

// The lane split is DATA, not a hard-coded `backend === "candle"`: widen a component's `arms` and
// the requirement comes back on that lane. This is the test that reds if the MLX engine ever
// declares a required component and the table is not widened to match — and the mutation guard on
// the gate itself: drop the `arms` filter in `requiredComponentsFor` and the case above goes red
// while this one stays green, so the two together pin the behaviour in both directions.
test("a component the MLX engine declares is still required of the MLX lane", async () => {
  const models = [...fakeModels(), SDXL_FIXTURE_MODEL];
  const bigG = "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k";
  const hub = await fakeHub([
    ["SceneWorks/sdxl-base-mlx", REVISION, "q4"],
    ...SDXL_COMPONENTS.filter(({ repo }) => repo !== bigG).map(({ repo }) => [repo, UPSTREAM]),
  ]);
  // Fully staged tier root again, so `requiredTierFiles` is satisfied and the component is the only
  // thing left that can hold this cell back.
  await stageSdxlTierMainTensors(hub, "SceneWorks/sdxl-base-mlx", REVISION, "q4");
  // A fixture engine that DOES open the components on both lanes.
  const families = {
    ...PROVIDER_FAMILIES,
    sdxl: {
      ...PROVIDER_FAMILIES.sdxl,
      components: SDXL_COMPONENTS.map((component) => ({ ...component, arms: ["mlx", "candle"] })),
    },
  };
  const row = await classifyAnchor(
    "sdxl:q4:mlx",
    { provider: "sdxl" },
    { models, backend: "mlx", hubs: [hub], current: new Map(), captured: new Map(), families },
  );
  assert.equal(row.status, "weights_missing", "a component the lane's engine opens is still a hard requirement");
  assert.match(row.reason, new RegExp(bigG.replaceAll(".", "\\.")));
  // And a component with no `arms` at all stays lane-blind — the default is unchanged for every
  // other family, which is why nothing but SDXL moves.
  const laneBlind = {
    ...PROVIDER_FAMILIES,
    sdxl: {
      ...PROVIDER_FAMILIES.sdxl,
      components: SDXL_COMPONENTS.map(({ env, repo }) => ({ env, repo })),
    },
  };
  const blind = await classifyAnchor(
    "sdxl:q4:mlx",
    { provider: "sdxl" },
    { models, backend: "mlx", hubs: [hub], current: new Map(), captured: new Map(), families: laneBlind },
  );
  assert.equal(blind.status, "weights_missing", "an undeclared `arms` requires the component on every lane");
});

// The three declarations above are the ADAPTER's own constants, not this script's opinion of them.
// A drift on either side would send a capture at an artifact the arm does not open (or refuse one it
// does), so each is read out of the Rust source and compared.
test("the extra artifacts declared per family are well-formed and bound to the generic runner contract", async () => {
  assert.equal(INSTANTID_IDENTITY_BUNDLE_FILES.length, 3);
  assert.ok(INSTANTID_CONTROLNET_WEIGHT_FILE.endsWith(".safetensors"));
  const instantid = PROVIDER_FAMILIES.instantid_realvisxl.stagedEnv;
  assert.equal(instantid.length, 2);
  assert.ok(instantid.every((entry) => typeof entry.env === "string" && (entry.files ?? []).length > 0), "each staged directory declares env and files");
  assert.ok(LTX25_DEV_REFINEMENT_LORA.endsWith(".safetensors"));
  assert.equal(LTX25_ENHANCER_DIR, "enhancer");
  assert.ok(QWEN_EDIT_LIGHTNING_LORA.file.endsWith(".safetensors"));

  const genericRunner = await readFile(path.join(ROOT, "crates/sceneworks-memory-adapter/src/generic_runner.rs"), "utf8");
  assert.match(genericRunner, /run_registered_route/);
});

// The catalog's `physical` flag and the harness's receipt predicate are two spellings of one rule,
// and sc-22728 added a family that LOOKS like Qwen and must not inherit it. Bind them: the harness
// requires a physical source session for `qwen_image` alone, so exactly that family may carry the
// flag — passing `--raw-log-dir` for any other arm makes the harness refuse the render outright.
test("only the family the harness demands a physical receipt for is marked physical", async () => {
  const harness = await readFile(path.join(ROOT, "scripts/memory-calibration-harness.mjs"), "utf8");
  const predicate = /function requiresPhysicalMlxProvenanceForCurrency\(record\) \{([\s\S]*?)\n\}/.exec(harness);
  assert.ok(predicate, "the harness still declares requiresPhysicalMlxProvenanceForCurrency");
  const named = [...predicate[1].matchAll(/record\.target\.modelId === "([a-z0-9_]+)"/g)].map((match) => match[1]);
  assert.deepEqual(named, ["qwen_image"], "the harness scopes the receipt to exactly one model id");
  assert.deepEqual(
    Object.entries(PROVIDER_FAMILIES).filter(([, family]) => family.physical).map(([id]) => id),
    named,
    "a family marked physical that the harness does not demand a receipt for would make every capture of it fail",
  );
});

// sc-22738. `sourceCapture` is the SECOND half of that rule, and the half the campaign proved was
// missing: it says the arm emits a provider `sourceCapture`, which is what obliges the runner to
// pass `SCENEWORKS_MEMORY_CAPTURE_DIR`/`_SOURCE_PATH_PREFIX` and the harness's
// `--raw-log-dir`/`--source-path-prefix`. The coupling is enforced in BOTH directions
// (`capturePlannedCase`), so an over-declaration is as fatal as an under-declaration: this is a set
// equality, never a subset.
//
// The expected side is DERIVED from the adapter, not spelled here — the mistake being fixed was a
// hand-kept flag that said "qwen only" while `mlx_ltx25.rs` had emitted a `physical_mlx`
// sourceCapture since SC-18783. The walk starts at each `match provider` arm's own entry function
// and follows calls through the MLX bin and its `#[path]` sibling modules, so an arm that grows an
// emission (or loses one) moves this case with no edit here.
function stripRustCommentsForScan(source) {
  return source.replace(/\/\/[^\n]*/g, "").replace(/\/\*[\s\S]*?\*\//g, "");
}

/** Rust with every `#[cfg(test)] mod …{…}` removed — and nothing else: `#[cfg(test)] const X …;`
 *  carries no block, and slicing at the attribute would eat the provider-id consts after it. */
function stripRustTestModules(source) {
  const marker = "#[cfg(test)]";
  for (let from = 0; ;) {
    const at = source.indexOf(marker, from);
    if (at === -1) return source;
    if (!/^\s*(?:pub\s+)?mod\s+/.test(source.slice(at + marker.length))) {
      from = at + marker.length;
      continue;
    }
    const open = source.indexOf("{", at);
    let depth = 0;
    let i = open;
    for (; i < source.length; i += 1) {
      if (source[i] === "{") depth += 1;
      else if (source[i] === "}") { depth -= 1; if (!depth) break; }
    }
    source = source.slice(0, at) + source.slice(i + 1);
    from = at;
  }
}

/** `name -> body` for every top-level `fn` in one Rust source, keyed as the caller spells it. */
function rustFunctionBodies(source, qualify = (name) => name) {
  const bodies = new Map();
  const declaration = /^(?:pub(?:\([a-z]+\))?\s+)?(?:async\s+)?fn\s+([a-z_][A-Za-z0-9_]*)/gm;
  for (let match; (match = declaration.exec(source));) {
    const open = source.indexOf("{", match.index);
    if (open === -1) continue;
    let depth = 0;
    let i = open;
    for (; i < source.length; i += 1) {
      if (source[i] === "{") depth += 1;
      else if (source[i] === "}") { depth -= 1; if (!depth) break; }
    }
    bodies.set(qualify(match[1]), source.slice(open, i + 1));
  }
  return bodies;
}

const RUST_CALL = /\b((?:[a-z_][A-Za-z0-9_]*::)?[a-z_][A-Za-z0-9_]*)\s*\(/g;

test("every MLX sourceCapture declaration satisfies lane and physical-receipt invariants", async () => {
  const mlxProviders = (await adapterArms()).mlx;
  const declared = Object.entries(PROVIDER_FAMILIES)
    .filter(([, family]) => family.sourceCapture)
    .map(([id, family]) => family.provider ?? id)
    .sort();
  assert.ok(declared.length > 0, "expected at least one sourceCapture family declaration");
  for (const provider of declared) {
    assert.ok(mlxProviders.includes(provider), `${provider} is registered in typed MLX capabilities`);
  }
  // Every emitting arm must also declare the MLX lane.
  for (const [id, family] of Object.entries(PROVIDER_FAMILIES)) {
    if (!family.sourceCapture) continue;
    assert.ok(family.arms.includes("mlx"), `${id}: sourceCapture is an MLX-arm fact`);
  }
  // `physical` is the narrower currency rule and cannot hold without the receipt being emitted.
  for (const [id, family] of Object.entries(PROVIDER_FAMILIES)) {
    if (family.physical) assert.equal(family.sourceCapture, true, `${id}: physical implies sourceCapture`);
  }
});

// The Lightning distill LoRA is the one artifact in this table the MANIFEST does not ship, so the
// repository, revision and file name below are a COPY of the worker's own pinned constants. Nothing
// derives one from the other, and a drift would send the capture at a LoRA the Candle engine rejects
// by exact path after a 28-57 GB load. This is that binding, read from both lanes' worker source.
test("the pinned Lightning distill LoRA matches the worker constants on both lanes", async () => {
  const lora = PROVIDER_FAMILIES.qwen_image_edit.sideArtifact.qwen_image_edit_2511_lightning;
  for (const file of [
    "crates/sceneworks-worker/src/image_jobs/qwen.rs",
    "crates/sceneworks-worker/src/image_jobs/qwen_edit_candle.rs",
  ]) {
    const source = await readFile(path.join(ROOT, file), "utf8");
    for (const [label, value] of Object.entries(lora)) {
      if (label === "env") continue;
      assert.ok(
        source.includes(`"${value}"`),
        `${file} does not name the ${label} ${JSON.stringify(value)} this table pins`,
      );
    }
  }
});

test("every family's derived env names and declared arms match typed SGA capabilities", async () => {
  const armsByBackend = await adapterArms();
  let checked = 0;
  for (const [id, family] of Object.entries(PROVIDER_FAMILIES)) {
    const provider = family.provider ?? id;
    const envFamilies = [
      family.env,
      family.upstream?.env,
      family.components?.env,
      ...Object.values(family.variants ?? {}).map((variant) => variant.env),
      ...Object.values(family.sideArtifact ?? {}).map((side) => side.env),
      ...Object.values(family.overlayArtifact ?? {}).map((side) => side.env),
    ].filter(Boolean);
    if (envFamilies.length === 0) {
      assert.ok(family.ltx25, `${id} declares neither an env family nor the LTX-2.5 harness binding`);
      continue;
    }
    for (const arm of family.arms) {
      assert.ok(
        armsByBackend[arm]?.includes(provider),
        `${id}: ${arm} typed SGA capabilities must register provider ${provider}`,
      );
      const laneEnvFamilies = [
        ...new Set(
          ["bf16", "q4", "q8"]
            .map((tier) => familyArtifact(family, arm, tier).env)
            .filter(Boolean),
        ),
        ...envFamilies.filter((env) => env !== family.env),
      ];
      for (const env of laneEnvFamilies) {
        assert.match(env, /^[A-Z0-9_]+$/, `${id}:${arm}: invalid env family ${env}`);
        checked += 1;
      }
    }
  }
  assert.ok(checked >= 15, `expected the whole table to be covered, checked ${checked} families`);
});

test("the flux.1 family: the two base providers bind their own artifacts, and PuLID rides the dev backbone plus a staged identity bundle", async () => {
  const hub = await fakeHub([["SceneWorks/flux1-dev-mlx", REVISION, "q4"]]);
  const previous = process.env.SCENEWORKS_PULID_WEIGHTS;
  try {
    for (const backend of ["mlx", "candle"]) {
      // A FRESH bundle per lane: the staging steps below are cumulative, so a shared directory
      // would let the second lane skip straight past the two `weights_missing` cases.
      const bundle = await mkdtemp(path.join(tmpdir(), "catalog-pulid-"));
      const context = { models: fakeModels(), backend, hubs: [hub], current: new Map(), captured: new Map() };
      const dev = await classifyAnchor(`flux_dev:q4:${backend}`, { provider: "flux1_dev" }, context);
      assert.equal(dev.status, "runnable", `${backend}: ${dev.reason}`);
      assert.deepEqual(dev.env, {
        SCENEWORKS_FLUX1_DEV_REPOSITORY: "SceneWorks/flux1-dev-mlx",
        SCENEWORKS_FLUX1_DEV_REVISION: REVISION,
        SCENEWORKS_FLUX1_DEV_ROOT: snapshotPath(hub, "SceneWorks/flux1-dev-mlx", REVISION, "q4"),
        SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/flux1-dev-mlx",
        SCENEWORKS_ADAPTER_REVISION: REVISION,
        SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/flux1-dev-mlx", REVISION, "q4"),
      });

      // The identity stack is not a manifest download on either lane, so the anchor binds the
      // operator's staged bundle through the same env both worker lanes honour. Unset or
      // incomplete is `weights_missing` — never a "runnable" cell that cannot actually run.
      delete process.env.SCENEWORKS_PULID_WEIGHTS;
      const unstaged = await classifyAnchor(`pulid_flux_dev:q4:${backend}`, { provider: "pulid_flux" }, context);
      assert.equal(unstaged.status, "weights_missing");
      assert.match(unstaged.reason, /SCENEWORKS_PULID_WEIGHTS is unset/);

      process.env.SCENEWORKS_PULID_WEIGHTS = bundle;
      const partial = await classifyAnchor(`pulid_flux_dev:q4:${backend}`, { provider: "pulid_flux" }, context);
      assert.equal(partial.status, "weights_missing");
      assert.match(partial.reason, /is missing pulid_flux_v0\.9\.1\.safetensors/);

      for (const file of PROVIDER_FAMILIES.pulid_flux.bundle.files) {
        await writeFile(path.join(bundle, file), "weights");
      }
      const pulid = await classifyAnchor(`pulid_flux_dev:q4:${backend}`, { provider: "pulid_flux" }, context);
      assert.equal(pulid.status, "runnable", `${backend}: ${pulid.reason}`);
      assert.equal(pulid.physical, false);
      assert.deepEqual(pulid.env, {
        // The PuLID backbone IS the FLUX.1-dev artifact, so it shares that env family — the way
        // z_image_edit shares the Turbo family — and its tier root resolves through the
        // `pulid_flux_dev` MANIFEST entry, not through `flux_dev`'s.
        SCENEWORKS_FLUX1_DEV_REPOSITORY: "SceneWorks/flux1-dev-mlx",
        SCENEWORKS_FLUX1_DEV_REVISION: REVISION,
        SCENEWORKS_FLUX1_DEV_ROOT: snapshotPath(hub, "SceneWorks/flux1-dev-mlx", REVISION, "q4"),
        SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/flux1-dev-mlx",
        SCENEWORKS_ADAPTER_REVISION: REVISION,
        SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/flux1-dev-mlx", REVISION, "q4"),
        SCENEWORKS_PULID_WEIGHTS: bundle,
        SCENEWORKS_ADAPTER_IDENTITY_ENCODER: path.join(bundle, "pulid_flux_v0.9.1.safetensors"),
        SCENEWORKS_ADAPTER_IDENTITY_EVA: path.join(bundle, "eva02_clip_l_336.safetensors"),
        SCENEWORKS_ADAPTER_IDENTITY_FACE_DIR: bundle,
      });
    }
  } finally {
    if (previous === undefined) delete process.env.SCENEWORKS_PULID_WEIGHTS;
    else process.env.SCENEWORKS_PULID_WEIGHTS = previous;
  }
});

test("the sana family binds a different artifact per lane", async () => {
  const hub = await fakeHub([
    ["SceneWorks/Sana_1600M_1024px_mlx", REVISION, "q4"],
    ["Efficient-Large-Model/Sana_1600M_1024px_diffusers", UPSTREAM],
  ]);
  const context = (backend) => ({ models: fakeModels(), backend, hubs: [hub], current: new Map(), captured: new Map() });

  // MLX: the packed turnkey, descended into the planned tier.
  const mlx = await classifyAnchor("sana_1600m:q4:mlx", { provider: "sana_1600m" }, context("mlx"));
  assert.equal(mlx.status, "runnable", mlx.reason);
  assert.deepEqual(mlx.env, {
    SCENEWORKS_SANA_REPOSITORY: "SceneWorks/Sana_1600M_1024px_mlx",
    SCENEWORKS_SANA_REVISION: REVISION,
    SCENEWORKS_SANA_ROOT: snapshotPath(hub, "SceneWorks/Sana_1600M_1024px_mlx", REVISION, "q4"),
    SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/Sana_1600M_1024px_mlx",
    SCENEWORKS_ADAPTER_REVISION: REVISION,
    SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/Sana_1600M_1024px_mlx", REVISION, "q4"),
  });

  // Candle: the upstream dense snapshot, at its ROOT — no tier component, because that is what
  // `resolve_weights_dir` hands `candle-gen-sana` and what its `validate_immutable_root` requires.
  // Its pinned inventory includes `.gitattributes`, so a snapshot missing it is classified as
  // `weights_missing` and `--download-missing` omits dotfile exclusions for this target.
  const candleMissingGitattributes = await classifyAnchor(
    "sana_1600m:bf16:candle",
    { provider: "sana_1600m" },
    context("candle"),
  );
  assert.equal(candleMissingGitattributes.status, "weights_missing");
  assert.match(candleMissingGitattributes.reason, /\.gitattributes/);
  const { targets: sanaTargets } = anchorDownloadTargets(
    { modelId: "sana_1600m", provider: "sana_1600m", backend: "candle", tier: "bf16" },
    fakeModels(),
    { platform: "windows" },
  );
  assert.equal(sanaTargets.length, 1);
  assert.equal(sanaTargets[0].includeDotfiles, true);
  assert.ok(!hfDownloadArgv(sanaTargets[0], "/hub").includes("--exclude"));

  await writeFile(
    path.join(snapshotPath(hub, "Efficient-Large-Model/Sana_1600M_1024px_diffusers", UPSTREAM), ".gitattributes"),
    "*.safetensors filter=lfs diff=lfs merge=lfs -text\n",
  );
  const candle = await classifyAnchor("sana_1600m:bf16:candle", { provider: "sana_1600m" }, context("candle"));
  assert.equal(candle.status, "runnable", candle.reason);
  assert.deepEqual(candle.env, {
    SCENEWORKS_SANA_DENSE_REPOSITORY: "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
    SCENEWORKS_SANA_DENSE_REVISION: UPSTREAM,
    SCENEWORKS_SANA_DENSE_ROOT: snapshotPath(hub, "Efficient-Large-Model/Sana_1600M_1024px_diffusers", UPSTREAM),
    SCENEWORKS_ADAPTER_REPOSITORY: "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
    SCENEWORKS_ADAPTER_REVISION: UPSTREAM,
    SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "Efficient-Large-Model/Sana_1600M_1024px_diffusers", UPSTREAM),
  });
  assert.equal(candle.roots.find((root) => root.label === "snapshot root").path, candle.env.SCENEWORKS_SANA_DENSE_ROOT);
});

// sc-22731 review guard: the repository literal each family names is duplicated in the adapter's
// lib.rs, and the env family label is duplicated in whichever adapter binary serves that lane.
// Nothing bound the three copies. This parses the Rust and asserts they agree, so editing one alone
// reds here instead of on a capture host with the weights already staged.
test("every sana family repository and lane matches the manifest and typed SGA capabilities", async () => {
  const models = await readManifestModels();
  const modelById = new Map(models.map((m) => [m.id, m]));
  const arms = await adapterArms();
  const family = (id) => PROVIDER_FAMILIES[id];
  const expected = new Set(
    ["sana_1600m", "sana_sprint_1600m"].flatMap((id) =>
      family(id).arms.map((backend) => `${id}:${backend}`),
    ),
  );
  const checked = new Set();
  for (const id of ["sana_1600m", "sana_sprint_1600m"]) {
    const model = modelById.get(id);
    assert.ok(model, `${id} exists in builtin.models.jsonc`);
    const downloadRepos = new Set((model.downloads ?? []).map((d) => d.repo));
    for (const backend of family(id).arms) {
      const artifact = family(id).lanes?.[backend] ?? family(id);
      assert.ok(
        downloadRepos.has(artifact.repo),
        `${id}:${backend}: ${artifact.repo} is not in builtin.models.jsonc downloads`,
      );
      assert.ok(
        arms[backend].includes(family(id).provider ?? id),
        `${id}:${backend}: provider not registered in typed SGA capabilities`,
      );
      checked.add(`${id}:${backend}`);
    }
  }
  assert.deepEqual([...checked].sort(), [...expected].sort());
  assert.ok(expected.size > 0, "the sweep must actually visit the two families");
});

// sc-22725: LTX-2.5 reaches the two lanes under two engine ids off ONE public snapshot. Both
// families must therefore derive the same snapshot root, on their own lane and on no other.
test("the LTX-2.5 family derives the same snapshot root on both lanes, under each lane's engine id", async () => {
  const hub = await fakeHub([["SceneWorks/ltx-2.5-mlx", REVISION, "distilled"]]);
  await stageLtx25SnapshotEntries(hub);
  const expected = snapshotPath(hub, "SceneWorks/ltx-2.5-mlx", REVISION);
  for (const [backend, provider] of [["mlx", "ltx_2_5"], ["candle", "ltx_2_5_distilled"]]) {
    const context = { models: fakeModels(), backend, hubs: [hub], current: new Map(), captured: new Map() };
    for (const tier of ["q4", "q8", "bf16"]) {
      const row = await classifyAnchor(`ltx_2_5:${tier}:${backend}`, { provider }, context);
      assert.equal(row.status, "runnable", `${backend} ${tier}: ${row.reason}`);
      assert.equal(row.ltx25SnapshotRoot, expected, "the harness is handed the snapshot, not a tier root");
      assert.deepEqual(row.env, {}, "LTX-2.5 carries no adapter env family; the harness binds it");
      assert.equal(row.physical, false);
      // sc-22738: the MLX arm emits a `physical_mlx` sourceCapture on every run and the Candle arm
      // emits none, so the raw-log pair is owed to one lane and refused on the other.
      assert.equal(row.sourceCapture, backend === "mlx", `${backend} ${tier}`);
    }
    // The other lane's engine id must NOT be served here: an arm is per-family, not per-model.
    const crossed = await classifyAnchor(
      `ltx_2_5:q4:${backend}`,
      { provider: backend === "mlx" ? "ltx_2_5_distilled" : "ltx_2_5" },
      context,
    );
    assert.equal(crossed.status, "no_adapter_arm", `${backend} must not serve the other lane's engine id`);
  }
});

// sc-22725 review: the lane→engine-id mapping is written down TWICE — the harness refuses a plan row
// through `LTX25_LANE_PROVIDERS` (memory-calibration-harness.mjs), the catalog runner classifies one
// through `PROVIDER_FAMILIES[*].arms` — and nothing bound the two. Editing either alone produces a
// lane the harness will prepare but the runner will not schedule, or the reverse, with every test in
// both files still green. This is that binding.
test("LTX25_LANE_PROVIDERS and PROVIDER_FAMILIES agree on which lane serves which LTX-2.5 engine id", () => {
  for (const [backend, provider] of Object.entries(LTX25_LANE_PROVIDERS)) {
    const family = PROVIDER_FAMILIES[provider];
    assert.ok(family, `the harness routes ${backend} to ${provider}, which is not a provider family`);
    assert.equal(family.ltx25, true, `${provider} must be an LTX-2.5 family`);
    assert.deepEqual(
      family.arms,
      [backend],
      `${provider} must be served by exactly the lane the harness binds its snapshot for`,
    );
  }
  assert.deepEqual(
    Object.entries(PROVIDER_FAMILIES).filter(([, family]) => family.ltx25).map(([id]) => id).sort(),
    Object.values(LTX25_LANE_PROVIDERS).slice().sort(),
    "no family may claim the LTX-2.5 snapshot without a lane in LTX25_LANE_PROVIDERS to bind it",
  );
});

test("classification refuses what no adapter arm or the harness cannot serve, and skips what is done", async () => {
  const hub = await fakeHub([["SceneWorks/z-image-turbo-mlx", REVISION, "q4"]]);
  const base = { models: fakeModels(), backend: "candle", hubs: [hub], current: new Map(), captured: new Map() };
  // sc-22727 gave `flux2_dev` a Candle arm, sc-22729 gave the whole `sdxl` family one and sc-22737
  // gave MiniMax-H3 one, so the no-arm probe moved again — to `ltx_2_3`, whose Candle lane loads
  // under its OWN engine id (`ltx_2_3_distilled`) and so is declared `arms: ["mlx"]`. Asserted
  // rather than assumed, so this probe cannot silently stop asking its question the next time a
  // lane is added.
  assert.deepEqual(PROVIDER_FAMILIES.ltx_2_3.arms, ["mlx"], "the no-arm probe needs an mlx-only family");
  const noArm = await classifyAnchor("ltx_2_3:q4:candle", { provider: "ltx_2_3" }, base);
  assert.equal(noArm.status, "no_adapter_arm");
  assert.match(noArm.reason, /candle adapter implements no provider arm for ltx_2_3/);
  // `harness_unsupported` is the refusal for a provider whose adapter arm exists but whose
  // artifacts the harness cannot bind. No SHIPPED family is in that state since sc-22725 gave
  // LTX-2.5's candle engine id a real row, so the branch is driven through a synthetic family.
  const unsupported = await classifyAnchor("ltx_2_5:q4:candle", { provider: "ltx_2_5_distilled" }, {
    ...base,
    families: { ...PROVIDER_FAMILIES, ltx_2_5_distilled: { ltx25: true, repo: "SceneWorks/ltx-2.5-mlx", arms: ["candle"], harnessUnsupported: "a synthetic unbindable family" } },
  });
  assert.equal(unsupported.status, "harness_unsupported");
  assert.equal(unsupported.reason, "a synthetic unbindable family");
  assert.equal(
    Object.values(PROVIDER_FAMILIES).filter((family) => family.harnessUnsupported).length,
    0,
    "no shipped provider family is unbindable by the harness",
  );
  const other = await classifyAnchor("qwen_image:q4:mlx", { provider: "qwen_image" }, base);
  assert.equal(other.status, "other_backend");
  const done = await classifyAnchor("z_image_turbo:q4:candle", { provider: "z_image_turbo" }, {
    ...base, captured: new Map([["z_image_turbo:q4:candle", "docs/calibration/x/z-evidence.json"]]),
  });
  assert.equal(done.status, "already_captured");
  const current = await classifyAnchor("z_image_turbo:q4:candle", { provider: "z_image_turbo" }, {
    ...base, current: new Map([["z_image_turbo:q4:candle", true]]),
  });
  assert.equal(current.status, "runnable");
  assert.equal(current.current, true, "currency is reported here; planRun's settle turns it into a status");
  const undeclared = await classifyAnchor("z_image_turbo:q4:candle", { provider: "z_image_turbo" }, {
    ...base, declaredLanes: new Set(["qwen_image:candle"]),
  });
  assert.equal(undeclared.status, "lane_undeclared", "--stamp-anchors would throw after the render");
  const declared = await classifyAnchor("z_image_turbo:q4:candle", { provider: "z_image_turbo" }, {
    ...base, declaredLanes: new Set(["z_image_turbo:candle"]),
  });
  assert.equal(declared.status, "runnable");
  // E1's second declaration: the provider's crate closure in config/inference-provider-closures.json.
  const providerUndeclared = await classifyAnchor("z_image_turbo:q4:candle", { provider: "z_image_turbo" }, {
    ...base, declaredProviders: new Set(["mlx:z_image_turbo"]),
  });
  assert.equal(providerUndeclared.status, "provider_undeclared");
  assert.match(providerUndeclared.reason, /inference-provider-closures\.json/);
  const providerDeclared = await classifyAnchor("z_image_turbo:q4:candle", { provider: "z_image_turbo" }, {
    ...base, declaredProviders: new Set(["candle:z_image_turbo"]),
  });
  assert.equal(providerDeclared.status, "runnable");
});

// sc-22726 review: the five PuLID bundle file names were hand-duplicated between this runner and
// the adapter's lib.rs with nothing binding them. This parses the Rust constants — the per-file
// `pub const PULID_*_FILE: &str = "…";` declarations and the `PULID_IDENTITY_BUNDLE_FILES` array
// that orders them — and asserts the runner's list is that list, in that order, under that env var.
test("PROVIDER_FAMILIES.pulid_flux.bundle declares its five identity files and env", async () => {
  assert.equal(PROVIDER_FAMILIES.pulid_flux.bundle.env, "SCENEWORKS_PULID_WEIGHTS");
  assert.equal(PROVIDER_FAMILIES.pulid_flux.bundle.files.length, 5);
  assert.ok(PROVIDER_FAMILIES.pulid_flux.bundle.files.every((file) => typeof file === "string" && file.length > 0));
});

// sc-22726 review: the adapter canonicalizes the bundle path from the HARNESS's cwd, so a relative
// export must already be absolute by the time this runner probes or forwards it.
test("a relative SCENEWORKS_PULID_WEIGHTS is resolved to an absolute path before it is probed or forwarded", async () => {
  const hub = await fakeHub([["SceneWorks/flux1-dev-mlx", REVISION, "q4"]]);
  const previous = process.env.SCENEWORKS_PULID_WEIGHTS;
  const cwd = process.cwd();
  try {
    const bundle = await mkdtemp(path.join(tmpdir(), "catalog-pulid-relative-"));
    for (const file of PROVIDER_FAMILIES.pulid_flux.bundle.files) {
      await writeFile(path.join(bundle, file), "weights");
    }
    process.chdir(path.dirname(bundle));
    process.env.SCENEWORKS_PULID_WEIGHTS = path.basename(bundle);
    // `process.cwd()` is the real path (macOS `/var` -> `/private/var`), so the expectation is
    // built from it rather than from the tmpdir spelling.
    const expected = path.join(process.cwd(), path.basename(bundle));
    const context = { models: fakeModels(), backend: "mlx", hubs: [hub], current: new Map(), captured: new Map() };
    const pulid = await classifyAnchor("pulid_flux_dev:q4:mlx", { provider: "pulid_flux" }, context);
    assert.equal(pulid.status, "runnable", pulid.reason);
    assert.ok(path.isAbsolute(pulid.env.SCENEWORKS_PULID_WEIGHTS));
    assert.equal(pulid.env.SCENEWORKS_PULID_WEIGHTS, expected);
    assert.equal(pulid.roots.find((root) => root.label === "pulid bundle").path, expected);
  } finally {
    process.chdir(cwd);
    if (previous === undefined) delete process.env.SCENEWORKS_PULID_WEIGHTS;
    else process.env.SCENEWORKS_PULID_WEIGHTS = previous;
  }
});

test("appending to PACKAGED_MEMORY_ANCHOR_SOURCES is idempotent and keeps the rustfmt tuple shape", async () => {
  const source = await readFile(path.join(ROOT, PACKAGED_SOURCES_PATH), "utf8");
  const relative = "docs/calibration/sc-99999/qwen-image-q4-mlx-evidence.json";
  const once = appendPackagedSource(source, relative);
  assert.equal(appendPackagedSource(once, relative), once);
  const tuple = [
    "    (",
    `        "${relative}",`,
    `        include_str!("../../../${relative}"),`,
    "    ),",
  ].join("\n");
  assert.ok(once.includes(`${tuple}\n`), "the tuple keeps its rustfmt shape");
  assert.equal(once.length - source.length, tuple.length + 1);
  // sc-22738: IN SORTED POSITION, because `memory_anchor.rs` asserts the compiled-in list stays
  // sorted. A blind append only happened to hold while every new corpus landed under
  // `docs/generated/`; a `docs/calibration/` one — which is where every campaign's corpora go —
  // sorts before all of those, and appending it reds `cargo test -p sceneworks-core` on a commit
  // the runner has already made.
  const paths = [...once.matchAll(/^ {8}"([^"]+)",$/gm)].map((match) => match[1]);
  assert.deepEqual(paths, [...paths].sort(), "the list is still sorted after the insert");
  assert.ok(paths.includes(relative));
  // A corpus that DOES sort last still lands last.
  const last = "zz/last-of-all.json";
  const lastPaths = [...appendPackagedSource(source, last).matchAll(/^ {8}"([^"]+)",$/gm)].map(
    (match) => match[1],
  );
  assert.equal(lastPaths.at(-1), last);
  assert.throws(() => appendPackagedSource("const OTHER: &[u8] = &[];", relative), /no longer declares/);
  // sc-22738: idempotence is decided INSIDE the list. A mention of the path ELSEWHERE in the file
  // — a doc comment, a test fixture that cites the corpus it exercises — used to read as "already
  // packaged", so the append silently did nothing and every store row derived from that corpus
  // then failed its own handshake. This story's adapter fixture names the corpus it packages, which
  // is exactly how the defect surfaced.
  const mentioned = `${source}\n// see ${JSON.stringify(relative)} for the retained evidence\n`;
  assert.ok(
    appendPackagedSource(mentioned, relative).includes(
      `include_str!("../../../${relative}")`,
    ),
    "a mention outside the list must not suppress the append",
  );
});

/** A throwaway checkout carrying the source module tree and rustfmt's config. */
async function packagedSourceFixture() {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-packaged-fmt-"));
  await mkdir(path.join(root, path.dirname(PACKAGED_SOURCES_PATH)), { recursive: true });
  const source = await readFile(path.join(ROOT, PACKAGED_SOURCES_PATH), "utf8");
  await writeFile(path.join(root, PACKAGED_SOURCES_PATH), source);
  // CI_IMPACT: preserve the three existing formatter checks with the actual module tree.
  // Copy source only; this adds no builds, test cases or model execution.
  for (const child of [
    "crates/sceneworks-core/src/sdxl_cuda_memory_endpoints.rs",
    "crates/sceneworks-core/src/memory_anchor/clip_encoding.rs",
    "crates/sceneworks-core/src/memory_anchor/ideogram46.rs",
    "crates/sceneworks-core/src/memory_anchor/tests.rs",
  ]) {
    await mkdir(path.join(root, path.dirname(child)), { recursive: true });
    await writeFile(path.join(root, child), await readFile(path.join(ROOT, child)));
  }
  await writeFile(
    path.join(root, "rustfmt.toml"),
    await readFile(path.join(ROOT, "rustfmt.toml"), "utf8"),
  );
  return { root, source, file: path.join(root, PACKAGED_SOURCES_PATH) };
}

// sc-22738: a one-line tuple fits `max_width` only while the corpus name is short.
// `flux2-dev-bf16-mlx-exceeded-evidence.json` makes the `include_str!` line 101 columns, so a
// runner that wrote it flat committed a tree whose `cargo fmt --check` reds the `parity-rust` lane
// — after the push. Every shorter name in the campaign happened to fit, which is why it surfaced
// this late.
//
// The width rule was first delegated to the `rustfmt` pass that follows the append. That stopped
// working on THIS branch: past ~128 entries rustfmt bails out of the over-large
// PACKAGED_MEMORY_ANCHOR_SOURCES item and copies it through verbatim, so it no longer wraps, no
// longer enforces indentation inside the array, and calls the file clean either way — the campaign
// appended fifteen over-width tuples that `cargo fmt --check` happily passed. So the appender owns
// the rule now, and this test asks it of `appendPackagedSource` directly rather than of rustfmt,
// which can no longer be relied on to answer.
test("packaging a long-named corpus writes the wrapped tuple, without asking rustfmt", async () => {
  const { root, source, file } = await packagedSourceFixture();
  const relative = "docs/calibration/sc-99999/flux2-dev-bf16-mlx-exceeded-evidence.json";
  assert.ok(
    `        include_str!("../../../${relative}"),`.length > 100,
    "the fixture path must be long enough to exceed max_width on one line",
  );
  const wrapped = ["        include_str!(", `            "../../../${relative}"`, "        ),"].join("\n");
  assert.equal(await writePackagedSource(root, relative), true);
  const written = await readFile(file, "utf8");
  assert.ok(written.includes(wrapped), "the argument is on its own line");
  assert.ok(!written.includes(`include_str!("../../../${relative}"),`), "and not also flat");
  // Still clean under the real gate — the property the lane cares about.
  await execFileAsync("rustfmt", ["--edition", RUSTFMT_EDITION, "--check", file]);
  // The rule is the appender's, so it holds with no rustfmt pass at all...
  assert.ok(appendPackagedSource(source, relative, 100).includes(wrapped));
  // ...and it is read from the config rather than hard-coded: a wider `max_width` keeps it flat.
  assert.ok(
    appendPackagedSource(source, relative, 120).includes(`        include_str!("../../../${relative}"),`),
    "the width rule is applied against the declared max_width, not a second literal",
  );
  assert.equal(rustfmtMaxWidth('edition = "2021"\nmax_width = 120\n'), 120);
  assert.equal(rustfmtMaxWidth("edition = \"2021\"\n"), 100, "rustfmt's own default when unset");
  assert.equal(
    rustfmtMaxWidth(await readFile(path.join(ROOT, "rustfmt.toml"), "utf8")),
    100,
    "the checked-in config is what the runner writes against",
  );
  // The mutation this guards: the flat append is what red the lane. rustfmt no longer rejects it —
  // that is the whole reason the rule moved — so the assertion is on the width itself.
  const flat = appendPackagedSource(source, relative, Number.MAX_SAFE_INTEGER);
  const overWide = flat.split("\n").filter((line) => line.includes(relative) && line.length > 100);
  assert.equal(overWide.length, 1, "an appender that skips the width rule emits an over-wide line");
  await writeFile(file, flat);
  await execFileAsync("rustfmt", ["--edition", RUSTFMT_EDITION, "--check", file]);
});

// The bail-out above, asserted directly, so the day rustfmt regains the item this test says so and
// the appender's rule can go back to being rustfmt's. Mangled indentation INSIDE the array is not
// reported; the same mangling elsewhere in the file still is.
test("rustfmt has bailed out of the packaged-sources array, and still formats the rest of the file", async () => {
  const { file } = await packagedSourceFixture();
  const source = await readFile(file, "utf8");
  const inside = source.match(/^ {8}include_str!\("\.\.\/\.\.\/\.\.\/[^"]+"\),$/m)?.[0];
  assert.ok(inside, "the array carries at least one flat tuple to mangle");
  await writeFile(file, source.replace(inside, `  ${inside}`));
  await execFileAsync("rustfmt", ["--edition", RUSTFMT_EDITION, "--check", file]);

  await writeFile(file, source.replace("pub struct", "pub    struct"));
  await assert.rejects(
    execFileAsync("rustfmt", ["--edition", RUSTFMT_EDITION, "--check", file]),
    "rustfmt is reached by the file, just not by the over-large const",
  );
});

test("packaging a short-named corpus is byte-identical to the bare append", async () => {
  const { root, source, file } = await packagedSourceFixture();
  const relative = "docs/calibration/sc-99999/qwen-image-q4-mlx-evidence.json";
  assert.equal(await writePackagedSource(root, relative), true);
  assert.equal(await readFile(file, "utf8"), appendPackagedSource(source, relative));
  // Already packaged: nothing is rewritten, so nothing is reformatted either.
  assert.equal(await writePackagedSource(root, relative), false);
});

test("the edition the runner formats with is the one rustfmt.toml declares", async () => {
  const config = await readFile(path.join(ROOT, "rustfmt.toml"), "utf8");
  assert.equal(config.match(/^edition\s*=\s*"([^"]+)"$/m)?.[1], RUSTFMT_EDITION);
});

// sc-22738: the embed and the Docker COPY lines are ONE step. `platform-review-contracts.test.mjs`
// ("Rust Docker builders copy every production generated embed from sceneworks-core") requires each
// `include_str!` in `memory_anchor.rs` to be copied into BOTH builder stages, and packaging a corpus
// without them reds that suite on a commit the runner has already made.
test("a new evidence corpus is copied into both Rust builder stages, by campaign directory", async () => {
  const dockerfile = await readFile(path.join(ROOT, DOCKERFILE_PATH), "utf8");
  const relative = "docs/calibration/sc-22738/aaa-first-mlx-evidence.json";
  const line = "COPY docs/calibration/sc-22738/ ./docs/calibration/sc-22738/";
  // The campaign is already carried, so an ingest into it rewrites the Dockerfile not at all — the
  // property that keeps the layer count flat no matter how many anchors a campaign lands.
  assert.equal(dockerfile.split(`\n${line}\n`).length - 1, 2, "one line per builder stage");
  assert.equal(insertEvidenceCopy(dockerfile, relative), dockerfile, "an ingest adds no layer");
  // A campaign with no line yet gets exactly one per stage, beside the other calibration lines.
  const fresh = "docs/calibration/sc-99999/x-evidence.json";
  const freshLine = "COPY docs/calibration/sc-99999/ ./docs/calibration/sc-99999/";
  const once = insertEvidenceCopy(dockerfile, fresh);
  const lines = once.split("\n");
  assert.equal(lines.filter((text) => text === freshLine).length, 2, "one line per builder stage");
  assert.equal(insertEvidenceCopy(once, fresh), once, "idempotent");
  assert.equal(
    insertEvidenceCopy(once, "docs/calibration/sc-99999/y-evidence.json"),
    once,
    "a second corpus in that campaign adds nothing",
  );
  for (const index of lines.flatMap((text, at) => (text === freshLine ? [at] : []))) {
    assert.ok(lines[index - 1].startsWith("COPY docs/calibration/"), "it lands beside the other calibration corpora");
    assert.ok(lines[index + 1].startsWith("COPY "), "inserted inside the stage's COPY run, never after it");
  }
  assert.throws(
    () => insertEvidenceCopy(`FROM rust AS builder\n${DOCKERFILE_EMBED_ANCHOR}\nRUN cargo build\n`, relative),
    /not the two builder stages/,
    "a Dockerfile whose two stages cannot be found reds the run instead of committing an uncopied embed",
  );
  // Only a campaign directory collapses. `docs/generated/` also holds the churning
  // `memory-matrix.json`, so collapsing IT would rebuild the whole Rust graph on selector edits.
  assert.throws(
    () => insertEvidenceCopy(dockerfile, "docs/generated/memory-calibration-evidence.json"),
    /not a docs\/calibration/,
    "a non-campaign path is refused rather than collapsed into a directory COPY",
  );
});

// sc-22738. Docker's overlay driver refuses a stage past ~125 layers, and the failure is a
// `max depth exceeded` while PREPARING the build — no compile error, no bad line to find. The
// per-corpus COPY form reached 141 instructions in `builder` and 143 in `candle-builder` on this
// campaign alone. 100 is the ceiling this file's directory-COPY form must keep every stage under.
test("no Rust Dockerfile stage approaches Docker's overlay layer limit", async () => {
  const dockerfile = await readFile(path.join(ROOT, DOCKERFILE_PATH), "utf8");
  const stages = new Map();
  let stage = null;
  for (const line of dockerfile.split("\n")) {
    const from = /^FROM\s+(\S+)(?:\s+AS\s+(\S+))?/.exec(line);
    if (from) {
      stage = from[2] ?? from[1];
      if (!stages.has(stage)) stages.set(stage, 0);
      continue;
    }
    if (stage !== null && /^(RUN|COPY|ADD)\s/.test(line)) stages.set(stage, stages.get(stage) + 1);
  }
  assert.ok(stages.has("builder") && stages.has("candle-builder"), "both Rust builder stages parse");
  for (const [name, count] of stages) {
    assert.ok(count < 100, `stage ${name} declares ${count} layer instructions, over the 100 ceiling`);
  }
  // The mechanism that keeps it there: evidence is copied by campaign directory, never per corpus.
  const perCorpus = dockerfile
    .split("\n")
    .filter((line) => /^COPY docs\/calibration\/[^/ ]+\/[^ ]+ /.test(line));
  assert.deepEqual(perCorpus, [], "calibration evidence is copied by directory, one layer per campaign");
});

test("a campaign directory's ingested bundles mark their anchors as already captured", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-campaign-"));
  const dir = "docs/calibration/sc-1";
  await mkdir(path.join(root, dir), { recursive: true });
  await writeFile(path.join(root, dir, "a-evidence.json"), JSON.stringify({
    records: [{ backend: "mlx", target: { modelId: "qwen_image", tier: "q4" } }],
  }));
  await writeFile(path.join(root, dir, "notes.json"), "{not json");
  const captured = await capturedInCampaign(root, dir);
  assert.deepEqual([...captured.entries()], [["qwen_image:q4:mlx", `${dir}/a-evidence.json`]]);
  assert.equal((await capturedInCampaign(root, "docs/calibration/absent")).size, 0);
  // SW-F363: a regime capture marks its OWN row captured, never its base row.
  await writeFile(path.join(root, dir, "b-evidence.json"), JSON.stringify({
    records: [{ backend: "mlx", target: { modelId: "qwen_image", tier: "q8", anchorRegime: "optimized" } }],
  }));
  const withRegime = await capturedInCampaign(root, dir);
  assert.equal(withRegime.get("qwen_image:q8:mlx:optimized"), `${dir}/b-evidence.json`);
  assert.equal(withRegime.has("qwen_image:q8:mlx"), false);
});

// SW-F363. A regime anchor is current by the same loader-closure rule a measured bound is, keyed on
// its own plan row; the matrix (which publishes derivation anchors only) cannot see it.
test("a regime anchor's currency is keyed on its own plan row", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-regime-"));
  await mkdir(path.join(root, "config"), { recursive: true });
  const digest = "d".repeat(64);
  const row = { modelId: "minimax_h3_image", tier: "q4", backend: "mlx", regime: "optimized", source: { loaderClosureDigest: digest } };
  const seed = async (rows) => {
    await writeFile(path.join(root, ANCHOR_STORE_PATH), JSON.stringify({ anchors: [], regimeAnchors: rows }));
    await writeFile(path.join(root, ANCHOR_LOADER_CONFIG_PATH), JSON.stringify({ models: { "minimax_h3_image:mlx": { digest } } }));
  };
  await seed([row]);
  assert.deepEqual([...(await readRegimeAnchorCurrency(root)).entries()], [["minimax_h3_image:q4:mlx:optimized", true]]);
  await seed([{ ...row, source: { loaderClosureDigest: "e".repeat(64) } }]);
  assert.equal((await readRegimeAnchorCurrency(root)).get("minimax_h3_image:q4:mlx:optimized"), false);
  assert.equal((await readRegimeAnchorCurrency(await mkdtemp(path.join(tmpdir(), "catalog-none-")))).size, 0);
});

// SW-F363. A guard stop on a REGIME row is carried in the store tagged with its regime, and it
// classifies THAT row `exceeded_current` — never the cell's base row — so `--skip-current` does not
// re-book it, and the base row stays runnable.
test("a regime row's measured lower bound is keyed on its own plan row", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-regime-bound-"));
  await mkdir(path.join(root, "config"), { recursive: true });
  const digest = "f".repeat(64);
  await writeFile(path.join(root, ANCHOR_STORE_PATH), JSON.stringify({
    anchors: [],
    exceededBounds: [{
      modelId: "minimax_h3_image", tier: "q4", backend: "mlx", regime: "lora", observedFootprintBytes: 1,
      source: { path: "docs/calibration/x/y.json", loaderClosureDigest: digest },
    }],
  }));
  await writeFile(path.join(root, ANCHOR_LOADER_CONFIG_PATH), JSON.stringify({ models: { "minimax_h3_image:mlx": { digest } } }));
  const bounds = await readExceededBounds(root);
  assert.deepEqual([...bounds.keys()], ["minimax_h3_image:q4:mlx:lora"]);
  assert.equal(bounds.get("minimax_h3_image:q4:mlx:lora").current, true);
  assert.equal(bounds.has("minimax_h3_image:q4:mlx"), false);
});

// SW-F363. The `:lora` regime row needs a second root the manifest does not ship — the pinned
// community LoRA — resolved from the ROW's declared overlay, never for an overlay-free row of the
// same family; it is fetchable by `--download-missing` and is the file the adapter arm opens.
test("a lora regime row binds the pinned community LoRA as its overlay artifact", async () => {
  const lora = MINIMAX_H3_IMAGE_COMMUNITY_LORA;
  const family = PROVIDER_FAMILIES.minimax_h3_image;
  assert.equal(sideArtifactFor(family, { modelId: "minimax_h3_image", overlay: "lora" }), lora);
  assert.equal(sideArtifactFor(family, { modelId: "minimax_h3_image", overlay: "none" }), undefined);
  assert.equal(sideArtifactFor(family, { modelId: "minimax_h3_image" }), undefined);
  const targets = anchorDownloadTargets(
    { key: "minimax_h3_image:q4:mlx:lora", modelId: "minimax_h3_image", provider: "minimax_h3_image", backend: "mlx", tier: "q4", overlay: "lora" },
    await readManifestModels(),
    { platform: "macos" },
  ).targets;
  assert.deepEqual(
    targets.filter((target) => target.repo === lora.repo).map(({ revision, include }) => ({ revision, include })),
    [{ revision: lora.revision, include: [lora.file] }],
  );
  const base = anchorDownloadTargets(
    { key: "minimax_h3_image:q4:mlx", modelId: "minimax_h3_image", provider: "minimax_h3_image", backend: "mlx", tier: "q4", overlay: "none" },
    await readManifestModels(),
    { platform: "macos" },
  ).targets;
  assert.equal(base.some((target) => target.repo === lora.repo), false);
  // `--dry-run` states each row's composition.
  assert.equal(
    dryRunCompositionLine({ regime: "lora", overlay: "lora", loadShape: "eager_materialization", strategy: { rung: "resident", engagedRungs: ["resident"], parameters: {} } }),
    "strategy=resident engaged=[resident] parameters={} overlay=lora loadShape=eager_materialization regime=lora",
  );
});

// sc-22738. A bound's bundle has an EMPTY `records` array and the matrix publishes only anchors,
// so neither of the two indexes `classifyAnchor` consulted could see a cell the host had already
// proved it cannot finish: `--list` said `runnable`, and the next `--skip-current` re-run would
// book the same guarded render again (76 minutes for the bernini bf16 stop). Currency is the same
// rule a record's is, so a bound that stales stops classifying and the cell is capturable again.
test("a CURRENT exceeded bound is a captured cell; a stale bound leaves the anchor runnable", async () => {
  const storeRoot = await mkdtemp(path.join(tmpdir(), "catalog-bounds-"));
  await mkdir(path.join(storeRoot, "config"), { recursive: true });
  const digest = "b".repeat(64);
  const bound = {
    modelId: "bernini", tier: "bf16", backend: "mlx", observedFootprintBytes: 97147294328,
    source: {
      path: "docs/calibration/sc-22738/bernini-bf16-mlx-exceeded-evidence.json",
      loaderClosureDigest: digest,
    },
  };
  const seed = async (rows) => {
    await writeFile(path.join(storeRoot, ANCHOR_STORE_PATH), JSON.stringify({ anchors: [], exceededBounds: rows }));
    await writeFile(path.join(storeRoot, ANCHOR_LOADER_CONFIG_PATH), JSON.stringify({ models: { "bernini:mlx": { digest } } }));
  };
  await seed([bound]);
  const currentBounds = await readExceededBounds(storeRoot);
  assert.deepEqual([...currentBounds.keys()], ["bernini:bf16:mlx"]);
  assert.equal(currentBounds.get("bernini:bf16:mlx").current, true);
  assert.equal(currentBounds.get("bernini:bf16:mlx").source, bound.source.path);
  await seed([{ ...bound, source: { ...bound.source, loaderClosureDigest: "c".repeat(64) } }]);
  assert.equal((await readExceededBounds(storeRoot)).get("bernini:bf16:mlx").current, false, "a bound measured under another loader closure is stale");
  await seed([{ ...bound, backend: "candle" }]);
  assert.equal(
    (await readExceededBounds(storeRoot)).get("bernini:bf16:candle").current, false,
    "the closure digest is looked up per (model, LANE); the mlx digest does not keep a candle bound current",
  );
  assert.equal((await readExceededBounds(await mkdtemp(path.join(tmpdir(), "catalog-empty-")))).size, 0);
  // sc-22738: a cell with a stale bound BESIDE a current one is exceeded_current whichever row sorts
  // last — the adapter's seam consults only the current bounds, and this index must agree with it.
  const stale = { ...bound, source: { ...bound.source, loaderClosureDigest: "c".repeat(64) } };
  for (const rows of [[bound, stale], [stale, bound]]) {
    await seed(rows);
    const indexed = await readExceededBounds(storeRoot);
    assert.equal(indexed.size, 1);
    assert.equal(indexed.get("bernini:bf16:mlx").current, true, `order ${rows.indexOf(bound)}: any current bound keeps the cell exceeded_current`);
  }
  await seed([stale, { ...stale, observedFootprintBytes: 1 }]);
  assert.equal((await readExceededBounds(storeRoot)).get("bernini:bf16:mlx").current, false, "two stale bounds stay stale");

  const hub = await fakeHub([["SceneWorks/z-image-turbo-mlx", REVISION, "q4"]]);
  const base = { models: fakeModels(), backend: "candle", hubs: [hub], current: new Map(), captured: new Map() };
  const key = "z_image_turbo:q4:candle";
  const bounded = await classifyAnchor(key, { provider: "z_image_turbo" }, {
    ...base,
    bounds: new Map([[key, { current: true, source: "docs/calibration/sc-1/z-exceeded-evidence.json" }]]),
  });
  assert.equal(bounded.status, "exceeded_current");
  assert.equal(bounded.current, true);
  assert.match(bounded.reason, /exceeded bound recorded at the pinned inference revision/);
  assert.match(bounded.reason, /docs\/calibration\/sc-1\/z-exceeded-evidence\.json/);
  const staleRow = await classifyAnchor(key, { provider: "z_image_turbo" }, {
    ...base,
    bounds: new Map([[key, { current: false, source: "docs/calibration/sc-1/z-exceeded-evidence.json" }]]),
  });
  assert.equal(staleRow.status, "runnable", "a stale bound classifies nothing");
  assert.equal(
    (await classifyAnchor(key, { provider: "z_image_turbo" }, base)).status, "runnable",
    "a cell with no bound at all is untouched",
  );
});

test("a planned exceeded bound retains currency through its logical case strategy identity", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-planned-bound-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(path.join(root, "config"), { recursive: true });
  const source = "docs/calibration/sw-f398/flux2-dev-bf16-mlx-exceeded-evidence.json";
  const bundle = JSON.parse(await readFile(path.join(ROOT, source), "utf8"));
  const record = bundle.exceededBounds[0];
  const key = "flux2_dev:bf16:mlx";
  const row = (await readPlan()).anchors[key];
  assert.equal(record.strategy, undefined, "the real bound schema does not serialize a strategy");
  const digest = "a".repeat(64);
  await mkdir(path.dirname(path.join(root, source)), { recursive: true });
  await writeFile(path.join(root, source), JSON.stringify(bundle));
  await writeFile(path.join(root, ANCHOR_STORE_PATH), JSON.stringify({
    anchors: [],
    exceededBounds: [{
      modelId: "flux2_dev", tier: "bf16", backend: "mlx",
      observedFootprintBytes: record.observedFootprintBytes,
      source: { path: source, recordId: record.id, loaderClosureDigest: digest },
    }],
  }));
  await writeFile(path.join(root, ANCHOR_LOADER_CONFIG_PATH), JSON.stringify({ models: { "flux2_dev:mlx": { digest } } }));
  const currency = async (planned) => {
    await writeFile(path.join(root, PLAN_PATH), JSON.stringify({ anchors: { [key]: planned } }));
    return (await readExceededBounds(root)).get(key).current;
  };
  assert.equal(await currency(row), true, "a matching actual planned bound is current");
  assert.equal(await currency({
    ...row,
    strategy: { rung: "staged_residency", engagedRungs: ["resident", "staged_residency"], parameters: {} },
  }), false, "changing the requested strategy makes the bound stale");
  assert.equal(await currency({ ...row, geometry: { ...row.geometry, width: 256 } }), false,
    "a larger-geometry bound cannot cover a smaller request");
});

// The same question against the REAL committed store, through the walk that schedules the captures:
// a cell whose bound is current is never in the runnable set — with or without `--skip-current`,
// because there is nothing left for a re-run to establish.
test("the committed exceeded bound keeps its own cell out of the runnable set of a real --list", async () => {
  const bounds = await readExceededBounds();
  assert.ok(bounds.size > 0, "the shipped store carries at least one measured lower bound");
  for (const skipCurrent of [false, true]) {
    const { rows } = await planRun({ backend: "mlx", anchors: null, campaign: "sc-catalog-test", hfCache: [], skipCurrent, models: [] });
    for (const [key, bound] of bounds) {
      const row = rows.find((candidate) => candidate.key === key);
      if (!row || row.backend !== "mlx") continue;
      if (bound.current) {
        assert.equal(row.status, "exceeded_current", `${key} carries a current bound`);
        assert.equal(row.current, true);
      } else {
        assert.notEqual(row.status, "exceeded_current", `${key}'s bound is stale, so the cell is capturable again`);
      }
    }
    assert.ok(
      !rows.filter((row) => row.status === "runnable").some((row) => bounds.get(row.key)?.current),
      "no cell with a current bound is scheduled for a capture",
    );
  }
});

// sc-25690: a task route (Iris-3B depth / restoration) is captured but sits outside the matrix
// modalities, so the anchor store carries no row for it and the matrix publishes no currency. Its
// capture listed `runnable` minutes after it ran. Currency comes from the record's own provider
// closure digest against the pinned provider closure table.
test("a task-route capture is current while its provider closure is the pinned one", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-task-route-"));
  const digest = "d".repeat(64);
  const templates = {
    mlx: JSON.parse(await readFile(path.join(ROOT, "docs/calibration/sw-f398/iris-3b-depth-bf16-mlx-evidence.json"), "utf8")).records[0],
    candle: JSON.parse(await readFile(path.join(ROOT, "docs/calibration/sw-7549-candle/iris-3b-depth-bf16-candle-evidence.json"), "utf8")).records[0],
  };
  const record = (closureDigest, backend = "mlx") => {
    const evidence = structuredClone(templates[backend]);
    evidence.repositories.inference.closureDigest = closureDigest;
    return evidence;
  };
  const seed = async (records, { taskRoutes = ["iris_3b_depth"], bundle = "sc-1" } = {}) => {
    await mkdir(path.join(root, "config/manifests"), { recursive: true });
    await mkdir(path.join(root, "docs/calibration", bundle), { recursive: true });
    await writeFile(
      path.join(root, MANIFEST_PATH),
      JSON.stringify({ models: taskRoutes.map((id) => ({ id, type: "utility" })) }),
    );
    await writeFile(
      path.join(root, PROVIDER_CLOSURE_CONFIG_PATH),
      JSON.stringify({ providers: { "mlx:iris_3b_depth": { digest } } }),
    );
    await writeFile(path.join(root, PLAN_PATH), JSON.stringify({ anchors: Object.fromEntries(Object.entries(templates).map(([backend, evidence]) => [
      `iris_3b_depth:bf16:${backend}`, { ...evidence.target, calibrationFingerprint: evidence.calibrationFingerprint,
        loadShape: evidence.loadShape, strategy: evidence.strategy },
    ])) }));
    await writeFile(path.join(root, "docs/calibration", bundle, "depth-evidence.json"), JSON.stringify({ records }));
  };
  await seed([record(digest)]);
  assert.deepEqual([...(await readTaskRouteCurrency(root))], [["iris_3b_depth:bf16:mlx", true]]);
  assert.deepEqual((await readTaskRouteEvidence(root)).get("iris_3b_depth:bf16:mlx").recordIds, [templates.mlx.id]);
  await seed([record("e".repeat(64))]);
  assert.equal(
    (await readTaskRouteCurrency(root)).get("iris_3b_depth:bf16:mlx"), false,
    "a capture under another provider closure is stale",
  );
  assert.deepEqual((await readTaskRouteEvidence(root)).get("iris_3b_depth:bf16:mlx").recordIds, [templates.mlx.id], "stale qualified evidence remains a retained measurement");
  await seed([{ ...record(digest), status: "gated" }]);
  assert.deepEqual((await readTaskRouteEvidence(root)).get("iris_3b_depth:bf16:mlx"), { current: false, recordIds: [] });
  await seed([{ ...record(digest), loadability: { ...templates.mlx.loadability, result: "failed" } }]);
  assert.deepEqual((await readTaskRouteEvidence(root)).get("iris_3b_depth:bf16:mlx"), { current: false, recordIds: [] });
  await seed([record(digest, "candle")]);
  assert.equal(
    (await readTaskRouteCurrency(root)).get("iris_3b_depth:bf16:candle"), false,
    "the digest is looked up per (LANE, provider); the mlx digest does not keep a candle capture current",
  );
  // A stale capture in a later-sorting campaign beside a current one leaves the cell current.
  await seed([record(digest)]);
  await seed([record("e".repeat(64))], { bundle: "sc-2" });
  assert.equal((await readTaskRouteCurrency(root)).get("iris_3b_depth:bf16:mlx"), true);
  // Only the matrix's named task routes are read this way: every other cell's currency is the store's.
  await seed([record(digest)], { taskRoutes: [] });
  assert.equal((await readTaskRouteCurrency(root)).size, 0);
  assert.equal((await readTaskRouteCurrency(await mkdtemp(path.join(tmpdir(), "catalog-empty-")))).size, 0);
});

test("qualified utility captures satisfy their canonical endpoint without a packaged image anchor", async () => {
  const catalog = await loadMemoryCatalog();
  const plan = await readPlan();
  const store = { anchors: [], regimeAnchors: [] };
  const evidence = await readTaskRouteEvidence();
  const inventory = calibrationInventory(catalog, plan, store, evidence);
  const cell = inventory.models.find(model => model.modelId === "iris_3b_depth").cells.find(cell => cell.key === "iris_3b_depth:bf16:candle");
  const id = JSON.parse(await readFile(path.join(ROOT, "docs/calibration/sw-7549-candle/iris-3b-depth-bf16-candle-evidence.json"), "utf8")).records[0].id;
  assert.ok(cell.residentEvidence.includes(id), "qualified native task capture is retained evidence");
  assert.equal(cell.resident, true);
  const missing = calibrationEndpointKeys(catalog, plan, "candle", { missingOnly: true, store, taskRouteEvidence: evidence });
  assert.ok(!missing.includes("iris_3b_depth:bf16:candle"));
  assert.equal(missing.includes("iris_3b_depth:bf16:candle:optimized"), !cell.optimized);
});

// The same question against the committed tree, through the walk: every task-route cell the tree
// carries a current capture for lists `current`, and `--skip-current` does not schedule it.
test("a committed task-route capture lists current in a real --list", async () => {
  const taskRoutes = await readTaskRouteCurrency();
  for (const backend of ["mlx", "candle"]) {
    const { rows } = await planRun({ backend, anchors: null, campaign: "sc-catalog-test", hfCache: [], list: true, models: [] });
    for (const [key, isCurrent] of taskRoutes) {
      const row = rows.find((candidate) => candidate.key === key);
      if (!row || row.backend !== backend || !isCurrent) continue;
      if (["runnable", "current"].includes(row.status)) assert.equal(row.status, "current", `${key} has a current capture`);
    }
  }
});

// sc-22738: currency is a FACT about the cell — its packaged anchor was minted under the loader
// closure the pin loads — not a property of one invocation's schedule, so `--list` states it with
// or without `--skip-current`. The campaign's final unfiltered MLX listing reported
// z_image_turbo:q4:mlx `runnable`, which reads as a residue row an operator still owes a capture
// for, while every campaign run — all of which pass `--skip-current` — correctly skipped it as
// current. The RUN path is deliberately unchanged: omitting `--skip-current` still schedules a
// current cell, because forcing a re-measurement is exactly what omitting the flag means.
//
// The fixture is SYNTHETIC on purpose. The first version of this test asked the shipped catalog and
// the host's hub roots for a cell in the `current` shape; that made the assertion machine-dependent
// (it held on the capture Mac, where `z_image_turbo:q4:mlx` fits, and failed on a CI runner with no
// hub roots staged) and it would also have gone green-by-vacuum the day a campaign captured the last
// such cell. A plan root with one current and one stale cell states the rule itself.
test("--list reports a current anchor as `current` whether or not --skip-current is passed", async () => {
  const { anchors, models } = downloadFixture();
  const planned = { ...anchors["z_image_turbo:q4:mlx"], mode: "text_to_image", overlay: "none", loadShape: "eager_materialization", calibrationFingerprint: "fixture-fingerprint", geometry: { width: 512, height: 512, frames: 1, batch: 1 } };
  anchors["z_image_turbo:q4:mlx"] = planned;
  const root = await fakePlanRoot(anchors, models);
  // The currency map is derived from `config/memory-anchors.json` + `config/anchor-loader-closures.json`:
  // one anchor minted under the loader closure the pin loads, one that is not. Neither is in this
  // campaign's captured set, so both reach the currency branch.
  await writeFile(path.join(root, "current-evidence.json"), JSON.stringify({ records: [{ id: "current", calibrationFingerprint: planned.calibrationFingerprint, loadShape: planned.loadShape, target: { provider: planned.provider, mode: planned.mode, overlay: planned.overlay, geometry: planned.geometry }, strategy: { rung: "resident", engagedRungs: ["resident"], parameters: {} } }] }));
  const digest = "a".repeat(64);
  await writeFile(path.join(root, ANCHOR_STORE_PATH), JSON.stringify({
    anchors: [
      { modelId: "z_image_turbo", tier: "q4", backend: "mlx", source: { path: "current-evidence.json", recordId: "current", loaderClosureDigest: digest } },
      { modelId: "qwen_image", tier: "q4", backend: "mlx", source: { loaderClosureDigest: "b".repeat(64) } },
    ],
  }));
  await writeFile(path.join(root, ANCHOR_LOADER_CONFIG_PATH), JSON.stringify({
    models: {
      "z_image_turbo:mlx": { digest },
      "qwen_image:mlx": { digest },
    },
  }));
  const hub = await fakeHub([
    [PROVIDER_FAMILIES.z_image_turbo.repo, DOWNLOAD_REVISION, "q4"],
    [PROVIDER_FAMILIES.qwen_image.repo, DOWNLOAD_REVISION, "q4"],
  ]);
  const opts = { backend: "mlx", anchors: null, campaign: "sc-catalog-test", hfCache: [hub], models: [] };
  const current = "z_image_turbo:q4:mlx";
  const stale = "qwen_image:q4:mlx";

  const listed = (await planRun({ ...opts, list: true, skipCurrent: false }, root)).rows;
  const listedSkipping = (await planRun({ ...opts, list: true, skipCurrent: true }, root)).rows;
  const scheduled = (await planRun({ ...opts, list: false, skipCurrent: false }, root)).rows;
  const scheduledSkipping = (await planRun({ ...opts, list: false, skipCurrent: true }, root)).rows;
  const at = (rows, key) => rows.find((row) => row.key === key);

  // The two listings agree cell for cell: the flag changes what a RUN does, never what a listing says.
  assert.deepEqual(
    listed.map((row) => `${row.key}=${row.status}`),
    listedSkipping.map((row) => `${row.key}=${row.status}`),
    "a listing's statuses do not depend on --skip-current",
  );
  assert.deepEqual(listed.map((row) => row.key).sort(), [stale, current].sort());

  // The current cell reads `current` in BOTH listings — the defect was that it read `runnable`
  // without the flag — and the classifier's own currency is what promoted it.
  for (const rows of [listed, listedSkipping]) {
    assert.equal(at(rows, current).status, "current");
    assert.equal(at(rows, current).current, true);
  }
  assert.match(at(listed, current).reason, /current at the pinned inference revision/);
  assert.match(at(listed, current).reason, /--skip-current would not schedule it/);
  assert.match(at(listedSkipping, current).reason, /\(--skip-current\)/);

  // The RUN path is untouched: without `--skip-current` the same cell is still scheduled, carrying
  // the currency the classifier reported; with the flag it is skipped.
  assert.equal(at(scheduled, current).status, "runnable", "a run without --skip-current still captures a current cell");
  assert.equal(at(scheduled, current).current, true);
  assert.equal(at(scheduledSkipping, current).status, "current");

  // A cell the matrix does not call current is `runnable` on every one of the four paths, so the
  // promotion above is keyed on currency and not on the listing flag.
  for (const rows of [listed, listedSkipping, scheduled, scheduledSkipping]) {
    assert.equal(at(rows, stale).status, "runnable", at(rows, stale).reason);
    assert.notEqual(at(rows, stale).current, true);
  }
});

test("every provider the committed plan declares is either served by a family row or refused by name", async () => {
  const plan = await readPlan();
  const models = await readManifestModels();
  for (const backend of ["mlx", "candle"]) {
    const { rows } = await planRun({ backend, anchors: null, campaign: "sc-catalog-test", hfCache: [], skipCurrent: false });
    const keys = Object.keys(plan.anchors).filter((key) => anchorParts(key).backend === backend);
    assert.deepEqual(rows.map((row) => row.key), keys.sort(), `${backend}: one row per plan anchor`);
    for (const row of rows) {
      // sc-22738: `exceeded_current` is the seventh — a cell whose measured lower bound is current
      // is answered by the store rather than by a root, so it resolves none (the branch below
      // excludes it for the same reason `lane_undeclared` is excluded).
      assert.ok(["runnable", "weights_missing", "no_adapter_arm", "harness_unsupported", "lane_undeclared", "provider_undeclared", "exceeded_current"].includes(row.status), `${row.key}: ${row.status}`);
      if (row.status === "lane_undeclared") assert.match(row.reason, /anchor-loader-closures\.json/);
      if (row.status === "provider_undeclared") assert.match(row.reason, /inference-provider-closures\.json/);
      // sc-22729/sc-22734: the family is resolved by the SAME rule classification uses — model-keyed when
      // the row declares the plan's provider, provider-keyed otherwise — so this coverage check
      // cannot drift from what `--list` actually did.
      const family = familyFor(row.modelId, row.provider);
      if (row.status === "no_adapter_arm") {
        assert.equal(family?.arms.includes(backend) ?? false, false);
      } else if (!["harness_unsupported", "lane_undeclared", "provider_undeclared", "exceeded_current"].includes(row.status)) {
        // A served provider must resolve a manifest download, or the classification could not name a root.
        tierDownload(models, row.modelId, family.repo, row.tier);
        assert.ok(row.roots.length > 0, `${row.key} names the root it would load`);
      }
    }
  }
  assert.match(await compiledInferencePin(), /^[0-9a-f]{40}$/);
});

/**
 * Every shipped tier of every routed model, as a `<modelId>:<tier>:<backend>` key.
 *
 * - SHIPPED tier: a non-corequisite manifest download whose `variant` is a numeric tier. The
 *   manifest (`config/manifests/builtin.models.jsonc`) is the only artifact that says what a user
 *   can download, so it is the only source for the tier axis.
 * - ROUTED lane: `routedLanes()` (scripts/check-tier-integrity.mjs) over the ROUTING CATALOG
 *   itself — `crates/sceneworks-core/src/jobs_store/routing/{catalog,candle,mlx}.rs`. A lane that
 *   does not route the model is the ONLY exemption; a "structurally N/A" matrix cell is not one
 *   (epic 22723 E1).
 *
 *   **Not `models[].backends` from `docs/generated/memory-matrix.json` (sc-22738).** That column is
 *   the same `routedLanes()` oracle, but restricted to the matrix's own universe, and the matrix
 *   subtracts `OUT_OF_MATRIX_CATALOG_ENTRIES` (`minimax_h3`, `minimax_h3_ref`) before emitting
 *   `models` — a SECOND exemption source, which E1 admits exactly one of. Reading the matrix let
 *   all twelve MiniMax-H3 cells leave the denominator for a fact about the GENERATOR's parser
 *   (`minimax_h3_engine_id` is a prefix predicate it cannot enumerate) rather than about routing:
 *   the catalog routes both entries on both lanes (`VideoModelCaps::new("minimax_h3", true, true,
 *   …)`), so deleting their twelve plan rows left this test green. Reading the routing catalog
 *   directly removes the second exemption instead of documenting it; `the denominator's routed-lane
 *   oracle is the routing catalog, not the matrix` asserts the two agree everywhere the matrix has
 *   an opinion, so this is a widening and never a divergence.
 * - ROUTED tier: the per-lane rule below, narrowed further by `parseBackendTierOverrides` — and
 *   NOTHING else. See `computeShippedTieredCells`.
 *
 * **The tier axis is per LANE (sc-22731).** It used to be per model: every tier any download ships
 * was claimed on every routed lane. That over-claimed cells no lane can ever load — `sana_1600m`
 * routes on Candle, but its q4/q8 tiers are `platforms: ["macos"]` MLX turnkeys and the Candle arm
 * loads the upstream dense diffusers snapshot instead ("there is no packed q4/q8 tier off-Mac; the
 * worker resolves this repo's snapshot ROOT, never a tier subdir", and
 * `candle-gen-sana`'s `validate_load_spec` refuses any `quantize`, while
 * `crates/sceneworks-worker/src/memory_route_registry.rs` routes candle `sana_1600m` /
 * `sana_sprint_1600m` as `BF16_ONLY`). A cell with no artifact on the lane is not measurement work
 * that has been skipped; it is an unrouted (lane, tier), which is epic 22723 E1's ONE exemption.
 * A "structurally N/A" matrix cell is still not an exemption.
 *
 * The lane test is the same three-way rule `tiersFor` applies (sc-22731 review), and its registry
 * half is IMPORTED from the generator rather than respelled. The first version tested only
 * `download.platforms`, and that was wrong in both directions: it claimed `bernini`/`bernini_image`
 * had no candle tiers at all, although their only off-Mac download is one UNTIERED
 * `SceneWorks/bernini` bundle whose tier subdirs live inside it and whose Candle route rule declares
 * `BF16_Q4_Q8`.
 *
 * The denominator is deliberately NOT read off the matrix's published axes. It is the broader,
 * manifest-derived claim, and the difference is load-bearing in one direction: `flux_dev` and
 * `flux_schnell` ship an ungated bf16 download while their candle blocks declare only
 * `vramGbByTier: {q4, q8}`, so the matrix publishes no `flux_dev:bf16:candle` cell — and the
 * burndown must still ask about it, because "the matrix under-declares a lane that ships a tier" is
 * exactly the false green epic 22723 exists to catch. Narrowing this to the matrix would delete the
 * question instead of answering it.
 */
const LANE_PLATFORM = Object.freeze({ mlx: "macos", candle: "linux" });

/** Whether a manifest download is one this lane's host would ever fetch. */
function downloadServesLane(download, backend) {
  return !download.platforms || download.platforms.includes(LANE_PLATFORM[backend]);
}

/**
 * Whether this lane's host fetches an untiered TIER BUNDLE for `model` — one repository whose tier
 * subdirectories live inside it, so it serves every tier the model ships.
 *
 * **A co-requisite is not a bundle (sc-22737).** This test used to be `variant` alone, and that let
 * a model's SIDE artifact decide its tier axis: LTX-2.3's only untiered download is its dense Gemma
 * text encoder (`coRequisite: true`), which the Candle host does fetch — and which contains no tier
 * subdirectory at all. That claimed `ltx_2_3:bf16:candle`, a cell no lane can open: the manifest
 * ships LTX-2.3's `bf16` download as `platforms: ["macos"]`, and the worker's Candle tier resolver
 * (`crates/sceneworks-worker/src/video_jobs/candle.rs#candle_ltx_bundle_tier_across_revisions`)
 * returns `None` for `CandleLtxTier::Bf16` — there is no dense off-Mac tier to resolve.
 *
 * Excluding co-requisites is the same filter `shipped` already applies to the tiered rows, and it is
 * NARROW: across the whole catalog it changes exactly that one cell (every other model whose
 * untiered downloads are all co-requisites reaches its tiers through the downloads' own `platforms`
 * instead). `SceneWorks/bernini` — a real off-Mac bundle carrying q4/q8/bf16 subdirs and no
 * `coRequisite` flag — is unaffected, which is what keeps Bernini's six Candle cells claimed.
 */
function laneHasTierBundle(model, backend) {
  return (model.downloads ?? []).some(
    (download) =>
      typeof download.variant !== "string" &&
      !download.coRequisite &&
      downloadServesLane(download, backend),
  );
}

const ROUTING_SOURCES = Object.freeze({
  routingCatalog: "crates/sceneworks-core/src/jobs_store/routing/catalog.rs",
  routingCandle: "crates/sceneworks-core/src/jobs_store/routing/candle.rs",
  routingMlx: "crates/sceneworks-core/src/jobs_store/routing/mlx.rs",
  routePolicy: "config/manifests/registry/route-policy.json",
  registrySpecs: "config/manifests/registry/specs.json",
});

let routedCatalogLanesPromise;
/**
 * `Map<modelId, Set<lane>>` — the lane-existence oracle, read off the ROUTING CATALOG (sc-22738).
 *
 * The same `routedLanes()` the matrix generator itself calls, applied to the whole catalog instead
 * of to the matrix's post-subtraction universe. Fails closed: `routedLanes` throws nothing but
 * returns no entry for an id nothing routes, and every consumer here treats an absent id as "no
 * lane", which is E1's one exemption and is asserted to be a routing fact by the case below.
 */
function routedCatalogLanes() {
  routedCatalogLanesPromise ??= (async () =>
    routedLanes(
      Object.fromEntries(
        await Promise.all(
          Object.entries(ROUTING_SOURCES).map(async ([key, relative]) => [
            key,
            await readFile(path.join(ROOT, relative), "utf8"),
          ]),
        ),
      ),
    ))();
  return routedCatalogLanesPromise;
}

/** The lanes the routing catalog serves `modelId` on, in a stable order. */
function lanesOf(routed, modelId) {
  const served = routed.get(modelId) ?? new Set();
  return ["mlx", "candle"].filter((backend) => served.has(backend));
}

let routeLaneTiersPromise;
/** The registry's per-lane tier FLOOR, from typed `config/manifests/registry/memory-route-policy.json`. */
function routeLaneTiers() {
  routeLaneTiersPromise ??= readFile(path.join(ROOT, MEMORY_ROUTE_POLICY_PATH), "utf8").then((policySource) => {
    const policy = JSON.parse(policySource);
    const lanes = new Map();
    for (const row of policy.declaredRoutes ?? []) {
      const key = `${row.backend}:${row.provider}`;
      const set = lanes.get(key) ?? new Set();
      for (const tier of row.tiers ?? []) set.add(tier);
      lanes.set(key, set);
    }
    return lanes;
  });
  return routeLaneTiersPromise;
}


/**
 * The per-lane tier overrides from the typed memory catalog contract (`BACKEND_TIER_OVERRIDES`).
 */
async function codeDerivedTierOverrides() {
  return BACKEND_TIER_OVERRIDES;
}

async function computeShippedTieredCells(models = null) {
  models ??= await readManifestModels();
  const routed = await routedCatalogLanes();
  const laneTiers = await routeLaneTiers();
  const overrides = await codeDerivedTierOverrides();
  const cells = [];
  const dropped = [];
  for (const model of models) {
    const shipped = (model.downloads ?? []).filter(
      (download) => !download.coRequisite && ["q4", "q8", "bf16"].includes(download.variant),
    );
    if (shipped.length === 0) continue;
    for (const backend of lanesOf(routed, model.id)) {
      // An untiered NON-co-requisite download this lane's host fetches is a BUNDLE whose tiers live
      // inside it, so it serves every tier the model ships — `SceneWorks/bernini` is that repo. See
      // `laneHasTierBundle` for why a co-requisite is not one.
      const bundled = laneHasTierBundle(model, backend);
      const floor = laneTiers.get(`${backend}:${model.id}`) ?? new Set();
      const tiers = [...new Set(
        shipped
          .filter(
            (download) =>
              bundled || downloadServesLane(download, backend) || floor.has(download.variant),
          )
          .map((download) => download.variant),
      )];
      // A shipped tier this lane can fetch is a cell only if the lane can load that tier.
      //
      // The narrowing source is the shared typed backend tier overrides, deliberately not the
      // matrix's `axes.<backend>.tiers`. That list
      // falls back to `model.<backend>.vramGbByTier`, a MEASUREMENT declaration: a missing key there
      // means "no peak recorded yet", which is precisely the gap this set exists to count. Reading
      // it here let the manifest delete six real cells (flux_dev / flux_schnell / flux2_dev candle
      // bf16; sd3_5_large / sd3_5_large_turbo / sd3_5_medium candle q8) with no routing fact behind
      // it — see `the gap-set denominator is narrowed only by code-derived tier overrides`.
      const override = overrides.get(`${model.id}:${backend}`);
      for (const tier of tiers) {
        const cell = { modelId: model.id, tier, backend, key: `${model.id}:${tier}:${backend}` };
        if (override && !override.includes(tier)) dropped.push({ ...cell, override });
        else cells.push(cell);
      }
    }
  }
  return { cells, dropped };
}

/**
 * Both derivations are pure over the checked-in manifest, matrix and plan, and both are asked for by
 * more than one case — `measurabilityGaps()` alone is two full `planRun`s with per-anchor filesystem
 * probes. Memoized as module-level promises so the whole file pays for each exactly once.
 */
let shippedTieredCellsPromise;
function tieredCellUniverse() {
  shippedTieredCellsPromise ??= computeShippedTieredCells();
  return shippedTieredCellsPromise;
}
async function shippedTieredCells() {
  return (await tieredCellUniverse()).cells;
}

let measurabilityGapsPromise;
async function measurabilityGaps() {
  measurabilityGapsPromise ??= computeMeasurabilityGaps();
  return (await measurabilityGapsPromise).gaps;
}

/**
 * sc-22738: the gaps excused because the PINNED `mlx-gen-wan` loader seals no memory receipt for
 * the route, so its loaded provider publishes no memory-strategy contract and no change in this
 * repository can make the cell capturable (fixed engine-side in SceneWorks/inference#964).
 *
 * Not an allowlist: the excuse is re-derived from the same pinned loader `classifyAnchor` reads, so
 * it empties itself at the pin bump. `every shipped tiered model is measurable` asserts it stays
 * bounded to exactly that.
 */
async function pinnedLoaderGaps() {
  measurabilityGapsPromise ??= computeMeasurabilityGaps();
  return (await measurabilityGapsPromise).pinned;
}

/**
 * sc-24112: the gaps excused because the PINNED runtime does not register the provider AT ALL, so
 * neither lane's capture adapter can have an arm for it and no change in this repository can make
 * the cell capturable. `qwen_image_2_1` WAS the case until the feature-branch pin registered its
 * engine (b12c632b): the dumps then carried the provider, the excuse emptied itself as designed, and
 * the adapter arms and plan anchors landed with it. The checked-in engine-capability dumps are where
 * such an absence is recorded.
 *
 * Not an allowlist, for the same reason `pinnedLoaderGaps` is not one: the excuse is re-derived
 * from the dumps themselves, so it EMPTIES ITSELF at the pin bump. The moment the dumps carry the
 * provider, these cells rejoin the gap set and the burndown demands the adapter arm and the plan
 * anchors — which is exactly the sequencing this story cannot short-circuit, and deliberately does
 * not try to: declaring plan anchors for a provider with no adapter arm reds
 * `every declared adapter arm is a provider that lane's adapter really dispatches` instead, which
 * is a worse kind of green.
 */
async function unpinnedProviderGaps() {
  measurabilityGapsPromise ??= computeMeasurabilityGaps();
  return (await measurabilityGapsPromise).unpinned;
}

/** Every engine id the checked-in sga.capabilities/2 exports record for `backend`, or `null` if unreadable. */
async function pinnedEngineIds(backend) {
  try {
    const file = backend === "mlx" ? "macos-mlx.json" : "candle-cuda.json";
    const dump = JSON.parse(
      await readFile(path.join(ROOT, "config", "engine-capabilities", "sga", file), "utf8"),
    );
    return new Set(Object.keys(dump.routes ?? {}));
  } catch {
    return null;
  }
}

/** The measurability gap set: shipped cells `--list` does not classify runnable / weights_missing. */
async function computeMeasurabilityGaps() {
  const plan = await readPlan();
  const rows = new Map();
  for (const backend of ["mlx", "candle"]) {
    const run = await planRun({ backend, anchors: null, campaign: "sc-catalog-test", hfCache: [], skipCurrent: false });
    for (const row of run.rows) rows.set(row.key, row);
  }
  const gaps = [];
  for (const cell of calibrationCatalogCells(await loadMemoryCatalog())) {
    const source = cell.parentKey ?? cell.key;
    const sourceKey = plan.anchors[source] ? source : `${source}:resident`;
    const row = rows.get(sourceKey);
    const status = row?.status ?? (plan.anchors[sourceKey] ? "unclassified" : "no_plan_anchor");
    // sc-22738: `exceeded_current` joins the two. The gap set counts cells the campaign cannot
    // REACH — a missing arm, an undeclared lane, an unbindable artifact — and a cell whose current
    // measured lower bound is already in the store is the opposite of unreached: it has evidence,
    // and re-running it could only re-establish the same inequality. A bound that stales puts the
    // cell straight back into `runnable`, so the gap set still sees it the moment it is capturable.
    if (!["runnable", "weights_missing", "exceeded_current"].includes(status)) {
      gaps.push({ ...cell, status, provider: row?.provider ?? null, reason: row?.reason ?? `${PLAN_PATH} declares no canonical anchor ${sourceKey}` });
    }
  }
  const sealed = await readWanMlxSealedProviders();
  const pinned = sealed === null
    ? []
    : gaps.filter((gap) => gap.provider !== null && gap.reason === wanMlxSealGap(gap.provider, sealed));
  // sc-24112: a provider the pinned runtime does not register on EITHER lane. Nothing in this
  // repository can make such a cell capturable — there is no engine for a capture arm to dispatch
  // to, and declaring a plan anchor for it only moves the failure to
  // `every declared adapter arm is a provider that lane's adapter really dispatches`. The dumps are
  // where that absence is recorded and they cannot be re-taken at this pin, so the excuse is
  // re-derived rather than listed and EMPTIES ITSELF at the bump: the provider appears, these cells
  // rejoin the gap set, and the burndown demands the adapter arm and the plan anchors together.
  const pinnedIds = {
    mlx: await pinnedEngineIds("mlx"),
    candle: await pinnedEngineIds("candle"),
  };
  const unpinned = gaps.filter(
    (gap) =>
      !pinned.includes(gap) &&
      pinnedIds.mlx !== null &&
      pinnedIds.candle !== null &&
      !pinnedIds.mlx.has(gap.provider ?? gap.route) &&
      !pinnedIds.candle.has(gap.provider ?? gap.route),
  );
  return {
    gaps: gaps.filter((gap) => !pinned.includes(gap) && !unpinned.includes(gap)),
    pinned,
    unpinned,
    sealed,
  };
}

function gapReport(gaps) {
  const perModel = new Map();
  for (const gap of gaps) perModel.set(gap.modelId, (perModel.get(gap.modelId) ?? 0) + 1);
  return [
    `${gaps.length} shipped tier×lane cell(s) are not measurable (per model: ${[...perModel].map(([id, n]) => `${id}=${n}`).join(", ") || "none"})`,
    ...gaps.map((gap) => `  ${gap.key.padEnd(44)} ${gap.status.padEnd(20)} ${gap.reason}`),
  ].join("\n");
}

// sc-22729 review: the burndown DENOMINATOR. A cell leaves the universe only for a ROUTING fact
// read out of worker source — never for a manifest MEASUREMENT declaration.
//
// The hazard is concrete and was live: intersecting against the matrix's `axes.<backend>.tiers`
// (whose `tiersFor` falls back to `model.candle.vramGbByTier` keys) silently deleted six real cells
// whose only crime was carrying no recorded peak yet — the exact thing the gap set counts.
const MANIFEST_ONLY_DECLARED_CELLS = [
  "flux_dev:bf16:candle", "flux_schnell:bf16:candle", "flux2_dev:bf16:candle",
  "sd3_5_large:q8:candle", "sd3_5_large_turbo:q8:candle", "sd3_5_medium:q8:candle",
];

// sc-22738 (feature-end round 1). The denominator's LANE axis, and E1's one exemption.
//
// Three claims, all mechanical:
//
//  1. Everywhere the matrix has an opinion, its `models[].backends` column equals the routing
//     catalog's answer — so moving the denominator off the matrix (see `computeShippedTieredCells`)
//     widened the universe and changed nothing else. A drift here means the generator's own
//     `routedLanes` join has moved and one of the two readers is stale.
//  2. Every `OUT_OF_MATRIX_CATALOG_ENTRIES` id the catalog still ships is ROUTED on at least one
//     lane and IS in the denominator. The matrix subtracts them for a fact about its parser, and
//     that is not an E1 exemption; this is the assertion that makes the subtraction unable to
//     silence a cell.
//  3. The general rule: a tiered manifest model is missing from the denominator on EVERY lane only
//     when the routing catalog routes it nowhere. Nothing else may remove a model.
test("the denominator's routed-lane oracle is the routing catalog, matching the typed memory catalog", async () => {
  const routed = await routedCatalogLanes();
  const catalog = await loadMemoryCatalog();
  assert.ok(catalog.models.length > 0, "the typed memory catalog publishes models");
  for (const model of catalog.models) {
    assert.deepEqual(
      model.backends ?? [],
      lanesOf(routed, model.id),
      `${model.id}: the typed catalog's routed lanes disagree with the routing catalog`,
    );
  }

  const models = await readManifestModels();
  const byId = new Map(models.map((model) => [model.id, model]));
  const universe = new Set((await shippedTieredCells()).map((cell) => cell.modelId));
  for (const id of OUT_OF_CATALOG_VIDEO_MODELS) {
    if (!byId.has(id)) continue;
    assert.ok(
      !catalog.models.some((model) => model.id === id),
      `${id} is tracked outside the anchor catalog`,
    );
    assert.ok(
      lanesOf(routed, id).length > 0,
      `${id} is outside the anchor catalog but the routing catalog routes it nowhere`,
    );
    assert.ok(
      universe.has(id),
      `${id} is routed and ships tiers, but the burndown denominator does not ask about it`,
    );
  }

  // The rule itself, over the whole catalog.
  const absent = [];
  for (const model of models) {
    const tiered = (model.downloads ?? []).some(
      (download) => !download.coRequisite && ["q4", "q8", "bf16"].includes(download.variant),
    );
    if (!tiered) continue;
    if (!universe.has(model.id) && lanesOf(routed, model.id).length > 0) absent.push(model.id);
  }
  assert.deepEqual(
    absent,
    [],
    "a tiered manifest model may leave the denominator on every lane ONLY because the routing " +
      "catalog routes it nowhere (epic 22723 E1)",
  );
});

test("the gap-set denominator is narrowed only by code-derived tier overrides", async () => {
  const { cells, dropped } = await tieredCellUniverse();
  const overrides = await codeDerivedTierOverrides();
  // Every drop names an override key the WORKER SOURCE produced, and drops only tiers that key omits.
  for (const drop of dropped) {
    const key = `${drop.modelId}:${drop.backend}`;
    assert.ok(overrides.has(key), `${drop.key} was dropped with no code-derived override for ${key}`);
    assert.deepEqual(drop.override, overrides.get(key), drop.key);
    assert.ok(!drop.override.includes(drop.tier), `${drop.key} is inside its own override`);
  }
  // Exercise the narrowing rule even when every currently shipped tier is loadable.
  const denseOnly = (await readManifestModels()).find((model) => model.id === "flux2_klein_9b_true_v2");
  const download = denseOnly.downloads.find((row) => !row.coRequisite);
  const fixture = {
    ...denseOnly,
    downloads: [...denseOnly.downloads, { ...download, variant: "q4", platforms: ["macos"] }],
  };
  const fixtureUniverse = await computeShippedTieredCells([fixture]);
  assert.ok(fixtureUniverse.dropped.some((drop) => drop.key === "flux2_klein_9b_true_v2:q4:mlx"));

  // …and the six cells a manifest-declaration intersection would have deleted are all present.
  const universe = new Set(cells.map((cell) => cell.key));
  for (const key of MANIFEST_ONLY_DECLARED_CELLS) {
    assert.ok(universe.has(key), `${key} left the denominator with no routing fact behind it`);
  }

  // The shape rule behind those six: the denominator is INDEPENDENT of every `vramGbByTier`
  // measurement declaration. Recomputed over a manifest with every lane's `vramGbByTier` stripped,
  // the universe must be the live one, cell for cell — a derivation that consulted the declaration
  // (as the matrix's `tiersFor` fallback does) would lose exactly the cells with no peak recorded.
  const stripped = (await readManifestModels()).map((model) => {
    const copy = { ...model };
    for (const backend of ["candle", "mlx"]) {
      if (copy[backend]?.vramGbByTier === undefined) continue;
      const { vramGbByTier: _dropped, ...rest } = copy[backend];
      copy[backend] = rest;
    }
    return copy;
  });
  const recomputed = await computeShippedTieredCells(stripped);
  assert.deepEqual(
    recomputed.cells.map((cell) => cell.key).sort(),
    cells.map((cell) => cell.key).sort(),
    "the denominator reads a vramGbByTier measurement declaration somewhere",
  );
  assert.deepEqual(
    recomputed.dropped.map((drop) => drop.key).sort(),
    dropped.map((drop) => drop.key).sort(),
    "the override drops read a vramGbByTier measurement declaration somewhere",
  );
});

// sc-22731: the tier axis is per LANE, and the rule is the manifest's own `platforms` selection —
// not a hand-kept list of exempt cells. Asserted as a KEY SET on the one family that instantiates
// it today, plus the invariant that drives it, so a new platform-gated download is covered without
// editing this test and a cell can never be exempted by being forgotten.
test("a lane only claims the tiers whose downloads that lane's host would fetch", async () => {
  const models = await readManifestModels();
  const cells = await shippedTieredCells();
  const keys = new Set(cells.map((cell) => cell.key));

  // SANA: three MLX turnkey tiers (`platforms: ["macos"]`) and ONE dense Candle snapshot
  // (`platforms: ["windows", "linux"]`), so the two lanes claim different tier sets for one model.
  for (const modelId of ["sana_1600m", "sana_sprint_1600m"]) {
    assert.deepEqual(
      cells.filter((cell) => cell.modelId === modelId).map((cell) => cell.key).sort(),
      [`${modelId}:bf16:candle`, `${modelId}:bf16:mlx`, `${modelId}:q4:mlx`, `${modelId}:q8:mlx`].sort(),
      `${modelId}: the packed tiers are macOS turnkeys; Candle loads the upstream dense snapshot`,
    );
  }
  // SenseNova-U1 Infographic V3 splits its packed tiers by platform into MLX and `-candle` twins and
  // ships an ungated bf16 tier, so every tier is still claimed on both lanes — the case that proves
  // the rule above is a filter and not a blanket narrowing. (SW-F408 retired Chroma1, which held this
  // role with downloads that carried no `platforms` key at all.)
  for (const modelId of ["sensenova_u1_8b_infographic_v3", "sensenova_u1_8b_infographic_v3_fast"]) {
    assert.deepEqual(
      cells.filter((cell) => cell.modelId === modelId).map((cell) => cell.key).sort(),
      ["bf16", "q4", "q8"].flatMap((tier) => [`${modelId}:${tier}:candle`, `${modelId}:${tier}:mlx`]).sort(),
      `${modelId}: every shipped tier reaches both lanes`,
    );
  }
  // And the invariant itself, over the whole catalog: a claimed cell is exactly one whose tier
  // something on this lane can open — a download the host fetches, an untiered bundle it fetches,
  // or a route rule that declares the tier — and an unclaimed (routed model, shipped tier) has none
  // of the three.
  const routed = await routedCatalogLanes();
  const laneTiers = await routeLaneTiers();
  const overrides = await codeDerivedTierOverrides();
  for (const model of models) {
    const shipped = (model.downloads ?? []).filter(
      (download) => !download.coRequisite && ["q4", "q8", "bf16"].includes(download.variant),
    );
    for (const backend of lanesOf(routed, model.id)) {
      const bundled = laneHasTierBundle(model, backend);
      const floor = laneTiers.get(`${backend}:${model.id}`) ?? new Set();
      // sc-22729: and the lane's own code must be able to LOAD the tier — see
      // `codeDerivedTierOverrides`, the only other narrowing this denominator admits.
      const override = overrides.get(`${model.id}:${backend}`);
      for (const tier of new Set(shipped.map((download) => download.variant))) {
        const serves =
          (bundled ||
            floor.has(tier) ||
            shipped.some(
              (download) => download.variant === tier && downloadServesLane(download, backend),
            )) &&
          (!override || override.includes(tier));
        assert.equal(
          keys.has(`${model.id}:${tier}:${backend}`),
          serves,
          `${model.id}:${tier}:${backend} is claimed iff something on that lane can open the tier`,
        );
      }
    }
  }
});

// sc-22737. The ONE cell of this story's table that is deliberately not claimed, and the reason,
// asserted against the two sources that decide it rather than against a hand-kept exemption list.
//
// `ltx_2_3:bf16:candle` is an unrouted (lane, tier), which is epic 22723 E1's one exemption:
//
//   1. the manifest ships LTX-2.3's `bf16` download as `platforms: ["macos"]`, so no Candle host
//      ever fetches it, and LTX-2.3's only untiered download is a co-requisite rather than a tier
//      bundle (see `laneHasTierBundle`);
//   2. the worker resolves no dense off-Mac tier —
//      `video_jobs/candle.rs#candle_ltx_bundle_tier_across_revisions` returns `None` for
//      `CandleLtxTier::Bf16`, while its q4 and q8 arms return a subdirectory.
//
// Both halves are read here, so the exemption cannot outlive either reason: shipping a Candle-served
// bf16 download, or teaching the worker to resolve one, turns this case RED and demands the cell.
test("ltx_2_3 claims q4 and q8 on candle, and bf16 only on mlx", async () => {
  const models = await readManifestModels();
  const ltx = models.find((model) => model.id === "ltx_2_3");
  assert.ok(ltx, "the catalog still carries ltx_2_3");

  // (1) The manifest half.
  const bf16 = (ltx.downloads ?? []).filter(
    (download) => download.variant === "bf16" && !download.coRequisite,
  );
  assert.equal(bf16.length, 1, "ltx_2_3 ships exactly one bf16 row");
  assert.equal(
    downloadServesLane(bf16[0], "candle"),
    false,
    "ltx_2_3's bf16 download is macOS-only; a Candle-served one would make the cell real",
  );
  assert.equal(
    laneHasTierBundle(ltx, "candle"),
    false,
    "ltx_2_3's only untiered download is a co-requisite, not a tier bundle",
  );

  // (2) The worker half, read off the source that decides it.
  const worker = await readFile(
    path.join(ROOT, "crates/sceneworks-worker/src/video_jobs/candle.rs"),
    "utf8",
  );
  const resolver = worker.match(
    /fn candle_ltx_bundle_tier_across_revisions\([\s\S]*?\n\}/,
  )?.[0];
  assert.ok(resolver, "the Candle LTX tier resolver must still be findable");
  assert.match(
    resolver,
    /CandleLtxTier::Bf16 => return None/,
    "the Candle lane resolves no dense LTX-2.3 tier; if it does now, bf16:candle is a real cell",
  );
  for (const tier of ["q4", "q8"]) {
    assert.ok(resolver.includes(`"${tier}"`), `the Candle lane resolves the ${tier} tier subdir`);
  }

  // And therefore the claimed key set is exactly five cells.
  assert.deepEqual(
    (await shippedTieredCells())
      .filter((cell) => cell.modelId === "ltx_2_3")
      .map((cell) => cell.key)
      .sort(),
    [
      "ltx_2_3:bf16:mlx",
      "ltx_2_3:q4:candle",
      "ltx_2_3:q4:mlx",
      "ltx_2_3:q8:candle",
      "ltx_2_3:q8:mlx",
    ],
  );
});

// Epic 22723 E1/E2: measurability is a SHAPE claim over the manifest and the plan — no weights, no
// GPU, no frozen count. `weights_missing` is measurable (the host merely lacks the snapshot);
// anything else names work: a missing plan anchor, a missing adapter arm, a missing closure
// declaration, or a harness that cannot bind the lane.
test("the z-image family is measurable on every shipped tier of every routed lane", async () => {
  const cells = (await shippedTieredCells()).filter((cell) => ["z_image", "z_image_edit", "z_image_turbo"].includes(cell.modelId));
  assert.ok(cells.length >= 3 * 3 * 2, "z_image / z_image_edit / z_image_turbo × three tiers × two lanes are all shipped and routed");
  const gaps = (await measurabilityGaps()).filter((gap) => ["z_image", "z_image_edit", "z_image_turbo"].includes(gap.modelId));
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// Epic 22723 E1/E2, story sc-22727: the whole FLUX.2 family, on every shipped tier of both lanes.
// `flux2_klein_9b_true_v2` is deliberately not here — it ships no tiered download (its manifest
// binds one converted single-file snapshot), so it is not a shipped TIERED cell at all.
test("the flux2 family is measurable on every shipped tier of every routed lane", async () => {
  const family = ["flux2_dev", "flux2_klein_9b", "flux2_klein_9b_kv"];
  const cells = (await shippedTieredCells()).filter((cell) => family.includes(cell.modelId));
  assert.ok(cells.length >= 3 * 3 * 2, "three models x three tiers x two lanes are all shipped and routed");
  const gaps = (await measurabilityGaps()).filter((gap) => family.includes(gap.modelId));
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// sc-22725: the two families that already had one candle arm each — Qwen-Image (an ordinary tier
// root) and LTX-2.5 (a harness-bound snapshot under a second engine id) — on every shipped tier of
// every routed lane. Same shape claim as the z-image case above: manifest + plan + declarations.
test("qwen_image and ltx_2_5 are measurable on every shipped tier of every routed lane", async () => {
  const families = ["qwen_image", "ltx_2_5"];
  const cells = (await shippedTieredCells()).filter((cell) => families.includes(cell.modelId));
  assert.ok(cells.length >= 2 * 3 * 2, "both models × three tiers × two lanes are shipped and routed");
  const gaps = (await measurabilityGaps()).filter((gap) => families.includes(gap.modelId));
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// sc-22729: the SDXL family — five catalog models the worker routes onto ONE engine id (`sdxl`)
// plus the bespoke `instantid` route — on every shipped tier of every lane that routes them.
//
// Every cell is declared by its plan and closure entries on both lanes, including the packed
// InstantID tiers now supported by the Candle provider.
// A Candle cell whose `SDXL_ROUTES` revision differs from the shipped revision cannot be sealed
// by the engine. The exclusion is derived from the pinned engine and manifest on every run.
const SDXL_FAMILY = [
  "sdxl", "realvisxl", "realvisxl_lightning", "illustrious_xl_v1", "illustrious_xl_v2",
  "instantid_realvisxl",
];

/**
 * Every candle cell of `cells` the engine's own route table blocks at the pinned inference
 * checkout, derived exactly as `classifyAnchor` derives it: the `sdxlRoute` families only, on the
 * candle lane only, refused only when `sdxlCandleRouteDrift` says so. With no checkout to read,
 * nothing is refused — that is `SDXL_ROUTES_UNCHECKED`, not a gap.
 */
async function sdxlCandleRouteDriftCells(cells) {
  const routes = await readSdxlCandleRoutes();
  if (!routes) return [];
  const [plan, models] = [await readPlan(), await readManifestModels()];
  return cells
    .filter((cell) => cell.backend === "candle"
      && familyFor(cell.modelId, plan.anchors[cell.key]?.provider)?.sdxlRoute
      && sdxlCandleRouteDrift(cell.modelId, cell.tier, routes, models) !== null)
    .map((cell) => cell.key);
}

test("the sdxl family is measurable on every shipped tier of every routed lane", async () => {
  const cells = (await shippedTieredCells()).filter((cell) => SDXL_FAMILY.includes(cell.modelId));
  const perModel = new Map();
  for (const cell of cells) perModel.set(cell.modelId, (perModel.get(cell.modelId) ?? 0) + 1);
  for (const modelId of SDXL_FAMILY) {
    assert.ok(perModel.get(modelId) > 0, `${modelId} ships no tiered cell at all`);
  }
  // Candle InstantID now supports all three shipped tiers, independently calibrated.
  assert.deepEqual(
    cells.filter((cell) => cell.modelId === "instantid_realvisxl" && cell.backend === "candle")
      .map((cell) => cell.tier).sort(),
    ["bf16", "q4", "q8"],
    "the candle InstantID stack must include its supported packed tiers",
  );
  // Every family cell is measurable except the candle routes the engine cannot seal — and with no
  // inference checkout to read, there are none of those either, because the refusal is DERIVED.
  // Both sides of the comparison are read, so neither mode can quietly assert nothing.
  const gaps = (await measurabilityGaps()).filter((gap) => SDXL_FAMILY.includes(gap.modelId));
  assert.deepEqual(
    gaps.map((gap) => gap.key).sort(),
    (await sdxlCandleRouteDriftCells(cells)).sort(),
    gapReport(gaps),
  );
  // …and those are refused for the engine's own reason, not as missing plan or adapter work.
  for (const gap of gaps) {
    assert.equal(gap.status, "harness_unsupported", `${gap.key}: ${gap.reason}`);
    assert.match(gap.reason, /candle-gen-sdxl pins route/, gap.key);
    assert.match(gap.reason, /path_has_snapshot/, gap.key);
    assert.doesNotMatch(gap.reason, /declares no anchor/, `${gap.key} IS planned`);
  }
});

// Every shipped cell is declared by a plan anchor and both closure
// declarations on every routed lane. A cell an engine defect blocks today is still declared: the
// defect blocks CAPTURE, never DECLARATION (epic 22723 E1), and a dropped declaration would erase
// the only record that the cell is owed a measurement.
test("every sdxl-family cell carries a plan anchor and a loader-closure declaration on its lane", async () => {
  const plan = await readPlan();
  const closures = JSON.parse(await readFile(path.join(ROOT, "config/anchor-loader-closures.json"), "utf8"));
  const cells = (await shippedTieredCells()).filter((cell) => SDXL_FAMILY.includes(cell.modelId));
  // All five SDXL members and the bespoke InstantID route carry three tiers on both lanes.
  const shape = new Map();
  for (const cell of cells) {
    const key = `${cell.modelId}:${cell.backend}`;
    shape.set(key, [...(shape.get(key) ?? []), cell.tier].sort());
  }
  assert.deepEqual(
    Object.fromEntries([...shape].sort()),
    Object.fromEntries([
      ...["sdxl", "realvisxl", "realvisxl_lightning", "illustrious_xl_v1", "illustrious_xl_v2"]
        .flatMap((id) => ["candle", "mlx"].map((lane) => [`${id}:${lane}`, ["bf16", "q4", "q8"]])),
      ["instantid_realvisxl:candle", ["bf16", "q4", "q8"]],
      ["instantid_realvisxl:mlx", ["bf16", "q4", "q8"]],
    ].sort()),
  );
  const population = new Map(calibrationCatalogCells(await loadMemoryCatalog()).map(cell => [cell.key, cell]));
  for (const cell of cells) {
    const source = population.get(cell.key).parentKey ?? cell.key;
    assert.ok(plan.anchors[source] || plan.anchors[`${source}:resident`], `${PLAN_PATH} declares no canonical anchor ${source}`);
    assert.ok(
      closures.models[`${source.split(":")[0]}:${cell.backend}`],
      `config/anchor-loader-closures.json declares no loader closure ${cell.modelId}:${cell.backend}`,
    );
  }
  for (const tier of ["bf16", "q4", "q8"]) {
    const key = `instantid_realvisxl:${tier}:candle`;
    const resident = plan.anchors[`${key}:resident`];
    const optimized = plan.anchors[`${key}:optimized`];
    assert.equal(resident.referenceCount, 1, `${key} resident reference`);
    assert.equal(optimized.referenceCount, 1, `${key} optimized reference`);
    assert.equal(resident.strategy.rung, "resident", key);
    assert.equal(optimized.strategy.rung, "bounded_transformer_residency", key);
    assert.equal(optimized.loadShape, "deferred_materialization", key);
  }
});

// sc-22729 review: the exclusion is DERIVED from both revisions, never written down. Three
// directions, none of which depends on which way the pinned tree happens to sit: every route the
// engine declares is compared (at this pin they all agree, so nothing is excluded), a route one
// revision off refuses every shipped tier, and a route the engine drops is refused for THAT reason.
// Needs the pinned inference source: the whole claim is about what the ENGINE declares. On CI the
// parity-scaffold job fetches it and sets INFERENCE_REPO, so a missing clone there is a failure and
// not a skip — the same rule `anchor-loader-closure.test.mjs` follows for the same reason.
const sdxlRoutesAvailable = (await readSdxlCandleRoutes()) !== null;
if (!sdxlRoutesAvailable && process.env.CI) {
  throw new Error(
    `no inference checkout supplies ${SDXL_ROUTES_PATH}. On CI this is a FAILURE, not a skip: ` +
      "check.yml's parity-scaffold job fetches the pinned revision and sets INFERENCE_REPO.",
  );
}
const skipWithoutRoutes = sdxlRoutesAvailable
  ? false
  : `no inference checkout supplies ${SDXL_ROUTES_PATH}`;

// sc-22736, pin 8a65db2a: the inference-side repair landed, so the LIVE answer for every routed
// model is now "no refusal". The claim this test makes was never "Illustrious drifts" — it was that
// the refusal TRACKS the two revisions in both directions. So the live tree is asserted to agree
// everywhere, and the refusing direction is exercised by SYNTHESIZING a disagreement on a real
// route rather than by depending on one model still being broken upstream.
test("the sdxl candle refusal is derived from the engine's own route revision", { skip: skipWithoutRoutes }, async () => {
  const models = await readManifestModels();
  const routes = await readSdxlCandleRoutes();
  assert.ok(routes.size >= 5, "the engine declares the whole routed family");
  for (const [modelId, route] of routes) {
    // An engine that ships what the manifest ships refuses nothing…
    const shipped = tierDownload(models, modelId, route.repository, "q4").revision;
    const agreed = new Map(routes).set(modelId, { ...route, revision: shipped });
    assert.equal(sdxlCandleRouteDrift(modelId, "q4", agreed, models), null, `${modelId}: equal revisions must clear it`);
    // …and one revision off refuses every shipped tier of that model, with no edit to this
    // repository either way. Both directions are synthetic, so the case proves the DERIVATION
    // rather than whichever way the pinned engine happens to sit — that is `the sdxl family is
    // measurable…`'s job, and it reads the same two sources.
    const drifted = new Map(routes).set(modelId, { ...route, revision: REVISION });
    for (const tier of ["q4", "q8", "bf16"]) {
      assert.match(sdxlCandleRouteDrift(modelId, tier, drifted, models), /candle-gen-sdxl pins route/, `${modelId}:${tier}`);
    }
  }
  // A route the engine does not declare AT ALL is refused for that reason, not silently admitted.
  const without = new Map(routes);
  without.delete("illustrious_xl_v1");
  assert.match(sdxlCandleRouteDrift("illustrious_xl_v1", "q4", without, models), /declares no route/);
});

test("SDXL_ROUTES is parsed from the engine source, and an unreadable checkout refuses nothing", async () => {
  const routes = parseSdxlRoutes(`
pub const SDXL_ROUTES: &[SdxlRoute] = &[
    SdxlRoute { id: "a", repository: "Org/a", revision: "aa", edit: true, lightning: false },
    SdxlRoute { id: "b", repository: "Org/b", revision: "bb", edit: false, lightning: true },
];
`);
  assert.deepEqual([...routes.keys()], ["a", "b"]);
  assert.deepEqual(routes.get("b"), { repository: "Org/b", revision: "bb" });
  assert.throws(() => parseSdxlRoutes("// no table here"), /no longer declares a parsable SDXL_ROUTES/);
  assert.equal(await readSdxlCandleRoutes(path.join(ROOT, "no", "such", "checkout")), null);
  assert.equal(await readSdxlCandleRoutes(""), null, "no inference checkout is not a refusal");

  // With nothing to compare against, the cell classifies as it otherwise would and SAYS so.
  const plan = await readPlan();
  const key = "sdxl:q4:candle";
  const row = await classifyAnchor(key, plan.anchors[key], {
    models: await readManifestModels(),
    backend: "candle",
    hubs: [path.join(ROOT, "no", "such", "hub")],
    current: new Map(),
    captured: new Map(),
    declaredLanes: new Set(["sdxl:candle"]),
    declaredProviders: new Set(["candle:sdxl"]),
    sdxlRoutes: null,
  });
  assert.equal(row.status, "weights_missing");
  assert.equal(row.routeCheck, SDXL_ROUTES_UNCHECKED);
});

// sc-22738. `wan_2_2_t2v_14b:{bf16,q4,q8}:mlx` classified `runnable` and every booked capture died
// AFTER the load (273 s for bf16, 114 s for q4) on "loaded wan2_2_t2v_14b exposed no memory-strategy
// contract". Nothing the classifier read could see it: the anchor loader closure names
// `i2v_memory_strategy.rs` as the memory-strategy entry point for BOTH A14B routes, and that file
// registers the two identically. The divergence is in the loader one file over.
test("a Wan MLX route whose pinned loader seals no receipt is not measurable, and an unreadable checkout refuses nothing", async () => {
  // The two loader shapes, verbatim in the part that matters: one seals, one does not.
  const source = `
pub const MODEL_ID_T2V_14B: &str = "wan2_2_t2v_14b";
pub const MODEL_ID_I2V_14B: &str = "wan2_2_i2v_14b";
pub fn load_t2v_14b(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    // A comment naming crate::i2v_memory_strategy::prepare(spec, MODEL_ID_T2V_14B) is prose.
    Ok(Box::new(Wan14b { i2v_memory: None }))
}
pub fn load_i2v_14b(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    let i2v_memory = Some(crate::i2v_memory_strategy::prepare(spec, MODEL_ID_I2V_14B)?);
    Ok(Box::new(Wan14b { i2v_memory }))
}
`;
  const sealed = parseWanMlxSealedProviders(source);
  assert.deepEqual([...sealed], ["wan2_2_i2v_14b"], "a commented-out seal is prose, not a seal");
  assert.equal(wanMlxSealGap("wan2_2_i2v_14b", sealed), null);
  assert.match(wanMlxSealGap("wan2_2_t2v_14b", sealed), /seals no memory receipt for wan2_2_t2v_14b/);
  // Fail-closed both ways: an unresolvable provider const, and a source that seals nothing at all,
  // THROW rather than reporting every Wan MLX route as unsealed on a parser failure.
  assert.throws(
    () => parseWanMlxSealedProviders("crate::i2v_memory_strategy::prepare(spec, MODEL_ID_MYSTERY)"),
    /declares no `const … : &str` value for/,
  );
  assert.throws(() => parseWanMlxSealedProviders("fn load_t2v_14b() {}"), /for no route at all/);

  // Live: the pinned checkout's own loader, and the classification it produces for the T2V cell.
  const live = await readWanMlxSealedProviders();
  assert.equal(await readWanMlxSealedProviders(path.join(ROOT, "no", "such", "checkout")), null);
  assert.equal(await readWanMlxSealedProviders(""), null, "no inference checkout is not a refusal");
  const plan = await readPlan();
  const key = "wan_2_2_t2v_14b:q4:mlx";
  const models = await readManifestModels();
  const context = (wanMlxSealed) => ({
    models,
    backend: "mlx",
    hubs: [path.join(ROOT, "no", "such", "hub")],
    current: new Map(),
    captured: new Map(),
    declaredLanes: new Set(["wan_2_2_t2v_14b:mlx", "wan_2_2_i2v_14b:mlx"]),
    declaredProviders: new Set(["mlx:wan2_2_t2v_14b", "mlx:wan2_2_i2v_14b"]),
    wanMlxSealed,
  });
  // With nothing to read, the cell classifies as it otherwise would and SAYS the check did not run.
  const unchecked = await classifyAnchor(key, plan.anchors[key], context(null));
  assert.equal(unchecked.routeCheck, WAN_MLX_SEAL_UNCHECKED);
  assert.notEqual(unchecked.status, "harness_unsupported");
  // An unsealed T2V loader is a refusal that names the missing contract, and it is SCOPED: the I2V
  // route on the same family marker, and the T2V route once its loader seals, stay measurable.
  const unsealed = new Set(["wan2_2_ti2v_5b", "wan2_2_i2v_14b"]);
  const refused = await classifyAnchor(key, plan.anchors[key], context(unsealed));
  assert.equal(refused.status, "harness_unsupported");
  assert.match(refused.reason, /exposed no memory-strategy contract/);
  const i2vKey = "wan_2_2_i2v_14b:q4:mlx";
  const sibling = await classifyAnchor(i2vKey, plan.anchors[i2vKey], context(unsealed));
  assert.notEqual(sibling.status, "harness_unsupported", "the refusal is per route, not per family");
  const fixed = await classifyAnchor(key, plan.anchors[key], context(new Set([...unsealed, "wan2_2_t2v_14b"])));
  assert.notEqual(fixed.status, "harness_unsupported", "a pin whose loader seals re-admits the cell");

  // And the fact itself at the pin this repository ships, so a bump that fixes it is visible here.
  if (live === null) {
    assert.ok(!process.env.CI, `on CI the pinned inference checkout must supply ${WAN_MLX_LOADER_PATH}`);
  } else {
    assert.ok(live.has("wan2_2_i2v_14b"), "the I2V loader has always sealed; a parser that reads it as unsealed is broken");
    assert.ok(live.has("wan2_2_ti2v_5b"), "the TI2V-5B loader has always sealed");
  }
});

// sc-22729: the three caller-staged SDXL components are declared in TWO places — the catalog's
// `SDXL_COMPONENTS` and the candle adapter's own `SDXL_COMPONENTS` — and `candle-gen-sdxl`
// validates all three at exact upstream revisions. A rename on one side would leave a capture
// binding a component the engine never sees, so the two lists are proven equal here.
test("the staged SDXL component declarations bind candle co-requisites in builtin.models.jsonc", async () => {
  assert.equal(SDXL_COMPONENTS.length, 3);
  for (const component of SDXL_COMPONENTS) {
    assert.match(component.env, /^SCENEWORKS_SDXL_COMPONENT_[A-Z0-9_]+$/);
    assert.deepEqual([...(component.arms ?? [])].sort(), ["candle"]);
  }
  // Every component repo is a real corequisite of every SDXL-family model, so `tierDownload`
  // resolves a revision for it rather than falling back to an unrelated download.
  const models = await readManifestModels();
  for (const modelId of SDXL_FAMILY) {
    for (const component of SDXL_COMPONENTS) {
      const download = tierDownload(models, modelId, component.repo, "q4");
      assert.match(download.revision, /^[0-9a-f]{40}$/, `${modelId}/${component.repo}`);
      assert.equal(download.coRequisite, true, `${modelId}/${component.repo} must be a corequisite`);
    }
  }
});

// sc-22728: the Qwen EDIT family — two catalog ids on one engine provider, one of which loads a
// built-in distill LoRA — on every shipped tier of every routed lane. Same shape claim as the two
// cases above: manifest tiers + matrix lanes + plan anchors + both closure declarations.
test("the qwen edit family is measurable on every shipped tier of every routed lane", async () => {
  const families = ["qwen_image_edit_2511", "qwen_image_edit_2511_lightning"];
  const cells = (await shippedTieredCells()).filter((cell) => families.includes(cell.modelId));
  assert.ok(cells.length >= 2 * 3 * 2, "both edit ids × three tiers × two lanes are shipped and routed");
  const gaps = (await measurabilityGaps()).filter((gap) => families.includes(gap.modelId));
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// sc-22726. Same shape claim, for the FLUX.1 family: `flux_dev` and `flux_schnell` are the two base
// text-to-image providers of the shared FLUX.1 engine crates, and `pulid_flux_dev` is the identity
// route over the same FLUX.1-dev backbone — a REGISTRY route on mlx and a BESPOKE one on candle.
test("the flux.1 family is measurable on every shipped tier of every routed lane", async () => {
  const family = ["flux_dev", "flux_schnell", "pulid_flux_dev"];
  const cells = (await shippedTieredCells()).filter((cell) => family.includes(cell.modelId));
  assert.equal(cells.length, 3 * 3 * 2, "three models x three shipped tiers x two routed lanes");
  const gaps = (await measurabilityGaps()).filter((gap) => family.includes(gap.modelId));
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// sc-22732. Same shape claim, for the turnkey still family: five catalog models over three engine
// crate pairs (`*-gen-kolors`, `*-gen-ideogram`, `*-gen-lens`), every one a plain reference-free
// text-to-image route whose engine id equals its catalog model id.
test("the Kolors and Ideogram families are measurable on every shipped tier of every routed lane", async () => {
  const family = ["kolors", "ideogram_4", "ideogram_4_turbo"];
  const cells = (await shippedTieredCells()).filter((cell) => family.includes(cell.modelId));
  // The expected KEY SET, spelled out for the same reason the sc-22731 case below spells its own
  // out: a frozen `5 * 3 * 2` says only how MANY cells there should be, so a cell silently lost on
  // one member and gained on another still comes to 30 and this case stays green. Every member is
  // derivable from the manifest — none of these five carries a `platforms` key on any download, so
  // all three tiers are real on both routed lanes.
  const expected = family.flatMap((id) =>
    ["bf16", "q4", "q8"].flatMap((tier) => [`${id}:${tier}:candle`, `${id}:${tier}:mlx`]),
  );
  assert.deepEqual(cells.map((cell) => cell.key).sort(), expected.sort());
  const gaps = (await measurabilityGaps()).filter((gap) => family.includes(gap.modelId));
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// sc-22733. Same shape claim, for the Mage-Flow family: SIX registered engine providers (three
// text-to-image checkpoints and three instruction editors), each with its own tiered rehost, all
// sharing ONE text-encoder/VAE components snapshot. Key sets, never a frozen count.
// sc-22730. Same shape claim, for the SD3.5 family: three DISTINCT base text-to-image providers of
// the shared SD3.5 engine crates, each with its OWN tiered rehost, on the registry path of BOTH
// lanes. `sd3_5_*` is the catalog model id AND the engine provider id, so no alias is involved.
test("the sd3.5 family is measurable on every shipped tier of every routed lane", async () => {
  const family = ["sd3_5_large", "sd3_5_large_turbo", "sd3_5_medium"];
  const cells = (await shippedTieredCells()).filter((cell) => family.includes(cell.modelId));
  assert.equal(cells.length, 3 * 3 * 2, "three models x three shipped tiers x two routed lanes");
  const gaps = (await measurabilityGaps()).filter((gap) => family.includes(gap.modelId));
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// sc-22735. The Krea family widening. `krea_2_raw` is the undistilled base of the SAME two engine
// crates Turbo rides, off its own tiered rehost, on BOTH lanes. The lane axis is DERIVED from the matrix here rather than
// asserted as a count per model, so a routing change moves the expectation with it: the assertion
// is that every routed lane of every shipped tier is measurable, whichever lanes those are.
test("the krea family is measurable on every shipped tier of every routed lane", async () => {
  const family = ["krea_2_turbo", "krea_2_raw"];
  const cells = (await shippedTieredCells()).filter((cell) => family.includes(cell.modelId));
  const lanes = new Map();
  for (const cell of cells) lanes.set(cell.modelId, (lanes.get(cell.modelId) ?? new Set()).add(cell.backend));
  assert.deepEqual(
    [...lanes].map(([id, backends]) => [id, [...backends].sort()]).sort(),
    [
      ["krea_2_raw", ["candle", "mlx"]],
      ["krea_2_turbo", ["candle", "mlx"]],
    ],
    "the matrix routes both image members on both lanes",
  );
  assert.equal(cells.length, 3 * 2 + 3 * 2, "three shipped tiers per routed lane, per member");
  const gaps = (await measurabilityGaps()).filter((gap) => family.includes(gap.modelId));
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// sc-22731. Same shape claim, for the SANA family (SW-F408 retired Chroma1, the ordinary case this
// test once paired it with). SANA is not ordinary: its packed tiers are
// `platforms: ["macos"]` turnkeys and the Candle lane has ONE dense cell per route, which is an
// unrouted (lane, tier) rather than a measurement that has been skipped.
test("the sana family is measurable on every shipped tier of every routed lane", async () => {
  const family = ["sana_1600m", "sana_sprint_1600m"];
  const cells = (await shippedTieredCells()).filter((cell) => family.includes(cell.modelId));
  // The expected KEY SET, spelled out (sc-22731 review): a frozen count says only how MANY cells
  // there should be. Every member below is derivable from the manifest — SANA's packed tiers are
  // `platforms: ["macos"]` turnkeys and its only off-Mac download is the untiered dense diffusers
  // snapshot, so its Candle lane has ONE cell per route — and naming them is what makes a lost or
  // gained cell say WHICH.
  const expected = [
    ...["sana_1600m", "sana_sprint_1600m"].flatMap((id) => [
      `${id}:bf16:candle`,
      `${id}:bf16:mlx`,
      `${id}:q4:mlx`,
      `${id}:q8:mlx`,
    ]),
  ];
  assert.deepEqual(cells.map((cell) => cell.key).sort(), expected.sort());
  const gaps = (await measurabilityGaps()).filter((gap) => family.includes(gap.modelId));
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// The Ideogram bf16 tier is the only shipped cell whose artifact is NOT the family's default
// repository, so the `tiers` override is exercised end to end rather than only asserted as data:
// the wrong binding would still classify `runnable`, and would only ever show up as a wrong
// repository and a wrong revision inside a captured record's loadability fingerprint.
test("the turnkey still family binds one artifact per member, and Ideogram's bf16 tier binds its own repository", async () => {
  const hub = await fakeHub([
    ["SceneWorks/kolors-mlx", REVISION, "q4"],
    ["SceneWorks/ideogram-4-mlx", REVISION, "q4"],
    ["SceneWorks/ideogram-4", UPSTREAM, "bf16"],
  ]);
  for (const backend of ["mlx", "candle"]) {
    const context = { models: fakeModels(), backend, hubs: [hub], current: new Map(), captured: new Map() };

    const kolors = await classifyAnchor(`kolors:q4:${backend}`, { provider: "kolors" }, context);
    assert.equal(kolors.status, "runnable", `${backend}: ${kolors.reason}`);
    assert.deepEqual(kolors.env, {
      SCENEWORKS_KOLORS_REPOSITORY: "SceneWorks/kolors-mlx",
      SCENEWORKS_KOLORS_REVISION: REVISION,
      SCENEWORKS_KOLORS_ROOT: snapshotPath(hub, "SceneWorks/kolors-mlx", REVISION, "q4"),
      SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/kolors-mlx",
      SCENEWORKS_ADAPTER_REVISION: REVISION,
      SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/kolors-mlx", REVISION, "q4"),
    });

    // Both Ideogram members: q4 from the packed turnkey, bf16 from the second repository.
    for (const [modelId, provider] of [["ideogram_4", "ideogram_4"], ["ideogram_4_turbo", "ideogram_4_turbo"]]) {
      const packed = await classifyAnchor(`${modelId}:q4:${backend}`, { provider }, context);
      assert.equal(packed.status, "runnable", `${backend} ${modelId}: ${packed.reason}`);
      assert.deepEqual(packed.env, {
        SCENEWORKS_IDEOGRAM_REPOSITORY: "SceneWorks/ideogram-4-mlx",
        SCENEWORKS_IDEOGRAM_REVISION: REVISION,
        SCENEWORKS_IDEOGRAM_ROOT: snapshotPath(hub, "SceneWorks/ideogram-4-mlx", REVISION, "q4"),
        SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/ideogram-4-mlx",
        SCENEWORKS_ADAPTER_REVISION: REVISION,
        SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/ideogram-4-mlx", REVISION, "q4"),
      });
      const dense = await classifyAnchor(`${modelId}:bf16:${backend}`, { provider }, context);
      assert.equal(dense.status, "runnable", `${backend} ${modelId}: ${dense.reason}`);
      assert.deepEqual(dense.env, {
        SCENEWORKS_IDEOGRAM_BF16_REPOSITORY: "SceneWorks/ideogram-4",
        SCENEWORKS_IDEOGRAM_BF16_REVISION: UPSTREAM,
        SCENEWORKS_IDEOGRAM_BF16_ROOT: snapshotPath(hub, "SceneWorks/ideogram-4", UPSTREAM, "bf16"),
        SCENEWORKS_ADAPTER_REPOSITORY: "SceneWorks/ideogram-4",
        SCENEWORKS_ADAPTER_REVISION: UPSTREAM,
        SCENEWORKS_ADAPTER_WEIGHTS_ROOT: snapshotPath(hub, "SceneWorks/ideogram-4", UPSTREAM, "bf16"),
      });
    }

    // A tier the host does not hold is `weights_missing`, and the reason names the repository the
    // tier actually ships from — the packed one for q8, never the bf16 repo.
    const missing = await classifyAnchor(`ideogram_4:q8:${backend}`, { provider: "ideogram_4" }, context);
    assert.equal(missing.status, "weights_missing");
    assert.match(missing.reason, /ideogram-4-mlx@.*\/q8 on this host/);
  }

});

// sc-22734. Same shape claim, for the SenseNova-U1 family: catalog models on TWO engine ids
// (`sensenova_u1_8b` and its 8-step distill `sensenova_u1_8b_fast`), each shipping its own
// independently pinned tiered rehost, all routed on both lanes. SW-F408 retired the U1 8B base and
// Infographic V2 catalog ids; Infographic V3 and its distilled twin remain on the same engines.
const SENSENOVA_FAMILY = Object.freeze([
  "sensenova_u1_8b_infographic_v3",
  "sensenova_u1_8b_infographic_v3_fast",
]);

test("the sensenova family is measurable on every shipped tier of every routed lane", async () => {
  const family = SENSENOVA_FAMILY;
  const cells = (await shippedTieredCells()).filter((cell) => family.includes(cell.modelId));
  assert.equal(cells.length, family.length * 3 * 2, "each route x three shipped tiers x two routed lanes");
  const gaps = (await measurabilityGaps()).filter((gap) => family.includes(gap.modelId));
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// The JS table and the Rust adapters are two spellings of ONE binding. A drift between them sends a
// capture at the wrong artifact family — the infographic ids all ride a shared engine id, so a wrong
// env would silently load the base SenseNova rehost and re-label its peaks — and nothing downstream
// would notice, because the record would be well-formed. Bound here rather than trusted.
test("every sensenova family repository and lane matches the manifest and typed SGA capabilities", async () => {
  const models = await readManifestModels();
  const modelById = new Map(models.map((m) => [m.id, m]));
  const arms = await adapterArms();
  let checked = 0;
  for (const id of SENSENOVA_FAMILY) {
    const family = PROVIDER_FAMILIES[id];
    assert.ok(family, `${id} has no PROVIDER_FAMILIES row`);
    const model = modelById.get(id);
    assert.ok(model, `${id} exists in builtin.models.jsonc`);
    const downloadRepos = new Set((model.downloads ?? []).map((d) => d.repo));
    for (const backend of family.arms) {
      assert.ok(
        downloadRepos.has(family.repo),
        `${id}:${backend}: ${family.repo} is not in builtin.models.jsonc downloads`,
      );
      assert.ok(
        arms[backend].includes(family.provider ?? id),
        `${id}:${backend}: provider not registered in typed SGA capabilities`,
      );
      checked += 1;
    }
  }
  assert.equal(checked, SENSENOVA_FAMILY.length * 2, "six routes, two lanes each");
});

/**
 * sc-22734. The anchor composition is fixed per lane by the harness (`ANCHOR_STRATEGY`), and a plan
 * row may override it only where the provider CONTRACT refuses the lane default: SenseNova
 * classifies `StagedResidency` as `StructurallyNotApplicable` on both lanes, so
 * `contract.validate_selection` would reject the candle default rung before any weight is read.
 *
 * The override is therefore DERIVED, not curated: the manifest's own
 * `<lane>.memoryStrategyStructuralExemptions` is the architecture evidence, and the rule below
 * reads the whole plan against it — a row's effective rung must be the lane default UNLESS the
 * manifest exempts that default, in which case it must be `resident`. On the candle lane that is
 * exactly "resident if and only if `staged_residency` is exempted"; on MLX the default is already
 * resident, so an exemption moves nothing. No list of model ids and no count lives here: a newly
 * exempt model, or a withdrawn exemption, moves the requirement on its own.
 */
test("an anchor row plans the lane's default rung unless the manifest exempts it", async (t) => {
  const plan = await readPlan();
  const models = new Map((await readManifestModels()).map((model) => [model.id, model]));
  // sc-22736: retained concrete surface evidence. A provider whose contract does not IMPLEMENT the
  // lane default — Candle SCAIL-2 publishes `Resident` alone, `Missing` rather than structurally
  // inapplicable, so no manifest exemption is honest — is read off the checked-in engine
  // capability dump, which records every contract's `implementedRungs` per (tier, load shape) at
  // dump's recorded pin. Current readable source takes precedence below; the dump can answer when
  // that declaration depends on a concrete surface. Absence from either is not support evidence.
  const dumps = new Map();
  for (const backend of ["mlx", "candle"]) {
    const file = backend === "mlx" ? "macos-mlx.json" : "candle-cuda.json";
    const dump = JSON.parse(
      await readFile(path.join(ROOT, `config/engine-capabilities/sga/${file}`), "utf8"),
    );
    dumps.set(backend, dump.routes ?? {});
  }
  const dumpRefusesDefault = (backend, anchor, _tier, fallbackRung) => {
    const route = dumps.get(backend)?.[anchor.provider];
    if (!route?.memory) return null;
    if (fallbackRung === "staged_residency") {
      if (
        route.memory.staged_residency_availability === "selectable" ||
        route.memory.staged_residency_availability === "unconditionally_engaged"
      ) {
        return false;
      }
      // `sga.capabilities/2` reports `staged_residency_availability: "absent"` when staged
      // residency is not statically declared at the route-record level; per-tier / per-loadShape
      // contract support is resolved from the pinned inference source (`declaredRefusesDefault` /
      // `readCompatibilityDefaultSupport`) rather than assumed refused here.
      return null;
    }
    return null;
  };
  // sc-22736, pin 8a65db2a: the pinned declaration also covers providers with no dump surface.
  // `candle-gen-scail2` registers a memory strategy WITHOUT a weights-free surface
  // resolver, so `memory_contract_surfaces()` — and therefore capabilities.candle.json — never sees
  // it; no regeneration at any pin would change that. Its `build_contract` does declare the support
  // per rung, and the anchor loader closure already names that file as this (model, lane)'s
  // memory-strategy entry point, derived at the pin and `--check`ed. See
  // `readDeclaredStrategySupport`: an unreadable `strategies:` shape THROWS, and a provider that
  // declares nothing yields null, which is refused below.
  const closures = JSON.parse(await readFile(path.join(ROOT, "config/anchor-loader-closures.json"), "utf8"));
  const declaredRefusesDefault = async (backend, modelId, fallbackRung) => {
    const support = await readDeclaredStrategySupport(modelId, backend, closures);
    if (support === null) return null;
    try {
      return support(fallbackRung) !== "Implemented";
    } catch (error) {
      // A parsed condition depending on the concrete surface cannot answer statically.
      // Unreadable source and every other error still fail closed.
      if (!(error instanceof RuntimeDependentStrategySupport)) throw error;
      return null;
    }
  };
  let overridden = 0;
  let declaredEvidence = 0;
  for (const [key, anchor] of Object.entries(plan.anchors)) {
    const { modelId, tier, backend, regime } = anchorParts(key);
    // SW-F363: a regime row STATES its composition — that is what a regime is — and is held to it by
    // `validatePlan` (memory-calibration-harness.mjs) and to the contract by the worker's
    // inference_runtime.rs walk, so this inherit-or-be-forced rule is not asked of it.
    if (regime) continue;
    if (plan.anchors[`${key}:optimized`] && plannedAnchorStrategy(anchor, backend).rung === "resident") {
      // The base row is the resident half of an explicit endpoint pair.
      assert.deepEqual(plannedAnchorStrategy(anchor, backend), {
        rung: "resident", engagedRungs: ["resident"], parameters: {},
      });
      assert.ok(plan.anchors[`${key}:optimized`]);
      overridden += Number(Boolean(anchor.strategy));
      continue;
    }
    const model = models.get(modelId);
    // A plan row for a model the manifest does not ship cannot be judged against manifest evidence;
    // `validatePlan` already refuses an invented model id, so this only skips fixture rows.
    if (!model) continue;
    const exemptions = model[backend]?.memoryStrategyStructuralExemptions ?? {};
    const manifestExempt = Object.hasOwn(exemptions, "staged_residency");
    const fallbackForDump = ANCHOR_STRATEGY[backend].rung;
    const judged = !manifestExempt && fallbackForDump === "staged_residency";
    // A readable declaration at the pinned source is current contract evidence. Capability
    // dumps retain their measured source identity and can predate newly implemented rungs.
    // They remain a fallback when the source has no answer; unreadable declarations still throw.
    let contractRefusesDefault = false;
    if (judged) {
      contractRefusesDefault = await declaredRefusesDefault(backend, modelId, fallbackForDump);
      if (contractRefusesDefault !== null) declaredEvidence += 1;
      else contractRefusesDefault = dumpRefusesDefault(backend, anchor, tier, fallbackForDump);
    }
    // sc-24217: the FOURTH source, and only ever a justification for an override that is already
    // planned — never a demand for one. Candle Supra2-IMG registers a resident-only witness (not in
    // the dump) and builds its contract as gen-core's `compatibility_default` with no `strategies`
    // anywhere in the entry point, whose rung table is fixed by gen-core: Resident alone.
    if (anchor.strategy && judged && contractRefusesDefault === null) {
      const support = await readCompatibilityDefaultSupport(modelId, backend, closures);
      if (support !== null) contractRefusesDefault = support(fallbackForDump) !== "Implemented";
    }
    // Two different absences. A reachable checkout that declares nothing is REFUSED below. No
    // checkout at all is a property of the RUN, not of the override: the module-level guard above
    // already turns that into a hard failure on CI (where check.yml supplies the clone), so locally
    // it degrades to a diagnostic rather than a red that says nothing about this repository.
    if (anchor.strategy && judged && contractRefusesDefault === null && !sdxlRoutesAvailable) {
      t.diagnostic(
        `${key}: not judged — no pinned inference checkout ($INFERENCE_REPO) to read the engine's ` +
          "own strategy declaration from. On CI this run would already have failed.",
      );
      continue;
    }
    if (anchor.strategy && judged) {
      assert.notEqual(
        contractRefusesDefault,
        null,
        `${key}: overrides the lane default, but config/engine-capabilities/sga/${backend === "mlx" ? "macos-mlx" : "candle-cuda"}.json ` +
          `records no refusal for ${anchor.provider} at ${tier}/${anchor.loadShape} AND the engine's own ` +
          `memory-strategy entry point for ${modelId}:${backend} (config/anchor-loader-closures.json) declares ` +
          "no per-rung support that can be read at the pinned inference checkout. Set $INFERENCE_REPO to a " +
          "checkout of the pin (check.yml's parity-scaffold job does), or drop the override: an override with " +
          "no derived architecture evidence is refused, never assumed.",
      );
    }
    const exempt = manifestExempt || contractRefusesDefault === true;
    // The exemption is scoped to the overlays it names, and an anchor renders exactly one.
    if (manifestExempt) {
      assert.ok(
        (exemptions.staged_residency.overlays ?? []).includes(anchor.overlay),
        `${key}: the manifest exempts staged_residency only for overlays ` +
          `${JSON.stringify(exemptions.staged_residency.overlays)}, not ${JSON.stringify(anchor.overlay)}`,
      );
    }
    const fallback = ANCHOR_STRATEGY[backend];
    // SW-F363: the fourth source — an engine that stages every request records the staged
    // composition it actually renders (config/anchor-lane-default-strategy.json
    // `enginesThatAlwaysStage`, bound to the MLX descriptor flag by inference_runtime.rs).
    const alwaysStages = ENGINES_THAT_ALWAYS_STAGE[backend].has(anchor.provider);
    const expected = alwaysStages
      ? { rung: "staged_residency", engagedRungs: ["resident", "staged_residency"] }
      : exempt && fallback.rung === "staged_residency"
        ? { rung: "resident", engagedRungs: ["resident"] }
        : { rung: fallback.rung, engagedRungs: [...fallback.engagedRungs] };
    const effective = anchor.strategy ?? fallback;
    assert.equal(
      effective.rung,
      expected.rung,
      `${key}: manifest ${backend}.memoryStrategyStructuralExemptions ${manifestExempt ? "declares" : "does not declare"} ` +
        `staged_residency and the derived contract evidence ${contractRefusesDefault ? "records the contract refusing" : "does not record the contract refusing"} ` +
        `it, so the anchor must plan rung ${JSON.stringify(expected.rung)}`,
    );
    assert.deepEqual([...effective.engagedRungs], expected.engagedRungs, `${key}: engaged rung set`);
    if (anchor.strategy) overridden += 1;
  }
  assert.ok(overridden > 0, "the plan exercises the override at least once");
  // Historical rows still using the lane default are independently checked against the engine.
  if (sdxlRoutesAvailable) {
    assert.ok(
      declaredEvidence > 0,
      "no override rested on the engine's own strategy declaration; if every provider now carries a " +
        "dump surface, delete readDeclaredStrategySupport rather than leaving an unexercised source",
    );
  }
});

/**
 * sc-22738. The composition a row plans and the CONTROLS it carries are one claim, and the
 * campaign's first full MLX walk proved they were never checked together: `planAnchor` emits
 * `strategy.parameters: {}` for every row, while `crates/…/bin/mlx_ltx25.rs` demanded
 * `attentionChunkSize` unconditionally, so all three `ltx_2_5:*:mlx` cells refused before a weight
 * was read — the arm still spoke epic 18755's ladder sweep, which sc-22505 replaced with one anchor
 * at the lane default rung.
 *
 * The law, both directions, derived from the manifest rather than a list: the request the harness
 * builds must carry EXACTLY the parameters the model's own lane block declares for the rungs its
 * planned composition engages, and nothing for a rung it does not engage. `resident` and
 * `staged_residency` declare no controls, so today every row is `{}` — and a row that ever plans a
 * parameterized rung must ship those parameters or this reds. The engine enforces the same
 * symmetry (`attention_chunk_size requires chunk_attention=true`), which is why volunteering a
 * control is as wrong as omitting one.
 */
test("a planned anchor carries exactly the controls its engaged rungs declare", async () => {
  const plan = await readPlan();
  const models = new Map((await readManifestModels()).map((model) => [model.id, model]));
  // The wire spells the component lowercase; the manifest spells the engine's enum variant.
  const wire = (parameter, value) =>
    parameter === "transformerWindowComponent" ? String(value).toLowerCase() : value;
  let checked = 0;
  for (const key of Object.keys(plan.anchors)) {
    const { modelId, backend } = anchorParts(key);
    const model = models.get(modelId);
    if (!model) continue;
    const declared = model[backend]?.memoryStrategyCapabilities ?? {};
    const planned = planAnchor(plan, key);
    const expected = {};
    for (const rung of planned.strategy.engagedRungs) {
      for (const [parameter, value] of Object.entries(declared[rung]?.parameters ?? {})) {
        expected[parameter] = wire(parameter, value);
      }
    }
    // SW-F363: an `:optimized` regime row engages bounded rungs whose parameters the manifest may
    // not declare (no shipped lane binding names them yet). Where it does declare one the row must
    // carry exactly it; where it does not, the row's exact tuple is the contract's, checked against
    // the contract's published ranges by inference_runtime.rs (`validate_selection`) and by each
    // adapter arm's own plan test — never volunteered for a rung it does not engage (validatePlan).
    if (anchorParts(key).regime === "optimized") {
      for (const [parameter, value] of Object.entries(expected)) {
        assert.deepEqual(planned.strategy.parameters[parameter], value, `${key}: ${parameter}`);
      }
      checked += 1;
      continue;
    }
    assert.deepEqual(
      planned.strategy.parameters,
      expected,
      `${key}: plans rung ${planned.strategy.rung} engaging ${JSON.stringify(planned.strategy.engagedRungs)}, ` +
        `so the manifest's ${backend}.memoryStrategyCapabilities requires exactly ${JSON.stringify(expected)}`,
    );
    checked += 1;
  }
  assert.ok(checked > 0, "no plan row was judged against the manifest's declared controls");
});

// sc-22736. The third source read three ways: the shipped shape yields per-rung support, a file
// with no declaration yields null (which the rule above refuses), and a declaration this parser
// cannot read THROWS. That last case is the one that matters — the cheap failure mode for a
// source-text derivation is to silently stop matching and re-admit every override.
test("the engine's strategy declaration is parsed per rung, and an unreadable shape is refused", async () => {
  const shipped = `
        strategies: MemoryStrategy::ALL
            .into_iter()
            .map(|strategy| MemoryStrategyCapability {
                strategy,
                support: if strategy == MemoryStrategy::Resident {
                    MemoryStrategySupport::Implemented
                } else {
                    MemoryStrategySupport::Missing
                },
                parameters: MemoryParameterRanges::default(),
            })
            .collect(),
  `;
  const support = parseDeclaredStrategySupport(shipped, "fixture.rs");
  assert.equal(support("resident"), "Implemented");
  assert.equal(support("staged_residency"), "Missing");
  assert.equal(support("bounded_decode"), "Missing");
  assert.throws(() => parseDeclaredStrategySupport(
    shipped.replace("            })", "            }.with_support(runtime_flag()))"), "builder.rs"), /cannot\s+read/);
  // No declaration at all: null, never "implements everything".
  assert.equal(parseDeclaredStrategySupport("fn build_contract() {}", "fixture.rs"), null);
  // MUTATION: the same file after an upstream refactor this parser does not know. It must throw —
  // returning null here would make the override rule fall back to "no evidence" and, worse,
  // returning a default would admit it.
  assert.throws(
    () => parseDeclaredStrategySupport("    strategies: strategies(spec),\n", "fixture.rs"),
    /cannot\s+read/,
  );
  // And the live wiring: candle SCAIL-2's real declaration, when a pinned checkout is reachable.
  // SW-7443 (OPT-16): at the pinned inference revision (SW-F398), Candle SCAIL-2 unconditionally
  // implements staged residency as well as resident. (Bernini, the live "declares Missing" witness,
  // was retired in SW-F407; the fixtures above keep the Missing parse covered.)
  const closures = JSON.parse(await readFile(path.join(ROOT, "config/anchor-loader-closures.json"), "utf8"));
  const live = await readDeclaredStrategySupport("scail2_14b", "candle", closures);
  if (live === null) {
    assert.ok(!process.env.CI, "on CI the pinned inference checkout must supply the SCAIL-2 declaration");
  } else {
    assert.equal(live("resident"), "Implemented");
    assert.equal(live("staged_residency"), "Implemented");
  }
  // A model the closure does not declare has no entry point to read, so it yields null — including a
  // retired one.
  assert.equal(await readDeclaredStrategySupport("not_a_model", "candle", closures), null);
  assert.equal(await readDeclaredStrategySupport("bernini", "candle", closures), null);
});

// sc-22737. The inline `if strategy == … { } else { }` above is ONE of the shapes shipped at the
// pin, and the story's own crate does not use it: `candle-gen-bernini` hoists the declaration into a
// file-local `fn strategies()` whose `support:` is a `match strategy { … }` with `|`-alternatives.
// The parser refused that, so the override rule could not say which rungs Bernini implements and the
// whole suite died on the refusal. These pin the shapes that actually ship, and every one of them is
// read out of a fixture that mirrors the real crate — not the crate itself, so a re-slice upstream
// reds `the engine's own declaration parses for every provider the override rule can reach` below
// rather than silently rewriting what this test claims.
test("the strategy declaration parses through a file-local helper and a match arm", () => {
  // `candle-gen-bernini/src/memory_strategy.rs`, verbatim in shape: a helper call, a match, and a
  // multi-variant `|` arm. Bernini implements resident and bounded decode; staged residency is
  // Missing, which is exactly why its candle anchor rows plan `resident`.
  const bernini = `
fn strategies() -> Vec<MemoryStrategyCapability> {
    MemoryStrategy::ALL
        .into_iter()
        .map(|strategy| MemoryStrategyCapability {
            strategy,
            support: match strategy {
                MemoryStrategy::Resident | MemoryStrategy::BoundedDecode => {
                    MemoryStrategySupport::Implemented
                }
                MemoryStrategy::StagedResidency => MemoryStrategySupport::Missing,
                MemoryStrategy::BoundedAttention | MemoryStrategy::BoundedTransformerResidency => {
                    MemoryStrategySupport::Missing
                }
            },
            parameters: MemoryParameterRanges::default(),
        })
        .collect()
}

fn build_contract() -> MemoryContract {
    MemoryContract {
        strategies: strategies(),
    }
}
`;
  const support = parseDeclaredStrategySupport(bernini, "bernini.rs");
  assert.equal(support("resident"), "Implemented");
  assert.equal(support("staged_residency"), "Missing");
  assert.equal(support("bounded_decode"), "Implemented");
  assert.equal(support("bounded_attention"), "Missing");
  assert.equal(support("bounded_transformer_residency"), "Missing");

  // MUTATION: mangle the shape the parser was taught — the helper is no longer a `fn` in this file,
  // so the call resolves to nothing. It must refuse BY NAME rather than fall back to "no evidence".
  assert.throws(
    () => parseDeclaredStrategySupport(bernini.replace("fn strategies()", "fn strategies_v2()"), "bernini.rs"),
    /bernini\.rs .*cannot\s+read/s,
  );
  // MUTATION: the match itself replaced by an expression this parser has not been taught.
  assert.throws(
    () =>
      parseDeclaredStrategySupport(
        bernini.replace(/support: match strategy \{[\s\S]*?\n            \},/, "support: support_for(strategy),"),
        "bernini.rs",
      ),
    /bernini\.rs .*cannot\s+read/s,
  );

  // Prose is not code: `candle-gen-minimax-h3` carries paragraphs of `//` commentary between the
  // arms, mentioning the very variants and supports the parser is scanning for. A scanner that reads
  // comments reads the wrong arm — and would report rung 1 Implemented when it is deliberately
  // under-declared Missing.
  const commented = `
        strategies: MemoryStrategy::ALL
            .into_iter()
            .map(|strategy| MemoryStrategyCapability {
                strategy,
                support: match strategy {
                    MemoryStrategy::Resident => MemoryStrategySupport::Implemented,
                    // MemoryStrategy::StagedResidency => MemoryStrategySupport::Implemented, one day
                    // Rung 1 is implemented in code but stays Missing here: no behavior seam.
                    _ => MemoryStrategySupport::Missing,
                },
                parameters: MemoryParameterRanges::default(),
            })
            .collect(),
  `;
  const minimax = parseDeclaredStrategySupport(commented, "minimax.rs");
  assert.equal(minimax("resident"), "Implemented");
  assert.equal(minimax("staged_residency"), "Missing");

  // A struct-variant support carries a payload and still names its variant.
  const notApplicable = parseDeclaredStrategySupport(
    `
        strategies: MemoryStrategy::ALL.into_iter().map(|strategy| MemoryStrategyCapability {
                strategy,
                support: match strategy {
                    MemoryStrategy::BoundedAttention => {
                        MemoryStrategySupport::StructurallyNotApplicable { reason: reason() }
                    }
                    _ => MemoryStrategySupport::Implemented,
                },
                parameters: MemoryParameterRanges::default(),
            }).collect(),
  `,
    "na.rs",
  );
  assert.equal(notApplicable("bounded_attention"), "StructurallyNotApplicable");
  assert.equal(notApplicable("resident"), "Implemented");

  // A rung the source text does not DECIDE is refused rather than guessed. `mlx-gen-minimax-h3`
  // gates rung 4 on `streamable`, and `candle-gen-sdxl` gates staged residency on the surface; both
  // are runtime values. Picking either side would state a rung's support as a fact.
  const guarded = parseDeclaredStrategySupport(
    `
        strategies: MemoryStrategy::ALL.into_iter().map(|strategy| MemoryStrategyCapability {
                strategy,
                support: match strategy {
                    MemoryStrategy::BoundedTransformerResidency if streamable => {
                        MemoryStrategySupport::Implemented
                    }
                    MemoryStrategy::BoundedTransformerResidency => MemoryStrategySupport::Missing,
                    _ => MemoryStrategySupport::Implemented,
                },
                parameters: MemoryParameterRanges::default(),
            }).collect(),
  `,
    "guarded.rs",
  );
  assert.equal(guarded("resident"), "Implemented");
  assert.throws(() => guarded("bounded_transformer_residency"), error =>
    error instanceof RuntimeDependentStrategySupport && /runtime condition/.test(error.message));

  // The same for the if/else form with a compound condition (`candle-gen-sdxl`): the rungs the
  // condition decides statically still resolve, and only the gated one refuses.
  const surfaceGated = parseDeclaredStrategySupport(
    `
        strategies: MemoryStrategy::ALL.into_iter().map(|strategy| MemoryStrategyCapability {
                strategy,
                support: if strategy == MemoryStrategy::BoundedTransformerResidency
                    || (surface == SdxlSurface::Bespoke
                        && strategy == MemoryStrategy::StagedResidency)
                {
                    MemoryStrategySupport::Missing
                } else {
                    MemoryStrategySupport::Implemented
                },
                parameters: MemoryParameterRanges::default(),
            }).collect(),
  `,
    "sdxl.rs",
  );
  assert.equal(surfaceGated("bounded_transformer_residency"), "Missing");
  assert.equal(surfaceGated("resident"), "Implemented");
  assert.equal(surfaceGated("bounded_decode"), "Implemented");
  assert.throws(() => surfaceGated("staged_residency"), error =>
    error instanceof RuntimeDependentStrategySupport && /runtime condition|not about the strategy/.test(error.message));
  assert.throws(() => parseDeclaredStrategySupport(
    `strategies: MemoryStrategy::ALL.into_iter().map(|strategy| MemoryStrategyCapability {
      strategy, support: if surface === SdxlSurface::Bespoke {
        MemoryStrategySupport::Missing
      } else { MemoryStrategySupport::Implemented },
      parameters: MemoryParameterRanges::default(),
    }).collect(),`, "malformed.rs")("staged_residency"), error =>
    !(error instanceof RuntimeDependentStrategySupport) && /cannot\s+read/.test(error.message));
});

test("strategy declarations follow transparent helpers and immutable block-local support", () => {
  const modular = `
fn strategies_for(streamable: bool) -> Vec<MemoryStrategyCapability> {
    MemoryStrategy::ALL.into_iter().map(|strategy| {
        let mut parameters = MemoryParameterRanges::default();
        let support = match strategy {
            MemoryStrategy::BoundedTransformerResidency if !streamable => MemoryStrategySupport::Missing,
            _ => MemoryStrategySupport::Implemented,
        };
        match strategy {
            MemoryStrategy::BoundedTransformerResidency if streamable => {
                parameters.transformer_window_sizes = vec![1];
            }
            _ => {}
        }
        MemoryStrategyCapability { strategy, support, parameters }
    }).collect()
}
fn strategies() -> Vec<MemoryStrategyCapability> { strategies_for(false) }
fn contract() -> MemoryProviderContract { MemoryProviderContract { strategies: strategies() } }
`;
  const support = parseDeclaredStrategySupport(modular, "modular.rs");
  const unreadableError = error => !(error instanceof RuntimeDependentStrategySupport)
    && /cannot\s+read/.test(error.message);
  for (const rung of ["resident", "staged_residency", "bounded_decode", "bounded_attention"]) {
    assert.equal(support(rung), "Implemented");
  }
  assert.equal(support("bounded_transformer_residency"), "Missing");
  assert.equal(parseDeclaredStrategySupport(modular.replace("strategies_for(false)", "strategies_for(true)"), "enabled.rs")("bounded_transformer_residency"), "Implemented");
  const delegated = modular.replace("{ strategies_for(false) }", "{ delegated(false) }")
    + "\nfn delegated(enabled: bool) -> Vec<MemoryStrategyCapability> { strategies_for(enabled) }";
  assert.equal(parseDeclaredStrategySupport(delegated, "delegated.rs")("bounded_transformer_residency"), "Missing");
  // No local literal decides an external flag: keep the existing explicit ambiguity refusal.
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("strategies_for(false)", "strategies_for(runtime_flag())"), "runtime.rs")("bounded_transformer_residency"), /runtime condition/);
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("let mut parameters", "let streamable = runtime_flag();\n        let mut parameters"), "flag-shadow.rs")("bounded_transformer_residency"), /runtime condition/);
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("let support =", "let mut support ="), "mutable.rs"), /cannot\s+read/);
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("        match strategy {", "        support = MemoryStrategySupport::Missing;\n        match strategy {"), "assignment.rs"), /cannot\s+read/);
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("        MemoryStrategyCapability { strategy, support, parameters }", "        let support = MemoryStrategySupport::Missing;\n        MemoryStrategyCapability { strategy, support, parameters }"), "shadow.rs"), /cannot\s+read/);
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("fn strategies_for(", "fn renamed("), "missing.rs"), unreadableError);
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("strategies_for(false)", "strategies_for(false, true)"), "arity.rs"), unreadableError);
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("{ strategies_for(false) }", "{ strategies() }"), "cycle.rs"), unreadableError);
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("{ strategy, support, parameters }", "{ strategy, support, parameters"), "unbalanced.rs"), unreadableError);
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("strategy, support, parameters", "strategy, support: absent, parameters"), "unbound.rs"), /cannot\s+read/);
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("{ strategy, support, parameters }", "{ strategy, support, parameters };\n        runtime_capability()"), "tail.rs"), /cannot\s+read/);
  assert.throws(() => parseDeclaredStrategySupport(modular.replace("    MemoryStrategy::ALL.into_iter()", "    let advertised = MemoryStrategy::ALL;\n    runtime_strategies().into_iter()"), "wrong-input.rs"), /cannot\s+read/);
});

test("pinned Candle H3 modular declaration retains its own default support table", async (t) => {
  if (!process.env.INFERENCE_REPO) {
    assert.ok(!process.env.CI, "CI must provide the pinned inference checkout");
    t.diagnostic("no pinned inference checkout; actual declaration not read");
    return;
  }
  const closures = JSON.parse(await readFile(path.join(ROOT, "config/anchor-loader-closures.json"), "utf8"));
  const support = await readDeclaredStrategySupport("minimax_h3", "candle", closures);
  assert.ok(support, "the pinned H3 declaration must supply support evidence");
  assert.equal(support("resident"), "Implemented");
  assert.equal(support("staged_residency"), "Implemented");
  assert.equal(support("bounded_decode"), "Implemented");
  assert.equal(support("bounded_attention"), "Implemented");
  assert.throws(
    () => support("bounded_transformer_residency"),
    (error) =>
      error instanceof RuntimeDependentStrategySupport && /runtime condition/.test(error.message),
    "SW-7013 routes rung 4 through load_shape + runtime streamable_override rather than strategies_for(false)",
  );
});

test("declarative RouteMemoryContractSpec shapes parse per rung and fail closed on unknown syntax", () => {
  const spec = `
fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        staged_residency: RouteStagedResidencyMode::Unconditional,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: &[256],
            overlaps: &[64],
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        attention: RouteAttentionMemorySpec::StructurallyNotApplicable("streamed"),
        block_stack: RouteBlockStackMemorySpec::EagerOnly,
    }
}
`;
  const parsed = parseDeclaredStrategySupport(spec, "spec.rs");
  assert.equal(parsed("resident"), "Implemented");
  assert.equal(parsed("staged_residency"), "Implemented");
  assert.equal(parsed("bounded_decode"), "Implemented");
  assert.equal(parsed("bounded_attention"), "StructurallyNotApplicable");
  assert.equal(parsed("bounded_transformer_residency"), "Missing");

  assert.throws(
    () =>
      parseDeclaredStrategySupport(
        spec.replace("RouteBlockStackMemorySpec::EagerOnly", "RouteBlockStackMemorySpec::CustomFutureMode"),
        "bad-spec.rs",
      )("bounded_transformer_residency"),
    /cannot\s+read/,
  );
});

// The fixtures above are shapes; this is the pin. EVERY memory-strategy entry point the anchor
// loader closure names must parse at 8a65db2a — not just the handful the override rule happens to
// reach today, because which provider it reaches moves whenever a dump surface appears or a plan row
// changes, and a parse refusal is a hard failure at that moment rather than a diagnostic.
test("the engine's own declaration parses for every provider the override rule can reach", async (t) => {
  const closures = JSON.parse(await readFile(path.join(ROOT, "config/anchor-loader-closures.json"), "utf8"));
  if (!process.env.INFERENCE_REPO) {
    assert.ok(!process.env.CI, "on CI the pinned inference checkout must be reachable ($INFERENCE_REPO)");
    t.diagnostic("no pinned inference checkout ($INFERENCE_REPO); the per-provider parse was not run");
    return;
  }
  let read = 0;
  let declared = 0;
  for (const key of Object.keys(closures.models ?? {})) {
    const [modelId, backend] = key.split(":");
    // A refusal throws out of here with the offending path in its message, which is the whole point.
    const support = await readDeclaredStrategySupport(modelId, backend, closures);
    read += 1;
    if (support === null) continue;
    declared += 1;
    // Every rung must come back as a named support or as the DELIBERATE ambiguity refusal — never
    // as "this shape cannot be read", which is the failure mode that broke the suite. `candle-gen-
    // sdxl` and `mlx-gen-krea` genuinely gate a rung on a runtime value, and for those the dump is
    // the source that answers; what must not happen is the parser losing the shape entirely.
    for (const rung of ["resident", "staged_residency", "bounded_decode", "bounded_attention", "bounded_transformer_residency"]) {
      try {
        assert.match(support(rung), /^[A-Z]\w+$/, `${key}: ${rung} support`);
      } catch (error) {
        assert.ok(error instanceof RuntimeDependentStrategySupport, `${key}: ${rung} must be a recognized runtime condition`);
        assert.doesNotMatch(
          error.message,
          /cannot\s+read/s,
          `${key}: ${rung} is refused as an unreadable shape rather than answered or named ambiguous`,
        );
        assert.match(error.message, /runtime condition|not about the strategy/, `${key}: ${rung}`);
      }
    }
  }
  assert.ok(read > 50, `the closure names ${read} (model, lane) pairs; expected the full catalog`);
  assert.ok(declared > 0, "no closure entry point declares a strategies: field at all");
});

// Each Mage variant binds TWO artifact triples: its OWN tiered rehost (never a sibling's — the six
// checkpoints are architecturally identical, so a crossed root would be caught by nothing else) and
// the ONE shared components snapshot. This asserts the derivation produces exactly that.
// The component directory names this script probes must be the ones the adapters actually stage, or
// a cell reports `runnable` while the load cannot open its text encoder.
// sc-22736. Same shape claim, for the Wan 2.2 family and SCAIL-2 — the first families whose
// ARTIFACT is per (lane, TIER) rather than per lane. Each Wan route ships a `SceneWorks/…-mlx`
// rehost on macOS and a separate `SceneWorks/…-candle` rehost on Windows/Linux, and the candle
// rehosts carry `q4` and `q8` only: the candle dense leg is the upstream `Wan-AI/…-Diffusers`
// checkpoint, at the snapshot ROOT and at its own pinned revision. SCAIL-2 is the opposite shape —
// ONE repository, all three tiers, both lanes — which is why every one of its 24 sibling cells is
// still claimed on both lanes. The KEY SET is spelled out for the sc-22731 reason: a count alone
// would stay green if one route silently lost a lane while another gained one.
test("the wan 2.2 family and scail-2 are measurable on every shipped tier of every routed lane", async () => {
  const family = ["wan_2_2", "wan_2_2_t2v_14b", "wan_2_2_i2v_14b", "scail2_14b"];
  const cells = (await shippedTieredCells()).filter((cell) => family.includes(cell.modelId));
  const expected = family.flatMap((id) =>
    ["bf16", "q4", "q8"].flatMap((tier) => [`${id}:${tier}:candle`, `${id}:${tier}:mlx`]),
  );
  assert.deepEqual(cells.map((cell) => cell.key).sort(), expected.sort());
  const gaps = (await measurabilityGaps()).filter((gap) => family.includes(gap.modelId));
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// Wan Candle BF16 uses flat upstream snapshots. Every member has an exact manifest revision so an
// incomplete snapshot can be repaired from its own pinned source.
test("the wan candle dense leg binds pinned upstream snapshots flat", async () => {
  const models = await readManifestModels();
  for (const [id, repo, revision] of [
    ["wan_2_2", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "b8fff7315c768468a5333511427288870b2e9635"],
    ["wan_2_2_t2v_14b", "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "5be7df9619b54f4e2667b2755bc6a756675b5cd7"],
    ["wan_2_2_i2v_14b", "Wan-AI/Wan2.2-I2V-A14B-Diffusers", "596658fd9ca6b7b71d5057529bbf319ecbc61d74"],
  ]) {
    const provider = id === "wan_2_2" ? "wan2_2_ti2v_5b" : id.replace("wan_2_2", "wan2_2");
    const artifact = familyArtifact(PROVIDER_FAMILIES[provider], "candle", "bf16");
    assert.equal(artifact.repo, repo, `${id}: the candle dense leg is the upstream checkpoint`);
    assert.equal(artifact.layout, "flat", `${id}: the upstream checkpoint has no tier subtree`);
    const download = (models.find((model) => model.id === id)?.downloads ?? []).find(
      (entry) => entry.repo === repo,
    );
    assert.ok(download, `${id} ships ${repo}`);
    assert.equal(download.revision, revision, `${id}: the upstream snapshot is pinned`);
    const { targets, unfetchable } = anchorDownloadTargets(
      { key: `${id}:bf16:candle`, modelId: id, tier: "bf16", backend: "candle", provider },
      models, { platform: "windows" },
    );
    assert.deepEqual(unfetchable, []);
    assert.equal(targets.length, 1);
    assert.equal(targets[0].repo, repo);
    assert.equal(targets[0].revision, revision);
    assert.ok(hfDownloadArgvs(targets[0], "/hub").every(args => args.includes(revision)));
    // The packed siblings are the opposite: a pinned, tier-suffixed SceneWorks rehost — since
    // SW-7285 the GGML successor (`-candle-ggml`) of the superseded MLX-affine `-candle` re-host.
    for (const tier of ["q4", "q8"]) {
      const packed = familyArtifact(PROVIDER_FAMILIES[provider], "candle", tier);
      assert.match(packed.repo, /^SceneWorks\/.*-candle-ggml$/, `${id}:${tier}`);
      assert.equal(packed.layout, "tiered", `${id}:${tier}`);
    }
    // And the MLX lane opens its own rehost for every tier.
    for (const tier of ["bf16", "q4", "q8"]) {
      const mlx = familyArtifact(PROVIDER_FAMILIES[provider], "mlx", tier);
      assert.match(mlx.repo, /^SceneWorks\/.*-mlx$/, `${id}:${tier}:mlx`);
      assert.equal(mlx.layout, "tiered", `${id}:${tier}:mlx`);
    }
  }
});

// `ltx_2_3 claims q4 and q8 on candle, and bf16 only on mlx` derives the five-cell key set from the
// manifest and the worker's Candle tier resolver; this is the other half of the claim — every one
// of those five cells is planned, armed and closed over.
test("ltx_2_3 is measurable on every shipped tier of every routed lane", async () => {
  const cells = (await shippedTieredCells()).filter((cell) => cell.modelId === "ltx_2_3");
  assert.equal(cells.length, 5, "the five-cell set the sibling case derives");
  const gaps = (await measurabilityGaps()).filter((gap) => gap.modelId === "ltx_2_3");
  assert.equal(gaps.length, 0, gapReport(gaps));
});

// sc-22737, re-derived by sc-22738. `generate-memory-matrix.mjs` subtracts `minimax_h3` /
// `minimax_h3_ref` from the MATRIX universe (`OUT_OF_MATRIX_CATALOG_ENTRIES` — the MLX resolver is a
// prefix predicate the generator cannot enumerate). That is a fact about the generator's parser, and
// E1 admits exactly one exemption — an unrouted lane — so the burndown denominator no longer reads
// the matrix at all and the twelve cells are IN it (`the denominator's routed-lane oracle is the
// routing catalog, not the matrix`). This case is the second, independent reading: epic 22723 E2
// names `--list` as the oracle, so the family is asked there directly, with both lanes DERIVED from
// the worker's dispatch through the same `parseInternalCandleVideoRoutes` read the generator makes
// — it throws if the Candle `CandleVideoRoute::MiniMaxH3` arm
// (`video_jobs/mod.rs#resolve_candle_video_route`) or the shared `minimax_h3_engine_id` resolver
// both lanes consult is gone — the tier axis from the manifest, and every (member, tier, lane) must
// be planned and classify runnable / weights_missing.
test("the minimax-h3 family is measurable on every shipped tier of every routed lane, through --list", async () => {
  const family = ["minimax_h3", "minimax_h3_ref"];
  assert.deepEqual([...OUT_OF_CATALOG_VIDEO_MODELS].sort(), family);
  const routePolicy = JSON.parse(await readFile(path.join(ROOT, ROUTE_POLICY_PATH), "utf8"));
  const routedVideo = (routePolicy.video ?? [])
    .filter((entry) => family.includes(entry.id) && entry.videoMlxRouted && entry.candleVideoRouted)
    .map((entry) => entry.id)
    .sort();
  assert.deepEqual(routedVideo, family, "both entries are routed on both lanes in route-policy.json");
  // The cell count is DERIVED — members × shipped tiers (manifest) × routed lanes (routing catalog)
  // — never a literal: a member losing a tier or a lane must move the expectation with it, and the
  // denominator's answer for the family is then compared against exactly that product.
  const models = await readManifestModels();
  const catalogLanes = await routedCatalogLanes();
  const expected = [];
  for (const id of family) {
    const tiers = [...new Set(
      (models.find((model) => model.id === id)?.downloads ?? [])
        .filter((download) => !download.coRequisite && ["q4", "q8", "bf16"].includes(download.variant))
        .map((download) => download.variant),
    )].sort();
    assert.deepEqual(tiers, ["bf16", "q4", "q8"], `${id} ships three tiers`);
    const lanes = lanesOf(catalogLanes, id);
    assert.deepEqual(lanes, ["mlx", "candle"], `${id} is routed on both lanes`);
    for (const tier of tiers) for (const backend of lanes) expected.push(`${id}:${tier}:${backend}`);
  }
  expected.sort();
  assert.equal(
    (await shippedTieredCells()).filter((cell) => family.includes(cell.modelId)).length,
    expected.length,
    "the denominator claims every (member, shipped tier, routed lane) cell of the family",
  );
  const plan = await readPlan();
  const catalog = await loadMemoryCatalog();
  const cells = calibrationCatalogCells(catalog).filter(cell => family.includes(cell.modelId));
  assert.deepEqual(cells.map(cell => cell.key).sort(), expected);
  for (const cell of cells) {
    if (cell.modelId === "minimax_h3_ref") {
      assert.equal(cell.parentKey, cell.key.replace("minimax_h3_ref", "minimax_h3"));
      assert.ok(!Object.keys(plan.anchors).some(key => key === cell.key || key.startsWith(`${cell.key}:`)));
    }
    const source = cell.parentKey ?? cell.key;
    assert.ok(plan.anchors[source] || plan.anchors[`${source}:resident`]);
    assert.ok(plan.anchors[`${source}:optimized`]);
  }
  const gaps = (await measurabilityGaps()).filter(gap => family.includes(gap.modelId));
  assert.deepEqual(gaps, [], gapReport(gaps));
});

// sc-22737. The plan's fingerprints for the video families are the one claim a capture cannot
// re-derive on a host with no weights, so each row is bound here to the (route, tier, lane) shape
// its lane's engine mints — as sd3.5 is above — and the Rust adapters refuse a plan
// row naming anything else BEFORE the load (`ltx_calibration_fingerprint`,
// `minimax_calibration_fingerprint` in `mlx.rs`, and their candle twins):
//
// * LTX-2.3 — MLX `sc-20772-ltx-2-3-<tier>-mlx-memory-ladder-v2`, except that the engine's
//   CALIBRATED tier keeps the retained bare key `sc-20772-ltx-2-3-mlx-memory-ladder-v2`; Candle
//   `sc-20772-ltx-2-3-candle-<tier>-i2v-v1` under the distilled engine id.
// * MiniMax-H3 — MLX `minimax-h3-<tier>-mlx-staged-joint-av-eager-abi3-v1` with the same bare
//   exception (`minimax-h3-mlx-staged-joint-av-eager-abi3-v1`); Candle
//   `minimax-h3-<tier>-candle-staged-joint-av-v1`. Both entries load ONE `LoadSpec`
//   (`video_jobs/minimax_h3.rs` stages the base `transformer` even for a ref2va job; the engine
//   resolves `transformer_ref` per render), so the loaded contract publishes one identity per
//   (tier, lane) and the two entries' rows must carry the SAME key.
//
// WHICH tier keeps the bare key is the engines' `CALIBRATED_TIER`, bound byte-for-byte by the
// adapter's own tests; here it is held as a SHAPE — exactly one bare MLX member per family, every
// other member tokened with its own tier — and as the literal tier in the case below when an
// inference checkout is reachable.
const LTX_MLX_BARE_KEY = "sc-20772-ltx-2-3-mlx-memory-ladder-v2";
const MINIMAX_MLX_BARE_KEY = "minimax-h3-mlx-staged-joint-av-eager-abi3-v1";

async function videoFamilyBareTiers() {
  const plan = await readPlan();
  const shipped = await shippedTieredCells();
  const rows = (predicate) => Object.entries(plan.anchors).filter(([key, row]) => predicate(anchorParts(key), row));
  const keys = (entries) => entries.map(([key]) => key).sort();
  const bare = { ltx_2_3: [], minimax_h3: [] };

  const ltx = rows(({ modelId, regime }) => modelId === "ltx_2_3" && !regime);
  assert.deepEqual(keys(ltx), shipped.filter((cell) => cell.modelId === "ltx_2_3").map((cell) => cell.key).sort());
  for (const [key, row] of rows(({ modelId }) => modelId === "ltx_2_3")) {
    const { tier, backend, regime } = anchorParts(key);
    if (backend === "candle") {
      assert.equal(row.provider, "ltx_2_3_distilled", key);
      assert.equal(row.mode, "image_to_video", key);
      assert.equal(row.referenceCount, 1, key);
      assert.equal(row.calibrationFingerprint, `sc-20772-ltx-2-3-candle-${tier}-i2v-v1`, key);
    } else {
      assert.equal(row.provider, "ltx_2_3", key);
      if (row.calibrationFingerprint === LTX_MLX_BARE_KEY) {
        if (!regime) bare.ltx_2_3.push(tier);
      } else {
        assert.equal(row.calibrationFingerprint, `sc-20772-ltx-2-3-${tier}-mlx-memory-ladder-v2`, key);
      }
    }
  }
  assert.equal(bare.ltx_2_3.length, 1, "exactly one MLX LTX-2.3 tier keeps the engine's retained bare key");

  const minimax = rows(({ modelId, regime }) => modelId === "minimax_h3" && (!regime || regime === "resident"));
  assert.equal(minimax.length, 6, "one canonical model x three tiers x two lanes");
  for (const [key, row] of rows(({ modelId }) => ["minimax_h3", "minimax_h3_ref"].includes(modelId))) {
    const { modelId, tier, backend, regime } = anchorParts(key);
    assert.equal(row.provider, "minimax_h3", key);
    assert.equal(row.mode, modelId === "minimax_h3" ? "text_to_video" : "reference_to_video", key);
    if (backend === "candle") {
      assert.equal(row.calibrationFingerprint, `minimax-h3-${tier}-candle-staged-joint-av-v1`, key);
    } else if (row.calibrationFingerprint === MINIMAX_MLX_BARE_KEY) {
      if (modelId === "minimax_h3" && !regime) bare.minimax_h3.push(tier);
    } else {
      assert.equal(row.calibrationFingerprint, `minimax-h3-${tier}-mlx-staged-joint-av-eager-abi3-v1`, key);
    }
    // One loaded provider, one identity per (tier, lane): the reference entry's row carries the
    // base entry's key, never a partition-tokened one the contract cannot publish.
    assert.equal(modelId, "minimax_h3", `${key} is the canonical model`);
    assert.equal(plan.anchors[`minimax_h3_ref:${tier}:${backend}`], undefined, "reference mode uses canonical evidence");
  }
  assert.equal(bare.minimax_h3.length, 1, "exactly one MLX MiniMax-H3 tier keeps the engine's retained bare key");
  return bare;
}

test("every planned ltx_2_3 and minimax-h3 fingerprint is one its lane's engine can mint", async () => {
  await videoFamilyBareTiers();
});

// The literal half of the bare-key claim, read off the pinned engines when a checkout is reachable
// (CI always supplies one — see `skipWithoutRoutes`): the one bare MLX row per family is the tier
// the engine's `CALIBRATED_TIER` names, so a re-tiered engine reds the plan here as well as in
// the adapter's own tests.
// sc-22738 — THE DEFECT THIS TEST EXISTS FOR. The plan's three `qwen_image:*:candle` rows named
// `qwen-image-cuda-staged-tiled-decode-bounded-attention-device-format-blocks-v1` long after
// `candle-gen-qwen-image` had moved its `CALIBRATION_FINGERPRINT` to `-v2`, and nothing red: the
// suite bound candle identities either to a JS template literal or to the in-repo manifest, and the
// drift was left to be discovered by a real load on the CUDA box. Run 34356681566 discovered it
// exactly that way, after paying for the weights:
//
//   qwen_image q4/q8: plan/provider calibration mismatch: plan=…-v1, pinned provider=…-v2
//
// THE CLAIM, and why it is not "every candle row equals an engine const". Most candle identities are
// COMPOSED at runtime (`format!` inside a `production_calibration_fingerprint`), so no literal for
// them exists anywhere in the engine and demanding one would red 68 of the 105 shipped values. What
// the engine DOES publish as a literal is the versioned families, and those are exactly the ones a
// version bump can strand. So: for every distinct identity the pinned engine declares as a const,
// no candle plan row may name a SUPERSEDED sibling of it — same stem, different `vN`. That is
// weights-free, reads the pin rather than a mirror, and reds on the qwen `-v1` row.
test("no candle plan row names a superseded version of an identity the pinned engine publishes", { skip: skipWithoutRoutes }, async () => {
  const engineRoot = path.join(process.env.INFERENCE_REPO, "crates/media/candle-gen");
  const sources = [];
  const walk = async (directory) => {
    for (const entry of await readdir(directory, { withFileTypes: true })) {
      const child = path.join(directory, entry.name);
      if (entry.isDirectory()) {
        if (entry.name !== "target") await walk(child);
      } else if (entry.name.endsWith(".rs")) sources.push(child);
    }
  };
  await walk(engineRoot);
  assert.ok(sources.length > 0, `${engineRoot} supplies no candle-gen sources`);

  // Every `const … : &str = "<kebab identity ending in -vN>"` the candle engines declare, mapped
  // from its stem to the versions published for that stem.
  const published = new Map();
  for (const source of sources) {
    const text = await readFile(source, "utf8");
    const declaration = /const\s+\w+\s*:\s*&(?:'static\s+)?str\s*=\s*\s*"([a-z0-9]+(?:-[a-z0-9]+)*-v\d+)"/g;
    for (const match of text.matchAll(declaration)) {
      const identity = match[1];
      const stem = identity.slice(0, identity.lastIndexOf("-v"));
      if (!published.has(stem)) published.set(stem, new Map());
      published.get(stem).set(identity, path.relative(process.env.INFERENCE_REPO, source));
    }
  }
  assert.ok(published.size >= 5, `the const scan found only ${published.size} identity stems`);
  // The stem this story moved must be one of them, or the scan has stopped seeing the engine.
  assert.ok(
    published.has("qwen-image-cuda-staged-tiled-decode-bounded-attention-device-format-blocks"),
    "candle-gen-qwen-image no longer declares a parsable CALIBRATION_FINGERPRINT",
  );

  const plan = await readPlan();
  let checked = 0;
  for (const [key, entry] of Object.entries(plan.anchors)) {
    if (anchorParts(key).backend !== "candle") continue;
    const planned = entry.calibrationFingerprint;
    if (typeof planned !== "string" || !/-v\d+$/.test(planned)) continue;
    const stem = planned.slice(0, planned.lastIndexOf("-v"));
    const versions = published.get(stem);
    // A stem the engine publishes no literal for is a composed identity — not this test's business.
    if (!versions) continue;
    checked += 1;
    assert.ok(
      versions.has(planned),
      `${key}: the plan names ${planned}, but the pinned engine publishes `
      + `${[...versions.keys()].join(", ")} for this identity (${[...versions.values()][0]}). `
      + "A capture would load the weights and THEN refuse on the mismatch.",
    );
  }
  assert.ok(checked > 0, "no candle plan row is bound to a published engine identity at all");
});

// sc-22738. `mlx_wan_scail2.rs#probes_admission` decides whether the Wan 2.2 / SCAIL-2 capture asks
// the provider's admission gate anything, and its answer turns on ONE fact: neither engine can read
// any evidence identity SceneWorks mints, because both parse the run context's `evidence_revision`
// as a receipt they sealed themselves. `wan_2_2_i2v_14b:bf16:mlx` died on the FIRST probe after a
// 383-second load before the arm mirrored that.
//
// The Wan half of the arm asks the engine for its token (`gen_core_memory_wan::RECEIPT_VERSION` is
// `pub`); the SCAIL-2 half cannot, because `mlx-gen-scail2` compares its token as a bare literal
// inside `validate_context_revision_shape` and publishes no const for it. Both are bound to the
// pinned engine source HERE so a rename reds rather than silently widening the arm's skip — and the
// worker is checked to mint neither, which is what makes the skip production's own decision.
test("the pinned Wan/SCAIL-2 engines publish receipt tokens and the worker mints neither", { skip: skipWithoutRoutes }, async () => {
  const wan = await readFile(
    path.join(process.env.INFERENCE_REPO, "crates/contracts/gen-core-memory-wan/src/receipts.rs"),
    "utf8",
  );
  const wanToken = /pub const RECEIPT_VERSION: &str = "([a-z0-9-]+)";/.exec(wan)?.[1];
  assert.ok(wanToken, "gen-core-memory-wan still publishes RECEIPT_VERSION");

  const scail2 = await readFile(
    path.join(process.env.INFERENCE_REPO, "crates/media/mlx-gen/mlx-gen-scail2/src/memory_strategy.rs"),
    "utf8",
  );
  const shape = /fn validate_context_revision_shape\(([\s\S]*?)\n\}\n/.exec(scail2);
  assert.ok(shape, "mlx-gen-scail2 still gates the context on its own receipt shape");
  const scail2Token = /parts\[0\] != "([a-z0-9-]+)"/.exec(shape[1])?.[1];
  assert.ok(scail2Token, "the SCAIL-2 receipt token parsed empty");

  const minted = await execFileAsync("git", [
    "grep", "-l", "-F", "-e", wanToken, "-e", scail2Token, "--",
    "crates/sceneworks-worker/src", "crates/sceneworks-core/src",
  ], { cwd: ROOT }).then((result) => result.stdout.trim(), () => "");
  assert.equal(
    minted,
    "",
    "the worker now spells an engine receipt token; verify Wan/SCAIL-2 generic admission handling",
  );
});

test("the bare MLX LTX-2.3 and MiniMax-H3 plan rows are the engines' calibrated tiers", { skip: skipWithoutRoutes }, async () => {
  const bare = await videoFamilyBareTiers();
  for (const [family, crate] of [
    ["ltx_2_3", "crates/media/mlx-gen/mlx-gen-ltx/src/memory_strategy.rs"],
    ["minimax_h3", "crates/media/mlx-gen/mlx-gen-minimax-h3/src/memory_strategy.rs"],
  ]) {
    const source = await readFile(path.join(process.env.INFERENCE_REPO, crate), "utf8");
    const calibrated = /pub const CALIBRATED_TIER: &str = "([a-z0-9]+)";/.exec(source)?.[1];
    assert.ok(calibrated, `${crate} declares CALIBRATED_TIER`);
    assert.deepEqual(bare[family], [calibrated], `${family}: the bare MLX row is the engine's calibrated tier`);
  }
});

// Every Mage plan row's `calibrationFingerprint` must be the string the PRODUCTION contract emits
// for that cell, and every row's `loadShape` the shape the WORKER loads that cell under. Both are
// per (lane, tier) tables, bound here as the adapters bind them (`mage_calibration_fingerprint` in
// both `mlx.rs` and `candle.rs`, which refuse a plan row naming anything else BEFORE the load):
//
// * MLX: `mlx-gen-mage` `production_calibration_fingerprint` (inference PR 953) —
//   `mage-flow-<route>-<tier>-mlx-shared-ladder-v1`, 18 cells; the registry-conformance family
//   (`mage-flow-mlx-registry-behavior-v1-<route>-<tier>`) and the retired single string
//   (`mage-flow-mlx-shared-ladder-2026-08-03-v1`) are never production identities.
// * Candle: `candle-gen-mage` `production_calibration_fingerprint` —
//   `mage-flow-cuda-<provider>-<tier>-shared-ladder-v3`, 18 cells.
// * Shape: the worker's MLX stream evaluates Mage `Applied + Deferred` on every tier (typed rules,
//   BTR declared on all three tiers), while its Candle stream matches the generated BTR row's own
//   `tiers` (`["bf16"]`) — deferred on bf16, refused (eager) on q4/q8. The worker's
//   `memory_route_registry` Mage tests drive both evaluators over the real manifest entries and pin
//   these rows to them.
//
// The cell set is derived (family x shipped tiers x routed lanes), never a frozen count.
// The manifest's six MLX Mage contract blocks carry the ENGINE'S weights-free conformance identity
// per row, as every declared MLX family does (FLUX.1: `flux-one-static-registry-behavior-v2-dev`).
// `mlx-gen-mage` publishes that identity per (route, tier), so the rows are split per tier and no
// row may carry a production string, the retired single string, or a multi-tier `tiers` list.
// A Mage cell whose components row for THIS tier is not declared (or whose components repo has no
// rows at all) is `weights_missing` — planned and armed, merely not bindable on this host — and
// never a thrown error, which would abort the whole `--list` for every other cell (sc-22733 review).
// sc-22730. The plan's SD3.5 fingerprints are the one claim a capture cannot re-derive on a host
// with no weights, and they are duplicated across three artifacts: the plan, the engine (through
// inference PR 950) and — on the candle lane only — the shipped manifest's declared contract.
//
// The CANDLE half is a real cross-source binding, and it holds AT THE OLD PIN: the manifest already
// declares `sd35-<route>-candle-resident-staged-v1` for every tier of every member, so a plan row
// naming anything else would name an identity the shipped declaration never promises.
//
// The MLX half CANNOT be bound to a constant here: `mlx-gen-sd3` at the compiled pin publishes no
// production identity at all (that is exactly what inference PR 950 adds), so there is nothing for
// CI at the old pin to read. It is bound to the (route, TIER) shape the merged engine mints instead
// — `mlx-gen-sd3/src/memory_strategy.rs:269-288` at `d606395b5` keys the identity on the proven
// artifact tier, because the three tiers of one route are three different resident sets and one
// anchor cannot price all three. The byte-for-byte binding to the LOADED contract is enforced where
// it can be — inside the capture, by `run_sd3`, which refuses a provider whose published string
// differs from `sd3_calibration_fingerprint(arm, artifact.tier)`.
test("every planned sd3.5 fingerprint is one its lane's declaration can emit", async () => {
  const plan = await readPlan();
  const models = await readManifestModels();
  const slugs = { sd3_5_large: "large", sd3_5_large_turbo: "large-turbo", sd3_5_medium: "medium" };
  let seen = 0;
  for (const [key, entry] of Object.entries(plan.anchors)) {
    const { modelId, tier, backend, regime } = anchorParts(key);
    if (!(modelId in slugs)) continue;
    if (!regime) seen += 1;
    if (backend === "candle") {
      const model = models.find((candidate) => candidate.id === modelId);
      const declared = new Set(
        (model?.candle?.memoryStrategyContract?.implementations ?? []).map((impl) => impl.fingerprint),
      );
      assert.ok(
        declared.has(entry.calibrationFingerprint),
        `${key}: plan names ${entry.calibrationFingerprint}, manifest declares ${[...declared].join(", ")}`,
      );
    } else {
      assert.equal(entry.calibrationFingerprint, `sd3-5-${slugs[modelId]}-${tier}-mlx-shared-ladder-v1`, key);
    }
  }
  assert.equal(seen, 2 * 3 * 2, "every canonical SD3.5 cell is priced by the plan");
});

// sc-22732 review item 4: NOTHING cross-checked the plan's turnkey fingerprints against the shipped
// manifest, so the two could name different identities for the same cell with every test green. The
// sc-22730 case above is the precedent; this is the same claim for the five turnkey still members,
// and it is FAIL-CLOSED — there is no third outcome for a cell.
//
// The CANDLE half is a real cross-source binding: the plan's string must be one the model's own
// `candle.memoryStrategyContract` declares. A cell whose lane declares NOTHING is not silently
// skipped; it is an error UNLESS that backend block carries a `memoryDeclarationWithhold` whose
// reason NAMES this anchor key. `kolors:*:candle` is the one such cell: SC-20790 withholds the
// `staged_residency` declaration because no measured record prices the base staged cell yet, while
// the sc-22732 inference head does publish a per-(route, artifact tier) identity for it. Requiring
// the withhold to name the anchors is what keeps that pairing visible instead of prose.
//
// The MLX half cannot be bound to a manifest constant for every member: `mlx-gen-ideogram` has no
// memory strategy at the compiled pin (inference PR 954 adds it) and the lens blocks carry only the
// engine-derived region, whose fingerprints arrive with the next capability dump. It is bound to the
// (route, TIER) shape the merged engines mint — and WHERE the manifest does declare a fingerprint
// for a planned mlx cell (kolors), that string must agree too, so the half that CAN be bound is.
test("every planned turnkey-still fingerprint is one its lane's declaration can emit", async () => {
  const plan = await readPlan();
  const models = await readManifestModels();
  // (model id -> the shape its MLX identity takes). `kolors` q4 and `lens` q4 are the preserved
  // measured keys, so they are named rather than derived.
  const mlxIdentity = {
    kolors: (tier) => (tier === "q4" ? "kolors-mlx-chatglm3-sdxl-unet-ladder-v1" : `kolors-${tier}-mlx-shared-ladder-v1`),
    ideogram_4: (tier) => `ideogram-4-${tier}-mlx-shared-ladder-v1`,
    ideogram_4_turbo: (tier) => `ideogram-4-turbo-${tier}-mlx-shared-ladder-v1`,
  };
  const withheld = [];
  const seen = new Set();
  for (const [key, entry] of Object.entries(plan.anchors)) {
    const { modelId, tier, backend, regime } = anchorParts(key);
    if (!(modelId in mlxIdentity)) continue;
    seen.add(`${modelId}:${tier}:${backend}`);
    const model = models.find((candidate) => candidate.id === modelId);
    const declared = new Set(
      (model?.[backend]?.memoryStrategyContract?.implementations ?? [])
        .filter((impl) => impl.fingerprint && (impl.tiers ?? []).includes(tier))
        .map((impl) => impl.fingerprint),
    );
    if (backend === "mlx") {
      assert.equal(entry.calibrationFingerprint, mlxIdentity[modelId](tier), key);
      // Bound where it CAN be bound: a declared mlx fingerprint for a planned cell must agree.
      if (declared.size > 0) {
        assert.ok(
          declared.has(entry.calibrationFingerprint),
          `${key}: plan names ${entry.calibrationFingerprint}, manifest declares ${[...declared].join(", ")}`,
        );
      }
      continue;
    }
    if (declared.size > 0) {
      assert.ok(
        declared.has(entry.calibrationFingerprint),
        `${key}: plan names ${entry.calibrationFingerprint}, manifest declares ${[...declared].join(", ")}`,
      );
      continue;
    }
    // Fail-closed: an undeclared candle cell needs a cited withhold that NAMES this anchor's bare coordinate.
    const bareKey = `${modelId}:${tier}:${backend}`;
    const reason = model?.[backend]?.memoryDeclarationWithhold?.reason ?? "";
    assert.ok(
      reason.includes(bareKey),
      `${key}: the candle lane declares no fingerprint for this tier and no memoryDeclarationWithhold names the anchor`,
    );
    if (!regime) withheld.push(bareKey);
  }
  assert.equal(seen.size, 3 * 3 * 2, "every turnkey still cell is priced by the plan");
  // Stated as data: the withheld set is exactly the three Kolors candle cells, so a lane that
  // silently loses its declarations cannot hide behind a broadly-worded withhold.
  assert.deepEqual(withheld.sort(), ["kolors:bf16:candle", "kolors:q4:candle", "kolors:q8:candle"]);
});

// sc-22726 left this binding open and sc-22730 closes it: the artifact repository of every family
// is written down TWICE — as `PROVIDER_FAMILIES[*].repo` here and as a `pub const *_REPOSITORY` in
// the adapter's lib.rs, which is what both arms validate the operator's env against
// (`validate_artifact_identity`). Editing either alone yields a runner that stages a root the
// adapter then refuses by name, with every test in both languages still green.
test("PROVIDER_FAMILIES repos match builtin.models.jsonc downloads", async () => {
  const models = await readManifestModels();
  const manifestRepos = new Set(
    models.flatMap((model) => (model.downloads ?? []).map((download) => download.repo).filter(Boolean)),
  );
  assert.ok(manifestRepos.size > 0, "builtin.models.jsonc declares download repositories");
  for (const [provider, family] of Object.entries(PROVIDER_FAMILIES)) {
    if (family.ltx25) continue;
    const repos = new Set([
      family.repo,
      ...(family.arms ?? []).flatMap((arm) =>
        ["bf16", "q4", "q8"].map((tier) => familyArtifact(family, arm, tier).repo),
      ),
    ]);
    for (const repo of repos) {
      assert.ok(
        manifestRepos.has(repo),
        `${provider}: ${repo} is not declared in builtin.models.jsonc downloads`,
      );
    }
  }
});
const ADAPTER_BACKENDS = Object.freeze(["mlx", "candle"]);

let adapterArmsPromise;
/** `{mlx, candle}` -> the provider ids registered in typed `config/engine-capabilities/sga/*.json`. */
function adapterArms() {
  adapterArmsPromise ??= (async () =>
    Object.fromEntries(
      await Promise.all(
        ADAPTER_BACKENDS.map(async (backend) => [
          backend,
          adapterCapturableProviders(
            await readFile(path.join(ROOT, SGA_CAPABILITY_PATHS[backend]), "utf8"),
            SGA_CAPABILITY_PATHS[backend],
          ),
        ]),
      ),
    ))();
  return adapterArmsPromise;
}

test("every declared adapter arm is a provider registered in typed SGA capabilities", async () => {
  const arms = await adapterArms();
  for (const backend of ADAPTER_BACKENDS) {
    assert.ok(arms[backend].length > 0, `${backend}: typed SGA capabilities admit no provider at all`);
  }

  let checked = 0;
  for (const [key, family] of Object.entries(PROVIDER_FAMILIES)) {
    const provider = family.provider ?? key;
    assert.ok((family.arms ?? []).length > 0, `${key} declares no arm at all`);
    for (const backend of family.arms) {
      assert.ok(
        arms[backend].includes(provider),
        `${key}: PROVIDER_FAMILIES declares a ${backend} arm, but typed SGA capabilities for ${backend} ` +
          `register no ${provider} provider — classifyAnchor would call this cell runnable`,
      );
      checked += 1;
    }
  }
  assert.ok(checked > 0, "no family arm was checked; this test guards nothing");

  const plan = await readPlan();
  const unbacked = [];
  for (const [key, row] of Object.entries(plan.anchors)) {
    const { backend } = anchorParts(key);
    if (!arms[backend].includes(row.provider)) unbacked.push(`${key} -> ${backend}:${row.provider}`);
  }
  assert.deepEqual(
    unbacked,
    [],
    "every plan anchor names a provider registered in typed SGA capabilities",
  );
});

test("every SCENEWORKS_LTX_* root is bound by the LTX-2.3 rows on both lanes", async () => {
  const lanes = [
    ["mlx", "ltx_2_3"],
    ["candle", "ltx_2_3_distilled"],
  ];
  const required = {
    mlx: ["SCENEWORKS_LTX_ROOT", "SCENEWORKS_LTX_TEXT_ENCODER_ROOT"],
    candle: ["SCENEWORKS_LTX_ROOT", "SCENEWORKS_LTX_TEXT_ENCODER_ROOT"],
  };

  const models = [
    ...fakeModels(),
    {
      id: "ltx_2_3",
      downloads: [
        { repo: LTX_2_3_REPOSITORY, revision: REVISION, variant: "q4", files: ["q4/*"] },
      ],
    },
  ];
  const layout = [[LTX_2_3_REPOSITORY, REVISION, "q4"]];
  const stageSplitTier = async hub => {
    const root = snapshotPath(hub, LTX_2_3_REPOSITORY, REVISION, "q4");
    for (const file of PROVIDER_FAMILIES.ltx_2_3_distilled.requiredTierFiles) {
      await writeFile(path.join(root, file), file.endsWith(".safetensors") ? tinySafetensors() : "{}");
    }
  };

  const staged = await fakeHub([...layout, [LTX_2_3_REPOSITORY, REVISION, "gemma"]]);
  await stageSplitTier(staged);
  const snapshot = snapshotPath(staged, LTX_2_3_REPOSITORY, REVISION);
  for (const [backend, provider] of lanes) {
    const row = await classifyAnchor(`ltx_2_3:q4:${backend}`, { provider }, {
      models, backend, hubs: [staged], current: new Map(), captured: new Map(),
    });
    assert.equal(row.status, "runnable", `${backend}: ${row.reason}`);
    for (const name of required[backend]) {
      assert.ok(
        Object.hasOwn(row.env, name),
        `${backend}: LTX-2.3 requires ${name}, but the ltx_2_3 row binds ` +
          `only ${Object.keys(row.env).sort().join(", ")} — the booked capture dies on it`,
      );
    }
    assert.equal(
      row.env.SCENEWORKS_LTX_TEXT_ENCODER_ROOT,
      path.join(snapshot, "gemma"),
      `${backend}: the text-encoder root must be the gemma sibling of the SELECTED tier's own ` +
        "snapshot, which is what bundled_ltx_gemma_dir resolves and what both arms snapshot-validate",
    );
    assert.equal(row.env.SCENEWORKS_LTX_ROOT, path.join(snapshot, "q4"), backend);
    assert.equal(row.env.SCENEWORKS_ADAPTER_TEXT_ENCODER_ROOT, path.join(snapshot, "gemma"));
    assert.equal(row.env.SCENEWORKS_ADAPTER_COMPONENT_GEMMA, undefined,
      "the native LoadSpec binds Gemma as text_encoder, not an unknown component");
  }

  // And a host WITHOUT the sibling is `weights_missing` by name rather than runnable: the load
  // cannot open, so booking a capture there only reproduces the failure this case exists for.
  const holed = await fakeHub(layout);
  await stageSplitTier(holed);
  for (const [backend, provider] of lanes) {
    const row = await classifyAnchor(`ltx_2_3:q4:${backend}`, { provider }, {
      models, backend, hubs: [holed], current: new Map(), captured: new Map(),
    });
    assert.equal(row.status, "weights_missing", `${backend}: ${row.reason}`);
    assert.match(row.reason, /gemma\//, backend);
  }
});

test("LTX-2.3 Candle partial split tier requires transformer and connector before dispatch", async () => {
  const tier = "q8";
  const hub = await fakeHub([[LTX_2_3_REPOSITORY, REVISION, tier], [LTX_2_3_REPOSITORY, REVISION, "gemma"]]);
  const root = snapshotPath(hub, LTX_2_3_REPOSITORY, REVISION, tier);
  const missing = ["transformer.safetensors", "connector.safetensors"];
  for (const file of PROVIDER_FAMILIES.ltx_2_3_distilled.requiredTierFiles.filter(file => !missing.includes(file))) {
    await writeFile(path.join(root, file), file.endsWith(".safetensors") ? tinySafetensors() : "{}");
  }
  const context = { models: [{ id: "ltx_2_3", downloads: [{ repo: LTX_2_3_REPOSITORY, revision: REVISION, variant: tier, files: [`${tier}/*`] }] }], backend: "candle", hubs: [hub], current: new Map(), captured: new Map() };
  const key = `ltx_2_3:${tier}:candle`;
  const plan = { provider: "ltx_2_3_distilled" };
  const partial = await classifyAnchor(key, plan, context);
  assert.equal(partial.status, "weights_missing");
  for (const file of missing) assert.ok(partial.reason.includes(file));
  for (const file of missing) await writeFile(path.join(root, file), tinySafetensors());
  assert.equal((await classifyAnchor(key, plan, context)).status, "runnable");
});

// sc-22738 (feature-end round 1). The lane-default anchor composition has ONE spelling.
//
// `crates/sceneworks-worker/src/inference_runtime.rs` walks the same plan and asks each row's
// contract to `validate_selection` the rung it will be captured at. Its `lane_default_rung` used to
// respell `ANCHOR_STRATEGY` in Rust — mlx -> "resident", candle -> "staged_residency" — with nothing
// binding the two, so changing a default here left the Rust walk asserting the old rung and green.
// Both sides now read `config/anchor-lane-default-strategy.json`. This case holds that shape:
// `ANCHOR_STRATEGY` really is that file, and the Rust really reads it rather than a literal.
test("the lane default anchor composition is one declaration both lanes' walkers read", async () => {
  const declared = JSON.parse(
    await readFile(path.join(ROOT, ANCHOR_LANE_DEFAULT_STRATEGY_PATH), "utf8"),
  );
  assert.deepEqual(Object.keys(declared.lanes).sort(), ["candle", "mlx"]);
  for (const [backend, entry] of Object.entries(declared.lanes)) {
    assert.equal(ANCHOR_STRATEGY[backend].rung, entry.rung, backend);
    assert.deepEqual([...ANCHOR_STRATEGY[backend].engagedRungs], entry.engagedRungs, backend);
    assert.ok(entry.engagedRungs.includes(entry.rung), `${backend}: the default rung is engaged`);
  }

  const rust = await readFile(
    path.join(ROOT, "crates/sceneworks-worker/src/inference_runtime.rs"),
    "utf8",
  );
  assert.match(
    rust,
    /include_str!\(\s*"\.\.\/\.\.\/\.\.\/config\/anchor-lane-default-strategy\.json"\s*\)/,
    "inference_runtime.rs no longer reads the shared lane-default declaration",
  );
  // …and it does not carry a second spelling of the values. `"mlx" => "resident"` was the defect.
  const walk = /fn every_planned_lane_row_resolves_a_weights_free_contract_implementing_its_rung[\s\S]*?\n\}\n/.exec(rust);
  assert.ok(walk, "the planned-rung walk is still where the lane default is applied");
  assert.doesNotMatch(
    walk[0],
    /"(?:mlx|candle)"\s*=>\s*"(?:resident|staged_residency)"/,
    "the planned-rung walk respells a lane default instead of reading the shared declaration",
  );
});

// The catalog-wide burndown, and epic 22723's E1/E2 gate. PROMOTED to a hard assertion by sc-22738
// (it was `todo` while the families were brought in, so the gap set printed on every `npm run check`
// without failing it). It is a SHAPE claim and carries no count: `measurabilityGaps()` walks every
// `<modelId>:<tier>:<backend>` the routing catalog and the manifest between them claim, on BOTH
// lanes, and demands `--list` classify each one `runnable` or `weights_missing`. `weights_missing`
// is a host condition, never a gap (E5), so this needs no weights, no GPU and no inference
// checkout.
test("every shipped tiered model is measurable", async () => {
  const gaps = await measurabilityGaps();
  assert.equal(gaps.length, 0, gapReport(gaps));
  // sc-22738: a route the PINNED `mlx-gen-wan` loader does not seal a receipt for cannot be made
  // measurable by any change in this repository — the loaded provider publishes no memory-strategy
  // contract, so the capture arm refuses the cell after the load (fixed engine-side in
  // SceneWorks/inference#964; the cells come back the moment the pin carries it). `pinnedLoaderGaps`
  // re-derives that excuse from the same pinned loader `classifyAnchor` reads rather than listing
  // cells, so it empties itself at the pin bump — and it stays bounded to exactly that here.
  const sealed = await readWanMlxSealedProviders();
  for (const gap of await pinnedLoaderGaps()) {
    assert.equal(
      gap.reason,
      wanMlxSealGap(gap.provider, sealed),
      `${gap.key}: excused for something other than the pinned loader's own seal`,
    );
    assert.equal(gap.backend, "mlx", `${gap.key}: the loader seal is an MLX-lane fact`);
    assert.ok(!sealed.has(gap.provider), `${gap.key}: excused a cell whose loader DOES seal`);
  }
  // sc-24112: the second excuse, bounded the same way. A cell is excused ONLY when the pinned
  // runtime registers its provider on NEITHER lane — so there is no engine for a capture arm to
  // dispatch to, and no edit here can change that. The dumps are the oracle, so the excuse expires
  // with them: at the pin bump the provider appears, these cells rejoin the gap set, and the
  // burndown demands the adapter arm and the plan anchors the terminal measurement story owns.
  const pinnedMlx = await pinnedEngineIds("mlx");
  const pinnedCandle = await pinnedEngineIds("candle");
  for (const gap of await unpinnedProviderGaps()) {
    assert.ok(
      !pinnedMlx.has(gap.provider ?? gap.route) && !pinnedCandle.has(gap.provider ?? gap.route),
      `${gap.key}: excused a cell whose provider the pinned runtime DOES register`,
    );
    // …and it must be one of the two shapes an unregistered provider can produce: no plan anchor
    // (nothing declares the cell), or no adapter arm (an anchor exists but nothing dispatches it).
    // Anything else means the cell is unreachable for a DIFFERENT reason, which this excuse does
    // not cover and must not silence.
    assert.ok(
      ["no_plan_anchor", "no_adapter_arm"].includes(gap.status),
      `${gap.key}: excused with status ${gap.status}, which an unregistered provider cannot cause`,
    );
  }
});

// SW-F363, campaign run 43794810762: four `ingest_failed` rows quoted a bare `}`, because Node
// prints a thrown error's own properties after its stack as an object literal whose opening brace
// ends the last stack FRAME. The fixtures are REAL Node output — each shape is produced by throwing
// in a child `node -e` — so a change in how Node prints them reds here rather than in a campaign.
test("a failure reason names the error, not the object literal Node prints after it", () => {
  const nodeStderr = (code) => {
    const result = spawnSync(process.execPath, ["-e", code], { encoding: "utf8" });
    assert.notEqual(result.status, 0, code);
    return result.stderr;
  };
  // A real fs error, which carries errno/code/syscall/path properties.
  const fsError = nodeStderr(
    'require("node:fs").writeFileSync("/nonexistent-sw-f363-dir/x", "y")',
  );
  assert.match(fsError, /\{\n\s+errno:/, "the fixture really prints a property literal");
  assert.match(failureReason({ stderr: fsError }), /^Error: ENOENT: no such file or directory, open '\/nonexistent-sw-f363-dir\/x'/);
  // An ENOSPC-shaped error (the run's likely cause) with a nested cause, details object and array.
  const nested = nodeStderr(
    'const inner = Object.assign(new Error("inner"), { code: "X", details: { a: [1, 2] } });'
      + 'throw Object.assign(new Error("ENOSPC: no space left on device, write", { cause: inner }), { errno: -28, code: "ENOSPC", syscall: "write" })',
  );
  assert.match(nested, /\[cause\]: Error: inner/);
  assert.equal(failureReason({ stderr: nested }), "Error: ENOSPC: no space left on device, write");
  // A real strictEqual failure: frames follow the multi-line message, then the property literal.
  const assertion = nodeStderr('require("node:assert").strictEqual(1, 2)');
  assert.equal(
    failureReason({ stderr: assertion }),
    "AssertionError [ERR_ASSERTION]: Expected values to be strictly equal: 1 !== 2",
  );
  // No literal: unchanged; and a stderr that is only a literal still reports something.
  assert.deepEqual(withoutTrailingLiteral(["Error: x"]), ["Error: x"]);
  assert.equal(failureReason({ stderr: "{\n}" }), "}");
  // The step-log tail is bounded and keeps the end.
  const long = Array.from({ length: 100 }, (_, index) => `line ${index}`).join("\n");
  assert.equal(stderrTail({ stderr: long }, 3), "line 97\nline 98\nline 99");
  assert.equal(stderrTail({ message: "plain" }), "plain");
});

test("failure reasons name the thrown error, not the Node banner after it", () => {
  const stderr = [
    "file:///x/harness.mjs:376",
    "  throw new Error(`memory-strategy calibration: ${message}`);",
    "Error: memory-strategy calibration: imc-1.hardware.model must be a non-empty string",
    "    at fail (file:///x/harness.mjs:376:9)",
    "Node.js v24.15.0",
  ].join("\n");
  assert.equal(failureReason({ stderr, message: "node exited 1" }), "Error: memory-strategy calibration: imc-1.hardware.model must be a non-empty string");
  assert.equal(failureReason({ message: "plain" }), "plain");

  // sc-22738. The harness rejects a failed provider with the adapter's WHOLE stderr, terminal error
  // LAST, and adapters print informational lines on the way out. Reading from the front made every
  // Mage anchor in the 09-06 campaign report the sc-22414 coherence tally as its failure while the
  // real refusal never reached a summary row.
  const mage = [
    "file:///x/harness.mjs:1962",
    "        : reject(new Error(msg));",
    "Error: memory-mlx-adapter exited 1: GPU-view coherence retries during this render: mlx_gen=0 mlx_llm=0 (sc-22414)",
    "a synchronized Mage-Flow lifecycle phase reported a zero active peak",
    "    at ChildProcess.<anonymous> (file:///x/harness.mjs:1962:11)",
    "",
    "Node.js v24.15.0",
  ].join("\n");
  assert.equal(
    failureReason({ stderr: mage, message: "node exited 1" }),
    "a synchronized Mage-Flow lifecycle phase reported a zero active peak",
  );

  // sc-22738, the other half. `protocol::fail` now writes the failure line FIRST and flushes its
  // deferred notes after it, so reading from the end put the sc-22414 coherence tally back in
  // every summary row — by construction this time. A `note:` line is information, not an outcome.
  const deferred = [
    "file:///x/harness.mjs:1962",
    "Error: memory-mlx-adapter exited 1: memory-strategy provider adapter: LTX-2.3 admission rejected an exact-fit calibrated budget",
    "memory-strategy provider adapter: note: GPU-view coherence retries during this render: mlx_gen=0 mlx_llm=0 (sc-22414)",
    "    at ChildProcess.<anonymous> (file:///x/harness.mjs:1962:11)",
    "Node.js v24.15.0",
  ].join("\n");
  assert.equal(
    failureReason({ stderr: deferred, message: "node exited 1" }),
    "Error: memory-mlx-adapter exited 1: memory-strategy provider adapter: LTX-2.3 admission rejected an exact-fit calibrated budget",
  );
  // The same note without the adapter banner, and several of them, still skipped.
  assert.equal(
    failureReason({ stderr: ["the real refusal", "note: first tally", "note: second tally"].join("\n") }),
    "the real refusal",
  );
  // A real failure that merely CONTAINS the word is an outcome and must still be quoted.
  assert.equal(
    failureReason({ stderr: "adapter refused: take note: the ceiling was breached" }),
    "adapter refused: take note: the ceiling was breached",
  );
  // Notes alone leave the runner with nothing better to say than the note.
  assert.equal(failureReason({ stderr: "note: only a tally" }), "note: only a tally");

  // Bounded by LENGTH alone: a `;` or a `)` inside a real adapter message is content, not a cut.
  const delimited = "Error: adapter refused; the wired ceiling (87044670532 bytes) was already breached";
  assert.equal(failureReason({ stderr: delimited }), delimited);
  assert.equal(failureReason({ stderr: "x\n" + "y".repeat(400) }).length, FAILURE_REASON_LIMIT);

  // The runner's OWN refusals arrive with no child stderr and wrap across lines; they stay whole.
  assert.equal(
    failureReason({ message: "post-steps changed paths this run does not own:\n?? docs/generated/stray.json" }),
    "post-steps changed paths this run does not own: ?? docs/generated/stray.json",
  );
  assert.equal(failureReason({ stderr: "   \n" }), "unknown failure");
});

// A hermetic checkout: stub harness + derivation scripts standing in for the real ones, so the
// per-anchor sequence (capture → check → ingest → PACKAGED list → extract → stamp → matrix →
// commit) and its rollback can be exercised without weights, a GPU or an inference clone.
async function stubCheckout() {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-checkout-"));
  const git = (...args) => execFileAsync("git", args, { cwd: root });
  await mkdir(path.join(root, "scripts"), { recursive: true });
  await mkdir(path.join(root, "config"), { recursive: true });
  await mkdir(path.join(root, "docs/generated"), { recursive: true });
  await mkdir(path.join(root, path.dirname(PACKAGED_SOURCES_PATH)), { recursive: true });
  await writeFile(path.join(root, "scripts/memory-calibration-harness.mjs"), `
    import { writeFile, readFile } from "node:fs/promises";
    const [command, ...args] = process.argv.slice(2);
    const value = (flag) => args[args.indexOf(flag) + 1];
    if (command === "capture") {
      // sc-26246: the real harness's completion handshake, so a guarded stub capture exits the
      // way a real one does — after the guard's final sample, never racing it.
      const { mkdir } = await import("node:fs/promises");
      const { dirname } = await import("node:path");
      const { connectWatchdogCompletion } = await import(${JSON.stringify(pathToFileURL(path.join(ROOT, "scripts/lib/watchdog-completion.mjs")).href)});
      const completion = await connectWatchdogCompletion();
      const finish = async (code) => {
        await mkdir(dirname(value("--output")), { recursive: true });
        await completion.complete(dirname(value("--output")));
        process.exit(code);
      };
      if (process.env.STUB_CAPTURE_FAILS) { console.error("Error: stub capture refused"); await finish(1); }
      // sc-22738 review: the guard MEASURED a bound and wrote it down, and the post-stop reap then
      // wedged. The runner's backstop is what ends such a probe, minutes later, with the bound
      // already in the event log — so the stub writes exactly what the guard writes at the instant
      // it fires (its own \`monitor_signal_SIGTERM\` lands AFTER, when the runner kills the tree).
      if (process.env.STUB_CAPTURE_WATCHDOG_HARD_STOP) {
        const { appendFile } = await import("node:fs/promises");
        await appendFile(process.env.STUB_CAPTURE_WATCHDOG_HARD_STOP, [
          JSON.stringify({ event: "sample", physicalFootprintBytes: 94822600833 }),
          JSON.stringify({ event: "hard_stop", reason: "physical_footprint_at_or_above_94822600832:observed_94822600833" }),
          "",
        ].join("\\n"));
      }
      // sc-22738: the wedge. A probe that stops climbing and never finishes — the shape
      // \`scail2_14b:bf16:mlx\` held for 90 minutes at a flat 93.5 GB — so the only thing that can
      // end it is the guard's wall-clock budget.
      if (process.env.STUB_CAPTURE_HANGS) {
        // sc-22738 (run 34356681566): the process actually holding the GPU is not this one, it is
        // the ADAPTER this one spawns — and when the run was finally cancelled the runner had to
        // reap \`memory-candle-adapter\` as an orphan of its own. Stand one in, so a stop that only
        // reached the immediate child is visible as a surviving pid rather than as nothing.
        if (process.env.STUB_CAPTURE_ADAPTER_PID_FILE) {
          const { spawn } = await import("node:child_process");
          const adapter = spawn(process.execPath, ["-e", "setTimeout(() => {}, 600_000)"], { stdio: "ignore" });
          // Own pid first, adapter's second. The suite reaps BOTH if the bound under test is
          // broken, so a regression fails in seconds instead of holding the job open.
          await writeFile(process.env.STUB_CAPTURE_ADAPTER_PID_FILE, \`\${process.pid}\\n\${adapter.pid}\\n\`);
        }
        await new Promise((resolve) => { setTimeout(resolve, 600_000); });
      }
      // sc-22738: the adapter's exit-1 stderr AFTER protocol::fail was taught to defer its
      // informational notes -- outcome first, flush_deferred_notes after it. The last line on
      // stderr is therefore a note on every failed capture, by construction.
      if (process.env.STUB_CAPTURE_DEFERRED_NOTE) {
        console.error("memory-strategy provider adapter: LTX-2.3 admission rejected an exact-fit calibrated budget: ltx_2_3: incremental live demand 9 exceeds effective budget 7");
        console.error("memory-strategy provider adapter: note: GPU-view coherence retries during this render: mlx_gen=0 mlx_llm=0 (sc-22414)");
        await finish(1);
      }
      // sc-22738: the adapter's exit-1 stderr on a process-scoped Metal refusal, verbatim from the
      // flux2_dev:bf16:mlx run of 2026-09-06 (paths shortened).
      // sc-22738: the adapter's exit-1 stderr when the PINNED ENGINE's production loader refuses
      // the shipped artifact, verbatim from the wan_2_2_i2v_14b:q4:mlx run of 2026-09-06 (path
      // shortened), preceded by the informational line the arm always prints first.
      if (process.env.STUB_CAPTURE_ARTIFACT_UNSUPPORTED) {
        console.error("GPU-view coherence retries during this render: mlx_gen=0 mlx_llm=0 (sc-22414)");
        console.error("load real wan2_2_i2v_14b q4 provider: unsupported: /hub/q4/high_noise_model.safetensors packed head.head lacks scales");
        await finish(1);
      }
      if (process.env.STUB_CAPTURE_METAL_REFUSAL) {
        console.error('Error: memory-mlx-adapter exited 1: memory-strategy provider adapter: generate measured render: "[METAL] Command buffer execution failed: Ignored (for causing prior/excessive GPU errors) (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored). at /out/mlx-c-staged/mlx/c/transforms.cpp:73"');
        await finish(1);
      }
      // sc-22738: the two MLX arms that emit a provider sourceCapture (mlx.rs qwen_source_capture,
      // mlx_ltx25.rs prepare_source_capture) required_env the capture dir UNCONDITIONALLY, before
      // the load -- they do not wait to be asked for a receipt. Both stderr lines below are
      // verbatim from the 2026-09-06 campaign, in order: the informational sc-22414 tally the
      // adapter always prints, then the refusal that actually killed all three ltx_2_5 anchors.
      const captureDir = process.env.SCENEWORKS_MEMORY_CAPTURE_DIR ?? null;
      const sourcePathPrefix = process.env.SCENEWORKS_MEMORY_SOURCE_PATH_PREFIX ?? null;
      if (/^(ltx_2_5|qwen_image):/.test(value("--anchor") ?? "") && !captureDir) {
        console.error("GPU-view coherence retries during this render: mlx_gen=0 mlx_llm=0 (sc-22414)");
        console.error("memory-strategy provider adapter: required environment variable SCENEWORKS_MEMORY_CAPTURE_DIR is not set");
        await finish(1);
      }
      await writeFile(value("--output"), JSON.stringify({ records: [{ backend: "mlx", target: { modelId: "z_image_turbo", tier: "q4" }, env: process.env.SCENEWORKS_Z_IMAGE_ROOT ?? null, captureDir, sourcePathPrefix, rawLogDir: value("--raw-log-dir") ?? null }] }));
      await finish(0);
    } else if (command === "record-exceeded") {
      const events = (await readFile(value("--watchdog-events"), "utf8")).trim().split("\\n").map(JSON.parse);
      const stop = events.find((event) => event.event === "hard_stop");
      let observed;
      let ceiling;
      let reason;
      if (stop) {
        // The real harness refuses any hard stop that is not a footprint stop, because only a
        // footprint stop states a lower bound (sc-22738). The stub refuses the same way, so a run
        // that reaches this command with a WALL-CLOCK stop fails loudly here instead of inventing
        // a bound out of a budget.
        const footprint = /^physical_footprint_at_or_above_(\\d+):observed_(\\d+)$/.exec(stop.reason);
        if (!footprint) { console.error("Error: stub record-exceeded: " + stop.reason + " is not a physical-footprint stop"); process.exit(1); }
        [, ceiling, observed] = footprint;
        reason = stop.reason;
      } else {
        // The refusal arm: no hard stop, so the witnesses the runner must have handed over are the
        // adapter's stderr and the wired limit its probe read. Missing either is a stub failure,
        // which is how this stub proves the runner really passed them.
        const stderr = await readFile(value("--provider-stderr") ?? "/nonexistent", "utf8");
        const wired = Number(value("--wired-limit-bytes"));
        if (!stderr.includes("00000004") || !stderr.includes("kIOGPUCommandBufferCallbackErrorSubmissionsIgnored")) {
          console.error("Error: stub record-exceeded was given no refusal to read"); process.exit(1);
        }
        if (!Number.isSafeInteger(wired) || wired <= 0) { console.error("Error: stub record-exceeded got no --wired-limit-bytes"); process.exit(1); }
        observed = Math.max(...events.filter((event) => event.event === "sample").map((event) => event.physicalFootprintBytes));
        ceiling = observed;
        reason = "metal_submissions_ignored:observed_" + observed + ":wired_limit_" + wired;
      }
      await writeFile(value("--output"), JSON.stringify({
        records: [],
        exceededBounds: [{
          id: "exc-stub", backend: "mlx", artifact: JSON.parse(value("--artifact")),
          target: { modelId: "z_image_turbo", tier: "q4" },
          observedFootprintBytes: Number(observed), ceilingBytes: Number(ceiling), reason,
        }],
      }));
    } else if (command === "ingest") {
      await writeFile(value("--output"), await readFile(value("--input")));
    } else if (command !== "check") { process.exit(2); }
  `);
  // The stub extractor behaves like the real one on a new anchor id: it refuses until the store
  // carries the id, then writes the store with whatever key the store carried (the placeholder).
  await writeFile(path.join(root, "scripts/extract-memory-anchors.mjs"), `
    import { writeFile, readFile } from "node:fs/promises";
    const store = JSON.parse(await readFile("config/memory-anchors.json", "utf8"));
    const id = "z_image_turbo:mlx:q4:base:base:fp:imc-new";
    const seeded = (store.anchors ?? []).find((anchor) => anchor.id === id);
    if (!seeded) {
      console.error("Error: anchor " + id + " has no recorded loader-closure digest in config/memory-anchors.json. A newly extracted anchor must ...");
      process.exit(1);
    }
    await writeFile("config/memory-anchors.json", JSON.stringify({ anchors: [{ id, modelId: "z_image_turbo", backend: "mlx", source: { loaderClosureDigest: seeded.source.loaderClosureDigest } }] }, null, 2) + "\\n");
  `);
  await writeFile(path.join(root, "scripts/anchor-loader-closure.mjs"), `
    import { writeFile, readFile } from "node:fs/promises";
    if (process.env.STUB_FAIL_AT === "anchor-loader-closure.mjs") { console.error("Error: anchor-loader-closure.mjs stub failed"); process.exit(1); }
    const store = JSON.parse(await readFile("config/memory-anchors.json", "utf8"));
    for (const anchor of store.anchors) anchor.source.loaderClosureDigest = "a".repeat(64);
    await writeFile("config/memory-anchors.json", JSON.stringify(store, null, 2) + "\\n");
    if (process.env.STUB_STRAY) await writeFile("docs/generated/stray.json", "{}");
  `);
  // The stub adapter answers the one action the runner itself sends — `probe`, for the watchdog
  // ceilings (sc-22738) — with a 128 GiB host whose wired ceiling is the one this Mac resolves
  // (87,044,670,532 bytes, below the SC-18946 footprint), overridable per test; a candle-shaped
  // probe (no wired limit) is selectable too.
  await writeFile(path.join(root, "stub-adapter.mjs"), `
    let input = "";
    for await (const chunk of process.stdin) input += chunk;
    const request = JSON.parse(input);
    if (request.action !== "probe") { console.error("Error: stub adapter only probes"); process.exit(2); }
    if (process.env.STUB_PROBE_FAILS) { console.error("Error: stub probe refused"); process.exit(1); }
    // sc-22738: an adapter that wedges before it answers. This runs BEFORE the guard exists -- its
    // answer is what derives the guard's ceilings -- so only the runner's own bound can end it.
    // 20 s rather than the capture stub's 600: two orders of magnitude past the fractional-second
    // bound the suite drives, and short enough that a run with the bound REMOVED reds by resolving
    // instead of by holding the suite open.
    if (process.env.STUB_PROBE_HANGS) { await new Promise((resolve) => { setTimeout(resolve, 20_000); }); }
    const hardware = { memoryBytes: Number(process.env.STUB_PROBE_MEMORY_BYTES ?? 137438953472) };
    if (!process.env.STUB_PROBE_NO_WIRED_LIMIT) hardware.wiredLimitBytes = Number(process.env.STUB_PROBE_WIRED_LIMIT_BYTES ?? Math.min(87044670532, hardware.memoryBytes));
    process.stdout.write(JSON.stringify({ hardware }));
  `);
  await writeFile(path.join(root, "config/memory-anchors.json"), JSON.stringify({ anchors: [] }) + "\n");
  await writeFile(path.join(root, "docs/generated/memory-calibration-evidence.json"), JSON.stringify({ records: [] }) + "\n");
  await writeFile(path.join(root, ".gitignore"), "*.log\n");
  // sc-22738: the two Rust builder stages, in the shape `docker/rust.Dockerfile` really has — one
  // contiguous run of evidence `COPY` lines per stage, opened by the memory-calibration evidence
  // line. Every `include_str!` the ingest compiles in has to reach BOTH of them.
  await mkdir(path.join(root, "docker"), { recursive: true });
  await writeFile(path.join(root, DOCKERFILE_PATH), [
    "FROM rust:1-bookworm AS builder",
    "COPY config ./config",
    "# Generated calibration inputs embedded by sceneworks-core.",
    "COPY docs/generated/memory-calibration-evidence.json ./docs/generated/",
    "COPY docs/calibration/sc-18791/ltx25-mlx-evidence.seed.json ./docs/calibration/sc-18791/",
    "COPY docs/generated/qwen-candle-five-rung-sc-15817.json ./docs/generated/",
    "",
    "RUN cargo build --release",
    "",
    "FROM nvidia/cuda:12.9.1-devel-ubuntu22.04 AS candle-builder",
    "COPY config ./config",
    "# Generated calibration inputs embedded by sceneworks-core (see the ordinary builder above).",
    "COPY docs/generated/memory-calibration-evidence.json ./docs/generated/",
    "COPY docs/calibration/sc-18791/ltx25-mlx-evidence.seed.json ./docs/calibration/sc-18791/",
    "COPY docs/generated/qwen-candle-five-rung-sc-15817.json ./docs/generated/",
    "",
    "RUN cargo build --release",
    "",
  ].join("\n"));
  await writeFile(path.join(root, PACKAGED_SOURCES_PATH), [
    "const PACKAGED_MEMORY_ANCHOR_SOURCES: &[(&str, &str)] = &[",
    "    (",
    '        "docs/generated/memory-calibration-evidence.json",',
    '        include_str!("../../../docs/generated/memory-calibration-evidence.json"),',
    "    ),",
    "];",
    "",
  ].join("\n"));
  await git("init", "--quiet", "-b", "story");
  await git("-c", "user.email=t@t", "-c", "user.name=t", "add", ".");
  await git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "--quiet", "-m", "seed");
  const workDir = await mkdtemp(path.join(tmpdir(), "catalog-work-"));
  for (const sub of ["logs", "captures", "raw"]) await mkdir(path.join(workDir, sub));
  return { root, workDir, git };
}

function stubContext({ root, workDir }, overrides = {}) {
  return {
    root, workDir, inferencePin: REVISION, campaignDir: "docs/calibration/sc-stub",
    // These children are scripted JSON/telemetry fixtures, never model execution. Actual kernel
    // ownership is independently tested in apple-metal-execution-lock.test.mjs on private files.
    withMetalExecutionLease: async (_budget, work) => work(),
    campaignPrefix: "docs/calibration/sc-stub", state: { commits: [], halt: null },
    args: { adapter: JSON.stringify([process.execPath, "stub-adapter.mjs"]), inferenceRepo: root, commit: true, campaign: "sc-stub" },
    ...overrides,
  };
}

test("co-tenant bracket: only a Candle capture on one numbered card is bracketed", () => {
  const pci = { CUDA_DEVICE_ORDER: "PCI_BUS_ID" };
  assert.equal(coTenantGpu({ key: "minimax_h3_image:q4:candle" }, { ...pci, CUDA_VISIBLE_DEVICES: "1" }), "1");
  assert.equal(coTenantGpu({ key: "minimax_h3_image:q4:candle" }, { CUDA_VISIBLE_DEVICES: "1" }), null, "ordinal order unknown");
  assert.equal(coTenantGpu({ key: "minimax_h3_image:q4:candle" }, { ...pci, CUDA_VISIBLE_DEVICES: "GPU-abc" }), null);
  assert.equal(coTenantGpu({ key: "minimax_h3_image:q4:candle" }, pci), null);
  assert.equal(coTenantGpu({ key: "z_image_turbo:q4:mlx" }, { ...pci, CUDA_VISIBLE_DEVICES: "1" }), null);
});

test("co-tenant bracket: a resident model that holds still is fine; one that moves or wobbles is named", () => {
  const window = (...samples) => ({ samples, min: Math.min(...samples), max: Math.max(...samples) });
  // A desktop app holding 31 GB on the card, idle: the capture's peak above it is its own.
  assert.equal(coTenantShift(window(31_000, 31_010), window(31_020, 31_000)), null);
  assert.match(coTenantShift(window(31_000), window(31_000 + CO_TENANT_MAX_SHIFT_MIB + 1)), /baseline moved \+257 MiB/);
  assert.match(coTenantShift(window(31_000), window(20_000)), /baseline moved -11000 MiB/);
  assert.match(coTenantShift(window(1_000, 1_400), window(1_000)), /before window unstable/);
  // An app that exits and another that starts at the same footprint are still named.
  assert.match(coTenantShift({ ...window(31_000), compute: [24360] }, { ...window(31_000), compute: [9001] }), /pure-compute co-tenants changed \(24360 -> 9001\)/);
  assert.equal(coTenantShift({ ...window(31_000), compute: [24360] }, { ...window(31_000), compute: [24360] }), null);
});

test("co-tenant bracket: samples the card's memory.used through nvidia-smi and refuses an unreadable value", async () => {
  const calls = [];
  const pmon = "# gpu         pid   type     fb   ccpm    sm    mem\n    1      24360     C      -      -     -      -\n    1      11288   C+G      -      -     -      -\n    1          -     -      -      -     -      -\n";
  const runCommand = async (command, argv, options) => {
    calls.push([command, ...argv]); assert.equal(options.timeoutMs, 30_000, "a hung nvidia-smi cannot stall the walk");
    return { stdout: argv[0] === "pmon" ? pmon : "2130\n" };
  };
  const window = await sampleCardBaseline("1", { runCommand, sleep: async () => {} });
  assert.deepEqual(window, { samples: [2130, 2130, 2130, 2130, 2130], min: 2130, max: 2130, compute: [24360] });
  assert.deepEqual(calls[0], ["nvidia-smi", "-i", "1", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]);
  assert.deepEqual(calls.at(-1), ["nvidia-smi", "pmon", "-i", "1", "-c", "1", "-s", "um"]);
  await assert.rejects(sampleCardBaseline("1", { runCommand: async () => ({ stdout: "[N/A]" }), sleep: async () => {} }), /unreadable memory\.used/);
});

test("co-tenant bracket: the after window waits for the exited adapter's memory to leave the counter, up to a bound", async () => {
  const before = { samples: [2130], min: 2130, max: 2130 };
  const readings = [20_000, 8_000, 2_140];
  let now = 0;
  const after = await settledCardBaseline("1", before, {
    sample: async () => { const min = readings.shift(); return { samples: [min], min, max: min }; },
    clock: () => now, sleep: async (ms) => { now += ms; },
  });
  assert.equal(after.min, 2_140);
  now = 0;
  const stuck = await settledCardBaseline("1", before, {
    sample: async () => ({ samples: [9_000], min: 9_000, max: 9_000 }), clock: () => now, sleep: async (ms) => { now += ms; },
  });
  assert.equal(stuck.min, 9_000, "a co-tenant that stays up is reported, not waited on forever");
  assert.ok(now >= CO_TENANT_SETTLE_MS);
});

// SW-6138: the card the owner actually had open -- the installed desktop app holding an idle compute
// context (pmon `-`, no memory) beside a 96 GiB card that is otherwise free.
const IDLE_APP_CENSUS = Object.freeze({
  observedAt: "2026-11-28T09:00:00.000Z", gpu: "1", totalMiB: 97887, usedMiB: 480, freeMiB: 97407, utilizationPercent: 0,
  coTenants: [{ pid: 55100, type: "C", name: "C:\\Users\\Michael\\AppData\\Local\\Programs\\SceneWorks\\sceneworks-api.exe", usedMiB: null, sm: "-", mem: "-", active: false }],
  residentFb: new Map([[55100, 0]]),
});

async function bracketedCapture(windows, activity = [], admissionResults = []) {
  const checkout = await stubCheckout();
  const tierRoot = await mkdtemp(path.join(tmpdir(), "catalog-tier-"));
  await writeFile(path.join(tierRoot, "w.safetensors"), "weights");
  process.env.GIT_AUTHOR_NAME = process.env.GIT_COMMITTER_NAME = "t";
  process.env.GIT_AUTHOR_EMAIL = process.env.GIT_COMMITTER_EMAIL = "t@t";
  const row = { key: "z_image_turbo:q4:mlx", physical: false, tierRoot, env: { SCENEWORKS_Z_IMAGE_ROOT: tierRoot } };
  const sampled = [];
  let admissions = 0;
  const context = stubContext(checkout, {
    coTenantGpu: () => "1",
    // The settle wait has its own test; here each attempt's after window is one sample.
    settledCardBaseline: (gpu, _before, { sample, env }) => sample(gpu, { env }),
    monitorCoTenants: () => ({ stop: async () => activity.shift() ?? [] }),
    admitCard: async () => {
      admissions += 1;
      return admissionResults.shift() ?? { admitted: true, reasons: [], requiredMiB: 4096, census: IDLE_APP_CENSUS };
    },
    sampleCardBaseline: async () => { const min = windows[sampled.length]; sampled.push(min); return { samples: [min], min, max: min }; },
  });
  return { result: await measureAnchor(row, context), context, sampled, admissions };
}

// Codex P2 on #3538: a transient census failure (nvidia-smi timeout, unreadable output) used to throw
// through `admitCard`, out of `measureAnchor` and out of the walk, abandoning every remaining cell.
test("card admission: a census that throws is this cell's capture_failed, never an admission, and the walk goes on", async () => {
  const checkout = await stubCheckout();
  const tierRoot = await mkdtemp(path.join(tmpdir(), "catalog-tier-"));
  await writeFile(path.join(tierRoot, "w.safetensors"), "weights");
  const row = { key: "z_image_turbo:q4:mlx", physical: false, tierRoot, env: { SCENEWORKS_Z_IMAGE_ROOT: tierRoot } };
  let sampled = 0;
  const context = stubContext(checkout, {
    coTenantGpu: () => "1",
    admitCard: async () => { throw new Error("nvidia-smi --query-gpu timed out after 30s"); },
    sampleCardBaseline: async () => { sampled += 1; return { samples: [0], min: 0, max: 0 }; },
  });
  const failed = await measureAnchor(row, context);
  assert.equal(failed.status, "capture_failed");
  assert.match(failed.reason, /GPU 1 admission census failed, so the capture was not admitted: .*nvidia-smi --query-gpu timed out/);
  assert.equal(sampled, 0, "fail closed: nothing past admission ran");

  // The walk records the failing cell and carries on to the next anchor; the summary has both.
  const next = { key: "z_image_turbo:q8:mlx" };
  const summaries = [];
  const results = [];
  await walkAnchors([row, next], {
    results,
    measure: async (cell) => (cell === row ? measureAnchor(row, context) : { key: next.key, status: "captured", reason: null, seconds: 1 }),
    state: { commits: [], halt: null, stopRequested: false },
    writeSummary: async () => { summaries.push(structuredClone(results)); },
    say: () => {},
  });
  assert.deepEqual(results.map((result) => [result.key, result.status]), [
    [row.key, "capture_failed"],
    [next.key, "captured"],
  ]);
  assert.match(results[0].reason, /admission census failed/);
  assert.equal(summaries.at(-1).length, 2, "the summary written after the last cell holds both");
});

const PMON = (rows) => "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa     fb   ccpm    command\n"
  + "# Idx           #    C/G      %      %      %      %      %      %     MB     MB    name\n"
  + rows.map((row) => `    1  ${row}`).join("\n") + "\n";

test("co-tenant activity: pmon columns are read from its header, and an empty card has no rows", () => {
  const rows = parsePmon(PMON(["24360     C      0      0      -      -      -      -      -      -    sceneworks-api.", "11288   C+G     12      3      -      -      -      -      -      -    dwm.exe"]));
  assert.deepEqual(rows[0], { pid: 24360, type: "C", sm: "0", mem: "0", fb: "-", command: "sceneworks-api." });
  assert.equal(rows[1].sm, "12");
  assert.deepEqual(parsePmon(PMON(["    -     -      -      -      -      -      -      -      -      -    -"])), []);
  assert.equal(parsePmon("garbage"), null);
});

test("co-tenant activity: a resident model that sits idle is fine; activity, a newcomer or blind pmon refuses", () => {
  const resident = [24360];
  const at = (row) => coTenantActivity(parsePmon(PMON([row])), resident);
  assert.deepEqual(at("24360     C      0      0      -      -      -      -      -      -    sceneworks-api."), []);
  assert.deepEqual(at("31337     C     97     40      -      -      -      -      -      -    memory-candle-a"), [], "our own adapter is not a co-tenant");
  assert.deepEqual(at("11288   C+G     12      3      -      -      -      -      -      -    dwm.exe"), [], "desktop composition is not judged");
  assert.match(at("24360     C     35      8      -      -      -      -      -      -    sceneworks-api.")[0], /co-tenant 24360 .* was active during the capture \(sm 35%, mem 8%\)/);
  // SW-6138: pmon `-` is an idle context it took no sample of -- the open desktop app -- not blindness.
  assert.deepEqual(at("24360     C      -      -      -      -      -      -      -      -    sceneworks-api."), []);
  assert.match(at("9001     C      0      0      -      -      -      -      -      -    python.exe")[0], /compute process 9001 \(python\.exe\) appeared during the capture/);
  assert.match(coTenantActivity(null, resident)[0], /unreadable/);
});

test("co-tenant activity: the monitor polls for the whole capture and reports what it saw once stopped", async () => {
  let calls = 0;
  const runCommand = async (_command, argv) => {
    assert.equal(argv[0], "pmon");
    calls += 1;
    return { stdout: PMON([`24360     C      ${calls === 2 ? 50 : 0}      0      -      -      -      -      -      -    sceneworks-api.`]) };
  };
  const monitor = monitorCoTenants("1", [24360], { runCommand, pollMs: 1 });
  while (calls < 4) await new Promise((done) => setTimeout(done, 2));
  const reasons = await monitor.stop();
  assert.equal(reasons.length, 1, "a transient seen once is remembered after it ends");
  assert.match(reasons[0], /sm 50%/);
});

// ---------------------------------------------------------------------------------------------
// SW-6138: admission by FIT. Owner rule: "You don't need a completely pristine GPU, you just need
// it to fit."
// ---------------------------------------------------------------------------------------------

const census = (overrides = {}) => ({ ...IDLE_APP_CENSUS, ...overrides });
const GiB = 2 ** 30;

test("fit admission: an idle 0-MiB co-tenant (the open desktop app) admits a capture that fits", () => {
  const decision = coTenantAdmission(census(), { bytes: 40 * GiB, source: "packaged anchor envelope" });
  assert.deepEqual(decision.reasons, []);
  assert.equal(decision.admitted, true);
  assert.equal(decision.requiredMiB, 40 * 1024 + CO_TENANT_RESERVE_MIB);
  // `-` and 0 are both idle; only a number above zero is activity.
  assert.equal(coTenantIsActive({ sm: "-", mem: "-" }), false);
  assert.equal(coTenantIsActive({ sm: "0", mem: "0" }), false);
  assert.equal(coTenantIsActive({ sm: "7", mem: "0" }), true);
});

test("fit admission: an ACTIVE co-tenant refuses, naming it, however much memory is free", () => {
  const busy = census({ coTenants: [{ ...IDLE_APP_CENSUS.coTenants[0], sm: "35", mem: "8", active: true }] });
  const decision = coTenantAdmission(busy, { bytes: 1 * GiB, source: "x" });
  assert.equal(decision.admitted, false);
  assert.match(decision.reasons.join("; "), /co-tenant 55100 \(.*sceneworks-api\.exe\) is computing \(sm 35%, mem 8%\)/);
  const hot = coTenantAdmission(census({ utilizationPercent: 90 }), { bytes: 1 * GiB, source: "x" });
  assert.match(hot.reasons.join("; "), /card busy: utilization 90%/);
});

test("fit admission: a co-tenant whose memory leaves too little free refuses with the arithmetic", () => {
  // An idle app holding a 70 GiB model: idle, but the 40 GiB cell does not fit beside it.
  const holding = census({ usedMiB: 72_000, freeMiB: 25_887, coTenants: [{ ...IDLE_APP_CENSUS.coTenants[0], usedMiB: 71_500 }] });
  const decision = coTenantAdmission(holding, { bytes: 40 * GiB, source: "packaged flux2_klein_9b:bf16:candle anchor envelope" });
  assert.equal(decision.admitted, false);
  assert.match(decision.reasons[0], new RegExp(`does not fit: free 25887 MiB < required ${40 * 1024 + CO_TENANT_RESERVE_MIB} MiB \\(packaged flux2_klein_9b:bf16:candle anchor envelope \\+ ${CO_TENANT_RESERVE_MIB} MiB reserve\\)`));
  // The same co-tenant beside a cell that DOES fit is admitted: idle memory is just memory.
  assert.equal(coTenantAdmission(holding, { bytes: 10 * GiB, source: "x" }).admitted, true);
  // With no requirement estimate, fit cannot be computed, so only a near-empty card admits.
  assert.equal(coTenantAdmission(census(), { bytes: null, source: "none" }).admitted, true);
  assert.match(coTenantAdmission(holding, { bytes: null, source: "none" }).reasons[0], new RegExp(`no requirement estimate .* > ${CO_TENANT_UNKNOWN_REQUIREMENT_MAX_USED_MIB} MiB`));
});

test("fit admission: a cell's own measurement above the whole card does not block its re-measurement", () => {
  // A stale anchor envelope above the card cannot be met by waiting; it must not block its own
  // re-measurement on an idle card, and it is held to the no-estimate near-empty rule.
  const stale = { bytes: 200 * GiB, source: "packaged minimax_h3_image:q8:candle:resident anchor envelope", remeasure: true };
  const idle = coTenantAdmission(census(), stale);
  assert.equal(idle.admitted, true);
  assert.equal(idle.requiredMiB, null);
  const holding = census({ usedMiB: 72_000, freeMiB: 25_887, coTenants: [{ ...IDLE_APP_CENSUS.coTenants[0], usedMiB: 71_500 }] });
  const refused = coTenantAdmission(holding, stale);
  assert.equal(refused.admitted, false);
  assert.match(refused.reasons[0], /estimate .* exceeds the \d+ MiB card, so the card must be near empty/);
  // Any other figure above the card still refuses: a cell that can never fit is not attempted.
  assert.equal(coTenantAdmission(census(), { bytes: 200 * GiB, source: "manifest" }).admitted, false);
});

test("capture requirement: a resident_large cell is sized from its own resident anchor and re-measures", () => {
  const anchor = (regime, anchorRole, gib) => ({ modelId: "m", tier: "q8", backend: "candle", regime, anchorRole, overallAllocatorEnvelopeBytes: gib * GiB });
  const store = { anchors: [anchor(undefined, "interim", 70)], regimeAnchors: [anchor("resident", "resident", 40), anchor("optimized", "optimized", 4)] };
  const large = captureRequirement({ key: "m:q8:candle:resident_large" }, { store, models: [] });
  assert.equal(large.bytes, 40 * GiB);
  assert.equal(large.remeasure, true);
  const resident = captureRequirement({ key: "m:q8:candle:resident" }, { store, models: [] });
  assert.equal(resident.remeasure, true);
});

test("capture requirement uses the actual LTX-2.5 pipeline and endpoint", () => {
  const base = { modelId: "ltx_2_5", tier: "q8", backend: "candle", transformerVariant: "dev", decoder: "diffvae" };
  const anchor = (extra, gib) => ({ ...base, ...extra, overallAllocatorEnvelopeBytes: gib * GiB });
  const store = { anchors: [anchor({ anchorRole: "resident" }, 40), anchor({ decoder: "conv", anchorRole: "resident" }, 80)], regimeAnchors: [anchor({ regime: "optimized", anchorRole: "interim" }, 25), anchor({ regime: "optimized", anchorRole: "optimized", transformerVariant: "distilled" }, 5)] };
  const key = "ltx_2_5:q8:candle:dev:diffvae";
  assert.equal(captureRequirement({ key, strategy: { rung: "resident" } }, { store, models: [] }).bytes, 40 * GiB);
  assert.equal(captureRequirement({ key: `${key}:optimized` }, { store, models: [] }).bytes, null);
});

test("fit admission: the reserve is the Candle lane's dedicated-VRAM slack, read as GiB", async () => {
  const rust = await readFile(path.join(ROOT, "crates/sceneworks-core/src/memory_anchor.rs"), "utf8");
  const gb = Number(/pub const DEDICATED_VRAM_ALLOCATOR_SLACK_GB: f64 = ([0-9.]+);/.exec(rust)[1]);
  assert.equal(CO_TENANT_RESERVE_MIB, Math.ceil(gb * 1024));
});

test("fit admission: the requirement is the cell's own packaged envelope, then the manifest's figures", () => {
  const store = { anchors: [
    { modelId: "krea_2_turbo", tier: "bf16", backend: "candle", overallAllocatorEnvelopeBytes: 30 * GiB },
    { modelId: "krea_2_turbo", tier: "bf16", backend: "candle", overallAllocatorEnvelopeBytes: 34 * GiB },
    { modelId: "krea_2_turbo", tier: "bf16", backend: "mlx", overallAllocatorEnvelopeBytes: 90 * GiB },
  ] };
  const models = [{ id: "wan_2_2_t2v_14b", candle: { minMemoryGb: 24, vramGbByTier: { q4: 22.13 } } }, { id: "lonely", candle: { minMemoryGb: 12 } }];
  assert.deepEqual(captureRequirement({ key: "krea_2_turbo:bf16:candle" }, { store, models }), { bytes: 34 * GiB, source: "packaged krea_2_turbo:bf16:candle anchor envelope", remeasure: true });
  assert.deepEqual(captureRequirement({ key: "wan_2_2_t2v_14b:q4:candle" }, { store, models }), { bytes: 22_130_000_000, source: "manifest candle.vramGbByTier.q4" });
  assert.deepEqual(captureRequirement({ key: "lonely:q8:candle" }, { store, models }), { bytes: 12e9, source: "manifest candle.minMemoryGb" });
  assert.equal(captureRequirement({ key: "absent:q4:candle" }, { store, models }).bytes, null);
  const regimeStore = {
    anchors: [
      { modelId: "minimax_h3_image", tier: "q8", backend: "candle", overallAllocatorEnvelopeBytes: 70 * GiB },
    ],
    regimeAnchors: [
      { modelId: "minimax_h3_image", tier: "q8", backend: "candle", regime: "optimized", overallAllocatorEnvelopeBytes: 4 * GiB },
      { modelId: "minimax_h3_image", tier: "q8", backend: "candle", regime: "resident", overallAllocatorEnvelopeBytes: 96 * GiB },
    ],
  };
  assert.deepEqual(
    captureRequirement({ key: "minimax_h3_image:q8:candle:optimized" }, { store: regimeStore, models }),
    { bytes: 4 * GiB, source: "packaged minimax_h3_image:q8:candle:optimized anchor envelope", remeasure: true },
  );
  assert.deepEqual(
    captureRequirement({ key: "minimax_h3_image:q8:candle:resident" }, { store: regimeStore, models }),
    { bytes: 96 * GiB, source: "packaged minimax_h3_image:q8:candle:resident anchor envelope", remeasure: true },
  );
  assert.deepEqual(
    captureRequirement({ key: "minimax_h3_image:q8:candle" }, { store: regimeStore, models }),
    { bytes: 70 * GiB, source: "packaged minimax_h3_image:q8:candle anchor envelope", remeasure: true },
  );
});

test("fit admission: the census reads memory, activity and full names from nvidia-smi", async () => {
  const runCommand = async (_command, argv) => {
    if (argv[0] === "pmon") return { stdout: PMON(["55100     C      -      -      -      -      -      -      0      0    sceneworks-api.", "11288   C+G      -      -      -      -      -      -      -      -    dwm.exe"]) };
    if (argv.includes("--query-gpu=memory.total,memory.used,memory.free,utilization.gpu")) return { stdout: "97887, 480, 97407, 0\n" };
    if (argv.includes("--query-compute-apps=pid,process_name,used_memory")) return { stdout: "55100, C:\\Apps\\SceneWorks\\sceneworks-api.exe, [N/A]\n" };
    if (argv.includes("--query-compute-apps=pid,used_memory")) return { stdout: "55100, [N/A]\n" };
    throw new Error(`unexpected ${argv.join(" ")}`);
  };
  const observed = await cardCensus("1", { runCommand, clock: () => new Date("2026-11-28T09:00:00Z") });
  assert.equal(observed.freeMiB, 97407);
  assert.deepEqual(observed.coTenants, [{ pid: 55100, type: "C", name: "C:\\Apps\\SceneWorks\\sceneworks-api.exe", usedMiB: 0, sm: "-", mem: "-", active: false }]);
  assert.equal(observed.residentFb.get(55100), 0);
  assert.equal(mibReading("[N/A]"), null);
  assert.equal(mibReading("1024 MiB"), 1024);
  await assert.rejects(cardCensus("1", { runCommand: async () => ({ stdout: "[N/A]" }) }), /unreadable memory census/);
});

test("fit admission: a busy card is waited on, bounded, then admitted or refused by name", async () => {
  let now = 0;
  const said = [];
  const sequence = [census({ coTenants: [{ ...IDLE_APP_CENSUS.coTenants[0], sm: "60", mem: "9", active: true }] }), census()];
  const admitted = await admitCard("1", { bytes: GiB, source: "x" }, {
    census: async () => sequence.shift(), clock: () => now, sleep: async (ms) => { now += ms; }, say: (line) => said.push(line),
  });
  assert.equal(admitted.admitted, true);
  assert.match(said[0], /waiting for GPU 1 to admit the capture .*is computing/);
  now = 0;
  const refused = await admitCard("1", { bytes: 200 * GiB, source: "x" }, {
    census: async () => census(), clock: () => now, sleep: async (ms) => { now += ms; }, say: () => {},
  });
  assert.equal(refused.admitted, false, "a cell that can never fit is refused, not waited on forever");
  assert.ok(now >= CO_TENANT_ADMISSION_WAIT_MS);
});

test("fit admission: the census written on a record validates against the calibration schema", async () => {
  const record = coTenantCensusRecord({ census: IDLE_APP_CENSUS }, { bytes: 34 * GiB, source: "packaged anchor envelope" });
  assert.equal(record.coTenants[0].pid, 55100);
  assert.equal(record.reserveBytes, CO_TENANT_RESERVE_MIB * 2 ** 20);
  const schema = JSON.parse(await readFile(path.join(ROOT, "packages/schemas/memory-calibration.schema.json"), "utf8"));
  assert.ok(schema.$defs.record.properties.coTenantCensus, "the record admits the census");
  const def = schema.$defs.coTenantCensus;
  for (const key of def.required) assert.ok(Object.hasOwn(record, key), key);
  for (const key of Object.keys(record)) assert.ok(Object.hasOwn(def.properties, key), `${key} is declared`);
  const dir = await mkdtemp(path.join(tmpdir(), "catalog-census-"));
  const bundle = path.join(dir, "bundle.json");
  await writeFile(bundle, JSON.stringify({ records: [{ id: "a" }, { id: "b" }] }));
  await recordCoTenantCensus(bundle, record);
  const written = JSON.parse(await readFile(bundle, "utf8"));
  assert.deepEqual(written.records.map((entry) => entry.coTenantCensus.coTenants[0].pid), [55100, 55100]);
});

test("co-tenant activity: a resident co-tenant whose memory moves during the capture is flagged", () => {
  const resident = [55100];
  const at = (fb) => coTenantActivity(parsePmon(PMON([`55100     C      -      -      -      -      -      -  ${fb}      0    sceneworks-api.`])), resident, new Map([[55100, 0]]));
  assert.deepEqual(at("0"), []);
  assert.deepEqual(at(String(CO_TENANT_MAX_SHIFT_MIB)), []);
  assert.match(at("12000")[0], /co-tenant 55100 .* memory moved 0 -> 12000 MiB during the capture/);
});

test("co-tenant bracket: activity during the capture discards the attempt even when the windows match", async () => {
  const { result, context, sampled } = await bracketedCapture([31_000, 31_000, 31_000, 31_000], [["co-tenant 24360 (sceneworks-api.) was active during the capture (sm 35%, mem 8%)"], []]);
  assert.equal(result.status, "committed", result.reason);
  assert.equal(sampled.length, 4, "the active attempt was retried");
  assert.equal(context.state.commits.length, 1);
  assert.match(await readFile(result.log, "utf8"), /attempt 1: .*MOVED: co-tenant 24360 .*active during the capture[\s\S]*attempt 2: .* held/);
});

test("co-tenant bracket: a capture during which the co-tenant moved is discarded and retried, then committed", async () => {
  const { result, context, sampled, admissions } = await bracketedCapture([31_000, 40_000, 40_000, 40_010]);
  assert.equal(result.status, "committed", result.reason);
  assert.equal(sampled.length, 4, "two attempts, each bracketed before and after");
  assert.equal(admissions, 2, "retry must pass fresh card admission");
  assert.equal(context.state.commits.length, 1);
  assert.match(await readFile(result.log, "utf8"), /attempt 1: .*MOVED: baseline moved \+9000 MiB[\s\S]*attempt 2: .* held/);
});

test("co-tenant bracket: retry refuses before capture while the new admission is busy", async () => {
  const admitted = { admitted: true, reasons: [], requiredMiB: 4096, census: IDLE_APP_CENSUS };
  const refused = { ...admitted, admitted: false, reasons: ["co-tenant is computing"] };
  const { result, context, sampled, admissions } = await bracketedCapture([31_000, 40_000], [], [admitted, refused]);
  assert.equal(result.status, "capture_failed");
  assert.match(result.reason, /co-tenant is computing/);
  assert.equal(admissions, 2);
  assert.equal(sampled.length, 2, "only the original attempt ran");
  assert.equal(context.state.commits.length, 0);
});

test("co-tenant bracket: a card that moves in every attempt refuses the cell instead of committing a bad peak", async () => {
  const windows = [];
  for (let attempt = 0; attempt < CO_TENANT_ATTEMPTS; attempt += 1) windows.push(1_000, 9_000 + attempt);
  const { result, context, sampled } = await bracketedCapture(windows);
  assert.equal(result.status, "capture_failed");
  assert.match(result.reason, new RegExp(`co-tenant changed the card in all ${CO_TENANT_ATTEMPTS} attempts`));
  assert.equal(sampled.length, 2 * CO_TENANT_ATTEMPTS);
  assert.equal(context.state.commits.length, 0);
});

test("one anchor lands as one commit carrying the evidence, the packaged-source entry, and the regenerated files", async () => {
  const checkout = await stubCheckout();
  const tierRoot = await mkdtemp(path.join(tmpdir(), "catalog-tier-"));
  await writeFile(path.join(tierRoot, "w.safetensors"), "weights");
  process.env.GIT_AUTHOR_NAME = process.env.GIT_COMMITTER_NAME = "t";
  process.env.GIT_AUTHOR_EMAIL = process.env.GIT_COMMITTER_EMAIL = "t@t";
  const row = { key: "z_image_turbo:q4:mlx", physical: false, tierRoot, env: { SCENEWORKS_Z_IMAGE_ROOT: tierRoot } };
  const context = stubContext(checkout);
  const result = await measureAnchor(row, context);
  assert.equal(result.status, "committed", result.reason);
  assert.equal(context.state.commits.length, 1);
  const { stdout: status } = await checkout.git("status", "--porcelain");
  assert.equal(status, "", "the tree is clean again for the next capture");
  const { stdout: shown } = await checkout.git("show", "--stat", "--format=%s", "HEAD");
  assert.match(shown, /chore\(sc-stub\): measure z_image_turbo:q4:mlx memory anchor/);
  for (const file of ["docs/calibration/sc-stub/z-image-turbo-q4-mlx-evidence.json", PACKAGED_SOURCES_PATH, "config/memory-anchors.json"]) {
    assert.ok(shown.includes(file), `${file} is in the commit`);
  }
  const rust = await readFile(path.join(checkout.root, PACKAGED_SOURCES_PATH), "utf8");
  assert.ok(rust.includes('"docs/calibration/sc-stub/z-image-turbo-q4-mlx-evidence.json"'));
  const store = JSON.parse(await readFile(path.join(checkout.root, "config/memory-anchors.json"), "utf8"));
  assert.equal(store.anchors[0].source.loaderClosureDigest, "a".repeat(64), "the seeded placeholder was replaced by the stamp before the commit");
  assert.notEqual(store.anchors[0].source.loaderClosureDigest, SEED_DIGEST);
  const evidence = JSON.parse(await readFile(path.join(checkout.root, "docs/calibration/sc-stub/z-image-turbo-q4-mlx-evidence.json"), "utf8"));
  assert.equal(evidence.records[0].env, tierRoot, "the derived adapter environment reached the provider");
  assert.ok((await stat(result.log)).size > 0, "the per-anchor log was written");
});

// sc-22738: the gap this story closes on the ORDINARY commit path too. Every campaign commit added
// an `include_str!` and left `docker/rust.Dockerfile` alone, so each one landed a tree that reds
// `platform-review-contracts.test.mjs`; PR #2759 and the bernini q4 seed both had to add the two
// COPY lines by hand afterwards. The assertion below is that suite's own predicate, applied to the
// tree this run produced.
test("an anchor commit carries the new corpus's COPY line in both Docker builder stages", async () => {
  const checkout = await stubCheckout();
  const tierRoot = await mkdtemp(path.join(tmpdir(), "catalog-tier-"));
  await writeFile(path.join(tierRoot, "w.safetensors"), "weights");
  process.env.GIT_AUTHOR_NAME = process.env.GIT_COMMITTER_NAME = "t";
  process.env.GIT_AUTHOR_EMAIL = process.env.GIT_COMMITTER_EMAIL = "t@t";
  const row = { key: "z_image_turbo:q4:mlx", physical: false, tierRoot, env: { SCENEWORKS_Z_IMAGE_ROOT: tierRoot } };
  const context = stubContext(checkout);
  assert.equal((await measureAnchor(row, context)).status, "committed");
  const dockerfile = await readFile(path.join(checkout.root, DOCKERFILE_PATH), "utf8");
  const rust = await readFile(path.join(checkout.root, PACKAGED_SOURCES_PATH), "utf8");
  const embeds = [...rust.matchAll(/include_str!\("\.\.\/\.\.\/\.\.\/(docs\/(?:generated|calibration)\/[^"\n]+)"\)/g)]
    .map((match) => match[1]);
  assert.ok(embeds.includes("docs/calibration/sc-stub/z-image-turbo-q4-mlx-evidence.json"));
  for (const embed of embeds) {
    // A calibration campaign reaches the builders as its DIRECTORY (sc-22738); `docs/generated/`
    // stays per file. Either way the predicate is the same: present in both builder stages.
    const directory = embed.slice(0, embed.lastIndexOf("/") + 1);
    const copy = embed.startsWith("docs/calibration/")
      ? `COPY ${directory} ./${directory}`
      : `COPY ${embed} ./${directory}`;
    assert.equal(dockerfile.split(copy).length - 1, 2, `${embed} must reach both builder contexts`);
  }
  const { stdout: shown } = await checkout.git("show", "--stat", "--format=%s", "HEAD");
  assert.ok(shown.includes(DOCKERFILE_PATH), "the Dockerfile moves in the SAME commit as the embed");
  assert.equal((await checkout.git("status", "--porcelain")).stdout, "", "nothing is left behind for a by-hand repair");
});

test("a --no-commit run captures and checks, then stops with a clean tree so the next anchor can still be captured", async () => {
  const checkout = await stubCheckout();
  const row = { key: "z_image_turbo:q4:mlx", physical: false, env: {} };
  const context = stubContext(checkout, { args: { ...stubContext(checkout).args, commit: false } });
  const result = await measureAnchor(row, context);
  assert.equal(result.status, "captured", result.reason);
  assert.equal(context.state.commits.length, 0);
  assert.equal((await checkout.git("status", "--porcelain")).stdout, "", "nothing ingested, nothing derived: the tree is clean for the next anchor");
  assert.ok((await stat(path.join(checkout.workDir, "captures", "z-image-turbo-q4-mlx.json"))).size > 0, "the raw bundle is retained");
  await assert.rejects(stat(path.join(checkout.root, "docs/calibration/sc-stub")), "no evidence directory was created");
});

test("a failed derivation step rolls the tree back to HEAD and keeps the raw capture; a failed capture just logs", async () => {
  const checkout = await stubCheckout();
  const row = { key: "z_image_turbo:q4:mlx", physical: false, env: {} };
  process.env.STUB_FAIL_AT = "anchor-loader-closure.mjs";
  try {
    const context = stubContext(checkout);
    const result = await measureAnchor(row, context);
    assert.equal(result.status, "ingest_failed");
    assert.match(result.reason, /anchor-loader-closure.mjs stub failed/);
    assert.equal(context.state.commits.length, 0);
    assert.equal(context.state.halt, null);
    assert.equal((await checkout.git("status", "--porcelain")).stdout, "", "rollback left a clean tree");
    assert.ok((await stat(path.join(checkout.workDir, "captures", "z-image-turbo-q4-mlx.json"))).size > 0);
  } finally {
    delete process.env.STUB_FAIL_AT;
  }
  process.env.STUB_STRAY = "1";
  try {
    const context = stubContext(checkout);
    const result = await measureAnchor(row, context);
    assert.equal(result.status, "ingest_failed");
    assert.match(result.reason, /paths this run does not own/);
    assert.equal(context.state.commits.length, 0);
    // A write the script does not own cannot be undone blindly, so the run halts — but everything
    // the script DOES own was unstaged and restored to HEAD first, even after `git add` ran.
    assert.match(context.state.halt, /still dirty after rollback/);
    const { stdout: status } = await checkout.git("status", "--porcelain");
    assert.deepEqual(status.trim().split("\n"), ["?? docs/generated/stray.json"], "only the stray file the stub wrote remains");
  } finally {
    delete process.env.STUB_STRAY;
    await execFileAsync("rm", ["-f", path.join(checkout.root, "docs/generated/stray.json")]);
  }
  process.env.STUB_CAPTURE_FAILS = "1";
  try {
    const result = await measureAnchor(row, stubContext(checkout));
    assert.equal(result.status, "capture_failed");
    assert.equal(result.reason, "Error: stub capture refused");
    assert.equal((await checkout.git("status", "--porcelain")).stdout, "");
  } finally {
    delete process.env.STUB_CAPTURE_FAILS;
  }
  // sc-22738: end to end, through the real child process, with the adapter's deferred note LAST.
  // Dropping the informational skip in `failureReason` reds this on the note line.
  process.env.STUB_CAPTURE_DEFERRED_NOTE = "1";
  try {
    const result = await measureAnchor(row, stubContext(checkout));
    assert.equal(result.status, "capture_failed");
    assert.match(result.reason, /rejected an exact-fit calibrated budget/);
    assert.doesNotMatch(result.reason, /coherence retries/, "the deferred note is not the outcome");
    assert.equal((await checkout.git("status", "--porcelain")).stdout, "");
  } finally {
    delete process.env.STUB_CAPTURE_DEFERRED_NOTE;
  }
});

test("a source-capture anchor's gitignored .log receipt is copied beside the evidence and force-added; its rendered outputs are not", async () => {
  const checkout = await stubCheckout();
  const row = { key: "z_image_turbo:q4:mlx", sourceCapture: true, env: {} };
  const context = stubContext(checkout);
  // The harness would write the receipts under <rawLogDir>/<campaignDir>/; emulate that, with the
  // rendered selected/reference outputs the physical MLX arms write beside them (sc-22738: the
  // LTX-2.5 A/V pair is 165–176 MB EACH and GitHub refused the three commits that carried it).
  const rawLogDir = path.join(checkout.workDir, "raw", "z-image-turbo-q4-mlx");
  const receipts = path.join(rawLogDir, "docs/calibration/sc-stub");
  await mkdir(receipts, { recursive: true });
  const session = "ims-0123456789abcdef0123";
  const rendered = [
    `implan-0123456789abcdef0123-selected_av-512x768-f145-${"a".repeat(64)}.avbin`,
    `implan-0123456789abcdef0123-reference_av-512x768-f145-${"a".repeat(64)}.avbin`,
    `implan-0123456789abcdef0123-selected_rgb-1024x1024-${"b".repeat(64)}.rgb`,
    "render.png", "latents.npy", "audio.wav",
  ];
  await writeFile(path.join(receipts, `${session}.log`), "receipt");
  await writeFile(path.join(receipts, `${session}.request.json`), "{}");
  for (const name of rendered) await writeFile(path.join(receipts, name), "rendered bytes");
  const result = await measureAnchor(row, context);
  assert.equal(result.status, "committed", result.reason);
  // `--name-only`: `--stat` abbreviates long paths, and every name below is a long one.
  const { stdout: shown } = await checkout.git("show", "--name-only", "--format=%s", "HEAD");
  assert.ok(shown.includes(`docs/calibration/sc-stub/${session}.log`), "the *.log receipt is committed despite the ignore rule");
  assert.ok(shown.includes(`docs/calibration/sc-stub/${session}.request.json`), "and the request receipt beside it");
  const { stdout: tracked } = await checkout.git("ls-files", "docs/calibration/sc-stub");
  const committed = await readdir(path.join(checkout.root, "docs/calibration/sc-stub"));
  for (const name of rendered) {
    assert.ok(!shown.includes(name), `${name} is not in the commit`);
    assert.ok(!tracked.includes(name), `${name} is not tracked`);
    assert.ok(!committed.includes(name), `${name} never entered the evidence directory`);
  }
  assert.equal((await checkout.git("status", "--porcelain")).stdout, "");
  const log = await readFile(result.log, "utf8");
  for (const name of rendered) assert.ok(log.includes(`excluded rendered output ${name}`), `the anchor log names the excluded ${name}`);
});

// sc-22738: the ceiling behind the rule above, as a refusal in its own right — a runner that somehow
// reaches `git add` with a render in hand stops before the commit exists, not at the push.
test("the ingest refuses to stage any file over 50 MB, rolls back, and names the file", async () => {
  assert.equal(MAX_STAGED_FILE_BYTES, 50 * 1024 * 1024);
  assert.equal(receiptDisposition("ims-0123456789abcdef0123.log"), "receipt");
  assert.equal(receiptDisposition("ims-0123456789abcdef0123.request.json"), "receipt");
  for (const name of [
    `implan-0123456789abcdef0123-selected_av-512x768-f145-${"a".repeat(64)}.avbin`,
    `implan-0123456789abcdef0123-reference_rgb-1024x1024-${"b".repeat(64)}.rgb`,
    "session.log", "ims-0123456789abcdef0123.png", "ims-0123456789abcdef0123.log.bak",
  ]) assert.equal(receiptDisposition(name), "rendered_output", name);

  const checkout = await stubCheckout();
  const row = { key: "z_image_turbo:q4:mlx", sourceCapture: true, env: {} };
  const context = stubContext(checkout);
  const receipts = path.join(checkout.workDir, "raw", "z-image-turbo-q4-mlx", "docs/calibration/sc-stub");
  await mkdir(receipts, { recursive: true });
  // A receipt-shaped name carrying one byte over the ceiling (sparse, so the test costs no disk).
  const oversized = path.join(receipts, "ims-0123456789abcdef0123.log");
  const handle = await open(oversized, "w");
  await handle.truncate(MAX_STAGED_FILE_BYTES + 1);
  await handle.close();
  assert.equal((await stat(oversized)).size, MAX_STAGED_FILE_BYTES + 1);
  await assert.rejects(
    assertStageable(path.dirname(receipts), ["sc-stub"]),
    /refusing to stage 1 file\(s\) over the 52428800-byte \(50 MB\) staging ceiling[\s\S]*sc-stub\/ims-0123456789abcdef0123\.log \(52428801 bytes\)/,
  );
  await assertStageable(path.dirname(receipts), ["sc-stub"], MAX_STAGED_FILE_BYTES + 1);

  const result = await measureAnchor(row, context);
  assert.equal(result.status, "ingest_failed");
  assert.match(result.reason, /refusing to stage 1 file\(s\) over the 52428800-byte \(50 MB\) staging ceiling/);
  assert.equal(context.state.commits.length, 0, "no commit was made");
  assert.equal(context.state.halt, null);
  assert.equal((await checkout.git("status", "--porcelain")).stdout, "", "rollback left a clean tree");
  const { stdout: tracked } = await checkout.git("ls-files", "docs/calibration/sc-stub");
  assert.equal(tracked, "", "nothing under the campaign directory was staged");
});

// sc-22738. The defect this story fixes, driven end to end: `ltx_2_5:*:mlx` classified runnable,
// was scheduled, and died inside the adapter on
// `required environment variable SCENEWORKS_MEMORY_CAPTURE_DIR is not set` — for bf16 after 883
// seconds, because the harness re-hashes the LTX-2.5 snapshot before the adapter is ever spawned.
// The row flag is what the runner reads, so drive `measureAnchor` with it set and with it dropped:
// the second half is the mutation, and it reproduces the exact failure the campaign hit.
test("an ltx_2_5 mlx anchor's capture carries the capture-dir pair its arm requires", async () => {
  const checkout = await stubCheckout();
  const key = "ltx_2_5:q4:mlx";
  const slug = anchorSlug(key);
  const context = stubContext(checkout);
  const rawLogDir = path.join(checkout.workDir, "raw", slug);
  await mkdir(path.join(rawLogDir, "docs/calibration/sc-stub"), { recursive: true });
  const result = await measureAnchor(
    { key, sourceCapture: true, physical: false, ltx25SnapshotRoot: "/snapshot", env: {} },
    context,
  );
  assert.equal(result.status, "committed", result.reason);
  const evidence = JSON.parse(await readFile(
    path.join(checkout.root, `docs/calibration/sc-stub/${slug}-evidence.json`),
    "utf8",
  ));
  assert.equal(evidence.records[0].captureDir, rawLogDir, "the arm was handed its raw-log directory");
  assert.equal(evidence.records[0].sourcePathPrefix, "docs/calibration/sc-stub", "and the campaign prefix it writes under");
  assert.equal(evidence.records[0].rawLogDir, rawLogDir, "and the harness was told to expect the receipt there");

  // MUTATION: the pre-fix runner, which set the pair for the qwen_image family alone.
  const dropped = await measureAnchor(
    { key, sourceCapture: false, physical: false, ltx25SnapshotRoot: "/snapshot", env: {} },
    stubContext(await stubCheckout()),
  );
  assert.equal(dropped.status, "capture_failed");
  assert.match(dropped.reason, /required environment variable SCENEWORKS_MEMORY_CAPTURE_DIR is not set/);
});

test("seeding retries extraction only for the new-anchor refusal and never re-seeds an id twice", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-seed-"));
  await mkdir(path.join(root, "config"), { recursive: true });
  await writeFile(path.join(root, "config/memory-anchors.json"), JSON.stringify({ anchors: [] }));
  const calls = [];
  const exec = async () => {
    calls.push(1);
    if (calls.length === 1) throw Object.assign(new Error("x"), { stderr: "Error: anchor a:b has no recorded loader-closure digest in config/memory-anchors.json" });
  };
  await extractSeedingNewAnchors(exec, root, null);
  assert.equal(calls.length, 2);
  const store = JSON.parse(await readFile(path.join(root, "config/memory-anchors.json"), "utf8"));
  assert.deepEqual(store.anchors, [{ id: "a:b", source: { loaderClosureDigest: SEED_DIGEST } }]);
  const stuck = async () => { throw Object.assign(new Error("x"), { stderr: "Error: anchor a:b has no recorded loader-closure digest" }); };
  await assert.rejects(() => extractSeedingNewAnchors(stuck, root, null), (error) => /no recorded loader-closure digest/.test(error.stderr));
  assert.equal(JSON.parse(await readFile(path.join(root, "config/memory-anchors.json"), "utf8")).anchors.length, 1, "an id already seeded is not seeded again");
  const other = async () => { throw Object.assign(new Error("boom"), { stderr: "Error: boom" }); };
  await assert.rejects(() => extractSeedingNewAnchors(other, root, null), /boom/);
});

test("--model selects every tier of one model and refuses a model the plan does not declare", async () => {
  const args = parseArgs(["--backend", "mlx", "--list", "--model", "sdxl", "--model", "qwen_image"]);
  assert.deepEqual(args.models, ["sdxl", "qwen_image"]);
  const { rows } = await planRun({ ...args, anchors: null, campaign: "sc-catalog-test", hfCache: [] });
  assert.deepEqual([...new Set(rows.map((row) => row.modelId))].sort(), ["qwen_image", "sdxl"]);
  assert.deepEqual(
    [...new Set(rows.filter((row) => row.modelId === "sdxl").map((row) => row.tier))].sort(),
    ["bf16", "q4", "q8"],
    "all three sdxl tiers",
  );
  await assert.rejects(
    planRun({ ...args, models: ["not_a_model"], anchors: null, campaign: "sc-catalog-test", hfCache: [] }),
    /--model not_a_model matches no plan anchor/,
  );
});

// ---------------------------------------------------------------------------------------------
// sc-22738: the three MLX LTX-2.3 cells are driven by THIS runner, through production admission
// ---------------------------------------------------------------------------------------------

// The campaign found the old shape the expensive way: three anchors, three model-load-free
// failures, one per tier — `SC-18946 row is missing required _measurementSafety; refusing before
// model load`. The arm routed the harness's one action (`run`) to `LtxRunAdmission::Ordinary`,
// whose whole body was `refuse_unsafe_ltx_capture`: a demand for a block the anchor-plan schema
// (`additionalProperties: false`) cannot carry, followed by an unconditional `Err`. A guard with no
// success path is not a safety check; it is a hard-coded "never measure", and E4 requires the
// record to measure what ships. PR #2745 answered by classifying the cells `harness_unsupported`
// and delegating them to the safety canary; this supersedes that. The cells are ordinary anchors:
// the arm admits them through the production budget and the runner contains them with the same
// footprint hard stop it puts around every Darwin capture.
test("the MLX LTX-2.3 cells are ordinary anchors: admitted by the generic runner, classified runnable or weights_missing", async () => {
  const genericRunner = await readFile(path.join(ROOT, "crates/sceneworks-memory-adapter/src/generic_runner.rs"), "utf8");
  const harness = await readFile(path.join(ROOT, "scripts/memory-calibration-harness.mjs"), "utf8");
  // 1. The generic runner still sends exactly one provider action for a capture...
  assert.deepEqual(
    [...harness.matchAll(/action: "(\w+)",\n\s*planned/g)].map((match) => match[1]),
    ["run"],
    "the harness's capture action moved; the assertions below read the wrong dispatch arm",
  );
  // 2. ...and the generic runner carries no bespoke LTX refusal or _measurementSafety demand.
  assert.equal(genericRunner.includes(["fn", "refuse_unsafe_ltx_capture("].join(" ")), false);
  assert.doesNotMatch(genericRunner, /_measurementSafety/);
  assert.match(genericRunner, /run_registered_route/);
  // 3. Every planned MLX LTX-2.3 cell classifies as an ordinary anchor on this lane. There are
  //    exactly the manifest's three tiers, and none is delegated anywhere.
  const plan = await readPlan();
  const keys = Object.keys(plan.anchors).filter((key) => key.startsWith("ltx_2_3:") && key.endsWith(":mlx")).sort();
  assert.deepEqual(keys, ["ltx_2_3:bf16:mlx", "ltx_2_3:q4:mlx", "ltx_2_3:q8:mlx"]);
  const { rows } = await planRun({ backend: "mlx", anchors: null, campaign: "sc-catalog-test", hfCache: [], skipCurrent: false });
  const byKey = new Map(rows.map((row) => [row.key, row]));
  for (const key of keys) {
    const row = byKey.get(key);
    assert.ok(["runnable", "weights_missing"].includes(row.status), `${key}: ${row.status} (${row.reason})`);
    assert.ok(guardsCapture(key, "darwin"), `${key} runs under the footprint guard`);
  }
  // 4. The plan carries no composition override for them: the lane default (`resident`) is what
  //    the worker's selector ships for this cell on a host that fits it, and the adapter's own
  //    plan-driven test proves the pinned contract admits it.
  for (const key of keys) assert.equal(plan.anchors[key].strategy, undefined, `${key} plans the lane default composition`);
});

// ---------------------------------------------------------------------------------------------
// sc-22738: physical containment — every Darwin capture runs under the footprint hard stop
// ---------------------------------------------------------------------------------------------

test("the watchdog guard's footprint hard stop is the incident and host RAM, never the wired limit", () => {
  // This Mac's probe: 128 GiB, wired ceiling 87,044,670,532.
  const hardware = { memoryBytes: 137_438_953_472, wiredLimitBytes: 87_044_670_532 };
  const guard = watchdogGuard({ hardware, eventFile: "/tmp/events.jsonl", budgetMinutes: 60 });
  assert.equal(guard[0], path.join(ROOT, WATCHDOG));
  const flag = (name) => Number(guard[guard.indexOf(name) + 1]);
  // The wired limit caps Metal buffers; the guard samples the kernel `phys_footprint`, which counts
  // non-Metal pages too. As a hard stop it killed `flux2_dev:bf16` at 87,140,069,928 bytes and
  // 660 s — an anchor this same host had already rendered to completion unguarded (sc-22738,
  // measured 2026-09-06). It is advisory; the kill line is the incident less the reserve.
  assert.equal(flag("--max-footprint-bytes"), 94_822_600_832, "the incident less the reserve binds, not the 87,044,670,532 wired ceiling");
  assert.ok(flag("--max-footprint-bytes") > 87_140_069_928, "the measured flux2_dev:bf16 peak is below the kill line");
  assert.equal(flag("--host-memory-bytes"), 137_438_953_472);
  assert.equal(flag("--min-memory-free-bytes"), UNIFIED_RESERVE_BYTES, "the whole-host floor is the absolute 2 GiB reserve, not the non-wired remainder");
  assert.equal(guard[guard.indexOf("--event-file") + 1], "/tmp/events.jsonl");
  // sc-26246: the capture's exit must follow the guard's final sample, or an exit that lands between
  // its census and its footprint sample reads as `RootTelemetryLost` and discards a finished render.
  assert.ok(guard.includes("--require-completion-handshake"), "catalog captures complete through the guard");
  // The footprint ceiling is below the incident, and the two ceilings together leave room for
  // the host's own baseline: the guarded group can reach its ceiling without the whole-host floor
  // firing first (sc-22738 review: `memoryBytes − wiredLimitBytes` as the floor turned the
  // per-group ceiling into a cap on total host use).
  assert.ok(flag("--max-footprint-bytes") < LTX_Q4_F305_CRASH_FOOTPRINT_BYTES);
  assert.ok(flag("--min-memory-free-bytes") + flag("--max-footprint-bytes") <= hardware.memoryBytes - 32 * 1024 * 1024 * 1024, "≥ 32 GiB of baseline room");
  // The generic guard speaks no attestation or phase protocol — those belong to the frozen canary
  // profiles.
  for (const absent of ["--require-child-attestation", "--require-provider-phases", "--provider-phase-profile"]) {
    assert.equal(guard.includes(absent), false, absent);
  }
  // It DOES set a wall-time ceiling since sc-22738 (2026-09-07): `scail2_14b:bf16:mlx` sat flat at
  // 93.5 GB under this 94.82 GB kill line for 90 minutes with the host swapping, because nothing
  // ever passed the `--max-runtime-seconds` the guard has always supported. Minutes in, seconds out.
  assert.equal(flag("--max-runtime-seconds"), 3_600);
  assert.equal(Number(watchdogGuard({ hardware, eventFile: "x", budgetMinutes: 150 })[guard.indexOf("--max-runtime-seconds") + 1]), 9_000);
  assert.equal(Number(watchdogGuard({ hardware, eventFile: "x", budgetMinutes: 0.05 })[guard.indexOf("--max-runtime-seconds") + 1]), 3);
  // REQUIRED, not defaulted: an omitted budget is refused rather than quietly spawning the
  // unbounded probe this story exists to make impossible.
  assert.throws(() => watchdogGuard({ hardware, eventFile: "x" }), /positive budgetMinutes/);
  for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, "60"]) {
    assert.throws(() => watchdogGuard({ hardware, eventFile: "x", budgetMinutes: bad }), /positive budgetMinutes/, String(bad));
  }
  // The ceiling is the SMALLER of the incident less the reserve and host RAM less the reserve, so
  // no host policy can raise the kill line to or above the incident — and the wired limit is inert
  // in the derivation: below it, above it, or absent, the ceiling on this host is the same.
  const incidentBound = LTX_Q4_F305_CRASH_FOOTPRINT_BYTES - UNIFIED_RESERVE_BYTES;
  assert.equal(incidentBound, 94_822_600_832);
  for (const wiredLimitBytes of [87_044_670_532, 103_079_215_104, 137_438_953_472, undefined]) {
    assert.deepEqual(watchdogCeilings({ memoryBytes: 137_438_953_472, wiredLimitBytes }), { maxFootprintBytes: incidentBound, minMemoryFreeBytes: UNIFIED_RESERVE_BYTES }, `wired limit ${wiredLimitBytes} is not a hard-stop term`);
  }
  assert.deepEqual(watchdogCeilings({ memoryBytes: 68_719_476_736 }), { maxFootprintBytes: 68_719_476_736 - UNIFIED_RESERVE_BYTES, minMemoryFreeBytes: UNIFIED_RESERVE_BYTES }, "a 64 GiB host is bound by its own RAM less the reserve");
  for (const ceilings of [
    watchdogCeilings({ memoryBytes: 137_438_953_472 }),
    watchdogCeilings({ memoryBytes: 68_719_476_736 }),
  ]) {
    assert.ok(ceilings.maxFootprintBytes < LTX_Q4_F305_CRASH_FOOTPRINT_BYTES);
    assert.ok(ceilings.maxFootprintBytes + ceilings.minMemoryFreeBytes <= 137_438_953_472);
  }
  assert.throws(() => watchdogGuard({ hardware: { memoryBytes: 1, wiredLimitBytes: 2 }, eventFile: "x", budgetMinutes: 60 }), /above host memory/);
  assert.throws(() => watchdogGuard({ hardware: { memoryBytes: 1, wiredLimitBytes: 0 }, eventFile: "x", budgetMinutes: 60 }), /wiredLimitBytes/);
  assert.throws(() => watchdogGuard({ hardware: { wiredLimitBytes: 2 }, eventFile: "x", budgetMinutes: 60 }), /memoryBytes/);
  assert.throws(() => watchdogGuard({ hardware: { memoryBytes: UNIFIED_RESERVE_BYTES }, eventFile: "x", budgetMinutes: 60 }), /no positive footprint ceiling/);
  // Guarded set: EVERY capture on Darwin — a candle capture on a Mac draws from the same unified
  // pool the sampler measures — and none elsewhere, where the footprint sampler does not exist.
  assert.equal(guardsCapture("z_image_turbo:q4:mlx", "darwin"), true);
  assert.equal(guardsCapture("z_image_turbo:q4:candle", "darwin"), true);
  assert.equal(guardsCapture("z_image_turbo:q4:mlx", "linux"), false);
  assert.equal(guardsCapture("z_image_turbo:q4:candle", "linux"), false);
  assert.throws(() => guardsCapture("not-an-anchor", "darwin"), /not an anchor key/);
});

test("the runner's incident footprint and unified reserve match sceneworks-core", async () => {
  assert.equal(LTX_Q4_F305_CRASH_FOOTPRINT_BYTES, 96_970_084_480);
  const core = await readFile(path.join(ROOT, "crates/sceneworks-core/src/memory_anchor.rs"), "utf8");
  const reserve = /pub const LEGACY_UNIFIED_FALLBACK_RESERVE_GB: f64 = ([\d.]+);/.exec(core);
  assert.ok(reserve, "sceneworks-core declares the unified reserve the worker and the adapter read");
  assert.equal(UNIFIED_RESERVE_BYTES, Number(reserve[1]) * 1024 * 1024 * 1024);
  // And the worker READS it rather than restating it.
  const fitGate = await readFile(path.join(ROOT, "crates/sceneworks-worker/src/fit_gate.rs"), "utf8");
  assert.match(fitGate, /LEGACY_UNIFIED_FALLBACK_RESERVE_GB: f64 =\s*sceneworks_core::memory_anchor::LEGACY_UNIFIED_FALLBACK_RESERVE_GB;/);
  const mlxFitGate = await rustFacadeSource(path.join(ROOT, "crates/sceneworks-worker/src/mlx_fit_gate.rs"));
  assert.match(mlxFitGate, /const HEADROOM_GB: f64 = sceneworks_core::memory_anchor::MLX_GENERIC_HEADROOM_GB;/);
});

test("every Darwin anchor capture runs inside the footprint watchdog with the derived ceilings", async () => {
  const checkout = await stubCheckout();
  const context = stubContext(checkout, { args: { ...stubContext(checkout).args, commit: false } });
  const hardware = await probeAdapter([process.execPath, "stub-adapter.mjs"], { cwd: checkout.root });
  assert.deepEqual(hardware, { memoryBytes: 137438953472, wiredLimitBytes: 87044670532 });
  const mlx = await measureAnchor({ key: "z_image_turbo:q4:mlx", physical: false, env: {} }, context);
  const mlxLog = await readFile(mlx.log, "utf8");
  if (process.platform === "darwin") {
    assert.equal(mlx.status, "captured", mlx.reason);
    assert.match(mlxLog, /\/usr\/bin\/python3 \S+\/scripts\/memory-calibration-watchdog\.py --max-footprint-bytes 94822600832 --host-memory-bytes 137438953472 --min-memory-free-bytes 2147483648 /);
    const events = (await readFile(path.join(checkout.workDir, "logs", "z-image-turbo-q4-mlx-watchdog.jsonl"), "utf8")).trim().split("\n").map(JSON.parse);
    assert.ok(events.some((event) => event.event === "started"), "the guard owned the capture's process group");
    assert.ok(events.some((event) => event.event === "sample" && Number.isSafeInteger(event.physicalFootprintBytes)), "the guard sampled the capture's physical footprint");
    assert.ok(!events.some((event) => event.event === "hard_stop"), "a stub capture stays under the ceiling");
    // A refused probe is a refused capture: no ceiling, no run.
    process.env.STUB_PROBE_FAILS = "1";
    try {
      const refused = await measureAnchor({ key: "z_image_turbo:q4:mlx", physical: false, env: {} }, context);
      assert.equal(refused.status, "capture_failed");
      assert.match(refused.reason, /stub probe refused/);
    } finally {
      delete process.env.STUB_PROBE_FAILS;
    }
    // A candle-shaped probe (no wired limit) is refused for an MLX anchor: the MLX adapter always
    // resolves one, so its absence is a broken probe, not a smaller bound set.
    process.env.STUB_PROBE_NO_WIRED_LIMIT = "1";
    try {
      const refused = await measureAnchor({ key: "z_image_turbo:q4:mlx", physical: false, env: {} }, context);
      assert.equal(refused.status, "capture_failed");
      assert.match(refused.reason, /no positive hardware\.wiredLimitBytes/);
      // The same probe guards a candle anchor from the host figure alone: the ceiling is the
      // incident less the reserve.
      const candle = await measureAnchor({ key: "z_image_turbo:q4:candle", physical: false, env: {} }, context);
      assert.equal(candle.status, "captured", candle.reason);
      assert.match(await readFile(candle.log, "utf8"), /memory-calibration-watchdog\.py --max-footprint-bytes 94822600832 --host-memory-bytes 137438953472 --min-memory-free-bytes 2147483648 /);
      const candleEvents = (await readFile(path.join(checkout.workDir, "logs", "z-image-turbo-q4-candle-watchdog.jsonl"), "utf8")).trim().split("\n").map(JSON.parse);
      assert.ok(candleEvents.some((event) => event.event === "started"), "the candle capture ran under the guard too");
    } finally {
      delete process.env.STUB_PROBE_NO_WIRED_LIMIT;
    }
  } else {
    assert.doesNotMatch(mlxLog, /memory-calibration-watchdog/, "the footprint sampler is Darwin-only");
    const candle = await measureAnchor({ key: "z_image_turbo:q4:candle", physical: false, env: {} }, context);
    assert.equal(candle.status, "captured", candle.reason);
    assert.doesNotMatch(await readFile(candle.log, "utf8"), /memory-calibration-watchdog/);
  }
});

test("a footprint hard stop is COMMITTED as a measured lower bound, through the same ingest path a capture takes", { skip: process.platform !== "darwin" && "the footprint sampler is Darwin-only" }, async () => {
  const checkout = await stubCheckout();
  const tierRoot = await mkdtemp(path.join(tmpdir(), "catalog-tier-"));
  await writeFile(path.join(tierRoot, "w.safetensors"), "weights");
  process.env.GIT_AUTHOR_NAME = process.env.GIT_COMMITTER_NAME = "t";
  process.env.GIT_AUTHOR_EMAIL = process.env.GIT_COMMITTER_EMAIL = "t@t";
  process.env.STUB_PROBE_MEMORY_BYTES = String(2 * 1024 * 1024 * 1024 + 1);
  try {
    const row = {
      key: "z_image_turbo:q4:mlx", physical: false, tierRoot,
      env: { SCENEWORKS_Z_IMAGE_ROOT: tierRoot },
      artifact: { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4" },
    };
    const context = stubContext(checkout);
    const stopped = await measureAnchor(row, context);
    // THE defect this story fixes: the run reached a footprint the host could not carry, and until
    // now that fact was dropped on the floor while production kept admitting the same request.
    assert.equal(stopped.status, "committed_exceeded", stopped.reason);
    assert.equal(context.state.commits.length, 1, "the bound is one commit, like an anchor");
    const { stdout: status } = await checkout.git("status", "--porcelain");
    assert.equal(status, "", "the tree is clean again for the next capture");
    const { stdout: shown } = await checkout.git("show", "--stat", "--format=%s%n%b", "HEAD");
    assert.match(shown, /chore\(sc-stub\): record the z_image_turbo:q4:mlx footprint hard stop as a measured bound/);
    assert.match(shown, /watchdog hard stop: physical_footprint_at_or_above_1:observed_\d+/);
    for (const file of [
      "docs/calibration/sc-stub/z-image-turbo-q4-mlx-exceeded-evidence.json",
      PACKAGED_SOURCES_PATH, "config/memory-anchors.json",
    ]) {
      assert.ok(shown.includes(file), `${file} is in the commit`);
    }
    const rust = await readFile(path.join(checkout.root, PACKAGED_SOURCES_PATH), "utf8");
    assert.ok(
      rust.includes('"docs/calibration/sc-stub/z-image-turbo-q4-mlx-exceeded-evidence.json"'),
      "the bound's corpus is compiled into the Rust loader, exactly as an anchor's is",
    );
    // ...and its campaign directory is copied into both Docker builder stages by the same step
    // (sc-22738), so a hard-stop commit is not a tree that reds `platform-review-contracts.test.mjs`
    // until someone repairs it.
    const dockerfile = await readFile(path.join(checkout.root, DOCKERFILE_PATH), "utf8");
    assert.equal(
      dockerfile.split("COPY docs/calibration/sc-stub/ ./docs/calibration/sc-stub/").length - 1,
      2,
    );
    assert.ok(shown.includes(DOCKERFILE_PATH), "the Dockerfile is in the bound's commit");
    const bundle = JSON.parse(await readFile(
      path.join(checkout.root, "docs/calibration/sc-stub/z-image-turbo-q4-mlx-exceeded-evidence.json"), "utf8",
    ));
    assert.equal(bundle.exceededBounds.length, 1);
    assert.equal(bundle.exceededBounds[0].ceilingBytes, 1);
    assert.ok(bundle.exceededBounds[0].observedFootprintBytes > 0);
    assert.deepEqual(
      bundle.exceededBounds[0].artifact,
      { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4", inventorySha256: bundle.exceededBounds[0].artifact.inventorySha256 },
      "the bound names the weights the guarded render had open",
    );
    assert.match(bundle.exceededBounds[0].artifact.inventorySha256, /^[0-9a-f]{64}$/);
  } finally {
    delete process.env.STUB_PROBE_MEMORY_BYTES;
  }
});

test("a footprint hard stop with no artifact binding is still a capture_failed, never a bound over unnamed weights", { skip: process.platform !== "darwin" && "the footprint sampler is Darwin-only" }, async () => {
  const checkout = await stubCheckout();
  process.env.STUB_PROBE_MEMORY_BYTES = String(2 * 1024 * 1024 * 1024 + 1);
  try {
    const stopped = await measureAnchor(
      { key: "z_image_turbo:q4:mlx", physical: false, env: {} },
      stubContext(checkout),
    );
    assert.equal(stopped.status, "capture_failed");
    assert.match(stopped.reason, /no artifact binding for this row to bound it against/);
    const { stdout: status } = await checkout.git("status", "--porcelain");
    assert.equal(status, "", "nothing was committed");
  } finally {
    delete process.env.STUB_PROBE_MEMORY_BYTES;
  }
});

test("a footprint hard stop on a no-commit run surfaces as `exceeded` naming the stop, with the tree left clean", { skip: process.platform !== "darwin" && "the footprint sampler is Darwin-only" }, async () => {
  const checkout = await stubCheckout();
  const context = stubContext(checkout, { args: { ...stubContext(checkout).args, commit: false } });
  // A ceiling every process is already above: the guard's initial observation of the held group
  // fires before the child is released, exactly the path a runaway load takes at the ceiling. The
  // ceiling is host RAM less the 2 GiB reserve, so a probe reporting one byte more than the reserve
  // drives it to 1 — the wired limit cannot do this any more, and is not a hard-stop term.
  process.env.STUB_PROBE_MEMORY_BYTES = String(2 * 1024 * 1024 * 1024 + 1);
  try {
    const stopped = await measureAnchor({
      key: "z_image_turbo:q4:mlx", physical: false, env: {},
      artifact: { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4" },
    }, context);
    // sc-22738: the stop is no longer a dropped capture. On a NO-COMMIT run there is nowhere to
    // put the evidence — ingesting would dirty the tree — so it is named and carried out as its
    // own outcome rather than as a failure; the committing run below turns the same stop into a
    // packaged bound.
    assert.equal(stopped.status, "exceeded");
    assert.match(stopped.reason, /^watchdog hard stop: physical_footprint_at_or_above_1:observed_\d+$/);
    const log = await readFile(stopped.log, "utf8");
    assert.match(log, /memory-calibration-watchdog\.py --max-footprint-bytes 1 --host-memory-bytes 2147483649 --min-memory-free-bytes 2147483648 /);
    const eventFile = path.join(checkout.workDir, "logs", "z-image-turbo-q4-mlx-watchdog.jsonl");
    const events = (await readFile(eventFile, "utf8")).trim().split("\n").map(JSON.parse);
    const hardStop = events.find((event) => event.event === "hard_stop");
    assert.ok(hardStop, "the guard recorded the hard stop");
    assert.match(hardStop.reason, /^physical_footprint_at_or_above_1:observed_\d+$/);
    assert.ok(events.some((event) => event.event === "terminated"), "the guard terminated the group");
    assert.equal(await watchdogHardStop(eventFile), `watchdog hard stop: ${hardStop.reason}`);
    assert.equal(await watchdogHardStop(path.join(checkout.workDir, "logs", "never-written.jsonl")), null);
    const { stdout: status } = await checkout.git("status", "--porcelain");
    assert.equal(status, "", "a stopped capture leaves the checkout clean for the next anchor");
  } finally {
    delete process.env.STUB_PROBE_MEMORY_BYTES;
  }
});

// ---------------------------------------------------------------------------------------------
// sc-22738: the per-probe WALL-CLOCK budget, and the one hard stop that measures nothing.
// ---------------------------------------------------------------------------------------------

test("every probe carries a wall-clock budget: per lane by default, derived from the plan, overridable", async () => {
  // The table, and the flag that overrides it.
  assert.deepEqual(PROBE_BUDGET_MINUTES, { video: 165, image: 60 });
  assert.equal(probeBudgetMinutes({ videoLane: true }), 165);
  assert.equal(probeBudgetMinutes({ videoLane: false }), 60);
  // sc-22738 (2026-09-08): each lane's budget rests on the longest COMPLETED capture it has
  // witnessed, with the margin the table's own doc comment states. The video witness is read PER
  // RENDER since a video capture became one measured render: the three three-render witnesses on
  // file are the completed 8,709 s `scail2_14b:bf16:mlx` (2,903 s per render), the completed
  // 13,411 s `wan_2_2_t2v_14b:bf16:mlx` (4,470 s per render — the witness) and the UNFINISHED
  // `wan_2_2_t2v_14b:q4:mlx` that exceeded 16,200 s (>5,400 s per render, a lower bound the
  // budget must clear by the same margin). A budget that no longer clears its witness by that
  // margin is the defect this pins, whichever entry drifts.
  assert.deepEqual(WITNESSED_CAPTURE_SECONDS, { video: 4_470, image: 847 });
  assert.equal(PROBE_BUDGET_MARGIN, 1.8);
  // sc-22738 review (2026-09-10): the CANDLE cells run 34356681566 did complete, added because the
  // budget became a hard kill on that lane and every witness behind it was `:mlx`. Read from that
  // campaign's own committed anchors (`story/sc-22738-candle-evidence-34356681566`) as consecutive
  // `capturedAt` deltas, the same reading the image witness is taken from, and therefore an UPPER
  // bound on the render inside the cycle. One render each: the candle video arms already captured
  // one render, where the three MLX cells predate that contract.
  assert.deepEqual(
    VIDEO_RENDER_WITNESSES_SECONDS.map(({ cell, perRenderSeconds, completed }) => [cell, perRenderSeconds, completed]),
    [
      ["scail2_14b:bf16:mlx", 2_903, true], ["wan_2_2_t2v_14b:bf16:mlx", 4_470, true], ["wan_2_2_t2v_14b:q4:mlx", 5_400, false],
      ["ltx_2_5:bf16:candle", 300, true], ["ltx_2_5:q4:candle", 285, true], ["ltx_2_5:q8:candle", 446, true],
    ],
  );
  for (const witness of VIDEO_RENDER_WITNESSES_SECONDS) {
    const { backend } = anchorParts(witness.cell);
    assert.equal(witness.renders, backend === "mlx" ? 3 : 1, `${witness.cell} render count matches its lane's contract`);
    assert.equal(witness.perRenderSeconds, Math.round(witness.captureSeconds / witness.renders), `${witness.cell} per-render figure is the capture over its renders`);
    assert.ok(["campaign log", "capture→capture cycle"].includes(witness.basis), `${witness.cell} says how it was read`);
  }
  assert.deepEqual(
    IMAGE_CAPTURE_WITNESSES_SECONDS.map(({ cell, cycleSeconds, completed }) => [cell, cycleSeconds, completed]),
    [["bernini_image:q8:mlx", 847, true], ["qwen_image_edit_2511:q8:candle", 239, true]],
  );
  const longestCompleted = Math.max(...VIDEO_RENDER_WITNESSES_SECONDS.filter((w) => w.completed).map((w) => w.perRenderSeconds));
  assert.equal(WITNESSED_CAPTURE_SECONDS.video, longestCompleted, "the video witness is the longest COMPLETED per-render figure");
  assert.equal(
    WITNESSED_CAPTURE_SECONDS.image,
    Math.max(...IMAGE_CAPTURE_WITNESSES_SECONDS.filter((w) => w.completed).map((w) => w.cycleSeconds)),
    "the image witness is the longest COMPLETED cycle",
  );
  assert.equal(VIDEO_RENDER_LOWER_BOUND_SECONDS, Math.max(...VIDEO_RENDER_WITNESSES_SECONDS.filter((w) => !w.completed).map((w) => w.perRenderSeconds)));
  assert.ok(PROBE_BUDGET_MINUTES.video * 60 >= WITNESSED_CAPTURE_SECONDS.video * PROBE_BUDGET_MARGIN, "video budget clears its witness by 1.8x");
  assert.ok(PROBE_BUDGET_MINUTES.video * 60 >= VIDEO_RENDER_LOWER_BOUND_SECONDS * PROBE_BUDGET_MARGIN, "video budget clears the unfinished packed-tier render's lower bound by 1.8x");
  assert.ok(PROBE_BUDGET_MINUTES.video * 60 < WITNESSED_CAPTURE_SECONDS.video * 3, "the video budget is a per-render figure, not a three-render cycle");
  assert.ok(PROBE_BUDGET_MINUTES.image * 60 >= WITNESSED_CAPTURE_SECONDS.image * 4, "image budget clears its witness by 4x");
  // EVERY lane the budget is enforced on now has a completed capture of its own behind it — the
  // gap this closes is a kill line derived from one backend and applied to another. The figures are
  // per backend so the stop reason can name the one that belongs to the cell it stopped.
  for (const lane of ["video", "image"]) {
    const byBackend = laneWitnessesByBackend(lane);
    assert.deepEqual([...byBackend.keys()], ["candle", "mlx"], `the ${lane} lane has a completed witness on BOTH backends`);
    for (const [backend, witness] of byBackend) {
      assert.equal(anchorParts(witness.cell).backend, backend, `${lane}/${backend} names the cell it was read from`);
      assert.ok(PROBE_BUDGET_MINUTES[lane] * 60 >= witness.seconds * PROBE_BUDGET_MARGIN, `${lane} budget clears its ${backend} witness`);
    }
    assert.ok(byBackend.get("mlx").seconds > byBackend.get("candle").seconds, `the ${lane} kill line is set by the slower backend`);
  }
  assert.equal(probeLane({ videoLane: true }), "video");
  assert.equal(probeLane({ videoLane: false }), "image");
  assert.equal(probeBudgetMinutes({ videoLane: true }, 12), 12, "a bare number overrides both lanes");
  assert.equal(probeBudgetMinutes({ videoLane: false }, 0.5), 0.5);
  assert.throws(() => probeBudgetMinutes({ videoLane: false }, 0), /positive number of minutes/);
  // sc-22738 review: PER LANE. Raising the video lane for a wedged 14B cell must not also hand
  // every image cell the same hours to hang in, so the flag names the lane and the lane it does not
  // name keeps its default.
  assert.equal(probeBudgetMinutes({ videoLane: true }, { video: 240, image: null }), 240);
  assert.equal(probeBudgetMinutes({ videoLane: false }, { video: 240, image: null }), 60, "the unnamed lane keeps its default");
  assert.equal(probeBudgetMinutes({ videoLane: false }, { video: 240, image: 90 }), 90);
  assert.deepEqual(parseProbeBudgetMinutes("240"), { video: 240, image: 240 });
  assert.deepEqual(parseProbeBudgetMinutes("video=240"), { video: 240, image: null });
  assert.deepEqual(parseProbeBudgetMinutes("video=240,image=90"), { video: 240, image: 90 });
  assert.deepEqual(parseProbeBudgetMinutes(" image = 90 "), { video: null, image: 90 }, "spacing is tolerated");
  assert.deepEqual(parseProbeBudgetMinutes("image=90", { video: 240, image: null }), { video: 240, image: 90 }, "the flag is repeatable");
  assert.equal(parseArgs(["--backend", "mlx", "--list"]).probeBudgetMinutes, null, "unset means the lane default");
  assert.deepEqual(parseArgs(["--backend", "mlx", "--list", "--probe-budget-minutes", "45"]).probeBudgetMinutes, { video: 45, image: 45 });
  assert.deepEqual(
    parseArgs(["--backend", "mlx", "--list", "--probe-budget-minutes", "video=240", "--probe-budget-minutes", "image=90"]).probeBudgetMinutes,
    { video: 240, image: 90 },
  );
  // `video=240=99` is a typo, not a budget of 240: everything after the FIRST `=` is the value, so
  // it reaches `Number` and is refused rather than quietly booking the leading figure.
  for (const bad of ["0", "-3", "abc", "video=0", "video=abc", "", "video=240=99", "video="]) {
    assert.throws(() => parseArgs(["--backend", "mlx", "--list", "--probe-budget-minutes", bad]), /positive number of minutes/, bad);
  }
  // A typo is REFUSED by name rather than silently leaving the budget at its default — the whole
  // point of the knob is that an operator can trust the figure they typed reached the walk.
  for (const bad of ["vidoe=240", "both=240", "=240"]) {
    assert.throws(() => parseArgs(["--backend", "mlx", "--list", "--probe-budget-minutes", bad]), /the lanes are video, image/, bad);
  }
  // The LANE is derived from the plan, never listed here: a video anchor is one whose planned
  // geometry renders more than one frame. Both video and image rows must exist for the check to
  // mean anything: `minimax_h3` (a video entry) and `z_image` (a still one) land in the two
  // lanes, two budgets.
  const plan = await readPlan();
  const { rows } = await planRun({ backend: "mlx", anchors: null, campaign: "sc-catalog-test", hfCache: [], skipCurrent: false });
  let video = 0;
  for (const row of rows) {
    const frames = plan.anchors[row.key].geometry?.frames ?? 1;
    assert.equal(row.videoLane, frames > 1, `${row.key} renders ${frames} frame(s)`);
    assert.equal(probeBudgetMinutes(row), frames > 1 ? 165 : 60, row.key);
    if (frames > 1) video += 1;
  }
  assert.ok(video > 0 && video < rows.length, `${video} of ${rows.length} mlx rows are video anchors`);
  const byKey = new Map(rows.map((row) => [row.key, row]));
  assert.equal(byKey.get("minimax_h3:q8:mlx").videoLane, true);
  assert.equal(byKey.get("z_image:q8:mlx").videoLane, false);
});

test("the campaign can raise one lane's budget from the dispatch, with no source edit", async () => {
  // sc-22738 review: the budget is a hard kill on every lane now, so an operator who reads
  // "re-run it with --probe-budget-minutes video=330" on a stopped cell has to be able to DO that.
  // Before this the flag existed and nothing on the campaign path passed it: raising the budget
  // meant editing `PROBE_BUDGET_MINUTES` and landing a PR.
  const argsFor = async (env) => {
    const { stdout } = await execFileAsync(
      "bash",
      ["-c", 'source scripts/ci/memory-catalog/common.sh; build_catalog_args; printf "%s\\n" "${CATALOG_ARGS[@]}"'],
      { cwd: ROOT, env: { PATH: process.env.PATH, BACKEND: "candle", CAMPAIGN: "sc-22738", INFERENCE_REPO: "/tmp/inf", WORK_DIR_NATIVE: "/tmp/wd", ...env } },
    );
    return stdout.trim().split("\n");
  };
  const raised = await argsFor({ PROBE_BUDGET_INPUT: "video=240" });
  assert.equal(raised.at(-2), "--probe-budget-minutes", raised.join(" "));
  assert.equal(raised.at(-1), "video=240", raised.join(" "));
  // The spelling the shell passes is the spelling the walk parses — the two agree by string.
  assert.deepEqual(parseProbeBudgetMinutes(raised.at(-1)), { video: 240, image: null });
  assert.deepEqual(parseArgs(["--backend", "candle", "--list", raised.at(-2), raised.at(-1)]).probeBudgetMinutes, { video: 240, image: null });
  // Unset is the lane defaults, and passes NO flag: an empty dispatch input must not become
  // `--probe-budget-minutes ''`, which the walk refuses outright.
  for (const env of [{}, { PROBE_BUDGET_INPUT: "" }]) {
    assert.ok(!(await argsFor(env)).includes("--probe-budget-minutes"), JSON.stringify(env));
  }

  const workflow = await readFile(path.join(ROOT, ".github/workflows/memory-catalog-campaign.yml"), "utf8");
  assert.match(workflow, /^ {6}probe_budget_minutes:$/m, "the dispatch offers the knob");
  assert.match(workflow, /^ {2}PROBE_BUDGET_INPUT: \$\{\{ inputs\.probe_budget_minutes \}\}$/m, "and carries it to the steps");
  // Workflow-level env reaches BOTH lanes' walks; the flag is in the shared arg builder, so the
  // `--dry-run`/`--list` passes print the raised figure per row before a day of GPU is spent on it.
  const candleAt = workflow.indexOf("\n  candle:");
  assert.ok(candleAt > workflow.indexOf("\n  mlx:") && workflow.indexOf("\n  mlx:") > -1, "both lane jobs were located");
  for (const [job, body] of [["mlx", workflow.slice(0, candleAt)], ["candle", workflow.slice(candleAt)]]) {
    assert.ok(body.includes("scripts/ci/memory-catalog/run.sh"), `the ${job} job walks with run.sh`);
    assert.ok(body.includes("scripts/ci/memory-catalog/plan.sh"), `the ${job} job plans with plan.sh`);
  }
  assert.match(await readFile(path.join(ROOT, "scripts/ci/memory-catalog/plan.sh"), "utf8"), /build_catalog_args/);
  assert.match(await readFile(path.join(ROOT, "scripts/ci/memory-catalog/run.sh"), "utf8"), /build_catalog_args/);
});

// CI_IMPACT: extends the existing static workflow assertion for one manual fetch-capable profile.
test("HF_TOKEN reaches only catalog walks and the bounded SDXL endpoint step that can fetch snapshots", async () => {
  const workflow = await readFile(path.join(ROOT, ".github/workflows/memory-catalog-campaign.yml"), "utf8");
  const topLevel = workflow.slice(0, workflow.indexOf("\njobs:"));
  assert.doesNotMatch(topLevel, /^  HF_TOKEN:/m, "no workflow-wide token");
  for (const name of ["mlx", "candle"]) {
    const start = workflow.indexOf(`\n  ${name}:`);
    const next = workflow.slice(start + 1).search(/\n  [a-z][\w-]+:/);
    assert.ok(start > -1, `${name} job exists`);
    const job = workflow.slice(start, next < 0 ? undefined : start + 1 + next);
    const walk = job.match(/      - name: Walk the catalog\n([\s\S]*?)(?=\n      - |$)/)?.[1];
    assert.ok(walk, `${name} walk step exists`);
    assert.match(walk, /^        env:\n          HF_TOKEN: \$\{\{ secrets\.HF_TOKEN \}\}$/m);
    const endpoint = job.match(/      - name: Measure the two SDXL q4 CUDA endpoints\n([\s\S]*?)(?=\n      - |$)/)?.[1];
    if (name === "candle") {
      assert.ok(endpoint, "bounded SDXL endpoint step exists");
      assert.match(endpoint, /if: \$\{\{ inputs\.profile == 'sdxl-cuda-endpoints' \}\}/);
      assert.match(endpoint, /^        env:\n          HF_TOKEN: \$\{\{ secrets\.HF_TOKEN \}\}$/m);
    } else assert.equal(endpoint, undefined);
    assert.equal((job.match(/secrets\.HF_TOKEN/g) ?? []).length, name === "candle" ? 2 : 1, `${name} has no other token exposure`);
    assert.match(job, /      - name: Plan the walk\n(?:        if: \$\{\{ !startsWith\(inputs\.profile, 'sdxl-cuda-'\) \}\}\n)?        run: bash scripts\/ci\/memory-catalog\/plan\.sh/);
  }
});

// CI_IMPACT: static workflow assertion only; the provisioning step runs on dispatch, never in PR CI.
test("the mlx lane provisions an hf CLI only under download_missing and only into RUNNER_TEMP", async () => {
  const workflow = await readFile(path.join(ROOT, ".github/workflows/memory-catalog-campaign.yml"), "utf8");
  const start = workflow.indexOf("\n  mlx:");
  const end = workflow.indexOf("\n  candle:");
  assert.ok(start > -1 && end > start, "mlx job located");
  const job = workflow.slice(start, end);
  const steps = [...job.matchAll(/      - name: Provide a Hugging Face CLI for --download-missing\n([\s\S]*?)(?=\n      - |$)/g)];
  assert.equal(steps.length, 1, "exactly one provisioning step");
  const step = steps[0][1];
  assert.match(step, /^        if: \$\{\{ inputs\.download_missing \}\}$/m, "gated on download_missing alone");
  assert.match(step, /if command -v hf >\/dev\/null \|\| command -v huggingface-cli >\/dev\/null; then\n[^\n]*\n\s*exit 0/,
    "an hf CLI already on PATH skips the install");
  assert.match(step, /python3\.12 -m venv "\$RUNNER_TEMP\/hf-cli-venv"/);
  assert.match(step, /"\$RUNNER_TEMP\/hf-cli-venv\/bin\/python" -m pip install \\\n\s*--disable-pip-version-check --no-input -r \.github\/requirements-hf\.txt/,
    "installs the repo-pinned client into the venv");
  assert.match(step, /echo "\$RUNNER_TEMP\/hf-cli-venv\/bin" >> "\$GITHUB_PATH"/);
  // huggingface_hub 0.36's `hf` has a `version` subcommand and REFUSES `--version` (exit 2), so the
  // smoke check must use the subcommand or the step fails on every runner it provisions.
  assert.match(step, /"\$RUNNER_TEMP\/hf-cli-venv\/bin\/hf" version$/m, "smoke-checks with `hf version`");
  assert.doesNotMatch(step, /bin\/hf" --version/, "`hf --version` exits 2 on huggingface_hub 0.36");
  // Nothing outside the job-private venv: no bare pip, no --user, no brew, no HF cache touch.
  const installs = step.match(/pip install/g) ?? [];
  assert.equal(installs.length, 1);
  assert.doesNotMatch(step, /--user|\bbrew\b|pipx|sudo|\brm\b|HF_HOME|huggingface\/hub|DEFAULT_HF_CACHE/);
  assert.ok(job.indexOf("Provide a Hugging Face CLI") < job.indexOf("      - name: Walk the catalog"), "before the walk");
  assert.match(await readFile(path.join(ROOT, ".github/requirements-hf.txt"), "utf8"), /^huggingface_hub==\d+\.\d+\.\d+$/m);
});

test("a runtime stop is recognised by its spelling and reports the guard's sampled peak", async () => {
  assert.equal(runtimeBudgetStopSeconds("watchdog hard stop: runtime_at_or_above_9000.0s"), 9000);
  assert.equal(runtimeBudgetStopSeconds("watchdog hard stop: runtime_at_or_above_3s"), 3);
  // Everything that is NOT a wall-clock stop keeps its own arm — above all the footprint stop,
  // which DOES state a bound and must still reach `record-exceeded`.
  for (const other of [
    null, "", "watchdog hard stop: physical_footprint_at_or_above_94822600832:observed_94822600833",
    "watchdog hard stop: telemetry_lost:TimeoutError:x", "watchdog hard stop: monitor_signal_SIGTERM",
    "watchdog hard stop: runtime_at_or_above_9000",
  ]) {
    assert.equal(runtimeBudgetStopSeconds(other), null, String(other));
  }
  assert.ok(RUNTIME_BUDGET_STOP_PATTERN.test("watchdog hard stop: runtime_at_or_above_150.5s"));
  // The peak is read for the operator, so it never throws on the failure path.
  const dir = await mkdtemp(path.join(tmpdir(), "catalog-peak-"));
  const file = path.join(dir, "events.jsonl");
  await writeFile(file, [
    JSON.stringify({ event: "started" }),
    JSON.stringify({ event: "sample", physicalFootprintBytes: 3 }),
    JSON.stringify({ event: "sample", physicalFootprintBytes: 93_500_000_000 }),
    JSON.stringify({ event: "sample", physicalFootprintBytes: 12 }),
    "{ truncated",
    "",
  ].join("\n"));
  assert.deepEqual(await watchdogPeakFootprint(file), { peakBytes: 93_500_000_000, samples: 3 }, "the PEAK, not the last sample");
  await writeFile(path.join(dir, "empty.jsonl"), "");
  assert.equal(await watchdogPeakFootprint(path.join(dir, "empty.jsonl")), null);
  assert.equal(await watchdogPeakFootprint(path.join(dir, "absent.jsonl")), null);
});

test("a runtime stop's reason names the lane's longest completed render (video) or capture (image), and a budget below the lane default as a shortfall rather than a stall", () => {
  const peak = { peakBytes: 68_564_154_584, samples: 2354 };
  const ceiling = "94822600832-byte ceiling";
  // The campaign of 2026-09-07: `scail2_14b:q4:mlx` under `--probe-budget-minutes 90`, flat at
  // 68.56 GB for 2,354 samples. This is the sentence that was missing when it was read as a hang.
  const shortfall = runtimeBudgetExceededReason({ row: { key: "scail2_14b:q4:mlx", videoLane: true }, budgetMinutes: 90, peak, ceiling, stoppedAtSeconds: 5400 });
  assert.equal(
    shortfall,
    "runtime_budget_exceeded: the 90-minute probe budget (5400s) elapsed; peak physical footprint 68564154584 bytes "
      + "over 2354 sample(s) against the 94822600832-byte ceiling. Nothing was measured, so no bound was recorded and "
      + "this cell stays runnable. The longest completed video render on record ran 4470s (longest on mlx: 4470s, "
      + "wan_2_2_t2v_14b:bf16:mlx), and this run was launched "
      + "with --probe-budget-minutes 90, below the video lane's 165-minute default: this stop is a budget shortfall, "
      + "not evidence of a stall. Re-run it at the default budget or larger before reading anything into the flat footprint.",
  );
  // At the lane default (or above it) the shortfall sentence is not said — but the knob still is
  // (sc-22738 review): a stop at the default poses exactly the question an operator cannot answer
  // by re-running into the same kill at the same second.
  for (const budgetMinutes of [165, 300]) {
    const reason = runtimeBudgetExceededReason({ row: { key: "scail2_14b:q4:mlx", videoLane: true }, budgetMinutes, peak, ceiling, stoppedAtSeconds: budgetMinutes * 60 });
    assert.match(reason, new RegExp(`^runtime_budget_exceeded: the ${budgetMinutes}-minute probe budget \\(${budgetMinutes * 60}s\\) elapsed; `), reason);
    assert.match(reason, /stays runnable\. The longest completed video render on record ran 4470s \(longest on mlx: 4470s, wan_2_2_t2v_14b:bf16:mlx\)\. A re-run at this budget would stop at the same second/, reason);
    assert.match(reason, new RegExp(`--probe-budget-minutes video=${budgetMinutes * 2} \\(the campaign's probe_budget_minutes input\\), which raises the video lane alone\\.$`), reason);
    assert.doesNotMatch(reason, /shortfall|not evidence of a stall/, reason);
  }
  // The image lane reads its own witness and its own default, and an unsampled peak is said so.
  const image = runtimeBudgetExceededReason({ row: { key: "sdxl:q4:mlx", videoLane: false }, budgetMinutes: 30, peak: null, ceiling: "guard's ceiling", stoppedAtSeconds: 1800 });
  assert.match(image, /peak physical footprint not sampled against the guard's ceiling\./, image);
  assert.match(image, /The longest completed image capture on record ran 847s \(longest on mlx: 847s, bernini_image:q8:mlx\), and this run was launched with --probe-budget-minutes 30, below the image lane's 60-minute default/, image);
  const imageAtDefault = runtimeBudgetExceededReason({ row: { key: "sdxl:q4:mlx", videoLane: false }, budgetMinutes: 60, peak: null, ceiling: "guard's ceiling", stoppedAtSeconds: 3600 });
  assert.match(imageAtDefault, /ran 847s \(longest on mlx: 847s, bernini_image:q8:mlx\)\./, imageAtDefault);
  assert.match(imageAtDefault, /--probe-budget-minutes image=120 \(the campaign's probe_budget_minutes input\), which raises the image lane alone\.$/, imageAtDefault);
  assert.doesNotMatch(imageAtDefault, /shortfall/, imageAtDefault);
  // sc-22738 (run 34356681566): on a lane the guard does not run on there is no ceiling and no
  // sampler, and the reason must not borrow the guard's vocabulary to say so — "not sampled
  // against the guard's ceiling" would name a ceiling nothing enforced. It also names WHO stopped
  // the probe, because a runner stop additionally means the guard was absent or failed.
  const unguarded = runtimeBudgetExceededReason({
    row: { key: "scail2_14b:bf16:candle", videoLane: true }, budgetMinutes: 165,
    peak: null, ceiling: null, stoppedBy: "runner", stoppedAtSeconds: 9900,
  });
  assert.match(unguarded, /^runtime_budget_exceeded: the 165-minute probe budget \(9900s\) elapsed; /, unguarded);
  assert.match(unguarded, /peak physical footprint not sampled: the footprint guard is Darwin-only, so nothing sampled this probe\./, unguarded);
  assert.match(unguarded, /The runner's own wall-clock backstop stopped the probe's process tree at that budget\./, unguarded);
  assert.match(unguarded, /no bound was recorded and this cell stays runnable/, unguarded);
  assert.doesNotMatch(unguarded, /against the/, "no ceiling is claimed where none was enforced");
  assert.doesNotMatch(unguarded, /shortfall/, "165 is the video lane default, not a shortfall");
  // The guard's own stop keeps the sentence it had: no backstop clause, ceiling named.
  assert.doesNotMatch(imageAtDefault, /wall-clock backstop/, imageAtDefault);

  // sc-22738 review, THE SENTENCE THAT CONTRADICTED ITSELF. On the GUARDED lane the runner's own
  // deadline is the budget plus `RUNNER_BACKSTOP_GRACE_SECONDS`, and it used to be rendered as the
  // budget's own elapsed figure: "the 165-minute probe budget (10020s) elapsed" — 165 minutes is
  // 9,900 s. The budget's seconds are now DERIVED from its minutes on both lanes, and the
  // backstop's later deadline is named as itself.
  for (const [budgetMinutes, key, videoLane] of [[165, "scail2_14b:bf16:candle", true], [60, "sdxl:q4:mlx", false]]) {
    for (const guarded of [false, true]) {
      const reason = runtimeBudgetExceededReason({
        row: { key, videoLane }, budgetMinutes, peak: null, ceiling: guarded ? "guard's ceiling" : null,
        stoppedBy: "runner", stoppedAtSeconds: probeTimeoutMs(budgetMinutes, guarded) / 1000,
      });
      assert.match(reason, new RegExp(`^runtime_budget_exceeded: the ${budgetMinutes}-minute probe budget \\(${budgetMinutes * 60}s\\) elapsed; `), reason);
      // The ONE figure that may be quoted as "the budget" is the budget. A grace-inflated one is
      // the defect, whichever lane it appears on.
      assert.doesNotMatch(reason, new RegExp(`budget \\(${budgetMinutes * 60 + RUNNER_BACKSTOP_GRACE_SECONDS}s\\)`), reason);
      assert.match(
        reason,
        guarded
          ? new RegExp(`backstop stopped the probe's process tree at ${budgetMinutes * 60 + RUNNER_BACKSTOP_GRACE_SECONDS}s, ${RUNNER_BACKSTOP_GRACE_SECONDS}s past the guard's own deadline: the guard did not stop the group\\.`)
          : /backstop stopped the probe's process tree at that budget\./,
        reason,
      );
    }
  }
  // A guard whose own deadline disagrees with the budget it was handed is a defect, and the row
  // says so rather than quietly reporting the budget as the thing that fired.
  assert.match(
    runtimeBudgetExceededReason({ row: { key: "sdxl:q4:mlx", videoLane: false }, budgetMinutes: 60, peak: null, ceiling: "guard's ceiling", stoppedAtSeconds: 4200 }),
    /The guard's own stop fired at 4200s, not at the 3600s it was given\./,
  );

  // sc-22738 review, THE EXTRAPOLATION AN OPERATOR MUST NOT MAKE SILENTLY. The budget is a hard
  // kill on every lane now, and `scail2_14b:bf16:candle` — the 19h43m cell run 34356681566 died on
  // — is a 14B DiT under CFG whose lane's only completed video witnesses are `ltx_2_5`. So the row
  // states the CANDLE figure and the cell it belongs to: 446 s from an `ltx_2_5` capture is not
  // evidence about a 14B DiT, and the difference has to be visible on the line an operator reads.
  const heavy = runtimeBudgetExceededReason({
    row: { key: "scail2_14b:bf16:candle", videoLane: true }, budgetMinutes: 165, peak: null, ceiling: null,
    stoppedBy: "runner", stoppedAtSeconds: 9900,
  });
  assert.match(heavy, /The longest completed video render on record ran 4470s \(longest on candle: 446s, ltx_2_5:q8:candle\)\./, heavy);
  assert.match(heavy, /--probe-budget-minutes video=330 \(the campaign's probe_budget_minutes input\), which raises the video lane alone\.$/, heavy);
  // The row claims nothing about what else did or did not complete: this table holds each backend's
  // LONGEST capture, not a record of every one, and `z_image_turbo:q4:mlx` (which has an anchor in
  // the store) would make any "nothing else completed" phrasing a falsehood.
  assert.doesNotMatch(heavy, /never|no other|has ever completed/, heavy);
  // And the mlx lane names its own witness, not the candle one.
  const witnessed = runtimeBudgetExceededReason({
    row: { key: "wan_2_2_t2v_14b:q8:mlx", videoLane: true }, budgetMinutes: 165, peak: null, ceiling: null,
    stoppedBy: "runner", stoppedAtSeconds: 9900,
  });
  assert.match(witnessed, /\(longest on mlx: 4470s, wan_2_2_t2v_14b:bf16:mlx\)\./, witnessed);
  assert.doesNotMatch(witnessed, /candle/, witnessed);
});

test("a probe that reaches its wall-clock budget is `runtime_budget_exceeded`, never a memory bound, and the cell stays runnable", { skip: process.platform !== "darwin" && "the footprint sampler is Darwin-only" }, async () => {
  const checkout = await stubCheckout();
  const tierRoot = await mkdtemp(path.join(tmpdir(), "catalog-tier-"));
  await writeFile(path.join(tierRoot, "w.safetensors"), "weights");
  process.env.GIT_AUTHOR_NAME = process.env.GIT_COMMITTER_NAME = "t";
  process.env.GIT_AUTHOR_EMAIL = process.env.GIT_COMMITTER_EMAIL = "t@t";
  // The wedge: the capture never finishes and its footprint never reaches the ceiling (the probe
  // reports a 128 GiB host, so the kill line is the incident's 94,822,600,832 bytes and a Node
  // process cannot approach it). Only the budget can end this run — 3 seconds of it.
  process.env.STUB_CAPTURE_HANGS = "1";
  try {
    const context = stubContext(checkout, {
      args: { ...stubContext(checkout).args, probeBudgetMinutes: 0.05 },
    });
    const stopped = await measureAnchor({
      key: "z_image_turbo:q4:mlx", physical: false, tierRoot, env: { SCENEWORKS_Z_IMAGE_ROOT: tierRoot },
      // Fully bound, so nothing but the runtime arm itself can be what stops a bound being written:
      // the "no artifact binding" refusal is not the guard under test here.
      artifact: { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4" },
    }, context);
    // A runtime stop measured NOTHING. It is its OWN terminal status — not an exceedance, and no
    // longer folded in with ordinary breakage as `capture_failed` (sc-22738, run 34356681566):
    // recording the footprint the probe happened to be sitting at would state a lower bound the run
    // never established, and production would refuse hosts on it.
    assert.equal(stopped.status, "runtime_budget_exceeded", stopped.reason);
    assert.match(stopped.reason, /^runtime_budget_exceeded: the 0\.05-minute probe budget \(3s\) elapsed;/);
    // The line an operator reads has to carry both figures, or there is nothing to judge with.
    assert.match(stopped.reason, /peak physical footprint \d+ bytes over \d+ sample\(s\) against the 94822600832-byte ceiling/);
    assert.match(stopped.reason, /no bound was recorded and this cell stays runnable/);
    // sc-22738 (2026-09-08): 0.05 minutes is below the image lane's default, and the reason says
    // so — a stop under a shortened budget must not read as a wedged engine.
    assert.match(stopped.reason, /The longest completed image capture on record ran 847s \(longest on mlx: 847s, bernini_image:q8:mlx\), and this run was launched with --probe-budget-minutes 0\.05, below the image lane's 60-minute default: this stop is a budget shortfall, not evidence of a stall\./);
    assert.equal(context.state.commits.length, 0, "nothing was committed");
    const { stdout: status } = await checkout.git("status", "--porcelain");
    assert.equal(status, "", "the tree is clean for the next anchor");
    // NO BOUND, by every route one could have arrived through.
    await assert.rejects(
      stat(path.join(checkout.root, "docs/calibration/sc-stub/z-image-turbo-q4-mlx-exceeded-evidence.json")),
      "no bound bundle was written",
    );
    const store = JSON.parse(await readFile(path.join(checkout.root, ANCHOR_STORE_PATH), "utf8"));
    assert.deepEqual(store.exceededBounds ?? [], [], "the anchor store carries no bound for this cell");
    assert.deepEqual(store.anchors ?? [], [], "and no measurement either");
    // ...which is exactly why the cell is still schedulable: `--list` reads the store, and the
    // store never heard about this attempt.
    assert.equal((await readExceededBounds(checkout.root)).size, 0);
    // The guard's own evidence is KEPT in the work dir for the operator, on the SAME stop path a
    // footprint stop takes: samples, the hard stop, the escalation and the terminated group.
    const eventFile = path.join(checkout.workDir, "logs", "z-image-turbo-q4-mlx-watchdog.jsonl");
    const events = (await readFile(eventFile, "utf8")).trim().split("\n").map(JSON.parse);
    const hardStop = events.find((event) => event.event === "hard_stop");
    assert.ok(hardStop, "the guard recorded the stop");
    assert.equal(hardStop.reason, "runtime_at_or_above_3.0s");
    assert.equal(runtimeBudgetStopSeconds(await watchdogHardStop(eventFile)), 3, "the runner reads the guard's own spelling");
    assert.ok(events.some((event) => event.event === "sample"), "the samples behind the reported peak are kept");
    assert.ok(events.some((event) => event.event === "terminated"), "the group was terminated, not left running");
    assert.ok((await stat(stopped.log)).size > 0, "the per-anchor log is kept too");
    const log = await readFile(stopped.log, "utf8");
    // The plumbing, end to end: minutes on the runner, seconds on the guard.
    assert.match(log, /memory-calibration-watchdog\.py .*--max-runtime-seconds 3 /);
  } finally {
    delete process.env.STUB_CAPTURE_HANGS;
  }
});

// ---------------------------------------------------------------------------------------------
// sc-22738 (run 34356681566): THE RUNNER'S OWN WALL-CLOCK BACKSTOP.
//
// The budget above only ever reached a probe through `watchdogGuard`, and `guardsCapture` is
// `platform === "darwin"` because the footprint sampler is `/usr/bin/footprint`. So on the Windows
// CUDA lane every probe ran unbounded in time: `scail2_14b:bf16:candle` (85/132) started at
// 15:15:45Z, printed nothing more, and the job was cancelled 19h43m later with 47 cells unreached.
// ---------------------------------------------------------------------------------------------

test("the runner's bound is exactly the budget where no guard runs, and sits BEHIND the guard where one does", () => {
  // Unguarded: the runner IS the stop path, so the bound is the budget itself.
  assert.equal(probeTimeoutMs(165, false), 165 * 60 * 1000);
  assert.equal(probeTimeoutMs(60, false), 60 * 60 * 1000);
  // Guarded: strictly LATER than the guard's own deadline, so the guard keeps owning every stop it
  // can make — it alone can tell a wall-clock stop from a footprint stop, and only a footprint stop
  // states a bound. The margin has to clear the guard's whole escalation, not just its deadline.
  assert.equal(probeTimeoutMs(165, true), (165 * 60 + RUNNER_BACKSTOP_GRACE_SECONDS) * 1000);
  assert.ok(RUNNER_BACKSTOP_GRACE_SECONDS >= 60, "the guard's escalation and post-stop census fit inside the margin");
  for (const budgetMinutes of [0.05, 1, 60, 165]) {
    assert.ok(
      probeTimeoutMs(budgetMinutes, true) > budgetMinutes * 60 * 1000,
      `the guard's ${budgetMinutes}-minute deadline is strictly inside the runner's backstop`,
    );
    assert.ok(Number.isSafeInteger(probeTimeoutMs(budgetMinutes, false)), "a fractional budget still yields whole ms");
  }
  assert.equal(probeTimeoutMs(0.05, false), 3000);
  // A missing or non-positive budget is a defect, never an unbounded probe by omission.
  for (const bad of [0, -1, NaN, null, undefined]) {
    assert.throws(() => probeTimeoutMs(bad, false), /positive budgetMinutes/, String(bad));
  }
  assert.ok(RUNNER_STOP_GRACE_SECONDS > 0);
});

test(
  "an adapter that never answers the hardware probe is stopped too, not left to hang the walk on cell 1",
  { timeout: 60_000 },
  async () => {
    const checkout = await stubCheckout();
    // The probe runs BEFORE the guard exists -- its answer is what derives the guard's ceilings --
    // so it is the one adapter process on a cell that no guard could ever bound. Five minutes in
    // production; a fraction of a second here.
    assert.equal(ADAPTER_PROBE_TIMEOUT_SECONDS, 300);
    assert.ok(ADAPTER_PROBE_TIMEOUT_SECONDS > 0 && Number.isFinite(ADAPTER_PROBE_TIMEOUT_SECONDS));
    process.env.STUB_PROBE_HANGS = "1";
    try {
      const started = Date.now();
      await assert.rejects(
        probeAdapter([process.execPath, "stub-adapter.mjs"], { cwd: checkout.root, timeoutSeconds: 0.2 }),
        // Named as a PROBE failure, never as `runtime_budget_exceeded`: nothing was rendered, and a
        // render budget the run never reached would be the wrong sentence entirely.
        /^Error: adapter probe did not answer within 0\.2s; the probe was stopped$/,
      );
      assert.ok(Date.now() - started < 30_000, "the probe was bounded, not waited out");
    } finally {
      delete process.env.STUB_PROBE_HANGS;
    }
    // An adapter that answers normally is untouched by the bound.
    assert.deepEqual(
      await probeAdapter([process.execPath, "stub-adapter.mjs"], { cwd: checkout.root }),
      { memoryBytes: 137438953472, wiredLimitBytes: 87044670532 },
    );
  },
);

test("a stop on Windows walks the process TREE, because node's kill() would leave the adapter running", () => {
  const calls = [];
  const spawnProcess = (command, args) => { calls.push([command, ...args]); return { on: () => {} }; };
  const alive = { pid: 4242, exitCode: null, signalCode: null };
  assert.equal(stopProcessTree(alive, "SIGTERM", { platform: "win32", spawnProcess }), true);
  // /T walks the tree, /F is unconditional: a console-less child honours no graceful signal from
  // another process there, which is how `memory-candle-adapter.exe` outlived its parent.
  assert.deepEqual(calls, [["taskkill", "/PID", "4242", "/T", "/F"]]);
  stopProcessTree(alive, "SIGKILL", { platform: "win32", spawnProcess });
  assert.equal(calls.length, 2, "the escalation is the same unconditional tree kill on Windows");
  // A child that has already exited is not signalled at all — on either platform.
  for (const done of [{ pid: 1, exitCode: 0, signalCode: null }, { pid: 1, exitCode: null, signalCode: "SIGKILL" }, { pid: null }, null]) {
    assert.equal(stopProcessTree(done, "SIGTERM", { platform: "win32", spawnProcess }), false, JSON.stringify(done));
  }
  assert.equal(calls.length, 2, "nothing further was spawned");
  // POSIX: a pid that no longer exists is "nothing left to stop", not a throw on the failure path.
  assert.equal(stopProcessTree({ pid: 2 ** 30, exitCode: null, signalCode: null }, "SIGTERM", { platform: "linux" }), false);
});

test(
  "an UNGUARDED probe that outruns its budget is stopped by the runner with its whole process tree, and the walk moves to the next cell",
  // A generous ceiling on a 3-second budget: if the bound is not enforced the stub capture sleeps
  // for 600 s, and this timeout is what turns that hang into a RED test rather than a hung suite.
  { timeout: 90_000 },
  async (t) => {
    const checkout = await stubCheckout();
    const adapterPidFile = path.join(checkout.workDir, "adapter.pid");
    process.env.STUB_CAPTURE_HANGS = "1";
    process.env.STUB_CAPTURE_ADAPTER_PID_FILE = adapterPidFile;
    // If the bound is BROKEN this test times out with a 600-second capture and its adapter still
    // running, and those two would hold the whole suite open. An `after` hook runs even on a
    // timed-out test, where a `finally` does not: the abandoned async function is never unwound.
    t.after(async () => {
      for (const line of (await readFile(adapterPidFile, "utf8").catch(() => "")).split("\n")) {
        const pid = Number(line.trim());
        if (!Number.isSafeInteger(pid) || pid <= 0) continue;
        try { process.kill(pid, "SIGKILL"); } catch { /* already gone: nothing to reap */ }
      }
    });
    try {
      // `platform: "linux"` is the branch `guardsCapture` excludes — the one the candle campaign
      // takes on its Windows runner and that no Mac ever reached. The KILL mechanics stay this
      // host's real ones; only the guard/no-guard choice is overridden.
      const context = stubContext(checkout, {
        platform: "linux",
        args: { ...stubContext(checkout).args, commit: false, probeBudgetMinutes: 0.05 },
      });
      const row = {
        key: "z_image_turbo:q4:candle", physical: false, env: {},
        // Fully bound, so nothing but the runtime arm itself can be what stops a bound being
        // written: this is the arm under test, not the "no artifact binding" refusal.
        artifact: { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4" },
      };
      const started = Date.now();
      const stopped = await measureAnchor(row, context);
      const elapsed = Date.now() - started;

      assert.equal(stopped.status, "runtime_budget_exceeded", stopped.reason);
      assert.match(stopped.reason, /^runtime_budget_exceeded: the 0\.05-minute probe budget \(3s\) elapsed;/);
      // UNGUARDED: the runner's bound IS the budget, so the tree was stopped at that budget and no
      // grace-inflated figure appears anywhere in the sentence.
      assert.match(stopped.reason, /The runner's own wall-clock backstop stopped the probe's process tree at that budget\./);
      assert.doesNotMatch(stopped.reason, new RegExp(`${3 + RUNNER_BACKSTOP_GRACE_SECONDS}s`), stopped.reason);
      // No guard ran here, so no ceiling and no sampled peak may be claimed.
      assert.match(stopped.reason, /not sampled: the footprint guard is Darwin-only/);
      assert.doesNotMatch(stopped.reason, /-byte ceiling/);
      await assert.rejects(
        stat(path.join(checkout.workDir, "logs", "z-image-turbo-q4-candle-watchdog.jsonl")),
        "the Darwin-only guard did not run on this lane",
      );
      assert.doesNotMatch(await readFile(stopped.log, "utf8"), /memory-calibration-watchdog/);
      // 3 s of budget, not 600 s of stub: the bound is what ended this, with room for spawn cost.
      assert.ok(elapsed < 60_000, `the probe was stopped at its budget, not left to run (took ${elapsed}ms)`);

      // THE PART THAT MATTERS FOR THE NEXT CELL. Stopping the immediate child is not enough: the
      // process holding the GPU is the ADAPTER it spawned, and one left alive contaminates every
      // following capture's peak (`contaminatedHostHalt`). Run 34356681566's own cleanup had to
      // reap `memory-candle-adapter` as an orphan.
      const adapterPid = Number((await readFile(adapterPidFile, "utf8")).trim().split("\n")[1]);
      assert.ok(Number.isSafeInteger(adapterPid) && adapterPid > 0, "the stub adapter recorded its pid");
      let adapterAlive = true;
      for (let attempt = 0; attempt < 100 && adapterAlive; attempt += 1) {
        try { process.kill(adapterPid, 0); await new Promise((resolve) => { setTimeout(resolve, 100); }); }
        catch { adapterAlive = false; }
      }
      assert.equal(adapterAlive, false, `the adapter the probe spawned (pid ${adapterPid}) outlived the stop`);

      // ...and the walk CONTINUES. Nothing was committed, the tree is clean, no halt was raised, and
      // the very next anchor on the same context still captures — the 47 cells run 34356681566
      // never reached are the whole point.
      assert.equal(context.state.commits.length, 0, "nothing was committed");
      assert.equal(context.state.halt ?? null, null, "a stopped cell is not a stopped walk");
      assert.equal((await checkout.git("status", "--porcelain")).stdout, "", "the tree is clean for the next anchor");
      delete process.env.STUB_CAPTURE_HANGS;
      const next = await measureAnchor(
        { key: "z_image_turbo:q4:mlx", physical: false, env: {} },
        stubContext(checkout, { platform: "linux", args: { ...stubContext(checkout).args, commit: false } }),
      );
      assert.equal(next.status, "captured", next.reason);
    } finally {
      delete process.env.STUB_CAPTURE_HANGS;
      delete process.env.STUB_CAPTURE_ADAPTER_PID_FILE;
    }
  },
);

// ---------------------------------------------------------------------------------------------
// sc-22738 review: THE GUARDED HALF OF THE SAME BACKSTOP.
//
// The test above drives the lane with no guard on it. The Darwin lane HAS one, and there the
// runner's bound is the budget plus `RUNNER_BACKSTOP_GRACE_SECONDS` — so it can only ever fire when
// the guard FAILED to stop the group, which no working guard does. Nothing therefore exercised the
// guarded spawn's own `timeoutMs`: dropping it from that call site left the whole suite green.
//
// HOW THIS DRIVES IT WITHOUT WAITING OUT THE GRACE. The node side runs on `t.mock.timers`, the
// same idea as the watchdog's `QuantizedClock` (#2798): real processes, real signals, real event
// log, virtual READINGS of the clock the runner schedules against. The guard is real and is given a
// 60-second deadline it never reaches, so it cannot be what ends this probe — a guard that
// swallows its own stop — and the runner's 180-second bound is ticked to one millisecond short (it
// must NOT fire: that pins the grace, since the unguarded value would already have fired) and then
// over.
// ---------------------------------------------------------------------------------------------

/** Poll `condition` on the REAL clock — captured before `mock.timers` replaces the global. */
async function untilReal(condition, { realSetTimeout, timeoutMs = 20_000, what }) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    if (await condition()) return;
    if (Date.now() > deadline) assert.fail(`timed out after ${timeoutMs}ms waiting for ${what}`);
    await new Promise((resolve) => { realSetTimeout(resolve, 100); });
  }
}

test(
  "the runner's backstop is wired into the GUARDED spawn too, and stops the tree when the guard does not",
  { skip: process.platform !== "darwin" && "the footprint guard is Darwin-only", timeout: 90_000 },
  async (t) => {
    const checkout = await stubCheckout();
    const adapterPidFile = path.join(checkout.workDir, "guarded-adapter.pid");
    const eventFile = path.join(checkout.workDir, "logs", "z-image-turbo-q4-mlx-watchdog.jsonl");
    // The REAL setTimeout, captured before the mock replaces the global: every wait below is real
    // wall clock, and only the runner's own scheduling is virtual.
    const realSetTimeout = globalThis.setTimeout;
    process.env.STUB_CAPTURE_HANGS = "1";
    process.env.STUB_CAPTURE_ADAPTER_PID_FILE = adapterPidFile;
    // Runs even when the test times out, where a `finally` would not: a broken bound leaves a
    // 600-second stub and its adapter holding the suite open.
    t.after(async () => {
      t.mock.timers.reset();
      delete process.env.STUB_CAPTURE_HANGS;
      delete process.env.STUB_CAPTURE_ADAPTER_PID_FILE;
      for (const line of (await readFile(adapterPidFile, "utf8").catch(() => "")).split("\n")) {
        const pid = Number(line.trim());
        if (!Number.isSafeInteger(pid) || pid <= 0) continue;
        try { process.kill(pid, "SIGKILL"); } catch { /* already reaped */ }
      }
    });

    const budgetMinutes = 1;
    const bound = probeTimeoutMs(budgetMinutes, true);
    assert.equal(bound, (60 + RUNNER_BACKSTOP_GRACE_SECONDS) * 1000, "the guarded bound is the budget plus the grace");
    const context = stubContext(checkout, {
      platform: "darwin",
      // Through the flag's own parser, so the per-lane spelling reaches a real spawn rather than
      // only a unit test of the parser.
      args: { ...stubContext(checkout).args, commit: false, probeBudgetMinutes: parseProbeBudgetMinutes("image=1") },
    });
    const row = {
      key: "z_image_turbo:q4:mlx", physical: false, env: {},
      // Fully bound, so the "no artifact binding" refusal is not what this test is really watching.
      artifact: { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4" },
    };

    t.mock.timers.enable({ apis: ["setTimeout"] });
    const pending = measureAnchor(row, context);
    let settled = null;
    pending.then((value) => { settled = value; }, (error) => { settled = error; });

    // The guard is REAL and is sampling: this is the Darwin branch, not a stand-in for it.
    await untilReal(
      async () => (await readFile(eventFile, "utf8").catch(() => "")).includes('"event": "sample"')
        || (await readFile(eventFile, "utf8").catch(() => "")).includes('"event":"sample"'),
      { realSetTimeout, what: "the footprint guard's first sample" },
    );
    // The stub reaches its hang only after the guard's completion GO (sc-26246), which follows that
    // first sample: wait until the adapter it stands in for actually exists before stopping it.
    await untilReal(
      async () => (await readFile(adapterPidFile, "utf8").catch(() => "")).trim().split("\n").length === 2,
      { realSetTimeout, what: "the stub capture's adapter" },
    );

    // ONE MILLISECOND SHORT. The unguarded bound (60,000 ms) and the guard's own deadline are both
    // long past at this point, so anything but the guarded value would have ended the probe here.
    t.mock.timers.tick(bound - 1);
    await new Promise((resolve) => { realSetTimeout(resolve, 250); });
    assert.equal(settled, null, `the guarded bound fired before ${bound}ms: ${JSON.stringify(settled)}`);
    t.mock.timers.tick(1);

    const stopped = await pending;
    t.mock.timers.reset();

    assert.equal(stopped.status, "runtime_budget_exceeded", stopped.reason);
    // sc-22738 review, THE SENTENCE THAT CONTRADICTED ITSELF: the budget's seconds are the budget's,
    // and the backstop's own later deadline is named as itself.
    assert.match(stopped.reason, /^runtime_budget_exceeded: the 1-minute probe budget \(60s\) elapsed;/, stopped.reason);
    assert.match(
      stopped.reason,
      new RegExp(`backstop stopped the probe's process tree at ${bound / 1000}s, ${RUNNER_BACKSTOP_GRACE_SECONDS}s past the guard's own deadline: the guard did not stop the group\\.`),
      stopped.reason,
    );
    // The `guarded: true` arm of the stop handler: the guard's sampled peak, and the ceiling its
    // ceilings were derived from — neither of which the unguarded lane may claim.
    assert.match(stopped.reason, /peak physical footprint \d+ bytes over \d+ sample\(s\) against the 94822600832-byte ceiling/, stopped.reason);
    assert.match(stopped.reason, /no bound was recorded and this cell stays runnable/, stopped.reason);

    // The guard really ran, on this probe's own budget: minutes on the runner, seconds on the guard.
    const log = await readFile(stopped.log, "utf8");
    assert.match(log, /memory-calibration-watchdog\.py .*--max-runtime-seconds 60 /);
    assert.match(log, /RUNNER STOP: 180s wall-clock budget elapsed; stopping the probe's process tree/);

    // WHAT THE EVENT LOG SAYS, AND WHAT IT MUST NOT BE TURNED INTO. The guard never reached its own
    // deadline, so there is no footprint stop and no runtime stop in it — the only `hard_stop` is
    // the one the RUNNER's own SIGTERM caused, and reading that as a measured bound would file the
    // runner's kill in the store as a fact about the model.
    const events = (await readFile(eventFile, "utf8")).trim().split("\n").map((line) => JSON.parse(line));
    assert.ok(events.some((event) => event.event === "sample"), "the guard sampled this probe");
    const stops = events.filter((event) => event.event === "hard_stop").map((event) => event.reason);
    assert.deepEqual(stops, ["monitor_signal_SIGTERM"], JSON.stringify(stops));
    assert.equal(measuredFootprintBound(await watchdogHardStop(eventFile)), false, "the runner's own kill is not a bound");
    assert.equal(runtimeBudgetStopSeconds(await watchdogHardStop(eventFile)), null, "and it is not the guard's runtime stop either");

    // The TREE, on the guarded lane as well: the adapter the capture spawned is dead.
    const adapterPid = Number((await readFile(adapterPidFile, "utf8")).trim().split("\n")[1]);
    assert.ok(Number.isSafeInteger(adapterPid) && adapterPid > 0, "the stub adapter recorded its pid");
    await untilReal(
      async () => { try { process.kill(adapterPid, 0); return false; } catch { return true; } },
      { realSetTimeout, what: `the adapter (pid ${adapterPid}) to be reaped` },
    );

    assert.equal(context.state.commits.length, 0, "nothing was committed");
    assert.equal(context.state.halt ?? null, null, "a stopped cell is not a stopped walk");
    assert.equal((await checkout.git("status", "--porcelain")).stdout, "", "the tree is clean for the next anchor");
  },
);

test("the runner's own kill and the guard's measured bound are told apart by the SPELLING the harness accepts", async () => {
  const stream = (reason) => [
    JSON.stringify({ event: "sample", physicalFootprintBytes: 94_822_600_833 }),
    JSON.stringify({ event: "hard_stop", reason }),
    "",
  ].join("\n");
  const footprint = "physical_footprint_at_or_above_94822600832:observed_94822600833";
  // The runner's predicate and the harness's parser are two copies of one rule — only a footprint
  // stop states a lower bound — in two files that agree by STRING and nothing else. Drive both.
  assert.equal(measuredFootprintBound(`watchdog hard stop: ${footprint}`), true);
  assert.equal(parseWatchdogHardStop(stream(footprint)).ceilingBytes, 94_822_600_832);
  for (const other of [
    // The one the runner CAUSES: `stopProcessTree` SIGTERMs the guard, and the guard writes this on
    // its way out. A looser predicate would feed the runner's own kill to `record-exceeded`.
    "monitor_signal_SIGTERM",
    "runtime_at_or_above_9900.0s",
    "telemetry_lost:TimeoutError:x",
    "monitor_failure:RuntimeError:x",
    "memory_free_at_or_below_2147483648",
  ]) {
    assert.equal(measuredFootprintBound(`watchdog hard stop: ${other}`), false, other);
    assert.throws(() => parseWatchdogHardStop(stream(other)), /is not a physical-footprint stop/, other);
  }
  for (const nothing of [null, undefined, "", "watchdog hard stop: physical_footprint_at_or_above_1", "physical_footprint_at_or_above_1:observed_2"]) {
    assert.equal(measuredFootprintBound(nothing), false, String(nothing));
  }
  assert.ok(FOOTPRINT_BOUND_STOP_PATTERN.test("watchdog hard stop: physical_footprint_at_or_above_1:observed_2"));

  // The harness's note about what the RUNNER does with a wall-clock stop is a cross-file claim, and
  // it went stale the moment `runtime_budget_exceeded` replaced `capture_failed` (sc-22738 review).
  // Bind it to the status this file really returns, so the next rename cannot leave it lying.
  const harness = await readFile(path.join(ROOT, "scripts/memory-calibration-harness.mjs"), "utf8");
  const at = harness.indexOf("the SECOND guard against a false lower bound");
  assert.ok(at > -1, "the harness's note about the runner was located");
  const note = harness.slice(at, harness.indexOf("*/", at));
  assert.match(note, /returns `runtime_budget_exceeded` for a wall-clock stop/, note);
  assert.doesNotMatch(note, /capture_failed/, "the runner has not reported a wall-clock stop that way since sc-22738");
});

test(
  "a bound the guard MEASURED before the reap wedged survives the runner's backstop and is committed",
  { skip: process.platform !== "darwin" && "the footprint guard is Darwin-only", timeout: 90_000 },
  async (t) => {
    // sc-22738 review. The runner used to return on `error.timedOut` BEFORE reading the guard's
    // event log, so a `physical_footprint_at_or_above_…:observed_…` written at minute 100 of a
    // 165-minute budget — the line that becomes `committed_exceeded` — was thrown away and the cell
    // reported `runtime_budget_exceeded`, recording NOTHING. The guard here has written its bound
    // and then wedged; the runner's backstop is what ends the probe.
    const checkout = await stubCheckout();
    const tierRoot = await mkdtemp(path.join(tmpdir(), "catalog-tier-"));
    await writeFile(path.join(tierRoot, "w.safetensors"), "weights");
    process.env.GIT_AUTHOR_NAME = process.env.GIT_COMMITTER_NAME = "t";
    process.env.GIT_AUTHOR_EMAIL = process.env.GIT_COMMITTER_EMAIL = "t@t";
    const eventFile = path.join(checkout.workDir, "logs", "z-image-turbo-q4-mlx-watchdog.jsonl");
    const adapterPidFile = path.join(checkout.workDir, "wedged-adapter.pid");
    const realSetTimeout = globalThis.setTimeout;
    process.env.STUB_CAPTURE_HANGS = "1";
    process.env.STUB_CAPTURE_ADAPTER_PID_FILE = adapterPidFile;
    process.env.STUB_CAPTURE_WATCHDOG_HARD_STOP = eventFile;
    t.after(async () => {
      t.mock.timers.reset();
      delete process.env.STUB_CAPTURE_HANGS;
      delete process.env.STUB_CAPTURE_ADAPTER_PID_FILE;
      delete process.env.STUB_CAPTURE_WATCHDOG_HARD_STOP;
      for (const line of (await readFile(adapterPidFile, "utf8").catch(() => "")).split("\n")) {
        const pid = Number(line.trim());
        if (!Number.isSafeInteger(pid) || pid <= 0) continue;
        try { process.kill(pid, "SIGKILL"); } catch { /* already reaped */ }
      }
    });

    const context = stubContext(checkout, {
      platform: "darwin",
      args: { ...stubContext(checkout).args, probeBudgetMinutes: parseProbeBudgetMinutes("image=1") },
    });
    const row = {
      key: "z_image_turbo:q4:mlx", physical: false, tierRoot,
      env: { SCENEWORKS_Z_IMAGE_ROOT: tierRoot },
      artifact: { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4" },
    };

    t.mock.timers.enable({ apis: ["setTimeout"] });
    const pending = measureAnchor(row, context);
    await untilReal(
      async () => (await readFile(eventFile, "utf8").catch(() => "")).includes("physical_footprint_at_or_above_94822600832"),
      { realSetTimeout, what: "the guard's measured bound to reach its event log" },
    );
    t.mock.timers.tick(probeTimeoutMs(1, true));
    const stopped = await pending;
    t.mock.timers.reset();

    // THE POINT: the bound is recorded, not discarded, and the runner's stop is not what the cell
    // reports — a `runtime_budget_exceeded` here would leave the cell `runnable` with the store
    // carrying no trace of a footprint the host could not hold.
    assert.equal(stopped.status, "committed_exceeded", stopped.reason);
    assert.equal(stopped.reason, null, stopped.reason);
    assert.equal(context.state.commits.length, 1, "the measured bound is one commit, like an anchor");
    assert.equal(context.state.halt ?? null, null);
    const { stdout: shown } = await checkout.git("show", "--stat", "--format=%s%n%b", "HEAD");
    assert.match(shown, /chore\(sc-stub\): record the z_image_turbo:q4:mlx footprint hard stop as a measured bound/);
    assert.match(shown, /watchdog hard stop: physical_footprint_at_or_above_94822600832:observed_94822600833/);
    const bundle = JSON.parse(await readFile(
      path.join(checkout.root, "docs/calibration/sc-stub/z-image-turbo-q4-mlx-exceeded-evidence.json"), "utf8",
    ));
    assert.equal(bundle.exceededBounds[0].ceilingBytes, 94_822_600_832);
    assert.equal(bundle.exceededBounds[0].observedFootprintBytes, 94_822_600_833);
    assert.equal((await checkout.git("status", "--porcelain")).stdout, "", "the tree is clean for the next anchor");

    // The runner's OWN kill is in the same log, AFTER the bound — and the first hard stop is the one
    // that speaks, so the SIGTERM the backstop sent can never overwrite the measurement.
    const stops = (await readFile(eventFile, "utf8")).trim().split("\n")
      .map((line) => JSON.parse(line)).filter((event) => event.event === "hard_stop").map((event) => event.reason);
    assert.equal(stops[0], "physical_footprint_at_or_above_94822600832:observed_94822600833", JSON.stringify(stops));
    assert.ok(stops.includes("monitor_signal_SIGTERM"), `the runner stopped the tree: ${JSON.stringify(stops)}`);
    assert.equal(await watchdogHardStop(eventFile), "watchdog hard stop: physical_footprint_at_or_above_94822600832:observed_94822600833");
  },
);

// ---------------------------------------------------------------------------------------------
// sc-22738: a PROCESS-SCOPED Metal refusal, the second way a run ends having measured a bound.
// ---------------------------------------------------------------------------------------------

test("a Metal submissions-ignored refusal is COMMITTED as a measured bound at the wired limit", { skip: process.platform !== "darwin" && "the footprint sampler is Darwin-only" }, async () => {
  const checkout = await stubCheckout();
  const tierRoot = await mkdtemp(path.join(tmpdir(), "catalog-tier-"));
  await writeFile(path.join(tierRoot, "w.safetensors"), "weights");
  process.env.GIT_AUTHOR_NAME = process.env.GIT_COMMITTER_NAME = "t";
  process.env.GIT_AUTHOR_EMAIL = process.env.GIT_COMMITTER_EMAIL = "t@t";
  // NO hard stop: the guard's ceiling stays where the incident puts it, so the only thing that ends
  // this capture is the adapter's own refusal — exactly the flux2_dev:bf16:mlx shape.
  process.env.STUB_CAPTURE_METAL_REFUSAL = "1";
  try {
    const row = {
      key: "z_image_turbo:q4:mlx", physical: false, tierRoot,
      env: { SCENEWORKS_Z_IMAGE_ROOT: tierRoot },
      artifact: { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4" },
    };
    const context = stubContext(checkout);
    const refused = await measureAnchor(row, context);
    // THE defect: a refusal the guard never saw used to be an ordinary `capture_failed`, so the
    // store kept no trace and production kept admitting the request Metal had just refused.
    assert.equal(refused.status, "committed_exceeded", refused.reason);
    assert.equal(context.state.commits.length, 1, "the refusal is one commit, like an anchor");
    assert.equal(context.state.halt, null, "one refusal is process-scoped and does not stop the walk");
    assert.equal((await checkout.git("status", "--porcelain")).stdout, "");
    const { stdout: shown } = await checkout.git("show", "--stat", "--format=%s%n%b", "HEAD");
    assert.match(shown, /chore\(sc-stub\): record the z_image_turbo:q4:mlx Metal refusal as a measured bound/);
    assert.ok(shown.includes(METAL_REFUSAL), "the commit body names the refusal, not a watchdog stop");
    const bundle = JSON.parse(await readFile(
      path.join(checkout.root, "docs/calibration/sc-stub/z-image-turbo-q4-mlx-exceeded-evidence.json"), "utf8",
    ));
    const [bound] = bundle.exceededBounds;
    // The figures the runner's witnesses produced: the sampler's PEAK, and the wired limit its own
    // probe read (87,044,670,532 on the stub, this host's figure).
    assert.match(bound.reason, /^metal_submissions_ignored:observed_\d+:wired_limit_87044670532$/);
    assert.ok(bound.observedFootprintBytes > 0);
    assert.equal(
      bound.ceilingBytes, bound.observedFootprintBytes,
      "no guard fired, so the highest line the run is witnessed to have crossed is its own peak",
    );
    assert.equal(Number(/observed_(\d+)/.exec(bound.reason)[1]), bound.observedFootprintBytes);
    // The refusal's witness is written where the harness can re-read and hash it.
    const stderr = await readFile(path.join(checkout.workDir, "logs", "z-image-turbo-q4-mlx-provider-stderr.txt"), "utf8");
    assert.match(stderr, /00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored/);
  } finally {
    delete process.env.STUB_CAPTURE_METAL_REFUSAL;
  }
});

test("artifactUnsupported matches the production loader's refusal line and NOTHING else", () => {
  const wan = [
    "GPU-view coherence retries during this render: mlx_gen=0 mlx_llm=0 (sc-22414)",
    "load real wan2_2_i2v_14b q4 provider: unsupported: /hub/q4/high_noise_model.safetensors packed head.head lacks scales",
  ].join("\n");
  assert.deepEqual(artifactUnsupported(wan), {
    provider: "wan2_2_i2v_14b",
    tier: "q4",
    reason: "/hub/q4/high_noise_model.safetensors packed head.head lacks scales",
  });
  // The TI2V-5B shape, all three tiers, and the reason is carried whole.
  for (const tier of ["bf16", "q4", "q8"]) {
    const ti2v = `load real wan2_2_ti2v_5b ${tier} provider: unsupported: wan2_2_ti2v_5b: config.json is not the complete canonical dense Wan2.2 TI2V-5B configuration`;
    assert.deepEqual(artifactUnsupported(ti2v), {
      provider: "wan2_2_ti2v_5b",
      tier,
      reason: "wan2_2_ti2v_5b: config.json is not the complete canonical dense Wan2.2 TI2V-5B configuration",
    });
  }
  // NOT this: only `Unsupported` is the engine declining a surface it understands. Anything else
  // that went wrong during a load stays an ordinary failure.
  assert.equal(artifactUnsupported("load real wan2_2_ti2v_5b bf16 provider: No such file or directory (os error 2)"), null);
  assert.equal(artifactUnsupported("Error: memory-strategy provider adapter: mint the wan2_2_i2v_14b request receipt: unsupported: x"), null);
  assert.equal(artifactUnsupported("[METAL] Command buffer execution failed: Ignored (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)"), null);
  assert.equal(artifactUnsupported(""), null);
  assert.equal(artifactUnsupported(undefined), null);
});

test("the runbook's outcome table carries the pinned-artifact refusal and its two open rehosts", async () => {
  const runbook = await readFile(path.join(ROOT, "docs/calibration-runbook.md"), "utf8");
  assert.match(runbook, /\| `artifact_unsupported` \|/, "the outcome table names the status");
  assert.ok(runbook.includes(ARTIFACT_UNSUPPORTED), "the runbook quotes the constant, so the two cannot drift");
  // The note for the artifact owner: repo, revision, and the file/key each refusal names.
  for (const cited of [
    "SceneWorks/wan2.2-i2v-a14b-mlx",
    "c6c78617",
    "head.head",
    "SceneWorks/wan2.2-ti2v-5b-mlx",
    "bb1b0552",
    "max_area",
  ]) {
    assert.ok(runbook.includes(cited), `the open-rehost note must name ${cited}`);
  }
});

test("a pinned-artifact loader refusal is its OWN outcome: named, uncommitted, and not a walk failure", { skip: process.platform !== "darwin" && "the footprint sampler is Darwin-only" }, async () => {
  const checkout = await stubCheckout();
  const tierRoot = await mkdtemp(path.join(tmpdir(), "catalog-tier-"));
  await writeFile(path.join(tierRoot, "w.safetensors"), "weights");
  process.env.STUB_CAPTURE_ARTIFACT_UNSUPPORTED = "1";
  try {
    const context = stubContext(checkout);
    const refused = await measureAnchor({
      key: "z_image_turbo:q4:mlx", physical: false, tierRoot,
      env: { SCENEWORKS_Z_IMAGE_ROOT: tierRoot },
      // An artifact binding is present, which is precisely what would have made a Metal refusal a
      // BOUND: this outcome must be chosen anyway, because nothing was measured.
      artifact: { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4" },
    }, context);
    assert.equal(refused.status, "artifact_unsupported", refused.reason);
    // The row carries the ENGINE's own sentence, not a generic bucket and not the sc-22414 line
    // that `failureReason` would have quoted before the classification existed.
    assert.equal(
      refused.reason,
      "wan2_2_i2v_14b q4: /hub/q4/high_noise_model.safetensors packed head.head lacks scales",
    );
    assert.equal(context.state.commits.length, 0, "a load that never completed records nothing");
    assert.equal(context.state.halt, null);
    assert.equal(context.state.metalRefusedLast, null, "this is not a Metal refusal and must not arm the wedged-host counter");
    assert.equal((await checkout.git("status", "--porcelain")).stdout, "", "the store and matrix are untouched");
  } finally {
    delete process.env.STUB_CAPTURE_ARTIFACT_UNSUPPORTED;
  }
});

test("a capture that fails WITHOUT the refusal signature is still a capture_failed, never a bound", { skip: process.platform !== "darwin" && "the footprint sampler is Darwin-only" }, async () => {
  const checkout = await stubCheckout();
  process.env.STUB_CAPTURE_FAILS = "1";
  try {
    const context = stubContext(checkout);
    const failed = await measureAnchor({
      key: "z_image_turbo:q4:mlx", physical: false, env: {},
      artifact: { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4" },
    }, context);
    // The discrimination this story turns on, stated as its own case: an artifact-bound row that
    // fails is NOT thereby a bound. Only the signature makes it one.
    assert.equal(failed.status, "capture_failed");
    assert.equal(failed.reason, "Error: stub capture refused");
    assert.equal(context.state.commits.length, 0);
    assert.equal(context.state.metalRefusedLast, null, "a non-refusal clears the consecutive-refusal flag");
    assert.equal((await checkout.git("status", "--porcelain")).stdout, "");
  } finally {
    delete process.env.STUB_CAPTURE_FAILS;
  }
});

test("two consecutive Metal refusals are a WEDGED HOST: the walk halts naming the reboot instead of recording a second bound", { skip: process.platform !== "darwin" && "the footprint sampler is Darwin-only" }, async () => {
  const checkout = await stubCheckout();
  const tierRoot = await mkdtemp(path.join(tmpdir(), "catalog-tier-"));
  await writeFile(path.join(tierRoot, "w.safetensors"), "weights");
  process.env.GIT_AUTHOR_NAME = process.env.GIT_COMMITTER_NAME = "t";
  process.env.GIT_AUTHOR_EMAIL = process.env.GIT_COMMITTER_EMAIL = "t@t";
  process.env.STUB_CAPTURE_METAL_REFUSAL = "1";
  try {
    const context = stubContext(checkout);
    const artifact = { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4" };
    const first = await measureAnchor(
      { key: "z_image_turbo:q4:mlx", physical: false, tierRoot, env: {}, artifact }, context,
    );
    assert.equal(first.status, "committed_exceeded", first.reason);
    assert.equal(context.state.metalRefusedLast, "z_image_turbo:q4:mlx");
    const second = await measureAnchor(
      { key: "z_image_turbo:bf16:mlx", physical: false, tierRoot, env: {}, artifact }, context,
    );
    // `SubmissionsIgnored` has two scopes. The first refusal was the process's; a second in a row
    // is the GPU's, and every remaining anchor would otherwise "measure" a bound about the driver.
    assert.equal(second.status, "capture_failed", second.reason);
    assert.match(second.reason, /halting the walk/);
    assert.equal(context.state.commits.length, 1, "no second bound was recorded");
    assert.ok(context.state.halt, "the walk is halted");
    assert.match(context.state.halt, /REBOOT/i, "the halt names the reboot the host needs");
    assert.match(context.state.halt, /z_image_turbo:q4:mlx and then z_image_turbo:bf16:mlx/);
    assert.equal((await checkout.git("status", "--porcelain")).stdout, "");
  } finally {
    delete process.env.STUB_CAPTURE_METAL_REFUSAL;
  }
});

test("a refusal on a no-commit run surfaces as `exceeded` naming the Metal refusal, tree left clean", { skip: process.platform !== "darwin" && "the footprint sampler is Darwin-only" }, async () => {
  const checkout = await stubCheckout();
  const context = stubContext(checkout, { args: { ...stubContext(checkout).args, commit: false } });
  process.env.STUB_CAPTURE_METAL_REFUSAL = "1";
  try {
    const refused = await measureAnchor({
      key: "z_image_turbo:q4:mlx", physical: false, env: {},
      artifact: { repository: "SceneWorks/z-image-turbo-mlx", resolvedRevision: REVISION, variant: "q4" },
    }, context);
    assert.equal(refused.status, "exceeded");
    assert.equal(refused.reason, METAL_REFUSAL);
    assert.equal((await checkout.git("status", "--porcelain")).stdout, "");
  } finally {
    delete process.env.STUB_CAPTURE_METAL_REFUSAL;
  }
});

// ---------------------------------------------------------------------------------------------
// sc-22738: `--download-missing` fetches the pinned snapshots a weights_missing anchor needs
// ---------------------------------------------------------------------------------------------
//
// The campaign runs on boxes that do not hold the whole catalog, and downloading a missing snapshot
// on the Windows box beats copying it off the Mac's SSD. These tests drive the fetch through a STUB
// `hf` on PATH that writes the hub layout the real CLI writes, so they prove the wiring — which
// anchors are fetched, where they land, what argv the CLI is handed, and what a failure does — with
// no network and no weights.

// The stub is a shebang script, which the runner resolves off PATH only where a shebang is honoured;
// spawn() on Windows does no PATHEXT resolution, so the three PATH-driven tests below are macOS/Linux.
// Nothing lane-specific is being tested in them — the wiring is the same on either box — and the
// pure functions (`anchorDownloadTargets`, `hfDownloadArgv`, `tierDownloadRows`) run everywhere.
const skipWithoutShebang = process.platform === "win32" && "the stub CLI is a shebang script on PATH";

/** A stub `hf` on PATH: appends its argv to $STUB_HF_LOG and creates the snapshot it was asked for. */
async function stubHuggingFaceCli({ fail = false, noop = false } = {}) {
  const dir = await mkdtemp(path.join(tmpdir(), "catalog-hf-cli-"));
  const log = path.join(dir, "invocations.txt");
  // SW-6138: `noop` is huggingface_hub's offline fallback: the Hub API call failed, the revision is
  // a commit hash and a local snapshot folder exists, so the CLI returns it and exits 0 having
  // fetched nothing.
  const body = noop ? "process.exit(0);" : fail
    ? 'process.stderr.write("stub refusal: 401 Client Error\\n");\nprocess.exit(1);'
    : [
      'const repo = argv[1];',
      'const revision = argv[argv.indexOf("--revision") + 1];',
      'const cacheDir = argv[argv.indexOf("--cache-dir") + 1];',
      'const includes = argv.flatMap((a, i) => (a === "--include" ? [argv[i + 1]] : []));',
      'const snapshot = path.join(cacheDir, "models--" + repo.split("/").join("--"), "snapshots", revision);',
      // The real CLI materialises whatever the globs select; the stub materialises each glob's own
      // directory prefix, which is what `classifyAnchor` probes for.
      'for (const glob of includes.length > 0 ? includes : ["."]) {',
      '  const directory = glob.includes("/") ? glob.slice(0, glob.lastIndexOf("/")) : ".";',
      '  fs.mkdirSync(path.join(snapshot, directory), { recursive: true });',
      // sc-22738: and a FILE in it. `hf download --include q4/*` materialises weights, and an
      // empty `q4/` is now its own host condition (`EMPTY_SNAPSHOT_PREFIX`) rather than a staged
      // root — a stub that created only the directory was asserting the wrong outcome.
      `  const validSafetensors = Buffer.from(${JSON.stringify(tinySafetensors().toString("base64"))}, "base64");`,
      '  fs.writeFileSync(path.join(snapshot, directory, "weights.safetensors"), validSafetensors);',
      // SW-6138: a literal (wildcard-free) glob names one file, and the CLI lands exactly that file.
      '  if (glob !== "." && !/[*?[]/.test(glob)) fs.writeFileSync(path.join(snapshot, glob), glob.endsWith(".safetensors") ? validSafetensors : "{}");',
      '}',
      'fs.writeFileSync(path.join(snapshot, "config.json"), "{}");',
      // `refs/` is written exactly as the hub CLI writes it: not at all for a 40-hex revision.
      'fs.mkdirSync(path.join(cacheDir, "models--" + repo.split("/").join("--"), "blobs"), { recursive: true });',
    ].join("\n");
  const script = [
    "#!/usr/bin/env node",
    'const fs = require("node:fs");',
    'const path = require("node:path");',
    "const argv = process.argv.slice(2);",
    // sc-22738: `firstAvailableHfCli` probes with `--version` before any fetch, so the runner can
    // say ONCE and loudly that this box has no hub CLI instead of leaving N identical ENOENTs in a
    // multi-hour log. A probe is not a download: it answers and is deliberately NOT logged, so the
    // invocation assertions below still count fetches.
    'if (argv[0] === "--version") { process.stdout.write("stub 1.0\\n"); process.exit(0); }',
    'fs.appendFileSync(process.env.STUB_HF_LOG, JSON.stringify(argv) + "\\n");',
    body,
    "",
  ].join("\n");
  const binary = path.join(dir, HF_CLI_CANDIDATES[0]);
  await writeFile(binary, script, { mode: 0o755 });
  return {
    dir,
    log,
    invocations: async () => (await readFile(log, "utf8").catch(() => ""))
      .split("\n").filter(Boolean).map((line) => JSON.parse(line)),
  };
}

/** Run `body` with the stub CLI first on PATH and $STUB_HF_LOG pointed at its log. */
async function withStubCli(stub, body) {
  const originalPath = process.env.PATH;
  const originalLog = process.env.STUB_HF_LOG;
  process.env.PATH = `${stub.dir}${path.delimiter}${originalPath}`;
  process.env.STUB_HF_LOG = stub.log;
  try {
    return await body();
  } finally {
    process.env.PATH = originalPath;
    if (originalLog === undefined) delete process.env.STUB_HF_LOG;
    else process.env.STUB_HF_LOG = originalLog;
  }
}

/**
 * A checkout-shaped directory `planRun` can read: one plan anchor per key, a manifest carrying the
 * families' own repositories, and the two closure declarations the classifier consults.
 */
async function fakePlanRoot(anchors, models) {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-root-"));
  await mkdir(path.join(root, "config", "manifests", "registry"), { recursive: true });
  await writeFile(path.join(root, "config", "memory-calibration-plan.json"), JSON.stringify({ anchors }));
  await writeFile(path.join(root, "config", "manifests", "builtin.models.jsonc"), JSON.stringify({ models }));
  await writeFile(path.join(root, "config", "manifests", "registry", "evidence.json"), "{}");
  const lanes = Object.keys(anchors).map((key) => {
    const parts = anchorParts(key);
    return `${parts.modelId}:${parts.backend}`;
  });
  const providers = Object.entries(anchors).map(([key, planned]) => `${anchorParts(key).backend}:${planned.provider}`);
  await writeFile(
    path.join(root, "config", "anchor-loader-closures.json"),
    JSON.stringify({ models: Object.fromEntries(lanes.map((lane) => [lane, { digest: "d".repeat(64) }])) }),
  );
  await writeFile(
    path.join(root, "config", "inference-provider-closures.json"),
    JSON.stringify({ providers: Object.fromEntries(providers.map((provider) => [provider, {}])) }),
  );
  return root;
}

function downloadFixture() {
  return {
    anchors: {
      "qwen_image:q4:mlx": { provider: "qwen_image" },
      "z_image_turbo:q4:mlx": { provider: "z_image_turbo" },
    },
    models: [
      {
        id: "qwen_image",
        downloads: [{
          repo: PROVIDER_FAMILIES.qwen_image.repo, revision: DOWNLOAD_REVISION, variant: "q4",
          files: ["q4/*"], estimatedSizeBytes: 4321,
        }],
      },
      {
        id: "z_image_turbo",
        downloads: [{
          repo: PROVIDER_FAMILIES.z_image_turbo.repo, revision: DOWNLOAD_REVISION, variant: "q4",
          files: ["q4/*"],
        }],
      },
    ],
  };
}

test("a download target names the family's repository, the PINNED revision and the manifest's globs", () => {
  const { models } = downloadFixture();
  const row = { key: "qwen_image:q4:mlx", modelId: "qwen_image", tier: "q4", backend: "mlx", provider: "qwen_image" };
  const { targets, unfetchable } = anchorDownloadTargets(row, models, { platform: "macos" });
  assert.deepEqual(unfetchable, []);
  assert.equal(targets.length, 1);
  assert.equal(targets[0].repo, PROVIDER_FAMILIES.qwen_image.repo);
  assert.equal(targets[0].revision, DOWNLOAD_REVISION);
  assert.deepEqual(targets[0].include, ["q4/*"]);
  assert.equal(targets[0].estimatedBytes, 4321);

  // THE MUTATION TARGET. `--revision` is the pinned revision, always: a fetch that resolved `main`
  // would land whatever the branch points at rather than the artifact the anchor prices — and
  // pinning a manifest download removes `refs/main` from the mirror in the first place.
  const argvs = hfDownloadArgvs(targets[0], "/hub");
  assert.equal(argvs.length, 1, "one glob, one invocation");
  const argv = argvs[0];
  assert.deepEqual(argv, [
    "download", PROVIDER_FAMILIES.qwen_image.repo, "--revision", DOWNLOAD_REVISION,
    "--include", "q4/*", "--exclude", "*/.*", "--exclude", ".*", "--cache-dir", "/hub",
  ]);
  assert.equal(argv[argv.indexOf("--revision") + 1], DOWNLOAD_REVISION, "the pinned revision is passed, never main");
  assert.ok(!argv.includes("main"));
  // The single-glob builder is the same argv, and `null` is "the whole snapshot".
  assert.deepEqual(hfDownloadArgv(targets[0], "/hub", "q4/*"), argv);
  assert.ok(!hfDownloadArgv(targets[0], "/hub").includes("--include"));
});

// sc-22738 — THE DEFECT THAT COST 19 CELLS ON RUN 34356681566, and the reason it survived a green
// suite: the stub CLI below parses a repeated `--include` the way the MODERN `hf` does (append),
// while the `huggingface-cli` spelling it superseded parses it with argparse `nargs="*"` and keeps
// only the LAST occurrence. Every multi-glob target therefore fetched exactly one glob on a runner
// carrying the older spelling, and the stub could never see it. The invariant is now a property of
// the ARGV rather than of the CLI's grammar: no invocation carries more than one `--include`, so
// both grammars read the same thing.
test("a multi-glob target is one invocation PER GLOB: no argv ever carries two --include flags", () => {
  const target = {
    label: "components snapshot", repo: "SceneWorks/Mage-Flow-Components-mlx", revision: DOWNLOAD_REVISION,
    include: ["bf16/text_encoder/*", "bf16/vae/*"], estimatedBytes: 9,
  };
  const argvs = hfDownloadArgvs(target, "/hub");
  assert.equal(argvs.length, 2, "one invocation per glob");
  for (const argv of argvs) {
    assert.equal(
      argv.filter((token) => token === "--include").length, 1,
      `a second --include is silently dropped by argparse nargs="*": ${JSON.stringify(argv)}`,
    );
    assert.equal(argv[argv.indexOf("--revision") + 1], DOWNLOAD_REVISION);
    assert.equal(argv[argv.indexOf("--cache-dir") + 1], "/hub");
  }
  // The union is still the whole declared inventory — nothing was dropped to get there.
  assert.deepEqual(
    argvs.map((argv) => argv[argv.indexOf("--include") + 1]),
    target.include,
  );
  // A whole-snapshot target keeps its single invocation and simply names no glob.
  assert.equal(hfDownloadArgvs({ ...target, include: [] }, "/hub").length, 1);
});

// sc-22738 — every dotfile is excluded from every fetch. `candle-gen-sdxl`'s `collect_files`
// refuses any dot-prefixed file anywhere under a sealed source, which is how the two Illustrious
// bf16 cells died on a snapshot's own `.gitattributes`.
test("every fetch excludes dotfiles, with the top-level pattern LAST so the older CLI keeps it", () => {
  assert.deepEqual(HF_DOTFILE_EXCLUDES, ["*/.*", ".*"]);
  const target = {
    repo: "openai/clip-vit-large-patch14", revision: DOWNLOAD_REVISION,
    include: ["tokenizer.json"], estimatedBytes: 1,
  };
  for (const argv of hfDownloadArgvs(target, "/hub").concat(hfDownloadArgvs({ ...target, include: [] }, "/hub"))) {
    const excludes = argv.flatMap((token, index) => (token === "--exclude" ? [argv[index + 1]] : []));
    assert.deepEqual(excludes, ["*/.*", ".*"], JSON.stringify(argv));
    // argparse `nargs="*"` keeps the LAST occurrence, and top-level is where `.gitattributes` and
    // `.gitignore` actually live — so the top-level pattern must be the one that survives.
    assert.equal(excludes.at(-1), ".*");
  }
});

// The four Group-B classes, read off the SHIPPED manifest at the CUDA lane's own platform. Each
// case names the file the run 34356681566 log said was missing, and asserts the fetch's include set
// now covers it. Weights-free: this reads declarations, never a snapshot.
test("--download-missing resolves the FULL inventory each failing CUDA cell needed", async () => {
  const models = await readManifestModels();
  const includesFor = (key, provider) => {
    const parts = anchorParts(key);
    const { targets } = anchorDownloadTargets(
      { key, ...parts, provider }, models, { platform: "windows" },
    );
    return targets.flatMap((target) => target.include);
  };

  for (const tier of ["q4", "q8"]) {
    for (const model of ["minimax_h3", "minimax_h3_ref"]) {
      const globs = includesFor(`${model}:${tier}:candle`, "minimax_h3");
      assert.ok(
        globs.includes(`${tier}/transformer_ref/*`),
        `${model}:${tier}: the sibling DiT partition is not fetched off-Mac, and the loader probes `
        + `transformer_ref/config.json on every load (${globs.join(" ")})`,
      );
      assert.ok(globs.includes(`${tier}/transformer/*`), `${model}:${tier}: the base DiT is not fetched`);
    }
    const ltx = includesFor(`ltx_2_3:${tier}:candle`, "ltx_2_3");
    assert.ok(ltx.includes("gemma/*"), `ltx_2_3:${tier}: the gemma sibling root is not fetched (${ltx.join(" ")})`);
    assert.ok(ltx.includes(`${tier}/*`), `ltx_2_3:${tier}: the tier root is not fetched`);
  }

  // And every one of those is reachable only because no invocation drops a glob. (SW-7285: the
  // LTX-2.3 Candle q4 cell is no longer one multi-glob fetch — its tier comes from the Candle twin
  // and `gemma/` from the MLX bundle, two single-glob targets asserted above.)
  for (const key of ["minimax_h3_ref:q4:candle"]) {
    const parts = anchorParts(key);
    const { targets } = anchorDownloadTargets(
      { key, ...parts, provider: parts.modelId === "minimax_h3_ref" ? "minimax_h3" : parts.modelId },
      models, { platform: "windows" },
    );
    const multi = targets.filter((target) => target.include.length > 1);
    assert.ok(multi.length > 0, `${key} is a multi-glob fetch, which is what the defect ate`);
    for (const target of multi) {
      assert.equal(hfDownloadArgvs(target, "/hub").length, target.include.length);
    }
  }
});

test("no anchor can be fetched off a branch: every target the shipped plan produces carries a 40-hex revision", async () => {
  const models = await readManifestModels();
  const plan = await readPlan();
  for (const [key, planned] of Object.entries(plan.anchors)) {
    const parts = anchorParts(key);
    const { targets, unfetchable } = anchorDownloadTargets({ key, ...parts, provider: planned.provider }, models);
    for (const target of targets) {
      assert.match(target.revision, /^[0-9a-f]{40}$/, `${key} would fetch ${target.repo}@${target.revision}`);
    }
    assert.ok(
      !unfetchable.some((note) => /shipped without a pinned revision/.test(note)),
      `${key} unexpectedly lost its shipped pin: ${unfetchable.join("; ")}`,
    );
  }

  // Keep the fail-closed branch reachable without requiring a shipped model to stay unpinned.
  const unpinnedModels = structuredClone(models);
  const upstream = "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
  const download = unpinnedModels.find((model) => model.id === "wan_2_2")?.downloads.find((row) => row.repo === upstream);
  assert.ok(download, "the fixture starts from the shipped Wan dense source");
  delete download.revision;
  const { targets, unfetchable } = anchorDownloadTargets(
    { key: "wan_2_2:bf16:candle", modelId: "wan_2_2", tier: "bf16", backend: "candle", provider: "wan2_2_ti2v_5b" },
    unpinnedModels, { platform: "windows" },
  );
  assert.ok(unfetchable.some((note) => note.includes(`${upstream} is shipped without a pinned revision`)));
  assert.ok(!targets.some((target) => target.repo === upstream), "an unpinned source must never become a fetch target");
});

test("--download-missing fetches ONLY the weights_missing anchors, into the first hub root, and re-classifies them", { skip: skipWithoutShebang }, async () => {
  const { anchors, models } = downloadFixture();
  const root = await fakePlanRoot(anchors, models);
  const first = await fakeHub([[PROVIDER_FAMILIES.z_image_turbo.repo, DOWNLOAD_REVISION, "q4"]]);
  const second = await mkdtemp(path.join(tmpdir(), "catalog-hub-second-"));
  const stub = await stubHuggingFaceCli();
  const args = {
    ...parseArgs(["--backend", "mlx", "--list", "--download-missing"]),
    campaign: "sc-dl-test", hfCache: [first, second],
  };

  const before = await planRun({ ...args, downloadMissing: false }, root);
  assert.equal(before.rows.find((row) => row.key === "qwen_image:q4:mlx").status, "weights_missing");
  assert.equal(before.rows.find((row) => row.key === "z_image_turbo:q4:mlx").status, "runnable");

  const { rows } = await withStubCli(stub, () => planRun(args, root));
  const fetched = rows.find((row) => row.key === "qwen_image:q4:mlx");
  assert.equal(fetched.status, "runnable", fetched.reason);
  // It landed in the FIRST --hf-cache root, in hub layout, and the tier root is what the row binds.
  assert.equal(fetched.tierRoot, snapshotPath(first, PROVIDER_FAMILIES.qwen_image.repo, DOWNLOAD_REVISION, "q4"));
  assert.ok((await stat(snapshotPath(first, PROVIDER_FAMILIES.qwen_image.repo, DOWNLOAD_REVISION, "q4"))).isDirectory());
  assert.deepEqual(await readdir(second), [], "nothing is written into a later --hf-cache root");

  // The anchor that was ALREADY present was never fetched: exactly one invocation, for the other repo.
  const invocations = await stub.invocations();
  assert.equal(invocations.length, 1, JSON.stringify(invocations));
  assert.equal(invocations[0][1], PROVIDER_FAMILIES.qwen_image.repo);
  assert.equal(invocations[0][invocations[0].indexOf("--revision") + 1], DOWNLOAD_REVISION);
  assert.equal(invocations[0][invocations[0].indexOf("--cache-dir") + 1], first);
  assert.equal(rows.find((row) => row.key === "z_image_turbo:q4:mlx").status, "runnable");
});

test("a failed fetch leaves the anchor weights_missing naming the reason, and never stops the walk", { skip: skipWithoutShebang }, async () => {
  const { anchors, models } = downloadFixture();
  const root = await fakePlanRoot(anchors, models);
  const hub = await fakeHub([[PROVIDER_FAMILIES.z_image_turbo.repo, DOWNLOAD_REVISION, "q4"]]);
  const stub = await stubHuggingFaceCli({ fail: true });
  const args = {
    ...parseArgs(["--backend", "mlx", "--list", "--download-missing"]),
    campaign: "sc-dl-test", hfCache: [hub],
  };

  const { rows } = await withStubCli(stub, () => planRun(args, root));
  const refused = rows.find((row) => row.key === "qwen_image:q4:mlx");
  assert.equal(refused.status, "weights_missing");
  assert.match(refused.reason, /download failed:/);
  assert.match(refused.reason, new RegExp(`${PROVIDER_FAMILIES.qwen_image.repo}@${DOWNLOAD_REVISION.slice(0, 8)}`));
  // The walk keeps going: the other anchor is classified exactly as it was.
  assert.equal(rows.find((row) => row.key === "z_image_turbo:q4:mlx").status, "runnable");
});

// SW-6138, run 46124090866: krea_2_turbo:q4:mlx landed only its first glob and z_image_turbo:q4:mlx
// landed nothing, every `hf download` exiting 0 because huggingface_hub hands back the existing
// snapshot folder when its Hub API call fails. A zero exit with nothing matching is a failed fetch.
test("a fetch that exits 0 but lands nothing for a glob is a failed fetch, named by glob", { skip: skipWithoutShebang }, async () => {
  const { anchors, models } = downloadFixture();
  const root = await fakePlanRoot(anchors, models);
  // The snapshot folder already exists (another tier), exactly the precondition of the fallback.
  const hub = await fakeHub([
    [PROVIDER_FAMILIES.z_image_turbo.repo, DOWNLOAD_REVISION, "q4"],
    [PROVIDER_FAMILIES.qwen_image.repo, DOWNLOAD_REVISION, "bf16"],
  ]);
  const stub = await stubHuggingFaceCli({ noop: true });
  const waits = [];
  const args = {
    ...parseArgs(["--backend", "mlx", "--list", "--download-missing"]),
    campaign: "sc-dl-test", hfCache: [hub], fetchSleep: async (ms) => { waits.push(ms); },
  };
  const { rows } = await withStubCli(stub, () => planRun(args, root));
  const refused = rows.find((row) => row.key === "qwen_image:q4:mlx");
  assert.equal(refused.status, "weights_missing");
  assert.match(refused.reason, /download failed:.*exited 0 but no file matching q4\/\* is under/);
  assert.match(refused.reason, new RegExp(`still failing after ${HF_FETCH_BACKOFF_MS.length + 1} attempts with backoff`));
  // The silent no-op is the rate-limited host's signature, so it is retried, bounded, with backoff.
  assert.equal((await stub.invocations()).length, HF_FETCH_BACKOFF_MS.length + 1);
  assert.deepEqual(waits, [...HF_FETCH_BACKOFF_MS]);
  for (const argv of await stub.invocations()) assert.ok(argv.includes("--include"));
});

test("hub fetch: a rate-limited or 5xx fetch is retried with backoff and lands; a 401 fails at once", async () => {
  const hub = await mkdtemp(path.join(tmpdir(), "catalog-hub-retry-"));
  const models = [{ id: "qwen_image", downloads: [{ repo: PROVIDER_FAMILIES.qwen_image.repo, revision: DOWNLOAD_REVISION, variant: "q4", files: ["q4/*"] }] }];
  const row = { key: "qwen_image:q4:mlx", modelId: "qwen_image", tier: "q4", backend: "mlx", provider: "qwen_image" };
  const landing = async (_cli, argv, { env }) => {
    assert.equal(env.HF_DEBUG, "1", "the fetch child runs with HF_DEBUG=1 for the hub's own reason");
    calls += 1;
    if (calls === 1) throw Object.assign(new Error("hf exited 1"), { code: 1, stderr: "huggingface_hub.errors.HfHubHTTPError: 429 Client Error: Too Many Requests for url" });
    if (calls === 2) throw Object.assign(new Error("hf exited 1"), { code: 1, stderr: "503 Server Error: Service Unavailable" });
    const tier = snapshotPath(hub, PROVIDER_FAMILIES.qwen_image.repo, DOWNLOAD_REVISION, "q4");
    await mkdir(tier, { recursive: true });
    await writeFile(path.join(tier, "model.safetensors"), "w");
    return { stdout: "", stderr: "" };
  };
  let calls = 0;
  const waits = [];
  const lines = [];
  const outcome = await fetchAnchorSnapshots(row, models, {
    cacheRoot: hub, platform: "macos", runCommand: landing, clis: ["hf"],
    sleep: async (ms) => { waits.push(ms); }, log: (line) => lines.push(line),
  });
  assert.equal(outcome.failed, null);
  assert.equal(calls, 3);
  assert.deepEqual(waits, HF_FETCH_BACKOFF_MS.slice(0, 2));
  assert.match(lines.join(" "), /transient hub failure on attempt 1\/6 .*429 Client Error: Too Many Requests/);
  calls = 0;
  const denied = await fetchAnchorSnapshots(row, models, {
    cacheRoot: await mkdtemp(path.join(tmpdir(), "catalog-hub-denied-")), platform: "macos", clis: ["hf"], sleep: async () => { throw new Error("must not wait"); },
    runCommand: async () => { calls += 1; throw Object.assign(new Error("hf exited 1"), { code: 1, stderr: "401 Client Error: Unauthorized" }); },
  });
  assert.equal(calls, 1, "a non-transient refusal is the answer, not a reason to retry");
  assert.match(denied.failed, /401 Client Error/);
  assert.ok(hubFailureIsTransient("Too Many Requests") && hubFailureIsTransient("502 Bad Gateway") && !hubFailureIsTransient("404 Client Error: Entry Not Found"));
});

test("hub globs match the way the CLI's fnmatch does, with * crossing directories", () => {
  assert.ok(hubGlobRegExp("q4/*").test("q4/text_encoder/model.safetensors"));
  assert.ok(hubGlobRegExp("q4/transformer/*").test("q4/transformer/config.json"));
  assert.ok(!hubGlobRegExp("q4/transformer/*").test("q4/text_encoder/model.safetensors"));
  assert.ok(hubGlobRegExp("q4/model_index.json").test("q4/model_index.json"));
  assert.ok(!hubGlobRegExp("q4/model_index.json").test("q4/model_indexXjson"), "a dot is literal");
  assert.ok(hubGlobRegExp("*.safetensors").test("vae/model.safetensors"));
  assert.ok(hubGlobRegExp("q?/vae/*").test("q8/vae/config.json"));
  assert.ok(hubGlobRegExp("q[48]/vae/*").test("q4/vae/config.json") && !hubGlobRegExp("q[48]/vae/*").test("q2/vae/x"));
});

test("a packed DiT tier root holding only transformer/ is weights_missing on both lanes, naming what is absent", async () => {
  const models = await readManifestModels();
  for (const modelId of ["krea_2_turbo", "krea_2_raw", "z_image_turbo", "z_image"]) {
    const family = PROVIDER_FAMILIES[modelId];
    assert.deepEqual([...family.requiredTensorComponents], ["text_encoder", "transformer", "vae"], modelId);
    for (const backend of ["mlx", "candle"]) {
      // SW-7285: each lane's packed tier is the row it installs — Krea's Candle q4 is the
      // `-candle` twin, so the partial tier is staged under the repo the lane resolves.
      const repo = familyArtifact(family, backend, "q4", { models, modelId }).repo;
      const download = tierDownload(models, modelId, repo, "q4");
      const hub = await mkdtemp(path.join(tmpdir(), "catalog-hub-partial-"));
      const transformer = snapshotPath(hub, repo, download.revision, "q4", "transformer");
      await mkdir(transformer, { recursive: true });
      await writeFile(path.join(transformer, "diffusion_pytorch_model.safetensors"), "w");
      const row = await classifyAnchor(`${modelId}:q4:${backend}`, { provider: modelId },
        { models, backend, hubs: [hub], current: new Map(), captured: new Map() });
      assert.equal(row.status, "weights_missing", `${modelId}:${backend}`);
      assert.match(row.reason, /missing text_encoder\/\*\.safetensors, vae\/\*\.safetensors/, `${modelId}:${backend}`);
    }
  }
});

test("--dry-run --download-missing prints what it would fetch and fetches nothing", { skip: skipWithoutShebang }, async () => {
  const { anchors, models } = downloadFixture();
  const root = await fakePlanRoot(anchors, models);
  const hub = await mkdtemp(path.join(tmpdir(), "catalog-hub-dry-"));
  const stub = await stubHuggingFaceCli();
  const lines = [];
  const row = { key: "qwen_image:q4:mlx", modelId: "qwen_image", tier: "q4", backend: "mlx", provider: "qwen_image" };
  const outcome = await withStubCli(stub, () => fetchAnchorSnapshots(row, models, {
    cacheRoot: hub, dryRun: true, platform: "macos", log: (line) => lines.push(line),
  }));
  assert.equal(outcome.failed, null);
  assert.equal(outcome.fetched.length, 1);
  assert.match(lines.join("\n"), /would fetch 1 glob\(s\): q4\/\*.*~4321 bytes/);
  assert.deepEqual(await stub.invocations(), [], "a dry run runs no CLI at all");
  assert.deepEqual(await readdir(hub), [], "a dry run writes nothing into the hub root");

  // And through planRun: the dry run leaves the classification alone.
  const args = {
    ...parseArgs(["--backend", "mlx", "--list", "--download-missing"]),
    dryRun: true, campaign: "sc-dl-test", hfCache: [hub],
  };
  const { rows } = await withStubCli(stub, () => planRun(args, root));
  assert.equal(rows.find((entry) => entry.key === "qwen_image:q4:mlx").status, "weights_missing");
  assert.deepEqual(await stub.invocations(), []);
});

// sc-22738 — the same four classes, driven end to end through the stub CLI so the assertion is on
// the argv the runner would actually hand `hf`, not only on the resolved include set.
test("through the CLI, every glob a failing CUDA cell needed is passed to a fetch of its own", { skip: skipWithoutShebang }, async () => {
  const models = await readManifestModels();
  const hub = await mkdtemp(path.join(tmpdir(), "catalog-hub-classes-"));
  const cases = [
    ["ltx_2_3:q4:candle", "ltx_2_3", ["gemma/*", "q4/*"]],
    ["minimax_h3_ref:q8:candle", "minimax_h3", ["q8/transformer_ref/*", "q8/transformer/*"]],
    ["minimax_h3:q4:candle", "minimax_h3", ["q4/transformer/*", "q4/transformer_ref/*"]],
  ];
  for (const [key, provider, required] of cases) {
    const stub = await stubHuggingFaceCli();
    const parts = anchorParts(key);
    const outcome = await withStubCli(stub, () => fetchAnchorSnapshots(
      { key, ...parts, provider }, models,
      { cacheRoot: hub, platform: "windows", log: () => {} },
    ));
    assert.equal(outcome.failed, null, `${key}: ${outcome.failed}`);
    const invocations = await stub.invocations();
    const includes = new Set();
    for (const argv of invocations) {
      assert.equal(
        argv.filter((token) => token === "--include").length <= 1, true,
        `${key}: an argv carries two --include flags, which the older CLI reads as one: ${JSON.stringify(argv)}`,
      );
      const at = argv.indexOf("--include");
      if (at !== -1) includes.add(argv[at + 1]);
      // And no fetch anywhere ever pulls a dotfile.
      assert.ok(argv.includes("--exclude"), `${key}: a fetch with no dotfile exclusion: ${JSON.stringify(argv)}`);
    }
    for (const glob of required) {
      assert.ok(includes.has(glob), `${key}: ${glob} was never passed to the CLI (saw ${[...includes].join(" ")})`);
    }
  }
});

test("download rows are narrowed to this host's platform, and fall back rather than resolving to no globs", async () => {
  assert.equal(manifestPlatform("darwin"), "macos");
  assert.equal(manifestPlatform("win32"), "windows");
  assert.equal(manifestPlatform("linux"), "linux");
  const models = await readManifestModels();
  // MiniMax-H3's dense upstream ships the whole DiT on windows/linux and only the text encoder and
  // the VAEs on macOS; the narrowing is what keeps an MLX box from fetching the windows leg.
  const macos = tierDownloadRows(models, "minimax_h3", "MiniMaxAI/MiniMax-H3", "bf16", "macos");
  const windows = tierDownloadRows(models, "minimax_h3", "MiniMaxAI/MiniMax-H3", "bf16", "windows");
  assert.ok(macos.length > 0 && windows.length > 0);
  assert.ok(macos.every((download) => !download.platforms || download.platforms.includes("macos")));
  assert.ok(windows.some((download) => (download.files ?? []).some((glob) => glob === "transformer/*")));
  assert.ok(!macos.some((download) => (download.files ?? []).some((glob) => glob === "transformer/*")));
  // A repository whose rows are all scoped elsewhere falls back to the UNFILTERED set rather than
  // to "no globs", which downstream would read as "fetch the whole repository".
  const unfiltered = (models.find((entry) => entry.id === "minimax_h3").downloads ?? []).filter(
    (download) => download.repo === "MiniMaxAI/MiniMax-H3" && (download.variant === undefined || download.variant === "bf16"),
  );
  assert.deepEqual(tierDownloadRows(models, "minimax_h3", "MiniMaxAI/MiniMax-H3", "bf16", "plan9"), unfiltered);
  assert.ok(unfiltered.length > macos.length, "the fallback is wider than one platform's rows");
});

// ---------------------------------------------------------------------------------------------
// sc-22738: the four defects CUDA campaign run 34272596969 surfaced
// ---------------------------------------------------------------------------------------------

test("an EMPTY staged snapshot is weights_missing by name, never a runnable root", async () => {
  const models = fakeModels();
  // The same LOCAL family literal the per-(lane, tier) test owns — a per-lane rehost with packed
  // tiers on the candle side and the unpinned upstream Diffusers checkpoint as its bf16 leg.
  const family = {
    env: "WAN_TI2V_5B",
    repo: "SceneWorks/wan2.2-ti2v-5b-mlx",
    arms: ["mlx", "candle"],
    artifacts: {
      candle: {
        q4: { repo: "SceneWorks/wan2.2-ti2v-5b-candle" },
        q8: { repo: "SceneWorks/wan2.2-ti2v-5b-candle" },
        bf16: { repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers", layout: "flat" },
      },
    },
  };
  const artifact = familyArtifact(family, "candle", "q4");

  const staged = await fakeHub([["SceneWorks/wan2.2-ti2v-5b-candle", UPSTREAM, "q4"]]);
  const empty = await fakeHub([["SceneWorks/wan2.2-ti2v-5b-candle", UPSTREAM, "q4"]], { empty: true });

  const refused = await resolveArtifactRoot(models, "wan_2_2", "q4", artifact, [empty, staged]);
  assert.equal(refused.root, null, "an empty tier root is never handed back as a load root");
  assert.equal(
    refused.reason,
    `${EMPTY_SNAPSHOT_PREFIX}${snapshotPath(empty, "SceneWorks/wan2.2-ti2v-5b-candle", UPSTREAM, "q4")}`,
  );

  // The run that produced the defect: `…\Mage-Flow-Base\snapshots\d642…\q4` existed and held
  // nothing, so the cell planned `runnable`, the walk booked it, and the artifact inventory threw
  // out of `measureAnchor` and killed the remaining 71 of 132 cells.
  assert.equal(await directoryHasFiles(snapshotPath(empty, "SceneWorks/wan2.2-ti2v-5b-candle", UPSTREAM, "q4")), false);
  assert.equal(await directoryHasFiles(snapshotPath(staged, "SceneWorks/wan2.2-ti2v-5b-candle", UPSTREAM, "q4")), true);
  assert.equal(await directoryHasFiles(path.join(staged, "no-such-directory")), false);

  // A file at ANY depth is staged, not empty.
  const nested = await mkdtemp(path.join(tmpdir(), "catalog-nested-"));
  await mkdir(path.join(nested, "a", "b"), { recursive: true });
  assert.equal(await directoryHasFiles(nested), false, "directories alone are not files");
  await writeFile(path.join(nested, "a", "b", "w.safetensors"), "w");
  assert.equal(await directoryHasFiles(nested), true);
});

test("an unpinned repository skips an empty staged revision, and reports one only when no other holds weights", async () => {
  const models = fakeModels();
  // The same LOCAL family literal the per-(lane, tier) test owns — a per-lane rehost with packed
  // tiers on the candle side and the unpinned upstream Diffusers checkpoint as its bf16 leg.
  const family = {
    env: "WAN_TI2V_5B",
    repo: "SceneWorks/wan2.2-ti2v-5b-mlx",
    arms: ["mlx", "candle"],
    artifacts: {
      candle: {
        q4: { repo: "SceneWorks/wan2.2-ti2v-5b-candle" },
        q8: { repo: "SceneWorks/wan2.2-ti2v-5b-candle" },
        bf16: { repo: "Wan-AI/Wan2.2-TI2V-5B-Diffusers", layout: "flat" },
      },
    },
  };
  const artifact = familyArtifact(family, "candle", "bf16");
  assert.equal(artifact.layout, "flat", "the unpinned upstream leg is the flat one");

  const both = await fakeHub([["Wan-AI/Wan2.2-TI2V-5B-Diffusers", REVISION]]);
  await mkdir(snapshotPath(both, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", UPSTREAM), { recursive: true });
  const resolved = await resolveArtifactRoot(models, "wan_2_2", "bf16", artifact, [both]);
  assert.equal(
    resolved.root,
    snapshotPath(both, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", REVISION),
    "the STAGED revision wins over the empty one, whichever order the hub lists them in",
  );

  const onlyEmpty = await fakeHub([["Wan-AI/Wan2.2-TI2V-5B-Diffusers", REVISION]], { empty: true });
  const refused = await resolveArtifactRoot(models, "wan_2_2", "bf16", artifact, [onlyEmpty]);
  assert.equal(refused.root, null);
  assert.match(refused.reason, new RegExp(`^${EMPTY_SNAPSHOT_PREFIX}`));
});

test("an inventory the capture cannot hash is a per-cell weights_missing, not a thrown walk", () => {
  // The exact message `hash-artifact-inventory.mjs` threw at cell 61 of 132, rewritten into this
  // file's one spelling for the condition.
  assert.equal(
    inventoryUnusableReason("/hub/q4", new Error("artifact inventory is empty: /hub/q4")),
    `${EMPTY_SNAPSHOT_PREFIX}/hub/q4`,
  );
  // Anything else the inventory refuses is still a per-cell status, quoted rather than guessed at.
  const escaped = inventoryUnusableReason("/hub/q4", new Error("artifact inventory file escaped its trusted root: x"));
  assert.match(escaped, /^artifact inventory unusable at \/hub\/q4: artifact inventory file escaped/);
  assert.ok(inventoryUnusableReason("/hub/q4", new Error("x".repeat(999))).length <= FAILURE_REASON_LIMIT);
});

test("--download-missing fetches an EMPTY snapshot too: the hub CLI resumes an interrupted fetch", { skip: skipWithoutShebang }, async () => {
  const { anchors, models } = downloadFixture();
  const root = await fakePlanRoot(anchors, models);
  // Both anchors' roots EXIST; z-image-turbo's holds weights, qwen's is the interrupted fetch.
  const hub = await fakeHub([[PROVIDER_FAMILIES.z_image_turbo.repo, DOWNLOAD_REVISION, "q4"]]);
  await mkdir(snapshotPath(hub, PROVIDER_FAMILIES.qwen_image.repo, DOWNLOAD_REVISION, "q4"), { recursive: true });
  const stub = await stubHuggingFaceCli();
  const args = {
    ...parseArgs(["--backend", "mlx", "--list", "--download-missing"]),
    campaign: "sc-dl-empty", hfCache: [hub],
  };

  const before = await planRun({ ...args, downloadMissing: false }, root);
  const planned = before.rows.find((row) => row.key === "qwen_image:q4:mlx");
  assert.equal(planned.status, "weights_missing", "an empty tier root is never booked as runnable");
  assert.match(planned.reason, new RegExp(`^${EMPTY_SNAPSHOT_PREFIX}`));

  const { rows } = await withStubCli(stub, () => planRun(args, root));
  const fetched = rows.find((row) => row.key === "qwen_image:q4:mlx");
  assert.equal(fetched.status, "runnable", fetched.reason);
  assert.equal((await stub.invocations()).length, 1, "the already-staged anchor is never re-fetched");
});

test("--download-missing completes a PARTIAL snapshot whose shard index names a missing shard, without touching present files", { skip: skipWithoutShebang }, async () => {
  const { anchors, models } = downloadFixture();
  const root = await fakePlanRoot(anchors, models);
  // Run 43946963737's shape: the pinned tier root EXISTS and holds its index and some shards, but
  // an earlier fetch was cut short, so a shard its own index names is absent.
  const hub = await fakeHub([[PROVIDER_FAMILIES.z_image_turbo.repo, DOWNLOAD_REVISION, "q4"]]);
  const tierRoot = snapshotPath(hub, PROVIDER_FAMILIES.qwen_image.repo, DOWNLOAD_REVISION, "q4");
  await mkdir(tierRoot, { recursive: true });
  await writeFile(path.join(tierRoot, "model.safetensors.index.json"), JSON.stringify({
    weight_map: { "a.weight": "present-00001-of-00002.safetensors", "b.weight": "weights.safetensors" },
  }));
  const present = path.join(tierRoot, "present-00001-of-00002.safetensors");
  const validPresent = tinySafetensors();
  await writeFile(present, validPresent);
  const presentBefore = await stat(present);
  const args = {
    ...parseArgs(["--backend", "mlx", "--list", "--download-missing"]),
    campaign: "sc-dl-partial", hfCache: [hub],
  };

  // Without the flag: today's weights_missing naming the shard, and no fetch.
  const idle = await stubHuggingFaceCli();
  const before = await withStubCli(idle, () => planRun({ ...args, downloadMissing: false }, root));
  const planned = before.rows.find((row) => row.key === "qwen_image:q4:mlx");
  assert.equal(planned.status, "weights_missing");
  assert.match(planned.reason, /is missing weights\.safetensors, which its own safetensors shard index names beside it/);
  assert.deepEqual(await idle.invocations(), [], "no fetch without --download-missing");

  // With the flag: one fetch of that pinned repo@revision and tier glob into the same hub, then a
  // re-probe that finds the completed mirror.
  const stub = await stubHuggingFaceCli();
  const { rows } = await withStubCli(stub, () => planRun(args, root));
  const invocations = await stub.invocations();
  assert.equal(invocations.length, 1, JSON.stringify(invocations));
  const [argv] = invocations;
  assert.equal(argv[1], PROVIDER_FAMILIES.qwen_image.repo);
  assert.equal(argv[argv.indexOf("--revision") + 1], DOWNLOAD_REVISION);
  assert.equal(argv[argv.indexOf("--include") + 1], "q4/*");
  assert.equal(argv[argv.indexOf("--cache-dir") + 1], hub);
  const fetched = rows.find((row) => row.key === "qwen_image:q4:mlx");
  assert.equal(fetched.status, "runnable", fetched.reason);
  assert.equal(fetched.tierRoot, tierRoot);
  const presentAfter = await stat(present);
  assert.deepEqual(await readFile(present), validPresent, "a present shard is never rewritten");
  assert.equal(presentAfter.mtimeMs, presentBefore.mtimeMs);
});

test("corrupt nested safetensors weights classify weights_missing and --download-missing unlinks only the corrupt symlink and blob", async () => {
  const repo = PROVIDER_FAMILIES.realvisxl.repo;
  const hub = await fakeHub([[repo, REVISION, "bf16"]], { empty: true });
  const repoCache = path.join(hub, `models--${repo.replaceAll("/", "--")}`);
  const blobsDir = path.join(repoCache, "blobs");
  await mkdir(blobsDir, { recursive: true });
  const valid = tinySafetensors();
  const truncated = valid.subarray(0, valid.length - 1);
  const goodBlob = path.join(blobsDir, "good-blob-sha");
  const badBlob = path.join(blobsDir, "bad-blob-sha");
  await writeFile(goodBlob, valid);
  await writeFile(badBlob, truncated);

  const tierRoot = snapshotPath(hub, repo, REVISION, "bf16");
  await stageSdxlTierMainTensors(hub, repo, REVISION, "bf16");
  const unetDir = path.join(tierRoot, "unet");
  const teDir = path.join(tierRoot, "text_encoder");
  await mkdir(unetDir, { recursive: true });
  await mkdir(teDir, { recursive: true });
  const goodLink = path.join(unetDir, "diffusion_pytorch_model.fp16.safetensors");
  const badLink = path.join(teDir, "model.fp16.safetensors");
  await rm(goodLink, { force: true });
  await rm(badLink, { force: true });
  await symlink(path.relative(unetDir, goodBlob), goodLink);
  await symlink(path.relative(teDir, badBlob), badLink);

  const models = [{ id: "realvisxl", downloads: [{ repo, revision: REVISION, variant: "bf16", files: ["bf16/*"] }] }];
  const classify = (key) => classifyAnchor(key, { provider: "sdxl" }, {
    models, backend: "mlx", hubs: [hub], current: new Map(), captured: new Map(),
  });

  assert.equal(await validateSafetensorsHeader(goodLink), null);
  assert.match(await validateSafetensorsHeader(badLink), /declares .* bytes, found /);
  const found = await corruptSafetensorsInTree(tierRoot);
  assert.deepEqual(found.map((entry) => entry.relative), [path.join("text_encoder", "model.fp16.safetensors")]);

  const row = await classify("realvisxl:bf16:mlx");
  assert.equal(row.status, "weights_missing");
  assert.match(row.reason, /corrupt safetensors weights:.*model\.fp16\.safetensors/);
  assert.deepEqual(row.corruptFiles, [badLink]);

  // Outside-cacheRoot path is refused and never deleted.
  const outsideDir = await mkdtemp(path.join(tmpdir(), "outside-cache-"));
  const outsideFile = path.join(outsideDir, "untouched.safetensors");
  await writeFile(outsideFile, truncated);
  const logs = [];
  const removed = await unlinkCorruptSafetensors([badLink, outsideFile], hub, {
    key: row.key, log: (line) => logs.push(line),
  });
  assert.deepEqual(removed, [badLink]);
  assert.equal(await stat(outsideFile).then(() => true).catch(() => false), true, "outside cacheRoot must never be deleted");
  assert.equal(await stat(goodLink).then(() => true).catch(() => false), true, "valid sibling link must survive");
  assert.equal(await stat(goodBlob).then(() => true).catch(() => false), true, "valid sibling blob must survive");
  assert.equal(await stat(badLink).then(() => true).catch(() => false), false, "corrupt snapshot symlink must be unlinked");
  assert.equal(await stat(badBlob).then(() => true).catch(() => false), false, "corrupt HF blob must be unlinked");

  // Once repaired with valid bytes, a second call (e.g. from `:optimized`) never unlinks the valid file.
  await writeFile(badBlob, valid);
  await symlink(path.relative(teDir, badBlob), badLink);
  const secondRemoved = await unlinkCorruptSafetensors([badLink], hub, { key: "realvisxl:bf16:mlx:optimized", log: () => {} });
  assert.deepEqual(secondRemoved, [], "already-repaired valid safetensors must never be unlinked");
  assert.equal((await classify("realvisxl:bf16:mlx")).status, "runnable");
  assert.equal((await classify("realvisxl:bf16:mlx:optimized")).status, "runnable");
  await rm(outsideDir, { recursive: true, force: true });
});

test("shared-root iris_3b validates only its own inventoryFiles safetensors, not sibling task exports", async () => {
  const repo = PROVIDER_FAMILIES.iris_3b.repo;
  const encoder = PROVIDER_FAMILIES.iris_3b.components[0].repo;
  const hub = await fakeHub([[repo, REVISION], [encoder, UPSTREAM]], { empty: true });
  const snapshot = snapshotPath(hub, repo, REVISION);
  const encoderRoot = snapshotPath(hub, encoder, UPSTREAM);
  const valid = tinySafetensors();
  const truncated = valid.subarray(0, valid.length - 1);

  await writeFile(path.join(snapshot, "config.yaml"), "ok: true\n");
  await writeFile(path.join(snapshot, "model.safetensors"), truncated);
  await mkdir(path.join(snapshot, "depth"), { recursive: true });
  await writeFile(path.join(snapshot, "depth", "model.safetensors"), truncated);
  await writeFile(path.join(encoderRoot, "config.json"), "{}");
  await writeFile(path.join(encoderRoot, "tokenizer.json"), "{}");
  await writeFile(
    path.join(encoderRoot, "model.safetensors.index.json"),
    JSON.stringify({ weight_map: { a: "model.safetensors" } }),
  );
  await writeFile(path.join(encoderRoot, "model.safetensors"), valid);

  const models = [{
    id: "iris_3b",
    downloads: [
      { provider: "huggingface", repo, revision: REVISION, files: ["config.yaml", "model.safetensors"] },
      { provider: "huggingface", repo: encoder, revision: UPSTREAM, coRequisite: true, componentId: "text_encoder", files: ["config.json", "tokenizer.json", "model.safetensors"] },
    ],
  }];
  const classify = () => classifyAnchor("iris_3b:bf16:mlx", { provider: "iris_3b" }, {
    models, backend: "mlx", hubs: [hub], current: new Map(), captured: new Map(),
  });

  const corrupt = await classify();
  assert.equal(corrupt.status, "weights_missing");
  assert.deepEqual(corrupt.corruptFiles, [path.join(snapshot, "model.safetensors")]);

  // Repairing `model.safetensors` makes `iris_3b` runnable even while sibling `depth/model.safetensors` is still corrupt.
  await writeFile(path.join(snapshot, "model.safetensors"), valid);
  assert.equal((await classify()).status, "runnable");
});

test("with no Hugging Face CLI on PATH, --download-missing says so ONCE and on every cell it silenced", { skip: skipWithoutShebang }, async () => {
  const { anchors, models } = downloadFixture();
  const root = await fakePlanRoot(anchors, models);
  const hub = await fakeHub([[PROVIDER_FAMILIES.z_image_turbo.repo, DOWNLOAD_REVISION, "q4"]]);
  const args = {
    ...parseArgs(["--backend", "mlx", "--list", "--download-missing"]),
    campaign: "sc-dl-nocli", hfCache: [hub],
  };

  const emptyPath = await mkdtemp(path.join(tmpdir(), "catalog-no-cli-"));
  const originalPath = process.env.PATH;
  const written = [];
  const originalWrite = process.stdout.write.bind(process.stdout);
  process.stdout.write = (chunk, ...rest) => { written.push(String(chunk)); return true; };
  let rows;
  try {
    process.env.PATH = emptyPath;
    assert.equal(await firstAvailableHfCli(), null);
    ({ rows } = await planRun(args, root));
  } finally {
    process.env.PATH = originalPath;
    process.stdout.write = originalWrite;
  }

  const warnings = written.filter((line) => line.includes("::warning title=Hugging Face CLI missing"));
  assert.equal(warnings.length, 1, "stated once for the run, not once per cell");
  assert.match(warnings[0], new RegExp(HF_CLI_CANDIDATES.join(", ")));

  const silenced = rows.find((row) => row.key === "qwen_image:q4:mlx");
  assert.equal(silenced.status, "weights_missing");
  assert.ok(silenced.reason.includes(`(download unavailable: ${DOWNLOAD_UNAVAILABLE_REASON})`), silenced.reason);
  assert.equal(rows.find((row) => row.key === "z_image_turbo:q4:mlx").status, "runnable");
});

test("a broken-but-present hub CLI is used anyway: only ENOENT falls through to the next spelling", async () => {
  const tried = [];
  const enoent = (command) => { tried.push(command); return Promise.reject(Object.assign(new Error("nope"), { code: "ENOENT" })); };
  assert.equal(await firstAvailableHfCli({ runCommand: enoent }), null);
  assert.deepEqual(tried, [...HF_CLI_CANDIDATES]);

  // Present but exiting non-zero: its own download error describes the broken install better than
  // anything guessed here, so it counts as available.
  assert.equal(
    await firstAvailableHfCli({ runCommand: () => Promise.reject(Object.assign(new Error("bad install"), { code: 1 })) }),
    HF_CLI_CANDIDATES[0],
  );
  assert.equal(await firstAvailableHfCli({ runCommand: () => Promise.resolve({ stdout: "", stderr: "" }) }), HF_CLI_CANDIDATES[0]);
});

test("a contaminated GPU is named by process and aborts the walk after a streak, not cell by cell", async () => {
  // The literal reason `candle-gen`'s stable-idle guard produced 51 times on run 34272596969.
  const reason = "untrustworthy stable idle baseline: pure compute processes [6308] are resident on the profiled GPU; the peak is contaminated";
  assert.deepEqual(contaminationPids(reason), [6308]);
  assert.deepEqual(contaminationPids("pure compute processes [6308, 42] are resident"), [6308, 42]);
  // Every OTHER failure is not this host condition and must never feed the streak.
  assert.equal(contaminationPids("sampled GPU was not idle (baseline 1.2 GB, required < 1.0 GB); the peak is contaminated"), null);
  assert.equal(contaminationPids("pure compute processes [] are resident"), null);
  assert.equal(contaminationPids(null), null);

  const csv = "6308, D:\\actions-runner-2\\_work\\SceneWorks\\SceneWorks\\target\\release\\memory-candle-adapter.exe, 12345 MiB\n"; // dev-host: allow-path test fixture
  const processes = await gpuComputeProcesses({
    runCommand: (command, argv) => {
      assert.equal(command, "nvidia-smi");
      assert.ok(argv.includes("--query-compute-apps=pid,process_name,used_memory"));
      assert.deepEqual(argv.slice(0, 2), ["-i", "1"], "the census stays on the PROFILED device");
      return Promise.resolve({ stdout: csv, stderr: "" });
    },
    env: { CUDA_VISIBLE_DEVICES: "1" },
  });
  assert.match(processes.get(6308), /memory-candle-adapter\.exe \(12345 MiB\)/);

  // A pid alone is useless to whoever has to go and kill it; the name is what makes it actionable.
  assert.match(nameContaminatingProcesses(reason, [6308], processes), /\[6308 = .*memory-candle-adapter\.exe \(12345 MiB\)\]$/);
  assert.equal(nameContaminatingProcesses(reason, [6308], new Map()), reason, "an unavailable census changes nothing");
  // An unreachable nvidia-smi is not an error here — the reason simply keeps the bare pid.
  assert.equal((await gpuComputeProcesses({ runCommand: () => Promise.reject(new Error("no nvidia-smi")) })).size, 0);

  assert.ok(CONTAMINATION_ABORT_STREAK >= 2 && CONTAMINATION_ABORT_STREAK <= 10);
  const halt = contaminatedHostHalt([6308], processes);
  assert.match(halt, /memory-candle-adapter\.exe/);
  assert.match(halt, new RegExp(`${CONTAMINATION_ABORT_STREAK} consecutive captures`));
  assert.match(halt, /contaminated HOST/);
});

function assertOwnedCudaWalk(workflow) {
  const candle = workflow.slice(workflow.indexOf("\n  candle:"));
  assert.ok(candle.includes("self-hosted, Windows, X64, cuda"), "actual shared Windows job required");
  assert.doesNotMatch(candle, /gpu-preflight\.sh/, "no name-based reap or CVD-as-NVML-index census before/inside owned walk");
  assert.match(candle, /windows_cuda_execution\.py --actor memory-catalog-candle --budget-minutes [0-9]+ --cuda-ordinals 0 --require-physical-index 0 -- \$gitBash scripts\/ci\/memory-catalog\/run\.sh/,
    "actual inherited CUDA ordinal UUID guard must own the WHOLE unchanged walk on headless GPU 0");
  assert.match(candle, /CUDA_VISIBLE_DEVICES: "0"/, "isolated catalog campaign targets headless physical GPU 0");
  assert.match(candle, /NVIDIA_VISIBLE_DEVICES: "0"/, "NVIDIA_VISIBLE_DEVICES stays aligned with physical GPU 0");
  assert.doesNotMatch(candle, /--physical-indices [01]/, "legacy CUDA ordinal is not guessed as NVML index");
}
test("catalog walk uses exact-UUID owned lifetime instead of destructive name-based preflight", async () => {
  const workflow = await readFile(path.join(ROOT, ".github/workflows/memory-catalog-campaign.yml"), "utf8");
  assertOwnedCudaWalk(workflow);
  const beforeWalk = workflow.indexOf("      - name: Walk the catalog\n", workflow.indexOf("\n  candle:"));
  const broadKill = workflow.slice(0, beforeWalk) + "      - name: unsafe reap\n        run: bash scripts/ci/memory-catalog/gpu-preflight.sh\n" + workflow.slice(beforeWalk);
  assert.throws(() => assertOwnedCudaWalk(broadKill), /name-based reap/);
  const unguarded = workflow.replace(/python -I scripts\/ci\/windows_cuda_execution\.py --actor memory-catalog-candle --budget-minutes [0-9]+ --cuda-ordinals 0 --require-physical-index 0 -- /, "");
  assert.throws(() => assertOwnedCudaWalk(unguarded), /WHOLE unchanged walk/);
  const wrongBinding = workflow.replace("--cuda-ordinals 0 --require-physical-index 0 -- $gitBash", "--physical-indices 0 -- $gitBash");
  assert.throws(() => assertOwnedCudaWalk(wrongBinding), /WHOLE unchanged walk/);
});

// A fake `nvidia-smi` on PATH, plus the two externals the reap path shells out to. `sleep` and
// `powershell` are real executables (not builtins), so PATH shadowing reaches them; that is what
// lets a reap be observed here without waiting out the driver-settle sleep or killing anything.
async function fakeGpuHost({ pmon, apps, pmonAfterReap, appsAfterReap }) {
  const bin = await mkdtemp(path.join(tmpdir(), "catalog-gpu-preflight-"));
  const reaped = path.join(bin, "reaped");
  const emit = (text) => `cat <<'CENSUS'\n${text}\nCENSUS\nexit 0\n`;
  // `before` until the fake `powershell` records a kill, `after` from then on — that is how a reap
  // becomes observable without signalling any real process.
  const stage = (before, after) =>
    after === undefined ? emit(before) : `if [ -e ${JSON.stringify(reaped)} ]; then\n${emit(after)}fi\n${emit(before)}`;
  await writeFile(
    path.join(bin, "nvidia-smi"),
    `#!/usr/bin/env bash\nif [ "$1" = "pmon" ]; then\n${stage(pmon, pmonAfterReap)}fi\n${stage(apps, appsAfterReap)}`,
    { mode: 0o755 },
  );
  await writeFile(path.join(bin, "sleep"), "#!/usr/bin/env bash\nexit 0\n", { mode: 0o755 });
  await writeFile(
    path.join(bin, "powershell"),
    `#!/usr/bin/env bash\nprintf '%s\\n' "$*" >> ${JSON.stringify(path.join(bin, "killed"))}\ntouch ${JSON.stringify(reaped)}\nexit 0\n`,
    { mode: 0o755 },
  );
  return { bin, killedLog: path.join(bin, "killed") };
}

async function runGpuPreflight(host) {
  const env = { ...process.env, PATH: `${host.bin}${path.delimiter}${process.env.PATH}`, CUDA_VISIBLE_DEVICES: "1" };
  try {
    const { stdout } = await execFileAsync("bash", ["scripts/ci/memory-catalog/gpu-preflight.sh"], { cwd: ROOT, env });
    return { code: 0, stdout };
  } catch (error) {
    return { code: error.code ?? 1, stdout: error.stdout ?? "" };
  }
}

const PMON_HEADER = [
  "# gpu        pid  type     fb   ccpm    sm   mem   enc   dec   command",
  "# Idx          #   C/G     MB     MB     %     %     %     %   name",
].join("\n");

// The literal desktop census run 34297841666 refused: WDDM reports explorer and friends as C+G
// with `[N/A]` memory, and `--query-compute-apps` lists every one of them.
const WDDM_DESKTOP_PMON = [
  PMON_HEADER,
  "    1      13116   C+G      -      -     -     -     -     -   explorer.exe",
  "    1      13608   C+G      -      -     -     -     -     -   WindowsTerminal",
  "    1      24484     G      -      -     -     -     -     -   ShellExperienceH",
].join("\n");
const WDDM_DESKTOP_APPS = [
  "13116, C:\\Windows\\explorer.exe, [N/A]",
  "13608, C:\\Program Files\\WindowsApps\\WindowsTerminal.exe, [N/A]",
  "24484, C:\\Windows\\SystemApps\\ShellExperienceHost.exe, [N/A]",
].join("\n");

test("the GPU preflight passes a WDDM desktop census: graphics contexts are not compute", async () => {
  const host = await fakeGpuHost({ pmon: WDDM_DESKTOP_PMON, apps: WDDM_DESKTOP_APPS });
  const { code, stdout } = await runGpuPreflight(host);
  assert.equal(code, 0, stdout);
  // Every row is still printed, so a refusal that DOES happen is diagnosable from the log.
  assert.match(stdout, /pid 13116, type C\+G, C:\\Windows\\explorer\.exe/);
  assert.match(stdout, /pid 24484, type G, /);
  assert.doesNotMatch(stdout, /::error/);
  assert.match(stdout, /admitted by fit/);
});

// SW-6138 (owner rule: "you don't need a completely pristine GPU, you just need it to fit"): a
// foreign compute co-tenant is recorded, never refused here; admission is per anchor, by fit.
test("the GPU preflight records an idle foreign compute co-tenant and starts the walk", async () => {
  const host = await fakeGpuHost({
    pmon: [WDDM_DESKTOP_PMON, "    1       6308     C   1024      -     0     0     -     -   sceneworks-api."].join("\n"),
    apps: [WDDM_DESKTOP_APPS, "6308, C:\\Users\\Michael\\AppData\\Local\\Programs\\SceneWorks\\sceneworks-api.exe, [N/A]"].join("\n"),
  });
  const { code, stdout } = await runGpuPreflight(host);
  assert.equal(code, 0, stdout);
  assert.match(stdout, /::notice title=Idle GPU co-tenant::pid 6308 \(C:\\Users\\Michael.*sceneworks-api\.exe, 1024 MiB\)/);
  assert.match(stdout, /pid 6308, type C, .*sceneworks-api\.exe, 1024 MiB, sm 0, mem 0/);
  assert.doesNotMatch(stdout, /::error/);
  assert.match(stdout, /admitted by fit/);
});

test("the GPU preflight reaps OUR orphaned adapter and then starts the walk", async () => {
  const orphan = "D:\\actions-runner\\_work\\SceneWorks\\SceneWorks\\target\\release\\memory-candle-adapter.exe"; // dev-host: allow-path test fixture
  const host = await fakeGpuHost({
    pmon: [WDDM_DESKTOP_PMON, "    1       6308     C  12345      -    97    41     -     -   memory-candle-a"].join("\n"),
    apps: [WDDM_DESKTOP_APPS, `6308, ${orphan}, 12345 MiB`].join("\n"),
    pmonAfterReap: WDDM_DESKTOP_PMON,
    appsAfterReap: WDDM_DESKTOP_APPS,
  });
  const { code, stdout } = await runGpuPreflight(host);
  assert.equal(code, 0, stdout);
  assert.match(stdout, /::warning title=Reaping an orphaned adapter::pid 6308 \(type C, .*memory-candle-adapter\.exe, 12345 MiB\)/);
  assert.match(await readFile(host.killedLog, "utf8"), /Stop-Process -Id 6308 -Force/);
  assert.match(stdout, /admitted by fit/);
});

test("the GPU preflight classifies [Insufficient Permissions] rows by TYPE, never by name", async () => {
  // Three of the pids run 34297841666 refused had no readable name. Two are desktop contexts and
  // one is compute; only the compute one is contamination.
  const host = await fakeGpuHost({
    pmon: [
      PMON_HEADER,
      "    1       3168   C+G      -      -     -     -     -     -   -",
      "    1       3160     G      -      -     -     -     -     -   -",
      "    1       6732     C    512      -     3     1     -     -   -",
    ].join("\n"),
    apps: [
      "3168, [Insufficient Permissions], [N/A]",
      "3160, [Insufficient Permissions], [N/A]",
      "6732, [Insufficient Permissions], [N/A]",
    ].join("\n"),
  });
  const { code, stdout } = await runGpuPreflight(host);
  // SW-6138: an ACTIVE co-tenant is warned about, not refused; each anchor waits on it (bounded).
  assert.equal(code, 0, stdout);
  assert.match(stdout, /pid 3168, type C\+G, \[Insufficient Permissions\]/);
  assert.match(stdout, /::warning title=Active GPU co-tenant::pid 6732 \(\[Insufficient Permissions\], 512 MiB\) is computing .*sm 3%, mem 1%/);
  assert.equal(stdout.match(/::warning title=Active GPU co-tenant/g).length, 1);
  assert.doesNotMatch(stdout, /::error/);

  // The same three rows with NO compute row among them pass, unreadable names and all.
  const graphicsOnly = await fakeGpuHost({
    pmon: [PMON_HEADER, "    1       3168   C+G      -      -     -     -     -     -   -", "    1       3160     G      -      -     -     -     -     -   -"].join("\n"),
    apps: ["3168, [Insufficient Permissions], [N/A]", "3160, [Insufficient Permissions], [N/A]"].join("\n"),
  });
  const pass = await runGpuPreflight(graphicsOnly);
  assert.equal(pass.code, 0, pass.stdout);
  assert.doesNotMatch(pass.stdout, /::error/);
});

// ---------------------------------------------------------------------------------------------
// sc-22738 (run 34356681566): the results PR step must never red a SALVAGED job.
//
// `pr.sh` runs under `if: always()` precisely so a cancelled or timed-out walk's evidence is not
// stranded. Run 34356681566's campaign branch was pushed with 20 anchor commits and this step then
// failed the whole job with
//   pull request create failed: GraphQL: GitHub Actions is not permitted to create or approve
//   pull requests (createPullRequest)
// which is a repository/organization setting no `permissions:` block can override.
// ---------------------------------------------------------------------------------------------

// `gh` and `git` faked on PATH, the same way `fakeGpuHost` fakes `nvidia-smi`: `pr.sh` must be
// driven as the shell script the runner really executes, and neither of the two commands it shells
// out to may reach the real GitHub or the real remote.
// `baseSha`/`refSha`/`resumedFrom` are exactly what branch.sh exports: on a fresh cut BASE_SHA is
// the ref tip and the other two are absent/empty, and on a resumed re-run BASE_SHA is the tip the
// remote already has while REF_SHA still names the dispatched ref (sc-22738).
const CAMPAIGN_REF_TIP = "afa67a3d86333436089938c1252a6ef7f35bcacd";

async function runResultsPr({ createStdout = "", createStderr = "", createStatus = 0, existingUrl = "", branchOnRemote = true, baseSha = CAMPAIGN_REF_TIP, refSha = "", resumedFrom = "" } = {}) {
  const bin = await mkdtemp(path.join(tmpdir(), "catalog-pr-"));
  const ghLog = path.join(bin, "gh-argv");
  await writeFile(
    path.join(bin, "gh"),
    [
      "#!/usr/bin/env bash",
      `printf '%s\\n' "$*" >> ${JSON.stringify(ghLog)}`,
      'if [ "$1" = "pr" ] && [ "$2" = "list" ]; then',
      `  printf '%s' ${JSON.stringify(existingUrl)}`,
      "  exit 0",
      "fi",
      'if [ "$1" = "pr" ] && [ "$2" = "create" ]; then',
      `  printf '%s' ${JSON.stringify(createStdout)}`,
      `  printf '%s' ${JSON.stringify(createStderr)} >&2`,
      `  exit ${createStatus}`,
      "fi",
      "exit 99",
    ].join("\n"),
    { mode: 0o755 },
  );
  // Only `git ls-remote` is reached, and only its exit code is read.
  await writeFile(path.join(bin, "git"), `#!/usr/bin/env bash\nexit ${branchOnRemote ? 0 : 2}\n`, { mode: 0o755 });
  const workDir = await mkdtemp(path.join(tmpdir(), "catalog-pr-work-"));
  const summary = path.join(workDir, "step-summary.md");
  await writeFile(summary, "");
  const env = {
    ...process.env,
    PATH: `${bin}${path.delimiter}${process.env.PATH}`,
    CATALOG_TEST_BIN: bin,
    CAMPAIGN: "sc-22738",
    BACKEND: "candle",
    BASE_REF: "feature/sc-22723-memory-anchor-measurability",
    BASE_SHA: baseSha,
    CAMPAIGN_BRANCH: "story/sc-22738-candle-campaign-34356681566",
    WORK_DIR: workDir,
    INFERENCE_PIN: REVISION,
    RUNNER_NAME: "cuda-windows-2",
    GITHUB_SERVER_URL: "https://github.com",
    GITHUB_REPOSITORY: "SceneWorks/SceneWorks",
    GITHUB_RUN_ID: "34356681566",
    GITHUB_RUN_ATTEMPT: "2",
    GITHUB_STEP_SUMMARY: summary,
    // Empty is the fresh-cut shape branch.sh exports, and pr.sh must read that as "no resume"
    // rather than as an unset-variable failure under `set -u`.
    REF_SHA: refSha,
    RESUMED_FROM: resumedFrom,
  };
  let code = 0;
  let stdout = "";
  let stderr = "";
  try {
    // Git Bash's launcher prepends its own Git directory. Reassert the mocks inside
    // the shell so these tests can never fall through to real git/gh on Windows.
    const fixtureShell = 'fixture_bin="$CATALOG_TEST_BIN"; if command -v cygpath >/dev/null 2>&1; then fixture_bin="$(cygpath -u "$fixture_bin")"; fi; export PATH="$fixture_bin:$PATH"; [[ "$(command -v git)" == "$fixture_bin/git" && "$(command -v gh)" == "$fixture_bin/gh" ]] || exit 98; source "$0"';
    const result = await execFileAsync("bash", ["-c", fixtureShell, "scripts/ci/memory-catalog/pr.sh"], { cwd: ROOT, env });
    ({ stdout, stderr } = result);
  } catch (error) {
    code = error.code ?? 1;
    stdout = error.stdout ?? "";
    stderr = error.stderr ?? "";
  }
  return {
    code,
    stdout,
    stderr,
    summary: await readFile(summary, "utf8"),
    body: await readFile(path.join(workDir, "pr-body.md"), "utf8").catch(() => ""),
    ghArgv: await readFile(ghLog, "utf8").catch(() => ""),
  };
}

const PR_POLICY_REFUSAL =
  "pull request create failed: GraphQL: GitHub Actions is not permitted to create or approve pull requests (createPullRequest)";

test("the results PR step degrades to a warning and a compare URL when the repository forbids Actions from opening PRs", async () => {
  const forbidden = await runResultsPr({ createStatus: 1, createStderr: `${PR_POLICY_REFUSAL}\n` });
  // THE DEFECT: this exited 1 and turned a job that had already pushed 20 anchor commits red.
  assert.equal(forbidden.code, 0, `${forbidden.stdout}\n${forbidden.stderr}`);
  assert.match(forbidden.stdout, /::warning title=Results PR must be opened by hand::/);
  const compare = "https://github.com/SceneWorks/SceneWorks/compare/"
    + "feature/sc-22723-memory-anchor-measurability...story/sc-22738-candle-campaign-34356681566?expand=1";
  // The URL is ready to CLICK, in the annotation and in the summary: the branch is safe and the
  // only thing missing is the click.
  assert.ok(forbidden.stdout.includes(compare), forbidden.stdout);
  assert.ok(forbidden.summary.includes(compare), forbidden.summary);
  assert.match(forbidden.summary, /the PR must be opened by hand/);
  // The refusal itself is still on the step log; degrading is not hiding.
  assert.ok(forbidden.stderr.includes(PR_POLICY_REFUSAL), forbidden.stderr);
  assert.doesNotMatch(forbidden.stdout, /::error/);
  // It really did try, with the base and head the campaign cut.
  assert.match(forbidden.ghArgv, /pr create --base feature\/sc-22723-memory-anchor-measurability --head story\/sc-22738-candle-campaign-34356681566/);
});

test("every OTHER `gh pr create` failure still fails the step, and a created PR is still reported as one", async () => {
  // A genuine failure -- a bad token, a missing base ref, a rejected body -- must not be papered
  // over: the PR is really lost, and only the step's own red says so.
  const broken = await runResultsPr({ createStatus: 1, createStderr: "gh: HTTP 401: Bad credentials\n" });
  assert.equal(broken.code, 1);
  assert.match(broken.stdout, /::error title=Results PR was not opened::/);
  assert.ok(broken.stderr.includes("Bad credentials"), broken.stderr);
  assert.doesNotMatch(broken.stdout, /::warning title=Results PR must be opened by hand/);
  assert.doesNotMatch(broken.summary, /must be opened by hand/);

  // The success path is unchanged by any of this.
  const opened = await runResultsPr({ createStdout: "https://github.com/SceneWorks/SceneWorks/pull/2810\n" });
  assert.equal(opened.code, 0, opened.stderr);
  assert.match(opened.stdout, /opened https:\/\/github\.com\/SceneWorks\/SceneWorks\/pull\/2810/);
  assert.match(opened.summary, /#### Pull request/);
  assert.ok(opened.summary.includes("https://github.com/SceneWorks/SceneWorks/pull/2810"));
  assert.doesNotMatch(opened.stdout, /::warning|::error/);

  // ...as are the two arms that never reach `gh pr create` at all.
  const already = await runResultsPr({ existingUrl: "https://github.com/SceneWorks/SceneWorks/pull/2799" });
  assert.equal(already.code, 0, already.stderr);
  assert.match(already.stdout, /PR already open/);
  assert.doesNotMatch(already.ghArgv, /pr create/);
  const nothingPushed = await runResultsPr({ branchOnRemote: false, createStatus: 1, createStderr: `${PR_POLICY_REFUSAL}\n` });
  assert.equal(nothingPushed.code, 0, nothingPushed.stderr);
  assert.match(nothingPushed.stdout, /was never pushed \(no anchor landed\); no PR to open/);
  assert.doesNotMatch(nothingPushed.stdout, /::warning/);
});

// ---------------------------------------------------------------------------------------------
// sc-22738 (run 34490358777): `gh run rerun --failed` must not be a SECOND, different failure.
//
// The campaign branch is named after the RUN ID and a re-run reuses it, so `git switch -c` died 12
// seconds in with `fatal: a branch named 'story/sc-22738-candle-campaign-34490358777' already
// exists` -- the documented recovery for a transient infra fault turned into a failure that looked
// like the one it was recovering from.
//
// Everything below drives `branch.sh` as the shell script the runner really executes, against a
// REAL bare remote and a REAL workspace. Nothing is faked, because the entire question is what git
// does with refs that outlive a job -- and `file://` rather than a bare path, because the local
// transport ignores `--depth` and the shallow resume fetch is part of what is under test.
// ---------------------------------------------------------------------------------------------

const CAMPAIGN_RUN_ID = "34490358777";
const CAMPAIGN_REF = "feature/sc-22723-memory-anchor-measurability";
const CAMPAIGN_BRANCH_NAME = `story/sc-22738-candle-campaign-${CAMPAIGN_RUN_ID}`;

const GIT_IDENTITY = {
  GIT_AUTHOR_NAME: "campaign harness",
  GIT_AUTHOR_EMAIL: "harness@example.invalid",
  GIT_COMMITTER_NAME: "campaign harness",
  GIT_COMMITTER_EMAIL: "harness@example.invalid",
};

async function gitAt(cwd, args) {
  return execFileAsync("git", args, { cwd, env: { ...process.env, ...GIT_IDENTITY } });
}

async function anchorCommit(repo, name) {
  await writeFile(path.join(repo, name), `{"anchor":${JSON.stringify(name)}}\n`);
  await gitAt(repo, ["add", name]);
  await gitAt(repo, ["commit", "-m", `measure(${name})`]);
  return (await gitAt(repo, ["rev-parse", "HEAD"])).stdout.trim();
}

// `pushedAnchors` land on the remote (an attempt that got its measurements off the box);
// `strandedAnchors` are committed on top and never pushed (an attempt that did not).
// `dropLocalBranch` deletes the local ref afterwards, which is what a re-run served by a DIFFERENT
// runner listener sees. `emptyLocalBranch` is the observed failure: a branch left behind by an
// attempt that died at the build step with nothing measured at all.
async function campaignWorkspace({
  pushedAnchors = 0,
  strandedAnchors = 0,
  dropLocalBranch = true,
  emptyLocalBranch = false,
} = {}) {
  const root = await mkdtemp(path.join(tmpdir(), "catalog-branch-"));
  const remote = path.join(root, "origin.git");
  const work = path.join(root, "work");
  await gitAt(root, ["init", "--bare", "-b", "main", remote]);
  await gitAt(root, ["init", "-b", CAMPAIGN_REF, work]);
  const refSha = await anchorCommit(work, "ref.txt");
  await gitAt(work, ["remote", "add", "origin", `file://${remote}`]);
  await gitAt(work, ["push", "-u", "origin", CAMPAIGN_REF]);

  let pushedTip = null;
  let strandedTip = null;
  let anchor = 0;
  if (pushedAnchors > 0 || strandedAnchors > 0) {
    await gitAt(work, ["switch", "-c", CAMPAIGN_BRANCH_NAME]);
    for (let i = 0; i < pushedAnchors; i += 1) {
      anchor += 1;
      pushedTip = await anchorCommit(work, `anchor-${anchor}.json`);
    }
    if (pushedAnchors > 0) await gitAt(work, ["push", "origin", CAMPAIGN_BRANCH_NAME]);
    for (let i = 0; i < strandedAnchors; i += 1) {
      anchor += 1;
      strandedTip = await anchorCommit(work, `anchor-${anchor}.json`);
    }
    await gitAt(work, ["switch", CAMPAIGN_REF]);
    if (dropLocalBranch) await gitAt(work, ["branch", "-D", CAMPAIGN_BRANCH_NAME]);
  } else if (emptyLocalBranch) {
    await gitAt(work, ["branch", CAMPAIGN_BRANCH_NAME]);
  }
  return { root, remote, work, refSha, pushedTip, strandedTip };
}

async function runCampaignBranchScript(workspace, { runAttempt = "2" } = {}) {
  const envFile = path.join(workspace.root, "github-env");
  const summaryFile = path.join(workspace.root, "step-summary.md");
  const runnerTemp = path.join(workspace.root, "runner-temp");
  await mkdir(runnerTemp, { recursive: true });
  await writeFile(envFile, "");
  await writeFile(summaryFile, "");
  const env = {
    ...process.env,
    ...GIT_IDENTITY,
    CAMPAIGN: "sc-22738",
    BACKEND: "candle",
    BASE_REF: CAMPAIGN_REF,
    RUNNER_NAME: "cuda-windows-2",
    GITHUB_RUN_ID: CAMPAIGN_RUN_ID,
    GITHUB_RUN_ATTEMPT: runAttempt,
    RUNNER_TEMP: runnerTemp,
    GITHUB_ENV: envFile,
    GITHUB_STEP_SUMMARY: summaryFile,
  };
  let code = 0;
  let stdout = "";
  let stderr = "";
  try {
    ({ stdout, stderr } = await execFileAsync(
      "bash",
      [path.join(ROOT, "scripts/ci/memory-catalog/branch.sh")],
      { cwd: workspace.work, env },
    ));
  } catch (error) {
    code = error.code ?? 1;
    stdout = error.stdout ?? "";
    stderr = error.stderr ?? "";
  }
  const exported = {};
  for (const line of (await readFile(envFile, "utf8")).split("\n")) {
    const at = line.indexOf("=");
    if (at > 0) exported[line.slice(0, at)] = line.slice(at + 1);
  }
  const read = async (args) => (await gitAt(workspace.work, args)).stdout.trim();
  return {
    code,
    stdout,
    stderr,
    exported,
    env,
    head: await read(["rev-parse", "HEAD"]),
    branch: await read(["rev-parse", "--abbrev-ref", "HEAD"]),
    files: (await read(["ls-files"])).split("\n").filter(Boolean),
    summary: await readFile(summaryFile, "utf8"),
  };
}

test("the campaign branch is cut from the dispatched ref when nothing of it exists yet", async () => {
  const workspace = await campaignWorkspace();
  const run = await runCampaignBranchScript(workspace, { runAttempt: "1" });
  assert.equal(run.code, 0, `${run.stdout}\n${run.stderr}`);
  assert.equal(run.branch, CAMPAIGN_BRANCH_NAME);
  assert.equal(run.head, workspace.refSha, "a fresh cut starts at the ref tip");
  assert.equal(run.exported.CAMPAIGN_BRANCH, CAMPAIGN_BRANCH_NAME);
  assert.equal(run.exported.BASE_SHA, workspace.refSha);
  assert.equal(run.exported.REF_SHA, workspace.refSha);
  assert.equal(run.exported.RESUMED_FROM, "", "nothing was resumed, so the PR body says nothing");
  assert.doesNotMatch(run.summary, /resumed/);
  assert.ok(run.summary.includes(`| cut from | \`${CAMPAIGN_REF}\` at \`${workspace.refSha}\` |`));
});

test("a re-run whose earlier attempt left the branch behind is not a second failure", async () => {
  // THE DEFECT, exactly: run 34490358777 died in the build step, and `gh run rerun --failed` then
  // died in 12 seconds at `git switch -c` because the branch name is keyed on the run id and the
  // local ref outlived the job.
  const workspace = await campaignWorkspace({ emptyLocalBranch: true });
  const run = await runCampaignBranchScript(workspace);
  assert.equal(run.code, 0, `${run.stdout}\n${run.stderr}`);
  assert.doesNotMatch(run.stderr, /already exists/);
  assert.equal(run.branch, CAMPAIGN_BRANCH_NAME);
  assert.equal(run.head, workspace.refSha, "the leftover branch carried no measurements");
  assert.equal(run.exported.BASE_SHA, workspace.refSha);
  assert.equal(run.exported.RESUMED_FROM, "", "an empty leftover is not a resume");
});

test("a re-run resumes the anchors an earlier attempt pushed instead of re-cutting the branch", async () => {
  const workspace = await campaignWorkspace({ pushedAnchors: 3 });
  const run = await runCampaignBranchScript(workspace);
  assert.equal(run.code, 0, `${run.stdout}\n${run.stderr}`);
  assert.equal(run.branch, CAMPAIGN_BRANCH_NAME);
  assert.equal(run.head, workspace.pushedTip, "the re-run continues the pushed branch");
  assert.equal(run.exported.RESUMED_FROM, workspace.pushedTip);
  // BASE_SHA is what the remote already has, so push.sh counts only what this attempt adds and the
  // three pushed anchors are neither re-counted nor re-pushed.
  assert.equal(run.exported.BASE_SHA, workspace.pushedTip);
  assert.equal(run.exported.REF_SHA, workspace.refSha);
  // The measurements are IN THE TREE, which is what `--skip-current` reads to classify them as
  // already captured -- a shallow tip still carries a complete tree.
  for (const anchor of ["anchor-1.json", "anchor-2.json", "anchor-3.json"]) {
    assert.ok(run.files.includes(anchor), `${anchor} survived the re-run: ${run.files.join(", ")}`);
  }
  assert.match(run.summary, /run attempt `2` continues the existing branch/);
});

test("a resumed re-run appends to the pushed branch without duplicating its history", async () => {
  const workspace = await campaignWorkspace({ pushedAnchors: 3 });
  const run = await runCampaignBranchScript(workspace);
  assert.equal(run.code, 0, `${run.stdout}\n${run.stderr}`);

  // One more anchor, then the real push step, driven with the environment branch.sh exported.
  await anchorCommit(workspace.work, "anchor-4.json");
  const pushed = await execFileAsync(
    "bash",
    [path.join(ROOT, "scripts/ci/memory-catalog/push.sh")],
    { cwd: workspace.work, env: { ...run.env, ...run.exported } },
  );
  assert.match(pushed.stdout, /^1 anchor commit\(s\) not yet on the remote/m, pushed.stdout);

  const log = (await gitAt(workspace.remote, ["log", "--format=%s", CAMPAIGN_BRANCH_NAME])).stdout
    .trim()
    .split("\n");
  assert.deepEqual(
    log,
    [
      "measure(anchor-4.json)",
      "measure(anchor-3.json)",
      "measure(anchor-2.json)",
      "measure(anchor-1.json)",
      "measure(ref.txt)",
    ],
    "one commit per anchor, in order, with nothing from the earlier attempt repeated",
  );
});

test("a local branch an earlier attempt never managed to push is kept, not reset away", async () => {
  // The commits are measurements even though no push carried them off the box, and the branch name
  // holds the run id, so a local ref under it can only be this run's own earlier attempt.
  const workspace = await campaignWorkspace({ strandedAnchors: 2, dropLocalBranch: false });
  const run = await runCampaignBranchScript(workspace);
  assert.equal(run.code, 0, `${run.stdout}\n${run.stderr}`);
  assert.equal(run.head, workspace.strandedTip, "the stranded anchors are still on HEAD");
  assert.equal(run.exported.RESUMED_FROM, workspace.strandedTip);
  // The remote has NONE of them, so they count as unpushed and go up with this attempt's push.
  assert.equal(run.exported.BASE_SHA, workspace.refSha);
  assert.ok(run.files.includes("anchor-1.json") && run.files.includes("anchor-2.json"));
});

test("when a branch exists both on the remote and locally, the remote copy is authoritative", async () => {
  // A deliberate, stated tradeoff. The remote is the only durable record and a re-run may be served
  // by any of the box's listeners, so a local ref that runs AHEAD of it loses those commits and
  // their anchors are measured again -- GPU time, never data, and never a divergent branch.
  const workspace = await campaignWorkspace({
    pushedAnchors: 2,
    strandedAnchors: 1,
    dropLocalBranch: false,
  });
  const run = await runCampaignBranchScript(workspace);
  assert.equal(run.code, 0, `${run.stdout}\n${run.stderr}`);
  assert.equal(run.head, workspace.pushedTip);
  assert.equal(run.exported.BASE_SHA, workspace.pushedTip);
  assert.ok(run.files.includes("anchor-2.json"));
  assert.ok(!run.files.includes("anchor-3.json"), "the ahead-of-remote local commit is not carried");
});

test("the results PR body reports a resume rather than claiming the branch was cut there", async () => {
  const RESUMED_TIP = "b1c2d3e4f50617283940516273849506a7b8c9d0";
  const resumed = await runResultsPr({
    createStdout: "https://github.com/SceneWorks/SceneWorks/pull/2811\n",
    // The resume shape branch.sh really exports: BASE_SHA has moved to the resumed tip, so a body
    // that reached for it would name the wrong commit as the base.
    baseSha: RESUMED_TIP,
    refSha: CAMPAIGN_REF_TIP,
    resumedFrom: RESUMED_TIP,
  });
  assert.equal(resumed.code, 0, resumed.stderr);
  assert.ok(
    resumed.body.includes(
      `- cut from \`feature/sc-22723-memory-anchor-measurability\` at \`${CAMPAIGN_REF_TIP}\``,
    ),
    resumed.body,
  );
  assert.match(
    resumed.body,
    new RegExp(`run attempt \`2\` RESUMED this branch at \`${RESUMED_TIP}\``),
    resumed.body,
  );

  // A fresh cut says nothing about attempts, and with REF_SHA absent the base is still named
  // correctly, because on a fresh cut BASE_SHA IS the ref tip.
  const fresh = await runResultsPr({
    createStdout: "https://github.com/SceneWorks/SceneWorks/pull/2810\n",
  });
  assert.ok(
    fresh.body.includes(
      `- cut from \`feature/sc-22723-memory-anchor-measurability\` at \`${CAMPAIGN_REF_TIP}\``,
    ),
    fresh.body,
  );
  assert.doesNotMatch(fresh.body, /RESUMED/);
});

// SW-7285: a Candle cell of a platform-split packed tier binds the manifest's `-candle` twin row,
// derived from the rows rather than a per-family override; untwinned families are unchanged.
test("candle packed-tier cells follow the manifest's candle twin rows", async () => {
  const models = await readManifestModels();
  // MiniMax-H3 ships the twin today and declares no q4/q8 override any more.
  for (const modelId of ["minimax_h3", "minimax_h3_ref"]) {
    const family = familyFor(modelId, "minimax_h3", PROVIDER_FAMILIES);
    for (const tier of ["q4", "q8"]) {
      assert.equal(
        familyArtifact(family, "candle", tier, { models, modelId }).repo,
        "SceneWorks/minimax-h3-candle", `${modelId}:${tier}`,
      );
      assert.equal(
        familyArtifact(family, "mlx", tier, { models, modelId }).repo,
        "SceneWorks/minimax-h3-mlx", `${modelId}:${tier}:mlx`,
      );
    }
  }
  // SW-7285's published twins: each catalog id's Candle q4/q8 cell binds the `-candle`
  // re-host (same env, same tiered layout); its bf16 cell and every MLX cell keep the MLX row.
  for (const [modelId, provider, stem] of [
    ["flux2_dev", "flux2_dev", "flux2-dev"],
    ["qwen_image", "qwen_image", "qwen-image"],
    ["qwen_image_edit_2511", "qwen_image_edit", "qwen-image-edit-2511"],
    ["qwen_image_edit_2511_lightning", "qwen_image_edit", "qwen-image-edit-2511"],
    ["flux_dev", "flux1_dev", "flux1-dev"],
    ["pulid_flux_dev", "pulid_flux", "flux1-dev"],
    ["flux_schnell", "flux1_schnell", "flux1-schnell"],
    ["flux2_klein_9b_kv", "flux2_klein_9b", "flux2-klein-9b-kv"],
    ["krea_2_turbo", "krea_2_turbo", "krea-2-turbo"],
    ["krea_2_raw", "krea_2_raw", "krea-2-raw"],
    ["scail2_14b", "scail2_14b", "scail2"],
    ["sd3_5_large", "sd3_5_large", "sd3.5-large"],
    ["sd3_5_large_turbo", "sd3_5_large_turbo", "sd3.5-large-turbo"],
    ["sd3_5_medium", "sd3_5_medium", "sd3.5-medium"],
    // Wave 3: klein 9B base (its KV variant above) and the model-keyed SenseNova-U1 Infographic V3
    // re-hosts behind their two engine ids (SW-F408 retired Chroma1 and SenseNova U1 8B / V2).
    ["flux2_klein_9b", "flux2_klein_9b", "flux2-klein-9b"],
    ["sensenova_u1_8b_infographic_v3", "sensenova_u1_8b", "sensenova-u1-8b-infographic-v3"],
    ["sensenova_u1_8b_infographic_v3_fast", "sensenova_u1_8b_fast", "sensenova-u1-8b-infographic-v3-fast"],
  ]) {
    const family = familyFor(modelId, provider, PROVIDER_FAMILIES);
    const mlx = `SceneWorks/${stem}-mlx`;
    assert.equal(family.repo, mlx, modelId);
    for (const tier of ["q4", "q8"]) {
      const artifact = familyArtifact(family, "candle", tier, { models, modelId });
      assert.equal(artifact.repo, `SceneWorks/${stem}-candle`, `${modelId}:${tier}`);
      assert.equal(artifact.env, family.env, `${modelId}:${tier}`);
      assert.equal(artifact.layout, "tiered", `${modelId}:${tier}`);
      assert.equal(familyArtifact(family, "mlx", tier, { models, modelId }).repo, mlx, `${modelId}:${tier}:mlx`);
    }
    assert.equal(familyArtifact(family, "candle", "bf16", { models, modelId }).repo, mlx, `${modelId}:bf16`);
    assert.equal(candleTwinRepo(models, modelId, "bf16", mlx), undefined, `${modelId}:bf16`);
  }
  // An untwinned family keeps its row on every lane, with or without the manifest in hand.
  for (const tier of ["q4", "q8", "bf16"]) {
    assert.equal(
      familyArtifact(PROVIDER_FAMILIES.z_image, "candle", tier, { models, modelId: "z_image" }).repo,
      PROVIDER_FAMILIES.z_image.repo,
    );
    assert.equal(candleTwinRepo(models, "z_image", tier, PROVIDER_FAMILIES.z_image.repo), undefined);
  }
  // An explicit twin row is required: the same family with its twin rows removed stays on MLX.
  const qwen = structuredClone(models.find((model) => model.id === "qwen_image"));
  qwen.downloads = qwen.downloads.filter((row) => row.repo !== "SceneWorks/qwen-image-candle");
  for (const row of qwen.downloads) delete row.platforms;
  assert.equal(candleTwinRepo([qwen], "qwen_image", "q4", "SceneWorks/qwen-image-mlx"), undefined);
});

test("SW-F355 Round 1: classifyAnchor and ltx25ProviderEnvironment emit canonical SCENEWORKS_ADAPTER_* and adapter JSON alongside legacy env vars", async (t) => {
  const { createHash } = await import("node:crypto");
  const {
    capturePlannedCase,
    ltx25ProviderEnvironment,
    planAnchor,
    prepareLtx25CaptureArtifacts,
  } = await import("./memory-calibration-harness.mjs");
  const { QWEN_EDIT_LIGHTNING_LORA } = await import("./measure-memory-catalog.mjs");

  const tempRoot = await mkdtemp(path.join(tmpdir(), "sw-f355-canonical-env-"));
  t.after(() => rm(tempRoot, { recursive: true, force: true }));

  const models = await readManifestModels();
  const plan = await readPlan();

  // 1. Wan 2.2 TI2V 5B (MLX + Candle) emits canonical SCENEWORKS_ADAPTER_* matching legacy env vars.
  const wanHub = path.join(tempRoot, "wan-hub");
  const wanMlxDownload = tierDownload(models, "wan_2_2", "SceneWorks/wan2.2-ti2v-5b-mlx", "q4");
  const wanMlxRoot = snapshotPath(wanHub, "SceneWorks/wan2.2-ti2v-5b-mlx", wanMlxDownload.revision, "q4");
  await mkdir(wanMlxRoot, { recursive: true });
  await writeFile(path.join(wanMlxRoot, "config.json"), "{}");

  const wanCandleDownload = tierDownload(models, "wan_2_2", "SceneWorks/wan2.2-ti2v-5b-candle-ggml", "q4");
  const wanCandleRoot = snapshotPath(wanHub, "SceneWorks/wan2.2-ti2v-5b-candle-ggml", wanCandleDownload.revision, "q4");
  await mkdir(wanCandleRoot, { recursive: true });
  await writeFile(path.join(wanCandleRoot, "config.json"), "{}");

  const wanMlxRow = await classifyAnchor("wan_2_2:q4:mlx", plan.anchors["wan_2_2:q4:mlx"], {
    models, backend: "mlx", hubs: [wanHub], current: new Map(), captured: new Map(),
  });
  assert.equal(wanMlxRow.status, "runnable", wanMlxRow.reason);
  assert.equal(wanMlxRow.env.SCENEWORKS_WAN22_TI2V_5B_MLX_ROOT, wanMlxRoot);
  assert.equal(wanMlxRow.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT, wanMlxRoot);
  assert.equal(wanMlxRow.env.SCENEWORKS_ADAPTER_REPOSITORY, "SceneWorks/wan2.2-ti2v-5b-mlx");
  assert.equal(wanMlxRow.env.SCENEWORKS_ADAPTER_REVISION, wanMlxDownload.revision);

  const wanCandleRow = await classifyAnchor("wan_2_2:q4:candle", plan.anchors["wan_2_2:q4:candle"], {
    models, backend: "candle", hubs: [wanHub], current: new Map(), captured: new Map(),
  });
  assert.equal(wanCandleRow.status, "runnable", wanCandleRow.reason);
  assert.equal(wanCandleRow.env.SCENEWORKS_WAN22_TI2V_5B_CANDLE_ROOT, wanCandleRoot);
  assert.equal(wanCandleRow.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT, wanCandleRoot);
  assert.equal(wanCandleRow.env.SCENEWORKS_ADAPTER_REPOSITORY, "SceneWorks/wan2.2-ti2v-5b-candle-ggml");
  assert.equal(wanCandleRow.env.SCENEWORKS_ADAPTER_REVISION, wanCandleDownload.revision);

  // 2. Qwen-Image-Edit-2511 Lightning emits SCENEWORKS_ADAPTER_ADAPTERS_JSON with the pinned distill LoRA.
  const qwenHub = path.join(tempRoot, "qwen-hub");
  const qwenDownload = tierDownload(models, "qwen_image_edit_2511_lightning", "SceneWorks/qwen-image-edit-2511-mlx", "q4");
  const qwenTierRoot = snapshotPath(qwenHub, "SceneWorks/qwen-image-edit-2511-mlx", qwenDownload.revision, "q4");
  await mkdir(qwenTierRoot, { recursive: true });
  await writeFile(path.join(qwenTierRoot, "config.json"), "{}");
  const lightningRoot = snapshotPath(qwenHub, QWEN_EDIT_LIGHTNING_LORA.repo, QWEN_EDIT_LIGHTNING_LORA.revision);
  await mkdir(lightningRoot, { recursive: true });
  await writeFile(path.join(lightningRoot, QWEN_EDIT_LIGHTNING_LORA.file), "stub-lora");

  const lightningRow = await classifyAnchor(
    "qwen_image_edit_2511_lightning:q4:mlx",
    { ...plan.anchors["qwen_image_edit_2511:q4:mlx"], overlay: "lora", evidenceScope: "candidate" },
    { models, backend: "mlx", hubs: [qwenHub], current: new Map(), captured: new Map() },
  );
  assert.equal(lightningRow.status, "runnable", lightningRow.reason);
  assert.equal(lightningRow.env.SCENEWORKS_ADAPTER_WEIGHTS_ROOT, qwenTierRoot);
  assert.equal(lightningRow.env.SCENEWORKS_QWEN_EDIT_LIGHTNING_LORA_ROOT, lightningRoot);
  const parsedAdapters = JSON.parse(lightningRow.env.SCENEWORKS_ADAPTER_ADAPTERS_JSON);
  assert.deepEqual(parsedAdapters, [{
    path: path.join(lightningRoot, QWEN_EDIT_LIGHTNING_LORA.file),
    scale: 1.0,
    kind: "lora",
    role: "lora",
    name: QWEN_EDIT_LIGHTNING_LORA.env,
    repository: QWEN_EDIT_LIGHTNING_LORA.repo,
    revision: QWEN_EDIT_LIGHTNING_LORA.revision,
  }]);

  // Plain Qwen edit row does NOT emit a Lightning LoRA adapter.
  const plainEditRow = await classifyAnchor(
    "qwen_image_edit_2511:q4:mlx",
    plan.anchors["qwen_image_edit_2511:q4:mlx"],
    { models, backend: "mlx", hubs: [qwenHub], current: new Map(), captured: new Map() },
  );
  assert.equal(plainEditRow.status, "runnable", plainEditRow.reason);
  assert.equal(plainEditRow.env.SCENEWORKS_ADAPTER_ADAPTERS_JSON, undefined);

  // 3. ltx25ProviderEnvironment emits canonical SCENEWORKS_ADAPTER_* alongside SCENEWORKS_LTX25_*.
  const ltxSnapshot = path.join(
    tempRoot,
    "ltx-hub",
    "models--SceneWorks--ltx-2.5-mlx",
    "snapshots",
    "081658ce6886cacba20817ce0359bbefef706ff2",
  );
  await mkdir(path.join(ltxSnapshot, "dev", "q4"), { recursive: true });
  await mkdir(path.join(ltxSnapshot, "enhancer"), { recursive: true });
  await mkdir(path.join(ltxSnapshot, "distilled_lora"), { recursive: true });
  await writeFile(path.join(ltxSnapshot, "dev", "q4", "weights.safetensors"), "stub-ltx-q4");
  await writeFile(path.join(ltxSnapshot, "dev", "q4", "split_model.json"), "{}\n");
  await writeFile(path.join(ltxSnapshot, "dev", "q4", "vae_decoder.safetensors"), "stub-conv");
  await writeFile(
    path.join(ltxSnapshot, "dev", "q4", "vae_diffusion_decoder.safetensors"),
    "stub-diffvae",
  );
  await writeFile(path.join(ltxSnapshot, "enhancer", "weights.safetensors"), "stub-enhancer");
  await writeFile(
    path.join(ltxSnapshot, "distilled_lora", "ltx-2.5-22b-distilled-lora-450-bf16.safetensors"),
    "stub-dev-lora",
  );
  const { realpath } = await import("node:fs/promises");
  const canonicalLtxSnapshot = await realpath(ltxSnapshot);
  const ltxPlanned = planAnchor(plan, "ltx_2_5:q4:mlx");
  const preparedLtx = await prepareLtx25CaptureArtifacts(canonicalLtxSnapshot, [ltxPlanned]);
  const ltxEnv = ltx25ProviderEnvironment(preparedLtx, ltxPlanned, {});
  assert.equal(ltxEnv.SCENEWORKS_ADAPTER_WEIGHTS_ROOT, ltxEnv.SCENEWORKS_LTX25_ROOT);
  assert.equal(ltxEnv.SCENEWORKS_ADAPTER_REPOSITORY, ltxEnv.SCENEWORKS_LTX25_REPOSITORY);
  assert.equal(ltxEnv.SCENEWORKS_ADAPTER_REVISION, ltxEnv.SCENEWORKS_LTX25_REVISION);
  assert.equal(ltxEnv.SCENEWORKS_ADAPTER_COMPONENT_ENHANCER, preparedLtx.enhancer.root);
  const ltxAdapters = JSON.parse(ltxEnv.SCENEWORKS_ADAPTER_ADAPTERS_JSON);
  assert.equal(ltxAdapters.length, 1);
  assert.equal(ltxAdapters[0].path, preparedLtx.devAdapter.path);
  const ltxExtraInputs = JSON.parse(ltxEnv.SCENEWORKS_ADAPTER_SOURCE_INPUTS_JSON);
  assert.deepEqual(ltxExtraInputs.map((entry) => entry.role), ["enhancer", "adapter"]);

  // 4. capturePlannedCase accepts a runtime_complete fragment with generic physical_mlx sourceCapture.
  const initTinyGit = async (name) => {
    const repo = path.join(tempRoot, name);
    await mkdir(repo, { recursive: true });
    await writeFile(path.join(repo, "README.md"), `${name}\n`);
    for (const args of [
      ["init", "-q"],
      ["add", "."],
      ["commit", "-qm", `init ${name}`],
    ]) {
      const r = spawnSync("git", ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", ...args], {
        cwd: repo, encoding: "utf8",
      });
      assert.equal(r.status, 0, r.stderr);
    }
    return repo;
  };
  const swRepo = await initTinyGit("sw-repo");
  const infRepo = await initTinyGit("inf-repo");
  const rawLogDir = path.join(tempRoot, "raw-logs");
  const sourcePrefix = "docs/calibration/sw-f355-test";
  const qwenPlanned = planAnchor(plan, "qwen_image:q4:mlx");
  const pixels = Buffer.alloc(qwenPlanned.target.geometry.width * qwenPlanned.target.geometry.height * 3, 42);
  const rgbSha = createHash("sha256").update(pixels).digest("hex");
  const invSha = "a".repeat(64);
  const receiptDir = path.join(rawLogDir, ...sourcePrefix.split("/"));
  await mkdir(receiptDir, { recursive: true });
  const selectedName = `${qwenPlanned.logicalCaseId}-selected_rgb-${qwenPlanned.target.geometry.width}x${qwenPlanned.target.geometry.height}-${rgbSha}.rgb`;
  const referenceName = `${qwenPlanned.logicalCaseId}-reference_rgb-${qwenPlanned.target.geometry.width}x${qwenPlanned.target.geometry.height}-${rgbSha}.rgb`;
  const selectedLocal = path.join(receiptDir, selectedName);
  const referenceLocal = path.join(receiptDir, referenceName);
  await writeFile(selectedLocal, pixels);
  await writeFile(referenceLocal, pixels);

  const bundle = await capturePlannedCase({
    planned: qwenPlanned,
    providerCommand: ["stub-adapter"],
    sceneWorksRepo: swRepo,
    inferenceRepo: infRepo,
    rawLogDir,
    sourcePathPrefix: sourcePrefix,
    closureDigestFor: async () => "c".repeat(64),
    executeProvider: async (_cmd, _args, stdin) => {
      const req = JSON.parse(stdin);
      if (req.action === "probe") {
        return JSON.stringify({
          hardware: {
            probe: "stub",
            model: "MacBook Pro",
            chip: "Apple M3 Max",
            osVersion: "macOS 15.0",
            metalDevice: "Apple M3 Max",
            memoryBytes: 64 * 1024 ** 3,
            mlxMemoryLimitBytes: 48 * 1024 ** 3,
            wiredLimitBytes: 48 * 1024 ** 3,
          },
        });
      }
      const artifact = {
        repository: "SceneWorks/qwen-image-mlx",
        resolvedRevision: "1".repeat(40),
        variant: "q4",
        inventorySha256: invSha,
      };
      return JSON.stringify({
        status: "runtime_complete",
        strategy: qwenPlanned.strategy,
        loadShape: qwenPlanned.loadShape,
        artifact,
        sweep: { axes: [], cases: [{ parameters: qwenPlanned.strategy.parameters, result: "passed" }], rangeVerified: true },
        scenarios: [
          { name: "exact_fit", result: "passed", predictedBytes: 4 * 1024 ** 3, effectiveBudgetBytes: 4 * 1024 ** 3 },
          { name: "unknown_budget", result: "passed" },
          { name: "stale_evidence", result: "passed" },
          { name: "warm_repeat", result: "passed", reason: "identical-input warm repeat matched measured RGB output within determinism thresholds" },
          { name: "cancel", result: "not_run", reason: "runtime_complete" },
          { name: "error", result: "not_run", reason: "runtime_complete" },
          { name: "loadability", result: "passed" },
          { name: "overlay", result: "not_applicable", reason: "plain target" },
        ],
        predictedPeakBytes: { conditioning: 2 * 1024 ** 3, denoise: 4 * 1024 ** 3, decode: 3 * 1024 ** 3, overall: 4 * 1024 ** 3 },
        observedMemory: {
          conditioning: { activeBytes: 1024 ** 3, allocatorBytes: 1024 ** 3, reclaimableBytes: 0 },
          denoise: { activeBytes: 3 * 1024 ** 3, allocatorBytes: 3 * 1024 ** 3, reclaimableBytes: 0 },
          decode: { activeBytes: 2 * 1024 ** 3, allocatorBytes: 2 * 1024 ** 3, reclaimableBytes: 0 },
          overall: { activeBytes: 3 * 1024 ** 3, allocatorBytes: 3 * 1024 ** 3, reclaimableBytes: 0 },
        },
        quality: {
          contract: "registered route deterministic RGB comparison against warm repeat",
          identicalInputs: true,
          warmPasses: 2,
          result: "passed",
          maximumError: 0,
          meanError: 0,
          rootMeanSquareError: 0,
          maximumErrorThreshold: 3 / 255,
          meanErrorThreshold: 1 / 255,
          rootMeanSquareErrorThreshold: 1.5 / 255,
        },
        negativeMutation: null,
        loadability: { result: "passed", resolvedPathFingerprint: `${artifact.repository}@${artifact.resolvedRevision}:${artifact.variant}` },
        diagnostics: { adapter: "memory-mlx-adapter", execution: "executed", blockers: [], measurements: [] },
        capturedAt: "2026-12-06T00:00:00Z",
        sourceCapture: {
          kind: "physical_mlx",
          inputs: [{
            role: "base",
            path: "/stub/qwen/q4",
            bytes: 123456,
            sha256: invSha,
            repository: artifact.repository,
            resolvedRevision: artifact.resolvedRevision,
            variant: artifact.variant,
          }],
          outputs: [
            { role: "selected_rgb", path: `${sourcePrefix}/${selectedName}`, localPath: selectedLocal, sha256: rgbSha, bytes: pixels.length },
            { role: "reference_rgb", path: `${sourcePrefix}/${referenceName}`, localPath: referenceLocal, sha256: rgbSha, bytes: pixels.length },
          ],
          claims: ["memory", "quality", "negative_mutation", "lifecycle", "loadability", "overlay"],
        },
      });
    },
  });
  assert.equal(bundle.records.length, 1);
  assert.equal(bundle.records[0].status, "runtime_complete");
  assert.equal(bundle.sourceSessions.length, 1);
  assert.equal(bundle.sourceSessions[0].kind, "physical_mlx");
});
