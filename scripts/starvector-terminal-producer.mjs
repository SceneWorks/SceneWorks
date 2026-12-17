#!/usr/bin/env node
import { legacyUtf16Json as stable } from "./lib/canonical-json.mjs";
import { sha256 as sha } from "./lib/file-sha256.mjs";
// SC-22261 controller: all threshold decisions belong to the pinned inference validator.
import { metalChildOptions } from "./lib/apple-metal-execution-lock.mjs";
import { execFileWithFds } from "./lib/exec-file-with-fds.mjs";
import { randomUUID } from "node:crypto";
import { execFile as execFileCallback, spawn } from "node:child_process";
import { lstat, mkdir, open, readdir, readFile, stat, writeFile } from "node:fs/promises";
import { promisify } from "node:util";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { INFERENCE_REVISION, INFERENCE_SOURCE_REVISION, INFERENCE_VALIDATOR_SOURCE, RECEIPT_SCHEMA, RECEIPT_SCHEMA_SHA256, readPlanAndLock, validateInferenceValidatorSource, validateTerminalDispatchInputs } from "./starvector-terminal-campaign.mjs";
import { isExecutedModule } from "./starvector-terminal-cli.mjs";
import { fileSha256 } from "./lib/file-sha256.mjs";
import { bindRecoveryLineage, verifyExecutionPredecessor, verifyRecovery } from "./starvector-terminal-recovery.mjs";
import { assertTerminalProductWorkerReady } from "./starvector-terminal-product-service.mjs";
import { claimTerminalAttempt } from "./lib/starvector-terminal-attempt.mjs";

const execFile = promisify(execFileCallback);

const json = async (file) => JSON.parse(await readFile(file, "utf8"));
const die = (message) => { throw new Error(`starvector terminal producer: ${message}`); };
const SHA256 = /^[a-f0-9]{64}$/;
const REVISION = /^[a-f0-9]{40}$/;
const TUPLES = ["mlx:1b", "mlx:8b", "candle-cuda:1b", "candle-cuda:8b"];

// Windows cannot create the validator's colon-bearing logical tuple paths. Raw
// jobs therefore use a reversible portable spelling; the macOS sealing job
// materializes the exact validator paths in its canonical evidence tree.
const portableRelative = (relative) => relative.split("/").map((part) => part.replaceAll(":", "__colon__")).join("/");

export async function inventory(root, digestFile = fileSha256) {
  const entries = [];
  for (const name of (await readdir(root, { recursive: true })).sort()) {
    const file = path.join(root, name); const info = await lstat(file);
    if (info.isSymbolicLink()) die(`inventory rejects symlink ${name}`);
    if (info.isFile()) entries.push({ path: name.split(path.sep).join("/"), byte_size: info.size, sha256: await digestFile(file) });
  }
  // Do not use locale collation here: a receipt produced on a Windows runner must
  // hash identically to one produced on macOS regardless of the host locale.
  entries.sort((left, right) => left.path < right.path ? -1 : left.path > right.path ? 1 : 0);
  return { entries, aggregate_sha256: sha(JSON.stringify(entries)) };
}

async function git(root, args) { return (await execFile("git", ["-C", root, ...args])).stdout.trim(); }
// The pinned inference checkout lives on the models share, which reports every file as 0777.
// Its cleanliness is about content, so ignore executable-bit drift there.
async function inferenceGit(root, args) { return (await execFile("git", ["-c", "core.fileMode=false", "-C", root, ...args])).stdout.trim(); }
export async function verifyInferenceValidatorDiff(inferenceRoot, source) {
  try {
    await execFile("git", ["-C", inferenceRoot, "merge-base", "--is-ancestor", source.base_revision, source.revision]);
  } catch {
    die("inference validator source does not descend from the measured preflight revision");
  }
  const raw = (await execFile("git", ["-C", inferenceRoot, "diff", "--name-status", "-z", "--no-renames", source.base_revision, source.revision, "--"])).stdout;
  const tokens = raw.split("\0");
  if (tokens.at(-1) === "") tokens.pop();
  if (tokens.length % 2 !== 0) die("inference validator source diff is malformed");
  const changes = [];
  for (let index = 0; index < tokens.length; index += 2) {
    const status = tokens[index], file = tokens[index + 1];
    if (!["A", "M"].includes(status)) die("inference validator source diff contains a non-additive tooling change");
    changes.push({ status, path: file });
  }
  changes.sort((left, right) => left.path < right.path ? -1 : left.path > right.path ? 1 : 0);
  if (JSON.stringify(changes.map(({ path: file }) => file)) !== JSON.stringify(source.changed_paths)) {
    die("inference validator source diff escapes the sealed compatibility paths");
  }
  return { ...source, changes };
}

export async function verifyInferenceValidatorCompatibility(inferenceRoot, contract) {
  return verifyInferenceValidatorDiff(inferenceRoot, validateInferenceValidatorSource(contract));
}

export async function verifyInferenceCheckout(inferenceRoot, contract) {
  if (!inferenceRoot) die("pinned inference checkout required");
  if (contract?.receipt_schema !== RECEIPT_SCHEMA || contract?.receipt_schema_sha256 !== RECEIPT_SCHEMA_SHA256) die("selected outcome-parity receipt profile is missing or drifted");
  const source = validateInferenceValidatorSource(contract);
  if (await git(inferenceRoot, ["rev-parse", "HEAD"]) !== source.revision) die("inference checkout is not the exact validator-source revision");
  if (await inferenceGit(inferenceRoot, ["status", "--porcelain"])) die("inference checkout must be clean");
  for (const item of ["release/starvector-terminal-receipt-v1.schema.json", "release/starvector-terminal-corpus-v1.json", "scripts/release/starvector_terminal_evidence.mjs", contract.receipt_schema]) {
    const info = await lstat(path.join(inferenceRoot, item)).catch(() => null);
    if (!info?.isFile() || info.isSymbolicLink()) die(`missing pinned inference contract ${item}`);
  }
  if (await fileSha256(path.join(inferenceRoot, contract.receipt_schema)) !== contract.receipt_schema_sha256) die("selected outcome-parity receipt profile digest mismatch");
  await verifyInferenceValidatorCompatibility(inferenceRoot, contract);
  return path.join(inferenceRoot, "scripts/release/starvector_terminal_evidence.mjs");
}

export async function verifyPermanentPin(sceneWorksRoot, permanentPin, planRevision = INFERENCE_SOURCE_REVISION) {
  if (!REVISION.test(permanentPin)) die("permanent pin must be an exact 40-character SHA");
  if (permanentPin !== planRevision || permanentPin !== INFERENCE_SOURCE_REVISION) die("permanent pin does not equal the exact terminal inference source revision");
  if (await git(sceneWorksRoot, ["status", "--porcelain"])) die("SceneWorks checkout must be clean before terminal evidence");
  if (!REVISION.test(await git(sceneWorksRoot, ["rev-parse", "HEAD"]))) die("SceneWorks checkout HEAD is not immutable");
  const cargo = await readFile(path.join(sceneWorksRoot, "Cargo.toml"), "utf8");
  const match = cargo.match(/SceneWorks\/inference",\s*rev\s*=\s*"([a-f0-9]{40})"/);
  if (!match || match[1] !== permanentPin) die("permanent pin does not equal this SceneWorks Cargo inference pin");
  return permanentPin;
}

// A stable directory lock is atomic at the host filesystem level. It intentionally never
// reclaims an existing owner: a stale record is reported with its identity for explicit human
// release, avoiding the unsafe practice of unlinking another process's lock.
export async function acquireStableLease(leaseRoot, leaseHelper, permanentPin, campaignRunId) {
  if (!leaseRoot || !leaseHelper || !REVISION.test(permanentPin) || !campaignRunId) die("stable fs2 lease root/helper, pin, and campaign id required");
  await mkdir(leaseRoot, { recursive: true });
  const lock = path.join(leaseRoot, `starvector-terminal-${permanentPin}.lock`);
  const owner = { permanent_pin: permanentPin, campaign_run_id: campaignRunId, pid: process.pid, hostname: process.env.RUNNER_NAME ?? process.env.HOSTNAME ?? "unknown", created_at: new Date().toISOString() };
  const holder = spawn(leaseHelper, ["hold", lock, JSON.stringify(owner)], { stdio: ["pipe", "pipe", "pipe"] });
  let stderr = ""; holder.stderr.setEncoding("utf8"); holder.stderr.on("data", (chunk) => { stderr += chunk; });
  const ready = await new Promise((resolve, reject) => {
    holder.once("error", reject); holder.once("exit", (code) => reject(new Error(`fs2 advisory lease holder exited ${code}: ${stderr}`)));
    holder.stdout.setEncoding("utf8"); holder.stdout.once("data", (chunk) => String(chunk).trim() === "locked" ? resolve() : reject(new Error(`invalid fs2 lease readiness: ${chunk}`)));
  });
  void ready;
  return async () => {
    holder.stdin.end(); const code = await new Promise((resolve) => holder.once("exit", resolve));
    if (code !== 0) die(`fs2 advisory lease holder release failed: ${stderr}`);
  };
}

// A tuple marker is written only after all fail-closed preflight work and the
// OS lease succeed.  It deliberately survives a route failure: repeating a
// model execution under one campaign id needs an explicit new campaign, never
// a silent retry that could mix raw artifacts.
export async function claimTupleMarker(leaseRoot, permanentPin, campaignRunId, tuple) {
  await mkdir(leaseRoot, { recursive: true });
  const safeTuple = tuple.replace(/[^a-z0-9]+/gi, "-");
  const marker = path.join(leaseRoot, `starvector-terminal-${permanentPin}-${campaignRunId}-${safeTuple}.tuple.json`);
  try {
    const handle = await open(marker, "wx");
    await handle.writeFile(JSON.stringify({ permanent_pin: permanentPin, campaign_run_id: campaignRunId, tuple, started_at: new Date().toISOString() }, null, 2) + "\n");
    await handle.close();
  } catch { die(`tuple already has a terminal execution marker: ${marker}`); }
  return marker;
}

export async function validateMetricsEnvironment(metricsRoot, metricsLockSha) {
  const environmentPath = path.join(metricsRoot, "starvector-terminal-metrics-environment-v1.json");
  const environmentInfo = await lstat(environmentPath);
  if (!environmentInfo.isFile() || environmentInfo.isSymbolicLink()) die("metric environment must be a regular non-symlink file");
  const environment = await json(environmentPath);
  if (environment.metrics_lock_sha256 !== metricsLockSha || !Array.isArray(environment.packages)) die("metric environment lock identity missing");
  const required = new Map([["numpy", "2.2.6"], ["scikit-image", "0.25.2"], ["lpips", "0.1.4"], ["torch", "2.7.0"], ["torchvision", "0.22.0"], ["Pillow", "13.0.0"], ["open-clip-torch", "3.1.0"]]);
  if (environment.packages.length !== required.size || new Set(environment.packages.map((entry) => entry?.name)).size !== required.size) die("metric package inventory is not exact");
  for (const [name, version] of required) if (!environment.packages.some((entry) => entry?.name === name && entry.version === version)) die(`metric package ${name} is not exactly pinned`);
  const sources = {};
  for (const [key, expected] of [["lpips_linear", "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"], ["alexnet", "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"]]) {
    const weight = environment.weights?.[key];
    if (!weight?.path || weight.sha256 !== expected) die(`official ${key} weight does not match fixed hash`);
    sources[key] = await checkedArtifact(metricsRoot, weight.path, expected, `official ${key} weight`);
  }
  const clip = environment.clip;
  if (clip?.provider_id !== "open-clip-torch" || !clip.model || !clip.revision || !clip.checkpoint?.path || !SHA256.test(clip.checkpoint.sha256)) die("pre-provisioned OpenCLIP identity is incomplete");
  sources.clip = await checkedArtifact(metricsRoot, clip.checkpoint.path, clip.checkpoint.sha256, "pre-provisioned OpenCLIP checkpoint");
  return { ...environment, root: metricsRoot, sources };
}

export async function validateWeightsEnvironment(weightsRoot, revisions) {
  const environment = await json(path.join(weightsRoot, "starvector-terminal-weights-v1.json"));
  for (const [key, revision] of Object.entries(revisions)) {
    const model = environment.models?.[key];
    if (!model?.relative_path || model.revision !== revision || !SHA256.test(model.inventory_sha256)) die(`${key} snapshot identity missing`);
    if ((await inventory(path.join(weightsRoot, model.relative_path))).aggregate_sha256 !== model.inventory_sha256) die(`${key} inventory drifted`);
  }
  const raster = environment.prompt_raster;
  if (!raster?.provider_id || !raster.model || !raster.revision || !raster.inventory_path || !SHA256.test(raster.inventory_sha256)) die("prompt raster identity is missing from the sealed weights environment");
  const inventorySource = await checkedArtifact(weightsRoot, raster.inventory_path, raster.inventory_sha256, "prompt raster inventory");
  return { ...environment, prompt_raster: { ...raster, inventory_source: inventorySource } };
}

async function checkedArtifact(root, relative, digest, label) {
  if (!relative || path.isAbsolute(relative) || relative.split(/[\\/]/).includes("..") || !SHA256.test(digest)) die(`${label} artifact identity is invalid`);
  const file = path.join(root, ...relative.split(/[\\/]/)); const info = await lstat(file);
  if (!info.isFile() || info.isSymbolicLink() || sha(await readFile(file)) !== digest) die(`${label} artifact is missing or mismatched`);
  return file;
}

async function materializeCheckedArtifact(source, destination, digest, label) {
  let info;
  try { info = await lstat(source); } catch (error) { if (error.code === "ENOENT") die(`${label} source is missing`); throw error; }
  if (!info.isFile() || info.isSymbolicLink()) die(`${label} source must be a regular non-symlink file`);
  const bytes = await readFile(source);
  if (sha(bytes) !== digest) die(`${label} source digest drifted before materialization`);
  await mkdir(path.dirname(destination), { recursive: true });
  try {
    const existing = await lstat(destination);
    if (!existing.isFile() || existing.isSymbolicLink() || sha(await readFile(destination)) !== digest) die(`${label} destination already exists with different bytes`);
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
    await writeFile(destination, bytes, { flag: "wx" });
  }
  const copied = await lstat(destination);
  if (!copied.isFile() || copied.isSymbolicLink() || sha(await readFile(destination)) !== digest) die(`${label} materialized digest mismatched`);
}

async function materializeSharedArtifacts(output, pre, tuple) {
  if (tuple !== "candle-cuda:8b") return;
  const metricLock = path.join(pre.route.root, "release", "starvector-terminal-metrics-lock-v1.json");
  for (const relative of ["metrics/0", "metrics/1"]) await materializeCheckedArtifact(metricLock, path.join(output, ...portableRelative(relative).split("/")), pre.metrics_lock_sha256, relative);
  await materializeCheckedArtifact(pre.metrics.sources.lpips_linear, path.join(output, ...portableRelative("metrics/2").split("/")), pre.metrics.weights.lpips_linear.sha256, "metrics/2");
  await materializeCheckedArtifact(pre.metrics.sources.alexnet, path.join(output, ...portableRelative("metrics/3").split("/")), pre.metrics.weights.alexnet.sha256, "metrics/3");
  await materializeCheckedArtifact(pre.weights.prompt_raster.inventory_source, path.join(output, ...portableRelative("prompt/raster_inventory_sha256").split("/")), pre.weights.prompt_raster.inventory_sha256, "prompt raster inventory");
  await materializeCheckedArtifact(pre.metrics.sources.clip, path.join(output, ...portableRelative("prompt/clip_inventory_sha256").split("/")), pre.metrics.clip.checkpoint.sha256, "prompt CLIP inventory");
  for (const [relative, source] of Object.entries(pre.inference_preflight.sources)) {
    const entry = relative.startsWith("preflight/inventory/") ? pre.inference_preflight.receipt.inventory_artifacts.find((item) => relative.endsWith(`/${item.tier}`)) : pre.inference_preflight.receipt.hook_logs.find((item) => relative.endsWith(`/${item.backend}:${item.tier}`));
    if (!entry) die(`preflight artifact has no normalized receipt entry: ${relative}`);
    await materializeCheckedArtifact(source, path.join(output, ...portableRelative(relative).split("/")), entry.sha256, relative);
  }
}

// The inference native-provider preflight is supplied by the already-completed
// dispatch-only inference workflow.  Its source files are verified here before
// the SceneWorks tuples begin; a count-only declaration cannot become receipt
// evidence.
export async function validateInferencePreflight(inferenceRoot, permanentPin, expectedPreflight, contract) {
  const selectedContract = contract ?? {
    revision: INFERENCE_SOURCE_REVISION,
    validator_source: INFERENCE_VALIDATOR_SOURCE,
  };
  const compatibility = await verifyInferenceValidatorCompatibility(inferenceRoot, selectedContract);
  if (permanentPin !== compatibility.revision) die("permanent pin does not equal the verified validator-source revision");
  if (await git(inferenceRoot, ["rev-parse", "HEAD"]) !== compatibility.revision || await inferenceGit(inferenceRoot, ["status", "--porcelain"])) die("inference checkout is not the exact clean validator-source revision");
  const configured = process.env.STARVECTOR_TERMINAL_INFERENCE_PREFLIGHT;
  if (!configured || !path.isAbsolute(configured)) die("exact inference preflight artifact index is required");
  const indexInfo = await lstat(configured); if (!indexInfo.isFile() || indexInfo.isSymbolicLink()) die("inference preflight artifact index must be a regular file");
  const value = await json(configured), root = path.dirname(configured);
  if (value?.head_sha !== compatibility.base_revision || typeof value.workflow_run_id !== "string" || !value.workflow_run_id || !Number.isInteger(value.workflow_run_attempt) || value.workflow_run_attempt < 1 || !Array.isArray(value.inventory_artifacts) || value.inventory_artifacts.length !== 2 || !Array.isArray(value.hook_logs) || value.hook_logs.length !== 4) die("inference preflight identity is invalid");
  const inventories = new Set(), hooks = new Set(), sources = {};
  for (const entry of value.inventory_artifacts) {
    if (!["1b", "8b"].includes(entry?.tier) || inventories.has(entry.tier)) die("inference preflight inventory tiers are invalid");
    inventories.add(entry.tier); sources[`preflight/inventory/${entry.tier}`] = await checkedArtifact(root, entry.path, entry.sha256, `inference ${entry.tier} inventory`);
  }
  for (const entry of value.hook_logs) {
    const key = `${entry?.backend}:${entry?.tier}`;
    if (!TUPLES.includes(key) || hooks.has(key)) die("inference preflight hook identities are invalid");
    hooks.add(key); sources[`preflight/hook/${key}`] = await checkedArtifact(root, entry.path, entry.sha256, `inference ${key} hook`);
  }
  const receipt = { workflow_run_id: value.workflow_run_id, workflow_run_attempt: value.workflow_run_attempt, head_sha: value.head_sha, inventory_artifacts: value.inventory_artifacts.map(({ tier, sha256 }) => ({ tier, sha256 })), hook_logs: value.hook_logs.map(({ backend, tier, sha256 }) => ({ backend, tier, sha256 })) };
  const expectedReceipt = expectedPreflight && {
    workflow_run_id: expectedPreflight.workflow_run_id,
    workflow_run_attempt: expectedPreflight.workflow_run_attempt,
    head_sha: expectedPreflight.head_sha,
    inventory_artifacts: expectedPreflight.inventory_artifacts.map(({ tier, sha256 }) => ({ tier, sha256 })),
    hook_logs: expectedPreflight.hook_logs.map(({ backend, tier, sha256 }) => ({ backend, tier, sha256 })),
  };
  if (!expectedReceipt || JSON.stringify(receipt) !== JSON.stringify(expectedReceipt)) die("inference preflight does not equal the sealed terminal plan provenance");
  return { receipt, sources, compatibility };
}

export async function verifyRouteClosure(sceneWorksRoot, command) {
  if (!command || !path.isAbsolute(command)) die("source-owned current-tree production route command required");
  const resolved = path.resolve(command), root = path.resolve(sceneWorksRoot) + path.sep;
  if (!resolved.startsWith(root)) die("production route command must be built from this SceneWorks tree");
  const metric = path.join(path.dirname(resolved), "starvector-terminal-metrics.py"), contents = await readFile(resolved), metricContents = await readFile(metric);
  if (/(?:npm|pip|cargo)\s+install|huggingface-cli|\bwget\b|\bcurl\b/i.test(String(contents) + String(metricContents))) die("production route closure may not download during the campaign");
  const closure = { path: path.relative(sceneWorksRoot, resolved), sha256: sha(contents), metric_path: path.relative(sceneWorksRoot, metric), metric_sha256: sha(metricContents), sceneworks_revision: await git(sceneWorksRoot, ["rev-parse", "HEAD"]) };
  if (!REVISION.test(closure.sceneworks_revision)) die("route source tree revision missing");
  return closure;
}

async function verifyProductService(output, sceneWorksRoot, permanentPin, tuple) {
  const service = await json(path.join(output, "product-service-provenance.json"));
  if (service.sceneworks_revision !== await git(sceneWorksRoot, ["rev-parse", "HEAD"]) || service.inference_revision !== permanentPin || service.tuple !== tuple || !service.api_url?.startsWith("http://127.0.0.1:") || !SHA256.test(service.api_binary_sha256) || !service.worker_binary || typeof service.worker?.worker_id !== "string") die("source-built local API/worker provenance is missing or mismatched");
  const liveWorker = await assertTerminalProductWorkerReady(service.api_url, tuple, service.worker.worker_id);
  if (stable(liveWorker) !== stable(service.worker)) die("live terminal worker identity drifted from product service provenance");
  return service;
}

export async function preflight({ sceneWorksRoot, planPath, inferenceRoot, weightsRoot, metricsRoot, permanentPin, command, leaseHelper, output, tuple }) {
  const { plan, metrics_lock_sha256 } = await readPlanAndLock(planPath);
  const validatorSource = validateInferenceValidatorSource(plan.inference_contract);
  await verifyInferenceCheckout(inferenceRoot, plan.inference_contract); await verifyPermanentPin(sceneWorksRoot, permanentPin, validatorSource.revision);
  if (!weightsRoot || !metricsRoot) die("pre-provisioned weights and metrics roots required; network acquisition is forbidden");
  await stat(leaseHelper).catch(() => die("current-tree fs2 lease helper is missing"));
  return { plan, metrics_lock_sha256, service: await verifyProductService(output, sceneWorksRoot, permanentPin, tuple), weights: await validateWeightsEnvironment(weightsRoot, plan.model_snapshot_revisions), metrics: await validateMetricsEnvironment(metricsRoot, metrics_lock_sha256), inference_preflight: await validateInferencePreflight(inferenceRoot, permanentPin, plan.inference_preflight, plan.inference_contract), route: { ...(await verifyRouteClosure(sceneWorksRoot, command)), root: sceneWorksRoot } };
}

async function failureArtifact(output, context, error) {
  await mkdir(output, { recursive: true });
  const transcript = JSON.stringify({ ...context, status: "failed", error: String(error?.message ?? error), completed_at: new Date().toISOString() }, null, 2) + "\n";
  await writeFile(path.join(output, "controller-failure.json"), transcript);
  await writeFile(path.join(output, "controller-transcript.sha256"), sha(transcript) + "\n");
  await writeFile(path.join(output, "raw-probes-and-transcripts.json"), JSON.stringify({ hardware_probe: process.env.STARVECTOR_TERMINAL_HARDWARE_PROBE ?? null, route_transcript: "route-command-transcript.json", available_before_route_result: true }, null, 2) + "\n");
  await writeFile(path.join(output, "controller-artifacts.json"), JSON.stringify(await inventory(output), null, 2) + "\n");
}

export async function executeTuple({ sceneWorksRoot, planPath, inferenceRoot, weightsRoot, metricsRoot, leaseRoot, leaseHelper, command, output, tuple, campaignRunId = randomUUID(), permanentPin }) {
  const { plan: dispatchPlan } = await readPlanAndLock(planPath);
  validateTerminalDispatchInputs(dispatchPlan, permanentPin, campaignRunId);
  await mkdir(output, { recursive: true }); let release;
  const context = { campaign_run_id: campaignRunId, permanent_pin: permanentPin, tuple, command };
  try {
    if (!TUPLES.includes(tuple)) die("unsupported tuple");
    const pre = await preflight({ sceneWorksRoot, planPath, inferenceRoot, weightsRoot, metricsRoot, permanentPin, command, leaseHelper, output, tuple });
    const recovery = await json(path.join(sceneWorksRoot, "release/starvector-terminal-recovery-v1.json")), recoveryRoot = process.env.STARVECTOR_TERMINAL_RECOVERY_ROOT ?? path.join(process.env.RUNNER_TEMP ?? "", "starvector-recovery");
    const nativePredecessor = await verifyRecovery(recovery, recoveryRoot, { campaignRunId, permanentPin, leaseRoot: tuple.startsWith("mlx:") ? leaseRoot : undefined });
    const predecessor = await verifyExecutionPredecessor(recovery, recoveryRoot, nativePredecessor);
    release = await acquireStableLease(leaseRoot, leaseHelper, permanentPin, campaignRunId);
    await claimTerminalAttempt(leaseRoot, permanentPin, campaignRunId, { workflowRunId: process.env.GITHUB_RUN_ID, workflowRunAttempt: Number(process.env.GITHUB_RUN_ATTEMPT), predecessor });
    await claimTupleMarker(leaseRoot, permanentPin, campaignRunId, tuple);
    await materializeSharedArtifacts(output, pre, tuple);
    const route = { ...pre.route }; delete route.root;
    const controllerContext = { campaign_run_id: campaignRunId, inference_revision: INFERENCE_REVISION, permanent_pin: permanentPin, tuple, workflow_run_id: process.env.GITHUB_RUN_ID ?? null, workflow_run_attempt: Number(process.env.GITHUB_RUN_ATTEMPT ?? 0) || null, service: pre.service, route, inference_preflight: pre.inference_preflight.receipt, inference_preflight_compatibility: pre.inference_preflight.compatibility, metrics: { metrics_lock_sha256: pre.metrics_lock_sha256, packages: pre.metrics.packages, weights: pre.metrics.weights, clip: pre.metrics.clip }, prompt_raster: Object.fromEntries(Object.entries(pre.weights.prompt_raster).filter(([key]) => key !== "inventory_source")), model_revisions: pre.plan.model_snapshot_revisions, controller_started_at: new Date().toISOString() };
    const contextPath = path.join(output, "preflight-provenance.json");
    await writeFile(contextPath, JSON.stringify(controllerContext, null, 2) + "\n", { flag: "wx" });
    try {
      const linear = pre.metrics.weights.lpips_linear, alexnet = pre.metrics.weights.alexnet;
      const metricEnvironment = path.join(metricsRoot, "starvector-terminal-metrics-environment-v1.json");
      const commandResult = await executeNodeRoute(command, { env: { ...process.env, STARVECTOR_TERMINAL_RUN_ID: campaignRunId, STARVECTOR_TERMINAL_TUPLE: tuple, STARVECTOR_TERMINAL_OUTPUT: output, STARVECTOR_TERMINAL_PERMANENT_PIN: permanentPin, STARVECTOR_TERMINAL_ROUTE_CLOSURE_SHA256: pre.route.sha256, STARVECTOR_TERMINAL_CONTROLLER_CONTEXT: contextPath, STARVECTOR_TERMINAL_METRICS_ENVIRONMENT: metricEnvironment, STARVECTOR_TERMINAL_LPIPS_LINEAR: path.join(metricsRoot, linear.path), STARVECTOR_TERMINAL_LPIPS_LINEAR_SHA256: linear.sha256, STARVECTOR_TERMINAL_ALEXNET: path.join(metricsRoot, alexnet.path), STARVECTOR_TERMINAL_ALEXNET_SHA256: alexnet.sha256, TORCH_HOME: path.dirname(path.dirname(path.join(metricsRoot, alexnet.path))), HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1" }, maxBuffer: 1024 * 1024 });
      await writeFile(path.join(output, "route-command-transcript.json"), JSON.stringify({ stdout: commandResult.stdout, stderr: commandResult.stderr }, null, 2) + "\n");
    } catch (error) {
      await writeFile(path.join(output, "route-command-transcript.json"), JSON.stringify({ stdout: error.stdout ?? "", stderr: error.stderr ?? "", error: String(error.message ?? error) }, null, 2) + "\n");
      throw error;
    }
    await stat(path.join(output, "raw-results.json"));
    await writeFile(path.join(output, "tuple-controller.json"), JSON.stringify({ ...context, status: "succeeded", workflow_run_id: controllerContext.workflow_run_id, workflow_run_attempt: controllerContext.workflow_run_attempt, sceneworks_revision: pre.service.sceneworks_revision, raw_results_sha256: await fileSha256(path.join(output, "raw-results.json")), route: pre.route, metrics_lock_sha256: pre.metrics_lock_sha256 }, null, 2) + "\n", { flag: "wx" });
  } catch (error) { await failureArtifact(output, context, error); throw error; }
  finally { if (release) await release(); }
}

export function executeNodeRoute(command, options = {}) {
  // Native Windows process creation cannot interpret a JavaScript shebang.
  return execFileWithFds(process.execPath, [command], metalChildOptions(options), execFile);
}

export async function verifyTupleExecution(root, expected) {
  const controller = await json(path.join(root, "tuple-controller.json"));
  for (const key of ["campaign_run_id", "permanent_pin", "tuple", "workflow_run_id", "workflow_run_attempt", "sceneworks_revision"]) {
    if (controller[key] !== expected[key]) die(`tuple evidence belongs to another ${key}`);
  }
  if (controller.status !== "succeeded" || controller.raw_results_sha256 !== await fileSha256(path.join(root, "raw-results.json"))) die("tuple evidence does not bind successful current output bytes");
  return controller;
}

function canonicalRun(raw, tuple) {
  if (raw?.tuple !== tuple || !raw.run || typeof raw.run !== "object") die(`raw artifact for ${tuple} must carry one canonical run`);
  if (`${raw.run.backend}:${raw.run.tier}` !== tuple) die(`raw ${tuple} run identity mismatches`);
  return raw.run;
}
async function canonicalModule(inferenceRoot) { return import(pathToFileURL(path.join(inferenceRoot, "scripts/release/starvector_terminal_evidence.mjs")).href); }
export async function artifactManifestFromFiles(receipt, corpus, evidenceRoot, validator, expectedPreflightRevision) {
  const expected = validator.currentArtifactReferences(receipt, corpus, expectedPreflightRevision);
  const sizes = new Map();
  const expectedPaths = new Set(expected.map((entry) => entry.path));
  for (const entry of expected) {
    if (path.isAbsolute(entry.path) || entry.path.split("/").includes("..")) die(`unsafe canonical artifact path ${entry.path}`);
    const file = path.join(evidenceRoot, ...entry.path.split("/")); const info = await lstat(file);
    if (!info.isFile() || info.isSymbolicLink()) die(`canonical artifact is not a regular file: ${entry.path}`);
    const bytes = await readFile(file); if (sha(bytes) !== entry.sha256) die(`canonical artifact digest mismatch: ${entry.path}`);
    sizes.set(entry.path, info.size);
  }
  for (const root of ["runs", "hostile", "prompt", "metrics", "preflight", "producer"]) {
    const directory = path.join(evidenceRoot, root); try { for (const name of await readdir(directory, { recursive: true })) { const relative = `${root}/${name.split(path.sep).join("/")}`; if ((await lstat(path.join(directory, name))).isFile() && !expectedPaths.has(relative)) die(`unreferenced canonical artifact: ${relative}`); } } catch (error) { if (error.code !== "ENOENT") throw error; }
  }
  return validator.buildArtifactManifest(receipt, corpus, sizes, expectedPreflightRevision);
}

async function validateSuiteProvenance(suites, sceneWorksRoot, route) {
  const head = await git(sceneWorksRoot, ["rev-parse", "HEAD"]), execution = suites?.execution, producer = suites?.producer;
  if (!execution || execution.repository !== "SceneWorks/SceneWorks" || execution.head_sha !== head || execution.clean_tree !== true) die("suite execution does not bind this clean SceneWorks checkout");
  if (process.env.GITHUB_RUN_ID && execution.workflow_run_id !== process.env.GITHUB_RUN_ID) die("suite workflow run id does not bind this controller run");
  if (process.env.GITHUB_RUN_ATTEMPT && execution.workflow_run_attempt !== Number(process.env.GITHUB_RUN_ATTEMPT)) die("suite workflow attempt does not bind this controller run");
  if (!producer || producer.command !== route.path || !SHA256.test(producer.transcript_sha256)) die("suite producer does not bind current-tree route closure");
}

export async function consolidateCanonicalArtifacts(receipt, corpus, validator, canonicalRoot, tupleRoots, suiteRoot, expectedPreflightRevision) {
  const expected = validator.currentArtifactReferences ? validator.currentArtifactReferences(receipt, corpus, expectedPreflightRevision) : validator.buildArtifactManifest(receipt, corpus, undefined, expectedPreflightRevision).entries;
  for (const entry of expected) {
    const match = entry.path.match(/^runs\/([^/]+:[^/]+)\//);
    const sourceRoot = match ? tupleRoots.get(match[1]) : suiteRoot;
    if (!sourceRoot) die(`canonical artifact has no owning tuple/suite root: ${entry.path}`);
    await materializeCheckedArtifact(path.join(sourceRoot, ...portableRelative(entry.path).split("/")), path.join(canonicalRoot, ...entry.path.split("/")), entry.sha256, entry.path);
  }
}

export async function sealReceipt({ sceneWorksRoot, planPath, inferenceRoot, evidenceRoot, output, campaignRunId, permanentPin, syntheticFixture = false }) {
  const { plan } = await readPlanAndLock(planPath);
  validateTerminalDispatchInputs(plan, permanentPin, campaignRunId);
  const validatorSource = validateInferenceValidatorSource(plan.inference_contract);
  await verifyInferenceCheckout(inferenceRoot, plan.inference_contract); await verifyPermanentPin(sceneWorksRoot, permanentPin, validatorSource.revision);
  const rows = await readdir(evidenceRoot, { recursive: true });
  const rawFiles = rows.filter((name) => name.endsWith("raw-results.json"));
  const suiteFiles = rows.filter((name) => name.endsWith("terminal-suites.json"));
  if (suiteFiles.length !== 1) die("downloaded evidence must contain exactly one nested terminal-suites.json");
  const byTuple = new Map(), tupleRoots = new Map();
  for (const entry of rawFiles) { const raw = await json(path.join(evidenceRoot, entry)); if (TUPLES.includes(raw.tuple)) { if (byTuple.has(raw.tuple)) die(`duplicate raw tuple ${raw.tuple}`); byTuple.set(raw.tuple, canonicalRun(raw, raw.tuple)); tupleRoots.set(raw.tuple, path.dirname(path.join(evidenceRoot, entry))); } }
  if (byTuple.size !== TUPLES.length) die("downloaded evidence must contain exactly four canonical tuple runs");
  const suitePath = path.join(evidenceRoot, suiteFiles[0]);
  const suites = await json(suitePath); const route = await verifyRouteClosure(sceneWorksRoot, path.join(sceneWorksRoot, "scripts", "starvector-terminal-route.mjs"));
  await validateSuiteProvenance(suites, sceneWorksRoot, route);
  const validator = await canonicalModule(inferenceRoot);
  const corpus = await json(path.join(inferenceRoot, plan.inference_contract.corpus));
  const sceneworksRevision = await git(sceneWorksRoot, ["rev-parse", "HEAD"]);
  if (!syntheticFixture) for (const [tuple, root] of tupleRoots) {
    await verifyTupleExecution(root, { campaign_run_id: campaignRunId, permanent_pin: permanentPin, tuple, workflow_run_id: String(process.env.GITHUB_RUN_ID), workflow_run_attempt: Number(process.env.GITHUB_RUN_ATTEMPT), sceneworks_revision: sceneworksRevision });
  }
  const receipt = { schema_version: 1, campaign_run_id: campaignRunId, inference_revision: INFERENCE_REVISION, sceneworks_revision: sceneworksRevision, corpus_sha256: validator.validatePlan(corpus), execution: suites.execution, producer: suites.producer, metric_identity: suites.metric_identity, inference_preflight: suites.inference_preflight, runs: TUPLES.map((tuple) => byTuple.get(tuple)), hostile_sanitizer: suites.hostile_sanitizer, prompt_composition: suites.prompt_composition, artifact_manifest: null };
  receipt.execution.head_sha = sceneworksRevision;
  // Synthetic contract fixtures prove the canonical validator separately. Production callers
  // never set this flag and must bind each reference to a checked raw artifact file.
  let manifest;
  if (syntheticFixture) manifest = validator.buildArtifactManifest(receipt, corpus);
  else {
    const canonicalRoot = path.join(output, "canonical-evidence");
    await bindRecoveryLineage(receipt, await json(path.join(sceneWorksRoot, "release/starvector-terminal-recovery-v1.json")), (process.env.STARVECTOR_TERMINAL_RECOVERY_ROOT ?? path.join(process.env.RUNNER_TEMP ?? "", "starvector-recovery")), canonicalRoot);
    await consolidateCanonicalArtifacts(receipt, corpus, validator, canonicalRoot, tupleRoots, path.dirname(suitePath), validatorSource.base_revision);
    manifest = await artifactManifestFromFiles(receipt, corpus, canonicalRoot, validator, validatorSource.base_revision);
  }
  receipt.artifact_manifest = manifest; receipt.producer.artifact_manifest_sha256 = manifest.aggregate_sha256;
  await mkdir(output, { recursive: true }); const receiptPath = path.join(output, "terminal-receipt.json"); await writeFile(receiptPath, JSON.stringify(receipt, null, 2) + "\n");
  const validatorPath = path.join(inferenceRoot, "scripts/release/starvector_terminal_evidence.mjs");
  await execFile(process.execPath, [validatorPath, "validate-receipt", "--corpus", path.join(inferenceRoot, plan.inference_contract.corpus), "--receipt", receiptPath, "--inference-revision", INFERENCE_REVISION, "--sceneworks-revision", sceneworksRevision, ...(syntheticFixture ? [] : ["--evidence-root", path.join(output, "canonical-evidence"), "--profile-schema", path.join(inferenceRoot, plan.inference_contract.receipt_schema), "--profile-sha256", plan.inference_contract.receipt_schema_sha256, "--preflight-inference-revision", validatorSource.base_revision])]);
  await writeFile(path.join(output, "terminal-artifacts.json"), JSON.stringify(await inventory(syntheticFixture ? evidenceRoot : path.join(output, "canonical-evidence")), null, 2) + "\n");
  return receipt;
}

if (isExecutedModule(import.meta.url)) {
  const [mode, ...args] = process.argv.slice(2); const fail = (error) => { console.error(error.message); process.exitCode = 1; };
  if (mode === "run") { const [sceneWorksRoot, planPath, inferenceRoot, weightsRoot, metricsRoot, leaseRoot, leaseHelper, output, tuple, campaignRunId, permanentPin, command] = args; executeTuple({ sceneWorksRoot, planPath, inferenceRoot, weightsRoot, metricsRoot, leaseRoot, leaseHelper, output, tuple, campaignRunId, permanentPin, command }).catch(fail); }
  else if (mode === "seal") { const [sceneWorksRoot, planPath, inferenceRoot, evidenceRoot, output, campaignRunId, permanentPin] = args; sealReceipt({ sceneWorksRoot, planPath, inferenceRoot, evidenceRoot, output, campaignRunId, permanentPin }).catch(fail); }
  else fail(new Error("usage: run|seal ..."));
}
