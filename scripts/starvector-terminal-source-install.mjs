#!/usr/bin/env node
// Build the current product service, install the exact terminal model closure
// through the ordinary typed Model Manager routes, and retain the resulting
// source-produced receipts/Hugging Face cache for offline provisioning. This is
// preparation only: it never invokes a model or emits campaign evidence.
// The service's own state (app-data with its SQLite jobs database, config,
// credentials) runs in a local work root; only the finished app-data and the
// record are published to the source root, which may be a network share. The
// Hugging Face cache is model weights and is written in place under the source root.
import { randomUUID } from "node:crypto";
import { spawn } from "node:child_process";
import { cp, lstat, mkdir, rename, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { validateServiceReceipts } from "./starvector-terminal-provision.mjs";
import { isExecutedModule } from "./starvector-terminal-cli.mjs";
import { cargoBinary } from "./lib/cargo-target-dir.mjs";

const PROMPT_REVISION = "bba3ae01dfd94089f173c05edd4e1a4c551f2599";
const IDENTITIES = [
  { repo: "starvector/starvector-1b-im2svg", revision: "380ab95d25a8e9ab1dc825debe238b4953ae13b9", modelId: "starvector_1b" },
  { repo: "starvector/starvector-8b-im2svg", revision: "518beea8dcb5f7a37c5911e92d1d62a76beee7f9", modelId: "starvector_8b" },
  { repo: "SceneWorks/flux1-schnell-mlx", revision: PROMPT_REVISION, modelId: "flux_schnell", variant: "q4" },
];
const TERMINAL = new Set(["completed", "failed", "canceled"]);
const die = (message) => { throw new Error(`starvector terminal source install: ${message}`); };
const delay = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));
const childIsRunning = (child) => child.exitCode === null && child.signalCode === null;

export function sourceInstallRequests() {
  return [
    { modelId: "starvector_1b", body: { requestedGpu: "cpu" } },
    { modelId: "starvector_8b", body: { requestedGpu: "cpu" } },
    { modelId: "flux_schnell", body: { requestedGpu: "cpu", variant: "q4" } },
  ];
}

export function sourceInstallEnvironment(stateRoot, url, inherited = process.env, workRoot = stateRoot) {
  const parsed = new URL(url);
  if (!path.isAbsolute(stateRoot) || !path.isAbsolute(workRoot) || parsed.protocol !== "http:" || parsed.hostname !== "127.0.0.1" || !parsed.port) {
    die("absolute source and work roots and explicit loopback API URL are required");
  }
  const dataDir = path.join(workRoot, "app-data"), hfHome = path.join(stateRoot, "hf-home"), hub = path.join(hfHome, "hub");
  const env = {
    ...inherited,
    SCENEWORKS_API_HOST: "127.0.0.1",
    SCENEWORKS_API_PORT: parsed.port,
    SCENEWORKS_API_URL: url,
    SCENEWORKS_DATA_DIR: dataDir,
    SCENEWORKS_CONFIG_DIR: path.join(workRoot, "config"),
    SCENEWORKS_CREDENTIALS_DIR: path.join(workRoot, "credentials"),
    SCENEWORKS_JOBS_DB_PATH: path.join(dataDir, "cache", "jobs.db"),
    SCENEWORKS_GPU_ID: "cpu",
    SCENEWORKS_UTILITY_WORKERS: "1",
    SCENEWORKS_BACKEND_MLX_ENABLED: "false",
    SCENEWORKS_BACKEND_CANDLE_ENABLED: "false",
    HF_HOME: hfHome,
    HF_HUB_CACHE: hub,
    HUGGINGFACE_HUB_CACHE: hub,
  };
  for (const name of ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TRANSFORMERS_CACHE", "HF_DATASETS_CACHE", "SCENEWORKS_TERMINAL_CAMPAIGN", "SCENEWORKS_TERMINAL_NO_JOB_DOWNLOADS"]) delete env[name];
  return { env, dataDir, hfHome };
}

async function responseJson(response, context) {
  let body;
  try { body = await response.json(); } catch { die(`${context} returned non-JSON HTTP ${response.status}`); }
  if (!response.ok) die(`${context} returned HTTP ${response.status}: ${body?.detail ?? JSON.stringify(body)}`);
  return body;
}

async function waitHealthy(url, children) {
  for (let attempt = 0; attempt < 180; attempt += 1) {
    if (children.some((child) => !childIsRunning(child))) die("source-built API or worker exited during startup");
    try {
      const response = await fetch(new URL("/api/v1/health", url));
      const body = await response.json();
      if (response.ok && body?.status === "ok" && body?.readiness?.status === "ready") return body;
    } catch { /* service is still starting */ }
    await delay(1000);
  }
  die("source-built API did not become ready");
}

async function installModel(url, request, children) {
  const created = await responseJson(await fetch(new URL(`/api/v1/models/${request.modelId}/download`, url), {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(request.body),
  }), `Model Manager install ${request.modelId}`);
  if (typeof created?.id !== "string" || !created.id) die(`Model Manager install ${request.modelId} returned no job id`);
  for (let attempt = 0; attempt < 10800; attempt += 1) {
    if (children.some((child) => !childIsRunning(child))) die(`source-built API or worker exited while installing ${request.modelId}`);
    const job = await responseJson(await fetch(new URL(`/api/v1/jobs/${created.id}`, url)), `Model Manager job ${created.id}`);
    if (TERMINAL.has(job.status)) {
      if (job.status !== "completed") die(`${request.modelId} ended ${job.status}: ${job.error ?? job.message ?? "no error detail"}`);
      return { model_id: request.modelId, job_id: created.id, completed_at: job.completedAt };
    }
    await delay(2000);
  }
  die(`timed out waiting for Model Manager install ${request.modelId}`);
}

export function windowsTaskkillArguments(pid) {
  if (!Number.isSafeInteger(pid) || pid <= 0) die("cannot terminate a Windows child without a valid process id");
  return ["/PID", String(pid), "/T", "/F"];
}

async function runWindowsTaskkill(pid, timeoutMs) {
  await new Promise((resolve) => {
    const killer = spawn("taskkill.exe", windowsTaskkillArguments(pid), { stdio: "inherit", windowsHide: true });
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(() => {
      try { killer.kill("SIGKILL"); } catch { /* the helper may already have exited */ }
      finish();
    }, timeoutMs);
    killer.once("error", finish);
    killer.once("exit", finish);
  });
}

async function waitForChildExit(child, timeoutMs) {
  if (!childIsRunning(child)) return true;
  return new Promise((resolve) => {
    let timer;
    const finish = (exited) => {
      clearTimeout(timer);
      child.removeListener("exit", onExit);
      resolve(exited);
    };
    const onExit = () => finish(true);
    child.once("exit", onExit);
    timer = setTimeout(() => finish(false), timeoutMs);
    if (!childIsRunning(child)) finish(true);
  });
}

export async function stopSourceChildren(children, {
  platform = process.platform,
  taskkill = runWindowsTaskkill,
  timeoutMs = 10000,
} = {}) {
  const graceful = [...children].reverse().filter(childIsRunning);
  const gracefulExits = graceful.map((child) => waitForChildExit(child, timeoutMs));
  for (const child of graceful) {
    try { child.kill("SIGTERM"); } catch { /* escalate below */ }
  }
  await Promise.all(gracefulExits);

  const stubborn = [...children].reverse().filter(childIsRunning);
  const forcedExits = stubborn.map((child) => waitForChildExit(child, timeoutMs));
  if (platform === "win32") {
    await Promise.all(stubborn.map((child) => Promise.race([
      taskkill(child.pid, timeoutMs),
      delay(timeoutMs),
    ])));
  }
  else {
    for (const child of stubborn) {
      try { child.kill("SIGKILL"); } catch { /* report the live child below */ }
    }
  }
  await Promise.all(forcedExits);
  const livePids = children.filter(childIsRunning).map((child) => child.pid ?? "unknown");
  if (livePids.length > 0) die(`source-built API or worker did not stop (pids: ${livePids.join(", ")})`);
}

/** Copy a finished directory to a temporary name beside the destination, then rename it into place. */
export async function publishDirectory(source, destination) {
  const staging = `${destination}.publishing-${randomUUID()}`, retired = `${destination}.replaced-${randomUUID()}`;
  try {
    await cp(source, staging, { recursive: true, errorOnExist: true, force: false, verbatimSymlinks: true });
  } catch (error) { await rm(staging, { recursive: true, force: true }); throw error; }
  const previous = await lstat(destination).catch((error) => error?.code === "ENOENT" ? null : Promise.reject(error));
  if (previous) await rename(destination, retired);
  try { await rename(staging, destination); } catch (error) {
    if (previous) await rename(retired, destination);
    await rm(staging, { recursive: true, force: true });
    throw error;
  }
  if (previous) await rm(retired, { recursive: true, force: true });
}

/** Write a file under a temporary name beside the destination, then rename it into place. */
export async function publishFile(destination, text) {
  const staging = `${destination}.publishing-${randomUUID()}`;
  try { await writeFile(staging, text, { flag: "wx" }); await rename(staging, destination); }
  catch (error) { await rm(staging, { force: true }); throw error; }
}

export async function installSourceClosure({ root, stateRoot, url, workRoot = stateRoot }) {
  if (!path.isAbsolute(root)) die("absolute repository root is required");
  const binary = cargoBinary("sceneworks-rust-api", { root, profile: "debug" });
  const binaryInfo = await lstat(binary).catch(() => null);
  if (!binaryInfo?.isFile()) die(`build the current-tree product service first: ${binary}`);
  const { env, dataDir, hfHome } = sourceInstallEnvironment(stateRoot, url, process.env, workRoot);
  const publishedDataDir = path.join(stateRoot, "app-data");
  await mkdir(dataDir, { recursive: true }); await mkdir(path.join(workRoot, "config"), { recursive: true }); await mkdir(hfHome, { recursive: true });
  const api = spawn(binary, [], { cwd: root, env, stdio: "inherit" });
  const worker = spawn(binary, [], { cwd: root, env: { ...env, SCENEWORKS_WORKER_ONLY: "1" }, stdio: "inherit" });
  const children = [api, worker];
  let health, jobs = [];
  try {
    health = await waitHealthy(url, children);
    for (const request of sourceInstallRequests()) jobs.push(await installModel(url, request, children));
    await validateServiceReceipts(dataDir, hfHome, IDENTITIES);
  } finally { await stopSourceChildren(children); }
  // The service has stopped, so its SQLite database is closed before the copy.
  if (dataDir !== publishedDataDir) {
    await publishDirectory(dataDir, publishedDataDir);
    await validateServiceReceipts(publishedDataDir, hfHome, IDENTITIES);
  }
  const record = { schema_version: 1, preparation_only: true, model_execution: false, campaign_evidence: false, data_dir: publishedDataDir, hf_home: hfHome, prompt_revision: PROMPT_REVISION, jobs, health, completed_at: new Date().toISOString() };
  await publishFile(path.join(stateRoot, "source-closure.json"), `${JSON.stringify(record, null, 2)}\n`);
  return record;
}

if (isExecutedModule(import.meta.url)) {
  const [root, stateRoot, url, workRoot] = process.argv.slice(2);
  installSourceClosure({ root, stateRoot, url, workRoot: workRoot || stateRoot }).catch((error) => { console.error(error.message); process.exitCode = 1; });
}
