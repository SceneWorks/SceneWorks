import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { DatabaseSync } from "node:sqlite";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { assertNoGpuHost, fixture, listeningPort } from "../../../apps/desktop/scripts/check-installed-cpu-startup.mjs";
import {
  assertCompletedCpuAnalysis, assertExactScore, assertReferenceScore, fetchLocal, imageAnalysisJobs, interpretations,
  json, legacyPowerShellEnvironment, loadInstalledImageAnalysisInputs, nativePowerShell, readPublishedDiagnostic, seedProject, stageDetector, terminal,
  verifyNetworkBoundary, waitFor,
} from "../../../apps/desktop/scripts/check-installed-image-analysis.mjs";

const execute = promisify(execFile);
const analysis = "Analyze for AI";
const advancedPreview = "Asset preview";
const simplePreview = "Image preview";
const editorFilePicker = "Open image";
const views = {
  base: ["Analyzed image", "Image as analyzed by the detector"],
  residual: ["High-pass residual", "High-pass residual over the analyzed image"],
  spectrum: ["FFT spectrum", "Two-dimensional frequency spectrum"],
  ela: ["Error Level Analysis", "Differences after JPEG recompression"],
  region: ["Regional evidence", "Regional detector evidence over the analyzed image"],
};
const save = (path, data) => writeFileSync(path, JSON.stringify(data, null, 2) + "\n");
const query = (name, type, options = {}) => ({ name, ...(type ? { type } : {}), ...options });
const button = (name, panel, options) => query(name, "Button", { panel, ...options });
const navigation = (name, options) => button(name, "Primary", options);
const terminalStatus = ({ status }) => terminal.has(status);
const isNativeControl = (control) => typeof control?.name === "string" &&
  typeof control.role === "string" && control.role.startsWith("ControlType.");
const isEmptyNativeValue = (value) => value === null ||
  (value && typeof value === "object" && !Array.isArray(value) && Object.keys(value).length === 0);

export function decodeNativeValue(action, value) {
  if (action === "panel" && value === "pending") return undefined;
  if (action === "snapshot") {
    assert.ok(Array.isArray(value) && value.every(isNativeControl), "invalid native control snapshot");
  } else if (action === "panel" || action === "find") {
    assert.ok(value === null || isNativeControl(value), `invalid native ${action} result`);
  } else {
    assert.ok(value === null || typeof value === "boolean", `invalid native ${action} result`);
  }
  return value;
}

function nativeWireShape(value) {
  const type = (item) => item === null ? "null" : Array.isArray(item) ? "array" : typeof item;
  const describe = (item) => ({
    type: type(item),
    ...(Array.isArray(item) ? { count: item.length } : {}),
    ...(item && type(item) === "object" ? {
      fields: Object.entries(item).slice(0, 12).map(([key, field]) => ({ key: key.slice(0, 48), type: type(field) })),
    } : {}),
  });
  if (!Array.isArray(value)) return describe(value);
  return {
    ...describe(value), invalidItems: value.flatMap((item, index) => isNativeControl(item) ? [] : [{ index, item }])
      .slice(0, 8).map(({ index, item }) => ({ index, shape: describe(item) })),
  };
}

export async function readNativeSnapshot(read, record, pause = delay) {
  for (let attempt = 1; ; attempt += 1) {
    const value = await read();
    try {
      return decodeNativeValue("snapshot", value);
    } catch (error) {
      record(value === "pending" ? { type: "pending" } : nativeWireShape(value));
      const unavailable = value === "pending" || isEmptyNativeValue(value) ||
        (Array.isArray(value) && value.every((item) => isNativeControl(item) || isEmptyNativeValue(item)));
      if (!unavailable || attempt === 4) throw error;
    }
    await pause(250);
  }
}

function uiAutomation(desktopPid) {
  const executable = nativePowerShell();
  const worker = spawn(executable, ["-NoLogo", "-NoProfile", "-NonInteractive", "-MTA", "-Command",
    "$ErrorActionPreference = 'Stop'; " +
    "$env:PSModulePath = Join-Path $PSHOME 'Modules'; " +
    "& $env:SW_UIA_AUTOMATION_SCRIPT -DesktopPid $env:SW_UIA_APP_PID"], {
    stdio: ["pipe", "pipe", "inherit"],
    windowsHide: true,
    env: legacyPowerShellEnvironment(executable, {
      ...process.env,
      SW_UIA_AUTOMATION_SCRIPT: fileURLToPath(new URL("./automation.ps1", import.meta.url)),
      SW_UIA_APP_PID: String(desktopPid),
    }),
  });
  let launchError;
  const invalidWire = [];
  worker.once("error", (error) => { launchError = error; });
  worker.stdin.on("error", () => {});
  const responses = createInterface({ input: worker.stdout })[Symbol.asyncIterator]();
  async function request(action, params, timeout = 8_000) {
    if (launchError) throw launchError;
    let timer;
    try {
      worker.stdin.write(JSON.stringify({ action, ...params }) + "\n");
      const result = await Promise.race([
        responses.next(),
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Error(`Windows UI Automation timed out during ${action}`)), timeout);
        }),
      ]);
      assert.ok(!result.done, "Windows UI Automation worker exited");
      const response = JSON.parse(result.value);
      if (response.error) throw new Error(`Windows UI Automation ${action}: ${response.error}`);
      return response.value;
    } catch (error) {
      worker.kill();
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }
  async function read(action, params, timeout) {
    return decodeNativeValue(action, await request(action, params, timeout));
  }
  return {
    async processIdentity() {
      const expected = process.env.SW_IMAGE_ANALYSIS_NATIVE_POWERSHELL;
      if (!expected) return {};
      assert.ok(Number.isSafeInteger(worker.pid) && worker.pid > 0, "the native automation process did not start");
      const { stdout } = await execute(nativePowerShell(), ["-NoProfile", "-NonInteractive", "-Command",
        `(Get-CimInstance Win32_Process -Filter "ProcessId = ${worker.pid}").ExecutablePath`,
      ], { timeout: 15_000, windowsHide: true, env: legacyPowerShellEnvironment(nativePowerShell()) });
      const automationExecutable = stdout.trim();
      assert.equal(automationExecutable.toLowerCase(), expected.toLowerCase(),
        "the running native automation process is outside the audited executable path");
      return { automationPid: worker.pid, automationExecutable };
    },
    find: (params) => read("find", params),
    panel: (panel) => read("panel", { panel }),
    snapshot: (panel, options = {}) => readNativeSnapshot(
      () => request("snapshot", { panel, ...options }),
      (shape) => {
        invalidWire.push({ action: "snapshot", panel, shape });
        if (invalidWire.length > 8) invalidWire.shift();
      },
    ),
    invalidWire,
    act: (action, params) => waitFor(`native ${action} ${params.name}`, () => read(action, params)),
    focus: (params) => read("focus", params, 2_500),
    close: () => worker.kill(),
  };
}

async function ownedWindowsRuntime(app, desktopPid, apiPid, webViewData) {
  const { stdout } = await execute(nativePowerShell(), ["-NoProfile", "-NonInteractive", "-Command",
    "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine | ConvertTo-Json -Compress",
  ], { timeout: 15_000, windowsHide: true, env: legacyPowerShellEnvironment(nativePowerShell()) });
  const rows = JSON.parse(stdout);
  const api = rows.find(({ ProcessId }) => ProcessId === apiPid);
  assert.equal(api?.ParentProcessId, desktopPid, "the installed desktop did not spawn the API");
  assert.equal(api.ExecutablePath.toLowerCase(), join(dirname(app), "sceneworks-api.exe").toLowerCase());
  const owned = new Set([desktopPid]);
  for (const pid of owned) {
    for (const row of rows) if (row.ParentProcessId === pid) owned.add(row.ProcessId);
  }
  const browsers = rows.filter((row) => owned.has(row.ProcessId) && row.ExecutablePath &&
    basename(row.ExecutablePath).toLowerCase() === "msedgewebview2.exe");
  const browser = browsers.find(({ CommandLine }) => CommandLine?.toLowerCase().includes(webViewData.toLowerCase()));
  if (!browser) return;
  assert.ok(browsers.every(({ ExecutablePath }) => ExecutablePath.toLowerCase() === browser.ExecutablePath.toLowerCase()));
  return { desktopPid, apiPid, apiExecutable: api.ExecutablePath, webView: browser.ExecutablePath, webViewPid: browser.ProcessId };
}

async function withInstalledApp(app, evidence, reuseSettings, callback) {
  const { env, logsDir, pidfile } = fixture(evidence, { reuseSettings, workspaceConfigured: true });
  const apiLog = join(logsDir, "api.log");
  const previous = existsSync(apiLog) ? readFileSync(apiLog, "utf8") : "";
  const webViewData = join(evidence, "webview-profile");
  mkdirSync(webViewData, { recursive: true });
  for (const key of Object.keys(env)) {
    if (key.toUpperCase().startsWith("WEBVIEW2_")) delete env[key];
  }
  env.WEBVIEW2_USER_DATA_FOLDER = webViewData;
  const child = spawn(app, [], { env, stdio: "ignore" });
  let error, ui, processes, api;
  child.once("error", (failure) => { error = failure; });
  try {
    api = await waitFor("the packaged Windows loopback API", async () => {
      if (error) throw error;
      assert.equal(child.exitCode, null, "SceneWorks exited during startup");
      if (!existsSync(apiLog)) return;
      const log = readFileSync(apiLog, "utf8");
      const port = listeningPort(log.startsWith(previous) ? log.slice(previous.length) : log);
      if (!port) return;
      const endpoint = `http://127.0.0.1:${port}`;
      const health = await json(endpoint, "/api/v1/health").catch(() => null);
      if (health?.readiness?.status !== "ready") return;
      assert.equal(health.service, "sceneworks-api");
      assert.equal(health.runtime, "rust");
      return { endpoint, health };
    }, 120_000);
    const { api: apiPid, candle_worker: candle, mlx_worker: mlx } = JSON.parse(readFileSync(pidfile, "utf8"));
    assert.ok(Number.isSafeInteger(apiPid) && apiPid > 0 && !candle && !mlx);
    processes = await waitFor("the installed App's owned WebView2 runtime", () =>
      ownedWindowsRuntime(app, child.pid, apiPid, webViewData));
    ui = uiAutomation(child.pid);
    Object.assign(processes, await ui.processIdentity());
    await waitFor("mounted React Assets navigation", () => ui.find(navigation("Assets", { includeOffscreen: true })));
    return await callback({ ...api, ui, pidfile, processes, apiLog });
  } catch (failure) {
    const path = join(evidence, "native-failure.json");
    if (!existsSync(path)) {
      save(path, {
        error: failure.message, runs: [], ...api, processes, invalidWire: ui?.invalidWire,
        tree: await ui?.snapshot(null, { includeOffscreen: true, limit: 120 }).catch(() => []),
      });
    }
    throw failure;
  } finally {
    ui?.close();
    if (child.pid && child.exitCode === null && child.signalCode === null) {
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, 5_000);
        child.once("exit", () => { clearTimeout(timer); resolve(); });
        child.kill();
      });
      assert.notEqual(child.exitCode ?? child.signalCode, null, "the task-owned Tauri process did not exit");
    }
    if (processes) await waitFor("the installed API and WebView processes to exit", () => {
      return [processes.apiPid, processes.webViewPid].every((pid) => {
        try {
          process.kill(pid, 0);
          return false;
        } catch (error) {
          if (error.code !== "ESRCH") throw error;
          return true;
        }
      });
    }, 10_000);
  }
}

const text = (tree, name) => tree.some(({ name: value }) => value === name);
const selected = (control) => control?.toggle === "On" || control?.selected === true;
const control = (tree, name) => tree.find((item) => item.name === name && item.role === "ControlType.Button");

export function editorUploadControl(tree) {
  const fileTab = tree.find(({ name, role, offscreen }) => name === "File" && role === "ControlType.TabItem" && !offscreen);
  if (!fileTab || fileTab.selected === false) return null;
  const controls = tree.filter(({ name, role, enabled, offscreen }) => enabled && !offscreen &&
    role === "ControlType.Button" && /^(?:Browse files|Choose file)(?:: No file chosen)?$/i.test(name));
  return controls.length === 1 ? controls[0] : null;
}

export function directEditorSource(tree, filename) {
  const proxyNote = "Large source scaled from";
  return Boolean(control(tree, analysis)) && !control(tree, "Source") && text(tree, filename) &&
    tree.some(({ name, role }) => role === "ControlType.Text" && (name === proxyNote || name.startsWith(`${proxyNote} `)));
}

const modeNavigation = { Advanced: "Models", Simple: "Model Manager" };

export async function ensureInterfaceMode(ui, expected) {
  async function active() {
    const tree = await ui.snapshot(null, { includeOffscreen: true, limit: 120 });
    const markers = tree.flatMap((item) => Object.entries(modeNavigation)
      .filter(([, name]) => item.name === name && item.role === "ControlType.Button")
      .map(([mode]) => ({ mode, navigation: item })));
    return markers.length === 1 ? markers[0] : null;
  }
  const current = await waitFor("the mounted workspace interface", active);
  if (current.mode === expected) return current;

  const select = await waitFor(`the ${expected} interface switch`, async () => {
    for (const target of [query(expected, "RadioButton"), button(`Switch to ${expected} UI`)]) {
      const control = await ui.find({ ...target, includeOffscreen: true });
      if (control?.enabled) return { ...target, reveal: true };
    }
  });
  await ui.act("invoke", select);
  return waitFor(`the ${expected} interface navigation after switching`, async () => {
    const actual = await active();
    return actual?.mode === expected && actual;
  });
}

async function proveVariant(ui, panel, mode) {
  const other = mode === "Original" ? "Upscaled" : "Original";
  await ui.act("invoke", query(mode, null, { panel }));
  return waitFor(`${mode} active in ${panel}`, async () => {
    const active = await ui.find(query(mode, null, { panel }));
    const inactive = await ui.find(query(other, null, { panel }));
    return selected(active) && inactive && !selected(inactive) && { active, inactive };
  });
}

function visibleNativeText(tree) {
  return tree.filter(({ offscreen }) => !offscreen)
    .map(({ name }) => name.replace(/\s+/gu, " ").trim()).filter(Boolean).join(" ");
}

export function assertNativeNumerator(tree, score) {
  const expected = score.toLocaleString(undefined, { maximumFractionDigits: 1 });
  const content = visibleNativeText(tree);
  assert.ok(content.includes("AI evidence score"), "the visible score label is missing");
  const displayed = Array.from(content.matchAll(/(?:^| )AI evidence score\s*([^\s/]+)\s*\/\s*100(?= |$)/gu));
  assert.ok(displayed.length && displayed.every(([, numerator]) => numerator === expected),
    "the visible native score numerator differs");
  assertExactScore({ numerator: displayed[0][1], denominator: "/ 100", expected });
}

export function assertNativeResult(tree, result) {
  assertNativeNumerator(tree, result.score);
  const content = ` ${visibleNativeText(tree)} `;
  assert.ok(content.includes(` ${interpretations[result.interpretation]} `), "the visible interpretation differs");
  assert.ok(content.includes(` Detector ${result.detectorVersion} `), "the visible detector version differs");
}

async function waitForNativeResult(ui, result) {
  let lastMismatch;
  return waitFor("native score, interpretation, and detector revision", async () => {
    const tree = await ui.snapshot(analysis);
    try {
      assertNativeResult(tree, result);
      return tree;
    } catch (error) {
      if (error.code !== "ERR_ASSERTION") throw error;
      lastMismatch = error;
    }
  }).catch((error) => {
    if (lastMismatch) error.message += `: ${lastMismatch.message}`;
    throw error;
  });
}

async function nativeDiagnostics(endpoint, projectId, job, result, source, ui, summary) {
  const kinds = ["base", "residual", "spectrum", ...(source.jpeg ? ["ela"] : []), ...(source.regionalExpected ? ["region"] : [])];
  assert.deepEqual(Object.keys(result.diagnostics).sort(), [...kinds].sort());
  const diagnostics = {};
  const uiViews = {};
  for (const [kind, [label, alt]] of Object.entries(views)) {
    if (!kinds.includes(kind)) {
      assert.ok(!text(summary, label), `unexpected native diagnostic control ${label}`);
      continue;
    }
    await ui.act("invoke", query(label, null, { panel: analysis }));
    const image = await waitFor(`native rendered diagnostic ${label}`, async () => {
      const active = await ui.find(query(label, null, { panel: analysis }));
      const image = await ui.find(query(alt, "Image", { panel: analysis }));
      return selected(active) && image?.rect?.[2] > 0 && image?.rect?.[3] > 0 && image;
    });
    const endpointProof = await readPublishedDiagnostic(endpoint, projectId, job, result, kind);
    if (kind !== "spectrum") {
      assert.deepEqual([endpointProof.width, endpointProof.height], source.diagnosticSize);
      const [, , renderedWidth, renderedHeight] = image.rect;
      assert.ok(Math.abs(renderedWidth - renderedHeight * endpointProof.width / endpointProof.height) <= 2,
        "the visible native diagnostic aspect ratio differs");
    }
    if (kind === "residual" || kind === "region") {
      assert.ok(uiViews.base.rect.every((value, index) => Math.abs(value - image.rect[index]) <= 2),
        "the native overlay no longer aligns with the analyzed image");
    }
    diagnostics[kind] = endpointProof;
    uiViews[kind] = image;
  }
  return { diagnostics, nativeDiagnosticViews: uiViews };
}

export function countMissingDetectorAdmissions(log) {
  return log.split("\n").filter((line) => {
    try {
      const entry = JSON.parse(line);
      return entry.event === "api_request_duration" && entry.method === "POST" &&
        entry.status === 409 && /^\/api\/v1\/projects\/[^/]+\/ai-analysis\/jobs$/.test(entry.route);
    } catch {
      return false;
    }
  }).length;
}

async function waitForFailure(ui) {
  return waitFor("visible missing-detector recovery", async () => {
    const tree = await ui.snapshot(analysis);
    const detail = tree.find(({ name }) => /^Install or repair AI Image Analysis in Model Manager.*Utility Models/i.test(name));
    return text(tree, "Analysis failed") && !text(tree, "AI evidence score") &&
      control(tree, "Try again")?.enabled && detail?.name;
  });
}

async function run(app, evidence, manifest, mode) {
  assert.ok(process.platform === "win32", "use the Windows native acceptance witness");
  assertNoGpuHost(nativePowerShell());
  const staging = mode === "--stage-detector";
  const failure = mode === "--missing-detector";
  const { spec, original, upscaled, profile, modelDigests } = loadInstalledImageAnalysisInputs(manifest, evidence, mode);
  const network = staging ? null : verifyNetworkBoundary();
  const seedPath = join(evidence, "seed.json");
  if (staging || failure) {
    await withInstalledApp(app, evidence, false, async ({ endpoint, health, pidfile, processes }) => {
      if (!staging) assert.deepEqual(verifyNetworkBoundary(pidfile), network);
      if (staging) {
        const models = await stageDetector(endpoint, profile, health.directories.data, spec.models);
        save(join(evidence, "model-stage.json"), { models, processes });
      }
      const { projectId, originalAsset, upscaledAsset } = await seedProject(endpoint, original, upscaled);
      save(seedPath, { projectId, originalAsset, upscaledAsset });
    });
    if (staging) return;
  }

  const { projectId, originalAsset, upscaledAsset } = JSON.parse(readFileSync(seedPath, "utf8"));
  const receipt = await withInstalledApp(app, evidence, true, async ({ ui, endpoint, health, pidfile, processes, apiLog }) => {
    assert.deepEqual(verifyNetworkBoundary(pidfile), network);
    const workers = await waitFor("registered CPU image analysis", async () => {
      const all = await json(endpoint, "/api/v1/workers");
      assert.ok(all.every(({ gpuId }) => gpuId === "cpu"), "a GPU worker registered");
      return all.some(({ capabilities }) => capabilities.includes("image_ai_analysis")) ? all : null;
    });
    const projects = await json(endpoint, "/api/v1/projects");
    assert.deepEqual(projects.map(({ id }) => id), [projectId]);
    const assets = await json(endpoint, `/api/v1/projects/${projectId}/assets`);
    assert.deepEqual(new Set(assets.map(({ id }) => id)), new Set([originalAsset.id, upscaledAsset.id]));
    const db = new DatabaseSync(health.directories.jobsDb, { readOnly: true });
    const jobs = imageAnalysisJobs(db);
    const currentJobs = () => jobs.all(projectId);
    const runs = [];
    async function openAdvancedPreview() {
      const interfaceMode = await ensureInterfaceMode(ui, "Advanced");
      await ui.act("invoke", navigation("Assets", { reveal: true }));
      await ui.act("double-click", button(upscaledAsset.displayName, null, { prefix: true, prefer: "smallest" }));
      await waitFor("Advanced image preview", () => ui.panel(advancedPreview));
      assert.ok(await ui.find(button("Enter full screen", advancedPreview)));
      return { interfaceMode, variant: await proveVariant(ui, advancedPreview, "Original") };
    }
    async function analyze(label, panel, source, sourceCheckpoint) {
      const before = new Set(currentJobs().map(({ id }) => id));
      await ui.act("invoke", button(analysis, panel));
      let responsiveness;
      const job = await waitFor(`${label} CPU job`, async () => {
        const next = currentJobs().filter(({ id }) => !before.has(id));
        assert.ok(next.length <= 1, "one native action must create exactly one job");
        if (next[0]?.status === "running" && !responsiveness) {
          const start = performance.now();
          if (await ui.focus(button("Cancel analysis", analysis))) {
            responsiveness = { status: "observed-active-dialog-and-focus", elapsedMs: Math.round(performance.now() - start) };
          }
        }
        return next[0] && terminalStatus(next[0]) ? next[0] : null;
      }, 300_000);
      const worker = assertCompletedCpuAnalysis(job, source, workers);
      const result = JSON.parse(job.result_json);
      assert.ok(Number.isFinite(result.score) && result.score >= 0 && result.score <= 100);
      assertReferenceScore(result.score, source.expectedScore, source.scoreTolerance);
      assert.equal(result.interpretation, source.interpretation);
      assert.equal(result.detectorVersion, spec.detectorVersion);
      const receipt = {
        label, jobId: job.id, originalSha256: job.digest, workerId: worker.id, assignedGpu: job.assigned_gpu,
        score: result.score, interpretation: result.interpretation, detectorVersion: result.detectorVersion,
        expectedScore: source.expectedScore, scoreTolerance: source.scoreTolerance, sourceCheckpoint,
        responsiveness: responsiveness ?? { status: "no-active-window-overlap-observed" }, nativeResultObserved: false,
      };
      runs.push(receipt);
      receipt.nativeSummary = await waitForNativeResult(ui, result);
      receipt.nativeResultObserved = true;
      Object.assign(receipt, await nativeDiagnostics(endpoint, projectId, job, result, source, ui, receipt.nativeSummary));
      await ui.act("invoke", button("Close", analysis));
      await waitFor("closed analysis dialog", async () => await ui.panel(analysis) === null);
      return receipt;
    }
    try {
      assert.equal(currentJobs().length, 0);
      const initial = await openAdvancedPreview();
      if (failure) {
        const refusalCount = () => countMissingDetectorAdmissions(readFileSync(apiLog, "utf8"));
        const before = refusalCount();
        await ui.act("invoke", button(analysis, advancedPreview));
        await waitFor("initial native analysis refusal", () => refusalCount() === before + 1);
        const detail = await waitForFailure(ui);
        await ui.act("invoke", button("Try again", analysis));
        await waitFor("native retry reaches analysis admission", () => refusalCount() === before + 2);
        assert.equal(await waitForFailure(ui), detail);
        assert.equal(currentJobs().length, 0, "missing-detector clicks must not enqueue an analysis job");
        const body = new FormData();
        body.append("assetId", originalAsset.id);
        const response = await fetchLocal(`${endpoint}/api/v1/projects/${projectId}/ai-analysis/jobs?requestId=${randomUUID()}`, { method: "POST", body });
        assert.equal(response.status, 409);
        const typed = await response.json();
        assert.equal(typed.code, "model_artifact_incomplete");
        assert.equal(typed.detail, detail);
        assert.equal(currentJobs().length, 0);
        await ui.act("invoke", button("Close", analysis));
        await ui.act("invoke", button("Close", advancedPreview));
        await ensureInterfaceMode(ui, "Advanced");
        await ui.act("invoke", navigation("Models", { reveal: true }));
        await ui.act("invoke", query("Utility Models", "TabItem", { prefix: true, reveal: true }));
        await ui.act("set", query("Search models", "Edit", { value: "AI Image Analysis" }));
        const modelAction = await waitFor("visible enabled AI Image Analysis download", async () => {
          const tree = await ui.snapshot();
          const action = await ui.find(button("Download", null, { prefix: true }));
          return text(tree, "AI Image Analysis") && action?.enabled && action.name;
        });
        runs.push({ label: "native missing detector and retry", sourceCheckpoint: initial,
          httpStatus: 409, code: typed.code, detail, modelAction, nativeRefusalsBeforeApiCheck: 2, retryObserved: true });
      } else {
        const first = await analyze("Advanced preview original JPEG", advancedPreview, original, initial);
        await ui.act("invoke", button("Close", advancedPreview));
        const simple = await ensureInterfaceMode(ui, "Simple");
        await ui.act("invoke", navigation("Assets", { reveal: true }));
        await ui.act("invoke", button(upscaledAsset.displayName, null, { prefix: true }));
        const upscaledSelection = await proveVariant(ui, simplePreview, "Upscaled");
        await analyze("Simple preview upscaled PNG", simplePreview, upscaled, { interfaceMode: simple, variant: upscaledSelection });
        await ui.act("invoke", button("Close preview", simplePreview));
        const catalogSelection = await openAdvancedPreview();
        await ui.act("invoke", button("Edit", advancedPreview));
        const catalog = await waitFor("Image Editor catalog source and Analyze action", async () => {
          const tree = await ui.snapshot();
          return control(tree, "Source") && control(tree, analysis) && text(tree, originalAsset.displayName) && tree;
        });
        const edited = await analyze("Image Editor catalog original JPEG", null, original, { catalogSelection, catalog });
        await ui.act("invoke", button("Open"));
        const uploadControl = await waitFor("native file upload control in Open image", async () =>
          editorUploadControl(await ui.snapshot(editorFilePicker)));
        await ui.act("invoke", button(uploadControl.name, editorFilePicker));
        const chooser = await waitFor("the desktop-owned native Open dialog and its controls", async () => {
          const dialog = await ui.panel("native-file");
          return dialog?.native?.dialogClass === "#32770" && dialog.native.fileNameHwnd > 0 && dialog.native.openHwnd > 0 && dialog;
        });
        await ui.act("set", query("File name", "Edit", { panel: "native-file", prefix: true, value: original.file }));
        await ui.act("invoke", button("Open", "native-file"));
        const direct = await waitFor("Image Editor's direct JPEG and proxy note", async () => {
          const tree = await ui.snapshot();
          return directEditorSource(tree, basename(original.file)) && tree;
        });
        const uploaded = await analyze("Image Editor native direct JPEG", null, original, {
          uploadControl, chooser, selectedFile: basename(original.file), editor: direct,
        });
        for (const repeated of [edited, uploaded]) {
          assert.equal(repeated.score, first.score);
          assert.deepEqual(repeated.diagnostics, first.diagnostics);
        }
      }
      assert.deepEqual(verifyNetworkBoundary(pidfile), network);
      return {
        platform: "win32", installedExecutable: app, ...network, transport: "Windows UI Automation",
        webViewMountObserved: true, processes, runs, modelDigests,
        scope: failure ? "missing local detector" : "qualified installed CPU analysis",
        diagnosticEvidence: "native selection and image geometry plus read-only loopback PNG digest",
      };
    } catch (error) {
      const path = join(evidence, "native-failure.json");
      const failure = { error: error.message, endpoint, health, processes, runs, invalidWire: ui.invalidWire };
      save(path, failure);
      failure.analysisModal = await ui.snapshot(analysis, { includeOffscreen: true, limit: 120 }).catch(() => []);
      if (runs.length >= 3) {
        failure.editorFilePicker = await ui.snapshot(editorFilePicker, { includeOffscreen: true, limit: 60 }).catch(() => []);
        failure.nativeFileDialog = await ui.panel("native-file").catch(() => null);
      }
      const appPane = runs.length >= 3 ? "SceneWorks - Web content" : null;
      failure.tree = await ui.snapshot(appPane, { includeOffscreen: true, limit: runs.length >= 3 ? 240 : 120 }).catch(() => []);
      save(path, failure);
      throw error;
    } finally {
      db.close();
    }
  });
  save(join(evidence, network.firewallRunId ? "image-analysis.pending.json" : "image-analysis.json"), receipt);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  const [app, evidence, fixtureJson, mode] = process.argv.slice(2);
  assert.ok(app && evidence && fixtureJson && ["--stage-detector", "--qualified", "--missing-detector"].includes(mode),
    "Usage: witness.mjs APP EVIDENCE FIXTURE --stage-detector|--qualified|--missing-detector");
  await run(resolve(app), resolve(evidence), resolve(fixtureJson), mode);
}
