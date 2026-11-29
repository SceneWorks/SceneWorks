import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { setTimeout as delay } from "node:timers/promises";
import { assertNoGpuHost, cpuWorkers, fixture, listeningPort } from "../../../apps/desktop/scripts/check-installed-cpu-startup.mjs";

const execute = promisify(execFile);

async function waitFor(description, predicate) {
  const deadline = performance.now() + 45_000;
  while (performance.now() < deadline) {
    const result = await predicate();
    if (result) return result;
    await delay(250);
  }
  throw new Error(`Timed out waiting for ${description}`);
}

async function json(url) {
  const response = await fetch(url, { redirect: "error", signal: AbortSignal.timeout(1_500) });
  assert.equal(response.status, 200);
  return response.json();
}

const [appArg, evidenceArg] = process.argv.slice(2);
assert.ok(process.platform === "win32" && process.env.RUNNER_ENVIRONMENT === "github-hosted",
  "run this probe on a fresh GitHub-hosted Windows desktop");
assert.ok(appArg && evidenceArg, "Usage: probe.mjs INSTALLED_APP EVIDENCE_DIR");
assertNoGpuHost();
const app = resolve(appArg);
const evidence = resolve(evidenceArg);
const { env, logsDir, pidfile } = fixture(evidence, { workspaceConfigured: true });
const webViewData = join(evidence, "webview-profile");
mkdirSync(webViewData);
for (const key of Object.keys(env)) {
  if (key.toUpperCase().startsWith("WEBVIEW2_")) delete env[key];
}
env.WEBVIEW2_USER_DATA_FOLDER = webViewData;
const child = spawn(app, [], { env, stdio: "ignore" });
let launchError;
child.once("error", (error) => { launchError = error; });
const apiLog = join(logsDir, "api.log");
const phases = { app, webViewData, appPid: child.pid, scope: "Native Windows accessibility transport without learned work" };
try {
  await waitFor("native Windows desktop launch", () => {
    if (launchError) throw launchError;
    assert.equal(child.exitCode, null, "the installed Tauri app exited");
    return child.pid;
  });
  const native = execute(
    "powershell.exe", ["-NoLogo", "-NoProfile", "-NonInteractive", "-MTA", "-File",
      fileURLToPath(new URL("./probe-ui.ps1", import.meta.url)),
      "-DesktopPid", String(child.pid), "-WebViewData", webViewData, "-Evidence", join(evidence, "webview-session.json")],
    { timeout: 90_000, windowsHide: true },
  );
  // Observe both independent boundaries. Retain the native receipt even if the
  // API fails before readiness, and the API phase if accessibility is unavailable.
  const result = await Promise.allSettled([native, (async () => {
    const port = await waitFor("the API listening event", () => existsSync(apiLog) && listeningPort(readFileSync(apiLog, "utf8")));
    const origin = `http://127.0.0.1:${port}`;
    await waitFor("the packaged API and in-process CPU worker", async () => {
      const health = await json(origin + "/api/v1/health").catch(() => null);
      if (health?.readiness?.status !== "ready") return;
      assert.equal(health.service, "sceneworks-api");
      assert.equal(health.runtime, "rust");
      const workers = await json(origin + "/api/v1/workers");
      return cpuWorkers(workers).length;
    });
    const { api, candle_worker: candle, mlx_worker: mlx } = JSON.parse(readFileSync(pidfile, "utf8"));
    assert.ok(Number.isSafeInteger(api) && api > 0 && !candle && !mlx, "expected a portable API without GPU workers");
    phases.apiPid = api;
    const { stdout } = await execute("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command",
      `Get-CimInstance Win32_Process -Filter "ProcessId = ${api}" | Select-Object ParentProcessId,ExecutablePath | ConvertTo-Json -Compress`,
    ], { timeout: 15_000, windowsHide: true });
    const process = JSON.parse(stdout);
    assert.equal(process.ParentProcessId, child.pid);
    assert.equal(process.ExecutablePath.toLowerCase(), join(dirname(app), "sceneworks-api.exe").toLowerCase());
    phases.apiExecutable = process.ExecutablePath;
    phases.apiReady = true;
    return origin;
  })()]);
  for (const outcome of result) {
    if (outcome.status === "rejected") throw outcome.reason;
  }
  const projects = await json(result[1].value + "/api/v1/projects");
  assert.ok(projects.some(({ name }) => name === "Installed Windows UI probe"),
    "the native UI action did not create the isolated workspace");
  phases.workspaceCreatedViaUia = true;
} catch (error) {
  phases.error = error.message;
  phases.nativeProcess = { code: error.code, signal: error.signal, killed: error.killed, stderr: error.stderr?.slice(-4_000) };
  throw error;
} finally {
  if (child.pid && child.exitCode === null) child.kill();
  writeFileSync(join(evidence, "native-probe.json"), JSON.stringify(phases, null, 2) + "\n");
}
