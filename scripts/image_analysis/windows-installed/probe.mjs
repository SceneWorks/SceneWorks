import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { setTimeout as delay } from "node:timers/promises";
import { assertNoGpuHost, cpuWorkers, fixture, listeningPort } from "../../../apps/desktop/scripts/check-installed-cpu-startup.mjs";

import { legacyPowerShellEnvironment } from "../../../apps/desktop/scripts/check-installed-image-analysis.mjs";

const execute = promisify(execFile);

function powershellCommand(executable, command, { env, ...options }) {
  const pending = execute(executable, ["-NoLogo", "-NoProfile", "-NonInteractive", "-MTA", "-Command", command],
    { windowsHide: true, ...options, env: legacyPowerShellEnvironment(executable, env) });
  pending.child.stdin.end();
  return pending;
}

// This command runs under the normal Windows PowerShell policy. Use an
// independent entry marker so a timeout can be assigned to the startup,
// trust and policy check, or actual UI Automation script.
const nativeProbeCommand = `
$ErrorActionPreference = 'Stop'
$modulePathOnEntry = $env:PSModulePath
$env:PSModulePath = Join-Path $PSHOME 'Modules'
@{ phase = 'command-entered'; pid = $PID } | ConvertTo-Json |
    Set-Content -LiteralPath (Join-Path $env:SW_UIA_EVIDENCE 'native-command-started.json')
$self = Get-Process -Id $PID
$policy = @{
    phase = 'before-security-import'
    executable = $self.Path
    sessionId = $self.SessionId
    userInteractive = [Environment]::UserInteractive
    languageMode = [string]$ExecutionContext.SessionState.LanguageMode
    edition = $PSVersionTable.PSEdition
    version = [string]$PSVersionTable.PSVersion
    psHome = $PSHOME
    modulePathOnEntry = $modulePathOnEntry
    legacyModulePath = $env:PSModulePath
    inheritedModulePath = $env:SW_UIA_PARENT_MODULE_PATH
}
$policyPath = Join-Path $env:SW_UIA_EVIDENCE 'native-command-policy.json'
function Save-Policy { $policy | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $policyPath }
$manifest = Join-Path $env:PSModulePath 'Microsoft.PowerShell.Security/Microsoft.PowerShell.Security.psd1'
$policy.securityModuleManifest = $manifest
Save-Policy
try {
    Import-Module -Name $manifest -ErrorAction Stop
    $policy.securityModule = (Get-Module -Name Microsoft.PowerShell.Security).Path
} catch {
    $policy.securityImportError = $_.Exception.Message
    Save-Policy
    throw
}
$policy.phase = 'before-policy-read'
Save-Policy
try {
    $policy.effectiveExecutionPolicy = [string](Get-ExecutionPolicy)
    $policy.executionPolicies = @(Get-ExecutionPolicy -List | Select-Object Scope, ExecutionPolicy)
} catch {
    $policy.policyReadError = $_.Exception.Message
}
$policy.phase = 'before-signature'
Save-Policy
$signature = Get-AuthenticodeSignature -LiteralPath $self.Path
$policy.hasStandardMicrosoftSignature = $signature.Status -eq 'Valid' -and
    $signature.SignerCertificate.Subject -match 'Microsoft Corporation'
$policy.phase = 'before-script'
Save-Policy
if ($self.Path -ne $env:SW_UIA_POWERSHELL -or -not $policy.hasStandardMicrosoftSignature) {
    throw 'The probe must run under the stock Microsoft-signed System32 Windows PowerShell'
}
$arguments = @{
    DesktopPid = $env:SW_UIA_APP_PID
    WebViewData = $env:SW_UIA_WEBVIEW_DATA
    Evidence = Join-Path $env:SW_UIA_EVIDENCE 'webview-session.json'
}
& $env:SW_UIA_PROBE_SCRIPT @arguments
`;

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
assert.ok(process.env.SystemRoot, "the Windows system directory is unavailable");
const powerShell = realpathSync(join(process.env.SystemRoot, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"));
assertNoGpuHost(powerShell);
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
  const native = powershellCommand(powerShell, nativeProbeCommand, {
    timeout: 90_000,
    env: {
      ...process.env,
      SW_UIA_PARENT_MODULE_PATH: Object.entries(process.env).find(([key]) => key.toLowerCase() === "psmodulepath")?.[1] ?? "",
      SW_UIA_POWERSHELL: powerShell,
      SW_UIA_PROBE_SCRIPT: fileURLToPath(new URL("./probe-ui.ps1", import.meta.url)),
      SW_UIA_APP_PID: String(child.pid),
      SW_UIA_WEBVIEW_DATA: webViewData,
      SW_UIA_EVIDENCE: evidence,
    },
  });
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
    phases.loopbackApiReady = true;
    const { stdout } = await powershellCommand(powerShell,
      `Get-CimInstance Win32_Process -Filter "ProcessId = ${api}" | Select-Object ParentProcessId,ExecutablePath | ConvertTo-Json -Compress`,
      { timeout: 15_000 });
    const process = JSON.parse(stdout);
    assert.equal(process.ParentProcessId, child.pid);
    assert.equal(process.ExecutablePath.toLowerCase(), join(dirname(app), "sceneworks-api.exe").toLowerCase());
    phases.apiExecutable = process.ExecutablePath;
    phases.apiReady = true;
    return origin;
  })()]);
  if (result[1].status === "rejected") phases.controlFailure = result[1].reason.message;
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
