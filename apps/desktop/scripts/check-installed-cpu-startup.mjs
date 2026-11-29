#!/usr/bin/env node
// Launch the packaged desktop shell on an isolated, GPU-less test host.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, readlinkSync, readdirSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { basename, join, posix, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { setTimeout as delay } from "node:timers/promises";

const windows = process.platform === "win32";

export function listeningPort(log) {
  const match = log.split("\n").find((line) => line.includes("api_listening") && line.includes("address"))
    ?.match(/address["=:\s]+127\.0\.0\.1:(\d+)\b/);
  const port = Number(match?.[1]);
  return Number.isInteger(port) && port > 0 && port <= 65535 ? port : undefined;
}

export function nvidiaModules(paths) {
  return paths.map((path) => path.split(/[/\\]/).at(-1)).filter((name) =>
    /^(?:lib)?(?:nvcuda|cuda|cublas|cudnn|cufft|curand|cusolver|cusparse|nvrtc|nvjitlink|nvml|nvidia|EGL_nvidia|GLX_nvidia|onnxruntime_providers_cuda)/i.test(name),
  );
}

export function cpuWorkers(workers) {
  assert.ok(workers.every(({ gpuId, capabilities }) =>
    gpuId === "cpu" && !capabilities.some((capability) => ["gpu", "candle", "mlx"].includes(capability)),
  ), "a GPU worker registered on the CPU fallback host");
  return workers.filter(({ status, capabilities }) =>
    status === "idle" && capabilities.includes("cpu") && capabilities.includes("model_download"),
  );
}

function powershell(command, executable = "powershell.exe") {
  return execFileSync(executable, ["-NoProfile", "-NonInteractive", "-Command", command], {
    encoding: "utf8",
    timeout: 15_000,
    windowsHide: true,
  }).trim();
}

export function assertNoGpuHost(powerShell) {
  if (windows) {
    const devices = powershell(
      "@(Get-CimInstance Win32_VideoController | Where-Object { $_.PNPDeviceID -match 'VEN_10DE' }).Count",
      powerShell,
    );
    assert.equal(devices, "0", "the witness requires a Windows host without an NVIDIA display device");
    assert.ok(!existsSync(join(process.env.SystemRoot, "System32", "nvcuda.dll")), "the host has an NVIDIA driver DLL");
  } else {
    assert.ok(!readdirSync("/dev").some((entry) => entry.startsWith("nvidia")), "the host exposes NVIDIA device nodes");
    assert.ok(!readdirSync("/sys/bus/pci/devices").some((device) =>
      readFileSync(join("/sys/bus/pci/devices", device, "vendor"), "utf8").trim() === "0x10de",
    ), "the witness requires a Linux host without an NVIDIA PCI device");
  }
}

function windowsProcessEvidence(apiPid, desktopPid) {
  return JSON.parse(powershell(
    `$api = Get-CimInstance Win32_Process -Filter "ProcessId = ${apiPid}"; ` +
    `if (-not $api) { throw "API child is missing" }; ` +
    `$children = @(Get-CimInstance Win32_Process -Filter "ParentProcessId = ${desktopPid}"); ` +
    `$apiModules = @((Get-Process -Id ${apiPid} -ErrorAction Stop).Modules.ModuleName); ` +
    `$desktopModules = @((Get-Process -Id ${desktopPid} -ErrorAction Stop).Modules.ModuleName); ` +
    "[pscustomobject]@{ executable = $api.ExecutablePath; ancestors = @($api.ParentProcessId); " +
    "apiModules = $apiModules; desktopModules = $desktopModules; children = @($children.Name) } | ConvertTo-Json -Compress",
  ));
}

export function parseLinuxProcessStat(contents) {
  // comm may contain spaces and parentheses. The kernel encloses it in one
  // pair of parentheses before writing state, parent, group, and session.
  const [state, parent, group, session] = contents.slice(contents.lastIndexOf(")") + 2).split(" ");
  return { state, parent: Number(parent), group: Number(group), session: Number(session) };
}

function linuxProcess(pid) {
  return { pid, ...parseLinuxProcessStat(readFileSync(`/proc/${pid}/stat`, "utf8")) };
}

export function linuxProcessLineage(apiPid, launcherPid, readProcess) {
  const lineage = [];
  const seen = new Set();
  for (let pid = apiPid; pid > 1 && !seen.has(pid);) {
    seen.add(pid);
    const process = readProcess(pid);
    lineage.push(process);
    if (pid === launcherPid) return lineage;
    pid = process.parent;
  }
  return lineage;
}

export function liveLinuxLaunchMembers(processes, launcherPid) {
  return processes.filter(({ session, state }) =>
    session === launcherPid && state !== "Z" && state !== "X");
}

function activeLinuxLaunch(launcherPid) {
  const processes = readdirSync("/proc").filter((entry) => /^\d+$/.test(entry)).flatMap((entry) => {
    try {
      return [linuxProcess(Number(entry))];
    } catch (error) {
      if (error.code !== "ENOENT" && error.code !== "ESRCH") throw error;
      return [];
    }
  });
  return liveLinuxLaunchMembers(processes, launcherPid);
}

function linuxExecutable(pid) {
  return readlinkSync(`/proc/${pid}/exe`);
}

export function verifyLinuxPackageIdentity({ lineage, appDir, appImage }, packagePath, launcherPid, runtimeDir) {
  const [api, desktop] = lineage;
  const launcher = lineage.at(-1);
  assert.ok(api && desktop && launcher.pid === launcherPid,
    "the API is not a descendant of the installed desktop launch");
  assert.ok(lineage.every(({ group, session }) => group === launcherPid && session === launcherPid),
    "the API lineage escaped the owned launch group");
  assert.equal(launcher.executable, packagePath, "the launch process is not the supplied package executable");
  if (runtimeDir) {
    assert.equal(appImage, packagePath, "the desktop was not extracted from the supplied AppImage");
    assert.ok(appDir && posix.dirname(appDir) === runtimeDir, "the AppImage desktop was outside the owned extraction path");
    assert.equal(desktop.executable, posix.join(appDir, "usr/bin/sceneworks-desktop"), "unexpected AppImage desktop parent");
    assert.equal(api.executable, posix.join(appDir, "usr/bin/sceneworks-api"), "the AppImage loaded an external API");
  } else {
    assert.equal(desktop.pid, launcherPid, "the installed desktop must directly own the Debian API");
    assert.equal(api.executable, posix.join(posix.dirname(packagePath), "sceneworks-api"), "the Debian desktop loaded an external API");
  }
}

function linuxProcessEvidence(apiPid, launcherPid, appImage) {
  const lineage = linuxProcessLineage(apiPid, launcherPid, (pid) =>
    ({ ...linuxProcess(pid), executable: linuxExecutable(pid) }));
  const desktop = lineage[1];
  let appDir, sourceAppImage;
  if (appImage && desktop) {
    const environment = readFileSync(`/proc/${desktop.pid}/environ`, "utf8").split("\0");
    appDir = environment.find((item) => item.startsWith("APPDIR="))?.slice("APPDIR=".length);
    sourceAppImage = environment.find((item) => item.startsWith("APPIMAGE="))?.slice("APPIMAGE=".length);
    appDir = appDir ? realpathSync(appDir) : null;
    sourceAppImage = sourceAppImage ? realpathSync(sourceAppImage) : null;
  }
  const members = activeLinuxLaunch(launcherPid).flatMap(({ pid }) => {
    try {
      return [{ pid, executable: linuxExecutable(pid) }];
    } catch (error) {
      if (error.code !== "ENOENT" && error.code !== "ESRCH") throw error;
      return [];
    }
  });
  return {
    lineage, appDir, appImage: sourceAppImage, members,
    executable: lineage[0].executable,
    children: members.map(({ executable }) => basename(executable)),
  };
}

function linuxModules(pid) {
  return [...readFileSync(`/proc/${pid}/maps`, "utf8").matchAll(/\s(\/[^\n]+)$/gm)].map((match) => match[1]);
}

async function stopLinuxLaunch(launcherPid) {
  function signal(name) {
    for (const group of new Set(activeLinuxLaunch(launcherPid).map((process) => process.group))) {
      assert.ok(Number.isSafeInteger(group) && group > 0, "invalid owned Linux process group");
      try {
        process.kill(-group, name);
      } catch (error) {
        if (error.code !== "ESRCH") throw error;
      }
    }
  }
  async function waitForExit() {
    const end = performance.now() + 2_000;
    while (activeLinuxLaunch(launcherPid).length && performance.now() < end) await delay(50);
    return activeLinuxLaunch(launcherPid);
  }
  signal("SIGTERM");
  if ((await waitForExit()).length) {
    signal("SIGKILL");
    assert.deepEqual(await waitForExit(), [], "the owned desktop session did not exit");
  }
}

export function fixture(evidenceDir, { reuseSettings = false, workspaceConfigured = false } = {}) {
  const env = Object.fromEntries(Object.entries(process.env).filter(([key]) =>
    !/^(?:SCENEWORKS_|CUDA_|ORT_|HF_|HUGGINGFACE_)/i.test(key) &&
    !["APPDIR", "APPIMAGE", "APPIMAGE_EXTRACT_AND_RUN"].includes(key),
  ));
  const profile = join(evidenceDir, "profile");
  const appData = join(profile, "roaming");
  const localData = join(profile, "local");
  const data = join(profile, "data");
  const config = join(profile, "config");
  const cache = join(profile, "cache");
  const state = join(profile, "state");
  if (windows) {
    Object.assign(env, { APPDATA: appData, LOCALAPPDATA: localData });
  } else {
    Object.assign(env, {
      XDG_CONFIG_HOME: config, XDG_DATA_HOME: data, XDG_CACHE_HOME: cache, XDG_STATE_HOME: state,
    });
  }
  const settingsDir = join(windows ? appData : config, "SceneWorks");
  const stateDir = join(windows ? appData : state, "SceneWorks");
  const logsDir = join(windows ? join(localData, "SceneWorks") : stateDir, "logs");
  mkdirSync(settingsDir, { recursive: true });
  const settingsPath = join(settingsDir, "settings.json");
  const settings = { storageConfigured: true, hfHome: join(cache, "huggingface") };
  if (workspaceConfigured) settings.setupCompleted = true;
  if (reuseSettings && existsSync(settingsPath)) {
    const staged = JSON.parse(readFileSync(settingsPath, "utf8"));
    assert.equal(staged.hfHome, settings.hfHome, "staged profile has the wrong isolated cache");
    assert.equal(staged.storageConfigured, true, "staged profile is missing its storage selection");
    if (workspaceConfigured) assert.equal(staged.setupCompleted, true, "staged profile has an unfinished setup wizard");
  } else {
    writeFileSync(settingsPath, JSON.stringify(settings), { flag: "wx" });
  }
  return {
    env, logsDir, pidfile: join(stateDir, "desktop-sidecars.json"),
    gpuRuntime: join(windows ? appData : data, "SceneWorks", "gpu-runtime"),
  };
}

function loopbackResponse(port, pathname) {
  return fetch(`http://127.0.0.1:${port}${pathname}`, {
    redirect: "error",
    signal: AbortSignal.timeout(1_500),
  });
}

async function loopback(port, pathname) {
  const response = await loopbackResponse(port, pathname);
  return response.ok ? response.json() : undefined;
}

export async function verifyEmbeddedBootstrap(get) {
  const index = await get("/");
  assert.equal(index.status, 200, "the embedded frontend index did not load");
  assert.match(index.headers.get("content-type") ?? "", /^text\/html(?:;|$)/i);
  const html = await index.text();
  assert.match(html, /<div\b[^>]*\s+id=["']root["']/i, "the frontend index has no React root");
  const entry = [...html.matchAll(/<script\b([^>]*)>/gi)]
    .map(([, attributes]) => attributes)
    .find((attributes) => /\s+type=["']module["']/i.test(attributes));
  const entryPath = entry?.match(/\s+src=["']([^"']+)["']/i)?.[1] ?? "";
  assert.match(entryPath, /^\/assets\/[a-z\d/_-]+\.m?js$/i, "the index has no built frontend module");
  const module = await get(entryPath);
  assert.equal(module.status, 200, "the embedded frontend module did not load");
  // The SPA intentionally returns its HTML index on unknown paths. A 200 alone
  // therefore gives a false pass if the entry JavaScript is missing.
  assert.match(module.headers.get("content-type") ?? "", /^(?:application|text)\/(?:java|ecma)script(?:;|$)/i,
    "the entry URL did not serve JavaScript");
  assert.ok((await module.text()).trim(), "the embedded frontend module is empty");
  return { indexPath: "/", entryPath };
}

async function runSmoke(executable, evidenceDir) {
  assert.ok(windows || process.platform === "linux", "run this witness on hosted Windows or Linux");
  assertNoGpuHost();
  const { env, logsDir, pidfile, gpuRuntime } = fixture(evidenceDir);
  const packagePath = realpathSync(executable);
  const runtimeDir = !windows && /\.AppImage$/i.test(packagePath) ? join(evidenceDir, "appimage-runtime") : null;
  if (runtimeDir) {
    mkdirSync(runtimeDir);
    env.APPIMAGE_EXTRACT_AND_RUN = "1";
    env.TMPDIR = realpathSync(runtimeDir);
  }
  const apiLog = join(logsDir, "api.log");
  const desktopLog = join(logsDir, "desktop.log");
  const child = spawn(executable, [], {
    env,
    detached: !windows,
    stdio: ["ignore", "inherit", "inherit"],
  });
  let launchError;
  child.once("error", (error) => { launchError = error; });
  try {
    const deadline = performance.now() + 120_000;
    while (performance.now() < deadline) {
      if (launchError) throw launchError;
      assert.equal(child.exitCode, null, "desktop shell exited before startup completed");
      assert.equal(child.signalCode, null, "desktop shell was terminated before startup completed");
      if (existsSync(apiLog)) {
        const port = listeningPort(readFileSync(apiLog, "utf8"));
        const health = port && await loopback(port, "/api/v1/health").catch(() => undefined);
        if (health?.readiness?.status === "ready") {
          assert.equal(health.service, "sceneworks-api");
          assert.equal(health.runtime, "rust");
          const workers = await loopback(port, "/api/v1/workers").catch(() => undefined);
          const cpu = workers && cpuWorkers(workers);
          if (cpu?.length) {
            const bootstrapAssets = await verifyEmbeddedBootstrap((path) => loopbackResponse(port, path));
            const pids = JSON.parse(readFileSync(pidfile, "utf8"));
            assert.ok(Number.isSafeInteger(pids.api) && pids.api > 0, "invalid desktop-owned API PID");
            const processEvidenceFile = join(evidenceDir, "process-evidence.json");
            if (!windows) {
              writeFileSync(processEvidenceFile, JSON.stringify({ launcherPid: child.pid, packagePath, pids }, null, 2) + "\n");
            }
            const actual = windows
              ? windowsProcessEvidence(pids.api, child.pid)
              : linuxProcessEvidence(pids.api, child.pid, Boolean(runtimeDir));
            let desktopPid = child.pid;
            let desktopExecutable = executable;
            let apiModules = actual.apiModules;
            let desktopModules = actual.desktopModules;
            if (windows) {
              assert.equal(basename(actual.executable).toLowerCase(), "sceneworks-api.exe");
              assert.ok(actual.ancestors.includes(child.pid), "the API is not a child of the installed desktop launch");
            } else {
              const { lineage, appDir, appImage, members } = actual;
              writeFileSync(processEvidenceFile, JSON.stringify({
                launcherPid: child.pid, packagePath, pids, lineage, appDir, appImage, members,
              }, null, 2) + "\n");
              verifyLinuxPackageIdentity(actual, packagePath, child.pid, runtimeDir && env.TMPDIR);
              desktopPid = lineage[1].pid;
              desktopExecutable = lineage[1].executable;
              apiModules = linuxModules(pids.api);
              desktopModules = linuxModules(desktopPid);
            }
            assert.ok(apiModules.length > 0 && desktopModules.length > 0,
              "could not inspect loaded desktop and API modules");
            assert.deepEqual(nvidiaModules([...apiModules, ...desktopModules]), [],
              "the installed desktop or portable API loaded NVIDIA libraries");
            assert.ok(!pids.candle_worker && !pids.mlx_worker, "desktop tracked a GPU worker");
            assert.ok(actual.children.every((name) => !/^sceneworks-api-candle(?:\.exe)?$/i.test(name)),
              "desktop started the Candle process");
            assert.ok(!existsSync(join(logsDir, "candle-worker.log")), "desktop started the GPU worker log");
            assert.ok(!existsSync(gpuRuntime), "no-GPU startup attempted to provision the CUDA runtime");
            const diagnosis = readFileSync(desktopLog, "utf8").split("\n").find((line) =>
              line.includes("GPU features unavailable") && line.includes("NVIDIA"),
            );
            assert.ok(diagnosis, "desktop did not report GPU fallback");
            return {
              platform: process.platform,
              scope: "Installed Tauri launch, local API, CPU utility registration, embedded frontend bootstrap assets",
              webViewMountObserved: false,
              bootstrapAssets,
              healthUrl: `http://127.0.0.1:${port}/api/v1/health`,
              desktopPid,
              ...(windows ? {} : { launcherPid: child.pid, desktopExecutable, linuxLaunchSessionExited: true }),
              apiPid: pids.api,
              packageExecutable: executable,
              apiExecutable: actual.executable,
              readiness: health.readiness.status,
              workers: cpu.map(({ id, gpuId, status, capabilities }) => ({ id, gpuId, status, capabilities })),
              nvidiaModuleCount: 0,
              gpuWorkerStarted: false,
              diagnosis,
            };
          }
        }
      }
      await delay(250);
    }
    throw new Error(`Timed out waiting for packaged desktop CPU startup. Logs: ${logsDir}`);
  } finally {
    if (windows) {
      if (child.pid && child.exitCode === null && child.signalCode === null) child.kill();
    } else {
      if (child.pid) await stopLinuxLaunch(child.pid);
      if (runtimeDir) rmSync(runtimeDir, { recursive: true, force: true });
    }
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [executable, evidenceDir] = process.argv.slice(2);
  if (!executable || !evidenceDir) throw new Error("Usage: check-installed-cpu-startup.mjs EXECUTABLE EVIDENCE_DIR");
  runSmoke(resolve(executable), resolve(evidenceDir)).then((receipt) => {
    writeFileSync(join(evidenceDir, "startup.json"), JSON.stringify(receipt, null, 2) + "\n");
    console.log(`Installed Tauri launched the ready API with ${receipt.workers.length} CPU utility worker(s) and valid bootstrap assets. WebView mount was not observed.`);
  }).catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
}
