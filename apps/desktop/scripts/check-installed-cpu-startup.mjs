#!/usr/bin/env node
// Launch the packaged desktop shell on an isolated, GPU-less test host.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, readlinkSync, readdirSync, writeFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";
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

function powershell(command) {
  return execFileSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", command], {
    encoding: "utf8",
    timeout: 15_000,
    windowsHide: true,
  }).trim();
}

function assertNoGpuHost() {
  if (windows) {
    const devices = powershell(
      "@(Get-CimInstance Win32_VideoController | Where-Object { $_.PNPDeviceID -match 'VEN_10DE' }).Count",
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

function processEvidence(apiPid, desktopPid) {
  assert.ok(Number.isSafeInteger(apiPid) && apiPid > 0, "invalid desktop-owned API PID");
  if (windows) {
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
  const ancestors = [];
  for (let pid = apiPid; pid > 1 && !ancestors.includes(pid);) {
    const stat = readFileSync(`/proc/${pid}/stat`, "utf8");
    pid = Number(stat.slice(stat.lastIndexOf(")") + 2).split(" ")[1]);
    ancestors.push(pid);
    if (pid === desktopPid) break;
  }
  const children = [...new Set([ancestors[0], desktopPid].flatMap((parent) => {
    const tasks = `/proc/${parent}/task`;
    return readdirSync(tasks).flatMap((thread) => {
      try {
        return readFileSync(`${tasks}/${thread}/children`, "utf8").trim().split(/\s+/).filter(Boolean);
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
        return [];
      }
    });
  }))].flatMap((pid) => {
    try {
      return [basename(readlinkSync(`/proc/${pid}/exe`))];
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
      return [];
    }
  });
  const modules = (pid) => [...readFileSync(`/proc/${pid}/maps`, "utf8").matchAll(/\s(\/[^\n]+)$/gm)]
    .map((match) => match[1]);
  return {
    executable: readlinkSync(`/proc/${apiPid}/exe`),
    ancestors,
    children,
    apiModules: modules(apiPid),
    desktopModules: modules(ancestors[0]),
  };
}

function fixture(evidenceDir) {
  const env = Object.fromEntries(Object.entries(process.env).filter(([key]) =>
    !/^(?:SCENEWORKS_|CUDA_|ORT_|HF_|HUGGINGFACE_)/i.test(key),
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
      APPIMAGE_EXTRACT_AND_RUN: "1",
    });
  }
  const settingsDir = join(windows ? appData : config, "SceneWorks");
  const stateDir = join(windows ? appData : state, "SceneWorks");
  const logsDir = join(windows ? join(localData, "SceneWorks") : stateDir, "logs");
  mkdirSync(settingsDir, { recursive: true });
  writeFileSync(join(settingsDir, "settings.json"), JSON.stringify({
    storageConfigured: true,
    hfHome: join(cache, "huggingface"),
  }), { flag: "wx" });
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
            const actual = processEvidence(pids.api, child.pid);
            assert.equal(basename(actual.executable).toLowerCase(), windows ? "sceneworks-api.exe" : "sceneworks-api");
            assert.ok(actual.ancestors.includes(child.pid), "the API is not a child of the installed desktop launch");
            assert.ok(actual.apiModules.length > 0 && actual.desktopModules.length > 0,
              "could not inspect loaded desktop and API modules");
            assert.deepEqual(nvidiaModules([...actual.apiModules, ...actual.desktopModules]), [],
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
            writeFileSync(join(evidenceDir, "startup.json"), JSON.stringify({
              platform: process.platform,
              scope: "Installed Tauri launch, local API, CPU utility registration, embedded frontend bootstrap assets",
              webViewMountObserved: false,
              bootstrapAssets,
              healthUrl: `http://127.0.0.1:${port}/api/v1/health`,
              desktopPid: child.pid,
              apiPid: pids.api,
              packageExecutable: executable,
              apiExecutable: actual.executable,
              readiness: health.readiness.status,
              workers: cpu.map(({ id, gpuId, status, capabilities }) => ({ id, gpuId, status, capabilities })),
              nvidiaModuleCount: 0,
              gpuWorkerStarted: false,
              diagnosis,
            }, null, 2) + "\n");
            console.log(`Installed Tauri launched the ready API with ${cpu.length} CPU utility worker(s) and valid bootstrap assets. WebView mount was not observed.`);
            return;
          }
        }
      }
      await delay(250);
    }
    throw new Error(`Timed out waiting for packaged desktop CPU startup. Logs: ${logsDir}`);
  } finally {
    if (windows) {
      if (child.pid && child.exitCode === null && child.signalCode === null) child.kill();
    } else if (child.pid) {
      // The AppImage wrapper can leave the real desktop and API in its group.
      try { process.kill(-child.pid, "SIGTERM"); } catch (error) {
        if (error.code !== "ESRCH") throw error;
      }
    }
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [executable, evidenceDir] = process.argv.slice(2);
  if (!executable || !evidenceDir) throw new Error("Usage: check-installed-cpu-startup.mjs EXECUTABLE EVIDENCE_DIR");
  runSmoke(resolve(executable), resolve(evidenceDir)).catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
}
