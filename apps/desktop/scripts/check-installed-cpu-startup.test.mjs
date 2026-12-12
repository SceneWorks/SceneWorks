import assert from "node:assert/strict";
import test from "node:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  cpuWorkers, fixture, linuxProcessLineage, listeningPort, liveLinuxLaunchMembers, nvidiaModules,
  parseLinuxProcessStat, verifyEmbeddedBootstrap, verifyLinuxPackageIdentity,
} from "./check-installed-cpu-startup.mjs";

test("finds the bound loopback port in the API bootstrap event", () => {
  assert.equal(listeningPort("unrelated address=0.0.0.0:1\nevent=api_listening address=127.0.0.1:4711"), 4711);
  assert.equal(listeningPort('{"fields":{"event":"api_listening","address":"127.0.0.1:4096"}}'), 4096);
  assert.equal(listeningPort("event=api_listening address=0.0.0.0:4711"), undefined);
  assert.equal(listeningPort("event=api_listening address=127.0.0.1:65536"), undefined);
});

test("matches loaded Linux and Windows NVIDIA modules but allows CPU-only modules", () => {
  assert.deepEqual(nvidiaModules([
    "/usr/lib/libcuda.so.1",
    "/usr/lib/libEGL_nvidia.so.0",
    "C:\\Windows\\System32\\nvcuda.dll",
    "C:\\CUDA\\bin\\cuBLAS64_12.dll",
    "onnxruntime_providers_cuda.dll",
    "onnxruntime.dll",
    "/usr/lib/libwebkit2gtk-4.1.so.0",
  ]), ["libcuda.so.1", "libEGL_nvidia.so.0", "nvcuda.dll", "cuBLAS64_12.dll", "onnxruntime_providers_cuda.dll"]);
});

test("waits for an idle CPU utility worker and rejects any GPU registration", () => {
  const cpu = { gpuId: "cpu", capabilities: ["cpu", "model_download"], status: "idle" };
  assert.deepEqual(cpuWorkers([cpu, { ...cpu, status: "busy" }]), [cpu]);
  assert.deepEqual(cpuWorkers([{ ...cpu, capabilities: ["cpu"] }]), []);
  assert.throws(() => cpuWorkers([{ ...cpu, gpuId: "0", status: "offline" }]), /GPU worker registered/);
  assert.throws(() => cpuWorkers([{ ...cpu, capabilities: ["cpu", "candle"] }]), /GPU worker registered/);
});

const index = '<div id="root"></div><script type="module" crossorigin src="/assets/index-k4no7.js"></script>';
const htmlResponse = (body) => new Response(body, { headers: { "Content-Type": "text/html; charset=utf-8" } });
const jsResponse = (body) => new Response(body, { headers: { "Content-Type": "text/javascript" } });

test("verifies the built module path from the packaged index", async () => {
  const requests = [];
  const result = await verifyEmbeddedBootstrap((path) => {
    requests.push(path);
    return path === "/" ? htmlResponse(index) : jsResponse("import './shared.js';");
  });
  assert.deepEqual(requests, ["/", "/assets/index-k4no7.js"]);
  assert.deepEqual(result, { indexPath: "/", entryPath: "/assets/index-k4no7.js" });
});

test("rejects an HTML fallback for a missing asset and an empty module", async () => {
  await assert.rejects(verifyEmbeddedBootstrap(() => htmlResponse(index)), /did not serve JavaScript/);
  await assert.rejects(
    verifyEmbeddedBootstrap((path) => path === "/" ? htmlResponse(index) : jsResponse(" ")),
    /module is empty/,
  );
});

test("rejects a development or remote entry without requesting it", async () => {
  for (const src of ["/src/main.jsx", "//example.org/assets/index-abc.js"]) {
    await assert.rejects(verifyEmbeddedBootstrap((path) => {
      assert.equal(path, "/");
      return htmlResponse(index.replace("/assets/index-k4no7.js", src));
    }), /no built frontend module/);
  }
});

const launcherPid = 120;
const packagePath = "/packages/SceneWorks.AppImage";
const runtimeDir = "/proof/runtime";
const appDir = `${runtimeDir}/appimage_extracted_fixture`;
const api = `${appDir}/usr/bin/sceneworks-api`;
const desktop = `${appDir}/usr/bin/sceneworks-desktop`;

function proc(pid, parent, executable, options = {}) {
  return { pid, parent, executable, group: launcherPid, session: launcherPid, state: "S", ...options };
}

test("walks real Linux stat field order through the AppImage launcher", () => {
  assert.deepEqual(parseLinuxProcessStat("142 (desktop (test) )) S 120 120 120 0 0"), {
    state: "S", parent: 120, group: 120, session: 120,
  });
  const records = [
    proc(145, 142, api), proc(142, launcherPid, desktop), proc(launcherPid, 7, packagePath),
  ];
  const lineage = linuxProcessLineage(145, launcherPid, (pid) => records.find((item) => item.pid === pid));
  assert.deepEqual(lineage.map(({ pid }) => pid), [145, 142, launcherPid]);
  assert.doesNotThrow(() => verifyLinuxPackageIdentity({ lineage, appDir, appImage: packagePath },
    packagePath, launcherPid, runtimeDir));
});

test("rejects an AppImage whose desktop, sidecar, or launcher comes from another package", () => {
  const lineage = [proc(145, 142, api), proc(142, launcherPid, desktop), proc(launcherPid, 7, packagePath)];
  const verify = (path, changed = lineage) => verifyLinuxPackageIdentity({ lineage: changed, appDir, appImage: path },
    packagePath, launcherPid, runtimeDir);
  assert.throws(() => verify("/foreign/SceneWorks.AppImage"), /not extracted from the supplied AppImage/);
  assert.throws(() => verify(packagePath, [proc(145, 142, "/usr/bin/sceneworks-api"), ...lineage.slice(1)]), /external API/);
  assert.throws(() => verify(packagePath, [lineage[0], proc(142, launcherPid, "/usr/bin/sceneworks-desktop"), lineage[2]]),
    /unexpected AppImage desktop parent/);
  assert.throws(() => verify(packagePath, [...lineage.slice(0, 2), proc(launcherPid, 7, "/foreign/SceneWorks.AppImage")]),
    /not the supplied package/);
  assert.throws(() => verify(packagePath, [lineage[0], proc(142, launcherPid, desktop, { session: 99 }), lineage[2]]),
    /escaped the owned launch group/);
  assert.throws(() => verify(packagePath, lineage.slice(0, 2)), /not a descendant/);
});

test("retains direct Debian ownership and detects a cycle without accepting it as ancestry", () => {
  const installed = "/usr/bin/sceneworks-desktop";
  const lineage = [proc(145, launcherPid, "/usr/bin/sceneworks-api"), proc(launcherPid, 7, installed)];
  assert.doesNotThrow(() => verifyLinuxPackageIdentity({ lineage }, installed, launcherPid));
  assert.throws(() => verifyLinuxPackageIdentity({ lineage: [proc(145, launcherPid, "/home/sceneworks-api"), lineage[1]] },
    installed, launcherPid), /external API/);
  const cycle = linuxProcessLineage(145, launcherPid, (pid) => proc(pid, pid === 145 ? 142 : 145, api));
  assert.deepEqual(cycle.map(({ pid }) => pid), [145, 142]);
  assert.throws(() => verifyLinuxPackageIdentity({ lineage: cycle }, installed, launcherPid), /not a descendant/);
});

test("cleanup tracks only live processes in the detached launch session", () => {
  const wrapper = proc(launcherPid, 7, packagePath, { state: "Z" });
  const desktop = proc(142, 1, appDir);
  const helper = proc(143, 142, appDir, { group: 143 });
  const foreign = proc(200, 1, "/usr/bin/sceneworks-api", { group: 200, session: 200 });
  assert.deepEqual(liveLinuxLaunchMembers([wrapper, desktop, helper, foreign], launcherPid), [desktop, helper]);
});

test("sets the completed workspace marker only in installed analysis profiles and checks staged profiles", () => {
  const temporary = mkdtempSync(join(tmpdir(), "sw-cpu-profile-"));
  try {
    const settings = ({ env }) => JSON.parse(readFileSync(
      join(process.platform === "win32" ? env.APPDATA : env.XDG_CONFIG_HOME, "SceneWorks", "settings.json"), "utf8",
    ));
    const boot = join(temporary, "boot");
    const analysis = join(temporary, "analysis");
    assert.equal(settings(fixture(boot)).setupCompleted, undefined);
    assert.throws(() => fixture(boot, { reuseSettings: true, workspaceConfigured: true }), /unfinished setup wizard/);
    assert.equal(settings(fixture(analysis, { workspaceConfigured: true })).setupCompleted, true);
    assert.equal(settings(fixture(analysis, { reuseSettings: true, workspaceConfigured: true })).setupCompleted, true);
  } finally {
    rmSync(temporary, { recursive: true });
  }
});
