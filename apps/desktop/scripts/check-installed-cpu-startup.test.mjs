import assert from "node:assert/strict";
import test from "node:test";

import { cpuWorkers, listeningPort, nvidiaModules } from "./check-installed-cpu-startup.mjs";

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
