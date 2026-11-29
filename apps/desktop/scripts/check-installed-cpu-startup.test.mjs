import assert from "node:assert/strict";
import test from "node:test";

import { cpuWorkers, listeningPort, nvidiaModules, verifyEmbeddedBootstrap } from "./check-installed-cpu-startup.mjs";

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
