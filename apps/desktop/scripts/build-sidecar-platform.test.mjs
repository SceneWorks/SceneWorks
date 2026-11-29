import assert from "node:assert/strict";
import {
  mkdtempSync,
  readFileSync,
  rmSync,
} from "node:fs";
import os from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  sidecarBuildPlan,
  stageFfmpegPlaceholder,
} from "./build-sidecar-platform.mjs";

const scriptsDir = dirname(fileURLToPath(import.meta.url));

test("Linux plans the embedded candle API build with compute capability 80", () => {
  assert.deepEqual(sidecarBuildPlan("linux"), {
    candle: true,
    npmScript: "api:build:embedded:candle",
    computeCap: "80",
    env: { VITE_API_BASE_URL: "", CUDA_COMPUTE_CAP: "80" },
  });
  assert.deepEqual(sidecarBuildPlan("linux", { SCENEWORKS_DESKTOP_CANDLE: "0" }), {
    candle: true,
    npmScript: "api:build:embedded:candle",
    computeCap: "80",
    env: { VITE_API_BASE_URL: "", CUDA_COMPUTE_CAP: "80" },
  });
  assert.equal(
    sidecarBuildPlan("linux", { CUDA_COMPUTE_CAP: "90" }).computeCap,
    "90",
  );
});

test("Windows preserves its candle opt-out", () => {
  assert.equal(sidecarBuildPlan("win32").candle, true);
  assert.equal(
    sidecarBuildPlan("win32", { SCENEWORKS_DESKTOP_CANDLE: "1" }).candle,
    true,
  );
  assert.deepEqual(
    sidecarBuildPlan("win32", { SCENEWORKS_DESKTOP_CANDLE: "0" }),
    {
      candle: false,
      npmScript: "api:build:embedded",
      env: { VITE_API_BASE_URL: "" },
    },
  );
});

test("macOS preserves its non-candle MLX build", () => {
  assert.deepEqual(sidecarBuildPlan("darwin"), {
    candle: false,
    npmScript: "api:build:embedded",
    env: { VITE_API_BASE_URL: "" },
  });
});

test("all platforms package ONNX Runtime and ffmpeg resources", () => {
  const config = JSON.parse(readFileSync(join(scriptsDir, "..", "tauri.conf.json"), "utf8"));
  const windows = JSON.parse(readFileSync(join(scriptsDir, "..", "tauri.windows.conf.json"), "utf8"));
  assert.equal(windows.bundle.resources["binaries/msvc-runtime/*.dll"], "./");
  for (const glob of config.bundle.resources) {
    const directory = glob.split("/")[0];
    assert.equal(windows.bundle.resources[directory], directory, `Windows must package ${glob}`);
  }
  for (const glob of ["onnxruntime/**/*", "ffmpeg/**/*"]) {
    assert.ok(config.bundle.resources.includes(glob));
  }
});

test("off-Mac packagers stage platform-specific ffmpeg guidance", (t) => {
  const tempDir = mkdtempSync(join(os.tmpdir(), "sceneworks-sidecar-test-"));
  t.after(() => rmSync(tempDir, { recursive: true }));
  for (const [platform, expected] of [["linux", /PATH.*sc-10376/], ["win32", /Windows uses PATH ffmpeg/]]) {
    const file = stageFfmpegPlaceholder(platform, join(tempDir, platform, "ffmpeg"));
    assert.match(readFileSync(file, "utf8"), expected);
  }
});
