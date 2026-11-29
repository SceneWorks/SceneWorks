import assert from "node:assert/strict";
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  findMacMetallib,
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

test("macOS packages the explicit Metal library ahead of the warm Cargo target and legacy cache", (t) => {
  const temp = mkdtempSync(join(os.tmpdir(), "sceneworks-metallib-test-"));
  t.after(() => rmSync(temp, { recursive: true }));
  const buildRoot = join(temp, "build");
  const buildDir = join(buildRoot, "pmetal-mlx-sys-warm", "out", "build", "lib");
  mkdirSync(buildDir, { recursive: true });
  const warm = join(buildDir, "mlx.metallib");
  const exact = join(temp, "exact.metallib");
  const empty = join(temp, "empty.metallib");
  const legacyPath = join(temp, "legacy.metallib");
  for (const path of [warm, exact, legacyPath]) writeFileSync(path, "metal fixture");
  writeFileSync(empty, "");
  utimesSync(exact, new Date(0), new Date(0));

  assert.equal(findMacMetallib({ exactPath: exact, buildRoot, legacyPath }), exact);
  for (const exactPath of ["relative.metallib", join(temp, "missing.metallib"), empty, buildDir]) {
    assert.throws(() => findMacMetallib({ exactPath, buildRoot, legacyPath }), /PMETAL_METALLIB_PATH/);
  }
  assert.equal(findMacMetallib({ exactPath: "", buildRoot, legacyPath }), warm);
  assert.equal(findMacMetallib({ buildRoot: join(temp, "missing-build"), legacyPath }), legacyPath);
});
