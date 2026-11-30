#!/usr/bin/env node
// Stages minimal files required by Tauri's build-script resource validation for
// desktop crate tests/lints. `tauri build` still runs the real beforeBuildCommand.
import { execFileSync } from "node:child_process";
import { chmodSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const desktopDir = resolve(scriptDir, "..");

const triple = execFileSync("rustc", ["-vV"], { encoding: "utf8" }).match(
  /host:\s*(\S+)/,
)?.[1];

if (!triple) {
  console.error("stage-test-sidecars: could not determine host target triple");
  process.exit(1);
}

const exe = triple.includes("windows") ? ".exe" : "";
const binariesDir = join(desktopDir, "binaries");
mkdirSync(binariesDir, { recursive: true });

for (const name of ["sceneworks-api", "sceneworks-api-candle"]) {
  const path = join(binariesDir, `${name}-${triple}${exe}`);
  writeFileSync(
    path,
    `SceneWorks CI placeholder for ${name}; replaced by tauri beforeBuildCommand during packaging.\n`,
  );
  if (!exe) {
    chmodSync(path, 0o755);
  }
  console.log(`stage-test-sidecars: staged ${path}`);
}

if (triple.includes("windows")) {
  const redistDir = join(binariesDir, "msvc-runtime");
  mkdirSync(redistDir, { recursive: true });
  // Packaging replaces this exact file with the official Visual C++ runtime.
  writeFileSync(join(redistDir, "msvcp140.dll"), "SceneWorks build-script test placeholder.\n");
}

// Only the bundled resource dirs (tauri.conf.json `bundle.resources`) need a
// placeholder for the build-script resource validation. The CUDA/onnxruntime GPU
// runtime is no longer bundled — it's downloaded on first run (cuda_provision.rs) —
// so there's no `cuda` resource glob to satisfy. `mlx` holds the MLX metallib on
// macOS (a placeholder elsewhere, sc-10349) but is a declared resource glob on
// every platform, so it needs a placeholder here too or Tauri's build.rs panics
// ("glob pattern mlx/**/* … didn't match any files") during the desktop tests/lints.
for (const dir of ["onnxruntime", "ffmpeg", "mlx"]) {
  const path = join(desktopDir, dir);
  mkdirSync(path, { recursive: true });
  writeFileSync(
    join(path, "README.txt"),
    "SceneWorks CI placeholder for desktop crate tests/lints; packaging stages real resources.\n",
  );
  console.log(`stage-test-sidecars: staged ${path}`);
}
