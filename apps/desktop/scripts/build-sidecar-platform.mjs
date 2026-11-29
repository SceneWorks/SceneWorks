import { existsSync, mkdirSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { isAbsolute, join } from "node:path";

export function shouldBuildCandle(platform, desktopCandle) {
  if (platform === "linux") return true;
  return platform === "win32" && desktopCandle !== "0";
}

export function sidecarBuildPlan(platform, env = {}) {
  const candle = shouldBuildCandle(
    platform,
    env.SCENEWORKS_DESKTOP_CANDLE,
  );
  if (!candle) {
    return {
      candle,
      npmScript: "api:build:embedded",
      env: { VITE_API_BASE_URL: "" },
    };
  }

  const computeCap = env.CUDA_COMPUTE_CAP || "80";
  return {
    candle,
    npmScript: "api:build:embedded:candle",
    computeCap,
    env: { VITE_API_BASE_URL: "", CUDA_COMPUTE_CAP: computeCap },
  };
}

function ffmpegPlaceholder(platform) {
  if (platform === "linux") {
    return (
      "Static ffmpeg is not bundled on Linux yet; install ffmpeg on PATH until " +
      "Linux runtime provisioning is implemented (sc-10376).\n"
    );
  }
  return "Static ffmpeg is bundled on macOS only (sc-3767); Windows uses PATH ffmpeg.\n";
}

export function stageFfmpegPlaceholder(platform, ffmpegDir) {
  mkdirSync(ffmpegDir, { recursive: true });
  const readme = join(ffmpegDir, "README.txt");
  writeFileSync(readme, ffmpegPlaceholder(platform));
  return readme;
}

export function findMacMetallib({ exactPath, buildRoot, legacyPath }) {
  if (exactPath) {
    const file = isAbsolute(exactPath) ? statSync(exactPath, { throwIfNoEntry: false }) : null;
    if (!file?.isFile() || !file.size) {
      throw new Error(`PMETAL_METALLIB_PATH must name an absolute nonempty file: ${exactPath}`);
    }
    return exactPath;
  }

  // Preserve the source-build lookup for releases without an explicit prebuilt.
  const candidates = [];
  if (existsSync(buildRoot)) {
    for (const entry of readdirSync(buildRoot)) {
      if (!entry.startsWith("pmetal-mlx-sys-")) continue;
      const lib = join(buildRoot, entry, "out", "build", "lib", "mlx.metallib");
      if (existsSync(lib)) candidates.push([lib, statSync(lib).mtimeMs]);
    }
  }
  if (candidates.length) {
    candidates.sort((first, second) => second[1] - first[1]);
    return candidates[0][0];
  }
  return existsSync(legacyPath) ? legacyPath : null;
}
