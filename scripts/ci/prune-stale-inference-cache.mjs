#!/usr/bin/env node
// Prune stale SceneWorks/inference artifacts restored by Swatinem/rust-cache when a PR
// bumps the pinned inference revision. Keeping all crates.io dependencies warm while
// evicting the superseded inference revision's target/debug/deps (~10 GB uncompressed)
// prevents hosted macOS runners from exhausting disk space during pin-bump builds.
import { lstat, open, readdir, readFile, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { cargoTargetDir } from "../lib/cargo-target-dir.mjs";

const LOCK_INFERENCE_RE = /source\s*=\s*"git\+https:\/\/github\.com\/SceneWorks\/inference\?[^"#]*#([0-9a-f]{7,40})"/g;
const DEP_INFERENCE_RE = /git[\\/]checkouts[\\/]inference-[^\\/\s]+[\\/]([0-9a-f]{7,40})[\\/]/;
const HEX_REV_RE = /^[0-9a-f]{7,40}$/;

export function lockedInferenceRevs(lockText) {
  const revs = new Set();
  for (const match of lockText.matchAll(LOCK_INFERENCE_RE)) {
    revs.add(match[1].toLowerCase());
  }
  return revs;
}

export function revMatchesLocked(foundRev, lockedRevs) {
  const lower = foundRev.toLowerCase();
  if (!HEX_REV_RE.test(lower)) return true;
  for (const locked of lockedRevs) {
    if (locked.startsWith(lower) || lower.startsWith(locked)) return true;
  }
  return false;
}

const LIB_ARTIFACT_RE = /\.(?:rlib|rmeta|dylib|so|a)$/;

function depStem(fileName) {
  const first = fileName.split(".", 1)[0];
  return LIB_ARTIFACT_RE.test(fileName) && first.startsWith("lib") ? first.slice(3) : first;
}

function normalizeCrateStem(stem) {
  return stem.replaceAll("-", "_");
}

async function readPrefix(filePath, maxBytes = 8192) {
  const handle = await open(filePath, "r");
  try {
    const buf = Buffer.allocUnsafe(maxBytes);
    const { bytesRead } = await handle.read(buf, 0, maxBytes, 0);
    return buf.subarray(0, bytesRead).toString("utf8");
  } finally {
    await handle.close();
  }
}

async function safeReaddir(dirPath) {
  try {
    return await readdir(dirPath);
  } catch (err) {
    if (err && err.code === "ENOENT") return [];
    throw err;
  }
}

export async function pruneStaleInferenceCache({
  lockPath = "Cargo.lock",
  targetDir = cargoTargetDir(),
  cargoHome = process.env.CARGO_HOME || path.join(os.homedir(), ".cargo"), // dev-host: allow-path toolchain install folder
  profile = "debug",
} = {}) {
  let lockText;
  try {
    lockText = await readFile(lockPath, "utf8");
  } catch (err) {
    if (err && err.code === "ENOENT") {
      return { lockedRevs: [], removedDepsFiles: 0, removedDepsBytes: 0, removedFingerprints: 0, removedCheckouts: 0 };
    }
    throw err;
  }

  const locked = lockedInferenceRevs(lockText);
  if (locked.size === 0) {
    return { lockedRevs: [], removedDepsFiles: 0, removedDepsBytes: 0, removedFingerprints: 0, removedCheckouts: 0 };
  }

  const depsDir = path.join(targetDir, profile, "deps");
  const depEntries = await safeReaddir(depsDir);
  const byStem = new Map();
  for (const name of depEntries) {
    const stem = depStem(name);
    let list = byStem.get(stem);
    if (!list) {
      list = [];
      byStem.set(stem, list);
    }
    list.push(name);
  }

  const staleStems = new Set();
  for (const name of depEntries) {
    if (!name.endsWith(".d")) continue;
    let prefix;
    try {
      prefix = await readPrefix(path.join(depsDir, name));
    } catch {
      continue;
    }
    const match = DEP_INFERENCE_RE.exec(prefix);
    if (match && !revMatchesLocked(match[1], locked)) {
      staleStems.add(name.slice(0, -2));
    }
  }

  let removedDepsFiles = 0;
  let removedDepsBytes = 0;
  for (const stem of staleStems) {
    for (const fileName of byStem.get(stem) ?? []) {
      const fullPath = path.join(depsDir, fileName);
      try {
        const st = await lstat(fullPath);
        await rm(fullPath, { force: true });
        removedDepsFiles += 1;
        if (st.isFile()) removedDepsBytes += st.size;
      } catch (err) {
        if (!err || err.code !== "ENOENT") throw err;
      }
    }
  }

  let removedFingerprints = 0;
  if (staleStems.size > 0) {
    const staleNormalized = new Set([...staleStems].map(normalizeCrateStem));
    const fpDir = path.join(targetDir, profile, ".fingerprint");
    for (const entry of await safeReaddir(fpDir)) {
      if (staleNormalized.has(normalizeCrateStem(entry))) {
        await rm(path.join(fpDir, entry), { recursive: true, force: true });
        removedFingerprints += 1;
      }
    }
  }

  let removedCheckouts = 0;
  const checkoutsDir = path.join(cargoHome, "git", "checkouts");
  for (const repoDir of await safeReaddir(checkoutsDir)) {
    if (!repoDir.startsWith("inference-")) continue;
    const repoPath = path.join(checkoutsDir, repoDir);
    for (const revDir of await safeReaddir(repoPath)) {
      if (!HEX_REV_RE.test(revDir)) continue;
      if (!revMatchesLocked(revDir, locked)) {
        await rm(path.join(repoPath, revDir), { recursive: true, force: true });
        removedCheckouts += 1;
      }
    }
  }

  return {
    lockedRevs: [...locked].sort(),
    removedDepsFiles,
    removedDepsBytes,
    removedFingerprints,
    removedCheckouts,
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const result = await pruneStaleInferenceCache();
  const mib = (result.removedDepsBytes / (1024 * 1024)).toFixed(1);
  console.log(
    `prune-stale-inference-cache: locked=[${result.lockedRevs.map((r) => r.slice(0, 12)).join(",")}] ` +
      `removed ${result.removedDepsFiles} deps files (${mib} MiB), ` +
      `${result.removedFingerprints} fingerprint dirs, ${result.removedCheckouts} stale git checkouts`,
  );
}
