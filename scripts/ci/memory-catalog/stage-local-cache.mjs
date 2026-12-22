// Select exactly the manifest-pinned files the requested catalog anchors need.
// The pinned inference repository owns the disk-space, copy and cache-blob verification.
import path from "node:path";
import { fileURLToPath } from "node:url";
import { realpath, stat } from "node:fs/promises";
import { spawnSync } from "node:child_process";
import { planAnchor } from "../../memory-calibration-harness.mjs";
import { anchorDownloadTargets, readManifestModels, readPlan, snapshotPath } from "../../measure-memory-catalog.mjs";

export function localStageCopies(keys, plan, models) {
  if (keys.length === 0) throw new Error("Local staging requires explicit MLX anchor keys");
  const copies = new Map();
  for (const key of keys) {
    const planned = planAnchor(plan, key);
    if (planned.backend !== "mlx") throw new Error(`${key}: local catalog staging supports MLX`);
    const { targets, unfetchable } = anchorDownloadTargets({ ...planned.target, backend: planned.backend }, models);
    if (unfetchable.length || targets.length === 0) {
      throw new Error(`${key}: cannot select pinned files for staging: ${unfetchable.join("; ")}`);
    }
    for (const target of targets) {
      if (!/^[0-9a-f]{40}$/.test(target.revision ?? "")) {
        throw new Error(`${key}: ${target.repo} has no pinned snapshot revision`);
      }
      const snapshot = snapshotPath("", target.repo, target.revision);
      const globs = copies.get(snapshot) ?? new Set();
      for (const glob of target.include?.length ? target.include : ["**/*"]) globs.add(glob);
      copies.set(snapshot, globs);
    }
  }
  return [...copies].map(([snapshot, globs]) => [snapshot, ...globs]);
}

async function main() {
  const [rootList, destination, inferenceRepo, anchors] = process.argv.slice(2);
  if (!rootList || !path.isAbsolute(destination ?? "") || !path.isAbsolute(inferenceRepo ?? "")) {
    throw new Error("Local staging requires Hugging Face hub roots, an absolute scratch destination and the pinned inference checkout");
  }
  const keys = (anchors ?? "").split(",").map(key => key.trim()).filter(Boolean);
  const copies = localStageCopies(keys, await readPlan(), await readManifestModels());
  const hubs = rootList.split("\n").map(root => root.trim()).filter(Boolean);
  let sourceHub;
  for (const hub of hubs) {
    const installed = await Promise.all(copies.map(([snapshot]) =>
      stat(path.join(hub, snapshot)).then(entry => entry.isDirectory()).catch(() => false)));
    if (installed.every(Boolean)) {
      sourceHub = await realpath(hub);
      break;
    }
  }
  if (!sourceHub) throw new Error("No supplied cache contains every pinned snapshot required for local staging");
  const script = path.join(inferenceRepo, "scripts", "ci", "stage_snapshots_locally.py");
  const result = spawnSync("python3.12", [
    "-I", script, "--hub", sourceHub, "--dest", destination,
    ...copies.flatMap(copy => ["--copy", ...copy]),
  ], { encoding: "utf8", stdio: ["ignore", "pipe", "inherit"] });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`Verified local snapshot staging failed (exit ${result.status})`);
  const staged = await realpath(result.stdout.trim());
  if (staged !== sourceHub && staged !== await realpath(destination)) {
    throw new Error(`Snapshot stager returned an unexpected hub: ${staged}`);
  }
  if (staged.includes("\n")) throw new Error("Snapshot hub path contains a newline");
  process.stdout.write(`${staged}\n`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
