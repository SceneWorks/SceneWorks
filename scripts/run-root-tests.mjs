import { readdirSync } from "node:fs";
import path from "node:path";
import { availableParallelism } from "node:os";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
// Desktop owns its own runner and dependencies. Generated output, dependencies, and
// agent checkouts are not repository tests; never follow symlinked directories.
// Named target-* directories are isolated Cargo caches and may mutate during discovery.
const skipped = new Set([".git", ".claude", "node_modules", "target", "dist"]);
export function discoverRootTests(dir = root) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name);
    const relative = path.relative(root, full).split(path.sep).join("/");
    if (entry.isDirectory()) {
      return skipped.has(entry.name) || entry.name.startsWith("target-") || relative === "apps/desktop" ? [] : discoverRootTests(full);
    }
    return entry.isFile() && entry.name.endsWith(".test.mjs") ? [relative] : [];
  }).sort();
}
export function rootTestConcurrency(parallelism = availableParallelism()) {
  return Math.min(4, parallelism);
}
export function rootTestGroups(files = discoverRootTests()) {
  if (!files.length || new Set(files).size !== files.length) {
    throw new Error("Root test inventory is empty or duplicated");
  }
  return [files];
}
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  for (const tests of rootTestGroups()) {
    const result = spawnSync(process.execPath, ["--test", `--test-concurrency=${rootTestConcurrency()}`, ...tests], { cwd: root, stdio: "inherit" });
    if (result.error) throw result.error;
    if (result.status !== 0) { process.exitCode = result.status ?? 1; break; }
  }
}
