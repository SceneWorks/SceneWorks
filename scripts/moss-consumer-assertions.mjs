#!/usr/bin/env node
import { sha256 as digest } from "./lib/file-sha256.mjs";
// Closed S1/S2 consumer assertion proof. This driver never runs an integration/default/ignored
// test, never writes a preflight stamp, and accepts no operator-supplied command or mutation.
import { spawn, spawnSync } from "node:child_process";
import { readFileSync, writeFileSync, utimesSync, mkdirSync, renameSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const REGISTRY_PATH = "scripts/moss-consumer-assertions.cases.json";
export const MUTABLE_FILES = [
  "crates/sceneworks-core/src/training.rs",
  "crates/sceneworks-core/src/training_engine.rs",
  "crates/sceneworks-core/src/lora_family.rs",
  "crates/sceneworks-core/src/jobs_store/routing/catalog.rs",
  "crates/sceneworks-core/src/jobs_store/routing/candle.rs",
  "crates/sceneworks-core/src/jobs_store/routing/mlx.rs",
  "crates/sceneworks-core/src/registry/route_bindings.rs",
  "config/manifests/registry/route-policy.json",
  "crates/sceneworks-worker/src/training_jobs.rs",
  "crates/sceneworks-options/src/training_validation.rs",
];
export const TESTS = {
  target: ["sceneworks-core", "training::moss_training_s1_tests::moss_targets_keep_explicit_checkpoint_and_method_choices"],
  library: ["sceneworks-core", "lora_family::moss_training_adapter_tests::moss_adapters_apply_on_both_base_and_sft"],
  scheduler: ["sceneworks-core", "jobs_store::routing::catalog::moss_native_training_routing_tests::moss_exact_checkpoint_adapters_route_to_both_native_lanes_not_generic"],
  catalog: ["sceneworks-core", "jobs_store::routing::catalog::tests::routed_model_lists_match_typed_policy"],
  matrix: ["sceneworks-core", "registry::trainer_routes::tests::moss_trainer_routes_match_product_targets"],
  thin: ["sceneworks-worker", "training_jobs::tests::moss_shared_finalization_defaults_strict_options_and_preserves_explicit_sampler"],
  protocol: ["sceneworks-worker", "training_jobs::tests::moss_native_requests_keep_official_bf16_source_and_requested_compute_for_both_methods"],
};
const fail = message => { throw new Error(`MOSS consumer assertions: ${message}`); };
const requireFact = (value, message) => { if (!value) fail(message); };
export { digest };
const SHA = /^[0-9a-f]{40}$/;

// Byte-scoped Rust patching, not regex replacement across a crate. Ignore braces in comments,
// strings, raw strings and character literals; ambiguous anchors are failures, never skips.
export function bodySpan(text, anchor, start = 0, requireUnique = true) {
  const first = text.indexOf(anchor, start);
  requireFact(first >= 0 && (!requireUnique || text.indexOf(anchor, first + anchor.length) === -1), `missing/ambiguous anchor: ${anchor}`);
  const opening = text.indexOf("{", first + anchor.length - 1);
  requireFact(opening >= 0, "body opening missing");
  let depth = 1;
  for (let i = opening + 1; i < text.length; i += 1) {
    if (text.startsWith("//", i)) { const end = text.indexOf("\n", i); i = end < 0 ? text.length : end; continue; }
    if (text.startsWith("/*", i)) {
      let nesting = 1; i += 2;
      while (i < text.length && nesting) { if (text.startsWith("/*", i)) { nesting += 1; i += 2; } else if (text.startsWith("*/", i)) { nesting -= 1; i += 2; } else i += 1; }
      requireFact(nesting === 0, "unclosed comment"); i -= 1; continue;
    }
    const raw = /^r(#+)?"/.exec(text.slice(i));
    if (raw) { const closing = `"${raw[1] ?? ""}`; const end = text.indexOf(closing, i + raw[0].length); requireFact(end >= 0, "unclosed raw string"); i = end + closing.length - 1; continue; }
    if (text[i] === '"') { for (i += 1; i < text.length; i += 1) { if (text[i] === "\\") i += 1; else if (text[i] === '"') break; } continue; }
    if (text[i] === "'") { const character = /^'(?:\\u\{[0-9a-fA-F]+\}|\\.|[^'\\])'/u.exec(text.slice(i)); if (character) { i += character[0].length - 1; continue; } }
    if (text[i] === "{") depth += 1;
    else if (text[i] === "}" && --depth === 0) return [opening + 1, i];
  }
  fail(`unclosed body: ${anchor}`);
}

export function patchText(text, patch) {
  let left = 0, right = text.length;
  if (patch.anchor) [left, right] = bodySpan(text, patch.anchor);
  const section = text.slice(left, right);
  if (patch.op === "body") return text.slice(0, left) + `\n${patch.new}\n` + text.slice(right);
  requireFact(patch.op === "replace" && patch.old && patch.old !== patch.new, "invalid fixed patch");
  requireFact(section.split(patch.old).length - 1 === 1, `patch must match exactly once: ${patch.old}`);
  return text.slice(0, left) + section.replace(patch.old, patch.new) + text.slice(right);
}

export function loadRegistry(root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..")) {
  const bytes = readFileSync(path.join(root, REGISTRY_PATH));
  const spec = JSON.parse(bytes);
  requireFact(spec.schema_version === 2 && Array.isArray(spec.cases) && spec.cases.length === 75 && !Object.hasOwn(spec, "carried"), "closed 75-case executed registry required");
  const ids = new Set();
  for (const item of spec.cases) {
    requireFact(/^SW-[A-Za-z0-9-]+$/.test(item.id) && !ids.has(item.id), "duplicate/invalid case id"); ids.add(item.id);
    requireFact(Array.isArray(item.tests) && item.tests.length > 0 && item.tests.every(key => Object.hasOwn(TESTS, key)), "unknown exact test selector");
    requireFact(Array.isArray(item.patches) && item.patches.length > 0 && item.patches.every(patch => MUTABLE_FILES.includes(patch.file) && ["replace", "body"].includes(patch.op)), "patch outside closed source scope");
  }
  return { ...spec, registry_sha256: digest(bytes) };
}

export function parseTestResult(output, exit, exact, expected) {
  const summaries = [...output.matchAll(/test result: (ok|FAILED)\. ([0-9]+) passed; ([0-9]+) failed; ([0-9]+) ignored;/g)];
  requireFact(summaries.length === 1 && !/error\[E[0-9]+\]|error: could not compile|could not execute process/.test(output), "compile/error/zero-summary is not an assertion proof");
  const [, state, passed, failed, ignored] = summaries[0];
  const record = { passed: Number(passed), failed: Number(failed), ignored: Number(ignored), exit_code: exit };
  const markers = output.split("\n").filter(value => value.startsWith(`test ${exact} ... `));
  requireFact(markers.length === 1, "selected exact test marker missing or duplicated");
  const line = markers[0];
  const failedMarker = line.includes("FAILED") || output.split("\n").some(value => value === "FAILED");
  const passedMarker = line.endsWith("ok") || output.split("\n").some(value => value === "ok");
  if (expected === "red") requireFact(Number.isInteger(exit) && exit > 0 && state === "FAILED" && record.passed === 0 && record.failed === 1 && record.ignored === 0 && failedMarker && /panicked at|assertion .*failed/.test(output), "mutant survived, selected no test, or failed outside its assertion");
  else requireFact(exit === 0 && state === "ok" && record.passed === 1 && record.failed === 0 && record.ignored === 0 && passedMarker, "restore/baseline must execute exactly one positive test");
  return record;
}

export function validateAssertionReceipt(result, spec, expectedSha, expectedDriverHash) {
  requireFact(result.schema_version === 2 && result.status === "passed" && result.source_sha === expectedSha, "assertion result source/status mismatch");
  requireFact(Number.isFinite(result.elapsed_seconds) && result.elapsed_seconds >= 0 && result.elapsed_seconds <= 80 * 60, "assertion driver exceeded its original bound");
  requireFact(result.registry_sha256 === spec.registry_sha256 && /^[0-9a-f]{64}$/.test(expectedDriverHash ?? "") && result.driver_sha256 === expectedDriverHash, "assertion implementation/registry mismatch");
  requireFact(JSON.stringify(result.test_ids) === JSON.stringify(Object.keys(TESTS)), "incomplete focused test scope");
  requireFact(result.baseline.length === Object.keys(TESTS).length && result.final_green.length === Object.keys(TESTS).length, "missing baseline/final positive tests");
  const positive = records => records.every(row => row.passed === 1 && row.failed === 0 && row.ignored === 0 && row.exit_code === 0);
  requireFact(positive(result.baseline) && positive(result.final_green) && JSON.stringify(result.baseline.map(row => row.test_id)) === JSON.stringify(Object.keys(TESTS)) && JSON.stringify(result.final_green.map(row => row.test_id)) === JSON.stringify(Object.keys(TESTS)), "baseline/final test not positive or exact");
  requireFact(result.cases.length === spec.cases.length && result.cases.every((row, index) => row.id === spec.cases[index].id && row.killed === true && row.restored === true && row.red.length === spec.cases[index].tests.length && row.green.length === row.red.length && JSON.stringify(row.red.map(test => test.test_id)) === JSON.stringify(spec.cases[index].tests) && JSON.stringify(row.green.map(test => test.test_id)) === JSON.stringify(spec.cases[index].tests) && row.red.every(test => test.passed === 0 && test.failed === 1 && test.ignored === 0 && Number.isInteger(test.exit_code) && test.exit_code > 0) && positive(row.green)), "incomplete, surviving or unrestored mutation proof");
  requireFact(result.restored === true && result.clean_after === true && result.head_after === expectedSha && Object.values(result.source_before).every(value => /^[0-9a-f]{64}$/.test(value)) && JSON.stringify(Object.keys(result.source_before).sort()) === JSON.stringify([...MUTABLE_FILES].sort()) && JSON.stringify(result.source_before) === JSON.stringify(result.source_after), "source restoration mismatch");
  requireFact(!Object.hasOwn(result, "carried"), "stale carried evidence is not accepted; every registry case must execute");
}

function git(root, ...args) {
  const p = spawnSync("git", args, { cwd: root, encoding: "utf8" });
  requireFact(!p.error && p.status === 0, `git ${args[0]} failed`); return p.stdout.trim();
}
function snapshot(root) { return { head: git(root, "rev-parse", "HEAD"), clean: git(root, "status", "--porcelain") === "" }; }
function store(file, value) { mkdirSync(path.dirname(file), { recursive: true }); const tmp = `${file}.${process.pid}.tmp`; writeFileSync(tmp, `${JSON.stringify(value, null, 2)}\n`); renameSync(tmp, file); }

const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
function cpuProcesses() {
  const result = spawnSync("ps", ["-axo", "pid=,ppid=,pgid=,uid=,stat=,lstart=,comm="], { encoding: "utf8", env: { ...process.env, LC_ALL: "C" }, timeout: 3000, maxBuffer: 8 * 1024 * 1024 });
  requireFact(!result.error && result.status === 0, "owned CPU process audit unavailable");
  const rows = new Map();
  for (const line of result.stdout.split("\n")) {
    const parts = line.trim().split(/\s+/);
    if (parts.length < 11) continue;
    const [pid, ppid, pgid, uid] = parts.slice(0, 4).map(Number);
    if (![pid, ppid, pgid, uid].every(Number.isSafeInteger)) continue;
    rows.set(pid, { pid, ppid, pgid, uid, status: parts[4], birth: parts.slice(5, 10).join(" "), command: parts.slice(10).join(" ") });
  }
  return rows;
}

// Only the command we spawned and observed descendants belong to this supervisor. Never signal
// a numeric process group: root exit/PID reuse must not turn cleanup into a signal to a stranger.
export function ownedCpuTree(rootPid, { sample = cpuProcesses, send = (pid, signal) => process.kill(pid, signal), graceMs = 2000 } = {}) {
  const known = new Map(), uid = process.getuid?.();
  requireFact(Number.isSafeInteger(uid), "owned CPU supervision requires POSIX process identities");
  // exec (rustup -> cargo, or a build-script launcher) changes comm without changing birth/UID.
  const matches = (row, identity) => row && row.uid === identity.uid && row.birth === identity.birth;
  const observe = () => {
    const rows = sample(), root = rows.get(rootPid);
    if (!known.has(rootPid) && root?.ppid === process.pid && root.uid === uid && root.pgid === rootPid) known.set(rootPid, root);
    const live = new Set([...known].filter(([pid, identity]) => matches(rows.get(pid), identity) && !rows.get(pid).status.startsWith("Z")).map(([pid]) => pid));
    let changed = true;
    while (changed) {
      changed = false;
      const groupProven = [...live].some(pid => rows.get(pid).pgid === rootPid);
      for (const row of rows.values()) {
        if (live.has(row.pid) || row.uid !== uid || row.status.startsWith("Z")) continue;
        if (live.has(row.ppid) || (groupProven && row.pgid === rootPid)) {
          if (!known.has(row.pid)) known.set(row.pid, row);
          if (matches(row, known.get(row.pid))) { live.add(row.pid); changed = true; }
        }
      }
    }
    return { live: [...live].map(pid => rows.get(pid)), unknown: [...rows.values()].filter(row => row.pgid === rootPid && !row.status.startsWith("Z") && !live.has(row.pid)) };
  };
  const cleanup = async () => {
    const errors = [];
    for (const signal of ["SIGTERM", "SIGKILL"]) {
      const current = observe();
      // Descendants first; every individual PID is reauthenticated immediately before signaling.
      for (const row of current.live.sort((a, b) => (a.pid === rootPid) - (b.pid === rootPid))) {
        const fresh = sample().get(row.pid);
        if (!matches(fresh, known.get(row.pid)) || fresh.status.startsWith("Z")) continue;
        try { send(row.pid, signal); } catch (error) { if (error.code !== "ESRCH") errors.push(`${signal} pid ${row.pid}: ${error.code ?? error.message}`); }
      }
      const until = performance.now() + graceMs;
      while (observe().live.length && performance.now() < until) await delay(25);
      if (!observe().live.length) break;
    }
    const after = observe();
    return { errors, remaining: after.live.map(row => row.pid), unproven: after.unknown.map(row => row.pid) };
  };
  return { observe, cleanup };
}

export async function executeCpuCommand(root, args, log, limitMs, state, supervision = {}) {
  const { openSync, closeSync, writeSync } = await import("node:fs");
  const fd = openSync(log, "w"), started = performance.now(), deadline = started + limitMs;
  const childRecipe = Object.fromEntries(["CARGO_INCREMENTAL", "CARGO_BUILD_JOBS", "CARGO_PROFILE_TEST_DEBUG", "CARGO_PROFILE_TEST_BUILD_OVERRIDE_STRIP", "RUSTUP_TOOLCHAIN"].map(key => [key, process.env[key] ?? "unset"]));
  console.log(JSON.stringify({ command: args, log: path.basename(log), bound_ms: limitMs, child_recipe: childRecipe }));
  const child = spawn(args[0], args.slice(1), { cwd: root, env: process.env, stdio: ["ignore", "pipe", "pipe"], detached: true });
  let closed = false, logOpen = true, exit = null, failure = null;
  const completion = new Promise(resolve => {
    child.on("error", error => { failure ??= error.message; });
    child.on("close", (code, signal) => { closed = true; exit = code ?? (signal ? 1 : 0); resolve(); });
  });
  for (const stream of [child.stdout, child.stderr]) stream.on("data", bytes => { if (logOpen) { writeSync(fd, bytes); process.stdout.write(bytes); } });
  state.child = Number.isInteger(child.pid) ? child : null;
  const tree = ownedCpuTree(child.pid, supervision);
  try {
    while (!closed) {
      tree.observe();
      if (state.cancelled || performance.now() >= deadline) { failure ??= "managed deadline/cancellation"; break; }
      await Promise.race([completion, delay(100)]);
    }
  } catch (error) { failure ??= error.message; }
  finally {
    // Root close is not proof that its children exited. Reap observed owned descendants too;
    // conversely, an already-empty tree receives no post-close SIGKILL at all.
    try {
      const before = tree.observe();
      if (before.live.length || before.unknown.length) failure ??= "owned CPU descendants outlived command";
      const cleanup = await tree.cleanup();
      state.cleanup = cleanup;
      state.unsafeToRestore = cleanup.remaining.length > 0 || cleanup.unproven.length > 0;
      if (cleanup.errors.length || state.unsafeToRestore) failure = `${failure ?? "owned CPU cleanup failed"}; cleanup: ${JSON.stringify(cleanup)}`;
      if (!closed && !state.unsafeToRestore) await completion;
    } catch (error) { state.unsafeToRestore = true; failure = `${failure ?? "owned CPU cleanup failed"}; cleanup: ${error.message}`; }
    if (closed) state.child = null;
    logOpen = false;
    closeSync(fd);
  }
  console.log(JSON.stringify({ completed: path.basename(log), elapsed_ms: performance.now() - started, exit_code: exit, failure, cleanup: state.cleanup }));
  requireFact(!failure, failure);
  return { exit, output: readFileSync(log, "utf8") };
}

export async function runAssertions(root, output, { execute = executeCpuCommand, inspect = snapshot, now = () => performance.now(), budgetMs = 80 * 60 * 1000, spec = loadRegistry(), signals = true } = {}) {
  const start = now(), deadline = start + budgetMs;
  requireFact(budgetMs > 0 && budgetMs <= 80 * 60 * 1000, "invalid driver bound");
  const initial = inspect(root); requireFact(SHA.test(initial.head) && initial.clean, "exact clean source required before assertion driver");
  const originals = Object.fromEntries(MUTABLE_FILES.map(file => [file, readFileSync(path.join(root, file))]));
  const hashes = values => Object.fromEntries(MUTABLE_FILES.map(file => [file, digest(values[file])]));
  const restore = () => {
    for (const file of MUTABLE_FILES) {
      let current;
      try { current = readFileSync(path.join(root, file)); } catch (error) { if (error.code !== "ENOENT") throw error; }
      // Audit every mutable file, including unexpected changes, but do not invalidate Cargo's
      // dependency graph by rewriting already-identical core sources after a worker-only case.
      if (!current?.equals(originals[file])) {
        writeFileSync(path.join(root, file), originals[file]);
        utimesSync(path.join(root, file), new Date(), new Date());
      }
    }
  };
  const verifyRestored = () => MUTABLE_FILES.every(file => readFileSync(path.join(root, file)).equals(originals[file]));
  // Validate every planned patch against baseline BEFORE spending a compile or changing a byte.
  for (const item of spec.cases) {
    const changed = {};
    for (const patch of item.patches) changed[patch.file] = patchText(changed[patch.file] ?? originals[patch.file].toString(), patch);
  }
  mkdirSync(output, { recursive: false });
  const resultPath = path.join(output, "assertions.json");
  const result = { schema_version: 2, status: "running", source_sha: initial.head, registry_sha256: spec.registry_sha256, driver_sha256: digest(readFileSync(fileURLToPath(import.meta.url))), test_ids: Object.keys(TESTS), baseline: [], cases: [], final_green: [], source_before: hashes(originals), source_after: {}, restored: false };
  const state = { child: null, cancelled: false, unsafeToRestore: false };
  // The command supervisor observes cancellation, authenticates and reaps its owned CPU tree
  // before source restoration. The signal handler itself never guesses a numeric process group.
  const cancel = () => { state.cancelled = true; };
  if (signals) { process.on("SIGTERM", cancel); process.on("SIGINT", cancel); }
  const invoke = async (args, label, maxMs) => {
    requireFact(!state.cancelled && deadline > now(), "original driver deadline exhausted");
    const log = path.join(output, `${label}.log`);
    return execute(root, args, log, Math.min(maxMs, deadline - now()), state);
  };
  const selected = async (key, label, expected) => {
    const [pkg, exact] = TESTS[key];
    const run = await invoke(["cargo", "test", "--locked", "-p", pkg, "--lib", exact, "--", "--exact", "--nocapture"], label, 5 * 60 * 1000);
    return { test_id: key, ...parseTestResult(run.output, run.exit, exact, expected) };
  };
  try {
    const build = await invoke(["cargo", "test", "--locked", "--verbose", "-p", "sceneworks-core", "-p", "sceneworks-worker", "--lib", "--no-run"], "initial-compile", 35 * 60 * 1000);
    requireFact(build.exit === 0, "initial focused-library compilation failed");
    for (const key of Object.keys(TESTS)) result.baseline.push(await selected(key, `baseline-${key}`, "green"));
    store(resultPath, result);
    // Three independent fail-fast sentinels precede the remaining mechanism-grouped cases.
    // Core cases still finish before the rest of the worker cases; no case is carried or skipped.
    for (const item of spec.cases) {
      const record = { id: item.id, red: [], green: [], killed: false, restored: false };
      result.cases.push(record);
      try {
        for (const patch of item.patches) { const file = path.join(root, patch.file); writeFileSync(file, patchText(readFileSync(file, "utf8"), patch)); utimesSync(file, new Date(), new Date()); }
        for (const key of item.tests) record.red.push(await selected(key, `${item.id}-red-${key}`, "red"));
        record.killed = true;
      } finally { if (!state.unsafeToRestore) restore(); record.restored = verifyRestored(); store(resultPath, result); }
      requireFact(record.restored, "mutation source did not restore");
      for (const key of item.tests) record.green.push(await selected(key, `${item.id}-green-${key}`, "green"));
      store(resultPath, result);
    }
    for (const key of Object.keys(TESTS)) result.final_green.push(await selected(key, `final-${key}`, "green"));
    result.status = "passed";
  } catch (error) { result.status = "failed"; result.failure = error.message; }
  finally {
    if (!state.unsafeToRestore) restore(); result.restored = verifyRestored();
    if (state.cleanup) result.cleanup = state.cleanup;
    result.source_after = hashes(Object.fromEntries(MUTABLE_FILES.map(file => [file, readFileSync(path.join(root, file))])));
    const after = inspect(root); result.clean_after = after.clean; result.head_after = after.head;
    result.elapsed_seconds = (now() - start) / 1000;
    if (signals) { process.off("SIGTERM", cancel); process.off("SIGINT", cancel); }
    if (state.unsafeToRestore || !result.restored || !after.clean || after.head !== initial.head || now() > deadline) result.status = "failed";
    if (result.status === "passed") {
      try { validateAssertionReceipt(result, spec, initial.head, digest(readFileSync(fileURLToPath(import.meta.url)))); }
      catch (error) { result.status = "failed"; result.failure = error.message; }
    }
    store(resultPath, result);
  }
  return result;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [root, output] = process.argv.slice(2);
  if (!root || !output || process.argv.length !== 4) { console.error("usage: moss-consumer-assertions.mjs ROOT NEW_OUTPUT"); process.exitCode = 1; }
  else runAssertions(path.resolve(root), path.resolve(output)).then(result => { console.log(JSON.stringify({ status: result.status, cases: result.cases.length, source_sha: result.source_sha })); process.exitCode = result.status === "passed" ? 0 : 1; }).catch(error => { console.error(error.message); process.exitCode = 1; });
}
