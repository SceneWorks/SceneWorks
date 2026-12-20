import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { isExecutedModule } from "./starvector-terminal-cli.mjs";
import { publishDirectory, publishFile, sourceInstallEnvironment, sourceInstallRequests, stopSourceChildren, windowsTaskkillArguments } from "./starvector-terminal-source-install.mjs";

test("terminal CLIs compare platform paths through canonical file URLs", () => {
  const executable = path.resolve("scripts/starvector-terminal-source-install.mjs");
  assert.equal(isExecutedModule(pathToFileURL(executable).href, executable), true);
  assert.equal(isExecutedModule(pathToFileURL(`${executable}.other`).href, executable), false);
});

test("source preparation uses only the three typed Model Manager installs", () => {
  assert.deepEqual(sourceInstallRequests(), [
    { modelId: "starvector_1b", body: { requestedGpu: "cpu" } },
    { modelId: "starvector_8b", body: { requestedGpu: "cpu" } },
    { modelId: "flux_schnell", body: { requestedGpu: "cpu", variant: "q4" } },
  ]);
});

test("source preparation clears terminal/offline inheritance and isolates both product roots", () => {
  const root = path.resolve("source-root");
  const { env, dataDir, hfHome } = sourceInstallEnvironment(root, "http://127.0.0.1:17831", {
    HF_HUB_OFFLINE: "1",
    TRANSFORMERS_OFFLINE: "1",
    SCENEWORKS_TERMINAL_CAMPAIGN: "1",
    SCENEWORKS_TERMINAL_NO_JOB_DOWNLOADS: "1",
  });
  assert.equal(dataDir, path.join(root, "app-data"));
  assert.equal(hfHome, path.join(root, "hf-home"));
  assert.equal(env.HF_HOME, hfHome);
  assert.equal(env.HF_HUB_CACHE, path.join(hfHome, "hub"));
  assert.equal(env.SCENEWORKS_CREDENTIALS_DIR, path.join(root, "credentials"));
  assert.equal(env.SCENEWORKS_GPU_ID, "cpu");
  for (const name of ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "SCENEWORKS_TERMINAL_CAMPAIGN", "SCENEWORKS_TERMINAL_NO_JOB_DOWNLOADS"]) assert.equal(env[name], undefined);
});

test("service state runs in the work root while the HF cache stays under the source root", () => {
  const root = path.resolve("source-root"), work = path.resolve("job-scratch");
  const { env, dataDir, hfHome } = sourceInstallEnvironment(root, "http://127.0.0.1:17831", {}, work);
  assert.equal(dataDir, path.join(work, "app-data"));
  assert.equal(env.SCENEWORKS_JOBS_DB_PATH, path.join(work, "app-data", "cache", "jobs.db"));
  assert.equal(env.SCENEWORKS_CONFIG_DIR, path.join(work, "config"));
  assert.equal(env.SCENEWORKS_CREDENTIALS_DIR, path.join(work, "credentials"));
  assert.equal(hfHome, path.join(root, "hf-home"));
  assert.throws(() => sourceInstallEnvironment(root, "http://127.0.0.1:17831", {}, "relative"), /absolute source and work roots/);
});

test("publication copies to a temporary name and renames over the previous output", async () => {
  const root = await mkdtemp(path.join(tmpdir(), "starvector-source-publish-"));
  try {
    const source = path.join(root, "work", "app-data"), destination = path.join(root, "share", "app-data");
    await mkdir(path.join(source, "cache"), { recursive: true });
    await writeFile(path.join(source, "cache", "jobs.db"), "new");
    await mkdir(destination, { recursive: true });
    await writeFile(path.join(destination, "stale"), "old");
    await publishDirectory(source, destination);
    assert.deepEqual(await readdir(destination, { recursive: true }), ["cache", path.join("cache", "jobs.db")]);
    assert.equal(await readFile(path.join(destination, "cache", "jobs.db"), "utf8"), "new");
    await publishFile(path.join(root, "share", "source-closure.json"), "{}\n");
    await publishFile(path.join(root, "share", "source-closure.json"), "{\"v\":2}\n");
    assert.equal(await readFile(path.join(root, "share", "source-closure.json"), "utf8"), "{\"v\":2}\n");
    assert.deepEqual((await readdir(path.join(root, "share"))).sort(), ["app-data", "source-closure.json"], "no staging or replaced copies remain");
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("source preparation escalates stubborn Windows children through taskkill", async () => {
  const signals = [];
  const child = Object.assign(new EventEmitter(), {
    exitCode: null,
    signalCode: null,
    pid: 4242,
    kill(signal) { signals.push(signal); return true; },
  });
  const taskkill = async (pid) => {
    assert.equal(pid, 4242);
    child.signalCode = "SIGKILL";
    child.emit("exit", null, "SIGKILL");
  };
  await stopSourceChildren([child], { platform: "win32", taskkill, timeoutMs: 1 });
  assert.deepEqual(signals, ["SIGTERM"]);
  assert.deepEqual(windowsTaskkillArguments(4242), ["/PID", "4242", "/T", "/F"]);
});

test("source preparation escalates stubborn POSIX children through SIGKILL", async () => {
  const signals = [];
  const child = Object.assign(new EventEmitter(), {
    exitCode: null,
    signalCode: null,
    pid: 4243,
    kill(signal) {
      signals.push(signal);
      if (signal === "SIGKILL") {
        this.signalCode = signal;
        this.emit("exit", null, signal);
      }
      return true;
    },
  });
  await stopSourceChildren([child], { platform: "linux", timeoutMs: 1 });
  assert.deepEqual(signals, ["SIGTERM", "SIGKILL"]);
});

test("source preparation recognizes signal-terminated children as stopped", async () => {
  const child = {
    exitCode: null,
    signalCode: "SIGTERM",
    pid: 4244,
    kill() { assert.fail("a signal-terminated child must not be killed again"); },
  };
  await stopSourceChildren([child], { timeoutMs: 1 });
});

test("source preparation remains bounded when taskkill itself hangs", async () => {
  const child = Object.assign(new EventEmitter(), {
    exitCode: null,
    signalCode: null,
    pid: 4245,
    kill() { return true; },
  });
  await assert.rejects(
    stopSourceChildren([child], {
      platform: "win32",
      taskkill: async () => new Promise(() => {}),
      timeoutMs: 1,
    }),
    /did not stop \(pids: 4245\)/,
  );
});

test("source workflow is preparation-only on both real-weight hosts", async () => {
  const workflow = await readFile(new URL("../.github/workflows/starvector-terminal-source.yml", import.meta.url), "utf8");
  assert.match(workflow, /runs-on: \[self-hosted, macOS, ARM64, rw-starvector\]/);
  assert.match(workflow, /runs-on: \[self-hosted, Windows, X64, cuda, real-weights\]/);
  assert.equal((workflow.match(/starvector-terminal-source-install\.mjs/g) ?? []).length, 2);
  assert.doesNotMatch(workflow, /starvector-terminal-(?:producer|campaign|route)\.mjs|vector_generate|campaign_run_id/i);
});

test("Windows terminal workflows use the in-box PowerShell host", async () => {
  const workflows = await Promise.all([
    "source",
    "provision",
    "readiness",
    "",
  ].map((suffix) => readFile(new URL(`../.github/workflows/starvector-terminal${suffix ? `-${suffix}` : ""}.yml`, import.meta.url), "utf8")));
  for (const workflow of workflows) assert.doesNotMatch(workflow, /shell: pwsh/);
  let windowsJobs = 0;
  for (const workflow of workflows) {
    const starts = [...workflow.matchAll(/^  ([a-z][a-z0-9-]*):\n/gm)];
    for (let index = 0; index < starts.length; index += 1) {
      const job = workflow.slice(starts[index].index, starts[index + 1]?.index);
      if (!job.includes("runs-on: [self-hosted, Windows, X64, cuda, real-weights]")) continue;
      windowsJobs += 1;
      const steps = job.split(/(?=^      - )/m).slice(1);
      for (const step of steps) if (/^        run:/m.test(step)) assert.match(step, /^        shell: powershell$/m,
        `${starts[index][1]} actual command must use the in-box PowerShell host`);
    }
  }
  assert.equal(windowsJobs, 6, "source/provision/readiness plus three terminal Windows jobs remain covered");
});

test("existing default-branch workflow bridges every pre-merge terminal operation", async () => {
  const bridge = await readFile(new URL("../.github/workflows/server-candle-linux.yml", import.meta.url), "utf8");
  for (const operation of ["source", "provision", "readiness", "campaign"]) {
    assert.match(bridge, new RegExp(`starvector_terminal_operation == '${operation}'`));
  }
  for (const reusable of ["source", "provision", "readiness", ""]) {
    const suffix = reusable ? `-${reusable}` : "";
    assert.match(bridge, new RegExp(`uses: \\.\\/.github/workflows/starvector-terminal${suffix}\\.yml`));
  }
  const choices = bridge.match(/starvector_terminal_operation:[\s\S]*?options: \[([^\]]+)\]/)?.[1].split(",").map((choice) => choice.trim());
  assert.ok(choices, "the registered manual operation menu exists");
  const legacy = ["standard", "source", "provision", "readiness", "campaign", "diagnostic-candle-1b"];
  assert.deepEqual(choices.filter((choice) => legacy.includes(choice)), legacy, "legacy choices retain presence and order without freezing other epics' modes");
  assert.equal(new Set(choices).size, choices.length, "manual choices are unique");
  assert.match(bridge, /starvector-readiness:[\s\S]*?uses: \.\/.github\/workflows\/starvector-terminal-readiness\.yml[\s\S]*?with:[\s\S]*?permanent_pin: \$\{\{ inputs\.permanent_pin \}\}/);
});

test("terminal bridge passes only secrets declared by the provisioning callee", async () => {
  const bridge = await readFile(new URL("../.github/workflows/server-candle-linux.yml", import.meta.url), "utf8");
  const provision = await readFile(new URL("../.github/workflows/starvector-terminal-provision.yml", import.meta.url), "utf8");
  const declared = [...provision.slice(provision.indexOf("  workflow_call:"), provision.indexOf("\npermissions:")).matchAll(/^      ([A-Z_]+):\n        required: true$/gm)]
    .map((match) => match[1]).sort();
  const jobs = Object.fromEntries(["source-closure", "provision", "readiness", "campaign"].map((name) => {
    const start = bridge.indexOf(`\n  starvector-${name}:`);
    const next = bridge.slice(start + 1).search(/\n  [a-z][\w-]+:/);
    assert.ok(start > -1, `${name} bridge job exists`);
    return [name, bridge.slice(start, next < 0 ? undefined : start + 1 + next)];
  }));
  assert.deepEqual(declared, ["INFERENCE_READ_TOKEN", "STARVECTOR_UPSTREAM_COMPONENTS_JSON"]);
  assert.doesNotMatch(bridge, /secrets: inherit/);
  for (const [name, job] of Object.entries(jobs)) {
    const passed = [...job.matchAll(/^      ([A-Z_]+): \$\{\{ secrets\.([A-Z_]+) \}\}$/gm)]
      .map((match) => { assert.equal(match[1], match[2]); return match[1]; }).sort();
    assert.deepEqual(passed, name === "provision" ? declared : [], `${name} receives only its declared secrets`);
  }
});
