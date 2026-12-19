import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { assembleParityRecord, assembleRun, assembleSuites, preserveTerminalDiagnostics, validateBundle, vectorRequest } from "./starvector-terminal-route.mjs";

import { materializeLimitCases } from "./lib/starvector-terminal-limit-cases.mjs";

const hash = (value) => createHash("sha256").update(value).digest("hex");

test("route runner can only construct the typed project-owned vector_generate request", () => {
  const request = vectorRequest({ projectId: "project", sourceAssetId: "asset", model: "starvector_1b", prompt: "icon" });
  assert.deepEqual(request, { projectId: "project", projectName: undefined, mode: "image_to_svg", model: "starvector_1b", sourceAssetId: "asset", prompt: "icon", sampling: undefined, detailBudget: undefined });
  assert.throws(() => vectorRequest({ projectId: "project", model: "starvector_1b" }), /sourceAssetId/);
});

test("rejected provider bytes are copied and sealed before worker cleanup", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "terminal-rejected-evidence-"));
  try {
    const transcript = path.join(root, "provider.json"), svg = path.join(root, "raw.svg"), output = path.join(root, "output");
    await writeFile(transcript, "provider evidence"); await writeFile(svg, "<svg baseProfile=\"tiny\"/>");
    const record = await preserveTerminalDiagnostics(output, "image_quality", "quality-v1-14", { result: { terminalEvidence: { accepted: false, finishReason: "complete_root", rejectionStage: "sanitizer", rejectionReason: "attribute rejected", providerTranscriptPath: transcript, providerTranscriptSha256: hash("provider evidence"), rejectedSvgPath: svg, rejectedSvgSha256: hash("<svg baseProfile=\"tiny\"/>") } } });
    assert.equal(record.artifacts.length, 2);
    await rm(transcript); await rm(svg);
    assert.equal(await readFile(path.join(output, record.artifacts[0].path), "utf8"), "provider evidence");
    assert.match(await readFile(path.join(output, "terminal-diagnostics.ndjson"), "utf8"), /quality-v1-14/);
    const limited = await preserveTerminalDiagnostics(output, "image_quality", "quality-v1-5", { terminalEvidence: { accepted: false, finishReason: "token_limit", rejectionStage: "generation_limit", rejectionCode: "token_limit", rejectionReason: "bounded", providerTranscriptPath: path.join(output, record.artifacts[0].path), providerTranscriptSha256: hash("provider evidence"), rejectedSvgPath: path.join(output, record.artifacts[1].path), rejectedSvgSha256: hash("<svg baseProfile=\"tiny\"/>") } });
    assert.equal(limited.artifacts.at(-1).role, "rejected_svg");
    await assert.rejects(() => preserveTerminalDiagnostics(output, "image_quality", "quality-v1-orphan", { terminalEvidence: { accepted: false, finishReason: "token_limit", rejectionStage: "generation_limit", providerTranscriptPath: path.join(output, record.artifacts[0].path), providerTranscriptSha256: hash("provider evidence"), rejectedSvgPath: path.join(output, record.artifacts[1].path) } }), /incomplete raw SVG identity/);
    await assert.rejects(() => preserveTerminalDiagnostics(output, "image_quality", "bad/escape", { terminalEvidence: { accepted: false } }), /identity is invalid/);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test("route refuses a count-only or incomplete terminal bundle before product calls", () => {
  process.env.STARVECTOR_TERMINAL_PERMANENT_PIN = "81fda3bd5a9d5920ad9cdc62796df3305be96742";
  const records = (count, prefix) => Array.from({ length: count }, (_, index) => ({ case_id: `${prefix}-${index}`, projectId: "p", sourceAssetId: `a-${index}`, model: "starvector_8b" }));
  const bundle = { schema_version: 1, inference_revision: process.env.STARVECTOR_TERMINAL_PERMANENT_PIN, corpus_sha256: "a".repeat(64), tuples: { "candle-cuda:8b": { image_quality: records(120, "quality"), deterministic_parity: records(20, "parity"), lifecycle: records(4, "lifecycle"), limits: materializeLimitCases("candle-cuda:8b").map((record) => ({ ...records(1, "limit")[0], ...record })) } }, hostile_sanitizer: records(200, "hostile"), prompt_composition: records(60, "prompt") };
  assert.equal(validateBundle(bundle, "candle-cuda:8b"), bundle.tuples["candle-cuda:8b"]);
  bundle.tuples["candle-cuda:8b"].limits[0].model = "starvector_1b"; assert.throws(() => validateBundle(bundle, "candle-cuda:8b"), /route identity differs/); bundle.tuples["candle-cuda:8b"].limits[0].model = "starvector_8b";
  bundle.hostile_sanitizer.pop(); assert.throws(() => validateBundle(bundle, "candle-cuda:8b"), /200 hostile/);
});

test("route refuses missing raw metric facts and missing terminal suite output", () => {
  assert.throws(() => assembleRun("mlx:1b", { image_quality: [], run_identity: {}, hardware: {} }, { image_quality: [], deterministic_parity: [], lifecycle: [], limits: [] }, []), /120 unique raw quality facts/);
  assert.throws(() => assembleSuites({}, {}, {}), /lacks source-owned hostile\/prompt suite evidence/);
});

test("parity receipt records accepted renders and matched typed rejections without substitution", () => {
  const hash = "a".repeat(64), native = { sourceRasterSha256: hash, providerTranscriptSha256: "b".repeat(64), comparisonPngSha256: "c".repeat(64), rejectedSvgSha256: "d".repeat(64) };
  const acceptedGolden = { input_png_sha256: hash, upstream_outcome: "accepted", upstream_svg_sha256: "e".repeat(64), upstream_preview_png_sha256: "f".repeat(64) };
  const accepted = assembleParityRecord(0, 0, native, acceptedGolden, { native_outcome: "accepted", upstream_outcome: "accepted", rendered_ssim: .996 });
  assert.equal(accepted.rendered_ssim, .996);
  const rejectedGolden = { input_png_sha256: hash, upstream_outcome: "rejected", upstream_raw_svg_sha256: "1".repeat(64), upstream_sanitizer_stdout_sha256: "2".repeat(64), upstream_sanitizer_stderr_sha256: "3".repeat(64) };
  const rejection = { native_outcome: "rejected", upstream_outcome: "rejected", rendered_ssim: null, native_rejection_stage: "sanitizer", native_rejection_code: "malformed_svg", native_rejection_reason: "provider SVG is malformed", upstream_rejection_stage: "sanitizer", upstream_rejection_code: "malformed_svg", upstream_rejection_reason: "provider SVG is malformed" };
  assert.equal(assembleParityRecord(1, 1, native, rejectedGolden, rejection).native_raw_svg_sha256, native.rejectedSvgSha256);
  assert.throws(() => assembleParityRecord(1, 1, native, rejectedGolden, { ...rejection, native_rejection_code: "svg_policy" }), /matching typed reason/);
  assert.throws(() => assembleParityRecord(1, 1, native, { ...rejectedGolden, upstream_outcome: "accepted" }, rejection), /invalid upstream parity/);
});

test("terminal suite identities come from the same-run controller and observed workflow", () => {
  process.env.STARVECTOR_TERMINAL_RUN_ID = "campaign";
  process.env.STARVECTOR_TERMINAL_PERMANENT_PIN = "6".repeat(40);
  process.env.STARVECTOR_TERMINAL_ROUTE_CLOSURE_SHA256 = "a".repeat(64);
  const prompt = Array.from({ length: 60 }, (_, case_index) => ({ case_index, case_id: `prompt-v1-${case_index}`, prompt_sha256: "b".repeat(64), raster_model: "raster", expected_raster_revision: "revision" }));
  const bundle = { hostile_sanitizer: Array.from({ length: 200 }, () => ({ input_sha256: "c".repeat(64) })), prompt_composition: prompt };
  const events = { hostile_sanitizer: Array(200).fill({}), prompt_composition: prompt.map(() => ({ job: { workflow: { disclosure: "raster_to_vector", rasterStage: { model: "raster", revision: "revision" } }, terminalRasterObservation: { providerId: "native-raster", model: "raster", revision: "revision" } } })) };
  const observation = { packages: { "scikit-image": "0.25.2", lpips: "0.1.4" }, metrics_lock_sha256: "d".repeat(64), lpips_linear_sha256: "e".repeat(64), alexnet_sha256: "f".repeat(64), metric_transcript_path: "/tmp/metric-transcript", metric_transcript_sha256: "1".repeat(64), clip: { provider_id: "open-clip-torch", model: "ViT-B-32", revision: "clip-revision", inventory_sha256: "2".repeat(64) } };
  const metrics = { terminal_suite_measurements: { hostile_cases: [], prompt_cases: [], metric_observation: observation } };
  const context = { campaign_run_id: "campaign", permanent_pin: "6".repeat(40), workflow_run_id: "123", workflow_run_attempt: 1, controller_started_at: "2026-08-29T00:00:00Z", service: { started_at: "2026-08-29T00:00:00Z", sceneworks_revision: "7".repeat(40) }, route: { path: "scripts/starvector-terminal-route.mjs", sha256: "a".repeat(64), sceneworks_revision: "7".repeat(40) }, metrics: { metrics_lock_sha256: "d".repeat(64), packages: [{ name: "scikit-image", version: "0.25.2" }, { name: "lpips", version: "0.1.4" }], weights: { lpips_linear: { sha256: "e".repeat(64) }, alexnet: { sha256: "f".repeat(64) } }, clip: { provider_id: "open-clip-torch", model: "ViT-B-32", revision: "clip-revision", checkpoint: { sha256: "2".repeat(64) } } }, prompt_raster: { provider_id: "native-raster", model: "raster", revision: "revision", inventory_sha256: "3".repeat(64) }, inference_preflight: { workflow_run_id: "9" } };
  const result = assembleSuites(bundle, events, metrics, context, "4".repeat(64), "2026-08-29T01:00:00Z", "sha256:fixture");
  assert.equal(result.execution.head_sha, "7".repeat(40));
  assert.equal(result.prompt_composition.raster_provider_id, "native-raster");
  assert.equal(result.metric_identity.ssim.package_version, "0.25.2");
  const driftedWorkflow = structuredClone(events); driftedWorkflow.prompt_composition[0].job.workflow.rasterStage.revision = "drifted";
  assert.throws(() => assembleSuites(bundle, driftedWorkflow, metrics, context, "4".repeat(64), "2026-08-29T01:00:00Z", "sha256:fixture"), /actual prompt workflow/);
  const driftedProvider = structuredClone(events); driftedProvider.prompt_composition[0].job.terminalRasterObservation.providerId = "claimed-only";
  assert.throws(() => assembleSuites(bundle, driftedProvider, metrics, context, "4".repeat(64), "2026-08-29T01:00:00Z", "sha256:fixture"), /raster provider\/model identity/);
  const driftedMetric = structuredClone(metrics); driftedMetric.terminal_suite_measurements.metric_observation.clip.inventory_sha256 = "5".repeat(64);
  assert.throws(() => assembleSuites(bundle, events, driftedMetric, context, "4".repeat(64), "2026-08-29T01:00:00Z", "sha256:fixture"), /OpenCLIP identity drifted/);
  const driftedRun = structuredClone(context); driftedRun.workflow_run_id = null;
  assert.throws(() => assembleSuites(bundle, events, metrics, driftedRun, "4".repeat(64), "2026-08-29T01:00:00Z", "sha256:fixture"), /workflow execution identity/);
});

// Host observations must not inherit the provider's accelerator-only metric.
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { observeTerminalMemory, startTerminalMemorySampler, terminalHardwareFromSamples } from "./lib/starvector-terminal-memory.mjs";
import { runLifecycle } from "./starvector-terminal-route.mjs";
const memorySample = (available = 800, rss = 100) => ({ observed_at: "2026-09-10T10:00:00Z", total_bytes: 1000, available_bytes: available, processes: [{ pid: 12, rss_bytes: 20 }, { pid: 13, rss_bytes: rss }], accelerator: { uuid: "GPU-abc", index: "0", name: "GPU", driver: "driver", total_bytes: 500, free_bytes: 450, used_bytes: 50 } });

test("runtime receipt separates OS RSS, baseline pressure, allocator and selected CUDA memory", () => {
  const samples = [{ ...memorySample(), phase: "before_first_provider_load" }, { ...memorySample(700, 120), phase: "running" }, { ...memorySample(850, 90), phase: "after_native_suites" }];
  const common = { samples, allocatorPeaks: [330], arch: "arm64", runnerName: "fixture" };
  const mac = terminalHardwareFromSamples({ ...common, platform: "darwin" });
  assert.equal(mac.peak_process_rss_bytes, 140);
  assert.equal(mac.baseline_available_bytes, 800);
  assert.equal(mac.accelerator.baseline_free_bytes, 800);
  assert.equal(mac.accelerator.peak_used_bytes, 300);
  const cuda = terminalHardwareFromSamples({ ...common, platform: "win32" });
  assert.equal(cuda.peak_process_rss_bytes, 140);
  assert.equal(cuda.accelerator.peak_used_bytes, 330);
  assert.equal(cuda.accelerator.baseline_free_bytes, 450);
  const drift = structuredClone(samples); drift[1].accelerator.uuid = "GPU-def";
  assert.throws(() => terminalHardwareFromSamples({ ...common, samples: drift, platform: "win32" }), /identity drifted/);
  assert.throws(() => terminalHardwareFromSamples({ ...common, samples: samples.slice(1), platform: "darwin" }), /baseline/);
});

test("OS sampler reads known RSS units, rejects missing processes and binds CUDA UUID", async () => {
  const service = { api_pid: 12, worker_pid: 13, worker: { gpu_id: "0" }, gpu_binding: { uuid: "GPU-abc", gpu_id: "0", name: "GPU" } };
  // Recorded on a loaded 128 GiB M5 Max with macOS 27.0.1 (SW-7512). Inactive and anonymous
  // counters overstate availability, while the worker's pageable-internal calculation agrees
  // with Activity Monitor's Memory Used. Reuse the worker's exact observed inputs here.
  const vmStat = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: 345690.
Pages active: 3066332.
Pages inactive: 6548014.
Pages speculative: 22181.
Pages wired down: 819290.
Pages purgeable: 40067.
Anonymous pages: 8640669.
Pages occupied by compressor: 1002015.`;
  const total = 137438953472;
  const execute = async (command, args) => ({ stdout: command === "sysctl" ? (args[1] === "hw.memsize" ? String(total) : "5143848") : command === "vm_stat" ? vmStat : "12 10\n13 20\n" });
  const mac = await observeTerminalMemory(service, { platform: "darwin", execute });
  const used = (5143848 - 40067 + 819290 + 1002015) * 16384;
  assert.equal(mac.available_bytes, total - used);
  assert.ok(mac.available_bytes < (345690 + 6548014 + 22181) * 16384);
  assert.match(mac.method, /vm\.page_pageable_internal_count/);
  assert.equal(mac.raw_host.pages.app, 5143848 - 40067);
  await assert.rejects(() => observeTerminalMemory(service, { platform: "darwin", execute: async (command, args) => command === "sysctl" && args[1] === "vm.page_pageable_internal_count" ? { stdout: "" } : execute(command, args) }), /invalid macOS memory counter/);
  assert.deepEqual(mac.processes, [{ pid: 12, rss_bytes: 10240 }, { pid: 13, rss_bytes: 20480 }]);
  await assert.rejects(() => observeTerminalMemory(service, { platform: "darwin", execute: async (command, args) => command === "ps" ? { stdout: "12 10\n" } : execute(command, args) }), /unobservable/);
  const windows = { platform: "win32", execute: async () => ({ stdout: JSON.stringify(memorySample()) }), cuda: async () => memorySample().accelerator };
  assert.equal((await observeTerminalMemory(service, windows)).processes[1].rss_bytes, 100);
  await assert.rejects(() => observeTerminalMemory(service, { ...windows, cuda: async () => ({ ...memorySample().accelerator, uuid: "GPU-def" }) }), /identity drifted/);
});

test("sampler baseline precedes work, records unload transitions and awaits final probe before hashing", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "terminal-memory-"));
  const file = path.join(root, "samples.ndjson");
  let active = 0, count = 0;
  try {
    const sampler = await startTerminalMemorySampler({ file, intervalMs: 5, observe: async () => { active++; await new Promise((resolve) => setTimeout(resolve, 8)); count++; active--; return memorySample(); } });
    assert.equal(count, 1); // The first provider request can only follow baseline.
    await new Promise((resolve) => setTimeout(resolve, 6));
    await sampler.transition(async () => { assert.equal(active, 0); });
    const result = await sampler.stop();
    assert.equal(active, 0);
    assert.equal(result.samples[0].phase, "before_first_provider_load");
    assert.equal(result.samples.at(-1).phase, "after_native_suites");
    const bytes = await readFile(file, "utf8");
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(await readFile(file, "utf8"), bytes);
    assert.equal(bytes.trim().split("\n").length, result.samples.length);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test("sampler fails closed on lost telemetry and leaves its authentic partial samples", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "terminal-memory-loss-"));
  let count = 0;
  try {
    const file = path.join(root, "samples.ndjson");
    const sampler = await startTerminalMemorySampler({ file, intervalMs: 1, observe: async () => { if (count++) throw new Error("owned worker unobservable"); return memorySample(); } });
    await new Promise((resolve) => setTimeout(resolve, 10));
    await assert.rejects(() => sampler.stop(), /unobservable/);
    assert.equal((await readFile(file, "utf8")).trim().split("\n").length, 1);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test("lifecycle requires observed worker exit and a new process before provider reload", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "terminal-lifecycle-")), order = [];
  const records = ["load", "unload", "reload", "memory_reported"].map((operation) => ({ operation, case_id: operation }));
  const dependencies = {
    unload: async () => { order.push("exit"); return { status: "succeeded", exited: true }; },
    reload: async () => { order.push("spawn"); return { status: "succeeded", previous_worker_pid: 13, worker_pid: 14 }; },
    submit: async (_base, record) => { order.push(record.operation); return { terminalEvidence: { accepted: true, finishReason: "complete_root" }, terminalMetrics: { peakMemoryBytes: 300 } }; },
  };
  try {
    const result = await runLifecycle("http://unused", records, path.join(root, "transcript"), {}, dependencies);
    assert.deepEqual(order, ["load", "exit", "spawn", "reload", "memory_reported"]);
    assert.equal(result[1].observation.exited, true);
    await assert.rejects(() => runLifecycle("http://unused", records, path.join(root, "rejected"), {}, { ...dependencies, unload: async () => ({ ok: true }) }), /did not exit/);
    await assert.rejects(() => runLifecycle("http://unused", records, path.join(root, "reused"), {}, { ...dependencies, reload: async () => ({ status: "succeeded", previous_worker_pid: 13, worker_pid: 13 }) }), /new observed PID/);
  } finally { await rm(root, { recursive: true, force: true }); }
});

import { submitAndPoll } from "./starvector-terminal-route.mjs";

test("queued cancellation returns acknowledged terminal state without requiring worker metrics", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "terminal-cancel-"));
  const originalFetch = globalThis.fetch, calls = [];
  const job = { id: "cancelled-job", type: "vector_generate", status: "queued", result: {} };
  globalThis.fetch = async (url, init) => {
    calls.push([new URL(url).pathname, init?.method]);
    assert.ok(!new URL(url).pathname.endsWith("/metrics"));
    const value = init?.method === "POST" && !new URL(url).pathname.endsWith("/cancel") ? job : { ...job, status: "canceled", cancelRequested: true };
    return { ok: true, json: async () => value };
  };
  try {
    const result = await submitAndPoll("http://localhost", { case_id: "cancel", projectId: "p", sourceAssetId: "a", model: "starvector_1b", cancel_after_create: true }, path.join(root, "events"));
    assert.equal(result.status, "canceled");
    assert.equal(result.cancellation.acknowledgement.cancelRequested, true);
    assert.equal(result.cancellation.phase, "after_create");
    assert.equal(result.terminalMetrics, undefined);
    assert.equal(calls.length, 3);
  } finally { globalThis.fetch = originalFetch; await rm(root, { recursive: true, force: true }); }
});

test("end-to-end timing includes create, publication and terminal polling but excludes metrics wait", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "terminal-timing-"));
  const originalFetch = globalThis.fetch;
  let polls = 0;
  globalThis.fetch = async (url, init) => {
    let value;
    if (new URL(url).pathname.endsWith("/metrics")) { await new Promise((resolve) => setTimeout(resolve, 100)); value = { peakMemoryBytes: 1 }; }
    else if (init?.method === "POST") { await new Promise((resolve) => setTimeout(resolve, 25)); value = { id: "timed", type: "vector_generate" }; }
    else { polls++; value = { id: "timed", status: "completed", result: polls === 1 ? { assetWrites: [{ id: "a" }] } : { assetIds: ["a"], terminalEvidence: { latencySeconds: .001 } } }; }
    return { ok: true, json: async () => value };
  };
  try {
    const result = await submitAndPoll("http://localhost", { case_id: "timed", projectId: "p", sourceAssetId: "a", model: "starvector_1b" }, path.join(root, "events"));
    assert.equal(polls, 2);
    assert.ok(result.endToEndLatencySeconds >= .125);
    assert.ok(result.endToEndLatencySeconds > result.result.terminalEvidence.latencySeconds);
    assert.equal(result.terminalMetrics.peakMemoryBytes, 1);
  } finally { globalThis.fetch = originalFetch; await rm(root, { recursive: true, force: true }); }
});

test("completed jobs with unpersisted asset writes fail after the 30-second publication grace", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "terminal-publication-"));
  const originalFetch = globalThis.fetch;
  let clock = 0, polls = 0;
  globalThis.fetch = async (url, init) => {
    assert.ok(!new URL(url).pathname.endsWith("/metrics"));
    const value = init?.method === "POST"
      ? { id: "unsettled", type: "vector_generate" }
      : { id: "unsettled", status: "completed", result: { assetWrites: [{ assetId: "a" }] } };
    if (init?.method !== "POST") polls += 1;
    return { ok: true, json: async () => value };
  };
  try {
    await assert.rejects(
      () => submitAndPoll(
        "http://localhost",
        { case_id: "unsettled", projectId: "p", sourceAssetId: "a", model: "starvector_1b" },
        path.join(root, "events"),
        {},
        { now: () => clock, sleep: async (milliseconds) => { clock += milliseconds; } },
      ),
      /completed but asset publication did not settle within 30 seconds/,
    );
    assert.equal(clock, 30_000);
    assert.equal(polls, 301);
  } finally { globalThis.fetch = originalFetch; await rm(root, { recursive: true, force: true }); }
});

import { limitPassed, runLimits } from "./starvector-terminal-route.mjs";

test("limit acceptance rejects labels, cancellation races and publication residue", () => {
  const empty = { assets: [], files: [] };
  const queued = { scenario: "queued_cancellation" };
  const event = { workerUnloaded: { exited: true }, publicationBefore: empty, publicationAfter: empty, job: { id: "j", status: "canceled", cancelRequested: true, canceledAt: "2026-09-18T00:00:00Z", result: {}, cancellation: { phase: "after_create", observed: { status: "queued", workerId: null }, acknowledgement: { id: "j", cancelRequested: true } } } };
  assert.equal(limitPassed(event, queued), true);
  const residue = structuredClone(event); residue.publicationAfter.files.push({ path: "assets/images/g/.a.tmp/vector.svg" });
  assert.equal(limitPassed(residue, queued), false);
  const race = structuredClone(event); race.job.status = "completed";
  assert.equal(limitPassed(race, queued), false);
  const inflight = structuredClone(event); inflight.job.cancellation.phase = "after_progress"; inflight.job.cancellation.observed = { status: "running", stage: "generating", progress: .26, workerId: "w" };
  assert.equal(limitPassed(inflight, { scenario: "in_flight_cancellation" }), true);
  inflight.job.cancellation.observed.progress = .25;
  assert.equal(limitPassed(inflight, { scenario: "in_flight_cancellation" }), false);
  const limited = { job: { terminalEvidence: { accepted: false, finishReason: "token_limit", canonicalSvgPath: null, previewPngPath: null, comparisonPngPath: null } } };
  assert.equal(limitPassed(limited, { scenario: "token" }), true);
  assert.equal(limitPassed(limited, { scenario: "byte" }), false);
  assert.equal(limitPassed({ job: { terminalEvidence: { accepted: true, finishReason: "eos" } } }, { scenario: "completion" }), true);
});

test("queued cancellation unloads the worker before submission and reloads even after failed proof", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "terminal-limit-worker-")), order = [];
  const record = { ...materializeLimitCases("mlx:1b").find((item) => item.scenario === "queued_cancellation"), projectId: "p", sourceAssetId: "a", model: "starvector_1b" };
  try {
    await assert.rejects(() => runLimits("http://unused", [record], path.join(root, "events"), {}, root, {
      unload: async () => { order.push("unload"); return { status: "succeeded", exited: true }; },
      reload: async () => { order.push("reload"); return { status: "succeeded", worker_pid: 2, previous_worker_pid: 1 }; },
      snapshot: async () => { order.push("snapshot"); return { assets: [], files: [] }; },
      submit: async () => { order.push("submit"); return { id: "j", status: "completed" }; },
      preserve: async () => {},
    }), /did not observe/);
    assert.deepEqual(order, ["unload", "snapshot", "submit", "snapshot", "reload"]);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test("in-flight cancellation is sent only after observed generating progress", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "terminal-inflight-")), originalFetch = globalThis.fetch;
  const running = { id: "j", type: "vector_generate", status: "running", stage: "generating", progress: .26, workerId: "w", result: {} };
  let cancelled = false;
  globalThis.fetch = async (url, init) => {
    const route = new URL(url).pathname;
    assert.ok(!route.endsWith("/metrics"));
    let value = running;
    if (route.endsWith("/cancel")) { cancelled = true; value = { ...running, cancelRequested: true }; }
    else if (init?.method === "POST") value = { id: "j", type: "vector_generate", status: "queued" };
    else if (cancelled) value = { ...running, status: "canceled", cancelRequested: true, canceledAt: "2026-09-18T00:00:00Z" };
    return { ok: true, json: async () => value };
  };
  try {
    const result = await submitAndPoll("http://localhost", { case_id: "inflight", projectId: "p", sourceAssetId: "a", model: "starvector_1b", cancel_after_progress: true }, path.join(root, "events"));
    assert.equal(result.cancellation.phase, "after_progress");
    assert.equal(result.cancellation.observed.workerId, "w");
    assert.equal(result.cancellation.observed.progress, .26);
    assert.equal(result.status, "canceled");
  } finally { globalThis.fetch = originalFetch; await rm(root, { recursive: true, force: true }); }
});

import { cancellationFootprint } from "./starvector-terminal-route.mjs";
import { mkdir } from "node:fs/promises";

test("cancellation footprint observes unregistered staging files inside the owned project", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "terminal-publication-")), originalFetch = globalThis.fetch;
  const project = path.join(root, "service", "data", "projects", "p");
  await mkdir(path.join(project, "assets", "images"), { recursive: true });
  globalThis.fetch = async (url) => ({ ok: true, json: async () => new URL(url).pathname.endsWith("/assets") ? [{ id: "source", lineage: {} }] : { id: "p", path: project } });
  try {
    const args = ["http://localhost", { projectId: "p" }, {}, root, { state_root: "service" }];
    const before = await cancellationFootprint(...args);
    assert.deepEqual(before.files, []);
    const staging = path.join(project, "assets", "images", "g", ".vector.tmp");
    await mkdir(staging, { recursive: true }); await writeFile(path.join(staging, "vector.svg"), "partial");
    const after = await cancellationFootprint(...args);
    assert.equal(after.files.length, 2);
    assert.ok(after.files.some((entry) => entry.path.endsWith(".tmp")));
    assert.notDeepEqual(after, before);
  } finally { globalThis.fetch = originalFetch; await rm(root, { recursive: true, force: true }); }
});
