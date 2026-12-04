// SW-7371: the H3-Image RefMod suite without a model or a GPU. The dry runs execute the real command
// line against a stand-in app (fake-sceneworks-rust-api.mjs): two processes, files on disk, restarts.
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { chmod, mkdir, mkdtemp, readFile, readdir, rm, stat, writeFile } from "node:fs/promises";
import net from "node:net";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { captureProducer, DEFAULT_RENDER, h3FrameCount } from "./h3-refmod-terminal-plan.mjs";
import {
  CHARGE_BYTES_PER_TOKEN, IMAGE_MODEL, ImageApp, LORA, MLX_CAP_GIB, admissionFromLog, assertHistory, buildImagePlan, engineSlots, evidenceViolations, expectedPackedSlots, expectedSlots,
  imageVerdict, memoryReport, missingFiles, models, normalizeImageRequest, readInputs, requiredSnapshots, selectImageCases, stopLeftovers, submitJob, webReplayRequest,
} from "./h3-refmod-terminal-image.mjs";
import { sha256 } from "./lib/file-sha256.mjs";
import { snapshotDir } from "./tier2-ab.mjs";

const SCRIPTS = path.dirname(fileURLToPath(import.meta.url)), ROOT = path.dirname(SCRIPTS);
const DRIVER = path.join(SCRIPTS, "h3-refmod-terminal-image.mjs"), FAKE = path.join(SCRIPTS, "fake-sceneworks-rust-api.mjs");
const SHA = "a".repeat(40), PIN = "b".repeat(40), UUID = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe";
const posix = { skip: process.platform === "win32" && "the stand-in app is a POSIX script" };
const dryRun = { skip: posix.skip || (spawnSync("ffmpeg", ["-version"]).status !== 0 && "needs ffmpeg") };
const inputsEnv = (backend, over = {}) => ({ H3RM_BACKEND: backend, H3RM_SCENEWORKS_SHA: SHA, H3RM_INFERENCE_SHA: PIN, H3RM_EXPECTED_RUNNER: backend === "mlx" ? "nax-macos-2" : "cuda-windows-2", ...over });
const temp = (t) => mkdtemp(path.join(tmpdir(), "sw7371-")).then((dir) => { t.after(() => rm(dir, { recursive: true, force: true })); return dir; });
const freePort = () => new Promise((resolve) => { const server = net.createServer().listen(0, "127.0.0.1", () => { const { port } = server.address(); server.close(() => resolve(port)); }); });

// ── the plan ─────────────────────────────────────────────────────────────────────────────────
test("the plan renders twelve images per backend, plus one video on CUDA, and reads only earlier cases it names", () => {
  for (const backend of ["mlx", "cuda"]) {
    const plan = buildImagePlan(backend), ids = plan.map((c) => c.id);
    assert.equal(new Set(ids).size, ids.length);
    assert.equal(plan.filter((c) => c.kind === "render" || c.kind === "replay").length, 12);
    assert.equal(plan.filter((c) => c.kind === "video").length, backend === "cuda" ? 1 : 0);
    for (const [i, c] of plan.entries()) {
      for (const id of [...c.needs, c.samePixelsAs, c.differsFrom].flat().filter(Boolean)) assert.ok(ids.indexOf(id) >= 0 && ids.indexOf(id) < i, `${c.id} reads ${id} before it ran`);
      const reach = selectImageCases(plan, [c.id]);
      for (const [, ref] of JSON.stringify(c.request ?? {}).matchAll(/"\$cap":"([^"]+)"/g)) {
        const producer = captureProducer(ref, new Set(ids)) ?? "image.setup";
        assert.ok(reach.has(producer) || ref.startsWith("env."), `${c.id} reads ${ref} without needing ${producer}`);
      }
      for (const id of [c.samePixelsAs, c.differsFrom].flat().filter(Boolean)) assert.ok(c.needs.includes(id), `${c.id} compares with ${id}`);
    }
    for (const at of ["AT1", "AT2", "AT3", "AT4"]) assert.ok(plan.some((c) => c.at.includes(at)), at);
  }
});

test("the request takes a card and a case list, and a subset brings what it needs", () => {
  assert.deepEqual(normalizeImageRequest({}), { cudaUuid: null, cases: null });
  assert.throws(() => normalizeImageRequest({ lora: {} }), /takes only cuda_uuid and cases/);
  assert.throws(() => normalizeImageRequest({ cases: [] }), /non-empty/);
  const plan = buildImagePlan("cuda");
  assert.deepEqual([...selectImageCases(plan, ["image.refmod"])].sort(), ["image.create-still", "image.plain", "image.refmod", "image.setup", "image.subject"]);
  assert.throws(() => selectImageCases(plan, ["image.nope"]), /names no case "image.nope"; the cases are image.setup/);
});

test("the MLX suite refuses every Mac but nax-macos-2", () => {
  assert.equal(readInputs(inputsEnv("mlx", { RUNNER_NAME: "nax-macos-2" }), "darwin").backend, "mlx");
  for (const runner of ["nax-macos", "any"]) assert.throws(() => readInputs(inputsEnv("mlx", { H3RM_EXPECTED_RUNNER: runner }), "darwin"), /nax-macos-2 only/);
  assert.throws(() => readInputs(inputsEnv("mlx", { RUNNER_NAME: "nax-macos" }), "darwin"), /landed on a runner other than/);
  assert.throws(() => readInputs(inputsEnv("cuda", { RUNNER_NAME: "cuda-windows-2" }), "darwin"), /cannot run the cuda lane/);
});

test("slots: one per native image, then a RefMod's frames per copy, none at strength zero", () => {
  const frames = { still: 1, clip: 5 }, of = (id) => frames[id];
  assert.deepEqual(expectedSlots({ referenceAssetIds: ["a", "b"], refModIds: [{ id: "still", strength: 1 }, { id: "clip", strength: 0.5, options: { copies: 2 } }, { id: "clip", strength: 0 }] }, of), { native: 2, perRefMod: [1, 10, 0], total: 13 });
  assert.deepEqual(expectedSlots({}, of), { native: 0, perRefMod: [], total: 0 });
});

test("the engine's report is read in both backends' shapes and holds the same slots the request asks for", () => {
  const request = { referenceAssetIds: ["a"], refModIds: [{ id: "off", strength: 0 }, { id: "clip", strength: 0.7, options: { copies: 2 } }], refModComposition: { retention: 0.4 } };
  const want = expectedPackedSlots(request, () => ({ t: 2, h: 8, w: 4 })), strength = Math.fround(Math.fround(0.7) * Math.fround(0.4)), strengthBits = new Uint32Array(new Float32Array([strength]).buffer)[0];
  const slot = (copy, frame) => ({ source: "refmod", index: 0, copy, frame, latent: [8, 4] });
  assert.deepEqual(want, [{ source: "image", index: 0 }, ...[[0, 0], [0, 1], [1, 0], [1, 1]].map((at) => ({ ...slot(...at), strength }))]);
  const fact = { slots: want.map(({ strength: s, ...rest }) => (s === undefined ? rest : { ...rest, strength_bits: strengthBits })), augmentation_seeds: [[1]], step_mix_bits: [0x3f800000, 0x3f000000] };
  for (const value of [{ h3_image_reference_slots: fact }, { operations: { h3_image_reference_slots: [{ value: fact, repetitions: 1 }] } }]) {
    assert.deepEqual(engineSlots({ jobId: "x", execution: { state: "resolved", identity: { quality_policy: { state: "resolved", value } } } }), { slots: want, step_mixes: [1, 0.5] });
  }
  assert.deepEqual(engineSlots({ execution: { identity: { quality_policy: { value: {} } } } }), { slots: [], step_mixes: [] });
  assert.equal(engineSlots({ execution: { state: "unavailable", reason: {} } }), null);
});

test("a submission waits for a slow model-file check, within a limit, and gives up on any other refusal", async () => {
  const slow = { status: 409, value: { detail: "Model-file verification timed out. Check that the model library is reachable, then retry Generate." } };
  const app = (...answers) => ({ calls: 0, assertRunning() {}, async call() { this.calls += 1; return answers[Math.min(this.calls, answers.length) - 1]; } });
  const recovers = app(slow, slow, { status: 201, value: { id: "j" } });
  assert.deepEqual(await submitJob(recovers, "/r", {}, { pauseMs: 1 }), { id: "j" });
  assert.deepEqual([recovers.calls, recovers.submitting], [3, null]);
  await assert.rejects(submitJob(app(slow), "/r", {}, { pauseMs: 1, modelCheckSeconds: 0 }), /refused after 0 s \(HTTP 409\).*verification timed out/);
  const refused = app({ status: 409, value: { detail: "changed on disk" } });
  await assert.rejects(submitJob(refused, "/r", {}, { pauseMs: 1 }), /changed on disk/);
  assert.equal(refused.calls, 1);
});

// ── measurements and the report ──────────────────────────────────────────────────────────────
test("admission is read from the worker's own lines, and a missing one stays unknown", () => {
  const line = (value) => JSON.stringify(value);
  assert.deepEqual(admissionFromLog([
    "not json", "{broken", line({ event: "generation_memory_policy_applied", strategy: "resident" }),
    `2026-12-03 INFO ${line({ fields: { message: "selection uses an estimate-backed candidate" }, strategy: "staged", basis: "derived", raw_peak_bytes: 10, widened_peak_bytes: 12 })}`,
  ].join("\n")), { strategy: "staged", basis: "derived", raw_peak_bytes: 10, admitted_peak_bytes: 12, mlx_limit_bytes: null });
  const mlx = admissionFromLog(line({ event: "mlx_request_memory_limit_applied", evidenceCeilingBytes: 99, appliedBytes: 120 }));
  assert.deepEqual([mlx.admitted_peak_bytes, mlx.mlx_limit_bytes], [99, 99]);
  assert.equal(admissionFromLog("").admitted_peak_bytes, null);
});

test("the memory table puts the derived RefMod charge beside the measured difference", () => {
  const measured = (peak) => ({ peak_memory_bytes: peak, admitted_peak_bytes: 100, peak_over_admitted: peak && peak / 100, strategy: "staged" });
  const rows = memoryReport([{ id: "image.plain", measured: measured(50) }, { id: "image.refmod", measured: measured(57), slots: { refmod_tokens: 1000 } }, { id: "image.create-still" }, { id: "video.refmod", kind: "video", measured: measured(9) }, { id: "image.composition", measured: measured(null) }]);
  assert.deepEqual(rows.map((r) => r.case), ["image.plain", "image.refmod", "image.composition"]);
  assert.deepEqual([rows[1].derived_charge_bytes, rows[1].measured_over_plain_bytes, rows[2].measured_over_plain_bytes], [1000 * CHARGE_BYTES_PER_TOKEN, 7, null]);
});

test("the derived charge is the one the worker adds", async () => {
  const worker = await readFile(path.join(ROOT, "crates/sceneworks-worker/src/image_jobs/ref_mod_tests.rs"), "utf8");
  assert.ok(worker.replaceAll("_", "").includes(String(CHARGE_BYTES_PER_TOKEN)), "the worker's per-token charge changed: update CHARGE_BYTES_PER_TOKEN");
});

test("a run passes only when every selected case passed", () => {
  const of = (...statuses) => imageVerdict({ cases: statuses.map((status, i) => ({ id: `c${i}`, status })) });
  assert.deepEqual([of("passed", "passed").status, of("passed", "not_selected").status, of("passed", "failed").status, of("passed", "blocked").status, of("passed", "running").status, of().status], ["passed", "passed", "failed", "failed", "failed", "failed"]);
  assert.equal(of("passed", "not_selected").complete, false, "a subset is marked partial");
});

test("evidence: images are allowed, runner paths and unexpected files are not", async (t) => {
  const dir = await temp(t), secret = "/opt/actions/work-7371";
  await writeFile(path.join(dir, "receipt.json"), JSON.stringify({ error: 'the API said {"detail":"a \\"quoted\\" name"}' }));
  await writeFile(path.join(dir, "ok.png"), Buffer.from([137, 80, 78, 71, 47, 116, 109, 112, 47]));
  assert.deepEqual(await evidenceViolations(dir, [secret]), []);
  await writeFile(path.join(dir, "leak.png"), `PNG workflow ${secret}/owl.png`);
  await writeFile(path.join(dir, "path.json"), JSON.stringify({ a: [{ b: "C:\\runner\\x.bin" }] }));
  await writeFile(path.join(dir, "owl.safetensors"), "x");
  assert.deepEqual((await evidenceViolations(dir, [secret])).map((v) => `${v.file}: ${v.reason}`).sort(), ["leak.png: runner path", "owl.safetensors: unexpected file", "path.json: absolute path"]);
});

test("the history record must hold every RefMod used, its settings and its exact file", () => {
  const body = { refModIds: [{ id: "a", strength: 1, options: { copies: 2 } }, { id: "b", strength: 0 }], refModComposition: { retention: 0.5 } };
  const record = (over = {}, composition = { retention: 0.5 }) => ({ recipe: { seed: 1, normalizedSettings: { refModIds: [{ id: "a", strength: 1, options: { copies: 2 }, artifactSha256: "f", ...over }], refModComposition: composition } } });
  assertHistory(record(), body, () => "f");
  assert.throws(() => assertHistory(record({ artifactSha256: "e" }), body, () => "f"), /file digest/);
  assert.throws(() => assertHistory(record({ id: "z" }), body, () => "f"), /names no RefMod/);
  assert.throws(() => assertHistory(record({}, null), body, () => "f"), /composition/);
});

test("the replay request comes from the web app's own code and keeps the RefMods and composition", async () => {
  const refModIds = [{ id: "refmod_1", strength: 1, options: { copies: 2 }, artifactSha256: "f".repeat(64) }];
  const request = await webReplayRequest({ recipe: { mode: "text_to_image", model: IMAGE_MODEL, prompt: "an owl", seed: 5, loras: [], normalizedSettings: { width: 1024, height: 1024, count: 1, refModIds, refModComposition: { retention: 0.5 } }, rawAdapterSettings: { steps: 6, mlxQuantize: 16, memoryStrategy: "staged" } } });
  assert.deepEqual([request.model, request.prompt, request.width, request.height, request.refModIds, request.refModComposition, request.advanced], [IMAGE_MODEL, "an owl", 1024, 1024, refModIds, { retention: 0.5 }, { steps: 6, mlxQuantize: 16 }]);
});

// ── model files ──────────────────────────────────────────────────────────────────────────────
async function fill(hub, snapshots) {
  for (const s of snapshots) for (const name of s.files) { const file = path.join(snapshotDir(hub, s.repo, s.revision), name); await mkdir(path.dirname(file), { recursive: true }); await writeFile(file, "x"); }
}

test("model files: the image model at bf16 and the LoRA on a Mac, the video model too on CUDA, at a tier already there", async (t) => {
  const hub = path.join(await temp(t), "hub"), need = (backend) => { const plan = buildImagePlan(backend); return requiredSnapshots({ backend, selected: selectImageCases(plan, null), hub }); };
  const mac = await need("mlx");
  assert.ok(mac.every((s) => s.files.length && s.files.every((f) => !f.includes("*"))), "every pattern is expanded to files");
  assert.ok(mac.some((s) => s.repo === LORA.repo && s.files.includes(LORA.file)));
  assert.ok(!mac.some((s) => s.repo === "MiniMaxAI/MiniMax-H3" && s.files.some((f) => f.startsWith("vae/"))), "a staged Mac has no H3 video encoder, so creation uses H3-Image's");
  const bare = await need("cuda");
  assert.ok(bare.length > mac.length);
  assert.ok(bare.some((s) => s.files.includes("minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors")), "the video case's turbo LoRA is fetched before the build");
  assert.ok(!mac.some((s) => s.files.some((f) => f.includes("turbo"))));
  assert.deepEqual(await missingFiles(hub, mac), mac);
  await fill(hub, mac);
  assert.deepEqual(await missingFiles(hub, mac), []);
  const { files: [first] } = mac[0];
  await rm(path.join(snapshotDir(hub, mac[0].repo, mac[0].revision), first));
  assert.deepEqual((await missingFiles(hub, mac)).map((s) => s.files), [[first]], "only the missing file is fetched");
});

test("models phase: downloads only what is missing, then uses the Mac's local copy and passes it on", async (t) => {
  const root = await temp(t), hub = path.join(root, "library", "hub"), stage = path.join(root, "stage"), calls = [];
  const env = inputsEnv("mlx", { H3RM_MODEL_LIBRARY: path.dirname(hub), H3RM_STAGE: stage, H3RM_INFERENCE_CHECKOUT: path.join(root, "inference"), H3RM_EVIDENCE: path.join(root, "evidence"), RUNNER_TEMP: root, GITHUB_ENV: path.join(root, "env"), GITHUB_RUN_ID: "1", GITHUB_RUN_ATTEMPT: "1" });
  let failures = 1;
  const run = async (command, args, options = {}) => {
    calls.push(args.join(" "));
    const script = args.find((a) => a.endsWith(".py")) ?? "";
    if (script.endsWith("sensenova_product_provision.py")) {
      if (failures-- > 0) throw new Error("network");
      assert.equal(options.env.HF_HUB_CACHE, hub);
      await fill(hub, [JSON.parse(await readFile(args[args.indexOf(script) + 1], "utf8"))]);
    }
    if (script.endsWith("stage_snapshots_locally.py")) { await mkdir(path.join(stage, "hub"), { recursive: true }); return `${path.join(stage, "hub")}\n`; }
    return "";
  };
  const first = await models(env, { run });
  assert.equal(first.library, stage);
  assert.equal(await readFile(env.GITHUB_ENV, "utf8"), `H3RM_MODEL_LIBRARY=${stage}\n`);
  assert.equal(first.downloaded.length, first.snapshots.length);
  assert.equal(calls.filter((c) => c.includes("sensenova_product_provision")).length, first.snapshots.length + 1, "a failed download is tried again");
  const refs = await readdir(path.join(stage, "hub"));
  assert.equal(await readFile(path.join(stage, "hub", `models--${LORA.repo.replace("/", "--")}`, "refs", "main"), "utf8"), LORA.revision);
  assert.ok(refs.length >= 2);
  assert.deepEqual(await evidenceViolations(env.H3RM_EVIDENCE, [root]), []);
  // Everything present and already on a local disk: no download, no copy, the library stays.
  calls.length = 0;
  const second = await models(env, { run: async (command, args) => { calls.push(args.join(" ")); return `${hub}\n`; } });
  assert.deepEqual([second.downloaded, second.copied_to_local_disk, second.library, calls.length], [[], false, path.dirname(hub), 1]);
  await assert.rejects(models({ ...env, H3RM_MODEL_LIBRARY: path.join(root, "empty") }, { run: async (_c, args) => { if (args.some((a) => a.endsWith("provision.py"))) throw new Error("gone"); return ""; } }), /gone/);
});

// ── the whole command line, against the stand-in app ─────────────────────────────────────────
let clip;
async function scene(t, { backend = "cuda", request = {}, fault = "" } = {}) {
  const root = await temp(t), bin = path.join(root, "bin"), library = path.join(root, "library"), port = await freePort();
  await mkdir(bin);
  // `cargo build` here installs a launcher for the stand-in app where cargo would put the binary.
  const launcher = `#!/bin/sh\nexec "${process.execPath}" "${FAKE}"\n`;
  await writeFile(path.join(bin, "cargo"), `#!/bin/sh\nmkdir -p "$CARGO_TARGET_DIR/release"\nif [ "$FAKE_FAULT" = build-hang ]; then exec sleep 300; fi\ncat > "$CARGO_TARGET_DIR/release/sceneworks-rust-api" <<'APP'\n${launcher}APP\nchmod +x "$CARGO_TARGET_DIR/release/sceneworks-rust-api"\n`);
  await chmod(path.join(bin, "cargo"), 0o755);
  const lora = Buffer.from("a stand-in LoRA"), loraFile = path.join(snapshotDir(path.join(library, "hub"), LORA.repo, LORA.revision), LORA.file);
  await mkdir(path.dirname(loraFile), { recursive: true });
  await writeFile(loraFile, lora);
  // Two constants the run cannot have here: the real LoRA's digest, and the fixed port.
  const hook = path.join(root, "hook.mjs");
  await writeFile(hook, `import { registerHooks } from "node:module";
registerHooks({ load(url, context, next) { const r = next(url, context); return /h3-refmod-terminal(-image)?\\.mjs$/.test(url) ? { ...r, source: String(r.source).replace("${LORA.sha256}", "${sha256(lora)}").replace("const PORT = 17962", "const PORT = ${port}") } : r; } });\n`);
  if (!clip) {
    clip = path.join(await mkdtemp(path.join(tmpdir(), "sw7371-clip-")), "clip.mp4");
    assert.equal(spawnSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", `testsrc=size=${DEFAULT_RENDER.width}x${DEFAULT_RENDER.height}:rate=24`, "-frames:v", String(h3FrameCount(DEFAULT_RENDER)), "-pix_fmt", "yuv420p", clip]).status, 0);
  }
  const env = {
    ...process.env, PATH: `${bin}${path.delimiter}${process.env.PATH}`, ...inputsEnv(backend), H3RM_REQUEST: JSON.stringify(request), H3RM_SKIP_PIN_CHECK: "1", RUNNER_TEMP: path.join(root, "temp"),
    H3RM_WORK: path.join(root, "work"), H3RM_EVIDENCE: path.join(root, "evidence"), H3RM_MODEL_LIBRARY: library, FAKE_FAULT: fault, FAKE_VIDEO: clip, GITHUB_RUN_ID: "77", GITHUB_RUN_ATTEMPT: "1",
  };
  delete env.RUNNER_NAME; delete env.NODE_TEST_CONTEXT;
  const start = (phase) => {
    const child = spawn(process.execPath, ["--import", hook, DRIVER, phase], { cwd: root, env, stdio: ["ignore", "pipe", "pipe"] });
    const out = { child, text: "" };
    for (const stream of [child.stdout, child.stderr]) stream.on("data", (d) => { out.text += d; });
    out.done = new Promise((resolve) => child.once("exit", (code, signal) => resolve({ code, signal, text: out.text })));
    out.until = async (needle) => { for (let i = 0; i < 600; i += 1) { if (out.text.includes(needle)) return; assert.equal(child.exitCode, null, out.text); await new Promise((r) => setTimeout(r, 50)); } throw new Error(`never printed ${needle}: ${out.text}`); };
    return out;
  };
  const evidence = async (name) => JSON.parse(await readFile(path.join(env.H3RM_EVIDENCE, name), "utf8"));
  const running = async () => (await readFile(path.join(env.H3RM_WORK, "processes.jsonl"), "utf8")).trim().split("\n").map((l) => JSON.parse(l).pid).filter((pid) => { try { process.kill(pid, 0); return true; } catch { return false; } });
  return { root, env, port, start, evidence, running };
}

test("dry run: every CUDA case through the real command line, with the restart, the refusals and the replay", dryRun, async (t) => {
  const s = await scene(t, { request: { cuda_uuid: UUID }, fault: "slow-model-check" });
  const run = await s.start("campaign").done;
  const receipt = await s.evidence("receipt.json"), by = Object.fromEntries(receipt.cases.map((c) => [c.id, c]));
  assert.equal(run.code, 0, `${run.text}\n${JSON.stringify(receipt.cases.filter((c) => c.status !== "passed"), null, 1)}`);
  assert.deepEqual([receipt.status, receipt.verdict.complete, receipt.cases.length], ["passed", true, buildImagePlan("cuda").length]);
  // What each acceptance test rests on.
  assert.ok(by["image.zero-strength"].compared[0].same_pixels && by["image.replay"].compared[0].same_pixels);
  assert.equal(by["image.replay"].compared[0].same_file_bytes, false, "file bytes are reported, not required: the PNG carries its own job");
  assert.deepEqual([by["image.refmod-natives"].slots.total, by["image.refmod-frames"].slots.total, by["image.composition"].slots.total, by["image.zero-strength"].slots.total], [3, 2, 2, 0]);
  assert.equal(by["image.step-curve"].slots.step_mixes.length, 6);
  assert.deepEqual(by["image.refusals"].refused.map((r) => r.status), [400, 400, 409]);
  assert.equal(by["image.create-still"].made_without_h3_video_encoder, true);
  assert.equal(by["image.restart"].app_start, 2);
  assert.equal(by["image.replay"].request.refModIds[0].artifactSha256, by["image.create-still"].artifact_sha256);
  assert.ok(by["image.lora"].submits.some((x) => x.status === 409), "the claim-convergence answer was retried");
  assert.deepEqual(by["image.subject"].submits.map((x) => x.status), [409, 201], "a model-file check cut off by the API was asked for again");
  assert.equal(by["image.refusals"].queued_by_refusals, 0);
  // What the engine reported, per setting.
  const packed = (id) => by[id].engine.slots.map((x) => (x.source === "image" ? `image ${x.index}` : `copy ${x.copy} frame ${x.frame} at ${x.strength}`));
  assert.deepEqual(packed("image.refmod-natives"), ["image 0", "image 1", "copy 0 frame 0 at 1"]);
  assert.deepEqual(packed("image.refmod-frames"), ["copy 0 frame 0 at 1", "copy 0 frame 1 at 1"]);
  for (const id of ["image.composition", "image.replay"]) assert.deepEqual(packed(id), ["copy 0 frame 0 at 0.5", "copy 1 frame 0 at 0.5"]);
  assert.deepEqual([packed("image.zero-strength"), packed("image.natives"), new Set(by["image.step-curve"].engine.step_mixes).size], [[], ["image 0", "image 1"], 6]);
  assert.equal(by["image.refmod-lora"].engine.available, false, "Candle reports nothing with a LoRA");
  assert.deepEqual(by["image.refmod-lora"].compared.map((x) => [x.with, x.minimum, x.mean_abs_delta > x.minimum]), [["image.refmod", 2, true], ["image.lora", 2, true]]);
  // Timings and memory for every render, and the derived charge beside them.
  for (const c of receipt.cases.filter((x) => ["render", "replay", "video"].includes(x.kind))) assert.ok(c.seconds >= 0 && c.measured.peak_memory_bytes > 0 && c.measured.admitted_peak_bytes > 0, c.id);
  const row = receipt.memory.find((r) => r.case === "image.refmod");
  assert.deepEqual([row.refmod_tokens, row.measured_over_plain_bytes, row.admitted_peak_bytes], [1024, 1024 * 2e5, 60e9 + 1024 * 1e5]);
  // The artifact: the report, one picture per render, both sheets, nothing else and no runner path.
  const files = await readdir(s.env.H3RM_EVIDENCE);
  assert.deepEqual(files.filter((f) => f.endsWith(".png")).sort(), [...receipt.cases.filter((c) => c.image).map((c) => c.image), "contact-sheet.png"].sort());
  assert.deepEqual(files.filter((f) => !f.endsWith(".png")).sort(), ["contact-sheet.html", "preflight.json", "receipt.json", "summary.json"]);
  assert.equal(receipt.contact_sheet.order.length, 13);
  assert.deepEqual(await evidenceViolations(s.env.H3RM_EVIDENCE, [s.root]), []);
  const summary = await s.evidence("summary.json");
  assert.equal(summary.by_acceptance_test.AT1["image.replay"], "passed");
  assert.deepEqual(await s.running(), [], "nothing is left running");
  // The stop step after a good run changes nothing.
  assert.equal((await s.start("stop").done).code, 0);
  assert.deepEqual((await s.evidence("receipt.json")).status, "passed");
});

test("dry run: a replay that differs fails its case and the run", dryRun, async (t) => {
  const s = await scene(t, { request: { cases: ["image.replay"] }, fault: "replay-differs" });
  assert.equal((await s.start("campaign").done).code, 1);
  const receipt = await s.evidence("receipt.json"), replay = receipt.cases.find((c) => c.id === "image.replay");
  assert.deepEqual([receipt.status, receipt.verdict.failed, receipt.verdict.complete], ["failed", ["image.replay"], false]);
  assert.match(replay.error, /the pixels differ from image.composition/);
  assert.ok(replay.image && replay.seconds >= 0, "the failed render is still reported");
});

// A worker that loses one thing between the request and the engine. The named case must fail, and no case before it.
const PACKED = /the reference slots the engine packed/;
for (const [fault, id, error] of [
  ["drops-refmod", "image.refmod", PACKED],
  ["drops-refmod-beside-natives", "image.refmod-natives", PACKED],
  ["drops-natives", "image.refmod-natives", PACKED],
  ["drops-refmod-beside-lora", "image.refmod-lora", /the pixels equal image\.lora/],
  ["drops-lora-beside-refmod", "image.refmod-lora", /the pixels equal image\.refmod/],
  ["drops-lora", "image.lora", /the pixels equal image\.plain/],
  ["drops-copies", "image.composition", PACKED],
  ["drops-retention", "image.composition", PACKED],
  ["drops-frames", "image.refmod-frames", PACKED],
  ["drops-step-curve", "image.step-curve", /the engine's step mixes are 1, 1, 1, 1, 1, 1, not 1, 0\.9/],
  ["no-report", "image.subject", /the engine gave no execution report/],
  ["refusal-queues", "image.refusals", /queued 1 job\(s\): model_download/],
]) {
  test(`dry run: ${fault} fails ${id}`, dryRun, async (t) => {
    const s = await scene(t, { request: { cases: [id] }, fault });
    assert.equal((await s.start("campaign").done).code, 1);
    const receipt = await s.evidence("receipt.json"), failed = receipt.cases.filter((c) => c.status === "failed");
    assert.deepEqual([receipt.status, failed.map((c) => c.id)], ["failed", [id]]);
    assert.match(failed[0].error, error);
  });
}

test("dry run: a worker that dies is reported with its last lines, without runner paths", dryRun, async (t) => {
  const s = await scene(t, { request: { cases: ["image.plain"] }, fault: "crash:2" });
  assert.equal((await s.start("campaign").done).code, 1);
  const receipt = await s.evidence("receipt.json"), plain = receipt.cases.find((c) => c.id === "image.plain");
  assert.match(plain.error, /worker process exited \(code 101\)[\s\S]*panicked reading <path>/);
  assert.match(await readFile(path.join(s.env.H3RM_EVIDENCE, "failure-logs.txt"), "utf8"), /panicked reading <path>/);
  assert.deepEqual(await evidenceViolations(s.env.H3RM_EVIDENCE, [s.root]), []);
  assert.deepEqual(await s.running(), []);
});

test("dry run: a cancel stops the app and still writes the report, in a render and in the build", dryRun, async (t) => {
  const s = await scene(t, { request: { cases: ["image.plain"] }, fault: "hang:2" });
  const run = s.start("campaign");
  await run.until(" image.plain");
  await new Promise((r) => setTimeout(r, 500));
  run.child.kill("SIGTERM");
  assert.equal((await run.done).code, 1);
  const receipt = await s.evidence("receipt.json");
  assert.deepEqual([receipt.status, receipt.error], ["interrupted", "the run was stopped by SIGTERM"]);
  assert.equal(receipt.cases.find((c) => c.id === "image.setup").status, "passed");
  assert.deepEqual(await s.running(), []);
  const build = await scene(t, { fault: "build-hang" }), building = build.start("campaign");
  await building.until("building the app");
  for (let i = 0; i < 100 && !(await build.running()).some((pid) => pid !== building.child.pid); i += 1) await new Promise((r) => setTimeout(r, 50));
  building.child.kill("SIGINT");
  assert.equal((await building.done).code, 1);
  assert.equal((await build.evidence("summary.json")).status, "interrupted");
  assert.deepEqual(await build.running(), []);
});

test("dry run: after the driver itself is killed, the stop step ends the app and finishes the report", dryRun, async (t) => {
  const s = await scene(t, { request: { cases: ["image.plain"] }, fault: "hang:2" });
  const run = s.start("campaign");
  await run.until(" image.plain");
  await new Promise((r) => setTimeout(r, 500));
  run.child.kill("SIGKILL");
  await run.done;
  assert.equal((await s.running()).length, 2, "the API and the worker outlive a killed driver");
  const stop = await s.start("stop").done;
  assert.equal(stop.code, 0, stop.text);
  assert.deepEqual(await s.running(), []);
  const receipt = await s.evidence("receipt.json");
  assert.deepEqual([receipt.status, receipt.cases.find((c) => c.id === "image.plain").status], ["interrupted", "interrupted"]);
  assert.ok(await stat(path.join(s.env.H3RM_EVIDENCE, "contact-sheet.png")).catch(() => null) === null, "no image finished, so no sheet");
});

test("the stop step leaves a pid that now runs something else alone", posix, async (t) => {
  const work = await temp(t), other = spawn("sleep", ["30"]);
  t.after(() => other.kill());
  await writeFile(path.join(work, "processes.jsonl"), `${JSON.stringify({ pid: other.pid, match: "sceneworks-rust-api" })}\n`);
  assert.equal(await stopLeftovers(work), 0);
  assert.equal(other.exitCode, null);
});

// The Mac's worker runs under the real footprint guard here, with the stand-in app inside it.
test("dry run: the MLX worker runs under the memory guard, stops cleanly and reports its peak", { skip: dryRun.skip || (process.platform !== "darwin" || spawnSync("python3.12", ["-V"]).status !== 0) && "needs macOS and python3.12" }, async (t) => {
  const s = await scene(t, { backend: "mlx" });
  class Local extends ImageApp {
    constructor(options) { super({ ...options, port: s.port, freeMemoryGib: () => 120 }); }
    async build() { this.binary = path.join(this.work, "sceneworks-rust-api"); await writeFile(this.binary, `#!/bin/sh\nexec "${process.execPath}" "${FAKE}"\n`, { mode: 0o755 }); return {}; }
  }
  // The CUDA dry run covers the cases, which are the same code. Here: start, guard, stop, peaks.
  await mkdir(s.env.H3RM_WORK, { recursive: true });
  const app = new Local({ backend: "mlx", work: s.env.H3RM_WORK, modelLibrary: s.env.H3RM_MODEL_LIBRARY, env: s.env });
  await app.build();
  await app.start();
  assert.ok(app.workerLog.endsWith("worker-1-output.log"), "the worker's own lines are read from the guard's log");
  await app.restart();
  await app.stop();
  const peaks = await app.guardPeaks();
  assert.deepEqual(peaks.map((p) => [p.app_start, p.stopped, p.peak_tree_sampled_bytes > 0]), [[1, null, true], [2, null, true]]);
  assert.deepEqual(await s.running(), []);
  app.freeMemoryGib = () => 85;
  await assert.rejects(app.start(), new RegExp(`not started: 85.0 GiB of memory free, and the ${MLX_CAP_GIB} GiB worker cap needs 90`));
  await app.stop();
});

// ── the workflow ─────────────────────────────────────────────────────────────────────────────
test("workflow: dispatch only, the right machines, a limit on every step, cleanup and upload always", async () => {
  const read = (name) => readFile(path.join(ROOT, ".github", "workflows", name), "utf8");
  const [workflow, router, driver] = await Promise.all([read("h3-refmod-image-terminal.yml"), read("server-candle-linux.yml"), readFile(DRIVER, "utf8")]);
  assert.deepEqual([...workflow.slice(workflow.indexOf("\non:\n"), workflow.indexOf("\npermissions:")).matchAll(/^ {2}(\w+):/gm)].map((m) => m[1]), ["workflow_call"]);
  assert.match(workflow, /if: \$\{\{ github\.event_name == 'workflow_dispatch' && /);
  assert.match(workflow, /inputs\.backend == 'mlx' && fromJSON\('\["self-hosted","macOS","ARM64","real-weights","cv-validation"\]'\)/);
  const steps = workflow.slice(workflow.indexOf("\n    steps:\n")).split(/\n {6}- /).slice(1);
  for (const step of steps) assert.match(step, /\n {8}timeout-minutes: \d+/, step.split("\n")[0]);
  const jobLimit = Number(workflow.match(/\n {4}timeout-minutes: (\d+)/)[1]);
  assert.ok(steps.reduce((n, step) => n + Number(step.match(/timeout-minutes: (\d+)/)[1]), 0) <= jobLimit, "the job limit cannot cut a step short");
  const at = (name) => { const i = steps.findIndex((step) => step.startsWith(`name: ${name}`)); assert.ok(i >= 0, name); return i; };
  const order = ["Fetch missing model files", "Run the cases", "Stop what is still running", "Remove the local weight copy", "Check whether the driver refused", "Write the job summary", "Retain the report"].map(at);
  assert.deepEqual(order, [...order].sort((a, b) => a - b));
  for (const name of ["Stop what is still running", "Remove the local weight copy", "Check whether the driver refused", "Write the job summary", "Retain the report"]) assert.match(steps[at(name)], /\n {8}if: .*always\(\)/, name);
  for (const name of ["Write the job summary", "Retain the report"]) assert.match(steps[at(name)], /steps\.evidence_gate\.outputs\.refused != 'true'/);
  // Every variable the driver reads is one the workflow sets.
  const reads = new Set([...driver.matchAll(/env\.(H3RM_[A-Z_]+)/g)].map((m) => m[1]));
  for (const name of reads) assert.ok(name === "H3RM_SKIP_PIN_CHECK" || new RegExp(`${name}(:|=)`).test(workflow), name);
  // The dispatcher's two operations reach it, and its own triggers stay manual.
  const job = router.slice(router.indexOf("\n  h3-refmod-image:\n"), router.indexOf("\n  starvector-source-closure:\n"));
  assert.match(job, /starvector_terminal_operation == 'h3-refmod-image-mlx' \|\| inputs\.starvector_terminal_operation == 'h3-refmod-image-cuda'/);
  assert.match(job, /uses: \.\/\.github\/workflows\/h3-refmod-image-terminal\.yml/);
  const declared = [...workflow.slice(0, workflow.indexOf("\npermissions:")).matchAll(/^ {6}(\w+):$/gm)].map((m) => m[1]);
  assert.deepEqual([...job.slice(job.indexOf("    with:")).matchAll(/^ {6}(\w+):/gm)].map((m) => m[1]).sort(), declared.sort());
});

test("workflow: the cleanup removes only this run's two directories", posix, async (t) => {
  const workflow = await readFile(path.join(ROOT, ".github/workflows/h3-refmod-image-terminal.yml"), "utf8");
  const step = workflow.slice(workflow.indexOf("- name: Remove the local weight copy"));
  const script = step.slice(step.indexOf("run: |\n") + 7, step.indexOf("\n      - name: Check")).replace(/^ {10}/gm, "");
  const root = await temp(t), dirs = ["h3-refmod-image-weights-5-1", "5-1-image", "5-1", "library"];
  for (const d of dirs) await mkdir(path.join(root, d));
  const run = (stage, work) => spawnSync("bash", ["-c", script], { env: { PATH: process.env.PATH, GITHUB_RUN_ID: "5", GITHUB_RUN_ATTEMPT: "1", H3RM_STAGE: stage, H3RM_WORK: work }, encoding: "utf8" });
  assert.equal(run(path.join(root, "library"), path.join(root, "5-1")).status, 0);
  assert.equal((await readdir(root)).length, 4, "another directory is never removed");
  assert.equal(run(path.join(root, dirs[0]), path.join(root, dirs[1])).status, 0);
  assert.deepEqual((await readdir(root)).sort(), ["5-1", "library"]);
  assert.equal(spawnSync("bash", ["-c", script], { env: { PATH: process.env.PATH, GITHUB_RUN_ID: "5", GITHUB_RUN_ATTEMPT: "1" } }).status, 0, "nothing was created yet");
});
