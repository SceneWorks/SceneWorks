// A stand-in for the built sceneworks-rust-api, for h3-refmod-terminal-image.test.mjs only: the API
// and its worker as two real processes over one state directory, with the app's refusals and file
// layout, and deterministic pictures instead of a model. FAKE_FAULT makes one thing go wrong.
import { createHash, randomUUID } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import zlib from "node:zlib";

const env = process.env, data = env.SCENEWORKS_DATA_DIR, fault = env.FAKE_FAULT ?? "";
const dir = (name) => { const d = path.join(data, name); fs.mkdirSync(d, { recursive: true }); return d; };
const jobsDir = dir("jobs"), workersDir = dir("workers"), dbFile = path.join(data, "db.json");
const sha = (value) => createHash("sha256").update(typeof value === "string" || Buffer.isBuffer(value) ? value : JSON.stringify(value)).digest("hex");
const readJson = (file) => JSON.parse(fs.readFileSync(file, "utf8"));
const writeJson = (file, value) => { fs.writeFileSync(`${file}.tmp`, JSON.stringify(value)); fs.renameSync(`${file}.tmp`, file); };
const STEP_MIXES = [1, 0.9, 0.7, 0.5, 0.3, 0.1];
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** A 1024x1024 PNG of coloured blocks from `key`, carrying a request chunk as the app's PNGs do. */
function picture(key, note) {
  const colors = createHash("shake256", { outputLength: 192 }).update(key).digest(), size = 1024, raw = Buffer.alloc(size * (size * 3 + 1));
  for (let y = 0; y < size; y += 1) for (let x = 0; x < size; x += 1) colors.copy(raw, y * (size * 3 + 1) + 1 + x * 3, ((y >> 7) * 8 + (x >> 7)) * 3, ((y >> 7) * 8 + (x >> 7)) * 3 + 3);
  const chunk = (type, body) => { const head = Buffer.alloc(4), tail = Buffer.alloc(4), named = Buffer.concat([Buffer.from(type), body]); head.writeUInt32BE(body.length); tail.writeUInt32BE(zlib.crc32(named)); return Buffer.concat([head, named, tail]); };
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(size, 0); ihdr.writeUInt32BE(size, 4); ihdr[8] = 8; ihdr[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("tEXt", Buffer.from(`workflow\0${note}`)), chunk("IDAT", zlib.deflateSync(raw, { level: 1 })), chunk("IEND", Buffer.alloc(0))]);
}

async function worker() {
  const id = env.SCENEWORKS_WORKER_ID, record = path.join(workersDir, `${id}.json`);
  writeJson(record, { id, pid: process.pid, status: "idle", capabilities: ["image_generate", "image_edit", "video_generate", "ref_mod_create"] });
  process.on("SIGTERM", () => { fs.rmSync(record, { force: true }); process.exit(0); });
  const starts = path.join(data, "worker-starts"); fs.appendFileSync(starts, "x");
  const restarted = fs.readFileSync(starts, "utf8").length > 1;
  for (;;) {
    for (const name of fs.readdirSync(jobsDir).filter((n) => n.endsWith(".json"))) {
      const file = path.join(jobsDir, name), job = readJson(file);
      if (job.status !== "queued") continue;
      if (fault === `hang:${job.number}`) { writeJson(file, { ...job, status: "running", message: "denoising" }); continue; }
      if (fault === `crash:${job.number}`) { console.error(`panicked reading ${path.join(data, "private.bin")}`); process.exit(101); }
      writeJson(file, { ...job, ...run(job, restarted) });
    }
    await sleep(20);
  }
}

function run(job, restarted) {
  const db = readJson(dbFile), p = job.payload, project = db.project;
  if (job.type === "ref_mod_create") {
    const source = db.assets.find((a) => a.id === p.inputs[0].assetId), t = source.file.path.endsWith(".mp4") ? 2 : 1;
    const id = `refmod_${job.number}`, bytes = Buffer.from(`latent of ${source.id} ${t}`);
    fs.mkdirSync(path.join(project.path, "refmods", id), { recursive: true });
    fs.writeFileSync(path.join(project.path, "refmods", id, `${id}.safetensors`), bytes);
    writeJson(path.join(project.path, "refmods", id, "entry.json"), { id, name: p.recipe.name, installState: "installed", artifactSha256: sha(bytes), tokenCount: 1024 * t, latent: { t, h: 64, w: 64 }, recipe: { ...p.recipe, mode: "encode" } });
    return { status: "completed", result: { refModId: id } };
  }
  // What this worker hands its engine; each fault loses one thing on the way there.
  let used = (p.refModIds ?? []).filter((r) => r.strength !== 0), natives = p.referenceAssetIds ?? [], applied = p.loras ?? [];
  if (fault === "drops-refmod" || (fault === "drops-refmod-beside-natives" && natives.length) || (fault === "drops-refmod-beside-lora" && applied.length)) used = [];
  if (fault === "drops-natives" && used.length) natives = [];
  if (fault === "drops-lora" || (fault === "drops-lora-beside-refmod" && used.length)) applied = [];
  if (fault === "drops-copies") used = used.map((r) => ({ ...r, options: undefined }));
  const composition = used.length ? { ...p.refModComposition } : {};
  if (fault === "drops-retention") delete composition.retention;
  if (fault === "drops-step-curve") delete composition.stepCurve;
  const bits = (value) => new Uint32Array(new Float32Array([value]).buffer)[0];
  const slots = natives.map((_, index) => ({ source: "image", index }));
  for (const [index, r] of used.entries()) {
    const { latent } = readJson(path.join(project.path, "refmods", r.id, "entry.json")), frames = fault === "drops-frames" ? 1 : latent.t;
    for (let copy = 0; copy < (r.options?.copies ?? 1); copy += 1) for (let frame = 0; frame < frames; frame += 1) slots.push({ source: "refmod", index, copy, frame, latent: [latent.h, latent.w], strength_bits: bits(r.strength * (composition.retention ?? 1)) });
  }
  const fact = { slots, augmentation_seeds: [], step_mix_bits: (composition.stepCurve ? STEP_MIXES : Array(6).fill(1)).map(bits) };
  // Candle's shape, and its missing report when a LoRA is loaded.
  const execution = applied.length || fault === "no-report" ? { state: "unavailable", reason: { code: "candle_execution_observation_incomplete" } }
    : { state: "resolved", identity: { quality_policy: { value: { operations: slots.length ? { h3_image_reference_slots: [{ value: fact, repetitions: 1 }] } : {} } } } };
  const key = sha([p.prompt, p.seed, applied, slots, fact.step_mix_bits, used.map((r) => r.id), natives, fault === "replay-differs" && restarted]);
  const video = job.type === "video_generate", asset = `asset_${job.number}`, rel = path.join("assets", `${asset}.${video ? "mp4" : "png"}`), file = path.join(project.path, rel);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  // The test hands a ready clip for the one video case: this process runs no encoder.
  if (video) fs.copyFileSync(env.FAKE_VIDEO, file); else fs.writeFileSync(file, picture(key, `${job.id} ${file}`));
  const { prompt, seed, model, mode, loras, refModIds, refModComposition, width, height, count, referenceAssetIds = [] } = p;
  writeJson(file.replace(/\.\w+$/, ".sceneworks.json"), { id: asset, type: video ? "video" : "image", recipe: { mode, model, prompt, seed, loras, negativePrompt: "", normalizedSettings: { width, height, count, referenceAssetIds, refModIds, refModComposition }, rawAdapterSettings: p.advanced ?? {} } });
  // The worker's own lines: one for a plan it estimated, one for the limit it set.
  const tokens = used.length * 1024;
  console.log(JSON.stringify({ level: "INFO", fields: { message: "unrelated" } }));
  console.log(JSON.stringify({ message: "memory selection uses an estimate-backed candidate", strategy: "staged", basis: "derived", raw_peak_bytes: 50e9 + tokens * 1e5, widened_peak_bytes: 60e9 + tokens * 1e5 }));
  return { status: "completed", result: { assetIds: [asset] }, execution, output: { id: asset, file: { path: rel } }, metrics: { peakMemoryBytes: 52e9 + tokens * 2e5, totalMs: 1200, loadMs: 400, sampleMs: 700, decodeMs: 100 } };
}

function api() {
  if (!fs.existsSync(dbFile)) writeJson(dbFile, { licensed: false, project: null, assets: [], loras: [], jobs: 0 });
  const db = readJson(dbFile), save = () => writeJson(dbFile, db);
  const refuse = (status, detail) => Object.assign(new Error(detail), { status });
  const jobs = () => fs.readdirSync(jobsDir).filter((n) => n.endsWith(".json")).map((n) => readJson(path.join(jobsDir, n)));
  const refModDir = (id) => path.join(db.project.path, "refmods", id);
  const entry = (id) => { const file = path.join(refModDir(id), "entry.json"); if (!fs.existsSync(file)) throw refuse(404, `RefMod ${id} not found`); return readJson(file); };
  const enqueue = async (type, payload) => {
    const job = { id: randomUUID(), number: (db.jobs += 1), type, payload, status: "queued", backend: "fake" };
    save(); writeJson(path.join(jobsDir, `${job.id}.json`), job);
    // Answer once the worker is done, as a fast machine would look; a hung job answers at once.
    for (let i = 0; i < 100 && !fault.endsWith(`:${job.number}`) && ["queued"].includes(readJson(path.join(jobsDir, `${job.id}.json`)).status); i += 1) await sleep(20);
    return job;
  };
  const slots = (body) => {
    if (body.model !== "minimax_h3_image") throw refuse(400, `${body.model} takes no RefMods`);
    const native = body.referenceAssetIds?.length ?? 0, perRefMod = [];
    let used = native;
    for (const ref of body.refModIds ?? []) {
      const e = entry(ref.id), need = ref.strength === 0 ? 0 : e.latent.t * (ref.options?.copies ?? 1);
      if (used + need > 16) throw refuse(400, `RefMod '${e.name}' (${ref.id}) needs ${need} of minimax_h3_image's 16 reference slots, but ${used} are already taken (${native} by reference images, ${used - native} by RefMods).`);
      used += need; perRefMod.push(need);
    }
    return { total: used, cap: 16, native, perRefMod, stepMixes: body.refModComposition?.stepCurve ? STEP_MIXES : null };
  };
  const pin = (body) => (body.refModIds ?? []).map((ref) => {
    const e = entry(ref.id), now = sha(fs.readFileSync(path.join(refModDir(ref.id), `${ref.id}.safetensors`)));
    if (now !== (ref.artifactSha256 ?? e.artifactSha256)) throw refuse(409, `RefMod '${e.name}' (${ref.id}) changed on disk since it was saved`);
    return { ...ref, artifactSha256: now, name: e.name };
  });

  const routes = [
    ["GET", /^\/health$/, () => ({ readiness: { status: "ready" } })],
    ["GET", /^\/model-library$/, () => ({ configuredLibraryPath: env.HF_HUB_CACHE, available: true, probeStatus: "ok" })],
    ["GET", /^\/workers$/, () => [...fs.readdirSync(workersDir).filter((n) => n.endsWith(".json")).map((n) => readJson(path.join(workersDir, n))), { id: "rust-utility-worker", status: "idle", capabilities: ["lora_import"] }]],
    ["POST", /^\/projects$/, () => { db.project = { id: "project_1", path: path.join(data, "projects", "one") }; fs.mkdirSync(db.project.path, { recursive: true }); return db.project; }],
    ["PUT", /^\/models\/minimax_h3_image\/license-acknowledgment$/, () => { db.licensed = true; return {}; }],
    ["POST", /^\/projects\/project_1\/assets$/, (_m, form) => { const file = form.get("file"), id = `upload_${db.assets.length + 1}`, rel = path.join("assets", `${id}${path.extname(file.name)}`); fs.mkdirSync(path.join(db.project.path, "assets"), { recursive: true }); db.assets.push({ id, file: { path: rel } }); return file.arrayBuffer().then((b) => { fs.writeFileSync(path.join(db.project.path, rel), Buffer.from(b)); return { id }; }); }],
    ["GET", /^\/projects\/project_1\/assets$/, () => db.assets.filter((a) => !a.trashed)],
    ["DELETE", /^\/projects\/project_1\/assets\/([^/]+)$/, ([, id]) => { db.assets.find((a) => a.id === id).trashed = true; return {}; }],
    ["DELETE", /^\/projects\/project_1\/assets\/([^/]+)\/purge$/, ([, id]) => { const a = db.assets.find((x) => x.id === id); if (!a.trashed) throw refuse(409, "move it to the trash first"); fs.rmSync(path.join(db.project.path, a.file.path)); db.assets = db.assets.filter((x) => x !== a); return {}; }],
    ["GET", /^\/loras$/, () => db.loras],
    ["POST", /^\/loras\/import$/, async (_m, form) => { const job = { id: randomUUID(), number: (db.jobs += 1), type: "lora_import", status: "completed", payload: { loraId: "user_lora" } }; db.loras.push({ id: "user_lora", family: form.get("family"), installState: "installed" }); db.unadvertised = true; writeJson(path.join(jobsDir, `${job.id}.json`), job); return job; }],
    ["POST", /^\/loras\/([^/]+)\/download$/, ([, id]) => { db.loras.find((l) => l.id === id).installState = "installed"; throw Object.assign(refuse(409, "installed"), { code: "lora_already_installed" }); }],
    ["POST", /^\/projects\/project_1\/ref-mods\/preview$/, () => ({ plan: {} })],
    ["POST", /^\/projects\/project_1\/ref-mods\/jobs$/, (_m, body) => enqueue("ref_mod_create", { ...body, model: "minimax_h3_image" })],
    ["GET", /^\/ref-mods\/([^/]+)$/, ([, id]) => entry(id)],
    ["POST", /^\/ref-mods\/import$/, (_m, body) => { const id = "refmod_imported", bytes = Buffer.from(body.sources[0].contentBase64, "base64"); fs.mkdirSync(refModDir(id), { recursive: true }); fs.writeFileSync(path.join(refModDir(id), `${id}.safetensors`), bytes); writeJson(path.join(refModDir(id), "entry.json"), { id, name: "sw7371 changed", installState: "installed", artifactSha256: sha(bytes), tokenCount: 4, latent: { t: 1, h: 4, w: 4 } }); return { imported: [{ id }] }; }],
    ["POST", /^\/video\/ref-mods\/compose$/, (_m, body) => { const imageSlots = slots(body); return { imageSlots, refModTokens: (imageSlots.total - imageSlots.native) * 1024 }; }],
    ["POST", /^\/image\/jobs$/, (_m, body) => {
      if (!db.licensed) throw refuse(403, "the model's licence is not acknowledged");
      if (fault === "refusal-queues" && body.model !== "minimax_h3_image") { const id = randomUUID(); writeJson(path.join(jobsDir, `${id}.json`), { id, number: (db.jobs += 1), type: "model_download", payload: {}, status: "completed" }); }
      if (body.refModIds?.length) slots(body);
      const refModIds = pin(body);
      if (body.referenceAssetIds?.some((id) => !db.assets.some((a) => a.id === id))) throw refuse(404, "a reference image is missing");
      // A slow first check of the model files: cut off once, done by the next request.
      if (fault === "slow-model-check" && !db.checked) { db.checked = true; throw Object.assign(refuse(409, "Model-file verification timed out. Check that the model library is reachable, then retry Generate."), { code: "model_artifact_incomplete" }); }
      if (body.loras?.length && db.unadvertised) { db.unadvertised = false; throw refuse(409, "no eligible worker advertises the complete LoRA set"); }
      return enqueue(body.mode === "edit_image" ? "image_edit" : "image_generate", { ...body, refModIds });
    }],
    ["POST", /^\/video\/jobs$/, (_m, body) => enqueue("video_generate", { ...body, refModIds: pin(body) })],
    ["GET", /^\/jobs$/, () => jobs()],
    ["GET", /^\/jobs\/([^/]+)$/, ([, id]) => { const job = readJson(path.join(jobsDir, `${id}.json`)); if (job.output && !db.assets.some((a) => a.id === job.output.id)) db.assets.push(job.output); return job; }],
    ["GET", /^\/jobs\/([^/]+)\/execution-receipt$/, ([, id]) => { const { execution } = readJson(path.join(jobsDir, `${id}.json`)); if (!execution) throw refuse(409, "This job has no complete execution receipt."); return { version: 1, jobId: id, execution, outputs: [{ outputIndex: 0, execution }] }; }],
    ["GET", /^\/jobs\/([^/]+)\/metrics$/, ([, id]) => readJson(path.join(jobsDir, `${id}.json`)).metrics ?? null],
  ];
  db.loras.length || db.loras.push({ id: "minimax_h3_ref2v_turbo_4step", family: "minimax-h3", installState: "missing" });
  http.createServer(async (request, response) => {
    const url = new URL(request.url, env.SCENEWORKS_API_URL), chunks = [];
    for await (const chunk of request) chunks.push(chunk);
    const send = (status, value) => { response.writeHead(status, { "content-type": "application/json" }); response.end(JSON.stringify(value)); };
    try {
      const bytes = Buffer.concat(chunks), type = request.headers["content-type"] ?? "";
      const body = type.startsWith("multipart/") ? await new Response(bytes, { headers: { "content-type": type } }).formData() : bytes.length ? JSON.parse(bytes) : null;
      const at = url.pathname.replace(/^\/api\/v1/, "");
      for (const [method, pattern, handle] of routes) {
        const match = method === request.method && at.match(pattern);
        if (match) { const value = await handle(match, body); save(); return send(request.method === "POST" ? 201 : 200, value); }
      }
      send(404, { detail: `no route ${request.method} ${at}` });
    } catch (error) { send(error.status ?? 500, { detail: error.message, ...(error.code ? { code: error.code } : {}) }); }
  }).listen(Number(env.SCENEWORKS_API_PORT), "127.0.0.1");
  process.on("SIGTERM", () => process.exit(0));
}

if (env.SCENEWORKS_WORKER_ONLY === "1") await worker(); else api();
