#!/usr/bin/env node
import assert from "node:assert/strict";
import { spawn, execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readlinkSync, writeFileSync } from "node:fs";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";
import { DatabaseSync } from "node:sqlite";
import { setTimeout as delay } from "node:timers/promises";
import { assertNoGpuHost, fixture } from "./check-installed-cpu-startup.mjs";

const elementKey = "element-6066-11e4-a52e-4f735466cecf";
const analysisDialog = ".image-ai-analysis-modal";
const advancedPreview = ".preview-modal";
const interpretations = { strong: "Strong evidence", low: "Low evidence", inconclusive: "Inconclusive" };
const terminal = new Set(["completed", "failed", "canceled", "interrupted"]);

async function waitFor(description, check, timeout = 30_000) {
  const end = performance.now() + timeout;
  while (performance.now() < end) {
    const result = await check();
    if (result) return result;
    await delay(250);
  }
  throw new Error(`Timed out waiting for ${description}`);
}

function verifyNetworkBoundary(pidfile) {
  const pids = pidfile && JSON.parse(readFileSync(pidfile, "utf8"));
  if (pids) {
    assert.ok(Number.isSafeInteger(pids.api) && pids.api > 0 && !pids.candle_worker && !pids.mlx_worker,
      "expected one portable API sidecar");
  }
  const auditPath = process.env.SW_IMAGE_ANALYSIS_FIREWALL_EVIDENCE;
  if (auditPath) {
    assert.equal(process.platform, "win32");
    const { programs, app, webView } = JSON.parse(readFileSync(auditPath, "utf8"));
    if (pidfile) {
      const processes = JSON.parse(execFileSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command",
        "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,ExecutablePath | ConvertTo-Json -Compress",
      ], { encoding: "utf8", timeout: 15_000 }));
      const apiProcess = processes.find(({ ProcessId }) => ProcessId === pids.api);
      assert.ok(apiProcess?.ExecutablePath, "the desktop-owned API process is missing");
      const parent = processes.find(({ ProcessId }) => ProcessId === apiProcess.ParentProcessId);
      assert.equal(parent?.ExecutablePath?.toLowerCase(), app.toLowerCase());
      assert.equal(basename(apiProcess.ExecutablePath).toLowerCase(), "sceneworks-api.exe");
      const descendants = new Set([parent.ProcessId]);
      for (const pid of descendants) {
        for (const process of processes) {
          if (process.ParentProcessId === pid) descendants.add(process.ProcessId);
        }
      }
      const browser = processes.filter(({ ProcessId, ExecutablePath }) => descendants.has(ProcessId) &&
        ExecutablePath && basename(ExecutablePath).toLowerCase() === "msedgewebview2.exe");
      assert.ok(browser.length > 0, "no actual WebView2 child of the installed app was observed");
      assert.ok(browser.every(({ ExecutablePath }) => ExecutablePath.toLowerCase() === webView.toLowerCase()));
      assert.ok(programs.some((path) => path.toLowerCase() === apiProcess.ExecutablePath.toLowerCase()),
        "the live installed API was not covered by the egress policy");
    }
    return "Windows active per-program non-loopback egress deny";
  }
  let names;
  if (process.platform === "linux") {
    if (pids) assert.equal(basename(readlinkSync(`/proc/${pids.api}/exe`)), "sceneworks-api");
    names = readFileSync("/proc/net/dev", "utf8").split("\n").slice(2).flatMap((line) => {
      const [name, stats] = line.split(":");
      return stats && name.trim() !== "lo" ? [name.trim()] : [];
    });
  } else {
    const script = "@([Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces() | " +
      "Where-Object { $_.OperationalStatus -eq 'Up' -and $_.NetworkInterfaceType -ne 'Loopback' } | " +
      "ForEach-Object Name) -join ','";
    if (pids) {
      const exe = execFileSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command",
        `(Get-CimInstance Win32_Process -Filter "ProcessId = ${pids.api}").ExecutablePath`,
      ], { encoding: "utf8", timeout: 15_000 }).trim();
      assert.equal(basename(exe).toLowerCase(), "sceneworks-api.exe");
    }
    names = execFileSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", script], {
      encoding: "utf8", timeout: 10_000,
    }).trim().split(",").filter(Boolean);
  }
  assert.deepEqual(names, [], "run the installed acceptance test on a loopback-only host or network namespace");
  return "strict loopback-only interface";
}

async function fetchLocal(url, options) {
  const parsed = new URL(url);
  assert.equal(parsed.hostname, "127.0.0.1");
  assert.equal(parsed.protocol, "http:");
  return fetch(parsed, { redirect: "error", signal: AbortSignal.timeout(15_000), ...options });
}

async function webdriver(base, route, data, method = data === undefined ? "GET" : "POST") {
  const response = await fetchLocal(base + route, {
    method,
    ...(route === "/session" ? { signal: AbortSignal.timeout(120_000) } : {}),
    ...(data === undefined ? {} : { headers: { "content-type": "application/json" }, body: JSON.stringify(data) }),
  });
  const { value } = await response.json();
  if (!response.ok) throw new Error(`WebDriver ${route}: ${value.error}: ${value.message}`);
  return value;
}

function windowSession(driver, sessionId) {
  const command = (route, data, method) => webdriver(driver, `/session/${sessionId}${route}`, data, method);
  const execute = (script, ...args) => command("/execute/sync", { script, args });
  const button = (where, name) => execute(
    "return [...document.querySelectorAll(arguments[0])].find(el => " +
    "el.getClientRects().length && (el.textContent.trim() === arguments[1] || el.getAttribute('aria-label') === arguments[1])) ?? null",
    `${where} button`, name,
  );
  async function click(element) {
    const id = element?.[elementKey];
    assert.ok(id, "no WebDriver element");
    await command(`/element/${id}/click`, {});
  }
  return {
    command, execute, button, click,
    clickButton: async (where, name) => click(await waitFor(name, () => button(where, name))),
    find: (selector) => execute("return document.querySelector(arguments[0])", selector),
    upload: async (selector, file) => {
      const element = await waitFor("editor file picker", () => execute("return document.querySelector(arguments[0])", selector));
      await command(`/element/${element[elementKey]}/value`, { text: file, value: [...file] });
    },
  };
}

const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");

function fixturePath(root, relativePath) {
  const file = resolve(root, relativePath);
  const rel = relative(root, file);
  assert.ok(rel && !isAbsolute(rel) && rel !== ".." && !rel.startsWith(`..${sep}`), "fixture path escaped its root");
  return file;
}

function inputFile(root, spec) {
  assert.match(spec.sha256, /^[a-f\d]{64}$/);
  const file = fixturePath(root, spec.path);
  const bytes = readFileSync(file);
  assert.equal(digest(bytes), spec.sha256, `fixture digest changed for ${basename(file)}`);
  return { ...spec, file, bytes };
}

async function json(api, route, options) {
  const response = await fetchLocal(api + route, options);
  assert.ok(response.ok, `${route} returned HTTP ${response.status}`);
  return response.json();
}

async function seedProject(api, original, upscaled) {
  const projects = await json(api, "/api/v1/projects");
  assert.ok(projects.length <= 1, "acceptance profile must have a fresh project catalog");
  const project = projects[0] ?? await json(api, "/api/v1/projects", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ name: "Installed image analysis" }),
  });
  const route = `/api/v1/projects/${project.id}/assets`;
  assert.deepEqual(await json(api, route), [], "acceptance project must be empty");
  async function add(source, type, provenance) {
    const body = new FormData();
    body.append("file", new Blob([source.bytes], { type }), basename(source.file));
    if (provenance) body.append("provenance", JSON.stringify(provenance));
    return json(api, route, { method: "POST", body });
  }
  const originalAsset = await add(original, "image/jpeg");
  const upscaledAsset = await add(upscaled, "image/png", {
    isUpscaled: true, upscaledFromAssetId: originalAsset.id,
  });
  assert.equal(upscaledAsset.extra.upscaledFromAssetId, originalAsset.id);
  return { projectId: project.id, originalAsset, upscaledAsset };
}

export function pngEvidence(bytes) {
  assert.equal(bytes.subarray(0, 8).toString("hex"), "89504e470d0a1a0a");
  assert.equal(bytes.subarray(12, 16).toString(), "IHDR");
  return { width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20), sha256: digest(bytes) };
}

export function jpegFixtureRaster(bytes) {
  assert.equal(bytes.readUInt16BE(0), 0xffd8, "expected a JPEG fixture");
  let dimensions, orientation;
  for (let offset = 2; offset + 4 <= bytes.length;) {
    assert.equal(bytes[offset++], 0xff, "invalid JPEG marker");
    while (bytes[offset] === 0xff) offset++;
    const kind = bytes[offset++];
    if (kind === 0xda || kind === 0xd9) break;
    if (kind === 0x01 || (kind >= 0xd0 && kind <= 0xd7)) continue;
    const size = bytes.readUInt16BE(offset);
    assert.ok(size >= 2 && offset + size <= bytes.length, "truncated JPEG marker");
    const segment = bytes.subarray(offset + 2, offset + size);
    offset += size;
    if ([0xc0, 0xc1, 0xc2].includes(kind)) dimensions = [segment.readUInt16BE(3), segment.readUInt16BE(1)];
    if (kind !== 0xe1 || segment.subarray(0, 6).toString() !== "Exif\0\0") continue;
    const tiff = segment.subarray(6);
    const order = tiff.subarray(0, 2).toString();
    assert.ok(order === "II" || order === "MM", "invalid EXIF byte order");
    const u16 = (at) => order === "II" ? tiff.readUInt16LE(at) : tiff.readUInt16BE(at);
    const u32 = (at) => order === "II" ? tiff.readUInt32LE(at) : tiff.readUInt32BE(at);
    assert.equal(u16(2), 42);
    const directory = u32(4);
    const count = u16(directory);
    for (let i = 0; i < count; i++) {
      const entry = directory + 2 + 12 * i;
      if (u16(entry) === 0x112 && u16(entry + 2) === 3 && u32(entry + 4) === 1) orientation = u16(entry + 8);
    }
  }
  assert.ok(dimensions?.every((axis) => axis > 0), "could not read the encoded JPEG raster");
  return { dimensions, orientation };
}

function diagnosticSize(width, height) {
  const scale = Math.min(1, 1024 / Math.max(width, height));
  return [width, height].map((axis) => Math.max(1, Math.round(axis * scale)));
}

async function diagnosticEvidence(api, project, job, win, source) {
  const result = JSON.parse(job.result_json);
  assert.ok(Number.isFinite(result.score) && result.score >= 0 && result.score <= 100);
  assert.ok(interpretations[result.interpretation], "unknown interpretation");
  assert.equal(result.interpretation, source.interpretation, "fixture reference interpretation changed");
  const summary = await waitFor("analysis summary", () => win.execute(
    "return document.querySelector('.image-ai-analysis-summary')?.innerText",
  ));
  assert.match(summary, /AI evidence score/);
  assert.ok(summary.includes(interpretations[result.interpretation]));
  assert.ok(summary.includes(`Detector ${result.detectorVersion}`));
  assert.ok(await win.execute(
    "const score = Number(arguments[0]).toLocaleString(undefined, { maximumFractionDigits: 1 });" +
    "return document.querySelector('.image-ai-analysis-summary p strong')?.textContent.includes(score)",
    result.score,
  ), "the visible evidence score differs from the worker result");
  const diagnostics = {};
  const labels = { base: "Analyzed image", residual: "High-pass residual", spectrum: "FFT spectrum", ela: "Error Level Analysis" };
  for (const [kind, label] of Object.entries(labels)) {
    const path = `/api/v1/projects/${project}/ai-analysis/jobs/${job.id}/diagnostics/${kind}`;
    const control = await win.button(analysisDialog, label);
    if (kind === "ela" && !source.jpeg) {
      assert.equal(control, null, "non-JPEG unexpectedly exposes ELA");
      assert.ok(!result.diagnostics.ela);
      continue;
    }
    assert.equal(result.diagnostics[kind], path);
    await win.click(control);
    await waitFor(`visible ${label}`, () => win.execute(
      "const ctl = [...document.querySelectorAll(arguments[0] + ' button')].find(b => b.textContent.trim() === arguments[1]);" +
      "const img = document.querySelector(arguments[0] + ' .image-ai-diagnostic-stage img:last-child');" +
      "return ctl?.getAttribute('aria-pressed') === 'true' && img?.complete && img.naturalWidth > 0",
      analysisDialog, label,
    ));
    const response = await fetchLocal(api + path);
    assert.equal(response.status, 200);
    assert.match(response.headers.get("content-type"), /^image\/png\b/);
    diagnostics[kind] = pngEvidence(Buffer.from(await response.arrayBuffer()));
  }
  assert.equal(result.diagnostics.region ?? null, null, "unqualified regional analysis appeared");
  assert.equal(await win.button(analysisDialog, "Regional evidence"), null);
  assert.deepEqual([diagnostics.base.width, diagnostics.base.height], source.diagnosticSize,
    "base diagnostic dimensions differ from stored raster dimensions");
  return { score: result.score, interpretation: result.interpretation, detectorVersion: result.detectorVersion, diagnostics };
}

async function stageDetector(api, profile, data, models) {
  await json(api, "/api/v1/models/image_ai_detector_pair/download", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ requestedGpu: "cpu" }),
  });
  const jobs = await waitFor("both approved model download receipts", async () => {
    const all = await json(api, "/api/v1/jobs");
    return models.every(({ repo }) => all.some(({ type, payload, status }) =>
      type === "model_download" && payload.repo === repo && terminal.has(status),
    )) ? all : null;
  }, 600_000);
  return models.map((model) => {
    const job = jobs.find(({ type, payload }) => type === "model_download" && payload.repo === model.repo);
    assert.equal(job.status, "completed", `model staging failed for ${model.repo}`);
    const receipt = join(data, "models", model.repo.replace("/", "__"), ".sceneworks-download-complete.json");
    assert.equal(JSON.parse(readFileSync(receipt, "utf8")).repo, model.repo);
    const { sha256, file } = inputFile(profile, model);
    return { repo: model.repo, downloadJobId: job.id, sha256, file, receipt };
  });
}

async function run(executable, evidence, manifestFile, mode) {
  const failure = mode === "--missing-detector";
  const staging = mode === "--stage-detector";
  assert.ok(["linux", "win32"].includes(process.platform), "use Tauri native WebDriver on Linux or Windows");
  const networkBoundary = staging ? null : verifyNetworkBoundary();
  assertNoGpuHost();
  const spec = JSON.parse(readFileSync(manifestFile));
  const original = { ...inputFile(dirname(manifestFile), spec.original), jpeg: true };
  const upscaled = inputFile(dirname(manifestFile), spec.upscaled);
  assert.notEqual(original.sha256, upscaled.sha256);
  const jpeg = jpegFixtureRaster(original.bytes);
  assert.equal(jpeg.orientation, 6, "JPEG must carry EXIF orientation 6");
  assert.notEqual(jpeg.dimensions[0], jpeg.dimensions[1], "JPEG raster must be non-square");
  assert.ok(Math.max(...jpeg.dimensions) > 4096, "JPEG must force the Editor to build a canvas proxy");
  assert.deepEqual(original.diagnosticSize, diagnosticSize(...jpeg.dimensions));
  const png = pngEvidence(upscaled.bytes);
  assert.deepEqual(upscaled.diagnosticSize, diagnosticSize(png.width, png.height));
  const profile = join(evidence, "profile");
  const modelDigests = failure || staging ? [] : spec.models.map((model) => {
    const { sha256, file } = inputFile(profile, model);
    return { sha256, file };
  });
  if (failure) {
    assert.ok(spec.models.every(({ path }) => !existsSync(fixturePath(profile, path))),
      "the missing-detector profile already contains model files");
  }
  if (!failure && !staging) {
    assert.ok(modelDigests.length > 0 && spec.detectorVersion, "provide approved installed detector weights and revision");
    assert.ok([original, upscaled].some((source) => source.interpretation === "inconclusive"),
      "one fixture must come with a qualified inconclusive reference");
  }
  const { env, pidfile } = fixture(evidence, { reuseSettings: !failure && !staging });
  const driver = "http://127.0.0.1:4444";
  const child = spawn(process.env.TAURI_DRIVER || "tauri-driver", process.env.TAURI_NATIVE_DRIVER
    ? ["--native-driver", process.env.TAURI_NATIVE_DRIVER] : [], { env, stdio: "inherit" });
  let driverError;
  child.once("error", (error) => { driverError = error; });
  let win, db;
  const runs = [];
  try {
    await waitFor("tauri-driver", async () => {
      if (driverError) throw driverError;
      assert.equal(child.exitCode, null, "tauri-driver exited before session started");
      return webdriver(driver, "/status").then((value) => value.ready).catch(() => false);
    });
    const { sessionId } = await webdriver(driver, "/session", {
      capabilities: { alwaysMatch: { "tauri:options": { application: executable } } },
    });
    assert.ok(sessionId, "tauri-driver did not open the installed app");
    win = windowSession(driver, sessionId);
    const api = await waitFor("installed WebView startup", async () => {
      const url = await win.command("/url");
      if (!/^http:\/\/127\.0\.0\.1:\d+\/$/.test(url)) return;
      if (!await win.execute("return performance.getEntriesByName('sceneworks.access-resolved').length === 1 && !document.querySelector('#root > .app-boot-fallback')")) return;
      return new URL(url).origin;
    }, 120_000);
    if (!staging) verifyNetworkBoundary(pidfile);
    const health = await json(api, "/api/v1/health");
    assert.equal(health.readiness.status, "ready");
    if (staging) {
      const models = await stageDetector(api, profile, health.directories.data, spec.models);
      writeFileSync(join(evidence, "model-stage.json"), JSON.stringify({ models }, null, 2) + "\n");
      return;
    }
    const workers = await waitFor("registered CPU image analysis", async () => {
      const all = await json(api, "/api/v1/workers");
      assert.ok(all.every((worker) => worker.gpuId === "cpu"), "a GPU worker registered");
      return all.some(({ capabilities }) => capabilities.includes("image_ai_analysis")) ? all : null;
    });
    const { projectId, upscaledAsset } = await seedProject(api, original, upscaled);
    db = new DatabaseSync(health.directories.jobsDb, { readOnly: true });
    const jobs = db.prepare("select id, status, requested_gpu, assigned_gpu, worker_id, result_json, " +
      "json_extract(payload_json, '$.analysisOriginalSha256') as digest from jobs " +
      "where type = 'image_ai_analysis' and project_id = ?");
    async function analyze(label, container, source) {
      const before = new Set(jobs.all(projectId).map(({ id }) => id));
      await win.clickButton(container, "Analyze for AI");
      const job = await waitFor(`${label} terminal analysis`, () => {
        const next = jobs.all(projectId).filter(({ id }) => !before.has(id));
        assert.ok(next.length <= 1, "one visible action must enqueue one new job");
        return terminal.has(next[0]?.status) ? next[0] : null;
      }, 300_000);
      assert.equal(job.digest, source.sha256, `${label} did not stage the exact fixture bytes`);
      assert.equal(job.requested_gpu, "cpu");
      const identity = workers.find(({ id }) => id === job.worker_id);
      assert.equal(job.assigned_gpu, "cpu");
      assert.ok(identity?.capabilities.includes("cpu") && identity.capabilities.includes("image_ai_analysis"),
        "the analysis was not assigned to a registered image analysis utility worker");
      if (failure) {
        assert.equal(job.status, "failed");
        await waitFor("visible analysis error without score", () => win.execute(
          "const d = document.querySelector(arguments[0]); return d?.querySelector('[role=alert]')?.innerText.includes('Analysis failed') && !d.querySelector('.image-ai-analysis-summary')",
          analysisDialog,
        ));
        runs.push({ label, jobId: job.id, originalSha256: job.digest, workerId: identity.id, status: job.status });
        return;
      }
      assert.equal(job.status, "completed");
      const result = await diagnosticEvidence(api, projectId, job, win, source);
      assert.equal(result.detectorVersion, spec.detectorVersion);
      runs.push({ label, jobId: job.id, originalSha256: job.digest, workerId: identity.id, status: job.status, ...result });
      await win.clickButton(analysisDialog, "Close");
      await waitFor("closed analysis dialog", async () => !await win.find(analysisDialog));
      return result;
    }

    await win.command("/refresh", {});
    const tile = `.library-layout button.asset-tile[data-asset-id="${upscaledAsset.id}"]`;
    async function openAdvancedPreview() {
      await win.click(await waitFor("installed Library image tile", () => win.find(tile)));
      await win.click(await waitFor("fullscreen Library preview button", () => win.find(".library-layout .preview-button")));
      await win.clickButton(advancedPreview, "Original");
    }
    await openAdvancedPreview();
    const previewOriginal = await analyze("Library preview original JPEG", advancedPreview, original);
    if (!failure) {
      await win.clickButton(advancedPreview, "Close");
      const switcher = '[aria-label="Interface mode"]';
      const simple = await win.button(switcher, "Simple") ?? await win.button("body", "Switch to Simple UI");
      await win.click(simple);
      await win.clickButton("body", "Assets");
      const simpleTile = await waitFor("Simple Library upscaled tile", () => win.execute(
        "return [...document.querySelectorAll('button.su-asset')].find(el => el.title === arguments[0]) ?? null",
        upscaledAsset.displayName,
      ));
      await win.click(simpleTile);
      await win.clickButton(".su-preview", "Upscaled");
      await analyze("Simple Library preview upscaled PNG", ".su-preview", upscaled);
      await win.clickButton(".su-preview", "Close preview");
      const advanced = await win.button(switcher, "Advanced") ?? await win.button("body", "Switch to Advanced UI");
      await win.click(advanced);
      await openAdvancedPreview();
      await win.clickButton(advancedPreview, "Edit");
      const editorAsset = await analyze("Image Editor catalog original JPEG", ".ie-topbar", original);
      await win.clickButton(".ie-topbar", "Open");
      await win.upload('.dataset-add-modal input[type="file"]', original.file);
      await waitFor("raw JPEG opened in the Image Editor", () => win.execute(
        "return !document.querySelector('.dataset-add-modal') && " +
        "[...document.querySelectorAll('.ie-hint')].some(el => el.textContent.includes('Large source scaled from')) && " +
        "![...document.querySelectorAll('.ie-topbar button')].some(b => b.textContent.trim() === 'Source')",
      ));
      const editorFile = await analyze("Image Editor direct original JPEG", ".ie-topbar", original);
      assert.deepEqual(editorAsset.diagnostics, previewOriginal.diagnostics);
      assert.deepEqual(editorFile.diagnostics, previewOriginal.diagnostics);
      assert.equal(editorFile.score, previewOriginal.score);
    }
    verifyNetworkBoundary(pidfile);
    writeFileSync(join(evidence, "image-analysis.json"), JSON.stringify({
      platform: process.platform, installedExecutable: executable, networkBoundary, webViewMountObserved: true,
      modelDigests, runs, scope: failure ? "missing local detector" : "qualified offline CPU analysis",
    }, null, 2) + "\n");
  } catch (error) {
    const screenshot = await win?.command("/screenshot").catch(() => null);
    if (screenshot) writeFileSync(join(evidence, "webview-failure.png"), Buffer.from(screenshot, "base64"));
    throw error;
  } finally {
    db?.close();
    await win?.command("", undefined, "DELETE").catch(() => undefined);
    child.kill();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [app, evidence, manifest, mode] = process.argv.slice(2);
  if (!app || !evidence || !manifest || !["--qualified", "--missing-detector", "--stage-detector"].includes(mode)) {
    throw new Error("Usage: check-installed-image-analysis.mjs INSTALLED_APP EVIDENCE_DIR FIXTURE_JSON --qualified|--missing-detector|--stage-detector");
  }
  await run(resolve(app), resolve(evidence), resolve(manifest), mode);
}
