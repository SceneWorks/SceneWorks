// SW-7182 (feature SW-F371): pure-function and static-contract tests for PAG acceptance driver.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { deflateSync } from "node:zlib";
import { decodePng, readCatalog, readPatternEvidence, validateAcceptancePlatform } from "./tier2-ab.mjs";
import {
  ACCEPTANCE_THRESHOLDS,
  FAMILIES,
  PAG_ROUTES,
  buildSyntheticZImageLoraSafetensors,
  dispatchPagAcceptanceOptions,
  evaluateT2iAbVerdict,
  imageQualityStats,
  pagDefaultHubs,
  pagExitCode,
  PAG_ROUTE_MAP,
  planPagRoutes,
  readWorkflowShareFromPng,
  resolveMissingSnapshotFiles,
  resolvePagConfig,
  summarizePagReport,
  syntheticReferencePng,
} from "./pag-acceptance.mjs";

const SRC_SHA = "c".repeat(40);

test("PAG_ROUTES covers all six target families across T2I, Edit, 2-pass CFG-free, and LoRA", () => {
  const byFamily = new Map(FAMILIES.map((f) => [f, []]));
  for (const r of PAG_ROUTES) {
    assert.ok(byFamily.has(r.family), `unexpected family ${r.family}`);
    byFamily.get(r.family).push(r);
  }
  for (const [family, list] of byFamily.entries()) {
    assert.ok(list.some((r) => r.mode === "text_to_image"), `${family} missing T2I route`);
    assert.ok(list.some((r) => r.mode === "edit_image"), `${family} missing edit_image route`);
  }
  assert.ok(PAG_ROUTES.some((r) => r.syntheticLora), "missing AT7 LoRA+PAG route");
});

test("dispatchPagAcceptanceOptions validates inputs and defaults preflight_only=true", () => {
  const inputs = {
    profile: "tier2-ab",
    ref: SRC_SHA,
    backend: "candle",
    inference_sha: "",
    moss_options_json: JSON.stringify({ suite: "pag-acceptance" }),
  };
  const resolved = dispatchPagAcceptanceOptions(inputs, SRC_SHA);
  assert.deepEqual(resolved, {
    suite: "pag-acceptance",
    source_sha: SRC_SHA,
    backend: "cuda",
    routes: "",
    hubs: "",
    preflight_only: true,
    stage_missing: false,
    runner_target: "secondary",
    inference_sha: "",
  });
  assert.throws(() => dispatchPagAcceptanceOptions({
    ...inputs,
    moss_options_json: JSON.stringify({ suite: "pag-acceptance", preflight_only: true, stage_missing: true }),
  }, SRC_SHA), /stage_missing cannot be combined with preflight_only=true/);
  const staged = dispatchPagAcceptanceOptions({
    ...inputs,
    moss_options_json: JSON.stringify({ suite: "pag-acceptance", preflight_only: false, stage_missing: true }),
  }, SRC_SHA);
  assert.equal(staged.stage_missing, true);
  assert.ok(pagDefaultHubs("mlx", "/Users/runner").includes("/Users/runner/sceneworks-rw-weights/hub"));
  assert.ok(pagDefaultHubs("cuda", "C:\\Users\\Michael").includes("D:\\.cache\\huggingface\\hub"));
  const cfg = resolvePagConfig(
    {
      PAG_ACCEPTANCE_BACKEND: "mlx",
      PAG_ACCEPTANCE_SOURCE_SHA: SRC_SHA,
      PAG_ACCEPTANCE_SOURCE_DIR: "/w/src",
      PAG_ACCEPTANCE_WORK: "/t/work",
    },
    { platform: "darwin", home: "/Users/runner" },
  );
  assert.equal(cfg.routes.length, PAG_ROUTES.length);
  assert.ok(cfg.hubs.includes("/Users/runner/sceneworks-rw-weights/hub"));
});

test("MLX guidance follows the available provisioned role and stages pinned inputs on that runner", async () => {
  const workflow = await readFile(new URL("../.github/workflows/pag-acceptance.yml", import.meta.url), "utf8");
  const selector = workflow.match(/^    runs-on: .*fromJSON.*$/m)[0];
  const roles = Array.from(selector.matchAll(/fromJSON\('([^']+)'\)/g), (match) => JSON.parse(match[1]));
  assert.deepEqual(roles, [
    ["self-hosted", "macOS", "ARM64", "rw-starvector"],
    ["self-hosted", "macOS", "ARM64", "rw-mage"],
  ]);
  const actions = { GITHUB_ACTIONS: "true", RUNNER_NAME: "another-registered-listener" };
  validateAcceptancePlatform("mlx", actions, "darwin", "arm64");
  assert.throws(() => validateAcceptancePlatform("mlx", actions, "darwin", "x64"), /Apple-silicon/);
  assert.throws(() => validateAcceptancePlatform("mlx", actions, "linux", "arm64"), /Apple-silicon/);
  assert.throws(() => validateAcceptancePlatform("cuda", actions, "win32", "x64"), /real-weights CUDA listener/);

  const dispatched = (options) => dispatchPagAcceptanceOptions({
    profile: "tier2-ab", ref: SRC_SHA, backend: "mlx",
    moss_options_json: JSON.stringify({ suite: "nag-acceptance", ...options }),
  }, SRC_SHA);
  assert.equal(dispatched({}).stage_missing, false);
  assert.equal(dispatched({ preflight_only: false }).stage_missing, true);
  assert.equal(dispatched({ preflight_only: false, stage_missing: false }).stage_missing, false);
  assert.equal(pagDefaultHubs("mlx", "/Users/other", {})[0], "/Users/other/.cache/huggingface/hub");
  assert.equal(pagDefaultHubs("mlx", "/Users/other", { HF_HOME: "/cache/huggingface" })[0], "/cache/huggingface/hub");
  assert.equal(pagDefaultHubs("mlx", "/Users/other", { HF_HUB_CACHE: "/custom/hub", HF_HOME: "/cache" })[0], "/custom/hub");
});

test("syntheticReferencePng, readWorkflowShareFromPng, and synthetic LoRA safetensors are well-formed", () => {
  for (const variant of ["primary", "secondary"]) {
    const png = syntheticReferencePng(variant, 128);
    const decoded = decodePng(png);
    assert.equal(decoded.width, 128);
    assert.equal(decoded.height, 128);
    const stats = imageQualityStats(decoded.rgba);
    assert.ok(stats.channelStdDev >= ACCEPTANCE_THRESHOLDS.minChannelStdDev);
    assert.ok(stats.dynamicRange >= ACCEPTANCE_THRESHOLDS.minDynamicRange);
  }

  // Build PNG with compressed sceneworks:workflow iTXt chunk and parse back.
  const basePng = syntheticReferencePng("primary", 32);
  const payload = deflateSync(Buffer.from(JSON.stringify({ advanced: { pag: { scale: 1.5 }, pagExecutionReport: { scale: 1.5, layers: [14], activeSteps: 3, totalSteps: 4 } } }), "utf8"));
  const itxtData = Buffer.concat([Buffer.from("sceneworks:workflow\0", "latin1"), Buffer.from([1, 0, 0, 0]), payload]);
  const crc = (buf) => { let c = 0xffffffff; for (const b of buf) { c ^= b; for (let i = 0; i < 8; i++) c = (c >>> 1) ^ ((c & 1) ? 0xedb88320 : 0); } return (c ^ 0xffffffff) >>> 0; };
  const chunk = Buffer.alloc(itxtData.length + 12);
  chunk.writeUInt32BE(itxtData.length, 0);
  chunk.write("iTXt", 4, "ascii");
  itxtData.copy(chunk, 8);
  chunk.writeUInt32BE(crc(Buffer.concat([Buffer.from("iTXt", "ascii"), itxtData])), itxtData.length + 8);
  const withChunk = Buffer.concat([basePng.subarray(0, basePng.length - 12), chunk, basePng.subarray(basePng.length - 12)]);
  const parsed = readWorkflowShareFromPng(withChunk);
  assert.deepEqual(parsed.advanced.pagExecutionReport, { scale: 1.5, layers: [14], activeSteps: 3, totalSteps: 4 });

  const lora = buildSyntheticZImageLoraSafetensors(64, 4);
  const headerLen = Number(lora.readBigUInt64LE(0));
  const header = JSON.parse(lora.subarray(8, 8 + headerLen).toString("utf8"));
  assert.equal(header.__metadata__.networkType, "lora");
  assert.deepEqual(header["layers.15.attention.to_q.lora_A.weight"].shape, [4, 64]);
});

test("evaluateT2iAbVerdict and pagExitCode enforce AT1, AT2, AT6 and 6-family completeness", () => {
  const baseRgba = decodePng(syntheticReferencePng("primary", 64)).rgba;
  const pagRgba = decodePng(syntheticReferencePng("secondary", 64)).rgba;
  const statsA = imageQualityStats(baseRgba);
  const statsB = imageQualityStats(pagRgba);
  const rep = { scale: 1.5, layers: [14], activeSteps: 3, totalSteps: 4 };

  const ok = evaluateT2iAbVerdict({
    off1: { status: "completed", stats: statsA, pagReport: null, sharePagReport: null, buffer: baseRgba },
    zero: { status: "completed", stats: statsA, pagReport: null, sharePagReport: null, buffer: Buffer.from(baseRgba) },
    pagOn: { status: "completed", stats: statsB, pagReport: rep, sharePagReport: rep, buffer: pagRgba },
    expectedReport: { layers: [14], activeSteps: 3, totalSteps: 4 },
    pagScale: 1.5,
  });
  assert.equal(ok.verdict, "passed");

  const identicalPag = evaluateT2iAbVerdict({
    off1: { status: "completed", stats: statsA, pagReport: null, sharePagReport: null, buffer: baseRgba },
    zero: { status: "completed", stats: statsA, pagReport: null, sharePagReport: null, buffer: baseRgba },
    pagOn: { status: "completed", stats: statsA, pagReport: rep, sharePagReport: rep, buffer: baseRgba },
    expectedReport: { layers: [14], activeSteps: 3, totalSteps: 4 },
    pagScale: 1.5,
  });
  assert.equal(identicalPag.verdict, "error");

  const allSix = FAMILIES.map((f, i) => ({ id: `r${i}`, family: f, status: "ran", verdict: "passed" }));
  assert.equal(summarizePagReport(allSix).missingFamilies.length, 0);
  assert.equal(pagExitCode({ mode: "run", routes: allSix }), 0);
  assert.equal(pagExitCode({ mode: "run", routes: allSix.slice(0, 5) }), 1);
});

test("resolveMissingSnapshotFiles expands exact checked-in manifest and conditional files without dotfiles", async () => {
  const catalog = await readCatalog(process.cwd());
  const evidence = await readPatternEvidence(process.cwd());
  const subset = PAG_ROUTES.filter((r) => ["moss-edit-kv", "krea-turbo-edit", "flux1-dev-t2i", "qwen-edit-2511", "qwen-2-1-turbo-edit"].includes(r.id));
  const plannedRoutes = subset.map((r) => ({ id: r.id, status: "skipped" }));
  const files = resolveMissingSnapshotFiles({ routes: subset, plannedRoutes, catalog, evidence, platform: "win32", backend: "cuda" });
  assert.ok(files.some((f) => f.repo === "OpenMOSS-Team/MOSS-Image-SFT"));
  assert.ok(files.some((f) => f.repo === "chinoll/Moss-Image-Edit" && f.relpath === "adapter_model.safetensors"));
  assert.ok(files.some((f) => f.repo === "conradlocke/krea2-identity-edit" && f.relpath === "krea2_identity_edit_v1_2.safetensors"));
  // SW-7285: off-Mac the FLUX.1 [dev] q4 tier installs from its Candle-native GGML twin.
  assert.ok(files.some((f) => f.repo === "SceneWorks/flux1-dev-candle" && f.relpath.startsWith("q4/")));
  assert.ok(!files.some((f) => f.repo === "SceneWorks/flux1-dev-mlx"), "CUDA staging must not fetch the MLX q4 tier");
  assert.ok(files.some((f) => f.repo === "SceneWorks/qwen-image-2-1-turbo-candle" && f.relpath.startsWith("q4/")));
  assert.ok(!files.some((f) => f.repo === "SceneWorks/qwen-image-2-1-turbo-mlx"), "CUDA staging must not fetch the MLX q4 tier");
  assert.ok(!files.some((f) => f.repo === "SceneWorks/qwen-image-edit-2511-mlx"), "CUDA staging must skip MLX-only qwen_image_edit_2511");
  assert.ok(files.every((f) => !f.relpath.split("/").some((seg) => seg.startsWith("."))));

  assert.deepEqual(PAG_ROUTE_MAP["krea-turbo-edit"].body.loras, [{ id: "krea2_identity_edit", weight: 1.0 }]);
  assert.deepEqual(PAG_ROUTE_MAP["z-image-edit"].expectedReport, { layers: [15], activeSteps: 2, totalSteps: 2 });
  assert.deepEqual(PAG_ROUTE_MAP["flux2-klein-kv-edit"].expectedReport, { layers: [20], activeSteps: 3, totalSteps: 4 });

  const cudaEditPlan = await planPagRoutes({
    routes: [PAG_ROUTE_MAP["qwen-edit-2511"], PAG_ROUTE_MAP["qwen-2-1-turbo-edit"]],
    hubs: ["/nonexistent/hub"],
    catalog,
    platform: "win32",
    backend: "cuda",
    evidence,
  });
  assert.match(cudaEditPlan[0].skipReason, /not routed on cuda/);
});
