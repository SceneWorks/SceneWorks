#!/usr/bin/env node
// SW-7033 (feature SW-F348): dispatch-only Tier 2 base/head A/B over the PRODUCTION path.
//
// For each selected route (backend + model + mode + one fixed request and seed) this driver starts
// the release API and a separate worker built from each checkout, POSTs the SAME request JSON,
// lets the worker claim, load and render it, reads the saved asset back through the product file
// route, and compares base#1 / head / base#2 on the same runner against the same model hub. It is
// reached only from the `tier2-ab` profile of memory-catalog-campaign.yml (workflow_dispatch); no
// push, PR or merge trigger can reach it, and ordinary CI runs only its pure-function tests.
//
// Stop rule (REQUIREMENTS DEC-7): head == base#1 -> `equal`, stop. Otherwise base#2 runs once:
// base#1 != base#2 -> `nondeterministic_on_runner` (numeric difference recorded once, no more
// runs); base#1 == base#2 -> `head_differs` (non-zero exit, payload diff printed). Time and memory
// are observations and never fail the job. A route whose weights are absent from every hub root is
// `skipped` with its reason. Explicit Wan A14B witnesses require an equal verdict for every chosen route. An opt-in
// --stage-wan pass may populate their selected cache before the read-only comparison. Each fresh
// API data directory still needs the public Hugging Face metadata for its pinned source ledger.
// The opt-in Krea suite stages its allowlisted pinned assets first (--stage-krea).
//
// Modes: --preflight-only (inputs, both checkouts, pins, tools, hub presence; no build, no model)
//        --stage-wan      (opt-in pinned public Wan download before the comparison)
//        --build-only     (release API/worker for base then head into one shared scratch target)
//        --run            (the comparison; requires --build-only output from the same work dir)
// Configuration is environment-only so the same invocation works from bash, cmd and PowerShell:
//   TIER2_AB_BACKEND mlx|cuda, TIER2_AB_BASE_SHA/HEAD_SHA (40 hex), TIER2_AB_BASE_DIR/HEAD_DIR,
//   TIER2_AB_WORK (absolute, managed dev-host for Windows Krea and RUNNER_TEMP for other jobs),
//   TIER2_AB_ROUTES (empty = defaults,
//   or a JSON array / comma list of route ids), TIER2_AB_HUBS (empty = backend defaults, or a JSON
//   array / ';'-separated list of hub roots), TIER2_AB_INFERENCE_SHA (optional cross-check).
import assert from "node:assert/strict";
import { execFile as execFileCallback, spawn, spawnSync } from "node:child_process";
import { chmod, copyFile, cp, lstat, mkdir, mkdtemp, open, readFile, readdir, realpath, rm, stat, statfs, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { inflateSync } from "node:zlib";
import { createHash } from "node:crypto";
import { scailRoutes, scailBinding, scailMedia, uploadScailMedia, verifyScailOutput, scailFitEvents, SAM3, scailSource, verifySam3, verifyScailClaim, scailMembers, scailFitEvidence, scailRefusalCapBytes, scailRefusalBudget, scailPackagedRefusalCapBytes, scailPackageDigests, verifyScailRefusal, meetsMacosMinimum, MACOS_MINIMUM_PRODUCT_VERSION } from "./lib/tier2-scail.mjs";
import { cargoBuildEnv, cargoTargetDir } from "./lib/cargo-target-dir.mjs";
import { fileSha256, sha256 } from "./lib/file-sha256.mjs";
import { captureKreaCompanionLedger, replayKreaCompanionLedger } from "./krea-tier2-ledger.mjs";
import { assertTerminalPhysicalContainment } from "./lib/starvector-terminal-pin-paths.mjs";
import { stripJsoncComments } from "./lib/jsonc.mjs";
import { lockedInferenceRevision } from "./select-windows-cargo-cache.mjs";
import { assertPins, buildChildEnv, syntheticPng } from "./qwen-image-2-1-app-lifecycle.mjs";
import { bindOwnedEnv, boundApiUrl, ownedApiController, redactSensitiveText, utilityWorkerId } from "./flux3-image-klein-app-lifecycle.mjs";
import {
  KREA_SUITE, KREA_BASE_APP, KREA_BASE_ENGINE, KREA_HF_ORIGIN, assertKreaPins, kreaRoutes, kreaAssetInventory,
  assertKreaCatalogRows, assertStagedKreaAssets, priceKreaAssets, stageKreaAssets, importKreaRawAdapter, importLinkedKrea,
  assertKreaEnhancementRefused, openKreaEvents, assertKreaEvents, assertKreaOutput, kreaRawOutputDiagnostics, kreaPerformance,
} from "./krea-tier2-proof.mjs";
import {
  SAMPLER_SOURCE_FILE, KREA_PERF_ORDER, bindKreaSamplerOverlay, kreaOwnedCudaAttachment,
  kreaSamplerReceipt, kreaPerformanceObservation, compareKreaPerformance,
} from "./krea-tier2-performance.mjs";
import { KREA_ALLOCATION_POOL_BYTES, KREA_ALLOCATION_MINUTES, KREA_WIDE_IM2COL_PIN, kreaAllocationReceipt, kreaWorkerLogEvents } from "./krea-tier2-allocation.mjs";
import { startKreaWindowsWorkerMemory } from "./lib/krea-windows-worker-memory.mjs";
import { bindMetallib } from "./ci/memory-catalog/bind-metallib.mjs";
import {
  KREA_LINKED_SOURCE_REPAIR_CHECKOUT, KREA_LINKED_SOURCE_REPAIR_REVISION,
  appleRawBaselineCargoEnv, appleRawProjectorReceipt, bindKreaAppleRawProjector, bindKreaLinkedSourceBuild,
  withKreaAppleRawProjector, withKreaLinkedSourceBuild,
} from "./krea-tier2-linked-source.mjs";

import { HIRES_COPY_BASE, HIRES_COPY_HEAD, HIRES_COPY_ENGINE, HIRES_COPY_GPU, HIRES_COPY_SOURCE_FILE, assertHiresCopyPins, bindHiresCopyOverlay, hiresCopyReceipt } from "./krea-hires-copy-proof.mjs";

const execFile = promisify(execFileCallback);
const fact = (value, message) => assert.ok(value, message);
const GIB = 1024 ** 3;
const SCAIL_CUDA_CAP = 84 * GIB;
const SCAIL_CUDA_RESERVE = 6 * GIB;
export const SHA = /^[0-9a-f]{40}$/;
export const BACKENDS = Object.freeze(["mlx", "cuda"]);
export const RUN_LABELS = Object.freeze(["base#1", "head", "base#2"]);
export const VERDICTS = Object.freeze(["equal", "nondeterministic_on_runner", "head_differs", "error", "skipped"]);
// The existing proof lanes default to physical GPU1. GPU0 is an explicit SW-F334 target.
export const CUDA_PHYSICAL_GPU = "1";
const FEATURE_GPU0_UUID = "GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0";
function physicalGpu(index, backend, routes) {
  if (index === undefined || index === "1") return CUDA_PHYSICAL_GPU;
  fact(index === "0" && backend === "cuda" && routes.length > 0 && routes.every((r) => r.scailCandidate || ["cuda-wan22-a14b-t2v-uni_pc", "cuda-wan22-a14b-i2v-uni_pc"].includes(r.id)),
    "physical GPU0 requires explicit CUDA SCAIL or Wan A14B routes");
  return index;
}
export const CUDA_RUNNERS = Object.freeze(["cuda-windows", "cuda-windows-2"]);

const PROMPT_IMAGE = "A red glass apple beside a blue ceramic cup, studio photograph";
// Request bodies are fixed per route; `projectId` (and the uploaded reference id) are the only
// per-run values. Each body is a request a shipped acceptance driver already sends at both SHAs:
// flux1-owner-worker-proof (FLUX.1), flux3 app lifecycle (Klein, smaller size), load-progress
// (MOSS-Image, Chatterbox), sdxl admitted replay (SDXL q4); the LTX-2.5 body uses the shortest
// declared duration/fps of the unchanged catalog entry and the worker's default distilled variant.
// `tier` is the tier a request names explicitly (and therefore the only one the worker can run).
// An untiered request instead carries `tierCandidates`: the worker's own preference order for an
// unselected tier, so presence succeeds when the tier the product would actually select is complete.
const IMAGE_ROUTE = (id, backend, model, tier, group, body, tierCandidates = null) => ({ id, backend, model, kind: "image", mode: "text_to_image", tier, tierCandidates, group, endpoint: "/api/v1/image/jobs", claimMinutes: 5, timeoutMinutes: 20, body });
// Explicit SW-F334 witnesses. Each mode selects its own dual-expert provider and snapshot.
function wanA14bRoute(backend, mode, sampler) {
  const referenceImage = mode === "i2v";
  const operation = referenceImage ? "image_to_video" : "text_to_video";
  const model = `wan_2_2_${mode}_14b`;
  return {
    id: `${backend}-wan22-a14b-${mode}-${sampler}`, backend, model, mode: operation,
    kind: "video", wanA14b: true, referenceImage, tier: "q4", group: null,
    // The 13-frame engine request has four latent frames. The MLX VAE emits 4F frames
    // without trimming; Candle's causal VAE emits 1 + 4(F - 1). The worker encodes all of them.
    engineFrames: 13, savedFrames: backend === "mlx" ? 16 : 13,
    endpoint: "/api/v1/video/jobs", claimMinutes: 10, timeoutMinutes: 30,
    body: {
      model, mode: operation, prompt: "A turquoise disc rolls slowly across a pale yellow table.",
      negativePrompt: "", seed: 33401, width: 832, height: 480, duration: 1, fps: 16, loras: [],
      advanced: { mlxQuantize: 4, steps: 6, guidanceScale: 3.5, sampler, lightning: false },
    },
  };
}
export const ROUTES = Object.freeze(Object.fromEntries([
  ...scailRoutes,
  ...["t2v", "i2v"].flatMap((mode) => [
    wanA14bRoute("mlx", mode, "uni_pc"), wanA14bRoute("mlx", mode, "heun"),
    wanA14bRoute("cuda", mode, "uni_pc"),
  ]),
  // Untiered: crates/sceneworks-worker/src/image_jobs/tier_resolver.rs `preferred_tier` (line 241,
  // q8 unless a `minQualityTier` floor above q8; flux_dev declares none) and `standard_tier_subdir`
  // (line 417, documented at 397-404: q8 -> bf16 -> q4 over complete installed tiers). Head's admission freezes the same
  // tier from the host's install probe (PR #3379).
  IMAGE_ROUTE("mlx-flux1-dev-t2i", "mlx", "flux_dev", null, "mlx-flux-t2i", { mode: "text_to_image", model: "flux_dev", prompt: PROMPT_IMAGE, negativePrompt: "", seed: 33111, width: 768, height: 768, count: 1, advanced: { steps: 4, sampler: "euler", guidanceScale: 3.5 }, loras: [] }, ["q8", "bf16", "q4"]),
  IMAGE_ROUTE("mlx-flux3-klein-t2i", "mlx", "flux3_klein", "bf16", "mlx-flux-t2i", { mode: "text_to_image", model: "flux3_klein", prompt: "A small teal ceramic teapot on a pale yellow table, soft daylight, studio photograph", negativePrompt: "", seed: 26234, width: 512, height: 512, count: 1, advanced: { steps: 4, sampler: "euler", guidanceScale: 0 }, loras: [] }),
  IMAGE_ROUTE("mlx-moss-image-t2i", "mlx", "moss_image_sft", null, null, { mode: "text_to_image", model: "moss_image_sft", prompt: "A red ceramic cup on a white table", width: 256, height: 256, count: 1, seed: 26325, advanced: { steps: 2, guidanceScale: 1.0, mossImage: { acceleration: "off", max_sequence_length: 64 } } }),
  { id: "mlx-ltx25-distilled-t2v", backend: "mlx", model: "ltx_2_5", kind: "video", mode: "text_to_video", tier: "q4", group: null, endpoint: "/api/v1/video/jobs", claimMinutes: 10, timeoutMinutes: 45, body: { mode: "text_to_video", model: "ltx_2_5", prompt: "A paper boat drifting across a calm pond, gentle morning light", negativePrompt: "", duration: 4, fps: 24, width: 768, height: 512, seed: 25001, loras: [], advanced: { transformerVariant: "distilled" } } },
  { id: "mlx-chatterbox-tts", backend: "mlx", model: "chatterbox_tts", kind: "audio", mode: "text_to_speech", tier: null, group: null, endpoint: "/api/v1/audio/jobs", claimMinutes: 5, timeoutMinutes: 15, referenceAudio: true, body: { model: "chatterbox_tts", prompt: "The red cup is on the table.", seed: 27980 } },
  IMAGE_ROUTE("cuda-sdxl-q4-t2i", "cuda", "sdxl", "q4", null, { model: "sdxl", mode: "text_to_image", prompt: "a photorealistic red apple on a wooden table, studio lighting", width: 1024, height: 1024, count: 1, seed: 16402, loras: [], advanced: { mlxQuantize: 4 } }),
  IMAGE_ROUTE("cuda-moss-image-t2i", "cuda", "moss_image_sft", null, null, { mode: "text_to_image", model: "moss_image_sft", prompt: "A red ceramic cup on a white table", width: 256, height: 256, count: 1, seed: 26325, advanced: { steps: 2, guidanceScale: 1.0, mossImage: { acceleration: "off", max_sequence_length: 64 } } }),
  // CUDA video group (first present wins). LTX-2.3 maps to the Candle `ltx_2_3_distilled` provider,
  // which registers its component footprint, so the worker's LTX admission can pass; Wan2.2 TI2V-5B
  // maps to `wan2_2_ti2v_5b` (no LTX admission). Both have measured Candle memory anchors
  // (config/memory-anchors.json: sc-20772 LTX-2.3 q4, sc-19223 Wan2.2 TI2V-5B q4), so their weights
  // have been on the Windows box. Short clips: LTX-2.3 768x512, 4 s at 24 fps (97 frames), 8 steps;
  // Wan2.2 TI2V-5B 832x480, 4 s at 16 fps (65 frames), 8 steps. GPU memory is the same nvidia-smi
  // physical-GPU1 peak above the pre-request baseline as every CUDA route.
  { id: "cuda-ltx23-distilled-t2v", backend: "cuda", model: "ltx_2_3", kind: "video", mode: "text_to_video", tier: "q4", group: "cuda-video", endpoint: "/api/v1/video/jobs", claimMinutes: 10, timeoutMinutes: 45, body: { mode: "text_to_video", model: "ltx_2_3", prompt: "A paper boat drifting across a calm pond, gentle morning light", negativePrompt: "", duration: 4, fps: 24, width: 768, height: 512, seed: 25001, loras: [], advanced: { steps: 8 } } },
  // Untiered Wan on Candle: video_jobs/candle.rs `candle_wan_tier_subdir` (line 426; its order at
  // line 440, and the tier repo pick at line 194): q8, then q4.
  // (LTX-2.3/2.5 on both lanes resolve an untiered request to exactly q4: candle.rs:304
  // `candle_ltx_tier_key` "Unselected => q4"; MLX ltx.rs:375 `ltx_bundle_tier_order` q4-first and
  // LTX-2.5 takes its first tier only, so their routes keep `tier: "q4"`.)
  { id: "cuda-wan22-ti2v-5b-t2v", backend: "cuda", model: "wan_2_2", kind: "video", mode: "text_to_video", tier: null, tierCandidates: ["q8", "q4"], group: "cuda-video", endpoint: "/api/v1/video/jobs", claimMinutes: 10, timeoutMinutes: 45, body: { mode: "text_to_video", model: "wan_2_2", prompt: "A paper boat drifting across a calm pond, gentle morning light", negativePrompt: "", duration: 4, fps: 16, width: 832, height: 480, seed: 25001, loras: [], advanced: { steps: 8 } } },
  // Not a default: at inference pin 4a36a7f8 the Candle `ltx_2_5_distilled` provider registers no
  // component footprint (candle-gen-ltx lib.rs REGISTRATION_25), so the worker refuses every
  // LTX-2.5 request at admission (video_jobs/candle.rs ltx_resident_weight_bytes) on base and head
  // alike. Kept selectable for the run after that engine fix.
  { id: "cuda-ltx25-distilled-t2v", backend: "cuda", model: "ltx_2_5", kind: "video", mode: "text_to_video", tier: "q4", group: null, endpoint: "/api/v1/video/jobs", claimMinutes: 10, timeoutMinutes: 45, body: { mode: "text_to_video", model: "ltx_2_5", prompt: "A paper boat drifting across a calm pond, gentle morning light", negativePrompt: "", duration: 4, fps: 24, width: 768, height: 512, seed: 25001, loras: [], advanced: { transformerVariant: "distilled" } } },
].map((route) => [route.id, Object.freeze(route)])));
export const DEFAULT_ROUTE_IDS = Object.freeze({
  mlx: Object.freeze(["mlx-flux1-dev-t2i", "mlx-flux3-klein-t2i", "mlx-moss-image-t2i", "mlx-ltx25-distilled-t2v", "mlx-chatterbox-tts"]),
  cuda: Object.freeze(["cuda-sdxl-q4-t2i", "cuda-moss-image-t2i", "cuda-ltx23-distilled-t2v", "cuda-wan22-ti2v-5b-t2v"]),
});
export function validateAcceptancePlatform(backend, env, platform = process.platform, arch = process.arch) {
  if (backend === "mlx") {
    fact(platform === "darwin" && arch === "arm64", "the mlx backend needs a native Apple-silicon Mac");
    return;
  }
  fact(backend === "cuda" && platform === "win32", "the cuda backend needs the Windows CUDA runner");
  if (env.GITHUB_ACTIONS === "true") {
    fact(CUDA_RUNNERS.includes(env.RUNNER_NAME), `cuda needs a real-weights CUDA listener (${CUDA_RUNNERS.join(", ")})`);
  }
}

// The first hub is the staging destination. Other roots can satisfy a route from an existing snapshot.
export function defaultHubs(backend, env = process.env) {
  if (backend === "cuda") return ["E:\\huggingface\\hub"]; // dev-host: allow-path models mount, E2
  const modelsHub = "/Volumes/Models/huggingface/hub"; // dev-host: allow-path models mount, E2
  const preferred = env.HF_HUB_CACHE || env.HUGGINGFACE_HUB_CACHE || (env.HF_HOME && path.posix.join(env.HF_HOME, "hub")) || modelsHub;
  return [...new Set([preferred, modelsHub])];
}

const pathsFor = (platform) => (platform === "win32" ? path.win32 : path.posix);
// Drive-qualified on Windows (a root-relative "\x" is not accepted), rooted on POSIX.
export const absoluteFor = (platform, value) => typeof value === "string" && !/[\r\n]/.test(value) && (platform === "win32" ? /^[A-Za-z]:[\\/]/.test(value) : value.startsWith("/"));
function listInput(value, separator) {
  const text = (value ?? "").trim();
  if (!text || text === "default") return null;
  if (text.startsWith("[")) {
    const parsed = JSON.parse(text);
    fact(Array.isArray(parsed) && parsed.every((item) => typeof item === "string" && item.trim()), "list input must be a JSON array of non-empty strings");
    return parsed.map((item) => item.trim());
  }
  return text.split(separator).map((item) => item.trim()).filter(Boolean);
}
export function selectRoutes(backend, value) {
  fact(BACKENDS.includes(backend), `backend must be one of ${BACKENDS.join("|")}`);
  const ids = listInput(value, /[,\s]+/) ?? [...DEFAULT_ROUTE_IDS[backend]];
  fact(ids.length > 0 && new Set(ids).size === ids.length, "route list must be non-empty and unique");
  for (const id of ids) {
    fact(Object.hasOwn(ROUTES, id), `unknown route ${id}; known: ${Object.keys(ROUTES).join(", ")}`);
    fact(ROUTES[id].backend === backend, `route ${id} belongs to the ${ROUTES[id].backend} backend, not ${backend}`);
  }
  const selected = ids.map((id) => ROUTES[id]);
  for (const [i, route] of selected.entries()) if (route.refuse && selected.length > 1) {
    fact(selected.slice(0, i).some((r) => r.scailCandidate && r.references === 6 && !r.refuse),
      "a capped SCAIL refusal requires a preceding accepted six-character witness");
  }
  return selected;
}
export function cudaLeaseMinFreeMiB(selection) {
  return selectRoutes("cuda", selection).some((route) => route.scailCandidate)
    ? (SCAIL_CUDA_CAP + SCAIL_CUDA_RESERVE) / 1024 ** 2 : 75776;
}

export function resolveConfig(env, { platform = process.platform } = {}) {
  const paths = pathsFor(platform);
  const backend = env.TIER2_AB_BACKEND;
  fact(BACKENDS.includes(backend), `TIER2_AB_BACKEND must be one of ${BACKENDS.join("|")}`);
  const baseSha = env.TIER2_AB_BASE_SHA ?? "", headSha = env.TIER2_AB_HEAD_SHA ?? "";
  fact(SHA.test(baseSha) && SHA.test(headSha), "TIER2_AB_BASE_SHA and TIER2_AB_HEAD_SHA must be exact 40-hex lowercase commit SHAs; branch names are refused");
  fact(baseSha !== headSha, "base and head SHAs must differ");
  const inferenceSha = (env.TIER2_AB_INFERENCE_SHA ?? "").trim();
  fact(inferenceSha === "" || SHA.test(inferenceSha), "TIER2_AB_INFERENCE_SHA must be empty or 40-hex");
  const absolute = (key) => { const value = env[key] ?? ""; fact(absoluteFor(platform, value), `${key} must be an absolute path`); return paths.resolve(value); };
  const baseDir = absolute("TIER2_AB_BASE_DIR"), headDir = absolute("TIER2_AB_HEAD_DIR"), work = absolute("TIER2_AB_WORK");
  fact(baseDir !== headDir, "base and head checkouts must be separate directories");
  const suite = env.TIER2_AB_SUITE || "tier2-ab";
  fact(["tier2-ab", KREA_SUITE].includes(suite), "unknown Tier 2 suite");
  const krea = suite === KREA_SUITE;
  const windowsKrea = krea && backend === "cuda";
  let managedJobRoot, kreaCacheHub;
  for (const dir of [baseDir, headDir]) {
    const rel = paths.relative(dir, work);
    fact(rel.startsWith("..") || paths.isAbsolute(rel), "work directory must be outside both checkouts");
  }
  if (env.GITHUB_ACTIONS === "true") {
    if (windowsKrea) {
      const devHost = absolute("DEV_HOST_ROOT");
      managedJobRoot = absolute("DEV_HOST_JOB_ROOT");
      // dev-host before 0.2.0 puts job folders in <root>/t; 0.2.0 and later in <root>/hosts/<host>/t.
      const parent = paths.dirname(managedJobRoot), own = paths.dirname(parent);
      const layout = paths.basename(parent) === "t" && (paths.relative(devHost, own) === "" || paths.relative(paths.join(devHost, "hosts"), paths.dirname(own)) === "");
      fact(/^D:[\\/]/i.test(devHost) && layout && /^[a-f0-9]{8}$/.test(paths.basename(managedJobRoot)), "Windows Krea requires a registered D: dev-host job root");
      fact(paths.relative(managedJobRoot, work) === "tier2-ab", "Windows Krea work must be the tier2-ab child of DEV_HOST_JOB_ROOT");
    } else {
      fact(env.RUNNER_TEMP && paths.isAbsolute(env.RUNNER_TEMP), "RUNNER_TEMP required in Actions");
      const rel = paths.relative(paths.resolve(env.RUNNER_TEMP), work);
      fact(rel && !rel.startsWith("..") && !paths.isAbsolute(rel), "TIER2_AB_WORK must be under RUNNER_TEMP in Actions");
    }
  }
  if (windowsKrea) {
    const canonical = defaultHubs(backend)[0];
    kreaCacheHub = managedJobRoot || env.HF_HUB_CACHE ? absolute("HF_HUB_CACHE") : canonical;
    fact(paths.relative(canonical, kreaCacheHub) === "", "Windows Krea requires the canonical E: Hugging Face hub");
  }
  const perf = env.TIER2_AB_KREA_PERFORMANCE === "true";
  const allocation = env.TIER2_AB_KREA_ALLOCATION === "true";
  const hiresCopy = env.TIER2_AB_KREA_HIRES_COPY === "true";
  fact(!hiresCopy || (krea && backend === "cuda" && perf && !allocation), "Hires copy diagnostic requires only the CUDA Krea performance suite");
  fact(!perf || krea, "Krea performance requires the explicit Krea suite");
  fact(!allocation || (krea && backend === "cuda" && !perf), "Krea allocation requires the Candle suite and is separate from performance");
  if (allocation) assert.equal(inferenceSha, KREA_WIDE_IM2COL_PIN, "wide Krea allocation requires the reviewed CUDA im2col fix");
  const repairDir = krea && !allocation && !hiresCopy ? paths.join(paths.dirname(baseDir), KREA_LINKED_SOURCE_REPAIR_CHECKOUT) : null;
  const routes = krea ? kreaRoutes(backend, { allocation }).filter((route) => !hiresCopy || route.proof === "hires") : selectRoutes(backend, env.TIER2_AB_ROUTES);
  const nativeProgress = krea && !allocation;
  if (krea) {
    if (hiresCopy) assertHiresCopyPins(baseSha, headSha, inferenceSha);
    else assertKreaPins(baseSha, KREA_BASE_ENGINE, headSha, inferenceSha);
    fact(!env.TIER2_AB_ROUTES && !env.TIER2_AB_HUBS, "Krea uses its fixed routes and attempt-owned staging hub");
  }
  const hubs = listInput(env.TIER2_AB_HUBS, /[;\r\n]+/) ?? defaultHubs(backend, env);
  fact(hubs.length > 0 && hubs.every((hub) => absoluteFor(platform, hub)), "every hub root must be an absolute path");
  // Optional operator knob: one claim bound (minutes) for every route, e.g. to fail fast.
  const claimText = (env.TIER2_AB_CLAIM_MINUTES ?? "").trim();
  const claimMinutesOverride = claimText === "" ? null : Number(claimText);
  fact(claimMinutesOverride === null || (Number.isFinite(claimMinutesOverride) && claimMinutesOverride > 0 && claimMinutesOverride <= 60), "TIER2_AB_CLAIM_MINUTES must be a number in (0, 60]");
  return { suite, krea, perf, allocation, hiresCopy, nativeProgress, backend, physicalGpu: physicalGpu(env.TIER2_AB_PHYSICAL_GPU, backend, routes), baseSha, headSha, inferenceSha, baseDir, headDir, repairDir, work, routes, managedJobRoot, kreaCacheHub,
    hubs: krea ? [paths.join(work, "scratch", "krea-hf", "hub")] : hubs.map((hub) => paths.resolve(hub)), claimMinutesOverride };
}

// Pure selector for the registered dispatcher (memory-catalog-campaign.yml, profile tier2-ab).
// It cannot build, start or load anything. moss_options_json carries the profile's options
// because the dispatcher is at GitHub's 25-input ceiling (same convention as load-progress).
export const MEMORY_ADAPTER_EQUIVALENCE_SUITE = "memory-adapter-equivalence";
export const MEMORY_ADAPTER_EQUIVALENCE_ROUTE_IDS = Object.freeze(["z_image_turbo:q4"]);
export const DISPATCH_OPTION_KEYS = Object.freeze(["base_sha", "head_sha", "routes", "hubs", "preflight_only", "cuda_physical_index"]);
export function dispatchOptions(inputs, dispatchedSha) {
  assert.equal(inputs.profile, "tier2-ab");
  fact(SHA.test(dispatchedSha ?? "") && inputs.ref === dispatchedSha, "ref must equal the exact dispatched source SHA (the driver's own commit)");
  fact(["mlx", "candle"].includes(inputs.backend), "backend must be mlx or candle");
  let options;
  try { options = JSON.parse(inputs.moss_options_json || "{}"); } catch { throw new Error("moss_options_json must be a JSON object"); }
  fact(options && typeof options === "object" && !Array.isArray(options), "tier2-ab options must be a JSON object");
  if (options.suite === KREA_SUITE) {
    fact(Object.keys(options).every((key) => ["suite", "head_sha", "preflight_only", "performance", "allocation", "hires_copy"].includes(key)), "Krea selector accepts suite, head_sha, preflight_only, performance, allocation, and hires_copy");
    fact(options.preflight_only === undefined || typeof options.preflight_only === "boolean", "preflight_only must be boolean");
    fact(options.performance === undefined || typeof options.performance === "boolean", "performance must be boolean");
    fact(options.allocation === undefined || typeof options.allocation === "boolean", "allocation must be boolean");
    fact(!options.allocation || (inputs.backend === "candle" && !options.performance), "Krea allocation requires Candle and is separate from performance");
    if (options.allocation) assert.equal(inputs.inference_sha, KREA_WIDE_IM2COL_PIN, "wide Krea allocation requires the reviewed CUDA im2col fix");
    const preflight = options.preflight_only ?? true;
    fact(!inputs.qwen_persistent_weights && (inputs.download_missing === true) === !preflight, "Krea execution requires download_missing; metadata preflight leaves it off");
    fact(options.hires_copy === undefined || typeof options.hires_copy === "boolean", "hires_copy must be boolean");
    if (options.hires_copy) {
      fact(inputs.backend === "candle" && options.performance === true && !options.allocation, "Hires copy diagnostic requires only the CUDA Krea performance suite");
      assertHiresCopyPins(HIRES_COPY_BASE, options.head_sha, inputs.inference_sha);
      return { suite: KREA_SUITE, cuda_physical_index: CUDA_PHYSICAL_GPU, base_sha: HIRES_COPY_BASE, head_sha: HIRES_COPY_HEAD, backend: "cuda", routes: "", hubs: "", preflight_only: preflight, inference_sha: HIRES_COPY_ENGINE, krea_performance: true, krea_allocation: false, krea_hires_copy: true };
    }
    assertKreaPins(KREA_BASE_APP, KREA_BASE_ENGINE, options.head_sha, inputs.inference_sha);
    return { suite: KREA_SUITE, cuda_physical_index: CUDA_PHYSICAL_GPU, base_sha: KREA_BASE_APP, head_sha: options.head_sha, backend: inputs.backend === "mlx" ? "mlx" : "cuda", routes: "", hubs: "", preflight_only: preflight, inference_sha: inputs.inference_sha, krea_performance: options.performance ?? false, krea_allocation: options.allocation ?? false };
  }
  if (options.suite === MEMORY_ADAPTER_EQUIVALENCE_SUITE) {
    fact(inputs.qwen_persistent_weights !== true, "memory-adapter-equivalence does not use qwen_persistent_weights");
    const allowed = ["suite", "base_sha", "head_sha", "routes", "hubs", "preflight_only"];
    const unknown = Object.keys(options).filter((key) => !allowed.includes(key));
    fact(unknown.length === 0, `unknown memory-adapter-equivalence option(s): ${unknown.join(", ")}`);
    fact(SHA.test(options.base_sha ?? "") && SHA.test(options.head_sha ?? "") && options.base_sha !== options.head_sha, "base_sha and head_sha must be distinct exact 40-hex SHAs");
    fact(options.preflight_only === undefined || typeof options.preflight_only === "boolean", "preflight_only must be boolean");
    fact(!inputs.inference_sha || SHA.test(inputs.inference_sha), "inference_sha must be empty or exact 40-hex");
    const backend = inputs.backend === "mlx" ? "mlx" : "cuda";
    for (const key of ["routes", "hubs"]) fact(options[key] === undefined || (Array.isArray(options[key]) && options[key].every((item) => typeof item === "string" && item.trim())), `${key} must be an array of strings`);
    const routes = options.routes ? options.routes.map((item) => item.trim()) : [];
    if (options.routes) {
      fact(routes.length === 1 && MEMORY_ADAPTER_EQUIVALENCE_ROUTE_IDS.includes(routes[0]), `memory-adapter-equivalence routes must select one supported proof route (${MEMORY_ADAPTER_EQUIVALENCE_ROUTE_IDS.join(", ")})`);
    }
    if (inputs.download_missing) {
      fact(options.preflight_only === false, "metadata-only preflight cannot stage weights");
    }
    if (options.hubs) fact(options.hubs.length > 0 && options.hubs.every((hub) => absoluteFor(backend === "mlx" ? "darwin" : "win32", hub)), "hubs must be absolute paths for the selected backend's OS");
    return { suite: MEMORY_ADAPTER_EQUIVALENCE_SUITE, cuda_physical_index: CUDA_PHYSICAL_GPU, base_sha: options.base_sha, head_sha: options.head_sha, backend, routes: options.routes ? JSON.stringify(routes) : "", hubs: options.hubs ? JSON.stringify(options.hubs) : "", preflight_only: options.preflight_only ?? true, inference_sha: inputs.inference_sha || "" };
  }
  fact(inputs.qwen_persistent_weights !== true, "tier2-ab does not use qwen_persistent_weights");
  const unknown = Object.keys(options).filter((key) => !DISPATCH_OPTION_KEYS.includes(key));
  fact(unknown.length === 0, `unknown tier2-ab option(s): ${unknown.join(", ")}`);
  fact(SHA.test(options.base_sha ?? "") && SHA.test(options.head_sha ?? "") && options.base_sha !== options.head_sha, "base_sha and head_sha must be distinct exact 40-hex SHAs");
  fact(options.preflight_only === undefined || typeof options.preflight_only === "boolean", "preflight_only must be boolean");
  fact(!inputs.inference_sha || SHA.test(inputs.inference_sha), "inference_sha must be empty or exact 40-hex");
  const backend = inputs.backend === "mlx" ? "mlx" : "cuda";
  for (const key of ["routes", "hubs"]) fact(options[key] === undefined || (Array.isArray(options[key]) && options[key].every((item) => typeof item === "string" && item.trim())), `${key} must be an array of strings`);
  const routes = selectRoutes(backend, options.routes ? JSON.stringify(options.routes) : "").map((route) => route.id);
  if (inputs.download_missing) {
    fact(options.routes && routes.every((id) => ROUTES[id].wanA14b || ROUTES[id].scailCandidate), "download_missing requires explicit Wan A14B or SCAIL-2 routes");
    fact(options.preflight_only === false, "metadata-only preflight cannot stage weights");
  }
  if (options.hubs) fact(options.hubs.length > 0 && options.hubs.every((hub) => absoluteFor(backend === "mlx" ? "darwin" : "win32", hub)), "hubs must be absolute paths for the selected backend's OS");
  return { cuda_physical_index: physicalGpu(options.cuda_physical_index, backend, routes.map((id) => ROUTES[id])), base_sha: options.base_sha, head_sha: options.head_sha, backend, routes: options.routes ? JSON.stringify(routes) : "", hubs: options.hubs ? JSON.stringify(options.hubs) : "", preflight_only: options.preflight_only ?? true, inference_sha: inputs.inference_sha || "" };
}

// ---- trusted-ref rule ----------------------------------------------------------------------------
// base_sha and head_sha are built and run on a self-hosted runner, so each must be reachable from a
// branch of THIS repository that only its writers can update: main, release/* or feature/*. Only
// main carries a ruleset (FEATURE_DEVELOPMENT.md, "Current repository state"); release/* and
// feature/* have none but can only be written by repository writers, who can already dispatch.
// The rule's effect is to refuse commits reachable only from fork pull-request refs or not from
// any branch at all. Checked by the selector job against a treeless full-history clone.
export const TRUSTED_REF_PATTERNS = Object.freeze(["refs/remotes/origin/main", "refs/remotes/origin/release/", "refs/remotes/origin/feature/"]);
export function trustedRefFor(sha, { cwd, patterns = TRUSTED_REF_PATTERNS, run = (args) => spawnGit(cwd, args) } = {}) {
  fact(SHA.test(sha ?? ""), "trusted-ref check needs an exact 40-hex SHA");
  if (run(["cat-file", "-e", `${sha}^{commit}`]).status !== 0) return null;
  const refs = run(["for-each-ref", "--format=%(refname)", "refs/remotes/origin/"]).stdout.split(/\r?\n/).filter(Boolean)
    .filter((ref) => patterns.some((pattern) => (pattern.endsWith("/") ? ref.startsWith(pattern) && ref.length > pattern.length : ref === pattern)))
    .sort((a, b) => Number(b.endsWith("/main")) - Number(a.endsWith("/main")));
  return refs.find((ref) => run(["merge-base", "--is-ancestor", sha, ref]).status === 0) ?? null;
}
export function assertTrustedShas(shas, options) {
  const result = {};
  for (const [label, sha] of Object.entries(shas)) {
    const ref = trustedRefFor(sha, options);
    fact(ref, `${label} ${sha} is not reachable from origin/main, origin/release/* or origin/feature/* of this repository; refusing to build or run it`);
    result[label] = { sha, trustedBy: ref.replace("refs/remotes/", "") };
  }
  return result;
}
function spawnGit(cwd, args) { return spawnSync("git", args, { cwd, encoding: "utf8", maxBuffer: 64 * 1024 * 1024 }); }

// ---- catalog rows and hub presence (metadata only: stat/readdir, no hashing, no model reads) ----
const PLATFORM_NAMES = { darwin: "macos", win32: "windows", linux: "linux" };
export function routeDownloadRows(model, { platform, tier }) {
  fact(Array.isArray(model?.downloads) && model.downloads.length > 0, `catalog entry ${model?.id} has no downloads`);
  const name = PLATFORM_NAMES[platform];
  const rows = model.downloads.filter((row) => row.provider === "huggingface" && !row.localDerivation && (!row.platforms || row.platforms.includes(name)));
  const variantRows = rows.filter((row) => row.variant);
  const wanted = tier ?? variantRows.find((row) => row.default)?.variant ?? null;
  if (variantRows.length) fact(variantRows.some((row) => row.variant === wanted), `${model.id} has no ${wanted} download on ${name}`);
  const selected = rows.filter((row) => !row.variant || row.variant === wanted);
  const strip = ({ repo, revision, variant = null, files = [], componentId = null, coRequisite = false, required = null }) => ({ repo, revision, variant, files, componentId, coRequisite, required });
  return { tier: wanted, required: selected.filter((row) => row.required !== "soft").map(strip), optional: selected.filter((row) => row.required === "soft").map(strip) };
}
export function snapshotDir(hub, repo, revision, paths = path) {
  fact(/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(repo) && SHA.test(revision), "pinned repo/revision required");
  return paths.join(hub, `models--${repo.replace("/", "--")}`, "snapshots", revision);
}
// Presence is a PLANNING check, not verification: it decides which hub (and tier) a route will use
// and skips a route whose weights are visibly absent. Head's admission and the worker verify the
// exact files; a set that passes planning but is still incomplete fails that run with the reason
// the product serves.
//
// A wildcard selector is expanded against config/download-pattern-evidence.json, the checked-in,
// CI-guarded file listing of pinned catalog revisions, using the product's glob semantics
// (artifact_selection.rs pattern_matches: `*` also crosses `/`). Every listed file must resolve:
// a weight file must be non-empty, any other file must exist. Only a
// revision absent from that listing falls back to a heuristic: the directory exists, holds at least
// one non-empty weight file, and every entry resolves (no dangling link) to a non-empty file.
// HF `blobs/*.incomplete` leftovers are not inspected: a snapshot entry links only to a finished
// blob, and every entry's target is checked to exist and be non-empty.
export const WEIGHT_EXTENSIONS = Object.freeze([".safetensors", ".gguf", ".bin", ".npz", ".onnx"]);
const isWeight = (name) => WEIGHT_EXTENSIONS.some((extension) => name.toLowerCase().endsWith(extension));
const productGlob = (pattern) => new RegExp(`^${pattern.split("*").map((part) => part.replace(/[.+?^${}()|[\]\\]/g, "\\$&")).join(".*")}$`);
export function expandSelector(selector, files) { const re = productGlob(selector); return files.filter((file) => re.test(file)); }
export async function readPatternEvidence(checkout) {
  try {
    const evidence = JSON.parse(await readFile(path.join(checkout, "config", "download-pattern-evidence.json"), "utf8"));
    return new Map((evidence.repos ?? []).filter((repo) => repo.key && Array.isArray(repo.files)).map((repo) => [repo.key, repo.files]));
  } catch { return new Map(); }
}
async function usableFile(file, fs, needsBytes) { try { const info = await fs.stat(file); return info.isFile() && (!needsBytes || info.size > 0); } catch { return false; } }
// Returns the problems found for one selector (empty = present).
export async function selectorProblems(snapshot, selector, { fs = { stat, readdir }, evidenceFiles = null } = {}) {
  const at = (relative) => path.join(snapshot, ...relative.split("/"));
  if (!selector.includes("*")) return (await usableFile(at(selector), fs, true)) ? [] : [selector];
  const expected = evidenceFiles ? expandSelector(selector, evidenceFiles) : [];
  if (expected.length) {
    const problems = [];
    for (const file of expected) if (!(await usableFile(at(file), fs, isWeight(file)))) problems.push(file);
    return problems;
  }
  // Heuristic for a revision with no checked-in listing.
  const parts = selector.split("/"), last = parts.pop();
  fact(!parts.some((part) => part.includes("*")), `unsupported selector ${selector}`);
  const root = path.join(snapshot, ...parts), filter = last === "*" ? null : productGlob(last);
  const problems = [];
  let weights = 0, seen = 0;
  const walk = async (dir, relative, depth) => {
    let names; try { names = await fs.readdir(dir); } catch { if (!depth) problems.push(`${selector} (directory absent)`); return; }
    for (const name of names) {
      const child = path.join(dir, name), rel = relative ? `${relative}/${name}` : name;
      let info; try { info = await fs.stat(child); } catch { problems.push(`${rel} (dangling or unreadable entry)`); continue; }
      if (info.isDirectory()) { if (depth < 4) await walk(child, rel, depth + 1); continue; }
      if (filter && !filter.test(name)) continue;
      seen++;
      if (info.size <= 0) problems.push(`${rel} (empty file)`);
      else if (isWeight(name)) weights++;
    }
  };
  await walk(root, "", 0);
  if (!problems.length && !weights) problems.push(`${selector} (${seen ? "no non-empty weight file" : "empty"})`);
  return problems;
}
export async function selectorPresent(snapshot, selector, fs = { stat, readdir }, evidenceFiles = null) {
  return (await selectorProblems(snapshot, selector, { fs, evidenceFiles })).length === 0;
}
export async function routePresence(hub, rows, fs, evidence = new Map()) {
  const check = async (list) => {
    const missing = [];
    for (const row of list) {
      const snapshot = snapshotDir(hub, row.repo, row.revision);
      const selectors = row.files.length ? row.files : ["*"];
      const evidenceFiles = evidence.get(`${row.repo}@${row.revision}`) ?? null;
      for (const selector of selectors) {
        const problems = await selectorProblems(snapshot, selector, { fs, evidenceFiles });
        if (problems.length) missing.push(`${row.repo}@${row.revision.slice(0, 12)}/${selector}${problems.length === 1 && problems[0] === selector ? "" : `: ${problems.slice(0, 3).join(", ")}${problems.length > 3 ? ` +${problems.length - 3} more` : ""}`}`);
      }
    }
    return missing;
  };
  const missing = await check(rows.required), optionalMissing = await check(rows.optional);
  const selectorCount = rows.required.reduce((sum, row) => sum + Math.max(1, row.files.length), 0);
  return { hub, complete: missing.length === 0, partial: missing.length > 0 && missing.length < selectorCount, missing, optionalMissing };
}
export async function readCatalog(checkout) {
  return JSON.parse(stripJsoncComments(await readFile(path.join(checkout, "config", "manifests", "builtin.models.jsonc"), "utf8"))).models;
}
// Pick, per route, the first hub holding every required file; route groups are alternatives
// (the first present member runs, the rest are skipped naming it).
export async function planRoutes({ routes, hubs, baseCatalog, headCatalog, platform, fs, evidence = new Map() }) {
  const planned = [], ranGroups = new Map();
  for (const route of routes) {
    const entry = { id: route.id, model: route.model, kind: route.kind, mode: route.mode, group: route.group, request: requestTemplate(route) };
    const baseModel = baseCatalog.find((model) => model.id === route.model), headModel = headCatalog.find((model) => model.id === route.model);
    if (!baseModel || !headModel) { planned.push({ ...entry, status: "skipped", skipReason: `model ${route.model} is not in the ${!baseModel ? "base" : "head"} catalog` }); continue; }
    if (route.scailCandidate) {
      const baseSupport = baseModel.ui?.scail2MultiReference;
      fact(baseSupport === undefined || baseSupport === false,
        `${route.id}: candidate-only witness requires a base without the plural character descriptor`);
      fact(platform === (route.backend === "mlx" ? "darwin" : "win32") && headModel.ui?.scail2MultiReference === true,
        `${route.id}: candidate must expose the production plural character descriptor`);
      entry.pluralCharacterSupport = { base: false, head: true };
    }
    if (route.wanA14b) {
      fact(platform === (route.backend === "mlx" ? "darwin" : "win32"), `${route.id}: unsupported platform ${platform}`);
      for (const model of [baseModel, headModel]) {
        const limits = route.backend === "mlx" ? { ...model.limits, ...model.mlx?.limits } : model.limits;
        fact(model.capabilities?.includes(route.mode) && limits?.samplers?.includes(route.body.advanced.sampler)
          && route.body.duration >= (limits.hardMinDuration ?? 1) && route.body.duration <= (limits.hardMaxDuration ?? 30)
          && limits.fps?.includes(route.body.fps) && limits.resolutions?.includes(`${route.body.width}x${route.body.height}`),
          `${route.id}: mode, sampler or clip geometry unavailable in ${model.id}`);
      }
    }
    // An explicit tier has one candidate. An untiered request follows the product preference.
    const candidates = route.tierCandidates ?? [route.tier];
    const rowsByTier = [];
    let refusal = null;
    for (const tier of candidates) {
      try {
        const rows = routeDownloadRows(headModel, { platform, tier });
        if (route.scailCandidate) {
          // The historical catalog proves the descriptor was absent. The candidate alone runs
          // and must install the exact platform-specific SCAIL q4 and SAM3 pins.
          const source = scailSource(route.backend);
          fact(rows.required.length === 1 && rows.required[0].repo === source.repo && rows.required[0].revision === source.revision
            && rows.required[0].variant === "q4" && JSON.stringify(rows.required[0].files) === '["q4/*"]', "SCAIL q4 source changed");
          const segmenter = routeDownloadRows(headCatalog.find((model) => model.id === "sam3_person_segment"), { platform }).required;
          fact(segmenter.length === 1 && segmenter[0].repo === SAM3.repo && segmenter[0].revision === SAM3.revision
            && JSON.stringify(segmenter[0].files) === JSON.stringify(Object.keys(SAM3.files)), "SAM3 source changed");
          rows.required.push(...segmenter);
          rowsByTier.push(rows);
          continue;
        }
        const baseRows = routeDownloadRows(baseModel, { platform, tier });
        if (route.wanA14b) {
          for (const rowsForSide of [baseRows, rows]) {
            const primary = rowsForSide.required.filter((row) => !row.coRequisite);
            fact(primary.length === 1 && primary[0].variant === "q4" && primary[0].files.includes("q4/*"),
              `${route.id}: missing platform q4 snapshot`);
          }
        }
        // A Krea proof route binds each arm to the snapshot its own catalog installs (the frozen
        // baseline's CUDA Raw row is the MLX re-host, the candidate's the Candle twin) and records both.
        if (route.proof) { rowsByTier.push(assertKreaCatalogRows(route, { base: baseRows, head: rows }, evidence)); continue; }
        if (JSON.stringify(baseRows) !== JSON.stringify(rows)) { refusal = { skipReason: `pinned download rows for ${route.model} (${rows.tier ?? "untiered"}) differ between base and head catalogs`, rows: { base: baseRows, head: rows } }; break; }
        rowsByTier.push(rows);
      } catch (error) { if (!route.tierCandidates) { refusal = { skipReason: error.message }; break; } }
    }
    if (refusal) { planned.push({ ...entry, status: "skipped", ...refusal }); continue; }
    if (!rowsByTier.length) { planned.push({ ...entry, status: "skipped", skipReason: `${route.model} offers none of the tiers ${candidates.join(", ")} on this platform` }); continue; }
    // Head's admission reads a repository's pinned file metadata from Hugging Face; a gated one
    // needs a credential, which this harness deliberately never passes to the compared builds.
    if (headModel.gated === true) { planned.push({ ...entry, status: "skipped", skipReason: `${route.model} is a gated repository (${headModel.credentialHost ?? "credential required"}); this harness passes no credential to the compared builds` }); continue; }
    if (route.group && ranGroups.has(route.group)) { planned.push({ ...entry, tier: route.tier, tierCandidates: route.tierCandidates, status: "skipped", skipReason: `alternative ${ranGroups.get(route.group)} of group ${route.group} is selected` }); continue; }
    // Hubs in order; within a hub, tiers in the product's preference order. The first complete
    // (hub, tier) is what the run will find, and the tier is reported.
    const checks = [];
    let selected = null, selectedRows = null;
    for (const hub of hubs) {
      for (const rows of rowsByTier) {
        const result = { ...(await routePresence(hub, rows, fs, evidence)), tier: rows.tier };
        checks.push(result);
        if (result.complete) { selected = result; selectedRows = rows; break; }
      }
      if (selected) break;
    }
    if (!selected) { planned.push({ ...entry, tier: route.tier, tierCandidates: route.tierCandidates, rows: rowsByTier[0], presence: checks, status: "skipped", skipReason: `weights absent from every hub root for tier ${candidates.join(" or ")} (${checks.map((c) => `${c.hub} [${c.tier ?? "untiered"}]: ${c.missing.slice(0, 3).join(", ")}${c.missing.length > 3 ? ` +${c.missing.length - 3} more` : ""}`).join("; ")})` }); continue; }
    if (route.group) ranGroups.set(route.group, route.id);
    // A hub (or tier) that holds part of the set is recorded, and the search moved on past it.
    const partial = checks.filter((check) => check.partial).map((check) => `partial at ${check.hub} [${check.tier ?? "untiered"}]: ${check.missing.slice(0, 3).join("; ")}`);
    planned.push({ ...entry, ...(partial.length ? { presenceNotes: partial } : {}), tier: selectedRows.tier, tierCandidates: route.tierCandidates, tierSource: route.tierCandidates ? "first complete tier in the product's untiered preference order" : "named by the request", rows: selectedRows, presence: checks, hub: selected.hub, status: "ready" });
  }
  return planned;
}
function referenceBinding(route, assetId) {
  if (route.scailCandidate) return scailBinding(route, assetId);
  if (route.referenceImage) return { sourceAssetId: assetId };
  if (route.referenceAudio) return { referenceAudioAssetId: assetId };
  return {};
}
export function requestBody(route, projectId, referenceId) {
  return { projectId, ...referenceBinding(route, referenceId), ...structuredClone(route.body) };
}
function wanReferenceImage(route) {
  return syntheticPng(false, route.body.width, route.body.height);
}
function normalizedRequestHash(route, body, referenceSha256) {
  const normalized = { ...body, projectId: "<project>", ...referenceBinding(route, route.scailCandidate ? null : route.referenceImage ? "<source-image>" : "<reference-audio>") };
  return sha256(JSON.stringify(route.referenceImage ? { body: normalized, sourceImageSha256: referenceSha256 } : normalized));
}
export function requestTemplate(route) {
  const body = requestBody(route, "<project>", route.scailCandidate ? null : route.referenceImage ? "<source-image>" : "<reference-audio>");
  const source = route.referenceImage ? { sourceImageSha256: sha256(wanReferenceImage(route)) } : {};
  return { endpoint: route.endpoint, body, ...source, sha256: normalizedRequestHash(route, body, source.sourceImageSha256) };
}
export async function uploadReference(route, endpoint, projectId, evidenceDir) {
  const image = route.referenceImage;
  const bytes = image ? wanReferenceImage(route) : referenceWav();
  const name = image ? "source.png" : "reference.wav";
  if (image) await writeFile(path.join(evidenceDir, name), bytes);
  const form = new FormData();
  form.append("file", new Blob([bytes], { type: image ? "image/png" : "audio/wav" }), name);
  const upload = await endpoint.exchange("POST", `/api/v1/projects/${projectId}/assets`, form, { multipart: true });
  fact(upload.status < 300 && upload.body?.id, `reference upload refused (${upload.status}): ${JSON.stringify(upload.body).slice(0, 600)}`);
  const digest = sha256(bytes);
  if (image) {
    const relative = upload.body.file?.path;
    fact(upload.body.projectId === projectId && upload.body.type === "image"
      && typeof relative === "string" && relative.startsWith("assets/") && !relative.includes("\\")
      && relative.split("/").every((part) => part && part !== "." && part !== ".."), "invalid uploaded source image");
    const served = await endpoint.served(`/api/v1/projects/${projectId}/files/${relative.split("/").map(encodeURIComponent).join("/")}`);
    fact(sha256(served.bytes) === digest, "stored source image differs from the uploaded PNG");
  }
  return { id: upload.body.id, sha256: digest };
}

// The private claim records which source the owning worker accepted. A public job's manifest
// lists every available tier; echoing that list or the requested quant would not prove selection.
export function wanClaimSource(route, plan, selected) {
  const backend = route.backend === "mlx" ? "mlx" : "candle";
  const platform = backend === "mlx" ? "macos" : "windows";
  fact(selected?.backend === backend && selected.platform === platform, "Wan claim backend/platform changed");
  const [model] = selected.models ?? [];
  fact(selected.models?.length === 1 && model.slot === "modelManifestEntry" && model.modelId === route.model
    && model.backend === backend && model.tier === "q4" && model.variant === "q4", "Wan claim model or storage tier changed");
  const primary = model.members.filter((member) => member.role === "primary");
  const expected = plan.rows.required.find((row) => row.variant === "q4");
  fact(primary.length === 1 && expected && primary[0].tier === "q4", "Wan q4 primary binding missing");
  const source = primary[0].source;
  fact(source.kind === "revision" && source.identity.repository === expected.repo
    && source.identity.revision === expected.revision && source.identity.variant === "q4", "Wan selected snapshot differs from the pinned q4 source");
  fact(primary[0].files?.length && primary[0].files.every((file) => /^q4[/\\]/.test(file.relativePath)
    && /^sha256:[0-9a-f]{64}$/.test(file.sha256) && file.sizeBytes > 0), "Wan q4 file closure missing");
  if (route.scailCandidate) verifyScailClaim(primary[0].files, route.backend);
  const members = model.members.map(({ role, source, tier, files }) => ({
    role, source, tier, files: [...files].sort((a, b) => a.relativePath.localeCompare(b.relativePath)),
  }));
  return { backend, platform, model: model.modelId, tier: model.tier, repo: expected.repo,
    revision: expected.revision, boundMembersSha256: sha256(JSON.stringify(members)) };
}
export async function readWanClaim(dbPath, jobId, workerId) {
  const { DatabaseSync } = await import("node:sqlite");
  const db = new DatabaseSync(dbPath, { readOnly: true });
  try {
    const row = db.prepare("SELECT execution_claim_source_route_json AS source FROM jobs WHERE id = ? AND worker_id = ? AND status = 'completed'").get(jobId, workerId);
    fact(row?.source, "owned completed job has no claimed source route");
    return JSON.parse(row.source);
  } finally { db.close(); }
}
export function verifyWanRecipe(route, recipe, sourceAssetId, expectedRepo) {
  const adapter = route.backend === "mlx" ? "mlx_wan" : "candle_wan";
  fact(recipe?.mode === route.mode && recipe.model === route.model && recipe.adapter === adapter,
    "Wan asset recipe has a different mode, model or adapter");
  fact(recipe.prompt === route.body.prompt && recipe.seed === route.body.seed, "Wan asset recipe changed the prompt or seed");
  fact(recipe.rawAdapterSettings?.realModelInference === true && recipe.rawAdapterSettings.lightning === false
    && Array.isArray(recipe.loras) && recipe.loras.length === 0, "Wan output requires real inference without Lightning or user adapters");
  if (route.backend === "cuda") fact(recipe.rawAdapterSettings.repo === expectedRepo, "Candle runtime selected a different Wan repository");
  fact((recipe.normalizedSettings?.sourceAssetId ?? null) === (sourceAssetId ?? null), "Wan output lost its source image binding");
}
// Both providers publish the consumed numerical schedule through the completed job receipt.
export function wanExecutionFacts(route, receipt, jobId, outputId) {
  const backend = route.backend === "mlx" ? "mlx" : "candle";
  fact(receipt?.version === 1 && receipt.jobId === jobId && receipt.acceptedBackend === backend, "Wan execution receipt identity mismatch");
  const output = receipt.outputs?.[0];
  fact(receipt.outputs?.length === 1 && output.artifactIds?.length === 1 && output.artifactIds[0] === outputId,
    "Wan execution receipt must bind the saved video");
  const execution = output.execution ?? receipt.execution;
  fact(execution?.state === "resolved", `Wan execution identity unavailable: ${JSON.stringify(execution?.reason)}`);
  const identity = execution.identity;
  const provider = route.referenceImage ? "wan2_2_i2v_14b" : "wan2_2_t2v_14b";
  fact(identity?.provider_id === provider && identity.backend === backend, "Wan provider substitution");
  const sampling = identity.sampling, schedules = identity.schedule;
  fact(sampling?.state === "resolved" && sampling.value?.length === 1
    && schedules?.state === "resolved" && schedules.value?.length === 1, "Wan executed sampling or schedule absent");
  const [sample] = sampling.value, [schedule] = schedules.value;
  const mlx = backend === "mlx";
  const solver = mlx ? sample.solver : sample;
  const expectedSolver = mlx ? (route.body.advanced.sampler === "heun" ? "Heun" : "UniPC") : "wan_flow_unipc_bh2_order2_v1";
  fact(solver === expectedSolver && (mlx ? sample.stage === schedule.stage : schedule.sampler === solver)
    && (mlx ? sample.estimator : schedule.estimator) === "flow_velocity", "Wan executed solver or estimator differs from the fixture");
  const digest = mlx ? schedule.digest : schedule.schedule;
  fact(digest?.element === (mlx ? "f32_le_bits" : "f64_le_bits") && digest.count === route.body.advanced.steps + 1
    && /^[a-f0-9]{64}$/.test(digest.sha256), "Wan numerical schedule digest absent or invalid");
  return { provider, backend, solver, schedule: digest };
}
export function wanObservations(route, metrics, content) {
  const video = content.shape?.video;
  fact(content.method === "ffmpeg_rgba_frames+s16le_audio+ffprobe_streams" && video?.width === route.body.width
    && video.height === route.body.height && video.decodedFrames === route.savedFrames && video.avgFrameRate === "16/1",
    `${route.backend} Wan output must decode to ${route.savedFrames} frames at 832x480 and 16 fps`);
  const { advanced, width, height, seed } = route.body;
  const expected = { model: route.model, backend: route.backend, sampler: advanced.sampler, steps: advanced.steps,
    guidanceScale: advanced.guidanceScale, width, height, seed };
  for (const [key, value] of Object.entries(expected)) {
    fact(metrics?.[key] === value, `Wan worker metrics ${key}: expected ${value}, observed ${metrics?.[key]}`);
  }
  // MLX loads its already packed q4 directory with Quant::None. Metrics call that load-time
  // setting "bf16". Candle carries the tier marker through as Quant::Q4.
  fact(metrics.quantLabel === (route.backend === "cuda" ? "q4" : "bf16"), "Wan load-time quant marker changed");
  for (const key of ["sampleMs", "totalMs"]) fact(Number.isFinite(metrics[key]) && metrics[key] > 0, `Wan worker metric ${key} missing`);
  return { ...expected, engineRequestFrames: route.engineFrames, decodedFrames: video.decodedFrames, loadQuantLabel: metrics.quantLabel, workerTotalMs: metrics.totalMs,
    progressSampleIntervalMs: metrics.sampleMs, workerPeakMemoryBytes: metrics.peakMemoryBytes ?? null,
    sampleBasis: "Worker interval from first observed step progress until decoding or completion" };
}

// ---- decoded-content fidelity -------------------------------------------------------------------
// PNG -> RGBA8. Saved PNGs carry a workflow iTXt/tEXt chunk (workflow_png.rs) that can differ per
// job, so the file hash alone cannot compare runs; the decoded pixels can.
export function decodePng(buffer) {
  fact(buffer.length > 8 && buffer.subarray(0, 8).toString("hex") === "89504e470d0a1a0a", "not a PNG");
  let offset = 8, header, palette, transparency; const idat = [];
  while (offset + 8 <= buffer.length) {
    const length = buffer.readUInt32BE(offset), type = buffer.toString("ascii", offset + 4, offset + 8), data = buffer.subarray(offset + 8, offset + 8 + length);
    fact(data.length === length, "truncated PNG chunk");
    if (type === "IHDR") header = { width: data.readUInt32BE(0), height: data.readUInt32BE(4), depth: data[8], color: data[9], interlace: data[12] };
    else if (type === "PLTE") palette = data;
    else if (type === "tRNS") transparency = data;
    else if (type === "IDAT") idat.push(data);
    else if (type === "IEND") break;
    offset += 12 + length;
  }
  fact(header && idat.length, "PNG has no IHDR/IDAT");
  const { width, height, depth, color, interlace } = header;
  const channels = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[color];
  fact(channels && depth === 8 && interlace === 0, `unsupported PNG layout (color ${color}, depth ${depth}, interlace ${interlace}); 8-bit non-interlaced only`);
  const raw = inflateSync(Buffer.concat(idat)), stride = width * channels;
  fact(raw.length === height * (stride + 1), "PNG scanline data length mismatch");
  const pixels = Buffer.alloc(height * stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)], row = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)), out = pixels.subarray(y * stride, (y + 1) * stride), prior = y ? pixels.subarray((y - 1) * stride, y * stride) : null;
    for (let x = 0; x < stride; x++) {
      const a = x >= channels ? out[x - channels] : 0, b = prior ? prior[x] : 0, c = prior && x >= channels ? prior[x - channels] : 0;
      let predictor = 0;
      if (filter === 1) predictor = a; else if (filter === 2) predictor = b; else if (filter === 3) predictor = (a + b) >> 1;
      else if (filter === 4) { const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c); predictor = pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      else fact(filter === 0, `invalid PNG filter ${filter}`);
      out[x] = (row[x] + predictor) & 0xff;
    }
  }
  const rgba = Buffer.alloc(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const s = pixels.subarray(i * channels, (i + 1) * channels), o = i * 4;
    if (color === 0) { rgba[o] = rgba[o + 1] = rgba[o + 2] = s[0]; rgba[o + 3] = 255; }
    else if (color === 4) { rgba[o] = rgba[o + 1] = rgba[o + 2] = s[0]; rgba[o + 3] = s[1]; }
    else if (color === 2) { rgba[o] = s[0]; rgba[o + 1] = s[1]; rgba[o + 2] = s[2]; rgba[o + 3] = 255; }
    else if (color === 6) s.copy(rgba, o);
    else { fact(palette && s[0] * 3 + 2 < palette.length, "PNG palette index out of range"); palette.copy(rgba, o, s[0] * 3, s[0] * 3 + 3); rgba[o + 3] = transparency && s[0] < transparency.length ? transparency[s[0]] : 255; }
  }
  return { width, height, rgba };
}
export function parseWav(buffer) {
  fact(buffer.length >= 12 && buffer.toString("ascii", 0, 4) === "RIFF" && buffer.toString("ascii", 8, 12) === "WAVE", "not a RIFF/WAVE file");
  let offset = 12, format, data;
  while (offset + 8 <= buffer.length) {
    const id = buffer.toString("ascii", offset, offset + 4), size = buffer.readUInt32LE(offset + 4), body = buffer.subarray(offset + 8, offset + 8 + size);
    if (id === "fmt ") format = { audioFormat: body.readUInt16LE(0), channels: body.readUInt16LE(2), sampleRate: body.readUInt32LE(4), bitsPerSample: body.readUInt16LE(14) };
    else if (id === "data") data = body;
    offset += 8 + size + (size % 2);
  }
  fact(format && data, "WAV has no fmt/data chunk");
  return { ...format, data };
}
// Digest of decoded content plus its shape, so equal bytes at different shapes never collide.
export const contentDigest = (shape, ...buffers) => { const hash = createHash("sha256").update(JSON.stringify(shape)); for (const buffer of buffers) hash.update(buffer); return hash.digest("hex"); };
async function ffmpegDecode(ffmpeg, file, kind) {
  const args = kind === "video-frames" ? ["-v", "error", "-nostdin", "-i", file, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"] : ["-v", "error", "-nostdin", "-i", file, "-map", "0:a:0", "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"];
  return new Promise((resolve) => {
    const child = spawn(ffmpeg, args, { stdio: ["ignore", "pipe", "pipe"], windowsHide: true }), chunks = [], errors = [];
    child.stdout.on("data", (chunk) => chunks.push(chunk)); child.stderr.on("data", (chunk) => errors.push(chunk));
    child.once("error", (error) => resolve({ ok: false, error: error.message }));
    child.once("close", (code) => resolve(code === 0 ? { ok: true, data: Buffer.concat(chunks) } : { ok: false, error: Buffer.concat(errors).toString().slice(0, 600) || `exit ${code}` }));
  });
}
// Stream geometry and timing from ffprobe. Decoding to raw RGBA/PCM drops frame rate, time base
// and channel layout, so equal decoded bytes alone cannot prove two clips are equal.
export function ffprobePath(ffmpeg) {
  const base = path.basename(ffmpeg);
  return /^ffmpeg(\.exe)?$/i.test(base) ? path.join(path.dirname(ffmpeg), base.replace(/^ffmpeg/i, "ffprobe")).replace(/^\.[\\/]/, "") : "ffprobe";
}
async function ffprobeStreams(ffprobe, file) {
  try {
    const { stdout } = await execFile(ffprobe, ["-v", "error", "-show_streams", "-show_format", "-of", "json", file], { timeout: 60_000, maxBuffer: 16 * 1024 * 1024, windowsHide: true });
    return { ok: true, data: JSON.parse(stdout) };
  } catch (error) { return { ok: false, error: String(error.message).slice(0, 600) }; }
}
// The comparable stream description: geometry, frame count, rate/time base, durations, and the
// audio sample rate, channel count and layout. Encoder tags and bitrates are deliberately left out.
export function streamShape(probe, { frameBytes = null, audioBytes = null } = {}) {
  const video = probe?.streams?.find((stream) => stream.codec_type === "video") ?? null;
  const audio = probe?.streams?.find((stream) => stream.codec_type === "audio") ?? null;
  const pixels = video ? Number(video.width) * Number(video.height) : 0;
  return {
    video: video && { width: Number(video.width), height: Number(video.height), decodedFrames: frameBytes !== null && pixels ? frameBytes / (pixels * 4) : null, nbFrames: video.nb_frames ?? null, rFrameRate: video.r_frame_rate ?? null, avgFrameRate: video.avg_frame_rate ?? null, timeBase: video.time_base ?? null, duration: video.duration ?? null },
    audio: audio && { sampleRate: Number(audio.sample_rate), channels: Number(audio.channels), channelLayout: audio.channel_layout ?? null, timeBase: audio.time_base ?? null, duration: audio.duration ?? null },
    formatDuration: probe?.format?.duration ?? null,
    decoded: { videoFormat: "rgba", audioFormat: "s16le", frameBytes, audioBytes },
  };
}
// Returns { method, sha256, shape } plus the decoded buffer (not serialized) for difference metrics.
// `decode` and `probe` are seams for tests; production uses ffmpeg/ffprobe.
export async function decodedContent(file, kind, { ffmpeg = "ffmpeg", decode = ffmpegDecode, probe = (target) => ffprobeStreams(ffprobePath(ffmpeg), target) } = {}) {
  const bytes = await readFile(file);
  if (kind === "image") { const { width, height, rgba } = decodePng(bytes); return { method: "png_rgba8", shape: { width, height }, sha256: contentDigest({ width, height, format: "rgba8" }, rgba), buffer: rgba }; }
  if (kind === "audio" && bytes.toString("ascii", 0, 4) === "RIFF") { const wav = parseWav(bytes); const shape = { audioFormat: wav.audioFormat, channels: wav.channels, sampleRate: wav.sampleRate, bitsPerSample: wav.bitsPerSample, bytes: wav.data.length }; return { method: "wav_pcm_samples", shape, sha256: contentDigest(shape, wav.data), buffer: wav.data }; }
  if (kind === "audio") {
    const probed = await probe(file);
    if (!probed.ok) return { method: "file_bytes_no_probe", decoderError: probed.error, sha256: sha256(bytes), buffer: bytes };
    if (!streamShape(probed.data).audio) return { method: "file_bytes_stream_not_decoded", decoderError: "ffprobe reports no audio stream", sha256: sha256(bytes), buffer: bytes };
    const pcm = await decode(ffmpeg, file, "audio");
    if (!pcm.ok) return { method: "file_bytes_stream_not_decoded", decoderError: `audio stream present but decode failed: ${pcm.error}`, sha256: sha256(bytes), buffer: bytes };
    const shape = streamShape(probed.data, { audioBytes: pcm.data.length });
    return { method: "ffmpeg_s16le+ffprobe_streams", shape, sha256: contentDigest(shape, pcm.data), buffer: pcm.data };
  }
  // Without the stream description equal bytes could hide another frame rate or geometry, so a
  // missing probe falls back to the container bytes rather than a weaker decoded digest.
  const probed = await probe(file);
  if (!probed.ok) return { method: "file_bytes_no_probe", decoderError: probed.error, sha256: sha256(bytes), buffer: bytes };
  const streams = streamShape(probed.data);
  const fallback = (reason) => ({ method: "file_bytes_stream_not_decoded", decoderError: reason, shape: streams, sha256: sha256(bytes), buffer: bytes });
  if (!streams.video) return fallback("ffprobe reports no video stream");
  const frames = await decode(ffmpeg, file, "video-frames");
  if (!frames.ok) return fallback(`video stream present but decode failed: ${frames.error}`);
  // An audio stream that exists but does not decode must not digest as silence: fall back to the
  // container bytes and record why. "No audio stream" (per ffprobe) is a real, comparable shape.
  let audio = { ok: true, data: Buffer.alloc(0) };
  if (streams.audio) {
    audio = await decode(ffmpeg, file, "audio");
    if (!audio.ok) return fallback(`audio stream present but decode failed: ${audio.error}`);
  }
  const shape = streamShape(probed.data, { frameBytes: frames.data.length, audioBytes: streams.audio ? audio.data.length : null });
  if (!Number.isInteger(shape.video.decodedFrames) || shape.video.decodedFrames <= 0) return fallback(`decoded video bytes (${frames.data.length}) are not a whole number of ${shape.video.width}x${shape.video.height} RGBA frames`);
  return { method: "ffmpeg_rgba_frames+s16le_audio+ffprobe_streams", shape, sha256: contentDigest(shape, frames.data, audio.data), buffer: frames.data };
}
// One numeric difference metric over decoded bytes (RGBA8 channels, PCM bytes or raw frames).
export function numericDifference(a, b) {
  if (!a || !b) return { comparable: false, reason: "decoded buffer unavailable" };
  if (a.length !== b.length) return { comparable: false, reason: "decoded length differs", lengthA: a.length, lengthB: b.length };
  let max = 0, total = 0, changed = 0;
  for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (d) { changed++; total += d; if (d > max) max = d; } }
  return { comparable: true, units: "decoded byte values (0-255)", elements: a.length, changedElements: changed, changedFraction: changed / a.length, maxAbsoluteDifference: max, meanAbsoluteDifference: total / a.length };
}

// ---- verdict (REQUIREMENTS DEC-7 bounded stop rule) ---------------------------------------------
const contentOf = (run) => run?.output?.content?.sha256;
export function verdictFor({ base1, head, base2 }) {
  const failed = (run, label) => !run || run.status !== "completed" || !contentOf(run) ? { verdict: "error", needBase2: false, reason: `${label} did not complete: ${run?.error ?? "not run"}` } : null;
  const early = failed(base1, "base#1") ?? failed(head, "head");
  if (early) return early;
  if (contentOf(head) === contentOf(base1)) return { verdict: "equal", needBase2: false, reason: "head decoded content equals base#1" };
  if (!base2) return { verdict: null, needBase2: true, reason: "head differs from base#1; base#2 required" };
  const late = failed(base2, "base#2");
  if (late) return late;
  if (contentOf(base2) !== contentOf(base1)) return { verdict: "nondeterministic_on_runner", needBase2: false, reason: "base#1 and base#2 differ on this runner; no further runs" };
  return { verdict: "head_differs", needBase2: false, reason: "base#1 equals base#2 and head differs" };
}
// A hub change seen only around BASE runs is pre-feature behaviour (base's Windows worker relinks
// HF snapshot symlinks to hardlinks); it is reported prominently but does not fail the comparison.
// A change during a head run, or one no single run accounts for, still fails it.
export function hubMutationAttribution(route) {
  if (!route?.hubMutation?.changed) return "none";
  const changed = (route.runs ?? []).filter((run) => run.hubMutation?.changed);
  if (!changed.length) return "unattributed";
  return changed.every((run) => run.side === "base") ? "base_only" : "head";
}
// Full mutation listings go to report.json; the Markdown shows a handful.
export const HUB_MUTATION_LISTING_LIMIT = 20_000;
export function exitCodeFor(report) {
  if (report.kind === KREA_SUITE) {
    const expected = report.allocationProtocol || report.hiresCopyProtocol ? 1 : 2;
    if (report.fatal || report.routes.length !== expected) return 1;
    if (report.mode === "preflight") return report.staging?.files?.length > 0 ? 0 : 1;
    if (report.mode === "stage" || report.mode === "build") return report.summary.ready === expected ? 0 : 1;
    const productPassed = report.routes.every((route) => route.status === "ran" && route.verdict === "equal");
    if (report.allocationProtocol) return report.routes.every((route) => route.status === "ran" && route.allocationWitness?.status === "observed") ? 0 : 1;
    return productPassed && (!report.performanceProtocol || report.routes.every((route) => route.performanceComparison?.status === "pass")) ? 0 : 1;
  }
  if (report.mode === "preflight") return report.summary.ready > 0 && !report.fatal ? 0 : 1;
  if (report.routes.some((route) => ROUTES[route.id]?.wanA14b && route.verdict !== "equal")) return 1;
  if (report.routes.some((route) => ROUTES[route.id]?.scailCandidate && route.verdict !== "verified")) return 1;
  const bad = report.routes.some((route) => ["head_differs", "error"].includes(route.verdict) || (route.hubMutation?.changed && hubMutationAttribution(route) !== "base_only"));
  return bad || report.summary.ran === 0 || report.fatal ? 1 : 0;
}

// ---- job polling bounds and diagnostics ---------------------------------------------------------
// A job is claimed once a worker id is attached or it leaves the queued/pending states. Two
// bounds per route: claimMinutes from submission until the claim, timeoutMinutes from the claim
// until completion. Either stops the run early with a specific reason instead of a long ceiling.
const UNCLAIMED = new Set(["queued", "pending_caption", "pending_workflow", "pending_verification"]);
const TERMINAL_JOB_STATUSES = new Set(["completed", "failed", "canceled", "interrupted"]);
export const jobClaimed = (job) => Boolean(job?.workerId) || (job?.status !== undefined && !UNCLAIMED.has(job.status));
export function jobProgressDecision({ job, postedMs, claimedAtMs = null, nowMs, claimMinutes, timeoutMinutes }) {
  const where = `${job?.status ?? "?"}/${job?.stage ?? "?"}${job?.message ? ` (${String(job.message).slice(0, 200)})` : ""}`;
  if (job?.status === "completed") return { state: "completed" };
  if (TERMINAL_JOB_STATUSES.has(job?.status)) return { state: "stop", reason: `job ${job.status}: ${job.error ?? job.message ?? "no error served"}` };
  if (!jobClaimed(job)) {
    if (nowMs - postedMs > claimMinutes * 60_000) return { state: "stop", reason: `unclaimed: job stayed ${where} for more than ${claimMinutes} min after submission` };
    return { state: "waiting_claim" };
  }
  const claimed = claimedAtMs ?? nowMs;
  if (nowMs - claimed > timeoutMinutes * 60_000) return { state: "stop", reason: `execution bound: job still ${where} ${timeoutMinutes} min after the claim` };
  return { state: "running", claimedAtMs: claimed };
}
const JOB_FIELDS = ["id", "status", "stage", "message", "error", "workerId", "assignedGpu", "requestedGpu", "attempts", "cancelRequested", "progress", "createdAt", "updatedAt", "startedAt"];
// What the API serves about a job's state, including any refusal/blocked/admission field.
export function jobDiagnostics(job) {
  if (!job || typeof job !== "object") return null;
  const out = Object.fromEntries(JOB_FIELDS.filter((key) => job[key] !== undefined).map((key) => [key, job[key]]));
  const reasons = {};
  for (const [scope, value] of [["job", job], ["result", job.result], ["payload", job.payload]]) for (const [key, child] of Object.entries(value && typeof value === "object" ? value : {})) if (/block|refus|reason|admission|claim|pending/i.test(key)) reasons[`${scope}.${key}`] = child;
  if (Object.keys(reasons).length) out.reasons = reasons;
  return out;
}
export function lastLines(text, count = 50) { const lines = String(text ?? "").replace(/\r\n/g, "\n").split("\n"); while (lines.length && lines.at(-1) === "") lines.pop(); return lines.slice(-count); }
// One line per phase transition on the job log, so a watcher sees where a run is.
export function progressLine(fields, at = new Date()) {
  return `[tier2-ab] ${at.toISOString()} ${Object.entries(fields).filter(([, value]) => value !== undefined && value !== null && value !== "").map(([key, value]) => `${key}=${String(value).replace(/\s+/g, " ").slice(0, 300)}`).join(" ")}`;
}
let progressSink = (line) => process.stdout.write(`${line}\n`);
const progress = (fields) => progressSink(progressLine(fields));

// ---- scratch cleanup ----------------------------------------------------------------------------
// Head's worker writes immutable (read-only) attempt bundles under state/data/models, so a plain
// recursive delete fails. Restore owner write permission ONLY inside an attempt-owned scratch
// root, never following a link: on POSIX only directories need it (unlinking a read-only file
// needs a writable parent); on Windows read-only files are cleared too, except multiply linked
// files, which may share bytes with a hub and are reported instead of modified.
const inside = (root, candidate, paths) => { const rel = paths.relative(root, candidate); return rel !== "" && !rel.startsWith("..") && !paths.isAbsolute(rel); };
export async function removeScratch(target, { allowedRoots, protectedRoots = [], platform = process.platform, fs = { lstat, readdir, chmod, rm } } = {}) {
  const paths = pathsFor(platform), resolved = paths.resolve(target);
  const norm = (value) => (platform === "win32" ? paths.resolve(value).toLowerCase() : paths.resolve(value));
  fact(allowedRoots.some((root) => root && inside(norm(root), norm(resolved), paths)), `refusing to remove ${resolved}: not strictly inside ${allowedRoots.filter(Boolean).join(" or ") || "an allowed scratch root"}`);
  for (const hub of protectedRoots.filter(Boolean)) fact(norm(hub) !== norm(resolved) && !inside(norm(resolved), norm(hub), paths) && !inside(norm(hub), norm(resolved), paths), `refusing to remove ${resolved}: it overlaps the model hub ${hub}`);
  const result = { target: resolved, removed: false, restoredDirectories: 0, restoredFiles: 0, linkedReadOnly: [] };
  let top; try { top = await fs.lstat(resolved); } catch (error) { if (error.code === "ENOENT") return { ...result, removed: true, absent: true }; throw error; }
  const walk = async (dir) => {
    const info = await fs.lstat(dir);
    if (info.isSymbolicLink()) return;
    if (info.isDirectory()) {
      if ((info.mode & 0o700) !== 0o700) { await fs.chmod(dir, (info.mode & 0o7777) | 0o700); result.restoredDirectories++; }
      for (const name of await fs.readdir(dir)) await walk(paths.join(dir, name));
    } else if (platform === "win32" && (info.mode & 0o200) === 0) {
      if (info.nlink > 1) result.linkedReadOnly.push(dir);
      else { await fs.chmod(dir, (info.mode & 0o7777) | 0o200); result.restoredFiles++; }
    }
  };
  if (!top.isSymbolicLink()) await walk(resolved);
  fact(result.linkedReadOnly.length === 0, `refusing to change ${result.linkedReadOnly.length} multiply linked read-only file(s), e.g. ${result.linkedReadOnly[0]}`);
  await fs.rm(resolved, { recursive: true, force: true });
  result.removed = true;
  return result;
}

// ---- identity and redaction ---------------------------------------------------------------------
const IDENTITY_KEY = /model|artifact|binding|source|identity|revision|repo|tier|variant|quant|adapter|engine|snapshot|claim|path|digest|sha256|lease|ledger/i;
export function redactPaths(value, roots) {
  const ordered = Object.entries(roots).filter(([, root]) => root).map(([label, root]) => [label, root.replace(/\\/g, "/").replace(/\/+$/, "")]).sort((a, b) => b[1].length - a[1].length);
  const redact = (text) => {
    // Windows paths are compared with forward slashes, case-insensitively.
    let out = /(^|[^A-Za-z])[A-Za-z]:\\|^\\\\/.test(text) ? text.replace(/\\/g, "/") : text;
    for (const [label, root] of ordered) out = out.replace(new RegExp(root.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"), `<${label}>`);
    return out;
  };
  const walk = (node) => typeof node === "string" ? redact(node) : Array.isArray(node) ? node.map(walk) : node && typeof node === "object" ? Object.fromEntries(Object.entries(node).map(([key, child]) => [key, walk(child)])) : node;
  return walk(value);
}
export function identitySubset(payload) {
  const walk = (node) => {
    if (!node || typeof node !== "object") return undefined;
    if (Array.isArray(node)) { const items = node.map(walk); return items.some((item) => item !== undefined) ? items.map((item) => item ?? null) : undefined; }
    const out = {};
    for (const [key, child] of Object.entries(node)) {
      if (/prompt/i.test(key)) continue;
      if (IDENTITY_KEY.test(key)) out[key] = child; else { const nested = walk(child); if (nested !== undefined) out[key] = nested; }
    }
    return Object.keys(out).length ? out : undefined;
  };
  return walk(payload) ?? {};
}
export function diffObjects(a, b, limit = 200) {
  const flat = (node, prefix = "", out = new Map()) => {
    if (node && typeof node === "object") { const entries = Object.entries(node); if (!entries.length) out.set(prefix || "/", JSON.stringify(node)); for (const [key, child] of entries) flat(child, `${prefix}/${key}`, out); }
    else out.set(prefix || "/", JSON.stringify(node));
    return out;
  };
  const left = flat(a), right = flat(b), diffs = [];
  for (const key of [...new Set([...left.keys(), ...right.keys()])].sort()) if (left.get(key) !== right.get(key)) diffs.push({ path: key, base: left.get(key) ?? null, head: right.get(key) ?? null });
  return { count: diffs.length, entries: diffs.slice(0, limit), truncated: diffs.length > limit };
}

// ---- memory sampling ----------------------------------------------------------------------------
// macOS `top` MEM column is the process physical footprint (phys_footprint), which on Apple
// silicon includes Metal/IOAccelerator allocations made by the process. Values like 2640K,
// 512M+, 31G-.
export function parseTopMem(text) {
  const match = /^([0-9.]+)([BKMGT]?)[+-]?$/.exec(text.trim());
  fact(match, `unparseable top MEM value ${text}`);
  return Math.round(Number(match[1]) * ({ "": 1, B: 1, K: 1024, M: 1024 ** 2, G: 1024 ** 3, T: 1024 ** 4 })[match[2]]);
}
export function descendants(rows, root) {
  const children = new Map();
  for (const { pid, ppid } of rows) { if (!children.has(ppid)) children.set(ppid, []); children.get(ppid).push(pid); }
  const out = [root], queue = [root];
  while (queue.length) for (const child of children.get(queue.shift()) ?? []) if (!out.includes(child)) { out.push(child); queue.push(child); }
  return out;
}
async function sampleMacTree(pid) {
  const table = (await execFile("ps", ["-A", "-o", "pid=,ppid=,rss="], { timeout: 10_000, maxBuffer: 16 * 1024 * 1024 })).stdout;
  const rows = table.split("\n").map((line) => line.trim().split(/\s+/).map(Number)).filter((row) => row.length === 3 && row.every(Number.isFinite)).map(([p, pp, rss]) => ({ pid: p, ppid: pp, rssKiB: rss }));
  const tree = descendants(rows, pid), rssBytes = rows.filter((row) => tree.includes(row.pid)).reduce((sum, row) => sum + row.rssKiB * 1024, 0);
  // Footprint of the worker process itself (the MLX owner); RSS covers any descendants too.
  const top = (await execFile("top", ["-l", "1", "-stats", "pid,mem", "-pid", String(pid)], { timeout: 15_000, maxBuffer: 4 * 1024 * 1024 })).stdout;
  let footprintBytes = null;
  for (const line of top.split("\n")) { const parts = line.trim().split(/\s+/); if (parts.length === 2 && Number(parts[0]) === pid) footprintBytes = parseTopMem(parts[1]); }
  fact(footprintBytes !== null, "worker footprint sample unavailable");
  return { pids: tree.length, rssBytes, footprintBytes };
}
async function sampleKreaMacLifetime(pid) {
  const helper = fileURLToPath(new URL("./ci/iris-mlx-real-weights/tree_guard.py", import.meta.url));
  const snippet = "import runpy, sys; value = runpy.run_path(sys.argv[1])['rusage'](int(sys.argv[2])); print(value[1] if value else '')";
  const { stdout } = await execFile("python3.12", ["-I", "-c", snippet, helper, String(pid)], { timeout: 10_000 });
  return Number(stdout.trim());
}
async function sampleWindowsProcess(pid) {
  const script = `$p = Get-Process -Id ${Number(pid)} -ErrorAction Stop; "$($p.WorkingSet64) $($p.PeakWorkingSet64) $($p.PrivateMemorySize64)"`;
  const out = (await execFile("powershell", ["-NoProfile", "-NonInteractive", "-Command", script], { timeout: 15_000, windowsHide: true })).stdout.trim().split(/\s+/).map(Number);
  fact(out.length === 3 && out.every(Number.isFinite), "worker working-set sample unavailable");
  return { workingSetBytes: out[0], peakWorkingSetBytes: out[1], privateBytes: out[2] };
}
export function nvidiaSmiPath(env = process.env, platform = process.platform) {
  return platform === "win32" ? path.win32.join(env.SystemRoot ?? "C:\\Windows", "System32", "nvidia-smi.exe") : "nvidia-smi";
}
async function sampleGpu(smi, index) {
  const out = (await execFile(smi, ["-i", index === "0" ? FEATURE_GPU0_UUID : index, "--query-gpu=index,uuid,memory.used,utilization.gpu,memory.free", "--format=csv,noheader,nounits"], { timeout: 10_000, windowsHide: true })).stdout.trim().split(",").map((v) => v.trim());
  fact(out.length === 5 && out[0] === index && (index === "0" ? out[1] === FEATURE_GPU0_UUID : /^GPU-/.test(out[1])) && /^\d+$/.test(out[2]), `physical GPU${index} telemetry unavailable`);
  return { uuid: out[1], usedBytes: Number(out[2]) * 1024 ** 2, utilization: Number(out[3]),
    freeBytes: /^\d+$/.test(out[4]) ? Number(out[4]) * 1024 ** 2 : null };
}

export function scailCudaMemoryViolation(sample, beforeRequest = false) {
  if (sample.usedBytes > SCAIL_CUDA_CAP) return "exceeded the 84 GiB SCAIL device memory cap";
  if (!Number.isSafeInteger(sample.freeBytes)) return "could not measure free GPU memory for SCAIL";
  if (sample.freeBytes < SCAIL_CUDA_RESERVE) return "fell below the 6 GiB SCAIL free memory reserve";
  if (beforeRequest && sample.freeBytes < SCAIL_CUDA_CAP + SCAIL_CUDA_RESERVE) return "has less than 90 GiB free before the SCAIL request";
  return null;
}

// SCAIL runs its CUDA model in this exact worker. The ChildProcess handle is
// owned by startWorker; a PID lookup could select a different process at exit.
export function scailCudaSampler(read, worker, record, controller, physicalGpu) {
  return async (beforeRequest = false) => {
    let sample, violation;
    try {
      sample = await read();
      violation = scailCudaMemoryViolation(sample, beforeRequest);
    } catch (error) {
      violation = `SCAIL telemetry unavailable: ${error.message}`;
    }
    if (!violation) return sample;
    const stop = { pid: worker.pid, usedBytes: sample?.usedBytes ?? null, freeBytes: sample?.freeBytes ?? null };
    if (!record.watchdog.gpuStop) {
      record.watchdog.gpuStop = stop;
      record.watchdog.tripped = `physical GPU${physicalGpu} ${violation}`;
      try { stop.killIssued = processState(worker).alive && worker.kill("SIGKILL"); }
      catch (error) { stop.killIssued = false; stop.error = error.message; }
    }
    const error = new Error(`watchdog: ${record.watchdog.tripped}`);
    record.error = error.message;
    record.status = "error";
    controller.abort(error);
    throw error;
  };
}

// Every GPU's identity from nvidia-smi CSV (index, bus id) joined with the driver XML (display,
// memory, utilization and processes with C/G/C+G type). On Windows WDDM per-process memory is N/A.
export function gpuInventory(csv, xml) {
  const byUuid = new Map(csv.split(/\r?\n/).filter(Boolean).map((line) => { const [index, uuid, bus, ...name] = line.split(",").map((value) => value.trim()); return [uuid, { index: Number(index), pciBusId: bus, name: name.join(",") }]; }));
  const field = (block, tag) => (new RegExp(`<${tag}>([^<]*)</${tag}>`).exec(block)?.[1] ?? "").trim();
  return [...xml.matchAll(/<gpu id="([^"]+)">([\s\S]*?)<\/gpu>/g)].map(([, bus, block]) => {
    const uuid = field(block, "uuid"), memory = /<fb_memory_usage>([\s\S]*?)<\/fb_memory_usage>/.exec(block)?.[1] ?? "", utilization = /<utilization>([\s\S]*?)<\/utilization>/.exec(block)?.[1] ?? "";
    const processes = [...block.matchAll(/<process_info>([\s\S]*?)<\/process_info>/g)].map(([, row]) => ({ pid: field(row, "pid"), type: field(row, "type"), name: field(row, "process_name").split(/[\\/]/).pop(), usedMemory: field(row, "used_memory") }));
    return { index: byUuid.get(uuid)?.index ?? null, uuid, pciBusId: byUuid.get(uuid)?.pciBusId ?? bus, name: field(block, "product_name"), displayAttached: field(block, "display_attached"), displayActive: field(block, "display_active"), displayMode: field(block, "display_mode"), driverModel: field(block, "current_dm"), memoryTotal: field(memory, "total"), memoryUsed: field(memory, "used"), memoryFree: field(memory, "free"), utilization: field(utilization, "gpu_util"), processes };
  });
}

// ---- reporting ----------------------------------------------------------------------------------
export function summarize(routes) {
  const summary = { routes: routes.length, ready: 0, ran: 0, skipped: 0 };
  for (const verdict of VERDICTS) summary[verdict] = 0;
  for (const route of routes) {
    if (route.status === "ready") summary.ready++;
    if (route.status === "ran") summary.ran++;
    if (route.status === "not_run") summary.notRun = (summary.notRun ?? 0) + 1;
    if (route.status === "skipped") summary.skipped++;
    else if (route.verdict && route.verdict !== "skipped" && Object.hasOwn(summary, route.verdict)) summary[route.verdict]++;
  }
  const verified = routes.filter((r) => r.verdict === "verified").length;
  if (verified) summary.verified = verified;
  return summary;
}
// CUDA memory is the peak above the pre-request baseline, shown with that baseline; MLX is the
// worker's own peak footprint.
export function memoryCell(memory) {
  if (!memory) return "–";
  if (Number.isFinite(memory.peakAboveBaselineBytes)) return `${gib(memory.peakAboveBaselineBytes)} (+ baseline ${gib(memory.gpuBaselineBytes)})`;
  return gib(memory.peakBytes);
}
const gib = (bytes) => (Number.isFinite(bytes) ? `${(bytes / GIB).toFixed(2)} GiB` : "–");
const secs = (value) => (Number.isFinite(value) ? `${value.toFixed(1)} s` : "–");
export function renderMarkdown(report) {
  const lines = [`# Tier 2 A/B (${report.backend}) — ${report.mode}`, "", `- status: **${report.status}** (exit ${report.exitCode})`, `- base: \`${report.base.sha}\` (inference ${report.base.inferencePin ?? "?"}, binary ${report.base.binarySha256 ?? "not built"})`, `- head: \`${report.head.sha}\` (inference ${report.head.inferencePin ?? "?"}, binary ${report.head.binarySha256 ?? "not built"})`, `- runner: ${report.runner.name ?? "local"} (${report.runner.platform}/${report.runner.arch}, ${gib(report.runner.totalMemoryBytes)} RAM)`, `- window: ${report.startedAt} → ${report.finishedAt ?? "running"}`, `- memory method: ${report.memoryMethod}`, `- fidelity method: decoded content (PNG→RGBA8, WAV→PCM samples, video→ffmpeg RGBA frames + s16le audio); file sha256 recorded separately`, ""];
  if (report.kreaLinkedSourceBuild) lines.push(`- The frozen Krea baseline build uses four files from repair \`${report.kreaLinkedSourceBuild.repairRevision}\`. The candidate uses its own files, verified against the source set reviewed at \`${report.kreaLinkedSourceBuild.candidateReviewRevision}\`. The unmodified baseline refuses the linked checkpoint before generation. Exact source hashes are in the JSON receipt.`, "");
  if (report.kreaLinkedSourceBuild?.windowsRawRouting) lines.push(`- Both Windows builds use the same built-in Raw phase routing repair from candidate \`${report.kreaLinkedSourceBuild.windowsRawRouting.repairRevision}\`. The original frozen server routed that request only to Mac workers. The JSON receipt records both source fingerprints.`, "");
  if (report.gpuBinding?.policy === "shared-display") lines.push("- GPU sharing: physical GPU1 is the host's display GPU. Device-wide diagnostic peaks are reported above each run's pre-request baseline (\"shared GPU, baseline N MiB\") and times were taken alongside display work. NVIDIA device-wide readings and process types still govern the device lease.", "");
  if (Array.isArray(report.gpus)) {
    lines.push("| nvidia-smi index | PCI bus | UUID | display attached | used / total | util | processes (C, G, C+G) |", "|---|---|---|---|---|---|---|");
    for (const gpu of report.gpus) { const count = (type) => gpu.processes.filter((row) => row.type === type).length; lines.push(`| ${gpu.index} | ${gpu.pciBusId} | ${gpu.uuid} | ${gpu.displayAttached} | ${gpu.memoryUsed} / ${gpu.memoryTotal} | ${gpu.utilization} | C ${count("C")} (${gpu.processes.filter((row) => row.type === "C").map((row) => `${row.name}:${row.pid}`).join(" ")}), G ${count("G")}, C+G ${count("C+G")} |`); }
    lines.push("");
  }
  const baseOnly = (report.routes ?? []).filter((route) => hubMutationAttribution(route) === "base_only");
  if (baseOnly.length) lines.push(`**Note:** the BASE worker changed the model hub during ${baseOnly.map((route) => route.id).join(", ")} (see each route). Head runs changed nothing. This does not fail the comparison.`, "");
  if (report.sourceMetadata) lines.push(report.sourceMetadata, "");
  if (report.backend === "cuda" && report.kind === KREA_SUITE && (report.allocationProtocol || report.performanceProtocol)) {
    lines.push("- Krea Windows memory uses sampled PDH dedicated-process accounting for the owned worker and leased CUDA adapter. Device-wide samples and the private CUDA pool have separate accounting domains.", "");
  }
  if (report.allocationProtocol) lines.push(`- Allocation witness: ${report.allocationProtocol}.`, "");
  if (report.hiresCopyProtocol) lines.push(`- ${report.hiresCopyProtocol}.`, "");
  if (report.performanceProtocol) lines.push(`- Performance protocol: ${report.performanceProtocol}; results remain separate from output evidence.`, "");
  // SW-7285: name each arm's weights when the two catalogs install different snapshots of one tier.
  for (const route of (report.kind === KREA_SUITE ? report.routes ?? [] : []).filter((item) => item.rows?.weights && item.rows.weights.base !== item.rows.weights.head)) {
    lines.push(`- ${route.id}: the baseline arm loads \`${route.rows.weights.base}\` and the candidate arm \`${route.rows.weights.head}\` (the Candle GGML twin, a lossless Q4_1 conversion of the same MLX q4 weights). Both snapshots are staged in the attempt hub.`, "");
  }
  if (report.kind === KREA_SUITE && report.staging) lines.push(`- Exact asset inventory: ${report.staging.files.length} files, ${gib(report.staging.bytes)}. ${report.staging.stagedFileCount ? "Digest-verified in the attempt-owned hub." : "Metadata pricing only."}`, "");
  if (report.fatal) lines.push(`**Fatal:** ${report.fatal}`, "");
  lines.push("| route | model | status | verdict | base#1 time | head time | base#2 time | base#1 mem | head mem | notes |", "|---|---|---|---|---|---|---|---|---|---|");
  for (const route of report.routes) {
    const run = (label) => route.runs?.find((item) => item.label === label);
    const time = (label) => secs(run(label)?.timing?.enqueueToCompleteSeconds), mem = (label) => memoryCell(run(label)?.memory);
    lines.push(`| ${route.id} | ${route.model}${route.tier ? ` (${route.tier}${route.tierCandidates ? ", untiered request" : ""})` : ""} | ${route.status} | ${route.verdict ?? (route.status === "not_run" ? "not_run" : "–")} | ${time("base#1")} | ${time("head")} | ${time("base#2")} | ${mem("base#1")} | ${mem("head")} | ${[route.skipReason ?? route.verdictReason ?? "", ...(route.presenceNotes ?? [])].filter(Boolean).join("; ").replace(/\|/g, "/").slice(0, 400)} |`);
  }
  for (const route of report.routes.filter((item) => item.comparison || item.runs?.length)) {
    lines.push("", `## ${route.id}`, "", `- hub: ${route.hub}`, `- request sha256: ${route.request.sha256}`);
    for (const runRecord of route.runs ?? []) lines.push(`- ${runRecord.label}: ${runRecord.status}; content ${runRecord.output?.content?.method ?? "-"} ${runRecord.output?.content?.sha256 ?? "-"}${runRecord.output?.content?.decoderError ? ` (${String(runRecord.output.content.decoderError).slice(0, 160)})` : ""}; file ${runRecord.output?.fileSha256 ?? "-"}; load ${secs(runRecord.timing?.loadSeconds)}, observed generating-stage interval ${secs(runRecord.timing?.generatingStagePollIntervalSeconds ?? runRecord.timing?.denoiseSeconds)}; startup ${secs(runRecord.timing?.startupSeconds)}; claim ${secs(runRecord.timing?.claimSeconds)}${runRecord.error ? `; error: ${runRecord.error}` : ""}${runRecord.diagnostics?.processes?.worker ? `; worker ${runRecord.diagnostics.processes.worker.alive ? "alive" : `exited code ${runRecord.diagnostics.processes.worker.exitCode} signal ${runRecord.diagnostics.processes.worker.signal}`} (stdin ${runRecord.diagnostics.processes.worker.stdin})` : ""}${Array.isArray(runRecord.diagnostics?.workersResponse) ? `; /workers: ${runRecord.diagnostics.workersResponse.map((row) => `${row.id}=${row.status}`).join(", ").slice(0, 300)}` : ""}${runRecord.diagnostics?.lastJob ? `; last job ${runRecord.diagnostics.lastJob.status}/${runRecord.diagnostics.lastJob.stage}${runRecord.diagnostics.lastJob.message ? ` "${String(runRecord.diagnostics.lastJob.message).slice(0, 200)}"` : ""}${runRecord.diagnostics.lastJob.reasons ? ` reasons ${JSON.stringify(runRecord.diagnostics.lastJob.reasons).slice(0, 300)}` : ""}` : ""}`);
    for (const run of route.runs ?? []) {
      if (run.workerObservations) lines.push(`- ${run.label} worker total ${run.workerObservations.workerTotalMs} ms, step-progress interval ${run.workerObservations.progressSampleIntervalMs} ms, worker peak ${run.workerObservations.workerPeakMemoryBytes ?? "unavailable"} bytes`);
    }
    if (ROUTES[route.id]?.scailCandidate) {
      lines.push(`- Candidate witness: ${route.verdictReason ?? route.skipReason ?? route.status}`);
      continue;
    }
    const diff = route.comparison?.payloadIdentityDiff;
    lines.push(`- payload identity diff (base#1 vs head): ${diff?.count ?? 0} field(s)`);
    for (const entry of (diff?.entries ?? []).slice(0, 40)) lines.push(`  - \`${entry.path}\`: base ${entry.base} → head ${entry.head}`);
    if (route.allocationWitness) lines.push(`- Allocation witness: ${route.allocationWitness.status}. See the candidate receipt in report.json.`);
    if (route.performanceComparison) lines.push(`- PERF-1/2: ${route.performanceComparison.status}. ${route.performanceComparison.reason ?? "See six ordered pairs and domain verdicts in report.json."}`);
    if (route.comparison?.observedPerformance && !report.performanceProtocol) {
      const { base, head } = route.comparison.observedPerformance;
      lines.push(`- Worker sampleMs per observed step: ${base.secondsPerObservedStep.toFixed(3)} s base, ${head.secondsPerObservedStep.toFixed(3)} s head. ${base.method}. Paired observations only.`, `- Observed memory: ${memoryCell(base.memory)} base, ${memoryCell(head.memory)} head.`);
    }
    if (route.comparison?.numericDifference) lines.push(`- numeric difference (${route.comparison.numericDifferenceOf}): ${JSON.stringify(route.comparison.numericDifference)}`);
    if (route.comparison?.productPixelDifference) lines.push(`- Decoded channel differences between base#1 and head: ${JSON.stringify(route.comparison.productPixelDifference)}`);
    if (route.hubMutation?.changed) {
      const attribution = hubMutationAttribution(route);
      lines.push(attribution === "base_only"
        ? `- **hub mutation during the BASE run only (does not fail this comparison)**: ${route.hubMutation.diff.count} change(s) in the model hub; full listing in report.json. First: ${JSON.stringify(route.hubMutation.diff.entries.slice(0, 3))}`
        : `- **hub mutation (${attribution}; fails this comparison)**: ${route.hubMutation.diff.count} change(s); full listing in report.json. First: ${JSON.stringify(route.hubMutation.diff.entries.slice(0, 5))}`);
    }
    for (const runRecord of (route.runs ?? []).filter((item) => item.hubMutation?.changed)) lines.push(`- hub mutation during ${runRecord.label} (${runRecord.side}): ${runRecord.hubMutation.diff.count} change(s), e.g. ${JSON.stringify(runRecord.hubMutation.diff.entries.slice(0, 6))}`);
  }
  return lines.join("\n") + "\n";
}

// ---- side identity, preflight -------------------------------------------------------------------
async function gitWithEnv(env, cwd, ...args) { return (await execFile("git", args, { cwd, env, timeout: 60_000, maxBuffer: 16 * 1024 * 1024 })).stdout.trim(); }
const git = (...args) => gitWithEnv(undefined, ...args);
export function pmetalSource(lock) { return /name = "pmetal-mlx-sys"\nversion = "[^"]+"\nsource = "([^"]+)"/.exec(lock.replace(/\r\n/g, "\n"))?.[1] ?? null; }
async function sideIdentity(label, dir, sha) {
  const head = await git(dir, "rev-parse", "HEAD"), dirty = await git(dir, "status", "--porcelain");
  fact(head === sha, `${label} checkout ${dir} is at ${head}, expected ${sha}`);
  fact(dirty === "", `${label} checkout ${dir} is not clean`);
  const lock = await readFile(path.join(dir, "Cargo.lock"), "utf8");
  return { sha, checkout: dir, inferencePin: lockedInferenceRevision(lock), lockSha256: sha256(lock), pmetalSource: pmetalSource(lock) };
}
async function tool(command, args) { try { const { stdout, stderr } = await execFile(command, args, { timeout: 20_000, windowsHide: true }); return { available: true, version: `${stdout}${stderr}`.split(/\r?\n/)[0].slice(0, 200) }; } catch (error) { return { available: false, error: error.message.slice(0, 200) }; } }
async function freeBytes(dir) { try { const fs = await statfs(dir, { bigint: true }); return Number(fs.bavail * fs.bsize); } catch { return null; } }

// Match the worker's hardware identity in video_admission/scail2.rs on the leased device.
export async function scailHostIdentity(backend, env, run = execFile) {
  const mlx = backend === "mlx";
  const [command, args] = mlx ? ["/usr/sbin/sysctl", ["-n", "machdep.cpu.brand_string", "kern.osproductversion"]]
    : [nvidiaSmiPath(env, "win32"), [`--id=${env.TIER2_AB_PHYSICAL_GPU ?? CUDA_PHYSICAL_GPU}`, "--query-gpu=name,driver_version,memory.total,uuid", "--format=csv,noheader,nounits"]];
  const { stdout } = await run(command, args, { timeout: 3_000, windowsHide: true });
  const fields = stdout.trim().split(mlx ? /\r?\n/ : ",").map((s) => s.trim());
  fact(fields.length === (mlx ? 2 : 4) && fields.every((s) => s && !/[,\r\n]/.test(s))
    && (mlx || (/^[1-9]\d*$/.test(fields[2]) && Number.isSafeInteger(Number(fields[2])))), "SCAIL device and runtime identity unavailable");
  const identity = { device: fields[0], runtime: fields[1] };
  if (mlx) {
    fact(meetsMacosMinimum(identity.runtime), `SCAIL requires macOS ${MACOS_MINIMUM_PRODUCT_VERSION} or later; this Mac reports macOS ${identity.runtime}`);
    return identity;
  }
  // The worker matches the CUDA class (model, total memory, driver); the adapter is provenance.
  identity.deviceTotalMib = Number(fields[2]);
  const script = fileURLToPath(new URL("./ci/windows_cuda_metadata.py", import.meta.url));
  const probe = await run("python", ["-I", script, "--wddm-adapter"], { timeout: 10_000, windowsHide: true, env });
  const packet = JSON.parse(probe.stdout), [adapter] = packet.devices;
  fact(packet.context_created === false && packet.devices.length === 1 && adapter.ordinal === 0
    && adapter.uuid === fields[3] && /^GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/.test(adapter.uuid)
    && /^luid_0x[0-9a-f]{8}_0x[0-9a-f]{8}$/.test(adapter.luid) && adapter.luid !== "luid_0x00000000_0x00000000"
    && Number.isInteger(adapter.node_mask) && adapter.node_mask > 0 && adapter.node_mask <= 2 ** 31
    && (adapter.node_mask & (adapter.node_mask - 1)) === 0, "SCAIL logical CUDA 0 and selected physical adapter differ");
  return { ...identity, captureAdapter: { cuda_uuid: adapter.uuid, luid: adapter.luid, node_mask: adapter.node_mask } };
}

async function readKreaLinkedSourceBuild(cfg) {
  const binding = await bindKreaLinkedSourceBuild(cfg.baseDir, cfg.headDir, cfg.repairDir, {
    windowsRawRoutingRevision: cfg.backend === "cuda" && !cfg.allocation ? cfg.headSha : undefined,
  });
  const [checkout, revision] = await Promise.all([
    git(binding.repair, "rev-parse", "--show-toplevel"),
    git(binding.repair, "rev-parse", "HEAD"),
  ]);
  fact(await realpath(checkout) === binding.repair && revision === KREA_LINKED_SOURCE_REPAIR_REVISION,
    "Krea repair checkout does not match the reviewed revision");
  return binding;
}

async function preflight(env, cfg, report, signal) {
  const platform = process.platform;
  validateAcceptancePlatform(cfg.backend, env);
  if (cfg.backend === "cuda") for (const key of ["CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "SCENEWORKS_GPU_ID"]) fact(env[key] === cfg.physicalGpu, `${key} must match physical GPU${cfg.physicalGpu}`);
  if (cfg.backend === "cuda") fact(env.CUDA_DEVICE_ORDER === "PCI_BUS_ID", "CUDA_DEVICE_ORDER=PCI_BUS_ID required");
  report.base = { ...report.base, ...(await sideIdentity("base", cfg.baseDir, cfg.baseSha)) };
  report.head = { ...report.head, ...(await sideIdentity("head", cfg.headDir, cfg.headSha)) };
  if (cfg.krea) {
    if (cfg.hiresCopy) {
      assertHiresCopyPins(report.base.sha, report.head.sha, report.head.inferencePin);
      fact(report.base.inferencePin === HIRES_COPY_ENGINE, "Hires copy base inference pin differs");
    } else assertKreaPins(report.base.sha, report.base.inferencePin, report.head.sha, report.head.inferencePin);
    fact(report.head.inferencePin === cfg.inferenceSha, "candidate checkout does not source-pin the requested inference SHA");
    const projector = appleRawProjectorReceipt(cfg.routes);
    if (projector) {
      assert.equal(report.base.inferencePin, projector.inferenceRevision, "Apple Raw projector repair requires the frozen inference pin");
      report.base.kreaAppleRawProjector = projector;
    }
    if (cfg.repairDir) {
      const binding = await readKreaLinkedSourceBuild(cfg);
      if (env.GITHUB_ACTIONS === "true") {
        const workspace = await realpath(env.GITHUB_WORKSPACE);
        fact(binding.base === path.join(workspace, "tier2-ab-base"), "Krea source repair requires the attempt-owned workflow baseline checkout");
        fact(binding.repair === path.join(workspace, KREA_LINKED_SOURCE_REPAIR_CHECKOUT), "Krea source repair requires the attempt-owned sparse checkout");
      }
      report.kreaLinkedSourceBuild = binding.receipt;
    }
    for (const side of cfg.allocation ? [report.head] : [report.base, report.head]) {
      const manifests = ["Cargo.toml", "crates/sceneworks-core/Cargo.toml", "crates/sceneworks-worker/Cargo.toml"];
      const contents = await Promise.all(manifests.map((file) => readFile(path.join(side.checkout, file), "utf8")));
      assertPins(contents, await readFile(path.join(side.checkout, "Cargo.lock"), "utf8"), side.inferencePin);
      if (cfg.perf || cfg.allocation || cfg.nativeProgress) {
        const { sourceSha256, overlaySha256 } = await bindKreaSamplerOverlay(await readFile(path.join(side.checkout, SAMPLER_SOURCE_FILE)), side.sha === cfg.baseSha ? "base" : "head", cfg);
        side.samplerOverlay = { sourceSha256, overlaySha256 };
        if (cfg.hiresCopy) {
          const source = await readFile(path.join(side.checkout, HIRES_COPY_SOURCE_FILE));
          const { sourceSha256, overlaySha256 } = bindHiresCopyOverlay(source, side.sha === cfg.baseSha ? "base" : "head");
          side.hiresCopyOverlay = { sourceSha256, overlaySha256 };
        }
      }
    }
  } else if (cfg.inferenceSha) for (const side of [report.base, report.head]) fact(side.inferencePin === cfg.inferenceSha, `inference pin ${side.inferencePin} differs from the requested ${cfg.inferenceSha}`);
  if (cfg.backend === "mlx") fact(report.base.pmetalSource && report.base.pmetalSource === report.head.pmetalSource, "base and head must pin the same pmetal-mlx-sys revision (one prebuilt MLX serves both builds)");
  const ffmpeg = env.SCENEWORKS_FFMPEG || "ffmpeg";
  report.tools = { ffmpeg: { command: ffmpeg, ...(await tool(ffmpeg, ["-version"])) }, ffprobe: { command: ffprobePath(ffmpeg), ...(await tool(ffprobePath(ffmpeg), ["-version"])) }, git: await tool("git", ["--version"]) };
  if (cfg.backend === "mlx") report.tools.python312 = await tool("python3.12", ["--version"]);
  if (cfg.backend === "cuda") {
    report.tools.nvidiaSmi = await tool(nvidiaSmiPath(env), ["-i", cfg.physicalGpu, "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader"]); fact(report.tools.nvidiaSmi.available, `nvidia-smi cannot query physical GPU${cfg.physicalGpu}`);
    // Every GPU's identity, so one preflight answers which card the lease and the worker use.
    try {
      const smi = nvidiaSmiPath(env);
      const csv = (await execFile(smi, ["--query-gpu=index,uuid,pci.bus_id,name", "--format=csv,noheader"], { timeout: 30_000, windowsHide: true })).stdout;
      const xml = (await execFile(smi, ["-q", "-x"], { timeout: 30_000, windowsHide: true, maxBuffer: 64 * 1024 * 1024 })).stdout;
      report.gpus = gpuInventory(csv, xml);
      report.gpuBinding = { leasedPhysicalIndex: cfg.physicalGpu, cudaVisibleDevices: env.CUDA_VISIBLE_DEVICES, cudaDeviceOrder: env.CUDA_DEVICE_ORDER, note: `CUDA_VISIBLE_DEVICES=${cfg.physicalGpu} exposes the leased PCI_BUS_ID device as worker ordinal 0`, policy: env.TIER2_AB_GPU_POLICY || "strict-idle" };
    } catch (error) { report.gpus = { error: error.message.slice(0, 300) }; }
    if (cfg.physicalGpu === "0") {
      const gpu = Array.isArray(report.gpus) && report.gpus.find((row) => row.index === 0);
      fact(gpu?.uuid === FEATURE_GPU0_UUID && gpu.pciBusId.toUpperCase() === "00000000:21:00.0",
        "physical index 0 does not identify the authorized GPU0 PCI address and UUID");
    }
  }
  if (cfg.backend === "mlx") fact(report.tools.python312.available, "python3.12 is required by the shared Metal execution lock");
  await mkdir(cfg.work, { recursive: true });
  report.disk = { workFreeBytes: await freeBytes(cfg.work), note: "statfs available bytes; macOS purgeable space is not included" };
  fact(report.disk.workFreeBytes === null || report.disk.workFreeBytes >= 20 * GIB, `only ${gib(report.disk.workFreeBytes)} free for the shared build target and evidence; at least 20 GiB required`);
  const [baseCatalog, headCatalog] = await Promise.all([readCatalog(cfg.baseDir), readCatalog(cfg.headDir)]);
  // Prefer head's checked-in inventory for presence checks. Staging verifies each route's pins separately.
  const headEvidence = await readPatternEvidence(cfg.headDir);
  const evidence = headEvidence.size ? headEvidence : await readPatternEvidence(cfg.baseDir);
  report.presenceBasis = evidence.size ? `config/download-pattern-evidence.json (${evidence.size} pinned revisions) for wildcard selectors; heuristic otherwise` : "heuristic only (no download-pattern evidence in either checkout)";
  report.routes = await planRoutes({ routes: cfg.routes, hubs: cfg.hubs, baseCatalog, headCatalog, platform, evidence });
  if (cfg.routes.some((route) => route.scailCandidate)) {
    const standalone = cfg.routes.length === 1 && cfg.routes[0].refuse;
    const authenticate = standalone || cfg.backend === "cuda";
    const index = await readFile(path.join(cfg.headDir, "config/scail2-plural-memory.json"));
    let host, packageDigests;
    if (authenticate) {
      const approvals = await readFile(path.join(cfg.headDir, "crates/sceneworks-worker/src/video_admission/scail2/evidence.rs"), "utf8");
      packageDigests = scailPackageDigests(index, approvals);
      host = await scailHostIdentity(cfg.backend, env);
    }
    const evidence = scailFitEvidence(JSON.parse(index), cfg.backend, { host: host && { ...host, env } });
    for (const item of report.routes.filter((r) => ROUTES[r.id].scailCandidate)) item.nativeFitEvidence = evidence;
    if (standalone) report.routes[0].packagedRefusal = { ...host, ...packageDigests, capBytes: scailPackagedRefusalCapBytes(evidence) };
  }
  if (cfg.routes.some((route) => route.wanA14b || route.scailCandidate)) {
    report.sourceMetadata = "Each fresh API data directory builds its trusted source ledger from the public Hugging Face tree at `https://huggingface.co/api/models/{repo}/tree/{revision}` for the exact selected revision. The worker verifies cached files against the ledger. These metadata requests require HTTPS access and use no credentials.";
    fact(report.tools.ffmpeg.available && report.tools.ffprobe.available, "the selected product witness requires ffmpeg and ffprobe for decoded output evidence");
  }
  if (cfg.krea) {
    const inventory = kreaAssetInventory(evidence, cfg.routes);
    const stageReceipt = path.join(cfg.work, "scratch", "krea-stage.json");
    if (["preflight", "stage"].includes(report.mode)) {
      report.staging = await priceKreaAssets(inventory, signal);
      fact(report.routes.every((route) => route.rows?.required?.length), "Krea public catalog no longer provides the exact proof routes");
      if (report.mode === "stage") {
        report.stagingTransfers = [];
        report.staging = await stageKreaAssets(cfg.hubs[0], report.staging, signal, {
          cacheHub: cfg.kreaCacheHub,
          progress(entry) {
            report.stagingTransfers.push(entry);
            progress({ phase: "krea_asset_stage", ...entry });
          },
        });
        await writeFile(stageReceipt, JSON.stringify(report.staging) + "\n", { flag: "wx" });
        report.routes = await planRoutes({ routes: cfg.routes, hubs: cfg.hubs, baseCatalog, headCatalog, platform, evidence });
      }
    } else {
      report.staging = JSON.parse(await readFile(stageReceipt, "utf8"));
      await assertStagedKreaAssets(cfg.hubs[0], report.staging, inventory);
    }
    if (report.mode !== "preflight") fact(report.routes.every((route) => route.status === "ready"), "all selected pinned Krea cases must be eligible to run");
  }
  for (const route of report.routes.filter((item) => item.kind === "video" && item.status === "ready")) {
    if (!report.tools.ffmpeg.available) route.note = "ffmpeg unavailable: fidelity falls back to file bytes and the worker cannot mux video";
    else if (!report.tools.ffprobe.available) route.note = "ffprobe unavailable: video fidelity falls back to file bytes (no stream geometry/timing)";
  }
}

// Product admission includes q4/.gitattributes where the pinned revision has it. The catalog
// walk excludes dotfiles, so pass exact filenames to the CLI and keep its cache/resume semantics.
// Compared CUDA Wan routes require matching inventories from both checkouts.
async function literalDownloadArgs(row, hub, { head: headEvidence, base: baseEvidence }, fs) {
  const segmenter = row.repo === SAM3.repo;
  fact(segmenter ? row.revision === SAM3.revision && JSON.stringify(row.files) === JSON.stringify(Object.keys(SAM3.files))
    : row.variant === "q4" && row.files.length === 1 && row.files[0] === "q4/*", "staging requires the exact selected manifest row");
  const key = `${row.repo}@${row.revision}`;
  const members = (listing) => row.files.flatMap((selector) => expandSelector(selector, listing.get(key) ?? [])).sort();
  const head = members(headEvidence);
  fact(head.length && (baseEvidence === null || JSON.stringify(members(baseEvidence)) === JSON.stringify(head)),
    `missing or divergent pinned q4 file listings for ${key}`);
  if (segmenter || row.repo === scailSource("mlx").repo || row.repo === scailSource("cuda").repo) {
    const expected = segmenter ? Object.keys(SAM3.files).sort() : scailMembers;
    fact(JSON.stringify(head) === JSON.stringify(expected), `incomplete or unrecognized product file listing for ${key}`);
  }
  fact(head.every((file) => file.split("/").every((part) => /^[A-Za-z0-9_.-]+$/.test(part) && part !== "." && part !== "..")),
    `invalid q4 snapshot member in ${key}`);
  const snapshot = snapshotDir(hub, row.repo, row.revision);
  const missing = (await Promise.all(row.files.map((selector) => selectorProblems(snapshot, selector, { fs, evidenceFiles: head })))).flat();
  for (const file of missing) {
    // A partial or dangling destination is evidence of a damaged cache. Never overwrite it.
    try { await fs.lstat(path.join(snapshot, ...file.split("/"))); }
    catch (error) { if (error.code === "ENOENT") continue; throw error; }
    throw new Error(`refusing to overwrite an existing unusable Wan snapshot member: ${key}/${file}`);
  }
  return missing.length ? [["download", row.repo, ...missing, "--revision", row.revision, "--cache-dir", hub]] : [];
}

// Stage once before either compared binary starts, using the catalog campaign's HF CLI and its
// manifest-pinned per-selector downloads. HF_HUB_OFFLINE restricts the Hugging Face client.
// Production admission separately fetches the pinned repository file metadata over HTTPS
// into each fresh API data directory, using its empty credentials directory.
export async function stageWanSnapshots(env, cfg, report, signal, runDownload = null, fs = { stat, lstat }) {
  fact(cfg.routes.length && cfg.routes.every((route) => (route.wanA14b || route.scailCandidate) && route.backend === cfg.backend), "staging requires explicit Wan A14B or SCAIL-2 routes");
  const { firstAvailableHfCli, hfDownloadArgvs } = await import("./measure-memory-catalog.mjs");
  const downloadEnv = { ...scrubSecrets(env), HF_ENDPOINT: "https://huggingface.co", HF_HUB_OFFLINE: "0", HF_HUB_DISABLE_IMPLICIT_TOKEN: "1" };
  const needed = new Map();
  const [baseEvidence, headEvidence] = await Promise.all([
    cfg.backend === "cuda" && cfg.routes.some((route) => route.wanA14b) ? readPatternEvidence(cfg.baseDir) : null,
    cfg.backend === "cuda" || cfg.routes.some((route) => route.scailCandidate) ? readPatternEvidence(cfg.headDir) : null,
  ]);
  for (const route of report.routes) {
    const candidateOnly = ROUTES[route.id].scailCandidate;
    if (route.status === "ready" && cfg.backend === "mlx" && !candidateOnly) continue;
    fact(route.presence?.length && route.rows?.required, `cannot stage ${route.id}: ${route.skipReason}`);
    for (const row of route.rows.required) {
      fact(SHA.test(row.revision) && row.files.length > 0, "staging requires pinned files");
      const hub = route.hub ?? cfg.hubs[0];
      const commands = cfg.backend === "cuda" || candidateOnly
        ? await literalDownloadArgs(row, hub, { head: headEvidence, base: candidateOnly ? null : baseEvidence }, fs)
        : hfDownloadArgvs({ repo: row.repo, revision: row.revision, include: row.files }, hub);
      for (const args of commands) {
        needed.set(JSON.stringify(args), args);
      }
    }
  }
  if (!needed.size) return;
  const cli = runDownload ? null : await firstAvailableHfCli({ env: downloadEnv });
  fact(runDownload || cli, "Hugging Face CLI missing for Wan snapshot staging");
  for (const args of needed.values()) {
    progress({ phase: "stage_wan_snapshot", repo: args[1], revision: args[args.indexOf("--revision") + 1] });
    if (runDownload) await runDownload(args);
    else await execFile(cli, args, { env: downloadEnv, signal, timeout: 60 * 60_000, maxBuffer: 16 * 1024 * 1024 });
  }
}

// ---- build --------------------------------------------------------------------------------------
async function runLogged(command, args, { cwd, env, log }) {
  const handle = await open(log, "w");
  try {
    const child = spawn(command, args, { cwd, env, stdio: ["ignore", handle.fd, handle.fd], windowsHide: true });
    const result = await new Promise((resolve) => { child.once("error", (error) => resolve({ code: null, error: error.message })); child.once("exit", (code, signal) => resolve({ code, signal })); });
    return result;
  } finally { await handle.close(); }
}
async function tail(file, bytes = 8000) {
  let handle;
  try {
    handle = await open(file, "r");
    const { size } = await handle.stat();
    const length = Math.min(size, bytes);
    const buffer = Buffer.alloc(length);
    const { bytesRead } = await handle.read(buffer, 0, length, size - length);
    return buffer.subarray(0, bytesRead).toString("utf8");
  } catch { return ""; }
  finally { await handle?.close().catch(() => {}); }
}
function runSides(cfg) {
  return cfg.allocation || cfg.routes.every((route) => route.scailCandidate) ? ["head"] : ["base", "head"];
}
export function workspaceMemberPackageNames(metadata) {
  const packages = Array.isArray(metadata?.packages) ? metadata.packages : [];
  const names = [...new Set(packages.map((pkg) => pkg?.name).filter((name) => typeof name === "string" && name.trim()))].sort();
  fact(names.length > 0, "workspace metadata must list at least one member package");
  return names;
}
export function sharedTargetWorkspaceCleanArgs(packageNames) {
  fact(Array.isArray(packageNames) && packageNames.length > 0, "workspace package list must be non-empty");
  return ["clean", "--release", "--locked", ...packageNames.flatMap((name) => ["-p", name])];
}
async function build(env, cfg, report) {
  const scratch = path.join(cfg.work, "scratch"), evidence = path.join(cfg.work, "evidence");
  await mkdir(scratch, { recursive: true }); await mkdir(evidence, { recursive: true });
  const exe = process.platform === "win32" ? "sceneworks-rust-api.exe" : "sceneworks-rust-api";
  const built = {};
  const linkedSourceBuild = cfg.repairDir ? await readKreaLinkedSourceBuild(cfg) : null;
  if (linkedSourceBuild) assert.deepEqual(linkedSourceBuild.receipt, report.kreaLinkedSourceBuild);
  // Base first, then head, each in its checkout's dev-host build slot. A slot is reused, and may
  // last have built another checkout of this workspace, so head still cleans the SceneWorks
  // workspace packages: Cargo must never reuse a newer-mtime `.rlib` built from other sources.
  // External/inference dependency units stay warm. Each binary (plus loose native libraries) is
  // copied out before the next build.
  for (const label of runSides(cfg)) {
    const [dir, sha] = label === "head" ? [cfg.headDir, cfg.headSha] : [cfg.baseDir, cfg.baseSha];
    const args = ["build", "--release", "--locked", "-p", "sceneworks-rust-api", "--message-format=json-render-diagnostics", ...(cfg.backend === "cuda" ? ["--features", "backend-candle", "--bin", "sceneworks-rust-api"] : [])];
    const log = path.join(scratch, `build-${label}.jsonl`), started = Date.now();
    // Build scripts of the compared commits run here: they get no credential the runner may hold.
    // Each checkout builds into its own dev-host build slot (else cargo's default build folder).
    let cargoEnv = cargoBuildEnv(dir, { env: scrubSecrets(env), windowsTarget: path.join(scratch, "target") }); // dev-host: allow-path Windows folder until SW-7254
    const target = cargoTargetDir(dir, { env: cargoEnv });
    if (label === "head" && built.base) {
      const { stdout } = await execFile("cargo", ["metadata", "--locked", "--no-deps", "--format-version", "1"], {
        cwd: dir, env: cargoEnv, timeout: 5 * 60_000, maxBuffer: 64 * 1024 ** 2,
      });
      const cleanArgs = sharedTargetWorkspaceCleanArgs(workspaceMemberPackageNames(JSON.parse(stdout)));
      const clean = await runLogged("cargo", cleanArgs, { cwd: dir, env: cargoEnv, log: path.join(scratch, `clean-${label}.log`) });
      if (clean.code !== 0) {
        await writeFile(path.join(evidence, `clean-${label}.tail.log`), await tail(path.join(scratch, `clean-${label}.log`), 64_000));
        throw new Error(`${label} workspace clean failed (${JSON.stringify(clean)}); see clean-${label}.tail.log`);
      }
    }
    let projector, projectorGit;
    if (label === "base" && report.base.kreaAppleRawProjector) {
      // Keep the locked Git source and its exact package identities. Cargo owns the private checkout.
      cargoEnv = await appleRawBaselineCargoEnv(cargoEnv);
      cargoEnv.CARGO_HOME = await mkdtemp(path.join(await realpath(scratch), "krea-apple-base-cargo-"));
      projectorGit = (...args) => gitWithEnv(cargoEnv, ...args);
      const { stdout } = await execFile("cargo", ["metadata", "--locked", "--format-version", "1", "--filter-platform", "aarch64-apple-darwin"], {
        cwd: dir, env: cargoEnv, timeout: 10 * 60_000, maxBuffer: 64 * 1024 ** 2,
      });
      projector = await bindKreaAppleRawProjector(cargoEnv.CARGO_HOME, JSON.parse(stdout), projectorGit);
      assert.deepEqual(projector.receipt, report.base.kreaAppleRawProjector);
    }
    const compile = async () => {
      const cargo = () => runLogged("cargo", args, { cwd: dir, env: cargoEnv, log });
      if (!cfg.perf && !cfg.allocation && !cfg.nativeProgress) return cargo();
      const file = path.join(dir, SAMPLER_SOURCE_FILE);
      const original = await readFile(file);
      const overlay = await bindKreaSamplerOverlay(original, label, cfg);
      assert.deepEqual(report[label].samplerOverlay, { sourceSha256: overlay.sourceSha256, overlaySha256: overlay.overlaySha256 });
      const sourceFile = path.join(dir, HIRES_COPY_SOURCE_FILE);
      const sourceOriginal = cfg.hiresCopy ? await readFile(sourceFile) : null;
      const sourceOverlay = sourceOriginal ? bindHiresCopyOverlay(sourceOriginal, label) : null;
      if (sourceOverlay) assert.deepEqual(report[label].hiresCopyOverlay, { sourceSha256: sourceOverlay.sourceSha256, overlaySha256: sourceOverlay.overlaySha256 });
      try {
        await writeFile(file, overlay.content);
        if (sourceOverlay) await writeFile(sourceFile, sourceOverlay.content);
        return await cargo();
      } finally {
        await writeFile(file, original);
        if (sourceOriginal) await writeFile(sourceFile, sourceOriginal);
      }
    };
    const compileApp = () => label === "base" && linkedSourceBuild
      ? withKreaLinkedSourceBuild(linkedSourceBuild, compile)
      : compile();
    const result = projector ? await withKreaAppleRawProjector(projector, compileApp, log) : await compileApp();
    if (result.code !== 0) { await writeFile(path.join(evidence, `build-${label}.tail.log`), await tail(log, 64_000)); throw new Error(`${label} release build failed (${JSON.stringify(result)}); see build-${label}.tail.log`); }
    fact(await git(dir, "status", "--porcelain") === "" && await git(dir, "rev-parse", "HEAD") === sha, `${label} build changed its checkout`);
    if (projector) {
      fact(await projectorGit(projector.base, "status", "--porcelain", "--untracked-files=no") === "" &&
        await projectorGit(projector.base, "rev-parse", "HEAD") === projector.receipt.inferenceRevision, "Apple Krea build changed its frozen inference checkout");
    }
    let metallib = null;
    if (cfg.backend === "mlx") {
      const native = await bindMetallib({ messages: log, lockFile: path.join(dir, "Cargo.lock"), targetRoot: target, temporaryRoot: scratch, consumer: "app", explicitOverride: env.PMETAL_METALLIB_PATH ?? "", explicitNativeDirectory: env.PMETAL_MLX_PREBUILT_DIR ?? "" });
      metallib = { path: native.path, sha256: native.sha256 };
    }
    const bin = path.join(scratch, "bin", label); await mkdir(bin, { recursive: true });
    for (const entry of await readdir(path.join(target, "release"), { withFileTypes: true })) if (entry.isFile() && (entry.name === exe || /\.(dll|dylib|so)$/i.test(entry.name))) await copyFile(path.join(target, "release", entry.name), path.join(bin, entry.name));
    const binary = path.join(bin, exe);
    built[label] = { binary, binarySha256: await fileSha256(binary), samplerOverlay: report[label].samplerOverlay ?? null,
      ...(projector && { kreaAppleRawProjector: projector.receipt }), metallib, buildSeconds: (Date.now() - started) / 1000 };
    report[label] = { ...report[label], binarySha256: built[label].binarySha256, buildSeconds: built[label].buildSeconds, metallibSha256: metallib?.sha256 ?? null };
  }
  if (linkedSourceBuild) {
    const restored = await readKreaLinkedSourceBuild(cfg);
    assert.deepEqual(restored.receipt, linkedSourceBuild.receipt, "Krea source repair changed a checkout");
  }
  await writeFile(path.join(scratch, "build.json"), JSON.stringify({ baseSha: cfg.baseSha, headSha: cfg.headSha, backend: cfg.backend, perf: cfg.perf, allocation: cfg.allocation, kreaLinkedSourceBuild: report.kreaLinkedSourceBuild, built }, null, 2) + "\n");
  return built;
}

// ---- one run: fresh state, fresh API + worker, one project, one job ------------------------------
export async function hubFingerprint(hub, repos) {
  const list = async (dir) => { try { return (await readdir(dir, { withFileTypes: true })).map((entry) => entry.name).sort(); } catch { return null; } };
  const mtime = async (target) => { try { return (await stat(target)).mtimeMs; } catch { return null; } };
  const out = { root: { entries: await list(hub), mtime: await mtime(hub) }, hfHome: { entries: await list(path.dirname(hub)) }, repos: {} };
  for (const { repo, revision } of repos) {
    const dir = path.join(hub, `models--${repo.replace("/", "--")}`), snap = path.join(dir, "snapshots", revision);
    // Every directory under the snapshot (bounded depth), with its own mtime and listing, and each
    // entry's lstat mtime/ctime (a link is not followed), so a re-created entry is visible too.
    const nested = {};
    const walk = async (dir, rel, depth) => {
      let entries; try { entries = await readdir(dir, { withFileTypes: true }); } catch { nested[rel || "."] = null; return; }
      nested[rel || "."] = { mtime: await mtime(dir), entries: entries.map((entry) => entry.name).sort() };
      for (const entry of entries) {
        const child = path.join(dir, entry.name), childRel = rel ? `${rel}/${entry.name}` : entry.name;
        if (entry.isDirectory() && depth < 4) await walk(child, childRel, depth + 1);
        else {
          try {
            const info = await lstat(child);
            const record = { mtime: info.mtimeMs, ctime: info.ctimeMs, link: info.isSymbolicLink(), nlink: info.nlink, size: info.size };
            // A link's own stat cannot see the blob it points at being rewritten in place, so the
            // referenced file's metadata is recorded too (stat only, never its bytes).
            if (record.link) { try { const target = await stat(child); record.target = { size: target.size, mtime: target.mtimeMs, ctime: target.ctimeMs, nlink: target.nlink, ino: target.ino }; } catch { record.target = null; } }
            nested[`${childRel}#entry`] = record;
          } catch { nested[`${childRel}#entry`] = null; }
        }
      }
    };
    await walk(snap, "", 0);
    out.repos[`${repo}@${revision}`] = { dir: await list(dir), dirMtime: await mtime(dir), refs: await list(path.join(dir, "refs")), snapshots: await list(path.join(dir, "snapshots")), snapshot: nested, blobsMtime: await mtime(path.join(dir, "blobs")) };
  }
  return out;
}
// The worker treats stdin EOF as a graceful-shutdown request on Windows whenever
// SCENEWORKS_WORKER_CHILD=1 (worker lib.rs wait_for_process_shutdown_source, at base and head).
// A child started with stdin "ignore" reads EOF from NUL at once, latches shutdown, posts an
// Offline heartbeat right after registering and never claims; the in-process utility loops in
// the API do the same. So API and worker get a held stdin pipe, exactly like the proven Windows
// admitted-replay launcher (measure-sdxl-cuda-endpoints.mjs), and teardown closes it to request
// the graceful shutdown. stdout and stderr both go to the process's own log.
export const CHILD_STDIN = Object.freeze({ sentinel: "pipe", api: "pipe", worker: "pipe" });
export const processState = (child) => ({ pid: child.pid ?? null, alive: Boolean(child.pid) && child.exitCode === null && child.signalCode === null, exitCode: child.exitCode ?? null, signal: child.signalCode ?? null, stdin: CHILD_STDIN[child.label] ?? "ignore" });
export function childStdio(name, logFd) { return [CHILD_STDIN[name] ?? "ignore", logFd, logFd]; }
// Credentials never reach the compared API/worker processes (they run code from operator-chosen
// commits). Removes every *TOKEN*, *SECRET*, *PASSWORD*, *CREDENTIAL* and *_KEY variable, including
// HF_TOKEN, HUGGING_FACE_HUB_TOKEN and HF_HUB_TOKEN.
export const SECRET_ENV = /TOKEN|SECRET|PASSWORD|CREDENTIAL|_KEY$|^KEY$|API_KEY/i;
// Pass the host's checked ffmpeg path and timeout after buildChildEnv clears SCENEWORKS_*.
// media_process.rs resolves ffmpeg from SCENEWORKS_FFMPEG or PATH.
export const FORWARDED_SCENEWORKS_ENV = Object.freeze(["SCENEWORKS_FFMPEG", "SCENEWORKS_FFMPEG_TIMEOUT_SECONDS"]);
export function scrubSecrets(env) { return Object.fromEntries(Object.entries(env).filter(([key]) => !SECRET_ENV.test(key))); }
export function childEnvironments(env, { backend, physicalGpu = CUDA_PHYSICAL_GPU, state, hub, xet, workerId, metallib, allocation = false, pairedKreaHires = false }) {
  const weights = path.dirname(hub);
  let base = buildChildEnv(env, { state, weights, hub, xet, workerId, url: "http://127.0.0.1:0" });
  if (backend === "cuda") {
    base = { ...base, SCENEWORKS_GPU_ID: physicalGpu, SCENEWORKS_BACKEND_MLX_ENABLED: "false", SCENEWORKS_BACKEND_CANDLE_ENABLED: "true" };
    delete base.SCENEWORKS_MLX_REQUIRED; delete base.SCENEWORKS_MLX_UNSUPPORTED_MODE;
  }
  if (metallib) base.PMETAL_METALLIB_PATH = metallib;
  // No credential reaches the compared builds: every default route reads public repositories and
  // gated ones are skipped at planning, so the API and worker get no token of any kind.
  base = scrubSecrets(base);
  for (const key of FORWARDED_SCENEWORKS_ENV) if (env[key]) base[key] = env[key];
  if (pairedKreaHires) {
    // Windows treats environment names case-insensitively. Pin the exact origin used by
    // Krea staging and the companion ledger without inheriting either endpoint alias.
    for (const key of Object.keys(base)) {
      const name = key.toUpperCase();
      if (name === "SCENEWORKS_HUGGINGFACE_BASE_URL" || name === "HF_ENDPOINT") delete base[key];
    }
    base.SCENEWORKS_HUGGINGFACE_BASE_URL = KREA_HF_ORIGIN;
  }
  return { api: bindOwnedEnv(base, { state, workerId }), worker: (url) => ({ ...bindOwnedEnv(base, { state, workerId }, url), SCENEWORKS_WORKER_ONLY: "1", ...(allocation ? { SCENEWORKS_CUDA_PROOF_POOL_BYTES: String(KREA_ALLOCATION_POOL_BYTES) } : {}) }) };
}
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
// Decoded output buffers stay in memory (never serialized) for one numeric difference metric.
const decodedBuffers = new WeakMap();
const kreaImportFiles = [path.join("data", "checkpoints"), path.join("config", "manifests", "user.models.jsonc")];
async function executeRun({ env, cfg, route, plan, label, side, built, evidenceRoot, secrets, signal, previousImport, hiresLedger, effectiveCapBytes }) {
  const sideCfg = side === "base" ? { dir: cfg.baseDir, sha: cfg.baseSha } : { dir: cfg.headDir, sha: cfg.headSha };
  const slug = `${route.id}-${label.replace("#", "")}`;
  const runRoot = path.join(cfg.work, "scratch", "runs", slug), evidence = path.join(evidenceRoot, "runs", route.id, label.replace("#", ""));
  await rm(runRoot, { recursive: true, force: true }); await mkdir(runRoot, { recursive: true }); await mkdir(evidence, { recursive: true });
  const state = path.join(runRoot, "state"), xet = path.join(runRoot, "xet"), logs = path.join(runRoot, "logs");
  for (const dir of [path.join(state, "data", "projects"), path.join(state, "credentials"), xet, logs]) await mkdir(dir, { recursive: true });
  await cp(path.join(sideCfg.dir, "config"), path.join(state, "config"), { recursive: true });
  if (previousImport) for (const file of kreaImportFiles) await cp(path.join(previousImport.state, file), path.join(state, file), { recursive: true });
  const workerId = `tier2-ab-${side}-${process.pid}-${Date.now().toString(36)}`;
  const claimMinutes = cfg.claimMinutesOverride ?? route.claimMinutes;
  const record = { label, side, sha: sideCfg.sha, binarySha256: built[side].binarySha256, workerId, status: "running", phase: "starting", startedAt: new Date().toISOString(), timing: {}, memory: {}, identity: {}, watchdog: { capBytes: null, claimMinutes, timeoutMinutes: route.timeoutMinutes } };
  // run.json is rewritten at every phase transition, so a cancelled job still leaves evidence.
  const persist = () => writeFile(path.join(evidence, "run.json"), redactSensitiveText(JSON.stringify(record, null, 2) + "\n", secrets)).catch(() => {});
  const phase = async (name, fields = {}) => { record.phase = name; progress({ route: route.id, run: label, phase: name, ...fields }); await persist(); };
  const envs = childEnvironments(env, {
    backend: cfg.backend, physicalGpu: cfg.physicalGpu, state, hub: plan.hub, xet, workerId, metallib: built[side].metallib?.path,
    allocation: cfg.allocation, pairedKreaHires: Boolean(hiresLedger),
  });
  const children = [], handles = [], controller = new AbortController();
  const onAbort = () => controller.abort(signal.reason ?? new Error("A/B interrupted"));
  signal.addEventListener("abort", onAbort, { once: true });
  const posix = process.platform !== "win32";
  const launch = async (name, command, args, childEnv) => {
    const log = await open(path.join(logs, `${name}.log`), "wx"); handles.push(log);
    const child = spawn(command, args, { cwd: sideCfg.dir, env: childEnv, detached: posix && name !== "sentinel", stdio: childStdio(name, log.fd), windowsHide: true });
    child.label = name; children.push(child);
    child.done = new Promise((resolve) => { child.once("error", (error) => resolve({ error: error.message })); child.once("exit", (code, sig) => resolve({ code, signal: sig })); });
    return child;
  };
  let endpoint, apiUrl, job, accepted, events, dedicatedMemory, samplers = [], sampling = false;
  const runStarted = Date.now();
  // Outer backstop only; the claim and execution bounds below stop a run first and say why.
  const runMinutes = claimMinutes + route.timeoutMinutes + 15;
  record.watchdog.runMinutes = runMinutes;
  const deadline = runStarted + runMinutes * 60_000;
  const watchdog = (reason) => { if (!controller.signal.aborted) { record.watchdog.tripped = reason; controller.abort(new Error(`watchdog: ${reason}`)); } };
  const timer = setTimeout(() => watchdog(`per-run backstop ${runMinutes} min`), runMinutes * 60_000);
  let lastJob = null;
  const ownedProcesses = () => Object.fromEntries(children.filter((child) => child.label !== "sentinel").map((child) => [child.label, processState(child)]));
  const retainServiceLogs = async () => {
    for (const name of ["api", "worker"]) {
      const text = await tail(path.join(logs, `${name}.log`), 2 * 1024 * 1024);
      if (name === "worker" && route.proof && text) {
        record.scopePolicyEvents = kreaWorkerLogEvents(text)
          .filter(({ event, engine }) => event === "generation_memory_policy_applied" && String(engine).startsWith("krea_2"))
          .map(({ engine, strategy, scope_configured, stage_residency, stream_transformer_blocks, window_component }) => ({ engine, strategy, scope_configured, stage_residency, stream_transformer_blocks, window_component }));
      }
      const redacted = redactSensitiveText(text, secrets);
      if (record.status !== "completed" && record.status !== "refused") {
        const diagnostics = (record.diagnostics ??= {});
        const key = `${name}LogTail`;
        if (redacted || !Object.hasOwn(diagnostics, key)) diagnostics[key] = lastLines(redacted, 50);
      }
      if (redacted) await writeFile(path.join(evidence, `${name}.log`), redacted).catch((error) => {
        (record.logRetentionErrors ??= {})[name] = error.message;
      });
    }
  };
  const alive = () => { if (controller.signal.aborted) throw controller.signal.reason; };
  const wait = async (probe, seconds, what) => { const end = Math.min(Date.now() + seconds * 1000, deadline); while (Date.now() < end) { alive(); const value = await probe(); if (value) return value; await delay(500); } throw new Error(`${what} timed out`); };
  try {
    if (hiresLedger && label !== "base#1") record.companionLedger = await replayKreaCompanionLedger(hiresLedger.seed, state);
    // Desktop parent-death contract: API and worker exit gracefully when this sentinel ends.
    const sentinel = await launch("sentinel", process.execPath, ["-e", 'process.stdin.resume();process.stdin.on("end",()=>process.exit(0));'], env);
    envs.api.SCENEWORKS_PARENT_PID = String(sentinel.pid);
    const api = await launch("api", built[side].binary, [], envs.api);
    const url = await wait(async () => boundApiUrl(await readFile(path.join(logs, "api.log"), "utf8")), 180, "API bound-port announcement");
    apiUrl = url;
    endpoint = ownedApiController({ url, state, api, controller });
    record.identity.health = await wait(async () => { try { return await endpoint.verify(); } catch (error) { if (controller.signal.aborted) throw error; return false; } }, 180, "API readiness");
    const scailEnv = {};
    if (route.scailCandidate) {
      scailEnv.SCENEWORKS_LOG_FORMAT = "json";
      scailEnv.RUST_LOG = "info";
      scailEnv.SCENEWORKS_SAM3_WEIGHTS = snapshotDir(plan.hub, SAM3.repo, SAM3.revision);
      if (route.refuse) {
        record.refusalBudget = scailRefusalBudget(cfg.backend, effectiveCapBytes);
        const capGiB = record.refusalBudget.rawCapBytes / GIB;
        scailEnv[cfg.backend === "mlx" ? "SCENEWORKS_MLX_MEMORY_CAP_GB" : "SCENEWORKS_CUDA_VRAM_CAP_GB"] = String(capGiB);
        record.capGiB = capGiB;
      }
    }
    const worker = await endpoint.startWorker(() => launch("worker", built[side].binary, [], { ...envs.worker(url), ...scailEnv, SCENEWORKS_PARENT_PID: String(sentinel.pid) }));
    // Registration fails fast, with a cause, when the worker exits or reports offline.
    let offlineSince = null;
    const registration = await wait(async () => {
      if (worker.exitCode !== null || worker.signalCode !== null) { record.failureClass = "worker_registration"; throw new Error(`owned worker exited before registering idle (code ${worker.exitCode}, signal ${worker.signalCode})`); }
      const row = (await endpoint.call("GET", "/api/v1/workers")).find((item) => item.id === workerId);
      if (row?.status === "offline") { offlineSince ??= Date.now(); if (Date.now() - offlineSince > 15_000) { record.failureClass = "worker_registration"; throw new Error("owned worker registered but reports offline (it requested its own shutdown)"); } } else offlineSince = null;
      return row?.status === "idle" && row;
    }, 300, "owned worker registration").catch((error) => { record.failureClass ??= "worker_registration"; throw error; });
    const expectedGpu = cfg.backend === "mlx" ? "mlx" : cfg.physicalGpu;
    fact(registration.gpuId === expectedGpu, `owned worker registered gpuId ${registration.gpuId}, expected ${expectedGpu}`);
    record.identity.worker = { id: registration.id, gpuId: registration.gpuId, gpuName: registration.gpuName, capabilities: registration.capabilities };
    record.timing.startupSeconds = (Date.now() - runStarted) / 1000;
    await phase("services_up", { side, startup_s: record.timing.startupSeconds.toFixed(1) });
    const project = await endpoint.call("POST", "/api/v1/projects", { name: `SW-7033 tier2 A/B ${route.id} ${label}` });
    const projectPath = await realpath(project.path), stateReal = await realpath(state);
    const relativeProject = path.relative(stateReal, projectPath);
    fact(relativeProject && !relativeProject.startsWith("..") && !path.isAbsolute(relativeProject), "project escaped the run's own state");
    const reference = route.referenceImage || route.referenceAudio
      ? await uploadReference(route, endpoint, project.id, evidence) : null;
    if (route.referenceImage) record.sourceImage = reference;
    if (route.scailCandidate) {
      const media = await scailMedia(route, evidence, env.SCENEWORKS_FFMPEG || "ffmpeg");
      record.sources = await uploadScailMedia(route, endpoint, project.id, media, decodePng);
    }
    const importOptions = { endpoint, hub: plan.hub, wait, trackJob: (job) => { accepted = job; }, ownsWorker: (id) => id === workerId || id === utilityWorkerId(workerId) || id?.startsWith(`${utilityWorkerId(workerId)}-`) };
    if (route.proof === "raw") {
      record.adapterImport = await importKreaRawAdapter({ ...importOptions, project, projectPath, signal: controller.signal });
      accepted = null;
      await phase("adapter_imported", { side, job: record.adapterImport.jobId, adapter: record.adapterImport.adapterId });
    } else if (route.proof === "hires" && previousImport) {
      const catalog = await endpoint.call("GET", "/api/v1/models");
      const entry = catalog.find(({ id }) => id === route.body.model);
      fact(entry?.importPlan?.checkpointId === previousImport.receipt.checkpointId, "cold performance worker did not reuse the exact linked checkpoint stamp");
      record.import = { ...previousImport.receipt, reused: true };
    } else if (route.proof === "hires") {
      record.import = await importLinkedKrea(importOptions);
      accepted = null;
    }
    const body = requestBody(route, project.id, route.scailCandidate ? record.sources : reference?.id);
    if (route.proof) {
      const refused = await endpoint.exchange("POST", route.endpoint, { ...body, advanced: { ...body.advanced, enhancePrompt: true } });
      assertKreaEnhancementRefused(refused);
      record.enhancementRefusal = { status: refused.status, detail: refused.body.detail };
      events = await openKreaEvents(endpoint, url, controller.signal);
    }
    record.requestSha256 = normalizedRequestHash(route, body, reference?.sha256);
    if (record.sources) record.requestWithMediaSha256 = sha256(JSON.stringify({
      template: record.requestSha256, references: record.sources.references.map((s) => s.sha256), clip: record.sources.clip.sha256 }));
    fact(record.requestSha256 === plan.request.sha256, "request body diverged from the route template");
    // Memory baselines and samplers start before the POST and stop at completion.
    const memory = record.memory = { samples: 0, errors: 0, peakBytes: null };
    sampling = true;
    if (cfg.backend === "mlx") {
      const cap = Math.min((route.scailCandidate ? 96 : 100) * GIB, Math.floor(os.totalmem() * 0.8)); record.watchdog.capBytes = cap;
      memory.method = "macOS top MEM (phys_footprint, includes Metal allocations) + ps RSS, summed over the worker process tree, sampled about every 2 s";
      samplers.push((async () => { while (sampling) { try { const s = await sampleMacTree(worker.pid); memory.samples++; memory.peakBytes = Math.max(memory.peakBytes ?? 0, s.footprintBytes); memory.peakRssBytes = Math.max(memory.peakRssBytes ?? 0, s.rssBytes); if (Math.max(s.footprintBytes, s.rssBytes) > cap) watchdog(`worker footprint ${gib(s.footprintBytes)} exceeded cap ${gib(cap)}`); } catch { memory.errors++; } await delay(1000); } })());
    } else {
      const cap = Math.min(route.scailCandidate ? 64 * GIB : Infinity, Math.floor(os.totalmem() * 0.75)); record.watchdog.capBytes = cap;
      if (route.scailCandidate) {
        record.memory = memory;
        record.watchdog.gpuCapBytes = SCAIL_CUDA_CAP;
        record.watchdog.gpuFreeReserveBytes = SCAIL_CUDA_RESERVE;
      }
      const smi = nvidiaSmiPath(env);
      const readCard = () => sampleGpu(smi, cfg.physicalGpu);
      const readGpu = route.scailCandidate ? scailCudaSampler(readCard, worker, record, controller, cfg.physicalGpu) : readCard;
      const baseline = [];
      for (let i = 0; i < 5; i++) {
        const sample = await readGpu(i === 4);
        baseline.push(sample.usedBytes);
        memory.gpuUuid ??= sample.uuid;
        fact(memory.gpuUuid === sample.uuid, "physical GPU changed during pre-request admission sampling");
        if (route.scailCandidate) memory.preRequestGpuFreeBytes = sample.freeBytes;
        if (i < 4 || !route.scailCandidate) await delay(200);
      }
      if (cfg.perf || cfg.allocation) {
        const uuid = memory.gpuUuid;
        if (cfg.hiresCopy) fact(uuid === HIRES_COPY_GPU, "Hires copy proof must use the original physical GPU");
        dedicatedMemory = startKreaWindowsWorkerMemory({ pid: worker.pid, executable: built[side].binary, gpuUuid: uuid, env });
        memory.wddmDedicated = dedicatedMemory.record;
        await dedicatedMemory.ready();
        fact(worker.exitCode === null && worker.signalCode === null, "owned worker exited before the Windows memory observer armed");
        samplers.push((async () => {
          while (sampling) {
            try {
              // NVIDIA identifies the worker and rejects any unleased UUID.
              // Its unavailable WDDM byte field is not part of the measurement.
              const args = ["--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"];
              const { stdout } = await execFile(smi, args, { timeout: 10_000, windowsHide: true });
              if (kreaOwnedCudaAttachment(stdout, worker.pid, uuid)) dedicatedMemory.markActive();
            } catch (error) {
              memory.ownedGpuIdentityError ??= error.message;
            }
            await delay(500);
          }
        })());
      }
      memory.method = `nvidia-smi memory.used on physical GPU${cfg.physicalGpu} sampled every ~500 ms, peak minus the max of 5 pre-request samples (device-wide, not a per-process allocator peak); worker host working set via Get-Process every ~3 s`;
      memory.gpuBaselineBytes = Math.max(...baseline);
      if (["shared-display", "shared-compute"].includes(env.TIER2_AB_GPU_POLICY)) {
        memory.sharedGpu = `shared GPU, baseline ${Math.round(memory.gpuBaselineBytes / 1024 ** 2)} MiB`;
        record.timing.sharedGpu = env.TIER2_AB_GPU_POLICY === "shared-display"
          ? "times taken on the host's display GPU, alongside display work" : "times taken on the shared compute GPU";
      }
      samplers.push((async () => { while (sampling) { try { const s = await readGpu(); memory.samples++; memory.gpuPeakBytes = Math.max(memory.gpuPeakBytes ?? 0, s.usedBytes); if ((cfg.perf || cfg.allocation) && memory.gpuUuid !== s.uuid) memory.ownedGpuIdentityError ??= "physical GPU changed while sampling"; else memory.gpuUuid = s.uuid; if (s.utilization > 0) memory.gpuActive = true;
        if (route.scailCandidate) memory.minGpuFreeBytes = Math.min(memory.minGpuFreeBytes ?? s.freeBytes, s.freeBytes);
      } catch {
        memory.errors++;
        if (record.watchdog.gpuStop) return;
      } await delay(500); } })());
      samplers.push((async () => { while (sampling) { try { const s = await sampleWindowsProcess(worker.pid); memory.hostPeakWorkingSetBytes = Math.max(memory.hostPeakWorkingSetBytes ?? 0, s.peakWorkingSetBytes); if (s.workingSetBytes > cap) watchdog(`worker working set ${gib(s.workingSetBytes)} exceeded cap ${gib(cap)}`); } catch { memory.errors++; } await delay(3000); } })());
    }
    let posted;
    let postedMonotonicMs;
    const post = () => {
      posted = Date.now();
      // These historical pre/post Hires builds verify the imported checkpoint
      // synchronously during admission. Keep the POST timing inclusive of that read.
      const options = cfg.perf ? { onRequest: () => { postedMonotonicMs = performance.now(); } } : {};
      if (cfg.hiresCopy) options.timeoutMs = 120_000;
      return endpoint.exchange("POST", route.endpoint, body, options);
    };
    const sourceClaimDeadline = Math.min(deadline, Date.now() + 60_000);
    let response = await post();
    // The rendering worker may publish the newly imported digest on its next heartbeat.
    // Retry only a refusal that could not have queued a job. Start timing at the accepted POST.
    while (route.proof === "raw" && response.status === 409 && !response.body?.id &&
      response.body?.code === "model_artifact_incomplete" &&
      typeof response.body?.detail === "string" &&
      response.body.detail.startsWith("no eligible worker advertises the complete local source closure for ") &&
      Date.now() + 2000 < sourceClaimDeadline) {
      await delay(2000);
      alive();
      record.sourceClaimRetries = (record.sourceClaimRetries ?? 0) + 1;
      response = await post();
    }
    record.acceptedStatus = response.status;
    fact(response.status < 300 && response.body?.id, `API refused the request (${response.status}): ${JSON.stringify(response.body).slice(0, 1500)}`);
    accepted = response.body; record.jobId = accepted.id;
    if (route.scailCandidate) {
      const binding = scailBinding(route, record.sources);
      fact(JSON.stringify(accepted.payload?.referenceAssetIds) === JSON.stringify(binding.referenceAssetIds)
        && accepted.payload?.sourceClipAssetId === binding.sourceClipAssetId, "queued SCAIL assets differ from the uploaded order");
      record.segmentationSource = SAM3;
    }
    const roots = { hub: plan.hub, "hf-home": path.dirname(plan.hub), state: await realpath(state), checkout: sideCfg.dir, work: cfg.work, home: os.homedir() }; // dev-host: allow-path redaction
    // Recorded at submission so a run that never completes still carries its payload identity.
    record.identity.payload = redactPaths(identitySubset(accepted.payload ?? {}), roots);
    await phase("submitted", { side, job: accepted.id });
    const stages = []; let last = "", claimedAtMs = null;
    record.timing.stages = stages;
    while (true) {
      alive();
      if (Date.now() > deadline) throw new Error("per-run backstop reached while polling");
      const current = await endpoint.call("GET", `/api/v1/jobs/${accepted.id}`);
      lastJob = current;
      const key = `${current.status}/${current.stage}`;
      if (key !== last) {
        stages.push({ atSeconds: (Date.now() - posted) / 1000, status: current.status, stage: current.stage, message: String(current.message ?? "").slice(0, 200) }); last = key;
        if (claimedAtMs === null && jobClaimed(current)) { claimedAtMs = Date.now(); record.timing.claimSeconds = (claimedAtMs - posted) / 1000; await phase("claimed", { side, job: accepted.id, worker: current.workerId === workerId ? "owned" : current.workerId, after_s: record.timing.claimSeconds.toFixed(1) }); }
        else await phase(`stage_${current.stage}`, { side, job: accepted.id, status: current.status, at_s: ((Date.now() - posted) / 1000).toFixed(1) });
      }
      const decision = jobProgressDecision({ job: current, postedMs: posted, claimedAtMs, nowMs: Date.now(), claimMinutes, timeoutMinutes: route.timeoutMinutes });
      if (route.refuse && current.status === "failed" && current.workerId === workerId) {
        record.fit = scailFitEvents(await tail(path.join(logs, "worker.log"), 2 * 1024 * 1024), route, current.id, false, record.sources, plan.nativeFitEvidence);
        verifyScailRefusal(record.fit, record.refusalBudget.effectiveCapBytes, current.error);
        fact(!current.result?.assets?.length, "failed SCAIL job returned an output");
        const library = await endpoint.call("GET", `/api/v1/projects/${project.id}/assets`);
        const inputs = [record.sources.clip.id, ...record.sources.references.map((ref) => ref.id)];
        fact(Array.isArray(library) && JSON.stringify(library.map((asset) => asset.id).sort()) === JSON.stringify(inputs.sort()), "failed SCAIL job published an output");
        record.refusal = current.error; record.status = "refused"; return record;
      }
      if (decision.state === "stop") { record.stopReason = decision.reason; throw new Error(decision.reason); }
      if (decision.state === "completed") { job = current; break; }
      await delay(500);
    }
    if (route.proof) {
      record.observedEvents = await events.collect(accepted.id, wait);
      await events.close();
      events = null;
    }
    record.timing.enqueueToCompleteSeconds = (Date.now() - posted) / 1000;
    await phase("completed", { side, job: accepted.id, total_s: record.timing.enqueueToCompleteSeconds.toFixed(1) });
    sampling = false;
    await dedicatedMemory?.finish();
    await Promise.all(samplers); samplers = [];
    if (cfg.backend === "cuda") {
      memory.peakBytes = memory.gpuPeakBytes ?? null;
      memory.peakAboveBaselineBytes = Number.isFinite(memory.gpuPeakBytes) ? Math.max(0, memory.gpuPeakBytes - memory.gpuBaselineBytes) : null;
    }
    if (cfg.perf || cfg.allocation) {
      try {
        memory.hostLifetimePeakBytes = cfg.backend === "mlx" ? await sampleKreaMacLifetime(worker.pid) : (await sampleWindowsProcess(worker.pid)).peakWorkingSetBytes;
      } catch (error) {
        memory.hostLifetimeError = error.message;
      }
    }
    memory.workerReportedPeakGpuMemoryPct = job.peakGpuMemoryPct ?? null;
    const at = (stage) => stages.find((item) => item.stage === stage)?.atSeconds;
    record.timing.claimSeconds ??= null;
    const loadStart = at("loading_model") ?? record.timing.claimSeconds, generate = at("generating") ?? at("rendering"), finish = at("saving") ?? at("muxing") ?? record.timing.enqueueToCompleteSeconds;
    record.timing.loadSeconds = Number.isFinite(loadStart) && Number.isFinite(generate) ? generate - loadStart : null;
    const generatingInterval = Number.isFinite(generate) ? finish - generate : null;
    if (route.wanA14b || route.scailCandidate) record.timing.generatingStagePollIntervalSeconds = generatingInterval;
    else record.timing.denoiseSeconds = generatingInterval;
    record.timing.splitSource = "first poll (500 ms) observing job stage loading_model / generating / saving";
    // Terminal status can precede API persistence of the worker's asset writes.
    const persisted = await wait(async () => { const current = await endpoint.call("GET", `/api/v1/jobs/${accepted.id}`); return Array.isArray(current.result?.assets) && current.result.assets.length > 0 && current.result.assetWrites === undefined && current; }, 120, "API asset persistence");
    job = persisted;
    const assets = job.result.assets.filter((asset) => asset.type === route.kind || (!asset.type && String(asset.file?.mimeType ?? "").startsWith(`${route.kind}/`)));
    fact(assets.length === 1, `expected exactly one ${route.kind} asset, saw ${assets.length}`);
    const relative = assets[0].file?.path;
    fact(typeof relative === "string" && relative && !relative.split("/").includes(".."), "saved asset path invalid");
    if (route.proof) fact(assets[0].file?.mimeType === "image/png" && /^assets\/images\/[A-Za-z0-9_./-]+\.png$/.test(relative), "Krea worker must persist a project-local PNG");
    const media = path.resolve(projectPath, ...relative.split("/"));
    fact(!path.relative(projectPath, media).startsWith(".."), "saved asset escaped the project");
    const served = await endpoint.served(`/api/v1/projects/${project.id}/files/${relative.split("/").map(encodeURIComponent).join("/")}`);
    const saved = await readFile(media);
    fact(sha256(served.bytes) === sha256(saved), "API-served bytes differ from the saved project file");
    if (route.proof) {
      fact(job.backend === expectedGpu, `public job reported GPU ${job.backend}, expected ${expectedGpu}`);
      const library = await endpoint.call("GET", `/api/v1/projects/${project.id}/assets`);
      const sidecarFile = media.replace(/\.png$/, ".sceneworks.json");
      const diskFiles = await readdir(path.join(projectPath, "assets", "images"), { recursive: true, withFileTypes: true });
      const candidates = diskFiles.filter((entry) => entry.isFile() && /(?:\.png|\.sceneworks\.json)$/.test(entry.name)).map((entry) => path.join(entry.parentPath, entry.name));
      assert.deepEqual(candidates.sort(), [media, sidecarFile].sort(), "project image directory must contain only the final PNG and its sidecar");
      const sidecar = JSON.parse(await readFile(sidecarFile, "utf8"));
      const { imageQualityStats, readWorkflowShareFromPng } = await import("./pag-acceptance.mjs");
      const { width, height, rgba } = decodePng(saved);
      const outputProof = {
        route, job, asset: assets[0], library, sidecar, share: readWorkflowShareFromPng(saved),
        width, height, workerId, projectId: project.id, adapterImport: record.adapterImport, dataRoot: path.join(stateReal, "data"),
      };
      try {
        record.productProof = assertKreaOutput(outputProof);
        record.productProof.imageStats = imageQualityStats(rgba);
        fact(record.productProof.imageStats.channelStdDev > 0, "Krea output must contain varying pixels");
      } catch (error) {
        if (route.proof !== "raw") throw error;
        record.rawOutputDiagnostics = {
          ...kreaRawOutputDiagnostics(outputProof), width, height,
          rgbaSha256: sha256(rgba), channelStdDev: imageQualityStats(rgba).channelStdDev,
        };
        throw new Error("Krea Raw output proof failed. See rawOutputDiagnostics.");
      }
    }
    const output = path.join(evidence, `output${path.extname(relative)}`); await writeFile(output, saved);
    const content = await decodedContent(output, route.kind, { ffmpeg: env.SCENEWORKS_FFMPEG || "ffmpeg" });
    record.output = { file: path.relative(evidenceRoot, output).split(path.sep).join("/"), bytes: saved.length, fileSha256: sha256(saved), content: { method: content.method, sha256: content.sha256, shape: content.shape, decoderError: content.decoderError }, mimeType: assets[0].file?.mimeType ?? null };
    if (route.wanA14b || route.scailCandidate) {
      const receipt = await endpoint.call("GET", `/api/v1/jobs/${job.id}/execution-receipt`);
      if (route.wanA14b) record.identity.execution = wanExecutionFacts(route, receipt, job.id, assets[0].id);
      const selected = await readWanClaim(envs.api.SCENEWORKS_JOBS_DB_PATH, job.id, workerId);
      record.identity.claimedSource = wanClaimSource(route, plan, selected);
      const library = await endpoint.call("GET", `/api/v1/projects/${project.id}/assets`);
      const asset = library.find((item) => item.id === assets[0].id);
      const recipe = asset?.generationSet?.recipe ?? asset?.recipe ?? assets[0].recipe;
      if (route.wanA14b) verifyWanRecipe(route, recipe, reference?.id, record.identity.claimedSource.repo);
      const metrics = await wait(async () => {
        const result = await endpoint.call("GET", `/api/v1/jobs/${job.id}/metrics`);
        return result?.model && result?.totalMs && result;
      }, 15, "worker generation metrics");
      if (route.scailCandidate) {
        fact(!route.refuse, "capped insufficient SCAIL request unexpectedly rendered");
        record.scailOutput = verifyScailOutput(route, content, receipt, job.id, assets[0].id, recipe, record.sources, metrics);
        record.fit = scailFitEvents(await tail(path.join(logs, "worker.log"), 2 * 1024 * 1024), route, job.id, true, record.sources, plan.nativeFitEvidence);
      } else record.workerObservations = wanObservations(route, metrics, content);
      fact(memory.samples > 0 && memory.peakBytes > 0, "external peak memory observation missing");
      if (route.scailCandidate && cfg.backend === "cuda") fact(memory.hostPeakWorkingSetBytes > 0, "Windows worker host peak observation missing");
    }
    if (!route.scailCandidate) decodedBuffers.set(record, content.buffer);
    record.identity.payload = redactPaths(identitySubset(job.payload), roots);
    record.identity.result = redactPaths({ adapter: job.result.adapter ?? null, model: job.result.model ?? null, backend: job.backend ?? null, assignedGpu: job.assignedGpu ?? null, workerId: job.workerId === workerId ? "<owned>" : job.workerId }, roots);
    fact(job.workerId === workerId, `job ran on ${job.workerId}, not the owned worker`);
    if (route.proof) {
      const nativeLog = cfg.nativeProgress ? await tail(path.join(logs, "worker.log"), 2 * 1024 * 1024) : undefined;
      record.eventProof = assertKreaEvents(record.observedEvents, route, {
        nativeLog, requireScope: route.proof === "hires" && side === "head" && cfg.backend === "cuda",
        assetId: record.productProof.assetId,
      });
      if (cfg.allocation) {
        try {
          record.allocation = kreaAllocationReceipt(await tail(path.join(logs, "worker.log"), 2 * 1024 * 1024), memory, record.watchdog.capBytes);
        } catch (error) {
          record.allocation = { status: "inconclusive", reason: error.message };
        }
      } else if (!cfg.perf) {
        const metrics = await wait(async () => { const value = await endpoint.call("GET", `/api/v1/jobs/${accepted.id}/metrics`); return value?.sampleMs > 0 && value; }, 30, "Krea native metrics");
        record.performance = kreaPerformance(metrics, route, memory);
      } else {
        try {
          const nativeMetrics = await wait(async () => {
            const value = await endpoint.call("GET", `/api/v1/jobs/${accepted.id}/metrics`);
            return value?.totalMs > 0 && value;
          }, 30, "Krea native memory metrics");
          const passes = kreaSamplerReceipt(nativeLog ?? await tail(path.join(logs, "worker.log"), 2 * 1024 * 1024), route);
          record.performance = kreaPerformanceObservation({ route, passes, postedMonotonicMs, events: record.observedEvents, memory, metrics: nativeMetrics, machine: os.hostname() });
          if (cfg.hiresCopy) record.hiresCopy = hiresCopyReceipt(nativeLog, side, postedMonotonicMs, record.observedEvents);
        } catch (error) {
          record.performance = { eligibility: "inconclusive", reason: error.message };
        }
      }
    }
    record.status = "completed";
  } catch (error) {
    record.status = "error"; record.error = error.message;
    record.diagnostics = { processes: ownedProcesses(), lastJob: jobDiagnostics(lastJob) };
    await phase("run_error_pending_cleanup", { side, job: accepted?.id, last_status: lastJob?.status });
    // Preserve the first terminal error and service tails while the failed worker still exists.
    await retainServiceLogs().catch(() => {});
    await persist();
  } finally {
    clearTimeout(timer); signal.removeEventListener("abort", onAbort);
    sampling = false;
    try {
      await events?.close().catch(() => {});
      await dedicatedMemory?.close();
      await Promise.all(samplers);
      // A final in-flight physical read can finish after a typed refusal.
      if (record.watchdog.gpuStop) {
        record.status = "error";
        record.error = `watchdog: ${record.watchdog.tripped}`;
      }
      if (record.status !== "completed" && record.status !== "refused" && apiUrl) {
        // The owned endpoint gate refuses requests once the watchdog has aborted.
        const direct = async (route) => {
          try {
            const response = await fetch(`${apiUrl}${route}`, { signal: AbortSignal.timeout(10_000) });
            return response.ok ? await response.json() : null;
          } catch { return null; }
        };
        if (accepted?.id) {
          const refreshed = await direct(`/api/v1/jobs/${encodeURIComponent(accepted.id)}`);
          if (refreshed?.id === accepted.id && typeof refreshed.status === "string") lastJob = refreshed;
        }
        const workers = await direct("/api/v1/workers");
        const originalJob = record.diagnostics?.lastJob;
        const diagnosedJob = TERMINAL_JOB_STATUSES.has(originalJob?.status) ? originalJob : jobDiagnostics(lastJob) ?? originalJob;
        record.diagnostics = { ...record.diagnostics, processes: ownedProcesses(), workersResponse: workers === null ? null : JSON.parse(redactSensitiveText(JSON.stringify(workers), secrets)), lastJob: diagnosedJob, ownedWorker: Array.isArray(workers) ? workers.filter((row) => String(row?.id ?? "").startsWith(workerId)).map(({ id, status, gpuId, currentJobId, capabilities }) => ({ id, status, gpuId, currentJobId, capabilityCount: capabilities?.length ?? null })) : null };
      }
      if (accepted?.id && record.status !== "completed" && record.status !== "refused" && apiUrl && !TERMINAL_JOB_STATUSES.has(record.diagnostics?.lastJob?.status ?? lastJob?.status)) {
        record.cancelRequested = await fetch(`${apiUrl}/api/v1/jobs/${encodeURIComponent(accepted.id)}/cancel`, { method: "POST", headers: { "content-type": "application/json" }, body: "{}", redirect: "error", signal: AbortSignal.timeout(15_000) }).then((response) => response.status, (error) => error.message);
        // Give the worker a bounded chance to leave its owner drive before the graceful shutdown.
        for (let i = 0; !record.watchdog.gpuStop && i < 60; i++) { const status = await fetch(`${apiUrl}/api/v1/jobs/${encodeURIComponent(accepted.id)}`, { signal: AbortSignal.timeout(5_000) }).then((response) => response.json()).then((value) => value.status, () => null); if (!["queued", "running"].includes(status)) break; await delay(1000); }
      }
    } finally {
      record.cleanup = await teardown(children);
      endpoint?.close();
      await Promise.all(handles.map((handle) => handle.close().catch(() => {})));
    }
    if (hiresLedger && label === "base#1" && record.jobId) {
      // Admission already wrote the ledger. Verify it after sampling and owned service teardown.
      try {
        hiresLedger.seed = await captureKreaCompanionLedger({ state, hub: plan.hub, staging: hiresLedger.staging, sourceJobId: record.jobId, signal });
        record.companionLedger = { ...hiresLedger.seed.receipt, mode: "recorded" };
      } catch (error) {
        record.companionLedger = { mode: "unavailable", reason: error.message };
        if (record.status === "completed") {
          record.status = "error";
          record.error = `Krea baseline companion ledger verification failed: ${error.message}`;
        }
      }
    }
    await retainServiceLogs();
    record.finishedAt = new Date().toISOString();
    await phase(record.status === "refused" ? "fit_refused" : record.status === "completed" ? "run_done" : "run_error", { side, job: accepted?.id, reason: record.status === "completed" ? undefined : record.error, last_status: record.diagnostics?.lastJob ? `${record.diagnostics.lastJob.status}/${record.diagnostics.lastJob.stage}` : undefined });
  }
  return record;
}
// Graceful first: ending the sentinel's stdin triggers the API/worker parent-death shutdown (the
// worker finishes or abandons its job without a signal mid Metal command buffer). Only a process
// still alive after that grace is signalled, and that is recorded.
async function teardown(children) {
  const results = [], sentinel = children.find((child) => child.label === "sentinel");
  const exited = (child) => child.exitCode !== null || child.signalCode !== null;
  const within = async (child, ms) => { let timer; try { return await Promise.race([child.done, new Promise((resolve) => { timer = setTimeout(() => resolve(null), ms); })]); } finally { clearTimeout(timer); } };
  // Close each service's stdin first (the worker's graceful-shutdown signal on Windows), then the
  // sentinel (the parent-death signal on every platform).
  for (const child of children) if (child.label !== "sentinel") child.stdin?.end();
  sentinel?.stdin?.end();
  for (const child of children.filter((item) => item.label !== "sentinel")) {
    if (!child.pid) continue;
    let forced = null;
    if (!exited(child)) await within(child, 60_000);
    if (!exited(child)) {
      if (process.platform === "win32") { forced = "taskkill /T /F"; await execFile("taskkill", ["/PID", String(child.pid), "/T", "/F"], { timeout: 20_000 }).catch(() => {}); }
      else { forced = "SIGTERM"; try { process.kill(-child.pid, "SIGTERM"); } catch { /* already gone */ } await within(child, 60_000); if (!exited(child)) { forced = "SIGKILL"; try { process.kill(-child.pid, "SIGKILL"); } catch { /* already gone */ } } }
      await within(child, 15_000);
    }
    results.push({ name: child.label, pid: child.pid, exited: exited(child), forced });
  }
  if (sentinel && !exited(sentinel)) sentinel.kill();
  return results;
}
// Two seconds of deterministic voiced harmonics (the load-progress acceptance reference).
export function referenceWav() {
  const samples = 48_000, data = Buffer.alloc(samples * 2);
  for (let i = 0; i < samples; i++) { const t = i / 24_000; data.writeInt16LE(Math.trunc(Math.sin(2 * Math.PI * 170 * t) * 6000 + Math.sin(2 * Math.PI * 340 * t) * 2000), i * 2); }
  const header = Buffer.alloc(44);
  header.write("RIFF", 0); header.writeUInt32LE(36 + data.length, 4); header.write("WAVEfmt ", 8); header.writeUInt32LE(16, 16); header.writeUInt16LE(1, 20); header.writeUInt16LE(1, 22); header.writeUInt32LE(24_000, 24); header.writeUInt32LE(48_000, 28); header.writeUInt16LE(2, 32); header.writeUInt16LE(16, 34); header.write("data", 36); header.writeUInt32LE(data.length, 40);
  return Buffer.concat([header, data]);
}

async function runComparison(env, cfg, report, signal) {
  const scratch = path.join(cfg.work, "scratch"), evidence = path.join(cfg.work, "evidence");
  const recorded = JSON.parse(await readFile(path.join(scratch, "build.json"), "utf8"));
  fact(recorded.baseSha === cfg.baseSha && recorded.headSha === cfg.headSha && recorded.backend === cfg.backend, "build.json belongs to a different base/head/backend");
  fact(Boolean(recorded.perf) === cfg.perf && Boolean(recorded.allocation) === cfg.allocation, "build.json belongs to a different instrumentation mode");
  assert.deepEqual(recorded.kreaLinkedSourceBuild, report.kreaLinkedSourceBuild, "build used a different Krea linked-source repair");
  const built = recorded.built;
  for (const side of runSides(cfg)) {
    assert.deepEqual(built[side].kreaAppleRawProjector, report[side].kreaAppleRawProjector, "build used a different Apple Raw projector repair");
    if (cfg.perf || cfg.allocation || cfg.nativeProgress) assert.deepEqual(built[side].samplerOverlay, report[side].samplerOverlay, "build used a different Krea sampler overlay");
    fact(await fileSha256(built[side].binary) === built[side].binarySha256, `${side} binary changed since build`);
    report[side].binarySha256 = built[side].binarySha256;
  }
  const secrets = new Set([env.HF_TOKEN].filter((value) => value && value.length >= 8));
  for (const route of report.routes.filter((item) => item.status === "skipped")) progress({ route: route.id, phase: "skipped", reason: route.skipReason });
  let firstRoute = true, scailCapBytes;
  const verifiedSegmenters = new Set();
  for (const route of report.routes.filter((item) => item.status === "ready")) {
    if (route.status !== "ready") continue;
    const definition = cfg.routes.find(({ id }) => id === route.id);
    const repos = [...route.rows.required, ...route.rows.optional];
    if (definition.scailCandidate && !verifiedSegmenters.has(route.hub)) {
      await verifySam3(snapshotDir(route.hub, SAM3.repo, SAM3.revision));
      verifiedSegmenters.add(route.hub);
    }
    const before = await hubFingerprint(route.hub, repos);
    route.runs = []; route.status = "running";
    progress({ route: route.id, phase: "route_start", model: route.model, hub: route.hub, claim_min: cfg.claimMinutesOverride ?? definition.claimMinutes, exec_min: definition.timeoutMinutes });
    await writeReport(cfg, report);
    const previousImport = {};
    const hiresLedger = definition.proof === "hires" && !cfg.allocation ? { staging: report.staging } : null;
    const effectiveCapBytes = route.packagedRefusal?.capBytes ?? scailCapBytes;
    const run = async (label) => {
      const side = label.startsWith("base") ? "base" : "head";
      const runBefore = await hubFingerprint(route.hub, repos);
      const record = await executeRun({ env, cfg, route: definition, plan: route, label, side, built, evidenceRoot: evidence, secrets, signal, previousImport: previousImport[side], hiresLedger, effectiveCapBytes });
      const base = route.runs[0];
      if (definition.wanA14b && record.status === "completed" && base?.status === "completed") {
        if (record.identity.claimedSource.boundMembersSha256 !== base.identity.claimedSource.boundMembersSha256) {
          record.error = "Wan bound source file closure differs from base#1";
        } else if (record.identity.execution.schedule.sha256 !== base.identity.execution.schedule.sha256) {
          record.error = "Wan executed numerical schedule differs from base#1";
        }
        if (record.error) record.status = "error";
      }
      if (cfg.perf && definition.proof === "hires" && record.status === "completed" && !previousImport[side]) {
        const slug = `${definition.id}-${label.replace("#", "")}`;
        previousImport[side] = { state: path.join(scratch, "runs", slug, "state"), receipt: record.import };
      }
      const runAfter = await hubFingerprint(route.hub, repos);
      record.hubMutation = { changed: JSON.stringify(runBefore.repos) !== JSON.stringify(runAfter.repos), diff: diffObjects(runBefore.repos, runAfter.repos, HUB_MUTATION_LISTING_LIMIT) };
      if (record.hubMutation.changed) progress({ route: route.id, run: label, phase: "hub_mutation", entries: record.hubMutation.diff.count });
      route.runs.push(record); await writeReport(cfg, report); return record;
    };
    if (cfg.allocation) {
      const head = await run("head");
      const after = await hubFingerprint(route.hub, repos);
      const hubChanged = JSON.stringify(before.repos) !== JSON.stringify(after.repos);
      route.status = "ran";
      route.allocationWitness = hubChanged
        ? { status: "inconclusive", reason: "pinned allocation witness asset metadata changed during the run" }
        : (head.allocation ?? { status: "inconclusive", reason: head.error ?? "candidate allocation receipt missing" });
      if (head.status !== "completed") route.allocationWitness = { status: "inconclusive", reason: head.error ?? "candidate application render did not complete" };
      route.verdict = route.allocationWitness.status;
      route.verdictReason = route.allocationWitness.reason;
      await writeReport(cfg, report);
      break;
    }
    if (definition.scailCandidate) {
      const head = await run("head");
      const ok = head.status === (definition.refuse ? "refused" : "completed");
      route.status = "ran"; route.verdict = ok ? "verified" : "error";
      route.verdictReason = ok ? (definition.refuse ? "observed insufficient accelerator budget" : "exported plural character animation") : head.error;
      if (ok && !definition.refuse && definition.references === 6) {
        scailCapBytes = scailRefusalCapBytes(head.fit, route.nativeFitEvidence);
      }
      if (!ok) report.fatal = `${route.id}: ${head.error ?? head.status}`;
    } else {
      const base1 = await run("base#1");
      // A worker that cannot register on the very first run will not register on the next five
      // either (same host, same launch); stop the whole comparison with that verdict.
      if (base1.failureClass === "worker_registration" && firstRoute) {
        route.status = "ran"; route.verdict = "error"; route.verdictReason = `base#1 worker registration failed: ${base1.error}`;
        for (const other of report.routes.filter((item) => item.status === "ready")) { other.status = "not_run"; other.skipReason = "stopped: the owned worker could not register on base#1 of the first route"; }
        report.fatal = `owned worker registration failed on base#1 of the first route (${base1.error}); remaining runs not attempted`;
        progress({ route: route.id, phase: "verdict", verdict: "error", reason: report.fatal });
        await writeReport(cfg, report);
        break;
      }
      firstRoute = false;
      const head = signal.aborted ? null : await run("head");
      let decision = verdictFor({ base1, head });
      let base2 = null;
      if (decision.needBase2 && !cfg.perf && !signal.aborted) { base2 = await run("base#2"); decision = verdictFor({ base1, head, base2 }); }
      if (decision.verdict === null) decision = { verdict: "error", reason: cfg.perf ? "instrumented priming outputs differed" : "interrupted before base#2" };
      route.status = "ran"; route.verdict = decision.verdict; route.verdictReason = decision.reason;
      route.comparison = { payloadIdentityDiff: diffObjects(base1.identity?.payload ?? {}, head?.identity?.payload ?? {}), resultIdentityDiff: diffObjects(base1.identity?.result ?? {}, head?.identity?.result ?? {}) };
      if (decision.verdict === "nondeterministic_on_runner") Object.assign(route.comparison, { numericDifferenceOf: "base#1 vs base#2", numericDifference: numericDifference(decodedBuffers.get(base1), decodedBuffers.get(base2)) });
      if (definition.proof && base1.status === "completed" && head?.status === "completed") {
        if (cfg.backend === "cuda" && (!base1.memory.gpuUuid || base1.memory.gpuUuid !== head.memory.gpuUuid)) {
          route.verdict = "error";
          route.verdictReason = "the two CUDA arms must report the same admitted physical GPU UUID";
        }
        route.comparison.productOutputHashesMatch = contentOf(base1) === contentOf(head);
        if (!route.comparison.productOutputHashesMatch) route.comparison.productPixelDifference = numericDifference(decodedBuffers.get(base1), decodedBuffers.get(head));
        route.comparison.observedPerformance = { base: base1.performance, head: head.performance, comparisonScope: "single paired observations on the same device; no performance claim" };
      }
      if (decision.verdict === "head_differs" && !definition.proof) Object.assign(route.comparison, { numericDifferenceOf: "base#1 vs head", numericDifference: numericDifference(decodedBuffers.get(base1), decodedBuffers.get(head)) });
      if (cfg.perf) {
        const pairs = [];
        route.performancePairs = pairs;
        if (base1.performance?.eligibility === "valid" && head?.performance?.eligibility === "valid" && route.verdict === "equal") {
          for (const [index, order] of KREA_PERF_ORDER.entries()) {
            const pair = { order };
            pairs.push(pair);
            for (const side of order) {
              if (signal.aborted) break;
              pair[side] = await run(`${side}-pair-${index + 1}`);
              if (pair[side].performance?.eligibility !== "valid") break;
            }
            if (order.some((side) => pair[side]?.performance?.eligibility !== "valid")) break;
          }
          route.performanceComparison = compareKreaPerformance(pairs, cfg.backend);
        } else {
          route.performanceComparison = { status: "inconclusive", reason: "priming arm did not prove its product route and attributed measurements" };
        }
      }
    }
    const after = await hubFingerprint(route.hub, repos);
    // Only the route's own repositories decide `changed`; the shared root listing can legitimately
    // change under another runner job, so it is recorded but never fails this one.
    route.hubMutation = { changed: JSON.stringify(before.repos) !== JSON.stringify(after.repos), rootChanged: JSON.stringify([before.root, before.hfHome]) !== JSON.stringify([after.root, after.hfHome]), diff: diffObjects(before, after, HUB_MUTATION_LISTING_LIMIT), method: "readdir/stat of the hub root, its parent, and each route repository's dir/refs/snapshots/blobs (metadata only)" };
    progress({ route: route.id, phase: "verdict", verdict: route.verdict, reason: route.verdictReason });
    if (route.verdict === "head_differs") process.stderr.write(`\n[tier2-ab] ${route.id}: head_differs. Payload identity diff (base#1 -> head):\n${JSON.stringify(route.comparison.payloadIdentityDiff, null, 2)}\n`);
    await writeReport(cfg, report);
    if (signal.aborted || report.fatal) break;
  }
}

// preflight.json/build.json evidence for the cheap modes; report.json/report.md for the comparison.
export const reportName = (mode) => (mode === "run" ? "report" : mode);
async function writeReport(cfg, report) {
  const dir = path.join(cfg.work, "evidence"); await mkdir(dir, { recursive: true });
  report.summary = summarize(report.routes ?? []);
  await writeFile(path.join(dir, `${reportName(report.mode)}.json`), JSON.stringify(report, null, 2) + "\n");
  await writeFile(path.join(dir, `${reportName(report.mode)}.md`), renderMarkdown(report));
}

// Workflow cleanup: the attempt-owned work dir and checkouts, never a hub root.
async function cleanup(env, cfg) {
  const allowedRoots = [env.RUNNER_TEMP, env.GITHUB_WORKSPACE].filter(Boolean);
  fact(allowedRoots.length, "--cleanup needs RUNNER_TEMP or GITHUB_WORKSPACE to bound what it may remove");
  const protectedRoots = [...(cfg.krea ? [] : cfg.hubs), ...defaultHubs(cfg.backend)];
  let failed = 0;
  if (cfg.managedJobRoot) fact(env.DEV_HOST_WORK_UPLOADS_COMPLETE === "true", "Windows Krea cleanup needs confirmed artifact publication");
  const checkouts = [cfg.baseDir, cfg.headDir];
  if (cfg.repairDir && env.GITHUB_ACTIONS === "true") checkouts.push(cfg.repairDir);
  // The dev-host post action owns Windows Krea's build/runtime directory and its activity guards.
  for (const target of cfg.managedJobRoot ? checkouts : [cfg.work, ...checkouts]) {
    try { const result = await removeScratch(target, { allowedRoots, protectedRoots }); progress({ phase: "cleanup", target, removed: result.removed, restored_dirs: result.restoredDirectories, restored_files: result.restoredFiles }); }
    catch (error) { failed++; progress({ phase: "cleanup_failed", target, reason: error.message }); }
  }
  return failed ? 1 : 0;
}

async function assertManagedKreaStorage(env, cfg) {
  if (!cfg.managedJobRoot) return;
  await assertTerminalPhysicalContainment(env.DEV_HOST_ROOT, cfg.work);
  const marker = path.join(cfg.managedJobRoot, ".actions-owner.json");
  const info = await lstat(marker);
  fact(info.isFile() && info.nlink === 1 && info.size <= 4096, "Windows Krea requires an ordinary dev-host owner record");
  const owner = JSON.parse(await readFile(marker, "utf8"));
  for (const [key, field] of Object.entries({ repository: "GITHUB_REPOSITORY", run: "GITHUB_RUN_ID", attempt: "GITHUB_RUN_ATTEMPT", job: "GITHUB_JOB", runner: "RUNNER_NAME" })) {
    fact(env[field] && owner[key] === env[field], "Windows Krea dev-host ownership differs from this invocation");
  }
  fact(typeof owner.nonce === "string" && owner.nonce.length > 0, "Windows Krea dev-host ownership has no registration nonce");
  await assertTerminalPhysicalContainment(path.parse(cfg.kreaCacheHub).root, cfg.kreaCacheHub);
}

export function requireKreaCudaRunLease(cfg, mode, env) {
  if (mode === "run" && cfg.backend === "cuda" && (cfg.allocation || cfg.perf)) {
    fact(/^\d+$/.test(env.SW_CI_CUDA_EXECUTION_ACTIVE ?? ""), "Krea Windows proof requires the existing exact-UUID CUDA execution guard");
  }
}

export async function main(argv = process.argv.slice(2), env = process.env) {
  const modes = { "--stage-krea": "stage", "--stage-wan": "stage-wan", "--preflight-only": "preflight", "--build-only": "build", "--run": "run", "--cleanup": "cleanup" };
  fact(argv.length === 1 && modes[argv[0]], "exactly one of --preflight-only, --stage-krea, --stage-wan, --build-only, --run, --cleanup is required");
  const mode = modes[argv[0]];
  const cfg = resolveConfig(env);
  await assertManagedKreaStorage(env, cfg);
  if (mode === "cleanup") return cleanup(env, cfg);
  requireKreaCudaRunLease(cfg, mode, env);
  if (mode === "stage") fact(cfg.krea, "--stage-krea requires the explicit Krea suite");
  if (mode === "stage-wan") fact(!cfg.krea, "--stage-wan does not apply to the Krea suite");
  progress({ phase: "driver_started", mode, backend: cfg.backend, runner: env.RUNNER_NAME });
  const report = { schemaVersion: 1, kind: cfg.krea ? KREA_SUITE : "sw-7033-tier2-ab", mode, status: "running", backend: cfg.backend, startedAt: new Date().toISOString(), runner: { name: env.RUNNER_NAME ?? null, platform: process.platform, arch: process.arch, totalMemoryBytes: os.totalmem(), runId: env.GITHUB_RUN_ID ?? null, runAttempt: env.GITHUB_RUN_ATTEMPT ?? null, dispatchSha: env.GITHUB_SHA ?? null }, base: { sha: cfg.baseSha }, head: { sha: cfg.headSha }, inputs: { routes: cfg.routes.map((route) => route.id), hubs: cfg.hubs }, memoryMethod: cfg.backend === "mlx" ? "worker process-tree phys_footprint (top MEM) + RSS, ~2 s cadence; watchdog cap min(100 GiB, 80% RAM)" : `physical GPU${cfg.physicalGpu} nvidia-smi memory.used peak above a 5-sample pre-request baseline, ~500 ms cadence; worker working-set watchdog at 75% RAM`, routes: [] };
  if (cfg.hiresCopy) report.hiresCopyProtocol = "SW-7263 isolated pre/post copy-removal diagnostic on the original CUDA GPU; source, copy, private verification and admission receipts are required for every measured arm";
  if (cfg.allocation) report.allocationProtocol = `one cold candidate Candle run at 1120 to 2240, private 64 GiB pool, ${KREA_ALLOCATION_MINUTES}-minute aggregate execution cap`;
  if (cfg.perf) report.performanceProtocol = "cold one-job workers; one priming arm per side and route, then six fixed interleaved AB/BA pairs; 210-minute aggregate execution cap; no allowance beyond 1.02";
  const controller = new AbortController();
  const interrupt = () => controller.abort(new Error("A/B interrupted by signal"));
  const wallMinutes = cfg.allocation ? KREA_ALLOCATION_MINUTES : 210;
  const runCeiling = cfg.krea && mode === "run" ? setTimeout(() => controller.abort(new Error(`Krea run reached its ${wallMinutes}-minute ceiling`)), wallMinutes * 60_000) : null;
  process.once("SIGTERM", interrupt); process.once("SIGINT", interrupt);
  try {
    await preflight(env, cfg, report, controller.signal);
    if (mode === "stage-wan") {
      await stageWanSnapshots(env, cfg, report, controller.signal);
      await preflight(env, cfg, report, controller.signal);
    }
    for (const route of report.routes.filter((item) => (ROUTES[item.id]?.wanA14b || ROUTES[item.id]?.scailCandidate))) {
      fact(route.status === "ready", `${route.id} preflight failed: ${route.skipReason}`);
    }
    if (mode === "build") await build(env, cfg, report);
    if (mode === "run") await runComparison(env, cfg, report, controller.signal);
    if (controller.signal.aborted) throw controller.signal.reason;
    report.status = "finished";
  } catch (error) {
    report.status = "failed"; report.fatal = error.message;
  } finally {
    clearTimeout(runCeiling);
    process.removeListener("SIGTERM", interrupt); process.removeListener("SIGINT", interrupt);
    report.finishedAt = new Date().toISOString();
    report.summary = summarize(report.routes);
    report.exitCode = mode === "stage-wan" || (mode === "build" && !cfg.krea) ? (report.fatal ? 1 : 0) : exitCodeFor(report);
    await writeReport(cfg, report).catch((error) => { process.stderr.write(`report write failed: ${error.message}\n`); report.exitCode = 1; });
  }
  process.stdout.write(renderMarkdown(report));
  return report.exitCode;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().then((code) => { process.exitCode = code; }).catch((error) => { process.stderr.write(`${error.stack ?? error.message}\n`); process.exitCode = 1; });
}
